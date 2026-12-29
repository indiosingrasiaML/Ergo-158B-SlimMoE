import csv
import math
import os
import sys
import time
import types

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_SCRIPTS_DIR = os.path.join(SCRIPT_DIR, "repo_scripts")
if REPO_SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, REPO_SCRIPTS_DIR)

import modeling_ergo_dense  # noqa: E402, F401 - registers ergo_dense in AutoConfig/AutoModelForCausalLM

REPO_ID = "qwerteleven11/Ergo-1.1T-DFD-37B-Unstitched"
ALPHAS = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.8284]
NUM_SAMPLES = 64
SEQ_LEN = 512
MIN_TOKENS = 64


def load_eval_samples(tokenizer, num_samples: int = NUM_SAMPLES, seq_len: int = SEQ_LEN):
    print(f"Streaming {num_samples} samples from HuggingFaceFW/fineweb-edu (sample-10BT, seq_len={seq_len})...")
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    samples = []
    for row in ds:
        text = row.get("text", "")
        if not text:
            continue
        ids = tokenizer(text, truncation=True, max_length=seq_len, return_tensors="pt")["input_ids"]
        if ids.shape[1] < MIN_TOKENS:
            continue
        samples.append(ids)
        if len(samples) >= num_samples:
            break
    total_tokens = sum(s.shape[1] for s in samples)
    print(f"Collected {len(samples)} samples ({total_tokens} total tokens, avg {total_tokens / len(samples):.1f} tok/sample).")
    return samples


def patch_distilled_moe_for_alpha(model):
    """Ensure alpha == 0.0 completely bypasses routed_dense (Shared Expert + attention only)."""
    def _forward_with_alpha(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shared_out = self.shared_experts(hidden_states)
        if self.routed_scaling_factor == 0.0:
            return shared_out
        routed_out = self.routed_dense(hidden_states) * self.routed_scaling_factor
        return routed_out + shared_out

    patched = 0
    for layer_idx in range(1, len(model.model.layers)):
        mlp = model.model.layers[layer_idx].mlp
        if isinstance(mlp, modeling_ergo_dense.ErgoDistilledMoE):
            mlp.forward = types.MethodType(_forward_with_alpha, mlp)
            patched += 1
    assert patched == 63, f"Expected 63 ErgoDistilledMoE layers, patched {patched}"
    print(f"Patched {patched} ErgoDistilledMoE layers for alpha sweep.")


def set_alpha(model, alpha: float):
    for layer_idx in range(1, len(model.model.layers)):
        model.model.layers[layer_idx].mlp.routed_scaling_factor = float(alpha)


@torch.no_grad()
def evaluate_samples(model, samples, device):
    total_nll = 0.0
    total_tokens = 0
    for ids in samples:
        input_ids = ids.to(device)
        outputs = model(input_ids=input_ids, labels=input_ids, use_cache=False)
        # Causal LM shifts labels by 1 internally, so (seq_len - 1) predicted tokens contribute to loss
        n_pred = input_ids.shape[1] - 1
        loss_val = outputs.loss.float().item()
        total_nll += loss_val * n_pred
        total_tokens += n_pred
    mean_loss = total_nll / total_tokens
    ppl = math.exp(mean_loss) if mean_loss < 80.0 else float("inf")
    return mean_loss, ppl, total_tokens


def main():
    t_start = time.time()
    assert torch.cuda.is_available(), "CUDA/ROCm device is not available!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    total_vram_gb = props.total_memory / 1e9
    print(f"Device: {props.name} | Total VRAM: {total_vram_gb:.2f} GB")
    if total_vram_gb < 85.0:
        raise RuntimeError(f"Visible VRAM ({total_vram_gb:.2f} GB) < 85 GB threshold for native BF16.")

    tokenizer = AutoTokenizer.from_pretrained(REPO_SCRIPTS_DIR)
    samples = load_eval_samples(tokenizer, NUM_SAMPLES, SEQ_LEN)

    torch.cuda.reset_peak_memory_stats(device)
    print(f"Loading {REPO_ID} in native bfloat16 directly on {device}...")
    t_load = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        REPO_ID,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )
    model.eval()
    model.config.use_cache = False
    load_secs = time.time() - t_load
    mem_after_load_gb = torch.cuda.memory_allocated(device) / 1e9
    print(f"Model loaded in {load_secs:.1f}s | VRAM allocated: {mem_after_load_gb:.2f} GB")

    patch_distilled_moe_for_alpha(model)

    results = []
    for alpha in ALPHAS:
        set_alpha(model, alpha)
        t_a = time.time()
        mean_loss, ppl, n_tokens = evaluate_samples(model, samples, device)
        dt = time.time() - t_a
        peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
        print(
            f"alpha={alpha:6.4f} | CE Loss={mean_loss:8.4f} | PPL={ppl:12.2f} | "
            f"tokens={n_tokens} | time={dt:5.1f}s | peak_vram={peak_gb:.2f} GB",
            flush=True,
        )
        results.append(
            {
                "alpha": alpha,
                "ce_loss": round(mean_loss, 6),
                "perplexity": round(ppl, 4) if math.isfinite(ppl) else "inf",
                "tokens": n_tokens,
                "eval_time_s": round(dt, 2),
                "peak_vram_gb": round(peak_gb, 2),
            }
        )

    total_time_s = time.time() - t_start
    final_peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    best = min(results, key=lambda r: r["ce_loss"])

    csv_path = os.path.join(SCRIPT_DIR, "results_alpha_sweep.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["alpha", "ce_loss", "perplexity", "tokens", "eval_time_s", "peak_vram_gb"]
        )
        writer.writeheader()
        writer.writerows(results)

    md_path = os.path.join(SCRIPT_DIR, "results_alpha_sweep.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Alpha Sweep Results (`Ergo-1.1T-DFD-37B-Unstitched`)\n\n")
        f.write(f"- **Device:** {props.name} ({total_vram_gb:.2f} GB visible VRAM)\n")
        f.write(f"- **Precision:** Native `bfloat16` (no quantization, no CPU offload)\n")
        f.write(f"- **Dataset:** `HuggingFaceFW/fineweb-edu` (`sample-10BT`, {NUM_SAMPLES} samples, `seq_len={SEQ_LEN}`)\n")
        f.write(f"- **Model Load Time:** {load_secs:.1f}s | **Total Runtime:** {total_time_s:.1f}s\n")
        f.write(f"- **Peak VRAM Allocated:** {final_peak_gb:.2f} GB\n")
        f.write(f"- **Best Alpha:** `{best['alpha']}` (CE Loss = `{best['ce_loss']:.4f}`, PPL = `{best['perplexity']}`)\n\n")
        f.write("| Alpha (`routed_scaling_factor`) | Mean CE Loss | Perplexity | Tokens | Eval Time (s) | Peak VRAM (GB) |\n")
        f.write("|---:|---:|---:|---:|---:|---:|\n")
        for r in results:
            note = " *(baseline: Shared Expert only)*" if r["alpha"] == 0.0 else (
                " *(default $\\sqrt{8}$)*" if abs(r["alpha"] - 2.8284) < 1e-3 else ""
            )
            f.write(
                f"| `{r['alpha']}`{note} | {r['ce_loss']:.4f} | {r['perplexity']} | "
                f"{r['tokens']} | {r['eval_time_s']:.2f} | {r['peak_vram_gb']:.2f} |\n"
            )

    print(f"\nSaved results to:\n  - {csv_path}\n  - {md_path}")
    print(f"Total time: {total_time_s:.1f}s | Peak VRAM: {final_peak_gb:.2f} GB | Best alpha: {best['alpha']}")


if __name__ == "__main__":
    main()
