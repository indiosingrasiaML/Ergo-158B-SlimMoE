import csv
import math
import os
import sys
import time
import types

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    Adafactor,
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_SCRIPTS_DIR = os.path.join(SCRIPT_DIR, "repo_scripts")
if REPO_SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, REPO_SCRIPTS_DIR)

import modeling_ergo_dense  # noqa: E402, F401 - registers ergo_dense

# --- Experiment Hyperparameters ---
REPO_ID = "qwerteleven11/Ergo-1.1T-DFD-37B-Unstitched"
INIT_ALPHA = 0.05
SEQ_LEN = 512
CE_CHUNK_SIZE = 128
BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 8
MAX_STEPS = 100
WARMUP_STEPS = 20
LOG_EVERY = 5
LEARNING_RATE = 1e-4
MAX_GRAD_NORM = 1.0
LORA_R = 16
LORA_ALPHA = 32
SKIP_EVAL_DOCS = 100  # Keep training stream disjoint from Phase 2 eval samples


def packed_token_stream(tokenizer, seq_len: int = SEQ_LEN, skip_docs: int = SKIP_EVAL_DOCS):
    """Yield packed [1, seq_len] token tensors from FineWeb-Edu (sample-10BT, streaming)."""
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    eos_id = tokenizer.eos_token_id
    buf = []
    seen = 0
    for row in ds:
        seen += 1
        if seen <= skip_docs:
            continue
        text = row.get("text", "")
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        if eos_id is not None:
            buf.append(eos_id)
        while len(buf) >= seq_len:
            chunk = buf[:seq_len]
            buf = buf[seq_len:]
            yield torch.tensor([chunk], dtype=torch.long)


def setup_learnable_alpha_and_out_norm(model, init_alpha: float, device: torch.device):
    """
    1. Replace scalar float `routed_scaling_factor` with a per-layer FP32 nn.Parameter
       initialized to `init_alpha` across all 63 distilled layers.
    2. Cast `routed_dense.out_norm` to FP32 nn.Parameter so Adafactor updates aren't
       lost to BF16 rounding (ulp(1.0) in BF16 is ~7.8e-3 >> lr=1e-4).
    3. Patch forward methods to cast these FP32 parameters to activation dtype on the fly.
    """
    def _routed_dense_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.up_proj(x))) * self.out_norm.to(x.dtype)

    def _distilled_moe_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        routed_out = self.routed_dense(hidden_states) * self.routed_scaling_factor.to(hidden_states.dtype)
        return routed_out + self.shared_experts(hidden_states)

    alpha_params = []
    out_norm_params = []

    for layer_idx in range(1, len(model.model.layers)):
        mlp = model.model.layers[layer_idx].mlp
        if not isinstance(mlp, modeling_ergo_dense.ErgoDistilledMoE):
            raise RuntimeError(f"Layer {layer_idx} MLP is not ErgoDistilledMoE: {type(mlp)}")

        # Replace float attribute with FP32 nn.Parameter
        if hasattr(mlp, "routed_scaling_factor"):
            delattr(mlp, "routed_scaling_factor")
        alpha_p = nn.Parameter(torch.tensor(init_alpha, dtype=torch.float32, device=device))
        mlp.register_parameter("routed_scaling_factor", alpha_p)
        mlp.forward = types.MethodType(_distilled_moe_forward, mlp)
        alpha_params.append(alpha_p)

        # Promote out_norm to FP32 for numerical precision under lr=1e-4
        rd = mlp.routed_dense
        rd.out_norm = nn.Parameter(rd.out_norm.detach().to(device=device, dtype=torch.float32))
        rd.forward = types.MethodType(_routed_dense_forward, rd)
        out_norm_params.append(rd.out_norm)

    assert len(alpha_params) == 63, f"Expected 63 distilled layers, got {len(alpha_params)}"
    return alpha_params, out_norm_params


def alpha_stats(alpha_params):
    vals = [p.detach().float().item() for p in alpha_params]
    return min(vals), sum(vals) / len(vals), max(vals)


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

    torch.cuda.reset_peak_memory_stats(device)
    print(f"Loading {REPO_ID} in native bfloat16 directly on {device} (no BnB, no CPU offload)...")
    t_load = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        REPO_ID,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )
    model.config.use_cache = False
    load_secs = time.time() - t_load
    print(
        f"Model loaded in {load_secs:.1f}s | VRAM allocated: "
        f"{torch.cuda.memory_allocated(device) / 1e9:.2f} GB"
    )

    # 1. Learnable per-layer alpha_l (init=0.05) + FP32 out_norm
    alpha_params, out_norm_params = setup_learnable_alpha_and_out_norm(model, INIT_ALPHA, device)

    # 2. Apply LoRA (r=16, alpha=32) to all projections + save post_feedforward_layernorm
    # Note: ErgoAttention uses fused `qkv_proj` + `o_proj`; MLPs use `up_proj` + `down_proj` (no `gate_proj`).
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.0,
        bias="none",
        target_modules=["qkv_proj", "o_proj", "up_proj", "down_proj"],
        modules_to_save=["post_feedforward_layernorm"],
    )
    model = get_peft_model(model, lora_config)

    # 3. Re-enable requires_grad on per-layer alpha_l & out_norm (frozen by get_peft_model),
    #    and ensure all trainable params (including modules_to_save norms) are FP32.
    for p in alpha_params:
        p.requires_grad_(True)
    for p in out_norm_params:
        p.requires_grad_(True)
    for name, p in model.named_parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.to(torch.float32)

    # 4. Enable gradient checkpointing (non-reentrant) + input grads for frozen embed_tokens
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"Trainable params: {n_trainable:,} / {n_total:,} ({100.0 * n_trainable / n_total:.3f}%) | "
        f"alpha_l count: {len(alpha_params)} | out_norm count: {len(out_norm_params)}"
    )
    print(f"VRAM after PEFT + FP32 trainables: {torch.cuda.memory_allocated(device) / 1e9:.2f} GB")

    # 5. Adafactor optimizer (explicit LR, no relative_step/scale_parameter/warmup_init) + cosine schedule
    optimizer = Adafactor(
        trainable_params,
        lr=LEARNING_RATE,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=WARMUP_STEPS,
        num_training_steps=MAX_STEPS,
    )

    stream = packed_token_stream(tokenizer, seq_len=SEQ_LEN, skip_docs=SKIP_EVAL_DOCS)

    csv_path = os.path.join(SCRIPT_DIR, "results_short_stitching.csv")
    fieldnames = [
        "step",
        "loss",
        "ppl",
        "grad_norm",
        "lr",
        "alpha_min",
        "alpha_mean",
        "alpha_max",
        "step_time_s",
        "peak_vram_gb",
    ]
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()
    csv_file.flush()

    print(
        f"\nStarting short stitching: max_steps={MAX_STEPS}, seq_len={SEQ_LEN}, "
        f"ce_chunk={CE_CHUNK_SIZE}, bs={BATCH_SIZE}, grad_accum={GRAD_ACCUM_STEPS} "
        f"(eff_tokens={SEQ_LEN * BATCH_SIZE * GRAD_ACCUM_STEPS}/step)"
    )

    backbone = model.base_model.model.model
    lm_head = model.base_model.model.lm_head
    vocab_size = model.config.vocab_size
    assert not lm_head.weight.requires_grad, "Chunked CE assumes frozen lm_head"

    loss_window = []
    t_window = time.time()

    try:
        for step in range(1, MAX_STEPS + 1):
            t_step = time.time()
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for _ in range(GRAD_ACCUM_STEPS):
                input_ids = next(stream).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    backbone_out = backbone(input_ids=input_ids, use_cache=False)
                    hidden_states = backbone_out.last_hidden_state

                # Chunked Cross-Entropy over frozen lm_head: accumulate grad wrt detached hidden_states
                # so [chunk, 262144] logits are freed immediately after each chunk's backward.
                shift_hidden = hidden_states[:, :-1, :].contiguous()
                shift_labels = input_ids[:, 1:].contiguous()
                n_pred = shift_labels.numel()
                h_leaf = shift_hidden.detach().requires_grad_(True)

                for c_start in range(0, shift_hidden.shape[1], CE_CHUNK_SIZE):
                    c_end = min(c_start + CE_CHUNK_SIZE, shift_hidden.shape[1])
                    h_chunk = h_leaf[:, c_start:c_end, :]
                    y_chunk = shift_labels[:, c_start:c_end]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits_chunk = lm_head(h_chunk)
                    loss_chunk = F.cross_entropy(
                        logits_chunk.reshape(-1, vocab_size).float(),
                        y_chunk.reshape(-1),
                        reduction="sum",
                    ) / (n_pred * GRAD_ACCUM_STEPS)
                    step_loss += loss_chunk.detach().float().item()
                    loss_chunk.backward()
                    del logits_chunk, loss_chunk, h_chunk, y_chunk

                shift_hidden.backward(h_leaf.grad)
                del backbone_out, hidden_states, shift_hidden, shift_labels, h_leaf, input_ids

            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, MAX_GRAD_NORM).float().item()
            optimizer.step()
            scheduler.step()

            loss_window.append(step_loss)
            step_dt = time.time() - t_step

            if step == 1 or step % LOG_EVERY == 0 or step == MAX_STEPS:
                avg_loss = sum(loss_window) / len(loss_window)
                loss_window.clear()
                ppl = math.exp(avg_loss) if avg_loss < 80.0 else float("inf")
                lr_now = scheduler.get_last_lr()[0]
                a_min, a_mean, a_max = alpha_stats(alpha_params)
                peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
                win_dt = time.time() - t_window
                t_window = time.time()

                print(
                    f"step={step:3d}/{MAX_STEPS} | loss={avg_loss:7.4f} | ppl={ppl:10.2f} | "
                    f"gnorm={grad_norm:6.3f} | lr={lr_now:.2e} | "
                    f"alpha=[{a_min:.4f}, {a_mean:.4f}, {a_max:.4f}] | "
                    f"step_t={step_dt:.1f}s | peak_vram={peak_gb:.2f} GB",
                    flush=True,
                )
                writer.writerow(
                    {
                        "step": step,
                        "loss": round(avg_loss, 6),
                        "ppl": round(ppl, 4) if math.isfinite(ppl) else "inf",
                        "grad_norm": round(grad_norm, 4),
                        "lr": f"{lr_now:.6e}",
                        "alpha_min": round(a_min, 6),
                        "alpha_mean": round(a_mean, 6),
                        "alpha_max": round(a_max, 6),
                        "step_time_s": round(step_dt, 2),
                        "peak_vram_gb": round(peak_gb, 2),
                    }
                )
                csv_file.flush()
    finally:
        csv_file.close()

    # Save lightweight final artifacts (LoRA adapter + custom alpha_l & out_norm tensors)
    out_dir = os.path.join(SCRIPT_DIR, f"stitching_ckpt_{MAX_STEPS}")
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    torch.save(
        {
            "alpha_per_layer": [p.detach().cpu() for p in alpha_params],
            "out_norm_per_layer": [p.detach().cpu() for p in out_norm_params],
        },
        os.path.join(out_dir, "ergo_custom_params.pt"),
    )

    total_time_s = time.time() - t_start
    final_peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    print(f"\nFinished {MAX_STEPS} steps in {total_time_s:.1f}s | Peak VRAM: {final_peak_gb:.2f} GB")
    print(f"Saved CSV log to: {csv_path}")
    print(f"Saved adapter & custom params to: {out_dir}")


if __name__ == "__main__":
    main()
