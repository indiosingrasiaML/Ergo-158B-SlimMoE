"""
Post-Stitching Evaluation + Alpha Analysis + Grad-Norm Diagnostic for Ergo-48B-Dense-v2.1.

Loads `ergo-48b-dense-v2.1` + `v2_1_prep/assembly/stitching_v2_1_ckpt_100`:
1. Reports final per-layer alpha_l stats (min, mean, max, top movers, layers 43/47/52-54).
2. Evaluates held-out CE Loss & PPL (8 EN + 8 ES, seq_len=512, skip=2000).
3. Tests generation with BOTH `chat_template.jinja` (EN/ES/Python + token-1 top-5)
   and `PLAIN_PROMPT` (EN/ES) to verify coherence and check if immediate <ctrl100> is gone.
4. Runs a single-microbatch backward pass (no step) to identify the exact parameter(s)
   responsible for `grad_norm = 2036.064`.
"""

import argparse
import math
import os
import time
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ASSEMBLY_DIR = os.path.dirname(os.path.abspath(__file__))
V2_1_PREP_DIR = os.path.dirname(ASSEMBLY_DIR)
WORKSPACE_DIR = os.path.dirname(V2_1_PREP_DIR)
MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-48b-dense-v2.1")
CKPT_DIR = os.path.join(ASSEMBLY_DIR, "stitching_v2_1_ckpt_100")
OUT_TXT = os.path.join(ASSEMBLY_DIR, "eval_v2_1_stitched_results.txt")

SEQ_LEN = 512
SKIP_DOCS = 2000

CHAT_PROMPTS = [
    ("Spanish", "Explica brevemente por qué el cielo es azul y por qué al atardecer se vuelve rojizo."),
    ("English", "Explain the difference between a process and a thread in operating systems in 3 concise bullet points."),
    ("Code (Python)", "Write a clean Python function to find the longest palindromic substring in a string, with type hints."),
]

PLAIN_PROMPTS = [
    ("Plain English", "The difference between a process and a thread in operating systems is that"),
    ("Plain Spanish", "El cielo se ve azul durante el día debido a un fenómeno físico llamado"),
]


def collect_held_out(tokenizer, dataset_name: str, subset: str, n_seqs: int, skip_docs: int):
    ds = load_dataset(dataset_name, name=subset, split="train", streaming=True)
    it = iter(ds)
    for _ in range(skip_docs):
        next(it)
    eos_id = tokenizer.eos_token_id
    chunks, buf = [], []
    for row in it:
        text = row.get("text", "")
        if not text or len(text) < 100:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        if eos_id is not None:
            buf.append(eos_id)
        while len(buf) >= SEQ_LEN and len(chunks) < n_seqs:
            chunks.append(torch.tensor([buf[:SEQ_LEN]], dtype=torch.long))
            buf = buf[SEQ_LEN:]
        if len(chunks) >= n_seqs:
            break
    return chunks


def apply_custom_params(base_model, custom_pt_path: str, device: torch.device):
    custom = torch.load(custom_pt_path, map_location="cpu", weights_only=True)
    alphas = custom["alpha_per_layer"]
    out_norms = custom["out_norm_per_layer"]
    assert len(alphas) == 63 and len(out_norms) == 63

    def _routed_dense_forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.up_proj(x)
        if getattr(self, "act_fn", "relu2") == "relu2":
            h = F.relu(h).pow(2)
        else:
            h = F.silu(h)
        return self.down_proj(h) * self.out_norm.to(x.dtype)

    def _distilled_moe_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        routed_out = self.routed_dense(hidden_states) * self.routed_scaling_factor.to(hidden_states.dtype)
        return routed_out + self.shared_experts(hidden_states)

    alpha_params, out_norm_params = [], []
    for idx in range(63):
        layer_idx = idx + 1
        mlp = base_model.model.layers[layer_idx].mlp
        if hasattr(mlp, "routed_scaling_factor"):
            delattr(mlp, "routed_scaling_factor")
        ap = nn.Parameter(alphas[idx].to(device=device, dtype=torch.float32))
        mlp.register_parameter("routed_scaling_factor", ap)
        mlp.forward = types.MethodType(_distilled_moe_forward, mlp)
        alpha_params.append(ap)

        rd = mlp.routed_dense
        rd.out_norm = nn.Parameter(out_norms[idx].to(device=device, dtype=torch.float32))
        rd.forward = types.MethodType(_routed_dense_forward, rd)
        out_norm_params.append(rd.out_norm)

    return alpha_params, out_norm_params, [float(a.item()) for a in alphas]


@torch.no_grad()
def eval_ce_loss(model, samples, device):
    total_nll, total_tokens = 0.0, 0
    for ids in samples:
        x = ids.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, labels=x, use_cache=False)
        n_pred = x.shape[1] - 1
        total_nll += out.loss.float().item() * n_pred
        total_tokens += n_pred
        del x, out
    mean_loss = total_nll / total_tokens
    ppl = math.exp(mean_loss) if mean_loss < 80.0 else float("inf")
    return mean_loss, ppl, total_tokens


@torch.no_grad()
def run_chat_and_plain_gens(model, tokenizer, device):
    model.config.use_cache = True
    if not getattr(tokenizer, "chat_template", None):
        jinja_path = os.path.join(MODEL_DIR, "chat_template.jinja")
        if os.path.exists(jinja_path):
            with open(jinja_path, "r", encoding="utf-8") as f:
                tokenizer.chat_template = f.read()

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    lines = []

    lines.append("--- Chat Template Generations (max_new_tokens=300, temperature=0.2) ---")
    for label, prompt in CHAT_PROMPTS:
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inp = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out0 = model(input_ids=inp["input_ids"], use_cache=False)
        probs = torch.softmax(out0.logits[0, -1].float(), dim=-1)
        top_p, top_i = probs.topk(5)
        top5_str = ", ".join(f"{tokenizer.decode([i])!r}({i}):{p:.3f}" for p, i in zip(top_p.tolist(), top_i.tolist()))
        del out0

        t0 = time.time()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                **inp, max_new_tokens=300, do_sample=True, temperature=0.2, top_p=0.95, pad_token_id=pad_id
            )
        dt = time.time() - t0
        new_ids = gen[0][inp["input_ids"].shape[1]:]
        text = tokenizer.decode(new_ids, skip_special_tokens=False)
        lines.extend([
            f"\n[{label}] ({len(new_ids)} tok in {dt:.1f}s, {len(new_ids)/max(dt,1e-6):.2f} tok/s)",
            f"Token-1 Top-5: {top5_str}",
            f"Prompt: {prompt}",
            "Output:",
            text.strip(),
            "-" * 72,
        ])
        del inp, gen

    lines.append("\n--- Plain Prompt Generations (max_new_tokens=120, temperature=0.2) ---")
    for label, prompt in PLAIN_PROMPTS:
        inp = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
        t0 = time.time()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                **inp, max_new_tokens=120, do_sample=True, temperature=0.2, top_p=0.95, pad_token_id=pad_id
            )
        dt = time.time() - t0
        new_ids = gen[0][inp["input_ids"].shape[1]:]
        text = tokenizer.decode(new_ids, skip_special_tokens=True)
        lines.extend([
            f"\n[{label}] ({len(new_ids)} tok in {dt:.1f}s)",
            f"Prompt: {prompt}",
            "Output:",
            text.strip(),
            "-" * 72,
        ])
        del inp, gen

    return lines


def run_grad_norm_diagnostic(model, alpha_params, out_norm_params, sample_ids, device):
    """Run 1 backward pass (no optimizer step) to find exact culprit behind grad_norm=2036.064."""
    model.config.use_cache = False
    for p in alpha_params + out_norm_params:
        p.requires_grad_(True)
    for _, p in model.named_parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.to(torch.float32)

    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    model.zero_grad(set_to_none=True)

    backbone = model.base_model.model.model
    lm_head = model.base_model.model.lm_head
    vocab_size = model.config.vocab_size

    x = sample_ids.to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h = backbone(input_ids=x, use_cache=False).last_hidden_state
    shift_h = h[:, :-1, :].contiguous()
    shift_y = x[:, 1:].contiguous()
    n_pred = shift_y.numel()
    h_leaf = shift_h.detach().requires_grad_(True)

    for c_start in range(0, shift_h.shape[1], 128):
        c_end = min(c_start + 128, shift_h.shape[1])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits_c = lm_head(h_leaf[:, c_start:c_end, :])
        loss_c = F.cross_entropy(logits_c.reshape(-1, vocab_size).float(), shift_y[:, c_start:c_end].reshape(-1), reduction="sum") / n_pred
        loss_c.backward()
        del logits_c, loss_c
    shift_h.backward(h_leaf.grad)

    norms = []
    sq_total = 0.0
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            gn = float(p.grad.detach().float().norm(2).item())
            norms.append((gn, name, tuple(p.shape), str(p.dtype)))
            sq_total += gn * gn
    norms.sort(key=lambda t: t[0], reverse=True)
    total_norm = math.sqrt(sq_total)

    lines = [
        "\n--- Grad-Norm Diagnostic (1 micro-batch backward, exact per-parameter L2 norms) ---",
        f"Total L2 grad_norm: {total_norm:.4f} (num trainable tensors with grad: {len(norms)})",
        "Top 15 parameters by grad L2 norm:",
    ]
    for gn, name, shape, dt in norms[:15]:
        pct = 100.0 * (gn * gn) / max(sq_total, 1e-12)
        lines.append(f"  norm={gn:10.4f} ({pct:5.2f}% of norm^2) | {name} | shape={shape} | {dt}")

    # Also summarize by parameter group
    groups = {"alpha_l": 0.0, "out_norm": 0.0, "post_ffn_norm": 0.0, "lora": 0.0, "other": 0.0}
    for gn, name, _, _ in norms:
        if "routed_scaling_factor" in name:
            groups["alpha_l"] += gn * gn
        elif "out_norm" in name:
            groups["out_norm"] += gn * gn
        elif "post_feedforward_layernorm" in name:
            groups["post_ffn_norm"] += gn * gn
        elif "lora_" in name:
            groups["lora"] += gn * gn
        else:
            groups["other"] += gn * gn
    lines.append("By parameter group (L2 norm):")
    for k, sq in groups.items():
        lines.append(f"  {k:15s}: L2={math.sqrt(sq):10.4f} ({100.0 * sq / max(sq_total, 1e-12):5.2f}% of norm^2)")
    return lines


def main():
    parser = argparse.ArgumentParser(description="Evaluate stitched Ergo-48B-Dense-v2.1 checkpoint")
    parser.add_argument("--ckpt-dir", type=str, default=CKPT_DIR)
    parser.add_argument("--out-txt", type=str, default=OUT_TXT)
    args = parser.parse_args()
    ckpt_dir = args.ckpt_dir
    out_txt = args.out_txt

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"Device: {props.name} | Total VRAM: {props.total_memory / 1e9:.2f} GB")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    en_s = collect_held_out(tokenizer, "HuggingFaceFW/fineweb-edu", "sample-10BT", 8, SKIP_DOCS)
    es_s = collect_held_out(tokenizer, "HuggingFaceFW/fineweb-2", "spa_Latn", 8, SKIP_DOCS)

    t0 = time.time()
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.bfloat16, device_map={"": "cuda:0"}, trust_remote_code=True
    )
    alpha_params, out_norm_params, alpha_vals = apply_custom_params(
        base_model, os.path.join(ckpt_dir, "ergo_custom_params.pt"), device
    )
    model = PeftModel.from_pretrained(base_model, ckpt_dir, is_trainable=True)
    model.eval()
    load_dt = time.time() - t0
    print(f"Loaded stitched v2.1 in {load_dt:.1f}s | VRAM: {torch.cuda.memory_allocated(device)/1e9:.2f} GB")

    # 1. Alpha summary
    indexed = [(i + 1, v, abs(v - 1.0)) for i, v in enumerate(alpha_vals)]
    min_l, min_v, _ = min(indexed, key=lambda x: x[1])
    max_l, max_v, _ = max(indexed, key=lambda x: x[1])
    top_movers = sorted(indexed, key=lambda x: x[2], reverse=True)[:10]
    watch_layers = [43, 47, 52, 53, 54]

    lines = [
        "=== Ergo-48B-Dense-v2.1 Stitched Evaluation ===",
        f"Base: {MODEL_DIR} | Adapter: {ckpt_dir}",
        f"Load time: {load_dt:.1f}s | VRAM: {torch.cuda.memory_allocated(device)/1e9:.2f} GB",
        "",
        "--- Final Per-Layer alpha_l Summary (init=1.000000) ---",
        f"Min:  Layer {min_l:02d} = {min_v:.6f} (delta={min_v - 1.0:+.6f})",
        f"Mean: {sum(alpha_vals)/len(alpha_vals):.6f}",
        f"Max:  Layer {max_l:02d} = {max_v:.6f} (delta={max_v - 1.0:+.6f})",
        "Watched layers (43, 47, 52-54): " + ", ".join(
            f"L{l}={alpha_vals[l-1]:.6f}({alpha_vals[l-1]-1.0:+.6f})" for l in watch_layers
        ),
        "Top 10 largest movers from 1.0:",
    ]
    for l, v, d in top_movers:
        lines.append(f"  Layer {l:02d}: alpha={v:.6f} (delta={v - 1.0:+.6f})")

    # 2. Held-out CE Loss
    en_loss, en_ppl, en_tok = eval_ce_loss(model, en_s, device)
    es_loss, es_ppl, es_tok = eval_ce_loss(model, es_s, device)
    all_loss = (en_loss * en_tok + es_loss * es_tok) / (en_tok + es_tok)
    all_ppl = math.exp(all_loss) if all_loss < 80.0 else float("inf")
    lines.extend([
        "",
        "--- Held-Out Cross-Entropy Loss (16 x 512 tokens, skip=2000) ---",
        f"English (8 seqs, {en_tok} pred tokens): CE Loss = {en_loss:.4f} | PPL = {en_ppl:.2f}",
        f"Spanish (8 seqs, {es_tok} pred tokens): CE Loss = {es_loss:.4f} | PPL = {es_ppl:.2f}",
        f"Combined (16 seqs, {en_tok + es_tok} pred tokens): CE Loss = {all_loss:.4f} | PPL = {all_ppl:.2f}",
        "(Ref v2.1 Step-0 before stitching: EN=5.6131, ES=6.0694, Combined=5.8412)",
        "",
    ])

    # 3. Chat + Plain generations
    lines.extend(run_chat_and_plain_gens(model, tokenizer, device))

    # 4. Grad-norm diagnostic
    lines.extend(run_grad_norm_diagnostic(model, alpha_params, out_norm_params, en_s[0], device))

    report = "\n".join(lines) + "\n"
    print("\n" + report)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Saved full report to {out_txt}")


if __name__ == "__main__":
    main()
