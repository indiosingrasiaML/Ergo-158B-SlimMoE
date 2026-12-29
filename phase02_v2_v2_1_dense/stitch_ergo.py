"""
Unified Reusable Native-BF16 Stitching Engine (`--mode scout` vs `--mode full`).

Discipline:
  NEVER launch a 7-10h full stitching run blindly on a new checkpoint, architecture
  (e.g., Dense v2.x or Mini-MoE), or hyperparameter set. Always run `--mode scout`
  (~20-30 min) first to validate all 3 automated Go/No-Go health gates:
    - Gate 1 (Step 1 pre-clip): strict assert `post_feedforward_layernorm` has 0
      trainable params; per-group L2 grad norm & norm^2 share; auto-abort on NaN/Inf,
      any group L2 > 50, or any non-LoRA group > 90% of norm^2.
    - Gate 2 (Steps 1..30 dynamics): live varying gnorm in healthy range, clear loss
      drop, real alpha_l displacement, zero OOM/NaN.
    - Gate 3 (Step 0 vs Step 30 mini-eval, same GPU session): held-out EN/ES CE Loss,
      token-1 `<ctrl100>` prob under `chat_template.jinja`, and PLAIN_PROMPT coherence
      -> explicit verdict: `SANO -> listo para --mode full` vs `NO SANO`.

Usage:
  python v2_1_prep/assembly/stitch_ergo.py --mode scout --model-dir ./ergo-48b-dense-v2.1
  python v2_1_prep/assembly/stitch_ergo.py --mode full  --model-dir ./ergo-48b-dense-v2.1 --resume-ckpt ./v2_1_prep/assembly/stitching_v2_1_ckpt_100
"""

import argparse
import csv
import json
import math
import os
import shutil
import statistics
import sys
import time
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    Adafactor,
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

ASSEMBLY_DIR = os.path.dirname(os.path.abspath(__file__))
V2_1_PREP_DIR = os.path.dirname(ASSEMBLY_DIR)
WORKSPACE_DIR = os.path.dirname(V2_1_PREP_DIR)
DEFAULT_MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-48b-dense-v2.1")

SKIP_EVAL_DOCS = 2000
SKIP_TRAIN_WEB_DOCS = 5000
SKIP_TRAIN_CHAT_DOCS = 2000

MODE_PRESETS = {
    "scout": {
        "target_modules": ["down_proj"],
        "lora_r": 8,
        "lora_alpha": 16,
        "seq_len": 256,
        "grad_accum": 2,
        "max_steps": 30,
        "warmup_steps": 3,
        "log_every": 1,
        "save_every": 0,
        "lr_lora": 2e-4,
        "lr_alpha": 2e-3,
        "lr_out_norm": 3e-4,
    },
    "full": {
        "target_modules": ["qkv_proj", "o_proj", "up_proj", "down_proj"],
        "lora_r": 16,
        "lora_alpha": 32,
        "seq_len": 512,
        "grad_accum": 8,
        "max_steps": 150,
        "warmup_steps": 10,
        "log_every": 5,
        "save_every": 75,
        "lr_lora": 1e-4,
        "lr_alpha": 1e-3,
        "lr_out_norm": 2e-4,
    },
}

CHAT_PROBE_PROMPTS = [
    ("Spanish", "Explica brevemente por qué el cielo es azul y por qué al atardecer se vuelve rojizo."),
    ("English", "Explain the difference between a process and a thread in operating systems in 3 concise bullet points."),
]

PLAIN_PROBE_PROMPTS = [
    ("Plain English", "The difference between a process and a thread in operating systems is that"),
    ("Plain Spanish", "El cielo se ve azul durante el día debido a un fenómeno físico llamado"),
]


def collect_held_out(tokenizer, dataset_name: str, subset: str, n_seqs: int, seq_len: int = 512, skip_docs: int = SKIP_EVAL_DOCS):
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
        while len(buf) >= seq_len and len(chunks) < n_seqs:
            chunks.append(torch.tensor([buf[:seq_len]], dtype=torch.long))
            buf = buf[seq_len:]
        if len(chunks) >= n_seqs:
            break
    return chunks


def packed_multidomain_stream(tokenizer, seq_len: int):
    """Yield packed [1, seq_len] tensors: 60% EN + 20% ES + 20% Chat (chat_template.jinja)."""
    en_it = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))
    es_it = iter(load_dataset("HuggingFaceFW/fineweb-2", name="spa_Latn", split="train", streaming=True))
    chat_it = iter(load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True))

    for _ in range(SKIP_TRAIN_WEB_DOCS):
        next(en_it)
        next(es_it)
    for _ in range(SKIP_TRAIN_CHAT_DOCS):
        next(chat_it)

    eos_id = tokenizer.eos_token_id
    cycle = ["en", "en", "en", "es", "chat"]
    idx = 0
    buf = []

    while True:
        src = cycle[idx % 5]
        idx += 1
        if src == "en":
            text = next(en_it).get("text", "")
            if not text or len(text) < 80:
                continue
            ids = tokenizer.encode(text, add_special_tokens=False)
            if eos_id is not None:
                ids.append(eos_id)
        elif src == "es":
            text = next(es_it).get("text", "")
            if not text or len(text) < 80:
                continue
            ids = tokenizer.encode(text, add_special_tokens=False)
            if eos_id is not None:
                ids.append(eos_id)
        else:
            msgs = next(chat_it).get("messages") or []
            if not msgs:
                continue
            try:
                formatted = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            except Exception:
                continue
            if not formatted or len(formatted) < 80:
                continue
            ids = tokenizer.encode(formatted, add_special_tokens=False)
            if eos_id is not None and (not ids or ids[-1] != eos_id):
                ids.append(eos_id)

        if not ids:
            continue
        buf.extend(ids)
        while len(buf) >= seq_len:
            chunk = buf[:seq_len]
            buf = buf[seq_len:]
            yield torch.tensor([chunk], dtype=torch.long)


def verify_resume_ckpt_compatibility(base_model, resume_ckpt_dir: str):
    """Prevent mixing LoRA adapters or alpha_l across different model widths (`student_inter_dim`)."""
    base_inter = int(getattr(base_model.config, "student_inter_dim", 0))
    custom_pt = os.path.join(resume_ckpt_dir, "ergo_custom_params.pt")
    if os.path.exists(custom_pt):
        custom = torch.load(custom_pt, map_location="cpu", weights_only=True)
        ckpt_inter = custom.get("student_inter_dim")
        if ckpt_inter is not None and base_inter and int(ckpt_inter) != base_inter:
            raise ValueError(
                f"Incompatible --resume-ckpt! Checkpoint student_inter_dim={ckpt_inter} != "
                f"base model student_inter_dim={base_inter}. Never inherit adapters/alpha_l across sizes."
            )

    # Also cross-check LoRA weight shape in adapter_model.safetensors if present
    adapter_st = os.path.join(resume_ckpt_dir, "adapter_model.safetensors")
    if base_inter and os.path.exists(adapter_st):
        from safetensors import safe_open
        with safe_open(adapter_st, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if "routed_dense.down_proj.lora_A" in k:
                    in_dim = int(sf.get_tensor(k).shape[1])
                    if in_dim != base_inter:
                        raise ValueError(
                            f"Incompatible --resume-ckpt! Adapter {k} expects student_inter_dim={in_dim} "
                            f"!= base model student_inter_dim={base_inter}."
                        )
                    break


def setup_custom_params(
    base_model,
    init_alpha: float,
    device: torch.device,
    resume_custom_pt: str | None = None,
    alpha_init_json: str | None = None,
):
    """
    Dynamically discover distilled MoE/Dense layers (works for Dense v2.x and future Mini-MoE)
    and make `routed_scaling_factor` (alpha_l) and `routed_dense.out_norm` FP32 nn.Parameters.
    Supports optional per-layer `--alpha-init-json` (clamped to [0.5, 2.0]).
    """
    saved_alphas, saved_out_norms = None, None
    if resume_custom_pt and os.path.exists(resume_custom_pt):
        custom = torch.load(resume_custom_pt, map_location="cpu", weights_only=True)
        saved_alphas = custom.get("alpha_per_layer")
        saved_out_norms = custom.get("out_norm_per_layer")
        print(f"Loaded custom params from {resume_custom_pt}")

    json_alpha_map: dict[int, float] = {}
    if alpha_init_json:
        with open(alpha_init_json, "r", encoding="utf-8") as f:
            raw_map = json.load(f)
        for k, v in raw_map.items():
            json_alpha_map[int(k)] = max(0.5, min(2.0, float(v)))
        print(f"Loaded per-layer alpha_init JSON ({len(json_alpha_map)} entries, clamped [0.5, 2.0]) from {alpha_init_json}")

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
    distilled_idx = 0
    for layer_idx, layer in enumerate(base_model.model.layers):
        mlp = layer.mlp
        if not hasattr(mlp, "routed_dense"):
            continue

        # Respect accelerate offload/multi-device placement: match parent layer's device (fallback to `device`)
        rd = mlp.routed_dense
        target_dev = rd.up_proj.weight.device
        if target_dev.type == "meta":
            target_dev = device

        if saved_alphas is not None:
            a_val = saved_alphas[distilled_idx]
        elif layer_idx in json_alpha_map:
            a_val = torch.tensor(json_alpha_map[layer_idx])
        else:
            a_val = torch.tensor(max(0.5, min(2.0, init_alpha)))

        if hasattr(mlp, "routed_scaling_factor"):
            delattr(mlp, "routed_scaling_factor")
        ap = nn.Parameter(a_val.detach().clone().to(device=target_dev, dtype=torch.float32))
        mlp.register_parameter("routed_scaling_factor", ap)
        mlp.forward = types.MethodType(_distilled_moe_forward, mlp)
        alpha_params.append(ap)

        if hasattr(rd, "out_norm"):
            on_val = saved_out_norms[distilled_idx] if saved_out_norms is not None else rd.out_norm
            rd.out_norm = nn.Parameter(on_val.detach().clone().to(device=target_dev, dtype=torch.float32))
            rd.forward = types.MethodType(_routed_dense_forward, rd)
            out_norm_params.append(rd.out_norm)
        distilled_idx += 1

    if alpha_params:
        a_min, a_mean, a_max = alpha_stats(alpha_params)
        print(
            f"Configured {len(alpha_params)} alpha_l params (init range=[{a_min:.4f}, {a_mean:.4f}, {a_max:.4f}]) "
            f"and {len(out_norm_params)} out_norm params (FP32)."
        )
    return alpha_params, out_norm_params


def alpha_stats(alpha_params):
    vals = [p.detach().float().item() for p in alpha_params]
    return min(vals), sum(vals) / len(vals), max(vals)


def save_checkpoint(model, alpha_params, out_norm_params, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    inter_dim = int(getattr(model.config, "student_inter_dim", 0))
    torch.save(
        {
            "student_inter_dim": inter_dim,
            "alpha_per_layer": [p.detach().cpu() for p in alpha_params],
            "out_norm_per_layer": [p.detach().cpu() for p in out_norm_params],
        },
        os.path.join(out_dir, "ergo_custom_params.pt"),
    )
    print(f"  [Checkpoint saved] {out_dir} (student_inter_dim={inter_dim})", flush=True)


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
    return mean_loss, ppl


def trigram_diversity(token_ids: list[int]) -> float:
    if len(token_ids) < 6:
        return 0.0
    trigrams = [tuple(token_ids[i : i + 3]) for i in range(len(token_ids) - 2)]
    return len(set(trigrams)) / len(trigrams)


@torch.no_grad()
def run_mini_eval(model, tokenizer, en_samples, es_samples, device, include_generation: bool = True):
    """Clean eval-mode probe (always restores model.config.use_cache=False before returning)."""
    model.eval()
    model.config.use_cache = False

    en_ce, en_ppl = eval_ce_loss(model, en_samples, device)
    es_ce, es_ppl = eval_ce_loss(model, es_samples, device)
    comb_ce = 0.5 * (en_ce + es_ce)

    res = {
        "en_ce": en_ce,
        "en_ppl": en_ppl,
        "es_ce": es_ce,
        "es_ppl": es_ppl,
        "comb_ce": comb_ce,
        "ctrl100_probs": {},
        "plain_gens": [],
    }

    if include_generation:
        eos_id = tokenizer.eos_token_id  # 248 (<ctrl100>)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
        for label, prompt in CHAT_PROBE_PROMPTS:
            formatted = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            inp = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=inp["input_ids"], use_cache=False).logits[0, -1].float()
            probs = torch.softmax(logits, dim=-1)
            p_eos = float(probs[eos_id].item()) if eos_id is not None else 0.0
            res["ctrl100_probs"][label] = p_eos
            del inp, logits, probs

        model.config.use_cache = True
        for label, prompt in PLAIN_PROBE_PROMPTS:
            inp = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen = model.generate(
                    **inp, max_new_tokens=60, do_sample=True, temperature=0.2, top_p=0.95, pad_token_id=pad_id
                )
            new_ids = gen[0][inp["input_ids"].shape[1]:].tolist()
            text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            div = trigram_diversity(new_ids)
            res["plain_gens"].append((label, prompt, text, div))
            del inp, gen
        model.config.use_cache = False

    return res


def check_step1_gradients(model, strict: bool = True):
    """Gate 1: Inspect pre-clip per-group gradient L2 norms & norm^2 shares at Step 1."""
    group_sq = {"lora": 0.0, "alpha_l": 0.0, "out_norm": 0.0, "other": 0.0}
    group_max = {"lora": 0.0, "alpha_l": 0.0, "out_norm": 0.0, "other": 0.0}
    has_nan_inf = False

    for name, p in model.named_parameters():
        if not p.requires_grad or p.grad is None:
            continue
        g = p.grad.detach().float()
        if not torch.isfinite(g).all():
            has_nan_inf = True
        gn = float(g.norm(2).item())
        gm = float(g.abs().max().item())

        if "routed_scaling_factor" in name:
            grp = "alpha_l"
        elif "out_norm" in name:
            grp = "out_norm"
        elif "lora_" in name:
            grp = "lora"
        else:
            grp = "other"
        group_sq[grp] += gn * gn
        group_max[grp] = max(group_max[grp], gm)

    total_sq = sum(group_sq.values())
    total_l2 = math.sqrt(total_sq)
    print("\n=== GATE 1: Step-1 Pre-Clip Gradient Health Check ===", flush=True)
    print(f"Total pre-clip L2 grad_norm: {total_l2:.4f} | NaN/Inf: {has_nan_inf}", flush=True)

    failures = []
    if has_nan_inf:
        failures.append("NaN or Inf detected in Step-1 gradients")

    for grp in ("lora", "alpha_l", "out_norm", "other"):
        l2 = math.sqrt(group_sq[grp])
        pct = 100.0 * group_sq[grp] / max(total_sq, 1e-12)
        print(f"  {grp:10s}: L2={l2:10.4f} | norm^2 share={pct:6.2f}% | max_abs={group_max[grp]:.5f}", flush=True)
        if l2 > 50.0:
            failures.append(f"Group '{grp}' L2 norm ({l2:.2f}) > 50.0")
        if grp != "lora" and pct > 90.0:
            failures.append(f"Non-LoRA group '{grp}' dominates {pct:.2f}% (> 90%) of norm^2")

    if failures:
        print("GATE 1 FAILED:", "; ".join(failures), flush=True)
        if strict:
            print("Aborting automatically (pass --no_strict_grad_check to override).", flush=True)
            sys.exit(2)
    else:
        print("GATE 1 PASSED: Gradients healthy, balanced, and unchoked.\n", flush=True)
    return not failures, failures


def main():
    parser = argparse.ArgumentParser(description="Reusable Native-BF16 Stitcher (--mode scout | full)")
    parser.add_argument("--mode", choices=["scout", "full"], default="scout")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--resume-ckpt", type=str, default=None, help="Optional PEFT + ergo_custom_params.pt dir")
    parser.add_argument("--out-prefix", type=str, default=None, help="Output directory/CSV prefix")
    parser.add_argument("--init-alpha", type=float, default=1.0)
    parser.add_argument("--alpha-init-json", type=str, default=None, help="Optional per-layer alpha_init.json from distill_scout.py (clamped [0.5, 2.0])")
    parser.add_argument("--ce-chunk", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr-lora", type=float, default=None)
    parser.add_argument("--lr-alpha", type=float, default=None)
    parser.add_argument("--lr-out-norm", type=float, default=None)
    parser.add_argument("--nvme-offload-dir", type=str, default=None, help="Optional NVMe directory for accelerate disk offload (>48B BF16 models)")
    parser.add_argument("--max-gpu-mem-gb", type=int, default=85, help="Max GPU VRAM (GiB) budget when --nvme-offload-dir is enabled")
    parser.add_argument("--max-cpu-mem-gb", type=int, default=16, help="Max CPU RAM (GiB) buffer when --nvme-offload-dir is enabled")
    parser.add_argument("--max-grad-norm-abort", type=float, default=50.0, help="Auto-abort on any step if pre-clip grad_norm exceeds this threshold (<=0 disables)")
    parser.add_argument("--no_strict_grad_check", action="store_true", help="Warn instead of aborting on Gate 1 / per-step grad checks")
    args = parser.parse_args()

    cfg = dict(MODE_PRESETS[args.mode])
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    if args.warmup_steps is not None:
        cfg["warmup_steps"] = args.warmup_steps
    if args.seq_len is not None:
        cfg["seq_len"] = args.seq_len
    if args.grad_accum is not None:
        cfg["grad_accum"] = args.grad_accum
    if args.lr_lora is not None:
        cfg["lr_lora"] = args.lr_lora
    if args.lr_alpha is not None:
        cfg["lr_alpha"] = args.lr_alpha
    if args.lr_out_norm is not None:
        cfg["lr_out_norm"] = args.lr_out_norm

    prefix = args.out_prefix or os.path.join(ASSEMBLY_DIR, f"stitch_{args.mode}")
    t_start = time.time()

    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"Mode: {args.mode.upper()} | Device: {props.name} | Total VRAM: {props.total_memory / 1e9:.2f} GB")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    if not getattr(tokenizer, "chat_template", None):
        jinja_path = os.path.join(args.model_dir, "chat_template.jinja")
        if os.path.exists(jinja_path):
            with open(jinja_path, "r", encoding="utf-8") as f:
                tokenizer.chat_template = f.read()

    # Load held-out samples upfront in scout mode for Step 0 vs Step N comparison
    en_eval, es_eval = None, None
    if args.mode == "scout":
        print("Collecting held-out scout eval samples (4 EN + 4 ES, seq_len=512, skip=2000)...")
        en_eval = collect_held_out(tokenizer, "HuggingFaceFW/fineweb-edu", "sample-10BT", 4, 512, SKIP_EVAL_DOCS)
        es_eval = collect_held_out(tokenizer, "HuggingFaceFW/fineweb-2", "spa_Latn", 4, 512, SKIP_EVAL_DOCS)

    torch.cuda.reset_peak_memory_stats(device)
    t_load = time.time()
    load_kwargs = {"dtype": torch.bfloat16, "trust_remote_code": True}
    if args.nvme_offload_dir:
        os.makedirs(args.nvme_offload_dir, exist_ok=True)
        # Verify sufficient NVMe free space before offloading weights
        idx_path = os.path.join(args.model_dir, "model.safetensors.index.json")
        est_model_gib = 100.0
        if os.path.exists(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                ts = json.load(f).get("metadata", {}).get("total_size", 0)
            if ts:
                est_model_gib = ts / (1024 ** 3)
        req_nvme_gib = max(80.0, est_model_gib * 1.2 + 25.0)
        free_nvme_gib = shutil.disk_usage(args.nvme_offload_dir).free / (1024 ** 3)
        if free_nvme_gib < req_nvme_gib:
            raise RuntimeError(
                f"Insufficient NVMe space in {args.nvme_offload_dir}: {free_nvme_gib:.1f} GiB free "
                f"< {req_nvme_gib:.1f} GiB required for ~{est_model_gib:.1f} GiB model."
            )
        print(
            f"[NVMe Offload ENABLED] dir={args.nvme_offload_dir} ({free_nvme_gib:.1f} GiB free) | "
            f"max_gpu={args.max_gpu_mem_gb} GiB | max_cpu={args.max_cpu_mem_gb} GiB"
        )
        load_kwargs.update({
            "device_map": "auto",
            "max_memory": {0: f"{args.max_gpu_mem_gb}GiB", "cpu": f"{args.max_cpu_mem_gb}GiB"},
            "offload_folder": args.nvme_offload_dir,
            "offload_state_dict": True,
        })
    else:
        load_kwargs["device_map"] = {"": "cuda:0"}

    print(f"Loading base model {args.model_dir} in native bfloat16...")
    base_model = AutoModelForCausalLM.from_pretrained(args.model_dir, **load_kwargs)
    base_model.config.use_cache = False

    if args.resume_ckpt:
        verify_resume_ckpt_compatibility(base_model, args.resume_ckpt)

    resume_custom = os.path.join(args.resume_ckpt, "ergo_custom_params.pt") if args.resume_ckpt else None
    alpha_params, out_norm_params = setup_custom_params(
        base_model, args.init_alpha, device, resume_custom, alpha_init_json=args.alpha_init_json
    )

    if args.resume_ckpt:
        print(f"Resuming PEFT adapter from {args.resume_ckpt}...")
        model = PeftModel.from_pretrained(base_model, args.resume_ckpt, is_trainable=True)
    else:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=cfg["lora_r"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=0.0,
            bias="none",
            target_modules=cfg["target_modules"],
        )
        model = get_peft_model(base_model, lora_config)

    print(f"Loaded in {time.time() - t_load:.1f}s | VRAM: {torch.cuda.memory_allocated(device)/1e9:.2f} GB")

    # Configure trainable parameters: strictly freeze post_feedforward_layernorm (never choke grad_norm!)
    # Also enforce cfg["target_modules"] even when resuming from a wider PEFT checkpoint (e.g. scout on full ckpt).
    target_mods = cfg["target_modules"]
    lora_params, other_non_lora = [], []
    frozen_other_lora = 0
    for name, p in model.named_parameters():
        if "post_feedforward_layernorm" in name:
            p.requires_grad_(False)
        elif "lora_" in name:
            if any(f".{tm}." in name for tm in target_mods):
                p.requires_grad_(True)
                if p.dtype != torch.float32:
                    p.data = p.data.to(torch.float32)
                lora_params.append(p)
            else:
                p.requires_grad_(False)
                frozen_other_lora += 1
        else:
            p.requires_grad_(False)

    for p in alpha_params:
        p.requires_grad_(True)
    if cfg["lr_out_norm"] > 0:
        for p in out_norm_params:
            p.requires_grad_(True)
    else:
        for p in out_norm_params:
            p.requires_grad_(False)
        out_norm_params = []

    if frozen_other_lora:
        print(f"Froze {frozen_other_lora} non-target LoRA tensors (active target_modules={target_mods}).", flush=True)

    # Gate 1 Startup Assert (restricted strictly to post_feedforward_layernorm)
    trainable_pffn = [n for n, p in model.named_parameters() if p.requires_grad and "post_feedforward_layernorm" in n]
    assert len(trainable_pffn) == 0, f"FATAL: post_feedforward_layernorm must have 0 trainable params, found {len(trainable_pffn)}"

    # Startup summary of trainable non-LoRA parameters
    non_lora_summary = {"alpha_l": 0, "out_norm": 0, "other": 0}
    for name, p in model.named_parameters():
        if not p.requires_grad or "lora_" in name:
            continue
        if "routed_scaling_factor" in name:
            non_lora_summary["alpha_l"] += p.numel()
        elif "out_norm" in name:
            non_lora_summary["out_norm"] += p.numel()
        else:
            non_lora_summary["other"] += p.numel()
            other_non_lora.append(name)

    print(
        f"Startup trainable summary -> LoRA: {sum(p.numel() for p in lora_params):,} params | "
        f"Non-LoRA: alpha_l={non_lora_summary['alpha_l']:,}, out_norm={non_lora_summary['out_norm']:,}, "
        f"other={non_lora_summary['other']:,} | post_feedforward_layernorm=0 (ASSERT OK)",
        flush=True,
    )
    if other_non_lora:
        print(f"  Other trainable non-LoRA tensors: {other_non_lora[:10]}", flush=True)

    # Gate 3 Baseline (Step 0): clean model.eval() + torch.no_grad() BEFORE enabling grad checkpointing
    eval_step0 = None
    if args.mode == "scout":
        print("\n[Scout Step-0 Baseline] Measuring held-out CE Loss & <ctrl100> before Step 1...", flush=True)
        eval_step0 = run_mini_eval(model, tokenizer, en_eval, es_eval, device, include_generation=True)
        print(
            f"[Scout Step-0] EN CE={eval_step0['en_ce']:.4f} | ES CE={eval_step0['es_ce']:.4f} | "
            f"Combined={eval_step0['comb_ce']:.4f} | <ctrl100>={eval_step0['ctrl100_probs']}",
            flush=True,
        )

    # Clean switch back to training mode + use_cache=False + gradient checkpointing
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    init_alphas_snapshot = [p.detach().float().item() for p in alpha_params]
    all_trainable = lora_params + alpha_params + out_norm_params

    opt_groups = [
        {"params": lora_params, "lr": cfg["lr_lora"]},
        {"params": alpha_params, "lr": cfg["lr_alpha"]},
    ]
    if out_norm_params:
        opt_groups.append({"params": out_norm_params, "lr": cfg["lr_out_norm"]})

    optimizer = Adafactor(
        opt_groups,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=cfg["warmup_steps"],
        num_training_steps=cfg["max_steps"],
    )

    stream = packed_multidomain_stream(tokenizer, seq_len=cfg["seq_len"])
    csv_path = f"{prefix}_metrics.csv"
    fieldnames = [
        "step", "loss", "ppl", "grad_norm", "lr_lora", "lr_alpha",
        "alpha_min", "alpha_mean", "alpha_max", "step_time_s", "peak_vram_gb",
    ]
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()
    csv_file.flush()

    backbone = model.base_model.model.model
    lm_head = model.base_model.model.lm_head
    vocab_size = model.config.vocab_size
    assert not lm_head.weight.requires_grad

    print(
        f"\nStarting {args.mode.upper()} stitching: max_steps={cfg['max_steps']}, warmup={cfg['warmup_steps']}, "
        f"seq_len={cfg['seq_len']}, grad_accum={cfg['grad_accum']} ({cfg['seq_len']*cfg['grad_accum']} tok/step)",
        flush=True,
    )

    loss_history, gnorm_history, loss_window = [], [], []
    gate1_ok = True

    try:
        for step in range(1, cfg["max_steps"] + 1):
            t_step = time.time()
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for _ in range(cfg["grad_accum"]):
                input_ids = next(stream).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hidden_states = backbone(input_ids=input_ids, use_cache=False).last_hidden_state

                shift_hidden = hidden_states[:, :-1, :].contiguous()
                lm_dev = lm_head.weight.device
                if lm_dev.type == "meta":
                    lm_dev = shift_hidden.device
                shift_labels = input_ids[:, 1:].contiguous().to(lm_dev)
                n_pred = shift_labels.numel()
                h_leaf = shift_hidden.detach().to(lm_dev).requires_grad_(True)

                for c_start in range(0, shift_hidden.shape[1], args.ce_chunk):
                    c_end = min(c_start + args.ce_chunk, shift_hidden.shape[1])
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits_chunk = lm_head(h_leaf[:, c_start:c_end, :])
                    loss_chunk = F.cross_entropy(
                        logits_chunk.reshape(-1, vocab_size).float(),
                        shift_labels[:, c_start:c_end].reshape(-1),
                        reduction="sum",
                    ) / (n_pred * cfg["grad_accum"])
                    step_loss += loss_chunk.detach().float().item()
                    loss_chunk.backward()
                    del logits_chunk, loss_chunk

                shift_hidden.backward(h_leaf.grad.to(shift_hidden.device))
                del hidden_states, shift_hidden, shift_labels, h_leaf, input_ids

            if not math.isfinite(step_loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {step_loss}")

            if step == 1:
                gate1_ok, _ = check_step1_gradients(model, strict=(not args.no_strict_grad_check))

            grad_norm = torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).float().item()
            if (not args.no_strict_grad_check) and args.max_grad_norm_abort > 0 and (
                not math.isfinite(grad_norm) or grad_norm > args.max_grad_norm_abort
            ):
                print(
                    f"\n[AUTO-ABORT] Step {step}: pre-clip grad_norm={grad_norm:.4f} > {args.max_grad_norm_abort} "
                    f"(loss={step_loss:.4f}). Stopping before optimizer.step() to protect weights!",
                    flush=True,
                )
                check_step1_gradients(model, strict=False)
                sys.exit(3)

            optimizer.step()
            scheduler.step()

            loss_history.append(step_loss)
            gnorm_history.append(grad_norm)
            loss_window.append(step_loss)
            step_dt = time.time() - t_step

            if step == 1 or step % cfg["log_every"] == 0 or step == cfg["max_steps"]:
                avg_loss = sum(loss_window) / len(loss_window)
                loss_window.clear()
                ppl = math.exp(avg_loss) if avg_loss < 80.0 else float("inf")
                lrs = scheduler.get_last_lr()
                a_min, a_mean, a_max = alpha_stats(alpha_params)
                peak_gb = torch.cuda.max_memory_allocated(device) / 1e9

                print(
                    f"step={step:3d}/{cfg['max_steps']} | loss={avg_loss:7.4f} | ppl={ppl:8.2f} | "
                    f"gnorm={grad_norm:6.3f} | lr_lora={lrs[0]:.2e} | lr_alpha={lrs[1]:.2e} | "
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
                        "lr_lora": f"{lrs[0]:.6e}",
                        "lr_alpha": f"{lrs[1]:.6e}",
                        "alpha_min": round(a_min, 6),
                        "alpha_mean": round(a_mean, 6),
                        "alpha_max": round(a_max, 6),
                        "step_time_s": round(step_dt, 2),
                        "peak_vram_gb": round(peak_gb, 2),
                    }
                )
                csv_file.flush()

            if cfg["save_every"] > 0 and step == cfg["save_every"] and step < cfg["max_steps"]:
                save_checkpoint(model, alpha_params, out_norm_params, f"{prefix}_ckpt_{step}")
    finally:
        csv_file.close()

    final_ckpt = f"{prefix}_ckpt_{cfg['max_steps']}"
    save_checkpoint(model, alpha_params, out_norm_params, final_ckpt)

    # Gate 2 & Gate 3 automated verdict in scout mode
    if args.mode == "scout":
        gnorm_std = statistics.stdev(gnorm_history) if len(gnorm_history) > 1 else 0.0
        gnorm_med = statistics.median(gnorm_history)
        k = min(5, max(1, len(loss_history) // 3))
        early_loss = sum(loss_history[:k]) / k
        late_loss = sum(loss_history[-k:]) / k
        max_alpha_delta = max(
            abs(p.detach().float().item() - a0) for p, a0 in zip(alpha_params, init_alphas_snapshot)
        ) if alpha_params else 0.0

        gate2_reasons = []
        if gnorm_std < 0.01:
            gate2_reasons.append(f"gnorm pinned (std={gnorm_std:.5f})")
        if not (0.2 <= gnorm_med <= 15.0):
            gate2_reasons.append(f"gnorm median ({gnorm_med:.2f}) outside [0.2, 15.0]")
        if late_loss >= early_loss:
            gate2_reasons.append(f"no train loss drop ({early_loss:.4f} -> {late_loss:.4f})")
        if alpha_params and max_alpha_delta < 0.002:
            gate2_reasons.append(f"alpha_l barely moved (max_delta={max_alpha_delta:.6f} < 0.002)")
        gate2_ok = len(gate2_reasons) == 0

        print("\n[Scout Final Mini-Eval] Running Gate 3 held-out & generation checks...", flush=True)
        eval_final = run_mini_eval(model, tokenizer, en_eval, es_eval, device, include_generation=True)
        ce_improved = eval_final["comb_ce"] < eval_step0["comb_ce"] - 0.05
        eos0 = sum(eval_step0["ctrl100_probs"].values()) / max(len(eval_step0["ctrl100_probs"]), 1)
        eos1 = sum(eval_final["ctrl100_probs"].values()) / max(len(eval_final["ctrl100_probs"]), 1)
        avg_div = sum(g[3] for g in eval_final["plain_gens"]) / max(len(eval_final["plain_gens"]), 1)

        gate3_reasons = []
        if not ce_improved:
            gate3_reasons.append(f"held-out CE did not drop ({eval_step0['comb_ce']:.4f} -> {eval_final['comb_ce']:.4f})")
        if eos1 > 0.50 and eos1 >= eos0:
            gate3_reasons.append(f"<ctrl100> prob remained high ({eos0:.3f} -> {eos1:.3f})")
        if avg_div < 0.35:
            gate3_reasons.append(f"low trigram diversity ({avg_div:.2f} < 0.35, repetitive loop)")
        gate3_ok = len(gate3_reasons) == 0

        verdict = (
            "SANO -> listo para --mode full"
            if (gate1_ok and gate2_ok and gate3_ok)
            else "NO SANO -> diagnosticar antes de escalar"
        )

        report_lines = [
            "=== SCOUT GO / NO-GO REPORT ===",
            f"Model: {args.model_dir} | Steps: {cfg['max_steps']} | Runtime: {time.time() - t_start:.1f}s",
            f"Peak VRAM: {torch.cuda.max_memory_allocated(device)/1e9:.2f} GB",
            "",
            f"[Gate 1 - Step-1 Gradients] {'PASS' if gate1_ok else 'FAIL'}",
            f"[Gate 2 - Dynamics] {'PASS' if gate2_ok else 'FAIL'} | gnorm_med={gnorm_med:.3f}, gnorm_std={gnorm_std:.3f}, "
            f"train_loss={early_loss:.4f}->{late_loss:.4f}, max_alpha_delta={max_alpha_delta:.5f}",
        ]
        if gate2_reasons:
            report_lines.append("  Gate 2 issues: " + "; ".join(gate2_reasons))
        report_lines.extend([
            f"[Gate 3 - Functional Mini-Eval] {'PASS' if gate3_ok else 'FAIL'}",
            f"  Held-out EN CE: {eval_step0['en_ce']:.4f} -> {eval_final['en_ce']:.4f} (PPL {eval_final['en_ppl']:.2f})",
            f"  Held-out ES CE: {eval_step0['es_ce']:.4f} -> {eval_final['es_ce']:.4f} (PPL {eval_final['es_ppl']:.2f})",
            f"  Combined CE:    {eval_step0['comb_ce']:.4f} -> {eval_final['comb_ce']:.4f}",
            f"  Token-1 <ctrl100> prob: {eval_step0['ctrl100_probs']} -> {eval_final['ctrl100_probs']}",
            f"  Avg trigram diversity:  {avg_div:.3f}",
        ])
        if gate3_reasons:
            report_lines.append("  Gate 3 issues: " + "; ".join(gate3_reasons))
        report_lines.append("\n--- Plain Prompt Samples ---")
        for label, prompt, text, div in eval_final["plain_gens"]:
            report_lines.append(f"[{label} | trigram_div={div:.2f}] {prompt} -> {text}")
        report_lines.extend(["", f"VEREDICTO FINAL: {verdict}", ""])

        report_txt = "\n".join(report_lines)
        print("\n" + report_txt, flush=True)
        with open(f"{prefix}_report.txt", "w", encoding="utf-8") as f:
            f.write(report_txt)
        print(f"Saved scout report to {prefix}_report.txt", flush=True)

    print(f"Finished {args.mode.upper()} in {time.time() - t_start:.1f}s | CSV: {csv_path} | Ckpt: {final_ckpt}")


if __name__ == "__main__":
    main()
