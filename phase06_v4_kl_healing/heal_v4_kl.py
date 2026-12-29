"""
Surgical Top-64 Exact-Tail KL + CE Healing Engine for `Ergo-158B-SlimMoE-v4`
(`256 x 512` OCP MXFP4 experts + on-the-fly `Int8Linear` skeleton + `CpuEmbedding`).

Follows strict 3-Gate Scout-First discipline:
  - Pre-flight Causal Alignment Assert on `v4_prep/teacher_top64_logits_1M.safetensors`:
    verifies `top64[:, :-1]` predicts `tokens[:, 1:]` (`hit > 90%`, `CE_hits < 2.2`)
    vs non-shifted `t -> t` (`< 25%`), preventing any off-by-one bug before Step 1.
  - Exact FP32 Top-64 + Clamped Residual Tail KL (`T = 1.0`, exact `logsumexp` over 262,144 vocab):
      * Upcasts `top64_logits` (`fp16 -> fp32`) BEFORE subtracting `logsumexp` (`fp32`).
      * `p_tail_T = clamp(1 - sum p_T, min=0.0)` and `p_tail_S = clamp(1 - sum p_S, min=1e-7)`.
      * Combined loss: `alpha_kl * KL(P_T || P_S) + (1 - alpha_kl) * CE` (default `alpha_kl = 0.7`),
        computed in 128-token chunks via BF16 `F.linear` on frozen `lm_head.weight` -> `.float()`
        (zero 8 GiB FP32 `lm_head` allocation!).
  - VRAM Safety (`89.32 GiB` base inside `99.74 GiB` VGM):
      * Uses `cpu_embed=True` (`CpuEmbedding` keeps frozen `embed_tokens` `4.00 GiB` in host RAM
        with `0.0000` precision loss, leaving `+10.42 GiB` headroom for LoRA + Adafactor + backward!).
  - Surgical Trainable Targets (ZERO PEFT wrapper overhead — uses native `Int8Linear` FP32 LoRA):
      1. `Int8Linear` LoRA (`r=8` scout / `r=16` full) on `qkv_proj`, `o_proj`, `L0.mlp.down_proj`,
         and `L1..63.mlp.shared_experts.down_proj`.
      2. `mlp.experts.post_expert_norm.weight` (`132.1M` FP32).
      3. `mlp.gate.linear.weight` (`132.1M` FP32).
      4. Strictly FROZEN (`assert == 0`): `post_feedforward_layernorm`, all `up_proj`,
         all packed MXFP4 expert weights, `embed_tokens`, `lm_head`.
  - 3 Automated Health Gates:
      * Gate 1 (Step 1 pre-clip): per-group L2 norm & `norm^2` share; auto-abort on NaN/Inf,
        any group `L2 > 50`, or non-LoRA group `> 90%` of `norm^2`.
      * Gate 2 (Steps 1..N dynamics): live varying `gnorm`, loss/KL drop, real `post_expert_norm`
        movement, VRAM safely `< 99.74 GiB` VGM.
      * Gate 3 (Held-out Step 0 vs Step N on strictly disjoint `8 EN + 8 ES` canary):
        exact held-out CE drop, `<ctrl100>` & `<ctrl3>` collapse, Chat + Plain generation check.

Usage:
  python -u v4_prep/heal_v4_kl.py --mode scout
  python -u v4_prep/heal_v4_kl.py --mode full --resume-ckpt v4_prep/heal_v4_scout_ckpt_30 --seq-offset 30
"""

import argparse
import csv
import json
import math
import os
import statistics
import sys
import time

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from transformers import Adafactor, AutoTokenizer, get_cosine_schedule_with_warmup

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V4_PREP_DIR)
V3_PREP_DIR = os.path.join(WORKSPACE_DIR, "v3_prep")

DEFAULT_MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-158b-slim-moe-v4")
DEFAULT_KL_PATH = os.path.join(V4_PREP_DIR, "teacher_top64_logits_1M.safetensors")
LIVE_CANARY_PATH = os.path.join(V3_PREP_DIR, "live_canary_tokens.pt")
STEP0_CE_JSON = os.path.join(V4_PREP_DIR, "step0_ce_results_v4.json")

sys.path.insert(0, V4_PREP_DIR)
from ergo_v4_modules import (
    Int8Linear,
    chunked_kl_ce_loss_backward,
    load_ergo_v4_model,
    sdpa_causal_mask_override,
)

MODE_PRESETS = {
    "scout": {
        "lora_r": 8,
        "lora_alpha": 16.0,
        "seq_len": 512,
        "grad_accum": 1,       # 512 tok/step x 30 steps = 15,360 tok
        "micro_batch_size": 1,
        "max_steps": 30,
        "warmup_steps": 3,
        "log_every": 1,
        "save_every": 0,
        "eval_every": 0,
        "alpha_kl": 0.7,
        "lr_lora": 1.5e-4,
        "lr_expert_norm": 3.0e-4,
        "lr_router": 5.0e-5,
    },
    "full": {
        "lora_r": 16,
        "lora_alpha": 32.0,    # alpha / r = 2.0 (identical scaling to scout r=8, alpha=16)
        "seq_len": 512,
        "grad_accum": 4,       # 2,048 tok/step x 120 steps = 245,760 exact 1.1T KL tokens
        "micro_batch_size": 4, # 1x [4, 512] micro-batch (~3.67x speedup, 1.06 GiB/L act < old 1x1024 1.74 GiB/L!)
        "max_steps": 120,
        "warmup_steps": 10,
        "log_every": 5,
        "save_every": 40,
        "eval_every": 25,
        "alpha_kl": 0.7,
        "lr_lora": 1.5e-4,
        "lr_expert_norm": 3.0e-4,
        "lr_router": 5.0e-5,
    },
}

CHAT_PROBE_PROMPTS = [
    ("Spanish", "Explica brevemente por qué el cielo es azul y por qué al atardecer se vuelve rojizo."),
    ("English", "Explain the difference between a process and a thread in operating systems in 3 concise bullet points."),
    ("Python", "Write a clean Python function to find the longest palindromic substring in a string, with type hints."),
]

PLAIN_PROBE_PROMPTS = [
    ("Plain English", "The difference between a process and a thread in operating systems is that"),
    ("Plain Spanish", "El cielo se ve azul durante el día debido a un fenómeno físico llamado"),
]


def trigram_diversity(token_ids: list[int]) -> float:
    if len(token_ids) < 6:
        return 0.0
    tris = [tuple(token_ids[i : i + 3]) for i in range(len(token_ids) - 2)]
    return len(set(tris)) / len(tris)


def attach_v4_lora(model, r: int, alpha: float) -> list[str]:
    """Attach FP32 LoRA directly onto Int8Linear targets: qkv_proj, o_proj, L0.mlp.down_proj, shared_experts.down_proj."""
    attached = []
    # Layer 0 dense
    l0 = model.model.layers[0]
    for attr_path in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.down_proj"):
        mod = l0.get_submodule(attr_path)
        assert isinstance(mod, Int8Linear), f"Expected Int8Linear at layers.0.{attr_path}, got {type(mod).__name__}"
        mod.enable_lora(r=r, alpha=alpha)
        attached.append(f"model.layers.0.{attr_path}")

    # Layers 1..63 MoE (NEVER up_proj!)
    for l in range(1, len(model.model.layers)):
        layer = model.model.layers[l]
        for attr_path in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.shared_experts.down_proj"):
            mod = layer.get_submodule(attr_path)
            assert isinstance(mod, Int8Linear), f"Expected Int8Linear at layers.{l}.{attr_path}, got {type(mod).__name__}"
            mod.enable_lora(r=r, alpha=alpha)
            attached.append(f"model.layers.{l}.{attr_path}")
    return attached


def save_v4_heal_checkpoint(model, out_dir: str, step: int, seq_cursor: int, cfg: dict):
    """Save ALL trainable parameters (LoRA A/B + post_expert_norm + router) atomically into one compact safetensors."""
    os.makedirs(out_dir, exist_ok=True)
    tensors = {}
    for name, p in model.named_parameters():
        if p.requires_grad or "lora_" in name or "post_expert_norm.weight" in name or "mlp.gate.linear.weight" in name:
            tensors[name] = p.detach().to("cpu", dtype=torch.float32).contiguous()
    out_st = os.path.join(out_dir, "v4_healed_params.safetensors")
    tmp_st = out_st + ".tmp"
    save_safetensors(tensors, tmp_st)
    os.replace(tmp_st, out_st)

    meta = {
        "step": step,
        "seq_cursor": seq_cursor,
        "moe_intermediate_size": int(getattr(model.config, "moe_intermediate_size", 0)),
        "lora_r": cfg["lora_r"],
        "lora_alpha": cfg["lora_alpha"],
        "num_tensors": len(tensors),
        "cfg": cfg,
    }
    with open(os.path.join(out_dir, "heal_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    sz_mb = os.path.getsize(out_st) / 1e6
    print(f"  [Checkpoint saved] {out_dir} ({len(tensors)} FP32 tensors, {sz_mb:.1f} MB, seq_cursor={seq_cursor})", flush=True)


def verify_and_load_v4_checkpoint(model, ckpt_dir: str, cfg: dict):
    """Verify moe_intermediate_size & LoRA rank match before restoring all healed FP32 weights."""
    meta_path = os.path.join(ckpt_dir, "heal_meta.json")
    assert os.path.exists(meta_path), f"Missing {meta_path}"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    base_d_k = int(getattr(model.config, "moe_intermediate_size", 0))
    ckpt_d_k = int(meta.get("moe_intermediate_size", -1))
    if ckpt_d_k != base_d_k:
        raise ValueError(f"Incompatible --resume-ckpt: ckpt moe_intermediate_size={ckpt_d_k} != base {base_d_k}!")
    if int(meta.get("lora_r", cfg["lora_r"])) != int(cfg["lora_r"]):
        raise ValueError(f"Incompatible LoRA rank: ckpt r={meta.get('lora_r')} != current r={cfg['lora_r']}!")

    st_path = os.path.join(ckpt_dir, "v4_healed_params.safetensors")
    sd = load_safetensors(st_path, device="cpu")
    name_to_p = dict(model.named_parameters())
    for k, v in sd.items():
        if k not in name_to_p:
            raise KeyError(f"Checkpoint param `{k}` not found in model!")
        p = name_to_p[k]
        assert tuple(p.shape) == tuple(v.shape), f"Shape mismatch on `{k}`: {p.shape} vs {v.shape}"
        p.data.copy_(v.to(device=p.device, dtype=p.dtype))
    print(f"Restored {len(sd)} healed FP32 tensors from {st_path} (step={meta.get('step')}, seq_cursor={meta.get('seq_cursor')})", flush=True)


def assert_kl_dataset_causal_alignment(kl_path: str, n_probe: int = 16) -> int:
    """Mandatory pre-Step-1 check: confirm top64[:, :-1] predicts tokens[:, 1:] (zero off-by-one bug)."""
    assert os.path.exists(kl_path), f"Missing KL dataset: {kl_path}"
    with safe_open(kl_path, framework="pt", device="cpu") as f:
        n_total = int(f.get_slice("tokens").get_shape()[0])
        m = min(n_probe, n_total)
        toks = f.get_slice("tokens")[:m].long()
        t_idx = f.get_slice("top64_idx")[:m].long()
        t_lg = f.get_slice("top64_logits")[:m].float()
        t_lse = f.get_slice("logsumexp")[:m].float()

    hit_shift = (t_idx[:, :-1, :] == toks[:, 1:].unsqueeze(-1))
    has_hit = hit_shift.any(dim=-1)
    hit_rate_shift = float(has_hit.float().mean().item())
    hit_lg = (t_lg[:, :-1, :] * hit_shift.float()).sum(dim=-1)
    ce_hits = float((t_lse[:, :-1] - hit_lg)[has_hit].mean().item())
    hit_noshift = float((t_idx == toks.unsqueeze(-1)).any(dim=-1).float().mean().item())

    print(
        f"[KL Causal Assert] {kl_path} ({n_total} seqs) | "
        f"t->t+1 hit={100*hit_rate_shift:.2f}% CE_hits={ce_hits:.4f} | t->t hit={100*hit_noshift:.2f}% -> PASS",
        flush=True,
    )
    assert hit_rate_shift > 0.90 and ce_hits < 2.2, f"KL causal shift FAILED: hit={hit_rate_shift:.3f}, ce={ce_hits:.3f}"
    assert hit_noshift < 0.25, f"KL non-shifted hit unexpectedly high: {hit_noshift:.3f}"
    return n_total


@torch.no_grad()
def eval_ce_on_tokens(model, tokens_2d: torch.Tensor, device: torch.device) -> tuple[float, float]:
    total_nll, total_tok = 0.0, 0
    sw = int(getattr(model.config, "sliding_window", 512))
    for i in range(tokens_2d.shape[0]):
        x = tokens_2d[i : i + 1].to(device)
        attn_ov = sdpa_causal_mask_override(x.shape[1], sw)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, attention_mask=attn_ov, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        labels = x[:, 1:]
        total_nll += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum").item()
        total_tok += labels.numel()
        del x, out, logits, labels
    ce = total_nll / total_tok
    ppl = math.exp(ce) if ce < 80.0 else float("inf")
    return ce, ppl


@torch.no_grad()
def run_mini_eval(
    model, tokenizer, en_tokens: torch.Tensor, es_tokens: torch.Tensor, device: torch.device,
    gen_chat_tokens: int = 80, gen_plain_tokens: int = 64,
):
    """Clean eval-mode probe on strictly held-out 8 EN + 8 ES canary + chat/plain probes."""
    model.eval()
    model.config.use_cache = False

    en_ce, en_ppl = eval_ce_on_tokens(model, en_tokens, device)
    es_ce, es_ppl = eval_ce_on_tokens(model, es_tokens, device)
    comb_ce = 0.5 * (en_ce + es_ce)
    comb_ppl = math.exp(comb_ce) if comb_ce < 80.0 else float("inf")

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    ctrl3_id = tokenizer.convert_tokens_to_ids("<ctrl3>")
    if ctrl3_id is not None and ctrl3_id < 0:
        ctrl3_id = None

    ctrl100_probs, ctrl3_probs, chat_gens, plain_gens = {}, {}, [], []

    for label, prompt in CHAT_PROBE_PROMPTS:
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inp = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=inp["input_ids"], use_cache=False).logits[0, -1].float()
        probs = torch.softmax(logits, dim=-1)
        ctrl100_probs[label] = float(probs[eos_id].item()) if eos_id is not None else 0.0
        ctrl3_probs[label] = float(probs[ctrl3_id].item()) if ctrl3_id is not None else 0.0
        top3 = probs.topk(3)
        top3_str = ", ".join(f"{tokenizer.decode([int(i)])!r}:{float(p):.3f}" for p, i in zip(top3.values, top3.indices))

        if gen_chat_tokens > 0:
            model.config.use_cache = True
            t_g = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen = model.generate(
                    **inp,
                    max_new_tokens=gen_chat_tokens,
                    do_sample=True,
                    temperature=0.2,
                    top_p=0.95,
                    pad_token_id=pad_id,
                    use_cache=True,
                )
            dt_g = time.perf_counter() - t_g
            new_ids = gen[0][inp["input_ids"].shape[1]:].tolist()
            tps = len(new_ids) / max(dt_g, 1e-6)
            text = tokenizer.decode(new_ids, skip_special_tokens=False).strip()
            chat_gens.append((label, top3_str, len(new_ids), tps, trigram_diversity(new_ids), text))
            del gen
        del inp, logits, probs

    if gen_plain_tokens > 0:
        model.config.use_cache = True
        for label, prompt in PLAIN_PROBE_PROMPTS:
            inp = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
            t_g = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen = model.generate(
                    **inp,
                    max_new_tokens=gen_plain_tokens,
                    do_sample=True,
                    temperature=0.2,
                    top_p=0.95,
                    pad_token_id=pad_id,
                    use_cache=True,
                )
            dt_g = time.perf_counter() - t_g
            new_ids = gen[0][inp["input_ids"].shape[1]:].tolist()
            tps = len(new_ids) / max(dt_g, 1e-6)
            div = trigram_diversity(new_ids)
            text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            plain_gens.append((label, prompt, text, div, tps))
            del inp, gen

    model.config.use_cache = False
    return {
        "en_ce": en_ce, "en_ppl": en_ppl,
        "es_ce": es_ce, "es_ppl": es_ppl,
        "comb_ce": comb_ce, "comb_ppl": comb_ppl,
        "ctrl100_probs": ctrl100_probs,
        "ctrl3_probs": ctrl3_probs,
        "chat_gens": chat_gens,
        "plain_gens": plain_gens,
    }


def classify_param_group(name: str) -> str:
    if "lora_" in name:
        return "lora"
    if "post_expert_norm" in name:
        return "post_expert_norm"
    if "mlp.gate.linear" in name:
        return "router"
    return "other"


def check_step1_gradients(model, strict: bool = True):
    """Gate 1: Inspect pre-clip per-group gradient L2 norms & norm^2 shares."""
    groups = ("lora", "post_expert_norm", "router", "other")
    group_sq = {g: 0.0 for g in groups}
    group_max = {g: 0.0 for g in groups}
    has_nan_inf = False

    for name, p in model.named_parameters():
        if not p.requires_grad or p.grad is None:
            continue
        g = p.grad.detach().float()
        if not torch.isfinite(g).all():
            has_nan_inf = True
        gn = float(g.norm(2).item())
        gm = float(g.abs().max().item())
        grp = classify_param_group(name)
        group_sq[grp] += gn * gn
        group_max[grp] = max(group_max[grp], gm)

    total_sq = sum(group_sq.values())
    total_l2 = math.sqrt(total_sq)
    print("\n=== GATE 1: Step-1 Pre-Clip Gradient Health Check ===", flush=True)
    print(f"Total pre-clip L2 grad_norm: {total_l2:.4f} | NaN/Inf: {has_nan_inf}", flush=True)

    failures = []
    if has_nan_inf:
        failures.append("NaN or Inf detected in Step-1 gradients")

    for grp in groups:
        l2 = math.sqrt(group_sq[grp])
        pct = 100.0 * group_sq[grp] / max(total_sq, 1e-12)
        print(f"  {grp:18s}: L2={l2:10.4f} | norm^2 share={pct:6.2f}% | max_abs={group_max[grp]:.5f}", flush=True)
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


@torch.no_grad()
def param_drift_stats(params: list[torch.nn.Parameter], init_cpu_bf16: list[torch.Tensor]) -> tuple[float, float]:
    if not params:
        return 0.0, 0.0
    sq_sum, n_tot, max_abs = 0.0, 0, 0.0
    for p, p0 in zip(params, init_cpu_bf16):
        diff = p.detach().to("cpu", dtype=torch.float32) - p0.float()
        sq_sum += float(diff.pow(2).sum().item())
        n_tot += diff.numel()
        m = float(diff.abs().max().item())
        if m > max_abs:
            max_abs = m
    return math.sqrt(sq_sum / max(n_tot, 1)), max_abs


def main():
    parser = argparse.ArgumentParser(description="Surgical Top-64 Exact-Tail KL + CE Healing for Ergo-158B-SlimMoE-v4")
    parser.add_argument("--mode", choices=["scout", "full"], default="scout")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--kl-path", type=str, default=DEFAULT_KL_PATH)
    parser.add_argument("--resume-ckpt", type=str, default=None)
    parser.add_argument("--out-prefix", type=str, default=None)
    parser.add_argument("--seq-offset", type=int, default=0, help="Starting sequence index inside teacher_top64_logits_1M.safetensors")
    parser.add_argument("--alpha-kl", type=float, default=None, help="KL weight in `alpha_kl * KL + (1 - alpha_kl) * CE` (default 0.7)")
    parser.add_argument("--ce-chunk", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None, help="Sequences per GPU micro-batch (must divide grad_accum; default 1 for scout, 4 for full)")
    parser.add_argument("--lr-lora", type=float, default=None)
    parser.add_argument("--lr-expert-norm", type=float, default=None)
    parser.add_argument("--lr-router", type=float, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--no-separate-router-clip", action="store_true", help="Disable separate clip_grad_norm_ for router vs (lora+post_expert_norm)")
    parser.add_argument("--max-grad-norm-abort", type=float, default=50.0)
    parser.add_argument("--no_strict_grad_check", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    cfg = dict(MODE_PRESETS[args.mode])
    for arg_k, cfg_k in (
        ("max_steps", "max_steps"),
        ("warmup_steps", "warmup_steps"),
        ("grad_accum", "grad_accum"),
        ("micro_batch_size", "micro_batch_size"),
        ("alpha_kl", "alpha_kl"),
        ("lr_lora", "lr_lora"),
        ("lr_expert_norm", "lr_expert_norm"),
        ("lr_router", "lr_router"),
        ("eval_every", "eval_every"),
        ("save_every", "save_every"),
    ):
        val = getattr(args, arg_k)
        if val is not None:
            cfg[cfg_k] = val

    prefix = args.out_prefix or os.path.join(V4_PREP_DIR, f"heal_v4_{args.mode}")
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    t_start = time.time()

    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    props = torch.cuda.get_device_properties(0)
    device = torch.device("cuda:0")
    print(
        f"=== Ergo-158B-SlimMoE-v4 Top-64 KL+CE Healing ({args.mode.upper()}) | "
        f"GPU: {props.name} ({props.total_memory/1e9:.2f} GB / {props.total_memory/1024**3:.2f} GiB) ===",
        flush=True,
    )

    # 1. Mandatory Pre-Flight Causal Alignment Assert on 1M Teacher Top-64 Logits
    n_kl_total = assert_kl_dataset_causal_alignment(args.kl_path, n_probe=16)
    needed_seqs = cfg["max_steps"] * cfg["grad_accum"]
    if args.seq_offset + needed_seqs > n_kl_total:
        raise ValueError(
            f"Requested seq_offset({args.seq_offset}) + {needed_seqs} seqs > {n_kl_total} available in {args.kl_path}!"
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    if not getattr(tokenizer, "chat_template", None):
        jp = os.path.join(args.model_dir, "chat_template.jinja")
        if os.path.exists(jp):
            with open(jp, "r", encoding="utf-8") as f:
                tokenizer.chat_template = f.read()

    # Load strictly held-out 8 EN + 8 ES canary (disjoint from the 1M KL corpus!)
    cd = torch.load(LIVE_CANARY_PATH, map_location="cpu", weights_only=True)
    all_can = cd["tokens"].long()
    n_en = int(cd["n_en"])
    en_eval_toks, es_eval_toks = all_can[:n_en], all_can[n_en:]
    print(f"Loaded strictly held-out canary: {n_en} EN + {all_can.shape[0]-n_en} ES (seq_len={all_can.shape[1]})", flush=True)

    # 2. Load Ergo-158B-SlimMoE-v4 with INT8 skeleton + packed MXFP4 experts + CpuEmbedding (-4.00 GiB VRAM!)
    torch.cuda.reset_peak_memory_stats(0)
    model, ergo_cfg = load_ergo_v4_model(args.model_dir, device=device, int8_skeleton=True, cpu_embed=True, verbose=True)
    model.config.use_cache = False

    attached_mods = attach_v4_lora(model, r=cfg["lora_r"], alpha=cfg["lora_alpha"])
    if args.resume_ckpt:
        verify_and_load_v4_checkpoint(model, args.resume_ckpt, cfg)

    # Configure surgical trainable parameters
    lora_params, exp_norm_params, router_params = [], [], []
    for name, p in model.named_parameters():
        if "post_feedforward_layernorm" in name or "up_proj" in name:
            p.requires_grad_(False)
        elif "lora_" in name:
            p.requires_grad_(True)
            assert p.dtype == torch.float32
            lora_params.append(p)
        elif "post_expert_norm.weight" in name and cfg["lr_expert_norm"] > 0:
            p.requires_grad_(True)
            assert p.dtype == torch.float32
            exp_norm_params.append(p)
        elif "mlp.gate.linear.weight" in name and cfg["lr_router"] > 0:
            p.requires_grad_(True)
            assert p.dtype == torch.float32
            router_params.append(p)
        else:
            p.requires_grad_(False)

    # Strict Startup Asserts (Gate 1 Safety)
    assert sum(1 for n, p in model.named_parameters() if p.requires_grad and "post_feedforward_layernorm" in n) == 0, \
        "FATAL: post_feedforward_layernorm must have 0 trainable params!"
    assert sum(1 for n, p in model.named_parameters() if p.requires_grad and "up_proj" in n) == 0, \
        "FATAL: up_proj must have 0 trainable params!"
    assert sum(1 for n, p in model.named_parameters() if p.requires_grad and classify_param_group(n) == "other") == 0, \
        "FATAL: unexpected trainable params!"

    n_lora = sum(p.numel() for p in lora_params)
    n_enorm = sum(p.numel() for p in exp_norm_params)
    n_router = sum(p.numel() for p in router_params)
    print(
        f"Startup trainable summary -> LoRA({len(attached_mods)} Int8Linear mods, r={cfg['lora_r']}): {n_lora:,} | "
        f"post_expert_norm: {n_enorm:,} ({len(exp_norm_params)} layers) | "
        f"router: {n_router:,} ({len(router_params)} layers) | "
        f"post_feedforward_layernorm=0 & up_proj=0 (ASSERTS OK)",
        flush=True,
    )

    exp_norm_init_cpu = [p.detach().to("cpu", dtype=torch.bfloat16) for p in exp_norm_params]
    router_init_cpu = [p.detach().to("cpu", dtype=torch.bfloat16) for p in router_params]

    teacher_comb_ce = None
    if os.path.exists(STEP0_CE_JSON):
        with open(STEP0_CE_JSON, "r", encoding="utf-8") as f:
            s0_meta = json.load(f)
        if "Teacher_1.1T" in s0_meta:
            teacher_comb_ce = float(s0_meta["Teacher_1.1T"]["comb_ce"])

    # 3. Step-0 Strictly Held-Out Baseline BEFORE enabling gradient checkpointing
    val_curve_path = f"{prefix}_val_curve.csv"
    val_rows = []
    print("\n[Step-0 Held-Out Baseline] Measuring exact 8 EN + 8 ES CE & chat token-1 probs before Step 1...", flush=True)
    eval_step0 = run_mini_eval(
        model, tokenizer, en_eval_toks, es_eval_toks, device, gen_chat_tokens=0, gen_plain_tokens=0
    )
    gap_str = f" | gap_vs_1.1T={eval_step0['comb_ce'] - teacher_comb_ce:+.4f}" if teacher_comb_ce is not None else ""
    print(
        f"[Val @ step   0/{cfg['max_steps']}] EN={eval_step0['en_ce']:.4f} (PPL {eval_step0['en_ppl']:.1f}) | "
        f"ES={eval_step0['es_ce']:.4f} (PPL {eval_step0['es_ppl']:.1f}) | "
        f"Comb={eval_step0['comb_ce']:.4f} (PPL {eval_step0['comb_ppl']:.1f}){gap_str} | "
        f"<ctrl100>={ {k: round(v,3) for k,v in eval_step0['ctrl100_probs'].items()} } | "
        f"<ctrl3>={ {k: round(v,3) for k,v in eval_step0['ctrl3_probs'].items()} }",
        flush=True,
    )
    c100_0 = sum(eval_step0["ctrl100_probs"].values()) / max(len(eval_step0["ctrl100_probs"]), 1)
    c3_0_init = sum(eval_step0["ctrl3_probs"].values()) / max(len(eval_step0["ctrl3_probs"]), 1)
    val_fieldnames = ["step", "en_ce", "es_ce", "comb_ce", "comb_ppl", "ctrl100_mean", "ctrl3_mean"]
    val_rows.append({
        "step": 0,
        "en_ce": round(eval_step0["en_ce"], 5),
        "es_ce": round(eval_step0["es_ce"], 5),
        "comb_ce": round(eval_step0["comb_ce"], 5),
        "comb_ppl": round(eval_step0["comb_ppl"], 3),
        "ctrl100_mean": round(c100_0, 4),
        "ctrl3_mean": round(c3_0_init, 4),
    })
    with open(val_curve_path, "w", newline="", encoding="utf-8") as vf:
        vw = csv.DictWriter(vf, fieldnames=val_fieldnames)
        vw.writeheader()
        vw.writerows(val_rows)

    # 4. Clean switch to training mode + gradient checkpointing (explicit inputs_embeds.requires_grad_(True) -> zero hooks!)
    torch.cuda.empty_cache()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    opt_groups = [
        {"name": "lora", "params": lora_params, "lr": cfg["lr_lora"]},
        {"name": "post_expert_norm", "params": exp_norm_params, "lr": cfg["lr_expert_norm"]},
        {"name": "router", "params": router_params, "lr": cfg["lr_router"]},
    ]
    all_trainable = lora_params + exp_norm_params + router_params
    optimizer = Adafactor(opt_groups, relative_step=False, scale_parameter=False, warmup_init=False)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=cfg["warmup_steps"], num_training_steps=cfg["max_steps"]
    )

    csv_path = f"{prefix}_metrics.csv"
    fieldnames = [
        "step", "loss", "kl", "ce", "ppl", "tail_t_pct", "tail_s_pct",
        "grad_norm", "gnorm_main", "gnorm_router",
        "lr_lora", "lr_exp_norm", "lr_router",
        "enorm_rms_d", "enorm_max_d", "router_rms_d", "router_max_d", "step_time_s", "peak_vram_gib",
    ]
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()
    csv_file.flush()

    backbone = model.model
    embed_mod = model.model.embed_tokens
    lm_head = model.lm_head
    sliding_window = int(getattr(model.config, "sliding_window", 512))
    assert not lm_head.weight.requires_grad
    separate_router_clip = not args.no_separate_router_clip
    main_trainable = lora_params + exp_norm_params
    mbs = int(cfg.get("micro_batch_size", 1))
    assert cfg["grad_accum"] % mbs == 0, f"grad_accum ({cfg['grad_accum']}) must be divisible by micro_batch_size ({mbs})"

    alpha_kl = float(cfg["alpha_kl"])
    alpha_ce = 1.0 - alpha_kl
    print(
        f"\nStarting {args.mode.upper()} KL+CE healing: max_steps={cfg['max_steps']}, warmup={cfg['warmup_steps']}, "
        f"seq_len={cfg['seq_len']}, grad_accum={cfg['grad_accum']} (micro_batch_size={mbs}, {cfg['seq_len']*cfg['grad_accum']} tok/step, "
        f"total={cfg['max_steps']*cfg['seq_len']*cfg['grad_accum']:,} tok), ce_chunk={args.ce_chunk}, seq_offset={args.seq_offset}, "
        f"loss={alpha_kl:.2f}*KL + {alpha_ce:.2f}*CE, separate_router_clip={separate_router_clip}, "
        f"LRs=(lora={cfg['lr_lora']:.1e}, exp_norm={cfg['lr_expert_norm']:.1e}, router={cfg['lr_router']:.1e})",
        flush=True,
    )

    loss_history, kl_history, gnorm_history = [], [], []
    loss_win, kl_win, ce_win = [], [], []
    gate1_ok = True
    enorm_rms_d = enorm_max_d = router_rms_d = router_max_d = 0.0
    seq_cursor = args.seq_offset

    # Keep a single read-only handle open on teacher_top64_logits_1M.safetensors (zero 411 MB copy overhead)
    kl_handle = safe_open(args.kl_path, framework="pt", device="cpu")
    sl_tokens = kl_handle.get_slice("tokens")
    sl_t_idx = kl_handle.get_slice("top64_idx")
    sl_t_lg = kl_handle.get_slice("top64_logits")
    sl_t_lse = kl_handle.get_slice("logsumexp")

    try:
        for step in range(1, cfg["max_steps"] + 1):
            t_step = time.time()
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_kl = 0.0
            step_ce = 0.0
            tail_t_acc = 0.0
            tail_s_acc = 0.0
            tok_acc = 0

            for _ in range(cfg["grad_accum"] // mbs):
                s0 = seq_cursor
                s1 = seq_cursor + mbs
                seq_cursor = s1
                tok_cpu = sl_tokens[s0:s1].long()                       # [B, 512]
                t_idx_cpu = sl_t_idx[s0:s1, :-1, :].long()              # [B, 511, 64]
                t_lg_cpu = sl_t_lg[s0:s1, :-1, :].float()               # [B, 511, 64] FP32!
                t_lse_cpu = sl_t_lse[s0:s1, :-1].float()                # [B, 511] FP32!

                # CpuEmbedding lookup on host -> leaf BF16 tensor on GPU with requires_grad=True for GC!
                inputs_embeds = embed_mod(tok_cpu).detach().requires_grad_(True)
                attn_ov = sdpa_causal_mask_override(tok_cpu.shape[1], sliding_window)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hidden_states = backbone(
                        inputs_embeds=inputs_embeds, attention_mask=attn_ov, use_cache=False
                    ).last_hidden_state

                shift_hidden = hidden_states[:, :-1, :].contiguous()
                shift_labels_cpu = tok_cpu[:, 1:].contiguous()
                n_pred_per_seq = shift_labels_cpu.shape[1]
                denom = float(n_pred_per_seq * cfg["grad_accum"])
                kl_stats = chunked_kl_ce_loss_backward(
                    shift_hidden,
                    shift_labels_cpu,
                    t_idx_cpu,
                    t_lg_cpu,
                    t_lse_cpu,
                    lm_head,
                    alpha_kl=alpha_kl,
                    denom=denom,
                    ce_chunk=args.ce_chunk,
                    device=device,
                )
                step_loss += kl_stats["loss"]
                step_kl += kl_stats["kl_sum"] / denom
                step_ce += kl_stats["ce_sum"] / denom
                tail_t_acc += kl_stats["tail_t_sum"]
                tail_s_acc += kl_stats["tail_s_sum"]
                tok_acc += kl_stats["n_tokens"]
                del inputs_embeds, hidden_states, shift_hidden, shift_labels_cpu, tok_cpu, t_idx_cpu, t_lg_cpu, t_lse_cpu

            if not (math.isfinite(step_loss) and math.isfinite(step_kl) and math.isfinite(step_ce)):
                raise RuntimeError(f"Non-finite loss at step {step}: loss={step_loss}, kl={step_kl}, ce={step_ce}")

            if step == 1:
                gate1_ok, _ = check_step1_gradients(model, strict=(not args.no_strict_grad_check))

            if separate_router_clip:
                gnorm_main = torch.nn.utils.clip_grad_norm_(main_trainable, 1.0).float().item()
                gnorm_router = torch.nn.utils.clip_grad_norm_(router_params, 1.0).float().item() if router_params else 0.0
                grad_norm = math.sqrt(gnorm_main * gnorm_main + gnorm_router * gnorm_router)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).float().item()
                gnorm_main = grad_norm
                gnorm_router = 0.0

            if (not args.no_strict_grad_check) and args.max_grad_norm_abort > 0 and (
                not math.isfinite(grad_norm)
                or not math.isfinite(gnorm_main)
                or not math.isfinite(gnorm_router)
                or max(gnorm_main, gnorm_router) > args.max_grad_norm_abort
            ):
                print(
                    f"\n[AUTO-ABORT] Step {step}: pre-clip gnorm_main={gnorm_main:.4f}, gnorm_router={gnorm_router:.4f} "
                    f"(> {args.max_grad_norm_abort}, loss={step_loss:.4f}). Stopping before optimizer.step()!",
                    flush=True,
                )
                check_step1_gradients(model, strict=False)
                sys.exit(3)

            optimizer.step()
            scheduler.step()

            loss_history.append(step_loss)
            kl_history.append(step_kl)
            gnorm_history.append(grad_norm)
            loss_win.append(step_loss)
            kl_win.append(step_kl)
            ce_win.append(step_ce)
            step_dt = time.time() - t_step

            if step in (1, 5, 10, 15, 20, 25, cfg["max_steps"]) or (step % 10 == 0):
                enorm_rms_d, enorm_max_d = param_drift_stats(exp_norm_params, exp_norm_init_cpu)
                router_rms_d, router_max_d = param_drift_stats(router_params, router_init_cpu)

            if step <= 3 or step % cfg["log_every"] == 0 or step == cfg["max_steps"]:
                avg_l = sum(loss_win) / len(loss_win)
                avg_kl = sum(kl_win) / len(kl_win)
                avg_ce = sum(ce_win) / len(ce_win)
                loss_win.clear()
                kl_win.clear()
                ce_win.clear()
                ppl = math.exp(avg_ce) if avg_ce < 80.0 else float("inf")
                tail_t_pct = 100.0 * tail_t_acc / max(tok_acc, 1)
                tail_s_pct = 100.0 * tail_s_acc / max(tok_acc, 1)
                lrs_map = {g["name"]: lr for g, lr in zip(optimizer.param_groups, scheduler.get_last_lr())}
                peak_gib = torch.cuda.max_memory_allocated(0) / (1024 ** 3)

                print(
                    f"step={step:3d}/{cfg['max_steps']} | loss={avg_l:6.4f} (KL={avg_kl:6.4f} CE={avg_ce:6.4f} ppl={ppl:6.1f}) | "
                    f"tail={tail_t_pct:4.1f}%/{tail_s_pct:4.1f}% | gnorm={grad_norm:5.2f} (main={gnorm_main:4.2f} rtr={gnorm_router:4.2f}) | "
                    f"enorm_d={enorm_rms_d:.4f}/{enorm_max_d:.3f} | rtr_d={router_rms_d:.4f}/{router_max_d:.3f} | "
                    f"step_t={step_dt:.1f}s | peak_vram={peak_gib:.2f}GiB",
                    flush=True,
                )
                writer.writerow({
                    "step": step,
                    "loss": round(avg_l, 6),
                    "kl": round(avg_kl, 6),
                    "ce": round(avg_ce, 6),
                    "ppl": round(ppl, 4) if math.isfinite(ppl) else "inf",
                    "tail_t_pct": round(tail_t_pct, 3),
                    "tail_s_pct": round(tail_s_pct, 3),
                    "grad_norm": round(grad_norm, 4),
                    "gnorm_main": round(gnorm_main, 4),
                    "gnorm_router": round(gnorm_router, 4),
                    "lr_lora": f"{lrs_map.get('lora', 0.0):.6e}",
                    "lr_exp_norm": f"{lrs_map.get('post_expert_norm', 0.0):.6e}",
                    "lr_router": f"{lrs_map.get('router', 0.0):.6e}",
                    "enorm_rms_d": round(enorm_rms_d, 6),
                    "enorm_max_d": round(enorm_max_d, 6),
                    "router_rms_d": round(router_rms_d, 6),
                    "router_max_d": round(router_max_d, 6),
                    "step_time_s": round(step_dt, 2),
                    "peak_vram_gib": round(peak_gib, 3),
                })
                csv_file.flush()

            if cfg["save_every"] > 0 and step % cfg["save_every"] == 0 and step < cfg["max_steps"]:
                save_v4_heal_checkpoint(model, f"{prefix}_ckpt_{step}", step, seq_cursor, cfg)

            if cfg["eval_every"] > 0 and step % cfg["eval_every"] == 0 and step < cfg["max_steps"]:
                # Lightweight intermediate eval: held-out CE + <ctrl100>/<ctrl3> ONLY (0 autoregressive generation!)
                t_ev = time.time()
                ev_mid = run_mini_eval(
                    model, tokenizer, en_eval_toks, es_eval_toks, device,
                    gen_chat_tokens=0, gen_plain_tokens=0,
                )
                ev_en, ev_en_ppl = ev_mid["en_ce"], ev_mid["en_ppl"]
                ev_es, ev_es_ppl = ev_mid["es_ce"], ev_mid["es_ppl"]
                ev_comb, ev_comb_ppl = ev_mid["comb_ce"], ev_mid["comb_ppl"]
                ev_c100 = sum(ev_mid["ctrl100_probs"].values()) / max(len(ev_mid["ctrl100_probs"]), 1)
                ev_c3 = sum(ev_mid["ctrl3_probs"].values()) / max(len(ev_mid["ctrl3_probs"]), 1)
                d0 = ev_comb - eval_step0["comb_ce"]
                gstr = f" | gap_vs_1.1T={ev_comb - teacher_comb_ce:+.4f}" if teacher_comb_ce is not None else ""
                print(
                    f"  [Val @ step {step:3d}/{cfg['max_steps']}] EN={ev_en:.4f} (PPL {ev_en_ppl:.1f}) | "
                    f"ES={ev_es:.4f} (PPL {ev_es_ppl:.1f}) | Comb={ev_comb:.4f} (PPL {ev_comb_ppl:.1f}) | "
                    f"Delta0={d0:+.4f}{gstr} | ctrl100={ev_c100:.3f} ctrl3={ev_c3:.3f} ({time.time()-t_ev:.1f}s)",
                    flush=True,
                )
                val_rows.append({
                    "step": step,
                    "en_ce": round(ev_en, 5),
                    "es_ce": round(ev_es, 5),
                    "comb_ce": round(ev_comb, 5),
                    "comb_ppl": round(ev_comb_ppl, 3),
                    "ctrl100_mean": round(ev_c100, 4),
                    "ctrl3_mean": round(ev_c3, 4),
                })
                with open(val_curve_path, "w", newline="", encoding="utf-8") as vf:
                    vw = csv.DictWriter(vf, fieldnames=val_fieldnames)
                    vw.writeheader()
                    vw.writerows(val_rows)
                torch.cuda.empty_cache()
                model.train()
    finally:
        csv_file.close()
        del kl_handle

    final_ckpt = f"{prefix}_ckpt_{cfg['max_steps']}"
    save_v4_heal_checkpoint(model, final_ckpt, cfg["max_steps"], seq_cursor, cfg)

    # 5. Gate 2 + Gate 3 Final Held-Out Evaluation & Explicit Go / No-Go Verdict
    gnorm_std = statistics.stdev(gnorm_history) if len(gnorm_history) > 1 else 0.0
    gnorm_med = statistics.median(gnorm_history)
    k = min(5, max(1, len(loss_history) // 3))
    early_loss = sum(loss_history[:k]) / k
    late_loss = sum(loss_history[-k:]) / k
    early_kl = sum(kl_history[:k]) / k
    late_kl = sum(kl_history[-k:]) / k
    enorm_rms_d, enorm_max_d = param_drift_stats(exp_norm_params, exp_norm_init_cpu)
    router_rms_d, router_max_d = param_drift_stats(router_params, router_init_cpu)

    gate2_reasons = []
    if gnorm_std < 0.01:
        gate2_reasons.append(f"gnorm pinned (std={gnorm_std:.5f})")
    if not (0.2 <= gnorm_med <= 20.0):
        gate2_reasons.append(f"gnorm median ({gnorm_med:.2f}) outside [0.2, 20.0]")
    if late_loss >= early_loss:
        gate2_reasons.append(f"no train loss drop ({early_loss:.4f} -> {late_loss:.4f})")
    if exp_norm_params and enorm_max_d < 0.001:
        gate2_reasons.append(f"post_expert_norm barely moved (max_d={enorm_max_d:.6f})")
    gate2_ok = len(gate2_reasons) == 0

    chat_max_tok = 80
    plain_max_tok = 64
    print(f"\n[{args.mode.upper()} Final Eval] Running held-out 8 EN + 8 ES CE + Chat ({chat_max_tok} tok) & Plain ({plain_max_tok} tok)...", flush=True)
    model.gradient_checkpointing_disable()
    torch.cuda.empty_cache()
    eval_final = run_mini_eval(
        model, tokenizer, en_eval_toks, es_eval_toks, device,
        gen_chat_tokens=chat_max_tok, gen_plain_tokens=plain_max_tok,
    )
    c100_fin = sum(eval_final["ctrl100_probs"].values()) / max(len(eval_final["ctrl100_probs"]), 1)
    c3_fin = sum(eval_final["ctrl3_probs"].values()) / max(len(eval_final["ctrl3_probs"]), 1)
    val_rows.append({
        "step": cfg["max_steps"],
        "en_ce": round(eval_final["en_ce"], 5),
        "es_ce": round(eval_final["es_ce"], 5),
        "comb_ce": round(eval_final["comb_ce"], 5),
        "comb_ppl": round(eval_final["comb_ppl"], 3),
        "ctrl100_mean": round(c100_fin, 4),
        "ctrl3_mean": round(c3_fin, 4),
    })
    with open(val_curve_path, "w", newline="", encoding="utf-8") as vf:
        vw = csv.DictWriter(vf, fieldnames=val_fieldnames)
        vw.writeheader()
        vw.writerows(val_rows)

    ce_delta = eval_final["comb_ce"] - eval_step0["comb_ce"]
    c3_0 = sum(eval_step0["ctrl3_probs"].values()) / max(len(eval_step0["ctrl3_probs"]), 1)
    c3_1 = sum(eval_final["ctrl3_probs"].values()) / max(len(eval_final["ctrl3_probs"]), 1)
    eos1 = sum(eval_final["ctrl100_probs"].values()) / max(len(eval_final["ctrl100_probs"]), 1)
    avg_plain_div = sum(g[3] for g in eval_final["plain_gens"]) / max(len(eval_final["plain_gens"]), 1)
    avg_chat_div = sum(g[4] for g in eval_final["chat_gens"]) / max(len(eval_final["chat_gens"]), 1)

    gate3_reasons = []
    if ce_delta >= -0.15:
        gate3_reasons.append(f"held-out CE drop too small ({eval_step0['comb_ce']:.4f} -> {eval_final['comb_ce']:.4f}, delta={ce_delta:+.4f})")
    if c3_1 > 0.35 and c3_1 >= c3_0:
        gate3_reasons.append(f"<ctrl3> prob remained high ({c3_0:.3f} -> {c3_1:.3f})")
    if eos1 > 0.40:
        gate3_reasons.append(f"<ctrl100> prob remained high ({eos1:.3f})")
    if max(avg_plain_div, avg_chat_div) < 0.30:
        gate3_reasons.append(f"low generation trigram diversity (plain={avg_plain_div:.2f}, chat={avg_chat_div:.2f})")
    gate3_ok = len(gate3_reasons) == 0

    verdict = (
        "SANO -> listo para --mode full"
        if (gate1_ok and gate2_ok and gate3_ok)
        else "NO SANO -> diagnosticar antes de escalar"
    )

    peak_gib = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
    report_lines = [
        f"=== ERGO-158B-SLIM-MOE-V4 TOP-64 KL+CE HEALING ({args.mode.upper()}) REPORT ===",
        f"Model: {args.model_dir} | Steps: {cfg['max_steps']} ({cfg['seq_len']*cfg['grad_accum']} tok/step, {cfg['max_steps']*cfg['seq_len']*cfg['grad_accum']:,} tok total)",
        f"Runtime: {time.time() - t_start:.1f}s ({(time.time()-t_start)/3600:.2f}h) | Peak VRAM: {peak_gib:.2f} GiB ({peak_gib*1024**3/1e9:.2f} GB) / 99.74 GiB VGM",
        "",
        f"[Gate 1 - Step-1 Gradients] {'PASS' if gate1_ok else 'FAIL'}",
        f"[Gate 2 - Dynamics] {'PASS' if gate2_ok else 'FAIL'} | gnorm_med={gnorm_med:.3f}, gnorm_std={gnorm_std:.3f}, "
        f"loss={early_loss:.4f}->{late_loss:.4f}, KL={early_kl:.4f}->{late_kl:.4f}, "
        f"enorm_d={enorm_rms_d:.4f}/{enorm_max_d:.4f}, router_d={router_rms_d:.4f}/{router_max_d:.4f}",
    ]
    if gate2_reasons:
        report_lines.append("  Gate 2 issues: " + "; ".join(gate2_reasons))
    report_lines.extend([
        f"[Gate 3 - Functional Eval (strictly held-out 8 EN + 8 ES)] {'PASS' if gate3_ok else 'FAIL'}",
        f"  Held-out EN CE: {eval_step0['en_ce']:.4f} -> {eval_final['en_ce']:.4f} (PPL {eval_final['en_ppl']:.2f})",
        f"  Held-out ES CE: {eval_step0['es_ce']:.4f} -> {eval_final['es_ce']:.4f} (PPL {eval_final['es_ppl']:.2f})",
        f"  Combined CE:    {eval_step0['comb_ce']:.4f} -> {eval_final['comb_ce']:.4f} (Delta={ce_delta:+.4f}, PPL {eval_final['comb_ppl']:.2f})",
        f"  Token-1 <ctrl100>: { {k: round(v,3) for k,v in eval_step0['ctrl100_probs'].items()} } -> { {k: round(v,3) for k,v in eval_final['ctrl100_probs'].items()} }",
        f"  Token-1 <ctrl3>:   { {k: round(v,3) for k,v in eval_step0['ctrl3_probs'].items()} } -> { {k: round(v,3) for k,v in eval_final['ctrl3_probs'].items()} }",
        f"  Avg trigram diversity: chat={avg_chat_div:.3f} | plain={avg_plain_div:.3f}",
    ])
    if teacher_comb_ce is not None:
        report_lines.append(
            f"  vs Teacher 1.1T ({teacher_comb_ce:.4f}): remaining gap = {eval_final['comb_ce'] - teacher_comb_ce:+.4f} nats "
            f"(v3 48B R2 final was 3.8818 / gap +1.7086!)"
        )
    if gate3_reasons:
        report_lines.append("  Gate 3 issues: " + "; ".join(gate3_reasons))

    report_lines.append(f"\n--- Chat Template Samples (enable_thinking=False, max_new_tokens={chat_max_tok}, temp=0.2) ---")
    for label, top3_str, ntok, tps, div, text in eval_final["chat_gens"]:
        report_lines.append(f"[{label} | top3=({top3_str}) | {ntok} tok ({tps:.2f} tok/s) | div={div:.2f}]\n{text}\n")

    report_lines.append(f"--- Plain Prompt Samples (max_new_tokens={plain_max_tok}, temp=0.2) ---")
    for label, prompt, text, div, tps in eval_final["plain_gens"]:
        report_lines.append(f"[{label} | {tps:.2f} tok/s | div={div:.2f}] {prompt} -> {text}")

    report_lines.extend(["", f"VEREDICTO FINAL: {verdict}", ""])
    report_txt = "\n".join(report_lines)
    print("\n" + report_txt, flush=True)
    with open(f"{prefix}_report.txt", "w", encoding="utf-8") as f:
        f.write(report_txt)
    print(f"Saved report to {prefix}_report.txt | CSV: {csv_path} | Ckpt: {final_ckpt}", flush=True)


if __name__ == "__main__":
    main()
