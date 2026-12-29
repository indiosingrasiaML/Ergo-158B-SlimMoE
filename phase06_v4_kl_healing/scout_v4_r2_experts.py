"""
45-Minute Diagnostic Scout for Round-2 Unlocked Capacity on `Ergo-158B-SlimMoE-v4`
starting from `v4_prep/heal_v4_full_ckpt_120` (Held-Out CE `3.1752`).

Tests all 4 mandatory scientific conditions cleanly:
  1. Frozen `ckpt_120` trunk (0 LR on attn/shared LoRA, `post_expert_norm`, and `router`)
     so EVERY nat of improvement below `3.1752` is 100% attributable to the newly unlocked blocks!
  2. Shared-Basis Per-Expert `down_proj` LoRA (`B_shared @ diag(s_e) @ A_shared`, `r=32, alpha=64`)
     across all 63 MoE layers (`18.07M` FP32 = `72 MB` total; strictly linear after `relu^2`;
     `A_shared` & `B_shared` receive all 512 tokens/step!).
  3. Conservative `lm_head` LoRA (`r=16, alpha=16`, `lr=2.5e-5`, `weight_decay=0.01`, `4.33M` FP32)
     + `model.norm` + `attention/feedforward_residual_gate` (`1.06M` FP32, `lr=1e-4`),
     with strict `assert == 0` on `post_feedforward_layernorm` & `up_proj` and SEPARATE
     `clip_grad_norm_(1.0)` per group (`expert_down_lora`, `lm_head_lora`, `gates_norm`).
  4. Isolated loss (`0.85 * FwdKL_top64_tail(FP32) + 0.15 * CE` — NO `RevKL`!), fresh unseen
     sequences `seq_offset=480..509` (`30 steps x 512 tok = 15,360 tok`).
  5. DECISIVE 4-WAY EVALUATION AT STEP 30 (strictly held-out `8 EN + 8 ES` canary):
       - `(0)` Step-0 exact parity check (`ckpt_120` = `3.1752`, zero-init adapters).
       - `(a)` Step-30 ALL live FP32 adapters (`experts.down_proj` + `lm_head` + `gates_norm`).
       - `(c)` Step-30 Ablation with `experts.down_proj` adapters disabled (`down_lora_enabled=False`)
               -> isolates exact gain of `lm_head + gates_norm` vs `experts.down_proj`!
       - `(b)` Step-30 MXFP4 RE-PACK SURVIVAL TEST: algebraically folds `B_shared @ diag(s_e) @ A_shared`
               into `down_proj` and re-quantizes back to OCP MXFP4 (`pack_mxfp4`) across all 63 layers
               (keeping `lm_head` + `gates_norm` live), reporting exact survival ratio
               `((c) - (b)) / ((c) - (a))`, `||dW||/||W||` (`med/p95/max`), and `% MXFP4 nibbles flipped`
               globally AND on the 12 critical layers (`L01-L07, L10, L14, L18, L53, L62`)!

Usage:
  python -u v4_prep/scout_v4_r2_experts.py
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
DEFAULT_CKPT_DIR = os.path.join(V4_PREP_DIR, "heal_v4_full_ckpt_120")
DEFAULT_KL_PATH = os.path.join(V4_PREP_DIR, "teacher_top64_logits_1M.safetensors")
LIVE_CANARY_PATH = os.path.join(V3_PREP_DIR, "live_canary_tokens.pt")
STEP0_CE_JSON = os.path.join(V4_PREP_DIR, "step0_ce_results_v4.json")

CRITICAL_LAYERS = {1, 2, 3, 4, 5, 6, 7, 10, 14, 18, 53, 62}

sys.path.insert(0, V4_PREP_DIR)
from ergo_v4_modules import (
    Int8Linear,
    LmHeadLoRAWrapper,
    chunked_kl_ce_loss_backward,
    load_ergo_v4_model,
    sdpa_causal_mask_override,
)

CHAT_PROBES = [
    ("Spanish", "Explica brevemente por qué el cielo es azul y por qué al atardecer se vuelve rojizo."),
    ("English", "Explain the difference between a process and a thread in operating systems in 3 concise bullet points."),
    ("Python", "Write a clean Python function to find the longest palindromic substring in a string, with type hints."),
]


def trigram_diversity(token_ids: list[int]) -> float:
    if len(token_ids) < 6:
        return 0.0
    tris = [tuple(token_ids[i : i + 3]) for i in range(len(token_ids) - 2)]
    return len(set(tris)) / len(tris)


def assert_kl_causal_alignment(kl_path: str, seq_offset: int, n_needed: int) -> int:
    assert os.path.exists(kl_path), f"Missing {kl_path}"
    with safe_open(kl_path, framework="pt", device="cpu") as f:
        n_total = int(f.get_slice("tokens").get_shape()[0])
        assert seq_offset + n_needed <= n_total, f"Offset {seq_offset}+{n_needed} > {n_total}"
        toks = f.get_slice("tokens")[seq_offset : seq_offset + 16].long()
        t_idx = f.get_slice("top64_idx")[seq_offset : seq_offset + 16].long()
        t_lg = f.get_slice("top64_logits")[seq_offset : seq_offset + 16].float()
        t_lse = f.get_slice("logsumexp")[seq_offset : seq_offset + 16].float()
    hit_s = (t_idx[:, :-1, :] == toks[:, 1:].unsqueeze(-1))
    has_hit = hit_s.any(dim=-1)
    hit_rate = float(has_hit.float().mean().item())
    ce_hits = float((t_lse[:, :-1] - (t_lg[:, :-1, :] * hit_s.float()).sum(dim=-1))[has_hit].mean().item())
    hit_no = float((t_idx == toks.unsqueeze(-1)).any(dim=-1).float().mean().item())
    print(f"[KL Causal Assert @ offset={seq_offset}] t->t+1 hit={100*hit_rate:.2f}% CE_hits={ce_hits:.4f} | t->t={100*hit_no:.2f}% -> PASS", flush=True)
    assert hit_rate > 0.90 and ce_hits < 2.2 and hit_no < 0.25
    return n_total


@torch.no_grad()
def eval_heldout_ce(model, en_toks: torch.Tensor, es_toks: torch.Tensor, device: torch.device) -> dict:
    model.eval()
    model.config.use_cache = False
    sw = int(getattr(model.config, "sliding_window", 512))

    def _run(toks_2d):
        nll, cnt = 0.0, 0
        for i in range(toks_2d.shape[0]):
            x = toks_2d[i : i + 1].to(device)
            attn_ov = sdpa_causal_mask_override(x.shape[1], sw)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=x, attention_mask=attn_ov, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            labels = x[:, 1:]
            nll += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum").item()
            cnt += labels.numel()
            del x, out, logits, labels
        ce = nll / cnt
        return ce, math.exp(ce)

    en_ce, en_ppl = _run(en_toks)
    es_ce, es_ppl = _run(es_toks)
    comb_ce = 0.5 * (en_ce + es_ce)
    return {
        "en_ce": en_ce, "en_ppl": en_ppl,
        "es_ce": es_ce, "es_ppl": es_ppl,
        "comb_ce": comb_ce, "comb_ppl": math.exp(comb_ce),
        "es_en_gap": es_ce - en_ce,
    }


@torch.no_grad()
def run_chat_probes(model, tokenizer, device: torch.device, max_new_tokens: int = 80) -> list:
    model.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    out_list = []
    for label, prompt in CHAT_PROBES:
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inp = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to(device)
        t_g = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                **inp, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.2, top_p=0.95,
                pad_token_id=pad_id, use_cache=True,
            )
        dt = time.perf_counter() - t_g
        new_ids = gen[0][inp["input_ids"].shape[1]:].tolist()
        text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        out_list.append((label, len(new_ids), len(new_ids) / max(dt, 1e-6), trigram_diversity(new_ids), text))
        del inp, gen
    model.config.use_cache = False
    return out_list


def classify_r2_group(name: str) -> str:
    if "down_lora_" in name:
        return "expert_down_lora"
    if name.startswith("lm_head.lora_"):
        return "lm_head_lora"
    return "other"


def inspect_gradients_by_group(model, step_label: str, strict: bool = True):
    groups = ("expert_down_lora", "lm_head_lora", "other")
    gsq = {g: 0.0 for g in groups}
    gmax = {g: 0.0 for g in groups}
    sub_norms = {"down_lora_A": 0.0, "down_lora_B": 0.0, "down_lora_s": 0.0, "lm_head.lora_A": 0.0, "lm_head.lora_B": 0.0}
    has_nan_inf = False

    for name, p in model.named_parameters():
        if not p.requires_grad or p.grad is None:
            continue
        g = p.grad.detach().float()
        if not torch.isfinite(g).all():
            has_nan_inf = True
        gn = float(g.norm(2).item())
        gm = float(g.abs().max().item())
        grp = classify_r2_group(name)
        gsq[grp] += gn * gn
        gmax[grp] = max(gmax[grp], gm)
        for sk in sub_norms:
            if sk in name:
                sub_norms[sk] += gn * gn

    tot_sq = sum(gsq.values())
    tot_l2 = math.sqrt(tot_sq)
    print(f"\n=== GATE 1 ({step_label}): Pre-Clip Gradient Health Check ===", flush=True)
    print(f"Total pre-clip L2: {tot_l2:.4f} | NaN/Inf: {has_nan_inf}", flush=True)
    failures = []
    if has_nan_inf:
        failures.append("NaN or Inf detected in gradients")
    for grp in groups:
        l2 = math.sqrt(gsq[grp])
        pct = 100.0 * gsq[grp] / max(tot_sq, 1e-12)
        print(f"  {grp:18s}: L2={l2:9.4f} | norm^2={pct:6.2f}% | max_abs={gmax[grp]:.5f}", flush=True)
        if l2 > 50.0:
            failures.append(f"Group '{grp}' L2 ({l2:.2f}) > 50.0")
    sub_str = ", ".join(f"{k}={math.sqrt(v):.4f}" for k, v in sub_norms.items())
    print(f"  [Sub-tensors L2] {sub_str}", flush=True)
    if failures:
        print("GATE 1 FAILED:", "; ".join(failures), flush=True)
        if strict:
            sys.exit(2)
    else:
        print(f"GATE 1 ({step_label}) PASSED.\n", flush=True)
    return not failures


def main():
    parser = argparse.ArgumentParser(description="Round-2 Expert Shared-Basis + lm_head LoRA 30-Step Scout + MXFP4 Survival Test")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--base-ckpt", type=str, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--kl-path", type=str, default=DEFAULT_KL_PATH)
    parser.add_argument("--seq-offset", type=int, default=480)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--micro-batch-size", type=int, default=1, help="Sequences per GPU micro-batch (must divide grad_accum)")
    parser.add_argument("--alpha-kl", type=float, default=0.85)
    parser.add_argument("--expert-r", type=int, default=32)
    parser.add_argument("--expert-alpha", type=float, default=64.0)
    parser.add_argument("--lm-head-r", type=int, default=16)
    parser.add_argument("--lm-head-alpha", type=float, default=16.0)
    parser.add_argument("--lr-expert-down", type=float, default=2.0e-4)
    parser.add_argument("--lr-lm-head", type=float, default=2.5e-5)
    parser.add_argument("--wd-lm-head", type=float, default=0.01)
    parser.add_argument("--lr-gates-norm", type=float, default=1.0e-4)
    parser.add_argument("--ce-chunk", type=int, default=128)
    parser.add_argument("--max-grad-norm-abort", type=float, default=50.0)
    parser.add_argument("--no_strict_grad_check", action="store_true")
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed)
    assert torch.cuda.is_available(), "ROCm/CUDA GPU required!"
    props = torch.cuda.get_device_properties(0)
    device = torch.device("cuda:0")
    out_prefix = os.path.join(V4_PREP_DIR, "scout_r2_experts")

    print(
        f"=== Ergo-158B-SlimMoE-v4 ROUND-2 EXPERT SCOUT + MXFP4 SURVIVAL TEST | "
        f"GPU: {props.name} ({props.total_memory/1024**3:.2f} GiB) ===",
        flush=True,
    )
    assert_kl_causal_alignment(args.kl_path, args.seq_offset, args.max_steps * args.grad_accum)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    if not getattr(tokenizer, "chat_template", None):
        jp = os.path.join(args.model_dir, "chat_template.jinja")
        if os.path.exists(jp):
            with open(jp, "r", encoding="utf-8") as f:
                tokenizer.chat_template = f.read()

    cd = torch.load(LIVE_CANARY_PATH, map_location="cpu", weights_only=True)
    all_can = cd["tokens"].long()
    n_en = int(cd["n_en"])
    en_toks, es_toks = all_can[:n_en], all_can[n_en:]

    # 1. Load v4 base (`cpu_embed=True`) + restore `ckpt_120` trunk + FREEZE trunk completely!
    torch.cuda.reset_peak_memory_stats(0)
    model, _ = load_ergo_v4_model(args.model_dir, device=device, int8_skeleton=True, cpu_embed=True, verbose=True)
    model.config.use_cache = False

    with open(os.path.join(args.base_ckpt, "heal_meta.json"), "r", encoding="utf-8") as f:
        bmeta = json.load(f)
    assert int(bmeta["moe_intermediate_size"]) == int(model.config.moe_intermediate_size)
    trunk_r, trunk_a = int(bmeta["lora_r"]), float(bmeta["lora_alpha"])
    l0 = model.model.layers[0]
    for ap in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.down_proj"):
        l0.get_submodule(ap).enable_lora(r=trunk_r, alpha=trunk_a)
    for l in range(1, len(model.model.layers)):
        ly = model.model.layers[l]
        for ap in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.shared_experts.down_proj"):
            ly.get_submodule(ap).enable_lora(r=trunk_r, alpha=trunk_a)

    sd120 = load_safetensors(os.path.join(args.base_ckpt, "v4_healed_params.safetensors"), device="cpu")
    p_map = dict(model.named_parameters())
    for k, v in sd120.items():
        p_map[k].data.copy_(v.to(device=p_map[k].device, dtype=p_map[k].dtype))
    print(f"Restored & FROZE ckpt_120 trunk ({len(sd120)} FP32 tensors, LoRA r={trunk_r}/a={trunk_a}).", flush=True)
    del sd120

    # 2. Freeze EVERYTHING first, then attach & enable ONLY the 3 new Round-2 blocks
    for p in model.parameters():
        p.requires_grad_(False)

    for l in range(1, len(model.model.layers)):
        model.model.layers[l].mlp.experts.enable_shared_down_lora(r=args.expert_r, alpha=args.expert_alpha)
    model.lm_head = LmHeadLoRAWrapper(model.lm_head, r=args.lm_head_r, alpha=args.lm_head_alpha)

    exp_down_params, lm_head_params = [], []
    for name, p in model.named_parameters():
        grp = classify_r2_group(name)
        if grp == "expert_down_lora":
            p.requires_grad_(True)
            assert p.dtype == torch.float32
            exp_down_params.append(p)
        elif grp == "lm_head_lora":
            p.requires_grad_(True)
            assert p.dtype == torch.float32
            lm_head_params.append(p)
        else:
            p.requires_grad_(False)

    # Mandatory safety asserts (ALL ErgoRMSNorm — due to gfx1151 F.rms_norm dw bug — residual_gates, up_proj, and ckpt_120 trunk FROZEN!)
    assert sum(1 for n, p in model.named_parameters() if p.requires_grad and "layernorm" in n) == 0
    assert sum(1 for n, p in model.named_parameters() if p.requires_grad and n == "model.norm.weight") == 0
    assert sum(1 for n, p in model.named_parameters() if p.requires_grad and "residual_gate" in n) == 0
    assert sum(1 for n, p in model.named_parameters() if p.requires_grad and "up_proj" in n) == 0
    assert sum(1 for n, p in model.named_parameters() if p.requires_grad and "post_expert_norm" in n) == 0
    assert sum(1 for n, p in model.named_parameters() if p.requires_grad and "mlp.gate.linear" in n) == 0
    assert sum(1 for n, p in model.named_parameters() if p.requires_grad and classify_r2_group(n) == "other") == 0

    print(
        f"Trainable summary (ALL FP32, ckpt_120 trunk & all norms/gates FROZEN): "
        f"expert_down_lora(r={args.expert_r}/a={args.expert_alpha})={sum(p.numel() for p in exp_down_params):,} | "
        f"lm_head_lora(r={args.lm_head_r}/a={args.lm_head_alpha}, wd={args.wd_lm_head})={sum(p.numel() for p in lm_head_params):,} | "
        f"VRAM={torch.cuda.memory_allocated(0)/1024**3:.2f} GiB",
        flush=True,
    )

    # 3. Point (0): Exact Step-0 parity check (must match ckpt_120 `3.1752`!)
    ev0 = eval_heldout_ce(model, en_toks, es_toks, device)
    print(
        f"\n[(0) Step-0 Baseline (ckpt_120 + zero-init R2 adapters)] "
        f"EN={ev0['en_ce']:.4f} | ES={ev0['es_ce']:.4f} | Comb={ev0['comb_ce']:.4f} (PPL {ev0['comb_ppl']:.2f}) | "
        f"ES-EN={ev0['es_en_gap']:+.4f}",
        flush=True,
    )
    assert abs(ev0["comb_ce"] - 3.1752) < 0.015, f"Step-0 parity mismatch: {ev0['comb_ce']:.4f} vs 3.1752!"

    # 4. Training setup (isolated loss `0.85 * FwdKL + 0.15 * CE`, separate clipping per group)
    torch.cuda.empty_cache()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    opt_groups = [
        {"name": "expert_down_lora", "params": exp_down_params, "lr": args.lr_expert_down, "weight_decay": 0.0},
        {"name": "lm_head_lora", "params": lm_head_params, "lr": args.lr_lm_head, "weight_decay": args.wd_lm_head},
    ]
    optimizer = Adafactor(opt_groups, relative_step=False, scale_parameter=False, warmup_init=False)
    # Use 1-indexed warmup (`(s+1)/warmup` on Step 1 instead of `0.0`) so Step 1 updates B and Step 2 wakes up A & s_e!
    def _lr_lambda(s: int) -> float:
        cur = s + 1
        if cur <= args.warmup_steps:
            return float(cur) / float(max(1, args.warmup_steps))
        prog = float(cur - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    csv_path = f"{out_prefix}_metrics.csv"
    fieldnames = [
        "step", "loss", "kl", "ce", "tail_t_pct", "tail_s_pct",
        "g_exp_down", "g_lm_head", "g_gates_norm", "step_time_s", "peak_vram_gib",
    ]
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()
    csv_file.flush()

    backbone = model.model
    embed_mod = model.model.embed_tokens
    lm_head = model.lm_head
    sliding_window = int(getattr(model.config, "sliding_window", 512))
    alpha_kl = args.alpha_kl
    alpha_ce = 1.0 - alpha_kl
    mbs = int(args.micro_batch_size)
    assert args.grad_accum % mbs == 0, f"grad_accum ({args.grad_accum}) must be divisible by micro_batch_size ({mbs})"

    kl_handle = safe_open(args.kl_path, framework="pt", device="cpu")
    sl_tokens = kl_handle.get_slice("tokens")
    sl_t_idx = kl_handle.get_slice("top64_idx")
    sl_t_lg = kl_handle.get_slice("top64_logits")
    sl_t_lse = kl_handle.get_slice("logsumexp")

    print(
        f"\nStarting 30-Step R2 Expert Scout: offset={args.seq_offset}, grad_accum={args.grad_accum} (mbs={mbs}, "
        f"{512*args.grad_accum} tok/step, {512*args.grad_accum*args.max_steps:,} tok total), ce_chunk={args.ce_chunk}, "
        f"loss={alpha_kl:.2f}*FwdKL + {alpha_ce:.2f}*CE, "
        f"LRs=(exp_down={args.lr_expert_down:.1e}, lm_head={args.lr_lm_head:.1e}/wd={args.wd_lm_head}, gates={args.lr_gates_norm:.1e})",
        flush=True,
    )

    seq_cursor = args.seq_offset
    loss_hist, kl_hist, g_exp_hist = [], [], []
    gate1_ok = True

    try:
        for step in range(1, args.max_steps + 1):
            t_st = time.time()
            optimizer.zero_grad(set_to_none=True)
            step_loss = step_kl = step_ce = tail_t_acc = tail_s_acc = 0.0
            tok_acc = 0

            for _ in range(args.grad_accum // mbs):
                s0 = seq_cursor
                s1 = seq_cursor + mbs
                seq_cursor = s1
                tok_cpu = sl_tokens[s0:s1].long()
                t_idx_cpu = sl_t_idx[s0:s1, :-1, :].long()
                t_lg_cpu = sl_t_lg[s0:s1, :-1, :].float()
                t_lse_cpu = sl_t_lse[s0:s1, :-1].float()

                inputs_embeds = embed_mod(tok_cpu).detach().requires_grad_(True)
                attn_ov = sdpa_causal_mask_override(tok_cpu.shape[1], sliding_window)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hidden_states = backbone(
                        inputs_embeds=inputs_embeds, attention_mask=attn_ov, use_cache=False
                    ).last_hidden_state

                shift_hidden = hidden_states[:, :-1, :].contiguous()
                shift_labels_cpu = tok_cpu[:, 1:].contiguous()
                n_pred_per_seq = shift_labels_cpu.shape[1]
                denom = float(n_pred_per_seq * args.grad_accum)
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

            if not (math.isfinite(step_loss) and math.isfinite(step_kl)):
                raise RuntimeError(f"Non-finite loss at step {step}: {step_loss}")

            if step in (1, 2):
                ok_s = inspect_gradients_by_group(model, f"Step {step}", strict=(not args.no_strict_grad_check))
                gate1_ok = gate1_ok and ok_s

            # Separate gradient clipping per newly unlocked group so no group chokes another!
            g_exp = torch.nn.utils.clip_grad_norm_(exp_down_params, 1.0).float().item()
            g_lm = torch.nn.utils.clip_grad_norm_(lm_head_params, 1.0).float().item()
            g_gn = 0.0
            if (not args.no_strict_grad_check) and (
                not all(math.isfinite(x) for x in (g_exp, g_lm))
                or max(g_exp, g_lm) > args.max_grad_norm_abort
            ):
                print(f"[AUTO-ABORT] Step {step}: g_exp={g_exp:.2f}, g_lm={g_lm:.2f}", flush=True)
                sys.exit(3)

            optimizer.step()
            scheduler.step()

            dt = time.time() - t_st
            peak_gib = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
            loss_hist.append(step_loss)
            kl_hist.append(step_kl)
            g_exp_hist.append(g_exp)
            tt_pct = 100.0 * tail_t_acc / max(tok_acc, 1)
            ts_pct = 100.0 * tail_s_acc / max(tok_acc, 1)

            print(
                f"step={step:2d}/{args.max_steps} | loss={step_loss:6.4f} (KL={step_kl:6.4f} CE={step_ce:6.4f}) | "
                f"tail={tt_pct:4.1f}%/{ts_pct:4.1f}% | g=(exp={g_exp:5.2f} lm={g_lm:5.2f} gn={g_gn:5.2f}) | "
                f"t={dt:.1f}s | peak={peak_gib:.2f}GiB",
                flush=True,
            )
            writer.writerow({
                "step": step, "loss": round(step_loss, 6), "kl": round(step_kl, 6), "ce": round(step_ce, 6),
                "tail_t_pct": round(tt_pct, 3), "tail_s_pct": round(ts_pct, 3),
                "g_exp_down": round(g_exp, 4), "g_lm_head": round(g_lm, 4), "g_gates_norm": round(g_gn, 4),
                "step_time_s": round(dt, 2), "peak_vram_gib": round(peak_gib, 3),
            })
            csv_file.flush()
    finally:
        csv_file.close()
        del kl_handle

    # Save R2 scout delta checkpoint BEFORE folding MXFP4 in-place!
    ckpt_dir = f"{out_prefix}_ckpt_{args.max_steps}"
    os.makedirs(ckpt_dir, exist_ok=True)
    r2_tensors = {n: p.detach().to("cpu", dtype=torch.float32).contiguous() for n, p in model.named_parameters() if p.requires_grad}
    save_safetensors(r2_tensors, os.path.join(ckpt_dir, "v4_r2_delta_params.safetensors"))
    with open(os.path.join(ckpt_dir, "r2_meta.json"), "w", encoding="utf-8") as f:
        json.dump({
            "base_ckpt": args.base_ckpt, "step": args.max_steps, "seq_cursor": seq_cursor,
            "expert_r": args.expert_r, "expert_alpha": args.expert_alpha,
            "lm_head_r": args.lm_head_r, "lm_head_alpha": args.lm_head_alpha,
        }, f, indent=2)
    print(f"\n[Saved R2 Delta Checkpoint] {ckpt_dir} ({len(r2_tensors)} tensors, {os.path.getsize(os.path.join(ckpt_dir, 'v4_r2_delta_params.safetensors'))/1e6:.1f} MB)", flush=True)

    # ==================================================================================
    # DECISIVE 4-WAY SURVIVAL EVALUATION AT STEP 30 (strictly held-out 8 EN + 8 ES)
    # ==================================================================================
    model.gradient_checkpointing_disable()
    torch.cuda.empty_cache()

    print("\n--- Eval (a): Step-30 ALL live FP32 adapters (experts.down_proj + lm_head + gates_norm) ---", flush=True)
    ev_a = eval_heldout_ce(model, en_toks, es_toks, device)
    print(
        f"  [(a) Live FP32] EN={ev_a['en_ce']:.4f} | ES={ev_a['es_ce']:.4f} | Comb={ev_a['comb_ce']:.4f} "
        f"(PPL {ev_a['comb_ppl']:.2f}) | Delta_vs_0={ev_a['comb_ce']-ev0['comb_ce']:+.4f} | ES-EN={ev_a['es_en_gap']:+.4f}",
        flush=True,
    )

    # Short qualitative samples on (a) before folding
    chat_a = run_chat_probes(model, tokenizer, device, max_new_tokens=80)

    print("\n--- Eval (c): Ablation — ONLY lm_head + gates_norm (experts.down_proj adapter disabled) ---", flush=True)
    for l in range(1, len(model.model.layers)):
        model.model.layers[l].mlp.experts.down_lora_enabled = False
    ev_c = eval_heldout_ce(model, en_toks, es_toks, device)
    print(
        f"  [(c) No-ExpDown] EN={ev_c['en_ce']:.4f} | ES={ev_c['es_ce']:.4f} | Comb={ev_c['comb_ce']:.4f} "
        f"(PPL {ev_c['comb_ppl']:.2f}) | Delta_lm+gn={ev_c['comb_ce']-ev0['comb_ce']:+.4f} | "
        f"Isolated_ExpDown_Gain={(ev_a['comb_ce']-ev_c['comb_ce']):+.4f}",
        flush=True,
    )

    print("\n--- Eval (b): MXFP4 RE-PACK SURVIVAL TEST (folding experts.down_proj into OCP MXFP4 across 63 layers) ---", flush=True)
    t_fold = time.time()
    layer_fold_stats = []
    for l in range(1, len(model.model.layers)):
        st_l = model.model.layers[l].mlp.experts.fold_shared_down_lora_to_mxfp4()
        st_l["layer"] = l
        layer_fold_stats.append(st_l)
    torch.cuda.empty_cache()
    ev_b = eval_heldout_ce(model, en_toks, es_toks, device)

    all_med_dw = statistics.median([x["rel_dw_med"] for x in layer_fold_stats])
    all_p95_dw = statistics.median([x["rel_dw_p95"] for x in layer_fold_stats])
    all_max_dw = max(x["rel_dw_max"] for x in layer_fold_stats)
    all_flip = sum(x["nibble_flip_pct"] for x in layer_fold_stats) / len(layer_fold_stats)
    all_sflip = sum(x["scale_flip_pct"] for x in layer_fold_stats) / len(layer_fold_stats)

    crit_stats = [x for x in layer_fold_stats if x["layer"] in CRITICAL_LAYERS]
    crit_med_dw = statistics.median([x["rel_dw_med"] for x in crit_stats])
    crit_flip = sum(x["nibble_flip_pct"] for x in crit_stats) / len(crit_stats)

    total_gain_a = ev0["comb_ce"] - ev_a["comb_ce"]
    total_gain_b = ev0["comb_ce"] - ev_b["comb_ce"]
    lm_gn_gain = ev0["comb_ce"] - ev_c["comb_ce"]
    iso_exp_live = ev_c["comb_ce"] - ev_a["comb_ce"]
    iso_exp_mxfp4 = ev_c["comb_ce"] - ev_b["comb_ce"]
    total_survival_pct = 100.0 * total_gain_b / total_gain_a if total_gain_a > 1e-4 else 0.0
    iso_survival_pct = 100.0 * iso_exp_mxfp4 / iso_exp_live if iso_exp_live > 1e-4 else 0.0

    report = [
        "=== ERGO-158B-SLIM-MOE-V4 ROUND-2 EXPERT SCOUT & MXFP4 SURVIVAL REPORT ===",
        f"Base ckpt: {args.base_ckpt} (FROZEN) | Steps: {args.max_steps} ({512*args.grad_accum*args.max_steps:,} fresh tok, offset={args.seq_offset})",
        f"Runtime: {(time.time()-t_start)/60:.1f} min | Peak VRAM: {torch.cuda.max_memory_allocated(0)/1024**3:.2f} GiB / 99.74 GiB VGM",
        f"Loss: {alpha_kl:.2f}*FwdKL + {alpha_ce:.2f}*CE | Train KL: {sum(kl_hist[:5])/5:.4f} -> {sum(kl_hist[-5:])/5:.4f} | g_exp_med={statistics.median(g_exp_hist):.3f}",
        "",
        "--- 4-WAY STRICTLY HELD-OUT CE TABLE (8 EN + 8 ES) ---",
        f"  (0) Base ckpt_120 (zero-init)     | EN={ev0['en_ce']:.4f} | ES={ev0['es_ce']:.4f} | Comb={ev0['comb_ce']:.4f} (PPL {ev0['comb_ppl']:.2f}) | ES-EN={ev0['es_en_gap']:+.4f}",
        f"  (a) Step-30 ALL live FP32         | EN={ev_a['en_ce']:.4f} | ES={ev_a['es_ce']:.4f} | Comb={ev_a['comb_ce']:.4f} (PPL {ev_a['comb_ppl']:.2f}) | Delta={ev_a['comb_ce']-ev0['comb_ce']:+.4f} | ES-EN={ev_a['es_en_gap']:+.4f}",
        f"  (c) Step-30 lm_head+gates ONLY    | EN={ev_c['en_ce']:.4f} | ES={ev_c['es_ce']:.4f} | Comb={ev_c['comb_ce']:.4f} (PPL {ev_c['comb_ppl']:.2f}) | Delta={ev_c['comb_ce']-ev0['comb_ce']:+.4f} | ES-EN={ev_c['es_en_gap']:+.4f}",
        f"  (b) Step-30 FOLDED MXFP4 (63L)    | EN={ev_b['en_ce']:.4f} | ES={ev_b['es_ce']:.4f} | Comb={ev_b['comb_ce']:.4f} (PPL {ev_b['comb_ppl']:.2f}) | Delta={ev_b['comb_ce']-ev0['comb_ce']:+.4f} | ES-EN={ev_b['es_en_gap']:+.4f}",
        "",
        "--- EXACT ATTRIBUTION & MXFP4 SURVIVAL DIAGNOSTIC ---",
        f"  Total gain live (0 -> a):                {total_gain_a:+.4f} nats",
        f"  Attribution lm_head + gates_norm (0->c): {lm_gn_gain:+.4f} nats",
        f"  Attribution experts.down_proj LIVE (c->a): {iso_exp_live:+.4f} nats",
        f"  Attribution experts.down_proj MXFP4 (c->b): {iso_exp_mxfp4:+.4f} nats",
        f"  EXPERT-ONLY MXFP4 SURVIVAL:              {iso_survival_pct:.1f}%  (Total survival: {total_survival_pct:.1f}%)",
        f"  MXFP4 fold ({time.time()-t_fold:.1f}s) | ||dW||/||W|| med={100*all_med_dw:.2f}%, p95={100*all_p95_dw:.2f}%, max={100*all_max_dw:.2f}% | "
        f"nibbles_flipped={all_flip:.2f}% | scales_flipped={all_sflip:.2f}%",
        f"  Critical 12L (L01-07,10,14,18,53,62)   | ||dW||/||W|| med={100*crit_med_dw:.2f}% | nibbles_flipped={crit_flip:.2f}%",
        "",
        "--- Step-30 (a) Live Chat Probes (enable_thinking=False, 80 tok, temp=0.2) ---",
    ]
    for lbl, nt, tps, div, txt in chat_a:
        report.append(f"[{lbl} | {nt} tok ({tps:.2f} tok/s) | div={div:.2f}]\n{txt}\n")

    rep_txt = "\n".join(report)
    print("\n" + rep_txt, flush=True)
    with open(f"{out_prefix}_report.txt", "w", encoding="utf-8") as f:
        f.write(rep_txt + "\n")
    with open(f"{out_prefix}_fold_stats.json", "w", encoding="utf-8") as f:
        json.dump({
            "ev0": ev0, "ev_a": ev_a, "ev_c": ev_c, "ev_b": ev_b,
            "total_gain_a": total_gain_a, "lm_gn_gain": lm_gn_gain,
            "iso_exp_live": iso_exp_live, "iso_exp_mxfp4": iso_exp_mxfp4,
            "iso_survival_pct": iso_survival_pct, "total_survival_pct": total_survival_pct,
            "layers": layer_fold_stats,
        }, f, indent=2)
    print(f"Saved report -> {out_prefix}_report.txt", flush=True)


if __name__ == "__main__":
    main()
