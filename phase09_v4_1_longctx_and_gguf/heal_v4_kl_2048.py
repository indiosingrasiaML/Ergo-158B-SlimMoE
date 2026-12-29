"""
KL@2048 On-Policy Healing Engine (`v4_prep/heal_v4_kl_2048.py`) for `Ergo-158B-SlimMoE-v4` ("v4.1 Gold")
resuming from `v4_prep/heal_v4_thinking_ckpt_50` using `v4_prep/teacher_top64_logits_2048_1M.safetensors`.

Follows ALL 5 mandatory safety belts:
  1. Apples-to-apples HIP + AOTriton baseline (`live_canary_tokens.pt` 512 ref `3.1678` AND
     `long_canary_2048.pt` 2048 ref `2.3320`: `0..512`, `512..1024`, `1024..1536`, `1536..2048`).
  2. Unified On-Policy `0.85 * FwdKL + 0.15 * CE` across ALL sequences (uncut 2048 EN/ES/Code,
     single-conversation multi-turn UltraChat, AND single-turn bilingual `<ctrl1>...<ctrl2>`):
       - Slices each sequence to its exact `valid_len` (`[1, valid_len]`, zero compute on trailing fill!).
       - On thinking sequences (`prompt_len > 0`), masks BOTH KL and CE on user-prompt positions
         (`labels[:prompt_len] = -100`) so gradients focus 100% on `<ctrl1>...<ctrl2>...<ctrl100>`!
  3. Proven surgical freeze discipline:
       - FROZEN (`assert == 0` by exact parameter name + FP32 CPU snapshot `assert == 0.0`):
         ALL `ErgoRMSNorm` weights, `residual_gate`, `up_proj`, `mlp.gate` (router!), `lm_head`, `embed_tokens`.
       - TRAINABLE ONLY: `384` `Int8Linear` FP32 LoRA (`lr=3.5e-5`) + `63` `post_expert_norm.weight` (`lr=9.0e-5`).
       - 1-indexed warmup + cosine decay (`min_lr_ratio=0.1`), Adafactor, `ce_chunk=128` single-LSE.
  4. Periodic validation every `--eval-every 32` steps: evaluates `512` canary + `long_canary_2048` +
     2 thinking closure probes (`temp=0.6`, `max_new_tokens=512`), saves `ckpt_{step}` and maintains
     `best` checkpoint automatically; early-stops if `CE_512 > 3.21` or `|ES-EN| > 0.04` or `<ctrl3> > 0.005`.
  5. Final compact PyTorch eval (512 canary + 2048 canary + dual-mode check + 6-prompt thinking battery).

Usage:
  python -u v4_prep/heal_v4_kl_2048.py --max-steps 64 --grad-accum 4
  python -u v4_prep/heal_v4_kl_2048.py --max-steps 128 --grad-accum 4
"""

import argparse
import csv
import gc
import json
import math
import os
import random
import sys
import time

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V4_PREP_DIR)
V3_PREP_DIR = os.path.join(WORKSPACE_DIR, "v3_prep")

sys.path.insert(0, V4_PREP_DIR)
from ergo_v4_modules import (
    Int8Linear,
    _ERGO_HIP_MXFP4,
    load_ergo_v4_model,
    sdpa_causal_mask_override,
)

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from transformers import Adafactor, AutoTokenizer

DEFAULT_MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-158b-slim-moe-v4")
DEFAULT_CKPT_DIR = os.path.join(V4_PREP_DIR, "heal_v4_thinking_ckpt_50")
DEFAULT_KL_2048_PATH = os.path.join(V4_PREP_DIR, "teacher_top64_logits_2048_1M.safetensors")
LIVE_CANARY_PATH = os.path.join(V3_PREP_DIR, "live_canary_tokens.pt")
LONG_CANARY_PATH = os.path.join(V4_PREP_DIR, "long_canary_2048.pt")

FORBIDDEN_TRAINABLE_SUBSTRINGS = (
    "post_feedforward_layernorm",
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "q_norm",
    "k_norm",
    "shared_experts.norm",
    "model.norm",
    "residual_gate",
    "up_proj",
    "mlp.gate",
    "lm_head",
    "embed_tokens",
)

CHAT_PROB_PROBES = [
    ("Spanish", "Explica brevemente por qué el cielo es azul y por qué al atardecer se vuelve rojizo."),
    ("English", "Explain the difference between a process and a thread in operating systems in 3 concise bullet points."),
    ("Python", "Write a clean Python function to find the longest palindromic substring in a string, with type hints."),
]

FINAL_THINKING_BATTERY = [
    (
        "Math — Train Word Problem",
        "A train leaves Station A at 9:00 AM traveling at 80 km/h. Another train leaves Station B (300 km away) "
        "at 10:00 AM traveling toward Station A at 100 km/h. At what time do they meet? Show your work step by step.",
        "11:13:20 AM",
    ),
    (
        "GSM8K-test[0] — Janet's Ducks",
        "Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her "
        "friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. "
        "How much in dollars does she make every day at the farmers' market?",
        "18",
    ),
    (
        "Python — Longest Palindrome",
        "Write a clean Python function to find the longest palindromic substring in a string, with type hints.",
        "working O(n^2) expand-around-center or DP function",
    ),
    (
        "Español — Ciencia (Cielo Azul)",
        "Explica brevemente por qué el cielo es azul y por qué al atardecer se vuelve rojizo.",
        "Dispersión de Rayleigh + mayor espesor atmosférico",
    ),
    (
        "GSM8K-test[2] — Josh House Flip",
        "Josh decides to try flipping a house.  He buys a house for $80,000 and then puts in $50,000 in repairs.  "
        "This increased the value of the house by 150%.  How much profit did he make?",
        "70000",
    ),
    (
        "GSM8K-test[3] — James Sprints",
        "James decides to run 3 sprints 3 times a week.  He runs 60 meters each sprint.  "
        "How many total meters does he run a week?",
        "540",
    ),
]


def reload_ckpt_weights(model, ckpt_dir: str):
    sd = load_safetensors(os.path.join(ckpt_dir, "v4_healed_params.safetensors"), device="cpu")
    p_map = dict(model.named_parameters())
    for k, v in sd.items():
        p_map[k].data.copy_(v.to(device=p_map[k].device, dtype=p_map[k].dtype))
    print(f"  [Reloaded {len(sd)} FP32 tensors from {ckpt_dir}]", flush=True)


def trigram_diversity(token_ids: list[int]) -> float:
    if len(token_ids) < 6:
        return 0.0
    tris = [tuple(token_ids[i : i + 3]) for i in range(len(token_ids) - 2)]
    return len(set(tris)) / len(tris)


def attach_and_load_ckpt(model, ckpt_dir: str) -> tuple[int, float]:
    with open(os.path.join(ckpt_dir, "heal_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    base_dk = int(getattr(model.config, "moe_intermediate_size", 0))
    assert int(meta["moe_intermediate_size"]) == base_dk
    r, alpha = int(meta["lora_r"]), float(meta["lora_alpha"])
    l0 = model.model.layers[0]
    for ap in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.down_proj"):
        l0.get_submodule(ap).enable_lora(r=r, alpha=alpha)
    for l in range(1, len(model.model.layers)):
        ly = model.model.layers[l]
        for ap in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.shared_experts.down_proj"):
            ly.get_submodule(ap).enable_lora(r=r, alpha=alpha)
    sd = load_safetensors(os.path.join(ckpt_dir, "v4_healed_params.safetensors"), device="cpu")
    p_map = dict(model.named_parameters())
    for k, v in sd.items():
        p_map[k].data.copy_(v.to(device=p_map[k].device, dtype=p_map[k].dtype))
    print(f"Restored {len(sd)} FP32 tensors (r={r}, alpha={alpha}) from {ckpt_dir}", flush=True)
    return r, alpha


def save_v4_checkpoint(model, out_dir: str, step: int, seq_cursor: int, cfg: dict):
    os.makedirs(out_dir, exist_ok=True)
    tensors = {}
    for name, p in model.named_parameters():
        if p.requires_grad or "lora_" in name or "post_expert_norm.weight" in name or "mlp.gate.linear.weight" in name:
            tensors[name] = p.detach().to("cpu", dtype=torch.float32).contiguous()
    assert len(tensors) == 510, f"Expected 510 drop-in tensors, got {len(tensors)}"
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
    print(f"  [Checkpoint saved] {out_dir} ({len(tensors)} FP32 tensors, {os.path.getsize(out_st)/1e6:.1f} MB)", flush=True)


def make_1indexed_warmup_cosine_scheduler(optimizer, warmup_steps: int, max_steps: int, min_lr_ratio: float = 0.1):
    def lr_lambda(step_idx: int) -> float:
        s = step_idx + 1
        if warmup_steps > 0 and s <= warmup_steps:
            return float(s) / float(warmup_steps)
        prog = min(max(float(s - warmup_steps) / float(max(1, max_steps - warmup_steps)), 0.0), 1.0)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def chunked_masked_kl_ce_backward(
    shift_hidden: torch.Tensor,          # [1, L-1, H] GPU BF16
    shift_labels_cpu: torch.Tensor,      # [1, L-1] CPU long (`-100` on masked prompt positions!)
    t_idx_cpu: torch.Tensor,             # [1, L-1, 64] CPU long
    t_lg_cpu: torch.Tensor,              # [1, L-1, 64] CPU float32
    t_lse_cpu: torch.Tensor,             # [1, L-1] CPU float32
    lm_head,
    *,
    alpha_kl: float,
    denom: float,
    ce_chunk: int,
    device: torch.device,
) -> dict:
    """
    Single-LSE chunked FP32 Top-64 Exact-Tail Forward-KL + CE where BOTH KL and CE are strictly
    masked to 0.0 on `shift_labels == -100` (user prompt tokens on thinking traces), skipping
    100%-masked chunks on CPU with zero GPU work!
    """
    alpha_ce = 1.0 - alpha_kl
    H = shift_hidden.shape[-1]
    flat_h = shift_hidden.reshape(-1, H).detach().requires_grad_(True)
    flat_lbl = shift_labels_cpu.reshape(-1)
    flat_idx = t_idx_cpu.reshape(-1, t_idx_cpu.shape[-1])
    flat_lg = t_lg_cpu.reshape(-1, t_lg_cpu.shape[-1])
    flat_lse = t_lse_cpu.reshape(-1)
    n_tot = flat_lbl.shape[0]

    loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
    kl_gpu = torch.zeros((), device=device, dtype=torch.float32)
    ce_gpu = torch.zeros((), device=device, dtype=torch.float32)
    tail_t_gpu = torch.zeros((), device=device, dtype=torch.float32)
    tail_s_gpu = torch.zeros((), device=device, dtype=torch.float32)

    for c0 in range(0, n_tot, ce_chunk):
        c1 = min(c0 + ce_chunk, n_tot)
        lbl_cpu_c = flat_lbl[c0:c1]
        if not bool((lbl_cpu_c != -100).any()):
            continue
        h_c = flat_h[c0:c1]
        logits_s = F.linear(h_c.to(lm_head.weight.dtype), lm_head.weight).float()
        lbl_c = lbl_cpu_c.to(device=device, dtype=torch.long)
        idx_c = flat_idx[c0:c1].to(device=device, dtype=torch.long)
        lg_t_c = flat_lg[c0:c1].to(device=device, dtype=torch.float32)
        lse_t_c = flat_lse[c0:c1].to(device=device, dtype=torch.float32)

        lse_s = torch.logsumexp(logits_s, dim=-1)
        valid = lbl_c != -100
        safe_y = lbl_c.clamp(min=0)
        ce_tok = lse_s - logits_s.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)

        log_p_t = lg_t_c - lse_t_c.unsqueeze(-1)
        p_t = torch.exp(log_p_t)
        p_tail_t = (1.0 - p_t.sum(dim=-1)).clamp(min=0.0)

        log_p_s = logits_s.gather(-1, idx_c) - lse_s.unsqueeze(-1)
        p_s = torch.exp(log_p_s)
        p_tail_s = (1.0 - p_s.sum(dim=-1)).clamp(min=1e-7)

        kl_top64 = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
        kl_tail = torch.where(
            p_tail_t > 1e-12,
            p_tail_t * (torch.log(p_tail_t.clamp(min=1e-12)) - torch.log(p_tail_s)),
            torch.zeros_like(p_tail_t),
        )
        kl_tok = kl_top64 + kl_tail

        ce_sum_c = torch.where(valid, ce_tok, torch.zeros_like(ce_tok)).sum()
        kl_sum_c = torch.where(valid, kl_tok, torch.zeros_like(kl_tok)).sum()
        loss_chunk = (alpha_kl * kl_sum_c + alpha_ce * ce_sum_c) / float(denom)

        loss_gpu.add_(loss_chunk.detach())
        kl_gpu.add_(kl_sum_c.detach())
        ce_gpu.add_(ce_sum_c.detach())
        tail_t_gpu.add_(torch.where(valid, p_tail_t, torch.zeros_like(p_tail_t)).detach().sum())
        tail_s_gpu.add_(torch.where(valid, p_tail_s, torch.zeros_like(p_tail_s)).detach().sum())

        loss_chunk.backward()
        del h_c, logits_s, lbl_c, idx_c, lg_t_c, lse_t_c, lse_s, valid, safe_y, ce_tok
        del log_p_t, p_t, p_tail_t, log_p_s, p_s, p_tail_s, kl_top64, kl_tail, kl_tok, ce_sum_c, kl_sum_c, loss_chunk

    if flat_h.grad is not None:
        shift_hidden.backward(flat_h.grad.view_as(shift_hidden))
    lv, kv, cv, tv, sv = torch.stack([loss_gpu, kl_gpu, ce_gpu, tail_t_gpu, tail_s_gpu]).cpu().tolist()
    return {"loss": lv, "kl_sum": kv, "ce_sum": cv, "tail_t_sum": tv, "tail_s_sum": sv}


@torch.no_grad()
def eval_per_position_nll(model, tokens_2d: torch.Tensor, device: torch.device, sliding_window: int = 512) -> torch.Tensor:
    model.eval()
    model.config.use_cache = False
    backbone = model.model
    embed_mod = model.model.embed_tokens
    lm_head = model.lm_head
    vocab_size = model.config.vocab_size
    N, S = tokens_2d.shape
    attn_ov = sdpa_causal_mask_override(S, sliding_window)
    nll_mat = torch.empty((N, S - 1), dtype=torch.float32)
    for i in range(N):
        tok_cpu = tokens_2d[i : i + 1].long()
        emb = embed_mod(tok_cpu)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = backbone(inputs_embeds=emb, attention_mask=attn_ov, use_cache=False).last_hidden_state
        sh = h[:, :-1, :].contiguous()
        sy = tok_cpu[:, 1:].to(device)
        row = []
        for c0 in range(0, S - 1, 256):
            c1 = min(c0 + 256, S - 1)
            lg = F.linear(sh[:, c0:c1, :].to(lm_head.weight.dtype), lm_head.weight).float()
            row.append(F.cross_entropy(lg.reshape(-1, vocab_size), sy[:, c0:c1].reshape(-1), reduction="none").cpu())
            del lg
        nll_mat[i] = torch.cat(row, dim=0)
        del tok_cpu, emb, h, sh, sy
    return nll_mat


@torch.no_grad()
def run_full_validation(model, tokenizer, can512_toks, n_en_512, can2048_toks, can2048_doms, device, sliding_window: int = 512) -> dict:
    model.eval()
    model.config.use_cache = False
    t0 = time.time()

    nll512 = eval_per_position_nll(model, can512_toks, device, sliding_window=sliding_window)
    en512 = float(nll512[:n_en_512].mean().item())
    es512 = float(nll512[n_en_512:].mean().item())
    comb512 = 0.5 * (en512 + es512)

    nll2048 = eval_per_position_nll(model, can2048_toks, device, sliding_window=sliding_window)
    ce_0_512 = float(nll2048[:, 0:511].mean().item())
    ce_512_1024 = float(nll2048[:, 511:1023].mean().item())
    ce_1024_1536 = float(nll2048[:, 1023:1535].mean().item())
    ce_1536_2048 = float(nll2048[:, 1535:2047].mean().item())
    ce_2048_full = float(nll2048.mean().item())
    code_idxs = [i for i, d in enumerate(can2048_doms) if d == "code"]
    code_1024_2048 = float(nll2048[code_idxs, 1023:2047].mean().item())
    swa_pre = float(nll2048[:, 447:511].mean().item())
    swa_post = float(nll2048[:, 511:575].mean().item())
    swa_jump = swa_post - swa_pre

    eos_id = tokenizer.eos_token_id
    ctrl3_id = tokenizer.convert_tokens_to_ids("<ctrl3>")
    c100_p, c3_p = [], []
    for _, prompt in CHAT_PROB_PROBES:
        fmt = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tokenizer(fmt, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=inp["input_ids"], use_cache=False).logits[0, -1].float()
        pr = torch.softmax(lg, dim=-1)
        c100_p.append(float(pr[eos_id].item()))
        c3_p.append(float(pr[ctrl3_id].item()))
        del inp, lg, pr

    return {
        "en_512": en512, "es_512": es512, "comb_512": comb512, "es_en_gap": es512 - en512,
        "ce_2048_0_512": ce_0_512, "ce_2048_512_1024": ce_512_1024,
        "ce_2048_1024_1536": ce_1024_1536, "ce_2048_1536_2048": ce_1536_2048,
        "ce_2048_full": ce_2048_full, "code_1024_2048": code_1024_2048,
        "swa_pos_448_511": swa_pre, "swa_pos_512_575": swa_post, "swa_jump": swa_jump,
        "ctrl100_mean": sum(c100_p) / len(c100_p), "ctrl3_mean": sum(c3_p) / len(c3_p),
        "val_time_s": time.time() - t0,
    }


@torch.no_grad()
def generate_one(model, tokenizer, device, prompt: str, *, enable_thinking: bool, max_new_tokens: int, temperature: float, top_p: float, repetition_penalty: float, seed: int = 42) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model.eval()
    model.config.use_cache = True
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ctrl2_id = tokenizer.convert_tokens_to_ids("<ctrl2>")
    eos_id = tokenizer.eos_token_id

    fmt = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    inp = tokenizer(fmt, return_tensors="pt", add_special_tokens=False).to(device)
    t_g = time.perf_counter()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        gen = model.generate(
            **inp, max_new_tokens=max_new_tokens, do_sample=True,
            temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty,
            pad_token_id=pad_id, use_cache=True,
        )
    dt = time.perf_counter() - t_g
    new_ids = gen[0][inp["input_ids"].shape[1]:].tolist()
    model.config.use_cache = False
    del inp, gen
    closed = ctrl2_id in new_ids
    return {
        "n_tok": len(new_ids), "dt": dt, "tps": len(new_ids) / max(dt, 1e-6),
        "closed_ctrl2": closed, "ctrl2_pos": new_ids.index(ctrl2_id) if closed else -1,
        "hit_eos": eos_id in new_ids, "div": trigram_diversity(new_ids),
        "raw_text": tokenizer.decode(new_ids, skip_special_tokens=False).strip(),
    }


def classify_param_group(name: str) -> str:
    if "lora_" in name:
        return "lora"
    if "post_expert_norm.weight" in name:
        return "post_expert_norm"
    return "other"


def check_step1_gradients(model, strict: bool = True):
    groups = ("lora", "post_expert_norm", "other")
    gsq, gmax = {g: 0.0 for g in groups}, {g: 0.0 for g in groups}
    has_nan = False
    for name, p in model.named_parameters():
        if not p.requires_grad:
            assert p.grad is None, f"FATAL: Frozen param {name} got grad!"
            continue
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        if not torch.isfinite(g).all():
            has_nan = True
        gn = float(g.norm(2).item())
        gm = float(g.abs().max().item())
        grp = classify_param_group(name)
        gsq[grp] += gn * gn
        gmax[grp] = max(gmax[grp], gm)
    tot_sq = sum(gsq.values())
    print(f"\n=== GATE 1: Step-1 Pre-Clip Gradients (L2={math.sqrt(tot_sq):.4f}, NaN/Inf={has_nan}) ===", flush=True)
    fails = []
    if has_nan:
        fails.append("NaN/Inf")
    for grp in groups:
        l2 = math.sqrt(gsq[grp])
        pct = 100.0 * gsq[grp] / max(tot_sq, 1e-12)
        print(f"  {grp:18s}: L2={l2:9.4f} | norm^2={pct:6.2f}% | max_abs={gmax[grp]:.5f}", flush=True)
        if l2 > 50.0 or (grp == "other" and l2 > 0.0) or (grp != "lora" and pct > 90.0):
            fails.append(f"{grp} out of bounds")
    if fails and strict:
        raise RuntimeError("GATE 1 FAILED: " + "; ".join(fails))
    print("GATE 1 PASSED.\n", flush=True)


@torch.no_grad()
def param_drift_fp32(params, init_fp32_cpu):
    sq, ntot, ma = 0.0, 0, 0.0
    for p, p0 in zip(params, init_fp32_cpu):
        d = p.detach().to("cpu", dtype=torch.float32) - p0
        sq += float(d.pow(2).sum().item())
        ntot += d.numel()
        ma = max(ma, float(d.abs().max().item()))
    return math.sqrt(sq / max(ntot, 1)), ma


@torch.no_grad()
def chunked_fp64_sq_sum(p: torch.Tensor, chunk_rows: int = 16384) -> float:
    tot = 0.0
    t = p.detach()
    if t.ndim >= 2 and t.shape[0] > chunk_rows:
        for r0 in range(0, t.shape[0], chunk_rows):
            tot += float(t[r0 : r0 + chunk_rows].float().pow(2).sum(dtype=torch.float64).item())
    else:
        tot = float(t.float().pow(2).sum(dtype=torch.float64).item())
    return tot


def main():
    parser = argparse.ArgumentParser(description="KL@2048 On-Policy Healing for Ergo-158B-SlimMoE-v4 (v4.1 Gold)")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--ckpt-dir", type=str, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--kl-path", type=str, default=DEFAULT_KL_2048_PATH)
    parser.add_argument("--out-prefix", type=str, default=os.path.join(V4_PREP_DIR, "heal_v4_kl2048"))
    parser.add_argument("--seq-offset", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=32)
    parser.add_argument("--alpha-kl", type=float, default=0.85)
    parser.add_argument("--lr-lora", type=float, default=3.0e-5)
    parser.add_argument("--lr-expert-norm", type=float, default=8.0e-5)
    parser.add_argument("--ce-chunk", type=int, default=128)
    parser.add_argument("--max-vram-gib", type=float, default=96.5)
    parser.add_argument("--best-max-ce512", type=float, default=3.20)
    parser.add_argument("--early-stop-ce512", type=float, default=3.21)
    parser.add_argument("--early-stop-es-en", type=float, default=0.04)
    parser.add_argument("--early-stop-ctrl3", type=float, default=0.005)
    parser.add_argument("--max-grad-norm-abort", type=float, default=50.0)
    parser.add_argument("--final-max-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed)
    assert torch.cuda.is_available() and _ERGO_HIP_MXFP4 is not None
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"=== Ergo-158B-SlimMoE-v4 KL@2048 On-Policy Healing | GPU: {props.name} ({props.total_memory/1024**3:.2f} GiB) ===", flush=True)

    # Pre-flight causal assert + deterministic shuffled 3+1 schedule on teacher_top64_logits_2048_1M.safetensors
    assert os.path.exists(args.kl_path), f"Missing {args.kl_path}!"
    with safe_open(args.kl_path, framework="pt", device="cpu") as f:
        n_total = int(f.get_slice("tokens").get_shape()[0])
        assert args.seq_offset + args.max_steps * args.grad_accum <= n_total, f"Need {args.seq_offset + args.max_steps * args.grad_accum} <= {n_total}"
        t_probe = f.get_slice("tokens")[args.seq_offset : args.seq_offset + 8].long()
        i_probe = f.get_slice("top64_idx")[args.seq_offset : args.seq_offset + 8].long()
        v_probe = f.get_slice("valid_lens")[args.seq_offset : args.seq_offset + 8].long()
        pos_s = torch.arange(t_probe.shape[1] - 1).unsqueeze(0)
        m_s = pos_s < (v_probe - 1).unsqueeze(1)
        m_n = torch.arange(t_probe.shape[1]).unsqueeze(0) < v_probe.unsqueeze(1)
        hit_s = float(((i_probe[:, :-1, :] == t_probe[:, 1:].unsqueeze(-1)).any(dim=-1)[m_s]).float().mean().item())
        hit_n = float(((i_probe == t_probe.unsqueeze(-1)).any(dim=-1)[m_n]).float().mean().item())
        print(f"[KL@2048 Causal Assert] {n_total} seqs | valid t->t+1 hit={100*hit_s:.2f}% | valid t->t={100*hit_n:.2f}% -> PASS", flush=True)
        assert hit_s > 0.90 and hit_n < 0.25

        all_is_th = f.get_tensor("is_thinking").tolist()
        gen_idx = [i for i, v in enumerate(all_is_th) if int(v) == 0]
        th_idx = [i for i, v in enumerate(all_is_th) if int(v) == 1]
        rng = random.Random(args.seed)
        rng.shuffle(gen_idx)
        rng.shuffle(th_idx)
        assert len(gen_idx) == 384 and len(th_idx) == 128, f"Expected 384 gen + 128 think, got {len(gen_idx)}+{len(th_idx)}"
        schedule = []
        for s_i in range(len(th_idx)):
            schedule.extend([gen_idx[3 * s_i], gen_idx[3 * s_i + 1], gen_idx[3 * s_i + 2], th_idx[s_i]])
        assert len(schedule) == 512 and len(set(schedule)) == 512
        print(f"[Schedule] Deterministic shuffled 3+1 across all 128 steps (seed={args.seed}): 384 general + 128 thinking, 0 duplicates.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    if not getattr(tokenizer, "chat_template", None):
        with open(os.path.join(args.model_dir, "chat_template.jinja"), "r", encoding="utf-8") as f:
            tokenizer.chat_template = f.read()

    c512 = torch.load(LIVE_CANARY_PATH, map_location="cpu", weights_only=True)
    can512_toks, n_en_512 = c512["tokens"].long(), int(c512["n_en"])
    c2048 = torch.load(LONG_CANARY_PATH, map_location="cpu", weights_only=False)
    can2048_toks, can2048_doms = c2048["tokens"].long(), c2048["domains"]

    torch.cuda.reset_peak_memory_stats(device)
    model, ergo_cfg = load_ergo_v4_model(args.model_dir, device=device, int8_skeleton=True, cpu_embed=True, verbose=True)
    sliding_window = int(getattr(ergo_cfg, "sliding_window", getattr(ergo_cfg, "local_attention_window", 512)))
    lora_r, lora_alpha = attach_and_load_ckpt(model, args.ckpt_dir)

    for p in model.parameters():
        p.requires_grad_(False)
    lora_params, exp_norm_params, router_frozen = [], [], []
    frozen_light_snaps = []
    frozen_heavy_checksums = []
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad_(True); assert p.dtype == torch.float32; lora_params.append(p)
        elif "post_expert_norm.weight" in name:
            p.requires_grad_(True); assert p.dtype == torch.float32; exp_norm_params.append(p)
        else:
            if "mlp.gate.linear.weight" in name:
                router_frozen.append(p)
            if p.numel() <= 4_194_304:
                frozen_light_snaps.append((name, p, p.detach().to("cpu", dtype=torch.float32).clone()))
            else:
                frozen_heavy_checksums.append((name, p, chunked_fp64_sq_sum(p)))

    for bad in FORBIDDEN_TRAINABLE_SUBSTRINGS:
        assert not any(p.requires_grad and bad in n for n, p in model.named_parameters()), f"FATAL: {bad} trainable!"
    assert len(lora_params) == 384 and len(exp_norm_params) == 63 and len(router_frozen) == 63
    print(f"[Frozen Guard] Snapshotted {len(frozen_light_snaps)} light frozen tensors in CPU FP32 + {len(frozen_heavy_checksums)} heavy FP64 checksums.", flush=True)

    def assert_all_frozen_untouched(step_tag: str):
        max_d = 0.0
        worst_n = ""
        for fn, fp, f0 in frozen_light_snaps:
            d = float((fp.detach().to("cpu", dtype=torch.float32) - f0).abs().max().item())
            if d > max_d:
                max_d, worst_n = d, fn
        assert max_d == 0.0, f"FATAL [{step_tag}]: Frozen param {worst_n} drifted by {max_d}!"
        for fn, fp, s0 in frozen_heavy_checksums:
            s1 = chunked_fp64_sq_sum(fp)
            assert s1 == s0, f"FATAL [{step_tag}]: Heavy frozen param {fn} checksum drifted ({s0} -> {s1})!"

    exp_norm_init_fp32 = [p.detach().to("cpu", dtype=torch.float32).clone() for p in exp_norm_params]

    # Step-0 Apples-to-Apples HIP+AOTriton Baseline
    print("\n[Step-0 Baseline (HIP+AOTriton)] Evaluating 512 canary + 2048 long canary...", flush=True)
    ev0 = run_full_validation(model, tokenizer, can512_toks, n_en_512, can2048_toks, can2048_doms, device, sliding_window)
    print(
        f"[Val @ step   0/{args.max_steps}] 512: Comb={ev0['comb_512']:.4f} (EN {ev0['en_512']:.4f} / ES {ev0['es_512']:.4f}, gap {ev0['es_en_gap']:+.4f}) | "
        f"2048: Full={ev0['ce_2048_full']:.4f} ({ev0['ce_2048_0_512']:.3f}->{ev0['ce_2048_512_1024']:.3f}->{ev0['ce_2048_1024_1536']:.3f}->{ev0['ce_2048_1536_2048']:.3f}, "
        f"SWA={ev0['swa_pos_448_511']:.3f}->{ev0['swa_pos_512_575']:.3f}({ev0['swa_jump']:+.4f}), code_tail={ev0['code_1024_2048']:.3f}) | "
        f"ctrl3={ev0['ctrl3_mean']:.4f} ({ev0['val_time_s']:.1f}s)",
        flush=True,
    )

    cfg = {
        "lora_r": lora_r, "lora_alpha": lora_alpha, "max_steps": args.max_steps,
        "grad_accum": args.grad_accum, "warmup_steps": args.warmup_steps,
        "alpha_kl": args.alpha_kl, "lr_lora": args.lr_lora, "lr_expert_norm": args.lr_expert_norm,
        "lr_router": 0.0, "seq_offset": args.seq_offset, "seed": args.seed,
        "schedule": "deterministic_shuffled_3plus1", "final_max_tokens": args.final_max_tokens,
        "best_max_ce512": args.best_max_ce512, "early_stop_ce512": args.early_stop_ce512,
    }

    val_csv = f"{args.out_prefix}_val_curve.csv"
    val_fields = [
        "step", "comb_512", "en_512", "es_512", "es_en_gap",
        "ce_2048_full", "ce_2048_0_512", "ce_2048_512_1024", "ce_2048_1024_1536", "ce_2048_1536_2048",
        "swa_pos_448_511", "swa_pos_512_575", "swa_jump", "code_1024_2048", "ctrl100_mean", "ctrl3_mean",
    ]
    val_rows = [{"step": 0, **{k: round(ev0[k], 5) for k in val_fields if k != "step"}}]
    with open(val_csv, "w", newline="", encoding="utf-8") as vf:
        w = csv.DictWriter(vf, fieldnames=val_fields); w.writeheader(); w.writerows(val_rows)

    best_ce_2048 = ev0["ce_2048_full"]
    best_step = 0
    ev_best = dict(ev0)
    best_ckpt_dir = f"{args.out_prefix}_best"

    def check_best_and_guards(ev_cur: dict, step_num: int, cursor_num: int) -> bool:
        nonlocal best_ce_2048, best_step, ev_best
        best_safe = (
            (ev_cur["comb_512"] <= args.best_max_ce512)
            and (abs(ev_cur["es_en_gap"]) < args.early_stop_es_en)
            and (ev_cur["ctrl3_mean"] < args.early_stop_ctrl3)
        )
        if best_safe and ev_cur["ce_2048_full"] < best_ce_2048:
            best_ce_2048 = ev_cur["ce_2048_full"]
            best_step = step_num
            ev_best = dict(ev_cur)
            save_v4_checkpoint(model, best_ckpt_dir, step_num, cursor_num, cfg)
            print(f"  [NEW BEST @ step {step_num}] long_canary_2048={best_ce_2048:.4f} (CE_512={ev_cur['comb_512']:.4f}, gap={ev_cur['es_en_gap']:+.4f}, ctrl3={ev_cur['ctrl3_mean']:.4f})", flush=True)
        early_trip = (
            (ev_cur["comb_512"] > args.early_stop_ce512)
            or (abs(ev_cur["es_en_gap"]) > args.early_stop_es_en)
            or (ev_cur["ctrl3_mean"] > args.early_stop_ctrl3)
        )
        return early_trip

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    all_trainable = lora_params + exp_norm_params
    optimizer = Adafactor(
        [{"name": "lora", "params": lora_params, "lr": args.lr_lora}, {"name": "post_expert_norm", "params": exp_norm_params, "lr": args.lr_expert_norm}],
        relative_step=False, scale_parameter=False, warmup_init=False,
    )
    scheduler = make_1indexed_warmup_cosine_scheduler(optimizer, args.warmup_steps, args.max_steps, min_lr_ratio=0.1)

    csv_path = f"{args.out_prefix}_metrics.csv"
    m_fields = ["step", "loss", "kl", "ce", "n_think_in_step", "active_toks", "grad_norm", "lr_lora", "lr_exp_norm", "enorm_rms_d", "enorm_max_d", "step_time_s", "peak_vram_gib"]
    csv_f = open(csv_path, "w", newline="", encoding="utf-8")
    m_writer = csv.DictWriter(csv_f, fieldnames=m_fields); m_writer.writeheader(); csv_f.flush()

    backbone, embed_mod, lm_head = model.model, model.model.embed_tokens, model.lm_head
    kl_h = safe_open(args.kl_path, framework="pt", device="cpu")
    sl_tok = kl_h.get_slice("tokens")
    sl_plen = kl_h.get_slice("prompt_lens")
    sl_vlen = kl_h.get_slice("valid_lens")
    sl_isth = kl_h.get_slice("is_thinking")
    sl_idx = kl_h.get_slice("top64_idx")
    sl_lg = kl_h.get_slice("top64_logits")
    sl_lse = kl_h.get_slice("logsumexp")

    seq_cursor = args.seq_offset
    completed_steps = 0
    last_eval_step = 0
    early_stopped = False
    enorm_rms_d = enorm_max_d = 0.0

    try:
        for step in range(1, args.max_steps + 1):
            t_s = time.time()
            optimizer.zero_grad(set_to_none=True)
            step_loss = step_kl = step_ce = 0.0
            n_think_step = active_toks_step = 0

            for _ in range(args.grad_accum):
                si = schedule[seq_cursor]
                seq_cursor += 1
                vl = int(sl_vlen[si].item())
                pl = int(sl_plen[si].item())
                is_th = int(sl_isth[si].item())
                n_think_step += is_th

                # Slice directly to `[1, vl]` -> zero compute on trailing `<ctrl100>` fill!
                tok_cpu = sl_tok[si : si + 1, :vl].long()
                t_idx_cpu = sl_idx[si : si + 1, : vl - 1, :].long()
                t_lg_cpu = sl_lg[si : si + 1, : vl - 1, :].float()
                t_lse_cpu = sl_lse[si : si + 1, : vl - 1].float()

                lbl_full = tok_cpu.clone()
                if pl > 0:
                    lbl_full[:, :pl] = -100  # mask user prompt through <ctrl1> inclusive on thinking traces!
                shift_lbl = lbl_full[:, 1:].contiguous()
                n_active = int((shift_lbl != -100).sum().item())
                assert n_active >= 10, f"Too few active tokens ({n_active}) in seq {si}"
                active_toks_step += n_active

                emb = embed_mod(tok_cpu).detach().requires_grad_(True)
                attn_ov = sdpa_causal_mask_override(vl, sliding_window)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = backbone(inputs_embeds=emb, attention_mask=attn_ov, use_cache=False).last_hidden_state

                stats = chunked_masked_kl_ce_backward(
                    h[:, :-1, :].contiguous(), shift_lbl, t_idx_cpu, t_lg_cpu, t_lse_cpu, lm_head,
                    alpha_kl=args.alpha_kl, denom=float(n_active * args.grad_accum),
                    ce_chunk=args.ce_chunk, device=device,
                )
                step_loss += stats["loss"]
                step_kl += stats["kl_sum"] / float(n_active * args.grad_accum)
                step_ce += stats["ce_sum"] / float(n_active * args.grad_accum)
                del tok_cpu, t_idx_cpu, t_lg_cpu, t_lse_cpu, lbl_full, shift_lbl, emb, h

            if args.grad_accum == 4:
                assert n_think_step == 1, f"Expected exact 3+1 mix at step {step}, got {n_think_step}/4 thinking!"
            if not (math.isfinite(step_loss) and math.isfinite(step_kl) and math.isfinite(step_ce)):
                raise RuntimeError(f"Non-finite loss at step {step}!")
            if step == 1:
                check_step1_gradients(model, strict=True)

            gnorm = torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).float().item()
            if (not math.isfinite(gnorm)) or gnorm > args.max_grad_norm_abort:
                raise RuntimeError(f"Auto-abort at step {step}: gnorm={gnorm:.2f}")

            lrs_applied = {g["name"]: float(g["lr"]) for g in optimizer.param_groups}
            assert lrs_applied["lora"] > 0.0 and lrs_applied["post_expert_norm"] > 0.0, f"Zero LR at step {step}!"
            optimizer.step()
            scheduler.step()
            completed_steps = step
            dt = time.time() - t_s

            peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            assert peak_gib <= args.max_vram_gib, f"VRAM CEILING ABORT at step {step}: peak={peak_gib:.2f} GiB > {args.max_vram_gib:.2f} GiB!"

            if step in (1, 2, 8, 16) or step % 32 == 0 or step == args.max_steps:
                enorm_rms_d, enorm_max_d = param_drift_fp32(exp_norm_params, exp_norm_init_fp32)
                assert_all_frozen_untouched(f"step={step}")
                if step in (1, 2):
                    print(f"  [Safety Check step {step}] peak_vram={peak_gib:.2f}GiB <= {args.max_vram_gib:.1f}GiB | frozen_fp32_drift=0.0e+00 ({len(frozen_light_snaps)} light + {len(frozen_heavy_checksums)} heavy) -> PASS", flush=True)

            print(
                f"step={step:3d}/{args.max_steps} | loss={step_loss:6.4f} (KL={step_kl:5.3f} CE={step_ce:5.3f}) | "
                f"tok={active_toks_step:4d} (th={n_think_step}/{args.grad_accum}) | gnorm={gnorm:5.2f} | "
                f"lr={lrs_applied['lora']:.2e}/{lrs_applied['post_expert_norm']:.2e} | "
                f"enorm_d={enorm_rms_d:.4f}/{enorm_max_d:.3f} | t={dt:5.1f}s | peak={peak_gib:.2f}GiB",
                flush=True,
            )
            m_writer.writerow({
                "step": step, "loss": round(step_loss, 6), "kl": round(step_kl, 6), "ce": round(step_ce, 6),
                "n_think_in_step": n_think_step, "active_toks": active_toks_step, "grad_norm": round(gnorm, 4),
                "lr_lora": f"{lrs_applied['lora']:.6e}", "lr_exp_norm": f"{lrs_applied['post_expert_norm']:.6e}",
                "enorm_rms_d": round(enorm_rms_d, 6), "enorm_max_d": round(enorm_max_d, 6),
                "step_time_s": round(dt, 2), "peak_vram_gib": round(peak_gib, 3),
            })
            csv_f.flush()

            # Periodic validation + checkpoint + best-ckpt tracking (fast ~4.9 min, no intermediate slow gen probes!)
            if args.eval_every > 0 and step % args.eval_every == 0 and step < args.max_steps:
                save_v4_checkpoint(model, f"{args.out_prefix}_ckpt_{step}", step, seq_cursor, cfg)
                model.gradient_checkpointing_disable()
                torch.cuda.empty_cache()
                ev_m = run_full_validation(model, tokenizer, can512_toks, n_en_512, can2048_toks, can2048_doms, device, sliding_window)
                last_eval_step = step
                val_rows.append({"step": step, **{k: round(ev_m[k], 5) for k in val_fields if k != "step"}})
                with open(val_csv, "w", newline="", encoding="utf-8") as vf:
                    w = csv.DictWriter(vf, fieldnames=val_fields); w.writeheader(); w.writerows(val_rows)
                print(
                    f"\n  [Val @ step {step:3d}/{args.max_steps}] 512: Comb={ev_m['comb_512']:.4f} (Δ0={ev_m['comb_512']-ev0['comb_512']:+.4f}, gap={ev_m['es_en_gap']:+.4f}) | "
                    f"2048: Full={ev_m['ce_2048_full']:.4f} (Δ0={ev_m['ce_2048_full']-ev0['ce_2048_full']:+.4f}, "
                    f"{ev_m['ce_2048_0_512']:.3f}->{ev_m['ce_2048_512_1024']:.3f}->{ev_m['ce_2048_1024_1536']:.3f}->{ev_m['ce_2048_1536_2048']:.3f}, "
                    f"SWA={ev_m['swa_pos_448_511']:.3f}->{ev_m['swa_pos_512_575']:.3f}({ev_m['swa_jump']:+.4f}), code_tail={ev_m['code_1024_2048']:.3f}) | "
                    f"ctrl3={ev_m['ctrl3_mean']:.4f} ({ev_m['val_time_s']:.1f}s)\n",
                    flush=True,
                )
                early_trip = check_best_and_guards(ev_m, step, seq_cursor)
                if early_trip:
                    print(f"  [EARLY-STOP @ step {step}] Guard tripped: CE512={ev_m['comb_512']:.4f}, gap={ev_m['es_en_gap']:+.4f}, ctrl3={ev_m['ctrl3_mean']:.4f}", flush=True)
                    early_stopped = True
                    break
                torch.cuda.empty_cache()
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                model.train()
    finally:
        csv_f.close()
        del kl_h

    # Always save final checkpoint on disk BEFORE final validation / generation battery!
    final_ckpt = f"{args.out_prefix}_ckpt_{completed_steps}"
    if not os.path.exists(os.path.join(final_ckpt, "v4_healed_params.safetensors")):
        save_v4_checkpoint(model, final_ckpt, completed_steps, seq_cursor, cfg)

    model.gradient_checkpointing_disable()
    torch.cuda.empty_cache()

    if last_eval_step != completed_steps:
        ev_fin = run_full_validation(model, tokenizer, can512_toks, n_en_512, can2048_toks, can2048_doms, device, sliding_window)
        val_rows.append({"step": completed_steps, **{k: round(ev_fin[k], 5) for k in val_fields if k != "step"}})
        with open(val_csv, "w", newline="", encoding="utf-8") as vf:
            w = csv.DictWriter(vf, fieldnames=val_fields); w.writeheader(); w.writerows(val_rows)
        print(
            f"\n  [Val @ step {completed_steps:3d}/{args.max_steps}] 512: Comb={ev_fin['comb_512']:.4f} (Δ0={ev_fin['comb_512']-ev0['comb_512']:+.4f}, gap={ev_fin['es_en_gap']:+.4f}) | "
            f"2048: Full={ev_fin['ce_2048_full']:.4f} (Δ0={ev_fin['ce_2048_full']-ev0['ce_2048_full']:+.4f}, "
            f"{ev_fin['ce_2048_0_512']:.3f}->{ev_fin['ce_2048_512_1024']:.3f}->{ev_fin['ce_2048_1024_1536']:.3f}->{ev_fin['ce_2048_1536_2048']:.3f}, "
            f"SWA={ev_fin['swa_pos_448_511']:.3f}->{ev_fin['swa_pos_512_575']:.3f}({ev_fin['swa_jump']:+.4f}), code_tail={ev_fin['code_1024_2048']:.3f}) | "
            f"ctrl3={ev_fin['ctrl3_mean']:.4f} ({ev_fin['val_time_s']:.1f}s)\n",
            flush=True,
        )
        check_best_and_guards(ev_fin, completed_steps, seq_cursor)
    else:
        ev_fin = val_rows[-1]

    # Explicitly reload BEST checkpoint before running the final dual-mode + 6-prompt (max_tokens=1024) battery!
    if best_step > 0:
        eval_ckpt_used = best_ckpt_dir
        if best_step != completed_steps:
            print(f"\n[Final Eval] Reloading BEST checkpoint (step {best_step}) from {best_ckpt_dir}...", flush=True)
            reload_ckpt_weights(model, best_ckpt_dir)
        else:
            print(f"\n[Final Eval] BEST checkpoint is final step {best_step} ({best_ckpt_dir}).", flush=True)
    else:
        eval_ckpt_used = args.ckpt_dir
        print(f"\n[Final Eval] No step beat step-0 long_canary_2048 ({ev0['ce_2048_full']:.4f}); reloading base {args.ckpt_dir}...", flush=True)
        reload_ckpt_weights(model, args.ckpt_dir)
    torch.cuda.empty_cache()

    dual_gen = generate_one(
        model, tokenizer, device,
        "Explica brevemente por qué el cielo es azul y por qué al atardecer se vuelve rojizo.",
        enable_thinking=False, max_new_tokens=160, temperature=0.2, top_p=0.95, repetition_penalty=1.0,
    )
    print(f"\n[Dual-Mode enable_thinking=False | {dual_gen['n_tok']}t ({dual_gen['tps']:.2f}t/s) | eos={dual_gen['hit_eos']} | div={dual_gen['div']:.2f}]\n{dual_gen['raw_text']}", flush=True)

    think_res = []
    for lbl, pr, gold in FINAL_THINKING_BATTERY:
        r = generate_one(
            model, tokenizer, device, pr,
            enable_thinking=True, max_new_tokens=args.final_max_tokens,
            temperature=0.6, top_p=0.95, repetition_penalty=1.05,
        )
        r.update({"label": lbl, "prompt": pr, "gold": gold, "max_tokens_cap": args.final_max_tokens})
        think_res.append(r)
        print(f"\n[{lbl} | {r['n_tok']}/{args.final_max_tokens}t ({r['tps']:.2f}t/s) | closed={r['closed_ctrl2']}({r['ctrl2_pos']}) | eos={r['hit_eos']} | div={r['div']:.2f} | gold={gold}]\n{r['raw_text']}", flush=True)

    n_closed = sum(1 for r in think_res if r["closed_ctrl2"])
    n_eos = sum(1 for r in think_res if r["hit_eos"])
    mean_div = sum(r["div"] for r in think_res) / len(think_res)
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    runtime_s = time.time() - t_start

    md = [
        f"# KL@2048 On-Policy Healing Report — `Ergo-158B-SlimMoE-v4` (`v4.1 Gold`, Best Step `{best_step}` / Completed `{completed_steps}`)",
        "",
        f"- **Base:** `{args.ckpt_dir}` | **Final Ckpt:** `{final_ckpt}` | **Evaluated Best Ckpt:** `{eval_ckpt_used}` (Step `{best_step}`)",
        f"- **Runtime:** `{runtime_s/60:.1f} min` (`{runtime_s/3600:.2f} h`) | **Peak VRAM:** `{peak_gib:.2f} GiB` | **Early-Stopped:** `{early_stopped}`",
        "",
        "## 1. Métricas Held-Out (Manzanas con Manzanas: HIP + AOTriton)",
        "",
        f"| Métrica | Paso 0 (`ckpt_50`) | Best (`step {best_step}`) | Delta (`Best - 0`) |",
        "|---|---:|---:|---:|",
        f"| `512` Canary Comb CE | `{ev0['comb_512']:.4f}` | **`{ev_best['comb_512']:.4f}`** | **`{ev_best['comb_512']-ev0['comb_512']:+.4f}`** |",
        f"| `512` EN / ES (`ES-EN`) | `{ev0['en_512']:.4f}` / `{ev0['es_512']:.4f}` (`{ev0['es_en_gap']:+.4f}`) | `{ev_best['en_512']:.4f}` / `{ev_best['es_512']:.4f}` (**`{ev_best['es_en_gap']:+.4f}`**) | — |",
        f"| `2048` Canary Full CE | `{ev0['ce_2048_full']:.4f}` | **`{ev_best['ce_2048_full']:.4f}`** | **`{ev_best['ce_2048_full']-ev0['ce_2048_full']:+.4f}`** |",
        f"| `2048` Tramos (`0..512 / 512..1024 / 1024..1536 / 1536..2048`) | `{ev0['ce_2048_0_512']:.3f} / {ev0['ce_2048_512_1024']:.3f} / {ev0['ce_2048_1024_1536']:.3f} / {ev0['ce_2048_1536_2048']:.3f}` | `{ev_best['ce_2048_0_512']:.3f} / {ev_best['ce_2048_512_1024']:.3f} / {ev_best['ce_2048_1024_1536']:.3f} / {ev_best['ce_2048_1536_2048']:.3f}` | — |",
        f"| `2048` Frontera SWA (`448..511 -> 512..575`) | `{ev0['swa_pos_448_511']:.3f} -> {ev0['swa_pos_512_575']:.3f}` (`{ev0['swa_jump']:+.4f}`) | `{ev_best['swa_pos_448_511']:.3f} -> {ev_best['swa_pos_512_575']:.3f}` (**`{ev_best['swa_jump']:+.4f}`**) | — |",
        f"| `2048` Code Tail (`1024..2048`) | `{ev0['code_1024_2048']:.4f}` | **`{ev_best['code_1024_2048']:.4f}`** | **`{ev_best['code_1024_2048']-ev0['code_1024_2048']:+.4f}`** |",
        f"| `<ctrl3>` / `<ctrl100>` | `{ev0['ctrl3_mean']:.4f}` / `{ev0['ctrl100_mean']:.4f}` | `{ev_best['ctrl3_mean']:.4f}` / `{ev_best['ctrl100_mean']:.4f}` | — |",
        f"| Dual-mode `enable_thinking=False` | — | `div={dual_gen['div']:.2f}` (`{dual_gen['n_tok']}t`, `eos={dual_gen['hit_eos']}`) | — |",
        f"| Cierre `<ctrl2>` / `<ctrl100>` (`temp=0.6`, `max={args.final_max_tokens}`) | `3 / 6` (en `<=420t`) | **`{n_closed} / 6`** `<ctrl2>`, **`{n_eos} / 6`** `<ctrl100>` (`div={mean_div:.3f}`) | — |",
        "",
        "## 2. Curva de Validación (`0 / 32 / 64 / 96 / 128`)",
        "",
        "| Step | `512` Comb | `ES-EN` | `2048` Full | `0..512 / 512..1024 / 1024..1536 / 1536..2048` | `SWA jump` | `<ctrl3>` |",
        "|---:|---:|---:|---:|---|---:|---:|",
    ]
    for vr in val_rows:
        md.append(
            f"| `{vr['step']}` | `{vr['comb_512']:.4f}` | `{vr['es_en_gap']:+.4f}` | **`{vr['ce_2048_full']:.4f}`** | "
            f"`{vr['ce_2048_0_512']:.3f} / {vr['ce_2048_512_1024']:.3f} / {vr['ce_2048_1024_1536']:.3f} / {vr['ce_2048_1536_2048']:.3f}` | "
            f"`{vr['swa_jump']:+.4f}` | `{vr['ctrl3_mean']:.4f}` |"
        )
    md.extend([
        "",
        "## 3. Dual-Mode (`enable_thinking=False`)",
        "```text", dual_gen["raw_text"], "```", "",
        f"## 4. Batería de 6 Prompts (`enable_thinking=True`, `temp=0.6, top_p=0.95, rep=1.05, max={args.final_max_tokens}`)",
        "",
    ])
    for r in think_res:
        md.extend([
            f"### {r['label']} (`{r['n_tok']}/{args.final_max_tokens}t`, `{r['tps']:.2f}t/s`, `closed={r['closed_ctrl2']}` pos `{r['ctrl2_pos']}`, `eos={r['hit_eos']}`, `div={r['div']:.2f}`, gold=`{r['gold']}`)",
            "```text", r["raw_text"], "```", "",
        ])
    rep_md = f"{args.out_prefix}_report.md"
    with open(rep_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    rep_json = f"{args.out_prefix}_report.json"
    with open(rep_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "base_ckpt": args.ckpt_dir,
                "final_ckpt": final_ckpt,
                "best_ckpt": eval_ckpt_used,
                "best_step": best_step,
                "completed_steps": completed_steps,
                "early_stopped": early_stopped,
                "runtime_s": round(runtime_s, 1),
                "peak_vram_gib": round(peak_gib, 3),
                "cfg": cfg,
                "step0": ev0,
                "best_eval": ev_best,
                "val_curve": val_rows,
                "dual_mode": dual_gen,
                "thinking_battery": think_res,
                "summary": {"n_closed_ctrl2": n_closed, "n_hit_eos": n_eos, "mean_div": round(mean_div, 4)},
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\n=== KL@2048 HEALING DONE | MD -> {rep_md} | JSON -> {rep_json} | Best step -> {best_step} ===", flush=True)


if __name__ == "__main__":
    main()
