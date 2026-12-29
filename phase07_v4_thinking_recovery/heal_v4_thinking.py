"""
Paso B — Blinded Thinking-Heal Engine (`v4_prep/heal_v4_thinking.py`)
for `Ergo-158B-SlimMoE-v4` resuming from `v4_prep/heal_v4_full_ckpt_120` (CE `3.1752`).

Fixes the `<ctrl1>...<ctrl2>` reasoning closure & arithmetic reliability WITHOUT degrading
the `3.1752` base CE or bilingual EN/ES parity (`ES - EN = +0.013`):
  1. Pre-flight 1-step VRAM test at `seq_len=1024` (gradient checkpointing ON, zero weights moved):
     automatically uses `thinking_corpus_1024.pt` (`max=920 tok`, mixed short+medium) if peak
     VRAM <= `96.5 GiB`, or falls back cleanly to `thinking_corpus_512.pt` (`max=511 tok`).
  2. Exact parameter-name `assert == 0` (NOT class-level!) guaranteeing:
       - FROZEN (`requires_grad == False`): ALL `ErgoRMSNorm` weights (`post_feedforward_layernorm`,
         `input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `q_norm`,
         `k_norm`, `shared_experts.norm`, `model.norm`), `residual_gate`, `up_proj`, `mlp.gate`
         (router!), `lm_head`, `embed_tokens`.
       - TRAINABLE ONLY: `Int8Linear` FP32 LoRA (`384` tensors, `lr=4e-5`) + `post_expert_norm.weight`
         (`63` FP32 tensors, manual `F.rms_norm(..., None, eps) * w`, `lr=1e-4`).
       - Checkpoints (`ckpt_25`, `ckpt_50`) still persist `mlp.gate.linear.weight` unchanged from
         `ckpt_120` (`510` FP32 tensors -> 100% drop-in compatible with `merge_v4_ckpt120.py`).
  3. Exact `grad_accum=4` loss normalization (NO double-division):
       - Micro-batches 0, 1, 2: fresh unseen 1.1T KL anchor (`seq_offset=510+`, `0.7*KL + 0.3*CE`),
         each scaled by `1/4`.
       - Micro-batch 3: 1 bilingual thinking trace (exact length `[1, L]`, ZERO truncation, ZERO pad,
         prompt masked `labels[:prompt_len] = -100` through `<ctrl1>` inclusive), scaled by `w_sft / 4`
         (`w_sft = 0.40` -> ~71% KL / ~29% SFT effective balance).
  4. Mid-run Val @ Step 25 (`ckpt_25` + held-out CE + Train Word Problem) with automatic early-stop
     if `Comb CE > 3.21` or `ES - EN > 0.05` or `<ctrl3> > 0.01`.
  5. Post-Step-50 compact PyTorch eval (~35-45 min, NO GSM8K-50 in PyTorch!):
       - Held-out CE (`8 EN + 8 ES`) + `<ctrl3>`/`<ctrl100>` probs
       - Dual-mode check (`enable_thinking=False`)
       - 6-prompt thinking battery (`temp=0.6, top_p=0.95, rep=1.05`): Train Word Problem,
         Python Longest Palindrome, Español Cielo Azul, + 3 strictly disjoint GSM8K-test prompts.
"""

import argparse
import csv
import gc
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
from transformers import Adafactor, AutoTokenizer

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V4_PREP_DIR)
V3_PREP_DIR = os.path.join(WORKSPACE_DIR, "v3_prep")

DEFAULT_MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-158b-slim-moe-v4")
DEFAULT_CKPT_DIR = os.path.join(V4_PREP_DIR, "heal_v4_full_ckpt_120")
DEFAULT_KL_PATH = os.path.join(V4_PREP_DIR, "teacher_top64_logits_1M.safetensors")
DEFAULT_CORPUS_1024 = os.path.join(V4_PREP_DIR, "thinking_corpus_1024.pt")
DEFAULT_CORPUS_512 = os.path.join(V4_PREP_DIR, "thinking_corpus_512.pt")
LIVE_CANARY_PATH = os.path.join(V3_PREP_DIR, "live_canary_tokens.pt")
STEP0_CE_JSON = os.path.join(V4_PREP_DIR, "step0_ce_results_v4.json")

sys.path.insert(0, V4_PREP_DIR)
from ergo_v4_modules import (
    Int8Linear,
    chunked_kl_ce_loss_backward,
    chunked_sft_ce_loss_backward,
    load_ergo_v4_model,
    sdpa_causal_mask_override,
)

# Forbidden trainable parameter substrings (checked explicitly by parameter name, NOT class!)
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

TRAIN_PROMPT = (
    "Math — Train Word Problem",
    "A train leaves Station A at 9:00 AM traveling at 80 km/h. Another train leaves Station B (300 km away) "
    "at 10:00 AM traveling toward Station A at 100 km/h. At what time do they meet? Show your work step by step.",
    "11:13:20 AM (11:13 AM)",
    380,
)

FINAL_THINKING_BATTERY = [
    TRAIN_PROMPT,
    (
        "Python — Longest Palindrome",
        "Write a clean Python function to find the longest palindromic substring in a string, with type hints.",
        "working O(n^2) expand-around-center or DP function",
        420,
    ),
    (
        "Español — Ciencia (Cielo Azul)",
        "Explica brevemente por qué el cielo es azul y por qué al atardecer se vuelve rojizo.",
        "Dispersión de Rayleigh + mayor espesor atmosférico",
        380,
    ),
    (
        "GSM8K-test[0] — Janet's Ducks",
        "Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her "
        "friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. "
        "How much in dollars does she make every day at the farmers' market?",
        "18",
        380,
    ),
    (
        "GSM8K-test[2] — Josh House Flip",
        "Josh decides to try flipping a house.  He buys a house for $80,000 and then puts in $50,000 in repairs.  "
        "This increased the value of the house by 150%.  How much profit did he make?",
        "70000",
        380,
    ),
    (
        "GSM8K-test[3] — James Sprints",
        "James decides to run 3 sprints 3 times a week.  He runs 60 meters each sprint.  "
        "How many total meters does he run a week?",
        "540",
        360,
    ),
]


def trigram_diversity(token_ids: list[int]) -> float:
    if len(token_ids) < 6:
        return 0.0
    tris = [tuple(token_ids[i : i + 3]) for i in range(len(token_ids) - 2)]
    return len(set(tris)) / len(tris)


def attach_v4_lora(model, r: int, alpha: float) -> list[str]:
    attached = []
    l0 = model.model.layers[0]
    for ap in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.down_proj"):
        mod = l0.get_submodule(ap)
        assert isinstance(mod, Int8Linear)
        mod.enable_lora(r=r, alpha=alpha)
        attached.append(f"model.layers.0.{ap}")
    for l in range(1, len(model.model.layers)):
        ly = model.model.layers[l]
        for ap in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.shared_experts.down_proj"):
            mod = ly.get_submodule(ap)
            assert isinstance(mod, Int8Linear)
            mod.enable_lora(r=r, alpha=alpha)
            attached.append(f"model.layers.{l}.{ap}")
    return attached


def load_ckpt_weights(model, ckpt_dir: str) -> tuple[int, float]:
    meta_path = os.path.join(ckpt_dir, "heal_meta.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    base_dk = int(getattr(model.config, "moe_intermediate_size", 0))
    assert int(meta["moe_intermediate_size"]) == base_dk, f"moe_intermediate_size mismatch: {meta['moe_intermediate_size']} != {base_dk}"
    r = int(meta["lora_r"])
    alpha = float(meta["lora_alpha"])
    attach_v4_lora(model, r=r, alpha=alpha)

    st_path = os.path.join(ckpt_dir, "v4_healed_params.safetensors")
    sd = load_safetensors(st_path, device="cpu")
    p_map = dict(model.named_parameters())
    for k, v in sd.items():
        assert k in p_map, f"Missing param {k}"
        p_map[k].data.copy_(v.to(device=p_map[k].device, dtype=p_map[k].dtype))
    print(f"Restored {len(sd)} FP32 tensors (r={r}, alpha={alpha}) from {st_path}", flush=True)
    return r, alpha


def save_v4_checkpoint(model, out_dir: str, step: int, kl_cursor: int, sft_cursor: int, cfg: dict):
    """Save ALL 510 healed FP32 tensors (LoRA A/B + post_expert_norm + frozen healed router) for drop-in merge compatibility."""
    os.makedirs(out_dir, exist_ok=True)
    tensors = {}
    for name, p in model.named_parameters():
        if p.requires_grad or "lora_" in name or "post_expert_norm.weight" in name or "mlp.gate.linear.weight" in name:
            tensors[name] = p.detach().to("cpu", dtype=torch.float32).contiguous()
    assert len(tensors) == 510, f"Expected 510 drop-in healed tensors, got {len(tensors)}"
    out_st = os.path.join(out_dir, "v4_healed_params.safetensors")
    tmp_st = out_st + ".tmp"
    save_safetensors(tensors, tmp_st)
    os.replace(tmp_st, out_st)

    meta = {
        "step": step,
        "kl_cursor": kl_cursor,
        "sft_cursor": sft_cursor,
        "moe_intermediate_size": int(getattr(model.config, "moe_intermediate_size", 0)),
        "lora_r": cfg["lora_r"],
        "lora_alpha": cfg["lora_alpha"],
        "num_tensors": len(tensors),
        "cfg": cfg,
    }
    with open(os.path.join(out_dir, "heal_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"  [Checkpoint saved] {out_dir} ({len(tensors)} FP32 tensors, {os.path.getsize(out_st)/1e6:.1f} MB)", flush=True)


def assert_kl_causal_alignment(kl_path: str, seq_offset: int, n_needed: int) -> int:
    assert os.path.exists(kl_path), f"Missing {kl_path}"
    with safe_open(kl_path, framework="pt", device="cpu") as f:
        n_total = int(f.get_slice("tokens").get_shape()[0])
        assert seq_offset + n_needed <= n_total, f"KL range {seq_offset}+{n_needed} > {n_total}"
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


def make_1indexed_warmup_cosine_scheduler(optimizer, warmup_steps: int, max_steps: int, min_lr_ratio: float = 0.1):
    """1-indexed schedule so Step 1 uses `1/warmup` (NEVER 0.0!) and decays smoothly to `min_lr_ratio`."""
    def lr_lambda(step_idx: int) -> float:
        s = step_idx + 1  # Step 1 -> s=1
        if warmup_steps > 0 and s <= warmup_steps:
            return float(s) / float(warmup_steps)
        prog = float(s - warmup_steps) / float(max(1, max_steps - warmup_steps))
        prog = min(max(prog, 0.0), 1.0)
        cos = 0.5 * (1.0 + math.cos(math.pi * prog))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cos
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def test_1step_vram_1024(model, device: torch.device, ce_chunk: int = 128, max_safe_gib: float = 96.5) -> tuple[bool, float]:
    """
    Pre-flight 1-step forward + chunked backward at `seq_len=1024` (NO optimizer.step, zero weights moved!).
    Returns (fits_safely, peak_gib).
    """
    print(f"\n[VRAM Pre-Flight] Testing 1-step forward+backward at seq_len=1024 (safe ceiling={max_safe_gib:.1f} GiB / 99.74 GiB VGM)...", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model.zero_grad(set_to_none=True)

    backbone = model.model
    embed_mod = model.model.embed_tokens
    lm_head = model.lm_head
    sw = int(getattr(model.config, "sliding_window", 512))

    fits = False
    peak_gib = 999.0
    try:
        t0 = time.time()
        tok_cpu = torch.randint(100, 10000, (1, 1024), dtype=torch.long)
        inputs_embeds = embed_mod(tok_cpu).detach().requires_grad_(True)
        attn_ov = sdpa_causal_mask_override(tok_cpu.shape[1], sw)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden_states = backbone(inputs_embeds=inputs_embeds, attention_mask=attn_ov, use_cache=False).last_hidden_state
        shift_hidden = hidden_states[:, :-1, :].contiguous()
        shift_labels_cpu = tok_cpu[:, 1:].contiguous()
        n_pred = shift_labels_cpu.numel()
        chunked_sft_ce_loss_backward(
            shift_hidden,
            shift_labels_cpu,
            lm_head,
            scale=1.0 / float(n_pred),
            ce_chunk=ce_chunk,
            device=device,
        )
        del inputs_embeds, hidden_states, shift_hidden, shift_labels_cpu, tok_cpu
        torch.cuda.synchronize(device)
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        fits = peak_gib <= max_safe_gib
        dt = time.time() - t0
        print(
            f"[VRAM Pre-Flight] seq_len=1024 finished in {dt:.1f}s | Peak={peak_gib:.2f} GiB / 99.74 GiB "
            f"(margin {99.74 - peak_gib:+.2f} GiB) -> {'USE 1024 CORPUS' if fits else 'EXCEEDS SAFE CEILING -> FALLBACK 512'}",
            flush=True,
        )
    except torch.cuda.OutOfMemoryError as e:
        print(f"[VRAM Pre-Flight] OOM at seq_len=1024 ({str(e)[:120]}) -> FALLBACK 512", flush=True)
        fits = False
    finally:
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    return fits, peak_gib


@torch.no_grad()
def eval_heldout_ce_and_ctrl(model, tokenizer, en_toks: torch.Tensor, es_toks: torch.Tensor, device: torch.device) -> dict:
    model.eval()
    model.config.use_cache = False
    sw = int(getattr(model.config, "sliding_window", 512))

    def _ce(toks_2d):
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

    en_ce, en_ppl = _ce(en_toks)
    es_ce, es_ppl = _ce(es_toks)
    comb_ce = 0.5 * (en_ce + es_ce)

    eos_id = tokenizer.eos_token_id
    ctrl3_id = tokenizer.convert_tokens_to_ids("<ctrl3>")
    c100_probs, c3_probs = {}, {}
    for label, prompt in CHAT_PROB_PROBES:
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inp = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(input_ids=inp["input_ids"], use_cache=False).logits[0, -1].float()
        probs = torch.softmax(lg, dim=-1)
        c100_probs[label] = float(probs[eos_id].item())
        c3_probs[label] = float(probs[ctrl3_id].item())
        del inp, lg, probs

    return {
        "en_ce": en_ce, "en_ppl": en_ppl,
        "es_ce": es_ce, "es_ppl": es_ppl,
        "comb_ce": comb_ce, "comb_ppl": math.exp(comb_ce),
        "es_en_gap": es_ce - en_ce,
        "ctrl100_mean": sum(c100_probs.values()) / len(c100_probs),
        "ctrl3_mean": sum(c3_probs.values()) / len(c3_probs),
        "ctrl100_probs": c100_probs,
        "ctrl3_probs": c3_probs,
    }


@torch.no_grad()
def generate_one(
    model, tokenizer, device: torch.device, prompt: str, *,
    enable_thinking: bool, max_new_tokens: int, temperature: float, top_p: float, repetition_penalty: float, seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model.eval()
    model.config.use_cache = True
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ctrl2_id = tokenizer.convert_tokens_to_ids("<ctrl2>")
    eos_id = tokenizer.eos_token_id

    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    inp = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to(device)
    t_g = time.perf_counter()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        gen = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            pad_token_id=pad_id,
            use_cache=True,
        )
    dt = time.perf_counter() - t_g
    new_ids = gen[0][inp["input_ids"].shape[1]:].tolist()
    model.config.use_cache = False
    del inp, gen

    closed_ctrl2 = (ctrl2_id in new_ids)
    ctrl2_pos = new_ids.index(ctrl2_id) if closed_ctrl2 else -1
    hit_eos = (eos_id in new_ids)
    raw_text = tokenizer.decode(new_ids, skip_special_tokens=False).strip()
    return {
        "n_tok": len(new_ids),
        "dt": dt,
        "tps": len(new_ids) / max(dt, 1e-6),
        "closed_ctrl2": closed_ctrl2,
        "ctrl2_pos": ctrl2_pos,
        "hit_eos": hit_eos,
        "div": trigram_diversity(new_ids),
        "raw_text": raw_text,
    }


def classify_param_group(name: str) -> str:
    if "lora_" in name:
        return "lora"
    if "post_expert_norm.weight" in name:
        return "post_expert_norm"
    return "other"


def inspect_step1_gradients(model, kl_only_gnorm: float, strict: bool = True) -> bool:
    groups = ("lora", "post_expert_norm", "other")
    gsq = {g: 0.0 for g in groups}
    gmax = {g: 0.0 for g in groups}
    has_nan_inf = False
    for name, p in model.named_parameters():
        if not p.requires_grad:
            assert p.grad is None, f"FATAL: Frozen param `{name}` received a gradient!"
            continue
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        if not torch.isfinite(g).all():
            has_nan_inf = True
        gn = float(g.norm(2).item())
        gm = float(g.abs().max().item())
        grp = classify_param_group(name)
        gsq[grp] += gn * gn
        gmax[grp] = max(gmax[grp], gm)

    tot_sq = sum(gsq.values())
    tot_l2 = math.sqrt(tot_sq)
    print("\n=== GATE 1: Step-1 Pre-Clip Gradient Health Check ===", flush=True)
    print(f"KL-only (3/4 micro-batches) L2={kl_only_gnorm:.4f} -> Total (KL+SFT) L2={tot_l2:.4f} | NaN/Inf={has_nan_inf}", flush=True)
    fails = []
    if has_nan_inf:
        fails.append("NaN/Inf in Step-1 gradients")
    for grp in groups:
        l2 = math.sqrt(gsq[grp])
        pct = 100.0 * gsq[grp] / max(tot_sq, 1e-12)
        print(f"  {grp:18s}: L2={l2:10.4f} | norm^2 share={pct:6.2f}% | max_abs={gmax[grp]:.5f}", flush=True)
        if l2 > 50.0:
            fails.append(f"Group '{grp}' L2 ({l2:.2f}) > 50.0")
        if grp == "other" and l2 > 0.0:
            fails.append(f"Unexpected trainable group 'other' L2={l2:.4f}")
        if grp != "lora" and pct > 90.0:
            fails.append(f"Non-LoRA group '{grp}' dominates {pct:.2f}% (>90%) of norm^2")
    if fails:
        print("GATE 1 FAILED:", "; ".join(fails), flush=True)
        if strict:
            sys.exit(2)
    else:
        print("GATE 1 PASSED: Gradients finite, balanced, router/RMSNorms strictly frozen.\n", flush=True)
    return len(fails) == 0


@torch.no_grad()
def param_drift_stats(params: list[torch.nn.Parameter], init_cpu: list[torch.Tensor]) -> tuple[float, float]:
    sq_sum, n_tot, max_abs = 0.0, 0, 0.0
    for p, p0 in zip(params, init_cpu):
        d = p.detach().to("cpu", dtype=torch.float32) - p0.float()
        sq_sum += float(d.pow(2).sum().item())
        n_tot += d.numel()
        m = float(d.abs().max().item())
        if m > max_abs:
            max_abs = m
    return math.sqrt(sq_sum / max(n_tot, 1)), max_abs


def main():
    parser = argparse.ArgumentParser(description="Blinded Thinking-Heal for Ergo-158B-SlimMoE-v4 (resuming ckpt_120)")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--ckpt-dir", type=str, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--kl-path", type=str, default=DEFAULT_KL_PATH)
    parser.add_argument("--corpus-1024", type=str, default=DEFAULT_CORPUS_1024)
    parser.add_argument("--corpus-512", type=str, default=DEFAULT_CORPUS_512)
    parser.add_argument("--out-prefix", type=str, default=os.path.join(V4_PREP_DIR, "heal_v4_thinking"))
    parser.add_argument("--kl-seq-offset", type=int, default=510)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--eval-mid-step", type=int, default=25)
    parser.add_argument("--alpha-kl", type=float, default=0.70)
    parser.add_argument("--w-sft", type=float, default=0.40)
    parser.add_argument("--lr-lora", type=float, default=4.0e-5)
    parser.add_argument("--lr-expert-norm", type=float, default=1.0e-4)
    parser.add_argument("--kl-batch-size", type=int, default=3, choices=[1, 3], help="Batch size for the 3 KL anchor sequences (3 = single batched [3, 512] pass, exact parity with 3x1)")
    parser.add_argument("--ce-chunk", type=int, default=128)
    parser.add_argument("--vram-1024-ceiling", type=float, default=96.5)
    parser.add_argument("--skip-vram-test", action="store_true", help="Skip 1024 VRAM pre-flight test (already verified at 93.80 GiB) and use 1024 corpus directly")
    parser.add_argument("--force-corpus-512", action="store_true")
    parser.add_argument("--early-stop-ce", type=float, default=3.21)
    parser.add_argument("--early-stop-es-en", type=float, default=0.05)
    parser.add_argument("--early-stop-ctrl3", type=float, default=0.01)
    parser.add_argument("--max-grad-norm-abort", type=float, default=50.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed)
    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(
        f"=== Ergo-158B-SlimMoE-v4 Blinded Thinking-Heal | GPU: {props.name} "
        f"({props.total_memory/1e9:.2f} GB / {props.total_memory/1024**3:.2f} GiB) ===",
        flush=True,
    )

    grad_accum = 4  # Fixed 3 KL + 1 SFT (75%/25% micro-batches, ~71%/29% effective loss weight with w_sft=0.40)
    n_kl_needed = args.max_steps * 3
    assert_kl_causal_alignment(args.kl_path, args.kl_seq_offset, n_kl_needed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    if not getattr(tokenizer, "chat_template", None):
        with open(os.path.join(args.model_dir, "chat_template.jinja"), "r", encoding="utf-8") as f:
            tokenizer.chat_template = f.read()
    ctrl1_id = tokenizer.convert_tokens_to_ids("<ctrl1>")
    ctrl2_id = tokenizer.convert_tokens_to_ids("<ctrl2>")
    ctrl100_id = tokenizer.convert_tokens_to_ids("<ctrl100>")
    assert (ctrl1_id, ctrl2_id, ctrl100_id) == (8, 9, 248)

    cd = torch.load(LIVE_CANARY_PATH, map_location="cpu", weights_only=True)
    all_can = cd["tokens"].long()
    n_en = int(cd["n_en"])
    en_eval_toks, es_eval_toks = all_can[:n_en], all_can[n_en:]

    # 1. Load v4 + restore ckpt_120 (510 FP32 tensors)
    torch.cuda.reset_peak_memory_stats(device)
    model, _ = load_ergo_v4_model(args.model_dir, device=device, int8_skeleton=True, cpu_embed=True, verbose=True)
    model.config.use_cache = False
    lora_r, lora_alpha = load_ckpt_weights(model, args.ckpt_dir)

    # 2. Freeze everything, then unlock ONLY Int8Linear LoRA + post_expert_norm.weight (router FROZEN!)
    for p in model.parameters():
        p.requires_grad_(False)

    lora_params, exp_norm_params = [], []
    router_params_frozen = []
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad_(True)
            assert p.dtype == torch.float32
            lora_params.append(p)
        elif "post_expert_norm.weight" in name:
            p.requires_grad_(True)
            assert p.dtype == torch.float32
            exp_norm_params.append(p)
        elif "mlp.gate.linear.weight" in name:
            router_params_frozen.append(p)

    # STRICT parameter-name assertions (never class-level!)
    for bad_sub in FORBIDDEN_TRAINABLE_SUBSTRINGS:
        bad_hits = [n for n, p in model.named_parameters() if p.requires_grad and bad_sub in n]
        assert len(bad_hits) == 0, f"FATAL: Forbidden trainable param matching `{bad_sub}`: {bad_hits[:5]}"
    assert len(lora_params) == 384, f"Expected 384 LoRA params, got {len(lora_params)}"
    assert len(exp_norm_params) == 63, f"Expected 63 post_expert_norm params, got {len(exp_norm_params)}"
    assert len(router_params_frozen) == 63 and all(not p.requires_grad for p in router_params_frozen)
    assert sum(1 for n, p in model.named_parameters() if p.requires_grad and classify_param_group(n) == "other") == 0

    print(
        f"Trainable params verified -> LoRA: {len(lora_params)} tensors ({sum(p.numel() for p in lora_params):,}) | "
        f"post_expert_norm: {len(exp_norm_params)} tensors ({sum(p.numel() for p in exp_norm_params):,}) | "
        f"router/ErgoRMSNorm/residual_gate/up_proj/lm_head: 0 trainable (ALL ASSERTS PASS!)",
        flush=True,
    )

    exp_norm_init_cpu = [p.detach().to("cpu", dtype=torch.float32).clone() for p in exp_norm_params]
    router_init_cpu = [p.detach().to("cpu", dtype=torch.float32).clone() for p in router_params_frozen]

    # 3. Step-0 Exact Baseline Check (verify parity with ckpt_120 = 3.1752 before GC!)
    print("\n[Step-0 Baseline] Checking ckpt_120 held-out CE (8 EN + 8 ES) & <ctrl3>/<ctrl100>...", flush=True)
    ev0 = eval_heldout_ce_and_ctrl(model, tokenizer, en_eval_toks, es_eval_toks, device)
    print(
        f"[Val @ step  0/{args.max_steps}] EN={ev0['en_ce']:.4f} | ES={ev0['es_ce']:.4f} | "
        f"Comb={ev0['comb_ce']:.4f} (PPL {ev0['comb_ppl']:.2f}) | ES-EN={ev0['es_en_gap']:+.4f} | "
        f"ctrl100={ev0['ctrl100_mean']:.4f} | ctrl3={ev0['ctrl3_mean']:.4f}",
        flush=True,
    )

    # 4. Enable gradient checkpointing & run 1-step VRAM pre-flight test at seq_len=1024
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    if args.force_corpus_512:
        use_1024, vram_test_gib = False, 0.0
    elif args.skip_vram_test:
        use_1024, vram_test_gib = True, 93.80
        print("\n[VRAM Pre-Flight] Skipped (--skip-vram-test; previously verified 93.80 GiB / 99.74 GiB at seq_len=1024) -> USE 1024 CORPUS", flush=True)
    else:
        use_1024, vram_test_gib = test_1step_vram_1024(model, device, ce_chunk=args.ce_chunk, max_safe_gib=args.vram_1024_ceiling)

    corpus_path = args.corpus_1024 if use_1024 else args.corpus_512
    corpus_tag = "1024" if use_1024 else "512"
    sft_corpus = torch.load(corpus_path, map_location="cpu", weights_only=False)
    assert len(sft_corpus) >= args.max_steps, f"Corpus {corpus_path} has {len(sft_corpus)} < {args.max_steps}"
    # Re-verify 100% integrity of the active slice
    for i in range(args.max_steps):
        it = sft_corpus[i]
        ids = it["input_ids"].tolist()
        plen = int(it["prompt_len"])
        assert ids[plen - 1] == ctrl1_id and ctrl2_id in ids[plen:] and ids[-1] == ctrl100_id
        assert len(ids) <= (1024 if use_1024 else 512)
    n_es_active = sum(1 for it in sft_corpus[:args.max_steps] if it["lang"] == "es")
    max_sft_len = max(int(it["total_len"]) for it in sft_corpus[:args.max_steps])
    print(
        f"Loaded active SFT thinking corpus [{corpus_tag}]: {corpus_path} | "
        f"first {args.max_steps}: EN={args.max_steps - n_es_active} / ES={n_es_active} | max_len={max_sft_len} tok (0 truncation!)",
        flush=True,
    )

    cfg = {
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "max_steps": args.max_steps,
        "warmup_steps": args.warmup_steps,
        "grad_accum": grad_accum,
        "kl_per_step": 3,
        "sft_per_step": 1,
        "alpha_kl": args.alpha_kl,
        "w_sft": args.w_sft,
        "lr_lora": args.lr_lora,
        "lr_expert_norm": args.lr_expert_norm,
        "lr_router": 0.0,
        "corpus_tag": corpus_tag,
        "vram_1024_test_gib": round(vram_test_gib, 3),
        "kl_seq_offset": args.kl_seq_offset,
    }

    opt_groups = [
        {"name": "lora", "params": lora_params, "lr": args.lr_lora},
        {"name": "post_expert_norm", "params": exp_norm_params, "lr": args.lr_expert_norm},
    ]
    all_trainable = lora_params + exp_norm_params
    optimizer = Adafactor(opt_groups, relative_step=False, scale_parameter=False, warmup_init=False)
    scheduler = make_1indexed_warmup_cosine_scheduler(optimizer, args.warmup_steps, args.max_steps, min_lr_ratio=0.1)

    csv_path = f"{args.out_prefix}_metrics.csv"
    val_csv_path = f"{args.out_prefix}_val_curve.csv"
    fieldnames = [
        "step", "loss_total", "kl_mb_loss", "kl_val", "kl_ce", "sft_ce", "sft_share_pct",
        "sft_lang", "sft_len", "sft_id", "grad_norm", "lr_lora", "lr_exp_norm",
        "enorm_rms_d", "enorm_max_d", "step_time_s", "peak_vram_gib",
    ]
    val_fields = ["step", "en_ce", "es_ce", "comb_ce", "comb_ppl", "es_en_gap", "ctrl100_mean", "ctrl3_mean"]
    val_rows = [{
        "step": 0,
        "en_ce": round(ev0["en_ce"], 5),
        "es_ce": round(ev0["es_ce"], 5),
        "comb_ce": round(ev0["comb_ce"], 5),
        "comb_ppl": round(ev0["comb_ppl"], 3),
        "es_en_gap": round(ev0["es_en_gap"], 5),
        "ctrl100_mean": round(ev0["ctrl100_mean"], 5),
        "ctrl3_mean": round(ev0["ctrl3_mean"], 5),
    }]
    with open(val_csv_path, "w", newline="", encoding="utf-8") as vf:
        vw = csv.DictWriter(vf, fieldnames=val_fields)
        vw.writeheader()
        vw.writerows(val_rows)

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
    w_sft = args.w_sft
    kl_bs = int(args.kl_batch_size)
    assert 3 % kl_bs == 0, f"kl_batch_size ({kl_bs}) must divide 3"

    kl_handle = safe_open(args.kl_path, framework="pt", device="cpu")
    sl_tokens = kl_handle.get_slice("tokens")
    sl_t_idx = kl_handle.get_slice("top64_idx")
    sl_t_lg = kl_handle.get_slice("top64_logits")
    sl_t_lse = kl_handle.get_slice("logsumexp")

    kl_cursor = args.kl_seq_offset
    sft_cursor = 0
    early_stopped = False
    mid_train_gen = None
    completed_steps = 0
    gnorm_history, kl_loss_history, sft_ce_history = [], [], []
    enorm_rms_d = enorm_max_d = 0.0

    print(
        f"\nStarting Blinded Thinking-Heal: {args.max_steps} steps x (3 KL [B={kl_bs}] + 1 SFT [{corpus_tag}]) | "
        f"KL={alpha_kl:.2f}*KL+{alpha_ce:.2f}*CE | w_sft={w_sft:.2f} | ce_chunk={args.ce_chunk} | "
        f"LRs=(lora={args.lr_lora:.1e}, exp_norm={args.lr_expert_norm:.1e}, router=0) | "
        f"Val@step {args.eval_mid_step} early-stop=(CE>{args.early_stop_ce}, ES-EN>{args.early_stop_es_en}, ctrl3>{args.early_stop_ctrl3})",
        flush=True,
    )

    try:
        for step in range(1, args.max_steps + 1):
            t_step = time.time()
            optimizer.zero_grad(set_to_none=True)
            kl_mb_loss_sum = 0.0  # sum of (0.7*KL + 0.3*CE) across the 3 KL sequences
            kl_only_sum = 0.0
            kl_ce_sum = 0.0

            # --- 3 KL Anchor Sequences (batched as `3 // kl_bs` forward/backward passes, exact 1/4 per sequence) ---
            for _ in range(3 // kl_bs):
                s0 = kl_cursor
                s1 = kl_cursor + kl_bs
                kl_cursor = s1
                tok_cpu = sl_tokens[s0:s1].long()               # [B, 512]
                t_idx_cpu = sl_t_idx[s0:s1, :-1, :].long()      # [B, 511, 64]
                t_lg_cpu = sl_t_lg[s0:s1, :-1, :].float()       # [B, 511, 64]
                t_lse_cpu = sl_t_lse[s0:s1, :-1].float()        # [B, 511]

                inputs_embeds = embed_mod(tok_cpu).detach().requires_grad_(True)
                attn_ov = sdpa_causal_mask_override(tok_cpu.shape[1], sliding_window)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hidden_states = backbone(
                        inputs_embeds=inputs_embeds, attention_mask=attn_ov, use_cache=False
                    ).last_hidden_state

                shift_hidden = hidden_states[:, :-1, :].contiguous()
                shift_labels_cpu = tok_cpu[:, 1:].contiguous()
                n_pred_per_seq = shift_labels_cpu.shape[1]
                # Exact 1/4 weight per sequence regardless of kl_bs=1 or kl_bs=3!
                kl_stats = chunked_kl_ce_loss_backward(
                    shift_hidden,
                    shift_labels_cpu,
                    t_idx_cpu,
                    t_lg_cpu,
                    t_lse_cpu,
                    lm_head,
                    alpha_kl=alpha_kl,
                    denom=float(n_pred_per_seq * grad_accum),
                    ce_chunk=args.ce_chunk,
                    device=device,
                )
                kl_mb_loss_sum += kl_stats["loss"] * grad_accum
                kl_only_sum += kl_stats["kl_sum"] / float(n_pred_per_seq)
                kl_ce_sum += kl_stats["ce_sum"] / float(n_pred_per_seq)
                del inputs_embeds, hidden_states, shift_hidden, shift_labels_cpu, tok_cpu, t_idx_cpu, t_lg_cpu, t_lse_cpu

            kl_only_gnorm = 0.0
            if step == 1:
                kl_sq = sum(float(p.grad.detach().float().norm(2).item()) ** 2 for p in all_trainable if p.grad is not None)
                kl_only_gnorm = math.sqrt(kl_sq)

            # --- 1 SFT Thinking Micro-batch (exact [1, L], prompt masked through <ctrl1>, scaled by w_sft / 4) ---
            sft_item = sft_corpus[sft_cursor]
            sft_cursor += 1
            sft_tok_cpu = sft_item["input_ids"].long().unsqueeze(0)  # [1, L]
            plen = int(sft_item["prompt_len"])
            assert sft_tok_cpu[0, plen - 1].item() == ctrl1_id
            assert sft_tok_cpu[0, -1].item() == ctrl100_id

            sft_labels_full = sft_tok_cpu.clone()
            sft_labels_full[:, :plen] = -100  # masks prompt through <ctrl1> inclusive!
            shift_sft_labels_cpu = sft_labels_full[:, 1:].contiguous()
            n_active = int((shift_sft_labels_cpu != -100).sum().item())  # CPU count (zero GPU sync!)
            assert n_active == (sft_tok_cpu.shape[1] - plen), f"Mask alignment mismatch: {n_active} vs {sft_tok_cpu.shape[1]-plen}"

            inputs_embeds = embed_mod(sft_tok_cpu).detach().requires_grad_(True)
            attn_ov = sdpa_causal_mask_override(sft_tok_cpu.shape[1], sliding_window)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hidden_states = backbone(
                    inputs_embeds=inputs_embeds, attention_mask=attn_ov, use_cache=False
                ).last_hidden_state

            shift_hidden = hidden_states[:, :-1, :].contiguous()
            # Exact w_sft / 4 scaling (NO double division by 4!) with single-LSE & CPU empty-chunk skip
            sft_ce_sum_val = chunked_sft_ce_loss_backward(
                shift_hidden,
                shift_sft_labels_cpu,
                lm_head,
                scale=w_sft / float(n_active * grad_accum),
                ce_chunk=args.ce_chunk,
                device=device,
            )
            del inputs_embeds, hidden_states, shift_hidden, shift_sft_labels_cpu, sft_labels_full, sft_tok_cpu

            kl_mb_mean = kl_mb_loss_sum / 3.0
            kl_mean = kl_only_sum / 3.0
            kl_ce_mean = kl_ce_sum / 3.0
            sft_ce_mean = sft_ce_sum_val / float(n_active)
            loss_total = (kl_mb_loss_sum + w_sft * sft_ce_mean) / float(grad_accum)
            sft_share_pct = 100.0 * (w_sft * sft_ce_mean) / max(kl_mb_loss_sum + w_sft * sft_ce_mean, 1e-12)

            if not (math.isfinite(loss_total) and math.isfinite(sft_ce_mean) and math.isfinite(kl_mean)):
                raise RuntimeError(f"Non-finite loss at step {step}: total={loss_total}, kl={kl_mean}, sft_ce={sft_ce_mean}")

            if step == 1:
                inspect_step1_gradients(model, kl_only_gnorm=kl_only_gnorm, strict=True)

            grad_norm = torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).float().item()
            if (not math.isfinite(grad_norm)) or grad_norm > args.max_grad_norm_abort:
                print(f"\n[AUTO-ABORT] Step {step}: pre-clip gnorm={grad_norm:.4f} (> {args.max_grad_norm_abort})!", flush=True)
                sys.exit(3)

            optimizer.step()
            scheduler.step()
            completed_steps = step

            gnorm_history.append(grad_norm)
            kl_loss_history.append(kl_mb_mean)
            sft_ce_history.append(sft_ce_mean)
            step_dt = time.time() - t_step

            if step in (1, 5, 10, 15, 20, 25, 35, 50) or step == args.max_steps:
                enorm_rms_d, enorm_max_d = param_drift_stats(exp_norm_params, exp_norm_init_cpu)
                rtr_rms_d, rtr_max_d = param_drift_stats(router_params_frozen, router_init_cpu)
                assert rtr_max_d == 0.0, f"FATAL: Frozen router moved by {rtr_max_d}!"

            lrs = {g["name"]: lr for g, lr in zip(optimizer.param_groups, scheduler.get_last_lr())}
            peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            print(
                f"step={step:2d}/{args.max_steps} | tot={loss_total:6.4f} | KL_mb={kl_mb_mean:6.4f} (KL={kl_mean:5.3f} CE={kl_ce_mean:5.3f}) | "
                f"SFT_CE={sft_ce_mean:5.3f} (share={sft_share_pct:4.1f}% [{sft_item['lang']}:{sft_item['total_len']}t]) | "
                f"gnorm={grad_norm:5.2f} | enorm_d={enorm_rms_d:.4f}/{enorm_max_d:.3f} | "
                f"t={step_dt:.1f}s | peak={peak_gib:.2f}GiB",
                flush=True,
            )
            writer.writerow({
                "step": step,
                "loss_total": round(loss_total, 6),
                "kl_mb_loss": round(kl_mb_mean, 6),
                "kl_val": round(kl_mean, 6),
                "kl_ce": round(kl_ce_mean, 6),
                "sft_ce": round(sft_ce_mean, 6),
                "sft_share_pct": round(sft_share_pct, 2),
                "sft_lang": sft_item["lang"],
                "sft_len": sft_item["total_len"],
                "sft_id": sft_item["id"],
                "grad_norm": round(grad_norm, 4),
                "lr_lora": f"{lrs['lora']:.6e}",
                "lr_exp_norm": f"{lrs['post_expert_norm']:.6e}",
                "enorm_rms_d": round(enorm_rms_d, 6),
                "enorm_max_d": round(enorm_max_d, 6),
                "step_time_s": round(step_dt, 2),
                "peak_vram_gib": round(peak_gib, 3),
            })
            csv_file.flush()

            # --- Mid-run Validation Gate @ Step 25 ---
            if args.eval_mid_step > 0 and step == args.eval_mid_step and step < args.max_steps:
                save_v4_checkpoint(model, f"{args.out_prefix}_ckpt_{step}", step, kl_cursor, sft_cursor, cfg)
                model.gradient_checkpointing_disable()
                torch.cuda.empty_cache()
                print(f"\n[Val @ step {step}/{args.max_steps}] Running held-out CE + 1 Train Word Problem check...", flush=True)
                t_ev = time.time()
                ev_mid = eval_heldout_ce_and_ctrl(model, tokenizer, en_eval_toks, es_eval_toks, device)
                val_rows.append({
                    "step": step,
                    "en_ce": round(ev_mid["en_ce"], 5),
                    "es_ce": round(ev_mid["es_ce"], 5),
                    "comb_ce": round(ev_mid["comb_ce"], 5),
                    "comb_ppl": round(ev_mid["comb_ppl"], 3),
                    "es_en_gap": round(ev_mid["es_en_gap"], 5),
                    "ctrl100_mean": round(ev_mid["ctrl100_mean"], 5),
                    "ctrl3_mean": round(ev_mid["ctrl3_mean"], 5),
                })
                with open(val_csv_path, "w", newline="", encoding="utf-8") as vf:
                    vw = csv.DictWriter(vf, fieldnames=val_fields)
                    vw.writeheader()
                    vw.writerows(val_rows)

                d_ce = ev_mid["comb_ce"] - ev0["comb_ce"]
                print(
                    f"  [Val @ step {step}] EN={ev_mid['en_ce']:.4f} | ES={ev_mid['es_ce']:.4f} | "
                    f"Comb={ev_mid['comb_ce']:.4f} (Delta0={d_ce:+.4f}, PPL {ev_mid['comb_ppl']:.2f}) | "
                    f"ES-EN={ev_mid['es_en_gap']:+.4f} | ctrl100={ev_mid['ctrl100_mean']:.4f} | ctrl3={ev_mid['ctrl3_mean']:.4f} "
                    f"({time.time()-t_ev:.1f}s)",
                    flush=True,
                )

                # Early-stop check BEFORE spending ~7 min generating Train prompt if CE already broke!
                stop_reasons = []
                if ev_mid["comb_ce"] > args.early_stop_ce:
                    stop_reasons.append(f"Comb CE {ev_mid['comb_ce']:.4f} > {args.early_stop_ce:.2f}")
                if abs(ev_mid["es_en_gap"]) > args.early_stop_es_en:
                    stop_reasons.append(f"|ES-EN| {abs(ev_mid['es_en_gap']):.4f} > {args.early_stop_es_en:.2f}")
                if ev_mid["ctrl3_mean"] > args.early_stop_ctrl3:
                    stop_reasons.append(f"<ctrl3> {ev_mid['ctrl3_mean']:.4f} > {args.early_stop_ctrl3:.3f}")

                mid_train_gen = generate_one(
                    model, tokenizer, device, TRAIN_PROMPT[1],
                    enable_thinking=True, max_new_tokens=TRAIN_PROMPT[3],
                    temperature=0.6, top_p=0.95, repetition_penalty=1.05, seed=42,
                )
                print(
                    f"  [Step-25 Train Probe | {mid_train_gen['n_tok']} tok ({mid_train_gen['tps']:.2f} tok/s) | "
                    f"closed_<ctrl2>={mid_train_gen['closed_ctrl2']} (pos={mid_train_gen['ctrl2_pos']}) | "
                    f"eos={mid_train_gen['hit_eos']} | div={mid_train_gen['div']:.2f}]\n"
                    f"{mid_train_gen['raw_text']}\n",
                    flush=True,
                )

                if stop_reasons:
                    print(f"[EARLY-STOP @ STEP {step}] Guard triggered: {'; '.join(stop_reasons)}. Halting cleanly!", flush=True)
                    early_stopped = True
                    ev_mid_saved = ev_mid
                    break

                torch.cuda.empty_cache()
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                model.train()
    finally:
        csv_file.close()
        del kl_handle

    final_ckpt_dir = f"{args.out_prefix}_ckpt_{completed_steps}"
    if not (early_stopped and completed_steps == args.eval_mid_step):
        save_v4_checkpoint(model, final_ckpt_dir, completed_steps, kl_cursor, sft_cursor, cfg)

    # 5. Final Compact PyTorch Eval (~35-45 min, NO GSM8K-50 in PyTorch!)
    model.gradient_checkpointing_disable()
    torch.cuda.empty_cache()
    if early_stopped:
        ev_fin = ev_mid_saved
        print(f"\n=== Early-Stopped @ Step {completed_steps} — skipping 6-prompt final battery (ckpt_{completed_steps} preserved) ===", flush=True)
        dual_gen = {"n_tok": 0, "tps": 0.0, "hit_eos": False, "div": 0.0, "raw_text": "(skipped due to Step-25 early stop)"}
        thinking_results = []
    else:
        print(f"\n=== Final Post-Thinking-Heal Evaluation @ Step {completed_steps} ===", flush=True)
        ev_fin = eval_heldout_ce_and_ctrl(model, tokenizer, en_eval_toks, es_eval_toks, device)
        val_rows.append({
            "step": completed_steps,
            "en_ce": round(ev_fin["en_ce"], 5),
            "es_ce": round(ev_fin["es_ce"], 5),
            "comb_ce": round(ev_fin["comb_ce"], 5),
            "comb_ppl": round(ev_fin["comb_ppl"], 3),
            "es_en_gap": round(ev_fin["es_en_gap"], 5),
            "ctrl100_mean": round(ev_fin["ctrl100_mean"], 5),
            "ctrl3_mean": round(ev_fin["ctrl3_mean"], 5),
        })
        with open(val_csv_path, "w", newline="", encoding="utf-8") as vf:
            vw = csv.DictWriter(vf, fieldnames=val_fields)
            vw.writeheader()
            vw.writerows(val_rows)

        print(
            f"[Final Held-Out CE @ step {completed_steps}] EN={ev_fin['en_ce']:.4f} | ES={ev_fin['es_ce']:.4f} | "
            f"Comb={ev_fin['comb_ce']:.4f} (Delta0={ev_fin['comb_ce'] - ev0['comb_ce']:+.4f}, PPL {ev_fin['comb_ppl']:.2f}) | "
            f"ES-EN={ev_fin['es_en_gap']:+.4f} | ctrl100={ev_fin['ctrl100_mean']:.4f} | ctrl3={ev_fin['ctrl3_mean']:.4f}",
            flush=True,
        )

        # Dual-mode check (enable_thinking=False)
        dual_gen = generate_one(
            model, tokenizer, device,
            "Explica brevemente por qué el cielo es azul y por qué al atardecer se vuelve rojizo.",
            enable_thinking=False, max_new_tokens=120, temperature=0.2, top_p=0.95, repetition_penalty=1.0, seed=42,
        )
        print(
            f"\n[Dual-Mode enable_thinking=False | {dual_gen['n_tok']} tok ({dual_gen['tps']:.2f} tok/s) | "
            f"eos={dual_gen['hit_eos']} | div={dual_gen['div']:.2f}]\n{dual_gen['raw_text']}\n",
            flush=True,
        )

        # 6-Prompt Thinking Battery (enable_thinking=True, temp=0.6, top_p=0.95, rep=1.05)
        thinking_results = []
        for label, prompt, gold, max_tok in FINAL_THINKING_BATTERY:
            res = generate_one(
                model, tokenizer, device, prompt,
                enable_thinking=True, max_new_tokens=max_tok,
                temperature=0.6, top_p=0.95, repetition_penalty=1.05, seed=42,
            )
            res["label"] = label
            res["prompt"] = prompt
            res["gold"] = gold
            thinking_results.append(res)
            print(
                f"\n[{label} | {res['n_tok']} tok ({res['tps']:.2f} tok/s) | "
                f"closed_<ctrl2>={res['closed_ctrl2']} (pos={res['ctrl2_pos']}) | eos={res['hit_eos']} | div={res['div']:.2f} | gold={gold}]\n"
                f"{res['raw_text']}",
                flush=True,
            )

    # Approval Gates Check
    n_closed = sum(1 for r in thinking_results if r["closed_ctrl2"])
    mean_div = sum(r["div"] for r in thinking_results) / max(len(thinking_results), 1)
    gate_ce = ev_fin["comb_ce"] <= 3.20
    gate_biling = abs(ev_fin["es_en_gap"]) < 0.04
    gate_ctrl3 = ev_fin["ctrl3_mean"] < 0.005
    gate_dual = (not early_stopped) and dual_gen["div"] >= 0.65 and ("<ctrl3>" not in dual_gen["raw_text"])
    gate_think_close = (not early_stopped) and n_closed >= 5
    gate_think_div = (not early_stopped) and mean_div > 0.65
    all_pass = gate_ce and gate_biling and gate_ctrl3 and gate_dual and gate_think_close and gate_think_div
    verdict = "APROBADO -> listo para merge_v4 + GGUF + GSM8K-50 en llama.cpp" if all_pass else "REVISAR COMPUERTAS ANTES DE MERGE"

    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    md = [
        f"# Blinded Thinking-Heal Report — `Ergo-158B-SlimMoE-v4` (Step `{completed_steps}`)",
        "",
        f"- **Base Checkpoint:** `{args.ckpt_dir}` (`CE = {ev0['comb_ce']:.4f}`)",
        f"- **Output Checkpoint:** `{final_ckpt_dir}` (`510` FP32 tensors, drop-in for `merge_v4_ckpt120.py`)",
        f"- **Corpus Used:** `thinking_corpus_{corpus_tag}.pt` (1-step `1024` VRAM test: `{vram_test_gib:.2f} GiB`)",
        f"- **Schedule:** `{completed_steps}/{args.max_steps}` steps × `(3 KL + 1 SFT)`, `w_sft={w_sft}`, `lr_lora={args.lr_lora:.1e}`, `lr_exp_norm={args.lr_expert_norm:.1e}`, `router=FROZEN`",
        f"- **Runtime:** `{(time.time()-t_start)/60:.1f} min` (`{(time.time()-t_start)/3600:.2f} h`) | **Peak VRAM:** `{peak_gib:.2f} GiB` / `99.74 GiB` VGM | **Early-Stopped:** `{early_stopped}`",
        "",
        "## 1. Compuertas de Aprobación",
        "",
        "| Compuerta | Umbral | Valor Medido | Estado |",
        "|---|---|---:|:---:|",
        f"| Held-out CE Comb | `<= 3.2000` | **`{ev_fin['comb_ce']:.4f}`** (`Δ={ev_fin['comb_ce']-ev0['comb_ce']:+.4f}`) | {'PASS' if gate_ce else 'FAIL'} |",
        f"| Paridad bilingüe `|ES - EN|` | `< 0.0400` | **`{ev_fin['es_en_gap']:+.4f}`** (`EN {ev_fin['en_ce']:.4f}` / `ES {ev_fin['es_ce']:.4f}`) | {'PASS' if gate_biling else 'FAIL'} |",
        f"| `<ctrl3>` Token-1 prob | `< 0.0050` | **`{ev_fin['ctrl3_mean']:.4f}`** (`<ctrl100>={ev_fin['ctrl100_mean']:.4f}`) | {'PASS' if gate_ctrl3 else 'FAIL'} |",
        f"| Dual-Mode `enable_thinking=False` | `div >= 0.65`, limpio | `div={dual_gen['div']:.2f}`, `{dual_gen['n_tok']} tok` | {'PASS' if gate_dual else 'FAIL'} |",
        f"| Cierre `<ctrl2>` (`temp=0.6`) | `>= 5 / 6` | **`{n_closed} / 6`** | {'PASS' if gate_think_close else 'FAIL'} |",
        f"| Diversidad `enable_thinking=True` | `> 0.65` | **`{mean_div:.3f}`** | {'PASS' if gate_think_div else 'FAIL'} |",
        "",
        f"### VEREDICTO: **{verdict}**",
        "",
        "## 2. Dual-Mode Check (`enable_thinking=False`, `temp=0.2`)",
        f"- `{dual_gen['n_tok']} tok` (`{dual_gen['tps']:.2f} tok/s`), `eos={dual_gen['hit_eos']}`, `div={dual_gen['div']:.2f}`",
        "```text",
        dual_gen["raw_text"],
        "```",
        "",
        "## 3. Batería de 6 Prompts (`enable_thinking=True`, `temp=0.6, top_p=0.95, rep=1.05`)",
        "",
    ]
    for r in thinking_results:
        md.extend([
            f"### {r['label']} (`{r['n_tok']} tok`, `{r['tps']:.2f} tok/s`, `closed_<ctrl2>={r['closed_ctrl2']}` pos `{r['ctrl2_pos']}`, `eos={r['hit_eos']}`, `div={r['div']:.2f}`)",
            f"**Prompt:** {r['prompt']}",
            f"**Referencia esperada:** `{r['gold']}`",
            "",
            "```text",
            r["raw_text"],
            "```",
            "",
        ])
    if mid_train_gen is not None:
        md.extend([
            "## 4. Punto Intermedio (Step 25 — Train Word Problem)",
            f"- `{mid_train_gen['n_tok']} tok`, `closed_<ctrl2>={mid_train_gen['closed_ctrl2']}` pos `{mid_train_gen['ctrl2_pos']}`, `div={mid_train_gen['div']:.2f}`",
            "```text",
            mid_train_gen["raw_text"],
            "```",
            "",
        ])

    rep_path = f"{args.out_prefix}_report.md"
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"\n=== VEREDICTO: {verdict} ===", flush=True)
    print(f"Saved report -> {rep_path} | CSV -> {csv_path} | Ckpt -> {final_ckpt_dir}", flush=True)


if __name__ == "__main__":
    main()
