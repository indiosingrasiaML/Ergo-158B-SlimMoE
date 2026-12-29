"""
Quick Step-0 Verification, INT8 Parity, 1M KL Alignment Check & Generation Suite
for `Ergo-158B-SlimMoE-v4` (`256 x 512` OCP MXFP4 experts + on-the-fly INT8 skeleton).

Checks:
  1. Streams all 65 shards directly into VRAM via `load_ergo_v4_model(int8_skeleton=True)`
     and reports exact allocated / free VRAM (`GiB` binary and `GB` decimal).
  2. Held-out Step-0 CE Loss & Perplexity on the exact 8 EN + 8 ES sequences
     (`v3_prep/live_canary_tokens.pt`) comparing directly against `step0_ce_results_v4.json`
     (BF16 skeleton `4.3392`) to measure exact `Delta_INT8`, plus `Teacher 1.1T (2.1732)`
     and `v3 48B Step-0 (5.2839)`.
  3. CRITICAL pre-healing audit of `v4_prep/teacher_top64_logits_1M.safetensors`:
       - Verifies causal alignment (`top64[:, :-1]` predicts `tokens[:, 1:]` -> Teacher CE ~1.7509)
         vs non-shifted (`t -> t`, must be >> 5.0), proving zero off-by-one bug!
       - Verifies exact FP32 Top-64 + Clamped Tail KL loss on 2 sequences through the live v4 model
         (upcasting `top64_logits` fp16 -> fp32 before subtracting `logsumexp`, clamping
         `p_tail_T = clamp(1 - sum p_T, min=0)` and `p_tail_S = clamp(1 - sum p_S, min=1e-7)`).
  4. Token-1 `<ctrl100>` / `<ctrl3>` probabilities + Chat & Plain generations with live `tok/s`.
  5. Saves full report to `v4_prep/eval_v4_quick_results.txt`.
"""

import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V4_PREP_DIR)
V3_PREP_DIR = os.path.join(WORKSPACE_DIR, "v3_prep")
DEFAULT_MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-158b-slim-moe-v4")
LIVE_CANARY_PATH = os.path.join(V3_PREP_DIR, "live_canary_tokens.pt")
STEP0_BF16_JSON = os.path.join(V4_PREP_DIR, "step0_ce_results_v4.json")
KL_SAFETENSORS_PATH = os.path.join(V4_PREP_DIR, "teacher_top64_logits_1M.safetensors")
DEFAULT_OUT_TXT = os.path.join(V4_PREP_DIR, "eval_v4_quick_results.txt")

sys.path.insert(0, V4_PREP_DIR)
from ergo_v4_modules import load_ergo_v4_model, sdpa_causal_mask_override

CHAT_PROMPTS = [
    ("Spanish", "Explica brevemente por qué el cielo es azul y por qué al atardecer se vuelve rojizo."),
    ("English", "Explain the difference between a process and a thread in operating systems in 3 concise bullet points."),
    ("Python", "Write a clean Python function to find the longest palindromic substring in a string, with type hints."),
]

PLAIN_PROMPTS = [
    ("Plain English", "The difference between a process and a thread in operating systems is that"),
    ("Plain Spanish", "El cielo se ve azul durante el día debido a un fenómeno físico llamado"),
]


def trigram_diversity(token_ids: list[int]) -> float:
    if len(token_ids) < 6:
        return 0.0
    tris = [tuple(token_ids[i : i + 3]) for i in range(len(token_ids) - 2)]
    return len(set(tris)) / len(tris)


@torch.no_grad()
def eval_ce_on_tokens(model, tokens_2d: torch.Tensor, device: torch.device) -> tuple[float, float]:
    total_nll, total_tok = 0.0, 0
    sw = int(getattr(model.config, "sliding_window", 512))
    for i in range(tokens_2d.shape[0]):
        x = tokens_2d[i : i + 1].to(device)
        attn_ov = sdpa_causal_mask_override(x.shape[1], sw)
        out = model(input_ids=x, attention_mask=attn_ov, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        labels = x[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum").item()
        total_nll += nll
        total_tok += labels.numel()
        del x, out, logits, labels
    ce = total_nll / total_tok
    ppl = math.exp(ce) if ce < 80.0 else float("inf")
    return ce, ppl


@torch.no_grad()
def audit_kl_file_alignment_and_step0_kl(model, device: torch.device, log):
    """
    1. Assert causal shift `t -> t+1` on `teacher_top64_logits_1M.safetensors` (`CE ~ 1.75` vs `t -> t >> 5`).
    2. Compute exact FP32 Top-64 + Clamped Tail KL divergence of live `Ergo-158B-SlimMoE-v4` on 4 sequences.
    """
    log("\n--- 1M Teacher Top-64 Logits Causal Alignment & Exact FP32 Tail-KL Audit ---")
    assert os.path.exists(KL_SAFETENSORS_PATH), f"Missing {KL_SAFETENSORS_PATH}"
    n_probe = 32
    with safe_open(KL_SAFETENSORS_PATH, framework="pt", device="cpu") as f:
        toks = f.get_slice("tokens")[:n_probe].long()           # [32, 512]
        t_idx = f.get_slice("top64_idx")[:n_probe].long()       # [32, 512, 64]
        t_lg = f.get_slice("top64_logits")[:n_probe].float()    # [32, 512, 64] FP32!
        t_lse = f.get_slice("logsumexp")[:n_probe].float()      # [32, 512] FP32!

    # Check A: Causal shift `t -> t+1` (`top64[:, :-1]` predicts `toks[:, 1:]`)
    lbl_shift = toks[:, 1:].unsqueeze(-1)              # [32, 511, 1]
    hit_shift = (t_idx[:, :-1, :] == lbl_shift)        # [32, 511, 64]
    has_hit_shift = hit_shift.any(dim=-1)              # [32, 511]
    hit_rate_shift = float(has_hit_shift.float().mean().item())
    # Exact teacher NLL on hit positions (covers >96% of tokens)
    hit_pos_lg = (t_lg[:, :-1, :] * hit_shift.float()).sum(dim=-1)
    nll_shift_hits = (t_lse[:, :-1] - hit_pos_lg)[has_hit_shift]
    ce_shift_hits = float(nll_shift_hits.mean().item())

    # Check B: Wrong non-shifted `t -> t` (`top64[:, :]` predicting `toks[:, :]`)
    hit_noshift = (t_idx == toks.unsqueeze(-1)).any(dim=-1)
    hit_rate_noshift = float(hit_noshift.float().mean().item())

    # Check C: Wrong reverse shift `t+1 -> t` (`top64[:, 1:]` predicting `toks[:, :-1]`)
    hit_rev = (t_idx[:, 1:, :] == toks[:, :-1].unsqueeze(-1)).any(dim=-1)
    hit_rate_rev = float(hit_rev.float().mean().item())

    log(f"  Probed {n_probe} seqs ({n_probe*511:,} causal positions) from teacher_top64_logits_1M.safetensors:")
    log(f"    [Causal t -> t+1]   top64_hit_rate={100*hit_rate_shift:.2f}% | teacher_CE(hits)={ce_shift_hits:.4f} (expected ~1.4-1.8)")
    log(f"    [Non-shifted t->t]  top64_hit_rate={100*hit_rate_noshift:.2f}% (must be low!)")
    log(f"    [Reverse t+1 -> t]  top64_hit_rate={100*hit_rate_rev:.2f}% (must be low!)")
    assert hit_rate_shift > 0.90 and ce_shift_hits < 2.2, f"Causal alignment FAILED: hit={hit_rate_shift:.3f}, ce={ce_shift_hits:.3f}"
    assert hit_rate_noshift < 0.25 and hit_rate_rev < 0.25, f"Unexpected non-shifted match: noshift={hit_rate_noshift:.3f}"
    log("    [CAUSAL ALIGNMENT ASSERT PASS] Confirmed exact shift: top64[:, :-1] predicts tokens[:, 1:]!")

    # Live FP32 Top-64 + Clamped Tail KL verification on 4 sequences through loaded Ergo-158B-SlimMoE-v4
    sw = int(getattr(model.config, "sliding_window", 512))
    kl_sum, ce_sum, tail_t_sum, tail_s_sum, n_tok = 0.0, 0.0, 0.0, 0.0, 0
    for i in range(4):
        x = toks[i : i + 1].to(device)
        idx_i = t_idx[i : i + 1, :-1, :].to(device)       # [1, 511, 64]
        lg_t = t_lg[i : i + 1, :-1, :].to(device)         # [1, 511, 64] FP32
        lse_t = t_lse[i : i + 1, :-1].to(device)          # [1, 511] FP32

        attn_ov = sdpa_causal_mask_override(x.shape[1], sw)
        out = model(input_ids=x, attention_mask=attn_ov, use_cache=False)
        logits_s = out.logits[:, :-1, :].float()          # [1, 511, V] FP32
        lse_s = torch.logsumexp(logits_s, dim=-1)         # [1, 511] FP32
        lg_s_top = logits_s.gather(-1, idx_i)             # [1, 511, 64] FP32

        # Exact FP32 Top-64 log-probs & probabilities
        log_p_t = lg_t - lse_t.unsqueeze(-1)              # [1, 511, 64]
        p_t = torch.exp(log_p_t)
        log_p_s = lg_s_top - lse_s.unsqueeze(-1)          # [1, 511, 64]
        p_s = torch.exp(log_p_s)

        # Clamped exact residual tail mass: KL(P_T || P_S) = sum_64 p_T (log p_T - log p_S) + p_tail_T (log p_tail_T - log p_tail_S)
        p_tail_t = (1.0 - p_t.sum(dim=-1)).clamp(min=0.0)
        p_tail_s = (1.0 - p_s.sum(dim=-1)).clamp(min=1e-7)
        kl_top64 = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
        kl_tail = torch.where(
            p_tail_t > 1e-12,
            p_tail_t * (torch.log(p_tail_t.clamp(min=1e-12)) - torch.log(p_tail_s)),
            torch.zeros_like(p_tail_t),
        )
        kl_tok = kl_top64 + kl_tail
        assert torch.isfinite(kl_tok).all(), "Non-finite KL detected!"

        ce_tok = F.cross_entropy(logits_s.reshape(-1, logits_s.shape[-1]), x[:, 1:].reshape(-1), reduction="sum")
        kl_sum += float(kl_tok.sum().item())
        ce_sum += float(ce_tok.item())
        tail_t_sum += float(p_tail_t.sum().item())
        tail_s_sum += float(p_tail_s.sum().item())
        n_tok += x[:, 1:].numel()
        del x, idx_i, lg_t, lse_t, out, logits_s, lse_s, lg_s_top, log_p_t, p_t, log_p_s, p_s, p_tail_t, p_tail_s, kl_tok

    log(
        f"  [Live v4 Step-0 KL Check (4 KL-corpus seqs, FP32)] "
        f"KL(1.1T || v4)={kl_sum/n_tok:.4f} | CE_v4={ce_sum/n_tok:.4f} | "
        f"mean_tail_T={100*tail_t_sum/n_tok:.2f}% | mean_tail_S={100*tail_s_sum/n_tok:.2f}% | 0 NaN/Inf!"
    )


def main():
    parser = argparse.ArgumentParser(description="Quick Step-0 eval & generation suite for Ergo-158B-SlimMoE-v4.")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out-txt", type=str, default=DEFAULT_OUT_TXT)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--plain-max-new-tokens", type=int, default=100)
    args = parser.parse_args()

    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    props = torch.cuda.get_device_properties(0)
    device = torch.device("cuda:0")
    lines = []

    def log(msg: str = ""):
        print(msg, flush=True)
        lines.append(msg)

    log(f"=== Ergo-158B-SlimMoE-v4 Quick Eval | GPU: {props.name} ({props.total_memory/1e9:.2f} GB / {props.total_memory/1024**3:.2f} GiB) ===")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    if not getattr(tokenizer, "chat_template", None):
        jp = os.path.join(args.model_dir, "chat_template.jinja")
        if os.path.exists(jp):
            with open(jp, "r", encoding="utf-8") as f:
                tokenizer.chat_template = f.read()

    t_load = time.time()
    torch.cuda.reset_peak_memory_stats(0)
    model, cfg = load_ergo_v4_model(args.model_dir, device=device, int8_skeleton=True, verbose=True)
    model.eval()
    alloc_b = torch.cuda.memory_allocated(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    log(
        f"Loaded Ergo-158B-SlimMoE-v4 (INT8 skel + MXFP4 256x512) in {time.time()-t_load:.1f}s | "
        f"VRAM Allocated={alloc_b/1024**3:.2f} GiB ({alloc_b/1e9:.2f} GB) | "
        f"Free={free_b/1024**3:.2f} GiB ({free_b/1e9:.2f} GB) / {total_b/1024**3:.2f} GiB"
    )

    # 1. Held-out Step-0 CE Loss (8 EN + 8 ES) + Exact INT8 vs BF16 Skeleton Parity!
    d = torch.load(LIVE_CANARY_PATH, map_location="cpu", weights_only=True)
    all_toks = d["tokens"].long()
    n_en = int(d["n_en"])
    t_ce = time.time()
    en_ce, en_ppl = eval_ce_on_tokens(model, all_toks[:n_en], device)
    es_ce, es_ppl = eval_ce_on_tokens(model, all_toks[n_en:], device)
    comb_ce = 0.5 * (en_ce + es_ce)
    comb_ppl = math.exp(comb_ce)
    log(f"\n--- Held-Out Step-0 CE Loss (8 EN + 8 ES, seq_len=512, {time.time()-t_ce:.1f}s) ---")
    log(f"  v4 INT8+MXFP4 | EN={en_ce:.4f} (PPL {en_ppl:.2f}) | ES={es_ce:.4f} (PPL {es_ppl:.2f}) | Comb={comb_ce:.4f} (PPL {comb_ppl:.2f})")
    if os.path.exists(STEP0_BF16_JSON):
        with open(STEP0_BF16_JSON, "r", encoding="utf-8") as f:
            s0 = json.load(f)
        bf = s0["SlimMoE_v4_158B"]
        t1 = s0["Teacher_1.1T"]
        log(
            f"  v4 BF16+MXFP4 | EN={bf['en_ce']:.4f} (PPL {bf['en_ppl']:.2f}) | ES={bf['es_ce']:.4f} (PPL {bf['es_ppl']:.2f}) | Comb={bf['comb_ce']:.4f} (PPL {bf['comb_ppl']:.2f})"
        )
        log(
            f"  Delta INT8-BF16 | EN={en_ce - bf['en_ce']:+.4f} | ES={es_ce - bf['es_ce']:+.4f} | Comb={comb_ce - bf['comb_ce']:+.4f} nats"
        )
        log(
            f"  Teacher 1.1T    | EN={t1['en_ce']:.4f} | ES={t1['es_ce']:.4f} | Comb={t1['comb_ce']:.4f} (v4 Delta vs 1.1T = {comb_ce - t1['comb_ce']:+.4f})"
        )
    log("  References: v2.1 dense Step-0=5.84 | v3 48B Step-0=5.2839 | v3 48B Scout-30=4.3410 | v3 48B Healed-R2=3.8818")

    # 2. Audit 1M Teacher Top-64 Logits Causal Alignment & Live FP32 Tail-KL
    audit_kl_file_alignment_and_step0_kl(model, device, log)

    # 3. Chat Template Token-1 <ctrl100>/<ctrl3> Check + Step-0 Generations
    eos_id = tokenizer.eos_token_id
    ctrl3_id = tokenizer.convert_tokens_to_ids("<ctrl3>")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    log(f"\n--- Chat Template Generations (Step 0, max_new_tokens={args.max_new_tokens}, temp=0.2, eos={eos_id}, ctrl3={ctrl3_id}) ---")
    for label, prompt in CHAT_PROMPTS:
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inp = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            logits = model(input_ids=inp["input_ids"], use_cache=False).logits[0, -1].float()
            probs = torch.softmax(logits, dim=-1)
            p_eos = float(probs[eos_id].item()) if eos_id is not None else 0.0
            p_c3 = float(probs[ctrl3_id].item()) if (ctrl3_id is not None and ctrl3_id >= 0) else 0.0
            top3 = probs.topk(3)
            top3_str = ", ".join(f"{tokenizer.decode([int(i)])!r}:{float(p):.3f}" for p, i in zip(top3.values, top3.indices))

        t_g = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(
                **inp,
                max_new_tokens=args.max_new_tokens,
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
        text = tokenizer.decode(new_ids, skip_special_tokens=False).strip()
        log(
            f"\n[{label} | tok1_eos={p_eos:.3f} | tok1_ctrl3={p_c3:.3f} | top3=({top3_str}) | "
            f"{len(new_ids)} tok in {dt_g:.1f}s ({tps:.2f} tok/s) | trigram_div={div:.2f}]"
        )
        log(f"PROMPT: {prompt}")
        log(f"OUTPUT:\n{text}")
        del inp, logits, probs, gen

    # 4. Plain Completion Prompts
    log(f"\n--- Plain Prompt Completions (Step 0, max_new_tokens={args.plain_max_new_tokens}, temp=0.2) ---")
    for label, prompt in PLAIN_PROMPTS:
        inp = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
        t_g = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(
                **inp,
                max_new_tokens=args.plain_max_new_tokens,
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
        log(f"\n[{label} | {len(new_ids)} tok in {dt_g:.1f}s ({tps:.2f} tok/s) | trigram_div={div:.2f}]")
        log(f"PROMPT: {prompt}")
        log(f"OUTPUT:\n{text}")
        del inp, gen

    peak_b = torch.cuda.max_memory_allocated(0)
    log(f"\nPeak VRAM: {peak_b/1024**3:.2f} GiB ({peak_b/1e9:.2f} GB) | Total eval time: {time.time()-t0:.1f}s")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_txt)), exist_ok=True)
    with open(args.out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved report -> {args.out_txt}", flush=True)


if __name__ == "__main__":
    main()
