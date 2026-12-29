# Phase 6 — Top-64 Exact-Tail KL Healing (`4.35 → 3.175`) & Benchmarks

## Goal & Approach

In `v3`, pure cross-entropy healing only gave the student a single hard one-hot token label per position. With Phase 5's exact **Top-64 logits + FP32 `logsumexp`** from the 1.1T teacher (covering `96.29%` of total probability mass across 1M tokens), `Ergo-158B-SlimMoE-v4` can be healed directly with **Exact-Tail Forward-KL** (`0.85 · FwdKL + 0.15 · CE` in FP32, explicitly modeling the remaining `3.7%` probability tail so the KL divergence stays bounded and mathematically exact).

Before training, `CpuEmbedding` (`cpu_embed=True`) was added to `ergo_v4_modules.py` to move the `262,144 × 8,192` embedding table off the GPU, freeing **`4.00 GiB` of VRAM (`93.32 → 89.32 GiB`)** at practically zero speed cost.

Phase 6 is organized into three steps:
1. **30-Step KL Scout (`heal_v4_kl.py --mode scout`):** Spend `~50 min` (`15,360` tokens) checking gradient balance, VRAM headroom, and whether KL actually outperforms pure CE.
2. **120-Step Full KL Healing (`run_overnight_v4.py` / `heal_v4_kl.py --mode full`):** Train `LoRA r=16, alpha=32` on attention + `shared_experts.down_proj`, plus FP32 `post_expert_norm.weight` and `router` (with **separate gradient clipping** for the router so router spikes never choke LoRA), for `120` steps (`245,760` tokens), then immediately run `ARC-Challenge (100)`, `HellaSwag (100)`, and `GSM8K (50)`.
3. **Round-2 Expert-LoRA Scout (`scout_v4_r2_experts.py`):** Once `ckpt_120` begins flattening, test whether unlocking shared-basis per-expert `down_proj` LoRA (`B_shared @ diag(s_e) @ A_shared`, `r=32`) + `lm_head` LoRA (`r=16`) can push CE below `3.0` — and measure how much of the gain survives re-packing back into 4-bit MXFP4.

## What Actually Happened

- **The 30-step KL Scout delivered an immediate breakthrough (`49m 32s`, `15,360` tokens):**
  - Peak training VRAM stayed at **`91.70 GiB` / `99.74 GiB` VGM (`+8.04 GiB` free)**.
  - Held-out CE (`8 EN + 8 ES`) plunged from **`4.3514 → 3.4660` (`Δ = -0.8854`, `PPL = 32.0`)** — beating 9 hours (`1.23M` tokens) of `v3 48B` CE healing (`3.8818`) by **`-0.416 nats`** using **`80×` fewer tokens**.
- **Full 120-Step KL Healing (`9h 16m`, `245,760` tokens, `0 NaN/Inf`) produced a major capability jump:**
  - Peak VRAM held rock-steady at **`92.89 GiB`**, `gnorm_med = 0.734`, KL dropped `1.672 → 0.799`.
  - Held-out CE curve: `4.3514 (0) → 3.3178 (25) → 3.2328 (50) → 3.1943 (75) → 3.1771 (100) →` **`3.1752 (step 120, PPL = 23.93)`** (`EN 3.1687 / ES 3.1817`, bilingual gap just **`+0.0130`**).
  - Spurious control tokens vanished (`<ctrl100> = 0.0001`, `<ctrl3> = 0.0005`), chat diversity hit `0.953`.
  - **Benchmarks (`eval_v4_bench.py`, `4h 03m` at `0.68 tok/s`):**
    - **`ARC-Challenge (100)`: `42.0%`** (`+11.0 pp` over `v3`'s `31%`)
    - **`HellaSwag (100)`: `55.0%`** (`+12.0 pp` over `v3`'s `43%`)
    - **`GSM8K (50)`: `26.0%` (`13/50`)** (**`+24.0 pp` / `13×` over `v3`'s `2%`**)
- **Round-2 Expert-LoRA Scout (`54m 39s`) avoided 15 hours of wasted GPU time:**
  - Unlocking shared-basis `experts.down_proj` LoRA (`r=32`) + `lm_head` LoRA (`r=16`) ran cleanly (`peak = 91.64 GiB`, `0 NaN`), and folding deltas back into 4-bit MXFP4 preserved **`61.0%`** of the gain.
  - *However*, the absolute improvement over 30 steps was tiny: `3.1752 → 3.1723` (`-0.0030` live FP32) and **`3.1734` (`-0.0018` after MXFP4 repack)**, with `lm_head` contributing `0.0000`.
  - **Verdict: NO-GO** on a 15-hour Round-2 expert-LoRA run. On `512`-token sequences, `ckpt_120` had already squeezed out almost everything reachable with `256×512` capacity.

## Files in This Folder

- `ergo_v4_modules.py` — Runtime modules including `CpuEmbedding`, `ErgoMxfp4Experts` (with optional `enable_shared_down_lora` and `fold_shared_down_lora_to_mxfp4`), `Int8Linear`, and `LmHeadLoRAWrapper`.
- `heal_v4_kl.py` — Main Top-64 Exact-Tail Forward-KL healing script (`--mode scout` and `--mode full`) with separate router clipping and periodic held-out evaluation.
- `run_overnight_v4.py` — Wrapper that chains 120-step full KL healing directly into qualitative samples and `eval_v4_bench.py`.
- `eval_v4_bench.py` — Runs qualitative generations + `lm-evaluation-harness` (`ARC-Challenge`, `HellaSwag`, `GSM8K`) on any `v4` checkpoint.
- `scout_v4_r2_experts.py` — 30-step ablation testing shared-basis per-expert `down_proj` LoRA + `lm_head` LoRA with explicit live-FP32 vs repacked-MXFP4 survival measurement.

## Command Walkthrough

### 1. Run the 50-minute 30-step KL Scout (mandatory Go/No-Go check)
```bash
python -u heal_v4_kl.py --mode scout --model-dir ergo-158b-slim-moe-v4 --kl-path teacher_top64_logits_1M.safetensors
```
Verifies Gate 1 (per-group gradients, zero frozen-norm leakage), VRAM (`~91.7 GiB`), and the big initial CE drop (`4.35 → 3.47`).

### 2. Run the 120-step Full KL Healing (245.8k tokens)
```bash
python -u heal_v4_kl.py --mode full --model-dir ergo-158b-slim-moe-v4 --kl-path teacher_top64_logits_1M.safetensors --max-steps 120 --warmup-steps 8 --grad-accum 4 --eval-every 25 --save-every 40
```
Trains `LoRA r=16/alpha=32` + `post_expert_norm` + `router` (with separate router grad clip), saves `heal_v4_full_ckpt_{40,80,120}`, and reaches held-out CE `3.1752`. *(Note: `run_overnight_v4.py` runs this step followed automatically by Step 3.)*

### 3. Benchmark `ckpt_120` on `ARC-Challenge`, `HellaSwag`, and `GSM8K`
```bash
python -u eval_v4_bench.py --model-dir ergo-158b-slim-moe-v4 --ckpt-dir heal_v4_full_ckpt_120 --mc-limit 100 --gsm8k-limit 50 --gsm8k-max-gen-toks 256
```
Produces qualitative chat/plain samples (`morning_samples_v4.md`) and measures `ARC-C 42%`, `HellaSwag 55%`, and `GSM8K 26%`.

### 4. Optional: reproduce the Round-2 expert-LoRA & MXFP4 survival ablation (~55 min)
```bash
python -u scout_v4_r2_experts.py --model-dir ergo-158b-slim-moe-v4 --base-ckpt heal_v4_full_ckpt_120 --kl-path teacher_top64_logits_1M.safetensors --seq-offset 480 --max-steps 30
```
Demonstrates the 4-cut comparison (`base`, `lm_head-only`, `live FP32`, `repacked MXFP4`), showing `61%` MXFP4 survival but only `-0.0018` net CE gain — explaining why Round 2 was stopped there.
