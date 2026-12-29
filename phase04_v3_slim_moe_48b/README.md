# Phase 4 — `Ergo-48B-SlimMoE-v3` (`256×96` BF16) + CE Healing

## Goal & Approach

Following the Phase 3 breakthrough, Phase 4 builds the first full 64-layer native `ErgoForCausalLM` **SlimMoE** model (`Ergo-48B-SlimMoE-v3`) in BF16:

- **Architecture:** Keep Layer 0 intact dense, keep all `shared_experts`, attention, norms, embeddings, `lm_head`, and all 63 native Top-8 routers 100% untouched from the `1.1T` teacher, and slim every one of the 256 routed experts from `4,096` down to **`96` neurons** (`48.59B` total params, `90.50 GiB` in BF16 — fitting inside `99.74 GiB` VGM with `+9.24 GiB` to spare).
- **Per-layer closed-form compression (zero backprop):** Select top-96 neurons with `NormAware_L2`, compensate the pruned 4,000 neurons with Pre-RMSNorm Ridge (`lam_rel = 0.3`, with cold-expert safeguards), fold per-expert `c_e ∈ [0.5, 1.2]` into `post_expert_norm.weight`, and propagate the student's actual hidden states on-policy (`196,608` tokens) layer by layer.
- **Quick side-check:** A small ablation (`test_shared_residual_absorption.py`) also checked whether `shared_experts` could absorb the leftover routed error via Ridge.
- **Surgical CE healing:** Heal the assembled model with pure cross-entropy (`LoRA r=16` on attention + `shared_experts.down_proj`, plus trainable FP32 `post_expert_norm.weight` and `router`, while keeping all `ErgoRMSNorm` weights strictly frozen), starting with a 30-step scout and scaling to 2 full rounds (`300` steps = `1.23M` tokens), then run real downstream benchmarks (`ARC-Challenge`, `HellaSwag`, `GSM8K`).

## What Actually Happened

- **Assembly was fast, clean, and beat `v2.1` dense before a single gradient step:**
  - All 64 layers assembled directly into 65 final HuggingFace shards (`90.50 GiB`, `1,149/1,149` keys, peak VRAM only `2.42 GB`, `0 NaN/Inf`) in **`2h 25m`** (download-limited, `4×` faster than `v2.1` dense).
  - **Step-0 held-out CE (`8 EN + 8 ES`, zero training):** **`5.2839` (`EN 5.13 / ES 5.43`, `PPL = 197.1`)** vs `v2.1` dense Step-0 (`5.8412`) — **`-0.55 nats` (`-42%` PPL) for free**, while preserving `10×` higher `EffRank` (`40.1` vs `3–4`).
  - With `patch_bmm_decode.py`, native BF16 decode hit **`3.26 tok/s`** (`~2×` faster than `48B` dense because only `8 × 96 = 768` FFN neurons fire per token).
- **Shared-expert residual absorption was a No-Go:** Because `shared_experts` passes through a nonlinear `RMSNorm`, Ridge absorption hurt `L02` (`0.0424 → 0.0493–0.1655`). Lesson: leave `shared_experts` completely untouched during building.
- **Surgical CE healing shattered the dense ceiling immediately:**
  - **30-step Scout (`15,360` tokens, `24m 50s`):** Dropped held-out CE from **`5.2839 → 4.3410`** (`-0.94 nats`, `-61%` PPL), blowing past 130 steps (`410k` tokens) of `v2.1` dense (`4.674`) with `27×` less data. Spurious `<ctrl100>` and `<ctrl3>` tokens dropped from `43–55%` down to `1–2%`.
  - **Round 1 (`150` steps, `614k` tokens, `4h 19m`):** Dropped CE from **`5.2839 → 3.9564`** (`PPL = 52.3`, peak VRAM `105.8 GB` after moving `lm_head` matmul to BF16 + FP32 CE).
  - **Round 2 (`+150` steps, `1.23M` tokens total, `4h 37m`):** Dropped CE further to **`3.8818` (`EN 3.70 / ES 4.06`, `PPL = 48.5`)**, producing fluent English, Spanish, and Python with clean `<ctrl100>` stops.
- **Real benchmarks revealed the BF16 width wall:**
  - **`ARC-Challenge (100)`: `31.0%`**
  - **`HellaSwag (100)`: `43.0%`**
  - **`GSM8K (50)`: `2.0%` (`1/50`)**
  - Round 2 only squeezed out `-0.074 nats` across `614k` more tokens. The model sounded fluent and followed chat formatting, but pruning **`97.66%`** of expert neurons (`4096 → 96`) to squeeze into BF16 had erased too much factual and mathematical knowledge.

## Files in This Folder

- `build_ergo_slim_moe_v3.py` — Streaming 64-layer builder (`NormAware_L2` + Pre-RMSNorm Ridge `96×96` + `c_e`) writing final HF shards directly with atomic crash-proof resume.
- `patch_bmm_decode.py` — Lightweight runtime patch replacing the sequential 256-expert decode loop with a single batched 8-expert `torch.bmm` (`2×` faster generation).
- `test_shared_residual_absorption.py` — Quick local test on `L02/L32/L63` proving that Ridge absorption into `shared_experts` hurts rather than helps.
- `eval_v3_quick.py` — Step-0 verification (strict `from_pretrained` load, held-out EN/ES CE, token-1 control probabilities, and sample generations).
- `heal_slim_moe_v3.py` — Surgical CE healing engine (`--mode scout` and `--mode full`) with 3 Go/No-Go gates, frozen `ErgoRMSNorm` assertions, and periodic held-out validation.
- `eval_healed_v3_bench.py` — Loads a healed checkpoint, generates qualitative samples (`morning_samples.md`), and runs `lm-evaluation-harness` (`ARC-Challenge`, `HellaSwag`, `GSM8K`).

## Command Walkthrough

### 1. Run the 0-download smoke test (`L00 + L02`), then build all 64 layers
```bash
python -u build_ergo_slim_moe_v3.py --smoke-test
python -u build_ergo_slim_moe_v3.py --d-keep 96 --lam-rel 0.3 --out-dir ergo-48b-slim-moe-v3
```
The smoke test validates the full `ErgoForCausalLM` skeleton on `meta` device (0 RAM) and runs `L00 + L02` using cached shards with `strict=True` reload. The full build streams all 63 MoE shards (`~2h 25m`), logs live drift (`X_cos`, `EffRank`, `local_va_mse`), and outputs a `from_pretrained`-ready BF16 model plus Step-0 CE vs the 1.1T teacher.

### 2. Optional: check shared-expert residual absorption (0 downloads)
```bash
python -u test_shared_residual_absorption.py --layers 2 32 63
```
Confirms on cached `L02/L32/L63` that leaving `shared_experts` untouched is strictly safer.

### 3. Verify Step-0 model loading, decode speed, and baseline CE
```bash
python -u eval_v3_quick.py --model-dir ergo-48b-slim-moe-v3
```
Loads all 65 shards with `patch_bmm_decode`, confirms `3.26 tok/s` decode and `5.2839` held-out CE (~5 min).

### 4. Run the 25-minute Scout heal, then Round 1 & Round 2 Full CE healing
```bash
python -u heal_slim_moe_v3.py --mode scout --model-dir ergo-48b-slim-moe-v3
python -u heal_slim_moe_v3.py --mode full --model-dir ergo-48b-slim-moe-v3 --max-steps 150
python -u heal_slim_moe_v3.py --mode full --model-dir ergo-48b-slim-moe-v3 --resume-ckpt heal_full_ckpt_150 --out-prefix round2/heal_r2 --max-steps 150 --warmup-steps 10 --lr-lora 7.5e-5 --lr-expert-norm 1.5e-4 --lr-router 2.5e-5 --skip-web-docs 7000 --skip-chat-docs 3000
```
Each stage enforces Gate 1 (Step-1 pre-clip gradient check) and logs held-out EN/ES CE every 25–50 steps, bringing CE down from `5.2839 → 4.3410 → 3.9564 → 3.8818`.

### 5. Run qualitative checks and formal `lm-eval` benchmarks (~45 min)
```bash
python -u eval_healed_v3_bench.py --model-dir ergo-48b-slim-moe-v3 --ckpt-dir round2/heal_r2_ckpt_150 --mc-limit 100 --gsm8k-limit 50 --gsm8k-max-gen-toks 256
```
Produces qualitative chat/plain outputs and measures `ARC-Challenge` (`31%`), `HellaSwag` (`43%`), and `GSM8K` (`2%`).
