# Phase 5 — The 4-Bit Pareto Leap: `Ergo-158B-SlimMoE-v4` (`256×512` Native MXFP4)

## Goal & Approach

Phase 4 proved two things at once: keeping all 256 experts with the native router worked, *and* staying in BF16 forced pruning `97.7%` of each expert (`4096 → 96`), starving the model of factual and math knowledge.

That led directly to a key insight: **the 1.1T teacher's experts are already stored in 4-bit OCP MXFP4 (block-32 E2M1 + E8M0), so upcasting them to 16-bit BF16 wastes `4×` the VRAM for nothing.**

Staying in native 4-bit MXFP4 fits **`5.3×` wider experts (`256 × 512` instead of `256 × 96` — a `158.5B` parameter model)** into the exact same `~90 GiB` VRAM footprint, with **zero re-quantization loss on `up_proj`** (the builder literally slices the teacher's exact packed bytes).

Before committing 5 hours to a full 64-layer build, Phase 5 follows a four-step plan:
1. **4-bit Pareto Scout (`scout_4bit_pareto_l02_l32_l63.py`):** Compare 15 configs on cached `L02/L32/L63` pitting pure width-slimming (`E=256`) against expert-pruning (REAP `24×4096`, `64×4096`) and 2D hybrids (`128×768`) under exact OCP MXFP4 quantization.
2. **5-Gate Runtime Smoke Test (`smoke_test_v4_158b_l02.py`):** Build pure-PyTorch ROCm modules (`ergo_v4_modules.py`: `ErgoMxfp4Experts` + `Int8Linear` for the dense skeleton, zero Triton) and verify bit-exact dequant parity, `Int8Linear` accuracy, exact 64-layer VRAM (`93.32 GiB` inside `99.74 GiB` VGM), decode speed, and gradient-checkpointed backward.
3. **Piggyback 1M-Token Teacher Logits Capture (`build_kl_corpus_1M.py` + `build_ergo_slim_moe_v4.py`):** While streaming the 63 raw 1.1T shards to build `Ergo-158B-SlimMoE-v4`, propagate a fresh 1,048,576-token (`2048 × 512`) 6-domain corpus through the *intact* 1.1T layers in the exact same pass, saving the teacher's **exact Top-64 logits + FP32 `logsumexp`** (`411 MB`) for zero extra downloads.
4. **Sub-4-Bit Pareto Sanity Check (`scout_sub4bit_pareto.py`):** Test whether going even wider (`256×768` or `256×1024`) at `IQ2` / `IQ3` sub-4-bit precision could beat `256×512 @ MXFP4`.

## What Actually Happened

- **4-Bit Pareto Scout was a landslide (`18m`, 0 downloads):**
  - Pure width-slimming (`E=256`, router untouched) beat REAP and every 2D hybrid at every memory budget. Because Ergo uses DeepSeek-style load balancing, the top 32 experts only cover `34–46%` of token traffic — dropping whole experts destroys routing.
  - **`Slim 256×512` (`158.5B`, `89.9 GiB` in Q8+MXFP4 GGUF)** hit **`Q4_MSE = 0.0663`** (`L02: 0.224 → 0.092`, **`2.44×` better than `v3`**; `CosSim = 0.9876`; `EffRank = 93.0`), beating even a `293.8B` `REAP 64×4096` model (`0.1279`) by almost `2×`.
  - Re-quantizing the Ridge-compensated `down_proj` back to MXFP4 cost only **`+0.0023` MSE** — `30×` smaller than the gain from widening `96 → 512`.
- **5-Gate `L02` Smoke Test passed `5/5` (`45.7 s`):**
  - Bit-exact MXFP4 byte-LUT dequant (`0.00e+00` diff vs `ldexp`), `Int8Linear` relative error `2.3e-5` to `1.3e-4`, full 64-layer VRAM = **`93.32 GiB`** (`+6.42 GiB` headroom), and clean GC backward (`+1.20 GB` transient).
- **Full 64-Layer Build + 1M Logits Capture (`4h 48m`, `0 NaN/Inf`):**
  - Wrote 65 standard HF shards (`110.68 GiB` on disk: pristine BF16 skeleton + OCP MXFP4 `256×512` experts, `1,275/1,275` keys).
  - **Step-0 Held-Out CE (`8 EN + 8 ES`, zero gradient steps):** **`4.3392` (`EN 4.3166 / ES 4.3618`, `PPL = 76.7`)** — **`-0.9447 nats` better than `v3` Step-0** (`5.2839`), matching 30 steps of healed `v3` right out of the box.
  - **Permanent 1M-token KL dataset (`teacher_top64_logits_1M.safetensors`, `411.0 MB`):** `1,048,576` tokens, exact `1.1T` CE = `1.7509` (`PPL = 5.76`), **Top-64 probability mass coverage = `96.29%`**, causal `t → t+1` hit rate = **`94.95%`**.
  - On-the-fly `Int8Linear` skeleton loading (`eval_v4_quick.py`) added only **`+0.0248 nats`** (`4.3392 → 4.3640`) while fitting the entire 158.5B model in `93.32 GiB` (peak `94.39 GiB`).
- **Sub-4-Bit Pareto (`scout_sub4bit_pareto.py`, 32 configs) confirmed `256×512 @ MXFP4` is the global optimum:**
  - `256×768 @ IQ3_XXS` (`0.0974`), `256×768 @ IQ2_M` (`0.1108`), and `256×1024 @ IQ2_XS` (`0.2198`, **`3.3×` worse**) all lost decisively to `256×512 @ MXFP4` (`0.0663`). In deep layers like `L63`, `relu²` squares and amplifies sub-4-bit re-quantization noise `5–20×`, whereas `up_proj` in MXFP4 has **zero** re-quantization error.

## Files in This Folder

- `scout_4bit_pareto_l02_l32_l63.py` — Benchmarks 15 Slim / REAP / 2D-Hybrid 4-bit configs on cached `L02/L32/L63`.
- `ergo_v4_modules.py` — Core pure-PyTorch (and later HIP-accelerated) runtime modules: `pack_mxfp4`, `dequant_mxfp4_bf16`, `ErgoMxfp4Experts`, `Int8Linear`, `CpuEmbedding`, `load_ergo_v4_model()`.
- `smoke_test_v4_158b_l02.py` — 5-gate verification of `256×512` MXFP4 + INT8 skeleton on cached `L02`.
- `build_kl_corpus_1M.py` — Streams 6 fresh public domains (`FineWeb-Edu`, `FineWeb-2 ES`, `CodeParrot`, `OpenMath/GSM8K-train`, `UltraChat`, `Cosmopedia`) into `kl_corpus_tokens_1M.pt` (`2048 × 512`).
- `build_ergo_slim_moe_v4.py` — Streaming 64-layer builder for `Ergo-158B-SlimMoE-v4` with simultaneous 1M Top-64 teacher logits capture and crash-proof transactional resume.
- `eval_v4_quick.py` — Verifies full 65-shard `INT8 + MXFP4` load, BF16 vs INT8 Step-0 parity, causal `t → t+1` alignment of the KL file, and FP32 Exact-Tail KL sanity.
- `scout_sub4bit_pareto.py` — 32-config sweep comparing `MXFP4` against `IQ3`/`IQ2` sub-4-bit quantization on `L02/L32/L63`.

## Command Walkthrough

### 1. Run the 4-bit Pareto scout and 5-gate runtime smoke test (0 downloads)
```bash
python -u scout_4bit_pareto_l02_l32_l63.py
python -u smoke_test_v4_158b_l02.py
```
Uses the cached `L02/L32/L63` shards from Phase 3 (~19 min total) to prove `Slim 256×512` beats REAP/hybrids and passes all 5 memory/parity/backward gates.

### 2. Build the 1M-token 6-domain corpus for simultaneous teacher logits capture
```bash
python -u build_kl_corpus_1M.py
```
Generates `kl_corpus_tokens_1M.pt` (`2048 × 512`, `4 MB`, zero overlap with held-out canaries).

### 3. Smoke-test the v4 builder (`L00 + L02`), then run the full 64-layer build + 1M logits capture
```bash
python -u build_ergo_slim_moe_v4.py --smoke-test
python -u build_ergo_slim_moe_v4.py --d-keep 512 --lam-rel 0.3 --out-dir ergo-158b-slim-moe-v4
```
Runs the full `meta` skeleton check (`1,275` tensors) and `L00+L02` test first, then streams all 63 MoE layers (`~4h 48m`) to emit `ergo-158b-slim-moe-v4/` (`110.7 GiB`) AND `teacher_top64_logits_1M.safetensors` (`411 MB`), automatically deleting the temporary `16 GiB` `kl_state/` folder once verified.

### 4. Verify the assembled 158.5B model and KL dataset in VRAM (~20 min)
```bash
python -u eval_v4_quick.py --model-dir ergo-158b-slim-moe-v4
```
Confirms `93.32 GiB` VRAM load, `+0.025` INT8 parity, `94.95%` causal `t → t+1` alignment in `teacher_top64_logits_1M.safetensors`, and zero NaN/Inf in FP32 Tail-KL.

### 5. Optional: verify sub-4-bit Pareto (0 downloads, ~15 min)
```bash
python -u scout_sub4bit_pareto.py
```
Confirms why `256×512 @ MXFP4` should not be replaced by wider `IQ2`/`IQ3` models.
