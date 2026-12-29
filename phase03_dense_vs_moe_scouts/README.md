# Phase 3 — Proving the Dense Ceiling & Discovering Weight Inheritance

## Goal & Approach

After `v2.1` stalled at `4.67`, scaling blindly to a larger dense model without evidence would have wasted days of compute. Instead, real `(X_ffn, Y_target)` activations were cached for **6 canary layers (`L02, L20, L32, L47, L53, L63`)** from the 1.1T teacher (`12 GiB` total on disk) to run a rapid series of controlled micro-experiments:

1. **Make the dense MLP wider (`48B → 64B → 96B → 125B`):** Check whether `24,576` hidden units was simply too narrow.
2. **Fix learning-rate scaling ($\mu$P on `96B`) and add Teacher-PCA Residual MSE (`48B`):** Check whether a fixed LR or dominant PCA modes caused rank collapse.
3. **Measure hidden-state drift across all 6 canary layers:** Locate where the dense student actually loses track of the teacher.
4. **Train a Mini-MoE from scratch (`E16-T2`, `E32-T4`, `E32-T8`, iso-param with 48B):** Test if conditional routing from random initialization fixes the rank collapse.
5. **Inherit real weights directly from the 1.1T teacher on `L32` (Strategies A, B, C):**
   - **A:** Merge 256 experts into 16 (`16 × 1536`) with Hungarian neuron alignment.
   - **B:** Keep **all 256 experts + frozen native Top-8 router** and prune each expert's width (`4096 → 96`, total `256 × 96 = 24,576`).
   - **C:** Hybrid shared trunk (`8,192`) + 256 slim experts (`256 × 64`).
6. **Pre-v3 flight check (`verify_slim_moe_pre_v3.py`):** Replace slow gradient fine-tuning (`454 s/layer`) with closed-form **Pre-RMSNorm Ridge regression (`96×96` per expert)** + per-expert output rescaling `c_e`, test robustness under `20%` input noise, validate extremes (`L02` and `L63`), and benchmark native `ErgoDecoderLayer` decode speed.

## What Actually Happened

Every single experiment gave a crystal-clear, unambiguous answer:

- **Scaling dense blocks from scratch is a dead end:**
  - Mean RelMSE actually got slightly *worse* with width (`48B: 0.214 → 64B: 0.216 → 96B: 0.225 → 125B: 0.227`), and Effective Rank (`EffRank`) collapsed to **`2.4–3.7`** (vs `49–80` for the teacher) at *every* width.
  - $\mu$P on `96B` improved *training* MSE (`0.259`) but overfit validation (`0.326`).
  - Teacher-PCA Residual MSE barely nudged `EffRank` (`2.9 → 4.1`) with orthogonal validation MSE stuck at `0.90–0.92`.
  - The drift curve showed `v2.1`'s hidden-state cosine similarity collapsing to **`0.222`** by `L32`.
- **Mini-MoE from scratch was also a dead end:** On `L32`, `EffRank` looked higher (`2.9 → 11.3`), but orthogonal validation MSE (`va_perp`) was **`1.017–1.061`** (> 1.0). That exposed the higher rank as pure overfitting noise: ~400M randomly initialized parameters trained on 57k tokens simply cannot relearn 256 expert specializations trained on trillions of tokens.
- **Weight Inheritance Strategy B (`Slim 256×96`) outperformed every alternative:**
  - **A (Merge `16×1536`)** failed badly (`va_MSE = 0.294`, `va_perp = 1.335`).
  - **C (Hybrid trunk + `256×64`)** trailed (`va_MSE = 0.185`, `va_perp = 0.930`, `EffRank = 12.1`).
  - **B (`Slim 256×96`, native frozen router)** crushed every baseline — even with **zero gradient steps** (`scale_only`, 13 s), it hit `va_MSE = 0.1721` and preserved **`EffRank = 105.8 / 136.7`**.
- **Closed-form Pre-RMSNorm Ridge (`lam_rel = 0.3`) + `c_e` beat gradient fine-tuning in `11×` less time:**
  - On `L32`, `NormAware_L2` neuron selection + Ridge `96×96` + per-expert `c_e ∈ [0.5, 1.2]` folded into `post_expert_norm.weight` achieved **`va_MSE = 0.1095`, `va_perp = 0.7379`, `CosSim = 0.9448`** in ~41 s/layer (beating 2 epochs of `light_ft` at `0.1285 / 0.8290` that took 454 s).
  - It stayed rock-solid under `20%` Gaussian noise (`va_MSE = 0.1176`), survived BF16 roundtrip with `6e-6` diff, and worked even better on the hardest extreme layers (`L02: 0.2215` vs dense `0.434`; `L63: 0.0704` vs dense `0.157`).
  - Bonus: native `ErgoDecoderLayer` loaded with `strict=True`, and batching the 8 active experts with `torch.bmm` sped up single-token decode **`22×`** inside the MoE block (`1.61 → 3.18 tok/s` projected).

## Files in This Folder

- `distill_scout.py` — Caches the 6 teacher canary layers (`L02, L20, L32, L47, L53, L63`) and trains `48B / 64B / 96B / 125B` dense candidates.
- `check_mup_96b.py` — Tests $\mu$P width-scaled learning rates on `96B` (`L20`, `L47`) to separate LR instability from overfitting.
- `check_subspace_mse_48b.py` — Tests Teacher-PCA orthogonal residual MSE (`k=8`) on `48B` (`L32`, `L47`).
- `measure_drift_curve.py` — Runs the assembled `v2.1` dense model against the cached teacher activations to chart layer-by-layer cosine drift (`X_cos`).
- `check_mini_moe_48b.py` — Benchmarks iso-parameter Mini-MoE blocks trained from scratch (`E16-T2`, `E32-T4`, `E32-T8`).
- `benchmark_l32_inheritance.py` — Downloads and caches the real `L32` teacher shard, verifies teacher forward parity (`< 1e-3`), and compares inheritance Strategies A, B, and C.
- `verify_slim_moe_pre_v3.py` — Full pre-flight verification for `SlimMoE`: selection criteria, Ridge `lam_rel` sweep, per-expert `c_e`, data convergence curve, noise stress test, `L02`/`L63` extremes, and native `ErgoDecoderLayer` + `torch.bmm` decode benchmark.

## Command Walkthrough

### 1. Cache the 6 teacher canary layers and test dense width scaling
```bash
python -u distill_scout.py --cache-teacher --train-candidates --candidates 48B,64B,96B,125B
```
Streams the 1.1T shards to save `(X_ffn, Y_target)` for `L02, L20, L32, L47, L53, L63` into `teacher_cache/` (`12 GiB`), then trains the four dense widths on all 6 canaries to expose the flat RelMSE / collapsed `EffRank` wall.

### 2. Run the three fast local diagnostics against the dense ceiling (0 downloads)
```bash
python -u check_mup_96b.py --layers 20 47 --mup-mode param --epochs 4
python -u check_subspace_mse_48b.py --layers 32 47 --pca-k 8 --aux-lambda 0.5 --epochs 4
python -u measure_drift_curve.py
```
Each takes 2–5 minutes locally: the first proves `96B` with $\mu$P overfits validation, the second proves PCA-loss cannot fix dense rank collapse, and the third maps `v2.1`'s drift trough (`X_cos = 0.22` at `L32`).

### 3. Test Mini-MoE from scratch (0 downloads, ~6 min)
```bash
python -u check_mini_moe_48b.py --layers 20 32 47
```
Trains `E16-T2`, `E32-T4`, and `E32-T8` from random initialization and prints `va_perp_RelMSE` (`1.02–1.06` on `L32`), closing the door on from-scratch distillation.

### 4. Run the A / B / C weight-inheritance showdown on real `L32` (~16 min)
```bash
python -u benchmark_l32_inheritance.py
```
Downloads and persistently caches the real `L32` shard (`~9 GB`), checks exact teacher parity (`RelMSE = 2.69e-6`), and compares Expert Merging (A), `256×96` Slimming (B), and Hybrid Trunk+MoE (C) in both `scale_only` and `light_ft` modes.

### 5. Run the complete Pre-v3 Ridge & extreme-layer flight check (~24 min)
```bash
python -u verify_slim_moe_pre_v3.py
```
Runs Phase A on cached `L32` (sweeping selection metrics, Ridge $\lambda \in [10^{-4}, 1.0]$, `c_e`, `20%` noise stress, BF16 roundtrip) and, if clean, proceeds to Phase B: caches `L02` and `L63`, verifies both extremes, checks `ErgoDecoderLayer(96)` `strict=True` loading, and benchmarks `torch.bmm` decode speedup.
