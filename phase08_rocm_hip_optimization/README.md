# Phase 8 — PyTorch Profiling & Native RDNA 3.5 (`gfx1151`) HIP Kernels (`12×` Speedup)

## Goal & Approach

By the end of Phase 7, model quality was strong, but training throughput on Windows ROCm (`gfx1151`) was still slow: a single 4-microbatch `512`-token step took **`~200 seconds`** (`10.2 tok/s`), meaning 120 steps took `9h 16m`, and scaling healing up to `seq_len=2048` looked impractical.

Rather than guessing where time went, Phase 8 profiles a real 64-layer gradient-checkpointed step (`profile_v4_step_gfx1151.py`) and audits every operator from top to bottom. The findings drove a two-stage optimization effort:

1. **Pure-PyTorch Fixes (`3.1×–3.7×` speedup, zero C++/HIP yet):**
   - **Fix the `O(E × N × H)` autograd blowup in `ErgoMxfp4Experts`:** Profiling showed that pure `dequant_mxfp4_bf16` was not the main bottleneck — the real killer (`81.2%` of step time) was `96,768` redundant dequants, `504` `.cpu().tolist()` syncs/step, and a 256-iteration Python loop creating `256× IndexPutBackward` + `256× atomicAdd` BF16 contention during backward. Rewriting the block with three custom autograd functions (`_ZeroAtomicTokenPermuteFn`, `_AllExpertsMxfp4Fn`, `_PostExpertNormCombineFn`) and batching KL micro-batches (`4 × B1` → `B3/B4`) eliminated the overhead.
   - **Fix the hidden SDPA off-by-one bug + enable AOTriton FlashAttention:** Without `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` set *before* `import torch`, PyTorch ROCm 7.14 silently fell back to `[MATH]` SDPA on all 64 layers. Worse, `transformers/masking_utils.py:286` used `kv_length >= local_attention_size`, which materialized a 4D boolean mask at `T=512` (blocking FlashAttention and triggering `8×` `repeat_kv` across all 48 local layers). Bypassing the mask for `T <= 512` gave `3.3×–3.8×` faster attention immediately.
   - **Flatten `lm_head` to single-LSE `ce_chunk=128`:** On `gfx1151`, `c=128` flattened ran `2×` faster than `c=256` at half the VRAM (`128 MiB`).
2. **Native RDNA 3.5 (`gfx1151`) HIP Extension (`11.8×–12.3×` total speedup):**
   - A standalone C-API HIP extension (`hip_ext/ergo_mxfp4_kernels.hip` + `ergo_mxfp4_bind.cpp`, zero PyTorch C++ ABI dependencies — compiles in 3 seconds on Windows via `build_ergo_hip.bat`) implements:
     - `moe_csr_dispatch`: 1-block GPU histogram + CSR + tile descriptors (`0` CPU syncs).
     - `mxfp4_grouped_fwd` & `mxfp4_grouped_bwd`: 1-launch 256-expert grouped GEMM using RDNA 3.5 wave32 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`), in-register MXFP4 decoding, coalesced `BK=128` for wide `K=8192`, fused `relu²` / `2·relu`, and bank-conflict-free LDS transpose for `dX` on the exact same packed 4-bit buffer (`0` extra VRAM).
     - `post_expert_norm_combine_fwd/bwd` + `moe_unpermute_sum_bf16`: fused FP32 RMSNorm + Top-8 combine + **zero-atomic** deterministic `grad_weight` reduction (`12.0 s → 0.69 s` at `B4×512`, `17.4×` faster).
3. **Mandatory Gate 1 Backward Parity Verification (`verify_hip_bwd_parity.py`):** Before trusting the new HIP kernels for multi-hour training, HIP is compared against pure PyTorch (`ERGO_DISABLE_HIP_MXFP4=1`) on real `L02 (SWA)` and `L03 (Global NoPE)` weights at both `T=512` and `T=2048` in `float64`.

## What Actually Happened

- **Training a 158.5B MoE crossed `120 tok/s` on a single APU:**
  - **63-layer MXFP4 experts (GC):** `B4×512` plunged from **`163.1 s → 5.77 s` (`28.3×` faster)**. The 256 MoE experts now cost *less* than the dense `Int8Linear` trunk (`5.77 s` vs `9.87 s`).
  - **Full `B4×512` KL step (`heal_v4_kl`):** **`200.88 s → 16.3–17.3 s` (`11.6×–12.3×` speedup, `119–126 tok/s`)** — cutting a 9h 16m training run down to **`~35–40 minutes`**.
  - **Full `B3×512` KL block (`heal_v4_thinking`):** **`150.66 s → 12.71 s` (`11.85×`, `120.9 tok/s`)** — cutting a 4h 35m run down to **`~20 minutes`**.
  - **Long `B1×1024` SFT step:** **`75.90 s → 9.90 s` (`7.67×`, `103.4 tok/s`)**, and activation VRAM dropped `3.2×` (`1,735 → 538 MiB/layer`).
- **Empirical note on `Int8Linear` W8A16:** Custom `int8_w8a16_fwd/bwd` HIP kernels were also implemented and benchmarked, but at `N >= 512`, `rocBLAS` BF16 GEMM with post-matmul scaling hits `23–42 TFLOP/s` and beats the custom W8A16 kernel (`12.0 ms` vs `33.8 ms`). `Int8Linear` therefore stays on `rocBLAS`.
- **Gate 1 Backward Parity PASSED 100% (`float64`):**
  - Isolated `L02 (SWA)` & `L03 (Global NoPE)` at both `T=512` and `T=2048` (`0` router flips):
    - Forward `H`: **`cos64 = 1.0000000`**, `rel_l2 = 6.9e-5 – 8.4e-5`
    - Backward `dX`: **`cos64 = 0.9999971 – 0.9999987`**, `rel_l2 = 1.6e-3 – 2.4e-3`
    - LoRA grads: **`cos64 = 0.9999980 – 0.9999985`**
    - `post_expert_norm.weight`: **`cos64 = 1.0000000`**, `rel_l2 = 2.1e-4 – 2.4e-4` (and `0.000000` on isolated `PostExpertNormCombine`)
  - Stacked `L02 → L03` on real `canary_L02` activations: `cos64 = 0.99916 – 0.99997` (`0.88–1.56%` discrete Top-8 boundary flips in `L03`).
  - Frozen FP32 CPU snapshots: **`max_diff = 0.0e+00`** across all 20 frozen tensors.

## Files in This Folder

- `profile_v4_step_gfx1151.py` — Layer-level and operator-level profiler measuring real GPU wall time, VRAM, and GEMM TFLOP/s on `gfx1151`.
- `bench_mxfp4_bwd_and_sdpa.py` — Micro-benchmark isolating MXFP4 backward implementations and SDPA Flash/Efficient/Math backends.
- `ergo_v4_modules.py` — Upgraded runtime module wiring in the HIP kernels automatically (with instant fallback via `ERGO_DISABLE_HIP_MXFP4=1`), plus AOTriton SDPA override and single-LSE chunked KL/CE helpers.
- `hip_ext/ergo_mxfp4_kernels.hip` — Native RDNA 3.5 (`gfx1151`) HIP kernels (`moe_csr_dispatch`, `mxfp4_grouped_fwd/bwd`, `post_expert_norm_combine_fwd/bwd`, `moe_unpermute_sum_bf16`).
- `hip_ext/ergo_mxfp4_bind.cpp` — Pure Python 3.12 C-API bindings (`METH_FASTCALL`, zero Torch C++ ABI coupling).
- `hip_ext/build_ergo_hip.bat` — Windows build script compiling `ergo_hip_mxfp4.cp312-win_amd64.pyd` in ~3 seconds using `hipcc` + MSVC.
- `verify_hip_bwd_parity.py` — Gate 1 mandatory backward parity test on real `L02` and `L03` weights at `T=512` and `T=2048`.

## Command Walkthrough

### 1. Build the native RDNA 3.5 HIP extension (~3 seconds on Windows ROCm)
```bat
cd hip_ext
build_ergo_hip.bat
cd ..
```
Compiles `ergo_mxfp4_kernels.hip` for `--offload-arch=gfx1151` and links the pure Python C-API wrapper into `ergo_hip_mxfp4.cp312-win_amd64.pyd`. Once present in `hip_ext/`, `ergo_v4_modules.py` loads it automatically.

### 2. Run Gate 1 mandatory backward parity check (~15 seconds)
```bash
python -u verify_hip_bwd_parity.py
```
Compares HIP vs pure PyTorch (`ERGO_DISABLE_HIP_MXFP4=1`) on real `L02 (SWA)` and `L03 (Global NoPE)` layers at `T=512` and `T=2048`, checking `float64` cosine similarity (`> 0.9999` isolated, `> 0.999` stacked), `0 NaN/Inf`, and `0.0e+00` drift on all frozen tensors.

### 3. Profile real GPU speedup and SDPA backends (~2–3 min)
```bash
python -u bench_mxfp4_bwd_and_sdpa.py
python -u profile_v4_step_gfx1151.py --model-dir ergo-158b-slim-moe-v4 --configs B1_512,B3_512,B4_512,B1_1024
```
Measures exact per-component timings (attention, `Int8Linear`, MXFP4 experts, `post_expert_norm`, `lm_head`) and peak activation VRAM across batch sizes and sequence lengths.
