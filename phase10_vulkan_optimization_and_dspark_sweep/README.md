# Phase 10 — Bit-Exact `llama.cpp` Vulkan Optimizations (Waves 1–2) & 36-Config `Ergo-DSpark` Sweep

## Goal & Approach

Phase 9 delivered a verified zero-loss `Ergo-158B-A27.5B-SlimMoE-v4.1` GGUF running natively in Vulkan (`6.47 t/s` standalone, `10.97 t/s` with `Ergo-DSpark`). However, low-level kernel profiling (`GGML_VK_PERF_LOGGER=1` + `GGML_SCHED_DEBUG=1`) on AMD Strix Halo (`Radeon 8060S / gfx1151`, 40 CUs, `~213 GB/s` real LPDDR5X ceiling, Windows AMDVLK `maxBufferSize = 2.000 GiB`) exposed major structural bottlenecks completely independent of weight precision:

- **25% of decode time (`~38.8 ms/tok`, `~70 ms/step` in DSpark) was spent on CPU** solely because `output.weight` (`262,144 × 8,192 Q8_0` = `2.125 GiB`) exceeded AMDVLK's `2.000 GiB` single-buffer limit by `128 MiB`, forcing a GPU→CPU split on every token and every speculative verification pass.
- **Unfused Ergo residual/norm chains** launched `126×` standalone `MUL` ops (`4.03 GB` DRAM traffic in `pp512`), `127×` standalone `RELU_SQR` ops, and a `7`-node FFN post-norm sequence (`1.0 GB` intermediate DRAM writes in `pp512`).
- **`MOE_POST_NORM_COMBINE` launched only `1–4` workgroups across 40 CUs** for small batch sizes (`T ≤ 8`), wasting `90%+` of the GPU.
- **In DSpark verification (`batch = 2..8`), `MXFP4` `MUL_MAT_ID_VEC`** launched independent workgroups per `(token, slot)` without coalescing shared active experts (`65,536` WGs in `down_exps`, `44.5 ms`), plus executed a pointless shared-memory LUT + `barrier()` per workgroup even though `MXFP4` unpacks via SWAR.
- **The `F16` router matmul (`m=256, n=512, k=8192`)** degraded from `128×128` to `64×64` tiles because `k` was not propagated into `matmul_tile_selector`, doubling DRAM reads of `B` and disabling `split_k`.

Phase 10 eliminates every one of these bottlenecks in two verified, **100% bit-exact** waves of `llama.cpp` Vulkan patches — pushing standalone `Q8_0` decode to `91–92%` of the hardware LPDDR5X roofline (`6.42 → 7.95 t/s`), `pp2048` (`-ub 2048`) to **`399.6 t/s`**, and `Ergo-DSpark` from `10.97 t/s` to **`17.74 t/s` (`Q8_0`)**, **`21.64 t/s` (`Q5_K_M`, `3.31×` over baseline)**, and **`21.36 t/s` (`Q4_K_M`)** — followed by a full 36-configuration DSpark + `pp4..pp9` verify-batch sweep across `Q8_0`, `Q5_K_M`, and `Q4_K_M`.

---

## Technical Summary of Vulkan Patches (Zero Quality Loss)

### Wave 1 (`patches/01_ergo_vulkan_wave1_output_split_mxfp4_rmsnorm_2pass.diff` — `14` files, `+666/-58`)
1. **Opt 1 — Automatic GPU Row-Splitting for `output.weight` (`LLAMA_OUTPUT_GPU_SPLIT=1`):** When `output.weight` falls back to host because it exceeds `maxBufferSize`, `llama_model::load_tensors` splits it into the minimum $N$ contiguous row chunks (`N = 2` on Ergo: `131,072 × 8,192 = 1.0625 GiB` each) on `Vulkan0` and `build_output_mm` multiplies and concatenates on GPU (`ergo.cpp`, `dflash.cpp`). Drops `output.weight` latency from **`~38.8 ms` (CPU) → `10.8 ms` (GPU)** (`tg16`: `6.42 → 7.71 t/s`, DSpark `Q8_0`: `10.97 → 14.67 t/s`).
2. **Opt 2 — `NO_SHMEM_LUT` Guard for `DATA_A_MXFP4` (`mul_mat_vecq.comp`):** Skips redundant `init_iq_shmem()` + `barrier()` per workgroup when decoding `MXFP4` via SWAR (`-4.3 ms` in `pp4`, `-6.6 ms` in `pp4 @ d4096`).
3. **Opt 3 — `RMS_NORM_MUL_RESID_MUL_ADD` + Register Cache `x_reg[16]` + 2-Pass `MOE_POST_NORM_COMBINE` (`T ≤ 8`):**
   - Fuses `rms_norm(x) * norm_w + resid * resid_scale` inside `rms_norm.comp` / `rms_norm_partials.comp` (`GGML_VK_FUSE_RMS_RESID_SCALE=1`), eliminating `125×` `MUL` dispatches (`-17.6 ms`, `4.03 GB` DRAM saved in `pp512`).
   - Caches input activations in `float x_reg[16]` (`ne00 ≤ 8192`) to halve DRAM reads in `rms_norm.comp`.
   - Splits `MOE_POST_NORM_COMBINE` for `T ≤ 8` into `PASS_RMS` (`{K, T, 1}`) + `PASS_APPLY` (`{ceil(D/4/64), T, 1}`, 0 barriers, 0 LDS, `GGML_VK_MOE_POST_NORM_2PASS=1`), saturating all 40 CUs (**`4.2×` faster in `tg1`** `2.68 → 0.64 ms`, **`3.0×` in `pp4`**).

### Wave 2 (`patches/02_ergo_vulkan_wave2_mmid_grouped_router_relusqr_ffn_fuse.diff` — `7` files, `+958/-43`)
4. **Wave 2A — Expert-Coalesced `MXFP4` `MUL_MAT_ID_VEC` (`mul_mat_vecq_id_grouped.comp` + `W32/R8`):** For `batch = 2..8`, groups tokens sharing an active expert (`TILE_N_MAX = 4`) using cached `count_experts` (`GGML_VK_CACHE_COUNT_EXPERTS`) shared between `up_exps` and `down_exps`, unpacking each `MXFP4` weight block once for `n_tok ∈ {1..4}`. Uses `W32/R8` (`GGML_VK_MMID_VEC_GROUPED_K512=3`) on `down_exps` (`k = 512`) to halve workgroups (`65k → 32k`) while keeping wave32 occupancy, cutting `MXFP4` `pp4` from **`44.1 ms → 36.0–37.6 ms`** (`down_exps` **`-20% to -24%`**; `up_exps` reaches `~212 GB/s` = `99%` roofline).
5. **Wave 2B — Prefill `MUL_MAT_ID` Tiling Study (discarded):** Tested `32×32` (`623 ms`), `128×32` (`503 ms`), and `64×32` (`463 ms`) against **`64×64` (`442 ms`, winner)** and reverted cleanly. Increasing micro-batch size to **`-ub 2048`** lifts average tokens/expert from `16 → 64` and pushes `Q8_0` prefill to **`399.6 t/s`**.
6. **Wave 2C — `F16` Router (`m=256, n=512, k=8192`) `128×128` Tile + `split_k = 4`:** Propagates `k` into `matmul_tile_selector` (`GGML_VK_LARGE_TILE_LONG_K=1`) and enables `split_k = 4` on RDNA3 (`GGML_VK_RDNA3_SPLIT_K=4`), cutting router time in `pp512` from **`22.5–23.2 ms → 19.8–20.7 ms`** (`5.74 → 6.73 TFLOPS`, `+11% to +17%`).
7. **Wave 2D — `RELU_SQR_MMV` & `RELU_SQR_MMID_VEC` Fusion (`GGML_VK_FUSE_RELU_SQR=1`):** Folds `RELU + SQR` directly into `quantize_q8_1_x4_relu_sqr` for `batch = 2..8`, eliminating **125 of 127** standalone `RELU_SQR` dispatches and barriers in `pp4`/DSpark.
8. **Wave 2E — Full 7-Op `FFN_POST_NORM_FUSE` (`ffn_post_norm_fuse.comp`, bit-exact):** Fuses `shexp_post_norm + add(moe_out) + ffn_post_norm + add(ffn_inp * resid_scale)` into a single `BLOCK_SIZE = 512` kernel (`GGML_VK_FUSE_FFN_POST_NORM=1`), saving `1.0 GB` DRAM in `pp512` (`24.8 → 19.34 ms`, **`-22%`**) and `62–63` dispatches (`-28% to -30%` in `pp4`/`tg1`).
   - *Critical bit-exactness lesson:* an initial `vec4` `dot/fma` implementation passed `test-backend-ops` (`NMSE < 1e-5`) but shifted `~0.5 ULP` rounding in FP32 reductions, perturbing marginal `Top-8/256` router ties across 63 layers (`PPL +0.32` at `-b 4`). Rewriting `ffn_post_norm_fuse.comp` with the **exact scalar `x_reg[16]` stride-512 binary reduction order** of `rms_norm.comp` restored **`0.0000` perplexity delta (bit-exact)** while running even faster in wall-clock.

---

## What Actually Happened (Verified Benchmarks & Regression Suite)

### 1. Incremental `Q8_0` Gains (`llama-bench`, `-ngl 99 -fa 1 -b 2048 -ub 512 -r 2`)

| Test (`Q8_0`, zero quality loss) | Baseline | + Wave 1 (Opt 1–3) | **+ Wave 2 (Bit-Exact Final)** | Total Delta vs Baseline |
|---|---:|---:|---:|---:|
| **`tg16 (d=0)`** | `6.42 t/s` (`155.8 ms`) | `7.96 t/s` (`125.6 ms`) | **`7.93–7.95 t/s`** (`125.8 ms`) | **`+23.5%`** (`~92%` DRAM roofline) |
| **`tg16 @ d4096`** | `6.23 t/s` (`160.5 ms`) | `7.51 t/s` (`133.2 ms`) | **`7.54 t/s`** (`132.6 ms`) | **`+21.0%`** (`-27.9 ms/tok`) |
| **`pp4 (d=0)`** *(DSpark verify)* | `20.85 t/s` (`191.8 ms`) | `25.34 t/s` (`157.9 ms`) | **`26.34 t/s`** (`151.9 ms`) | **`+26.3%`** (`-39.9 ms`) |
| **`pp4 @ d4096`** | `12.25 t/s` (`326.5 ms`) | `18.76 t/s` (`213.2 ms`) | **`19.32 t/s`** (`207.0 ms`) | **`+57.7%`** (`-119.5 ms`) |
| **`pp512 (d=0)`** | `341.12 t/s` (`1500.9 ms`) | `360.27 t/s` (`1421.2 ms`) | **`367.43 t/s`** (`1393.5 ms`) | **`+7.7%`** (`-107.4 ms`) |
| **`pp512 @ d4096`** | `323.03 t/s` (`1585.0 ms`) | `338.80 t/s` (`1511.2 ms`) | **`343.52 t/s`** (`1490.5 ms`) | **`+6.3%`** (`-94.5 ms`) |
| **`pp2048 (-ub 2048, d=0)`** | — | — | **`399.60 t/s`** *(up to `400.14`)* | **`+17.1%`** vs `pp512` base |

### 2. Correctness & Bit-Exact Perplexity Gate (`317/317` PASS)
- **`test-backend-ops` (`Vulkan0`):** `FFN_POST_NORM_FUSE` (`6/6`), `RMS_NORM_MUL_RESID_MUL_ADD` (`8/8`), `MOE_POST_NORM_COMBINE` (`11/11`), `MUL_MAT_ID mxfp4` (`86/86`), `MUL_MAT f16×f32` (`202/202`), `RELU_SQR` (`4/4`) → **`317/317 PASS`**.
- **`llama-perplexity` (`-c 512`, Wave 2 ON vs OFF):**
  - `-b 4 -ub 4` (exercises Wave 2A + 2D + 2E): **`19.0867 ± 3.11904` vs `19.0867 ± 3.11904`** (**`0.0000` delta, bit-exact**).
  - `-b 512 -ub 512` (exercises Wave 2C + 2E): **`19.0461 ± 3.12345` vs `19.0461 ± 3.12345`** (**`0.0000` delta, bit-exact**).

### 3. Verify-Batch Scaling (`pp4..pp9`) & Full 36-Config `Ergo-DSpark` Sweep (`Q8_0` / `Q5_K_M` / `Q4_K_M`)

#### Why `n_max = 3` (`verify = 4`) Wins Across Every Quantization (`llama-bench` `pp4..pp9`, `d=0`)

| Batch / Test | `Q8_0` (`90.65 GiB`) | `Q5_K_M` (`83.53 GiB`) | `Q4_K_M` (`81.69 GiB`) | Mechanism |
|---|---:|---:|---:|---|
| **`tg16` (`d=0` / `d=4096`)** | `7.95` / `7.52 t/s` | `10.83` / `9.97 t/s` | **`11.69`** / **`10.94 t/s`** | Memory-bandwidth scaling |
| **`pp4` (`n_max=3`)** | **`152.4 ms`** (`26.24 t/s`) | **`121.1 ms`** (`33.02 t/s`) | **`113.1 ms`** (`35.35 t/s`) | **Single DRAM pass** (`NUM_COLS = 4`) |
| **`pp5` (`n_max=4`)** | `201.6 ms` (`+49 ms`) | `182.0 ms` (`+61 ms`) | `154.9 ms` (`+42 ms`) | **`4 + 1` chunking** (2 full DRAM passes) |
| **`pp6` / `pp7` / `pp8`** | `208` / `211` / `296 ms` | `190` / `203` / `225 ms` | `169` / `203` / `190 ms` | Multi-pass chunking (`pp8` 8-col in `Q4_K`) |
| **`pp9` (`n_max=8`)** | `467.5 ms` (`19.25 t/s`) | `561.9 ms` (`16.05 t/s`) | `351.2 ms` (`25.63 t/s`) | **Cliff** exiting `batch ≤ 8` `MMV`/`grouped` |
| **`pp2048 (-ub 2048)`** | **`399.60 t/s`** | `350.62 t/s` | `368.13 t/s` | `Q8_0` int8 coopmat leads prefill |

#### Full `Ergo-DSpark` Sweep (`3` prompts × `256 tok`, `temp = 0`, `ctx = 4096`, `0` NaN/errors in all 36 runs)

| Config (`n_min = 1`) | `Q8_0` (`t/s` \| `ms/st` \| `acc/st`) | `Q5_K_M` (`t/s` \| `ms/st` \| `acc/st`) | `Q4_K_M` (`t/s` \| `ms/st` \| `acc/st`) |
|---|---:|---:|---:|
| **`none`** *(no drafter)* | `7.89` \| `126.7 ms` \| — | `10.62` \| `94.1 ms` \| — | **`11.60`** \| `86.2 ms` \| — |
| `n3_p000` (`n_max=3, p_min=0.00`) | `17.37` \| `183.5 ms` \| `72.8%` | `21.50` \| `145.8 ms` \| `71.3%` | `20.43` \| `141.3 ms` \| `63.1%` |
| `n3_p020` (`n_max=3, p_min=0.20`) | `17.71` \| `180.7 ms` \| `73.7%` | `21.45` \| `146.1 ms` \| `71.4%` | `20.25` \| `142.6 ms` \| `63.5%` |
| **`n3_p025`** (`n_max=3, p_min=0.25`) | **`17.74`** \| **`180.4 ms`** \| **`2.19`** (`74.0%`) | `21.28` \| `146.1 ms` \| `71.2%` | `20.25` \| `142.1 ms` \| `64.3%` |
| `n3_p030` (`n_max=3, p_min=0.30`) | `17.16` \| `180.5 ms` \| `72.9%` | `21.49` \| `145.9 ms` \| `73.8%` | `20.83` \| `142.4 ms` \| `69.5%` |
| `n3_p035` (`n_max=3, p_min=0.35`) | `17.07` \| `182.2 ms` \| `2.10` (`75.8%`) | `20.97` \| `145.3 ms` \| `2.04` (`74.7%`) | `20.73` \| `140.9 ms` \| `1.91` (`71.0%`) |
| **`n3_p040`** (`n_max=3, p_min=0.40`) | `17.52` \| `179.7 ms` \| `79.8%` | **`21.64`** \| **`146.0 ms`** \| **`2.15`** (`78.5%`) | **`21.36`** \| **`140.5 ms`** \| **`1.99`** (`75.1%`) |
| `n4_p035` / `n5_p035` (`p_min=0.35`) | `14.86` / `14.47` | `16.90` / `16.68` | `18.17` / `16.47` |
| `n6_p035` / `n7_p035` (`p_min=0.35`) | `13.99` / `11.73` | `15.24` / `15.44` | `17.64` / `16.09` |
| `n7_p035_adapt` (`--spec-draft-adaptive`) | `14.41` \| `217.6 ms` \| `2.12` | `17.56` \| `182.2 ms` \| `2.19` | `19.39` \| `173.7 ms` \| `2.35` |

- **Pareto Winner (`Q5_K_M`, `n_max=3, p_min=0.40`, Wave 1+2):** **`21.64 t/s`** average (`21.39` Python / `21.01` Spanish / `22.60 t/s` Math Thinking, `88.80 GiB` VRAM, `3.31×` over Phase 9 baseline `6.54 t/s`), beating both `Q8_0` (`17.74 t/s`, `+22%` and `-5.1 GiB` VRAM) and `Q4_K_M` (`21.36 t/s`, because `Q5_K_M` preserves `98%` of `Q8_0`'s draft alignment: `2.15` vs `1.99` tok/step).
- **Zero-Loss Reference (`Q8_0`, `n_max=3, p_min=0.25`):** **`17.74 t/s`** (`+61.7%` over Phase 9's initial `10.97 t/s`, **`2.71×`** over `6.54 t/s` baseline, `19.30` Python / `16.15` Spanish / `18.04` Math, `93.89 GiB` VRAM, `399.6 t/s` `pp2048`).

### 4. Follow-Up Patch 03 — Windows AMDVLK `rm_int_n` (`n = 5..8`) + Lossless `block`/`keyed` Sampling for `draft-dspark`

Profiling `pp5..pp8` on Windows AMDVLK (`eAmdProprietary`) revealed that the `+42 to +61 ms` jump from `pp4 → pp5` was **not** `4 + 1` chunking, but rather `rm_int_n` in `ggml-vulkan.cpp` jumping from `NUM_ROWS = 1` (`n ≤ 4`) to static `NUM_ROWS = 4` (`n = 5..8`), causing `2×` VGPR spilling on `Q5_K`/`Q8_0` dense layers. Patch `03` (`patches/03_ergo_vulkan_amdvlk_rm_int_n_and_dspark_block_sampling.diff`) fixes two things cleanly:
1. **Windows AMDVLK `rm_int_n` (`ggml-vulkan.cpp`):** uses `1` row at `n = 5, 8` and `2` rows at `n = 6, 7` on `eAmdProprietary` RDNA3 (leaving Linux RADV at `4`, overridable via `GGML_VK_MMVQ_N58_ROWS`), lifting `Ergo` `pp5..pp8` by **`+22%` to `+59.5%`**:
   - **`Q5_K_M`:** `pp5` `182.0 → 134.3 ms (+35.5%)`, `pp6` `189.9 → 136.5 ms (+39.2%)`, `pp7` `203.4 → 144.5 ms (+40.7%)`, `pp8` `225.2 → 169.2 ms (+33.1%)`.
   - **`Q8_0`:** `pp5` `201.6 → 164.7 ms (+22.4%)`, `pp6` `208.4 → 166.1 ms (+25.5%)`, `pp7` `211.0 → 171.1 ms (+23.3%)`, **`pp8` `296.0 → 185.5 ms (+59.5%)`**.
   - **`Q4_K_M`:** `pp5` `154.9 → 126.0 ms (+22.9%)`, `pp7` `202.8 → 156.8 ms (+29.3%)` (`pp6` unchanged at `169.2 ms` due to `Q4_K`-specific VGPR pressure).
2. **Lossless `--spec-draft-sampling block` & `keyed` for `draft-dspark` (`common/speculative.cpp`):** raises `is_dspark` GPU backend sampler `top_k` from `10 → 32` and reads `llama_get_sampled_logits_ith` / `llama_get_sampled_candidates_ith` (with CPU top-32 fallback) to feed `common_speculative_sample_proposal` → `dp.proposals` (`common_sampler_verify_block`) and keyed Gumbel sampling when `temp > 0` (`temp = 0` untouched, `3/3` bit-exact parity).

#### Verified Post-Patch 03 `Ergo-DSpark` Results (`Q5_K_M` & `Q8_0`, `3 × 256` tok, `0` NaN/errors)

| Quant / Config | Sampling | `avg tg` (`t/s`) | `ms/st` | `acc%` (`acc/st`) | Python / ES / **Math** |
|---|---|---:|---:|---:|---|
| **`Q5_K_M` `n4_p025` ★** | `temp=0.0` (`block` / `greedy`) | **`22.10`** (`22.02`) | `159.4 ms` | `65.0%` (`2.51`) | `22.05` / `20.01` / **`24.75 t/s`** (`3.38×` vs base!) |
| `Q5_K_M` `n5_p035` / `n6_p025` | `temp=0.0` | `20.56` / `20.19` | `165.2` / `182.9 ms` | `59.3%` / `50.7%` | `+23.3%` / `+32.5%` vs pre-Patch 03 |
| `Q8_0` `n3_p025` / `n5_p025` | `temp=0.0` | **`17.42`** / `16.22` | `183.7` / `206.7 ms` | `74.0%` / `50.4%` | `n5_p025` Math hits **`19.92 t/s`** (`+12.5%` vs `n3`) |
| `Q5_K_M` `n4_p025` `greedy` *(before)* | `temp=0.6, top_p=0.95` | `14.91` | `159.5 ms` | `39.0%` (`1.37`) | `19.67` / `11.71` / `15.40` |
| **`Q5_K_M` `n4_p025` `block` ★** *(lossless)* | `temp=0.6, top_p=0.95` | **`16.20`** (**`+8.7%`**) | `160.7 ms` | `44.0%` (`1.59`) | `18.25` / `12.76` / **`19.23 t/s`** (**`+24.9%`**) |
| `Q5_K_M` `n3_p040` `greedy` → `block` → **`keyed`** | `temp=0.6, top_p=0.95` | `15.31` → `15.76` → **`16.87`** (**`+10.2%`**) | `142.1–143.7 ms` | `50.9%` → `55.0%` → `57.7%` | `keyed` Math **`18.87 t/s`** (`+30.3%`) |

---

## Files in This Folder

- `patches/01_ergo_vulkan_wave1_output_split_mxfp4_rmsnorm_2pass.diff` — Isolated Wave 1 patch (`14` files, `+666/-58`: `output.weight` GPU row-split, `MXFP4 NO_SHMEM_LUT`, `RMS_NORM_MUL_RESID_MUL_ADD` + `x_reg[16]`, 2-pass `MOE_POST_NORM_COMBINE`).
- `patches/02_ergo_vulkan_wave2_mmid_grouped_router_relusqr_ffn_fuse.diff` — Isolated Wave 2 patch (`7` files, `+958/-43`: `mul_mat_vecq_id_grouped.comp` + `W32/R8`, `F16` router `128×128` + `split_k=4`, `RELU_SQR_MMV`/`MMID_VEC`, bit-exact 7-op `ffn_post_norm_fuse.comp`).
- `patches/ergo_vulkan_wave1_wave2_full.diff` — Combined Wave 1 + Wave 2 patch (`17` files, `+1,623/-100`, verified bit-exact via `git apply --reverse --check`).
- `patches/03_ergo_vulkan_amdvlk_rm_int_n_and_dspark_block_sampling.diff` — Incremental Patch 03 (`2` files: Windows AMDVLK `rm_int_n` `n = 5..8` fix in `ggml-vulkan.cpp` + lossless `block`/`keyed` sampling with `top_k=32` GPU backend sampler for `draft-dspark` in `common/speculative.cpp`).
- `sweep_dspark_quants.py` — Reproducible `llama-bench` (`pp4..pp9`, `pp512`, `pp2048 -ub 2048`, `tg16`, `d=4096`) and 36-config `Ergo-DSpark` sweep harness across `Q8_0`, `Q5_K_M`, and `Q4_K_M`.

---

## Command Walkthrough

### 1. Apply the Wave 1 + Wave 2 Vulkan patches (on top of Phase 9's DSpark fix) and rebuild
```bash
# Apply combined Wave 1 + Wave 2 patch + Patch 03 (AMDVLK rm_int_n + DSpark block sampling)
git -C /path/to/llama.cpp apply /path/to/patches/ergo_vulkan_wave1_wave2_full.diff
git -C /path/to/llama.cpp apply /path/to/patches/03_ergo_vulkan_amdvlk_rm_int_n_and_dspark_block_sampling.diff

cmake --build /path/to/llama.cpp/build --config Release \
  --target ggml-vulkan llama llama-server llama-bench llama-perplexity test-backend-ops
```

### 2. Run the `317/317` Vulkan backend regression suite & bit-exact perplexity gate
```bash
TBO=/path/to/llama.cpp/build/bin/test-backend-ops
$TBO test -b Vulkan0 -o FFN_POST_NORM_FUSE
$TBO test -b Vulkan0 -o RMS_NORM_MUL_RESID_MUL_ADD
$TBO test -b Vulkan0 -o MOE_POST_NORM_COMBINE
$TBO test -b Vulkan0 -o MUL_MAT_ID -p "type_a=mxfp4"
$TBO test -b Vulkan0 -o MUL_MAT -p "type_a=f16,type_b=f32"
$TBO test -b Vulkan0 -o RELU_SQR

# Bit-exact perplexity verification (-b 4 exercises Wave 2A+2D+2E; -b 512 exercises Wave 2C+2E)
/path/to/llama.cpp/build/bin/llama-perplexity \
  -m Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q8_0.gguf \
  -f calib.txt -ngl 99 -fa on -c 512 -b 4 -ub 4 --chunks 4
```

### 3. Reproduce the full `llama-bench` (`pp4..pp9`, `-ub 2048`) & 36-config `Ergo-DSpark` sweep
```bash
python -u sweep_dspark_quants.py \
  --llama-cpp-dir /path/to/llama.cpp \
  --models-dir . \
  --draft ergo-158b-slim-moe-v4.1-gold/Ergo-DSpark-F16-safe-Q4_K_M.gguf \
  --hf-dir ergo-158b-slim-moe-v4.1-gold \
  --quants Q8_0,Q5_K_M,Q4_K_M --stage all --resume
```

### 4. Production Server Recipes (`21.64 t/s` `Q5_K_M`, `17.74 t/s` `Q8_0`, `21.36 t/s` `Q4_K_M`)
```bash
# Recommended general-purpose Pareto optimum (22.10 t/s greedy / 24.75 t/s Math / 16.20 t/s @ T=0.6 lossless block, 351 t/s prefill, 88.8 GiB VRAM)
/path/to/llama.cpp/build/bin/llama-server \
  -m Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q5_K_M.gguf \
  -md ergo-158b-slim-moe-v4.1-gold/Ergo-DSpark-F16-safe-Q4_K_M.gguf \
  -ngl 99 -ngld 99 -fa on -c 8192 -b 2048 -ub 2048 -np 1 --jinja \
  --spec-type draft-dspark --spec-draft-n-max 4 --spec-draft-n-min 1 --spec-draft-p-min 0.25 \
  --spec-draft-sampling block

# Maximum dense fidelity & ~400 t/s prefill (17.74 t/s avg, 399.6 t/s pp2048, 93.9 GiB VRAM)
/path/to/llama.cpp/build/bin/llama-server \
  -m Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q8_0.gguf \
  -md ergo-158b-slim-moe-v4.1-gold/Ergo-DSpark-F16-safe-Q4_K_M.gguf \
  -ngl 99 -ngld 99 -fa on -c 4096 -b 2048 -ub 2048 -np 1 --jinja \
  --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-n-min 1 --spec-draft-p-min 0.25
```

### 5. Instant Runtime Rollback / A/B Environment Flags (all enabled by default)
- **Wave 1:** `LLAMA_OUTPUT_GPU_SPLIT=0`, `GGML_VK_FUSE_RMS_RESID_SCALE=0`, `GGML_VK_MOE_POST_NORM_2PASS=0`
- **Wave 2:** `GGML_VK_MMID_VEC_GROUPED=0`, `GGML_VK_MMID_VEC_GROUPED_K512=0..3` (`3` = `W32/R8` default), `GGML_VK_LARGE_TILE_LONG_K=0`, `GGML_VK_RDNA3_SPLIT_K=1` (`4` default), `GGML_VK_FUSE_RELU_SQR=0`, `GGML_VK_FUSE_FFN_POST_NORM=0`
