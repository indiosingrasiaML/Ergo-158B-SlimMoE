# Compressing `Amazon-FMR/Ergo` (1.1T MoE) on a Single Local APU

> This project is an open experiment to evaluate how far a massive 1.1-trillion-parameter model can be reduced and optimized to run on everyday consumer hardware. Hopefully, sharing the complete journey helps others leverage these findings to improve both Ergo and other large MoE models—and perhaps even encourages Amazon themselves to pick up the baton and release an official compact or quantized model along similar lines, which would be ideal since the original creators have the training data and compute to take it all the way.

<br>

This folder packages the complete, reproducible engineering record of compressing **`Amazon-FMR/Ergo`** (~1.1 trillion total parameters, 256 Top-8 OCP MXFP4 experts, 64 layers, 626 GB on disk) into a high-capability model that trains, heals, and runs locally on a single consumer workstation (**Windows 11, AMD Strix Halo / Radeon 8060S `gfx1151`, `99.74 GiB` / `107.09 GB` unified GPU memory, `63.6 GiB` host RAM**).

Rather than hiding the dead ends, **every phase is kept in chronological order** — the bugs uncovered along the way, the dense models that hit a wall, the weight-inheritance breakthrough, the 4-bit MXFP4 Pareto jump, Top-64 Exact-Tail KL healing, thinking-mode recovery, and the custom RDNA 3.5 HIP kernels that sped training up `12×`. Each phase folder contains the exact scripts used and an English walkthrough explaining the approach, the actual outcomes, and how to run each command step by step.

> **Just looking for the winning recipe?** Skip the historical dense/BF16 phases (1–4) and follow **Phase 5 → Phase 8 (build the HIP extension) → Phase 6 → Phase 7 → Phase 9 → Phase 10 (Vulkan speedup patches)**.

---

## Evolution Summary Table

All numbers from `v2` onward are measured on the exact same held-out bilingual canary (`8 EN + 8 ES`, `live_canary_tokens.pt`, `seq_len = 512`). `v1` was measured on 64 `fineweb-edu` samples before the bilingual canary was frozen.

| Iteration | Architecture / Format | Key Differentiator | Held-Out CE (`EN / ES`) | PPL | Gap vs `1.1T` | Benchmarks / Closure (`ARC-C / HS / GSM8K`) |
|---|---|---|---:|---:|---:|---|
| **v1 Community** *(Step 0, $\alpha=0.05$)* | Dense `48B` BF16 | Data-free Gaussian distillation + 4 hidden teacher-architecture bugs | `15.90`\* | `8.0M` | `+13.73` | — |
| **v1 + Stitching** *(100 steps)* | Dense `48B` BF16 | `410k` tok CE, LoRA `r=16`, Chunked CE `128` (`6h 53m`) | `7.7645`\* | `2,356` | `+5.59` | — |
| **v2 Dense** *(Step 0)* | Dense `48B` BF16 | Sequential `196k` real tokens (`relu²`, `ErgoExpertNorm`, NoPE), but untransposed square `shared_experts` | `16.59` (`15.36 / 17.81`) | `16.0M` | `+14.41` | — |
| **v2.1 Dense** *(Step 0)* | Dense `48B` BF16 | Explicit `.T.contiguous()` on `shared_experts` + strict `assert_shape` (`0` grad steps) | `5.8412` (`5.61 / 6.07`) | `344.2` | `+3.67` | — |
| **v2.1 + Stitching** *(R1 100s + Scout 30s)* | Dense `48B` BF16 | LoRA `r=16`; freezing `post_ffn_norm` & `up_proj` stabilizes training, but hits structural dense ceiling (`EffRank 2.4–4.1`) | `4.6743` (`4.34 / 5.01`) | `107.2` | `+2.50` | — |
| **v3 `SlimMoE-48B`** *(Step 0)* | MoE `256×96` BF16 (`90.5 GiB`) | **Direct weight inheritance:** frozen native Top-8 router + `NormAware_L2` + Pre-RMSNorm Ridge (`λ=0.3`) + `c_e` (`2h 25m`, `0` grad) | `5.2839` (`5.13 / 5.43`) | `197.1` | `+3.11` | — |
| **v3 + CE Healing** *(R1+R2, 300 steps)* | MoE `256×96` BF16 (`3.2 tok/s`) | `1.23M` tok pure CE (`~9h`), LoRA `r=16` + `post_expert_norm` + `router`; `EffRank` preserved, but `97.7%` FFN pruned | `3.8818` (`3.70 / 4.06`) | `48.5` | `+1.71` | `31% / 43% / 2%` |
| **v4 `SlimMoE-158B`** *(Step 0)* | MoE **`256×512` MXFP4** + INT8 (`89.3 GiB`) | **`5.3×` wider** in native 4-bit MXFP4 (`0` loss on `up_proj`) + piggyback 1M Top-64 logits capture (`4h 48m`, `0` grad) | `4.3392` (`4.32 / 4.36`) | `76.7` | `+2.17` | — |
| **v4 + KL Scout** *(30 steps)* | MoE `256×512` MXFP4 + `CpuEmbed` | **Top-64 Exact-Tail Forward-KL** (`0.85·KL + 0.15·CE`) on just **`15.4k` tok** (`49m`) — beats `v3` with `80×` less data | `3.4660` (`3.47 / 3.46`) | `32.0` | `+1.29` | — |
| **v4 + Full KL** *(`ckpt_120`, 120 steps)* | MoE `256×512` MXFP4 (`89.9 GiB` GGUF) | `245.8k` tok KL (`9h 16m`), LoRA `r=16/a=32` + `post_expert_norm` + separate-clip `router` (`peak 92.89 GiB`, `ES-EN +0.0130`) | `3.1752` (`3.1687 / 3.1817`) | `23.93` | `+1.0020` | **`42% / 55% / 26%`** *(non-thinking)* |
| **v4 + Thinking-Heal** *(`ckpt_50`, 50 steps)* | MoE `256×512` MXFP4 (`peak 94.06 GiB`) | Resumes `ckpt_120`: `50` steps `3 KL + 1 SFT <= 1024` (`w_sft=0.40`, `72% EN / 28% ES`, frozen router, `4h 35m`, **`ES-EN +0.0082`**) | `3.1646` (`3.1605 / 3.1687`) | `23.68` | `+0.9914` | **5/6 gates PASS:** adaptive `<ctrl2>` closure `3/6` in `<=420` tok (`think_div 0.861`, `dual_div 0.96`) |
| **v4.1 Gold (`KL@2048` + GGUF Vulkan + `imatrix` + Wave 1–2 + DSpark)** | MoE **`256×512` MXFP4 + `Q8_0 / Q5_K_M / Q4_K_M` (`81.7–90.7 GiB`)** | **`128` steps `3+1` KL@2048** (`849k` on-policy tok w/ `25%` bilingual thinking, `12×` HIP, `7h 02m`) → zero-loss GGUF (`Δ=-0.0004` vs PT) + `112`-chunk bilingual `imatrix` + bit-exact Vulkan Waves 1–2 (`317/317` PASS) + AMDVLK `rm_int_n` + lossless `block` **`Ergo-DSpark`** (**`22.10 t/s`** avg / **`24.75 t/s`** thinking on `Q5_K_M` `n4_p025`, `16.20 t/s` @ `T=0.6`; **`17.74 t/s`** / **`399.6 t/s`** prefill on `Q8_0`; **`21.36 t/s`** / `11.69 t/s` solo on `Q4_K_M`) | **`3.1444`** (`Q5: 3.1472`, `Q4: 3.1479`; **`2048: 2.3081 / 2.3090 / 2.3102`**) | **`23.21`** (`2048: 10.06`) | **`+0.9712`** (`2048: +0.9216`) | **`ARC-C 42%` / `HS 52%` / `GSM8K 36%`** (`Q5 32%`, `Q4 30%`) & **`34%` + `88%` `<ctrl2>` closure** (`thinking=True`) / **`NIAH 9/9`** (`2k/4k/8k`) |
| **Teacher `Ergo 1.1T`** *(Reference)* | MoE `256×4096` MXFP4 (`626 GB`) | Full untouched original teacher (`256` Top-8 experts, `64` layers) | **`2.1732`** (`2.1113 / 2.2390`; **`2048: 1.3865`**) | **`8.79`** (`2048: 4.00`) | `0.0000` | *1.1T Reference* |

*\*`v1` was evaluated on 64 `fineweb-edu` sequences; all rows from `v2` onward use the exact same 16-block bilingual canary.*

---

## GGUF Files & Quantization Breakdown

All three target GGUFs preserve the `126` routed MoE expert tensors (`135.29B` params, `66.94 GiB`) bit-for-bit in native OCP `MXFP4`, embed the `llama.cpp` `--jinja`-compatible chat template, and quantize only the `22.95B` dense skeleton using a `112`-chunk (`57.3K`-token) bilingual `imatrix` (`65` sensitive tensors kept in `Q6_K` on `Q5_K_M`/`Q4_K_M`).

| Quantization / File | Size (`BPW`) | Memory Needed *(Full GPU / +DSpark / Skeleton)* | CE (`512` / `2048`) | PPL (`512` / `2048`) | Prefill (`pp512` / `pp2048`) | Decode (`solo` / **`+DSpark`**) | Recommended Machines |
|---|---:|---|---:|---:|---:|---:|---|
| **`Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q8_0.gguf`** | `90.65 GiB` (`4.91`) | `90.5` / `93.9 GiB`<br>*(skel `23.71 GiB`)* | **`3.1444`** / **`2.3081`** | **`23.21`** / **`10.06`** | **`354.7`** / **`399.6 t/s`** | `7.95` / **`17.74 t/s`**<br>*(`p_min=0.25`)* | **`96–128 GB` unified** (`Strix Halo`, `Mac Studio 128 GB`), **`RTX PRO 6000 96 GB`**, **`4× 24 GB` / `2× 48 GB`** prioritizing reference fidelity (`GSM8K-50 36%`) & `~400 t/s` prefill |
| **`Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q5_K_M.gguf`** ★ | `83.53 GiB` (`4.53`) | `85.5` / `88.8 GiB`<br>*(skel `16.59 GiB`)* | `3.1472` / **`2.3090`** | `23.27` / **`10.06`** | `330.6` / `350.6 t/s` | `10.83` / **`22.10 t/s`**<br>*(`24.75` think, `n4 p=0.25`)* | **Best all-around daily driver** — `96–128 GB` unified (long context + fastest DSpark: `16.20 t/s` lossless `block` @ `T=0.6`), **`48 GB` (`2× 3090/4090`)**, **`32 GB` (`RTX 5090` + `64 GB` RAM)**, **`24 GB` (`RTX 4090/3090` + `64–96 GB` RAM)** |
| **`Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q4_K_M.gguf`** ★ | `81.69 GiB` (`4.43`) | `83.6` / `86.9 GiB`<br>*(skel `14.75 GiB`, `13.62` no-`embd`)* | `3.1479` / `2.3102` | `23.29` / `10.08` | `339.3` / `368.1 t/s` | **`11.69`** / **`21.36 t/s`**<br>*(`22.13` think, `p=0.40`)* | **Fastest standalone (no drafter)** & lower-VRAM rigs — **`16 GB` (`RTX 5080 / 4080 / 4060 Ti 16G` + `96 GB` RAM)** (all attention + all 63 shared experts + `lm_head` on GPU), **`12 GB` / `8 GB` GPUs + `96–128 GB` RAM** |

*Companion speculative drafter (upstream):* `Ergo-DSpark-F16-safe-Q4_K_M.gguf` (`dflash`, `3.24B`, `1.77 GiB`, `4.68 bpw`, `0` BF16 tensors; adds `~3.3 GiB` VRAM for `1.84×–2.25×` decode speedup). *Strix Halo throughput measured on AMD Radeon 8060S (`gfx1151`, Vulkan Wave 1+2 + AMDVLK `rm_int_n` + `draft-dspark` `block` patches; `pp2048` with `-ub 2048`).*

> **Running on Consumer NVIDIA GPUs (`< 96 GB` VRAM):** With `Q5_K_M` (`16.59 GiB` non-MoE skeleton) and `Q4_K_M` (`14.75 GiB` skeleton / `13.62 GiB` without `token_embd`), `16 GB` GPUs keep **all `64/64` attention layers + all `63/63` shared experts + `lm_head` on GPU**, `24 GB` GPUs fit the full skeleton + `5–7` MoE layers (`-ncmoe 57..59`), and `32–48 GB` GPUs fit in `64 GB` RAM with `12–27` MoE layers on GPU. See [Phase 9 — Consumer NVIDIA GPU Offload](./phase09_v4_1_longctx_and_gguf/README.md#8-running-on-consumer-nvidia-gpus--96-gb-vram-hybrid-gpu--system-ram) for exact tier tables, NVMe `mmap` disk offload, and copy-paste commands.

---

## Discarded Attempts

The winning `v4.1` recipe emerged directly from systematically diagnosing and discarding six dead ends — starting from the original community baseline [**`qwerteleven11/Ergo-1.1T-DFD-37B-Unstitched`**](https://huggingface.co/qwerteleven11/Ergo-1.1T-DFD-37B-Unstitched):

- **Data-Free Dense Distillation ([`qwerteleven11/Ergo-1.1T-DFD-37B-Unstitched`](https://huggingface.co/qwerteleven11/Ergo-1.1T-DFD-37B-Unstitched), [Phase 1](./phase01_v1_audit/README.md)):** Native BF16 LoRA stitching (`410k` tok) hit the exact same `7.76` CE floor as 4-bit, exposing four architectural bugs (`SiLU` vs `relu²`, missing `ErgoExpertNorm`, Gaussian-noise drift, and untransposed `8192×8192` `shared_experts`).
- **Sequential Data-Guided Dense Distillation (`v2` / `v2.1`, [Phase 2](./phase02_v2_v2_1_dense/README.md)):** Fixing all four bugs dropped Step-0 CE from `16.59 → 5.84`, but dense MLPs collapsed in effective rank (`EffRank 2.4–4.1` vs `105.8` MoE) and stalled at `4.67` CE.
- **Wider Dense (`64B–125B`), $\mu$P, Teacher-PCA Loss & From-Scratch Mini-MoEs ([Phase 3](./phase03_dense_vs_moe_scouts/README.md)):** Every from-scratch replacement stalled above `va_perp > 1.0`, proving direct weight inheritance with a frozen native Top-8 router is essential.
- **Extreme BF16 Pruning (`v3 SlimMoE-48B`, `256×96`, [Phase 4](./phase04_v3_slim_moe_48b/README.md)):** Kept MoE structure (`3.88` CE after `1.23M` CE tokens), but cutting `97.7%` of routed FFN width to fit BF16 collapsed `GSM8K` to `2%`.
- **REAP Expert Dropping, 2D Hybrids & Sub-4-Bit (`IQ2`/`IQ3`) ([Phase 5](./phase05_v4_slim_moe_158b_mxfp4/README.md)):** Dropping whole experts doubled/tripled MSE, and Ergo's `relu²` activation amplified sub-4-bit quantization noise `5–20×`; native 4-bit OCP `MXFP4` (`256×512`) dominated every alternative.
- **Round-2 `experts.down_proj` + `lm_head` LoRA @ `512` ([Phase 6](./phase06_v4_kl_healing/README.md)):** Shared-basis `r=32` expert LoRA survived MXFP4 re-packing at `61%`, but yielded only `-0.0018` net CE gain (`lm_head = 0.0000`), confirming that long-context `2048` on-policy KL + thinking recovery was far higher leverage.

---

## Phase-by-Phase Roadmap

1. **[Phase 1 — Auditing the Community Data-Free Dense Model (v1)](./phase01_v1_audit/README.md)**
   Tests [`qwerteleven11/Ergo-1.1T-DFD-37B-Unstitched`](https://huggingface.co/qwerteleven11/Ergo-1.1T-DFD-37B-Unstitched) in native BF16. Confirms the $\sqrt{8}$ gain mismatch (`23.94 → 15.90`), introduces Chunked Cross-Entropy (`chunk=128`) to survive Ergo's 262k vocab, reproduces the `7.76` plateau after 100 steps, and uncovers the four architectural bugs in v1 (`relu²`, `ErgoExpertNorm`, sequential drift, and untransposed `shared_experts`).

2. **[Phase 2 — Data-Guided Sequential Dense Distillation (v2 → v2.1)](./phase02_v2_v2_1_dense/README.md)**
   Builds a 196k-token multilingual calibration set and streams all 63 MoE shards one at a time. Catches Global NoPE on every 4th layer, fixes the square-matrix transpose bug that ruined `v2` (`16.59` → `5.84` at Step 0), exposes PyTorch ROCm `gfx1151`'s `F.rms_norm` backward bug (`gnorm = 2036`), and proves via surgical `L47` repair (`ΔCE = -0.0020`) that the `4.67` ceiling is a hard capacity limit of dense blocks.

3. **[Phase 3 — Proving the Dense Ceiling & Discovering Weight Inheritance](./phase03_dense_vs_moe_scouts/README.md)**
   Caches 6 canary layers (`L02, L20, L32, L47, L53, L63`) and rules out wider dense models (`64B–125B`), $\mu$P, Teacher-PCA loss, and from-scratch Mini-MoEs (`va_perp > 1.0`). Benchmarks direct weight inheritance on `L32`: **keeping all 256 experts + frozen native Top-8 router** while width-slimming each expert with `NormAware_L2` + closed-form **Pre-RMSNorm Ridge** + per-expert `c_e` breaks the rank collapse (`EffRank 105.8`) and beats gradient fine-tuning in `11×` less time.

4. **[Phase 4 — `Ergo-48B-SlimMoE-v3` (`256×96` BF16) + CE Healing](./phase04_v3_slim_moe_48b/README.md)**
   Assembles the first full 64-layer native `ErgoForCausalLM` SlimMoE (`48.6B`, `90.5 GiB` BF16) in `2h 25m` with zero gradient steps (`Step-0 CE = 5.28`, decode `3.26 tok/s` via `torch.bmm`). Two rounds of pure CE healing (`300` steps, `1.23M` tokens) bring CE down to **`3.8818`**, yielding fluent EN/ES/Python, but benchmarks (`ARC-C 31%`, `HellaSwag 43%`, `GSM8K 2%`) show that pruning `97.7%` of neurons for BF16 erases too much knowledge.

5. **[Phase 5 — The 4-Bit Pareto Leap: `Ergo-158B-SlimMoE-v4` (`256×512` MXFP4)](./phase05_v4_slim_moe_158b_mxfp4/README.md)**
   Keeps the experts in the teacher's native 4-bit OCP MXFP4 format instead of BF16, fitting **`5.3×` wider experts (`256 × 512`, `158.5B` params)** into `93.3 GiB` VRAM (with an on-the-fly `Int8Linear` dense skeleton and zero loss on `up_proj`). Proves `Slim 256×512 MXFP4` crushes REAP (`2×–3×`), 2D hybrids, and sub-4-bit `IQ2`/`IQ3` (`relu²` amplifies sub-4-bit noise `5–20×`). The 4h 48m build achieves **`Step-0 CE = 4.3392`** and simultaneously captures **`1,048,576` tokens of exact `1.1T` Top-64 logits + `logsumexp`** (`411 MB`, `96.29%` mass) for free.

6. **[Phase 6 — Top-64 Exact-Tail KL Healing (`4.35 → 3.175`) & Benchmarks](./phase06_v4_kl_healing/README.md)**
   Offloads embeddings to CPU (`CpuEmbedding`, `-4 GiB` VRAM) and heals with Exact-Tail Forward-KL (`0.85·KL + 0.15·CE` in FP32). A 49-minute scout (`15.4k` tokens) drops CE to `3.466` (beating 9 hours of `v3`), and 120 full steps (`245.8k` tokens) reach **`3.1752` (`PPL = 23.93`)**, lifting benchmarks to **`ARC-C 42%`, `HellaSwag 55%`, and `GSM8K 26%` (`13×` over `v3`)**. A 55-minute Round-2 scout (`experts.down_proj` shared-basis LoRA + `lm_head`) shows `61%` MXFP4 survival but only `-0.0018` net gain, avoiding 15 hours of wasted GPU time.

7. **[Phase 7 — Blinded Dual-Mode Thinking Recovery (`<ctrl1>...<ctrl2>`)](./phase07_v4_thinking_recovery/README.md)**
   Identifies why `ckpt_120` never closed `<ctrl2>` in thinking mode: the 1M KL corpus had 0% thinking traces. Builds a strictly zero-truncation, zero-contamination bilingual corpus (`<= 1024` tokens, `28%` native Spanish) and runs 50 steps of `3 KL@512 + 1 SFT<=1024` (`w_sft=0.40`, frozen router). Base CE actually *improves* to **`3.1646` (`PPL = 23.68`, `ES-EN +0.0082`)**, dual-mode stays clean (`div = 0.96`), and `<ctrl2>` closure comes alive (`3/6` closed cleanly inside `<=420` tok, solving `2/3` GSM8K-test problems with zero loops).

8. **[Phase 8 — PyTorch Profiling & Native RDNA 3.5 (`gfx1151`) HIP Kernels (`12×` Speedup)](./phase08_rocm_hip_optimization/README.md)**
   Profiles a real 64-layer training step, fixes `ErgoMxfp4Experts`'s `O(E×N×H)` autograd blowup and `transformers`'s off-by-one SDPA mask bug at `T=512` (`3.1×–3.7×` in pure PyTorch), and adds a zero-Torch-ABI native RDNA 3.5 HIP extension (`hip_ext/`). Total training throughput jumps **`11.8×–12.3×`** (`200.9 s → 16.3 s` per `B4×512` step, **`>120 tok/s` on a 158.5B MoE**), verified by Gate 1 `float64` backward parity (`cos64 = 0.999997–1.000000`, `0.0e+00` frozen drift).

9. **[Phase 9 — Long-Context `2048` On-Policy KL Healing (`v4.1 Gold`), Zero-Loss GGUF Export, Bilingual `imatrix` Quants & `Ergo-DSpark` Vulkan](./phase09_v4_1_longctx_and_gguf/README.md)**
   Extracts `512 × 2048` (`848,978` valid tokens, `25%` zero-truncation bilingual thinking) `1.1T` Top-64 logits in `3h 23m`, runs `128` steps of stratified `3+1` KL@2048 healing (`7h 02m`, `512 CE: 3.1678 → 3.1448`, `2048 CE: 2.3320 → 2.3073`), merges on CPU and exports a zero-loss `90.65 GiB` `Q8_0 + MXFP4` GGUF (`Δ = -0.0004` vs PyTorch) with an embedded `--jinja`-compatible chat template. Computes a `112`-chunk (`57.3k`-token) bilingual `imatrix` to produce `MXFP4_MOE-Q5_K_M` (`83.53 GiB`, `+0.0009` nats @ 2048, `GSM8K-50 32%`) and `MXFP4_MOE-Q4_K_M` (`81.69 GiB`, `+0.0021` nats @ 2048, `GSM8K-50 30%`). Native Vulkan benchmarks confirm **`NIAH 9/9` (`2k/4k/8k`)**, `ARC-C 42%`, `HellaSwag 52%`, and **`GSM8K-50 36%` (`no-think`) / `34%` with `88%` `<ctrl2>` closure (`thinking=True`)**, plus clean `.diff` patches fixing `Ergo-DSpark` GPU acceptance (`0% → 70–87%`).

10. **[Phase 10 — Bit-Exact `llama.cpp` Vulkan Optimizations (Waves 1–2) & 36-Config `Ergo-DSpark` Sweep](./phase10_vulkan_optimization_and_dspark_sweep/README.md)**
    Profiles `Ergo-158B` in Vulkan (`GGML_VK_PERF_LOGGER=1`) and eliminates every structural bottleneck without re-quantizing weights (`317/317` `test-backend-ops` PASS, `0.0000` perplexity delta): GPU row-splitting for `> 2 GiB` `output.weight` (`38.8 → 10.8 ms`), `MXFP4 NO_SHMEM_LUT`, fused `RMS_NORM_MUL_RESID_MUL_ADD` + `x_reg[16]`, 2-pass `MOE_POST_NORM_COMBINE` (`4.2×`), expert-coalesced `MXFP4` `MUL_MAT_ID_VEC` (`mul_mat_vecq_id_grouped.comp` + `W32/R8`, `-20% to -24%` `down_exps`), `F16` router `128×128 + split_k=4`, `RELU_SQR` fusion (`125/127` dispatches removed), and bit-exact 7-op `FFN_POST_NORM_FUSE`. Across a 36-configuration DSpark + `pp4..pp9` sweep (`Q8_0`/`Q5_K_M`/`Q4_K_M`), pushes `Q8_0` to **`17.74 t/s`** (`+61.7%` vs Phase 9 DSpark, `399.6 t/s` `pp2048 -ub 2048`), `Q5_K_M` to **`21.64 t/s` avg / `22.60 t/s` thinking** (`p_min=0.40`, `88.8 GiB` VRAM, **`3.31×`** over Phase 9 baseline), and `Q4_K_M` to **`21.36 t/s`** (`11.69 t/s` standalone). Includes clean isolated Wave 1 / Wave 2 `.diff` patches and `sweep_dspark_quants.py`.

---

## Environment & Prerequisites

- **Tested Hardware:** AMD Strix Halo (`Radeon 8060S / gfx1151`), `99.74 GiB` (`107.09 GB`) VGM, `63.6 GiB` host RAM, NVMe SSD with `>= 250 GiB` free space (only one ~9.7 GB teacher shard is kept on disk at a time).
- **Software Stack:** Python 3.12, `PyTorch 2.12.0+rocm7.14.0` (with `device-gfx1151` wheels), `transformers >= 5.27.1`, `safetensors`, `huggingface_hub`, `datasets`, `peft`, `lm-eval`. For Phase 8's native HIP extension: AMD ROCm HIP SDK (`hipcc`) + MSVC Build Tools on Windows.
- **Path Note:** Each phase folder contains the exact scripts copied from the original workspace. Many scripts define workspace-relative default paths (e.g., `ergo-158b-slim-moe-v4/`, `v4_prep/...`); when running standalone from inside a `distrib/phaseXX/` folder, pass the explicit CLI flags shown in each phase's `README.md` or update the path constants at the top of the script.

---

## Six Hard-Won Rules of Thumb

When adapting this playbook to another massive MoE model on local hardware, these six lessons save days of GPU time:

1. **Always verify exact teacher forward parity (`RelMSE < 1e-4`) on one layer before streaming 60 shards.** Never guess weight orientation by tensor shape — square matrices (`8192×8192`) fail silently.
2. **Inherit weights and freeze the native router instead of training dense or Mini-MoE blocks from scratch.** Keeping all `E` experts and width-slimming them with `NormAware_L2` + closed-form Pre-RMSNorm Ridge (`λ = 0.3`) + per-expert `c_e` preserves effective rank (`10×–30×` higher than dense) with zero backprop.
3. **Stay in the teacher's native 4-bit format (`MXFP4`) rather than pruning `98%` to fit BF16.** Slicing native MXFP4 `up_proj` has *zero* re-quantization error, and widening `96 → 512` gives `30×` more gain than the tiny `+0.0023` MSE cost of re-packing Ridge `down_proj` — whereas dropping below 4 bits (`IQ2`/`IQ3`) gets wrecked by `relu²` amplification.
4. **Piggyback Top-64 teacher logits + FP32 `logsumexp` while building.** Streaming 600 GB once costs the same download time whether Top-64 logits are saved or not, and Exact-Tail Forward-KL beats pure CE by **`80×` in sample efficiency**.
5. **Freeze every `ErgoRMSNorm` weight on ROCm `gfx1151` and always run a 30-step scout first.** PyTorch 2.12 + ROCm 7.14 has a backward `dw` corruption bug in `F.rms_norm(..., weight=w)`; checking Step-1 per-group gradient norms in a 30-step scout catches silent training bugs immediately.
6. **Never truncate reasoning traces and never pack two unrelated traces in one sequence.** Even 100% clean SFT traces will teach infinite thinking loops if cut off before `<ctrl2>`.
