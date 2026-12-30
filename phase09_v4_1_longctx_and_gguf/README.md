# Phase 9 — Long-Context `2048` On-Policy KL Healing (`v4.1 Gold`), Zero-Loss GGUF Export & `Ergo-DSpark` Vulkan

## Goal & Approach

With Phase 8's `12×` HIP speedup in place, healing at `seq_len = 2048` shifted from impractical to a single overnight run, resolving the final two limitations of `ckpt_50`:
1. The original `1.1T` KL logits had only been extracted at `seq_len = 512` (the exact sliding-window boundary), so the 16 **Global NoPE** layers had never received on-policy KL supervision past position 512.
2. In Phase 7, thinking traces were off-policy SFT (`<= 1024` tokens). Extracting `1.1T` Top-64 logits directly over **full `2048`-token sequences including 25% zero-truncation bilingual `<ctrl1>...<ctrl2>` traces** unifies base text, code, multi-turn chat, and long reasoning under **one on-policy KL objective (`0.85·FwdKL + 0.15·CE`)**.

Phase 9 executes six verified stages:
1. **Real 2048-Token Diagnostic (`diag_longctx_2048.py`):** Builds a strictly disjoint 16-document uncut canary (`long_canary_2048.pt`: `6 EN + 6 ES + 4 Code`, zero padding), verifies HIP forward parity on `512`, measures 4-window 2048 CE, and profiles real full-158B training VRAM/speed at `512/1024/2048`.
2. **Build the `512 × 2048` Bilingual Corpus (`build_kl_corpus_2048_1M.py`):** Stratified 1M-slot dataset (`848,978` valid tokens): uncut 2048 EN/ES/Code, single-conversation multi-turn chat, and **128 single-turn `<ctrl1>...<ctrl2>` traces** (`28.1%` native Spanish, **0% truncation**, **0% packing two unrelated traces in one row**, 0% overlap with held-out canaries or `GSM8K-test`).
3. **Stream `1.1T` Top-64 Logits @ 2048 (`extract_kl_logits_2048.py`):** Reuses the native `gfx1151` HIP kernels directly on the **intact `1.1T` `256 × 4096` experts** to extract both `teacher_top64_logits_2048_1M.safetensors` (`411.0 MB`) and the exact `1.1T` reference CE on `long_canary_2048.pt` in one single streaming pass.
4. **Unified On-Policy KL@2048 Healing (`heal_v4_kl_2048.py`):** Resumes `heal_v4_thinking_ckpt_50` for `128` full steps (`grad_accum=4`, deterministic shuffled `3+1` mix per step), masks user prompts (`labels = -100`) on thinking rows for both KL and CE, keeps the router and all 639 frozen tensors locked (`0.0e+00` verified drift against FP32 CPU snapshots), evaluates `512` and `2048` canaries every 32 steps, and tracks `heal_v4_kl2048_best/`.
5. **CPU Streaming Merge, Zero-Loss `Q8_0 + MXFP4` GGUF Export & Native Vulkan Benchmarks (`merge_v4_ckpt120.py` + `eval_v4_1_gguf_vulkan.py`):** Folds the 510 trained FP32 tensors (`192` LoRAs + `126` direct params) into the BF16 skeleton on CPU (`~2 GiB` RAM, bit-exact MXFP4 experts), converts with `convert_hf_to_gguf.py --outtype q8_0` (`90.65 GiB`), verifies `< 1e-3` GGUF-vs-PyTorch CE parity, and runs native Vulkan `llama-bench`, `ARC-Challenge (100)`, `HellaSwag (100)`, `NIAH (2k/4k/8k)`, and dual-mode `GSM8K-50`.
6. **Speculative Decoding with `Ergo-DSpark` (`F16-safe Q4_K_M`, `1.771 GiB`) on Vulkan GPU (`patches/` + `bench_ergo_dspark_ab.py`):** Exposes Ergo hidden-state taps (`res->t_layer_inp`), fixes the `ggml-vulkan` `Q8_1` `f16` `ds.y` overflow on `Ergo-DSpark` `blk.3` `ffn_down` (`±3.08e+05` SwiGLU activations) by honoring `ggml_prec_set_src(dst, GGML_PREC_F32, 1)`, and sweeps `n-max ∈ {2, 3, 4}` × `p-min ∈ {0.35, 0.45}` across Python code, Spanish technical prose, and `enable_thinking=True` math.

## What Actually Happened (All 6 Stages Completed & Verified)

### 1. Diagnostic & `1.1T` Logits Extraction @ `2048`
- **Diagnostic (`11.5 min`):** Confirmed HIP `512` parity (`3.1678`, `Δ=+0.0032` vs pure PT `3.1646`), `2048` baseline (`2.3320`, `SWA jump = -0.0369`), and full-158B `B1×2048` fit at `94.89 GiB` VRAM (`49.70 s`).
- **Corpus (`36.1 s`):** Built `kl_corpus_tokens_2048_1M.pt` (`512 × 2048`, `848,978` valid tokens, `128` zero-truncation thinking traces with `28.1%` ES, 0% contamination).
- **Extraction (`3h 23m`, `L02` parity `1.37e-7`):** Produced permanent `teacher_top64_logits_2048_1M.safetensors` (`411.0 MB`, `1.1T CE = 1.4162`, `Think CE = 1.0954`, `Top-64 mass = 97.73%`, causal `t→t+1` hit `96.70%`, `0 NaN/Inf`) and exact `1.1T` reference on `long_canary_2048.pt`: **`1.3865`** (`1.4153 / 1.3859 / 1.3553 / 1.3895`, `SWA jump = -0.1473`, `EN 1.8090`, `ES 1.7111`, `Code 0.2658`).

### 2. Overnight `128`-Step KL@2048 Healing (`v4.1 Gold`, `7h 02m`)
- Monotonic improvement across every cut (`0 → 32 → 64 → 96 → 128`, **`Best Step = 128`** saved in `heal_v4_kl2048_best/`), `peak VRAM = 95.62 GiB <= 96.5 GiB`, `0 NaN/Inf`, `0.0e+00` frozen drift:
  - **`512` Canary (HIP):** `3.1678 →` **`3.1448`** (`PPL 23.22`, `Δ = -0.0230`, `EN 3.1405 / ES 3.1491`, `ES-EN = +0.0086`, `<ctrl3> = 0.0002`).
  - **`2048` Canary (HIP):** `2.3320 →` **`2.3073`** (`Δ = -0.0247`, windows `2.462 → 2.258 → 2.249 → 2.261`, `SWA = -0.0354`, `code_tail = 0.8782`).
  - **PyTorch closure (`max_tokens = 1024`, `temp = 0.6`):** Thinking closure improved `3/6 → 4/6` (`mean_div = 0.874`); dual-mode (`enable_thinking=False`) stayed clean (`div = 0.93`, clean `<ctrl100>` EOS).

### 3. CPU Merge, Zero-Loss GGUF Export & Native Vulkan Benchmarks
- **CPU Merge (`5m 21s`):** Folded all `510` trained FP32 tensors (`192` LoRAs + `126` direct params) into `ergo-158b-slim-moe-v4.1-gold/` (`110.68 GiB`, 65 shards, bit-exact MXFP4 experts, `moe_intermediate_size = 512`).
- **GGUF Export (`12m 31s`, `--outtype q8_0`):** Produced `Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q8_0.gguf` (**`90.65 GiB`**, `1,149` tensors, `4.91 bpw`, `eos_token_id = 248` `<ctrl100>`):

| File | Role | GGUF Arch | Params (Total / Active) | Quantization Mix | Avg BPW | Size |
|---|---|---|---:|---|---:|---:|
| `Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q8_0.gguf` | Target model | `ergo` | `158.51B` / `~27.5B` | `MXFP4` (`126` tensors, `85.4%`) + `Q8_0` (`258`, `14.5%`) + `F32` (`765`, `0.2%`) | `4.91` | `90.65 GiB` |
| `Ergo-DSpark-F16-safe-Q4_K_M.gguf` *(upstream)* | Speculative drafter | `dflash` (DSpark) | `3.24B` | `Q4_K_M` (`34 Q4_K`, `4 Q6_K`, `24 F32`, `0 BF16`) | `4.68` | `1.77 GiB` |
- **Exact Token-ID GGUF Vulkan Parity (`llama.dll`):**
  - `512` Canary: **`3.1444`** (`PPL 23.21`, `EN 3.1402 / ES 3.1486`, `ES-EN +0.0084`) vs PyTorch HIP `3.1448` → **`Δ = -0.00041` (zero-loss PASS)**.
  - `2048` Canary: **`2.3081`** (`PPL 10.06`, `2.462→2.260→2.249→2.261`, `SWA -0.0336`, `code_tail 0.876`) vs PyTorch HIP `2.3073` → **`Δ = +0.00082` (zero-loss PASS)**.
- **Native Vulkan `llama-bench` (`-ngl 99 -fa 1 -b 2048 -ub 512`):**
  - Default (with fused `MOE_POST_NORM_COMBINE` `#40`): **`pp512 = 329.71 ± 8.11 t/s`**, **`pp2048 = 332.48 ± 1.29 t/s`**, **`tg64 = 6.47 ± 0.03 t/s`**, **`tg128 = 6.47 ± 0.01 t/s`** (`9.5×` faster than PyTorch `0.68 t/s`).
  - A/B `#40` OFF (`GGML_VK_FUSE_MOE_POST_NORM_COMBINE=0`): `pp2048 = 266.66 ± 1.22 t/s`, `tg64 = 6.48 ± 0.03 t/s` → **`#40` delivers `+24.7%` end-to-end prefill speedup** on Ergo 158B with `0%` decode regression.
- **Native Vulkan Capability Benchmarks (`eval_v4_1_gguf_vulkan.py`):**
  - **`ARC-Challenge (100)`:** `acc = 36.0%`, **`acc_norm = 42.0%`** (matches `v4 ckpt_120`, `+11 pp` vs `v3`).
  - **`HellaSwag (100)`:** `acc = 47.0%`, **`acc_norm = 52.0%`** (`+9 pp` vs `v3`).
  - **`NIAH` (`2k / 4k / 8k` × `10% / 50% / 90%`):** **`9/9 PASS`** (`2k: 3/3`, `4k: 3/3`, `8k: 3/3`; exact 6-digit retrieval at `315 t/s` prefill @ `8192t`).
  - **`GSM8K-50` (`enable_thinking=False`, `max=384`):** **`36.0% (18/50)`** (`+10 pp` over `v4 ckpt_120` `26%`, `+34 pp` over `v3` `2%`, `mean = 172 tok`, `6.48 t/s`).
  - **`GSM8K-50` (`enable_thinking=True`, `max=1024`, `temp=0.6`):** **`34.0% (17/50)`** with **`88.0% (44/50)` clean `<ctrl2>` closure** (`mean_thought = 270.7 tok`, `mean_total = 432.0 tok`, `6.45 t/s`).
  - *`llama-server` template note:* Amazon Ergo's upstream `chat_template.jinja` uses `**{key: value}` unpacking, `selectattr('id', 'defined')`, and `| unique`, which `llama.cpp`'s Jinja engine rejects when `--jinja` is active. The included `chat_template_minja.jinja` (100% character-identical to the official template across chat, thinking, and tools, verified with `test-chat-template --with-tools`) is injected directly into the GGUF's `tokenizer.chat_template` metadata (in-place at exact original byte length, `0` bytes shifted), enabling `--jinja` with automatic `reasoning_content` splitting (`<ctrl1>...<ctrl2>`) out of the box without `--chat-template-file`.

### 4. `Ergo-DSpark` (`F16-safe Q4_K_M`, `1.771 GiB`) Vulkan Fix & A/B Benchmark
- **Root-Cause Diagnosis & Surgical Fix (`patches/ergo_dspark_vulkan_full_fix.diff`):**
  - After adding the two `res->t_layer_inp` hidden-state taps to `src/models/ergo.cpp`, `Ergo-DSpark-F16-safe-Q4_K_M.gguf` (`neuralll/Ergo-DSpark-F16-safe-GGUF`, `0` BF16 tensors) achieved **`24/24 (100.0%, 10.74 t/s)`** when offloaded to CPU (`-ngld 0`) but collapsed to **`0/114 (0.00%, 2.86 t/s)`** on Vulkan (`-ngld 99`) even with `-fa off -ctkd f32 -ctvd f32` and `GGML_VK_DISABLE_F16=1`.
  - Node-by-node bisection isolated the exact fault to **`blk.3.ffn_down` (`Q4_K`)**: `ffn_swiglu-3` reaches `[-3.08e+05, +2.95e+05]`, causing `quantize_q8_1.comp`'s `block_q8_1.ds.y = f16(sum * d)` to overflow `±65,504 → ±Inf`, turning `Q4_K` `dmin * m * ds.y` into `NaN` across all `32,768` outputs (`blk.2.ffn_down` survived because `Q6_K` is symmetric and ignores `ds.y`).
  - Honoring `ggml_prec_set_src(dst, GGML_PREC_F32, 1)` (`op_params[3]`) in `ggml-vulkan.cpp` (skipping `Q8_1`/`F16` activation conversion so `Q4_K × F32` executes directly) and tagging `attn_output` and `ffn_down` in `src/models/dflash.cpp` fixed GPU acceptance immediately with zero impact on the 158B target model.
- **Native Vulkan A/B (`3` prompts × `256 tok`, `temp = 0`, `ctx = 4096`, `-ngl 99 -ngld 99 -fa on`):**

| Configuration | `tg (t/s)` | Speedup | `draft_n` | Accept (`%`) | Mean Acc / Step | Peak VRAM (`Local`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline_none`** (`--spec-type none`) | `6.54` | `1.00×` | `0` | — | `0.00` | `88.38 GiB` |
| **`dspark_n2_p035`** (`n-max=2, n-min=1, p-min=0.35`) | `9.71` | `1.49×` | `601` | `73.9%` | `1.38` | `91.85 GiB` |
| **`dspark_n3_p035`** (`n-max=3, n-min=1, p-min=0.35`) | **`10.97`** | **`1.68×`** | **`713`** | **`70.3%`** | **`1.90`** | **`91.87 GiB`** |
| **`dspark_n4_p035`** (`n-max=4, n-min=1, p-min=0.35`) | `9.57` | `1.46×` | `785` | `66.1%` | `2.11` | `91.96 GiB` |
| **`dspark_n4_p045`** (`n-max=4, n-min=1, p-min=0.45`) | `10.04` | `1.53×` | `702` | `73.7%` | `2.08` | `91.95 GiB` |

- **Per-Prompt Winner (`n-max=3, n-min=1, p-min=0.35`):** Python LRU+TTL **`10.81 t/s` (`1.66×`, `66.4%`, `256/256` bit-exact)**, Spanish technical prose **`9.70 t/s` (`1.48×`, `64.6%`)**, and `enable_thinking=True` math **`12.85 t/s` (`1.96×`, `80.7%`, `2.40` acc/step)** at only `+3.49 GiB` VRAM overhead (`91.87 GiB <= 96.5 GiB`, `0 NaN/Inf`).

## Files in This Folder

- `ergo_v4_modules.py` — Full HIP-accelerated `v4` runtime module.
- `diag_longctx_2048.py` — Builds `long_canary_2048.pt`, verifies HIP forward parity, measures 4-window 2048 CE, and benchmarks real 158B training VRAM/speed.
- `build_kl_corpus_2048_1M.py` — Builds the `512 × 2048` stratified bilingual corpus with 25% zero-truncation single-turn thinking traces.
- `extract_kl_logits_2048.py` — Streams all 63 `1.1T` shards using native HIP `256×4096` kernels to produce `teacher_top64_logits_2048_1M.safetensors` and exact `1.1T` reference CE on `long_canary_2048.pt`.
- `heal_v4_kl_2048.py` — Unified on-policy `0.85·FwdKL + 0.15·CE` healing at `seq_len <= 2048` with deterministic `3+1` stratification, prompt masking on thinking traces, frozen router, and periodic `512 + 2048` validation.
- `merge_v4_ckpt120.py` — CPU streaming merger folding `heal_v4_kl2048_best` into a GGUF-ready HF folder with bit-exact MXFP4 experts.
- `eval_v4_1_gguf_vulkan.py` — Native Vulkan GGUF parity (`512` + `2048`), `ARC-Challenge (100)`, `HellaSwag (100)`, `NIAH (2k/4k/8k)`, and dual-mode `GSM8K-50` benchmark harness.
- `bench_ergo_dspark_ab.py` — Greedy parity gate and 4/5-configuration `Ergo-DSpark` Vulkan A/B benchmark script.
- `chat_template_minja.jinja` — Drop-in `llama.cpp` Jinja equivalent of Amazon Ergo's official chat template (100% bit-exact parity across chat, reasoning, and tools; also embedded directly into the released GGUF's `tokenizer.chat_template` metadata so `--jinja` works out of the box).
- `patches/01_ergo_dspark_layer_inp_taps.diff` — Clean 2-line hidden-state tap patch for `src/models/ergo.cpp`.
- `patches/02_vulkan_prec_src1_f32_and_dspark_fix.diff` — Clean `ggml_prec_set_src(GGML_PREC_F32, 1)` Vulkan backend support + `src/models/dflash.cpp` `attn_output`/`ffn_down` F32 activation guard.
- `patches/ergo_dspark_vulkan_full_fix.diff` — Combined standalone patch ready for `git apply`.

## Command Walkthrough

### 1. Run the 2048-token diagnostic & real VRAM/speed benchmark (~11 min)
```bash
python -u diag_longctx_2048.py
```

### 2. Build the `512 × 2048` corpus (with 25% single-turn bilingual thinking, ~36 s)
```bash
python -u build_kl_corpus_2048_1M.py
```

### 3. Smoke-test and extract `1.1T` Top-64 logits @ 2048 (~3h 23m)
```bash
python -u extract_kl_logits_2048.py --smoke-test
python -u extract_kl_logits_2048.py
```

### 4. Run 128-step unified on-policy KL@2048 healing (`v4.1 Gold`, ~7h 02m)
```bash
python -u heal_v4_kl_2048.py --ckpt-dir heal_v4_thinking_ckpt_50 --kl-path teacher_top64_logits_2048_1M.safetensors --max-steps 128 --grad-accum 4 --eval-every 32
```

### 5. Merge on CPU (~5 min), export zero-loss GGUF (~12 min), and run native Vulkan benchmarks
```bash
python -u merge_v4_ckpt120.py --base-dir ergo-158b-slim-moe-v4 --ckpt-dir heal_v4_kl2048_best --out-dir ergo-158b-slim-moe-v4.1-gold
python /path/to/llama.cpp/convert_hf_to_gguf.py ergo-158b-slim-moe-v4.1-gold --outtype q8_0 --outfile Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q8_0.gguf

# Exact GGUF parity + ARC-Challenge (100) + HellaSwag (100)
python -u eval_v4_1_gguf_vulkan.py --llama-cpp-dir /path/to/llama.cpp --parity --arc-hs --mc-limit 100

# NIAH (2k/4k/8k) + dual-mode GSM8K-50
python -u eval_v4_1_gguf_vulkan.py --llama-cpp-dir /path/to/llama.cpp --gen-suite
```

### 6. Apply the Vulkan `Ergo-DSpark` patches, rebuild `llama.cpp`, and run the A/B benchmark
```bash
git -C /path/to/llama.cpp apply /path/to/patches/ergo_dspark_vulkan_full_fix.diff
cmake --build /path/to/llama.cpp/build --config Release --target ggml-vulkan llama llama-server

# Download F16-safe Q4_K_M drafter (~1.77 GiB) into the model folder
hf download neuralll/Ergo-DSpark-F16-safe-GGUF Ergo-DSpark-F16-safe-Q4_K_M.gguf --local-dir ergo-158b-slim-moe-v4.1-gold

# Launch production server with optimal DSpark settings (10.97 t/s avg, 12.85 t/s thinking)
# Note: if using a freshly converted GGUF without the embedded template, add --chat-template-file chat_template_minja.jinja
/path/to/llama.cpp/build/bin/llama-server \
  -m Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q8_0.gguf \
  -md ergo-158b-slim-moe-v4.1-gold/Ergo-DSpark-F16-safe-Q4_K_M.gguf \
  -ngl 99 -ngld 99 -fa on -c 4096 -b 2048 -ub 512 -np 1 \
  --jinja \
  --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-n-min 1 --spec-draft-p-min 0.35

# Or reproduce the full Step 3 + Step 4 A/B table
python -u bench_ergo_dspark_ab.py --llama-cpp-dir /path/to/llama.cpp
```

### 7. Running on Consumer NVIDIA GPUs (`< 96 GB` VRAM, Hybrid GPU + System RAM)

Because the `90.65 GiB` GGUF splits cleanly into a **`23.71 GiB` non-MoE skeleton** (`9.57 GiB` attention + `8.37 GiB` shared experts + `2.13 GiB` `token_embd` + `2.13 GiB` `output` + `0.53 GiB` `blk.0` dense + `0.99 GiB` routers/norms) and **`66.94 GiB` of routed MoE experts** (`63` layers `blk.1..63` × `1.0625 GiB` each), machines with less than `96 GB` VRAM run it cleanly in hybrid GPU + DDR4/DDR5 RAM mode via `-ncmoe` / `-cmoe` / `-ot` (`8K` KV cache takes only `0.37 GiB` in `Q8_0` or `0.69 GiB` in `F16` thanks to `GQA=8` + `SWA=512` on `48/64` layers):

| Typical NVIDIA Rig | System RAM | Offload Flags | GPU Weights + `8K` KV | CPU RAM Weights | Notes |
|---|---:|---|---:|---:|---|
| **`48 GB` VRAM** (`2× 3090/4090`, `RTX 6000 Ada`) | `>= 64 GB` | `-ngl 99 -ncmoe 45` | `44.58 GiB` (`F16` KV) | `46.75 GiB` | Full skeleton + `19` MoE layers (`blk.45..63`); use `-ncmoe 47` if adding `Ergo-DSpark` (`1.77 GiB`) |
| **`32 GB` VRAM** (`RTX 5090`) | `>= 96 GB` | `-ngl 99 -ncmoe 58 -ot "token_embd\.weight=CPU"` | `28.32 GiB` (`Q8_0` KV) | `62.69 GiB` | Keeps attention + shared experts + `lm_head` + `6` MoE layers on GPU |
| **`24 GB` VRAM** (`RTX 4090 / 3090`) | `>= 96 GB` | `-ngl 99 -cmoe -ot "token_embd\.weight=CPU"` | `21.95 GiB` (`Q8_0` KV) | `69.06 GiB` | **Required on 24 GB:** plain `-cmoe` OOMs (`23.71 GiB` skeleton). On Windows desktop, also add `-ot "blk\.([1-9]\|1[0-2])\.ffn_.*_shexp=CPU"` (`20.36 GiB`) |
| **`16 GB` VRAM** (`RTX 5080 / 4080 / 4060 Ti 16G`) | `>= 96–128 GB` | `-ngl 99 -cmoe -ot "token_embd\.weight=CPU" -ot "\.ffn_.*_shexp=CPU"` | `13.58 GiB` (`Q8_0` KV) | `77.43 GiB` | All `64/64` attention layers + routers + `lm_head` stay on GPU |
| **`12 GB` VRAM** (`RTX 5070 / 4070 / 3060 12G`) | `>= 128 GB` | `-ngl 46 -cmoe -ot "token_embd\.weight=CPU" -ot "\.ffn_.*_shexp=CPU"` | `9.83 GiB` (`Q8_0` KV) | `81.09 GiB` | `lm_head` + last `45` attention layers (`blk.19..63`) on GPU |
| **`8 GB` VRAM** (`RTX 4060 / 3070`) | `>= 128 GB` | `-ngl 22 -cmoe -ot "token_embd\.weight=CPU" -ot "\.ffn_.*_shexp=CPU"` | `5.68 GiB` (`4K Q8_0`) | `85.05 GiB` | `lm_head` + last `21` attention layers (`blk.43..63`) on GPU |

```bash
# 48 GB VRAM (e.g., 2x RTX 3090/4090 or RTX 6000 Ada) + 64 GB RAM
llama-server -m Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q8_0.gguf \
  -ngl 99 -ncmoe 45 -sm layer -fa on -c 8192 -b 2048 -ub 512 -np 1 -t 16 --jinja

# 32 GB VRAM (RTX 5090) + 96 GB RAM
llama-server -m Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q8_0.gguf \
  -ngl 99 -ncmoe 58 -ot "token_embd\.weight=CPU" \
  -fa on -ctk q8_0 -ctv q8_0 -c 8192 -b 1024 -ub 512 -np 1 -t 16 --jinja

# 24 GB VRAM (RTX 4090 / 3090) + 96-128 GB RAM
llama-server -m Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q8_0.gguf \
  -ngl 99 -cmoe -ot "token_embd\.weight=CPU" \
  -fa on -ctk q8_0 -ctv q8_0 -c 8192 -b 1024 -ub 256 -np 1 -t 16 --jinja

# 16 GB VRAM (RTX 5080 / 4080 / 4060 Ti 16 GB) + 96-128 GB RAM
llama-server -m Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q8_0.gguf \
  -ngl 99 -cmoe -ot "token_embd\.weight=CPU" -ot "\.ffn_.*_shexp=CPU" \
  -fa on -ctk q8_0 -ctv q8_0 -c 8192 -b 512 -ub 256 -np 1 -t 16 --jinja

# 12 GB VRAM (RTX 5070 / 4070 / 3060 12 GB) + 128 GB RAM
llama-server -m Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q8_0.gguf \
  -ngl 46 -cmoe -ot "token_embd\.weight=CPU" -ot "\.ffn_.*_shexp=CPU" \
  -fa on -ctk q8_0 -ctv q8_0 -c 8192 -b 512 -ub 256 -np 1 -t 16 --jinja
```
*(Set `-t` to the count of physical performance cores. On NVIDIA CUDA, the Vulkan `Q8_1` patch `02_vulkan_prec_src1_f32_and_dspark_fix.diff` is not needed for `Ergo-DSpark` — only `01_ergo_dspark_layer_inp_taps.diff` if the build does not yet expose `res->t_layer_inp` in `src/models/ergo.cpp`.)*
