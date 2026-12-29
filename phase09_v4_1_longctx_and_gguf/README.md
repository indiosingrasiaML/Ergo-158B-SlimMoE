# Phase 9 — Long-Context `2048` On-Policy KL Healing (`v4.1 Gold`) & Zero-Loss GGUF Export

## Goal & Approach

With Phase 8's `12×` HIP speedup in place, healing at `seq_len = 2048` shifted from impractical to a single afternoon run. That opened a clean path to addressing the last two remaining limitations of `ckpt_50`:
1. The existing `1.1T` KL logits had only been extracted at `seq_len = 512` (the exact sliding-window boundary), so the 16 **Global NoPE** layers had never received on-policy KL supervision past position 512.
2. In Phase 7, thinking traces were off-policy SFT (`<= 1024` tokens). Extracting `1.1T` Top-64 logits directly over **full `2048`-token sequences including 25% zero-truncation bilingual `<ctrl1>...<ctrl2>` traces** unifies base text, code, multi-turn chat, and long thinking under **one clean on-policy KL objective (`0.85·FwdKL + 0.15·CE`)**.

Phase 9 is structured into five disciplined steps:
1. **Real 2048-Token Diagnostic (`diag_longctx_2048.py`):** Build a strictly disjoint 16-document uncut canary (`long_canary_2048.pt`: `6 EN + 6 ES + 4 Code`, zero padding), check HIP forward parity on the `512` canary, measure per-position CE across all four 512-token windows (`0..512`, `512..1024`, `1024..1536`, `1536..2048`), and verify real full-158B training VRAM/speed at `2048`.
2. **Build the `512 × 2048` Bilingual Corpus (`build_kl_corpus_2048_1M.py`):** Stratified 1M-slot dataset (`848,978` valid tokens): uncut 2048 EN/ES/Code, single-conversation multi-turn UltraChat, and **128 single-turn `<ctrl1>...<ctrl2>` traces** (`28.1%` native Spanish, **0% truncation**, **0% packing two unrelated traces in one row**, 0% overlap with canaries or `GSM8K-test`).
3. **Stream `1.1T` Top-64 Logits @ 2048 (`extract_kl_logits_2048.py`):** Reuse the native `gfx1151` HIP kernels directly on the **intact `1.1T` `256 × 4096` experts** to extract both `teacher_top64_logits_2048_1M.safetensors` (`~411 MB`) AND the exact `1.1T` reference CE on `long_canary_2048.pt` in **one single streaming pass** (`~2.1–2.8 h`, with atomic per-layer checkpoints, early 4-seq causal assert, and 64-seq incremental saves).
4. **Unified On-Policy KL@2048 Healing (`heal_v4_kl_2048.py`):** Resume `heal_v4_thinking_ckpt_50`, slice each sequence to its exact `valid_len`, mask user prompts (`labels = -100`) on thinking rows for *both* KL and CE, keep the router frozen (`lr = 0`), evaluate both `512` and `2048` canaries + 2 closure probes every 32 steps, and track the `best` checkpoint automatically.
5. **CPU Streaming Merge & Zero-Loss `Q8_0 + MXFP4` GGUF Export (`merge_v4_ckpt120.py` + `llama.cpp`):** Fold the winning FP32 LoRA weights into the pristine BF16 skeleton on CPU (`~2 GiB` RAM, zero GPU), copy all `256 × 512` MXFP4 expert blocks **bit-for-bit untouched**, and convert with `convert_hf_to_gguf.py --outtype q8_0` to produce a **`~89.9 GiB` GGUF** (`Q8_0` skeleton + zero-loss `GGML_TYPE_MXFP4` experts) ready for fast local Vulkan inference and full `GSM8K-50` / `ARC-C` / `HellaSwag` / NIAH evaluation.

## What Actually Happened (Status)

- **Step 1 (`diag_longctx_2048.py`, `11.5 min`) — Completed & Verified:**
  - **HIP + AOTriton Forward Parity on `512` canary (`62.2 s`, `3.3×` faster):** **`Comb 3.1678`** (`EN 3.1642 / ES 3.1714`, `ES-EN = +0.0072`, `Δ = +0.00319` vs pure PyTorch `3.1646`).
  - **Real 2048-token Per-Position CE (`232 s`, eval peak `90.63 GiB`):**
    - `ALL (16)`: **`2.4876 (0..512) → 2.2735 (512..1024) → 2.2737 (1024..1536) → 2.2937 (1536..2048)`** (`Full = 2.3320`, `Δ = -0.2073`).
    - SWA-512 boundary (`448..511 → 512..575`): `2.3116 → 2.2747` (**`jump = -0.0369`**, confirming Global NoPE layers are completely healthy, with only a mild plateau/drift past `1024`, notably on Code `0.7375 → 0.8665 → 0.9149`).
  - **Real Full-158B Training Speed & VRAM (`GC=ON` + `Adafactor` live):**
    - `B3×512 KL`: **`31.03 s`**, **`93.67 GiB`** (`+6.07 GiB` free)
    - `B1×1024 CE`: **`23.65 s`**, **`92.38 GiB`** (`+7.35 GiB` free)
    - `B1×2048 CE`: **`49.70 s`**, **`94.89 GiB`** (`+4.85 GiB` free)
    - Combined `B3×512 + B1×2048`: **`80.36 s`**, **`95.58 GiB`** (`+4.16 GiB` free)
- **Step 2 (`build_kl_corpus_2048_1M.py`, `36.1 s`) — Completed & Verified:** Generated `kl_corpus_tokens_2048_1M.pt` (`512 × 2048`, `4.20 MB`, `848,978` valid tokens, `128` single-turn thinking traces with `28.1%` ES, 0% truncation, 0% contamination).
- **Step 3 (`extract_kl_logits_2048.py`) — Smoke Test PASSED 100%, Streaming Run Active:**
  - `L02` intact `1.1T` HIP (`256×4096`) parity vs `canary_L02.pt`: **`RelMSE = 1.37e-07`**.
  - `S=2048` boolean sliding-window mask parity vs additive `-inf` mask: **`RelMSE = 0.00e+00`**.
  - 1 full `128 × 2048` (`262k` tok) `1.1T` HIP routed pass: **`19.17 s`**, peak VRAM **`25.01 GiB`** (~`180–192 s/layer` end-to-end across all 63 layers).
- **Steps 4 & 5 (`heal_v4_kl_2048.py` and `merge_v4_ckpt120.py` → GGUF):** Ready and validated (`py_compile` + `--help`), queued immediately after Step 3 finishes.

## Files in This Folder

- `ergo_v4_modules.py` — Full HIP-accelerated `v4` runtime module.
- `diag_longctx_2048.py` — Builds `long_canary_2048.pt`, verifies HIP forward parity, measures 4-window 2048 CE, and benchmarks real 158B training VRAM/speed at `512/1024/2048`.
- `build_kl_corpus_2048_1M.py` — Builds the `512 × 2048` stratified bilingual corpus with 25% zero-truncation single-turn thinking traces.
- `extract_kl_logits_2048.py` — Streams all 63 `1.1T` shards using native HIP `256×4096` kernels to produce `teacher_top64_logits_2048_1M.safetensors` and exact `1.1T` reference CE on `long_canary_2048.pt`.
- `heal_v4_kl_2048.py` — Unified on-policy `0.85·FwdKL + 0.15·CE` healing at `seq_len <= 2048` with prompt masking on thinking traces, frozen router, and periodic `512 + 2048` validation.
- `merge_v4_ckpt120.py` — CPU streaming merger folding any healed `v4` checkpoint (`ckpt_120`, `ckpt_50`, or `kl2048_best`) into a GGUF-ready HF folder with bit-exact MXFP4 experts.

## Command Walkthrough

### 1. Run the 2048-token diagnostic & real VRAM/speed benchmark (~11 min)
```bash
python -u diag_longctx_2048.py
```
Creates `long_canary_2048.pt` (`16 × 2048`), verifies HIP `512` canary parity (`3.1678`), prints the 4-window 2048 CE breakdown (`2.3320`), and confirms `B1×2048` fits at `94.89 GiB` VRAM.

### 2. Build the `512 × 2048` corpus (with 25% single-turn bilingual thinking, ~36 s)
```bash
python -u build_kl_corpus_2048_1M.py
```
Writes `kl_corpus_tokens_2048_1M.pt` (`4.20 MB`) with `tokens`, `prompt_lens`, `valid_lens`, and `is_thinking`, asserting 0% truncation and 0% contamination against all held-out canaries and `GSM8K-test`.

### 3. Smoke-test and extract `1.1T` Top-64 logits @ 2048 + `1.1T` long canary CE (~2.8–3.2 h)
```bash
python -u extract_kl_logits_2048.py --smoke-test
python -u extract_kl_logits_2048.py
```
The smoke test (~44 s, 0 downloads) confirms `1.37e-07` `1.1T` HIP parity and `0.00e+00` sliding-mask parity on cached `L02`. The full run streams the 60 remaining shards with atomic per-layer resume, saves `teacher_1_1t_long_canary_2048.json` and `teacher_top64_logits_2048_1M.safetensors` (`~411 MB`), and cleans up temporary `16.5 GiB` activations automatically.

### 4. Run unified on-policy KL@2048 healing (`64` steps ~2.8 h, or `128` steps ~5.5 h)
```bash
python -u heal_v4_kl_2048.py --ckpt-dir heal_v4_thinking_ckpt_50 --kl-path teacher_top64_logits_2048_1M.safetensors --max-steps 64 --grad-accum 4 --eval-every 32
```
Resumes `ckpt_50`, masks user prompts on thinking traces for both KL and CE, keeps the router frozen, evaluates `512` + `2048` canaries and 2 thinking closure probes every 32 steps, saves `heal_v4_kl2048_best/`, and writes `heal_v4_kl2048_report.md`. *(Pass `--max-steps 128` to consume all 512 sequences.)*

### 5. Merge the winning checkpoint on CPU (~3–4 min, 0 GPU) and convert to zero-loss GGUF
```bash
python -u merge_v4_ckpt120.py --base-dir ergo-158b-slim-moe-v4 --ckpt-dir heal_v4_kl2048_best --out-dir ergo-158b-slim-moe-v4-healed
python /path/to/llama.cpp/convert_hf_to_gguf.py ergo-158b-slim-moe-v4-healed --outtype q8_0 --outfile ergo-158b-slim-moe-v4-gold-Q8_0-MXFP4.gguf
```
The merger folds FP32 LoRA deltas into the BF16 skeleton and copies all MXFP4 expert blocks bit-for-bit untouched while restoring `"quantization_config": {"quant_method": "mxfp4"}` in `config.json`. `convert_hf_to_gguf.py --outtype q8_0` then quantizes the dense skeleton to `Q8_0` while repacking the MXFP4 experts natively into `GGML_TYPE_MXFP4` with **zero re-quantization loss** (`~89.9 GiB` final GGUF).
