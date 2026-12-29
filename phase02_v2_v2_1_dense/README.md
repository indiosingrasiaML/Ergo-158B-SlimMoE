# Phase 2 — Data-Guided Sequential Dense Distillation (v2 → v2.1)

## Goal & Approach

Once the reasons behind v1's `7.76` wall were clear, data-free Gaussian noise was replaced with a clean streaming distillation pipeline directly from `Amazon-FMR/Ergo` (the real 1.1T teacher, 65 shards of ~9.7 GB each).

The approach had three steps:
1. Build a small, balanced multilingual calibration dataset (`384 × 512 = 196,608` tokens, `imatrix`-style: English edu, chat, Spanish, FR/DE/ZH, code, math, and fiction).
2. Download one 9.7 GB teacher shard at a time, run the exact teacher MoE layer (`sigmoid + router_bias` Top-8 routing, `relu²`, `ErgoExpertNorm`, `ErgoResidualGate`), train a dense `24,576`-wide BF16 student MLP on that layer's real activations, propagate the hidden states forward, and immediately delete the downloaded shard so disk usage stays bounded.
3. Stitch the assembled 48B dense model with LoRA to recover cross-layer coherence.

## What Actually Happened

This phase surfaced several critical lessons the hard way — and each one paid off in later phases:

1. **Global NoPE layers (`KeyError: 'full_attention'`):** The very first run crashed at Layer 3. Ergo uses sliding-window RoPE (`window=512`) on 3 out of 4 layers, and **Global NoPE** (`position_embeddings=None`) on every 4th layer (`L03, L07, ..., L63`).
2. **The v2 square-matrix transpose bug (`CE = 16.59`, endless commas `,,,,`):** The first full 63-layer run (`v2`, ~10 hours total) looked strong in cosine similarity (`0.9994` in deep layers), yet at Step 0 it scored **`15.36 EN / 17.81 ES`** and generated nothing but commas. Because `shared_up_proj` and `shared_down_proj` are square (`8192 × 8192`), a shape-based alignment helper left them untransposed. Checking HuggingFace's official `conversion_mapping` proved that exactly three tensors require explicit `.T.contiguous()` (`gate_kernel`, `shared_up_proj`, `shared_down_proj`). Flipping those two matrices in memory dropped the $\alpha = 0.0$ skeleton CE from `23.28` straight to **`10.31`** (`-12.97 nats`).
3. **Clean v2.1 broke v1's ceiling before a single step of stitching:** Re-running the 63-layer distillation with explicit `.T.contiguous()` and strict shape assertions (`v2.1`) kept `175–255 / 256` experts active all the way to `L63` and landed at **Step-0 CE = `5.8412` (`5.61 EN / 6.07 ES`, `PPL = 344`)** — nearly 2 full nats better than stitched v1 with zero end-to-end training.
4. **Two ROCm / training bugs caught during stitching (`5.84 → 4.67`):**
   - Round 1 stitching (`100` steps, `7h 12m`) brought CE to `4.72`, but gradient norm stayed mysteriously stuck at `2036.064`. Breaking down gradient norms by parameter group exposed a **real PyTorch 2.12 + ROCm 7.14 `gfx1151` kernel bug**: `F.rms_norm(..., weight=w)` backward corrupts `dw`, causing `post_feedforward_layernorm` to eat `99.98%` of total `grad_norm²` and choke LoRA updates by `2000×`. **Rule established:** freeze every `ErgoRMSNorm` weight (assert `0` trainable norm params) across all subsequent runs.
   - Round 2 unfroze LoRA properly and dropped training loss to `3.76` by step 10, then exploded at step 30–35 (`loss = 13.55`, `gnorm = 3090`) due to `up_proj` interacting with quadratic `relu²`. Freezing `up_proj` and lowering LR (`down_proj`-only scout) completely stabilized gradients (`gnorm ~ 2.1`), settling at **`4.6743` (`4.34 EN / 5.01 ES`)** — and refusing to move any lower.
5. **Surgical fix on outlier layer `L47` proved it was not just outliers:** Eight deep layers accounted for `99.8%` of raw RelMSE because of `relu²` spikes. Retraining `L47` with per-token relative MSE (`surgical_distill_layer.py`) crushed its RelMSE by `56,276×` (`2094 → 0.037`), yet swapping it into the full model moved CE by only **`-0.0020`**. That proved the `4.67` plateau was not a handful of bad layers — it was a genuine capacity wall from cramming 256 experts into one dense block.

## Files in This Folder

- `build_calib_tokens.py` — Streams public HuggingFace datasets to create the 196,608-token multilingual calibration tensor (`calib_tokens.pt`, `384 × 512`, zero padding).
- `distill_ergo_sequential_v2_1.py` — Streams the 63 MoE shards of `Amazon-FMR/Ergo` one by one, distills each layer sequentially with `relu²` and explicit transposes, and saves per-layer checkpoints.
- `assemble_ergo_dense_v2_1.py` — Streams the 65 teacher shards + distilled student layers on CPU to emit a clean HuggingFace BF16 model (`ergo-48b-dense-v2.1/`, 22 shards, `96.65 GB`).
- `modeling_ergo_dense.py` — Custom `trust_remote_code` dense Ergo architecture definition bundled into the assembled model.
- `eval_v2_1_quick.py` — Step-0 evaluation (held-out EN/ES cross-entropy + chat/plain generation probes).
- `stitch_ergo.py` — Unified BF16 stitching engine with 3 Go/No-Go safety gates (`--mode scout` vs `--mode full`), frozen RMSNorm assertions, Chunked CE, and optional NVMe offload.
- `eval_v2_1_stitched.py` — Post-stitching evaluation, $\alpha_l$ table, and per-group gradient diagnostics.
- `surgical_distill_layer.py` — Targeted single-layer re-distillation with `rel_token_mse` and A/B swap CE test.

## Command Walkthrough

### 1. Build the 196k-token multilingual calibration set
```bash
python -u build_calib_tokens.py
```
Streams balanced slices of English educational text, chat, Spanish, European/Chinese text, code, math, and fiction, tokenizes them with the Ergo tokenizer, and writes `calib_tokens.pt` (`384 × 512`, `0.75 MB`).

### 2. Sequentially distill all 63 MoE layers into dense `24,576`-wide MLPs
```bash
python -u distill_ergo_sequential_v2_1.py --act relu2 --start-layer 1 --end-layer 63
```
Downloads one ~9.7 GB teacher shard at a time, propagates `H_current` through the exact teacher layer, trains the dense student MLP for 4 epochs, saves `student_layer_{L}.safetensors` + updated `H_current.pt`, and deletes the temporary shard. Resumable at any layer (`~8 h` total).

### 3. Assemble the standalone BF16 HuggingFace model on CPU
```bash
python -u assemble_ergo_dense_v2_1.py
```
Streams the base skeleton (with `.T.contiguous()` on `shared_experts`) together with the 63 distilled dense blocks and writes the 22-shard BF16 model (`ergo-48b-dense-v2.1/`), copying `modeling_ergo_dense.py` and `chat_template.jinja` (`~2.5 h` on CPU, zero GPU needed).

### 4. Verify Step-0 quality before any end-to-end training
```bash
python -u eval_v2_1_quick.py
```
Loads `ergo-48b-dense-v2.1/` in BF16 and measures held-out EN/ES CE (`~5.84`) plus sample generations (~5 min).

### 5. Run a 25-minute scout stitch, then full stitching (optional)
```bash
python -u stitch_ergo.py --mode scout --model-dir ergo-48b-dense-v2.1 --ce-chunk 128
python -u stitch_ergo.py --mode full --model-dir ergo-48b-dense-v2.1 --ce-chunk 128 --max-steps 100
```
Runs the 3-gate safety check (`scout` first, checking Step-1 per-group gradients so no frozen norm or rogue tensor hijacks clipping), then trains LoRA (`r=16`) + residual gates.

### 6. Evaluate the stitched checkpoint and test surgical outlier repair
```bash
python -u eval_v2_1_stitched.py --ckpt-dir stitching_v2_1_ckpt_100 --out-txt eval_v2_1_stitched_results.txt
python -u surgical_distill_layer.py --layer 47 --loss-type rel_token_mse --eval-swap
```
The first command measures held-out CE (`~4.67`) and generation diversity; the second proves that fixing `L47`'s `relu²` outlier spikes improves full-model CE by only `-0.0020`, pointing away from dense blocks.
