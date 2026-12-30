# Phase 1 — Auditing the Community Data-Free Dense Model (v1)

## Goal & Approach

Before building a custom compression pipeline from scratch, the starting point was testing the existing community attempt ([`qwerteleven11/Ergo-1.1T-DFD-37B-Unstitched`](https://huggingface.co/qwerteleven11/Ergo-1.1T-DFD-37B-Unstitched)) natively in BF16 on a local workstation (an AMD Strix Halo APU with `99.74 GiB` / `107.09 GB` unified GPU memory).

The original author had tried to distill Amazon's 1.1T MoE model into a single dense MLP per layer using Gaussian noise ("data-free distillation") and ran into a stubborn cross-entropy floor around `7.4–7.8` when stitching it back together in 4-bit. Phase 1 tested two straightforward hypotheses in full BF16:

1. **Gain mismatch ($\alpha$):** Each layer's routed MLP branch might simply be scaled wrong relative to the shared expert (off by a factor of $\sqrt{8}$ from Top-8 routing).
2. **Precision / VRAM bottleneck:** Native BF16 LoRA stitching (without 4-bit quantization noise) might break through the `7.4` ceiling.

## What Actually Happened

- **First surprise — the model was not 37B:** Inspecting the weights showed `48.32B` real parameters, a fused `qkv_proj`, no `gate_proj`, and `out_norm` stored as a raw parameter.
- **The alpha sweep confirmed a scaling issue, plus something more fundamental:**
  - At the default $\alpha = \sqrt{8} \approx 2.828$, cross-entropy was `23.94` (worse than random).
  - Dropping $\alpha$ to `0.05` brought it down to **`15.90`**.
  - The red flag: turning the distilled routed branch completely off ($\alpha = 0.0$, leaving only the teacher's supposedly untouched `shared_experts`) still gave **`21.77`** — far worse than random (`12.48` for a 262k vocab). Something was clearly broken inside the skeleton itself.
- **The first BF16 stitching run crashed at `seq_len=1024`:** With `101.5 GB` already occupied by the BF16 model, computing full `[1024, 262144]` logits in `lm_head` blew through the remaining `5.6 GB` during `MmBackward0`. That forced the creation of **Chunked Cross-Entropy (`chunk=128`)** over the frozen `lm_head` — a pattern carried through every later phase.
- **100 steps of BF16 stitching still hit the exact same wall:** Running 100 steps (`410k` tokens, `6h 53m`, peak `112.51 GB` in unified memory) dropped CE from `15.25` to **`7.7645` (`PPL = 2,356`)**, completely flat over the last 25 steps (`+0.00013` change) with gradient norms mysteriously pinned at `2036`.

That dead end turned out to be essential. It ruled out 4-bit quantization and VRAM as the primary blockers. Digging into `transformers.models.ergo` revealed **four architectural bugs** baked into v1's layer distillation:
1. Using `SiLU` instead of Ergo's actual `ReLU²` activation.
2. Leaving out `F.rms_norm` inside `ErgoExpertNorm` (the teacher normalizes each expert's output before combining).
3. Distilling layers independently on isotropic Gaussian noise instead of propagating real hidden states layer by layer.
4. Loading square `8192×8192` `shared_up_proj` and `shared_down_proj` weights without transposing them (explaining why $\alpha = 0.0$ scored `21.77`).

## Files in This Folder

- `eval_alpha_sweep.py` — Runs a BF16 forward pass over 64 `fineweb-edu` samples sweeping the routed branch scaling factor $\alpha \in [0, 2.8284]$.
- `run_short_stitching.py` — Runs 100 steps of native BF16 LoRA (`r=16`, Adafactor, Chunked CE `128`) on the v1 model from $\alpha = 0.05$.

## Command Walkthrough

> **Note on paths:** These scripts expect the v1 community checkpoint to be downloaded locally and use relative workspace paths. Check the path constants at the top of each file before running standalone.

### 1. Measure the gain mismatch across $\alpha$ values
```bash
python -u eval_alpha_sweep.py
```
Loads the v1 dense model in BF16 (`~101 GB` VRAM), runs 64 validation sequences from `fineweb-edu`, and prints cross-entropy for each $\alpha$ value (`2.8284`, `1.0`, `0.5`, `0.1`, `0.05`, `0.0`). Takes roughly 20 minutes on Strix Halo and writes `results_alpha_sweep.csv` and `results_alpha_sweep.md`.

### 2. Run 100 steps of native BF16 stitching with Chunked CE
```bash
python -u run_short_stitching.py
```
Attaches FP32 LoRA (`r=16`) across attention and MLP projections, sets initial $\alpha = 0.05$, and trains for 100 steps (`seq_len=512`, `grad_accum=8`, `ce_chunk=128`) with Adafactor. Logs per-step loss, perplexity, and gradient norm to `results_short_stitching.csv` and saves `stitching_ckpt_100/`. Takes ~6.9 hours and confirms the flat plateau at `7.76`.
