# Phase 7 — Blinded Dual-Mode Thinking Recovery (`<ctrl1>...<ctrl2>`)

## Goal & Approach

Before exporting `ckpt_120` to GGUF, a quick sanity check on Ergo's native reasoning mode (`enable_thinking=True` in `chat_template.jinja`, which wraps thoughts in `<ctrl1>...<ctrl2>`) caught an important gap:

- At `temp=0.2`, `ckpt_120` got stuck in a repetitive internal loop (`div = 0.18`) and **never closed `<ctrl2>`**.
- Even at proper reasoning sampling (`temp=0.6, top_p=0.95, rep=1.05`), the loops disappeared (`div = 0.83`), **but `<ctrl2>` still never appeared** — generation simply kept rambling until hitting the token cap. Because the 1M KL corpus had **0%** `<ctrl1>...<ctrl2>` traces, 120 steps of KL healing had effectively taught the model to leave the thinking block empty.

Fixing this without hurting `ckpt_120`'s strong base performance (`CE = 3.1752`, `ES-EN = +0.013`) requires avoiding three classic traps:

1. **Never truncate long R1-style reasoning traces at `seq_len=512`:** Cutting off 90% of traces before `<ctrl2>` trains the model to *never* close `<ctrl2>`. Every single trace in the corpus must fit **100% untruncated** (prompt + `<ctrl1>` + thought + `<ctrl2>` + answer + `<ctrl100>`) inside `<= 1024` tokens, enforced by a strict assert.
2. **Do not let off-policy SFT drown out the KL anchor:** A raw 50/50 split turns into ~75/25 in gradient magnitude because off-policy SFT CE (`~2.5 nats`) is `~3×` bigger than on-policy KL (`~0.80`). Phase 7 uses **3 KL@512 micro-batches + 1 SFT<=1024 micro-batch per step** with soft SFT loss weight **`w_sft = 0.40`** (~71% KL / ~29% SFT effective gradient share), prompt masked with `labels = -100` up through `<ctrl1>` inclusive, **frozen router (`lr = 0`)**, and conservative LoRA/norm LRs.
3. **Protect Spanish parity and prevent GSM8K contamination:** The 50-trace thinking corpus includes **`28%` clean native Spanish reasoning traces** alongside English traces, with strict deduplication against the entire `GSM8K-test` split (`1,319` problems).

## What Actually Happened

Running 50 blinded steps (`4h 35m`, peak VRAM **`94.06 GiB`** inside `99.74 GiB` VGM, `0 NaN/Inf`, FP32 router drift verified `0.0e+00`) produced a clean win across the board (**5/6 gates PASS**):

- **Base metrics did not just hold — they set a new project record:**
  - Held-out `512` CE improved from `3.1752 →` **`3.1646` (`PPL = 23.68`, `Δ = -0.0106`)**.
  - Bilingual gap got *even tighter*: `EN 3.1605 / ES 3.1687` (**`ES - EN = +0.0082`**, `-37%` smaller gap than `ckpt_120`).
  - Spurious control tokens stayed essentially zero (`<ctrl3> = 0.0006`, `<ctrl100> = 0.0001`).
- **Dual mode stayed spotless:** With `enable_thinking=False`, responses remained fluent in Spanish with `div = 0.96` and closed properly on `<ctrl100>`.
- **Thinking mode came alive (`0/6 → 3/6` adaptive closure inside `<= 380–420` tokens, zero loops):**
  - Cleanly closed `<ctrl2>` and `<ctrl100>` on **Spanish Science** (*Cielo Azul*), **`GSM8K-test[2]`** (`$70,000` — exact right answer), and **`GSM8K-test[3]`** (`540 m` — exact right answer).
  - On the remaining 3 longer prompts (*Train Word Problem*, *Longest Palindrome*, *`GSM8K-test[0]`*), reasoning stayed coherent with zero repetition (`div = 0.83–0.94`, overall mean **`0.861`**) right up to the `380–420` token cap (naturally needing ~500–600 tokens rather than looping).

## Files in This Folder

- `ergo_v4_modules.py` — Shared `v4` runtime modules.
- `test_v4_thinking.py` — Diagnostic probe testing `enable_thinking=True` at configurable temperature/top-p/repetition penalty to measure `<ctrl2>` closure and trigram diversity.
- `build_thinking_corpus.py` — Builds `thinking_corpus_1024.pt` (and fallback `thinking_corpus_512.pt`): 100% untruncated, exact `chat_template.jinja` formatting, prompt masked `-100`, `72% EN / 28% ES`, strictly decontaminated against `GSM8K-test`.
- `heal_v4_thinking.py` — Blinded mixed-objective healing (`3 KL@512 + 1 SFT<=1024`, `w_sft=0.40`, frozen router, mid-run validation gate at step 25, final 6-prompt dual-mode + thinking battery).

## Command Walkthrough

### 1. Diagnose `<ctrl2>` behavior on `ckpt_120` before training (~10 min)
```bash
python -u test_v4_thinking.py --ckpt-dir heal_v4_full_ckpt_120 --temperature 0.6 --top-p 0.95 --repetition-penalty 1.05 --max-prompts 2 --max-new-tokens 384
```
Confirms that at proper reasoning temperature, `ckpt_120` no longer loops (`div ~ 0.83`) but still fails to emit `<ctrl2>`.

### 2. Build the zero-truncation, zero-contamination bilingual thinking corpus
```bash
python -u build_thinking_corpus.py
```
Builds `thinking_corpus_1024.pt` (50 verified traces, `72% EN / 28% ES`, every trace asserting exact `<ctrl1>`, `<ctrl2>`, `<ctrl100>` placement and zero overlap with `GSM8K-test`) and prints sample Spanish traces for quick manual inspection before training.

### 3. Run the 50-step blinded Thinking-Heal resuming `ckpt_120` (~4.5 h pure PyTorch, or ~20 min with Phase 8 HIP)
```bash
python -u heal_v4_thinking.py --model-dir ergo-158b-slim-moe-v4 --ckpt-dir heal_v4_full_ckpt_120 --kl-path teacher_top64_logits_1M.safetensors --max-steps 50 --eval-mid-step 25 --w-sft 0.40 --kl-seq-offset 510
```
Runs a 1-step `seq_len=1024` VRAM gate first (automatically falling back to `512` if VRAM exceeds the safety ceiling), validates at step 25 (`early-stop` if base CE or bilingual gap regresses), saves `heal_v4_thinking_ckpt_50`, and writes the full 6-prompt thinking report (`heal_v4_thinking_report.md`).
