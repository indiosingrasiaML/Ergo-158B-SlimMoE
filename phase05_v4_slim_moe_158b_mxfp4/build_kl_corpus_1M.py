"""
Build a fresh 1,048,576-token (`2048 x 512`, int32, pad=0) multi-domain corpus in CPU
for capturing exact 1.1T Teacher Top-64 Logits + logsumexp during the `v4` streaming build.

Strictly disjoint from `calib_tokens.pt`, `live_canary_tokens.pt`, and `v3` healing streams:
  - 35% (717 seqs): HuggingFaceFW/fineweb-edu (sample-10BT, skip=12000)
  - 15% (307 seqs): HuggingFaceFW/fineweb-2 (spa_Latn, skip=12000)
  - 20% (410 seqs): HuggingFaceH4/ultrachat_200k (train_sft, skip=6000, chat_template.jinja)
  - 15% (307 seqs): codeparrot/codeparrot-clean (skip=5000)
  - 10% (205 seqs): open-web-math/open-web-math (skip=2000)
  -  5% (102 seqs): openai/gsm8k (main, train split ONLY — zero test leakage, Ergo chat Q&A)

Total: 2048 sequences x 512 tokens = 1,048,576 tokens (`~4.0 MB` on disk).
"""

import json
import os
import random
import time

import torch
from datasets import load_dataset
from transformers import AutoTokenizer

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V4_PREP_DIR)
TOKENIZER_DIR = os.path.join(WORKSPACE_DIR, "ergo-48b-slim-moe-v3")
OUT_PT = os.path.join(V4_PREP_DIR, "kl_corpus_tokens_1M.pt")
OUT_META = os.path.join(V4_PREP_DIR, "kl_corpus_tokens_1M_meta.json")

SEQ_LEN = 512
SEED = 1337


def pack_stream(text_iter, tokenizer, n_seqs: int, add_eos: bool = True) -> list[list[int]]:
    eos_id = tokenizer.eos_token_id
    seqs, buf = [], []
    for text in text_iter:
        if not text or len(text) < 40:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        if add_eos and eos_id is not None and buf[-1] != eos_id:
            buf.append(eos_id)
        while len(buf) >= SEQ_LEN and len(seqs) < n_seqs:
            seqs.append(buf[:SEQ_LEN])
            buf = buf[SEQ_LEN:]
        if len(seqs) >= n_seqs:
            break
    assert len(seqs) == n_seqs, f"Expected {n_seqs} seqs, got {len(seqs)}"
    return seqs


def stream_text_field(ds_name: str, subset: str | None, split: str, field: str, skip: int):
    ds = load_dataset(ds_name, name=subset, split=split, streaming=True) if subset else load_dataset(ds_name, split=split, streaming=True)
    it = iter(ds)
    for _ in range(skip):
        next(it)
    for row in it:
        yield row.get(field, "")


def stream_ultrachat(tokenizer, skip: int):
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    it = iter(ds)
    for _ in range(skip):
        next(it)
    for row in it:
        msgs = row.get("messages") or []
        if not msgs:
            continue
        try:
            yield tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        except Exception:
            continue


def stream_gsm8k_train(tokenizer):
    ds = load_dataset("openai/gsm8k", name="main", split="train", streaming=True)
    for row in ds:
        q = (row.get("question") or "").strip()
        a = (row.get("answer") or "").strip()
        if not q or not a:
            continue
        msgs = [
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]
        try:
            yield tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        except Exception:
            yield f"Question: {q}\nAnswer: {a}"


def main():
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    if not getattr(tokenizer, "chat_template", None):
        jp = os.path.join(TOKENIZER_DIR, "chat_template.jinja")
        if os.path.exists(jp):
            with open(jp, "r", encoding="utf-8") as f:
                tokenizer.chat_template = f.read()

    plan = [
        ("fineweb_edu_en", 717, lambda: stream_text_field("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 12000), True),
        ("fineweb2_es",    307, lambda: stream_text_field("HuggingFaceFW/fineweb-2", "spa_Latn", "train", "text", 12000), True),
        ("ultrachat",      410, lambda: stream_ultrachat(tokenizer, 6000), False),
        ("codeparrot",     307, lambda: stream_text_field("codeparrot/codeparrot-clean", None, "train", "content", 5000), True),
        ("open_web_math",  205, lambda: stream_text_field("open-web-math/open-web-math", None, "train", "text", 2000), True),
        ("gsm8k_train",    102, lambda: stream_gsm8k_train(tokenizer), False),
    ]

    all_seqs, all_domains = [], []
    counts = {}
    for name, n_target, gen_fn, add_eos in plan:
        tc = time.time()
        print(f"Collecting {n_target:4d} seqs from {name}...", flush=True)
        seqs = pack_stream(gen_fn(), tokenizer, n_target, add_eos=add_eos)
        all_seqs.extend(seqs)
        all_domains.extend([name] * len(seqs))
        counts[name] = len(seqs)
        print(f"  -> {name}: {len(seqs)} seqs ({len(seqs)*SEQ_LEN:,} tok) in {time.time()-tc:.1f}s", flush=True)

    # Shuffle deterministically
    rng = random.Random(SEED)
    order = list(range(len(all_seqs)))
    rng.shuffle(order)
    all_seqs = [all_seqs[i] for i in order]
    all_domains = [all_domains[i] for i in order]

    tensor = torch.tensor(all_seqs, dtype=torch.int32)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    pad_count = int((tensor == pad_id).sum().item())
    assert tensor.shape == (2048, 512), f"Unexpected shape {tensor.shape}"
    assert pad_count == 0, f"Found {pad_count} pad tokens!"

    os.makedirs(V4_PREP_DIR, exist_ok=True)
    torch.save(tensor, OUT_PT)
    meta = {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "total_tokens": int(tensor.numel()),
        "pad_tokens": pad_count,
        "seed": SEED,
        "counts": counts,
        "domains": all_domains,
    }
    with open(OUT_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    mb = os.path.getsize(OUT_PT) / (1024 ** 2)
    print(f"\nSaved {OUT_PT} ({mb:.2f} MB) | shape={tuple(tensor.shape)} | pad_tokens={pad_count} | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
