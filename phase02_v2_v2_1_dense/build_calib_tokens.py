import os
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

# Strictly CPU only
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TOKENIZER_DIR = os.path.join(
    os.path.dirname(SCRIPT_DIR), "ergo-dfd-experiments", "repo_scripts"
)
OUT_PATH = os.path.join(SCRIPT_DIR, "calib_tokens.pt")

SEQ_LEN = 512
# Target: 384 sequences of 512 tokens = 196,608 tokens (imatrix-style mix)
N_EDU = 96       # 25.0%
N_CHAT = 77      # 20.1%
N_ES = 46        # 12.0%
N_FR = 11        #  2.9%
N_DE = 10        #  2.6%
N_ZH = 10        #  2.6%  (ES+FR+DE+ZH = 77 = 20.1%)
N_CODE = 77      # 20.1%
N_MATH = 38      #  9.9%
N_FICTION = 19   #  4.9%
TOTAL_SEQS = N_EDU + N_CHAT + N_ES + N_FR + N_DE + N_ZH + N_CODE + N_MATH + N_FICTION
assert TOTAL_SEQS == 384


def collect_packed_chunks(stream_iter, text_fn, tokenizer, n_chunks: int, seq_len: int, label: str):
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    chunks = []
    buf = []
    for row in stream_iter:
        text = text_fn(row)
        if not text or len(text) < 50:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        # Strip any accidental pad tokens from raw text tokenization if pad_id ever appears
        if pad_id is not None:
            ids = [t for t in ids if t != pad_id]
            if not ids:
                continue
        buf.extend(ids)
        if eos_id is not None and eos_id != pad_id:
            buf.append(eos_id)
        while len(buf) >= seq_len and len(chunks) < n_chunks:
            chunks.append(buf[:seq_len])
            buf = buf[seq_len:]
        if len(chunks) >= n_chunks:
            break
    assert len(chunks) == n_chunks, f"[{label}] Only collected {len(chunks)}/{n_chunks} chunks!"
    print(f"[{label}] Collected {len(chunks)} seqs x {seq_len} ({len(chunks) * seq_len:,} tokens).", flush=True)
    return chunks


def open_first_working_stream(candidates, category: str):
    last_err = None
    for name, kwargs, fn in candidates:
        try:
            print(f"[{category}] Trying {name} ({kwargs.get('name', kwargs.get('data_dir', 'default'))})...", flush=True)
            ds = load_dataset(name, **kwargs)
            it = iter(ds)
            first = next(it)
            if fn(first):
                def _gen(first_row=first, rest=it):
                    yield first_row
                    yield from rest
                print(f"[{category}] Using: {name}", flush=True)
                return _gen(), fn, name
        except Exception as e:
            print(f"  Skipping {name}: {e}", flush=True)
            last_err = e
    raise RuntimeError(f"[{category}] All candidates failed. Last error: {last_err}")


def make_chat_formatter(tokenizer):
    has_template = bool(getattr(tokenizer, "chat_template", None))
    print(f"[chat] tokenizer.chat_template present: {has_template}", flush=True)

    def _fmt(row):
        msgs = row.get("messages") or []
        if not msgs:
            return ""
        if has_template:
            try:
                return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            except Exception:
                pass
        parts = []
        for m in msgs:
            role = m.get("role", "user").capitalize()
            content = m.get("content", "")
            if content:
                parts.append(f"{role}: {content}")
        return "\n".join(parts)

    return _fmt


def main():
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    pad_id = tokenizer.pad_token_id
    print(f"Tokenizer: {type(tokenizer).__name__} | vocab={tokenizer.vocab_size} | eos={tokenizer.eos_token_id} | pad={pad_id}", flush=True)

    summary = []

    # 1. 96 seqs (25%) - English edu/tech (skip first 200 docs)
    edu_ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    edu_iter = iter(edu_ds)
    for _ in range(200):
        next(edu_iter)
    edu_chunks = collect_packed_chunks(edu_iter, lambda r: r.get("text", ""), tokenizer, N_EDU, SEQ_LEN, "edu:fineweb-edu")
    summary.append(("English edu/tech", "HuggingFaceFW/fineweb-edu (sample-10BT)", len(edu_chunks)))

    # 2. 77 seqs (20%) - Chat & instructions
    chat_fmt = make_chat_formatter(tokenizer)
    chat_ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    chat_chunks = collect_packed_chunks(iter(chat_ds), chat_fmt, tokenizer, N_CHAT, SEQ_LEN, "chat:ultrachat_200k")
    summary.append(("Chat & instructions", "HuggingFaceH4/ultrachat_200k (train_sft)", len(chat_chunks)))

    # 3a. 46 seqs (12%) - Spanish
    es_iter, es_fn, es_src = open_first_working_stream(
        [
            ("HuggingFaceFW/fineweb-2", {"name": "spa_Latn", "split": "train", "streaming": True}, lambda r: r.get("text", "")),
            ("wikimedia/wikipedia", {"name": "20231101.es", "split": "train", "streaming": True}, lambda r: r.get("text", "")),
        ],
        "multilingual:es",
    )
    es_chunks = collect_packed_chunks(es_iter, es_fn, tokenizer, N_ES, SEQ_LEN, f"es:{es_src}")
    summary.append(("Multilingual (ES)", es_src, len(es_chunks)))

    # 3b. 31 seqs (8%) - French (11), German (10), Chinese (10)
    fr_iter, fr_fn, fr_src = open_first_working_stream(
        [
            ("HuggingFaceFW/fineweb-2", {"name": "fra_Latn", "split": "train", "streaming": True}, lambda r: r.get("text", "")),
            ("wikimedia/wikipedia", {"name": "20231101.fr", "split": "train", "streaming": True}, lambda r: r.get("text", "")),
        ],
        "multilingual:fr",
    )
    fr_chunks = collect_packed_chunks(fr_iter, fr_fn, tokenizer, N_FR, SEQ_LEN, f"fr:{fr_src}")

    de_iter, de_fn, de_src = open_first_working_stream(
        [
            ("HuggingFaceFW/fineweb-2", {"name": "deu_Latn", "split": "train", "streaming": True}, lambda r: r.get("text", "")),
            ("wikimedia/wikipedia", {"name": "20231101.de", "split": "train", "streaming": True}, lambda r: r.get("text", "")),
        ],
        "multilingual:de",
    )
    de_chunks = collect_packed_chunks(de_iter, de_fn, tokenizer, N_DE, SEQ_LEN, f"de:{de_src}")

    zh_iter, zh_fn, zh_src = open_first_working_stream(
        [
            ("HuggingFaceFW/fineweb-2", {"name": "cmn_Hani", "split": "train", "streaming": True}, lambda r: r.get("text", "")),
            ("wikimedia/wikipedia", {"name": "20231101.zh", "split": "train", "streaming": True}, lambda r: r.get("text", "")),
        ],
        "multilingual:zh",
    )
    zh_chunks = collect_packed_chunks(zh_iter, zh_fn, tokenizer, N_ZH, SEQ_LEN, f"zh:{zh_src}")
    summary.append(("Multilingual (FR/DE/ZH)", f"{fr_src} ({N_FR}/{N_DE}/{N_ZH})", len(fr_chunks) + len(de_chunks) + len(zh_chunks)))

    # 4. 77 seqs (20%) - Code
    code_ds = load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True)
    code_chunks = collect_packed_chunks(iter(code_ds), lambda r: r.get("content", ""), tokenizer, N_CODE, SEQ_LEN, "code:codeparrot-clean")
    summary.append(("Code & structured", "codeparrot/codeparrot-clean", len(code_chunks)))

    # 5. 38 seqs (10%) - Math & reasoning
    math_ds = load_dataset("open-web-math/open-web-math", split="train", streaming=True)
    math_chunks = collect_packed_chunks(iter(math_ds), lambda r: r.get("text", ""), tokenizer, N_MATH, SEQ_LEN, "math:open-web-math")
    summary.append(("Math & reasoning", "open-web-math/open-web-math", len(math_chunks)))

    # 6. 19 seqs (5%) - Fiction & narrative (open, no gating)
    fic_iter, fic_fn, fic_src = open_first_working_stream(
        [
            ("emozilla/pg19", {"split": "train", "streaming": True}, lambda r: r.get("text", "")),
            ("sedthh/gutenberg_english", {"split": "train", "streaming": True}, lambda r: r.get("TEXT", "") or r.get("text", "")),
            ("roneneldan/TinyStories", {"split": "train", "streaming": True}, lambda r: r.get("text", "")),
        ],
        "fiction",
    )
    fic_chunks = collect_packed_chunks(fic_iter, fic_fn, tokenizer, N_FICTION, SEQ_LEN, f"fiction:{fic_src}")
    summary.append(("Fiction & narrative", fic_src, len(fic_chunks)))

    all_chunks = (
        edu_chunks
        + chat_chunks
        + es_chunks
        + fr_chunks
        + de_chunks
        + zh_chunks
        + code_chunks
        + math_chunks
        + fic_chunks
    )
    assert len(all_chunks) == 384, f"Expected 384 chunks, got {len(all_chunks)}"

    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(len(all_chunks), generator=g).tolist()
    shuffled = [all_chunks[i] for i in perm]

    tensor = torch.tensor(shuffled, dtype=torch.int32)
    assert tensor.shape == (384, 512), f"Unexpected shape: {tensor.shape}"
    pad_count = int((tensor == pad_id).sum().item()) if pad_id is not None else 0
    assert pad_count == 0, f"Found {pad_count} pad tokens!"

    torch.save(tensor, OUT_PATH)
    size_mb = os.path.getsize(OUT_PATH) / (1024 * 1024)
    print(f"\nSaved {OUT_PATH}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}, pad_tokens={pad_count}, size={size_mb:.2f} MB")
    assert size_mb < 2.0, f"File size {size_mb:.2f} MB >= 2 MB!"

    print("\nCategory summary:")
    for cat, src, cnt in summary:
        print(f"  - {cat:24s}: {cnt:3d} seqs ({100.0 * cnt / 384:4.1f}%) | {src}")


if __name__ == "__main__":
    main()
