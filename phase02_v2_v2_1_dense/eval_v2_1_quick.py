"""
Quick GPU Evaluation for Assembled Ergo-48B-Dense-v2.1 (Step 0, Zero Stitching).
Saves full report to `v2_1_prep/assembly/eval_v2_1_quick_results.txt`.
"""

import math
import os
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ASSEMBLY_DIR = os.path.dirname(os.path.abspath(__file__))
V2_1_PREP_DIR = os.path.dirname(ASSEMBLY_DIR)
WORKSPACE_DIR = os.path.dirname(V2_1_PREP_DIR)
MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-48b-dense-v2.1")
OUT_TXT = os.path.join(ASSEMBLY_DIR, "eval_v2_1_quick_results.txt")

SEQ_LEN = 512
N_EN_HELD_OUT = 8
N_ES_HELD_OUT = 8
SKIP_DOCS = 2000

PROMPTS = [
    (
        "Spanish",
        "Explica brevemente por qué el cielo es azul y por qué al atardecer se vuelve rojizo.",
    ),
    (
        "English",
        "Explain the difference between a process and a thread in operating systems in 3 concise bullet points.",
    ),
    (
        "Code (Python)",
        "Write a clean Python function to find the longest palindromic substring in a string, with type hints.",
    ),
]


def collect_held_out(tokenizer, dataset_name: str, subset: str, n_seqs: int, skip_docs: int):
    ds = load_dataset(dataset_name, name=subset, split="train", streaming=True)
    it = iter(ds)
    for _ in range(skip_docs):
        next(it)
    eos_id = tokenizer.eos_token_id
    chunks = []
    buf = []
    for row in it:
        text = row.get("text", "")
        if not text or len(text) < 100:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        if eos_id is not None:
            buf.append(eos_id)
        while len(buf) >= SEQ_LEN and len(chunks) < n_seqs:
            chunks.append(torch.tensor([buf[:SEQ_LEN]], dtype=torch.long))
            buf = buf[SEQ_LEN:]
        if len(chunks) >= n_seqs:
            break
    return chunks


@torch.no_grad()
def eval_ce_loss(model, samples, device):
    total_nll = 0.0
    total_tokens = 0
    for ids in samples:
        input_ids = ids.to(device)
        out = model(input_ids=input_ids, labels=input_ids, use_cache=False)
        n_pred = input_ids.shape[1] - 1
        total_nll += out.loss.float().item() * n_pred
        total_tokens += n_pred
        del input_ids, out
    mean_loss = total_nll / total_tokens
    ppl = math.exp(mean_loss) if mean_loss < 80.0 else float("inf")
    return mean_loss, ppl, total_tokens


@torch.no_grad()
def run_generations(model, tokenizer, device):
    model.config.use_cache = True
    if not getattr(tokenizer, "chat_template", None):
        jinja_path = os.path.join(MODEL_DIR, "chat_template.jinja")
        if os.path.exists(jinja_path):
            with open(jinja_path, "r", encoding="utf-8") as f:
                tokenizer.chat_template = f.read()

    results = []
    for label, prompt in PROMPTS:
        formatted_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(formatted_prompt, return_tensors="pt", add_special_tokens=False).to(device)
        t0 = time.time()
        out_ids = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=True,
            temperature=0.2,
            top_p=0.95,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        )
        dt = time.time() - t0
        gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        tok_s = len(gen_ids) / max(dt, 1e-6)
        results.append((label, prompt, gen_text, len(gen_ids), dt, tok_s))
        del inputs, out_ids
    return results


def main():
    assert torch.cuda.is_available(), "CUDA/ROCm GPU required for eval_v2_1_quick.py"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"Device: {props.name} | Total VRAM: {props.total_memory / 1e9:.2f} GB")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    print("Collecting held-out eval sequences (8 EN + 8 ES, seq_len=512, skip=2000)...")
    en_samples = collect_held_out(tokenizer, "HuggingFaceFW/fineweb-edu", "sample-10BT", N_EN_HELD_OUT, SKIP_DOCS)
    es_samples = collect_held_out(tokenizer, "HuggingFaceFW/fineweb-2", "spa_Latn", N_ES_HELD_OUT, SKIP_DOCS)

    torch.cuda.reset_peak_memory_stats(device)
    t_load = time.time()
    print(f"Loading {MODEL_DIR} in native bfloat16 (trust_remote_code=True)...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        trust_remote_code=True,
    )
    model.eval()
    load_dt = time.time() - t_load
    mem_gb = torch.cuda.memory_allocated(device) / 1e9
    print(f"Model loaded in {load_dt:.1f}s | VRAM allocated: {mem_gb:.2f} GB")

    en_loss, en_ppl, en_tok = eval_ce_loss(model, en_samples, device)
    es_loss, es_ppl, es_tok = eval_ce_loss(model, es_samples, device)
    all_loss = (en_loss * en_tok + es_loss * es_tok) / (en_tok + es_tok)
    all_ppl = math.exp(all_loss) if all_loss < 80.0 else float("inf")

    gen_results = run_generations(model, tokenizer, device)
    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9

    lines = [
        "=== Ergo-48B-Dense-v2.1 Quick Evaluation (Step 0, Zero Stitching) ===",
        f"Model: {MODEL_DIR}",
        f"Device: {props.name} | Load time: {load_dt:.1f}s | VRAM allocated: {mem_gb:.2f} GB | Peak VRAM: {peak_gb:.2f} GB",
        "",
        "--- Held-Out Cross-Entropy Loss (16 x 512 tokens, disjoint from calib_tokens.pt) ---",
        f"English (8 seqs, {en_tok} pred tokens): CE Loss = {en_loss:.4f} | PPL = {en_ppl:.2f}",
        f"Spanish (8 seqs, {es_tok} pred tokens): CE Loss = {es_loss:.4f} | PPL = {es_ppl:.2f}",
        f"Combined (16 seqs, {en_tok + es_tok} pred tokens): CE Loss = {all_loss:.4f} | PPL = {all_ppl:.2f}",
        "(Ref skeleton alpha=0.0 transposed: EN=9.4384, ES=11.1774, Combined=10.3079)",
        "",
        "--- Generation Tests (chat template, max_new_tokens=300, temperature=0.2) ---",
    ]
    for label, prompt, gen_text, n_tok, dt, tok_s in gen_results:
        lines.extend([
            f"\n[{label}] ({n_tok} tokens in {dt:.1f}s, {tok_s:.2f} tok/s)",
            f"Prompt: {prompt}",
            "Output:",
            gen_text.strip(),
            "-" * 72,
        ])

    report = "\n".join(lines) + "\n"
    print("\n" + report)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Saved results to {OUT_TXT}")


if __name__ == "__main__":
    main()
