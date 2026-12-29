"""
Quick Evaluation & Generation Suite for `Ergo-48B-SlimMoE-v3` (Native `ErgoForCausalLM`, BF16).

Runs directly on GPU (native BF16, zero quantization, zero CPU offload):
  1. Loads `ergo-48b-slim-moe-v3/` via standard `AutoModelForCausalLM.from_pretrained` (no trust_remote_code needed!).
  2. Applies `patch_bmm_decode(model)` (22x faster single-token 8-expert decode on gfx1151, parity 2.7e-6).
  3. Held-out Step-0 CE Loss & Perplexity on the exact 8 EN + 8 ES sequences (`v3_prep/live_canary_tokens.pt`),
     compared directly against `v2.1` dense Step-0 (`5.84`), `v2.1` stitched (`4.72`), and `v1` plateau (`7.76`).
  4. Token-1 `<ctrl100>` (EOS=248) probability inspection under official `chat_template.jinja`.
  5. Generation tests (`max_new_tokens=300, temperature=0.2`) for:
       - Chat-templated prompts (Spanish, English, Python)
       - Plain completion prompts (English, Spanish)
     with live decode `tok/s` measurement.
  6. Saves full report to `v3_prep/eval_v3_quick_results.txt`.
"""

import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

V3_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V3_PREP_DIR)
DEFAULT_MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-48b-slim-moe-v3")
LIVE_CANARY_PATH = os.path.join(V3_PREP_DIR, "live_canary_tokens.pt")
DEFAULT_OUT_TXT = os.path.join(V3_PREP_DIR, "eval_v3_quick_results.txt")

sys.path.insert(0, V3_PREP_DIR)
from patch_bmm_decode import patch_bmm_decode

CHAT_PROMPTS = [
    ("Spanish", "Explica brevemente por qué el cielo es azul y por qué al atardecer se vuelve rojizo."),
    ("English", "Explain the difference between a process and a thread in operating systems in 3 concise bullet points."),
    ("Python", "Write a clean Python function to find the longest palindromic substring in a string, with type hints."),
]

PLAIN_PROMPTS = [
    ("Plain English", "The difference between a process and a thread in operating systems is that"),
    ("Plain Spanish", "El cielo se ve azul durante el día debido a un fenómeno físico llamado"),
]


@torch.no_grad()
def eval_ce_on_tokens(model, tokens_2d: torch.Tensor, device: torch.device) -> tuple[float, float]:
    total_nll, total_tok = 0.0, 0
    for i in range(tokens_2d.shape[0]):
        x = tokens_2d[i : i + 1].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, labels=x, use_cache=False)
        n_pred = x.shape[1] - 1
        total_nll += out.loss.float().item() * n_pred
        total_tok += n_pred
        del x, out
    ce = total_nll / total_tok
    ppl = math.exp(ce) if ce < 80.0 else float("inf")
    return ce, ppl


def trigram_diversity(token_ids: list[int]) -> float:
    if len(token_ids) < 6:
        return 0.0
    tris = [tuple(token_ids[i : i + 3]) for i in range(len(token_ids) - 2)]
    return len(set(tris)) / len(tris)


def main():
    parser = argparse.ArgumentParser(description="Quick BF16 evaluation & generation test for Ergo-48B-SlimMoE-v3.")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--out-txt", type=str, default=DEFAULT_OUT_TXT)
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--no-bmm-patch", action="store_true", help="Disable fast torch.bmm single-token decode patch")
    args = parser.parse_args()

    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    lines = []

    def log(msg: str = ""):
        print(msg, flush=True)
        lines.append(msg)

    log(f"=== Ergo-48B-SlimMoE-v3 Quick Eval | GPU: {props.name} ({props.total_memory/1e9:.2f} GB) ===")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    if not getattr(tokenizer, "chat_template", None):
        jp = os.path.join(args.model_dir, "chat_template.jinja")
        if os.path.exists(jp):
            with open(jp, "r", encoding="utf-8") as f:
                tokenizer.chat_template = f.read()

    t_load = time.time()
    torch.cuda.reset_peak_memory_stats(device)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )
    model.eval()
    n_patched = 0 if args.no_bmm_patch else patch_bmm_decode(model)
    log(
        f"Loaded native ErgoForCausalLM in {time.time()-t_load:.1f}s | "
        f"VRAM: {torch.cuda.memory_allocated(device)/1e9:.2f} GB | bmm_decode_patched={n_patched} layers"
    )

    # 1. Held-out CE Loss (8 EN + 8 ES)
    if os.path.exists(LIVE_CANARY_PATH):
        d = torch.load(LIVE_CANARY_PATH, map_location="cpu", weights_only=True)
        all_toks = d["tokens"].long()
        n_en = int(d["n_en"])
        en_ce, en_ppl = eval_ce_on_tokens(model, all_toks[:n_en], device)
        es_ce, es_ppl = eval_ce_on_tokens(model, all_toks[n_en:], device)
        comb_ce = 0.5 * (en_ce + es_ce)
        comb_ppl = math.exp(comb_ce)
        log("\n--- Held-Out Step-0 CE Loss (8 EN + 8 ES, seq_len=512) ---")
        log(f"  EN CE:       {en_ce:.4f} (PPL {en_ppl:.2f})")
        log(f"  ES CE:       {es_ce:.4f} (PPL {es_ppl:.2f})")
        log(f"  Combined CE: {comb_ce:.4f} (PPL {comb_ppl:.2f})")
        log("  References:  v1 plateau=7.76 | v2.1 dense Step-0=5.84 | v2.1 stitched-100=4.72")
        step0_json = os.path.join(V3_PREP_DIR, "step0_ce_results.json")
        if os.path.exists(step0_json):
            with open(step0_json, "r", encoding="utf-8") as f:
                s0 = json.load(f)
            if "Teacher_1.1T" in s0:
                t1 = s0["Teacher_1.1T"]
                log(f"  Teacher 1.1T: EN={t1['en_ce']:.4f} | ES={t1['es_ce']:.4f} | Comb={t1['comb_ce']:.4f} (Delta={comb_ce - t1['comb_ce']:+.4f})")

    # 2. Chat-template Token-1 <ctrl100> check + Generation
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    log(f"\n--- Chat Template Generations (max_new_tokens={args.max_new_tokens}, temp=0.2, eos={eos_id}) ---")
    for label, prompt in CHAT_PROMPTS:
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inp = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=inp["input_ids"], use_cache=False).logits[0, -1].float()
            probs = torch.softmax(logits, dim=-1)
            p_eos = float(probs[eos_id].item()) if eos_id is not None else 0.0
            top3 = probs.topk(3)
            top3_str = ", ".join(f"{tokenizer.decode([int(i)])!r}:{float(p):.3f}" for p, i in zip(top3.values, top3.indices))

        t_g = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                **inp,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.2,
                top_p=0.95,
                pad_token_id=pad_id,
                use_cache=True,
            )
        dt_g = time.perf_counter() - t_g
        new_ids = gen[0][inp["input_ids"].shape[1]:].tolist()
        tps = len(new_ids) / max(dt_g, 1e-6)
        div = trigram_diversity(new_ids)
        text = tokenizer.decode(new_ids, skip_special_tokens=False).strip()
        log(f"\n[{label} | tok1_eos={p_eos:.3f} | top3=({top3_str}) | {len(new_ids)} tok in {dt_g:.1f}s ({tps:.2f} tok/s) | trigram_div={div:.2f}]")
        log(f"PROMPT: {prompt}")
        log(f"OUTPUT:\n{text}")
        del inp, logits, probs, gen

    # 3. Plain Completion Prompts
    log("\n--- Plain Prompt Completions (max_new_tokens=150, temp=0.2) ---")
    for label, prompt in PLAIN_PROMPTS:
        inp = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
        t_g = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                **inp,
                max_new_tokens=150,
                do_sample=True,
                temperature=0.2,
                top_p=0.95,
                pad_token_id=pad_id,
                use_cache=True,
            )
        dt_g = time.perf_counter() - t_g
        new_ids = gen[0][inp["input_ids"].shape[1]:].tolist()
        tps = len(new_ids) / max(dt_g, 1e-6)
        div = trigram_diversity(new_ids)
        text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        log(f"\n[{label} | {len(new_ids)} tok in {dt_g:.1f}s ({tps:.2f} tok/s) | trigram_div={div:.2f}]")
        log(f"PROMPT: {prompt}")
        log(f"OUTPUT: {text}")
        del inp, gen

    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    log(f"\nPeak VRAM: {peak_gb:.2f} GB | Total eval time: {time.time()-t0:.1f}s")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_txt)), exist_ok=True)
    with open(args.out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved report -> {args.out_txt}", flush=True)


if __name__ == "__main__":
    main()
