"""
Quick Diagnostic Test (#2): Does `Ergo-158B-SlimMoE-v4` (`heal_v4_full_ckpt_120`) perform
better in its native reasoning mode (`enable_thinking=True`, `<ctrl1>...<ctrl2>`) vs
`enable_thinking=False` on the exact prompts where non-thinking struggled?

Runs in ~6-8 min total (0 training, read-only inference on `ckpt_120`) and saves results
to `v4_prep/test_v4_thinking_results.md`.
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch
from safetensors.torch import load_file as load_safetensors
from transformers import AutoTokenizer

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V4_PREP_DIR)
MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-158b-slim-moe-v4")
DEFAULT_CKPT_DIR = os.path.join(V4_PREP_DIR, "heal_v4_full_ckpt_120")
DEFAULT_OUT_MD = os.path.join(V4_PREP_DIR, "test_v4_thinking_results.md")

sys.path.insert(0, V4_PREP_DIR)
from ergo_v4_modules import Int8Linear, load_ergo_v4_model

PROMPTS = [
    (
        "Math — Train Word Problem",
        "A train leaves Station A at 9:00 AM traveling at 80 km/h. Another train leaves Station B (300 km away) "
        "at 10:00 AM traveling toward Station A at 100 km/h. At what time do they meet? Show your work step by step.",
        320,
    ),
    (
        "Español — Ciencia (Cielo Azul)",
        "Explica brevemente por qué el cielo es azul y por qué al atardecer se vuelve rojizo.",
        260,
    ),
    (
        "English — Process vs Thread",
        "Explain the difference between a process and a thread in operating systems in 3 concise bullet points.",
        260,
    ),
    (
        "Python — Longest Palindrome",
        "Write a clean Python function to find the longest palindromic substring in a string, with type hints.",
        320,
    ),
]


def trigram_diversity(token_ids: list[int]) -> float:
    if len(token_ids) < 6:
        return 0.0
    tris = [tuple(token_ids[i : i + 3]) for i in range(len(token_ids) - 2)]
    return len(set(tris)) / len(tris)


def parse_args():
    p = argparse.ArgumentParser(description="Test native enable_thinking=True on Ergo-158B-SlimMoE-v4.")
    p.add_argument("--ckpt-dir", type=str, default=DEFAULT_CKPT_DIR)
    p.add_argument("--out-md", type=str, default=DEFAULT_OUT_MD)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.05)
    p.add_argument("--max-prompts", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=0, help="Override max_new_tokens if > 0")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    t0 = time.time()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    if not getattr(tokenizer, "chat_template", None):
        with open(os.path.join(MODEL_DIR, "chat_template.jinja"), "r", encoding="utf-8") as f:
            tokenizer.chat_template = f.read()

    model, _ = load_ergo_v4_model(MODEL_DIR, device=device, int8_skeleton=True, cpu_embed=True, verbose=True)

    with open(os.path.join(args.ckpt_dir, "heal_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    r, alpha = int(meta["lora_r"]), float(meta["lora_alpha"])
    l0 = model.model.layers[0]
    for ap in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.down_proj"):
        l0.get_submodule(ap).enable_lora(r=r, alpha=alpha)
    for l in range(1, len(model.model.layers)):
        ly = model.model.layers[l]
        for ap in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.shared_experts.down_proj"):
            ly.get_submodule(ap).enable_lora(r=r, alpha=alpha)

    sd = load_safetensors(os.path.join(args.ckpt_dir, "v4_healed_params.safetensors"), device="cpu")
    p_map = dict(model.named_parameters())
    for k, v in sd.items():
        p_map[k].data.copy_(v.to(device=p_map[k].device, dtype=p_map[k].dtype))
    del sd
    model.eval()
    model.generation_config.max_new_tokens = None

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ctrl2_id = tokenizer.convert_tokens_to_ids("<ctrl2>")
    eos_id = tokenizer.eos_token_id

    md = [
        "# Native Thinking Test (`enable_thinking=True`) — `Ergo-158B-SlimMoE-v4`",
        "",
        f"- **Checkpoint:** `{args.ckpt_dir}` (`r={r}, alpha={alpha}`)",
        f"- **Sampling:** `temp={args.temperature}`, `top_p={args.top_p}`, `repetition_penalty={args.repetition_penalty}`, `seed={args.seed}`",
        f"- **Mode:** `apply_chat_template(..., add_generation_prompt=True, enable_thinking=True)` (native `<ctrl1>...<ctrl2>` reasoning)",
        "",
    ]

    selected_prompts = PROMPTS[: max(1, args.max_prompts)]
    for label, prompt, default_max_tok in selected_prompts:
        max_tok = args.max_new_tokens if args.max_new_tokens > 0 else default_max_tok
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        inp = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to(device)
        t_g = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                **inp,
                max_new_tokens=max_tok,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                pad_token_id=pad_id,
                use_cache=True,
            )
        dt = time.perf_counter() - t_g
        new_ids = gen[0][inp["input_ids"].shape[1]:].tolist()
        tps = len(new_ids) / max(dt, 1e-6)
        div = trigram_diversity(new_ids)
        closed_think = (ctrl2_id in new_ids) if (ctrl2_id is not None and ctrl2_id >= 0) else False
        ctrl2_pos = new_ids.index(ctrl2_id) if closed_think else -1
        hit_eos = (eos_id in new_ids) if (eos_id is not None and eos_id >= 0) else False
        raw_text = tokenizer.decode(new_ids, skip_special_tokens=False).strip()

        print(
            f"\n[{label} | {len(new_ids)} tok in {dt:.1f}s ({tps:.2f} tok/s) | "
            f"closed_<ctrl2>={closed_think} (pos={ctrl2_pos}) | eos={hit_eos} | div={div:.2f}]",
            flush=True,
        )
        print(raw_text, flush=True)

        md.extend([
            f"## {label} (`{len(new_ids)} tok`, `{tps:.2f} tok/s`, `closed_<ctrl2>={closed_think}` pos `{ctrl2_pos}`, `eos={hit_eos}`, `div={div:.2f}`)",
            f"**Prompt:** {prompt}",
            "",
            "```text",
            raw_text,
            "```",
            "",
        ])
        del inp, gen

    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    md.append(f"---\n*Total runtime: `{(time.time()-t0)/60:.1f} min` | Peak VRAM: `{peak_gb:.2f} GiB`*")
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"\nSaved -> {args.out_md} ({(time.time()-t0)/60:.1f} min, peak {peak_gb:.2f} GiB)", flush=True)


if __name__ == "__main__":
    main()
