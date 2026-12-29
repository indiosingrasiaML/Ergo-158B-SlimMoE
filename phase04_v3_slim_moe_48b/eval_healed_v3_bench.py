"""
Unified Post-Healing Qualitative + Benchmark Evaluation Suite for `Ergo-48B-SlimMoE-v3`.

Loads `ergo-48b-slim-moe-v3/` ONCE into GPU (native BF16), applies the selected healing
checkpoint (`slim_moe_healed_params.safetensors` + PEFT `merge_and_unload()` in-place,
0 extra disk), applies `patch_bmm_decode(model)` (~3.26 tok/s decode), and runs:
  1. Exact held-out CE Loss (8 EN + 8 ES canary vs Step-0 `5.2839` & Teacher `2.1751`).
  2. Qualitative generation suite (5 Chat prompts with `enable_thinking=False` + 2 Plain
     completions) -> written to `v3_prep/morning_samples.md`.
  3. Standard `lm-evaluation-harness` benchmarks in the SAME GPU session (no reload,
     no unsafe code execution):
       - Block A (loglikelihood, no chat template): `arc_challenge` (limit=100), `hellaswag` (limit=100)
       - Block B (math generation, chat template with `enable_thinking=False`): `gsm8k` (limit=50)
  4. Saves raw JSON to `v3_prep/eval_healed_lm_harness.json` and appends the summary
     benchmark table to `v3_prep/morning_samples.md`.

Usage:
  python -u v3_prep/eval_healed_v3_bench.py --ckpt-dir v3_prep/heal_full_ckpt_150
"""

import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch
import lm_eval
from lm_eval.models.huggingface import HFLM
from peft import PeftModel
from safetensors.torch import load_file as load_safetensors
from transformers import AutoModelForCausalLM, AutoTokenizer

V3_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V3_PREP_DIR)
DEFAULT_MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-48b-slim-moe-v3")
LIVE_CANARY_PATH = os.path.join(V3_PREP_DIR, "live_canary_tokens.pt")
STEP0_CE_JSON = os.path.join(V3_PREP_DIR, "step0_ce_results.json")

sys.path.insert(0, V3_PREP_DIR)
from patch_bmm_decode import patch_bmm_decode

CHAT_BATTERY = [
    ("Español — Ciencia", "Explica brevemente por qué el cielo es azul y por qué al atardecer se vuelve rojizo."),
    ("English — Systems", "Explain the difference between a process and a thread in operating systems in 3 concise bullet points."),
    ("Python — Algoritmo", "Write a clean Python function to find the longest palindromic substring in a string, with type hints."),
    (
        "Math — Word Problem",
        "A train leaves Station A at 9:00 AM traveling at 80 km/h. Another train leaves Station B (300 km away) "
        "at 10:00 AM traveling toward Station A at 100 km/h. At what time do they meet? Show your work step by step.",
    ),
    (
        "Español — Arquitectura MoE",
        "Dame 3 razones técnicas concisas por las que una arquitectura Mixture-of-Experts (MoE) puede ser más rápida "
        "en inferencia que un modelo denso del mismo tamaño total.",
    ),
]

PLAIN_BATTERY = [
    ("Plain English", "The difference between a process and a thread in operating systems is that"),
    ("Plain Spanish", "El cielo se ve azul durante el día debido a un fenómeno físico llamado"),
]


def trigram_diversity(token_ids: list[int]) -> float:
    if len(token_ids) < 6:
        return 0.0
    tris = [tuple(token_ids[i : i + 3]) for i in range(len(token_ids) - 2)]
    return len(set(tris)) / len(tris)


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


def load_and_merge_model(model_dir: str, ckpt_dir: str | None, device: torch.device):
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if not getattr(tokenizer, "chat_template", None):
        jp = os.path.join(model_dir, "chat_template.jinja")
        if os.path.exists(jp):
            with open(jp, "r", encoding="utf-8") as f:
                tokenizer.chat_template = f.read()

    print(f"Loading base native ErgoForCausalLM from {model_dir} (BF16)...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )

    if ckpt_dir:
        meta_path = os.path.join(ckpt_dir, "heal_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            base_dk = int(getattr(base_model.config, "moe_intermediate_size", 0))
            if meta.get("moe_intermediate_size") and int(meta["moe_intermediate_size"]) != base_dk:
                raise ValueError(f"Checkpoint d_keep={meta['moe_intermediate_size']} != base {base_dk}")

        healed_st = os.path.join(ckpt_dir, "slim_moe_healed_params.safetensors")
        if os.path.exists(healed_st):
            sd = load_safetensors(healed_st, device="cpu")
            p_map = dict(base_model.named_parameters())
            for k, v in sd.items():
                p_map[k].data.copy_(v.to(device=p_map[k].device, dtype=p_map[k].dtype))
            print(f"Loaded {len(sd)} healed FP32 tensors from {healed_st}", flush=True)

        adapter_cfg = os.path.join(ckpt_dir, "adapter_config.json")
        if os.path.exists(adapter_cfg):
            print(f"Loading & merging PEFT LoRA from {ckpt_dir} in-place...", flush=True)
            peft_model = PeftModel.from_pretrained(base_model, ckpt_dir, is_trainable=False)
            model = peft_model.merge_and_unload()
            del peft_model
        else:
            model = base_model
    else:
        model = base_model

    model.eval()
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_new_tokens = None
    n_bmm = patch_bmm_decode(model)
    torch.cuda.empty_cache()
    print(
        f"Ready in {time.time()-t0:.1f}s | VRAM: {torch.cuda.memory_allocated(device)/1e9:.2f} GB | "
        f"bmm_decode_patched={n_bmm} layers",
        flush=True,
    )
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description="Qualitative + lm_eval benchmark suite for healed Ergo-48B-SlimMoE-v3")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--ckpt-dir", type=str, required=True, help="Best healing checkpoint dir (e.g. v3_prep/heal_full_ckpt_150)")
    parser.add_argument("--out-md", type=str, default=os.path.join(V3_PREP_DIR, "morning_samples.md"))
    parser.add_argument("--out-json", type=str, default=os.path.join(V3_PREP_DIR, "eval_healed_lm_harness.json"))
    parser.add_argument("--mc-limit", type=int, default=100, help="Samples per task for arc_challenge & hellaswag")
    parser.add_argument("--gsm8k-limit", type=int, default=50, help="Samples for gsm8k (0 skips gsm8k)")
    parser.add_argument("--gsm8k-max-gen-toks", type=int, default=256, help="Hard max_gen_toks cap per GSM8K question")
    parser.add_argument("--skip-qualitative", action="store_true", help="Skip held-out CE & qualitative samples, append benchmarks to existing out-md")
    parser.add_argument("--skip-lm-eval", action="store_true")
    args = parser.parse_args()

    t_all = time.time()
    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"=== Eval Healed SlimMoE-v3 | GPU: {props.name} ({props.total_memory/1e9:.2f} GB) ===", flush=True)
    torch.cuda.reset_peak_memory_stats(0)

    model, tokenizer = load_and_merge_model(args.model_dir, args.ckpt_dir, device)

    if args.skip_qualitative and os.path.exists(args.out_md):
        with open(args.out_md, "r", encoding="utf-8") as f:
            existing_md = f.read().rstrip()
        # Strip any prior Section 4 block if re-running benchmarks
        marker = "\n## 4. Benchmarks estándar"
        if marker in existing_md:
            existing_md = existing_md.split(marker)[0].rstrip()
        md = [existing_md, ""]
        print(f"Skipping qualitative battery (preserving existing {args.out_md})", flush=True)
    else:
        md = [
            "# Morning Samples & Benchmarks — `Ergo-48B-SlimMoE-v3` (Healed)",
            "",
            f"- **Base model:** `{args.model_dir}`",
            f"- **Checkpoint fusionado (en memoria):** `{args.ckpt_dir}`",
            f"- **VRAM residente:** `{torch.cuda.memory_allocated(device)/1e9:.2f} GB` (`patch_bmm_decode` activo)",
            "",
        ]

        # 1. Exact Held-Out CE
        if os.path.exists(LIVE_CANARY_PATH):
            cd = torch.load(LIVE_CANARY_PATH, map_location="cpu", weights_only=True)
            toks = cd["tokens"].long()
            n_en = int(cd["n_en"])
            en_ce, en_ppl = eval_ce_on_tokens(model, toks[:n_en], device)
            es_ce, es_ppl = eval_ce_on_tokens(model, toks[n_en:], device)
            comb_ce = 0.5 * (en_ce + es_ce)
            comb_ppl = math.exp(comb_ce)
            gap_str = ""
            if os.path.exists(STEP0_CE_JSON):
                with open(STEP0_CE_JSON, "r", encoding="utf-8") as f:
                    s0 = json.load(f)
                if "Teacher_1.1T" in s0:
                    t1 = s0["Teacher_1.1T"]["comb_ce"]
                    gap_str = f" (brecha vs Maestro 1.1T `{t1:.4f}`: `{comb_ce - t1:+.4f}` nats)"
            md.extend([
                "## 1. Held-Out CE Loss (exacto 8 EN + 8 ES)",
                f"- **EN:** `{en_ce:.4f}` (PPL `{en_ppl:.2f}`)",
                f"- **ES:** `{es_ce:.4f}` (PPL `{es_ppl:.2f}`)",
                f"- **Combinado:** **`{comb_ce:.4f}`** (PPL **`{comb_ppl:.2f}`**){gap_str}",
                "",
            ])
            print(f"[Held-Out CE] EN={en_ce:.4f} | ES={es_ce:.4f} | Comb={comb_ce:.4f} (PPL {comb_ppl:.2f})", flush=True)

        # 2. Qualitative Chat + Plain Generations
        eos_id = tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
        md.append("## 2. Batería Cualitativa — Chat (`enable_thinking=False`, `max_new_tokens=300`, `temp=0.2`)\n")
        for label, prompt in CHAT_BATTERY:
            formatted = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            inp = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to(device)
            t_g = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen = model.generate(
                    **inp,
                    max_new_tokens=300,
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
            print(f"[Chat: {label}] {len(new_ids)} tok in {dt_g:.1f}s ({tps:.2f} tok/s) | div={div:.2f}", flush=True)
            md.extend([
                f"### {label} (`{len(new_ids)} tok`, `{tps:.2f} tok/s`, `trigram_div={div:.2f}`)",
                f"**Prompt:** {prompt}",
                "",
                text,
                "",
            ])
            del inp, gen

        md.append("## 3. Completado Plano (`max_new_tokens=150`, `temp=0.2`)\n")
        for label, prompt in PLAIN_BATTERY:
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
            print(f"[Plain: {label}] {len(new_ids)} tok in {dt_g:.1f}s ({tps:.2f} tok/s) | div={div:.2f}", flush=True)
            md.extend([
                f"### {label} (`{len(new_ids)} tok`, `{tps:.2f} tok/s`, `trigram_div={div:.2f}`)",
                f"> **{prompt}** {text}",
                "",
            ])
            del inp, gen

        # Write qualitative samples immediately before lm_eval starts
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write("\n".join(md))
        print(f"Saved qualitative battery -> {args.out_md}", flush=True)

    # 3. Standard Benchmarks via lm_eval Python API (same GPU session, zero reload)
    all_bench_results = {}
    if not args.skip_lm_eval:
        torch.cuda.empty_cache()
        hflm = HFLM(
            pretrained=model,
            tokenizer=tokenizer,
            batch_size=1,
            mixed_precision_dtype=torch.bfloat16,
            enable_thinking=False,
        )

        # Block A: Loglikelihood multiple-choice (no chat template)
        print(f"\n[lm_eval Block A] Running arc_challenge + hellaswag (limit={args.mc_limit})...", flush=True)
        t_mc = time.time()
        res_mc = lm_eval.simple_evaluate(
            model=hflm,
            tasks=["arc_challenge", "hellaswag"],
            limit=args.mc_limit,
            apply_chat_template=False,
            log_samples=False,
        )
        print(f"[lm_eval Block A] Done in {time.time()-t_mc:.1f}s", flush=True)
        if res_mc and "results" in res_mc:
            all_bench_results.update(res_mc["results"])
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(all_bench_results, f, indent=2)
            for tn, met in res_mc["results"].items():
                v = met.get("acc_norm,none", met.get("acc,none"))
                print(f"  [Saved Block A] {tn:15s}: acc_norm={v*100:.2f}% (raw={met})", flush=True)

        # Block B: GSM8K math generation (with chat template, enable_thinking=False, HARD max_gen_toks cap!)
        if args.gsm8k_limit > 0:
            print(
                f"\n[lm_eval Block B] Running gsm8k (limit={args.gsm8k_limit}, max_gen_toks={args.gsm8k_max_gen_toks}, "
                f"chat template, enable_thinking=False)...",
                flush=True,
            )
            t_g8 = time.time()
            res_gsm = lm_eval.simple_evaluate(
                model=hflm,
                tasks=["gsm8k"],
                limit=args.gsm8k_limit,
                apply_chat_template=True,
                fewshot_as_multiturn=True,
                gen_kwargs={"max_gen_toks": args.gsm8k_max_gen_toks},
                log_samples=False,
            )
            print(f"[lm_eval Block B] Done in {time.time()-t_g8:.1f}s", flush=True)
            if res_gsm and "results" in res_gsm:
                all_bench_results.update(res_gsm["results"])

        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(all_bench_results, f, indent=2)
        print(f"Saved lm_eval JSON -> {args.out_json}", flush=True)

        md.extend([
            "## 4. Benchmarks estándar (`lm-evaluation-harness`, BF16 nativo)",
            "",
            "| Tarea | Muestra | Métrica principal | Resultado |",
            "|---|---:|---|---:|",
        ])
        for task_name, metrics in all_bench_results.items():
            if task_name in ("arc_challenge", "hellaswag"):
                val = metrics.get("acc_norm,none", metrics.get("acc,none"))
                m_lbl = "acc_norm" if "acc_norm,none" in metrics else "acc"
                lim = args.mc_limit
            else:
                val = metrics.get("exact_match,flexible-extract", metrics.get("exact_match,strict-match"))
                m_lbl = "exact_match (flex)" if "exact_match,flexible-extract" in metrics else "exact_match"
                lim = args.gsm8k_limit
            val_s = f"{val*100:.2f}%" if isinstance(val, (int, float)) else str(val)
            md.append(f"| `{task_name}` | `{lim}` | `{m_lbl}` | **`{val_s}`** |")
            print(f"  BENCH {task_name:15s}: {m_lbl} = {val_s}", flush=True)

    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
    md.extend(["", f"*Tiempo total de evaluación: `{(time.time()-t_all)/60:.1f} min` | Pico VRAM: `{peak_gb:.2f} GB`*", ""])
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\nALL DONE in {(time.time()-t_all)/60:.1f} min | Report: {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
