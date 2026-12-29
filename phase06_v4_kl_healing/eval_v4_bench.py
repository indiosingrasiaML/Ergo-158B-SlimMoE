"""
Unified Post-Healing Qualitative + Benchmark Evaluation Suite for `Ergo-158B-SlimMoE-v4`
(`256 x 512` OCP MXFP4 experts + on-the-fly `Int8Linear` skeleton + `CpuEmbedding`).

Runs cleanly in ONE GPU session (~89.5 GiB VRAM, +10 GiB headroom):
  1. Loads `ergo-158b-slim-moe-v4/` with `load_ergo_v4_model(int8_skeleton=True, cpu_embed=True)`
     and restores the selected healed checkpoint (`v4_healed_params.safetensors`: FP32 LoRA A/B
     + `post_expert_norm` + `router`) with strict `moe_intermediate_size` verification.
  2. Held-out CE Loss (exact 8 EN + 8 ES canary) + Qualitative Battery (`morning_samples_v4.md`).
  3. Block A (fast log-likelihood, ~20-30 min): `arc_challenge` (limit=100) + `hellaswag` (limit=100)
     -> IMMEDIATELY saved to `v4_prep/eval_v4_lm_harness.json`!
  4. Block B (math generation, ~3-4.5h at ~0.70 tok/s): `gsm8k` (limit=50, `max_gen_toks=256`,
     `generation_config.max_new_tokens=None`, chat template with `enable_thinking=False`)
     -> IMMEDIATELY saved to `v4_prep/eval_v4_lm_harness.json` & appended to `morning_samples_v4.md`
     comparing head-to-head against `v3 48B` (`31.0% / 43.0% / 2.0%`).

Usage:
  python -u v4_prep/eval_v4_bench.py --ckpt-dir v4_prep/heal_v4_full_ckpt_120
"""

import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch
import torch.nn.functional as F
import lm_eval
from lm_eval.models.huggingface import HFLM
from safetensors.torch import load_file as load_safetensors
from transformers import AutoTokenizer

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V4_PREP_DIR)
V3_PREP_DIR = os.path.join(WORKSPACE_DIR, "v3_prep")
DEFAULT_MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-158b-slim-moe-v4")
LIVE_CANARY_PATH = os.path.join(V3_PREP_DIR, "live_canary_tokens.pt")
STEP0_CE_JSON = os.path.join(V4_PREP_DIR, "step0_ce_results_v4.json")

sys.path.insert(0, V4_PREP_DIR)
from ergo_v4_modules import Int8Linear, load_ergo_v4_model, sdpa_causal_mask_override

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
    sw = int(getattr(model.config, "sliding_window", 512))
    for i in range(tokens_2d.shape[0]):
        x = tokens_2d[i : i + 1].to(device)
        attn_ov = sdpa_causal_mask_override(x.shape[1], sw)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, attention_mask=attn_ov, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        labels = x[:, 1:]
        total_nll += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum").item()
        total_tok += labels.numel()
        del x, out, logits, labels
    ce = total_nll / total_tok
    ppl = math.exp(ce) if ce < 80.0 else float("inf")
    return ce, ppl


def load_v4_with_ckpt(model_dir: str, ckpt_dir: str | None, device: torch.device):
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if not getattr(tokenizer, "chat_template", None):
        jp = os.path.join(model_dir, "chat_template.jinja")
        if os.path.exists(jp):
            with open(jp, "r", encoding="utf-8") as f:
                tokenizer.chat_template = f.read()

    model, cfg = load_ergo_v4_model(model_dir, device=device, int8_skeleton=True, cpu_embed=True, verbose=True)

    if ckpt_dir:
        meta_path = os.path.join(ckpt_dir, "heal_meta.json")
        assert os.path.exists(meta_path), f"Missing {meta_path}"
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        base_dk = int(getattr(model.config, "moe_intermediate_size", 0))
        if int(meta.get("moe_intermediate_size", -1)) != base_dk:
            raise ValueError(f"Checkpoint moe_intermediate_size={meta.get('moe_intermediate_size')} != base {base_dk}")
        r = int(meta["lora_r"])
        alpha = float(meta["lora_alpha"])

        # Attach matching Int8Linear LoRA modules (exact bit-for-bit parity with training!)
        l0 = model.model.layers[0]
        for attr_path in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.down_proj"):
            mod = l0.get_submodule(attr_path)
            assert isinstance(mod, Int8Linear)
            mod.enable_lora(r=r, alpha=alpha)
        for l in range(1, len(model.model.layers)):
            layer = model.model.layers[l]
            for attr_path in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.shared_experts.down_proj"):
                mod = layer.get_submodule(attr_path)
                assert isinstance(mod, Int8Linear)
                mod.enable_lora(r=r, alpha=alpha)

        st_path = os.path.join(ckpt_dir, "v4_healed_params.safetensors")
        sd = load_safetensors(st_path, device="cpu")
        p_map = dict(model.named_parameters())
        for k, v in sd.items():
            assert k in p_map, f"Param {k} missing from v4 model!"
            p_map[k].data.copy_(v.to(device=p_map[k].device, dtype=p_map[k].dtype))
        print(
            f"Restored {len(sd)} healed FP32 tensors (LoRA r={r}/a={alpha} + post_expert_norm + router) from {st_path}",
            flush=True,
        )

    model.eval()
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_new_tokens = None
    torch.cuda.empty_cache()
    print(
        f"Ready in {time.time()-t0:.1f}s | VRAM: {torch.cuda.memory_allocated(0)/1024**3:.2f} GiB "
        f"({torch.cuda.memory_allocated(0)/1e9:.2f} GB)",
        flush=True,
    )
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description="Qualitative + lm_eval benchmark suite for healed Ergo-158B-SlimMoE-v4")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--ckpt-dir", type=str, required=True)
    parser.add_argument("--out-md", type=str, default=os.path.join(V4_PREP_DIR, "morning_samples_v4.md"))
    parser.add_argument("--out-json", type=str, default=os.path.join(V4_PREP_DIR, "eval_v4_lm_harness.json"))
    parser.add_argument("--chat-max-tok", type=int, default=160)
    parser.add_argument("--plain-max-tok", type=int, default=100)
    parser.add_argument("--mc-limit", type=int, default=100)
    parser.add_argument("--gsm8k-limit", type=int, default=50)
    parser.add_argument("--gsm8k-max-gen-toks", type=int, default=256)
    parser.add_argument("--skip-qualitative", action="store_true")
    parser.add_argument("--skip-lm-eval", action="store_true")
    args = parser.parse_args()

    t_all = time.time()
    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    props = torch.cuda.get_device_properties(0)
    device = torch.device("cuda:0")
    print(f"=== Eval Healed Ergo-158B-SlimMoE-v4 | GPU: {props.name} ({props.total_memory/1e9:.2f} GB) ===", flush=True)
    torch.cuda.reset_peak_memory_stats(0)

    model, tokenizer = load_v4_with_ckpt(args.model_dir, args.ckpt_dir, device)

    if args.skip_qualitative and os.path.exists(args.out_md):
        with open(args.out_md, "r", encoding="utf-8") as f:
            existing_md = f.read().rstrip()
        marker = "\n## 4. Benchmarks estándar"
        if marker in existing_md:
            existing_md = existing_md.split(marker)[0].rstrip()
        md = [existing_md, ""]
    else:
        md = [
            "# Morning Samples & Benchmarks — `Ergo-158B-SlimMoE-v4` (`256×512` MXFP4+INT8, Top-64 KL Healed)",
            "",
            f"- **Base model:** `{args.model_dir}`",
            f"- **Checkpoint:** `{args.ckpt_dir}`",
            f"- **VRAM residente:** `{torch.cuda.memory_allocated(0)/1024**3:.2f} GiB` (`cpu_embed=True`, `int8_skeleton=True`)",
            "",
        ]

        # 1. Exact Held-Out CE (8 EN + 8 ES)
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
                gap_str = f" (brecha vs 1.1T `{t1:.4f}`: `{comb_ce - t1:+.4f}` nats; `v3` R2 final fue `3.8818`)"
        md.extend([
            "## 1. Held-Out CE Loss (exacto 8 EN + 8 ES)",
            f"- **EN:** `{en_ce:.4f}` (PPL `{en_ppl:.2f}`)",
            f"- **ES:** `{es_ce:.4f}` (PPL `{es_ppl:.2f}`)",
            f"- **Combinado:** **`{comb_ce:.4f}`** (PPL **`{comb_ppl:.2f}`**){gap_str}",
            "",
        ])
        print(f"[Held-Out CE] EN={en_ce:.4f} | ES={es_ce:.4f} | Comb={comb_ce:.4f} (PPL {comb_ppl:.2f})", flush=True)

        # 2. Qualitative Chat + Plain
        eos_id = tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
        md.append(f"## 2. Batería Cualitativa — Chat (`enable_thinking=False`, `max_new_tokens={args.chat_max_tok}`, `temp=0.2`)\n")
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
                    max_new_tokens=args.chat_max_tok,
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

        md.append(f"## 3. Completado Plano (`max_new_tokens={args.plain_max_tok}`, `temp=0.2`)\n")
        for label, prompt in PLAIN_BATTERY:
            inp = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
            t_g = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen = model.generate(
                    **inp,
                    max_new_tokens=args.plain_max_tok,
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

        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)), exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write("\n".join(md))
        print(f"Saved qualitative battery -> {args.out_md}", flush=True)

    # 3. Standard Benchmarks via lm_eval Python API (Block A fast -> IMMEDIATE save -> Block B GSM8K -> save)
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

        # Block A: ARC-Challenge (100) + HellaSwag (100) — fast loglikelihood!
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
                print(f"  [Saved Block A] {tn:15s}: acc_norm={v*100:.2f}%", flush=True)

        # Block B: GSM8K (50, 5-shot chat, HARD max_gen_toks cap!)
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

        v3_ref = {"arc_challenge": "31.00%", "hellaswag": "43.00%", "gsm8k": "2.00%"}
        md.extend([
            "## 4. Benchmarks estándar (`lm-evaluation-harness`, `Ergo-158B-SlimMoE-v4` vs `v3 48B`)",
            "",
            "| Tarea | Muestra | Métrica | `v3 48B` R2 | **`v4 158B` KL** |",
            "|---|---:|---|---:|---:|",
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
            val_str = f"**{val*100:.2f}%**" if isinstance(val, (int, float)) else str(val)
            md.append(f"| `{task_name}` | {lim} | `{m_lbl}` | {v3_ref.get(task_name, '—')} | {val_str} |")

        peak_gib = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
        md.extend([
            "",
            f"- **Peak VRAM:** `{peak_gib:.2f} GiB` ({peak_gib*1024**3/1e9:.2f} GB) / `99.74 GiB` VGM",
            f"- **Tiempo total eval + benchmarks:** `{(time.time()-t_all)/60:.1f} min`",
            "",
        ])
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write("\n".join(md))
        print(f"Updated final report -> {args.out_md}", flush=True)

    print(f"=== EVAL V4 BENCH COMPLETE in {(time.time()-t_all)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
