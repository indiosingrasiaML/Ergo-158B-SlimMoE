"""
Surgical Healing Engine for `Ergo-48B-SlimMoE-v3` (Native `ErgoForCausalLM`, BF16).

Built on the exact 3-Gate Go/No-Go scout-first discipline from `stitch_ergo.py`:
  NEVER launch a multi-hour full healing run blindly. Always run `--mode scout`
  (~25-30 min, 30 steps) first to validate all 3 automated health gates:
    - Gate 1 (Step 1 pre-clip): strict asserts that `post_feedforward_layernorm`
      AND all `up_proj` weights have 0 trainable params (zero `gnorm=2036` choking,
      zero `relu^2` quadratic explosion); per-group L2 grad norm & norm^2 share
      for (`lora`, `post_expert_norm`, `router`, `other`); auto-abort on NaN/Inf,
      any group L2 > 50, or any non-LoRA group > 90% of norm^2.
    - Gate 2 (Steps 1..30 dynamics): live varying gnorm in healthy range, clear
      train loss drop, real movement in `post_expert_norm` / `router`, zero OOM/NaN.
    - Gate 3 (Step 0 vs Step 30 mini-eval, same GPU session): exact held-out
      EN + ES CE Loss (`v3_prep/live_canary_tokens.pt`, 1:1 comparable with Teacher
      1.1T `2.1751` and Step-0 `5.2839`), token-1 `<ctrl100>` vs `<ctrl3>` probs
      under official `chat_template.jinja`, and Chat + Plain generations with
      `patch_bmm_decode` -> explicit verdict:
        `SANO -> listo para --mode full` vs `NO SANO -> diagnosticar antes de escalar`.

Surgical Trainable Targets (100% native `ErgoForCausalLM`, zero custom forward hacks):
  1. `mlp.experts.post_expert_norm.weight` (63 x 256 x 8192 = 132.1M, native FP32):
     Linear post-RMSNorm per-expert per-channel gain vector (strictly generalizes alpha_l).
  2. `mlp.gate.linear.weight` (63 x 256 x 8192 = 132.1M, native FP32):
     Differentiable Top-8 router weights (re-balances surviving slimmed experts).
  3. LoRA (`r=8` scout / `r=16` full) on Attention (`qkv_proj`, `o_proj`) and
     `down_proj` (`L0.mlp.down_proj` + `L1..63.mlp.shared_experts.down_proj`).
  4. Strictly FROZEN (`assert == 0`): `post_feedforward_layernorm`, all `up_proj`,
     all 256 routed experts' `up_proj`/`down_proj`, `embed_tokens`, `lm_head`.

Usage:
  python -u v3_prep/heal_slim_moe_v3.py --mode scout
  python -u v3_prep/heal_slim_moe_v3.py --mode full --resume-ckpt v3_prep/heal_scout_ckpt_30
"""

import argparse
import csv
import json
import math
import os
import statistics
import sys
import time

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from transformers import (
    Adafactor,
    AutoModelForCausalLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

V3_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V3_PREP_DIR)
DEFAULT_MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-48b-slim-moe-v3")
LIVE_CANARY_PATH = os.path.join(V3_PREP_DIR, "live_canary_tokens.pt")
STEP0_CE_JSON = os.path.join(V3_PREP_DIR, "step0_ce_results.json")

sys.path.insert(0, V3_PREP_DIR)
from patch_bmm_decode import patch_bmm_decode

SKIP_TRAIN_WEB_DOCS = 5000
SKIP_TRAIN_CHAT_DOCS = 2000

MODE_PRESETS = {
    "scout": {
        "target_modules": ["qkv_proj", "o_proj", "down_proj"],
        "lora_r": 8,
        "lora_alpha": 16,
        "seq_len": 256,
        "grad_accum": 2,
        "max_steps": 30,
        "warmup_steps": 3,
        "log_every": 1,
        "save_every": 0,
        "eval_every": 0,
        "lr_lora": 1.5e-4,
        "lr_expert_norm": 3.0e-4,
        "lr_router": 5.0e-5,
    },
    "full": {
        "target_modules": ["qkv_proj", "o_proj", "down_proj"],
        "lora_r": 16,
        "lora_alpha": 32,
        "seq_len": 512,
        "grad_accum": 8,
        "max_steps": 150,
        "warmup_steps": 10,
        "log_every": 5,
        "save_every": 50,
        "eval_every": 25,
        "lr_lora": 1.0e-4,
        "lr_expert_norm": 2.0e-4,
        "lr_router": 3.0e-5,
    },
}

CHAT_PROBE_PROMPTS = [
    ("Spanish", "Explica brevemente por qué el cielo es azul y por qué al atardecer se vuelve rojizo."),
    ("English", "Explain the difference between a process and a thread in operating systems in 3 concise bullet points."),
    ("Python", "Write a clean Python function to find the longest palindromic substring in a string, with type hints."),
]

PLAIN_PROBE_PROMPTS = [
    ("Plain English", "The difference between a process and a thread in operating systems is that"),
    ("Plain Spanish", "El cielo se ve azul durante el día debido a un fenómeno físico llamado"),
]


def packed_multidomain_stream(tokenizer, seq_len: int, skip_web_docs: int = SKIP_TRAIN_WEB_DOCS, skip_chat_docs: int = SKIP_TRAIN_CHAT_DOCS):
    """Yield packed [1, seq_len] tensors: 60% EN + 20% ES + 20% Chat (chat_template.jinja)."""
    en_it = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))
    es_it = iter(load_dataset("HuggingFaceFW/fineweb-2", name="spa_Latn", split="train", streaming=True))
    chat_it = iter(load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True))

    for _ in range(skip_web_docs):
        next(en_it)
        next(es_it)
    for _ in range(skip_chat_docs):
        next(chat_it)

    eos_id = tokenizer.eos_token_id
    cycle = ["en", "en", "en", "es", "chat"]
    idx = 0
    buf = []

    while True:
        src = cycle[idx % 5]
        idx += 1
        if src == "en":
            text = next(en_it).get("text", "")
            if not text or len(text) < 80:
                continue
            ids = tokenizer.encode(text, add_special_tokens=False)
            if eos_id is not None:
                ids.append(eos_id)
        elif src == "es":
            text = next(es_it).get("text", "")
            if not text or len(text) < 80:
                continue
            ids = tokenizer.encode(text, add_special_tokens=False)
            if eos_id is not None:
                ids.append(eos_id)
        else:
            msgs = next(chat_it).get("messages") or []
            if not msgs:
                continue
            try:
                formatted = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            except Exception:
                continue
            if not formatted or len(formatted) < 80:
                continue
            ids = tokenizer.encode(formatted, add_special_tokens=False)
            if eos_id is not None and (not ids or ids[-1] != eos_id):
                ids.append(eos_id)

        if not ids:
            continue
        buf.extend(ids)
        while len(buf) >= seq_len:
            chunk = buf[:seq_len]
            buf = buf[seq_len:]
            yield torch.tensor([chunk], dtype=torch.long)


def verify_and_load_healed_params(base_model, resume_ckpt_dir: str):
    """Verify moe_intermediate_size compatibility and restore post_expert_norm + router weights."""
    meta_path = os.path.join(resume_ckpt_dir, "heal_meta.json")
    base_d_k = int(getattr(base_model.config, "moe_intermediate_size", 0))
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        ckpt_d_k = meta.get("moe_intermediate_size")
        if ckpt_d_k is not None and base_d_k and int(ckpt_d_k) != base_d_k:
            raise ValueError(
                f"Incompatible --resume-ckpt! ckpt moe_intermediate_size={ckpt_d_k} != "
                f"base model moe_intermediate_size={base_d_k}."
            )

    healed_path = os.path.join(resume_ckpt_dir, "slim_moe_healed_params.safetensors")
    if os.path.exists(healed_path):
        sd = load_safetensors(healed_path, device="cpu")
        name_to_param = dict(base_model.named_parameters())
        loaded = 0
        for k, v in sd.items():
            if k not in name_to_param:
                raise KeyError(f"Resume param {k} not found in base_model!")
            p = name_to_param[k]
            assert tuple(p.shape) == tuple(v.shape), f"Shape mismatch on {k}: {p.shape} vs {v.shape}"
            p.data.copy_(v.to(device=p.device, dtype=p.dtype))
            loaded += 1
        print(f"Restored {loaded} non-LoRA healed tensors from {healed_path}", flush=True)


def save_heal_checkpoint(model, base_model, out_dir: str, step: int, cfg: dict):
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)

    healed_tensors = {}
    for name, p in base_model.named_parameters():
        if "post_expert_norm.weight" in name or "mlp.gate.linear.weight" in name:
            healed_tensors[name] = p.detach().to("cpu", dtype=torch.float32).contiguous()

    save_safetensors(healed_tensors, os.path.join(out_dir, "slim_moe_healed_params.safetensors"))
    meta = {
        "step": step,
        "moe_intermediate_size": int(getattr(base_model.config, "moe_intermediate_size", 0)),
        "num_healed_non_lora_tensors": len(healed_tensors),
        "cfg": cfg,
    }
    with open(os.path.join(out_dir, "heal_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"  [Checkpoint saved] {out_dir} (LoRA + {len(healed_tensors)} healed FP32 tensors)", flush=True)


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
        attn_ov = {"full_attention": None, "sliding_attention": None} if x.shape[1] <= sw else None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, attention_mask=attn_ov, labels=x, use_cache=False)
        n_pred = x.shape[1] - 1
        total_nll += out.loss.float().item() * n_pred
        total_tok += n_pred
        del x, out
    ce = total_nll / total_tok
    ppl = math.exp(ce) if ce < 80.0 else float("inf")
    return ce, ppl


@torch.no_grad()
def run_mini_eval(model, tokenizer, en_tokens: torch.Tensor, es_tokens: torch.Tensor, device: torch.device, gen_chat_tokens: int = 80, gen_plain_tokens: int = 80):
    """Clean eval-mode probe (always restores model.config.use_cache=False before returning)."""
    model.eval()
    model.config.use_cache = False

    en_ce, en_ppl = eval_ce_on_tokens(model, en_tokens, device)
    es_ce, es_ppl = eval_ce_on_tokens(model, es_tokens, device)
    comb_ce = 0.5 * (en_ce + es_ce)
    comb_ppl = math.exp(comb_ce) if comb_ce < 80.0 else float("inf")

    eos_id = tokenizer.eos_token_id  # 248 (<ctrl100>)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    ctrl3_ids = tokenizer.encode("<ctrl3>", add_special_tokens=False)
    ctrl3_id = ctrl3_ids[0] if len(ctrl3_ids) == 1 else None

    ctrl100_probs = {}
    ctrl3_probs = {}
    chat_gens = []
    plain_gens = []

    # Chat token-1 probs + short generation (enable_thinking=False -> prompt supplies <ctrl1><ctrl2>)
    model.config.use_cache = True
    for label, prompt in CHAT_PROBE_PROMPTS:
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inp = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=inp["input_ids"], use_cache=False).logits[0, -1].float()
        probs = torch.softmax(logits, dim=-1)
        p_eos = float(probs[eos_id].item()) if eos_id is not None else 0.0
        p_c3 = float(probs[ctrl3_id].item()) if ctrl3_id is not None else 0.0
        top3 = probs.topk(3)
        top3_str = ", ".join(f"{tokenizer.decode([int(i)])!r}:{float(p):.3f}" for p, i in zip(top3.values, top3.indices))
        ctrl100_probs[label] = p_eos
        ctrl3_probs[label] = p_c3

        if gen_chat_tokens > 0:
            t_g = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen = model.generate(
                    **inp,
                    max_new_tokens=gen_chat_tokens,
                    do_sample=True,
                    temperature=0.2,
                    top_p=0.95,
                    pad_token_id=pad_id,
                    use_cache=True,
                )
            dt_g = time.perf_counter() - t_g
            new_ids = gen[0][inp["input_ids"].shape[1]:].tolist()
            tps = len(new_ids) / max(dt_g, 1e-6)
            text = tokenizer.decode(new_ids, skip_special_tokens=False).strip()
            chat_gens.append((label, top3_str, len(new_ids), tps, trigram_diversity(new_ids), text))
            del gen
        del inp, logits, probs

    # Plain completions
    for label, prompt in PLAIN_PROBE_PROMPTS:
        inp = tokenizer(prompt, return_tensors="pt", add_special_tokens=True).to(device)
        t_g = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                **inp,
                max_new_tokens=gen_plain_tokens,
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
        plain_gens.append((label, prompt, text, div, tps))
        del inp, gen

    model.config.use_cache = False
    return {
        "en_ce": en_ce,
        "en_ppl": en_ppl,
        "es_ce": es_ce,
        "es_ppl": es_ppl,
        "comb_ce": comb_ce,
        "comb_ppl": comb_ppl,
        "ctrl100_probs": ctrl100_probs,
        "ctrl3_probs": ctrl3_probs,
        "chat_gens": chat_gens,
        "plain_gens": plain_gens,
    }


def classify_param_group(name: str) -> str:
    if "lora_" in name:
        return "lora"
    if "post_expert_norm" in name:
        return "post_expert_norm"
    if "mlp.gate.linear" in name:
        return "router"
    return "other"


def check_step1_gradients(model, strict: bool = True):
    """Gate 1: Inspect pre-clip per-group gradient L2 norms & norm^2 shares."""
    groups = ("lora", "post_expert_norm", "router", "other")
    group_sq = {g: 0.0 for g in groups}
    group_max = {g: 0.0 for g in groups}
    has_nan_inf = False

    for name, p in model.named_parameters():
        if not p.requires_grad or p.grad is None:
            continue
        g = p.grad.detach().float()
        if not torch.isfinite(g).all():
            has_nan_inf = True
        gn = float(g.norm(2).item())
        gm = float(g.abs().max().item())
        grp = classify_param_group(name)
        group_sq[grp] += gn * gn
        group_max[grp] = max(group_max[grp], gm)

    total_sq = sum(group_sq.values())
    total_l2 = math.sqrt(total_sq)
    print("\n=== GATE 1: Step-1 Pre-Clip Gradient Health Check ===", flush=True)
    print(f"Total pre-clip L2 grad_norm: {total_l2:.4f} | NaN/Inf: {has_nan_inf}", flush=True)

    failures = []
    if has_nan_inf:
        failures.append("NaN or Inf detected in Step-1 gradients")

    for grp in groups:
        l2 = math.sqrt(group_sq[grp])
        pct = 100.0 * group_sq[grp] / max(total_sq, 1e-12)
        print(f"  {grp:18s}: L2={l2:10.4f} | norm^2 share={pct:6.2f}% | max_abs={group_max[grp]:.5f}", flush=True)
        if l2 > 50.0:
            failures.append(f"Group '{grp}' L2 norm ({l2:.2f}) > 50.0")
        if grp != "lora" and pct > 90.0:
            failures.append(f"Non-LoRA group '{grp}' dominates {pct:.2f}% (> 90%) of norm^2")

    if failures:
        print("GATE 1 FAILED:", "; ".join(failures), flush=True)
        if strict:
            print("Aborting automatically (pass --no_strict_grad_check to override).", flush=True)
            sys.exit(2)
    else:
        print("GATE 1 PASSED: Gradients healthy, balanced, and unchoked.\n", flush=True)
    return not failures, failures


@torch.no_grad()
def param_drift_stats(params: list[torch.nn.Parameter], init_cpu_bf16: list[torch.Tensor]) -> tuple[float, float]:
    """Compute (rms_diff, max_abs_diff) on CPU without adding GPU VRAM overhead."""
    if not params:
        return 0.0, 0.0
    sq_sum, n_tot, max_abs = 0.0, 0, 0.0
    for p, p0 in zip(params, init_cpu_bf16):
        diff = p.detach().to("cpu", dtype=torch.float32) - p0.float()
        sq_sum += float(diff.pow(2).sum().item())
        n_tot += diff.numel()
        m = float(diff.abs().max().item())
        if m > max_abs:
            max_abs = m
    return math.sqrt(sq_sum / max(n_tot, 1)), max_abs


def main():
    parser = argparse.ArgumentParser(description="Surgical BF16 Healing Engine for Ergo-48B-SlimMoE-v3 (--mode scout | full)")
    parser.add_argument("--mode", choices=["scout", "full"], default="scout")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--resume-ckpt", type=str, default=None, help="Optional checkpoint dir with PEFT + slim_moe_healed_params.safetensors")
    parser.add_argument("--out-prefix", type=str, default=None, help="Output prefix (default: v3_prep/heal_<mode>)")
    parser.add_argument("--ce-chunk", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr-lora", type=float, default=None)
    parser.add_argument("--lr-expert-norm", type=float, default=None)
    parser.add_argument("--lr-router", type=float, default=None)
    parser.add_argument("--eval-every", type=int, default=None, help="Periodic held-out CE eval interval (0 disables; default 25 in full)")
    parser.add_argument("--save-every", type=int, default=None, help="Periodic checkpoint save interval")
    parser.add_argument("--skip-web-docs", type=int, default=SKIP_TRAIN_WEB_DOCS, help="Docs to skip in EN/ES web streams (advance in Round 2 to avoid repeating tokens)")
    parser.add_argument("--skip-chat-docs", type=int, default=SKIP_TRAIN_CHAT_DOCS, help="Conversations to skip in UltraChat stream (advance in Round 2)")
    parser.add_argument("--freeze-router", action="store_true", help="Freeze mlp.gate.linear.weight (ablation)")
    parser.add_argument("--freeze-expert-norm", action="store_true", help="Freeze post_expert_norm.weight (ablation)")
    parser.add_argument("--max-grad-norm-abort", type=float, default=50.0)
    parser.add_argument("--no_strict_grad_check", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    cfg = dict(MODE_PRESETS[args.mode])
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    if args.warmup_steps is not None:
        cfg["warmup_steps"] = args.warmup_steps
    if args.seq_len is not None:
        cfg["seq_len"] = args.seq_len
    if args.grad_accum is not None:
        cfg["grad_accum"] = args.grad_accum
    if args.lr_lora is not None:
        cfg["lr_lora"] = args.lr_lora
    if args.lr_expert_norm is not None:
        cfg["lr_expert_norm"] = args.lr_expert_norm
    if args.lr_router is not None:
        cfg["lr_router"] = args.lr_router
    if args.eval_every is not None:
        cfg["eval_every"] = args.eval_every
    if args.save_every is not None:
        cfg["save_every"] = args.save_every
    if args.freeze_router:
        cfg["lr_router"] = 0.0
    if args.freeze_expert_norm:
        cfg["lr_expert_norm"] = 0.0

    prefix = args.out_prefix or os.path.join(V3_PREP_DIR, f"heal_{args.mode}")
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    t_start = time.time()

    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"=== SlimMoE-v3 Surgical Healing ({args.mode.upper()}) | GPU: {props.name} ({props.total_memory/1e9:.2f} GB) ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    if not getattr(tokenizer, "chat_template", None):
        jp = os.path.join(args.model_dir, "chat_template.jinja")
        if os.path.exists(jp):
            with open(jp, "r", encoding="utf-8") as f:
                tokenizer.chat_template = f.read()

    # Load exact 8 EN + 8 ES held-out canary tokens for 1:1 Step 0 vs Step N comparison
    en_eval_toks, es_eval_toks = None, None
    if os.path.exists(LIVE_CANARY_PATH):
        cd = torch.load(LIVE_CANARY_PATH, map_location="cpu", weights_only=True)
        all_t = cd["tokens"].long()
        n_en = int(cd["n_en"])
        en_eval_toks = all_t[:n_en]
        es_eval_toks = all_t[n_en:]
        print(f"Loaded exact held-out canary: {en_eval_toks.shape[0]} EN + {es_eval_toks.shape[0]} ES ({all_t.shape[1]} tok)", flush=True)

    t_load = time.time()
    torch.cuda.reset_peak_memory_stats(device)
    print(f"Loading native ErgoForCausalLM from {args.model_dir} (BF16 + native keep_fp32_strict)...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )
    base_model.config.use_cache = False
    n_bmm = patch_bmm_decode(base_model)

    if args.resume_ckpt:
        verify_and_load_healed_params(base_model, args.resume_ckpt)
        print(f"Resuming PEFT adapter from {args.resume_ckpt}...", flush=True)
        model = PeftModel.from_pretrained(base_model, args.resume_ckpt, is_trainable=True)
    else:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=cfg["lora_r"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=0.0,
            bias="none",
            target_modules=cfg["target_modules"],
        )
        model = get_peft_model(base_model, lora_config)

    print(
        f"Loaded in {time.time()-t_load:.1f}s | VRAM: {torch.cuda.memory_allocated(device)/1e9:.2f} GB | "
        f"bmm_decode_patched={n_bmm} layers",
        flush=True,
    )

    # Configure surgical trainable parameters
    target_mods = cfg["target_modules"]
    lora_params, exp_norm_params, router_params = [], [], []
    for name, p in model.named_parameters():
        if "post_feedforward_layernorm" in name or "up_proj" in name:
            p.requires_grad_(False)
        elif "lora_" in name and any(f".{tm}." in name for tm in target_mods):
            p.requires_grad_(True)
            if p.dtype != torch.float32:
                p.data = p.data.to(torch.float32)
            lora_params.append(p)
        elif "post_expert_norm.weight" in name and cfg["lr_expert_norm"] > 0:
            p.requires_grad_(True)
            if p.dtype != torch.float32:
                p.data = p.data.to(torch.float32)
            exp_norm_params.append(p)
        elif "mlp.gate.linear.weight" in name and cfg["lr_router"] > 0:
            p.requires_grad_(True)
            if p.dtype != torch.float32:
                p.data = p.data.to(torch.float32)
            router_params.append(p)
        else:
            p.requires_grad_(False)

    # Strict Startup Asserts (Gate 1 Safety)
    trainable_pffn = [n for n, p in model.named_parameters() if p.requires_grad and "post_feedforward_layernorm" in n]
    trainable_up = [n for n, p in model.named_parameters() if p.requires_grad and "up_proj" in n]
    trainable_other = [n for n, p in model.named_parameters() if p.requires_grad and classify_param_group(n) == "other"]
    assert len(trainable_pffn) == 0, f"FATAL: post_feedforward_layernorm has {len(trainable_pffn)} trainable params!"
    assert len(trainable_up) == 0, f"FATAL: up_proj has {len(trainable_up)} trainable params (relu^2 blowup risk)!"
    assert len(trainable_other) == 0, f"FATAL: unexpected trainable params: {trainable_other[:5]}"

    n_lora = sum(p.numel() for p in lora_params)
    n_enorm = sum(p.numel() for p in exp_norm_params)
    n_router = sum(p.numel() for p in router_params)
    print(
        f"Startup trainable summary -> LoRA({cfg['target_modules']}, r={cfg['lora_r']}): {n_lora:,} | "
        f"post_expert_norm: {n_enorm:,} ({len(exp_norm_params)} layers) | "
        f"router: {n_router:,} ({len(router_params)} layers) | "
        f"post_feedforward_layernorm=0 & up_proj=0 (ASSERTS OK)",
        flush=True,
    )

    # CPU BF16 snapshots for lightweight drift tracking (0 GPU VRAM overhead)
    exp_norm_init_cpu = [p.detach().to("cpu", dtype=torch.bfloat16) for p in exp_norm_params]
    router_init_cpu = [p.detach().to("cpu", dtype=torch.bfloat16) for p in router_params]

    # Load Teacher 1.1T reference CE if present
    teacher_comb_ce = None
    if os.path.exists(STEP0_CE_JSON):
        with open(STEP0_CE_JSON, "r", encoding="utf-8") as f:
            s0_meta = json.load(f)
        if "Teacher_1.1T" in s0_meta:
            teacher_comb_ce = float(s0_meta["Teacher_1.1T"]["comb_ce"])

    # Step-0 Held-Out Baseline BEFORE enabling activation checkpointing
    eval_step0 = None
    val_curve_path = f"{prefix}_val_curve.csv"
    val_rows = []
    if en_eval_toks is not None:
        if args.mode == "scout":
            print("\n[Scout Step-0 Baseline] Measuring exact held-out CE & probes before Step 1...", flush=True)
            eval_step0 = run_mini_eval(
                model, tokenizer, en_eval_toks, es_eval_toks, device, gen_chat_tokens=0, gen_plain_tokens=60
            )
            print(
                f"[Scout Step-0] EN={eval_step0['en_ce']:.4f} | ES={eval_step0['es_ce']:.4f} | "
                f"Comb={eval_step0['comb_ce']:.4f} (PPL {eval_step0['comb_ppl']:.2f}) | "
                f"<ctrl100>={ {k: round(v,3) for k,v in eval_step0['ctrl100_probs'].items()} } | "
                f"<ctrl3>={ {k: round(v,3) for k,v in eval_step0['ctrl3_probs'].items()} }",
                flush=True,
            )
        else:
            print("\n[Full Step-0 Baseline] Measuring exact held-out CE (8 EN + 8 ES) before Step 1...", flush=True)
            model.eval()
            model.config.use_cache = False
            en0, en0_ppl = eval_ce_on_tokens(model, en_eval_toks, device)
            es0, es0_ppl = eval_ce_on_tokens(model, es_eval_toks, device)
            comb0 = 0.5 * (en0 + es0)
            comb0_ppl = math.exp(comb0)
            eval_step0 = {
                "en_ce": en0, "en_ppl": en0_ppl, "es_ce": es0, "es_ppl": es0_ppl,
                "comb_ce": comb0, "comb_ppl": comb0_ppl, "ctrl100_probs": {}, "ctrl3_probs": {},
            }
            gap_str = f" | gap_vs_1.1T={comb0 - teacher_comb_ce:+.4f}" if teacher_comb_ce is not None else ""
            print(
                f"[Val @ step   0/{cfg['max_steps']}] EN={en0:.4f} (PPL {en0_ppl:.1f}) | "
                f"ES={es0:.4f} (PPL {es0_ppl:.1f}) | Comb={comb0:.4f} (PPL {comb0_ppl:.1f}){gap_str}",
                flush=True,
            )
            val_rows.append({"step": 0, "en_ce": round(en0, 5), "es_ce": round(es0, 5), "comb_ce": round(comb0, 5), "comb_ppl": round(comb0_ppl, 3)})
            with open(val_curve_path, "w", newline="", encoding="utf-8") as vf:
                vw = csv.DictWriter(vf, fieldnames=["step", "en_ce", "es_ce", "comb_ce", "comb_ppl"])
                vw.writeheader()
                vw.writerows(val_rows)

    # Clean switch back to training mode + use_cache=False + activation checkpointing
    torch.cuda.empty_cache()
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    opt_groups = []
    if lora_params:
        opt_groups.append({"name": "lora", "params": lora_params, "lr": cfg["lr_lora"]})
    if exp_norm_params:
        opt_groups.append({"name": "post_expert_norm", "params": exp_norm_params, "lr": cfg["lr_expert_norm"]})
    if router_params:
        opt_groups.append({"name": "router", "params": router_params, "lr": cfg["lr_router"]})
    all_trainable = lora_params + exp_norm_params + router_params

    optimizer = Adafactor(
        opt_groups,
        relative_step=False,
        scale_parameter=False,
        warmup_init=False,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=cfg["warmup_steps"],
        num_training_steps=cfg["max_steps"],
    )

    stream = packed_multidomain_stream(
        tokenizer, seq_len=cfg["seq_len"], skip_web_docs=args.skip_web_docs, skip_chat_docs=args.skip_chat_docs
    )
    print(f"Stream offsets: skip_web_docs={args.skip_web_docs}, skip_chat_docs={args.skip_chat_docs}", flush=True)
    csv_path = f"{prefix}_metrics.csv"
    fieldnames = [
        "step", "loss", "ppl", "grad_norm", "lr_lora", "lr_exp_norm", "lr_router",
        "enorm_rms_d", "enorm_max_d", "router_rms_d", "router_max_d", "step_time_s", "peak_vram_gb",
    ]
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()
    csv_file.flush()

    backbone = model.base_model.model.model
    lm_head = model.base_model.model.lm_head
    vocab_size = model.config.vocab_size
    assert not lm_head.weight.requires_grad

    print(
        f"\nStarting {args.mode.upper()} healing: max_steps={cfg['max_steps']}, warmup={cfg['warmup_steps']}, "
        f"seq_len={cfg['seq_len']}, grad_accum={cfg['grad_accum']} ({cfg['seq_len']*cfg['grad_accum']} tok/step), "
        f"LRs=(lora={cfg['lr_lora']:.1e}, exp_norm={cfg['lr_expert_norm']:.1e}, router={cfg['lr_router']:.1e})",
        flush=True,
    )

    loss_history, gnorm_history, loss_window = [], [], []
    gate1_ok = True
    enorm_rms_d, enorm_max_d, router_rms_d, router_max_d = 0.0, 0.0, 0.0, 0.0

    sw = int(getattr(model.config, "sliding_window", 512))
    try:
        for step in range(1, cfg["max_steps"] + 1):
            t_step = time.time()
            optimizer.zero_grad(set_to_none=True)
            step_loss_gpu = torch.zeros((), device=device, dtype=torch.float32)

            for _ in range(cfg["grad_accum"]):
                input_ids = next(stream).to(device)
                attn_ov = {"full_attention": None, "sliding_attention": None} if input_ids.shape[1] <= sw else None
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hidden_states = backbone(input_ids=input_ids, attention_mask=attn_ov, use_cache=False).last_hidden_state

                shift_hidden = hidden_states[:, :-1, :].contiguous()
                shift_labels = input_ids[:, 1:].contiguous()
                n_pred = shift_labels.numel()
                h_leaf = shift_hidden.reshape(-1, shift_hidden.shape[-1]).detach().requires_grad_(True)
                flat_lbl = shift_labels.reshape(-1)
                denom = float(n_pred * cfg["grad_accum"])

                for c_start in range(0, n_pred, args.ce_chunk):
                    c_end = min(c_start + args.ce_chunk, n_pred)
                    h_c = h_leaf[c_start:c_end].to(lm_head.weight.dtype)
                    logits_chunk = F.linear(h_c, lm_head.weight).float()
                    lbl_c = flat_lbl[c_start:c_end]
                    lse_s = torch.logsumexp(logits_chunk, dim=-1)
                    valid = lbl_c != -100
                    safe_y = lbl_c.clamp(min=0)
                    ce_tok = lse_s - logits_chunk.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
                    loss_chunk = torch.where(valid, ce_tok, torch.zeros_like(ce_tok)).sum() / denom
                    step_loss_gpu.add_(loss_chunk.detach())
                    loss_chunk.backward()
                    del h_c, logits_chunk, lbl_c, lse_s, valid, safe_y, ce_tok, loss_chunk

                shift_hidden.backward(h_leaf.grad.view_as(shift_hidden))
                del hidden_states, shift_hidden, shift_labels, h_leaf, flat_lbl, input_ids

            step_loss = float(step_loss_gpu.item())

            if not math.isfinite(step_loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {step_loss}")

            if step == 1:
                gate1_ok, _ = check_step1_gradients(model, strict=(not args.no_strict_grad_check))

            grad_norm = torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).float().item()
            if (not args.no_strict_grad_check) and args.max_grad_norm_abort > 0 and (
                not math.isfinite(grad_norm) or grad_norm > args.max_grad_norm_abort
            ):
                print(
                    f"\n[AUTO-ABORT] Step {step}: pre-clip grad_norm={grad_norm:.4f} > {args.max_grad_norm_abort} "
                    f"(loss={step_loss:.4f}). Stopping before optimizer.step()!",
                    flush=True,
                )
                check_step1_gradients(model, strict=False)
                sys.exit(3)

            optimizer.step()
            scheduler.step()

            loss_history.append(step_loss)
            gnorm_history.append(grad_norm)
            loss_window.append(step_loss)
            step_dt = time.time() - t_step

            # Compute lightweight CPU parameter drift every 5 steps and at start/end
            if step in (1, 5, 10, 15, 20, 25, cfg["max_steps"]) or (step % 10 == 0):
                enorm_rms_d, enorm_max_d = param_drift_stats(exp_norm_params, exp_norm_init_cpu)
                router_rms_d, router_max_d = param_drift_stats(router_params, router_init_cpu)

            if step <= 3 or step % cfg["log_every"] == 0 or step == cfg["max_steps"]:
                avg_loss = sum(loss_window) / len(loss_window)
                loss_window.clear()
                ppl = math.exp(avg_loss) if avg_loss < 80.0 else float("inf")
                lrs_map = {g["name"]: lr for g, lr in zip(optimizer.param_groups, scheduler.get_last_lr())}
                lr_l = lrs_map.get("lora", 0.0)
                lr_e = lrs_map.get("post_expert_norm", 0.0)
                lr_r = lrs_map.get("router", 0.0)
                peak_gb = torch.cuda.max_memory_allocated(device) / 1e9

                print(
                    f"step={step:3d}/{cfg['max_steps']} | loss={avg_loss:7.4f} | ppl={ppl:8.2f} | "
                    f"gnorm={grad_norm:6.3f} | enorm_d={enorm_rms_d:.4f}/{enorm_max_d:.3f} | "
                    f"rtr_d={router_rms_d:.4f}/{router_max_d:.3f} | "
                    f"step_t={step_dt:.1f}s | peak_vram={peak_gb:.2f} GB",
                    flush=True,
                )
                writer.writerow({
                    "step": step,
                    "loss": round(avg_loss, 6),
                    "ppl": round(ppl, 4) if math.isfinite(ppl) else "inf",
                    "grad_norm": round(grad_norm, 4),
                    "lr_lora": f"{lr_l:.6e}",
                    "lr_exp_norm": f"{lr_e:.6e}",
                    "lr_router": f"{lr_r:.6e}",
                    "enorm_rms_d": round(enorm_rms_d, 6),
                    "enorm_max_d": round(enorm_max_d, 6),
                    "router_rms_d": round(router_rms_d, 6),
                    "router_max_d": round(router_max_d, 6),
                    "step_time_s": round(step_dt, 2),
                    "peak_vram_gb": round(peak_gb, 2),
                })
                csv_file.flush()

            if cfg["save_every"] > 0 and step % cfg["save_every"] == 0 and step < cfg["max_steps"]:
                save_heal_checkpoint(model, base_model, f"{prefix}_ckpt_{step}", step, cfg)

            if cfg["eval_every"] > 0 and en_eval_toks is not None and step % cfg["eval_every"] == 0 and step < cfg["max_steps"]:
                t_ev = time.time()
                model.eval()
                model.config.use_cache = False
                ev_en, ev_en_ppl = eval_ce_on_tokens(model, en_eval_toks, device)
                ev_es, ev_es_ppl = eval_ce_on_tokens(model, es_eval_toks, device)
                ev_comb = 0.5 * (ev_en + ev_es)
                ev_comb_ppl = math.exp(ev_comb)
                d0 = ev_comb - eval_step0["comb_ce"] if eval_step0 else 0.0
                gap_str = f" | gap_vs_1.1T={ev_comb - teacher_comb_ce:+.4f}" if teacher_comb_ce is not None else ""
                print(
                    f"  [Val @ step {step:3d}/{cfg['max_steps']}] EN={ev_en:.4f} (PPL {ev_en_ppl:.1f}) | "
                    f"ES={ev_es:.4f} (PPL {ev_es_ppl:.1f}) | Comb={ev_comb:.4f} (PPL {ev_comb_ppl:.1f}) | "
                    f"Delta0={d0:+.4f}{gap_str} ({time.time()-t_ev:.1f}s)",
                    flush=True,
                )
                val_rows.append({"step": step, "en_ce": round(ev_en, 5), "es_ce": round(ev_es, 5), "comb_ce": round(ev_comb, 5), "comb_ppl": round(ev_comb_ppl, 3)})
                with open(val_curve_path, "w", newline="", encoding="utf-8") as vf:
                    vw = csv.DictWriter(vf, fieldnames=["step", "en_ce", "es_ce", "comb_ce", "comb_ppl"])
                    vw.writeheader()
                    vw.writerows(val_rows)
                torch.cuda.empty_cache()
                model.train()
    finally:
        csv_file.close()

    final_ckpt = f"{prefix}_ckpt_{cfg['max_steps']}"
    save_heal_checkpoint(model, base_model, final_ckpt, cfg["max_steps"], cfg)

    # Gate 2 & Gate 3 / Final Full Eval Report
    if en_eval_toks is not None:
        gnorm_std = statistics.stdev(gnorm_history) if len(gnorm_history) > 1 else 0.0
        gnorm_med = statistics.median(gnorm_history)
        k = min(5, max(1, len(loss_history) // 3))
        early_loss = sum(loss_history[:k]) / k
        late_loss = sum(loss_history[-k:]) / k
        enorm_rms_d, enorm_max_d = param_drift_stats(exp_norm_params, exp_norm_init_cpu)
        router_rms_d, router_max_d = param_drift_stats(router_params, router_init_cpu)

        gate2_reasons = []
        if gnorm_std < 0.01:
            gate2_reasons.append(f"gnorm pinned (std={gnorm_std:.5f})")
        if not (0.2 <= gnorm_med <= 20.0):
            gate2_reasons.append(f"gnorm median ({gnorm_med:.2f}) outside [0.2, 20.0]")
        if late_loss >= early_loss:
            gate2_reasons.append(f"no train loss drop ({early_loss:.4f} -> {late_loss:.4f})")
        if exp_norm_params and enorm_max_d < 0.001:
            gate2_reasons.append(f"post_expert_norm barely moved (max_d={enorm_max_d:.6f})")
        gate2_ok = len(gate2_reasons) == 0

        chat_max_tok = 300 if args.mode == "full" else 150
        plain_max_tok = 150 if args.mode == "full" else 100
        print(f"\n[{args.mode.upper()} Final Eval] Running exact held-out CE + Chat ({chat_max_tok} tok) & Plain ({plain_max_tok} tok)...", flush=True)
        model.gradient_checkpointing_disable()
        eval_final = run_mini_eval(
            model, tokenizer, en_eval_toks, es_eval_toks, device, gen_chat_tokens=chat_max_tok, gen_plain_tokens=plain_max_tok
        )
        if args.mode == "full":
            val_rows.append({
                "step": cfg["max_steps"],
                "en_ce": round(eval_final["en_ce"], 5),
                "es_ce": round(eval_final["es_ce"], 5),
                "comb_ce": round(eval_final["comb_ce"], 5),
                "comb_ppl": round(eval_final["comb_ppl"], 3),
            })
            with open(val_curve_path, "w", newline="", encoding="utf-8") as vf:
                vw = csv.DictWriter(vf, fieldnames=["step", "en_ce", "es_ce", "comb_ce", "comb_ppl"])
                vw.writeheader()
                vw.writerows(val_rows)

        ce_delta = eval_final["comb_ce"] - eval_step0["comb_ce"]
        ce_improved = ce_delta < -0.15
        eos0 = sum(eval_step0["ctrl100_probs"].values()) / max(len(eval_step0["ctrl100_probs"]), 1) if eval_step0["ctrl100_probs"] else 1.0
        eos1 = sum(eval_final["ctrl100_probs"].values()) / max(len(eval_final["ctrl100_probs"]), 1)
        avg_div = sum(g[3] for g in eval_final["plain_gens"]) / max(len(eval_final["plain_gens"]), 1)

        gate3_reasons = []
        if not ce_improved:
            gate3_reasons.append(f"held-out CE drop too small ({eval_step0['comb_ce']:.4f} -> {eval_final['comb_ce']:.4f}, delta={ce_delta:+.4f})")
        if eos1 > 0.40 and eos1 >= eos0:
            gate3_reasons.append(f"<ctrl100> prob remained high ({eos0:.3f} -> {eos1:.3f})")
        if avg_div < 0.35:
            gate3_reasons.append(f"low plain trigram diversity ({avg_div:.2f} < 0.35)")
        gate3_ok = len(gate3_reasons) == 0

        verdict = (
            "SANO -> listo para --mode full / lm_eval"
            if (gate1_ok and gate2_ok and gate3_ok)
            else "NO SANO -> diagnosticar antes de escalar"
        )

        report_lines = [
            f"=== SLIM-MOE-V3 SURGICAL HEALING {args.mode.upper()} REPORT ===",
            f"Model: {args.model_dir} | Steps: {cfg['max_steps']} | Runtime: {time.time() - t_start:.1f}s ({(time.time()-t_start)/3600:.2f}h)",
            f"Peak VRAM: {torch.cuda.max_memory_allocated(device)/1e9:.2f} GB",
            "",
            f"[Gate 1 - Step-1 Gradients] {'PASS' if gate1_ok else 'FAIL'}",
            f"[Gate 2 - Dynamics] {'PASS' if gate2_ok else 'FAIL'} | gnorm_med={gnorm_med:.3f}, gnorm_std={gnorm_std:.3f}, "
            f"train_loss={early_loss:.4f}->{late_loss:.4f}, enorm_d={enorm_rms_d:.4f}/{enorm_max_d:.4f}, router_d={router_rms_d:.4f}/{router_max_d:.4f}",
        ]
        if gate2_reasons:
            report_lines.append("  Gate 2 issues: " + "; ".join(gate2_reasons))
        report_lines.extend([
            f"[Gate 3 - Functional Eval (8 EN + 8 ES exact canary)] {'PASS' if gate3_ok else 'FAIL'}",
            f"  Held-out EN CE: {eval_step0['en_ce']:.4f} -> {eval_final['en_ce']:.4f} (PPL {eval_final['en_ppl']:.2f})",
            f"  Held-out ES CE: {eval_step0['es_ce']:.4f} -> {eval_final['es_ce']:.4f} (PPL {eval_final['es_ppl']:.2f})",
            f"  Combined CE:    {eval_step0['comb_ce']:.4f} -> {eval_final['comb_ce']:.4f} (Delta={ce_delta:+.4f}, PPL {eval_final['comb_ppl']:.2f})",
            f"  Token-1 <ctrl100> (enable_thinking=False): { {k: round(v,3) for k,v in eval_final['ctrl100_probs'].items()} }",
            f"  Token-1 <ctrl3>   (tool-call check):       { {k: round(v,3) for k,v in eval_final['ctrl3_probs'].items()} }",
            f"  Avg plain trigram diversity: {avg_div:.3f}",
        ])
        if teacher_comb_ce is not None:
            report_lines.append(
                f"  vs Teacher 1.1T ({teacher_comb_ce:.4f}): remaining gap = {eval_final['comb_ce'] - teacher_comb_ce:+.4f} nats"
            )
        if val_rows:
            report_lines.append("\n--- Held-Out CE Trajectory ---")
            for vr in val_rows:
                report_lines.append(
                    f"  step={vr['step']:3d} | EN={vr['en_ce']:.4f} | ES={vr['es_ce']:.4f} | Comb={vr['comb_ce']:.4f} (PPL {vr['comb_ppl']:.2f})"
                )
        if gate3_reasons:
            report_lines.append("  Gate 3 issues: " + "; ".join(gate3_reasons))

        report_lines.append(f"\n--- Chat Template Samples (enable_thinking=False, max_new_tokens={chat_max_tok}, temp=0.2) ---")
        for label, top3_str, ntok, tps, div, text in eval_final["chat_gens"]:
            report_lines.append(f"[{label} | top3=({top3_str}) | {ntok} tok ({tps:.2f} tok/s) | div={div:.2f}]\n{text}\n")

        report_lines.append(f"--- Plain Prompt Samples (max_new_tokens={plain_max_tok}, temp=0.2) ---")
        for label, prompt, text, div, tps in eval_final["plain_gens"]:
            report_lines.append(f"[{label} | {tps:.2f} tok/s | div={div:.2f}] {prompt} -> {text}")

        report_lines.extend(["", f"VEREDICTO FINAL: {verdict}", ""])
        report_txt = "\n".join(report_lines)
        print("\n" + report_txt, flush=True)
        with open(f"{prefix}_report.txt", "w", encoding="utf-8") as f:
            f.write(report_txt)
        print(f"Saved report to {prefix}_report.txt", flush=True)

    print(f"Finished {args.mode.upper()} in {time.time()-t_start:.1f}s | CSV: {csv_path} | Ckpt: {final_ckpt}", flush=True)


if __name__ == "__main__":
    main()
