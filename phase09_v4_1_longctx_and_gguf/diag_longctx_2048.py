"""
5-Minute Long-Context (`0..2048`) Diagnostic + Real 158B `B3x512` / `B1x2048` VRAM & Speed Check
on `Ergo-158B-SlimMoE-v4` + `v4_prep/heal_v4_thinking_ckpt_50` using the new native HIP extension
(`ergo_hip_mxfp4.pyd`) and AOTriton Flash/Efficient SDPA.

What this single GPU session measures with ZERO weight mutations saved to disk:
  1. Builds (once) & persists a strictly disjoint long-context held-out canary:
     `v4_prep/long_canary_2048.pt` (`16 x 2048 = 32,768` tok: 6 continuous EN docs + 6 continuous ES docs
     + 4 continuous Code files, each a single uncut document >= 2048 tok, 0 pad, deep fresh dataset skips).
  2. Verifies exact HIP+AOTriton parity on the original `512`-tok `live_canary_tokens.pt`
     (reference `ckpt_50`: `EN 3.1605 / ES 3.1687 / Comb 3.1646`).
  3. Measures exact FP32 per-position CE on `long_canary_2048.pt` across 4 exact 512-token windows:
       `[0..512)` | `[512..1024)` | `[1024..1536)` | `[1536..2048)`
     broken down by EN, ES, Code, and Combined (revealing directly whether the 16 Global NoPE layers
     improve or degrade beyond `local_attention_window = 512`!).
  4. Runs a REAL full-158B 1-step training check (GC ON + Adafactor states materialized, in-memory only)
     timing & measuring exact peak VRAM inside `99.74 GiB` VGM for:
       - `B3 x 512` KL anchor (`1,536` tok, exact `teacher_top64_logits_1M.safetensors`)
       - `B1 x 1024` long sequence (`1,024` tok)
       - `B1 x 2048` long sequence (`2,048` tok)
       - Combined `B3x512 + B1x2048` optimizer step!

Saves structured results to `v4_prep/diag_longctx_2048_results.json` and `.md`.
"""

import gc
import json
import math
import os
import sys
import time

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V4_PREP_DIR)
V3_PREP_DIR = os.path.join(WORKSPACE_DIR, "v3_prep")

sys.path.insert(0, V4_PREP_DIR)
# Import ergo_v4_modules BEFORE torch so TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 is active!
from ergo_v4_modules import (
    Int8Linear,
    _ERGO_HIP_MXFP4,
    chunked_kl_ce_loss_backward,
    chunked_sft_ce_loss_backward,
    load_ergo_v4_model,
    sdpa_causal_mask_override,
)

import torch
import torch.nn.functional as F
from datasets import load_dataset
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors
from transformers import Adafactor, AutoTokenizer

MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-158b-slim-moe-v4")
CKPT_DIR = os.path.join(V4_PREP_DIR, "heal_v4_thinking_ckpt_50")
KL_PATH = os.path.join(V4_PREP_DIR, "teacher_top64_logits_1M.safetensors")
LIVE_CANARY_PATH = os.path.join(V3_PREP_DIR, "live_canary_tokens.pt")
LONG_CANARY_PATH = os.path.join(V4_PREP_DIR, "long_canary_2048.pt")
OUT_JSON = os.path.join(V4_PREP_DIR, "diag_longctx_2048_results.json")
OUT_MD = os.path.join(V4_PREP_DIR, "diag_longctx_2048_report.md")


def build_or_load_long_canary(tokenizer) -> dict:
    if os.path.exists(LONG_CANARY_PATH):
        data = torch.load(LONG_CANARY_PATH, map_location="cpu", weights_only=False)
        if data["tokens"].shape == (16, 2048):
            print(f"[Long Canary] Loaded cached {LONG_CANARY_PATH} {tuple(data['tokens'].shape)}", flush=True)
            return data

    print("[Long Canary] Building fresh strictly disjoint 16 x 2048 single-document canary (CPU)...", flush=True)
    t0 = time.time()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def collect_single_docs(ds_name, subset, split, field, skip, n_need, min_chars=7500):
        ds = load_dataset(ds_name, name=subset, split=split, streaming=True) if subset else load_dataset(ds_name, split=split, streaming=True)
        it = iter(ds)
        for _ in range(skip):
            next(it)
        seqs = []
        for row in it:
            txt = (row.get(field) or "").strip()
            if len(txt) < min_chars:
                continue
            ids = tokenizer.encode(txt, add_special_tokens=False)
            if len(ids) >= 2048:
                sl = ids[:2048]
                if pad_id not in sl:
                    seqs.append(sl)
                    if len(seqs) >= n_need:
                        break
        assert len(seqs) == n_need, f"Got {len(seqs)} < {n_need} long docs from {ds_name}"
        return seqs

    en_seqs = collect_single_docs("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", skip=35000, n_need=6, min_chars=8000)
    es_seqs = collect_single_docs("HuggingFaceFW/fineweb-2", "spa_Latn", "train", "text", skip=35000, n_need=6, min_chars=8000)
    code_seqs = collect_single_docs("codeparrot/codeparrot-clean", None, "train", "content", skip=15000, n_need=4, min_chars=6500)

    all_seqs = en_seqs + es_seqs + code_seqs
    domains = ["en"] * 6 + ["es"] * 6 + ["code"] * 4
    tok_tensor = torch.tensor(all_seqs, dtype=torch.int32)
    assert tok_tensor.shape == (16, 2048)
    assert int((tok_tensor == pad_id).sum().item()) == 0

    data = {"tokens": tok_tensor, "domains": domains, "seq_len": 2048, "n_en": 6, "n_es": 6, "n_code": 4}
    torch.save(data, LONG_CANARY_PATH)
    print(f"[Long Canary] Saved {LONG_CANARY_PATH} (6 EN + 6 ES + 4 Code, uncut 2048-tok docs, 0 pad) in {time.time()-t0:.1f}s", flush=True)
    return data


@torch.no_grad()
def eval_per_position_nll(model, tokens_2d: torch.Tensor, device: torch.device, sliding_window: int = 512, chunk: int = 256) -> torch.Tensor:
    """
    Returns exact FP32 per-position NLL tensor of shape `[N_seq, S - 1]` (predicting token `t+1` from `0..t`)
    using chunked `lm_head` projection so peak VRAM stays tiny even at `S = 2048`.
    """
    model.eval()
    model.config.use_cache = False
    backbone = model.model
    embed_mod = model.model.embed_tokens
    lm_head = model.lm_head
    vocab_size = model.config.vocab_size

    N, S = tokens_2d.shape
    attn_ov = sdpa_causal_mask_override(S, sliding_window)
    nll_mat = torch.empty((N, S - 1), dtype=torch.float32)

    for i in range(N):
        tok_cpu = tokens_2d[i : i + 1].long()
        inputs_embeds = embed_mod(tok_cpu)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden = backbone(inputs_embeds=inputs_embeds, attention_mask=attn_ov, use_cache=False).last_hidden_state
        shift_h = hidden[:, :-1, :].contiguous()       # [1, S-1, H]
        shift_y = tok_cpu[:, 1:].to(device)            # [1, S-1]
        row_nll = []
        for c0 in range(0, S - 1, chunk):
            c1 = min(c0 + chunk, S - 1)
            lg = F.linear(shift_h[:, c0:c1, :].to(lm_head.weight.dtype), lm_head.weight).float()
            loss_tok = F.cross_entropy(lg.reshape(-1, vocab_size), shift_y[:, c0:c1].reshape(-1), reduction="none")
            row_nll.append(loss_tok.cpu())
            del lg, loss_tok
        nll_mat[i] = torch.cat(row_nll, dim=0)
        del tok_cpu, inputs_embeds, hidden, shift_h, shift_y
    return nll_mat


def attach_and_load_ckpt(model, ckpt_dir: str):
    with open(os.path.join(ckpt_dir, "heal_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    r, alpha = int(meta["lora_r"]), float(meta["lora_alpha"])
    l0 = model.model.layers[0]
    for ap in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.down_proj"):
        l0.get_submodule(ap).enable_lora(r=r, alpha=alpha)
    for l in range(1, len(model.model.layers)):
        ly = model.model.layers[l]
        for ap in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.shared_experts.down_proj"):
            ly.get_submodule(ap).enable_lora(r=r, alpha=alpha)
    sd = load_safetensors(os.path.join(ckpt_dir, "v4_healed_params.safetensors"), device="cpu")
    p_map = dict(model.named_parameters())
    for k, v in sd.items():
        p_map[k].data.copy_(v.to(device=p_map[k].device, dtype=p_map[k].dtype))
    print(f"[Ckpt] Restored {len(sd)} FP32 tensors (r={r}, alpha={alpha}) from {ckpt_dir}", flush=True)
    return r, alpha


def main():
    t0 = time.time()
    assert torch.cuda.is_available(), "ROCm GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    total_vgm_gib = props.total_memory / (1024 ** 3)
    print(
        f"=== Ergo-158B-SlimMoE-v4 Long-Context (0..2048) + Real 158B VRAM Diagnostic ===\n"
        f"GPU: {props.name} ({total_vgm_gib:.2f} GiB VGM) | HIP ext loaded: {_ERGO_HIP_MXFP4 is not None} | "
        f"AOTRITON={os.environ.get('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL')}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    long_data = build_or_load_long_canary(tokenizer)

    # 1. Load full 158B model + ckpt_50
    torch.cuda.reset_peak_memory_stats(device)
    model, cfg = load_ergo_v4_model(MODEL_DIR, device=device, int8_skeleton=True, cpu_embed=True, verbose=True)
    sliding_window = int(getattr(cfg, "sliding_window", getattr(cfg, "local_attention_window", 512)))
    attach_and_load_ckpt(model, CKPT_DIR)

    # 2. Parity check on original 512-tok live_canary_tokens.pt (HIP + AOTriton vs pure-PyTorch ckpt_50 baseline)
    cd512 = torch.load(LIVE_CANARY_PATH, map_location="cpu", weights_only=True)
    tok512 = cd512["tokens"].long()
    n_en_512 = int(cd512["n_en"])
    t_512 = time.time()
    nll512 = eval_per_position_nll(model, tok512, device, sliding_window=sliding_window)
    dt_512 = time.time() - t_512
    en512 = float(nll512[:n_en_512].mean().item())
    es512 = float(nll512[n_en_512:].mean().item())
    comb512 = 0.5 * (en512 + es512)
    print(
        f"\n[1. Parity Check 512-tok Canary (16x512 in {dt_512:.1f}s)] "
        f"EN={en512:.4f} | ES={es512:.4f} | Comb={comb512:.4f} (PPL {math.exp(comb512):.2f}) | "
        f"ES-EN={es512-en512:+.4f} | delta_vs_task1825_purePyTorch={comb512 - 3.16462:+.5f}",
        flush=True,
    )

    # 3. Long-context per-position CE curve on 16 x 2048 uncut docs
    tok2048 = long_data["tokens"].long()
    domains = long_data["domains"]
    t_2048 = time.time()
    nll2048 = eval_per_position_nll(model, tok2048, device, sliding_window=sliding_window)
    dt_2048 = time.time() - t_2048
    eval_peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

    # Windows on target position (nll2048[:, p] is NLL of predicting token p+1, so p=0..510 is tokens 1..511, etc.)
    windows = [
        ("0..512", 0, 511),
        ("512..1024", 511, 1023),
        ("1024..1536", 1023, 1535),
        ("1536..2048", 1535, 2047),
        ("512..2048_all", 511, 2047),
        ("0..2048_full", 0, 2047),
    ]
    groups = {
        "EN (6)": [i for i, d in enumerate(domains) if d == "en"],
        "ES (6)": [i for i, d in enumerate(domains) if d == "es"],
        "Code (4)": [i for i, d in enumerate(domains) if d == "code"],
        "ALL (16)": list(range(len(domains))),
    }
    pos_table = {}
    print(f"\n[2. Per-Position Held-Out CE on 16 x 2048 Uncut Docs ({dt_2048:.1f}s, eval peak={eval_peak_gib:.2f} GiB)]", flush=True)
    header = f"{'Domain':10s} | {'0..512':>8s} | {'512..1024':>9s} | {'1024..1536':>10s} | {'1536..2048':>10s} | {'Delta(512->2048)':>16s} | {'Full 2048':>9s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for gname, idxs in groups.items():
        sub = nll2048[idxs]
        row = {wname: float(sub[:, a:b].mean().item()) for wname, a, b in windows}
        row["delta_512_vs_0"] = row["512..1024"] - row["0..512"]
        row["delta_tail_vs_0"] = row["1536..2048"] - row["0..512"]
        row["delta_long_vs_0"] = row["512..2048_all"] - row["0..512"]
        pos_table[gname] = row
        print(
            f"{gname:10s} | {row['0..512']:8.4f} | {row['512..1024']:9.4f} | {row['1024..1536']:10.4f} | "
            f"{row['1536..2048']:10.4f} | {row['delta_long_vs_0']:+16.4f} | {row['0..2048_full']:9.4f}",
            flush=True,
        )

    # Also inspect boundary jump right around token 512: [448..511] vs [512..575] (immediate SWA cutoff effect!)
    pre_cut = float(nll2048[:, 447:511].mean().item())
    post_cut = float(nll2048[:, 511:575].mean().item())
    print(f"\n  [Immediate SWA=512 Boundary Check] pos 448..511 CE={pre_cut:.4f} -> pos 512..575 CE={post_cut:.4f} (jump={post_cut - pre_cut:+.4f})", flush=True)

    # 4. Real Full-158B Training VRAM & Speed Check (GC ON + Adafactor states materialized, NOTHING saved!)
    print("\n[3. Real Full-158B Training VRAM & Timing Check (GC ON + Adafactor, in-memory only)]", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    lora_params, exp_norm_params = [], []
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad_(True)
            lora_params.append(p)
        elif "post_expert_norm.weight" in name:
            p.requires_grad_(True)
            exp_norm_params.append(p)
    all_trainable = lora_params + exp_norm_params
    optimizer = Adafactor(
        [{"params": lora_params, "lr": 1e-6}, {"params": exp_norm_params, "lr": 1e-6}],
        relative_step=False, scale_parameter=False, warmup_init=False,
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    backbone = model.model
    embed_mod = model.model.embed_tokens
    lm_head = model.lm_head

    kl_handle = safe_open(KL_PATH, framework="pt", device="cpu")
    sl_tokens = kl_handle.get_slice("tokens")
    sl_t_idx = kl_handle.get_slice("top64_idx")
    sl_t_lg = kl_handle.get_slice("top64_logits")
    sl_t_lse = kl_handle.get_slice("logsumexp")

    train_checks = {}

    def run_check(label, fn):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        t_c = time.perf_counter()
        try:
            fn()
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t_c
            peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            cur = torch.cuda.memory_allocated(device) / (1024 ** 3)
            margin = total_vgm_gib - peak
            print(f"  [{label:26s}] PASS | time={dt:6.2f}s | peak={peak:6.2f} GiB (margin {margin:+5.2f} GiB) | post={cur:5.2f} GiB", flush=True)
            return {"status": "PASS", "time_s": round(dt, 2), "peak_gib": round(peak, 3), "margin_gib": round(margin, 3)}
        except torch.cuda.OutOfMemoryError as e:
            print(f"  [{label:26s}] OOM! {str(e)[:120]}", flush=True)
            return {"status": "OOM", "error": str(e)[:200]}
        finally:
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()

    def _kl_b3():
        tok_cpu = sl_tokens[660:663].long()
        t_idx = sl_t_idx[660:663, :-1, :].long()
        t_lg = sl_t_lg[660:663, :-1, :].float()
        t_lse = sl_t_lse[660:663, :-1].float()
        emb = embed_mod(tok_cpu).detach().requires_grad_(True)
        ov = sdpa_causal_mask_override(tok_cpu.shape[1], sliding_window)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = backbone(inputs_embeds=emb, attention_mask=ov, use_cache=False).last_hidden_state
        chunked_kl_ce_loss_backward(
            h[:, :-1, :].contiguous(), tok_cpu[:, 1:].contiguous(), t_idx, t_lg, t_lse, lm_head,
            alpha_kl=0.7, denom=float(511 * 4), ce_chunk=128, device=device,
        )
        del tok_cpu, t_idx, t_lg, t_lse, emb, h

    def _ce_long(seq_len):
        tok_cpu = tok2048[0:1, :seq_len].long()
        emb = embed_mod(tok_cpu).detach().requires_grad_(True)
        ov = sdpa_causal_mask_override(seq_len, sliding_window)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = backbone(inputs_embeds=emb, attention_mask=ov, use_cache=False).last_hidden_state
        chunked_sft_ce_loss_backward(
            h[:, :-1, :].contiguous(), tok_cpu[:, 1:].contiguous(), lm_head,
            scale=1.0 / float((seq_len - 1) * 4), ce_chunk=128, device=device,
        )
        del tok_cpu, emb, h

    def _combo_b3_plus_2048():
        _kl_b3()
        _ce_long(2048)
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        optimizer.step()

    # Warmup / materialize Adafactor state via B3x512 + step first, then measure clean timings!
    train_checks["B3x512_KL_cold"] = run_check("B3x512 KL (cold)", lambda: (_kl_b3(), optimizer.step()))
    train_checks["B3x512_KL_warm"] = run_check("B3x512 KL (warm+opt)", _kl_b3)
    train_checks["B1x1024_CE_warm"] = run_check("B1x1024 CE (warm+opt)", lambda: _ce_long(1024))
    train_checks["B1x2048_CE_warm"] = run_check("B1x2048 CE (warm+opt)", lambda: _ce_long(2048))
    train_checks["STEP_B3x512_plus_B1x2048"] = run_check("FULL STEP B3x512+B1x2048", _combo_b3_plus_2048)

    del kl_handle
    total_min = (time.time() - t0) / 60.0

    results = {
        "ckpt": CKPT_DIR,
        "hip_ext": _ERGO_HIP_MXFP4 is not None,
        "aotriton": os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"),
        "total_vgm_gib": round(total_vgm_gib, 3),
        "parity_512": {
            "en_ce": round(en512, 5), "es_ce": round(es512, 5), "comb_ce": round(comb512, 5),
            "es_en_gap": round(es512 - en512, 5), "delta_vs_task1825": round(comb512 - 3.16462, 5),
            "time_s": round(dt_512, 2),
        },
        "long_2048_ce": pos_table,
        "swa_boundary_512": {
            "pos_448_511": round(pre_cut, 5), "pos_512_575": round(post_cut, 5),
            "jump": round(post_cut - pre_cut, 5),
        },
        "eval_2048_time_s": round(dt_2048, 2),
        "eval_peak_gib": round(eval_peak_gib, 3),
        "train_checks_158b": train_checks,
        "runtime_min": round(total_min, 2),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    md = [
        "# Diagnóstico Long-Context (`0..2048`) + VRAM Real 158B (`ckpt_50`, HIP + AOTriton)",
        "",
        f"- **Checkpoint:** `{CKPT_DIR}` | **HIP ext:** `{_ERGO_HIP_MXFP4 is not None}` | **Runtime total:** `{total_min:.1f} min`",
        f"- **Paridad 512 (`live_canary_tokens.pt`, `{dt_512:.1f}s`):** `EN {en512:.4f} / ES {es512:.4f} / Comb {comb512:.4f}` (`Δ vs pure-PyTorch baseline = {comb512 - 3.16462:+.5f}`)",
        "",
        f"## 1. Curva CE por Posición (`16 × 2048` documentos continuos, `{dt_2048:.1f}s`, pico `{eval_peak_gib:.2f} GiB`)",
        "",
        "| Dominio | `0..512` | `512..1024` | `1024..1536` | `1536..2048` | `Δ (512..2048 vs 0..512)` | Full `0..2048` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for gname, row in pos_table.items():
        md.append(
            f"| **{gname}** | `{row['0..512']:.4f}` | `{row['512..1024']:.4f}` | `{row['1024..1536']:.4f}` | "
            f"`{row['1536..2048']:.4f}` | **`{row['delta_long_vs_0']:+.4f}`** | `{row['0..2048_full']:.4f}` |"
        )
    md.extend([
        "",
        f"- **Salto exacto en la frontera SWA (`local_attention_window=512`):** `pos 448..511 = {pre_cut:.4f}` → `pos 512..575 = {post_cut:.4f}` (`Δ = {post_cut - pre_cut:+.4f}`)",
        "",
        "## 2. Test Real de Entrenamiento sobre el 158B Completo (`GC=ON` + `Adafactor` vivo)",
        "",
        "| Configuración | Estado | Tiempo | Pico VRAM | Margen libre (`99.74 GiB`) |",
        "|---|:---:|---:|---:|---:|",
    ])
    for k, v in train_checks.items():
        if v["status"] == "PASS":
            md.append(f"| `{k}` | PASS | `{v['time_s']:.2f} s` | **`{v['peak_gib']:.2f} GiB`** | `{v['margin_gib']:+.2f} GiB` |")
        else:
            md.append(f"| `{k}` | OOM | — | — | — |")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"\n=== DONE in {total_min:.1f} min | Saved -> {OUT_MD} & {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
