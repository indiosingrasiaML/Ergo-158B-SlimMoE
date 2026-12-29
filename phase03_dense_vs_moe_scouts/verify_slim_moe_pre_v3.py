"""
Pre-Flight Verification Suite for `Ergo-48B-SlimMoE-v3` (`verify_slim_moe_pre_v3.py`).

Two-Phase Gated Verification (NO 64-layer assembly launched):
  PHASE A (0 downloads, uses persistent `l32_shard_cache/` + `canary_L32.pt`):
    - A1: Full 64-layer master anatomy (config + index), train vs val domain/EffRank audit
          (unaliased random-seeded EffRank + decoded sequence domains), relu^2 sparsity &
          top-k energy retention curve, 256-expert traffic stats, and H1/H2 Jaccard stability.
    - A2: Neuron selection criteria (`L2_RMS`, `NormAware_L2`, `L1_abs`, `Ortho_Vk_NormAware`,
          `Blend_50_50`) at `d_keep=96` (`scale_only`), including `zero_act_rate` on `val`.
    - A3: Exact Pre-RMSNorm closed-form Ridge `96x96` per expert (weighted by post-RMSNorm
          sensitivity `w_tilde = w_e / (RMS(o_e_full) + eps)`, solved in CPU FP64) across
          `lam_rel in [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.3, 1.0]` with cold-expert safeguards,
          plus global `alpha_post` and per-expert `c_e` folded into `post_expert_norm.weight`.
          Conditional 1-epoch `Ridge + light_ft` only if best Ridge > 0.135 va_MSE or > 0.85 va_perp.
    - A4: Data convergence curve (`25% / 50% / 100%` of train).
    - A5: `d_keep in {64, 80, 88, 96, 112}` sweep + exact full-model parameter/GB/GiB/KV-cache
          budget and real `torch.cuda.mem_get_info()`.
    - A6: Drift stress test (5/10/20% Gaussian noise on `X_val` + router flip rate),
          EN vs ES & BOS(0..3) vs rest breakdown, and BF16 roundtrip fidelity.

  PHASE B (gated on clean Phase A; downloads ONLY L02 & L63 into `extrema_cache/`):
    - B1: Parity check (< 1e-3) and winning recipe (`scale_only`, `Ridge`, `Ridge + c_e`) on L02 & L63.
    - B2: `config.json` audit, real native `ErgoDecoderLayer(moe_intermediate_size=96)` `strict=True`
          load & numerical parity (< 1e-4), and real `gfx1151` speed micro-benchmark:
          Prefill (1x512), native Decode (1x1), and `torch.bmm` 8-expert batched Decode prototype.

Outputs:
  - `v2_1_prep/scout/pre_v3_verification.csv`
  - `v2_1_prep/scout/pre_v3_verification.json`
"""

import argparse
import csv
import gc
import json
import math
import os
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.models.ergo.configuration_ergo import ErgoConfig
from transformers.models.ergo.modeling_ergo import ErgoDecoderLayer, ErgoRotaryEmbedding

SCOUT_DIR = os.path.dirname(os.path.abspath(__file__))
V2_1_PREP_DIR = os.path.dirname(SCOUT_DIR)
WORKSPACE_DIR = os.path.dirname(V2_1_PREP_DIR)

META_DIR = os.path.join(V2_1_PREP_DIR, "ergo_meta")
CALIB_TOKENS_PATH = os.path.join(V2_1_PREP_DIR, "calib_tokens.pt")
TOKENIZER_DIR = os.path.join(WORKSPACE_DIR, "ergo-48b-dense-v2.1")
CACHE_DIR = os.path.join(SCOUT_DIR, "teacher_cache")
L32_SHARD_DIR = os.path.join(SCOUT_DIR, "l32_shard_cache")
EXTREMA_DIR = os.path.join(SCOUT_DIR, "extrema_cache")
OUT_CSV = os.path.join(SCOUT_DIR, "pre_v3_verification.csv")
OUT_JSON = os.path.join(SCOUT_DIR, "pre_v3_verification.json")

REPO_ID = "Amazon-FMR/Ergo"

FP4_E2M1_VALS = [
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
   -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def load_weight_map() -> dict:
    with open(os.path.join(META_DIR, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
        return json.load(f)["weight_map"]


def load_raw_config() -> dict:
    with open(os.path.join(META_DIR, "config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def load_ergo_config(override_inter_dim: int | None = None) -> ErgoConfig:
    raw = load_raw_config()
    raw.pop("quantization_config", None)
    if override_inter_dim is not None:
        raw["moe_intermediate_size"] = override_inter_dim
    return ErgoConfig(**raw)


def ensure_layer_shard(weight_map: dict, layer_idx: int, target_dir: str) -> str:
    os.makedirs(target_dir, exist_ok=True)
    shards = sorted({v for k, v in weight_map.items() if k.startswith(f"layers.{layer_idx}.")})
    assert len(shards) == 1, f"Expected 1 shard for layers.{layer_idx}, got {shards}"
    shard_name = shards[0]
    local_path = os.path.join(target_dir, shard_name)
    if os.path.exists(local_path) and os.path.getsize(local_path) > 1_000_000_000:
        print(f"  [Cache Hit] L{layer_idx:02d} shard: {local_path} ({os.path.getsize(local_path)/1e9:.2f} GB)", flush=True)
        return local_path
    print(f"  [Downloading] L{layer_idx:02d} shard {shard_name} -> {target_dir} ...", flush=True)
    t0 = time.time()
    dl = hf_hub_download(
        repo_id=REPO_ID,
        filename=shard_name,
        local_dir=target_dir,
        cache_dir=os.path.join(target_dir, "_hf_cache"),
    )
    print(f"  Downloaded {shard_name} ({os.path.getsize(dl)/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)
    return dl


@torch.no_grad()
def dequantize_mxfp4_to_fp8(packed_u8: torch.Tensor, scale_u8: torch.Tensor, device: torch.device, chunk_size: int = 32):
    lut = torch.tensor(FP4_E2M1_VALS, dtype=torch.bfloat16, device=device)
    E, Out, HalfIn = packed_u8.shape
    out_tensor = torch.empty((E, Out, HalfIn * 2), dtype=torch.float8_e4m3fn, device=device)
    for start in range(0, E, chunk_size):
        end = min(start + chunk_size, E)
        p_c = packed_u8[start:end].to(device)
        s_c = scale_u8[start:end].to(device)
        low = (p_c & 0x0F).to(torch.int32)
        high = ((p_c >> 4) & 0x0F).to(torch.int32)
        exp_scales = torch.ldexp(
            torch.ones_like(s_c, dtype=torch.bfloat16), s_c.to(torch.int32) - 127
        ).repeat_interleave(32, dim=-1)
        out_tensor[start:end, :, 0::2] = (lut[low] * exp_scales[:, :, 0::2]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out_tensor[start:end, :, 1::2] = (lut[high] * exp_scales[:, :, 1::2]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        del p_c, s_c, low, high, exp_scales
    torch.cuda.empty_cache()
    return out_tensor


@torch.no_grad()
def load_teacher_layer_weights(shard_path: str, layer_idx: int, device: torch.device):
    ff_prefix = f"layers.{layer_idx}.feed_forward."
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        up_p = f.get_tensor(ff_prefix + "up_proj")
        up_s = f.get_tensor(ff_prefix + "up_proj_scale")
        down_p = f.get_tensor(ff_prefix + "down_proj")
        down_s = f.get_tensor(ff_prefix + "down_proj_scale")
        exp_norm = f.get_tensor(ff_prefix + "expert_output_norm.scale").float().to(device)
        gate_kernel = f.get_tensor(ff_prefix + "gate_kernel").float().to(device)
        router_bias = f.get_tensor(ff_prefix + "router_bias").float().to(device)
    w_up_fp8 = dequantize_mxfp4_to_fp8(up_p, up_s, device)
    w_dn_fp8 = dequantize_mxfp4_to_fp8(down_p, down_s, device)
    del up_p, up_s, down_p, down_s
    return w_up_fp8, w_dn_fp8, exp_norm, gate_kernel, router_bias


@torch.no_grad()
def native_route(x_bf16: torch.Tensor, gate_kernel: torch.Tensor, router_bias: torch.Tensor, top_k: int, routed_scale: float):
    with torch.amp.autocast("cuda", enabled=False):
        scores = (x_bf16.float() @ gate_kernel.float()).sigmoid()
        topk_idx = (scores + router_bias.float().unsqueeze(0)).topk(top_k, dim=-1, sorted=False).indices
        topk_w = scores.gather(1, topk_idx)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20) * routed_scale
    return topk_idx, topk_w, scores


@torch.no_grad()
def compute_eff_rank(h_cpu: torch.Tensor, mode: str = "random", seed: int = 123, n_samples: int = 512) -> tuple[float, float]:
    """
    Compute (H_rms, EffRank).
    `mode='random'` avoids power-of-two stride aliasing with seq_len=512 (position-0 BOS sink bias).
    """
    flat = h_cpu.reshape(-1, h_cpu.shape[-1])
    if mode == "strided":
        step = max(1, flat.shape[0] // n_samples)
        sample = flat[::step][:n_samples].float()
    else:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(flat.shape[0], generator=g)[: min(n_samples, flat.shape[0])]
        sample = flat[idx].float()
    h_rms = float(sample.pow(2).mean().sqrt().item())
    centered = sample - sample.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(centered)
    p = sv.pow(2)
    p = p / (p.sum() + 1e-12)
    eff_rank = float(math.exp(-(p * (p + 1e-12).log()).sum().item()))
    return h_rms, eff_rank


@torch.no_grad()
def fit_train_pca_basis(y_tr_cpu: torch.Tensor, k: int, device: torch.device, max_rows: int = 16384) -> torch.Tensor:
    n = y_tr_cpu.shape[0]
    step = max(1, n // max_rows)
    sample = y_tr_cpu[::step][:max_rows].to(device=device, dtype=torch.float32)
    _, _, V = torch.pca_lowrank(sample, q=k, center=False, niter=4)
    v_k, _ = torch.linalg.qr(V[:, :k], mode="reduced")
    del sample, V
    torch.cuda.empty_cache()
    return v_k.contiguous()


def project_perp(t: torch.Tensor, v_k: torch.Tensor) -> torch.Tensor:
    return t - (t @ v_k) @ v_k.T


def classify_sequence_domain(text: str) -> str:
    """Lightweight heuristic classifier for decoded calibration sequences (EN/ES/Chat/Code/Math/OtherLang)."""
    if "<ctrl99>" in text or "<ctrl100>" in text or "User:" in text[:80] or "Assistant:" in text[:200]:
        return "Chat"
    if re.search(r"[\u4e00-\u9fff\u3040-\u30ff]", text):
        return "ZH/JA"
    code_hits = sum(text.count(tok) for tok in ("def ", "import ", "return ", "function ", "class ", "#include", "=>", "});"))
    if code_hits >= 3:
        return "Code"
    math_hits = sum(text.count(tok) for tok in ("\\frac", "\\begin", "\\sum", "\\int", "Theorem", "Proof", "$$"))
    if math_hits >= 2:
        return "Math"
    low = " " + text.lower() + " "
    es_hits = sum(low.count(w) for w in (" que ", " los ", " las ", " del ", " para ", " con ", " una ", " por ", " está ", " también "))
    fr_de_hits = sum(low.count(w) for w in (" les ", " des ", " une ", " dans ", " pour ", " der ", " die ", " und ", " das ", " ist "))
    en_hits = sum(low.count(w) for w in (" the ", " and ", " that ", " with ", " for ", " this ", " from ", " are "))
    if es_hits >= 4 and es_hits > en_hits and es_hits >= fr_de_hits:
        return "ES"
    if fr_de_hits >= 4 and fr_de_hits > en_hits:
        return "FR/DE"
    return "EN"


@torch.no_grad()
def verify_teacher_parity(
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    w_up_fp8: torch.Tensor,
    w_dn_fp8: torch.Tensor,
    exp_norm: torch.Tensor,
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    config: ErgoConfig,
    device: torch.device,
) -> float:
    H = x_va.shape[-1]
    top_k = config.num_experts_per_tok
    scale = float(config.moe_routed_scaling_factor)
    eps = config.rms_norm_eps
    g_err, g_ref = 0.0, 0.0
    for s0 in range(0, x_va.shape[0], 2048):
        s1 = min(s0 + 2048, x_va.shape[0])
        xc = x_va[s0:s1].to(device=device, dtype=torch.bfloat16)
        yc = y_va[s0:s1].to(device=device, dtype=torch.float32)
        topk_idx, topk_w, _ = native_route(xc, gate_kernel, router_bias, top_k, scale)
        acc = torch.zeros((xc.shape[0], H), device=device, dtype=torch.float32)
        for e_t in torch.unique(topk_idx.reshape(-1)):
            e = int(e_t.item())
            ti, kp = torch.where(topk_idx == e)
            if ti.numel() == 0:
                continue
            h_e = F.relu(F.linear(xc[ti], w_up_fp8[e].to(torch.bfloat16))).pow(2)
            o_e = F.linear(h_e, w_dn_fp8[e].to(torch.bfloat16))
            o_n = F.rms_norm(o_e.float(), (H,), eps=eps) * exp_norm[e]
            acc.index_add_(0, ti, o_n * topk_w[ti, kp].unsqueeze(-1))
        g_err += float((acc - yc).pow(2).sum().item())
        g_ref += float(yc.pow(2).sum().item())
        del xc, yc, topk_idx, topk_w, acc
    return g_err / max(g_ref, 1e-12)


# ======================================================================================
# SLIMMED 256-EXPERT EVALUATOR (exact native ErgoExpertNorm math)
# ======================================================================================
@torch.no_grad()
def forward_slimmed_256(
    x_bf16: torch.Tensor,
    w_up: torch.Tensor,         # [256, d_k, H] (FP32 or BF16)
    w_dn: torch.Tensor,         # [256, H, d_k] (FP32 or BF16)
    exp_norm: torch.Tensor,     # [256, H] FP32/BF16
    gate_kernel: torch.Tensor,  # [H, 256]
    router_bias: torch.Tensor,  # [256]
    top_k: int,
    routed_scale: float,
    eps: float,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, int, int, torch.Tensor]:
    """
    Returns `(y_out_fp32, zero_act_pairs, total_pairs, topk_idx)`.
    `zero_act_pairs` counts how many active `(token, expert)` assignments have ALL `d_k` kept
    neurons equal to 0 after `relu^2`.
    """
    T, H = x_bf16.shape
    topk_idx, topk_w, _ = native_route(x_bf16, gate_kernel, router_bias, top_k, routed_scale)
    acc = torch.zeros((T, H), device=x_bf16.device, dtype=torch.float32)
    zero_pairs = 0
    total_pairs = int(topk_idx.numel())

    for e_t in torch.unique(topk_idx.reshape(-1)):
        e = int(e_t.item())
        ti, kp = torch.where(topk_idx == e)
        if ti.numel() == 0:
            continue
        x_e = x_bf16[ti].to(compute_dtype)
        h_e = F.relu(F.linear(x_e, w_up[e].to(compute_dtype))).pow(2)
        # Count dead-support assignments (all d_k neurons strictly 0)
        zero_pairs += int((h_e.sum(dim=-1) == 0).sum().item())
        o_e = F.linear(h_e, w_dn[e].to(compute_dtype))
        o_n = F.rms_norm(o_e.float(), (H,), eps=eps) * exp_norm[e].float()
        acc.index_add_(0, ti, o_n * topk_w[ti, kp].unsqueeze(-1))

    return acc, zero_pairs, total_pairs, topk_idx


@torch.no_grad()
def evaluate_slimmed_256(
    w_up: torch.Tensor,
    w_dn: torch.Tensor,
    exp_norm: torch.Tensor,
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    x_tr: torch.Tensor | None,
    y_tr: torch.Tensor | None,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    v_k: torch.Tensor,
    t_rank_val: float,
    config: ErgoConfig,
    device: torch.device,
    bs: int = 2048,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> dict:
    top_k = config.num_experts_per_tok
    r_scale = float(config.moe_routed_scaling_factor)
    eps = config.rms_norm_eps

    def _run(xf, yf, collect_full: bool):
        total_tok = xf.shape[0]
        g_err, g_ref, g_perp_err, g_perp_ref, stu_sq, cos_sum = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        z_pairs, tot_pairs = 0, 0
        n_nan, n_inf = 0, 0
        tok_rel_chunks, y_pred_sample = [], []
        y_abs_max_s, y_abs_max_t = 0.0, 0.0
        p99_s, p99_t = [], []

        for s0 in range(0, total_tok, bs):
            xb = xf[s0 : s0 + bs].to(device=device, dtype=torch.bfloat16)
            yb = yf[s0 : s0 + bs].to(device=device, dtype=torch.float32)
            yh, zp, tp, _ = forward_slimmed_256(
                xb, w_up, w_dn, exp_norm, gate_kernel, router_bias, top_k, r_scale, eps, compute_dtype=compute_dtype
            )
            z_pairs += zp
            tot_pairs += tp
            n_nan += int(torch.isnan(yh).sum().item())
            n_inf += int(torch.isinf(yh).sum().item())

            err_sq = (yh - yb).pow(2).sum(dim=-1)
            ref_sq = yb.pow(2).sum(dim=-1)
            g_err += float(err_sq.sum().item())
            g_ref += float(ref_sq.sum().item())
            stu_sq += float(yh.pow(2).sum().item())
            cos_sum += float(F.cosine_similarity(yh, yb, dim=-1).sum().item())

            if collect_full:
                tok_rel_chunks.append((err_sq / ref_sq.clamp_min(1e-6)).cpu())
                yp = project_perp(yb, v_k)
                yhp = project_perp(yh, v_k)
                g_perp_err += float((yhp - yp).pow(2).sum().item())
                g_perp_ref += float(yp.pow(2).sum().item())
                y_abs_max_s = max(y_abs_max_s, float(yh.abs().max().item()))
                y_abs_max_t = max(y_abs_max_t, float(yb.abs().max().item()))
                p99_s.append(yh.abs()[::8].reshape(-1).cpu())
                p99_t.append(yb.abs()[::8].reshape(-1).cpu())
                y_pred_sample.append(yh.to(torch.bfloat16).cpu())
            del xb, yb, yh

        res = {
            "rel_mse": g_err / max(g_ref, 1e-12),
            "cos_sim": cos_sum / total_tok,
            "rms_s": math.sqrt(stu_sq / (total_tok * xf.shape[-1])),
            "rms_t": math.sqrt(g_ref / (total_tok * xf.shape[-1])),
            "zero_act_pct": 100.0 * z_pairs / max(tot_pairs, 1),
            "nan": n_nan,
            "inf": n_inf,
        }
        if collect_full:
            all_tok = torch.cat(tok_rel_chunks, dim=0)
            med_mse = float(all_tok.median().item())
            y_all_cpu = torch.cat(y_pred_sample, dim=0)
            _, s_rank = compute_eff_rank(y_all_cpu, mode="random", seed=123)
            res["perp_rel_mse"] = g_perp_err / max(g_perp_ref, 1e-12)
            res["med_mse"] = med_mse
            res["gmse_over_med"] = res["rel_mse"] / max(med_mse, 1e-8)
            res["y_p99_s"] = float(torch.quantile(torch.cat(p99_s), 0.99).item())
            res["y_p99_t"] = float(torch.quantile(torch.cat(p99_t), 0.99).item())
            res["y_max_s"] = y_abs_max_s
            res["y_max_t"] = y_abs_max_t
            res["s_rank"] = s_rank
            del y_all_cpu
        return res

    tr = _run(x_tr, y_tr, collect_full=False) if x_tr is not None else {"rel_mse": float("nan")}
    va = _run(x_va, y_va, collect_full=True)
    alpha_init = max(0.5, min(2.0, va["rms_t"] / max(va["rms_s"], 1e-8)))
    va_tr_ratio = va["rel_mse"] / max(tr["rel_mse"], 1e-8) if math.isfinite(tr["rel_mse"]) else float("nan")
    return {
        "tr_mse": tr["rel_mse"],
        "va_mse": va["rel_mse"],
        "va_tr_ratio": va_tr_ratio,
        "va_perp": va["perp_rel_mse"],
        "cos_sim": va["cos_sim"],
        "alpha_init": alpha_init,
        "s_rank": va["s_rank"],
        "t_rank": t_rank_val,
        "zero_act_pct": va["zero_act_pct"],
        "y_p99_s": va["y_p99_s"],
        "y_p99_t": va["y_p99_t"],
        "y_max_s": va["y_max_s"],
        "y_max_t": va["y_max_t"],
        "gmse_over_med": va["gmse_over_med"],
        "nan": va["nan"],
        "inf": va["inf"],
    }


@torch.no_grad()
def fit_global_post_norm_scale(
    w_up: torch.Tensor, w_dn: torch.Tensor, exp_norm: torch.Tensor,
    gate_kernel: torch.Tensor, router_bias: torch.Tensor,
    x_tr: torch.Tensor, y_tr: torch.Tensor, config: ErgoConfig, device: torch.device,
) -> float:
    """Closed-form global scale folded cleanly into `exp_norm` (since RMSNorm erases W_down scaling)."""
    num, den = 0.0, 0.0
    for s0 in range(0, x_tr.shape[0], 2048):
        xb = x_tr[s0 : s0 + 2048].to(device=device, dtype=torch.bfloat16)
        yb = y_tr[s0 : s0 + 2048].to(device=device, dtype=torch.float32)
        yh, _, _, _ = forward_slimmed_256(
            xb, w_up, w_dn, exp_norm, gate_kernel, router_bias,
            config.num_experts_per_tok, float(config.moe_routed_scaling_factor), config.rms_norm_eps,
        )
        num += float((yh * yb).sum().item())
        den += float((yh * yh).sum().item())
        del xb, yb, yh
    return max(0.5, min(1.5, num / max(den, 1e-12)))


@torch.no_grad()
def fit_per_expert_post_norm_scales(
    w_up_slim: torch.Tensor, w_dn_slim: torch.Tensor, exp_norm: torch.Tensor,
    w_up_full_fp8: torch.Tensor, w_dn_full_fp8: torch.Tensor,
    gate_kernel: torch.Tensor, router_bias: torch.Tensor,
    x_tr: torch.Tensor, config: ErgoConfig, device: torch.device,
    min_tokens: int = 32, clamp_lo: float = 0.5, clamp_hi: float = 1.2,
) -> tuple[torch.Tensor, int]:
    """
    Closed-form per-expert scale `c_e` computed on train POST-RMSNorm:
      c_e = sum(w^2 * <y_new, y_full>) / sum(w^2 * ||y_new||^2), clamped to [0.5, 1.2],
      fallback 1.0 if T_e < 32. Folded cleanly into `exp_norm[e] *= c_e`.
    """
    E, _, H = w_up_full_fp8.shape
    num = torch.zeros(E, device=device, dtype=torch.float64)
    den = torch.zeros(E, device=device, dtype=torch.float64)
    cnt = torch.zeros(E, device=device, dtype=torch.long)

    top_k = config.num_experts_per_tok
    r_scale = float(config.moe_routed_scaling_factor)
    eps = config.rms_norm_eps

    for s0 in range(0, x_tr.shape[0], 2048):
        xb = x_tr[s0 : s0 + 2048].to(device=device, dtype=torch.bfloat16)
        topk_idx, topk_w, _ = native_route(xb, gate_kernel, router_bias, top_k, r_scale)
        for e_t in torch.unique(topk_idx.reshape(-1)):
            e = int(e_t.item())
            ti, kp = torch.where(topk_idx == e)
            if ti.numel() == 0:
                continue
            cnt[e] += ti.numel()
            x_e = xb[ti]
            w2 = topk_w[ti, kp].double().pow(2)  # [n]

            # Full teacher expert output (post-RMSNorm)
            hf = F.relu(F.linear(x_e, w_up_full_fp8[e].to(torch.bfloat16))).pow(2)
            of = F.linear(hf, w_dn_full_fp8[e].to(torch.bfloat16))
            yf = (F.rms_norm(of.float(), (H,), eps=eps) * exp_norm[e].float()).double()

            # Slimmed + Ridge expert output (post-RMSNorm)
            hs = F.relu(F.linear(x_e, w_up_slim[e].to(torch.bfloat16))).pow(2)
            os_ = F.linear(hs, w_dn_slim[e].to(torch.bfloat16))
            ys = (F.rms_norm(os_.float(), (H,), eps=eps) * exp_norm[e].float()).double()

            num[e] += (w2 * (ys * yf).sum(dim=-1)).sum()
            den[e] += (w2 * (ys * ys).sum(dim=-1)).sum()
        del xb, topk_idx, topk_w

    c = torch.ones(E, device=device, dtype=torch.float32)
    n_fallback = 0
    for e in range(E):
        if int(cnt[e].item()) < min_tokens or float(den[e].item()) < 1e-12:
            c[e] = 1.0
            n_fallback += 1
        else:
            val = float(num[e].item() / den[e].item())
            c[e] = max(clamp_lo, min(clamp_hi, val))
    return c, n_fallback


# ======================================================================================
# UNIFIED IMPORTANCE SCORING (A1 sparsity/energy + A2 5 criteria)
# ======================================================================================
@torch.no_grad()
def compute_all_importance_and_diagnostics(
    x_tr: torch.Tensor,
    w_up_fp8: torch.Tensor,
    w_dn_fp8: torch.Tensor,
    exp_norm: torch.Tensor,
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    v_k: torch.Tensor,
    config: ErgoConfig,
    device: torch.device,
    compute_energy_curve: bool = False,
) -> dict:
    """
    Single pass over `x_tr` computing:
      - traffic `freq[256]`
      - 4 core neuron score matrices (`L2_RMS`, `NormAware_L2`, `L1_abs`, `Ortho_Vk_NormAware`) + `Blend_50_50`
      - Optional (A1.3): relu^2 zero sparsity per expert & top-k energy retention curve for k in {32,64,96,128,256,512,1024}
    """
    E, d_exp, H = w_up_fp8.shape
    top_k = config.num_experts_per_tok
    r_scale = float(config.moe_routed_scaling_factor)
    eps = config.rms_norm_eps

    s_l2_sq = torch.zeros((E, d_exp), device=device, dtype=torch.float32)
    s_na_sq = torch.zeros((E, d_exp), device=device, dtype=torch.float32)
    s_l1 = torch.zeros((E, d_exp), device=device, dtype=torch.float32)
    freq = torch.zeros(E, device=device, dtype=torch.float32)
    zero_act_sum = torch.zeros(E, device=device, dtype=torch.float64) if compute_energy_curve else None

    for s0 in range(0, x_tr.shape[0], 2048):
        xb = x_tr[s0 : s0 + 2048].to(device=device, dtype=torch.bfloat16)
        topk_idx, topk_w, _ = native_route(xb, gate_kernel, router_bias, top_k, r_scale)
        for e_t in torch.unique(topk_idx.reshape(-1)):
            e = int(e_t.item())
            ti, kp = torch.where(topk_idx == e)
            if ti.numel() == 0:
                continue
            freq[e] += float(ti.numel())
            x_e = xb[ti]
            w_u = w_up_fp8[e].to(torch.bfloat16)
            act = F.relu(F.linear(x_e, w_u)).pow(2).float()  # [n, d_exp]
            if zero_act_sum is not None:
                zero_act_sum[e] += float((act == 0).float().mean(dim=-1).sum().item())

            w_tok = topk_w[ti, kp].unsqueeze(-1)  # [n, 1]
            wa = w_tok * act
            s_l2_sq[e] += wa.pow(2).sum(dim=0)
            s_l1[e] += wa.abs().sum(dim=0)

            # Post-RMSNorm sensitivity weight: w_tilde = w_e / (RMS(o_e_full) + eps)
            o_full = F.linear(act.to(torch.bfloat16), w_dn_fp8[e].to(torch.bfloat16)).float()
            rms_o = o_full.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            w_tilde = w_tok / rms_o
            s_na_sq[e] += (w_tilde * act).pow(2).sum(dim=0)
        del xb, topk_idx, topk_w

    scores_l2 = torch.zeros((E, d_exp), device=device, dtype=torch.float32)
    scores_na = torch.zeros((E, d_exp), device=device, dtype=torch.float32)
    scores_l1 = torch.zeros((E, d_exp), device=device, dtype=torch.float32)
    scores_ortho = torch.zeros((E, d_exp), device=device, dtype=torch.float32)
    scores_blend = torch.zeros((E, d_exp), device=device, dtype=torch.float32)

    for e in range(E):
        w_d = w_dn_fp8[e].float()                       # [H, d_exp]
        d_norm = w_d.norm(dim=0)                        # [d_exp]
        wd_scaled = w_d * exp_norm[e].float().unsqueeze(1)  # [H, d_exp]
        d_norm_scaled = wd_scaled.norm(dim=0)
        # Orthogonal component of post-norm output vector: (I - V_k V_k^T)(d_i * exp_norm[e])
        wd_perp = wd_scaled - v_k @ (v_k.T @ wd_scaled)
        d_norm_ortho = wd_perp.norm(dim=0)

        if freq[e] > 0:
            rms_a = (s_l2_sq[e] / freq[e]).sqrt()
            rms_na = (s_na_sq[e] / freq[e]).sqrt()
            mean_l1 = s_l1[e] / freq[e]
            scores_l2[e] = rms_a * d_norm
            scores_na[e] = rms_na * d_norm_scaled
            scores_l1[e] = mean_l1 * d_norm
            scores_ortho[e] = rms_na * d_norm_ortho
        else:
            u_norm = w_up_fp8[e].float().norm(dim=1)
            scores_l2[e] = u_norm * d_norm
            scores_na[e] = u_norm * d_norm_scaled
            scores_l1[e] = u_norm * d_norm
            scores_ortho[e] = u_norm * d_norm_ortho

        # Normalized 50/50 blend of NormAware_L2 and Ortho_Vk_NormAware
        n1 = scores_na[e] / scores_na[e].max().clamp_min(1e-12)
        n2 = scores_ortho[e] / scores_ortho[e].max().clamp_min(1e-12)
        scores_blend[e] = 0.5 * n1 + 0.5 * n2

    out = {
        "freq": freq,
        "L2_RMS": scores_l2,
        "NormAware_L2": scores_na,
        "L1_abs": scores_l1,
        "Ortho_Vk_NormAware": scores_ortho,
        "Blend_50_50": scores_blend,
    }

    if compute_energy_curve:
        active_mask = freq > 0
        sp_vals = (zero_act_sum[active_mask] / freq[active_mask].double()).cpu()
        out["sparsity_mean_pct"] = float(100.0 * sp_vals.mean().item())
        out["sparsity_p10_pct"] = float(100.0 * torch.quantile(sp_vals, 0.10).item())
        out["sparsity_p90_pct"] = float(100.0 * torch.quantile(sp_vals, 0.90).item())

        # Energy retention curve using squared L2 neuron energy: (score_l2)^2
        e_sq = scores_l2[active_mask].pow(2)
        e_sorted, _ = torch.sort(e_sq, dim=-1, descending=True)
        e_cum = e_sorted.cumsum(dim=-1) / e_sorted.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        curve = {}
        for k in (32, 64, 96, 128, 256, 512, 1024):
            vals = e_cum[:, k - 1].cpu()
            curve[k] = {
                "mean_pct": round(100.0 * float(vals.mean().item()), 2),
                "p10_pct": round(100.0 * float(torch.quantile(vals, 0.10).item()), 2),
                "p90_pct": round(100.0 * float(torch.quantile(vals, 0.90).item()), 2),
            }
        out["energy_curve"] = curve

    return out


# ======================================================================================
# PRE-RMSNORM CLOSED-FORM RIDGE (accumulated ONCE in 1 pass, solved in CPU FP64)
# ======================================================================================
@torch.no_grad()
def accumulate_ridge_gram_and_rhs(
    x_tr: torch.Tensor,
    w_up_fp8: torch.Tensor,
    w_dn_fp8: torch.Tensor,
    keep_indices: torch.Tensor,  # [256, d_k] long
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    config: ErgoConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Single pass over `x_tr` accumulating exact Pre-RMSNorm Ridge normal equations per expert,
    weighted by post-RMSNorm sensitivity `w_tilde = w_e / (RMS(o_e_full) + eps)`:
      G[e] = A_k_tilde^T @ A_k_tilde        [d_k, d_k]  (CPU FP64)
      B[e] = A_k_tilde^T @ R_e_tilde        [d_k, H]    (CPU FP64)
    where `R_e = o_e_full - o_e_kept` is the exact pre-RMSNorm pruned residual.
    """
    E, d_k = keep_indices.shape
    H = x_tr.shape[-1]
    top_k = config.num_experts_per_tok
    r_scale = float(config.moe_routed_scaling_factor)

    G_cpu = torch.zeros((E, d_k, d_k), dtype=torch.float64)
    B_cpu = torch.zeros((E, d_k, H), dtype=torch.float64)
    T_cnt = torch.zeros(E, dtype=torch.long)

    for s0 in range(0, x_tr.shape[0], 2048):
        xb = x_tr[s0 : s0 + 2048].to(device=device, dtype=torch.bfloat16)
        topk_idx, topk_w, _ = native_route(xb, gate_kernel, router_bias, top_k, r_scale)
        for e_t in torch.unique(topk_idx.reshape(-1)):
            e = int(e_t.item())
            ti, kp = torch.where(topk_idx == e)
            if ti.numel() == 0:
                continue
            T_cnt[e] += ti.numel()
            x_e = xb[ti]
            idx_k = keep_indices[e]

            act_full = F.relu(F.linear(x_e, w_up_fp8[e].to(torch.bfloat16))).pow(2)  # [n, 4096] bf16
            o_full = F.linear(act_full, w_dn_fp8[e].to(torch.bfloat16)).float()      # [n, H] fp32
            act_k = act_full[:, idx_k]                                               # [n, d_k] bf16
            o_kept = F.linear(act_k, w_dn_fp8[e][:, idx_k].to(torch.bfloat16)).float()

            rms_o = o_full.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            w_tilde = topk_w[ti, kp].unsqueeze(-1) / rms_o  # [n, 1] fp32

            A_w = (act_k.float() * w_tilde)                 # [n, d_k] fp32
            R_w = (o_full - o_kept) * w_tilde               # [n, H] fp32

            G_cpu[e] += (A_w.T @ A_w).double().cpu()
            B_cpu[e] += (A_w.T @ R_w).double().cpu()
            del x_e, act_full, o_full, act_k, o_kept, rms_o, w_tilde, A_w, R_w
        del xb, topk_idx, topk_w

    return G_cpu, B_cpu, T_cnt


@torch.no_grad()
def solve_ridge_cpu_fp64(
    w_dn_kept: torch.Tensor,  # [256, H, d_k] on device (FP32)
    G_cpu: torch.Tensor,      # [256, d_k, d_k] CPU FP64
    B_cpu: torch.Tensor,      # [256, d_k, H] CPU FP64
    T_cnt: torch.Tensor,      # [256] long
    lam_rel: float,
    device: torch.device,
) -> tuple[torch.Tensor, dict]:
    """Solve all 256 Ridge systems in CPU FP64 with scale-invariant lambda & cold-expert safeguards."""
    E, H, d_k = w_dn_kept.shape
    eye = torch.eye(d_k, dtype=torch.float64)
    w_dn_new = w_dn_kept.clone()

    n_skip_cold = 0
    n_boost_lam = 0
    rel_dw_ratios = []

    for e in range(E):
        te = int(T_cnt[e].item())
        if te < 32:
            n_skip_cold += 1
            rel_dw_ratios.append(0.0)
            continue
        G = G_cpu[e]
        s = float(torch.diagonal(G).mean().item())
        s = max(s, 1e-8)
        lam_e = lam_rel * s
        if te < 2 * d_k:
            lam_e *= max(1.0, (2.0 * d_k) / float(te))
            n_boost_lam += 1
        dW_T = torch.linalg.solve(G + lam_e * eye, B_cpu[e])  # [d_k, H] FP64
        dW = dW_T.T.to(device=device, dtype=torch.float32)    # [H, d_k]
        base_norm = float(w_dn_kept[e].norm().item())
        dw_norm = float(dW.norm().item())
        rel_dw_ratios.append(dw_norm / max(base_norm, 1e-12))
        w_dn_new[e] = w_dn_kept[e] + dW

    rt = torch.tensor(rel_dw_ratios, dtype=torch.float32)
    stats = {
        "n_skip_cold_lt32": n_skip_cold,
        "n_boost_lam_lt2dk": n_boost_lam,
        "dw_rel_mean": float(rt.mean().item()),
        "dw_rel_p95": float(torch.quantile(rt, 0.95).item()),
        "dw_rel_max": float(rt.max().item()),
    }
    return w_dn_new, stats


def extract_slimmed_weights(w_up_fp8: torch.Tensor, w_dn_fp8: torch.Tensor, scores: torch.Tensor, d_keep: int, device: torch.device):
    E, _, H = w_up_fp8.shape
    keep_idx = torch.empty((E, d_keep), device=device, dtype=torch.long)
    w_up_s = torch.empty((E, d_keep, H), device=device, dtype=torch.float32)
    w_dn_s = torch.empty((E, H, d_keep), device=device, dtype=torch.float32)
    for e in range(E):
        idx = scores[e].topk(d_keep).indices
        keep_idx[e] = idx
        w_up_s[e] = w_up_fp8[e][idx].float()
        w_dn_s[e] = w_dn_fp8[e][:, idx].float()
    return w_up_s, w_dn_s, keep_idx


def run_1ep_light_ft_on_slim(
    w_up_init: torch.Tensor, w_dn_init: torch.Tensor, exp_norm_init: torch.Tensor,
    gate_kernel: torch.Tensor, router_bias: torch.Tensor,
    x_tr: torch.Tensor, y_tr: torch.Tensor, config: ErgoConfig, device: torch.device,
    lr: float = 5e-5, wd: float = 1e-2,
):
    """Conditional 1-epoch light FT (only triggered if Ridge > 0.135 va_MSE or > 0.85 va_perp)."""
    w_up = nn.Parameter(w_up_init.clone().float())
    w_dn = nn.Parameter(w_dn_init.clone().float())
    en = nn.Parameter(exp_norm_init.clone().float())
    params = [w_up, w_dn, en]
    bs = 2048
    total_tok = x_tr.shape[0]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=math.ceil(total_tok / bs))
    top_k = config.num_experts_per_tok
    r_scale = float(config.moe_routed_scaling_factor)
    eps = config.rms_norm_eps
    H = x_tr.shape[-1]

    perm = torch.randperm(total_tok)
    for s0 in range(0, total_tok, bs):
        idx = perm[s0 : s0 + bs]
        xb = x_tr[idx].to(device=device, dtype=torch.bfloat16)
        yb = y_tr[idx].to(device=device, dtype=torch.float32)
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            topk_idx, topk_w, _ = native_route(xb, gate_kernel, router_bias, top_k, r_scale)
        acc = torch.zeros((xb.shape[0], H), device=device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for e_t in torch.unique(topk_idx.reshape(-1)):
                e = int(e_t.item())
                ti, kp = torch.where(topk_idx == e)
                if ti.numel() == 0:
                    continue
                h_e = F.relu(F.linear(xb[ti], w_up[e].to(torch.bfloat16))).pow(2)
                o_e = F.linear(h_e, w_dn[e].to(torch.bfloat16))
                o_n = F.rms_norm(o_e.float(), (H,), eps=eps) * en[e].float()
                acc.index_add_(0, ti, o_n * topk_w[ti, kp].unsqueeze(-1))
        loss = ((acc - yb).pow(2).sum(dim=-1) / yb.pow(2).sum(dim=-1).clamp_min(1e-6)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        del xb, yb, acc, loss
    return w_up.detach(), w_dn.detach(), en.detach()


# ======================================================================================
# A5: EXACT FULL-MODEL PARAMETER, GB/GiB, AND KV-CACHE BUDGET
# ======================================================================================
def compute_full_model_budget(raw_cfg: dict, d_keep_list: list[int], device: torch.device) -> dict:
    H = raw_cfg["hidden_size"]
    V = raw_cfg["vocab_size"]
    L = raw_cfg["num_hidden_layers"]
    n_dense = raw_cfg.get("num_dense_blocks", 1)
    n_moe = L - n_dense
    n_exp = raw_cfg["num_experts"]
    d_l0 = raw_cfg["first_dense_intermediate_size"]
    d_sh = raw_cfg["shared_intermediate_size"]
    n_q = raw_cfg["num_attention_heads"]
    n_kv = raw_cfg["num_key_value_heads"]
    hd = raw_cfg["head_dim"]
    g_every = raw_cfg.get("global_attention_every_n_layers", 4)
    win = raw_cfg.get("local_attention_window", 512)

    p_embed = V * H
    p_lm_head = V * H
    p_attn_per_l = ((n_q + 2 * n_kv) * hd) * H + (n_q * hd) * H + 2 * hd  # qkv + o + q/k norm
    p_norms_gates_per_l = 4 * H + 2 * H  # 4 RMSNorms + 2 ResidualGates
    p_l0_mlp = 2 * H * d_l0
    p_shared_per_l = 2 * H * d_sh + H
    p_router_per_l = H * n_exp + n_exp
    p_exp_norm_per_l = n_exp * H

    fixed_params = (
        p_embed + p_lm_head
        + L * (p_attn_per_l + p_norms_gates_per_l)
        + H  # final norm
        + n_dense * p_l0_mlp
        + n_moe * (p_shared_per_l + p_router_per_l + p_exp_norm_per_l)
    )

    n_global = L // g_every
    n_local = L - n_global
    kv_budgets = {}
    for ctx in (4096, 8192, 16384, 32768):
        # 2 (K,V) * n_kv * hd * 2 bytes (BF16)
        bytes_per_tok_layer = 2 * n_kv * hd * 2
        local_bytes = n_local * min(ctx, win) * bytes_per_tok_layer
        global_bytes = n_global * ctx * bytes_per_tok_layer
        tot_b = local_bytes + global_bytes
        kv_budgets[f"ctx_{ctx//1024}k"] = {
            "gb_dec": round(tot_b / 1e9, 3),
            "gib_bin": round(tot_b / (1024 ** 3), 3),
        }

    free_b, total_b = torch.cuda.mem_get_info(device)
    rows = []
    for dk in d_keep_list:
        moe_ffn_params = n_moe * n_exp * 2 * H * dk
        tot_params = fixed_params + moe_ffn_params
        # Note: norms/biases are tiny (<1.5B FP32 vs BF16); weights in BF16 = 2 bytes/param
        bf16_bytes = tot_params * 2
        rows.append({
            "d_keep": dk,
            "mult_of_32": (dk % 32 == 0),
            "total_params_B": round(tot_params / 1e9, 3),
            "active_params_B": round((fixed_params + n_moe * raw_cfg["num_experts_per_tok"] * 2 * H * dk) / 1e9, 3),
            "bf16_GB_dec": round(bf16_bytes / 1e9, 2),
            "bf16_GiB_bin": round(bf16_bytes / (1024 ** 3), 2),
            "headroom_vs_total_GiB": round((total_b - bf16_bytes) / (1024 ** 3), 2),
        })

    return {
        "fixed_backbone_params_B": round(fixed_params / 1e9, 3),
        "gpu_total_GB_dec": round(total_b / 1e9, 2),
        "gpu_total_GiB_bin": round(total_b / (1024 ** 3), 2),
        "gpu_free_now_GB_dec": round(free_b / 1e9, 2),
        "gpu_free_now_GiB_bin": round(free_b / (1024 ** 3), 2),
        "n_local_layers": n_local,
        "n_global_layers": n_global,
        "kv_cache_bf16": kv_budgets,
        "by_d_keep": rows,
    }


# ======================================================================================
# B2: NATIVE ErgoDecoderLayer strict=True TEST + gfx1151 MICRO-BENCHMARK
# ======================================================================================
@torch.no_grad()
def run_b2_native_layer_and_benchmark(
    shard_path: str,
    layer_idx: int,
    w_up_slim: torch.Tensor,    # [256, 96, 8192]
    w_dn_slim: torch.Tensor,    # [256, 8192, 96]
    exp_norm_final: torch.Tensor,  # [256, 8192]
    gate_kernel: torch.Tensor,  # [8192, 256]
    router_bias: torch.Tensor,  # [256]
    x_va: torch.Tensor,
    device: torch.device,
) -> dict:
    print("\n=== B2: Native ErgoForCausalLM Compatibility (`strict=True`) & gfx1151 Speed Benchmark ===", flush=True)
    raw_cfg = load_raw_config()
    removed_fields = [k for k in ("quantization_config",) if k in raw_cfg]
    adjusted_fields = {
        "moe_intermediate_size": f"{raw_cfg['moe_intermediate_size']} -> {w_up_slim.shape[1]}",
        "torch_dtype": "bfloat16",
    }
    print(f"  config.json audit -> remove: {removed_fields} | adjust: {adjusted_fields}")

    cfg96 = load_ergo_config(override_inter_dim=w_up_slim.shape[1])
    layer = ErgoDecoderLayer(cfg96, layer_idx).to(device=device, dtype=torch.bfloat16).eval()

    prefix = f"layers.{layer_idx}."
    ff_prefix = prefix + "feed_forward."
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        sd = {
            "self_attn.qkv_proj.weight": f.get_tensor(prefix + "attention.wqkv.weight").to(torch.bfloat16),
            "self_attn.o_proj.weight": f.get_tensor(prefix + "attention.wo.weight").to(torch.bfloat16),
            "self_attn.q_norm.weight": f.get_tensor(prefix + "attention.q_norm.weight").to(torch.bfloat16),
            "self_attn.k_norm.weight": f.get_tensor(prefix + "attention.k_norm.weight").to(torch.bfloat16),
            "mlp.experts.up_proj": w_up_slim.transpose(1, 2).contiguous().to(device="cpu", dtype=torch.bfloat16),
            "mlp.experts.down_proj": w_dn_slim.transpose(1, 2).contiguous().to(device="cpu", dtype=torch.bfloat16),
            "mlp.experts.post_expert_norm.weight": exp_norm_final.to(device="cpu", dtype=torch.bfloat16),
            "mlp.gate.e_score_correction_bias": router_bias.to(device="cpu", dtype=torch.bfloat16),
            "mlp.gate.linear.weight": gate_kernel.T.contiguous().to(device="cpu", dtype=torch.bfloat16),
            "mlp.shared_experts.up_proj.weight": f.get_tensor(ff_prefix + "shared_up_proj").T.contiguous().to(torch.bfloat16),
            "mlp.shared_experts.down_proj.weight": f.get_tensor(ff_prefix + "shared_down_proj").T.contiguous().to(torch.bfloat16),
            "mlp.shared_experts.norm.weight": f.get_tensor(ff_prefix + "shared_expert_output_norm.scale").to(torch.bfloat16),
            "input_layernorm.weight": f.get_tensor(prefix + "attention_norm.weight").to(torch.bfloat16),
            "post_attention_layernorm.weight": f.get_tensor(prefix + "post_attention_norm.weight").to(torch.bfloat16),
            "pre_feedforward_layernorm.weight": f.get_tensor(prefix + "ffn_norm.weight").to(torch.bfloat16),
            "post_feedforward_layernorm.weight": f.get_tensor(prefix + "post_ffn_norm.weight").to(torch.bfloat16),
            "attention_residual_gate.weight": f.get_tensor(prefix + "post_attention_residual.scale").to(torch.bfloat16),
            "feedforward_residual_gate.weight": f.get_tensor(prefix + "post_ffn_residual.scale").to(torch.bfloat16),
        }

    # strict=True load check!
    layer.load_state_dict(sd, strict=True)
    print(f"  [strict=True LOAD PASSED] All {len(sd)} tensors loaded cleanly into native ErgoDecoderLayer(moe_intermediate_size=96)!")

    # Numerical parity: native `layer.mlp.experts` vs our `forward_slimmed_256` on 256 val tokens
    x_test = x_va[:256].to(device=device, dtype=torch.bfloat16)
    _, topk_w_nat, topk_i_nat = layer.mlp.gate(x_test)
    y_nat = layer.mlp.experts(x_test, topk_i_nat, topk_w_nat).float()
    y_ref, _, _, _ = forward_slimmed_256(
        x_test, w_up_slim.to(torch.bfloat16), w_dn_slim.to(torch.bfloat16), exp_norm_final.to(torch.bfloat16),
        gate_kernel.to(torch.bfloat16), router_bias.to(torch.bfloat16),
        cfg96.num_experts_per_tok, float(cfg96.moe_routed_scaling_factor), cfg96.rms_norm_eps,
    )
    nat_parity = float((y_nat - y_ref).pow(2).sum().item() / max(y_ref.pow(2).sum().item(), 1e-12))
    print(f"  [Native ErgoExperts Parity] RelMSE(native, custom) = {nat_parity:.8f} ({'PASS < 1e-4' if nat_parity < 1e-4 else 'WARN'})")

    # Micro-benchmark on gfx1151
    rotary_emb = ErgoRotaryEmbedding(cfg96).to(device)
    layer_type = cfg96.layer_types[layer_idx]

    # 1. Prefill: batch=1, seq=512
    x_pf = torch.randn((1, 512, cfg96.hidden_size), device=device, dtype=torch.bfloat16)
    pos_pf = rotary_emb(x_pf, torch.arange(512, device=device).unsqueeze(0), layer_type=layer_type) if layer_type in rotary_emb.rope_type else None
    for _ in range(3):
        _ = layer(x_pf, position_embeddings=pos_pf)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_pf = 10
    for _ in range(n_pf):
        _ = layer(x_pf, position_embeddings=pos_pf)
    torch.cuda.synchronize()
    pf_ms = 1000.0 * (time.perf_counter() - t0) / n_pf
    pf_64_s = (pf_ms * 64.0) / 1000.0
    pf_tok_s = 512.0 / max(pf_64_s, 1e-6)

    # 2. Native Decode: batch=1, seq=1 (5 warmup + 20 timed)
    x_dc = torch.randn((1, 1, cfg96.hidden_size), device=device, dtype=torch.bfloat16)
    pos_dc = rotary_emb(x_dc, torch.zeros((1, 1), device=device, dtype=torch.long), layer_type=layer_type) if layer_type in rotary_emb.rope_type else None
    for _ in range(5):
        _ = layer(x_dc, position_embeddings=pos_dc)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_dc = 20
    for _ in range(n_dc):
        _ = layer(x_dc, position_embeddings=pos_dc)
    torch.cuda.synchronize()
    dc_ms = 1000.0 * (time.perf_counter() - t0) / n_dc
    dc_64_ms = dc_ms * 64.0
    dc_tok_s = 1000.0 / max(dc_64_ms, 1e-6)

    # 3. Decode MLP-only comparison: native Python 8-expert loop vs 1-launch `torch.bmm` prototype
    x_mlp_dc = torch.randn((1, cfg96.hidden_size), device=device, dtype=torch.bfloat16)
    _, tw_dc, ti_dc = layer.mlp.gate(x_mlp_dc)
    w_up_nat = layer.mlp.experts.up_proj            # [256, 8192, 96]
    w_dn_nat = layer.mlp.experts.down_proj          # [256, 96, 8192]
    en_nat = layer.mlp.experts.post_expert_norm.weight  # [256, 8192]

    def _bmm_decode_experts(x1, topk_i, topk_w):
        # Single batched matmul over the 8 active experts: [8, 1, 8192] @ [8, 8192, 96] -> [8, 1, 96] @ [8, 96, 8192]
        eids = topk_i[0]  # [8]
        x_rep = x1.expand(eids.shape[0], -1).unsqueeze(1)             # [8, 1, 8192]
        h = F.relu(torch.bmm(x_rep, w_up_nat[eids])).pow(2)           # [8, 1, 96]
        o = torch.bmm(h, w_dn_nat[eids]).squeeze(1)                   # [8, 8192]
        o_n = F.rms_norm(o.float(), (o.shape[-1],), eps=cfg96.rms_norm_eps) * en_nat[eids].float()
        return (o_n * topk_w[0].float().unsqueeze(-1)).sum(dim=0, keepdim=True).to(x1.dtype)

    # Verify bmm parity against native loop on seq=1
    y_loop_1 = layer.mlp.experts(x_mlp_dc, ti_dc, tw_dc).float()
    y_bmm_1 = _bmm_decode_experts(x_mlp_dc, ti_dc, tw_dc).float()
    bmm_parity = float((y_loop_1 - y_bmm_1).pow(2).sum().item() / max(y_loop_1.pow(2).sum().item(), 1e-12))

    for _ in range(5):
        _ = layer.mlp.experts(x_mlp_dc, ti_dc, tw_dc)
        _ = _bmm_decode_experts(x_mlp_dc, ti_dc, tw_dc)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        _ = layer.mlp.experts(x_mlp_dc, ti_dc, tw_dc)
    torch.cuda.synchronize()
    loop_mlp_ms = 1000.0 * (time.perf_counter() - t0) / 50.0

    t0 = time.perf_counter()
    for _ in range(50):
        _ = _bmm_decode_experts(x_mlp_dc, ti_dc, tw_dc)
    torch.cuda.synchronize()
    bmm_mlp_ms = 1000.0 * (time.perf_counter() - t0) / 50.0

    dc_bmm_est_64_ms = max(dc_ms - (loop_mlp_ms - bmm_mlp_ms), 0.1) * 64.0
    dc_bmm_tok_s = 1000.0 / dc_bmm_est_64_ms

    print(f"  [Prefill 1x512]     1 layer = {pf_ms:.2f} ms | est 64 layers = {pf_64_s:.2f} s ({pf_tok_s:.1f} tok/s)")
    print(f"  [Decode 1x1 Native] 1 layer = {dc_ms:.2f} ms | est 64 layers = {dc_64_ms:.1f} ms ({dc_tok_s:.2f} tok/s)")
    print(
        f"  [Experts-only 1x1]  native loop = {loop_mlp_ms:.2f} ms vs torch.bmm = {bmm_mlp_ms:.2f} ms "
        f"(speedup = {loop_mlp_ms/max(bmm_mlp_ms,1e-4):.2f}x, parity={bmm_parity:.2e}) | "
        f"est 64L decode with bmm = {dc_bmm_tok_s:.2f} tok/s"
    )

    del layer, rotary_emb, sd, x_pf, x_dc, x_mlp_dc, x_test
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "strict_load_ok": True,
        "native_parity_rel_mse": nat_parity,
        "bmm_parity_rel_mse": bmm_parity,
        "prefill_1x512_1layer_ms": round(pf_ms, 2),
        "prefill_1x512_est_64L_tok_s": round(pf_tok_s, 1),
        "decode_1x1_native_1layer_ms": round(dc_ms, 2),
        "decode_1x1_native_est_64L_tok_s": round(dc_tok_s, 2),
        "experts_1x1_native_loop_ms": round(loop_mlp_ms, 2),
        "experts_1x1_bmm_ms": round(bmm_mlp_ms, 2),
        "experts_1x1_bmm_speedup": round(loop_mlp_ms / max(bmm_mlp_ms, 1e-4), 2),
        "decode_1x1_bmm_est_64L_tok_s": round(dc_bmm_tok_s, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Pre-V3 Full Verification Suite for Ergo-48B-SlimMoE-v3.")
    parser.add_argument("--val-frac", type=float, default=0.125)
    parser.add_argument("--pca-k", type=int, default=8)
    parser.add_argument("--skip-phase-b", action="store_true", help="Run only Phase A (0 downloads)")
    args = parser.parse_args()

    t_global = time.time()
    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"=== Ergo-48B-SlimMoE-v3 Pre-Flight Verification | GPU: {props.name} ({props.total_memory/1e9:.2f} GB dec / {props.total_memory/(1024**3):.2f} GiB bin) ===")

    raw_cfg = load_raw_config()
    config = load_ergo_config()
    weight_map = load_weight_map()

    report = {"phase_a": {}, "phase_b": {}, "verdict": {}}
    csv_rows = []

    def _add_csv(section: str, layer: int, variant: str, m: dict, extra: str = ""):
        csv_rows.append({
            "section": section,
            "layer": layer,
            "variant": variant,
            "tr_mse": round(m["tr_mse"], 5) if math.isfinite(m["tr_mse"]) else "",
            "va_mse": round(m["va_mse"], 5),
            "va_tr_ratio": round(m["va_tr_ratio"], 3) if math.isfinite(m["va_tr_ratio"]) else "",
            "va_perp": round(m["va_perp"], 5),
            "cos_sim": round(m["cos_sim"], 4),
            "alpha_init": round(m["alpha_init"], 4),
            "s_eff_rank": round(m["s_rank"], 2),
            "t_eff_rank": round(m["t_rank"], 2),
            "zero_act_pct": round(m["zero_act_pct"], 3),
            "y_p99_s": round(m["y_p99_s"], 3),
            "y_p99_t": round(m["y_p99_t"], 3),
            "y_max_s": round(m["y_max_s"], 2),
            "y_max_t": round(m["y_max_t"], 2),
            "gmse_over_med": round(m["gmse_over_med"], 3),
            "extra": extra,
        })

    # ==================================================================================
    # PHASE A1: ANATOMY, SPLIT AUDIT, SPARSITY/ENERGY, TRAFFIC, JACCARD
    # ==================================================================================
    print("\n================ PHASE A: DEEP AUDIT ON LOCAL L32 SHARD (0 DOWNLOADS) ================")
    print("\n--- A1.1: Full 64-Layer Master Anatomy (from index + config, 0 downloads) ---")
    dense_layers, moe_layers = [], []
    for l in range(raw_cfg["num_hidden_layers"]):
        if f"layers.{l}.feed_forward.up_proj" in weight_map:
            moe_layers.append(l)
        else:
            dense_layers.append(l)
    l32_ff_keys = sorted([k for k in weight_map if k.startswith("layers.32.feed_forward.")])
    print(f"  Dense layers ({len(dense_layers)}): {dense_layers} | MoE 256-expert layers ({len(moe_layers)}): {moe_layers[0]}..{moe_layers[-1]}")
    print(f"  Routing: {raw_cfg['moe_routing_method']} | top_k={raw_cfg['num_experts_per_tok']} | routed_scaling_factor={raw_cfg['moe_routed_scaling_factor']:.6f}")
    print(f"  Quantization: {raw_cfg.get('quantization_config')} | Experts: 2 matrices (up_proj + down_proj, relu2, NO gate_proj)")
    print(f"  L32 FF tensor keys ({len(l32_ff_keys)}): {l32_ff_keys}")
    report["phase_a"]["a1_anatomy"] = {
        "dense_layers": dense_layers,
        "moe_layers_range": [moe_layers[0], moe_layers[-1]],
        "n_moe_layers": len(moe_layers),
        "routing": raw_cfg["moe_routing_method"],
        "routed_scaling_factor": raw_cfg["moe_routed_scaling_factor"],
        "quant_config": raw_cfg.get("quantization_config"),
        "ff_keys_sample": l32_ff_keys,
    }

    # Load canary_L32.pt & decode calib_tokens.pt[:128] for domain audit
    cache_l32 = torch.load(os.path.join(CACHE_DIR, "canary_L32.pt"), map_location="cpu", weights_only=True)
    x_all, y_all = cache_l32["X_ffn"], cache_l32["Y_target"]  # [128, 512, 8192]
    N, S, H = x_all.shape
    n_val = max(1, int(round(N * args.val_frac)))
    n_train = N - n_val
    x_tr = x_all[:n_train].reshape(-1, H)
    y_tr = y_all[:n_train].reshape(-1, H)
    x_va = x_all[n_train:].reshape(-1, H)
    y_va = y_all[n_train:].reshape(-1, H)

    print("\n--- A1.2: Train vs Val Split Audit (Norms, Unaliased EffRank & Decoded Domains) ---")
    y_tr_norms = y_tr.float().norm(dim=-1)
    y_va_norms = y_va.float().norm(dim=-1)
    _, er_tr_rand = compute_eff_rank(y_tr, mode="random", seed=123)
    _, er_va_rand = compute_eff_rank(y_va, mode="random", seed=123)
    _, er_full_strided = compute_eff_rank(y_all, mode="strided")
    _, er_va_strided = compute_eff_rank(y_va, mode="strided")

    tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR, trust_remote_code=True)
    calib_toks = torch.load(CALIB_TOKENS_PATH, map_location="cpu", weights_only=True)[:N]
    tr_domains, va_domains = {}, {}
    val_seq_domains = []
    for i in range(N):
        txt = tok.decode(calib_toks[i].tolist(), skip_special_tokens=False)
        dom = classify_sequence_domain(txt)
        if i < n_train:
            tr_domains[dom] = tr_domains.get(dom, 0) + 1
        else:
            va_domains[dom] = va_domains.get(dom, 0) + 1
            val_seq_domains.append(dom)

    print(
        f"  ||Y_target||_2  TRAIN: mean={y_tr_norms.mean():.2f}, p99={torch.quantile(y_tr_norms, 0.99):.2f}, max={y_tr_norms.max():.2f} | "
        f"VAL: mean={y_va_norms.mean():.2f}, p99={torch.quantile(y_va_norms, 0.99):.2f}, max={y_va_norms.max():.2f}"
    )
    print(f"  EffRank (RANDOM unaliased, seed=123): TRAIN={er_tr_rand:.1f} vs VAL={er_va_rand:.1f}")
    print(f"  EffRank (OLD STRIDED alias check):    FULL(::128 -> 25% pos-0)={er_full_strided:.1f} vs VAL(::16 -> 3% pos-0)={er_va_strided:.1f}")
    print(f"  Decoded domains TRAIN ({n_train} seqs): {tr_domains}")
    print(f"  Decoded domains VAL   ({n_val} seqs):   {va_domains}")
    report["phase_a"]["a1_split_audit"] = {
        "train_norm_mean_p99_max": [round(float(y_tr_norms.mean()), 2), round(float(torch.quantile(y_tr_norms, 0.99)), 2), round(float(y_tr_norms.max()), 2)],
        "val_norm_mean_p99_max": [round(float(y_va_norms.mean()), 2), round(float(torch.quantile(y_va_norms, 0.99)), 2), round(float(y_va_norms.max()), 2)],
        "eff_rank_random_train_val": [round(er_tr_rand, 2), round(er_va_rand, 2)],
        "eff_rank_strided_full_val": [round(er_full_strided, 2), round(er_va_strided, 2)],
        "train_domains": tr_domains,
        "val_domains": va_domains,
    }

    # Load persistent L32 shard weights + Teacher-PCA V_k (train-only)
    l32_shard_path = ensure_layer_shard(weight_map, 32, L32_SHARD_DIR)
    w_up_fp8, w_dn_fp8, exp_norm, gate_kernel, router_bias = load_teacher_layer_weights(l32_shard_path, 32, device)
    v_k = fit_train_pca_basis(y_tr, args.pca_k, device)

    # A1.3 & A1.4: Sparsity, energy curve, traffic, and all 5 importance scores
    print("\n--- A1.3 & A1.4: Sparsity, Top-k Energy Curve & 256-Expert Traffic on L32 ---")
    imp_all = compute_all_importance_and_diagnostics(
        x_tr, w_up_fp8, w_dn_fp8, exp_norm, gate_kernel, router_bias, v_k, config, device, compute_energy_curve=True
    )
    freq = imp_all["freq"].cpu()
    load_cv = float(freq.std(unbiased=False).item() / max(freq.mean().item(), 1e-12))
    n_lt32 = int((freq < 32).sum().item())
    n_lt96 = int((freq < 96).sum().item())
    n_lt192 = int((freq < 192).sum().item())
    print(
        f"  relu^2 exact-zero sparsity per expert: mean={imp_all['sparsity_mean_pct']:.2f}% "
        f"(p10={imp_all['sparsity_p10_pct']:.2f}%, p90={imp_all['sparsity_p90_pct']:.2f}%)"
    )
    ec_str = " | ".join([f"k={k}: {d['mean_pct']:.1f}% [{d['p10_pct']:.1f}-{d['p90_pct']:.1f}%]" for k, d in imp_all["energy_curve"].items()])
    print(f"  Energy retained (mean [p10-p90]): {ec_str}")
    print(
        f"  Traffic (57,344 tok x Top-8): min={int(freq.min())}, p5={int(torch.quantile(freq, 0.05))}, "
        f"med={int(freq.median())}, p95={int(torch.quantile(freq, 0.95))}, max={int(freq.max())} | "
        f"load_cv={load_cv:.3f} | <32: {n_lt32}, <96: {n_lt96}, <192: {n_lt192} / 256"
    )
    report["phase_a"]["a1_sparsity_traffic"] = {
        "sparsity_pct": [round(imp_all["sparsity_mean_pct"], 2), round(imp_all["sparsity_p10_pct"], 2), round(imp_all["sparsity_p90_pct"], 2)],
        "energy_curve": imp_all["energy_curve"],
        "traffic_min_p5_med_p95_max": [int(freq.min()), int(torch.quantile(freq, 0.05)), int(freq.median()), int(torch.quantile(freq, 0.95)), int(freq.max())],
        "load_cv": round(load_cv, 4),
        "experts_lt_32_96_192": [n_lt32, n_lt96, n_lt192],
    }

    # A1.5: Winner's Curse Jaccard stability (H1 vs H2, and Train vs Val-Oracle)
    print("\n--- A1.5: Winner's Curse Selection Stability (Jaccard Top-96) ---")
    half = n_train // 2
    imp_h1 = compute_all_importance_and_diagnostics(x_all[:half].reshape(-1, H), w_up_fp8, w_dn_fp8, exp_norm, gate_kernel, router_bias, v_k, config, device)
    imp_h2 = compute_all_importance_and_diagnostics(x_all[half:n_train].reshape(-1, H), w_up_fp8, w_dn_fp8, exp_norm, gate_kernel, router_bias, v_k, config, device)
    imp_vo = compute_all_importance_and_diagnostics(x_va, w_up_fp8, w_dn_fp8, exp_norm, gate_kernel, router_bias, v_k, config, device)

    def _jaccard_stats(sc_a, sc_b, k=96):
        ia = sc_a.topk(k, dim=-1).indices.cpu()
        ib = sc_b.topk(k, dim=-1).indices.cpu()
        j = []
        for e in range(ia.shape[0]):
            sa, sb = set(ia[e].tolist()), set(ib[e].tolist())
            j.append(len(sa & sb) / float(len(sa | sb)))
        jt = torch.tensor(j)
        return round(float(jt.mean()), 4), round(float(torch.quantile(jt, 0.10)), 4), round(float(torch.quantile(jt, 0.90)), 4)

    j_h1_h2 = _jaccard_stats(imp_h1["L2_RMS"], imp_h2["L2_RMS"], 96)
    j_tr_va = _jaccard_stats(imp_all["L2_RMS"], imp_vo["L2_RMS"], 96)
    j_na_h1_h2 = _jaccard_stats(imp_h1["NormAware_L2"], imp_h2["NormAware_L2"], 96)
    print(f"  Jaccard H1 vs H2 (L2_RMS, 28k vs 28k tok):       mean={j_h1_h2[0]:.4f} (p10={j_h1_h2[1]:.4f}, p90={j_h1_h2[2]:.4f})")
    print(f"  Jaccard H1 vs H2 (NormAware_L2):                 mean={j_na_h1_h2[0]:.4f} (p10={j_na_h1_h2[1]:.4f}, p90={j_na_h1_h2[2]:.4f})")
    print(f"  Jaccard Train vs Val-Oracle (57k vs 8k, L2_RMS): mean={j_tr_va[0]:.4f} (p10={j_tr_va[1]:.4f}, p90={j_tr_va[2]:.4f})")
    report["phase_a"]["a1_jaccard"] = {"h1_h2_l2": j_h1_h2, "h1_h2_norm_aware": j_na_h1_h2, "train_vs_val_oracle_l2": j_tr_va}
    del imp_h1, imp_h2, imp_vo

    # ==================================================================================
    # PHASE A2: NEURON SELECTION CRITERIA (d_keep=96, scale_only)
    # ==================================================================================
    print("\n--- A2: Neuron Selection Criteria Comparison (`d_keep=96`, `scale_only`) ---")
    criteria = ["L2_RMS", "NormAware_L2", "L1_abs", "Ortho_Vk_NormAware", "Blend_50_50"]
    a2_results = {}
    for cname in criteria:
        w_u, w_d, _ = extract_slimmed_weights(w_up_fp8, w_dn_fp8, imp_all[cname], 96, device)
        sc = fit_global_post_norm_scale(w_u, w_d, exp_norm, gate_kernel, router_bias, x_tr, y_tr, config, device)
        en_s = exp_norm * sc
        m = evaluate_slimmed_256(w_u, w_d, en_s, gate_kernel, router_bias, x_tr, y_tr, x_va, y_va, v_k, er_va_rand, config, device)
        a2_results[cname] = m
        _add_csv("A2_select", 32, f"{cname}_scale_only", m, f"scale={sc:.4f}")
        print(
            f"  [{cname:<18s}] tr={m['tr_mse']:.4f} | va={m['va_mse']:.4f} (va/tr={m['va_tr_ratio']:.2f}x) | "
            f"va_perp={m['va_perp']:.4f} | Cos={m['cos_sim']:.4f} | EffRank={m['s_rank']:.1f}/{er_va_rand:.1f} | "
            f"zero_act={m['zero_act_pct']:.2f}% | Y_max={m['y_max_s']:.0f}/{m['y_max_t']:.0f} g/m={m['gmse_over_med']:.2f}",
            flush=True,
        )
        del w_u, w_d, en_s
    torch.cuda.empty_cache()

    # Winner selection rule: keep L2_RMS if best is within 0.002 of L2_RMS in va_MSE
    best_crit = min(criteria, key=lambda c: a2_results[c]["va_mse"])
    if a2_results["L2_RMS"]["va_mse"] - a2_results[best_crit]["va_mse"] <= 0.002:
        win_crit = "L2_RMS"
    else:
        win_crit = best_crit
    print(f"  => A2 Winner criterion: `{win_crit}` (best raw={best_crit}, va_MSE={a2_results[best_crit]['va_mse']:.4f} vs L2_RMS={a2_results['L2_RMS']['va_mse']:.4f})")
    report["phase_a"]["a2_winner"] = win_crit

    # ==================================================================================
    # PHASE A3: CLOSED-FORM PRE-RMSNORM RIDGE 96x96 + lam_rel SWEEP + alpha_post & c_e
    # ==================================================================================
    print(f"\n--- A3: Pre-RMSNorm Closed-Form Ridge 96x96 Sweep (criterion={win_crit}) ---")
    t_r0 = time.time()
    w_up_win, w_dn_win, keep_idx_win = extract_slimmed_weights(w_up_fp8, w_dn_fp8, imp_all[win_crit], 96, device)
    sc_base = fit_global_post_norm_scale(w_up_win, w_dn_win, exp_norm, gate_kernel, router_bias, x_tr, y_tr, config, device)
    en_scale_only = exp_norm * sc_base
    m_scale_only = a2_results[win_crit]

    G_cpu, B_cpu, T_cnt = accumulate_ridge_gram_and_rhs(
        x_tr, w_up_fp8, w_dn_fp8, keep_idx_win, gate_kernel, router_bias, config, device
    )
    t_accum = time.time() - t_r0
    print(f"  Accumulated 256 Gram/RHS matrices (96x96) in {t_accum:.1f}s. Sweeping lam_rel in CPU FP64...", flush=True)

    lam_grid = [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.3, 1.0]
    a3_sweep = {}
    best_lam = None
    best_va_mse = float("inf")
    best_w_dn = None
    best_rstats = None

    for lam_rel in lam_grid:
        t_s = time.time()
        w_dn_r, rstats = solve_ridge_cpu_fp64(w_dn_win, G_cpu, B_cpu, T_cnt, lam_rel, device)
        t_solve = time.time() - t_s
        m = evaluate_slimmed_256(w_up_win, w_dn_r, exp_norm, gate_kernel, router_bias, x_tr, y_tr, x_va, y_va, v_k, er_va_rand, config, device)
        a3_sweep[str(lam_rel)] = {**m, **rstats, "solve_s": round(t_solve, 2)}
        extra = (
            f"dW_rel(m/p95/mx)={rstats['dw_rel_mean']:.2f}/{rstats['dw_rel_p95']:.2f}/{rstats['dw_rel_max']:.2f} "
            f"cold={rstats['n_skip_cold_lt32']} boost={rstats['n_boost_lam_lt2dk']} solve={t_solve:.2f}s"
        )
        _add_csv("A3_ridge", 32, f"Ridge_lam={lam_rel}", m, extra)
        print(
            f"  [lam={lam_rel:<6g}] tr={m['tr_mse']:.4f} | va={m['va_mse']:.4f} (va/tr={m['va_tr_ratio']:.2f}x) | "
            f"va_perp={m['va_perp']:.4f} | Cos={m['cos_sim']:.4f} | alpha={m['alpha_init']:.3f} | "
            f"EffRank={m['s_rank']:.1f}/{er_va_rand:.1f} | Y_max={m['y_max_s']:.0f} g/m={m['gmse_over_med']:.2f} | "
            f"dW={rstats['dw_rel_mean']:.2f}/{rstats['dw_rel_p95']:.2f}/{rstats['dw_rel_max']:.2f} ({t_solve:.2f}s)",
            flush=True,
        )
        if m["nan"] == 0 and m["inf"] == 0 and m["va_mse"] < best_va_mse:
            best_va_mse = m["va_mse"]
            best_lam = lam_rel
            best_w_dn = w_dn_r.clone()
            best_rstats = rstats
        del w_dn_r

    # Post-Ridge scaling: (1) Global alpha_post, (2) Per-expert c_e folded into exp_norm
    alpha_post_g = fit_global_post_norm_scale(w_up_win, best_w_dn, exp_norm, gate_kernel, router_bias, x_tr, y_tr, config, device)
    en_post_g = exp_norm * alpha_post_g
    m_post_g = evaluate_slimmed_256(w_up_win, best_w_dn, en_post_g, gate_kernel, router_bias, x_tr, y_tr, x_va, y_va, v_k, er_va_rand, config, device)
    _add_csv("A3_ridge_post", 32, f"Ridge_lam={best_lam}+alpha_post", m_post_g, f"alpha_post={alpha_post_g:.4f}")
    print(
        f"  [Ridge+alpha_post={alpha_post_g:.4f}] tr={m_post_g['tr_mse']:.4f} | va={m_post_g['va_mse']:.4f} | "
        f"va_perp={m_post_g['va_perp']:.4f} | Cos={m_post_g['cos_sim']:.4f} | alpha={m_post_g['alpha_init']:.3f} | "
        f"EffRank={m_post_g['s_rank']:.1f}/{er_va_rand:.1f}"
    )

    c_e, n_ce_fb = fit_per_expert_post_norm_scales(
        w_up_win, best_w_dn, exp_norm, w_up_fp8, w_dn_fp8, gate_kernel, router_bias, x_tr, config, device
    )
    en_post_ce = exp_norm * c_e.unsqueeze(-1)
    m_post_ce = evaluate_slimmed_256(w_up_win, best_w_dn, en_post_ce, gate_kernel, router_bias, x_tr, y_tr, x_va, y_va, v_k, er_va_rand, config, device)
    _add_csv("A3_ridge_post", 32, f"Ridge_lam={best_lam}+per_expert_ce", m_post_ce, f"ce=[{c_e.min():.3f},{c_e.mean():.3f},{c_e.max():.3f}] fb={n_ce_fb}")
    print(
        f"  [Ridge+per_expert_ce] tr={m_post_ce['tr_mse']:.4f} | va={m_post_ce['va_mse']:.4f} | "
        f"va_perp={m_post_ce['va_perp']:.4f} | Cos={m_post_ce['cos_sim']:.4f} | alpha={m_post_ce['alpha_init']:.3f} | "
        f"EffRank={m_post_ce['s_rank']:.1f}/{er_va_rand:.1f} | c_e=[{c_e.min():.3f},{c_e.mean():.3f},{c_e.max():.3f}] fb={n_ce_fb}"
    )

    # Pick best post-norm variant for A4-A6 & B
    post_variants = [("raw", exp_norm, a3_sweep[str(best_lam)]), ("alpha_post", en_post_g, m_post_g), ("per_expert_ce", en_post_ce, m_post_ce)]
    best_post_name, best_en_win, best_ridge_m = min(post_variants, key=lambda x: x[2]["va_mse"])
    print(f"  => A3 Best Ridge: lam_rel={best_lam}, post_norm={best_post_name} -> va_MSE={best_ridge_m['va_mse']:.4f}, va_perp={best_ridge_m['va_perp']:.4f}, EffRank={best_ridge_m['s_rank']:.1f}")

    # Conditional 1-epoch light_ft if best Ridge > 0.135 va_MSE or > 0.85 va_perp
    if best_ridge_m["va_mse"] > 0.135 or best_ridge_m["va_perp"] > 0.85:
        print(f"  [Conditional Trigger] Best Ridge (va={best_ridge_m['va_mse']:.4f}, va_perp={best_ridge_m['va_perp']:.4f}) > target; running 1-epoch light_ft (lr=5e-5)...", flush=True)
        t_ft = time.time()
        wu_ft, wd_ft, en_ft = run_1ep_light_ft_on_slim(w_up_win, best_w_dn, best_en_win, gate_kernel, router_bias, x_tr, y_tr, config, device, lr=5e-5)
        m_ft = evaluate_slimmed_256(wu_ft, wd_ft, en_ft, gate_kernel, router_bias, x_tr, y_tr, x_va, y_va, v_k, er_va_rand, config, device)
        _add_csv("A3_ridge_ft", 32, f"Ridge_lam={best_lam}+1ep_FT", m_ft, f"ft_s={time.time()-t_ft:.1f}")
        print(
            f"  [Ridge+1ep_FT ({time.time()-t_ft:.1f}s)] tr={m_ft['tr_mse']:.4f} | va={m_ft['va_mse']:.4f} (va/tr={m_ft['va_tr_ratio']:.2f}x) | "
            f"va_perp={m_ft['va_perp']:.4f} | Cos={m_ft['cos_sim']:.4f} | EffRank={m_ft['s_rank']:.1f}/{er_va_rand:.1f}"
        )
        del wu_ft, wd_ft, en_ft
    report["phase_a"]["a3_best"] = {
        "best_lam_rel": best_lam,
        "best_post_norm": best_post_name,
        "accum_time_s": round(t_accum, 1),
        "va_mse": round(best_ridge_m["va_mse"], 5),
        "va_perp": round(best_ridge_m["va_perp"], 5),
        "eff_rank": round(best_ridge_m["s_rank"], 2),
        "dw_stats": best_rstats,
    }
    del G_cpu, B_cpu, T_cnt

    # ==================================================================================
    # PHASE A4: DATA CONVERGENCE CURVE (25% / 50% / 100% of train)
    # ==================================================================================
    print(f"\n--- A4: Data Convergence Curve (25% / 50% / 100% of train, criterion={win_crit}, lam={best_lam}) ---")
    a4_rows = []
    for frac in (0.25, 0.50, 1.00):
        n_sub = max(4, int(round(n_train * frac)))
        x_sub = x_all[:n_sub].reshape(-1, H)
        y_sub = y_all[:n_sub].reshape(-1, H)
        imp_sub = compute_all_importance_and_diagnostics(x_sub, w_up_fp8, w_dn_fp8, exp_norm, gate_kernel, router_bias, v_k, config, device)
        n_cold_192 = int((imp_sub["freq"] < 192).sum().item())
        wu_s, wd_s, kidx_s = extract_slimmed_weights(w_up_fp8, w_dn_fp8, imp_sub[win_crit], 96, device)
        Gs, Bs, Ts = accumulate_ridge_gram_and_rhs(x_sub, w_up_fp8, w_dn_fp8, kidx_s, gate_kernel, router_bias, config, device)
        wd_r, _ = solve_ridge_cpu_fp64(wd_s, Gs, Bs, Ts, best_lam, device)
        en_use = exp_norm
        if best_post_name == "per_expert_ce":
            ce_s, _ = fit_per_expert_post_norm_scales(wu_s, wd_r, exp_norm, w_up_fp8, w_dn_fp8, gate_kernel, router_bias, x_sub, config, device)
            en_use = exp_norm * ce_s.unsqueeze(-1)
        elif best_post_name == "alpha_post":
            ap_s = fit_global_post_norm_scale(wu_s, wd_r, exp_norm, gate_kernel, router_bias, x_sub, y_sub, config, device)
            en_use = exp_norm * ap_s
        m = evaluate_slimmed_256(wu_s, wd_r, en_use, gate_kernel, router_bias, x_sub, y_sub, x_va, y_va, v_k, er_va_rand, config, device)
        _add_csv("A4_data_curve", 32, f"train_{int(frac*100)}pct_{x_sub.shape[0]}tok", m, f"exp_lt192={n_cold_192}")
        a4_rows.append({"frac": frac, "tokens": x_sub.shape[0], "va_mse": round(m["va_mse"], 5), "va_perp": round(m["va_perp"], 5), "eff_rank": round(m["s_rank"], 2), "exp_lt192": n_cold_192})
        print(
            f"  [{int(frac*100):3d}% | {x_sub.shape[0]:6d} tok] tr={m['tr_mse']:.4f} | va={m['va_mse']:.4f} | "
            f"va_perp={m['va_perp']:.4f} | EffRank={m['s_rank']:.1f}/{er_va_rand:.1f} | zero_act={m['zero_act_pct']:.2f}% | exp<192={n_cold_192}/256",
            flush=True,
        )
        del imp_sub, wu_s, wd_s, kidx_s, Gs, Bs, Ts, wd_r
    report["phase_a"]["a4_data_curve"] = a4_rows

    # ==================================================================================
    # PHASE A5: d_keep SWEEP {64, 80, 88, 96, 112} + EXACT MEMORY / KV-CACHE BUDGET
    # ==================================================================================
    print(f"\n--- A5: d_keep Sweep & Exact Physical Memory / KV-Cache Budget ---")
    d_keep_list = [64, 80, 88, 96, 112]
    budget = compute_full_model_budget(raw_cfg, d_keep_list, device)
    print(
        f"  GPU VRAM (mem_get_info): total={budget['gpu_total_GB_dec']} GB dec ({budget['gpu_total_GiB_bin']} GiB bin) | "
        f"free_now={budget['gpu_free_now_GB_dec']} GB dec ({budget['gpu_free_now_GiB_bin']} GiB bin)"
    )
    print(f"  Fixed backbone: {budget['fixed_backbone_params_B']}B | Layers: {budget['n_local_layers']} local (win=512) + {budget['n_global_layers']} global NoPE")
    print(f"  KV Cache BF16 (GQA 8kv x 128hd): {budget['kv_cache_bf16']}")

    a5_perf = {}
    for dk in d_keep_list:
        wu_d, wd_d, kidx_d = extract_slimmed_weights(w_up_fp8, w_dn_fp8, imp_all[win_crit], dk, device)
        Gd, Bd, Td = accumulate_ridge_gram_and_rhs(x_tr, w_up_fp8, w_dn_fp8, kidx_d, gate_kernel, router_bias, config, device)
        wd_r, _ = solve_ridge_cpu_fp64(wd_d, Gd, Bd, Td, best_lam, device)
        en_use = exp_norm
        if best_post_name == "per_expert_ce":
            ce_d, _ = fit_per_expert_post_norm_scales(wu_d, wd_r, exp_norm, w_up_fp8, w_dn_fp8, gate_kernel, router_bias, x_tr, config, device)
            en_use = exp_norm * ce_d.unsqueeze(-1)
        elif best_post_name == "alpha_post":
            ap_d = fit_global_post_norm_scale(wu_d, wd_r, exp_norm, gate_kernel, router_bias, x_tr, y_tr, config, device)
            en_use = exp_norm * ap_d
        m = evaluate_slimmed_256(wu_d, wd_r, en_use, gate_kernel, router_bias, x_tr, y_tr, x_va, y_va, v_k, er_va_rand, config, device)
        b_row = [r for r in budget["by_d_keep"] if r["d_keep"] == dk][0]
        align_tag = "" if b_row["mult_of_32"] else " [NON-MULT-32]"
        _add_csv("A5_dkeep", 32, f"d_keep={dk}", m, f"params={b_row['total_params_B']}B BF16={b_row['bf16_GB_dec']}GB/{b_row['bf16_GiB_bin']}GiB{align_tag}")
        a5_perf[dk] = {**b_row, "va_mse": round(m["va_mse"], 5), "va_perp": round(m["va_perp"], 5), "eff_rank": round(m["s_rank"], 2), "zero_act_pct": round(m["zero_act_pct"], 2)}
        print(
            f"  [d_keep={dk:3d}{align_tag:<14s}] {b_row['total_params_B']:5.2f}B (act {b_row['active_params_B']:.2f}B) | "
            f"{b_row['bf16_GB_dec']:6.2f} GB / {b_row['bf16_GiB_bin']:5.2f} GiB (headroom {b_row['headroom_vs_total_GiB']:+.2f} GiB) | "
            f"va={m['va_mse']:.4f} | va_perp={m['va_perp']:.4f} | EffRank={m['s_rank']:.1f} | zero_act={m['zero_act_pct']:.2f}%",
            flush=True,
        )
        del wu_d, wd_d, kidx_d, Gd, Bd, Td, wd_r
    report["phase_a"]["a5_budget_and_dkeep"] = {"budget": budget, "perf": a5_perf}

    # ==================================================================================
    # PHASE A6: DRIFT NOISE STRESS, EN/ES & BOS BREAKDOWN, BF16 ROUNDTRIP
    # ==================================================================================
    print("\n--- A6.1: Drift Stress Test (5% / 10% / 20% Gaussian Noise on X_val) ---")
    torch.manual_seed(999)
    x_va_f = x_va.float()
    x_va_norm = x_va_f.norm()
    _, _, _, clean_topk = forward_slimmed_256(
        x_va.to(device=device, dtype=torch.bfloat16), w_up_win, best_w_dn, best_en_win,
        gate_kernel, router_bias, config.num_experts_per_tok, float(config.moe_routed_scaling_factor), config.rms_norm_eps,
    )
    noise_results = {}
    for pct in (0.05, 0.10, 0.20):
        raw_n = torch.randn_like(x_va_f)
        x_noisy = (x_va_f + raw_n * (pct * x_va_norm / raw_n.norm())).to(torch.bfloat16)
        _, _, _, noisy_topk = forward_slimmed_256(
            x_noisy.to(device=device), w_up_win, best_w_dn, best_en_win,
            gate_kernel, router_bias, config.num_experts_per_tok, float(config.moe_routed_scaling_factor), config.rms_norm_eps,
        )
        # % of Top-8 assignments flipped (set difference per token)
        flips = 0
        c_cpu, n_cpu = clean_topk.cpu(), noisy_topk.cpu()
        for t in range(c_cpu.shape[0]):
            flips += len(set(c_cpu[t].tolist()) - set(n_cpu[t].tolist()))
        flip_pct = 100.0 * flips / float(c_cpu.numel())

        m_so_n = evaluate_slimmed_256(w_up_win, w_dn_win, en_scale_only, gate_kernel, router_bias, None, None, x_noisy, y_va, v_k, er_va_rand, config, device)
        m_rg_n = evaluate_slimmed_256(w_up_win, best_w_dn, best_en_win, gate_kernel, router_bias, None, None, x_noisy, y_va, v_k, er_va_rand, config, device)
        noise_results[f"{int(pct*100)}pct"] = {
            "flip_pct": round(flip_pct, 2),
            "scale_only_va_mse": round(m_so_n["va_mse"], 5),
            "ridge_va_mse": round(m_rg_n["va_mse"], 5),
            "scale_only_va_perp": round(m_so_n["va_perp"], 5),
            "ridge_va_perp": round(m_rg_n["va_perp"], 5),
        }
        _add_csv("A6_noise", 32, f"scale_only_noise{int(pct*100)}", m_so_n, f"flips={flip_pct:.1f}%")
        _add_csv("A6_noise", 32, f"ridge_noise{int(pct*100)}", m_rg_n, f"flips={flip_pct:.1f}%")
        print(
            f"  [Noise {int(pct*100):2d}% | flips={flip_pct:5.1f}%] "
            f"scale_only: va={m_so_n['va_mse']:.4f} perp={m_so_n['va_perp']:.4f} max={m_so_n['y_max_s']:.0f} | "
            f"Ridge: va={m_rg_n['va_mse']:.4f} perp={m_rg_n['va_perp']:.4f} max={m_rg_n['y_max_s']:.0f}",
            flush=True,
        )

    print("\n--- A6.2: Breakdown by Domain (EN vs ES) & Position (BOS 0..3 vs Rest) ---")
    x_va_3d = x_all[n_train:]  # [16, 512, H]
    y_va_3d = y_all[n_train:]
    a6_slices = {}
    for label, mask_3d in [
        ("BOS_pos_0..3", torch.cat([torch.ones((n_val, 4), dtype=torch.bool), torch.zeros((n_val, S - 4), dtype=torch.bool)], dim=1)),
        ("REST_pos_4..511", torch.cat([torch.zeros((n_val, 4), dtype=torch.bool), torch.ones((n_val, S - 4), dtype=torch.bool)], dim=1)),
    ]:
        xs = x_va_3d[mask_3d]
        ys = y_va_3d[mask_3d]
        ms = evaluate_slimmed_256(w_up_win, best_w_dn, best_en_win, gate_kernel, router_bias, None, None, xs, ys, v_k, er_va_rand, config, device)
        a6_slices[label] = {"n_tok": int(xs.shape[0]), "va_mse": round(ms["va_mse"], 5), "va_perp": round(ms["va_perp"], 5), "y_max": round(ms["y_max_s"], 1)}
        print(f"  [{label:<16s} | {xs.shape[0]:4d} tok] va_MSE={ms['va_mse']:.4f} | va_perp={ms['va_perp']:.4f} | Y_max={ms['y_max_s']:.1f} (T:{ms['y_max_t']:.1f})")
    for dom in ("EN", "ES", "Chat", "Code"):
        d_idx = [i for i, d in enumerate(val_seq_domains) if d == dom]
        if not d_idx:
            continue
        xs = x_va_3d[d_idx].reshape(-1, H)
        ys = y_va_3d[d_idx].reshape(-1, H)
        ms = evaluate_slimmed_256(w_up_win, best_w_dn, best_en_win, gate_kernel, router_bias, None, None, xs, ys, v_k, er_va_rand, config, device)
        a6_slices[f"domain_{dom}"] = {"n_seqs": len(d_idx), "va_mse": round(ms["va_mse"], 5), "va_perp": round(ms["va_perp"], 5), "y_max": round(ms["y_max_s"], 1)}
        print(f"  [Domain {dom:<8s} | {len(d_idx):2d} seqs] va_MSE={ms['va_mse']:.4f} | va_perp={ms['va_perp']:.4f} | Y_max={ms['y_max_s']:.1f} (T:{ms['y_max_t']:.1f})")

    print("\n--- A6.3: BF16 Roundtrip Fidelity Check ---")
    m_bf16 = evaluate_slimmed_256(
        w_up_win.to(torch.bfloat16), best_w_dn.to(torch.bfloat16), best_en_win.to(torch.bfloat16),
        gate_kernel.to(torch.bfloat16), router_bias.to(torch.bfloat16),
        None, None, x_va, y_va, v_k, er_va_rand, config, device, compute_dtype=torch.bfloat16,
    )
    bf16_diff = abs(m_bf16["va_mse"] - best_ridge_m["va_mse"])
    print(f"  [BF16 Roundtrip] va_MSE={m_bf16['va_mse']:.5f} vs FP32-weights={best_ridge_m['va_mse']:.5f} | |diff|={bf16_diff:.6f} | NaN={m_bf16['nan']} Inf={m_bf16['inf']}")
    report["phase_a"]["a6_stress_slices_bf16"] = {
        "noise": noise_results,
        "slices": a6_slices,
        "bf16_roundtrip": {"va_mse": round(m_bf16["va_mse"], 5), "abs_diff": round(bf16_diff, 6), "nan": m_bf16["nan"], "inf": m_bf16["inf"]},
    }

    # ==================================================================================
    # PHASE A -> PHASE B GATE
    # ==================================================================================
    n10 = noise_results["10pct"]
    gate_issues = []
    if m_bf16["nan"] > 0 or m_bf16["inf"] > 0:
        gate_issues.append("NaN/Inf in BF16 roundtrip")
    if best_rstats["dw_rel_p95"] > 5.0:
        gate_issues.append(f"dW p95 ratio too large ({best_rstats['dw_rel_p95']:.2f} > 5.0)")
    if n10["ridge_va_mse"] > 1.35 * n10["scale_only_va_mse"]:
        gate_issues.append(f"Ridge amplifies 10% noise ({n10['ridge_va_mse']:.4f} > 1.35 * {n10['scale_only_va_mse']:.4f})")
    phase_a_ok = len(gate_issues) == 0
    print(f"\n=== PHASE A GATE: {'PASS -> PROCEEDING TO PHASE B' if phase_a_ok else 'FAIL -> STOPPING (' + '; '.join(gate_issues) + ')'} ===", flush=True)
    report["phase_a"]["gate_pass"] = phase_a_ok
    report["phase_a"]["gate_issues"] = gate_issues

    # Save L32 best tensors in CPU RAM for B2 native test before freeing L32 teacher FP8
    l32_w_up_for_b2 = w_up_win.cpu()
    l32_w_dn_for_b2 = best_w_dn.cpu()
    l32_en_for_b2 = best_en_win.cpu()
    l32_gk_for_b2 = gate_kernel.cpu()
    l32_rb_for_b2 = router_bias.cpu()
    l32_x_va_for_b2 = x_va.clone()

    del w_up_fp8, w_dn_fp8, exp_norm, gate_kernel, router_bias, imp_all, w_up_win, w_dn_win, best_w_dn, en_scale_only, en_post_g, en_post_ce, cache_l32, x_all, y_all, x_tr, y_tr, x_va, y_va, v_k
    gc.collect()
    torch.cuda.empty_cache()

    # ==================================================================================
    # PHASE B: EXTREMA (L02, L63) + NATIVE ErgoForCausalLM strict=True & SPEED BENCHMARK
    # ==================================================================================
    if phase_a_ok and not args.skip_phase_b:
        print("\n================ PHASE B: EXTREMA (L02, L63) & NATIVE ErgoForCausalLM ================")
        extrema_summary = {}
        dense_refs = {2: (0.4341, 21.2), 63: (0.1571, 24.0)}

        for l_ext in (2, 63):
            print(f"\n--- B1: Validating Extrema Layer L{l_ext:02d} (criterion={win_crit}, lam={best_lam}) ---", flush=True)
            sh_ext = ensure_layer_shard(weight_map, l_ext, EXTREMA_DIR)
            c_ext = torch.load(os.path.join(CACHE_DIR, f"canary_L{l_ext:02d}.pt"), map_location="cpu", weights_only=True)
            xa, ya = c_ext["X_ffn"], c_ext["Y_target"]
            xt, yt = xa[:n_train].reshape(-1, H), ya[:n_train].reshape(-1, H)
            xv, yv = xa[n_train:].reshape(-1, H), ya[n_train:].reshape(-1, H)
            _, t_er_ext = compute_eff_rank(yv, mode="random", seed=123)
            vk_ext = fit_train_pca_basis(yt, args.pca_k, device)

            wu_f, wd_f, en_f, gk_f, rb_f = load_teacher_layer_weights(sh_ext, l_ext, device)
            par = verify_teacher_parity(xv, yv, wu_f, wd_f, en_f, gk_f, rb_f, config, device)
            print(f"  [L{l_ext:02d} Teacher Parity] RelMSE = {par:.8f} ({'PASS < 1e-3' if par < 1e-3 else 'FAIL'})", flush=True)
            if par >= 1e-3:
                print(f"  [SKIP L{l_ext:02d}] Parity check failed!")
                extrema_summary[f"L{l_ext:02d}"] = {"parity_pass": False, "parity": par}
                continue

            imp_e = compute_all_importance_and_diagnostics(xt, wu_f, wd_f, en_f, gk_f, rb_f, vk_ext, config, device)
            wu_s, wd_s, kidx_e = extract_slimmed_weights(wu_f, wd_f, imp_e[win_crit], 96, device)

            # 1. scale_only
            sc_e = fit_global_post_norm_scale(wu_s, wd_s, en_f, gk_f, rb_f, xt, yt, config, device)
            m_so_e = evaluate_slimmed_256(wu_s, wd_s, en_f * sc_e, gk_f, rb_f, xt, yt, xv, yv, vk_ext, t_er_ext, config, device)
            _add_csv("B1_extrema", l_ext, "scale_only", m_so_e, f"scale={sc_e:.4f}")

            # 2. Ridge (same lam_rel)
            Ge, Be, Te = accumulate_ridge_gram_and_rhs(xt, wu_f, wd_f, kidx_e, gk_f, rb_f, config, device)
            wd_r, rst_e = solve_ridge_cpu_fp64(wd_s, Ge, Be, Te, best_lam, device)
            m_rg_e = evaluate_slimmed_256(wu_s, wd_r, en_f, gk_f, rb_f, xt, yt, xv, yv, vk_ext, t_er_ext, config, device)
            _add_csv("B1_extrema", l_ext, f"Ridge_lam={best_lam}", m_rg_e, f"dW_p95={rst_e['dw_rel_p95']:.2f}")

            # 3. Ridge + per-expert c_e
            ce_ext, fb_ext = fit_per_expert_post_norm_scales(wu_s, wd_r, en_f, wu_f, wd_f, gk_f, rb_f, xt, config, device)
            m_ce_e = evaluate_slimmed_256(wu_s, wd_r, en_f * ce_ext.unsqueeze(-1), gk_f, rb_f, xt, yt, xv, yv, vk_ext, t_er_ext, config, device)
            _add_csv("B1_extrema", l_ext, f"Ridge_lam={best_lam}+ce", m_ce_e, f"ce=[{ce_ext.min():.3f},{ce_ext.mean():.3f},{ce_ext.max():.3f}] fb={fb_ext}")

            d_mse, d_er = dense_refs[l_ext]
            print(f"  [L{l_ext:02d} REF 48B Dense [full]] va={d_mse:.4f} | EffRank={d_er:.1f}")
            print(f"  [L{l_ext:02d} scale_only          ] tr={m_so_e['tr_mse']:.4f} | va={m_so_e['va_mse']:.4f} | va_perp={m_so_e['va_perp']:.4f} | Cos={m_so_e['cos_sim']:.4f} | EffRank={m_so_e['s_rank']:.1f}/{t_er_ext:.1f} | zero={m_so_e['zero_act_pct']:.2f}%")
            print(f"  [L{l_ext:02d} Ridge lam={best_lam:<5g}    ] tr={m_rg_e['tr_mse']:.4f} | va={m_rg_e['va_mse']:.4f} | va_perp={m_rg_e['va_perp']:.4f} | Cos={m_rg_e['cos_sim']:.4f} | EffRank={m_rg_e['s_rank']:.1f}/{t_er_ext:.1f} | dW_p95={rst_e['dw_rel_p95']:.2f}")
            print(f"  [L{l_ext:02d} Ridge + c_e         ] tr={m_ce_e['tr_mse']:.4f} | va={m_ce_e['va_mse']:.4f} | va_perp={m_ce_e['va_perp']:.4f} | Cos={m_ce_e['cos_sim']:.4f} | EffRank={m_ce_e['s_rank']:.1f}/{t_er_ext:.1f}")
            extrema_summary[f"L{l_ext:02d}"] = {
                "parity": par,
                "scale_only": {"va_mse": round(m_so_e["va_mse"], 5), "va_perp": round(m_so_e["va_perp"], 5), "eff_rank": round(m_so_e["s_rank"], 2), "t_rank": round(t_er_ext, 2)},
                "ridge": {"va_mse": round(m_rg_e["va_mse"], 5), "va_perp": round(m_rg_e["va_perp"], 5), "eff_rank": round(m_rg_e["s_rank"], 2), "dw_p95": round(rst_e["dw_rel_p95"], 3)},
                "ridge_ce": {"va_mse": round(m_ce_e["va_mse"], 5), "va_perp": round(m_ce_e["va_perp"], 5), "eff_rank": round(m_ce_e["s_rank"], 2)},
            }
            del c_ext, xa, ya, xt, yt, xv, yv, vk_ext, wu_f, wd_f, en_f, gk_f, rb_f, imp_e, wu_s, wd_s, kidx_e, Ge, Be, Te, wd_r
            gc.collect()
            torch.cuda.empty_cache()

        report["phase_b"]["b1_extrema"] = extrema_summary

        # B2: Native ErgoDecoderLayer strict=True + Speed Benchmark on L32
        b2_res = run_b2_native_layer_and_benchmark(
            l32_shard_path, 32,
            l32_w_up_for_b2.to(device), l32_w_dn_for_b2.to(device), l32_en_for_b2.to(device),
            l32_gk_for_b2.to(device), l32_rb_for_b2.to(device),
            l32_x_va_for_b2, device,
        )
        report["phase_b"]["b2_native_and_speed"] = b2_res

    # Save structured CSV and JSON
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved structured outputs:\n  - {OUT_CSV}\n  - {OUT_JSON}")
    print(f"Total runtime: {time.time() - t_global:.1f}s")


if __name__ == "__main__":
    main()
