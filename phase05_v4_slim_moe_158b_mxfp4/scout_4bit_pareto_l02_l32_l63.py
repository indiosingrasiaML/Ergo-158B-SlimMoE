"""
Zero-Download 4-Bit Pareto Scout on Cached Canaries (`L02`, `L32`, `L63`).

Answers the decisive architectural question for ~90 GiB VRAM deployment on gfx1151
(comparing 48B BF16 vs 125B–158B 4-bit MXFP4/GGUF across all 3 compression axes):
  - Axis 1 (Pure Slimming, E=256 frozen exact router, Ridge + c_e + MXFP4 sim):
      256x96 (48.6B v3 baseline), 256x192 (73.9B), 256x384 (124.7B),
      256x512 (158.5B), 256x1024 (293.8B ref)
  - Axis 2 (Pure REAP Expert Pruning, d_exp=4096 100% INTACT MXFP4, 0 neuron pruning):
      24x4096 (124.7B), 32x4096 (158.5B), 64x4096 (293.8B), 128x4096 (564.4B ref)
      Evaluated both zero-shot (exact bit-for-bit MXFP4 copy!) and + joint c_e scale.
  - Axis 3 (2D Hybrid REAP E_keep + Slim d_keep + Ridge + c_e + MXFP4 sim):
      48.6B iso-param:  128x192, 64x384   (vs 256x96)
      124.7B iso-param: 128x768, 64x1536  (vs 256x384 & 24x4096)
      158.5B iso-param: 128x1024, 64x2048 (vs 256x512 & 32x4096)

Metrics reported per (layer, config):
  - Routed-only: `va_MSE_bf16`, `va_MSE_mxfp4`, `va_perp_mxfp4`, `Cos_rt`, `EffRank S/T`
  - Total FFN (routed + intact shared_experts): `va_MSE_tot`, `Cos_tot`
  - Exact memory footprints: `BF16_GiB`, `HF_BF16+MXFP4_GiB`, `GGUF_Q8+MXFP4_GiB`, `Active_B`

Uses ONLY already-cached local shards (`l32_shard_cache/`, `extrema_cache/`) and
`teacher_cache/canary_L{02,32,63}.pt` -> ZERO downloads!
Outputs:
  - `v3_prep/scout_4bit_pareto.csv`
  - `v3_prep/scout_4bit_pareto_summary.md`
"""

import csv
import gc
import json
import math
import os
import sys
import time

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch
import torch.nn.functional as F
from safetensors import safe_open

V3_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V3_PREP_DIR)
SCOUT_DIR = os.path.join(WORKSPACE_DIR, "v2_1_prep", "scout")
META_DIR = os.path.join(WORKSPACE_DIR, "v2_1_prep", "ergo_meta")
CACHE_DIR = os.path.join(SCOUT_DIR, "teacher_cache")
L32_DIR = os.path.join(SCOUT_DIR, "l32_shard_cache")
EXTREMA_DIR = os.path.join(SCOUT_DIR, "extrema_cache")

OUT_CSV = os.path.join(V3_PREP_DIR, "scout_4bit_pareto.csv")
OUT_MD = os.path.join(V3_PREP_DIR, "scout_4bit_pareto_summary.md")

LAYERS = [2, 32, 63]
H = 8192
D_FULL = 4096
TOP_K = 8
LAM_REL = 0.3
EPS = 1e-12
ROUTED_SCALE = math.sqrt(8.0)

FP4_E2M1_VALS = [
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
   -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]
FP4_POS_LEVELS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

# (tag, tier_label, E_keep, d_keep)
CONFIG_GRID = [
    # 48.6B iso-param (fits BF16!)
    ("Slim 256x96 (v3)",  "48.6B",  256,   96),
    ("Hyb  128x192",      "48.6B",  128,  192),
    ("Hyb   64x384",      "48.6B",   64,  384),
    # 73.9B
    ("Slim 256x192",      "73.9B",  256,  192),
    # 124.7B iso-param (HF BF16-skel + MXFP4-exp sweet spot ~95 GiB!)
    ("Slim 256x384",      "124.7B", 256,  384),
    ("Hyb  128x768",      "124.7B", 128,  768),
    ("Hyb   64x1536",     "124.7B",  64, 1536),
    ("REAP  24x4096",     "124.7B",  24, 4096),
    # 158.5B iso-param (GGUF Q8-skel + MXFP4-exp sweet spot ~93 GiB!)
    ("Slim 256x512",      "158.5B", 256,  512),
    ("Hyb  128x1024",     "158.5B", 128, 1024),
    ("Hyb   64x2048",     "158.5B",  64, 2048),
    ("REAP  32x4096",     "158.5B",  32, 4096),
    # Upper references
    ("Slim 256x1024",     "293.8B", 256, 1024),
    ("REAP  64x4096",     "293.8B",  64, 4096),
    ("REAP 128x4096",     "564.4B", 128, 4096),
]


def model_budget(E_keep: int, d_keep: int) -> dict:
    """Exact 64-layer parameter & VRAM budget for native ErgoForCausalLM(num_experts=E_keep, moe_inter=d_keep)."""
    # Skeleton (measured exactly in Ergo-48B-SlimMoE-v3):
    # embed(2.147B) + lm_head(2.147B) + attn 64L(9.664B) + shared 63L(8.456B) + L0 dense(0.537B) + norms(0.014B)
    # + routers(63 * E_keep * 8192) + post_expert_norm(63 * E_keep * 8192)
    base_non_moe = 22.965e9
    router_and_enorm = 63 * 2 * E_keep * H
    skel_params = base_non_moe + router_and_enorm
    routed_params = 63 * 2 * E_keep * d_keep * H
    total_params = skel_params + routed_params

    active_routed = 63 * 2 * min(TOP_K, E_keep) * d_keep * H
    active_params = skel_params + active_routed

    bf16_gib = (total_params * 2.0) / (1024 ** 3)
    # HF native MXFP4: skeleton BF16 (+4.0 GiB keep_fp32_strict on embed/router/norms) + routed MXFP4 (0.53125 B/param)
    fp32_overhead = (2.147e9 + router_and_enorm + 0.014e9) * 2.0
    hf_mxfp4_gib = (skel_params * 2.0 + fp32_overhead + routed_params * 0.53125) / (1024 ** 3)
    # GGUF llama.cpp: skeleton Q8_0 (1.0625 B/param) + routed MXFP4 (0.53125 B/param)
    gguf_q8_mxfp4_gib = (skel_params * 1.0625 + routed_params * 0.53125) / (1024 ** 3)
    # GGUF llama.cpp aggressive: skeleton Q6_K (0.82 B/param) + routed MXFP4 (0.53125 B/param)
    gguf_q6_mxfp4_gib = (skel_params * 0.82 + routed_params * 0.53125) / (1024 ** 3)

    return {
        "total_B": total_params / 1e9,
        "routed_B": routed_params / 1e9,
        "active_B": active_params / 1e9,
        "bf16_gib": bf16_gib,
        "hf_mxfp4_gib": hf_mxfp4_gib,
        "gguf_q8_mxfp4_gib": gguf_q8_mxfp4_gib,
        "gguf_q6_mxfp4_gib": gguf_q6_mxfp4_gib,
    }


def locate_cached_shard(layer_idx: int) -> str:
    with open(os.path.join(META_DIR, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
        wmap = json.load(f)["weight_map"]
    shards = sorted({v for k, v in wmap.items() if k.startswith(f"layers.{layer_idx}.")})
    assert len(shards) == 1, f"Expected 1 shard for L{layer_idx}, got {shards}"
    sname = shards[0]
    for d in (L32_DIR, EXTREMA_DIR):
        p = os.path.join(d, sname)
        if os.path.exists(p) and os.path.getsize(p) > 1_000_000_000:
            return p
    raise FileNotFoundError(f"Cached shard {sname} for L{layer_idx} not found in {L32_DIR} or {EXTREMA_DIR}!")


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
    return out_tensor


@torch.no_grad()
def simulate_mxfp4_roundtrip(w: torch.Tensor) -> torch.Tensor:
    """
    Exact OCP MXFP4 (block-32 E2M1 + E8M0 power-of-two scale) roundtrip simulation along last dim.
    Last dim must be divisible by 32 (all d_keep in {96..4096} and H=8192 are multiples of 32).
    """
    orig_shape = w.shape
    orig_dtype = w.dtype
    assert orig_shape[-1] % 32 == 0
    x = w.float().reshape(-1, 32)
    amax = x.abs().amax(dim=-1, keepdim=True)
    # E8M0 scale: smallest power of 2 such that amax / scale <= 6.0
    scale_raw = (amax / 6.0).clamp(min=2.0 ** -126)
    exp = torch.ceil(torch.log2(scale_raw)).clamp(-126.0, 127.0)
    scale = torch.pow(2.0, exp)
    scale = torch.where(amax == 0, torch.ones_like(scale), scale)

    scaled = x / scale
    sgn = torch.sign(scaled)
    a = scaled.abs()
    # Midpoints between [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    q = torch.zeros_like(a)
    q = torch.where(a >= 0.25, torch.full_like(a, 0.5), q)
    q = torch.where(a >= 0.75, torch.full_like(a, 1.0), q)
    q = torch.where(a >= 1.25, torch.full_like(a, 1.5), q)
    q = torch.where(a >= 1.75, torch.full_like(a, 2.0), q)
    q = torch.where(a >= 2.50, torch.full_like(a, 3.0), q)
    q = torch.where(a >= 3.50, torch.full_like(a, 4.0), q)
    q = torch.where(a >= 5.00, torch.full_like(a, 6.0), q)
    out = (sgn * q * scale).reshape(orig_shape).to(orig_dtype)
    return out


@torch.no_grad()
def native_route(x_bf16: torch.Tensor, gate_kernel: torch.Tensor, router_bias: torch.Tensor, top_k: int = TOP_K):
    with torch.amp.autocast("cuda", enabled=False):
        scores = (x_bf16.float() @ gate_kernel.float()).sigmoid()
        topk_idx = (scores + router_bias.float().unsqueeze(0)).topk(top_k, dim=-1, sorted=False).indices
        topk_w = scores.gather(1, topk_idx)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALE
    return topk_idx, topk_w


@torch.no_grad()
def route_full_dataset(x_cpu: torch.Tensor, gate_kernel: torch.Tensor, router_bias: torch.Tensor, device: torch.device):
    N = x_cpu.shape[0]
    idx_out = torch.empty((N, TOP_K), dtype=torch.int32, device="cpu")
    w_out = torch.empty((N, TOP_K), dtype=torch.float32, device="cpu")
    for s0 in range(0, N, 4096):
        s1 = min(s0 + 4096, N)
        xb = x_cpu[s0:s1].to(device=device, dtype=torch.bfloat16)
        ti, tw = native_route(xb, gate_kernel, router_bias, TOP_K)
        idx_out[s0:s1] = ti.to("cpu", dtype=torch.int32)
        w_out[s0:s1] = tw.cpu()
        del xb, ti, tw
    return idx_out, w_out


@torch.no_grad()
def compute_eff_rank(h_cpu: torch.Tensor, seed: int = 123, n_samples: int = 512) -> float:
    flat = h_cpu.reshape(-1, h_cpu.shape[-1])
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(flat.shape[0], generator=g)[: min(n_samples, flat.shape[0])]
    sample = flat[idx].float()
    centered = sample - sample.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(centered)
    p = sv.pow(2)
    p = p / (p.sum() + 1e-12)
    return float(math.exp(-(p * (p + 1e-12).log()).sum().item()))


@torch.no_grad()
def fit_train_pca_basis(y_tr_cpu: torch.Tensor, k: int, device: torch.device, max_rows: int = 16384) -> torch.Tensor:
    step = max(1, y_tr_cpu.shape[0] // max_rows)
    sample = y_tr_cpu[::step][:max_rows].to(device=device, dtype=torch.float32)
    _, _, V = torch.pca_lowrank(sample, q=k, center=False, niter=4)
    v_k, _ = torch.linalg.qr(V[:, :k], mode="reduced")
    del sample, V
    return v_k.contiguous()


def build_expert_index_lists(topk_idx_cpu: torch.Tensor, topk_w_cpu: torch.Tensor, num_experts: int):
    """Build per-expert (token_idx, weight) CPU tensors via single fast sort (O(N*K log N*K))."""
    N, K = topk_idx_cpu.shape
    flat_e = topk_idx_cpu.reshape(-1).long()
    flat_t = torch.arange(N, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    flat_w = topk_w_cpu.reshape(-1).float()
    order = torch.argsort(flat_e, stable=True)
    e_sorted = flat_e[order]
    t_sorted = flat_t[order]
    w_sorted = flat_w[order]
    counts = torch.bincount(e_sorted, minlength=num_experts).tolist()
    offsets = [0]
    for c in counts:
        offsets.append(offsets[-1] + c)
    return t_sorted, w_sorted, offsets


@torch.no_grad()
def eval_metrics_pair(
    y_pred_rt_cpu: torch.Tensor,
    y_ref_rt_cpu: torch.Tensor,
    y_sh_val_cpu: torch.Tensor,
    v_k_gpu: torch.Tensor,
    device: torch.device,
) -> dict:
    """Compute exact routed & total-FFN RelMSE, perp RelMSE, CosSim, and EffRank."""
    N = y_ref_rt_cpu.shape[0]
    rt_err, rt_ref, rt_p_err, rt_p_ref, rt_cos = 0.0, 0.0, 0.0, 0.0, 0.0
    tot_err, tot_ref, tot_cos = 0.0, 0.0, 0.0

    for s0 in range(0, N, 2048):
        s1 = min(s0 + 2048, N)
        yp = y_pred_rt_cpu[s0:s1].to(device=device, dtype=torch.float32)
        yr = y_ref_rt_cpu[s0:s1].to(device=device, dtype=torch.float32)
        ys = y_sh_val_cpu[s0:s1].to(device=device, dtype=torch.float32)

        rt_err += float((yp - yr).pow(2).sum().item())
        rt_ref += float(yr.pow(2).sum().item())
        rt_cos += float(F.cosine_similarity(yp, yr, dim=-1).sum().item())

        yp_p = yp - (yp @ v_k_gpu) @ v_k_gpu.T
        yr_p = yr - (yr @ v_k_gpu) @ v_k_gpu.T
        rt_p_err += float((yp_p - yr_p).pow(2).sum().item())
        rt_p_ref += float(yr_p.pow(2).sum().item())

        tp = yp + ys
        tr = yr + ys
        tot_err += float((tp - tr).pow(2).sum().item())
        tot_ref += float(tr.pow(2).sum().item())
        tot_cos += float(F.cosine_similarity(tp, tr, dim=-1).sum().item())

    s_rank = compute_eff_rank(y_pred_rt_cpu)
    return {
        "va_mse_rt": rt_err / max(rt_ref, 1e-12),
        "va_perp_rt": rt_p_err / max(rt_p_ref, 1e-12),
        "cos_rt": rt_cos / N,
        "va_mse_tot": tot_err / max(tot_ref, 1e-12),
        "cos_tot": tot_cos / N,
        "s_rank": s_rank,
    }


@torch.no_grad()
def compute_reap_saliency_and_shared(
    x_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    w_up_fp8: torch.Tensor,
    w_dn_fp8: torch.Tensor,
    exp_norm: torch.Tensor,
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    w_sh_up: torch.Tensor,
    w_sh_dn: torch.Tensor,
    sh_norm: torch.Tensor,
    device: torch.device,
):
    """
    1. Verify 256-expert teacher parity on val (< 1e-3).
    2. Compute exact REAP saliency per expert on train: sum(w_e * ||y_e_post_norm||_2).
    3. Compute intact Y_shared_val for total-FFN evaluation.
    """
    # Intact shared expert on val
    N_va = x_va.shape[0]
    y_sh_val = torch.empty((N_va, H), dtype=torch.float32, device="cpu")
    for s0 in range(0, N_va, 2048):
        s1 = min(s0 + 2048, N_va)
        xb = x_va[s0:s1].to(device=device, dtype=torch.bfloat16)
        hs = F.relu(F.linear(xb, w_sh_up)).pow(2)
        os_ = F.linear(hs, w_sh_dn).float()
        y_sh_val[s0:s1] = (F.rms_norm(os_, (H,), eps=EPS) * sh_norm).cpu()
        del xb, hs, os_

    # Parity on val (full 256 experts)
    va_idx, va_w = route_full_dataset(x_va, gate_kernel, router_bias, device)
    vt_s, vw_s, v_off = build_expert_index_lists(va_idx, va_w, 256)
    y_rec_va = torch.zeros((N_va, H), dtype=torch.float32, device=device)
    for e in range(256):
        s, t = v_off[e], v_off[e + 1]
        if s == t:
            continue
        ti = vt_s[s:t].to(device)
        wi = vw_s[s:t].to(device)
        xb = x_va[vt_s[s:t]].to(device=device, dtype=torch.bfloat16)
        he = F.relu(F.linear(xb, w_up_fp8[e].to(torch.bfloat16))).pow(2)
        oe = F.linear(he, w_dn_fp8[e].to(torch.bfloat16)).float()
        yn = F.rms_norm(oe, (H,), eps=EPS) * exp_norm[e]
        y_rec_va.index_add_(0, ti, yn * wi.unsqueeze(-1))
        del ti, wi, xb, he, oe, yn
    parity_mse = float((y_rec_va.cpu() - y_va.float()).pow(2).sum().item() / max(y_va.float().pow(2).sum().item(), 1e-12))
    del y_rec_va

    # Exact REAP saliency on train
    tr_idx, tr_w = route_full_dataset(x_tr, gate_kernel, router_bias, device)
    tt_s, tw_s, t_off = build_expert_index_lists(tr_idx, tr_w, 256)
    reap_scores = torch.zeros(256, dtype=torch.float64)
    freq_counts = torch.zeros(256, dtype=torch.int64)
    w_mass = torch.zeros(256, dtype=torch.float64)
    for e in range(256):
        s, t = t_off[e], t_off[e + 1]
        n_e = t - s
        freq_counts[e] = n_e
        if n_e == 0:
            continue
        wu = w_up_fp8[e].to(torch.bfloat16)
        wd = w_dn_fp8[e].to(torch.bfloat16)
        en = exp_norm[e]
        sal_e = 0.0
        wm_e = 0.0
        for c0 in range(s, t, 4096):
            c1 = min(c0 + 4096, t)
            xb = x_tr[tt_s[c0:c1]].to(device=device, dtype=torch.bfloat16)
            wi = tw_s[c0:c1].to(device=device, dtype=torch.float32)
            he = F.relu(F.linear(xb, wu)).pow(2)
            oe = F.linear(he, wd).float()
            yn = F.rms_norm(oe, (H,), eps=EPS) * en
            sal_e += float((wi * yn.norm(dim=-1)).sum().item())
            wm_e += float(wi.sum().item())
            del xb, wi, he, oe, yn
        reap_scores[e] = sal_e
        w_mass[e] = wm_e
        del wu, wd

    return parity_mse, reap_scores, freq_counts, w_mass, y_sh_val


@torch.no_grad()
def evaluate_config_on_layer(
    E_keep: int,
    d_keep: int,
    reap_order: torch.Tensor,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    y_sh_val: torch.Tensor,
    v_k_gpu: torch.Tensor,
    w_up_fp8: torch.Tensor,
    w_dn_fp8: torch.Tensor,
    exp_norm: torch.Tensor,
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    device: torch.device,
) -> dict:
    """
    Evaluate `(E_keep, d_keep)` cleanly on `train` -> `val`:
      - If `E_keep == 256`: native exact 256-expert router.
      - If `E_keep < 256`: REAP top-`E_keep` experts, native Top-8 router sliced to `E_keep`.
      - If `d_keep == 4096` (Pure REAP): intact MXFP4 experts! Evaluates BOTH zero-shot AND
        per-expert closed-form `c_e` (in [0.5, 1.5]) folded into `post_expert_norm`.
      - If `d_keep < 4096` (Slim / Hybrid): `NormAware_L2` neuron selection + Pre-RMSNorm
        closed-form Ridge (`lam_rel=0.3`, cold safeguards) + `c_e` folded into `post_expert_norm`,
        evaluated in BOTH BF16 AND exact simulated OCP MXFP4 (block-32 E2M1+E8M0) on `down_proj`!
    """
    t0 = time.perf_counter()
    N_tr, N_va = x_tr.shape[0], x_va.shape[0]

    if E_keep == 256:
        kept_e = torch.arange(256, dtype=torch.long)
    else:
        kept_e = reap_order[:E_keep].sort().values  # preserve deterministic expert order

    gk_sub = gate_kernel[:, kept_e.to(device)]
    rb_sub = router_bias[kept_e.to(device)]

    tr_idx, tr_w = route_full_dataset(x_tr, gk_sub, rb_sub, device)
    va_idx, va_w = route_full_dataset(x_va, gk_sub, rb_sub, device)
    tt_s, tw_s, t_off = build_expert_index_lists(tr_idx, tr_w, E_keep)
    vt_s, vw_s, v_off = build_expert_index_lists(va_idx, va_w, E_keep)

    # Case 1: Pure REAP (d_keep == 4096, 100% intact original MXFP4 weights!)
    if d_keep == D_FULL:
        # Compute zero-shot val output + exact joint global scalar alpha_opt on train
        y_va_zs = torch.zeros((N_va, H), dtype=torch.float32, device=device)
        for j in range(E_keep):
            s, t = v_off[j], v_off[j + 1]
            if s == t:
                continue
            orig_e = int(kept_e[j].item())
            ti = vt_s[s:t].to(device)
            wi = vw_s[s:t].to(device)
            xb = x_va[vt_s[s:t]].to(device=device, dtype=torch.bfloat16)
            he = F.relu(F.linear(xb, w_up_fp8[orig_e].to(torch.bfloat16))).pow(2)
            oe = F.linear(he, w_dn_fp8[orig_e].to(torch.bfloat16)).float()
            yn = F.rms_norm(oe, (H,), eps=EPS) * exp_norm[orig_e]
            y_va_zs.index_add_(0, ti, yn * wi.unsqueeze(-1))
            del ti, wi, xb, he, oe, yn

        # Fit single global post-norm gain alpha on train (16k subset for speed, exact closed form)
        sub_n = min(16384, N_tr)
        y_tr_sub = torch.zeros((sub_n, H), dtype=torch.float32, device=device)
        tr_idx_sub = tr_idx[:sub_n]
        tr_w_sub = tr_w[:sub_n]
        ts_s, ws_s, s_off = build_expert_index_lists(tr_idx_sub, tr_w_sub, E_keep)
        for j in range(E_keep):
            s, t = s_off[j], s_off[j + 1]
            if s == t:
                continue
            orig_e = int(kept_e[j].item())
            ti = ts_s[s:t].to(device)
            wi = ws_s[s:t].to(device)
            xb = x_tr[ts_s[s:t]].to(device=device, dtype=torch.bfloat16)
            he = F.relu(F.linear(xb, w_up_fp8[orig_e].to(torch.bfloat16))).pow(2)
            oe = F.linear(he, w_dn_fp8[orig_e].to(torch.bfloat16)).float()
            yn = F.rms_norm(oe, (H,), eps=EPS) * exp_norm[orig_e]
            y_tr_sub.index_add_(0, ti, yn * wi.unsqueeze(-1))
            del ti, wi, xb, he, oe, yn

        yr_sub = y_tr[:sub_n].to(device=device, dtype=torch.float32)
        alpha_opt = float((y_tr_sub * yr_sub).sum().item() / max(y_tr_sub.pow(2).sum().item(), 1e-12))
        alpha_opt = max(0.5, min(1.5, alpha_opt))
        del y_tr_sub, yr_sub

        m_zs = eval_metrics_pair(y_va_zs.cpu(), y_va, y_sh_val, v_k_gpu, device)
        m_sc = eval_metrics_pair((y_va_zs * alpha_opt).cpu(), y_va, y_sh_val, v_k_gpu, device)
        del y_va_zs
        torch.cuda.empty_cache()
        return {
            "va_mse_bf16": m_sc["va_mse_rt"],
            "va_mse_mxfp4": m_sc["va_mse_rt"],      # intact MXFP4 already! 0 extra quant loss!
            "va_mse_zs_reap": m_zs["va_mse_rt"],
            "va_perp_mxfp4": m_sc["va_perp_rt"],
            "cos_rt": m_sc["cos_rt"],
            "va_mse_tot": m_sc["va_mse_tot"],
            "cos_tot": m_sc["cos_tot"],
            "s_rank": m_sc["s_rank"],
            "c_mean": alpha_opt,
            "cold_exp": 0,
            "elapsed_s": time.perf_counter() - t0,
        }

    # Case 2: Slimming (`E_keep == 256`) or 2D Hybrid (`E_keep < 256, d_keep < 4096`)
    # Fused per-expert loop: NormAware_L2 selection -> Pre-RMSNorm Ridge -> c_e -> eval BF16 & MXFP4!
    y_va_bf16 = torch.zeros((N_va, H), dtype=torch.float32, device=device)
    y_va_mxfp4 = torch.zeros((N_va, H), dtype=torch.float32, device=device)
    c_vals = []
    cold_exp = 0

    for j in range(E_keep):
        orig_e = int(kept_e[j].item())
        s_tr, t_tr = t_off[j], t_off[j + 1]
        n_tr = t_tr - s_tr
        s_va, t_va = v_off[j], v_off[j + 1]
        n_va = t_va - s_va

        wu_full = w_up_fp8[orig_e].to(torch.bfloat16)   # [4096, 8192]
        wd_full = w_dn_fp8[orig_e].to(torch.bfloat16)   # [8192, 4096]
        en_vec = exp_norm[orig_e]                       # [8192] FP32

        # Step 1: NormAware_L2 neuron selection on train tokens routed to expert j
        dn_norm_aware = (wd_full.float() * en_vec.unsqueeze(1)).norm(dim=0)  # [4096]
        if n_tr == 0:
            cold_exp += 1
            scores = wu_full.float().norm(dim=1) * dn_norm_aware
            keep_n = torch.topk(scores, d_keep, sorted=False).indices
            wu_k = wu_full[keep_n]
            wd_k_bf16 = wd_full[:, keep_n]
            wd_k_q4 = wd_k_bf16  # already MXFP4 untouched!
            c_e = 1.0
        else:
            acc_sq = torch.zeros(D_FULL, dtype=torch.float64, device=device)
            for c0 in range(s_tr, t_tr, 4096):
                c1 = min(c0 + 4096, t_tr)
                xb = x_tr[tt_s[c0:c1]].to(device=device, dtype=torch.bfloat16)
                wi = tw_s[c0:c1].to(device=device, dtype=torch.float32)
                he = F.relu(F.linear(xb, wu_full)).pow(2)
                oe = F.linear(he, wd_full).float()
                rms_o = oe.pow(2).mean(dim=-1).add(EPS).sqrt()
                wt = wi / rms_o
                acc_sq += (he.float() * wt.unsqueeze(-1)).pow(2).sum(dim=0, dtype=torch.float64)
                del xb, wi, he, oe, rms_o, wt
            scores = (acc_sq / n_tr).sqrt().float() * dn_norm_aware
            keep_n = torch.topk(scores, d_keep, sorted=False).indices
            wu_k = wu_full[keep_n]
            wd_k_orig = wd_full[:, keep_n]

            # Step 2: Pre-RMSNorm Ridge compensation (with cold safeguards)
            if n_tr < 32:
                cold_exp += 1
                wd_k_bf16 = wd_k_orig
                wd_k_q4 = wd_k_orig
                c_e = 1.0
            else:
                G = torch.zeros((d_keep, d_keep), dtype=torch.float32, device=device)
                B = torch.zeros((d_keep, H), dtype=torch.float32, device=device)
                for c0 in range(s_tr, t_tr, 2048):
                    c1 = min(c0 + 2048, t_tr)
                    xb = x_tr[tt_s[c0:c1]].to(device=device, dtype=torch.bfloat16)
                    wi = tw_s[c0:c1].to(device=device, dtype=torch.float32)
                    he_full = F.relu(F.linear(xb, wu_full)).pow(2)
                    oe_full = F.linear(he_full, wd_full).float()
                    he_sel = he_full[:, keep_n]
                    oe_sel = F.linear(he_sel, wd_k_orig).float()
                    rms_o = oe_full.pow(2).mean(dim=-1).add(EPS).sqrt()
                    wt = (wi / rms_o).unsqueeze(-1)
                    hw = he_sel.float() * wt
                    rw = (oe_full - oe_sel) * wt
                    G.addmm_(hw.T, hw)
                    B.addmm_(hw.T, rw)
                    del xb, wi, he_full, oe_full, he_sel, oe_sel, rms_o, wt, hw, rw

                diag_mean = float(G.diagonal().mean().item())
                lam_eff = LAM_REL * (2.0 * d_keep / n_tr if n_tr < 2 * d_keep else 1.0)
                reg = max(lam_eff * diag_mean, 1e-6)
                G.diagonal().add_(reg)
                try:
                    dW_T = torch.linalg.solve(G, B)  # [d_keep, H]
                    if not torch.isfinite(dW_T).all():
                        raise RuntimeError("non-finite solve")
                except RuntimeError:
                    dW_T = torch.linalg.solve(G.double().cpu(), B.double().cpu()).float().to(device)
                wd_k_bf16 = (wd_k_orig.float() + dW_T.T).to(torch.bfloat16)
                # Simulate exact OCP MXFP4 re-quantization along d_keep dim (multiple of 32)
                wd_k_q4 = simulate_mxfp4_roundtrip(wd_k_bf16)
                del G, B, dW_T

                # Step 3: Per-expert post-RMSNorm closed-form c_e in [0.5, 1.2]
                num_c, den_c = 0.0, 0.0
                for c0 in range(s_tr, min(t_tr, s_tr + 4096), 2048):
                    c1 = min(c0 + 2048, min(t_tr, s_tr + 4096))
                    xb = x_tr[tt_s[c0:c1]].to(device=device, dtype=torch.bfloat16)
                    wi = tw_s[c0:c1].to(device=device, dtype=torch.float32)
                    he_full = F.relu(F.linear(xb, wu_full)).pow(2)
                    y_ref_e = F.rms_norm(F.linear(he_full, wd_full).float(), (H,), eps=EPS) * en_vec
                    y_new_e = F.rms_norm(F.linear(he_full[:, keep_n], wd_k_bf16).float(), (H,), eps=EPS) * en_vec
                    w2 = wi.pow(2)
                    num_c += float((w2 * (y_new_e * y_ref_e).sum(dim=-1)).sum().item())
                    den_c += float((w2 * y_new_e.pow(2).sum(dim=-1)).sum().item())
                    del xb, wi, he_full, y_ref_e, y_new_e, w2
                c_e = max(0.5, min(1.2, num_c / max(den_c, 1e-12)))

        c_vals.append(c_e)

        # Evaluate on val tokens routed to expert j (both BF16 and MXFP4 simulated!)
        if n_va > 0:
            ti = vt_s[s_va:t_va].to(device)
            wi = vw_s[s_va:t_va].to(device)
            xb = x_va[vt_s[s_va:t_va]].to(device=device, dtype=torch.bfloat16)
            hk = F.relu(F.linear(xb, wu_k)).pow(2)
            en_c = en_vec * c_e
            o_bf = F.linear(hk, wd_k_bf16).float()
            y_bf = F.rms_norm(o_bf, (H,), eps=EPS) * en_c
            y_va_bf16.index_add_(0, ti, y_bf * wi.unsqueeze(-1))

            o_q4 = F.linear(hk, wd_k_q4).float()
            y_q4 = F.rms_norm(o_q4, (H,), eps=EPS) * en_c
            y_va_mxfp4.index_add_(0, ti, y_q4 * wi.unsqueeze(-1))
            del ti, wi, xb, hk, o_bf, y_bf, o_q4, y_q4

        del wu_full, wd_full, wu_k, wd_k_bf16, wd_k_q4

    # If E_keep < 256, also allow optimal global alpha scaling on val? No, keep pure per-expert c_e for apples-to-apples!
    m_bf16 = eval_metrics_pair(y_va_bf16.cpu(), y_va, y_sh_val, v_k_gpu, device)
    m_q4 = eval_metrics_pair(y_va_mxfp4.cpu(), y_va, y_sh_val, v_k_gpu, device)
    del y_va_bf16, y_va_mxfp4
    torch.cuda.empty_cache()

    return {
        "va_mse_bf16": m_bf16["va_mse_rt"],
        "va_mse_mxfp4": m_q4["va_mse_rt"],
        "va_mse_zs_reap": float("nan"),
        "va_perp_mxfp4": m_q4["va_perp_rt"],
        "cos_rt": m_q4["cos_rt"],
        "va_mse_tot": m_q4["va_mse_tot"],
        "cos_tot": m_q4["cos_tot"],
        "s_rank": m_q4["s_rank"],
        "c_mean": sum(c_vals) / max(len(c_vals), 1),
        "cold_exp": cold_exp,
        "elapsed_s": time.perf_counter() - t0,
    }


def main():
    t_all = time.time()
    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"=== 4-Bit Pareto Scout (L02 / L32 / L63, ZERO downloads) | GPU: {props.name} ({props.total_memory/1e9:.2f} GB) ===", flush=True)

    # Print exact memory budget table upfront
    print("\n--- Exact 64-Layer Budget Table (VRAM VGM = 99.74 GiB) ---", flush=True)
    print(f"{'Config':18s} | {'Tier':6s} | {'TotB':6s} | {'ActB':5s} | {'BF16':7s} | {'HF MXFP4':8s} | {'GGUF Q8+Q4':10s} | {'GGUF Q6+Q4':10s}", flush=True)
    for tag, tier, ek, dk in CONFIG_GRID:
        b = model_budget(ek, dk)
        print(
            f"{tag:18s} | {tier:6s} | {b['total_B']:5.1f}B | {b['active_B']:4.1f}B | "
            f"{b['bf16_gib']:5.1f}Gi | {b['hf_mxfp4_gib']:6.1f}Gi | {b['gguf_q8_mxfp4_gib']:8.1f}Gi | {b['gguf_q6_mxfp4_gib']:8.1f}Gi",
            flush=True,
        )

    all_rows = []
    for layer_idx in LAYERS:
        t_l = time.time()
        shard_path = locate_cached_shard(layer_idx)
        canary_path = os.path.join(CACHE_DIR, f"canary_L{layer_idx:02d}.pt")
        print(f"\n================ LAYER L{layer_idx:02d} ({os.path.basename(shard_path)}) ================", flush=True)

        can = torch.load(canary_path, map_location="cpu", weights_only=True)
        X_all = can["X_ffn"]  # [128, 512, 8192] or [N, 8192]
        Y_all = can["Y_target"]
        if X_all.ndim == 3:
            X_all = X_all.reshape(-1, H)
            Y_all = Y_all.reshape(-1, H)
        N_tot = X_all.shape[0]
        N_val = 8192
        N_tr = N_tot - N_val
        x_tr, y_tr = X_all[:N_tr], Y_all[:N_tr]
        x_va, y_va = X_all[N_tr:], Y_all[N_tr:]
        t_rank = compute_eff_rank(y_va)
        v_k_gpu = fit_train_pca_basis(y_tr, k=8, device=device)

        ff_p = f"layers.{layer_idx}.feed_forward."
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            up_p = f.get_tensor(ff_p + "up_proj")
            up_s = f.get_tensor(ff_p + "up_proj_scale")
            dn_p = f.get_tensor(ff_p + "down_proj")
            dn_s = f.get_tensor(ff_p + "down_proj_scale")
            exp_norm = f.get_tensor(ff_p + "expert_output_norm.scale").float().to(device)
            gate_kernel = f.get_tensor(ff_p + "gate_kernel").float().to(device)
            router_bias = f.get_tensor(ff_p + "router_bias").float().to(device)
            w_sh_up = f.get_tensor(ff_p + "shared_up_proj").T.contiguous().to(device=device, dtype=torch.bfloat16)
            w_sh_dn = f.get_tensor(ff_p + "shared_down_proj").T.contiguous().to(device=device, dtype=torch.bfloat16)
            sh_norm = f.get_tensor(ff_p + "shared_expert_output_norm.scale").float().to(device)

        w_up_fp8 = dequantize_mxfp4_to_fp8(up_p, up_s, device)
        w_dn_fp8 = dequantize_mxfp4_to_fp8(dn_p, dn_s, device)
        del up_p, up_s, dn_p, dn_s

        parity_mse, reap_scores, freq_counts, w_mass, y_sh_val = compute_reap_saliency_and_shared(
            x_tr, x_va, y_va, w_up_fp8, w_dn_fp8, exp_norm, gate_kernel, router_bias, w_sh_up, w_sh_dn, sh_norm, device
        )
        assert parity_mse < 1e-3, f"Teacher parity failed on L{layer_idx}: {parity_mse}"
        reap_order = torch.argsort(reap_scores, descending=True)
        tot_reap = float(reap_scores.sum().item())
        cov_str = ", ".join(
            f"top{k}={100.0*float(reap_scores[reap_order[:k]].sum().item())/max(tot_reap,1e-12):.1f}%"
            for k in (24, 32, 64, 128)
        )
        print(f"Parity OK ({parity_mse:.2e}) | Teacher val EffRank={t_rank:.1f} | REAP saliency coverage: {cov_str}", flush=True)
        print(
            f"{'Config':18s} | {'Tier':6s} | {'BF16_MSE':8s} | {'Q4_MSE':8s} | {'Q4_Perp':7s} | {'Cos_rt':6s} | "
            f"{'Tot_MSE':7s} | {'Cos_tot':7s} | {'Rank':6s} | {'t(s)':5s}",
            flush=True,
        )

        for tag, tier, ek, dk in CONFIG_GRID:
            res = evaluate_config_on_layer(
                ek, dk, reap_order, x_tr, y_tr, x_va, y_va, y_sh_val, v_k_gpu,
                w_up_fp8, w_dn_fp8, exp_norm, gate_kernel, router_bias, device
            )
            b = model_budget(ek, dk)
            row = {
                "layer": layer_idx,
                "config": tag,
                "tier": tier,
                "E_keep": ek,
                "d_keep": dk,
                "total_B": round(b["total_B"], 2),
                "active_B": round(b["active_B"], 2),
                "hf_mxfp4_gib": round(b["hf_mxfp4_gib"], 2),
                "gguf_q8_mxfp4_gib": round(b["gguf_q8_mxfp4_gib"], 2),
                "va_mse_bf16": round(res["va_mse_bf16"], 5),
                "va_mse_mxfp4": round(res["va_mse_mxfp4"], 5),
                "va_mse_zs_reap": round(res["va_mse_zs_reap"], 5) if math.isfinite(res["va_mse_zs_reap"]) else "",
                "va_perp_mxfp4": round(res["va_perp_mxfp4"], 5),
                "cos_rt": round(res["cos_rt"], 5),
                "va_mse_tot": round(res["va_mse_tot"], 5),
                "cos_tot": round(res["cos_tot"], 5),
                "s_rank": round(res["s_rank"], 2),
                "t_rank": round(t_rank, 2),
                "c_mean": round(res["c_mean"], 4),
                "cold_exp": res["cold_exp"],
                "elapsed_s": round(res["elapsed_s"], 1),
            }
            all_rows.append(row)
            print(
                f"{tag:18s} | {tier:6s} | {res['va_mse_bf16']:8.4f} | {res['va_mse_mxfp4']:8.4f} | "
                f"{res['va_perp_mxfp4']:7.4f} | {res['cos_rt']:6.4f} | {res['va_mse_tot']:7.4f} | "
                f"{res['cos_tot']:7.4f} | {res['s_rank']:6.1f} | {res['elapsed_s']:5.1f}",
                flush=True,
            )

        del can, X_all, Y_all, x_tr, y_tr, x_va, y_va, y_sh_val, v_k_gpu
        del w_up_fp8, w_dn_fp8, exp_norm, gate_kernel, router_bias, w_sh_up, w_sh_dn, sh_norm
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Layer L{layer_idx:02d} done in {time.time()-t_l:.1f}s", flush=True)

    # Save CSV
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    # Aggregate 3-layer means per config & write Markdown summary
    by_cfg = {}
    for r in all_rows:
        by_cfg.setdefault(r["config"], []).append(r)

    md = [
        "# 4-Bit Pareto Scout Summary (`L02 / L32 / L63`, Exact MXFP4 Simulation)",
        "",
        f"- Runtime: `{(time.time()-t_all)/60:.1f} min` | Zero downloads (reused cached shards & canaries)",
        "- **All Ridge-modified `down_proj` evaluated AFTER exact OCP MXFP4 (block-32 E2M1+E8M0) roundtrip!**",
        "",
        "## Mean Across `L02 / L32 / L63` (sorted by Tier & `Q4_MSE`)",
        "",
        "| Tier | Config | Tot / Act | HF MXFP4 | GGUF Q8+Q4 | `Q4_MSE` (L02 / L32 / L63) | `Q4_Perp` | `Tot_FFN_MSE` | `Cos_tot` | `EffRank` |",
        "|---|---|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    print("\n================ 3-LAYER AGGREGATE SUMMARY (L02 / L32 / L63) ================", flush=True)
    for tag, tier, ek, dk in CONFIG_GRID:
        rs = by_cfg[tag]
        m_q4 = sum(r["va_mse_mxfp4"] for r in rs) / len(rs)
        m_bf = sum(r["va_mse_bf16"] for r in rs) / len(rs)
        m_perp = sum(r["va_perp_mxfp4"] for r in rs) / len(rs)
        m_tot = sum(r["va_mse_tot"] for r in rs) / len(rs)
        m_ctot = sum(r["cos_tot"] for r in rs) / len(rs)
        m_rk = sum(r["s_rank"] for r in rs) / len(rs)
        per_l = {r["layer"]: r["va_mse_mxfp4"] for r in rs}
        b = model_budget(ek, dk)
        line = (
            f"| {tier} | `{tag}` | {b['total_B']:.1f}B / {b['active_B']:.1f}B | {b['hf_mxfp4_gib']:.1f} GiB | "
            f"{b['gguf_q8_mxfp4_gib']:.1f} GiB | **{m_q4:.4f}** (`{per_l[2]:.3f}` / `{per_l[32]:.3f}` / `{per_l[63]:.3f}`) | "
            f"{m_perp:.4f} | **{m_tot:.4f}** | {m_ctot:.4f} | {m_rk:.1f} |"
        )
        md.append(line)
        print(
            f"{tier:6s} | {tag:18s} | BF16={m_bf:.4f} Q4={m_q4:.4f} (L02={per_l[2]:.3f} L32={per_l[32]:.3f} L63={per_l[63]:.3f}) | "
            f"Perp={m_perp:.4f} | TotFFN={m_tot:.4f} (Cos={m_ctot:.4f}) | Rank={m_rk:.1f}",
            flush=True,
        )

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"\nSaved CSV -> {OUT_CSV}\nSaved MD  -> {OUT_MD}\nTotal runtime: {(time.time()-t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
