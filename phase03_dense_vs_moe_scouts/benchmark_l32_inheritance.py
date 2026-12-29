"""
Weight-Inheritance Benchmark (Strategies A / B / C) on Real Amazon-FMR/Ergo Layer 32.

Iso-parametric with 48B Dense (`inter_total = 24,576` in BF16) on `canary_L32.pt`:
  - Step 0 (Persistent L32 Shard + Mandatory Parity Gate):
      Downloads ONLY the shard(s) containing `layers.32.*` into persistent
      `v2_1_prep/scout/l32_shard_cache/` (NEVER deleted), prints exact L32 anatomy,
      and verifies `RelMSE(Y_teacher_reconstructed, Y_target) < 1e-3` on `val`.
  - Strategy A — Aligned Expert Merging (`256 -> 16` experts, `d_exp=1536`, `Top-2`, `16*1536=24,576`):
      Native `d_exp=4096` -> pre-slim each expert to its top-1536 train-active neurons ->
      spherical k-means clustering into 16 clusters on router co-activation profiles ->
      Hungarian activation-correlation alignment (`scipy.optimize.linear_sum_assignment`)
      to the cluster anchor -> frequency-weighted merge + inherited cluster-aggregated router.
  - Strategy B — Structured Slimming (`256 x 96 = 24,576`, frozen native Top-8 router):
      Preserves ALL 256 experts + exact native Top-8 sigmoid router + `ErgoExpertNorm`.
      Selects top-96 neurons per expert by real RMS contribution on routed train tokens.
  - Strategy C — Hybrid (`8192` shared trunk + `256 x 64 = 16,384` orthogonal experts, frozen Top-8 router):
      Fits an `8192`-wide trunk on `train` (2 epochs) to capture the dominant ~88% modes,
      computes residual `R_train = Y_target - Y_trunk`, and selects top-64 neurons per expert
      ranked by their alignment with `R_train` / orthogonal subspace `Y_perp`.

Two-Phase Evaluation per Strategy:
  1. `scale_only`: inherited weights intact + closed-form optimal scalar `alpha` on `train` (zero overfit risk).
  2. `light_ft`: conservative 2-epoch fine-tune (`lr=1e-4`, `wd=1e-2`, router frozen in B & C).

Outputs:
  - Console table comparing A/B/C (`scale_only` & `light_ft`) + tail audit (`Y_p99`, `Y_max_abs`, `gMSE/medMSE`)
    alongside L32 prior refs (`48B Dense [full]`, `48B PCA [val]`, `E32-T8 [val]`).
  - `v2_1_prep/scout/l32_inheritance_abc.csv`
"""

import argparse
import csv
import gc
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from scipy.optimize import linear_sum_assignment
from transformers.models.ergo.configuration_ergo import ErgoConfig

SCOUT_DIR = os.path.dirname(os.path.abspath(__file__))
V2_1_PREP_DIR = os.path.dirname(SCOUT_DIR)
META_DIR = os.path.join(V2_1_PREP_DIR, "ergo_meta")
CACHE_DIR = os.path.join(SCOUT_DIR, "teacher_cache")
L32_SHARD_DIR = os.path.join(SCOUT_DIR, "l32_shard_cache")
DEFAULT_OUT_CSV = os.path.join(SCOUT_DIR, "l32_inheritance_abc.csv")

REPO_ID = "Amazon-FMR/Ergo"
LAYER_IDX = 32
INTER_TOTAL_48B = 24576

FP4_E2M1_VALS = [
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
   -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def load_weight_map() -> dict:
    with open(os.path.join(META_DIR, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
        return json.load(f)["weight_map"]


def load_ergo_config() -> ErgoConfig:
    with open(os.path.join(META_DIR, "config.json"), "r", encoding="utf-8") as f:
        raw = json.load(f)
    raw.pop("quantization_config", None)
    return ErgoConfig(**raw)


def ensure_l32_shard_persistent(weight_map: dict) -> str:
    """Download ONLY the L32 shard into persistent `l32_shard_cache/` and NEVER delete it."""
    os.makedirs(L32_SHARD_DIR, exist_ok=True)
    l32_shards = sorted({v for k, v in weight_map.items() if k.startswith(f"layers.{LAYER_IDX}.")})
    assert len(l32_shards) == 1, f"Expected 1 shard for layers.{LAYER_IDX}, found {l32_shards}"
    shard_name = l32_shards[0]
    local_path = os.path.join(L32_SHARD_DIR, shard_name)
    if os.path.exists(local_path) and os.path.getsize(local_path) > 1_000_000_000:
        print(f"[Step 0] Reusing persistent L32 shard: {local_path} ({os.path.getsize(local_path)/1e9:.2f} GB)", flush=True)
        return local_path

    print(f"[Step 0] Downloading persistent L32 shard {shard_name} -> {L32_SHARD_DIR} ...", flush=True)
    t0 = time.time()
    cache_subdir = os.path.join(L32_SHARD_DIR, "_hf_cache")
    dl_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=shard_name,
        local_dir=L32_SHARD_DIR,
        cache_dir=cache_subdir,
    )
    print(f"  Downloaded {dl_path} ({os.path.getsize(dl_path)/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)
    return dl_path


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
def compute_h_health(h_cpu_bf16: torch.Tensor) -> tuple[float, float]:
    flat = h_cpu_bf16.view(-1, h_cpu_bf16.shape[-1])
    step = max(1, flat.shape[0] // 512)
    sample = flat[::step][:512].float()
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


def per_token_rel_mse(y_hat: torch.Tensor, y_ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return ((y_hat - y_ref).pow(2).sum(dim=-1) / y_ref.pow(2).sum(dim=-1).clamp_min(eps)).mean()


@torch.no_grad()
def native_route(
    x_bf16: torch.Tensor,
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int,
    routed_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Amazon-FMR/Ergo DeepSeek sigmoid_topk routing."""
    with torch.amp.autocast("cuda", enabled=False):
        scores = (x_bf16.float() @ gate_kernel.float()).sigmoid()  # [T, 256]
        topk_idx = (scores + router_bias.float().unsqueeze(0)).topk(top_k, dim=-1, sorted=False).indices
        topk_w = scores.gather(1, topk_idx)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20) * routed_scale
    return topk_idx, topk_w, scores


@torch.no_grad()
def step0_inspect_and_parity(
    shard_path: str,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    config: ErgoConfig,
    device: torch.device,
):
    """Print exact L32 anatomy, load FP8 experts + router, and enforce parity RelMSE < 1e-3."""
    ff_prefix = f"layers.{LAYER_IDX}.feed_forward."
    print("\n=== STEP 0: Layer 32 Anatomy & Teacher Parity Verification ===", flush=True)
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        keys = sorted([k for k in f.keys() if k.startswith(ff_prefix)])
        for k in keys:
            t = f.get_tensor(k)
            print(f"  {k:<55s} shape={str(tuple(t.shape)):<22s} dtype={t.dtype}")
        up_p = f.get_tensor(ff_prefix + "up_proj")
        up_s = f.get_tensor(ff_prefix + "up_proj_scale")
        down_p = f.get_tensor(ff_prefix + "down_proj")
        down_s = f.get_tensor(ff_prefix + "down_proj_scale")
        exp_norm = f.get_tensor(ff_prefix + "expert_output_norm.scale").float().to(device)
        gate_kernel = f.get_tensor(ff_prefix + "gate_kernel").float().to(device)
        router_bias = f.get_tensor(ff_prefix + "router_bias").float().to(device)

    n_experts = up_p.shape[0]
    d_exp_native = up_p.shape[1]
    hidden_size = up_p.shape[2] * 2
    print(
        f"  Summary: n_experts={n_experts}, native d_exp={d_exp_native}, hidden={hidden_size}, "
        f"activation=relu2, routing=sigmoid_topk(top_k={config.num_experts_per_tok}, "
        f"scale={config.moe_routed_scaling_factor:.4f}), per_expert_rms_norm=True (eps={config.rms_norm_eps})",
        flush=True,
    )
    print(
        "  Note: `canary_L32.pt` stores `Y_target` = ROUTED branch ONLY (256 Top-8 experts; "
        "`shared_experts` is kept intact separately in the model).",
        flush=True,
    )

    W_up_fp8 = dequantize_mxfp4_to_fp8(up_p, up_s, device)
    W_down_fp8 = dequantize_mxfp4_to_fp8(down_p, down_s, device)
    del up_p, up_s, down_p, down_s

    # Parity forward on val split
    H = hidden_size
    top_k = config.num_experts_per_tok
    routed_scale = float(config.moe_routed_scaling_factor)
    eps = config.rms_norm_eps

    g_err, g_ref = 0.0, 0.0
    for s0 in range(0, x_va.shape[0], 2048):
        s1 = min(s0 + 2048, x_va.shape[0])
        xc = x_va[s0:s1].to(device=device, dtype=torch.bfloat16)
        yc = y_va[s0:s1].to(device=device, dtype=torch.float32)
        topk_idx, topk_w, _ = native_route(xc, gate_kernel, router_bias, top_k, routed_scale)
        acc = torch.zeros((xc.shape[0], H), device=device, dtype=torch.float32)
        for e_t in torch.unique(topk_idx.reshape(-1)):
            e = int(e_t.item())
            ti, kp = torch.where(topk_idx == e)
            if ti.numel() == 0:
                continue
            h_e = F.relu(F.linear(xc[ti], W_up_fp8[e].to(torch.bfloat16))).pow(2)
            o_e = F.linear(h_e, W_down_fp8[e].to(torch.bfloat16))
            o_n = F.rms_norm(o_e.float(), (H,), eps=eps) * exp_norm[e]
            acc.index_add_(0, ti, o_n * topk_w[ti, kp].unsqueeze(-1))
        g_err += float((acc - yc).pow(2).sum().item())
        g_ref += float(yc.pow(2).sum().item())
        del xc, yc, topk_idx, topk_w, acc

    parity_mse = g_err / max(g_ref, 1e-12)
    print(f"  [PARITY CHECK on val ({x_va.shape[0]} tok)] RelMSE(Y_reconstructed, Y_target) = {parity_mse:.8f}", flush=True)
    if parity_mse >= 1e-3:
        raise RuntimeError(f"PARITY CHECK FAILED: {parity_mse:.6f} >= 1e-3! Aborting before A/B/C.")
    print("  [PARITY PASSED < 1e-3] Proceeding to Strategies A, B, and C.\n", flush=True)
    return W_up_fp8, W_down_fp8, exp_norm, gate_kernel, router_bias


@torch.no_grad()
def evaluate_module_full(
    mod: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    v_k: torch.Tensor,
    t_rank: float,
    device: torch.device,
    bs: int = 2048,
) -> dict:
    """Evaluate train/val RelMSE, va_perp_RelMSE, CosSim, EffRank, and tail audit (`Y_p99`, `Y_max`, `gMSE/medMSE`)."""
    mod.eval()

    def _run_split(xf, yf, collect_tails: bool):
        total_tok = xf.shape[0]
        g_err, g_ref, g_perp_err, g_perp_ref, stu_sq, cos_sum = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        tok_rel_chunks = []
        y_abs_max_s, y_abs_max_t = 0.0, 0.0
        p99_samples_s, p99_samples_t = [], []
        for s0 in range(0, total_tok, bs):
            xb = xf[s0 : s0 + bs].to(device=device, dtype=torch.bfloat16)
            yb = yf[s0 : s0 + bs].to(device=device, dtype=torch.bfloat16)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yh = mod(xb)
            yhf, yff = yh.float(), yb.float()
            err_sq = (yhf - yff).pow(2).sum(dim=-1)
            ref_sq = yff.pow(2).sum(dim=-1)
            g_err += float(err_sq.sum().item())
            g_ref += float(ref_sq.sum().item())
            stu_sq += float(yhf.pow(2).sum().item())
            cos_sum += float(F.cosine_similarity(yhf, yff, dim=-1).sum().item())
            if collect_tails:
                tok_rel_chunks.append((err_sq / ref_sq.clamp_min(1e-6)).cpu())
                yp = project_perp(yff, v_k)
                yhp = project_perp(yhf, v_k)
                g_perp_err += float((yhp - yp).pow(2).sum().item())
                g_perp_ref += float(yp.pow(2).sum().item())
                y_abs_max_s = max(y_abs_max_s, float(yhf.abs().max().item()))
                y_abs_max_t = max(y_abs_max_t, float(yff.abs().max().item()))
                p99_samples_s.append(yhf.abs()[::8].reshape(-1).cpu())
                p99_samples_t.append(yff.abs()[::8].reshape(-1).cpu())
            del xb, yb, yh, yhf, yff
        res = {
            "rel_mse": g_err / max(g_ref, 1e-12),
            "cos_sim": cos_sum / total_tok,
            "rms_s": math.sqrt(stu_sq / (total_tok * xf.shape[-1])),
            "rms_t": math.sqrt(g_ref / (total_tok * xf.shape[-1])),
        }
        if collect_tails:
            all_tok = torch.cat(tok_rel_chunks, dim=0)
            med_mse = float(all_tok.median().item())
            res["perp_rel_mse"] = g_perp_err / max(g_perp_ref, 1e-12)
            res["med_mse"] = med_mse
            res["gmse_over_med"] = res["rel_mse"] / max(med_mse, 1e-8)
            res["y_p99_s"] = float(torch.quantile(torch.cat(p99_samples_s), 0.99).item())
            res["y_p99_t"] = float(torch.quantile(torch.cat(p99_samples_t), 0.99).item())
            res["y_max_s"] = y_abs_max_s
            res["y_max_t"] = y_abs_max_t
        return res

    tr = _run_split(x_tr, y_tr, collect_tails=False)
    va = _run_split(x_va, y_va, collect_tails=True)

    step_s = max(1, x_va.shape[0] // 512)
    x_sl = x_va[::step_s][:512].to(device=device, dtype=torch.bfloat16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_sl = mod(x_sl).cpu()
    _, s_rank = compute_h_health(y_sl)

    alpha_init = max(0.5, min(2.0, va["rms_t"] / max(va["rms_s"], 1e-8)))
    return {
        "tr_mse": tr["rel_mse"],
        "va_mse": va["rel_mse"],
        "va_perp": va["perp_rel_mse"],
        "cos_sim": va["cos_sim"],
        "alpha_init": alpha_init,
        "s_rank": s_rank,
        "t_rank": t_rank,
        "y_p99_s": va["y_p99_s"],
        "y_p99_t": va["y_p99_t"],
        "y_max_s": va["y_max_s"],
        "y_max_t": va["y_max_t"],
        "gmse_over_med": va["gmse_over_med"],
    }


@torch.no_grad()
def fit_global_scale_only(mod: nn.Module, x_tr: torch.Tensor, y_tr: torch.Tensor, device: torch.device, bs: int = 2048) -> float:
    """Closed-form optimal global output scale `alpha* = <y_hat, y> / <y_hat, y_hat>` on train (zero overfit)."""
    mod.eval()
    num, den = 0.0, 0.0
    for s0 in range(0, x_tr.shape[0], bs):
        xb = x_tr[s0 : s0 + bs].to(device=device, dtype=torch.bfloat16)
        yb = y_tr[s0 : s0 + bs].to(device=device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yh = mod(xb).float()
        num += float((yh * yb).sum().item())
        den += float((yh * yh).sum().item())
        del xb, yb, yh
    alpha_opt = max(0.1, min(5.0, num / max(den, 1e-12)))
    if hasattr(mod, "out_scale"):
        mod.out_scale.data.fill_(alpha_opt)
    return alpha_opt


def run_light_ft(
    mod: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    device: torch.device,
    epochs: int = 2,
    lr: float = 1e-4,
    wd: float = 1e-2,
    bs: int = 2048,
):
    """Conservative 2-epoch fine-tune (only trainable parameters, frozen routers stay untouched)."""
    trainable = [p for p in mod.parameters() if p.requires_grad]
    total_tok = x_tr.shape[0]
    total_steps = epochs * math.ceil(total_tok / bs)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    mod.train()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(total_tok)
        for s0 in range(0, total_tok, bs):
            idx = perm[s0 : s0 + bs]
            xb = x_tr[idx].to(device=device, dtype=torch.bfloat16)
            yb = y_tr[idx].to(device=device, dtype=torch.bfloat16)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yh = mod(xb)
            loss = per_token_rel_mse(yh.float(), yb.float())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite light_ft loss at epoch {ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            del xb, yb, yh, loss
    del opt, sched
    torch.cuda.empty_cache()


# ======================================================================================
# SHARED ROUTED-SLIMMED 256-EXPERT MODULE (used by Strategy B and Strategy C)
# ======================================================================================
class Slimmed256MoE(nn.Module):
    """256 real slimmed experts with FROZEN native DeepSeek sigmoid_topk router & ErgoExpertNorm."""

    def __init__(
        self,
        w_up_3d: torch.Tensor,      # [256, d_keep, 8192]
        w_down_3d: torch.Tensor,    # [256, 8192, d_keep]
        exp_norm: torch.Tensor,     # [256, 8192]
        gate_kernel: torch.Tensor,  # [8192, 256] (frozen buffer)
        router_bias: torch.Tensor,  # [256] (frozen buffer)
        top_k: int,
        routed_scale: float,
        eps: float,
        trunk: nn.Module | None = None,
    ):
        super().__init__()
        self.w_up = nn.Parameter(w_up_3d.float())
        self.w_down = nn.Parameter(w_down_3d.float())
        self.exp_norm = nn.Parameter(exp_norm.float())
        self.out_scale = nn.Parameter(torch.ones(1, dtype=torch.float32))
        self.register_buffer("gate_kernel", gate_kernel.float())
        self.register_buffer("router_bias", router_bias.float())
        self.top_k = top_k
        self.routed_scale = routed_scale
        self.eps = eps
        self.trunk = trunk

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T, H = x.shape
        with torch.no_grad():
            topk_idx, topk_w, _ = native_route(x, self.gate_kernel, self.router_bias, self.top_k, self.routed_scale)

        acc = torch.zeros((T, H), device=x.device, dtype=torch.float32)
        active = torch.unique(topk_idx.reshape(-1))
        for e_t in active:
            e = int(e_t.item())
            ti, kp = torch.where(topk_idx == e)
            if ti.numel() == 0:
                continue
            x_e = x[ti]
            h_e = F.relu(F.linear(x_e, self.w_up[e].to(x.dtype))).pow(2)
            o_e = F.linear(h_e, self.w_down[e].to(x.dtype))
            o_n = F.rms_norm(o_e.float(), (H,), eps=self.eps) * self.exp_norm[e].float()
            acc.index_add_(0, ti, o_n * topk_w[ti, kp].unsqueeze(-1))

        out = acc * self.out_scale.float()
        if self.trunk is not None:
            out = out + self.trunk(x).float()
        return out


class MergedClusterMoE(nn.Module):
    """Strategy A: N merged experts (`16 x 1536 = 24,576`) with inherited cluster-aggregated native router."""

    def __init__(
        self,
        w_up_3d: torch.Tensor,         # [N, d_exp, 8192]
        w_down_3d: torch.Tensor,       # [N, 8192, d_exp]
        cluster_norm: torch.Tensor,    # [N, 8192]
        gate_kernel: torch.Tensor,     # [8192, 256] (frozen buffer)
        cluster_assign: torch.Tensor,  # [256] long in [0..N-1]
        top_k: int,
        routed_scale: float,
        eps: float,
    ):
        super().__init__()
        self.w_up = nn.Parameter(w_up_3d.float())
        self.w_down = nn.Parameter(w_down_3d.float())
        self.cluster_norm = nn.Parameter(cluster_norm.float())
        self.out_scale = nn.Parameter(torch.ones(1, dtype=torch.float32))
        self.register_buffer("gate_kernel", gate_kernel.float())
        self.register_buffer("cluster_assign", cluster_assign.long())
        self.n_clusters = w_up_3d.shape[0]
        self.top_k = top_k
        self.routed_scale = routed_scale
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T, H = x.shape
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            scores_256 = (x.float() @ self.gate_kernel.float()).sigmoid()  # [T, 256]
            c_scores = torch.zeros((T, self.n_clusters), device=x.device, dtype=torch.float32)
            c_scores.scatter_add_(1, self.cluster_assign.unsqueeze(0).expand(T, -1), scores_256)
            top_w, top_i = c_scores.topk(self.top_k, dim=-1)
            top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-20) * self.routed_scale

        acc = torch.zeros((T, H), device=x.device, dtype=torch.float32)
        for c in range(self.n_clusters):
            ti, kp = torch.where(top_i == c)
            if ti.numel() == 0:
                continue
            x_c = x[ti]
            h_c = F.relu(F.linear(x_c, self.w_up[c].to(x.dtype))).pow(2)
            o_c = F.linear(h_c, self.w_down[c].to(x.dtype))
            o_n = F.rms_norm(o_c.float(), (H,), eps=self.eps) * self.cluster_norm[c].float()
            acc.index_add_(0, ti, o_n * top_w[ti, kp].unsqueeze(-1))

        return acc * self.out_scale.float()


class DenseTrunk(nn.Module):
    def __init__(self, hidden_size: int = 8192, d_trunk: int = 8192):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, d_trunk, bias=False)
        self.down_proj = nn.Linear(d_trunk, hidden_size, bias=False)
        self.out_norm = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.relu(self.up_proj(x)).pow(2)) * self.out_norm.to(x.dtype)


# ======================================================================================
# NEURON IMPORTANCE & CLUSTERING HELPERS (train split only!)
# ======================================================================================
@torch.no_grad()
def compute_expert_stats_on_train(
    x_tr: torch.Tensor,
    W_up_fp8: torch.Tensor,
    W_down_fp8: torch.Tensor,
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int,
    routed_scale: float,
    device: torch.device,
    residual_tr: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Single pass over train tokens to compute:
      1. `importance[256, 4096]`: real RMS contribution of each neuron `i` in expert `e`:
         - If `residual_tr is None` (Strategy B / pre-slim A):
             sqrt(mean_{x in T_e} (w_e(x) * relu2(u_{e,i}·x))^2) * ||d_{e,i}||_2
         - If `residual_tr is not None` (Strategy C orthogonal selection):
             mean_{x in T_e} |w_e(x) * relu2(u_{e,i}·x) * (d_{e,i} · R_train(x))|
      2. `freq[256]`: number of train tokens routed to each expert.
      3. `coact_emb[256, 256]`: normalized router co-activation signature for clustering (only needed once).
    """
    E, d_exp, H = W_up_fp8.shape
    imp_acc = torch.zeros((E, d_exp), device=device, dtype=torch.float32)
    freq = torch.zeros(E, device=device, dtype=torch.float32)
    coact = torch.zeros((E, E), device=device, dtype=torch.float32) if residual_tr is None else None

    for s0 in range(0, x_tr.shape[0], 2048):
        s1 = min(s0 + 2048, x_tr.shape[0])
        xc = x_tr[s0:s1].to(device=device, dtype=torch.bfloat16)
        rc = residual_tr[s0:s1].to(device=device, dtype=torch.float32) if residual_tr is not None else None
        topk_idx, topk_w, scores = native_route(xc, gate_kernel, router_bias, top_k, routed_scale)

        if coact is not None:
            # Router co-activation matrix: scores^T @ scores
            coact += scores.T @ scores

        for e_t in torch.unique(topk_idx.reshape(-1)):
            e = int(e_t.item())
            ti, kp = torch.where(topk_idx == e)
            if ti.numel() == 0:
                continue
            freq[e] += float(ti.numel())
            x_e = xc[ti]
            w_u = W_up_fp8[e].to(torch.bfloat16)
            act = F.relu(F.linear(x_e, w_u)).pow(2).float()  # [n, d_exp]
            w_tok = topk_w[ti, kp].unsqueeze(-1)              # [n, 1]
            if rc is None:
                imp_acc[e] += (w_tok * act).pow(2).sum(dim=0)
            else:
                w_d = W_down_fp8[e].float()                   # [H, d_exp]
                # Projection of residual onto each neuron's output vector d_{e,i}: [n, d_exp]
                proj = rc[ti] @ w_d
                imp_acc[e] += (w_tok * act * proj).abs().sum(dim=0)
        del xc, rc, topk_idx, topk_w, scores

    # Finalize importance per expert
    for e in range(E):
        if freq[e] > 0:
            if residual_tr is None:
                d_norm = W_down_fp8[e].float().norm(dim=0)  # [d_exp]
                imp_acc[e] = (imp_acc[e] / freq[e]).sqrt() * d_norm
            else:
                imp_acc[e] = imp_acc[e] / freq[e]
        else:
            u_norm = W_up_fp8[e].float().norm(dim=1)
            d_norm = W_down_fp8[e].float().norm(dim=0)
            imp_acc[e] = u_norm * d_norm

    return imp_acc, freq, coact


@torch.no_grad()
def build_strategy_a_merged(
    x_tr: torch.Tensor,
    W_up_fp8: torch.Tensor,
    W_down_fp8: torch.Tensor,
    exp_norm: torch.Tensor,
    gate_kernel: torch.Tensor,
    imp_b: torch.Tensor,
    freq: torch.Tensor,
    coact: torch.Tensor,
    config: ErgoConfig,
    device: torch.device,
    n_clusters: int = 16,
    d_keep: int = 1536,
    top_k_merged: int = 2,
) -> MergedClusterMoE:
    """
    Strategy A: Pre-slim 256 experts (4096 -> 1536) -> spherical k-means into 16 clusters
    using router co-activation -> Hungarian activation-correlation alignment to cluster anchor
    -> frequency-weighted merge (`16 x 1536 = 24,576`, exact iso-param with 48B).
    """
    print(
        f"[Strategy A] Building Aligned Merged MoE: native d_exp=4096 -> pre-slim {d_keep} -> "
        f"{n_clusters} clusters ({n_clusters}x{d_keep}={n_clusters*d_keep}), Top-{top_k_merged} ...",
        flush=True,
    )
    E, _, H = W_up_fp8.shape

    # 1. Spherical k-means on normalized router co-activation signatures [256, 256]
    torch.manual_seed(42)
    emb = F.normalize(coact.float(), dim=-1)
    # Seed centroids with top-traffic diverse experts (k-means++)
    centroids = torch.zeros((n_clusters, E), device=device)
    centroids[0] = emb[int(freq.argmax().item())]
    for c in range(1, n_clusters):
        sims = (emb @ centroids[:c].T).max(dim=-1).values
        centroids[c] = emb[int(sims.argmin().item())]
    for _ in range(30):
        assign = (emb @ centroids.T).argmax(dim=-1)
        for c in range(n_clusters):
            m = assign == c
            if m.any():
                centroids[c] = F.normalize(emb[m].mean(dim=0, keepdim=True), dim=-1).squeeze(0)
    assign = (emb @ centroids.T).argmax(dim=-1)  # [256]

    # Sample 1024 train tokens for fast activation-correlation Hungarian alignment
    step_s = max(1, x_tr.shape[0] // 1024)
    x_align = x_tr[::step_s][:1024].to(device=device, dtype=torch.bfloat16)

    merged_up = torch.zeros((n_clusters, d_keep, H), device=device, dtype=torch.float32)
    merged_dn = torch.zeros((n_clusters, H, d_keep), device=device, dtype=torch.float32)
    merged_nm = torch.zeros((n_clusters, H), device=device, dtype=torch.float32)

    for c in range(n_clusters):
        members = torch.where(assign == c)[0].tolist()
        if not members:
            # Fallback if empty cluster
            members = [int(freq.argmax().item())]
        # Anchor = highest-traffic expert in cluster
        anchor = max(members, key=lambda e: float(freq[e].item()))
        anchor_idx = imp_b[anchor].topk(d_keep).indices
        w_u_anc = W_up_fp8[anchor][anchor_idx].float()         # [d_keep, H]
        w_d_anc = W_down_fp8[anchor][:, anchor_idx].float()    # [H, d_keep]

        # Anchor activation matrix [1024, d_keep] (centered & normalized for correlation)
        a_anc = F.relu(F.linear(x_align, w_u_anc.to(torch.bfloat16))).pow(2).float()
        a_anc = F.normalize(a_anc - a_anc.mean(dim=0, keepdim=True), dim=0)

        w_sum = 0.0
        for e in members:
            wt = max(float(freq[e].item()), 1.0)
            idx_e = imp_b[e].topk(d_keep).indices
            w_u_e = W_up_fp8[e][idx_e].float()
            w_d_e = W_down_fp8[e][:, idx_e].float()

            if e != anchor:
                a_e = F.relu(F.linear(x_align, w_u_e.to(torch.bfloat16))).pow(2).float()
                a_e = F.normalize(a_e - a_e.mean(dim=0, keepdim=True), dim=0)
                corr = (a_anc.T @ a_e).cpu().numpy()  # [d_keep, d_keep]
                _, col_ind = linear_sum_assignment(-corr)
                perm_t = torch.tensor(col_ind, device=device, dtype=torch.long)
                w_u_e = w_u_e[perm_t]
                w_d_e = w_d_e[:, perm_t]

            merged_up[c] += wt * w_u_e
            merged_dn[c] += wt * w_d_e
            merged_nm[c] += wt * exp_norm[e].float()
            w_sum += wt

        merged_up[c] /= w_sum
        merged_dn[c] /= w_sum
        merged_nm[c] /= w_sum

    del x_align
    torch.cuda.empty_cache()
    return MergedClusterMoE(
        merged_up, merged_dn, merged_nm, gate_kernel, assign,
        top_k=top_k_merged, routed_scale=float(config.moe_routed_scaling_factor), eps=config.rms_norm_eps,
    ).to(device)


@torch.no_grad()
def build_strategy_b_slimmed(
    W_up_fp8: torch.Tensor,
    W_down_fp8: torch.Tensor,
    exp_norm: torch.Tensor,
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    imp_b: torch.Tensor,
    config: ErgoConfig,
    device: torch.device,
    d_keep: int = 96,
) -> Slimmed256MoE:
    """Strategy B: Keep all 256 experts slimmed to top-96 neurons (`256 x 96 = 24,576`) + frozen native router."""
    print(f"[Strategy B] Building Slimmed 256-Expert MoE (256x{d_keep}={256*d_keep}, frozen native Top-8 router)...", flush=True)
    E, _, H = W_up_fp8.shape
    w_up_s = torch.empty((E, d_keep, H), device=device, dtype=torch.float32)
    w_dn_s = torch.empty((E, H, d_keep), device=device, dtype=torch.float32)
    for e in range(E):
        idx = imp_b[e].topk(d_keep).indices
        w_up_s[e] = W_up_fp8[e][idx].float()
        w_dn_s[e] = W_down_fp8[e][:, idx].float()
    return Slimmed256MoE(
        w_up_s, w_dn_s, exp_norm, gate_kernel, router_bias,
        top_k=config.num_experts_per_tok, routed_scale=float(config.moe_routed_scaling_factor), eps=config.rms_norm_eps,
    ).to(device)


def build_strategy_c_hybrid(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    W_up_fp8: torch.Tensor,
    W_down_fp8: torch.Tensor,
    exp_norm: torch.Tensor,
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    config: ErgoConfig,
    device: torch.device,
    d_trunk: int = 8192,
    d_keep: int = 64,
    trunk_epochs: int = 3,
) -> Slimmed256MoE:
    """
    Strategy C: Hybrid `8192` shared trunk (captures dominant ~88% modes) + `256 x 64 = 16,384`
    real experts selected by contribution to `R_train = Y_target - Y_trunk` (total `24,576`).
    """
    print(
        f"[Strategy C] Building Hybrid Trunk ({d_trunk}) + 256x{d_keep} Orthogonal Experts "
        f"(total={d_trunk + 256*d_keep}, frozen native Top-8 router)...",
        flush=True,
    )
    H = x_tr.shape[-1]
    torch.manual_seed(42)
    trunk = DenseTrunk(H, d_trunk).to(device=device, dtype=torch.float32)
    total_tok = x_tr.shape[0]
    bs = 2048
    opt = torch.optim.AdamW(trunk.parameters(), lr=5e-4, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=trunk_epochs * math.ceil(total_tok / bs))

    trunk.train()
    for _ in range(trunk_epochs):
        perm = torch.randperm(total_tok)
        for s0 in range(0, total_tok, bs):
            idx = perm[s0 : s0 + bs]
            xb = x_tr[idx].to(device=device, dtype=torch.bfloat16)
            yb = y_tr[idx].to(device=device, dtype=torch.bfloat16)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yh = trunk(xb)
            loss = per_token_rel_mse(yh.float(), yb.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trunk.parameters(), 1.0)
            opt.step()
            sched.step()
            del xb, yb, yh, loss
    del opt, sched

    # Compute train residual R_train = Y_target - Y_trunk
    trunk.eval()
    r_tr = torch.empty_like(y_tr, dtype=torch.bfloat16)
    with torch.no_grad():
        for s0 in range(0, total_tok, bs):
            xb = x_tr[s0 : s0 + bs].to(device=device, dtype=torch.bfloat16)
            yb = y_tr[s0 : s0 + bs].to(device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yt = trunk(xb).float()
            r_tr[s0 : s0 + bs] = (yb - yt).to(torch.bfloat16).cpu()
            del xb, yb, yt

    # Select top-64 neurons per expert ranked by alignment with R_train
    imp_c, _, _ = compute_expert_stats_on_train(
        x_tr, W_up_fp8, W_down_fp8, gate_kernel, router_bias,
        config.num_experts_per_tok, float(config.moe_routed_scaling_factor), device, residual_tr=r_tr,
    )
    del r_tr
    E = W_up_fp8.shape[0]
    w_up_s = torch.empty((E, d_keep, H), device=device, dtype=torch.float32)
    w_dn_s = torch.empty((E, H, d_keep), device=device, dtype=torch.float32)
    for e in range(E):
        idx = imp_c[e].topk(d_keep).indices
        w_up_s[e] = W_up_fp8[e][idx].float()
        w_dn_s[e] = W_down_fp8[e][:, idx].float()

    # Scale residual experts branch via closed-form least squares against R_train
    mod = Slimmed256MoE(
        w_up_s, w_dn_s, exp_norm, gate_kernel, router_bias,
        top_k=config.num_experts_per_tok, routed_scale=float(config.moe_routed_scaling_factor),
        eps=config.rms_norm_eps, trunk=trunk,
    ).to(device)
    # Solve optimal out_scale on the routed branch alone so Y_trunk + out_scale * Y_routed fits Y_target
    with torch.no_grad():
        num, den = 0.0, 0.0
        for s0 in range(0, total_tok, bs):
            xb = x_tr[s0 : s0 + bs].to(device=device, dtype=torch.bfloat16)
            yb = y_tr[s0 : s0 + bs].to(device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yt = mod.trunk(xb).float()
            mod.trunk = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yr = mod(xb).float()
            mod.trunk = trunk
            num += float((yr * (yb - yt)).sum().item())
            den += float((yr * yr).sum().item())
            del xb, yb, yt, yr
        mod.out_scale.data.fill_(max(0.05, min(5.0, num / max(den, 1e-12))))
    return mod


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark A/B/C Weight Inheritance on real Ergo Layer 32.")
    parser.add_argument("--val-frac", type=float, default=0.125, help="Sequence-disjoint val fraction (default: 0.125 = 16/128)")
    parser.add_argument("--pca-k", type=int, default=8, help="Train Teacher-PCA basis k for va_perp_RelMSE (default: 8)")
    parser.add_argument("--ft-epochs", type=int, default=2, help="Epochs for light_ft phase (default: 2)")
    parser.add_argument("--ft-lr", type=float, default=1e-4, help="LR for light_ft phase (default: 1e-4)")
    parser.add_argument("--out-csv", type=str, default=DEFAULT_OUT_CSV, help="Output CSV path")
    return parser.parse_args()


def main():
    args = parse_args()
    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"=== L32 Weight-Inheritance Benchmark (A/B/C) | Device: {props.name} ({props.total_memory/1e9:.2f} GB) ===")

    weight_map = load_weight_map()
    config = load_ergo_config()
    shard_path = ensure_l32_shard_persistent(weight_map)

    cache = torch.load(os.path.join(CACHE_DIR, f"canary_L{LAYER_IDX:02d}.pt"), map_location="cpu", weights_only=True)
    x_all, y_all = cache["X_ffn"], cache["Y_target"]
    N, S, H = x_all.shape
    n_val = max(1, int(round(N * args.val_frac)))
    n_train = N - n_val
    x_tr = x_all[:n_train].reshape(-1, H)
    y_tr = y_all[:n_train].reshape(-1, H)
    x_va = x_all[n_train:].reshape(-1, H)
    y_va = y_all[n_train:].reshape(-1, H)
    _, t_rank = compute_h_health(y_va)
    v_k = fit_train_pca_basis(y_tr, args.pca_k, device)
    del cache, x_all, y_all

    # Step 0: Anatomy + Mandatory Parity Check (< 1e-3)
    W_up_fp8, W_down_fp8, exp_norm, gate_kernel, router_bias = step0_inspect_and_parity(
        shard_path, x_va, y_va, config, device
    )

    # Precompute shared neuron importance + router co-activation on train ONCE
    t_imp = time.time()
    print("[Prep] Computing per-expert neuron RMS importance & router co-activation on train...", flush=True)
    imp_b, freq, coact = compute_expert_stats_on_train(
        x_tr, W_up_fp8, W_down_fp8, gate_kernel, router_bias,
        config.num_experts_per_tok, float(config.moe_routed_scaling_factor), device,
    )
    print(
        f"  Done in {time.time()-t_imp:.1f}s | active_experts_in_train={(freq > 0).sum().item()}/256 "
        f"| min/med/max tok per expert = {int(freq.min())}/{int(freq.median())}/{int(freq.max())}\n",
        flush=True,
    )

    rows = []

    def _record(strat_name: str, phase_name: str, m: dict, dt: float, peak_gb: float, extra_note: str = ""):
        rows.append(
            {
                "strategy": strat_name,
                "phase": phase_name,
                "tr_mse": round(m["tr_mse"], 5),
                "va_mse": round(m["va_mse"], 5),
                "va_perp": round(m["va_perp"], 5),
                "cos_sim": round(m["cos_sim"], 4),
                "alpha_init": round(m["alpha_init"], 4),
                "s_eff_rank": round(m["s_rank"], 2),
                "t_eff_rank": round(m["t_rank"], 2),
                "y_p99_s": round(m["y_p99_s"], 3),
                "y_p99_t": round(m["y_p99_t"], 3),
                "y_max_s": round(m["y_max_s"], 2),
                "y_max_t": round(m["y_max_t"], 2),
                "gmse_over_med": round(m["gmse_over_med"], 3),
                "time_s": round(dt, 1),
                "peak_vram_gb": round(peak_gb, 2),
                "note": extra_note,
            }
        )
        print(
            f"  [{strat_name:<18s} | {phase_name:<10s}] tr={m['tr_mse']:.4f} | va={m['va_mse']:.4f} | "
            f"va_perp={m['va_perp']:.4f} | Cos={m['cos_sim']:.4f} | EffRank={m['s_rank']:.1f}/{m['t_rank']:.1f} | "
            f"Y_p99={m['y_p99_s']:.2f}(T:{m['y_p99_t']:.2f}) Y_max={m['y_max_s']:.1f}(T:{m['y_max_t']:.1f}) "
            f"g/m={m['gmse_over_med']:.2f} | {dt:.1f}s | {peak_gb:.1f}GB {extra_note}",
            flush=True,
        )

    # --- STRATEGY A: Aligned Expert Merging (256 -> 16 x 1536, Top-2) ---
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    mod_a = build_strategy_a_merged(x_tr, W_up_fp8, W_down_fp8, exp_norm, gate_kernel, imp_b, freq, coact, config, device)
    sc_a = fit_global_scale_only(mod_a, x_tr, y_tr, device)
    m_a1 = evaluate_module_full(mod_a, x_tr, y_tr, x_va, y_va, v_k, t_rank, device)
    _record("A: Merge 16x1536", "scale_only", m_a1, time.time() - t0, torch.cuda.max_memory_allocated(device) / 1e9, f"scale={sc_a:.3f}")

    t1 = time.time()
    run_light_ft(mod_a, x_tr, y_tr, device, epochs=args.ft_epochs, lr=args.ft_lr)
    m_a2 = evaluate_module_full(mod_a, x_tr, y_tr, x_va, y_va, v_k, t_rank, device)
    _record("A: Merge 16x1536", "light_ft", m_a2, time.time() - t1, torch.cuda.max_memory_allocated(device) / 1e9)
    del mod_a
    gc.collect()
    torch.cuda.empty_cache()

    # --- STRATEGY B: Structured Slimming (256 x 96, frozen Top-8 router) ---
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    mod_b = build_strategy_b_slimmed(W_up_fp8, W_down_fp8, exp_norm, gate_kernel, router_bias, imp_b, config, device)
    sc_b = fit_global_scale_only(mod_b, x_tr, y_tr, device)
    m_b1 = evaluate_module_full(mod_b, x_tr, y_tr, x_va, y_va, v_k, t_rank, device)
    _record("B: Slim 256x96", "scale_only", m_b1, time.time() - t0, torch.cuda.max_memory_allocated(device) / 1e9, f"scale={sc_b:.3f}")

    t1 = time.time()
    run_light_ft(mod_b, x_tr, y_tr, device, epochs=args.ft_epochs, lr=args.ft_lr)
    m_b2 = evaluate_module_full(mod_b, x_tr, y_tr, x_va, y_va, v_k, t_rank, device)
    _record("B: Slim 256x96", "light_ft", m_b2, time.time() - t1, torch.cuda.max_memory_allocated(device) / 1e9)
    del mod_b
    gc.collect()
    torch.cuda.empty_cache()

    # --- STRATEGY C: Hybrid Trunk 8192 + 256 x 64 Orthogonal Experts (frozen Top-8 router) ---
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    mod_c = build_strategy_c_hybrid(x_tr, y_tr, W_up_fp8, W_down_fp8, exp_norm, gate_kernel, router_bias, config, device)
    m_c1 = evaluate_module_full(mod_c, x_tr, y_tr, x_va, y_va, v_k, t_rank, device)
    _record("C: Hyb 8k+256x64", "scale_only", m_c1, time.time() - t0, torch.cuda.max_memory_allocated(device) / 1e9, f"scale={mod_c.out_scale.item():.3f}")

    t1 = time.time()
    run_light_ft(mod_c, x_tr, y_tr, device, epochs=args.ft_epochs, lr=args.ft_lr)
    m_c2 = evaluate_module_full(mod_c, x_tr, y_tr, x_va, y_va, v_k, t_rank, device)
    _record("C: Hyb 8k+256x64", "light_ft", m_c2, time.time() - t1, torch.cuda.max_memory_allocated(device) / 1e9)
    del mod_c
    gc.collect()
    torch.cuda.empty_cache()

    # Consolidated Table with Prior L32 References
    print("\n=== CONSOLIDATED L32 INHERITANCE BENCHMARK (iso-param 48B = 24,576) ===")
    hdr = (
        f"{'Variant':<28} | {'tr_MSE':>7} | {'va_MSE':>7} | {'va_perp':>7} | {'CosSim':>6} | "
        f"{'alpha':>6} | {'EffRank(S/T)':>12} | {'Y_p99(S/T)':>11} | {'Y_max(S/T)':>11} | {'g/med':>5} | {'Time':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    print(f"{'REF: 48B Dense [full]':<28} | {'(full)':>7} | {'0.1568':>7} | {'--':>7} | {'0.9299':>6} | {'1.334':>6} | {'2.9/80.2':>12} | {'--':>11} | {'--':>11} | {'--':>5} | {'74s':>5}")
    print(f"{'REF: 48B PCA k=8 [val]':<28} | {'0.1526':>7} | {'0.2135':>7} | {'0.9192':>7} | {'0.9098':>6} | {'1.143':>6} | {'4.1/136.7':>12} | {'--':>11} | {'--':>11} | {'--':>5} | {'70s':>5}")
    print(f"{'REF: E32-T8 Scratch [val]':<28} | {'0.1570':>7} | {'0.2133':>7} | {'1.0169':>7} | {'0.9075':>6} | {'1.097':>6} | {'8.4/136.7':>12} | {'--':>11} | {'--':>11} | {'--':>5} | {'45s':>5}")
    print("-" * len(hdr))
    for r in rows:
        lbl = f"{r['strategy']} ({r['phase']})"
        er = f"{r['s_eff_rank']:.1f}/{r['t_eff_rank']:.1f}"
        p99 = f"{r['y_p99_s']:.2f}/{r['y_p99_t']:.2f}"
        ymx = f"{r['y_max_s']:.0f}/{r['y_max_t']:.0f}"
        print(
            f"{lbl:<28} | {r['tr_mse']:7.4f} | {r['va_mse']:7.4f} | {r['va_perp']:7.4f} | {r['cos_sim']:6.4f} | "
            f"{r['alpha_init']:6.4f} | {er:>12} | {p99:>11} | {ymx:>11} | {r['gmse_over_med']:5.2f} | {r['time_s']:4.0f}s"
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved L32 inheritance benchmark CSV -> {args.out_csv}")


if __name__ == "__main__":
    main()
