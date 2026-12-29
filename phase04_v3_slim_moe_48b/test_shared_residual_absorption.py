"""
Micro-Test for Novel Idea #1: Shared-Expert Residual Absorption (Closed-Form Ridge).

Hypothesis:
  In Amazon-FMR/Ergo, every MoE layer outputs `Y_ffn(x) = Y_routed(x) + Y_shared(x)`, where
  `Y_shared(x) = RMSNorm(relu2(x @ W_sh_up.T) @ W_sh_down.T) * gamma_sh` is an intact 8192x8192
  dense expert executed on EVERY token.
  After slimming the 256 routed experts (`d_keep=96`, Pre-RMSNorm Ridge `lam=0.3` + `c_e`),
  a residual `R_routed(x) = Y_routed_full(x) - Y_routed_slim(x)` remains.
  This script tests whether solving ONE closed-form Ridge system on `shared_experts.down_proj`
  (8192x8192) to absorb the projection of `R_routed(x)` reduces total FFN error
  `||Y_routed_slim + Y_shared_new - (Y_routed_full + Y_shared_orig)||` on held-out `val` with:
    - ZERO extra parameters
    - ZERO extra inference FLOPs
    - ~10-15s closed-form solve per layer!

Runs offline (0 downloads) on cached shards & canaries for L02, L32, L63.
"""

import argparse
import csv
import gc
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
CACHE_DIR = os.path.join(SCOUT_DIR, "teacher_cache")
OUT_CSV = os.path.join(V3_PREP_DIR, "shared_residual_absorption_results.csv")

sys.path.insert(0, V3_PREP_DIR)
from build_ergo_slim_moe_v3 import (
    D_KEEP,
    LAM_REL,
    acquire_shard,
    compute_eff_rank_random,
    load_v3_ergo_config,
    load_weight_map,
    slim_and_ridge_moe_core,
)


@torch.no_grad()
def fit_train_pca_basis(y_tr_cpu: torch.Tensor, k: int, device: torch.device, max_rows: int = 16384) -> torch.Tensor:
    step = max(1, y_tr_cpu.shape[0] // max_rows)
    sample = y_tr_cpu[::step][:max_rows].to(device=device, dtype=torch.float32)
    _, _, V = torch.pca_lowrank(sample, q=k, center=False, niter=4)
    v_k, _ = torch.linalg.qr(V[:, :k], mode="reduced")
    del sample, V
    return v_k.contiguous()


def project_perp(t: torch.Tensor, v_k: torch.Tensor) -> torch.Tensor:
    return t - (t @ v_k) @ v_k.T


@torch.no_grad()
def eval_total_ffn(
    x_va: torch.Tensor,
    y_routed_slim_va: torch.Tensor,  # [N_val, H] CPU FP32
    y_total_ref_va: torch.Tensor,    # [N_val, H] CPU FP32 (= Y_routed_full + Y_shared_orig)
    w_sh_up: torch.Tensor,           # [8192, 8192] GPU BF16
    w_sh_dn: torch.Tensor,           # [8192, 8192] GPU BF16
    sh_norm_w: torch.Tensor,         # [8192] GPU FP32
    v_k: torch.Tensor,
    t_rank: float,
    eps: float,
    device: torch.device,
) -> dict:
    H = x_va.shape[-1]
    N = x_va.shape[0]
    g_err, g_ref, g_perp_err, g_perp_ref, cos_sum = 0.0, 0.0, 0.0, 0.0, 0.0
    y_max_s, y_max_t = 0.0, 0.0
    y_pred_chunks = []

    for s0 in range(0, N, 2048):
        s1 = min(s0 + 2048, N)
        xb = x_va[s0:s1].to(device=device, dtype=torch.bfloat16)
        h_sh = F.relu(F.linear(xb, w_sh_up)).pow(2)
        o_sh = F.linear(h_sh, w_sh_dn).float()
        y_sh = F.rms_norm(o_sh, (H,), eps=eps) * sh_norm_w

        y_pred = y_routed_slim_va[s0:s1].to(device) + y_sh
        y_ref = y_total_ref_va[s0:s1].to(device)

        g_err += float((y_pred - y_ref).pow(2).sum().item())
        g_ref += float(y_ref.pow(2).sum().item())
        cos_sum += float(F.cosine_similarity(y_pred, y_ref, dim=-1).sum().item())

        yp = project_perp(y_ref, v_k)
        yhp = project_perp(y_pred, v_k)
        g_perp_err += float((yhp - yp).pow(2).sum().item())
        g_perp_ref += float(yp.pow(2).sum().item())

        y_max_s = max(y_max_s, float(y_pred.abs().max().item()))
        y_max_t = max(y_max_t, float(y_ref.abs().max().item()))
        y_pred_chunks.append(y_pred.to(torch.bfloat16).cpu())
        del xb, h_sh, o_sh, y_sh, y_pred, y_ref, yp, yhp

    y_all = torch.cat(y_pred_chunks, dim=0)
    s_rank = compute_eff_rank_random(y_all)
    return {
        "va_mse_total": g_err / max(g_ref, 1e-12),
        "va_perp_total": g_perp_err / max(g_perp_ref, 1e-12),
        "cos_sim_total": cos_sum / N,
        "s_rank": s_rank,
        "t_rank": t_rank,
        "y_max_s": y_max_s,
        "y_max_t": y_max_t,
    }


@torch.no_grad()
def test_layer(layer_idx: int, weight_map: dict, config, device: torch.device, lam_grid: list[float]) -> list[dict]:
    print(f"\n=== Layer L{layer_idx:02d}: Testing Shared-Expert Residual Absorption ===", flush=True)
    sh_name = weight_map[f"layers.{layer_idx}.attention.wqkv.weight"]
    sh_path, is_temp, _ = acquire_shard(sh_name, f"SH_ABS_L{layer_idx:02d}")
    assert not is_temp, f"Expected local cached shard for L{layer_idx:02d} (0 downloads allowed in micro-test!)"

    cache = torch.load(os.path.join(CACHE_DIR, f"canary_L{layer_idx:02d}.pt"), map_location="cpu", weights_only=True)
    x_all, y_all = cache["X_ffn"], cache["Y_target"]
    N, S, H = x_all.shape
    n_train = N - 16
    x_tr = x_all[:n_train].reshape(-1, H)
    y_tr_routed_full = y_all[:n_train].reshape(-1, H)
    x_va = x_all[n_train:].reshape(-1, H)
    y_va_routed_full = y_all[n_train:].reshape(-1, H)
    del cache, x_all, y_all

    # 1. Run exact v3 SlimMoE (d_keep=96, NormAware_L2, Ridge lam=0.3 + c_e) to get slimmed routed outputs
    t0 = time.time()
    core = slim_and_ridge_moe_core(x_tr, x_va, x_va, sh_path, layer_idx, config, device, d_keep=D_KEEP, lam_rel=LAM_REL)
    y_tr_routed_slim = core["y_tr_stu_cpu"]        # [57344, 8192] CPU FP32
    y_va_routed_slim = core["y_s_val_stu"]         # [8192, 8192]  CPU FP32
    y_va_routed_tea = core["y_t_val_tea"]          # exact MXFP4->BF16 routed teacher on val
    del core
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Load intact shared_expert weights (EXPLICIT .T.contiguous()!)
    ff_p = f"layers.{layer_idx}.feed_forward."
    with safe_open(sh_path, framework="pt", device="cpu") as f:
        w_sh_up = f.get_tensor(ff_p + "shared_up_proj").T.to(device=device, dtype=torch.bfloat16).contiguous()
        w_sh_dn_orig = f.get_tensor(ff_p + "shared_down_proj").T.to(device=device, dtype=torch.bfloat16).contiguous()
        sh_norm_w = f.get_tensor(ff_p + "shared_expert_output_norm.scale").float().to(device)

    eps = config.rms_norm_eps

    # Compute exact total FFN targets (Y_routed + Y_shared_orig) on train (for V_k) and val
    y_va_sh_orig = torch.empty((x_va.shape[0], H), dtype=torch.float32)
    for s0 in range(0, x_va.shape[0], 2048):
        s1 = min(s0 + 2048, x_va.shape[0])
        xb = x_va[s0:s1].to(device=device, dtype=torch.bfloat16)
        o_sh = F.linear(F.relu(F.linear(xb, w_sh_up)).pow(2), w_sh_dn_orig).float()
        y_va_sh_orig[s0:s1] = (F.rms_norm(o_sh, (H,), eps=eps) * sh_norm_w).cpu()
        del xb, o_sh
    y_va_total_ref = y_va_routed_tea + y_va_sh_orig

    # Fit train-only V_k on total FFN output (using sampled 16k train tokens)
    y_tr_total_sample = torch.empty((16384, H), dtype=torch.bfloat16)
    step = max(1, x_tr.shape[0] // 16384)
    idx_s = torch.arange(0, x_tr.shape[0], step)[:16384]
    for s0 in range(0, 16384, 2048):
        s1 = min(s0 + 2048, 16384)
        sl = idx_s[s0:s1]
        xb = x_tr[sl].to(device=device, dtype=torch.bfloat16)
        o_sh = F.linear(F.relu(F.linear(xb, w_sh_up)).pow(2), w_sh_dn_orig).float()
        y_sh = F.rms_norm(o_sh, (H,), eps=eps) * sh_norm_w
        y_tr_total_sample[s0:s1] = (y_tr_routed_full[sl].to(device=device, dtype=torch.float32) + y_sh).to(torch.bfloat16).cpu()
        del xb, o_sh, y_sh
    v_k = fit_train_pca_basis(y_tr_total_sample, 8, device)
    t_rank = compute_eff_rank_random(y_va_total_ref)
    del y_tr_total_sample

    # Baseline: SlimMoE-v3 + ORIGINAL untouched shared_expert
    base_m = eval_total_ffn(x_va, y_va_routed_slim, y_va_total_ref, w_sh_up, w_sh_dn_orig, sh_norm_w, v_k, t_rank, eps, device)
    print(
        f"  [Baseline (Orig Shared)] va_MSE_tot={base_m['va_mse_total']:.5f} | va_perp_tot={base_m['va_perp_total']:.5f} | "
        f"Cos={base_m['cos_sim_total']:.4f} | EffRank={base_m['s_rank']:.1f}/{t_rank:.1f} | Y_max={base_m['y_max_s']:.0f}/{base_m['y_max_t']:.0f}",
        flush=True,
    )

    rows = [{"layer": layer_idx, "variant": "baseline_orig_shared", "lam_rel": 0.0, **base_m, "dw_rel": 0.0, "solve_s": 0.0}]

    # 3. Accumulate 8192x8192 normal equations ONCE on train (pre-RMSNorm target shift for shared_expert)
    # Safe inverse gamma: sign(g) / max(|g|, 0.1) so near-zero channels never blow up
    inv_gamma = torch.where(sh_norm_w >= 0, 1.0, -1.0) / sh_norm_w.abs().clamp_min(0.1)
    t_acc = time.time()
    G_gpu = torch.zeros((H, H), device=device, dtype=torch.float32)
    B_gpu = torch.zeros((H, H), device=device, dtype=torch.float32)

    for s0 in range(0, x_tr.shape[0], 2048):
        s1 = min(s0 + 2048, x_tr.shape[0])
        xb = x_tr[s0:s1].to(device=device, dtype=torch.bfloat16)
        act_sh = F.relu(F.linear(xb, w_sh_up)).pow(2)                 # [n, 8192] bf16
        o_sh = F.linear(act_sh, w_sh_dn_orig).float()                 # [n, 8192] fp32
        rms_sh = o_sh.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)

        # Residual left over by slimmed routed experts: R_routed = Y_routed_full - Y_routed_slim
        r_routed = y_tr_routed_full[s0:s1].to(device=device, dtype=torch.float32) - y_tr_routed_slim[s0:s1].to(device)
        # First-order exact pre-RMSNorm shift weighted by 1/rms_sh:
        # w_sh * act_sh = act_sh / rms_sh;  w_sh * (rms_sh * r_routed / gamma_sh) = r_routed * inv_gamma
        A_w = act_sh.float() / rms_sh
        R_w = r_routed * inv_gamma.unsqueeze(0)
        G_gpu += A_w.T @ A_w
        B_gpu += A_w.T @ R_w
        del xb, act_sh, o_sh, rms_sh, r_routed, A_w, R_w

    s_diag = max(float(torch.diagonal(G_gpu).mean().item()), 1e-8)
    print(f"  Accumulated 8192x8192 shared Gram/RHS in {time.time()-t_acc:.1f}s (mean diag={s_diag:.3e}). Sweeping lam_rel...", flush=True)

    G_cpu = G_gpu.cpu().double()
    B_cpu = B_gpu.cpu().double()
    del G_gpu, B_gpu
    torch.cuda.empty_cache()

    orig_norm = float(w_sh_dn_orig.float().norm().item())
    eye_h = torch.eye(H, dtype=torch.float64)

    for lam_rel in lam_grid:
        ts = time.time()
        lam = lam_rel * s_diag
        # Solve on GPU FP32 (8192x8192 FP32 solve on GPU is <0.5s vs ~15s CPU FP64!)
        A_sys = (G_cpu + lam * eye_h).to(device=device, dtype=torch.float32)
        dW_T = torch.linalg.solve(A_sys, B_cpu.to(device=device, dtype=torch.float32))
        dW = dW_T.T
        dw_rel = float(dW.norm().item()) / max(orig_norm, 1e-12)
        w_sh_dn_new = (w_sh_dn_orig.float() + dW).to(torch.bfloat16)
        dt_s = time.time() - ts

        m = eval_total_ffn(x_va, y_va_routed_slim, y_va_total_ref, w_sh_up, w_sh_dn_new, sh_norm_w, v_k, t_rank, eps, device)
        delta_mse = m["va_mse_total"] - base_m["va_mse_total"]
        delta_perp = m["va_perp_total"] - base_m["va_perp_total"]
        print(
            f"  [Shared Absorb lam={lam_rel:<5g}] va_MSE_tot={m['va_mse_total']:.5f} ({delta_mse:+.5f}) | "
            f"va_perp_tot={m['va_perp_total']:.5f} ({delta_perp:+.5f}) | Cos={m['cos_sim_total']:.4f} | "
            f"EffRank={m['s_rank']:.1f}/{t_rank:.1f} | dW_rel={dw_rel:.3f} | {dt_s:.1f}s",
            flush=True,
        )
        rows.append({"layer": layer_idx, "variant": f"shared_absorb_lam={lam_rel}", "lam_rel": lam_rel, **m, "dw_rel": round(dw_rel, 4), "solve_s": round(dt_s, 2)})
        del A_sys, dW_T, dW, w_sh_dn_new
        torch.cuda.empty_cache()

    del G_cpu, B_cpu, w_sh_up, w_sh_dn_orig, sh_norm_w, v_k, x_tr, x_va, y_tr_routed_full, y_tr_routed_slim, y_va_routed_slim, y_va_total_ref
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def main():
    parser = argparse.ArgumentParser(description="Micro-test Idea #1: Shared-Expert Residual Absorption on cached L02/L32/L63.")
    parser.add_argument("--layers", type=int, nargs="+", default=[2, 32, 63])
    parser.add_argument("--lam-grid", type=float, nargs="+", default=[0.1, 0.3, 1.0, 3.0, 10.0])
    parser.add_argument("--out-csv", type=str, default=OUT_CSV)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    device = torch.device("cuda:0")
    weight_map = load_weight_map()
    config = load_v3_ergo_config(D_KEEP)

    all_rows = []
    for l in args.layers:
        all_rows.extend(test_layer(l, weight_map, config, device, args.lam_grid))

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nSaved Shared-Expert Residual Absorption results -> {args.out_csv}")


if __name__ == "__main__":
    main()
