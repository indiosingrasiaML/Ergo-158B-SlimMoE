"""
Micro-Test: Teacher-PCA Residual MSE for 48B Dense (`student_inter_dim=24576`) on L32 & L47.

Purpose:
  Tests whether adding an orthogonal subspace loss (Teacher-PCA Residual MSE) recovers
  effective rank (`EffRank`) on a 48B dense MLP block WITHOUT switching to MoE, or whether
  the `EffRank = 2.9-3.7` collapse (vs teacher `49-80`) is a structural dense ceiling.

Method (Zero Validation Leakage):
  1. Sequence-disjoint train/val split on cached `teacher_cache/canary_L{32,47}.pt`
     (112 train seqs / 16 val seqs).
  2. Fit top-k orthonormal right singular vectors `V_k` (`[8192, k]`) ONCE per layer in FP32
     strictly on `Y_target` of the TRAIN split (`torch.pca_lowrank(..., center=False)` + QR).
  3. Loss per step (FP32):
       Y_perp     = Y     - (Y     @ V_k) @ V_k.T
       Y_hat_perp = Y_hat - (Y_hat @ V_k) @ V_k.T
       loss = RelMSE(Y_hat, Y) + aux_lambda * RelMSE(Y_hat_perp, Y_perp)
     (+ optional `--cos-weight`, default 0.0).
  4. Report `train_RelMSE`, `val_RelMSE`, `val_perp_RelMSE` (proves real orthogonal
     generalization vs noise), `tok_RelMSE`, `CosSim`, `H_rms`, `alpha_init`, `EffRank (S/T)`,
     and compare directly against the 48B pure-MSE Phase-2 baseline.

Outputs:
  - Console comparison table + `v2_1_prep/scout/subspace_mse_48b_check.csv`
  - Optional `--save-weights` -> `v2_1_prep/scout/candidates/48B_subspace_k{k}_lam{lam}/student_L{l:02d}.safetensors`
"""

import argparse
import csv
import gc
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

SCOUT_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(SCOUT_DIR, "teacher_cache")
CAND_DIR = os.path.join(SCOUT_DIR, "candidates")
PHASE2_JSON = os.path.join(SCOUT_DIR, "phase2_metrics.json")
DEFAULT_OUT_CSV = os.path.join(SCOUT_DIR, "subspace_mse_48b_check.csv")

INTER_DIM_48B = 24576
FALLBACK_48B_REFS = {
    32: {"rel_mse": 0.15680, "tok_rel_mse": 0.15210, "cos_sim": 0.9299, "s_rms": 1.92, "t_rms": 2.56, "alpha_init": 1.3337, "s_rank": 2.9, "t_rank": 80.2, "train_s": 74.5},
    47: {"rel_mse": 0.13859, "tok_rel_mse": 0.13597, "cos_sim": 0.9381, "s_rms": 1.97, "t_rms": 2.64, "alpha_init": 1.3408, "s_rank": 3.7, "t_rank": 48.8, "train_s": 72.8},
}


class RoutedDenseStudent(nn.Module):
    def __init__(self, hidden_size: int, inter_dim: int):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, inter_dim, bias=False)
        self.down_proj = nn.Linear(inter_dim, hidden_size, bias=False)
        self.out_norm = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.relu(self.up_proj(x)).pow(2)) * self.out_norm.to(x.dtype)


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
def fit_train_pca_basis(y_tr_cpu: torch.Tensor, k: int, device: torch.device, max_rows: int = 16384) -> tuple[torch.Tensor, float]:
    """
    Compute top-k orthonormal right singular vectors V_k [H, k] strictly on TRAIN Y_target in FP32.
    Returns `(V_k_on_device, explained_energy_ratio)`.
    """
    n = y_tr_cpu.shape[0]
    step = max(1, n // max_rows)
    sample = y_tr_cpu[::step][:max_rows].to(device=device, dtype=torch.float32)
    _, S, V = torch.pca_lowrank(sample, q=k, center=False, niter=4)
    # Enforce exact orthonormality via QR
    V_k, _ = torch.linalg.qr(V[:, :k], mode="reduced")
    total_energy = float(sample.pow(2).sum().item())
    proj_energy = float((sample @ V_k).pow(2).sum().item())
    explained = proj_energy / max(total_energy, 1e-12)
    del sample, S, V
    torch.cuda.empty_cache()
    return V_k.contiguous(), explained


def project_perp(t: torch.Tensor, v_k: torch.Tensor) -> torch.Tensor:
    return t - (t @ v_k) @ v_k.T


def per_token_rel_mse(y_hat: torch.Tensor, y_ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return ((y_hat - y_ref).pow(2).sum(dim=-1) / y_ref.pow(2).sum(dim=-1).clamp_min(eps)).mean()


@torch.no_grad()
def eval_split_with_perp(
    student: RoutedDenseStudent,
    x_flat: torch.Tensor,
    y_flat: torch.Tensor,
    v_k: torch.Tensor,
    device: torch.device,
    bs: int = 2048,
) -> dict:
    student.eval()
    total_tok = x_flat.shape[0]
    g_err, g_ref, g_perp_err, g_perp_ref, stu_sq, tok_rel_sum, cos_sum = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    for s0 in range(0, total_tok, bs):
        xb = x_flat[s0 : s0 + bs].to(device=device, dtype=torch.bfloat16)
        yb = y_flat[s0 : s0 + bs].to(device=device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yh = student(xb)
        yhf, yf = yh.float(), yb.float()

        err_sq = (yhf - yf).pow(2).sum(dim=-1)
        ref_sq = yf.pow(2).sum(dim=-1)
        g_err += float(err_sq.sum().item())
        g_ref += float(ref_sq.sum().item())
        stu_sq += float(yhf.pow(2).sum().item())
        tok_rel_sum += float((err_sq / ref_sq.clamp_min(1e-6)).sum().item())
        cos_sum += float(F.cosine_similarity(yhf, yf, dim=-1).sum().item())

        y_perp = project_perp(yf, v_k)
        yh_perp = project_perp(yhf, v_k)
        g_perp_err += float((yh_perp - y_perp).pow(2).sum().item())
        g_perp_ref += float(y_perp.pow(2).sum().item())
        del xb, yb, yh, yhf, yf, y_perp, yh_perp

    rms_t = math.sqrt(g_ref / (total_tok * x_flat.shape[-1]))
    rms_s = math.sqrt(stu_sq / (total_tok * x_flat.shape[-1]))
    return {
        "rel_mse": g_err / max(g_ref, 1e-12),
        "perp_rel_mse": g_perp_err / max(g_perp_ref, 1e-12),
        "tok_rel_mse": tok_rel_sum / total_tok,
        "cos_sim": cos_sum / total_tok,
        "rms_teacher": rms_t,
        "rms_student": rms_s,
    }


def load_48b_ref(layer_idx: int) -> dict | None:
    if os.path.exists(PHASE2_JSON):
        with open(PHASE2_JSON, "r", encoding="utf-8") as f:
            p2 = json.load(f)
        if "48B" in p2 and "layers" in p2["48B"]:
            lm = p2["48B"]["layers"]
            ref = lm.get(str(layer_idx)) or lm.get(layer_idx)
            if ref is not None:
                return ref
    return FALLBACK_48B_REFS.get(layer_idx)


def run_layer_subspace_check(layer_idx: int, args, device: torch.device) -> dict:
    cache_path = os.path.join(CACHE_DIR, f"canary_L{layer_idx:02d}.pt")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Missing canary cache: {cache_path}")

    t0 = time.time()
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    x_all = cache["X_ffn"]
    y_all = cache["Y_target"]
    N, S, H = x_all.shape

    n_val = max(1, int(round(N * args.val_frac)))
    n_train = N - n_val
    x_tr = x_all[:n_train].reshape(-1, H)
    y_tr = y_all[:n_train].reshape(-1, H)
    x_va = x_all[n_train:].reshape(-1, H)
    y_va = y_all[n_train:].reshape(-1, H)
    t_rms_sl, t_rank = compute_h_health(y_va)

    v_k, explained = fit_train_pca_basis(y_tr, args.pca_k, device)
    print(
        f"\n[L{layer_idx:02d}] 48B Teacher-PCA Residual MSE (k={args.pca_k}, top-k energy={100*explained:.1f}%, "
        f"aux_lambda={args.aux_lambda}, lr={args.lr}, epochs={args.epochs}) | "
        f"train={n_train} seqs, val={n_val} seqs",
        flush=True,
    )

    torch.manual_seed(args.seed)
    student = RoutedDenseStudent(H, args.inter_dim).to(device=device, dtype=torch.float32)
    total_tok = x_tr.shape[0]
    bs = args.batch_tokens
    total_steps = args.epochs * math.ceil(total_tok / bs)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    student.train()
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(total_tok)
        for s0 in range(0, total_tok, bs):
            idx = perm[s0 : s0 + bs]
            xb = x_tr[idx].to(device=device, dtype=torch.bfloat16)
            yb = y_tr[idx].to(device=device, dtype=torch.bfloat16)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yh = student(xb)
            yhf, yf = yh.float(), yb.float()

            y_perp = project_perp(yf, v_k)
            yh_perp = project_perp(yhf, v_k)

            main_rel = per_token_rel_mse(yhf, yf)
            perp_rel = per_token_rel_mse(yh_perp, y_perp)
            loss = main_rel + args.aux_lambda * perp_rel
            if args.cos_weight > 0.0:
                cos_sim = F.cosine_similarity(yhf, yf, dim=-1).mean()
                loss = loss + args.cos_weight * (1.0 - cos_sim)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at L{layer_idx:02d} epoch {ep}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()
            del xb, yb, yh, yhf, yf, y_perp, yh_perp, loss

    tr_m = eval_split_with_perp(student, x_tr, y_tr, v_k, device, bs=bs)
    va_m = eval_split_with_perp(student, x_va, y_va, v_k, device, bs=bs)

    student.eval()
    with torch.no_grad():
        step_s = max(1, x_va.shape[0] // 512)
        x_sl = x_va[::step_s][:512].to(device=device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_sl = student(x_sl).cpu()
        _, s_rank = compute_h_health(y_sl)

    if args.save_weights:
        tag = f"48B_subspace_k{args.pca_k}_lam{str(args.aux_lambda).replace('.', 'p')}"
        out_dir = os.path.join(CAND_DIR, tag)
        os.makedirs(out_dir, exist_ok=True)
        sd_bf16 = {k: v.detach().to(device="cpu", dtype=torch.bfloat16) for k, v in student.state_dict().items()}
        out_st = os.path.join(out_dir, f"student_L{layer_idx:02d}.safetensors")
        save_file(sd_bf16, out_st)
        print(f"  [Saved weights] {out_st}", flush=True)

    alpha_est = va_m["rms_teacher"] / max(va_m["rms_student"], 1e-8)
    alpha_init = max(0.5, min(2.0, alpha_est))
    dt = time.time() - t0

    del student, opt, sched, v_k, cache, x_all, y_all, x_tr, y_tr, x_va, y_va
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "layer": layer_idx,
        "inter_dim": args.inter_dim,
        "pca_k": args.pca_k,
        "top_k_energy_pct": round(100.0 * explained, 2),
        "aux_lambda": args.aux_lambda,
        "epochs": args.epochs,
        "train_rel_mse": round(tr_m["rel_mse"], 5),
        "val_rel_mse": round(va_m["rel_mse"], 5),
        "val_perp_rel_mse": round(va_m["perp_rel_mse"], 5),
        "val_tok_rel_mse": round(va_m["tok_rel_mse"], 5),
        "val_cos_sim": round(va_m["cos_sim"], 4),
        "s_rms": round(va_m["rms_student"], 4),
        "t_rms": round(va_m["rms_teacher"], 4),
        "alpha_init": round(alpha_init, 4),
        "s_eff_rank": round(s_rank, 2),
        "t_eff_rank": round(t_rank, 2),
        "train_s": round(dt, 1),
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Micro-test Teacher-PCA Residual MSE on 48B dense (24576) over cached L32 & L47 canaries."
    )
    parser.add_argument("--layers", type=int, nargs="+", default=[32, 47], help="Canary layers to test (default: 32 47)")
    parser.add_argument("--inter-dim", type=int, default=INTER_DIM_48B, help="Student inter_dim (default: 24576 for 48B)")
    parser.add_argument("--pca-k", type=int, default=8, help="Number of top teacher singular vectors to project out (default: 8)")
    parser.add_argument("--aux-lambda", type=float, default=0.5, help="Weight on orthogonal subspace RelMSE (default: 0.5)")
    parser.add_argument("--cos-weight", type=float, default=0.0, help="Optional extra cosine loss weight (default: 0.0)")
    parser.add_argument("--lr", type=float, default=5e-4, help="AdamW peak LR (default: 5e-4, matches distill_scout.py)")
    parser.add_argument("--weight-decay", type=float, default=0.02, help="AdamW weight decay (default: 0.02)")
    parser.add_argument("--epochs", type=int, default=4, help="Training epochs (default: 4)")
    parser.add_argument("--batch-tokens", type=int, default=2048, help="Batch size in tokens (default: 2048)")
    parser.add_argument("--val-frac", type=float, default=0.125, help="Held-out sequence fraction for val metrics (default: 0.125)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--save-weights", action="store_true", help="Save trained student_Lxx.safetensors for optional Layer-Swap eval")
    parser.add_argument("--out-csv", type=str, default=DEFAULT_OUT_CSV, help="Output CSV path")
    return parser.parse_args()


def main():
    args = parse_args()
    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"=== 48B Teacher-PCA Subspace MSE Micro-Test | Device: {props.name} ({props.total_memory/1e9:.2f} GB) ===")

    rows = [run_layer_subspace_check(l, args, device) for l in args.layers]

    print("\n=== COMPARISON SUMMARY (48B Pure MSE Baseline vs 48B Teacher-PCA Residual MSE) ===")
    hdr = (
        f"{'Layer':>5} | {'Variant':<18} | {'tr_MSE':>7} | {'va_MSE':>7} | {'va_perp':>7} | "
        f"{'tok_MSE':>7} | {'CosSim':>6} | {'H_rms(S/T)':>11} | {'alpha':>6} | {'EffRank(S/T)':>12} | {'Time':>6}"
    )
    print(hdr)
    print("-" * len(hdr))

    for r in rows:
        l = r["layer"]
        ref = load_48b_ref(l)
        if ref is not None:
            tok_m = ref.get("tok_rel_mse_mean", ref.get("tok_rel_mse", float("nan")))
            print(
                f"  L{l:02d} | {'48B MSE puro':<18} | {'(full)':>7} | {ref['rel_mse']:7.4f} | {'--':>7} | "
                f"{tok_m:7.4f} | {ref['cos_sim']:6.4f} | "
                f"{ref['s_rms']:5.2f}/{ref['t_rms']:<5.2f} | {ref['alpha_init']:6.4f} | "
                f"{ref['s_rank']:5.1f}/{ref['t_rank']:<6.1f} | {ref['train_s']:5.1f}s"
            )
        lbl = f"48B PCA k={r['pca_k']} l={r['aux_lambda']}"
        print(
            f"  L{l:02d} | {lbl:<18} | {r['train_rel_mse']:7.4f} | {r['val_rel_mse']:7.4f} | {r['val_perp_rel_mse']:7.4f} | "
            f"{r['val_tok_rel_mse']:7.4f} | {r['val_cos_sim']:6.4f} | "
            f"{r['s_rms']:5.2f}/{r['t_rms']:<5.2f} | {r['alpha_init']:6.4f} | "
            f"{r['s_eff_rank']:5.1f}/{r['t_eff_rank']:<6.1f} | {r['train_s']:5.1f}s"
        )
        print("-" * len(hdr))

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved subspace MSE check CSV -> {args.out_csv}")


if __name__ == "__main__":
    main()
