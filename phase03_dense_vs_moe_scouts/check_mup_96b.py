"""
Micro-Test: muP Width-Scaled Learning Rate Check for 96B (`student_inter_dim=70656`) on L20 & L47.

Purpose:
  Distinguishes whether 96B's RelMSE regression / EffRank collapse vs 48B (24576) in
  `distill_scout.py` was caused by:
    (a) fixed LR=5e-4 without muP width scaling (`width_mult = 70656 / 24576 = 2.875`),
    (b) overfitting on the 65k-token calibration slice (`train_RelMSE` vs `val_RelMSE`), or
    (c) a structural low-rank ceiling of a single dense MLP block approximating 256 Top-8 MoE experts.

Reuses the exact `RoutedDenseStudent` (`up_proj -> relu2 -> down_proj * out_norm`),
`rel_token_mse + 0.25*(1 - cos_sim)` loss, AdamW (`wd=0.02`), cosine schedule, and
cached `teacher_cache/canary_L*.pt` files from `distill_scout.py`.

Outputs:
  - Console comparison table with `48B` and `96B (fixed LR 5e-4)` references from `phase2_metrics.json`
  - `v2_1_prep/scout/mup_96b_check.csv`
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

SCOUT_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(SCOUT_DIR, "teacher_cache")
PHASE2_JSON = os.path.join(SCOUT_DIR, "phase2_metrics.json")
DEFAULT_OUT_CSV = os.path.join(SCOUT_DIR, "mup_96b_check.csv")

BASE_WIDTH_48B = 24576
DEFAULT_INTER_DIM_96B = 70656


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
def eval_split(student: RoutedDenseStudent, x_flat: torch.Tensor, y_flat: torch.Tensor, device: torch.device, bs: int = 2048) -> dict:
    student.eval()
    total_tok = x_flat.shape[0]
    g_err, g_ref, stu_sq, tok_rel_sum, cos_sum = 0.0, 0.0, 0.0, 0.0, 0.0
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
        del xb, yb, yh, yhf, yf

    rms_t = math.sqrt(g_ref / (total_tok * x_flat.shape[-1]))
    rms_s = math.sqrt(stu_sq / (total_tok * x_flat.shape[-1]))
    return {
        "rel_mse": g_err / max(g_ref, 1e-12),
        "tok_rel_mse": tok_rel_sum / total_tok,
        "cos_sim": cos_sum / total_tok,
        "rms_teacher": rms_t,
        "rms_student": rms_s,
    }


def load_phase2_ref(layer_idx: int) -> dict[str, dict | None]:
    refs = {"48B": None, "96B": None}
    if not os.path.exists(PHASE2_JSON):
        return refs
    with open(PHASE2_JSON, "r", encoding="utf-8") as f:
        p2 = json.load(f)
    for prof in ("48B", "96B"):
        if prof in p2 and "layers" in p2[prof]:
            layers_map = p2[prof]["layers"]
            refs[prof] = layers_map.get(str(layer_idx)) or layers_map.get(layer_idx)
    return refs


def run_layer_mup_check(layer_idx: int, args, device: torch.device) -> dict:
    cache_path = os.path.join(CACHE_DIR, f"canary_L{layer_idx:02d}.pt")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Missing canary cache: {cache_path}")

    t0 = time.time()
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    x_all = cache["X_ffn"]  # [N, S, H]
    y_all = cache["Y_target"]
    N, S, H = x_all.shape

    # Sequence-disjoint train / val split (no token overlap)
    n_val = max(1, int(round(N * args.val_frac)))
    n_train = N - n_val
    x_tr = x_all[:n_train].reshape(-1, H)
    y_tr = y_all[:n_train].reshape(-1, H)
    x_va = x_all[n_train:].reshape(-1, H)
    y_va = y_all[n_train:].reshape(-1, H)
    t_rms, t_rank = compute_h_health(y_va)

    width_mult = args.inter_dim / float(BASE_WIDTH_48B)
    lr_in = args.base_lr * args.lr_scale
    lr_scaled = (args.base_lr / width_mult) * args.lr_scale

    torch.manual_seed(args.seed)
    student = RoutedDenseStudent(H, args.inter_dim).to(device=device, dtype=torch.float32)

    if args.mup_mode == "param":
        param_groups = [
            {"params": [student.up_proj.weight, student.out_norm], "lr": lr_in},
            {"params": [student.down_proj.weight], "lr": lr_scaled},
        ]
        lr_desc = f"up/norm={lr_in:.2e}, down={lr_scaled:.2e}"
    else:
        param_groups = [{"params": list(student.parameters()), "lr": lr_scaled}]
        lr_desc = f"global={lr_scaled:.2e}"

    total_tok = x_tr.shape[0]
    bs = args.batch_tokens
    total_steps = args.epochs * math.ceil(total_tok / bs)
    opt = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    print(
        f"\n[L{layer_idx:02d}] 96B muP ({args.mup_mode}, width_mult={width_mult:.3f}, {lr_desc}) | "
        f"train={n_train} seqs ({total_tok:,} tok), val={n_val} seqs ({x_va.shape[0]:,} tok), epochs={args.epochs}",
        flush=True,
    )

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
            tok_rel_mse = ((yhf - yf).pow(2).sum(dim=-1) / yf.pow(2).sum(dim=-1).clamp_min(1e-6)).mean()
            cos_sim = F.cosine_similarity(yhf, yf, dim=-1).mean()
            loss = tok_rel_mse + 0.25 * (1.0 - cos_sim)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at L{layer_idx:02d} epoch {ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()
            del xb, yb, yh, yhf, yf, loss

    tr_m = eval_split(student, x_tr, y_tr, device, bs=bs)
    va_m = eval_split(student, x_va, y_va, device, bs=bs)

    # Measure student EffRank on validation slice
    student.eval()
    with torch.no_grad():
        step_s = max(1, x_va.shape[0] // 512)
        x_sl = x_va[::step_s][:512].to(device=device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_sl = student(x_sl).cpu()
        s_rms_sl, s_rank = compute_h_health(y_sl)

    alpha_est = va_m["rms_teacher"] / max(va_m["rms_student"], 1e-8)
    alpha_init = max(0.5, min(2.0, alpha_est))
    dt = time.time() - t0

    del student, opt, sched, cache, x_all, y_all, x_tr, y_tr, x_va, y_va
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "layer": layer_idx,
        "inter_dim": args.inter_dim,
        "mup_mode": args.mup_mode,
        "width_mult": round(width_mult, 4),
        "lr_in": lr_in,
        "lr_down": lr_scaled,
        "epochs": args.epochs,
        "train_rel_mse": round(tr_m["rel_mse"], 5),
        "val_rel_mse": round(va_m["rel_mse"], 5),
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
        description="Micro-test muP width-scaled LR on 96B (70656) over cached L20 & L47 canaries."
    )
    parser.add_argument("--layers", type=int, nargs="+", default=[20, 47], help="Canary layers to test (default: 20 47)")
    parser.add_argument("--inter-dim", type=int, default=DEFAULT_INTER_DIM_96B, help="Student inter_dim (default: 70656 for 96B)")
    parser.add_argument("--mup-mode", choices=["param", "global"], default="param", help="param: base LR on up/norm & scaled on down_proj; global: scaled LR everywhere")
    parser.add_argument("--base-lr", type=float, default=5e-4, help="Base 48B learning rate (default: 5e-4)")
    parser.add_argument("--lr-scale", type=float, default=1.0, help="Additional multiplier on all LRs (default: 1.0)")
    parser.add_argument("--weight-decay", type=float, default=0.02, help="AdamW weight decay (default: 0.02)")
    parser.add_argument("--epochs", type=int, default=4, help="Training epochs (default: 4, matches distill_scout.py)")
    parser.add_argument("--batch-tokens", type=int, default=2048, help="Batch size in tokens (default: 2048)")
    parser.add_argument("--val-frac", type=float, default=0.125, help="Fraction of sequences held out for val_RelMSE (default: 0.125 = 16/128 seqs)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--out-csv", type=str, default=DEFAULT_OUT_CSV, help="Output CSV path")
    return parser.parse_args()


def main():
    args = parse_args()
    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"=== 96B muP Micro-Test | Device: {props.name} ({props.total_memory/1e9:.2f} GB) ===")

    rows = []
    for l in args.layers:
        r = run_layer_mup_check(l, args, device)
        rows.append(r)

    # Print comparison table alongside 48B and 96B (fixed LR 5e-4) references
    print("\n=== COMPARISON SUMMARY (vs Phase-2 References) ===")
    hdr = (
        f"{'Layer':>5} | {'Variant':<16} | {'tr_RelMSE':>9} | {'va_RelMSE':>9} | "
        f"{'tok_MSE':>8} | {'CosSim':>6} | {'H_rms(S/T)':>11} | {'alpha':>6} | {'EffRank(S/T)':>12} | {'Time':>6}"
    )
    print(hdr)
    print("-" * len(hdr))

    for r in rows:
        l = r["layer"]
        refs = load_phase2_ref(l)
        for tag in ("48B", "96B"):
            ref = refs.get(tag)
            if ref is not None:
                lbl = f"{tag} (LR=5e-4)"
                tok_m = ref.get("tok_rel_mse_mean", ref.get("tok_rel_mse", float("nan")))
                print(
                    f"  L{l:02d} | {lbl:<16} | {'(full)':>9} | {ref['rel_mse']:9.5f} | "
                    f"{tok_m:8.5f} | {ref['cos_sim']:6.4f} | "
                    f"{ref['s_rms']:5.2f}/{ref['t_rms']:<5.2f} | {ref['alpha_init']:6.4f} | "
                    f"{ref['s_rank']:5.1f}/{ref['t_rank']:<6.1f} | {ref['train_s']:5.1f}s"
                )
        lbl_mup = f"96B muP-{r['mup_mode']}"
        print(
            f"  L{l:02d} | {lbl_mup:<16} | {r['train_rel_mse']:9.5f} | {r['val_rel_mse']:9.5f} | "
            f"{r['val_tok_rel_mse']:8.5f} | {r['val_cos_sim']:6.4f} | "
            f"{r['s_rms']:5.2f}/{r['t_rms']:<5.2f} | {r['alpha_init']:6.4f} | "
            f"{r['s_eff_rank']:5.1f}/{r['t_eff_rank']:<6.1f} | {r['train_s']:5.1f}s"
        )
        print("-" * len(hdr))

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved muP check CSV -> {args.out_csv}")


if __name__ == "__main__":
    main()
