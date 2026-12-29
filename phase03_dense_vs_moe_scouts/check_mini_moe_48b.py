"""
Micro-Test: Iso-Parametric Mini-MoE (`inter_total=24576`, 48B equivalent) on L20, L32, L47.

Purpose:
  Tests whether restoring conditional Top-K routing (16-32 experts, iso-parametric with
  48B dense) breaks the dense EffRank collapse (`2.9-3.7` vs teacher `49-191`) and lowers
  `val_RelMSE` & `val_perp_RelMSE` on cached 1.1T teacher canaries (`canary_L{20,32,47}.pt`,
  0 downloads).

ROCm Windows (`gfx1151`) Compatibility:
  - Pure PyTorch per-expert dispatch loop with `F.linear` in BF16 and weighted accumulation
    in FP32 (no Triton kernels, no grouped-GEMM, no `torch.compile`).
  - Matches `distill_scout.py` / `check_subspace_mse_48b.py` 1:1: 2-matrix `relu2` experts
    (`up_proj`, `down_proj`) + `out_norm`, sequence-disjoint train/val split (`112/16` seqs),
    train-only Teacher-PCA basis `V_k` (`k=8`) for leak-free `val_perp_RelMSE`.

Default Iso-Param Configurations (`n_experts * d_exp = 24576`):
  - `E16-T2`: 16 experts, d_exp=1536, top_k=2
  - `E32-T4`: 32 experts, d_exp=768,  top_k=4
  - `E32-T8`: 32 experts, d_exp=768,  top_k=8

Outputs:
  - Console comparison table with 48B dense [full], 48B PCA [val], and 96B muP [val] refs
  - `v2_1_prep/scout/mini_moe_48b_check.csv`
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
SUBSPACE_CSV = os.path.join(SCOUT_DIR, "subspace_mse_48b_check.csv")
MUP_CSV = os.path.join(SCOUT_DIR, "mup_96b_check.csv")
DEFAULT_OUT_CSV = os.path.join(SCOUT_DIR, "mini_moe_48b_check.csv")

CONFIG_SPECS = {
    "E16-T2": (16, 1536, 2),
    "E32-T4": (32, 768, 4),
    "E32-T8": (32, 768, 8),
}


class RoutedDenseStudent(nn.Module):
    def __init__(self, hidden_size: int = 8192, inter_dim: int = 24576):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, inter_dim, bias=False)
        self.down_proj = nn.Linear(inter_dim, hidden_size, bias=False)
        self.out_norm = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor):
        out = self.down_proj(F.relu(self.up_proj(x)).pow(2)) * self.out_norm.to(x.dtype)
        return out, torch.zeros((), device=x.device, dtype=torch.float32), None, None


class MiniMoEBlock(nn.Module):
    """ROCm-safe 2-matrix relu^2 Mini-MoE block iso-parametric with 48B dense (`n_experts * d_exp = 24576`)."""

    def __init__(self, d_model: int, n_experts: int, d_exp: int, top_k: int):
        super().__init__()
        self.d_model = d_model
        self.n_experts = n_experts
        self.d_exp = d_exp
        self.top_k = top_k

        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.up_projs = nn.ModuleList([nn.Linear(d_model, d_exp, bias=False) for _ in range(n_experts)])
        self.down_projs = nn.ModuleList([nn.Linear(d_exp, d_model, bias=False) for _ in range(n_experts)])
        self.out_norm = nn.Parameter(torch.ones(d_model))

    @torch.no_grad()
    def init_router_kmeans(self, x_tr_cpu: torch.Tensor, device: torch.device, n_sample: int = 4096, n_iters: int = 15):
        """Lightweight spherical k-means on train X_ffn tokens so routing starts structured at Epoch 0."""
        n = x_tr_cpu.shape[0]
        step = max(1, n // n_sample)
        pts = F.normalize(x_tr_cpu[::step][:n_sample].to(device=device, dtype=torch.float32), dim=-1)
        perm = torch.randperm(pts.shape[0], device=device)[: self.n_experts]
        centroids = pts[perm].clone()

        for _ in range(n_iters):
            sim = pts @ centroids.T
            assign = sim.argmax(dim=-1)
            new_c = torch.zeros_like(centroids)
            for e in range(self.n_experts):
                mask = assign == e
                if mask.any():
                    new_c[e] = F.normalize(pts[mask].mean(dim=0, keepdim=True), dim=-1).squeeze(0)
                else:
                    new_c[e] = pts[torch.randint(0, pts.shape[0], (1,), device=device).item()]
            centroids = new_c

        self.router.weight.data.copy_(centroids * 0.5)
        del pts, centroids
        torch.cuda.empty_cache()

    def forward(self, x: torch.Tensor):
        # x: [T, D]
        T, D = x.shape
        router_logits = F.linear(x.float(), self.router.weight.float())
        probs = F.softmax(router_logits, dim=-1)  # [T, E] FP32

        top_w, top_i = probs.topk(self.top_k, dim=-1)  # [T, K]
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        # Switch load-balancing loss: E * sum_e(f_e * P_e), ideal ~ 1.0
        p_mean = probs.mean(dim=0)  # [E]
        counts = torch.bincount(top_i.reshape(-1), minlength=self.n_experts).float()
        f_frac = counts / float(top_i.numel())
        lb_loss = float(self.n_experts) * (f_frac * p_mean).sum()

        acc = torch.zeros((T, D), device=x.device, dtype=torch.float32)
        for e in range(self.n_experts):
            tok_idx, k_pos = torch.where(top_i == e)
            if tok_idx.numel() == 0:
                continue
            x_e = x[tok_idx]
            h_e = F.relu(self.up_projs[e](x_e)).pow(2)
            o_e = self.down_projs[e](h_e).float()
            w_e = top_w[tok_idx, k_pos].unsqueeze(-1)
            acc.index_add_(0, tok_idx, o_e * w_e)

        out = acc * self.out_norm.float()
        return out, lb_loss, probs, top_i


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
def eval_model_split(
    model: nn.Module,
    x_flat: torch.Tensor,
    y_flat: torch.Tensor,
    v_k: torch.Tensor,
    device: torch.device,
    bs: int = 2048,
    n_experts: int = 0,
) -> dict:
    model.eval()
    total_tok = x_flat.shape[0]
    g_err, g_ref, g_perp_err, g_perp_ref, stu_sq, tok_rel_sum, cos_sum = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    ent_sum = 0.0
    exp_counts = torch.zeros(n_experts, dtype=torch.long) if n_experts > 0 else None

    for s0 in range(0, total_tok, bs):
        xb = x_flat[s0 : s0 + bs].to(device=device, dtype=torch.bfloat16)
        yb = y_flat[s0 : s0 + bs].to(device=device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yh, _, probs, top_i = model(xb)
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

        if probs is not None and top_i is not None and exp_counts is not None:
            ent = -(probs * (probs + 1e-12).log()).sum(dim=-1) / math.log(n_experts)
            ent_sum += float(ent.sum().item())
            exp_counts += torch.bincount(top_i.reshape(-1).cpu(), minlength=n_experts)

        del xb, yb, yh, yhf, yf, y_perp, yh_perp, probs, top_i

    rms_t = math.sqrt(g_ref / (total_tok * x_flat.shape[-1]))
    rms_s = math.sqrt(stu_sq / (total_tok * x_flat.shape[-1]))
    out = {
        "rel_mse": g_err / max(g_ref, 1e-12),
        "perp_rel_mse": g_perp_err / max(g_perp_ref, 1e-12),
        "tok_rel_mse": tok_rel_sum / total_tok,
        "cos_sim": cos_sum / total_tok,
        "rms_teacher": rms_t,
        "rms_student": rms_s,
        "ent_norm": float("nan"),
        "dead_exp": -1,
        "load_cv": float("nan"),
        "min_load_pct": float("nan"),
        "max_load_pct": float("nan"),
    }
    if exp_counts is not None:
        tot_assign = float(exp_counts.sum().item())
        fracs = exp_counts.float() / max(tot_assign, 1.0)
        out["ent_norm"] = ent_sum / total_tok
        out["dead_exp"] = int((exp_counts == 0).sum().item())
        out["load_cv"] = float(fracs.std(unbiased=False).item() / max(fracs.mean().item(), 1e-12))
        out["min_load_pct"] = float(100.0 * fracs.min().item())
        out["max_load_pct"] = float(100.0 * fracs.max().item())
    return out


def train_and_eval_one(
    layer_idx: int,
    cfg_name: str,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    v_k: torch.Tensor,
    t_rank: float,
    args,
    device: torch.device,
) -> dict:
    t0 = time.time()
    H = x_tr.shape[-1]
    torch.manual_seed(args.seed)

    if cfg_name == "Dense-48B":
        n_exp, d_exp, top_k = 0, 24576, 0
        model = RoutedDenseStudent(H, 24576).to(device=device, dtype=torch.float32)
    else:
        n_exp, d_exp, top_k = CONFIG_SPECS[cfg_name]
        model = MiniMoEBlock(H, n_exp, d_exp, top_k).to(device=device, dtype=torch.float32)
        if args.router_init == "kmeans":
            model.init_router_kmeans(x_tr, device)

    total_tok = x_tr.shape[0]
    bs = args.batch_tokens
    total_steps = args.epochs * math.ceil(total_tok / bs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    model.train()
    last_lb = 0.0
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(total_tok)
        lb_sum, nb = 0.0, 0
        for s0 in range(0, total_tok, bs):
            idx = perm[s0 : s0 + bs]
            xb = x_tr[idx].to(device=device, dtype=torch.bfloat16)
            yb = y_tr[idx].to(device=device, dtype=torch.bfloat16)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                yh, lb_loss, _, _ = model(xb)
            yhf, yf = yh.float(), yb.float()

            main_rel = per_token_rel_mse(yhf, yf)
            loss = main_rel + (args.lb_coef * lb_loss if n_exp > 0 else 0.0)
            if args.aux_lambda > 0.0:
                loss = loss + args.aux_lambda * per_token_rel_mse(project_perp(yhf, v_k), project_perp(yf, v_k))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in L{layer_idx:02d} {cfg_name} epoch {ep}")

            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                raise RuntimeError(f"Non-finite grad_norm in L{layer_idx:02d} {cfg_name} epoch {ep}")
            opt.step()
            sched.step()
            lb_sum += float(lb_loss.detach().item())
            nb += 1
            del xb, yb, yh, yhf, yf, lb_loss, loss
        last_lb = lb_sum / max(nb, 1)

    tr_m = eval_model_split(model, x_tr, y_tr, v_k, device, bs=bs, n_experts=0)
    va_m = eval_model_split(model, x_va, y_va, v_k, device, bs=bs, n_experts=n_exp)

    # Measure student EffRank on validation slice
    model.eval()
    with torch.no_grad():
        step_s = max(1, x_va.shape[0] // 512)
        x_sl = x_va[::step_s][:512].to(device=device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_sl, _, _, _ = model(x_sl)
        _, s_rank = compute_h_health(y_sl.cpu())

    alpha_est = va_m["rms_teacher"] / max(va_m["rms_student"], 1e-8)
    alpha_init = max(0.5, min(2.0, alpha_est))
    dt = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated(device) / 1e9

    print(
        f"  [L{layer_idx:02d} | {cfg_name:9s}] tr_MSE={tr_m['rel_mse']:.4f} | va_MSE={va_m['rel_mse']:.4f} | "
        f"va_perp={va_m['perp_rel_mse']:.4f} | Cos={va_m['cos_sim']:.4f} | "
        f"EffRank={s_rank:.1f}/{t_rank:.1f} | ent={va_m['ent_norm']:.3f} dead={va_m['dead_exp']} "
        f"cv={va_m['load_cv']:.2f} load=[{va_m['min_load_pct']:.1f}%,{va_m['max_load_pct']:.1f}%] | "
        f"lb={last_lb:.3f} | {dt:.1f}s | vram={peak_vram:.1f}GB",
        flush=True,
    )

    del model, opt, sched
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "layer": layer_idx,
        "config": cfg_name,
        "n_experts": n_exp,
        "d_exp": d_exp,
        "top_k": top_k,
        "router_init": args.router_init if n_exp > 0 else "none",
        "epochs": args.epochs,
        "lb_coef": args.lb_coef,
        "aux_lambda": args.aux_lambda,
        "tr_rel_mse": round(tr_m["rel_mse"], 5),
        "va_rel_mse": round(va_m["rel_mse"], 5),
        "va_perp_rel_mse": round(va_m["perp_rel_mse"], 5),
        "va_tok_rel_mse": round(va_m["tok_rel_mse"], 5),
        "cos_sim": round(va_m["cos_sim"], 4),
        "s_rms": round(va_m["rms_student"], 4),
        "t_rms": round(va_m["rms_teacher"], 4),
        "alpha_init": round(alpha_init, 4),
        "s_eff_rank": round(s_rank, 2),
        "t_eff_rank": round(t_rank, 2),
        "ent_norm": round(va_m["ent_norm"], 4) if math.isfinite(va_m["ent_norm"]) else "",
        "dead_exp": va_m["dead_exp"] if n_exp > 0 else "",
        "load_cv": round(va_m["load_cv"], 4) if math.isfinite(va_m["load_cv"]) else "",
        "min_load_pct": round(va_m["min_load_pct"], 2) if math.isfinite(va_m["min_load_pct"]) else "",
        "max_load_pct": round(va_m["max_load_pct"], 2) if math.isfinite(va_m["max_load_pct"]) else "",
        "train_s": round(dt, 1),
    }


def load_prior_references() -> dict:
    refs = {"dense48": {}, "pca48": {}, "mup96": {}}
    if os.path.exists(PHASE2_JSON):
        with open(PHASE2_JSON, "r", encoding="utf-8") as f:
            p2 = json.load(f)
        for l_str, d in p2.get("48B", {}).get("layers", {}).items():
            refs["dense48"][int(l_str)] = d
    if os.path.exists(SUBSPACE_CSV):
        with open(SUBSPACE_CSV, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                refs["pca48"][int(r["layer"])] = r
    if os.path.exists(MUP_CSV):
        with open(MUP_CSV, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                refs["mup96"][int(r["layer"])] = r
    return refs


def parse_args():
    parser = argparse.ArgumentParser(
        description="Iso-parametric Mini-MoE (inter_total=24576, 48B) micro-test on cached teacher canaries."
    )
    parser.add_argument("--layers", type=int, nargs="+", default=[20, 32, 47], help="Canary layers (default: 20 32 47)")
    parser.add_argument(
        "--configs",
        type=str,
        nargs="+",
        default=["E16-T2", "E32-T4", "E32-T8"],
        choices=list(CONFIG_SPECS.keys()),
        help="Mini-MoE configs to run (default: E16-T2 E32-T4 E32-T8)",
    )
    parser.add_argument("--router-init", choices=["random", "kmeans"], default="random", help="Router init (default: random)")
    parser.add_argument("--epochs", type=int, default=4, help="Training epochs (default: 4)")
    parser.add_argument("--lr", type=float, default=5e-4, help="AdamW peak LR (default: 5e-4)")
    parser.add_argument("--weight-decay", type=float, default=0.02, help="AdamW weight decay (default: 0.02)")
    parser.add_argument("--lb-coef", type=float, default=0.01, help="Switch load-balancing loss coef (default: 0.01)")
    parser.add_argument("--aux-lambda", type=float, default=0.0, help="Optional Teacher-PCA orthogonal loss weight (default: 0.0)")
    parser.add_argument("--pca-k", type=int, default=8, help="Top-k train teacher singular vectors for va_perp_RelMSE (default: 8)")
    parser.add_argument("--batch-tokens", type=int, default=2048, help="Batch size in tokens (default: 2048)")
    parser.add_argument("--val-frac", type=float, default=0.125, help="Sequence-disjoint val fraction (default: 0.125)")
    parser.add_argument("--include-dense-baseline", action="store_true", help="Also retrain Dense-48B on the same split")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--out-csv", type=str, default=DEFAULT_OUT_CSV, help="Output CSV path")
    return parser.parse_args()


def main():
    args = parse_args()
    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"=== Iso-Param 48B Mini-MoE Micro-Test | Device: {props.name} ({props.total_memory/1e9:.2f} GB) ===")

    cfgs = list(args.configs)
    if args.include_dense_baseline:
        cfgs = ["Dense-48B"] + cfgs

    all_rows = []
    for l in args.layers:
        cp = os.path.join(CACHE_DIR, f"canary_L{l:02d}.pt")
        if not os.path.exists(cp):
            raise FileNotFoundError(f"Missing canary cache: {cp}")

        cache = torch.load(cp, map_location="cpu", weights_only=True)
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

        print(f"\n--- Canary L{l:02d} (train={n_train} seqs, val={n_val} seqs, T_EffRank_val={t_rank:.1f}) ---", flush=True)
        for cfg_name in cfgs:
            torch.cuda.reset_peak_memory_stats(device)
            row = train_and_eval_one(l, cfg_name, x_tr, y_tr, x_va, y_va, v_k, t_rank, args, device)
            all_rows.append(row)

        del cache, x_all, y_all, x_tr, y_tr, x_va, y_va, v_k
        gc.collect()
        torch.cuda.empty_cache()

    # Print consolidated comparison table with prior dense/PCA/muP references
    refs = load_prior_references()
    print("\n=== CONSOLIDATED COMPARISON (Mini-MoE [val] vs Prior Dense/PCA/muP References) ===")
    hdr = (
        f"{'Layer':>5} | {'Variant (Split)':<21} | {'tr_MSE':>7} | {'va_MSE':>7} | {'va_perp':>7} | "
        f"{'CosSim':>6} | {'alpha':>6} | {'EffRank(S/T)':>12} | {'Router(ent/dead/cv/min-max%)':<28} | {'Time':>5}"
    )
    print(hdr)
    print("-" * len(hdr))

    for l in args.layers:
        if l in refs["dense48"]:
            d = refs["dense48"][l]
            print(
                f"  L{l:02d} | {'48B Dense [full]':<21} | {'(full)':>7} | {d['rel_mse']:7.4f} | {'--':>7} | "
                f"{d['cos_sim']:6.4f} | {d['alpha_init']:6.4f} | {d['s_rank']:5.1f}/{d['t_rank']:<6.1f} | "
                f"{'--':<28} | {d['train_s']:4.0f}s"
            )
        if l in refs["pca48"]:
            p = refs["pca48"][l]
            print(
                f"  L{l:02d} | {'48B PCA k=8 [val]':<21} | {float(p['train_rel_mse']):7.4f} | {float(p['val_rel_mse']):7.4f} | "
                f"{float(p['val_perp_rel_mse']):7.4f} | {float(p['val_cos_sim']):6.4f} | {float(p['alpha_init']):6.4f} | "
                f"{float(p['s_eff_rank']):5.1f}/{float(p['t_eff_rank']):<6.1f} | {'--':<28} | {float(p['train_s']):4.0f}s"
            )
        if l in refs["mup96"]:
            m = refs["mup96"][l]
            print(
                f"  L{l:02d} | {'96B muP [val]':<21} | {float(m['train_rel_mse']):7.4f} | {float(m['val_rel_mse']):7.4f} | "
                f"{'--':>7} | {float(m['val_cos_sim']):6.4f} | {float(m['alpha_init']):6.4f} | "
                f"{float(m['s_eff_rank']):5.1f}/{float(m['t_eff_rank']):<6.1f} | {'--':<28} | {float(m['train_s']):4.0f}s"
            )
        for r in [x for x in all_rows if x["layer"] == l]:
            lbl = f"{r['config']} [val]"
            rinfo = (
                f"{r['ent_norm']:.2f} / {r['dead_exp']} / {r['load_cv']:.2f} / {r['min_load_pct']:.1f}-{r['max_load_pct']:.1f}%"
                if r["n_experts"] > 0
                else "--"
            )
            print(
                f"  L{l:02d} | {lbl:<21} | {r['tr_rel_mse']:7.4f} | {r['va_rel_mse']:7.4f} | {r['va_perp_rel_mse']:7.4f} | "
                f"{r['cos_sim']:6.4f} | {r['alpha_init']:6.4f} | {r['s_eff_rank']:5.1f}/{r['t_eff_rank']:<6.1f} | "
                f"{rinfo:<28} | {r['train_s']:4.0f}s"
            )
        print("-" * len(hdr))

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nSaved Mini-MoE check CSV -> {args.out_csv}")


if __name__ == "__main__":
    main()
