"""
Snowball Drift Curve Diagnostic (`measure_drift_curve.py`) for Ergo-48B-Dense-v2.1.

Purpose:
  Compares `ergo-48b-dense-v2.1` hidden activations (`X_ffn` entering the routed FFN
  and `Y_ffn` exiting `mlp.routed_dense`) against the intact 1.1T teacher ground-truth
  cached in `v2_1_prep/scout/teacher_cache/canary_L*.pt` across the 6 canary layers
  (`[2, 20, 32, 47, 53, 63]`) on the exact same `(128, 512)` calibration tokens.

Memory-Safe Design (128 GB Unified Memory):
  Loads ONE `canary_Lxx.pt` file (~2 GiB) at a time on CPU, runs `ergo-48b-dense-v2.1`
  in BF16 (`eval()`, `torch.no_grad()`) with early-stop right after `layers[L].mlp.routed_dense`,
  computes streaming metrics per micro-batch (`--batch-size`), and immediately frees the
  cache before moving to the next canary. Total runtime ~2-3 min, peak extra RAM ~2 GiB.

Outputs:
  - Console summary table ordered L02 -> L63 for both `X_ffn` (input drift) and `Y_ffn` (output drift)
  - `v2_1_prep/scout/v2_1_drift_curve.csv`
"""

import argparse
import csv
import gc
import math
import os
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

SCOUT_DIR = os.path.dirname(os.path.abspath(__file__))
V2_1_PREP_DIR = os.path.dirname(SCOUT_DIR)
WORKSPACE_DIR = os.path.dirname(V2_1_PREP_DIR)

DEFAULT_MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-48b-dense-v2.1")
DEFAULT_CALIB_TOKENS = os.path.join(V2_1_PREP_DIR, "calib_tokens.pt")
DEFAULT_CACHE_DIR = os.path.join(SCOUT_DIR, "teacher_cache")
DEFAULT_OUT_CSV = os.path.join(SCOUT_DIR, "v2_1_drift_curve.csv")
DEFAULT_L45_L47_CSV = os.path.join(SCOUT_DIR, "v2_1_l45_l47_check.csv")
DEFAULT_CANARIES = "2,20,32,47,53,63"


class _StopAfterCanary(Exception):
    """Internal control-flow exception to halt forward immediately after target canary layer."""


class StreamingDriftAccumulator:
    """Exact streaming accumulator for CosSim, global_RelMSE, tok_RelMSE (med/p99), and RMS ratio."""

    def __init__(self, eps: float = 1e-6):
        self.eps = eps
        self.g_err_sq = 0.0
        self.g_ref_sq = 0.0
        self.g_stu_sq = 0.0
        self.cos_sum = 0.0
        self.n_tokens = 0
        self.hidden_dim = 0
        self.tok_rel_chunks: list[torch.Tensor] = []

    @torch.no_grad()
    def update(self, stu_bf16: torch.Tensor, ref_bf16: torch.Tensor):
        s_f = stu_bf16.reshape(-1, stu_bf16.shape[-1]).float()
        r_f = ref_bf16.reshape(-1, ref_bf16.shape[-1]).float()
        self.hidden_dim = s_f.shape[-1]

        err_sq = (s_f - r_f).pow(2).sum(dim=-1)
        ref_sq = r_f.pow(2).sum(dim=-1)
        stu_sq = s_f.pow(2).sum(dim=-1)

        self.g_err_sq += float(err_sq.sum().item())
        self.g_ref_sq += float(ref_sq.sum().item())
        self.g_stu_sq += float(stu_sq.sum().item())
        self.cos_sum += float(F.cosine_similarity(s_f, r_f, dim=-1).sum().item())
        self.n_tokens += int(s_f.shape[0])
        self.tok_rel_chunks.append((err_sq / ref_sq.clamp_min(self.eps)).cpu())

    def summarize(self) -> dict:
        all_tok = torch.cat(self.tok_rel_chunks, dim=0)
        denom = max(self.n_tokens * self.hidden_dim, 1)
        rms_ref = math.sqrt(self.g_ref_sq / denom)
        rms_stu = math.sqrt(self.g_stu_sq / denom)
        return {
            "cos_sim": self.cos_sum / max(self.n_tokens, 1),
            "global_rel_mse": self.g_err_sq / max(self.g_ref_sq, 1e-12),
            "tok_rel_mse_med": float(all_tok.median().item()),
            "tok_rel_mse_p99": float(torch.quantile(all_tok, 0.99).item()),
            "rms_student": rms_stu,
            "rms_teacher": rms_ref,
            "rms_ratio_s_over_t": rms_stu / max(rms_ref, 1e-12),
        }


@torch.no_grad()
def measure_single_canary(
    model,
    tokens: torch.Tensor,
    layer_idx: int,
    cache_path: str,
    device: torch.device,
    batch_size: int,
) -> tuple[dict, dict, float]:
    t0 = time.time()
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    x_ref_all = cache["X_ffn"]
    y_ref_all = cache["Y_target"]
    N = min(tokens.shape[0], x_ref_all.shape[0])

    mlp = model.model.layers[layer_idx].mlp
    scale = float(getattr(mlp, "routed_scaling_factor", 1.0))
    captured = {}

    def _hook(_mod, inp, out):
        captured["x"] = inp[0].detach()
        captured["y"] = (out.detach() * scale) if scale != 1.0 else out.detach()
        raise _StopAfterCanary()

    handle = mlp.routed_dense.register_forward_hook(_hook)
    x_acc = StreamingDriftAccumulator()
    y_acc = StreamingDriftAccumulator()

    try:
        for b0 in range(0, N, batch_size):
            b1 = min(b0 + batch_size, N)
            inp_ids = tokens[b0:b1].to(device)
            captured.clear()
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    model.model(input_ids=inp_ids, use_cache=False)
            except _StopAfterCanary:
                pass

            if "x" not in captured or "y" not in captured:
                raise RuntimeError(f"Hook failed to capture routed_dense I/O at L{layer_idx:02d}")

            x_ref_b = x_ref_all[b0:b1].to(device=device, dtype=torch.bfloat16)
            y_ref_b = y_ref_all[b0:b1].to(device=device, dtype=torch.bfloat16)
            x_acc.update(captured["x"], x_ref_b)
            y_acc.update(captured["y"], y_ref_b)
            del inp_ids, x_ref_b, y_ref_b
            captured.clear()
    finally:
        handle.remove()
        del cache, x_ref_all, y_ref_all, captured
        gc.collect()
        torch.cuda.empty_cache()

    return x_acc.summarize(), y_acc.summarize(), time.time() - t0


class StreamingSubmoduleAccumulator:
    """Streaming accumulator for input/output RMS, max_abs, ||out||/||in|| ratio, and NaN/Inf."""

    def __init__(self):
        self.in_sq = 0.0
        self.out_sq = 0.0
        self.in_max = 0.0
        self.out_max = 0.0
        self.in_nan = 0
        self.in_inf = 0
        self.out_nan = 0
        self.out_inf = 0
        self.n_elems = 0

    @torch.no_grad()
    def update(self, x_in: torch.Tensor, y_out: torch.Tensor):
        xf = x_in.detach().float()
        yf = y_out.detach().float()
        in_nan = int(torch.isnan(xf).sum().item())
        in_inf = int(torch.isinf(xf).sum().item())
        out_nan = int(torch.isnan(yf).sum().item())
        out_inf = int(torch.isinf(yf).sum().item())
        self.in_nan += in_nan
        self.in_inf += in_inf
        self.out_nan += out_nan
        self.out_inf += out_inf
        if in_nan == 0 and in_inf == 0:
            self.in_sq += float(xf.pow(2).sum().item())
            self.in_max = max(self.in_max, float(xf.abs().max().item()))
        if out_nan == 0 and out_inf == 0:
            self.out_sq += float(yf.pow(2).sum().item())
            self.out_max = max(self.out_max, float(yf.abs().max().item()))
        self.n_elems += int(xf.numel())

    def summarize(self) -> dict:
        n = max(self.n_elems, 1)
        in_rms = math.sqrt(self.in_sq / n)
        out_rms = math.sqrt(self.out_sq / n)
        ratio = math.sqrt(self.out_sq) / max(math.sqrt(self.in_sq), 1e-12)
        return {
            "in_rms": in_rms,
            "out_rms": out_rms,
            "in_max_abs": self.in_max,
            "out_max_abs": self.out_max,
            "io_ratio": ratio,
            "in_nan": self.in_nan,
            "in_inf": self.in_inf,
            "out_nan": self.out_nan,
            "out_inf": self.out_inf,
        }


@torch.no_grad()
def run_inspect_l45_l47(model, tokens: torch.Tensor, device: torch.device, batch_size: int, out_csv: str):
    """
    Hook `self_attn` and full `mlp` separately on L45, L46, L47 (no teacher cache),
    stopping forward immediately upon exiting L47 `mlp`.
    """
    t0 = time.time()
    target_layers = [45, 46, 47]
    accs: dict[tuple[int, str], StreamingSubmoduleAccumulator] = {}
    handles = []

    for l in target_layers:
        layer = model.model.layers[l]
        accs[(l, "attn")] = StreamingSubmoduleAccumulator()
        accs[(l, "mlp")] = StreamingSubmoduleAccumulator()

        def _make_attn_hook(acc):
            def _h(_mod, inp, kwargs, out):
                x_in = inp[0] if len(inp) > 0 else kwargs["hidden_states"]
                y_out = out[0] if isinstance(out, tuple) else out
                acc.update(x_in, y_out)
            return _h

        def _make_mlp_hook(acc, stop_after: bool):
            def _h(_mod, inp, out):
                x_in = inp[0]
                acc.update(x_in, out)
                if stop_after:
                    raise _StopAfterCanary()
            return _h

        handles.append(layer.self_attn.register_forward_hook(_make_attn_hook(accs[(l, "attn")]), with_kwargs=True))
        handles.append(layer.mlp.register_forward_hook(_make_mlp_hook(accs[(l, "mlp")], stop_after=(l == 47))))

    N = tokens.shape[0]
    try:
        for b0 in range(0, N, batch_size):
            b1 = min(b0 + batch_size, N)
            inp_ids = tokens[b0:b1].to(device)
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    model.model(input_ids=inp_ids, use_cache=False)
            except _StopAfterCanary:
                pass
            del inp_ids
    finally:
        for h in handles:
            h.remove()
        torch.cuda.empty_cache()

    hdr = (
        f"{'Module':>9} | {'in_RMS':>8} {'out_RMS':>8} | {'in_max':>8} {'out_max':>8} | "
        f"{'||out||/||in||':>14} | {'NaN/Inf (in|out)':>16}"
    )
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for l in target_layers:
        for sub in ("attn", "mlp"):
            s = accs[(l, sub)].summarize()
            label = f"L{l:02d} {sub}"
            ni = f"{s['in_nan']}/{s['in_inf']} | {s['out_nan']}/{s['out_inf']}"
            print(
                f"{label:>9} | {s['in_rms']:8.4f} {s['out_rms']:8.4f} | "
                f"{s['in_max_abs']:8.2f} {s['out_max_abs']:8.2f} | "
                f"{s['io_ratio']:14.4f} | {ni:>16}",
                flush=True,
            )
            rows.append(
                {
                    "layer": l,
                    "submodule": sub,
                    "in_rms": round(s["in_rms"], 6),
                    "out_rms": round(s["out_rms"], 6),
                    "in_max_abs": round(s["in_max_abs"], 4),
                    "out_max_abs": round(s["out_max_abs"], 4),
                    "io_ratio": round(s["io_ratio"], 6),
                    "in_nan": s["in_nan"],
                    "in_inf": s["in_inf"],
                    "out_nan": s["out_nan"],
                    "out_inf": s["out_inf"],
                }
            )

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved L45-L47 submodule check -> {out_csv} (elapsed: {time.time() - t0:.1f}s)")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Measure snowball activation drift of Ergo-48B-Dense-v2.1 vs 1.1T teacher canary cache."
    )
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR, help="Path to assembled dense model")
    parser.add_argument("--calib-tokens", type=str, default=DEFAULT_CALIB_TOKENS, help="Path to calib_tokens.pt")
    parser.add_argument("--cache-dir", type=str, default=DEFAULT_CACHE_DIR, help="Directory with canary_L*.pt files")
    parser.add_argument("--canary-layers", type=str, default=DEFAULT_CANARIES, help="Comma-separated canary layer indices")
    parser.add_argument("--calib-seqs", type=int, default=128, help="Number of calibration sequences (must match teacher cache)")
    parser.add_argument("--batch-size", type=int, default=8, help="Micro-batch size for GPU forward pass (default: 8)")
    parser.add_argument("--out-csv", type=str, default=DEFAULT_OUT_CSV, help="Output CSV path")
    parser.add_argument(
        "--inspect-l45-l47",
        action="store_true",
        help="Diagnostic mode (no teacher cache): hook self_attn and mlp on L45-L47 and save v2_1_l45_l47_check.csv",
    )
    parser.add_argument("--l45-l47-csv", type=str, default=DEFAULT_L45_L47_CSV, help="Output CSV for --inspect-l45-l47")
    return parser.parse_args()


def main():
    args = parse_args()
    canaries = sorted(int(x.strip()) for x in args.canary_layers.split(",") if x.strip())

    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    mode_tag = "L45-L47 Submodule Check" if args.inspect_l45_l47 else "Snowball Drift Curve"
    print(f"=== {mode_tag} | Device: {props.name} ({props.total_memory/1e9:.2f} GB) ===")

    if not args.inspect_l45_l47:
        for l in canaries:
            cp = os.path.join(args.cache_dir, f"canary_L{l:02d}.pt")
            if not os.path.exists(cp):
                raise FileNotFoundError(f"Missing teacher canary cache: {cp}")

    tokens = torch.load(args.calib_tokens, map_location="cpu", weights_only=True).long()[: args.calib_seqs]
    print(f"Loaded calib_tokens slice: {tuple(tokens.shape)} | batch_size={args.batch_size}")

    t_load = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        trust_remote_code=True,
    )
    model.eval()
    model.config.use_cache = False
    print(f"Loaded {args.model_dir} in {time.time()-t_load:.1f}s | VRAM: {torch.cuda.memory_allocated(device)/1e9:.2f} GB\n")

    if args.inspect_l45_l47:
        run_inspect_l45_l47(model, tokens, device, args.batch_size, args.l45_l47_csv)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return

    rows = []
    hdr = (
        f"{'Layer':>5} | {'X Cos':>7} {'X gMSE':>8} {'X med':>7} {'X p99':>7} {'X S/T':>6} | "
        f"{'Y Cos':>7} {'Y gMSE':>8} {'Y med':>7} {'Y p99':>7} {'Y S/T':>6} | {'Time':>5}"
    )
    print(hdr)
    print("-" * len(hdr))

    for l in canaries:
        cp = os.path.join(args.cache_dir, f"canary_L{l:02d}.pt")
        xm, ym, dt = measure_single_canary(model, tokens, l, cp, device, args.batch_size)
        print(
            f"  L{l:02d} | {xm['cos_sim']:7.4f} {xm['global_rel_mse']:8.4f} {xm['tok_rel_mse_med']:7.4f} "
            f"{xm['tok_rel_mse_p99']:7.3f} {xm['rms_ratio_s_over_t']:6.3f} | "
            f"{ym['cos_sim']:7.4f} {ym['global_rel_mse']:8.4f} {ym['tok_rel_mse_med']:7.4f} "
            f"{ym['tok_rel_mse_p99']:7.3f} {ym['rms_ratio_s_over_t']:6.3f} | {dt:4.1f}s",
            flush=True,
        )
        rows.append(
            {
                "layer": l,
                "x_cos_sim": round(xm["cos_sim"], 6),
                "x_global_rel_mse": round(xm["global_rel_mse"], 6),
                "x_tok_rel_mse_med": round(xm["tok_rel_mse_med"], 6),
                "x_tok_rel_mse_p99": round(xm["tok_rel_mse_p99"], 6),
                "x_rms_student": round(xm["rms_student"], 6),
                "x_rms_teacher": round(xm["rms_teacher"], 6),
                "x_rms_ratio_s_over_t": round(xm["rms_ratio_s_over_t"], 6),
                "y_cos_sim": round(ym["cos_sim"], 6),
                "y_global_rel_mse": round(ym["global_rel_mse"], 6),
                "y_tok_rel_mse_med": round(ym["tok_rel_mse_med"], 6),
                "y_tok_rel_mse_p99": round(ym["tok_rel_mse_p99"], 6),
                "y_rms_student": round(ym["rms_student"], 6),
                "y_rms_teacher": round(ym["rms_teacher"], 6),
                "y_rms_ratio_s_over_t": round(ym["rms_ratio_s_over_t"], 6),
                "elapsed_s": round(dt, 2),
            }
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nSaved drift curve CSV -> {args.out_csv}")
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
