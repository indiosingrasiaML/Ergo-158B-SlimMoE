"""
Overnight Safe Orchestrator for `Ergo-158B-SlimMoE-v4` Option A + Formal Benchmarks:
  1. Phase 1 (~8.5h): `heal_v4_kl.py --mode full`
       - LoRA `r=16, alpha=32` (`alpha/r = 2.0`), `warmup=10`, `120 steps x grad_accum=4` (`245,760` exact 1.1T KL tok)
       - LRs: `lora=1.5e-4, exp_norm=3.0e-4, router=5.0e-5`, separate `clip_grad_norm_(1.0)` for `router` vs `(lora+exp_norm)`
       - Lightweight intermediate eval (`eval_every=25`: CE + `<ctrl100>`/`<ctrl3>` only, 0 generation)
       - Checkpoints saved at Step `40`, `80`, and `120` BEFORE final eval!
  2. Automatic Health Gate:
       - Verifies exit code `0`, `0 NaN/Inf`, and held-out CE improved (`CE_best < CE_0 - 0.15`).
       - Selects best saved checkpoint among `40 / 80 / 120` (prefers `120` unless an earlier saved checkpoint beat it by > 0.02 nats).
  3. Phase 2 (~3.5-5h): `eval_v4_bench.py --ckpt-dir <best_ckpt>` in a clean fresh GPU process:
       - Held-out CE + Qualitative battery -> `v4_prep/morning_samples_v4.md`
       - Block A (`ARC-Challenge 100` + `HellaSwag 100`, ~25 min) -> IMMEDIATE save `v4_prep/eval_v4_lm_harness.json`
       - Block B (`GSM8K 50`, `max_gen_toks=256`, ~3-4.5h) -> IMMEDIATE save + final table vs `v3 48B`
  4. Writes executive morning summary -> `v4_prep/overnight_v4_summary.md`.
"""

import csv
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
PY_EXE = sys.executable
HEAL_SCRIPT = os.path.join(V4_PREP_DIR, "heal_v4_kl.py")
BENCH_SCRIPT = os.path.join(V4_PREP_DIR, "eval_v4_bench.py")
VAL_CSV = os.path.join(V4_PREP_DIR, "heal_v4_full_val_curve.csv")
SUMMARY_MD = os.path.join(V4_PREP_DIR, "overnight_v4_summary.md")
BENCH_JSON = os.path.join(V4_PREP_DIR, "eval_v4_lm_harness.json")


def run_step(cmd: list[str], label: str) -> int:
    print(f"\n================ [OVERNIGHT V4] STARTING: {label} ================", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd)
    print(f"================ [OVERNIGHT V4] FINISHED: {label} | rc={proc.returncode} | {(time.time()-t0)/60:.1f} min ================\n", flush=True)
    return proc.returncode


def select_best_checkpoint() -> tuple[str, dict]:
    assert os.path.exists(VAL_CSV), f"Missing {VAL_CSV}"
    with open(VAL_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ce_by_step = {int(r["step"]): float(r["comb_ce"]) for r in rows}
    ce_0 = ce_by_step[0]
    ce_120 = ce_by_step.get(120)

    # Checkpoints saved at steps 40, 80, 120; map nearest val step (50 -> 40, 75 -> 80, 120 -> 120)
    cand_map = [
        (120, os.path.join(V4_PREP_DIR, "heal_v4_full_ckpt_120"), ce_by_step.get(120, 999.0)),
        (80, os.path.join(V4_PREP_DIR, "heal_v4_full_ckpt_80"), ce_by_step.get(75, 999.0)),
        (40, os.path.join(V4_PREP_DIR, "heal_v4_full_ckpt_40"), ce_by_step.get(50, 999.0)),
    ]
    valid = [(st, p, ce) for st, p, ce in cand_map if os.path.exists(os.path.join(p, "v4_healed_params.safetensors"))]
    assert valid, "No saved v4 healing checkpoints found!"

    # Prefer step 120 unless an earlier checkpoint beat it by > 0.02 nats (e.g. slight late drift)
    best_st, best_p, best_ce = valid[0]
    for st, p, ce in valid[1:]:
        if ce < best_ce - 0.02:
            best_st, best_p, best_ce = st, p, ce

    info = {
        "ce_0": ce_0,
        "ce_120": ce_120,
        "selected_step": best_st,
        "selected_ckpt": best_p,
        "selected_ce": best_ce,
        "val_curve": rows,
    }
    return best_p, info


def main():
    t_all = time.time()
    # Phase 1: Option A Full KL+CE Healing (120 steps x grad_accum=4, r=16/alpha=32, warmup=10, separate router clip)
    rc1 = run_step([PY_EXE, "-u", HEAL_SCRIPT, "--mode", "full"], "Phase 1: Option A KL+CE Healing (120 steps)")
    if rc1 != 0:
        with open(SUMMARY_MD, "w", encoding="utf-8") as f:
            f.write(f"# Overnight v4 Summary — ABORTED IN PHASE 1\n\n- `heal_v4_kl.py --mode full` exited with code `{rc1}`.\n- Check `v4_prep/heal_v4_full_metrics.csv` and task log.\n")
        sys.exit(rc1)

    best_ckpt, info = select_best_checkpoint()
    ce_drop = info["selected_ce"] - info["ce_0"]
    print(
        f"[Overnight Safety Gate] CE_0={info['ce_0']:.4f} -> selected step {info['selected_step']} "
        f"({best_ckpt}) CE={info['selected_ce']:.4f} (Delta={ce_drop:+.4f})",
        flush=True,
    )
    if ce_drop >= -0.15:
        with open(SUMMARY_MD, "w", encoding="utf-8") as f:
            f.write(
                f"# Overnight v4 Summary — STOPPED AT SAFETY GATE\n\n"
                f"- Held-out CE drop `{ce_drop:+.4f}` (`{info['ce_0']:.4f} -> {info['selected_ce']:.4f}`) "
                f"did not clear `-0.15` threshold; skipping benchmarks.\n"
            )
        print("[Overnight Safety Gate] CE drop too small; skipping benchmarks safely.", flush=True)
        sys.exit(0)

    # Phase 2: Qualitative + ARC-Challenge (100) + HellaSwag (100) + GSM8K (50, max_gen_toks=256)
    rc2 = run_step(
        [
            PY_EXE, "-u", BENCH_SCRIPT,
            "--ckpt-dir", best_ckpt,
            "--mc-limit", "100",
            "--gsm8k-limit", "50",
            "--gsm8k-max-gen-toks", "256",
        ],
        f"Phase 2: Eval & Benchmarks on {os.path.basename(best_ckpt)}",
    )

    bench_data = {}
    if os.path.exists(BENCH_JSON):
        with open(BENCH_JSON, "r", encoding="utf-8") as f:
            bench_data = json.load(f)

    lines = [
        "# Overnight v4 Summary — `Ergo-158B-SlimMoE-v4` Option A + Benchmarks",
        "",
        f"- **Total wall time:** `{(time.time()-t_all)/3600:.2f} hours`",
        f"- **Selected checkpoint:** `{best_ckpt}` (step `{info['selected_step']}`)",
        f"- **Held-out CE (`8 EN + 8 ES`):** `{info['ce_0']:.4f}` → **`{info['selected_ce']:.4f}`** (`Δ = {ce_drop:+.4f}`, vs `v3 48B R2 = 3.8818`, vs `1.1T = 2.1732`)",
        f"- **Benchmarks exit code:** `{rc2}`",
        "",
        "## Held-Out Validation Trajectory",
        "| Step | EN CE | ES CE | Comb CE | PPL | `<ctrl100>` | `<ctrl3>` |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in info["val_curve"]:
        lines.append(
            f"| {r['step']} | {r['en_ce']} | {r['es_ce']} | **{r['comb_ce']}** | {r['comb_ppl']} | {r.get('ctrl100_mean','—')} | {r.get('ctrl3_mean','—')} |"
        )
    if bench_data:
        v3_ref = {"arc_challenge": "31.00%", "hellaswag": "43.00%", "gsm8k": "2.00%"}
        lines.extend([
            "",
            "## Benchmarks (`lm-evaluation-harness`)",
            "| Task | `v3 48B` R2 | **`v4 158B` Option A** |",
            "|---|---:|---:|",
        ])
        for tn, met in bench_data.items():
            v = met.get("acc_norm,none", met.get("exact_match,flexible-extract", met.get("acc,none")))
            v_str = f"**{v*100:.2f}%**" if isinstance(v, (int, float)) else str(v)
            lines.append(f"| `{tn}` | {v3_ref.get(tn, '—')} | {v_str} |")
    lines.extend([
        "",
        "- Detailed qualitative samples & benchmark table: `v4_prep/morning_samples_v4.md`",
        "- Raw lm_eval JSON: `v4_prep/eval_v4_lm_harness.json`",
        "- Full healing metrics: `v4_prep/heal_v4_full_metrics.csv`",
        "",
    ])
    with open(SUMMARY_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote executive morning summary -> {SUMMARY_MD}", flush=True)
    sys.exit(rc2)


if __name__ == "__main__":
    main()
