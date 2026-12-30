"""
Sweep `Ergo-DSpark` (`n_max`, `p_min`, `--spec-draft-adaptive`) and `llama-bench`
verify-batch curves (`pp4..pp9`, `pp512`, `pp2048 -ub 2048`, `tg16`, `d=0/4096`)
across `Q8_0`, `Q5_K_M`, and `Q4_K_M` GGUFs on `llama.cpp` Vulkan.

Requires `bench_ergo_dspark_ab.py` (from Phase 9) on `PYTHONPATH` or alongside this script.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PHASE09_DIR = SCRIPT_DIR.parent / "phase09_v4_1_longctx_and_gguf"
if PHASE09_DIR.is_dir():
    sys.path.insert(0, str(PHASE09_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

import bench_ergo_dspark_ab as ab
from transformers import AutoTokenizer


def resolve_llama_bin(llama_cpp_dir: Path, name: str) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    candidates = [
        llama_cpp_dir / "build" / "bin" / f"{name}{suffix}",
        llama_cpp_dir / "build" / "bin" / "Release" / f"{name}{suffix}",
        llama_cpp_dir / "build_msvc" / "bin" / f"{name}{suffix}",
        llama_cpp_dir / "bin" / f"{name}{suffix}",
        llama_cpp_dir / f"{name}{suffix}",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Could not find {name}{suffix} under {llama_cpp_dir}")


def start_server_ext(
    *,
    server_exe: Path,
    target_gguf: Path,
    draft_gguf: Path | None,
    port: int,
    n_ctx: int,
    spec_type: str,
    n_max: int | None,
    n_min: int | None,
    p_min: float | None,
    adaptive: bool,
    log_path: Path,
):
    assert server_exe.exists(), f"Missing binary: {server_exe}"
    assert target_gguf.exists(), f"Missing model: {target_gguf}"

    cmd = [
        str(server_exe),
        "-m", str(target_gguf),
        "-ngl", "99",
        "-fa", "on",
        "-c", str(n_ctx),
        "-b", "2048",
        "-ub", "512",
        "-np", "1",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-warmup",
        "--jinja",
        "--spec-type", spec_type,
    ]
    if spec_type != "none":
        assert draft_gguf is not None and draft_gguf.exists(), f"Missing draft GGUF: {draft_gguf}"
        cmd += [
            "-md", str(draft_gguf),
            "-ngld", "99",
            "--spec-draft-n-max", str(n_max),
            "--spec-draft-n-min", str(n_min),
            "--spec-draft-p-min", f"{p_min:.2f}",
        ]
        if adaptive:
            cmd += ["--spec-draft-adaptive"]

    print(
        f"\n[server] Launching {target_gguf.name} ({spec_type}, n_max={n_max}, n_min={n_min}, p_min={p_min}, adaptive={adaptive})...",
        flush=True,
    )
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    proc._log_f = log_f
    mon = ab.VramMonitor(proc.pid, interval_s=2.0)
    mon.start()

    t0 = time.time()
    while time.time() - t0 < 240:
        if proc.poll() is not None:
            mon.stop()
            log_f.close()
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}! Check {log_path}")
        try:
            st = ab.http_json(f"http://127.0.0.1:{port}/health", timeout=2)
            if st.get("status") == "ok":
                mon.sample_now()
                print(
                    f"[server] Ready in {time.time() - t0:.1f}s | live VRAM local={mon.peak_local_gib:.2f} GiB",
                    flush=True,
                )
                return proc, mon
        except Exception:
            pass
        time.sleep(1.0)
    mon.stop()
    proc.terminate()
    log_f.close()
    raise RuntimeError(f"llama-server health timeout! Check {log_path}")


def run_llama_bench_for_quant(bench_exe: Path, quant: str, model_path: Path) -> dict:
    print(f"\n================ LLAMA-BENCH [{quant}] ================", flush=True)
    cmd1 = [
        str(bench_exe), "-m", str(model_path),
        "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "512", "-r", "2",
        "-d", "0", "-p", "4,5,6,7,8,9,512", "-n", "16", "-o", "json",
    ]
    rows1 = json.loads(subprocess.check_output(cmd1, text=True))

    cmd2 = [
        str(bench_exe), "-m", str(model_path),
        "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "2048", "-r", "2",
        "-d", "0", "-p", "2048", "-n", "0", "-o", "json",
    ]
    rows2 = json.loads(subprocess.check_output(cmd2, text=True))

    cmd3 = [
        str(bench_exe), "-m", str(model_path),
        "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "512", "-r", "2",
        "-d", "4096", "-p", "4,512", "-n", "16", "-o", "json",
    ]
    rows3 = json.loads(subprocess.check_output(cmd3, text=True))

    summary = {}
    for r in rows1 + rows2 + rows3:
        n_p = r.get("n_prompt", 0)
        n_g = r.get("n_gen", 0)
        n_d = r.get("n_depth", 0)
        ub = r.get("n_ubatch", 512)
        if n_p > 0:
            key = f"pp{n_p}" + (f"_ub{ub}" if ub != 512 else "") + (f"_d{n_d}" if n_d > 0 else "")
        else:
            key = f"tg{n_g}" + (f"_d{n_d}" if n_d > 0 else "")
        summary[key] = {
            "avg_ts": round(float(r["avg_ts"]), 2),
            "stddev_ts": round(float(r["stddev_ts"]), 2),
            "avg_ms": round(float(r["avg_ns"]) / 1e6, 2),
        }
        print(
            f"  [{quant:6s}] {key:18s}: {summary[key]['avg_ts']:7.2f} ± {summary[key]['stddev_ts']:5.2f} t/s ({summary[key]['avg_ms']:7.2f} ms)",
            flush=True,
        )
    return summary


def run_dspark_cfg(
    *,
    server_exe: Path,
    quant: str,
    model_path: Path,
    draft_path: Path,
    tok,
    ctrl2_id: int,
    port: int,
    cfg_name: str,
    spec_type: str,
    n_max: int | None,
    n_min: int | None,
    p_min: float | None,
    adaptive: bool,
    log_dir: Path,
) -> dict:
    log_path = log_dir / f"sweep_{quant}_{cfg_name}.log"
    proc, mon = start_server_ext(
        server_exe=server_exe,
        target_gguf=model_path,
        draft_gguf=draft_path if spec_type != "none" else None,
        port=port,
        n_ctx=4096,
        spec_type=spec_type,
        n_max=n_max,
        n_min=n_min,
        p_min=p_min,
        adaptive=adaptive,
        log_path=log_path,
    )
    runs = {}
    try:
        for pr in ab.AB_PROMPTS:
            p_ids = ab.format_prompt_ids(tok, pr["user"], pr["enable_thinking"])
            res = ab.query_greedy(port, p_ids, max_tokens=pr["max_tokens"], seed=42)
            mon.sample_now()
            m = ab.parse_completion_metrics(res, ctrl2_id)
            runs[pr["id"]] = m
            ms_step = m["predicted_ms"] / max(m["n_verify_steps"], 1)
            print(
                f"  [{quant:6s} | {cfg_name:18s} | {pr['id']:15s}] "
                f"tg={m['tg_tps']:5.2f} t/s | {ms_step:5.1f} ms/st ({m['n_verify_steps']:3d} st) | "
                f"acc={m['accept_pct']:5.1f}% ({m['mean_acc_per_step']:.2f}/st)",
                flush=True,
            )
    finally:
        ab.stop_server(proc, mon)

    tot_tok = sum(runs[p["id"]]["predicted_n"] for p in ab.AB_PROMPTS)
    tot_ms = sum(runs[p["id"]]["predicted_ms"] for p in ab.AB_PROMPTS)
    tot_draft = sum(runs[p["id"]]["draft_n"] for p in ab.AB_PROMPTS)
    tot_acc = sum(runs[p["id"]]["draft_n_accepted"] for p in ab.AB_PROMPTS)
    tot_steps = sum(runs[p["id"]]["n_verify_steps"] for p in ab.AB_PROMPTS)
    agg_tg = tot_tok / max(tot_ms / 1000.0, 1e-9)
    agg_ms_step = tot_ms / max(tot_steps, 1)
    agg_acc_pct = 100.0 * tot_acc / max(tot_draft, 1) if tot_draft > 0 else 0.0
    agg_acc_per_step = tot_acc / max(tot_steps, 1) if tot_draft > 0 else 0.0
    diag = ab.parse_server_log_diagnostics(log_path)

    print(
        f"  ==> [{quant:6s} | {cfg_name:18s}] AGG={agg_tg:5.2f} t/s | {agg_ms_step:5.1f} ms/st ({tot_steps:3d} st) | "
        f"acc={agg_acc_pct:5.1f}% ({agg_acc_per_step:.2f}/st) | peak_vram={mon.peak_local_gib:.2f} GiB | nan_err={diag['strict_nan_or_err_count']}",
        flush=True,
    )
    return {
        "spec_type": spec_type,
        "n_max": n_max,
        "n_min": n_min,
        "p_min": p_min,
        "adaptive": adaptive,
        "agg_tg_tps": round(agg_tg, 2),
        "agg_ms_per_step": round(agg_ms_step, 2),
        "tot_verify_steps": tot_steps,
        "agg_accept_pct": round(agg_acc_pct, 2),
        "agg_acc_per_step": round(agg_acc_per_step, 3),
        "peak_vram_local_gib": round(mon.peak_local_gib, 2),
        "strict_nan_or_err_count": diag["strict_nan_or_err_count"],
        "runs": {k: {rk: rv for rk, rv in v.items() if rk not in ("tokens", "text")} for k, v in runs.items()},
    }


def main():
    ap = argparse.ArgumentParser(description="Ergo-158B Vulkan verify-batch and Ergo-DSpark sweep")
    ap.add_argument("--llama-cpp-dir", type=Path, required=True, help="Path to built llama.cpp repository")
    ap.add_argument("--models-dir", type=Path, default=Path("."), help="Directory holding target GGUF files")
    ap.add_argument("--draft", type=Path, default=Path("Ergo-DSpark-F16-safe-Q4_K_M.gguf"), help="Path to Ergo-DSpark drafter GGUF")
    ap.add_argument("--hf-dir", type=Path, default=Path("ergo-158b-slim-moe-v4.1-gold"), help="HF tokenizer directory")
    ap.add_argument("--out-json", type=Path, default=Path("sweep_dspark_quants_results.json"), help="Output JSON results path")
    ap.add_argument("--log-dir", type=Path, default=Path("sweep_logs"), help="Directory for per-run llama-server logs")
    ap.add_argument("--quants", default="Q8_0,Q5_K_M,Q4_K_M")
    ap.add_argument("--stage", choices=["bench", "dspark", "all"], default="all")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    server_exe = resolve_llama_bin(args.llama_cpp_dir, "llama-server")
    bench_exe = resolve_llama_bin(args.llama_cpp_dir, "llama-bench")
    args.log_dir.mkdir(parents=True, exist_ok=True)

    models = {
        "Q8_0":   args.models_dir / "Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q8_0.gguf",
        "Q5_K_M": args.models_dir / "Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q5_K_M.gguf",
        "Q4_K_M": args.models_dir / "Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q4_K_M.gguf",
    }

    quants = [q.strip() for q in args.quants.split(",") if q.strip()]
    data = json.loads(args.out_json.read_text(encoding="utf-8")) if (args.resume and args.out_json.exists()) else {"bench": {}, "dspark": {}}

    def save():
        args.out_json.write_text(json.dumps(data, indent=2), encoding="utf-8")

    if args.stage in ("bench", "all"):
        for q in quants:
            if args.resume and q in data["bench"]:
                continue
            data["bench"][q] = run_llama_bench_for_quant(bench_exe, q, models[q])
            save()

    if args.stage in ("dspark", "all"):
        tok = AutoTokenizer.from_pretrained(str(args.hf_dir), trust_remote_code=True)
        tpl_p = args.hf_dir / "chat_template.jinja"
        if tpl_p.exists():
            tok.chat_template = tpl_p.read_text(encoding="utf-8")
        ctrl2_id = tok.convert_tokens_to_ids("<ctrl2>")

        for q in quants:
            q_res = data["dspark"].setdefault(q, {})
            phase1_cfgs = [
                ("none",          "none",         None, None, None, False),
                ("n3_p035",       "draft-dspark", 3,    1,    0.35, False),
                ("n4_p035",       "draft-dspark", 4,    1,    0.35, False),
                ("n5_p035",       "draft-dspark", 5,    1,    0.35, False),
                ("n6_p035",       "draft-dspark", 6,    1,    0.35, False),
                ("n7_p035",       "draft-dspark", 7,    1,    0.35, False),
                ("n7_p035_adapt", "draft-dspark", 7,    1,    0.35, True),
            ]
            for name, st, nm, nmin, pm, adapt in phase1_cfgs:
                if args.resume and name in q_res:
                    continue
                q_res[name] = run_dspark_cfg(
                    server_exe=server_exe, quant=q, model_path=models[q], draft_path=args.draft,
                    tok=tok, ctrl2_id=ctrl2_id, port=args.port, cfg_name=name,
                    spec_type=st, n_max=nm, n_min=nmin, p_min=pm, adaptive=adapt, log_dir=args.log_dir,
                )
                save()

            fixed_candidates = [(nm, q_res[f"n{nm}_p035"]["agg_tg_tps"]) for nm in (3, 4, 5, 6, 7) if f"n{nm}_p035" in q_res]
            best_n = max(fixed_candidates, key=lambda x: x[1])[0]
            for pm in (0.00, 0.20, 0.25, 0.30, 0.40):
                name = f"n{best_n}_p{int(round(pm * 100)):03d}"
                if args.resume and name in q_res:
                    continue
                q_res[name] = run_dspark_cfg(
                    server_exe=server_exe, quant=q, model_path=models[q], draft_path=args.draft,
                    tok=tok, ctrl2_id=ctrl2_id, port=args.port, cfg_name=name,
                    spec_type="draft-dspark", n_max=best_n, n_min=1, p_min=pm, adaptive=False, log_dir=args.log_dir,
                )
                save()

    print("\n================ ALL SWEEPS COMPLETE ================", flush=True)
    for q in quants:
        if q in data["dspark"]:
            print(f"\n--- {q} ---", flush=True)
            for name, r in data["dspark"][q].items():
                print(
                    f"  {name:18s}: {r['agg_tg_tps']:6.2f} t/s | {r['agg_ms_per_step']:6.2f} ms/st ({r['tot_verify_steps']:3d} st) "
                    f"| acc={r['agg_accept_pct']:5.1f}% ({r['agg_acc_per_step']:.2f}/st) | VRAM={r['peak_vram_local_gib']:.2f} GiB",
                    flush=True,
                )


if __name__ == "__main__":
    main()
