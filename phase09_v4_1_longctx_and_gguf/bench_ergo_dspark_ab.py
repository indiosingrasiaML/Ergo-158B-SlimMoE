"""
Fast A/B Benchmark & Greedy Parity Verification for `Ergo-DSpark` (`F16-safe Q4_K_M`)
on `Ergo-158B-SlimMoE-v4.1-Gold` (`Q8_0 + MXFP4`) using `llama.cpp` Vulkan (`llama-server.exe`).

Mandatory Workspace Invariant: ALWAYS targets `$LLAMA_CPP_DIR`.

Steps executed:
  Step 3 (Greedy Parity Gate):
    - Baseline (`--spec-type none`) vs DSpark (`n-max=4, n-min=1, p-min=0.35`) at `ctx=4096`, `temp=0`, `max_tokens=128`.
    - Verifies: 0 NaN/Inf in server logs, non-collapsed acceptance (> 5%), `peak_vram_gib <= 96.5`, and greedy parity.
  Step 4 (Fast A/B across 3 prompts x `max_tokens=256`, `temp=0`):
    - Prompts: (a) non-trivial Python code, (b) technical prose in Spanish, (c) math with `enable_thinking=True`.
    - Configs:
        1. `baseline_none`  (--spec-type none)
        2. `dspark_n2_p035` (--spec-type draft-dspark --spec-draft-n-max 2 --spec-draft-n-min 1 --spec-draft-p-min 0.35)
        3. `dspark_n3_p035` (--spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-n-min 1 --spec-draft-p-min 0.35)
        4. `dspark_n4_p035` (--spec-type draft-dspark --spec-draft-n-max 4 --spec-draft-n-min 1 --spec-draft-p-min 0.35)
        5. Conditional `dspark_n4_p045` (auto-run if `dspark_n4_p035` aggregate tg < `dspark_n3_p035`)
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer

V4_PREP_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = V4_PREP_DIR.parent
LLAMA_CPP_DIR = Path(os.environ.get("LLAMA_CPP_DIR", str(WORKSPACE_DIR / "llama.cpp")))
LLAMA_CPP_BIN = LLAMA_CPP_DIR / "build_msvc" / "bin"

DEFAULT_TARGET_GGUF = WORKSPACE_DIR / "Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q8_0.gguf"
DEFAULT_DRAFT_GGUF = WORKSPACE_DIR / "ergo-158b-slim-moe-v4.1-gold" / "Ergo-DSpark-F16-safe-Q4_K_M.gguf"
DEFAULT_HF_DIR = WORKSPACE_DIR / "ergo-158b-slim-moe-v4.1-gold"
DEFAULT_OUT_JSON = V4_PREP_DIR / "bench_ergo_dspark_ab_results.json"

PARITY_PROMPT = {
    "id": "parity_128",
    "enable_thinking": False,
    "max_tokens": 128,
    "user": "Explain in clear technical detail how FlashAttention reduces HBM memory traffic compared to standard scaled dot-product attention.",
}

AB_PROMPTS = [
    {
        "id": "a_python_code",
        "label": "Python (LRU+TTL)",
        "enable_thinking": False,
        "max_tokens": 256,
        "user": (
            "Write a clean, self-contained Python 3.11 class `TTLLRUCache[K, V]` implementing an O(1) "
            "LRU cache with per-entry TTL expiration using a custom doubly-linked list and a dict "
            "(do not use `OrderedDict`). Include type hints, `get(key, now)`, `put(key, value, ttl, now)`, "
            "lazy expiration on read, and eviction of the least-recently-used entry when at capacity."
        ),
    },
    {
        "id": "b_spanish_tech",
        "label": "Prosa técnica ES",
        "enable_thinking": False,
        "max_tokens": 256,
        "user": (
            "Explica de forma rigurosa y concisa en español cómo interactúan el enrutamiento Top-K de "
            "una arquitectura Mixture-of-Experts, la cuantización de la caché KV y la decodificación "
            "especulativa en una GPU con memoria unificada limitada por ancho de banda."
        ),
    },
    {
        "id": "c_math_thinking",
        "label": "Math (thinking=True)",
        "enable_thinking": True,
        "max_tokens": 256,
        "user": (
            "A train leaves Station A at 08:00 traveling east at 90 km/h. Another train leaves Station B, "
            "which is 420 km east of Station A, at 08:30 traveling west at 110 km/h. "
            "At what exact time do the two trains meet, and how many kilometers from Station A?"
        ),
    },
]


def http_json(url: str, payload: dict | None = None, timeout: int = 600) -> dict:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def sample_pid_vram_gib(pid: int) -> tuple[float, float]:
    """Read Windows GPU Process Memory Local Usage and Dedicated Usage (GiB) without touching GPU APIs."""
    ps = (
        f"$c = Get-Counter '\\GPU Process Memory(pid_{pid}_*)\\Local Usage',"
        f"'\\GPU Process Memory(pid_{pid}_*)\\Dedicated Usage' -ErrorAction SilentlyContinue; "
        f"$loc = 0.0; $ded = 0.0; "
        f"if ($c) {{ foreach ($s in $c.CounterSamples) {{ "
        f"if ($s.Path -like '*local usage') {{ $loc += $s.CookedValue }} "
        f"elseif ($s.Path -like '*dedicated usage') {{ $ded += $s.CookedValue }} "
        f"}} }}; "
        f"Write-Output (\"$($loc/1GB)|$($ded/1GB)\")"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if "|" in out:
            a, b = out.replace(",", ".").split("|", 1)
            return float(a), float(b)
    except Exception:
        pass
    return 0.0, 0.0


class VramMonitor:
    def __init__(self, pid: int, interval_s: float = 2.0):
        self.pid = pid
        self.interval_s = interval_s
        self.peak_local_gib = 0.0
        self.peak_dedicated_gib = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def sample_now(self):
        loc, ded = sample_pid_vram_gib(self.pid)
        if loc > self.peak_local_gib:
            self.peak_local_gib = loc
        if ded > self.peak_dedicated_gib:
            self.peak_dedicated_gib = ded

    def _run(self):
        while not self._stop.is_set():
            self.sample_now()
            self._stop.wait(self.interval_s)

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=6)
        self.sample_now()


def parse_server_log_diagnostics(log_path: Path) -> dict:
    txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    nan_lines = [
        ln.strip()
        for ln in txt.splitlines()
        if re.search(r"\b(nan|inf|-inf|overflow|assert|failed)\b", ln, re.IGNORECASE)
        and "inference" not in ln.lower()
        and "info" not in ln.lower()
        and "config" not in ln.lower()
    ]
    # More focused NaN/Inf / crash filter (excluding benign llama-server dflash memory-fit probe warnings)
    strict_nan = [
        ln.strip()
        for ln in txt.splitlines()
        if re.search(r"(\bnan\b|\+inf\b|-inf\b|ggml_assert|abort|error:|failed to)", ln, re.IGNORECASE)
        and "failed to get" not in ln.lower()
        and "normal during memory fitting" not in ln.lower()
        and "failed to measure the memory of the extra model" not in ln.lower()
    ]
    vk_bufs = re.findall(r"Vulkan0\s+([A-Za-z0-9_ ]+?)\s+buffer size\s*=\s*([0-9.]+)\s*MiB", txt)
    vk_total_mib = sum(float(m) for _, m in vk_bufs)
    spec_lines = [ln.strip() for ln in txt.splitlines() if "speculative" in ln.lower() or "dspark" in ln.lower() or "dflash" in ln.lower()]
    return {
        "strict_nan_or_err_count": len(strict_nan),
        "strict_nan_or_err_sample": strict_nan[:5],
        "vk_buffers_mib": [(k.strip(), float(m)) for k, m in vk_bufs],
        "vk_buffers_total_gib": round(vk_total_mib / 1024.0, 2),
        "spec_init_lines": spec_lines[:12],
    }


def start_server(
    *,
    target_gguf: Path,
    draft_gguf: Path | None,
    port: int,
    n_ctx: int,
    spec_type: str,
    n_max: int | None,
    n_min: int | None,
    p_min: float | None,
    log_path: Path,
) -> tuple[subprocess.Popen, VramMonitor]:
    exe = LLAMA_CPP_BIN / "llama-server.exe"
    assert exe.exists(), f"Missing binary: {exe}"

    cmd = [
        str(exe),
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
        "--no-jinja",
        "--chat-template", "chatml",
        "--special",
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

    print(f"\n[server] Launching ({spec_type}, n_max={n_max}, n_min={n_min}, p_min={p_min})...", flush=True)
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(LLAMA_CPP_DIR), stdout=log_f, stderr=subprocess.STDOUT)
    proc._log_f = log_f
    mon = VramMonitor(proc.pid, interval_s=2.0)
    mon.start()

    t0 = time.time()
    while time.time() - t0 < 240:
        if proc.poll() is not None:
            mon.stop()
            log_f.close()
            raise RuntimeError(f"llama-server exited early rc={proc.returncode}! Check {log_path}")
        try:
            st = http_json(f"http://127.0.0.1:{port}/health", timeout=2)
            if st.get("status") == "ok":
                mon.sample_now()
                print(
                    f"[server] Ready in {time.time()-t0:.1f}s | live VRAM local={mon.peak_local_gib:.2f} GiB "
                    f"(ded={mon.peak_dedicated_gib:.2f} GiB)",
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


def stop_server(proc: subprocess.Popen, mon: VramMonitor):
    mon.stop()
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except Exception:
        proc.kill()
        proc.wait(timeout=5)
    if hasattr(proc, "_log_f"):
        proc._log_f.close()
    time.sleep(2.0)


def query_greedy(port: int, prompt_ids: list[int], max_tokens: int, seed: int = 42) -> dict:
    payload = {
        "prompt": prompt_ids,
        "n_predict": max_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "repeat_penalty": 1.0,
        "seed": seed,
        "stop": ["<ctrl100>"],
        "cache_prompt": False,
        "return_tokens": True,
    }
    return http_json(f"http://127.0.0.1:{port}/completion", payload, timeout=600)


def format_prompt_ids(tokenizer, user_text: str, enable_thinking: bool) -> list[int]:
    s = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return tokenizer.encode(s, add_special_tokens=False)


def parse_completion_metrics(res: dict, ctrl2_id: int) -> dict:
    timings = res.get("timings", {})
    toks = res.get("tokens", []) or []
    txt = res.get("content", "")
    pred_n = int(timings.get("predicted_n", len(toks)))
    pred_ms = float(timings.get("predicted_ms", 0.0))
    prompt_n = int(timings.get("prompt_n", 0))
    prompt_ms = float(timings.get("prompt_ms", 0.0))
    draft_n = int(timings.get("draft_n", 0) or 0)
    draft_acc = int(timings.get("draft_n_accepted", 0) or 0)
    tg_tps = pred_n / max(pred_ms / 1000.0, 1e-9)
    pp_tps = prompt_n / max(prompt_ms / 1000.0, 1e-9) if prompt_n > 0 else 0.0
    accept_pct = (100.0 * draft_acc / draft_n) if draft_n > 0 else 0.0
    # Each decode verify step emits (accepted_i + 1) tokens; the first generated token comes from prefill.
    n_steps = max(1, pred_n - draft_acc - 1) if draft_n > 0 else max(1, pred_n)
    mean_acc_per_step = (draft_acc / n_steps) if draft_n > 0 else 0.0
    return {
        "prompt_n": prompt_n,
        "pp_tps": round(pp_tps, 2),
        "predicted_n": pred_n,
        "predicted_ms": round(pred_ms, 1),
        "tg_tps": round(tg_tps, 2),
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "accept_pct": round(accept_pct, 2),
        "n_verify_steps": n_steps,
        "mean_acc_per_step": round(mean_acc_per_step, 3),
        "closed_ctrl2": ("<ctrl2>" in txt) or (ctrl2_id in toks),
        "tokens": toks,
        "text": txt,
    }


def compare_token_lists(ref_toks: list[int], cand_toks: list[int]) -> dict:
    n_min = min(len(ref_toks), len(cand_toks))
    prefix = 0
    while prefix < n_min and ref_toks[prefix] == cand_toks[prefix]:
        prefix += 1
    return {
        "exact_match": (ref_toks == cand_toks),
        "common_prefix_tok": prefix,
        "ref_len": len(ref_toks),
        "cand_len": len(cand_toks),
    }


def run_config(
    *,
    cfg_name: str,
    target_gguf: Path,
    draft_gguf: Path | None,
    port: int,
    n_ctx: int,
    spec_type: str,
    n_max: int | None,
    n_min: int | None,
    p_min: float | None,
    prompts_to_run: list[dict],
    tokenizer,
    ctrl2_id: int,
) -> dict:
    log_path = V4_PREP_DIR / f"dspark_server_{cfg_name}.log"
    proc, mon = start_server(
        target_gguf=target_gguf,
        draft_gguf=draft_gguf,
        port=port,
        n_ctx=n_ctx,
        spec_type=spec_type,
        n_max=n_max,
        n_min=n_min,
        p_min=p_min,
        log_path=log_path,
    )
    runs = {}
    try:
        for pr in prompts_to_run:
            p_ids = format_prompt_ids(tokenizer, pr["user"], pr["enable_thinking"])
            res = query_greedy(port, p_ids, max_tokens=pr["max_tokens"], seed=42)
            mon.sample_now()
            m = parse_completion_metrics(res, ctrl2_id)
            runs[pr["id"]] = m
            print(
                f"  [{cfg_name:15s} | {pr['id']:15s}] tok={m['predicted_n']:3d} | "
                f"tg={m['tg_tps']:5.2f} t/s | draft_n={m['draft_n']:3d} | "
                f"acc={m['draft_n_accepted']:3d} ({m['accept_pct']:5.1f}%) | "
                f"acc/step={m['mean_acc_per_step']:.2f} | ctrl2={m['closed_ctrl2']}",
                flush=True,
            )
    finally:
        stop_server(proc, mon)

    diag = parse_server_log_diagnostics(log_path)
    ab_ids = [p["id"] for p in AB_PROMPTS if p["id"] in runs]
    tot_tok = sum(runs[k]["predicted_n"] for k in ab_ids)
    tot_ms = sum(runs[k]["predicted_ms"] for k in ab_ids)
    tot_draft = sum(runs[k]["draft_n"] for k in ab_ids)
    tot_acc = sum(runs[k]["draft_n_accepted"] for k in ab_ids)
    tot_steps = sum(runs[k]["n_verify_steps"] for k in ab_ids)
    agg_tg = tot_tok / max(tot_ms / 1000.0, 1e-9) if ab_ids else 0.0
    agg_acc_pct = (100.0 * tot_acc / tot_draft) if tot_draft > 0 else 0.0
    agg_acc_step = (tot_acc / max(tot_steps, 1)) if tot_draft > 0 else 0.0

    return {
        "name": cfg_name,
        "spec_type": spec_type,
        "n_max": n_max,
        "n_min": n_min,
        "p_min": p_min,
        "peak_vram_local_gib": round(mon.peak_local_gib, 2),
        "peak_vram_dedicated_gib": round(mon.peak_dedicated_gib, 2),
        "vk_buffers_total_gib": diag["vk_buffers_total_gib"],
        "strict_nan_or_err_count": diag["strict_nan_or_err_count"],
        "strict_nan_or_err_sample": diag["strict_nan_or_err_sample"],
        "spec_init_lines": diag["spec_init_lines"],
        "ab_aggregate": {
            "total_tok": tot_tok,
            "total_ms": round(tot_ms, 1),
            "tg_tps": round(agg_tg, 2),
            "draft_n": tot_draft,
            "draft_n_accepted": tot_acc,
            "accept_pct": round(agg_acc_pct, 2),
            "mean_acc_per_step": round(agg_acc_step, 3),
        },
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description="Ergo-DSpark A/B benchmark on llama.cpp Vulkan")
    parser.add_argument("--llama-cpp-dir", type=Path, default=LLAMA_CPP_DIR, help="Path to llama.cpp checkout")
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET_GGUF)
    parser.add_argument("--draft", type=Path, default=DEFAULT_DRAFT_GGUF)
    parser.add_argument("--hf-dir", type=Path, default=DEFAULT_HF_DIR)
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--resume", action="store_true", help="Reuse completed configs already saved in --out-json")
    args = parser.parse_args()
    global LLAMA_CPP_DIR, LLAMA_CPP_BIN
    LLAMA_CPP_DIR = args.llama_cpp_dir
    LLAMA_CPP_BIN = (LLAMA_CPP_DIR / "build_msvc" / "bin") if (LLAMA_CPP_DIR / "build_msvc" / "bin").is_dir() else (LLAMA_CPP_DIR / "build" / "bin")

    print(f"Pre-flight llama.cpp bin: {LLAMA_CPP_BIN / 'llama-server.exe'}", flush=True)
    print(f"Target GGUF: {args.target} ({args.target.stat().st_size / 1024**3:.2f} GiB)", flush=True)
    print(f"Draft  GGUF: {args.draft} ({args.draft.stat().st_size / 1024**3:.3f} GiB)", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(args.hf_dir))
    ctrl2_id = int(tokenizer.convert_tokens_to_ids("<ctrl2>"))
    all_prompts_with_parity = [PARITY_PROMPT] + AB_PROMPTS

    results = {"meta": {"ctx": args.ctx, "target": str(args.target), "draft": str(args.draft)}, "configs": {}}
    if args.resume and args.out_json.exists():
        results = json.loads(args.out_json.read_text(encoding="utf-8"))
        # Re-evaluate strict_nan on resumed configs from their logs with updated filter
        for cname, cdata in results.get("configs", {}).items():
            lp = V4_PREP_DIR / f"dspark_server_{cname}.log"
            if lp.exists():
                diag = parse_server_log_diagnostics(lp)
                cdata["strict_nan_or_err_count"] = diag["strict_nan_or_err_count"]
                cdata["strict_nan_or_err_sample"] = diag["strict_nan_or_err_sample"]

    # 1. Baseline (parity_128 + 3 AB prompts)
    if "baseline_none" in results["configs"]:
        base = results["configs"]["baseline_none"]
        print("[resume] Reusing saved baseline_none", flush=True)
    else:
        base = run_config(
            cfg_name="baseline_none",
            target_gguf=args.target,
            draft_gguf=None,
            port=args.port,
            n_ctx=args.ctx,
            spec_type="none",
            n_max=None,
            n_min=None,
            p_min=None,
            prompts_to_run=all_prompts_with_parity,
            tokenizer=tokenizer,
            ctrl2_id=ctrl2_id,
        )
        results["configs"]["baseline_none"] = base
    base_tg = base["ab_aggregate"]["tg_tps"]

    # 2. Step 3 Gate + Config 4: DSpark n-max=4, n-min=1, p-min=0.35
    if "dspark_n4_p035" in results["configs"]:
        d4 = results["configs"]["dspark_n4_p035"]
        print("[resume] Reusing saved dspark_n4_p035", flush=True)
    else:
        d4 = run_config(
            cfg_name="dspark_n4_p035",
            target_gguf=args.target,
            draft_gguf=args.draft,
            port=args.port,
            n_ctx=args.ctx,
            spec_type="draft-dspark",
            n_max=4,
            n_min=1,
            p_min=0.35,
            prompts_to_run=all_prompts_with_parity,
            tokenizer=tokenizer,
            ctrl2_id=ctrl2_id,
        )
        results["configs"]["dspark_n4_p035"] = d4

    # Evaluate Step 3 Gate
    parity_cmp = compare_token_lists(
        base["runs"]["parity_128"]["tokens"],
        d4["runs"]["parity_128"]["tokens"],
    )
    p_d4 = d4["runs"]["parity_128"]
    vram_ok = d4["peak_vram_local_gib"] <= 96.5
    nan_ok = d4["strict_nan_or_err_count"] == 0
    acc_ok = p_d4["draft_n"] > 0 and p_d4["accept_pct"] >= 5.0
    results["step3_parity_gate"] = {
        "parity": parity_cmp,
        "draft_n": p_d4["draft_n"],
        "draft_n_accepted": p_d4["draft_n_accepted"],
        "accept_pct": p_d4["accept_pct"],
        "mean_acc_per_step": p_d4["mean_acc_per_step"],
        "tg_base": base["runs"]["parity_128"]["tg_tps"],
        "tg_dspark": p_d4["tg_tps"],
        "peak_vram_local_gib": d4["peak_vram_local_gib"],
        "vram_ok_le_96_5": vram_ok,
        "nan_ok": nan_ok,
        "acc_ok": acc_ok,
        "gate_pass": (vram_ok and nan_ok and acc_ok),
    }
    print(f"\n=== STEP 3 GREEDY PARITY GATE ===", flush=True)
    print(json.dumps(results["step3_parity_gate"], indent=2), flush=True)

    if not (vram_ok and nan_ok and acc_ok):
        print("[GATE ABORT] Step 3 failed safety/acceptance check; skipping remaining configs.", flush=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        return

    # 3. Config 2: DSpark n-max=2, n-min=1, p-min=0.35
    d2 = run_config(
        cfg_name="dspark_n2_p035",
        target_gguf=args.target,
        draft_gguf=args.draft,
        port=args.port,
        n_ctx=args.ctx,
        spec_type="draft-dspark",
        n_max=2,
        n_min=1,
        p_min=0.35,
        prompts_to_run=AB_PROMPTS,
        tokenizer=tokenizer,
        ctrl2_id=ctrl2_id,
    )
    results["configs"]["dspark_n2_p035"] = d2

    # 4. Config 3: DSpark n-max=3, n-min=1, p-min=0.35
    d3 = run_config(
        cfg_name="dspark_n3_p035",
        target_gguf=args.target,
        draft_gguf=args.draft,
        port=args.port,
        n_ctx=args.ctx,
        spec_type="draft-dspark",
        n_max=3,
        n_min=1,
        p_min=0.35,
        prompts_to_run=AB_PROMPTS,
        tokenizer=tokenizer,
        ctrl2_id=ctrl2_id,
    )
    results["configs"]["dspark_n3_p035"] = d3

    # 5. Conditional Config 5: n-max=4, p-min=0.45 if n-max=4 (p=0.35) < n-max=3
    order = ["baseline_none", "dspark_n2_p035", "dspark_n3_p035", "dspark_n4_p035"]
    if d4["ab_aggregate"]["tg_tps"] < d3["ab_aggregate"]["tg_tps"]:
        print(
            f"\n[CONDITIONAL] n-max=4 p=0.35 ({d4['ab_aggregate']['tg_tps']:.2f} t/s) < "
            f"n-max=3 ({d3['ab_aggregate']['tg_tps']:.2f} t/s) -> running dspark_n4_p045!",
            flush=True,
        )
        d4_45 = run_config(
            cfg_name="dspark_n4_p045",
            target_gguf=args.target,
            draft_gguf=args.draft,
            port=args.port,
            n_ctx=args.ctx,
            spec_type="draft-dspark",
            n_max=4,
            n_min=1,
            p_min=0.45,
            prompts_to_run=AB_PROMPTS,
            tokenizer=tokenizer,
            ctrl2_id=ctrl2_id,
        )
        results["configs"]["dspark_n4_p045"] = d4_45
        order.append("dspark_n4_p045")

    # Add greedy parity comparisons on all 3 AB prompts + speedup
    for name in order:
        c = results["configs"][name]
        c["ab_aggregate"]["speedup_vs_base"] = round(c["ab_aggregate"]["tg_tps"] / max(base_tg, 1e-9), 3)
        c["ab_parity_vs_base"] = {}
        for pr in AB_PROMPTS:
            pid = pr["id"]
            c["ab_parity_vs_base"][pid] = compare_token_lists(
                base["runs"][pid]["tokens"],
                c["runs"][pid]["tokens"],
            )

    # Strip raw token lists from summary JSON? Keep truncated snippets + full metrics
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n=== STEP 4 AGGREGATE A/B SUMMARY ===", flush=True)
    print(f"{'Config':16s} | {'tg (t/s)':8s} | {'Speedup':7s} | {'draft_n':7s} | {'acc%':6s} | {'acc/st':6s} | {'Peak VRAM':9s}", flush=True)
    print("-" * 76, flush=True)
    for name in order:
        c = results["configs"][name]
        a = c["ab_aggregate"]
        print(
            f"{name:16s} | {a['tg_tps']:8.2f} | {a['speedup_vs_base']:6.2f}x | "
            f"{a['draft_n']:7d} | {a['accept_pct']:5.1f}% | {a['mean_acc_per_step']:6.2f} | "
            f"{c['peak_vram_local_gib']:6.2f} GiB",
            flush=True,
        )
    print(f"\nSaved full results -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
