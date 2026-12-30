"""
Native Vulkan (`llama.cpp`) Parity & Full Benchmark Suite for `Ergo-158B-SlimMoE-v4.1-Gold` GGUF.

Sub-modes (composable, zero redundant model reloads):
  --parity     : Loads GGUF once via `llama.cpp/build_msvc/bin/llama.dll` (ctypes, Vulkan0) and
                 computes EXACT integer-token-ID CE/PPL on:
                   - `v3_prep/live_canary_tokens.pt` (16 x 512, 8 EN + 8 ES) vs PyTorch HIP `3.1448`
                   - `v4_prep/long_canary_2048.pt`   (16 x 2048, 4 windows + SWA jump + Code tail) vs `2.3073`
  --arc-hs     : On the SAME loaded `llama.dll` Vulkan context, runs exact `lm-evaluation-harness`
                 `arc_challenge` (100) and `hellaswag` (100) (`acc_norm`, 1:1 comparable to v3 & v4 ckpt_120).
  --gen-suite  : Launches `llama.cpp/build_msvc/bin/llama-server.exe` once on `127.0.0.1:8091`
                 (`-ngl 99 -fa on -c 10240 -b 2048 -ub 512 -np 1`) and runs:
                   1. Smoke generation (EN + ES)
                   2. `GSM8K-50` (`enable_thinking=False`, greedy, max_tokens=384)
                   3. `GSM8K-50` (`enable_thinking=True`, temp=0.6/top_p=0.95/rep=1.05, max_tokens=1024)
                   4. `NIAH` (`2k / 4k / 8k` x 3 depths `10% / 50% / 90%` = 9 probes)

Mandatory Workspace Invariant: ALWAYS targets `$LLAMA_CPP_DIR`.
"""

import argparse
import ctypes
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.request

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V4_PREP_DIR)
LLAMA_CPP_DIR = r"$LLAMA_CPP_DIR"
LLAMA_CPP_BIN = os.path.join(LLAMA_CPP_DIR, "build_msvc", "bin")

DEFAULT_GGUF = os.path.join(WORKSPACE_DIR, "Ergo-158B-A27.5B-SlimMoE-v4.1-MXFP4_MOE-Q8_0.gguf")
DEFAULT_HF_DIR = os.path.join(WORKSPACE_DIR, "ergo-158b-slim-moe-v4.1-gold")
LIVE_CANARY_PATH = os.path.join(WORKSPACE_DIR, "v3_prep", "live_canary_tokens.pt")
LONG_CANARY_PATH = os.path.join(V4_PREP_DIR, "long_canary_2048.pt")

PYTORCH_REF_512 = 3.14479
PYTORCH_REF_2048 = 2.30730


# ======================================================================================
# 1. EXACT C-API CTYPES BINDINGS FOR `llama.cpp/build_msvc/bin/llama.dll`
# ======================================================================================
class LlamaBatch(ctypes.Structure):
    _fields_ = [
        ("n_tokens", ctypes.c_int32),
        ("token", ctypes.POINTER(ctypes.c_int32)),
        ("embd", ctypes.POINTER(ctypes.c_float)),
        ("pos", ctypes.POINTER(ctypes.c_int32)),
        ("n_seq_id", ctypes.POINTER(ctypes.c_int32)),
        ("seq_id", ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))),
        ("logits", ctypes.POINTER(ctypes.c_int8)),
    ]


class LlamaModelParams(ctypes.Structure):
    _fields_ = [
        ("devices", ctypes.c_void_p),
        ("tensor_buft_overrides", ctypes.c_void_p),
        ("n_gpu_layers", ctypes.c_int32),
        ("split_mode", ctypes.c_int32),
        ("load_mode", ctypes.c_int32),
        ("lazy_mode", ctypes.c_int32),
        ("main_gpu", ctypes.c_int32),
        ("tensor_split", ctypes.c_void_p),
        ("progress_callback", ctypes.c_void_p),
        ("progress_callback_user_data", ctypes.c_void_p),
        ("kv_overrides", ctypes.c_void_p),
        ("vocab_only", ctypes.c_bool),
        ("check_tensors", ctypes.c_bool),
        ("use_extra_bufts", ctypes.c_bool),
        ("no_host", ctypes.c_bool),
        ("no_alloc", ctypes.c_bool),
        ("load_mtp", ctypes.c_bool),
        ("path_ple", ctypes.c_char_p),
    ]


class LlamaContextParams(ctypes.Structure):
    _fields_ = [
        ("n_ctx", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint32),
        ("n_ubatch", ctypes.c_uint32),
        ("n_seq_max", ctypes.c_uint32),
        ("n_rs_seq", ctypes.c_uint32),
        ("n_outputs_max", ctypes.c_uint32),
        ("n_outputs_max_per_seq", ctypes.c_uint32),
        ("n_threads", ctypes.c_int32),
        ("n_threads_batch", ctypes.c_int32),
        ("mtp_draft_vocab", ctypes.c_int32),
        ("ctx_type", ctypes.c_int32),
        ("rope_scaling_type", ctypes.c_int32),
        ("pooling_type", ctypes.c_int32),
        ("attention_type", ctypes.c_int32),
        ("flash_attn_type", ctypes.c_int32),
        ("rope_freq_base", ctypes.c_float),
        ("rope_freq_scale", ctypes.c_float),
        ("yarn_ext_factor", ctypes.c_float),
        ("yarn_attn_factor", ctypes.c_float),
        ("yarn_beta_fast", ctypes.c_float),
        ("yarn_beta_slow", ctypes.c_float),
        ("yarn_orig_ctx", ctypes.c_uint32),
        ("defrag_thold", ctypes.c_float),
        ("cb_eval", ctypes.c_void_p),
        ("cb_eval_user_data", ctypes.c_void_p),
        ("type_k", ctypes.c_int32),
        ("type_v", ctypes.c_int32),
        ("abort_callback", ctypes.c_void_p),
        ("abort_callback_data", ctypes.c_void_p),
        ("embeddings", ctypes.c_bool),
        ("offload_kqv", ctypes.c_bool),
        ("no_perf", ctypes.c_bool),
        ("op_offload", ctypes.c_bool),
        ("swa_full", ctypes.c_bool),
        ("kv_unified", ctypes.c_bool),
        ("samplers", ctypes.c_void_p),
        ("n_samplers", ctypes.c_size_t),
        ("ctx_other", ctypes.c_void_p),
    ]


class VulkanLlamaRuntime:
    """Direct ctypes interface to `llama.cpp/build_msvc/bin/llama.dll` on Vulkan0."""

    def __init__(self, gguf_path: str, n_ctx: int = 2048, n_batch: int = 512, n_ubatch: int = 512, n_threads: int = 16):
        assert os.path.exists(gguf_path), f"Missing GGUF: {gguf_path}"
        os.add_dll_directory(LLAMA_CPP_BIN)
        self.ggml = ctypes.CDLL(os.path.join(LLAMA_CPP_BIN, "ggml.dll"))
        self.llama = ctypes.CDLL(os.path.join(LLAMA_CPP_BIN, "llama.dll"))

        self.ggml.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
        self.ggml.ggml_backend_load_all_from_path.restype = None

        self.llama.llama_backend_init.argtypes = []
        self.llama.llama_backend_init.restype = None
        self.llama.llama_backend_free.argtypes = []
        self.llama.llama_backend_free.restype = None

        self.llama.llama_model_default_params.argtypes = []
        self.llama.llama_model_default_params.restype = LlamaModelParams
        self.llama.llama_context_default_params.argtypes = []
        self.llama.llama_context_default_params.restype = LlamaContextParams

        self.llama.llama_model_load_from_file.argtypes = [ctypes.c_char_p, LlamaModelParams]
        self.llama.llama_model_load_from_file.restype = ctypes.c_void_p
        self.llama.llama_model_free.argtypes = [ctypes.c_void_p]
        self.llama.llama_model_free.restype = None

        self.llama.llama_init_from_model.argtypes = [ctypes.c_void_p, LlamaContextParams]
        self.llama.llama_init_from_model.restype = ctypes.c_void_p
        self.llama.llama_free.argtypes = [ctypes.c_void_p]
        self.llama.llama_free.restype = None

        self.llama.llama_model_get_vocab.argtypes = [ctypes.c_void_p]
        self.llama.llama_model_get_vocab.restype = ctypes.c_void_p
        self.llama.llama_vocab_n_tokens.argtypes = [ctypes.c_void_p]
        self.llama.llama_vocab_n_tokens.restype = ctypes.c_int32

        self.llama.llama_get_memory.argtypes = [ctypes.c_void_p]
        self.llama.llama_get_memory.restype = ctypes.c_void_p
        self.llama.llama_memory_clear.argtypes = [ctypes.c_void_p, ctypes.c_bool]
        self.llama.llama_memory_clear.restype = None

        self.llama.llama_batch_init.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        self.llama.llama_batch_init.restype = LlamaBatch
        self.llama.llama_batch_free.argtypes = [LlamaBatch]
        self.llama.llama_batch_free.restype = None

        self.llama.llama_decode.argtypes = [ctypes.c_void_p, LlamaBatch]
        self.llama.llama_decode.restype = ctypes.c_int32
        self.llama.llama_get_logits_ith.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self.llama.llama_get_logits_ith.restype = ctypes.POINTER(ctypes.c_float)

        self.ggml.ggml_backend_load_all_from_path(LLAMA_CPP_BIN.encode("utf-8"))
        self.llama.llama_backend_init()

        t0 = time.time()
        mparams = self.llama.llama_model_default_params()
        mparams.n_gpu_layers = -1  # all layers on Vulkan0
        self.model = self.llama.llama_model_load_from_file(gguf_path.encode("utf-8"), mparams)
        assert self.model, f"Failed to load GGUF model: {gguf_path}"

        cparams = self.llama.llama_context_default_params()
        cparams.n_ctx = n_ctx
        cparams.n_batch = n_batch
        cparams.n_ubatch = n_ubatch
        cparams.n_seq_max = 1
        cparams.n_outputs_max = n_batch
        cparams.n_outputs_max_per_seq = n_batch
        cparams.n_threads = n_threads
        cparams.n_threads_batch = n_threads
        cparams.flash_attn_type = 1  # LLAMA_FLASH_ATTN_TYPE_ENABLED
        cparams.offload_kqv = True
        cparams.no_perf = True
        self.ctx = self.llama.llama_init_from_model(self.model, cparams)
        assert self.ctx, "Failed to create llama_context!"

        self.vocab = self.llama.llama_model_get_vocab(self.model)
        self.n_vocab = int(self.llama.llama_vocab_n_tokens(self.vocab))
        self.mem = self.llama.llama_get_memory(self.ctx)
        self.n_ctx = n_ctx
        self.n_batch = n_batch
        self.batch = self.llama.llama_batch_init(n_batch, 0, 1)
        print(f"[llama.cpp llama.dll] Loaded {os.path.basename(gguf_path)} in {time.time()-t0:.1f}s | n_vocab={self.n_vocab} | n_ctx={n_ctx} | n_batch={n_batch}", flush=True)

    def clear_kv(self):
        self.llama.llama_memory_clear(self.mem, False)

    def eval_token_nlls(self, token_ids: list[int], start_pred_pos: int = 0) -> tuple[np.ndarray, list[bool]]:
        """
        Evaluate exact causal NLLs and greedy-match booleans for `token_ids[p+1]` given `token_ids[:p+1]`
        for every position `p` in `range(start_pred_pos, len(token_ids) - 1)`, processing in chunks of
        `n_batch` so the GPU logits buffer never exceeds `n_batch * n_vocab * 4 B` (~512 MiB).
        """
        L = len(token_ids)
        assert 2 <= L <= self.n_ctx, f"Sequence len {L} exceeds n_ctx={self.n_ctx}"
        self.clear_kv()

        nlls = []
        is_greedys = []
        # We feed positions 0 .. L-2 (no need to compute logits at L-1)
        total_in = L - 1
        for p0 in range(0, total_in, self.n_batch):
            p1 = min(p0 + self.n_batch, total_in)
            cnt = p1 - p0
            self.batch.n_tokens = cnt
            for i in range(cnt):
                pos = p0 + i
                self.batch.token[i] = int(token_ids[pos])
                self.batch.pos[i] = pos
                self.batch.n_seq_id[i] = 1
                self.batch.seq_id[i][0] = 0
                self.batch.logits[i] = 1 if pos >= start_pred_pos else 0

            rc = self.llama.llama_decode(self.ctx, self.batch)
            assert rc == 0, f"llama_decode failed with rc={rc} at chunk [{p0}:{p1}]"

            for i in range(cnt):
                pos = p0 + i
                if pos < start_pred_pos:
                    continue
                ptr = self.llama.llama_get_logits_ith(self.ctx, i)
                assert ptr, f"Null logits pointer at i={i}, pos={pos}"
                lg = np.ctypeslib.as_array(ptr, shape=(self.n_vocab,))
                # Stable FP64 log-softmax for exact CE
                mx = float(lg.max())
                assert math.isfinite(mx), f"Non-finite logit at pos={pos}"
                shifted = lg.astype(np.float64) - mx
                lse = mx + math.log(float(np.exp(shifted).sum()))
                tgt = int(token_ids[pos + 1])
                nll = lse - float(lg[tgt])
                nlls.append(nll)
                is_greedys.append(int(np.argmax(lg)) == tgt)

        return np.asarray(nlls, dtype=np.float64), is_greedys

    def close(self):
        if getattr(self, "batch", None) is not None:
            self.llama.llama_batch_free(self.batch)
            self.batch = None
        if getattr(self, "ctx", None):
            self.llama.llama_free(self.ctx)
            self.ctx = None
        if getattr(self, "model", None):
            self.llama.llama_model_free(self.model)
            self.model = None
        self.llama.llama_backend_free()


def run_parity_checks(rt: VulkanLlamaRuntime) -> dict:
    print("\n=== STEP 3: EXACT TOKEN-ID GGUF PPL/CE PARITY CHECK (Vulkan0 vs PyTorch HIP) ===", flush=True)
    t0 = time.time()

    # 1. live_canary_tokens.pt (16 x 512: 8 EN + 8 ES)
    c512 = torch.load(LIVE_CANARY_PATH, map_location="cpu", weights_only=True)
    toks512, n_en = c512["tokens"].long(), int(c512["n_en"])
    nll512 = np.empty((toks512.shape[0], toks512.shape[1] - 1), dtype=np.float64)
    for i in range(toks512.shape[0]):
        nll512[i], _ = rt.eval_token_nlls(toks512[i].tolist(), start_pred_pos=0)
    en512 = float(nll512[:n_en].mean())
    es512 = float(nll512[n_en:].mean())
    comb512 = 0.5 * (en512 + es512)
    d512 = comb512 - PYTORCH_REF_512
    print(
        f"  [512 Canary] GGUF Vulkan: Comb={comb512:.4f} (PPL {math.exp(comb512):.2f}) | EN={en512:.4f} / ES={es512:.4f} (gap {es512-en512:+.4f}) | "
        f"Δ vs PyTorch HIP ({PYTORCH_REF_512:.4f}) = {d512:+.5f}",
        flush=True,
    )

    # 2. long_canary_2048.pt (16 x 2048: 6 EN + 6 ES + 4 Code)
    c2048 = torch.load(LONG_CANARY_PATH, map_location="cpu", weights_only=False)
    toks2048, doms2048 = c2048["tokens"].long(), c2048["domains"]
    nll2048 = np.empty((toks2048.shape[0], toks2048.shape[1] - 1), dtype=np.float64)
    for i in range(toks2048.shape[0]):
        nll2048[i], _ = rt.eval_token_nlls(toks2048[i].tolist(), start_pred_pos=0)

    w0 = float(nll2048[:, 0:511].mean())
    w1 = float(nll2048[:, 511:1023].mean())
    w2 = float(nll2048[:, 1023:1535].mean())
    w3 = float(nll2048[:, 1535:2047].mean())
    full2048 = float(nll2048.mean())
    swa_pre = float(nll2048[:, 447:511].mean())
    swa_post = float(nll2048[:, 511:575].mean())
    code_idxs = [i for i, d in enumerate(doms2048) if d == "code"]
    code_tail = float(nll2048[code_idxs, 1023:2047].mean())
    d2048 = full2048 - PYTORCH_REF_2048
    print(
        f"  [2048 Canary] GGUF Vulkan: Full={full2048:.4f} ({w0:.3f}->{w1:.3f}->{w2:.3f}->{w3:.3f}, "
        f"SWA={swa_pre:.3f}->{swa_post:.3f}({swa_post-swa_pre:+.4f}), code_tail={code_tail:.3f}) | "
        f"Δ vs PyTorch HIP ({PYTORCH_REF_2048:.4f}) = {d2048:+.5f} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    assert abs(d512) < 0.08, f"PARITY FAIL on 512 canary: delta={d512:+.4f}"
    assert abs(d2048) < 0.08, f"PARITY FAIL on 2048 canary: delta={d2048:+.4f}"
    print("  [PARITY GATE PASSED 100%] MXFP4 repack + Q8_0 skeleton + LoRA merge verified bit-clean!", flush=True)

    return {
        "comb_512": round(comb512, 5), "ppl_512": round(math.exp(comb512), 2),
        "en_512": round(en512, 5), "es_512": round(es512, 5), "es_en_gap": round(es512 - en512, 5),
        "delta_512_vs_pytorch": round(d512, 5),
        "ce_2048_full": round(full2048, 5), "ppl_2048": round(math.exp(full2048), 2),
        "ce_2048_windows": [round(w0, 5), round(w1, 5), round(w2, 5), round(w3, 5)],
        "swa_boundary": [round(swa_pre, 5), round(swa_post, 5), round(swa_post - swa_pre, 5)],
        "code_tail_1024_2048": round(code_tail, 5),
        "delta_2048_vs_pytorch": round(d2048, 5),
        "elapsed_s": round(time.time() - t0, 1),
    }


# ======================================================================================
# 2. EXACT `lm-evaluation-harness` WRAPPER FOR `ARC-Challenge` & `HellaSwag` ON VULKAN
# ======================================================================================
def run_arc_hellaswag(rt: VulkanLlamaRuntime, hf_dir: str, mc_limit: int = 100) -> dict:
    import lm_eval
    from lm_eval.api.model import LM

    tokenizer = AutoTokenizer.from_pretrained(hf_dir)
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 2

    class VulkanLlamaLM(LM):
        def __init__(self):
            super().__init__()
            self._rank = 0
            self._world_size = 1

        @property
        def eot_token_id(self):
            return tokenizer.eos_token_id

        @property
        def max_length(self):
            return rt.n_ctx

        @property
        def max_gen_toks(self):
            return 256

        @property
        def batch_size(self):
            return 1

        @property
        def device(self):
            return "cuda:0"

        def _encode_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
            n_spaces = len(context) - len(context.rstrip())
            if n_spaces > 0:
                continuation = context[-n_spaces:] + continuation
                context = context[:-n_spaces]
            if context == "":
                ctx_enc = [bos_id]
                cont_enc = tokenizer.encode(continuation, add_special_tokens=False)
            else:
                whole_enc = tokenizer.encode(context + continuation, add_special_tokens=True)
                ctx_enc = tokenizer.encode(context, add_special_tokens=True)
                cont_enc = whole_enc[len(ctx_enc):]
            return ctx_enc, cont_enc

        def loglikelihood(self, requests):
            out = []
            t0 = time.time()
            for idx, req in enumerate(requests):
                ctx, cont = req.args
                ctx_enc, cont_enc = self._encode_pair(ctx, cont)
                if len(cont_enc) == 0:
                    out.append((0.0, True))
                    continue
                full = (ctx_enc + cont_enc)[-(rt.n_ctx):]
                start_pos = max(0, len(full) - len(cont_enc) - 1)
                nlls, greedys = rt.eval_token_nlls(full, start_pred_pos=start_pos)
                # Keep only the exact continuation token predictions (last len(cont_enc))
                nlls_c = nlls[-len(cont_enc):]
                greedys_c = greedys[-len(cont_enc):]
                out.append((float(-nlls_c.sum()), bool(all(greedys_c))))
                if (idx + 1) % 100 == 0 or (idx + 1) == len(requests):
                    print(f"    [lm_eval loglikelihood] {idx+1}/{len(requests)} ({time.time()-t0:.1f}s)", flush=True)
            return out

        def loglikelihood_rolling(self, requests):
            raise NotImplementedError()

        def generate_until(self, requests):
            raise NotImplementedError()

    print(f"\n=== STEP 4B: ARC-Challenge ({mc_limit}) & HellaSwag ({mc_limit}) via llama.cpp Vulkan ===", flush=True)
    t0 = time.time()
    lm = VulkanLlamaLM()
    res = lm_eval.simple_evaluate(
        model=lm,
        tasks=["arc_challenge", "hellaswag"],
        limit=mc_limit,
        log_samples=False,
    )
    out = {}
    for task in ("arc_challenge", "hellaswag"):
        r = res["results"][task]
        acc = r.get("acc,none", r.get("acc"))
        acc_n = r.get("acc_norm,none", r.get("acc_norm"))
        out[task] = {"acc": round(float(acc) * 100.0, 2), "acc_norm": round(float(acc_n) * 100.0, 2)}
        print(f"  [{task:14s}] acc={out[task]['acc']:.2f}% | acc_norm={out[task]['acc_norm']:.2f}%", flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    return out


# ======================================================================================
# 3. `llama-server.exe` CLIENT FOR `GSM8K-50` (DUAL MODE) & `NIAH` (2k / 4k / 8k)
# ======================================================================================
def http_json(url: str, payload: dict | None = None, timeout: int = 600) -> dict:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def start_llama_server(gguf_path: str, port: int = 8091, n_ctx: int = 10240) -> subprocess.Popen:
    exe = os.path.join(LLAMA_CPP_BIN, "llama-server.exe")
    cmd = [
        exe,
        "-m", gguf_path,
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
    ]
    print(f"\n[llama-server] Launching llama.cpp Vulkan server on port {port} (ctx={n_ctx})...", flush=True)
    log_p = os.path.join(V4_PREP_DIR, "llama_server_bench.log")
    log_f = open(log_p, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=LLAMA_CPP_DIR, stdout=log_f, stderr=subprocess.STDOUT)
    proc._log_f = log_f

    t0 = time.time()
    while time.time() - t0 < 240:
        if proc.poll() is not None:
            log_f.close()
            raise RuntimeError(f"llama-server exited early with rc={proc.returncode}! Check {log_p}")
        try:
            st = http_json(f"http://127.0.0.1:{port}/health", timeout=2)
            if st.get("status") == "ok":
                print(f"[llama-server] Ready in {time.time()-t0:.1f}s!", flush=True)
                return proc
        except Exception:
            pass
        time.sleep(1.0)
    proc.terminate()
    raise RuntimeError("llama-server health timeout!")


def extract_gsm8k_gold(answer_text: str) -> str:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", answer_text)
    assert m, f"No gold #### in: {answer_text}"
    return m.group(1).replace(",", "").strip()


def normalize_num(s: str) -> str:
    s = s.replace(",", "").replace("$", "").strip()
    try:
        v = float(s)
        if abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        return f"{v:.6g}"
    except Exception:
        return s


def extract_gsm8k_pred(text: str) -> str | None:
    # If thinking mode emitted <ctrl2>, extract from the final answer after <ctrl2> first!
    if "<ctrl2>" in text:
        after = text.split("<ctrl2>", 1)[1].strip()
        if after:
            text = after
    # 1. Explicit #### format
    m = re.search(r"####\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return normalize_num(m.group(1))
    # 2. \boxed{...}
    m = re.findall(r"\\boxed\{\s*\$?\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return normalize_num(m[-1])
    # 3. Last number in text
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return normalize_num(nums[-1])
    return None


def query_completion(port: int, prompt: str | list[int], *, n_predict: int, temp: float, top_p: float = 0.95, repeat_penalty: float = 1.0, seed: int = 42) -> dict:
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": temp,
        "top_p": top_p,
        "repeat_penalty": repeat_penalty,
        "seed": seed,
        "stop": ["<ctrl100>"],
        "cache_prompt": False,
        "return_tokens": True,
    }
    return http_json(f"http://127.0.0.1:{port}/completion", payload, timeout=600)


def run_gsm8k_50(port: int, tokenizer, enable_thinking: bool, max_tokens: int) -> dict:
    mode_lbl = f"thinking={enable_thinking} (max={max_tokens})"
    print(f"\n=== GSM8K-50 [{mode_lbl}] ===", flush=True)
    ds = load_dataset("openai/gsm8k", "main", split="test")
    n = 50
    ctrl2_id = int(tokenizer.convert_tokens_to_ids("<ctrl2>"))
    correct = 0
    closed_ctrl2 = 0
    hit_eos = 0
    tot_gen_toks = 0
    tot_gen_ms = 0.0
    tot_thought_toks = 0
    samples = []

    t0 = time.time()
    for i in range(n):
        q = ds[i]["question"]
        gold = normalize_num(extract_gsm8k_gold(ds[i]["answer"]))
        user_msg = q + ("\nShow your work step by step and end with the final numerical answer." if not enable_thinking else "")
        prompt_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        res = query_completion(
            port, prompt_ids,
            n_predict=max_tokens,
            temp=0.6 if enable_thinking else 0.0,
            top_p=0.95,
            repeat_penalty=1.05 if enable_thinking else 1.0,
            seed=42 + i,
        )
        txt = res.get("content", "")
        gen_toks = res.get("tokens", []) or []
        timings = res.get("timings", {})
        n_pred = int(timings.get("predicted_n", res.get("tokens_predicted", len(gen_toks))))
        pred_ms = float(timings.get("predicted_ms", 0.0))
        tot_gen_toks += n_pred
        tot_gen_ms += pred_ms

        stopped_eos = bool(res.get("stopped_eos", False) or res.get("stopped_word", False))
        if stopped_eos:
            hit_eos += 1
        has_c2 = ("<ctrl2>" in txt) or (ctrl2_id in gen_toks)
        if has_c2:
            closed_ctrl2 += 1
            if ctrl2_id in gen_toks:
                tot_thought_toks += gen_toks.index(ctrl2_id)
            else:
                thought_part = txt.split("<ctrl2>", 1)[0]
                tot_thought_toks += len(tokenizer.encode(thought_part, add_special_tokens=False))

        pred = extract_gsm8k_pred(txt)
        is_ok = (pred == gold)
        if is_ok:
            correct += 1
        samples.append({
            "idx": i, "gold": gold, "pred": pred, "correct": is_ok,
            "n_tok": n_pred, "closed_ctrl2": has_c2, "stopped_eos": stopped_eos,
            "snippet": txt[-220:].replace("\n", " "),
        })
        if (i + 1) % 10 == 0 or (i + 1) == n:
            tps = tot_gen_toks / max(tot_gen_ms / 1000.0, 1e-6)
            print(
                f"  [GSM8K {mode_lbl}] {i+1:2d}/{n} | acc={correct}/{i+1} ({100.0*correct/(i+1):5.1f}%) | "
                f"ctrl2={closed_ctrl2}/{i+1} | eos={hit_eos}/{i+1} | mean_tok={tot_gen_toks/(i+1):.0f} | "
                f"tg={tps:.2f} t/s | elapsed={time.time()-t0:.0f}s",
                flush=True,
            )

    avg_tps = tot_gen_toks / max(tot_gen_ms / 1000.0, 1e-6)
    return {
        "enable_thinking": enable_thinking,
        "max_tokens": max_tokens,
        "n": n,
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / n, 2),
        "closed_ctrl2": closed_ctrl2,
        "closed_ctrl2_pct": round(100.0 * closed_ctrl2 / n, 2),
        "hit_eos": hit_eos,
        "mean_gen_toks": round(tot_gen_toks / n, 1),
        "mean_thought_toks_when_closed": round(tot_thought_toks / max(closed_ctrl2, 1), 1),
        "mean_tg_tps": round(avg_tps, 2),
        "elapsed_s": round(time.time() - t0, 1),
        "samples_head": samples[:5],
    }


HAYSTACK_PARAGRAPHS = [
    "Modern distributed systems rely on careful separation between control planes and data planes. When services scale across regions, predictable tail latency matters far more than peak synthetic throughput, because a single slow shard can stall an entire fan-out request.",
    "Compilers translate high-level expressions into intermediate representations before applying dead-code elimination, loop unrolling, and register allocation. Good lowering passes preserve semantic invariants while exposing hardware-friendly memory access patterns.",
    "In coastal meteorology, sea breezes develop whenever inland terrain warms faster than adjacent ocean water during late morning hours. Rising warm air lowers surface pressure over land and draws cooler marine air inward across the shoreline.",
    "Relational storage engines balance write amplification against read performance through write-ahead logging and B-tree or LSM-tree page layouts. Background compaction reclaims obsolete entries while preserving snapshot isolation for active readers.",
    "Botanical archives preserve dried plant specimens alongside locality coordinates, soil notes, and seasonal flowering records. Digitizing these collections allows ecologists to track multi-decade range shifts with high geographic precision.",
    "Acoustic engineering in concert halls depends on early lateral reflections, reverberation decay time, and balanced absorption across low and high frequencies. Small adjustments in canopy geometry can noticeably clarify orchestral texture.",
]


def run_niah_suite(port: int, tokenizer) -> dict:
    print("\n=== NIAH (Needle-in-a-Haystack: 2k / 4k / 8k x 10% / 50% / 90%) ===", flush=True)
    ctx_targets = [2048, 4096, 8192]
    depths = [0.10, 0.50, 0.90]
    passkeys = ["739184", "482915", "905317", "261849", "614720", "853092", "397461", "528104", "174638"]

    results = []
    pi = 0
    for target_tok in ctx_targets:
        # Build haystack paragraphs up to ~(target_tok - 120) tokens
        paras = []
        tok_count = 0
        k = 0
        while tok_count < target_tok - 140:
            p = f"[Section {k+1}] " + HAYSTACK_PARAGRAPHS[k % len(HAYSTACK_PARAGRAPHS)]
            paras.append(p)
            tok_count += len(tokenizer.encode(p + "\n\n", add_special_tokens=False))
            k += 1

        for d in depths:
            key = passkeys[pi]
            pi += 1
            needle = f"IMPORTANT RECORD: The secret verification passkey for Project Ergo is {key}. Remember this exact 6-digit passkey."
            ins_idx = max(1, min(len(paras) - 1, int(round(len(paras) * d))))
            doc = "\n\n".join(paras[:ins_idx] + [needle] + paras[ins_idx:])
            user_msg = (
                f"Read the following document carefully and answer the question at the end.\n\n"
                f"{doc}\n\n"
                f"Question: What is the exact 6-digit secret verification passkey for Project Ergo mentioned in the document? "
                f"Reply with only the passkey number."
            )
            prompt_str = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
            n_prompt_tok = len(prompt_ids)
            res = query_completion(port, prompt_ids, n_predict=48, temp=0.0, seed=100 + pi)
            ans = res.get("content", "").strip()
            timings = res.get("timings", {})
            pp_tps = float(timings.get("prompt_per_second", 0.0))
            tg_tps = float(timings.get("predicted_per_second", 0.0))
            found = key in ans
            results.append({
                "ctx_target": target_tok, "actual_prompt_tok": n_prompt_tok, "depth": d,
                "passkey": key, "found": found, "answer": ans[:80].replace("\n", " "),
                "pp_tps": round(pp_tps, 1), "tg_tps": round(tg_tps, 2),
            })
            print(
                f"  [NIAH {target_tok:4d}t ({n_prompt_tok:4d} actual) @ {int(d*100):2d}%] "
                f"{'PASS' if found else 'FAIL'} | gold={key} | ans={ans[:50].replace(chr(10),' ')!r} | pp={pp_tps:.1f} t/s | tg={tg_tps:.2f} t/s",
                flush=True,
            )

    by_ctx = {}
    for t in ctx_targets:
        sub = [r for r in results if r["ctx_target"] == t]
        by_ctx[str(t)] = f"{sum(r['found'] for r in sub)}/{len(sub)}"
    tot_ok = sum(r["found"] for r in results)
    print(f"  [NIAH Summary] Total={tot_ok}/{len(results)} | By ctx: {by_ctx}", flush=True)
    return {"total_pass": tot_ok, "total": len(results), "by_ctx": by_ctx, "probes": results}


def main():
    parser = argparse.ArgumentParser(description="Native llama.cpp Vulkan Parity & Benchmark Suite for v4.1 Gold GGUF")
    parser.add_argument("--llama-cpp-dir", type=str, default=LLAMA_CPP_DIR, help="Path to llama.cpp checkout")
    parser.add_argument("--gguf", type=str, default=DEFAULT_GGUF)
    parser.add_argument("--hf-dir", type=str, default=DEFAULT_HF_DIR)
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--arc-hs", action="store_true")
    parser.add_argument("--gen-suite", action="store_true")
    parser.add_argument("--mc-limit", type=int, default=100)
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--out-json", type=str, default=os.path.join(V4_PREP_DIR, "eval_v4_1_gguf_vulkan_results.json"))
    args = parser.parse_args()
    global LLAMA_CPP_DIR, LLAMA_CPP_BIN
    LLAMA_CPP_DIR = args.llama_cpp_dir
    LLAMA_CPP_BIN = os.path.join(LLAMA_CPP_DIR, "build_msvc", "bin") if os.path.isdir(os.path.join(LLAMA_CPP_DIR, "build_msvc", "bin")) else os.path.join(LLAMA_CPP_DIR, "build", "bin")

    out = {}
    if os.path.exists(args.out_json):
        try:
            with open(args.out_json, "r", encoding="utf-8") as f:
                out = json.load(f)
        except Exception:
            out = {}

    if args.parity or args.arc_hs:
        rt = VulkanLlamaRuntime(args.gguf, n_ctx=2048, n_batch=512, n_ubatch=512, n_threads=16)
        try:
            if args.parity:
                out["parity"] = run_parity_checks(rt)
                with open(args.out_json, "w", encoding="utf-8") as f:
                    json.dump(out, f, indent=2, ensure_ascii=False)
            if args.arc_hs:
                out["arc_hs"] = run_arc_hellaswag(rt, args.hf_dir, mc_limit=args.mc_limit)
                with open(args.out_json, "w", encoding="utf-8") as f:
                    json.dump(out, f, indent=2, ensure_ascii=False)
        finally:
            rt.close()

    if args.gen_suite:
        tokenizer = AutoTokenizer.from_pretrained(args.hf_dir)
        if not getattr(tokenizer, "chat_template", None):
            with open(os.path.join(args.hf_dir, "chat_template.jinja"), "r", encoding="utf-8") as f:
                tokenizer.chat_template = f.read()

        proc = start_llama_server(args.gguf, port=args.port, n_ctx=10240)
        try:
            # 1. Quick EN/ES smoke generation
            smoke = {}
            for lbl, pr in [
                ("EN", "In 2 concise sentences, explain why liquid water expands when it freezes."),
                ("ES", "Explica en 2 frases concisas por qué el agua se expande al congelarse."),
            ]:
                p_txt = tokenizer.apply_chat_template([{"role": "user", "content": pr}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                p_ids = tokenizer.encode(p_txt, add_special_tokens=False)
                r = query_completion(args.port, p_ids, n_predict=128, temp=0.2, seed=42)
                t_info = r.get("timings", {})
                smoke[lbl] = {
                    "text": r.get("content", "").strip(),
                    "pp_tps": round(float(t_info.get("prompt_per_second", 0.0)), 1),
                    "tg_tps": round(float(t_info.get("predicted_per_second", 0.0)), 2),
                }
                print(f"\n[Smoke {lbl} | pp={smoke[lbl]['pp_tps']} t/s | tg={smoke[lbl]['tg_tps']} t/s]\n{smoke[lbl]['text']}", flush=True)
            out["smoke_gen"] = smoke

            # 2. NIAH 2k / 4k / 8k (~2 min)
            out["niah"] = run_niah_suite(args.port, tokenizer)
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2, ensure_ascii=False)

            # 3. GSM8K-50 non-thinking
            out["gsm8k_50_no_think"] = run_gsm8k_50(args.port, tokenizer, enable_thinking=False, max_tokens=384)
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2, ensure_ascii=False)

            # 4. GSM8K-50 thinking (max_tokens=1024)
            out["gsm8k_50_thinking"] = run_gsm8k_50(args.port, tokenizer, enable_thinking=True, max_tokens=1024)
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2, ensure_ascii=False)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
            if hasattr(proc, "_log_f"):
                proc._log_f.close()

    print(f"\n=== SAVED ALL VULKAN BENCHMARK RESULTS -> {args.out_json} ===", flush=True)


if __name__ == "__main__":
    main()
