"""
Streaming Builder & Assembler for `Ergo-48B-SlimMoE-v3` (Native `ErgoForCausalLM`, BF16).

Validated Recipe (Pre-Flight Go Verdict from `verify_slim_moe_pre_v3.py`):
  - Architecture: 100% standard `transformers.models.ergo.ErgoForCausalLM` with
    `moe_intermediate_size = 96` (uniform across all 63 MoE layers L01..L63; L00 intact dense).
    Total: 48.59B params (24.01B active/token), 90.50 GiB BF16 -> +9.24 GiB headroom on 99.74 GiB VGM.
  - Neuron Selection: `NormAware_L2` (`sqrt(mean((w_tilde * act)^2)) * ||d_i * exp_norm[e]||_2`).
  - Compensation: Closed-form Pre-RMSNorm Ridge (`96x96` solved in CPU FP64, `lam_rel = 0.3`)
    with cold-expert safeguards (`T_e < 32 -> dW=0`, `32 <= T_e < 2*d_k -> lam boost`) +
    per-expert post-RMSNorm scale `c_e in [0.5, 1.2]` folded cleanly into `post_expert_norm.weight`.
  - On-Policy Error Feedback: Propagates `H_student` across all 196,608 calibration tokens
    (`calib_tokens.pt`, `384 x 512`), fitting Ridge against `teacher_l(X_student)` on-policy.
  - Live Held-Out Canary (8k tokens = 8 EN + 8 ES, strictly disjoint from train):
    Dual-stream propagation (`H_s_val` vs `H_t_val`) logging live drift (`X_cos`, `Y_cos`,
    `va_MSE`, `EffRank`) at every layer and computing exact FP32 causal-shifted Step-0 CE Loss
    (EN / ES / Combined: `Slim-v3` vs `Teacher 1.1T`) upon closing L63!

Engineering Safeguards:
  1. Upfront full `ErgoForCausalLM` skeleton check on `meta` device (0 RAM) verifying 1:1
     exact key names & shapes for all 1,149 tensors before downloading shard 0.
  2. Direct 1-shard-per-layer HF export (atomic `.tmp` -> `os.replace`, transposed to native
     `ErgoForCausalLM` layout) + `model.safetensors.index.json` over those final files
     (zero 100 GB temporary repacking copy).
  3. Fused outer `for e in range(256)` loop: dequantizes each expert MXFP4 -> BF16 ONCE
     (exact precision, ~0.13 GB VRAM per expert!) and micro-chunks hot experts (`<= 4096` tok).
  4. Depth-1 background prefetch thread (`queue.Queue(maxsize=1)`) downloading shard `l+1`
     into isolated `tmp_shards/L{l+1:02d}/` while GPU computes `l`, reusing local caches
     (`l32_shard_cache/`, `extrema_cache/`) without re-downloading or deleting them, with
     a mandatory `35 GiB` disk safety brake.
  5. Atomic per-layer `resume_state.pt` for instant crash/power-loss recovery + `--smoke-test`
     mode validating `meta` check, `L00` + isolated `L02` (`canary_L02.pt`), atomic write,
     `strict=True` reload, and timing estimate before launching the full 64-layer run.
"""

import argparse
import csv
import gc
import json
import math
import os
import queue
import shutil
import sys
import threading
import time

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer
from transformers.models.ergo.configuration_ergo import ErgoConfig
from transformers.models.ergo.modeling_ergo import (
    ErgoAttention,
    ErgoDecoderLayer,
    ErgoForCausalLM,
    ErgoMLP,
    ErgoResidualGate,
    ErgoRMSNorm,
    ErgoRotaryEmbedding,
    ErgoSharedExpert,
)

V3_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V3_PREP_DIR)
V2_1_PREP_DIR = os.path.join(WORKSPACE_DIR, "v2_1_prep")
SCOUT_DIR = os.path.join(V2_1_PREP_DIR, "scout")

META_DIR = os.path.join(V2_1_PREP_DIR, "ergo_meta")
CALIB_TOKENS_PATH = os.path.join(V2_1_PREP_DIR, "calib_tokens.pt")
TOKENIZER_SRC_DIR = os.path.join(WORKSPACE_DIR, "ergo-48b-dense-v2.1")
DEFAULT_OUT_DIR = os.path.join(WORKSPACE_DIR, "ergo-48b-slim-moe-v3")

LIVE_CANARY_PATH = os.path.join(V3_PREP_DIR, "live_canary_tokens.pt")
RESUME_STATE_PATH = os.path.join(V3_PREP_DIR, "resume_state.pt")
PROGRESS_CSV_PATH = os.path.join(V3_PREP_DIR, "v3_progress.csv")
TMP_SHARDS_ROOT = os.path.join(V3_PREP_DIR, "tmp_shards")
SMOKE_DIR = os.path.join(V3_PREP_DIR, "smoke_test_out")

LOCAL_SHARD_CACHES = [
    os.path.join(SCOUT_DIR, "l32_shard_cache"),
    os.path.join(SCOUT_DIR, "extrema_cache"),
]

REPO_ID = "Amazon-FMR/Ergo"
MIN_FREE_DISK_GIB = 35.0
D_KEEP = 96
LAM_REL = 0.3
CE_CLAMP_LO = 0.5
CE_CLAMP_HI = 1.2
EXPERT_MICRO_CHUNK = 4096
ATTN_MICRO_BATCH = 8
SKIP_EVAL_DOCS = 2000

FP4_E2M1_VALS = [
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
   -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def load_weight_map() -> dict:
    with open(os.path.join(META_DIR, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
        return json.load(f)["weight_map"]


def load_raw_config() -> dict:
    with open(os.path.join(META_DIR, "config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def build_clean_v3_config_dict(d_keep: int = D_KEEP) -> dict:
    raw = load_raw_config()
    raw.pop("quantization_config", None)
    raw["moe_intermediate_size"] = d_keep
    raw["torch_dtype"] = "bfloat16"
    raw["architectures"] = ["ErgoForCausalLM"]
    return raw


def load_v3_ergo_config(d_keep: int = D_KEEP) -> ErgoConfig:
    return ErgoConfig(**build_clean_v3_config_dict(d_keep))


def check_disk_safety_or_stop(context: str):
    free_gib = shutil.disk_usage(V3_PREP_DIR).free / (1024 ** 3)
    if free_gib < MIN_FREE_DISK_GIB:
        print(
            f"STOPPED_LOW_DISK_SPACE [{context}]: Free disk space is {free_gib:.2f} GiB "
            f"(< {MIN_FREE_DISK_GIB:.1f} GiB safety threshold). All completed shards & resume_state.pt preserved.",
            flush=True,
        )
        sys.exit(0)


def find_existing_local_shard(shard_name: str) -> str | None:
    for d in LOCAL_SHARD_CACHES:
        cand = os.path.join(d, shard_name)
        if os.path.exists(cand) and os.path.getsize(cand) > 100_000_000:
            return cand
    return None


def acquire_shard(shard_name: str, tag: str, max_retries: int = 5) -> tuple[str, bool, str | None]:
    """
    Return `(shard_path, is_temp, temp_dir_to_cleanup)`.
    Reuses persistent local caches (L02, L32, L63) without copying or deleting them.
    Downloads into an isolated per-tag subfolder `tmp_shards/{tag}/` so cleanup never races with prefetch.
    """
    existing = find_existing_local_shard(shard_name)
    if existing is not None:
        return existing, False, None

    check_disk_safety_or_stop(f"before {shard_name}")
    sub_dir = os.path.join(TMP_SHARDS_ROOT, tag)
    os.makedirs(sub_dir, exist_ok=True)
    cache_sub = os.path.join(sub_dir, "_hf_cache")
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            path = hf_hub_download(
                repo_id=REPO_ID,
                filename=shard_name,
                local_dir=sub_dir,
                cache_dir=cache_sub,
            )
            return path, True, sub_dir
        except Exception as e:
            last_err = e
            wait_s = min(30, 5 * attempt)
            print(f"  [Download Retry {attempt}/{max_retries}] {shard_name}: {e} (waiting {wait_s}s)", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Failed to download {shard_name} after {max_retries} attempts: {last_err}")


def cleanup_isolated_dir(temp_dir: str | None):
    if temp_dir and os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)


def atomic_save_safetensors(tensors: dict[str, torch.Tensor], out_path: str):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = out_path + ".tmp"
    save_file(tensors, tmp_path)
    os.replace(tmp_path, out_path)


def atomic_save_torch(obj: dict, out_path: str):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = out_path + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, out_path)


# ======================================================================================
# 1. FULL `meta` DEVICE SKELETON VERIFICATION (0 RAM, 0 GPU) BEFORE DOWNLOADING SHARD 0
# ======================================================================================
def verify_full_meta_skeleton(d_keep: int = D_KEEP) -> dict[str, tuple[int, ...]]:
    """
    Instantiate full `ErgoForCausalLM` on `meta` device (0 RAM) and verify 1:1 exact key names
    and shapes against our planned 65-shard export map (`embed_tokens`, `L00`, `L01..L63`, `norm`, `lm_head`).
    """
    cfg = load_v3_ergo_config(d_keep)
    assert not cfg.tie_word_embeddings, "Expected tie_word_embeddings=False for Amazon-FMR/Ergo"

    with torch.device("meta"):
        model = ErgoForCausalLM(cfg)
    meta_sd = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    del model

    H = cfg.hidden_size
    V = cfg.vocab_size
    qkv_out = (cfg.num_attention_heads + 2 * cfg.num_key_value_heads) * cfg.head_dim
    hd = cfg.head_dim
    E = cfg.num_experts

    planned: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (V, H),
        "model.norm.weight": (H,),
        "lm_head.weight": (V, H),
    }
    # Layer 0 (intact dense)
    p0 = "model.layers.0."
    planned.update({
        p0 + "self_attn.qkv_proj.weight": (qkv_out, H),
        p0 + "self_attn.o_proj.weight": (H, H),
        p0 + "self_attn.q_norm.weight": (hd,),
        p0 + "self_attn.k_norm.weight": (hd,),
        p0 + "mlp.up_proj.weight": (cfg.first_dense_intermediate_size, H),
        p0 + "mlp.down_proj.weight": (H, cfg.first_dense_intermediate_size),
        p0 + "input_layernorm.weight": (H,),
        p0 + "post_attention_layernorm.weight": (H,),
        p0 + "pre_feedforward_layernorm.weight": (H,),
        p0 + "post_feedforward_layernorm.weight": (H,),
        p0 + "attention_residual_gate.weight": (H,),
        p0 + "feedforward_residual_gate.weight": (H,),
    })
    # Layers 1..63 (slimmed MoE with transposed ErgoExperts layout)
    for l in range(1, cfg.num_hidden_layers):
        pl = f"model.layers.{l}."
        planned.update({
            pl + "self_attn.qkv_proj.weight": (qkv_out, H),
            pl + "self_attn.o_proj.weight": (H, H),
            pl + "self_attn.q_norm.weight": (hd,),
            pl + "self_attn.k_norm.weight": (hd,),
            pl + "mlp.experts.up_proj": (E, H, d_keep),
            pl + "mlp.experts.down_proj": (E, d_keep, H),
            pl + "mlp.experts.post_expert_norm.weight": (E, H),
            pl + "mlp.gate.e_score_correction_bias": (E,),
            pl + "mlp.gate.linear.weight": (E, H),
            pl + "mlp.shared_experts.up_proj.weight": (cfg.shared_intermediate_size, H),
            pl + "mlp.shared_experts.down_proj.weight": (H, cfg.shared_intermediate_size),
            pl + "mlp.shared_experts.norm.weight": (H,),
            pl + "input_layernorm.weight": (H,),
            pl + "post_attention_layernorm.weight": (H,),
            pl + "pre_feedforward_layernorm.weight": (H,),
            pl + "post_feedforward_layernorm.weight": (H,),
            pl + "attention_residual_gate.weight": (H,),
            pl + "feedforward_residual_gate.weight": (H,),
        })

    missing = set(meta_sd.keys()) - set(planned.keys())
    unexpected = set(planned.keys()) - set(meta_sd.keys())
    shape_mismatch = {k: (planned[k], meta_sd[k]) for k in meta_sd if k in planned and planned[k] != meta_sd[k]}
    if missing or unexpected or shape_mismatch:
        raise RuntimeError(
            f"[META SKELETON CHECK FAILED] missing={len(missing)} ({list(missing)[:3]}), "
            f"unexpected={len(unexpected)} ({list(unexpected)[:3]}), shape_mismatch={list(shape_mismatch.items())[:3]}"
        )
    print(
        f"[META SKELETON CHECK PASSED] 1:1 match across all {len(meta_sd)} tensors of native "
        f"ErgoForCausalLM(moe_intermediate_size={d_keep}, tie_word_embeddings={cfg.tie_word_embeddings}).",
        flush=True,
    )
    return meta_sd


# ======================================================================================
# LIVE HELD-OUT CANARY TOKENS (8 EN + 8 ES, strictly disjoint from calib_tokens.pt)
# ======================================================================================
def ensure_live_canary_tokens() -> tuple[torch.Tensor, int]:
    """Return `(all_tokens [16, 512], n_en=8)` strictly disjoint from `calib_tokens.pt`."""
    if os.path.exists(LIVE_CANARY_PATH):
        d = torch.load(LIVE_CANARY_PATH, map_location="cpu", weights_only=True)
        return d["tokens"].long(), int(d["n_en"])

    print("[Prep] Building strictly held-out 8k live canary (8 EN + 8 ES, skip=2000)...", flush=True)
    tok = AutoTokenizer.from_pretrained(TOKENIZER_SRC_DIR, trust_remote_code=True)
    eos = tok.eos_token_id

    def _pull(ds_name, subset, n_seqs=8, seq_len=512):
        it = iter(load_dataset(ds_name, name=subset, split="train", streaming=True))
        for _ in range(SKIP_EVAL_DOCS):
            next(it)
        chunks, buf = [], []
        for row in it:
            txt = row.get("text", "")
            if not txt or len(txt) < 100:
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            if not ids:
                continue
            buf.extend(ids)
            if eos is not None:
                buf.append(eos)
            while len(buf) >= seq_len and len(chunks) < n_seqs:
                chunks.append(buf[:seq_len])
                buf = buf[seq_len:]
            if len(chunks) >= n_seqs:
                break
        return torch.tensor(chunks, dtype=torch.int32)

    en_t = _pull("HuggingFaceFW/fineweb-edu", "sample-10BT", 8, 512)
    es_t = _pull("HuggingFaceFW/fineweb-2", "spa_Latn", 8, 512)
    all_t = torch.cat([en_t, es_t], dim=0)
    atomic_save_torch({"tokens": all_t, "n_en": 8}, LIVE_CANARY_PATH)
    print(f"  Saved {LIVE_CANARY_PATH}: shape={tuple(all_t.shape)} (8 EN + 8 ES)", flush=True)
    return all_t.long(), 8


# ======================================================================================
# DEPTH-1 BACKGROUND PREFETCHER (downloads shard l+1 while GPU processes l)
# ======================================================================================
class ShardPrefetcher:
    def __init__(self, layer_tasks: list[tuple[int, str]]):
        self._tasks = layer_tasks
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)

    def start(self):
        self._thread.start()

    def _worker(self):
        for layer_idx, shard_name in self._tasks:
            if self._stop.is_set():
                return
            try:
                path, is_temp, tmp_dir = acquire_shard(shard_name, f"L{layer_idx:02d}")
                self._q.put((layer_idx, path, is_temp, tmp_dir, None))
            except Exception as e:
                self._q.put((layer_idx, None, False, None, e))
                return

    def get_next(self):
        item = self._q.get()
        layer_idx, path, is_temp, tmp_dir, err = item
        if err is not None:
            raise err
        return layer_idx, path, is_temp, tmp_dir

    def stop(self):
        self._stop.set()


# ======================================================================================
# MATH HELPERS: EXACT MXFP4->BF16 PER-EXPERT DEQUANT, ATTENTION, ROUTING, EFFRANK
# ======================================================================================
@torch.no_grad()
def dequantize_single_expert_mxfp4_to_bf16(
    packed_e: torch.Tensor,   # [Out, HalfIn] uint8 CPU
    scale_e: torch.Tensor,    # [Out, In//32] uint8 CPU
    lut_bf16: torch.Tensor,   # [16] bf16 GPU
    device: torch.device,
) -> torch.Tensor:
    """Exact MXFP4 -> BF16 dequantization for ONE expert (zero FP8 clamping error, ~0.067 GB VRAM)."""
    p = packed_e.to(device)
    s = scale_e.to(device)
    Out, HalfIn = p.shape
    low = (p & 0x0F).to(torch.int32)
    high = ((p >> 4) & 0x0F).to(torch.int32)
    exp_scales = torch.ldexp(
        torch.ones_like(s, dtype=torch.bfloat16), s.to(torch.int32) - 127
    ).repeat_interleave(32, dim=-1)
    out = torch.empty((Out, HalfIn * 2), dtype=torch.bfloat16, device=device)
    out[:, 0::2] = lut_bf16[low] * exp_scales[:, 0::2]
    out[:, 1::2] = lut_bf16[high] * exp_scales[:, 1::2]
    del p, s, low, high, exp_scales
    return out


def build_causal_mask(seq_len: int, sliding_window: int | None, device: torch.device, dtype: torch.dtype):
    if sliding_window is None or seq_len <= sliding_window:
        return None
    idx = torch.arange(seq_len, device=device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    allowed = (diff >= 0) & (diff < sliding_window)
    mask = torch.full((1, 1, seq_len, seq_len), torch.finfo(dtype).min, device=device, dtype=dtype)
    mask.masked_fill_(allowed.unsqueeze(0).unsqueeze(0), 0.0)
    return mask


@torch.no_grad()
def compute_eff_rank_random(h_cpu: torch.Tensor, seed: int = 123, n_samples: int = 512) -> float:
    flat = h_cpu.reshape(-1, h_cpu.shape[-1])
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(flat.shape[0], generator=g)[: min(n_samples, flat.shape[0])]
    sample = flat[idx].float()
    centered = sample - sample.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(centered)
    p = sv.pow(2)
    p = p / (p.sum() + 1e-12)
    return float(math.exp(-(p * (p + 1e-12).log()).sum().item()))


@torch.no_grad()
def native_route_all(
    x_flat_cpu: torch.Tensor,
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    top_k: int,
    routed_scale: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-route all tokens ONCE so the fused outer `for e in range(256)` loop touches each expert ONCE."""
    N = x_flat_cpu.shape[0]
    all_idx = torch.empty((N, top_k), dtype=torch.int16)
    all_w = torch.empty((N, top_k), dtype=torch.float32)
    gk = gate_kernel.float().to(device)
    rb = router_bias.float().to(device).unsqueeze(0)

    for s0 in range(0, N, 4096):
        s1 = min(s0 + 4096, N)
        xc = x_flat_cpu[s0:s1].to(device=device, dtype=torch.float32)
        scores = (xc @ gk).sigmoid()
        tk_i = (scores + rb).topk(top_k, dim=-1, sorted=False).indices
        tk_w = scores.gather(1, tk_i)
        tk_w = tk_w / (tk_w.sum(dim=-1, keepdim=True) + 1e-20) * routed_scale
        all_idx[s0:s1] = tk_i.to(torch.int16).cpu()
        all_w[s0:s1] = tk_w.cpu()
        del xc, scores, tk_i, tk_w
    return all_idx, all_w


@torch.no_grad()
def run_attention_and_pre_ffn(
    h_streams: dict[str, torch.Tensor],
    shard_path: str,
    layer_idx: int,
    config: ErgoConfig,
    rotary_emb: ErgoRotaryEmbedding,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """
    Propagate all CPU BF16 streams (`H_student`, `H_s_val`, `H_t_val`) through layer `layer_idx`'s
    attention + norms + residual gate + pre_ffn_norm.
    Also returns the attention + norm/gate export dict ready for the final HF shard!
    """
    prefix = f"layers.{layer_idx}."
    hf_prefix = f"model.layers.{layer_idx}."
    input_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    post_attn_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    pre_ffn_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    attn_res_gate = ErgoResidualGate(config).to(device)
    self_attn = ErgoAttention(config, layer_idx).to(device=device, dtype=torch.bfloat16)

    with safe_open(shard_path, framework="pt", device="cpu") as f:
        in_nw = f.get_tensor(prefix + "attention_norm.weight")
        pa_nw = f.get_tensor(prefix + "post_attention_norm.weight")
        pf_nw = f.get_tensor(prefix + "ffn_norm.weight")
        pffn_nw = f.get_tensor(prefix + "post_ffn_norm.weight")
        ar_w = f.get_tensor(prefix + "post_attention_residual.scale")
        fr_w = f.get_tensor(prefix + "post_ffn_residual.scale")
        wqkv = f.get_tensor(prefix + "attention.wqkv.weight")
        wo = f.get_tensor(prefix + "attention.wo.weight")
        qn = f.get_tensor(prefix + "attention.q_norm.weight")
        kn = f.get_tensor(prefix + "attention.k_norm.weight")

        input_norm.weight.copy_(in_nw.to(device))
        post_attn_norm.weight.copy_(pa_nw.to(device))
        pre_ffn_norm.weight.copy_(pf_nw.to(device))
        attn_res_gate.weight.copy_(ar_w.float().to(device))
        self_attn.qkv_proj.weight.copy_(wqkv.to(device=device, dtype=torch.bfloat16))
        self_attn.o_proj.weight.copy_(wo.to(device=device, dtype=torch.bfloat16))
        self_attn.q_norm.weight.copy_(qn.to(device))
        self_attn.k_norm.weight.copy_(kn.to(device))

    export_common = {
        hf_prefix + "self_attn.qkv_proj.weight": wqkv.to(torch.bfloat16).contiguous(),
        hf_prefix + "self_attn.o_proj.weight": wo.to(torch.bfloat16).contiguous(),
        hf_prefix + "self_attn.q_norm.weight": qn.to(torch.bfloat16).contiguous(),
        hf_prefix + "self_attn.k_norm.weight": kn.to(torch.bfloat16).contiguous(),
        hf_prefix + "input_layernorm.weight": in_nw.to(torch.bfloat16).contiguous(),
        hf_prefix + "post_attention_layernorm.weight": pa_nw.to(torch.bfloat16).contiguous(),
        hf_prefix + "pre_feedforward_layernorm.weight": pf_nw.to(torch.bfloat16).contiguous(),
        hf_prefix + "post_feedforward_layernorm.weight": pffn_nw.to(torch.bfloat16).contiguous(),
        hf_prefix + "attention_residual_gate.weight": ar_w.to(torch.bfloat16).contiguous(),
        hf_prefix + "feedforward_residual_gate.weight": fr_w.to(torch.bfloat16).contiguous(),
    }

    sample_h = next(iter(h_streams.values()))
    _, S, H = sample_h.shape
    layer_type = config.layer_types[layer_idx]
    if layer_type in rotary_emb.rope_type:
        pos_ids = torch.arange(S, device=device).unsqueeze(0)
        dummy = torch.empty((1, S, H), device=device, dtype=torch.bfloat16)
        pos_emb = rotary_emb(dummy, pos_ids, layer_type=layer_type)
        del dummy
    else:
        pos_emb = None
    attn_mask = build_causal_mask(S, self_attn.sliding_window, device, torch.bfloat16)

    h_mid_out, x_ffn_out = {}, {}
    for k, h_in in h_streams.items():
        N = h_in.shape[0]
        hm_c = torch.empty_like(h_in, dtype=torch.bfloat16)
        xf_c = torch.empty_like(h_in, dtype=torch.bfloat16)
        for b0 in range(0, N, ATTN_MICRO_BATCH):
            b1 = min(b0 + ATTN_MICRO_BATCH, N)
            hb = h_in[b0:b1].to(device=device, dtype=torch.bfloat16)
            ao, _ = self_attn(
                hidden_states=input_norm(hb).to(torch.bfloat16),
                position_embeddings=pos_emb,
                attention_mask=attn_mask,
            )
            hm = attn_res_gate(post_attn_norm(ao.float()), hb.float()).to(torch.bfloat16)
            hm_c[b0:b1] = hm.cpu()
            xf_c[b0:b1] = pre_ffn_norm(hm).to(torch.bfloat16).cpu()
            del hb, ao, hm
        h_mid_out[k] = hm_c
        x_ffn_out[k] = xf_c

    del input_norm, post_attn_norm, pre_ffn_norm, attn_res_gate, self_attn, attn_mask, pos_emb
    torch.cuda.empty_cache()
    return h_mid_out, x_ffn_out, export_common


# ======================================================================================
# STEP 0 (DYNAMIC EMBED/NORM/LM_HEAD) & LAYER 0 (INTACT DENSE)
# ======================================================================================
@torch.no_grad()
def export_non_layer_weights_and_embed(
    calib_tokens: torch.Tensor,
    canary_tokens: torch.Tensor,
    weight_map: dict,
    out_dir: str,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, str]]:
    """
    Dynamically resolve `tok_embeddings.weight`, `norm.weight`, and `output.weight` from `weight_map`.
    Writes permanent BF16 shard(s) to `out_dir` (atomic) and returns `(H_calib_emb, H_canary_emb, written_map)`.
    """
    non_layer_map = {
        "tok_embeddings.weight": "model.embed_tokens.weight",
        "norm.weight": "model.norm.weight",
        "output.weight": "lm_head.weight",
    }
    shard_to_keys: dict[str, list[tuple[str, str]]] = {}
    for src_k, dst_k in non_layer_map.items():
        sh = weight_map[src_k]
        shard_to_keys.setdefault(sh, []).append((src_k, dst_k))

    # Write shard(s) containing embed_tokens (and norm/lm_head if co-located; otherwise save those dynamically later!)
    emb_shard_src = weight_map["tok_embeddings.weight"]
    out_shard_name = "model-00001-of-00065.safetensors"
    out_shard_path = os.path.join(out_dir, out_shard_name)
    written_map: dict[str, str] = {}

    if os.path.exists(out_shard_path):
        print(f"[Step 0] Reusing already-written {out_shard_path}", flush=True)
        with safe_open(out_shard_path, framework="pt", device="cpu") as f:
            emb_w = f.get_tensor("model.embed_tokens.weight").to(torch.bfloat16)
            for k in f.keys():
                written_map[k] = out_shard_name
    else:
        print(f"[Step 0] Acquiring source shard {emb_shard_src} for non-layer weights...", flush=True)
        sh_path, is_temp, tmp_dir = acquire_shard(emb_shard_src, "S00_embed")
        try:
            export_tensors = {}
            with safe_open(sh_path, framework="pt", device="cpu") as f:
                for src_k, dst_k in shard_to_keys[emb_shard_src]:
                    export_tensors[dst_k] = f.get_tensor(src_k).to(torch.bfloat16).contiguous()
            # If norm.weight or output.weight live in a DIFFERENT shard (not shard 1), check if it's a non-layer shard
            for src_k, dst_k in non_layer_map.items():
                if dst_k not in export_tensors:
                    other_sh = weight_map[src_k]
                    print(f"  Note: {src_k} lives in {other_sh}; will be exported dynamically when that shard is processed.", flush=True)
            atomic_save_safetensors(export_tensors, out_shard_path)
            for k in export_tensors:
                written_map[k] = out_shard_name
            emb_w = export_tensors["model.embed_tokens.weight"]
            print(f"  [Saved] {out_shard_path} ({os.path.getsize(out_shard_path)/1e9:.2f} GB, keys={list(export_tensors.keys())})", flush=True)
        finally:
            if is_temp:
                cleanup_isolated_dir(tmp_dir)

    h_calib = F.embedding(calib_tokens, emb_w).contiguous()
    h_canary = F.embedding(canary_tokens, emb_w).contiguous()
    del emb_w
    gc.collect()
    return h_calib, h_canary, written_map


@torch.no_grad()
def process_layer0_dense(
    h_calib: torch.Tensor,
    h_canary: torch.Tensor,
    weight_map: dict,
    config: ErgoConfig,
    rotary_emb: ErgoRotaryEmbedding,
    out_dir: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Export intact dense Layer 0 directly to permanent `model-00002-of-00065.safetensors` & propagate."""
    out_shard_name = "model-00002-of-00065.safetensors"
    out_shard_path = os.path.join(out_dir, out_shard_name)
    src_shard = weight_map["layers.0.attention.wqkv.weight"]

    t0 = time.time()
    sh_path, is_temp, tmp_dir = acquire_shard(src_shard, "L00")
    try:
        h_streams = {"calib": h_calib, "canary": h_canary}
        h_mid, x_ffn, export_sd = run_attention_and_pre_ffn(h_streams, sh_path, 0, config, rotary_emb, device)

        mlp = ErgoMLP(config).to(device=device, dtype=torch.bfloat16)
        post_ffn_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
        ffn_res_gate = ErgoResidualGate(config).to(device)
        with safe_open(sh_path, framework="pt", device="cpu") as f:
            w_up = f.get_tensor("layers.0.feed_forward.up.weight")
            w_dn = f.get_tensor("layers.0.feed_forward.down.weight")
            pffn_w = f.get_tensor("layers.0.post_ffn_norm.weight")
            fr_w = f.get_tensor("layers.0.post_ffn_residual.scale")
            mlp.up_proj.weight.copy_(w_up.to(device=device, dtype=torch.bfloat16))
            mlp.down_proj.weight.copy_(w_dn.to(device=device, dtype=torch.bfloat16))
            post_ffn_norm.weight.copy_(pffn_w.to(device))
            ffn_res_gate.weight.copy_(fr_w.float().to(device))

        export_sd["model.layers.0.mlp.up_proj.weight"] = w_up.to(torch.bfloat16).contiguous()
        export_sd["model.layers.0.mlp.down_proj.weight"] = w_dn.to(torch.bfloat16).contiguous()
        atomic_save_safetensors(export_sd, out_shard_path)

        h_next = {}
        for k in ("calib", "canary"):
            N = h_mid[k].shape[0]
            hn = torch.empty_like(h_mid[k], dtype=torch.bfloat16)
            for b0 in range(0, N, ATTN_MICRO_BATCH):
                b1 = min(b0 + ATTN_MICRO_BATCH, N)
                xb = x_ffn[k][b0:b1].to(device=device, dtype=torch.bfloat16)
                hm = h_mid[k][b0:b1].to(device=device, dtype=torch.float32)
                hn[b0:b1] = ffn_res_gate(post_ffn_norm(mlp(xb).float()), hm).to(torch.bfloat16).cpu()
                del xb, hm
            h_next[k] = hn

        del mlp, post_ffn_norm, ffn_res_gate, h_mid, x_ffn, export_sd
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[Layer 00 Dense] Saved {out_shard_name} ({os.path.getsize(out_shard_path)/1e9:.2f} GB) in {time.time()-t0:.1f}s",
            flush=True,
        )
        return h_next["calib"], h_next["canary"], out_shard_name
    finally:
        if is_temp:
            cleanup_isolated_dir(tmp_dir)


# ======================================================================================
# CORE FUSED MOE LAYER SLIMMING + PRE-RMSNORM RIDGE + c_e + ON-POLICY PROPAGATION
# ======================================================================================
@torch.no_grad()
def slim_and_ridge_moe_core(
    x_tr_flat: torch.Tensor,          # [N_tr, H] CPU BF16
    x_s_val_flat: torch.Tensor | None,  # [N_val, H] CPU BF16 (student stream)
    x_t_val_flat: torch.Tensor | None,  # [N_val, H] CPU BF16 (intact 1.1T teacher stream)
    shard_path: str,
    layer_idx: int,
    config: ErgoConfig,
    device: torch.device,
    d_keep: int = D_KEEP,
    lam_rel: float = LAM_REL,
) -> dict:
    """
    Fused outer `for e in range(256)` loop:
      - Dequantizes each expert MXFP4 -> BF16 ONCE (~0.13 GB VRAM at a time, zero FP8 loss).
      - Micro-chunks hot experts in slices of `<= EXPERT_MICRO_CHUNK` (4096 tokens).
      - Sub-pass A: `NormAware_L2` neuron selection (top `d_keep=96`).
      - Sub-pass B: Pre-RMSNorm Ridge (`96x96` CPU FP64 solve with cold safeguards).
      - Sub-pass C: Per-expert post-RMSNorm `c_e in [0.5, 1.2]` folded into `exp_norm[e]` +
                    exact FP32 accumulation of `y_tr_student` for on-policy `H_student` propagation.
      - Sub-pass D: Dual-stream `8k` held-out live canary (`y_s_val_student`, `y_t_val_teacher`,
                    and local single-layer `y_s_val_teacher` for exact `va_MSE` & `Y_cos`).
    """
    ff_prefix = f"layers.{layer_idx}.feed_forward."
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        up_p = f.get_tensor(ff_prefix + "up_proj")
        up_s = f.get_tensor(ff_prefix + "up_proj_scale")
        dn_p = f.get_tensor(ff_prefix + "down_proj")
        dn_s = f.get_tensor(ff_prefix + "down_proj_scale")
        exp_norm_all = f.get_tensor(ff_prefix + "expert_output_norm.scale").float()
        gate_kernel = f.get_tensor(ff_prefix + "gate_kernel")
        router_bias = f.get_tensor(ff_prefix + "router_bias")

    E, d_native, _ = up_p.shape
    H = config.hidden_size
    top_k = config.num_experts_per_tok
    r_scale = float(config.moe_routed_scaling_factor)
    eps = config.rms_norm_eps

    # Pre-route train + val streams ONCE (tiny memory, avoids repeated matmuls)
    tr_idx, tr_w = native_route_all(x_tr_flat, gate_kernel, router_bias, top_k, r_scale, device)
    # Build CSR-like index lists per expert on CPU in one O(N) argsort!
    flat_tr_e = tr_idx.reshape(-1)
    flat_tr_tok = torch.arange(x_tr_flat.shape[0], dtype=torch.int32).unsqueeze(1).expand(-1, top_k).reshape(-1)
    flat_tr_w = tr_w.reshape(-1)
    order_tr = torch.argsort(flat_tr_e, stable=True)
    sorted_tr_e = flat_tr_e[order_tr]
    sorted_tr_tok = flat_tr_tok[order_tr]
    sorted_tr_w = flat_tr_w[order_tr]
    counts_tr = torch.bincount(sorted_tr_e.long(), minlength=E)
    offsets_tr = torch.zeros(E + 1, dtype=torch.long)
    offsets_tr[1:] = counts_tr.cumsum(0)
    del flat_tr_e, flat_tr_tok, flat_tr_w, order_tr, sorted_tr_e, tr_idx, tr_w

    has_val = (x_s_val_flat is not None) and (x_t_val_flat is not None)
    if has_val:
        sv_idx, sv_w = native_route_all(x_s_val_flat, gate_kernel, router_bias, top_k, r_scale, device)
        tv_idx, tv_w = native_route_all(x_t_val_flat, gate_kernel, router_bias, top_k, r_scale, device)
        y_s_val_stu = torch.zeros((x_s_val_flat.shape[0], H), dtype=torch.float32)
        y_s_val_tea = torch.zeros((x_s_val_flat.shape[0], H), dtype=torch.float32)
        y_t_val_tea = torch.zeros((x_t_val_flat.shape[0], H), dtype=torch.float32)
    else:
        sv_idx = sv_w = tv_idx = tv_w = None
        y_s_val_stu = y_s_val_tea = y_t_val_tea = None

    y_tr_stu_cpu = torch.zeros((x_tr_flat.shape[0], H), dtype=torch.float32)
    # Final native ErgoExperts layout (transposed: up [E, H, d_k], down [E, d_k, H])
    out_up_nat = torch.empty((E, H, d_keep), dtype=torch.bfloat16)
    out_dn_nat = torch.empty((E, d_keep, H), dtype=torch.bfloat16)
    out_en_nat = torch.empty((E, H), dtype=torch.bfloat16)

    lut_bf16 = torch.tensor(FP4_E2M1_VALS, dtype=torch.bfloat16, device=device)
    eye_k = torch.eye(d_keep, dtype=torch.float64)

    n_cold_32, n_boost_2dk, n_zero_act_tr = 0, 0, 0
    tr_err_sq_sum, tr_ref_sq_sum = 0.0, 0.0
    dw_ratios, ce_vals = [], []

    for e in range(E):
        # 1. Dequantize MXFP4 -> BF16 ONCE for expert `e`
        w_u_full = dequantize_single_expert_mxfp4_to_bf16(up_p[e], up_s[e], lut_bf16, device)  # [4096, 8192]
        w_d_full = dequantize_single_expert_mxfp4_to_bf16(dn_p[e], dn_s[e], lut_bf16, device)  # [8192, 4096]
        en_e = exp_norm_all[e].to(device)  # [8192] FP32

        o0, o1 = int(offsets_tr[e].item()), int(offsets_tr[e + 1].item())
        te = o1 - o0
        tok_e = sorted_tr_tok[o0:o1]
        w_e = sorted_tr_w[o0:o1]

        # 2. Sub-pass A: `NormAware_L2` neuron selection
        wd_scaled_norm = (w_d_full.float() * en_e.unsqueeze(1)).norm(dim=0)  # [4096]
        if te > 0:
            s_na_sq = torch.zeros(d_native, device=device, dtype=torch.float32)
            for c0 in range(0, te, EXPERT_MICRO_CHUNK):
                c1 = min(c0 + EXPERT_MICRO_CHUNK, te)
                xb = x_tr_flat[tok_e[c0:c1].long()].to(device=device, dtype=torch.bfloat16)
                wb = w_e[c0:c1].to(device=device, dtype=torch.float32).unsqueeze(-1)
                act = F.relu(F.linear(xb, w_u_full)).pow(2)
                o_full = F.linear(act, w_d_full).float()
                rms_o = o_full.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                w_tilde = wb / rms_o
                s_na_sq += (w_tilde * act.float()).pow(2).sum(dim=0)
                del xb, wb, act, o_full, rms_o, w_tilde
            scores_e = (s_na_sq / float(te)).sqrt() * wd_scaled_norm
        else:
            scores_e = w_u_full.float().norm(dim=1) * wd_scaled_norm

        idx_k = scores_e.topk(d_keep).indices  # [96]
        w_u_k = w_u_full[idx_k].contiguous()        # [96, 8192] bf16
        w_d_k = w_d_full[:, idx_k].contiguous()     # [8192, 96] bf16

        # 3. Sub-pass B: Pre-RMSNorm Closed-Form Ridge (96x96 CPU FP64)
        if te < 32:
            n_cold_32 += 1
            w_d_new = w_d_k
            dw_ratios.append(0.0)
        else:
            G_e = torch.zeros((d_keep, d_keep), dtype=torch.float64)
            B_e = torch.zeros((d_keep, H), dtype=torch.float64)
            for c0 in range(0, te, EXPERT_MICRO_CHUNK):
                c1 = min(c0 + EXPERT_MICRO_CHUNK, te)
                xb = x_tr_flat[tok_e[c0:c1].long()].to(device=device, dtype=torch.bfloat16)
                wb = w_e[c0:c1].to(device=device, dtype=torch.float32).unsqueeze(-1)
                act_full = F.relu(F.linear(xb, w_u_full)).pow(2)
                o_full = F.linear(act_full, w_d_full).float()
                act_k = act_full[:, idx_k]
                o_kept = F.linear(act_k, w_d_k).float()
                rms_o = o_full.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                w_tilde = wb / rms_o
                A_w = act_k.float() * w_tilde
                R_w = (o_full - o_kept) * w_tilde
                G_e += (A_w.T @ A_w).double().cpu()
                B_e += (A_w.T @ R_w).double().cpu()
                del xb, wb, act_full, o_full, act_k, o_kept, rms_o, w_tilde, A_w, R_w

            s_diag = max(float(torch.diagonal(G_e).mean().item()), 1e-8)
            lam_e = lam_rel * s_diag
            if te < 2 * d_keep:
                lam_e *= max(1.0, (2.0 * d_keep) / float(te))
                n_boost_2dk += 1
            dW_T = torch.linalg.solve(G_e + lam_e * eye_k, B_e)  # [96, 8192] FP64
            dW = dW_T.T.to(device=device, dtype=torch.float32)   # [8192, 96] FP32
            base_n = float(w_d_k.float().norm().item())
            dw_ratios.append(float(dW.norm().item()) / max(base_n, 1e-12))
            w_d_new = (w_d_k.float() + dW).to(torch.bfloat16).contiguous()
            del G_e, B_e, dW_T, dW

        # 4. Sub-pass C: Per-expert closed-form `c_e` in [0.5, 1.2] + on-policy train propagation
        if te >= 32:
            num_c, den_c = 0.0, 0.0
            for c0 in range(0, te, EXPERT_MICRO_CHUNK):
                c1 = min(c0 + EXPERT_MICRO_CHUNK, te)
                xb = x_tr_flat[tok_e[c0:c1].long()].to(device=device, dtype=torch.bfloat16)
                w2 = w_e[c0:c1].to(device=device, dtype=torch.float64).pow(2)

                hf = F.relu(F.linear(xb, w_u_full)).pow(2)
                of = F.linear(hf, w_d_full).float()
                yf = (F.rms_norm(of, (H,), eps=eps) * en_e).double()

                hs = hf[:, idx_k]
                os_ = F.linear(hs, w_d_new).float()
                ys = (F.rms_norm(os_, (H,), eps=eps) * en_e).double()

                num_c += float((w2 * (ys * yf).sum(dim=-1)).sum().item())
                den_c += float((w2 * (ys * ys).sum(dim=-1)).sum().item())
                del xb, w2, hf, of, yf, hs, os_, ys
            c_e = max(CE_CLAMP_LO, min(CE_CLAMP_HI, num_c / max(den_c, 1e-12))) if den_c > 1e-12 else 1.0
        else:
            c_e = 1.0
        ce_vals.append(c_e)
        en_e_new = (en_e * c_e).to(torch.bfloat16)

        # Accumulate exact on-policy student routed output into CPU FP32 buffer
        if te > 0:
            en_new_f = en_e_new.float()
            for c0 in range(0, te, EXPERT_MICRO_CHUNK):
                c1 = min(c0 + EXPERT_MICRO_CHUNK, te)
                t_slice = tok_e[c0:c1].long()
                xb = x_tr_flat[t_slice].to(device=device, dtype=torch.bfloat16)
                wb = w_e[c0:c1].to(device=device, dtype=torch.float32).unsqueeze(-1)
                hs = F.relu(F.linear(xb, w_u_k)).pow(2)
                n_zero_act_tr += int((hs.sum(dim=-1) == 0).sum().item())
                os_ = F.linear(hs, w_d_new).float()
                ys_w = (F.rms_norm(os_, (H,), eps=eps) * en_new_f) * wb
                y_tr_stu_cpu.index_add_(0, t_slice, ys_w.cpu())
                del xb, wb, hs, os_, ys_w

        # 5. Sub-pass D: Live held-out 8k canary (dual-stream: student & intact 1.1T teacher!)
        if has_val:
            en_new_f = en_e_new.float()
            # Student stream (compute BOTH slimmed student output AND local teacher target on X_s_val)
            ti_s, kp_s = torch.where(sv_idx == e)
            if ti_s.numel() > 0:
                xs_b = x_s_val_flat[ti_s].to(device=device, dtype=torch.bfloat16)
                ws_b = sv_w[ti_s, kp_s].to(device=device, dtype=torch.float32).unsqueeze(-1)
                hf = F.relu(F.linear(xs_b, w_u_full)).pow(2)
                of = F.linear(hf, w_d_full).float()
                yf_w = (F.rms_norm(of, (H,), eps=eps) * en_e) * ws_b
                hs = hf[:, idx_k]
                os_ = F.linear(hs, w_d_new).float()
                ys_w = (F.rms_norm(os_, (H,), eps=eps) * en_new_f) * ws_b
                y_s_val_tea.index_add_(0, ti_s, yf_w.cpu())
                y_s_val_stu.index_add_(0, ti_s, ys_w.cpu())
                del xs_b, ws_b, hf, of, yf_w, hs, os_, ys_w

            # Intact 1.1T teacher stream (on X_t_val)
            ti_t, kp_t = torch.where(tv_idx == e)
            if ti_t.numel() > 0:
                xt_b = x_t_val_flat[ti_t].to(device=device, dtype=torch.bfloat16)
                wt_b = tv_w[ti_t, kp_t].to(device=device, dtype=torch.float32).unsqueeze(-1)
                hf = F.relu(F.linear(xt_b, w_u_full)).pow(2)
                of = F.linear(hf, w_d_full).float()
                yt_w = (F.rms_norm(of, (H,), eps=eps) * en_e) * wt_b
                y_t_val_tea.index_add_(0, ti_t, yt_w.cpu())
                del xt_b, wt_b, hf, of, yt_w

        # Store in native ErgoExperts transposed layout (`[E, H, d_k]`, `[E, d_k, H]`)
        out_up_nat[e] = w_u_k.T.contiguous().cpu()
        out_dn_nat[e] = w_d_new.T.contiguous().cpu()
        out_en_nat[e] = en_e_new.cpu()

        del w_u_full, w_d_full, w_u_k, w_d_k, w_d_new, en_e, en_e_new

    del up_p, up_s, dn_p, dn_s, lut_bf16
    torch.cuda.empty_cache()

    dw_t = torch.tensor(dw_ratios, dtype=torch.float32)
    ce_t = torch.tensor(ce_vals, dtype=torch.float32)
    stats = {
        "n_cold_lt32": n_cold_32,
        "n_boost_lt2dk": n_boost_2dk,
        "dw_p95": float(torch.quantile(dw_t, 0.95).item()),
        "dw_max": float(dw_t.max().item()),
        "ce_min": float(ce_t.min().item()),
        "ce_mean": float(ce_t.mean().item()),
        "ce_max": float(ce_t.max().item()),
        "zero_act_tr_pct": 100.0 * n_zero_act_tr / max(int(counts_tr.sum().item()), 1),
    }

    if has_val:
        # Local layer va_MSE (student vs local teacher on X_s_val) + global drift (X_cos, Y_cos vs intact 1.1T)
        xs_f = x_s_val_flat.float()
        xt_f = x_t_val_flat.float()
        x_cos = float(F.cosine_similarity(xs_f, xt_f, dim=-1).mean().item())
        y_cos_vs_1t = float(F.cosine_similarity(y_s_val_stu, y_t_val_tea, dim=-1).mean().item())
        local_va_mse = float((y_s_val_stu - y_s_val_tea).pow(2).sum().item() / max(y_s_val_tea.pow(2).sum().item(), 1e-12))
        global_y_mse = float((y_s_val_stu - y_t_val_tea).pow(2).sum().item() / max(y_t_val_tea.pow(2).sum().item(), 1e-12))
        s_rank = compute_eff_rank_random(y_s_val_stu)
        t_rank = compute_eff_rank_random(y_t_val_tea)
        stats.update({
            "x_cos_vs_1t": x_cos,
            "y_cos_vs_1t": y_cos_vs_1t,
            "local_va_mse": local_va_mse,
            "global_y_mse": global_y_mse,
            "s_eff_rank": s_rank,
            "t_eff_rank": t_rank,
        })

    return {
        "out_up_nat": out_up_nat,
        "out_dn_nat": out_dn_nat,
        "out_en_nat": out_en_nat,
        "gate_linear_nat": gate_kernel.T.to(torch.bfloat16).contiguous(),
        "router_bias_nat": router_bias.to(torch.bfloat16).contiguous(),
        "y_tr_stu_cpu": y_tr_stu_cpu,
        "y_s_val_stu": y_s_val_stu,
        "y_t_val_tea": y_t_val_tea,
        "stats": stats,
    }


@torch.no_grad()
def process_moe_layer_full(
    layer_idx: int,
    shard_path: str,
    h_student: torch.Tensor,     # [384, 512, 8192] CPU BF16
    h_s_val: torch.Tensor,       # [16, 512, 8192] CPU BF16
    h_t_val: torch.Tensor,       # [16, 512, 8192] CPU BF16
    config: ErgoConfig,
    rotary_emb: ErgoRotaryEmbedding,
    out_dir: str,
    device: torch.device,
    d_keep: int = D_KEEP,
    lam_rel: float = LAM_REL,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str, dict]:
    """Process MoE layer `l` end-to-end and write permanent HF shard `model-{l+2:05d}-of-00065.safetensors`."""
    t0 = time.time()
    hf_prefix = f"model.layers.{layer_idx}."
    ff_prefix = f"layers.{layer_idx}.feed_forward."

    # 1. Attention + pre-FFN norms across all 3 streams
    h_mid, x_ffn, export_sd = run_attention_and_pre_ffn(
        {"student": h_student, "s_val": h_s_val, "t_val": h_t_val},
        shard_path, layer_idx, config, rotary_emb, device,
    )

    # 2. Shared Expert (EXPLICIT .T.contiguous() per official transformers.conversion_mapping!)
    shared_exp = ErgoSharedExpert(config).to(device=device, dtype=torch.bfloat16)
    post_ffn_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    ffn_res_gate = ErgoResidualGate(config).to(device)
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        sh_up_t = f.get_tensor(ff_prefix + "shared_up_proj").T.to(torch.bfloat16).contiguous()
        sh_dn_t = f.get_tensor(ff_prefix + "shared_down_proj").T.to(torch.bfloat16).contiguous()
        sh_nm = f.get_tensor(ff_prefix + "shared_expert_output_norm.scale").to(torch.bfloat16).contiguous()
        shared_exp.up_proj.weight.copy_(sh_up_t.to(device))
        shared_exp.down_proj.weight.copy_(sh_dn_t.to(device))
        shared_exp.norm.weight.copy_(sh_nm.to(device))
        post_ffn_norm.weight.copy_(f.get_tensor(f"layers.{layer_idx}.post_ffn_norm.weight").to(device))
        ffn_res_gate.weight.copy_(f.get_tensor(f"layers.{layer_idx}.post_ffn_residual.scale").float().to(device))

    export_sd[hf_prefix + "mlp.shared_experts.up_proj.weight"] = sh_up_t
    export_sd[hf_prefix + "mlp.shared_experts.down_proj.weight"] = sh_dn_t
    export_sd[hf_prefix + "mlp.shared_experts.norm.weight"] = sh_nm

    y_shared = {}
    for k in ("student", "s_val", "t_val"):
        xf = x_ffn[k]
        ys = torch.empty_like(xf, dtype=torch.bfloat16)
        for b0 in range(0, xf.shape[0], ATTN_MICRO_BATCH):
            b1 = min(b0 + ATTN_MICRO_BATCH, xf.shape[0])
            ys[b0:b1] = shared_exp(xf[b0:b1].to(device=device, dtype=torch.bfloat16)).cpu()
        y_shared[k] = ys
    del shared_exp
    torch.cuda.empty_cache()

    # 3. Fused 256-expert Slim + Pre-RMSNorm Ridge + c_e + Live Canary
    N_tr, S, H = x_ffn["student"].shape
    N_val = x_ffn["s_val"].shape[0]
    core = slim_and_ridge_moe_core(
        x_ffn["student"].view(-1, H),
        x_ffn["s_val"].view(-1, H),
        x_ffn["t_val"].view(-1, H),
        shard_path, layer_idx, config, device, d_keep=d_keep, lam_rel=lam_rel,
    )

    # 4. Assemble and atomically save the final permanent HF shard for layer `l`
    export_sd[hf_prefix + "mlp.experts.up_proj"] = core["out_up_nat"]
    export_sd[hf_prefix + "mlp.experts.down_proj"] = core["out_dn_nat"]
    export_sd[hf_prefix + "mlp.experts.post_expert_norm.weight"] = core["out_en_nat"]
    export_sd[hf_prefix + "mlp.gate.linear.weight"] = core["gate_linear_nat"]
    export_sd[hf_prefix + "mlp.gate.e_score_correction_bias"] = core["router_bias_nat"]

    out_shard_name = f"model-{layer_idx + 2:05d}-of-00065.safetensors"
    out_shard_path = os.path.join(out_dir, out_shard_name)
    atomic_save_safetensors(export_sd, out_shard_path)

    # 5. Propagate post_ffn_norm + feedforward_residual_gate for all 3 streams
    y_routed = {
        "student": core["y_tr_stu_cpu"].view(N_tr, S, H),
        "s_val": core["y_s_val_stu"].view(N_val, S, H),
        "t_val": core["y_t_val_tea"].view(N_val, S, H),
    }
    h_next = {}
    for k in ("student", "s_val", "t_val"):
        N = h_mid[k].shape[0]
        hn = torch.empty_like(h_mid[k], dtype=torch.bfloat16)
        for b0 in range(0, N, ATTN_MICRO_BATCH):
            b1 = min(b0 + ATTN_MICRO_BATCH, N)
            ffn_sum = (y_shared[k][b0:b1].to(device=device, dtype=torch.float32) + y_routed[k][b0:b1].to(device=device, dtype=torch.float32))
            hm = h_mid[k][b0:b1].to(device=device, dtype=torch.float32)
            hn[b0:b1] = ffn_res_gate(post_ffn_norm(ffn_sum), hm).to(torch.bfloat16).cpu()
            del ffn_sum, hm
        h_next[k] = hn

    stats = core["stats"]
    stats["layer"] = layer_idx
    stats["elapsed_s"] = round(time.time() - t0, 1)
    stats["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 2)

    del post_ffn_norm, ffn_res_gate, h_mid, x_ffn, y_shared, y_routed, core, export_sd
    gc.collect()
    torch.cuda.empty_cache()
    return h_next["student"], h_next["s_val"], h_next["t_val"], out_shard_name, stats


# ======================================================================================
# FINALIZE INDEX + CONFIG + TOKENIZER + STEP-0 CAUSAL CE LOSS (EN / ES / COMBINED)
# ======================================================================================
def finalize_hf_model_dir(out_dir: str, meta_sd: dict[str, tuple[int, ...]], d_keep: int = D_KEEP):
    """Build `model.safetensors.index.json` directly over the 65 final shards, write config & copy tokenizer."""
    weight_map_out = {}
    total_size = 0
    shard_files = sorted([f for f in os.listdir(out_dir) if f.endswith(".safetensors")])
    for sf in shard_files:
        p = os.path.join(out_dir, sf)
        total_size += os.path.getsize(p)
        with safe_open(p, framework="pt", device="cpu") as f:
            for k in f.keys():
                weight_map_out[k] = sf

    missing = set(meta_sd.keys()) - set(weight_map_out.keys())
    unexpected = set(weight_map_out.keys()) - set(meta_sd.keys())
    if missing or unexpected:
        raise RuntimeError(f"Final HF index mismatch! missing={len(missing)}, unexpected={len(unexpected)}")

    index_path = os.path.join(out_dir, "model.safetensors.index.json")
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": weight_map_out}, f, indent=2)

    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(build_clean_v3_config_dict(d_keep), f, indent=2)

    # Copy tokenizer & generation config files from existing official local copy
    for fname in (
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "chat_template.jinja", "generation_config.json", "tokenizer.model",
    ):
        src = os.path.join(TOKENIZER_SRC_DIR, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, fname))

    print(
        f"[Finalized HF Model] {out_dir} | {len(shard_files)} shards | "
        f"{total_size/(1024**3):.2f} GiB ({total_size/1e9:.2f} GB) | {len(weight_map_out)} keys verified!",
        flush=True,
    )


@torch.no_grad()
def compute_step0_ce_loss_from_final_h(
    h_s_val: torch.Tensor,
    h_t_val: torch.Tensor,
    canary_tokens: torch.Tensor,
    n_en: int,
    out_dir: str,
    config: ErgoConfig,
    device: torch.device,
) -> dict:
    """
    Compute exact FP32 causal-shifted Step-0 CE Loss (EN, ES, Combined) for BOTH `Slim-v3`
    and `Intact Teacher 1.1T` using the already-written local `model.norm.weight` & `lm_head.weight`.
    """
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]

    norm_sh = os.path.join(out_dir, wm["model.norm.weight"])
    head_sh = os.path.join(out_dir, wm["lm_head.weight"])
    final_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, dtype=torch.bfloat16, device=device)

    with safe_open(norm_sh, framework="pt", device="cpu") as f:
        final_norm.weight.copy_(f.get_tensor("model.norm.weight").to(device))
    with safe_open(head_sh, framework="pt", device="cpu") as f:
        lm_head.weight.copy_(f.get_tensor("lm_head.weight").to(device=device, dtype=torch.bfloat16))

    results = {}
    for label, h_out in [("SlimMoE_v3", h_s_val), ("Teacher_1.1T", h_t_val)]:
        en_nll, es_nll, tok_en, tok_es = 0.0, 0.0, 0, 0
        for i in range(canary_tokens.shape[0]):
            hi = final_norm(h_out[i : i + 1].to(device=device, dtype=torch.bfloat16)).to(torch.bfloat16)
            logits = lm_head(hi)[:, :-1, :].float()  # FP32 causal shift
            labels = canary_tokens[i : i + 1, 1:].to(device)
            nll = F.cross_entropy(logits.reshape(-1, config.vocab_size), labels.reshape(-1), reduction="sum").item()
            if i < n_en:
                en_nll += nll
                tok_en += labels.numel()
            else:
                es_nll += nll
                tok_es += labels.numel()
            del hi, logits, labels
        en_ce = en_nll / tok_en
        es_ce = es_nll / tok_es
        comb_ce = 0.5 * (en_ce + es_ce)
        results[label] = {
            "en_ce": round(en_ce, 4), "en_ppl": round(math.exp(en_ce), 2),
            "es_ce": round(es_ce, 4), "es_ppl": round(math.exp(es_ce), 2),
            "comb_ce": round(comb_ce, 4), "comb_ppl": round(math.exp(comb_ce), 2),
        }

    del final_norm, lm_head
    torch.cuda.empty_cache()
    print("\n=== STEP-0 HELD-OUT CAUSAL CE LOSS (8 EN + 8 ES, FP32) ===", flush=True)
    for k, v in results.items():
        print(f"  {k:<14s} | EN={v['en_ce']:.4f} (PPL {v['en_ppl']:6.1f}) | ES={v['es_ce']:.4f} (PPL {v['es_ppl']:6.1f}) | Comb={v['comb_ce']:.4f} (PPL {v['comb_ppl']:6.1f})")
    d_en = results["SlimMoE_v3"]["en_ce"] - results["Teacher_1.1T"]["en_ce"]
    d_es = results["SlimMoE_v3"]["es_ce"] - results["Teacher_1.1T"]["es_ce"]
    d_cb = results["SlimMoE_v3"]["comb_ce"] - results["Teacher_1.1T"]["comb_ce"]
    print(f"  Delta vs 1.1T  | EN={d_en:+.4f} | ES={d_es:+.4f} | Comb={d_cb:+.4f}", flush=True)
    return results


# ======================================================================================
# SMOKE TEST (`meta` check + permanent S00/L00 + isolated L02 `strict=True` + ETA)
# ======================================================================================
def run_smoke_test(args, meta_sd: dict, weight_map: dict, config: ErgoConfig, device: torch.device):
    print("\n================ RUNNING SMOKE TEST (meta + L00 + isolated L02 strict=True) ================")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(SMOKE_DIR, exist_ok=True)
    rotary_emb = ErgoRotaryEmbedding(config).to(device)

    # 1. Permanent Step 0 (embed/norm/lm_head) + Layer 0 (dense) -> saved into real `out_dir` (reused in full run!)
    calib_tokens = torch.load(CALIB_TOKENS_PATH, map_location="cpu", weights_only=True).long()
    canary_tokens, n_en = ensure_live_canary_tokens()
    h_cal_0, h_can_0, _ = export_non_layer_weights_and_embed(calib_tokens, canary_tokens, weight_map, args.out_dir)
    h_cal_1, h_can_1, l0_sh = process_layer0_dense(h_cal_0, h_can_0, weight_map, config, rotary_emb, args.out_dir, device)

    # Verify strict=True reload on permanent Layer 0 shard
    l0_sd = load_file(os.path.join(args.out_dir, l0_sh))
    l0_mod = ErgoDecoderLayer(config, 0).to(dtype=torch.bfloat16)
    l0_stripped = {k.replace("model.layers.0.", ""): v for k, v in l0_sd.items()}
    l0_mod.load_state_dict(l0_stripped, strict=True)
    del l0_mod, l0_sd, l0_stripped
    print("  [L00 strict=True Reload] PASS!", flush=True)

    # Save real `resume_state.pt` ready for Layer 1 so the full run skips Step 0 + L00!
    atomic_save_torch(
        {"next_layer": 1, "H_student": h_cal_1, "H_s_val": h_can_1, "H_t_val": h_can_1.clone()},
        RESUME_STATE_PATH,
    )
    print(f"  [Saved resume_state.pt] Ready for Layer 1 (size={os.path.getsize(RESUME_STATE_PATH)/1e9:.2f} GB)", flush=True)
    del h_cal_0, h_can_0, h_cal_1, h_can_1
    gc.collect()

    # 2. Isolated MoE smoke test on L02 reusing cached `extrema_cache/` + `canary_L02.pt` (writes to SMOKE_DIR, NOT out_dir!)
    t_l2 = time.time()
    torch.cuda.reset_peak_memory_stats(device)
    l2_sh_name = weight_map["layers.2.attention.wqkv.weight"]
    l2_path, is_temp, tmp_dir = acquire_shard(l2_sh_name, "SMOKE_L02")
    assert not is_temp, f"Expected cached L02 shard in extrema_cache, got temp download {l2_path}"
    c_l2 = torch.load(os.path.join(SCOUT_DIR, "teacher_cache", "canary_L02.pt"), map_location="cpu", weights_only=True)
    x_l2 = c_l2["X_ffn"]  # [128, 512, 8192]
    x_tr_l2 = x_l2[:112].reshape(-1, config.hidden_size)
    x_va_l2 = x_l2[112:].reshape(-1, config.hidden_size)

    core_l2 = slim_and_ridge_moe_core(
        x_tr_l2, x_va_l2, x_va_l2, l2_path, 2, config, device, d_keep=args.d_keep, lam_rel=args.lam_rel
    )
    dt_l2_57k = time.time() - t_l2

    # Build complete 18-tensor L02 shard in SMOKE_DIR and verify `strict=True` reload!
    hf_p = "model.layers.2."
    src_p = "layers.2."
    ff_p = src_p + "feed_forward."
    with safe_open(l2_path, framework="pt", device="cpu") as f:
        smoke_sd = {
            hf_p + "self_attn.qkv_proj.weight": f.get_tensor(src_p + "attention.wqkv.weight").to(torch.bfloat16).contiguous(),
            hf_p + "self_attn.o_proj.weight": f.get_tensor(src_p + "attention.wo.weight").to(torch.bfloat16).contiguous(),
            hf_p + "self_attn.q_norm.weight": f.get_tensor(src_p + "attention.q_norm.weight").to(torch.bfloat16).contiguous(),
            hf_p + "self_attn.k_norm.weight": f.get_tensor(src_p + "attention.k_norm.weight").to(torch.bfloat16).contiguous(),
            hf_p + "input_layernorm.weight": f.get_tensor(src_p + "attention_norm.weight").to(torch.bfloat16).contiguous(),
            hf_p + "post_attention_layernorm.weight": f.get_tensor(src_p + "post_attention_norm.weight").to(torch.bfloat16).contiguous(),
            hf_p + "pre_feedforward_layernorm.weight": f.get_tensor(src_p + "ffn_norm.weight").to(torch.bfloat16).contiguous(),
            hf_p + "post_feedforward_layernorm.weight": f.get_tensor(src_p + "post_ffn_norm.weight").to(torch.bfloat16).contiguous(),
            hf_p + "attention_residual_gate.weight": f.get_tensor(src_p + "post_attention_residual.scale").to(torch.bfloat16).contiguous(),
            hf_p + "feedforward_residual_gate.weight": f.get_tensor(src_p + "post_ffn_residual.scale").to(torch.bfloat16).contiguous(),
            hf_p + "mlp.shared_experts.up_proj.weight": f.get_tensor(ff_p + "shared_up_proj").T.to(torch.bfloat16).contiguous(),
            hf_p + "mlp.shared_experts.down_proj.weight": f.get_tensor(ff_p + "shared_down_proj").T.to(torch.bfloat16).contiguous(),
            hf_p + "mlp.shared_experts.norm.weight": f.get_tensor(ff_p + "shared_expert_output_norm.scale").to(torch.bfloat16).contiguous(),
            hf_p + "mlp.experts.up_proj": core_l2["out_up_nat"],
            hf_p + "mlp.experts.down_proj": core_l2["out_dn_nat"],
            hf_p + "mlp.experts.post_expert_norm.weight": core_l2["out_en_nat"],
            hf_p + "mlp.gate.linear.weight": core_l2["gate_linear_nat"],
            hf_p + "mlp.gate.e_score_correction_bias": core_l2["router_bias_nat"],
        }

    smoke_shard = os.path.join(SMOKE_DIR, "smoke_L02.safetensors")
    atomic_save_safetensors(smoke_sd, smoke_shard)

    # Reload into native ErgoDecoderLayer(cfg, 2) with strict=True + check NaN/Inf == 0
    reloaded = load_file(smoke_shard)
    nan_cnt = sum(int(torch.isnan(v.float()).sum().item()) for v in reloaded.values())
    inf_cnt = sum(int(torch.isinf(v.float()).sum().item()) for v in reloaded.values())
    assert nan_cnt == 0 and inf_cnt == 0, f"Found NaN={nan_cnt}, Inf={inf_cnt} in smoke_L02!"
    l2_mod = ErgoDecoderLayer(config, 2).to(dtype=torch.bfloat16)
    l2_mod.load_state_dict({k.replace(hf_p, ""): v for k, v in reloaded.items()}, strict=True)
    del l2_mod, reloaded, smoke_sd
    shutil.rmtree(SMOKE_DIR, ignore_errors=True)

    st = core_l2["stats"]
    est_196k_s = dt_l2_57k * (196608.0 / 57344.0) + 25.0  # + attention/shared
    est_layer_wall_s = max(est_196k_s, 138.0)  # overlapped with ~135s prefetch download!
    est_63_h = (est_layer_wall_s * 63.0) / 3600.0
    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9

    print(
        f"  [L02 Isolated MoE Smoke] PASS! strict=True OK | NaN/Inf=0 | "
        f"local_va_MSE={st['local_va_mse']:.4f} | EffRank={st['s_eff_rank']:.1f}/{st['t_eff_rank']:.1f} | "
        f"dW_p95={st['dw_p95']:.2f} | c_e=[{st['ce_min']:.3f},{st['ce_mean']:.3f},{st['ce_max']:.3f}] | "
        f"cold={st['n_cold_lt32']} | peak_vram={peak_gb:.2f} GB | core_57k={dt_l2_57k:.1f}s",
        flush=True,
    )
    print(
        f"  [ETA Estimate for 63 MoE layers on 196,608 tok] est_compute/layer={est_196k_s:.0f}s "
        f"(overlapped with ~135s prefetch) -> ~{est_layer_wall_s:.0f}s/layer -> ~{est_63_h:.2f} hours total!",
        flush=True,
    )
    print("================ SMOKE TEST PASSED 100% ================\n", flush=True)


# ======================================================================================
# MAIN FULL 64-LAYER BUILD PIPELINE
# ======================================================================================
def main():
    parser = argparse.ArgumentParser(description="Build & assemble Ergo-48B-SlimMoE-v3 in native ErgoForCausalLM BF16.")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--d-keep", type=int, default=D_KEEP)
    parser.add_argument("--lam-rel", type=float, default=LAM_REL)
    parser.add_argument("--smoke-test", action="store_true", help="Run meta check + permanent L00 + isolated L02 strict=True check")
    args = parser.parse_args()

    t_start = time.time()
    # Step 1: Full `meta` skeleton verification BEFORE touching GPU or downloading shard 0!
    meta_sd = verify_full_meta_skeleton(args.d_keep)

    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({props.total_memory/1e9:.2f} GB dec / {props.total_memory/(1024**3):.2f} GiB bin)")

    weight_map = load_weight_map()
    config = load_v3_ergo_config(args.d_keep)

    if args.smoke_test:
        run_smoke_test(args, meta_sd, weight_map, config, device)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    # Initial disk space check (>= 130 GB free before starting full 63-layer run)
    free_b = shutil.disk_usage(args.out_dir).free
    free_gb_dec = free_b / 1e9
    free_gib_bin = free_b / (1024 ** 3)
    print(f"[Disk Pre-Flight] Free space on output drive: {free_gb_dec:.2f} GB dec ({free_gib_bin:.2f} GiB bin)", flush=True)
    if free_gb_dec < 130.0:
        raise RuntimeError(f"Insufficient initial disk space: {free_gb_dec:.2f} GB < 130.0 GB required.")
    rotary_emb = ErgoRotaryEmbedding(config).to(device)
    calib_tokens = torch.load(CALIB_TOKENS_PATH, map_location="cpu", weights_only=True).long()
    canary_tokens, n_en = ensure_live_canary_tokens()

    # Resume or run Step 0 + Layer 0
    if os.path.exists(RESUME_STATE_PATH):
        st = torch.load(RESUME_STATE_PATH, map_location="cpu", weights_only=True)
        start_layer = int(st["next_layer"])
        h_student = st["H_student"]
        h_s_val = st["H_s_val"]
        h_t_val = st["H_t_val"]
        print(f"[Resume] Loaded {RESUME_STATE_PATH}: resuming at Layer {start_layer:02d}/63 (H_student={tuple(h_student.shape)})", flush=True)
        del st
    else:
        h_cal_0, h_can_0, _ = export_non_layer_weights_and_embed(calib_tokens, canary_tokens, weight_map, args.out_dir)
        h_student, h_can_1, _ = process_layer0_dense(h_cal_0, h_can_0, weight_map, config, rotary_emb, args.out_dir, device)
        h_s_val = h_can_1
        h_t_val = h_can_1.clone()
        start_layer = 1
        atomic_save_torch({"next_layer": start_layer, "H_student": h_student, "H_s_val": h_s_val, "H_t_val": h_t_val}, RESUME_STATE_PATH)
        del h_cal_0, h_can_0

    # Prepare CSV log (append if resuming)
    csv_exists = os.path.exists(PROGRESS_CSV_PATH) and start_layer > 1
    fieldnames = [
        "layer", "local_va_mse", "global_y_mse", "x_cos_vs_1t", "y_cos_vs_1t",
        "s_eff_rank", "t_eff_rank", "dw_p95", "dw_max", "ce_min", "ce_mean", "ce_max",
        "n_cold_lt32", "n_boost_lt2dk", "zero_act_tr_pct", "peak_vram_gb", "elapsed_s",
    ]
    csv_file = open(PROGRESS_CSV_PATH, "a" if csv_exists else "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    if not csv_exists:
        writer.writeheader()
        csv_file.flush()

    # Launch depth-1 background prefetcher for layers start_layer..63
    layer_tasks = [(l, weight_map[f"layers.{l}.attention.wqkv.weight"]) for l in range(start_layer, config.num_hidden_layers)]
    prefetcher = ShardPrefetcher(layer_tasks)
    prefetcher.start()

    layer_wall_times = []
    try:
        for expected_l in range(start_layer, config.num_hidden_layers):
            t_wall = time.time()
            torch.cuda.reset_peak_memory_stats(device)
            l_idx, sh_path, is_temp, tmp_dir = prefetcher.get_next()
            assert l_idx == expected_l, f"Prefetch order mismatch: got {l_idx}, expected {expected_l}"
            try:
                h_student, h_s_val, h_t_val, out_sh, stats = process_moe_layer_full(
                    l_idx, sh_path, h_student, h_s_val, h_t_val, config, rotary_emb, args.out_dir, device,
                    d_keep=args.d_keep, lam_rel=args.lam_rel,
                )
            finally:
                if is_temp:
                    cleanup_isolated_dir(tmp_dir)

            # Atomic resume_state.pt save after each layer
            atomic_save_torch(
                {"next_layer": l_idx + 1, "H_student": h_student, "H_s_val": h_s_val, "H_t_val": h_t_val},
                RESUME_STATE_PATH,
            )

            wall_dt = time.time() - t_wall
            layer_wall_times.append(wall_dt)
            avg_wall = sum(layer_wall_times) / len(layer_wall_times)
            eta_min = ((config.num_hidden_layers - 1 - l_idx) * avg_wall) / 60.0

            writer.writerow({k: round(stats[k], 5) if isinstance(stats[k], float) else stats[k] for k in fieldnames})
            csv_file.flush()
            free_gib = shutil.disk_usage(V3_PREP_DIR).free / (1024 ** 3)
            print(
                f"[L{l_idx:02d}/63] va_MSE={stats['local_va_mse']:.4f} | X_cos={stats['x_cos_vs_1t']:.4f} | "
                f"Y_cos={stats['y_cos_vs_1t']:.4f} | EffRank={stats['s_eff_rank']:.1f}/{stats['t_eff_rank']:.1f} | "
                f"dW_p95={stats['dw_p95']:.2f} | ce={stats['ce_mean']:.3f} | cold={stats['n_cold_lt32']} | "
                f"vram={stats['peak_vram_gb']:.1f}GB | {wall_dt:.1f}s | ETA={eta_min:.1f}m | disk={free_gib:.1f}GiB",
                flush=True,
            )
    finally:
        prefetcher.stop()
        csv_file.close()

    # Finalize HF index + config + tokenizer & compute exact Step-0 CE Loss (Slim-v3 vs 1.1T Teacher)
    finalize_hf_model_dir(args.out_dir, meta_sd, d_keep=args.d_keep)
    ce_res = compute_step0_ce_loss_from_final_h(h_s_val, h_t_val, canary_tokens, n_en, args.out_dir, config, device)
    with open(os.path.join(V3_PREP_DIR, "step0_ce_results.json"), "w", encoding="utf-8") as f:
        json.dump(ce_res, f, indent=2)

    print(f"\n=== Ergo-48B-SlimMoE-v3 COMPLETE in {(time.time()-t_start)/3600:.2f} hours ===", flush=True)


if __name__ == "__main__":
    main()
