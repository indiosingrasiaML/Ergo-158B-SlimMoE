"""
Streaming Builder & Assembler for `Ergo-158B-SlimMoE-v4` (`256 x 512` uniform, BF16 skeleton +
standard OCP MXFP4 packed experts) WITH simultaneous piggyback capture of `1,048,576` tokens
of exact 1.1T Teacher Top-64 Logits + exact `logsumexp` (0 extra downloads!).

Validated Recipe (Pareto Scout + 5-Gate L02 Smoke Test):
  - Architecture: `ErgoForCausalLM` with `moe_intermediate_size = 512` uniform across all
    63 MoE layers (`L01..L63`; `L00` intact dense).
    Total: 158.5B params (27.5B active/token).
    On disk: ~110.7 GiB (`65` direct HF shards: pristine BF16 skeleton + OCP MXFP4 packed
    `256 x 512` experts + FP32 `post_expert_norm` & `gate`).
    In VRAM (via `ergo_v4_modules.py` INT8 on-the-fly skeleton + zero-copy MXFP4 experts +
    BF16 embed/lm_head): `93.32 GiB` (`100.20 GB`) inside `99.74 GiB` VGM (`+6.42 GiB` headroom!).
  - Neuron Selection: `NormAware_L2` (`sqrt(mean((w_tilde * act)^2)) * ||d_i * exp_norm[e]||_2`).
  - Zero-Loss `up_proj`: bit-exact slice of the 1.1T teacher's OCP MXFP4 bytes & E8M0 scales.
  - Compensation: Closed-form Pre-RMSNorm Ridge (`512x512` GPU FP32 with CPU FP64 fallback,
    `lam_rel = 0.3`) + cold-expert safeguards (`T_e < 32 -> dW=0`, `32 <= T_e < 1024 -> lam boost`)
    + exact OCP MXFP4 pack of `down_proj` + per-expert post-RMSNorm scale `c_e in [0.5, 1.2]`
    computed using the quantized `w_d_q4` and folded into FP32 `post_expert_norm.weight`.
  - On-Policy Error Feedback: Propagates `H_student` across all `196,608` calibration tokens
    (`calib_tokens.pt`, `384 x 512`) using the exact MXFP4-quantized `w_d_q4`, plus dual-stream
    `8k` held-out live canary (`H_s_val` vs `H_t_val`, 8 EN + 8 ES) for exact Step-0 CE Loss.
  - Piggyback 1M-Token Exact 1.1T Teacher Top-64 Logits Capture:
    Streams `v4_prep/kl_corpus_tokens_1M.pt` (`2048 x 512 = 1,048,576` tokens across 6 fresh
    domains, stored as 4 transactional `4.0 GiB` chunks in `v4_prep/kl_state/H_kl_chunk_{0..3}.pt`)
    through the 100% intact 1.1T layer while each shard is already on disk!
    Peak host RAM stays `~19.5 GiB` (out of `52+ GiB` free). At `L63`, streams all 4 chunks
    through `model.norm + lm_head` -> saves permanent `v4_prep/teacher_top64_logits_1M.safetensors`
    (`~411 MB`: `tokens`, `top64_idx [int32]`, `top64_logits [fp16]`, exact `logsumexp [fp32]`)
    and automatically removes temporary `v4_prep/kl_state/` (`16 GiB`).

Engineering Safeguards:
  1. Upfront full `ErgoForCausalLM` + `ErgoMxfp4Experts` skeleton check on `meta` device (0 RAM)
     verifying 1:1 exact keys & shapes across all `1,275` tensors before downloading any shard.
  2. Reuses already-exported pristine BF16 Shard 1 (`embed_tokens/norm/lm_head`) & Shard 2 (`L00`)
     from `ergo-48b-slim-moe-v3/` (saving two 9 GB downloads!) plus cached `L02/L32/L63` shards.
  3. Transactional crash-proof resume: `resume_state_v4.pt` + per-chunk `next_layer` header inside
     each `H_kl_chunk_{c}.pt` guarantee zero double-application on arbitrary mid-layer power cuts.
  4. Depth-1 background prefetch (`queue.Queue(maxsize=1)`) + `35 GiB` disk safety brake.
  5. `--smoke-test` mode validating `meta` check, permanent Step 0 + `L00` (including all 4 KL chunks),
     isolated `L02` Slim+Ridge `256x512` + `strict=True` reload + intact-teacher KL parity (`< 1e-4`)
     + real timing estimate before launching the full 63-layer run.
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
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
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

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V4_PREP_DIR)
V2_1_PREP_DIR = os.path.join(WORKSPACE_DIR, "v2_1_prep")
V3_PREP_DIR = os.path.join(WORKSPACE_DIR, "v3_prep")
V3_MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-48b-slim-moe-v3")
SCOUT_DIR = os.path.join(V2_1_PREP_DIR, "scout")

sys.path.insert(0, V4_PREP_DIR)
from ergo_v4_modules import (
    ErgoMxfp4Experts,
    _build_byte_lut,
    dequant_mxfp4_bf16,
    pack_mxfp4,
)

META_DIR = os.path.join(V2_1_PREP_DIR, "ergo_meta")
CALIB_TOKENS_PATH = os.path.join(V2_1_PREP_DIR, "calib_tokens.pt")
LIVE_CANARY_PATH = os.path.join(V3_PREP_DIR, "live_canary_tokens.pt")
KL_CORPUS_PATH = os.path.join(V4_PREP_DIR, "kl_corpus_tokens_1M.pt")
TOKENIZER_SRC_DIR = V3_MODEL_DIR if os.path.exists(V3_MODEL_DIR) else os.path.join(WORKSPACE_DIR, "ergo-48b-dense-v2.1")
DEFAULT_OUT_DIR = os.path.join(WORKSPACE_DIR, "ergo-158b-slim-moe-v4")

RESUME_STATE_PATH = os.path.join(V4_PREP_DIR, "resume_state_v4.pt")
PROGRESS_CSV_PATH = os.path.join(V4_PREP_DIR, "v4_progress.csv")
KL_STATE_DIR = os.path.join(V4_PREP_DIR, "kl_state")
KL_OUT_SAFETENSORS = os.path.join(V4_PREP_DIR, "teacher_top64_logits_1M.safetensors")
KL_OUT_STATS_JSON = os.path.join(V4_PREP_DIR, "teacher_top64_logits_1M_stats.json")
TMP_SHARDS_ROOT = os.path.join(V4_PREP_DIR, "tmp_shards")
SMOKE_DIR = os.path.join(V4_PREP_DIR, "smoke_test_out")

LOCAL_SHARD_CACHES = [
    os.path.join(SCOUT_DIR, "l32_shard_cache"),
    os.path.join(SCOUT_DIR, "extrema_cache"),
]

REPO_ID = "Amazon-FMR/Ergo"
MIN_FREE_DISK_GIB = 35.0
D_KEEP = 512
LAM_REL = 0.3
CE_CLAMP_LO = 0.5
CE_CLAMP_HI = 1.2
EXPERT_MICRO_CHUNK = 4096
EXPERT_CACHE_MAX_TOK = 16384
ATTN_MICRO_BATCH = 16
N_KL_CHUNKS = 4
TOP_K_LOGITS = 64


def load_weight_map() -> dict:
    with open(os.path.join(META_DIR, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
        return json.load(f)["weight_map"]


def load_raw_config() -> dict:
    with open(os.path.join(META_DIR, "config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def build_clean_v4_config_dict(d_keep: int = D_KEEP) -> dict:
    raw = load_raw_config()
    # Keep `quantization_config` removed so HF ErgoConfig does NOT try to invoke Triton Mxfp4Config!
    raw.pop("quantization_config", None)
    raw["moe_intermediate_size"] = d_keep
    raw["torch_dtype"] = "bfloat16"
    raw["architectures"] = ["ErgoForCausalLM"]
    raw["ergo_v4_format"] = {
        "format_version": 1,
        "experts_quant": "ocp_mxfp4",
        "skeleton_dtype": "bfloat16",
        "fp32_strict_tensors": ["post_expert_norm.weight", "mlp.gate.linear.weight", "mlp.gate.e_score_correction_bias"],
        "recommended_runtime_skeleton": "int8_per_channel",
        "d_keep": d_keep,
        "lam_rel": LAM_REL,
    }
    return raw


def load_v4_ergo_config(d_keep: int = D_KEEP) -> ErgoConfig:
    d = build_clean_v4_config_dict(d_keep)
    d.pop("ergo_v4_format", None)
    cfg = ErgoConfig(**d)
    cfg._attn_implementation = "sdpa"
    return cfg


def check_disk_safety_or_stop(context: str):
    free_gib = shutil.disk_usage(V4_PREP_DIR).free / (1024 ** 3)
    if free_gib < MIN_FREE_DISK_GIB:
        print(
            f"STOPPED_LOW_DISK_SPACE [{context}]: Free disk space is {free_gib:.2f} GiB "
            f"(< {MIN_FREE_DISK_GIB:.1f} GiB safety threshold). All completed shards & resume state preserved.",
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


def kl_chunk_path(chunk_idx: int) -> str:
    return os.path.join(KL_STATE_DIR, f"H_kl_chunk_{chunk_idx}.pt")


# ======================================================================================
# 1. FULL `meta` DEVICE SKELETON VERIFICATION (0 RAM, 0 GPU) BEFORE DOWNLOADING SHARD 0
# ======================================================================================
def verify_full_meta_skeleton(d_keep: int = D_KEEP) -> dict[str, tuple[int, ...]]:
    """
    Instantiate full `ErgoForCausalLM` on `meta` device (0 RAM), swap all 63 MoE expert
    blocks to `ErgoMxfp4Experts(256, 8192, d_keep)`, and verify 1:1 exact key names and
    shapes across all 1,275 tensors before touching disk or network.
    """
    cfg = load_v4_ergo_config(d_keep)
    assert not cfg.tie_word_embeddings, "Expected tie_word_embeddings=False for Amazon-FMR/Ergo"
    assert d_keep % 32 == 0, f"d_keep={d_keep} must be divisible by 32 for OCP MXFP4"

    with torch.device("meta"):
        model = ErgoForCausalLM(cfg)
        for l in range(1, cfg.num_hidden_layers):
            model.model.layers[l].mlp.experts = ErgoMxfp4Experts(
                cfg.num_experts, cfg.hidden_size, d_keep, rms_norm_eps=cfg.rms_norm_eps
            )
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
    # Layers 1..63 (OCP MXFP4 packed ErgoMxfp4Experts layout)
    for l in range(1, cfg.num_hidden_layers):
        pl = f"model.layers.{l}."
        planned.update({
            pl + "self_attn.qkv_proj.weight": (qkv_out, H),
            pl + "self_attn.o_proj.weight": (H, H),
            pl + "self_attn.q_norm.weight": (hd,),
            pl + "self_attn.k_norm.weight": (hd,),
            pl + "mlp.experts.up_proj": (E, d_keep, H // 2),
            pl + "mlp.experts.up_proj_scale": (E, d_keep, H // 32),
            pl + "mlp.experts.down_proj": (E, H, d_keep // 2),
            pl + "mlp.experts.down_proj_scale": (E, H, d_keep // 32),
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
        f"[META SKELETON CHECK PASSED] 1:1 match across all {len(meta_sd)} tensors of "
        f"Ergo-158B-SlimMoE-v4 (ErgoMxfp4Experts 256x{d_keep}, BF16 skeleton).",
        flush=True,
    )
    return meta_sd


# ======================================================================================
# DEPTH-1 BACKGROUND PREFETCHER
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
# MATH HELPERS: CAUSAL MASK, EFFRANK, ROUTING, CSR INDEX, ATTENTION
# ======================================================================================
def build_causal_mask(seq_len: int, sliding_window: int | None, device: torch.device, dtype: torch.dtype):
    """Return `None` for pure causal or `seq_len <= sliding_window` so SDPA uses AOTriton FlashAttention + native GQA."""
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


def build_csr_by_expert(topk_idx: torch.Tensor, topk_w: torch.Tensor, num_experts: int):
    N, top_k = topk_idx.shape
    flat_e = topk_idx.reshape(-1)
    flat_tok = torch.arange(N, dtype=torch.int32).unsqueeze(1).expand(-1, top_k).reshape(-1)
    flat_w = topk_w.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    sorted_tok = flat_tok[order]
    sorted_w = flat_w[order]
    counts = torch.bincount(sorted_e.long(), minlength=num_experts)
    offsets = torch.zeros(num_experts + 1, dtype=torch.long)
    offsets[1:] = counts.cumsum(0)
    return sorted_tok, sorted_w, counts, offsets


@torch.no_grad()
def load_attention_modules_from_raw(
    shard_path: str, layer_idx: int, config: ErgoConfig, device: torch.device
):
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
    return (input_norm, post_attn_norm, pre_ffn_norm, attn_res_gate, self_attn), export_common


def make_layer_pos_and_mask(seq_len: int, layer_idx: int, config: ErgoConfig, rotary_emb: ErgoRotaryEmbedding, self_attn, device: torch.device):
    layer_type = config.layer_types[layer_idx]
    if layer_type in rotary_emb.rope_type:
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        dummy = torch.empty((1, seq_len, config.hidden_size), device=device, dtype=torch.bfloat16)
        pos_emb = rotary_emb(dummy, pos_ids, layer_type=layer_type)
        del dummy
    else:
        pos_emb = None
    attn_mask = build_causal_mask(seq_len, self_attn.sliding_window, device, torch.bfloat16)
    return pos_emb, attn_mask


@torch.no_grad()
def run_attention_stream_inplace(
    h_in: torch.Tensor,
    mods,
    pos_emb,
    attn_mask,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Overwrites `h_in` with `h_mid` in-place and returns `(h_in_as_h_mid, x_ffn)` to save 4 GiB RAM!"""
    input_norm, post_attn_norm, pre_ffn_norm, attn_res_gate, self_attn = mods
    N = h_in.shape[0]
    x_ffn = torch.empty_like(h_in, dtype=torch.bfloat16)
    for b0 in range(0, N, ATTN_MICRO_BATCH):
        b1 = min(b0 + ATTN_MICRO_BATCH, N)
        hb = h_in[b0:b1].to(device=device, dtype=torch.bfloat16)
        ao, _ = self_attn(
            hidden_states=input_norm(hb).to(torch.bfloat16),
            position_embeddings=pos_emb,
            attention_mask=attn_mask,
        )
        hm = attn_res_gate(post_attn_norm(ao.float()), hb.float()).to(torch.bfloat16)
        h_in[b0:b1] = hm.cpu()
        x_ffn[b0:b1] = pre_ffn_norm(hm).to(torch.bfloat16).cpu()
        del hb, ao, hm
    return h_in, x_ffn


# ======================================================================================
# STEP 0 (EMBED/NORM/LM_HEAD) & LAYER 0 (INTACT DENSE) — REUSES v3 SHARDS 1 & 2!
# ======================================================================================
@torch.no_grad()
def prepare_step0_and_layer0(
    calib_tokens: torch.Tensor,
    canary_tokens: torch.Tensor,
    kl_tokens: torch.Tensor | None,
    weight_map: dict,
    config: ErgoConfig,
    rotary_emb: ErgoRotaryEmbedding,
    out_dir: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    1. Export/reuse `model-00001-of-00065.safetensors` (`embed_tokens`, `norm`, `lm_head`).
    2. Export/reuse `model-00002-of-00065.safetensors` (intact dense `L00`).
    3. Propagate `calib_tokens`, `canary_tokens`, AND (if `kl_tokens` is provided) all 4 KL chunks
       through `L00`, saving `v4_prep/kl_state/H_kl_chunk_{0..3}.pt` with `next_layer=1`.
    """
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    sh1_name = "model-00001-of-00065.safetensors"
    sh2_name = "model-00002-of-00065.safetensors"
    sh1_dst = os.path.join(out_dir, sh1_name)
    sh2_dst = os.path.join(out_dir, sh2_name)
    v3_sh1 = os.path.join(V3_MODEL_DIR, sh1_name)
    v3_sh2 = os.path.join(V3_MODEL_DIR, sh2_name)

    # Shard 1: embed_tokens + norm + lm_head
    if not os.path.exists(sh1_dst):
        if os.path.exists(v3_sh1):
            print(f"[Step 0] Copying pristine BF16 Shard 1 from {v3_sh1} (0 download!)...", flush=True)
            tmp = sh1_dst + ".tmp"
            shutil.copy2(v3_sh1, tmp)
            os.replace(tmp, sh1_dst)
        else:
            src_sh = weight_map["tok_embeddings.weight"]
            sh_p, is_temp, tmp_dir = acquire_shard(src_sh, "S00_embed")
            try:
                with safe_open(sh_p, framework="pt", device="cpu") as f:
                    export_s1 = {
                        "model.embed_tokens.weight": f.get_tensor("tok_embeddings.weight").to(torch.bfloat16).contiguous(),
                        "model.norm.weight": f.get_tensor("norm.weight").to(torch.bfloat16).contiguous(),
                        "lm_head.weight": f.get_tensor("output.weight").to(torch.bfloat16).contiguous(),
                    }
                atomic_save_safetensors(export_s1, sh1_dst)
            finally:
                if is_temp:
                    cleanup_isolated_dir(tmp_dir)
    else:
        print(f"[Step 0] Reusing already-present {sh1_dst}", flush=True)

    # Shard 2: intact dense Layer 0
    if not os.path.exists(sh2_dst):
        if os.path.exists(v3_sh2):
            print(f"[Layer 00] Copying pristine BF16 Shard 2 (L00 dense) from {v3_sh2} (0 download!)...", flush=True)
            tmp = sh2_dst + ".tmp"
            shutil.copy2(v3_sh2, tmp)
            os.replace(tmp, sh2_dst)
        else:
            src_sh = weight_map["layers.0.attention.wqkv.weight"]
            sh_p, is_temp, tmp_dir = acquire_shard(src_sh, "L00")
            try:
                _, export_s2 = load_attention_modules_from_raw(sh_p, 0, config, device)
                with safe_open(sh_p, framework="pt", device="cpu") as f:
                    export_s2["model.layers.0.mlp.up_proj.weight"] = f.get_tensor("layers.0.feed_forward.up.weight").to(torch.bfloat16).contiguous()
                    export_s2["model.layers.0.mlp.down_proj.weight"] = f.get_tensor("layers.0.feed_forward.down.weight").to(torch.bfloat16).contiguous()
                atomic_save_safetensors(export_s2, sh2_dst)
            finally:
                if is_temp:
                    cleanup_isolated_dir(tmp_dir)
    else:
        print(f"[Layer 00] Reusing already-present {sh2_dst}", flush=True)

    # Load Layer 0 modules directly from native HF Shard 2 and verify strict=True!
    input_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    post_attn_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    pre_ffn_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    post_ffn_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    attn_res_gate = ErgoResidualGate(config).to(device)
    ffn_res_gate = ErgoResidualGate(config).to(device)
    self_attn = ErgoAttention(config, 0).to(device=device, dtype=torch.bfloat16)
    mlp = ErgoMLP(config).to(device=device, dtype=torch.bfloat16)

    p0 = "model.layers.0."
    with safe_open(sh2_dst, framework="pt", device="cpu") as f:
        input_norm.weight.copy_(f.get_tensor(p0 + "input_layernorm.weight").to(device))
        post_attn_norm.weight.copy_(f.get_tensor(p0 + "post_attention_layernorm.weight").to(device))
        pre_ffn_norm.weight.copy_(f.get_tensor(p0 + "pre_feedforward_layernorm.weight").to(device))
        post_ffn_norm.weight.copy_(f.get_tensor(p0 + "post_feedforward_layernorm.weight").to(device))
        attn_res_gate.weight.copy_(f.get_tensor(p0 + "attention_residual_gate.weight").float().to(device))
        ffn_res_gate.weight.copy_(f.get_tensor(p0 + "feedforward_residual_gate.weight").float().to(device))
        self_attn.qkv_proj.weight.copy_(f.get_tensor(p0 + "self_attn.qkv_proj.weight").to(device=device, dtype=torch.bfloat16))
        self_attn.o_proj.weight.copy_(f.get_tensor(p0 + "self_attn.o_proj.weight").to(device=device, dtype=torch.bfloat16))
        self_attn.q_norm.weight.copy_(f.get_tensor(p0 + "self_attn.q_norm.weight").to(device))
        self_attn.k_norm.weight.copy_(f.get_tensor(p0 + "self_attn.k_norm.weight").to(device))
        mlp.up_proj.weight.copy_(f.get_tensor(p0 + "mlp.up_proj.weight").to(device=device, dtype=torch.bfloat16))
        mlp.down_proj.weight.copy_(f.get_tensor(p0 + "mlp.down_proj.weight").to(device=device, dtype=torch.bfloat16))

    seq_len = calib_tokens.shape[1]
    pos_emb, attn_mask = make_layer_pos_and_mask(seq_len, 0, config, rotary_emb, self_attn, device)

    def _run_l0_inplace(h_buf: torch.Tensor) -> torch.Tensor:
        N = h_buf.shape[0]
        for b0 in range(0, N, ATTN_MICRO_BATCH):
            b1 = min(b0 + ATTN_MICRO_BATCH, N)
            hb = h_buf[b0:b1].to(device=device, dtype=torch.bfloat16)
            ao, _ = self_attn(
                hidden_states=input_norm(hb).to(torch.bfloat16),
                position_embeddings=pos_emb,
                attention_mask=attn_mask,
            )
            hm = attn_res_gate(post_attn_norm(ao.float()), hb.float())
            xf = pre_ffn_norm(hm.to(torch.bfloat16)).to(torch.bfloat16)
            hn = ffn_res_gate(post_ffn_norm(mlp(xf).float()), hm.float()).to(torch.bfloat16)
            h_buf[b0:b1] = hn.cpu()
            del hb, ao, hm, xf, hn
        return h_buf

    with safe_open(sh1_dst, framework="pt", device="cpu") as f:
        emb_w = f.get_tensor("model.embed_tokens.weight").to(torch.bfloat16)

    h_calib = _run_l0_inplace(F.embedding(calib_tokens, emb_w).contiguous())
    h_canary = _run_l0_inplace(F.embedding(canary_tokens, emb_w).contiguous())

    if kl_tokens is not None:
        os.makedirs(KL_STATE_DIR, exist_ok=True)
        n_total_seq = kl_tokens.shape[0]
        assert n_total_seq % N_KL_CHUNKS == 0, f"KL seqs {n_total_seq} must divide evenly by {N_KL_CHUNKS}"
        c_seqs = n_total_seq // N_KL_CHUNKS
        for c in range(N_KL_CHUNKS):
            cp = kl_chunk_path(c)
            if os.path.exists(cp):
                ck_meta = torch.load(cp, map_location="cpu", weights_only=True)
                if int(ck_meta["next_layer"]) >= 1:
                    print(f"  [L00 KL chunk {c}/{N_KL_CHUNKS-1}] Already at next_layer={ck_meta['next_layer']}, skipping.", flush=True)
                    del ck_meta
                    continue
                del ck_meta
            tc = time.time()
            tok_c = kl_tokens[c * c_seqs : (c + 1) * c_seqs].long()
            h_kl = _run_l0_inplace(F.embedding(tok_c, emb_w).contiguous())
            assert torch.isfinite(h_kl).all(), f"Non-finite in L00 KL chunk {c}!"
            atomic_save_torch({"next_layer": 1, "H": h_kl}, cp)
            print(
                f"  [L00 KL chunk {c}/{N_KL_CHUNKS-1}] Saved {tuple(h_kl.shape)} ({os.path.getsize(cp)/1024**3:.2f} GiB) in {time.time()-tc:.1f}s",
                flush=True,
            )
            del h_kl, tok_c
            gc.collect()

    del emb_w, input_norm, post_attn_norm, pre_ffn_norm, post_ffn_norm, attn_res_gate, ffn_res_gate, self_attn, mlp, pos_emb, attn_mask
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Step 0 + Layer 00 Dense COMPLETE] in {time.time()-t0:.1f}s", flush=True)
    return h_calib, h_canary


# ======================================================================================
# CORE FUSED MOE LAYER SLIMMING + PRE-RMSNORM RIDGE (512x512) + MXFP4 PACK + c_e
# ======================================================================================
@torch.no_grad()
def slim_and_ridge_moe_core_v4(
    x_tr_flat: torch.Tensor,            # [N_tr, H] CPU BF16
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
    Fused outer `for e in range(256)` loop for `Ergo-158B-SlimMoE-v4`:
      - Fast zero-`ldexp` bit-exact MXFP4->BF16 dequant ONCE per expert.
      - Sub-pass A: `NormAware_L2` neuron selection (top `d_keep=512`).
      - Bit-exact copy of `up_proj[e, idx_k]` & `up_proj_scale[e, idx_k]` (0 re-quant loss!).
      - Sub-pass B: Pre-RMSNorm Ridge `512x512` (GPU FP32 `addmm_` + `linalg.solve`, CPU FP64 fallback)
        + cold-expert safeguards -> immediate OCP MXFP4 pack (`pack_mxfp4`) -> dequant `w_d_q4`.
      - Sub-pass C: Per-expert post-RMSNorm `c_e in [0.5, 1.2]` evaluated against `w_d_q4` (so `c_e`
        also compensates any MXFP4 scale bias!) + exact on-policy `y_tr_stu_cpu` propagation via `w_d_q4`.
      - Sub-pass D: Live `8k` held-out canary dual-stream (`y_s_val_stu` via `w_d_q4`, `y_s_val_tea`, `y_t_val_tea`).
    """
    ff_prefix = f"layers.{layer_idx}.feed_forward."
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        up_p = f.get_tensor(ff_prefix + "up_proj")           # [256, 4096, 4096] uint8
        up_s = f.get_tensor(ff_prefix + "up_proj_scale")     # [256, 4096, 256] uint8
        dn_p = f.get_tensor(ff_prefix + "down_proj")         # [256, 8192, 2048] uint8
        dn_s = f.get_tensor(ff_prefix + "down_proj_scale")   # [256, 8192, 128] uint8
        exp_norm_all = f.get_tensor(ff_prefix + "expert_output_norm.scale").float()
        gate_kernel = f.get_tensor(ff_prefix + "gate_kernel")
        router_bias = f.get_tensor(ff_prefix + "router_bias")

    E, d_native, _ = up_p.shape
    H = config.hidden_size
    top_k = config.num_experts_per_tok
    r_scale = float(config.moe_routed_scaling_factor)
    eps = config.rms_norm_eps

    tr_idx, tr_w = native_route_all(x_tr_flat, gate_kernel, router_bias, top_k, r_scale, device)
    sorted_tr_tok, sorted_tr_w, counts_tr, offsets_tr = build_csr_by_expert(tr_idx, tr_w, E)
    del tr_idx, tr_w

    # Keep x_tr_flat (3 GiB BF16) and y_tr_stu (6 GiB FP32) GPU-resident to eliminate 1,000+ host sync stalls!
    x_tr_gpu = x_tr_flat.to(device=device, dtype=torch.bfloat16)
    y_tr_stu_gpu = torch.zeros((x_tr_flat.shape[0], H), device=device, dtype=torch.float32)
    sorted_tr_tok_gpu = sorted_tr_tok.to(device=device, dtype=torch.long)
    sorted_tr_w_gpu = sorted_tr_w.to(device=device, dtype=torch.float32)
    del sorted_tr_tok, sorted_tr_w

    has_val = (x_s_val_flat is not None) and (x_t_val_flat is not None)
    if has_val:
        sv_idx, sv_w = native_route_all(x_s_val_flat, gate_kernel, router_bias, top_k, r_scale, device)
        tv_idx, tv_w = native_route_all(x_t_val_flat, gate_kernel, router_bias, top_k, r_scale, device)
        x_sv_gpu = x_s_val_flat.to(device=device, dtype=torch.bfloat16)
        x_tv_gpu = x_t_val_flat.to(device=device, dtype=torch.bfloat16)
        y_s_val_stu_gpu = torch.zeros((x_s_val_flat.shape[0], H), device=device, dtype=torch.float32)
        y_s_val_tea_gpu = torch.zeros((x_s_val_flat.shape[0], H), device=device, dtype=torch.float32)
        y_t_val_tea_gpu = torch.zeros((x_t_val_flat.shape[0], H), device=device, dtype=torch.float32)
    else:
        sv_idx = sv_w = tv_idx = tv_w = None
        x_sv_gpu = x_tv_gpu = None
        y_s_val_stu_gpu = y_s_val_tea_gpu = y_t_val_tea_gpu = None

    # Output packed MXFP4 buffers matching ErgoMxfp4Experts 1:1
    out_up_p = torch.empty((E, d_keep, H // 2), dtype=torch.uint8)
    out_up_s = torch.empty((E, d_keep, H // 32), dtype=torch.uint8)
    out_dn_p = torch.empty((E, H, d_keep // 2), dtype=torch.uint8)
    out_dn_s = torch.empty((E, H, d_keep // 32), dtype=torch.uint8)
    out_en_f32 = torch.empty((E, H), dtype=torch.float32)

    byte_lut = _build_byte_lut(device)
    n_cold_32, n_boost_2dk, n_fp64_fb, n_zero_act_tr = 0, 0, 0, 0
    dw_ratios, ce_vals = [], []

    for e in range(E):
        up_p_e = up_p[e].to(device)
        up_s_e = up_s[e].to(device)
        dn_p_e = dn_p[e].to(device)
        dn_s_e = dn_s[e].to(device)
        w_u_full = dequant_mxfp4_bf16(up_p_e, up_s_e, byte_lut)  # [4096, 8192] bf16
        w_d_full = dequant_mxfp4_bf16(dn_p_e, dn_s_e, byte_lut)  # [8192, 4096] bf16
        en_e = exp_norm_all[e].to(device)                         # [8192] fp32

        o0, o1 = int(offsets_tr[e].item()), int(offsets_tr[e + 1].item())
        te = o1 - o0
        tok_e = sorted_tr_tok_gpu[o0:o1]
        w_e = sorted_tr_w_gpu[o0:o1]

        wd_scaled_norm = (w_d_full.float() * en_e.unsqueeze(1)).norm(dim=0)  # [4096]

        # FAST SINGLE-PASS PATH (te <= 16384 -> ~240 MB avg GPU temp): computes w_u_full & w_d_full ONCE instead of 3x!
        if 0 < te <= EXPERT_CACHE_MAX_TOK:
            act_full = torch.empty((te, d_native), device=device, dtype=torch.bfloat16)
            o_full = torch.empty((te, H), device=device, dtype=torch.float32)
            s_na_sq = torch.zeros(d_native, device=device, dtype=torch.float64)
            w_tilde_all = torch.empty((te, 1), device=device, dtype=torch.float32)
            for c0 in range(0, te, EXPERT_MICRO_CHUNK):
                c1 = min(c0 + EXPERT_MICRO_CHUNK, te)
                xb = x_tr_gpu[tok_e[c0:c1]]
                wb = w_e[c0:c1].unsqueeze(-1)
                act = F.relu(F.linear(xb, w_u_full)).pow(2)
                of = F.linear(act, w_d_full).float()
                rms_o = of.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt().clamp_min(1e-6)
                wt = wb / rms_o
                act_full[c0:c1] = act
                o_full[c0:c1] = of
                w_tilde_all[c0:c1] = wt
                s_na_sq += (wt * act.float()).pow(2).sum(dim=0, dtype=torch.float64)
                del xb, wb, act, of, rms_o, wt

            scores_e = (s_na_sq / float(te)).sqrt().float() * wd_scaled_norm
            idx_k = scores_e.topk(d_keep, sorted=False).indices
            w_d_k = w_d_full[:, idx_k].contiguous()
            out_up_p[e] = up_p_e[idx_k].cpu()
            out_up_s[e] = up_s_e[idx_k].cpu()
            del up_p_e, up_s_e, dn_p_e, dn_s_e

            act_k = act_full[:, idx_k].contiguous()
            del act_full

            # Sub-pass B: Pre-RMSNorm Ridge using ALREADY-COMPUTED act_k & o_full (ZERO extra w_u_full/w_d_full GEMMs!)
            if te < 32:
                n_cold_32 += 1
                w_d_new = w_d_k
                dw_ratios.append(0.0)
            else:
                G_e = torch.zeros((d_keep, d_keep), device=device, dtype=torch.float32)
                B_e = torch.zeros((d_keep, H), device=device, dtype=torch.float32)
                for c0 in range(0, te, EXPERT_MICRO_CHUNK):
                    c1 = min(c0 + EXPERT_MICRO_CHUNK, te)
                    ak = act_k[c0:c1]
                    of = o_full[c0:c1]
                    wt = w_tilde_all[c0:c1]
                    o_kept = F.linear(ak, w_d_k).float()
                    A_w = ak.float() * wt
                    R_w = (of - o_kept) * wt
                    G_e.addmm_(A_w.T, A_w)
                    B_e.addmm_(A_w.T, R_w)
                    del ak, of, wt, o_kept, A_w, R_w
                s_diag = max(float(G_e.diagonal().mean().item()), 1e-8)
                lam_e = lam_rel * s_diag
                if te < 2 * d_keep:
                    lam_e *= max(1.0, (2.0 * d_keep) / float(te))
                    n_boost_2dk += 1
                G_e.diagonal().add_(max(lam_e, 1e-6))
                try:
                    dW_T = torch.linalg.solve(G_e, B_e)
                    if not torch.isfinite(dW_T).all():
                        raise RuntimeError("non-finite GPU solve")
                except RuntimeError:
                    n_fp64_fb += 1
                    dW_T = torch.linalg.solve(G_e.double().cpu(), B_e.double().cpu()).float().to(device)
                dW = dW_T.T
                base_n = float(w_d_k.float().norm().item())
                dw_ratios.append(float(dW.norm().item()) / max(base_n, 1e-12))
                w_d_new = (w_d_k.float() + dW).to(torch.bfloat16).contiguous()
                del G_e, B_e, dW_T, dW
            del w_tilde_all

            # Pack w_d_new -> OCP MXFP4 & dequant w_d_q4
            dn_pk_e, dn_sc_e = pack_mxfp4(w_d_new)
            out_dn_p[e] = dn_pk_e.cpu()
            out_dn_s[e] = dn_sc_e.cpu()
            w_d_q4 = dequant_mxfp4_bf16(dn_pk_e, dn_sc_e, byte_lut)
            del w_d_new, dn_pk_e, dn_sc_e

            # Sub-pass C: Fused `c_e` + on-policy `y_tr_stu_gpu` using ALREADY-COMPUTED act_k & o_full (1 GEMM total!)
            n_zero_act_tr += int((act_k.sum(dim=-1) == 0).sum().item())
            ys_raw_all = torch.empty((te, H), device=device, dtype=torch.float32)
            num_c, den_c = 0.0, 0.0
            for c0 in range(0, te, EXPERT_MICRO_CHUNK):
                c1 = min(c0 + EXPERT_MICRO_CHUNK, te)
                os_ = F.linear(act_k[c0:c1], w_d_q4).float()
                ys_raw = F.rms_norm(os_, (H,), eps=eps) * en_e
                ys_raw_all[c0:c1] = ys_raw
                if te >= 32:
                    w2 = w_e[c0:c1].double().pow(2)
                    yf = (F.rms_norm(o_full[c0:c1], (H,), eps=eps) * en_e).double()
                    ys_d = ys_raw.double()
                    num_c += float((w2 * (ys_d * yf).sum(dim=-1)).sum().item())
                    den_c += float((w2 * (ys_d * ys_d).sum(dim=-1)).sum().item())
                    del w2, yf, ys_d
                del os_, ys_raw
            del act_k, o_full

            c_e = max(CE_CLAMP_LO, min(CE_CLAMP_HI, num_c / max(den_c, 1e-12))) if (te >= 32 and den_c > 1e-12) else 1.0
            ce_vals.append(c_e)
            en_e_new = (en_e * c_e).float()
            out_en_f32[e] = en_e_new.cpu()

            # Exact on-policy accumulation on GPU (ZERO host sync!)
            for c0 in range(0, te, EXPERT_MICRO_CHUNK):
                c1 = min(c0 + EXPERT_MICRO_CHUNK, te)
                y_tr_stu_gpu.index_add_(0, tok_e[c0:c1], (ys_raw_all[c0:c1] * c_e) * w_e[c0:c1].unsqueeze(-1))
            del ys_raw_all
        else:
            # Streaming fallback for empty (`te == 0`) or extreme hot experts (`te > 16384`)
            if te > 0:
                s_na_sq = torch.zeros(d_native, device=device, dtype=torch.float64)
                for c0 in range(0, te, EXPERT_MICRO_CHUNK):
                    c1 = min(c0 + EXPERT_MICRO_CHUNK, te)
                    xb = x_tr_gpu[tok_e[c0:c1]]
                    wb = w_e[c0:c1].unsqueeze(-1)
                    act = F.relu(F.linear(xb, w_u_full)).pow(2)
                    o_full = F.linear(act, w_d_full).float()
                    rms_o = o_full.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt().clamp_min(1e-6)
                    s_na_sq += ((wb / rms_o) * act.float()).pow(2).sum(dim=0, dtype=torch.float64)
                    del xb, wb, act, o_full, rms_o
                scores_e = (s_na_sq / float(te)).sqrt().float() * wd_scaled_norm
            else:
                scores_e = w_u_full.float().norm(dim=1) * wd_scaled_norm

            idx_k = scores_e.topk(d_keep, sorted=False).indices
            w_u_k = w_u_full[idx_k].contiguous()
            w_d_k = w_d_full[:, idx_k].contiguous()
            out_up_p[e] = up_p_e[idx_k].cpu()
            out_up_s[e] = up_s_e[idx_k].cpu()
            del up_p_e, up_s_e, dn_p_e, dn_s_e

            if te < 32:
                n_cold_32 += 1
                w_d_new = w_d_k
                dw_ratios.append(0.0)
            else:
                G_e = torch.zeros((d_keep, d_keep), device=device, dtype=torch.float32)
                B_e = torch.zeros((d_keep, H), device=device, dtype=torch.float32)
                for c0 in range(0, te, EXPERT_MICRO_CHUNK):
                    c1 = min(c0 + EXPERT_MICRO_CHUNK, te)
                    xb = x_tr_gpu[tok_e[c0:c1]]
                    wb = w_e[c0:c1].unsqueeze(-1)
                    act_f = F.relu(F.linear(xb, w_u_full)).pow(2)
                    o_f = F.linear(act_f, w_d_full).float()
                    act_k = act_f[:, idx_k]
                    o_kept = F.linear(act_k, w_d_k).float()
                    wt = wb / o_f.pow(2).mean(dim=-1, keepdim=True).add(eps).sqrt().clamp_min(1e-6)
                    A_w = act_k.float() * wt
                    R_w = (o_f - o_kept) * wt
                    G_e.addmm_(A_w.T, A_w)
                    B_e.addmm_(A_w.T, R_w)
                    del xb, wb, act_f, o_f, act_k, o_kept, wt, A_w, R_w
                s_diag = max(float(G_e.diagonal().mean().item()), 1e-8)
                lam_e = lam_rel * s_diag
                if te < 2 * d_keep:
                    lam_e *= max(1.0, (2.0 * d_keep) / float(te))
                    n_boost_2dk += 1
                G_e.diagonal().add_(max(lam_e, 1e-6))
                try:
                    dW_T = torch.linalg.solve(G_e, B_e)
                    if not torch.isfinite(dW_T).all():
                        raise RuntimeError("non-finite GPU solve")
                except RuntimeError:
                    n_fp64_fb += 1
                    dW_T = torch.linalg.solve(G_e.double().cpu(), B_e.double().cpu()).float().to(device)
                dW = dW_T.T
                dw_ratios.append(float(dW.norm().item()) / max(float(w_d_k.float().norm().item()), 1e-12))
                w_d_new = (w_d_k.float() + dW).to(torch.bfloat16).contiguous()
                del G_e, B_e, dW_T, dW

            dn_pk_e, dn_sc_e = pack_mxfp4(w_d_new)
            out_dn_p[e] = dn_pk_e.cpu()
            out_dn_s[e] = dn_sc_e.cpu()
            w_d_q4 = dequant_mxfp4_bf16(dn_pk_e, dn_sc_e, byte_lut)
            del w_d_new, dn_pk_e, dn_sc_e

            if te >= 32:
                stride = max(1, te // 6144)
                tok_c = tok_e[::stride]
                w_c = w_e[::stride]
                num_c, den_c = 0.0, 0.0
                for c0 in range(0, tok_c.shape[0], EXPERT_MICRO_CHUNK):
                    c1 = min(c0 + EXPERT_MICRO_CHUNK, tok_c.shape[0])
                    xb = x_tr_gpu[tok_c[c0:c1]]
                    w2 = w_c[c0:c1].double().pow(2)
                    hf = F.relu(F.linear(xb, w_u_full)).pow(2)
                    yf = (F.rms_norm(F.linear(hf, w_d_full).float(), (H,), eps=eps) * en_e).double()
                    ys = (F.rms_norm(F.linear(hf[:, idx_k], w_d_q4).float(), (H,), eps=eps) * en_e).double()
                    num_c += float((w2 * (ys * yf).sum(dim=-1)).sum().item())
                    den_c += float((w2 * (ys * ys).sum(dim=-1)).sum().item())
                    del xb, w2, hf, yf, ys
                c_e = max(CE_CLAMP_LO, min(CE_CLAMP_HI, num_c / max(den_c, 1e-12))) if den_c > 1e-12 else 1.0
            else:
                c_e = 1.0
            ce_vals.append(c_e)
            en_e_new = (en_e * c_e).float()
            out_en_f32[e] = en_e_new.cpu()

            if te > 0:
                for c0 in range(0, te, EXPERT_MICRO_CHUNK):
                    c1 = min(c0 + EXPERT_MICRO_CHUNK, te)
                    t_sl = tok_e[c0:c1]
                    hs = F.relu(F.linear(x_tr_gpu[t_sl], w_u_k)).pow(2)
                    n_zero_act_tr += int((hs.sum(dim=-1) == 0).sum().item())
                    ys_w = (F.rms_norm(F.linear(hs, w_d_q4).float(), (H,), eps=eps) * en_e_new) * w_e[c0:c1].unsqueeze(-1)
                    y_tr_stu_gpu.index_add_(0, t_sl, ys_w)
                    del hs, ys_w
            del w_u_k

        # 4. Sub-pass D: Live held-out 8k canary on GPU (ZERO per-expert host sync!)
        if has_val:
            ti_s, kp_s = torch.where(sv_idx == e)
            if ti_s.numel() > 0:
                ti_sg = ti_s.to(device=device, dtype=torch.long)
                ws_b = sv_w[ti_s, kp_s].to(device=device, dtype=torch.float32).unsqueeze(-1)
                hf = F.relu(F.linear(x_sv_gpu[ti_sg], w_u_full)).pow(2)
                yf_w = (F.rms_norm(F.linear(hf, w_d_full).float(), (H,), eps=eps) * en_e) * ws_b
                ys_w = (F.rms_norm(F.linear(hf[:, idx_k], w_d_q4).float(), (H,), eps=eps) * en_e_new) * ws_b
                y_s_val_tea_gpu.index_add_(0, ti_sg, yf_w)
                y_s_val_stu_gpu.index_add_(0, ti_sg, ys_w)
                del ti_sg, ws_b, hf, yf_w, ys_w

            ti_t, kp_t = torch.where(tv_idx == e)
            if ti_t.numel() > 0:
                ti_tg = ti_t.to(device=device, dtype=torch.long)
                wt_b = tv_w[ti_t, kp_t].to(device=device, dtype=torch.float32).unsqueeze(-1)
                hf = F.relu(F.linear(x_tv_gpu[ti_tg], w_u_full)).pow(2)
                yt_w = (F.rms_norm(F.linear(hf, w_d_full).float(), (H,), eps=eps) * en_e) * wt_b
                y_t_val_tea_gpu.index_add_(0, ti_tg, yt_w)
                del ti_tg, wt_b, hf, yt_w

        del w_u_full, w_d_full, w_d_k, w_d_q4, en_e, en_e_new

    y_tr_stu_cpu = y_tr_stu_gpu.cpu()
    del x_tr_gpu, y_tr_stu_gpu, sorted_tr_tok_gpu, sorted_tr_w_gpu
    if has_val:
        y_s_val_stu = y_s_val_stu_gpu.cpu()
        y_s_val_tea = y_s_val_tea_gpu.cpu()
        y_t_val_tea = y_t_val_tea_gpu.cpu()
        del x_sv_gpu, x_tv_gpu, y_s_val_stu_gpu, y_s_val_tea_gpu, y_t_val_tea_gpu
    else:
        y_s_val_stu = y_s_val_tea = y_t_val_tea = None

    del up_p, up_s, dn_p, dn_s, byte_lut
    torch.cuda.empty_cache()

    dw_t = torch.tensor(dw_ratios, dtype=torch.float32)
    ce_t = torch.tensor(ce_vals, dtype=torch.float32)
    stats = {
        "n_cold_lt32": n_cold_32,
        "n_boost_lt2dk": n_boost_2dk,
        "n_fp64_fb": n_fp64_fb,
        "dw_p95": float(torch.quantile(dw_t, 0.95).item()),
        "dw_max": float(dw_t.max().item()),
        "ce_min": float(ce_t.min().item()),
        "ce_mean": float(ce_t.mean().item()),
        "ce_max": float(ce_t.max().item()),
        "zero_act_tr_pct": 100.0 * n_zero_act_tr / max(int(counts_tr.sum().item()), 1),
    }

    if has_val:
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
        "out_up_p": out_up_p,
        "out_up_s": out_up_s,
        "out_dn_p": out_dn_p,
        "out_dn_s": out_dn_s,
        "out_en_f32": out_en_f32,
        "gate_linear_f32": gate_kernel.T.float().contiguous(),
        "router_bias_f32": router_bias.float().contiguous(),
        "y_tr_stu_cpu": y_tr_stu_cpu,
        "y_s_val_stu": y_s_val_stu,
        "y_t_val_tea": y_t_val_tea,
        "stats": stats,
    }


@torch.no_grad()
def run_intact_teacher_routed_chunk_gpu(
    x_flat_gpu: torch.Tensor,    # [N_tok, H] GPU BF16
    y_accum_gpu: torch.Tensor,   # [N_tok, H] GPU FP32 (pre-filled with y_shared, modified in-place!)
    up_p: torch.Tensor,
    up_s: torch.Tensor,
    dn_p: torch.Tensor,
    dn_s: torch.Tensor,
    exp_norm_all: torch.Tensor,
    gate_kernel: torch.Tensor,
    router_bias: torch.Tensor,
    config: ErgoConfig,
    byte_lut: torch.Tensor,
    device: torch.device,
):
    """Exact 100% intact 1.1T routed MoE forward completely GPU-resident (ZERO per-expert CPU sync!)."""
    E = config.num_experts
    H = config.hidden_size
    top_k = config.num_experts_per_tok
    r_scale = float(config.moe_routed_scaling_factor)
    eps = config.rms_norm_eps
    N = x_flat_gpu.shape[0]

    # Route directly on GPU in 8192-token slices
    all_idx = torch.empty((N, top_k), device=device, dtype=torch.int32)
    all_w = torch.empty((N, top_k), device=device, dtype=torch.float32)
    gk = gate_kernel.float().to(device)
    rb = router_bias.float().to(device).unsqueeze(0)
    for s0 in range(0, N, 8192):
        s1 = min(s0 + 8192, N)
        sc = (x_flat_gpu[s0:s1].float() @ gk).sigmoid()
        ti = (sc + rb).topk(top_k, dim=-1, sorted=False).indices
        tw = sc.gather(1, ti)
        tw = tw / (tw.sum(dim=-1, keepdim=True) + 1e-20) * r_scale
        all_idx[s0:s1] = ti.to(torch.int32)
        all_w[s0:s1] = tw
        del sc, ti, tw
    del gk, rb

    # Build CSR index lists directly on GPU
    flat_e = all_idx.reshape(-1)
    flat_tok = torch.arange(N, device=device, dtype=torch.long).unsqueeze(1).expand(-1, top_k).reshape(-1)
    flat_w = all_w.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    sorted_tok = flat_tok[order]
    sorted_w = flat_w[order]
    counts = torch.bincount(sorted_e.long(), minlength=E).cpu()
    offsets = torch.zeros(E + 1, dtype=torch.long)
    offsets[1:] = counts.cumsum(0)
    del all_idx, all_w, flat_e, flat_tok, flat_w, order, sorted_e

    for e in range(E):
        o0, o1 = int(offsets[e].item()), int(offsets[e + 1].item())
        if o1 == o0:
            continue
        w_u_full = dequant_mxfp4_bf16(up_p[e].to(device, non_blocking=True), up_s[e].to(device, non_blocking=True), byte_lut)
        w_d_full = dequant_mxfp4_bf16(dn_p[e].to(device, non_blocking=True), dn_s[e].to(device, non_blocking=True), byte_lut)
        en_e = exp_norm_all[e].to(device, non_blocking=True)
        tok_e = sorted_tok[o0:o1]
        w_e = sorted_w[o0:o1]
        te = o1 - o0
        for c0 in range(0, te, EXPERT_MICRO_CHUNK):
            c1 = min(c0 + EXPERT_MICRO_CHUNK, te)
            t_slice = tok_e[c0:c1]
            xb = x_flat_gpu[t_slice]
            wb = w_e[c0:c1].unsqueeze(-1)
            hf = F.relu(F.linear(xb, w_u_full)).pow(2)
            of = F.linear(hf, w_d_full).float()
            ye = (F.rms_norm(of, (H,), eps=eps) * en_e) * wb
            y_accum_gpu.index_add_(0, t_slice, ye)
            del xb, wb, hf, of, ye
        del w_u_full, w_d_full, en_e

    del sorted_tok, sorted_w, offsets, counts
    torch.cuda.empty_cache()


@torch.no_grad()
def propagate_kl_chunks_intact_teacher(
    layer_idx: int,
    shard_path: str,
    config: ErgoConfig,
    rotary_emb: ErgoRotaryEmbedding,
    device: torch.device,
) -> float:
    """
    Propagate all 4 transactional `4.0 GiB` KL chunks (`2048 x 512 = 1,048,576` tokens total)
    through the 100% intact 1.1T Teacher Layer `layer_idx` completely GPU-resident (`~13.5 GiB` VRAM,
    `~7.5 GiB` CPU RAM, ZERO per-expert host sync!).
    """
    t0 = time.time()
    pending_chunks = []
    for c in range(N_KL_CHUNKS):
        cp = kl_chunk_path(c)
        assert os.path.exists(cp), f"Missing KL chunk {cp}!"
        ck = torch.load(cp, map_location="cpu", weights_only=True)
        nl = int(ck["next_layer"])
        del ck
        if nl == layer_idx:
            pending_chunks.append(c)
        elif nl == layer_idx + 1:
            continue
        else:
            raise RuntimeError(f"Corrupt KL chunk {c} state: next_layer={nl}, expected {layer_idx} or {layer_idx+1}")

    if not pending_chunks:
        return 0.0

    attn_mods, _ = load_attention_modules_from_raw(shard_path, layer_idx, config, device)
    input_norm, post_attn_norm, pre_ffn_norm, attn_res_gate, self_attn = attn_mods
    ff_prefix = f"layers.{layer_idx}.feed_forward."
    shared_exp = ErgoSharedExpert(config).to(device=device, dtype=torch.bfloat16)
    post_ffn_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    ffn_res_gate = ErgoResidualGate(config).to(device)

    with safe_open(shard_path, framework="pt", device="cpu") as f:
        shared_exp.up_proj.weight.copy_(f.get_tensor(ff_prefix + "shared_up_proj").T.to(device=device, dtype=torch.bfloat16))
        shared_exp.down_proj.weight.copy_(f.get_tensor(ff_prefix + "shared_down_proj").T.to(device=device, dtype=torch.bfloat16))
        shared_exp.norm.weight.copy_(f.get_tensor(ff_prefix + "shared_expert_output_norm.scale").to(device=device, dtype=torch.bfloat16))
        post_ffn_norm.weight.copy_(f.get_tensor(f"layers.{layer_idx}.post_ffn_norm.weight").to(device))
        ffn_res_gate.weight.copy_(f.get_tensor(f"layers.{layer_idx}.post_ffn_residual.scale").float().to(device))

        up_p = f.get_tensor(ff_prefix + "up_proj")
        up_s = f.get_tensor(ff_prefix + "up_proj_scale")
        dn_p = f.get_tensor(ff_prefix + "down_proj")
        dn_s = f.get_tensor(ff_prefix + "down_proj_scale")
        exp_norm_all = f.get_tensor(ff_prefix + "expert_output_norm.scale").float()
        gate_kernel = f.get_tensor(ff_prefix + "gate_kernel")
        router_bias = f.get_tensor(ff_prefix + "router_bias")

    byte_lut = _build_byte_lut(device)
    H = config.hidden_size
    pos_emb = attn_mask = None

    for c in pending_chunks:
        cp = kl_chunk_path(c)
        ck = torch.load(cp, map_location="cpu", weights_only=True)
        h_kl = ck["H"]  # [512, 512, 8192] BF16 (4.00 GiB CPU)
        del ck
        N_seq, S, _ = h_kl.shape
        if pos_emb is None:
            pos_emb, attn_mask = make_layer_pos_and_mask(S, layer_idx, config, rotary_emb, self_attn, device)

        # 1. Attention + pre_ffn_norm -> overwrite h_kl (CPU) with h_mid, keep x_kl directly on GPU (4 GiB) + y_ffn_gpu (8 GiB)!
        x_kl_gpu = torch.empty((N_seq, S, H), device=device, dtype=torch.bfloat16)
        y_ffn_gpu = torch.empty((N_seq, S, H), device=device, dtype=torch.float32)
        for b0 in range(0, N_seq, ATTN_MICRO_BATCH):
            b1 = min(b0 + ATTN_MICRO_BATCH, N_seq)
            hb = h_kl[b0:b1].to(device=device, dtype=torch.bfloat16)
            ao, _ = self_attn(
                hidden_states=input_norm(hb).to(torch.bfloat16),
                position_embeddings=pos_emb,
                attention_mask=attn_mask,
            )
            hm = attn_res_gate(post_attn_norm(ao.float()), hb.float()).to(torch.bfloat16)
            xf = pre_ffn_norm(hm).to(torch.bfloat16)
            h_kl[b0:b1] = hm.cpu()
            x_kl_gpu[b0:b1] = xf
            y_ffn_gpu[b0:b1] = shared_exp(xf).float()
            del hb, ao, hm, xf

        # 2. Exact 256-expert routed output accumulated directly in GPU FP32 y_ffn_gpu!
        run_intact_teacher_routed_chunk_gpu(
            x_kl_gpu.view(-1, H), y_ffn_gpu.view(-1, H),
            up_p, up_s, dn_p, dn_s, exp_norm_all, gate_kernel, router_bias,
            config, byte_lut, device,
        )
        del x_kl_gpu

        # 3. post_ffn_norm + feedforward_residual_gate -> overwrite h_kl in-place
        for b0 in range(0, N_seq, ATTN_MICRO_BATCH):
            b1 = min(b0 + ATTN_MICRO_BATCH, N_seq)
            hm = h_kl[b0:b1].to(device=device, dtype=torch.float32)
            h_kl[b0:b1] = ffn_res_gate(post_ffn_norm(y_ffn_gpu[b0:b1]), hm).to(torch.bfloat16).cpu()
            del hm
        del y_ffn_gpu
        torch.cuda.empty_cache()

        if not torch.isfinite(h_kl).all():
            raise RuntimeError(f"Non-finite activations detected in 1.1T KL chunk {c} at Layer {layer_idx}!")

        atomic_save_torch({"next_layer": layer_idx + 1, "H": h_kl}, cp)
        del h_kl
        gc.collect()

    del attn_mods, input_norm, post_attn_norm, pre_ffn_norm, attn_res_gate, self_attn
    del shared_exp, post_ffn_norm, ffn_res_gate, up_p, up_s, dn_p, dn_s, exp_norm_all, gate_kernel, router_bias, byte_lut, pos_emb, attn_mask
    gc.collect()
    torch.cuda.empty_cache()
    return time.time() - t0


@torch.no_grad()
def process_moe_layer_full_v4(
    layer_idx: int,
    shard_path: str,
    h_student: torch.Tensor,
    h_s_val: torch.Tensor,
    h_t_val: torch.Tensor,
    config: ErgoConfig,
    rotary_emb: ErgoRotaryEmbedding,
    out_dir: str,
    device: torch.device,
    d_keep: int = D_KEEP,
    lam_rel: float = LAM_REL,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str, dict]:
    """Process MoE Layer `l` end-to-end and write permanent v4 HF shard `model-{l+2:05d}-of-00065.safetensors`."""
    t0 = time.time()
    hf_prefix = f"model.layers.{layer_idx}."
    ff_prefix = f"layers.{layer_idx}.feed_forward."

    # 1. Attention + pre-FFN norms across all 3 student/canary streams
    attn_mods, export_sd = load_attention_modules_from_raw(shard_path, layer_idx, config, device)
    _, S, H = h_student.shape
    pos_emb, attn_mask = make_layer_pos_and_mask(S, layer_idx, config, rotary_emb, attn_mods[4], device)

    h_mid, x_ffn = {}, {}
    for k, h_src in (("student", h_student), ("s_val", h_s_val), ("t_val", h_t_val)):
        # Work on a cloned buffer so h_student stays untouched if interrupted before resume save
        hm, xf = run_attention_stream_inplace(h_src.clone(), attn_mods, pos_emb, attn_mask, device)
        h_mid[k] = hm
        x_ffn[k] = xf
    del attn_mods, pos_emb, attn_mask
    torch.cuda.empty_cache()

    # 2. Shared Expert (EXPLICIT .T.contiguous())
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

    # 3. Fused 256-expert Slim + Pre-RMSNorm Ridge (512x512) + MXFP4 Pack + c_e + Live Canary
    N_tr = x_ffn["student"].shape[0]
    N_val = x_ffn["s_val"].shape[0]
    core = slim_and_ridge_moe_core_v4(
        x_ffn["student"].view(-1, H),
        x_ffn["s_val"].view(-1, H),
        x_ffn["t_val"].view(-1, H),
        shard_path, layer_idx, config, device, d_keep=d_keep, lam_rel=lam_rel,
    )

    # 4. Assemble and atomically save the final permanent v4 HF shard
    export_sd[hf_prefix + "mlp.experts.up_proj"] = core["out_up_p"]
    export_sd[hf_prefix + "mlp.experts.up_proj_scale"] = core["out_up_s"]
    export_sd[hf_prefix + "mlp.experts.down_proj"] = core["out_dn_p"]
    export_sd[hf_prefix + "mlp.experts.down_proj_scale"] = core["out_dn_s"]
    export_sd[hf_prefix + "mlp.experts.post_expert_norm.weight"] = core["out_en_f32"]
    export_sd[hf_prefix + "mlp.gate.linear.weight"] = core["gate_linear_f32"]
    export_sd[hf_prefix + "mlp.gate.e_score_correction_bias"] = core["router_bias_f32"]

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
            ffn_sum = (
                y_shared[k][b0:b1].to(device=device, dtype=torch.float32)
                + y_routed[k][b0:b1].to(device=device, dtype=torch.float32)
            )
            hm = h_mid[k][b0:b1].to(device=device, dtype=torch.float32)
            hn[b0:b1] = ffn_res_gate(post_ffn_norm(ffn_sum), hm).to(torch.bfloat16).cpu()
            del ffn_sum, hm
        h_next[k] = hn

    stats = core["stats"]
    stats["layer"] = layer_idx
    stats["v4_s"] = round(time.time() - t0, 1)
    stats["peak_vram_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 2)

    del post_ffn_norm, ffn_res_gate, h_mid, x_ffn, y_shared, y_routed, core, export_sd
    gc.collect()
    torch.cuda.empty_cache()
    return h_next["student"], h_next["s_val"], h_next["t_val"], out_shard_name, stats


# ======================================================================================
# FINALIZE HF MODEL DIR + STEP-0 CE LOSS + 1M TOP-64 TEACHER LOGITS EXTRACTION
# ======================================================================================
def finalize_hf_model_dir(out_dir: str, meta_sd: dict[str, tuple[int, ...]], d_keep: int = D_KEEP):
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

    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": weight_map_out}, f, indent=2)

    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(build_clean_v4_config_dict(d_keep), f, indent=2)

    for fname in (
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "chat_template.jinja", "generation_config.json", "tokenizer.model",
    ):
        src = os.path.join(TOKENIZER_SRC_DIR, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, fname))

    print(
        f"[Finalized v4 Model] {out_dir} | {len(shard_files)} shards | "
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
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]

    norm_sh = os.path.join(out_dir, wm["model.norm.weight"])
    head_sh = os.path.join(out_dir, wm["lm_head.weight"])
    final_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    lm_head_w = None
    with safe_open(norm_sh, framework="pt", device="cpu") as f:
        final_norm.weight.copy_(f.get_tensor("model.norm.weight").to(device))
    with safe_open(head_sh, framework="pt", device="cpu") as f:
        lm_head_w = f.get_tensor("lm_head.weight").to(device=device, dtype=torch.bfloat16)

    results = {}
    for label, h_out in [("SlimMoE_v4_158B", h_s_val), ("Teacher_1.1T", h_t_val)]:
        en_nll, es_nll, tok_en, tok_es = 0.0, 0.0, 0, 0
        for i in range(canary_tokens.shape[0]):
            hi = final_norm(h_out[i : i + 1].to(device=device, dtype=torch.bfloat16)).to(torch.bfloat16)
            logits = F.linear(hi, lm_head_w)[:, :-1, :].float()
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

    del final_norm, lm_head_w
    torch.cuda.empty_cache()
    print("\n=== STEP-0 HELD-OUT CAUSAL CE LOSS (8 EN + 8 ES, FP32) ===", flush=True)
    for k, v in results.items():
        print(f"  {k:<16s} | EN={v['en_ce']:.4f} (PPL {v['en_ppl']:6.1f}) | ES={v['es_ce']:.4f} (PPL {v['es_ppl']:6.1f}) | Comb={v['comb_ce']:.4f} (PPL {v['comb_ppl']:6.1f})")
    d_en = results["SlimMoE_v4_158B"]["en_ce"] - results["Teacher_1.1T"]["en_ce"]
    d_es = results["SlimMoE_v4_158B"]["es_ce"] - results["Teacher_1.1T"]["es_ce"]
    d_cb = results["SlimMoE_v4_158B"]["comb_ce"] - results["Teacher_1.1T"]["comb_ce"]
    print(f"  Delta vs 1.1T    | EN={d_en:+.4f} | ES={d_es:+.4f} | Comb={d_cb:+.4f} (v3 48B was +3.1088!)", flush=True)
    return results


@torch.no_grad()
def extract_and_save_1m_top64_logits(
    kl_tokens: torch.Tensor,  # [2048, 512] int32
    out_dir: str,
    config: ErgoConfig,
    device: torch.device,
) -> dict:
    """
    Stream all 4 completed `L63` KL chunks (`1,048,576` tokens) through `model.norm + lm_head`
    in 256-token chunks -> save permanent `teacher_top64_logits_1M.safetensors` (~411 MB)
    and auto-cleanup temporary `v4_prep/kl_state/` (`16 GiB`) upon 100% verification!
    """
    t0 = time.time()
    print("\n=== EXTRACTING 1,048,576 EXACT 1.1T TEACHER TOP-64 LOGITS + LOGSUMEXP ===", flush=True)
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]

    final_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    with safe_open(os.path.join(out_dir, wm["model.norm.weight"]), framework="pt", device="cpu") as f:
        final_norm.weight.copy_(f.get_tensor("model.norm.weight").to(device))
    with safe_open(os.path.join(out_dir, wm["lm_head.weight"]), framework="pt", device="cpu") as f:
        lm_head_w = f.get_tensor("lm_head.weight").to(device=device, dtype=torch.bfloat16)

    N_seq, S = kl_tokens.shape
    c_seqs = N_seq // N_KL_CHUNKS

    all_idx = torch.empty((N_seq, S, TOP_K_LOGITS), dtype=torch.int32)
    all_val = torch.empty((N_seq, S, TOP_K_LOGITS), dtype=torch.float16)
    all_lse = torch.empty((N_seq, S), dtype=torch.float32)

    total_nll, total_pred_tok = 0.0, 0
    top64_mass_sum, top64_mass_cnt = 0.0, 0
    nan_inf_cnt = 0

    for c in range(N_KL_CHUNKS):
        cp = kl_chunk_path(c)
        ck = torch.load(cp, map_location="cpu", weights_only=True)
        assert int(ck["next_layer"]) == config.num_hidden_layers, f"KL chunk {c} at layer {ck['next_layer']}, expected {config.num_hidden_layers}"
        h_kl = ck["H"]  # [512, 512, 8192] BF16
        del ck
        s_start = c * c_seqs
        tok_c = kl_tokens[s_start : s_start + c_seqs].long()

        # Process 1 sequence = 512 tokens in 2 halves of 256 tokens (`256 x 262144` FP32 = 268 MB VRAM!)
        for local_i in range(c_seqs):
            seq_idx = s_start + local_i
            hi = final_norm(h_kl[local_i : local_i + 1].to(device=device, dtype=torch.bfloat16)).to(torch.bfloat16).squeeze(0)  # [512, 8192]
            lbl = tok_c[local_i, 1:].to(device)  # [511]
            seq_lse_parts, seq_val_parts, seq_idx_parts = [], [], []
            for p0 in range(0, S, 256):
                p1 = min(p0 + 256, S)
                lg = F.linear(hi[p0:p1], lm_head_w).float()  # [256, 262144] FP32
                lse = torch.logsumexp(lg, dim=-1)            # [256] FP32
                vals, idxs = torch.topk(lg, k=TOP_K_LOGITS, dim=-1, largest=True, sorted=True)
                if not (torch.isfinite(lse).all() and torch.isfinite(vals).all()):
                    nan_inf_cnt += 1
                # Accumulate exact Teacher CE on causal positions `0..S-2`
                if p0 < S - 1:
                    eff_end = min(p1, S - 1)
                    lbl_sl = lbl[p0:eff_end]
                    tgt_lg = lg[: eff_end - p0].gather(1, lbl_sl.unsqueeze(1)).squeeze(1)
                    total_nll += float((lse[: eff_end - p0] - tgt_lg).sum().item())
                    total_pred_tok += int(eff_end - p0)
                # Top-64 probability mass coverage
                mass = torch.exp(vals - lse.unsqueeze(-1)).sum(dim=-1)
                top64_mass_sum += float(mass.sum().item())
                top64_mass_cnt += int(mass.numel())

                seq_lse_parts.append(lse.cpu())
                seq_val_parts.append(vals.clamp(-65000.0, 65000.0).to(torch.float16).cpu())
                seq_idx_parts.append(idxs.to(torch.int32).cpu())
                del lg, lse, vals, idxs, mass
            all_lse[seq_idx] = torch.cat(seq_lse_parts, dim=0)
            all_val[seq_idx] = torch.cat(seq_val_parts, dim=0)
            all_idx[seq_idx] = torch.cat(seq_idx_parts, dim=0)
            del hi, lbl
        del h_kl
        gc.collect()
        print(
            f"  [KL Logits Chunk {c}/{N_KL_CHUNKS-1}] done | running 1.1T CE={total_nll/max(total_pred_tok,1):.4f} | "
            f"top64_mass={100.0*top64_mass_sum/max(top64_mass_cnt,1):.2f}% | elapsed={time.time()-t0:.1f}s",
            flush=True,
        )

    del final_norm, lm_head_w
    torch.cuda.empty_cache()

    if nan_inf_cnt > 0:
        raise RuntimeError(f"Aborted KL save: detected {nan_inf_cnt} non-finite batches in teacher logits!")

    atomic_save_safetensors(
        {
            "tokens": kl_tokens.to(torch.int32).contiguous(),
            "top64_idx": all_idx,
            "top64_logits": all_val,
            "logsumexp": all_lse,
        },
        KL_OUT_SAFETENSORS,
    )
    fsize_mb = os.path.getsize(KL_OUT_SAFETENSORS) / 1e6
    teacher_ce = total_nll / max(total_pred_tok, 1)
    top64_cov = 100.0 * top64_mass_sum / max(top64_mass_cnt, 1)

    stats = {
        "file": KL_OUT_SAFETENSORS,
        "size_mb": round(fsize_mb, 2),
        "n_sequences": int(N_seq),
        "seq_len": int(S),
        "total_tokens": int(N_seq * S),
        "top_k": TOP_K_LOGITS,
        "teacher_1_1t_ce_on_1m_corpus": round(teacher_ce, 4),
        "teacher_1_1t_ppl_on_1m_corpus": round(math.exp(teacher_ce), 2),
        "mean_top64_prob_mass_pct": round(top64_cov, 3),
        "nan_inf_batches": nan_inf_cnt,
        "extract_time_s": round(time.time() - t0, 1),
    }
    with open(KL_OUT_STATS_JSON, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(
        f"[Saved Permanent 1M KL Teacher Dataset] {KL_OUT_SAFETENSORS} ({fsize_mb:.1f} MB) | "
        f"1.1T CE={teacher_ce:.4f} (PPL {math.exp(teacher_ce):.2f}) | Top-64 prob mass={top64_cov:.2f}% | 0 NaN/Inf!",
        flush=True,
    )

    # Auto-delete temporary 16 GiB kl_state/ now that permanent safetensors is verified on disk!
    if os.path.exists(KL_STATE_DIR):
        shutil.rmtree(KL_STATE_DIR, ignore_errors=True)
        print(f"  [Cleaned temp kl_state/] Freed ~16 GiB temporary activations.", flush=True)
    return stats


# ======================================================================================
# SMOKE TEST (`meta` + permanent Step0/L00 + isolated L02 `strict=True` + KL parity & ETA)
# ======================================================================================
def run_smoke_test(args, meta_sd: dict, weight_map: dict, config: ErgoConfig, device: torch.device):
    print("\n================ v4 SMOKE TEST (meta + L00 + L02 strict=True + KL parity) ================")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(SMOKE_DIR, exist_ok=True)
    rotary_emb = ErgoRotaryEmbedding(config).to(device)

    calib_tokens = torch.load(CALIB_TOKENS_PATH, map_location="cpu", weights_only=True).long()
    can_d = torch.load(LIVE_CANARY_PATH, map_location="cpu", weights_only=True)
    canary_tokens = can_d["tokens"].long()
    kl_tokens = None if args.no_kl_capture else torch.load(KL_CORPUS_PATH, map_location="cpu", weights_only=True)

    # 1. Permanent Step 0 + L00 (reuses v3 Shard 1 & 2 -> 0 downloads! Prepares resume_state_v4.pt + L00 KL chunks)
    h_cal_1, h_can_1 = prepare_step0_and_layer0(
        calib_tokens, canary_tokens, kl_tokens, weight_map, config, rotary_emb, args.out_dir, device
    )
    atomic_save_torch(
        {"next_layer": 1, "H_student": h_cal_1, "H_s_val": h_can_1, "H_t_val": h_can_1.clone()},
        RESUME_STATE_PATH,
    )
    print(f"  [Saved resume_state_v4.pt] Ready for Layer 1 ({os.path.getsize(RESUME_STATE_PATH)/1e9:.2f} GB)", flush=True)
    del h_cal_1, h_can_1
    gc.collect()

    # 2. Isolated L02 MoE Slim+Ridge (256x512) + strict=True reload into ErgoDecoderLayer + ErgoMxfp4Experts
    t_l2 = time.time()
    torch.cuda.reset_peak_memory_stats(0)
    l2_sh_name = weight_map["layers.2.attention.wqkv.weight"]
    l2_path, is_temp, _ = acquire_shard(l2_sh_name, "SMOKE_L02")
    assert not is_temp, f"Expected cached L02 shard, got temp download {l2_path}"
    c_l2 = torch.load(os.path.join(SCOUT_DIR, "teacher_cache", "canary_L02.pt"), map_location="cpu", weights_only=True)
    x_l2 = c_l2["X_ffn"]  # [128, 512, 8192]
    y_l2 = c_l2["Y_target"]
    x_tr_l2 = x_l2[:112].reshape(-1, config.hidden_size)
    x_va_l2 = x_l2[112:].reshape(-1, config.hidden_size)

    core_l2 = slim_and_ridge_moe_core_v4(
        x_tr_l2, x_va_l2, x_va_l2, l2_path, 2, config, device, d_keep=args.d_keep, lam_rel=args.lam_rel
    )
    dt_l2_57k = time.time() - t_l2

    # Save complete 20-tensor L02 v4 shard and reload into ErgoDecoderLayer + ErgoMxfp4Experts with strict=True!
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
            hf_p + "mlp.experts.up_proj": core_l2["out_up_p"],
            hf_p + "mlp.experts.up_proj_scale": core_l2["out_up_s"],
            hf_p + "mlp.experts.down_proj": core_l2["out_dn_p"],
            hf_p + "mlp.experts.down_proj_scale": core_l2["out_dn_s"],
            hf_p + "mlp.experts.post_expert_norm.weight": core_l2["out_en_f32"],
            hf_p + "mlp.gate.linear.weight": core_l2["gate_linear_f32"],
            hf_p + "mlp.gate.e_score_correction_bias": core_l2["router_bias_f32"],
        }

    smoke_shard = os.path.join(SMOKE_DIR, "smoke_v4_L02.safetensors")
    atomic_save_safetensors(smoke_sd, smoke_shard)
    reloaded = load_file(smoke_shard)
    nan_inf = sum(int((~torch.isfinite(v.float())).sum().item()) for v in reloaded.values())
    assert nan_inf == 0, f"Found {nan_inf} NaN/Inf values in smoke_v4_L02!"

    l2_mod = ErgoDecoderLayer(config, 2).to(dtype=torch.bfloat16)
    l2_mod.mlp.experts = ErgoMxfp4Experts(config.num_experts, config.hidden_size, args.d_keep, config.rms_norm_eps)
    l2_mod.load_state_dict({k.replace(hf_p, ""): v for k, v in reloaded.items()}, strict=True)
    # Forward parity check on reloaded ErgoMxfp4Experts vs in-memory core_l2["y_s_val_stu"]!
    l2_mod.mlp.experts.to(device)
    l2_mod.mlp.gate.to(device)
    x_probe = x_va_l2[:256].to(device=device, dtype=torch.bfloat16)
    _, tw_p, ti_p = l2_mod.mlp.gate(x_probe)
    y_reload = l2_mod.mlp.experts(x_probe, ti_p, tw_p).float().cpu()
    y_ref_stu = core_l2["y_s_val_stu"][:256]
    reload_parity = float((y_reload - y_ref_stu).pow(2).sum().item() / max(y_ref_stu.pow(2).sum().item(), 1e-12))
    assert reload_parity < 1e-4, f"Reloaded ErgoMxfp4Experts parity mismatch: {reload_parity:.2e}"
    del l2_mod, reloaded, smoke_sd, x_probe, y_reload, y_ref_stu
    shutil.rmtree(SMOKE_DIR, ignore_errors=True)

    # 3. Verify 100% intact 1.1T teacher GPU KL helper parity against `canary_L02.pt` `Y_target`
    #    AND benchmark a REAL 262,144-token (1 full KL chunk) routed pass so ETA is measured, not guessed!
    with safe_open(l2_path, framework="pt", device="cpu") as f:
        up_p = f.get_tensor(ff_p + "up_proj")
        up_s = f.get_tensor(ff_p + "up_proj_scale")
        dn_p = f.get_tensor(ff_p + "down_proj")
        dn_s = f.get_tensor(ff_p + "down_proj_scale")
        en_all = f.get_tensor(ff_p + "expert_output_norm.scale").float()
        gk = f.get_tensor(ff_p + "gate_kernel")
        rb = f.get_tensor(ff_p + "router_bias")
    byte_lut = _build_byte_lut(device)
    x_va_gpu = x_va_l2.to(device=device, dtype=torch.bfloat16)
    y_kl_check_gpu = torch.zeros((x_va_l2.shape[0], config.hidden_size), device=device, dtype=torch.float32)
    run_intact_teacher_routed_chunk_gpu(x_va_gpu, y_kl_check_gpu, up_p, up_s, dn_p, dn_s, en_all, gk, rb, config, byte_lut, device)
    y_kl_check = y_kl_check_gpu.cpu()
    del x_va_gpu, y_kl_check_gpu
    y_va_ref = y_l2[112:].reshape(-1, config.hidden_size).float()
    kl_parity = float((y_kl_check - y_va_ref).pow(2).sum().item() / max(y_va_ref.pow(2).sum().item(), 1e-12))
    assert kl_parity < 1e-4, f"Intact 1.1T KL teacher parity failed: {kl_parity:.2e}"

    # Real 262,144-token (1 full KL chunk) GPU timing benchmark using tiled L02 tokens (0 disk writes)
    torch.cuda.synchronize()
    t_kl_262k = time.perf_counter()
    x_262k_gpu = x_l2.reshape(-1, config.hidden_size).to(device=device, dtype=torch.bfloat16).repeat(4, 1)  # [262144, 8192]
    y_262k_gpu = torch.zeros((x_262k_gpu.shape[0], config.hidden_size), device=device, dtype=torch.float32)
    run_intact_teacher_routed_chunk_gpu(x_262k_gpu, y_262k_gpu, up_p, up_s, dn_p, dn_s, en_all, gk, rb, config, byte_lut, device)
    torch.cuda.synchronize()
    dt_kl_262k = time.perf_counter() - t_kl_262k
    del x_262k_gpu, y_262k_gpu, up_p, up_s, dn_p, dn_s, en_all, gk, rb, byte_lut, y_kl_check, y_va_ref, c_l2, x_l2, y_l2
    torch.cuda.empty_cache()

    st = core_l2["stats"]
    est_v4_196k_s = dt_l2_57k * (196608.0 / 57344.0) + 12.0
    est_kl_1m_s = 0.0 if args.no_kl_capture else (dt_kl_262k * 4.0 + 36.0)  # 4 chunks routed + sdpa/shared/disk
    est_layer_s = max(est_v4_196k_s + est_kl_1m_s, 138.0)
    est_total_h = (est_layer_s * 63.0 + 180.0) / 3600.0
    peak_gb = torch.cuda.max_memory_allocated(0) / 1e9

    print(
        f"  [L02 v4 Smoke] PASS! strict=True OK | reload_parity={reload_parity:.2e} | "
        f"1.1T_KL_parity={kl_parity:.2e} | NaN/Inf=0 | local_va_MSE={st['local_va_mse']:.4f} | "
        f"EffRank={st['s_eff_rank']:.1f}/{st['t_eff_rank']:.1f} | dW_p95={st['dw_p95']:.2f} | "
        f"c_e=[{st['ce_min']:.3f},{st['ce_mean']:.3f},{st['ce_max']:.3f}] | fp64_fb={st['n_fp64_fb']} | "
        f"peak_vram={peak_gb:.2f} GB | core_57k={dt_l2_57k:.1f}s | kl_262k_gpu={dt_kl_262k:.1f}s",
        flush=True,
    )
    print(
        f"  [Measured ETA for 63 MoE layers] v4_196k~{est_v4_196k_s:.0f}s + kl_1M~{est_kl_1m_s:.0f}s "
        f"-> ~{est_layer_s:.0f}s/layer -> ~{est_total_h:.2f} hours total!",
        flush=True,
    )
    print("================ v4 SMOKE TEST PASSED 100% ================\n", flush=True)


# ======================================================================================
# MAIN FULL 64-LAYER BUILD + 1M TOP-64 LOGITS PIPELINE
# ======================================================================================
def main():
    parser = argparse.ArgumentParser(description="Build Ergo-158B-SlimMoE-v4 (256x512 MXFP4) + 1M exact 1.1T Top-64 KL logits.")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--d-keep", type=int, default=D_KEEP)
    parser.add_argument("--lam-rel", type=float, default=LAM_REL)
    parser.add_argument("--no-kl-capture", action="store_true", help="Disable piggyback 1M-token exact 1.1T Top-64 logits capture")
    parser.add_argument("--smoke-test", action="store_true", help="Run meta check + permanent L00 + isolated L02 strict=True & KL parity check")
    args = parser.parse_args()

    t_start = time.time()
    meta_sd = verify_full_meta_skeleton(args.d_keep)

    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    props = torch.cuda.get_device_properties(0)
    device = torch.device("cuda:0")
    print(f"GPU: {props.name} ({props.total_memory/1e9:.2f} GB dec / {props.total_memory/(1024**3):.2f} GiB bin)", flush=True)

    weight_map = load_weight_map()
    config = load_v4_ergo_config(args.d_keep)

    if args.smoke_test:
        run_smoke_test(args, meta_sd, weight_map, config, device)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    free_b = shutil.disk_usage(args.out_dir).free
    print(f"[Disk Pre-Flight] Free space: {free_b/1e9:.2f} GB dec ({free_b/(1024**3):.2f} GiB bin)", flush=True)
    if free_b / (1024 ** 3) < 160.0:
        raise RuntimeError(f"Insufficient initial disk space: {free_b/(1024**3):.2f} GiB < 160.0 GiB required for v4 + KL temp state.")

    rotary_emb = ErgoRotaryEmbedding(config).to(device)
    calib_tokens = torch.load(CALIB_TOKENS_PATH, map_location="cpu", weights_only=True).long()
    can_d = torch.load(LIVE_CANARY_PATH, map_location="cpu", weights_only=True)
    canary_tokens = can_d["tokens"].long()
    n_en = int(can_d["n_en"])
    kl_tokens = None if args.no_kl_capture else torch.load(KL_CORPUS_PATH, map_location="cpu", weights_only=True)
    if kl_tokens is not None:
        print(f"[KL Piggyback ENABLED] Corpus: {KL_CORPUS_PATH} | shape={tuple(kl_tokens.shape)} ({kl_tokens.numel():,} tokens, {N_KL_CHUNKS} chunks)", flush=True)

    if os.path.exists(RESUME_STATE_PATH):
        st = torch.load(RESUME_STATE_PATH, map_location="cpu", weights_only=True)
        start_layer = int(st["next_layer"])
        h_student = st["H_student"]
        h_s_val = st["H_s_val"]
        h_t_val = st["H_t_val"]
        print(f"[Resume] Loaded {RESUME_STATE_PATH}: resuming at Layer {start_layer:02d}/63 (H_student={tuple(h_student.shape)})", flush=True)
        del st
    else:
        h_student, h_can_1 = prepare_step0_and_layer0(
            calib_tokens, canary_tokens, kl_tokens, weight_map, config, rotary_emb, args.out_dir, device
        )
        h_s_val = h_can_1
        h_t_val = h_can_1.clone()
        start_layer = 1
        atomic_save_torch({"next_layer": start_layer, "H_student": h_student, "H_s_val": h_s_val, "H_t_val": h_t_val}, RESUME_STATE_PATH)

    csv_exists = os.path.exists(PROGRESS_CSV_PATH) and start_layer > 1
    fieldnames = [
        "layer", "local_va_mse", "global_y_mse", "x_cos_vs_1t", "y_cos_vs_1t",
        "s_eff_rank", "t_eff_rank", "dw_p95", "dw_max", "ce_min", "ce_mean", "ce_max",
        "n_cold_lt32", "n_boost_lt2dk", "n_fp64_fb", "zero_act_tr_pct",
        "peak_vram_gb", "v4_s", "kl_s", "wall_s",
    ]
    csv_file = open(PROGRESS_CSV_PATH, "a" if csv_exists else "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    if not csv_exists:
        writer.writeheader()
        csv_file.flush()

    layer_tasks = [(l, weight_map[f"layers.{l}.attention.wqkv.weight"]) for l in range(start_layer, config.num_hidden_layers)]
    prefetcher = ShardPrefetcher(layer_tasks)
    prefetcher.start()

    layer_wall_times = []
    try:
        for expected_l in range(start_layer, config.num_hidden_layers):
            t_wall = time.time()
            torch.cuda.reset_peak_memory_stats(0)
            l_idx, sh_path, is_temp, tmp_dir = prefetcher.get_next()
            assert l_idx == expected_l, f"Prefetch order mismatch: got {l_idx}, expected {expected_l}"
            try:
                h_student, h_s_val, h_t_val, out_sh, stats = process_moe_layer_full_v4(
                    l_idx, sh_path, h_student, h_s_val, h_t_val, config, rotary_emb, args.out_dir, device,
                    d_keep=args.d_keep, lam_rel=args.lam_rel,
                )
                kl_dt = 0.0
                if kl_tokens is not None:
                    kl_dt = propagate_kl_chunks_intact_teacher(l_idx, sh_path, config, rotary_emb, device)
            finally:
                if is_temp:
                    cleanup_isolated_dir(tmp_dir)

            # Advance resume_state_v4.pt ONLY after BOTH v4 shard AND all 4 KL chunks finished Layer `l_idx`!
            atomic_save_torch(
                {"next_layer": l_idx + 1, "H_student": h_student, "H_s_val": h_s_val, "H_t_val": h_t_val},
                RESUME_STATE_PATH,
            )

            wall_dt = time.time() - t_wall
            stats["kl_s"] = round(kl_dt, 1)
            stats["wall_s"] = round(wall_dt, 1)
            layer_wall_times.append(wall_dt)
            avg_wall = sum(layer_wall_times) / len(layer_wall_times)
            eta_min = ((config.num_hidden_layers - 1 - l_idx) * avg_wall) / 60.0

            writer.writerow({k: round(stats[k], 5) if isinstance(stats[k], float) else stats[k] for k in fieldnames})
            csv_file.flush()
            free_gib = shutil.disk_usage(V4_PREP_DIR).free / (1024 ** 3)
            print(
                f"[L{l_idx:02d}/63] va_MSE={stats['local_va_mse']:.4f} | X_cos={stats['x_cos_vs_1t']:.4f} | "
                f"Y_cos={stats['y_cos_vs_1t']:.4f} | EffRank={stats['s_eff_rank']:.1f}/{stats['t_eff_rank']:.1f} | "
                f"dW_p95={stats['dw_p95']:.2f} | ce={stats['ce_mean']:.3f} | cold={stats['n_cold_lt32']} | "
                f"vram={stats['peak_vram_gb']:.1f}GB | v4={stats['v4_s']:.0f}s kl={kl_dt:.0f}s wall={wall_dt:.0f}s | "
                f"ETA={eta_min:.1f}m | disk={free_gib:.1f}GiB",
                flush=True,
            )
    finally:
        prefetcher.stop()
        csv_file.close()

    # Finalize HF model directory + Step-0 CE Loss + 1M Top-64 Logits extraction!
    finalize_hf_model_dir(args.out_dir, meta_sd, d_keep=args.d_keep)
    ce_res = compute_step0_ce_loss_from_final_h(h_s_val, h_t_val, canary_tokens, n_en, args.out_dir, config, device)
    with open(os.path.join(V4_PREP_DIR, "step0_ce_results_v4.json"), "w", encoding="utf-8") as f:
        json.dump(ce_res, f, indent=2)

    if kl_tokens is not None:
        extract_and_save_1m_top64_logits(kl_tokens, args.out_dir, config, device)

    print(f"\n=== Ergo-158B-SlimMoE-v4 + 1M KL LOGITS COMPLETE in {(time.time()-t_start)/3600:.2f} hours ===", flush=True)


if __name__ == "__main__":
    main()
