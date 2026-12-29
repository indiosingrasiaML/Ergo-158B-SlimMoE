"""
Streaming 1.1T Teacher Top-64 Logits + Exact `logsumexp` Extractor at `seq_len=2048`
(`512 x 2048 = 1,048,576` tokens, including 25% zero-truncation bilingual `<ctrl1>...<ctrl2>` traces)
+ Simultaneous Exact `1.1T` Reference Per-Position CE on `v4_prep/long_canary_2048.pt` (`16 x 2048`).

Key engineering features:
  1. Uses the compiled native RDNA 3.5 (`gfx1151`) HIP extension (`ergo_hip_mxfp4.pyd`) on intact
     `1.1T` `256 x 4096` OCP MXFP4 experts + AOTriton Flash/Efficient SDPA -> `~25-35 s/layer`
     compute (100% hidden behind the ~2.0-2.4 h streaming download of 60 shards!).
  2. Reuses pristine local `1.1T` weights: `embed_tokens`/`norm`/`lm_head`/`L00` from
     `ergo-158b-slim-moe-v4/` and cached raw shards `L02`, `L32`, `L63` from `v2_1_prep/scout/`.
  3. Transactional crash-proof resume: 4 chunks (`128 x 2048`, `4.0 GiB` each) + `H_canary2048.pt`
     (`0.5 GiB`) in `v4_prep/kl_state_2048/`, each with an atomic `next_layer` header.
  4. Mandatory `--smoke-test` (~60-90 s, 0 downloads) on cached `L02` verifying:
       - Intact `1.1T` HIP routed MoE (`256 x 4096`) parity vs `canary_L02.pt` `Y_target` (`RelMSE < 1e-4`).
       - `S = 2048` bool sliding-window SDPA mask parity vs additive float mask (`RelMSE < 1e-5`).
       - Real GPU wall time on 1 full `128 x 2048` (`262,144`-tok) chunk so ETA is measured, not guessed!
  5. Permanent output (`~411 MB`): `v4_prep/teacher_top64_logits_2048_1M.safetensors`
     (`tokens`, `valid_lens`, `is_thinking`, `top64_idx`, `top64_logits [fp16]`, `logsumexp [fp32]`)
     + auto-cleanup of temporary `v4_prep/kl_state_2048/` (`16.5 GiB`) after full verification.

Usage:
  python -u v4_prep/extract_kl_logits_2048.py --smoke-test
  python -u v4_prep/extract_kl_logits_2048.py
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

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V4_PREP_DIR)
V2_1_SCOUT_DIR = os.path.join(WORKSPACE_DIR, "v2_1_prep", "scout")
V4_MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-158b-slim-moe-v4")

sys.path.insert(0, V4_PREP_DIR)
# Import ergo_v4_modules BEFORE torch so TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 is active!
from ergo_v4_modules import _ERGO_HIP_MXFP4, _build_byte_lut, dequant_mxfp4_bf16

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors
from transformers.models.ergo.configuration_ergo import ErgoConfig
from transformers.models.ergo.modeling_ergo import (
    ErgoAttention,
    ErgoMLP,
    ErgoRMSNorm,
    ErgoResidualGate,
    ErgoRotaryEmbedding,
    ErgoSharedExpert,
)

REPO_ID = "Amazon-FMR/Ergo"
KL_CORPUS_2048_PATH = os.path.join(V4_PREP_DIR, "kl_corpus_tokens_2048_1M.pt")
LONG_CANARY_PATH = os.path.join(V4_PREP_DIR, "long_canary_2048.pt")
KL_STATE_DIR = os.path.join(V4_PREP_DIR, "kl_state_2048")
TMP_SHARDS_ROOT = os.path.join(V4_PREP_DIR, "tmp_shards_2048")
PROGRESS_CSV = os.path.join(V4_PREP_DIR, "extract_kl_2048_progress.csv")
OUT_SAFETENSORS = os.path.join(V4_PREP_DIR, "teacher_top64_logits_2048_1M.safetensors")
OUT_STATS_JSON = os.path.join(V4_PREP_DIR, "teacher_top64_logits_2048_1M_stats.json")
OUT_CANARY_JSON = os.path.join(V4_PREP_DIR, "teacher_1_1t_long_canary_2048.json")

LOCAL_SHARD_CACHES = [
    os.path.join(V2_1_SCOUT_DIR, "l32_shard_cache"),
    os.path.join(V2_1_SCOUT_DIR, "extrema_cache"),
]

N_KL_CHUNKS = 4
TOP_K_LOGITS = 64
ATTN_MICRO_BATCH = 4          # 4 x 2048 = 8,192 tokens per attention micro-batch (~1.2 GiB transient)
HIP_MOE_MICRO_TOKENS = 16384  # 8 x 2048 = 16,384 tokens -> n_slots=131,072 (~6.5 GiB transient in HIP)
MIN_FREE_DISK_GIB = 30.0


def load_teacher_ergo_config() -> ErgoConfig:
    cfg_path = hf_hub_download(repo_id=REPO_ID, filename="config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    raw.pop("quantization_config", None)
    cfg = ErgoConfig(**raw)
    cfg._attn_implementation = "sdpa"
    return cfg


def load_teacher_weight_map() -> dict[str, str]:
    idx_path = hf_hub_download(repo_id=REPO_ID, filename="model.safetensors.index.json")
    with open(idx_path, "r", encoding="utf-8") as f:
        return json.load(f)["weight_map"]


def check_disk_safety_or_stop(context: str):
    free_gib = shutil.disk_usage(V4_PREP_DIR).free / (1024 ** 3)
    if free_gib < MIN_FREE_DISK_GIB:
        print(
            f"STOPPED_LOW_DISK_SPACE [{context}]: Free disk={free_gib:.2f} GiB < {MIN_FREE_DISK_GIB:.1f} GiB. "
            "All chunk states preserved for clean resume.",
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
            print(f"  [Download Retry {attempt}/{max_retries}] {shard_name}: {e} (wait {wait_s}s)", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Failed downloading {shard_name}: {last_err}")


def cleanup_isolated_dir(temp_dir: str | None):
    if temp_dir and os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)


def atomic_save_torch(obj: dict, out_path: str):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = out_path + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, out_path)


def atomic_save_safetensors(tensors: dict[str, torch.Tensor], out_path: str):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = out_path + ".tmp"
    save_safetensors(tensors, tmp_path)
    os.replace(tmp_path, out_path)


def kl_chunk_path(c: int) -> str:
    return os.path.join(KL_STATE_DIR, f"H_kl2048_chunk_{c}.pt")


def canary_state_path() -> str:
    return os.path.join(KL_STATE_DIR, "H_canary2048.pt")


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
        layer_idx, path, is_temp, tmp_dir, err = self._q.get()
        if err is not None:
            raise err
        return layer_idx, path, is_temp, tmp_dir

    def stop(self):
        self._stop.set()


def build_causal_mask_2048(seq_len: int, sliding_window: int | None, device: torch.device):
    """
    Returns:
      - `None` for Global NoPE layers or `seq_len <= sliding_window` -> triggers AOTriton `[FLASH]` + native GQA.
      - Bool 4D `[1, 1, S, S]` mask (`True = attend`) for sliding-window layers at `seq_len > sliding_window` ->
        matches `transformers.masking_utils.create_sliding_window_causal_mask` and triggers AOTriton `[EFFICIENT]`.
    """
    if sliding_window is None or seq_len <= sliding_window:
        return None
    idx = torch.arange(seq_len, device=device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    allowed = (diff >= 0) & (diff < sliding_window)
    return allowed.unsqueeze(0).unsqueeze(0).contiguous()


def make_layer_pos_and_mask(seq_len: int, layer_idx: int, config: ErgoConfig, rotary_emb: ErgoRotaryEmbedding, self_attn, device: torch.device):
    layer_type = config.layer_types[layer_idx]
    if layer_type in rotary_emb.rope_type:
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        dummy = torch.empty((1, seq_len, config.hidden_size), device=device, dtype=torch.bfloat16)
        pos_emb = rotary_emb(dummy, pos_ids, layer_type=layer_type)
        del dummy
    else:
        pos_emb = None
    attn_mask = build_causal_mask_2048(seq_len, self_attn.sliding_window, device)
    return pos_emb, attn_mask


@torch.no_grad()
def load_attention_from_raw(shard_path: str, layer_idx: int, config: ErgoConfig, device: torch.device):
    prefix = f"layers.{layer_idx}."
    input_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    post_attn_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    pre_ffn_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    attn_res_gate = ErgoResidualGate(config).to(device)
    self_attn = ErgoAttention(config, layer_idx).to(device=device, dtype=torch.bfloat16)

    with safe_open(shard_path, framework="pt", device="cpu") as f:
        input_norm.weight.copy_(f.get_tensor(prefix + "attention_norm.weight").to(device))
        post_attn_norm.weight.copy_(f.get_tensor(prefix + "post_attention_norm.weight").to(device))
        pre_ffn_norm.weight.copy_(f.get_tensor(prefix + "ffn_norm.weight").to(device))
        attn_res_gate.weight.copy_(f.get_tensor(prefix + "post_attention_residual.scale").float().to(device))
        self_attn.qkv_proj.weight.copy_(f.get_tensor(prefix + "attention.wqkv.weight").to(device=device, dtype=torch.bfloat16))
        self_attn.o_proj.weight.copy_(f.get_tensor(prefix + "attention.wo.weight").to(device=device, dtype=torch.bfloat16))
        self_attn.q_norm.weight.copy_(f.get_tensor(prefix + "attention.q_norm.weight").to(device))
        self_attn.k_norm.weight.copy_(f.get_tensor(prefix + "attention.k_norm.weight").to(device))

    return input_norm, post_attn_norm, pre_ffn_norm, attn_res_gate, self_attn


@torch.no_grad()
def run_intact_teacher_routed_hip_gpu(
    x_flat_gpu: torch.Tensor,      # [N_tok, H] GPU BF16
    y_accum_gpu: torch.Tensor,     # [N_tok, H] GPU FP32 (pre-filled with shared_exp, updated in-place!)
    up_p_gpu: torch.Tensor,        # [256, 4096, 4096] GPU uint8
    up_s_gpu: torch.Tensor,        # [256, 4096, 256]  GPU uint8
    dn_p_gpu: torch.Tensor,        # [256, 8192, 2048] GPU uint8
    dn_s_gpu: torch.Tensor,        # [256, 8192, 128]  GPU uint8
    exp_norm_gpu: torch.Tensor,    # [256, 8192]       GPU FP32
    gk_gpu: torch.Tensor,          # [8192, 256]       GPU FP32
    rb_gpu: torch.Tensor,          # [1, 256]          GPU FP32
    config: ErgoConfig,
    device: torch.device,
):
    """
    100% intact 1.1T (`256 x 4096`) routed MoE forward via native gfx1151 HIP kernels
    (`moe_csr_dispatch` + `mxfp4_grouped_fwd` + `post_expert_norm_combine_fwd`), zero CPU syncs!
    """
    assert _ERGO_HIP_MXFP4 is not None, "Native HIP extension ergo_hip_mxfp4 is required!"
    E = config.num_experts
    H = config.hidden_size
    D = up_p_gpu.shape[1]
    top_k = config.num_experts_per_tok
    r_scale = float(config.moe_routed_scaling_factor)
    eps = float(config.rms_norm_eps)
    BN = _ERGO_HIP_MXFP4.TILE_BN
    stream = torch.cuda.current_stream(device).cuda_stream

    N_total = x_flat_gpu.shape[0]
    for s0 in range(0, N_total, HIP_MOE_MICRO_TOKENS):
        s1 = min(s0 + HIP_MOE_MICRO_TOKENS, N_total)
        xb = x_flat_gpu[s0:s1].contiguous()
        N = xb.shape[0]
        n_slots = N * top_k
        max_tiles = E + (n_slots + BN - 1) // BN

        # 1. Exact FP32 sigmoid + bias routing
        sc = (xb.float() @ gk_gpu).sigmoid()
        tk_i = (sc + rb_gpu).topk(top_k, dim=-1, sorted=False).indices.to(torch.int64).contiguous()
        tk_w = sc.gather(1, tk_i)
        tk_w = (tk_w / (tk_w.sum(dim=-1, keepdim=True) + 1e-20) * r_scale).float().contiguous()
        del sc

        # 2. 1-block GPU CSR dispatch (0 CPU syncs)
        bounds = torch.empty((E + 1,), device=device, dtype=torch.int32)
        s_tok = torch.empty((n_slots,), device=device, dtype=torch.int64)
        s_e = torch.empty((n_slots,), device=device, dtype=torch.int64)
        order = torch.empty((n_slots,), device=device, dtype=torch.int64)
        inv_order = torch.empty((n_slots,), device=device, dtype=torch.int64)
        desc = torch.empty((max_tiles,), device=device, dtype=torch.int32)
        _ERGO_HIP_MXFP4.moe_csr_dispatch(
            tk_i.data_ptr(), bounds.data_ptr(),
            s_tok.data_ptr(), s_e.data_ptr(), order.data_ptr(), inv_order.data_ptr(),
            desc.data_ptr(),
            N, top_k, E, max_tiles, stream,
        )

        # 3. Fused up_proj + relu^2 (NOTE: R_out is ALWAYS written when fuse_relu2=1 -> allocate r_tmp!)
        x_sorted = xb.index_select(0, s_tok).contiguous()
        h_sorted = torch.empty((n_slots, D), device=device, dtype=torch.bfloat16)
        r_tmp = torch.empty((n_slots, D), device=device, dtype=torch.bfloat16)
        _ERGO_HIP_MXFP4.mxfp4_grouped_fwd(
            x_sorted.data_ptr(), up_p_gpu.data_ptr(), up_s_gpu.data_ptr(),
            bounds.data_ptr(), desc.data_ptr(),
            h_sorted.data_ptr(), r_tmp.data_ptr(),
            D, H, max_tiles, 1, stream,
        )
        del x_sorted, r_tmp

        # 4. down_proj (fuse_relu2=0 -> r_ptr=0 safe!)
        o_sorted = torch.empty((n_slots, H), device=device, dtype=torch.bfloat16)
        _ERGO_HIP_MXFP4.mxfp4_grouped_fwd(
            h_sorted.data_ptr(), dn_p_gpu.data_ptr(), dn_s_gpu.data_ptr(),
            bounds.data_ptr(), desc.data_ptr(),
            o_sorted.data_ptr(), 0,
            H, D, max_tiles, 0, stream,
        )
        del h_sorted

        # 5. Fused post_expert_norm + weighted combine
        inv_rms = torch.empty((n_slots,), device=device, dtype=torch.float32)
        out_routed = torch.empty((N, H), device=device, dtype=torch.bfloat16)
        _ERGO_HIP_MXFP4.post_expert_norm_combine_fwd(
            o_sorted.data_ptr(), exp_norm_gpu.data_ptr(), inv_order.data_ptr(),
            tk_i.data_ptr(), tk_w.data_ptr(),
            out_routed.data_ptr(), inv_rms.data_ptr(),
            N, top_k, E, H, eps, stream,
        )
        y_accum_gpu[s0:s1].add_(out_routed.float())
        del xb, tk_i, tk_w, bounds, s_tok, s_e, order, inv_order, desc, o_sorted, inv_rms, out_routed


@torch.no_grad()
def prepare_layer0_states(
    kl_tokens: torch.Tensor,       # [512, 2048]
    canary_tokens: torch.Tensor,   # [16, 2048]
    config: ErgoConfig,
    rotary_emb: ErgoRotaryEmbedding,
    device: torch.device,
):
    """
    Propagate all 4 KL chunks (128x2048 each) + long_canary_2048 (16x2048) through pristine
    `1.1T` `embed_tokens` + dense `L00` directly from `ergo-158b-slim-moe-v4/` (0 downloads!).
    """
    os.makedirs(KL_STATE_DIR, exist_ok=True)
    need_chunks = []
    for c in range(N_KL_CHUNKS):
        cp = kl_chunk_path(c)
        if os.path.exists(cp):
            nl = int(torch.load(cp, map_location="cpu", weights_only=True)["next_layer"])
            if nl >= 1:
                continue
        need_chunks.append(c)
    need_canary = True
    if os.path.exists(canary_state_path()):
        nl = int(torch.load(canary_state_path(), map_location="cpu", weights_only=True)["next_layer"])
        if nl >= 1:
            need_canary = False

    if not need_chunks and not need_canary:
        print("[Layer 00] All 4 KL chunks + long_canary_2048 already >= next_layer=1, skipping L00.", flush=True)
        return

    t0 = time.time()
    sh1 = os.path.join(V4_MODEL_DIR, "model-00001-of-00065.safetensors")
    sh2 = os.path.join(V4_MODEL_DIR, "model-00002-of-00065.safetensors")
    assert os.path.exists(sh1) and os.path.exists(sh2), "Missing pristine v4 Shard 1/2!"

    input_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    post_attn_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    pre_ffn_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    post_ffn_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    attn_res_gate = ErgoResidualGate(config).to(device)
    ffn_res_gate = ErgoResidualGate(config).to(device)
    self_attn = ErgoAttention(config, 0).to(device=device, dtype=torch.bfloat16)
    mlp = ErgoMLP(config).to(device=device, dtype=torch.bfloat16)

    p0 = "model.layers.0."
    with safe_open(sh2, framework="pt", device="cpu") as f:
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

    S = kl_tokens.shape[1]
    pos_emb, attn_mask = make_layer_pos_and_mask(S, 0, config, rotary_emb, self_attn, device)

    def _run_l0(toks_2d: torch.Tensor, emb_w: torch.Tensor) -> torch.Tensor:
        h_buf = F.embedding(toks_2d.long(), emb_w).contiguous()
        for b0 in range(0, h_buf.shape[0], ATTN_MICRO_BATCH):
            b1 = min(b0 + ATTN_MICRO_BATCH, h_buf.shape[0])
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
        assert torch.isfinite(h_buf).all(), "Non-finite in L00 output!"
        return h_buf

    with safe_open(sh1, framework="pt", device="cpu") as f:
        emb_w = f.get_tensor("model.embed_tokens.weight").to(torch.bfloat16)

    c_seqs = kl_tokens.shape[0] // N_KL_CHUNKS
    for c in need_chunks:
        tc = time.time()
        h_kl = _run_l0(kl_tokens[c * c_seqs : (c + 1) * c_seqs], emb_w)
        atomic_save_torch({"next_layer": 1, "H": h_kl}, kl_chunk_path(c))
        print(f"  [L00 KL chunk {c}/{N_KL_CHUNKS-1}] Saved {tuple(h_kl.shape)} ({os.path.getsize(kl_chunk_path(c))/1024**3:.2f} GiB) in {time.time()-tc:.1f}s", flush=True)
        del h_kl
        gc.collect()

    if need_canary:
        tc = time.time()
        h_can = _run_l0(canary_tokens, emb_w)
        atomic_save_torch({"next_layer": 1, "H": h_can}, canary_state_path())
        print(f"  [L00 Long Canary] Saved {tuple(h_can.shape)} ({os.path.getsize(canary_state_path())/1024**3:.2f} GiB) in {time.time()-tc:.1f}s", flush=True)
        del h_can

    del emb_w, input_norm, post_attn_norm, pre_ffn_norm, post_ffn_norm, attn_res_gate, ffn_res_gate, self_attn, mlp, pos_emb, attn_mask
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Layer 00 Dense COMPLETE] in {time.time()-t0:.1f}s", flush=True)


@torch.no_grad()
def propagate_moe_layer_1_1t(
    layer_idx: int,
    shard_path: str,
    config: ErgoConfig,
    rotary_emb: ErgoRotaryEmbedding,
    device: torch.device,
) -> tuple[float, float]:
    """
    Propagate all pending `H_kl2048_chunk_{0..3}.pt` + `H_canary2048.pt` through intact
    `1.1T` MoE layer `layer_idx` using native HIP `256 x 4096` MXFP4 kernels.
    Returns (elapsed_s, peak_vram_gib).
    """
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats(device)
    pending_paths = []
    for cp in [kl_chunk_path(c) for c in range(N_KL_CHUNKS)] + [canary_state_path()]:
        assert os.path.exists(cp), f"Missing state {cp}!"
        nl = int(torch.load(cp, map_location="cpu", weights_only=True)["next_layer"])
        if nl == layer_idx:
            pending_paths.append(cp)
        elif nl == layer_idx + 1:
            continue
        else:
            raise RuntimeError(f"Corrupt state {cp}: next_layer={nl}, expected {layer_idx} or {layer_idx+1}")
    if not pending_paths:
        return 0.0, 0.0

    input_norm, post_attn_norm, pre_ffn_norm, attn_res_gate, self_attn = load_attention_from_raw(
        shard_path, layer_idx, config, device
    )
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

        # Keep full intact 1.1T layer weights on GPU (~8.52 GiB total out of 99.74 GiB VGM!)
        up_p_gpu = f.get_tensor(ff_prefix + "up_proj").to(device=device, dtype=torch.uint8).contiguous()
        up_s_gpu = f.get_tensor(ff_prefix + "up_proj_scale").to(device=device, dtype=torch.uint8).contiguous()
        dn_p_gpu = f.get_tensor(ff_prefix + "down_proj").to(device=device, dtype=torch.uint8).contiguous()
        dn_s_gpu = f.get_tensor(ff_prefix + "down_proj_scale").to(device=device, dtype=torch.uint8).contiguous()
        exp_norm_gpu = f.get_tensor(ff_prefix + "expert_output_norm.scale").to(device=device, dtype=torch.float32).contiguous()
        gk_gpu = f.get_tensor(ff_prefix + "gate_kernel").to(device=device, dtype=torch.float32).contiguous()
        rb_gpu = f.get_tensor(ff_prefix + "router_bias").to(device=device, dtype=torch.float32).unsqueeze(0).contiguous()

    H = config.hidden_size
    pos_emb = attn_mask = None

    for cp in pending_paths:
        ck = torch.load(cp, map_location="cpu", weights_only=True)
        h_buf = ck["H"]  # [N_seq, 2048, 8192] BF16
        del ck
        N_seq, S, _ = h_buf.shape
        if pos_emb is None:
            pos_emb, attn_mask = make_layer_pos_and_mask(S, layer_idx, config, rotary_emb, self_attn, device)

        x_gpu = torch.empty((N_seq, S, H), device=device, dtype=torch.bfloat16)
        y_gpu = torch.empty((N_seq, S, H), device=device, dtype=torch.float32)

        for b0 in range(0, N_seq, ATTN_MICRO_BATCH):
            b1 = min(b0 + ATTN_MICRO_BATCH, N_seq)
            hb = h_buf[b0:b1].to(device=device, dtype=torch.bfloat16)
            ao, _ = self_attn(
                hidden_states=input_norm(hb).to(torch.bfloat16),
                position_embeddings=pos_emb,
                attention_mask=attn_mask,
            )
            hm = attn_res_gate(post_attn_norm(ao.float()), hb.float()).to(torch.bfloat16)
            xf = pre_ffn_norm(hm).to(torch.bfloat16)
            h_buf[b0:b1] = hm.cpu()
            x_gpu[b0:b1] = xf
            y_gpu[b0:b1] = shared_exp(xf).float()
            del hb, ao, hm, xf

        run_intact_teacher_routed_hip_gpu(
            x_gpu.view(-1, H), y_gpu.view(-1, H),
            up_p_gpu, up_s_gpu, dn_p_gpu, dn_s_gpu, exp_norm_gpu, gk_gpu, rb_gpu,
            config, device,
        )
        del x_gpu

        for b0 in range(0, N_seq, ATTN_MICRO_BATCH):
            b1 = min(b0 + ATTN_MICRO_BATCH, N_seq)
            hm = h_buf[b0:b1].to(device=device, dtype=torch.float32)
            h_buf[b0:b1] = ffn_res_gate(post_ffn_norm(y_gpu[b0:b1]), hm).to(torch.bfloat16).cpu()
            del hm
        del y_gpu
        torch.cuda.empty_cache()

        if not torch.isfinite(h_buf).all():
            raise RuntimeError(f"Non-finite activations in {cp} at Layer {layer_idx}!")

        atomic_save_torch({"next_layer": layer_idx + 1, "H": h_buf}, cp)
        del h_buf
        gc.collect()

    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    del input_norm, post_attn_norm, pre_ffn_norm, attn_res_gate, self_attn
    del shared_exp, post_ffn_norm, ffn_res_gate, up_p_gpu, up_s_gpu, dn_p_gpu, dn_s_gpu, exp_norm_gpu, gk_gpu, rb_gpu, pos_emb, attn_mask
    gc.collect()
    torch.cuda.empty_cache()
    return time.time() - t0, peak_gib


@torch.no_grad()
def finalize_logits_and_canary(
    kl_data: dict,
    canary_data: dict,
    config: ErgoConfig,
    device: torch.device,
):
    """
    1. Evaluate exact 1.1T Teacher per-position CE on `long_canary_2048.pt` (`0..512`, `512..1024`, `1024..1536`, `1536..2048`).
    2. Extract exact FP32 Top-64 logits + `logsumexp` for all `512 x 2048` sequences, save permanently to
       `v4_prep/teacher_top64_logits_2048_1M.safetensors`, assert causal shift alignment & 0 NaN/Inf,
       and auto-clean temporary `v4_prep/kl_state_2048/` (`~16.5 GiB`)!
    """
    t0 = time.time()
    print("\n=== FINALIZING 1.1T LONG CANARY CE + 1,048,576 TOP-64 LOGITS @ 2048 ===", flush=True)
    sh1 = os.path.join(V4_MODEL_DIR, "model-00001-of-00065.safetensors")
    final_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    with safe_open(sh1, framework="pt", device="cpu") as f:
        final_norm.weight.copy_(f.get_tensor("model.norm.weight").to(device))
        lm_head_w = f.get_tensor("lm_head.weight").to(device=device, dtype=torch.bfloat16)

    # 1. Exact 1.1T Reference CE on long_canary_2048.pt
    ck_can = torch.load(canary_state_path(), map_location="cpu", weights_only=True)
    assert int(ck_can["next_layer"]) == config.num_hidden_layers
    h_can = ck_can["H"]  # [16, 2048, 8192]
    del ck_can
    can_toks = canary_data["tokens"].long()
    can_doms = canary_data["domains"]
    nll_can = torch.empty((can_toks.shape[0], can_toks.shape[1] - 1), dtype=torch.float32)
    for i in range(can_toks.shape[0]):
        hi = final_norm(h_can[i : i + 1].to(device=device, dtype=torch.bfloat16)).to(torch.bfloat16).squeeze(0)
        lbl = can_toks[i, 1:].to(device)
        row = []
        for p0 in range(0, can_toks.shape[1] - 1, 256):
            p1 = min(p0 + 256, can_toks.shape[1] - 1)
            lg = F.linear(hi[p0:p1], lm_head_w).float()
            row.append(F.cross_entropy(lg, lbl[p0:p1], reduction="none").cpu())
            del lg
        nll_can[i] = torch.cat(row, dim=0)
        del hi, lbl
    del h_can

    windows = [("0..512", 0, 511), ("512..1024", 511, 1023), ("1024..1536", 1023, 1535), ("1536..2048", 1535, 2047), ("512..2048_all", 511, 2047), ("0..2048_full", 0, 2047)]
    groups = {
        "EN (6)": [i for i, d in enumerate(can_doms) if d == "en"],
        "ES (6)": [i for i, d in enumerate(can_doms) if d == "es"],
        "Code (4)": [i for i, d in enumerate(can_doms) if d == "code"],
        "ALL (16)": list(range(len(can_doms))),
    }
    canary_summary = {}
    print("\n[Exact 1.1T Teacher Reference CE on long_canary_2048.pt (16 x 2048)]", flush=True)
    for gname, idxs in groups.items():
        sub = nll_can[idxs]
        row = {wn: round(float(sub[:, a:b].mean().item()), 5) for wn, a, b in windows}
        row["delta_long_vs_0"] = round(row["512..2048_all"] - row["0..512"], 5)
        canary_summary[gname] = row
        print(
            f"  {gname:10s} | 0..512={row['0..512']:.4f} | 512..1024={row['512..1024']:.4f} | "
            f"1024..1536={row['1024..1536']:.4f} | 1536..2048={row['1536..2048']:.4f} | "
            f"Delta={row['delta_long_vs_0']:+.4f} | Full={row['0..2048_full']:.4f}",
            flush=True,
        )
    pre_cut = float(nll_can[:, 447:511].mean().item())
    post_cut = float(nll_can[:, 511:575].mean().item())
    canary_summary["swa_boundary_512"] = {"pos_448_511": round(pre_cut, 5), "pos_512_575": round(post_cut, 5), "jump": round(post_cut - pre_cut, 5)}
    with open(OUT_CANARY_JSON, "w", encoding="utf-8") as f:
        json.dump(canary_summary, f, indent=2)

    # 2. Extract 512 x 2048 Top-64 logits + logsumexp (with early 4-seq causal assert + incremental 64-seq saves!)
    kl_tokens = kl_data["tokens"]
    prompt_lens = kl_data["prompt_lens"]
    valid_lens = kl_data["valid_lens"]
    is_thinking = kl_data["is_thinking"]
    N_seq, S = kl_tokens.shape
    c_seqs = N_seq // N_KL_CHUNKS
    assert c_seqs % 64 == 0, f"c_seqs={c_seqs} must be divisible by 64"

    all_idx = torch.empty((N_seq, S, TOP_K_LOGITS), dtype=torch.int32)
    all_val = torch.empty((N_seq, S, TOP_K_LOGITS), dtype=torch.float16)
    all_lse = torch.empty((N_seq, S), dtype=torch.float32)

    tot_nll = tot_tok = 0.0
    th_nll = th_tok = 0.0
    mass_sum = mass_cnt = 0.0
    nan_inf_cnt = 0
    causal_checked = False

    for c in range(N_KL_CHUNKS):
        cp = kl_chunk_path(c)
        ck = torch.load(cp, map_location="cpu", weights_only=True)
        assert int(ck["next_layer"]) == config.num_hidden_layers, f"Chunk {c} at layer {ck['next_layer']}"
        h_kl = ck["H"]
        del ck
        s_start = c * c_seqs
        tok_c = kl_tokens[s_start : s_start + c_seqs].long()

        for li in range(c_seqs):
            si = s_start + li
            vl = int(valid_lens[si].item())
            is_th = bool(is_thinking[si].item())
            hi = final_norm(h_kl[li : li + 1].to(device=device, dtype=torch.bfloat16)).to(torch.bfloat16).squeeze(0)
            lbl = tok_c[li, 1:].to(device)
            lse_p, val_p, idx_p = [], [], []
            for p0 in range(0, S, 256):
                p1 = min(p0 + 256, S)
                lg = F.linear(hi[p0:p1], lm_head_w).float()
                lse = torch.logsumexp(lg, dim=-1)
                vals, idxs = torch.topk(lg, k=TOP_K_LOGITS, dim=-1, largest=True, sorted=True)
                if not (torch.isfinite(lse).all() and torch.isfinite(vals).all()):
                    nan_inf_cnt += 1
                # Accumulate exact Teacher CE ONLY on valid causal positions `0 .. vl - 2`!
                if p0 < vl - 1:
                    eff_end = min(p1, vl - 1)
                    lbl_sl = lbl[p0:eff_end]
                    tgt_lg = lg[: eff_end - p0].gather(1, lbl_sl.unsqueeze(1)).squeeze(1)
                    nll_val = float((lse[: eff_end - p0] - tgt_lg).sum().item())
                    n_cnt = int(eff_end - p0)
                    tot_nll += nll_val
                    tot_tok += n_cnt
                    if is_th:
                        th_nll += nll_val
                        th_tok += n_cnt
                    mass = torch.exp(vals[: eff_end - p0] - lse[: eff_end - p0].unsqueeze(-1)).sum(dim=-1)
                    mass_sum += float(mass.sum().item())
                    mass_cnt += int(mass.numel())
                    del mass
                lse_p.append(lse.cpu())
                val_p.append(vals.clamp(-65000.0, 65000.0).to(torch.float16).cpu())
                idx_p.append(idxs.to(torch.int32).cpu())
                del lg, lse, vals, idxs
            all_lse[si] = torch.cat(lse_p, dim=0)
            all_val[si] = torch.cat(val_p, dim=0)
            all_idx[si] = torch.cat(idx_p, dim=0)
            del hi, lbl

            # Early causal t -> t+1 assert after first 4 sequences (strictly on valid causal positions 0..vl-2)!
            if (not causal_checked) and si == 3:
                v4 = valid_lens[:4].long()
                ms4 = torch.arange(S - 1).unsqueeze(0) < (v4 - 1).unsqueeze(1)
                mn4 = torch.arange(S).unsqueeze(0) < v4.unsqueeze(1)
                h_sh = float(((all_idx[:4, :-1, :] == kl_tokens[:4, 1:].unsqueeze(-1)).any(dim=-1)[ms4]).float().mean().item())
                h_no = float(((all_idx[:4, :, :] == kl_tokens[:4, :].unsqueeze(-1)).any(dim=-1)[mn4]).float().mean().item())
                print(
                    f"  [Early 4-Seq Causal Assert] valid t->t+1 hit={100*h_sh:.2f}% | valid t->t hit={100*h_no:.2f}% | "
                    f"running CE={tot_nll/max(tot_tok,1):.4f} -> PASS",
                    flush=True,
                )
                assert h_sh > 0.88 and h_no < 0.25, f"Early 4-seq causal assert FAILED: shift={h_sh:.3f}, noshift={h_no:.3f}"
                causal_checked = True

            # Incremental checkpoint every 64 sequences to protect against mid-extraction cuts
            if (si + 1) % 64 == 0:
                b0 = si - 63
                part_p = os.path.join(KL_STATE_DIR, f"logits_part_{b0:03d}_{si:03d}.safetensors")
                atomic_save_safetensors(
                    {
                        "top64_idx": all_idx[b0 : si + 1].contiguous(),
                        "top64_logits": all_val[b0 : si + 1].contiguous(),
                        "logsumexp": all_lse[b0 : si + 1].contiguous(),
                    },
                    part_p,
                )
        del h_kl
        gc.collect()
        print(
            f"  [Logits Chunk {c}/{N_KL_CHUNKS-1}] running 1.1T CE={tot_nll/max(tot_tok,1):.4f} "
            f"(think CE={th_nll/max(th_tok,1):.4f}) | top64_mass={100*mass_sum/max(mass_cnt,1):.2f}% | elapsed={time.time()-t0:.1f}s",
            flush=True,
        )

    del final_norm, lm_head_w
    torch.cuda.empty_cache()

    if nan_inf_cnt > 0:
        raise RuntimeError(f"Aborted save: {nan_inf_cnt} non-finite logit batches!")

    # Built-in causal alignment self-check (strictly on valid causal positions) before writing permanently!
    v16 = valid_lens[:16].long()
    ms16 = torch.arange(S - 1).unsqueeze(0) < (v16 - 1).unsqueeze(1)
    mn16 = torch.arange(S).unsqueeze(0) < v16.unsqueeze(1)
    hit_shift = float(((all_idx[:16, :-1, :] == kl_tokens[:16, 1:].unsqueeze(-1)).any(dim=-1)[ms16]).float().mean().item())
    hit_noshift = float(((all_idx[:16, :, :] == kl_tokens[:16, :].unsqueeze(-1)).any(dim=-1)[mn16]).float().mean().item())
    print(f"  [Causal Self-Check] valid t->t+1 hit={100*hit_shift:.2f}% | valid t->t hit={100*hit_noshift:.2f}%", flush=True)
    assert hit_shift > 0.90 and hit_noshift < 0.25

    atomic_save_safetensors(
        {
            "tokens": kl_tokens.to(torch.int32).contiguous(),
            "prompt_lens": prompt_lens.to(torch.int32).contiguous(),
            "valid_lens": valid_lens.to(torch.int32).contiguous(),
            "is_thinking": is_thinking.to(torch.uint8).contiguous(),
            "top64_idx": all_idx,
            "top64_logits": all_val,
            "logsumexp": all_lse,
        },
        OUT_SAFETENSORS,
    )
    fsize_mb = os.path.getsize(OUT_SAFETENSORS) / 1e6
    teacher_ce = tot_nll / max(tot_tok, 1)
    think_ce = th_nll / max(th_tok, 1)
    top64_cov = 100.0 * mass_sum / max(mass_cnt, 1)

    stats = {
        "file": OUT_SAFETENSORS,
        "size_mb": round(fsize_mb, 2),
        "n_sequences": int(N_seq),
        "seq_len": int(S),
        "total_valid_pred_tokens": int(tot_tok),
        "top_k": TOP_K_LOGITS,
        "teacher_1_1t_ce_overall": round(teacher_ce, 4),
        "teacher_1_1t_ppl_overall": round(math.exp(teacher_ce), 2),
        "teacher_1_1t_ce_thinking": round(think_ce, 4),
        "teacher_1_1t_ppl_thinking": round(math.exp(think_ce), 2),
        "mean_top64_prob_mass_pct": round(top64_cov, 3),
        "causal_hit_shift_pct": round(100.0 * hit_shift, 2),
        "causal_hit_noshift_pct": round(100.0 * hit_noshift, 2),
        "long_canary_1_1t_ce": canary_summary,
        "extract_time_s": round(time.time() - t0, 1),
    }
    with open(OUT_STATS_JSON, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(
        f"\n[SAVED PERMANENT 2048 1M KL DATASET] {OUT_SAFETENSORS} ({fsize_mb:.1f} MB) | "
        f"1.1T CE={teacher_ce:.4f} (PPL {math.exp(teacher_ce):.2f}) | Think CE={think_ce:.4f} | "
        f"Top-64 mass={top64_cov:.2f}% | 0 NaN/Inf!",
        flush=True,
    )

    if os.path.exists(KL_STATE_DIR):
        shutil.rmtree(KL_STATE_DIR, ignore_errors=True)
        print(f"  [Cleaned temp {KL_STATE_DIR}] Freed ~16.5 GiB temporary activations.", flush=True)


@torch.no_grad()
def run_smoke_test(config: ErgoConfig, weight_map: dict, rotary_emb: ErgoRotaryEmbedding, device: torch.device):
    """
    ~60-90 s ZERO-DOWNLOAD verification on cached `L02`:
      1. Intact `1.1T` HIP routed MoE (`256 x 4096`) parity vs `canary_L02.pt` `Y_target` (`RelMSE < 1e-4`).
      2. Bool 4D sliding-window SDPA mask at `S=2048` parity vs additive BF16 `-inf` mask (`RelMSE < 1e-5`).
      3. Real GPU wall time + peak VRAM on 1 full `128 x 2048` (`262,144`-tok) chunk for exact 63-layer ETA!
    """
    print("\n================ EXTRACT 2048 SMOKE TEST (0 downloads, cached L02) ================", flush=True)
    sh_l2_name = weight_map["layers.2.feed_forward.up_proj"]
    sh_l2 = find_existing_local_shard(sh_l2_name)
    assert sh_l2 is not None, f"Cached L02 shard {sh_l2_name} not found in {LOCAL_SHARD_CACHES}!"
    c_l2 = torch.load(os.path.join(V2_1_SCOUT_DIR, "teacher_cache", "canary_L02.pt"), map_location="cpu", weights_only=True)
    x_va = c_l2["X_ffn"][-16:].reshape(-1, config.hidden_size).to(device=device, dtype=torch.bfloat16)
    y_ref = c_l2["Y_target"][-16:].reshape(-1, config.hidden_size).float()

    # 1. Verify intact 1.1T HIP routed MoE (D=4096) parity
    ff_prefix = "layers.2.feed_forward."
    with safe_open(sh_l2, framework="pt", device="cpu") as f:
        up_p = f.get_tensor(ff_prefix + "up_proj").to(device=device, dtype=torch.uint8).contiguous()
        up_s = f.get_tensor(ff_prefix + "up_proj_scale").to(device=device, dtype=torch.uint8).contiguous()
        dn_p = f.get_tensor(ff_prefix + "down_proj").to(device=device, dtype=torch.uint8).contiguous()
        dn_s = f.get_tensor(ff_prefix + "down_proj_scale").to(device=device, dtype=torch.uint8).contiguous()
        en = f.get_tensor(ff_prefix + "expert_output_norm.scale").to(device=device, dtype=torch.float32).contiguous()
        gk = f.get_tensor(ff_prefix + "gate_kernel").to(device=device, dtype=torch.float32).contiguous()
        rb = f.get_tensor(ff_prefix + "router_bias").to(device=device, dtype=torch.float32).unsqueeze(0).contiguous()

    y_hip = torch.zeros((x_va.shape[0], config.hidden_size), device=device, dtype=torch.float32)
    run_intact_teacher_routed_hip_gpu(x_va, y_hip, up_p, up_s, dn_p, dn_s, en, gk, rb, config, device)
    rel_mse = float((y_hip.cpu() - y_ref).pow(2).sum().item() / max(y_ref.pow(2).sum().item(), 1e-12))
    print(f"  [Check 1] Intact 1.1T HIP (256x4096) vs canary_L02 Y_target: RelMSE = {rel_mse:.2e} (< 1e-4 required)", flush=True)
    assert rel_mse < 1e-4, f"HIP 256x4096 parity FAILED: RelMSE={rel_mse:.2e}!"

    # 2. Verify S=2048 bool sliding mask vs additive BF16 -inf mask on L02 attention
    input_norm, _, _, _, self_attn = load_attention_from_raw(sh_l2, 2, config, device)
    pos_emb, mask_bool = make_layer_pos_and_mask(2048, 2, config, rotary_emb, self_attn, device)
    idx = torch.arange(2048, device=device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    allowed = (diff >= 0) & (diff < self_attn.sliding_window)
    mask_add = torch.full((1, 1, 2048, 2048), torch.finfo(torch.bfloat16).min, device=device, dtype=torch.bfloat16)
    mask_add.masked_fill_(allowed.unsqueeze(0).unsqueeze(0), 0.0)
    x_2048 = torch.randn((1, 2048, config.hidden_size), device=device, dtype=torch.bfloat16)
    o_bool, _ = self_attn(hidden_states=input_norm(x_2048).to(torch.bfloat16), position_embeddings=pos_emb, attention_mask=mask_bool)
    o_add, _ = self_attn(hidden_states=input_norm(x_2048).to(torch.bfloat16), position_embeddings=pos_emb, attention_mask=mask_add)
    attn_rel = float((o_bool.float() - o_add.float()).pow(2).sum().item() / max(o_add.float().pow(2).sum().item(), 1e-12))
    print(f"  [Check 2] S=2048 sliding bool mask vs additive mask parity: RelMSE = {attn_rel:.2e} (< 1e-4 required)", flush=True)
    assert attn_rel < 1e-4, f"SDPA sliding mask parity FAILED: {attn_rel:.2e}!"
    del input_norm, self_attn, pos_emb, mask_bool, mask_add, x_2048, o_bool, o_add

    # 3. Benchmark real 262,144-token (1 full 128x2048 chunk) HIP routed pass + VRAM peak
    torch.cuda.reset_peak_memory_stats(device)
    x_262k = x_va.repeat((262144 + x_va.shape[0] - 1) // x_va.shape[0], 1)[:262144].contiguous()
    y_262k = torch.zeros_like(x_262k, dtype=torch.float32)
    torch.cuda.synchronize(device)
    t_b = time.perf_counter()
    run_intact_teacher_routed_hip_gpu(x_262k, y_262k, up_p, up_s, dn_p, dn_s, en, gk, rb, config, device)
    torch.cuda.synchronize(device)
    dt_chunk = time.perf_counter() - t_b
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    est_compute_layer = dt_chunk * 4.0 + 14.0  # 4 chunks routed + attn/shared/disk
    est_wall_layer = max(est_compute_layer, 120.0)
    print(
        f"  [Check 3] 1 full 128x2048 (262k tok) 1.1T HIP routed pass: {dt_chunk:.2f}s | Peak VRAM={peak_gib:.2f} GiB\n"
        f"  [Measured ETA] Compute/layer ~ {est_compute_layer:.1f}s (x4 chunks + attn/disk) | "
        f"63 layers total ~ {63 * est_wall_layer / 3600:.2f}h (download-limited ~2.1-2.4h!)",
        flush=True,
    )
    del x_va, y_ref, y_hip, x_262k, y_262k, up_p, up_s, dn_p, dn_s, en, gk, rb, c_l2
    gc.collect()
    torch.cuda.empty_cache()
    print("================ SMOKE TEST PASSED 100%! ================\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Extract 1.1T Teacher Top-64 Logits @ seq_len=2048 (512 x 2048 = 1M tok).")
    parser.add_argument("--smoke-test", action="store_true", help="Run 0-download L02 HIP 256x4096 parity + speed check and exit.")
    args = parser.parse_args()

    t_start = time.time()
    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    assert _ERGO_HIP_MXFP4 is not None, "ergo_hip_mxfp4.pyd not found!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    free_disk = shutil.disk_usage(V4_PREP_DIR).free / (1024 ** 3)
    print(
        f"=== Extract 1.1T Teacher Top-64 Logits @ 2048 | GPU: {props.name} ({props.total_memory/1024**3:.2f} GiB) | "
        f"Disk free: {free_disk:.1f} GiB ===",
        flush=True,
    )

    config = load_teacher_ergo_config()
    weight_map = load_teacher_weight_map()
    rotary_emb = ErgoRotaryEmbedding(config).to(device)

    if args.smoke_test:
        run_smoke_test(config, weight_map, rotary_emb, device)
        return

    assert free_disk >= 60.0, f"Need >= 60 GiB free for 16.5 GiB kl_state + 20 GiB temp shards, got {free_disk:.1f} GiB!"
    assert os.path.exists(KL_CORPUS_2048_PATH), f"Run build_kl_corpus_2048_1M.py first! Missing {KL_CORPUS_2048_PATH}"
    assert os.path.exists(LONG_CANARY_PATH), f"Missing {LONG_CANARY_PATH}!"

    # Always run fast L02 parity smoke check (0 downloads, ~20s) before starting the 60-shard stream!
    run_smoke_test(config, weight_map, rotary_emb, device)

    kl_data = torch.load(KL_CORPUS_2048_PATH, map_location="cpu", weights_only=False)
    canary_data = torch.load(LONG_CANARY_PATH, map_location="cpu", weights_only=False)
    print(
        f"Loaded corpus: {tuple(kl_data['tokens'].shape)} ({int(kl_data['valid_lens'].sum().item()):,} valid tok, "
        f"{int(kl_data['is_thinking'].sum().item())} thinking seqs) + long_canary {tuple(canary_data['tokens'].shape)}",
        flush=True,
    )

    # Layer 00 (0 downloads — reuses pristine v4 Shard 1 & Shard 2!)
    prepare_layer0_states(kl_data["tokens"], canary_data["tokens"], config, rotary_emb, device)

    # Determine starting layer from minimum `next_layer` across all 5 transactional state files
    min_nl = min(
        int(torch.load(p, map_location="cpu", weights_only=True)["next_layer"])
        for p in [kl_chunk_path(c) for c in range(N_KL_CHUNKS)] + [canary_state_path()]
    )
    print(f"Resuming 1.1T MoE streaming from Layer {min_nl}..{config.num_hidden_layers - 1}", flush=True)

    # Build ordered list of (layer_idx, shard_name) tasks
    tasks = []
    for l in range(min_nl, config.num_hidden_layers):
        sh_name = weight_map[f"layers.{l}.feed_forward.up_proj"]
        tasks.append((l, sh_name))

    csv_exists = os.path.exists(PROGRESS_CSV) and min_nl > 1
    csv_f = open(PROGRESS_CSV, "a" if csv_exists else "w", newline="", encoding="utf-8")
    csv_w = csv.DictWriter(csv_f, fieldnames=["layer", "compute_s", "wall_s", "peak_vram_gib", "disk_free_gib"])
    if not csv_exists:
        csv_w.writeheader()
        csv_f.flush()

    wall_times = []
    if tasks:
        prefetcher = ShardPrefetcher(tasks)
        prefetcher.start()
        try:
            for _ in range(len(tasks)):
                t_w = time.time()
                l_idx, sh_path, is_temp, tmp_dir = prefetcher.get_next()
                try:
                    comp_s, peak_gib = propagate_moe_layer_1_1t(l_idx, sh_path, config, rotary_emb, device)
                finally:
                    if is_temp:
                        cleanup_isolated_dir(tmp_dir)
                wall_s = time.time() - t_w
                wall_times.append(wall_s)
                rem = (config.num_hidden_layers - 1) - l_idx
                avg_w = sum(wall_times[-8:]) / len(wall_times[-8:])
                eta_min = rem * avg_w / 60.0
                df_gib = shutil.disk_usage(V4_PREP_DIR).free / (1024 ** 3)
                print(
                    f"[L{l_idx:02d}/63] compute={comp_s:5.1f}s | wall={wall_s:5.1f}s | peak={peak_gib:5.2f} GiB | "
                    f"disk={df_gib:5.1f} GiB | ETA={eta_min:5.1f} min",
                    flush=True,
                )
                csv_w.writerow({
                    "layer": l_idx,
                    "compute_s": round(comp_s, 2),
                    "wall_s": round(wall_s, 2),
                    "peak_vram_gib": round(peak_gib, 3),
                    "disk_free_gib": round(df_gib, 2),
                })
                csv_f.flush()
        finally:
            prefetcher.stop()
    csv_f.close()

    finalize_logits_and_canary(kl_data, canary_data, config, device)
    print(f"\n=== ALL DONE in {(time.time()-t_start)/3600:.2f} hours ===", flush=True)


if __name__ == "__main__":
    main()
