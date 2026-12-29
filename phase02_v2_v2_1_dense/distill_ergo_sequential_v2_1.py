"""
Sequential Data-Driven Layer-Wise Distillation v2.1 for Amazon-FMR/Ergo (1.1T MXFP4 -> Dense).

Fixes & upgrades in v2.1:
1. EXPLICIT weight orientations matching official `transformers.conversion_mapping` for `ergo`:
   - `shared_up_proj` and `shared_down_proj` are explicitly transposed (`.T.contiguous()`)
     because Amazon-FMR/Ergo stores these square (8192x8192) matrices as (in, out).
   - No `align_linear_weight` shape heuristic; every other projection asserts exact shape.
2. Anti-collapse diagnostics logged per layer to `v2_1_prep/v2_1_progress.csv`:
   - `h_rms`: RMS norm of propagated `H_next`.
   - `h_eff_rank`: Effective rank (`exp(entropy(sv^2))`) of `H_next` on a 512-token sample.
   - `avg_active_experts`: Mean unique routed experts active per 2048-token chunk (out of 256).
3. Mandatory 22.0 GiB disk safety brake (`STOPPED_LOW_DISK_SPACE`), atomic `H_current.pt`,
   isolated `v2_1_prep/tmp_shards/` cleanup after each shard, and full resumability.
"""

import argparse
import csv
import gc
import json
import math
import os
import shutil
import sys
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
    ErgoMLP,
    ErgoResidualGate,
    ErgoRMSNorm,
    ErgoRotaryEmbedding,
    ErgoSharedExpert,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
META_DIR = os.path.join(SCRIPT_DIR, "ergo_meta")
CKPT_DIR = os.path.join(SCRIPT_DIR, "checkpoints")
TMP_SHARDS_DIR = os.path.join(SCRIPT_DIR, "tmp_shards")
CALIB_TOKENS_PATH = os.path.join(SCRIPT_DIR, "calib_tokens.pt")
H_CURRENT_PATH = os.path.join(CKPT_DIR, "H_current.pt")
PROGRESS_CSV_PATH = os.path.join(SCRIPT_DIR, "v2_1_progress.csv")

REPO_ID = "Amazon-FMR/Ergo"
MIN_FREE_DISK_GB = 22.0
STUDENT_INTER_DIM = 24576
ATTN_MICRO_BATCH = 8
MOE_TOKEN_CHUNK = 2048
TRAIN_BATCH_TOKENS = 2048
TRAIN_EPOCHS = 4
TRAIN_LR = 1e-3
TRAIN_WEIGHT_DECAY = 0.01

FP4_E2M1_VALS = [
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
   -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def cleanup_tmp_shards():
    if os.path.exists(TMP_SHARDS_DIR):
        shutil.rmtree(TMP_SHARDS_DIR, ignore_errors=True)
    os.makedirs(TMP_SHARDS_DIR, exist_ok=True)


def check_disk_safety_or_stop(context: str):
    """Mandatory 22 GiB disk safety brake before downloading any shard."""
    free_gb = shutil.disk_usage(SCRIPT_DIR).free / (1024 ** 3)
    if free_gb < MIN_FREE_DISK_GB:
        cleanup_tmp_shards()
        print(
            f"STOPPED_LOW_DISK_SPACE [{context}]: Free disk space is {free_gb:.2f} GiB "
            f"(< {MIN_FREE_DISK_GB:.1f} GiB safety threshold). "
            f"Preserving H_current.pt and all completed student_layer_*.safetensors.",
            flush=True,
        )
        sys.exit(0)
    print(f"  [Disk OK | {context}] Free space: {free_gb:.2f} GiB (>= {MIN_FREE_DISK_GB:.1f} GiB)", flush=True)


def download_shard_isolated(filename: str) -> str:
    check_disk_safety_or_stop(f"before {filename}")
    os.makedirs(TMP_SHARDS_DIR, exist_ok=True)
    cache_subdir = os.path.join(TMP_SHARDS_DIR, "_hf_cache")
    return hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        local_dir=TMP_SHARDS_DIR,
        cache_dir=cache_subdir,
    )


def load_weight_map() -> dict:
    with open(os.path.join(META_DIR, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
        return json.load(f)["weight_map"]


def load_ergo_config() -> ErgoConfig:
    with open(os.path.join(META_DIR, "config.json"), "r", encoding="utf-8") as f:
        raw = json.load(f)
    raw.pop("quantization_config", None)
    return ErgoConfig(**raw)


def assert_shape(t: torch.Tensor, expected: tuple[int, ...], name: str) -> torch.Tensor:
    if tuple(t.shape) != tuple(expected):
        raise ValueError(f"Tensor {name} shape mismatch: got {tuple(t.shape)}, expected {tuple(expected)}")
    return t


@torch.no_grad()
def compute_h_health(h_cpu_bf16: torch.Tensor) -> tuple[float, float]:
    """Compute RMS norm and effective rank (exp(entropy(sv^2))) of a 512-token slice of H."""
    flat = h_cpu_bf16.view(-1, h_cpu_bf16.shape[-1])
    step = max(1, flat.shape[0] // 512)
    sample = flat[::step][:512].float()
    h_rms = float(sample.pow(2).mean().sqrt().item())
    # Center tokens before SVD to measure representational diversity (collapse -> eff_rank ~ 1)
    centered = sample - sample.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(centered)
    p = sv.pow(2)
    p = p / (p.sum() + 1e-12)
    entropy = -(p * (p + 1e-12).log()).sum().item()
    eff_rank = float(math.exp(entropy))
    return h_rms, eff_rank


@torch.no_grad()
def dequantize_mxfp4_to_bf16_or_fp8(
    packed_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    device: torch.device,
    out_dtype: torch.dtype = torch.float8_e4m3fn,
    chunk_size: int = 32,
) -> torch.Tensor:
    lut = torch.tensor(FP4_E2M1_VALS, dtype=torch.bfloat16, device=device)
    E, Out, HalfIn = packed_u8.shape
    In = HalfIn * 2
    out_tensor = torch.empty((E, Out, In), dtype=out_dtype, device=device)

    for start in range(0, E, chunk_size):
        end = min(start + chunk_size, E)
        p_chunk = packed_u8[start:end].to(device)
        s_chunk = scale_u8[start:end].to(device)

        low = (p_chunk & 0x0F).to(torch.int32)
        high = ((p_chunk >> 4) & 0x0F).to(torch.int32)

        exp_scales = torch.ldexp(
            torch.ones_like(s_chunk, dtype=torch.bfloat16),
            s_chunk.to(torch.int32) - 127,
        ).repeat_interleave(32, dim=-1)

        even = lut[low] * exp_scales[:, :, 0::2]
        odd = lut[high] * exp_scales[:, :, 1::2]
        if out_dtype == torch.float8_e4m3fn:
            even = even.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            odd = odd.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        else:
            even = even.to(out_dtype)
            odd = odd.to(out_dtype)

        out_tensor[start:end, :, 0::2] = even
        out_tensor[start:end, :, 1::2] = odd
        del p_chunk, s_chunk, low, high, exp_scales, even, odd

    torch.cuda.empty_cache()
    return out_tensor


class RoutedDenseStudent(nn.Module):
    def __init__(self, hidden_size: int = 8192, inter_dim: int = STUDENT_INTER_DIM, act_name: str = "relu2"):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, inter_dim, bias=False)
        self.down_proj = nn.Linear(inter_dim, hidden_size, bias=False)
        self.out_norm = nn.Parameter(torch.ones(hidden_size))
        self.act_name = act_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.up_proj(x)
        if self.act_name == "relu2":
            h = F.relu(h).pow(2)
        else:
            h = F.silu(h)
        return self.down_proj(h) * self.out_norm.to(x.dtype)


def save_h_state(h_cpu_bf16: torch.Tensor, next_layer: int):
    os.makedirs(CKPT_DIR, exist_ok=True)
    tmp_path = H_CURRENT_PATH + ".tmp"
    torch.save({"next_layer": next_layer, "H": h_cpu_bf16.cpu().to(torch.bfloat16)}, tmp_path)
    os.replace(tmp_path, H_CURRENT_PATH)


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
def run_attention_sublayer(
    h_in_cpu: torch.Tensor,
    shard_path: str,
    layer_idx: int,
    config: ErgoConfig,
    rotary_emb: ErgoRotaryEmbedding,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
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

        # Official conversion_mapping: wqkv and wo are WeightRenaming (NO transpose)
        wqkv = assert_shape(f.get_tensor(prefix + "attention.wqkv.weight"), self_attn.qkv_proj.weight.shape, "wqkv")
        wo = assert_shape(f.get_tensor(prefix + "attention.wo.weight"), self_attn.o_proj.weight.shape, "wo")
        self_attn.qkv_proj.weight.copy_(wqkv.to(device=device, dtype=torch.bfloat16))
        self_attn.o_proj.weight.copy_(wo.to(device=device, dtype=torch.bfloat16))
        self_attn.q_norm.weight.copy_(f.get_tensor(prefix + "attention.q_norm.weight").to(device))
        self_attn.k_norm.weight.copy_(f.get_tensor(prefix + "attention.k_norm.weight").to(device))

    N, S, H = h_in_cpu.shape
    layer_type = config.layer_types[layer_idx]
    if layer_type in rotary_emb.rope_type:
        position_ids = torch.arange(S, device=device).unsqueeze(0)
        dummy = torch.empty((1, S, H), device=device, dtype=torch.bfloat16)
        pos_emb = rotary_emb(dummy, position_ids, layer_type=layer_type)
        del dummy
    else:
        pos_emb = None
    attn_mask = build_causal_mask(S, self_attn.sliding_window, device, torch.bfloat16)

    h_mid_cpu = torch.empty_like(h_in_cpu, dtype=torch.bfloat16)
    x_ffn_cpu = torch.empty_like(h_in_cpu, dtype=torch.bfloat16)

    for b_start in range(0, N, ATTN_MICRO_BATCH):
        b_end = min(b_start + ATTN_MICRO_BATCH, N)
        h_b = h_in_cpu[b_start:b_end].to(device=device, dtype=torch.bfloat16)
        residual = h_b
        h_normed = input_norm(h_b).to(torch.bfloat16)
        attn_out, _ = self_attn(
            hidden_states=h_normed,
            position_embeddings=pos_emb,
            attention_mask=attn_mask,
        )
        attn_out = post_attn_norm(attn_out.float())
        h_mid = attn_res_gate(attn_out, residual.float()).to(torch.bfloat16)
        x_ffn = pre_ffn_norm(h_mid).to(torch.bfloat16)

        h_mid_cpu[b_start:b_end] = h_mid.cpu()
        x_ffn_cpu[b_start:b_end] = x_ffn.cpu()
        del h_b, residual, h_normed, attn_out, h_mid, x_ffn

    del input_norm, post_attn_norm, pre_ffn_norm, attn_res_gate, self_attn, attn_mask, pos_emb
    gc.collect()
    torch.cuda.empty_cache()
    return h_mid_cpu, x_ffn_cpu


@torch.no_grad()
def run_layer0_dense(
    h_in_cpu: torch.Tensor,
    weight_map: dict,
    config: ErgoConfig,
    rotary_emb: ErgoRotaryEmbedding,
    device: torch.device,
) -> torch.Tensor:
    shard_name = weight_map["layers.0.attention.wqkv.weight"]
    print(f"[Layer 00] Downloading intact dense layer shard {shard_name}...", flush=True)
    shard_path = download_shard_isolated(shard_name)

    h_mid_cpu, x_ffn_cpu = run_attention_sublayer(h_in_cpu, shard_path, 0, config, rotary_emb, device)

    mlp = ErgoMLP(config).to(device=device, dtype=torch.bfloat16)
    post_ffn_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    ffn_res_gate = ErgoResidualGate(config).to(device)

    with safe_open(shard_path, framework="pt", device="cpu") as f:
        # Official conversion_mapping: layers.0.feed_forward.{up,down} are WeightRenaming (NO transpose)
        w_up = assert_shape(f.get_tensor("layers.0.feed_forward.up.weight"), mlp.up_proj.weight.shape, "l0.up")
        w_down = assert_shape(f.get_tensor("layers.0.feed_forward.down.weight"), mlp.down_proj.weight.shape, "l0.down")
        mlp.up_proj.weight.copy_(w_up.to(device=device, dtype=torch.bfloat16))
        mlp.down_proj.weight.copy_(w_down.to(device=device, dtype=torch.bfloat16))
        post_ffn_norm.weight.copy_(f.get_tensor("layers.0.post_ffn_norm.weight").to(device))
        ffn_res_gate.weight.copy_(f.get_tensor("layers.0.post_ffn_residual.scale").float().to(device))

    N = h_mid_cpu.shape[0]
    h_next_cpu = torch.empty_like(h_mid_cpu, dtype=torch.bfloat16)
    for b_start in range(0, N, ATTN_MICRO_BATCH):
        b_end = min(b_start + ATTN_MICRO_BATCH, N)
        x_b = x_ffn_cpu[b_start:b_end].to(device=device, dtype=torch.bfloat16)
        m_b = h_mid_cpu[b_start:b_end].to(device=device, dtype=torch.float32)
        ffn_out = post_ffn_norm(mlp(x_b).float())
        h_next = ffn_res_gate(ffn_out, m_b).to(torch.bfloat16)
        h_next_cpu[b_start:b_end] = h_next.cpu()
        del x_b, m_b, ffn_out, h_next

    del mlp, post_ffn_norm, ffn_res_gate, h_mid_cpu, x_ffn_cpu
    gc.collect()
    torch.cuda.empty_cache()
    cleanup_tmp_shards()
    return h_next_cpu


@torch.no_grad()
def run_step0_embeddings_and_layer0(
    weight_map: dict,
    config: ErgoConfig,
    rotary_emb: ErgoRotaryEmbedding,
    device: torch.device,
) -> torch.Tensor:
    tokens = torch.load(CALIB_TOKENS_PATH, map_location="cpu", weights_only=True).long()
    assert tokens.ndim == 2, f"Expected 2D calib_tokens [N, S], got {tuple(tokens.shape)}"
    n_seqs, seq_len = tokens.shape
    print(f"[Step 0] Loaded calib_tokens.pt: N={n_seqs}, S={seq_len} ({n_seqs * seq_len:,} tokens)", flush=True)

    emb_shard = weight_map["tok_embeddings.weight"]
    print(f"[Step 0] Downloading embed_tokens shard {emb_shard}...", flush=True)
    shard_path = download_shard_isolated(emb_shard)
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        emb_weight = f.get_tensor("tok_embeddings.weight").to(torch.bfloat16)
    h_emb = F.embedding(tokens, emb_weight).contiguous()
    del emb_weight, tokens
    gc.collect()
    cleanup_tmp_shards()
    print(f"[Step 0] Computed embeddings H_emb: shape={tuple(h_emb.shape)}, dtype={h_emb.dtype}", flush=True)

    h_after_l0 = run_layer0_dense(h_emb, weight_map, config, rotary_emb, device)
    del h_emb
    gc.collect()
    h_rms, eff_rank = compute_h_health(h_after_l0)
    save_h_state(h_after_l0, next_layer=1)
    print(f"[Step 0] Saved H_current.pt (ready for layer 1) | H0 RMS={h_rms:.4f}, EffRank={eff_rank:.1f}", flush=True)
    return h_after_l0


@torch.no_grad()
def run_teacher_moe_and_shared(
    x_ffn_cpu: torch.Tensor,
    shard_path: str,
    layer_idx: int,
    config: ErgoConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    prefix = f"layers.{layer_idx}."
    ff_prefix = prefix + "feed_forward."

    with safe_open(shard_path, framework="pt", device="cpu") as f:
        up_p = f.get_tensor(ff_prefix + "up_proj")
        up_s = f.get_tensor(ff_prefix + "up_proj_scale")
        down_p = f.get_tensor(ff_prefix + "down_proj")
        down_s = f.get_tensor(ff_prefix + "down_proj_scale")
        exp_norm = f.get_tensor(ff_prefix + "expert_output_norm.scale").float().to(device)
        gate_kernel = f.get_tensor(ff_prefix + "gate_kernel").float().to(device)
        router_bias = f.get_tensor(ff_prefix + "router_bias").float().to(device)

        # EXPLICIT TRANSPOSE per official transformers.conversion_mapping (ops=[Transpose])!
        shared_up = f.get_tensor(ff_prefix + "shared_up_proj").T.contiguous()
        shared_down = f.get_tensor(ff_prefix + "shared_down_proj").T.contiguous()
        shared_norm_w = f.get_tensor(ff_prefix + "shared_expert_output_norm.scale")

        post_ffn_norm_w = f.get_tensor(prefix + "post_ffn_norm.weight").clone()
        ffn_res_gate_w = f.get_tensor(prefix + "post_ffn_residual.scale").float().clone()

    # 1. Shared expert pass (now properly transposed!)
    shared_exp = ErgoSharedExpert(config).to(device=device, dtype=torch.bfloat16)
    assert_shape(shared_up, shared_exp.up_proj.weight.shape, "shared_up.T")
    assert_shape(shared_down, shared_exp.down_proj.weight.shape, "shared_down.T")
    shared_exp.up_proj.weight.copy_(shared_up.to(device=device, dtype=torch.bfloat16))
    shared_exp.down_proj.weight.copy_(shared_down.to(device=device, dtype=torch.bfloat16))
    shared_exp.norm.weight.copy_(shared_norm_w.to(device))
    del shared_up, shared_down, shared_norm_w

    N, S, H = x_ffn_cpu.shape
    y_shared_cpu = torch.empty_like(x_ffn_cpu, dtype=torch.bfloat16)
    for b_start in range(0, N, ATTN_MICRO_BATCH):
        b_end = min(b_start + ATTN_MICRO_BATCH, N)
        xb = x_ffn_cpu[b_start:b_end].to(device=device, dtype=torch.bfloat16)
        y_shared_cpu[b_start:b_end] = shared_exp(xb).cpu()
        del xb
    del shared_exp
    torch.cuda.empty_cache()

    # 2. Dequantize 256 routed MXFP4 experts to FP8 on GPU
    W_up_fp8 = dequantize_mxfp4_to_bf16_or_fp8(up_p, up_s, device, out_dtype=torch.float8_e4m3fn)
    W_down_fp8 = dequantize_mxfp4_to_bf16_or_fp8(down_p, down_s, device, out_dtype=torch.float8_e4m3fn)
    del up_p, up_s, down_p, down_s

    # gate_kernel is stored as (hidden_size, num_experts) = (8192, 256)
    assert_shape(gate_kernel, (H, config.num_experts), "gate_kernel")

    top_k = config.num_experts_per_tok
    routed_scale = float(config.moe_routed_scaling_factor)
    eps = config.rms_norm_eps

    x_flat = x_ffn_cpu.view(-1, H)
    total_tokens = x_flat.shape[0]
    y_target_flat = torch.empty((total_tokens, H), dtype=torch.bfloat16)
    active_counts = []

    for t_start in range(0, total_tokens, MOE_TOKEN_CHUNK):
        t_end = min(t_start + MOE_TOKEN_CHUNK, total_tokens)
        x_chunk = x_flat[t_start:t_end].to(device=device, dtype=torch.bfloat16)
        T = x_chunk.shape[0]

        router_logits = x_chunk.float() @ gate_kernel
        scores = router_logits.sigmoid()
        topk_indices = (scores + router_bias.unsqueeze(0)).topk(top_k, dim=-1, sorted=False).indices
        topk_weights = scores.gather(1, topk_indices)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20) * routed_scale

        acc = torch.zeros((T, H), device=device, dtype=torch.float32)
        active_experts = torch.unique(topk_indices.reshape(-1))
        active_counts.append(int(active_experts.numel()))

        for e_id_t in active_experts:
            e_id = int(e_id_t.item())
            tok_idx, k_pos = torch.where(topk_indices == e_id)
            if tok_idx.numel() == 0:
                continue
            x_e = x_chunk[tok_idx]
            w_u = W_up_fp8[e_id].to(torch.bfloat16)
            w_d = W_down_fp8[e_id].to(torch.bfloat16)

            hidden = F.relu(F.linear(x_e, w_u)).pow(2)
            out = F.linear(hidden, w_d)
            out_normed = F.rms_norm(out.float(), (H,), eps=eps) * exp_norm[e_id]
            w_tok = topk_weights[tok_idx, k_pos].unsqueeze(-1)
            acc.index_add_(0, tok_idx, out_normed * w_tok)
            del x_e, w_u, w_d, hidden, out, out_normed, w_tok

        y_target_flat[t_start:t_end] = acc.to(torch.bfloat16).cpu()
        del x_chunk, router_logits, scores, topk_indices, topk_weights, acc

    avg_active_experts = sum(active_counts) / max(len(active_counts), 1)

    del W_up_fp8, W_down_fp8, exp_norm, gate_kernel, router_bias
    gc.collect()
    torch.cuda.empty_cache()

    return y_target_flat.view(N, S, H), y_shared_cpu, post_ffn_norm_w, ffn_res_gate_w, avg_active_experts


def train_student_layer(
    x_ffn_cpu: torch.Tensor,
    y_target_cpu: torch.Tensor,
    device: torch.device,
    act_name: str,
) -> tuple[RoutedDenseStudent, float, float]:
    N, S, H = x_ffn_cpu.shape
    x_flat = x_ffn_cpu.view(-1, H)
    y_flat = y_target_cpu.view(-1, H)
    total_tokens = x_flat.shape[0]
    steps_per_epoch = math.ceil(total_tokens / TRAIN_BATCH_TOKENS)
    total_steps = TRAIN_EPOCHS * steps_per_epoch

    student = RoutedDenseStudent(H, STUDENT_INTER_DIM, act_name=act_name).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(student.parameters(), lr=TRAIN_LR, weight_decay=TRAIN_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    student.train()
    last_rel_mse = 0.0
    last_cos = 0.0

    for epoch in range(1, TRAIN_EPOCHS + 1):
        perm = torch.randperm(total_tokens)
        ep_mse_sum = 0.0
        ep_cos_sum = 0.0
        ep_batches = 0

        for start in range(0, total_tokens, TRAIN_BATCH_TOKENS):
            idx = perm[start : start + TRAIN_BATCH_TOKENS]
            xb = x_flat[idx].to(device=device, dtype=torch.bfloat16, non_blocking=True)
            yb = y_flat[idx].to(device=device, dtype=torch.bfloat16, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_hat = student(xb)

            y_hat_f = y_hat.float()
            y_f = yb.float()
            rel_mse = (y_hat_f - y_f).pow(2).sum() / (y_f.pow(2).sum() + 1e-8)
            cos_sim = F.cosine_similarity(y_hat_f, y_f, dim=-1).mean()
            loss = rel_mse + 0.5 * (1.0 - cos_sim)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            ep_mse_sum += rel_mse.detach().item()
            ep_cos_sum += cos_sim.detach().item()
            ep_batches += 1
            del xb, yb, y_hat, y_hat_f, y_f, rel_mse, cos_sim, loss

        last_rel_mse = ep_mse_sum / ep_batches
        last_cos = ep_cos_sum / ep_batches
        print(f"    Epoch {epoch}/{TRAIN_EPOCHS} | RelMSE={last_rel_mse:.5f} | CosSim={last_cos:.4f}", flush=True)

    del optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return student, last_rel_mse, last_cos


@torch.no_grad()
def propagate_sequential_student(
    h_mid_cpu: torch.Tensor,
    x_ffn_cpu: torch.Tensor,
    y_shared_cpu: torch.Tensor,
    student: RoutedDenseStudent,
    post_ffn_norm_w: torch.Tensor,
    ffn_res_gate_w: torch.Tensor,
    config: ErgoConfig,
    device: torch.device,
) -> torch.Tensor:
    student.eval()
    post_ffn_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    post_ffn_norm.weight.copy_(post_ffn_norm_w.to(device))
    ffn_res_gate = ErgoResidualGate(config).to(device)
    ffn_res_gate.weight.copy_(ffn_res_gate_w.float().to(device))

    N = h_mid_cpu.shape[0]
    h_next_cpu = torch.empty_like(h_mid_cpu, dtype=torch.bfloat16)
    for b_start in range(0, N, ATTN_MICRO_BATCH):
        b_end = min(b_start + ATTN_MICRO_BATCH, N)
        xb = x_ffn_cpu[b_start:b_end].to(device=device, dtype=torch.bfloat16)
        ys = y_shared_cpu[b_start:b_end].to(device=device, dtype=torch.bfloat16)
        hm = h_mid_cpu[b_start:b_end].to(device=device, dtype=torch.float32)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_stu = student(xb)
        ffn_sum = (ys + y_stu).float()
        ffn_normed = post_ffn_norm(ffn_sum)
        h_next = ffn_res_gate(ffn_normed, hm).to(torch.bfloat16)
        h_next_cpu[b_start:b_end] = h_next.cpu()
        del xb, ys, hm, y_stu, ffn_sum, ffn_normed, h_next

    del post_ffn_norm, ffn_res_gate
    gc.collect()
    torch.cuda.empty_cache()
    return h_next_cpu


def append_progress_csv(row: dict):
    file_exists = os.path.exists(PROGRESS_CSV_PATH)
    fieldnames = [
        "layer",
        "rel_mse",
        "cos_sim",
        "h_rms",
        "h_eff_rank",
        "avg_active_experts",
        "teacher_time_s",
        "train_time_s",
        "total_time_s",
    ]
    with open(PROGRESS_CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Sequential streaming distillation v2.1 for Amazon-FMR/Ergo")
    parser.add_argument("--start-layer", type=int, default=1)
    parser.add_argument("--end-layer", type=int, default=63)
    parser.add_argument("--act", choices=["silu", "relu2"], default="relu2")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA/ROCm GPU is required to run distillation."
    device = torch.device("cuda:0")
    os.makedirs(CKPT_DIR, exist_ok=True)
    cleanup_tmp_shards()

    weight_map = load_weight_map()
    config = load_ergo_config()
    rotary_emb = ErgoRotaryEmbedding(config).to(device)

    if os.path.exists(H_CURRENT_PATH):
        state = torch.load(H_CURRENT_PATH, map_location="cpu", weights_only=True)
        h_current = state["H"].to(torch.bfloat16)
        resume_layer = int(state["next_layer"])
        print(f"[Resume] Loaded H_current.pt (shape={tuple(h_current.shape)}, next_layer={resume_layer})", flush=True)
    else:
        h_current = run_step0_embeddings_and_layer0(weight_map, config, rotary_emb, device)
        resume_layer = 1

    start_l = max(args.start_layer, resume_layer)
    for layer_idx in range(start_l, args.end_layer + 1):
        student_path = os.path.join(CKPT_DIR, f"student_layer_{layer_idx:02d}.safetensors")
        if os.path.exists(student_path) and layer_idx < resume_layer:
            print(f"[Layer {layer_idx:02d}] Already distilled and propagated; skipping.")
            continue

        t_layer = time.time()
        layer_shards = sorted({
            sh for k, sh in weight_map.items() if k.startswith(f"layers.{layer_idx}.")
        })
        assert len(layer_shards) == 1, f"Expected 1 shard for layer {layer_idx}, got {layer_shards}"
        shard_name = layer_shards[0]
        print(f"\n=== Layer {layer_idx:02d}/{args.end_layer} | Shard: {shard_name} ===", flush=True)

        shard_path = download_shard_isolated(shard_name)

        t_teacher = time.time()
        h_mid_cpu, x_ffn_cpu = run_attention_sublayer(h_current, shard_path, layer_idx, config, rotary_emb, device)

        if os.path.exists(student_path):
            print(f"[Layer {layer_idx:02d}] Found existing {student_path}; propagating H_current only.")
            with safe_open(shard_path, framework="pt", device="cpu") as f:
                ff_prefix = f"layers.{layer_idx}.feed_forward."
                shared_exp = ErgoSharedExpert(config).to(device=device, dtype=torch.bfloat16)
                shared_up = assert_shape(f.get_tensor(ff_prefix + "shared_up_proj").T.contiguous(), shared_exp.up_proj.weight.shape, "shared_up.T")
                shared_down = assert_shape(f.get_tensor(ff_prefix + "shared_down_proj").T.contiguous(), shared_exp.down_proj.weight.shape, "shared_down.T")
                shared_exp.up_proj.weight.copy_(shared_up.to(device=device, dtype=torch.bfloat16))
                shared_exp.down_proj.weight.copy_(shared_down.to(device=device, dtype=torch.bfloat16))
                shared_exp.norm.weight.copy_(f.get_tensor(ff_prefix + "shared_expert_output_norm.scale").to(device))
                post_ffn_norm_w = f.get_tensor(f"layers.{layer_idx}.post_ffn_norm.weight").clone()
                ffn_res_gate_w = f.get_tensor(f"layers.{layer_idx}.post_ffn_residual.scale").float().clone()

            y_shared_cpu = torch.empty_like(x_ffn_cpu, dtype=torch.bfloat16)
            with torch.no_grad():
                for b_start in range(0, x_ffn_cpu.shape[0], ATTN_MICRO_BATCH):
                    b_end = min(b_start + ATTN_MICRO_BATCH, x_ffn_cpu.shape[0])
                    xb = x_ffn_cpu[b_start:b_end].to(device=device, dtype=torch.bfloat16)
                    y_shared_cpu[b_start:b_end] = shared_exp(xb).cpu()
                    del xb
            del shared_exp
            torch.cuda.empty_cache()

            student = RoutedDenseStudent(config.hidden_size, STUDENT_INTER_DIM, act_name=args.act).to(device)
            student.load_state_dict(load_file(student_path))
            h_current = propagate_sequential_student(
                h_mid_cpu, x_ffn_cpu, y_shared_cpu, student, post_ffn_norm_w, ffn_res_gate_w, config, device
            )
            save_h_state(h_current, next_layer=layer_idx + 1)
            del student, h_mid_cpu, x_ffn_cpu, y_shared_cpu
            gc.collect()
            torch.cuda.empty_cache()
            cleanup_tmp_shards()
            continue

        y_target_cpu, y_shared_cpu, post_ffn_norm_w, ffn_res_gate_w, avg_active_experts = run_teacher_moe_and_shared(
            x_ffn_cpu, shard_path, layer_idx, config, device
        )
        teacher_dt = time.time() - t_teacher
        print(
            f"  [Teacher] Done in {teacher_dt:.1f}s | avg_active_experts={avg_active_experts:.1f}/256 (experts freed).",
            flush=True,
        )

        t_train = time.time()
        student, rel_mse, cos_sim = train_student_layer(x_ffn_cpu, y_target_cpu, device, act_name=args.act)
        train_dt = time.time() - t_train

        h_next = propagate_sequential_student(
            h_mid_cpu, x_ffn_cpu, y_shared_cpu, student, post_ffn_norm_w, ffn_res_gate_w, config, device
        )
        h_rms, h_eff_rank = compute_h_health(h_next)

        sd_bf16 = {k: v.detach().to(device="cpu", dtype=torch.bfloat16) for k, v in student.state_dict().items()}
        save_file(sd_bf16, student_path, metadata={"act_fn": args.act, "layer": str(layer_idx)})
        save_h_state(h_next, next_layer=layer_idx + 1)
        h_current = h_next

        del student, sd_bf16, y_target_cpu, y_shared_cpu, h_mid_cpu, x_ffn_cpu
        gc.collect()
        torch.cuda.empty_cache()
        cleanup_tmp_shards()

        total_dt = time.time() - t_layer
        append_progress_csv(
            {
                "layer": layer_idx,
                "rel_mse": round(rel_mse, 6),
                "cos_sim": round(cos_sim, 6),
                "h_rms": round(h_rms, 5),
                "h_eff_rank": round(h_eff_rank, 2),
                "avg_active_experts": round(avg_active_experts, 2),
                "teacher_time_s": round(teacher_dt, 2),
                "train_time_s": round(train_dt, 2),
                "total_time_s": round(total_dt, 2),
            }
        )
        print(
            f"  [Layer {layer_idx:02d} DONE] RelMSE={rel_mse:.5f} | CosSim={cos_sim:.4f} | "
            f"H_rms={h_rms:.4f} | H_effRank={h_eff_rank:.1f} | activeExp={avg_active_experts:.1f}/256 | "
            f"total={total_dt:.1f}s",
            flush=True,
        )

    print("\nSequential distillation v2.1 complete!", flush=True)


if __name__ == "__main__":
    main()
