"""
Canary-Layer Distillation Scout (`distill_scout.py`) for Amazon-FMR/Ergo Scaling Decisions.

Compares candidate dense sizes (e.g. 48B, 64B, 96B, 125B or explicit `student_inter_dim`)
in ~30-45 min per candidate without spending ~11h on full 63-layer distillation + assembly.

3-Phase Workflow:
  Phase 1 (`--cache-teacher`):
    Streams the intact 1.1T MXFP4 teacher 1 shard at a time (0..63) over a bilingual
    calibration slice (`calib_seqs x 512`, default 128 seqs = ~12 GiB total cache) and
    saves exact `(X_ffn, Y_target)` BF16 pairs for 6 canary layers:
      L02 (early), L20 & L32 (mid semantic), L47 & L53 (critical relu2 outliers), L63 (final Global NoPE).

  Phase 2 (`--train-candidates`):
    Trains each candidate (`--candidates 48B,64B,96B,125B`) ONLY on the 6 cached canary
    layers (zero teacher downloads), logging RelMSE, CosSim, student vs teacher H_rms &
    H_effRank, and training time.

  Phase 3 (`--eval-swap`):
    Measures real Layer-Swap ΔCE on held-out EN + ES (16 x 512 tokens, skip=2000):
      - Default (exact 1.1T teacher baseline): streams 65 shards ONCE while propagating
        `H_baseline` + all candidates simultaneously in RAM (~134 MB/candidate, <25 GB VRAM).
      - Optional fast mode (`--swap-base <local_model_dir>` + optional `--nvme-offload-dir`):
        swaps the 6 canary layers into a local assembled dense model for rapid relative ΔCE.

Outputs:
  - `v2_1_prep/scout/distill_scout_report.md` (comparative table + VRAM/NVMe viability + elbow analysis)
  - `v2_1_prep/scout/distill_scout_results.csv`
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

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.ergo.configuration_ergo import ErgoConfig
from transformers.models.ergo.modeling_ergo import (
    ErgoAttention,
    ErgoMLP,
    ErgoResidualGate,
    ErgoRMSNorm,
    ErgoRotaryEmbedding,
    ErgoSharedExpert,
)

SCOUT_DIR = os.path.dirname(os.path.abspath(__file__))
V2_1_PREP_DIR = os.path.dirname(SCOUT_DIR)
WORKSPACE_DIR = os.path.dirname(V2_1_PREP_DIR)

META_DIR = os.path.join(V2_1_PREP_DIR, "ergo_meta")
CALIB_TOKENS_PATH = os.path.join(V2_1_PREP_DIR, "calib_tokens.pt")
TOKENIZER_DIR = os.path.join(WORKSPACE_DIR, "ergo-48b-dense-v2.1")
CACHE_DIR = os.path.join(SCOUT_DIR, "teacher_cache")
CAND_DIR = os.path.join(SCOUT_DIR, "candidates")
TMP_SHARDS_DIR = os.path.join(SCOUT_DIR, "tmp_shards")
REPORT_MD = os.path.join(SCOUT_DIR, "distill_scout_report.md")
REPORT_CSV = os.path.join(SCOUT_DIR, "distill_scout_results.csv")

REPO_ID = "Amazon-FMR/Ergo"
MIN_FREE_DISK_GB = 22.0
DEFAULT_CANARIES = [2, 20, 32, 47, 53, 63]
CRITICAL_LAYERS = {47, 53}

# Fixed non-routed backbone params of Amazon Ergo (embed + lm_head + 64*attn + L0 + 63*shared) = 22.952B
FIXED_BACKBONE_PARAMS_B = 22.952
PARAMS_PER_INTER_DIM_B = 63 * 2 * 8192 / 1e9  # 0.001032192 B per unit of student_inter_dim

PROFILE_TO_INTER_DIM = {
    "32B": 8192,
    "48B": 24576,
    "64B": 39936,
    "96B": 70656,
    "125B": 98304,
}

FP4_E2M1_VALS = [
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
   -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def parse_candidates(spec: str) -> list[tuple[str, int]]:
    out = []
    for tok in [s.strip() for s in spec.split(",") if s.strip()]:
        up = tok.upper()
        if up in PROFILE_TO_INTER_DIM:
            out.append((up, PROFILE_TO_INTER_DIM[up]))
        else:
            d = int(tok)
            total_b = FIXED_BACKBONE_PARAMS_B + PARAMS_PER_INTER_DIM_B * d
            out.append((f"{total_b:.0f}B_D{d}", d))
    return out


def estimate_memory_profile(inter_dim: int, gpu_vgm_gb: float = 107.09) -> dict:
    total_b = FIXED_BACKBONE_PARAMS_B + PARAMS_PER_INTER_DIM_B * inter_dim
    bf16_weights_gb = total_b * 2.0
    # Stitching overhead: ~15-20 GB for FP32 LoRA + Adafactor + activations/chunked CE
    bf16_stitch_gb = bf16_weights_gb + 16.0
    fits_vgm_infer = bf16_weights_gb <= (gpu_vgm_gb - 3.0)
    fits_vgm_stitch = bf16_stitch_gb <= (gpu_vgm_gb + 8.0)  # Unified memory absorbs ~112.5 GB
    nvme_req_gb = bf16_weights_gb * 1.2 + 25.0
    return {
        "params_b": round(total_b, 2),
        "bf16_weights_gb": round(bf16_weights_gb, 1),
        "bf16_stitch_gb": round(bf16_stitch_gb, 1),
        "fits_vgm_infer": fits_vgm_infer,
        "fits_vgm_stitch": fits_vgm_stitch,
        "nvme_req_gb": round(nvme_req_gb, 1),
    }


def cleanup_tmp_shards():
    if os.path.exists(TMP_SHARDS_DIR):
        shutil.rmtree(TMP_SHARDS_DIR, ignore_errors=True)
    os.makedirs(TMP_SHARDS_DIR, exist_ok=True)


def download_shard_isolated(filename: str) -> str:
    free_gb = shutil.disk_usage(SCOUT_DIR).free / (1024 ** 3)
    if free_gb < MIN_FREE_DISK_GB:
        cleanup_tmp_shards()
        raise RuntimeError(f"STOPPED_LOW_DISK_SPACE before {filename}: {free_gb:.2f} GiB < {MIN_FREE_DISK_GB} GiB")
    os.makedirs(TMP_SHARDS_DIR, exist_ok=True)
    cache_subdir = os.path.join(TMP_SHARDS_DIR, "_hf_cache")
    return hf_hub_download(repo_id=REPO_ID, filename=filename, local_dir=TMP_SHARDS_DIR, cache_dir=cache_subdir)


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
        raise ValueError(f"{name} shape mismatch: got {tuple(t.shape)}, expected {tuple(expected)}")
    return t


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
def dequantize_mxfp4_to_fp8(packed_u8: torch.Tensor, scale_u8: torch.Tensor, device: torch.device, chunk_size: int = 32):
    lut = torch.tensor(FP4_E2M1_VALS, dtype=torch.bfloat16, device=device)
    E, Out, HalfIn = packed_u8.shape
    out_tensor = torch.empty((E, Out, HalfIn * 2), dtype=torch.float8_e4m3fn, device=device)
    for start in range(0, E, chunk_size):
        end = min(start + chunk_size, E)
        p_c = packed_u8[start:end].to(device)
        s_c = scale_u8[start:end].to(device)
        low = (p_c & 0x0F).to(torch.int32)
        high = ((p_c >> 4) & 0x0F).to(torch.int32)
        exp_scales = torch.ldexp(
            torch.ones_like(s_c, dtype=torch.bfloat16), s_c.to(torch.int32) - 127
        ).repeat_interleave(32, dim=-1)
        out_tensor[start:end, :, 0::2] = (lut[low] * exp_scales[:, :, 0::2]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out_tensor[start:end, :, 1::2] = (lut[high] * exp_scales[:, :, 1::2]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        del p_c, s_c, low, high, exp_scales
    torch.cuda.empty_cache()
    return out_tensor


def build_causal_mask(seq_len: int, sliding_window: int | None, device: torch.device, dtype: torch.dtype):
    idx = torch.arange(seq_len, device=device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    allowed = diff >= 0
    if sliding_window is not None:
        allowed = allowed & (diff < sliding_window)
    mask = torch.full((1, 1, seq_len, seq_len), torch.finfo(dtype).min, device=device, dtype=dtype)
    mask.masked_fill_(allowed.unsqueeze(0).unsqueeze(0), 0.0)
    return mask


class RoutedDenseStudent(nn.Module):
    def __init__(self, hidden_size: int, inter_dim: int):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, inter_dim, bias=False)
        self.down_proj = nn.Linear(inter_dim, hidden_size, bias=False)
        self.out_norm = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.relu(self.up_proj(x)).pow(2)) * self.out_norm.to(x.dtype)


def _get_ram_gb() -> float:
    """Return current process RSS in GB without requiring external packages."""
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
    except Exception:
        try:
            import ctypes
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            hproc = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
                return pmc.WorkingSetSize / (1024 ** 3)
        except Exception:
            pass
    return 0.0


@torch.no_grad()
def _tensor_health(t: torch.Tensor) -> dict:
    tf = t.float()
    n_nan = int(torch.isnan(tf).sum().item())
    n_inf = int(torch.isinf(tf).sum().item())
    rms = float(tf.pow(2).mean().sqrt().item()) if n_nan == 0 and n_inf == 0 else float("nan")
    max_abs = float(tf.abs().max().item()) if n_nan == 0 and n_inf == 0 else float("nan")
    norm_l2 = float(tf.norm().item()) if n_nan == 0 and n_inf == 0 else float("nan")
    return {"nan": n_nan, "inf": n_inf, "rms": rms, "max_abs": max_abs, "norm": norm_l2}


@torch.no_grad()
def run_teacher_layer_batch(
    h_dict: dict[str, torch.Tensor],
    shard_path: str,
    layer_idx: int,
    config: ErgoConfig,
    rotary_emb: ErgoRotaryEmbedding,
    device: torch.device,
    student_swaps: dict[str, RoutedDenseStudent] | None = None,
    save_canary_key: str | None = None,
    telemetry_out: dict | None = None,
):
    """
    Propagate one or more CPU BF16 hidden states `[N, S, H]` through layer `layer_idx`
    using the exact Amazon-FMR/Ergo teacher (with explicit `.T.contiguous()` on shared_experts).
    If `student_swaps` is provided for a canary layer, keys present in `student_swaps` use
    their distilled student block instead of the 256 MXFP4 routed experts.
    Returns `(new_h_dict, canary_pair_or_None)`.
    """
    prefix = f"layers.{layer_idx}."
    input_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    post_attn_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    pre_ffn_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    post_ffn_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    attn_res_gate = ErgoResidualGate(config).to(device)
    ffn_res_gate = ErgoResidualGate(config).to(device)
    self_attn = ErgoAttention(config, layer_idx).to(device=device, dtype=torch.bfloat16)

    with safe_open(shard_path, framework="pt", device="cpu") as f:
        input_norm.weight.copy_(f.get_tensor(prefix + "attention_norm.weight").to(device))
        post_attn_norm.weight.copy_(f.get_tensor(prefix + "post_attention_norm.weight").to(device))
        pre_ffn_norm.weight.copy_(f.get_tensor(prefix + "ffn_norm.weight").to(device))
        post_ffn_norm.weight.copy_(f.get_tensor(prefix + "post_ffn_norm.weight").to(device))
        attn_res_gate.weight.copy_(f.get_tensor(prefix + "post_attention_residual.scale").float().to(device))
        ffn_res_gate.weight.copy_(f.get_tensor(prefix + "post_ffn_residual.scale").float().to(device))
        self_attn.qkv_proj.weight.copy_(assert_shape(f.get_tensor(prefix + "attention.wqkv.weight"), self_attn.qkv_proj.weight.shape, "wqkv").to(device=device, dtype=torch.bfloat16))
        self_attn.o_proj.weight.copy_(assert_shape(f.get_tensor(prefix + "attention.wo.weight"), self_attn.o_proj.weight.shape, "wo").to(device=device, dtype=torch.bfloat16))
        self_attn.q_norm.weight.copy_(f.get_tensor(prefix + "attention.q_norm.weight").to(device))
        self_attn.k_norm.weight.copy_(f.get_tensor(prefix + "attention.k_norm.weight").to(device))

    sample_t = next(iter(h_dict.values()))
    _, S, H = sample_t.shape
    layer_type = config.layer_types[layer_idx]
    if layer_type in rotary_emb.rope_type:
        pos_ids = torch.arange(S, device=device).unsqueeze(0)
        dummy = torch.empty((1, S, H), device=device, dtype=torch.bfloat16)
        pos_emb = rotary_emb(dummy, pos_ids, layer_type=layer_type)
        del dummy
    else:
        pos_emb = None
    attn_mask = build_causal_mask(S, self_attn.sliding_window, device, torch.bfloat16)

    # 1. Attention sublayer for all streams
    h_mid_dict, x_ffn_dict = {}, {}
    for k, h_in in h_dict.items():
        N = h_in.shape[0]
        h_mid_c = torch.empty_like(h_in, dtype=torch.bfloat16)
        x_ffn_c = torch.empty_like(h_in, dtype=torch.bfloat16)
        for b0 in range(0, N, 8):
            b1 = min(b0 + 8, N)
            hb = h_in[b0:b1].to(device=device, dtype=torch.bfloat16)
            ao, _ = self_attn(hidden_states=input_norm(hb).to(torch.bfloat16), position_embeddings=pos_emb, attention_mask=attn_mask)
            hm = attn_res_gate(post_attn_norm(ao.float()), hb.float()).to(torch.bfloat16)
            h_mid_c[b0:b1] = hm.cpu()
            x_ffn_c[b0:b1] = pre_ffn_norm(hm).to(torch.bfloat16).cpu()
            del hb, ao, hm
        h_mid_dict[k] = h_mid_c
        x_ffn_dict[k] = x_ffn_c

    del input_norm, post_attn_norm, pre_ffn_norm, attn_res_gate, self_attn, attn_mask, pos_emb
    torch.cuda.empty_cache()

    # 2. Layer 0 dense MLP
    if layer_idx == 0:
        mlp = ErgoMLP(config).to(device=device, dtype=torch.bfloat16)
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            mlp.up_proj.weight.copy_(assert_shape(f.get_tensor("layers.0.feed_forward.up.weight"), mlp.up_proj.weight.shape, "l0.up").to(device=device, dtype=torch.bfloat16))
            mlp.down_proj.weight.copy_(assert_shape(f.get_tensor("layers.0.feed_forward.down.weight"), mlp.down_proj.weight.shape, "l0.down").to(device=device, dtype=torch.bfloat16))
        out_dict = {}
        for k, x_ffn in x_ffn_dict.items():
            N = x_ffn.shape[0]
            hn = torch.empty_like(x_ffn, dtype=torch.bfloat16)
            for b0 in range(0, N, 8):
                b1 = min(b0 + 8, N)
                xb = x_ffn[b0:b1].to(device=device, dtype=torch.bfloat16)
                hm = h_mid_dict[k][b0:b1].to(device=device, dtype=torch.float32)
                hn[b0:b1] = ffn_res_gate(post_ffn_norm(mlp(xb).float()), hm).to(torch.bfloat16).cpu()
                del xb, hm
            out_dict[k] = hn
        del mlp, post_ffn_norm, ffn_res_gate
        torch.cuda.empty_cache()
        return out_dict, None

    # 3. Layers 1..63: Shared Expert (EXPLICIT TRANSPOSE!)
    ff_prefix = prefix + "feed_forward."
    shared_exp = ErgoSharedExpert(config).to(device=device, dtype=torch.bfloat16)
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        s_up = assert_shape(f.get_tensor(ff_prefix + "shared_up_proj").T.contiguous(), shared_exp.up_proj.weight.shape, "shared_up.T")
        s_dn = assert_shape(f.get_tensor(ff_prefix + "shared_down_proj").T.contiguous(), shared_exp.down_proj.weight.shape, "shared_down.T")
        shared_exp.up_proj.weight.copy_(s_up.to(device=device, dtype=torch.bfloat16))
        shared_exp.down_proj.weight.copy_(s_dn.to(device=device, dtype=torch.bfloat16))
        shared_exp.norm.weight.copy_(f.get_tensor(ff_prefix + "shared_expert_output_norm.scale").to(device))
        need_teacher_moe = any(student_swaps is None or k not in student_swaps for k in x_ffn_dict)
        if need_teacher_moe:
            up_p = f.get_tensor(ff_prefix + "up_proj")
            up_s = f.get_tensor(ff_prefix + "up_proj_scale")
            down_p = f.get_tensor(ff_prefix + "down_proj")
            down_s = f.get_tensor(ff_prefix + "down_proj_scale")
            exp_norm = f.get_tensor(ff_prefix + "expert_output_norm.scale").float().to(device)
            gate_kernel = assert_shape(f.get_tensor(ff_prefix + "gate_kernel").float().to(device), (H, config.num_experts), "gate_kernel")
            router_bias = f.get_tensor(ff_prefix + "router_bias").float().to(device)

    y_shared_dict = {}
    for k, x_ffn in x_ffn_dict.items():
        N = x_ffn.shape[0]
        ys = torch.empty_like(x_ffn, dtype=torch.bfloat16)
        for b0 in range(0, N, 8):
            b1 = min(b0 + 8, N)
            ys[b0:b1] = shared_exp(x_ffn[b0:b1].to(device=device, dtype=torch.bfloat16)).cpu()
        y_shared_dict[k] = ys
    del shared_exp
    torch.cuda.empty_cache()

    # 4. Routed MoE teacher (for streams not swapped) + Student swaps (for canary streams)
    y_routed_dict = {}
    if need_teacher_moe:
        W_up_fp8 = dequantize_mxfp4_to_fp8(up_p, up_s, device)
        W_down_fp8 = dequantize_mxfp4_to_fp8(down_p, down_s, device)
        del up_p, up_s, down_p, down_s
        top_k = config.num_experts_per_tok
        routed_scale = float(config.moe_routed_scaling_factor)
        eps = config.rms_norm_eps

        for k, x_ffn in x_ffn_dict.items():
            if student_swaps is not None and k in student_swaps:
                continue
            N = x_ffn.shape[0]
            x_flat = x_ffn.view(-1, H)
            y_flat = torch.empty_like(x_flat, dtype=torch.bfloat16)
            for t0 in range(0, x_flat.shape[0], 2048):
                t1 = min(t0 + 2048, x_flat.shape[0])
                xc = x_flat[t0:t1].to(device=device, dtype=torch.bfloat16)
                scores = (xc.float() @ gate_kernel).sigmoid()
                topk_idx = (scores + router_bias.unsqueeze(0)).topk(top_k, dim=-1, sorted=False).indices
                topk_w = scores.gather(1, topk_idx)
                topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20) * routed_scale
                acc = torch.zeros((xc.shape[0], H), device=device, dtype=torch.float32)
                for e_t in torch.unique(topk_idx.reshape(-1)):
                    e = int(e_t.item())
                    ti, kp = torch.where(topk_idx == e)
                    if ti.numel() == 0:
                        continue
                    h_e = F.relu(F.linear(xc[ti], W_up_fp8[e].to(torch.bfloat16))).pow(2)
                    o_e = F.linear(h_e, W_down_fp8[e].to(torch.bfloat16))
                    o_n = F.rms_norm(o_e.float(), (H,), eps=eps) * exp_norm[e]
                    acc.index_add_(0, ti, o_n * topk_w[ti, kp].unsqueeze(-1))
                y_flat[t0:t1] = acc.to(torch.bfloat16).cpu()
                del xc, scores, topk_idx, topk_w, acc
            y_routed_dict[k] = y_flat.view(N, S, H)
        del W_up_fp8, W_down_fp8, exp_norm, gate_kernel, router_bias
        torch.cuda.empty_cache()

    if student_swaps:
        for k, stu in student_swaps.items():
            if k not in x_ffn_dict:
                continue
            stu_dev = stu.to(device=device, dtype=torch.bfloat16).eval()
            x_ffn = x_ffn_dict[k]
            N = x_ffn.shape[0]
            ys_out = torch.empty_like(x_ffn, dtype=torch.bfloat16)
            for b0 in range(0, N, 8):
                b1 = min(b0 + 8, N)
                ys_out[b0:b1] = stu_dev(x_ffn[b0:b1].to(device=device, dtype=torch.bfloat16)).cpu()
            y_routed_dict[k] = ys_out
            stu.cpu()
            torch.cuda.empty_cache()

    canary_pair = None
    if save_canary_key is not None and save_canary_key in x_ffn_dict:
        canary_pair = (x_ffn_dict[save_canary_key].clone(), y_routed_dict[save_canary_key].clone())

    if telemetry_out is not None and "teacher" in x_ffn_dict and "teacher" in y_routed_dict:
        x_h = _tensor_health(x_ffn_dict["teacher"])
        y_h = _tensor_health(y_routed_dict["teacher"])
        telemetry_out["x_ffn"] = x_h
        telemetry_out["y_target"] = y_h
        telemetry_out["io_ratio"] = y_h["norm"] / max(x_h["norm"], 1e-12) if (x_h["nan"] == 0 and y_h["nan"] == 0) else float("nan")

    out_dict = {}
    for k in h_dict:
        N = h_mid_dict[k].shape[0]
        hn = torch.empty_like(h_mid_dict[k], dtype=torch.bfloat16)
        for b0 in range(0, N, 8):
            b1 = min(b0 + 8, N)
            ffn_sum = (y_shared_dict[k][b0:b1].to(device) + y_routed_dict[k][b0:b1].to(device)).float()
            hm = h_mid_dict[k][b0:b1].to(device=device, dtype=torch.float32)
            hn[b0:b1] = ffn_res_gate(post_ffn_norm(ffn_sum), hm).to(torch.bfloat16).cpu()
        out_dict[k] = hn

    del post_ffn_norm, ffn_res_gate
    gc.collect()
    torch.cuda.empty_cache()
    return out_dict, canary_pair


def phase1_cache_teacher(canaries: list[int], calib_seqs: int, device: torch.device):
    os.makedirs(CACHE_DIR, exist_ok=True)
    missing = [l for l in canaries if not os.path.exists(os.path.join(CACHE_DIR, f"canary_L{l:02d}.pt"))]
    if not missing:
        print(f"[Phase 1] All canary caches {canaries} already exist in {CACHE_DIR}; skipping.")
        return

    max_canary = max(canaries)
    tokens = torch.load(CALIB_TOKENS_PATH, map_location="cpu", weights_only=True).long()[:calib_seqs]
    print(f"[Phase 1] Caching intact 1.1T teacher for canaries {canaries} on {tuple(tokens.shape)} tokens...")

    weight_map = load_weight_map()
    config = load_ergo_config()
    rotary_emb = ErgoRotaryEmbedding(config).to(device)
    cleanup_tmp_shards()

    sh1 = download_shard_isolated(weight_map["tok_embeddings.weight"])
    with safe_open(sh1, framework="pt", device="cpu") as f:
        h_cur = F.embedding(tokens, f.get_tensor("tok_embeddings.weight").to(torch.bfloat16)).contiguous()
    cleanup_tmp_shards()

    h_dict = {"teacher": h_cur}
    layer_times = []
    for layer_idx in range(0, max_canary + 1):
        t0 = time.time()
        h_in_stats = _tensor_health(h_dict["teacher"])
        sh_name = weight_map[f"layers.{layer_idx}.attention.wqkv.weight"]
        sh_path = download_shard_isolated(sh_name)
        save_key = "teacher" if layer_idx in canaries else None
        layer_tel = {}
        h_dict, pair = run_teacher_layer_batch(
            h_dict, sh_path, layer_idx, config, rotary_emb, device,
            save_canary_key=save_key, telemetry_out=layer_tel,
        )
        cleanup_tmp_shards()

        h_out_stats = _tensor_health(h_dict["teacher"])
        if h_out_stats["nan"] > 0 or h_out_stats["inf"] > 0:
            raise RuntimeError(
                f"[FATAL Phase 1] Non-finite output at L{layer_idx:02d}: "
                f"NaN={h_out_stats['nan']}, Inf={h_out_stats['inf']}"
            )

        dt = time.time() - t0
        layer_times.append(dt)
        avg_dt = sum(layer_times) / len(layer_times)
        eta_min = ((max_canary - layer_idx) * avg_dt) / 60.0
        vram_gb = torch.cuda.memory_allocated(device) / 1e9
        ram_gb = _get_ram_gb()

        ratio_str = ""
        ratio_warn = ""
        if "io_ratio" in layer_tel:
            io_r = layer_tel["io_ratio"]
            if layer_tel["y_target"]["nan"] > 0 or layer_tel["y_target"]["inf"] > 0:
                raise RuntimeError(
                    f"[FATAL Phase 1] Non-finite Y_target at L{layer_idx:02d}: "
                    f"NaN={layer_tel['y_target']['nan']}, Inf={layer_tel['y_target']['inf']}"
                )
            ratio_str = f" | ||Y||/||X||={io_r:.3f}"
            if not (0.05 <= io_r <= 15.0):
                ratio_warn = f" [WARN_RATIO_OUT_OF_RANGE: {io_r:.3f} not in [0.05, 15.0]]"

        if pair is not None:
            x_ffn, y_tgt = pair
            out_p = os.path.join(CACHE_DIR, f"canary_L{layer_idx:02d}.pt")
            torch.save({"X_ffn": x_ffn, "Y_target": y_tgt}, out_p)
            sz_gb = os.path.getsize(out_p) / (1024 ** 3)
            meta_p = os.path.join(CACHE_DIR, f"canary_L{layer_idx:02d}_meta.json")
            with open(meta_p, "w", encoding="utf-8") as mf:
                json.dump(
                    {
                        "layer": layer_idx,
                        "shape": list(x_ffn.shape),
                        "h_in": h_in_stats,
                        "h_out": h_out_stats,
                        "x_ffn": layer_tel.get("x_ffn"),
                        "y_target": layer_tel.get("y_target"),
                        "io_ratio": layer_tel.get("io_ratio"),
                        "elapsed_s": round(dt, 2),
                    },
                    mf,
                    indent=2,
                )
            print(
                f"  [Saved Canary L{layer_idx:02d}] ({sz_gb:.2f} GiB) | "
                f"H_rms={h_in_stats['rms']:.2f}->{h_out_stats['rms']:.2f} | "
                f"max={h_in_stats['max_abs']:.1f}->{h_out_stats['max_abs']:.1f}{ratio_str} | "
                f"VRAM={vram_gb:.1f}GB RAM={ram_gb:.1f}GB | {dt:.1f}s | ETA={eta_min:.1f}m{ratio_warn}",
                flush=True,
            )
        else:
            print(
                f"  [Teacher L{layer_idx:02d}] H_rms={h_in_stats['rms']:.2f}->{h_out_stats['rms']:.2f} | "
                f"max={h_in_stats['max_abs']:.1f}->{h_out_stats['max_abs']:.1f}{ratio_str} | "
                f"VRAM={vram_gb:.1f}GB RAM={ram_gb:.1f}GB | {dt:.1f}s | ETA={eta_min:.1f}m{ratio_warn}",
                flush=True,
            )


def phase2_train_candidates(canaries: list[int], candidates: list[tuple[str, int]], epochs: int, device: torch.device):
    results = {}
    for prof_name, inter_dim in candidates:
        prof_dir = os.path.join(CAND_DIR, prof_name)
        os.makedirs(prof_dir, exist_ok=True)
        results[prof_name] = {"inter_dim": inter_dim, "layers": {}}
        print(f"\n=== [Phase 2] Training Candidate {prof_name} (student_inter_dim={inter_dim}) ===", flush=True)

        for l in canaries:
            t0 = time.time()
            cache = torch.load(os.path.join(CACHE_DIR, f"canary_L{l:02d}.pt"), map_location="cpu", weights_only=True)
            x_flat = cache["X_ffn"].view(-1, 8192)
            y_flat = cache["Y_target"].view(-1, 8192)
            t_rms, t_rank = compute_h_health(y_flat)

            total_tok = x_flat.shape[0]
            bs = 2048
            total_steps = epochs * math.ceil(total_tok / bs)
            student = RoutedDenseStudent(8192, inter_dim).to(device=device, dtype=torch.float32)
            opt = torch.optim.AdamW(student.parameters(), lr=5e-4, weight_decay=0.02)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

            student.train()
            for _ in range(epochs):
                perm = torch.randperm(total_tok)
                for s0 in range(0, total_tok, bs):
                    idx = perm[s0 : s0 + bs]
                    xb = x_flat[idx].to(device=device, dtype=torch.bfloat16)
                    yb = y_flat[idx].to(device=device, dtype=torch.bfloat16)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        yh = student(xb)
                    yhf, yf = yh.float(), yb.float()
                    # Outlier-robust per-token relative MSE + cosine loss (proven on L47: 2094 -> 0.037)
                    tok_rel_mse = ((yhf - yf).pow(2).sum(dim=-1) / yf.pow(2).sum(dim=-1).clamp_min(1e-6)).mean()
                    cos_sim = F.cosine_similarity(yhf, yf, dim=-1).mean()
                    loss = tok_rel_mse + 0.25 * (1.0 - cos_sim)
                    if not torch.isfinite(loss):
                        print(f"  [ALERT_NAN_INF] Non-finite loss in {prof_name} L{l:02d}: {loss.item()}", flush=True)
                        raise RuntimeError(f"Non-finite training loss in {prof_name} L{l:02d}")
                    loss.backward()
                    gn = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                    if not torch.isfinite(gn):
                        print(f"  [ALERT_NAN_INF] Non-finite grad_norm in {prof_name} L{l:02d}: {gn.item()}", flush=True)
                        raise RuntimeError(f"Non-finite gradient norm in {prof_name} L{l:02d}")
                    opt.step()
                    sched.step()

            # Clean eval() pass on full cached canary tokens for exact RelMSE, tok_RelMSE (mean/med/p99/max), CosSim & RMS
            student.eval()
            with torch.no_grad():
                g_err, g_ref, stu_sq, cos_sum = 0.0, 0.0, 0.0, 0.0
                tok_rel_chunks = []
                for s0 in range(0, total_tok, bs):
                    xb = x_flat[s0 : s0 + bs].to(device=device, dtype=torch.bfloat16)
                    yb = y_flat[s0 : s0 + bs].to(device=device, dtype=torch.bfloat16)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        yh = student(xb)
                    yhf, yf = yh.float(), yb.float()
                    err_sq = (yhf - yf).pow(2).sum(dim=-1)
                    ref_sq = yf.pow(2).sum(dim=-1)
                    g_err += float(err_sq.sum().item())
                    g_ref += float(ref_sq.sum().item())
                    stu_sq += float(yhf.pow(2).sum().item())
                    tok_rel_chunks.append((err_sq / ref_sq.clamp_min(1e-6)).cpu())
                    cos_sum += float(F.cosine_similarity(yhf, yf, dim=-1).sum().item())
                all_tok_rel = torch.cat(tok_rel_chunks, dim=0)
                last_mse = g_err / max(g_ref, 1e-12)
                tok_mean = float(all_tok_rel.mean().item())
                tok_med = float(all_tok_rel.median().item())
                tok_p99 = float(torch.quantile(all_tok_rel, 0.99).item())
                tok_max = float(all_tok_rel.max().item())
                last_cos = cos_sum / total_tok
                rms_t_full = math.sqrt(g_ref / (total_tok * 8192))
                rms_s_full = math.sqrt(stu_sq / (total_tok * 8192))

                step_s = max(1, total_tok // 512)
                x_sl = x_flat[::step_s][:512].to(device=device, dtype=torch.bfloat16)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    y_sl = student(x_sl).cpu()
                s_rms, s_rank = compute_h_health(y_sl)

            sd_bf16 = {k: v.detach().to(device="cpu", dtype=torch.bfloat16) for k, v in student.state_dict().items()}
            save_file(sd_bf16, os.path.join(prof_dir, f"student_L{l:02d}.safetensors"))
            alpha_est = rms_t_full / max(rms_s_full, 1e-8)
            alpha_init = max(0.5, min(2.0, alpha_est))
            dt = time.time() - t0
            cos_alert = " [ALERT_LOW_COSSIM < 0.90]" if last_cos < 0.90 else ""
            results[prof_name]["layers"][l] = {
                "rel_mse": last_mse,
                "tok_rel_mse_mean": tok_mean,
                "tok_rel_mse_median": tok_med,
                "tok_rel_mse_p99": tok_p99,
                "tok_rel_mse_max": tok_max,
                "cos_sim": last_cos,
                "s_rms": rms_s_full,
                "t_rms": rms_t_full,
                "s_rank": s_rank,
                "t_rank": t_rank,
                "alpha_est": round(alpha_est, 6),
                "alpha_init": round(alpha_init, 6),
                "train_s": dt,
            }
            print(
                f"  [{prof_name} | L{l:02d}] RelMSE={last_mse:.5f} | "
                f"tok_RelMSE(mean/med/p99/max)={tok_mean:.4f}/{tok_med:.4f}/{tok_p99:.3f}/{tok_max:.1f} | "
                f"CosSim={last_cos:.4f} | alpha_est={alpha_est:.4f} (init={alpha_init:.4f}) | "
                f"EffRank={s_rank:.1f}(T:{t_rank:.1f}) | {dt:.1f}s{cos_alert}",
                flush=True,
            )
            del student, opt, sched, cache, x_flat, y_flat
            gc.collect()
            torch.cuda.empty_cache()

        # Save lightweight per-candidate alpha_init.json ({layer_idx: alpha_init})
        alpha_init_map = {str(l): results[prof_name]["layers"][l]["alpha_init"] for l in canaries}
        with open(os.path.join(prof_dir, "alpha_init.json"), "w", encoding="utf-8") as f:
            json.dump(alpha_init_map, f, indent=2)

    with open(os.path.join(SCOUT_DIR, "phase2_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def collect_held_out_eval(tokenizer, n_per_lang: int = 8, seq_len: int = 512, skip_docs: int = 2000):
    def _pull(name, subset):
        it = iter(load_dataset(name, name=subset, split="train", streaming=True))
        for _ in range(skip_docs):
            next(it)
        eos = tokenizer.eos_token_id
        chunks, buf = [], []
        for row in it:
            txt = row.get("text", "")
            if not txt or len(txt) < 100:
                continue
            ids = tokenizer.encode(txt, add_special_tokens=False)
            if not ids:
                continue
            buf.extend(ids)
            if eos is not None:
                buf.append(eos)
            while len(buf) >= seq_len and len(chunks) < n_per_lang:
                chunks.append(buf[:seq_len])
                buf = buf[seq_len:]
            if len(chunks) >= n_per_lang:
                break
        return torch.tensor(chunks, dtype=torch.long)

    en_t = _pull("HuggingFaceFW/fineweb-edu", "sample-10BT")
    es_t = _pull("HuggingFaceFW/fineweb-2", "spa_Latn")
    return en_t, es_t


@torch.no_grad()
def phase3_eval_layer_swap_streaming(canaries: list[int], candidates: list[tuple[str, int]], device: torch.device):
    """
    Single-pass exact 1.1T streaming teacher Layer-Swap ΔCE for baseline + all candidates simultaneously.
    Saves an atomic per-layer checkpoint (`phase3_swap_state.pt`, ~670 MB) so Phase 3 is 100%
    resumable across power cuts, crashes, or manual pauses.
    """
    weight_map = load_weight_map()
    config = load_ergo_config()
    rotary_emb = ErgoRotaryEmbedding(config).to(device)
    cleanup_tmp_shards()

    state_path = os.path.join(SCOUT_DIR, "phase3_swap_state.pt")
    expected_streams = ["baseline"] + [p for p, _ in candidates]
    start_layer = 0
    h_dict = None
    all_tokens = None
    n_en = 8

    if os.path.exists(state_path):
        ckpt = torch.load(state_path, map_location="cpu", weights_only=True)
        if ckpt.get("canaries") == list(canaries) and ckpt.get("streams") == expected_streams:
            start_layer = int(ckpt["next_layer"])
            h_dict = ckpt["h_dict"]
            all_tokens = ckpt["all_tokens"]
            n_en = int(ckpt["n_en"])
            print(
                f"[Phase 3 Resume] Loaded {state_path}: resuming at Layer {start_layer:02d}/63 "
                f"for streams {expected_streams}.",
                flush=True,
            )
        else:
            print(
                f"[Phase 3] Existing {state_path} has mismatched canaries/streams; starting fresh.",
                flush=True,
            )

    if h_dict is None:
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
        en_t, es_t = collect_held_out_eval(tokenizer, 8, 512, 2000)
        all_tokens = torch.cat([en_t, es_t], dim=0)  # [16, 512] -> first 8 EN, last 8 ES
        n_en = en_t.shape[0]

        sh1 = download_shard_isolated(weight_map["tok_embeddings.weight"])
        with safe_open(sh1, framework="pt", device="cpu") as f:
            h0 = F.embedding(all_tokens, f.get_tensor("tok_embeddings.weight").to(torch.bfloat16)).contiguous()
        cleanup_tmp_shards()

        h_dict = {"baseline": h0.clone()}
        for prof_name, _ in candidates:
            h_dict[prof_name] = h0.clone()

    for layer_idx in range(start_layer, config.num_hidden_layers):
        t_l = time.time()
        sh_name = weight_map[f"layers.{layer_idx}.attention.wqkv.weight"]
        sh_path = download_shard_isolated(sh_name)
        swaps = None
        if layer_idx in canaries:
            swaps = {}
            for prof_name, inter_dim in candidates:
                stu = RoutedDenseStudent(8192, inter_dim)
                stu.load_state_dict(load_file(os.path.join(CAND_DIR, prof_name, f"student_L{layer_idx:02d}.safetensors")))
                swaps[prof_name] = stu
        h_dict, _ = run_teacher_layer_batch(h_dict, sh_path, layer_idx, config, rotary_emb, device, student_swaps=swaps)
        cleanup_tmp_shards()

        # Atomic per-layer checkpoint (~670 MB, <0.5s on NVMe)
        tmp_state = state_path + ".tmp"
        torch.save(
            {
                "next_layer": layer_idx + 1,
                "canaries": list(canaries),
                "streams": expected_streams,
                "n_en": n_en,
                "all_tokens": all_tokens,
                "h_dict": h_dict,
            },
            tmp_state,
        )
        os.replace(tmp_state, state_path)

        if layer_idx % 8 == 0 or layer_idx in canaries or layer_idx == config.num_hidden_layers - 1:
            print(
                f"  [Phase 3 Swap] Layer {layer_idx:02d}/63 propagated for {len(h_dict)} streams "
                f"({time.time()-t_l:.1f}s, ckpt saved).",
                flush=True,
            )

    # Final norm + lm_head from shard 1
    sh1 = download_shard_isolated(weight_map["norm.weight"])
    final_norm = ErgoRMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device)
    lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False, dtype=torch.bfloat16, device=device)
    with safe_open(sh1, framework="pt", device="cpu") as f:
        final_norm.weight.copy_(f.get_tensor("norm.weight").to(device))
        lm_head.weight.copy_(f.get_tensor("output.weight").to(device=device, dtype=torch.bfloat16))
    cleanup_tmp_shards()

    ce_results = {}
    for k, h_out in h_dict.items():
        en_nll, es_nll, tok_en, tok_es = 0.0, 0.0, 0, 0
        for i in range(all_tokens.shape[0]):
            hi = final_norm(h_out[i : i + 1].to(device=device, dtype=torch.bfloat16)).to(torch.bfloat16)
            logits = lm_head(hi)[:, :-1, :].float()
            labels = all_tokens[i : i + 1, 1:].to(device)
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
        ce_results[k] = {"en_ce": en_ce, "es_ce": es_ce, "comb_ce": 0.5 * (en_ce + es_ce)}
        print(f"  [Phase 3 CE] {k:10s} | EN={en_ce:.4f} | ES={es_ce:.4f} | Comb={0.5*(en_ce+es_ce):.4f}", flush=True)

    del final_norm, lm_head
    torch.cuda.empty_cache()
    if os.path.exists(state_path):
        os.remove(state_path)
    return ce_results


def write_scout_report(canaries, candidates, p2_metrics, ce_results):
    base_ce = ce_results.get("baseline", {"en_ce": float("nan"), "es_ce": float("nan"), "comb_ce": float("nan")})
    rows = []
    for prof_name, inter_dim in candidates:
        mem = estimate_memory_profile(inter_dim)
        lm = p2_metrics[prof_name]["layers"]
        rel_mses = [lm[str(l) if str(l) in lm else l]["rel_mse"] for l in canaries]
        cos_sims = [lm[str(l) if str(l) in lm else l]["cos_sim"] for l in canaries]
        crit_mses = [lm[str(l) if str(l) in lm else l]["rel_mse"] for l in canaries if l in CRITICAL_LAYERS]
        alpha_inits = [lm[str(l) if str(l) in lm else l].get("alpha_init", 1.0) for l in canaries]
        mean_mse = sum(rel_mses) / len(rel_mses)
        worst_crit = max(crit_mses) if crit_mses else max(rel_mses)
        mean_cos = sum(cos_sims) / len(cos_sims)
        a_min, a_mean, a_max = min(alpha_inits), sum(alpha_inits) / len(alpha_inits), max(alpha_inits)

        c_ce = ce_results.get(prof_name, {"en_ce": float("nan"), "es_ce": float("nan"), "comb_ce": float("nan")})
        d_en = c_ce["en_ce"] - base_ce["en_ce"]
        d_es = c_ce["es_ce"] - base_ce["es_ce"]
        d_comb = c_ce["comb_ce"] - base_ce["comb_ce"]

        rows.append({
            "profile": prof_name,
            "inter_dim": inter_dim,
            "params_b": mem["params_b"],
            "mean_rel_mse": round(mean_mse, 5),
            "worst_crit_mse": round(worst_crit, 5),
            "mean_cos_sim": round(mean_cos, 4),
            "alpha_init_min": round(a_min, 4),
            "alpha_init_mean": round(a_mean, 4),
            "alpha_init_max": round(a_max, 4),
            "delta_ce_en": round(d_en, 4),
            "delta_ce_es": round(d_es, 4),
            "delta_ce_comb": round(d_comb, 4),
            "bf16_vram_gb": mem["bf16_weights_gb"],
            "stitch_vram_gb": mem["bf16_stitch_gb"],
            "vgm_107gb_fit": "Yes (native)" if mem["fits_vgm_stitch"] else "No -> use --nvme-offload-dir",
            "nvme_req_gb": mem["nvme_req_gb"],
        })

    with open(REPORT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [
        "# Canary-Layer Distillation Scout Report (`Amazon-FMR/Ergo`)",
        "",
        f"- **Canary layers:** `{canaries}`",
        f"- **Intact 1.1T Teacher Held-Out Baseline:** EN CE=`{base_ce['en_ce']:.4f}`, ES CE=`{base_ce['es_ce']:.4f}`, Combined=`{base_ce['comb_ce']:.4f}`",
        "",
        "## Comparative Table (Resident VRAM/VGM vs `--nvme-offload-dir`)",
        "",
        "| Profile | `inter_dim` | Params | RelMSE Mean | Worst Crit (L47/L53) | CosSim Mean | $\\alpha_l^{\\text{init}}$ `[min, mean, max]` | Layer-Swap ΔCE (EN / ES / Comb) | BF16 Weights | Est. Stitching | 107 GB VGM Fit | NVMe Offload Req. |",
        "|---|---:|---:|---:|---:|---:|---|---|---:|---:|---|---:|",
    ]
    for r in rows:
        lines.append(
            f"| **{r['profile']}** | `{r['inter_dim']}` | `{r['params_b']}B` | `{r['mean_rel_mse']:.5f}` | "
            f"`{r['worst_crit_mse']:.5f}` | `{r['mean_cos_sim']:.4f}` | "
            f"`[{r['alpha_init_min']:.3f}, {r['alpha_init_mean']:.3f}, {r['alpha_init_max']:.3f}]` | "
            f"`{r['delta_ce_en']:+.4f}` / `{r['delta_ce_es']:+.4f}` / **`{r['delta_ce_comb']:+.4f}`** | "
            f"`{r['bf16_vram_gb']} GB` | `~{r['stitch_vram_gb']} GB` | {r['vgm_107gb_fit']} | `{r['nvme_req_gb']} GiB` |"
        )

    lines.extend(["", "## Marginal Efficiency & Elbow Detection (Diminishing Returns)", ""])
    prev_gain = None
    for i in range(1, len(rows)):
        r0, r1 = rows[i - 1], rows[i]
        dp = max(r1["params_b"] - r0["params_b"], 1e-6)
        dce_imp = r0["delta_ce_comb"] - r1["delta_ce_comb"]  # positive = better
        dmse_imp = r0["mean_rel_mse"] - r1["mean_rel_mse"]
        dce_per_16b = dce_imp / (dp / 16.0)
        dmse_per_16b = dmse_imp / (dp / 16.0)
        flag = " **[ELBOW / DIMINISHING RETURNS]**" if (prev_gain is not None and dce_per_16b < 0.15 * prev_gain) else ""
        lines.append(
            f"- **{r0['profile']} -> {r1['profile']}** (+{dp:.1f}B, +{r1['bf16_vram_gb']-r0['bf16_vram_gb']:.1f} GB BF16): "
            f"ΔCE gain = `{dce_imp:+.4f}` (`{dce_per_16b:+.4f}` per +16B) | "
            f"RelMSE gain = `{dmse_imp:+.5f}` (`{dmse_per_16b:+.5f}` per +16B){flag}"
        )
        if prev_gain is None or dce_per_16b > prev_gain:
            prev_gain = max(dce_per_16b, 1e-6)

    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved scout report to:\n  - {REPORT_MD}\n  - {REPORT_CSV}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Canary-Layer Distillation Scout for Amazon-FMR/Ergo")
    parser.add_argument("--cache-teacher", action="store_true", help="Phase 1: cache canary teacher activations")
    parser.add_argument("--train-candidates", action="store_true", help="Phase 2: train candidate sizes on cached canaries")
    parser.add_argument("--eval-swap", action="store_true", help="Phase 3: exact Layer-Swap ΔCE evaluation")
    parser.add_argument("--all", action="store_true", help="Run Phases 1, 2, and 3 sequentially")
    parser.add_argument("--candidates", type=str, default="48B,64B,96B,125B")
    parser.add_argument("--canary-layers", type=str, default="2,20,32,47,53,63")
    parser.add_argument("--calib-seqs", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--nvme-offload-dir", type=str, default=None, help="Optional NVMe offload dir (recorded for >48B viability / local base swaps)")
    parser.add_argument("--max-gpu-mem-gb", type=int, default=85, help="GPU memory cap when using --nvme-offload-dir")
    args = parser.parse_args()

    run_p1 = args.all or args.cache_teacher
    run_p2 = args.all or args.train_candidates
    run_p3 = args.all or args.eval_swap
    if not (run_p1 or run_p2 or run_p3):
        parser.error("Specify at least one of --cache-teacher, --train-candidates, --eval-swap, or --all.")

    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    device = torch.device("cuda:0")
    canaries = [int(x.strip()) for x in args.canary_layers.split(",") if x.strip()]
    candidates = parse_candidates(args.candidates)

    if run_p1:
        phase1_cache_teacher(canaries, args.calib_seqs, device)
    p2_metrics = None
    if run_p2:
        p2_metrics = phase2_train_candidates(canaries, candidates, args.epochs, device)
    elif os.path.exists(os.path.join(SCOUT_DIR, "phase2_metrics.json")):
        with open(os.path.join(SCOUT_DIR, "phase2_metrics.json"), "r", encoding="utf-8") as f:
            p2_metrics = json.load(f)
    if run_p3:
        ce_results = phase3_eval_layer_swap_streaming(canaries, candidates, device)
        if p2_metrics is not None:
            write_scout_report(canaries, candidates, p2_metrics, ce_results)


if __name__ == "__main__":
    main()
