"""
GPU Micro-Batch & GEMM Profiler for `Ergo-158B-SlimMoE-v4` on AMD Radeon 8060S (`gfx1151`, ROCm).

RUN ONLY WHEN NO OTHER TRAINING JOB (`heal_v4_thinking.py`, etc.) IS HOLDING GPU VRAM!

Features:
  1. Reads exact model dimensions from `ergo-158b-slim-moe-v4/config.json` (zero shards loaded!).
  2. Profiles 1 micro-batch across configurable `(B, T)` shapes (default: `1x512,1x1024,2x512,3x512`)
     using warmup + `torch.cuda.Event(enable_timing=True)` with a single sync per timed block,
     breaking down all 5 audit buckets:
       (a) MXFP4 Experts + MoE Routing (including CSR sync & dequant breakdown)
       (b) Int8Linear Skeleton + FP32 LoRA (r=16)
       (c) Attention SDPA (sliding window 512 vs full NoPE; probes & prints the REAL SDPA backend)
       (d) lm_head (262144 x 8192) + Chunked KL/CE (`ce_chunk=128` vs `256`, current vs fused-LSE)
       (e) Gradient Checkpointing recompute overhead & per-layer activation VRAM
  3. Isolated BF16 vs FP16 GEMM micro-benchmark on the exact model shapes:
       - Experts: M = 16, 32, 48  (8192->512, 512->8192)
       - Skeleton: M = 512, 1024  (8192->10240, 8192->8192, 8192->32768)
       - lm_head: M = 128, 256, 512  (8192->262144)
  4. Optional `--torch-profiler` (Kineto CPU+GPU table) with clean ROCm/Windows fallback.

Example:
  python v4_prep/profile_v4_step_gfx1151.py --configs 1x512,1x1024,2x512,3x512 --iters 5
"""

import argparse
import gc
import json
import os
import sys
import time

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V4_PREP_DIR)
DEFAULT_MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-158b-slim-moe-v4")

sys.path.insert(0, V4_PREP_DIR)


def load_ergo_config(model_dir: str) -> dict:
    cfg_path = os.path.join(model_dir, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_configs(spec: str) -> list[tuple[int, int]]:
    out = []
    for tok in spec.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        b_s, t_s = tok.split("x")
        out.append((int(b_s), int(t_s)))
    return out


def time_cuda_block(fn, warmup: int = 2, iters: int = 5) -> float:
    """Run `fn()` with warmup and time `iters` executions using CUDA/HIP events (1 sync per block). Returns ms/iter."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    ev_start.record()
    for _ in range(iters):
        fn()
    ev_end.record()
    torch.cuda.synchronize()
    return ev_start.elapsed_time(ev_end) / float(iters)


def probe_sdpa_backend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
    enable_gqa: bool,
) -> str:
    """Detect which SDPA backend PyTorch actually dispatches on this ROCm/gfx1151 build."""
    backend_names = {
        0: "ERROR/UNSUPPORTED",
        1: "MATH",
        2: "FLASH_ATTENTION",
        3: "EFFICIENT_ATTENTION",
        4: "CUDNN_ATTENTION",
        5: "OVERRIDEABLE",
    }
    # 1. Try internal _fused_sdp_choice (works on PyTorch 2.x CUDA/ROCm when enable_gqa=False)
    try:
        k_in, v_in = k, v
        if enable_gqa and q.shape[1] != k.shape[1]:
            rep = q.shape[1] // k.shape[1]
            k_in = k[:, :, None, :, :].expand(k.shape[0], k.shape[1], rep, k.shape[2], k.shape[3]).reshape(
                k.shape[0], q.shape[1], k.shape[2], k.shape[3]
            )
            v_in = v[:, :, None, :, :].expand(v.shape[0], v.shape[1], rep, v.shape[2], v.shape[3]).reshape(
                v.shape[0], q.shape[1], v.shape[2], v.shape[3]
            )
        choice = int(torch._C._fused_sdp_choice(q, k_in, v_in, attn_mask, 0.0, is_causal, None, enable_gqa))
        return f"{backend_names.get(choice, f'CODE_{choice}')} (_fused_sdp_choice)"
    except Exception:
        pass

    # 2. Fallback: probe via torch.nn.attention.sdpa_kernel
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        supported = []
        for name, bk in [
            ("FLASH", SDPBackend.FLASH_ATTENTION),
            ("EFFICIENT", SDPBackend.EFFICIENT_ATTENTION),
            ("CUDNN", SDPBackend.CUDNN_ATTENTION),
            ("MATH", SDPBackend.MATH),
        ]:
            try:
                with sdpa_kernel([bk]):
                    _ = F.scaled_dot_product_attention(
                        q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal, enable_gqa=enable_gqa
                    )
                supported.append(name)
            except Exception:
                pass
        return f"probe=[{', '.join(supported)}]"
    except Exception as e:
        return f"probe_failed({type(e).__name__})"


def build_synthetic_mxfp4_experts(cfg: dict, device: torch.device):
    from ergo_v4_modules import ErgoMxfp4Experts, _build_byte_lut

    E = int(cfg["num_experts"])
    H = int(cfg["hidden_size"])
    D = int(cfg["moe_intermediate_size"])
    eps = float(cfg["rms_norm_eps"])

    mod = ErgoMxfp4Experts(E, H, D, rms_norm_eps=eps).to(device)
    with torch.no_grad():
        mod.up_proj.random_(0, 256)
        mod.up_proj_scale.fill_(124)  # 2^-3, well-conditioned non-zero BF16 scale
        mod.down_proj.random_(0, 256)
        mod.down_proj_scale.fill_(124)
        mod.post_expert_norm.weight.fill_(1.0)
        mod.register_buffer("_fp4_lut", _build_byte_lut(device), persistent=False)
    mod.post_expert_norm.weight.requires_grad_(True)
    return mod


def build_synthetic_int8_linear(in_f: int, out_f: int, device: torch.device, with_lora: bool = True, r: int = 16, alpha: float = 32.0):
    from ergo_v4_modules import Int8Linear

    mod = Int8Linear(in_f, out_f).to(device)
    with torch.no_grad():
        mod.weight_int8.random_(-127, 128)
        mod.weight_scale.fill_(0.002)
    if with_lora:
        mod.enable_lora(r=r, alpha=alpha)
    return mod


def profile_bucket_a_mxfp4(cfg: dict, B: int, T: int, device: torch.device, warmup: int, iters: int) -> dict:
    """Bucket (a): MXFP4 Experts + MoE Routing (fwd + bwd, 1 MoE layer)."""
    E = int(cfg["num_experts"])
    K = int(cfg["num_experts_per_tok"])
    H = int(cfg["hidden_size"])
    N = B * T

    experts = build_synthetic_mxfp4_experts(cfg, device)
    router_w = torch.randn((E, H), device=device, dtype=torch.float32) * 0.02
    e_bias = torch.zeros((E,), device=device, dtype=torch.float32)
    scaling = float(cfg["moe_routed_scaling_factor"])

    x_base = torch.randn((N, H), device=device, dtype=torch.bfloat16)
    g_out = torch.randn((N, H), device=device, dtype=torch.bfloat16)

    def _route(x):
        logits = F.linear(x.float(), router_w)
        scores = logits.sigmoid()
        topk_idx = (scores + e_bias).topk(K, sorted=False).indices
        topk_w = scores.gather(1, topk_idx)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20) * scaling).to(x.dtype).float()
        return topk_idx, topk_w

    with torch.no_grad():
        topk_idx_fixed, topk_w_fixed = _route(x_base)
        active_experts = int(torch.unique(topk_idx_fixed).numel())

    def run_fwd():
        x = x_base.detach().requires_grad_(True)
        topk_idx, topk_w = _route(x)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = experts(x, topk_idx, topk_w)
        return y

    def run_fwd_bwd():
        experts.zero_grad(set_to_none=True)
        x = x_base.detach().requires_grad_(True)
        topk_idx, topk_w = _route(x)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = experts(x, topk_idx, topk_w)
        y.backward(g_out)

    # Also measure pure dequant_mxfp4_bf16 cost for 256 experts x 2 matrices (1 pass)
    from ergo_v4_modules import dequant_mxfp4_bf16

    def run_dequant_only():
        with torch.no_grad():
            for e in range(E):
                _ = dequant_mxfp4_bf16(experts.up_proj[e], experts.up_proj_scale[e], experts._fp4_lut)
                _ = dequant_mxfp4_bf16(experts.down_proj[e], experts.down_proj_scale[e], experts._fp4_lut)

    fwd_ms = time_cuda_block(run_fwd, warmup=warmup, iters=iters)
    fwd_bwd_ms = time_cuda_block(run_fwd_bwd, warmup=warmup, iters=iters)
    deq_1pass_ms = time_cuda_block(run_dequant_only, warmup=1, iters=max(2, iters // 2))

    del experts, router_w, e_bias, x_base, g_out, topk_idx_fixed, topk_w_fixed
    torch.cuda.empty_cache()
    return {
        "active_experts": active_experts,
        "fwd_ms_1L": fwd_ms,
        "fwd_bwd_ms_1L": fwd_bwd_ms,
        "bwd_only_ms_1L": max(0.0, fwd_bwd_ms - fwd_ms),
        "dequant_only_1pass_ms_1L": deq_1pass_ms,
        # With GC: 1 fwd + 1 recompute + 1 bwd = fwd + fwd_bwd
        "gc_total_ms_63L": (fwd_ms + fwd_bwd_ms) * 63.0,
    }


def profile_bucket_b_int8_skeleton(cfg: dict, B: int, T: int, device: torch.device, warmup: int, iters: int) -> dict:
    """Bucket (b): Int8Linear Skeleton (4 linears per MoE layer + LoRA r=16 on qkv/o/shared_down)."""
    H = int(cfg["hidden_size"])
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    qkv_out = (n_q + 2 * n_kv) * hd
    sh_inter = int(cfg["shared_intermediate_size"])

    qkv = build_synthetic_int8_linear(H, qkv_out, device, with_lora=True, r=16, alpha=32.0)
    oproj = build_synthetic_int8_linear(H, H, device, with_lora=True, r=16, alpha=32.0)
    sh_up = build_synthetic_int8_linear(H, sh_inter, device, with_lora=False)
    sh_dn = build_synthetic_int8_linear(sh_inter, H, device, with_lora=True, r=16, alpha=32.0)
    mods = [qkv, oproj, sh_up, sh_dn]

    x_base = torch.randn((B, T, H), device=device, dtype=torch.bfloat16)
    g_qkv = torch.randn((B, T, qkv_out), device=device, dtype=torch.bfloat16)
    g_h = torch.randn((B, T, H), device=device, dtype=torch.bfloat16)

    def run_fwd():
        x = x_base.detach().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y1 = qkv(x)
            y2 = oproj(x)
            y3 = sh_dn(F.relu(sh_up(x)).pow(2))
        return y1, y2, y3

    def run_fwd_bwd():
        for m in mods:
            m.zero_grad(set_to_none=True)
        x = x_base.detach().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y1 = qkv(x)
            y2 = oproj(x)
            y3 = sh_dn(F.relu(sh_up(x)).pow(2))
        torch.autograd.backward([y1, y2, y3], [g_qkv, g_h, g_h])

    fwd_ms = time_cuda_block(run_fwd, warmup=warmup, iters=iters)
    fwd_bwd_ms = time_cuda_block(run_fwd_bwd, warmup=warmup, iters=iters)

    del qkv, oproj, sh_up, sh_dn, mods, x_base, g_qkv, g_h
    torch.cuda.empty_cache()
    return {
        "fwd_ms_1L": fwd_ms,
        "fwd_bwd_ms_1L": fwd_bwd_ms,
        "gc_total_ms_64L_approx": (fwd_ms + fwd_bwd_ms) * 65.4,  # L0 dense is ~2.4x a MoE skeleton
    }


def profile_bucket_c_sdpa(cfg: dict, B: int, T: int, device: torch.device, warmup: int, iters: int) -> dict:
    """Bucket (c): Attention SDPA — compares Full NoPE (is_causal=True, GQA) vs Sliding 512 (HF bool 4D mask + repeat_kv)."""
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    sw = int(cfg["local_attention_window"])
    n_rep = n_q // n_kv
    scale = hd ** -0.5

    q_base = torch.randn((B, n_q, T, hd), device=device, dtype=torch.bfloat16)
    k_base = torch.randn((B, n_kv, T, hd), device=device, dtype=torch.bfloat16)
    v_base = torch.randn((B, n_kv, T, hd), device=device, dtype=torch.bfloat16)
    g_out = torch.randn((B, n_q, T, hd), device=device, dtype=torch.bfloat16)

    # Build exact HF sliding window 4D bool mask: (kv <= q) & (kv > q - sw)
    qi = torch.arange(T, device=device)[None, None, :, None]
    ki = torch.arange(T, device=device)[None, None, None, :]
    sw_mask = ((ki <= qi) & (ki > qi - sw)).expand(B, 1, T, T).contiguous()

    # Probe exact backends
    full_backend = probe_sdpa_backend(q_base, k_base, v_base, None, is_causal=True, enable_gqa=True)
    k_rep_probe = k_base[:, :, None, :, :].expand(B, n_kv, n_rep, T, hd).reshape(B, n_q, T, hd)
    v_rep_probe = v_base[:, :, None, :, :].expand(B, n_kv, n_rep, T, hd).reshape(B, n_q, T, hd)
    sw_backend = probe_sdpa_backend(q_base, k_rep_probe, v_rep_probe, sw_mask, is_causal=False, enable_gqa=False)
    del k_rep_probe, v_rep_probe

    def run_full(do_bwd: bool):
        q = q_base.detach().requires_grad_(do_bwd)
        k = k_base.detach().requires_grad_(do_bwd)
        v = v_base.detach().requires_grad_(do_bwd)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, scale=scale, is_causal=True, enable_gqa=True)
        if do_bwd:
            o.backward(g_out)

    def run_sliding_hf(do_bwd: bool):
        q = q_base.detach().requires_grad_(do_bwd)
        k = k_base.detach().requires_grad_(do_bwd)
        v = v_base.detach().requires_grad_(do_bwd)
        kr = k[:, :, None, :, :].expand(B, n_kv, n_rep, T, hd).reshape(B, n_q, T, hd)
        vr = v[:, :, None, :, :].expand(B, n_kv, n_rep, T, hd).reshape(B, n_q, T, hd)
        o = F.scaled_dot_product_attention(q, kr, vr, attn_mask=sw_mask, dropout_p=0.0, scale=scale, is_causal=False)
        if do_bwd:
            o.backward(g_out)

    full_fwd = time_cuda_block(lambda: run_full(False), warmup=warmup, iters=iters)
    full_fb = time_cuda_block(lambda: run_full(True), warmup=warmup, iters=iters)
    sw_fwd = time_cuda_block(lambda: run_sliding_hf(False), warmup=warmup, iters=iters)
    sw_fb = time_cuda_block(lambda: run_sliding_hf(True), warmup=warmup, iters=iters)

    # 16 full layers + 48 sliding layers (with GC: fwd + fwd_bwd)
    gc_hf_64L = 16.0 * (full_fwd + full_fb) + 48.0 * (sw_fwd + sw_fb)
    gc_all_causal_64L = 64.0 * (full_fwd + full_fb)

    del q_base, k_base, v_base, g_out, sw_mask
    torch.cuda.empty_cache()
    return {
        "full_backend": full_backend,
        "sliding_hf_backend": sw_backend,
        "full_fwd_ms_1L": full_fwd,
        "full_fb_ms_1L": full_fb,
        "sliding_hf_fwd_ms_1L": sw_fwd,
        "sliding_hf_fb_ms_1L": sw_fb,
        "gc_hf_total_ms_64L": gc_hf_64L,
        "gc_fixed_mask_none_ms_64L": gc_all_causal_64L if T <= sw else None,
    }


def profile_bucket_d_lm_head(cfg: dict, B: int, T: int, device: torch.device, warmup: int, iters: int) -> dict:
    """Bucket (d): lm_head (262144 x 8192 BF16) + Chunked KL/CE (chunk=128 vs 256, current vs single-LSE sync-free)."""
    V = int(cfg["vocab_size"])
    H = int(cfg["hidden_size"])
    T_pred = T - 1
    K_top = 64

    w_lm = torch.randn((V, H), device=device, dtype=torch.bfloat16) * 0.01
    h_base = torch.randn((B, T_pred, H), device=device, dtype=torch.bfloat16)
    labels = torch.randint(0, V, (B, T_pred), device=device, dtype=torch.long)
    t_idx = torch.randint(0, V, (B, T_pred, K_top), device=device, dtype=torch.long)
    t_lg = torch.randn((B, T_pred, K_top), device=device, dtype=torch.float32)
    t_lse = torch.logsumexp(t_lg, dim=-1) + 0.5
    n_pred = B * T_pred

    def run_current_kl_ce(chunk: int, with_item_syncs: bool):
        h_leaf = h_base.detach().requires_grad_(True)
        acc = 0.0
        for c0 in range(0, T_pred, chunk):
            c1 = min(c0 + chunk, T_pred)
            h_c = h_leaf[:, c0:c1, :]
            logits_s = F.linear(h_c, w_lm).float()
            lbl_c = labels[:, c0:c1]
            ce_sum_c = F.cross_entropy(logits_s.reshape(-1, V), lbl_c.reshape(-1), reduction="sum")

            idx_c = t_idx[:, c0:c1, :]
            lg_t_c = t_lg[:, c0:c1, :]
            lse_t_c = t_lse[:, c0:c1]
            log_p_t = lg_t_c - lse_t_c.unsqueeze(-1)
            p_t = torch.exp(log_p_t)
            p_tail_t = (1.0 - p_t.sum(dim=-1)).clamp(min=0.0)

            lse_s = torch.logsumexp(logits_s, dim=-1)
            log_p_s = logits_s.gather(-1, idx_c) - lse_s.unsqueeze(-1)
            p_s = torch.exp(log_p_s)
            p_tail_s = (1.0 - p_s.sum(dim=-1)).clamp(min=1e-7)

            kl_top64 = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
            kl_tail = torch.where(
                p_tail_t > 1e-12,
                p_tail_t * (torch.log(p_tail_t.clamp(min=1e-12)) - torch.log(p_tail_s)),
                torch.zeros_like(p_tail_t),
            )
            kl_sum_c = (kl_top64 + kl_tail).sum()
            loss_c = (0.7 * kl_sum_c + 0.3 * ce_sum_c) / float(n_pred * 4)
            if with_item_syncs:
                acc += float(loss_c.detach().item()) + float(kl_sum_c.detach().item()) + float(ce_sum_c.detach().item())
            loss_c.backward()
        return acc

    def run_fused_lse_kl_ce(chunk: int):
        """Flattened [B*T_pred, H] single logsumexp pass (no redundant F.cross_entropy) + zero per-chunk .item() syncs."""
        flat_h = h_base.reshape(-1, H).detach().requires_grad_(True)
        flat_lbl = labels.reshape(-1)
        flat_idx = t_idx.reshape(-1, K_top)
        flat_lg = t_lg.reshape(-1, K_top)
        flat_lse = t_lse.reshape(-1)
        for c0 in range(0, n_pred, chunk):
            c1 = min(c0 + chunk, n_pred)
            h_c = flat_h[c0:c1]
            logits_s = F.linear(h_c, w_lm).float()
            lbl_c = flat_lbl[c0:c1]

            lse_s = torch.logsumexp(logits_s, dim=-1)
            valid = lbl_c != -100
            safe_y = lbl_c.clamp(min=0)
            ce_tok = lse_s - logits_s.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
            ce_sum_c = torch.where(valid, ce_tok, torch.zeros_like(ce_tok)).sum()

            idx_c = flat_idx[c0:c1]
            lg_t_c = flat_lg[c0:c1]
            lse_t_c = flat_lse[c0:c1]
            log_p_t = lg_t_c - lse_t_c.unsqueeze(-1)
            p_t = torch.exp(log_p_t)
            p_tail_t = (1.0 - p_t.sum(dim=-1)).clamp(min=0.0)

            log_p_s = logits_s.gather(-1, idx_c) - lse_s.unsqueeze(-1)
            p_s = torch.exp(log_p_s)
            p_tail_s = (1.0 - p_s.sum(dim=-1)).clamp(min=1e-7)

            kl_top64 = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
            kl_tail = torch.where(
                p_tail_t > 1e-12,
                p_tail_t * (torch.log(p_tail_t.clamp(min=1e-12)) - torch.log(p_tail_s)),
                torch.zeros_like(p_tail_t),
            )
            loss_c = (0.7 * (kl_top64 + kl_tail).sum() + 0.3 * ce_sum_c) / float(n_pred * 4)
            loss_c.backward()

    # Keep B*chunk <= 256 for unflattened baseline; flattened fused_LSE uses exact 128/256 token chunks!
    c128 = max(32, 128 // B)
    ms_cur_128 = time_cuda_block(lambda: run_current_kl_ce(c128, with_item_syncs=True), warmup=1, iters=iters)
    ms_fused_128 = time_cuda_block(lambda: run_fused_lse_kl_ce(128), warmup=1, iters=iters)
    ms_fused_256 = time_cuda_block(lambda: run_fused_lse_kl_ce(256), warmup=1, iters=iters)

    del w_lm, h_base, labels, t_idx, t_lg, t_lse
    torch.cuda.empty_cache()
    return {
        "chunk_128_eff": 128,
        "chunk_256_eff": 256,
        "current_c128_ms": ms_cur_128,
        "fused_lse_c128_ms": ms_fused_128,
        "fused_lse_c256_ms": ms_fused_256,
    }


def profile_bucket_e_gc_layer(cfg: dict, B: int, T: int, device: torch.device, warmup: int, iters: int) -> dict:
    """Bucket (e): Full synthetic ErgoDecoderLayer (MoE, sliding) comparing GC=OFF vs GC=ON (use_reentrant=False)."""
    from transformers.models.ergo.configuration_ergo import ErgoConfig
    from transformers.models.ergo.modeling_ergo import ErgoDecoderLayer, ErgoRotaryEmbedding
    from ergo_v4_modules import ErgoMxfp4Experts, Int8Linear, _build_byte_lut

    raw = dict(cfg)
    raw.pop("ergo_v4_format", None)
    raw.pop("quantization_config", None)
    ecfg = ErgoConfig(**raw)
    ecfg._attn_implementation = "sdpa"

    layer = ErgoDecoderLayer(ecfg, layer_idx=1)  # sliding_attention + sparse MoE
    layer.mlp.experts = ErgoMxfp4Experts(ecfg.num_experts, ecfg.hidden_size, ecfg.moe_intermediate_size, rms_norm_eps=ecfg.rms_norm_eps)
    layer.self_attn.qkv_proj = Int8Linear(layer.self_attn.qkv_proj.in_features, layer.self_attn.qkv_proj.out_features)
    layer.self_attn.o_proj = Int8Linear(layer.self_attn.o_proj.in_features, layer.self_attn.o_proj.out_features)
    layer.mlp.shared_experts.up_proj = Int8Linear(layer.mlp.shared_experts.up_proj.in_features, layer.mlp.shared_experts.up_proj.out_features)
    layer.mlp.shared_experts.down_proj = Int8Linear(layer.mlp.shared_experts.down_proj.in_features, layer.mlp.shared_experts.down_proj.out_features)
    layer.to(device)

    with torch.no_grad():
        for m in [layer.self_attn.qkv_proj, layer.self_attn.o_proj, layer.mlp.shared_experts.up_proj, layer.mlp.shared_experts.down_proj]:
            m.weight_int8.random_(-127, 128)
            m.weight_scale.fill_(0.002)
        layer.mlp.experts.up_proj.random_(0, 256)
        layer.mlp.experts.up_proj_scale.fill_(124)
        layer.mlp.experts.down_proj.random_(0, 256)
        layer.mlp.experts.down_proj_scale.fill_(124)
        layer.mlp.experts.register_buffer("_fp4_lut", _build_byte_lut(device), persistent=False)

    for p in layer.parameters():
        p.requires_grad_(False)
    for ap in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.shared_experts.down_proj"):
        layer.get_submodule(ap).enable_lora(r=16, alpha=32.0)
    layer.mlp.experts.post_expert_norm.weight.requires_grad_(True)

    rotary = ErgoRotaryEmbedding(ecfg).to(device)
    x_base = torch.randn((B, T, ecfg.hidden_size), device=device, dtype=torch.bfloat16)
    g_out = torch.randn((B, T, ecfg.hidden_size), device=device, dtype=torch.bfloat16)
    pos_ids = torch.arange(T, device=device).unsqueeze(0)
    pos_emb = rotary(x_base, pos_ids, "sliding_attention")

    # Build HF sliding mask if T >= sw
    sw = int(cfg["local_attention_window"])
    qi = torch.arange(T, device=device)[None, None, :, None]
    ki = torch.arange(T, device=device)[None, None, None, :]
    sw_mask = ((ki <= qi) & (ki > qi - sw)).expand(B, 1, T, T).contiguous() if T >= sw else None

    def run_no_gc():
        layer.zero_grad(set_to_none=True)
        x = x_base.detach().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = layer(x, position_embeddings=pos_emb, attention_mask=sw_mask)
        y.backward(g_out)

    def run_with_gc():
        layer.zero_grad(set_to_none=True)
        x = x_base.detach().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = torch.utils.checkpoint.checkpoint(
                lambda h: layer(h, position_embeddings=pos_emb, attention_mask=sw_mask),
                x,
                use_reentrant=False,
            )
        y.backward(g_out)

    # Measure activation VRAM delta of 1 layer without GC
    gc.collect()
    torch.cuda.empty_cache()
    base_alloc = torch.cuda.memory_allocated(device)
    x_tmp = x_base.detach().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y_tmp = layer(x_tmp, position_embeddings=pos_emb, attention_mask=sw_mask)
    torch.cuda.synchronize()
    act_mib_no_gc = (torch.cuda.memory_allocated(device) - base_alloc) / (1024 ** 2)
    del x_tmp, y_tmp
    torch.cuda.empty_cache()

    ms_no_gc = time_cuda_block(run_no_gc, warmup=warmup, iters=iters)
    ms_gc = time_cuda_block(run_with_gc, warmup=warmup, iters=iters)
    recompute_ms = max(0.0, ms_gc - ms_no_gc)

    del layer, rotary, x_base, g_out, pos_ids, pos_emb, sw_mask
    torch.cuda.empty_cache()
    return {
        "layer_no_gc_ms": ms_no_gc,
        "layer_with_gc_ms": ms_gc,
        "recompute_overhead_ms_1L": recompute_ms,
        "recompute_pct": 100.0 * recompute_ms / max(ms_gc, 1e-6),
        "projected_64L_gc_s": (ms_gc * 64.0) / 1000.0,
        "act_mib_per_layer_no_gc": act_mib_no_gc,
    }


def run_gemm_bf16_vs_fp16(cfg: dict, device: torch.device, warmup: int, iters: int):
    """Isolated BF16 vs FP16 GEMM benchmark on exact Ergo-158B-SlimMoE-v4 shapes."""
    H = int(cfg["hidden_size"])
    D = int(cfg["moe_intermediate_size"])
    qkv_out = (int(cfg["num_attention_heads"]) + 2 * int(cfg["num_key_value_heads"])) * int(cfg["head_dim"])
    dense_inter = int(cfg["first_dense_intermediate_size"])
    V = int(cfg["vocab_size"])

    shapes = [
        ("expert_up_M16", 16, H, D),
        ("expert_up_M32", 32, H, D),
        ("expert_up_M48", 48, H, D),
        ("expert_dn_M16", 16, D, H),
        ("expert_dn_M32", 32, D, H),
        ("expert_dn_M48", 48, D, H),
        ("skel_qkv_M512", 512, H, qkv_out),
        ("skel_qkv_M1024", 1024, H, qkv_out),
        ("skel_o_sh_M512", 512, H, H),
        ("skel_o_sh_M1024", 1024, H, H),
        ("L0_dense_up_M512", 512, H, dense_inter),
        ("lm_head_M128", 128, H, V),
        ("lm_head_M256", 256, H, V),
        ("lm_head_M512", 512, H, V),
    ]

    print("\n=== Isolated GEMM Benchmark: BF16 vs FP16 (ROCm / gfx1151) ===", flush=True)
    print(f"{'Shape':20s} | {'M':>5s} {'K':>6s} {'N':>7s} | {'BF16 ms':>8s} {'TFLOP/s':>8s} {'GB/s':>7s} | {'FP16 ms':>8s} {'TFLOP/s':>8s} | {'FP16/BF16':>9s}", flush=True)
    print("-" * 108, flush=True)

    results = []
    for name, M, K, N in shapes:
        flops = 2.0 * M * K * N
        # 2 bytes per element (A + B + C)
        bytes_moved = 2.0 * (M * K + K * N + M * N)

        row = {"name": name, "M": M, "K": K, "N": N}
        for dt_name, dt in [("bf16", torch.bfloat16), ("fp16", torch.float16)]:
            a = torch.randn((M, K), device=device, dtype=dt)
            b = torch.randn((N, K), device=device, dtype=dt)
            ms = time_cuda_block(lambda: F.linear(a, b), warmup=warmup, iters=iters)
            row[f"{dt_name}_ms"] = ms
            row[f"{dt_name}_tflops"] = flops / (ms * 1e-3) / 1e12
            row[f"{dt_name}_gbs"] = bytes_moved / (ms * 1e-3) / 1e9
            del a, b
        torch.cuda.empty_cache()

        ratio = row["bf16_ms"] / max(row["fp16_ms"], 1e-9)
        row["fp16_speedup"] = ratio
        results.append(row)
        print(
            f"{name:20s} | {M:5d} {K:6d} {N:7d} | {row['bf16_ms']:8.3f} {row['bf16_tflops']:8.2f} {row['bf16_gbs']:7.1f} | "
            f"{row['fp16_ms']:8.3f} {row['fp16_tflops']:8.2f} | {ratio:8.2f}x",
            flush=True,
        )
    return results


def run_optional_torch_profiler(cfg: dict, device: torch.device):
    """Run a short torch.profiler capture on 1 MoE layer (B=1, T=512) with clean ROCm/Windows fallback."""
    print("\n=== Optional torch.profiler Capture (1 MoE Layer, B=1, T=512) ===", flush=True)
    try:
        from torch.profiler import ProfilerActivity, profile

        experts = build_synthetic_mxfp4_experts(cfg, device)
        H = int(cfg["hidden_size"])
        E = int(cfg["num_experts"])
        K = int(cfg["num_experts_per_tok"])
        x = torch.randn((512, H), device=device, dtype=torch.bfloat16, requires_grad=True)
        topk_idx = torch.randint(0, E, (512, K), device=device, dtype=torch.long)
        topk_w = torch.full((512, K), 1.0 / K, device=device, dtype=torch.float32)
        g = torch.randn((512, H), device=device, dtype=torch.bfloat16)

        # Warmup
        y = experts(x, topk_idx, topk_w)
        y.backward(g)
        torch.cuda.synchronize()

        acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
        with profile(activities=acts, record_shapes=False) as prof:
            experts.zero_grad(set_to_none=True)
            x2 = x.detach().requires_grad_(True)
            y2 = experts(x2, topk_idx, topk_w)
            y2.backward(g)
            torch.cuda.synchronize()

        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20), flush=True)
        del experts, x, x2, y, y2, topk_idx, topk_w, g
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"[torch.profiler fallback] Kineto/ROCm profiler unavailable on this runtime ({type(e).__name__}: {e}).", flush=True)
        print("  -> CUDA/HIP Event timings above are unaffected and accurate.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Profile Ergo-158B-SlimMoE-v4 micro-batch buckets & GEMMs on gfx1151")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--configs", type=str, default="1x512,1x1024,2x512,3x512", help="Comma-separated BxT shapes")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--gemm-iters", type=int, default=20)
    parser.add_argument("--skip-gemm", action="store_true")
    parser.add_argument("--torch-profiler", action="store_true", help="Also run short torch.profiler capture (with ROCm fallback)")
    parser.add_argument("--out-json", type=str, default=os.path.join(V4_PREP_DIR, "profile_v4_step_gfx1151_results.json"))
    args = parser.parse_args()

    assert torch.cuda.is_available(), "ROCm/CUDA GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info(device)
    print(
        f"=== Ergo-158B-SlimMoE-v4 GPU Profiler | {props.name} | "
        f"Torch {torch.__version__} (HIP {getattr(torch.version, 'hip', 'N/A')}) | "
        f"Free VRAM: {free_b/1024**3:.2f} / {total_b/1024**3:.2f} GiB ===",
        flush=True,
    )
    if free_b < 10 * (1024 ** 3):
        print("[WARNING] Less than 10 GiB free VRAM! Make sure no other training job is running before profiling.", flush=True)

    cfg = load_ergo_config(args.model_dir)
    configs = parse_configs(args.configs)
    report = {
        "gpu": props.name,
        "torch_version": torch.__version__,
        "hip_version": getattr(torch.version, "hip", None),
        "model_dims": {
            "num_hidden_layers": cfg["num_hidden_layers"],
            "hidden_size": cfg["hidden_size"],
            "num_experts": cfg["num_experts"],
            "num_experts_per_tok": cfg["num_experts_per_tok"],
            "moe_intermediate_size": cfg["moe_intermediate_size"],
            "local_attention_window": cfg["local_attention_window"],
            "vocab_size": cfg["vocab_size"],
        },
        "microbatch_profiles": {},
        "gemm_bf16_vs_fp16": [],
    }

    t0 = time.time()
    for B, T in configs:
        tag = f"B{B}_T{T}"
        print(f"\n==================== Profiling Micro-Batch {tag} (N={B*T} tokens) ====================", flush=True)
        a_res = profile_bucket_a_mxfp4(cfg, B, T, device, warmup=args.warmup, iters=args.iters)
        b_res = profile_bucket_b_int8_skeleton(cfg, B, T, device, warmup=args.warmup, iters=args.iters)
        c_res = profile_bucket_c_sdpa(cfg, B, T, device, warmup=args.warmup, iters=args.iters)
        d_res = profile_bucket_d_lm_head(cfg, B, T, device, warmup=args.warmup, iters=args.iters)
        e_res = profile_bucket_e_gc_layer(cfg, B, T, device, warmup=args.warmup, iters=args.iters)

        print(
            f"  [a] MXFP4 Experts (1L, active={a_res['active_experts']}/256): "
            f"fwd={a_res['fwd_ms_1L']:.1f}ms | fwd+bwd={a_res['fwd_bwd_ms_1L']:.1f}ms | "
            f"deq_only(1pass)={a_res['dequant_only_1pass_ms_1L']:.1f}ms | "
            f"63L(GC)={a_res['gc_total_ms_63L']/1000:.2f}s",
            flush=True,
        )
        print(
            f"  [b] Int8Linear Skeleton (1L, 4 linears + LoRA): "
            f"fwd={b_res['fwd_ms_1L']:.1f}ms | fwd+bwd={b_res['fwd_bwd_ms_1L']:.1f}ms | "
            f"64L(GC)~={b_res['gc_total_ms_64L_approx']/1000:.2f}s",
            flush=True,
        )
        print(
            f"  [c] Attention SDPA: full_backend={c_res['full_backend']} | sliding_hf_backend={c_res['sliding_hf_backend']}\n"
            f"      full(1L): fwd={c_res['full_fwd_ms_1L']:.2f}ms fb={c_res['full_fb_ms_1L']:.2f}ms | "
            f"sliding_HF(1L): fwd={c_res['sliding_hf_fwd_ms_1L']:.2f}ms fb={c_res['sliding_hf_fb_ms_1L']:.2f}ms | "
            f"64L(GC)={c_res['gc_hf_total_ms_64L']/1000:.2f}s"
            + (
                f" (with mask=None fix: {c_res['gc_fixed_mask_none_ms_64L']/1000:.2f}s)"
                if c_res["gc_fixed_mask_none_ms_64L"] is not None
                else ""
            ),
            flush=True,
        )
        print(
            f"  [d] lm_head + KL/CE: cur(c={d_res['chunk_128_eff']}, syncs)={d_res['current_c128_ms']:.1f}ms | "
            f"fused_LSE(c={d_res['chunk_128_eff']})={d_res['fused_lse_c128_ms']:.1f}ms | "
            f"fused_LSE(c={d_res['chunk_256_eff']})={d_res['fused_lse_c256_ms']:.1f}ms",
            flush=True,
        )
        print(
            f"  [e] Full Layer + GC (1L): no_gc={e_res['layer_no_gc_ms']:.1f}ms | with_gc={e_res['layer_with_gc_ms']:.1f}ms | "
            f"recompute=+{e_res['recompute_overhead_ms_1L']:.1f}ms ({e_res['recompute_pct']:.1f}%) | "
            f"64L(GC)={e_res['projected_64L_gc_s']:.2f}s | act_no_gc={e_res['act_mib_per_layer_no_gc']:.1f} MiB/L",
            flush=True,
        )
        mb_total_s = e_res["projected_64L_gc_s"] + d_res["current_c128_ms"] / 1000.0
        print(
            f"  --> Projected 1 micro-batch ({tag}): {mb_total_s:.2f}s ({(B*T)/max(mb_total_s,1e-6):.2f} tok/s)",
            flush=True,
        )

        report["microbatch_profiles"][tag] = {
            "bucket_a_mxfp4": a_res,
            "bucket_b_int8": b_res,
            "bucket_c_sdpa": c_res,
            "bucket_d_lm_head": d_res,
            "bucket_e_gc": e_res,
            "projected_microbatch_s": mb_total_s,
            "projected_tok_per_s": (B * T) / max(mb_total_s, 1e-6),
        }

    if not args.skip_gemm:
        report["gemm_bf16_vs_fp16"] = run_gemm_bf16_vs_fp16(cfg, device, warmup=args.warmup, iters=args.gemm_iters)

    if args.torch_profiler:
        run_optional_torch_profiler(cfg, device)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nDone in {time.time()-t0:.1f}s. Saved JSON -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
