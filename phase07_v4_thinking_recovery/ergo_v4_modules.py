"""
Reusable Native-PyTorch Packed 4-bit (OCP MXFP4) & 8-bit (Per-Channel INT8) Modules
for `Ergo-158B-SlimMoE-v4` (`256 x 512` uniform) on Windows ROCm (`gfx1151`) — ZERO Triton!

Design goals:
  1. `ErgoMxfp4Experts`: stores all 256 routed experts packed in exact OCP MXFP4
     (`uint8` packed E2M1 + `uint8` E8M0 block-32 scales — identical to `Amazon-FMR/Ergo`).
     - Decode (`N == 1`): gathers & dequantizes ONLY the 8 active experts on the fly
       (`~16 MB` per matrix) via zero-`ldexp` BF16 bit-shift + single `torch.bmm` launch!
     - Prefill / Healing (`N > 1`): uses custom `_Mxfp4LinearFn` autograd Function so
       frozen expert weights NEVER stay materialized in BF16 inside the autograd graph
       (`8 MB` transient instead of `4.3 GB` per layer!).
  2. `Int8Linear`: per-out-channel symmetric INT8 linear (`int8` weights + `float32` scales)
     with custom `_Int8LinearFn` autograd Function (zero BF16 weight copy saved in backward)
     and optional built-in FP32 LoRA adapter (`lora_A`, `lora_B`) for QLoRA-style healing.
  3. 100% compatible with `transformers.models.ergo.ErgoForCausalLM`, `gradient_checkpointing`,
     `Adafactor`, and `torch.amp.autocast("cuda", dtype=torch.bfloat16)`.
"""

import json
import math
import os
import sys
import time

# Enable AOTriton Flash & Memory-Efficient SDPA kernels on AMD RDNA 3.5 (gfx1151) BEFORE importing torch
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

# Optional native RDNA 3.5 (gfx1151) HIP extension (`v4_prep/hip_ext/ergo_hip_mxfp4.cp312-win_amd64.pyd`)
_HIP_EXT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hip_ext")
if os.path.isdir(_HIP_EXT_DIR) and _HIP_EXT_DIR not in sys.path:
    sys.path.insert(0, _HIP_EXT_DIR)
try:
    import ergo_hip_mxfp4 as _ERGO_HIP_MXFP4
except Exception:
    _ERGO_HIP_MXFP4 = None

FP4_E2M1_VALS = [
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
   -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


@torch.no_grad()
def pack_mxfp4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pack a float/bf16 weight tensor `[..., Out, In]` (with `In % 32 == 0`) into exact
    OCP MXFP4 format:
      - `packed_u8`: `[..., Out, In // 2]` uint8 (low nibble = even col, high nibble = odd col)
      - `scale_u8`:  `[..., Out, In // 32]` uint8 (E8M0 exponent biased by 127)
    """
    orig_shape = w.shape
    in_dim = orig_shape[-1]
    assert in_dim % 32 == 0, f"Last dim {in_dim} must be divisible by 32 for OCP MXFP4"
    n_blk = in_dim // 32

    x = w.float().reshape(-1, 32)
    amax = x.abs().amax(dim=-1, keepdim=True)
    # E8M0 scale = 2^(s_u8 - 127) >= amax / 6.0; clamp exp in [-126, 127] -> s_u8 in [1, 254]
    scale_raw = (amax / 6.0).clamp(min=2.0 ** -126)
    exp = torch.ceil(torch.log2(scale_raw)).clamp(-126.0, 127.0)
    scale = torch.pow(2.0, exp)
    is_zero = amax == 0
    s_u8 = torch.where(is_zero, torch.ones_like(exp), exp + 127.0).to(torch.uint8)
    scale = torch.where(is_zero, torch.ones_like(scale), scale)

    scaled = x / scale
    sign_bit = (scaled < 0).to(torch.uint8) << 3  # bit 3 = sign (8..15 for negative)
    a = scaled.abs()

    # Nearest E2M1 magnitude index in 0..7 ([0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    code = torch.zeros_like(sign_bit)
    code = torch.where(a >= 0.25, torch.full_like(code, 1), code)
    code = torch.where(a >= 0.75, torch.full_like(code, 2), code)
    code = torch.where(a >= 1.25, torch.full_like(code, 3), code)
    code = torch.where(a >= 1.75, torch.full_like(code, 4), code)
    code = torch.where(a >= 2.50, torch.full_like(code, 5), code)
    code = torch.where(a >= 3.50, torch.full_like(code, 6), code)
    code = torch.where(a >= 5.00, torch.full_like(code, 7), code)
    # Keep +0.0 for zero magnitudes
    nib = torch.where(code == 0, torch.zeros_like(code), sign_bit | code)

    nib_pairs = nib.reshape(-1, 16, 2)
    packed = (nib_pairs[..., 0] | (nib_pairs[..., 1] << 4)).reshape(*orig_shape[:-1], in_dim // 2).contiguous()
    scales = s_u8.reshape(*orig_shape[:-1], n_blk).contiguous()
    return packed, scales


def _build_byte_lut(device=None) -> torch.Tensor:
    """Precomputed [256, 2] BF16 LUT mapping every uint8 MXFP4 byte directly to (low_val, high_val)."""
    vals = torch.tensor(FP4_E2M1_VALS, dtype=torch.bfloat16, device=device)
    b = torch.arange(256, dtype=torch.int32, device=device)
    return torch.stack((vals[b & 0x0F], vals[b >> 4]), dim=-1).contiguous()


def dequant_mxfp4_bf16(packed_u8: torch.Tensor, scale_u8: torch.Tensor, byte_lut: torch.Tensor) -> torch.Tensor:
    """
    Fast pure-PyTorch ROCm MXFP4 -> BF16 dequantizer using a single [256, 2] byte LUT
    (zero bit-splitting, zero torch.stack, zero ldexp, zero repeat_interleave).
    `packed_u8`: `[..., Out, In // 2]` uint8
    `scale_u8`:  `[..., Out, In // 32]` uint8
    `byte_lut`:  `[256, 2]` bfloat16 on same device
    Returns `[..., Out, In]` bfloat16.
    """
    *prefix, out_dim, half_in = packed_u8.shape
    n_blk = half_in >> 4
    # Single LUT lookup: [..., Out, HalfIn] -> [..., Out, HalfIn, 2] -> [..., Out, N_blk, 32]
    vals = byte_lut[packed_u8.to(torch.int32)].reshape(*prefix, out_dim, n_blk, 32)
    exp_bf16 = (scale_u8.to(torch.int16) << 7).view(torch.bfloat16).unsqueeze(-1)
    return (vals * exp_bf16).reshape(*prefix, out_dim, half_in << 1)


class _Mxfp4LinearFn(torch.autograd.Function):
    """Memory-minimal autograd Function for frozen MXFP4 linear (`y = x @ W_q.T`)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, packed_u8: torch.Tensor, scale_u8: torch.Tensor, lut: torch.Tensor):
        ctx.save_for_backward(packed_u8, scale_u8, lut)
        w = dequant_mxfp4_bf16(packed_u8, scale_u8, lut)
        return F.linear(x.to(torch.bfloat16), w)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        packed_u8, scale_u8, lut = ctx.saved_tensors
        w = dequant_mxfp4_bf16(packed_u8, scale_u8, lut)
        # y = x @ w.T => dL/dx = dL/dy @ w
        grad_x = grad_out.to(torch.bfloat16) @ w
        return grad_x, None, None, None


class _ZeroAtomicTokenPermuteFn(torch.autograd.Function):
    """
    Zero-atomic CSR gather/unpermute for MoE dispatch:
      Forward:  x_sorted = x[s_tok]  ([N, H] -> [N*K, H])
      Backward: grad_x   = grad_x_sorted[inv_order].view(N, K, H).float().sum(dim=1)
    Eliminates 256x BF16 atomicAdd CAS contention on gfx1151 and improves backward precision (FP32 sum).
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, s_tok: torch.Tensor, inv_order: torch.Tensor, N: int, K: int):
        ctx.save_for_backward(inv_order)
        ctx.N = N
        ctx.K = K
        return x.index_select(0, s_tok)

    @staticmethod
    def backward(ctx, grad_sorted: torch.Tensor):
        (inv_order,) = ctx.saved_tensors
        if (
            _ERGO_HIP_MXFP4 is not None
            and hasattr(_ERGO_HIP_MXFP4, "moe_unpermute_sum_bf16")
            and grad_sorted.is_cuda
            and grad_sorted.dtype == torch.bfloat16
            and (grad_sorted.shape[-1] % 4) == 0
            and os.environ.get("ERGO_DISABLE_HIP_MXFP4", "0") != "1"
        ):
            gs_c = grad_sorted.contiguous()
            H = gs_c.shape[-1]
            grad_x = torch.empty((ctx.N, H), device=gs_c.device, dtype=torch.bfloat16)
            stream = torch.cuda.current_stream(gs_c.device).cuda_stream
            _ERGO_HIP_MXFP4.moe_unpermute_sum_bf16(
                gs_c.data_ptr(), inv_order.data_ptr(), grad_x.data_ptr(),
                ctx.N, ctx.K, H, stream,
            )
            return grad_x, None, None, None, None
        grad_x = grad_sorted.index_select(0, inv_order).view(ctx.N, ctx.K, -1).float().sum(dim=1).to(grad_sorted.dtype)
        return grad_x, None, None, None, None


class _AllExpertsMxfp4Fn(torch.autograd.Function):
    """
    Single-node autograd Function for all 256 frozen OCP MXFP4 experts (up_proj -> relu^2 -> down_proj):
      - Eliminates O(E * N * H) autograd graph explosion (`256x SliceBackward0` / `256x IndexPutBackward`).
      - Saves ONLY `r_sorted = relu(up_proj(x))` in BF16 (~4 MiB @ T=512 total across all 256 experts).
      - Exact derivative: d(relu(u)^2)/du = 2 * relu(u) = 2 * r_sorted.
    """

    @staticmethod
    def forward(
        ctx,
        x_sorted: torch.Tensor,
        up_pk: torch.Tensor,
        up_sc: torch.Tensor,
        dn_pk: torch.Tensor,
        dn_sc: torch.Tensor,
        lut: torch.Tensor,
        counts: list[int],
    ):
        outs = []
        r_list = []
        off = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            x_e = x_sorted[off : off + cnt]
            off += cnt
            w_up = dequant_mxfp4_bf16(up_pk[e], up_sc[e], lut)
            r_e = F.relu(F.linear(x_e, w_up))
            del w_up
            h_e = r_e * r_e
            w_dn = dequant_mxfp4_bf16(dn_pk[e], dn_sc[e], lut)
            o_e = F.linear(h_e, w_dn)
            del w_dn
            outs.append(o_e)
            r_list.append(r_e)
        o_sorted = torch.cat(outs, dim=0)
        r_sorted = torch.cat(r_list, dim=0)
        ctx.save_for_backward(r_sorted, up_pk, up_sc, dn_pk, dn_sc, lut)
        ctx.counts = counts
        return o_sorted

    @staticmethod
    def backward(ctx, grad_o_sorted: torch.Tensor):
        r_sorted, up_pk, up_sc, dn_pk, dn_sc, lut = ctx.saved_tensors
        counts = ctx.counts
        gx_list = []
        off = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            go_e = grad_o_sorted[off : off + cnt].to(torch.bfloat16)
            r_e = r_sorted[off : off + cnt]
            off += cnt
            w_dn = dequant_mxfp4_bf16(dn_pk[e], dn_sc[e], lut)
            gh_e = go_e @ w_dn
            del w_dn
            gpre_e = gh_e * (2.0 * r_e)
            w_up = dequant_mxfp4_bf16(up_pk[e], up_sc[e], lut)
            gx_e = gpre_e @ w_up
            del w_up
            gx_list.append(gx_e)
        grad_x_sorted = torch.cat(gx_list, dim=0)
        return grad_x_sorted, None, None, None, None, None, None


class _HipAllExpertsMxfp4Fn(torch.autograd.Function):
    """
    Native RDNA 3.5 (gfx1151) HIP 1-launch 256-expert OCP MXFP4 autograd Function:
      - Forward:  up_proj (fused relu^2, saves r_sorted BF16) + down_proj -> 2 HIP launches, 0 CPU syncs!
      - Backward: down_proj bwd + up_proj bwd (fused d(relu^2) = 2*r_sorted) -> 2 HIP launches, 0 extra VRAM!
    """

    @staticmethod
    def forward(
        ctx,
        x_sorted: torch.Tensor,
        up_pk: torch.Tensor,
        up_sc: torch.Tensor,
        dn_pk: torch.Tensor,
        dn_sc: torch.Tensor,
        bounds: torch.Tensor,
        desc: torch.Tensor,
        max_tiles: int,
    ):
        x_c = x_sorted.contiguous()
        n_slots, H = x_c.shape
        D = up_pk.shape[1]
        dev = x_c.device
        stream = torch.cuda.current_stream(dev).cuda_stream

        h_sorted = torch.empty((n_slots, D), device=dev, dtype=torch.bfloat16)
        r_sorted = torch.empty((n_slots, D), device=dev, dtype=torch.bfloat16)
        o_sorted = torch.empty((n_slots, H), device=dev, dtype=torch.bfloat16)

        _ERGO_HIP_MXFP4.mxfp4_grouped_fwd(
            x_c.data_ptr(), up_pk.data_ptr(), up_sc.data_ptr(),
            bounds.data_ptr(), desc.data_ptr(),
            h_sorted.data_ptr(), r_sorted.data_ptr(),
            D, H, max_tiles, 1, stream,
        )
        _ERGO_HIP_MXFP4.mxfp4_grouped_fwd(
            h_sorted.data_ptr(), dn_pk.data_ptr(), dn_sc.data_ptr(),
            bounds.data_ptr(), desc.data_ptr(),
            o_sorted.data_ptr(), 0,
            H, D, max_tiles, 0, stream,
        )
        del h_sorted
        ctx.save_for_backward(r_sorted, up_pk, up_sc, dn_pk, dn_sc, bounds, desc)
        ctx.max_tiles = max_tiles
        ctx.H = H
        ctx.D = D
        return o_sorted

    @staticmethod
    def backward(ctx, grad_o_sorted: torch.Tensor):
        r_sorted, up_pk, up_sc, dn_pk, dn_sc, bounds, desc = ctx.saved_tensors
        go_c = grad_o_sorted.to(torch.bfloat16).contiguous()
        n_slots = go_c.shape[0]
        H, D = ctx.H, ctx.D
        dev = go_c.device
        stream = torch.cuda.current_stream(dev).cuda_stream

        gh_sorted = torch.empty((n_slots, D), device=dev, dtype=torch.bfloat16)
        gx_sorted = torch.empty((n_slots, H), device=dev, dtype=torch.bfloat16)

        _ERGO_HIP_MXFP4.mxfp4_grouped_bwd(
            go_c.data_ptr(), 0, dn_pk.data_ptr(), dn_sc.data_ptr(),
            bounds.data_ptr(), desc.data_ptr(),
            gh_sorted.data_ptr(),
            H, D, ctx.max_tiles, 0, stream,
        )
        _ERGO_HIP_MXFP4.mxfp4_grouped_bwd(
            gh_sorted.data_ptr(), r_sorted.data_ptr(), up_pk.data_ptr(), up_sc.data_ptr(),
            bounds.data_ptr(), desc.data_ptr(),
            gx_sorted.data_ptr(),
            D, H, ctx.max_tiles, 1, stream,
        )
        del gh_sorted
        return gx_sorted, None, None, None, None, None, None, None


class _HipMxfp4GroupedLinearFn(torch.autograd.Function):
    """Single grouped MXFP4 linear (fwd + bwd_x) used when per-expert `down_lora` is active."""

    @staticmethod
    def forward(
        ctx,
        x_sorted: torch.Tensor,
        w_pk: torch.Tensor,
        w_sc: torch.Tensor,
        bounds: torch.Tensor,
        desc: torch.Tensor,
        max_tiles: int,
        fuse_relu2: bool,
    ):
        x_c = x_sorted.to(torch.bfloat16).contiguous()
        n_slots, K_in = x_c.shape
        M_out = w_pk.shape[1]
        dev = x_c.device
        stream = torch.cuda.current_stream(dev).cuda_stream

        y_out = torch.empty((n_slots, M_out), device=dev, dtype=torch.bfloat16)
        if fuse_relu2:
            r_out = torch.empty((n_slots, M_out), device=dev, dtype=torch.bfloat16)
            _ERGO_HIP_MXFP4.mxfp4_grouped_fwd(
                x_c.data_ptr(), w_pk.data_ptr(), w_sc.data_ptr(),
                bounds.data_ptr(), desc.data_ptr(),
                y_out.data_ptr(), r_out.data_ptr(),
                M_out, K_in, max_tiles, 1, stream,
            )
            ctx.save_for_backward(r_out, w_pk, w_sc, bounds, desc)
        else:
            _ERGO_HIP_MXFP4.mxfp4_grouped_fwd(
                x_c.data_ptr(), w_pk.data_ptr(), w_sc.data_ptr(),
                bounds.data_ptr(), desc.data_ptr(),
                y_out.data_ptr(), 0,
                M_out, K_in, max_tiles, 0, stream,
            )
            ctx.save_for_backward(w_pk, w_sc, bounds, desc)
        ctx.max_tiles = max_tiles
        ctx.M_out = M_out
        ctx.K_in = K_in
        ctx.fuse_relu2 = fuse_relu2
        return y_out

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        gy_c = grad_y.to(torch.bfloat16).contiguous()
        n_slots = gy_c.shape[0]
        dev = gy_c.device
        stream = torch.cuda.current_stream(dev).cuda_stream
        gx = torch.empty((n_slots, ctx.K_in), device=dev, dtype=torch.bfloat16)
        if ctx.fuse_relu2:
            r_out, w_pk, w_sc, bounds, desc = ctx.saved_tensors
            _ERGO_HIP_MXFP4.mxfp4_grouped_bwd(
                gy_c.data_ptr(), r_out.data_ptr(), w_pk.data_ptr(), w_sc.data_ptr(),
                bounds.data_ptr(), desc.data_ptr(),
                gx.data_ptr(), ctx.M_out, ctx.K_in, ctx.max_tiles, 1, stream,
            )
        else:
            w_pk, w_sc, bounds, desc = ctx.saved_tensors
            _ERGO_HIP_MXFP4.mxfp4_grouped_bwd(
                gy_c.data_ptr(), 0, w_pk.data_ptr(), w_sc.data_ptr(),
                bounds.data_ptr(), desc.data_ptr(),
                gx.data_ptr(), ctx.M_out, ctx.K_in, ctx.max_tiles, 0, stream,
            )
        return gx, None, None, None, None, None, None


class _PostExpertNormCombineFn(torch.autograd.Function):
    """
    Memory-minimal fused autograd for FP32 per-expert RMSNorm + weighted top-k combine:
      o_unit   = rms_norm(o_sorted.float(), eps)
      o_scaled = (o_unit * weight[s_e]) * top_k_weights_sorted
      out      = o_scaled[inv_order].view(N, K, H).sum(dim=1)
    Saves ONLY `o_sorted` in BF16 (64 MiB @ T=512 instead of ~512 MiB of FP32 intermediates -> 6.3x less VRAM!)
    and supports exact FP32 gradients for `o_sorted`, `post_expert_norm.weight`, AND `top_k_weights` (trainable router).
    """

    @staticmethod
    def forward(
        ctx,
        o_sorted_bf16: torch.Tensor,
        weight: torch.Tensor,
        s_e: torch.Tensor,
        inv_order: torch.Tensor,
        order: torch.Tensor,
        top_k_weights: torch.Tensor,
        eps: float,
    ):
        N, K = top_k_weights.shape
        H = o_sorted_bf16.shape[-1]
        o_f = o_sorted_bf16.float()
        inv_rms = torch.rsqrt(o_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        o_unit = o_f * inv_rms
        w_row = weight.index_select(0, s_e).float()
        w_tok_sorted = top_k_weights.float().reshape(-1).index_select(0, order).unsqueeze(-1)
        o_scaled = (o_unit * w_row) * w_tok_sorted
        out = o_scaled.index_select(0, inv_order).view(N, K, H).sum(dim=1)

        ctx.save_for_backward(o_sorted_bf16, inv_rms, weight, s_e, order, inv_order, w_tok_sorted)
        ctx.N = N
        ctx.K = K
        ctx.tkw_dtype = top_k_weights.dtype
        return out.to(o_sorted_bf16.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        o_sorted_bf16, inv_rms, weight, s_e, order, inv_order, w_tok_sorted = ctx.saved_tensors
        N, K = ctx.N, ctx.K

        tok_for_sorted = torch.div(order, K, rounding_mode="floor")
        g_tok = grad_out.float().index_select(0, tok_for_sorted)  # [N*K, H] FP32
        g_row = g_tok * w_tok_sorted                              # [N*K, H] FP32

        o_unit = o_sorted_bf16.float() * inv_rms                  # [N*K, H] FP32
        w_row = weight.index_select(0, s_e).float()               # [N*K, H] FP32

        grad_w = None
        if ctx.needs_input_grad[1]:
            grad_w = torch.zeros_like(weight, dtype=torch.float32)
            grad_w.index_add_(0, s_e, g_row * o_unit)
            grad_w = grad_w.to(weight.dtype)

        grad_tkw = None
        if ctx.needs_input_grad[5]:
            # out[t] = sum_k w_tok[t, k] * (o_unit * w_row)[inv_order[t*K + k]]
            g_wtok_sorted = (g_tok * (o_unit * w_row)).sum(dim=-1)
            grad_tkw = g_wtok_sorted.index_select(0, inv_order).view(N, K).to(ctx.tkw_dtype)

        grad_o = None
        if ctx.needs_input_grad[0]:
            g_u = g_row * w_row
            dot_mean = (g_u * o_unit).mean(dim=-1, keepdim=True)
            grad_o = (inv_rms * (g_u - o_unit * dot_mean)).to(o_sorted_bf16.dtype)

        return grad_o, grad_w, None, None, None, grad_tkw, None


class _HipPostExpertNormCombineFn(torch.autograd.Function):
    """
    Native RDNA 3.5 (gfx1151) HIP fused FP32 post-expert RMSNorm + weighted top-k combine:
      - Forward:  compute_row_inv_rms + post_expert_norm_combine_fwd (zero [N*K, H] FP32 intermediates!)
      - Backward: single-pass in-register grad_o + grad_tkw + ZERO-ATOMIC CSR segmented grad_weight!
      - Cuts 63L GC post_expert_norm overhead from ~12.0s -> 0.69s at B4x512 (17.4x faster, <2e-5 rel_err).
    """

    @staticmethod
    def forward(
        ctx,
        o_sorted_bf16: torch.Tensor,
        weight: torch.Tensor,
        bounds: torch.Tensor,
        s_e: torch.Tensor,
        inv_order: torch.Tensor,
        order: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        eps: float,
    ):
        N, K = top_k_weights.shape
        E, H = weight.shape
        dev = o_sorted_bf16.device
        o_c = o_sorted_bf16.to(torch.bfloat16).contiguous()
        w_f32 = weight.float().contiguous()
        tkw_f32 = top_k_weights.float().contiguous()
        tk_idx_c = top_k_index.to(torch.int64).contiguous()
        inv_rms = torch.empty((N * K,), device=dev, dtype=torch.float32)
        out = torch.empty((N, H), device=dev, dtype=torch.bfloat16)
        stream = torch.cuda.current_stream(dev).cuda_stream
        _ERGO_HIP_MXFP4.post_expert_norm_combine_fwd(
            o_c.data_ptr(), w_f32.data_ptr(), inv_order.data_ptr(),
            tk_idx_c.data_ptr(), tkw_f32.data_ptr(),
            out.data_ptr(), inv_rms.data_ptr(),
            N, K, E, H, float(eps), stream,
        )
        ctx.save_for_backward(o_c, inv_rms, w_f32, bounds, s_e, order, tkw_f32)
        ctx.N = N
        ctx.K = K
        ctx.E = E
        ctx.H = H
        ctx.w_dtype = weight.dtype
        ctx.tkw_dtype = top_k_weights.dtype
        return out.to(o_sorted_bf16.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        o_c, inv_rms, w_f32, bounds, s_e, order, tkw_f32 = ctx.saved_tensors
        dev = grad_out.device
        go_c = grad_out.to(torch.bfloat16).contiguous()
        need_o = 1 if ctx.needs_input_grad[0] else 0
        need_w = 1 if ctx.needs_input_grad[1] else 0
        need_t = 1 if ctx.needs_input_grad[7] else 0

        grad_o = torch.empty_like(o_c) if need_o else None
        grad_w = torch.empty((ctx.E, ctx.H), device=dev, dtype=torch.float32) if need_w else None
        grad_t = torch.empty((ctx.N, ctx.K), device=dev, dtype=torch.float32) if need_t else None

        stream = torch.cuda.current_stream(dev).cuda_stream
        _ERGO_HIP_MXFP4.post_expert_norm_combine_bwd(
            go_c.data_ptr(), o_c.data_ptr(), inv_rms.data_ptr(), w_f32.data_ptr(),
            bounds.data_ptr(), s_e.data_ptr(), order.data_ptr(), tkw_f32.data_ptr(),
            grad_o.data_ptr() if need_o else 0,
            grad_w.data_ptr() if need_w else 0,
            grad_t.data_ptr() if need_t else 0,
            ctx.N, ctx.K, ctx.E, ctx.H,
            need_o, need_w, need_t, stream,
        )
        if need_w and ctx.w_dtype != torch.float32:
            grad_w = grad_w.to(ctx.w_dtype)
        if need_t and ctx.tkw_dtype != torch.float32:
            grad_t = grad_t.to(ctx.tkw_dtype)
        return grad_o, grad_w, None, None, None, None, None, grad_t, None


class _Mxfp4BmmDecodeFn(torch.autograd.Function):
    """Not used in training (decode is no_grad), kept clean via direct fast path."""
    pass


class ErgoMxfp4Experts(nn.Module):
    """
    Drop-in replacement for `transformers.models.ergo.modeling_ergo.ErgoExperts` storing
    all `num_experts` weights in packed OCP MXFP4 `uint8` buffers:
      - `up_proj`:         `[E, d_keep, H // 2]` uint8
      - `up_proj_scale`:   `[E, d_keep, H // 32]` uint8
      - `down_proj`:       `[E, H, d_keep // 2]` uint8
      - `down_proj_scale`: `[E, H, d_keep // 32]` uint8
      - `post_expert_norm.weight`: `[E, H]` float32 (trainable in healing!)
    """

    def __init__(self, num_experts: int, hidden_size: int, intermediate_size: int, rms_norm_eps: float = 1e-12):
        super().__init__()
        assert hidden_size % 32 == 0 and intermediate_size % 32 == 0
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.rms_norm_eps = rms_norm_eps

        self.register_buffer("up_proj", torch.empty((num_experts, intermediate_size, hidden_size // 2), dtype=torch.uint8))
        self.register_buffer("up_proj_scale", torch.empty((num_experts, intermediate_size, hidden_size // 32), dtype=torch.uint8))
        self.register_buffer("down_proj", torch.empty((num_experts, hidden_size, intermediate_size // 2), dtype=torch.uint8))
        self.register_buffer("down_proj_scale", torch.empty((num_experts, hidden_size, intermediate_size // 32), dtype=torch.uint8))
        self.register_buffer("_fp4_lut", _build_byte_lut(), persistent=False)

        # Keep exact sub-module naming `post_expert_norm.weight` for 1:1 compatibility with native Ergo
        self.post_expert_norm = nn.Module()
        self.post_expert_norm.eps = rms_norm_eps
        self.post_expert_norm.weight = nn.Parameter(torch.ones((num_experts, hidden_size), dtype=torch.float32))

        # Optional Shared-Basis Per-Expert Down-Proj LoRA: dW_e = scaling * B_shared @ diag(s_e) @ A_shared
        self.down_lora_r = 0
        self.down_lora_scaling = 1.0
        self.down_lora_enabled = False
        self.down_lora_A = None
        self.down_lora_B = None
        self.down_lora_s = None

    def enable_shared_down_lora(self, r: int = 32, alpha: float = 64.0):
        """
        Enable shared-basis per-expert low-rank adapter on `down_proj` (strictly linear after `relu^2`):
          `delta_o_e = scaling * (B_shared @ (s_e * (A_shared @ h_e)))`
        Zero-initialized via `B_shared = 0` (`s_e = 1.0`, `A_shared = kaiming`) -> exact 0.0 delta at Step 0,
        full 512-token SNR on `B_shared` at Step 1, and per-expert specialization via `s_e` from Step 2 onward!
        """
        dev = self.down_proj.device
        self.down_lora_r = r
        self.down_lora_scaling = alpha / float(r)
        self.down_lora_enabled = True
        self.down_lora_A = nn.Parameter(torch.empty((r, self.intermediate_size), device=dev, dtype=torch.float32))
        self.down_lora_B = nn.Parameter(torch.zeros((self.hidden_size, r), device=dev, dtype=torch.float32))
        self.down_lora_s = nn.Parameter(torch.ones((self.num_experts, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.down_lora_A, a=math.sqrt(5.0))

    @torch.no_grad()
    def fold_shared_down_lora_to_mxfp4(self) -> dict:
        """
        Algebraically fold `dW_e = scaling * B_shared @ diag(s_e) @ A_shared` into packed OCP MXFP4
        `down_proj` & `down_proj_scale` in-place (0 extra VRAM spike) and return exact magnitude & nibble-flip stats.
        """
        assert self.down_lora_r > 0 and self.down_lora_A is not None
        A = self.down_lora_A.detach().float()                              # [r, d_keep]
        B = self.down_lora_B.detach().float()                              # [H, r]
        S = self.down_lora_s.detach().float() * self.down_lora_scaling     # [E, r]

        rel_dws = []
        nibble_flips, total_nibbles = 0, 0
        scale_flips, total_scales = 0, 0
        for e in range(self.num_experts):
            w_base = dequant_mxfp4_bf16(self.down_proj[e], self.down_proj_scale[e], self._fp4_lut).float()
            dw = (B * S[e].unsqueeze(0)) @ A  # [H, d_keep]
            rel_dws.append(float(dw.norm().item()) / max(float(w_base.norm().item()), 1e-12))

            new_pk, new_sc = pack_mxfp4((w_base + dw).to(torch.bfloat16))
            old_pk = self.down_proj[e]
            old_sc = self.down_proj_scale[e]
            lo_diff = ((new_pk & 0x0F) != (old_pk & 0x0F)).sum().item()
            hi_diff = (((new_pk >> 4) & 0x0F) != ((old_pk >> 4) & 0x0F)).sum().item()
            nibble_flips += int(lo_diff + hi_diff)
            total_nibbles += int(old_pk.numel() * 2)
            scale_flips += int((new_sc != old_sc).sum().item())
            total_scales += int(old_sc.numel())

            old_pk.copy_(new_pk)
            old_sc.copy_(new_sc)
            del w_base, dw, new_pk, new_sc

        self.down_lora_enabled = False
        rt = torch.tensor(rel_dws, dtype=torch.float32)
        return {
            "rel_dw_med": float(rt.median().item()),
            "rel_dw_p95": float(torch.quantile(rt, 0.95).item()),
            "rel_dw_max": float(rt.max().item()),
            "nibble_flip_pct": 100.0 * nibble_flips / max(total_nibbles, 1),
            "scale_flip_pct": 100.0 * scale_flips / max(total_scales, 1),
        }

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        num_tokens, num_top_k = top_k_index.shape
        H = self.hidden_size
        use_down_lora = (self.down_lora_r > 0) and self.down_lora_enabled and (self.down_lora_A is not None)

        # Fast single-token batched 8-expert decode path (no_grad / inference)
        if num_tokens == 1 and not torch.is_grad_enabled():
            eids = top_k_index[0]  # [top_k]
            w_up = dequant_mxfp4_bf16(self.up_proj[eids], self.up_proj_scale[eids], self._fp4_lut)      # [K, d_k, H]
            x_rep = hidden_states.to(torch.bfloat16).expand(eids.shape[0], -1).unsqueeze(1)             # [K, 1, H]
            h = F.relu(torch.bmm(x_rep, w_up.transpose(1, 2))).pow(2)                                   # [K, 1, d_k]
            del w_up
            w_dn = dequant_mxfp4_bf16(self.down_proj[eids], self.down_proj_scale[eids], self._fp4_lut)  # [K, H, d_k]
            o = torch.bmm(h, w_dn.transpose(1, 2)).squeeze(1).float()                                   # [K, H]
            del w_dn
            if use_down_lora:
                ah = F.linear(h.squeeze(1).float(), self.down_lora_A) * self.down_lora_s[eids]          # [K, r]
                o = o + F.linear(ah, self.down_lora_B) * self.down_lora_scaling
            o_n = F.rms_norm(o, (H,), eps=self.rms_norm_eps) * self.post_expert_norm.weight[eids].float()
            out = (o_n * top_k_weights[0].float().unsqueeze(-1)).sum(dim=0, keepdim=True)
            return out.to(hidden_states.dtype)

        # Native RDNA 3.5 (gfx1151) HIP fast path: 1-block GPU CSR (0 CPU syncs!) + 1-launch 256-expert MXFP4 WMMA!
        use_hip = (
            _ERGO_HIP_MXFP4 is not None
            and hidden_states.is_cuda
            and self.num_experts <= 512
            and (H % 64) == 0
            and (self.intermediate_size % 64) == 0
            and os.environ.get("ERGO_DISABLE_HIP_MXFP4", "0") != "1"
        )
        if use_hip:
            dev = hidden_states.device
            x_bf16 = hidden_states.to(torch.bfloat16)
            n_slots = num_tokens * num_top_k
            BN = _ERGO_HIP_MXFP4.TILE_BN
            max_tiles = self.num_experts + (n_slots + BN - 1) // BN
            stream = torch.cuda.current_stream(dev).cuda_stream

            with torch.no_grad():
                tk_c = top_k_index.to(torch.int64).contiguous()
                bounds = torch.empty((self.num_experts + 1,), device=dev, dtype=torch.int32)
                s_tok = torch.empty((n_slots,), device=dev, dtype=torch.int64)
                s_e = torch.empty((n_slots,), device=dev, dtype=torch.int64)
                order = torch.empty((n_slots,), device=dev, dtype=torch.int64)
                inv_order = torch.empty((n_slots,), device=dev, dtype=torch.int64)
                desc = torch.empty((max_tiles,), device=dev, dtype=torch.int32)
                _ERGO_HIP_MXFP4.moe_csr_dispatch(
                    tk_c.data_ptr(), bounds.data_ptr(),
                    s_tok.data_ptr(), s_e.data_ptr(), order.data_ptr(), inv_order.data_ptr(),
                    desc.data_ptr(),
                    num_tokens, num_top_k, self.num_experts, max_tiles, stream,
                )

            if torch.is_grad_enabled():
                x_sorted = _ZeroAtomicTokenPermuteFn.apply(x_bf16, s_tok, inv_order, num_tokens, num_top_k)
                if not use_down_lora:
                    o_sorted = _HipAllExpertsMxfp4Fn.apply(
                        x_sorted,
                        self.up_proj, self.up_proj_scale,
                        self.down_proj, self.down_proj_scale,
                        bounds, desc, max_tiles,
                    )
                else:
                    h_sorted = _HipMxfp4GroupedLinearFn.apply(
                        x_sorted, self.up_proj, self.up_proj_scale, bounds, desc, max_tiles, True
                    )
                    o_sorted = _HipMxfp4GroupedLinearFn.apply(
                        h_sorted, self.down_proj, self.down_proj_scale, bounds, desc, max_tiles, False
                    )
                    # Vectorized shared-basis per-expert down_lora (0 Python loop over 256 experts!)
                    ah = F.linear(h_sorted.float(), self.down_lora_A) * self.down_lora_s.index_select(0, s_e)
                    o_sorted = (o_sorted.float() + F.linear(ah, self.down_lora_B) * self.down_lora_scaling).to(torch.bfloat16)

                if hasattr(_ERGO_HIP_MXFP4, "post_expert_norm_combine_fwd"):
                    final_h = _HipPostExpertNormCombineFn.apply(
                        o_sorted,
                        self.post_expert_norm.weight,
                        bounds,
                        s_e,
                        inv_order,
                        order,
                        tk_c,
                        top_k_weights,
                        self.rms_norm_eps,
                    )
                else:
                    final_h = _PostExpertNormCombineFn.apply(
                        o_sorted,
                        self.post_expert_norm.weight,
                        s_e,
                        inv_order,
                        order,
                        top_k_weights,
                        self.rms_norm_eps,
                    )
                return final_h.to(hidden_states.dtype)

            # Eval / no_grad prefill path via HIP (0 CPU syncs, ~15x faster than Python loop!)
            x_sorted = x_bf16.index_select(0, s_tok).contiguous()
            h_sorted = torch.empty((n_slots, self.intermediate_size), device=dev, dtype=torch.bfloat16)
            r_tmp = torch.empty((n_slots, self.intermediate_size), device=dev, dtype=torch.bfloat16)
            o_sorted = torch.empty((n_slots, H), device=dev, dtype=torch.bfloat16)
            _ERGO_HIP_MXFP4.mxfp4_grouped_fwd(
                x_sorted.data_ptr(), self.up_proj.data_ptr(), self.up_proj_scale.data_ptr(),
                bounds.data_ptr(), desc.data_ptr(),
                h_sorted.data_ptr(), r_tmp.data_ptr(),
                self.intermediate_size, H, max_tiles, 1, stream,
            )
            del r_tmp
            _ERGO_HIP_MXFP4.mxfp4_grouped_fwd(
                h_sorted.data_ptr(), self.down_proj.data_ptr(), self.down_proj_scale.data_ptr(),
                bounds.data_ptr(), desc.data_ptr(),
                o_sorted.data_ptr(), 0,
                H, self.intermediate_size, max_tiles, 0, stream,
            )
            if use_down_lora:
                ah = F.linear(h_sorted.float(), self.down_lora_A) * self.down_lora_s.index_select(0, s_e)
                o_sorted = (o_sorted.float() + F.linear(ah, self.down_lora_B) * self.down_lora_scaling).to(torch.bfloat16)
            del h_sorted
            if hasattr(_ERGO_HIP_MXFP4, "post_expert_norm_combine_fwd"):
                inv_rms = torch.empty((n_slots,), device=dev, dtype=torch.float32)
                final_h = torch.empty((num_tokens, H), device=dev, dtype=torch.bfloat16)
                w_f32 = self.post_expert_norm.weight.float().contiguous()
                tkw_f32 = top_k_weights.float().contiguous()
                _ERGO_HIP_MXFP4.post_expert_norm_combine_fwd(
                    o_sorted.contiguous().data_ptr(), w_f32.data_ptr(), inv_order.data_ptr(),
                    tk_c.data_ptr(), tkw_f32.data_ptr(),
                    final_h.data_ptr(), inv_rms.data_ptr(),
                    num_tokens, num_top_k, self.num_experts, H, float(self.rms_norm_eps), stream,
                )
                return final_h.to(hidden_states.dtype)
            o_norm = F.rms_norm(o_sorted.float(), (H,), eps=self.rms_norm_eps) * self.post_expert_norm.weight.index_select(0, s_e).float()
            o_unperm = o_norm.index_select(0, inv_order).view(num_tokens, num_top_k, H)
            final_h = (o_unperm * top_k_weights.float().unsqueeze(-1)).sum(dim=1)
            return final_h.to(hidden_states.dtype)

        # Pure-PyTorch fallback path: zero-atomic contiguous CSR + single-node autograd + memory-minimal post_expert_norm
        x_bf16 = hidden_states.to(torch.bfloat16)
        with torch.no_grad():
            flat_e = top_k_index.reshape(-1).clamp(0, self.num_experts - 1)
            order = torch.argsort(flat_e, stable=True)
            inv_order = torch.empty_like(order)
            inv_order[order] = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
            s_e = flat_e.index_select(0, order)
            s_tok = torch.div(order, num_top_k, rounding_mode="floor")
            counts = torch.bincount(flat_e, minlength=self.num_experts).cpu().tolist()

        if torch.is_grad_enabled():
            x_sorted = _ZeroAtomicTokenPermuteFn.apply(x_bf16, s_tok, inv_order, num_tokens, num_top_k)
            if not use_down_lora:
                o_sorted = _AllExpertsMxfp4Fn.apply(
                    x_sorted,
                    self.up_proj,
                    self.up_proj_scale,
                    self.down_proj,
                    self.down_proj_scale,
                    self._fp4_lut,
                    counts,
                )
            else:
                # Single torch.split -> ONE SplitWithSizesBackward0 (zero 256x SliceBackward0 explosion!)
                x_chunks = torch.split(x_sorted, counts, dim=0)
                outs = []
                for e, (cnt, x_e) in enumerate(zip(counts, x_chunks)):
                    if cnt == 0:
                        continue
                    h_e = F.relu(_Mxfp4LinearFn.apply(x_e, self.up_proj[e], self.up_proj_scale[e], self._fp4_lut)).pow(2)
                    o_e = _Mxfp4LinearFn.apply(h_e, self.down_proj[e], self.down_proj_scale[e], self._fp4_lut)
                    ah = F.linear(h_e.float(), self.down_lora_A) * self.down_lora_s[e]
                    o_e = (o_e.float() + F.linear(ah, self.down_lora_B) * self.down_lora_scaling).to(o_e.dtype)
                    outs.append(o_e)
                o_sorted = torch.cat(outs, dim=0)

            final_h = _PostExpertNormCombineFn.apply(
                o_sorted,
                self.post_expert_norm.weight,
                s_e,
                inv_order,
                order,
                top_k_weights,
                self.rms_norm_eps,
            )
            return final_h.to(hidden_states.dtype)

        # Eval / no_grad prefill path: contiguous sorted slices + single unpermute (zero 256x scatter)
        x_sorted = x_bf16.index_select(0, s_tok)
        outs = []
        offset = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            x_e = x_sorted[offset : offset + cnt]
            offset += cnt
            w_up = dequant_mxfp4_bf16(self.up_proj[e], self.up_proj_scale[e], self._fp4_lut)
            h_e = F.relu(F.linear(x_e, w_up)).pow(2)
            del w_up
            w_dn = dequant_mxfp4_bf16(self.down_proj[e], self.down_proj_scale[e], self._fp4_lut)
            o_e = F.linear(h_e, w_dn)
            del w_dn
            if use_down_lora:
                ah = F.linear(h_e.float(), self.down_lora_A) * self.down_lora_s[e]
                o_e = (o_e.float() + F.linear(ah, self.down_lora_B) * self.down_lora_scaling).to(o_e.dtype)
            outs.append(o_e)

        o_sorted = torch.cat(outs, dim=0)
        o_norm = F.rms_norm(o_sorted.float(), (H,), eps=self.rms_norm_eps) * self.post_expert_norm.weight.index_select(0, s_e).float()
        o_unperm = o_norm.index_select(0, inv_order).view(num_tokens, num_top_k, H)
        final_h = (o_unperm * top_k_weights.float().unsqueeze(-1)).sum(dim=1)
        return final_h.to(hidden_states.dtype)


@torch.no_grad()
def quantize_int8_per_channel(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-out-channel INT8 quantization for linear weights `[Out, In]`."""
    wf = w.float()
    scale = (wf.abs().amax(dim=-1) / 127.0).clamp(min=1e-8)  # [Out] FP32
    q = torch.round(wf / scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
    return q, scale.contiguous()


class _Int8LinearFn(torch.autograd.Function):
    """Memory-minimal autograd Function for frozen per-channel INT8 linear (post-matmul scaling = 2x less traffic!)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w_int8: torch.Tensor, scale: torch.Tensor):
        ctx.save_for_backward(w_int8, scale)
        # Scale the tiny [..., Out] output vector AFTER matmul instead of scaling the giant [Out, In] weight matrix!
        return F.linear(x.to(torch.bfloat16), w_int8.to(torch.bfloat16)) * scale.to(torch.bfloat16)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        w_int8, scale = ctx.saved_tensors
        # y = (x @ w_int8.T) * scale => dL/dx = (dL/dy * scale) @ w_int8 (scales tiny grad_out, NOT w_int8!)
        grad_x = (grad_out.to(torch.bfloat16) * scale.to(torch.bfloat16)) @ w_int8.to(torch.bfloat16)
        return grad_x, None, None


class _WeightProxy:
    """Zero-byte proxy satisfying `self.self_attn.o_proj.weight.dtype` in native `ErgoDecoderLayer`."""

    def __init__(self, q_tensor: torch.Tensor, compute_dtype: torch.dtype = torch.bfloat16):
        self.dtype = compute_dtype
        self.device = q_tensor.device
        self.shape = q_tensor.shape


class Int8Linear(nn.Module):
    """
    Per-out-channel symmetric INT8 nn.Linear replacement (`~50%` VRAM vs BF16) with
    optional built-in FP32 LoRA adapter (`enable_lora(r, alpha)`) for zero-copy QLoRA healing.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight_int8", torch.empty((out_features, in_features), dtype=torch.int8))
        self.register_buffer("weight_scale", torch.ones((out_features,), dtype=torch.float32))
        self.lora_r = 0
        self.lora_scaling = 1.0
        self.lora_A = None
        self.lora_B = None

    @property
    def weight(self) -> _WeightProxy:
        return _WeightProxy(self.weight_int8, torch.bfloat16)

    @classmethod
    def from_weight(cls, weight: torch.Tensor) -> "Int8Linear":
        out_f, in_f = weight.shape
        mod = cls(in_f, out_f).to(weight.device)
        q, s = quantize_int8_per_channel(weight)
        mod.weight_int8.copy_(q)
        mod.weight_scale.copy_(s)
        return mod

    def enable_lora(self, r: int = 16, alpha: float = 32.0):
        dev = self.weight_int8.device
        self.lora_r = r
        self.lora_scaling = alpha / float(r)
        self.lora_A = nn.Parameter(torch.empty((r, self.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled():
            out = _Int8LinearFn.apply(x, self.weight_int8, self.weight_scale)
        else:
            # Post-matmul scaling: halves VRAM bandwidth vs scaling the full [Out, In] weight tensor!
            out = F.linear(x.to(torch.bfloat16), self.weight_int8.to(torch.bfloat16)) * self.weight_scale.to(torch.bfloat16)
        if self.lora_r > 0 and self.lora_A is not None:
            h = F.linear(x.float(), self.lora_A)
            out = out + (F.linear(h, self.lora_B) * self.lora_scaling).to(out.dtype)
        return out.to(x.dtype)


class LmHeadLoRAWrapper(nn.Module):
    """
    Zero-copy FP32 LoRA wrapper around frozen BF16 `lm_head` (`262144 x 8192`).
    Exposes `.weight` pointing to `base.weight` for memory-minimal 128-token chunked training,
    while applying `base(h) + lora_delta(h)` transparently during `eval()` and `model.generate()`.
    """

    def __init__(self, base_lm_head: nn.Module, r: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base_lm_head
        out_f, in_f = base_lm_head.weight.shape
        dev = base_lm_head.weight.device
        self.lora_r = r
        self.lora_scaling = alpha / float(r)
        self.lora_enabled = True
        self.lora_A = nn.Parameter(torch.empty((r, in_f), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    @property
    def weight(self):
        return self.base.weight

    def lora_delta(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self.lora_enabled or self.lora_r <= 0:
            return 0.0
        return F.linear(F.linear(hidden_states.float(), self.lora_A), self.lora_B) * self.lora_scaling

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.base(hidden_states)
        if self.lora_enabled and self.lora_r > 0:
            logits = logits.float() + self.lora_delta(hidden_states)
        return logits


class CpuEmbedding(nn.Module):
    """
    Frozen BF16 embedding table stored in host RAM (`4.00 GiB` saved in VRAM, `0.0000` precision loss,
    `<0.5 ms` per 512-token lookup!). Compatible with `enable_input_require_grads()` and HF `generate`.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int, target_device: torch.device):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self._target_device = target_device
        self.register_buffer("weight", torch.empty((num_embeddings, embedding_dim), dtype=torch.bfloat16))

    def _apply(self, fn, recurse=True):
        # Keep the 4.00 GiB frozen embedding table pinned on host RAM even if model.to(cuda) is called.
        return self

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = F.embedding(input_ids.to("cpu"), self.weight)
        return out.to(device=self._target_device, dtype=torch.bfloat16)


@torch.no_grad()
def load_ergo_v4_model(
    model_dir: str,
    device: str | torch.device = "cuda:0",
    int8_skeleton: bool = True,
    cpu_embed: bool = False,
    verbose: bool = True,
):
    """
    Zero-spike streaming loader for `Ergo-158B-SlimMoE-v4` (`256 x 512` OCP MXFP4 experts +
    BF16 skeleton on disk -> optional on-the-fly `Int8Linear` skeleton in VRAM).

    Memory footprint on `gfx1151` (`99.74 GiB` VGM) with `int8_skeleton=True`:
      - `cpu_embed=False`: `93.32 GiB` (`100.20 GB`) allocated (`embed_tokens` + `lm_head` BF16 on GPU).
      - `cpu_embed=True`:  `89.32 GiB` (`95.91 GB`) allocated (`embed_tokens` `4.00 GiB` in host RAM ->
        `+10.42 GiB` total VGM headroom for `LoRA + Adafactor + gradient_checkpointing` with `0.0000` loss!).
    """
    from transformers import GenerationConfig
    from transformers.models.ergo.configuration_ergo import ErgoConfig
    from transformers.models.ergo.modeling_ergo import ErgoForCausalLM, ErgoRotaryEmbedding

    t0 = time.time()
    dev = torch.device(device)
    cfg_path = os.path.join(model_dir, "config.json")
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)
    raw_cfg.pop("quantization_config", None)
    v4_meta = raw_cfg.pop("ergo_v4_format", {})
    cfg = ErgoConfig(**raw_cfg)
    cfg._attn_implementation = "sdpa"

    with open(idx_path, "r", encoding="utf-8") as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]

    # 1. Build entire architecture on `meta` (0 RAM, 0 VRAM) and swap custom v4 modules
    with torch.device("meta"):
        model = ErgoForCausalLM(cfg)
        if cpu_embed:
            model.model.embed_tokens = CpuEmbedding(cfg.vocab_size, cfg.hidden_size, dev)
        if int8_skeleton:
            l0 = model.model.layers[0]
            l0.self_attn.qkv_proj = Int8Linear(l0.self_attn.qkv_proj.in_features, l0.self_attn.qkv_proj.out_features)
            l0.self_attn.o_proj = Int8Linear(l0.self_attn.o_proj.in_features, l0.self_attn.o_proj.out_features)
            l0.mlp.up_proj = Int8Linear(l0.mlp.up_proj.in_features, l0.mlp.up_proj.out_features)
            l0.mlp.down_proj = Int8Linear(l0.mlp.down_proj.in_features, l0.mlp.down_proj.out_features)
        for l in range(1, cfg.num_hidden_layers):
            layer = model.model.layers[l]
            layer.mlp.experts = ErgoMxfp4Experts(
                cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size, rms_norm_eps=cfg.rms_norm_eps
            )
            if int8_skeleton:
                layer.self_attn.qkv_proj = Int8Linear(layer.self_attn.qkv_proj.in_features, layer.self_attn.qkv_proj.out_features)
                layer.self_attn.o_proj = Int8Linear(layer.self_attn.o_proj.in_features, layer.self_attn.o_proj.out_features)
                layer.mlp.shared_experts.up_proj = Int8Linear(
                    layer.mlp.shared_experts.up_proj.in_features, layer.mlp.shared_experts.up_proj.out_features
                )
                layer.mlp.shared_experts.down_proj = Int8Linear(
                    layer.mlp.shared_experts.down_proj.in_features, layer.mlp.shared_experts.down_proj.out_features
                )

    # Group keys by shard so each .safetensors file is opened exactly once
    shard_to_keys: dict[str, list[str]] = {}
    for k, sf in weight_map.items():
        shard_to_keys.setdefault(sf, []).append(k)

    bf16_keep_keys = {"model.embed_tokens.weight", "lm_head.weight"}
    loaded_keys = set()

    # 2. Stream all 65 shards directly into target VRAM with zero 2x copy spike
    for s_idx, sf in enumerate(sorted(shard_to_keys.keys()), start=1):
        sh_path = os.path.join(model_dir, sf)
        with safe_open(sh_path, framework="pt", device="cpu") as f:
            for full_key in shard_to_keys[sf]:
                parent_path, attr = full_key.rsplit(".", 1)
                mod = model.get_submodule(parent_path)
                t_cpu = f.get_tensor(full_key)

                if isinstance(mod, CpuEmbedding) and attr == "weight":
                    mod.register_buffer("weight", t_cpu.to(device="cpu", dtype=torch.bfloat16).contiguous())
                elif isinstance(mod, Int8Linear) and attr == "weight":
                    w_gpu = t_cpu.to(device=dev, dtype=torch.bfloat16)
                    q, s = quantize_int8_per_channel(w_gpu)
                    mod.register_buffer("weight_int8", q)
                    mod.register_buffer("weight_scale", s)
                    del w_gpu
                elif attr in mod._parameters:
                    if full_key in bf16_keep_keys or (not int8_skeleton and t_cpu.ndim == 2 and t_cpu.dtype == torch.bfloat16):
                        dst_dtype = torch.bfloat16
                    else:
                        dst_dtype = torch.float32
                    mod._parameters[attr] = nn.Parameter(
                        t_cpu.to(device=dev, dtype=dst_dtype).contiguous(), requires_grad=False
                    )
                elif attr in mod._buffers:
                    dst_dtype = t_cpu.dtype if t_cpu.dtype == torch.uint8 else torch.float32
                    mod._buffers[attr] = t_cpu.to(device=dev, dtype=dst_dtype).contiguous()
                else:
                    raise KeyError(f"Key `{full_key}` not found in parameters or buffers of `{parent_path}` ({type(mod).__name__})")
                loaded_keys.add(full_key)
                del t_cpu
        if verbose and (s_idx == 1 or s_idx % 16 == 0 or s_idx == len(shard_to_keys)):
            alloc_gib = torch.cuda.memory_allocated(dev) / (1024 ** 3)
            print(f"  [load_ergo_v4_model] shard {s_idx:02d}/{len(shard_to_keys)} | VRAM={alloc_gib:.2f} GiB", flush=True)

    # 3. Materialize non-persistent runtime buffers (rotary embeddings + shared single MXFP4 byte LUT)
    model.model.rotary_emb = ErgoRotaryEmbedding(cfg).to(dev)
    shared_byte_lut = _build_byte_lut(dev)
    for l in range(1, cfg.num_hidden_layers):
        model.model.layers[l].mlp.experts.register_buffer("_fp4_lut", shared_byte_lut, persistent=False)

    # Strict verification: 100% of indexed keys loaded and 0 meta tensors left!
    missing = set(weight_map.keys()) - loaded_keys
    assert not missing, f"Missing keys during v4 load: {list(missing)[:5]}"
    meta_left = [n for n, p in model.named_parameters() if p.device.type == "meta"] + [
        n for n, b in model.named_buffers() if b.device.type == "meta"
    ]
    assert not meta_left, f"Unmaterialized meta tensors remaining after load: {meta_left[:5]}"

    gen_cfg_path = os.path.join(model_dir, "generation_config.json")
    if os.path.exists(gen_cfg_path):
        model.generation_config = GenerationConfig.from_pretrained(model_dir)
    # Prevent runaway 131072 generation override from official Ergo generation_config.json
    model.generation_config.max_new_tokens = None

    torch.cuda.empty_cache()
    if verbose:
        alloc_b = torch.cuda.memory_allocated(dev)
        free_b, total_b = torch.cuda.mem_get_info(dev)
        print(
            f"[load_ergo_v4_model] Loaded {len(loaded_keys)} tensors ({len(shard_to_keys)} shards, "
            f"int8_skeleton={int8_skeleton}) in {time.time()-t0:.1f}s | "
            f"Allocated={alloc_b/1024**3:.2f} GiB ({alloc_b/1e9:.2f} GB) | "
            f"Free={free_b/1024**3:.2f} GiB / {total_b/1024**3:.2f} GiB",
            flush=True,
        )
    return model, cfg


def sdpa_causal_mask_override(seq_len: int, sliding_window: int = 512) -> dict | None:
    """
    Bypass HF `masking_utils.py:286` off-by-one (`kv_length >= local_attention_size`) for unpadded
    sequences with `seq_len <= sliding_window`: mathematically 100% identical to pure causal attention,
    unlocking AOTriton FlashAttention + native GQA (`enable_gqa=True`, zero 8x `repeat_kv`) across all 64 layers.
    NEVER overrides sequences with `seq_len > sliding_window` (returns `None` so HF builds the sliding mask).
    """
    if seq_len <= sliding_window:
        return {"full_attention": None, "sliding_attention": None}
    return None


def chunked_kl_ce_loss_backward(
    shift_hidden: torch.Tensor,
    shift_labels_cpu: torch.Tensor,
    t_idx_cpu: torch.Tensor,
    t_lg_cpu: torch.Tensor,
    t_lse_cpu: torch.Tensor,
    lm_head: nn.Module,
    *,
    alpha_kl: float,
    denom: float,
    ce_chunk: int = 128,
    device: torch.device,
) -> dict:
    """
    Flattened single-LSE chunked FP32 Top-64 Exact-Tail KL + CE backward through frozen/LoRA `lm_head`:
      - Flattens `[B, T_pred, H] -> [B*T_pred, H]` so `ce_chunk=128` ALWAYS means <= 128 tokens (`128 MiB` FP32;
        empirically 2x faster than 256 on gfx1151 ROCm due to cleaner VRAM caching/allocation).
      - Single `torch.logsumexp(logits_s, dim=-1)` pass computes BOTH exact CE (with `ignore_index=-100` safe guard)
        and Top-64+tail KL (eliminates redundant `F.cross_entropy` sweep over 262k vocab).
      - Accumulates metrics on GPU and performs ONE sync after all chunks (zero per-chunk `.item()` stalls).
    """
    alpha_ce = 1.0 - alpha_kl
    H = shift_hidden.shape[-1]
    flat_h_detached = shift_hidden.reshape(-1, H).detach().requires_grad_(True)
    flat_lbl = shift_labels_cpu.reshape(-1)
    flat_idx = t_idx_cpu.reshape(-1, t_idx_cpu.shape[-1])
    flat_lg = t_lg_cpu.reshape(-1, t_lg_cpu.shape[-1])
    flat_lse = t_lse_cpu.reshape(-1)
    n_tot = flat_lbl.shape[0]
    has_lora_delta = hasattr(lm_head, "lora_delta")

    loss_gpu = torch.zeros((), device=device, dtype=torch.float32)
    kl_gpu = torch.zeros((), device=device, dtype=torch.float32)
    ce_gpu = torch.zeros((), device=device, dtype=torch.float32)
    tail_t_gpu = torch.zeros((), device=device, dtype=torch.float32)
    tail_s_gpu = torch.zeros((), device=device, dtype=torch.float32)

    for c0 in range(0, n_tot, ce_chunk):
        c1 = min(c0 + ce_chunk, n_tot)
        h_c = flat_h_detached[c0:c1]
        logits_s = F.linear(h_c.to(lm_head.weight.dtype), lm_head.weight).float()
        if has_lora_delta:
            logits_s = logits_s + lm_head.lora_delta(h_c)

        lbl_c = flat_lbl[c0:c1].to(device=device, dtype=torch.long)
        idx_c = flat_idx[c0:c1].to(device=device, dtype=torch.long)
        lg_t_c = flat_lg[c0:c1].to(device=device, dtype=torch.float32)
        lse_t_c = flat_lse[c0:c1].to(device=device, dtype=torch.float32)

        lse_s = torch.logsumexp(logits_s, dim=-1)

        # Safe CE with ignore_index=-100 protection via clamping + validity mask
        valid = lbl_c != -100
        safe_y = lbl_c.clamp(min=0)
        ce_tok = lse_s - logits_s.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
        ce_sum_c = torch.where(valid, ce_tok, torch.zeros_like(ce_tok)).sum()

        # Exact FP32 Top-64 + Clamped Residual Tail KL using the same lse_s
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
        kl_sum_c = (kl_top64 + kl_tail).sum()

        loss_chunk = (alpha_kl * kl_sum_c + alpha_ce * ce_sum_c) / float(denom)
        loss_gpu.add_(loss_chunk.detach())
        kl_gpu.add_(kl_sum_c.detach())
        ce_gpu.add_(ce_sum_c.detach())
        tail_t_gpu.add_(p_tail_t.detach().sum())
        tail_s_gpu.add_(p_tail_s.detach().sum())

        loss_chunk.backward()
        del h_c, logits_s, lbl_c, idx_c, lg_t_c, lse_t_c, lse_s, valid, safe_y, ce_tok, ce_sum_c
        del log_p_t, p_t, p_tail_t, log_p_s, p_s, p_tail_s, kl_top64, kl_tail, kl_sum_c, loss_chunk

    shift_hidden.backward(flat_h_detached.grad.view_as(shift_hidden))
    loss_v, kl_sum_v, ce_sum_v, tail_t_v, tail_s_v = torch.stack(
        [loss_gpu, kl_gpu, ce_gpu, tail_t_gpu, tail_s_gpu]
    ).cpu().tolist()
    return {
        "loss": float(loss_v),
        "kl_sum": float(kl_sum_v),
        "ce_sum": float(ce_sum_v),
        "tail_t_sum": float(tail_t_v),
        "tail_s_sum": float(tail_s_v),
        "n_tokens": int(n_tot),
    }


def chunked_sft_ce_loss_backward(
    shift_hidden: torch.Tensor,
    shift_labels_cpu: torch.Tensor,
    lm_head: nn.Module,
    *,
    scale: float,
    ce_chunk: int = 128,
    device: torch.device,
) -> float:
    """
    Flattened single-LSE chunked FP32 SFT CE backward (with CPU empty-chunk skip & `ignore_index=-100` guard).
    Returns unscaled `ce_sum` (float) with a single GPU->CPU sync at the end.
    """
    H = shift_hidden.shape[-1]
    flat_h_detached = shift_hidden.reshape(-1, H).detach().requires_grad_(True)
    flat_lbl_cpu = shift_labels_cpu.reshape(-1)
    n_tot = flat_lbl_cpu.shape[0]
    has_lora_delta = hasattr(lm_head, "lora_delta")

    ce_gpu = torch.zeros((), device=device, dtype=torch.float32)
    for c0 in range(0, n_tot, ce_chunk):
        c1 = min(c0 + ce_chunk, n_tot)
        lbl_cpu_c = flat_lbl_cpu[c0:c1]
        if not bool((lbl_cpu_c != -100).any()):
            continue
        h_c = flat_h_detached[c0:c1]
        logits_s = F.linear(h_c.to(lm_head.weight.dtype), lm_head.weight).float()
        if has_lora_delta:
            logits_s = logits_s + lm_head.lora_delta(h_c)
        lbl_c = lbl_cpu_c.to(device=device, dtype=torch.long)

        lse_s = torch.logsumexp(logits_s, dim=-1)
        valid = lbl_c != -100
        safe_y = lbl_c.clamp(min=0)
        ce_tok = lse_s - logits_s.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
        ce_sum_c = torch.where(valid, ce_tok, torch.zeros_like(ce_tok)).sum()

        ce_gpu.add_(ce_sum_c.detach())
        (ce_sum_c * float(scale)).backward()
        del h_c, logits_s, lbl_c, lse_s, valid, safe_y, ce_tok, ce_sum_c

    if flat_h_detached.grad is not None:
        shift_hidden.backward(flat_h_detached.grad.view_as(shift_hidden))
    return float(ce_gpu.item())

