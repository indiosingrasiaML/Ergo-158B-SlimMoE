"""
Micro-benchmark (2 min) on gfx1151 (ROCm) to:
  1. Test SDPA with `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` + verify exact parity of
     `attention_mask=None` vs HF 4D sliding-window mask at `T=512`.
  2. Anatomize WHY `ErgoMxfp4Experts` backward takes 373 ms/L (B1_T512) -> 818 ms/L (B3_T512).
  3. Benchmark pure-PyTorch zero-atomic contiguous CSR variants + memory-saving custom
     `post_expert_norm` autograd Function + probe `torch._grouped_mm` on PyTorch 2.12 ROCm 7.14,
     verifying strict numeric parity (fwd, grad_x, grad_post_expert_norm) against baseline.
"""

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

from ergo_v4_modules import (
    ErgoMxfp4Experts,
    _Mxfp4LinearFn,
    _build_byte_lut,
    dequant_mxfp4_bf16,
)


def time_cuda(fn, warmup: int = 2, iters: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / float(iters)


def probe_sdpa(q, k, v, attn_mask, is_causal, enable_gqa):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    supported = []
    for name, bk in [
        ("FLASH", SDPBackend.FLASH_ATTENTION),
        ("EFFICIENT", SDPBackend.EFFICIENT_ATTENTION),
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
    return supported


# --- Custom zero-atomic gather/unpermute autograd Function ---
class _ZeroAtomicTokenPermuteFn(torch.autograd.Function):
    """
    Forward:  x_sorted = x[s_tok]  ([N, H] -> [N*K, H])
    Backward: grad_x   = grad_x_sorted[inv_order].view(N, K, H).sum(dim=1)  (ZERO atomicAdd!)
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
        # Reorder back to [N, K, H] and sum over K=8 in FP32 for exact parity, cast back to grad_sorted.dtype
        grad_x = grad_sorted.index_select(0, inv_order).view(ctx.N, ctx.K, -1).float().sum(dim=1).to(grad_sorted.dtype)
        return grad_x, None, None, None, None


class _PostExpertNormCombineFn(torch.autograd.Function):
    """
    Fused memory-minimal autograd for:
      o_unperm = o_sorted[inv_order].view(N, K, H)  [actually works directly in sorted order!]
      o_norm   = rms_norm(o_sorted.float(), eps) * weight[s_e]
      out      = (o_norm[inv_order].view(N, K, H) * top_k_weights.unsqueeze(-1)).sum(dim=1)

    Saves ONLY `o_sorted` in BF16 (64 MiB @ T=512 instead of 512 MiB of FP32 intermediates!)
    + `inv_rms` in FP32 (16 KiB) + `s_e` / `inv_order` / `top_k_weights_sorted`.
    In backward:
      - Computes `grad_o_sorted` cleanly without storing 4x FP32 tensors.
      - Computes `grad_w` cleanly via `torch.zeros_like(weight).index_add_(0, s_e, ...)` (or segmented sum).
    """

    @staticmethod
    def forward(
        ctx,
        o_sorted_bf16: torch.Tensor,  # [N*K, H] bf16
        weight: torch.Tensor,         # [E, H] fp32
        s_e: torch.Tensor,            # [N*K] long (sorted expert id per row)
        inv_order: torch.Tensor,      # [N*K] long (maps sorted -> flat [N*K])
        order: torch.Tensor,          # [N*K] long (maps flat -> sorted)
        top_k_weights: torch.Tensor,  # [N, K] fp32
        eps: float,
        counts: list[int],
        use_loop_grad_w: bool,
    ):
        N, K = top_k_weights.shape
        H = o_sorted_bf16.shape[-1]
        o_f = o_sorted_bf16.float()
        # inv_rms: [N*K, 1] fp32
        inv_rms = torch.rsqrt(o_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        o_unit = o_f * inv_rms
        w_row = weight.index_select(0, s_e)  # [N*K, H] fp32
        w_tok_sorted = top_k_weights.reshape(-1).index_select(0, order).unsqueeze(-1)  # [N*K, 1] fp32
        o_scaled = (o_unit * w_row) * w_tok_sorted  # [N*K, H] fp32
        out = o_scaled.index_select(0, inv_order).view(N, K, H).sum(dim=1)

        ctx.save_for_backward(o_sorted_bf16, inv_rms, weight, s_e, order, w_tok_sorted)
        ctx.eps = eps
        ctx.N = N
        ctx.K = K
        ctx.counts = counts
        ctx.use_loop_grad_w = use_loop_grad_w
        return out.to(o_sorted_bf16.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        o_sorted_bf16, inv_rms, weight, s_e, order, w_tok_sorted = ctx.saved_tensors
        N, K = ctx.N, ctx.K
        H = o_sorted_bf16.shape[-1]

        # grad_out: [N, H] -> expand to [N, K, H] -> permute to sorted [N*K, H] and scale by top_k_weight
        # Note: order maps flat (t*K+k) -> sorted; wait: o_scaled_unperm[u] = o_scaled[inv_order[u]]
        # So dL/d(o_scaled)[p] = dL/d(o_scaled_unperm)[order[p]]!
        # Let's verify: out[t] = sum_k o_scaled[inv_order[t*K + k]].
        # Since inv_order[order[p]] == p, row p contributes to token (order[p] // K).
        tok_for_sorted = torch.div(order, K, rounding_mode="floor")
        g_row = grad_out.float().index_select(0, tok_for_sorted) * w_tok_sorted  # [N*K, H] fp32

        o_f = o_sorted_bf16.float()
        o_unit = o_f * inv_rms  # [N*K, H] fp32

        # grad_w[e] = sum_{p in expert e} g_row[p] * o_unit[p]
        grad_w_contrib = g_row * o_unit  # [N*K, H] fp32
        if ctx.use_loop_grad_w:
            # Contiguous per-expert slice sum: ZERO atomicAdd!
            grad_w = torch.zeros_like(weight)
            off = 0
            for e, cnt in enumerate(ctx.counts):
                if cnt == 0:
                    continue
                grad_w[e] = grad_w_contrib[off : off + cnt].sum(dim=0)
                off += cnt
        else:
            grad_w = torch.zeros_like(weight)
            grad_w.index_add_(0, s_e, grad_w_contrib)

        # RMSNorm backward w.r.t. o_f:
        # y_i = o_f_i * inv_rms * w_i
        # g_u = g_row * w_row
        # dL/do_f = inv_rms * (g_u - o_unit * mean(g_u * o_unit, dim=-1, keepdim=True))
        w_row = weight.index_select(0, s_e)
        g_u = g_row * w_row
        dot_mean = (g_u * o_unit).mean(dim=-1, keepdim=True)
        grad_o = (inv_rms * (g_u - o_unit * dot_mean)).to(o_sorted_bf16.dtype)

        return grad_o, grad_w, None, None, None, None, None, None, None


def run_v1_contiguous_experts(
    mod: ErgoMxfp4Experts,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    use_fused_norm: bool = True,
    use_loop_grad_w: bool = False,
) -> torch.Tensor:
    num_tokens, num_top_k = top_k_index.shape
    H = mod.hidden_size
    x_bf16 = hidden_states.to(torch.bfloat16)

    with torch.no_grad():
        flat_e = top_k_index.reshape(-1).clamp(0, mod.num_experts - 1)
        order = torch.argsort(flat_e, stable=True)
        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
        s_e = flat_e.index_select(0, order)
        s_tok = torch.div(order, num_top_k, rounding_mode="floor")
        counts = torch.bincount(flat_e, minlength=mod.num_experts).cpu().tolist()

    # Zero-atomic gather: backward is unpermute + sum(dim=1) over K=8!
    x_sorted = _ZeroAtomicTokenPermuteFn.apply(x_bf16, s_tok, inv_order, num_tokens, num_top_k)

    outs = []
    offset = 0
    for e, cnt in enumerate(counts):
        if cnt == 0:
            continue
        x_e = x_sorted[offset : offset + cnt]
        offset += cnt
        h_e = F.relu(_Mxfp4LinearFn.apply(x_e, mod.up_proj[e], mod.up_proj_scale[e], mod._fp4_lut)).pow(2)
        o_e = _Mxfp4LinearFn.apply(h_e, mod.down_proj[e], mod.down_proj_scale[e], mod._fp4_lut)
        outs.append(o_e)

    o_sorted = torch.cat(outs, dim=0)  # [N*K, H] bf16; backward is zero-copy split!

    if use_fused_norm:
        out = _PostExpertNormCombineFn.apply(
            o_sorted,
            mod.post_expert_norm.weight,
            s_e,
            inv_order,
            order,
            top_k_weights.float(),
            mod.rms_norm_eps,
            counts,
            use_loop_grad_w,
        )
        return out.to(hidden_states.dtype)
    else:
        o_flat = o_sorted.float()
        o_norm = F.rms_norm(o_flat, (H,), eps=mod.rms_norm_eps) * mod.post_expert_norm.weight[s_e].float()
        o_unperm = o_norm.index_select(0, inv_order).view(num_tokens, num_top_k, H)
        final_h = (o_unperm * top_k_weights.float().unsqueeze(-1)).sum(dim=1)
        return final_h.to(hidden_states.dtype)


# --- Variant 3: Batched-expert chunk dequant + torch._grouped_mm (if supported on ROCm 7.14!) ---
class _Mxfp4GroupedLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_chunk: torch.Tensor, pk_chunk: torch.Tensor, sc_chunk: torch.Tensor, lut: torch.Tensor, offs_chunk: torch.Tensor):
        ctx.save_for_backward(pk_chunk, sc_chunk, lut, offs_chunk)
        w = dequant_mxfp4_bf16(pk_chunk, sc_chunk, lut)  # [G, Out, In] bf16
        # grouped_mm expects A: [M_tot, K], B: [G, K, N] -> transpose last 2 dims of w
        return torch._grouped_mm(x_chunk, w.transpose(1, 2), offs=offs_chunk)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        pk_chunk, sc_chunk, lut, offs_chunk = ctx.saved_tensors
        w = dequant_mxfp4_bf16(pk_chunk, sc_chunk, lut)  # [G, Out, In] bf16
        # grad_x = grad_out @ w ([M_tot, Out] @ [G, Out, In] -> [M_tot, In])
        grad_x = torch._grouped_mm(grad_out, w, offs=offs_chunk)
        return grad_x, None, None, None, None


def test_grouped_mm_available(device: torch.device) -> bool:
    if not hasattr(torch, "_grouped_mm"):
        return False
    try:
        G = 8
        offs = torch.arange(16, G * 16 + 1, 16, device=device, dtype=torch.int32)
        x = torch.randn((G * 16, 8192), device=device, dtype=torch.bfloat16)
        w = torch.randn((G, 512, 8192), device=device, dtype=torch.bfloat16)
        y = torch._grouped_mm(x, w.transpose(1, 2), offs=offs)
        torch.cuda.synchronize()
        return y.shape == (G * 16, 512)
    except Exception as e:
        print(f"  [probe torch._grouped_mm] NOT available / failed: {type(e).__name__}: {e}", flush=True)
        return False


def run_v3_grouped_mm_experts(
    mod: ErgoMxfp4Experts,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    group_chunk: int = 32,
) -> torch.Tensor:
    num_tokens, num_top_k = top_k_index.shape
    E = mod.num_experts
    x_bf16 = hidden_states.to(torch.bfloat16)

    with torch.no_grad():
        flat_e = top_k_index.reshape(-1).clamp(0, E - 1)
        order = torch.argsort(flat_e, stable=True)
        inv_order = torch.empty_like(order)
        inv_order[order] = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
        s_e = flat_e.index_select(0, order)
        s_tok = torch.div(order, num_top_k, rounding_mode="floor")
        counts_t = torch.bincount(flat_e, minlength=E)
        offs_all = torch.cumsum(counts_t, dim=0, dtype=torch.int32)
        # Only need chunk boundary offsets (E // group_chunk ints, e.g. 8 ints!), or 1 full sync if chunking
        chunk_ends = [0] + offs_all[group_chunk - 1 :: group_chunk].cpu().tolist()

    x_sorted = _ZeroAtomicTokenPermuteFn.apply(x_bf16, s_tok, inv_order, num_tokens, num_top_k)

    outs = []
    n_chunks = E // group_chunk
    for ci in range(n_chunks):
        e0 = ci * group_chunk
        e1 = e0 + group_chunk
        r0 = chunk_ends[ci]
        r1 = chunk_ends[ci + 1]
        if r1 == r0:
            continue
        x_c = x_sorted[r0:r1]
        offs_c = (offs_all[e0:e1] - r0).contiguous()
        h_c = F.relu(
            _Mxfp4GroupedLinearFn.apply(
                x_c, mod.up_proj[e0:e1], mod.up_proj_scale[e0:e1], mod._fp4_lut, offs_c
            )
        ).pow(2)
        o_c = _Mxfp4GroupedLinearFn.apply(
            h_c, mod.down_proj[e0:e1], mod.down_proj_scale[e0:e1], mod._fp4_lut, offs_c
        )
        outs.append(o_c)

    o_sorted = torch.cat(outs, dim=0)
    out = _PostExpertNormCombineFn.apply(
        o_sorted,
        mod.post_expert_norm.weight,
        s_e,
        inv_order,
        order,
        top_k_weights.float(),
        mod.rms_norm_eps,
        [],
        False,
    )
    return out.to(hidden_states.dtype)


def main():
    assert torch.cuda.is_available()
    device = torch.device("cuda:0")
    with open(os.path.join(DEFAULT_MODEL_DIR, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    print(
        f"=== Micro-Benchmark: AOTriton SDPA + MXFP4 Backward Anatomy | "
        f"TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL={os.environ.get('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL', 'UNSET')} ===",
        flush=True,
    )

    # 1. SDPA with AOTriton experimental enabled + exact parity check at T=512
    print("\n--- [1] SDPA Backend & Speed (1L -> 64L GC) + T=512 Parity Check ---", flush=True)
    n_q, n_kv, hd, sw = int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]), int(cfg["head_dim"]), int(cfg["local_attention_window"])
    n_rep = n_q // n_kv
    scale = hd ** -0.5

    for B, T in [(1, 512), (1, 1024), (3, 512)]:
        q = torch.randn((B, n_q, T, hd), device=device, dtype=torch.bfloat16)
        k = torch.randn((B, n_kv, T, hd), device=device, dtype=torch.bfloat16)
        v = torch.randn((B, n_kv, T, hd), device=device, dtype=torch.bfloat16)
        g = torch.randn((B, n_q, T, hd), device=device, dtype=torch.bfloat16)

        qi = torch.arange(T, device=device)[None, None, :, None]
        ki = torch.arange(T, device=device)[None, None, None, :]
        sw_mask = ((ki <= qi) & (ki > qi - sw)).expand(B, 1, T, T).contiguous()

        kr_p = k[:, :, None, :, :].expand(B, n_kv, n_rep, T, hd).reshape(B, n_q, T, hd)
        vr_p = v[:, :, None, :, :].expand(B, n_kv, n_rep, T, hd).reshape(B, n_q, T, hd)
        bk_full = probe_sdpa(q, k, v, None, True, True)
        bk_sw = probe_sdpa(q, kr_p, vr_p, sw_mask, False, False)

        # Parity check at T=512
        if B == 1 and T == 512:
            o_causal = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True, scale=scale, enable_gqa=True)
            o_sw = F.scaled_dot_product_attention(q, kr_p, vr_p, attn_mask=sw_mask, is_causal=False, scale=scale)
            diff = (o_causal.float() - o_sw.float()).abs().max().item()
            print(f"  [PARITY T=512] max_abs_diff(is_causal=True GQA vs HF 4D sliding_512 bool mask) = {diff:.6e}", flush=True)
            del o_causal, o_sw
        del kr_p, vr_p

        def _run_full(bwd):
            qt, kt, vt = q.detach().requires_grad_(bwd), k.detach().requires_grad_(bwd), v.detach().requires_grad_(bwd)
            o = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=None, is_causal=True, scale=scale, enable_gqa=True)
            if bwd:
                o.backward(g)

        def _run_sw(bwd):
            qt, kt, vt = q.detach().requires_grad_(bwd), k.detach().requires_grad_(bwd), v.detach().requires_grad_(bwd)
            kr = kt[:, :, None, :, :].expand(B, n_kv, n_rep, T, hd).reshape(B, n_q, T, hd)
            vr = vt[:, :, None, :, :].expand(B, n_kv, n_rep, T, hd).reshape(B, n_q, T, hd)
            o = F.scaled_dot_product_attention(qt, kr, vr, attn_mask=sw_mask, is_causal=False, scale=scale)
            if bwd:
                o.backward(g)

        ff, ffb = time_cuda(lambda: _run_full(False), 2, 5), time_cuda(lambda: _run_full(True), 2, 5)
        sf, sfb = time_cuda(lambda: _run_sw(False), 2, 5), time_cuda(lambda: _run_sw(True), 2, 5)
        gc_hf = (16 * (ff + ffb) + 48 * (sf + sfb)) / 1000.0
        gc_all_causal = (64 * (ff + ffb)) / 1000.0
        print(
            f"  B{B}_T{T}: full_bk={bk_full} (fwd={ff:.2f}ms fb={ffb:.2f}ms) | "
            f"sw_bk={bk_sw} (fwd={sf:.2f}ms fb={sfb:.2f}ms) | "
            f"64L(GC) HF={gc_hf:.2f}s vs mask=None={gc_all_causal:.2f}s",
            flush=True,
        )
        del q, k, v, g, sw_mask
        torch.cuda.empty_cache()

    # 2. Probe torch._grouped_mm
    has_gmm = test_grouped_mm_available(device)
    print(f"\n--- [2] torch._grouped_mm available on gfx1151: {has_gmm} ---", flush=True)

    # 3. MXFP4 Experts Backward Anatomy & Variants
    E, K, H, D, eps = int(cfg["num_experts"]), int(cfg["num_experts_per_tok"]), int(cfg["hidden_size"]), int(cfg["moe_intermediate_size"]), float(cfg["rms_norm_eps"])
    mod = ErgoMxfp4Experts(E, H, D, rms_norm_eps=eps).to(device)
    with torch.no_grad():
        mod.up_proj.random_(0, 256)
        mod.up_proj_scale.fill_(121)
        mod.down_proj.random_(0, 256)
        mod.down_proj_scale.fill_(121)
        mod.post_expert_norm.weight.uniform_(0.8, 1.2)
        mod.register_buffer("_fp4_lut", _build_byte_lut(device), persistent=False)

    for B, T in [(1, 512), (3, 512)]:
        N = B * T
        print(f"\n--- [3] ErgoMxfp4Experts Anatomy & Variants (B{B}_T{T}, N={N}) ---", flush=True)
        torch.manual_seed(42)
        x0 = (torch.randn((N, H), device=device, dtype=torch.bfloat16) * 0.25).contiguous()
        g0 = (torch.randn((N, H), device=device, dtype=torch.bfloat16) * 0.25).contiguous()
        # Balanced realistic top-k routing (every expert gets ~N*K/E tokens)
        router_logits = torch.randn((N, E), device=device, dtype=torch.float32)
        scores = router_logits.sigmoid()
        topk_idx = scores.topk(K, sorted=False).indices
        topk_w = scores.gather(1, topk_idx)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20) * float(cfg["moe_routed_scaling_factor"])).to(torch.bfloat16).float()

        # Reference baseline outputs & grads
        mod.post_expert_norm.weight.requires_grad_(True)
        mod.zero_grad(set_to_none=True)
        x_ref = x0.detach().requires_grad_(True)
        y_ref = mod(x_ref, topk_idx, topk_w)
        y_ref.backward(g0)
        gx_ref = x_ref.grad.detach().clone()
        gw_ref = mod.post_expert_norm.weight.grad.detach().clone()
        y_ref = y_ref.detach().clone()
        torch.cuda.synchronize()

        def bench_variant(name, fn, check_parity=True, norm_grad=True):
            mod.post_expert_norm.weight.requires_grad_(norm_grad)
            if check_parity:
                mod.zero_grad(set_to_none=True)
                xt = x0.detach().requires_grad_(True)
                yt = fn(xt)
                yt.backward(g0)
                torch.cuda.synchronize()
                dy = (yt.float() - y_ref.float()).abs().max().item()
                dgx = (xt.grad.float() - gx_ref.float()).abs().max().item()
                dgw = (mod.post_expert_norm.weight.grad.float() - gw_ref.float()).abs().max().item() if norm_grad else -1.0
                par_str = f" | diff(y={dy:.2e}, gx={dgx:.2e}, gw={dgw:.2e})"
            else:
                par_str = ""

            # Measure activation memory delta (forward only)
            torch.cuda.empty_cache()
            base_m = torch.cuda.memory_allocated(device)
            xt = x0.detach().requires_grad_(True)
            yt = fn(xt)
            torch.cuda.synchronize()
            act_mib = (torch.cuda.memory_allocated(device) - base_m) / (1024 ** 2)
            del xt, yt
            torch.cuda.empty_cache()

            def _fwd():
                xt = x0.detach().requires_grad_(True)
                return fn(xt)

            def _fb():
                mod.zero_grad(set_to_none=True)
                xt = x0.detach().requires_grad_(True)
                yt = fn(xt)
                yt.backward(g0)

            fwd_ms = time_cuda(_fwd, warmup=1, iters=3)
            fb_ms = time_cuda(_fb, warmup=1, iters=3)
            bwd_ms = max(0.0, fb_ms - fwd_ms)
            gc63_s = (fwd_ms + fb_ms) * 63.0 / 1000.0
            print(
                f"  {name:28s}: fwd={fwd_ms:6.1f}ms | bwd={bwd_ms:6.1f}ms | fb={fb_ms:6.1f}ms | "
                f"63L(GC)={gc63_s:5.2f}s | act={act_mib:6.1f}MiB{par_str}",
                flush=True,
            )

        bench_variant("v0_baseline", lambda x: mod(x, topk_idx, topk_w), check_parity=False, norm_grad=True)
        bench_variant("v0_diag_no_norm_grad", lambda x: mod(x, topk_idx, topk_w), check_parity=False, norm_grad=False)
        bench_variant("v1a_csr_std_norm", lambda x: run_v1_contiguous_experts(mod, x, topk_idx, topk_w, use_fused_norm=False))
        bench_variant("v1b_csr_fused_norm_idxadd", lambda x: run_v1_contiguous_experts(mod, x, topk_idx, topk_w, use_fused_norm=True, use_loop_grad_w=False))
        bench_variant("v1c_csr_fused_norm_loopw", lambda x: run_v1_contiguous_experts(mod, x, topk_idx, topk_w, use_fused_norm=True, use_loop_grad_w=True))
        if has_gmm:
            for gchk in (16, 32, 64):
                bench_variant(f"v3_grouped_mm_G{gchk}", lambda x, g=gchk: run_v3_grouped_mm_experts(mod, x, topk_idx, topk_w, group_chunk=g))

        del x0, g0, router_logits, scores, topk_idx, topk_w, y_ref, gx_ref, gw_ref
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
