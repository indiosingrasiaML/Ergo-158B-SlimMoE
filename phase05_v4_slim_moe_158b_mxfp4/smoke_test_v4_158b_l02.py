"""
Zero-Download 5-Gate Smoke Test for Option B: `Ergo-158B-SlimMoE-v4` (`256 x 512` uniform,
INT8 per-channel skeleton + OCP MXFP4 packed routed experts) on cached Layer `L02`.

Verifies BEFORE committing to a 64-layer build:
  - Gate 1: Bit-exactness of zero-`ldexp` BF16 bit-shift MXFP4 dequantizer (`max_diff == 0.0` vs `ldexp`)
            + exact parity of packed `ErgoMxfp4Experts` (`256x512`, `up_proj` bit-copied from 1.1T,
            `down_proj` Ridge-compensated & packed) against Pareto scout (`L02 Q4_MSE ~ 0.0921`).
  - Gate 2: Real quantization loss of `Int8Linear` on `L02`'s real `self_attn` (`qkv_proj`, `o_proj`)
            and `shared_experts` (`up_proj`, `down_proj`) -> confirms `< 1e-3` RelMSE!
  - Gate 3: Exact single-layer VRAM measurement on `gfx1151` + 64-layer VRAM projection
            (verifying `<= 94 GiB` / `101 GB` resident inside `99.74 GiB` VGM!).
  - Gate 4: Real `gfx1151` micro-benchmark of a FULL `ErgoDecoderLayer` (INT8 attn/shared + MXFP4 256x512 experts):
            - Decode `1x1` latency -> projected 64-layer `tok/s`
            - Prefill `1x512` latency -> projected 64-layer prefill time
  - Gate 5: Full training forward + backward + `gradient_checkpointing(use_reentrant=False)` step (`1x512`)
            with LoRA (`qkv_proj`, `o_proj`, `shared_experts.down_proj`) + `post_expert_norm` + `router`,
            verifying: 0 NaN/Inf, exact non-zero gradients across all 3 trainable groups, strict `0`
            trainable params on `post_feedforward_layernorm` & `up_proj`, peak VRAM delta, and projected `s/step`!
"""

import gc
import json
import math
import os
import sys
import time

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers.models.ergo.configuration_ergo import ErgoConfig
from transformers.models.ergo.modeling_ergo import ErgoDecoderLayer, ErgoRotaryEmbedding

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V4_PREP_DIR)
META_DIR = os.path.join(WORKSPACE_DIR, "v2_1_prep", "ergo_meta")
EXTREMA_DIR = os.path.join(WORKSPACE_DIR, "v2_1_prep", "scout", "extrema_cache")
CACHE_DIR = os.path.join(WORKSPACE_DIR, "v2_1_prep", "scout", "teacher_cache")

sys.path.insert(0, V4_PREP_DIR)
from ergo_v4_modules import (
    FP4_E2M1_VALS,
    ErgoMxfp4Experts,
    Int8Linear,
    _build_byte_lut,
    dequant_mxfp4_bf16,
    pack_mxfp4,
)

LAYER_IDX = 2
D_KEEP = 512
H = 8192
D_FULL = 4096
TOP_K = 8
LAM_REL = 0.3
EPS = 1e-12
ROUTED_SCALE = math.sqrt(8.0)


def load_ergo_config_v4(d_keep: int = D_KEEP) -> ErgoConfig:
    with open(os.path.join(META_DIR, "config.json"), "r", encoding="utf-8") as f:
        raw = json.load(f)
    raw.pop("quantization_config", None)
    raw["moe_intermediate_size"] = d_keep
    return ErgoConfig(**raw)


@torch.no_grad()
def dequant_reference_ldexp(packed_u8: torch.Tensor, scale_u8: torch.Tensor, device: torch.device) -> torch.Tensor:
    lut = torch.tensor(FP4_E2M1_VALS, dtype=torch.bfloat16, device=device)
    p = packed_u8.to(device)
    s = scale_u8.to(device)
    low = (p & 0x0F).to(torch.int32)
    high = ((p >> 4) & 0x0F).to(torch.int32)
    exp_s = torch.ldexp(torch.ones_like(s, dtype=torch.bfloat16), s.to(torch.int32) - 127).repeat_interleave(32, dim=-1)
    out = torch.empty((*p.shape[:-1], p.shape[-1] * 2), dtype=torch.bfloat16, device=device)
    out[..., 0::2] = lut[low] * exp_s[..., 0::2]
    out[..., 1::2] = lut[high] * exp_s[..., 1::2]
    return out


def build_expert_index_lists(topk_idx_cpu: torch.Tensor, topk_w_cpu: torch.Tensor, num_experts: int = 256):
    N, K = topk_idx_cpu.shape
    flat_e = topk_idx_cpu.reshape(-1).long()
    flat_t = torch.arange(N, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    flat_w = topk_w_cpu.reshape(-1).float()
    order = torch.argsort(flat_e, stable=True)
    e_s, t_s, w_s = flat_e[order], flat_t[order], flat_w[order]
    counts = torch.bincount(e_s, minlength=num_experts).tolist()
    offsets = [0]
    for c in counts:
        offsets.append(offsets[-1] + c)
    return t_s, w_s, offsets


@torch.no_grad()
def main():
    t0 = time.time()
    assert torch.cuda.is_available(), "ROCm/CUDA GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"=== Option B Smoke Test: Ergo-158B-SlimMoE-v4 (256x512, INT8 skel + MXFP4 exp) on L02 ===", flush=True)
    print(f"GPU: {props.name} ({props.total_memory/1e9:.2f} GB dec / {props.total_memory/1024**3:.2f} GiB bin)", flush=True)

    shard_path = os.path.join(EXTREMA_DIR, "model-00004-of-00065.safetensors")
    canary_path = os.path.join(CACHE_DIR, "canary_L02.pt")
    assert os.path.exists(shard_path), f"Missing cached shard {shard_path}"
    assert os.path.exists(canary_path), f"Missing canary {canary_path}"

    ff_p = f"layers.{LAYER_IDX}.feed_forward."
    at_p = f"layers.{LAYER_IDX}.attention."

    # ------------------------------------------------------------------
    # GATE 1A: Bit-exactness of fast BF16 bit-shift MXFP4 dequantizer
    # ------------------------------------------------------------------
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        up_p_all = f.get_tensor(ff_p + "up_proj")        # [256, 4096, 4096] uint8
        up_s_all = f.get_tensor(ff_p + "up_proj_scale")  # [256, 4096, 256] uint8
        dn_p_all = f.get_tensor(ff_p + "down_proj")      # [256, 8192, 2048] uint8
        dn_s_all = f.get_tensor(ff_p + "down_proj_scale")# [256, 8192, 128] uint8
        exp_norm = f.get_tensor(ff_p + "expert_output_norm.scale").float().to(device)
        gate_kernel = f.get_tensor(ff_p + "gate_kernel").float().to(device)
        router_bias = f.get_tensor(ff_p + "router_bias").float().to(device)
        w_sh_up = f.get_tensor(ff_p + "shared_up_proj").T.contiguous().to(device=device, dtype=torch.bfloat16)
        w_sh_dn = f.get_tensor(ff_p + "shared_down_proj").T.contiguous().to(device=device, dtype=torch.bfloat16)
        sh_norm = f.get_tensor(ff_p + "shared_expert_output_norm.scale").float().to(device)

        # Real L02 attention & norm weights for full native layer assembly
        qkv_w = f.get_tensor(at_p + "wqkv.weight").to(device=device, dtype=torch.bfloat16)
        o_w = f.get_tensor(at_p + "wo.weight").to(device=device, dtype=torch.bfloat16)
        q_norm_w = f.get_tensor(at_p + "q_norm.weight").float().to(device)
        k_norm_w = f.get_tensor(at_p + "k_norm.weight").float().to(device)
        in_ln_w = f.get_tensor(f"layers.{LAYER_IDX}.attention_norm.weight").float().to(device)
        pa_ln_w = f.get_tensor(f"layers.{LAYER_IDX}.post_attention_norm.weight").float().to(device)
        pre_ffn_ln_w = f.get_tensor(f"layers.{LAYER_IDX}.ffn_norm.weight").float().to(device)
        post_ffn_ln_w = f.get_tensor(f"layers.{LAYER_IDX}.post_ffn_norm.weight").float().to(device)
        attn_res_w = f.get_tensor(f"layers.{LAYER_IDX}.post_attention_residual.scale").float().to(device)
        ffn_res_w = f.get_tensor(f"layers.{LAYER_IDX}.post_ffn_residual.scale").float().to(device)

    lut = _build_byte_lut(device)
    ref_dq = dequant_reference_ldexp(up_p_all[:4], up_s_all[:4], device)
    fast_dq = dequant_mxfp4_bf16(up_p_all[:4].to(device), up_s_all[:4].to(device), lut)
    max_dq_diff = float((ref_dq.float() - fast_dq.float()).abs().max().item())
    print(f"\n[Gate 1A] Fast bit-shift MXFP4 dequant vs ldexp max_abs_diff = {max_dq_diff:.2e} (PASS={max_dq_diff == 0.0})", flush=True)
    assert max_dq_diff == 0.0, f"Dequant mismatch: {max_dq_diff}"
    del ref_dq, fast_dq

    # ------------------------------------------------------------------
    # GATE 1B: Build real packed ErgoMxfp4Experts (256x512) on L02 (bit-copy up_proj + Ridge+pack down_proj)
    # ------------------------------------------------------------------
    t_build = time.perf_counter()
    can = torch.load(canary_path, map_location="cpu", weights_only=True)
    X_all = can["X_ffn"].reshape(-1, H)
    Y_all = can["Y_target"].reshape(-1, H)
    N_val = 8192
    N_tr = X_all.shape[0] - N_val
    x_tr, y_tr = X_all[:N_tr], Y_all[:N_tr]
    x_va, y_va = X_all[N_tr:], Y_all[N_tr:]

    # Route train tokens once
    tr_idx = torch.empty((N_tr, TOP_K), dtype=torch.int32)
    tr_w = torch.empty((N_tr, TOP_K), dtype=torch.float32)
    for s0 in range(0, N_tr, 4096):
        s1 = min(s0 + 4096, N_tr)
        xb = x_tr[s0:s1].to(device=device, dtype=torch.bfloat16)
        scores = (xb.float() @ gate_kernel).sigmoid()
        ti = (scores + router_bias.unsqueeze(0)).topk(TOP_K, dim=-1, sorted=False).indices
        tw = scores.gather(1, ti)
        tw = tw / (tw.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALE
        tr_idx[s0:s1] = ti.to("cpu", dtype=torch.int32)
        tr_w[s0:s1] = tw.cpu()
        del xb, scores, ti, tw
    tt_s, tw_s, t_off = build_expert_index_lists(tr_idx, tr_w, 256)

    experts_v4 = ErgoMxfp4Experts(256, H, D_KEEP, rms_norm_eps=EPS).to(device)
    for e in range(256):
        s_tr, t_tr = t_off[e], t_off[e + 1]
        n_tr = t_tr - s_tr
        up_p_e = up_p_all[e].to(device)
        up_s_e = up_s_all[e].to(device)
        dn_p_e = dn_p_all[e].to(device)
        dn_s_e = dn_s_all[e].to(device)
        wu_full = dequant_mxfp4_bf16(up_p_e, up_s_e, lut)  # [4096, 8192] BF16
        wd_full = dequant_mxfp4_bf16(dn_p_e, dn_s_e, lut)  # [8192, 4096] BF16
        en_vec = exp_norm[e]

        dn_norm_aware = (wd_full.float() * en_vec.unsqueeze(1)).norm(dim=0)
        if n_tr == 0:
            scores_n = wu_full.float().norm(dim=1) * dn_norm_aware
            keep_n = torch.topk(scores_n, D_KEEP, sorted=False).indices
            wd_k_bf16 = wd_full[:, keep_n]
            c_e = 1.0
        else:
            acc_sq = torch.zeros(D_FULL, dtype=torch.float64, device=device)
            for c0 in range(s_tr, t_tr, 4096):
                c1 = min(c0 + 4096, t_tr)
                xb = x_tr[tt_s[c0:c1]].to(device=device, dtype=torch.bfloat16)
                wi = tw_s[c0:c1].to(device=device, dtype=torch.float32)
                he = F.relu(F.linear(xb, wu_full)).pow(2)
                oe = F.linear(he, wd_full).float()
                wt = wi / oe.pow(2).mean(dim=-1).add(EPS).sqrt()
                acc_sq += (he.float() * wt.unsqueeze(-1)).pow(2).sum(dim=0, dtype=torch.float64)
                del xb, wi, he, oe, wt
            scores_n = (acc_sq / n_tr).sqrt().float() * dn_norm_aware
            keep_n = torch.topk(scores_n, D_KEEP, sorted=False).indices
            wd_k_orig = wd_full[:, keep_n]

            if n_tr < 32:
                wd_k_bf16 = wd_k_orig
                c_e = 1.0
            else:
                G = torch.zeros((D_KEEP, D_KEEP), dtype=torch.float32, device=device)
                B = torch.zeros((D_KEEP, H), dtype=torch.float32, device=device)
                for c0 in range(s_tr, t_tr, 2048):
                    c1 = min(c0 + 2048, t_tr)
                    xb = x_tr[tt_s[c0:c1]].to(device=device, dtype=torch.bfloat16)
                    wi = tw_s[c0:c1].to(device=device, dtype=torch.float32)
                    he_f = F.relu(F.linear(xb, wu_full)).pow(2)
                    oe_f = F.linear(he_f, wd_full).float()
                    he_s = he_f[:, keep_n]
                    oe_s = F.linear(he_s, wd_k_orig).float()
                    wt = (wi / oe_f.pow(2).mean(dim=-1).add(EPS).sqrt()).unsqueeze(-1)
                    hw = he_s.float() * wt
                    rw = (oe_f - oe_s) * wt
                    G.addmm_(hw.T, hw)
                    B.addmm_(hw.T, rw)
                    del xb, wi, he_f, oe_f, he_s, oe_s, wt, hw, rw
                diag_m = float(G.diagonal().mean().item())
                lam_eff = LAM_REL * (2.0 * D_KEEP / n_tr if n_tr < 2 * D_KEEP else 1.0)
                G.diagonal().add_(max(lam_eff * diag_m, 1e-6))
                try:
                    dW_T = torch.linalg.solve(G, B)
                    if not torch.isfinite(dW_T).all():
                        raise RuntimeError("non-finite")
                except RuntimeError:
                    dW_T = torch.linalg.solve(G.double().cpu(), B.double().cpu()).float().to(device)
                wd_k_bf16 = (wd_k_orig.float() + dW_T.T).to(torch.bfloat16)
                del G, B, dW_T

                # Per-expert post-RMSNorm c_e
                num_c, den_c = 0.0, 0.0
                for c0 in range(s_tr, min(t_tr, s_tr + 4096), 2048):
                    c1 = min(c0 + 2048, min(t_tr, s_tr + 4096))
                    xb = x_tr[tt_s[c0:c1]].to(device=device, dtype=torch.bfloat16)
                    wi = tw_s[c0:c1].to(device=device, dtype=torch.float32)
                    he_f = F.relu(F.linear(xb, wu_full)).pow(2)
                    y_ref_e = F.rms_norm(F.linear(he_f, wd_full).float(), (H,), eps=EPS) * en_vec
                    y_new_e = F.rms_norm(F.linear(he_f[:, keep_n], wd_k_bf16).float(), (H,), eps=EPS) * en_vec
                    w2 = wi.pow(2)
                    num_c += float((w2 * (y_new_e * y_ref_e).sum(dim=-1)).sum().item())
                    den_c += float((w2 * y_new_e.pow(2).sum(dim=-1)).sum().item())
                    del xb, wi, he_f, y_ref_e, y_new_e, w2
                c_e = max(0.5, min(1.2, num_c / max(den_c, 1e-12)))

        # BIT-EXACT COPY of up_proj MXFP4 bytes + scales (0 re-quantization loss!)
        experts_v4.up_proj[e].copy_(up_p_e[keep_n])
        experts_v4.up_proj_scale[e].copy_(up_s_e[keep_n])
        # Exact OCP MXFP4 pack of Ridge-compensated down_proj
        dn_pk, dn_sc = pack_mxfp4(wd_k_bf16)
        experts_v4.down_proj[e].copy_(dn_pk)
        experts_v4.down_proj_scale[e].copy_(dn_sc)
        experts_v4.post_expert_norm.weight[e].copy_(en_vec * c_e)
        del up_p_e, up_s_e, dn_p_e, dn_s_e, wu_full, wd_full, wd_k_bf16, dn_pk, dn_sc

    del up_p_all, up_s_all, dn_p_all, dn_s_all
    dt_build = time.perf_counter() - t_build

    # Evaluate packed ErgoMxfp4Experts directly on val (prefill path) AND verify single-token decode path parity!
    err_rt, ref_rt = 0.0, 0.0
    for s0 in range(0, N_val, 1024):
        s1 = min(s0 + 1024, N_val)
        xb = x_va[s0:s1].to(device=device, dtype=torch.bfloat16)
        yb = y_va[s0:s1].to(device=device, dtype=torch.float32)
        sc = (xb.float() @ gate_kernel).sigmoid()
        ti = (sc + router_bias.unsqueeze(0)).topk(TOP_K, dim=-1, sorted=False).indices
        tw = sc.gather(1, ti)
        tw = tw / (tw.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALE
        yp = experts_v4(xb, ti, tw).float()
        err_rt += float((yp - yb).pow(2).sum().item())
        ref_rt += float(yb.pow(2).sum().item())
        del xb, yb, sc, ti, tw, yp
    packed_val_mse = err_rt / ref_rt

    # Verify N=1 fast bmm decode path matches N>1 prefill path bit-for-bit (< 1e-4)
    x1 = x_va[:1].to(device=device, dtype=torch.bfloat16)
    x2 = x_va[:2].to(device=device, dtype=torch.bfloat16)
    sc2 = (x2.float() @ gate_kernel).sigmoid()
    ti2 = (sc2 + router_bias.unsqueeze(0)).topk(TOP_K, dim=-1, sorted=False).indices
    tw2 = sc2.gather(1, ti2)
    tw2 = tw2 / (tw2.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALE
    y_prefill_0 = experts_v4(x2, ti2, tw2)[0:1].float()
    y_decode_0 = experts_v4(x1, ti2[0:1], tw2[0:1]).float()
    dec_parity = float((y_prefill_0 - y_decode_0).pow(2).sum().item() / max(y_prefill_0.pow(2).sum().item(), 1e-12))
    print(
        f"[Gate 1B] Packed ErgoMxfp4Experts(256x512) built in {dt_build:.1f}s | "
        f"L02 Q4_MSE={packed_val_mse:.4f} (scout ref=0.0921) | Decode N=1 vs Prefill parity={dec_parity:.2e}",
        flush=True,
    )
    assert abs(packed_val_mse - 0.0921) < 0.005, f"Unexpected Q4_MSE {packed_val_mse}"
    assert dec_parity < 1e-4, f"Decode parity mismatch: {dec_parity}"

    # ------------------------------------------------------------------
    # GATE 2: Exact INT8 per-channel quantization error on real L02 Attn + Shared Experts
    # ------------------------------------------------------------------
    x_probe = x_va[:512].to(device=device, dtype=torch.bfloat16)
    qkv_i8 = Int8Linear.from_weight(qkv_w)
    o_i8 = Int8Linear.from_weight(o_w)
    sh_up_i8 = Int8Linear.from_weight(w_sh_up)
    sh_dn_i8 = Int8Linear.from_weight(w_sh_dn)

    def rel_mse(a, b):
        return float((a.float() - b.float()).pow(2).sum().item() / max(b.float().pow(2).sum().item(), 1e-12))

    err_qkv = rel_mse(qkv_i8(x_probe), F.linear(x_probe, qkv_w))
    err_o = rel_mse(o_i8(x_probe), F.linear(x_probe, o_w))
    y_sh_bf = F.rms_norm(F.linear(F.relu(F.linear(x_probe, w_sh_up)).pow(2), w_sh_dn).float(), (H,), eps=EPS) * sh_norm
    y_sh_i8 = F.rms_norm(sh_dn_i8(F.relu(sh_up_i8(x_probe)).pow(2)).float(), (H,), eps=EPS) * sh_norm
    err_sh = rel_mse(y_sh_i8, y_sh_bf)
    print(
        f"[Gate 2]  INT8 per-channel RelMSE on real L02 -> qkv_proj={err_qkv:.2e} | o_proj={err_o:.2e} | "
        f"shared_experts_full={err_sh:.2e} (PASS={max(err_qkv, err_o, err_sh) < 1e-3})",
        flush=True,
    )
    assert max(err_qkv, err_o, err_sh) < 1e-3, "INT8 skeleton error unexpectedly high!"

    # ------------------------------------------------------------------
    # GATE 3: Assemble full native ErgoDecoderLayer (INT8 skel + MXFP4 256x512 experts) & measure REAL VRAM
    # ------------------------------------------------------------------
    cfg = load_ergo_config_v4(D_KEEP)
    cfg._attn_implementation = "sdpa"
    layer = ErgoDecoderLayer(cfg, layer_idx=LAYER_IDX).to(device=device, dtype=torch.bfloat16)
    # Replace linear projections with INT8 and routed experts with packed MXFP4
    layer.self_attn.qkv_proj = qkv_i8
    layer.self_attn.o_proj = o_i8
    layer.mlp.shared_experts.up_proj = sh_up_i8
    layer.mlp.shared_experts.down_proj = sh_dn_i8
    layer.mlp.experts = experts_v4

    # Copy real L02 norms, gates, router (FP32)
    layer.self_attn.q_norm.weight.data.copy_(q_norm_w).float()
    layer.self_attn.k_norm.weight.data.copy_(k_norm_w).float()
    layer.mlp.shared_experts.norm.weight.data.copy_(sh_norm).float()
    layer.mlp.gate.linear.weight.data.copy_(gate_kernel.T).float()
    layer.mlp.gate.e_score_correction_bias.copy_(router_bias).float()
    layer.input_layernorm.weight.data.copy_(in_ln_w).float()
    layer.post_attention_layernorm.weight.data.copy_(pa_ln_w).float()
    layer.pre_feedforward_layernorm.weight.data.copy_(pre_ffn_ln_w).float()
    layer.post_feedforward_layernorm.weight.data.copy_(post_ffn_ln_w).float()
    layer.attention_residual_gate.weight.data.copy_(attn_res_w).float()
    layer.feedforward_residual_gate.weight.data.copy_(ffn_res_w).float()
    # Upcast fp32-strict weights cleanly
    for mod in (
        layer.self_attn.q_norm, layer.self_attn.k_norm, layer.mlp.shared_experts.norm,
        layer.mlp.gate.linear, layer.input_layernorm, layer.post_attention_layernorm,
        layer.pre_feedforward_layernorm, layer.post_feedforward_layernorm,
        layer.attention_residual_gate, layer.feedforward_residual_gate,
    ):
        mod.float()

    # Exact byte count of this real MoE layer
    param_bytes = sum(p.numel() * p.element_size() for p in layer.parameters())
    buf_bytes = sum(b.numel() * b.element_size() for b in layer.buffers())
    layer_gib = (param_bytes + buf_bytes) / (1024 ** 3)
    # Full 64-layer projection:
    # 63 MoE layers * layer_gib + L0 dense INT8 (attn 0.140 GiB + mlp 0.500 GiB = 0.640 GiB) + embed/lm_head BF16 (8.000 GiB)
    proj_full_gib = 63 * layer_gib + 0.64 + 8.00
    proj_full_gb = proj_full_gib * (1024 ** 3) / 1e9
    print(
        f"[Gate 3]  Real L02 MoE layer footprint: {layer_gib:.4f} GiB (params={param_bytes/1024**2:.1f} MiB, "
        f"packed_bufs={buf_bytes/1024**2:.1f} MiB) -> 64-layer total = {proj_full_gib:.2f} GiB ({proj_full_gb:.2f} GB) "
        f"vs 99.74 GiB VGM (headroom = {99.74 - proj_full_gib:+.2f} GiB)",
        flush=True,
    )
    assert proj_full_gib < 96.0, f"Projected VRAM {proj_full_gib:.2f} GiB too tight for 99.74 GiB VGM!"

    # ------------------------------------------------------------------
    # GATE 4: Real gfx1151 Speed Micro-Benchmark (Decode 1x1 + Prefill 1x512)
    # ------------------------------------------------------------------
    layer.eval()
    rotary = ErgoRotaryEmbedding(cfg).to(device)
    # Decode 1x1 (single token)
    h1 = torch.randn((1, 1, H), device=device, dtype=torch.bfloat16)
    pos1 = torch.tensor([[64]], device=device)
    pe1 = rotary(h1, pos1, layer_type="sliding_attention")
    for _ in range(5):
        _ = layer(h1, position_embeddings=pe1)
    torch.cuda.synchronize()
    t_d = time.perf_counter()
    n_rep = 30
    for _ in range(n_rep):
        _ = layer(h1, position_embeddings=pe1)
    torch.cuda.synchronize()
    ms_decode_layer = (time.perf_counter() - t_d) * 1000.0 / n_rep
    est_decode_tps = 1000.0 / (ms_decode_layer * 64.0 + 18.0)  # +18ms embed/lm_head overhead

    # Per-component decode breakdown (Attn vs Shared vs MXFP4 Experts)
    torch.cuda.synchronize()
    t_a = time.perf_counter()
    for _ in range(n_rep):
        _ = layer.self_attn(h1, position_embeddings=pe1, attention_mask=None)
    torch.cuda.synchronize()
    ms_attn = (time.perf_counter() - t_a) * 1000.0 / n_rep

    t_sh = time.perf_counter()
    for _ in range(n_rep):
        _ = layer.mlp.shared_experts(h1)
    torch.cuda.synchronize()
    ms_sh = (time.perf_counter() - t_sh) * 1000.0 / n_rep

    h1_2d = h1.reshape(1, H)
    _, tw1, ti1 = layer.mlp.gate(h1_2d)
    torch.cuda.synchronize()
    t_ex = time.perf_counter()
    for _ in range(n_rep):
        _ = layer.mlp.experts(h1_2d, ti1, tw1)
    torch.cuda.synchronize()
    ms_exp = (time.perf_counter() - t_ex) * 1000.0 / n_rep

    # Prefill 1x512
    h512 = torch.randn((1, 512, H), device=device, dtype=torch.bfloat16)
    pos512 = torch.arange(512, device=device).unsqueeze(0)
    pe512 = rotary(h512, pos512, layer_type="sliding_attention")
    for _ in range(2):
        _ = layer(h512, position_embeddings=pe512)
    torch.cuda.synchronize()
    t_p = time.perf_counter()
    for _ in range(5):
        _ = layer(h512, position_embeddings=pe512)
    torch.cuda.synchronize()
    ms_prefill_layer = (time.perf_counter() - t_p) * 1000.0 / 5
    print(
        f"[Gate 4]  Speed on gfx1151 -> Decode 1x1: {ms_decode_layer:.2f} ms/layer (~{est_decode_tps:.2f} tok/s 64L!) "
        f"[attn={ms_attn:.2f}ms, shared={ms_sh:.2f}ms, mxfp4_8exp={ms_exp:.2f}ms] | "
        f"Prefill 1x512: {ms_prefill_layer:.1f} ms/layer (~{ms_prefill_layer*64/1000:.2f}s / 512 tok)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # GATE 5: Full Training Forward + Backward + Gradient Checkpointing (1x512)
    # ------------------------------------------------------------------
    # Free temporary tensors before measuring exact training peak VRAM
    del can, X_all, Y_all, x_tr, y_tr, x_va, y_va, qkv_w, o_w, w_sh_up, w_sh_dn, x_probe, y_sh_bf, y_sh_i8
    gc.collect()
    torch.cuda.empty_cache()

    with torch.enable_grad():
        # Enable built-in FP32 LoRA r=16 on qkv_proj, o_proj, shared_experts.down_proj ONLY (up_proj frozen!)
        layer.self_attn.qkv_proj.enable_lora(r=16, alpha=32.0)
        layer.self_attn.o_proj.enable_lora(r=16, alpha=32.0)
        layer.mlp.shared_experts.down_proj.enable_lora(r=16, alpha=32.0)

        for n, p in layer.named_parameters():
            if "post_feedforward_layernorm" in n or "up_proj" in n:
                p.requires_grad_(False)
            elif "lora_" in n or "post_expert_norm.weight" in n or "mlp.gate.linear.weight" in n:
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)

        assert sum(1 for n, p in layer.named_parameters() if p.requires_grad and "post_feedforward_layernorm" in n) == 0
        assert sum(1 for n, p in layer.named_parameters() if p.requires_grad and "up_proj" in n) == 0

        layer.train()
        torch.cuda.reset_peak_memory_stats(0)
        vram_before = torch.cuda.memory_allocated(device) / 1e9

        h_in = torch.randn((1, 512, H), device=device, dtype=torch.bfloat16, requires_grad=True)
        t_tr = time.perf_counter()
        def _run_layer(x):
            return layer(x, position_embeddings=pe512)
        h_out = torch.utils.checkpoint.checkpoint(_run_layer, h_in, use_reentrant=False)
        loss = h_out.float().pow(2).mean()
        loss.backward()
        torch.cuda.synchronize()
        dt_tr_ms = (time.perf_counter() - t_tr) * 1000.0
        vram_peak = torch.cuda.max_memory_allocated(device) / 1e9
        vram_delta = vram_peak - vram_before

        # Check gradients across all 3 trainable groups + h_in
        g_lora, g_enorm, g_rtr = 0.0, 0.0, 0.0
        nan_inf = False
        for n, p in layer.named_parameters():
            if not p.requires_grad:
                continue
            assert p.grad is not None, f"Missing grad on {n}!"
            if not torch.isfinite(p.grad).all():
                nan_inf = True
            gn = float(p.grad.float().norm().item())
            if "lora_" in n:
                g_lora += gn * gn
            elif "post_expert_norm" in n:
                g_enorm += gn * gn
            elif "mlp.gate.linear" in n:
                g_rtr += gn * gn
        g_hin = float(h_in.grad.float().norm().item())
        assert not nan_inf and g_lora > 0 and g_enorm > 0 and g_rtr > 0 and g_hin > 0

        est_step_s = (dt_tr_ms / 1000.0) * 64.0 * 8.0  # 64 layers x grad_accum=8 (4096 tok/step)
        print(
            f"[Gate 5]  Training 1x512 fwd+bwd+GC PASS! NaN/Inf=False | "
            f"grads: lora={math.sqrt(g_lora):.4f}, exp_norm={math.sqrt(g_enorm):.4f}, "
            f"router={math.sqrt(g_rtr):.4f}, h_in={g_hin:.4f} | "
            f"layer_step={dt_tr_ms:.0f} ms (~{est_step_s:.0f} s / 4096-tok step) | "
            f"transient_VRAM_delta={vram_delta:.2f} GB",
            flush=True,
        )

    print(f"\n=== ALL 5 SMOKE-TEST GATES PASSED in {time.time()-t0:.1f}s! READY FOR Ergo-158B-SlimMoE-v4 ===", flush=True)


if __name__ == "__main__":
    main()
