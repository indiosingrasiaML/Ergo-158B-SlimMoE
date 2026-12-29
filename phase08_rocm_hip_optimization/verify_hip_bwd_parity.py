"""
Gate 1 Mandatory Backward Parity Test (`v4_prep/verify_hip_bwd_parity.py`, ~45-60 s)
Compares native `ergo_hip_mxfp4.pyd` vs pure-PyTorch reference (`ERGO_DISABLE_HIP_MXFP4=1`)
on REAL `Ergo-158B-SlimMoE-v4` + `ckpt_50` layers (`L02` SWA-512 -> `L03` Global NoPE stacked!)
at BOTH `T = 512` and `T = 2048`:
  - Forward hidden output parity (`cos_sim`, `rel_l2`, `max_abs`)
  - Backward input `dX` parity (`cos_sim > 0.999`)
  - Backward `Int8Linear` LoRA (`qkv_proj`, `o_proj`, `shared_experts.down_proj`) parity (`cos_sim > 0.999`)
  - Backward `post_expert_norm.weight` parity (`cos_sim > 0.999`)
  - Strict `0 NaN/Inf` AND `assert max_diff == 0.0` against FP32 CPU snapshots of all frozen groups
    (`ErgoRMSNorm`, `residual_gate`, `up_proj`, `router`).
"""

import json
import os
import sys
import time

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V4_PREP_DIR)
MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-158b-slim-moe-v4")
CKPT_DIR = os.path.join(V4_PREP_DIR, "heal_v4_thinking_ckpt_50")

sys.path.insert(0, V4_PREP_DIR)
from ergo_v4_modules import (
    ErgoMxfp4Experts,
    Int8Linear,
    _ERGO_HIP_MXFP4,
    _build_byte_lut,
    quantize_int8_per_channel,
    sdpa_causal_mask_override,
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors
from transformers.models.ergo.configuration_ergo import ErgoConfig
from transformers.models.ergo.modeling_ergo import ErgoDecoderLayer, ErgoRotaryEmbedding

FROZEN_SUBSTRINGS = (
    "post_feedforward_layernorm",
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "q_norm",
    "k_norm",
    "shared_experts.norm",
    "residual_gate",
    "up_proj",
    "mlp.gate",
)


def load_real_v4_layer(layer_idx: int, cfg: ErgoConfig, wmap: dict, ckpt_sd: dict, r: int, alpha: float, device: torch.device) -> ErgoDecoderLayer:
    with torch.device("meta"):
        layer = ErgoDecoderLayer(cfg, layer_idx)
        layer.mlp.experts = ErgoMxfp4Experts(cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size, rms_norm_eps=cfg.rms_norm_eps)
        layer.self_attn.qkv_proj = Int8Linear(layer.self_attn.qkv_proj.in_features, layer.self_attn.qkv_proj.out_features)
        layer.self_attn.o_proj = Int8Linear(layer.self_attn.o_proj.in_features, layer.self_attn.o_proj.out_features)
        layer.mlp.shared_experts.up_proj = Int8Linear(layer.mlp.shared_experts.up_proj.in_features, layer.mlp.shared_experts.up_proj.out_features)
        layer.mlp.shared_experts.down_proj = Int8Linear(layer.mlp.shared_experts.down_proj.in_features, layer.mlp.shared_experts.down_proj.out_features)

    prefix = f"model.layers.{layer_idx}."
    shard_file = wmap[prefix + "self_attn.qkv_proj.weight"]
    with safe_open(os.path.join(MODEL_DIR, shard_file), framework="pt", device="cpu") as f:
        for full_k in f.keys():
            if not full_k.startswith(prefix):
                continue
            rel_k = full_k[len(prefix):]
            parent_path, attr = rel_k.rsplit(".", 1)
            mod = layer.get_submodule(parent_path)
            t_cpu = f.get_tensor(full_k)
            if isinstance(mod, Int8Linear) and attr == "weight":
                q, s = quantize_int8_per_channel(t_cpu.to(device=device, dtype=torch.bfloat16))
                mod.register_buffer("weight_int8", q)
                mod.register_buffer("weight_scale", s)
            elif attr in mod._parameters:
                mod._parameters[attr] = nn.Parameter(t_cpu.to(device=device, dtype=torch.float32).contiguous(), requires_grad=False)
            elif attr in mod._buffers:
                dst_dt = t_cpu.dtype if t_cpu.dtype == torch.uint8 else torch.float32
                mod._buffers[attr] = t_cpu.to(device=device, dtype=dst_dt).contiguous()

    layer.mlp.experts.register_buffer("_fp4_lut", _build_byte_lut(device), persistent=False)
    for ap in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.shared_experts.down_proj"):
        layer.get_submodule(ap).enable_lora(r=r, alpha=alpha)

    p_map = dict(layer.named_parameters())
    for full_k, v in ckpt_sd.items():
        if full_k.startswith(prefix):
            rel_k = full_k[len(prefix):]
            if rel_k in p_map:
                p_map[rel_k].data.copy_(v.to(device=device, dtype=p_map[rel_k].dtype))

    for n, p in layer.named_parameters():
        if "lora_" in n or "post_expert_norm.weight" in n:
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
    for bad in FROZEN_SUBSTRINGS:
        assert not any(p.requires_grad and bad in n for n, p in layer.named_parameters()), f"Forbidden trainable {bad}"
    layer._lidx = layer_idx
    return layer


def diff_metrics(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:
    af = a.detach().to(torch.float64).reshape(-1)
    bf = b.detach().to(torch.float64).reshape(-1)
    assert torch.isfinite(af).all() and torch.isfinite(bf).all(), "Non-finite tensor detected!"
    dot = float(torch.dot(af, bf).item())
    na = float(torch.linalg.vector_norm(af).item())
    nb = float(torch.linalg.vector_norm(bf).item())
    cos = dot / max(na * nb, 1e-30)
    rel = float(torch.linalg.vector_norm(af - bf).item() / max(nb, 1e-30))
    maxd = float((af - bf).abs().max().item())
    return cos, rel, maxd


def run_pass(layers: list[ErgoDecoderLayer], rotary_emb, x_in: torch.Tensor, g_out: torch.Tensor, cfg: ErgoConfig, disable_hip: bool, device: torch.device):
    os.environ["ERGO_DISABLE_HIP_MXFP4"] = "1" if disable_hip else "0"
    for ly in layers:
        ly.zero_grad(set_to_none=True)
    S = x_in.shape[1]
    pos_ids = torch.arange(S, device=device).unsqueeze(0)
    x = x_in.detach().clone().requires_grad_(True)

    sw = int(cfg.sliding_window)
    if S <= sw:
        sw_mask = None
    else:
        idx = torch.arange(S, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        sw_mask = ((diff >= 0) & (diff < sw)).unsqueeze(0).unsqueeze(0).contiguous()

    # Hook router top_k_index per layer to count any discrete tie flips
    router_tki = {}
    hooks = []
    for ly in layers:
        def _mk_hook(lidx):
            def _hook(_mod, _inp, out):
                if isinstance(out, tuple):
                    for t in out:
                        if isinstance(t, torch.Tensor) and t.dtype in (torch.int64, torch.int32):
                            router_tki[lidx] = t.detach().cpu()
            return _hook
        hooks.append(ly.mlp.gate.register_forward_hook(_mk_hook(ly._lidx)))

    h = x
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for ly in layers:
                lt = cfg.layer_types[ly._lidx]
                pos_emb = rotary_emb(h, pos_ids, layer_type=lt) if lt in rotary_emb.rope_type else None
                mask = sw_mask if lt == "sliding_attention" else None
                h = ly(h, attention_mask=mask, position_ids=pos_ids, position_embeddings=pos_emb, use_cache=False)

        loss = (h.float() * g_out.float()).sum() / float(S)
        loss.backward()
        torch.cuda.synchronize(device)
    finally:
        for hk in hooks:
            hk.remove()

    grads = {"_out": h.detach().cpu(), "_dX": x.grad.detach().cpu()}
    for ly in layers:
        for n, p in ly.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"Missing grad for L{ly._lidx}.{n}"
                grads[f"L{ly._lidx}.{n}"] = p.grad.detach().cpu()
            else:
                assert p.grad is None, f"Frozen param L{ly._lidx}.{n} received gradient!"
    return grads, router_tki


def main():
    t0 = time.time()
    assert torch.cuda.is_available() and _ERGO_HIP_MXFP4 is not None
    device = torch.device("cuda:0")
    print(f"=== GATE 1: Native HIP vs Pure-PyTorch Backward Parity (Real L02 SWA + L03 Global NoPE, ckpt_50) ===", flush=True)

    with open(os.path.join(MODEL_DIR, "config.json"), "r", encoding="utf-8") as f:
        raw_cfg = json.load(f)
    raw_cfg.pop("quantization_config", None)
    raw_cfg.pop("ergo_v4_format", None)
    cfg = ErgoConfig(**raw_cfg)
    cfg._attn_implementation = "sdpa"
    with open(os.path.join(MODEL_DIR, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
        wmap = json.load(f)["weight_map"]
    with open(os.path.join(CKPT_DIR, "heal_meta.json"), "r", encoding="utf-8") as f:
        hmeta = json.load(f)
    r, alpha = int(hmeta["lora_r"]), float(hmeta["lora_alpha"])
    ckpt_sd = load_safetensors(os.path.join(CKPT_DIR, "v4_healed_params.safetensors"), device="cpu")

    rotary_emb = ErgoRotaryEmbedding(cfg).to(device)
    l2 = load_real_v4_layer(2, cfg, wmap, ckpt_sd, r, alpha, device)  # sliding_attention (SWA=512)
    l3 = load_real_v4_layer(3, cfg, wmap, ckpt_sd, r, alpha, device)  # full_attention (Global NoPE)
    layers = [l2, l3]
    del ckpt_sd

    # Real token activations from canary_L02.pt (eliminates synthetic Gaussian router tie-flip artifacts)
    can = torch.load(os.path.join(WORKSPACE_DIR, "v2_1_prep", "scout", "teacher_cache", "canary_L02.pt"), map_location="cpu", weights_only=False)
    x_can_all = can["X_ffn"].reshape(-1, cfg.hidden_size)

    # FP32 CPU snapshots of ALL frozen params
    frozen_snaps = [
        (f"L{ly._lidx}.{n}", p, p.detach().to("cpu", dtype=torch.float32).clone())
        for ly in layers
        for n, p in ly.named_parameters()
        if not p.requires_grad
    ]
    print(f"Loaded real L02 (SWA) + L03 (Global NoPE) | {len(frozen_snaps)} frozen FP32 snapshots verified.", flush=True)

    all_ok = True
    # Part A: Single-layer exact parity (L02 SWA & L03 Global NoPE) at T=512 & T=2048
    # Part B: Stacked L02 -> L03 parity on REAL activation distribution at T=512 & T=2048
    tests = [
        ("Isolated L02 (SWA) T=512", [l2], 512, 0.9999, 0.005),
        ("Isolated L03 (NoPE) T=512", [l3], 512, 0.9999, 0.005),
        ("Isolated L02 (SWA) T=2048", [l2], 2048, 0.9999, 0.005),
        ("Isolated L03 (NoPE) T=2048", [l3], 2048, 0.9999, 0.005),
        ("Stacked L02->L03 T=512 (real)", [l2, l3], 512, 0.999, 0.05),
        ("Stacked L02->L03 T=2048 (real)", [l2, l3], 2048, 0.999, 0.05),
    ]
    for title, sub_layers, seq_len, cos_thr, rel_thr in tests:
        torch.manual_seed(1234 + seq_len)
        x_in = x_can_all[:seq_len].unsqueeze(0).to(device=device, dtype=torch.bfloat16).contiguous()
        g_out = (torch.randn((1, seq_len, cfg.hidden_size), device=device, dtype=torch.bfloat16) * 0.1).contiguous()

        t_h = time.perf_counter()
        g_hip, tki_hip = run_pass(sub_layers, rotary_emb, x_in, g_out, cfg, disable_hip=False, device=device)
        dt_h = time.perf_counter() - t_h

        t_p = time.perf_counter()
        g_ref, tki_ref = run_pass(sub_layers, rotary_emb, x_in, g_out, cfg, disable_hip=True, device=device)
        dt_p = time.perf_counter() - t_p

        flip_str = []
        for ly in sub_layers:
            if ly._lidx in tki_hip and ly._lidx in tki_ref:
                a_s = tki_hip[ly._lidx].sort(dim=-1).values
                b_s = tki_ref[ly._lidx].sort(dim=-1).values
                flips = int((a_s != b_s).any(dim=-1).sum().item())
                flip_str.append(f"L{ly._lidx}_tok_flips={flips}/{seq_len}({100.0*flips/seq_len:.2f}%)")
        print(f"\n--- {title} | HIP={dt_h:.2f}s vs PyTorch={dt_p:.2f}s ({dt_p/max(dt_h,1e-6):.2f}x) | {' '.join(flip_str)} ---", flush=True)
        for key_lbl, keys in [
            ("Forward Output H", ["_out"]),
            ("Backward Input dX", ["_dX"]),
            (f"LoRA grads ({len([k for k in g_hip if 'lora_' in k])})", [k for k in g_hip if "lora_" in k]),
            (f"post_expert_norm ({len([k for k in g_hip if 'post_expert_norm' in k])}L)", [k for k in g_hip if "post_expert_norm" in k]),
        ]:
            a_cat = torch.cat([g_hip[k].to(torch.float64).reshape(-1) for k in keys])
            b_cat = torch.cat([g_ref[k].to(torch.float64).reshape(-1) for k in keys])
            cos, rel, maxd = diff_metrics(a_cat, b_cat)
            ok = (cos > cos_thr) and (rel < rel_thr)
            all_ok = all_ok and ok
            print(f"  {key_lbl:28s}: cos64={cos:.7f} | rel_l2={rel:.6f} | max_abs={maxd:.5f} | {'PASS' if ok else 'FAIL'}", flush=True)
            if len(keys) > 1:
                worst = min((diff_metrics(g_hip[k], g_ref[k])[0], k) for k in keys)
                w_cos, w_rel, _ = diff_metrics(g_hip[worst[1]], g_ref[worst[1]])
                print(f"    -> worst tensor: {worst[1]} (cos64={w_cos:.7f}, rel={w_rel:.6f})", flush=True)

    # Verify strict 0.0000000 movement on ALL frozen parameters vs FP32 CPU snapshots
    max_frozen_drift = 0.0
    for name, p, p0 in frozen_snaps:
        d = float((p.detach().to("cpu", dtype=torch.float32) - p0).abs().max().item())
        if d > max_frozen_drift:
            max_frozen_drift = d
    assert max_frozen_drift == 0.0, f"FATAL: Frozen param drifted by {max_frozen_drift}!"
    print(f"\n[Frozen Params FP32 Snapshot Assert] max_diff = {max_frozen_drift:.1e} across {len(frozen_snaps)} frozen tensors -> PASS", flush=True)
    os.environ["ERGO_DISABLE_HIP_MXFP4"] = "0"

    assert all_ok, "GATE 1 BACKWARD PARITY FAILED! Do NOT proceed with HIP training until fixed!"
    print(f"\n=== GATE 1 HIP BACKWARD PARITY PASSED 100% (T=512 & T=2048, Isolated + Stacked) in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
