"""
Zero-Download Sub-4-Bit Pareto Scout (#3) on Cached Canaries (`L02`, `L32`, `L63`).

Answers the decisive scaling question for `99.74 GiB` VGM (`107.09 GB`) on Radeon 8060S:
  Can keeping MORE real 1.1T neurons (`d_keep = 768 / 1024 / 1280`, i.e., 227B–362B total)
  quantized to 2–3 bits (`Q3_K / IQ3_XXS / IQ2_M / IQ2_XS / IQ2_XXS / IQ1_M`) actually beat
  our proven `v4` (`256 x 512 @ OCP MXFP4 4.25 bpw`, `Q4_MSE = 0.0663`) inside `99.74 GiB` VGM
  (leaving >= 5–8 GiB headroom for KV cache + compute buffer)?

Evaluates on real `L02`, `L32`, `L63` cached shards (`0` downloads!) with:
  - Exact `NormAware_L2` neuron selection + Pre-RMSNorm Ridge (`lam_rel = 0.3`) + per-expert `c_e`
  - Realistic block-32 / group quantizer simulations (applied to BOTH `up_proj` and `down_proj`!):
      * `BF16`    (16.00 bpw) — unquantized upper bound for each `d_keep`
      * `MXFP4`   (4.25 bpw)  — exact OCP MXFP4 (`E2M1 + E8M0`, bit-exact for `up_proj` + packed `down_proj`)
      * `Q3_K`    (3.44 bpw)  — symmetric uniform 3-bit (`[-4..3]` / `[-3.5..3.5]` block-32 scale, ~`Q3_K_M`)
      * `IQ3_XXS` (3.06 bpw)  — optimal Gaussian Lloyd-Max 8-level (3-bit non-uniform) block-32 scale
      * `IQ2_M`   (2.70 bpw)  — optimal Gaussian 5-level (`~2.32` entropy + scale -> `~2.70 bpw`) block-32 scale
      * `IQ2_XS`  (2.31 bpw)  — optimal Gaussian 4-level (2-bit Lloyd-Max `{-1.51, -0.453, +0.453, +1.51}`) block-32 scale
      * `IQ2_XXS` (2.06 bpw)  — optimal 4-level with coarser block-64 scale (~`2.06 bpw`)
      * `TQ1_5`   (1.75 bpw)  — ternary 3-level (`{-1, 0, +1}`) block-32 scale (~`IQ1_M` / `TQ1_0`)
  - Exact 64-layer `llama.cpp` GGUF VRAM math for BOTH `Q8_0` (`23.50 GiB`) and `Q6_K` (`18.13 GiB`)
    fixed skeletons + headroom inside `99.74 GiB` VGM!

Outputs:
  - `v4_prep/scout_sub4bit_pareto.csv`
  - `v4_prep/scout_sub4bit_pareto_summary.md`
"""

import csv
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

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V4_PREP_DIR)
SCOUT_DIR = os.path.join(WORKSPACE_DIR, "v2_1_prep", "scout")
META_DIR = os.path.join(WORKSPACE_DIR, "v2_1_prep", "ergo_meta")
CACHE_DIR = os.path.join(SCOUT_DIR, "teacher_cache")
L32_DIR = os.path.join(SCOUT_DIR, "l32_shard_cache")
EXTREMA_DIR = os.path.join(SCOUT_DIR, "extrema_cache")

OUT_CSV = os.path.join(V4_PREP_DIR, "scout_sub4bit_pareto.csv")
OUT_MD = os.path.join(V4_PREP_DIR, "scout_sub4bit_pareto_summary.md")

sys.path.insert(0, V4_PREP_DIR)
from ergo_v4_modules import _build_byte_lut, dequant_mxfp4_bf16, pack_mxfp4

LAYERS = [2, 32, 63]
H = 8192
D_FULL = 4096
E_NUM = 256
TOP_K = 8
LAM_REL = 0.3
EPS = 1e-12
ROUTED_SCALE = math.sqrt(8.0)
VGM_GIB = 99.74

# Fixed 64-layer skeleton param count (exact from Ergo-158B-SlimMoE-v4):
# embed(2.147B) + lm_head(2.147B) + attn 64L(9.664B) + shared 63L(8.456B) + L0 dense(0.537B)
# + routers(0.132B) + post_expert_norm(0.132B) + norms(0.014B) = 23.229B
SKEL_PARAMS = 23.229e9
SKEL_Q8_GIB = (SKEL_PARAMS * 1.0625) / (1024 ** 3)  # ~22.99 GiB
SKEL_Q6_GIB = (SKEL_PARAMS * 0.8200) / (1024 ** 3)  # ~17.74 GiB

# Quantizer specs: (name, bpw, mode)
QUANT_SPECS = [
    ("BF16",    16.00, "bf16"),
    ("MXFP4",    4.25, "mxfp4"),
    ("Q3_K",     3.44, "q3_sym32"),
    ("IQ3_XXS",  3.06, "lm8_b32"),
    ("IQ2_M",    2.70, "lm5_b32"),
    ("IQ2_XS",   2.31, "lm4_b32"),
    ("IQ2_XXS",  2.06, "lm4_b64"),
    ("IQ1_M",    1.75, "tern_b32"),
]

D_KEEPS = [512, 768, 1024, 1280]


def gguf_vram_budget(d_keep: int, bpw: float) -> dict:
    routed_params = 63 * 2 * E_NUM * d_keep * H
    total_B = (SKEL_PARAMS + routed_params) / 1e9
    active_B = (SKEL_PARAMS + 63 * 2 * TOP_K * d_keep * H) / 1e9
    routed_gib = (routed_params * (bpw / 8.0)) / (1024 ** 3)
    tot_q8 = SKEL_Q8_GIB + routed_gib
    tot_q6 = SKEL_Q6_GIB + routed_gib
    return {
        "total_B": total_B,
        "active_B": active_B,
        "routed_gib": routed_gib,
        "gguf_q8_gib": tot_q8,
        "gguf_q6_gib": tot_q6,
        "headroom_q8": VGM_GIB - tot_q8,
        "headroom_q6": VGM_GIB - tot_q6,
    }


def locate_cached_shard(layer_idx: int) -> str:
    with open(os.path.join(META_DIR, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
        wmap = json.load(f)["weight_map"]
    shards = sorted({v for k, v in wmap.items() if k.startswith(f"layers.{layer_idx}.")})
    sname = shards[0]
    for d in (L32_DIR, EXTREMA_DIR):
        p = os.path.join(d, sname)
        if os.path.exists(p) and os.path.getsize(p) > 1_000_000_000:
            return p
    raise FileNotFoundError(f"Cached shard {sname} for L{layer_idx} not found!")


@torch.no_grad()
def quant_dequant_sim(w: torch.Tensor, mode: str, byte_lut: torch.Tensor) -> torch.Tensor:
    """Realistic block-wise quantizer roundtrip simulation along last dim (BF16 output)."""
    if mode == "bf16":
        return w.to(torch.bfloat16)
    if mode == "mxfp4":
        pk, sc = pack_mxfp4(w)
        return dequant_mxfp4_bf16(pk, sc, byte_lut)

    orig_shape = w.shape
    if mode == "q3_sym32":
        # Symmetric 3-bit uniform (8 levels: -3.5..+3.5 -> 7 intervals), block-32 FP16/E8M0 scale
        x = w.float().reshape(-1, 32)
        amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
        step = amax / 3.5
        q = (torch.round(x / step - 0.5) + 0.5).clamp(-3.5, 3.5)
        return (q * step).reshape(orig_shape).to(torch.bfloat16)

    if mode == "lm8_b32":
        # Optimal Gaussian 8-level Lloyd-Max codebook (3-bit non-uniform, ~IQ3_XXS / NF3), block-32 RMS scale
        # Normalized to unit std Gaussian
        cb = torch.tensor(
            [-2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519],
            device=w.device, dtype=torch.float32,
        )
        x = w.float().reshape(-1, 32)
        s = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        xn = x / s
        idx = (xn.unsqueeze(-1) - cb).abs().argmin(dim=-1)
        return (cb[idx] * s).reshape(orig_shape).to(torch.bfloat16)

    if mode == "lm5_b32":
        # Optimal Gaussian 5-level Lloyd-Max codebook (~2.32 bit symbols + block-32 scale ~ IQ2_M 2.70 bpw)
        cb = torch.tensor([-1.7241, -0.7646, 0.0, 0.7646, 1.7241], device=w.device, dtype=torch.float32)
        x = w.float().reshape(-1, 32)
        s = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        xn = x / s
        idx = (xn.unsqueeze(-1) - cb).abs().argmin(dim=-1)
        return (cb[idx] * s).reshape(orig_shape).to(torch.bfloat16)

    if mode in ("lm4_b32", "lm4_b64"):
        # Optimal Gaussian 4-level Lloyd-Max codebook (2-bit non-uniform, ~IQ2_XS / IQ2_XXS)
        blk = 32 if mode == "lm4_b32" else 64
        cb = torch.tensor([-1.5104, -0.4528, 0.4528, 1.5104], device=w.device, dtype=torch.float32)
        x = w.float().reshape(-1, blk)
        s = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        xn = x / s
        idx = (xn.unsqueeze(-1) - cb).abs().argmin(dim=-1)
        return (cb[idx] * s).reshape(orig_shape).to(torch.bfloat16)

    if mode == "tern_b32":
        # Optimal Gaussian 3-level ternary {-1.224, 0, +1.224} (~1.585 bit + block-32 scale ~ IQ1_M 1.75 bpw)
        cb = torch.tensor([-1.2240, 0.0, 1.2240], device=w.device, dtype=torch.float32)
        x = w.float().reshape(-1, 32)
        s = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        xn = x / s
        idx = (xn.unsqueeze(-1) - cb).abs().argmin(dim=-1)
        return (cb[idx] * s).reshape(orig_shape).to(torch.bfloat16)

    raise ValueError(f"Unknown quant mode: {mode}")


def build_csr(topk_idx_cpu: torch.Tensor, topk_w_cpu: torch.Tensor):
    N, K = topk_idx_cpu.shape
    flat_e = topk_idx_cpu.reshape(-1).long()
    flat_t = torch.arange(N, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
    flat_w = topk_w_cpu.reshape(-1).float()
    order = torch.argsort(flat_e, stable=True)
    e_s, t_s, w_s = flat_e[order], flat_t[order], flat_w[order]
    counts = torch.bincount(e_s, minlength=E_NUM).tolist()
    offsets = [0]
    for c in counts:
        offsets.append(offsets[-1] + c)
    return t_s, w_s, offsets


@torch.no_grad()
def route_all(x_cpu: torch.Tensor, gate_kernel: torch.Tensor, router_bias: torch.Tensor, device: torch.device):
    N = x_cpu.shape[0]
    idx_out = torch.empty((N, TOP_K), dtype=torch.int32)
    w_out = torch.empty((N, TOP_K), dtype=torch.float32)
    for s0 in range(0, N, 4096):
        s1 = min(s0 + 4096, N)
        xb = x_cpu[s0:s1].to(device=device, dtype=torch.bfloat16)
        sc = (xb.float() @ gate_kernel.float()).sigmoid()
        ti = (sc + router_bias.float().unsqueeze(0)).topk(TOP_K, dim=-1, sorted=False).indices
        tw = sc.gather(1, ti)
        tw = tw / (tw.sum(dim=-1, keepdim=True) + 1e-20) * ROUTED_SCALE
        idx_out[s0:s1] = ti.to("cpu", dtype=torch.int32)
        w_out[s0:s1] = tw.cpu()
    return idx_out, w_out


@torch.no_grad()
def compute_eff_rank(h_cpu: torch.Tensor, seed: int = 123, n_samples: int = 512) -> float:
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
def evaluate_layer(layer_idx: int, device: torch.device) -> list[dict]:
    t0 = time.time()
    shard_path = locate_cached_shard(layer_idx)
    can_path = os.path.join(CACHE_DIR, f"canary_L{layer_idx:02d}.pt")
    can = torch.load(can_path, map_location="cpu", weights_only=True)
    X_all = can["X_ffn"].reshape(-1, H)
    Y_all = can["Y_target"].reshape(-1, H)
    N_val = 8192
    N_tr = X_all.shape[0] - N_val
    x_tr, x_va = X_all[:N_tr], X_all[N_tr:]
    y_va = Y_all[N_tr:].float()
    del can, X_all, Y_all

    ff_p = f"layers.{layer_idx}.feed_forward."
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        up_p = f.get_tensor(ff_p + "up_proj")
        up_s = f.get_tensor(ff_p + "up_proj_scale")
        dn_p = f.get_tensor(ff_p + "down_proj")
        dn_s = f.get_tensor(ff_p + "down_proj_scale")
        exp_norm = f.get_tensor(ff_p + "expert_output_norm.scale").float().to(device)
        gate_k = f.get_tensor(ff_p + "gate_kernel").float().to(device)
        rtr_b = f.get_tensor(ff_p + "router_bias").float().to(device)
        sh_up = f.get_tensor(ff_p + "shared_up_proj").T.contiguous().to(device=device, dtype=torch.bfloat16)
        sh_dn = f.get_tensor(ff_p + "shared_down_proj").T.contiguous().to(device=device, dtype=torch.bfloat16)
        sh_nm = f.get_tensor(ff_p + "shared_expert_output_norm.scale").float().to(device)

    # Intact shared_experts output on val
    y_sh_va = torch.empty((N_val, H), dtype=torch.float32)
    for s0 in range(0, N_val, 1024):
        s1 = min(s0 + 1024, N_val)
        xb = x_va[s0:s1].to(device=device, dtype=torch.bfloat16)
        o_sh = F.linear(F.relu(F.linear(xb, sh_up)).pow(2), sh_dn).float()
        y_sh_va[s0:s1] = (F.rms_norm(o_sh, (H,), eps=EPS) * sh_nm).cpu()
    y_tot_ref = y_va + y_sh_va
    del sh_up, sh_dn, sh_nm

    tr_idx, tr_w = route_all(x_tr, gate_k, rtr_b, device)
    va_idx, va_w = route_all(x_va, gate_k, rtr_b, device)
    tt_s, tw_s, t_off = build_csr(tr_idx, tr_w)
    vt_s, vw_s, v_off = build_csr(va_idx, va_w)
    x_tr_g = x_tr.to(device=device, dtype=torch.bfloat16)
    x_va_g = x_va.to(device=device, dtype=torch.bfloat16)
    tt_sg = tt_s.to(device)
    tw_sg = tw_s.to(device)
    vt_sg = vt_s.to(device)
    vw_sg = vw_s.to(device)

    byte_lut = _build_byte_lut(device)

    # Accumulators for every (d_keep, quant_name) simultaneously in ONE expert loop!
    # Wait: 4 d_keeps x 8 quants = 32 accumulators on CPU (32 x 8192 x 8192 x 4B = 8 GiB -> fine on 52 GiB RAM!)
    # Even leaner: accumulate on GPU for ONE d_keep at a time, OR accumulate 8 quants on GPU (8 x 256 MB = 2 GiB VRAM!)
    # Doing 1 pass per expert computing neuron scores + Ridge for ALL 4 d_keeps takes 1 single MXFP4 dequant per expert!
    y_acc = {
        (dk, qname): torch.zeros((N_val, H), device=device, dtype=torch.float32)
        for dk in D_KEEPS for qname, _, _ in QUANT_SPECS
    }
    # 32 x 256 MB = 8.0 GiB VRAM -> totally trivial on 99.74 GiB VGM!

    for e in range(E_NUM):
        wu_full = dequant_mxfp4_bf16(up_p[e].to(device), up_s[e].to(device), byte_lut)  # [4096, 8192]
        wd_full = dequant_mxfp4_bf16(dn_p[e].to(device), dn_s[e].to(device), byte_lut)  # [8192, 4096]
        en_vec = exp_norm[e]

        s_tr, t_tr = t_off[e], t_off[e + 1]
        n_tr = t_tr - s_tr
        s_va, t_va = v_off[e], v_off[e + 1]
        n_va = t_va - s_va

        dn_na = (wd_full.float() * en_vec.unsqueeze(1)).norm(dim=0)
        if n_tr > 0:
            # Compute act_full & o_full ONCE for expert e!
            act_full = torch.empty((n_tr, D_FULL), device=device, dtype=torch.bfloat16)
            o_full = torch.empty((n_tr, H), device=device, dtype=torch.float32)
            wt_all = torch.empty((n_tr, 1), device=device, dtype=torch.float32)
            acc_sq = torch.zeros(D_FULL, device=device, dtype=torch.float64)
            for c0 in range(0, n_tr, 4096):
                c1 = min(c0 + 4096, n_tr)
                xb = x_tr_g[tt_sg[s_tr + c0 : s_tr + c1]]
                wi = tw_sg[s_tr + c0 : s_tr + c1].unsqueeze(-1)
                he = F.relu(F.linear(xb, wu_full)).pow(2)
                oe = F.linear(he, wd_full).float()
                wt = wi / oe.pow(2).mean(dim=-1, keepdim=True).add(EPS).sqrt().clamp_min(1e-6)
                act_full[c0:c1] = he
                o_full[c0:c1] = oe
                wt_all[c0:c1] = wt
                acc_sq += (he.float() * wt).pow(2).sum(dim=0, dtype=torch.float64)
            scores = (acc_sq / float(n_tr)).sqrt().float() * dn_na
        else:
            scores = wu_full.float().norm(dim=1) * dn_na
            act_full = o_full = wt_all = None

        # Sort top max(D_KEEPS)=1280 ONCE -> nested subsets for 512, 768, 1024, 1280!
        top_max = scores.topk(max(D_KEEPS), sorted=True).indices
        if n_va > 0:
            xva_e = x_va_g[vt_sg[s_va:t_va]]
            wva_e = vw_sg[s_va:t_va].unsqueeze(-1)
            tva_idx = vt_sg[s_va:t_va]

        for dk in D_KEEPS:
            keep = top_max[:dk]
            wu_k = wu_full[keep].contiguous()        # [dk, 8192] bf16 (exact 1.1T MXFP4!)
            wd_k = wd_full[:, keep].contiguous()     # [8192, dk] bf16

            # Pre-RMSNorm Ridge (dk x dk)
            if n_tr < 32:
                wd_new = wd_k
                c_e = 1.0
            else:
                ak = act_full[:, keep]
                G = torch.zeros((dk, dk), device=device, dtype=torch.float32)
                B = torch.zeros((dk, H), device=device, dtype=torch.float32)
                for c0 in range(0, n_tr, 2048):
                    c1 = min(c0 + 2048, n_tr)
                    ak_b = ak[c0:c1]
                    of_b = o_full[c0:c1]
                    wt_b = wt_all[c0:c1]
                    ok_b = F.linear(ak_b, wd_k).float()
                    hw = ak_b.float() * wt_b
                    rw = (of_b - ok_b) * wt_b
                    G.addmm_(hw.T, hw)
                    B.addmm_(hw.T, rw)
                diag_m = max(float(G.diagonal().mean().item()), 1e-8)
                lam_eff = LAM_REL * (2.0 * dk / n_tr if n_tr < 2 * dk else 1.0)
                G.diagonal().add_(max(lam_eff * diag_m, 1e-6))
                try:
                    dW_T = torch.linalg.solve(G, B)
                    if not torch.isfinite(dW_T).all():
                        raise RuntimeError("non-finite")
                except RuntimeError:
                    dW_T = torch.linalg.solve(G.double().cpu(), B.double().cpu()).float().to(device)
                wd_new = (wd_k.float() + dW_T.T).to(torch.bfloat16).contiguous()
                del G, B, dW_T

                # Compute c_e on BF16 (same across quantizers for fair apples-to-apples comparison)
                num_c, den_c = 0.0, 0.0
                lim_c = min(n_tr, 4096)
                for c0 in range(0, lim_c, 2048):
                    c1 = min(c0 + 2048, lim_c)
                    w2 = tw_sg[s_tr + c0 : s_tr + c1].double().pow(2)
                    yf = (F.rms_norm(o_full[c0:c1], (H,), eps=EPS) * en_vec).double()
                    ys = (F.rms_norm(F.linear(ak[c0:c1], wd_new).float(), (H,), eps=EPS) * en_vec).double()
                    num_c += float((w2 * (ys * yf).sum(dim=-1)).sum().item())
                    den_c += float((w2 * (ys * ys).sum(dim=-1)).sum().item())
                c_e = max(0.5, min(1.2, num_c / max(den_c, 1e-12))) if den_c > 1e-12 else 1.0

            if n_va > 0:
                en_scaled = en_vec * c_e
                for qname, _, qmode in QUANT_SPECS:
                    # For MXFP4, up_proj is bit-copied from 1.1T (`wu_k` IS already exact MXFP4!)
                    wu_q = wu_k if qmode in ("bf16", "mxfp4") else quant_dequant_sim(wu_k, qmode, byte_lut)
                    wd_q = quant_dequant_sim(wd_new, qmode, byte_lut)
                    h_q = F.relu(F.linear(xva_e, wu_q)).pow(2)
                    o_q = F.linear(h_q, wd_q).float()
                    y_q = (F.rms_norm(o_q, (H,), eps=EPS) * en_scaled) * wva_e
                    y_acc[(dk, qname)].index_add_(0, tva_idx, y_q)
                    del wu_q, wd_q, h_q, o_q, y_q
            del wu_k, wd_k, wd_new

        del wu_full, wd_full, act_full, o_full, wt_all

    # Compute exact metrics on CPU
    rows = []
    ref_rt_sq = float(y_va.pow(2).sum().item())
    ref_tot_sq = float(y_tot_ref.pow(2).sum().item())
    t_rank = compute_eff_rank(y_va)

    for dk in D_KEEPS:
        for qname, bpw, _ in QUANT_SPECS:
            yp = y_acc[(dk, qname)].cpu()
            rt_mse = float((yp - y_va).pow(2).sum().item() / max(ref_rt_sq, 1e-12))
            rt_cos = float(F.cosine_similarity(yp, y_va, dim=-1).mean().item())
            ytot = yp + y_sh_va
            tot_mse = float((ytot - y_tot_ref).pow(2).sum().item() / max(ref_tot_sq, 1e-12))
            tot_cos = float(F.cosine_similarity(ytot, y_tot_ref, dim=-1).mean().item())
            s_rank = compute_eff_rank(yp)
            bud = gguf_vram_budget(dk, bpw)
            rows.append({
                "layer": layer_idx,
                "d_keep": dk,
                "quant": qname,
                "bpw": bpw,
                "total_B": round(bud["total_B"], 1),
                "active_B": round(bud["active_B"], 1),
                "gguf_q8_gib": round(bud["gguf_q8_gib"], 2),
                "gguf_q6_gib": round(bud["gguf_q6_gib"], 2),
                "headroom_q6": round(bud["headroom_q6"], 2),
                "rt_mse": round(rt_mse, 5),
                "tot_ffn_mse": round(tot_mse, 5),
                "rt_cos": round(rt_cos, 5),
                "tot_cos": round(tot_cos, 5),
                "s_rank": round(s_rank, 1),
                "t_rank": round(t_rank, 1),
            })

    print(f"[L{layer_idx:02d}] Finished 4 d_keeps x 8 quantizers in {time.time()-t0:.1f}s!", flush=True)
    del up_p, up_s, dn_p, dn_s, y_acc, x_tr_g, x_va_g
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def main():
    t_all = time.time()
    assert torch.cuda.is_available(), "ROCm/CUDA GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"=== Sub-4-Bit Pareto Scout (#3) on L02/L32/L63 (0 downloads) | GPU: {props.name} ===", flush=True)

    all_rows = []
    for l in LAYERS:
        all_rows.extend(evaluate_layer(l, device))

    # Write detailed CSV
    fieldnames = list(all_rows[0].keys())
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    # Aggregate 3-layer means
    agg = []
    for dk in D_KEEPS:
        for qname, bpw, _ in QUANT_SPECS:
            sub = [r for r in all_rows if r["d_keep"] == dk and r["quant"] == qname]
            by_l = {r["layer"]: r for r in sub}
            bud = gguf_vram_budget(dk, bpw)
            agg.append({
                "d_keep": dk, "quant": qname, "bpw": bpw,
                "total_B": bud["total_B"], "active_B": bud["active_B"],
                "q8_gib": bud["gguf_q8_gib"], "q6_gib": bud["gguf_q6_gib"],
                "hr_q8": bud["headroom_q8"], "hr_q6": bud["headroom_q6"],
                "l02_mse": by_l[2]["rt_mse"], "l32_mse": by_l[32]["rt_mse"], "l63_mse": by_l[63]["rt_mse"],
                "mean_rt_mse": sum(r["rt_mse"] for r in sub) / 3.0,
                "mean_tot_mse": sum(r["tot_ffn_mse"] for r in sub) / 3.0,
                "mean_tot_cos": sum(r["tot_cos"] for r in sub) / 3.0,
                "mean_rank": sum(r["s_rank"] for r in sub) / 3.0,
            })

    # Reference baseline: v4 = 512 @ MXFP4
    v4_ref = next(x for x in agg if x["d_keep"] == 512 and x["quant"] == "MXFP4")

    md = [
        "# Sub-4-Bit Pareto Scout (#3) — `d_keep ∈ {512, 768, 1024, 1280}` × `1.75–16 bpw` (`L02 / L32 / L63`)",
        "",
        f"- **VGM usable:** `{VGM_GIB:.2f} GiB` | **Fixed skeleton (`23.23B`):** `Q8_0 = {SKEL_Q8_GIB:.2f} GiB`, `Q6_K = {SKEL_Q6_GIB:.2f} GiB`",
        f"- **Feasible VRAM target (`>= 5.0 GiB` free for KV cache + compute):** `<= 94.7 GiB`",
        f"- **Baseline `v4` (`256×512 @ MXFP4`):** `Mean RtMSE = {v4_ref['mean_rt_mse']:.4f}` (`L02={v4_ref['l02_mse']:.4f}`, `L32={v4_ref['l32_mse']:.4f}`, `L63={v4_ref['l63_mse']:.4f}`), `TotFFN = {v4_ref['mean_tot_mse']:.4f}`, `Q8_GGUF = {v4_ref['q8_gib']:.1f} GiB`",
        "",
        "## 1. Frontier of FEASIBLE Configs (`GGUF_Q6 <= 94.7 GiB`, sorted by `Mean RtMSE`)",
        "| Config (`256 × d_keep @ Quant`) | Params | Active | `Q8_GGUF` | `Q6_GGUF` | Libre (`Q6`) | `L02` | `L32` | `L63` | **Mean RtMSE** | **TotFFN** | `Cos_tot` | `Rank` | vs `v4` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    feasible = sorted([x for x in agg if x["q6_gib"] <= 94.74], key=lambda x: x["mean_rt_mse"])
    for x in feasible:
        delta_v4 = x["mean_rt_mse"] - v4_ref["mean_rt_mse"]
        mark = " **<-- v4**" if (x["d_keep"] == 512 and x["quant"] == "MXFP4") else (" **BETTER**" if delta_v4 < -0.002 else "")
        md.append(
            f"| `256×{x['d_keep']} @ {x['quant']}` ({x['bpw']:.2f}b){mark} | {x['total_B']:.0f}B | {x['active_B']:.1f}B | "
            f"{x['q8_gib']:.1f}G | {x['q6_gib']:.1f}G | {x['hr_q6']:+.1f}G | "
            f"{x['l02_mse']:.4f} | {x['l32_mse']:.4f} | {x['l63_mse']:.4f} | "
            f"**{x['mean_rt_mse']:.4f}** | {x['mean_tot_mse']:.4f} | {x['mean_tot_cos']:.4f} | {x['mean_rank']:.1f} | {delta_v4:+.4f} |"
        )

    md.extend([
        "",
        "## 2. Full Matrix (`d_keep` × Quantizer, including BF16 reference & over-VRAM configs)",
        "| `d_keep` | `Quant` (`bpw`) | `Q6_GGUF` | `L02` | `L32` | `L63` | **Mean RtMSE** | `TotFFN` | `Rank` | Cabe (`<=94.7G`) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for x in agg:
        fits = "YES" if x["q6_gib"] <= 94.74 else ("TIGHT" if x["q6_gib"] <= 99.0 else "NO")
        md.append(
            f"| {x['d_keep']} | `{x['quant']}` ({x['bpw']:.2f}) | {x['q6_gib']:.1f}G | "
            f"{x['l02_mse']:.4f} | {x['l32_mse']:.4f} | {x['l63_mse']:.4f} | "
            f"**{x['mean_rt_mse']:.4f}** | {x['mean_tot_mse']:.4f} | {x['mean_rank']:.1f} | {fits} |"
        )

    summary_txt = "\n".join(md) + "\n"
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(summary_txt)
    print("\n" + summary_txt, flush=True)
    print(f"Saved -> {OUT_CSV} & {OUT_MD} (total {(time.time()-t_all)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
