"""
Surgical Single-Layer Re-Distillation for Ergo-48B-Dense-v2.1 (Outlier-Robust).

Purpose:
  Re-distill a single high-error layer (e.g., L47 with RelMSE=2094.05, or any of the
  8 critical layers in L43-L59) without re-distilling all 63 layers and WITHOUT
  overwriting `ergo-48b-dense-v2.1/` on disk.

Pipeline:
  1. Extract exact `X_ffn` entering `--layer` using the local `ergo-48b-dense-v2.1`
     backbone (layers 0..L-1 + layer L attention + pre_feedforward_layernorm, with
     properly transposed shared_experts) on `v2_1_prep/calib_tokens.pt`.
  2. Free the dense model, download ONLY the single MXFP4 shard for `layers.{L}.*`
     from `Amazon-FMR/Ergo` into an isolated temporary folder (with 22 GiB disk
     safety brake + immediate cleanup), and compute the exact 256-expert Top-8
     teacher target `Y_target`.
  3. Train `RoutedDenseStudent` (`up_proj`, `down_proj`, `out_norm`, `relu2`) using
     an outlier-robust loss (`rel_token_mse` or `huber_cos`), `AdamW` with weight
     decay, and gradient norm clipping (`1.0`).
  4. Save non-destructively to `v2_1_prep/surgical_layers/layer_{L:02d}.pt` along
     with full token-level error metrics (`global_rel_mse`, `tok_rel_mse` mean/p99/max,
     `cos_sim`, `rms_ratio`).
  5. Optional (`--eval-swap`): Load `ergo-48b-dense-v2.1` in eval mode, swap ONLY
     `layers.{L}.mlp.routed_dense` in memory, and run an apples-to-apples Step-0
     held-out EN/ES CE Loss A/B comparison against the v2.1 baseline.
"""

import argparse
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
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.ergo.configuration_ergo import ErgoConfig

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(SCRIPT_DIR)
META_DIR = os.path.join(SCRIPT_DIR, "ergo_meta")
CALIB_TOKENS_PATH = os.path.join(SCRIPT_DIR, "calib_tokens.pt")
DEFAULT_MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-48b-dense-v2.1")
DEFAULT_OUT_DIR = os.path.join(SCRIPT_DIR, "surgical_layers")
TMP_SHARDS_DIR = os.path.join(SCRIPT_DIR, "surgical_tmp_shards")

REPO_ID = "Amazon-FMR/Ergo"
MIN_FREE_DISK_GB = 22.0
SKIP_EVAL_DOCS = 2000

# Recorded v2.1 Step-0 held-out reference (eval_v2_1_quick_results.txt)
V2_1_REF_EN_CE = 5.6131
V2_1_REF_ES_CE = 6.0694
V2_1_REF_COMB_CE = 5.8412

FP4_E2M1_VALS = [
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
   -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def cleanup_tmp_shards():
    if os.path.exists(TMP_SHARDS_DIR):
        shutil.rmtree(TMP_SHARDS_DIR, ignore_errors=True)
    os.makedirs(TMP_SHARDS_DIR, exist_ok=True)


def check_disk_safety_or_stop(context: str):
    free_gb = shutil.disk_usage(SCRIPT_DIR).free / (1024 ** 3)
    if free_gb < MIN_FREE_DISK_GB:
        cleanup_tmp_shards()
        print(
            f"STOPPED_LOW_DISK_SPACE [{context}]: Free disk space is {free_gb:.2f} GiB "
            f"(< {MIN_FREE_DISK_GB:.1f} GiB safety threshold).",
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
def dequantize_mxfp4_to_fp8(
    packed_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    device: torch.device,
    chunk_size: int = 32,
) -> torch.Tensor:
    lut = torch.tensor(FP4_E2M1_VALS, dtype=torch.bfloat16, device=device)
    E, Out, HalfIn = packed_u8.shape
    In = HalfIn * 2
    out_tensor = torch.empty((E, Out, In), dtype=torch.float8_e4m3fn, device=device)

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

        even = (lut[low] * exp_scales[:, :, 0::2]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        odd = (lut[high] * exp_scales[:, :, 1::2]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

        out_tensor[start:end, :, 0::2] = even
        out_tensor[start:end, :, 1::2] = odd
        del p_chunk, s_chunk, low, high, exp_scales, even, odd

    torch.cuda.empty_cache()
    return out_tensor


class _StopAfterCapture(Exception):
    """Internal control-flow exception to stop forward immediately after capturing X_ffn."""


@torch.no_grad()
def extract_x_ffn_for_layer(
    model_dir: str,
    calib_tokens_path: str,
    layer_idx: int,
    device: torch.device,
    micro_batch: int = 8,
) -> tuple[torch.Tensor, int]:
    """
    Run `ergo-48b-dense-v2.1` up to `layers[layer_idx].pre_feedforward_layernorm`
    on `calib_tokens.pt` and capture exact `X_ffn` (BF16 on CPU).
    """
    tokens = torch.load(calib_tokens_path, map_location="cpu", weights_only=True).long()
    assert tokens.ndim == 2, f"Expected 2D calib_tokens [N, S], got {tuple(tokens.shape)}"
    N, S = tokens.shape
    print(f"[Phase 1] Extracting X_ffn for L{layer_idx:02d} on {N}x{S} ({N*S:,} tokens)...", flush=True)

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        trust_remote_code=True,
    )
    model.eval()
    model.config.use_cache = False
    H = int(model.config.hidden_size)
    student_inter_dim = int(getattr(model.config, "student_inter_dim", 24576))
    print(
        f"  Loaded dense model in {time.time() - t0:.1f}s | H={H}, student_inter_dim={student_inter_dim} | "
        f"VRAM={torch.cuda.memory_allocated(device)/1e9:.2f} GB",
        flush=True,
    )

    captured = {}

    def _hook(_mod, _inp, out):
        captured["x_ffn"] = out.detach().to(torch.bfloat16).cpu()
        raise _StopAfterCapture()

    handle = model.model.layers[layer_idx].pre_feedforward_layernorm.register_forward_hook(_hook)
    x_ffn_cpu = torch.empty((N, S, H), dtype=torch.bfloat16)

    t_fwd = time.time()
    try:
        sw = int(getattr(model.config, "sliding_window", 512))
        for b_start in range(0, N, micro_batch):
            b_end = min(b_start + micro_batch, N)
            inp = tokens[b_start:b_end].to(device)
            attn_ov = {"full_attention": None, "sliding_attention": None} if inp.shape[1] <= sw else None
            captured.clear()
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    model.model(input_ids=inp, attention_mask=attn_ov, use_cache=False)
            except _StopAfterCapture:
                pass
            if "x_ffn" not in captured:
                raise RuntimeError(f"Failed to capture pre_feedforward_layernorm output at L{layer_idx:02d}")
            x_ffn_cpu[b_start:b_end] = captured["x_ffn"]
            del inp
    finally:
        handle.remove()
        del model, tokens, captured
        gc.collect()
        torch.cuda.empty_cache()

    print(
        f"  Captured X_ffn {tuple(x_ffn_cpu.shape)} in {time.time() - t_fwd:.1f}s | "
        f"VRAM after cleanup={torch.cuda.memory_allocated(device)/1e9:.2f} GB",
        flush=True,
    )
    return x_ffn_cpu, student_inter_dim


@torch.no_grad()
def run_teacher_moe_layer(
    x_ffn_cpu: torch.Tensor,
    layer_idx: int,
    weight_map: dict,
    config: ErgoConfig,
    device: torch.device,
    moe_token_chunk: int = 2048,
) -> tuple[torch.Tensor, float]:
    """Download ONLY the MXFP4 shard for `layers.{layer_idx}.*`, run exact Top-8 MoE, and clean up."""
    ff_prefix = f"layers.{layer_idx}.feed_forward."
    shard_name = weight_map[ff_prefix + "up_proj"]
    print(f"[Phase 2] Downloading teacher shard {shard_name} for L{layer_idx:02d}...", flush=True)
    shard_path = download_shard_isolated(shard_name)

    t0 = time.time()
    with safe_open(shard_path, framework="pt", device="cpu") as f:
        up_p = f.get_tensor(ff_prefix + "up_proj")
        up_s = f.get_tensor(ff_prefix + "up_proj_scale")
        down_p = f.get_tensor(ff_prefix + "down_proj")
        down_s = f.get_tensor(ff_prefix + "down_proj_scale")
        exp_norm = f.get_tensor(ff_prefix + "expert_output_norm.scale").float().to(device)
        gate_kernel = f.get_tensor(ff_prefix + "gate_kernel").float().to(device)
        router_bias = f.get_tensor(ff_prefix + "router_bias").float().to(device)

    W_up_fp8 = dequantize_mxfp4_to_fp8(up_p, up_s, device)
    W_down_fp8 = dequantize_mxfp4_to_fp8(down_p, down_s, device)
    del up_p, up_s, down_p, down_s

    N, S, H = x_ffn_cpu.shape
    assert_shape(gate_kernel, (H, config.num_experts), "gate_kernel")

    top_k = config.num_experts_per_tok
    routed_scale = float(config.moe_routed_scaling_factor)
    eps = config.rms_norm_eps

    x_flat = x_ffn_cpu.view(-1, H)
    total_tokens = x_flat.shape[0]
    y_target_flat = torch.empty((total_tokens, H), dtype=torch.bfloat16)
    active_counts = []

    for t_start in range(0, total_tokens, moe_token_chunk):
        t_end = min(t_start + moe_token_chunk, total_tokens)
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

    avg_active = sum(active_counts) / max(len(active_counts), 1)
    del W_up_fp8, W_down_fp8, exp_norm, gate_kernel, router_bias
    gc.collect()
    torch.cuda.empty_cache()
    cleanup_tmp_shards()

    print(
        f"  Teacher MoE done in {time.time() - t0:.1f}s | avg_active_experts={avg_active:.1f}/256 | "
        f"tmp shard cleaned.",
        flush=True,
    )
    return y_target_flat.view(N, S, H), avg_active


class RoutedDenseStudent(nn.Module):
    def __init__(self, hidden_size: int = 8192, inter_dim: int = 24576, act_name: str = "relu2"):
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


def compute_robust_loss(
    y_hat_f: torch.Tensor,
    y_f: torch.Tensor,
    loss_type: str,
    cos_weight: float,
    huber_beta: float,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute outlier-robust loss so extreme-H_rms tokens cannot hijack relu^2 gradients.
    Returns (total_loss, mean_tok_rel_mse, mean_cos_sim).
    """
    diff = y_hat_f - y_f
    tok_err_sq = diff.pow(2).sum(dim=-1)
    tok_ref_sq = y_f.pow(2).sum(dim=-1).clamp_min(eps)
    tok_rel_mse = (tok_err_sq / tok_ref_sq).mean()
    cos_sim = F.cosine_similarity(y_hat_f, y_f, dim=-1).mean()

    if loss_type == "rel_token_mse":
        total = tok_rel_mse + cos_weight * (1.0 - cos_sim)
    elif loss_type == "huber_cos":
        # Normalize each token by its target RMS before Huber so scale stays O(1)
        tok_rms = (tok_ref_sq / y_f.shape[-1]).sqrt().unsqueeze(-1).clamp_min(1e-4)
        huber = F.smooth_l1_loss(y_hat_f / tok_rms, y_f / tok_rms, beta=huber_beta, reduction="mean")
        total = huber + cos_weight * (1.0 - cos_sim)
    else:
        raise ValueError(f"Unsupported --loss-type: {loss_type}")

    return total, tok_rel_mse, cos_sim


@torch.no_grad()
def evaluate_student_full(
    student: RoutedDenseStudent,
    x_ffn_cpu: torch.Tensor,
    y_target_cpu: torch.Tensor,
    device: torch.device,
    batch_tokens: int = 2048,
    eps: float = 1e-6,
) -> dict:
    """Evaluate global RelMSE, per-token RelMSE (mean/p99/max), CosSim, and RMS ratio."""
    student.eval()
    H = x_ffn_cpu.shape[-1]
    x_flat = x_ffn_cpu.view(-1, H)
    y_flat = y_target_cpu.view(-1, H)
    total_tokens = x_flat.shape[0]

    tok_rel_list = []
    cos_sum = 0.0
    global_err_sq = 0.0
    global_ref_sq = 0.0
    stu_sq = 0.0

    for start in range(0, total_tokens, batch_tokens):
        xb = x_flat[start : start + batch_tokens].to(device=device, dtype=torch.bfloat16)
        yb = y_flat[start : start + batch_tokens].to(device=device, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            yh = student(xb)
        yh_f = yh.float()
        y_f = yb.float()

        err_sq = (yh_f - y_f).pow(2).sum(dim=-1)
        ref_sq = y_f.pow(2).sum(dim=-1)
        tok_rel = err_sq / ref_sq.clamp_min(eps)

        tok_rel_list.append(tok_rel.cpu())
        cos_sum += float(F.cosine_similarity(yh_f, y_f, dim=-1).sum().item())
        global_err_sq += float(err_sq.sum().item())
        global_ref_sq += float(ref_sq.sum().item())
        stu_sq += float(yh_f.pow(2).sum().item())
        del xb, yb, yh, yh_f, y_f, err_sq, ref_sq, tok_rel

    all_tok_rel = torch.cat(tok_rel_list, dim=0)
    rms_t = math.sqrt(global_ref_sq / (total_tokens * H))
    rms_s = math.sqrt(stu_sq / (total_tokens * H))
    return {
        "global_rel_mse": global_err_sq / max(global_ref_sq, 1e-12),
        "tok_rel_mse_mean": float(all_tok_rel.mean().item()),
        "tok_rel_mse_median": float(all_tok_rel.median().item()),
        "tok_rel_mse_p99": float(torch.quantile(all_tok_rel, 0.99).item()),
        "tok_rel_mse_max": float(all_tok_rel.max().item()),
        "cos_sim": cos_sum / total_tokens,
        "rms_teacher": rms_t,
        "rms_student": rms_s,
        "alpha_init_est": max(0.5, min(2.0, rms_t / max(rms_s, 1e-8))),
    }


def train_surgical_student(
    x_ffn_cpu: torch.Tensor,
    y_target_cpu: torch.Tensor,
    inter_dim: int,
    args,
    device: torch.device,
) -> tuple[RoutedDenseStudent, dict]:
    H = x_ffn_cpu.shape[-1]
    x_flat = x_ffn_cpu.view(-1, H)
    y_flat = y_target_cpu.view(-1, H)
    total_tokens = x_flat.shape[0]
    steps_per_epoch = math.ceil(total_tokens / args.batch_tokens)
    total_steps = args.epochs * steps_per_epoch

    torch.manual_seed(args.seed)
    student = RoutedDenseStudent(H, inter_dim, act_name="relu2").to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    print(
        f"[Phase 3] Training surgical student L{args.layer:02d} (inter_dim={inter_dim}, "
        f"loss={args.loss_type}, cos_w={args.cos_weight}, epochs={args.epochs}, "
        f"lr={args.lr}, wd={args.weight_decay}, clip={args.grad_clip})...",
        flush=True,
    )
    t0 = time.time()
    student.train()
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(total_tokens)
        ep_loss, ep_rel, ep_cos, ep_gnorm = 0.0, 0.0, 0.0, 0.0
        n_b = 0

        for start in range(0, total_tokens, args.batch_tokens):
            idx = perm[start : start + args.batch_tokens]
            xb = x_flat[idx].to(device=device, dtype=torch.bfloat16, non_blocking=True)
            yb = y_flat[idx].to(device=device, dtype=torch.bfloat16, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                y_hat = student(xb)

            loss, tok_rel, cos_sim = compute_robust_loss(
                y_hat.float(),
                yb.float(),
                loss_type=args.loss_type,
                cos_weight=args.cos_weight,
                huber_beta=args.huber_beta,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, batch {n_b}: {loss.item()}")

            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip).item())
            optimizer.step()
            scheduler.step()

            ep_loss += float(loss.detach().item())
            ep_rel += float(tok_rel.detach().item())
            ep_cos += float(cos_sim.detach().item())
            ep_gnorm += gn
            n_b += 1
            del xb, yb, y_hat, loss, tok_rel, cos_sim

        print(
            f"  Epoch {epoch}/{args.epochs} | loss={ep_loss/n_b:.5f} | "
            f"tok_RelMSE={ep_rel/n_b:.5f} | CosSim={ep_cos/n_b:.4f} | mean_gnorm={ep_gnorm/n_b:.3f}",
            flush=True,
        )

    del optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    metrics = evaluate_student_full(student, x_ffn_cpu, y_target_cpu, device, batch_tokens=args.batch_tokens)
    metrics["train_time_s"] = round(time.time() - t0, 2)
    print(
        f"  [Eval Full Calib] global_RelMSE={metrics['global_rel_mse']:.5f} | "
        f"tok_RelMSE mean={metrics['tok_rel_mse_mean']:.5f} / p99={metrics['tok_rel_mse_p99']:.5f} / "
        f"max={metrics['tok_rel_mse_max']:.5f} | CosSim={metrics['cos_sim']:.4f} | "
        f"RMS T/S={metrics['rms_teacher']:.3f}/{metrics['rms_student']:.3f} "
        f"(alpha_est={metrics['alpha_init_est']:.3f})",
        flush=True,
    )
    return student, metrics


def collect_held_out(tokenizer, dataset_name: str, subset: str, n_seqs: int, seq_len: int = 512):
    ds = load_dataset(dataset_name, name=subset, split="train", streaming=True)
    it = iter(ds)
    for _ in range(SKIP_EVAL_DOCS):
        next(it)
    eos_id = tokenizer.eos_token_id
    chunks, buf = [], []
    for row in it:
        text = row.get("text", "")
        if not text or len(text) < 100:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        if eos_id is not None:
            buf.append(eos_id)
        while len(buf) >= seq_len and len(chunks) < n_seqs:
            chunks.append(torch.tensor([buf[:seq_len]], dtype=torch.long))
            buf = buf[seq_len:]
        if len(chunks) >= n_seqs:
            break
    return chunks


@torch.no_grad()
def eval_ce_loss(model, samples, device) -> tuple[float, float]:
    total_nll, total_tokens = 0.0, 0
    sw = int(getattr(model.config, "sliding_window", 512))
    for ids in samples:
        x = ids.to(device)
        attn_ov = {"full_attention": None, "sliding_attention": None} if x.shape[1] <= sw else None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=x, attention_mask=attn_ov, labels=x, use_cache=False)
        n_pred = x.shape[1] - 1
        total_nll += out.loss.float().item() * n_pred
        total_tokens += n_pred
        del x, out
    mean_loss = total_nll / total_tokens
    ppl = math.exp(mean_loss) if mean_loss < 80.0 else float("inf")
    return mean_loss, ppl


@torch.no_grad()
def run_ab_eval_swap(
    model_dir: str,
    layer_idx: int,
    state_bf16: dict[str, torch.Tensor],
    device: torch.device,
    n_eval_seqs: int = 8,
) -> dict:
    """
    Load `ergo-48b-dense-v2.1` in eval mode, measure exact baseline CE (EN/ES),
    swap ONLY `layers.{layer_idx}.mlp.routed_dense` in memory, and measure ΔCE.
    """
    print(f"\n[Phase 4 --eval-swap] Running A/B held-out CE evaluation for L{layer_idx:02d}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    en_samples = collect_held_out(tokenizer, "HuggingFaceFW/fineweb-edu", "sample-10BT", n_eval_seqs, 512)
    es_samples = collect_held_out(tokenizer, "HuggingFaceFW/fineweb-2", "spa_Latn", n_eval_seqs, 512)

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        trust_remote_code=True,
    )
    model.eval()
    model.config.use_cache = False

    base_en, base_en_ppl = eval_ce_loss(model, en_samples, device)
    base_es, base_es_ppl = eval_ce_loss(model, es_samples, device)
    base_comb = 0.5 * (base_en + base_es)
    print(
        f"  [Baseline v2.1] EN={base_en:.4f} (PPL {base_en_ppl:.1f}) | "
        f"ES={base_es:.4f} (PPL {base_es_ppl:.1f}) | Comb={base_comb:.4f} "
        f"(ref: {V2_1_REF_EN_CE:.2f}/{V2_1_REF_ES_CE:.2f}/{V2_1_REF_COMB_CE:.2f})",
        flush=True,
    )

    # Swap ONLY target layer routed_dense weights in memory (non-destructive)
    rd = model.model.layers[layer_idx].mlp.routed_dense
    rd.up_proj.weight.data.copy_(state_bf16["up_proj.weight"].to(device=device, dtype=rd.up_proj.weight.dtype))
    rd.down_proj.weight.data.copy_(state_bf16["down_proj.weight"].to(device=device, dtype=rd.down_proj.weight.dtype))
    rd.out_norm.data.copy_(state_bf16["out_norm"].to(device=device, dtype=rd.out_norm.dtype))

    swap_en, swap_en_ppl = eval_ce_loss(model, en_samples, device)
    swap_es, swap_es_ppl = eval_ce_loss(model, es_samples, device)
    swap_comb = 0.5 * (swap_en + swap_es)

    delta_en = swap_en - base_en
    delta_es = swap_es - base_es
    delta_comb = swap_comb - base_comb

    print(
        f"  [Swapped L{layer_idx:02d}]   EN={swap_en:.4f} (PPL {swap_en_ppl:.1f}, Δ={delta_en:+.4f}) | "
        f"ES={swap_es:.4f} (PPL {swap_es_ppl:.1f}, Δ={delta_es:+.4f}) | "
        f"Comb={swap_comb:.4f} (Δ={delta_comb:+.4f})",
        flush=True,
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "baseline_en_ce": base_en,
        "baseline_es_ce": base_es,
        "baseline_comb_ce": base_comb,
        "swapped_en_ce": swap_en,
        "swapped_es_ce": swap_es,
        "swapped_comb_ce": swap_comb,
        "delta_en_ce": delta_en,
        "delta_es_ce": delta_es,
        "delta_comb_ce": delta_comb,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Surgical single-layer outlier-robust re-distillation for Ergo-48B-Dense-v2.1."
    )
    parser.add_argument("--layer", type=int, default=47, help="Target MoE layer index in [1..63] (default: 47)")
    parser.add_argument(
        "--loss-type",
        choices=["rel_token_mse", "huber_cos"],
        default="rel_token_mse",
        help="Outlier-robust loss function (default: rel_token_mse)",
    )
    parser.add_argument("--cos-weight", type=float, default=0.25, help="Weight on (1 - cos_sim) term (default: 0.25)")
    parser.add_argument("--huber-beta", type=float, default=1.0, help="Beta for SmoothL1/Huber when --loss-type huber_cos")
    parser.add_argument("--epochs", type=int, default=6, help="Training epochs over calib_tokens.pt (default: 6)")
    parser.add_argument("--batch-tokens", type=int, default=2048, help="Tokens per optimizer batch (default: 2048)")
    parser.add_argument("--lr", type=float, default=5e-4, help="AdamW peak learning rate (default: 5e-4)")
    parser.add_argument("--weight-decay", type=float, default=0.02, help="AdamW weight decay (default: 0.02)")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Max gradient L2 norm clip (default: 1.0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR, help="Path to assembled v2.1 dense model")
    parser.add_argument("--calib-tokens", type=str, default=CALIB_TOKENS_PATH, help="Path to calib_tokens.pt")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR, help="Non-destructive output directory")
    parser.add_argument("--eval-swap", action="store_true", help="Run Step-0 in-memory A/B held-out CE eval after distilling")
    parser.add_argument("--eval-seqs", type=int, default=8, help="Held-out sequences per language for --eval-swap (default: 8)")
    return parser.parse_args()


def main():
    args = parse_args()
    if not (1 <= args.layer <= 63):
        raise ValueError(f"--layer must be in [1..63], got {args.layer}")

    t_all = time.time()
    assert torch.cuda.is_available(), "CUDA/ROCm GPU required!"
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"=== Surgical Layer Re-Distillation | L{args.layer:02d} | Device: {props.name} ({props.total_memory/1e9:.2f} GB) ===")

    weight_map = load_weight_map()
    config = load_ergo_config()

    # 1. Extract exact X_ffn from local v2.1 dense model
    x_ffn_cpu, inter_dim = extract_x_ffn_for_layer(args.model_dir, args.calib_tokens, args.layer, device)

    # 2. Compute exact 256-expert MXFP4 teacher Y_target (single shard download + cleanup)
    y_target_cpu, avg_active = run_teacher_moe_layer(x_ffn_cpu, args.layer, weight_map, config, device)

    # 3. Train outlier-robust student
    student, metrics = train_surgical_student(x_ffn_cpu, y_target_cpu, inter_dim, args, device)
    metrics["layer"] = args.layer
    metrics["avg_active_experts"] = round(avg_active, 2)
    metrics["loss_type"] = args.loss_type

    # 4. Save non-destructively to v2_1_prep/surgical_layers/layer_{L:02d}.pt
    os.makedirs(args.out_dir, exist_ok=True)
    state_bf16 = {
        "up_proj.weight": student.up_proj.weight.detach().to(torch.bfloat16).cpu(),
        "down_proj.weight": student.down_proj.weight.detach().to(torch.bfloat16).cpu(),
        "out_norm": student.out_norm.detach().to(torch.bfloat16).cpu(),
    }
    del student, x_ffn_cpu, y_target_cpu
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Optional A/B in-memory swap eval
    ab_eval = None
    if args.eval_swap:
        ab_eval = run_ab_eval_swap(args.model_dir, args.layer, state_bf16, device, n_eval_seqs=args.eval_seqs)
        metrics["eval_swap"] = ab_eval

    out_pt = os.path.join(args.out_dir, f"layer_{args.layer:02d}.pt")
    out_json = os.path.join(args.out_dir, f"layer_{args.layer:02d}_metrics.json")
    torch.save(
        {
            "layer": args.layer,
            "student_inter_dim": inter_dim,
            "state_dict": state_bf16,
            "metrics": metrics,
            "args": vars(args),
        },
        out_pt,
    )
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved non-destructive surgical checkpoint -> {out_pt}")
    print(f"Saved metrics JSON -> {out_json}")
    print(f"Total runtime: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
