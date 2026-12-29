"""
Streaming Assembler for Ergo-48B-Dense-v2.1 (BF16).

Explicit orientation matching official `transformers.conversion_mapping`:
- `shared_up_proj` and `shared_down_proj`: EXPLICIT `.T.contiguous()` (ops=[Transpose]).
- All other projections: strict shape assertion, NO silent transpose heuristic.
Outputs into `ergo-48b-dense-v2.1/` with `chat_template.jinja` and `generation_config.json`.
"""

import argparse
import gc
import json
import os
import shutil
import sys
import time

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ASSEMBLY_DIR = os.path.dirname(os.path.abspath(__file__))
V2_1_PREP_DIR = os.path.dirname(ASSEMBLY_DIR)
WORKSPACE_DIR = os.path.dirname(V2_1_PREP_DIR)

META_DIR = os.path.join(V2_1_PREP_DIR, "ergo_meta")
CKPT_DIR = os.path.join(V2_1_PREP_DIR, "checkpoints")
TMP_SHARDS_DIR = os.path.join(ASSEMBLY_DIR, "tmp_shards")
OUT_MODEL_DIR = os.path.join(WORKSPACE_DIR, "ergo-48b-dense-v2.1")
LOCAL_TOKENIZER_DIR = os.path.join(WORKSPACE_DIR, "ergo-dfd-experiments", "repo_scripts")

REPO_ID = "Amazon-FMR/Ergo"
NUM_LAYERS = 64
STUDENT_INTER_DIM = 24576
MAX_SHARD_BYTES = 4_800_000_000
MIN_FREE_DISK_GB = 25.0

if ASSEMBLY_DIR not in sys.path:
    sys.path.insert(0, ASSEMBLY_DIR)
import modeling_ergo_dense  # noqa: E402


def cleanup_tmp_shards():
    if os.path.exists(TMP_SHARDS_DIR):
        shutil.rmtree(TMP_SHARDS_DIR, ignore_errors=True)
    os.makedirs(TMP_SHARDS_DIR, exist_ok=True)


def download_shard_isolated(filename: str) -> str:
    free_gb = shutil.disk_usage(WORKSPACE_DIR).free / (1024 ** 3)
    if free_gb < MIN_FREE_DISK_GB:
        cleanup_tmp_shards()
        raise RuntimeError(f"Low disk space ({free_gb:.2f} GiB < {MIN_FREE_DISK_GB} GiB) before {filename}")
    os.makedirs(TMP_SHARDS_DIR, exist_ok=True)
    cache_subdir = os.path.join(TMP_SHARDS_DIR, "_hf_cache")
    return hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        local_dir=TMP_SHARDS_DIR,
        cache_dir=cache_subdir,
    )


def assert_shape(t: torch.Tensor, expected: tuple[int, ...], name: str) -> torch.Tensor:
    if tuple(t.shape) != tuple(expected):
        raise ValueError(f"Tensor {name} shape mismatch: got {tuple(t.shape)}, expected {tuple(expected)}")
    return t


def build_config_dict() -> dict:
    with open(os.path.join(META_DIR, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg.pop("quantization_config", None)
    cfg["model_type"] = "ergo_dense"
    cfg["architectures"] = ["ErgoDenseForCausalLM"]
    cfg["student_inter_dim"] = STUDENT_INTER_DIM
    cfg["student_act_fn"] = "relu2"
    cfg["student_routed_scaling_factor"] = 1.0
    cfg["torch_dtype"] = "bfloat16"
    cfg["auto_map"] = {
        "AutoConfig": "modeling_ergo_dense.ErgoDenseConfig",
        "AutoModelForCausalLM": "modeling_ergo_dense.ErgoDenseForCausalLM",
    }
    return cfg


def map_layer_common_keys(sf, layer_idx: int, config: modeling_ergo_dense.ErgoDenseConfig) -> dict[str, torch.Tensor]:
    p_src = f"layers.{layer_idx}."
    p_dst = f"model.layers.{layer_idx}."
    qkv_out = (config.num_attention_heads + 2 * config.num_key_value_heads) * config.head_dim
    h = config.hidden_size

    # Official conversion_mapping: all attention/norm/residual weights are WeightRenaming (NO transpose)
    return {
        p_dst + "input_layernorm.weight": sf.get_tensor(p_src + "attention_norm.weight").to(torch.bfloat16),
        p_dst + "self_attn.qkv_proj.weight": assert_shape(
            sf.get_tensor(p_src + "attention.wqkv.weight"), (qkv_out, h), f"l{layer_idx}.wqkv"
        ).to(torch.bfloat16),
        p_dst + "self_attn.o_proj.weight": assert_shape(
            sf.get_tensor(p_src + "attention.wo.weight"), (h, h), f"l{layer_idx}.wo"
        ).to(torch.bfloat16),
        p_dst + "self_attn.q_norm.weight": sf.get_tensor(p_src + "attention.q_norm.weight").to(torch.bfloat16),
        p_dst + "self_attn.k_norm.weight": sf.get_tensor(p_src + "attention.k_norm.weight").to(torch.bfloat16),
        p_dst + "post_attention_layernorm.weight": sf.get_tensor(p_src + "post_attention_norm.weight").to(torch.bfloat16),
        p_dst + "attention_residual_gate.weight": sf.get_tensor(p_src + "post_attention_residual.scale").to(torch.float32),
        p_dst + "pre_feedforward_layernorm.weight": sf.get_tensor(p_src + "ffn_norm.weight").to(torch.bfloat16),
        p_dst + "post_feedforward_layernorm.weight": sf.get_tensor(p_src + "post_ffn_norm.weight").to(torch.bfloat16),
        p_dst + "feedforward_residual_gate.weight": sf.get_tensor(p_src + "post_ffn_residual.scale").to(torch.float32),
    }


def verify_all_students() -> None:
    print(f"Verifying all 63 student checkpoints in {CKPT_DIR} ...")
    for l in range(1, NUM_LAYERS):
        p = os.path.join(CKPT_DIR, f"student_layer_{l:02d}.safetensors")
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing student checkpoint: {p}")
        sd = load_file(p, device="cpu")
        for req_k, req_shape in [
            ("up_proj.weight", (STUDENT_INTER_DIM, 8192)),
            ("down_proj.weight", (8192, STUDENT_INTER_DIM)),
            ("out_norm", (8192,)),
        ]:
            if req_k not in sd:
                raise KeyError(f"{p} missing key {req_k}")
            t = sd[req_k]
            assert_shape(t, req_shape, f"l{l}.{req_k}")
            if torch.isnan(t).any() or torch.isinf(t).any():
                raise ValueError(f"{p} key {req_k} contains NaN or Inf!")
    print("All 63 student checkpoints verified (shapes OK, NaN/Inf = 0).")


def assemble_full():
    t0 = time.time()
    verify_all_students()

    os.makedirs(OUT_MODEL_DIR, exist_ok=True)
    cleanup_tmp_shards()

    with open(os.path.join(META_DIR, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]

    cfg_dict = build_config_dict()
    config = modeling_ergo_dense.ErgoDenseConfig(**cfg_dict)
    h = config.hidden_size
    sh_inter = config.shared_intermediate_size
    d0_inter = config.first_dense_intermediate_size

    current_shard: dict[str, torch.Tensor] = {}
    current_bytes = 0
    shard_idx = 1
    new_weight_map: dict[str, str] = {}
    total_bytes = 0

    def flush_shard():
        nonlocal current_shard, current_bytes, shard_idx
        if not current_shard:
            return
        fname = f"model-{shard_idx:05d}.safetensors"
        fpath = os.path.join(OUT_MODEL_DIR, fname)
        print(f"  [Write] {fname} ({len(current_shard)} tensors, {current_bytes / 1e9:.2f} GB)...", flush=True)
        save_file(current_shard, fpath)
        for k in current_shard:
            new_weight_map[k] = fname
        current_shard.clear()
        current_bytes = 0
        shard_idx += 1
        gc.collect()

    def add_tensors(td: dict[str, torch.Tensor]):
        nonlocal current_bytes, total_bytes
        for k, t in td.items():
            t_c = t.contiguous()
            nbytes = t_c.numel() * t_c.element_size()
            if current_bytes > 0 and current_bytes + nbytes > MAX_SHARD_BYTES:
                flush_shard()
            current_shard[k] = t_c
            current_bytes += nbytes
            total_bytes += nbytes

    sh1_name = weight_map["tok_embeddings.weight"]
    print(f"[1/65] Processing {sh1_name} (embeddings + norm + lm_head)...", flush=True)
    sh1_path = download_shard_isolated(sh1_name)
    with safe_open(sh1_path, framework="pt", device="cpu") as sf:
        add_tensors({
            "model.embed_tokens.weight": sf.get_tensor("tok_embeddings.weight").to(torch.bfloat16),
            "model.norm.weight": sf.get_tensor("norm.weight").to(torch.bfloat16),
            "lm_head.weight": sf.get_tensor("output.weight").to(torch.bfloat16),
        })
    cleanup_tmp_shards()

    sh2_name = weight_map["layers.0.attention.wqkv.weight"]
    print(f"[2/65] Processing {sh2_name} (Layer 0 intact dense)...", flush=True)
    sh2_path = download_shard_isolated(sh2_name)
    with safe_open(sh2_path, framework="pt", device="cpu") as sf:
        l0 = map_layer_common_keys(sf, 0, config)
        l0["model.layers.0.mlp.up_proj.weight"] = assert_shape(
            sf.get_tensor("layers.0.feed_forward.up.weight"), (d0_inter, h), "l0.up"
        ).to(torch.bfloat16)
        l0["model.layers.0.mlp.down_proj.weight"] = assert_shape(
            sf.get_tensor("layers.0.feed_forward.down.weight"), (h, d0_inter), "l0.down"
        ).to(torch.bfloat16)
        add_tensors(l0)
    cleanup_tmp_shards()

    for layer_idx in range(1, NUM_LAYERS):
        sh_name = weight_map[f"layers.{layer_idx}.attention.wqkv.weight"]
        print(f"[{layer_idx + 2}/65] Layer {layer_idx:02d} ({sh_name}) + student_layer_{layer_idx:02d}.safetensors...", flush=True)
        sh_path = download_shard_isolated(sh_name)
        with safe_open(sh_path, framework="pt", device="cpu") as sf:
            layer_td = map_layer_common_keys(sf, layer_idx, config)
            p_src = f"layers.{layer_idx}.feed_forward."
            p_dst = f"model.layers.{layer_idx}.mlp."
            # EXPLICIT TRANSPOSE per official transformers.conversion_mapping (ops=[Transpose])!
            layer_td[p_dst + "shared_experts.up_proj.weight"] = assert_shape(
                sf.get_tensor(p_src + "shared_up_proj").T.contiguous(), (sh_inter, h), f"l{layer_idx}.shared_up.T"
            ).to(torch.bfloat16)
            layer_td[p_dst + "shared_experts.down_proj.weight"] = assert_shape(
                sf.get_tensor(p_src + "shared_down_proj").T.contiguous(), (h, sh_inter), f"l{layer_idx}.shared_down.T"
            ).to(torch.bfloat16)
            layer_td[p_dst + "shared_experts.norm.weight"] = sf.get_tensor(
                p_src + "shared_expert_output_norm.scale"
            ).to(torch.bfloat16)

        st_path = os.path.join(CKPT_DIR, f"student_layer_{layer_idx:02d}.safetensors")
        st_sd = load_file(st_path, device="cpu")
        layer_td[p_dst + "routed_dense.up_proj.weight"] = st_sd["up_proj.weight"].to(torch.bfloat16)
        layer_td[p_dst + "routed_dense.down_proj.weight"] = st_sd["down_proj.weight"].to(torch.bfloat16)
        layer_td[p_dst + "routed_dense.out_norm"] = st_sd["out_norm"].to(torch.bfloat16)
        del st_sd

        add_tensors(layer_td)
        del layer_td
        cleanup_tmp_shards()

    flush_shard()

    with open(os.path.join(OUT_MODEL_DIR, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"format": "pt", "total_size": total_bytes}, "weight_map": new_weight_map}, f, indent=2)

    with open(os.path.join(OUT_MODEL_DIR, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, indent=2)

    shutil.copy2(
        os.path.join(ASSEMBLY_DIR, "modeling_ergo_dense.py"),
        os.path.join(OUT_MODEL_DIR, "modeling_ergo_dense.py"),
    )

    for tok_fname in ["tokenizer.json", "tokenizer.model", "tokenizer_config.json"]:
        src_tok = os.path.join(LOCAL_TOKENIZER_DIR, tok_fname)
        if os.path.exists(src_tok):
            shutil.copy2(src_tok, os.path.join(OUT_MODEL_DIR, tok_fname))
        else:
            hf_hub_download(repo_id=REPO_ID, filename=tok_fname, local_dir=OUT_MODEL_DIR)

    for official_fname in ["chat_template.jinja", "generation_config.json"]:
        hf_hub_download(repo_id=REPO_ID, filename=official_fname, local_dir=OUT_MODEL_DIR)

    if os.path.exists(TMP_SHARDS_DIR):
        shutil.rmtree(TMP_SHARDS_DIR, ignore_errors=True)

    print(
        f"\nAssembly v2.1 complete! Output: {OUT_MODEL_DIR} | "
        f"Shards: {shard_idx - 1} | Total size: {total_bytes / 1e9:.2f} GB | Time: {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    assemble_full()
