"""
CPU Streaming Merger for `Ergo-158B-SlimMoE-v4` + `heal_v4_full_ckpt_120` -> GGUF-ready HF Dir.

Streams all 65 shards one at a time (~2 GiB peak CPU RAM, 0 GPU needed, ~3-4 min total):
  1. Folds FP32 LoRA (`r=16, alpha=32`) from `v4_prep/heal_v4_full_ckpt_120/v4_healed_params.safetensors`
     directly into the pristine BF16 skeleton weights (`qkv_proj`, `o_proj`, `L0.mlp.down_proj`,
     `L1..63.mlp.shared_experts.down_proj`).
  2. Replaces `mlp.experts.post_expert_norm.weight` and `mlp.gate.linear.weight` with the
     healed FP32 tensors from `ckpt_120`.
  3. Copies all `256 x 512` OCP MXFP4 expert tensors (`up_proj`, `up_proj_scale`, `down_proj`,
     `down_proj_scale`) bit-for-bit untouched (ZERO re-quantization loss!).
  4. Writes `config.json` with `"quantization_config": {"quant_method": "mxfp4"}` (plus
     `model.safetensors.index.json` + tokenizer + `tokenizer.model` + `chat_template.jinja`)
     so `llama.cpp/convert_hf_to_gguf.py --outtype q8_0`
     converts directly to `Q8_0` skeleton + zero-loss `GGML_TYPE_MXFP4` experts (~90 GiB GGUF)!
"""

import argparse
import json
import os
import shutil
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

V4_PREP_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(V4_PREP_DIR)
DEFAULT_BASE_DIR = os.path.join(WORKSPACE_DIR, "ergo-158b-slim-moe-v4")
DEFAULT_CKPT_DIR = os.path.join(V4_PREP_DIR, "heal_v4_full_ckpt_120")
DEFAULT_OUT_DIR = os.path.join(WORKSPACE_DIR, "ergo-158b-slim-moe-v4-healed")


def main():
    parser = argparse.ArgumentParser(description="Merge v4 ckpt_120 into a GGUF-ready HF BF16+MXFP4 model directory.")
    parser.add_argument("--base-dir", type=str, default=DEFAULT_BASE_DIR)
    parser.add_argument("--ckpt-dir", type=str, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    free_gib = shutil.disk_usage(args.out_dir).free / (1024 ** 3)
    print(f"=== Merging {args.ckpt_dir} -> {args.out_dir} | Disk free: {free_gib:.1f} GiB ===", flush=True)
    assert free_gib >= 125.0, f"Need >= 125 GiB free to write merged 110.7 GiB HF shards, got {free_gib:.1f} GiB!"

    with open(os.path.join(args.base_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(os.path.join(args.base_dir, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
        idx_data = json.load(f)
    wmap: dict[str, str] = idx_data["weight_map"]

    with open(os.path.join(args.ckpt_dir, "heal_meta.json"), "r", encoding="utf-8") as f:
        hmeta = json.load(f)
    assert int(hmeta["moe_intermediate_size"]) == int(cfg["moe_intermediate_size"])
    lora_r = int(hmeta["lora_r"])
    lora_alpha = float(hmeta["lora_alpha"])
    scaling = lora_alpha / float(lora_r)

    healed_sd = load_safetensors(os.path.join(args.ckpt_dir, "v4_healed_params.safetensors"), device="cpu")
    print(f"Loaded {len(healed_sd)} healed FP32 tensors (LoRA r={lora_r}, alpha={lora_alpha}, scaling={scaling:.2f})", flush=True)

    # Index LoRA pairs by base `.weight` key: e.g. `model.layers.0.self_attn.qkv_proj.weight` -> (lora_A, lora_B)
    lora_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    direct_replacements: dict[str, torch.Tensor] = {}
    for k, v in healed_sd.items():
        if k.endswith(".lora_A"):
            base_k = k[:-len(".lora_A")] + ".weight"
            b_k = k[:-len(".lora_A")] + ".lora_B"
            assert b_k in healed_sd, f"Missing {b_k}"
            lora_pairs[base_k] = (v.float(), healed_sd[b_k].float())
        elif k.endswith(".lora_B"):
            continue
        else:
            direct_replacements[k] = v.float().contiguous()

    print(f"Prepared {len(lora_pairs)} LoRA merges + {len(direct_replacements)} direct FP32 replacements.", flush=True)

    shard_to_keys: dict[str, list[str]] = {}
    for k, sf in wmap.items():
        shard_to_keys.setdefault(sf, []).append(k)

    merged_lora_cnt = 0
    replaced_cnt = 0
    total_bytes = 0
    shard_names = sorted(shard_to_keys.keys())

    for s_i, sf in enumerate(shard_names, start=1):
        src_p = os.path.join(args.base_dir, sf)
        dst_p = os.path.join(args.out_dir, sf)
        out_tensors = {}
        with safe_open(src_p, framework="pt", device="cpu") as f:
            for k in shard_to_keys[sf]:
                t = f.get_tensor(k)
                if k in lora_pairs:
                    lA, lB = lora_pairs[k]
                    delta = (lB @ lA) * scaling
                    assert delta.shape == t.shape, f"LoRA shape mismatch on {k}: {delta.shape} vs {t.shape}"
                    merged = (t.float() + delta).to(torch.bfloat16).contiguous()
                    assert torch.isfinite(merged).all(), f"Non-finite after merging {k}!"
                    out_tensors[k] = merged
                    merged_lora_cnt += 1
                elif k in direct_replacements:
                    rep = direct_replacements[k]
                    assert rep.shape == t.shape, f"Replacement shape mismatch on {k}: {rep.shape} vs {t.shape}"
                    assert torch.isfinite(rep).all(), f"Non-finite replacement on {k}!"
                    out_tensors[k] = rep
                    replaced_cnt += 1
                else:
                    out_tensors[k] = t.contiguous()

        tmp_p = dst_p + ".tmp"
        save_safetensors(out_tensors, tmp_p)
        os.replace(tmp_p, dst_p)
        total_bytes += os.path.getsize(dst_p)
        del out_tensors

        if s_i == 1 or s_i % 16 == 0 or s_i == len(shard_names):
            print(f"  [Merge] shard {s_i:02d}/{len(shard_names)} ({total_bytes/1024**3:.2f} GiB) | elapsed={time.time()-t0:.1f}s", flush=True)

    assert merged_lora_cnt == len(lora_pairs), f"Merged {merged_lora_cnt} != {len(lora_pairs)} LoRA pairs!"
    assert replaced_cnt == len(direct_replacements), f"Replaced {replaced_cnt} != {len(direct_replacements)} direct tensors!"

    # Write model.safetensors.index.json
    with open(os.path.join(args.out_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total_bytes}, "weight_map": wmap}, f, indent=2)

    # Write config.json with official `quantization_config: {"quant_method": "mxfp4"}` for llama.cpp convert_hf_to_gguf.py!
    cfg["quantization_config"] = {"quant_method": "mxfp4"}
    cfg["ergo_v4_healed_from"] = os.path.basename(args.ckpt_dir)
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    # Copy tokenizer, tokenizer.model (required by ErgoModel.set_vocab), chat_template.jinja, generation_config.json
    for fname in (
        "tokenizer.model", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "chat_template.jinja", "generation_config.json",
    ):
        src = os.path.join(args.base_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(args.out_dir, fname))

    print(
        f"\n=== MERGE COMPLETE in {time.time()-t0:.1f}s | {merged_lora_cnt} LoRAs folded + {replaced_cnt} FP32 params updated | "
        f"{total_bytes/1024**3:.2f} GiB -> {args.out_dir} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
