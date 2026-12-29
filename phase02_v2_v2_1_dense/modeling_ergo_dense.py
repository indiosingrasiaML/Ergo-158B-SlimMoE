"""
Custom HF Transformers architecture for Ergo-48B-Dense-v2 (Sequential Data-Driven Distillation).

Matches `v2_prep/distill_ergo_sequential_v2.py` bit-for-bit:
- Subclasses native `ErgoForCausalLM`, preserving intact:
  - Layer 0 dense MLP (`ErgoMLP` with `relu2`)
  - All 64 `ErgoAttention` blocks (including Q/K norms, sliding window, and Global NoPE
    `position_embeddings=None` on layers where `layer_idx % 4 == 3`)
  - All `ErgoRMSNorm` layers (`input_layernorm`, `post_attention_layernorm`,
    `pre_feedforward_layernorm`, `post_feedforward_layernorm`)
  - All `ErgoResidualGate` modules (`attention_residual_gate`, `feedforward_residual_gate`)
  - All 63 intact `ErgoSharedExpert` blocks (`up_proj`, `down_proj`, `relu2`, `norm`)
- Replaces routed 256-expert MoE in layers 1..63 with `RoutedDenseBlock`:
  - `up_proj` (8192 -> 24576), `relu2` (`F.relu(x).pow(2)`), `down_proj` (24576 -> 8192),
    and elementwise learned `out_norm` parameter (matching the exact student trained in v2).
  - `student_routed_scaling_factor = 1.0` because the v2 teacher target `Y_target` already
    incorporated `moe_routed_scaling_factor = sqrt(8)` and per-expert `ErgoExpertNorm`.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.ergo.configuration_ergo import ErgoConfig
from transformers.models.ergo.modeling_ergo import ErgoForCausalLM, ErgoSharedExpert


class ErgoDenseConfig(ErgoConfig):
    model_type = "ergo_dense"

    def __init__(
        self,
        student_inter_dim: int = 24576,
        student_act_fn: str = "relu2",
        student_routed_scaling_factor: float = 1.0,
        **kwargs,
    ):
        kwargs.pop("quantization_config", None)
        super().__init__(**kwargs)
        self.student_inter_dim = student_inter_dim
        self.student_act_fn = student_act_fn
        self.student_routed_scaling_factor = student_routed_scaling_factor


class RoutedDenseBlock(nn.Module):
    def __init__(self, hidden_size: int, student_inter_dim: int, act_fn: str = "relu2"):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, student_inter_dim, bias=False)
        self.down_proj = nn.Linear(student_inter_dim, hidden_size, bias=False)
        self.out_norm = nn.Parameter(torch.ones(hidden_size))
        self.act_fn = act_fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.up_proj(x)
        if self.act_fn == "relu2":
            h = F.relu(h).pow(2)
        else:
            h = F.silu(h)
        return self.down_proj(h) * self.out_norm.to(x.dtype)


class ErgoDistilledMoE(nn.Module):
    def __init__(self, config: ErgoDenseConfig):
        super().__init__()
        self.routed_scaling_factor = float(getattr(config, "student_routed_scaling_factor", 1.0))
        act_fn = getattr(config, "student_act_fn", "relu2")
        self.routed_dense = RoutedDenseBlock(config.hidden_size, config.student_inter_dim, act_fn=act_fn)
        self.shared_experts = ErgoSharedExpert(config)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        routed_out = self.routed_dense(hidden_states)
        if self.routed_scaling_factor != 1.0:
            routed_out = routed_out * self.routed_scaling_factor
        return routed_out + self.shared_experts(hidden_states)


class ErgoDenseForCausalLM(ErgoForCausalLM):
    config_class = ErgoDenseConfig

    def __init__(self, config: ErgoDenseConfig):
        super().__init__(config)
        for layer_idx in range(1, config.num_hidden_layers):
            self.model.layers[layer_idx].mlp = ErgoDistilledMoE(config)


AutoConfig.register("ergo_dense", ErgoDenseConfig)
AutoModelForCausalLM.register(ErgoDenseConfig, ErgoDenseForCausalLM)
