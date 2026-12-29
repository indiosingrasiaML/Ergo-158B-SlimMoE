"""
Reusable Fast Decode Patch (`torch.bmm` 8-expert single-launch) for Native `ErgoForCausalLM`.

Benchmark on AMD Strix Halo (`gfx1151`, Windows ROCm, `moe_intermediate_size=96` BF16):
  - Replaces the Python 8-iteration `for expert_idx in expert_hit:` loop during single-token
    decode (`num_tokens == 1`) with ONE batched matmul `[8, 1, 8192] @ [8, 8192, 96]` +
    `[8, 1, 96] @ [8, 96, 8192]`.
  - Validated parity vs native `ErgoExperts`: RelMSE = 2.72e-6.
  - Experts-only speedup: 22x (5.04 ms -> 0.23 ms/layer); full 64-layer decode ~1.61 -> ~3.18 tok/s.
  - Falls back automatically to native `ErgoExperts.forward` for prefill (`num_tokens > 1`).
"""

import types
import torch
import torch.nn.functional as F


def patch_bmm_decode(model) -> int:
    """Monkey-patch all `ErgoExperts` modules inside `ErgoForCausalLM` for fast `seq=1` decode."""
    patched = 0
    for layer in model.model.layers:
        mlp = getattr(layer, "mlp", None)
        experts = getattr(mlp, "experts", None)
        if experts is None or not hasattr(experts, "up_proj") or not hasattr(experts, "down_proj"):
            continue
        if getattr(experts, "_bmm_decode_patched", False):
            continue

        orig_forward = experts.forward
        eps = float(experts.post_expert_norm.eps)

        def _make_fast_forward(_orig_fwd, _eps):
            def _fast_forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
                if hidden_states.shape[0] != 1:
                    return _orig_fwd(hidden_states, top_k_index, top_k_weights)
                # Fast single-token batched 8-expert path: 1 kernel launch instead of 8
                eids = top_k_index[0]  # [top_k]
                x_rep = hidden_states.expand(eids.shape[0], -1).unsqueeze(1)  # [top_k, 1, H]
                h = F.relu(torch.bmm(x_rep, self.up_proj[eids])).pow(2)       # [top_k, 1, d_k]
                o = torch.bmm(h, self.down_proj[eids]).squeeze(1)             # [top_k, H]
                o_n = F.rms_norm(o.float(), (o.shape[-1],), eps=_eps) * self.post_expert_norm.weight[eids].float()
                out = (o_n * top_k_weights[0].float().unsqueeze(-1)).sum(dim=0, keepdim=True)
                return out.to(hidden_states.dtype)
            return _fast_forward

        experts.forward = types.MethodType(_make_fast_forward(orig_forward, eps), experts)
        experts._bmm_decode_patched = True
        patched += 1
    return patched
