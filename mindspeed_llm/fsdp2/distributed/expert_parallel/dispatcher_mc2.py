# Copyright 2024 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch

from torch.distributed.tensor import DTensor
from fsdp_turbo.distributed.expert_parallel.utils import fixed_router_for_debug, normalize_expert_args
from fsdp_turbo.distributed.dist_ops import gather_along_first_dim_expert_parallel
from fsdp_turbo.ops.all2all_grouped_matmul import all2all_grouped_matmul
from fsdp_turbo.ops.grouped_matmul_all2all import grouped_matmul_all2all
from fsdp_turbo.ops.moe import permute, unpermute

from mindspeed_llm.fsdp2.ops.triton_swiglu_with_limit import apply_swiglu_activation


def get_experts_forward_mc2_fn(ep_group, fixed_router=False):
    def experts_forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor):
        hidden_states_shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])

        top_k_index, top_k_weights = normalize_expert_args(top_k_index, top_k_weights)
        if fixed_router:
            top_k_index, top_k_weights = fixed_router_for_debug(top_k_index, top_k_weights, self.num_global_experts)

        gate_up_proj = self.gate_up_proj.to_local() if isinstance(self.gate_up_proj, DTensor) else self.gate_up_proj
        down_proj = self.down_proj.to_local() if isinstance(self.down_proj, DTensor) else self.down_proj

        weights = (gate_up_proj, down_proj)

        act_fn = getattr(self, 'act_fn', None)
        act_limit = self.limit if hasattr(self, 'limit') else None
        use_triton_swiglu_limit = getattr(self, 'use_triton_swiglu_limit', False)
        num_global_experts = self.num_global_experts

        hidden_states = dispatch_mlp_combine(
            ep_group,
            hidden_states,
            top_k_index,
            top_k_weights,
            weights,
            act_fn,
            act_limit,
            num_global_experts,
            use_triton_swiglu_limit,
        )
        return hidden_states.view(*hidden_states_shape)

    return experts_forward


def dispatch_mlp_combine(
    ep_group,
    hidden_states,
    top_k_index,
    top_k_weights,
    weights,
    act_fn,
    act_limit,
    num_global_experts,
    use_triton_swiglu_limit=False,
):
    gate_up_weights, down_weights = weights
    send_counts, recv_counts = dispatch_preprocess(ep_group, top_k_index, num_global_experts)
    hidden_states, unpermute_indices1 = permute(hidden_states, top_k_index)
    hidden_states = all2all_grouped_matmul(hidden_states, gate_up_weights, ep_group, send_counts, recv_counts)
    hidden_states = apply_swiglu_activation(hidden_states, act_fn, act_limit, use_triton_swiglu_limit)
    hidden_states = grouped_matmul_all2all(hidden_states, down_weights, ep_group, recv_counts, send_counts)
    hidden_states = unpermute(hidden_states, unpermute_indices1, top_k_weights)
    return hidden_states


def dispatch_preprocess(ep_group, top_k_index, num_global_experts):
    ep_size = torch.distributed.get_world_size(ep_group)
    ep_rank = torch.distributed.get_rank(ep_group)
    num_local_experts = num_global_experts // ep_size
    local_experts_start_id = num_local_experts * ep_rank
    local_experts_end_id = local_experts_start_id + num_local_experts

    # [B*S, K] --> [E]
    num_local_tokens_per_expert = torch.histc(
        top_k_index, bins=num_global_experts, min=0, max=num_global_experts
    ).long()
    # [E] --> [EP*E]
    num_global_tokens_per_expert, _ = gather_along_first_dim_expert_parallel(num_local_tokens_per_expert, ep_group)
    send_counts = num_local_tokens_per_expert
    recv_counts = num_global_tokens_per_expert.reshape(ep_size, num_global_experts)[
        :, local_experts_start_id:local_experts_end_id
    ].reshape(-1)
    return send_counts, recv_counts
