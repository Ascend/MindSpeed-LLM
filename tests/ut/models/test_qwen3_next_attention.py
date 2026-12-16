# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
"""Qwen3-Next full-attention projections, GQA repeats, gating and checkpointing."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from mindspeed_llm.tasks.models.transformer import qwen3_next_full_attention as qwen
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


@pytest.mark.parametrize("repeat_kv", test_config["test_full_attention_repeat_kv"])
@pytest.mark.parametrize("checkpoint", test_config["test_full_attention_checkpoint"])
@pytest.mark.parametrize("rotary", test_config["test_full_attention_rotary"])
def test_full_attention_projection_gating_and_gqa(repeat_kv, checkpoint, rotary):
    """Author: gai0718; Date: 2026-10-27; Description: GQA/gating/checkpoint; Remarks: CPU mocked attention."""

    class Projection(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x), None

    config = SimpleNamespace(
        use_flash_attn=False,
        shape_order='SBH',
        hidden_size=4,
        num_attention_heads=2,
        num_query_groups=1,
        kv_channels=2,
        attention_dropout=0.0,
        init_method=None,
        output_layer_init_method=None,
        add_bias_linear=False,
        add_qkv_bias=True,
        layernorm_epsilon=1e-6,
    )
    submodules = qwen.CustomQwen3NextSelfAttentionSubmodules(
        q_layernorm=torch.nn.Identity, k_layernorm=torch.nn.Identity
    )

    def base_init(obj, **kwargs):
        torch.nn.Module.__init__(obj)  # pylint: disable=unnecessary-dunder-call
        obj.num_attention_heads_per_partition, obj.num_query_groups_per_partition = 2, 1
        obj.checkpoint_core_attention = checkpoint

    def build(spec, *sizes, **kwargs):
        return torch.nn.Identity() if spec is torch.nn.Identity else Projection(*sizes, bias=kwargs['bias'])

    with patch.object(qwen.SelfAttention, '__init__', base_init), patch.object(qwen, 'build_module', side_effect=build):
        obj = qwen.CustomQwen3NextSelfAttention(config, submodules, 1)
    captured = {}

    def core_attention(query, key, value, *args, **kwargs):
        captured['heads'] = key.shape[2]
        if key.shape[2] == 1:
            value = value.repeat_interleave(2, dim=2)
        return query + value

    obj.core_attention = Mock(side_effect=core_attention)
    obj._checkpointed_attention_forward = Mock(side_effect=core_attention)
    hidden = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4) / 10
    hidden.requires_grad_()
    args = SimpleNamespace(
        context_parallel_size=2 if repeat_kv else 1,
        context_parallel_algo='ulysses_cp_algo',
        kv_head_repeat_before_uly_alltoall=True,
    )
    positions = torch.zeros(3, 1, 1, 2) if rotary else None
    packed = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 3]), cu_seqlens_kv=torch.tensor([0, 3]))
    with (
        patch.object(qwen, 'get_args', return_value=args),
        patch.object(qwen, 'apply_rotary_pos_emb', side_effect=lambda x, *a, **kw: x) as apply_rotary,
    ):
        actual, bias = obj(hidden, None, rotary_pos_emb=positions, packed_seq_params=packed if rotary else None)
    q, gate = obj.q_proj(hidden)[0].reshape(3, 2, 2, 4).chunk(2, -1)
    v = obj.v_proj(hidden)[0].reshape(3, 2, 1, 2).expand(3, 2, 2, 2)
    expected = obj.linear_proj((q + v).reshape(3, 2, 4) * gate.reshape(3, 2, 4).sigmoid())[0]
    torch.testing.assert_close(actual, expected)
    assert bias is None
    assert captured['heads'] == (2 if repeat_kv else 1)
    assert obj._checkpointed_attention_forward.call_count == int(checkpoint)
    assert obj.core_attention.call_count == int(not checkpoint)
    assert apply_rotary.call_count == (2 if rotary else 0)
    actual.sum().backward()
    assert torch.isfinite(hidden.grad).all()
