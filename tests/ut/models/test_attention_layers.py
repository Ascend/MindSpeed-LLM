# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
"""Model attention initialization, MLA scaling, and post-normalized residuals."""

import math
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.transformer.enums import AttnMaskType
from mindspeed_llm.tasks.models.transformer import attention, mla_dot_product_attention as mla
from mindspeed_llm.tasks.models.transformer import transformer_layer as layer
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


@pytest.mark.parametrize("dense_bias", test_config["test_dense_bias_projection_arguments"])
def test_dense_bias_projection_arguments(dense_bias):
    """Author: gai0718; Date: 2026-10-27; Description: optional dense projection bias; Remarks: mocked base init."""
    config = SimpleNamespace(hidden_size=16, output_layer_init_method=object())
    submodules = SimpleNamespace(linear_proj=object())

    def initialize(obj, **kwargs):
        torch.nn.Module.__init__(obj)  # pylint: disable=unnecessary-dunder-call
        obj.config, obj.query_projection_size = config, 8

    with (
        patch.object(attention.SelfAttention, '__init__', initialize),
        patch.object(attention, 'get_args', return_value=SimpleNamespace(add_dense_bias=dense_bias)),
        patch.object(attention, 'build_module', return_value='biased_projection') as build,
    ):
        obj = attention.SelfAttentionWithDenseBias(config, submodules, 1)
    assert build.call_count == int(dense_bias)
    if dense_bias:
        assert obj.linear_proj == 'biased_projection'
        assert build.call_args.args == (submodules.linear_proj, 8, 16)
        assert build.call_args.kwargs['bias'] is True
        assert build.call_args.kwargs['skip_bias_add'] is False
        assert build.call_args.kwargs['input_is_parallel'] is True


@pytest.mark.parametrize("engine", test_config["test_mla_softmax_scale_and_partition_engine"])
@pytest.mark.parametrize("scaling,mscale", test_config["test_mla_softmax_scale_and_partition_scaling"])
def test_mla_softmax_scale_and_partition(engine, scaling, mscale):
    """Author: gai0718; Date: 2026-10-27; Description: MLA/Yarn scaling; Remarks: mocked base init."""
    args = SimpleNamespace(
        num_attention_heads=8,
        v_head_dim=16,
        qk_head_dim=8,
        qk_pos_emb_head_dim=8,
        rope_scaling_type=scaling,
        rope_scaling_mscale_all_dim=mscale,
        rope_scaling_factor=4.0,
    )

    def initialize(obj, **kwargs):
        torch.nn.Module.__init__(obj)  # pylint: disable=unnecessary-dunder-call
        obj.scale_mask_softmax = SimpleNamespace(scale=None)
        obj.hidden_size_per_attention_head = 16

    base = mla.TEDotProductAttention if engine else mla.DotProductAttention
    cls = mla.MlaTEDotProductAttention if engine else mla.MlaDotProductAttention
    with (
        patch.object(mla, 'get_args', return_value=args),
        patch.object(base, '__init__', initialize),
        patch.object(parallel_state, 'get_tensor_model_parallel_world_size', return_value=2),
    ):
        obj = cls(SimpleNamespace(), 1, AttnMaskType.causal, 'self')
    expected = 16**-0.5
    if scaling and mscale:
        expected *= (1 + 0.1 * math.log(4)) ** 2
    assert obj.softmax_scale == pytest.approx(expected)
    assert obj.norm_factor == pytest.approx(1 / expected)
    assert obj.hidden_size_per_partition == (128 if engine else 64)


@pytest.mark.parametrize('post_norm', [False, True])
@pytest.mark.parametrize('sliding', [None, 2])
@pytest.mark.parametrize('length', [1, 4])
def test_post_norm_residual_forward_and_sliding_mask(post_norm, sliding, length):
    """Author: gai0718; Date: 2026-10-27; Description: residual/norm/window forward; Remarks: CPU."""
    config = SimpleNamespace(
        hidden_size=2, layernorm_epsilon=1e-5, bias_dropout_fusion=False, external_cuda_graph=False
    )
    args = SimpleNamespace(interleave_sliding_window=sliding, post_norm=post_norm)

    def base_init(obj, **kwargs):
        torch.nn.Module.__init__(obj)  # pylint: disable=unnecessary-dunder-call
        obj.config, obj.layer_number, obj.hidden_dropout = config, 1, 0.0

    with (
        patch.object(layer.TransformerLayer, '__init__', base_init),
        patch.object(layer, 'get_args', return_value=args),
        patch.object(layer, 'build_module', side_effect=[lambda x: x * 2, lambda x: x * 3]),
    ):
        obj = layer.TransformerLayerWithPostNorm(config, layer.TransformerLayerSubmodulesWithPostNorm())
    obj.input_layernorm = lambda x: x
    obj.pre_cross_attn_layernorm = lambda x: x
    obj.pre_mlp_layernorm = lambda x: x
    obj.self_attention = Mock(side_effect=lambda x, **kw: (x * 2, None))
    context = torch.tensor([42.0])
    obj.cross_attention = lambda x, **kw: {'context': context, 'output': x}
    obj.mlp = lambda x: (x * 2, None)
    obj.bias_dropout_add_exec_handler = nullcontext
    obj.self_attn_bda = obj.mlp_bda = lambda *a: lambda pair, residual, p: pair[0] + residual
    obj.cross_attn_bda = lambda *a: lambda pair, residual, p: pair['output'] + residual
    hidden = torch.ones(length, 1, 2, requires_grad=True)
    mask = torch.ones(1, 1, length, length, dtype=torch.bool).triu(1)
    actual, actual_context = obj(hidden, mask)
    coefficient = 70 if post_norm else 18
    torch.testing.assert_close(actual, hidden * coefficient)
    assert actual_context is context
    expected_mask = mask.clone()
    if sliding is not None:
        expected_mask |= torch.ones_like(mask).tril(-sliding)
    torch.testing.assert_close(obj.self_attention.call_args.kwargs['attention_mask'], expected_mask)
    actual.sum().backward()
    torch.testing.assert_close(hidden.grad, torch.full_like(hidden, coefficient))


def test_post_norm_submodule_defaults_are_independent():
    """Author: gai0718; Date: 2026-10-27; Description: sharded key map isolation; Remarks: CPU."""
    first, second = layer.TransformerLayerSubmodulesWithPostNorm(), layer.TransformerLayerSubmodulesWithPostNorm()
    first.sharded_state_dict_keys_map['norm'] = 'projection.norm'
    assert second.sharded_state_dict_keys_map == {}


@pytest.mark.parametrize('scale', [None, 2.0])
@pytest.mark.parametrize('fp32_norm', [False, True])
def test_hunyuan_residual_depth_scaling_and_key_value_state(scale, fp32_norm):
    """Author: gai0718; Date: 2026-10-27; Description: Hunyuan depth/KV flow; Remarks: CPU."""
    from mindspeed_llm.tasks.models.transformer import transformer_layer_hunyuan as hunyuan

    state, context = object(), object()
    args = SimpleNamespace(input_layernorm_in_fp32=fp32_norm, scale_depth=scale, num_layers=4)
    obj = SimpleNamespace(
        input_layernorm=lambda x: x,
        pre_mlp_layernorm=lambda x: x,
        self_attention=Mock(side_effect=lambda x, **kw: (x * 2, None, state)),
        mlp=lambda x: (x * 2, None),
        bias_dropout_add_exec_handler=nullcontext,
        mlp_bda=lambda *a: lambda pair, residual, p: pair[0] + residual,
        training=True,
        config=SimpleNamespace(bias_dropout_fusion=False),
        hidden_dropout=0.0,
    )
    hidden = torch.ones(2, 1, 4, dtype=torch.bfloat16, requires_grad=True)
    with patch.object(hunyuan, 'get_args', return_value=args):
        actual, actual_context, actual_state = hunyuan.HunyuanLargeTransformerLayer.forward(
            obj, hidden, None, context=context
        )
    coefficient = 3 + 6 * (1 if scale is None else scale / 2)
    torch.testing.assert_close(actual.float(), hidden.float() * coefficient)
    assert actual_context is context and actual_state is state
    attention_input = obj.self_attention.call_args.args[0]
    assert attention_input.dtype == (torch.float32 if fp32_norm else torch.bfloat16)
    actual.sum().backward()
    torch.testing.assert_close(hidden.grad, torch.full_like(hidden, coefficient))
