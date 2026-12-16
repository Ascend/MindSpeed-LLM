# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from mindspeed_llm.tasks.models.transformer import hunyuan_large_attention as hunyuan
from mindspeed_llm.tasks.models.transformer import minimax_attention as minimax
from mindspeed_llm.tasks.models.transformer import transformer_layer_hunyuan as hunyuan_layer
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


def test_minimax_qkv_split_applies_optional_norms():
    """Author: gai0718; Date: 2026-10-30; Description: grouped QKV split and norm; Remarks: CPU."""
    mixed = torch.arange(16, dtype=torch.float32).reshape(2, 1, 8)
    obj = SimpleNamespace(
        linear_qkv=lambda hidden: (mixed, None),
        num_query_groups_per_partition=1,
        num_attention_heads_per_partition=2,
        hidden_size_per_attention_head=2,
        q_layernorm=lambda value: value + 1,
        k_layernorm=lambda value: value - 1,
        config=SimpleNamespace(test_mode=False),
    )

    query, key, value = minimax.MinimaxAttention.get_query_key_value_tensors(obj, torch.empty(2, 1, 3))

    assert query.shape == (2, 1, 2, 2)
    assert key.shape == value.shape == (2, 1, 1, 2)
    torch.testing.assert_close(query.flatten(), mixed[..., :4].flatten() + 1)
    torch.testing.assert_close(key.flatten(), mixed[..., 4:6].flatten() - 1)
    torch.testing.assert_close(value.flatten(), mixed[..., 6:8].flatten())


@pytest.mark.parametrize("layout", test_config["test_minimax_forward_layout"])
@pytest.mark.parametrize("checkpoint", test_config["test_minimax_forward_checkpoint"])
def test_minimax_forward_routes_rotary_packed_and_checkpoint_paths(layout, checkpoint):
    """Author: gai0718; Date: 2026-10-30; Description: attention core and packed CP layouts; Remarks: mocked core."""
    query = torch.ones(2, 1, 1, 2)
    key = query * 2
    value = query * 3
    packed = object() if layout != 'plain' else None
    cp_size = 1 if layout == 'plain' else 2
    core_shape = (2, 1, 2) if layout == 'packed' else query.shape
    core_output = torch.full(core_shape, 4.0)
    output, bias = torch.full((2, 1, 2), 5.0), torch.full((2,), 6.0)
    args = SimpleNamespace(context_parallel_size=cp_size)
    obj = SimpleNamespace(
        config=SimpleNamespace(context_parallel_algo='ulysses_cp_algo' if layout == 'ulysses' else None),
        get_query_key_value_tensors=Mock(return_value=(query, key, value)),
        _adjust_key_value_for_inference=Mock(
            side_effect=lambda context, q, k, v, rope, *rest: (q, k, v, rope, 'causal')
        ),
        checkpoint_core_attention=checkpoint,
        training=checkpoint,
        core_attention=Mock(return_value=core_output),
        _checkpointed_attention_forward=Mock(return_value=core_output),
        linear_proj=Mock(return_value=(output, bias)),
    )
    core = obj._checkpointed_attention_forward if checkpoint else obj.core_attention
    rotary = torch.ones(1) if layout != 'plain' else None
    hidden = torch.zeros(2, 1, 2)

    with (
        patch.object(minimax, 'get_args', return_value=args),
        patch.object(minimax, 'apply_rotary_pos_emb', side_effect=lambda tensor, *a, **k: tensor) as apply_rope,
    ):
        actual = minimax.MinimaxAttention.forward(obj, hidden, None, rotary_pos_emb=rotary, packed_seq_params=packed)

    assert actual[0] is output and actual[1] is bias
    assert core.call_count == 1
    assert core.call_args.args[0].shape == core_shape
    assert apply_rope.call_count == (2 if rotary is not None else 0)


def test_minimax_realtime_sync_checks_data_and_tensor_ranks():
    """Author: gai0718; Date: 2026-10-30; Description: Q/K norm replica equality; Remarks: mocked collectives."""
    norm = SimpleNamespace(weight=torch.nn.Parameter(torch.ones(2)), bias=torch.nn.Parameter(torch.zeros(2)))
    obj = SimpleNamespace(config=SimpleNamespace(qk_layernorm=True), q_layernorm=norm, k_layernorm=norm)
    with (
        patch.object(minimax, 'get_data_parallel_rank', return_value=0),
        patch.object(minimax, 'get_data_parallel_world_size', return_value=1),
        patch.object(minimax, 'get_data_parallel_group', return_value='dp'),
        patch.object(minimax, 'get_tensor_model_parallel_rank', return_value=0),
        patch.object(minimax, 'get_tensor_model_parallel_world_size', return_value=1),
        patch.object(minimax, 'get_tensor_model_parallel_group', return_value='tp'),
        patch.object(torch.distributed, 'all_gather') as gather,
    ):
        minimax.MinimaxAttention.run_realtime_tests(obj)
    assert gather.call_count == 2


def test_hunyuan_rotary_helpers_match_half_rotation():
    """Author: gai0718; Date: 2026-10-30; Description: rotary half rotation and position lookup; Remarks: CPU."""
    query = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]])
    key = query * 2
    cos = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    sin = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    actual_q, actual_k = hunyuan.apply_rotary_pos_emb(query, key, cos, sin, torch.tensor([[1]]))

    torch.testing.assert_close(hunyuan.rotate_half(query), torch.tensor([[[[-3.0, -4.0, 1.0, 2.0]]]]))
    torch.testing.assert_close(actual_q, hunyuan.rotate_half(query))
    torch.testing.assert_close(actual_k, hunyuan.rotate_half(key))


def test_hunyuan_qkv_split_uses_torch_fallback():
    """Author: gai0718; Date: 2026-10-30; Description: QKV grouped split fallback; Remarks: CPU."""
    mixed = torch.arange(16, dtype=torch.float32).reshape(2, 1, 8)
    obj = SimpleNamespace(
        linear_qkv=lambda hidden: (mixed, None),
        num_query_groups_per_partition=1,
        num_attention_heads_per_partition=2,
        hidden_size_per_attention_head=2,
        q_layernorm=None,
        config=SimpleNamespace(test_mode=False),
    )
    with patch.object(hunyuan, 'SplitAlongDim', None):
        query, key, value = hunyuan.HunyuanLargeAttention.get_query_key_value_tensors(obj, torch.empty(2, 1, 3))
    assert query.shape == (2, 1, 2, 2)
    assert key.shape == value.shape == (2, 1, 1, 2)
    torch.testing.assert_close(query.flatten(), mixed[..., :4].flatten())
    torch.testing.assert_close(key.flatten(), mixed[..., 4:6].flatten())
    torch.testing.assert_close(value.flatten(), mixed[..., 6:8].flatten())


@pytest.mark.parametrize('checkpoint', [False, True])
@pytest.mark.parametrize('with_mask', [False, True])
def test_hunyuan_forward_rotary_mask_and_attention_paths(checkpoint, with_mask):
    """Author: gai0718; Date: 2026-10-30; Description: rotary attention forward and mask conversion; Remarks: CPU."""
    hidden = torch.zeros(2, 1, 4)
    query = torch.arange(8, dtype=torch.float32).reshape(2, 1, 1, 4)
    key, value = query + 1, query + 2
    cos = torch.ones(2, 4)
    sin = torch.zeros(2, 4)
    core_output = torch.ones_like(query)
    output, bias = torch.full((2, 1, 4), 3.0), torch.full((4,), 4.0)
    prepared_mask = torch.ones(1, 1, 2, 2)
    obj = SimpleNamespace(
        layer_number_global=1,
        cla_share_factor=2,
        get_query_key_value_tensors=Mock(return_value=(query, key, value)),
        _adjust_key_value_for_inference=Mock(side_effect=lambda context, q, k, v, rope: (None, k, v, rope, 'causal')),
        rotary_emb=Mock(return_value=(cos, sin)),
        q_layernorm=None,
        k_layernorm=None,
        checkpoint_core_attention=checkpoint,
        training=checkpoint,
        core_attention=Mock(return_value=core_output),
        _checkpointed_attention_forward=Mock(return_value=core_output),
        linear_proj=Mock(return_value=(output, bias)),
    )
    args = SimpleNamespace(sequence_parallel=False)
    mask = torch.ones(1, 2, dtype=torch.bool) if with_mask else None
    packed = None

    with (
        patch.object(hunyuan, 'get_args', return_value=args),
        patch.object(hunyuan.mpu, 'get_expert_model_parallel_world_size', return_value=1),
        patch.object(hunyuan.mpu, 'get_tensor_model_parallel_world_size', return_value=1),
        patch.object(hunyuan, '_prepare_4d_causal_attention_mask', return_value=prepared_mask) as prepare,
    ):
        actual, actual_bias, kv = hunyuan.HunyuanLargeAttention.forward(obj, hidden, mask, packed_seq_params=packed)

    assert actual is output and actual_bias is bias
    assert kv[0] is key and kv[1] is value
    if with_mask:
        prepare.assert_called_once()
    else:
        prepare.assert_not_called()
    core = obj._checkpointed_attention_forward if checkpoint else obj.core_attention
    assert core.call_count == 1
    passed_mask = core.call_args.args[3]
    if with_mask:
        assert passed_mask.dtype == torch.bool
        torch.testing.assert_close(passed_mask, prepared_mask.bool())
    else:
        assert passed_mask is None


@pytest.mark.parametrize('expert_kind', ['grouped', 'sequential', 'dense'])
def test_hunyuan_layer_assigns_layer_number_to_mlp_modules(expert_kind):
    """Author: gai0718; Date: 2026-12-09; Description: checkpoint layer numbering; Remarks: CPU."""

    class DummyMoE:
        pass

    class DummyGrouped:
        pass

    class DummySequential:
        pass

    def base_init(obj, **_kwargs):
        torch.nn.Module.__init__(obj)  # pylint: disable=unnecessary-dunder-call
        obj.layer_number = 7

    with (
        patch.object(hunyuan_layer.HunyuanLargeTransformerLayer.__bases__[0], '__init__', base_init),
        patch.object(hunyuan_layer, 'MoELayer', DummyMoE),
        patch.object(hunyuan_layer, 'GroupedMLP', DummyGrouped),
        patch.object(hunyuan_layer, 'SequentialMLP', DummySequential),
    ):
        obj = hunyuan_layer.HunyuanLargeTransformerLayer.__new__(hunyuan_layer.HunyuanLargeTransformerLayer)
        if expert_kind == 'dense':
            obj.mlp = SimpleNamespace()
        else:
            experts = DummyGrouped() if expert_kind == 'grouped' else DummySequential()
            if expert_kind == 'sequential':
                experts.local_experts = [SimpleNamespace(), SimpleNamespace()]
            obj.mlp = DummyMoE()
            obj.mlp.experts = experts
        hunyuan_layer.HunyuanLargeTransformerLayer.__init__(  # pylint: disable=unnecessary-dunder-call
            obj, object(), object(), 7
        )

    if expert_kind == 'grouped':
        assert obj.mlp.experts.layer_number == 7
    elif expert_kind == 'sequential':
        assert all(expert.layer_number == 7 for expert in obj.mlp.experts.local_experts)
    else:
        assert obj.mlp.layer_number == 7


def test_hunyuan_layer_forward_applies_fp32_norm_depth_scaling_and_bias():
    """Author: gai0718; Date: 2026-12-09; Description: full Hunyuan layer residual path; Remarks: CPU mocked modules."""
    hidden = torch.ones(2, 1, 4, requires_grad=True)
    args = SimpleNamespace(input_layernorm_in_fp32=True, scale_depth=2.0, num_layers=4)
    obj = hunyuan_layer.HunyuanLargeTransformerLayer.__new__(hunyuan_layer.HunyuanLargeTransformerLayer)
    torch.nn.Module.__init__(obj)  # pylint: disable=unnecessary-dunder-call
    obj.input_layernorm = Mock(return_value=hidden)
    obj.self_attention = Mock(return_value=(torch.full_like(hidden, 2.0), None, 'kv'))
    obj.pre_mlp_layernorm = Mock(return_value=hidden)
    obj.mlp = Mock(return_value=(torch.full_like(hidden, 3.0), torch.ones(4)))
    obj.bias_dropout_add_exec_handler = lambda: __import__('contextlib').nullcontext()
    obj.mlp_bda = Mock(return_value=lambda output, residual, dropout: output[0] + residual + output[1])
    obj.training = False
    obj.config = SimpleNamespace(bias_dropout_fusion=False)
    obj.hidden_dropout = 0.0

    with patch.object(hunyuan_layer, 'get_args', return_value=args):
        output, context, key_value = hunyuan_layer.HunyuanLargeTransformerLayer.forward(
            obj, hidden, attention_mask=None, context='context'
        )

    torch.testing.assert_close(output, torch.full_like(hidden, 7.0))
    assert obj.input_layernorm.call_args.args[0].dtype == torch.float32
    assert obj.self_attention.call_args.args[0].dtype == torch.float32
    assert context == 'context' and key_value == 'kv'
    obj.mlp_bda.assert_called_once_with(False, False)


@pytest.mark.parametrize('shared_kv,qk_norm', [(False, False), (True, False), (False, True)])
def test_hunyuan_attention_initializes_kv_and_optional_norms(shared_kv, qk_norm):
    """Author: gai0718; Date: 2026-12-09; Description: Hunyuan attention construction; Remarks: CPU mocked modules."""
    modules = [Mock(name=f'module-{index}') for index in range(3)]
    config = SimpleNamespace(
        kv_channels=2,
        num_query_groups=2,
        hidden_size=8,
        init_method=None,
        add_bias_linear=False,
        add_qkv_bias=True,
        layernorm_epsilon=1e-5,
        num_attention_heads=4,
    )
    submodules = SimpleNamespace(
        linear_qkv='linear_qkv',
        q_layernorm='q_layernorm' if qk_norm else None,
        k_layernorm='k_layernorm' if qk_norm else None,
    )
    args = SimpleNamespace(cla_share_factor=2, seq_length=16)

    def base_init(obj, **_kwargs):
        torch.nn.Module.__init__(obj)  # pylint: disable=unnecessary-dunder-call
        obj.config = config
        obj.query_projection_size = 8
        obj.hidden_size_per_attention_head = 2
        obj.num_attention_heads_per_partition = 4
        obj.num_query_groups_per_partition = 2

    with (
        patch.object(hunyuan.SelfAttention, '__init__', base_init),
        patch.object(hunyuan, 'get_args', return_value=args),
        patch.object(hunyuan, '_get_layer_offset', return_value=1),
        patch.object(hunyuan, 'HunYuanDynamicNTKAlphaRotaryEmbedding', return_value='rotary') as rope,
        patch.object(hunyuan, 'build_module', side_effect=modules) as build,
    ):
        layer_number = 1 if shared_kv else 2
        obj = hunyuan.HunyuanLargeAttention(config, submodules, layer_number)

    assert obj.cla_share_factor == 2
    assert obj.layer_number_global == (2 if shared_kv else 3)
    assert obj.kv_projection_size == (0 if shared_kv else 4)
    assert obj.linear_qkv is modules[0]
    assert obj.q_layernorm is (modules[1] if qk_norm else None)
    assert obj.k_layernorm is (modules[2] if qk_norm else None)
    assert obj.rotary_emb == 'rotary'
    assert build.call_count == (3 if qk_norm else 1)
    rope.assert_called_once()


@pytest.mark.parametrize('split_backend', [False, True])
def test_hunyuan_query_key_value_split_and_realtime_check(split_backend):
    """Author: gai0718; Date: 2026-12-09; Description: grouped QKV splitting; Remarks: CPU mocked collective."""
    mixed = torch.arange(16, dtype=torch.float32).reshape(2, 1, 8)
    norms = SimpleNamespace(
        weight=torch.nn.Parameter(torch.ones(2)),
        bias=torch.nn.Parameter(torch.zeros(2)),
    )
    obj = SimpleNamespace(
        linear_qkv=Mock(return_value=(mixed, None)),
        num_query_groups_per_partition=1,
        num_attention_heads_per_partition=2,
        hidden_size_per_attention_head=2,
        config=SimpleNamespace(test_mode=True),
        run_realtime_tests=Mock(),
        q_layernorm=norms,
        k_layernorm=norms,
    )

    def split(tensor, dim, sizes):
        return torch.split(tensor, sizes, dim=dim)

    if not split_backend:
        split = None
    with patch.object(hunyuan, 'SplitAlongDim', split):
        query, key, value = hunyuan.HunyuanLargeAttention.get_query_key_value_tensors(obj, mixed)
    assert query.shape == (2, 1, 2, 2)
    assert key.shape == value.shape == (2, 1, 1, 2)
    torch.testing.assert_close(query.flatten(), mixed[..., :4].flatten())
    torch.testing.assert_close(key.flatten(), mixed[..., 4:6].flatten())
    torch.testing.assert_close(value.flatten(), mixed[..., 6:8].flatten())
    obj.run_realtime_tests.assert_called_once_with()
    assert hunyuan.HunyuanLargeAttention.get_query_tensors(obj, mixed).shape == (2, 1, 4, 2)


def test_hunyuan_realtime_check_gathers_dp_and_tp_norms():
    """Author: gai0718; Date: 2026-12-09; Description: DP/TP norm replica checks; Remarks: CPU mocked collective."""
    norm = SimpleNamespace(
        weight=torch.nn.Parameter(torch.ones(2)),
        bias=torch.nn.Parameter(torch.zeros(2)),
    )
    obj = SimpleNamespace(config=SimpleNamespace(qk_layernorm=True), q_layernorm=norm, k_layernorm=norm)

    def gather(outputs, source, **_kwargs):
        for output in outputs:
            output.copy_(source)

    with (
        patch.object(hunyuan, 'get_data_parallel_rank', return_value=0),
        patch.object(hunyuan, 'get_data_parallel_world_size', return_value=2),
        patch.object(hunyuan, 'get_data_parallel_group', return_value='dp'),
        patch.object(hunyuan, 'get_tensor_model_parallel_rank', return_value=1),
        patch.object(hunyuan, 'get_tensor_model_parallel_world_size', return_value=2),
        patch.object(hunyuan, 'get_tensor_model_parallel_group', return_value='tp'),
        patch.object(hunyuan.torch.distributed, 'all_gather', side_effect=gather) as all_gather,
    ):
        hunyuan.HunyuanLargeAttention.run_realtime_tests(obj)
    assert all_gather.call_count == 2

    obj.config.qk_layernorm = False
    hunyuan.HunyuanLargeAttention.run_realtime_tests(obj)
