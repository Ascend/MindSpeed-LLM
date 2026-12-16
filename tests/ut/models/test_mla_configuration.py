# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
"""Pipeline placement and DSA compute/share configuration contracts."""

from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from mindspeed_llm.tasks.models.transformer import multi_latent_attention as mla
from mindspeed_llm.tasks.models.transformer import dsa_index_share
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


def pipeline(rank=0, size=2, virtual=None, virtual_rank=None):
    context = ExitStack()
    for name, value in [
        ('get_pipeline_model_parallel_rank', rank),
        ('get_pipeline_model_parallel_world_size', size),
        ('get_virtual_pipeline_model_parallel_world_size', virtual),
        ('get_virtual_pipeline_model_parallel_rank', virtual_rank),
    ]:
        context.enter_context(patch.object(mla.parallel_state, name, return_value=value))
    return context


@pytest.mark.parametrize(
    'rank,virtual,virtual_rank,schedule,first,expected',
    [
        (0, None, None, None, True, 0),
        (1, None, None, None, True, 6),
        (1, 2, 0, None, True, 3),
        (1, 2, 1, None, True, 9),
        (1, None, None, 'dualpipev', True, 3),
        (1, None, None, 'dualpipev', False, 6),
    ],
)
def test_pipeline_offset_matches_global_layer_order(rank, virtual, virtual_rank, schedule, first, expected):
    """Author: gai0718; Date: 2026-10-29; Description: PP/VPP/DualPipe placement; Remarks: mocked rank metadata."""
    args = SimpleNamespace(num_layers=12, schedules_method=schedule, dualpipev_first_chunk=first)
    with pipeline(rank, 2, virtual, virtual_rank):
        assert mla._get_pipeline_layer_offset(args) == expected


@pytest.mark.parametrize("distribution", test_config["test_custom_pipeline_split"])
def test_custom_pipeline_split(distribution):
    """Author: gai0718; Date: 2026-10-29; Description: nonuniform split parsing; Remarks: CPU."""
    args = SimpleNamespace(num_layers=12, num_layer_list=distribution, schedules_method=None)
    with pipeline(rank=1):
        assert mla._get_pipeline_layer_offset(args) == 7


@pytest.mark.parametrize(
    'distribution,schedule,virtual,message',
    [
        ([12], None, None, 'length'),
        ([7, 4], None, None, 'sum'),
        ([7, 5], 'dualpipev', None, 'dualpipev'),
        ([6, 6], None, 2, 'virtual pipeline'),
    ],
)
def test_invalid_custom_pipeline_splits(distribution, schedule, virtual, message):
    """Author: gai0718; Date: 2026-10-29; Description: split compatibility validation; Remarks: CPU."""
    args = SimpleNamespace(num_layers=12, num_layer_list=distribution, schedules_method=schedule)
    with pipeline(virtual=virtual), pytest.raises(ValueError, match=message):
        mla._get_pipeline_layer_offset(args)


def test_flexible_layout_is_authoritative():
    """Author: gai0718; Date: 2026-10-29; Description: flexible layout offset; Remarks: mocked layout."""
    layout = SimpleNamespace(get_layer_offset=Mock(return_value=7))
    args = SimpleNamespace(num_layers=12, schedules_method=None)
    config = SimpleNamespace(pipeline_model_parallel_layout=layout, virtual_pipeline_model_parallel_size=2)
    with pipeline(rank=1, virtual_rank=1):
        assert mla._get_pipeline_layer_offset(args, config) == 7
    layout.get_layer_offset.assert_called_once_with(vp_stage=1, pp_rank=1)
    args.num_layer_list = [7, 5]
    with pipeline(), pytest.raises(ValueError, match='mutually exclusive'):
        mla._get_pipeline_layer_offset(args, config)


@pytest.mark.parametrize("pattern,expected", test_config["test_pattern_normalization"])
def test_pattern_normalization(pattern, expected):
    """Author: gai0718; Date: 2026-10-29; Description: F/C/S marker parsing; Remarks: CPU."""
    assert mla._normalize_dsa_pattern(SimpleNamespace(num_layers=4, index_topk_pattern=pattern)) == expected


@pytest.mark.parametrize('pattern,message', [('CS', 'one C/F/S'), ('SCCC', 'cannot start')])
def test_pattern_validation(pattern, message):
    """Author: gai0718; Date: 2026-10-29; Description: pattern length/source validation; Remarks: CPU."""
    with pytest.raises(ValueError, match=message):
        mla._normalize_dsa_pattern(SimpleNamespace(num_layers=4, index_topk_pattern=pattern))


@pytest.mark.parametrize(
    'pattern,expected',
    [
        ('CSSCSS', [(1, 3), (1, 3), (1, 3), (4, 6), (4, 6), (4, 6)]),
        (None, [(1, 1), (2, 4), (2, 4), (2, 4), (5, 6), (5, 6)]),
    ],
)
def test_compute_share_sources_and_final_consumers(pattern, expected):
    """Author: gai0718; Date: 2026-10-29; Description: DSA share group boundaries; Remarks: CPU."""
    args = SimpleNamespace(num_layers=6, index_topk_pattern=pattern, index_topk_freq=3, index_skip_topk_offset=2)
    assert [mla._resolve_dsa_source_and_end(args, i) for i in range(1, 7)] == expected


def test_share_groups_respect_pipeline_boundary():
    """Author: gai0718; Date: 2026-10-29; Description: process-local share validation; Remarks: CPU."""
    args = SimpleNamespace(num_layers=6, schedules_method=None, index_topk_pattern='CSSCSS')
    with pipeline(rank=1):
        result = mla.resolve_dsa_indexer_build_config(args, 2)
    assert result['layer_offset'] == 3
    assert result['global_layer_number'] == 5
    assert result['source_layer'] == 4 and result['group_end_layer'] == 6
    assert result['skip_dsa_topk'] is True
    args.num_layer_list = [2, 4]
    with pipeline(rank=1), pytest.raises(ValueError, match='split across pipeline'):
        mla.resolve_dsa_indexer_build_config(args, 1)


@pytest.mark.parametrize('with_metadata', [False, True])
def test_recompute_hook_restores_sequence_and_position_metadata(with_metadata):
    """Author: gai0718; Date: 2026-10-29; Description: recompute metadata lifecycle; Remarks: CPU."""
    context = (
        SimpleNamespace(actual_len=[3, 7], position_id=torch.tensor([0, 1])) if with_metadata else SimpleNamespace()
    )
    manager = SimpleNamespace(ctx=context, recompute=Mock())
    gradient = torch.ones(2)
    with (
        patch.object(mla, 'get_position_ids', return_value='old_positions'),
        patch.object(mla, 'get_actual_seq_len', return_value='old_lengths'),
        patch.object(mla, 'set_position_ids') as positions,
        patch.object(mla, 'set_actual_seq_len') as lengths,
    ):
        mla.recompute_mla(manager)(gradient)
    manager.recompute.assert_called_once_with(gradient)
    assert positions.call_count == lengths.call_count == (2 if with_metadata else 0)
    if with_metadata:
        assert positions.call_args.args == ('old_positions',)
        assert lengths.call_args.args == ('old_lengths',)


@pytest.mark.parametrize(
    'q_lora,mm_split,skip_share,transformer_engine,enable_dsa,with_kv_norm',
    [
        (3, False, False, False, True, False),
        (None, True, True, True, True, False),
        (3, True, False, False, True, False),
        (3, False, False, False, False, True),
    ],
)
def test_custom_mla_constructor_builds_split_and_unsplit_modules(
    q_lora, mm_split, skip_share, transformer_engine, enable_dsa, with_kv_norm
):
    """Author: gai0718; Date: 2026-12-09; Description: custom MLA construction; Remarks: mocked layers."""
    config = SimpleNamespace(
        hidden_size=8,
        num_attention_heads=2,
        qk_pos_emb_head_dim=2,
        qk_head_dim=2,
        q_lora_rank=q_lora,
        kv_lora_rank=2,
        v_head_dim=2,
        sequence_parallel=False,
        layernorm_epsilon=1e-5,
        init_method=lambda _x: None,
        output_layer_init_method=lambda _x: None,
        add_bias_linear=False,
        add_qkv_bias=False,
    )
    args = SimpleNamespace(
        use_flash_attn=True,
        shape_order='TND',
        mla_mm_split=mm_split,
        mla_fa_without_pad=False,
        enable_mla_scale_q_lora=q_lora is not None,
        enable_mla_scale_kv_lora=True,
        enable_mla_absorb=True,
        use_sparse_flash_attn=mm_split,
        mla_mm_split_no_fp8=False,
        padded_base_length=4,
        enable_dsa_indexer=enable_dsa,
        moe_fb_overlap=False,
        mla_up_proj_tp_overlap=False,
        recompute_mla_up_proj=False,
    )

    def initialize(self, config, submodules, layer_number, attn_mask_type):
        torch.nn.Module.__init__(self)  # pylint: disable=unnecessary-dunder-call
        self.config = config

    dsa_cfg = {
        'skip_dsa_topk': skip_share,
        'global_layer_number': 2,
        'source_layer': 1,
        'group_end_layer': 2,
    }
    with (
        patch.object(mla, 'get_args', return_value=args),
        patch.object(mla.SelfAttention, '__init__', initialize),
        patch.object(mla, 'resolve_dsa_indexer_build_config', return_value=dsa_cfg),
        patch.object(mla, 'build_module', side_effect=lambda *_args, **_kwargs: torch.nn.Identity()) as build,
        patch.object(mla.parallel_state, 'get_tensor_model_parallel_world_size', return_value=1),
    ):
        submodules = mla.MLASelfAttentionWithMMSplitSubmodules() if mm_split else mla.CustomMLASelfAttentionSubmodules()
        submodules.q_layernorm = torch.nn.Identity
        if with_kv_norm:
            submodules.kv_layernorm = torch.nn.Identity
        obj = mla.CustomMLASelfAttention(
            config,
            submodules,
            1,
        )
    assert obj.enable_mla_absorb is mm_split
    assert obj.q_head_dim == 4 and obj.fa_padding_length == 4
    assert (obj.mla_scale_q_lora is not None) is (q_lora is not None)
    assert obj.mla_scale_kv_lora is not None
    assert obj._skip_dsa_topk is (skip_share if enable_dsa else False)
    assert (obj._dsa_global_layer_number is None) is (not enable_dsa)
    assert build.call_count > 0

    with (
        patch.object(
            mla,
            'get_args',
            return_value=SimpleNamespace(
                transformer_impl='transformer_engine' if transformer_engine else 'local',
                mla_mm_split_no_fp8=False,
            ),
        ),
        patch.object(mla, 'get_dsa_indexer_spec', return_value='indexer'),
    ):
        modules = mla.get_mla_self_attn_submodules(True, mm_split, True)
    assert modules.dsa_indexer == 'indexer'
    assert (isinstance(modules, mla.MLASelfAttentionWithMMSplitSubmodules)) is mm_split


def test_custom_mla_naive_forward_projects_attention_and_output():
    """Author: gai0718; Date: 2026-12-09; Description: naive MLA projection path; Remarks: CPU mocks."""
    hidden = torch.ones(2, 1, 8)
    q_compressed = torch.ones(2, 1, 2)
    kv_compressed = torch.ones(2, 1, 2)
    k_pos = torch.ones(2, 1, 2)
    qkv = torch.cat([q_compressed, kv_compressed, k_pos], dim=-1)
    q_up = torch.ones(2, 1, 8)
    kv_up = torch.ones(2, 1, 8)
    attention_output = torch.ones(2, 1, 2, 2)
    output = torch.ones(2, 1, 8)
    config = SimpleNamespace(sequence_parallel=False, num_layers=1)
    args = SimpleNamespace(
        enable_mla_absorb=False,
        enable_dsa_indexer=False,
        mla_fa_divide_qk=True,
        mla_fa_padding=True,
        apply_rope_no_in_complex=False,
        context_parallel_size=1,
        context_parallel_algo=None,
        use_fused_lightning_indexer_loss=False,
        indexer_loss_coeff=0.0,
        mla_zero_memory=False,
        mla_swap_core_attn_out=False,
        reset_attention_mask=False,
    )
    obj = SimpleNamespace(
        _dsa_index_share=False,
        _skip_dsa_topk=False,
        _dsa_global_layer_number=None,
        _dsa_source_layer=None,
        config=config,
        linear_qkv=Mock(return_value=qkv),
        q_rank=2,
        kv_lora_rank=2,
        qk_pos_emb_head_dim=2,
        q_layernorm=lambda value: value,
        mla_scale_q_lora=None,
        mla_mm_split=False,
        linear_q_up_proj=Mock(return_value=(q_up, None)),
        num_attention_heads_per_partition=2,
        qk_head_dim=2,
        kv_layernorm=lambda value: value,
        mla_scale_kv_lora=None,
        linear_kv_up_proj=Mock(return_value=(kv_up, None)),
        v_head_dim=2,
        a2a_hooked_on_attention=False,
        use_flash_attn=False,
        q_head_dim=4,
        mla_fa_without_pad=False,
        shape_order='TND',
        fa_padding_length=4,
        num_query_groups_per_partition=2,
        mla_up_proj_tp_overlap=False,
        recompute_mla_up_proj=False,
        recompute_mla_up_proj_ckpt=None,
        dsa_indexer=mla.IdentityOp(),
        sequence_parallel=False,
        checkpoint_core_attention=False,
        training=False,
        core_attention=Mock(return_value=attention_output),
        linear_proj=Mock(return_value=(output, None)),
        attn_mask_type=mla.AttnMaskType.causal,
    )
    checkpoint = SimpleNamespace(checkpoint=lambda fn, _distribute, *inputs: fn(*inputs))
    with (
        patch.object(mla, 'get_args', return_value=args),
        patch.object(mla, 'fp8_context_wrapper', return_value=lambda fn: fn),
        patch.object(mla, 'should_recompute_mla_up_proj', return_value=True),
        patch.object(mla, 'CheckpointWithoutOutput', return_value=checkpoint),
        patch.object(mla.parallel_state, 'get_tensor_model_parallel_world_size', return_value=1),
    ):
        actual, bias = mla.CustomMLASelfAttention.forward(obj, hidden, None)
    assert actual is output and bias is None
    query, key, value = obj.core_attention.call_args.args[:3]
    assert isinstance(query, list) and isinstance(key, list)
    assert query[0].shape == query[1].shape == (2, 1, 2, 2)
    assert key[0].shape == key[1].shape == (2, 1, 2, 2)
    assert value.shape == (2, 1, 2, 2)
    obj.linear_proj.assert_called_once()


def test_custom_mla_absorb_forward_uses_latent_kv_and_output_weights():
    """Author: gai0718; Date: 2026-12-09; Description: absorb MLA latent attention path; Remarks: CPU mocks."""
    hidden = torch.ones(1, 1, 8)
    q_compressed = torch.ones(1, 1, 2)
    kv_compressed = torch.ones(1, 1, 2)
    k_pos = torch.ones(1, 1, 2)
    qkv = torch.cat([q_compressed, kv_compressed, k_pos], dim=-1)
    q_nope = torch.ones(1, 1, 2)
    q_rope = torch.ones(1, 1, 2)
    core_output = torch.ones(1, 1, 1, 2)
    projected = torch.ones(1, 1, 8)
    config = SimpleNamespace(sequence_parallel=False, num_layers=1)
    args = SimpleNamespace(
        enable_mla_absorb=True,
        enable_dsa_indexer=False,
        mla_fa_divide_qk=False,
        apply_rope_no_in_complex=False,
        context_parallel_size=1,
        context_parallel_algo=None,
        use_fused_lightning_indexer_loss=False,
        indexer_loss_coeff=0.0,
        mla_zero_memory=False,
        mla_swap_core_attn_out=False,
        reset_attention_mask=False,
    )
    linear_kv_nope = Mock(return_value=(torch.ones(1, 1, 2), None))
    linear_kv_nope.weight = torch.ones(2, 2)
    linear_v = Mock(return_value=(torch.ones(1, 1, 2), None))
    linear_v.weight = torch.ones(2, 2)
    obj = SimpleNamespace(
        _dsa_index_share=False,
        _skip_dsa_topk=False,
        _dsa_global_layer_number=None,
        _dsa_source_layer=None,
        config=config,
        linear_qkv=Mock(return_value=qkv),
        q_rank=2,
        kv_lora_rank=2,
        qk_pos_emb_head_dim=2,
        q_layernorm=lambda value: value,
        mla_mm_split=True,
        linear_qk_nope=Mock(return_value=(q_nope, None)),
        linear_qk_rope=Mock(return_value=(q_rope, None)),
        num_attention_heads_per_partition=1,
        qk_head_dim=2,
        kv_layernorm=lambda value: value,
        linear_kv_nope=linear_kv_nope,
        linear_v=linear_v,
        v_head_dim=2,
        a2a_hooked_on_attention=False,
        use_flash_attn=False,
        q_head_dim=4,
        mla_fa_without_pad=False,
        shape_order='TND',
        num_query_groups_per_partition=1,
        mla_up_proj_tp_overlap=False,
        recompute_mla_up_proj=False,
        recompute_mla_up_proj_ckpt=None,
        dsa_indexer=mla.IdentityOp(),
        sequence_parallel=False,
        checkpoint_core_attention=False,
        training=False,
        core_attention=Mock(return_value=core_output),
        linear_proj=Mock(return_value=(projected, None)),
        attn_mask_type=mla.AttnMaskType.causal,
    )
    with (
        patch.object(mla, 'get_args', return_value=args),
        patch.object(mla, 'fp8_context_wrapper', return_value=lambda fn: fn),
        patch.object(mla, 'should_recompute_mla_up_proj', return_value=False),
        patch.object(mla.parallel_state, 'get_tensor_model_parallel_world_size', return_value=1),
    ):
        actual, bias = mla.CustomMLASelfAttention.forward(obj, hidden, None)
    assert actual is projected and bias is None
    query, key, value = obj.core_attention.call_args.args[:3]
    assert isinstance(query, list) and isinstance(key, list)
    assert query[0].shape == key[0].shape == value.shape == (1, 1, 1, 2)
    obj.linear_proj.assert_called_once()


@pytest.mark.parametrize(
    'query_list,key_list,return_softmax',
    [(False, False, False), (True, True, True)],
)
def test_checkpointed_attention_unpacks_optional_qk_and_softmax_outputs(query_list, key_list, return_softmax):
    """Author: gai0718; Date: 2026-12-09; Description: selective attention checkpoint; Remarks: CPU mock."""
    if query_list:
        query = [torch.ones(2, 1, 1, 2), torch.ones(2, 1, 1, 2)]
    else:
        query = torch.ones(2, 1, 1, 4)
    if key_list:
        key = [torch.ones(2, 1, 1, 2), torch.ones(2, 1, 1, 2)]
    else:
        key = torch.ones(2, 1, 1, 4)
    value = torch.ones(2, 1, 1, 2)
    attention_mask = torch.zeros(1, 1, 2, 2)
    expected = (
        (torch.ones(2, 1, 1, 2), torch.ones(1, 1, 2, 1), torch.ones(1, 1, 2, 1))
        if return_softmax
        else torch.ones(2, 1, 1, 2)
    )
    obj = SimpleNamespace(
        core_attention=Mock(return_value=expected),
        attn_mask_type=mla.AttnMaskType.causal,
    )
    with patch.object(mla.tensor_parallel, 'checkpoint', side_effect=lambda fn, _dist, *inputs: fn(*inputs)):
        actual = mla.CustomMLASelfAttention._checkpointed_attention_forward(
            obj,
            query,
            key,
            value,
            attention_mask,
            topk_indices=torch.zeros(1, 2, 1, dtype=torch.int32),
            attn_mask_type=None if not query_list else mla.AttnMaskType.causal,
            packed_seq_params='packed',
            return_softmax=return_softmax,
        )
    if return_softmax:
        for result, reference in zip(actual, expected):
            assert result is reference
    else:
        assert actual is expected
    obj.core_attention.assert_called_once()


def test_custom_mla_naive_forward_calculates_indexer_loss():
    """Author: gai0718; Date: 2026-12-09; Description: naive DSA indexer loss routing; Remarks: CPU mocks."""
    hidden = torch.ones(2, 1, 8)
    q_compressed = torch.ones(2, 1, 2)
    kv_compressed = torch.ones(2, 1, 2)
    k_pos = torch.ones(2, 1, 2)
    qkv = torch.cat([q_compressed, kv_compressed, k_pos], dim=-1)
    attention_output = torch.ones(2, 1, 2, 2, requires_grad=True)
    projected = torch.ones(2, 1, 8)
    topk_indices = torch.zeros(1, 2, 1, dtype=torch.int32)
    topk_score = torch.ones(1, 2, 1, requires_grad=True)
    sparse_mask = torch.zeros(1, 1, 2, 2)
    dsa_indexer = Mock(return_value=(topk_score, topk_indices, sparse_mask))
    config = SimpleNamespace(sequence_parallel=False, num_layers=1)
    args = SimpleNamespace(
        enable_mla_absorb=False,
        enable_dsa_indexer=True,
        mla_fa_divide_qk=False,
        mla_fa_padding=True,
        apply_rope_no_in_complex=False,
        context_parallel_size=2,
        context_parallel_algo='ulysses_cp_algo',
        kv_head_repeat_before_uly_alltoall=False,
        use_fused_lightning_indexer_loss=False,
        indexer_loss_coeff=0.5,
        mla_zero_memory=False,
        mla_swap_core_attn_out=False,
        reset_attention_mask=False,
    )
    obj = SimpleNamespace(
        _dsa_index_share=True,
        _skip_dsa_topk=False,
        _dsa_global_layer_number=1,
        _dsa_source_layer=1,
        config=config,
        linear_qkv=Mock(return_value=qkv),
        q_rank=2,
        kv_lora_rank=2,
        qk_pos_emb_head_dim=2,
        q_layernorm=lambda value: value,
        mla_scale_q_lora=None,
        mla_mm_split=False,
        linear_q_up_proj=Mock(return_value=(torch.ones(2, 1, 8), None)),
        num_attention_heads_per_partition=2,
        qk_head_dim=2,
        kv_layernorm=lambda value: value,
        mla_scale_kv_lora=None,
        linear_kv_up_proj=Mock(return_value=(torch.ones(2, 1, 8), None)),
        v_head_dim=2,
        a2a_hooked_on_attention=False,
        use_flash_attn=False,
        q_head_dim=4,
        mla_fa_without_pad=False,
        shape_order='TND',
        fa_padding_length=4,
        num_query_groups_per_partition=2,
        mla_up_proj_tp_overlap=False,
        recompute_mla_up_proj=False,
        recompute_mla_up_proj_ckpt=Mock(),
        dsa_indexer=dsa_indexer,
        sequence_parallel=True,
        checkpoint_core_attention=False,
        training=True,
        core_attention=Mock(return_value=attention_output),
        linear_proj=Mock(return_value=(projected, None)),
        attn_mask_type=mla.AttnMaskType.causal,
    )
    loss = torch.tensor(0.25, requires_grad=True)
    with (
        patch.object(mla, 'get_args', return_value=args),
        patch.object(mla, 'fp8_context_wrapper', return_value=lambda fn: fn),
        patch.object(mla, 'should_recompute_mla_up_proj', return_value=False),
        patch.object(mla.parallel_state, 'get_tensor_model_parallel_world_size', return_value=1),
        patch.object(mla.parallel_state, 'get_tensor_and_context_parallel_group', return_value='tp-cp'),
        patch.object(mla, 'get_attn_scores', return_value=torch.ones(1, 2, 2)),
        patch.object(mla, 'compute_dsa_indexer_loss', return_value=loss),
        patch.object(mla, 'gather_from_sequence_parallel_region', side_effect=lambda value, **_kwargs: value),
        patch.object(mla.mpu, 'get_context_parallel_group', return_value='cp'),
        patch.object(mla, 'get_dsa_index_share_holder', return_value='holder'),
        patch.object(mla, 'store_dsa_index_share_topk') as store,
        patch.object(mla.DSAIndexerLossLoggingHelper, 'save_loss_to_tracker') as save,
        patch.object(mla.DSAIndexerLossAutoScaler, 'apply', side_effect=lambda output, _loss: output),
    ):
        actual, bias = mla.CustomMLASelfAttention.forward(obj, hidden, None)
    assert actual is projected and bias is None
    dsa_indexer.assert_called_once()
    store.assert_called_once()
    save.assert_called_once()


@pytest.mark.parametrize('apply_rope_no_in_complex,shape_order', [(False, 'TND'), (True, 'BNSD')])
def test_custom_mla_flash_rotary_gqa_and_zero_memory_paths(apply_rope_no_in_complex, shape_order):
    """Author: gai0718; Date: 2026-12-09; Description: flash QK padding and zero-memory MLA; Remarks: CPU mocks."""
    hidden = torch.ones(2, 1, 8)
    q_compressed = torch.ones(2, 1, 2)
    kv_compressed = torch.ones(2, 1, 2)
    k_pos = torch.ones(2, 1, 2)
    qkv = torch.cat([q_compressed, kv_compressed, k_pos], dim=-1)
    attention_output = torch.ones(2, 1, 2, 6)
    projected = torch.ones(2, 1, 8, requires_grad=True)
    frequency = torch.ones(2, 1, 1)
    config = SimpleNamespace(sequence_parallel=False, num_layers=1)
    args = SimpleNamespace(
        enable_mla_absorb=False,
        enable_dsa_indexer=True,
        mla_fa_divide_qk=False,
        mla_fa_padding=True,
        apply_rope_no_in_complex=apply_rope_no_in_complex,
        context_parallel_size=2,
        context_parallel_algo='ulysses_cp_algo',
        kv_head_repeat_before_uly_alltoall=True,
        use_fused_lightning_indexer_loss=False,
        indexer_loss_coeff=0.0,
        mla_zero_memory=True,
        mla_swap_core_attn_out=True,
        reset_attention_mask=True,
    )
    obj = SimpleNamespace(
        _dsa_index_share=False,
        _skip_dsa_topk=False,
        _dsa_global_layer_number=1,
        _dsa_source_layer=1,
        config=config,
        linear_qkv=Mock(return_value=qkv),
        q_rank=2,
        kv_lora_rank=2,
        qk_pos_emb_head_dim=2,
        q_layernorm=lambda value: value,
        mla_scale_q_lora=None,
        mla_mm_split=False,
        linear_q_up_proj=Mock(return_value=(torch.ones(2, 1, 8), None)),
        num_attention_heads_per_partition=2,
        qk_head_dim=2,
        kv_layernorm=lambda value: value,
        mla_scale_kv_lora=None,
        linear_kv_up_proj=Mock(return_value=(torch.ones(2, 1, 8), None)),
        v_head_dim=2,
        a2a_hooked_on_attention=False,
        use_flash_attn=True,
        q_head_dim=4,
        mla_fa_without_pad=False,
        shape_order=shape_order,
        fa_padding_length=6,
        num_query_groups_per_partition=1,
        mla_up_proj_tp_overlap=False,
        recompute_mla_up_proj=False,
        recompute_mla_up_proj_ckpt=None,
        dsa_indexer=mla.IdentityOp(),
        sequence_parallel=False,
        checkpoint_core_attention=False,
        training=False,
        core_attention=Mock(return_value=attention_output),
        linear_proj=Mock(return_value=(projected, None)),
        attn_mask_type=mla.AttnMaskType.causal,
    )

    class Manager:
        ctx = SimpleNamespace()

        def checkpoint(self, fn, _distribute, value):
            return fn(value)

        def recompute(self, _grad):
            return None

    manager = Manager()
    manager.discard_output = Mock()
    recompute_hook = Mock()
    swap_manager = SimpleNamespace(async_swap_out=Mock())
    with (
        patch.object(mla, 'get_args', return_value=args),
        patch.object(mla, 'fp8_context_wrapper', return_value=lambda fn: fn),
        patch.object(mla, 'should_recompute_mla_up_proj', return_value=False),
        patch.object(mla.parallel_state, 'get_tensor_model_parallel_world_size', return_value=1),
        patch.object(mla, 'apply_rotary_pos_emb_bshd_in_complex', side_effect=lambda value, *_a, **_k: value),
        patch.object(mla, 'apply_rotary_pos_emb', side_effect=lambda value, *_a, **_k: value),
        patch.object(mla, 'CheckpointWithoutOutput', return_value=manager),
        patch.object(mla.TensorSwapManager, 'wait_all_swap_out') as wait_swap,
        patch.object(mla.TensorSwapManager, '__new__', return_value=swap_manager),
        patch.object(mla.torch.npu, 'current_stream', return_value='stream'),
        patch.object(mla, 'get_actual_seq_len', return_value='actual-length'),
        patch.object(mla, 'get_position_ids', return_value='positions'),
        patch.object(mla, 'recompute_mla', return_value=recompute_hook),
    ):
        actual, bias = mla.CustomMLASelfAttention.forward(obj, hidden, None, rotary_pos_emb=frequency)
    assert actual is projected and bias is None
    query, key, value = obj.core_attention.call_args.args[:3]
    if shape_order == 'TND':
        assert query.shape == (2, 1, 2, 6)
        assert key.shape == value.shape == (2, 1, 4, 6)
    else:
        assert query.shape == (2, 1, 2, 4)
        assert key.shape == (2, 1, 4, 4)
        assert value.shape == (2, 1, 4, 4)
    wait_swap.assert_called_once_with('mla_core_attn_out')
    swap_manager.async_swap_out.assert_called_once_with(wait_stream='stream')
    manager.discard_output.assert_called_once_with()


def test_dsa_index_share_uses_preferred_carrier_and_reuses_holder():
    """Author: gai0718; Date: 2026-12-09; Description: DSA share carrier selection; Remarks: CPU."""
    assert dsa_index_share._select_carrier((None, 'packed')) == 'packed'
    assert dsa_index_share._select_carrier([None, 'mask']) == 'mask'
    assert dsa_index_share._select_carrier('fallback') == 'fallback'

    carriers = [SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), SimpleNamespace()]
    assert (
        dsa_index_share.get_dsa_index_share_holder((None, carriers[0]), None, carriers[3])
        is carriers[0]._dsa_index_share_topk_holder
    )
    assert (
        dsa_index_share.get_dsa_index_share_holder(None, carriers[1], carriers[3])
        is carriers[1]._dsa_index_share_topk_holder
    )
    assert (
        dsa_index_share.get_dsa_index_share_holder(None, None, carriers[3], rotary_pos_emb=carriers[2])
        is carriers[2]._dsa_index_share_topk_holder
    )
    holder = dsa_index_share.get_dsa_index_share_holder(None, None, carriers[3])
    assert holder is carriers[3]._dsa_index_share_topk_holder
    assert dsa_index_share.get_dsa_index_share_holder(None, None, carriers[3]) is holder


def test_dsa_index_share_store_and_load_validate_layout():
    """Author: gai0718; Date: 2026-12-09; Description: DSA shared top-k lifecycle; Remarks: CPU."""
    holder = {}
    topk = torch.zeros(2, 3, 1, dtype=torch.int32)
    dsa_index_share.store_dsa_index_share_topk(
        holder,
        source_layer=1,
        topk_indices=topk,
        seq_len=3,
        batch_size=2,
    )
    assert holder[1] is topk
    actual = dsa_index_share.load_dsa_index_share_topk(
        holder,
        current_layer=2,
        source_layer=1,
        seq_len=3,
        batch_size=2,
    )
    assert actual is topk
    with pytest.raises(RuntimeError, match='source is unavailable'):
        dsa_index_share.load_dsa_index_share_topk(
            holder,
            current_layer=3,
            source_layer=2,
            seq_len=3,
            batch_size=2,
        )
    with pytest.raises(RuntimeError, match='shape mismatch while storing'):
        dsa_index_share.store_dsa_index_share_topk(
            holder,
            source_layer=1,
            topk_indices=torch.zeros(2, 4, 1),
            seq_len=3,
            batch_size=2,
        )
    holder[1] = torch.zeros(2, 4, 1)
    with pytest.raises(RuntimeError, match='shared top-k tensor shape mismatch'):
        dsa_index_share.load_dsa_index_share_topk(
            holder,
            current_layer=2,
            source_layer=1,
            seq_len=3,
            batch_size=2,
        )
