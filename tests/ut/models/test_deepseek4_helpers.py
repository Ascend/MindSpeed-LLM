# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
"""DeepSeek-V4 packed metadata, compression topology and rank helper contracts."""

from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from mindspeed_llm.tasks.models.transformer.deepseek4 import csa, compressor, csa_fb_overlap
from mindspeed_llm.tasks.models.transformer import dsa_indexer
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


@pytest.mark.parametrize(
    'cumulative,mtp_idx,expected_q,expected_max',
    [([0, 3, 8], 0, [0, 3, 8], 5), ([0, 3, 8], 1, [1, 4, 9], 5), ([0, 2, 7], 0, [0, 2, 7], 5)],
)
def test_per_layer_packed_sequence_metadata(cumulative, mtp_idx, expected_q, expected_max):
    """Author: gai0718; Date: 2026-10-29; Description: packed MTP cu-seqlens selection; Remarks: CPU."""
    base = torch.tensor(cumulative)
    packed = SimpleNamespace(
        cu_seqlens_q=torch.stack([base, base + 1]),
        cu_seqlens_kv=torch.stack([base, base + 2]),
        max_seqlen_q=0,
        max_seqlen_kv=0,
    )
    assert csa._select_per_layer_cu_seqlens(packed, mtp_idx) is packed
    assert packed.cu_seqlens_q.tolist() == expected_q
    assert packed.max_seqlen_q == expected_max and packed.max_seqlen_kv == expected_max
    one_dimensional = SimpleNamespace(cu_seqlens_kv=base, cu_seqlens_q=base)
    assert csa._select_per_layer_cu_seqlens(one_dimensional, 0) is one_dimensional


@pytest.mark.parametrize("rank,expected", test_config["test_rank_offset_reuses_gathered_lengths"])
def test_rank_offset_reuses_gathered_lengths(rank, expected):
    """Author: gai0718; Date: 2026-10-29; Description: CP prefix offsets; Remarks: CPU mocked ranks."""
    with (
        patch.object(csa.parallel_state, 'get_context_parallel_world_size', return_value=3),
        patch.object(csa.parallel_state, 'get_context_parallel_rank', return_value=rank),
        patch.object(csa.torch.distributed, 'all_gather_into_tensor', side_effect=AssertionError('reuse expected')),
    ):
        assert csa._get_rank_offset(5, torch.tensor([7, 5, 3])) == expected
    with patch.object(csa.parallel_state, 'get_context_parallel_world_size', return_value=1):
        assert csa._get_rank_offset(5) == 0


def test_rank_offset_collects_rank_lengths_when_not_prefetched():
    """Author: gai0718; Date: 2026-12-09; Description: CP offset collective path; Remarks: mocked all-gather."""
    lengths = torch.tensor([7, 5, 3])

    def all_gather(output, _local, group):
        assert group == 'cp'
        output.copy_(lengths)

    with (
        patch.object(csa.parallel_state, 'get_context_parallel_world_size', return_value=3),
        patch.object(csa.parallel_state, 'get_context_parallel_rank', return_value=2),
        patch.object(csa.parallel_state, 'get_context_parallel_group', return_value='cp'),
        patch.object(csa.torch.distributed, 'all_gather_into_tensor', side_effect=all_gather),
    ):
        assert csa._get_rank_offset(5) == 12


@pytest.mark.parametrize('transformer_engine', [False, True])
def test_deepseek4_submodule_factory_selects_linear_implementation(transformer_engine):
    """Author: gai0718; Date: 2026-12-09; Description: CSA submodule selection; Remarks: CPU."""
    args = SimpleNamespace(transformer_impl='transformer_engine' if transformer_engine else 'local')
    with (
        patch.object(csa, 'get_args', return_value=args),
        patch.object(csa, 'get_dsa_indexer_spec', return_value='indexer'),
        patch.object(csa, 'get_compressor_spec', return_value='compressor'),
    ):
        modules = csa.get_deepseek4_self_attn_submodules(True, True, True, True)
    expected = csa.TEColumnParallelLinear if transformer_engine else csa.ColumnParallelLinear
    assert modules.linear_o_down_proj is expected
    assert modules.q_layernorm is csa.PTNorm
    assert modules.dsa_indexer == 'indexer' and modules.compressor == 'compressor'


@pytest.mark.parametrize(
    'ratio,expected',
    [
        (1, csa.LayerCompressMode.NO_COMPRESS),
        (2, csa.LayerCompressMode.COMPRESSOR_ONLY),
        (4, csa.LayerCompressMode.INDEXER),
    ],
)
def test_per_layer_compression_modes(ratio, expected):
    """Author: gai0718; Date: 2026-10-29; Description: per-layer compression construction; Remarks: mocked TP modules."""
    args = SimpleNamespace(
        qk_head_dim=4,
        qk_pos_emb_head_dim=2,
        q_lora_rank=2,
        o_lora_rank=2,
        sliding_window_size=4,
        o_groups=1,
        hidden_size=4,
        num_attention_heads=2,
        use_sparse_flash_attn=False,
        rope_scaling_original_max_position_embeddings=8,
        original_seq_len=8,
        compress_ratios=[ratio],
        compress_rope_theta=100000.0,
        rope_theta=10000.0,
        rope_factor=1.0,
        beta_fast=32.0,
        beta_slow=1.0,
        context_parallel_size=1,
        context_parallel_algo=None,
        reset_attention_mask=False,
    )
    config = SimpleNamespace(
        hidden_size=4,
        init_method=None,
        output_layer_init_method=None,
        add_bias_linear=False,
        add_qkv_bias=False,
        layernorm_epsilon=1e-6,
    )
    with (
        patch.object(csa, 'get_args', return_value=args),
        patch.object(csa.parallel_state, 'get_tensor_model_parallel_world_size', return_value=1),
        patch.object(csa, 'get_transformer_layer_offset', return_value=0),
        patch.object(csa, 'build_module', side_effect=lambda *a, **k: Mock()) as build,
    ):
        obj = csa.DeepSeek4SelfAttention(config, csa.DeepSeek4SelfAttentionSubmodules(), 1)
    assert obj.mode is expected
    assert obj.compress_ratio == ratio
    assert (obj.indexer is not None) == (ratio == 4)
    assert hasattr(obj, 'compressor') == (ratio > 1)
    assert obj.rope_theta == (100000.0 if ratio > 1 else 10000.0)
    assert obj.attn_sink.shape == (2,) and obj.attn_sink.count_nonzero() == 0
    assert build.call_count == 7 + (ratio > 1) + (ratio == 4)


def test_compressor_overlap_windows_follow_batch_and_tnd_order():
    """Author: gai0718; Date: 2026-10-29; Description: overlap window layout; Remarks: CPU."""
    obj = object.__new__(compressor.Compressor)
    obj.compress_ratio, obj.head_dim = 2, 2
    tensor = torch.arange(2 * 3 * 2 * 4).reshape(2, 3, 2, 4)
    actual = obj.overlap_transform(tensor, -1)
    assert actual.shape == (2, 3, 4, 2)
    torch.testing.assert_close(actual[:, :, 2:], tensor[..., 2:].reshape(2, 3, 2, 2))
    assert (actual[:, 0, :2] == -1).all()
    torch.testing.assert_close(actual[:, 1:, :2], tensor[:, :-1, :, :2])

    packed = tensor.permute(1, 0, 2, 3).contiguous()
    actual_tnd = obj.overlap_transform_tnd(packed, -1)
    assert actual_tnd.shape == (3, 4, 2, 2)
    torch.testing.assert_close(actual_tnd[:, 2:], packed[..., 2:])
    assert (actual_tnd[0, :2] == -1).all()
    torch.testing.assert_close(actual_tnd[1:, :2], packed[:-1, :, :, :2])


@pytest.mark.parametrize('size,rank,expected', [(1, 0, [1, 2, 3, 4]), (2, 0, [1, 2]), (2, 1, [3, 4])])
def test_rank_local_compression_indices_are_one_based(size, rank, expected):
    """Author: gai0718; Date: 2026-10-29; Description: compression TP shard indices; Remarks: CPU."""
    with (
        patch.object(dsa_indexer.parallel_state, 'get_context_parallel_world_size', return_value=1),
        patch.object(dsa_indexer.parallel_state, 'get_tensor_model_parallel_world_size', return_value=size),
        patch.object(dsa_indexer.parallel_state, 'get_tensor_model_parallel_rank', return_value=rank),
    ):
        actual = dsa_indexer.DSAIndexer.get_compress_idxs_on_this_rank(4, 'cpu')
    assert actual.flatten().tolist() == expected
    aligned = dsa_indexer.DSAIndexer._align_compress_idxs(actual, len(expected) + 1, 8, 'cpu')
    assert aligned.flatten().tolist() == expected + [expected[-1] + 1]
    assert dsa_indexer.DSAIndexer._align_compress_idxs(actual, 1, 2, 'cpu').shape == (1, 1)


@pytest.mark.parametrize('ratio', [2, 4])
def test_compressor_tnd_prefill_whole_windows_and_overlap(ratio, monkeypatch):
    """Author: gai0718; Date: 2026-10-29; Description: compressor TND whole windows; Remarks: CPU."""
    obj = object.__new__(compressor.Compressor)
    torch.nn.Module.__init__(obj)  # pylint: disable=unnecessary-dunder-call
    obj.compress_ratio, obj.head_dim, obj.rope_head_dim = ratio, 2, 2
    obj.overlap, obj.rotate = ratio == 4, False
    coff = 1 + obj.overlap
    obj.ape = torch.zeros(ratio, coff * obj.head_dim)
    obj.wkv = torch.nn.Linear(2, coff * 2, bias=False)
    obj.wgate = torch.nn.Linear(2, coff * 2, bias=False)
    with torch.no_grad():
        obj.wkv.weight.copy_(torch.arange(coff * 2 * 2).reshape(coff * 2, 2).float() / 10)
        obj.wgate.weight.zero_()
    obj.norm = lambda x: x
    monkeypatch.setattr(compressor, 'apply_rotary_emb_tnd', lambda x, f: x)
    x = torch.arange(10, dtype=torch.float32).reshape(5, 1, 2) / 5
    params = SimpleNamespace(cu_seqlens_kv=torch.tensor([0, 1, 5]))
    actual = obj._forward_tnd(x, 0, torch.ones(5, 1, dtype=torch.complex64), params)
    assert actual.shape == (4 // ratio, 1, 2)
    projected = torch.nn.functional.linear(x[1:5], obj.wkv.weight)[..., -2:]
    expected = projected.reshape(4 // ratio, ratio, 1, 2).mean(1)
    torch.testing.assert_close(actual, expected)
    assert (
        obj._forward_tnd(
            x[:1], 0, torch.ones(1, 1, dtype=torch.complex64), SimpleNamespace(cu_seqlens_kv=torch.tensor([0, 1]))
        )
        is None
    )
    with pytest.raises(AssertionError, match='start_pos'):
        obj._forward_tnd(x, 1, torch.ones(5, 1, dtype=torch.complex64), params)


def test_csa_eager_sparse_attention_matches_sink_augmented_softmax():
    """Author: gai0718; Date: 2026-10-29; Description: causal topk sink attention; Remarks: CPU."""
    query = torch.tensor([[[[1.0, 0.0]]], [[[0.0, 1.0]]]])
    kv = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]])
    sinks = torch.tensor([0.25])
    topk = torch.tensor([[[0, 9]], [[-1, 1]]])
    actual = csa.DeepSeek4SelfAttention.eager_sparse_attn(query, kv, sinks, topk, 0.5)
    logits = query.permute(1, 2, 0, 3) @ kv.permute(1, 0, 2).unsqueeze(1).transpose(-1, -2) * 0.5
    expected_rows = []
    for row, valid in enumerate(([0], [1])):
        selected = logits[0, 0, row, valid]
        probs = torch.softmax(torch.cat([selected, sinks]), dim=-1)[:-1]
        expected_rows.append((probs[:, None] * kv[valid, 0]).sum(0))
    expected = torch.stack(expected_rows).view(2, 1, 1, 2)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('offset', [0, 2])
def test_compressed_indexer_scores_apply_offset_causal_and_topk(offset):
    """Author: gai0718; Date: 2026-10-29; Description: compressed sparse indexer scores; Remarks: CPU."""
    x = torch.zeros(3, 1, 2)
    q = torch.tensor([[[[1.0, 0.0]]], [[[0.0, 1.0]]], [[[1.0, 1.0]]]])
    k = torch.tensor([[[[1.0, 0.0]]], [[[0.0, 1.0]]], [[[1.0, 1.0]]]])
    weights = torch.ones(3, 1, 1)
    args = SimpleNamespace(use_fused_lightning_indexer=False, indexer_qk_quant_scheme=None)
    with (
        patch.object(dsa_indexer, 'get_args', return_value=args),
        patch.object(
            dsa_indexer.DSAIndexer, 'get_compress_idxs_on_this_rank', return_value=torch.arange(1, 4)[:, None]
        ),
    ):
        indices, scores = dsa_indexer.DSAIndexer.forward_with_scores_compress(
            x, q, k, weights, None, None, 0, 2, offset=offset, compress_ratio=1
        )
    assert indices.shape == scores.shape == (1, 3, 2)
    assert indices[0, 0, 0].item() == offset
    assert (indices[0, 0, 1:] == -1).all()
    assert indices[0, 1, 0].item() == offset + 1
    assert indices[0, 2, 0].item() == offset + 2
    torch.testing.assert_close(scores[0, :, 0], torch.tensor([1.0, 1.0, 2.0]))
    torch.testing.assert_close(scores[0, 1:, 1], torch.tensor([0.0, 1.0]))


@pytest.mark.parametrize('topk', [1, 3])
def test_plain_sparse_indexer_masks_future_positions(topk):
    """Author: gai0718; Date: 2026-10-29; Description: sparse indexer causal masking; Remarks: CPU."""
    x = torch.zeros(3, 1, 2)
    q = torch.tensor([[[[1.0, 0.0]]], [[[0.0, 1.0]]], [[[1.0, 1.0]]]])
    k = torch.tensor([[[[1.0, 0.0]]], [[[0.0, 1.0]]], [[[1.0, 1.0]]]])
    args = SimpleNamespace(use_fused_lightning_indexer=False, context_parallel_size=1, context_parallel_algo=None)
    with patch.object(dsa_indexer, 'get_args', return_value=args):
        indices, scores = dsa_indexer.DSAIndexer.forward_with_scores(x, q, k, torch.ones(3, 1, 1), None, None, 0, topk)
    assert indices.shape == scores.shape == (1, 3, topk)
    assert indices[0, 0, 0] == 0
    assert (indices[0, 0, 1:] == -1).all()
    assert (indices[0, 1] <= 1).all()


def test_csa_compression_and_window_indices_cover_prefix_and_decode_paths():
    """Author: gai0718; Date: 2026-10-30; Description: CSA local/compressed index layouts; Remarks: CPU."""
    with (
        patch.object(torch.npu, 'current_device', return_value=torch.device('cpu')),
        patch.object(csa, 'permute_cp_shard', side_effect=lambda values, reorder: values),
    ):
        compressed = csa.DeepSeek4SelfAttention.get_compress_topk_idxs(2, 2, 4, 0, 5, False)
        cp_compressed = csa.DeepSeek4SelfAttention.get_compress_topk_idxs(2, 1, 4, 0, 5, True)
        prefix = csa.DeepSeek4SelfAttention.get_compress_topk_idxs(2, 2, 4, 4, 5, False)
        window = csa.DeepSeek4SelfAttention.get_window_topk_idxs(3, 1, 4, 0, False)
        partial_window = csa.DeepSeek4SelfAttention.get_window_topk_idxs(3, 1, 4, 1, False)
        decode_window = csa.DeepSeek4SelfAttention.get_window_topk_idxs(3, 1, 4, 4, False)

    assert compressed.shape == (2, 4, 2)
    assert compressed[0].tolist() == [[-1, -1], [5, -1], [5, -1], [5, 6]]
    torch.testing.assert_close(cp_compressed[0], compressed[0])
    assert prefix.tolist() == [[[5, 6]], [[5, 6]]]
    assert window[0].tolist() == [[0, -1, -1], [0, 1, -1], [0, 1, 2], [1, 2, 3]]
    assert partial_window.tolist() == [[[0, 1, -1]]]
    assert decode_window.tolist() == [[[0, 1, 2]]]


def test_empty_rank_autograd_anchors_propagate_zero_or_collective_gradients():
    """Author: gai0718; Date: 2026-10-30; Description: empty-rank backward contracts; Remarks: CPU mocks."""
    source = torch.ones(2, requires_grad=True)
    parameter = torch.full((2,), 3.0, requires_grad=True)
    anchor = csa._ZeroGradientAnchor.apply(source, parameter)
    anchor.backward()
    torch.testing.assert_close(source.grad, torch.zeros_like(source))
    torch.testing.assert_close(parameter.grad, torch.zeros_like(parameter))

    loss_anchor = torch.tensor(2.0, requires_grad=True)
    with patch.object(csa, 'gather_tnd_local_num') as gather:
        output = csa._EmptyIndexerLossCommunicationAnchor.apply(loss_anchor, 7)
        output.backward()
    gather.assert_called_once_with(7)
    torch.testing.assert_close(loss_anchor.grad, torch.ones_like(loss_anchor))


def test_empty_indexer_placeholder_keeps_parameter_paths_attached():
    """Author: gai0718; Date: 2026-10-30; Description: empty-rank indexer outputs; Remarks: CPU."""
    source = torch.ones(2, requires_grad=True)
    parameter = torch.ones(3, requires_grad=True)
    mask = torch.ones(1, 2, dtype=torch.bool)
    obj = SimpleNamespace(indexer=SimpleNamespace(parameters=lambda: [parameter]))
    args = SimpleNamespace(use_fused_lightning_indexer_loss=False)
    with patch.object(csa, 'get_args', return_value=args):
        placeholder, anchor, actual_mask = csa.DeepSeek4SelfAttention._empty_indexer_outputs(obj, source, mask)
    assert placeholder.dtype == torch.int32
    assert actual_mask is mask
    assert anchor.item() == 0
    anchor.backward()
    torch.testing.assert_close(source.grad, torch.zeros_like(source))
    torch.testing.assert_close(parameter.grad, torch.zeros_like(parameter))


@pytest.mark.parametrize(
    ('enabled', 'mtp', 'training', 'grad_enabled', 'expected'),
    [
        (True, False, True, True, True),
        (True, True, True, True, False),
        (True, False, False, True, False),
        (True, False, True, False, False),
        (False, False, True, True, False),
    ],
)
def test_csa_recompute_respects_mtp_training_and_grad_state(enabled, mtp, training, grad_enabled, expected):
    """Author: gai0718; Date: 2026-10-30; Description: CSA recompute eligibility; Remarks: CPU."""
    obj = SimpleNamespace(is_mtp_attention=mtp, training=training)
    grad_context = torch.enable_grad() if grad_enabled else torch.no_grad()
    with grad_context:
        assert csa.DeepSeek4SelfAttention._should_recompute(obj, enabled) is expected


def test_csa_q_norm_fallback_and_projection_helpers():
    """Author: gai0718; Date: 2026-10-30; Description: q RMS normalization and linear projections; Remarks: CPU."""
    config = SimpleNamespace(layernorm_epsilon=1e-5)
    q = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
    args = SimpleNamespace(use_fused_rmsnorm=False)
    obj = SimpleNamespace(
        config=config,
        rope_head_dim=2,
        n_local_heads=2,
        _linear_q_up_proj_output=lambda x: x.repeat(1, 1, 4),
        linear_o_up_proj=lambda x: (x + 1, None),
    )
    obj._q_norm = lambda value: csa.DeepSeek4SelfAttention._q_norm(obj, value)
    obj._q_norm_with_rope = lambda value, freqs: csa.DeepSeek4SelfAttention._q_norm_with_rope(obj, value, freqs)
    with (
        patch.object(csa, 'get_args', return_value=args),
        patch.object(csa, 'apply_rotary_emb', side_effect=lambda value, freqs: value + freqs),
    ):
        normalized = csa.DeepSeek4SelfAttention._q_norm(obj, q)
        q_with_rope = csa.DeepSeek4SelfAttention._q_norm_with_rope(obj, q, torch.ones(1, 1, 2))
        q_up = csa.DeepSeek4SelfAttention._q_up_norm_with_rope(obj, q, torch.ones(1, 1, 2))
        projected = csa.DeepSeek4SelfAttention._linear_o_up_proj_output(obj, q)
    expected = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + config.layernorm_epsilon)
    torch.testing.assert_close(normalized, expected)
    assert q_with_rope.shape == q.shape
    assert q_up.shape == (1, 1, 2, 8)
    torch.testing.assert_close(projected, q + 1)


def test_csa_fused_q_norm_freqs_and_output_projection_helpers():
    """Author: gai0718; Date: 2026-12-09; Description: fused norm, frequency offsets and output projection; Remarks: mocks."""
    q = torch.ones(2, 1, 4)
    obj = SimpleNamespace(
        config=SimpleNamespace(layernorm_epsilon=1e-5),
        freqs_cis=torch.arange(12).reshape(12, 1, 1),
        tnd_continuous_shard=True,
        n_groups=2,
        world_size=1,
        n_heads=2,
        rope_head_dim=1,
        linear_o_up_proj=Mock(side_effect=lambda value: (value, torch.ones(4))),
        _linear_o_down_proj=Mock(side_effect=lambda value: value.flatten(2)),
        _o_down_proj_output=Mock(side_effect=lambda value, _freqs: value.flatten(2)),
        _linear_o_up_proj_output=Mock(side_effect=lambda value: value + 1),
    )
    args = SimpleNamespace(use_fused_rmsnorm=True)
    with (
        patch.object(csa, 'get_args', return_value=args),
        patch.object(csa.torch_npu, 'npu_rms_norm', side_effect=lambda value, **_kwargs: (value, None)),
        patch.object(csa.parallel_state, 'get_tensor_model_parallel_rank', return_value=1),
        patch.object(csa.parallel_state, 'get_tensor_model_parallel_world_size', return_value=2),
        patch.object(csa.parallel_state, 'get_context_parallel_rank', return_value=2),
        patch.object(csa, 'apply_rotary_emb', side_effect=lambda value, *_args: value),
    ):
        assert torch.equal(csa.DeepSeek4SelfAttention._q_norm(obj, q), q)
        assert csa.DeepSeek4SelfAttention.get_freqs_cis(obj, 1, 2).shape[0] == 2
        assert csa.DeepSeek4SelfAttention.get_freqs_cis(obj, 1, 2, get_global=True).shape[0] == 4
        down = csa.DeepSeek4SelfAttention._o_down_proj_output(obj, torch.ones(2, 1, 2, 2), None)
        projected = csa.DeepSeek4SelfAttention._o_down_up_proj_output(obj, torch.ones(2, 1, 2, 2), None)
    assert down.shape == (2, 1, 4)
    assert projected.shape == (2, 1, 4)


def test_csa_grouped_output_linearization_supports_lora_adapters():
    """Author: gai0718; Date: 2026-12-09; Description: grouped O projection and LoRA delta; Remarks: CPU."""
    weight = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    linear = SimpleNamespace(
        weight=weight,
        lora_A={'default': SimpleNamespace(weight=torch.ones(2, 4))},
        lora_B={'default': SimpleNamespace(weight=torch.ones(2, 2))},
        scaling={'default': 0.5},
        active_adapters=None,
        active_adapter='default',
    )
    obj = SimpleNamespace(head_dim=2, n_groups=1, o_lora_rank=2, n_heads=2, n_local_groups=1, linear_o_down_proj=linear)
    grouped = torch.ones(2, 1, 1, 4)
    actual = csa.DeepSeek4SelfAttention._linear_o_down_proj(obj, grouped)
    assert actual.shape == (2, 1, 1, 2)
    linear.disable_adapters = True
    base_output = csa.DeepSeek4SelfAttention._linear_o_down_proj(obj, grouped)
    assert not torch.equal(base_output, actual)


@pytest.mark.parametrize('kvallgather,packed', [(False, False), (True, True)])
def test_csa_sparse_attention_dispatches_flash_kernels(kvallgather, packed):
    """Author: gai0718; Date: 2026-12-09; Description: sparse flash attention dispatch; Remarks: mocked kernels."""
    query = torch.ones(2, 1, 1, 2)
    output = torch.full_like(query, 3)
    packed_params = SimpleNamespace(cu_seqlens_q='q', cu_seqlens_kv='kv') if packed else None
    obj = SimpleNamespace(use_sparse_flash_attn=True, kv_allgather=kvallgather)
    target = 'fused_sparse_attn_shared_kv_kvallgather' if kvallgather else 'npu_sparse_flash_mla'
    with patch.object(csa, target, return_value=output):
        actual = csa.DeepSeek4SelfAttention.sparse_attention(
            obj, query, query, query, torch.zeros(1, 2, 1), torch.zeros(1), 0.5, 1, 2, packed_params
        )
    assert actual is output


@pytest.mark.parametrize('kvallgather,packed', [(False, False), (True, True)])
def test_csa_sparse_attention_with_indexer_loss_dispatches_layout(kvallgather, packed):
    """Author: gai0718; Date: 2026-12-09; Description: fused sparse MLA loss dispatch; Remarks: mocked kernels."""
    query = torch.ones(2, 1, 1, 2)
    output = torch.full_like(query, 4)
    packed_params = (
        SimpleNamespace(
            cu_seqlens_q=torch.tensor([0, 2]),
            cu_seqlens_kv=torch.tensor([0, 2]),
        )
        if packed
        else None
    )
    obj = SimpleNamespace(
        kv_allgather=kvallgather,
        indexer_loss_tracker=Mock(),
    )
    args = SimpleNamespace(indexer_loss_coeff=0.1)
    target = (
        'fused_sparse_flash_mla_with_indexer_loss_kvallgather'
        if kvallgather
        else 'npu_sparse_flash_mla_with_indexer_loss'
    )
    with (
        patch.object(csa, 'get_args', return_value=args),
        patch.object(csa, 'get_cmp_cu_seqlens', return_value=(torch.tensor([0, 2]), 2)),
        patch.object(csa, target, return_value=output) as kernel,
    ):
        actual = csa.DeepSeek4SelfAttention.sparse_attention_with_indexer_loss(
            obj,
            query,
            query,
            query if packed else None,
            torch.zeros(1, 2, 1),
            torch.zeros(1),
            0.5,
            2,
            2,
            query,
            query,
            query,
            packed_params,
        )
    assert actual is output
    assert kernel.call_args.kwargs['layout_q'] == ('TND' if packed else 'BSND')


def test_csa_indexer_loss_tracker_and_empty_rank_finalization():
    """Author: gai0718; Date: 2026-12-09; Description: indexer loss averaging and empty rank hooks; Remarks: CPU mocks."""
    obj = SimpleNamespace(
        kv_allgather=True,
        _current_layout='BSND',
        layer_number=2,
        config=SimpleNamespace(num_layers=3),
        training=True,
    )
    args = SimpleNamespace(indexer_loss_coeff=0.2, use_fused_lightning_indexer_loss=True)
    packed = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 4]))
    kv = torch.ones(4, 1, 2)
    with (
        patch.object(csa, 'get_args', return_value=args),
        patch.object(csa.parallel_state, 'get_tensor_and_context_parallel_group', return_value='tp-cp'),
        patch.object(csa.DSAIndexerLossLoggingHelper, 'save_loss_to_tracker') as save,
        patch.object(
            csa._EmptyIndexerLossCommunicationAnchor, 'apply', side_effect=lambda value, _num: value
        ) as anchor,
    ):
        csa.DeepSeek4SelfAttention.indexer_loss_tracker(obj, torch.tensor(4.0))
        actual = csa.DeepSeek4SelfAttention._finalize_empty_rank_paths(
            obj, kv, kv, kv.new_zeros(()), kv.new_zeros(()), packed
        )
    torch.testing.assert_close(actual, kv)
    assert save.call_count == 2
    torch.testing.assert_close(save.call_args_list[0].args[0], torch.tensor(2.0))
    assert anchor.call_count == 1
    assert anchor.call_args.args[1] == 4
    torch.testing.assert_close(anchor.call_args.args[0], kv)


def test_csa_mtp_constructor_q_norm_gate_and_checkpoint_cleanup():
    """Author: gai0718; Date: 2026-12-09; Description: MTP attention and checkpoint lifecycle; Remarks: CPU mocks."""
    obj = object.__new__(csa.DeepSeek4MTPSelfAttention)
    torch.nn.Module.__init__(obj)  # pylint: disable=unnecessary-dunder-call
    with patch.object(csa.DeepSeek4SelfAttention, '__init__', return_value=None):
        csa.DeepSeek4MTPSelfAttention.__init__(  # pylint: disable=unnecessary-dunder-call
            obj,
            SimpleNamespace(),
            csa.DeepSeek4SelfAttentionSubmodules(),
            1,
        )
    assert obj.indexer is None and obj.compressor is None
    assert obj.mode is csa.LayerCompressMode.NO_COMPRESS and obj.compress_ratio == 1
    assert obj.is_mtp_attention is True

    helper = SimpleNamespace(is_mtp_attention=False, training=True)
    args = SimpleNamespace(use_fused_rmsnorm=False, recompute_norm=True)
    with (
        patch.object(csa, 'get_args', return_value=args),
        patch.object(csa, 'should_recompute_norm', return_value=True),
    ):
        assert csa.DeepSeek4SelfAttention._should_recompute_q_norm(helper) is True
        assert (
            csa.DeepSeek4SelfAttention._should_recompute_q_norm(SimpleNamespace(is_mtp_attention=True, training=True))
            is False
        )

    checkpoint = SimpleNamespace(outputs=[torch.ones(2)])
    csa.DeepSeek4SelfAttention._discard_checkpoint_output(checkpoint)
    assert checkpoint.outputs[0].untyped_storage().size() == 0
    pre, sparse = Mock(), Mock()
    pre.outputs = []
    sparse.outputs = []
    owner = SimpleNamespace(
        csa_intermediate_outputs_discarded=False,
        csa_q_norm_checkpoint=pre,
        csa_sparse_attention_checkpoint=sparse,
    )
    owner._discard_checkpoint_output = csa.DeepSeek4SelfAttention._discard_checkpoint_output
    csa.DeepSeek4SelfAttention.discard_csa_attention_intermediate_outputs(owner)
    assert owner.csa_intermediate_outputs_discarded is True
    pre.discard_output_and_register_recompute.assert_not_called()
    sparse.discard_output_and_register_recompute.assert_not_called()

    owner = SimpleNamespace(
        csa_q_norm_checkpoint=Mock(),
        csa_sparse_attention_checkpoint=Mock(),
        csa_o_up_checkpoint=Mock(),
        csa_intermediate_outputs_discarded=True,
    )
    hook = torch.ones(2)
    csa.DeepSeek4SelfAttention.discard_csa_attention_output(owner, hook)
    for name in ('csa_q_norm_checkpoint', 'csa_sparse_attention_checkpoint', 'csa_o_up_checkpoint'):
        assert getattr(owner, name) is None
    assert owner.csa_intermediate_outputs_discarded is False


@pytest.mark.parametrize('fused_loss', [False, True])
def test_csa_indexer_forward_covers_scores_compression_and_fusion(fused_loss):
    """Author: gai0718; Date: 2026-12-09; Description: compressed/indexer CSA forward; Remarks: CPU mocks."""
    hidden = torch.ones(2, 1, 4)
    q_compressed = torch.full((2, 1, 2), 2.0)
    kv_compressed = torch.full((2, 1, 2), 3.0)
    q = torch.ones(2, 1, 1, 2)
    topk = torch.zeros(1, 2, 1, dtype=torch.int32)
    score = torch.ones(1, 2, 1)
    mask = torch.zeros(1, 1, 2, 2)
    attention_output = torch.full(q.shape, 4.0)
    indexer = Mock()
    indexer.index_topk = 1
    indexer.compress_ratio = 2
    indexer.forward_with_index_compress.return_value = (q, q, torch.ones(2, 1, 1), hidden)
    indexer.all_gather_qk_weight_kvallgather.return_value = (q, q, torch.ones(2, 1, 1))
    indexer.forward_with_scores_compress.return_value = (topk, score)
    indexer.post_process_index.return_value = (topk, score)
    indexer.generate_sparse_mask_compress.return_value = mask
    indexer.forward_with_index_compress.side_effect = lambda *args, **kwargs: (
        q,
        q,
        torch.ones(2, 1, 1),
        hidden,
    )
    args = SimpleNamespace(
        mtp_num_layers=0,
        indexer_loss_coeff=0.1 if fused_loss else 0.0,
        use_fused_lightning_indexer_loss=fused_loss,
    )
    config = SimpleNamespace(sequence_parallel=False, num_layers=1)
    obj = SimpleNamespace(
        mode=csa.LayerCompressMode.INDEXER,
        config=config,
        linear_q=Mock(return_value=q_compressed),
        linear_kv=Mock(return_value=kv_compressed),
        _should_recompute=Mock(return_value=False),
        _should_recompute_q_norm=Mock(return_value=False),
        q_layernorm=lambda value: value,
        get_freqs_cis=lambda start, local_seq_len, get_global=False: torch.ones(local_seq_len, 1, 1),
        _linear_q_up_proj_output=lambda _value: q,
        _q_norm_with_rope=lambda query, _freqs: query,
        kv_layernorm=lambda value: value,
        rope_head_dim=1,
        kv_allgather=False,
        tnd_continuous_shard=False,
        indexer=indexer,
        compressor=Mock(return_value=kv_compressed),
        compress_ratio=2,
        recompute_csa_attention=False,
        sparse_attention=Mock(return_value=attention_output),
        sparse_attention_with_indexer_loss=Mock(return_value=attention_output),
        attn_sink=torch.zeros(1),
        softmax_scale=0.5,
        n_local_heads=1,
        training=True,
        use_sparse_flash_attn=True,
        _o_down_proj_output=lambda value, _freqs: value.flatten(2),
        linear_o_up_proj=lambda value: (torch.ones(2, 1, 4), None),
        is_mtp_attention=False,
    )
    with (
        patch.object(csa, 'get_args', return_value=args),
        patch.object(csa.parallel_state, 'get_tensor_model_parallel_world_size', return_value=1),
        patch.object(csa.parallel_state, 'get_context_parallel_world_size', return_value=1),
        patch.object(csa, 'apply_rotary_emb', side_effect=lambda value, *_args: value),
    ):
        if fused_loss:
            with patch.object(csa.DeepSeek4SelfAttention, 'indexer_loss_tracker', create=True):
                output, bias = csa.DeepSeek4SelfAttention.forward(
                    obj, hidden, None, rotary_pos_emb=(torch.ones(2, 1, 1),) * 2
                )
        else:
            output, bias = csa.DeepSeek4SelfAttention.forward(
                obj, hidden, None, rotary_pos_emb=(torch.ones(2, 1, 1),) * 2
            )
    assert output.shape == hidden.shape and bias is None
    (obj.sparse_attention_with_indexer_loss if fused_loss else obj.sparse_attention).assert_called_once()


def test_csa_uncompressed_forward_runs_qkv_attention_and_output_projection():
    """Author: gai0718; Date: 2026-10-30; Description: CSA single-rank uncompressed forward; Remarks: CPU mocks."""
    hidden = torch.ones(2, 1, 4)
    q_compressed = torch.full((2, 1, 3), 2.0)
    kv_compressed = torch.full((2, 1, 2), 3.0)
    q_up = torch.arange(8, dtype=torch.float32).reshape(2, 1, 4)
    freqs = torch.ones(2, 1, 1)
    attention_output = torch.full((2, 1, 2, 2), 4.0)
    args = SimpleNamespace(
        mtp_num_layers=0,
        indexer_loss_coeff=0.0,
        use_fused_lightning_indexer_loss=False,
    )
    config = SimpleNamespace(sequence_parallel=False, num_layers=1)
    obj = SimpleNamespace(
        mode=csa.LayerCompressMode.NO_COMPRESS,
        config=config,
        linear_q=Mock(return_value=q_compressed),
        linear_kv=Mock(return_value=kv_compressed),
        _should_recompute=Mock(return_value=False),
        _should_recompute_q_norm=Mock(return_value=False),
        q_layernorm=lambda value: value,
        get_freqs_cis=lambda start, local_seq_len, get_global=False: freqs,
        _linear_q_up_proj_output=lambda value: q_up,
        _q_norm_with_rope=lambda query, frequencies: query,
        kv_layernorm=lambda value: value,
        rope_head_dim=1,
        kv_allgather=False,
        tnd_continuous_shard=False,
        indexer=None,
        compressor=None,
        compress_ratio=1,
        recompute_csa_attention=False,
        sparse_attention=Mock(return_value=attention_output),
        attn_sink=torch.zeros(2),
        softmax_scale=0.5,
        n_local_heads=2,
        training=False,
        _o_down_proj_output=lambda value, frequencies: value.flatten(2),
        linear_o_up_proj=lambda value: (value + 1, None),
    )

    with (
        patch.object(csa, 'get_args', return_value=args),
        patch.object(csa.parallel_state, 'get_tensor_model_parallel_world_size', return_value=1),
        patch.object(csa.parallel_state, 'get_context_parallel_world_size', return_value=1),
        patch.object(csa, 'apply_rotary_emb', side_effect=lambda value, *a, **k: value),
    ):
        output, bias = csa.DeepSeek4SelfAttention.forward(
            obj, hidden, None, rotary_pos_emb=(torch.zeros_like(freqs), freqs)
        )

    assert output.shape == (2, 1, 4)
    torch.testing.assert_close(output, torch.full_like(output, 5.0))
    assert bias is None
    obj.sparse_attention.assert_called_once()
    assert obj.sparse_attention.call_args.args[0].shape == (2, 1, 2, 2)
    torch.testing.assert_close(obj.sparse_attention.call_args.args[1], kv_compressed)


@pytest.mark.parametrize('with_compressed_kv', [False, True])
def test_csa_eager_sparse_attention_routes_window_and_compressed_indices(with_compressed_kv):
    """Author: gai0718; Date: 2026-10-30; Description: eager sparse attention inputs; Remarks: CPU mock."""
    query = torch.ones(2, 1, 1, 2)
    original = torch.ones(3, 1, 2)
    compressed = torch.full((2, 1, 2), 2.0) if with_compressed_kv else None
    compressed_indices = torch.tensor([[[0], [1]]]) if with_compressed_kv else None
    windows = torch.tensor([[[0, -1], [0, 1]]])
    expected_kv = torch.cat([original, compressed], dim=0) if compressed is not None else original
    expected_indices = (
        torch.cat([windows.transpose(0, 1), compressed_indices.transpose(0, 1)], dim=-1)
        if compressed_indices is not None
        else windows.transpose(0, 1)
    )
    output = torch.zeros_like(query)
    obj = SimpleNamespace(
        use_sparse_flash_attn=False,
        window_size=2,
        kv_allgather=False,
        eager_sparse_attn=Mock(return_value=output),
        get_window_topk_idxs=Mock(return_value=windows),
        attn_sink=torch.zeros(1),
        head_dim=4,
    )

    actual = csa.DeepSeek4SelfAttention.sparse_attention(
        obj, query, original, compressed, compressed_indices, torch.zeros(1), 0.5, 2, 2, None
    )

    assert actual is output
    obj.get_window_topk_idxs.assert_called_once_with(2, 1, 2, 0, False)
    obj.eager_sparse_attn.assert_called_once()
    torch.testing.assert_close(obj.eager_sparse_attn.call_args.args[1], expected_kv)
    torch.testing.assert_close(obj.eager_sparse_attn.call_args.args[3], expected_indices)


def test_csa_fb_overlap_wrapper_is_idempotent_and_cleans_output():
    """Author: gai0718; Date: 2026-12-09; Description: overlap wrapper forwarding and output cleanup; Remarks: CPU."""
    calls = []

    def forward(*args, **kwargs):
        calls.append((args, kwargs))
        return 'hidden'

    wrapped = csa_fb_overlap.csa_fb_overlap_attention_forward_wrapper(forward)
    assert csa_fb_overlap.csa_fb_overlap_attention_forward_wrapper(wrapped) is wrapped
    layer = SimpleNamespace(
        self_attention=SimpleNamespace(discard_csa_attention_output=Mock()),
        defer_attention_recompute_for_mhc_post=False,
    )
    assert wrapped(layer, 3, flag=True) == 'hidden'
    assert calls == [((layer, 3), {'flag': True})]
    layer.self_attention.discard_csa_attention_output.assert_called_once_with('hidden')


def test_csa_fb_overlap_wrapper_prefers_deferred_mhc_cleanup():
    """Author: gai0718; Date: 2026-12-09; Description: deferred MHC intermediate cleanup; Remarks: CPU."""
    intermediate = Mock()
    output_cleanup = Mock()
    layer = SimpleNamespace(
        self_attention=SimpleNamespace(
            discard_csa_attention_intermediate_outputs=intermediate,
            discard_csa_attention_output=output_cleanup,
        ),
        defer_attention_recompute_for_mhc_post=True,
    )
    wrapped = csa_fb_overlap.csa_fb_overlap_attention_forward_wrapper(lambda _layer: 'deferred')
    assert wrapped(layer) == 'deferred'
    intermediate.assert_called_once_with()
    output_cleanup.assert_not_called()


def test_csa_fb_overlap_wrapper_accepts_layers_without_cleanup_hooks():
    """Author: gai0718; Date: 2026-12-09; Description: optional cleanup hooks; Remarks: CPU."""
    wrapped = csa_fb_overlap.csa_fb_overlap_attention_forward_wrapper(lambda _layer: 'plain')
    assert wrapped(SimpleNamespace()) == 'plain'
    assert wrapped(SimpleNamespace(self_attention=None, defer_attention_recompute_for_mhc_post=True)) == 'plain'


def _make_compressor():
    obj = object.__new__(compressor.Compressor)
    obj.compress_ratio = 4
    obj.overlap = True
    obj.head_dim = 2
    obj.rope_head_dim = 1
    obj.rotate = True
    obj.wkv = SimpleNamespace(weight=torch.ones(2, 4))
    obj.wgate = SimpleNamespace(weight=torch.ones(2, 4))
    obj.ape = torch.zeros(4, 4)
    obj.norm = Mock(side_effect=lambda value: value)
    obj.x_float_checkpoint = None
    return obj


def test_compressor_fused_tnd_compresses_valid_windows():
    """Author: gai0718; Date: 2026-12-09; Description: fused packed compressor; Remarks: CPU mocked NPU op."""
    obj = _make_compressor()
    packed = SimpleNamespace(cu_seqlens_kv=torch.tensor([0, 8], dtype=torch.int32))
    x = torch.ones(8, 1, 2)
    freqs = torch.ones(8, 1, dtype=torch.complex64)
    compressed = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    fake_module = ModuleType('mindspeed_llm.ops.npu_compressor')
    fake_module.npu_compressor = Mock(return_value=compressed)
    with (
        patch.dict(sys.modules, {'mindspeed_llm.ops.npu_compressor': fake_module}),
        patch.object(compressor, 'apply_rotary_emb_tnd', side_effect=lambda value, _freqs: value),
        patch.object(compressor, 'rotate_activation', side_effect=lambda value: value + 1),
    ):
        actual = obj._forward_fused_tnd(x, 0, freqs, packed)
    assert actual.shape == (2, 1, 2)
    torch.testing.assert_close(actual, compressed.unsqueeze(1) + 1)
    fake_module.npu_compressor.assert_called_once()


def test_compressor_fused_tnd_returns_none_for_incomplete_windows():
    """Author: gai0718; Date: 2026-12-09; Description: fused packed short sequence; Remarks: CPU mocked NPU op."""
    obj = _make_compressor()
    packed = SimpleNamespace(cu_seqlens_kv=torch.tensor([3], dtype=torch.int32))
    fake_module = ModuleType('mindspeed_llm.ops.npu_compressor')
    fake_module.npu_compressor = Mock(return_value=torch.ones(1, 2))
    with patch.dict(sys.modules, {'mindspeed_llm.ops.npu_compressor': fake_module}):
        assert obj._forward_fused_tnd(torch.ones(3, 1, 2), 0, torch.ones(3, 1, dtype=torch.complex64), packed) is None


@pytest.mark.parametrize('sequence_parallel', [False, True])
def test_compressor_fused_sbh_handles_parallel_resharding(sequence_parallel):
    """Author: gai0718; Date: 2026-12-09; Description: fused SBH compressor; Remarks: CPU mocked NPU op."""
    obj = _make_compressor()
    compressed = torch.arange(4, dtype=torch.float32).reshape(1, 2, 2)
    fake_module = ModuleType('mindspeed_llm.ops.npu_compressor')
    fake_module.npu_compressor = Mock(return_value=compressed)
    with (
        patch.dict(sys.modules, {'mindspeed_llm.ops.npu_compressor': fake_module}),
        patch.object(
            compressor.mpu, 'get_tensor_and_context_parallel_world_size', return_value=2 if sequence_parallel else 1
        ),
        patch.object(compressor.mpu, 'get_tensor_model_parallel_world_size', return_value=1),
        patch.object(compressor.mpu, 'get_tensor_model_parallel_rank', return_value=0),
        patch.object(compressor, 'gather_from_sp_cp', side_effect=lambda value: value),
        patch.object(compressor, 'permute_cp_shard', side_effect=lambda value, **kwargs: value),
        patch.object(compressor, 'apply_rotary_emb', side_effect=lambda value, _freqs: value),
        patch.object(compressor, 'rotate_activation', side_effect=lambda value: value + 1),
    ):
        actual = obj._forward_fused_sbh(
            torch.ones(8, 1, 2),
            0,
            torch.ones(8, 1, dtype=torch.complex64),
        )
    assert actual.shape == (2, 1, 2)
    fake_module.npu_compressor.assert_called_once()


def test_compressor_forward_dispatches_fused_and_packed_modes():
    """Author: gai0718; Date: 2026-12-09; Description: compressor mode dispatch; Remarks: CPU."""
    obj = _make_compressor()
    obj._forward_fused_tnd = Mock(return_value='packed')
    obj._forward_fused_sbh = Mock(return_value='dense')
    args = SimpleNamespace(use_fused_compressor=True)
    packed = SimpleNamespace()
    with patch.object(compressor, 'get_args', return_value=args):
        assert obj.forward(torch.ones(8, 1, 2), 0, torch.ones(2), packed) == 'packed'
        assert obj.forward(torch.ones(8, 1, 2), 0, torch.ones(2)) == 'dense'
        with pytest.raises(ValueError, match='start_pos == 0'):
            obj.forward(torch.ones(8, 1, 2), 1, torch.ones(2))
    obj._forward_tnd = Mock(return_value='tnd')
    args.use_fused_compressor = False
    with patch.object(compressor, 'get_args', return_value=args):
        assert obj.forward(torch.ones(8, 1, 2), 1, torch.ones(2), packed) == 'tnd'


def test_compressor_eager_prefill_handles_remainder_and_float_path():
    """Author: gai0718; Date: 2026-12-09; Description: eager prefill compression; Remarks: CPU."""
    obj = _make_compressor()
    obj.overlap = False
    obj.rotate = False
    obj.training = True
    obj.ape = torch.zeros(4, 2)
    obj.wkv = Mock(side_effect=lambda value: torch.ones(*value.shape))
    obj.wgate = Mock(side_effect=lambda value: torch.ones(*value.shape))
    args = SimpleNamespace(
        use_fused_compressor=False,
        fp8=None,
        recompute_csa_attention=False,
    )
    with (
        patch.object(compressor, 'get_args', return_value=args),
        patch.object(compressor, 'apply_rotary_emb', side_effect=lambda value, _freqs: value),
    ):
        actual = obj.forward(torch.ones(9, 1, 2), 0, torch.ones(3, 1, dtype=torch.complex64))
    assert actual.shape == (2, 1, 2)
    assert obj.x_float_checkpoint is None


def test_compressor_eager_decode_updates_states_and_emits_window():
    """Author: gai0718; Date: 2026-12-09; Description: eager decode compression; Remarks: CPU."""
    obj = _make_compressor()
    obj.overlap = False
    obj.rotate = False
    obj.training = False
    obj.ape = torch.zeros(4, 2)
    obj.kv_state = torch.zeros(1, 4, 2)
    obj.score_state = torch.zeros(1, 4, 2)
    obj.wkv = Mock(return_value=torch.ones(1, 1, 2))
    obj.wgate = Mock(return_value=torch.ones(1, 1, 2))
    args = SimpleNamespace(
        use_fused_compressor=False,
        fp8='e4m3',
        recompute_csa_attention=False,
    )
    with (
        patch.object(compressor, 'get_args', return_value=args),
        patch.object(compressor, 'apply_rotary_emb', side_effect=lambda value, _freqs: value),
    ):
        actual = obj.forward(torch.ones(1, 1, 2), 3, torch.ones(1, 1, dtype=torch.complex64))
    assert actual.shape == (1, 1, 2)
    assert torch.count_nonzero(obj.kv_state) > 0


def test_compressor_constructor_builds_projection_and_norm_modules():
    """Author: gai0718; Date: 2026-12-09; Description: compressor module construction; Remarks: CPU mocked modules."""
    config = SimpleNamespace(
        init_method=Mock(),
        param_dtype=torch.bfloat16,
        bias=True,
    )
    args = SimpleNamespace(hidden_size=2, qk_pos_emb_head_dim=1, norm_epsilon=1e-6)
    projections = [Mock(name='wkv'), Mock(name='wgate')]

    def base_init(obj, _config):
        torch.nn.Module.__init__(obj)  # pylint: disable=unnecessary-dunder-call
        obj.config = _config

    with (
        patch.object(compressor.MegatronModule, '__init__', base_init),
        patch.object(compressor, 'get_args', return_value=args),
        patch.object(compressor, 'build_module', side_effect=projections) as build,
        patch.object(compressor, 'RMSNorm', return_value='norm') as norm,
    ):
        obj = compressor.Compressor(compressor.CompressorSubmodules(), config, compress_ratio=4, head_dim=2)

    assert obj.dim == 2 and obj.head_dim == 2 and obj.rope_head_dim == 1
    assert obj.nope_head_dim == 1 and obj.compress_ratio == 4 and obj.overlap is True
    assert obj.ape.shape == (4, 4)
    assert obj.wkv is projections[0] and obj.wgate is projections[1]
    assert obj.norm == 'norm'
    assert build.call_count == 2 and norm.call_count == 1
