# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
"""Sparse indexing, KL loss, and independent per-forward loss scaling."""

from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F

from mindspeed_llm.tasks.models.transformer import dsa_indexer as dsa
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


@pytest.fixture(autouse=True)
def isolated_loss_state():
    scale, tracker = dsa.DSAIndexerLossAutoScaler.main_loss_backward_scale, dsa.DSAIndexerLossLoggingHelper.tracker
    dsa.DSAIndexerLossAutoScaler.main_loss_backward_scale = None
    dsa.DSAIndexerLossLoggingHelper.tracker = {}
    yield
    dsa.DSAIndexerLossAutoScaler.main_loss_backward_scale = scale
    dsa.DSAIndexerLossLoggingHelper.tracker = tracker


@pytest.mark.parametrize("batch,heads", test_config["test_bf16_index_matches_explicit_head_sum"])
def test_bf16_index_matches_explicit_head_sum(batch, heads):
    """Author: gai0718; Date: 2026-10-27; Description: index scores; Remarks: CPU BF16."""
    gen = torch.Generator().manual_seed(1723)
    q = torch.randn(4, batch, heads, 3, generator=gen).bfloat16()
    k = torch.randn(4, batch, 1, 3, generator=gen).bfloat16()
    weights = torch.rand(4, batch, heads, 1, generator=gen)
    actual = dsa.bf16_index(q, weights, k)
    expected = torch.zeros(batch, 4, 4)
    for b in range(batch):
        for h in range(heads):
            expected[b] += (q[:, b, h].float() @ k[:, b, 0].float().T).relu() * weights[:, b, h]
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    'flash,sparse,custom_mask',
    [(False, False, False), (False, False, True), (True, False, False), (False, True, False)],
)
def test_sparse_mask_selected_keys_and_causality(flash, sparse, custom_mask):
    """Author: gai0718; Date: 2026-10-27; Description: sparse/flash causal masks; Remarks: CPU."""
    indices = torch.tensor([[[0, 2], [0, 1], [1, 2]]])
    args = SimpleNamespace(use_flash_attn=flash, use_sparse_flash_attn=sparse)
    mask = torch.zeros(1, 3, 3) if custom_mask else None
    with patch.object(dsa, 'get_args', return_value=args):
        actual = dsa.DSAIndexer.generate_sparse_mask(indices, mask, (1, 3, 3), torch.float32, 'cpu')
    if sparse:
        assert actual is None
        return
    expected = torch.full((1, 3, 3), -torch.inf)
    for q in range(3):
        for k in indices[0, q]:
            if custom_mask or k <= q:
                expected[0, q, k] = 0
    if flash:
        expected = expected.isneginf().unsqueeze(1)
        assert args.sparse_mode == 0
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("version", test_config["test_sparse_loss_version"])
@pytest.mark.parametrize('fused,ratio', [(False, 1), (True, 2)])
def test_sparse_loss_matches_selected_probability_kl(version, fused, ratio):
    """Author: gai0718; Date: 2026-10-27; Description: sparse KL/sentinel indices; Remarks: CPU."""
    attention = torch.tensor([[[0.2, 0.3, 0.5], [0.1, 0.7, 0.2], [0.3, 0.4, 0.3]]])
    indices = torch.tensor([[[0, -1], [1, 9], [-2, 2]]])
    logits = torch.tensor([[[0.2, -0.1], [0.7, 0.3], [0.4, 0.2]]], requires_grad=True)
    eps = 1e-8
    safe_indices = indices.clamp(0, 2)
    safe_indices[indices == -1] = 2
    selected = attention.gather(-1, safe_indices)
    probability = logits.softmax(-1)
    if fused and ratio > 1:
        if version == 'v3':
            modified = torch.cat([torch.zeros_like(logits[:, :1]), logits[:, 1:]], 1)
            probability = modified.softmax(-1)
        else:
            probability = torch.cat([torch.zeros_like(probability[:, :1]), probability[:, 1:]], 1)
    target = selected / selected.sum(-1, keepdim=True)
    if version == 'v3':
        expected = F.kl_div((probability + eps).log(), target + eps, reduction='none').sum(-1).mean() * 0.4
    else:
        expected = (
            selected
            * ((selected / (selected.sum(-1, keepdim=True) + eps)).clamp_min(eps).log() - (probability + eps).log())
        ).sum(-1).mean() * 0.4
    function = dsa.compute_dsa_indexer_loss if version == 'v3' else dsa.compute_dsa_indexer_loss_dsv4
    with patch.object(dsa, 'get_args', return_value=SimpleNamespace(use_fused_lightning_indexer=fused)):
        actual = function(attention, logits, indices.clone(), 0.4, eps=eps, cmp_ratio=ratio)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize('per_token,scaled,as_list', [(False, False, False), (False, True, True), (True, True, False)])
def test_forward_step_propagates_arguments_and_sets_loss_scale(per_token, scaled, as_list):
    """Author: gai0718; Date: 2026-10-27; Description: microbatch scaling; Remarks: CPU."""
    output = torch.ones(2)
    returned = [output] if as_list else output
    base = Mock(return_value=(returned, 3))
    config = SimpleNamespace(grad_scale_func=(lambda x: x * 8) if scaled else None, calculate_per_token_loss=per_token)
    args = SimpleNamespace(moe_fb_overlap=True, enable_dsa_indexer=True, use_fused_lightning_indexer_loss=False)
    with patch.object(dsa, 'get_args', return_value=args):
        actual, tokens = dsa.forward_step_dsa_wrapper(base)(
            'forward',
            'iterator',
            'model',
            4,
            'input',
            'store',
            config,
            encoder_decoder_xattn=True,
            extra_block_kwargs={'key': 'value'},
        )
    assert actual is returned and tokens == 3
    assert base.call_args.kwargs['encoder_decoder_xattn'] is True
    assert base.call_args.kwargs['extra_block_kwargs'] == {'key': 'value'}
    expected = (8.0 if scaled else 1.0) / (1 if per_token else 4)
    torch.testing.assert_close(dsa.DSAIndexerLossAutoScaler.main_loss_backward_scale, torch.tensor([expected]))


def test_loss_tracker_accumulates_logs_and_resets():
    """Author: gai0718; Date: 2026-10-27; Description: tracker and reductions; Remarks: mocked collectives."""
    helper = dsa.DSAIndexerLossLoggingHelper
    helper.reduce_loss_in_tracker()
    helper.save_loss_to_tracker(torch.tensor(2.0), None, 2)
    assert not helper.tracker
    for loss, index in [(2.0, 1), (3.0, 1), (7.0, 2)]:
        helper.save_loss_to_tracker(torch.tensor(loss, requires_grad=True), index, 2, 'reduce', 'average')
    writer, wandb, total = Mock(), Mock(), {}
    with (
        patch.object(dsa.parallel_state, 'get_pipeline_model_parallel_group', return_value='pipeline'),
        patch.object(dsa.parallel_state, 'get_data_parallel_group', return_value='data'),
        patch.object(torch.distributed, 'all_reduce') as reduce,
    ):
        helper.track_das_indexer_metrics(0.5, 10, writer, wandb, total)
    torch.testing.assert_close(total['dsa_indexer_loss'], torch.tensor(3.0))
    writer.add_scalar.assert_called_once()
    wandb.log.assert_called_once()
    assert reduce.call_count == 4
    torch.testing.assert_close(helper.tracker['values'], torch.zeros(2))
    assert helper.tracker['reduce_group'] is None


def test_layernorm_preserves_input_dtype_and_gradients():
    """Author: gai0718; Date: 2026-10-27; Description: FP32 norm of BF16 inputs; Remarks: CPU."""
    norm = dsa.LayerNorm(4)
    x = torch.tensor([[1.0, -2.0, 3.0, 4.0]], dtype=torch.bfloat16, requires_grad=True)
    actual = norm(x)
    expected = F.layer_norm(x.float(), (4,), eps=1e-6).bfloat16()
    torch.testing.assert_close(actual, expected)
    actual.float().square().sum().backward()
    assert norm.weight.grad.dtype == torch.float32


@pytest.mark.parametrize(
    ('sparse_flash', 'flash', 'expected_bool'), [(False, False, False), (False, True, True), (True, False, None)]
)
def test_sparse_mask_respects_flash_attention_and_sparse_kernel_modes(sparse_flash, flash, expected_bool):
    """Author: gai0718; Date: 2026-10-30; Description: dense sparse-mask representation; Remarks: CPU."""
    args = SimpleNamespace(use_sparse_flash_attn=sparse_flash, use_flash_attn=flash, sparse_mode=7)
    topk = torch.tensor([[[0, 0], [1, 0]]])
    causal = torch.tensor([[[0.0, float('-inf')], [0.0, 0.0]]])
    with patch.object(dsa, 'get_args', return_value=args):
        actual = dsa.DSAIndexer.generate_sparse_mask(topk, causal, (1, 2, 2), torch.float32, torch.device('cpu'))
    if sparse_flash:
        assert actual is None
    else:
        assert actual.dtype == (torch.bool if expected_bool else torch.float32)
        assert args.sparse_mode == (0 if flash else 7)
        expected = torch.tensor([[[0.0, float('-inf')], [0.0, 0.0]]])
        if flash:
            torch.testing.assert_close(actual, torch.isneginf(expected).unsqueeze(1))
        else:
            torch.testing.assert_close(actual, expected)


def test_compressed_sparse_mask_offsets_invalid_indices_and_clamps_future_keys():
    """Author: gai0718; Date: 2026-10-30; Description: compressed index mask boundaries; Remarks: CPU."""
    args = SimpleNamespace(use_flash_attn=False)
    indices = torch.tensor([[[5, -1], [6, 5]]])
    with (
        patch.object(dsa, 'get_args', return_value=args),
        patch.object(dsa.DSAIndexer, 'get_compress_idxs_on_this_rank', return_value=torch.tensor([[0], [2]])),
    ):
        mask = dsa.DSAIndexer.generate_sparse_mask_compress(
            indices, None, (1, 2, 2), torch.float32, torch.device('cpu'), offset=5, compress_ratio=2
        )
    assert torch.isneginf(mask[0, 0, 1])
    assert mask[0, 1, 0] == 0
    assert torch.isneginf(mask[0, 1, 1])


def test_indexer_specs_and_fp32_initialization_wrapper():
    """Author: gai0718; Date: 2026-12-09; Description: DSA module spec and norm promotion; Remarks: CPU."""
    enabled = dsa.get_dsa_indexer_spec(True)
    compressed = dsa.get_dsa_indexer_spec(True, compressor=True)
    assert enabled.module is dsa.DSAIndexer and enabled.submodules.compressor is dsa.IdentityOp
    assert compressed.submodules.compressor is not dsa.IdentityOp
    assert dsa.get_dsa_indexer_spec(False) is dsa.IdentityOp

    module = torch.nn.Module()
    module.add_module('norm', dsa.LayerNorm(2))
    holder = SimpleNamespace(module=module)
    dsa.norm2fp32_fp16module_init_wrapper(lambda _self: None)(holder)
    assert module.norm.weight.dtype == module.norm.bias.dtype == torch.float32


@pytest.mark.parametrize('scheme,batched', [('mxfp8', False), ('mxfp4', True)])
def test_quant_index_covers_shared_and_expanded_key_paths(scheme, batched):
    """Author: gai0718; Date: 2026-12-09; Description: quantized index math; Remarks: mocked NPU ops."""
    batch = 2 if batched else 1
    q = torch.ones(2, batch, 2, 2, dtype=torch.bfloat16)
    k = torch.ones(2, batch, 1, 2, dtype=torch.bfloat16)
    weights = torch.ones(2, batch, 2, 1)

    def quant(tensor, **_kwargs):
        return tensor, torch.ones(tensor.shape, dtype=torch.float32)

    def matmul(left, _right, **_kwargs):
        return torch.ones(left.shape[:-1] + (2,), dtype=torch.bfloat16)

    with (
        patch.object(dsa, 'rotate_activation', side_effect=lambda value: value) as rotate,
        patch.object(dsa.torch_npu, 'npu_dynamic_mx_quant', side_effect=quant),
        patch.object(dsa.torch_npu, 'npu_quant_matmul', side_effect=matmul),
    ):
        actual = dsa.quant_index(q, weights, k, scheme)
    assert actual.shape == (batch, 2, 2)
    assert rotate.call_count == (2 if scheme == 'mxfp4' else 0)


@pytest.mark.parametrize('compressed,ratio', [(False, None), (True, 2), (True, 4)])
def test_indexer_constructor_builds_plain_or_compressed_modules(compressed, ratio):
    """Author: gai0718; Date: 2026-12-09; Description: DSA constructor mode selection; Remarks: mocked layers."""
    args = SimpleNamespace(
        hidden_size=4,
        index_n_heads=2,
        index_head_dim=2,
        qk_pos_emb_head_dim=1,
        index_topk=2,
        q_lora_rank=3,
        kv_compress=compressed,
        use_fused_lightning_indexer=False,
        scale_fmt='ue8m0',
        compress_ratios=[2, 4],
    )
    config = SimpleNamespace(init_method=lambda _x: None)

    def build(*values, **_kwargs):
        if len(values) >= 3 and isinstance(values[1], int) and isinstance(values[2], int):
            return torch.nn.Linear(values[1], values[2], bias=False)
        return Mock()

    def initialize(self, config=None):
        torch.nn.Module.__init__(self)  # pylint: disable=unnecessary-dunder-call
        self.config = config

    with (
        patch.object(dsa, 'get_args', return_value=args),
        patch.object(dsa.MegatronModule, '__init__', initialize),
        patch.object(dsa, 'build_module', side_effect=build),
    ):
        obj = dsa.DSAIndexer(config, dsa.DSAIndexerSubmodules(), 1 if ratio in (None, 2) else 2)
    assert obj.kv_compress is compressed
    assert hasattr(obj, 'wk') is not compressed
    assert hasattr(obj, 'kv_compressor') is compressed
    if compressed:
        assert obj.compress_ratio == ratio


@pytest.mark.parametrize(
    'complex_rope,context_parallel',
    [(True, False), (False, True)],
)
def test_forward_with_index_routes_rope_gather_and_rotation(complex_rope, context_parallel):
    """Author: gai0718; Date: 2026-12-09; Description: plain index projection path; Remarks: CPU."""
    x = torch.ones(2, 1, 4)
    qr = torch.ones(2, 1, 2)
    args = SimpleNamespace(
        apply_rope_no_in_complex=not complex_rope,
        context_parallel_size=2 if context_parallel else 1,
        context_parallel_algo='ulysses_cp_algo' if context_parallel else None,
        no_use_sparse_c8_indexer=False,
    )
    obj = SimpleNamespace(
        wq_b=torch.nn.Linear(2, 4, bias=False),
        wk=torch.nn.Linear(4, 2, bias=False),
        k_norm=lambda value: value,
        head_dim=2,
        rope_head_dim=1,
        n_heads=2,
        softmax_scale=0.5,
        weights_proj=torch.nn.Linear(4, 2, bias=False),
        config=SimpleNamespace(),
    )
    frequency = torch.ones(2, 1, 1)
    complex_fn = Mock(side_effect=lambda value, *_args, **_kwargs: value)
    standard_fn = Mock(side_effect=lambda value, *_args, **_kwargs: value)
    gather = Mock(side_effect=lambda value, **_kwargs: value)
    with (
        patch.object(dsa, 'get_args', return_value=args),
        patch.object(dsa, 'apply_rotary_pos_emb_bshd_in_complex', complex_fn),
        patch.object(dsa, 'apply_rotary_pos_emb', standard_fn),
        patch.object(dsa, 'rotate_activation', side_effect=lambda value: value + 1),
        patch.object(dsa, 'gather_from_sequence_parallel_region', gather),
        patch.object(dsa.mpu, 'get_context_parallel_group', return_value='cp'),
    ):
        q, k, weights, actual_x = dsa.DSAIndexer.forward_with_index(obj, x, qr, (frequency, frequency))
    assert q.shape == (2, 1, 2, 2)
    assert k.shape == (2, 1, 1, 2)
    assert weights.shape == (2, 1, 2)
    assert actual_x.shape == x.shape
    assert gather.call_count == (3 if context_parallel else 0)
    assert complex_fn.call_count == (2 if complex_rope else 0)
    assert standard_fn.call_count == (0 if complex_rope else 2)


@pytest.mark.parametrize(
    'fused,cp,packed',
    [(False, False, False), (True, False, True), (True, True, True)],
)
def test_forward_with_scores_dispatches_fused_or_plain_indexer(fused, cp, packed):
    """Author: gai0718; Date: 2026-12-09; Description: score kernel dispatch; Remarks: mocked kernels."""
    args = SimpleNamespace(
        use_fused_lightning_indexer=fused,
        context_parallel_size=2 if cp else 1,
        context_parallel_algo='kvallgather_cp_algo' if cp else None,
    )
    x = torch.ones(2, 1, 2)
    q = torch.ones(2, 1, 1, 2)
    k = torch.ones(2, 1, 1, 2)
    weights = torch.ones(2, 1, 1)
    packed_params = SimpleNamespace(cu_seqlens_q='q-lens', cu_seqlens_kv='kv-lens') if packed else None
    expected = (torch.ones(1, 2, 1, dtype=torch.int32), torch.ones(1, 2, 1))
    target = 'fused_lightning_indexer_kvallgather' if cp else 'fused_lightning_indexer'
    with (
        patch.object(dsa, 'get_args', return_value=args),
        patch.object(dsa, target, return_value=expected) as operation,
    ):
        indices, scores = dsa.DSAIndexer.forward_with_scores(x, q, k, weights, None, packed_params, 2, 1)
    if fused:
        assert indices is expected[0] and scores is expected[1]
        assert operation.call_args.kwargs['layout_query'] == ('TND' if packed else 'BSND')
    else:
        assert indices.shape == scores.shape == (1, 2, 1)


@pytest.mark.parametrize(
    'layout,kvallgather,quantized,offset',
    [
        ('TND', False, False, 3),
        ('BSND', True, False, 0),
        ('BSND', False, True, 2),
    ],
)
def test_forward_with_scores_compress_covers_fused_and_plain_paths(layout, kvallgather, quantized, offset):
    """Author: gai0718; Date: 2026-12-09; Description: compressed indexer kernels; Remarks: mocked ops."""
    args = SimpleNamespace(
        use_fused_lightning_indexer=layout == 'TND' or not quantized,
        context_parallel_size=2 if kvallgather else 1,
        context_parallel_algo='kvallgather_cp_algo' if kvallgather else None,
        indexer_qk_quant_scheme='mxfp8' if quantized else None,
    )
    x = torch.ones(2, 1, 4)
    q = torch.ones(2, 1, 1, 4)
    k = torch.ones(2, 1, 1, 4)
    weights = torch.ones(2, 1, 1)
    packed = (
        SimpleNamespace(
            cu_seqlens_q=torch.tensor([1, 3]),
            cu_seqlens_kv=torch.tensor([2, 6]),
            max_seqlen_q=2,
        )
        if layout == 'TND'
        else None
    )
    fused_result = (
        torch.tensor([[[-1, 0], [1, -1]]], dtype=torch.int32),
        torch.ones(1, 2, 2),
    )
    target = (
        'fused_lightning_indexer_with_compress_kvallgather' if kvallgather else 'fused_lightning_indexer_with_compress'
    )
    with (
        patch.object(dsa, 'get_args', return_value=args),
        patch.object(dsa, 'get_cmp_cu_seqlens', return_value=(torch.tensor([0, 1]), 1)),
        patch.object(dsa, target, return_value=fused_result) as fused,
        patch.object(dsa, 'quant_index', return_value=torch.ones(1, 2, 2)) as quant,
        patch.object(dsa.DSAIndexer, 'get_compress_idxs_on_this_rank', return_value=torch.tensor([[0], [1]])),
    ):
        indices, scores = dsa.DSAIndexer.forward_with_scores_compress(
            x, q, k, weights, None, packed, 0, 1, offset, compress_ratio=2
        )
    expected_width = 2 if layout == 'TND' or not quantized else 1
    assert indices.shape == scores.shape == (1, 2, expected_width)
    if layout == 'TND' or not quantized:
        fused.assert_called_once()
        if offset:
            assert indices[0, 0, 1] == offset
    else:
        quant.assert_called_once()


@pytest.mark.parametrize(
    'empty,preapplied,x_for_weights,freqs_for_kv',
    [
        (False, False, None, None),
        (True, True, torch.ones(1, 1, 4), torch.ones(3, 1, 1)),
        (False, False, None, torch.ones(3, 1, 1)),
    ],
)
def test_forward_with_index_compress_covers_rope_empty_and_local_weight_paths(
    empty, preapplied, x_for_weights, freqs_for_kv
):
    """Author: gai0718; Date: 2026-12-09; Description: compressed query/key projection; Remarks: CPU."""
    x = torch.ones(3, 1, 4)
    qr = torch.ones(3, 1, 2)
    compressor = Mock(return_value=None if empty else torch.ones(2, 1, 2))
    obj = SimpleNamespace(
        wq_b=torch.nn.Linear(2, 4, bias=False),
        head_dim=2,
        rope_head_dim=1,
        kv_compressor=compressor,
        weights_proj=torch.nn.Linear(4, 2, bias=False),
        n_heads=2,
        softmax_scale=0.5,
    )
    with (
        patch.object(dsa, 'apply_rotary_emb', side_effect=lambda value, _freqs: value + 1),
        patch.object(dsa, 'rotate_activation', side_effect=lambda value: value),
    ):
        q, k, weights, actual_x = dsa.DSAIndexer.forward_with_index_compress(
            obj,
            x,
            qr,
            0,
            torch.ones(3, 1, 1),
            q_rope_preapplied=preapplied,
            freqs_cis_for_kv=freqs_for_kv,
            x_for_weights=x_for_weights,
        )
    assert q.shape == (3, 1, 2, 2)
    assert actual_x is x
    if empty:
        assert k is None and weights is None
    else:
        assert k.shape == (2, 1, 1, 2)
        assert weights.shape == (1 if x_for_weights is not None else 3, 1, 2)


def test_gather_and_postprocess_indexer_helpers():
    """Author: gai0718; Date: 2026-12-09; Description: TP gather and layout conversion; Remarks: mocked collectives."""
    value = torch.arange(6).reshape(2, 3)
    obj = SimpleNamespace(use_fused_lightning_indexer=False, config=SimpleNamespace(sequence_parallel=True))
    with (
        patch.object(dsa, 'gather_from_sp_cp', side_effect=lambda tensor, **_kwargs: tensor),
        patch.object(dsa, 'gather_from_sequence_parallel_region', side_effect=lambda tensor, **_kwargs: tensor),
        patch.object(dsa.mpu, 'get_tensor_model_parallel_group', return_value='tp'),
        patch.object(dsa.parallel_state, 'get_tensor_model_parallel_world_size', return_value=2),
        patch.object(dsa.parallel_state, 'get_tensor_model_parallel_group', return_value='tp'),
    ):
        assert dsa.DSAIndexer.all_gather_qk_weight(obj, value, value, value)[0] is value
        assert dsa.DSAIndexer.all_gather_qk_weight_kvallgather(obj, value, value, value, tnd=False)[0] is value
        obj.use_fused_lightning_indexer = True
        assert dsa.DSAIndexer.all_gather_qk_weight_kvallgather(obj, value, value, value, tnd=True)[0] is value
        indices, scores = dsa.DSAIndexer.post_process_index(obj, value.T, value.T)
    assert indices.shape == scores.shape == value.T.shape


def test_indexer_forward_dispatches_plain_and_compressed_modes():
    """Author: gai0718; Date: 2026-12-09; Description: public indexer forward contracts; Remarks: mocked helpers."""
    x = torch.ones(2, 1, 4)
    q = torch.ones(2, 1, 1, 2)
    topk = torch.zeros(1, 2, 1, dtype=torch.int32)
    score = torch.ones(1, 2, 1)
    mask = torch.zeros(1, 2, 2)
    for compressed in (False, True):
        obj = SimpleNamespace(
            kv_compress=compressed,
            index_topk=1,
            compress_ratio=2,
            forward_with_index=Mock(return_value=(q, q, torch.ones(2, 1, 1), x)),
            forward_with_scores=Mock(return_value=(topk, score)),
            generate_sparse_mask=Mock(return_value=mask),
            forward_with_index_compress=Mock(return_value=(q, q, torch.ones(2, 1, 1), x)),
            all_gather_qk_weight=Mock(return_value=(q, q, torch.ones(2, 1, 1))),
            forward_with_scores_compress=Mock(return_value=(topk, score)),
            post_process_index=Mock(return_value=(topk, score)),
            generate_sparse_mask_compress=Mock(return_value=mask),
        )
        actual_score, actual_topk, actual_mask = dsa.DSAIndexer.forward(
            obj, x, torch.ones(2, 1, 2), 0, (torch.ones(2, 1, 1),) * 2, offset=3
        )
        assert actual_score is score and actual_topk is topk and actual_mask is mask
    assert obj.generate_sparse_mask_compress.call_args.args[-1] == 3


def test_loss_autoscaler_forward_backward_and_scale_update():
    """Author: gai0718; Date: 2026-12-09; Description: DSA loss scale autograd; Remarks: CPU."""
    output = torch.ones(2, requires_grad=True)
    loss = torch.ones(1, requires_grad=True)
    dsa.DSAIndexerLossAutoScaler.main_loss_backward_scale = torch.tensor([3.0])
    scaled = dsa.DSAIndexerLossAutoScaler.apply(output, loss)
    scaled.sum().backward()
    torch.testing.assert_close(output.grad, torch.ones_like(output))
    torch.testing.assert_close(loss.grad, torch.full_like(loss, 3.0))
    dsa.DSAIndexerLossAutoScaler.set_loss_scale(torch.tensor([4.0]))
    assert dsa.DSAIndexerLossAutoScaler.main_loss_backward_scale.item() == 4.0


def test_fused_lightning_indexer_wrappers_and_loss_layouts():
    """Author: gai0718; Date: 2026-12-09; Description: fused indexer wrapper conversions; Remarks: mocked ops."""
    q = torch.ones(4, 1, 2, 2)
    k = torch.ones(4, 1, 1, 2)
    weights = torch.ones(4, 1, 2)
    indices = torch.zeros(1, 2, 1, 3, dtype=torch.int32)
    scores = torch.ones(1, 2, 1, 3)
    with (
        patch.object(dsa.torch_npu, 'npu_lightning_indexer', return_value=(indices, scores)),
        patch.object(dsa, 'npu_lightning_indexer', return_value=(indices, scores)),
        patch.object(dsa, 'get_distributed_world_size', return_value=1),
        patch.object(dsa, 'gather_and_permute_cp_shard', side_effect=lambda value, _group: value),
        patch.object(dsa.parallel_state, 'get_context_parallel_world_size', return_value=1),
        patch.object(dsa.parallel_state, 'get_context_parallel_rank', return_value=0),
        patch.object(dsa.parallel_state, 'get_context_parallel_group', return_value='cp'),
    ):
        plain = dsa.fused_lightning_indexer(q, k, weights, 3)
        compressed = dsa.fused_lightning_indexer_with_compress(q, k, weights, 3)
        tnd = dsa.fused_lightning_indexer_with_compress_kvallgather(q, k, weights, 3, layout_query='TND')
        dsa.fused_lightning_indexer_with_compress_kvallgather(q, k, weights, 3, layout_query='BSND')
        dsa.fused_lightning_indexer_kvallgather(q, k, weights, 3)
    assert plain[0].shape == compressed[0].shape == tnd[0].shape

    query = torch.ones(4, 1, 2, 2)
    key = torch.ones(4, 1, 1, 2)
    topk = torch.zeros(1, 4, 2, dtype=torch.int32)
    softmax = torch.ones(1, 1, 4, 1)
    with patch.object(dsa.LILossTrain, 'apply', return_value=torch.tensor(8.0)):
        loss = dsa.fused_sparse_lightning_indexer_kl_loss(
            query,
            key,
            query,
            key,
            torch.ones(4, 1, 2),
            topk,
            softmax,
            softmax,
            query_rope=query,
            key_rope=key,
        )
    assert loss.item() == 2.0


def test_fused_sparse_attention_and_shared_kv_wrappers():
    """Author: gai0718; Date: 2026-12-09; Description: fused sparse attention layout wrappers; Remarks: mocked NPU ops."""
    query = torch.ones(4, 1, 1, 2)
    key = torch.ones(4, 1, 1, 2)
    topk = torch.zeros(1, 4, 1, dtype=torch.int32)
    fused_attention = Mock(
        side_effect=lambda q, *_args, **_kwargs: (
            torch.ones_like(q),
            torch.ones(q.shape[0], 1, q.shape[1], 1),
            torch.ones(q.shape[0], 1, q.shape[1], 1),
        )
    )
    with (
        patch.object(dsa.torch_npu, 'npu_sparse_flash_attention', fused_attention),
        patch.object(dsa, 'gather_and_permute_cp_shard', side_effect=lambda value, _group: value),
        patch.object(dsa, 'get_distributed_world_size', return_value=1),
        patch.object(dsa, 'get_distributed_rank', return_value=0),
    ):
        output, max_value, sum_value = dsa.fused_sparse_flash_attention_kvallgather(
            query, key, key, topk, query, key, None, 'cp'
        )
    assert output.shape == query.shape
    assert max_value.shape == sum_value.shape == (1, 1, 4, 1)

    shared_module = ModuleType('mindspeed_llm.ops.npu_sparse_flash_mla')
    shared_module.npu_sparse_flash_mla = Mock(side_effect=lambda query_value, *_args, **_kwargs: query_value)
    packed = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 4]), cu_seqlens_kv=torch.tensor([0, 4]))
    with (
        patch.dict('sys.modules', {shared_module.__name__: shared_module}),
        patch.object(dsa.parallel_state, 'get_context_parallel_world_size', return_value=1),
        patch.object(dsa.parallel_state, 'get_context_parallel_rank', return_value=0),
    ):
        assert (
            dsa.fused_sparse_attn_shared_kv_kvallgather(query, key, None, None, torch.ones(1), 0.5, 1, packed).shape
            == query.shape
        )
        assert (
            dsa.fused_sparse_attn_shared_kv_kvallgather(query, key, key, topk, torch.ones(1), 0.5, 2, None).shape
            == query.shape
        )


def test_fused_ms_loss_and_sparse_mla_with_indexer_loss_wrappers():
    """Author: gai0718; Date: 2026-12-09; Description: sparse MLA indexer-loss wrappers; Remarks: mocked kernels."""
    query = torch.ones(4, 1, 1, 2)
    key = torch.ones(4, 1, 1, 2)
    module = ModuleType('mindspeed.ops.npu_sparse_lightning_indexer_grad_kl_loss')
    module.npu_sparse_lightning_indexer_grad_kl_loss = Mock(return_value=torch.tensor(2.0))
    mla_module = ModuleType('mindspeed_llm.ops.npu_sparse_flash_mla_with_indexer_loss')
    mla_module.npu_sparse_flash_mla_with_indexer_loss = Mock(
        side_effect=lambda query_value, *_args, **_kwargs: query_value
    )
    with (
        patch.dict('sys.modules', {module.__name__: module, mla_module.__name__: mla_module}),
        patch.object(dsa.parallel_state, 'get_context_parallel_world_size', return_value=1),
        patch.object(dsa.parallel_state, 'get_context_parallel_rank', return_value=0),
    ):
        loss = dsa.fused_ms_sparse_lightning_indexer_kl_loss_kvallgather(query, key, query, key, None, None)
        tnd = dsa.fused_sparse_flash_mla_with_indexer_loss_kvallgather(
            query,
            key,
            key,
            None,
            torch.ones(1),
            0.5,
            2,
            query,
            key,
            None,
            Mock(),
            0.1,
            layout_q='TND',
        )
        bsnd = dsa.fused_sparse_flash_mla_with_indexer_loss_kvallgather(
            query,
            key,
            None,
            None,
            torch.ones(1),
            0.5,
            2,
            query,
            key,
            None,
            Mock(),
            0.1,
        )
    assert loss.item() == 2.0
    assert tnd.shape == bsnd.shape == query.shape
