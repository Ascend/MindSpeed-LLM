# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
"""Manifold hyperconnections: Sinkhorn normalization, residual mixing, and dispatch."""

from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from mindspeed_llm.tasks.models.transformer.deepseek4 import mhc
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


@pytest.mark.parametrize("width", test_config["test_sinkhorn_gates_width"])
def test_sinkhorn_gates_and_doubly_stochastic_mixing(width):
    """Author: gai0718; Date: 2026-10-27; Description: Sinkhorn normalization/gradients; Remarks: CPU."""
    features = (2 + width) * width
    generator = torch.Generator().manual_seed(1723)
    mixes = torch.randn(2, 3, features, generator=generator, requires_grad=True)
    scale = torch.tensor([0.3, 0.4, 0.5], requires_grad=True)
    base = torch.randn(features, generator=generator, requires_grad=True)
    pre, post, combination = mhc.torch_hc_split_sinkhorn(mixes, scale, base, width, 30)
    torch.testing.assert_close(pre, (mixes[..., :width] * scale[0] + base[:width]).sigmoid() + 1e-6)
    torch.testing.assert_close(post, 2 * (mixes[..., width : 2 * width] * scale[1] + base[width : 2 * width]).sigmoid())
    torch.testing.assert_close(combination.sum(-1), torch.ones(2, 3, width), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(combination.sum(-2), torch.ones(2, 3, width), atol=1e-5, rtol=1e-5)
    assert (combination > 0).all()
    (pre.sum() + post.sum() + combination.square().sum()).backward()
    assert torch.isfinite(mixes.grad).all()
    assert torch.isfinite(scale.grad).all()


@pytest.mark.parametrize("field", test_config["test_sinkhorn_validation_field"])
def test_sinkhorn_validates_shapes_and_epsilon(field):
    """Author: gai0718; Date: 2026-10-27; Description: Sinkhorn input validation; Remarks: CPU."""
    mixes, scale, base, eps = torch.zeros(1, 2, 24), torch.ones(3), torch.zeros(24), 1e-6
    if field == 'mixes':
        mixes = mixes[0]
    elif field == 'scale':
        scale = torch.ones(2)
    elif field == 'base':
        base = torch.zeros(23)
    else:
        eps = 0
    with pytest.raises(AssertionError):
        mhc.torch_hc_split_sinkhorn(mixes, scale, base, eps=eps)


def make_mhc(position='attn', enabled=True):
    args = SimpleNamespace(
        hc_eps=1e-6,
        use_triton_mhc=False,
        use_fused_mhc=False,
        hc_mult=2,
        hidden_size=3,
        hc_sinkhorn_iters=20,
        norm_epsilon=1e-5,
        enable_mhc=enabled,
    )
    config = SimpleNamespace(use_cpu_initialization=True, init_method=lambda x: None)
    with (
        patch.object(mhc, 'get_args', return_value=args),
        patch.object(
            mhc, 'build_module', side_effect=lambda cls, inp, out, **kw: torch.nn.Linear(inp, out, bias=False)
        ),
    ):
        obj = mhc.MHC(config, mhc.MHCSubmodules(), position, 1)
    return obj


@pytest.mark.parametrize('position', ['attn', 'mlp', 'head'])
def test_zero_initialized_mhc_gates_and_residuals(position):
    """Author: gai0718; Date: 2026-10-27; Description: pre/post/head mixing; Remarks: CPU."""
    obj = make_mhc(position)
    hidden = torch.arange(24, dtype=torch.float32).reshape(4, 1, 2, 3).requires_grad_()
    expected = (0.5 + 1e-6) * hidden.sum(2)
    if position == 'head':
        actual = obj(hidden, mhc_stage='head')
    else:
        actual, post, combination = obj(hidden, mhc_stage='pre')
        torch.testing.assert_close(post, torch.ones(4, 1, 2))
        torch.testing.assert_close(combination, torch.full((4, 1, 2, 2), 0.5), atol=2e-6, rtol=1e-5)
        output = obj(actual, mhc_stage='post', residual=hidden, post=post, comb=combination)
        reference = actual.unsqueeze(2) + hidden.mean(2, keepdim=True)
        torch.testing.assert_close(output, reference.expand_as(hidden), atol=3e-5, rtol=1e-5)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert torch.isfinite(hidden.grad).all()
    assert obj(hidden, mhc_stage='identity') is hidden
    with pytest.raises(AssertionError, match='Invalid mhc_stage'):
        obj(hidden, mhc_stage='invalid')


def test_disabled_mhc_and_add_bias():
    """Author: gai0718; Date: 2026-10-27; Description: identity/bias adapters; Remarks: CPU."""
    x = torch.ones(2, 1, 3)
    obj = make_mhc(enabled=False)
    assert obj(x, mhc_stage='pre') is x
    assert mhc.hc_repeat(x, False) is x
    torch.testing.assert_close(mhc.hc_repeat(x, True, 2), x.unsqueeze(2).expand(2, 1, 2, 3))
    assert mhc.get_add_op_with_bias()((x, None)) is x
    torch.testing.assert_close(mhc.get_add_op_with_bias()((x, torch.ones(3))), x + 1)


@pytest.mark.parametrize(
    'training,fused,position,mtp,recompute,expected_pre,expected_post',
    [
        (True, True, 'attn', False, True, True, True),
        (True, True, 'mlp', False, True, True, False),
        (False, True, 'attn', False, True, False, False),
        (True, False, 'attn', False, True, False, False),
        (True, True, 'attn', True, True, False, False),
        (True, True, 'attn', False, False, False, False),
    ],
)
def test_recompute_gate_conditions(training, fused, position, mtp, recompute, expected_pre, expected_post):
    """Author: gai0718; Date: 2026-10-27; Description: recompute eligibility; Remarks: CPU."""
    obj = make_mhc(position)
    obj.train(training)
    obj.use_fused_mhc, obj.is_mtp_layer = fused, mtp
    with patch.object(mhc, 'get_args', return_value=SimpleNamespace(mhc_recompute=recompute)):
        assert obj._should_recompute_mhc_pre_ascend() == expected_pre
        assert obj._should_recompute_mhc_post_ascend() == expected_post


@pytest.mark.parametrize(
    'overlap,recompute_attention,cloned', [(False, False, False), (True, False, True), (True, True, False)]
)
def test_overlap_recompute_preserves_transient_inputs(overlap, recompute_attention, cloned):
    """Author: gai0718; Date: 2026-10-27; Description: transient tensor preservation; Remarks: CPU."""
    obj = make_mhc()
    x = torch.ones(2, requires_grad=True)
    args = SimpleNamespace(moe_fb_overlap=overlap, recompute_csa_attention=recompute_attention)
    with patch.object(mhc, 'get_args', return_value=args):
        output, residual, post, combination = obj._mhc_post_ascend_recompute_inputs(x, x, x, x)
    assert (output is not x) == cloned
    torch.testing.assert_close(output, x)
    assert residual is x and post is x and combination is x


@pytest.mark.parametrize('requires_grad', [False, True])
def test_discard_pre_checkpoint_registers_only_differentiable_hook(requires_grad):
    """Author: gai0718; Date: 2026-10-27; Description: recompute hook lifecycle; Remarks: CPU."""
    obj = make_mhc()
    pre, post = Mock(), Mock()
    obj.mhc_pre_ascend_checkpoint, obj.mhc_post_ascend_checkpoint = pre, post
    tensor = torch.ones(1, requires_grad=requires_grad)
    obj.discard_mhc_pre_ascend_output(tensor)
    obj.discard_mhc_post_ascend_output(tensor)
    assert pre.discard_output_and_register_recompute.call_count == int(requires_grad)
    post.discard_output_and_register_recompute.assert_called_once_with(tensor)
    assert obj.mhc_pre_ascend_checkpoint is None and obj.mhc_post_ascend_checkpoint is None


@pytest.mark.parametrize('model_type', ['encoder_or_decoder', 'encoder_and_decoder'])
@pytest.mark.parametrize('sequence_parallel', [False, True])
@pytest.mark.parametrize(
    'inside_encoder,xattn,enabled', [(True, False, True), (False, True, True), (False, False, False)]
)
def test_pipeline_tensor_shapes_follow_parallel_and_mhc_modes(
    model_type, sequence_parallel, inside_encoder, xattn, enabled
):
    """Author: gai0718; Date: 2026-10-29; Description: PP send tensor metadata; Remarks: mocked pipeline ranks."""
    from megatron.core.enums import ModelType

    model = ModelType.encoder_and_decoder if model_type == 'encoder_and_decoder' else ModelType.encoder_or_decoder
    config = SimpleNamespace(sequence_parallel=sequence_parallel, hidden_size=12)
    args = SimpleNamespace(enable_mhc=enabled, hc_mult=3)
    with (
        patch.object(mhc, 'get_args', return_value=args),
        patch.object(mhc.parallel_state, 'get_context_parallel_world_size', return_value=2),
        patch.object(mhc.parallel_state, 'get_tensor_model_parallel_world_size', return_value=3),
        patch.object(mhc.parallel_state, 'is_inside_encoder', return_value=inside_encoder),
        patch.object(mhc.parallel_state, 'is_inside_decoder', return_value=not inside_encoder),
    ):
        actual = mhc.get_tensor_shapes_in_mhc(
            rank=1,
            model_type=model,
            seq_length=48,
            micro_batch_size=2,
            decoder_seq_length=24,
            config=config,
            encoder_decoder_xattn=xattn,
        )
    seq = 8 if sequence_parallel else 24
    dec = 4 if sequence_parallel else 12
    if model == ModelType.encoder_and_decoder:
        if inside_encoder and not xattn:
            expected = [(seq, 2, 12)]
        elif xattn:
            expected = [(dec, 2, 12), (seq, 2, 12)]
        else:
            expected = [(dec, 2, 12)]
    elif enabled:
        expected = [(seq, 2, 3, 12)]
    else:
        expected = [(seq, 2, 12)]
    assert actual == expected


def test_fused_mhc_recompute_paths_checkpoint_and_restore_output():
    """Author: gai0718; Date: 2026-10-30; Description: fused pre/post checkpoint lifecycle; Remarks: CPU mocks."""
    obj = make_mhc(position='attn')
    obj.use_fused_mhc = True
    obj.train()
    hidden = torch.ones(2, 1, 2, 3, requires_grad=True)
    pre_outputs = (hidden.mean(2), torch.ones(2, 1, 2), torch.ones(2, 1, 2, 2))
    handler = SimpleNamespace(checkpoint=lambda fn, *args: fn(*args), discard_output_and_register_recompute=Mock())
    args = SimpleNamespace(mhc_recompute=True, moe_fb_overlap=True, recompute_csa_attention=False)
    with (
        patch.object(mhc, 'get_args', return_value=args),
        patch.object(mhc.tensor_parallel, 'CheckpointWithoutOutput', return_value=handler),
        patch.object(mhc, 'mhc_pre_sinkhorn_ascend', return_value=pre_outputs),
    ):
        actual_pre = obj(hidden, mhc_stage='pre')
        assert obj.mhc_pre_ascend_checkpoint is handler
        obj.discard_mhc_pre_ascend_output(hidden)
    handler.discard_output_and_register_recompute.assert_called_once_with(hidden)
    torch.testing.assert_close(actual_pre[0], pre_outputs[0])

    post = torch.ones(2, 1, 2)
    combination = torch.ones(2, 1, 2, 2)
    x = torch.ones(2, 1, 3)
    with (
        patch.object(mhc, 'get_args', return_value=args),
        patch.object(mhc.tensor_parallel, 'CheckpointWithoutOutput', return_value=handler),
        patch.object(mhc, 'mhc_post_ascend', return_value=hidden) as post_ascend,
    ):
        actual_post = obj(x, mhc_stage='post', residual=hidden, post=post, comb=combination)
    assert post_ascend.call_args.args[0] is not x
    torch.testing.assert_close(post_ascend.call_args.args[0], x)
    assert post_ascend.call_args.args[1] is hidden
    assert post_ascend.call_args.args[2] is post
    assert post_ascend.call_args.args[3] is combination
    assert actual_post is hidden
    assert obj.mhc_post_ascend_checkpoint is handler


def test_interleaved_mhc_schedule_runs_warmup_steady_and_cooldown():
    """Author: gai0718; Date: 2026-12-09; Description: interleaved MHC 1F1B schedule; Remarks: CPU mocked P2P."""
    from megatron.core.enums import ModelType

    class Chunk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

    model = [Chunk(), Chunk()]
    data_iterator = [iter(()), iter(())]
    param_sync = [Mock(), Mock()]
    finalize = Mock()
    config = SimpleNamespace(
        overlap_p2p_comm=False,
        batch_p2p_comm=False,
        overlap_p2p_comm_warmup_flush=False,
        finalize_model_grads_func=finalize,
        timers=None,
        barrier_with_L1_time=False,
        no_sync_func=None,
        grad_sync_func=None,
        param_sync_func=param_sync,
        microbatch_group_size_per_vp_stage=2,
        sequence_parallel=False,
        num_microbatches_with_partial_activation_checkpoints=1,
        deallocate_pipeline_outputs=False,
        hidden_size=4,
        calculate_per_token_loss=True,
        enable_cuda_graph=False,
    )
    args = SimpleNamespace(enable_mhc=True, hc_mult=2)
    tensor = torch.ones(1, requires_grad=True)
    p2p_tensor = torch.ones(1, requires_grad=True)
    with ExitStack() as stack:
        stack.enter_context(patch.object(mhc, 'get_args', return_value=args))
        stack.enter_context(patch.object(mhc, 'get_model_config', return_value=config))
        stack.enter_context(patch.object(mhc, 'get_model_type', return_value=ModelType.encoder_or_decoder))
        stack.enter_context(patch.object(mhc, 'get_pp_rank_microbatches', return_value=(4, False, 2, 2)))
        stack.enter_context(patch.object(mhc, 'get_schedule_table', return_value=[(0, 0), (1, 0), (0, 1), (1, 1)]))
        stack.enter_context(patch.object(mhc, 'clear_embedding_activation_buffer', return_value='embedding'))
        finish_embedding = stack.enter_context(patch.object(mhc, 'finish_embedding_wgrad_compute'))
        stack.enter_context(patch.object(mhc, 'check_first_val_step', return_value=False))
        forward = stack.enter_context(patch.object(mhc, 'forward_step', return_value=(tensor, 1)))
        backward = stack.enter_context(patch.object(mhc, 'backward_step', return_value=tensor))
        deallocate = stack.enter_context(patch.object(mhc, 'deallocate_output_tensor'))
        stack.enter_context(patch.object(mhc.parallel_state, 'get_pipeline_model_parallel_world_size', return_value=2))
        stack.enter_context(patch.object(mhc.parallel_state, 'get_pipeline_model_parallel_rank', return_value=0))
        stack.enter_context(patch.object(mhc.parallel_state, 'get_context_parallel_world_size', return_value=1))
        stack.enter_context(patch.object(mhc.parallel_state, 'get_tensor_model_parallel_world_size', return_value=1))
        stack.enter_context(patch.object(mhc.parallel_state, 'is_pipeline_first_stage', return_value=True))
        stack.enter_context(patch.object(mhc.parallel_state, 'is_pipeline_last_stage', return_value=False))
        stack.enter_context(patch.object(mhc.parallel_state, 'set_virtual_pipeline_model_parallel_rank'))
        stack.enter_context(patch.object(mhc.p2p_communication, 'recv_forward', return_value=p2p_tensor))
        stack.enter_context(patch.object(mhc.p2p_communication, 'send_forward_recv_forward', return_value=p2p_tensor))
        stack.enter_context(
            patch.object(
                mhc.p2p_communication,
                'send_forward_backward_recv_forward_backward',
                return_value=(p2p_tensor, p2p_tensor),
            )
        )
        stack.enter_context(patch.object(mhc.p2p_communication, 'recv_backward', return_value=p2p_tensor))
        stack.enter_context(patch.object(mhc.p2p_communication, 'send_backward_recv_backward', return_value=p2p_tensor))
        stack.enter_context(patch.object(torch.Tensor, 'cuda', lambda value: value))
        result = mhc.forward_backward_pipelining_with_interleaving_in_mhc(
            forward_step_func=Mock(),
            data_iterator=data_iterator,
            model=model,
            num_microbatches=2,
            seq_length=8,
            micro_batch_size=1,
        )
    assert result == []
    assert forward.call_count == 4
    assert backward.call_count == 4
    assert deallocate.call_count >= 4
    assert all(func.call_count >= 1 for func in param_sync)
    finalize.assert_called_once()
    finish_embedding.assert_called_once_with(config, 'embedding')


def test_interleaved_mhc_schedule_overlaps_p2p_and_flushes_handles():
    """Author: gai0718; Date: 2026-12-09; Description: overlapped MHC pipeline schedule; Remarks: CPU mocked handles."""
    from megatron.core.enums import ModelType

    class Chunk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

    model = [Chunk(), Chunk()]
    config = SimpleNamespace(
        overlap_p2p_comm=True,
        batch_p2p_comm=False,
        overlap_p2p_comm_warmup_flush=True,
        finalize_model_grads_func=None,
        timers=None,
        barrier_with_L1_time=False,
        no_sync_func=None,
        grad_sync_func=None,
        param_sync_func=None,
        microbatch_group_size_per_vp_stage=2,
        sequence_parallel=False,
        num_microbatches_with_partial_activation_checkpoints=None,
        deallocate_pipeline_outputs=False,
        hidden_size=4,
        calculate_per_token_loss=False,
        enable_cuda_graph=False,
    )
    args = SimpleNamespace(enable_mhc=True, hc_mult=2)
    tensor = torch.ones(1, requires_grad=True)
    p2p_tensor = torch.ones(1, requires_grad=True)
    backward_calls = {'count': 0}

    def backward_comm(*_args, recv_next, **_kwargs):
        backward_calls['count'] += 1
        call = backward_calls['count']
        if call == 6:
            return p2p_tensor, {}
        handles = {'send_prev': Mock()}
        if call <= 4:
            handles['recv_next'] = Mock()
        return p2p_tensor, handles

    with ExitStack() as stack:
        stack.enter_context(patch.object(mhc, 'get_args', return_value=args))
        stack.enter_context(patch.object(mhc, 'get_model_config', return_value=config))
        stack.enter_context(patch.object(mhc, 'get_model_type', return_value=ModelType.encoder_or_decoder))
        stack.enter_context(patch.object(mhc, 'get_pp_rank_microbatches', return_value=(4, False, 2, 2)))
        stack.enter_context(patch.object(mhc, 'get_schedule_table', return_value=[(0, 0), (1, 0), (0, 1), (1, 1)]))
        stack.enter_context(patch.object(mhc, 'check_first_val_step', return_value=False))
        forward = stack.enter_context(patch.object(mhc, 'forward_step', return_value=(tensor, 1)))
        backward = stack.enter_context(patch.object(mhc, 'backward_step', return_value=tensor))
        stack.enter_context(patch.object(mhc, 'deallocate_output_tensor'))
        stack.enter_context(patch.object(mhc.parallel_state, 'get_pipeline_model_parallel_world_size', return_value=2))
        stack.enter_context(patch.object(mhc.parallel_state, 'get_pipeline_model_parallel_rank', return_value=0))
        stack.enter_context(patch.object(mhc.parallel_state, 'get_context_parallel_world_size', return_value=1))
        stack.enter_context(patch.object(mhc.parallel_state, 'get_tensor_model_parallel_world_size', return_value=1))
        stack.enter_context(patch.object(mhc.parallel_state, 'is_pipeline_first_stage', return_value=True))
        stack.enter_context(patch.object(mhc.parallel_state, 'is_pipeline_last_stage', return_value=False))
        stack.enter_context(patch.object(mhc.parallel_state, 'set_virtual_pipeline_model_parallel_rank'))
        stack.enter_context(patch.object(mhc.p2p_communication, 'recv_forward', return_value=p2p_tensor))
        stack.enter_context(
            patch.object(
                mhc.p2p_communication,
                'send_forward_recv_forward',
                return_value=(p2p_tensor, {'send_next': Mock()}),
            )
        )
        stack.enter_context(
            patch.object(mhc.p2p_communication, 'send_backward_recv_backward', side_effect=backward_comm)
        )
        stack.enter_context(patch.object(torch.Tensor, 'cuda', lambda value: value))
        result = mhc.forward_backward_pipelining_with_interleaving_in_mhc(
            forward_step_func=Mock(),
            data_iterator=[iter(()), iter(())],
            model=model,
            num_microbatches=2,
            seq_length=8,
            micro_batch_size=1,
        )
    assert result == []
    assert forward.call_count == 4
    assert backward.call_count == 4
    assert backward_calls['count'] == 7
