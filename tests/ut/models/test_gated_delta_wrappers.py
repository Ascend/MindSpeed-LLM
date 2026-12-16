# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from mindspeed_llm.tasks.models.transformer import chunk_gated_delta_rule as chunk
from mindspeed_llm.tasks.models.transformer import flash_gated_delta_rule as flash
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


def make_inputs(dtype=torch.bfloat16, shape=(1, 4, 2, 3)):
    query = torch.ones(shape, dtype=dtype)
    key = torch.full_like(query, 2)
    value = torch.full_like(query, 3)
    gate = torch.zeros(shape[:3], dtype=dtype)
    beta = torch.full(shape[:3], 0.5, dtype=dtype)
    return query, key, value, gate, beta


def run_wrapper(entry, *args, **kwargs):
    if entry == 'chunk':
        return chunk.chunk_gated_delta_rule(*args, **kwargs)
    with patch.object(flash, 'fla_npu', object()):
        return flash.flash_gated_delta_rule(*args, **kwargs)


def test_prepare_chunk_indices_skips_empty_sequences_and_covers_tail():
    """Author: gai0718; Date: 2026-10-30; Description: variable sequence chunk assignment; Remarks: CPU."""
    assert flash.prepare_chunk_indices([0, 0, 65, 130, 140], 64) == [1, 0, 1, 1, 2, 0, 2, 1, 3, 0]
    assert not flash.prepare_chunk_indices([3, 3], 64)


def test_chunk_wrapper_rejects_mismatched_dtype_float32_and_bad_beta_rank():
    """Author: gai0718; Date: 2026-10-30; Description: fused kernel input validation; Remarks: before dispatch."""
    query, key, value, gate, beta = make_inputs(dtype=torch.float32)
    with pytest.raises(ValueError, match='they should are equal'):
        chunk.chunk_gated_delta_rule(query, key.bfloat16(), value.bfloat16(), gate.bfloat16(), beta.bfloat16())
    with pytest.raises(ValueError, match='does not support float32'):
        chunk.chunk_gated_delta_rule(query, key, value, gate, beta)
    query, key, value, gate, beta = make_inputs()
    with pytest.raises(ValueError, match='beta must be of shape'):
        chunk.chunk_gated_delta_rule(query, key, value, gate, beta[:, :, 0])


@pytest.mark.parametrize("entry", test_config["test_variable_length_entry"])
def test_variable_length_guards_reject_batch_and_initial_state_mismatch(entry):
    """Author: gai0718; Date: 2026-10-30; Description: packed sequence metadata validation; Remarks: CPU."""
    query, key, value, gate, beta = make_inputs(shape=(2, 4, 2, 3))
    args = (query, key, value, gate, beta)
    with pytest.raises(ValueError, match='batch size is expected to be 1'):
        run_wrapper(entry, *args, cu_seqlens=torch.tensor([0, 2, 4]))

    query, key, value, gate, beta = make_inputs(shape=(1, 4, 2, 3))
    args = (query, key, value, gate, beta)
    cu_seqlens = torch.tensor([0, 2, 4])
    initial_state = torch.zeros(1, 2, 3, 3, dtype=query.dtype)
    with pytest.raises(ValueError, match='number of initial states'):
        run_wrapper(entry, *args, initial_state=initial_state, cu_seqlens=cu_seqlens)


def test_chunk_wrapper_warns_on_legacy_layout_and_forwards_scale():
    """Author: gai0718; Date: 2026-10-30; Description: legacy head-first wrapper contract; Remarks: mocked kernel."""
    query, key, value, gate, beta = make_inputs()
    output, state = torch.ones_like(value), torch.ones(1, 2, 3, 3)
    function = SimpleNamespace(apply=Mock(return_value=(output, state)))
    with (
        patch.object(chunk, 'ChunkGatedDeltaRuleFunction', function),
        pytest.warns(UserWarning, match='head_first is deprecated'),
    ):
        actual, actual_state = chunk.chunk_gated_delta_rule(
            query, key, value, gate, beta, output_final_state=True, head_first=True, chunk_size=8
        )
    assert actual is output and actual_state is state
    assert function.apply.call_args.args[5] == pytest.approx(3**-0.5)


def test_flash_wrapper_requires_native_backend_before_dispatch():
    """Author: gai0718; Date: 2026-10-30; Description: native backend availability guard; Remarks: CPU."""
    args = make_inputs()
    with patch.object(flash, 'fla_npu', None), pytest.raises(ValueError, match='fla_npu is not installed'):
        flash.flash_gated_delta_rule(*args)


def test_flash_wrapper_dispatches_native_backend_and_checks_legacy_layout():
    """Author: gai0718; Date: 2026-10-30; Description: native wrapper argument forwarding; Remarks: mocked kernel."""
    query, key, value, gate, beta = make_inputs(shape=(1, 2, 4, 3))
    output, state = torch.ones_like(value), torch.ones(1, 4, 3, 3)
    function = SimpleNamespace(apply=Mock(return_value=(output, state)))
    with (
        patch.object(flash, 'fla_npu', object()),
        patch.object(flash, 'ChunkGatedDeltaRuleFunction', function),
        pytest.warns(UserWarning, match='potential format mismatch'),
    ):
        actual, actual_state = flash.flash_gated_delta_rule(query, key, value, gate, beta)
    assert actual is output and actual_state is state
    assert function.apply.call_args.args[5] == pytest.approx(3**-0.5)


def test_flash_gdn_forward_and_backward_compose_npu_ops():
    """Author: gai0718; Date: 2026-12-09; Description: Ascend flash-GDN op composition; Remarks: CPU mocked NPU ops."""
    q = torch.ones(1, 4, 2, 3, dtype=torch.bfloat16)
    k = torch.ones_like(q)
    v = torch.ones_like(q)
    g = torch.zeros(1, 4, 2, dtype=torch.bfloat16)
    beta = torch.ones(1, 4, 2, dtype=torch.bfloat16)
    cumulative = torch.zeros_like(g)
    matrix = torch.ones(1, 4, 2, 4, dtype=torch.bfloat16)
    solved = matrix
    w, u = k.transpose(1, 2), v.transpose(1, 2)
    h = q.transpose(1, 2)
    v_new = v.transpose(1, 2)
    final_state = torch.ones(1, 2, 3, 3, dtype=torch.bfloat16)
    output = q.transpose(1, 2)
    npu_ops = SimpleNamespace(
        npu_recompute_w_u_fwd=Mock(return_value=(w, u)),
        npu_chunk_gated_delta_rule_fwd_h=Mock(return_value=(h, v_new, final_state)),
        npu_chunk_fwd_o=Mock(return_value=output),
    )
    with (
        patch.object(flash, 'chunk_local_cumsum', return_value=cumulative),
        patch.object(flash, 'chunk_scaled_dot_kkt_fwd', return_value=matrix),
        patch.object(flash, 'solve_tril', return_value=solved),
        patch.object(flash.torch.ops, 'npu', npu_ops, create=True),
    ):
        actual = flash.flash_chunk_gated_delta_rule_fwd(
            q,
            k,
            v,
            g,
            beta,
            0.5,
            final_state,
            True,
            cu_seqlens=torch.tensor([0, 2, 4]),
        )

    torch.testing.assert_close(actual[0], cumulative)
    torch.testing.assert_close(actual[1], q)
    torch.testing.assert_close(actual[2], solved.transpose(1, 2))
    assert actual[3] is final_state
    npu_ops.npu_recompute_w_u_fwd.assert_called_once()
    npu_ops.npu_chunk_gated_delta_rule_fwd_h.assert_called_once()
    npu_ops.npu_chunk_fwd_o.assert_called_once()

    dq, dk, dv = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    dg, dw, dh = g.transpose(1, 2), h, h
    dh0 = final_state
    dk2, db, dg2 = dk, beta.transpose(1, 2), dg
    backward_ops = SimpleNamespace(
        npu_recompute_w_u_fwd=Mock(return_value=(w, u)),
        npu_chunk_gated_delta_rule_fwd_h=Mock(return_value=(h, v_new, final_state)),
        npu_chunk_bwd_dv_local=Mock(return_value=dv),
        npu_chunk_gated_delta_rule_bwd_dhu=Mock(return_value=(dh, dh0, dv)),
        npu_chunk_bwd_dqkwg=Mock(return_value=(dq, dk, dw, dg.float())),
        npu_prepare_wy_repr_bwd_da=Mock(return_value=matrix),
        npu_prepare_wy_repr_bwd_full=Mock(return_value=(dk2, dv, db, dg2.float())),
    )
    with (
        patch.object(flash.torch.ops, 'npu', backward_ops, create=True),
        patch.object(flash, 'chunk_local_cumsum', return_value=dg),
    ):
        gradients = flash.flash_chunk_gated_delta_rule_bwd(
            q,
            k,
            v,
            cumulative,
            beta,
            solved,
            0.5,
            final_state,
            q,
            torch.ones_like(final_state),
            cu_seqlens=torch.tensor([0, 2, 4]),
        )

    torch.testing.assert_close(gradients[0], q)
    torch.testing.assert_close(gradients[1], k)
    torch.testing.assert_close(gradients[2], v)
    backward_ops.npu_recompute_w_u_fwd.assert_called_once()
    backward_ops.npu_prepare_wy_repr_bwd_full.assert_called_once()


@pytest.mark.parametrize('normalized', [False, True])
def test_flash_gdn_autograd_tracks_l2norm_context(normalized):
    """Author: gai0718; Date: 2026-12-09; Description: flash-GDN autograd normalization; Remarks: CPU mocked kernels."""
    q = torch.ones(1, 4, 2, 3, requires_grad=True)
    k = torch.ones_like(q, requires_grad=True)
    v = torch.ones_like(q, requires_grad=True)
    g = torch.zeros(1, 4, 2)
    beta = torch.ones(1, 4, 2, requires_grad=True)
    A = torch.ones(1, 4, 2, 4)
    output = torch.ones_like(q)
    final_state = torch.ones(1, 2, 3, 3)
    ctx = SimpleNamespace(save_for_backward=Mock())

    with (
        patch.object(flash, 'l2norm_fwd', side_effect=lambda tensor: (tensor * 2, 'rstd')) as l2norm_fwd,
        patch.object(flash, 'flash_chunk_gated_delta_rule_fwd', return_value=(g, output, A, final_state)),
    ):
        actual, actual_state = flash.ChunkGatedDeltaRuleFunction.forward(
            ctx,
            q,
            k,
            v,
            g,
            beta,
            0.5,
            None,
            True,
            None,
            normalized,
            4,
        )

    assert actual.shape == output.shape and actual_state is final_state
    assert l2norm_fwd.call_count == (2 if normalized else 0)
    ctx.saved_tensors = ctx.save_for_backward.call_args.args
    gradients = tuple(torch.ones_like(tensor) for tensor in (q, k, v, g, beta))
    dh0 = torch.ones(1, 2, 3, 3)
    with (
        patch.object(
            flash,
            'flash_chunk_gated_delta_rule_bwd',
            return_value=(gradients[0], gradients[1], gradients[2], gradients[4], gradients[3], dh0),
        ),
        patch.object(flash, 'l2norm_bwd', side_effect=lambda _x, _rstd, grad: grad + 1) as l2norm_bwd,
    ):
        grads = flash.ChunkGatedDeltaRuleFunction.backward(ctx, output, final_state)

    assert len(grads) == 11 and grads[6] is dh0
    assert l2norm_bwd.call_count == (2 if normalized else 0)
