# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
"""Reference recurrence, streaming convolution, and gated normalization tests."""

import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F

from mindspeed_llm.tasks.models.transformer import chunk_gated_delta_rule as chunk_rule
from mindspeed_llm.tasks.models.transformer import qwen3_next_gated_deltanet_attention as delta
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


@pytest.mark.parametrize("length", test_config["test_chunked_delta_length"])
@pytest.mark.parametrize("normalize", test_config["test_chunked_delta_normalize"])
@pytest.mark.parametrize("has_initial", test_config["test_chunked_delta_has_initial"])
@pytest.mark.parametrize("return_state", test_config["test_chunked_delta_return_state"])
def test_chunked_delta_matches_token_recurrence(length, normalize, has_initial, return_state):
    """Author: gai0718; Date: 2026-10-27; Description: chunk/padding/state equivalence; Remarks: CPU."""
    generator = torch.Generator().manual_seed(1723)
    query = torch.randn(2, length, 2, 3, generator=generator) / 3
    key = torch.randn(query.shape, generator=generator) / 3
    value = torch.randn(2, length, 2, 4, generator=generator)
    g = -torch.rand(2, length, 2, generator=generator)
    beta = torch.rand(2, length, 2, generator=generator)
    initial = torch.randn(2, 2, 3, 4, generator=generator) / 4 if has_initial else None
    original = initial.clone() if has_initial else None
    expected, state = delta.torch_recurrent_gated_delta_rule(
        query, key, value, g, beta, initial, return_state, normalize
    )
    actual, chunk_state = delta.torch_chunk_gated_delta_rule(
        query,
        key,
        value,
        g,
        beta,
        chunk_size=4,
        initial_state=initial,
        output_final_state=return_state,
        use_qk_l2norm_in_kernel=normalize,
    )
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    if return_state:
        torch.testing.assert_close(chunk_state, state, atol=2e-6, rtol=2e-5)
    else:
        assert chunk_state is None and state is None
    if has_initial:
        torch.testing.assert_close(initial, original)


def test_recurrent_state_resumes_across_sequence_split():
    """Author: gai0718; Date: 2026-10-27; Description: decode state resume; Remarks: CPU."""
    query = torch.ones(1, 5, 1, 2) / 4
    value = torch.arange(10, dtype=torch.float32).reshape(1, 5, 1, 2)
    g, beta = torch.full((1, 5, 1), -0.2), torch.full((1, 5, 1), 0.4)
    full, final = delta.torch_recurrent_gated_delta_rule(query, query, value, g, beta, None, True)
    first, state = delta.torch_recurrent_gated_delta_rule(
        query[:, :2], query[:, :2], value[:, :2], g[:, :2], beta[:, :2], None, True
    )
    second, resumed = delta.torch_recurrent_gated_delta_rule(
        query[:, 2:], query[:, 2:], value[:, 2:], g[:, 2:], beta[:, 2:], state, True
    )
    torch.testing.assert_close(torch.cat([first, second], 1), full)
    torch.testing.assert_close(resumed, final)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_gated_norm_values_and_gradients(dtype):
    """Author: gai0718; Date: 2026-10-27; Description: gated RMSNorm; Remarks: CPU."""
    x = torch.tensor([[1.0, 2.0, -3.0, 4.0]], dtype=dtype, requires_grad=True)
    gate = torch.tensor([[-1.0, 0.0, 1.0, 2.0]], dtype=dtype, requires_grad=True)
    norm = delta.Qwen3NextRMSNormGated(4)
    actual = norm(x, gate)
    expected = (x.float() / (x.float().square().mean(-1, keepdim=True) + 1e-6).sqrt() * F.silu(gate.float())).to(dtype)
    torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
    actual.float().sum().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(gate.grad).all()
    assert norm.weight.grad is not None


@pytest.mark.parametrize('batch,length', [(1, 3), (2, 1), (2, 3)])
@pytest.mark.parametrize('masked', [False, True])
def test_padding_mask_conditions(batch, length, masked):
    """Author: gai0718; Date: 2026-10-27; Description: padding mask gates; Remarks: CPU."""
    x = torch.ones(batch, length, 2)
    mask = torch.zeros(batch, length) if masked else None
    actual = delta.apply_mask_to_padding_states(x, mask)
    expected = torch.zeros_like(x) if masked and batch > 1 and length > 1 else x
    torch.testing.assert_close(actual, expected)


def test_streaming_convolution_updates_state_and_matches_full_convolution():
    """Author: gai0718; Date: 2026-10-27; Description: streaming causal conv; Remarks: CPU."""
    x = torch.arange(12, dtype=torch.float32).reshape(1, 2, 6) / 10
    weight = torch.tensor([[0.2, -0.1, 0.4], [0.3, 0.5, -0.2]])
    bias = torch.tensor([0.1, -0.2])
    state = torch.zeros(1, 2, 3)
    first = delta.torch_causal_conv1d_update(x[:, :, :2], state, weight, bias)
    second = delta.torch_causal_conv1d_update(x[:, :, 2:], state, weight, bias)
    expected = F.silu(F.conv1d(F.pad(x, (2, 0)), weight[:, None], bias, groups=2))
    torch.testing.assert_close(torch.cat([first, second], -1), expected)
    torch.testing.assert_close(state, x[:, :, -3:])


@pytest.mark.parametrize('value_heads', [1, 2])
@pytest.mark.parametrize('length', [1, 5])
def test_complete_gated_deltanet_matches_recurrent_backend(value_heads, length):
    """Author: gai0718; Date: 2026-10-27; Description: full GDN projection/conv/norm; Remarks: CPU."""

    class Projection(torch.nn.Linear):
        def forward(self, x):
            return super().forward(x), None

    config = SimpleNamespace(
        use_flash_attn=False,
        shape_order='SBH',
        hidden_size=4,
        linear_num_value_heads=value_heads,
        linear_num_key_heads=1,
        linear_key_head_dim=2,
        linear_value_head_dim=2,
        mamba_d_conv=3,
        norm_epsilon=1e-6,
        init_method=None,
        output_layer_init_method=None,
    )
    args = SimpleNamespace(
        tensor_model_parallel_size=1, context_parallel_size=1, use_triton_gdn=False, mamba_chunk_size=4
    )

    def build(spec, inp, out, **kwargs):
        return Projection(inp, out, bias=False)

    with patch.object(delta, 'get_args', return_value=args), patch.object(delta, 'build_module', side_effect=build):
        module = delta.CustomQwen3NextGatedDeltaNetAttention(
            config, delta.CustomQwen3NextGatedDeltaNetAttentionSubmodules(), 1
        )
    reference = copy.deepcopy(module)

    def recurrent(q, k, v, **kwargs):
        kwargs.pop('chunk_size')
        return delta.torch_recurrent_gated_delta_rule(q, k, v, **kwargs)

    reference.chunk_gated_delta_rule = recurrent
    x = torch.arange(length * 2 * 4, dtype=torch.float32).reshape(length, 2, 4) / 10
    x.requires_grad_()
    ref_x = x.detach().clone().requires_grad_()
    mask = torch.ones(2, length)
    mask[-1, -1] = 0
    with patch.object(delta, 'get_args', return_value=args):
        actual, bias = module(x, attention_mask=mask)
        expected, ref_bias = reference(ref_x, attention_mask=mask)
    assert bias is None and ref_bias is None
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
    actual.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(x.grad, ref_x.grad, atol=3e-5, rtol=3e-4)
    for left, right in zip(module.parameters(), reference.parameters()):
        torch.testing.assert_close(left.grad, right.grad, atol=3e-5, rtol=3e-4)


@pytest.mark.parametrize('tp,cp', [(2, 1), (1, 2)])
def test_gated_deltanet_parallel_configuration_validation(tp, cp):
    """Author: gai0718; Date: 2026-10-27; Description: GDN parallel constraints; Remarks: CPU."""
    with (
        patch.object(
            delta, 'get_args', return_value=SimpleNamespace(tensor_model_parallel_size=tp, context_parallel_size=cp)
        ),
        pytest.raises(AssertionError, match='does not support tensor parallel'),
    ):
        delta.CustomQwen3NextGatedDeltaNetAttention(
            SimpleNamespace(), delta.CustomQwen3NextGatedDeltaNetAttentionSubmodules(), 1
        )


def test_chunk_gated_delta_rule_forward_and_backward_compose_triton_stages():
    """Author: gai0718; Date: 2026-12-09; Description: Triton chunk composition; Remarks: CPU mocked kernels."""
    q = torch.ones(1, 4, 2, 3)
    k = torch.ones_like(q)
    v = torch.ones_like(q)
    g = torch.zeros(1, 4, 2)
    beta = torch.ones(1, 4, 2)
    cumulative = torch.full_like(g, -1.0)
    matrix = torch.ones(1, 4, 2, 4)
    solved = matrix.to(q.dtype)
    w, u = k.clone(), v.clone()
    h = torch.ones_like(q)
    v_new = torch.ones_like(v)
    final_state = torch.ones(1, 2, 3, 3)
    output = torch.ones_like(q)

    with (
        patch.object(chunk_rule, 'chunk_local_cumsum', return_value=cumulative) as cumsum,
        patch.object(chunk_rule, 'chunk_scaled_dot_kkt_fwd', return_value=matrix),
        patch.object(chunk_rule, 'solve_tril', return_value=solved),
        patch.object(chunk_rule, 'recompute_w_u_fwd', return_value=(w, u)) as recompute,
        patch.object(chunk_rule, 'chunk_gated_delta_rule_fwd_h', return_value=(h, v_new, final_state)) as forward_state,
        patch.object(chunk_rule, 'chunk_fwd_o', return_value=output),
    ):
        actual = chunk_rule.chunk_gated_delta_rule_fwd(
            q, k, v, g, beta, 0.5, final_state, True, cu_seqlens=torch.tensor([0, 4])
        )

    assert actual == (cumulative, output, solved, final_state)
    cumsum.assert_called_once()
    recompute.assert_called_once()
    forward_state.assert_called_once()

    dq, dk = torch.ones_like(q), torch.ones_like(k)
    dw, dg = torch.ones_like(w), torch.ones_like(g, dtype=torch.float32)
    dh, dh0, local_dv = torch.ones_like(q), torch.ones_like(final_state), torch.ones_like(v)
    dk2, db, dg2 = torch.ones_like(k), torch.ones_like(beta), torch.ones_like(dg)
    with (
        patch.object(chunk_rule, 'recompute_w_u_fwd', return_value=(w, u)),
        patch.object(chunk_rule, 'chunk_gated_delta_rule_fwd_h', return_value=(h, v_new, None)),
        patch.object(chunk_rule, 'chunk_bwd_dv_local', return_value=local_dv),
        patch.object(chunk_rule, 'chunk_gated_delta_rule_bwd_dhu', return_value=(dh, dh0, local_dv)),
        patch.object(chunk_rule, 'chunk_bwd_dqkwg', return_value=(dq, dk, dw, dg)),
        patch.object(chunk_rule, 'prepare_wy_repr_bwd', return_value=(dk2, local_dv, db, dg2)),
        patch.object(chunk_rule, 'chunk_local_cumsum', return_value=dg) as reverse_cumsum,
    ):
        gradients = chunk_rule.chunk_gated_delta_rule_bwd(
            q,
            k,
            v,
            cumulative,
            beta,
            solved,
            0.5,
            final_state,
            output,
            torch.ones_like(final_state),
            cu_seqlens=torch.tensor([0, 4]),
        )

    assert gradients == (dq, dk, local_dv, db, dg, dh0)
    reverse_cumsum.assert_called_once()


def test_chunk_gated_delta_rule_backward_rejects_non_fp32_gate_gradient():
    """Author: gai0718; Date: 2026-12-09; Description: gate gradient dtype validation; Remarks: CPU mocked kernels."""
    q = torch.ones(1, 2, 1, 2)
    k = torch.ones_like(q)
    v = torch.ones_like(q)
    g = torch.zeros(1, 2, 1)
    beta = torch.ones(1, 2, 1)
    A = torch.ones(1, 2, 1, 2)
    dg = torch.ones_like(g, dtype=torch.float16)
    with (
        patch.object(chunk_rule, 'recompute_w_u_fwd', return_value=(k, v)),
        patch.object(chunk_rule, 'chunk_gated_delta_rule_fwd_h', return_value=(q, v, None)),
        patch.object(chunk_rule, 'chunk_bwd_dv_local', return_value=v),
        patch.object(chunk_rule, 'chunk_gated_delta_rule_bwd_dhu', return_value=(q, None, v)),
        patch.object(chunk_rule, 'chunk_bwd_dqkwg', return_value=(q, k, q, dg)),
        patch.object(chunk_rule, 'prepare_wy_repr_bwd', return_value=(k, v, beta, dg)),
        patch.object(chunk_rule, 'chunk_local_cumsum', return_value=dg),
    ):
        with pytest.raises(ValueError, match='should be float32'):
            chunk_rule.chunk_gated_delta_rule_bwd(q, k, v, g, beta, A, 0.5, None, q, None)


@pytest.mark.parametrize('normalized', [False, True])
def test_chunk_gated_delta_rule_autograd_tracks_l2norm_context(normalized):
    """Author: gai0718; Date: 2026-12-09; Description: autograd context and normalized gradients; Remarks: CPU mocked kernels."""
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
        patch.object(chunk_rule, 'l2norm_fwd', side_effect=lambda tensor: (tensor * 2, 'rstd')) as l2norm_fwd,
        patch.object(
            chunk_rule,
            'chunk_gated_delta_rule_fwd',
            return_value=(g, output, A, final_state),
        ),
    ):
        actual, actual_state = chunk_rule.ChunkGatedDeltaRuleFunction.forward(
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
            chunk_rule,
            'chunk_gated_delta_rule_bwd',
            return_value=(gradients[0], gradients[1], gradients[2], gradients[4], gradients[3], dh0),
        ),
        patch.object(chunk_rule, 'l2norm_bwd', side_effect=lambda _x, _rstd, grad: grad + 1) as l2norm_bwd,
    ):
        grads = chunk_rule.ChunkGatedDeltaRuleFunction.backward(ctx, output, final_state)

    assert len(grads) == 11 and grads[6] is dh0
    assert l2norm_bwd.call_count == (2 if normalized else 0)
