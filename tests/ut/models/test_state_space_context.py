# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
"""Context-parallel SSM custom autograd communication contracts."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from mindspeed_llm.tasks.models.ssm import state_space_context_parallel as cp_ssm
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


class Work:
    def wait(self):
        return None


@pytest.mark.parametrize("with_bias", test_config["test_sequence_parallel_conv_with_bias"])
def test_sequence_parallel_conv_forward_and_backward_match_reference(with_bias):
    """Author: gai0718; Date: 2026-10-29; Description: causal shard conv and dt gradients; Remarks: CPU mock collective."""
    x = torch.tensor([[[0.2, 0.4], [0.3, -0.2], [0.5, 0.1]]])
    dt = torch.tensor([[[0.1, -0.1], [0.2, 0.3], [-0.3, 0.4]]], requires_grad=True)
    weight = torch.tensor([[[0.2, -0.3, 0.4]], [[-0.1, 0.5, 0.2]]], requires_grad=True)
    bias = torch.tensor([0.05, -0.02], requires_grad=True) if with_bias else None
    dt_bias = torch.tensor([0.2, -0.1], requires_grad=True)

    def gather_tail(tail, group, size):
        gathered = torch.stack([torch.zeros_like(tail), tail], 0)
        return Work(), gathered

    def reduce_scatter(output, source, **kwargs):
        output.copy_(source.reshape(2, *output.shape).sum(0))
        return Work()

    with (
        patch.object(cp_ssm, 'allgather_async', side_effect=gather_tail),
        patch.object(cp_ssm.dist, 'reduce_scatter_tensor', side_effect=reduce_scatter),
    ):
        actual, actual_dt = cp_ssm.SequenceParallelConvFunction.apply(
            x, dt, weight, bias, dt_bias, 'cp', 2, 0, 3, 2, 2, 4, 1
        )

    reference_x = x.detach().clone()
    reference_dt = dt.detach().clone().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    reference_bias = bias.detach().clone().requires_grad_() if with_bias else None
    reference_dt_bias = dt_bias.detach().clone().requires_grad_()
    expected = F.silu(
        F.conv1d(F.pad(reference_x.transpose(1, 2), (2, 0)), reference_weight, reference_bias, groups=2).transpose(1, 2)
    )
    expected_dt = F.softplus(reference_dt + reference_dt_bias)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_dt, expected_dt)
    grad_x = torch.arange(actual.numel(), dtype=actual.dtype).reshape_as(actual) / 10
    grad_dt = torch.full_like(actual_dt, 0.7)
    torch.autograd.backward((actual, actual_dt), (grad_x, grad_dt))
    torch.autograd.backward((expected, expected_dt), (grad_x, grad_dt))
    for actual_tensor, expected_tensor in [
        (dt, reference_dt),
        (weight, reference_weight),
        (dt_bias, reference_dt_bias),
    ]:
        torch.testing.assert_close(actual_tensor.grad, expected_tensor.grad)
    if with_bias:
        torch.testing.assert_close(bias.grad, reference_bias.grad)


@pytest.mark.parametrize("cp_size", test_config["test_ssd_overlap_cp_size"])
def test_ssd_overlap_autograd_local_and_gathered_paths(cp_size):
    """Author: gai0718; Date: 2026-10-29; Description: SSD diagonal block gradients and gathers; Remarks: CPU mocked collectives."""
    torch.manual_seed(1729)
    local_decay = torch.rand(1, 2).bfloat16().requires_grad_()
    local_state = torch.rand(1, 2, 2, 3).bfloat16().requires_grad_()
    C = torch.rand(2, 2, 3).bfloat16().requires_grad_()
    B = torch.rand(2, 3, 2).bfloat16().requires_grad_()
    x = torch.rand(1, 1, 2, 2, 2).bfloat16().requires_grad_()
    A = -torch.rand(1, 2, 1, 2)
    A.requires_grad_()
    A_cumsum = A.detach().clone().requires_grad_()

    def segmented(values):
        size = values.size(-1)
        result = values.new_zeros(*values.shape, size)
        for row in range(size):
            for column in range(row):
                result[..., row, column] = values[..., column + 1 : row + 1].sum(-1)
            result[..., row, row + 1 :] = -torch.inf
        return result

    def gather(value, group, size):
        if size == 1:
            return None, value
        return Work(), torch.stack([value, value * 0.5], 0)

    def scatter(output, source, **kwargs):
        output.copy_(source.reshape(2, *output.shape).sum(0))
        return Work()

    with (
        patch.object(cp_ssm, 'allgather_async', side_effect=gather),
        patch.object(cp_ssm.dist, 'reduce_scatter_tensor', side_effect=scatter),
    ):
        ld, states, diagonal, decay = cp_ssm.SSDAllgatherOverlapFn.apply(
            local_decay, local_state, C, B, x, A, A_cumsum, 'cp', cp_size, segmented, torch.device('cpu')
        )
        weights = tuple(torch.ones_like(value) for value in (ld, states, diagonal, decay))
        torch.autograd.backward((ld, states, diagonal, decay), weights)
    expected_decay_shape = (1, 2) if cp_size == 1 else (cp_size, 1, 2)
    expected_state_shape = (1, 2, 2, 3) if cp_size == 1 else (cp_size, 1, 2, 2, 3)
    assert ld.shape == expected_decay_shape
    assert states.shape == expected_state_shape
    assert diagonal.shape == (1, 1, 2, 2, 2)
    assert decay.shape == (1, 2, 1, 2)
    assert torch.isfinite(diagonal).all() and torch.isfinite(decay).all()
    for tensor in (local_decay, local_state, C, B, x, A, A_cumsum):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


def test_empty_gather_returns_original_tensor():
    """Author: gai0718; Date: 2026-10-29; Description: single-rank all-gather fast path; Remarks: CPU."""
    tensor = torch.ones(2, 3)
    work, output = cp_ssm.allgather_async(tensor, None, 1)
    assert work is None and output is tensor
