# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Regression tests for FSDPTurbo grouped matmul in the FSDP2 expert dispatcher."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from mindspeed_llm.fsdp2.distributed.expert_parallel import dispatcher


@pytest.mark.parametrize("fused, counts", [(True, [2, 1, 2]), (False, [2, 0, 3])])
def test_expert_projections(fused, counts):
    """Check both projections and gradients, including the eager fallback for an empty expert."""
    x = torch.linspace(-1, 1, 15).reshape(5, 3).requires_grad_()
    gate_up = torch.linspace(-1, 1, 36).reshape(3, 4, 3).requires_grad_()
    down = torch.linspace(-1, 1, 18).reshape(3, 3, 2).requires_grad_()
    op = "grouped_matmul" if fused else "grouped_matmul_eager"
    with patch.object(dispatcher, op, wraps=getattr(dispatcher, op)) as matmul:
        actual = dispatcher.experts_computation(x, torch.tensor(counts), gate_up, down, F.silu, None, fused)
    assert matmul.call_count == 2

    outputs = []
    for tokens, up_weight, down_weight in zip(x.split(counts), gate_up, down):
        gate, up = (tokens @ up_weight.T).chunk(2, dim=-1)
        outputs.append((F.silu(gate) * up) @ down_weight.T)
    expected = torch.cat(outputs)
    torch.testing.assert_close(actual, expected)
    params = (x, gate_up, down)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), params), torch.autograd.grad(expected.sum(), params))
