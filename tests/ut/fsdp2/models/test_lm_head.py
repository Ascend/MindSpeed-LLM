# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""LM heads must preserve ordinary linear outputs and loss-context gradients."""

from pathlib import Path

import pytest
import torch
from torch import nn

from mindspeed_llm.fsdp2.models.common.modules import LMHead
from mindspeed_llm.fsdp2.models.qwen3.modules import Qwen3LMHead
from tests.test_tools.utils import create_testconfig


@pytest.fixture(autouse=True)
def deterministic_seed():
    """Do not leak RNG changes into other CI tests."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1728)
        yield


class TestLmHead:
    """Validate lm head behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, head_name, bias, dtype", test_config["test_linear_and_loss_context"])
    def test_linear_and_loss_context(self, label, head_name, bias, dtype):
        """Description: compare forward and backward with an independent linear reference."""
        head_cls = {'common': LMHead, 'qwen3': Qwen3LMHead}[head_name]
        head = head_cls(4, 7, bias=bias).to(getattr(torch, dtype))
        reference = nn.Linear(4, 7, bias=bias).to(getattr(torch, dtype))
        reference.load_state_dict(head.state_dict())
        x = torch.randn(2, 3, 4, dtype=getattr(torch, dtype), requires_grad=True)
        y = x.detach().clone().requires_grad_()
        logits, loss = head(x)
        assert loss is None
        torch.testing.assert_close(logits, reference(y))
        calls = []

        def loss_ctx(hidden, weight, offset):
            calls.append((hidden, weight, offset))
            return torch.nn.functional.linear(hidden, weight, offset).square().mean()  # pylint: disable=not-callable

        logits, loss = head(x, loss_ctx=loss_ctx)
        assert logits is None
        assert calls[0][0] is x and calls[0][1] is head.weight and calls[0][2] is head.bias
        loss.backward()
        reference(y).square().mean().backward()
        torch.testing.assert_close(x.grad, y.grad)
        torch.testing.assert_close(head.weight.grad, reference.weight.grad)
        if bias:
            torch.testing.assert_close(head.bias.grad, reference.bias.grad)
