# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Fusion wrapper contracts using CPU reference kernels (not NPU kernel accuracy tests)."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from mindspeed_llm.fsdp2.models.common import fusions
from tests.test_tools.utils import create_testconfig


@pytest.fixture(autouse=True)
def deterministic_seed():
    """Do not leak RNG changes into other CI tests."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1728)
        yield


class TestFusions:
    """Validate fusions behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, epsilon", test_config["test_rmsnorm"])
    def test_rmsnorm(self, label, monkeypatch, epsilon):
        """Description: pass weight/epsilon to the vendor operation and select its first output."""
        x = torch.randn(2, 3, 4)
        weight = nn.Parameter(torch.randn(4))
        expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + epsilon) * weight
        kernel = Mock(return_value=(expected, torch.zeros(1)))
        monkeypatch.setattr(fusions, 'torch_npu', SimpleNamespace(npu_rms_norm=kernel), raising=False)
        result = fusions.fused_rmsnorm_forward(SimpleNamespace(weight=weight, variance_epsilon=epsilon), x)
        assert result is expected
        kernel.assert_called_once_with(x, weight, epsilon=epsilon)

    @pytest.mark.parametrize("label, unsqueeze_dim", test_config["test_rotary"])
    def test_rotary(self, label, monkeypatch, unsqueeze_dim):
        """Description: broadcast cos/sin over the configured head dimension for both q and k."""
        shape = (2, 3, 5, 4) if unsqueeze_dim == 1 else (2, 5, 3, 4)
        q, k = torch.randn(shape), torch.randn(shape)
        cos, sin = torch.randn(2, 5, 4), torch.randn(2, 5, 4)
        calls = []

        def rotate(x, c, s):
            calls.append((x, c.shape, s.shape))
            half = x.shape[-1] // 2
            return x * c + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * s

        monkeypatch.setattr(fusions, 'torch_npu', SimpleNamespace(npu_rotary_mul=rotate), raising=False)
        actual = fusions.apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)
        for original, result in zip((q, k), actual):
            expected = original * cos.unsqueeze(unsqueeze_dim)
            expected += torch.cat((-original[..., 2:], original[..., :2]), dim=-1) * sin.unsqueeze(unsqueeze_dim)
            torch.testing.assert_close(result, expected)
        assert len(calls) == 2

    @pytest.mark.parametrize("label, batch", test_config["test_mlp"])
    def test_mlp(self, label, monkeypatch, batch):
        """Description: concatenation order and SwiGLU wrapper match separate gate/up projections, including gradients."""
        mlp = SimpleNamespace(
            gate_proj=nn.Linear(4, 6, bias=False),
            up_proj=nn.Linear(4, 6, bias=False),
            down_proj=nn.Linear(6, 4, bias=False),
        )

        def swiglu(value, dim):
            gate, up = value.chunk(2, dim=dim)
            return F.silu(gate) * up

        monkeypatch.setattr(fusions, 'torch_npu', SimpleNamespace(npu_swiglu=swiglu), raising=False)
        x = torch.randn(batch, 3, 4, requires_grad=True)
        result = fusions.fused_mlp_forward(mlp, x)
        expected = mlp.down_proj(F.silu(mlp.gate_proj(x)) * mlp.up_proj(x))
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(
            torch.autograd.grad(result.sum(), x, retain_graph=True)[0], torch.autograd.grad(expected.sum(), x)[0]
        )
