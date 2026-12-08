# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""MiniMax eager CPU paths use real attention, experts and loss computation."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from mindspeed_llm.fsdp2.models.minimax_m27.configuration_minimax_m2 import (
    MiniMaxM2Config,
)
from tests.test_tools.utils import create_testconfig


@pytest.fixture(name='minimax')
def minimax_fixture(isolated_module, monkeypatch):
    dependencies = {
        'mindspeed.core.fusions.grouped_matmul': {'Ops': SimpleNamespace()},
        'mindspeed.ops.npu_moe_token_permute': {
            'npu_moe_token_permute': Mock(side_effect=AssertionError('unexpected fused path'))
        },
        'mindspeed.ops.npu_moe_token_unpermute': {
            'npu_moe_token_unpermute': Mock(side_effect=AssertionError('unexpected fused path'))
        },
    }
    if importlib.util.find_spec('torch_npu') is None:
        dependencies['torch_npu'] = {}
    module = isolated_module('minimax_m27/modeling_minimax_m2.py', dependencies)
    monkeypatch.setattr(
        module,
        'get_args',
        lambda: SimpleNamespace(
            moe_grouped_gemm=False,
            fix_router=False,
            use_fused_rmsnorm=False,
            use_fused_rotary_pos_emb=False,
            use_flash_attn=False,
        ),
    )
    return module


@pytest.fixture(autouse=True)
def deterministic_seed():
    """Do not leak RNG changes into other CI tests."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1728)
        yield


@pytest.fixture(name='isolated_module')
def isolated_module_fixture(monkeypatch):
    """Load an unchanged source module under a private name with scoped external dependencies.

    Tests exercise the actual file (including imports), never extracted/copied functions.
    Dependency replacements are restored on teardown and the private module is not cached.
    """
    import sys
    import types

    root = Path(__file__).resolve().parents[4]

    def load(relative_path, dependencies=None):
        for name, attributes in (dependencies or {}).items():
            replacement = types.ModuleType(name)
            replacement.__dict__.update(attributes)
            monkeypatch.setitem(sys.modules, name, replacement)
        path = root / 'mindspeed_llm' / 'fsdp2' / 'models' / relative_path
        package = 'mindspeed_llm.fsdp2.models'
        if '/' in relative_path:
            package += '.' + relative_path.rsplit('/', 1)[0].replace('/', '.')
        spec = importlib.util.spec_from_file_location(package + '._coverage_' + path.stem, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        return module

    return load


class TestMinimax:
    """Validate minimax behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, labels, router, cache", test_config["test_minimax_forward"])
    def test_minimax_forward(self, label, minimax, labels, router, cache):
        """Description: tiny MiniMax computes loss/auxiliary router metrics and supports cache continuation."""
        config = MiniMaxM2Config(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            num_local_experts=4,
            num_experts_per_tok=2,
            max_position_embeddings=32,
            rope_scaling={'rope_type': 'linear', 'factor': 1.0},
        )
        config._attn_implementation = 'eager'
        model = minimax.MiniMaxM2ForCausalLM(config)
        tokens = torch.tensor([[1, 2, 3, 4]])
        output = model(
            input_ids=tokens, labels=tokens if labels else None, output_router_logits=router, use_cache=cache
        )
        assert output.logits.shape == (1, 4, 16) and torch.isfinite(output.logits).all()
        if labels:
            assert torch.isfinite(output.loss)
            output.loss.backward()
            assert torch.isfinite(model.lm_head.weight.grad).all()
        if router:
            assert torch.isfinite(output.aux_loss)
        if cache:
            output = model(input_ids=torch.tensor([[5]]), past_key_values=output.past_key_values, use_cache=True)
            assert output.logits.shape == (1, 1, 16)

    @pytest.mark.parametrize("label, masked", test_config["test_router_auxiliary_loss"])
    def test_router_auxiliary_loss(self, label, minimax, masked):
        scores = torch.tensor(
            [[3.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 3.0], [2.0, 1.0, 0.0]],
            requires_grad=True,
        )
        mask = torch.tensor([[1, 1, 0, 1]]) if masked else None
        actual = minimax.load_balancing_loss_func((scores,), 3, 2, mask)
        valid = scores if mask is None else scores[mask.flatten().bool()]
        probs = valid.softmax(-1)
        chosen = probs.topk(2, dim=-1).indices
        counts = torch.nn.functional.one_hot(chosen, 3).float().mean(0)
        expected = (counts * probs.mean(0)).sum() * 3
        torch.testing.assert_close(actual, expected)
        actual.backward()
        assert torch.isfinite(scores.grad).all()
        if masked:
            torch.testing.assert_close(scores.grad[2], torch.zeros(3))
        assert minimax.load_balancing_loss_func(None, 3, 2) == 0
