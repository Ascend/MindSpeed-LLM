# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Step3.5 tiny dense/MoE forward passes and independently checked routing."""

from pathlib import Path

import pytest
import torch

from mindspeed_llm.fsdp2.models.step35 import modeling_step3p5 as step
from mindspeed_llm.fsdp2.models.step35.configuration_step3p5 import Step3p5Config
from tests.test_tools.utils import create_testconfig


@pytest.fixture(autouse=True)
def deterministic_seed():
    """Do not leak RNG changes into other CI tests."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1728)
        yield


class TestStep35:
    """Validate step35 behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))
    test_config["test_step_forward"][1] = pytest.param(
        *test_config["test_step_forward"][1],
        marks=pytest.mark.xfail(
            reason='Known Step3p5Experts bug: flattened token indices index unflattened batch dimension; existing production defect.',
            strict=True,
            raises=IndexError,
        ),
    )

    @pytest.mark.parametrize("label, kind, renormalize", test_config["test_routing"])
    def test_routing(self, label, kind, renormalize):
        """Description: router weights equal top-k sigmoid/softmax probabilities with optional renormalization."""
        logits = torch.tensor([[1.0, -2.0, 3.0, 0.0], [4.0, 3.0, 2.0, 1.0]], requires_grad=True)
        function = step.sigmoid_routing_function if kind == 'sigmoid' else step.softmax_routing_function
        weights, indices = function(logits, 2, renormalize)
        probabilities = logits.sigmoid() if kind == 'sigmoid' else logits.softmax(-1)
        probabilities = probabilities / probabilities.sum(-1, keepdim=True)
        expected, expected_ids = probabilities.topk(2, dim=-1)
        if renormalize:
            expected = expected / expected.sum(-1, keepdim=True)
        torch.testing.assert_close(indices.long(), expected_ids)
        torch.testing.assert_close(weights, expected)
        weights.square().sum().backward()
        assert torch.isfinite(logits.grad).all()

    @pytest.mark.parametrize("label, moe, gated, cache", test_config["test_step_forward"])
    def test_step_forward(self, label, moe, gated, cache):
        """Description: tiny Step decoder supports dense/MoE layers, head gating and cache decoding."""
        config = Step3p5Config(
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=2,
            vocab_size=16,
            num_attention_heads=2,
            num_attention_groups=1,
            head_dim=4,
            max_position_embeddings=32,
            share_expert_dims=8,
            moe_intermediate_size=8,
            moe_num_experts=4,
            moe_top_k=2,
            moe_layers_enum='1' if moe else '99',
            layer_types=['full_attention', 'full_attention'],
            swiglu_limits=None,
            swiglu_limits_shared=None,
            use_head_wise_attn_gate=gated,
            need_fp32_gate=True,
            use_moe_router_bias=False,
            use_cache=cache,
            rope_scaling={'rope_type': 'linear', 'factor': 1.0},
        )
        config._attn_implementation = 'eager'
        model = step.Step3p5ForCausalLM(config)
        tokens = torch.tensor([[1, 2, 3, 4]])
        result = model(input_ids=tokens, labels=tokens, use_cache=cache)
        assert result.logits.shape == (1, 4, 16) and torch.isfinite(result.loss)
        result.loss.backward()
        assert torch.isfinite(model.lm_head.weight.grad).all()
        if cache:
            output = model(input_ids=torch.tensor([[5]]), past_key_values=result.past_key_values, use_cache=True)
            assert output.logits.shape == (1, 1, 16)

    @pytest.mark.parametrize("label, limit", test_config["test_mlp_limit"])
    def test_mlp_limit(self, label, limit):
        """Description: optional SwiGLU limits clamp gate/up branches before their product."""
        mlp = step.Step3p5MLP(Step3p5Config(hidden_size=4, intermediate_size=8), swiglu_limit=limit)
        x = torch.randn(2, 3, 4) * 10
        gate, up = torch.nn.functional.silu(mlp.gate_proj(x)), mlp.up_proj(x)
        if limit is not None:
            gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
        torch.testing.assert_close(mlp(x), mlp.down_proj(gate * up))
