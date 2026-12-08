# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""GPT-OSS eager model, routing, attention sinks and checkpoint-recovery tests."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import GptOssConfig

from tests.test_tools.utils import create_testconfig


@pytest.fixture(name='gpt')
def gpt_fixture(isolated_module, monkeypatch):
    def grouped(hidden, sizes, weights):
        return torch.cat([part @ weight for part, weight in zip(hidden.split(list(sizes)), weights)])

    module = isolated_module(
        'gpt_oss/modeling_gpt_oss.py',
        {'mindspeed.ops.grouped_matmul': {'eager_grouped_matmul': grouped, 'fused_grouped_matmul': grouped}},
    )
    args = SimpleNamespace(
        use_fused_rmsnorm=False,
        use_fused_rotary_pos_emb=False,
        use_flash_attn=False,
        moe_grouped_gemm=False,
        ep_dispatcher='alltoall',
    )
    monkeypatch.setattr(module, 'get_args', lambda: args)
    return module, args


@pytest.fixture(name='config')
def config_fixture():
    result = GptOssConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=8,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        num_local_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=32,
        sliding_window=4,
        rope_scaling=None,
        layer_types=['full_attention', 'sliding_attention'],
    )
    result._attn_implementation = 'eager'
    return result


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
    import importlib.util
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


class TestGptOss:
    """Validate gpt oss behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, labels, router, cache", test_config["test_gpt_forward"])
    def test_gpt_forward(self, label, gpt, config, labels, router, cache):
        """Description: tiny eager decoder supports loss/backward and incremental cache decoding."""
        module, _ = gpt
        model = module.GptOssForCausalLM(config)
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
            next_output = model(input_ids=torch.tensor([[5]]), past_key_values=output.past_key_values, use_cache=True)
            assert next_output.logits.shape == (1, 1, 16)

    @pytest.mark.parametrize("label, masked", test_config["test_attention_sink"])
    def test_attention_sink(self, label, gpt, masked):
        """Description: the sink absorbs probability mass without contributing a value vector."""
        module, _ = gpt
        q = torch.randn(1, 2, 3, 4)
        k, v = torch.randn(1, 1, 3, 4), torch.randn(1, 1, 3, 4)
        layer = SimpleNamespace(num_key_value_groups=2, sinks=torch.tensor([0.2, -0.4]), training=False)
        mask = torch.triu(torch.full((1, 1, 3, 3), float('-inf')), 1) if masked else None
        actual, probability = module.eager_attention_forward(layer, q, k, v, mask, 0.5)
        logits = q @ k.repeat_interleave(2, dim=1).transpose(-1, -2) * 0.5
        if mask is not None:
            logits += mask
        sink = layer.sinks.reshape(1, 2, 1, 1).expand(1, 2, 3, 1)
        expected_probability = torch.cat((logits, sink), -1).softmax(-1)[..., :-1]
        torch.testing.assert_close(probability, expected_probability)
        torch.testing.assert_close(actual, (expected_probability @ v.repeat_interleave(2, 1)).transpose(1, 2))
        assert torch.all(probability.sum(-1) < 1)

    @pytest.mark.parametrize("label, compact", test_config["test_gpt_router"])
    def test_gpt_router(self, label, gpt, config, compact):
        """Description: dense and compact routing formats select the same experts with normalized top-k weights."""
        module, args = gpt
        args.moe_grouped_gemm = compact
        router = module.GptOssTopKRouter(config)
        torch.nn.init.normal_(router.weight)
        torch.nn.init.zeros_(router.bias)
        hidden = torch.randn(2, 3, 8)
        weights, indices = router(hidden)
        logits = torch.nn.functional.linear(hidden.reshape(-1, 8), router.weight, router.bias)  # pylint: disable=not-callable
        values, expected_indices = logits.topk(2, dim=-1)
        torch.testing.assert_close(indices, expected_indices)
        torch.testing.assert_close(weights if compact else weights.gather(1, indices), values.softmax(-1))
        torch.testing.assert_close(weights.sum(-1), torch.ones(6))

    @pytest.mark.parametrize("label, invalid", test_config["test_rope_recovery"])
    def test_rope_recovery(self, label, gpt, config, invalid):
        """Description: restore corrupted nonpersistent RoPE frequencies after meta materialization."""
        module, _ = gpt
        rotary = module.GptOssRotaryEmbedding(config)
        original = rotary.inv_freq.clone()
        x = torch.randn(1, 3, 8)
        positions = torch.arange(3).unsqueeze(0)
        expected = rotary(x, positions)
        rotary.inv_freq.fill_(float(invalid))
        actual = rotary(x, positions)
        torch.testing.assert_close(rotary.inv_freq, original)
        for left, right in zip(actual, expected):
            torch.testing.assert_close(left, right)

    @pytest.mark.parametrize("label, sizes, fused", test_config["test_expert_ep_reference"])
    def test_expert_ep_reference(self, label, gpt, config, sizes, fused):
        """Description: per-expert grouped execution matches independent gated projections, including empty experts."""
        module, _ = gpt
        experts = (module.GptOssFusedExperts if fused else module.GptOssExperts)(config)
        for parameter in experts.parameters():
            torch.nn.init.uniform_(parameter, -0.1, 0.1)
        x = torch.randn(sum(sizes), 8, requires_grad=True)
        actual = experts.ep_forward(x, sizes)
        expected = []
        for index, part in enumerate(x.split(sizes)):
            projected = part @ experts.gate_up_proj[index] + experts.gate_up_proj_bias[index]
            gate = projected[:, ::2].clamp(max=7)
            up = projected[:, 1::2].clamp(-7, 7)
            activated = (up + 1) * gate * torch.sigmoid(gate * 1.702)
            expected.append(activated @ experts.down_proj[index] + experts.down_proj_bias[index])
        torch.testing.assert_close(actual, torch.cat(expected))
        actual.sum().backward()
        assert torch.isfinite(x.grad).all()

    def test_grouped_matmul_autograd(self, gpt, monkeypatch):
        """Custom backward agrees with autograd for unequal groups and an empty expert."""
        module, _ = gpt

        def kernel(
            inputs,
            weights,
            *,
            bias,
            group_list,
            split_item,
            group_type,
            group_list_type,
        ):
            assert bias is None and group_list_type == 1
            if group_type == 0:
                assert split_item == 2
                return [
                    torch.cat([part @ weight for part, weight in zip(inputs[0].split(group_list.tolist()), weights[0])])
                ]
            assert group_type == 2 and split_item == 3
            return [
                torch.stack(
                    [
                        a @ b
                        for a, b in zip(
                            inputs[0].split(group_list.tolist(), 1),
                            weights[0].split(group_list.tolist()),
                        )
                    ]
                )
            ]

        monkeypatch.setattr(module, "torch_npu", SimpleNamespace(npu_grouped_matmul=kernel))
        x = torch.randn(5, 4, requires_grad=True)
        weight = torch.randn(3, 4, 6, requires_grad=True)
        groups = torch.tensor([2, 0, 3])
        actual = module.npu_group_gemm(x, weight, groups)
        expected = torch.cat((x[:2] @ weight[0], x[2:] @ weight[2]))
        torch.testing.assert_close(actual, expected)
        upstream = torch.randn_like(actual)
        for got, reference in zip(
            torch.autograd.grad(actual, (x, weight), upstream),
            torch.autograd.grad(expected, (x, weight), upstream),
        ):
            torch.testing.assert_close(got, reference)
