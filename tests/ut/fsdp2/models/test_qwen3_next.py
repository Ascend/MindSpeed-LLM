# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Qwen3-Next reference DeltaNet, convolution state and mixed attention cache tests."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from tests.test_tools.utils import create_testconfig


@pytest.fixture(name='next_model')
def next_model_fixture(isolated_module, monkeypatch):
    module = isolated_module(
        'qwen3_next/modeling_qwen3_next.py', {'mindspeed.core.fusions.grouped_matmul': {'Ops': SimpleNamespace()}}
    )
    monkeypatch.setattr(module, 'get_args', lambda: SimpleNamespace(use_fused_rmsnorm=False))
    # CPU reference tests must not select accelerator kernels installed on CI.
    for name in ('FusedRMSNormGated', 'causal_conv1d_fn', 'causal_conv1d_update', 'fused_recurrent_gated_delta_rule'):
        monkeypatch.setattr(module, name, None)
    monkeypatch.setattr(module, 'is_fast_path_available', False)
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


class TestQwen3Next:
    """Validate qwen3 next behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, length, chunk, normalize, initial", test_config["test_delta_chunk_reference"])
    def test_delta_chunk_reference(self, label, next_model, length, chunk, normalize, initial):
        """Description: chunked DeltaNet equals the sequential recurrence in outputs, final state and gradients."""
        query, key, value = [torch.randn(1, length, 2, 4).mul(0.2).requires_grad_() for _ in range(3)]
        g = -torch.rand(1, length, 2)
        beta = torch.rand(1, length, 2)
        state = torch.randn(1, 2, 4, 4) * 0.1 if initial else None
        actual, actual_state = next_model.torch_chunk_gated_delta_rule(
            query,
            key,
            value,
            g,
            beta,
            chunk_size=chunk,
            initial_state=state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=normalize,
        )
        expected, expected_state = next_model.torch_recurrent_gated_delta_rule(
            query, key, value, g, beta, state, True, use_qk_l2norm_in_kernel=normalize
        )
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(actual_state, expected_state, atol=1e-5, rtol=1e-4)
        gradients = torch.autograd.grad(actual.sum(), (query, key, value), retain_graph=True)
        references = torch.autograd.grad(expected.sum(), (query, key, value))
        for gradient, reference in zip(gradients, references):
            torch.testing.assert_close(gradient, reference, atol=1e-5, rtol=1e-4)

    def test_delta_no_state_and_varlen(self, next_model):
        """Description: optional final state is omitted, while unsupported variable lengths fail explicitly."""
        q = torch.ones(1, 2, 1, 2)
        g, beta = torch.zeros(1, 2, 1), torch.ones(1, 2, 1)
        assert next_model.torch_chunk_gated_delta_rule(q, q, q, g, beta, chunk_size=2)[1] is None
        assert next_model.torch_recurrent_gated_delta_rule(q, q, q, g, beta, None, False)[1] is None
        with pytest.raises(NotImplementedError, match='cu_seqlens'):
            next_model.torch_chunk_gated_delta_rule(q, q, q, g, beta, cu_seqlens=torch.tensor([0, 2]))

    @pytest.mark.parametrize("label, bias", test_config["test_convolution_state"])
    def test_convolution_state(self, label, next_model, bias):
        """Description: incremental causal convolution agrees with one full convolution and updates history in place."""
        weight = torch.randn(3, 3)
        offset = torch.randn(3) if bias else None
        inputs = torch.randn(2, 3, 5)
        state = torch.zeros(2, 3, 3)
        result = []
        for i in range(5):
            result.append(next_model.torch_causal_conv1d_update(inputs[..., i : i + 1], state, weight, offset))
        expected = F.silu(F.conv1d(F.pad(inputs, (2, 0)), weight.unsqueeze(1), offset, groups=3))  # pylint: disable=not-callable
        torch.testing.assert_close(torch.cat(result, -1), expected)
        torch.testing.assert_close(state, inputs[..., -3:])

    def test_mixed_cache(self, next_model):
        """Description: track transformer sequence length independently from recurrent state and reorder all caches."""
        config = SimpleNamespace(layer_types=['linear_attention', 'full_attention'], num_hidden_layers=2)
        cache = next_model.Qwen3NextDynamicCache(config)
        assert len(cache) == 2 and cache.get_seq_length() == 0 and not cache.has_previous_state
        key, value = torch.randn(2, 1, 3, 4), torch.randn(2, 1, 3, 4)
        cache.update(key, value, 1)
        cache.update(key[..., :1, :], value[..., :1, :], 1)
        assert cache.get_seq_length(0) == 4
        assert cache.get_mask_sizes(torch.arange(2), 1) == (6, 0)
        cache.conv_states[0] = torch.randn(2, 3, 4)
        cache.recurrent_states[0] = torch.randn(2, 3, 4, 4)
        assert cache.has_previous_state
        old_key, old_value = cache[1]
        old_conv, old_state = cache.conv_states[0], cache.recurrent_states[0]
        indices = torch.tensor([1, 0, 1])
        cache.reorder_cache(indices)
        for actual, original in [
            (cache[1][0], old_key),
            (cache[1][1], old_value),
            (cache.conv_states[0], old_conv),
            (cache.recurrent_states[0], old_state),
        ]:
            torch.testing.assert_close(actual, original[indices])

    def test_gated_normalization(self, next_model):
        """Description: gate is applied after RMS normalization, preserving gradients."""
        layer = next_model.Qwen3NextRMSNormGated(4)
        x, gate = torch.randn(2, 3, 4, requires_grad=True), torch.randn(2, 3, 4, requires_grad=True)
        actual = layer(x, gate)
        expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * F.silu(gate)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        assert torch.isfinite(x.grad).all() and torch.isfinite(gate.grad).all()

    @pytest.mark.parametrize("label, linear, moe, cache, wrapped", test_config["test_next_decoder"])
    def test_next_decoder(self, label, next_model, isolated_module, monkeypatch, linear, moe, cache, wrapped):
        """Description: real tiny hybrid decoder supports expert routing, backward and cached continuation."""
        from transformers import Qwen3NextConfig

        monkeypatch.setattr(
            next_model,
            'get_args',
            lambda: SimpleNamespace(
                use_fused_rmsnorm=False,
                moe_grouped_gemm=False,
                gdn_chunk_size=4,
                use_flash_gdn=False,
                use_triton_gdn=False,
                use_fused_rotary_pos_emb=False,
            ),
        )
        # Replace only the NPU attention boundary with its mathematical CPU reference.
        # The decoder, projections, cache, routing and DeltaNet remain production code.
        monkeypatch.setattr(next_model, 'get_attention_mask_in_transformers', lambda: None)

        def attention(module, query, key, value, mask, scaling, **kwargs):
            key = key.repeat_interleave(query.shape[1] // key.shape[1], dim=1)
            value = value.repeat_interleave(query.shape[1] // value.shape[1], dim=1)
            qlen, klen = query.shape[-2], key.shape[-2]
            allowed = torch.arange(klen)[None, :] <= torch.arange(qlen)[:, None] + klen - qlen
            result = F.scaled_dot_product_attention(query, key, value, attn_mask=allowed, scale=scaling)  # pylint: disable=not-callable
            return result.transpose(1, 2), None

        monkeypatch.setattr(next_model, 'flash_attention_forward', attention)
        config = Qwen3NextConfig(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=2 if cache else 1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            linear_num_value_heads=2,
            linear_num_key_heads=2,
            linear_key_head_dim=4,
            linear_value_head_dim=4,
            linear_conv_kernel_dim=3,
            num_experts=4 if moe else 0,
            num_experts_per_tok=2,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=8,
            layer_types=['linear_attention', 'full_attention']
            if cache
            else ['linear_attention' if linear else 'full_attention'],
            dtype=torch.float32,
            use_cache=cache,
        )
        config._attn_implementation = 'eager'
        implementation = next_model
        if wrapped:
            implementation = isolated_module(
                'qwen3_next/qwen3_next.py',
                {
                    'mindspeed_llm.fsdp2.models.qwen3_next.modeling_qwen3_next': {
                        'Qwen3NextDynamicCache': next_model.Qwen3NextDynamicCache,
                        'Qwen3NextModel': next_model.Qwen3NextModel,
                    }
                },
            )
        model = implementation.Qwen3NextForCausalLM(config)
        for layer in model.modules():
            if isinstance(layer, next_model.Qwen3NextGatedDeltaNet):
                assert isinstance(layer.norm, next_model.Qwen3NextRMSNormGated)
                assert layer.causal_conv1d_fn is None
                assert layer.causal_conv1d_update is next_model.torch_causal_conv1d_update
                assert layer.recurrent_gated_delta_rule is next_model.torch_recurrent_gated_delta_rule
        # External HF expert tensors are allocated with empty(); provide synthetic
        # checkpoint weights because this test covers execution, not scratch initialization.
        for layer in model.modules():
            if isinstance(layer, next_model.Qwen3NextExperts):
                for parameter in layer.parameters():
                    torch.nn.init.normal_(parameter, std=0.02)
        tokens = torch.tensor([[1, 2, 3, 4]])
        output = model(input_ids=tokens, labels=tokens, use_cache=cache)
        assert output.logits.shape == (1, 4, 16) and torch.isfinite(output.loss)
        output.loss.backward()
        assert torch.isfinite(model.lm_head.weight.grad).all()
        if cache:
            continued = model(input_ids=torch.tensor([[5]]), past_key_values=output.past_key_values, use_cache=True)
            assert continued.logits.shape == (1, 1, 16) and torch.isfinite(continued.logits).all()

    def test_masked_router_loss(self, next_model):
        """Padding contributes neither routing counts nor router gradients."""
        scores = torch.tensor([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [4.0, 0.0, 1.0]], requires_grad=True)
        mask = torch.tensor([[1, 0, 1]])
        actual = next_model.load_balancing_loss_func((scores,), 3, 2, mask)
        probs = scores[[0, 2]].softmax(-1)
        counts = torch.nn.functional.one_hot(probs.topk(2).indices, 3).float().mean(0)
        torch.testing.assert_close(actual, (counts * probs.mean(0)).sum() * 3)
        actual.backward()
        torch.testing.assert_close(scores.grad[1], torch.zeros(3))
        assert next_model.load_balancing_loss_func(None) == 0
        unmasked = next_model.load_balancing_loss_func((scores,), 3, 2)
        torch.testing.assert_close(
            unmasked,
            next_model.load_balancing_loss_func((scores,), 3, 2, torch.ones_like(mask)),
        )
