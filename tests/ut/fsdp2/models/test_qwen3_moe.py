# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Small MoE decoder and routing tests; grouped-matmul kernels are outside these CPU cases."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from transformers import Qwen3MoeConfig

from tests.test_tools.utils import create_testconfig


@pytest.fixture(name='moe')
def moe_fixture(isolated_module, monkeypatch):
    patches = SimpleNamespace(register_patch=Mock(), apply_patches=Mock())
    module = isolated_module(
        'qwen3/qwen3_moe.py',
        {
            'mindspeed.patch_utils': {'MindSpeedPatchesManager': patches},
            'mindspeed.core.fusions.grouped_matmul': {'Ops': SimpleNamespace()},
        },
    )
    monkeypatch.setattr(module, 'get_args', lambda: SimpleNamespace(ep_size=1))
    return module, patches


@pytest.fixture(name='tiny_config')
def tiny_config_fixture():
    config = Qwen3MoeConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        moe_intermediate_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        use_cache=False,
    )
    config._attn_implementation = 'eager'
    return config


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


class TestQwen3Moe:
    """Validate qwen3 moe behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, labels, router, context", test_config["test_moe_forward"])
    def test_moe_forward(self, label, moe, tiny_config, labels, router, context):
        """Description: router auxiliary loss and both main loss paths propagate finite gradients."""
        module, _ = moe
        model = module.Qwen3MoEForCausalLM(tiny_config)
        tokens = torch.tensor([[1, 2, 3, 4]])
        output = model(
            input_ids=tokens,
            labels=tokens if labels else None,
            output_router_logits=router,
            loss_ctx=(lambda x, w, b: torch.nn.functional.linear(x, w, b).square().mean()) if context else None,  # pylint: disable=not-callable
        )
        if router:
            assert torch.isfinite(output.aux_loss)
            assert len(output.router_logits) == 1
        else:
            assert output.aux_loss is None
        if context or labels:
            output.loss.backward()
        else:
            output.logits.sum().backward()
        assert model.lm_head.weight.grad is not None
        assert torch.isfinite(model.lm_head.weight.grad).all()

    @pytest.mark.parametrize("label, normalize", test_config["test_router"])
    def test_router(self, label, moe, tiny_config, monkeypatch, normalize):
        """Description: top-k selection, probability normalization and output layout match a reference router."""
        module, _ = moe
        tiny_config.norm_topk_prob = normalize
        block = module.Qwen3MoeSparseFusedMoeBlock(tiny_config)
        captured = []

        class Experts(nn.Module):
            def forward(self, hidden, routing_weights, selected_experts):
                captured.append((hidden, routing_weights, selected_experts))
                return hidden * routing_weights.sum(-1, keepdim=True)

        block.experts = Experts()
        monkeypatch.setattr(module, 'version', lambda _: '4.57.1')
        hidden = torch.randn(2, 3, 8)
        actual, logits = block(hidden)
        expected_logits = block.gate(hidden.reshape(-1, 8))
        probability, indices = expected_logits.softmax(-1).topk(2, dim=-1)
        if normalize:
            probability /= probability.sum(-1, keepdim=True)
        torch.testing.assert_close(logits, expected_logits)
        torch.testing.assert_close(captured[0][1], probability)
        torch.testing.assert_close(captured[0][2], indices)
        torch.testing.assert_close(actual, hidden * probability.sum(-1).reshape(2, 3, 1))

    def test_weight_views(self, moe, tiny_config):
        """Description: reshape packed expert parameters without copying or reordering values."""
        module, _ = moe
        experts = module.Qwen3MoeExperts(tiny_config)
        with torch.no_grad():
            experts.gate_up_proj.copy_(torch.arange(experts.gate_up_proj.numel()).reshape_as(experts.gate_up_proj))
        gate, down = experts._view_experts_weight()
        assert gate.shape == (4, 8, 16) and down.shape == (4, 8, 8)
        assert gate.data_ptr() == experts.gate_up_proj.data_ptr()
        torch.testing.assert_close(gate.flatten(), experts.gate_up_proj.flatten())

    @pytest.mark.parametrize("label, enabled", test_config["test_moe_patches"])
    def test_moe_patches(self, label, moe, monkeypatch, enabled):
        """Description: grouped GEMM, offload and fusion flags register their corresponding hooks."""
        module, patches = moe
        monkeypatch.setattr(module, 'get_args', lambda: SimpleNamespace(**{name: True for name in enabled}))
        module.Qwen3MoEForCausalLM.register_patches(None)
        assert patches.register_patch.call_count == len(enabled)
        targets = [call.args[0] for call in patches.register_patch.call_args_list]
        mapping = {
            'moe_grouped_gemm': 'Qwen3MoeSparseMoeBlock',
            'activation_offload': 'Qwen3MoeModel.forward',
            'use_fused_rmsnorm': 'Qwen3MoeRMSNorm.forward',
            'use_fused_rotary_pos_emb': 'apply_rotary_pos_emb',
        }
        assert set(targets) == {'transformers.models.qwen3_moe.modeling_qwen3_moe.' + mapping[name] for name in enabled}
        patches.apply_patches.assert_called_once_with()

    def test_grouped_expert_dispatch(self, moe, tiny_config, monkeypatch):
        """Permutation and grouped projections reproduce weighted per-token expert outputs."""
        module, _ = moe

        def permute(hidden, indices):
            order = indices.flatten().argsort(stable=True)
            return hidden.repeat_interleave(indices.shape[1], 0)[order], order

        def unpermute(hidden, order, probs):
            restored = hidden[order.argsort()].reshape(probs.shape[0], probs.shape[1], -1)
            return (restored * probs.unsqueeze(-1)).sum(1)

        def grouped(hidden, weights, sizes, trans_b):
            assert not trans_b
            return torch.cat([part @ weight for part, weight in zip(hidden.split(sizes.int().tolist()), weights)])

        monkeypatch.setattr(module, "npu_moe_token_permute", permute)
        monkeypatch.setattr(module, "npu_moe_token_unpermute", unpermute)
        monkeypatch.setattr(module.Ops, "gmm", grouped, raising=False)
        monkeypatch.setattr(
            module,
            "torch_npu",
            SimpleNamespace(
                npu_swiglu=lambda x, dim: torch.nn.functional.silu(x.chunk(2, dim)[0]) * x.chunk(2, dim)[1]
            ),
        )
        # Ascend supports integer histc; the CPU kernel needs the same indices in float.
        cpu_torch = SimpleNamespace(**vars(torch))
        cpu_torch.histc = lambda x, **kwargs: torch.histc(x.float(), **kwargs)
        monkeypatch.setattr(module, "torch", cpu_torch)
        experts = module.Qwen3MoeExperts(tiny_config)
        for parameter in experts.parameters():
            torch.nn.init.normal_(parameter, std=0.1)
        hidden = torch.randn(3, 8, requires_grad=True)
        indices = torch.tensor([[0, 2], [2, 3], [0, 3]])
        weights = torch.tensor([[0.2, 0.8], [0.6, 0.4], [0.7, 0.3]])
        gate_up, down = experts._view_experts_weight()
        reference = torch.zeros_like(hidden)
        for token in range(3):
            for slot in range(2):
                expert = indices[token, slot]
                gate, up = (hidden[token] @ gate_up[expert]).chunk(2)
                reference[token] += (torch.nn.functional.silu(gate) * up) @ down[expert] * weights[token, slot]
        actual = experts(hidden, weights, indices)
        torch.testing.assert_close(actual, reference)
        for got, expected in zip(
            torch.autograd.grad(actual.sum(), (hidden, experts.gate_up_proj), retain_graph=True),
            torch.autograd.grad(reference.sum(), (hidden, experts.gate_up_proj)),
        ):
            torch.testing.assert_close(got, expected)

        # Represent the external local-shard interface while checking the actual EP orchestration.
        monkeypatch.setattr(
            experts.gate_up_proj,
            "to_local",
            lambda: experts.gate_up_proj,
            raising=False,
        )
        monkeypatch.setattr(experts.down_proj, "to_local", lambda: experts.down_proj, raising=False)
        experts.num_local_experts = 4
        packed = hidden.detach().to(torch.bfloat16)
        result = experts.ep_forward(packed, torch.tensor([1, 0, 1, 1]))
        expected = []
        for token, expert in enumerate([0, 2, 3]):
            gate, up = (packed[token] @ gate_up[expert].to(torch.bfloat16)).chunk(2)
            expected.append((torch.nn.functional.silu(gate) * up) @ down[expert].to(torch.bfloat16))
        torch.testing.assert_close(result, torch.stack(expected))
