# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Zero experts contribute weighted identity outputs; routed experts use the dispatcher."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.test_tools.utils import create_testconfig


@pytest.fixture(name='experts')
def experts_fixture(isolated_module):
    dispatch = Mock(side_effect=lambda group, fused, hidden, *args, **kwargs: hidden * 2)
    module = isolated_module(
        'longcat_flash/longcat_flash_moe_patch.py',
        {'mindspeed_llm.fsdp2.distributed.expert_parallel.dispatcher': {'dispatch_mlp_combine': dispatch}},
    )
    return module, dispatch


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


class TestLongcatExperts:
    """Validate longcat experts behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, split", test_config["test_split"])
    def test_split(self, label, experts, split):
        """Description: partition routing weights exactly once and keep normal expert indices in range."""
        module, _ = experts
        indices = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]])
        weights = torch.arange(8).reshape(2, 4).float().requires_grad_()
        (normal_ids, normal), (zero_ids, zero) = module.split_experts_by_id(indices, weights, split)
        torch.testing.assert_close(normal + zero, weights)
        assert torch.all((normal_ids >= 0) & (normal_ids < split))
        torch.testing.assert_close(normal, weights * (indices < split))
        torch.testing.assert_close(zero, weights * (indices >= split))
        assert torch.equal(zero_ids[indices >= split], indices[indices >= split])
        (normal.sum() + zero.sum()).backward()
        torch.testing.assert_close(weights.grad, torch.ones_like(weights))

    @pytest.mark.parametrize("label, count, size, rank", test_config["test_expert_partition"])
    def test_expert_partition(self, label, experts, monkeypatch, count, size, rank):
        """Description: assign contiguous expert ranges and reject indivisible partitions."""
        module, _ = experts
        monkeypatch.setattr(torch.accelerator, 'current_device_index', lambda: 'cpu')
        instance = SimpleNamespace(num_routed_experts=count)
        if count % size:
            with pytest.raises(AssertionError, match='not divisible'):
                module.zero_experts_init(instance, size, rank)
            return
        module.zero_experts_init(instance, size, rank)
        per_rank = count // size
        assert instance.num_local_experts == per_rank
        assert instance.local_expert_indices == list(range(rank * per_rank, (rank + 1) * per_rank))
        if per_rank > 1:
            torch.testing.assert_close(
                instance.expert_ids_per_ep_rank, torch.arange(count, dtype=torch.int32) % per_rank
            )

    @pytest.mark.parametrize("label, ep_forward, quantized", test_config["test_zero_expert_combine"])
    def test_zero_expert_combine(self, label, experts, ep_forward, quantized):
        """Description: add identity-expert contribution and pass correctly oriented expert weights to dispatch."""
        module, dispatch = experts
        gate = torch.randn(2, 4, 6)
        down = torch.randn(2, 3, 4)
        config = SimpleNamespace(get_key_dtype=lambda _: 'fp8') if quantized else SimpleNamespace()
        instance = SimpleNamespace(
            num_routed_experts=2,
            expert_ids_per_ep_rank=torch.tensor([0, 1]),
            gate_up_proj=SimpleNamespace(to_local=lambda: gate),
            down_proj=SimpleNamespace(to_local=lambda: down),
            config=config,
        )
        if ep_forward:
            instance.ep_forward = lambda: None
        hidden = torch.randn(1, 2, 4)
        indices = torch.tensor([[0, 2], [1, 3]])
        weights = torch.tensor([[0.75, 0.25], [0.4, 0.6]])
        actual = module.get_zero_experts_forward_fn('group', False)(instance, hidden, indices, weights)
        expected = hidden * (2 + weights[:, 1].reshape(1, 2, 1))
        torch.testing.assert_close(actual, expected)
        args, kwargs = dispatch.call_args
        expected_gate = gate if ep_forward else gate.transpose(1, 2)
        torch.testing.assert_close(args[5][0], expected_gate)
        assert args[10] is (config if quantized else None)
        assert kwargs['expert_module'] is instance
