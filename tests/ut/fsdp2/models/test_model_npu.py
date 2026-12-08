# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Real Ascend operator tests. CPU environments skip these explicitly."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from mindspeed_llm.fsdp2.models.common import fusions
from tests.test_tools.utils import create_testconfig


@pytest.fixture(name='npu', scope='module')
def npu_fixture():
    extension = pytest.importorskip('torch_npu')
    if not torch.npu.is_available():
        pytest.skip('Ascend device is required for real fusion verification')
    return extension


def _check_distributed_shards(rank, rendezvous):
    """Each rank checks real DTensor local shards, including a rank with no checkpoint rows."""
    from datetime import timedelta

    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

    from mindspeed_llm.fsdp2.models.common.modules import LMHead
    from mindspeed_llm.fsdp2.models.model_loader import WeightLoader
    from mindspeed_llm.fsdp2.models.qwen3.modules import Qwen3LMHead

    torch.npu.set_device(rank)
    dist.init_process_group('hccl', init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=120))
    try:
        mesh = DeviceMesh('npu', [0, 1])
        for rows in [4, 3, 1]:
            full = torch.arange(rows * 4, dtype=torch.float32).reshape(rows, 4)
            chunks = full.chunk(2, dim=0)
            expected = chunks[rank] if rank < len(chunks) else full.new_empty((0, 4))
            local = torch.zeros_like(expected, device=f'npu:{rank}')
            tensor = DTensor.from_local(local, mesh, [Shard(0)], shape=full.shape, stride=full.stride())
            module = nn.Module()
            module.register_parameter('weight', nn.Parameter(tensor))
            WeightLoader._dispatch_parameter(module, 'weight', full)
            torch.testing.assert_close(module.weight.to_local().cpu(), expected)
        buffer = torch.arange(8).reshape(2, 4).float()
        module = nn.Module()
        module.register_buffer(
            'offset', distribute_tensor(torch.zeros_like(buffer, device=f'npu:{rank}'), mesh, [Replicate()])
        )
        WeightLoader._dispatch_buffer(module, 'offset', buffer.to(f'npu:{rank}'), distribute_tensor)
        torch.testing.assert_close(module.offset.to_local().cpu(), buffer)
        for head_cls in [LMHead, Qwen3LMHead]:
            for bias in [False, True]:
                head = head_cls(4, 6, bias=bias).to(f'npu:{rank}')
                head.weight = nn.Parameter(distribute_tensor(torch.ones(6, 4, device=f'npu:{rank}'), mesh, [Shard(0)]))
                if bias:
                    head.bias = nn.Parameter(distribute_tensor(torch.ones(6, device=f'npu:{rank}'), mesh, [Shard(0)]))
                result, loss = head(torch.ones(2, 4, device=f'npu:{rank}'))
                assert loss is None
                torch.testing.assert_close(result.cpu(), torch.full((2, 3), 5.0 if bias else 4.0))
                if bias:
                    head.bias = nn.Parameter(torch.ones(3, device=f'npu:{rank}'))
                    with pytest.raises(TypeError, match='Expected bias to be a DTensor'):
                        head(torch.ones(2, 4, device=f'npu:{rank}'))
    finally:
        dist.destroy_process_group()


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


class TestModelNpu:
    """Validate model npu behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, dtype", test_config["test_npu_rmsnorm"])
    def test_npu_rmsnorm(self, label, npu, dtype):
        """Description: fused RMSNorm values and gradients agree with float32 PyTorch arithmetic."""
        dtype = getattr(torch, dtype)
        x = torch.randn(2, 3, 32).to('npu', dtype).requires_grad_()
        weight = nn.Parameter(torch.randn(32).to('npu', dtype))
        reference_x = x.detach().float().requires_grad_()
        reference_w = weight.detach().float().requires_grad_()  # pylint: disable=not-callable
        layer = SimpleNamespace(weight=weight, variance_epsilon=1e-6)
        actual = fusions.fused_rmsnorm_forward(layer, x)
        expected = reference_x.float() * torch.rsqrt(reference_x.float().square().mean(-1, keepdim=True) + 1e-6)
        expected = expected * reference_w
        tolerance = 0.03 if dtype == torch.bfloat16 else 0.005
        torch.testing.assert_close(actual, expected.to(dtype), rtol=tolerance, atol=tolerance)
        # Compare the same vector-Jacobian product; do not amplify output rounding
        # by deriving two different upstream gradients from separately rounded losses.
        upstream = torch.linspace(-1, 1, x.numel()).reshape_as(x).to('npu', dtype)
        actual.backward(upstream)
        expected.backward(upstream.float())
        torch.testing.assert_close(x.grad.float(), reference_x.grad, rtol=tolerance, atol=tolerance)
        torch.testing.assert_close(weight.grad.float(), reference_w.grad, rtol=tolerance, atol=tolerance)

    @pytest.mark.parametrize("label, dtype", test_config["test_npu_rotary"])
    def test_npu_rotary(self, label, npu, dtype):
        """Description: real fused RoPE matches rotate-half arithmetic and gradients."""
        dtype = getattr(torch, dtype)
        q = torch.randn(2, 2, 4, 32).to('npu', dtype).requires_grad_()
        k = torch.randn(q.shape).to('npu', dtype).requires_grad_()
        angles = torch.randn(2, 4, 16).to('npu', dtype)
        cos = torch.cat((angles.cos(), angles.cos()), -1)
        sin = torch.cat((angles.sin(), angles.sin()), -1)
        actual = fusions.apply_rotary_pos_emb(q, k, cos, sin)
        for original, result in zip((q, k), actual):
            reference = original.detach().clone().requires_grad_()
            rotated = torch.cat((-reference[..., 16:], reference[..., :16]), dim=-1)
            expected = reference * cos.unsqueeze(1) + rotated * sin.unsqueeze(1)
            torch.testing.assert_close(result, expected, atol=0.02, rtol=0.02)
            result.float().sum().backward()
            expected.float().sum().backward()
            torch.testing.assert_close(original.grad, reference.grad, atol=0.02, rtol=0.02)

    @pytest.mark.parametrize("label, dtype", test_config["test_npu_mlp"])
    def test_npu_mlp(self, label, npu, dtype):
        """Description: real fused SwiGLU wrapper matches separate projections and gradients."""
        dtype = getattr(torch, dtype)
        layer = SimpleNamespace(
            gate_proj=nn.Linear(32, 64, bias=False).to('npu', dtype),
            up_proj=nn.Linear(32, 64, bias=False).to('npu', dtype),
            down_proj=nn.Linear(64, 32, bias=False).to('npu', dtype),
        )
        x = torch.randn(2, 4, 32).to('npu', dtype).requires_grad_()
        reference = x.detach().clone().requires_grad_()
        actual = fusions.fused_mlp_forward(layer, x)
        expected = layer.down_proj(F.silu(layer.gate_proj(reference)) * layer.up_proj(reference))
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)
        actual.float().sum().backward()
        expected.float().sum().backward()
        torch.testing.assert_close(x.grad, reference.grad, rtol=0.03, atol=0.03)

    def test_npu_checkpoint_shards(self, npu, tmp_path):
        """Description: two real HCCL ranks load even/uneven/empty weight shards, DTensor buffers and LM heads."""
        if torch.npu.device_count() < 2:
            pytest.skip('Two Ascend devices are required for checkpoint shard verification')
        import torch.multiprocessing as mp

        mp.spawn(_check_distributed_shards, args=((tmp_path / 'rendezvous').as_uri(),), nprocs=2, join=True)

    def test_npu_qwen_train_checkpoint(self, npu, isolated_module, tmp_path):
        """Description: two real Qwen training steps match CPU loss/weights and survive checkpoint reload."""
        import copy
        from unittest.mock import Mock

        from safetensors.torch import save_file
        from transformers import Qwen3Config

        from mindspeed_llm.fsdp2.models.model_loader import WeightLoader

        module = isolated_module('qwen3/qwen3.py', {'mindspeed.patch_utils': {'MindSpeedPatchesManager': Mock()}})
        config = Qwen3Config(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            use_cache=False,
            tie_word_embeddings=False,
        )
        config._attn_implementation = 'eager'
        reference = module.Qwen3ForCausalLM(config)
        actual = copy.deepcopy(reference).to('npu')
        cpu_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3, foreach=False)
        npu_optimizer = torch.optim.AdamW(actual.parameters(), lr=1e-3, foreach=False)
        tokens = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
        for _ in range(2):
            cpu_optimizer.zero_grad()
            npu_optimizer.zero_grad()
            expected_loss = reference(input_ids=tokens, labels=tokens).loss
            loss = actual(input_ids=tokens.npu(), labels=tokens.npu()).loss
            torch.testing.assert_close(loss.cpu(), expected_loss, rtol=1e-3, atol=1e-4)
            loss.backward()
            expected_loss.backward()
            cpu_optimizer.step()
            npu_optimizer.step()
        for (_, expected), (_, parameter) in zip(reference.named_parameters(), actual.named_parameters()):
            torch.testing.assert_close(parameter.cpu(), expected, rtol=0.01, atol=1e-4)
        saved = {name: value.detach().cpu().contiguous() for name, value in actual.state_dict().items()}
        save_file(saved, str(tmp_path / 'model.safetensors'))
        restored = module.Qwen3ForCausalLM(config)
        WeightLoader.load(restored, str(tmp_path), device='cpu')
        restored.eval()
        actual.eval()
        with torch.no_grad():
            torch.testing.assert_close(
                restored(input_ids=tokens).logits, actual(input_ids=tokens.npu()).logits.cpu(), rtol=0.01, atol=1e-4
            )
