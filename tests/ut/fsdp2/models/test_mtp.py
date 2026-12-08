# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Multi-token prediction local arithmetic and boundary-exchange contracts."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from tests.test_tools.utils import create_testconfig


@pytest.fixture(name='mtp')
def mtp_fixture(isolated_module):
    return isolated_module(
        'common/mtp.py',
        {
            'mindspeed_llm.fsdp2.distributed.parallel_state': {
                'ParallelState': lambda: SimpleNamespace(get_group_size=lambda _: 1)
            }
        },
    )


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


class TestMtp:
    """Validate mtp behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, dim, fill", test_config["test_roll"])
    def test_roll(self, label, mtp, dim, fill):
        """Description: next-token roll fills only the last position and leaves its input unchanged."""
        original = torch.arange(12).reshape(3, 4)
        saved = original.clone()
        actual = mtp.roll_tensor(original, dims=dim, fill_value=fill)
        expected = torch.cat(
            (original.narrow(dim, 1, original.size(dim) - 1), torch.full_like(original.narrow(dim, 0, 1), fill)),
            dim=dim,
        )
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(original, saved)

    @pytest.mark.parametrize("label, rank", test_config["test_cp_roll"])
    def test_cp_roll(self, label, mtp, monkeypatch, rank):
        """Description: interior CP ranks send/receive boundaries and the last rank fills the target."""
        group = object()
        monkeypatch.setattr(mtp.dist, 'is_initialized', lambda: True)
        monkeypatch.setattr(mtp.dist, 'get_world_size', lambda _: 3)
        monkeypatch.setattr(mtp.dist, 'get_rank', lambda _: rank)
        monkeypatch.setattr(mtp.dist, 'get_process_group_ranks', lambda _: [4, 6, 8])
        monkeypatch.setattr(mtp.dist, 'P2POp', lambda op, tensor, peer, group: (op, tensor, peer))
        captured = []
        request = Mock()

        def exchange(ops):
            captured.extend(ops)
            for op, tensor, _ in ops:
                if op is mtp.dist.irecv:
                    tensor.fill_(42)
            return [request for _ in ops]

        monkeypatch.setattr(mtp.dist, 'batch_isend_irecv', exchange)
        source = torch.tensor([[1, 2, 3]])
        actual = mtp.roll_tensor(source, fill_value=-100, cp_group=group)
        torch.testing.assert_close(actual, torch.tensor([[2, 3, 42 if rank < 2 else -100]]))
        assert len(captured) == (1 if rank in [0, 2] else 2)
        assert request.wait.call_count == len(captured)
        for op, tensor, peer in captured:
            if op is mtp.dist.isend:
                assert peer == [4, 6, 8][rank - 1]
                torch.testing.assert_close(tensor, source[:, 0])
            else:
                assert peer == [4, 6, 8][rank + 1]

    @pytest.mark.parametrize("label, dtype", test_config["test_rmsnorm"])
    def test_rmsnorm(self, label, mtp, dtype):
        """Description: RMS normalization uses float32 accumulation and preserves output/gradient semantics."""
        dtype = getattr(torch, dtype)
        layer = mtp.RMSNorm(4).to(dtype)
        x = torch.randn(2, 3, 4, dtype=dtype, requires_grad=True)
        result = layer(x)
        expected = (x.float() / (x.float().square().mean(-1, keepdim=True) + 1e-6).sqrt()).to(dtype)
        torch.testing.assert_close(result, expected)
        assert result.dtype == dtype
        result.float().sum().backward()
        assert torch.isfinite(x.grad).all()

    @pytest.mark.parametrize("label, layers, with_labels", test_config["test_prediction_block"])
    def test_prediction_block(self, label, mtp, layers, with_labels):
        """Description: MTP shifts labels per depth and returns one differentiable logit tensor per layer."""

        class Decoder(nn.Module):
            def __init__(self, config, index):
                super().__init__()

            def forward(self, hidden, **kwargs):
                return hidden

        config = SimpleNamespace(
            num_hidden_layers=1,
            num_nextn_predict_layers=layers,
            hidden_size=4,
            rms_norm_eps=1e-6,
            vocab_size=8,
            hc_mult=2,
            hc_eps=1e-6,
        )
        block = mtp.MultiTokenPredictionBlock(config, Decoder)
        for name, parameter in block.named_parameters():
            if 'hc_head' in name:
                nn.init.constant_(parameter, 0.1)
        hidden = torch.randn(1, 4, 4, requires_grad=True)
        tokens = torch.tensor([[1, 2, 3, 4]])
        embedded = nn.Embedding(8, 4)
        from mindspeed_llm.fsdp2.models.common.modules import LMHead

        output = LMHead(4, 8)
        seen = []

        def loss(logits, labels, vocab_size):
            seen.append(labels.clone())
            return logits.square().mean()

        result = block(
            hidden,
            input_ids=tokens,
            labels=tokens if with_labels else None,
            embed_tokens=embedded,
            output_layer=output,
            rotary_emb=lambda *args: (torch.ones(1), torch.zeros(1)),
            loss_function=loss,
        )
        assert result.last_hidden_state is hidden
        if layers == 0:
            assert result.mtp_logits is None
            return
        assert len(result.mtp_logits) == layers and len(result.hidden_states) == layers + 1
        assert all(value.shape == (1, 4, 8) for value in result.mtp_logits)
        if with_labels:
            assert len(result.mtp_loss) == layers
            for index, labels in enumerate(seen, start=1):
                expected = torch.cat((tokens[:, index:], torch.full((1, index), -100)), dim=1)
                torch.testing.assert_close(labels, expected)
            sum(result.mtp_loss).backward()
        else:
            assert result.mtp_loss is None
            sum(value.sum() for value in result.mtp_logits).backward()
        assert torch.isfinite(hidden.grad).all()
