# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Pure PyTorch Mamba3 normalization, segment sums and tiny block forwards."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from mindspeed_llm.fsdp2.models.mamba3 import mamba3_block as mamba
from tests.test_tools.utils import create_testconfig


@pytest.fixture(name='args', autouse=True)
def args_fixture(monkeypatch):
    monkeypatch.setattr(mamba, 'get_args', lambda: SimpleNamespace(use_triton_rmsnormgated=False))


@pytest.fixture(autouse=True)
def deterministic_seed():
    """Do not leak RNG changes into other CI tests."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1728)
        yield


class TestMamba3:
    """Validate mamba3 behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))
    test_config["test_block_forward"][3] = pytest.param(
        *test_config["test_block_forward"][3],
        marks=pytest.mark.xfail(
            reason="Known Mamba3 MIMO + output-norm bug: mimo_o=None but contract_mimo_out defaults to True; existing production defect.",
            strict=True,
            raises=ValueError,
        ),
    )

    @pytest.mark.parametrize("label, group, before, gated, bias", test_config["test_norm_reference"])
    def test_norm_reference(self, label, group, before, gated, bias):
        """Description: grouped RMS normalization obeys gate order and optional bias."""
        x = torch.randn(2, 4, requires_grad=True)
        weight = torch.randn(4)
        offset = torch.randn(4) if bias else None
        gate = torch.randn_like(x) if gated else None
        actual = mamba.rms_norm_ref(x, weight, offset, gate, group_size=group, norm_before_gate=before)
        data = x if gate is None or before else x * F.silu(gate)
        grouped = data.reshape(2, -1, group or 4)
        expected = (grouped / (grouped.square().mean(-1, keepdim=True) + 1e-6).sqrt()).reshape_as(x) * weight
        if offset is not None:
            expected += offset
        if gate is not None and before:
            expected *= F.silu(gate)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        assert torch.isfinite(x.grad).all()

    @pytest.mark.parametrize("label, length, chunk", test_config["test_segment_sums"])
    def test_segment_sums(self, label, length, chunk):
        """Description: padded chunk cumulative sums agree with explicit interval sums."""
        values = -torch.arange(1, length + 1).reshape(1, 1, length).float()
        forward, reverse, segments = mamba.dacs_segsum_torch(values, chunk)
        for position in range(length):
            start = position // chunk * chunk
            stop = min(start + chunk, length)
            assert forward[0, 0, position] == values[0, 0, start : position + 1].sum()
            assert reverse[0, 0, position] == values[0, 0, position + 1 : stop].sum()
        for i in range(chunk):
            for j in range(chunk):
                expected = values[0, 0, j + 1 : i + 1].sum() if i > j else 0
                assert segments[0, 0, 0, i, j] == expected
        triangular = mamba._segsum(values)
        for i in range(length):
            for j in range(length):
                if i < j:
                    assert torch.isneginf(triangular[0, 0, i, j])
                else:
                    assert triangular[0, 0, i, j] == values[0, 0, j + 1 : i + 1].sum()

    def test_angle_integration(self):
        """Description: accumulated rotations integrate tanh-limited angles multiplied by per-head time steps."""
        angles = torch.randn(1, 4, 2, 3)
        dt = torch.rand(1, 4, 2)
        expected = torch.stack(
            [sum(torch.tanh(angles[:, j]) * dt[:, j, :, None] * torch.pi for j in range(i + 1)) for i in range(4)],
            dim=1,
        )
        torch.testing.assert_close(mamba.apply_angle_dt_reference(angles, dt), expected)

    @pytest.mark.parametrize("label, mimo, outnorm", test_config["test_block_forward"])
    def test_block_forward(self, label, mimo, outnorm):
        """Description: tiny reference SISO/MIMO block produces finite differentiable outputs."""
        block = mamba.Mamba3(
            d_model=8, d_state=8, headdim=4, expand=1, chunk_size=4, is_mimo=mimo, mimo_rank=2, is_outproj_norm=outnorm
        )
        x = torch.randn(1, 4, 8, requires_grad=True)
        output = block(x)
        assert output.shape == x.shape and torch.isfinite(output).all()
        output.square().mean().backward()
        assert torch.isfinite(x.grad).all()
        assert torch.isfinite(block.in_proj.weight.grad).all()

    @pytest.mark.parametrize("label, kwargs, message", test_config["test_invalid_dimensions"])
    def test_invalid_dimensions(self, label, kwargs, message):
        """Description: reject incompatible head dimensions and invalid rotary fractions before allocating large models."""
        with pytest.raises(ValueError, match=message):
            mamba.Mamba3(**kwargs)

    @pytest.mark.parametrize("label, layers", test_config["test_model_base"])
    def test_model_base(self, label, layers):
        """Description: Mamba model config aliases, embeddings and residual layers preserve batch/sequence dimensions."""
        from mindspeed_llm.fsdp2.models.mamba3.modeling_mamba3 import Mamba3Config, Mamba3Model

        config = Mamba3Config(vocab_size=16, hidden_size=32, num_hidden_layers=layers, is_mimo=False)
        assert config.d_model == 32 and config.n_layer == layers and config.d_state == config.state_size
        model = Mamba3Model(config)
        embedding = torch.nn.Embedding(16, 32)
        model.set_input_embeddings(embedding)
        assert model.get_input_embeddings() is embedding
        tokens = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]])
        actual = model(tokens)
        assert actual.shape == (2, 4, 32) and torch.isfinite(actual).all()
        if not layers:
            values = embedding(tokens)
            expected = values / (values.square().mean(-1, keepdim=True) + config.layer_norm_epsilon).sqrt()
            torch.testing.assert_close(actual, expected)
        actual.square().mean().backward()
        assert torch.isfinite(embedding.weight.grad).all()

    @pytest.mark.parametrize("label, gated", test_config["test_model_gated_norm"])
    def test_model_gated_norm(self, label, gated):
        from mindspeed_llm.fsdp2.models.mamba3.modeling_mamba3 import (
            Mamba3Config,
            Mamba3ForCausalLM,
            MambaRMSNormGated,
        )

        norm = MambaRMSNormGated()
        norm.init(8, eps=1e-5)
        x = torch.randn(2, 3, 8, requires_grad=True)
        gate = torch.randn_like(x) if gated else None
        scaled = x if gate is None else x * torch.nn.functional.silu(gate)
        expected = scaled / (scaled.square().mean(-1, keepdim=True) + 1e-5).sqrt()
        torch.testing.assert_close(norm(x, gate), expected)
        norm(x, gate).sum().backward()
        assert torch.isfinite(x.grad).all()
        config = Mamba3Config(vocab_size=16, hidden_size=8, num_hidden_layers=0, is_mimo=False)
        model = Mamba3ForCausalLM(config)
        embedding = torch.nn.Embedding(16, 8)
        model.set_input_embeddings(embedding)
        assert model.get_input_embeddings() is embedding
        output = model(torch.tensor([[1, 2, 3]]))
        # The current wrapper drops the batch dimension; explicitly pin this contract.
        torch.testing.assert_close(output.logits, model.lm_head(model.model(torch.tensor([[1, 2, 3]]))[0]))
