# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Check auxiliary loss gradients, fused API contracts and loss accounting."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from mindspeed_llm.fsdp2.models.common import indexer_loss as indexer
from tests.test_tools.utils import create_testconfig


@pytest.fixture(name='reset_tracker', autouse=True)
def reset_tracker_fixture(monkeypatch):
    monkeypatch.setattr(indexer.IndexerLossLoggingHelper, 'tracker', {})
    monkeypatch.setattr(indexer.IndexerLossAutoScaler, 'main_loss_backward_scale', None)


@pytest.fixture(autouse=True)
def deterministic_seed():
    """Do not leak RNG changes into other CI tests."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1728)
        yield


class TestIndexerLoss:
    """Validate indexer loss behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, tokens, accumulation, expected", test_config["test_autoscaler"])
    def test_autoscaler(self, label, tokens, accumulation, expected):
        """Description: auxiliary gradient uses batch normalization, independently of the main gradient."""
        scaler = indexer.IndexerLossAutoScaler
        if accumulation is not None:
            scaler.set_loss_scale_from_batch_stats(tokens, accumulation)
        output = torch.tensor([2.0, 3.0], requires_grad=True)
        auxiliary = torch.tensor(4.0, requires_grad=True)
        actual = scaler.apply(output, auxiliary)
        torch.testing.assert_close(actual, output)
        (actual.sum() * 3).backward()
        torch.testing.assert_close(output.grad, torch.full_like(output, 3))
        assert auxiliary.grad.item() == pytest.approx(expected)
        scale = torch.tensor(0.125, requires_grad=True)
        scaler.set_loss_scale(scale)
        assert not scaler.main_loss_backward_scale.requires_grad

    @pytest.mark.parametrize("label, layers, scale, expected", test_config["test_tracker"])
    def test_tracker(self, label, layers, scale, expected):
        """Description: aggregate values, normalize by layers, write metrics, then clear the interval."""
        helper = indexer.IndexerLossLoggingHelper
        assert helper.pop_loss() is None
        helper.save_loss_to_tracker(None)
        helper.save_loss_to_tracker(torch.tensor([2.0, 4.0], requires_grad=True), layers)
        helper.save_loss_to_tracker(torch.tensor([6.0]), layers)
        assert not helper.tracker['value'].requires_grad
        writer, wandb = Mock(), Mock()
        result = helper.track_indexer_metrics(scale, 7, writer, wandb)
        assert result == {'indexer_loss': pytest.approx(expected)}
        writer.add_scalar.assert_called_once_with('indexer loss', pytest.approx(expected), 7)
        wandb.log.assert_called_once_with({'indexer loss': pytest.approx(expected)}, step=7)
        assert helper.pop_loss() is None
        assert helper.track_indexer_metrics(1, 8) == {}
        assert 'num_layers' not in helper.tracker

    def test_tracker_reduction(self, monkeypatch):
        """Description: combine sum/count across ranks before computing the mean."""
        helper = indexer.IndexerLossLoggingHelper
        helper.save_loss_to_tracker(torch.tensor([2.0, 4.0]))
        monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: True)
        group = object()

        def reduce(stats, op, group):
            stats.add_(torch.tensor([10.0, 1.0]))

        collective = Mock(side_effect=reduce)
        monkeypatch.setattr(torch.distributed, 'all_reduce', collective)
        assert helper.pop_loss(group) == pytest.approx(16 / 3)
        assert collective.call_args.kwargs['group'] is group

    @pytest.mark.parametrize("label, layout, tuple_loss, normalizer", test_config["test_fused_contract"])
    def test_fused_contract(self, label, monkeypatch, layout, tuple_loss, normalizer):
        """Description: validate detach, sparse-index shape/dtype, normalization and precomputed gradient scaling."""
        q_shape = (2, 3, 1, 4) if layout == 'BSND' else (6, 1, 4)
        query = torch.ones(q_shape, requires_grad=True)
        key = torch.ones_like(query, requires_grad=True)
        qi, ki, weights = [torch.ones(2, requires_grad=True) for _ in range(3)]
        captured = []

        def kernel(*args, **kwargs):
            captured.append((args, kwargs))
            loss = torch.tensor(12.0)
            return (
                torch.full_like(qi, 2),
                torch.full_like(ki, 3),
                torch.full_like(weights, 4),
                ([loss] if tuple_loss else loss),
            )

        monkeypatch.setattr(indexer, 'torch_npu', SimpleNamespace(npu_sparse_lightning_indexer_grad_kl_loss=kernel))
        result = indexer.npu_sparse_lightning_indexer_kl_loss(
            query,
            key,
            qi,
            ki,
            weights,
            torch.zeros(2, 3, 2, dtype=torch.int64),
            torch.ones(1),
            torch.ones(1),
            0.5,
            layout=layout,
            loss_normalizer=normalizer,
        )
        divisor = normalizer if normalizer is not None else 6
        assert result.item() == pytest.approx(12 / divisor)
        (result * 5).backward()
        for tensor, value in [(qi, 2), (ki, 3), (weights, 4)]:
            torch.testing.assert_close(tensor.grad, torch.full_like(tensor, value * 5 / divisor))
        assert query.grad is None and key.grad is None
        args, kwargs = captured[0]
        assert not args[0].requires_grad and not args[1].requires_grad
        assert args[5].shape == (2, 3, 1, 2) and args[5].dtype == torch.int32
        assert kwargs['layout'] == layout and kwargs['scale_value'] == 0.5

    def test_fused_unavailable(self, monkeypatch):
        """Description: fail explicitly if the vendor KL operator is unavailable."""
        monkeypatch.setattr(indexer, 'torch_npu', None)
        tensors = [torch.ones(1) for _ in range(8)]
        with pytest.raises(RuntimeError, match='torch_npu is unavailable'):
            indexer.NpuSparseLightningIndexerKLLoss.apply(*tensors)

    @pytest.mark.parametrize("label, heads, key_heads, selected", test_config["test_dense_indexer_reference"])
    def test_dense_indexer_reference(self, label, heads, key_heads, selected):
        """Description: compare KL value and score gradient to a small causal-attention reference."""
        query = torch.randn(1, heads, 3, 2)
        key = torch.randn(1, key_heads, 3, 2)
        indices = torch.tensor([[[0, 1], [0, 1], [0, 2]]])
        scores = torch.randn(1, 3, 2 if selected else 3, requires_grad=True)
        reference_scores = scores.detach().clone().requires_grad_()
        result = indexer.compute_dsa_indexer_loss(scores, indices, query, key, 0.5, 0.3, True, None)
        repeated_key = key.repeat_interleave(heads // key_heads, dim=1)
        probabilities = []
        for position in range(3):
            per_head = []
            for head in range(heads):
                logits = (query[0, head, position] @ repeated_key[0, head].T) * 0.5
                allowed = torch.tensor([j <= position and j in indices[0, position] for j in range(3)])
                per_head.append(logits.masked_fill(~allowed, torch.finfo(torch.float32).min).softmax(-1))
            probabilities.append(torch.stack(per_head).mean(0)[indices[0, position]])
        target = torch.stack(probabilities).unsqueeze(0)
        predicted = reference_scores.softmax(-1)
        if not selected:
            predicted = predicted.gather(-1, indices)
        expected = (
            target * ((target / (target.sum(-1, keepdim=True) + 1e-9)).clamp_min(1e-9).log() - (predicted + 1e-9).log())
        ).sum(-1).mean() * 0.3
        torch.testing.assert_close(result, expected)
        result.backward()
        expected.backward()
        torch.testing.assert_close(scores.grad, reference_scores.grad)
