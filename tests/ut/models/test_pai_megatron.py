# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
"""PAI routing auxiliary loss and asynchronous routing map collection."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from mindspeed_llm.tasks.models.common import pai_megatron as pai
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


@pytest.mark.parametrize("training,grad_enabled", test_config["test_auxiliary_loss_only_runs_with_training_gradients"])
def test_auxiliary_loss_only_runs_with_training_gradients(training, grad_enabled):
    """Author: gai0718; Date: 2026-10-27; Description: aux-loss gating; Remarks: CPU."""
    logits = torch.tensor([[2.0, 1.0, -1.0], [0.0, 3.0, 1.0]])
    probs = torch.tensor([[0.7, 0.0, 0.0], [0.0, 0.8, 0.0]])
    routing = probs.bool()
    counts = torch.tensor([1, 1, 0])
    router = SimpleNamespace(
        training=training, topk=1, apply_load_balancing_loss=Mock(side_effect=lambda activation, **kw: activation + 1)
    )
    args = SimpleNamespace(moe_token_dispatcher_type='alltoall')
    with (
        patch.object(pai, 'get_args', return_value=args),
        patch.object(pai, 'topk_softmax_with_capacity', return_value=(probs, routing, counts)) as topk,
        torch.set_grad_enabled(grad_enabled),
    ):
        actual, actual_map = pai.pai_megatron_aux_loss(router, logits)
    topk.assert_called_once_with(logits, 1, use_pre_softmax=True)
    enabled = training and grad_enabled
    torch.testing.assert_close(actual, probs + (1 if enabled else 0))
    assert actual_map is routing
    assert router.apply_load_balancing_loss.call_count == int(enabled)
    if enabled:
        function = router.apply_load_balancing_loss.call_args.kwargs['load_balancing_loss_func']
        torch.testing.assert_close(function.keywords['probs'], logits.softmax(-1))
        assert function.keywords['tokens_per_expert'] is counts
        assert function.keywords['topk'] == 1


@pytest.mark.parametrize(
    "async_comm,sequence_parallel,ep,gathered",
    test_config["test_allgather_async_routing_conditions"],
)
def test_allgather_async_routing_conditions(async_comm, sequence_parallel, ep, gathered):
    """Author: gai0718; Date: 2026-10-27; Description: routing-map async gather; Remarks: CPU mocked collective."""
    import mindspeed.core.transformer.moe.router as ms_router

    probs, routing, counts = torch.ones(2, 2), torch.eye(2).bool(), torch.ones(2)
    router = SimpleNamespace(
        training=False,
        topk=1,
        config=SimpleNamespace(sequence_parallel=sequence_parallel, expert_model_parallel_size=ep),
    )
    args = SimpleNamespace(moe_token_dispatcher_type='allgather', moe_permutation_async_comm=async_comm)
    with (
        patch.object(pai, 'get_args', return_value=args),
        patch.object(pai, 'topk_softmax_with_capacity', return_value=(probs, routing, counts)),
        patch.object(
            ms_router,
            'gather_from_sequence_parallel_region_to_moe_async',
            side_effect=lambda tensor: tensor.repeat(2, 1),
        ) as gather,
    ):
        actual, actual_map = pai.pai_megatron_aux_loss(router, torch.ones(2, 2))
    assert actual is probs
    torch.testing.assert_close(actual_map, routing.repeat(2, 1) if gathered else routing)
    assert gather.call_count == int(gathered)
