# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
"""Zero-expert dispatcher ownership and weighted residual contribution."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from mindspeed_llm.tasks.models.transformer import zero_experts_moe_layer as zero
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


@pytest.mark.parametrize("dispatcher", test_config["test_zero_expert_dispatcher"])
@pytest.mark.parametrize("rank", test_config["test_zero_expert_rank"])
def test_zero_expert_dispatcher_and_local_indices(dispatcher, rank):
    """Author: gai0718; Date: 2026-10-27; Description: zero expert dispatch/EP indices; Remarks: mocked collective."""
    config = SimpleNamespace(num_zero_experts=4, num_moe_experts=8, moe_token_dispatcher_type=dispatcher)
    obj = SimpleNamespace(expert_parallel_size=2)
    original = Mock()
    classes = [
        'MoEAllGatherTokenDispatcher',
        'MoEAlltoAllTokenDispatcher',
        'MoEAlltoAllSEQTokenDispatcher',
        'MoEFlexTokenDispatcher',
    ]
    with (
        patch.object(zero.parallel_state, 'get_expert_model_parallel_rank', return_value=rank),
        patch.multiple(zero, **{name: Mock() for name in classes}),
    ):
        wrapped = zero.zero_experts_moe_layer_init_wrapper(original)
        if dispatcher == 'unsupported':
            with pytest.raises(ValueError, match='Unsupported token dispatcher'):
                wrapped(obj, config=config)
            return
        wrapped(obj, config=config)
        selected = getattr(zero, classes[['allgather', 'alltoall', 'alltoall_seq', 'flex'].index(dispatcher)])
        args, kwargs = selected.call_args
        assert args == (2, [rank * 2, rank * 2 + 1])
        assert kwargs['config'].num_moe_experts == 4
        assert obj.zero_expert_token_dispatcher is selected.return_value
    original.assert_called_once_with(obj, config=config)
    assert config.num_moe_experts == 8


@pytest.mark.parametrize('recompute', [False, True])
@pytest.mark.parametrize('extra_bias', [False, True])
def test_zero_experts_weighted_sum_and_recompute(recompute, extra_bias):
    """Author: gai0718; Date: 2026-10-27; Description: weighted identity expert; Remarks: CPU mocked dispatcher."""
    hidden = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    probabilities = torch.tensor([[0.8, 0.2], [0.3, 0.7]])
    routing = torch.ones_like(probabilities, dtype=torch.bool)
    config = SimpleNamespace(
        tensor_model_parallel_size=1, sequence_parallel=False, num_moe_experts=1, num_zero_experts=1
    )

    def dispatcher(bias):
        return SimpleNamespace(
            token_permutation=Mock(side_effect=lambda x, p, r: (x, torch.tensor([2]), p[:, 0])),
            token_unpermutation=Mock(side_effect=lambda x, b: (x, bias)),
        )

    obj = SimpleNamespace(
        training=True,
        config=config,
        moe_layer_recompute=recompute,
        router=Mock(return_value=(probabilities, routing)),
        token_dispatcher=dispatcher(torch.ones_like(hidden)),
        zero_expert_token_dispatcher=dispatcher(torch.ones_like(hidden) * 2 if extra_bias else None),
        experts=Mock(side_effect=lambda x, counts, p: (2 * x * p[:, None], None)),
    )
    with patch.object(zero.tensor_parallel, 'checkpoint', side_effect=lambda fn, flag, x: fn(x)) as checkpoint:
        actual, bias = zero.zero_experts_moe_forward(obj, hidden)
    expected = hidden * (2 * probabilities[:, :1] + probabilities[:, 1:])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(bias, torch.ones_like(hidden) * (3 if extra_bias else 1))
    assert checkpoint.call_count == int(recompute)
    actual.sum().backward()
    torch.testing.assert_close(hidden.grad, (2 * probabilities[:, :1] + probabilities[:, 1:]).expand_as(hidden))
    for dispatcher_obj, index in [(obj.token_dispatcher, 0), (obj.zero_expert_token_dispatcher, 1)]:
        call = dispatcher_obj.token_permutation.call_args.args
        torch.testing.assert_close(call[1], probabilities[:, index : index + 1])
        torch.testing.assert_close(call[2], routing[:, index : index + 1])


def test_training_tp_requires_sequence_parallel():
    """Author: gai0718; Date: 2026-10-27; Description: unsupported TP training; Remarks: CPU."""
    obj = SimpleNamespace(training=True, config=SimpleNamespace(tensor_model_parallel_size=2, sequence_parallel=False))
    with pytest.raises(ValueError, match='sequence parallelism'):
        zero.zero_experts_moe_forward(obj, torch.ones(2, 2))
