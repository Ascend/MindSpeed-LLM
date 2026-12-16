# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
"""Single-rank SSD numerical recurrence and state/padding utilities."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from mindspeed_llm.tasks.models.ssm import state_space_duality as ssd
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


def configuration():
    return dict(
        nheads_local=2,
        ngroups_local=1,
        dt_min=0.01,
        dt_max=1.0,
        dt_bias=torch.zeros(2),
        headdim=2,
        d_state=3,
        chunk_size=4,
        D_has_hdim=False,
    )


@pytest.mark.parametrize("length", test_config["test_single_rank_ssd_length"])
@pytest.mark.parametrize("return_state,cached_start", test_config["test_single_rank_ssd_state_modes"])
def test_single_rank_ssd_matches_scalar_state_recurrence(length, return_state, cached_start):
    """Author: gai0718; Date: 2026-10-27; Description: SSD recurrence/padding; Remarks: CPU BF16."""
    config = configuration()
    config['dt_bias'] = config['dt_bias'].bfloat16()
    generator = torch.Generator().manual_seed(1723)
    x = (torch.randn(1, length, 4, generator=generator) / 4).bfloat16()
    dt = (torch.randn(1, length, 2, generator=generator) / 4).bfloat16()
    A = torch.tensor([-0.5, -0.8], dtype=torch.bfloat16)
    B = (torch.randn(1, length, 3, generator=generator) / 4).bfloat16()
    C = (torch.randn(1, length, 3, generator=generator) / 4).bfloat16()
    D = torch.tensor([0.1, 0.2], dtype=torch.bfloat16)
    inputs = ssd.ProcessInputs(x=x, dt=dt, A=A, B=B, C=C, D=D)
    options = ssd.StateOptions(return_final_state=return_state, cached_start=cached_start)
    with (
        patch.object(ssd.mpu, 'get_context_parallel_world_size', return_value=1),
        patch.object(ssd.mpu, 'get_context_parallel_rank', return_value=0),
        patch.object(ssd.mpu, 'get_context_parallel_group', return_value=None),
    ):
        actual = ssd.StateSpaceProcessor(config).process(inputs, options)
    output, final = actual if return_state or cached_start else (actual, options.final_state)
    state = torch.zeros(1, 2, 2, 3)
    reference = []
    steps = torch.nn.functional.softplus(dt.float()).clamp(0.01, 1.0)
    for index in range(length):
        token = x[:, index].float().reshape(1, 2, 2)
        decay = (A.float() * steps[:, index]).exp()
        state = (
            state * decay[:, :, None, None]
            + steps[:, index, :, None, None] * token[..., None] * B[:, index, None, None].float()
        )
        reference.append((state * C[:, index, None, None].float()).sum(-1) + D.float()[None, :, None] * token)
    expected = torch.stack(reference, 1)
    torch.testing.assert_close(output.float(), expected, atol=0.006, rtol=0.04)
    # Padding advances time by zero and leaves the final state unchanged.
    torch.testing.assert_close(final.float(), state, atol=0.006, rtol=0.04)


def test_configuration_validation_and_time_step_bounds():
    """Author: gai0718; Date: 2026-10-27; Description: SSD validation/clamp; Remarks: CPU."""
    with pytest.raises(ValueError, match='Missing config keys'):
        ssd.StateSpaceProcessor({})
    processor = ssd.StateSpaceProcessor(configuration())
    assert processor.h_ratio == 2
    dt = torch.tensor([[[-100.0, 100.0]]])
    torch.testing.assert_close(processor._process_time_step(dt), torch.tensor([[[0.01, 1.0]]]))
    assert processor._prepare_initial_states(None) is None
    states = torch.arange(24).reshape(1, 2, 3, 4)
    torch.testing.assert_close(processor._prepare_initial_states(states), states[:, None])


@pytest.mark.parametrize('dimensions', [2, 3, 4, 5])
def test_padding_dimensions_and_values(dimensions):
    """Author: gai0718; Date: 2026-10-27; Description: SSD padding validation; Remarks: CPU."""
    processor = ssd.StateSpaceProcessor(configuration())
    source = torch.ones(*([2] * dimensions))
    if dimensions not in [3, 4]:
        with pytest.raises(AssertionError, match='len'):
            processor._pad_sequence(source, 3)
    else:
        actual = processor._pad_sequence(source, 3)
        torch.testing.assert_close(actual[:, :2], source)
        assert actual.shape[1] == 5
        assert torch.count_nonzero(actual[:, 2:]) == 0
    assert processor._calculate_padding(8) == 0
    assert processor._calculate_padding(5) == 3


def test_segmented_sum_matches_explicit_intervals():
    """Author: gai0718; Date: 2026-10-27; Description: stable segmented sum; Remarks: CPU."""
    processor = ssd.StateSpaceProcessor(configuration())
    x = torch.tensor([[1.0, -2.0, 3.0, -4.0]])
    actual = processor._segmented_sum(x)
    expected = torch.full((1, 4, 4), -torch.inf)
    for row in range(4):
        for column in range(row + 1):
            expected[:, row, column] = x[:, column + 1 : row + 1].sum(-1)
    torch.testing.assert_close(actual, expected)


def test_context_parallel_ssd_path_combines_local_and_prior_rank_states():
    """Author: gai0718; Date: 2026-12-09; Description: SSD CP overlap and prefix merge; Remarks: CPU mocked collectives."""
    processor = ssd.StateSpaceProcessor(configuration())
    inputs = ssd.ProcessInputs(
        x=torch.ones(1, 4, 4),
        dt=torch.ones(1, 4, 2),
        A=-torch.ones(2),
        B=torch.ones(1, 4, 3),
        C=torch.arange(3, dtype=torch.float32).repeat(1, 4, 1),
        D=torch.ones(2),
    )
    diagonal = torch.ones(1, 1, 4, 2, 2)
    local_decay = torch.full((3, 1, 2), 0.5)
    local_state = torch.ones(3, 1, 2, 2, 3)
    state_decay = torch.ones(1, 2, 1, 4)

    def bmm(left, right):
        return torch.ones(left.shape[0], left.shape[1], right.shape[2])

    overlap = patch.object(
        ssd,
        'SSDAllgatherOverlapFn',
        SimpleNamespace(apply=Mock(return_value=(local_decay, local_state, diagonal, state_decay))),
    )
    with (
        patch.object(ssd.mpu, 'get_context_parallel_world_size', return_value=3),
        patch.object(ssd.mpu, 'get_context_parallel_rank', return_value=2),
        patch.object(ssd.mpu, 'get_context_parallel_group', return_value='cp'),
        patch.object(ssd.torch, 'bmm', side_effect=bmm),
        overlap,
    ):
        actual = processor.process(inputs)

    assert actual.shape == (1, 4, 2, 2)
    assert torch.isfinite(actual).all()
