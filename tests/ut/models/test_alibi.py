# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
"""Numerical and inference coverage for model ALiBi positional biases."""

from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from mindspeed_llm.tasks.models.common import alibi
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


@pytest.fixture(autouse=True)
def isolated_alibi():
    previous = alibi.Alibi._instance
    alibi.Alibi._instance = None
    with (
        patch.object(alibi.parallel_state, 'get_tensor_model_parallel_world_size', return_value=1),
        patch.object(alibi.parallel_state, 'get_tensor_model_parallel_rank', return_value=0),
    ):
        yield
    alibi.Alibi._instance = previous


@pytest.mark.parametrize("heads,slopes", test_config["test_bias_matches_relative_positions_heads"])
@pytest.mark.parametrize("square", test_config["test_bias_matches_relative_positions_square"])
@pytest.mark.parametrize("causal", test_config["test_bias_matches_relative_positions_causal"])
def test_bias_matches_relative_positions(heads, slopes, square, causal):
    """Author: gai0718; Date: 2026-10-27; Description: slopes and causal bias; Remarks: CPU."""
    actual = alibi.Alibi()._build_alibi_tensor(4, heads, square, causal)
    positions = torch.arange(4, dtype=torch.float32)
    positions = positions[None, :] - positions[:, None] if square else positions[None, :]
    expected = torch.tensor(slopes)[:, None, None] * positions
    if causal:
        expected = expected.expand(heads, 4, 4).clone()
        expected.masked_fill_(torch.ones(4, 4, dtype=torch.bool).triu(1), -torch.inf)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('rank', [0, 1])
def test_tensor_parallel_selects_head_partition(rank):
    """Author: gai0718; Date: 2026-10-27; Description: TP head partition; Remarks: CPU."""
    obj = alibi.Alibi()
    full = obj._build_alibi_tensor(5, 4, True, False)
    with (
        patch.object(alibi.parallel_state, 'get_tensor_model_parallel_world_size', return_value=2),
        patch.object(alibi.parallel_state, 'get_tensor_model_parallel_rank', return_value=rank),
    ):
        actual = obj._build_alibi_tensor(5, 4, True, False)
    torch.testing.assert_close(actual, full[rank * 2 : (rank + 1) * 2])


@pytest.mark.parametrize('mask_batches', [None, 1, 3])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_pse_expands_or_truncates_attention_masks(mask_batches, dtype):
    """Author: gai0718; Date: 2026-10-27; Description: batch masks and dtype; Remarks: NPU."""
    args = SimpleNamespace(
        num_attention_heads=2,
        square_alibi_mask=True,
        fill_neg_inf=True,
        params_dtype=dtype,
        use_kv_cache=False,
        do_train=True,
        use_flash_attn=False,
    )
    mask = torch.ones(4, 4, dtype=torch.bool).triu(1)
    if mask_batches is not None:
        mask = mask[None, None].repeat(mask_batches, 1, 1, 1)
    obj = alibi.Alibi()
    with patch.object(alibi, 'get_args', return_value=args):
        obj.get_alibi_pse(mask, 2, 4, 4)
    expected = obj._build_alibi_tensor(4, 2, True, True).to(dtype).repeat(2, 1, 1)
    torch.testing.assert_close(obj.alibi_pse.cpu(), expected)
    assert obj.alibi_pse.is_contiguous()
    assert obj.alibi_pse.device.type == 'npu'


@pytest.mark.parametrize('query_length', [1, 4])
@pytest.mark.parametrize('flash,training', [(False, False), (True, False), (True, True)])
def test_cached_decode_and_flash_bias_shape(query_length, flash, training):
    """Author: gai0718; Date: 2026-10-27; Description: KV decode and FA bias; Remarks: NPU."""
    args = SimpleNamespace(
        num_attention_heads=2,
        square_alibi_mask=True,
        fill_neg_inf=False,
        params_dtype=torch.float32,
        use_kv_cache=True,
        do_train=training,
        use_flash_attn=flash,
    )
    obj = alibi.Alibi()
    full = obj._build_alibi_tensor(4, 2, True, False)
    with patch.object(alibi, 'get_args', return_value=args):
        obj.get_alibi_pse(torch.zeros(4, 4, dtype=torch.bool), 2, query_length, 4)
    expected = full[:, -1:, :] if query_length == 1 else full
    torch.testing.assert_close(obj.alibi_tensor.cpu(), expected)
    repeats = query_length if flash and not training else 1
    torch.testing.assert_close(obj.alibi_pse.cpu(), expected.repeat(2, repeats, 1))


def test_singleton_reinitializes_cached_tensors():
    """Author: gai0718; Date: 2026-10-27; Description: singleton lifecycle; Remarks: CPU."""
    first = alibi.Alibi()
    first.alibi_tensor = torch.ones(1)
    second = alibi.Alibi()
    assert first is second
    assert second.alibi_tensor is None
