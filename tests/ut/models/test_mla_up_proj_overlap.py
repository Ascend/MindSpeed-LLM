# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from mindspeed_llm.tasks.models.transformer import mla_up_proj_overlap_tp_comm as overlap
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


class Work:
    def wait(self):
        return None


def test_gather_autograd_uses_reduce_scatter_in_backward():
    """Author: gai0718; Date: 2026-10-30; Description: asynchronous gather gradient contract; Remarks: mocked collective."""
    source = torch.ones(2, 1, requires_grad=True)
    gathered = torch.cat((source.detach(), source.detach()), dim=0)
    handle = Work()
    with (
        patch.object(overlap, 'async_all_gather', return_value=(None, gathered, handle)),
        patch.object(overlap, '_reduce_scatter_along_first_dim', return_value=torch.full_like(source, 3.0)) as reduce,
    ):
        output, returned_handle = overlap.async_all_gather_with_backward_reduce_scatter(source, 'tp')
        output.sum().backward()
    assert output is gathered and returned_handle is handle
    reduce.assert_called_once()
    torch.testing.assert_close(source.grad, torch.full_like(source, 3.0))


def test_no_allgather_context_replaces_output_and_restores_collective():
    """Author: gai0718; Date: 2026-10-30; Description: temporary gather buffer substitution; Remarks: CPU."""
    expected = torch.arange(6).reshape(2, 3)
    output = torch.zeros_like(expected)
    original = torch.distributed._all_gather_base
    with overlap.NoAllGatherContext(expected):
        assert torch.distributed._all_gather_base is not original
        torch.distributed._all_gather_base(output, torch.ones_like(expected))
        assert output.data_ptr() == expected.data_ptr()
    assert torch.distributed._all_gather_base is original


@pytest.mark.parametrize("divide_qk", test_config["test_up_projection_divide_qk"])
def test_up_projection_builds_padded_or_separated_qk_outputs(divide_qk):
    """Author: gai0718; Date: 2026-10-30; Description: MLA projection output layouts; Remarks: mocked TP size one."""
    q_compressed = torch.zeros(2, 1, 3)
    kv_compressed = torch.zeros_like(q_compressed)
    k_pos_emb = torch.ones(2, 1, 2)
    q_nope = torch.ones(2, 1, 2)
    q_rope = torch.full((2, 1, 2), 2.0)
    k_nope = torch.full((2, 1, 2), 3.0)
    value_projection = torch.full((2, 1, 2), 4.0)
    args = SimpleNamespace(mla_fa_divide_qk=divide_qk, schedules_method='standard', mla_fa_padding=True)

    def projection(result):
        return lambda tensor: (result, None)

    context = SimpleNamespace(
        kv_layernorm=lambda tensor: tensor,
        q_layernorm=lambda tensor: tensor,
        linear_kv_nope=projection(k_nope),
        linear_v=projection(value_projection),
        linear_qk_nope=projection(q_nope),
        linear_qk_rope=projection(q_rope),
        num_attention_heads_per_partition=1,
        qk_pos_emb_head_dim=2,
        a2a_hooked_on_attention=False,
        config=SimpleNamespace(),
        recompute_mla_up_proj=False,
        use_flash_attn=True,
        q_head_dim=4,
        v_head_dim=2,
        mla_fa_without_pad=False,
        shape_order='TND',
        fa_padding_length=6,
    )

    with (
        patch.object(overlap.parallel_state, 'get_tensor_model_parallel_world_size', return_value=1),
        patch.object(overlap.parallel_state, 'get_tensor_model_parallel_group', return_value='tp'),
        patch.object(overlap, 'get_args', return_value=args),
    ):
        query, key, value = overlap.mla_up_projection_overlap_tp_comm(
            q_compressed, kv_compressed, k_pos_emb, (None, None), None, context
        )

    if divide_qk:
        assert isinstance(query, list) and isinstance(key, list)
        assert query[0].shape == query[1].shape == (2, 1, 1, 2)
        assert key[0].shape == key[1].shape == (2, 1, 1, 2)
        assert value.shape == (2, 1, 1, 2)
    else:
        assert query.shape == key.shape == value.shape == (2, 1, 1, 6)
        torch.testing.assert_close(query[..., :4], torch.cat((q_nope, q_rope), dim=-1).unsqueeze(2))
        torch.testing.assert_close(key[..., :4], torch.cat((k_nope, k_pos_emb), dim=-1).unsqueeze(2))


@pytest.mark.parametrize(
    "schedule,post_process,recompute,expected",
    test_config["test_up_projection_recompute_policy"],
)
def test_up_projection_recompute_policy(schedule, post_process, recompute, expected):
    """Author: gai0718; Date: 2026-10-30; Description: recompute schedule selection; Remarks: mocked pipeline stage."""
    args = SimpleNamespace(schedules_method=schedule)
    with patch.object(overlap, 'get_post_process_flag', return_value=post_process):
        assert overlap.should_recompute_mla_up_proj(args, recompute) is expected


def test_up_projection_recompute_uses_checkpoint_without_output():
    """Author: gai0718; Date: 2026-10-30; Description: recompute path retains checkpoint handle; Remarks: CPU."""
    args = SimpleNamespace(mla_fa_divide_qk=False, schedules_method='dualpipev')
    context = SimpleNamespace(
        kv_layernorm=lambda tensor: tensor,
        q_layernorm=lambda tensor: tensor,
        linear_kv_nope=lambda tensor: (torch.ones(2, 1, 2), None),
        linear_v=lambda tensor: (torch.ones(2, 1, 2), None),
        linear_qk_nope=lambda tensor: (torch.ones(2, 1, 2), None),
        linear_qk_rope=lambda tensor: (torch.ones(2, 1, 2), None),
        num_attention_heads_per_partition=1,
        qk_pos_emb_head_dim=2,
        a2a_hooked_on_attention=False,
        config=SimpleNamespace(),
        recompute_mla_up_proj=True,
        use_flash_attn=False,
        q_head_dim=4,
        v_head_dim=4,
        mla_fa_without_pad=True,
        shape_order='TND',
        fa_padding_length=4,
    )

    class Checkpoint:
        def checkpoint(self, function, distribute, *inputs):
            assert distribute is False
            return function(*inputs)

    with (
        patch.object(overlap.parallel_state, 'get_tensor_model_parallel_world_size', return_value=1),
        patch.object(overlap.parallel_state, 'get_tensor_model_parallel_group', return_value='tp'),
        patch.object(overlap, 'get_args', return_value=args),
        patch.object(overlap, 'get_post_process_flag', return_value=False),
        patch.object(overlap, 'CheckpointWithoutOutput', return_value=Checkpoint()) as checkpoint,
    ):
        query, key, value = overlap.mla_up_projection_overlap_tp_comm(
            torch.zeros(2, 1, 3), torch.zeros(2, 1, 3), torch.ones(2, 1, 2), (None, None), None, context
        )

    assert context.recompute_mla_up_proj_ckpt is checkpoint.return_value
    assert query.shape == key.shape == (2, 1, 1, 4)
    assert value.shape == (2, 1, 1, 2)
