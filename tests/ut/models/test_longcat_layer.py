# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
"""LongCat dual attention/MLP residuals and recompute lifecycle."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from mindspeed_llm.tasks.models.transformer import longcat_transformer_layer as longcat
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


@pytest.mark.parametrize("communication", test_config["test_constructor_communication"])
def test_constructor_wires_both_attention_blocks(communication):
    """Author: gai0718; Date: 2026-10-29; Description: dual block module construction; Remarks: mocked base init."""
    config = SimpleNamespace(hidden_size=4, layernorm_epsilon=1e-6, context_parallel_size=2, cp_comm_type=communication)
    submodules = longcat.LongCatFlashTransformerLayerSubmodules()

    def initialize(obj, **kwargs):
        torch.nn.Module.__init__(obj)  # pylint: disable=unnecessary-dunder-call
        obj.config, obj.layer_number = config, 1

    with (
        patch.object(longcat.TransformerLayer, '__init__', initialize),
        patch.object(longcat, 'build_module', side_effect=lambda *a, **k: Mock()) as build,
    ):
        obj = longcat.LongCatFlashTransformerLayer(config, submodules, 1)
    attention_calls = [call for call in build.call_args_list if 'layer_number' in call.kwargs]
    assert len(attention_calls) == 2
    for call in attention_calls:
        assert call.kwargs.get('cp_comm_type') == (
            communication[1] if isinstance(communication, list) else communication
        )
    assert obj.self_attention_0 is not obj.self_attention_1
    assert obj.mlps_0 is not obj.mlps_1


@pytest.mark.parametrize("recompute_norm,recompute_mlp", test_config["test_dual_block_recompute"])
def test_dual_block_residual_and_checkpoint_equivalence(recompute_norm, recompute_mlp):
    """Author: gai0718; Date: 2026-10-29; Description: dual residual values/gradients; Remarks: CPU mocked checkpoint."""
    handlers = []

    def checkpoint():
        handler = SimpleNamespace(
            checkpoint=lambda function, *x: function(*x), discard_output_and_register_recompute=Mock()
        )
        handlers.append(handler)
        return handler

    def bda(*_args):
        def apply(output, residual, _dropout):
            return output[0] + residual

        return apply

    obj = SimpleNamespace(
        recompute_input_layernorm=recompute_norm,
        recompute_pre_mlp_layernorm=recompute_norm,
        recompute_mlp=recompute_mlp,
        input_layernorm_0=lambda x: x,
        input_layernorm_1=lambda x: x,
        pre_mlp_layernorm_0=lambda x: x,
        pre_mlp_layernorm_1=lambda x: x,
        self_attention_0=lambda x, **k: (2 * x, None),
        self_attention_1=lambda x, **k: (3 * x, None),
        mlp=lambda x: (5 * x, None),
        mlps_0=lambda x: (7 * x, None),
        mlps_1=lambda x: (11 * x, None),
        bias_dropout_add_exec_handler=nullcontext,
        self_attn_bda_0=bda,
        self_attn_bda_1=bda,
        mlps_bda_0=bda,
        mlps_bda_1=bda,
        training=True,
        hidden_dropout=0.0,
        config=SimpleNamespace(bias_dropout_fusion=False),
    )
    x = torch.ones(2, 1, 4, requires_grad=True)
    with (
        patch.object(longcat, 'get_args', return_value=SimpleNamespace()),
        patch.object(longcat.tensor_parallel, 'CheckpointWithoutOutput', side_effect=checkpoint),
        patch.object(
            longcat.tensor_parallel, 'checkpoint', side_effect=lambda function, flag, *x: function(*x)
        ) as mlp_checkpoint,
    ):
        actual, context = longcat.LongCatFlashTransformerLayer.forward(obj, x)
    torch.testing.assert_close(actual, x * 1167)
    assert context is None
    actual.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 1167))
    assert len(handlers) == (4 if recompute_norm else 0)
    for handler in handlers:
        handler.discard_output_and_register_recompute.assert_called_once()
    assert mlp_checkpoint.call_count == (2 if recompute_mlp else 0)
