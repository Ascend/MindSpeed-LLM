# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
"""Fused MLP autograd against an independent unfused PyTorch graph."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F

from mindspeed_llm.tasks.models.transformer import fast_mlp
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


def swiglu(x, dim=-1):
    left, right = x.chunk(2, dim)
    return F.silu(left) * right


def swiglu_backward(grad, x, dim):
    left, right = x.chunk(2, dim)
    sigmoid = left.sigmoid()
    return torch.cat([grad * right * sigmoid * (1 + left * (1 - sigmoid)), grad * F.silu(left)], dim)


@pytest.mark.parametrize("reshape,use_bias", test_config["test_fused_mlp_forward_and_backward_match_unfused"])
def test_fused_mlp_forward_and_backward_match_unfused(reshape, use_bias):
    """Author: gai0718; Date: 2026-10-27; Description: SwiGLU gradients/reshape; Remarks: CPU mocked collectives."""
    generator = torch.Generator().manual_seed(1723)
    shape = (2, 3, 4) if reshape else (6, 4)
    tensors = [
        torch.randn(shape, generator=generator),
        torch.randn(8, 4, generator=generator),
        torch.randn(8, generator=generator) if use_bias else None,
        torch.randn(4, 4, generator=generator),
        torch.randn(4, generator=generator) if use_bias else None,
    ]
    fused_inputs = [x.clone().requires_grad_() if x is not None else None for x in tensors]
    reference_inputs = [x.clone().requires_grad_() if x is not None else None for x in tensors]
    handle = Mock()

    def gather_mm(x, weight, *args, **kwargs):
        return x @ weight, x.clone()

    with (
        patch.object(fast_mlp.torch_npu, 'npu_all_gather_base_mm', side_effect=gather_mm),
        patch.object(fast_mlp.torch_npu, 'npu_mm_reduce_scatter_base', side_effect=lambda x, w, *a, **k: x @ w),
        patch.object(fast_mlp.torch_npu, 'npu_swiglu', side_effect=swiglu),
        patch.object(fast_mlp.torch_npu, 'npu_swiglu_backward', side_effect=swiglu_backward),
        patch.object(fast_mlp, '_gather_along_first_dim_async', side_effect=lambda x: (x, handle)),
        patch.object(fast_mlp, '_reduce_scatter_along_first_dim_async', side_effect=lambda x: (x, handle)),
    ):
        actual = fast_mlp._FusedParallelMLPFunction.apply(*fused_inputs, 'comm', 1, reshape, False)
        x, up, up_bias, down, down_bias = reference_inputs
        expected = F.linear(swiglu(F.linear(x, up, up_bias)), down, down_bias)
        gradient = torch.randn(actual.shape, generator=generator)
        actual.backward(gradient)
        expected.backward(gradient)
    torch.testing.assert_close(actual, expected)
    for fused, reference in zip(fused_inputs, reference_inputs):
        if fused is not None:
            torch.testing.assert_close(fused.grad, reference.grad, atol=3e-5, rtol=3e-5)
    assert handle.wait.call_count == 2


@pytest.mark.parametrize('model_type', ['legacy', 'mcore', 'unsupported'])
@pytest.mark.parametrize('reshape', [False, True])
def test_forward_initializes_communication_once(model_type, reshape):
    """Author: gai0718; Date: 2026-10-27; Description: model projection selection; Remarks: mocked collective."""
    linear1 = SimpleNamespace(weight=object(), bias=None, gradient_accumulation_fusion=False)
    linear2 = SimpleNamespace(weight=object(), bias=None, gradient_accumulation_fusion=False)
    obj = SimpleNamespace()
    if model_type == 'legacy':
        obj.dense_h_to_4h, obj.dense_4h_to_h = linear1, linear2
    elif model_type == 'mcore':
        obj.linear_fc1, obj.linear_fc2 = linear1, linear2
    group = Mock()
    group._get_backend.return_value.get_hccl_comm_name.return_value = 'test_comm'
    x = torch.ones((2, 3, 4) if reshape else (6, 4))
    with (
        patch.object(fast_mlp, 'get_tensor_model_parallel_group', return_value=group) as get_group,
        patch.object(fast_mlp, 'get_tensor_model_parallel_world_size', return_value=2),
        patch.object(torch.distributed, 'get_rank', return_value=0),
        patch.object(torch.distributed, 'get_global_rank', return_value=0),
        patch.object(fast_mlp._FusedParallelMLPFunction, 'apply', return_value=x) as apply,
    ):
        if model_type == 'unsupported':
            with pytest.raises(ValueError, match='Unsupported model type'):
                fast_mlp.ParallelSwigluMLPForward(obj, x)
            return
        for _ in range(2):
            actual, bias = fast_mlp.ParallelSwigluMLPForward(obj, x)
            assert actual is x and bias is None
        assert get_group.call_count == 1
        assert apply.call_args.args[1] is linear1.weight
        assert apply.call_args.args[3] is linear2.weight
        assert obj.reshape == reshape
        assert obj.world_size == 2


@pytest.mark.parametrize('zero_out', [False, True])
def test_backward_accumulates_fused_weights(zero_out):
    """Author: gai0718; Date: 2026-12-09; Description: fused gradient accumulation; Remarks: CPU mocked collectives."""
    x = torch.randn(2, 4, requires_grad=True)
    weight_up = torch.nn.Parameter(torch.randn(8, 4))
    weight_down = torch.nn.Parameter(torch.randn(4, 4))
    weight_up.main_grad = torch.zeros_like(weight_up)
    weight_down.main_grad = torch.zeros_like(weight_down)
    weight_up.zero_out_wgrad = zero_out
    weight_down.zero_out_wgrad = zero_out
    weight_up.grad_added_to_main_grad = False
    weight_down.grad_added_to_main_grad = False
    handle = Mock()
    accumulate = Mock()

    with (
        patch.object(fast_mlp.torch_npu, 'npu_all_gather_base_mm', side_effect=lambda x, w, *a, **k: (x @ w, x)),
        patch.object(fast_mlp.torch_npu, 'npu_mm_reduce_scatter_base', side_effect=lambda x, w, *a, **k: x @ w),
        patch.object(fast_mlp.torch_npu, 'npu_swiglu', side_effect=swiglu),
        patch.object(fast_mlp.torch_npu, 'npu_swiglu_backward', side_effect=swiglu_backward),
        patch.object(fast_mlp, '_gather_along_first_dim_async', return_value=(x, handle)),
        patch.object(fast_mlp, '_reduce_scatter_along_first_dim_async', return_value=(torch.randn_like(x), handle)),
        patch.object(fast_mlp, 'fused_weight_gradient_mlp_cuda', SimpleNamespace(wgrad_gemm_accum_fp32=accumulate)),
        patch.object(fast_mlp.torch.cuda, 'current_device', return_value='cpu'),
    ):
        output = fast_mlp._FusedParallelMLPFunction.apply(x, weight_up, None, weight_down, None, 'comm', 1, False, True)
        output.sum().backward()

    assert accumulate.call_count == 2
    assert weight_up.grad_added_to_main_grad is True
    assert weight_down.grad_added_to_main_grad is True


def test_backward_rejects_non_fp32_fused_weight_gradient():
    """Author: gai0718; Date: 2026-12-09; Description: fused gradient dtype validation; Remarks: CPU mocked collectives."""
    x = torch.randn(2, 4, requires_grad=True)
    weight_up = torch.nn.Parameter(torch.randn(8, 4))
    weight_down = torch.nn.Parameter(torch.randn(4, 4))
    weight_up.main_grad = torch.zeros(8, 4, dtype=torch.float16)
    weight_down.main_grad = torch.zeros(4, 4, dtype=torch.float16)
    handle = Mock()

    with (
        patch.object(fast_mlp.torch_npu, 'npu_all_gather_base_mm', side_effect=lambda x, w, *a, **k: (x @ w, x)),
        patch.object(fast_mlp.torch_npu, 'npu_mm_reduce_scatter_base', side_effect=lambda x, w, *a, **k: x @ w),
        patch.object(fast_mlp.torch_npu, 'npu_swiglu', side_effect=swiglu),
        patch.object(fast_mlp.torch_npu, 'npu_swiglu_backward', side_effect=swiglu_backward),
        patch.object(fast_mlp, '_gather_along_first_dim_async', return_value=(x, handle)),
        patch.object(fast_mlp, '_reduce_scatter_along_first_dim_async', return_value=(torch.randn_like(x), handle)),
    ):
        output = fast_mlp._FusedParallelMLPFunction.apply(x, weight_up, None, weight_down, None, 'comm', 1, False, True)
        with pytest.raises(RuntimeError, match='Unsupported gradient type'):
            output.sum().backward()
