# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
"""O2 AdamW state, validation, and real NPU update regression tests."""

import copy
from pathlib import Path

import pytest
import torch

from mindspeed_llm.tasks.models.common.adamw import O2AdamW
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


@pytest.mark.parametrize("kwargs,message", test_config["test_invalid_hyperparameters"])
def test_invalid_hyperparameters(kwargs, message):
    """Author: gai0718; Date: 2026-10-27; Description: optimizer validation; Remarks: CPU."""
    with pytest.raises(ValueError, match=message):
        O2AdamW([torch.nn.Parameter(torch.ones(2))], **kwargs)


@pytest.mark.parametrize('maximize', [False, True])
def test_npu_updates_match_adamw_with_bf16_moments(maximize):
    """Author: gai0718; Date: 2026-10-27; Description: multi-step fused update; Remarks: 1 NPU."""
    dtype = torch.float32
    initial = torch.tensor([0.5, -0.75, 1.25, -2.0], dtype=dtype)
    parameter = torch.nn.Parameter(initial.npu())
    untouched = torch.nn.Parameter(torch.ones(4, device='npu', dtype=dtype))
    optimizer = O2AdamW(
        [parameter, untouched], lr=0.03, betas=(0.8, 0.95), weight_decay=0.1, eps=1e-6, maximize=maximize
    )
    reference = initial.float()
    moment, variance = torch.zeros(4), torch.zeros(4)
    for step in range(1, 4):
        gradient = torch.tensor([0.25, -0.5, 0.125, 0.75], dtype=dtype) * step
        parameter.grad = gradient.npu()
        signed_gradient = -gradient.float() if maximize else gradient.float()
        moment = 0.8 * moment + 0.2 * signed_gradient
        variance = 0.95 * variance + 0.05 * signed_gradient.square()
        reference = (
            (
                reference * (1 - 0.03 * 0.1)
                - 0.03 * (moment / (1 - 0.8**step)) / ((variance / (1 - 0.95**step)).sqrt() + 1e-6)
            )
            .to(dtype)
            .float()
        )
        assert optimizer.step() is None
        torch.testing.assert_close(parameter.cpu().float(), reference, atol=0.012, rtol=0.012)
        state = optimizer.state[parameter]
        assert state['exp_avg'].dtype == torch.bfloat16
        assert state['exp_avg_sq'].dtype == torch.bfloat16
        torch.testing.assert_close(state['exp_avg'].cpu(), moment.bfloat16(), atol=0.002, rtol=0.01)
        torch.testing.assert_close(state['exp_avg_sq'].cpu(), variance.bfloat16(), atol=0.002, rtol=0.01)
        moment, variance = moment.bfloat16().float(), variance.bfloat16().float()
    assert optimizer.param_groups[0]['step'] == 3
    assert untouched not in optimizer.state
    torch.testing.assert_close(untouched.cpu(), torch.ones(4, dtype=dtype))


def test_closure_and_state_dict_round_trip():
    """Author: gai0718; Date: 2026-10-27; Description: closure and resume; Remarks: 1 NPU."""
    parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0], device='npu'))
    optimizer = O2AdamW([parameter])

    def closure():
        optimizer.zero_grad()
        loss = parameter.square().sum()
        loss.backward()
        return loss

    loss = optimizer.step(closure)
    torch.testing.assert_close(loss.cpu(), torch.tensor(5.0))
    saved = copy.deepcopy(optimizer.state_dict())
    resumed_parameter = torch.nn.Parameter(parameter.detach().clone())
    resumed = O2AdamW([resumed_parameter])
    resumed.load_state_dict(saved)
    for p in [parameter, resumed_parameter]:
        p.grad = torch.tensor([0.3, -0.4], device='npu')
    optimizer.step()
    resumed.step()
    torch.testing.assert_close(parameter, resumed_parameter)
    assert resumed.param_groups[0]['step'] == 2


def test_sparse_gradient_is_rejected():
    """Author: gai0718; Date: 2026-10-27; Description: sparse validation; Remarks: CPU."""
    parameter = torch.nn.Parameter(torch.ones(3))
    parameter.grad = torch.sparse_coo_tensor(torch.tensor([[1]]), torch.tensor([1.0]), (3,))
    with pytest.raises(RuntimeError, match='sparse gradients'):
        O2AdamW([parameter]).step()


def test_legacy_state_defaults_and_amsgrad_initialization(monkeypatch):
    """Author: gai0718; Date: 2026-10-27; Description: legacy defaults and AMS state; Remarks: CPU."""
    from mindspeed_llm.tasks.models.common import adamw

    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = O2AdamW([parameter], amsgrad=True)
    parameter.grad = torch.ones_like(parameter)
    with monkeypatch.context() as context:
        context.setattr(adamw, '_o2_adamw', lambda *a, **kw: None)
        optimizer.step()
    assert optimizer.state[parameter]['max_exp_avg_sq'].dtype == torch.bfloat16
    saved = optimizer.state_dict()
    del saved['param_groups'][0]['amsgrad']
    del saved['param_groups'][0]['maximize']
    optimizer.load_state_dict(saved)
    assert optimizer.param_groups[0]['amsgrad'] is False
    assert optimizer.param_groups[0]['maximize'] is False
