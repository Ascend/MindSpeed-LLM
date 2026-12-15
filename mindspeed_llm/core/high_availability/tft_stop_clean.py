# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
# Copyright 2024 Huawei Technologies Co., Ltd.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import time
from logging import getLogger

import torch
import torch_npu
from megatron.training import get_args
from mindio_ttp.framework_ttp.ttp_decorator import tft_get_repair_type

from .utils import ha_constant

ttp_logger = getLogger(__name__)


def stop_callback(train_args, ctx):
    # stop and clean device
    device = torch.npu.current_device()
    ret = torch_npu.npu.stop_device(device)
    if ret is not None and ret != ha_constant.RET_OK:
        raise RuntimeError("stop failed,end stop callback")


def clean_callback(is_uce_error: bool, train_args, ctx):
    """
    this function do:
    1) get UCE check result from torch_npu
    2) do some clear before rebuild (avoid OOM) when the check result is UCE_HIGH_LEVEL
    3) HCCL resume and restart device
    """
    device = torch.npu.current_device()
    rank = torch.distributed.get_rank()
    ret = ha_constant.RET_OK
    start_time = time.time()
    unset_gather_handle(train_args)
    if is_uce_error:
        check_memory_result = torch_npu.npu.check_uce_in_memory(device)
        ttp_logger.info(f"rank {rank} check uce memory result: {check_memory_result}")
        if check_memory_result == ha_constant.UCE_LOW_LEVEL:  # no need rebuild
            ret = ha_constant.RET_NO_REBUILD
        elif check_memory_result == ha_constant.UCE_HIGH_LEVEL:  # need rebuild
            model = train_args[ha_constant.MODEL_INDEX]
            optim = train_args[ha_constant.OPTIM_INDEX]
            optim.update_npu_tensor_to_safe()
            model_update_npu_tensor_to_safe(model)
            ret = ha_constant.RET_OK
        else:  # exit
            ret = ha_constant.RET_ERROR
            ttp_logger.error(f"rank {rank} check uce memory result {ret} is abnormal, exiting...")

    clean_type = tft_get_repair_type()
    if clean_type == "retry":
        torch.distributed.reinit_process_group(group=None, rebuild_link=False)
    torch.npu.restart_device(device)

    ttp_logger.info(f'[clean] rank:{rank}, type:{clean_type}, cost:{time.time() - start_time:.3f}s, ret:{ret}')
    return ret


def _mark_router_buffers_safe(model):
    """Mark router bias and token statistics safe for UCE recovery."""
    from torch_npu.npu._recovery import update_npu_tensor_to_safe as update_tensor_to_safe

    for module in model.modules():
        if getattr(module, 'expert_bias', None) is not None:
            update_tensor_to_safe(module.expert_bias)
        # Hash routers can keep token counts even when expert_bias is None.
        if getattr(module, 'local_tokens_per_expert', None) is not None:
            update_tensor_to_safe(module.local_tokens_per_expert)


def model_update_npu_tensor_to_safe(models):
    from torch_npu.npu._recovery import update_npu_tensor_to_safe as update_tensor_to_safe

    for model in models:
        if get_args().moe_router_enable_expert_bias:
            _mark_router_buffers_safe(model)
        for buffer in model.buffers:
            for bucket in buffer.buckets:
                if bucket.param_data is not None:
                    update_tensor_to_safe(bucket.param_data)
                if bucket.grad_data is not None:
                    update_tensor_to_safe(bucket.grad_data)
        for buffer in model.expert_parallel_buffers:
            for bucket in buffer.buckets:
                if bucket.param_data is not None:
                    update_tensor_to_safe(bucket.param_data)
                if bucket.grad_data is not None:
                    update_tensor_to_safe(bucket.grad_data)


def unset_gather_handle(train_args):
    for model in train_args[ha_constant.MODEL_INDEX]:
        for bucket_group in model.bucket_groups:
            bucket_group.grad_reduce_handle = None
            bucket_group.param_gather_handle = None
            if bucket_group.next_param_gather_bucket_group:
                bucket_group.next_param_gather_bucket_group.param_gather_handle = None

        for bucket_group in model.expert_parallel_bucket_groups:
            bucket_group.grad_reduce_handle = None
            bucket_group.param_gather_handle = None
            if bucket_group.next_param_gather_bucket_group:
                bucket_group.next_param_gather_bucket_group.param_gather_handle = None


def torch_sync():
    rank = torch.distributed.get_rank()
    torch.cuda.synchronize()
    ttp_logger.debug(f"[Pause] rank: {rank} finish synchronize")
