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

import io
import time
from dataclasses import dataclass
from logging import getLogger

import torch
from megatron.core.num_microbatches_calculator import update_num_microbatches
from megatron.core.transformer.moe.moe_utils import get_updated_expert_bias
from megatron.training import get_args, get_timers
from megatron.training.checkpointing import (
    set_checkpoint_version,
    check_checkpoint_args,
    get_checkpoint_version,
    fix_query_key_value_ordering,
    load_checkpoint,
)
from megatron.training.utils import print_rank_0, unwrap_model
from mindio_ttp.framework_ttp import OptimizerType, RepairType
from mindio_ttp.framework_ttp.ttp_decorator import save_handler, tft_report_load_ckpt_step

from .tft_replica_group import get_repair_group, build_repair_group
from .utils import ha_constant
from .tft_precision_error_handler import modify_ckpt_step

ttp_logger = getLogger(__name__)

temp_memory_ckpt = None
load_ckpt = False


def maintain_router_bias_fp32(model):
    """Keep expert bias buffers in FP32 before checkpoint loading and training."""
    for chunk in unwrap_model(model):
        for module in chunk.modules():
            if getattr(module, 'expert_bias', None) is not None:
                module._maintain_float32_expert_bias()


@torch.no_grad()
def clear_router_statistics(model):
    """Discard token statistics before a new attempt or after rollback."""
    for chunk in unwrap_model(model):
        for module in chunk.modules():
            tokens = getattr(module, 'local_tokens_per_expert', None)
            if tokens is not None:
                tokens.zero_()


@torch.no_grad()
def prepare_router_bias_update():
    """Compute bias before Updating; keep the result local to begin_to_update."""
    train_args = save_handler._args
    config = train_args[ha_constant.CONFIG_INDEX]
    tokens_per_expert_list = []
    expert_bias_list = []
    for chunk in unwrap_model(train_args[ha_constant.MODEL_INDEX]):
        for module in chunk.modules():
            if getattr(module, 'expert_bias', None) is not None:
                tokens_per_expert_list.append(module.local_tokens_per_expert)
                expert_bias_list.append(module.expert_bias)
    if not expert_bias_list:
        return ()
    updated_bias = get_updated_expert_bias(
        torch.stack(tokens_per_expert_list),
        torch.stack(expert_bias_list),
        config.moe_router_bias_update_rate,
    )
    torch.npu.current_stream().synchronize()
    return zip(tokens_per_expert_list, expert_bias_list, updated_bias)


@torch.no_grad()
def apply_router_bias_update(updates):
    """Write prepared bias and consume statistics after entering Updating."""
    for tokens, bias, updated_bias in updates:
        tokens.zero_()
        bias.copy_(updated_bias)


def set_load_ckpt(status):
    global load_ckpt
    load_ckpt = status


def get_load_ckpt():
    global load_ckpt
    return load_ckpt


@dataclass
class LogSnapshot:
    iteration = None
    values = None


@dataclass
class LogArgs:
    losses_reduced_ = None
    grad_norm_ = None
    num_zeros_in_grad_ = None
    loss_size = None
    last_logged_iteration_ = None
    mtp_log_snapshot_ = None
    dsa_indexer_log_snapshot_ = None


def _use_deepseek_v4_cp(args):
    return (
        int(getattr(args, 'context_parallel_size', 1)) > 1
        and getattr(args, 'context_parallel_algo', '') == 'deepseek_v4_cp_algo'
    )


def _get_dsa_indexer_log_helper(args):
    if _use_deepseek_v4_cp(args):
        from mindspeed.core.transformer.deepseek_v4.indexer_loss import DSAIndexerLossLoggingHelper
    else:
        from mindspeed_llm.tasks.models.transformer.dsa_indexer import DSAIndexerLossLoggingHelper
    return DSAIndexerLossLoggingHelper


def snapshot_training_log_args(iteration):
    """Reduce and snapshot optional metrics before the training log is emitted."""
    args = get_args()
    if getattr(args, 'mtp_num_layers', None):
        from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper

        _snapshot_reduced_tracker(MTPLossLoggingHelper, iteration, 'mtp_log_snapshot_')
    if getattr(args, 'enable_dsa_indexer', False):
        _snapshot_reduced_tracker(_get_dsa_indexer_log_helper(args), iteration, 'dsa_indexer_log_snapshot_')


def _snapshot_reduced_tracker(helper, iteration, snapshot_attr):
    tracker = helper.tracker
    if 'values' not in tracker:
        snapshot = LogSnapshot()
        snapshot.iteration = iteration
    else:
        helper.reduce_loss_in_tracker()
        snapshot = LogSnapshot()
        snapshot.iteration = iteration
        snapshot.values = tracker['values'].detach().clone()
        tracker['log_reduced'] = True
    setattr(LogArgs, snapshot_attr, snapshot)


def restore_training_log_args(iteration):
    """Restore reduced optional metrics without running collectives during rollback."""
    args = get_args()
    if getattr(args, 'mtp_num_layers', None):
        from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper

        _restore_reduced_tracker(
            MTPLossLoggingHelper.tracker,
            LogArgs.mtp_log_snapshot_,
            iteration,
            args.mtp_num_layers,
            'MTP',
        )
    if getattr(args, 'enable_dsa_indexer', False):
        _restore_reduced_tracker(
            _get_dsa_indexer_log_helper(args).tracker,
            LogArgs.dsa_indexer_log_snapshot_,
            iteration,
            args.num_layers,
            'DSA indexer',
        )


def _restore_reduced_tracker(tracker, snapshot, iteration, expected_layers, metric_name):
    tracker.clear()
    if snapshot is None or snapshot.values is None:
        return
    if snapshot.iteration != iteration or snapshot.values.numel() != expected_layers:
        ttp_logger.warning(
            '%s log snapshot does not match rollback step %s, skip replaying this metric.',
            metric_name,
            iteration,
        )
        return
    tracker['values'] = snapshot.values.detach().clone()
    tracker['reduce_group'] = None
    tracker['avg_group'] = None
    tracker['log_reduced'] = True


def track_mtp_metrics(loss_scale, iteration, writer, wandb_writer=None, total_loss_dict=None):
    """Track MTP metrics without reducing an already snapshotted tracker again."""
    from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper

    tracker = MTPLossLoggingHelper.tracker
    if not tracker.pop('log_reduced', False):
        MTPLossLoggingHelper.reduce_loss_in_tracker()
    if 'values' not in tracker:
        return
    mtp_losses = tracker['values'] * loss_scale
    for i in range(mtp_losses.shape[0]):
        name = f'mtp_{i + 1} loss'
        loss = mtp_losses[i]
        if total_loss_dict is not None:
            total_loss_dict[name] = loss
        if writer is not None:
            writer.add_scalar(name, loss, iteration)
        if wandb_writer is not None:
            wandb_writer.log({name: loss}, iteration)

    for group_key in ['reduce_group', 'avg_group']:
        if (group := tracker.get(group_key)) is not None:
            torch.distributed.barrier(group)
            break
    MTPLossLoggingHelper.clean_loss_in_tracker()


def track_dsa_indexer_metrics(loss_scale, iteration, writer, wandb_writer=None, total_loss_dict=None):
    """Track DSA indexer metrics without reducing a snapshotted tracker again."""
    helper = _get_dsa_indexer_log_helper(get_args())
    tracker = helper.tracker
    if not tracker.pop('log_reduced', False):
        helper.reduce_loss_in_tracker()
    if 'values' not in tracker:
        return
    indexer_losses = tracker['values'] * loss_scale
    loss = indexer_losses.sum() / indexer_losses.shape[0]
    if total_loss_dict is not None:
        total_loss_dict['dsa_indexer_loss'] = loss
    if writer is not None:
        writer.add_scalar('dsa_indexer_loss', loss, iteration)
    if wandb_writer is not None:
        wandb_writer.log({'dsa_indexer_loss': loss}, iteration)
    helper.clean_loss_in_tracker()


def set_log_args(grad_norm, num_zeros_in_grad):
    LogArgs.grad_norm_ = grad_norm
    LogArgs.num_zeros_in_grad_ = num_zeros_in_grad


def tft_set_losses_reduced(losses=None):
    '''
    losses: [Tensor] for pipeline last stage
            [] for no pipeline last stage
    '''
    if torch.is_grad_enabled():
        snapshot_training_log_args(get_args().iteration + 1)
    LogArgs.losses_reduced_ = losses


def repair_callback(step: int, need_rebuild: bool, error_ranks: list, repair_info: dict, train_args, ctx):
    t1 = time.time()
    rank = torch.distributed.get_rank()
    optim_idxs = repair_info.get("type", OptimizerType.ATTENTION.value)
    repair_type = repair_info.get("repair_type", None)
    src_ranks = repair_info.get("src", None)
    dest_ranks = repair_info.get("dst", None)
    rank_list = repair_info.get("rank_list", None)
    ttp_logger.info(
        "[repair] rank %s, repair type:%s, src ranks:%s, dst ranks:%s, rank list:%s, optim idxs:%s, step:%s",
        rank,
        repair_type,
        src_ranks,
        dest_ranks,
        rank_list,
        optim_idxs,
        step,
    )

    if repair_type == RepairType.RT_SEND.value:
        send_rank_repair(src_ranks, dest_ranks, optim_idxs, rank_list, train_args)
    elif repair_type in [
        RepairType.RT_UCE_HIGHLEVEL.value,
        RepairType.RT_UCE_LOWLEVEL.value,
        RepairType.RT_RECV_REPAIR.value,
    ]:
        recv_rank_repair(src_ranks, dest_ranks, optim_idxs, rank_list, train_args)
    elif repair_type in [RepairType.RT_LOAD_CKPT.value, RepairType.RT_LOAD_REBUILD.value]:
        load_ckpt_repair(train_args)
    else:
        ttp_logger.error("[repair] rank %s received invalid repair type:%s", rank, repair_type)
        raise ValueError("repair type is invalid")
    ttp_logger.info(f'[repair] rank {rank} repair total time consumed:{time.time() - t1:.3f}s')


def send_rank_repair(src_ranks: list, dest_ranks: list, optim_idxs: list, rank_list: list, train_args):
    t1 = time.time()
    rank = torch.distributed.get_rank()
    build_repair_group(rank_list)
    group = get_repair_group()
    t2 = time.time()
    for idx, _ in enumerate(src_ranks):
        dest_rank, optim_idx = dest_ranks[idx], optim_idxs[idx]
        save_and_send_ckpt(dest_rank, optim_idx, train_args)

    t3 = time.time()
    for idx, _ in enumerate(src_ranks):
        dest_rank, optim_idx = dest_ranks[idx], optim_idxs[idx]
        train_args[ha_constant.OPTIM_INDEX].send_optim_param_state(dest_rank, group, optim_idx)

    t4 = time.time()
    convert_log_args_to_tensors()
    for dest_rank in dest_ranks:
        send_log_args(dest_rank)
    convert_log_tensors_to_args()

    t5 = time.time()
    ttp_logger.info(
        f"[repair] rank {rank} send total time consumed:{t5 - t1:.3f}s, "
        f"build repair group:{t2 - t1:.3f}s, "
        f"save and send ckpt:{t3 - t2:.3f}s, "
        f"send optim:{t4 - t3:.3f}s, "
        f"send log args:{t5 - t4:.3f}s."
    )


def save_and_send_ckpt(dest_rank, optim_idx, train_args):
    """
    Save memory checkpoint and send to dest rank.
    """
    t1 = time.time()
    rank = torch.distributed.get_rank()
    state_dict = save_memory_ckpt(
        train_args[ha_constant.OPTIM_INDEX],
        train_args[ha_constant.SCHEDULER_INDEX],
        optim_idx,
        train_args[ha_constant.MODEL_INDEX],
    )
    buffer = io.BytesIO()
    torch.save(state_dict, buffer)
    state_dict_bytes = buffer.getvalue()
    state_dict_tensor = torch.ByteTensor(torch.ByteStorage.from_buffer(state_dict_bytes)).to('npu')

    t2 = time.time()
    # Send tensor size first
    size_tensor = torch.tensor([state_dict_tensor.numel()], dtype=torch.long).to('npu')
    torch.distributed.send(size_tensor, dst=dest_rank, group=get_repair_group())

    # Send the serialized state_dict tensor
    torch.distributed.send(state_dict_tensor, dst=dest_rank, group=get_repair_group())

    ttp_logger.info(
        f"[repair] send rank {rank} save and serialize ckpt:{t2 - t1:.3f}s, send ckpt:{time.time() - t1:.3f}s"
    )


def recv_rank_repair(src_ranks: list, dest_ranks: list, optim_idxs: list, rank_list: list, train_args):
    t1 = time.time()
    rank = torch.distributed.get_rank()
    build_repair_group(rank_list)

    t3 = time.time()
    group = get_repair_group()
    for idx, src_rank in enumerate(src_ranks):
        dest_rank, optim_idx = dest_ranks[idx], optim_idxs[idx]
        recv_ckpt_from_peer(src_rank, dest_rank)

    t4 = time.time()
    # combine state_dict and once load,fix precision problem
    state_dict = temp_memory_ckpt
    load_memory_ckpt(
        train_args[ha_constant.MODEL_INDEX],
        train_args[ha_constant.OPTIM_INDEX],
        train_args[ha_constant.SCHEDULER_INDEX],
        state_dict,
    )

    t5 = time.time()
    for idx, src_rank in enumerate(src_ranks):
        dest_rank, optim_idx = dest_ranks[idx], optim_idxs[idx]
        train_args[ha_constant.OPTIM_INDEX].recv_and_load_optim_param_state(src_rank, group, optim_idx)

    t6 = time.time()
    # The failed rank's cached losses may be unsafe. Receive fresh values from the donor.
    LogArgs.loss_size = torch.empty(1, dtype=torch.long, device='cpu')
    LogArgs.grad_norm_ = torch.empty(1, dtype=torch.float32, device='cpu')
    LogArgs.num_zeros_in_grad_ = torch.empty(1, dtype=torch.float32, device='cpu')
    for src_rank in src_ranks:
        recv_log_args(src_rank)
    convert_log_tensors_to_args()

    t7 = time.time()
    ttp_logger.info(
        f"[repair] rank {rank} recv total time consumed:{t7 - t1:.3f}s, "
        f"rebuild:{t3 - t1:.3f}s, "
        f"recv ckpt:{t4 - t3:.3f}s, "
        f"load ckpt:{t5 - t4:.3f}s, "
        f"recv optim:{t6 - t5:.3f}s, "
        f"recv log args:{t7 - t6:.3f}s."
    )


def recv_ckpt_from_peer(src_rank, dest_rank):
    """
    receive memory checkpoint and repair train() param.
    """

    # Receive tensor size first
    size_tensor = torch.tensor([0], dtype=torch.long, device='npu')
    torch.distributed.recv(size_tensor, src=src_rank, group=get_repair_group())
    size = size_tensor.item()

    # Receive the serialized state_dict tensor
    state_dict_tensor = torch.empty(size, dtype=torch.uint8, device='npu')
    torch.distributed.recv(state_dict_tensor, src=src_rank, group=get_repair_group())

    # Deserialize the state_dict
    state_dict_bytes = state_dict_tensor.cpu().numpy().tobytes()
    buffer = io.BytesIO(state_dict_bytes)

    device_count = torch.npu.device_count()
    if device_count == 0:
        raise ValueError("torch.npu.device_count return 0!")

    map_location = {'npu:' + str(src_rank % device_count): 'npu:' + str(dest_rank % device_count)}

    loaded_state_dict = torch.load(buffer, map_location=map_location, weights_only=False)
    set_memory_ckpt(loaded_state_dict)


def set_memory_ckpt(ckpt):
    global temp_memory_ckpt
    if temp_memory_ckpt is None:
        temp_memory_ckpt = ckpt
    else:
        update_memory_ckpt(temp_memory_ckpt, ckpt)


def unset_memory_ckpt():
    global temp_memory_ckpt
    temp_memory_ckpt = None


def convert_log_args_to_tensors():
    LogArgs.grad_norm_ = torch.tensor([-1 if LogArgs.grad_norm_ is None else LogArgs.grad_norm_], dtype=torch.float32)
    LogArgs.num_zeros_in_grad_ = torch.tensor(
        [-1 if LogArgs.num_zeros_in_grad_ is None else LogArgs.num_zeros_in_grad_], dtype=torch.float32
    )
    if LogArgs.losses_reduced_:
        LogArgs.losses_reduced_ = average_losses_across_microbatches(LogArgs.losses_reduced_)
    LogArgs.loss_size = torch.tensor(
        [-1 if LogArgs.losses_reduced_ is None else len(LogArgs.losses_reduced_)], dtype=torch.long
    )


def average_losses_across_microbatches(losses_reduced_):
    loss_dict = {}
    for key in losses_reduced_[0]:
        losses_reduced_for_key = [x[key] for x in losses_reduced_]
        if len(losses_reduced_for_key) == 0:
            raise ValueError("len of losses_reduced_for_key is 0!")
        total_loss = sum(t[0] for t in losses_reduced_for_key)
        total_samples = sum(t[1] for t in losses_reduced_for_key)
        loss_dict[key] = total_loss / total_samples
    return [loss_dict]


def convert_log_tensors_to_args():
    LogArgs.grad_norm_ = LogArgs.grad_norm_.item() if LogArgs.grad_norm_.item() != -1 else None
    LogArgs.num_zeros_in_grad_ = LogArgs.num_zeros_in_grad_.item() if LogArgs.num_zeros_in_grad_.item() != -1 else None
    LogArgs.loss_size = None


def _send_reduced_loss(dest_rank, snapshot):
    values = snapshot.values if snapshot is not None else None
    iteration = snapshot.iteration if snapshot is not None else None
    if values is not None and iteration is None:
        raise ValueError('A reduced log snapshot must have an iteration')
    num_layers = 0 if values is None else values.numel()
    header = torch.tensor([-1 if iteration is None else iteration, num_layers], dtype=torch.long)
    torch.distributed.send(header, dst=dest_rank, group=get_repair_group(True))
    if num_layers:
        torch.distributed.send(values, dst=dest_rank, group=get_repair_group())


def _recv_reduced_loss(src_rank, expected_layers):
    header = torch.empty(2, dtype=torch.long)
    torch.distributed.recv(header, src=src_rank, group=get_repair_group(True))
    iteration, num_layers = header.tolist()
    if num_layers not in (0, expected_layers) or (num_layers and iteration < 0):
        raise ValueError(f'Invalid reduced log snapshot header: {header.tolist()}')
    snapshot = LogSnapshot()
    snapshot.iteration = iteration if iteration >= 0 else None
    if num_layers:
        snapshot.values = torch.empty(num_layers, dtype=torch.float32, device='npu')
        torch.distributed.recv(snapshot.values, src=src_rank, group=get_repair_group())
    return snapshot


def send_log_args(dest_rank):
    torch.distributed.send(LogArgs.loss_size, dst=dest_rank, group=get_repair_group(True))
    if LogArgs.loss_size.item() >= 0:
        for losses in LogArgs.losses_reduced_:  # pylint: disable=not-an-iterable
            torch.distributed.send(losses["lm loss"], dst=dest_rank, group=get_repair_group())
    torch.distributed.send(LogArgs.grad_norm_, dst=dest_rank, group=get_repair_group(True))
    torch.distributed.send(LogArgs.num_zeros_in_grad_, dst=dest_rank, group=get_repair_group(True))
    args = get_args()
    if getattr(args, 'mtp_num_layers', None):
        _send_reduced_loss(dest_rank, LogArgs.mtp_log_snapshot_)
    if getattr(args, 'enable_dsa_indexer', False):
        _send_reduced_loss(dest_rank, LogArgs.dsa_indexer_log_snapshot_)


def recv_log_args(src_rank):
    torch.distributed.recv(LogArgs.loss_size, src=src_rank, group=get_repair_group(True))
    if LogArgs.loss_size.item() >= 0:
        LogArgs.losses_reduced_ = [
            {'lm loss': torch.empty(1, dtype=torch.float32, device='npu')} for _ in range(LogArgs.loss_size.item())
        ]
        for losses in LogArgs.losses_reduced_:  # pylint: disable=not-an-iterable
            torch.distributed.recv(losses["lm loss"], src=src_rank, group=get_repair_group())
    else:
        LogArgs.losses_reduced_ = None
    torch.distributed.recv(LogArgs.grad_norm_, src=src_rank, group=get_repair_group(True))
    torch.distributed.recv(LogArgs.num_zeros_in_grad_, src=src_rank, group=get_repair_group(True))
    args = get_args()
    if getattr(args, 'mtp_num_layers', None):
        LogArgs.mtp_log_snapshot_ = _recv_reduced_loss(src_rank, args.mtp_num_layers)
    if getattr(args, 'enable_dsa_indexer', False):
        LogArgs.dsa_indexer_log_snapshot_ = _recv_reduced_loss(src_rank, args.num_layers)


def load_ckpt_repair(train_args):
    args, timers = get_args(), get_timers()
    args.consumed_train_samples, args.consumed_valid_samples = 0, 0
    no_load_optim, args.no_load_optim = args.no_load_optim, None
    no_load_rng, args.no_load_rng = args.no_load_rng, None

    global load_ckpt
    load_ckpt = True

    from megatron.training.training import get_optimizer_param_scheduler

    opt_param_scheduler = get_optimizer_param_scheduler(train_args[ha_constant.OPTIM_INDEX])
    train_args[ha_constant.SCHEDULER_INDEX] = opt_param_scheduler
    timers('load-checkpoint', log_level=0).start(barrier=True)
    modify_ckpt_step(args.load)
    args.iteration, args.num_floating_point_operations_so_far = load_checkpoint(
        train_args[ha_constant.MODEL_INDEX],
        train_args[ha_constant.OPTIM_INDEX],
        train_args[ha_constant.SCHEDULER_INDEX],
    )
    timers('load-checkpoint').stop(barrier=True)
    timers.log(['load-checkpoint'])

    if args.iteration == 0:
        ttp_logger.error("[repair] rank %s failed to load ckpt, could not find any file", args.rank)
        raise Exception("No ckpt found attempting to load ckpt repair")
    tft_report_load_ckpt_step(args.iteration)
    args.no_load_optim = no_load_optim
    args.no_load_rng = no_load_rng


def _save_router_bias(model):
    """Collect the donor's current expert bias buffers for the memory checkpoint."""
    return [
        {name: buffer.detach() for name, buffer in chunk.named_buffers() if name.rsplit('.', 1)[-1] == 'expert_bias'}
        for chunk in unwrap_model(model)
    ]


def _load_router_bias(model, saved_buffers):
    """Validate and restore expert bias buffers from the memory checkpoint."""
    model = unwrap_model(model)
    if len(saved_buffers) != len(model):
        raise RuntimeError('HA expert bias checkpoint model chunk count mismatch')
    with torch.no_grad():
        for chunk, buffers in zip(model, saved_buffers):
            local_buffers = {
                name: buffer for name, buffer in chunk.named_buffers() if name.rsplit('.', 1)[-1] == 'expert_bias'
            }
            if local_buffers.keys() != buffers.keys():
                raise RuntimeError('HA expert bias checkpoint buffer names mismatch')
            for name, buffer in local_buffers.items():
                value = buffers[name]
                if value.shape != buffer.shape or value.dtype != torch.float32:
                    raise RuntimeError(f'Invalid HA expert bias buffer: {name}')
                buffer.copy_(value)
    torch.npu.synchronize()


def load_memory_ckpt(model, optimizer, opt_param_scheduler, state_dict):
    args = get_args()
    model = unwrap_model(model)

    set_checkpoint_version(state_dict.get('checkpoint_version', 0))

    args.iteration = state_dict['iteration']
    state_dict_args = state_dict['args']
    args.num_query_groups = state_dict_args.num_query_groups  # for arf
    args.curr_iteration = state_dict_args.curr_iteration  # for dino
    args.do_train, args.do_valid, args.do_test = (
        state_dict_args.do_train,
        state_dict_args.do_valid,
        state_dict_args.do_test,
    )  # fix arf bug
    args.num_floating_point_operations_so_far = state_dict['num_floating_point_operations_so_far']

    # Check arguments.
    if 'args' in state_dict and not args.finetune:
        checkpoint_args = state_dict_args
        check_checkpoint_args(checkpoint_args)
        args.consumed_train_samples = getattr(checkpoint_args, 'consumed_train_samples', 0)
        update_num_microbatches(consumed_samples=args.consumed_train_samples)
        args.consumed_valid_samples = getattr(checkpoint_args, 'consumed_valid_samples', 0)
    else:
        print_rank_0('could not find arguments in the checkpoint ...')

    # Fix up query/key/value matrix ordering if needed.
    checkpoint_version = get_checkpoint_version()
    print_rank_0(f' checkpoint version {checkpoint_version}')
    fix_query_key_value_ordering(model, checkpoint_version)

    optimizer.load_state_dict_memory(state_dict['optimizer'])
    opt_param_scheduler.num_steps = 0
    opt_param_scheduler.load_state_dict(state_dict['opt_param_scheduler'])
    if args.moe_router_enable_expert_bias:
        _load_router_bias(model, state_dict['model_buffers'])

    ttp_logger.info(f'rank:{args.rank} successfully load checkpoint to memory')


def save_memory_ckpt(optimizer, opt_param_scheduler, optim_idx, model):
    args = get_args()
    state_dict = {}

    if hasattr(optimizer, 'optim_nums') and optimizer.optim_nums > 1:
        state_dict['optimizer'] = optimizer.state_dict_by_idx(optim_idx)
    else:
        state_dict['optimizer'] = optimizer.state_dict_memory()

    state_dict['args'] = args
    state_dict['iteration'] = args.iteration
    state_dict['checkpoint_version'] = 3.0

    state_dict['opt_param_scheduler'] = opt_param_scheduler.state_dict()
    state_dict['num_floating_point_operations_so_far'] = args.num_floating_point_operations_so_far
    if args.moe_router_enable_expert_bias:
        state_dict['model_buffers'] = _save_router_bias(model)

    ttp_logger.info(f'rank:{torch.distributed.get_rank()} successfully saved checkpoint to memory')
    return state_dict


def update_memory_ckpt(state_dict, moe_state_dict):
    # combine optimizer state_dict
    optim_state_dict = []
    optimizer_key = 'optimizer'
    optim_state_dict.append(state_dict[optimizer_key])
    optim_state_dict.append(moe_state_dict[optimizer_key])
    state_dict[optimizer_key] = optim_state_dict
