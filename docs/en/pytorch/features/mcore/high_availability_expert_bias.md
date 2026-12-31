# Expert Bias High Availability Adaptation

## Usage Scenarios

In Mixture of Experts (MoE) model training, the router updates the expert bias (`expert_bias`) based on the number of tokens that each expert receives, to balance the expert load. If a fault occurs after the bias update and before the model parameter update, the bias may correspond to a different training step than the model parameters and optimizer state when training is restored, which affects subsequent routing selection and training accuracy.

In fixed-scale MoE training, when high availability and Expert Bias are both enabled, the replica optimizer writes the expert bias, model parameters, and optimizer state within the same MindIO update process. When a fault occurs, both process-level rescheduling and uncorrectable error (UCE) step-level recomputation can restore the expert bias through the high availability recovery process.

## Usage

### Environment Preparation

See [Ascend High Availability](high_availability.md) to install MindIO TTP, and configure MindCluster according to the required fault recovery method. Ensure that the model supports Expert Bias.

### Configuring Startup Parameters

Add the following parameters to the existing MoE training script. You do not need to add parameters that are already configured.

- `--enable-high-availability`: Enables the high availability function.
- `--moe-router-enable-expert-bias`: Enables the expert bias update with the original bias update rate of the model.

Depending on the fault recovery scenario, add the corresponding startup parameters on top of the preceding configuration.

| Scenario | Startup Parameter | Recovery Condition |
| --- | --- | --- |
| Process-level rescheduling | `--enable-worker-reboot` | At least one complete set of optimizer state is retained on the nodes that did not fail. |
| UCE step-level recomputation | `--enable-hbmfault-repair` | The faulty device has at least one available replica device. |

### Solution Description

#### Adjusting the Expert Bias Update Timing

The original process reduces the token counts at the end of gradient processing (`finalize_model_grads`), and then computes and writes the expert bias. The optimizer then calls `tft_start_updating_os()` to notify MindIO to start updating the model parameters and optimizer state. If a fault occurs between the two operations, the bias may be updated one step earlier than the parameters and momentum.

This solution moves the bias computation and the write operation to `begin_to_update()` in the replica optimizer. Before calling `tft_start_updating_os()`, the code computes only the candidate value. It writes `expert_bias` only after it successfully enters the Updating phase of MindIO.

| Switch Combination | Update Process |
| --- | --- |
| High availability disabled | Uses the bias update process of regular training. |
| High availability enabled, Expert Bias disabled | Uses the original high availability process. |
| High availability and Expert Bias both enabled | Skips the bias update in the gradient processing stage, and the replica optimizer performs the update. |

When both switches are enabled, `HighAvailabilityFeature.register_patches()` uses `force_patch=True` to replace `finalize_model_grads._update_router_expert_bias` with a no-op to prevent duplicate updates. The replica optimizer reuses `get_updated_expert_bias()` from Megatron and keeps the original reduction communication group, bias update formula, and update rate unchanged.

#### Obtaining the Model and Configuration

Before MindIO calls the training function, it saves the training argument sequence through `save_handler.set_model_config(args)`. When preparing the bias update, `prepare_router_bias_update()` reads all model chunks and the configuration from that sequence.

```python
train_args = save_handler._args
model = train_args[ha_constant.MODEL_INDEX]
config = train_args[ha_constant.CONFIG_INDEX]
```

This path depends on the internal MindIO field `save_handler._args` and the parameter index convention. Verify its compatibility when you upgrade MindIO. The repair and rollback operations use the `train_args` provided by the callback directly. When a memory checkpoint is saved, `save_and_send_ckpt()` obtains the model from the callback parameters and passes it explicitly to `save_memory_ckpt()`.

#### Execution Sequence of Each Step

```text
Existing HA forward and backward entry
  -> clear_router_statistics(model)
  -> Forward and backward computation and original gradient processing
  -> Bias update entry in finalize is a no-op

optimizer.step()
  -> Original prepare_grads, gradient clipping, and other processing
  -> begin_to_update()
       -> prepare_router_bias_update()
            -> Obtain all model chunks and the configuration from train_args
            -> Stack the token statistics and the current bias
            -> Original get_updated_expert_bias(): reduce and compute the candidate bias
            -> Wait for the current device stream to complete
       -> tft_start_updating_os()
       -> Original current_step assignment and tft_set_update_start_time()
       -> apply_router_bias_update()
            -> Clear the token statistics of this round
            -> copy_ the candidate value to expert_bias
  -> Original parameter and momentum updates
  -> Original device synchronization
  -> Original end_to_update()
```

`prepare_router_bias_update()` uses `torch.stack()` to stack the token counts of all layers into a temporary tensor and performs AllReduce on that tensor to aggregate the number of tokens that each expert receives. The candidate bias is stored only in a local variable of this call. If the reduction or computation fails, or MindIO blocks entry into the Updating phase, the bias in the model keeps the value of the preceding completed step.

After entering the Updating phase, `apply_router_bias_update()` clears the count of the current step and writes the candidate bias. The bias, model parameters, and momentum are written in sequence within the same update phase. If a fault occurs during the write, MindIO must still select the recovery step and the healthy replica based on the update status.

- If the local model has no router with Expert Bias enabled, the preparation function returns an empty sequence and the optimizer continues the update.
- A chained optimizer prepares and writes the bias only once at the outermost level, and the sub-optimizers do not update it again. MindIO calls during the FP32 parameter format conversion do not trigger a bias update either.
- If gradient overflow causes the optimizer to skip the current step, the bias remains unchanged. The residual token count is cleared before the next forward and backward computation starts.

#### Rollback and Accuracy Maintenance

The high availability forward and backward computation entry and `rollback_callback()` both call `clear_router_statistics()` to clear the temporary count `local_tokens_per_expert` of each expert. Repeated clearing does not trigger a reduction or a bias update, and recomputation counts only the tokens of the current computation.

When the high availability optimizer is created, `maintain_router_bias_fp32()` calls `_maintain_float32_expert_bias()` on the router to set the target buffer of the bias to FP32 before the checkpoint is loaded, which prevents the bias precision from decreasing during loading. The data type of the token count remains unchanged.

#### Memory Checkpoint Repair

MindIO Controller determines the recovery step and selects a healthy replica. The sender reads the bias from the model buffer of that replica and sends it to the receiver through the existing memory checkpoint channel.

```text
save_and_send_ckpt()
  -> save_memory_ckpt()
  -> _save_router_bias()
  -> state_dict['model_buffers']
  -> Serialization, sending, receiving, deserialization, and merging
  -> load_memory_ckpt()
  -> _load_router_bias()
  -> Continue to repair the model parameters and momentum
```

The type of `model_buffers` is `list[dict[str, Tensor]]`. The list follows the model chunk order returned by `unwrap_model()`. Each dictionary stores only the buffers whose final-level name is `expert_bias`. The key is the full name returned by `named_buffers()`, and the value is the tensor reference obtained through `detach()`.

When data is received from multiple replicas, only the optimizer shards are merged, and the first complete `model_buffers` is retained. `_load_router_bias()` on the receiver validates the number of model chunks, the buffer names, the tensor shapes, and the FP32 type of the received data, and then writes the bias through `copy_()` and synchronizes the NPU.

#### UCE Repair and Saving to Drive

During the UCE cleanup phase, `_mark_router_buffers_safe()` marks the recovery metadata of `expert_bias` and `local_tokens_per_expert`. The repair phase restores the bias value, and the rollback phase clears the temporary count.

The expert bias is a persistent buffer of the model and is saved with the model to the drive checkpoint and the TTP final checkpoint. Both use the original format and do not need to save the temporary token count.

#### Related Code

| File | Responsibility in This Adaptation |
| --- | --- |
| [tft_optimizer_data_repair.py](../../../../../mindspeed_llm/core/high_availability/tft_optimizer_data_repair.py) | Encapsulates FP32 maintenance, statistics cleanup, update preparation and application, and bias saving and loading. Connects to the memory checkpoint. |
| [tft_replica_optimizer.py](../../../../../mindspeed_llm/core/high_availability/tft_replica_optimizer.py) | Calls the begin boundary of the distributed replica optimizer. |
| [tft_replica_optimizer_fp16.py](../../../../../mindspeed_llm/core/high_availability/tft_replica_optimizer_fp16.py) | Calls the begin boundary of the non-distributed mixed-precision replica optimizer. |
| [tft_replica_chainedoptimizer.py](../../../../../mindspeed_llm/core/high_availability/tft_replica_chainedoptimizer.py) | Calls only at the outermost level of the chained optimizer to prevent duplicate updates. |
| [tft_rollback.py](../../../../../mindspeed_llm/core/high_availability/tft_rollback.py) | Clears unconsumed statistics during rollback. |
| [tft_stop_clean.py](../../../../../mindspeed_llm/core/high_availability/tft_stop_clean.py) | Encapsulates and calls the safe marking of the UCE router buffers. |
| [optimizer/__init__.py](../../../../../mindspeed_llm/core/optimizer/__init__.py) | Maintains the bias in FP32 before the checkpoint is loaded, using the existing model parameters. |
| [pipeline_parallel/schedules.py](../../../../../mindspeed_llm/core/pipeline_parallel/schedules.py) | Calls the statistics cleanup from the existing HA forward and backward entry. |
| [high_availability.py](../../../../../mindspeed_llm/features_manager/high_availability/high_availability.py) | Overrides the finalize update entry only when high availability and Expert Bias are both enabled. |

## Constraints

1. This adaptation targets fixed-scale training and does not cover elastic scaling scenarios yet.
2. When you use the replica optimizer, the data parallelism degree of the dense layers and the sparse layers of the MoE model must be greater than 1. For other parallelism configurations and feature compatibility requirements, see [Ascend High Availability](high_availability.md#usage-constraints).
3. When you repair through the memory checkpoint, both the sender and the receiver must use a version that supports the transmission of the expert bias, and the names and shapes of the model chunks and the expert bias must be consistent.
