# Expert Bias 高可用适配

## 使用场景

在混合专家（MoE）模型训练中，路由器根据每个专家接收的 Token 数量更新专家偏置（`expert_bias`），以均衡专家负载。如果故障发生在偏置更新之后、模型参数更新之前，恢复训练时可能出现偏置与模型参数、优化器状态对应不同训练步的情况，进而影响后续的路由选择和训练精度。

在固定规模的 MoE 训练中，同时开启高可用和 Expert Bias 后，副本优化器在同一次 MindIO 更新过程中写入专家偏置、模型参数和优化器状态。发生故障时，进程级重调度和 UCE Step 级重计算均可通过高可用恢复流程恢复专家偏置。

## 使用说明

### 环境准备

参见[昇腾高可用性](high_availability.md)安装 MindIO TTP，并根据所需的故障恢复方式配置 MindCluster。确认模型支持 Expert Bias。

### 配置启动参数

在已有的 MoE 训练脚本中添加以下参数。已配置的参数无需重复添加。

- `--enable-high-availability`：开启高可用功能。
- `--moe-router-enable-expert-bias`：开启专家偏置更新，沿用模型原有的偏置更新速率。

根据故障恢复场景，在上述配置基础上添加相应的启动参数。

| 使用场景 | 启动参数 | 恢复条件 |
| --- | --- | --- |
| 进程级重调度 | `--enable-worker-reboot` | 未发生故障的节点上至少保留一份完整的优化器状态 |
| UCE Step 级重计算 | `--enable-hbmfault-repair` | 故障卡至少有一张可用的副本卡 |

### 修改方案说明

#### 调整专家偏置的更新时机

原有流程在梯度处理结束时（`finalize_model_grads`）归约 Token 计数，计算并写入专家偏置。随后，优化器调用 `tft_start_updating_os()`，通知 MindIO 开始更新模型参数和优化器状态。两次操作之间发生故障时，偏置可能比参数和动量提前更新一步。

本方案将偏置的计算和写入移到副本优化器的 `begin_to_update()` 中。调用 `tft_start_updating_os()` 前只计算候选值，成功进入 MindIO 的 Updating 阶段后才写入 `expert_bias`。

| 开关组合 | 更新流程 |
| --- | --- |
| 未开启高可用 | 沿用普通训练的偏置更新流程 |
| 开启高可用，未开启 Expert Bias | 沿用原有高可用流程 |
| 同时开启高可用和 Expert Bias | 跳过梯度处理阶段的偏置更新，由副本优化器统一更新 |

两个开关同时开启时，`HighAvailabilityFeature.register_patches()` 使用 `force_patch=True` 将 `finalize_model_grads._update_router_expert_bias` 替换为空操作，避免重复更新。副本优化器复用 Megatron 的 `get_updated_expert_bias()`，保持原有归约通信组、偏置更新公式和更新速率不变。

#### 获取模型和配置

MindIO 在调用训练函数前通过 `save_handler.set_model_config(args)` 保存训练参数序列。准备偏置更新时，`prepare_router_bias_update()` 从该序列中读取全部模型分块和配置。

```python
train_args = save_handler._args
model = train_args[ha_constant.MODEL_INDEX]
config = train_args[ha_constant.CONFIG_INDEX]
```

该路径依赖 MindIO 内部字段 `save_handler._args` 和参数索引约定，升级 MindIO 时需核对其兼容性。修复和回滚直接使用回调提供的 `train_args`。保存内存 checkpoint 时，`save_and_send_ckpt()` 从回调参数中取出模型并显式传给 `save_memory_ckpt()`。

#### 每步执行时序

```text
已有 HA 前反向入口
  -> clear_router_statistics(model)
  -> 前反向和原有梯度处理
  -> finalize 中的 bias 更新入口为空操作

optimizer.step()
  -> 原 prepare_grads、梯度裁剪等处理
  -> begin_to_update()
       -> prepare_router_bias_update()
            -> 从 train_args 取得全部模型 chunk 和配置
            -> 堆叠 token 统计、当前 bias
            -> 原 get_updated_expert_bias()：归约并计算候选 bias
            -> 等待当前设备流完成
       -> tft_start_updating_os()
       -> 原 current_step 赋值、tft_set_update_start_time()
       -> apply_router_bias_update()
            -> 清零本轮 token 统计
            -> 将候选值 copy_ 到 expert_bias
  -> 原参数、动量更新
  -> 原设备同步
  -> 原 end_to_update()
```

`prepare_router_bias_update()` 使用 `torch.stack()` 将各层的 Token 计数堆叠为临时张量，在该张量上执行 AllReduce，汇总各专家接收的 Token 数量。候选偏置仅保存在本次调用的局部变量中。如果归约或计算失败，或 MindIO 阻止进入 Updating 阶段，模型中的偏置仍保留上一完成步的值。

进入 Updating 阶段后，`apply_router_bias_update()` 清零本步计数并写入候选偏置。偏置、模型参数和动量在同一更新阶段内依次写入。如果写入期间发生故障，仍需由 MindIO 根据更新状态选择恢复步和健康副本。

- 本地模型没有启用 Expert Bias 的路由器时，准备函数返回空序列，优化器继续更新。
- 链式优化器仅在最外层准备并写入一次偏置，子优化器不重复更新。FP32 参数格式转换期间的 MindIO 调用也不会触发偏置更新。
- 如果梯度溢出导致优化器跳过本步，偏置保持不变。下一次前反向计算开始前会清零残留的 Token 计数。

#### 回滚与精度维护

高可用前反向计算入口和 `rollback_callback()` 均调用 `clear_router_statistics()`，清零各专家的临时计数 `local_tokens_per_expert`。重复清零不会触发归约或更新偏置，重算时只统计本次计算的 Token。

创建高可用优化器时，`maintain_router_bias_fp32()` 调用路由器的 `_maintain_float32_expert_bias()`，在加载 checkpoint 前将偏置的目标缓冲区设为 FP32，避免加载时降低偏置精度。Token 计数的数据类型保持不变。

#### 内存 checkpoint 修复

MindIO Controller 确定恢复步并选择健康副本。发送端从该副本的模型缓冲区读取偏置，通过已有的内存 checkpoint 通道发送给接收端。

```text
save_and_send_ckpt()
  -> save_memory_ckpt()
  -> _save_router_bias()
  -> state_dict['model_buffers']
  -> 序列化、发送、接收、反序列化和合并
  -> load_memory_ckpt()
  -> _load_router_bias()
  -> 继续修复模型参数和动量
```

`model_buffers` 的类型为 `list[dict[str, Tensor]]`。列表按 `unwrap_model()` 返回的模型分块顺序排列。每个字典只保存末级名称为 `expert_bias` 的缓冲区，键为 `named_buffers()` 返回的完整名称，值为通过 `detach()` 获取的张量引用。

从多个副本接收数据时，仅合并优化器分片，保留首份完整的 `model_buffers`。接收端的 `_load_router_bias()` 校验模型分块数量、缓冲区名称、张量形状和接收数据的 FP32 类型，再通过 `copy_()` 写入偏置并同步 NPU。

#### UCE 修复与磁盘保存

UCE 清理阶段通过 `_mark_router_buffers_safe()` 标记 `expert_bias` 和 `local_tokens_per_expert` 的恢复元数据。修复阶段恢复偏置数值，回滚阶段清零临时计数。

专家偏置是模型的持久化缓冲区，随模型一起保存到磁盘 checkpoint 和 TTP 临终 checkpoint。两者沿用原有格式，均无需保存临时 Token 计数。

#### 相关代码

| 文件 | 本次职责 |
| --- | --- |
| [tft_optimizer_data_repair.py](../../../../../mindspeed_llm/core/high_availability/tft_optimizer_data_repair.py) | 封装 FP32 维护、统计清理、更新准备与应用、bias 保存与加载；接入内存 checkpoint |
| [tft_replica_optimizer.py](../../../../../mindspeed_llm/core/high_availability/tft_replica_optimizer.py) | 分布式副本优化器的 begin 边界调用 |
| [tft_replica_optimizer_fp16.py](../../../../../mindspeed_llm/core/high_availability/tft_replica_optimizer_fp16.py) | 非分布式混精副本优化器的 begin 边界调用 |
| [tft_replica_chainedoptimizer.py](../../../../../mindspeed_llm/core/high_availability/tft_replica_chainedoptimizer.py) | 链式优化器最外层调用，避免重复更新 |
| [tft_rollback.py](../../../../../mindspeed_llm/core/high_availability/tft_rollback.py) | 回滚时清零未消费统计 |
| [tft_stop_clean.py](../../../../../mindspeed_llm/core/high_availability/tft_stop_clean.py) | 封装并调用 UCE router buffer 安全标记 |
| [optimizer/__init__.py](../../../../../mindspeed_llm/core/optimizer/__init__.py) | 使用已有模型参数，在加载 checkpoint 前维护 bias FP32 |
| [pipeline_parallel/schedules.py](../../../../../mindspeed_llm/core/pipeline_parallel/schedules.py) | 已有 HA 前反向入口调用统计清理 |
| [high_availability.py](../../../../../mindspeed_llm/features_manager/high_availability/high_availability.py) | 仅在 HA 与 expert bias 同时开启时覆盖 finalize 更新入口 |

## 使用约束

1. 本适配面向固定规模训练，暂未覆盖弹性扩缩容场景。
2. 使用副本优化器时，MoE 模型的稠密层和稀疏层的数据并行度均须大于 1。其他并行配置及特性兼容性要求参见[昇腾高可用性](high_availability.md#使用约束)。
3. 通过内存 checkpoint 修复时，发送端和接收端均须使用支持传输专家偏置的版本，且模型分块、专家偏置的名称和形状须一致。
