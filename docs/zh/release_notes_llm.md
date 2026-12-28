# 版本说明

## 关键特性

MindSpeed LLM新增对DeepSeek-V3及DeepSeek-V3.1低精度训练的性能优化支持，提升低精度训练相关能力。

## 版本配套说明

### 产品版本信息

<table>
  <tbody>
    <tr>
      <th class="firstcol" valign="top" width="26.25%"><p>产品名称</p></th>
      <td class="cellrowborder" valign="top" width="73.75%"><p>MindSpeed</p></td>
    </tr>
    <tr>
      <th class="firstcol" valign="top" width="26.25%"><p>产品版本</p></th>
      <td class="cellrowborder" valign="top" width="73.75%"><p>26.3.0</p></td>
    </tr>
    <tr>
      <th class="firstcol" valign="top" width="26.25%"><p>版本类型</p></th>
      <td class="cellrowborder" valign="top" width="73.75%"><p>Release版本</p></td>
    </tr>
    <tr>
      <th class="firstcol" valign="top" width="26.25%"><p>组件名称</p></th>
      <td class="cellrowborder" valign="top" width="73.75%"><p>MindSpeed LLM</p></td>
    </tr>
    <tr>
      <th class="firstcol" valign="top" width="26.25%"><p>发布时间</p></th>
      <td class="cellrowborder" valign="top" width="73.75%"><p>2027年01月</p></td>
    </tr>
    <tr>
      <th class="firstcol" valign="top" width="26.25%"><p>维护周期</p></th>
      <td class="cellrowborder" valign="top" width="73.75%"><p>6个月</p></td>
    </tr>
  </tbody>
</table>

> [!NOTE] 说明
>
> 有关MindSpeed LLM的版本维护，具体请参见[版本维护策略](https://gitcode.com/Ascend/MindSpeed-LLM/tree/master#%E7%89%88%E6%9C%AC%E7%BB%B4%E6%8A%A4%E7%AD%96%E7%95%A5)。

### 相关产品版本配套说明

**表 1** MindSpeed LLM软件版本配套表

| MindSpeed LLM版本 | MindSpeed Core代码分支名称 | Megatron-LM版本 | PyTorch版本  | TorchNPU版本 | CANN版本 | Triton-Ascend版本 | FSDPTurbo版本 | TorchAO-Ascend版本| Python版本 |
| ---------------- | ------------------------- | ------------ | -----------  | ------------ | ------- | ----------------- | ------------ | ------------ |---------- |
| master（在研版本）| master（在研版本）    | core_v0.12.1  | 2.10.0      | 在研版本      | 在研版本 | 在研版本  | 在研版本  | 在研版本| Python3.12 |
| 26.3.0           | 26.3.0_core_r0.12.1  | core_v0.12.1  | 2.10.0      | 26.3.0       | 9.3.0   | 3.6.0.post3     | 26.3.0       | 0.18.0.dev20261129160855 | Python3.12 |
| 26.2.0           | 26.2.0_core_r0.12.1  | core_v0.12.1  | 2.10.0      | 26.2.0       | 9.2.0   | 3.6.0     | 26.2.0       | / | Python3.12 |
| 26.1.0           | 26.1.0_core_r0.12.1  | core_v0.12.1  | 2.7.1       | 26.1.0       | 9.1.0   | 3.2.2     |   /          | / | Python3.10 |
| 26.0.0           | 26.0.0_core_r0.12.1  | core_v0.12.1  | 2.7.1       | 26.0.0       | 9.0.0   | 3.2.1     |   /          | / | Python3.10 |

> [!NOTE] 说明
>
> - 用户可根据需要选择MindSpeed LLM代码分支下载源码并进行安装。
> - Triton-Ascend版本与CANN版本强绑定，Triton-Ascend的使用应该与CANN版本一一对应，请参见[Triton-Ascend兼容性](https://triton-ascend.readthedocs.io/zh-cn/latest/release_note.html#id13)。
> - 26.1.0及26.0.0版本未使用FSDPTurbo组件，表中“/”表示不配套。
> - 26.3.0之前版本未使用TorchAO-Ascend组件，表中“/”表示不配套。

## 版本兼容性说明

> [!NOTE] 说明
>
> 本节表格中“/”表示不可配套，“Y”表示可配套。

**表 2** MindSpeed LLM与TorchNPU版本兼容

<table style="table-layout: fixed; width: 750px; text-align:center">
  <colgroup>
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
  </colgroup>
  <thead>
    <tr>
      <th rowspan="2">MindSpeed LLM</th>
      <th colspan="5">TorchNPU版本</th>
    </tr>
    <tr>
      <th>7.3.0</th>
      <th>26.0.X</th>
      <th>26.1.X</th>
      <th>26.2.X</th>
      <th>26.3.X</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>26.0.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.1.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.2.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.3.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
  </tbody>
</table>

**表 3** MindSpeed LLM与CANN版本兼容

<table style="table-layout: fixed; width: 750px; text-align:center">
  <colgroup>
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
    <col style="width: 150px">
  </colgroup>
  <thead>
    <tr>
      <th rowspan="2">MindSpeed LLM</th>
      <th colspan="5">CANN版本</th>
    </tr>
    <tr>
      <th>8.5.0</th>
      <th>9.0.X</th>
      <th>9.1.X</th>
      <th>9.2.X</th>
      <th>9.3.X</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>26.0.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.1.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.2.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
    <tr>
      <td>26.3.X</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
      <td>Y</td>
    </tr>
  </tbody>
</table>

## 更新说明

### 新增特性

|组件|描述|目的|
|--|--|--|
|MindSpeed LLM|模型训练场景扩充|新增DeepSeek模型低精度训练性能优化|

### 删除特性

无

### 接口变更说明

无

### 已解决问题

无

### 遗留问题

无

## 升级影响

### 升级过程中对现行系统的影响

- 对业务的影响

    软件版本升级过程中会导致业务中断。

- 对网络通信的影响

    对通信无影响。

### 升级后对现行系统的影响

无

## 版本配套文档

|文档名称|内容简介|更新说明|
|--|--|--|
|《[MindSpeed LLM软件安装](./pytorch/training/install_guide.md)》|指导用户如何在NPU上完成MindSpeed LLM的安装，内容涵盖硬件与操作系统兼容性说明、驱动固件及CANN基础软件安装，以及基于PyTorch框架的完整安装流程，帮助用户快速搭建大语言模型分布式训练环境。|安装操作适配版本配套分支，新增安装TorchAO-Ascend插件。|
|《[MindSpeed LLM快速入门（基于Megatron训练后端）](./pytorch/training/quick_start.md)》|以Qwen3-8B为例，指导初次接触MindSpeed LLM的开发者完成NPU上基于Megatron训练后端的预训练和微调任务，帮助用户快速上手大模型分布式训练。|无|
|《[MindSpeed LLM快速入门（基于FSDP2训练后端）](./pytorch/training/fsdp2_quick_start.md)》|以Qwen3-8B为例，指导初次接触MindSpeed LLM的开发者完成NPU上基于FSDP2训练后端的预训练和微调任务，帮助用户快速上手大模型分布式训练。|无|

## 病毒扫描结果

|防病毒软件名称|防病毒软件版本|病毒库版本|扫描时间|扫描结果|
|---|---|---|---|---|
|QiAnXin|8.0.5.5260|2026-12-17 08:00:00.0|2026-12-18|无病毒，无恶意|
|Kaspersky|12.0.0.6672|2026-12-18 10:05:00|2026-12-18|无病毒，无恶意|
|Bitdefender|7.5.1.200224|7.101721|2026-12-18|无病毒，无恶意|

## 漏洞修补列表

无

## 修订记录

| 文档版本 | 发布日期 | 修改说明 |
| --- | --- | --- |
| 01 | 2027-01-15 | 第一次正式发布。 |
