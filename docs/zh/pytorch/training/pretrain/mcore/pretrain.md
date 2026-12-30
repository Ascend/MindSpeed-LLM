# 大模型分布式预训练

## 使用场景

大模型预训练（Pretraining）是语言模型发展的核心步骤，目标是让模型通过大规模无标签语料学习语言规律与世界知识。预训练过程更关注语言建模本身，而非具体任务执行。以GPT类模型为例，它是一种典型的自回归语言模型，其核心思想是基于历史上下文预测下一个标记。预训练的过程就是通过反复优化这种预测能力，使模型逐渐学会如何理解语境、保持句子连贯性，并掌握更高层次的语言结构，为多种下游任务提供通用的语言表示能力。

预训练数据通常为纯文本格式，无任务导向，例如：

```json
{"text": "今天是个好天气，我们一起去爬山。"}
{"text": "深度学习正在改变世界。"}
{"text": "AI的出现推动了人类社会的发展。"}
```

## 使用说明

> [!NOTE] 说明
>
> - 数据预处理时如果需要使用数据集Pack模式，请参考[多样本Pack模式预训练](./pretrain_eod.md)。
> - 预训练时可以不加载初始权重，此时模型权重采用随机初始化。如果需要加载权重，则需提前进行权重转换，具体请参考[权重转换](../../../tools/checkpoint_convert_hf_mcore_large_params.md)。

本章节以Qwen3-8B模型为例，介绍了预训练启动方法。大模型分布式预训练主要包含以下流程：

**图 1** 预训练流程图

![预训练流程图](../../../figures/pretrain/process_of_pretraining.png)

1. 环境搭建

    启动预训练前请参考[MindSpeed LLM软件安装](../../install_guide.md)完成环境安装，并确保已完成昇腾NPU套件相关的环境变量配置，如下所示：

    ```shell
    source /usr/local/Ascend/cann/set_env.sh
    source /usr/local/Ascend/nnal/atb/set_env.sh
    ```

    以上命令以root用户安装后的默认路径为例，请用户根据set_env.sh的实际路径进行替换。

2. 预训练数据预处理

    首先，准备好原始数据集，常见的预训练数据集有：
    - [Alpaca数据集](https://huggingface.co/datasets/tatsu-lab/alpaca)
    - [EnWiki数据集](https://huggingface.co/datasets/lsb/enwiki20230101)
    - [C4数据集](https://huggingface.co/datasets/allenai/c4)
    - [ChineseWebText数据集](https://huggingface.co/datasets/CASIA-LM/ChineseWebText)

    然后，以[EnWiki数据集](https://huggingface.co/datasets/lsb/enwiki20230101)为例执行数据预处理，详细的脚本配置可参考[Qwen3预训练数据处理脚本](../../../../../../examples/mcore/qwen3/data_convert_qwen3_pretrain.sh)，需要修改脚本中的以下路径：

    ```bash
    source /usr/local/Ascend/cann/set_env.sh # 修改为实际安装的Toolkit包路径

    ......
    --input ./dataset/train-00000-of-00042-d964455e17e96d5a.parquet  # 原始数据集路径
    --tokenizer-name-or-path ./model_from_hf/qwen3_hf                # HF的tokenizer路径
    --output-prefix ./dataset/enwiki                                 # 保存路径
    ......
    ```

    数据预处理相关参数说明：

    - `input`：可以直接输入到数据集目录或具体文件，如果是目录，则处理全部文件，支持`.parquet`、`.csv`、`.json`、`.jsonl`、`.txt`以及`.arrow`格式，同一个文件夹下的数据格式需要保持一致。
    - `handler-name`：当前预训练默认使用`GeneralPretrainHandler`，支持的是预训练数据风格，提取数据的`text`列，格式如下：

        ```json
        [
            {"text": "document"},
            {"other keys": "optional content"}
        ]
        ```

    - `json-keys`：从文件中提取的列名列表，默认为`text`，可以为`text`、`input`及`title`等多个输入，结合具体需求及数据集内容使用，如：

        ```shell
        --json-keys text input output
        ```

    - `n-subs`：数据预处理并行加速参数。当需要预处理的数据集比较大时，可以通过并行处理进行加速，方法为设置参数`--n-subs`，通过该参数设置并行处理数量。在数据预处理过程中会将原始数据集切分为`n-subs`个子集，对子集进行并行处理，然后合并，从而实现加速。建议预处理数据集超过GB级别时加上该参数。

    最后，相关参数设置完毕后可运行数据预处理脚本：

    ```shell
    bash examples/mcore/qwen3/data_convert_qwen3_pretrain.sh
    ```

3. 配置单机或多机预训练脚本

    详细的参数配置请参考[Qwen3-8B预训练脚本](../../../../../../examples/mcore/qwen3/pretrain_qwen3_8b_4K_ptd.sh)。脚本中的环境变量配置见[环境变量说明](../../../features/mcore/environment_variable.md)。

    环境变量确认无误后，需要在脚本中修改节点相关配置，单机和多机配置如下：

    - 单机配置

        ```bash
        NPUS_PER_NODE=8        # 使用单节点的8卡NPU
        MASTER_ADDR=localhost  # 使用本节点IP地址或者localhost
        MASTER_PORT=6000
        NNODES=1
        NODE_RANK=0
        WORLD_SIZE=$(($NPUS_PER_NODE * $NNODES))
        ```

    - 多机配置

        ```bash
        # 根据分布式集群实际情况配置分布式参数
        NPUS_PER_NODE=8                    # 每个节点的卡数
        MASTER_ADDR="your master node IP"  # 所有节点都配置为主节点IP地址（不能为localhost）
        MASTER_PORT=6000
        NNODES=2                           # 根据参与节点数量配置，多机即多节点
        NODE_RANK="current node id"        # 多机为(0,NNODES-1)，不同节点不可重复，NODE_RANK为0的节点为主节点
        WORLD_SIZE=$(($NPUS_PER_NODE * $NNODES))
        ```

    然后需要在脚本中修改相关路径参数和模型切分配置：

    ```bash
    CKPT_SAVE_DIR="your model save ckpt path" # 训练完成后的权重保存路径
    DATA_PATH="your data path"                # 数据集路径，填入数据预处理时保存的数据路径
    TOKENIZER_PATH="your tokenizer path"      # 词表路径，填入下载的开源权重词表路径
    CKPT_LOAD_DIR="your model ckpt path"      # 权重加载路径，填入权重转换时保存的权重路径

    TP=1 # 模型切分的tp大小，在本例中是1
    PP=4 # 模型切分的pp大小，在本例中是4
    ```

    脚本内的其他参数说明：

    - `DATA_PATH`：数据集路径。请注意实际数据预处理生成文件末尾会增加`_text_document`，该参数填写到数据集的文件前缀即可。例如实际的数据集相对路径是`./dataset/enwiki/enwiki_text_document.bin`等，那么只需填`./dataset/enwiki/enwiki_text_document`即可。
    - `CKPT_LOAD_DIR`：权重加载路径。预训练时可以选择随机初始化模型权重，此时该参数不用配置，同时需要注释掉预训练脚本中的`--load ${CKPT_LOAD_DIR} \`代码行。
    - `--enable-hf2mg-convert`：Qwen3-8B预训练脚本中默认带有该参数，用于开启HF→Megatron权重转换。启用时`--load`必须指向HuggingFace格式的权重目录，不支持已转换的Megatron格式权重。若按[权重转换](../../../tools/checkpoint_convert_hf_mcore_large_params.md)得到Megatron格式权重并填入`CKPT_LOAD_DIR`，请删除（或注释掉）预训练脚本中的`--enable-hf2mg-convert`参数，否则工具会在`CKPT_LOAD_DIR`下查找HuggingFace权重并报错。
    - `tokenizer-type`：参数值为PretrainedFromHF时，词表路径仅需要填到模型文件夹即可，不需要到tokenizer.model文件；参数值不为PretrainedFromHF时，例如Qwen3Tokenizer，需要指定到tokenizer.model文件。示例如下：

        ```bash
        # tokenizer-type为PretrainedFromHF
        TOKENIZER_PATH="./model_from_hf/Qwen3-8B/"
        --tokenizer-name-or-path ${TOKENIZER_PATH}

        # tokenizer-type不为PretrainedFromHF
        TOKENIZER_MODEL="./model_from_hf/Qwen3-8B/tokenizer.model"
        --tokenizer-model ${TOKENIZER_MODEL} \
        ```

    > [!NOTE] 说明
    >
    > - 提供的路径需要加双引号。
    > - 多机训练中请确保每台机器上的模型路径和数据集路径等无误，如果没有设置数据共享，需要在训练启动脚本中增加`no-shared-storage`参数。设置此参数之后将会根据分布式参数判断非主节点是否需要load数据，并检查相应缓存和生成数据。

4. 启动预训练

    预训练脚本配置完毕后，可运行脚本启动预训练（多机场景中需要在多个终端上同时启动脚本）：

    ```shell
    bash examples/mcore/qwen3/pretrain_qwen3_8b_4K_ptd.sh
    ```

## 使用约束

如需将训练日志保存到文件，请在运行路径目录下创建`logs`文件夹。
