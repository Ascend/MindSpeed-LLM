# MindSpeed LLM SFT Model Inference Evaluation

## Use Cases

MindSpeed LLM provides an inference evaluation feature dedicated to SFT (supervised fine-tuning) models, implemented through two files: `evaluate_for_sft.py` and `inference_fuc.py`. This feature is enhanced on the basis of `inference.py`; it inherits the basic inference capabilities and adds dataset-related parameters, preprocessing logic, and evaluation rules.

### Applicable Scenarios

This evaluation feature is applicable to the following scenarios:

1. **SFT model performance evaluation**: perform batch evaluation on supervised fine-tuned models and calculate metrics such as accuracy
2. **Multi-format dataset evaluation**: support evaluation of multiple data formats such as JSON, JSONL, and Parquet
3. **Multi-conversation format support**: automatically identify common conversation formats such as OpenAI, ShareGPT, and Alpaca
4. **Distributed evaluation**: evaluate large models in multi-NPU or multi-node environments
5. **Error analysis and debugging**: locate model problems through detailed error analysis and guide model optimization
6. **Chain-of-thought mode evaluation**: support processing model outputs that contain the thinking process

### Key Feature Highlights

- Support multiple data formats (JSON, JSONL, Parquet)
- Automatically identify multiple conversation data formats (OpenAI, ShareGPT, Alpaca)
- Flexible evaluation configuration (batch size, sampling strategy, generation parameters, and so on)
- Support chain-of-thought (Think) mode output processing
- Support distributed inference evaluation
- Inherit all basic inference capabilities and parameters of `inference.py`

### Relationship with inference.py

| Feature | inference.py | evaluate_for_sft.py |
|------|--------------|--------------------|
| Basic inference capability | ✅ | ✅ (inherited) |
| Model loading | ✅ | ✅ (inherited) |
| Generation strategy | ✅ | ✅ (inherited) |
| Dataset evaluation | ❌ | ✅ |
| Automatic data format identification | ❌ | ✅ |
| Evaluation metric calculation | ❌ | ✅ |
| Error analysis | ❌ | ✅ |

`evaluate_for_sft.py` adds the following on the basis of `inference.py`:

1. Dataset-related parameters (--eval-data-path, --eval-data-size, and so on)
2. Data preprocessing logic (supports multiple data formats)
3. Evaluation rule implementation (the compare_rule function)
4. Batch evaluation capability
5. Detailed evaluation result output

## How to Use

### Prerequisites

Before running inference evaluation, ensure that the following environment preparation is complete:

1. Install the MindSpeed LLM framework and its dependencies
2. Prepare the weights of the SFT fine-tuned model
3. Prepare the evaluation dataset (supports JSON, JSONL, and Parquet formats)
4. Prepare the corresponding tokenizer

### Basic Usage

`evaluate_for_sft.py` is enhanced on the basis of `inference.py`. Therefore, at startup, you need the startup parameters of `inference.py` and add the evaluation-related parameters. Use the following command to run SFT model inference evaluation:

```shell
python evaluate_for_sft.py \
    --load <model_weights_path> \
    --tokenizer-name-or-path <tokenizer_path> \
    --eval-data-path <evaluation_data_path> \
    --eval-batch-size <batch_size> \
    [inference.py basic parameters] \
```

### Parameter Details

#### Evaluation Configuration Parameters (new in evaluate_for_sft.py)

These parameters are the evaluation-related parameters newly added in `evaluate_for_sft.py`:

| Parameter | Type | Default Value | Description |
|--------|------|--------|------|
| --eval-data-path | string | Required | Evaluation data file path (supports JSON, JSONL, and Parquet formats) |
| --eval-data-size | int | None | Number of evaluation data samples (None indicates using all data) |
| --eval-shuffle | bool | False | Whether to shuffle the evaluation data |
| --eval-batch-size | int | 10 | Evaluation batch size; a value that is too large may cause OOM |
| --rm-think | bool | False | Enable the thinking mode and remove the intermediate thinking process from the model output |

### Data Format Support

This inference evaluation feature supports three common conversation data formats:

#### OpenAI Format

```json
{
  "messages": [
    {
      "role": "system",
      "content": "*system prompt (optional)*"
    },
    {
      "role": "user",
      "content": "*user instruction*"
    },
    {
      "role": "assistant",
      "content": "*model response (used as ground truth)*"
    }
  ]
}
```

#### ShareGPT Format

```json
{
  "conversations": [
    {
      "from": "human",
      "value": "*user instruction*"
    },
    {
      "from": "gpt",
      "value": "*model response (used as ground truth)*"
    }
  ],
  "system": "*system prompt (optional)*"
}
```

#### Alpaca Format

```json
{
  "instruction": "*user instruction (required)*",
  "input": "*user input (optional)*",
  "output": "*model response (required, used as ground truth)*",
  "system": "*system prompt (optional)*",
  "history": [
    ["*first-round instruction (optional)*", "*first-round response (optional)*"],
    ["*second-round instruction (optional)*", "*second-round response (optional)*"]
  ]
}
```

### Usage Examples

#### Custom Comparison Rule

You can implement a custom evaluation comparison logic by modifying the `compare_rule()` function, for example, supporting fuzzy matching, partial matching, and so on:

```python
def compare_rule(trust, prediction):
    # Example: support fuzzy matching and ignore case
    return trust.lower() == prediction.lower()
```

#### Supporting a New Data Format

You can extend the `build_prompt_list()` function to support a new data format by adding the corresponding format determination and processing logic.

#### Converting an Existing Inference Script into an evaluate_for_sft Script

The following uses the Qwen2.5 model inference script as an example to describe how to convert an existing inference script into an `evaluate_for_sft.py` script.

##### Example 1: Convert generate_qwen25_7b_ptd.sh into an SFT Evaluation Script

Original script: `examples/mcore/qwen25/generate_qwen25_7b_ptd.sh`

Converted script: `examples/mcore/qwen25/evaluate_qwen25_7b_sft_ptd.sh`

```bash
#!/bin/bash
export CUDA_DEVICE_MAX_CONNECTIONS=1

# please fill these path configurations
CHECKPOINT="your model directory path"
TOKENIZER_PATH="your tokenizer directory path"
EVAL_DATA_PATH="your evaluation data path" # Add the evaluation data path

# Change for multinode config
MASTER_ADDR=localhost
MASTER_PORT=6000
NNODES=1
NODE_RANK=0
NPUS_PER_NODE=8
WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))

TP=4
PP=2
SEQ_LENGTH=32768

DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

torchrun $DISTRIBUTED_ARGS ./tests/tools/sft_inference/evaluate_for_sft.py \
       --use-mcore-models \
       --tensor-model-parallel-size ${TP} \
       --pipeline-model-parallel-size ${PP} \
       --num-layers 28 \
       --hidden-size 3584  \
       --num-attention-heads 28  \
       --ffn-hidden-size 18944 \
       --max-position-embeddings ${SEQ_LENGTH} \
       --seq-length ${SEQ_LENGTH} \
       --disable-bias-linear \
       --add-qkv-bias \
       --group-query-attention \
       --num-query-groups 4 \
       --swiglu \
       --use-fused-swiglu \
       --normalization RMSNorm \
       --norm-epsilon 1e-6 \
       --use-fused-rmsnorm \
       --position-embedding-type rope \
       --rotary-base 1000000 \
       --use-fused-rotary-pos-emb \
       --make-vocab-size-divisible-by 1 \
       --padded-vocab-size 152064 \
       --micro-batch-size 1 \
       --max-new-tokens 256 \
       --tokenizer-type PretrainedFromHF  \
       --tokenizer-name-or-path ${TOKENIZER_PATH} \
       --tokenizer-not-use-fast \
       --hidden-dropout 0 \
       --attention-dropout 0 \
       --untie-embeddings-and-output-weights \
       --no-gradient-accumulation-fusion \
       --attention-softmax-in-fp32 \
       --seed 42 \
       --load ${CHECKPOINT} \
       --exit-on-missing-checkpoint \
       # Add the SFT evaluation-related parameters
       --eval-data-path ${EVAL_DATA_PATH} \
       --eval-batch-size 10 \
       --eval-shuffle \
       --do-sample false \
       | tee logs/evaluate_mcore_qwen25_7b_sft.log
```

##### Example 2: Convert generate_qwen25_7b_lora_ptd.sh into an SFT Evaluation Script

Original script: `examples/mcore/qwen25/generate_qwen25_7b_lora_ptd.sh`

Converted script: `examples/mcore/qwen25/evaluate_qwen25_7b_lora_sft_ptd.sh`

```bash
#!/bin/bash
export CUDA_DEVICE_MAX_CONNECTIONS=1

# please fill these path configurations
TOKENIZER_PATH="your tokenizer directory path"
CHECKPOINT="your model directory path"
CHECKPOINT_LORA="your lora model directory path"
EVAL_DATA_PATH="your evaluation data path" # Add the evaluation data path

# Change for multinode config
MASTER_ADDR=localhost
MASTER_PORT=6000
NNODES=1
NODE_RANK=0
NPUS_PER_NODE=8
WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))

TP=1
PP=8
SEQ_LENGTH=32768

DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

LORA_ARGS="
    --lora-load ${CHECKPOINT_LORA} \
    --lora-r 8 \
    --lora-alpha 16 \
    --lora-fusion \
    --lora-target-modules linear_qkv linear_proj linear_fc1 linear_fc2
"

torchrun $DISTRIBUTED_ARGS ./tests/tools/sft_inference/evaluate_for_sft.py \
       --use-mcore-models \
       --tensor-model-parallel-size ${TP} \
       --pipeline-model-parallel-size ${PP} \
       --load ${CHECKPOINT} \
       --num-layer-list 4,4,4,4,3,3,3,3 \
       --num-layers 28 \
       --hidden-size 3584  \
       --num-attention-heads 28  \
       --ffn-hidden-size 18944 \
       --max-position-embeddings ${SEQ_LENGTH} \
       --seq-length ${SEQ_LENGTH} \
       --make-vocab-size-divisible-by 1 \
       --padded-vocab-size 152064 \
       --rotary-base 1000000 \
       --untie-embeddings-and-output-weights \
       --micro-batch-size 1 \
       --swiglu \
       --disable-bias-linear \
       --tokenizer-type PretrainedFromHF  \
       --tokenizer-name-or-path ${TOKENIZER_PATH} \
       --normalization RMSNorm \
       --position-embedding-type rope \
       --norm-epsilon 1e-6 \
       --hidden-dropout 0 \
       --attention-dropout 0 \
       --tokenizer-not-use-fast \
       --add-qkv-bias \
       --max-new-tokens 256 \
       --no-gradient-accumulation-fusion \
       --exit-on-missing-checkpoint \
       --attention-softmax-in-fp32 \
       --seed 42 \
       --group-query-attention \
       --num-query-groups 4 \
       ${LORA_ARGS} \
       # Add the SFT evaluation-related parameters \
       --eval-data-path ${EVAL_DATA_PATH} \
       --eval-batch-size 8 \
       --eval-data-size 1000 \
       --eval-shuffle \
       --do-sample true \
       --top-k 50 \
       --top-p 0.95 \
       --temperature 0.7 \
       | tee logs/evaluate_mcore_qwen25_7b_lora_sft.log
```

#### Example Output

```shell
Processing batch 1/10, data range: 0-9/100
Current batch accuracy: 0.8, index: 10
Average accuracy: 0.8
==================================================
...
===========Prediction Error Detail=============
Prediction Error:
Prompt: <s> [INST] 1+1=? [/INST], Index 3: Ground Truth=2, Prediction=3
Prediction Error:
Prompt: <s> [INST] 2+3=? [/INST], Index 7: Ground Truth=5, Prediction=6
===========Prediction Error Detail End=============
correct = 85
total = 100
```

#### Conversion Steps

1. **Modify the script name and output log name**:
   - Change the `generate_` prefix to `evaluate_`
   - Add the `_sft` suffix to identify the SFT evaluation script
   - Modify the log file name to reflect SFT evaluation

2. **Replace the execution script**:
   - Replace `inference.py` with `evaluate_for_sft.py`

3. **Add the evaluation data path**:
   - Add the `EVAL_DATA_PATH` variable to specify the evaluation data file path

4. **Add the SFT evaluation-related parameters**:
   - `--eval-data-path`: specify the evaluation data path
   - `--eval-batch-size`: set the evaluation batch size
   - `--eval-shuffle`: enable data shuffling (optional)
   - `--eval-data-size`: limit the amount of evaluation data (optional)
   - Adjust the generation strategy parameters (`--do-sample`, `--top-k`, `--top-p`, `--temperature`)

5. **Keep the original model configuration parameters**:
   - Keep all original model structure and parallel configuration parameters
   - Ensure consistency with the parameters used during training

#### Running the Converted Script

1. **Prepare the evaluation data**: ensure that `EVAL_DATA_PATH` points to the correct evaluation data file
2. **Set the model and tokenizer paths**: correctly configure `CHECKPOINT` and `TOKENIZER_PATH`
3. **Run the script**:

    ```bash
    bash examples/mcore/qwen25/evaluate_qwen25_7b_sft_ptd.sh
    ```

4. **View the evaluation results**: the evaluation results are output to the specified log file, including accuracy and detailed error analysis

## Usage Problems

### Q1: Model weight loading fails

**A1:** Check whether the parameter configuration during inference is consistent with that during training, especially the parallel partitioning parameters (TP/PP/EP, and so on).

### Q2: Data parsing fails

**A2:** Ensure that the evaluation data format is correct. The supported formats are JSON, JSONL, and Parquet, and the data structure must conform to the OpenAI, ShareGPT, or Alpaca format.

### Q3: The generated result is empty or incomplete

**A3:** Check the generation parameter configuration, especially the `--max-new-tokens` parameter, and ensure that its value is large enough to generate a complete result.

### Q4: The evaluation accuracy is abnormally low

**A4:** Check the following:

1. Whether the tokenizer matches the model
2. Whether the data format is correct
3. Whether the comparison rule is suitable for the current task
4. Whether the generation parameters are reasonable

### Q5: How do I adjust the evaluation batch size to suit different hardware configurations?

**A5:** Adjust the `--eval-batch-size` parameter based on the available NPU memory. For NPUs with larger memory, you can appropriately increase the batch size to improve evaluation efficiency; for NPUs with smaller memory, decrease the batch size to avoid memory overflow.

### Q6: What should I do if the program hangs after running the script when data parallelism (DP>1) is used?

**A6:** When the data parallel size (DP) is greater than 1, you need to add the `--broadcast` parameter on the command line; otherwise, the program may hang. This parameter is used to ensure that the evaluation data is correctly broadcast across all processes, ensuring the normal progress of the evaluation.

Example:

```bash
torchrun $DISTRIBUTED_ARGS evaluate_for_sft.py \
    --broadcast \
    --eval-data-path ${EVAL_DATA_PATH} \
    [other parameters]
```

## Summary

The SFT model inference evaluation feature of MindSpeed LLM provides a flexible and efficient evaluation framework. It supports multiple data formats and conversation formats and helps users quickly evaluate the performance of SFT models. With reasonable evaluation parameter configuration, you can obtain accurate evaluation results and locate model problems through detailed error analysis, providing guidance for model optimization.

Converting an existing inference script into an SFT evaluation script is very simple. You only need to replace the execution script and add the evaluation-related parameters. This enables users to conveniently use the existing model configurations and parallel strategies for SFT model evaluation without rewriting complex inference scripts.

### Key Advantages

1. **Flexible data format support**: automatically identify multiple common conversation data formats, reducing data preprocessing effort
2. **Complete evaluation flow**: provide an end-to-end evaluation solution from data loading and model inference to result analysis
3. **Detailed error analysis**: output detailed prediction error information to help locate model problems
4. **Distributed evaluation support**: support efficient evaluation in multi-NPU and multi-node environments
5. **Easy to extend**: support custom comparison rules and data formats to suit different evaluation needs

### Best Practices

1. **Parameter configuration**: ensure that the parameter configuration during inference is consistent with that during training, especially the parallel partitioning parameters
2. **Batch size adjustment**: set the evaluation batch size reasonably based on the hardware configuration to balance evaluation efficiency and memory usage
3. **Data preparation**: ensure that the evaluation data format is correct and the data quality is good
4. **Result analysis**: make full use of the detailed error analysis information to guide model optimization
5. **Distributed usage**: remember to add the `--broadcast` parameter when using it in multi-NPU environments

By following these best practices, you can make full use of the advantages of the MindSpeed LLM SFT evaluation feature and obtain accurate and reliable evaluation results.
