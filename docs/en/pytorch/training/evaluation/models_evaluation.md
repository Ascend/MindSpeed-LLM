# MindSpeed LLM Evaluation Support

This document describes the LLM evaluation support of MindSpeed LLM, lists the currently supported benchmark datasets, and provides the evaluation scores of each model on MindSpeed LLM and public leaderboards. It is intended for users who need to evaluate LLM accuracy.

## Supported Benchmarks

MindSpeed LLM supports evaluating the accuracy of LLMs on public benchmark datasets. The supported benchmarks are listed below.

| Benchmark   | Download Link                                                               | Validation Set | MindSpeed LLM                                                               | OpenCompass                                                      |
|-------------|---------------------------------------------------------------------------|------|-----------------------------------------------------------------------------|------------------------------------------------------------------|
| MMLU        | [MMLU Dataset](https://huggingface.co/datasets/cais/mmlu/resolve/main/data.tar?utm_source=chatgpt.com)     | test | [45.73%](https://gitcode.com/Ascend/MindSpeed-LLM/blob/26.0.0/examples/mcore/llama2/evaluate_llama2_7b_mmlu_ptd.sh)     | [45.3%](https://hub.opencompass.org.cn/dataset-detail/MMLU)      |
| CEval       | [Hugging Face](https://huggingface.co/datasets/ceval/ceval-exam/tree/main) | val  | [33.87%](https://gitcode.com/Ascend/MindSpeed-LLM/blob/26.0.0/examples/mcore/llama2/evaluate_llama2_7b_ceval_ptd.sh)    | [32.5%](https://hub.opencompass.org.cn/dataset-detail/C-Eval)    |
| BoolQ       | [GitHub](https://github.com/google-research-datasets/boolean-questions?tab=readme-ov-file#dataset-links)                       | dev  | [75.44%](https://gitcode.com/Ascend/MindSpeed-LLM/blob/26.0.0/examples/mcore/llama2/evaluate_llama2_7b_boolq_ptd.sh)    | [74.9%](https://hub.opencompass.org.cn/dataset-detail/BoolQ)     |
| BBH         | [GitHub](https://github.com/suzgunmirac/BIG-Bench-Hard/tree/main/bbh)     | test | [34.4%](https://gitcode.com/Ascend/MindSpeed-LLM/blob/26.0.0/examples/mcore/llama2/evaluate_llama2_7b_bbh_ptd.sh)       | [32.5%](https://hub.opencompass.org.cn/dataset-detail/BBH)       |
| AGIEval     | [GitHub](https://github.com/ruixiangcui/AGIEval/tree/main)                | test | [20.6%](https://gitcode.com/Ascend/MindSpeed-LLM/blob/26.0.0/examples/mcore/llama2/evaluate_llama2_7b_agieval_ptd.sh)   | [20.6%](https://hub.opencompass.org.cn/dataset-detail/AGIEval)   |
| HumanEval   | [GitHub](https://github.com/openai/human-eval/tree/master/data)           | test | [12.8%](https://gitcode.com/Ascend/MindSpeed-LLM/blob/26.0.0/examples/mcore/llama2/evaluate_llama2_7b_humaneval_ptd.sh) | [12.2%](https://hub.opencompass.org.cn/dataset-detail/HumanEval) |
| CMMLU       | [GitHub](https://github.com/haonan-li/CMMLU)        | test | -- | -- |
| GSM8k       | [GitHub](https://github.com/openai/grade-school-math/tree/master/grade_school_math/data)     | -- | -- | -- |
| HellaSwag   | [GitHub](https://github.com/rowanz/hellaswag)                             | -- | -- | -- |
| NeedleBench | [Hugging Face](https://huggingface.co/datasets/opencompass/NeedleBench/tree/main)     | -- | -- | -- |

The following table lists the supported model evaluation statistics for MindSpeed LLM.

| Model                  | Task        | MindSpeed LLM | Community Version                                                             | Model                     | Task        | MindSpeed LLM | Community Version                                                                         |
|------------------------|-------------|-----------|-----------------------------------------------------------------------|--------------------------|-------------|-----------|------------------------------------------------------------------------------------|
| Aquila-7B              | BoolQ       | 77.3%     | --                                                                    | Aquila2-7B               | BoolQ       | 77.8%     | --                                                                                 |
| Aquila2-34B            | BoolQ       | 88.0%     | --                                                                    | Baichuan-7B              | BoolQ       | 69.0%     | [67.0%](https://hub.opencompass.org.cn/dataset-detail/BoolQ)                       |
| Baichuan-13B           | BoolQ       | 74.7%     | [73.6%](https://hub.opencompass.org.cn/dataset-detail/BoolQ)          | Baichuan2-7B             | BoolQ       | 70.0%     | [63.2%](https://hub.opencompass.org.cn/dataset-detail/BoolQ)                       |
| Baichuan2-13B          | BoolQ       | 78.0%     | [67.0%](https://hub.opencompass.org.cn/dataset-detail/BoolQ)          | Bloom-7B                 | MMLU        | 25.1%     | --                                                                                 |
| Bloom-176B             | BoolQ       | 64.5%     | --                                                                    | ChatGLM3-6B              | MMLU        | 61.5%     | --                                                                                 |
| GLM-4-9B               | MMLU        | 74.5%     | [74.7%](https://huggingface.co/THUDM/glm-4-9b)                        | CodeQwen1.5-7B           | HumanEval   | 54.8%     | [51.8%](https://qwenlm.github.io/zh/blog/codeqwen1.5)                             |
| CodeLlama-34B          | HumanEval   | 48.8%     | [48.8%](https://paperswithcode.com/sota/code-generation-on-humaneval) | Gemma-2B                 | MMLU        | 39.6%     | --                                                                                 |
| Gemma-7B               | MMLU        | 52.2%     | --                                                                    | InternLM-7B              | MMLU        | 48.7%     | [51.0%](https://huggingface.co/internlm/internlm-7b)                               |
| Gemma2-9B              | MMLU        | 70.7%     | [71.3%](https://huggingface.co/google/gemma-2-9b)                     | Gemma2-27B               | MMLU        | 75.5%     | [75.2%](https://huggingface.co/google/gemma-2-27b)                                 |
| Llama-7B               | BoolQ       | 74.6%     | [75.4%](https://hub.opencompass.org.cn/dataset-detail/BoolQ)          | Llama-13B                | BoolQ       | 79.6%     | [78.7%](https://hub.opencompass.org.cn/dataset-detail/BoolQ)                       |
| Llama-33B              | BoolQ       | 83.2%     | [83.1%](https://paperswithcode.com/sota/question-answering-on-boolq)  | Llama-65B                | BoolQ       | 85.7%     | [86.6%](https://paperswithcode.com/sota/question-answering-on-boolq)               |
| Llama-2-7B              | MMLU        | 45.7%     | --                                                                    | Llama-2-13B               | BoolQ       | 82.2%     | [81.7%](https://paperswithcode.com/sota/question-answering-on-boolq)               |
| Llama-2-34B             | BoolQ       | 82.0%     | --                                                                    | Llama-2-70B               | BoolQ       | 86.4%     | --                                                                                 |
| Llama-3-8B              | MMLU        | 65.2%     | --                                                                    | Llama-3-70B               | BoolQ       | 78.4%     | --                                                                                 |
| Llama-3.1-8B            | MMLU        | 65.3%     | --                                                                    | Llama-3.1-70B             | MMLU        | 81.8%     | --                                                                                 |
| Llama-3.2-1B            | MMLU        | 31.8%     | [32.2%](https://modelscope.cn/models/LLM-Research/Llama-3.2-1B)       | Llama-3.2-3B              | MMLU        | 56.3%     | [58.0%](https://modelscope.cn/models/LLM-Research/Llama-3.2-3B)                    |
| Mistral-7B             | MMLU        | 56.3%     | --                                                                    | Mixtral-8x7B             | MMLU        | 70.6%     | [70.6%](https://paperswithcode.com/sota/multi-task-language-understanding-on-mmlu) |
| Mixtral-8x22B          | MMLU        | 77%       | [77.8%](https://mistral.ai/news/mixtral-8x22b)                       | MiniCPM-MoE-8x2B         | BoolQ       | 83.9%     | --                                                                                 |
| Qwen-7B                | MMLU        | 58.1%     | [58.2%](https://huggingface.co/Qwen/Qwen-7B)                          | Qwen-14B                 | MMLU        | 65.3%     | [66.3%](https://huggingface.co/Qwen/Qwen-14B)                                      |
| Qwen-72B               | MMLU        | 74.6%     | [77.4%](https://huggingface.co/Qwen/Qwen-72B)                         | Qwen1.5-0.5B             | MMLU        | 39.1%     | --                                                                                 |
| Qwen1.5-1.8B           | MMLU        | 46.2%     | [46.8%](https://qwenlm.github.io/zh/blog/qwen1.5)                    | Qwen1.5-4B               | MMLU        | 59.0%     | [56.1%](https://qwenlm.github.io/zh/blog/qwen1.5)                                  |
| Qwen1.5-7B             | MMLU        | 60.3%     | [61.0%](https://qwenlm.github.io/zh/blog/qwen1.5)                    | Qwen1.5-14B              | MMLU        | 67.3%     | [67.6%](https://qwenlm.github.io/zh/blog/qwen1.5)                                  |
| Qwen1.5-32B            | MMLU        | 72.5%     | [73.4%](https://qwenlm.github.io/zh/blog/qwen1.5)                         | Qwen1.5-72B              | MMLU        | 76.4%     | [77.5%](https://qwenlm.github.io/zh/blog/qwen1.5)                                  |
| Qwen1.5-110B           | MMLU        | 80.4%     | [80.4%](https://qwenlm.github.io/zh/blog/qwen1.5-110b)               | Yi-34B                   | MMLU        | 76.3%     | [75.8%](https://hub.opencompass.org.cn/dataset-detail/MMLU)                        |
| Qwen2-0.5B             | MMLU        | 44.6%     | [45.4%](https://qwenlm.github.io/zh/blog/qwen2)                      | Qwen2-1.5B               | MMLU        | 54.7%     | [56.5%](https://qwenlm.github.io/zh/blog/qwen2)                                   |
| Qwen2-7B               | MMLU        | 70.3%     | [70.3%](https://qwenlm.github.io/zh/blog/qwen2)                      | Qwen2-57B-A14B           | MMLU        | 75.6%     | [76.5%](https://qwenlm.github.io/zh/blog/qwen2)                                   |
| Qwen2-72B              | MMLU        | 83.6%     | [84.2%](https://qwenlm.github.io/zh/blog/qwen2)                      | MiniCPM-2B               | MMLU        | 51.6%     | [53.4%](https://github.com/OpenBMB/MiniCPM?tab=readme-ov-file#3)                   |
| DeepSeek-V2-Lite-16B   | MMLU        | 58.1%     | [58.3%](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite)          | Qwen2.5-0.5B             | MMLU        | 47.67%    | [47.5%](https://qwenlm.github.io/blog/qwen2.5-llm)                                |
| Qwen2.5-1.5B           | MMLU        | 59.4%     | [60.9%](https://qwenlm.github.io/blog/qwen2.5-llm)                   | Qwen2.5-3B               | MMLU        | 65.6%     | [65.6%](https://qwenlm.github.io/blog/qwen2.5-llm)                                |
| Qwen2.5-7B             | MMLU        | 73.8%     | [74.2%](https://qwenlm.github.io/blog/qwen2.5-llm)                   | Qwen2.5-14B              | MMLU        | 79.4%     | [79.7%](https://qwenlm.github.io/blog/qwen2.5-llm)                                |
| Qwen2.5-32B            | MMLU        | 83.3%     | [83.3%](https://qwenlm.github.io/blog/qwen2.5-llm)                   | Qwen2.5-72B              | MMLU        | 85.59%    | [86.1%](https://qwenlm.github.io/blog/qwen2.5-llm)                                |
| InternLM2.5-1.8B       | MMLU        | 51.3%     | [53.5%](https://huggingface.co/internlm/internlm2_5-1_8b)             | InternLM2.5-7B           | MMLU        | 71.6%     | [71.6%](https://huggingface.co/internlm/internlm2_5-7b)                            |
| InternLM2.5-20B        | MMLU        | 73.3%     | [74.2%](https://huggingface.co/internlm/internlm2_5-20b)              | InternLM3-8B             | MMLU        | 76.6%     | [76.6%](https://huggingface.co/internlm/internlm3-8b-instruct)                     |
| Yi1.5-6B               | MMLU        | 63.2%     | [63.5%](https://huggingface.co/01-ai/Yi-1.5-6B/tree/main)             | Yi1.5-9B                 | MMLU        | 69.2%     | [69.5%](https://huggingface.co/01-ai/Yi-1.5-9B/tree/main)                          |
| Yi1.5-34B              | MMLU        | 76.9%     | [77.1%](https://huggingface.co/01-ai/Yi-1.5-34B/tree/main)            | CodeQwen2.5-7B           | HumanEval   | 66.5%     | [61.6%](https://modelscope.cn/models/Qwen/Qwen2.5-Coder-7B)                        |
| Qwen2.5-Math-7B        | MMLU-STEM   | 67.8%     | [67.8%](https://github.com/QwenLM/Qwen2.5-Math/tree/main)             | Qwen2.5-Math-72B         | MMLU-STEM   | 83.7%     | [82.8%](https://github.com/QwenLM/Qwen2.5-Math/tree/main)                         |
| MiniCPM3-4B            | MMLU        | 63.7%     | [64.6%](https://huggingface.co/openbmb/MiniCPM3-4B)                   | Phi-3.5-mini-instruct    | MMLU        | 64.39%    | [64.34%](https://huggingface.co/microsoft/Phi-3.5-mini-instruct)                  |
| Phi-3.5-MoE-instruct   | MMLU        | 78.5%     | [78.9%](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct)        | DeepSeek-Math-7B         | MMLU-STEM   | 56.5%     | [56.5%](https://github.com/deepseek-ai/DeepSeek-Math)                              |
| DeepSeek-V2.5          | MMLU        | 79.3%     | [80.6%](https://huggingface.co/deepseek-ai/DeepSeek-V2.5)             | DeepSeek-V2-236B         | MMLU        | 78.1%     | [78.5%](https://huggingface.co/deepseek-ai/DeepSeek-V2)                            |
| Llama-3.3-70B-Instruct  | MMLU        | 82.7%     | --                                                                    | QwQ-32B                  | MMLU        | 81.19%    | --                                                                                 |

## Evaluation Guide

The MindSpeed LLM evaluation guide is available here: [Evaluation Guide](./evaluation_guide.md).

## Evaluation Introduction

[MMLU Evaluation](./evaluation_datasets/mmlu_evaluation.md)

[CEval Evaluation](./evaluation_datasets/ceval_evaluation.md)

[BoolQ Evaluation](./evaluation_datasets/boolq_evaluation.md)

[BBH Evaluation](./evaluation_datasets/bbh_evaluation.md)

[AGI Evaluation](./evaluation_datasets/agi_evaluation.md)

[HumanEval Evaluation](./evaluation_datasets/human_eval_evaluation.md)

[CMMLU Evaluation](./evaluation_datasets/cmmlu_evaluation.md)

[GSM8K Evaluation](./evaluation_datasets/gsm8k_evaluation.md)

[HellaSwag Evaluation](./evaluation_datasets/hellaswag_evaluation.md)

[NeedleBench Accuracy Test](./evaluation_datasets/needlebench-evaluation.md)
