# MindSpeed LLM Test Case Contribution Guide

All test cases support only the Megatron-Mcore model structure.

## CI Gate Guard List

CI gate cases guard the key models and basic features of the repository, covering smoke test scenarios. Before a PR is merged, all CI gate cases must pass the full test suite.

<table>
    <tr>
        <th>Tests</th>
        <th>Module</th>
        <th>Features</th>
        <th>Scripts</th>
        <th>Acc.</th>
        <th>Throu.</th>
        <th>Mem.</th>
    </tr>
    <tr>
        <td rowspan="11">ST</td>
        <td rowspan="7">Pretrain</td>
        <td>TP, PP, VPP, distributed_optimizer, o2_gradient, o2_optimizer, recompute, enable_recompute_layers_per_pp_rank, FA_TND, use_fused_rotary_pos_emb</td>
        <td><a href="st/shell_scripts/qwen3_8b_tp2_pp4_vpp2.sh">qwen3_8b_tp2_pp4_vpp2.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>swap_attention, recompute_activation_function, enable_recompute_layers_per_pp_rank, reuse_fp32_param</td>
        <td><a href="st/shell_scripts/qwen3_8b_tp2_pp4_vpp2_swap.sh">qwen3_8b_tp2_pp4_vpp2_swap.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>noop_layers, recompute_norm</td>
        <td><a href="st/shell_scripts/qwen3_8b_tp2_pp2_vpp2_noop_layer.sh">qwen3_8b_tp2_pp2_vpp2_noop_layer.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>cp_hybrid, gqa</td>
        <td><a href="st/shell_scripts/pretrain_qwen3_8b_4k_hybridcp_gqa.sh">pretrain_qwen3_8b_4k_hybridcp_gqa.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>EP, CP, num_experts, moe_router_topk, aux_loss, moe_allgather, group_query_attention, rotary_base</td>
        <td><a href="st/shell_scripts/qwen3_30b_tp4_cp2_ep2.sh">qwen3_30b_tp4_cp2_ep2.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>dsa_indexer, mhc, kv_compress, moe_fb_overlap, triton-mhc, seq_aux, index_loss</td>
        <td><a href="st/shell_scripts/deepseek4_flash_mcore_tp1_pp1_ep8.sh">deepseek4_flash_mcore_tp1_pp1_ep8.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>LoRA, lora-fusion, rope, no-pad-to-seq-lengths, enable-hf2mg-convert, auto_data_process</td>
        <td><a href="st/shell_scripts/tune_qwen3_8b_lora_tp2pp1.sh">tune_qwen3_8b_lora_tp2pp1.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="1">DPO</td>
        <td>is_pairwise_dataset, cyclic, TP, use_distributed_optimizer</td>
        <td><a href="st/shell_scripts/dpo_qwen3_8b_tp2_pp1_cyclic_pairwise.sh">dpo_qwen3_8b_tp2_pp1_cyclic_pairwise.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="3">FSDP</td>
        <td>fsdp pretrain</td>
        <td><a href="st/shell_scripts/pretrain_qwen3_8b_4k_fsdp2.sh">pretrain_qwen3_8b_4k_fsdp2.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>fsdp sft</td>
        <td><a href="st/shell_scripts/tune_gpt_oss_20b_a3b_4k_fsdp2.sh">tune_gpt_oss_20b_a3b_4k_fsdp2.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>deepseek4, cp_kvallgather, mtp, moe_ep_config, recompute</td>
        <td><a href="st/shell_scripts/pretrain_deepseek4_flash_1k_fsdp2_cp2.sh">pretrain_deepseek4_flash_1k_fsdp2_cp2.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="12">UT</td>
        <td>Inference</td>
        <td>greedy_search</td>
        <td><a href="ut/inference/test_inference.py">test_inference.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>Evaluation</td>
        <td>qwen2_mmlu, data_utils, file_utils, eval_template, eval_postprocess, human_utils</td>
        <td>
            <a href="ut/evaluation/test_evaluate.py">test_evaluate.py</a><br>
            <a href="ut/evaluation/test_data_utils.py">test_data_utils.py</a><br>
            <a href="ut/evaluation/test_file_utils.py">test_file_utils.py</a><br>
            <a href="ut/evaluation/test_eval_template.py">test_eval_template.py</a><br>
            <a href="ut/evaluation/test_eval_postprocess.py">test_eval_postprocess.py</a><br>
            <a href="ut/evaluation/test_human_utils.py">test_human_utils.py</a>
        </td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td rowspan="3">Checkpoint</td>
        <td>hf2mcore, TP, PP, EP, VPP, noop_layers, deepseek3, deepseek4, longcat</td>
        <td><a href="ut/checkpoint/test_checkpoint.py">test_checkpoint.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>deepseek4, deepseek4_base, online conversion routing, from_train</td>
        <td><a href="ut/checkpoint/test_deepseek4_online_conversion.py">test_deepseek4_online_conversion.py</a></td>
        <td></td>
        <td></td>
        <td></td>
        </tr>
        <tr>
        <td>longcat, online conversion routing, from_train</td>
        <td><a href="ut/checkpoint/test_longcat_conversion.py">test_longcat_conversion.py</a></td>
        <td></td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td rowspan="1">ProcessData</td>
        <td>pretrain_data_alpaca</td>
        <td><a href="ut/process_data/test_preprocess_data.py">test_preprocess_data.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td rowspan="2">FSDP2</td>
        <td>parallel_engine_config</td>
        <td><a href="ut/fsdp2/test_parallel_engine_config.py">test_parallel_engine_config.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>clip_grad_norm</td>
        <td><a href="ut/fsdp2/test_clip_grad_norm.py">test_clip_grad_norm.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td rowspan="3">Optimizer</td>
        <td>grad_norm, replica_scaling, scale_in</td>
        <td><a href="ut/optimizer/test_clip_grads.py">test_clip_grads.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>adam, sgd, cpu_offload, grad_scaler, moe</td>
        <td><a href="ut/optimizer/test_optimizer_init.py">test_optimizer_init.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>distributed_optimizer, reuse_fp32_param, high_availability</td>
        <td><a href="ut/optimizer/test_distrib_optimizer.py">test_distrib_optimizer.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>Training</td>
        <td>AutoBridge parameter mapping, entry invocation, model loading protection, state recovery, and checkpoint compatibility; CPU/mock cases that require no Bridge repo, NPU, model weights, or datasets</td>
        <td>
            <a href="ut/training/test_autobridge.py">test_autobridge.py</a><br>
            <a href="ut/training/test_autobridge_entrypoint.py">test_autobridge_entrypoint.py</a><br>
            <a href="ut/training/test_autobridge_compat.py">test_autobridge_compat.py</a>
        </td>
        <td></td>
        <td></td>
        <td></td>
    </tr>

    <tr>
        <td>FeaturesManager</td>
        <td>CLI parameters, JSON case loading, lifecycle, parameter validation, runtime adaptation, and patch registration; includes features such as Context Parallel, DeepSeek V4, Attention, and Optimizer. Each Python file uses a JSON case configuration with the same name; no model weights or datasets are required.</td>
        <td>
            <a href="ut/features_manager/test_arguments.py">test_arguments.py</a><br>
            <a href="ut/features_manager/test_attention_gates.py">test_attention_gates.py</a><br>
            <a href="ut/features_manager/test_basic_adaptation.py">test_basic_adaptation.py</a><br>
            <a href="ut/features_manager/test_core_contracts.py">test_core_contracts.py</a><br>
            <a href="ut/features_manager/test_integration_contracts.py">test_integration_contracts.py</a><br>
            <a href="ut/features_manager/test_json_config.py">test_json_config.py</a><br>
            <a href="ut/features_manager/test_lifecycle_edges.py">test_lifecycle_edges.py</a><br>
            <a href="ut/features_manager/test_optimizer_patches.py">test_optimizer_patches.py</a><br>
            <a href="ut/features_manager/test_parallel_patches.py">test_parallel_patches.py</a><br>
            <a href="ut/features_manager/test_patch_contracts.py">test_patch_contracts.py</a><br>
            <a href="ut/features_manager/test_patch_routing_extended.py">test_patch_routing_extended.py</a><br>
            <a href="ut/features_manager/test_runtime_adaptation.py">test_runtime_adaptation.py</a><br>
            <a href="ut/features_manager/test_validation.py">test_validation.py</a><br>
            <a href="ut/features_manager/test_validation_extended.py">test_validation_extended.py</a>
        </td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
</table>

## Pipeline Guard List

Pipeline cases provide full coverage of all models and all features in the repository. They are launched every night and produce a test report the next day.

<table>
    <tr>
        <th>Tests</th>
        <th>Module</th>
        <th>Features</th>
        <th>Scripts</th>
        <th>Acc.</th>
        <th>Throu.</th>
        <th>Mem.</th>
    </tr>
    <tr>
        <td rowspan="28">LEGACY</td>
        <td rowspan="1">baichuan2-13B</td>
        <td>baichuan2_13b, no-gradient-accumulation-fusion</td>
        <td><a href="pipeline/legacy/baichuan2-13B/baichuan2_13b_tp8_pp1_mcore.sh">baichuan2_13b_tp8_pp1_mcore.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="1">chatglm3-6B</td>
        <td>chatglm3-6B, use-glm-rope, overlap-grad-reduce, overlap-param-gather</td>
        <td><a href="pipeline/legacy/chatglm3-6B/chatglm3_tp1_pp2_rope.sh">chatglm3_tp1_pp2_rope.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="3">deepseek2</td>
        <td>deepseekv2, moe-grouped-gemm, moe-permutation-async-comm, first-k-dense-replace</td>
        <td><a href="pipeline/legacy/deepseek2/deepseek2_tp1_pp1_mcore_moe.sh">deepseek2_tp1_pp1_mcore_moe.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
        <tr>
        <td>mla_attention, moe_grouped_gemm, EP, allgather_dispatcher, moe_allgather_overlap_comm, use_fused_rotary_pos_emb, recompute_norm</td>
        <td><a href="pipeline/legacy/deepseek2/deepseek_v2_mcore_tp1_pp1_ep8.sh">deepseek_v2_mcore_tp1_pp1_ep8.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>moe_alltoall_overlap_comm, moe-zero-memory, swap-attention, reuse_fp32_param, fused_rmsnorm, fused_swiglu</td>
        <td><a href="pipeline/legacy/deepseek2/deepseek_500b_tp1_pp2_ep2_cp2_overlap.sh">deepseek_500b_tp1_pp2_ep2_cp2_overlap.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="1">glm4</td>
        <td>glm4, overlap_grad_reduce, overlap_param_gather, distributed_optimizer, GQA, GLM-rope</td>
        <td><a href="pipeline/legacy/glm4/glm4_9b_8k_tp2_pp2_ptd.sh">glm4_9b_8k_tp2_pp2_ptd.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="1">gpt4</td>
        <td>gpt4, distributed_optimizer, overlap_grad_reduce, overlap_param_gather</td>
        <td><a href="pipeline/legacy/gpt4/gpt4_mcore_tp4_cp2_32k_moe_drop.sh">gpt4_mcore_tp4_cp2_32k_moe_drop.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="1">grok1</td>
        <td>grok1, distributed_optimizer, reuse_fp32_param</td>
        <td><a href="pipeline/legacy/grok1/grok1_40b_tp4_ep2_ptd.sh">grok1_40b_tp4_ep2_ptd.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="1">hunyuan</td>
        <td>hunyuan, distributed_optimizer, share_kvstates</td>
        <td><a href="pipeline/legacy/hunyuan/tune_hunyuanLarge_389b_tp1_pp1_ep8_ptd.sh">tune_hunyuanLarge_389b_tp1_pp1_ep8_ptd.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="11">llama2</td>
        <td>llama2, distributed_optimizer, overlap_grad_reduce, gloo</td>
        <td><a href="pipeline/legacy/llama2/llama2_tp1_pp8_patch_gloo_ptd.sh">llama2_tp1_pp8_patch_gloo_ptd.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>llama2, TP-2D, ring_cp, distributed_optimizer, overlap_grad_reduce</td>
        <td><a href="pipeline/legacy/llama2/llama2_tp4cp2pp1_tp2d_tpx2tpy2_ringcp.sh">llama2_tp4cp2pp1_tp2d_tpx2tpy2_ringcp.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>llama2, TP-2D, ulysses_cp, distributed_optimizer, overlap_grad_reduce</td>
        <td><a href="pipeline/legacy/llama2/llama2_tp4cp2pp1_tp2d_tpx2tpy2_ulysses.sh">llama2_tp4cp2pp1_tp2d_tpx2tpy2_ulysses.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>llama2, TP-2D, VPP, distributed_optimizer, overlap_grad_reduce</td>
        <td><a href="pipeline/legacy/llama2/llama2_tp4pp2vpp2_tp2d_tpx2tpy2.sh">llama2_tp4pp2vpp2_tp2d_tpx2tpy2.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>llama2, distributed_optimizer, overlap_grad_reduce, ascend_coc</td>
        <td><a href="pipeline/legacy/llama2/llama2_tp8_pp1_coc_ptd.sh">llama2_tp8_pp1_coc_ptd.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>llama2, LoRA, lora-fusion, SFT</td>
        <td><a href="pipeline/legacy/llama2/tune_llama2_tp1_pp1_lora_ptd.sh">tune_llama2_tp1_pp1_lora_ptd.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>llama2, LU-LoRA, lora-fusion, SFT</td>
        <td><a href="pipeline/legacy/llama2/tune_llama2_tp1_pp1_lu_lora_ptd.sh">tune_llama2_tp1_pp1_lu_lora_ptd.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>llama2, VPP, distributed_optimizer, overlap_grad_reduce, SFT</td>
        <td><a href="pipeline/legacy/llama2/tune_llama2_tp2_pp4_vpp2_mcore_full.sh">tune_llama2_tp2_pp4_vpp2_mcore_full.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>llama2, CP, megatron_cp_algo, use-fused-ring-attention-update</td>
        <td><a href="pipeline/legacy/llama2/llama2_tp2_cp4_general_double_ring.sh">llama2_tp2_cp4_general_double_ring.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>llama2, swap_attention, recompute_activation_function, enable_recompute_layers_per_pp_rank, reuse_fp32_param</td>
        <td><a href="pipeline/legacy/llama2/llama2_tp2_pp4_vpp2_swap.sh">llama2_tp2_pp4_vpp2_swap.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>llama2, TP, PP, VPP, distributed_optimizer, o2_gradient, o2_optimizer, FA_TND</td>
        <td><a href="pipeline/legacy/llama2/llama2_tp2_pp4_vpp2_ptd.sh">llama2_tp2_pp4_vpp2_ptd.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="3">llama3</td>
        <td>llama3, VPP, GQA, recompute, manual_gc</td>
        <td><a href="pipeline/legacy/llama3/llama3_tp2_pp2_vpp1.sh">llama3_tp2_pp2_vpp1.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>llama3, LoRA, lora-fusion, llama3-rope, no-pad-to-seq-lengths, enable-hf2mg-convert, auto_data_process</td>
        <td><a href="pipeline/legacy/llama3/tune_llama3_8b_lora_tp1pp8.sh">tune_llama3_8b_lora_tp1pp8.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>noop_layers, recompute_norm</td>
        <td><a href="pipeline/legacy/llama3/llama3_mcore_tp2_pp2_vpp2_noop_layer.sh">llama3_mcore_tp2_pp2_vpp2_noop_layer.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="2">mamba2</td>
        <td>mamba2, mamba_cp_algo, distributed_optimizer, reuse_fp32_param, overlap_grad_reduce, overlap_param_gather</td>
        <td><a href="pipeline/legacy/mamba2/mamba2_2.7b_tp1_pp1.sh">mamba2_2.7b_tp1_pp1.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>mamba_cp_algo, distributed_optimizer, reuse_fp32_param, recompute-granularity, enable-recompute-layers-per-pp-rank</td>
        <td><a href="pipeline/legacy/mamba2/mamba2_8b_tp4_pp1_cp2_recompute_4k_ptd.sh">mamba2_8b_tp4_pp1_cp2_recompute_4k_ptd.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="1">mixtral</td>
        <td> mixtral_8x7b, EP, CP, num_experts, moe_router_topk, aux_loss, moe_allgather, group_query_attention, rotary_base </td>
        <td><a href="pipeline/legacy/mixtral/mixtral_mcore_tp4_cp2_ep2_ptd.sh">mixtral_mcore_tp4_cp2_ep2_ptd.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="2">qwen25</td>
        <td>qwen2-moe, distributed_optimizer, overlap_grad_reduce, overlap_param_gather, profile</td>
        <td><a href="pipeline/legacy/qwen25/qwen2_moe_tp1_pp2_ep2_cp2_32k.sh">qwen2_moe_tp1_pp2_ep2_cp2_32k.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>qwen25, distributed_optimizer, overlap_grad_reduce, SFT, neat_pack, padded_samples</td>
        <td><a href="pipeline/legacy/qwen25/tune_qwen25_0point5b_tp1_pp1_pack.sh">tune_qwen25_0point5b_tp1_pp1_pack.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="26">ST</td>
        <td rowspan="3">deepseek3</td>
        <td>deepseekv3, dualpipev, mla-up-proj-tp-overlap, moe-fb-overlap</td>
        <td><a href="pipeline/st/deepseek3/deepseek_v3_mcore_tp2_pp2_ep2_dualpipev_fb.sh">deepseek_v3_mcore_tp2_pp2_ep2_dualpipev_fb.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>moe-fb-overlap, mtp-mem-efficient-logits, mla-mm-split, mla-fa-without-pad</td>
        <td><a href="pipeline/st/deepseek3/deepseek32_tp1_pp2_vpp1_ep4.sh">deepseek32_tp1_pp2_vpp1_ep4.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>deepseekv3, MLA, MTP, n_group, seq_aux, alltoall_seq, first-k-dense-replace, sigmoid router, expert bias, reuse_fp32_param, yarn rope</td>
        <td><a href="pipeline/st/deepseek3/deepseek_v3_mcore_tp1_pp2_ep4.sh">deepseek_v3_mcore_tp1_pp2_ep4.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="1">deepseek4-flash</td>
        <td>deepseek4, fsdp2 pretrain, cp_off base scenario (default attn impl)</td>
        <td><a href="pipeline/st/deepseek4-flash/pretrain_deepseek4_flash_1k_fsdp2.sh">pretrain_deepseek4_flash_1k_fsdp2.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="1">step3.5-flash</td>
        <td>fsdp2 pretrain</td>
        <td><a href="pipeline/st/step35-flash/pretrain_step_3p5_flash_4K_fsdp2.sh">pretrain_step_3p5_flash_4K_fsdp2.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="2">high_availability</td>
        <td>high_availability error_dump</td>
        <td><a href="pipeline/st/high_availability/high_availability_error_dump_ptd.sh">high_availability_error_dump_ptd.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>high_availability uce_error</td>
        <td><a href="pipeline/st/high_availability/high_availability_uce_error_ptd.sh">high_availability_uce_error_ptd.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="1">internlm3</td>
        <td>internlm3, distributed_optimizer, fused_ring_attention_update</td>
        <td><a href="pipeline/st/interlm3/internlm3_8b_tp1_pp4_cp2_ptd.sh">internlm3_8b_tp1_pp4_cp2_ptd.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="1">longcat-flash</td>
        <td>longcat-flash, ETP, MLA, distributed_optimizer</td>
        <td><a href="pipeline/st/longcat-flash/longcat_flash_560b_tp2pp1ep2etp1.sh">longcat_flash_560b_tp2pp1ep2etp1.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="1">longcat-flash-lite</td>
        <td>longcat-flash-lite, FSDP2 pretrain, EP, recompute, N-gram embedding, HF checkpoint online conversion</td>
        <td><a href="pipeline/st/longcat-flash-lite/pretrain_longcat_flash_lite_4k_fsdp2.sh">pretrain_longcat_flash_lite_4k_fsdp2.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td></td>
    </tr>
    <tr>
        <td rowspan="1">mamba3</td>
        <td>mamba3, fsdp2 pretrain</td>
        <td><a href="pipeline/st/mamba3/pretrain_mamba3_2k_fsdp2.sh">pretrain_mamba3_2k_fsdp2.sh</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td rowspan="1">phi35-moe</td>
        <td>phi35-moe, distributed_optimizer, overlap_grad_reduce, overlap_param_gather, longrope</td>
        <td><a href="pipeline/st/phi35-moe/phi35_moe_tp1_pp8_mcore.sh">phi35_moe_tp1_pp8_mcore.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="1">qwen3-8b</td>
        <td>cp_ring, general_cp, distributed_optimizer, reuse_fp32_param, fused_rmsnorm, fused_swiglu, fused_rope, overlap_grad_reduce, overlap_param_gather</td>
        <td><a href="pipeline/st/qwen3-8b/pretrain_qwen3_8b_general_cp_ring.sh">pretrain_qwen3_8b_general_cp_ring.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="4">qwen3-30b</td>
        <td>qwen3-30b DPO, distributed_optimizer, recompute, DPO</td>
        <td><a href="pipeline/st/qwen3-30b/dpo_qwen3_30b_a3b_16K_A3_ptd_tp2pp4.sh">dpo_qwen3_30b_a3b_16K_A3_ptd_tp2pp4.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
        <tr>
        <td>qwen3-30b layer2, async-save</td>
        <td><a href="pipeline/st/qwen3-30b/qwen3-30b-layer2-dist.sh">qwen3-30b-layer2-dist.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>qwen3-30b w4a16-mxfp4</td>
        <td><a href="pipeline/st/qwen3-30b/tune_qwen3_30b_a3b_4K_full_ptd_tp4_pp2_ep1.sh">tune_qwen3_30b_a3b_4K_full_ptd_tp4_pp2_ep1.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>qwen3-30b, fsdp2 pretrain, MoE, recompute</td>
        <td><a href="pipeline/st/qwen3-30b/pretrain_qwen3_moe_30b_4K_fsdp2.sh">pretrain_qwen3_moe_30b_4K_fsdp2.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="2">qwen3-next</td>
        <td>triton, topk-softmax-in-fp32, moe-router-pre-softmax</td>
        <td><a href="pipeline/st/qwen3-next/qwen3_next_80b_4K_A3_ptd.sh">qwen3_next_80b_4K_A3_ptd.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>ascendc-GDN, pack, cp2, fsdp2</td>
        <td><a href="pipeline/st/qwen3-next/qwen3_next_ascendc-GDN_pack_cp2.sh">qwen3_next_ascendc-GDN_pack_cp2.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="1">seed-oss</td>
        <td>seed-oss, distributed_optimizer, calculate-per-token-loss</td>
        <td><a href="pipeline/st/seed-oss/seed_oss_36b_tp2pp2.sh">seed_oss_36b_tp2pp2.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="4">posttrain</td>
        <td>layerwise_disaggregated_training</td>
        <td><a href="pipeline/st/layerwise_disaggregated_training/tune_qwen25_7b_tp1pp4_layerwise_disaggregated.sh">tune_qwen25_7b_tp1pp4_layerwise_disaggregated.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>layerwise_disaggregated_training vtp</td>
        <td><a href="pipeline/st/layerwise_disaggregated_training/tune_qwen25_7b_vtp_tp2pp4_layerwise_disaggregated.sh">tune_qwen25_7b_vtp_tp2pp4_layerwise_disaggregated.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>layerwise_disaggregated_training vdp</td>
        <td><a href="pipeline/st/layerwise_disaggregated_training/tune_qwen25_7b_vdp_tp2vdp2pp2_layerwise_disaggregated.sh">tune_qwen25_7b_vdp_tp2vdp2pp2_layerwise_disaggregated.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td>layerwise_disaggregated_training vtp and vdp</td>
        <td><a href="pipeline/st/layerwise_disaggregated_training/tune_qwen25_7b_vtp_vdp_vtp2vdp2pp2_layerwise_disaggregated.sh">tune_qwen25_7b_vtp_vdp_vtp2vdp2pp2_layerwise_disaggregated.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="1">minimax-m2.7</td>
        <td>minimax fsdp2 pretrain</td>
        <td><a href="pipeline/st/minimax-m2.7/pretrain_minimax_m2p7_4K_fsdp2.sh">pretrain_minimax_m2p7_4K_fsdp2.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="1">glm52</td>
        <td>glm52 dsa index share index</td>
        <td><a href="pipeline/st/glm52/pretrain_glm52_tp1pp2ep1_dsa_share_index.sh">pretrain_glm52_tp1pp2ep1_dsa_share_index.sh</a></td>
        <td>Y</td>
        <td>Y</td>
        <td>Y</td>
    </tr>
    <tr>
        <td rowspan="30">UT</td>
        <td rowspan="2">checkpoint</td>
    </tr>
    <tr>
        <td>test_checkpoint_v2</td>
        <td><a href="pipeline/ut/checkpoint/test_checkpoint_v2.py">test_checkpoint_v2.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>test_checkpoint</td>
        <td ><a href="pipeline/ut/checkpoint/test_checkpoint.py">test_checkpoint.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td rowspan="3">context_parallel</td>
        <td>test_hybrid_context_parallel</td>
        <td><a href="pipeline/ut/context_parallel/test_hybrid_context_parallel.py">test_hybrid_context_parallel.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>test_ringattn_context_parallel</td>
        <td><a href="pipeline/ut/context_parallel/test_ringattn_context_parallel.py">test_ringattn_context_parallel.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>test_ulysses_context_parallel</td>
        <td><a href="pipeline/ut/context_parallel/test_ulysses_context_parallel.py">test_ulysses_context_parallel.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td rowspan="6">elastic_training</td>
        <td>test_elastic_training_common</td>
        <td><a href="pipeline/ut/elastic_training/test_elastic_training_common.py">test_elastic_training_common.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>test_elastic_training_register</td>
        <td><a href="pipeline/ut/elastic_training/test_elastic_training_register.py">test_elastic_training_register.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>test_elastic_training_repair</td>
        <td><a href="pipeline/ut/elastic_training/test_elastic_training_repair.py">test_elastic_training_repair.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>test_elastic_training_rollback</td>
        <td><a href="pipeline/ut/elastic_training/test_elastic_training_rollback.py">test_elastic_training_rollback.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>test_elastic_training_scale_in_rebuild</td>
        <td><a href="pipeline/ut/elastic_training/test_elastic_training_scale_in_rebuild.py">test_elastic_training_scale_in_rebuild.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>test_elastic_training_scale_out_rebuild</td>
        <td><a href="pipeline/ut/elastic_training/test_elastic_training_scale_out_rebuild.py">test_elastic_training_scale_out_rebuild.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td rowspan="1">evaluation</td>
        <td>mmlu, cmmlu, humaneval, ceval, boolq, gsm8k, agieval, bbh, needlebench</td>
        <td><a href="pipeline/ut/evaluation/test_evaluate.py">test_evaluate.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td rowspan="1">inference</td>
        <td>greedy_search, do_sample_search, beam_search, chat</td>
        <td><a href="pipeline/ut/inference/test_inference.py">test_inference.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td rowspan="3">model_module</td>
        <td>test_attention, DotProductAttention, FlashSelfAttention, alibi</td>
        <td><a href="pipeline/ut/model_module/test_attention.py">test_attention.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>test_rotary_pos_embedding</td>
        <td><a href="pipeline/ut/model_module/test_rotary_pos_embedding.py">test_rotary_pos_embedding.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>test_topk_router, sparsemixer_topk</td>
        <td><a href="pipeline/ut/model_module/test_topk_router.py">test_topk_router.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td rowspan="3">process_data</td>
        <td>test_process_instruction_data, alpaca, sharegpt, openai, merge_datasets, multi_handler, template</td>
        <td><a href="pipeline/ut/process_data/test_process_instruction_data.py">test_process_instruction_data.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>test_process_pairwise_data, alpaca, sharegpt</td>
        <td><a href="pipeline/ut/process_data/test_process_pairwise_data.py">test_process_pairwise_data.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>test_process_pretrain_data, merge_datasets, GPTSentencePieceTokenizer</td>
        <td><a href="pipeline/ut/process_data/test_process_pretrain_data.py">test_process_pretrain_data.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td rowspan="10">posttrain</td>
        <td>ldt_sft, test_convert_ckpt_pp_vpp, convert_ckpt, merge_ckpt</td>
        <td><a href="pipeline/ut/posttrain/ldt_sft/test_convert_ckpt_pp_vpp.py">test_convert_ckpt_pp_vpp.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>ldt_sft, test_core_utils</td>
        <td><a href="pipeline/ut/posttrain/ldt_sft/test_core_utils.py">test_core_utils.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>ldt_sft, test_distributed_data_parallel</td>
        <td><a href="pipeline/ut/posttrain/ldt_sft/test_distributed_data_parallel.py">test_distributed_data_parallel.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>ldt_sft, test_initialize</td>
        <td><a href="pipeline/ut/posttrain/ldt_sft/test_initialize.py">test_initialize.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>ldt_sft, test_ldt_sft_trainer</td>
        <td><a href="pipeline/ut/posttrain/ldt_sft/test_ldt_sft_trainer.py">test_ldt_sft_trainer.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>ldt_sft, test_parallel_state</td>
        <td><a href="pipeline/ut/posttrain/ldt_sft/test_parallel_state.py">test_parallel_state.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>ldt_sft, test_training</td>
        <td><a href="pipeline/ut/posttrain/ldt_sft/test_training.py">test_training.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>ldt_sft, test_utils</td>
        <td><a href="pipeline/ut/posttrain/ldt_sft/test_utils.py">test_utils.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>ldt_sft, test_recompute_adaptor, granular_module_allocation</td>
        <td><a href="pipeline/ut/posttrain/ldt_sft/test_recompute_adaptor.py">test_recompute_adaptor.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
    <tr>
        <td>ldt_sft, test_recompute_common, should_recompute</td>
        <td><a href="pipeline/ut/posttrain/ldt_sft/test_recompute_common.py">test_recompute_common.py</a></td>
        <td>Y</td>
        <td></td>
        <td></td>
    </tr>
</table>

## DT Coverage Guard

### Coverage Analysis Script

When you run the `tests/run_coverage.sh` script, you can add run parameters such as UT, ST, PIPELINE, and all.

```bash
cd MindSpeed-LLM
bash tests/run_coverage.sh UT       # Analyze the coverage of UT cases
bash tests/run_coverage.sh ST       # Analyze the coverage of ST cases
bash tests/run_coverage.sh PIPELINE # Analyze the coverage of PIPELINE cases
bash tests/run_coverage.sh all      # Analyze the coverage of all UT, ST, and PIPELINE cases
```

When the `branch` value in the script is set to `False`, only line coverage is analyzed. Changing the `branch` value to `True` enables branch coverage testing.

### Coverage Report

After you run the `run_coverage.sh` script on an NPU machine, a `COVERAGE` folder is generated in the project directory. The `COVERAGE/logs` folder stores the detailed case execution status, and the `COVERAGE/report` folder stores the repository case coverage report.

`COVERAGE/report/htmlcov.tgz` contains detailed coverage information for all files in the repository. Copy this file to a local computer and decompress it, then open the `htmlcov/index.html` file in a browser to view the information.

## Development Process

### 1. Weights and Dataset Configuration

Store the weights, Tokenizer, and dataset files required by the cases in the /data directory of the blue-zone server according to the following requirements, and register them in the [blue-zone resource list](resource_record_en.md) as required. Otherwise, they will not be admitted to the repository!

Notes:

- Keep only case-related files in the /data/ci directory. Do not introduce other unrelated files.
- To save blue-zone space and improve running efficiency, reuse the existing weight data as much as possible. If you need to upload weight data, set the number of weight layers to the minimum.
- The model name must be consistent with that on Hugging Face. Omitting or customizing the name is strictly prohibited.

Data path and naming rules:

- HF weight and vocabulary path: /data/ci/models/model name/hf/weight or vocabulary file
- MG weight path: /data/ci/models/model name/mg/model name_sharding method
- Original dataset: /data/ci/datasets/origin/dataset name
- Processed dataset: /data/ci/datasets/processed/dataset name
- Evaluation dataset: /data/ci/datasets/eva_dataset/dataset name
- Cache folder: /data/ci/cache/cache file. Before the case execution ends, call shutil.rmtree(dir_path) to delete the cache files.

### 2. Local Verification

After writing a case, first ensure that the case runs correctly locally. Then use the blue-zone standby server to generate the baseline, and submit both the case and the baseline to the repository.

### 3. Case Registration

- Register test case information
To facilitate later maintenance of the cases, annotate the author, the submission date, a brief description, and other information of each case.

For ST cases, annotate the following information at the beginning of the run script:

```bash
#=============================================
# Author: xxx
# Date: xxxx-xx-xx
# Description: Model or feature covered by the testcase
# Remarks: Instructions for the checkpoint, datasets and tokenizer or other more information
#=============================================

```

For UT cases, annotate the following information in the case execution function:

```python
def test_featureA():
    '''
    Author: xxx
    Date: xxxx-xx-xx
    Description: Model or feature covered by the testcase
    Remarks: Instructions for the checkpoint, datasets and tokenizer or other more information
    '''
    ......
```

- Register the guard feature list of the case
Register the model and feature information guarded by the test case in the `/tests/README.md` file.

- Register blue-zone resources
Register the weights, vocabulary, and dataset information used by the case in the `/tests/resource_record.md` file.

### 4. Submitting Cases to the Repository

A feature must be submitted together with its guard case. PRs that contain only business code without a guard case will not be merged!

## Development Rules

All test cases are placed in the `tests` directory, with the following structure:

- The `tests/st/` directory maintains the ST cases that the CI gate pulls.
- The `tests/ut/` directory maintains the UT cases that the CI gate pulls.
- The `tests/pipeline/st` directory maintains the ST cases that the daily PIPELINE pulls.
- The `tests/pipeline/ut` directory maintains the UT cases that the daily PIPELINE pulls.

### ST

① Place contributed script cases in the `st/shell_scripts` folder. The naming rule is **{model name}_{sharding strategy}** or **{model name}_{feature name}**, such as `llama2_tp2_pp4_vpp2_ptd.sh`. Contributors must strictly align with this rule.

② Note that script cases do not need separate log redirection. Log collection is managed uniformly in `test_st.py`.

③ Place baseline data in the `st/baseline_results` folder. **Ensure that the naming fully aligns with the shell script**; otherwise, the automated script will not scan it.

④ To obtain baseline data: obtain the initial data by running the gate task, save the results to a local log or txt file, then extract the data locally through the `transfer_logs_as_json` function in `tests/test_tools/acquire_json.py`, and finally submit it together with the case script.

⑤ When contributing, consider the specific metrics for final validation: accuracy (Acc.), throughput (Throu.), and memory (Mem.). Fill in `Y` in the blank of the corresponding metric; leave it blank if there is no validation.

### UT

① It is recommended that all UT cases be pulled through distributed `pytest`, that is, inherit `DistributedTest` from the tests/common.py file and specify `world_size`. Refer to existing cases for details.

② It is recommended to name folders according to functional features, with at most two levels of directories. All cases use `test` as the naming prefix.

③ New cases can supplement `test_xxx` on the basis of existing cases to ensure the integration of the tested functionality as much as possible. For cases with .json files, add the `test_xxx` configuration to the .json when contributing, and then pass the parameters and construct the case in the .py through `@pytest.mark.parametrize`. **Note that the key naming in the .json must be consistent with test_xxx in the .py.**

④ When contributing, consider the specific metrics for final validation: accuracy (Acc.), throughput (Throu.), and memory (Mem.). Fill in `Y` in the blank of the corresponding metric; leave it blank if there is no validation.
