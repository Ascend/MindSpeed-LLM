# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
"""Model-spec configuration branches without constructing model weights."""

import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.spec_utils import ModuleSpec
from mindspeed_llm.core.transformer.custom_layers.transformer_engine import PTNorm
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


@pytest.mark.parametrize("name", test_config["test_model_spec_name"])
@pytest.mark.parametrize(
    "qk_norm,experts,grouped,implementation",
    test_config["test_model_spec_options"],
)
def test_model_spec_attention_and_mlp_options(name, qk_norm, experts, grouped, implementation):
    """Author: gai0718; Date: 2026-10-27; Description: model spec options; Remarks: no weights."""
    if name == 'qwen2_moe' and not experts:
        experts = 4
    args = SimpleNamespace(
        num_experts=experts,
        moe_grouped_gemm=grouped,
        qk_layernorm=qk_norm,
        transformer_impl=implementation,
        mla_mm_split=False,
        enable_dsa_indexer=False,
        shared_expert_gate=True,
        add_qkv_bias=True,
        add_dense_bias=True,
        tensor_model_parallel_size=1,
    )
    mlp_spec = ModuleSpec(module=IdentityOp)
    with (
        patch('megatron.training.get_args', return_value=args),
        patch('mindspeed_llm.tasks.models.transformer.multi_latent_attention.get_args', return_value=args),
        patch('megatron.core.models.gpt.gpt_layer_specs._get_mlp_module_spec', return_value=mlp_spec) as mlp,
    ):
        namespace = runpy.run_module(f'mindspeed_llm.tasks.models.spec.{name}_spec')
    layer = namespace['layer_spec']
    submodules = layer.submodules
    attention = submodules.self_attention_0 if name == 'longcat' else submodules.self_attention
    assert attention.params['attn_mask_type'] == AttnMaskType.causal
    if name == 'qwen2_moe':
        from megatron.core.transformer.moe.experts import GroupedMLP, SequentialMLP

        assert submodules.mlp.submodules.experts.module is (GroupedMLP if grouped else SequentialMLP)
        assert submodules.mlp.submodules.shared_experts.params['gate'] is True
    else:
        assert submodules.mlp is mlp_spec
    assert layer.module is not None
    if mlp.called:
        options = mlp.call_args.kwargs
        assert options['num_experts'] == (None if name in ['minicpm', 'plm'] else experts)
        assert options['moe_grouped_gemm'] == (False if name in ['minicpm', 'plm'] else grouped)
    if name in ['bailing', 'gemma2', 'grok', 'hunyuan', 'phi35_moe', 'qwen3']:
        assert attention.submodules.q_layernorm is (PTNorm if qk_norm else IdentityOp)
        assert attention.submodules.k_layernorm is (PTNorm if qk_norm else IdentityOp)
    if name == 'gemma2':
        assert submodules.post_attn_norm is PTNorm
        assert submodules.post_mlp_layernorm is PTNorm
    if name == 'longcat':
        from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
        from megatron.core.extensions.transformer_engine import TEColumnParallelLinear, TERowParallelLinear

        use_te = implementation == 'transformer_engine'
        for auxiliary in [submodules.mlps_0, submodules.mlps_1]:
            assert auxiliary.submodules.linear_fc1 is (TEColumnParallelLinear if use_te else ColumnParallelLinear)
            assert auxiliary.submodules.linear_fc2 is (TERowParallelLinear if use_te else RowParallelLinear)


@pytest.mark.parametrize('experts,grouped', [(None, False), (0, False), (4, False), (4, True)])
@pytest.mark.parametrize('qk_norm,shared_gate', [(False, False), (True, True)])
def test_qwen3_next_dense_and_moe_specs(experts, grouped, qk_norm, shared_gate):
    """Author: gai0718; Date: 2026-10-27; Description: dense/MoE expert selection; Remarks: no weights."""
    from megatron.core.transformer.mlp import MLP
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.moe.experts import GroupedMLP, SequentialMLP

    args = SimpleNamespace(
        num_experts=experts, moe_grouped_gemm=grouped, qk_layernorm=qk_norm, shared_expert_gate=shared_gate
    )
    with patch('megatron.training.get_args', return_value=args):
        namespace = runpy.run_module('mindspeed_llm.tasks.models.spec.qwen3_next_spec')
    spec = namespace['layer_spec']
    assert spec.submodules.mlp.module is (MoELayer if experts else MLP)
    assert spec.submodules.self_attention is namespace['full_attention_spec']
    assert namespace['full_attention_spec'].submodules.q_layernorm is (PTNorm if qk_norm else IdentityOp)
    if experts:
        mlp = spec.submodules.mlp.submodules
        assert mlp.experts.module is (GroupedMLP if grouped else SequentialMLP)
        assert (mlp.experts.submodules is None) == grouped
        assert mlp.shared_experts.params['gate'] is shared_gate


def test_mamba_hybrid_stack_submodules():
    """Author: gai0718; Date: 2026-10-27; Description: hybrid Mamba spec; Remarks: no weights."""
    namespace = runpy.run_module('mindspeed_llm.tasks.models.spec.mamba_spec')
    stack = namespace['layer_spec'].submodules
    assert stack.mamba_layer.submodules.norm is PTNorm
    assert stack.attention_layer.submodules.self_attention.params['attn_mask_type'] == AttnMaskType.causal
    assert stack.mlp_layer.submodules.pre_mlp_layernorm is PTNorm


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('split', [False, True])
def test_deepseek4_attention_mtp_and_mhc_specs(enabled, split):
    """Author: gai0718; Date: 2026-10-27; Description: CSA/MTP/MHC wiring; Remarks: no weights."""
    from mindspeed_llm.tasks.models.transformer.deepseek4.csa import DeepSeek4SelfAttention, DeepSeek4MTPSelfAttention
    from mindspeed_llm.tasks.models.transformer.deepseek4.mhc import MHC

    args = SimpleNamespace(
        num_experts=4,
        moe_grouped_gemm=False,
        qk_layernorm=True,
        mla_mm_split=split,
        enable_dsa_indexer=enabled,
        enable_mhc=enabled,
        transformer_impl='local',
    )
    with (
        patch('megatron.training.get_args', return_value=args),
        patch('mindspeed_llm.tasks.models.transformer.deepseek4.csa.get_args', return_value=args),
        patch(
            'megatron.core.models.gpt.gpt_layer_specs._get_mlp_module_spec', return_value=ModuleSpec(module=IdentityOp)
        ),
    ):
        namespace = runpy.run_module('mindspeed_llm.tasks.models.spec.deepseek4_spec')
    main, mtp = namespace['layer_spec'], namespace['mtp_spec']
    assert main.submodules.self_attention.module is DeepSeek4SelfAttention
    assert mtp.submodules.self_attention.module is DeepSeek4MTPSelfAttention
    assert main.submodules.self_attention.submodules is mtp.submodules.self_attention.submodules
    for spec in [main, mtp]:
        if enabled:
            assert spec.submodules.attn_mhc.module is MHC
            assert spec.submodules.mlp_mhc.module is MHC
        else:
            assert spec.submodules.attn_mhc is IdentityOp


def test_minimax_rejects_tensor_parallel_spec():
    """Author: gai0718; Date: 2026-10-27; Description: MiniMax TP validation; Remarks: no weights."""
    args = SimpleNamespace(num_experts=4, moe_grouped_gemm=False, qk_layernorm=True, tensor_model_parallel_size=2)
    with patch('megatron.training.get_args', return_value=args), pytest.raises(AssertionError, match='tp=1'):
        runpy.run_module('mindspeed_llm.tasks.models.spec.minimax_spec')


def test_deepseek4_spec_selects_context_parallel_attention():
    """Author: gai0718; Date: 2026-12-09; Description: DeepSeek4 CP spec branch; Remarks: mocked dependency."""
    fake_module = ModuleType('mindspeed.core.transformer.deepseek_v4')
    fake_module.DeepSeekV4MTPSelfAttentionCP = type('DeepSeekV4MTPSelfAttentionCP', (), {})
    fake_module.DeepSeekV4SelfAttentionCP = type('DeepSeekV4SelfAttentionCP', (), {})
    fake_module.get_deepseek_v4_cp_self_attn_submodules = Mock(side_effect=['main_submodules', 'mtp_submodules'])
    args = SimpleNamespace(
        num_experts=4,
        moe_grouped_gemm=False,
        qk_layernorm=True,
        mla_mm_split=True,
        enable_dsa_indexer=True,
        enable_mhc=True,
        transformer_impl='local',
        context_parallel_size=2,
        context_parallel_algo='deepseek_v4_cp_algo',
    )
    with (
        patch.dict(sys.modules, {'mindspeed.core.transformer.deepseek_v4': fake_module}),
        patch('megatron.training.get_args', return_value=args),
        patch(
            'megatron.core.models.gpt.gpt_layer_specs._get_mlp_module_spec',
            return_value=ModuleSpec(module=IdentityOp),
        ),
    ):
        namespace = runpy.run_module('mindspeed_llm.tasks.models.spec.deepseek4_spec')
    layer = namespace['layer_spec']
    mtp = namespace['mtp_spec']
    assert layer.submodules.self_attention.module is fake_module.DeepSeekV4SelfAttentionCP
    assert mtp.submodules.self_attention.module is fake_module.DeepSeekV4MTPSelfAttentionCP
    assert layer.submodules.self_attention.submodules == 'main_submodules'
    assert mtp.submodules.self_attention.submodules == 'mtp_submodules'
    calls = fake_module.get_deepseek_v4_cp_self_attn_submodules.call_args_list
    assert calls[0].kwargs['enable_dsa_indexer'] is True
    assert calls[1].kwargs['enable_dsa_indexer'] is False
    assert calls[1].kwargs['compressor'] is False
