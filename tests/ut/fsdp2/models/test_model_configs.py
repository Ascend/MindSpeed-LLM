# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Model configuration round trips preserve architecture and rotary settings."""

from pathlib import Path

import pytest

from mindspeed_llm.fsdp2.models.minimax_m27.configuration_minimax_m2 import MiniMaxM2Config
from mindspeed_llm.fsdp2.models.step35.configuration_step3p5 import Step3p5Config
from tests.test_tools.utils import create_testconfig


@pytest.fixture(autouse=True)
def deterministic_seed():
    """Do not leak RNG changes into other CI tests."""
    import torch

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1728)
        yield


class TestModelConfigs:
    """Validate model configs behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, kv_heads, head_dim, rotary_dim", test_config["test_minimax_roundtrip"])
    def test_minimax_roundtrip(self, label, tmp_path, kv_heads, head_dim, rotary_dim):
        """Description: normalize legacy KV heads and rotary fractions, then preserve them through JSON I/O."""
        extra = {'rotary_dim': rotary_dim} if rotary_dim is not None else {}
        config = MiniMaxM2Config(
            hidden_size=16,
            num_attention_heads=4,
            num_key_value_heads=kv_heads,
            head_dim=head_dim,
            use_qk_norm=True,
            num_hidden_layers=2,
            **extra,
        )
        assert config.num_key_value_heads == (kv_heads if kv_heads is not None else 4)
        expected_rotary = rotary_dim if rotary_dim is not None else head_dim
        assert config.rotary_dim == expected_rotary
        assert config.partial_rotary_factor == pytest.approx(expected_rotary / head_dim if head_dim else 1)
        config.save_pretrained(tmp_path)
        restored = MiniMaxM2Config.from_pretrained(tmp_path)
        for name in ['hidden_size', 'num_key_value_heads', 'rotary_dim', 'partial_rotary_factor', 'use_qk_norm']:
            assert getattr(restored, name) == getattr(config, name)

    @pytest.mark.parametrize("label, sliding_window, use_cache", test_config["test_step_roundtrip"])
    def test_step_roundtrip(self, label, tmp_path, sliding_window, use_cache):
        """Description: Step configuration retains MoE, window, layer types and custom HF fields."""
        config = Step3p5Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            vocab_size=32,
            num_attention_heads=4,
            num_attention_groups=2,
            head_dim=4,
            share_expert_dims=8,
            moe_num_experts=4,
            moe_top_k=2,
            moe_layers_enum=(1,),
            sliding_window=sliding_window,
            layer_types=['full_attention', 'sliding_attention'],
            use_cache=use_cache,
            bos_token_id=3,
        )
        assert config.share_expert_dim == 8
        config.save_pretrained(tmp_path)
        restored = Step3p5Config.from_pretrained(tmp_path)
        assert restored.hidden_size == 16 and restored.vocab_size == 32
        assert restored.sliding_window == sliding_window and restored.use_cache == use_cache
        assert list(restored.moe_layers_enum) == [1]
        assert restored.layer_types == ['full_attention', 'sliding_attention']
        assert restored.bos_token_id == 3

    @pytest.mark.parametrize("label, options, expected", test_config["test_glm_indexer_config"])
    def test_glm_indexer_config(self, label, options, expected):
        """Description: explicit indexer patterns override schedules and architecture dimensions remain consistent."""
        from mindspeed_llm.fsdp2.models.glm52.configuration_glm_moe_dsa import GlmMoeDsaConfig

        config = GlmMoeDsaConfig(
            num_hidden_layers=4, first_k_dense_replace=1, qk_nope_head_dim=8, qk_rope_head_dim=4, **options
        )
        assert config.indexer_types == expected
        assert config.mlp_layer_types == ['dense', 'sparse', 'sparse', 'sparse']
        assert config.layer_types == ['deepseek_sparse_attention'] * 4
        assert config.head_dim == 4 and config.qk_head_dim == 12
