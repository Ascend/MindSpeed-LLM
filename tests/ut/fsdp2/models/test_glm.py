# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""GLM sparse attention and index selection on small real tensors."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from mindspeed_llm.fsdp2.models.glm52.configuration_glm_moe_dsa import GlmMoeDsaConfig
from tests.test_tools.utils import create_testconfig


@pytest.fixture(name='glm')
def glm_fixture(isolated_module, monkeypatch):
    module = isolated_module(
        'glm52/modeling_glm_moe_dsa.py',
        {
            'mindspeed.core.fusions.grouped_matmul': {'Ops': SimpleNamespace()},
            'mindspeed.ops.npu_moe_token_permute': {
                'npu_moe_token_permute': Mock(side_effect=AssertionError('unexpected fused path'))
            },
            'mindspeed.ops.npu_moe_token_unpermute': {
                'npu_moe_token_unpermute': Mock(side_effect=AssertionError('unexpected fused path'))
            },
        },
    )
    monkeypatch.setattr(
        module,
        'get_args',
        lambda: SimpleNamespace(
            use_fused_rmsnorm=False,
            use_fused_rotary_pos_emb=False,
            moe_grouped_gemm=False,
            use_sparse_flash_attn=False,
            use_fused_lightning_indexer_loss=False,
            use_fused_lightning_indexer=False,
            fix_router=False,
            ep_dispatcher='alltoall',
        ),
    )
    return module


def config(**kwargs):
    return GlmMoeDsaConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        moe_intermediate_size=8,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=4,
        kv_lora_rank=4,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=4,
        index_n_heads=2,
        index_head_dim=8,
        index_topk=2,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        first_k_dense_replace=1,
        max_position_embeddings=32,
        **kwargs,
    )


@pytest.fixture(autouse=True)
def deterministic_seed():
    """Do not leak RNG changes into other CI tests."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1728)
        yield


@pytest.fixture(name='isolated_module')
def isolated_module_fixture(monkeypatch):
    """Load an unchanged source module under a private name with scoped external dependencies.

    Tests exercise the actual file (including imports), never extracted/copied functions.
    Dependency replacements are restored on teardown and the private module is not cached.
    """
    import importlib.util
    import sys
    import types

    root = Path(__file__).resolve().parents[4]

    def load(relative_path, dependencies=None):
        for name, attributes in (dependencies or {}).items():
            replacement = types.ModuleType(name)
            replacement.__dict__.update(attributes)
            monkeypatch.setitem(sys.modules, name, replacement)
        path = root / 'mindspeed_llm' / 'fsdp2' / 'models' / relative_path
        package = 'mindspeed_llm.fsdp2.models'
        if '/' in relative_path:
            package += '.' + relative_path.rsplit('/', 1)[0].replace('/', '.')
        spec = importlib.util.spec_from_file_location(package + '._coverage_' + path.stem, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        return module

    return load


class TestGlm:
    """Validate glm behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, shared, labels", test_config["test_glm_forward"])
    def test_glm_forward(self, label, glm, shared, labels):
        """Description: full/shared sparse attention and real routed experts produce finite loss and gradients."""
        cfg = config(indexer_types=['full', 'shared' if shared else 'full'])
        cfg._attn_implementation = 'eager'
        model = glm.GlmMoeDsaForCausalLM(cfg)
        tokens = torch.tensor([[1, 2, 3, 4]])
        output = model(input_ids=tokens, labels=tokens if labels else None, use_cache=False)
        assert output.logits.shape == (1, 4, 16) and torch.isfinite(output.logits).all()
        loss = output.loss if labels else output.logits.square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        assert torch.isfinite(model.lm_head.weight.grad).all()

    @pytest.mark.parametrize("label, mask", test_config["test_glm_indexer"])
    def test_glm_indexer(self, label, glm, mask):
        """Description: eager top-k matches independent per-head dot products with a causal mask."""
        indexer = glm.GlmMoeDsaIndexer(config(), 0)
        q, k, weights = torch.randn(1, 4, 2, 8), torch.randn(1, 4, 1, 8), torch.rand(1, 4, 2)
        causal = torch.triu(torch.full((1, 4, 4), -torch.inf), diagonal=1)
        actual, scores = indexer._eager_topk(q, k, weights, causal if mask else None, torch.arange(4)[None])
        reference = torch.zeros(1, 4, 4)
        for token in range(4):
            for key in range(4):
                reference[0, token, key] = sum(
                    weights[0, token, head] * torch.relu(torch.dot(q[0, token, head], k[0, key, 0]))
                    for head in range(2)
                )
        expected_scores, expected_indices = (reference + causal).topk(2, dim=-1)
        torch.testing.assert_close(scores, expected_scores)
        torch.testing.assert_close(actual.long(), expected_indices)

    def test_cache_compatibility(self, glm):
        """Legacy and modern cache signatures preserve KV data; indexer state appends by layer."""
        key = torch.randn(1, 2, 4)
        value = key + 1

        class LegacyCache:
            def update(self, k, v, index):
                assert index == 1
                return k, v

        class PositionalCache:
            def update(self, k, v, index, metadata, /):
                assert index == 1 and metadata == {"position": 2}
                return k, v

        class BrokenCache:
            def update(self, *args, **kwargs):
                raise TypeError("invalid tensor dtype")

        for cache in [None, LegacyCache(), PositionalCache()]:
            result = glm._update_kv_cache(cache, key, value, 1, {"position": 2})
            torch.testing.assert_close(result[0], key)
            torch.testing.assert_close(result[1], value)
        with pytest.raises(TypeError, match="invalid tensor dtype"):
            glm._update_kv_cache(BrokenCache(), key, value, 1, {})
        cache = LegacyCache()
        torch.testing.assert_close(glm._update_indexer_cache(cache, key, 0), key)
        torch.testing.assert_close(glm._update_indexer_cache(cache, value, 0), torch.cat((key, value), 1))
        torch.testing.assert_close(glm._update_indexer_cache(cache, key, 1), key)
        custom = SimpleNamespace(update_indexer=lambda k, index: k + index)
        torch.testing.assert_close(glm._update_indexer_cache(custom, key, 2), key + 2)

    def test_expert_partition(self, glm, monkeypatch):
        """EP grouped projections equal independently evaluated expert MLPs."""

        def grouped(hidden, weights, sizes, trans_b):
            assert not trans_b
            return torch.cat([part @ weight for part, weight in zip(hidden.split(sizes.tolist()), weights)])

        monkeypatch.setattr(glm.Ops, "gmm", grouped, raising=False)
        experts = glm.GlmMoeDsaNaiveMoe(config())
        for parameter in experts.parameters():
            torch.nn.init.normal_(parameter, std=0.1)
        x = torch.randn(5, 8, requires_grad=True)
        sizes = [2, 0, 1, 2]
        expected = []
        for index, part in enumerate(x.split(sizes)):
            gate, up = torch.nn.functional.linear(part, experts.gate_up_proj[index]).chunk(2, -1)
            expected.append(torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, experts.down_proj[index]))
        reference = torch.cat(expected)
        for counts in [sizes, torch.tensor(sizes)]:
            actual = experts.ep_forward(x, counts)
            torch.testing.assert_close(actual, reference)
        actual.sum().backward()
        assert torch.isfinite(x.grad).all()

    def test_rotary_buffer_recovery(self, glm):
        """Invalid materialized frequencies are restored before attention uses them."""
        rotary = glm.GlmMoeDsaRotaryEmbedding(config())
        x, positions = torch.randn(1, 3, 8), torch.arange(3).unsqueeze(0)
        expected = rotary(x, positions)
        rotary.inv_freq.fill_(float("nan"))
        actual = rotary(x, positions)
        for got, reference in zip(actual, expected):
            torch.testing.assert_close(got, reference)
