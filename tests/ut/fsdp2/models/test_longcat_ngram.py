# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Longcat n-gram embedding hashes, EOS boundaries and incremental cache behavior."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from tests.test_tools.utils import create_testconfig


@pytest.fixture(name='longcat')
def longcat_fixture(isolated_module):
    return isolated_module(
        'longcat_flash/modeling_longcat_flash.py',
        {
            'mindspeed.core.fusions.grouped_matmul': {'Ops': SimpleNamespace()},
            'mindspeed.patch_utils': {'MindSpeedPatchesManager': Mock()},
        },
    )


@pytest.fixture(name='embedding')
def embedding_fixture(longcat):
    config = SimpleNamespace(
        ngram_vocab_size_ratio=2,
        vocab_size=16,
        emb_split_num=2,
        emb_neighbor_num=3,
        hidden_size=8,
        pad_token_id=0,
        eos_token_id=2,
    )
    return longcat.NgramEmbedding(config, nn.Embedding(16, 8))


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


class TestLongcatNgram:
    """Validate longcat ngram behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, tokens, shift, expected", test_config["test_eos_shift"])
    def test_eos_shift(self, label, embedding, tokens, shift, expected):
        """Description: predecessor IDs never cross an EOS boundary, including short segments."""
        actual = embedding._shift_right_ignore_eos(torch.tensor([tokens]), shift)
        torch.testing.assert_close(actual, torch.tensor([expected]))

    @pytest.mark.parametrize("label, tokens", test_config["test_ngram_reference"])
    def test_ngram_reference(self, label, embedding, tokens):
        """Description: polynomial hashes match independent per-token segment arithmetic and retain gradients."""
        token_tensor = torch.tensor([tokens])
        actual = embedding(token_tensor)
        expected = embedding.word_embeddings(token_tensor).clone()
        for position, token in enumerate(tokens):
            segment_start = max([i + 1 for i, value in enumerate(tokens[:position]) if value == 2] or [0])
            for ngram in [2, 3]:
                for split in range(2):
                    index = (ngram - 2) * 2 + split
                    modulus = 32 + index * 2 + 1
                    value = token
                    for distance in range(1, ngram):
                        previous = tokens[position - distance] if position - distance >= segment_start else 0
                        value += previous * (16**distance)
                    vector = embedding.embedders[index](torch.tensor(value % modulus))
                    expected[0, position] += embedding.post_projs[index](vector)
        expected /= 5
        torch.testing.assert_close(actual, expected)
        actual.square().sum().backward()
        assert all(parameter.grad is not None for parameter in embedding.parameters())
        cached = embedding._precompute_vocab_mods()
        assert embedding._precompute_vocab_mods() is cached

    def test_incremental_embedding(self, embedding, longcat):
        """Description: decoding with bounded n-gram history matches a full-sequence embedding pass."""
        tokens = torch.tensor([[3, 4, 5, 2, 6, 7]])
        full = embedding(tokens)
        cache = longcat.NgramCache(embedding.config)
        outputs = []
        for index in range(tokens.shape[1]):
            current = tokens[:, index : index + 1]
            outputs.append(embedding(current, cache.ngram_context))
            cache.update_ngram_context(current)
            assert cache.ngram_context.shape[-1] <= 2
        torch.testing.assert_close(torch.cat(outputs, 1), full)

    def test_cache_reorder(self, longcat):
        """Description: beam reorder duplicates and permutes history consistently without aliasing input tokens."""
        cache = longcat.NgramCache(SimpleNamespace(emb_neighbor_num=3))
        assert cache.reorder_cache(torch.tensor([0])) is cache
        source = torch.tensor([[1, 2, 3], [4, 5, 6]])
        cache.update_ngram_context(source)
        source.fill_(0)
        cache.reorder_cache(torch.tensor([1, 0, 1]))
        torch.testing.assert_close(cache.ngram_context, torch.tensor([[5, 6], [2, 3], [5, 6]]))

    def test_routed_and_identity_experts(self, longcat, monkeypatch):
        """MoE sums routed MLP and identity contributions using unnormalized router weights."""
        config = SimpleNamespace(
            hidden_size=4,
            expert_ffn_hidden_size=6,
            n_routed_experts=2,
            zero_expert_num=1,
            hidden_act="silu",
            moe_topk=2,
            routed_scaling_factor=1.5,
        )
        monkeypatch.setattr(longcat, "get_args", lambda: SimpleNamespace(moe_grouped_gemm=False))
        model = longcat.LongcatFlashMoE(config)
        for parameter in model.parameters():
            torch.nn.init.normal_(parameter, std=0.2)
        model.router.e_score_correction_bias.copy_(torch.tensor([0.0, 0.0, 1.0]))
        x = torch.randn(2, 3, 4, requires_grad=True)
        actual = model(x)
        flat = x.reshape(-1, 4)
        probs = torch.nn.functional.linear(flat, model.router.classifier.weight).softmax(-1)
        indices = (probs + model.router.e_score_correction_bias).topk(2, sorted=False).indices
        weights = probs.gather(1, indices) * 1.5
        expected = torch.zeros_like(flat)
        for token in range(6):
            for slot in range(2):
                expert = int(indices[token, slot])
                if expert == 2:
                    result = flat[token]
                else:
                    gate, up = (flat[token] @ model.experts.gate_up_proj[expert]).chunk(2)
                    result = (torch.nn.functional.silu(gate) * up) @ model.experts.down_proj[expert]
                expected[token] += weights[token, slot] * result
        torch.testing.assert_close(actual, expected.reshape_as(x))
        actual.square().sum().backward()
        assert torch.isfinite(x.grad).all()
        empty = model.experts(flat, torch.empty(6, 0, dtype=torch.long), torch.empty(6, 0))
        torch.testing.assert_close(empty, torch.zeros_like(flat))
        config.n_routed_experts = 0
        identity = longcat.LongcatFlashGroupedGemmExperts(config)
        torch.testing.assert_close(
            identity(flat, torch.zeros(6, 2, dtype=torch.long), weights),
            flat * weights.sum(-1, keepdim=True),
        )
        assert identity._view_experts_weight() == (None, None)

    def test_decoder_ngram_cache(self, longcat):
        """A complete tiny N-gram decoder produces the same final logits with cached decoding."""
        from transformers.models.longcat_flash.configuration_longcat_flash import (
            LongcatFlashConfig,
        )

        config = LongcatFlashConfig(
            vocab_size=16,
            hidden_size=16,
            num_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            q_lora_rank=8,
            kv_lora_rank=8,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=4,
            head_dim=4,
            ffn_hidden_size=24,
            expert_ffn_hidden_size=8,
            n_routed_experts=2,
            zero_expert_num=1,
            moe_topk=2,
            max_position_embeddings=32,
            ngram_vocab_size_ratio=2,
            emb_split_num=2,
            emb_neighbor_num=3,
            pad_token_id=0,
            eos_token_id=2,
        )
        config._attn_implementation = "eager"
        model = longcat.LongcatFlashNgramForCausalLM(config).eval()
        tokens = torch.tensor([[1, 3, 4, 5]])
        output = model(tokens, use_cache=True)
        assert output.logits.shape == (1, 4, 16)
        continued = model(torch.tensor([[6]]), past_key_values=output.past_key_values, use_cache=True)
        full = model(torch.tensor([[1, 3, 4, 5, 6]]), use_cache=False)
        torch.testing.assert_close(continued.logits[:, -1], full.logits[:, -1], rtol=1e-4, atol=1e-5)
        with pytest.raises(ValueError):
            model.model()
        with pytest.raises(ValueError):
            model.model(tokens, inputs_embeds=model.model.embed_tokens(tokens))
        assert torch.isfinite(model.model(inputs_embeds=model.model.ngram_embeddings(tokens)).last_hidden_state).all()
        generated = model.generate(tokens, max_new_tokens=2, do_sample=False)
        assert generated.shape[1] > tokens.shape[1]
        model._install_ngram_embedding_early_post_backward()
        model.register_patches(config)
        longcat.pm.apply_patches.assert_called_once()
