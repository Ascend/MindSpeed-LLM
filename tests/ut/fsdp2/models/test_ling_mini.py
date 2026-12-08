# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Ling-Mini tiny decoder, routing, cache and training regression tests."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from mindspeed_llm.fsdp2.models.ling_mini.configuration_bailing_moe_v2 import (
    BailingMoeV2Config,
)
from tests.test_tools.utils import create_testconfig


@pytest.fixture(name="ling")
def ling_fixture(isolated_module, monkeypatch):
    from transformers import modeling_attn_mask_utils

    # Some Transformers builds pass a warning category to logging.warning_once.
    # Normalize only that external API misuse; keep warnings and formatting active.
    mask_logger = modeling_attn_mask_utils.logger
    warning_once = mask_logger.warning_once

    def log_mask_warning(message, *args, **kwargs):
        if len(args) == 1 and args[0] is FutureWarning:
            args = ()
        return warning_once(message, *args, **kwargs)

    monkeypatch.setattr(mask_logger, "warning_once", log_mask_warning)
    patches = SimpleNamespace(register_patch=Mock(), apply_patches=Mock())
    module = isolated_module(
        "ling_mini/modeling_bailing_moe_v2.py",
        {"mindspeed.patch_utils": {"MindSpeedPatchesManager": patches}},
    )
    monkeypatch.setattr(module, "_get_fsdp2_args", lambda: SimpleNamespace(moe_grouped_gemm=False))
    return module


def tiny_config(**kwargs):
    options = dict(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        pad_token_id=0,
        eos_token_id=2,
        num_experts=4,
        num_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        moe_intermediate_size=8,
        first_k_dense_replace=1,
        max_position_embeddings=32,
        use_cache=False,
    )
    options.update(kwargs)
    config = BailingMoeV2Config(**options)
    config._attn_implementation = "eager"
    return config


@pytest.fixture(autouse=True)
def deterministic_seed():
    """Do not leak RNG changes into other CI tests."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1728)
        yield


@pytest.fixture(name="isolated_module")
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
        path = root / "mindspeed_llm" / "fsdp2" / "models" / relative_path
        package = "mindspeed_llm.fsdp2.models"
        if "/" in relative_path:
            package += "." + relative_path.rsplit("/", 1)[0].replace("/", ".")
        spec = importlib.util.spec_from_file_location(package + "._coverage_" + path.stem, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        return module

    return load


class TestLingMini:
    """Exercise the real small model, without pretrained weights or external data."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, attention, cache, mtp, training", test_config["test_decoder"])
    def test_decoder(self, label, ling, attention, cache, mtp, training):
        config = tiny_config(num_nextn_predict_layers=mtp, mtp_loss_scaling_factor=0.1)
        config._attn_implementation = attention
        model = ling.BailingMoeV2ForCausalLM(config).train(training)
        tokens = torch.tensor([[1, 3, 4, 5], [1, 5, 6, 7]])
        output = model(
            tokens,
            labels=tokens if training else None,
            use_cache=cache,
            output_hidden_states=True,
            output_attentions=attention == "eager",
            output_router_logits=True,
        )
        assert output.logits.shape == (2, 4, 16) and torch.isfinite(output.logits).all()
        if training:
            assert torch.isfinite(output.loss)
            output.loss.backward()
            assert torch.isfinite(model.lm_head.weight.grad).all()
        if cache:
            following = torch.tensor([[8], [9]])
            continued = model(following, past_key_values=output.past_key_values, use_cache=True)
            full = model(torch.cat((tokens, following), 1), use_cache=False)
            torch.testing.assert_close(continued.logits[:, -1], full.logits[:, -1], atol=1e-5, rtol=1e-4)
        assert len(output.hidden_states) >= config.num_hidden_layers

    def test_config_roundtrip(self, tmp_path):
        config = tiny_config(head_dim=None)
        assert config.head_dim == 4
        config.save_pretrained(tmp_path)
        restored = BailingMoeV2Config.from_pretrained(tmp_path)
        assert restored.hidden_size == config.hidden_size
        assert restored.head_dim == config.head_dim
        assert restored.moe_intermediate_size == config.moe_intermediate_size
        assert restored.num_experts == 4 and restored.num_key_value_heads == 2

    def test_training_wrapper(self, ling):
        """The FSDP wrapper preserves logits, selected positions and language loss."""
        config = tiny_config()
        model = ling.LingMiniForCausalLM._from_config(config)
        tokens = torch.tensor([[1, 3, 4, 5]])
        output = model(tokens, labels=tokens)
        reference = torch.nn.functional.cross_entropy(output.logits[:, :-1].reshape(-1, 16), tokens[:, 1:].reshape(-1))
        torch.testing.assert_close(output.loss, reference)
        output.loss.backward()
        assert torch.isfinite(model.lm_head.weight.grad).all()
        torch.testing.assert_close(model(tokens, logits_to_keep=2).logits, output.logits[:, -2:])
        torch.testing.assert_close(
            model(tokens, logits_to_keep=torch.tensor([0, 2])).logits,
            output.logits[:, [0, 2]],
        )
        config.use_fused_rmsnorm = True
        config.use_fused_rotary_pos_emb = True
        ling.LingMiniForCausalLM.register_patches(config)
        assert ling.pm.register_patch.call_count == 3
        ling.pm.apply_patches.assert_called_once()

    def test_embedding_interface(self, ling):
        """Embedding inputs and tuple outputs agree with token inputs."""
        model = ling.BailingMoeV2ForCausalLM(tiny_config()).eval()
        tokens = torch.tensor([[1, 3, 4]])
        embedding = model.get_input_embeddings()
        model.set_input_embeddings(embedding)
        head = model.get_output_embeddings()
        model.set_output_embeddings(head)
        decoder = model.get_decoder()
        model.set_decoder(decoder)
        expected = model(tokens).logits
        torch.testing.assert_close(model(inputs_embeds=embedding(tokens)).logits, expected)
        torch.testing.assert_close(model(tokens, return_dict=False)[0], expected)
        with pytest.raises(ValueError):
            decoder(input_ids=tokens, inputs_embeds=embedding(tokens))
        with pytest.raises(ValueError):
            decoder()

    def test_padding_masks(self, ling):
        """Unpadding offsets and additive masks retain exactly the visible tokens."""
        mask = torch.tensor([[0, 1, 1], [1, 1, 1]])
        indices, offsets, maximum = ling._get_unpad_data(mask)
        torch.testing.assert_close(indices, torch.tensor([1, 2, 3, 4, 5]))
        torch.testing.assert_close(offsets, torch.tensor([0, 2, 5], dtype=torch.int32))
        assert maximum == 3
        with pytest.warns(UserWarning, match="deprecated"):
            expanded = ling._expand_mask(mask, torch.float32, tgt_len=2)
        assert expanded.shape == (2, 1, 2, 3)
        assert (expanded[0, :, :, 0] == torch.finfo(torch.float32).min).all()
        assert (expanded[1] == 0).all()
        with pytest.warns(UserWarning, match="deprecated"):
            causal = ling._make_causal_mask((1, 3), torch.float32, torch.device("cpu"), 2)
        torch.testing.assert_close(causal[0, 0] == 0, torch.arange(5)[None, :] <= torch.arange(3)[:, None] + 2)

    def test_attention_mask_warning(self, ling, caplog, monkeypatch):
        """Dependency warning categories must not break CI's live log formatting."""
        from transformers import modeling_attn_mask_utils

        assert ling.AttentionMaskConverter is modeling_attn_mask_utils.AttentionMaskConverter
        logger = modeling_attn_mask_utils.logger
        monkeypatch.setattr(logger, "handlers", [*logger.handlers, caplog.handler])
        with caplog.at_level("WARNING", logger=logger.name):
            logger.warning_once("Ling-Mini mask API deprecation regression", FutureWarning)
            logger.warning_once("Ling-Mini mask formatting regression: %s", "preserved")
        assert "Ling-Mini mask API deprecation regression" in caplog.text
        assert "Ling-Mini mask formatting regression: preserved" in caplog.text
