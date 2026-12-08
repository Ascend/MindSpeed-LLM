# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Tiny randomly initialized Qwen3 models exercise real forward/backward without downloads."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import Qwen3Config

from tests.test_tools.utils import create_testconfig


@pytest.fixture(name='qwen')
def qwen_fixture(isolated_module):
    patches = SimpleNamespace(register_patch=Mock(), apply_patches=Mock())
    module = isolated_module('qwen3/qwen3.py', {'mindspeed.patch_utils': {'MindSpeedPatchesManager': patches}})
    return module, patches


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


class TestQwen3:
    """Validate qwen3 behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, labels, context, keep", test_config["test_forward"])
    def test_forward(self, label, qwen, labels, context, keep):
        """Description: logits selection and both loss APIs preserve finite gradients on a real tiny decoder."""
        module, _ = qwen
        config = Qwen3Config(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            use_cache=False,
        )
        config._attn_implementation = 'eager'
        model = module.Qwen3ForCausalLM(config)
        tokens = torch.tensor([[1, 2, 3, 4]])
        captured = []

        def loss_ctx(hidden, weight, bias):
            captured.append(hidden.shape)
            return torch.nn.functional.linear(hidden, weight, bias).square().mean()  # pylint: disable=not-callable

        selection = torch.tensor(keep) if isinstance(keep, list) else keep
        output = model(
            input_ids=tokens,
            labels=tokens if labels else None,
            loss_ctx=loss_ctx if context else None,
            logits_to_keep=selection,
        )
        length = len(keep) if isinstance(keep, list) else (keep or 4)
        if context:
            assert output.logits is None and captured == [torch.Size([1, length, 8])]
        else:
            assert output.logits.shape == (1, length, 16)
        if context or labels:
            assert output.loss.ndim == 0 and torch.isfinite(output.loss)
            output.loss.backward()
        else:
            assert output.loss is None
            output.logits.square().mean().backward()
        assert torch.isfinite(model.lm_head.weight.grad).all()
        assert torch.isfinite(model.model.embed_tokens.weight.grad).all()

    @pytest.mark.parametrize("label, rmsnorm, rotary", test_config["test_patch_registration"])
    def test_patch_registration(self, label, qwen, rmsnorm, rotary):
        """Description: optional fusion flags register exactly the requested patches."""
        module, patches = qwen
        module.Qwen3ForCausalLM.register_patches(
            SimpleNamespace(use_fused_rmsnorm=rmsnorm, use_fused_rotary_pos_emb=rotary)
        )
        targets = [call.args[0] for call in patches.register_patch.call_args_list]
        assert len(targets) == int(rmsnorm) + int(rotary)
        assert ('transformers.models.qwen3.modeling_qwen3.Qwen3RMSNorm.forward' in targets) == rmsnorm
        assert ('transformers.models.qwen3.modeling_qwen3.apply_rotary_pos_emb' in targets) == rotary
        patches.apply_patches.assert_called_once_with()
