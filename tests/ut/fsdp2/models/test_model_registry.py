# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""The registry's version switch must not mix incompatible model families."""

from pathlib import Path

import pytest

from tests.test_tools.utils import create_testconfig


@pytest.fixture(autouse=True)
def deterministic_seed():
    """Do not leak RNG changes into other CI tests."""
    import torch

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


class TestModelRegistry:
    """Validate model registry behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, version, expected", test_config["test_registry"])
    def test_registry(self, label, isolated_module, version, expected):
        """Description: validate the exact registry keys on both sides of the Transformers version boundary."""
        entries = [
            ('ling_mini', 'ling_mini.modeling_bailing_moe_v2', 'LingMiniForCausalLM'),
            ('deepseek_v4', 'deepseek_v4.modeling_deepseek_v4', 'DeepseekV4ForCausalLM'),
            ('gpt_oss', 'gpt_oss.modeling_gpt_oss', 'GptOssForCausalLM'),
            ('step35', 'step35.modeling_step3p5', 'Step3p5ForCausalLM'),
            ('qwen3', 'qwen3.qwen3', 'Qwen3ForCausalLM'),
            ('qwen3_moe', 'qwen3.qwen3_moe', 'Qwen3MoEForCausalLM'),
            ('qwen3_next', 'qwen3_next.qwen3_next', 'Qwen3NextForCausalLM'),
            ('mamba3', 'mamba3.modeling_mamba3', 'Mamba3ForCausalLM'),
            ('minimax_m27', 'minimax_m27.modeling_minimax_m2', 'MiniMaxM2ForCausalLM'),
            ('longcat_flash_ngram', 'longcat_flash.modeling_longcat_flash', 'LongcatFlashNgramForCausalLM'),
            ('glm52', 'glm52.modeling_glm_moe_dsa', 'GlmMoeDsaForCausalLM'),
        ]
        classes = {key: type(name, (), {}) for key, _, name in entries}
        dependencies = {f'mindspeed_llm.fsdp2.models.{path}': {name: classes[key]} for key, path, name in entries}
        dependencies['transformers'] = {'__version__': version}
        registry = isolated_module('model_registry.py', dependencies).ModelRegistry
        assert set(registry._REGISTRY) == set(expected)
        for key in expected:
            assert registry.get_model_class(key) is classes[key]
        assert registry.get_model_class('not-a-model') is None
