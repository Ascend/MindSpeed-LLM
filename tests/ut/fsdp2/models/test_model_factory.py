# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Factory tests isolate the parallel engine while checking the real factory's control flow."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.test_tools.utils import create_testconfig


@pytest.fixture(name='factory')
def factory_fixture(isolated_module, monkeypatch):
    dependencies = {
        'mindspeed_llm.fsdp2.models.model_registry': {'ModelRegistry': SimpleNamespace(get_model_class=Mock())},
        'mindspeed_llm.fsdp2.distributed.mindspeed_parallel_engine': {'MindSpeedParallelEngine': Mock()},
        'mindspeed_llm.fsdp2.distributed.parallel_engine_config': {
            name: SimpleNamespace
            for name in [
                'ParallelEngineConfig',
                'FSDPPlanConfig',
                'TPPlanConfig',
                'EPPlanConfig',
                'CPPlanConfig',
                'QuantizeConfig',
                'ChunkBatchPlanConfig',
            ]
        },
    }
    module = isolated_module('model_factory.py', dependencies)
    monkeypatch.setattr(module, 'get_args', lambda: SimpleNamespace(fix_router=True))
    return module


@pytest.fixture(name='arguments')
def arguments_fixture():
    model = SimpleNamespace(
        model_name_or_path='offline',
        trust_remote_code=False,
        pack=True,
        quant_recipe_name='recipe',
        quant_format='format',
        quant_block_size=128,
        quant_apply_modules=['a'],
        quant_ignored_modules=['b'],
        quant_converters=['c'],
        enable_fsdp_low_precision_all_gather=True,
        fsdp_low_precision_all_gather_mode='mode',
    )
    parallel = SimpleNamespace(
        tp_size=2,
        fsdp_size=2,
        cp_size=2,
        ep_size=4,
        ep_fsdp_size=2,
        fsdp_modules=['layers', 'embedding'],
        reshard_after_forward=True,
        shard_placement_fn='placement',
        ignored_modules=None,
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        num_to_forward_prefetch=2,
        num_to_backward_prefetch=3,
        hook_modules=['layers'],
        fsdp_implementation='fsdp2',
        tp_colwise=['q'],
        tp_rowwise=['o'],
        ep_modules=['experts'],
        ep_fsdp_modules=['experts'],
        ep_dispatcher='alltoall',
        cp_type='ulysses',
        recompute=True,
        recompute_modules=['attention'],
        chunk_mbs_modules=['layers'],
        chunk_mbs=2,
        chunk_mbs_batch_dim=0,
        chunk_mbs_arg_indexs=[0],
        chunk_mbs_kwarg_names=['hidden'],
        enable_chunk_batch=True,
    )
    return model, parallel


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


class TestModelFactory:
    """Validate model factory behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, outcome", test_config["test_config_class"])
    def test_config_class(self, label, factory, monkeypatch, outcome):
        """Description: build HF configuration names and fall back on unavailable modules/classes."""
        config = type('Qwen3NextConfig', (), {})
        importer = Mock(return_value=SimpleNamespace(Qwen3NextConfig=config))
        if outcome == 'missing_module':
            importer.side_effect = ImportError('missing')
        elif outcome == 'missing_class':
            importer.return_value = SimpleNamespace()
        monkeypatch.setattr(factory.importlib, 'import_module', importer)
        assert factory._get_config_class('qwen3_next') is (config if outcome == 'success' else None)
        importer.assert_called_once_with('transformers.models.qwen3_next.configuration_qwen3_next')

    @pytest.mark.parametrize("label, initialized, recompute, ignored", test_config["test_parallel_plan"])
    def test_parallel_plan(self, label, factory, arguments, monkeypatch, initialized, recompute, ignored):
        """Description: preserve all plan values and derive expert data parallel size from world size."""
        model, parallel = arguments
        if not initialized:
            parallel.ep_size = parallel.ep_fsdp_size = 1
        parallel.recompute = recompute
        parallel.ignored_modules = ignored
        monkeypatch.setattr(factory.dist, 'is_initialized', lambda: initialized)
        monkeypatch.setattr(factory.dist, 'get_world_size', lambda: 32)
        plan = factory.ModelFactory._build_parallel_config(model, parallel, 4)
        assert (plan.data_parallel_size, plan.fully_shard_parallel_size, plan.tensor_parallel_size) == (4, 2, 2)
        assert plan.expert_data_parallel_size == (4 if initialized else 1)
        assert plan.fsdp_plan.ignored_modules == (ignored or [])
        assert plan.fsdp_plan.apply_modules == {
            'layers': {'reshard_after_forward': True, 'shard_placement_fn': 'placement'},
            'embedding': {'reshard_after_forward': True},
        }
        assert plan.fsdp_plan.param_dtype == torch.bfloat16
        assert plan.fsdp_plan.reduce_dtype == torch.float32
        assert plan.tp_plan.colwise_parallel == ['q'] and plan.tp_plan.rowwise_parallel == ['o']
        assert plan.ep_plan.fixed_router is True and plan.ep_plan.dispatcher == 'alltoall'
        assert plan.cp_plan.is_pack is True and plan.cp_plan.context_parallel_type == 'ulysses'
        assert plan.recompute_plan == (['attention'] if recompute else [])
        assert plan.quantization_plan.quant_recipe == 'recipe'
        assert plan.quantization_plan.block_size == 128
        assert plan.chunkbatch_plan.chunk_mbs == 2 and plan.chunkbatch_plan.chunk_arg_indexes == [0]

    @pytest.mark.parametrize("label, meta, model_id, direct_config, cp_size, initialized", test_config["test_create"])
    def test_create(self, label, factory, arguments, monkeypatch, meta, model_id, direct_config, cp_size, initialized):
        """Description: factory selects config, passes loader metadata and moves only CPU-initialized models."""
        model, parallel = arguments
        model.init_model_with_meta_device = meta
        model.model_id = model_id
        parallel.cp_size = cp_size
        monkeypatch.setattr(factory.torch.accelerator, 'is_available', lambda: False)
        monkeypatch.setattr(factory.dist, 'is_initialized', lambda: initialized)
        monkeypatch.setattr(factory.dist, 'get_world_size', lambda: 32)
        initial_config, loaded_config = object(), object()
        fetch = Mock(return_value=initial_config)
        monkeypatch.setattr(
            factory,
            '_get_config_class',
            lambda _: SimpleNamespace(from_pretrained=fetch, __name__='Config') if direct_config else None,
        )
        monkeypatch.setattr(factory.AutoConfig, 'from_pretrained', fetch)
        model_cls = SimpleNamespace(register_patches=Mock())
        factory.ModelRegistry.get_model_class.return_value = model_cls
        raw_model = object()
        instance = SimpleNamespace(create_model=Mock(return_value=(raw_model, 'weights')), hf_config=loaded_config)
        make_loader = Mock(return_value=instance)
        monkeypatch.setattr(factory, 'ModelLoader', make_loader)
        plan = object()
        build = Mock(return_value=plan)
        monkeypatch.setattr(factory.ModelFactory, '_build_parallel_config', build)
        wrapped, moved = Mock(), object()
        wrapped.to.return_value = moved
        factory.MindSpeedParallelEngine.return_value = wrapped
        result = factory.AutoModelFactory.create(model, parallel)
        assert result is (wrapped if meta else moved)
        if meta:
            wrapped.to.assert_not_called()
        else:
            wrapped.to.assert_called_once_with(torch.device('cpu'))
        fetch.assert_called_once_with(
            'offline', trust_remote_code=False, attn_implementation='eager' if cp_size > 1 else None
        )
        make_loader.assert_called_once_with(model, init_device='meta' if meta else 'cpu', hf_config=initial_config)
        instance.create_model.assert_called_once_with(model_cls=model_cls if model_id else None)
        build.assert_called_once_with(model, parallel, (32 if initialized else 1) // (4 * cp_size))
        factory.MindSpeedParallelEngine.assert_called_once_with(
            config=plan,
            model=raw_model,
            init_device='meta' if meta else 'cpu',
            weights_path='weights',
            hf_config=loaded_config,
        )
        if model_id:
            model_cls.register_patches.assert_called_once_with(model)
