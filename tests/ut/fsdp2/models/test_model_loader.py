# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Exercise real CPU/meta parameters and checkpoint I/O, without model downloads."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from mindspeed_llm.fsdp2.models import model_loader as loader
from tests.test_tools.utils import create_testconfig


class TinyModel(nn.Module):
    def __init__(self, tied=False):
        super().__init__()
        self.embed = nn.Embedding(3, 2)
        self.head = nn.Linear(2, 3, bias=False)
        self.register_buffer('offset', torch.tensor([7.0]))
        self.config = SimpleNamespace(tie_word_embeddings=tied)
        self._is_hf_initialized = True

    def forward(self, input_ids):
        return self.head(self.embed(input_ids)) + self.offset

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head

    def _init_weights(self, module):
        if hasattr(module, 'weight'):
            nn.init.constant_(module.weight, 0.25)

    def init_weights(self):
        self.apply(self._init_weights)


@pytest.fixture(autouse=True)
def deterministic_seed():
    """Do not leak RNG changes into other CI tests."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1728)
        yield


class TestModelLoader:
    """Validate model loader behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, raises", test_config["test_empty_weights_restores_registration"])
    def test_empty_weights_restores_registration(self, label, raises):
        """Description: meta construction preserves frozen/None parameters and restores global hooks on errors."""
        original = nn.Module.register_parameter
        try:
            with loader.init_empty_weights():
                module = nn.Linear(2, 3, bias=False)
                module.register_parameter('frozen', nn.Parameter(torch.ones(2), requires_grad=False))
                module.register_parameter('already_meta', nn.Parameter(torch.empty(2, device='meta')))
                assert module.weight.is_meta and module.frozen.is_meta
                assert not module.frozen.requires_grad
                assert module.bias is None
                if raises:
                    raise RuntimeError('construction failed')
        except RuntimeError as exc:
            assert raises and str(exc) == 'construction failed'
        assert nn.Module.register_parameter is original
        assert nn.Linear(2, 2).weight.device.type == 'cpu'

    def test_recursive_flags_and_lookup(self):
        """Description: reset only existing HF flags and resolve nested leaf names."""
        model = TinyModel()
        model.embed._is_hf_initialized = True
        loader.reset_hf_initialized_flag(model)
        assert model._is_hf_initialized is False
        assert model.embed._is_hf_initialized is False
        assert not hasattr(model.head, '_is_hf_initialized')
        assert loader._find_submodule(model, 'embed.weight') == (model.embed, 'weight')
        assert loader._find_submodule(model, 'offset') == (model, 'offset')
        with pytest.raises(AttributeError):
            loader._find_submodule(model, 'missing.weight')

    @pytest.mark.parametrize("label, files, index, expected", test_config["test_weight_file_priority"])
    def test_weight_file_priority(self, label, tmp_path, files, index, expected):
        """Description: prefer indexed/single safe weights, then sorted shards, bin, pt."""
        for name in files:
            (tmp_path / name).touch()
        if index:
            (tmp_path / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': index}), encoding='utf-8')
        if expected:
            paths = loader.WeightLoader._get_state_dict_files(str(tmp_path))
            assert paths == [str(tmp_path / name) for name in expected]
        else:
            with pytest.raises(FileNotFoundError, match='No weight files'):
                loader.WeightLoader._get_state_dict_files(str(tmp_path))

    @pytest.mark.parametrize("label, extension, tied", test_config["test_checkpoint_round_trip"])
    def test_checkpoint_round_trip(self, label, tmp_path, extension, tied):
        """Description: load real checkpoint tensors, restore buffers, initialize missing weights and tie embeddings."""
        state = {
            'embed.weight': torch.arange(6).reshape(3, 2).float(),
            'offset': torch.tensor([11.0]),
            'unused.weight': torch.ones(1),
        }
        path = tmp_path / ('model' + extension)
        if extension == '.safetensors':
            save_file(state, str(path))
        else:
            torch.save(state, path)
        actual = dict(loader.WeightLoader._iterate_state_dict(str(path)))
        assert actual.keys() == state.keys()
        for name, value in state.items():
            torch.testing.assert_close(actual[name], value)
        model = TinyModel(tied=tied)
        loader.WeightLoader.load(model, str(tmp_path), device='cpu')
        torch.testing.assert_close(model.embed.weight, state['embed.weight'])
        torch.testing.assert_close(model.offset, state['offset'])
        if tied:
            assert model.head.weight is model.embed.weight
        else:
            torch.testing.assert_close(model.head.weight, torch.full((3, 2), 0.25))

    def test_random_initialization(self):
        """Description: materialize meta weights on CPU and run model initialization in float32."""
        with loader.init_empty_weights():
            model = TinyModel()
        loader.WeightLoader.load(model, None, device='cpu')
        assert model._is_hf_initialized is False
        for parameter in model.parameters():
            assert parameter.device.type == 'cpu' and parameter.dtype == torch.float32
            torch.testing.assert_close(parameter, torch.full_like(parameter, 0.25))
        # Modules without an HF initialization method are supported too.
        loader.WeightLoader._init_random(nn.Linear(2, 2, device='meta'), 'cpu')

    @pytest.mark.parametrize("label, names, target, expected", test_config["test_parameter_match"])
    def test_parameter_match(self, label, names, target, expected):
        """Description: match exact names before suffixes and return None for unknown weights."""
        assert loader.WeightLoader._find_model_param(set(names), target) == expected

    def test_dispatch_parameter_cast(self):
        """Description: preserve parameter identity while copying and converting a checkpoint tensor."""
        model = TinyModel().double()
        parameter = model.embed.weight
        loader.WeightLoader._dispatch_parameter(model, 'embed.weight', torch.arange(6).reshape(3, 2).float())
        assert model.embed.weight is parameter
        torch.testing.assert_close(parameter, torch.arange(6).reshape(3, 2).double())
        with pytest.raises(RuntimeError):
            loader.WeightLoader._dispatch_parameter(model, 'embed.weight', torch.ones(4, 4))

    @pytest.mark.parametrize("label, device, scratch, explicit, private", test_config["test_model_creation"])
    def test_model_creation(self, label, monkeypatch, device, scratch, explicit, private):
        """Description: CPU/meta loader dispatch uses the intended HF factory and weight path."""
        args = SimpleNamespace(model_name_or_path='offline-model', train_from_scratch=scratch, trust_remote_code=True)
        config = SimpleNamespace()
        calls = []

        def build(*args, **kwargs):
            calls.append((args, kwargs))
            return TinyModel()

        auto = SimpleNamespace(from_config=Mock(side_effect=build), from_pretrained=Mock(side_effect=build))
        monkeypatch.setattr(loader, 'AutoModelForCausalLM', auto)
        custom = type(
            'CustomModel',
            (),
            {'from_pretrained': staticmethod(build), '_from_config' if private else 'from_config': staticmethod(build)},
        )
        model, path = loader.ModelLoader(args, init_device=device, hf_config=config).create_model(
            custom if explicit else None
        )
        assert model.embed.weight.is_meta == (device == 'meta')
        assert path == ('offline-model' if device == 'meta' and not scratch else None)
        assert len(calls) == 1
        if device == 'cpu' and (explicit or not scratch):
            assert calls[0][0] == ('offline-model',)
            assert calls[0][1]['device_map'] == 'cpu'
        else:
            assert calls[0][0] == (config,)
        if not explicit:
            assert calls[0][1]['trust_remote_code'] is True

    @pytest.mark.parametrize("label, cp_size", test_config["test_load_config"])
    def test_load_config(self, label, monkeypatch, cp_size):
        """Description: CP configuration selects eager attention and caches the returned config."""
        monkeypatch.setattr(loader, 'get_args', lambda: SimpleNamespace(cp_size=cp_size))
        config = object()
        fetch = Mock(return_value=config)
        monkeypatch.setattr(loader.AutoConfig, 'from_pretrained', fetch)
        instance = loader.ModelLoader(SimpleNamespace(model_name_or_path='local'))
        instance._create_on_cpu = Mock(return_value=('model', None))
        assert instance.create_model() == ('model', None)
        instance.create_model()
        fetch.assert_called_once_with(
            'local', trust_remote_code=False, attn_implementation='eager' if cp_size > 1 else None
        )
        assert instance.hf_config is config

    def test_postprocess_best_effort(self, monkeypatch):
        """Description: one failed restoration does not prevent other missing parameters from initializing."""
        model = TinyModel(tied=True)
        dispatch = Mock(side_effect=RuntimeError('buffer unavailable'))
        init = Mock(side_effect=RuntimeError('parameter unavailable'))
        monkeypatch.setattr(loader.WeightLoader, '_dispatch_buffer', dispatch)
        monkeypatch.setattr(loader.WeightLoader, '_init_parameter', init)
        loader.WeightLoader._post_process(model, {'offset': torch.ones(1)}, {'embed.weight'}, None)
        dispatch.assert_called_once()
        init.assert_called_once_with(model, 'embed.weight')
        assert model.head.weight is model.embed.weight
        monkeypatch.undo()
        loader.WeightLoader._init_parameter(nn.Linear(2, 2), 'weight')

    def test_converted_checkpoint(self, monkeypatch, tmp_path):
        """Description: group converted tensors by target and dispatch converted values into real parameters."""
        state = {
            'first': torch.arange(4).reshape(2, 2).float(),
            'second': torch.tensor([[4.0, 5.0]]),
            'renamed_buffer': torch.tensor([13.0]),
        }
        torch.save(state, tmp_path / 'weights.bin')
        converter = object()
        adapter = SimpleNamespace(
            has_conversions=True,
            rename_key=lambda name: ('offset', None) if name == 'renamed_buffer' else ('embed.weight', name),
            match_converter=lambda _: converter,
        )
        monkeypatch.setattr(loader, 'WeightConvAdapter', Mock(return_value=adapter))
        tasks_seen = []

        def dispatch(tasks, callback):
            tasks_seen.extend(tasks)
            for conv, name, tensors, keys in tasks:
                assert conv is converter
                assert keys == {'first': ['first'], 'second': ['second']}
                callback(name, torch.cat(tensors['first'] + tensors['second']))

        monkeypatch.setattr(loader, 'parallel_dispatch_converted', dispatch)
        monkeypatch.setattr(loader.torch.distributed, 'is_initialized', lambda: True)
        barrier = Mock()
        monkeypatch.setattr(loader.torch.distributed, 'barrier', barrier)
        model = TinyModel()
        loader.WeightLoader.load(model, str(tmp_path), 'cpu', SimpleNamespace(model_type='test'))
        assert len(tasks_seen) == 1
        torch.testing.assert_close(model.embed.weight, torch.arange(6).reshape(3, 2).float())
        torch.testing.assert_close(model.offset, torch.tensor([13.0]))
        barrier.assert_called_once_with()

    def test_default_device(self, monkeypatch):
        """Description: omitted device is resolved through the accelerator API."""
        monkeypatch.setattr(loader.torch.accelerator, 'current_accelerator', lambda: torch.device('cpu'))
        model = TinyModel()
        loader.WeightLoader.load(model, None)
        torch.testing.assert_close(model.embed.weight, torch.full((3, 2), 0.25))

    def test_missing_embedding_api(self):
        """Description: a model without embedding accessors can still restore ordinary buffers."""
        model = nn.Linear(2, 2)
        model.config = SimpleNamespace(tie_word_embeddings=True)
        model.register_buffer('offset', torch.zeros(1))
        loader.WeightLoader._post_process(model, {'offset': torch.ones(1)}, set(), None)
        torch.testing.assert_close(model.offset, torch.ones(1))
