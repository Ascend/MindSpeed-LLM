# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""DeepSeek-V4 compression and routing, using its actual supported HF configuration."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.test_tools.utils import create_testconfig


@pytest.fixture(name="deepseek")
def deepseek_fixture(isolated_module, monkeypatch):
    pytest.importorskip(
        "transformers.models.deepseek_v4.configuration_deepseek_v4",
        reason="DeepSeek-V4 requires Transformers >= 5.8.1",
    )
    unavailable = Mock(side_effect=AssertionError("unexpected accelerator/distributed path"))
    module = isolated_module(
        "deepseek_v4/modeling_deepseek_v4.py",
        {
            "fsdp_turbo.distributed.expert_parallel.utils": {"fixed_router_for_debug": unavailable},
            "fsdp_turbo.ops.grouped_matmul": {"grouped_matmul": unavailable},
            "mindspeed_llm.fsdp2.distributed.parallel_state": {"ParallelState": unavailable},
            "mindspeed_llm.fsdp2.ops.npu_mhc": {
                "npu_mhc_pre_sinkhorn": unavailable,
                "npu_mhc_post": unavailable,
            },
        },
    )
    monkeypatch.setattr(
        module,
        "get_args",
        lambda: SimpleNamespace(
            use_fused_rmsnorm=False,
            use_ascend_mhc=False,
            use_triton_swiglu_limit=False,
            fix_router=False,
            moe_grouped_gemm=False,
            use_fused_lightning_indexer=False,
        ),
    )
    return module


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


class TestDeepseekV4:
    """Validate deepseek v4 behavior and regression cases."""

    test_config = create_testconfig(Path(__file__).with_suffix(".json"))

    @pytest.mark.parametrize("label, length", test_config["test_stride_and_prefix"])
    def test_stride_and_prefix(self, label, deepseek, length):
        """Description: normalize singleton-batch strides and discard only an incomplete compression window."""
        full = torch.randn(1, 12, 4)
        tensor = full[:, :length]
        actual = deepseek._normalize_strides(tensor)
        torch.testing.assert_close(actual, tensor)
        assert actual.stride() == (length * 4, 4, 1)
        key, gate = deepseek._compression_prefix(actual, actual + 1, 2)
        torch.testing.assert_close(key, tensor[:, : length // 2 * 2])
        torch.testing.assert_close(gate, key + 1)
        assert deepseek._normalize_strides(full[0]) is not None

    @pytest.mark.parametrize("label, previous", test_config["test_chunk_compression"])
    def test_chunk_compression(self, label, deepseek, previous):
        """Description: per-window weighted compression equals an independent concatenation and softmax reference."""
        key, gate = torch.randn(1, 4, 6), torch.randn(1, 4, 6)
        bias = torch.randn(2, 6)
        old_key = torch.randn(1, 2, 3) if previous else None
        old_gate = torch.randn(1, 2, 3) if previous else None
        result = deepseek._chunked_compress(key, gate, bias, 3, torch.nn.Identity(), old_key, old_gate, torch.float32)
        references = []
        for window in range(2):
            current = slice(window * 2, window * 2 + 2)
            keys, gates = [key[:, current, 3:]], [gate[:, current, 3:] + bias[:, 3:]]
            if window:
                keys.insert(0, key[:, :2, :3])
                gates.insert(0, gate[:, :2, :3] + bias[:, :3])
            elif previous:
                keys.insert(0, old_key)
                gates.insert(0, old_gate + bias[:, :3])
            references.append((torch.cat(keys, 1) * torch.cat(gates, 1).softmax(1)).sum(1))
        torch.testing.assert_close(result, torch.stack(references, 1))

    @pytest.mark.parametrize("label, groups", test_config["test_grouped_projection"])
    def test_grouped_projection(self, label, deepseek, groups):
        """Description: grouped projection equals independent linear blocks and preserves input gradients."""
        layer = deepseek.DeepseekV4GroupedLinear(4, groups * 3, groups)
        x = torch.randn(2, groups, 4, requires_grad=True)
        result = layer(x)
        # Native torch binding is callable; Pylint cannot infer this extension.
        # pylint: disable=not-callable
        expected = torch.stack(
            [torch.nn.functional.linear(x[:, i], layer.weight[i * 3 : (i + 1) * 3]) for i in range(groups)],
            1,
        )
        # pylint: enable=not-callable
        torch.testing.assert_close(result, expected)
        result.square().sum().backward()
        assert torch.isfinite(x.grad).all()

    @pytest.mark.parametrize("label, hashed", test_config["test_router"])
    def test_router(self, label, deepseek, hashed):
        """Description: routing bias affects selection only; hash routing respects token-to-expert tables."""
        config = SimpleNamespace(
            num_experts_per_tok=2,
            num_local_experts=4,
            hidden_size=3,
            scoring_func='sigmoid',
            routed_scaling_factor=2.0,
            vocab_size=8,
        )
        router = (deepseek.DeepseekV4HashRouter if hashed else deepseek.DeepseekV4TopKRouter)(config)
        torch.nn.init.normal_(router.weight, std=0.2)
        x = torch.randn(1, 3, 3)
        tokens = torch.tensor([[1, 2, 3]])
        if hashed:
            router.tid2eid.copy_(torch.tensor([[0, 2]]).expand(8, 2))
            logits, weights, indices = router(x, tokens)
            expected_indices = router.tid2eid[tokens.flatten()]
        else:
            router.e_score_correction_bias.copy_(torch.tensor([0.0, 1.0, 0.0, 1.0]))
            logits, weights, indices = router(x)
            expected_indices = (logits.sigmoid() + router.e_score_correction_bias).topk(2, sorted=False).indices
        torch.testing.assert_close(indices, expected_indices)
        scores = torch.nn.functional.linear(x.reshape(-1, 3), router.weight).sigmoid().gather(1, indices)  # pylint: disable=not-callable
        torch.testing.assert_close(weights, scores / scores.sum(-1, keepdim=True) * 2)
        weights.square().sum().backward()
        assert torch.isfinite(router.weight.grad).all()

    @pytest.mark.parametrize("label, attention, router, cache", test_config["test_decoder"])
    def test_decoder(self, label, deepseek, attention, router, cache):
        """Tiny real decoders exercise attention compression, hyperconnections and MoE."""
        config = deepseek.DeepseekV4Config(
            vocab_size=16,
            hidden_size=16,
            moe_intermediate_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            q_lora_rank=8,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            layer_types=[attention],
            mlp_layer_types=[router],
            compress_rates={
                "compressed_sparse_attention": 2,
                "heavily_compressed_attention": 2,
            },
            hc_mult=2,
            hc_sinkhorn_iters=3,
            sliding_window=4,
            o_groups=2,
            o_lora_rank=4,
            index_n_heads=2,
            index_head_dim=8,
            index_topk=2,
            num_nextn_predict_layers=0,
            max_position_embeddings=32,
            partial_rotary_factor=0.5,
            rope_parameters={
                "main": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.5,
                },
                "compress": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.5,
                },
            },
        )
        config._attn_implementation = "eager"
        model = deepseek.DeepseekV4Model(config).eval()
        tokens = torch.tensor([[1, 3, 4, 5, 6, 7]])
        output = model(tokens, use_cache=cache)
        assert output.last_hidden_state.shape == (1, 6, 16)
        assert torch.isfinite(output.last_hidden_state).all()
        output.last_hidden_state.square().mean().backward()
        assert torch.isfinite(model.embed_tokens.weight.grad).all()
        if cache:
            continued = model(
                torch.tensor([[8]]),
                past_key_values=output.past_key_values,
                use_cache=True,
            )
            full = model(torch.cat((tokens, torch.tensor([[8]])), 1), use_cache=False)
            torch.testing.assert_close(
                continued.last_hidden_state[:, -1],
                full.last_hidden_state[:, -1],
                atol=1e-4,
                rtol=1e-4,
            )

        language = deepseek.DeepseekV4ForCausalLM(config).eval()
        prediction = language(tokens, output_router_logits=True)
        assert prediction.logits.shape == (1, 6, 16)
        assert torch.isfinite(prediction.aux_loss)
        trained = language(tokens, labels=tokens, output_router_logits=True)
        assert trained.logits is None and torch.isfinite(trained.loss)
        trained.loss.backward()
        assert torch.isfinite(language.lm_head.weight.grad).all()
        selected = language(tokens, logits_to_keep=2)
        torch.testing.assert_close(selected.logits, prediction.logits[:, -2:])
        context = language(
            tokens,
            loss_ctx=lambda h, w, b: torch.nn.functional.linear(h, w, b).square().mean(),
        )
        torch.testing.assert_close(context.loss, prediction.logits.square().mean())
        if attention == "compressed_sparse_attention":
            compressor = model.layers[0].self_attn.compressor
            hidden = torch.randn(1, 6, config.hidden_size, requires_grad=True)
            residual = torch.randn(1, 6, config.q_lora_rank)
            positions = torch.arange(6).unsqueeze(0)
            full = compressor(hidden, residual, positions, None, 0)
            prefix = compressor.forward_cp_prefix(hidden, hidden[:, -2:], residual[:, -2:], positions[:, -2:], None, 0)
            torch.testing.assert_close(prefix[0], full[0])
            torch.testing.assert_close(prefix[1], full[1][:, :, -2:])
            torch.testing.assert_close(prefix[2], full[2][:, -2:])
            torch.testing.assert_close(prefix[3], full[3][:, -2:])
            expected_grad = torch.autograd.grad(full[0].sum(), hidden, retain_graph=True)[0]
            actual_grad = torch.autograd.grad(prefix[0].sum(), hidden)[0]
            torch.testing.assert_close(actual_grad, expected_grad)

    def test_lazy_package_exports(self, monkeypatch):
        """The package exposes model symbols lazily without loading a checkpoint."""
        import importlib
        import sys

        pytest.importorskip("transformers.models.deepseek_v4.configuration_deepseek_v4")
        name = "mindspeed_llm.fsdp2.models.deepseek_v4"
        monkeypatch.delitem(sys.modules, name, raising=False)
        package = importlib.import_module(name)
        assert "DeepseekV4Model" in dir(package)
        assert "DeepseekV4ForCausalLM" in dir(package)
