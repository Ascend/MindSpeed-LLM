# Copyright (c) 2026, HUAWEI CORPORATION. All rights reserved.
"""RoPE scaling, cache growth, and DeepSeek positional utilities."""

import math
from pathlib import Path

import pytest
import torch

from mindspeed_llm.tasks.models.transformer import hunyuan_rope as rope
from mindspeed_llm.tasks.models.transformer.deepseek4 import deepseek_utils as utils
from tests.test_tools.utils import create_testconfig


test_config = create_testconfig(Path(__file__).with_suffix(".json"))


@pytest.mark.parametrize("kind", test_config["test_hunyuan_scaling_kind"])
@pytest.mark.parametrize("length", test_config["test_hunyuan_scaling_length"])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_hunyuan_scaling_cache_and_dtype(kind, length, dtype):
    """Author: gai0718; Date: 2026-10-27; Description: RoPE formulas/cache; Remarks: CPU."""
    classes = {
        'base': rope.HunYuanRotaryEmbedding,
        'linear': rope.HunYuanLinearScalingRotaryEmbedding,
        'ntk': rope.HunYuanDynamicNTKScalingRotaryEmbedding,
        'alpha': rope.HunYuanDynamicNTKAlphaRotaryEmbedding,
    }
    extra = {'scaling_factor': 2.0} if kind in ['linear', 'ntk'] else {}
    if kind == 'alpha':
        extra = {'scaling_alpha': 2.0}
    module = classes[kind](8, max_position_embeddings=4, **extra)
    old_cache = module.cos_cached
    cosine, sine = module(torch.empty(1, dtype=dtype), seq_len=length)
    base = 10000.0
    if kind == 'ntk' and length > 4:
        base *= (2 * length / 4 - 1) ** (8 / 6)
    if kind == 'alpha':
        base *= 2 ** (8 / 6)
    frequency = 1.0 / base ** (torch.arange(0, 8, 2).float() / 8)
    if kind in ['base', 'linear'] or (kind == 'ntk' and length <= 4):
        frequency = frequency.bfloat16()
    positions = torch.arange(length, dtype=torch.float32 if kind == 'base' else frequency.dtype)
    if kind == 'linear':
        positions /= 2
    phase = torch.outer(positions, frequency)
    phase = torch.cat([phase, phase], -1)
    torch.testing.assert_close(cosine, phase.cos().to(dtype))
    torch.testing.assert_close(sine, phase.sin().to(dtype))
    assert module.max_seq_len_cached == max(4, length)
    assert (module.cos_cached is old_cache) == (length <= 4)
    assert not module.state_dict()
    cached = module.cos_cached
    module(torch.empty(1, dtype=dtype), seq_len=1)
    assert module.cos_cached is cached


@pytest.mark.parametrize(
    'shape,tnd', [((2, 3, 8), False), ((2, 3, 2, 8), False), ((3, 2, 8), True), ((2, 3, 2, 8), True)]
)
def test_deepseek_rotary_matches_real_rotation_and_inverse(shape, tnd):
    """Author: gai0718; Date: 2026-10-27; Description: rotary inverse; Remarks: CPU complex."""
    x = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape) / 100
    angles = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 10
    frequencies = torch.polar(torch.ones_like(angles), angles)
    function = utils.apply_rotary_emb_tnd if tnd else utils.apply_rotary_emb
    actual = function(x, frequencies)
    broadcast = (3, 1, 4) if tnd and len(shape) == 3 else ((1, 3, 4) if len(shape) == 3 else (1, 3, 1, 4))
    cosine, sine = angles.cos().reshape(broadcast), angles.sin().reshape(broadcast)
    expected = torch.empty_like(x)
    expected[..., 0::2] = x[..., 0::2] * cosine - x[..., 1::2] * sine
    expected[..., 1::2] = x[..., 0::2] * sine + x[..., 1::2] * cosine
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(function(actual, frequencies, inverse=True), x)


@pytest.mark.parametrize('zero_based,leading_zero', [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize('return_maxlen', [False, True])
def test_compressed_sequence_lengths(zero_based, leading_zero, return_maxlen):
    """Author: gai0718; Date: 2026-10-27; Description: packed compression lengths; Remarks: CPU."""
    values = [0, 5, 13, 16] if leading_zero else [5, 13, 16]
    actual, maximum = utils.get_cmp_cu_seqlens(torch.tensor(values, dtype=torch.int32), 2, zero_based, return_maxlen)
    expected = [0, 2, 6, 7] if zero_based else [2, 6, 7]
    torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.int32))
    assert maximum == (4 if return_maxlen else None)


@pytest.mark.parametrize(
    'offset,length,segments,q,kv,compressible',
    [
        (0, 3, [(0, 3)], [0, 3], [0, 3], False),
        (3, 6, [(0, 5), (5, 9)], [0, 2, 6], [0, 5, 9], True),
        (20, 2, [], [0], [0], False),
    ],
)
@pytest.mark.parametrize('leading_zero', [False, True])
def test_prefix_kv_rank_boundaries(offset, length, segments, q, kv, compressible, leading_zero):
    """Author: gai0718; Date: 2026-10-27; Description: prefix KV rank cuts; Remarks: CPU."""
    sequence_lengths = torch.tensor([0, 5, 13] if leading_zero else [5, 13], dtype=torch.int32)
    actual_q, actual_kv, actual_segments, actual_flag = utils._compute_prefix_kv_cu_seqlens(
        sequence_lengths, offset, length, 4
    )
    assert actual_q.tolist() == q
    assert actual_kv.tolist() == kv
    assert actual_segments == segments
    assert actual_flag == compressible
    source = torch.arange(26).reshape(13, 2)
    actual = utils._rearrange_prefix_kv(source, segments)
    expected = torch.cat([source[start:end] for start, end in segments]) if segments else source
    torch.testing.assert_close(actual, expected)
    assert utils._rearrange_prefix_kv(source, None) is source


@pytest.mark.parametrize('original_length,factor', [(0, 1.0), (8, 2.0)])
def test_precomputed_frequencies_are_unit_complex(original_length, factor):
    """Author: gai0718; Date: 2026-10-27; Description: frequency scaling; Remarks: CPU."""
    result = utils.precompute_freqs_cis(8, 6, original_length, 10000.0, factor, 32.0, 1.0)
    torch.testing.assert_close(result.abs(), torch.ones(6, 4))
    torch.testing.assert_close(result[0], torch.ones(4, dtype=torch.complex64))
    if original_length == 0:
        angles = torch.outer(torch.arange(6).float(), 10000.0 ** (-torch.arange(0, 8, 2).float() / 8))
        torch.testing.assert_close(result, torch.polar(torch.ones_like(angles), angles))


@pytest.mark.parametrize('dimension', [3, 4, 8])
def test_hadamard_matches_explicit_sign_matrix(dimension):
    """Author: gai0718; Date: 2026-10-27; Description: Hadamard padded transform; Remarks: CPU."""
    x = torch.arange(2 * dimension, dtype=torch.float32).reshape(2, dimension)
    padded = 2 ** math.ceil(math.log2(dimension))
    matrix = torch.tensor(
        [[(-1) ** ((i & j).bit_count()) for j in range(padded)] for i in range(padded)], dtype=x.dtype
    )
    expected = (torch.nn.functional.pad(x, (0, padded - dimension)) @ matrix.T)[:, :dimension]
    torch.testing.assert_close(utils.hadamard_transform_ref(x, scale=0.5), expected * 0.5)
    torch.testing.assert_close(utils.rotate_activation(x), expected / math.sqrt(dimension))
