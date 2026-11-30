import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from mindspeed_llm.core.transformer.custom_dot_product_attention import CustomDotProductAttentionImpl
from mindspeed_llm.tasks.models.transformer.dsa_indexer import (
    fused_lightning_indexer,
    fused_sparse_lightning_indexer_kl_loss,
)


class TestFusedLightningIndexerLayouts(unittest.TestCase):
    @patch('torch_npu.npu_lightning_indexer')
    def test_tnd_packs_batch_into_rows(self, mock_indexer):
        """TND with tail padding: 16 rows packed, only the first 12 are valid tokens."""
        input_q = torch.randn(16, 1, 2, 8)
        input_k = torch.randn(16, 1, 2, 8)
        input_weights = torch.randn(16, 1, 2)  # [s, b, n1]
        # three samples of 4/5/3 tokens, rows 12-15 are tail padding
        input_cu_seqlens = torch.tensor([0, 4, 9, 12], dtype=torch.int64)
        operator_topk_indices = torch.zeros(16, 1, 4, dtype=torch.int32)
        operator_topk_score = torch.zeros(16, 1, 4)
        mock_indexer.return_value = (operator_topk_indices, operator_topk_score)

        output_topk_indices, output_topk_score = fused_lightning_indexer(
            input_q, input_k, input_weights, 4, input_cu_seqlens, input_cu_seqlens, layout_query='TND'
        )

        # operator returns [T, N2, topk] for TND; N2 stays as dim 1.
        # padding rows are kept in the output, consumers skip them via cu_seqlens.
        self.assertEqual(output_topk_indices.shape, (16, 1, 4))
        self.assertEqual(output_topk_score.shape, (16, 1, 4))


class TestFusedSparseLightningIndexerKlLossLayouts(unittest.TestCase):
    def _inputs(self):
        input_query = torch.randn(16, 1, 2, 8)
        input_key = input_query.clone()
        input_query_index = torch.randn(16, 1, 2, 8)
        input_key_index = input_query_index.clone()
        input_weights = torch.randn(16, 1, 2)  # [s, b, n_index]
        input_topk_indices = torch.randn(16, 4)
        input_softmax_max = torch.randn(16, 1, 2)
        input_softmax_sum = input_softmax_max.clone()
        return (
            input_query,
            input_key,
            input_query_index,
            input_key_index,
            input_weights,
            input_topk_indices,
            input_softmax_max,
            input_softmax_sum,
        )

    @patch('mindspeed_llm.tasks.models.transformer.dsa_indexer.LILossTrain')
    def test_tnd_layout_int32_and_token_norm(self, mock_li):
        """TND with tail padding: 16 rows packed, 12 valid tokens and 4 padding rows."""
        operator_loss = torch.tensor(32.0)
        mock_li.apply.return_value = operator_loss
        # three samples of 4/5/3 tokens, rows 12-15 are tail padding
        input_cu_seqlens = torch.tensor([0, 4, 9, 12], dtype=torch.int64)

        output_loss = fused_sparse_lightning_indexer_kl_loss(
            *self._inputs(), 1.0, actual_seq_qlen=input_cu_seqlens, actual_seq_klen=input_cu_seqlens, layout='TND'
        )

        self.assertEqual(output_loss.item(), 2.0)  # 32 / 16 rows, padding included


class TestSparseFlashAttentionPacking(unittest.TestCase):
    """SFA (npu_sparse_flash_attention) layout handling for packed SFT."""

    MODULE = 'mindspeed_llm.core.transformer.custom_dot_product_attention'

    @staticmethod
    def _args():
        return SimpleNamespace(
            use_sparse_flash_attn=True,
            context_parallel_size=1,
            shape_order='TND',
            mla_fa_divide_qk=False,
            mtp_num_layers=0,
            sliding_window=None,
            sparse_mode=3,
        )

    @staticmethod
    def _attention():
        return SimpleNamespace(
            hidden_size_per_attention_head=8,
            num_attention_heads_per_partition=2,
            num_query_groups_per_partition=1,
            alibi=None,
            attention_mask=None,
            scale=0.125,
            attention_dropout=None,
        )

    def test_tnd_packed_layout_and_tail_zeroing(self):
        """TND: packed q/k/v/rope, transposed indices, tail padding rows zeroed."""
        s, b, h, d, rope, topk, valid_rows = 16, 1, 2, 8, 4, 2, 12
        attn = self._attention()
        input_q = torch.randn(s, b, h, d)
        input_k = torch.randn(s, b, 1, d)
        input_v = torch.randn(s, b, 1, d)
        input_q_rope = torch.randn(s, b, h, rope)
        input_k_rope = torch.randn(s, b, 1, rope)
        input_attention_mask = torch.ones(s, s).bool()
        input_topk_indices = torch.zeros(topk, s * b, dtype=torch.int64)  # (topk, tokens)
        # three samples of 4/5/3 tokens, rows 12-15 are tail padding
        input_cu_seqlens = torch.tensor([0, 4, 9, valid_rows], dtype=torch.int64)
        input_packed_seq_params = SimpleNamespace(cu_seqlens_q=input_cu_seqlens, cu_seqlens_kv=input_cu_seqlens)
        operator_attn_output = torch.ones(s * b, h, d)
        operator_attn_output[valid_rows:] = 999.0  # garbage rows in padding area

        with (
            patch(f'{self.MODULE}.get_args', return_value=self._args()),
            patch(f'{self.MODULE}.get_actual_seq_len_list', return_value=None),
            patch('torch_npu.npu_sparse_flash_attention', return_value=(operator_attn_output, None, None), create=True),
        ):
            output_attn, output_softmax_max, output_softmax_sum = CustomDotProductAttentionImpl.forward(
                attn,
                [input_q, input_q_rope],
                [input_k, input_k_rope],
                input_v,
                input_attention_mask,
                topk_indices=input_topk_indices,
                packed_seq_params=input_packed_seq_params,
                return_softmax=True,
            )

        self.assertIsNone(output_softmax_max)
        self.assertIsNone(output_softmax_sum)
        # 12 of 16 rows are valid: the 4 tail padding rows are zeroed, then restored to SBH
        self.assertEqual(output_attn.shape, (s, b, h * d))
        self.assertTrue((output_attn[:valid_rows] == 1).all())
        self.assertTrue((output_attn[valid_rows:] == 0).all())


if __name__ == '__main__':
    unittest.main()
