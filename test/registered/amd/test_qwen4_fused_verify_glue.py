"""Qwen4's fused launches around a target verify against the launches they replace."""

import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.environ import envs
from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_backend
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.managers.schedule_batch import _gather_mamba_track_indices
from sglang.srt.mem_cache.ple_state_pool import NGramPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import qwen4_exp
from sglang.srt.utils import is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")

EOS, T, HISTORY, POOL = 17, 4, 2, 30
SWITCH = envs.SGLANG_OPT_QWEN4_FUSED_VERIFY_GLUE


class _AtenLaunches(TorchDispatchMode):
    FREE = ("view", "slice", "select", "split", "expand", "empty", "detach", "alias")

    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func.overloadpacket.__name__
        is_view = any(
            r.alias_info and not r.alias_info.is_write for r in func._schema.returns
        )
        if not is_view and not name.startswith(self.FREE):
            self.names.append(name)
        return func(*args, **(kwargs or {}))


def _ngram_embedding():
    self = SimpleNamespace(
        enable_ple_fusion=True,
        ngram_size=HISTORY + 1,
        eos_token_id=EOS,
        layer_multipliers=torch.tensor([3**30 + 2, 5**19, 7**15], device="cuda"),
        ngram_heads_vocab_sizes=torch.arange(1009, 1025, device="cuda"),
    )
    sizes = self.ngram_heads_vocab_sizes
    self.ngram_heads_offsets = sizes.cumsum(0) - sizes
    cls = qwen4_exp.Qwen4ExpNGramEmbedding
    self._hash_contexts = types.MethodType(cls._hash_contexts, self)
    self.compute_ngram_ids = types.MethodType(cls.compute_ngram_ids, self)
    return self


@unittest.skipUnless(
    is_hip() and torch.cuda.is_available() and is_gfx1250_supported(), "gfx1250 only"
)
class TestQwen4FusedVerifyGlue(CustomTestCase):
    def _verify(self, fused, slots, loc, ids):
        """The PLE batch, its N-gram ids and the per-token histories of one verify."""
        ngram = NGramPool(
            size=POOL,
            context_len=HISTORY,
            eos_token_id=EOS,
            device="cuda",
            spec_state_size=POOL,
            speculative_num_draft_tokens=T,
        )
        context = torch.arange(ngram.context.numel()).reshape_as(ngram.context)
        ngram.context.copy_(context % 23)
        ngram.intermediate_context.fill_(-99)
        router = SimpleNamespace(part_view=lambda _: ngram, wait_for_part=lambda _: None)
        backend = SimpleNamespace(
            forward_state_slots=lambda *_: SimpleNamespace(working=slots)
        )
        fb = ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=slots.shape[0],
            input_ids=ids,
            req_pool_indices=torch.arange(slots.shape[0], device="cuda"),
            seq_lens=torch.full(slots.shape, 9, device="cuda"),
            seq_lens_sum=9 * slots.shape[0],
            out_cache_loc=loc,
            spec_info=SimpleNamespace(draft_token_num=T, topk=1),
        )
        embedding = _ngram_embedding()
        pools = SimpleNamespace(layer_router=router)
        with (
            SWITCH.override(fused),
            patch.object(
                qwen4_exp, "get_req_to_token_pool", return_value=SimpleNamespace()
            ),
            patch.object(qwen4_exp, "get_token_to_kv_pool", return_value=pools),
            patch.object(qwen4_exp, "get_attn_backend", return_value=backend),
            _AtenLaunches() as launches,
        ):
            batch = qwen4_exp._prepare_ple_batch(
                fb.input_ids,
                fb,
                ngram_size=HISTORY + 1,
                ngram_eos_token_id=EOS,
                ngram_embedding=embedding,
            )
            ngram_ids = embedding.compute_ngram_ids(batch)
            qwen4_exp._commit_ple_batch(batch, fb)
        return batch, ngram_ids, ngram.intermediate_context, launches.names

    def test_verify_prologue(self):
        g = torch.Generator().manual_seed(0)
        for rows, padding in ((1, 0), (1, 1), (5, 0), (9, 1), (19, 1), (26, 2)):
            for padding_slot in (0, -1, 3):
                n = rows + padding
                slots = torch.randint(1, POOL + 1, (n,), generator=g, dtype=torch.int32)
                loc = torch.randint(1, 1000, (n * T,), generator=g)
                ids = torch.randint(0, 40, (n * T,), generator=g)
                ids[torch.randint(0, n * T, (n,), generator=g)] = EOS
                loc[: T - 1] = 0  # one written token keeps a row valid
                if padding:
                    slots[-padding:] = padding_slot
                    loc[-padding * T :] = 0
                args = [x.cuda() for x in (slots, loc, ids)]
                with self.subTest(rows=rows, padding=padding, slot=padding_slot):
                    old, old_ids, old_steps, old_ops = self._verify(False, *args)
                    new, new_ids, new_steps, new_ops = self._verify(True, *args)
                    self.assertIsNotNone(new.ngram_ids)
                    self.assertIsNone(old.ngram_ids)
                    self.assertTrue(torch.equal(new_ids, old_ids))
                    self.assertTrue(torch.equal(new_steps, old_steps))
                    for name in old.__struct_fields__:
                        a, b = getattr(new, name), getattr(old, name)
                        if name in ("ngram_ids", "ngram_context"):
                            continue
                        if isinstance(b, torch.Tensor):
                            self.assertEqual(a.dtype, b.dtype, name)
                            self.assertTrue(a.is_contiguous(), name)
                            self.assertTrue(torch.equal(a, b), name)
                        else:
                            self.assertEqual(a, b, name)
                    self.assertEqual(new_ops, [])
                    self.assertGreater(len(old_ops), 15)

    def test_rows_with_lengths_keep_the_general_path(self):
        ids = torch.arange(1, 9, device="cuda")
        fb = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            extend_seq_lens=torch.tensor([4, 2], device="cuda"),
            spec_info=SimpleNamespace(draft_token_num=T),
            out_cache_loc=ids,
        )
        with SWITCH.override(True):
            batch = qwen4_exp._fused_verify_ple_batch(
                ids,
                fb,
                mode=ForwardMode.TARGET_VERIFY,
                physical_tokens=8,
                ngram_size=HISTORY + 1,
                ngram_eos_token_id=EOS,
                ngram_embedding=_ngram_embedding(),
            )
        self.assertIsNone(batch)

    def test_scaled_lookup(self):
        g = torch.Generator().manual_seed(1)
        raw = torch.randint(0, 255, (4096, 160), generator=g, dtype=torch.uint8)
        raw[(raw & 0x7F) == 0x7F] = 0
        for weight in (
            raw.view(torch.float8_e4m3fn),
            torch.randn(4096, 160, generator=g).to(torch.bfloat16),
        ):
            table = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
            torch.nn.Module.__init__(table)
            table.tp_size, table.output_dtype = 1, torch.bfloat16
            table.num_embeddings = 4096
            table.weight = torch.nn.Parameter(weight.cuda(), requires_grad=False)
            scale = torch.tensor([0.000199], dtype=torch.bfloat16)
            table.weight_scale = scale.cuda()
            layer = SimpleNamespace(ngram_embedding=table)
            lookup = qwen4_exp.Qwen4ExpNGramEmbedding._fused_lookup
            for tokens in (1, 20, 24, 36, 100):
                ids = torch.randint(0, 4096, (tokens, 16), generator=g)
                with SWITCH.override(True):
                    got = lookup(layer, ids.cuda())
                # The product of two BF16 values is exact in fp32.
                want = (weight[ids].float() * scale.float()).to(torch.bfloat16)
                self.assertTrue(torch.equal(got.cpu(), want))
                with SWITCH.override(False):
                    self.assertIsNone(lookup(layer, ids.cuda()))

    def test_widen_streams(self):
        layer = SimpleNamespace(hc_count=4, hidden_size=2560)
        widen = qwen4_exp.Qwen4ExpLinearDecoderLayer._widen_streams
        for rows in (1, 24, 38, 1024):
            x = torch.randn(rows, 2560).to(torch.bfloat16).cuda()
            with SWITCH.override(False):
                want = widen(layer, x)
            with SWITCH.override(True), _AtenLaunches() as launches:
                got = widen(layer, x)
            self.assertTrue(torch.equal(got, want))
            self.assertEqual(launches.names, [])

    def test_track_slots(self):
        mapping = torch.randint(0, 99, (50, 2), device="cuda")
        for rows in (1, 7, 64, 65, 200):
            req = torch.randint(0, 50, (rows,), device="cuda")
            position = torch.randint(-1, 2, (rows,), device="cuda")
            with SWITCH.override(False):
                want = _gather_mamba_track_indices(mapping, req, position)
            with SWITCH.override(True), _AtenLaunches() as launches:
                got = _gather_mamba_track_indices(mapping, req, position)
            self.assertEqual(got.dtype, want.dtype)
            self.assertTrue(torch.equal(got, want))
            self.assertEqual(launches.names, [])


class TestKVStoreAhead(CustomTestCase):
    def test_stores_once_unless_the_attention_fuses_the_store(self):
        calls = []
        store = lambda layer, loc, k, v: calls.append((loc, k.shape, v.shape))
        backend = SimpleNamespace(
            _fused_kv_pool_eligible=True,
            kv_layers=SimpleNamespace(layer=lambda _: SimpleNamespace(store=store)),
        )
        layer = SimpleNamespace(
            layer_id=3, tp_k_head_num=4, tp_v_head_num=4, qk_head_dim=8, v_head_dim=8
        )
        fb = SimpleNamespace(out_cache_loc="loc", attn_cp_metadata=None)
        k = torch.zeros(6, 32)
        ahead = qsa_backend.QwenSparseAttnBackend.store_kv_ahead
        with patch.object(
            qsa_backend, "_resolve_trtllm_sparse_decode", return_value=None
        ):
            self.assertTrue(ahead(backend, layer, k, k, fb))
        self.assertEqual(calls, [("loc", (6, 4, 8), (6, 4, 8))])
        with patch.object(
            qsa_backend, "_resolve_trtllm_sparse_decode", return_value=print
        ):
            self.assertFalse(ahead(backend, layer, k, k, fb))
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
