"""Qwen4's fused launches around a target verify against the launches they replace."""

import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.kernels.ops.embeddings.qwen4_ngram import (
    fused_qwen4_ple_verify_prologue,
    fused_scaled_embed,
    repeat_columns,
)
from sglang.kernels.ops.mamba.track_slots import fused_mamba_track_slots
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

EOS, T, HISTORY, POOL = 17, 4, 2, 60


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


def _track_slots(mapping, rows, positions):
    slots = mapping[rows, positions.clamp(min=0)]
    return torch.where(positions >= 0, slots, 0)


@unittest.skipUnless(
    is_hip() and torch.cuda.is_available() and is_gfx1250_supported(), "gfx1250 only"
)
class TestQwen4FusedVerifyGlue(CustomTestCase):
    def _verify(self, fused, slots, loc, ids, T=T):
        """The PLE batch, its N-gram ids and the per-token histories of one verify; without
        ``fused`` by the launches of the general path."""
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
        router = SimpleNamespace(
            part_view=lambda _: ngram, wait_for_part=lambda _: None
        )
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
                ngram_embedding=embedding if fused else None,
            )
            ngram_ids = embedding.compute_ngram_ids(batch)
            qwen4_exp._commit_ple_batch(batch, fb)
        return batch, ngram_ids, ngram.intermediate_context, launches.names

    def test_verify_prologue(self):
        g = torch.Generator().manual_seed(0)
        cases = [(r, p, T) for r, p in ((1, 0), (1, 1), (5, 0), (9, 1), (19, 1))]
        cases += [(26, 2, T), (30, 0, T), (47, 1, T), (6, 1, 1), (6, 1, 3), (6, 1, 5)]
        for rows, padding, steps in cases:
            for padding_slot in (0, -1, 3):
                n = rows + padding
                slots = torch.randint(1, POOL + 1, (n,), generator=g, dtype=torch.int32)
                loc = torch.randint(1, 1000, (n * steps,), generator=g)
                ids = torch.randint(0, 40, (n * steps,), generator=g)
                ids[torch.randint(0, n * steps, (n,), generator=g)] = EOS
                loc[: steps - 1] = 0  # one written token keeps a row valid
                if padding:
                    slots[-padding:] = padding_slot
                    loc[-padding * steps :] = 0
                args = [x.cuda() for x in (slots, loc, ids)]
                with self.subTest(
                    rows=rows, padding=padding, tokens=steps, slot=padding_slot
                ):
                    old, old_ids, old_steps, old_ops = self._verify(
                        False, *args, T=steps
                    )
                    new, new_ids, new_steps, new_ops = self._verify(
                        True, *args, T=steps
                    )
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
                on_gpu = ids.cuda()
                with _AtenLaunches() as launches:
                    got = lookup(layer, on_gpu)
                # The product of two BF16 values is exact in fp32.
                want = (weight[ids].float() * scale.float()).to(torch.bfloat16)
                self.assertTrue(torch.equal(got.cpu(), want))
                self.assertEqual(launches.names, [])
            # A sharded table takes the general path.
            table.tp_size = 2
            self.assertIsNone(lookup(layer, on_gpu))

    def test_widen_streams(self):
        layer = SimpleNamespace(hc_count=4, hidden_size=2560)
        widen = qwen4_exp.Qwen4ExpLinearDecoderLayer._widen_streams
        for rows in (1, 24, 38, 1024):
            x = torch.randn(rows, 2560).to(torch.bfloat16).cuda()
            with _AtenLaunches() as launches:
                got = widen(layer, x)
            self.assertTrue(torch.equal(got, torch.cat([x] * 4, dim=-1)))
            self.assertEqual(launches.names, [])
        for x in (
            torch.randn(1025, 2560, device="cuda").to(torch.bfloat16),
            torch.randn(24, 2560, device="cuda"),
        ):
            with _AtenLaunches() as launches:
                got = widen(layer, x)
            self.assertTrue(torch.equal(got, torch.cat([x] * 4, dim=-1)))
            self.assertEqual(launches.names, ["cat"])

    def test_track_slots(self):
        mapping = torch.randint(0, 99, (50, 2), device="cuda")
        for rows in (1, 7, 64, 65, 200):
            req = torch.randint(0, 50, (rows,), device="cuda")
            position = torch.randint(-1, 2, (rows,), device="cuda")
            want = _track_slots(mapping, req, position)
            with _AtenLaunches() as launches:
                got = _gather_mamba_track_indices(mapping, req, position)
            self.assertEqual(got.dtype, want.dtype)
            self.assertTrue(torch.equal(got, want))
            self.assertEqual(launches.names, [])

    def test_graph_replay(self):
        # The model's order in one captured graph, replayed with fewer requests than rows.
        g = torch.Generator().manual_seed(3)
        cuda = lambda *x, **kw: torch.zeros(*x, device="cuda", **kw)
        embedding, rows = _ngram_embedding(), 10
        weight = torch.randn(17000, 160, generator=g).to(torch.bfloat16)
        scale = torch.tensor([0.0123], dtype=torch.bfloat16)
        table, table_scale = weight.cuda(), scale.cuda()
        context = (torch.arange((POOL + 1) * HISTORY) % 23).view(-1, HISTORY).cuda()
        histories = cuda(POOL + 1, T, HISTORY, dtype=torch.long)
        slots = cuda(rows, dtype=torch.int32)
        loc, ids = cuda(rows * T, dtype=torch.long), cuda(rows * T, dtype=torch.long)
        hidden = cuda(rows * T, 2560, dtype=torch.bfloat16)
        mapping = torch.randint(0, 99, (50, 2), device="cuda")
        req, position = cuda(rows, dtype=torch.long), cuda(rows, dtype=torch.long)

        def step():
            prologue = fused_qwen4_ple_verify_prologue(
                ids,
                loc,
                slots,
                T,
                context,
                histories,
                embedding.layer_multipliers,
                embedding.ngram_heads_vocab_sizes,
                embedding.ngram_heads_offsets,
                EOS,
            )
            return (
                prologue,
                fused_scaled_embed(prologue.ngram_ids, table, table_scale),
                repeat_columns(hidden, 4),
                fused_mamba_track_slots(mapping, req, position),
            )

        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prologue, embedded, streams, tracked = step()
        for requests in (rows, rows - 1, 1):
            with self.subTest(requests=requests):
                new = [
                    torch.randint(1, POOL + 1, (rows,), generator=g, dtype=torch.int32),
                    torch.randint(1, 1000, (rows * T,), generator=g),
                    torch.randint(0, 40, (rows * T,), generator=g),
                ]
                new[0][requests:] = 0
                new[1][requests * T :] = 0
                for buffer, value in zip((slots, loc, ids), new):
                    buffer.copy_(value)
                histories.fill_(-99)
                hidden.normal_()
                req.random_(0, 50)
                position.random_(-1, 2)
                graph.replay()
                want, want_ids, want_histories, _ = self._verify(
                    False, *(x.cuda() for x in new)
                )
                for name in prologue._fields:
                    if name != "ngram_ids":
                        got = getattr(prologue, name)
                        self.assertTrue(torch.equal(got, getattr(want, name)), name)
                self.assertTrue(torch.equal(prologue.ngram_ids, want_ids))
                self.assertTrue(
                    torch.equal(histories[:rows], want_histories[:rows]), "histories"
                )
                product = weight[want_ids.cpu()].float() * scale.float()
                self.assertTrue(torch.equal(embedded.cpu(), product.to(torch.bfloat16)))
                self.assertTrue(torch.equal(streams, torch.cat([hidden] * 4, dim=-1)))
                want = _track_slots(mapping, req, position)
                self.assertTrue(torch.equal(tracked, want))


if __name__ == "__main__":
    unittest.main()
