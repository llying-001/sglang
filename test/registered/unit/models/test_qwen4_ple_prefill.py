"""The PLE layout a prefill builds from its host lengths, and the fused PLE kernels an
extend takes, against the device operations they replace."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.mem_cache.ple_state_pool import NGramPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import qwen4_exp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

EOS, NGRAM = 17, 3


class _CountOps(TorchDispatchMode):
    """Counts the operators that would launch on a device (views and allocations not)."""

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


@contextmanager
def _runtime(slots):
    ngram = NGramPool(size=40, context_len=NGRAM - 1, eos_token_id=EOS, device="cpu")
    ngram.context.copy_(torch.arange(ngram.context.numel()).reshape_as(ngram.context))
    router = SimpleNamespace(part_view=lambda _: ngram, wait_for_part=lambda _: None)
    backend = SimpleNamespace(
        forward_state_slots=lambda *_: SimpleNamespace(working=torch.tensor(slots))
    )
    with (
        patch.object(
            qwen4_exp, "get_req_to_token_pool", return_value=SimpleNamespace()
        ),
        patch.object(
            qwen4_exp,
            "get_token_to_kv_pool",
            return_value=SimpleNamespace(layer_router=router),
        ),
        patch.object(qwen4_exp, "get_attn_backend", return_value=backend),
    ):
        yield


def _batch(lengths, *, mode=ForwardMode.EXTEND, host_lengths=None, padding=0):
    n = sum(lengths)
    input_ids = torch.randint(0, 40, (n + padding,))
    return ForwardBatch(
        forward_mode=mode,
        batch_size=len(lengths),
        input_ids=input_ids,
        req_pool_indices=torch.arange(1, len(lengths) + 1),
        seq_lens=torch.tensor(lengths) + 64,
        seq_lens_sum=n + 64 * len(lengths),
        out_cache_loc=torch.arange(1, n + padding + 1),
        extend_seq_lens=torch.tensor(lengths, dtype=torch.int32),
        extend_seq_lens_cpu=list(lengths) if host_lengths is None else host_lengths,
        global_num_token_non_padded_cpu=n,
    )


def _prepare(fb, host_layout):
    return qwen4_exp._prepare_ple_batch(
        fb.input_ids,
        fb,
        ngram_size=NGRAM,
        ngram_eos_token_id=EOS,
        host_layout=host_layout,
    )


class TestQwen4PLEPrefill(CustomTestCase):
    def _assert_same_batch(self, got, want):
        for name in want.__struct_fields__:
            a, b = getattr(got, name), getattr(want, name)
            if isinstance(b, torch.Tensor):
                self.assertEqual(a.dtype, b.dtype, name)
                # The packed convolution kernel takes contiguous tables only.
                self.assertTrue(a.is_contiguous() or name == "valid_tokens", name)
                self.assertTrue(torch.equal(a, b), name)
            else:
                self.assertEqual(a, b, name)

    def test_host_layout_equals_the_device_layout(self):
        for lengths, slots in (
            ([1], [3]),
            ([257], [5]),
            ([4, 4], [3, 9]),
            ([5, 1, 130, 2], [7, 3, 12, 20]),
            # A row without a state slot is padding: nothing of it may be valid.
            ([6], [-1]),
            ([3, 3, 3], [4, 0, 6]),
            ([2, 7, 3], [4, 0, -1]),
        ):
            for mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
                for padding in (0, 9):
                    with (
                        self.subTest(lengths=lengths, slots=slots, mode=mode),
                        _runtime(slots),
                    ):
                        fb = _batch(lengths, mode=mode, padding=padding)
                        with patch.object(
                            qwen4_exp.torch, "searchsorted", side_effect=AssertionError
                        ):
                            got = _prepare(fb, True)
                        self._assert_same_batch(got, _prepare(fb, False))

    def test_lengths_that_do_not_describe_the_batch_use_the_device_layout(self):
        for lengths, host_lengths in (
            ([4, 0, 3], None),  # an empty row
            ([4, 3], [4, 3, 1]),  # rows the batch does not have
            ([4, 3], [4, 4]),  # tokens the batch does not have
            ([4, 3], []),
        ):
            with (
                self.subTest(lengths=lengths, host_lengths=host_lengths),
                _runtime([3, 5, 7][: len(lengths)]),
            ):
                fb = _batch(lengths, host_lengths=host_lengths)
                fb.global_num_token_non_padded_cpu = sum(lengths)
                self.assertIsNone(
                    qwen4_exp._upload_extend_layout(
                        fb, sum(lengths), torch.device("cpu")
                    )
                )
                if host_lengths is None:
                    self._assert_same_batch(_prepare(fb, True), _prepare(fb, False))

    def test_host_layout_launches_less(self):
        for lengths in ([600], [600, 600], [500, 700]):
            with self.subTest(lengths=lengths), _runtime([3, 5][: len(lengths)]):
                fb = _batch(lengths)
                counts = []
                for host_layout in (False, True):
                    with _CountOps() as ops:
                        _prepare(fb, host_layout)
                    counts.append(len(ops.names))
                self.assertLessEqual(counts[1], counts[0] - 12, counts)

    def test_an_extend_hashes_with_the_fused_kernel(self):
        from sglang.kernels.ops.embeddings import qwen4_ngram

        contexts = torch.randint(0, 40, (300, NGRAM))
        embedding = SimpleNamespace(
            enable_ple_fusion=True,
            layer_multipliers=torch.tensor([3, 5, 7]),
            ngram_heads_vocab_sizes=torch.arange(100, 116),
            ngram_heads_offsets=torch.arange(16) * 200,
            eos_token_id=EOS,
        )
        calls = []
        with (
            patch.object(qwen4_ngram, "can_fuse_qwen4_ngram_hash", return_value=True),
            patch.object(
                qwen4_ngram,
                "fused_qwen4_ngram_hash",
                side_effect=lambda *args: calls.append(args) or "ids",
            ),
        ):
            got = qwen4_exp.Qwen4ExpNGramEmbedding._hash_contexts(embedding, contexts)
        self.assertEqual(got, "ids")
        self.assertTrue(torch.equal(calls[0][0], contexts))
        self.assertEqual(calls[0][-1], EOS)

    def test_no_prefetch_break_without_a_prefetch_stream(self):
        breaks = []
        for stream in (None, "stream"):
            layers = [
                SimpleNamespace(ple=None),
                SimpleNamespace(ple=SimpleNamespace(_prefetch_stream=stream)),
            ]
            model = qwen4_exp.Qwen4ExpModel.__new__(qwen4_exp.Qwen4ExpModel)
            torch.nn.Module.__init__(model)
            model.layers = layers
            model._start_layer, model._end_layer = 0, 2
            model.has_ple = True
            model.ple_ngram_size = model.ple_ngram_eos_token_id = None
            model.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
            fb = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True))
            seen = []
            with (
                patch.object(qwen4_exp.residual_batch, "start"),
                patch.object(qwen4_exp, "_shards_rows_over_cp", return_value=False),
                patch.object(
                    qwen4_exp, "is_in_breakable_cuda_graph", return_value=True
                ),
                patch.object(qwen4_exp, "_breakable_prepare_ple_batch"),
                patch.object(
                    qwen4_exp,
                    "_breakable_ple_prefetch",
                    side_effect=lambda **_: seen.append("prefetch"),
                ),
                # Stop at the first layer; the breaks before it are what is checked.
                patch.object(
                    qwen4_exp,
                    "get_global_expert_distribution_recorder",
                    side_effect=InterruptedError,
                ),
                self.assertRaises((InterruptedError, AttributeError)),
            ):
                model.forward(
                    input_ids=torch.zeros(1, dtype=torch.long),
                    positions=None,
                    forward_batch=fb,
                    inputs_embeds=torch.zeros(1, 1),
                )
            breaks.append(seen)
        self.assertEqual(breaks, [[], ["prefetch"]])


if __name__ == "__main__":
    unittest.main()
