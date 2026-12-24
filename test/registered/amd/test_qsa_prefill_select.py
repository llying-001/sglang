"""QSA prefill selection without a score matrix.

On gfx1250: token for token against the served scores, a stable sort on the CPU and the
expansion, and against ``QSAIndexer``'s scores and top-k; every reason for the repair; no
build after the warm-up. Everywhere: which batches are selected this way, what happens
without memory and without the kernels, the count of the repaired rows, and what the server
warms up."""

import sys
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import sglang.kernels.ops.attention as kernel_package
from sglang.kernels.ops.attention import qsa_prefill_select as select
from sglang.srt.layers.attention import qwen_sparse_attn_backend as backend
from sglang.srt.layers.attention.qsa import qsa_indexer
from sglang.srt.layers.attention.qsa.config import QSAProfile
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.utils import is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd")

GFX1250 = torch.cuda.is_available() and is_hip() and is_gfx1250_supported()
INDEXER = SimpleNamespace(block_topk=512, token_topk=2048, compress_ratio=4)
PROFILE = QSAProfile(n_heads=4, kv_heads=1, head_dim=128, budget=2048, compress_ratio=4)
GLUON = "qsa_prefill_select_gluon"


def _batch(requests, seed=0):
    """requests: [(prefix, chunk)] in tokens, packed one behind the other."""
    torch.manual_seed(seed)
    starts, ends, positions, lengths, base = [], [], [], [], 0
    for prefix, chunk in requests:
        pos = torch.arange(prefix, prefix + chunk, device="cuda")
        starts.append(torch.full_like(pos, base))
        ends.append(base + (pos + 1) // 4)
        positions.append(pos)
        lengths.append(torch.full_like(pos, prefix + chunk))
        base += (prefix + chunk) // 4
    rows = [torch.cat(x).to(torch.int32) for x in (starts, ends, positions, lengths)]
    rows[2] = rows[2].long()
    k = torch.randn((base, 1, 128), device="cuda")
    # The best keys of neighbouring rows lie together, as those of real prompts do.
    near = torch.randn((base // 48 + 1, 1, 128), device="cuda")
    k += 0.7 * near.repeat_interleave(48, 0)[:base]
    q = torch.randn((rows[0].shape[0], 4, 128), device="cuda")
    width = max((p + c) // 4 for p, c in requests)
    return q.to(torch.bfloat16), k.to(torch.bfloat16), rows, width


def _expected(q, k, rows, width):
    from sglang.kernels.ops.attention.qsa_mqa import triton_qsa_mqa_prefill_relative

    scores = triton_qsa_mqa_prefill_relative(q, k, rows[0], rows[1], width).cpu()
    starts, ends, positions, _ = (x.tolist() for x in rows)
    out = torch.full((len(scores), 2051), -1, dtype=torch.int32)
    for r, row in enumerate(scores):
        order = torch.sort(row[: ends[r] - starts[r]], descending=True, stable=True)
        best = order.indices[:512].sort().values
        visible = positions[r] + 1
        tokens = (best[:, None] * 4 + torch.arange(4)).flatten()
        tokens = torch.cat((tokens, torch.arange(visible // 4 * 4, visible)))
        out[r, : len(tokens)] = tokens
    return out


def _by_scores(q, k, rows, width):
    """The indexer with its score matrix, top-k and expansion."""
    with patch.object(qsa_indexer, "can_select_prefill_tokens", lambda *_: False):
        return QSAIndexer.select_prefill_tokens(INDEXER, q, k, *rows, width)


def _builds():
    kernels = select._gluon_select()
    return {
        name: sum(len(caches[0]) for caches in kernel.device_caches.values())
        for name, kernel in vars(kernels).items()
        if name.startswith("_qsa_prefill_") and name.endswith("_kernel")
    }


_allocate = select._allocate


def _large_lists(rows, spans, device):
    """As a batch gets them whose lists take 4 GiB."""
    bounds, flags, lists, counts = _allocate(rows, spans, device)
    storage = torch.empty(4 << 27, dtype=torch.int64, device=device)
    return bounds, flags, storage[: lists.numel()].view_as(lists), counts


@contextmanager
def _limited_memory(limit):
    """No tensor of more than ``limit`` bytes; yields the sizes that were refused."""
    empty, refused = torch.empty, []

    def limited(*args, **kwargs):
        shape = args[0] if isinstance(args[0], (tuple, torch.Size)) else args
        dtype = kwargs.get("dtype", torch.float32)
        size = torch.Size(shape).numel() * dtype.itemsize
        if size > limit:
            refused.append(size)
            raise torch.OutOfMemoryError("simulated")
        return empty(*args, **kwargs)

    with (
        patch.object(select, "_short_of_memory", (0, 0.0)),
        patch.object(torch, "empty", limited),
    ):
        yield refused


@unittest.skipUnless(
    GFX1250 and select._gluon_select() is not None,
    "the selection runs on gfx1250 with Gluon's cdna5 ops",
)
class TestQSAPrefillSelect(CustomTestCase):
    def _check(self, q, k, rows, width, flagged=0):
        want = _expected(q, k, rows, width)
        got = torch.full_like(want, -9, device="cuda")
        counters = select._repair_log(q.device).counters
        before = int(counters.sum())
        flags = select.select_prefill_tokens(q, k[:, 0], *rows, width, got)
        self.assertTrue(torch.equal(got.cpu(), want))
        repaired = int((flags != 0).sum())
        self.assertEqual(int(counters.sum()) - before, repaired)
        self.assertEqual(repaired, flagged)

    def test_against_scores_and_sort(self):
        for requests in (
            [(99_000, 300)],
            [(150_000, 100)],
            [(262_044, 100)],
            [(60_000, 40)],
            [(1180, 7), (2070, 13), (5990, 21), (47_000, 400)],
            [(0, 2100)],
        ):
            with self.subTest(requests=requests):
                self._check(*_batch(requests))

    def test_against_the_score_matrix(self):
        q, k, rows, width = _batch([(11_900, 100), (0, 30), (2030, 40)])
        got = torch.empty((170, 2051), dtype=torch.int32, device="cuda")
        select.select_prefill_tokens(q, k[:, 0], *rows, width, got)
        self.assertTrue(torch.equal(got, _by_scores(q, k, rows, width)))

    def test_ties_and_zero_scores(self):
        q, k, rows, width = _batch([(11_900, 100)])
        k[500:2500] = k[500:510].repeat(200, 1, 1)
        self._check(q, k, rows, width)
        # Every key passes the bound of this row: more than the lists' reader takes.
        q[30] = 0
        self._check(q, k, rows, width, flagged=1)

    def test_all_scores_equal(self):
        q, k, rows, width = _batch([(11_900, 20)])
        k[:] = k[7]
        self._check(q.abs() * k[7].sign(), k, rows, width, flagged=20)

    def test_repeated_text(self):
        # A passage of 256 tokens again and again: a sample at even steps meets the same
        # places of it every time, and misled 85 of 192 such rows.
        q, _, rows, width = _batch([(98_112, 192)])
        passage = torch.randn((64, 1, 128), device="cuda")
        k = passage.repeat(width // 64, 1, 1)
        k += 0.3 * torch.randn_like(k)
        self._check(q, k.to(torch.bfloat16), rows, width)

    def test_int64_rows(self):
        q, k, rows, width = _batch([(11_900, 60)])
        self._check(q, k, [x.long() for x in rows], width)

    def test_rounds(self):
        with (
            patch.object(select, "_LIST_BYTES", 1 << 20),
            patch.object(select, "_MIN_LIST_BYTES", 1),
        ):
            self._check(*_batch([(30_000, 100)]))

    def test_wrong_bounds(self):
        def too_high(q, k, bounds, *_):
            bounds.fill_(1e9)

        kernels = select._gluon_select()
        with patch.object(kernels, "launch_bound", too_high):
            self._check(*_batch([(11_900, 40)]), flagged=40)
            # Three requests in the same 16 rows, past 32768 blocks.
            requests = [(140_000, 9), (3000, 7), (131_072, 8)]
            self._check(*_batch(requests), flagged=24)

    def test_repaired_rows_are_logged(self):
        def too_high(q, k, bounds, *_):
            bounds.fill_(1e9)

        q, k, rows, width = _batch([(11_900, 40)])
        out = torch.empty((40, 2051), dtype=torch.int32, device="cuda")
        log = select._RepairLog(q.device)
        with (
            patch.object(select, "_repair_log", lambda device: log),
            patch.object(select, "_LOG_SECONDS", 0.0),
            patch.object(select._gluon_select(), "launch_bound", too_high),
            self.assertLogs(select.logger, "INFO") as logs,
        ):
            for _ in range(2):
                select.select_prefill_tokens(q, k[:, 0], *rows, width, out)
                torch.cuda.synchronize()
        self.assertIn("40 of 40 rows", logs.output[0])

    def test_no_build_after_warm_up(self):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        reserved = [torch.cuda.memory_reserved()]
        select.prewarm_prefill_selection(PROFILE, torch.bfloat16, 262_144, "cuda")
        reserved += [torch.cuda.memory_reserved(), torch.cuda.max_memory_reserved()]
        print(
            "\nreserved before / after the warm-up / at its peak: "
            + " / ".join(f"{x / 2**20:.0f} MiB" for x in reserved)
        )
        self.assertLessEqual(reserved[2] - reserved[0], 64 << 20)
        before = _builds()
        for requests, shift in (
            ([(66_000, 48)], 0),
            ([(70_000, 1)], 1),
            ([(98_304, 33), (5000, 6)], 2),
            ([(131_072, 20)], 3),
            ([(200_000, 7), (66_000, 9)], 1),
        ):
            q, k, rows, width = _batch(requests)
            rows = [torch.cat((x[:shift], x))[shift:] for x in rows]
            # One round, a round for every 16 rows, and the 4 GiB of a large batch.
            for budget, large in ((4 << 30, False), (1, False), (4 << 30, True)):
                with (
                    patch.object(select, "_LIST_BYTES", budget),
                    patch.object(select, "_MIN_LIST_BYTES", 1),
                    patch.object(
                        select, "_allocate", _large_lists if large else select._allocate
                    ),
                ):
                    self._check(q, k, rows, width)
        self.assertEqual(_builds(), before)
        # bound and repair once; filter for small and large lists; pick for these and
        # for rows of up to 32768 and up to 65536 keys.
        self.assertEqual(sum(before.values()), 8)

    def test_dispatch(self):
        q, k, rows, width = _batch([(11_900, 100)])
        want = _by_scores(q, k, rows, width)

        def run(min_rows):
            with (
                patch.object(select, "_MIN_ROWS", min_rows),
                patch.object(select, "_MIN_WIDTH", width),
                patch.object(select, "_MIN_LIST_BYTES", 2 << 20),
                patch.object(
                    select._gluon_select(),
                    "launch_repair",
                    wraps=select._gluon_select().launch_repair,
                ) as repair,
            ):
                got = QSAIndexer.select_prefill_tokens(INDEXER, q, k, *rows, width)
            self.assertTrue(torch.equal(got, want))
            return repair.call_count

        self.assertEqual(run(100), 1)
        self.assertEqual(run(101), 0)
        # 100 rows of 2 lists want 4 MiB, the scores of this batch 1.2 MB.
        with _limited_memory(2 << 20) as refused:
            self.assertEqual(run(100), 1)
            self.assertEqual(refused, [4 << 20])
        with _limited_memory(5 << 18) as refused:
            self.assertEqual(run(100), 0)
            self.assertEqual(refused, [4 << 20, 2 << 20])


class TestQSAPrefillSelectHost(CustomTestCase):
    """What needs no GPU."""

    def setUp(self):
        patcher = patch.object(select, "_short_of_memory", (0, 0.0))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_when_it_is_used(self):
        def used(
            rows=2304, width=16385, dtype=torch.bfloat16, heads=4, topk=2048, ratio=4,
            kernels=True, gpu=True,
        ):  # fmt: skip
            q = torch.empty((rows, heads, 128), dtype=dtype)
            k = torch.empty((8, 1, 128), dtype=dtype)
            found = object() if kernels else None
            with (
                patch.object(select, "_gluon_select", lambda: found),
                patch.object(select, "_is_gfx1250", lambda: gpu),
            ):
                return select.can_select_prefill_tokens(q, k, width, topk, ratio)

        self.assertTrue(used())
        self.assertFalse(used(gpu=False))
        self.assertFalse(used(topk=8192))
        self.assertFalse(used(ratio=1))
        self.assertFalse(used(rows=2303))
        self.assertFalse(used(width=16384))
        self.assertFalse(used(dtype=torch.float8_e4m3fn))
        self.assertFalse(used(heads=8))
        self.assertFalse(used(kernels=False))

    def test_old_triton(self):
        select._gluon_select.cache_clear()
        self.addCleanup(select._gluon_select.cache_clear)
        missing = {f"{kernel_package.__name__}.{GLUON}": None}
        with (
            patch.dict(sys.modules, missing),
            patch.dict(vars(kernel_package)),
            patch.object(select, "_is_gfx1250", lambda: True),
        ):
            vars(kernel_package).pop(GLUON, None)
            q = torch.empty((2304, 4, 128), dtype=torch.bfloat16)
            self.assertFalse(
                select.can_select_prefill_tokens(q, q[:, :1], 20_000, 2048, 4)
            )
            self.assertEqual(
                select.prewarm_prefill_selection(PROFILE, q.dtype, 262_144, "cpu"), 0
            )

    def _select(self, rows, width):
        """Runs the selection with kernels that only note their rows."""
        kernels = MagicMock()
        q = torch.empty((rows, 4, 128), dtype=torch.bfloat16)
        ints = torch.zeros(rows, dtype=torch.int32)
        out = torch.zeros((rows, 2051), dtype=torch.int32)
        with (
            patch.object(select, "_gluon_select", lambda: kernels),
            patch.object(select, "_repair_log", MagicMock()),
        ):
            flags = select.select_prefill_tokens(
                q, q[:8, 0], ints, ints, ints, ints, width, out
            )
        rounds = [
            call.args[0].shape[0] for call in kernels.launch_filter.call_args_list
        ]
        self.assertEqual(kernels.launch_repair.call_count, int(flags is not None))
        return flags, rounds

    def test_less_memory(self):
        # 64 rows of 9 lists of 16 KiB: 9 MiB, taken as 16.
        with (
            patch.object(select, "_MIN_LIST_BYTES", 2 << 20),
            patch.object(select.time, "monotonic", lambda: self.now),
        ):
            self.now = 1000.0
            with _limited_memory(1 << 30) as refused:
                self.assertEqual(self._select(70, 18_000)[1], [70])
                self.assertEqual(refused, [])
            with (
                _limited_memory(4 << 20) as refused,
                self.assertLogs(select.logger, "WARNING") as logs,
            ):
                self.assertEqual(self._select(70, 18_000)[1], [16, 16, 16, 16, 6])
                self.assertEqual(refused, [16 << 20, 8 << 20])
                # Not asked for again within a minute, then once more.
                self._select(70, 18_000)
                self.assertEqual(len(refused), 2)
                self.now += 61
                self._select(70, 18_000)
                self.assertEqual(len(refused), 4)
                self.assertEqual(len(logs.records), 4)
            with (
                _limited_memory(1 << 20) as refused,
                self.assertLogs(select.logger, "WARNING"),
            ):
                self.assertEqual(self._select(70, 18_000), (None, []))
                self.assertEqual(len(refused), 4)
                self.assertEqual(self._select(70, 18_000), (None, []))
                self.assertEqual(len(refused), 4)

    def test_log_of_repaired_rows(self):
        event = MagicMock()
        event.query.side_effect = [False, True, True]
        with (
            patch.object(select.time, "monotonic", lambda: self.now),
            patch.object(torch.cuda, "Event", lambda: event),
            patch.object(torch.cuda, "is_current_stream_capturing", lambda: False),
            patch.object(select, "is_pin_memory_available", lambda device: False),
        ):
            self.now = 0.0
            log = select._RepairLog("cpu")
            log.counters[3] = 5
            log.add(100)
            self.assertIsNone(log.copy)
            self.now = 31.0
            log.add(100)
            log.counters[4] = 2  # after the copy
            log.add(100)  # has not arrived
            with self.assertLogs(select.logger, "INFO") as logs:
                log.add(100)
            self.assertIn("5 of 200 rows", logs.output[0])
            self.now = 62.0
            log.add(100)
            with self.assertLogs(select.logger, "INFO") as logs:
                log.add(100)
            self.assertIn("2 of 300 rows", logs.output[0])

    def test_warm_up_covers_the_context(self):
        for context, widths in (
            (65_536, []),
            (131_072, [32_768]),
            (262_144, [32_768, 65_536]),
            (524_288, [32_768, 65_536, 131_072]),
        ):
            seen = []
            with (
                patch.object(select, "_is_gfx1250", lambda: True),
                patch.object(select, "_gluon_select", MagicMock()),
                patch.object(
                    select,
                    "select_prefill_tokens",
                    lambda *a: seen.append((a[6], a[8])) or a[7],
                ),
            ):
                count = select.prewarm_prefill_selection(
                    PROFILE, torch.bfloat16, context, "cpu"
                )
                want = [(w, large) for w in widths for large in (False, True)]
                self.assertEqual((count, seen), (len(want), want))
                fp8 = torch.float8_e4m3fn
                self.assertEqual(
                    select.prewarm_prefill_selection(PROFILE, fp8, context, "cpu"), 0
                )

    def test_the_server_warms_up(self):
        server = SimpleNamespace(
            token_to_kv_pool=SimpleNamespace(qsa_compressed_dtype=torch.bfloat16),
            qsa_profile=PROFILE,
            compress_ratio=4,
            runner=SimpleNamespace(model_config=SimpleNamespace(context_len=262_144)),
            device="cpu",
            _kv_shard_pool=object(),  # what follows is not for this test
        )
        with patch.object(backend, "prewarm_prefill_selection", return_value=2) as warm:
            backend.QwenSparseAttnBackend.prewarm_prefill_kernels(server, None)
        warm.assert_called_once_with(PROFILE, torch.bfloat16, 262_144, "cpu")


if __name__ == "__main__":
    unittest.main()
