"""QSA prefill selection without a score matrix (gfx1250) against scores + stable top-k +
expansion, token for token: requests that meet in a block of rows, rows of at most 512
blocks, ties, a row whose scores are all zero, lists in several rounds, bounds that are
wrong (every row then goes through the repair), and the dispatch in ``QSAIndexer``."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.utils import is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

try:
    from sglang.kernels.ops.attention import qsa_prefill_select_gluon as select
except ImportError:
    # A Triton that lacks Gluon's gfx1250 (cdna5) ops.
    select = None

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd")

INDEXER = SimpleNamespace(block_topk=512, token_topk=2048, compress_ratio=4)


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
    k = torch.randn((base, 1, 128), device="cuda")
    # The best keys of neighbouring rows lie together, as those of real prompts do.
    k += (
        0.7
        * torch.randn((base // 48 + 1, 1, 128), device="cuda").repeat_interleave(48, 0)[
            :base
        ]
    )
    q = torch.randn((rows[0].shape[0], 4, 128), device="cuda")
    width = max((p + c) // 4 for p, c in requests)
    return q.to(torch.bfloat16), k.to(torch.bfloat16), rows, width


def _today(q, k, rows, width):
    with envs.SGLANG_QSA_PREFILL_SELECT.override(False):
        return QSAIndexer.select_prefill_tokens(INDEXER, q, k, *rows, width)


@unittest.skipUnless(
    torch.cuda.is_available()
    and is_hip()
    and is_gfx1250_supported()
    and select is not None,
    "the selection runs on gfx1250 with Gluon's cdna5 ops",
)
class TestQSAPrefillSelect(CustomTestCase):
    def _check(self, q, k, rows, width, flagged=0):
        want = _today(q, k, rows, width)
        got = torch.full_like(want, -9)
        flags = select.select_prefill_tokens(q, k[:, 0], *rows, width, got)
        self.assertTrue(torch.equal(got, want))
        if flagged is not None:
            self.assertEqual(int((flags != 0).sum()), flagged)

    def test_against_scores_and_topk(self):
        for requests in (
            [(99_000, 300)],
            [(150_000, 100)],
            [(60_000, 40)],
            [(1180, 7), (2070, 13), (5990, 21), (47_000, 400)],
            [(0, 2100)],
        ):
            with self.subTest(requests=requests):
                self._check(*_batch(requests))

    def test_ties_and_zero_scores(self):
        q, k, rows, width = _batch([(11_900, 100)])
        k[500:2500] = k[500:510].repeat(200, 1, 1)
        self._check(q, k, rows, width)
        q[30] = (
            0  # every key passes the bound of this row: more than the lists' reader takes
        )
        self._check(q, k, rows, width, flagged=1)

    def test_int64_rows(self):
        q, k, rows, width = _batch([(11_900, 60)])
        rows = rows[:2] + [x.long() for x in rows[2:]]
        self._check(q, k, rows, width)

    def test_rounds(self):
        with patch.object(select, "_LIST_BYTES", 1 << 20):
            self._check(*_batch([(30_000, 100)]))

    def test_wrong_bounds(self):
        def too_high(q, k, bounds, *_):
            bounds.fill_(1e9)

        with patch.object(select, "launch_bound", too_high):
            self._check(*_batch([(11_900, 40)]), flagged=40)

    def test_dispatch(self):
        for rows, called in ((select._MIN_ROWS, 1), (select._MIN_ROWS - 1, 0)):
            q, k, tensors, width = _batch([(66_000, rows)])
            want = _today(q, k, tensors, width)
            with (
                envs.SGLANG_QSA_PREFILL_SELECT.override(True),
                patch.object(
                    select, "select_prefill_tokens", wraps=select.select_prefill_tokens
                ) as spy,
            ):
                got = QSAIndexer.select_prefill_tokens(INDEXER, q, k, *tensors, width)
            self.assertEqual(spy.call_count, called)
            self.assertTrue(torch.equal(got, want))


if __name__ == "__main__":
    unittest.main()
