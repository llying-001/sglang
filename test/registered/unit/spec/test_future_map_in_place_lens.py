"""FutureMap hands an unchanged batch the committed lengths it just published
instead of gathering them back (SGLANG_OPT_SPEC_RELAY_IN_PLACE), and gathers
whenever the published tensor may no longer be what the buffer holds."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.srt.managers import overlap_utils
from sglang.srt.managers.overlap_utils import FutureMap
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

ROWS = 16


def _future_map(relay_bypass: bool) -> FutureMap:
    # The switch reads the published server config, which a unit test has not.
    with mock.patch.object(
        overlap_utils, "spec_relay_bypass_enabled", return_value=relay_bypass
    ):
        fm = FutureMap(
            device=torch.device("cpu"),
            spec_algo=SpeculativeAlgorithm.NONE,
            req_to_token_pool=SimpleNamespace(req_to_token=torch.zeros(ROWS, 1)),
            needs_cpu_seq_lens=False,
        )
    fm.relay_bypass = relay_bypass
    fm.new_seq_lens_buf.fill_(-1)
    return fm


def setUpModule():
    # SGLANG_OPT_SPEC_SKIP_REDUNDANT_REFILLS, on for the tests
    patcher = mock.patch.object(overlap_utils, "_skips_redundant_refills", lambda: True)
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


class TestFutureMapInPlaceLens(CustomTestCase):
    def test_unchanged_rows_take_the_published_tensor(self):
        fm = _future_map(True)
        idx = torch.tensor([3, 7])
        lens = torch.tensor([100, 205])
        fm.publish(idx, lens)
        self.assertEqual(fm.new_seq_lens_buf[idx].tolist(), [100, 205])
        self.assertIs(fm._published_seq_lens(idx), lens)
        # every step publishes a new tensor for the same rows
        lens2 = torch.tensor([103, 206])
        fm.publish(idx, lens2)
        self.assertIs(fm._published_seq_lens(idx), lens2)

    def test_anything_else_gathers(self):
        fm = _future_map(True)
        idx = torch.tensor([3, 7])
        lens = torch.tensor([100, 205])
        fm.publish(idx, lens)
        # other index tensor, same values
        got = fm._published_seq_lens(idx.clone())
        self.assertIsNot(got, lens)
        self.assertEqual(got.tolist(), [100, 205])
        # another publish in between (here: other rows)
        fm.publish(torch.tensor([5]), torch.tensor([9]))
        got = fm._published_seq_lens(idx)
        self.assertIsNot(got, lens)
        self.assertEqual(got.tolist(), [100, 205])
        # the published tensor written in place afterwards: the buffer is the truth
        fm.publish(idx, lens)
        lens.add_(1)
        self.assertEqual(fm._published_seq_lens(idx).tolist(), [100, 205])
        # the rows written in place afterwards
        lens3 = torch.tensor([300, 400])
        fm.publish(idx, lens3)
        idx[0] = 5
        self.assertEqual(fm._published_seq_lens(idx).tolist(), [9, 400])

    def test_other_dtype_or_switch_off_gathers(self):
        fm = _future_map(True)
        idx = torch.tensor([1, 2])
        lens32 = torch.tensor([11, 12], dtype=torch.int32)
        fm.publish(idx, lens32)
        got = fm._published_seq_lens(idx)
        self.assertEqual(got.dtype, fm.new_seq_lens_buf.dtype)
        self.assertEqual(got.tolist(), [11, 12])

        fm = _future_map(False)
        lens = torch.tensor([11, 12])
        fm.publish(idx, lens)
        got = fm._published_seq_lens(idx)
        self.assertIsNot(got, lens)
        self.assertEqual(got.tolist(), [11, 12])

        # relay bypass without SGLANG_OPT_SPEC_SKIP_REDUNDANT_REFILLS
        with mock.patch.object(
            overlap_utils, "_skips_redundant_refills", lambda: False
        ):
            fm = _future_map(True)
            fm.publish(idx, lens)
            got = fm._published_seq_lens(idx)
        self.assertIsNot(got, lens)
        self.assertEqual(got.tolist(), [11, 12])


if __name__ == "__main__":
    unittest.main()
