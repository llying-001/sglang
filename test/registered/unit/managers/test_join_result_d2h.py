"""SGLANG_OPT_SPEC_JOIN_RESULT_D2H: token ids and accept lengths that sit back to
back in one allocation reach the host in one copy, anything else in two, and the
result holds the same values, shapes and dtypes either way."""

import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.srt.managers import utils
from sglang.srt.managers.utils import GenerationBatchResult, _joined_view


def _copy(result, joined_on=True):
    """copy_to_cpu with a counting stand-in for the device-to-host copy."""
    copies = []

    def d2h(tensor):
        copies.append(tuple(tensor.shape))
        return tensor.clone()

    result.copy_done = SimpleNamespace(record=lambda: None)
    with (
        mock.patch.object(utils, "_async_d2h", d2h),
        mock.patch.object(utils, "_joins_result_d2h", lambda: joined_on),
    ):
        result.copy_to_cpu(return_logprob=False, return_hidden_states=False)
    return copies


class TestJoinResultD2H(CustomTestCase):
    def test_back_to_back_pair_is_one_copy(self):
        for rows, bs in ((4, 1), (8, 2), (12, 3), (5, 5)):
            both = torch.arange(100, 100 + rows + bs, dtype=torch.int32)
            ids, lens = both[:rows], both[rows:]
            result = GenerationBatchResult(next_token_ids=ids, accept_lens=lens)
            copies = _copy(result)
            self.assertEqual(copies, [(rows + bs,)])
            self.assertEqual(result.next_token_ids.tolist(), ids.tolist())
            self.assertEqual(result.accept_lens.tolist(), lens.tolist())
            self.assertEqual(result.next_token_ids.shape, ids.shape)
            self.assertEqual(result.accept_lens.shape, lens.shape)
            self.assertEqual(result.accept_lens.dtype, torch.int32)
            # host copies, not views of the device buffer
            both.fill_(-1)
            self.assertEqual(
                result.accept_lens.tolist(), list(range(100 + rows, 100 + rows + bs))
            )

    def test_pair_inside_a_larger_allocation(self):
        base = torch.arange(40, dtype=torch.int32)
        ids, lens = base[8:16], base[16:18]
        result = GenerationBatchResult(next_token_ids=ids, accept_lens=lens)
        self.assertEqual(_copy(result), [(10,)])
        self.assertEqual(result.next_token_ids.tolist(), list(range(8, 16)))
        self.assertEqual(result.accept_lens.tolist(), [16, 17])

    def test_anything_else_is_two_copies(self):
        base = torch.arange(40, dtype=torch.int32)
        cases = {
            "separate allocations": (base[:8].clone(), base[8:10].clone()),
            "a gap between them": (base[:8], base[9:11]),
            "lengths first": (base[8:16], base[:8]),
            "strided ids": (base[:16:2], base[16:18]),
            "other dtype": (base[:8].to(torch.int64), base[8:10]),
        }
        for name, (ids, lens) in cases.items():
            self.assertIsNone(_joined_view(ids, lens), name)
            result = GenerationBatchResult(next_token_ids=ids, accept_lens=lens)
            self.assertEqual(len(_copy(result)), 2, name)
            self.assertEqual(result.next_token_ids.tolist(), ids.tolist(), name)
            self.assertEqual(result.accept_lens.tolist(), lens.tolist(), name)

    def test_switch_off_and_missing_lengths(self):
        both = torch.arange(10, dtype=torch.int32)
        result = GenerationBatchResult(next_token_ids=both[:8], accept_lens=both[8:])
        self.assertEqual(len(_copy(result, joined_on=False)), 2)
        result = GenerationBatchResult(next_token_ids=both[:8], accept_lens=None)
        self.assertEqual(_copy(result), [(8,)])
        self.assertIsNone(result.accept_lens)
        self.assertIsNone(_joined_view(both[:8], None))
        self.assertIsNone(_joined_view([[1, 2]], both[8:]))
        self.assertIsNone(_joined_view(both[:0], both[:2]))

    def test_import_does_not_touch_the_gpu(self):
        # The HTTP server / tokenizer process imports the scheduler's modules. A GPU query
        # there would give that process a device context, and hang it on a wedged card.
        code = """
import torch
from sglang.srt import environ

queries = []
def query(*args):
    queries.append(args)
    raise RuntimeError("no device")

torch.cuda.get_device_properties = query
environ._default_hip = lambda: True
import sglang.srt.entrypoints.http_server
assert not queries, queries
assert environ.envs.SGLANG_OPT_SPEC_JOIN_RESULT_D2H.get() is False and queries
"""
        run = subprocess.run([sys.executable, "-c", code], capture_output=True)
        self.assertEqual(run.returncode, 0, run.stderr.decode()[-2000:])


if __name__ == "__main__":
    unittest.main()
