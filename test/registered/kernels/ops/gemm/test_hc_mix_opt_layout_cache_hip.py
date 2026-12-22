"""gfx1250 hc_mix_opt with its Gluon layouts reused per shape (cache_layouts) vs built per
call: the same kernels, so bitwise equal outputs, with and without a pending combine."""

import unittest

import torch

from sglang.kernels.ops.elementwise import hc_triton
from sglang.kernels.ops.gemm import hc_mix_gluon
from sglang.kernels.ops.gemm.hc_mix_opt import hc_mix_opt
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

HC, HS, R, EPS = 4, 2560, 320, 1e-6


@unittest.skipUnless(
    is_hip() and torch.cuda.is_available() and hc_triton._is_gfx1250(),
    "gfx1250-only kernels",
)
class TestHcMixOptLayoutCacheHip(CustomTestCase):
    def setUp(self):
        torch.manual_seed(7)
        dev = torch.device("cuda")
        k = HC * HS
        self.w_down = (torch.randn(R, k, device=dev) * 0.01).to(torch.bfloat16)
        self.w_up = (torch.randn(k, R, device=dev) * 0.05).to(torch.bfloat16)
        self.inject = (torch.randn(HC, k, device=dev) * 0.02).to(torch.bfloat16)
        self.norm = (torch.randn(k, device=dev) * 0.1).to(torch.bfloat16)

    def _run(self, x, cache, pending=None, inject=True):
        x = x.clone()
        if pending is not None:
            pending = tuple(t.clone() for t in pending)
        out, g = hc_mix_opt(
            x,
            self.w_down,
            self.w_up,
            self.norm,
            HC,
            HS,
            EPS,
            inject_weight=self.inject if inject else None,
            pending=pending,
            cache_layouts=cache,
        )
        return out, g, x

    def test_bitwise_equal(self):
        for rows in (1, 3, 8, 16, 33, 64, 129, 256, 384):
            x = (torch.randn(rows, HC * HS, device="cuda") * 3).to(torch.bfloat16)
            for inject in (True, False):
                with self.subTest(rows=rows, inject=inject):
                    ref = self._run(x, False, inject=inject)
                    for _ in range(2):
                        got = self._run(x, True, inject=inject)
                        torch.testing.assert_close(got[0], ref[0], rtol=0, atol=0)
                        if inject:
                            torch.testing.assert_close(got[1], ref[1], rtol=0, atol=0)

    def test_bitwise_equal_pending(self):
        for rows in (2, 16, 48, 128):
            x = torch.empty(rows, HC * HS, device="cuda", dtype=torch.bfloat16)
            h = (torch.randn(rows, HC * HS, device="cuda") * 3).to(torch.bfloat16)
            y = torch.randn(rows, HS, device="cuda").to(torch.bfloat16)
            gp = torch.randn(rows, HC, device="cuda")
            with self.subTest(rows=rows):
                ref = self._run(x, False, pending=(h, y, gp))
                got = self._run(x, True, pending=(h, y, gp))
                for a, b in zip(got, ref):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_layouts_reused(self):
        a = hc_mix_gluon._down_layouts_cached(16, 32, 256, 4, 5, 16)
        b = hc_mix_gluon._down_layouts_cached(16, 32, 256, 4, 5, 16)
        self.assertIs(a, b)
        self.assertEqual(a, hc_mix_gluon.down_layouts(16, 32, 256, 4, 5, 16))


if __name__ == "__main__":
    unittest.main()
