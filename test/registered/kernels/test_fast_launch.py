"""fast_launch (kernels/fast_launch.py) launches the same compiled kernel Triton's
own path would pick, for every way an argument enters the specialization."""

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

import unittest
from unittest import mock

import torch
import triton
import triton.language as tl

from sglang.kernels import fast_launch as fl
from sglang.test.test_utils import CustomTestCase


@triton.jit(do_not_specialize=["n"])
def _axpy_kernel(
    x,
    y,
    out,
    n,
    stride,
    scale,
    BLOCK: tl.constexpr,
    NEGATE: tl.constexpr = False,
    bias=None,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    a = tl.load(x + i * stride, mask=m, other=0).to(tl.float32)
    b = tl.load(y + i, mask=m, other=0).to(tl.float32)
    r = a * scale + b
    if NEGATE:
        r = -r
    if bias is not None:
        r = r + tl.load(bias + i, mask=m, other=0).to(tl.float32)
    tl.store(out + i, r.to(out.dtype.element_ty), mask=m)


def _ref(x, y, n, stride, scale, negate, bias):
    r = x[: n * stride : stride][:n].float() * scale + y[:n].float()
    if negate:
        r = -r
    if bias is not None:
        r = r + bias[:n].float()
    return r


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestFastLaunch(CustomTestCase):
    def setUp(self):
        self._enabled = mock.patch.object(fl, "_enabled", lambda: True)
        self._enabled.start()
        self.addCleanup(self._enabled.stop)

    def _run(self, x, y, out, n, stride, scale, negate=False, bias=None, warps=4):
        grid = (triton.cdiv(n, 64),)
        fl.fast_launch(
            _axpy_kernel,
            grid,
            x,
            y,
            out,
            n,
            stride,
            scale,
            BLOCK=64,
            NEGATE=negate,
            bias=bias,
            num_warps=warps,
        )
        want = _ref(x, y, n, stride, scale, negate, bias).to(out.dtype)
        self.assertTrue(
            torch.equal(out[:n], want), f"{n=} {stride=} {negate=} {out.dtype}"
        )

    def test_same_results_for_every_specialization(self):
        g = torch.Generator(device="cuda").manual_seed(0)
        base = torch.randn(4096 + 8, device="cuda", generator=g)
        y = torch.randn(1024, device="cuda", generator=g)
        bias = torch.randn(1024, device="cuda", generator=g)
        # Twice through every variant: the second pass replays compiled handles.
        for _ in range(2):
            for dtype in (torch.float32, torch.bfloat16):
                out = torch.empty(1024, device="cuda", dtype=dtype)
                for x in (base, base[1:], base[4:], base.to(torch.bfloat16)):
                    # stride 1 is a constant in Triton's kernel, 16 an aligned one
                    for stride in (1, 2, 3, 16):
                        # n is do_not_specialize: one kernel for every value
                        for n in (1, 7, 64, 200):
                            if n * stride > x.numel():
                                continue
                            self._run(x, y, out, n, stride, 0.5)
                    # power-of-two scales: the product is exact, so a contracted
                    # multiply-add equals the reference's separate operations
                    self._run(x, y, out, 100, 2, -2.0, negate=True)
                    self._run(x, y, out, 100, 2, 4.0, bias=bias)
                    self._run(x, y, out, 100, 2, 4.0, bias=bias, warps=1)
        state = _axpy_kernel._sgl_fast_launch
        self.assertTrue(state and len(state.entries) > 8)

    def test_replays_do_not_recompile(self):
        x = torch.arange(512, device="cuda", dtype=torch.float32)
        y = torch.ones(512, device="cuda")
        out = torch.empty(512, device="cuda")
        self._run(x, y, out, 128, 2, 2.0)
        with mock.patch.object(
            type(_axpy_kernel), "run", side_effect=AssertionError("Triton's path ran")
        ):
            for n in (128, 5, 77):  # n does not enter the key
                self._run(x, y, out, n, 2, 2.0)
                self._run(torch.arange(512, device="cuda").float(), y, out, n, 2, 4.0)

    def test_unknown_argument_types_take_triton(self):
        x = torch.arange(64, device="cuda", dtype=torch.float32)
        y = torch.ones(64, device="cuda")
        out = torch.empty(64, device="cuda")
        calls = []
        run = type(_axpy_kernel).run

        def spy(self, *a, **k):
            calls.append(1)
            return run(self, *a, **k)

        class Count(int):
            """An int subclass: Triton takes it, this module does not key it."""

        with mock.patch.object(type(_axpy_kernel), "run", spy):
            for _ in range(3):
                fl.fast_launch(
                    _axpy_kernel, (1,), x, y, out, Count(64), 1, 1.0, BLOCK=64
                )
        self.assertEqual(len(calls), 3)
        self.assertTrue(torch.equal(out, x + 1))

    def test_disabled_is_triton(self):
        x = torch.arange(64, device="cuda", dtype=torch.float32)
        y = torch.ones(64, device="cuda")
        out = torch.empty(64, device="cuda")
        calls = []
        run = type(_axpy_kernel).run

        def spy(self, *a, **k):
            calls.append(1)
            return run(self, *a, **k)

        with (
            mock.patch.object(fl, "_enabled", lambda: False),
            mock.patch.object(type(_axpy_kernel), "run", spy),
        ):
            for _ in range(2):
                fl.fast_launch(_axpy_kernel, (1,), x, y, out, 64, 1, 2.0, BLOCK=64)
        self.assertEqual(len(calls), 2)
        self.assertTrue(torch.equal(out, x * 2 + 1))

    def test_inside_cuda_graph(self):
        x = torch.arange(256, device="cuda", dtype=torch.float32)
        y = torch.zeros(256, device="cuda")
        out = torch.empty(256, device="cuda")
        self._run(x, y, out, 256, 1, 1.0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fl.fast_launch(_axpy_kernel, (4,), x, y, out, 256, 1, 1.0, BLOCK=64)
        for k in range(3):
            x.add_(1.0)
            graph.replay()
            self.assertTrue(torch.equal(out, x))


if __name__ == "__main__":
    unittest.main()
