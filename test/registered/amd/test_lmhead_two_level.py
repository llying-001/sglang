"""Two-precision greedy LM head: the row filter never drops the argmax, also while the copy is being rebuilt; on
gfx1250 its values are the BF16 head's. Without a GPU the kernels run in Triton's
interpreter, whose accumulation order is not the hardware's: it checks indexing, masks and the bound, not the bits."""

import os
import unittest
from unittest import mock

import torch

if not torch.cuda.is_available():
    os.environ["TRITON_INTERPRET"] = "1"

from sglang.kernels.ops.gemm import lmhead_two_level as t2
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=180, suite="base-b-test-1-gpu-small-amd")

K = 256
INF = float("inf")


def _bf(t):
    return t.to(torch.bfloat16)


def _full(x, w):
    return _bf(x.float() @ w.float().T).float()


def _cases(gen, K=K):
    """(name, x, w): random, near ties, exact ties, wide ranges, all-negative logits, zero and huge rows."""
    n = 1024

    def randn(*s):
        return torch.randn(*s, generator=gen)

    w = _bf(randn(n, K) * 0.013)
    yield "random", _bf(randn(8, K) * 3), w
    yield "weight rows as hidden", _bf(w[:8].float() * 900 + randn(8, K) * 0.5), w
    base = randn(1, K) * 0.013
    near = _bf(base + randn(n, K) * 1e-5)
    yield "near ties", _bf(base.expand(8, K) * 900 + randn(8, K) * 0.1), near
    yield (
        "exact ties",
        _bf(randn(8, K) * 3),
        w[torch.randint(0, 40, (n,), generator=gen)],
    )
    yield (
        "wide row norms",
        _bf(randn(8, K)),
        _bf(w.float() * torch.exp(randn(n, 1) * 3)),
    )
    yield "wide columns", _bf(randn(8, K) * torch.exp(randn(1, K) * 4)), w
    yield "negative logits", _bf(randn(8, K).abs() * 3), _bf(-w.float().abs())
    z = w.clone()
    z[::3] = 0
    yield "zero rows", _bf(torch.cat([torch.zeros(1, K), randn(7, K)])), z
    # Adversarial: x aligned with the quantization error of the true argmax, so the scan underrates it most.
    head = t2.build(w)
    err = w.float() - head.weight.float() * head.scale[:, None]
    yield "error aligned", _bf(err[:8] * 3e5), w
    yield "error opposed", _bf(-err[:8] * 3e5 + w[:8].float() * 300), w


class TestFilter(unittest.TestCase):
    def test_never_drops_argmax(self):
        for seed, width in [(i, K) for i in range(40)] + [(i, 2560) for i in range(3)]:
            gen = torch.Generator().manual_seed(seed)
            for name, x, w in _cases(gen, width):
                with self.subTest(seed=seed, case=name, K=width):
                    head = t2.build(w)
                    got, keep = t2.reference(x, w, head)
                    full = _full(x, w)
                    ties = full == full.amax(1, keepdim=True)
                    self.assertTrue(
                        bool((keep | ~ties).all()), "a maximal row was dropped"
                    )
                    self.assertTrue(torch.equal(got.argmax(1), full.argmax(1)))

    def test_bound_holds_elementwise(self):
        for seed in range(10):
            gen = torch.Generator().manual_seed(100 + seed)
            for name, x, w in _cases(gen):
                head = t2.build(w)
                (q1, q2), (s1, s2), xn, dn = t2.quantize_hidden(x)
                wq = head.weight.float()
                c = (q1.float() @ wq.T) * s1[:, None] + (q2.float() @ wq.T) * s2[
                    :, None
                ]
                c = c * head.scale[None]
                e = xn[:, None] * head.err[None] + dn[:, None] * head.norm[None]
                exact = x.double() @ w.double().T
                with self.subTest(seed=seed, case=name):
                    self.assertTrue(
                        bool(((c - exact).abs() <= e + t2.BOUND_TINY).all())
                    )

    def test_worst_case_scan(self):
        """Any scan result inside the bound is safe, not only the one a real GEMM returns."""
        for seed in range(20):
            gen = torch.Generator().manual_seed(200 + seed)
            for name, x, w in _cases(gen):
                head = t2.build(w)
                _, _, xn, dn = t2.quantize_hidden(x)
                e = xn[:, None] * head.err[None] + dn[:, None] * head.norm[None]
                s = x.float() @ w.float().T
                full = _bf(s).float()
                ties = full == full.amax(1, keepdim=True)
                # Maximal rows pushed down, all others up; then random signs.
                for sign in (
                    torch.where(ties, -1.0, 1.0),
                    torch.randint(0, 2, s.shape, generator=gen) * 2.0 - 1,
                ):
                    keep = t2.keep_mask(s + sign * e * 0.999, xn, dn, head)
                    with self.subTest(seed=seed, case=name):
                        self.assertTrue(bool((keep | ~ties).all()))

    def test_subnormal_case_would_show_a_flush(self):
        """The GPU's scan test uses these rows: in the bound as computed, outside it without the subnormals."""
        x, w = _subnormal_case(256, 2560, torch.Generator().manual_seed(0))
        head = t2.build(w)
        (q1, q2), (s1, s2), xn, dn = t2.quantize_hidden(x)
        for flush in (False, True):
            q = [t.float() for t in (q1, q2, head.weight)]
            if flush:
                q = [torch.where(t.abs() < 2**-6, 0, t) for t in q]
            c = (q[0] @ q[2].T) * s1[:, None] + (q[1] @ q[2].T) * s2[:, None]
            worst = _scan_error(x, w, head, c * head.scale[None], xn, dn)
            self.assertEqual(worst > 1.5, flush, worst)
            self.assertEqual(worst < 1, not flush, worst)

    def test_nan_keeps_row(self):
        gen = torch.Generator().manual_seed(0)
        w = _bf(torch.randn(256, K, generator=gen))
        x = _bf(torch.randn(3, K, generator=gen))
        x[1, 5] = float("nan")
        _, keep = t2.reference(x, w, t2.build(w))
        self.assertTrue(bool(keep[1].all()))


def _interpreted_dot(builder, a, b, d, *_):
    """The interpreter's dot reads BF16 operands as integers; convert them."""
    import numpy as np
    import triton.language as tl
    from triton.runtime import interpreter

    def fp32(handle):
        kind = handle.dtype.scalar
        to = tl.float32 if kind == tl.bfloat16 else tl.float16
        raw = interpreter._convert_float(handle.data, kind, to, None)
        view = np.float32 if to == tl.float32 else np.float16
        return raw.view(view).reshape(handle.data.shape).astype(np.float32)

    return interpreter.TensorHandle(
        np.matmul(fp32(a), fp32(b), dtype=np.float32) + d.data, d.dtype.scalar
    )


@unittest.skipIf(torch.cuda.is_available(), "the compiled kernels are tested instead")
class TestKernelsInterpreted(unittest.TestCase):
    N, K = 512, 2560

    def setUp(self):
        from triton.runtime import interpreter

        patcher = mock.patch.object(
            interpreter.InterpreterBuilder, "create_dot", _interpreted_dot
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        gen = torch.Generator().manual_seed(0)
        self.w = _bf(torch.randn(self.N, self.K, generator=gen) * 0.013)
        # near and exact ties across the refine's blocks
        self.w[self.N // 2 :] = _bf(
            self.w[: self.N // 2].float()
            * (1 + torch.randn(self.N // 2, 1, generator=gen) * 2e-3)
        )
        self.w[300] = self.w[7]
        self.x = _bf(torch.randn(64, self.K, generator=gen) * 3)
        self.x[::2] += _bf(self.w[:32].float() * 40)

    def _check(self, x, head):
        keep_all = t2.TwoLevelHead(
            head.weight, head.scale, torch.full_like(head.err, t2.STALE_ERR), head.norm
        )
        full = t2.two_level_logits(x, self.w, keep_all)
        got = t2.two_level_logits(x, self.w, head)
        kept = got != -INF
        self.assertTrue(torch.equal(got[kept].nan_to_num(7), full[kept].nan_to_num(7)))
        ties = full == full.amax(1, keepdim=True)
        self.assertTrue(bool((kept | ~ties).all()), "a maximal row was dropped")
        self.assertTrue(torch.equal(got.argmax(1), full.argmax(1)))
        return kept

    def test_rows(self):
        head = t2.build(self.w)
        for m in (1, 3, 8, 16, 17, 24, 32, 33, 64):
            with self.subTest(m=m):
                self.assertLess(self._check(self.x[:m], head).float().mean(), 0.5)

    def test_scan_error_is_within_the_bound(self):
        head = t2.build(self.w)
        c, _, xn, dn = t2.scan(self.x[:8], head)
        self.assertLessEqual(_scan_error(self.x[:8], self.w, head, c, xn, dn), 1)

    def test_nan_and_zero_rows(self):
        x = self.x[:4].clone()
        x[1, 9] = float("nan")
        x[2] = 0
        self.assertTrue(bool(self._check(x, t2.build(self.w))[1:3].all()))

    def test_half_rebuilt_copy(self):
        """The copy of another weight, rebuilt for this one up to some row: never a wrong argmax."""
        for done in (0, 128, 384):
            head = t2.build(_bf(self.w.flip(0).float() * 1.7))
            with self.subTest(done=done), self.assertRaises(torch.OutOfMemoryError):
                _rebuild_until(done, head, self.w)
            kept = self._check(self.x[:8], head)
            self.assertTrue(bool(kept[:, done:].all()))


def _scan_error(x, w, head, c, xn, dn):
    """The largest |c - x.w| over its bound, in FP64."""
    e = (
        xn[:, None].double() * head.err.double()
        + dn[:, None].double() * head.norm.double()
    )
    exact = x.double() @ w.double().T
    return float(((c.double() - exact).abs() / (e + t2.BOUND_TINY)).max())


def _subnormal_case(n, k, gen):
    """(x, w) where a scan that flushed FP8 subnormals would leave the bound: rows with one large weight, whose other
    FP8 values are subnormal, and hidden rows aligned with those."""
    w = torch.randn(n, k, generator=gen, device=gen.device) * 0.013
    small = w[::7]  # scale 0.5: subnormal below 2^-7
    w[::7] = small.sign() * (0.003 + small.abs().clamp(max=0.0035))
    w[::7, 5] = 192.0
    x = w[: 7 * 8 : 7] * 40
    x[:, 5] = 0
    return _bf(x), _bf(w)


def _rebuild_until(done, head, w):
    """``rebuild_`` in chunks of 128 rows, out of memory at row ``done``."""
    calls = []

    def scale(amax):
        calls.append(amax)
        if len(calls) * 128 > done:
            raise torch.OutOfMemoryError("no memory")
        return pow2_scale(amax)

    pow2_scale = t2._pow2_scale
    with mock.patch.object(t2, "_pow2_scale", scale):
        t2.rebuild_(head, w, chunk=128)


class TestRebuild(unittest.TestCase):
    def test_equals_a_fresh_copy(self):
        gen = torch.Generator().manual_seed(0)
        old, new = (_bf(torch.randn(1024, K, generator=gen) * s) for s in (0.013, 0.4))
        head = t2.build(old)
        tensors = [head.weight, head.scale, head.err, head.norm]
        addresses = [t.data_ptr() for t in tensors]
        t2.rebuild_(head, new, chunk=300)
        fresh = t2.build(new)
        for t, address, want in zip(
            tensors, addresses, (fresh.weight, fresh.scale, fresh.err, fresh.norm)
        ):
            # captured graphs hold these addresses
            self.assertEqual(t.data_ptr(), address)
            self.assertTrue(torch.equal(t.float(), want.float()))

    def test_interrupted_copy_is_safe(self):
        for seed in range(5):
            gen = torch.Generator().manual_seed(seed)
            for name, x, w in _cases(gen):
                for done in (0, 128, 640):
                    head = t2.build(_bf(torch.randn(1024, K, generator=gen) * 0.1))
                    with self.assertRaises(torch.OutOfMemoryError):
                        _rebuild_until(done, head, w)
                    full = _full(x, w)
                    got, keep = t2.reference(x, w, head)
                    with self.subTest(seed=seed, case=name, done=done):
                        self.assertTrue(bool(keep[:, done:].all()))
                        self.assertTrue(torch.equal(got.argmax(1), full.argmax(1)))


@unittest.skipUnless(
    torch.cuda.is_available()
    and "gfx1250" in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""),
    "needs gfx1250",
)
class TestKernels(unittest.TestCase):
    def test_matches_bf16_head(self):
        """At the served N: aiter picks its kernel by (M, N, K), among them one Gluon kernel for M = 17-32."""
        from aiter.tuned_gemm import tgemm

        gen = torch.Generator(device="cuda").manual_seed(0)
        w = _bf(torch.randn(248320, 2560, generator=gen, device="cuda") * 0.013)
        head = t2.build(w)
        stale = t2.TwoLevelHead(
            head.weight, head.scale, torch.full_like(head.err, t2.STALE_ERR), head.norm
        )
        for m in (1, 4, 8, 12, 16, 17, 20, 24, 28, 32, 48, 64):
            x = torch.randn(m, 2560, generator=gen, device="cuda") * 3
            x[: (m + 1) // 2] = w[: (m + 1) // 2].float() * 300
            x = _bf(x)
            full = tgemm.mm(x, w).float()
            with self.subTest(m=m):
                # every row recomputed, as while the copy is stale
                self.assertTrue(torch.equal(t2.two_level_logits(x, w, stale), full))
                got = t2.two_level_logits(x, w, head)
                kept = got != -INF
                self.assertTrue(torch.equal(got[kept], full[kept]))
                self.assertTrue(torch.equal(got.argmax(1), full.argmax(1)))

    def test_scan_error_is_within_the_bound(self):
        """Fails if the FP8 dot flushes subnormals: then add the flushed part of w' (and of x') to ``err``."""
        gen = torch.Generator(device="cuda").manual_seed(0)
        special, w = _subnormal_case(16384, 2560, gen)
        head = t2.build(w)
        for m in (4, 16, 24, 64):
            x = torch.randn(m, 2560, generator=gen, device="cuda") * 3
            x[1::4, 17] = 5000.0
            x = _bf(x)
            x[: len(special) : 2] = special[: len(x[: len(special) : 2])]
            c, _, xn, dn = t2.scan(x, head)
            with self.subTest(m=m):
                self.assertLessEqual(_scan_error(x, w, head, c, xn, dn), 1)


if __name__ == "__main__":
    unittest.main()
