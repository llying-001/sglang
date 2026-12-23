"""Two-precision greedy LM head: the row filter never drops the argmax (CPU), kernels match the BF16 head (gfx1250)."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.gemm import lmhead_two_level as t2

K = 256


def _bf(t):
    return t.to(torch.bfloat16)


def _full(x, w):
    return _bf(x.float() @ w.float().T).float()


def _cases(gen):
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
    yield "exact ties", _bf(randn(8, K) * 3), w[torch.randint(0, 40, (n,), generator=gen)]
    yield "wide row norms", _bf(randn(8, K)), _bf(w.float() * torch.exp(randn(n, 1) * 3))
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
        for seed in range(40):
            gen = torch.Generator().manual_seed(seed)
            for name, x, w in _cases(gen):
                with self.subTest(seed=seed, case=name):
                    head = t2.build(w)
                    got, keep = t2.reference(x, w, head)
                    full = _full(x, w)
                    ties = full == full.amax(1, keepdim=True)
                    self.assertTrue(bool((keep | ~ties).all()), "a maximal row was dropped")
                    self.assertTrue(torch.equal(got.argmax(1), full.argmax(1)))

    def test_bound_holds_elementwise(self):
        for seed in range(10):
            gen = torch.Generator().manual_seed(100 + seed)
            for name, x, w in _cases(gen):
                head = t2.build(w)
                (q1, q2), (s1, s2), xn, dn = t2.quantize_hidden(x)
                wq = head.weight.float()
                c = (q1.float() @ wq.T) * s1[:, None] + (q2.float() @ wq.T) * s2[:, None]
                c = c * head.scale[None]
                e = xn[:, None] * head.err[None] + dn[:, None] * head.norm[None]
                exact = x.double() @ w.double().T
                with self.subTest(seed=seed, case=name):
                    self.assertTrue(bool(((c - exact).abs() <= e + t2.BOUND_TINY).all()))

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

    def test_nan_keeps_row(self):
        gen = torch.Generator().manual_seed(0)
        w = _bf(torch.randn(256, K, generator=gen))
        x = _bf(torch.randn(3, K, generator=gen))
        x[1, 5] = float("nan")
        _, keep = t2.reference(x, w, t2.build(w))
        self.assertTrue(bool(keep[1].all()))


class TestRouting(unittest.TestCase):
    """Which batches may lose their full logits."""

    def _verify(self, *, facts=None, logprob=False, spec=None, head=object()):
        from sglang.srt.layers import logits_processor as lp
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.sampling.sampling_batch_info import SamplingFacts

        facts = SamplingFacts(**(facts or dict(all_greedy=True, any_greedy=True)))
        batch = SimpleNamespace(
            sampling_info=SimpleNamespace(facts=facts),
            forward_mode=ForwardMode.TARGET_VERIFY,
            return_logprob=logprob,
        )
        spec = SimpleNamespace(
            **{
                "speculative_use_rejection_sampling": False,
                "speculative_accept_threshold_single": 1.0,
                "speculative_accept_threshold_acc": 1.0,
                **(spec or {}),
            }
        )
        with mock.patch.object(lp, "get_spec", lambda: spec):
            return lp.LogitsProcessor.verify_needs_argmax_only(
                SimpleNamespace(greedy_head=head), batch
            )

    def test_verify(self):
        greedy = dict(all_greedy=True, any_greedy=True)
        self.assertTrue(self._verify())
        self.assertFalse(self._verify(head=None))
        self.assertFalse(self._verify(logprob=True))
        self.assertFalse(self._verify(facts=dict(any_greedy=True)))
        for stage in ("grammar", "watermark", "penalties", "logit_bias"):
            self.assertFalse(self._verify(facts={**greedy, stage: True}), stage)
        self.assertFalse(self._verify(spec=dict(speculative_use_rejection_sampling=True)))
        self.assertFalse(self._verify(spec=dict(speculative_accept_threshold_single=0.5)))

    def test_draft_modes(self):
        from sglang.srt.layers.logits_processor import LogitsProcessor
        from sglang.srt.model_executor.forward_mode import ForwardMode

        proc = SimpleNamespace(greedy_head=object(), greedy_head_is_draft=True)
        for mode, want in (
            (ForwardMode.DECODE, True),
            (ForwardMode.DRAFT_EXTEND_V2, True),
            (ForwardMode.EXTEND, False),
        ):
            got = LogitsProcessor._batch_argmax_only(
                proc, SimpleNamespace(forward_mode=mode)
            )
            self.assertEqual(got, want, mode)


@unittest.skipUnless(
    torch.cuda.is_available()
    and "gfx1250" in getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""),
    "needs gfx1250",
)
class TestKernels(unittest.TestCase):
    def test_matches_bf16_head(self):
        from aiter.ops import tgemm

        for m in (1, 2, 3, 4, 8, 12, 16, 32, 64):
            gen = torch.Generator().manual_seed(m)
            w = _bf(torch.randn(16384, 2560, generator=gen) * 0.013).cuda()
            x = _bf(torch.randn(m, 2560, generator=gen) * 3)
            x[: (m + 1) // 2] = _bf(w[: (m + 1) // 2].float().cpu() * 300)
            x = x.cuda()
            full = tgemm.mm(x, w).float()
            got = t2.two_level_logits(x, w, t2.build(w))
            kept = got != float("-inf")
            with self.subTest(m=m):
                self.assertTrue(torch.equal(got[kept], full[kept]))
                self.assertTrue(torch.equal(got.argmax(1), full.argmax(1)))


if __name__ == "__main__":
    unittest.main()
