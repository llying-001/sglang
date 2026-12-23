"""Two-precision greedy LM head: the row filter never drops the argmax, also while the copy is being rebuilt; nothing
but an argmax reads its logits; on gfx1250 its values are the BF16 head's. Without a GPU the kernels run in Triton's
interpreter, whose accumulation order is not the hardware's: it checks indexing, masks and the bound, not the bits."""

import os
import unittest
from types import SimpleNamespace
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


def _borrow(cls, methods, **fields):
    """An object with ``fields`` and these methods of ``cls``."""
    obj = SimpleNamespace(**fields)
    for name in methods:
        setattr(obj, name, getattr(cls, name).__get__(obj))
    return obj


class TestBinding(unittest.TestCase):
    """From the first write of a weight update until the copy is rebuilt the path is off,
    captured graphs included."""

    def _bound(self):
        from sglang.srt.speculative import greedy_lm_head as g

        w = _bf(torch.randn(256, K, generator=torch.Generator().manual_seed(0)))
        lm_head = SimpleNamespace(weight=torch.nn.Parameter(w, requires_grad=False))
        head = t2.build(w)
        procs = [
            SimpleNamespace(greedy_head=head, verify_lm_head=None) for _ in range(2)
        ]
        binding = g.GreedyHeadBinding(head, tuple((lm_head, p) for p in procs))
        patcher = mock.patch.object(g, "_unsupported", lambda *_: None)
        patcher.start()
        self.addCleanup(patcher.stop)
        return g, binding, lm_head

    def _worker(self, binding):
        """The scheduler's draft worker, as far as weight updates call it."""
        from sglang.srt.speculative import eagle_worker_v2 as v2

        updates = ("invalidate_weight_copies", "refresh_weight_copies")
        draft = _borrow(
            v2.EagleDraftWorker, updates, greedy_head=binding, draft_lm_head_nvfp4=False
        )
        return _borrow(v2.EAGLEWorkerV2, updates, _draft_worker=draft)

    def _draft_graphs(self, binding):
        """Both draft graph runners, captured with the binding's copy; whether each may replay."""
        from sglang.srt.speculative import (
            eagle_draft_cuda_graph_runner,
            eagle_draft_extend_cuda_graph_runner,
        )

        runners = [
            _borrow(
                cls,
                ("can_run_graph",),
                _captured_greedy_head=binding.head,
                require_mlp_tp_gather=False,
                require_mlp_sync=False,
                disable_padding=False,
                max_bs=8,
            )
            for cls in (
                eagle_draft_cuda_graph_runner.EAGLEDraftCudaGraphRunner,
                eagle_draft_extend_cuda_graph_runner.EAGLEDraftExtendCudaGraphRunner,
            )
        ]
        batch = SimpleNamespace(spec_info=None, batch_size=2, seq_lens=torch.ones(2))
        return lambda: [runner.can_run_graph(batch) for runner in runners]

    def test_update(self):
        _, binding, lm_head = self._bound()
        worker, graphs = self._worker(binding), self._draft_graphs(binding)
        self.assertEqual(graphs(), [True, True])
        worker.invalidate_weight_copies()
        lm_head.weight.mul_(3)
        self.assertTrue(binding.head.stale)
        self.assertEqual(graphs(), [False, False])
        self.assertIsNone(worker.refresh_weight_copies())
        self.assertTrue(torch.equal(binding.head.err, t2.build(lm_head.weight).err))
        self.assertFalse(binding.head.stale)
        self.assertEqual(graphs(), [True, True])

    def test_failed_rebuild(self):
        """The path stays off and the reply says so, until an update does rebuild the copy."""
        g, binding, lm_head = self._bound()
        worker, graphs = self._worker(binding), self._draft_graphs(binding)
        worker.invalidate_weight_copies()
        lm_head.weight.mul_(3)
        with (
            mock.patch.object(t2, "rebuild_", side_effect=torch.OutOfMemoryError("x")),
            self.assertLogs(g.logger, "ERROR"),
        ):
            note = worker.refresh_weight_copies()
        self.assertIn("could not be rebuilt (OutOfMemoryError", note)
        self.assertTrue(binding.head.stale)
        self.assertEqual(graphs(), [False, False])
        self.assertIsNone(worker.refresh_weight_copies())
        self.assertTrue(torch.equal(binding.head.err, t2.build(lm_head.weight).err))
        self.assertEqual(graphs(), [True, True])

    def test_no_copy(self):
        worker = self._worker(None)
        worker.invalidate_weight_copies()
        self.assertIsNone(worker.refresh_weight_copies())
        worker._draft_worker = None
        worker.invalidate_weight_copies()
        self.assertIsNone(worker.refresh_weight_copies())

    def test_head_no_longer_shared(self):
        g, binding, _ = self._bound()
        other = SimpleNamespace(weight=binding.models[0][0].weight.clone())
        binding.models = (binding.models[0], (other, binding.models[1][1]))
        with self.assertLogs(g.logger, "ERROR"):
            self.assertIn("off", binding.refresh())
        self.assertTrue(binding.head.stale)


class TestMarker(unittest.TestCase):
    """Logits with ruled out columns are marked, and only an argmax takes them."""

    def _forward(
        self, *, rows=4, buffer_dtype=torch.float32, verify_lm_head=None, stale=False
    ):
        from sglang.srt.layers.logits_processor import LogitsProcessor
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import (
            CaptureHiddenMode,
            ForwardMode,
        )
        from sglang.test.test_utils import published_topology

        gen = torch.Generator().manual_seed(0)
        w = _bf(torch.randn(256, K, generator=gen))
        lm_head = torch.nn.Linear(K, 256, bias=False).requires_grad_(False)
        lm_head.weight = torch.nn.Parameter(w, requires_grad=False)
        ids = torch.zeros(rows, dtype=torch.int64)
        batch = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=rows,
            input_ids=ids,
            req_pool_indices=ids,
            seq_lens=ids + 1,
            out_cache_loc=ids,
            seq_lens_sum=rows,
            next_token_logits_buffer=torch.empty((rows, 256), dtype=buffer_dtype),
            capture_hidden_mode=CaptureHiddenMode.NULL,
        )
        with (
            published_topology(),
            mock.patch.object(
                t2,
                "two_level_logits",
                lambda x, w, head, out: t2.reference(x, w, head)[0],
            ),
        ):
            proc = LogitsProcessor(
                SimpleNamespace(vocab_size=256, final_logit_softcapping=None)
            )
            proc.greedy_head, proc.greedy_head_is_draft = t2.build(w), True
            proc.greedy_head.stale = stale
            proc.verify_lm_head = verify_lm_head
            x = _bf(torch.randn(rows, K, generator=gen))
            return proc(ids, x, lm_head, batch)

    def test_forward_marks_its_output(self):
        out = self._forward()
        self.assertTrue(out.argmax_only)
        self.assertTrue(bool((out.next_token_logits == -INF).any()))
        # the full head: too many rows, a buffer of another dtype, a verify head bound later,
        # weights being updated
        for kw in (
            dict(rows=t2.MAX_M + 1),
            dict(buffer_dtype=torch.bfloat16),
            dict(verify_lm_head=object()),
            dict(stale=True),
        ):
            out = self._forward(**kw)
            self.assertFalse(out.argmax_only, kw)
            self.assertFalse(bool((out.next_token_logits == -INF).any()), kw)

    def test_readers(self):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.sampling.sampling_batch_info import SamplingFacts
        from sglang.srt.sampling.sampling_pipeline import SamplingPipeline, VerifyStep

        def step(logprob=False, **facts):
            info = SimpleNamespace(
                facts=SamplingFacts(all_greedy=True, any_greedy=True, **facts),
                penalties=None,
            )
            batch = SimpleNamespace(
                sampling_info=info,
                forward_mode=ForwardMode.TARGET_VERIFY,
                return_logprob=logprob,
            )
            return VerifyStep(batch=batch, rows=None, watermark=None)

        out = LogitsProcessorOutput(torch.zeros(2, 4), argmax_only=True)
        logits, _ = step().adjust(out, host_tree=None, barrier=None)
        self.assertIs(logits, out.next_token_logits)
        step().commit(mock.Mock(), logits_output=out)
        with self.assertRaisesRegex(RuntimeError, "full logits"):
            step(penalties=True).adjust(out, host_tree=None, barrier=None)
        with self.assertRaisesRegex(RuntimeError, "full logits"):
            step(logprob=True).commit(mock.Mock(), logits_output=out)
        with self.assertRaisesRegex(RuntimeError, "full logits"):
            SamplingPipeline(sampler=None, watermark=None).sample(
                out, SimpleNamespace(), observer=None, graph_token_ids=None
            )

    def test_sampled_accept(self):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.sampling.sampling_batch_info import SamplingFacts
        from sglang.srt.speculative import eagle_utils

        with (
            mock.patch.object(eagle_utils, "_verify_uses_greedy", lambda **_: False),
            mock.patch.object(
                eagle_utils,
                "get_spec",
                lambda: SimpleNamespace(speculative_use_rejection_sampling=False),
            ),
            self.assertRaisesRegex(RuntimeError, "full logits"),
        ):
            eagle_utils._tree_accept(
                verify_input=SimpleNamespace(draft_token_num=4),
                batch=SimpleNamespace(device="cpu", seq_lens=[1]),
                logits_output=LogitsProcessorOutput(
                    torch.zeros(4, 8), argmax_only=True
                ),
                next_token_logits=torch.zeros(4, 8),
                vocab_shard=None,
                sampling_info=SimpleNamespace(facts=SamplingFacts()),
                candidates=None,
                uno_target_max_top_k=None,
                watermark=False,
                simulated_acc_len=None,
                simulated_acc_len_rng=None,
                sparse_bonus_argmax=False,
                local_keys=None,
            )


class TestRouting(unittest.TestCase):
    """Which batches may lose their full logits."""

    def _verify(
        self,
        *,
        facts=None,
        logprob=False,
        spec=None,
        head=SimpleNamespace(stale=False),
        verify_lm_head=None,
    ):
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
                SimpleNamespace(greedy_head=head, verify_lm_head=verify_lm_head), batch
            )

    def test_verify(self):
        greedy = dict(all_greedy=True, any_greedy=True)
        self.assertTrue(self._verify())
        self.assertFalse(self._verify(head=None))
        self.assertFalse(self._verify(head=SimpleNamespace(stale=True)))
        self.assertFalse(self._verify(logprob=True))
        self.assertFalse(self._verify(verify_lm_head=object()))
        # one sampled row among greedy ones
        self.assertFalse(self._verify(facts=dict(any_greedy=True)))
        for stage in (
            "grammar",
            "watermark",
            "penalties",
            "logit_bias",
            "custom_logit_processor",
            "sanitize",
        ):
            self.assertFalse(self._verify(facts={**greedy, stage: True}), stage)
        self.assertFalse(
            self._verify(spec=dict(speculative_use_rejection_sampling=True))
        )
        self.assertFalse(
            self._verify(spec=dict(speculative_accept_threshold_single=0.5))
        )

    def test_draft_modes(self):
        from sglang.srt.layers.logits_processor import LogitsProcessor
        from sglang.srt.model_executor.forward_mode import ForwardMode

        for stale in (False, True):
            proc = SimpleNamespace(
                greedy_head=SimpleNamespace(stale=stale),
                greedy_head_is_draft=True,
                verify_lm_head=None,
            )
            for mode, want in (
                (ForwardMode.DECODE, not stale),
                (ForwardMode.DRAFT_EXTEND_V2, not stale),
                (ForwardMode.EXTEND, False),
            ):
                got = LogitsProcessor._batch_argmax_only(
                    proc, SimpleNamespace(forward_mode=mode)
                )
                self.assertEqual(got, want, (mode, stale))

    def test_captured_verify_formats(self):
        """Capture takes the format it is recording; a replay the batch's, or the full one once the copy is off."""
        from sglang.srt.layers import logits_processor as lp
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.model_executor.runner import decode_cuda_graph_runner as dec
        from sglang.srt.model_executor.runner_utils import capture_mode

        # a disk update may capture again before the copy is rebuilt: both formats, as ever
        proc = SimpleNamespace(
            greedy_head=SimpleNamespace(stale=True),
            greedy_head_is_draft=False,
            verify_lm_head=None,
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        with mock.patch.object(capture_mode, "is_capture_mode", True):
            for variant in lp.VERIFY_GREEDY_HEAD_VARIANTS:
                with mock.patch.object(
                    capture_mode, "_capture_logits_variant", variant
                ):
                    self.assertEqual(
                        lp.LogitsProcessor._batch_argmax_only(proc, batch),
                        variant == lp.VERIFY_ARGMAX_ONLY,
                    )
        for needs in (True, False):
            runner = SimpleNamespace(
                _greedy_head_processor=SimpleNamespace(
                    verify_needs_argmax_only=lambda _: needs
                )
            )
            self.assertEqual(
                dec.DecodeCudaGraphRunner._resolve_logits_variant(runner, batch),
                lp.VERIFY_ARGMAX_ONLY if needs else lp.VERIFY_FULL_LOGITS,
            )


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
