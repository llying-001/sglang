"""SGLANG_OPT_SPEC_ARGMAX_IN_HEAD_DTYPE: EAGLE/MTP steps whose logits only an argmax reads skip the
FP32 copy. Same tokens from BF16 and FP32 logits; every other reader still gets FP32."""

import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import torch

if not torch.cuda.is_available():
    # The kernels run from their source in the Triton interpreter.
    os.environ["TRITON_INTERPRET"] = "1"

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.kernels.ops.gemm.lmhead_two_level import RowMax
from sglang.kernels.ops.speculative.draft_chain import draft_chain_postprocess
from sglang.kernels.ops.speculative.topk1 import draft_topk1_argmax_only
from sglang.srt.layers import logits_processor
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import argmax_dtype, eagle_utils, eagle_worker_common

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ROWS, HIDDEN, VOCAB, HEAD_ROWS = 4, 16, 37, 40
DRAFT_MODES = (ForwardMode.DECODE, ForwardMode.DRAFT_EXTEND_V2)
GREEDY = dict(all_greedy=True, any_greedy=True)


def _forward(mode, modes, *, with_buffer=True):
    """One LogitsProcessor call: its logits and the graph buffer it was given."""
    gen = torch.Generator().manual_seed(0)
    hidden = torch.randn((ROWS, HIDDEN), generator=gen).to(DEVICE, torch.bfloat16)
    head = torch.nn.Linear(HIDDEN, HEAD_ROWS, bias=False).requires_grad_(False)
    head.weight.copy_(torch.randn((HEAD_ROWS, HIDDEN), generator=gen))
    head.to(DEVICE, torch.bfloat16)
    select = torch.tensor([2, 0], device=DEVICE)
    rows = 2 if mode == ForwardMode.DRAFT_EXTEND_V2 else ROWS
    buffer = torch.empty((rows, VOCAB), dtype=torch.float32, device=DEVICE)
    ids = torch.zeros(ROWS, dtype=torch.int64, device=DEVICE)
    batch = ForwardBatch(
        forward_mode=mode,
        batch_size=ROWS,
        input_ids=ids,
        req_pool_indices=ids,
        seq_lens=ids + 1,
        out_cache_loc=ids,
        seq_lens_sum=ROWS,
        next_token_logits_buffer=buffer if with_buffer else None,
        spec_info=SimpleNamespace(select_index=select),
        capture_hidden_mode=CaptureHiddenMode.NULL,
    )
    batch.extend_seq_lens = ids + 1
    with published_topology():
        proc = LogitsProcessor(
            SimpleNamespace(vocab_size=VOCAB, final_logit_softcapping=None)
        )
        proc.head_dtype_modes = modes
        return proc(ids, hidden, head, batch).next_token_logits, buffer


class TestLogitsProcessor(CustomTestCase):
    def test_listed_modes_keep_the_head_dtype(self):
        for mode in (*DRAFT_MODES, ForwardMode.TARGET_VERIFY):
            for with_buffer in (True, False):
                with self.subTest(mode=mode, with_buffer=with_buffer):
                    want, _ = _forward(mode, (), with_buffer=with_buffer)
                    got, buffer = _forward(mode, (mode,), with_buffer=with_buffer)
                    self.assertEqual(want.dtype, torch.float32)
                    self.assertEqual(got.dtype, torch.bfloat16)
                    self.assertEqual(got.stride(1), 1)
                    self.assertTrue(torch.equal(got.float(), want))
                    # a captured size writes the shared buffer, not logits of its own
                    self.assertEqual(
                        got.untyped_storage().data_ptr()
                        == buffer.untyped_storage().data_ptr(),
                        with_buffer,
                    )

    def test_aiter_gemm_writes_the_shared_buffer(self):
        """The gfx1250 GEMM gets the buffer as ``out``, and only in the head's dtype."""
        outs = []

        def mm(hidden, weight, out=None):
            outs.append(out)
            result = hidden @ weight.T
            return result if out is None else out.copy_(result)

        mode = ForwardMode.TARGET_VERIFY
        want, _ = _forward(mode, ())
        with (
            mock.patch.object(logits_processor, "_aiter_lm_head_ok", lambda *_: True),
            mock.patch.object(
                logits_processor, "tgemm", SimpleNamespace(mm=mm), create=True
            ),
        ):
            fp32, _ = _forward(mode, ())
            got, buffer = _forward(mode, (mode,))
        self.assertIsNone(outs[0])
        self.assertEqual(outs[1].dtype, torch.bfloat16)
        self.assertEqual(outs[1].shape, (ROWS, HEAD_ROWS))
        self.assertEqual(outs[1].data_ptr(), buffer.data_ptr())
        self.assertEqual(got.data_ptr(), buffer.data_ptr())
        self.assertTrue(torch.equal(fp32, want))
        self.assertTrue(torch.equal(got.float(), want))

    def test_other_modes_stay_fp32(self):
        for mode, modes in (
            (ForwardMode.EXTEND, DRAFT_MODES),
            (ForwardMode.DECODE, (ForwardMode.TARGET_VERIFY,)),
        ):
            logits, _ = _forward(mode, modes)
            self.assertEqual(logits.dtype, torch.float32, mode)


class TestDraftArgmax(CustomTestCase):
    def test_same_tokens_as_fp32(self):
        gen = torch.Generator().manual_seed(1)
        for vocab in (5, 8192, 20000):
            # few distinct values: ties within and across the kernel's 8192 blocks
            logits = torch.randint(-3, 3, (5, vocab), generator=gen).to(torch.bfloat16)
            logits[1] = -float("inf")
            logits[2, vocab - 1] = float("nan")
            logits[3] = float("nan")
            logits = logits.to(DEVICE)
            _, want = draft_topk1_argmax_only(logits.float())
            _, got = draft_topk1_argmax_only(logits)
            self.assertTrue(torch.equal(got, want), vocab)
            tokens = []
            for x in (logits, logits.float()):
                positions = torch.arange(5, device=DEVICE)
                chain = torch.zeros((5, 3), dtype=torch.int64, device=DEVICE)
                draft_chain_postprocess(x, positions, chain, 1)
                tokens.append(torch.cat([chain.flatten(), positions]))
            self.assertTrue(torch.equal(*tokens), vocab)


class TestBinding(CustomTestCase):
    def _bind(self, *, topk=1, tp=1, rejection=False, canary=None, head=None, on=True):
        target = SimpleNamespace(greedy_head=head, head_dtype_modes=())
        draft = SimpleNamespace(greedy_head=head, head_dtype_modes=())
        envs = SimpleNamespace(
            SGLANG_OPT_SPEC_ARGMAX_IN_HEAD_DTYPE=SimpleNamespace(get=lambda: on),
            SGLANG_OPT_SPEC_FUSED_CHAIN_VERIFY=SimpleNamespace(get=lambda: True),
        )
        spec = SimpleNamespace(speculative_use_rejection_sampling=rejection)
        with (
            mock.patch.object(argmax_dtype, "envs", envs),
            mock.patch.object(argmax_dtype, "is_hip", lambda: True),
            mock.patch.object(argmax_dtype, "get_spec", lambda: spec),
            mock.patch.object(
                argmax_dtype, "get_parallel", lambda: SimpleNamespace(tp_size=tp)
            ),
            mock.patch(
                "sglang.srt.speculative.greedy_lm_head.head_and_processor",
                lambda model: (None, model),
            ),
        ):
            argmax_dtype.bind_argmax_in_head_dtype(
                target_runner=SimpleNamespace(model=target, canary_manager=canary),
                draft_runner=SimpleNamespace(model=draft, canary_manager=None),
                topk=topk,
            )
        return target.head_dtype_modes, draft.head_dtype_modes

    def test_bind(self):
        verify = (ForwardMode.TARGET_VERIFY,)
        self.assertEqual(self._bind(), (verify, DRAFT_MODES))
        # the two-precision head has an argmax-only verify graph of its own
        self.assertEqual(self._bind(head=object()), ((), DRAFT_MODES))
        for off in (
            dict(on=False),
            dict(topk=4),
            dict(tp=2),
            dict(rejection=True),
            dict(canary=object()),
        ):
            self.assertEqual(self._bind(**off), ((), ()), off)


class _Stop(Exception):
    pass


class TestVerifyReaders(CustomTestCase):
    """run_eagle_verify up to its accept, with the forward's logits in BF16."""

    def _run(
        self,
        *,
        facts,
        logprob=False,
        fused=True,
        post=None,
        layout=None,
        row_max=None,
        hip=True,
        rejection=False,
    ):
        seen = {}
        logits = torch.randn(4, 9).to(torch.bfloat16)
        output = LogitsProcessorOutput(
            next_token_logits=logits, next_token_logits_layout=layout
        )
        if row_max is not None:
            logits = row_max.to_logits()
            output = LogitsProcessorOutput(None, argmax_only=True, row_max=row_max)
        batch = SimpleNamespace(
            spec_info=SimpleNamespace(),
            seq_lens=[1],
            input_ids=None,
            out_cache_loc=None,
            forward_mode=ForwardMode.DECODE,
            sampling_info=SimpleNamespace(facts=SamplingFacts(**facts)),
            return_logprob=logprob,
            mamba_track_indices=None,
        )

        def adjust(out, **_):
            seen["adjust"] = getattr(out.next_token_logits, "dtype", None)
            return out.next_token_logits, batch.sampling_info

        verify = SimpleNamespace(needs_host_tree=False, watermark=None, adjust=adjust)
        runner = SimpleNamespace(
            attn_backend=SimpleNamespace(verify_mask=None),
            sampling_pipeline=SimpleNamespace(bind_verify=lambda *a: verify),
        )
        worker = SimpleNamespace(
            model_runner=runner,
            forward_batch_generation=lambda **_: SimpleNamespace(logits_output=output),
        )

        def accept(name):
            def run(*args, **_):
                seen[name] = next(
                    (a for a in args if isinstance(a, torch.Tensor)), None
                )
                if name == "fused" and not fused:
                    return None
                raise _Stop

            return run

        c = eagle_worker_common
        spec = SimpleNamespace(speculative_use_rejection_sampling=rejection)
        with (
            mock.patch.object(argmax_dtype, "get_spec", lambda: spec),
            mock.patch.multiple(eagle_utils, _is_hip=hip, _is_cpu=False, _is_xpu=False),
            mock.patch.object(c, "record_stream_for_v2_verify", lambda *a: None),
            mock.patch.object(c, "record_stream_each", lambda *a: None),
            mock.patch.object(c, "VerifyRows", mock.MagicMock()),
            mock.patch.object(c, "eagle_prepare_for_verify", lambda *a: (None, False)),
            mock.patch.object(c, "fused_chain_verify_enabled", lambda: True),
            mock.patch.object(c, "fused_chain_greedy_verify", accept("fused")),
            mock.patch.object(c, "accept_draft_tree", accept("stock")),
            mock.patch.object(torch, "get_device_module", lambda *_: mock.MagicMock()),
            self.assertRaises(_Stop),
        ):
            c.run_eagle_verify(
                batch,
                speculative_runtime_hooks=None,
                target_worker=worker,
                req_to_token_pool=None,
                token_to_kv_pool_allocator=mock.MagicMock(),
                plan_stream=None,
                plan_stream_ctx=nullcontext(),
                topk=1,
                num_draft_tokens=4,
                device="cpu",
                finalize_tree_path=True,
                post_verify_graphs=post,
            )
        for name in ("fused", "stock"):
            if seen.get(name) is not None:
                self.assertTrue(torch.equal(seen[name].float(), logits.float()))
                seen[name] = seen[name].dtype
        seen["output"] = getattr(output.next_token_logits, "dtype", None)
        return seen

    def test_greedy_chain_reads_bf16(self):
        bf16 = torch.bfloat16
        self.assertEqual(
            self._run(facts=GREEDY), dict(adjust=bf16, fused=bf16, output=bf16)
        )

    def test_sampled_rows_that_commit_the_argmax_read_bf16(self):
        """ROCm without rejection sampling accepts greedily at any temperature."""
        bf16 = torch.bfloat16
        for facts in (dict(), dict(any_greedy=True), dict(need_top_p=True)):
            self.assertEqual(
                self._run(facts=facts), dict(adjust=bf16, fused=bf16, output=bf16)
            )

    def test_every_other_reader_gets_fp32(self):
        fp32 = torch.float32
        for name, kw in {
            "sampled": dict(facts=dict(), hip=False),
            "one sampled row": dict(facts=dict(any_greedy=True), hip=False),
            "rejection sampling": dict(facts=dict(), rejection=True),
            "sampled, logprobs": dict(facts=dict(), logprob=True),
            "sampled, penalties": dict(facts=dict(penalties=True)),
            "logprobs": dict(facts=GREEDY, logprob=True),
            "grammar": dict(facts={**GREEDY, "grammar": True}),
            "penalties": dict(facts={**GREEDY, "penalties": True}),
            "logit bias": dict(facts={**GREEDY, "logit_bias": True}),
            "post-verify graphs": dict(
                facts=GREEDY, post=SimpleNamespace(run=lambda **_: None)
            ),
        }.items():
            with self.subTest(name):
                self.assertEqual(
                    self._run(**kw), dict(adjust=fp32, fused=fp32, output=fp32)
                )

    def test_declined_fused_verify_gets_fp32(self):
        bf16, fp32 = torch.bfloat16, torch.float32
        self.assertEqual(
            self._run(facts=GREEDY, fused=False),
            dict(adjust=bf16, fused=bf16, stock=fp32, output=fp32),
        )

    def test_row_max_instead_of_logits(self):
        """The fused verify takes it as it is; the stock accept and the post-verify
        graphs get logits with the same argmax, still marked."""
        fp32 = torch.float32
        row_max = RowMax(
            torch.tensor([[1.0, 2.0], [3.0, 3.0]]), torch.tensor([[4, 40], [31, 32]])
        )
        self.assertEqual(
            self._run(facts=GREEDY, row_max=row_max),
            dict(adjust=None, fused=None, output=None),
        )
        self.assertEqual(
            self._run(facts=GREEDY, row_max=row_max, fused=False),
            dict(adjust=None, fused=None, stock=fp32, output=fp32),
        )
        post = SimpleNamespace(run=lambda **_: None)
        self.assertEqual(
            self._run(facts=GREEDY, row_max=row_max, post=post),
            dict(adjust=fp32, fused=fp32, output=fp32),
        )
        self.assertEqual(row_max.to_logits().argmax(1).tolist(), [40, 31])

    def test_vocab_shards_keep_their_dtype(self):
        got = self._run(facts=dict(), layout=object())
        self.assertEqual(got["output"], torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
