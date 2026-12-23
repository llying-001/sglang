"""SGLANG_OPT_SPEC_STATIC_DRAFT_LOOP: the captured top-k-1 draft loop over the graph
runner's fixed buffers (kernels/ops/speculative/draft_chain.py) feeds every draft
forward the same inputs, and leaves the same outputs and buffers, as the stock loop.

Without a GPU the Triton kernels run in Triton's interpreter, so the CPU run
executes the same kernel source."""

import os

import torch

if not torch.cuda.is_available():
    os.environ["TRITON_INTERPRET"] = "1"

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.kernels.ops.gemm.lmhead_two_level import REFINE_BN, RowMax
from sglang.kernels.ops.speculative.draft_chain import (
    DraftLoopBuffers,
    draft_chain_postprocess,
)
from sglang.kernels.ops.speculative.topk1 import draft_topk1_postprocess
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative import eagle_draft_cuda_graph_runner as draft_graph
from sglang.srt.speculative import eagle_worker_v2 as worker_v2
from sglang.srt.speculative.eagle_megakernel import STOCK_EAGLE_DRAFT_RUNTIME
from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HIDDEN = 8
MAX_BS = 4
CAPTURE_BS = [1, 2, 4]


def _logits(generator, rows, vocab, nan=False):
    """Coarse values, so most rows have exact ties, some across the 8192 blocks."""
    logits = torch.randint(
        -6, 7, (rows, vocab), generator=generator, dtype=torch.float32
    )
    if nan:
        logits[torch.rand((rows, vocab), generator=generator) < 0.01] = float("nan")
    return logits.to(DEVICE)


class TestDraftChainPostprocess(CustomTestCase):
    def test_equals_the_stock_ops(self):
        generator = torch.Generator().manual_seed(0)
        for vocab in (5, 8192, 20000):
            for bs in (1, 2, 3, 4, 7):
                for steps in (2, 3, 5):
                    for with_mrope in (False, True):
                        self._check(generator, vocab, bs, steps, with_mrope)

    def _check(self, generator, vocab, bs, steps, with_mrope):
        logits = _logits(generator, bs, vocab, nan=bs % 2 == 0)
        start = torch.randint(0, 2**40, (bs,), generator=generator).to(DEVICE)
        # a view of a wider buffer, as the runner's [3, max_bs]
        wide = torch.randint(0, 2**40, (3, bs + 3), generator=generator).to(DEVICE)
        want_pos, got_pos = start.clone(), start.clone()
        want_wide, got_wide = wide.clone(), wide.clone()
        want_tok = torch.full((bs, steps), -7, dtype=torch.int64, device=DEVICE)
        got_tok = want_tok.clone()
        for column in range(1, steps):
            is_last = column == steps - 1
            want = draft_topk1_postprocess(logits, want_pos, want_tok, column)
            if with_mrope:
                want_wide[:, :bs].add_(1)
            if is_last:
                want_pos.sub_(steps - 1)
            got = draft_chain_postprocess(
                logits,
                got_pos,
                got_tok,
                column,
                mrope=got_wide[:, :bs] if with_mrope else None,
                position_delta=2 - steps if is_last else 1,
            )
            for a, b in zip(want, got):
                self.assertEqual(a.dtype, b.dtype)
                self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(want_pos, got_pos))
            self.assertTrue(torch.equal(want_wide, got_wide))
            self.assertTrue(torch.equal(want_tok, got_tok))
        self.assertTrue(torch.equal(got_pos, start))


class _DraftModel:
    """The draft runner: records what every forward reads and answers with logits
    and hidden states that depend on all of it."""

    def __init__(self, vocab, mrope, row_max=False):
        self.row_max = row_max
        self.model_config = SimpleNamespace(model_is_mrope=mrope, vocab_size=vocab)
        self.canary_manager = None
        self.device = DEVICE
        self.device_timer = None
        self.capture_tail_hooks = []
        self.spec_algorithm = SimpleNamespace(is_standalone=lambda: False)
        self.runner_ids = SimpleNamespace(bind_runner_slots=lambda fb: None)
        self.model = None
        self.seen = []

    def forward(self, fb):
        read = {
            "input_ids": fb.input_ids,
            "positions": fb.positions,
            "out_cache_loc": fb.out_cache_loc,
            "req_pool_indices": fb.req_pool_indices,
            "seq_lens": fb.seq_lens,
            "hidden_states": fb.spec_info.hidden_states,
        }
        if self.model_config.model_is_mrope:
            read["mrope_positions"] = fb.mrope_positions
        assert fb.out_cache_loc.is_contiguous()
        self.seen.append({k: v.clone().cpu() for k, v in read.items()})
        seed = sum(
            int((v.double() * torch.arange(1, v.numel() + 1).view(v.shape)).sum())
            for v in self.seen[-1].values()
        )
        generator = torch.Generator().manual_seed(seed % 2**31)
        rows = fb.input_ids.shape[0]
        logits, row_max = _logits(generator, rows, self.model_config.vocab_size), None
        if self.row_max:
            # what a two-precision lm_head leaves instead of logits
            blocks = logits.view(rows, -1, REFINE_BN)
            first = blocks.argmax(2) + torch.arange(0, logits.shape[1], REFINE_BN).to(
                DEVICE
            )
            logits, row_max = None, RowMax(blocks.amax(2), first.int())
        return SimpleNamespace(
            logits_output=LogitsProcessorOutput(
                next_token_logits=logits,
                argmax_only=self.row_max,
                row_max=row_max,
                hidden_states=torch.randn(rows, HIDDEN, generator=generator).to(DEVICE),
            )
        )


class _RecordedGraphs:
    """A graph backend whose replay reruns the captured callable, on the runner's
    fixed buffers, as a graph replays its ops."""

    cache_loc_dtype = torch.int64

    def __init__(self):
        self.graphs = {}

    def capture_one(self, key, run_once, **_):
        run_once()  # warm-up
        self.graphs[key] = run_once
        run_once()

    def replay(self, key, forward_batch):
        return self.graphs[key]()


def _worker(model, steps):
    worker = object.__new__(worker_v2.EagleDraftWorker)
    worker.topk = 1
    worker.device = DEVICE
    worker.speculative_num_steps = steps
    worker.speculative_num_draft_tokens = steps + 1
    worker.hot_token_id = None
    worker.index_share_for_mtp_iteration = False
    worker.seed_dsa_topk_from_draft_extend = False
    worker.draft_runner = model
    worker.draft_attn_backend = SimpleNamespace(
        attn_backends=[SimpleNamespace() for _ in range(steps)],
        init_forward_metadata_out_graph=lambda fb, in_capture=False: None,
        init_forward_metadata_in_graph=lambda fb: None,
    )
    worker._rebuild_topk1_chain_buffers()
    return worker


def _runner(worker, *, static):
    """The draft graph runner over fresh buffers, captured at CAPTURE_BS."""
    model, steps = worker.draft_runner, worker.speculative_num_steps
    runner = object.__new__(draft_graph.EAGLEDraftCudaGraphRunner)
    runner.eagle_worker = worker
    runner.model_runner = model
    runner.device = DEVICE
    runner.draft_attn_backend = runner.attn_backend = worker.draft_attn_backend
    runner.deepep_adapter = SimpleNamespace(
        replay=lambda: None, capture=lambda is_extend_in_batch: None
    )
    runner.draft_runtime = STOCK_EAGLE_DRAFT_RUNTIME
    runner.backend = _RecordedGraphs()
    runner.model_context = __import__("contextlib").nullcontext
    runner.require_mlp_tp_gather = runner.require_attn_tp_gather = False
    runner.require_gathered_buffer = False
    runner.attn_dp_size = 1
    runner.capture_bs, runner.max_bs = CAPTURE_BS, MAX_BS
    runner.captured_req_width, runner.topk = 1, 1
    runner.max_num_token = MAX_BS
    runner.speculative_num_steps = steps
    runner.seq_len_fill_value = 1
    runner.extend_seq_lens_cpu = [1] * MAX_BS
    runner.temperatures = torch.ones((MAX_BS, 1), device=DEVICE)
    runner.top_ks = torch.ones((MAX_BS,), dtype=torch.int32, device=DEVICE)
    runner.make_draft_step_fold = None
    runner.draft_step_folds = []
    runner._resolve_attention_variant = lambda fb, bs: None

    def zeros(*shape, dtype=torch.int64):
        return torch.zeros(shape, dtype=dtype, device=DEVICE)

    runner.buffers = SimpleNamespace(
        input_ids=zeros(MAX_BS),
        req_pool_indices=zeros(MAX_BS),
        out_cache_loc=zeros(MAX_BS * steps),
        positions=zeros(MAX_BS),
        mrope_positions=zeros(3, MAX_BS),
        rids_int=None,
        bootstrap_room_ids_int=None,
        seq_lens=zeros(MAX_BS) + 1,
        seq_lens_cpu=torch.ones(MAX_BS, dtype=torch.int64),
        extend_seq_lens=zeros(MAX_BS, dtype=torch.int32) + 1,
        topk_p=zeros(MAX_BS, 1, dtype=torch.float32),
        topk_index=zeros(MAX_BS, 1),
        draft_probs=None,
        sampling_seeds=None,
        hidden_states=zeros(MAX_BS, HIDDEN, dtype=torch.float32),
        global_num_tokens_gpu=None,
        global_num_tokens_for_logprob_gpu=None,
        dsa_seed_topk=None,
    )
    with patch.object(
        worker_v2.EagleDraftWorker,
        "can_use_static_draft_loop",
        lambda self, max_bs: static,
    ):
        runner._init_static_draft_loop()
    assert (runner._draft_loop is not None) == static
    with patch.object(
        draft_graph,
        "maybe_flashinfer_autotune_speculative_draft",
        lambda *args, **kwargs: None,
    ):
        for bs in CAPTURE_BS:
            runner.capture_one_shape(bs, forward=None)
    model.seen.clear()
    return runner


def _round(generator, raw_bs, steps, mrope, relay, runner):
    """One round's forward batch. ``relay``: the top-1 and hidden rows are already
    in the runner's buffers, where the draft extend left them."""

    def ints(*shape, high=2**33):
        return torch.randint(0, high, shape, generator=generator).to(DEVICE)

    topk_index, topk_p = ints(raw_bs, 1, high=1000), torch.ones(raw_bs, 1)
    hidden = torch.randn(raw_bs, HIDDEN, generator=generator)
    topk_p, hidden = topk_p.to(DEVICE), hidden.to(DEVICE)
    if relay:
        buffers = runner.buffers
        for name, value in (
            ("topk_index", topk_index),
            ("topk_p", topk_p),
            ("hidden_states", hidden),
        ):
            getattr(buffers, name)[:raw_bs].copy_(value)
        topk_index = buffers.topk_index[:raw_bs]
        topk_p = buffers.topk_p[:raw_bs]
        hidden = buffers.hidden_states[:raw_bs]
    seq_lens = ints(raw_bs, high=4096) + 8
    return SimpleNamespace(
        batch_size=raw_bs,
        seq_lens=seq_lens,
        seq_lens_cpu=None,
        seq_lens_sum=None,
        out_cache_loc=ints(raw_bs * steps),
        positions=seq_lens.clone(),
        mrope_positions=ints(3, raw_bs) if mrope else None,
        req_pool_indices=ints(raw_bs, high=64),
        rids_int=None,
        bootstrap_room_ids_int=None,
        sampling_info=None,
        spec_info=SimpleNamespace(
            topk_p=topk_p,
            topk_index=topk_index,
            draft_probs=None,
            hidden_states=hidden,
            dsa_topk_indices=None,
        ),
    )


class TestStaticDraftLoop(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args(max_running_requests=8)
        override.install()
        self.addCleanup(override.restore)
        # ROCm's branch of the stock loop, wherever the test runs
        hip = patch.object(worker_v2, "_is_hip", True)
        hip.start()
        self.addCleanup(hip.stop)

    def _rounds(self, *, static, steps, mrope, vocab, row_max=False):
        model = _DraftModel(vocab, mrope, row_max)
        runner = _runner(_worker(model, steps), static=static)
        generator = torch.Generator().manual_seed(steps)
        observed = []
        # full, padded (3 -> 4), shrinking and growing batches; both relay forms
        for i, raw_bs in enumerate((4, 3, 1, 2, 3, 4, 1)):
            fb = _round(generator, raw_bs, steps, mrope, i % 2 == 1, runner)
            source = (fb.positions.clone(), fb.out_cache_loc.clone())
            out = runner.execute(fb)
            self.assertTrue(torch.equal(fb.out_cache_loc, source[1]))
            self.assertTrue(torch.equal(fb.positions[:raw_bs], source[0]))
            buffers = runner.buffers
            observed.append(
                {
                    "forwards": list(model.seen),
                    "out": [None if t is None else t.clone() for t in out],
                    "positions": buffers.positions.clone(),
                    "mrope": buffers.mrope_positions.clone(),
                    "out_cache_loc": buffers.out_cache_loc.clone(),
                    "topk_index": buffers.topk_index.clone(),
                }
            )
            model.seen.clear()
        return observed

    def test_rounds_equal_the_stock_loop(self):
        for steps in (2, 3, 4):
            for mrope in (False, True):
                for vocab in (1000, 20000):
                    with self.subTest(steps=steps, mrope=mrope, vocab=vocab):
                        config = dict(steps=steps, mrope=mrope, vocab=vocab)
                        want = self._rounds(static=False, **config)
                        got = self._rounds(static=True, **config)
                        for a, b in zip(want, got):
                            self._equal(a, b)
                        self.assertEqual(len(want[0]["forwards"]), steps - 1)

    def test_row_max_instead_of_logits(self):
        for mrope in (False, True):
            config = dict(steps=4, mrope=mrope, vocab=20480)
            want = self._rounds(static=False, **config)
            for static in (False, True):
                with self.subTest(mrope=mrope, static=static):
                    got = self._rounds(static=static, row_max=True, **config)
                    self._equal(want, got)

    def _equal(self, a, b, where=""):
        if isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self._equal(a[key], b[key], f"{where}.{key}")
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b), where)
            for i, (x, y) in enumerate(zip(a, b)):
                self._equal(x, y, f"{where}[{i}]")
        elif a is None:
            self.assertIsNone(b, where)
        else:
            self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape), where)
            self.assertTrue(torch.equal(a, b), f"{where}: {a} != {b}")

    def test_step_check_passes_and_catches_a_bad_buffer(self):
        with patch.object(draft_graph, "_SPEC_STEP_CHECK", True):
            self._rounds(static=True, steps=3, mrope=True, vocab=1000)
            model = _DraftModel(1000, True)
            runner = _runner(_worker(model, 3), static=True)
            stage = runner._stage_draft_loop

            def skip_a_step(*args):
                stage(*args)
                args[2].pop(-2), args[3].pop(-2)

            runner._stage_draft_loop = skip_a_step
            generator = torch.Generator().manual_seed(0)
            with self.assertRaisesRegex(RuntimeError, "write slots"):
                runner.execute(_round(generator, 2, 3, True, False, runner))

    def test_eager_runner_reads_the_loop_buffers_in_place(self):
        def batch(loop):
            return ForwardBatch(
                forward_mode=ForwardMode.DECODE,
                batch_size=1,
                input_ids=torch.zeros(1, dtype=torch.int64),
                req_pool_indices=torch.zeros(1, dtype=torch.int64),
                seq_lens=torch.ones(1, dtype=torch.int64),
                out_cache_loc=torch.zeros(1, dtype=torch.int64),
                seq_lens_sum=1,
                positions=torch.zeros(1, dtype=torch.int64),
                draft_loop_buffers=loop,
            )

        runner = object.__new__(EagerRunner)
        fills = []
        runner._eager_registry = SimpleNamespace(
            fill_from=lambda *args, **kwargs: fills.append(1),
            extract_buffer=lambda **kwargs: None,
        )
        loop = DraftLoopBuffers(torch.zeros((2, 1)), torch.zeros((1, 2)))
        fb = batch(loop)
        loaded = runner.load_batch(fb)
        self.assertIsNot(loaded, fb)
        for name in ("input_ids", "positions", "out_cache_loc", "seq_lens"):
            self.assertIs(getattr(loaded, name), getattr(fb, name))
        self.assertEqual(fills, [])
        runner.load_batch(batch(None))
        self.assertEqual(fills, [1])


if __name__ == "__main__":
    unittest.main()
