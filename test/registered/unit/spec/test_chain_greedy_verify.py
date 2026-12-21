"""The two-launch greedy chain verify (kernels/ops/speculative/chain_greedy_verify.py)
returns exactly what the stock eager path returns: torch.argmax, verify_tree_greedy,
the SGLANG_SIMULATE_ACC_LEN injection and prepare_verify_commit_outputs."""

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=40, suite="base-b-test-1-gpu-small-amd-mi35x")

import unittest

import torch

from sglang.kernels.ops.speculative.chain_greedy_verify import (
    chain_greedy_verify,
    chain_greedy_verify_applies,
)
from sglang.kernels.ops.speculative.eagle import (
    build_chain_tree,
    prepare_verify_commit_outputs,
)
from sglang.kernels.ops.speculative.spec_tree import verify_tree_greedy_func
from sglang.srt.speculative.spec_utils import generate_simulated_accept_index
from sglang.test.test_utils import CustomTestCase

DEVICE = "cuda"


def _stock(logits, tree, seq_lens, *, track_interval, sim_len, real):
    """eagle_sample's greedy branch as it runs eagerly on ROCm, then the commit
    outputs."""
    candidates, ri, rnt, rns = tree
    bs, width = candidates.shape
    predict = torch.zeros((bs * width,), dtype=torch.int32, device=DEVICE)
    accept_index = torch.full((bs, width), -1, dtype=torch.int32, device=DEVICE)
    num = torch.empty((bs,), dtype=torch.int32, device=DEVICE)
    target = torch.argmax(logits, dim=-1).reshape(bs, width)
    verify_tree_greedy_func(
        predicts=predict,
        accept_index=accept_index,
        accept_token_num=num,
        candidates=candidates,
        retrieve_index=ri,
        retrieve_next_token=rnt,
        retrieve_next_sibling=rns,
        target_predict=target,
    )
    if sim_len is not None:
        # an integer expectation draws itself
        accept_index = generate_simulated_accept_index(
            accept_index=accept_index,
            predict=predict,
            num_correct_drafts=num,
            candidates=candidates,
            target_predict=target,
            bs=bs,
            spec_steps=width - 1,
            simulate_acc_len=float(sim_len),
            simulate_acc_method="match-expected",
            simulate_acc_token_mode="real-draft-token" if real else "fixed",
        )
    accept_lens = num + 1
    new_seq_lens, bonus, steps, draft_inputs = prepare_verify_commit_outputs(
        predict,
        accept_index,
        accept_lens,
        seq_lens,
        num_draft_tokens=width,
        mamba_track_interval=track_interval,
    )
    return {
        "predict": predict,
        "accept_lens": accept_lens,
        "accept_index": accept_index,
        "new_seq_lens": new_seq_lens,
        "bonus": bonus,
        "last_steps": steps[0],
        "track_steps": steps[1],
        "correct": draft_inputs[0],
        "select": draft_inputs[1],
        "ids": draft_inputs[2],
    }


def _fused(logits, tree, seq_lens, *, track_interval, sim_len, real):
    assert chain_greedy_verify_applies(logits, *tree, seq_lens)
    out = chain_greedy_verify(
        logits,
        *tree,
        seq_lens,
        mamba_track_interval=track_interval,
        simulated_acc_len=sim_len,
        real_draft_tokens=real,
    )
    return {
        "predict": out.predict,
        "accept_lens": out.accept_lens,
        "accept_index": out.accept_index,
        "new_seq_lens": out.new_seq_lens,
        "bonus": out.bonus,
        "last_steps": out.commit_steps[0],
        "track_steps": out.commit_steps[1],
        "correct": out.draft_extend_inputs[0],
        "select": out.draft_extend_inputs[1],
        "ids": out.draft_extend_inputs[2],
    }


def _case(gen, *, bs, width, vocab, dtype, levels, accept, seq_base):
    """Random logits with many exact ties (``levels`` distinct values) and a
    chain whose first ``accept[b]`` drafts match the target argmax."""
    logits = torch.randint(0, levels, (bs * width, vocab), device=DEVICE, generator=gen)
    logits = (logits.to(torch.float32) * 0.125 - 3.0).to(dtype)
    target = torch.argmax(logits, dim=-1).reshape(bs, width)
    bonus = torch.randint(0, vocab, (bs,), device=DEVICE, generator=gen)
    draft = target[:, : width - 1].clone()
    for b in range(bs):
        a = accept[b % len(accept)]
        if a < width - 1:
            draft[b, a] = (draft[b, a] + 1) % vocab  # first mismatch
            if a + 1 < width - 1:
                # later matches must not revive the chain
                draft[b, a + 1 :] = target[b, a + 1 : width - 1]
    seq_lens = seq_base + torch.arange(bs, device=DEVICE, dtype=torch.int64) * 7
    mask, positions, ri, rnt, rns, tokens, _, _ = build_chain_tree(
        bonus, draft, seq_lens
    )
    return logits, (tokens.reshape(bs, width), ri, rnt, rns), seq_lens


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestChainGreedyVerify(CustomTestCase):
    def _compare(self, logits, tree, seq_lens, **kw):
        want = _stock(logits, tree, seq_lens, **kw)
        got = _fused(logits, tree, seq_lens, **kw)
        for name, w in want.items():
            g = got[name]
            if w is None:
                self.assertIsNone(g, name)
                continue
            self.assertEqual(w.dtype, g.dtype, name)
            self.assertEqual(tuple(w.shape), tuple(g.shape), name)
            self.assertTrue(
                torch.equal(w, g), f"{name} differs for {kw}: stock {w}, fused {g}"
            )
        return want

    def test_matches_stock_real_acceptance(self):
        gen = torch.Generator(device=DEVICE).manual_seed(0)
        seen = set()
        for bs, width, vocab, dtype, levels in (
            (1, 4, 248320, torch.float32, 64),
            (2, 4, 248320, torch.float32, 4),
            (5, 4, 20000, torch.float32, 2),
            (3, 4, 8193, torch.bfloat16, 16),
            (2, 2, 1000, torch.float16, 8),
            (4, 8, 8192, torch.float32, 3),
            (1, 1, 5000, torch.float32, 5),
        ):
            for accept in ([0], [1], [2], [width - 1], [0, width - 1, 1, 2]):
                for track_interval, seq_base in ((0, 1000), (64, 62), (64, 125)):
                    logits, tree, seq_lens = _case(
                        gen,
                        bs=bs,
                        width=width,
                        vocab=vocab,
                        dtype=dtype,
                        levels=levels,
                        accept=accept,
                        seq_base=seq_base,
                    )
                    want = self._compare(
                        logits,
                        tree,
                        seq_lens,
                        track_interval=track_interval,
                        sim_len=None,
                        real=False,
                    )
                    seen.update(want["accept_lens"].tolist())
                    if want["track_steps"] is not None:
                        seen.update(("track", t) for t in want["track_steps"].tolist())
        # every accept length of a 4-chain and both track outcomes were exercised
        self.assertTrue({1, 2, 3, 4} <= seen, seen)
        self.assertIn(("track", -1), seen)
        self.assertTrue(any(isinstance(s, tuple) and s[1] >= 0 for s in seen), seen)

    def test_matches_stock_simulated_acceptance(self):
        gen = torch.Generator(device=DEVICE).manual_seed(1)
        for real in (False, True):
            for sim_len in (1, 2, 3, 4):
                for accept in ([0], [3], [1, 2]):
                    logits, tree, seq_lens = _case(
                        gen,
                        bs=3,
                        width=4,
                        vocab=30000,
                        dtype=torch.float32,
                        levels=8,
                        accept=accept,
                        seq_base=126,
                    )
                    self._compare(
                        logits,
                        tree,
                        seq_lens,
                        track_interval=64,
                        sim_len=sim_len,
                        real=real,
                    )

    def test_argmax_ties_nan_and_inf(self):
        gen = torch.Generator(device=DEVICE).manual_seed(2)
        logits, tree, seq_lens = _case(
            gen,
            bs=4,
            width=4,
            vocab=40000,
            dtype=torch.float32,
            levels=2,
            accept=[3],
            seq_base=500,
        )
        logits[0, 123] = float("inf")
        logits[0, 30123] = float("inf")  # equal maxima: the first one
        logits[1, 39999] = float("nan")  # a NaN beats everything
        logits[2, 17] = float("nan")
        logits[2, 9000] = float("nan")  # the first NaN
        logits[2, 5] = float("inf")
        logits[3] = float("-inf")  # all equal: index 0
        logits[5] = float("nan")
        logits[6, :8192] = float("-inf")
        self.assertEqual(int(torch.argmax(logits[1])), 39999)
        self.assertEqual(int(torch.argmax(logits[2])), 17)
        self.assertEqual(int(torch.argmax(logits[3])), 0)
        self._compare(
            logits, tree, seq_lens, track_interval=0, sim_len=None, real=False
        )
        self._compare(logits, tree, seq_lens, track_interval=0, sim_len=2, real=True)

    def test_strided_rows_and_int32_lengths(self):
        gen = torch.Generator(device=DEVICE).manual_seed(3)
        logits, tree, seq_lens = _case(
            gen,
            bs=2,
            width=4,
            vocab=10000,
            dtype=torch.float32,
            levels=4,
            accept=[1, 3],
            seq_base=60,
        )
        wide = torch.zeros((8, 10240), dtype=torch.float32, device=DEVICE)
        wide[:, :10000] = logits
        self._compare(
            wide[:, :10000],
            tree,
            seq_lens.to(torch.int32),
            track_interval=64,
            sim_len=None,
            real=False,
        )

    def test_publishes_committed_lengths_and_relay_dtype_bonus(self):
        gen = torch.Generator(device=DEVICE).manual_seed(5)
        logits, tree, seq_lens = _case(
            gen,
            bs=3,
            width=4,
            vocab=12000,
            dtype=torch.float32,
            levels=4,
            accept=[0, 3, 1],
            seq_base=700,
        )
        want = _stock(
            logits, tree, seq_lens, track_interval=0, sim_len=None, real=False
        )
        for rows_dtype in (torch.int64, torch.int32):
            relay = torch.full((32,), -7, dtype=torch.int64, device=DEVICE)
            rows = torch.tensor([9, 2, 30], dtype=rows_dtype, device=DEVICE)
            out = chain_greedy_verify(
                logits,
                *tree,
                seq_lens,
                bonus_dtype=torch.int64,
                publish_lens=relay,
                req_pool_indices=rows,
            )
            self.assertTrue(torch.equal(out.new_seq_lens, want["new_seq_lens"]))
            self.assertTrue(torch.equal(relay[rows.long()], want["new_seq_lens"]))
            untouched = torch.ones(32, dtype=torch.bool, device=DEVICE)
            untouched[rows.long()] = False
            self.assertTrue(bool((relay[untouched] == -7).all()))
            self.assertEqual(out.bonus.dtype, torch.int64)
            self.assertTrue(torch.equal(out.bonus, want["bonus"].long()))
            self.assertTrue(torch.equal(out.predict, want["predict"]))

    def test_declines_other_operands(self):
        gen = torch.Generator(device=DEVICE).manual_seed(4)
        logits, tree, seq_lens = _case(
            gen,
            bs=2,
            width=4,
            vocab=1000,
            dtype=torch.float32,
            levels=4,
            accept=[1],
            seq_base=60,
        )
        self.assertTrue(chain_greedy_verify_applies(logits, *tree, seq_lens))
        self.assertFalse(
            chain_greedy_verify_applies(logits.to(torch.float64), *tree, seq_lens)
        )
        self.assertFalse(chain_greedy_verify_applies(logits[:7], *tree, seq_lens))
        narrow = (tree[0].to(torch.int32), *tree[1:])
        self.assertFalse(chain_greedy_verify_applies(logits, *narrow, seq_lens))
        self.assertFalse(
            chain_greedy_verify_applies(logits, *tree, seq_lens.to(torch.float32))
        )


if __name__ == "__main__":
    unittest.main()
