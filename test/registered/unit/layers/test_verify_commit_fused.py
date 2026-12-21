"""The one-launch verify commit (kernels/ops/mamba/verify_commit_fused.py) writes
exactly what the per-buffer stock kernels write: the lossless GDN tuple replay,
the SSM snapshot scatter, the (deduplicated) conv-window scatter and the PLE
side-state scatters, for the accept set and the mamba-track set."""

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=40, suite="base-b-test-1-gpu-small-amd-mi35x")

import types
import unittest

import torch

from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
    fused_mamba_state_scatter_with_mask,
    scatter_mamba_states_after_mtp_verify,
)
from sglang.kernels.ops.mamba.verify_commit_fused import fused_verify_commit
from sglang.srt.layers.attention import hybrid_linear_attn_backend as hlab
from sglang.test.test_utils import CustomTestCase

DEVICE = "cuda"
STEPS = 4
ROWS = 3  # verify scratch rows (spec slots + 1)
SLOTS = 9


def _rand(shape, dtype, gen):
    if dtype in (torch.int64, torch.int32):
        return torch.randint(
            0, 1 << 20, shape, dtype=dtype, device=DEVICE, generator=gen
        )
    return torch.randn(shape, dtype=torch.float32, device=DEVICE, generator=gen).to(
        dtype
    )


def _dedup_window(layers, dim, win, dtype, gen):
    """memory_pool._allocate_deduplicated_conv_window's view over random data."""
    phys = _rand((layers, ROWS, dim, STEPS + win - 1), dtype, gen)
    s = phys.stride()
    view = phys.as_strided(
        (layers, ROWS, STEPS, dim, win), (s[0], s[1], s[3], s[2], s[3])
    )
    return phys, view


class _Pools:
    """Random pools in the Qwen4-Exp layouts, small enough for a unit test."""

    def __init__(self, seed, *, layers=3, hv=6, v=64, k=128, dim=1280, tuples=True):
        gen = torch.Generator(device=DEVICE).manual_seed(seed)
        bf16 = torch.bfloat16
        self.tuples = tuples
        self.ssm = _rand((layers, SLOTS, hv, v, k), bf16, gen)
        if tuples:
            self.u = _rand((layers, ROWS, STEPS, hv, v), torch.float32, gen)
            self.k = _rand((layers, ROWS, STEPS, hv, k), torch.float32, gen) * 0.1
            self.g = -_rand((layers, ROWS, STEPS, hv), torch.float32, gen).abs()
            self.snap = None
        else:
            self.u = self.k = self.g = None
            self.snap = _rand((layers, ROWS, STEPS, hv, v, k), bf16, gen)
        self.conv = _rand((layers, SLOTS, dim, 3), bf16, gen)
        self.win_phys, self.win = _dedup_window(layers, dim, 3, bf16, gen)
        self.ple = _rand((1, SLOTS, dim, 9), bf16, gen)
        self.ple_step = _rand((1, ROWS, STEPS, dim, 9), bf16, gen)
        self.ctx = _rand((SLOTS, 2), torch.int64, gen)
        self.ctx_step = _rand((ROWS, STEPS, 2), torch.int64, gen)

    def state(self):
        return [t.clone() for t in (self.ssm, self.conv, self.ple, self.ctx)]

    def restore(self, saved):
        for t, s in zip((self.ssm, self.conv, self.ple, self.ctx), saved):
            t.copy_(s)

    def caches(self):
        return types.SimpleNamespace(
            temporal=self.ssm,
            intermediate_ssm=self.snap,
            conv=[self.conv],
            intermediate_conv_window=[self.win],
        )

    def copies(self):
        pairs = [
            (self.conv, self.win),
            (self.ple, self.ple_step),
            (self.ctx.unsqueeze(0), self.ctx_step.unsqueeze(0)),
        ]
        if not self.tuples:
            pairs.insert(0, (self.ssm, self.snap))
        return pairs


def _stock(p, idx, steps, trk, trk_steps, rows):
    """update_mamba_state_after_mtp_verify's generic tail, buffer by buffer."""
    caches = p.caches()
    if p.tuples:
        cache_rows = (
            rows
            if rows is not None
            else torch.arange(steps.shape[0], device=DEVICE, dtype=torch.int64)
        )
        if trk is not None:
            hlab._reconstruct_ssm_from_tuples(
                p.ssm, p.u, p.k, p.g, idx, cache_rows, trk_steps, dest_indices=trk
            )
        hlab._reconstruct_ssm_from_tuples(p.ssm, p.u, p.k, p.g, idx, cache_rows, steps)
    scatter_mamba_states_after_mtp_verify(
        caches, idx, steps, trk, trk_steps, src_indices_raw=rows, skip_ssm=p.tuples
    )
    for dst, src in (
        (p.ple, p.ple_step),
        (p.ctx.unsqueeze(0), p.ctx_step.unsqueeze(0)),
    ):
        fused_mamba_state_scatter_with_mask(dst, src, idx, steps, rows)
        if trk is not None:
            fused_mamba_state_scatter_with_mask(dst, src, trk, trk_steps, rows)


def _fused(p, idx, steps, trk, trk_steps, rows, tile=(32, 4)):
    ok = fused_verify_commit(
        copies=p.copies(),
        recon=(p.ssm, p.u, p.k, p.g) if p.tuples else None,
        state_indices=idx,
        step_indices=steps,
        track_indices=trk,
        track_steps=trk_steps,
        src_rows=rows,
        use_ptx=hlab._REPLAY_USE_PTX,
        recon_tile=tile,
    )
    assert ok, "the fused commit declined operands it should take"


def _t(values, dtype=torch.int64):
    return torch.tensor(values, dtype=dtype, device=DEVICE)


# (state slots, accepted steps, track slots, track steps, scratch rows)
CASES = [
    ([3], [0], None, None, None),
    ([3], [3], None, None, None),
    ([5], [2], [7], [-1], None),
    ([5], [2], [7], [1], None),
    ([5], [3], [7], [3], None),
    ([5], [1], [7], [0], None),
    ([0, 4], [1, 3], [8, 2], [-1, 2], None),
    ([6, 1], [3, 0], [2, 7], [0, -1], None),
    ([6, 1], [-1, 2], [2, 7], [1, -1], None),  # a row with nothing to commit
    ([6, 1], [1, 2], [2, 7], [0, 2], [2, 0]),  # explicit scratch rows
    ([6, 1, 4], [0, 3, 2], [2, 7, 8], [-1, 3, 0], [2, 0, 1]),
    ([-1, 4], [1, 2], [2, -1], [0, 1], None),  # out-of-range (padding) slots
]


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestFusedVerifyCommit(CustomTestCase):
    def _check(self, pools, case, *, idx_dtype=torch.int64, tile=(32, 4)):
        slots, steps, trk, trk_steps, rows = case
        idx = _t(slots, idx_dtype)
        st = _t(steps)
        tr = None if trk is None else _t(trk, idx_dtype)
        ts = None if trk_steps is None else _t(trk_steps)
        rw = None if rows is None else _t(rows, idx_dtype)
        saved = pools.state()
        _stock(pools, idx, st, tr, ts, rw)
        want = pools.state()
        pools.restore(saved)
        _fused(pools, idx, st, tr, ts, rw, tile)
        got = pools.state()
        pools.restore(saved)
        for name, w, g in zip(("ssm", "conv", "ple", "ctx"), want, got):
            self.assertTrue(
                torch.equal(w.view(torch.uint8), g.view(torch.uint8)),
                f"{name} differs for {case} (idx {idx_dtype}, tile {tile})",
            )
        # the commit must change something where a step is accepted
        if any(s >= 0 and 0 <= d < SLOTS for s, d in zip(steps, slots)):
            self.assertFalse(torch.equal(saved[0], want[0]))

    def test_tuple_replay_matches_stock(self):
        pools = _Pools(0, tuples=True)
        for case in CASES:
            self._check(pools, case)
            self._check(pools, case, idx_dtype=torch.int32)

    def test_tuple_replay_tiles(self):
        pools = _Pools(1, tuples=True, v=128)
        for tile in ((16, 2), (32, 4), (64, 4), (64, 8), (128, 8)):
            for case in (CASES[3], CASES[7], CASES[10]):
                self._check(pools, case, tile=tile)

    def test_snapshot_scatter_matches_stock(self):
        pools = _Pools(2, tuples=False, hv=4, v=128)
        for case in CASES:
            self._check(pools, case)

    def test_odd_shapes(self):
        # V not a multiple of the tile, K below a power of two, entries that do
        # not fill their last block
        pools = _Pools(3, tuples=True, layers=2, hv=3, v=48, k=96, dim=777)
        for case in CASES[:8]:
            self._check(pools, case)

    def test_declines_unsupported_operands(self):
        pools = _Pools(4, tuples=True)
        idx, st = _t([3]), _t([1])
        # float indices, and a non-contiguous index view
        self.assertFalse(
            fused_verify_commit(
                copies=pools.copies(),
                recon=None,
                state_indices=idx.to(torch.float32),
                step_indices=st,
            )
        )
        wide = _t([3, 9, 4, 9])
        self.assertFalse(
            fused_verify_commit(
                copies=pools.copies(),
                recon=None,
                state_indices=wide[::2],
                step_indices=_t([1, 2]),
            )
        )
        # a destination whose entry is not contiguous
        bad = pools.conv.transpose(2, 3)
        self.assertFalse(
            fused_verify_commit(
                copies=[(bad, pools.win.transpose(3, 4))],
                recon=None,
                state_indices=idx,
                step_indices=st,
            )
        )


if __name__ == "__main__":
    unittest.main()
