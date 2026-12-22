"""SGLANG_GDN_CONV_COMMIT_SINGLE_LAUNCH: the single-launch conv rollback of the GDN ReplaySSM
commit writes the same bits as one fused_conv_window_scatter_with_mask per index set."""

import itertools
import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
    fused_conv_window_scatter_with_mask,
    fused_conv_window_sets_scatter,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

DEVICE = "cuda"
SLOTS, SCRATCH, DRAFT, WIDTH = 40, 12, 4, 4


def _pools(gen, layers, dim):
    conv = torch.randn(layers, SLOTS + 1, dim, WIDTH - 1, device=DEVICE, generator=gen)
    conv = conv.to(torch.bfloat16)
    # Deduplicated verify window: one [dim, DRAFT + WIDTH - 2] row per (layer, scratch row),
    # step t's window is columns t .. t + WIDTH - 2.
    phys = torch.randn(
        layers, SCRATCH + 1, dim, DRAFT + WIDTH - 2, device=DEVICE, generator=gen
    ).to(torch.bfloat16)
    st = phys.stride()
    window = phys.as_strided(
        (layers, SCRATCH + 1, DRAFT, dim, WIDTH - 1),
        (st[0], st[1], st[3], st[2], st[3]),
    )
    return conv, window


def _indices(gen, n, dtype, track, src_rows):
    slots = torch.randperm(SLOTS, device=DEVICE, generator=gen)[: 2 * n] + 1
    rows = slots[:n].clone()
    steps = torch.randint(-1, DRAFT, (n,), device=DEVICE, generator=gen)
    steps[-1] = DRAFT - 1
    if n > 2:
        rows[0] = -1
    out = [rows.to(dtype), steps.to(dtype), None, None, None]
    if track:
        out[2] = slots[n:].to(dtype)
        out[3] = torch.where(
            torch.rand(n, device=DEVICE, generator=gen) < 0.5, -1, steps.clamp(min=0)
        ).to(dtype)
    if src_rows:
        out[4] = (torch.randperm(SCRATCH, device=DEVICE, generator=gen)[:n] + 1).to(
            dtype
        )
    return out


def _reference(conv, window, rows, steps, track_rows, track_steps, src_rows, raw):
    fused_conv_window_scatter_with_mask(
        conv, window, rows, steps, src_rows, raw_indices=raw
    )
    if track_rows is not None:
        fused_conv_window_scatter_with_mask(
            conv, window, track_rows, track_steps, src_rows, raw_indices=raw
        )


@pytest.mark.parametrize(
    "dtype,track,src_rows,n,dim",
    [
        (dtype, track, src_rows, n, dim)
        for dtype, track, src_rows, n in itertools.product(
            (torch.int32, torch.int64), (False, True), (False, True), (1, 4, 11)
        )
        for dim in (1000, 2560)
    ]
    + [(torch.int64, True, False, 11, 10240)],
)
def test_matches_per_set_scatter(dtype, track, src_rows, n, dim):
    gen = torch.Generator(device=DEVICE).manual_seed(n * 131 + dim + int(track) * 7)
    conv, window = _pools(gen, layers=3, dim=dim)
    idx = _indices(gen, n, dtype, track, src_rows)
    for raw in (False, True):
        ref = conv.clone()
        _reference(ref, window, *idx, raw)
        out = conv.clone()
        assert fused_conv_window_sets_scatter(
            out, window, *idx[:4], src_indices_raw=idx[4]
        )
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    assert not torch.equal(out, conv)


def test_commit_call_site_switch():
    """commit_gdn_replayssm_after_verify rolls the conv state back the same way with the
    switch on (one launch) and off (per set)."""
    from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as mod

    gen = torch.Generator(device=DEVICE).manual_seed(7)
    conv, window = _pools(gen, layers=2, dim=1000)
    rows, steps, track_rows, track_steps, _ = _indices(gen, 6, torch.int64, True, False)
    outs = []
    for on in (False, True):
        ring = torch.empty(1, 1, 16, 1, device=DEVICE)
        state = SimpleNamespace(
            conv=[conv.clone()],
            intermediate_conv_window=[window],
            temporal=ring,
            replayssm_d=ring,
            replayssm_k=ring,
            replayssm_g=ring,
            replayssm_rawv=ring,
            replayssm_rawk=ring,
        )
        with (
            mock.patch.object(mod, "commit_gdn_replayssm_spec"),
            mock.patch.object(mod, "commit_gdn_replayssm_circular"),
            mock.patch.dict(
                os.environ, {"SGLANG_GDN_CONV_COMMIT_SINGLE_LAUNCH": str(int(on))}
            ),
        ):
            mod.commit_gdn_replayssm_after_verify(
                spec_state=state,
                write_pos=None,
                cache_base=None,
                is_flush=None,
                state_batch_indices=rows,
                replay_indices=rows,
                accept_lens=steps + 1,
                last_correct_step_indices=steps,
                fold_every_commit=True,
                mamba_track_indices=track_rows,
                mamba_steps_to_track=track_steps,
                null_block_id=-1,
            )
        outs.append(state.conv[0])
    torch.cuda.synchronize()
    assert torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16))
    assert not torch.equal(outs[0], conv)


def test_fallback_without_launch():
    gen = torch.Generator(device=DEVICE).manual_seed(3)
    conv, window = _pools(gen, layers=2, dim=96)
    rows, steps, track_rows, track_steps, src = _indices(
        gen, 4, torch.int32, True, True
    )
    before = conv.clone()
    cases = [
        (conv, window, rows[None], steps[None], None, None, None),  # 2-D indices
        (conv, window, rows.float(), steps, None, None, None),  # non-integer
        (conv, window, rows[:3], steps, None, None, None),  # length mismatch
        (conv, window, rows, steps, track_rows, None, None),  # half a track set
        (
            conv,
            window,
            rows,
            steps,
            track_rows[:2],
            track_steps[:2],
            src,
        ),  # track len != rows with src rows
        (
            conv,
            window,
            rows[:0],
            steps[:0],
            track_rows,
            track_steps,
            src[:0],
        ),  # track rows but no commit rows, with src rows
        (conv, window, rows, steps, None, None, src[:2]),  # src rows length
        (
            conv.transpose(2, 3),
            window.transpose(3, 4),
            rows,
            steps,
            None,
            None,
            None,
        ),  # dst entry strided
        (conv, window.float(), rows, steps, None, None, None),  # dtype mismatch
    ]
    for dst, src_view, *idx in cases:
        assert not fused_conv_window_sets_scatter(
            dst, src_view, *idx[:4], src_indices_raw=idx[4]
        )
    torch.cuda.synchronize()
    assert torch.equal(conv, before)
