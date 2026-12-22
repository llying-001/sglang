"""GDN ReplaySSM commit with SGLANG_ROCM_GDN_COMMIT_K_SPLIT: the tiled kernel with checkpoint
tiles split over K as well, bit for bit the stock compact commit."""

import contextlib
import os
import sys
from unittest import mock

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")


def _gfx1250() -> bool:
    return (
        torch.cuda.is_available()
        and torch.version.hip is not None
        and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1250"
    )


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not _gfx1250(), reason="the switch gates gfx1250"),
]

DEVICE = "cuda"
LAYERS, SLOTS, D, RING = 2, 12, 128, 16
B = 4
HEADS = [(2, 8), (16, 48)]
# (BV, BK, warps, heads per program, stages); None: the served table
CONFIGS = [None, (64, 64, 4, 4, 2), (64, 64, 2, 16, 2), (32, 64, 1, 8, 2), (32, 128, 1, 4, 2)]


def _cursor(values, *, strided: bool):
    if not strided:
        return values.clone()
    out = torch.empty_strided(
        values.shape, (2,), dtype=values.dtype, device=values.device
    )
    out.copy_(values)
    return out


def _case(seed, *, residual, track, strided=False, heads=HEADS[0], rows_kind="fold"):
    H, HV = heads
    gen = torch.Generator(device=DEVICE).manual_seed(seed)

    def rand(*shape, scale):
        return (torch.randn(*shape, device=DEVICE, generator=gen) * scale).to(
            torch.bfloat16
        )

    state = rand(LAYERS, SLOTS, HV, D, D, scale=0.05)
    caches = dict(
        d_cache=rand(LAYERS, SLOTS, HV, RING, D, scale=0.05),
        k_cache=rand(LAYERS, SLOTS, H, RING, D, scale=0.09),
        g_cache=-torch.rand(LAYERS, SLOTS, HV, RING, device=DEVICE, generator=gen)
        * 0.5,
        d_residual_cache=(
            rand(LAYERS, SLOTS, HV, RING, D, scale=1e-4) if residual else None
        ),
        k_residual_cache=(
            rand(LAYERS, SLOTS, H, RING, D, scale=1e-4) if residual else None
        ),
    )
    rows = dict(
        state_batch_indices=torch.tensor(
            [3, 7, -1, 1], dtype=torch.int32, device=DEVICE
        ),
        replay_indices=torch.tensor([0, 5, 9, 2], dtype=torch.int64, device=DEVICE),
        accept_lens=torch.tensor([3, 7, 2, 1], dtype=torch.int32, device=DEVICE),
    )
    if track:
        rows.update(
            mamba_track_indices=torch.tensor(
                [10, 11, -1, 4], dtype=torch.int64, device=DEVICE
            ),
            mamba_steps_to_track=torch.tensor(
                [1, 6, -1, 0], dtype=torch.int32, device=DEVICE
            ),
        )
    write_pos = torch.zeros(SLOTS, dtype=torch.int32, device=DEVICE)
    history = [3, 12, 2, 1] if rows_kind == "fold" else [3, RING, 2, 1]
    write_pos[rows["replay_indices"]] = torch.tensor(history, device=DEVICE).int()
    is_flush = torch.ones(SLOTS, dtype=torch.int8, device=DEVICE)
    if rows_kind == "mixed":
        is_flush[2] = 0
    cursors = dict(
        write_pos=write_pos,
        cache_base=torch.randint(0, RING, (SLOTS,), device=DEVICE, generator=gen).int(),
        is_flush=is_flush,
    )
    cursors = {k: _cursor(v, strided=strided) for k, v in cursors.items()}
    return state, caches, rows, cursors


def _commit(gdn, state, caches, rows, cursors):
    out = state.clone()
    cur = {k: _cursor(v, strided=v.stride(0) != 1) for k, v in cursors.items()}
    gdn.commit_gdn_replayssm_circular(
        checkpoint_state=out, **caches, **rows, **cur, null_block_id=-1
    )
    torch.cuda.synchronize()
    return out, cur


def _config_patch(gdn, config):
    if config is None:
        return {}
    bv, bk, warps, hpp, stages = config
    return dict(_KSPLIT_COMMIT_TILES=((1 << 30, bv, bk, warps, hpp, stages),))


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("residual", [True, False])
@pytest.mark.parametrize("track", [True, False])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("heads", HEADS)
@pytest.mark.parametrize("rows_kind", ["fold", "mixed"])
def test_ksplit_equals_stock(config, seed, residual, track, strided, heads, rows_kind):
    from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as gdn

    H, HV = heads
    patches = _config_patch(gdn, config)
    tiles = patches.get("_KSPLIT_COMMIT_TILES", gdn._KSPLIT_COMMIT_TILES)
    hpp = next(t for t in tiles if B <= t[0])[4]
    if HV % hpp:
        pytest.skip("heads per program must divide HV")
    state, caches, rows, cursors = _case(
        seed, residual=residual, track=track, strided=strided, heads=heads,
        rows_kind=rows_kind,
    )
    with mock.patch.object(gdn, "_use_tiled_commit", return_value=False):
        stock, stock_cur = _commit(gdn, state, caches, rows, cursors)
    env = {"SGLANG_ROCM_GDN_COMMIT_K_SPLIT": "1", "SGLANG_ROCM_GDN_TILED_COMMIT": "0"}
    with (
        mock.patch.dict(os.environ, env),
        mock.patch.multiple(gdn, **patches) if patches else contextlib.nullcontext(),
    ):
        assert gdn._use_tiled_commit(
            state, caches["d_cache"], caches["k_cache"], H, HV, D, D, B, track
        )
        split, split_cur = _commit(gdn, state, caches, rows, cursors)
    assert torch.equal(split.view(torch.int16), stock.view(torch.int16))
    for name in stock_cur:
        assert torch.equal(split_cur[name], stock_cur[name]), name
    assert not torch.equal(stock, state)


def test_switch_off_keeps_the_previous_paths():
    from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as gdn

    with mock.patch.dict(os.environ, {"SGLANG_ROCM_GDN_COMMIT_K_SPLIT": "0"}):
        assert not gdn._ksplit_commit()
        bv, bk, hpp, stages, warps, _ = gdn._tiled_commit_config(True, D, B)
        assert (bv, bk, hpp, stages, warps) == (
            gdn._TILED_COMMIT_BV,
            D,
            gdn._TILED_COMMIT_HEADS_PER_PROGRAM,
            gdn._TILED_COMMIT_STAGES,
            gdn._TILED_COMMIT_WARPS,
        )
        H, HV = HEADS[1]
        state, caches, _, _ = _case(0, residual=False, track=False, heads=HEADS[1])
        with mock.patch.dict(os.environ, {"SGLANG_ROCM_GDN_TILED_COMMIT": "0"}):
            assert not gdn._use_tiled_commit(
                state, caches["d_cache"], caches["k_cache"], H, HV, D, D, B, False
            )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
