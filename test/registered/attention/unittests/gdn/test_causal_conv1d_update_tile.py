"""causal_conv1d_update with SGLANG_ROCM_GDN_CONV_UPDATE_TILE (gfx1250): the per-batch-size
channel tile and warps give the same output, conv state and verify conv window bits as the
default launch, at the GDN verify shape (deduplicated conv-window view)."""

import os
import sys
from unittest import mock

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")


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
WIDTH, TOK = 4, 4
# (BLOCK_N, num_warps); None is the module's table
TILES = [None, (32, 1), (64, 2), (128, 1), (512, 8)]


def _case(batch, dim, seed):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    slots, bf = batch + 3, torch.bfloat16
    conv = torch.randn(slots, dim, WIDTH - 1, device=DEVICE, generator=gen).to(bf)
    phys = torch.zeros(slots + 1, dim, TOK + WIDTH - 2, device=DEVICE, dtype=bf)
    x = (
        torch.randn(batch * TOK, dim, device=DEVICE, generator=gen)
        .to(bf)
        .view(batch, TOK, dim)
        .transpose(1, 2)
    )
    weight = torch.randn(dim, WIDTH, device=DEVICE, generator=gen).to(bf)
    idx = torch.randperm(slots, device=DEVICE, generator=gen)[:batch].int()
    inter = torch.randperm(slots + 1, device=DEVICE, generator=gen)[:batch].int()
    return conv, phys, x, weight, idx, inter


def _run(conv, phys, x, weight, idx, inter):
    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update

    conv, phys = conv.clone(), phys.clone()
    st = phys.stride()
    window = phys.as_strided(
        (phys.shape[0], TOK, phys.shape[1], WIDTH - 1), (st[0], st[2], st[1], st[2])
    )
    out = causal_conv1d_update(
        x,
        conv,
        weight,
        None,
        "silu",
        conv_state_indices=idx,
        intermediate_conv_window=window,
        intermediate_state_indices=inter,
    )
    torch.cuda.synchronize()
    return out, conv, phys


@pytest.mark.parametrize("tile", TILES)
@pytest.mark.parametrize("batch", [1, 4, 16, 24])
@pytest.mark.parametrize("dim", [10240, 1000])
def test_tile_equals_default(tile, batch, dim):
    from sglang.kernels.ops.mamba import causal_conv1d_triton as mod

    case = _case(batch, dim, seed=batch + dim)
    with mock.patch.dict(os.environ, {"SGLANG_ROCM_GDN_CONV_UPDATE_TILE": "0"}):
        assert mod._update_tile(batch, case[2]) == (256, None)
        default = _run(*case)
    table = mod._GFX1250_UPDATE_TILES if tile is None else ((1 << 30, *tile),)
    with (
        mock.patch.dict(os.environ, {"SGLANG_ROCM_GDN_CONV_UPDATE_TILE": "1"}),
        mock.patch.object(mod, "_GFX1250_UPDATE_TILES", table),
    ):
        tiled = _run(*case)
    for a, b in zip(default, tiled):
        assert torch.equal(a.view(torch.int16), b.view(torch.int16))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
