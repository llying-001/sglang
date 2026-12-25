"""The checkpoint slots of a batch's requests, read in one launch."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_gfx1250_supported


@triton.jit(do_not_specialize=["num_rows"])
def _mamba_track_slots_kernel(
    mapping_ptr,
    rows_ptr,
    positions_ptr,
    output_ptr,
    num_rows,
    width,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < num_rows
    row = tl.load(rows_ptr + i, mask=mask, other=0).to(tl.int64)
    position = tl.load(positions_ptr + i, mask=mask, other=-1).to(tl.int64)
    slot = tl.load(
        mapping_ptr + row * width + position, mask=mask & (position >= 0), other=0
    )
    tl.store(output_ptr + i, slot, mask=mask)


def can_fuse_mamba_track_slots(
    mapping: torch.Tensor, rows: torch.Tensor, positions: torch.Tensor
) -> bool:
    """Whether fused_mamba_track_slots serves these inputs; gfx1250 only: verified there."""
    ints = (torch.int32, torch.int64)
    return (
        mapping.is_cuda
        and rows.is_cuda
        and positions.is_cuda
        and is_gfx1250_supported()
        and mapping.dtype in ints
        and mapping.dim() == 2
        and mapping.is_contiguous()
        and all(
            x.dtype in ints and x.dim() == 1 and x.is_contiguous()
            for x in (rows, positions)
        )
        and rows.shape == positions.shape
    )


def fused_mamba_track_slots(
    mapping: torch.Tensor, rows: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """``mapping[rows, positions]``, and 0 where the position is negative."""
    num_rows = rows.shape[0]
    output = torch.empty(num_rows, dtype=mapping.dtype, device=mapping.device)
    if num_rows:
        block = 64
        _mamba_track_slots_kernel[(triton.cdiv(num_rows, block),)](
            mapping,
            rows,
            positions,
            output,
            num_rows,
            mapping.shape[1],
            BLOCK=block,
            num_warps=1,
        )
    return output
