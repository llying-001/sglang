"""The top-k-1 draft loop's per-step bookkeeping without its extra launches.

A captured draft loop (``EagleDraftWorker.draft_forward``) runs, around each
draft forward, small ops that only move or increment a few integers: the per-step
view of the write slots, the first column of the draft tokens, a copy of the
step's inputs, the MRoPE increment, and the rewind of the positions at the end.
``DraftLoopBuffers`` gives the loop fixed buffers the graph runner fills in the
staging launch it makes before every replay anyway, and
``draft_chain_postprocess`` does the increments in the launch that already
writes the step's top-1.

Same values as the stock ops, in every buffer they leave behind.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.fast_launch import fast_launch
from sglang.kernels.ops.speculative.topk1 import (
    _DRAFT_TOPK1_BLOCK,
    _draft_topk1_partial_argmax_kernel,
)


class DraftLoopBuffers(NamedTuple):
    """One captured batch size's views of the runner's fixed draft-loop buffers.
    The runner stages ``step_cache_locs`` and ``draft_tokens[:, 0]`` before the
    replay; the loop writes the other columns."""

    # [num_steps, bs] int64: per_step_draft_out_cache_loc of the write slots
    step_cache_locs: torch.Tensor
    # [bs, num_steps] int64
    draft_tokens: torch.Tensor


@triton.jit
def _draft_chain_finalize_kernel(
    partial_vals,
    partial_indices,
    topk_p,
    topk_index,
    positions,
    mrope,
    mrope_stride,
    draft_tokens,
    draft_tokens_stride,
    draft_token_column,
    position_delta,
    num_splits: tl.constexpr,
    WITH_MROPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # ---- _draft_topk1_finalize_kernel with WRITE_DRAFT_TOKEN
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    vals = tl.load(
        partial_vals + row * num_splits + offsets,
        mask=offsets < num_splits,
        other=-float("inf"),
    )
    split = tl.argmax(vals, axis=0)
    index = tl.load(partial_indices + row * num_splits + split).to(tl.int64)
    tl.store(topk_index + row, index)
    tl.store(topk_p + row, 1.0)
    tl.store(draft_tokens + row * draft_tokens_stride + draft_token_column, index)
    # The step's +1, plus the loop's final rewind on its last step.
    tl.store(positions + row, tl.load(positions + row) + position_delta)
    # ---- mrope_positions.add_(1)
    if WITH_MROPE:
        for axis in tl.static_range(3):
            ptr = mrope + axis * mrope_stride + row
            tl.store(ptr, tl.load(ptr) + 1)


def draft_chain_postprocess(
    next_token_logits: torch.Tensor,
    positions: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_token_column: int,
    *,
    mrope: Optional[torch.Tensor] = None,
    position_delta: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``draft_topk1_postprocess`` for one step of a draft loop, with
    ``mrope.add_(1)`` ([3, bs]) in the same launch, and ``position_delta`` added to
    the positions instead of 1: a loop's last step passes ``1 - (num_steps - 1)``,
    which leaves what the +1 and the runner's ``positions.sub_(num_steps - 1)``
    leave."""
    bs, vocab_size = next_token_logits.shape
    device = next_token_logits.device
    assert next_token_logits.stride(1) == 1
    assert positions.shape == (bs,) and positions.is_contiguous()
    assert draft_tokens.ndim == 2 and draft_tokens.shape[0] == bs
    assert draft_tokens.dtype == torch.int64 and draft_tokens.stride(1) == 1
    assert 0 <= draft_token_column < draft_tokens.shape[1]
    if mrope is not None:
        assert mrope.shape == (3, bs) and mrope.stride(1) == 1
        assert mrope.dtype == positions.dtype
        # one program reads and writes both, in no order between them
        assert (
            mrope.untyped_storage().data_ptr() != positions.untyped_storage().data_ptr()
        )
    topk_p = torch.empty((bs, 1), dtype=torch.float32, device=device)
    topk_index = torch.empty((bs, 1), dtype=torch.int64, device=device)
    if bs == 0:
        return topk_p, topk_index

    num_splits = triton.cdiv(vocab_size, _DRAFT_TOPK1_BLOCK)
    partial_vals = torch.empty((bs, num_splits), dtype=torch.float32, device=device)
    partial_indices = torch.empty((bs, num_splits), dtype=torch.int32, device=device)
    fast_launch(
        _draft_topk1_partial_argmax_kernel,
        (bs, num_splits),
        next_token_logits,
        partial_vals,
        partial_indices,
        next_token_logits.stride(0),
        vocab_size,
        num_splits,
        BLOCK=_DRAFT_TOPK1_BLOCK,
        num_warps=8,
    )
    fast_launch(
        _draft_chain_finalize_kernel,
        (bs,),
        partial_vals,
        partial_indices,
        topk_p,
        topk_index,
        positions,
        # unused without WITH_MROPE, but the pointer must be valid
        positions if mrope is None else mrope,
        0 if mrope is None else mrope.stride(0),
        draft_tokens,
        draft_tokens.stride(0),
        draft_token_column,
        position_delta,
        num_splits,
        WITH_MROPE=mrope is not None,
        BLOCK=triton.next_power_of_2(num_splits),
        num_warps=1,
    )
    return topk_p, topk_index
