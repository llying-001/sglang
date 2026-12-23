from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from sglang.kernels.fast_launch import fast_launch

if TYPE_CHECKING:
    from sglang.kernels.ops.gemm.lmhead_two_level import RowMax

_DRAFT_TOPK1_BLOCK = 8192


@triton.jit
def _draft_topk1_partial_argmax_kernel(
    logits,
    partial_vals,
    partial_indices,
    logits_row_stride,
    vocab_size: tl.constexpr,
    num_splits: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # int64 row base: row * stride overflows int32 once bs * vocab reaches 2^31.
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    offsets = split * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < vocab_size
    vals = tl.load(
        logits + row * logits_row_stride + offsets,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    # Keep NaNs on valid lanes from selecting the masked tail.
    vals = tl.where(vals == vals, vals, -1e30)

    max_val = tl.max(vals, axis=0)
    local_index = tl.argmax(vals, axis=0)
    out_offset = row * num_splits + split
    tl.store(partial_vals + out_offset, max_val)
    tl.store(partial_indices + out_offset, split * BLOCK + local_index)


@triton.jit
def _draft_topk1_finalize_kernel(
    partial_vals,
    partial_indices,
    topk_p,
    topk_index,
    positions,
    draft_tokens,
    draft_tokens_stride,
    draft_token_column,
    num_splits: tl.constexpr,
    WRITE_DRAFT_TOKEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < num_splits
    vals = tl.load(
        partial_vals + row * num_splits + offsets,
        mask=mask,
        other=-float("inf"),
    )

    split = tl.argmax(vals, axis=0)
    index = tl.load(partial_indices + row * num_splits + split).to(tl.int64)
    tl.store(topk_index + row, index)
    tl.store(topk_p + row, 1.0)
    if WRITE_DRAFT_TOKEN:
        tl.store(draft_tokens + row * draft_tokens_stride + draft_token_column, index)

    position = tl.load(positions + row)
    tl.store(positions + row, position + 1)


def draft_topk1_partials(
    next_token_logits: torch.Tensor | None, row_max: RowMax | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's (maxima, indices) per vocabulary block, for a finalize kernel: ``row_max`` where
    the lm_head left it instead of logits, else one launch over the logits."""
    if row_max is not None:
        return row_max.vals, row_max.indices
    assert next_token_logits.ndim == 2 and next_token_logits.stride(1) == 1
    bs, vocab_size = next_token_logits.shape
    device = next_token_logits.device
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
    return partial_vals, partial_indices


def finalize_warps(num_splits: int) -> int:
    """A row's blocks are reduced by one program: 31 from logits, thousands from a RowMax."""
    return 1 if num_splits <= 256 else 8


def draft_topk1_postprocess(
    next_token_logits: torch.Tensor | None,
    positions: torch.Tensor,
    draft_tokens: torch.Tensor | None = None,
    draft_token_column: int = 0,
    row_max: RowMax | None = None,
):
    """Argmax draft logits for topk=1 and advance positions.

    PyTorch eager argmax reduces each row with too little parallelism for the
    GLM/DSV4 vocab widths in CUDA graph replay. This split reduction exposes
    the vocab dimension across CTAs, then finalizes one token per row.

    If ``draft_tokens`` is given, the finalize kernel also stores the argmax
    into ``draft_tokens[:, draft_token_column]``, mutating the caller-owned
    buffer in place. ``topk_p`` is returned as constant 1.0: topk=1 drafting
    is greedy and the chain probabilities are unused downstream.

    ``row_max`` replaces the logits, and their launch, where the lm_head returned one.
    """
    rows = next_token_logits if row_max is None else row_max.vals
    bs, device = rows.shape[0], rows.device
    assert positions.ndim == 1
    assert positions.is_contiguous()
    assert positions.shape[0] == bs
    assert positions.device == device
    write_draft_token = draft_tokens is not None
    if write_draft_token:
        assert draft_tokens.ndim == 2
        assert draft_tokens.dtype == torch.long
        assert draft_tokens.device == device
        assert draft_tokens.shape[0] == bs
        assert draft_tokens.stride(1) == 1
        assert 0 <= draft_token_column < draft_tokens.shape[1]

    topk_p = torch.empty((bs, 1), dtype=torch.float32, device=device)
    topk_index = torch.empty((bs, 1), dtype=torch.int64, device=device)
    if bs == 0:
        return topk_p, topk_index

    partial_vals, partial_indices = draft_topk1_partials(next_token_logits, row_max)
    num_splits = partial_vals.shape[1]
    # Dummy operand for the disabled draft-token slot: the pointer must be
    # valid even though the kernel never dereferences it (gated off by
    # WRITE_DRAFT_TOKEN).
    fast_launch(
        _draft_topk1_finalize_kernel,
        (bs,),
        partial_vals,
        partial_indices,
        topk_p,
        topk_index,
        positions,
        draft_tokens if write_draft_token else topk_index,
        draft_tokens.stride(0) if write_draft_token else 0,
        draft_token_column,
        num_splits,
        WRITE_DRAFT_TOKEN=write_draft_token,
        BLOCK=triton.next_power_of_2(num_splits),
        num_warps=finalize_warps(num_splits),
    )
    return topk_p, topk_index


def draft_topk1_argmax_only(
    next_token_logits: torch.Tensor | None, row_max: RowMax | None = None
):
    """Select top-k=1 without mutating caller-owned positions."""
    # The upstream finalizer always advances positions. Draft-extend has already
    # consumed its positions, so absorb that side effect in a discarded buffer,
    # left uninitialized: nothing reads it, and a fill is one more launch.
    rows = next_token_logits if row_max is None else row_max.vals
    scratch_positions = torch.empty(
        rows.shape[0], dtype=torch.long, device=rows.device
    )
    return draft_topk1_postprocess(
        next_token_logits, scratch_positions, row_max=row_max
    )
