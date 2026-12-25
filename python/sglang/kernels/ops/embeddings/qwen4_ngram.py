from __future__ import annotations

from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

from sglang.srt.utils import is_gfx1250_supported

_QWEN4_NGRAM_SIZE = 3
_QWEN4_HEADS_PER_NGRAM = 8
_QWEN4_NGRAM_HEADS = 16
_REPEAT_COLUMNS_MAX_ROWS = 1024


@triton.jit
def _qwen4_ngram_hash_kernel(
    contexts_ptr,
    multipliers_ptr,
    vocab_sizes_ptr,
    offsets_ptr,
    output_ptr,
    num_outputs,
    eos_token_id,
    NGRAM_SIZE: tl.constexpr,
    HEADS_PER_NGRAM: tl.constexpr,
    NGRAM_HEADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    output_idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = output_idx < num_outputs
    token_idx = output_idx // NGRAM_HEADS
    head_idx = output_idx % NGRAM_HEADS
    context_base = token_idx * NGRAM_SIZE

    token_0 = tl.load(contexts_ptr + context_base, mask=mask, other=0)
    token_1 = tl.load(contexts_ptr + context_base + 1, mask=mask, other=0)
    token_2 = tl.load(contexts_ptr + context_base + 2, mask=mask, other=0)
    multiplier_0 = tl.load(multipliers_ptr)
    multiplier_1 = tl.load(multipliers_ptr + 1)
    multiplier_2 = tl.load(multipliers_ptr + 2)

    # Only the final position of each three-token context is materialized.
    previous_1 = tl.where(token_1 == eos_token_id, eos_token_id, token_1)
    previous_2 = tl.where(
        (token_0 == eos_token_id) | (token_1 == eos_token_id),
        eos_token_id,
        token_0,
    )
    mixed = (token_2 * multiplier_0) ^ (previous_1 * multiplier_1)
    mixed_3 = mixed ^ (previous_2 * multiplier_2)
    mixed = tl.where(head_idx < HEADS_PER_NGRAM, mixed, mixed_3)

    vocab_size = tl.load(vocab_sizes_ptr + head_idx, mask=mask, other=1)
    offset = tl.load(offsets_ptr + head_idx, mask=mask, other=0)
    tl.store(output_ptr + output_idx, mixed % vocab_size + offset, mask=mask)


def can_fuse_qwen4_ngram_hash(
    contexts: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
) -> bool:
    """Return whether inputs match the fixed Qwen4 PLE hash contract."""

    return (
        contexts.is_cuda
        and contexts.dtype == torch.long
        and contexts.dim() == 2
        and contexts.shape[1] == _QWEN4_NGRAM_SIZE
        and contexts.is_contiguous()
        and multipliers.is_cuda
        and multipliers.dtype == torch.long
        and multipliers.numel() == _QWEN4_NGRAM_SIZE
        and vocab_sizes.is_cuda
        and vocab_sizes.dtype == torch.long
        and vocab_sizes.numel() == _QWEN4_NGRAM_HEADS
        and offsets.is_cuda
        and offsets.dtype == torch.long
        and offsets.numel() == _QWEN4_NGRAM_HEADS
    )


def fused_qwen4_ngram_hash(
    contexts: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    eos_token_id: int,
) -> torch.Tensor:
    """Return the 16 Qwen4 PLE N-gram IDs in one kernel launch."""

    if not can_fuse_qwen4_ngram_hash(contexts, multipliers, vocab_sizes, offsets):
        raise ValueError("unsupported input for fused Qwen4 PLE N-gram hash")
    output = torch.empty(
        (contexts.shape[0], _QWEN4_NGRAM_HEADS),
        dtype=torch.long,
        device=contexts.device,
    )
    num_outputs = output.numel()
    if num_outputs:
        block_size = 256
        _qwen4_ngram_hash_kernel[(triton.cdiv(num_outputs, block_size),)](
            contexts,
            multipliers,
            vocab_sizes,
            offsets,
            output,
            num_outputs,
            eos_token_id,
            NGRAM_SIZE=_QWEN4_NGRAM_SIZE,
            HEADS_PER_NGRAM=_QWEN4_HEADS_PER_NGRAM,
            NGRAM_HEADS=_QWEN4_NGRAM_HEADS,
            BLOCK_SIZE=block_size,
            num_warps=4,
        )
    return output


@triton.jit
def _qwen4_ple_verify_prologue_kernel(
    ids_ptr,
    loc_ptr,
    slots_ptr,
    context_ptr,
    multipliers_ptr,
    vocab_sizes_ptr,
    offsets_ptr,
    layout_ptr,
    valid_ptr,
    ngram_ids_ptr,
    step_context_ptr,
    num_rows,
    step_context_stride,
    eos_token_id,
    T: tl.constexpr,
    HEADS_PER_NGRAM: tl.constexpr,
    NGRAM_HEADS: tl.constexpr,
):
    # One request row a program: T tokens behind the two ids of its history.
    r = tl.program_id(0)
    slot = tl.maximum(tl.load(slots_ptr + r).to(tl.int64), 0)
    written = tl.load(loc_ptr + r * T) != 0
    for j in tl.static_range(1, T):
        written = written | (tl.load(loc_ptr + r * T + j) != 0)
    valid = written & (slot != 0)
    state = tl.where(valid, slot, 0)
    # layout: state slot and length of every row, then request row and offset of every
    # token; valid: every row, then every token.
    tl.store(layout_ptr + r, state)
    tl.store(layout_ptr + num_rows + r, T)
    tl.store(valid_ptr + r, valid.to(tl.uint8))

    heads = tl.arange(0, NGRAM_HEADS)
    vocab_size = tl.load(vocab_sizes_ptr + heads)
    offset = tl.load(offsets_ptr + heads)
    multiplier_0 = tl.load(multipliers_ptr)
    multiplier_1 = tl.load(multipliers_ptr + 1)
    multiplier_2 = tl.load(multipliers_ptr + 2)
    token_0 = tl.load(context_ptr + state * 2)
    token_1 = tl.load(context_ptr + state * 2 + 1)
    for j in tl.static_range(0, T):
        t = r * T + j
        token_2 = tl.where(valid, tl.load(ids_ptr + t), eos_token_id)
        tl.store(layout_ptr + 2 * num_rows + t, r)
        tl.store(layout_ptr + (2 + T) * num_rows + t, j)
        tl.store(valid_ptr + num_rows + t, valid.to(tl.uint8))
        # The hash of _qwen4_ngram_hash_kernel.
        previous_2 = tl.where(
            (token_0 == eos_token_id) | (token_1 == eos_token_id),
            eos_token_id,
            token_0,
        )
        mixed = (token_2 * multiplier_0) ^ (token_1 * multiplier_1)
        mixed_3 = mixed ^ (previous_2 * multiplier_2)
        head_mixed = tl.where(heads < HEADS_PER_NGRAM, mixed, mixed_3)
        tl.store(
            ngram_ids_ptr + t * NGRAM_HEADS + heads, head_mixed % vocab_size + offset
        )
        # The history an accept up to this token leaves.
        step_context = step_context_ptr + r * step_context_stride + j * 2
        tl.store(step_context, tl.where(valid, token_1, eos_token_id))
        tl.store(step_context + 1, token_2)
        token_0 = token_1
        token_1 = token_2


class Qwen4PLEVerifyPrologue(NamedTuple):
    state_indices: torch.Tensor
    lengths: torch.Tensor
    req_indices: torch.Tensor
    token_offsets: torch.Tensor
    valid_rows: torch.Tensor
    valid_tokens: torch.Tensor
    ngram_ids: torch.Tensor


def _flat_ids(x: Optional[torch.Tensor], numel: int) -> bool:
    return (
        x is not None
        and x.is_cuda
        and x.dtype in (torch.int32, torch.int64)
        and x.dim() == 1
        and x.shape[0] == numel
        and x.is_contiguous()
    )


def can_fuse_qwen4_ple_verify_prologue(
    tokens: torch.Tensor,
    out_cache_loc: Optional[torch.Tensor],
    slots: torch.Tensor,
    tokens_per_seq: int,
    context: Optional[torch.Tensor],
    step_context: Optional[torch.Tensor],
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
) -> bool:
    """Whether fused_qwen4_ple_verify_prologue serves these inputs."""
    num_rows = slots.shape[0]
    num_tokens = num_rows * tokens_per_seq
    history = _QWEN4_NGRAM_SIZE - 1
    return (
        0 < tokens_per_seq <= 16
        and _flat_ids(slots, num_rows)
        and _flat_ids(tokens, num_tokens)
        and tokens.dtype == torch.long
        and _flat_ids(out_cache_loc, num_tokens)
        and context is not None
        and context.dtype == torch.long
        and context.dim() == 2
        and context.shape[1] == history
        and context.is_contiguous()
        and step_context is not None
        and step_context.dtype == torch.long
        and step_context.dim() == 3
        and step_context.shape[0] >= num_rows
        and step_context.shape[1] >= tokens_per_seq
        and step_context.shape[2] == history
        and step_context.is_contiguous()
        and _flat_ids(multipliers, _QWEN4_NGRAM_SIZE)
        and _flat_ids(vocab_sizes, _QWEN4_NGRAM_HEADS)
        and _flat_ids(offsets, _QWEN4_NGRAM_HEADS)
        and multipliers.dtype == vocab_sizes.dtype == offsets.dtype == torch.long
    )


def fused_qwen4_ple_verify_prologue(
    tokens: torch.Tensor,
    out_cache_loc: torch.Tensor,
    slots: torch.Tensor,
    tokens_per_seq: int,
    context: torch.Tensor,
    step_context: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    eos_token_id: int,
) -> Qwen4PLEVerifyPrologue:
    """The PLE layout of a target verify of full rows, its N-gram ids and the history
    after every token, in one launch.

    A row is valid when its state slot and one of its cache locs are not the reserved 0;
    the tokens of the others count as EOS and read the history of slot 0. The histories
    go to ``step_context[:rows, :tokens_per_seq]``."""
    num_rows = slots.shape[0]
    num_tokens = num_rows * tokens_per_seq
    layout = torch.empty(
        2 * (num_rows + num_tokens), dtype=torch.long, device=tokens.device
    )
    valid = torch.empty(num_rows + num_tokens, dtype=torch.uint8, device=tokens.device)
    ngram_ids = torch.empty(
        (num_tokens, _QWEN4_NGRAM_HEADS), dtype=torch.long, device=tokens.device
    )
    if num_rows:
        _qwen4_ple_verify_prologue_kernel[(num_rows,)](
            tokens,
            out_cache_loc,
            slots,
            context,
            multipliers,
            vocab_sizes,
            offsets,
            layout,
            valid,
            ngram_ids,
            step_context,
            num_rows,
            step_context.stride(0),
            eos_token_id,
            T=tokens_per_seq,
            HEADS_PER_NGRAM=_QWEN4_HEADS_PER_NGRAM,
            NGRAM_HEADS=_QWEN4_NGRAM_HEADS,
            num_warps=1,
        )
    state_indices, lengths, req_indices, token_offsets = layout.split(
        [num_rows, num_rows, num_tokens, num_tokens]
    )
    valid_rows, valid_tokens = valid.view(torch.bool).split([num_rows, num_tokens])
    return Qwen4PLEVerifyPrologue(
        state_indices=state_indices,
        lengths=lengths,
        req_indices=req_indices,
        token_offsets=token_offsets,
        valid_rows=valid_rows,
        valid_tokens=valid_tokens,
        ngram_ids=ngram_ids,
    )


@triton.jit
def _scaled_embed_kernel(
    ids_ptr,
    weight_ptr,
    scale_ptr,
    output_ptr,
    num_ids,
    D: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK_D)
    row_mask = rows < num_ids
    mask = row_mask[:, None] & (cols[None, :] < D)
    ids = tl.load(ids_ptr + rows, mask=row_mask, other=0)
    scale = tl.load(scale_ptr).to(tl.float32)
    values = tl.load(
        weight_ptr + ids[:, None] * D + cols[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    tl.store(
        output_ptr + rows[:, None] * D + cols[None, :],
        (values * scale).to(tl.bfloat16),
        mask=mask,
    )


def can_fuse_scaled_embed(
    ids: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
) -> bool:
    """Whether fused_scaled_embed serves these inputs."""
    return (
        ids.is_cuda
        and ids.dtype == torch.long
        and ids.is_contiguous()
        and type(weight.data) is torch.Tensor
        and weight.is_cuda
        and weight.dim() == 2
        and weight.is_contiguous()
        and weight.dtype in (torch.float8_e4m3fn, torch.bfloat16)
        and scale.is_cuda
        and scale.numel() == 1
        and scale.dtype == torch.bfloat16
    )


def fused_scaled_embed(
    ids: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """``weight[ids].to(bfloat16) * scale`` in one launch, for a table of FP8 or BF16
    rows and one BF16 scale: the same bits. The ids must be inside the table."""
    dim = weight.shape[1]
    output = torch.empty((*ids.shape, dim), dtype=torch.bfloat16, device=weight.device)
    num_ids = ids.numel()
    if num_ids:
        rows = _QWEN4_NGRAM_HEADS
        _scaled_embed_kernel[(triton.cdiv(num_ids, rows),)](
            ids,
            weight,
            scale,
            output,
            num_ids,
            D=dim,
            ROWS=rows,
            BLOCK_D=triton.next_power_of_2(dim),
            num_warps=4,
        )
    return output


@triton.jit
def _repeat_columns_kernel(
    x_ptr,
    output_ptr,
    x_stride,
    H: tl.constexpr,
    REPEATS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < H
    values = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0)
    for i in tl.static_range(REPEATS):
        tl.store(output_ptr + (row * REPEATS + i) * H + cols, values, mask=mask)


def can_repeat_columns(x: torch.Tensor) -> bool:
    """Whether repeat_columns serves ``x``: on gfx1250, where it is verified, for the rows
    of a decode, a verify or a short prefill."""
    return (
        x.is_cuda
        and is_gfx1250_supported()
        and x.dtype == torch.bfloat16
        and x.dim() == 2
        and x.stride(1) == 1
        and x.shape[0] <= _REPEAT_COLUMNS_MAX_ROWS
    )


def repeat_columns(x: torch.Tensor, repeats: int) -> torch.Tensor:
    """``torch.cat([x] * repeats, dim=-1)`` of BF16 rows as one program a block."""
    assert x.dim() == 2 and x.stride(1) == 1 and x.dtype == torch.bfloat16
    num_rows, hidden = x.shape
    output = torch.empty((num_rows, hidden * repeats), dtype=x.dtype, device=x.device)
    if num_rows:
        block = 1024
        _repeat_columns_kernel[(num_rows, triton.cdiv(hidden, block))](
            x.view(torch.int16),
            output.view(torch.int16),
            x.stride(0),
            H=hidden,
            REPEATS=repeats,
            BLOCK=block,
            num_warps=4,
        )
    return output
