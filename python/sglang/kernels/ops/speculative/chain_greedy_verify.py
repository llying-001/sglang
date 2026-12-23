"""Greedy verify of a top-k-1 draft chain in two launches.

The stock eager path of ``eagle_sample`` for a greedy chain is: two fills for the
verify outputs, ``torch.argmax`` over the target logits, ``verify_tree_greedy``,
the injected acceptance of ``SGLANG_SIMULATE_ACC_LEN`` (five more torch ops), the
accept-length add and ``prepare_verify_commit_outputs`` -- 8 to 13 launches.
Here the same values come from

1. ``_row_argmax_partial_kernel``: the vocabulary split over the CTAs, one
   (max, first index) pair per row and block, and
2. ``_chain_greedy_finish_kernel``: one program per request that finishes the
   row argmax, walks the request's tree as ``verify_tree_greedy`` does, applies
   the injected acceptance, and writes the verify outputs and the commit
   outputs of ``_verify_commit_outputs_kernel``.

Bit-identical to the stock path: the argmax takes torch.argmax's choice (the
lowest index among equal maxima; a NaN is the maximum, the first NaN wins), and
every output is the value the stock kernels write. A request's tree nodes are
rows ``[b * WIDTH, (b + 1) * WIDTH)`` of the verify batch, as in
``_chain_accept_kernel``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.fast_launch import fast_launch
from sglang.srt.environ import envs
from sglang.srt.utils import next_power_of_2

if TYPE_CHECKING:
    from sglang.kernels.ops.gemm.lmhead_two_level import RowMax

_ARGMAX_BLOCK = 8192
_JOIN_RESULT = envs.SGLANG_OPT_SPEC_JOIN_RESULT_D2H.get()
# The finish kernel keeps a request's partial maxima in registers.
_MAX_WIDTH = 16
_MAX_SPLITS = 256


@triton.jit
def _row_argmax_partial_kernel(
    logits,
    partial_vals,
    partial_indices,
    logits_row_stride,
    vocab_size: tl.constexpr,
    num_splits: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # int64 row base: row * stride overflows int32 once rows * vocab reaches 2^31.
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    offsets = split * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < vocab_size
    vals = tl.load(
        logits + row * logits_row_stride + offsets,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    # torch.argmax: a NaN is greater than every number, and the first one wins.
    is_nan = (vals != vals) & mask
    nan_flag = is_nan.to(tl.int32)
    any_nan = tl.max(nan_flag, axis=0)
    first_nan = tl.argmax(nan_flag, axis=0)
    clean = tl.where(is_nan, -float("inf"), vals)
    max_val = tl.max(clean, axis=0)
    first_max = tl.argmax(clean, axis=0)
    local_index = tl.where(any_nan > 0, first_nan, first_max)
    out_val = tl.where(any_nan > 0, float("nan"), max_val)
    out_offset = row * num_splits + split
    tl.store(partial_vals + out_offset, out_val)
    tl.store(partial_indices + out_offset, split * BLOCK + local_index)


@triton.jit(do_not_specialize=["BS", "sim_len"])
def _chain_greedy_finish_kernel(
    partial_vals,
    partial_indices,
    candidates,
    retrieve_index,
    retrieve_next_token,
    retrieve_next_sibling,
    seq_lens,
    # verify outputs
    predict,
    accept_index,
    accept_lens,
    # commit outputs
    new_seq_lens,
    bonus,
    last_steps,
    track_steps,
    correct,
    select,
    ids,
    # the committed lengths' relay: publish_lens[req_pool_indices[b]] (PUBLISH)
    publish_lens,
    req_pool_indices,
    BS,
    sim_len,
    SEQ_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SPLIT_BLOCK: tl.constexpr,
    SIMULATE: tl.constexpr,
    REAL_DRAFT_TOKENS: tl.constexpr,
    TRACK_INTERVAL: tl.constexpr,
    PUBLISH: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    base = b * WIDTH
    cols = tl.arange(0, BLOCK)
    in_row = cols < WIDTH

    # ---- the rows' argmax (torch.argmax over the full row), as int64 in registers
    splits = tl.arange(0, SPLIT_BLOCK)
    in_splits = splits < NUM_SPLITS
    target = tl.zeros([BLOCK], dtype=tl.int64)
    for j in tl.static_range(WIDTH):
        pv = tl.load(
            partial_vals + (base + j) * NUM_SPLITS + splits,
            mask=in_splits,
            other=-float("inf"),
        )
        is_nan = (pv != pv) & in_splits
        nan_flag = is_nan.to(tl.int32)
        any_nan = tl.max(nan_flag, axis=0)
        first_nan = tl.argmax(nan_flag, axis=0)
        clean = tl.where(is_nan, -float("inf"), pv)
        first_max = tl.argmax(clean, axis=0)
        split = tl.where(any_nan > 0, first_nan, first_max)
        token = tl.load(partial_indices + (base + j) * NUM_SPLITS + split).to(tl.int64)
        target = tl.where(cols == j, token, target)

    # ---- verify_tree_greedy over the request's tree (zeros / -1 where it writes
    # nothing), with the target of a node read from the registers
    last = tl.load(retrieve_index + base).to(tl.int64)
    first = last
    acc = tl.where(cols == 0, last, -1)
    pred = tl.zeros([BLOCK], dtype=tl.int64)
    num = last * 0
    cur = last * 0
    done = last != last  # noqa: PLR0124 -- Triton scalar false
    for _ in tl.static_range(1, WIDTH):
        active = ~done
        cur = tl.load(retrieve_next_token + base + cur, mask=active, other=-1)
        cur = cur.to(tl.int64)
        want = tl.sum(tl.where(cols == last - base, target, 0), axis=0)
        matched = last != last  # noqa: PLR0124 -- Triton scalar false
        for _ in tl.static_range(WIDTH):
            searching = active & (cur != -1) & ~matched
            node = tl.load(retrieve_index + base + cur, mask=searching, other=0)
            draft = tl.load(candidates + base + cur, mask=searching, other=0)
            hit = searching & (draft.to(tl.int64) == want)
            pred = tl.where(hit & (cols == last - base), want, pred)
            num = num + hit.to(tl.int64)
            acc = tl.where(hit & (cols == num), node.to(tl.int64), acc)
            last = tl.where(hit, node.to(tl.int64), last)
            matched = matched | hit
            sibling = tl.load(
                retrieve_next_sibling + base + cur, mask=searching & ~hit, other=-1
            )
            cur = tl.where(searching & ~hit, sibling.to(tl.int64), cur)
        done = done | (active & ~matched)
    want = tl.sum(tl.where(cols == last - base, target, 0), axis=0)
    pred = tl.where(cols == last - base, want, pred)

    if SIMULATE:
        # spec_utils.generate_simulated_accept_index for the drawn length
        acc = tl.where(cols < sim_len, first + cols, -1)
        num = sim_len.to(tl.int64) - 1
        if REAL_DRAFT_TOKENS:
            nxt = tl.minimum(cols + 1, WIDTH - 1)
            drafted = tl.load(candidates + base + nxt, mask=in_row, other=0)
            pred = tl.where(
                cols < sim_len - 1,
                drafted.to(tl.int32).to(tl.int64),
                tl.where(cols == sim_len - 1, target.to(tl.int32).to(tl.int64), pred),
            )
        else:
            pred = tl.full([BLOCK], 100, dtype=tl.int64)

    accepted = num + 1
    tl.store(predict + base + cols, pred.to(tl.int32), mask=in_row)
    tl.store(accept_index + base + cols, acc.to(tl.int32), mask=in_row)
    tl.store(accept_lens + b, accepted.to(tl.int32))

    # ---- _verify_commit_outputs_kernel on the values above
    length = tl.load(seq_lens + b * SEQ_STRIDE).to(tl.int64)
    idx = tl.sum(tl.where(cols == accepted - 1, acc, 0), axis=0)
    tl.store(last_steps + b, idx - base)
    tl.store(correct + b, (accepted - 1).to(correct.dtype.element_ty))
    tl.store(select + b, base + accepted - 1)
    tl.store(ids + base + cols, pred.to(tl.int32).to(tl.int64), mask=in_row)
    if TRACK_INTERVAL > 0:
        post_length = length + accepted
        crossing = length // TRACK_INTERVAL != post_length // TRACK_INTERVAL
        tracking_position = tl.maximum(
            post_length // TRACK_INTERVAL * TRACK_INTERVAL - length - 1, 0
        )
        track = tl.sum(tl.where(cols == tracking_position, acc, 0), axis=0) - base
        tl.store(track_steps + b, tl.where(crossing, track, -1))
    token = tl.sum(tl.where(cols == idx - base, pred, 0), axis=0)
    tl.store(new_seq_lens + b, (length + accepted).to(new_seq_lens.dtype.element_ty))
    if PUBLISH:
        # FutureMap.publish's scatter of the committed lengths
        row = tl.load(req_pool_indices + b).to(tl.int64)
        tl.store(
            publish_lens + row, (length + accepted).to(publish_lens.dtype.element_ty)
        )
    tl.store(bonus + b, token.to(tl.int32).to(bonus.dtype.element_ty))


_scratch: dict = {}


def _partial_scratch(rows: int, num_splits: int, device) -> tuple:
    """The first launch's (max, index) pairs, which only the second launch of the
    same call reads: one buffer pair per shape instead of two allocations a call."""
    key = (rows, num_splits, device)
    scratch = _scratch.get(key)
    if scratch is None:
        if len(_scratch) >= 64:
            _scratch.clear()
        scratch = _scratch[key] = (
            torch.empty((rows, num_splits), dtype=torch.float32, device=device),
            torch.empty((rows, num_splits), dtype=torch.int32, device=device),
        )
    return scratch


class ChainGreedyVerify(NamedTuple):
    """The verify outputs of ``eagle_sample`` and the commit outputs of
    ``prepare_verify_commit_outputs`` for a greedy chain."""

    predict: torch.Tensor
    accept_lens: torch.Tensor
    accept_index: torch.Tensor
    new_seq_lens: torch.Tensor
    bonus: torch.Tensor
    commit_steps: tuple
    draft_extend_inputs: tuple


def chain_greedy_verify_applies(
    logits: torch.Tensor,
    candidates: torch.Tensor,
    retrieve_index: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    seq_lens: torch.Tensor,
) -> bool:
    """Whether ``chain_greedy_verify`` takes these operands: fp logits
    ``[bs * width, vocab]`` with contiguous rows, contiguous ``[bs, width]`` int64
    tree tensors, 1-D integer lengths."""
    if not (
        logits.is_cuda
        and logits.dim() == 2
        and logits.stride(1) == 1
        and logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and candidates.dim() == 2
        and seq_lens.dim() == 1
        and seq_lens.dtype in (torch.int32, torch.int64)
        and seq_lens.device == logits.device
    ):
        return False
    bs, width = candidates.shape
    if not (
        0 < width <= _MAX_WIDTH
        and bs > 0
        and logits.shape[0] == bs * width
        and seq_lens.shape[0] == bs
        and logits.shape[1] > 0
        and triton.cdiv(logits.shape[1], _ARGMAX_BLOCK) <= _MAX_SPLITS
    ):
        return False
    for t in (candidates, retrieve_index, retrieve_next_token, retrieve_next_sibling):
        if not (
            t.shape == candidates.shape
            and t.dtype == torch.int64
            and t.is_contiguous()
            and t.device == logits.device
        ):
            return False
    return True


def chain_greedy_verify(
    logits: Optional[torch.Tensor],
    candidates: torch.Tensor,
    retrieve_index: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    mamba_track_interval: int = 0,
    simulated_acc_len: Optional[int] = None,
    real_draft_tokens: bool = False,
    bonus_dtype=torch.int32,
    publish_lens: Optional[torch.Tensor] = None,
    req_pool_indices: Optional[torch.Tensor] = None,
    row_max: Optional[RowMax] = None,
) -> ChainGreedyVerify:
    """Greedy chain verify of ``logits`` (operands as
    ``chain_greedy_verify_applies``) with the commit outputs.

    ``simulated_acc_len``: the injected acceptance length (SGLANG_SIMULATE_ACC_LEN)
    drawn on the host, None when off; ``real_draft_tokens``: its token mode.
    ``publish_lens``: a per-request-row buffer that also receives the committed
    lengths, at ``req_pool_indices`` (1-D contiguous integers, one per request).
    ``row_max``: what the lm_head left instead of logits (made with ``nan_is_max``);
    the first launch is then skipped. ``chain_greedy_verify_applies`` takes its
    ``vals`` for the logits.
    """
    bs, width = candidates.shape
    if row_max is None:
        rows, vocab = logits.shape
        device = logits.device
        num_splits = triton.cdiv(vocab, _ARGMAX_BLOCK)
        partial_vals, partial_indices = _partial_scratch(rows, num_splits, device)
    else:
        partial_vals, partial_indices = row_max
        rows, num_splits = partial_vals.shape
        device = partial_vals.device
    if _JOIN_RESULT:
        # The two results the scheduler reads on the host, back to back in one
        # allocation: GenerationBatchResult.copy_to_cpu copies them as one tensor.
        result = torch.empty((rows + bs,), dtype=torch.int32, device=device)
        predict, accept_lens = result[:rows], result[rows:]
    else:
        predict = torch.empty((rows,), dtype=torch.int32, device=device)
        accept_lens = torch.empty((bs,), dtype=torch.int32, device=device)
    accept_index = torch.empty((bs, width), dtype=torch.int32, device=device)
    new_seq_lens = torch.empty(
        (bs,), dtype=torch.promote_types(seq_lens.dtype, torch.int32), device=device
    )
    bonus = torch.empty((bs,), dtype=bonus_dtype, device=device)
    last_steps = torch.empty((bs,), dtype=torch.int64, device=device)
    track_steps = (
        torch.empty((bs,), dtype=torch.int64, device=device)
        if mamba_track_interval
        else None
    )
    correct = torch.empty((bs,), dtype=torch.int32, device=device)
    select = torch.empty((bs,), dtype=torch.int64, device=device)
    ids = torch.empty((rows,), dtype=torch.int64, device=device)

    if row_max is None:
        fast_launch(
            _row_argmax_partial_kernel,
            (rows, num_splits),
            logits,
            partial_vals,
            partial_indices,
            logits.stride(0),
            vocab,
            num_splits,
            BLOCK=_ARGMAX_BLOCK,
            num_warps=8,
        )
    simulate = simulated_acc_len is not None
    publish = publish_lens is not None
    if publish:
        assert (
            req_pool_indices is not None
            and req_pool_indices.dim() == 1
            and req_pool_indices.is_contiguous()
            and req_pool_indices.shape[0] >= bs
            and req_pool_indices.dtype in (torch.int32, torch.int64)
            and publish_lens.dim() == 1
            and publish_lens.is_contiguous()
        ), "the committed lengths' relay needs contiguous 1-D request rows"
    fast_launch(
        _chain_greedy_finish_kernel,
        (bs,),
        partial_vals,
        partial_indices,
        candidates,
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        seq_lens,
        predict,
        accept_index,
        accept_lens,
        new_seq_lens,
        bonus,
        last_steps,
        track_steps if track_steps is not None else last_steps,
        correct,
        select,
        ids,
        publish_lens if publish else new_seq_lens,
        req_pool_indices if publish else seq_lens,
        bs,
        int(simulated_acc_len) if simulate else 0,
        SEQ_STRIDE=seq_lens.stride(0),
        WIDTH=width,
        BLOCK=next_power_of_2(width),
        NUM_SPLITS=num_splits,
        SPLIT_BLOCK=next_power_of_2(num_splits),
        SIMULATE=simulate,
        REAL_DRAFT_TOKENS=bool(real_draft_tokens),
        TRACK_INTERVAL=int(mamba_track_interval),
        PUBLISH=publish,
        num_warps=1 if row_max is None else 8,
    )
    return ChainGreedyVerify(
        predict=predict,
        accept_lens=accept_lens,
        accept_index=accept_index,
        new_seq_lens=new_seq_lens,
        bonus=bonus,
        commit_steps=(last_steps, track_steps),
        draft_extend_inputs=(correct, select, ids),
    )
