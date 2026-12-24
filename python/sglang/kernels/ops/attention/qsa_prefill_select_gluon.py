"""QSA prefill block selection without a score matrix, in Gluon for gfx1250.

Same blocks, bit for bit, as ``qsa_mqa_gluon`` scores + the stable top-k + the expansion.
Those write every score to memory and read it back; of a row's thousands of scores only
512 matter. Here a sample of the row's keys gives a bound that a little more than 512
scores reach, the score kernel keeps only those, in column order, and the selection reads
the short lists. A row whose sample misled (fewer than 512 scores reach the bound, or a
list overflows) is flagged and selected again by a kernel that needs no bound.
"""

from __future__ import annotations

import functools

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import cdna5

from sglang.kernels.ops.attention.qsa_mqa_gluon import (
    _NO_ROW,
    _divide,
    _head_scores,
    _layouts,
)

_BLOCK_M = 16
_BLOCK_N = 64
_TOPK = 512
_RATIO = 4
# Entries of a list that the selection reads at once: one cache line.
_CHUNK = 16
# Appends between two looks at whether a lane has more of them.
_GROUP = 4
# Below these sizes the scores, their top-k and the expansion are as fast or faster
# (measured on MI455X, 2304 to 16384 rows by 4096 to 40000 keys).
_MIN_ROWS = 2304
_MIN_WIDTH = 16385
# Bytes of candidate lists held at once; more rows go in several rounds.
_LIST_BYTES = 4 << 30


@gluon.jit
def _load_int(values, row, mask):
    """The caller's row tensors are int32 or int64."""
    return gl.load(values + row, mask=mask, other=0).to(gl.int32)


@gluon.jit
def _bits_set(x):
    x = x.to(gl.uint32, bitcast=True)
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F
    return ((x * 0x01010101) >> 24).to(gl.int32, bitcast=True)


@gluon.jit
def _qsa_prefill_filter_kernel(
    q,
    k,
    bounds,
    lists,
    counts,
    row_starts,
    row_ends,
    rows,
    keys,
    spans,
    score_scale,
    HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SPAN: gl.constexpr,
    CAP: gl.constexpr,
    SMEM: gl.constexpr,
    MMA: gl.constexpr,
    LANES: gl.constexpr,
    SCRATCH: gl.constexpr,
    GROUP: gl.constexpr,
    num_warps: gl.constexpr,
):
    """``_qsa_prefill_scores_kernel`` with a list instead of the store: entry e of
    ``lists[row, span]`` is (score bits << 32 | column), ``counts[row, span]`` how many
    scores reached the bound (entries past CAP are dropped)."""
    Q_OP: gl.constexpr = gl.DotOperandLayout(0, MMA, 8)
    K_OP: gl.constexpr = gl.DotOperandLayout(1, MMA, 8)
    HALF: gl.constexpr = BLOCK_N // 2
    PAIR: gl.constexpr = gl.SliceLayout(2, LANES)
    ROWS: gl.constexpr = gl.SliceLayout(1, PAIR)
    first_row = gl.program_id(0) * BLOCK_M
    span = gl.program_id(1)
    first_col = span * SPAN

    row = first_row + gl.arange(0, BLOCK_M, layout=ROWS)
    in_range = row < rows
    starts = _load_int(row_starts, row, in_range)
    ends = gl.minimum(_load_int(row_ends, row, in_range), keys)
    bound = gl.load(bounds + row, mask=in_range, other=0.0)
    lengths = ends - starts
    starts = gl.where(lengths > first_col, starts, _NO_ROW)
    start = gl.min(starts, axis=0)
    if start == _NO_ROW:
        return

    q_row = gl.arange(0, HEADS * BLOCK_M, layout=gl.SliceLayout(1, Q_OP))
    q_dim = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, Q_OP))
    q_pos = (first_row + q_row % BLOCK_M).to(gl.int64) * HEADS + q_row // BLOCK_M
    queries = gl.load(
        q + q_pos[:, None] * HEAD_DIM + q_dim[None, :],
        mask=(first_row + q_row % BLOCK_M < rows)[:, None],
        other=0.0,
    ).to(gl.bfloat16)

    buffers = gl.allocate_shared_memory(
        k.dtype.element_ty, [2, BLOCK_N, HEAD_DIM], SMEM
    )
    k_desc = cdna5.tdm.make_tensor_descriptor(
        base=k,
        shape=(keys, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        block_shape=(BLOCK_N, HEAD_DIM),
        layout=SMEM,
    )
    inverse = 1.0 / score_scale
    half = gl.arange(0, 2, layout=gl.SliceLayout(0, PAIR))
    offs = gl.arange(0, HALF, layout=gl.SliceLayout(0, gl.SliceLayout(1, LANES)))
    weights = gl.full([HALF], 1, gl.int32, layout=offs.type.layout) << offs
    minus_two = gl.full([BLOCK_M, 2], -2, gl.int32, layout=PAIR)
    scratch = gl.allocate_shared_memory(gl.float32, [BLOCK_M, 2, HALF], SCRATCH)
    # The buffer offsets are 32-bit: they count from the first list of these rows.
    lists += first_row.to(gl.int64) * spans * CAP
    row_list = ((row - first_row) * spans + span) * CAP
    found = gl.zeros([BLOCK_M], gl.int32, layout=ROWS)
    # One pass a request; a block of rows only holds several where requests meet.
    while start != _NO_ROW:
        mine = starts == start
        longest = gl.max(gl.where(mine, lengths, 0), axis=0)
        limit = gl.where(mine, lengths, 0)
        cdna5.tdm.async_load(k_desc, [start + first_col, 0], buffers.index(0))
        for tile in range(gl.cdiv(gl.minimum(longest - first_col, SPAN), BLOCK_N)):
            col = first_col + tile * BLOCK_N
            next_key = start + col + BLOCK_N
            cdna5.tdm.async_load(k_desc, [next_key, 0], buffers.index((tile + 1) % 2))
            cdna5.tdm.async_wait(1)
            tile_keys = (
                buffers.index(tile % 2)
                .permute((1, 0))
                .load(layout=K_OP)
                .to(gl.bfloat16)
            )
            scores = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, layout=MMA)
            for head in gl.static_range(HEADS // 2):
                scores = scores + (
                    _head_scores(queries, tile_keys, head, BLOCK_M, HEAD_DIM)
                    + _head_scores(
                        queries, tile_keys, head + HEADS // 2, BLOCK_M, HEAD_DIM
                    )
                )
            scores = _divide(scores, score_scale, inverse)
            # A lane takes 32 columns of one row: a mask of those that reach the bound.
            piece = gl.convert_layout(gl.reshape(scores, [BLOCK_M, 2, HALF]), LANES)
            scratch.store(piece)
            missing = (piece - bound[:, None, None]).to(gl.int32, bitcast=True) >> 31
            left = ~gl.sum(missing & weights[None, None, :], axis=2)
            inside = gl.minimum(limit[:, None] - col - half[None, :] * HALF, HALF)
            # The columns past the end of a row do not count.
            left = left & gl.where(inside > 0, ~(minus_two << (inside - 1)), 0)
            in_lane = _bits_set(left)
            in_tile = gl.sum(in_lane, axis=1)
            # The second lane of a row appends behind the first.
            slot = found[:, None] + gl.where(
                half[None, :] == 1, in_tile[:, None] - in_lane, 0
            )
            busiest = gl.max(gl.max(in_lane, axis=1), axis=0)
            for _ in range(gl.cdiv(busiest, GROUP)):
                for _ in gl.static_range(GROUP):
                    # The lowest column of the mask, by the exponent of its bit.
                    lowest = left & -left
                    some = left != 0
                    exponent = lowest.to(gl.uint32, bitcast=True).to(gl.float32)
                    at = (exponent.to(gl.int32, bitcast=True) >> 23) - 127
                    at = gl.where(some, at, 0)
                    score = gl.sum(scratch.gather(at[:, :, None], axis=2), axis=2)
                    bits = score.to(gl.int32, bitcast=True).to(gl.int64) << 32
                    column = col + half[None, :] * HALF + at
                    # The mask moves the offset out of range: no branch.
                    cdna5.buffer_store(
                        bits | column.to(gl.int64),
                        lists,
                        row_list[:, None] + slot,
                        mask=some & (slot < CAP),
                    )
                    slot += some.to(gl.int32)
                    left = left ^ lowest
            found += in_tile
        cdna5.tdm.async_wait(0)
        start = gl.min(gl.where(starts > start, starts, _NO_ROW), axis=0)
    gl.store(counts + row.to(gl.int64) * spans + span, found, mask=in_range)


@functools.lru_cache(maxsize=None)
def _filter_layouts(head_dim: int):
    base = _layouts(head_dim)
    return dict(
        SMEM=base["SMEM"],
        MMA=base["MMA"],
        LANES=gl.BlockedLayout(
            [1, 1, _BLOCK_N // 2], [_BLOCK_M, 2, 1], [1, 1, 1], [2, 1, 0]
        ),
        # Neighbouring lanes in neighbouring banks, whatever column each of them reads.
        SCRATCH=gl.SwizzledSharedLayout(1, 1, 1, [1, 0, 2]),
    )


def launch_filter(q, k, bounds, lists, counts, row_starts, row_ends, span, cap):
    """``lists``: int64 [rows, spans, cap]; ``counts``: int32 [rows, spans]."""
    rows, heads, head_dim = q.shape
    spans = counts.shape[1]
    assert cap % _CHUNK == 0 and _BLOCK_M * spans * cap * 8 < 2**31, (
        "32-bit buffer offsets"
    )
    _qsa_prefill_filter_kernel[(triton.cdiv(rows, _BLOCK_M), spans)](
        q,
        k,
        bounds,
        lists,
        counts,
        row_starts,
        row_ends,
        rows,
        k.shape[0],
        spans,
        head_dim**0.5,
        HEADS=heads,
        HEAD_DIM=head_dim,
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        SPAN=span,
        CAP=cap,
        GROUP=_GROUP,
        num_warps=1,
        **_filter_layouts(head_dim),
    )


@gluon.jit
def _load_queries(q, first_row, rows, HEADS, HEAD_DIM, BLOCK_M, Q_OP: gl.constexpr):
    """[HEADS x BLOCK_M, HEAD_DIM]: a lane holds the same row of every head."""
    q_row = gl.arange(0, HEADS * BLOCK_M, layout=gl.SliceLayout(1, Q_OP))
    q_dim = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, Q_OP))
    q_pos = (first_row + q_row % BLOCK_M).to(gl.int64) * HEADS + q_row // BLOCK_M
    return gl.load(
        q + q_pos[:, None] * HEAD_DIM + q_dim[None, :],
        mask=(first_row + q_row % BLOCK_M < rows)[:, None],
        other=0.0,
    ).to(gl.bfloat16)


@gluon.jit
def _score_keys(
    queries,
    k,
    key,
    keys,
    score_scale,
    inverse,
    HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_M: gl.constexpr,
    K_OP: gl.constexpr,
):
    """The scores of the keys ``key``, read with plain loads; the sums of the score kernel."""
    k_dim = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(1, K_OP))
    tile = gl.load(
        k + key[None, :].to(gl.int64) * HEAD_DIM + k_dim[:, None],
        mask=(key < keys)[None, :],
        other=0.0,
    ).to(gl.bfloat16)
    scores = gl.zeros([BLOCK_M, tile.shape[1]], gl.float32, layout=K_OP.parent)
    for head in gl.static_range(HEADS // 2):
        scores = scores + (
            _head_scores(queries, tile, head, BLOCK_M, HEAD_DIM)
            + _head_scores(queries, tile, head + HEADS // 2, BLOCK_M, HEAD_DIM)
        )
    return _divide(scores, score_scale, inverse)


@gluon.jit
def _sample_scores(
    queries,
    k,
    start,
    index,
    lengths,
    longest,
    keys,
    score_scale,
    inverse,
    HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_M: gl.constexpr,
    SAMPLE: gl.constexpr,
    K_OP: gl.constexpr,
):
    col = (index.to(gl.int64) * longest // SAMPLE).to(gl.int32)
    key = start + gl.convert_layout(col, gl.SliceLayout(0, K_OP))
    scores = _score_keys(
        queries, k, key, keys, score_scale, inverse, HEADS, HEAD_DIM, BLOCK_M, K_OP
    )
    return gl.where(col[None, :] < lengths[:, None], scores, -1.0)


@gluon.jit
def _qsa_prefill_bound_kernel(
    q,
    k,
    bounds,
    row_starts,
    row_ends,
    rows,
    keys,
    parts,
    score_scale,
    HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_M: gl.constexpr,
    SAMPLE: gl.constexpr,
    PARTS: gl.constexpr,
    TOPK: gl.constexpr,
    ROUNDS: gl.constexpr,
    MMA: gl.constexpr,
    num_warps: gl.constexpr,
):
    """A bound a row that a little more than TOPK of its scores reach, from SAMPLE keys
    spread evenly over the row. It is a guess: the later kernels check it."""
    Q_OP: gl.constexpr = gl.DotOperandLayout(0, MMA, 8)
    K_OP: gl.constexpr = gl.DotOperandLayout(1, MMA, 8)
    first_row = gl.program_id(0) * BLOCK_M
    row = first_row + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, MMA))
    in_range = row < rows
    starts = _load_int(row_starts, row, in_range)
    ends = gl.minimum(_load_int(row_ends, row, in_range), keys)
    lengths = ends - starts
    # Rows of at most TOPK keys take them all.
    starts = gl.where(lengths > TOPK, starts, _NO_ROW)
    start = gl.min(starts, axis=0)
    if start == _NO_ROW:
        return
    queries = _load_queries(q, first_row, rows, HEADS, HEAD_DIM, BLOCK_M, Q_OP)
    inverse = 1.0 / score_scale
    bound = gl.zeros([BLOCK_M], gl.float32, layout=gl.SliceLayout(1, MMA))
    index = gl.arange(0, SAMPLE // PARTS, layout=gl.SliceLayout(0, MMA))
    while start != _NO_ROW:
        mine = starts == start
        longest = gl.max(gl.where(mine, lengths, 0), axis=0)
        # Interleaved sets of columns; they repeat where the row is shorter than the
        # sample. A loop the compiler cannot unroll (``parts`` is an argument): it would
        # hold the keys of all the sets in registers at once.
        none = gl.full([BLOCK_M, SAMPLE // PARTS], -1.0, gl.float32, layout=MMA)
        scores = (none,) * PARTS
        for part in range(parts):
            fresh = _sample_scores(
                queries, k, start, PARTS * index + part, lengths, longest, keys, score_scale,
                inverse, HEADS, HEAD_DIM, BLOCK_M, SAMPLE, K_OP,
            )  # fmt: skip
            scores = scores[1:] + (fresh,)
        # TOPK keys of the row leave ``expected`` in the sample, give or take its root.
        share = SAMPLE / longest.to(gl.uint32, bitcast=True).to(gl.float32)
        expected = TOPK * share
        rank = (expected + 6.0 * gl.sqrt(expected) + 6.0).to(gl.int32)
        low = gl.zeros([BLOCK_M], gl.float32, layout=gl.SliceLayout(1, MMA))
        top = scores[0]
        for i in gl.static_range(1, PARTS):
            top = gl.maximum(top, scores[i])
        high = gl.max(top, axis=1)
        for _ in range(ROUNDS):
            middle = 0.5 * (low + high)
            hits = gl.zeros([BLOCK_M, SAMPLE // PARTS], gl.int32, layout=MMA)
            for i in gl.static_range(PARTS):
                hits += (scores[i] >= middle[:, None]).to(gl.int32)
            reached = gl.sum(hits, axis=1)
            low = gl.where(reached >= rank, middle, low)
            high = gl.where(reached >= rank, high, middle)
        bound = gl.where(mine, low, bound)
        start = gl.min(gl.where(starts > start, starts, _NO_ROW), axis=0)
    gl.store(bounds + row, bound, mask=in_range)


@gluon.jit
def _count_up(mask, COLUMN: gl.constexpr):
    """How many of ``mask`` are set up to and with each element (scans need a plain layout)."""
    ones = gl.convert_layout(mask.to(gl.int32), gl.SliceLayout(1, COLUMN))
    upto = gl.sum(gl.cumsum(ones[:, None], axis=0), axis=1)
    return gl.convert_layout(upto, mask.type.layout)


@gluon.jit
def _store_tail(
    out, blocks, query_position, sequence_length, RATIO: gl.constexpr, L: gl.constexpr
):
    """The tokens behind the last whole block of the row, then -1, after ``blocks``."""
    offset = gl.arange(0, 32, layout=L)
    visible = query_position + 1
    tail = visible // RATIO * RATIO + offset
    valid = (tail < visible) & (tail < sequence_length)
    gl.store(
        out + blocks * RATIO + offset,
        gl.where(valid, tail, -1),
        mask=offset < RATIO - 1,
    )


@gluon.jit
def _qsa_prefill_pick_kernel(
    bounds,
    lists,
    counts,
    flags,
    row_starts,
    row_ends,
    query_positions,
    sequence_lengths,
    out,
    keys,
    spans,
    stride_out,
    TOPK: gl.constexpr,
    RATIO: gl.constexpr,
    SPAN: gl.constexpr,
    CAP: gl.constexpr,
    MAX_SPANS: gl.constexpr,
    CHUNKS: gl.constexpr,
    CHUNK: gl.constexpr,
    SCAN: gl.constexpr,
    PLAN: gl.constexpr,
    READ: gl.constexpr,
    COLUMN: gl.constexpr,
    TOKENS: gl.constexpr,
    num_warps: gl.constexpr,
):
    """The TOPK best entries of a row's lists, as tokens in ascending order. ``flags[row]``
    is not 0 where the lists do not hold them for certain; nothing is written then."""
    row = gl.program_id(0)
    start = _load_int(row_starts, row, True)
    length = gl.minimum(_load_int(row_ends, row, True), keys) - start
    position = _load_int(query_positions, row, True)
    sequence_length = _load_int(sequence_lengths, row, True)
    tokens = out + row.to(gl.int64) * stride_out
    ALL: gl.constexpr = gl.BlockedLayout([4], [32], [1], [0])
    ONE: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    if length <= TOPK:
        length = gl.maximum(length, 0)
        token = gl.arange(0, 4096, layout=ALL)
        width = TOPK * RATIO + RATIO - 1
        gl.store(
            tokens + token,
            gl.where(token < length * RATIO, token, -1),
            mask=token < width,
        )
        gl.store(flags + row, 0)
        _store_tail(tokens, length, position, sequence_length, RATIO, ONE)
        return

    # Which list a chunk of the row belongs to: the lists that end before it. A scan
    # runs across the lanes; the search below wants all of its values in every lane.
    first_list = row.to(gl.int64) * spans
    span = gl.arange(0, MAX_SPANS, layout=SCAN)
    held = gl.load(counts + first_list + span, mask=span * SPAN < length, other=0)
    total = gl.sum(held, axis=0)
    most = gl.max(held, axis=0)
    chunks_in = gl.cdiv(gl.minimum(held, CAP), CHUNK)
    end = gl.cumsum(chunks_in, axis=0)
    chunks = gl.sum(chunks_in, axis=0)
    if (total < TOPK) | (most > CAP) | (chunks > CHUNKS):
        # The reasons as bits: too few scores, a full list, too many chunks.
        why = gl.where(total < TOPK, 1, 0) + gl.where(most > CAP, 2, 0)
        gl.store(flags + row, why + gl.where(chunks > CHUNKS, 4, 0))
        return
    gl.store(flags + row, 0)
    end = gl.convert_layout(end, gl.SliceLayout(0, PLAN))
    chunks_in = gl.convert_layout(chunks_in, gl.SliceLayout(0, PLAN))
    held = gl.convert_layout(held, gl.SliceLayout(0, PLAN))
    chunk = gl.arange(0, CHUNKS, layout=gl.SliceLayout(1, PLAN))
    before = end[None, :] <= chunk[:, None]
    here = ~before & (end[None, :] - chunks_in[None, :] <= chunk[:, None])
    which = gl.sum(before.to(gl.int32), axis=1)
    skipped = gl.max(gl.where(before, end[None, :], 0), axis=1)
    in_list = gl.sum(gl.where(here, held[None, :], 0), axis=1)
    first = (chunk - skipped) * CHUNK
    entry = gl.arange(0, CHUNK, layout=gl.SliceLayout(0, READ))
    which = gl.convert_layout(which, gl.SliceLayout(1, READ))
    first = gl.convert_layout(first, gl.SliceLayout(1, READ))
    in_list = gl.convert_layout(in_list, gl.SliceLayout(1, READ))
    base = (first_list + which) * CAP + first
    data = gl.load(
        lists + base[:, None] + entry[None, :], mask=(in_list > 0)[:, None], other=0
    )
    valid = first[:, None] + entry[None, :] < in_list[:, None]
    # Scores are not negative: their bits compare as they do.
    bits = gl.where(valid, (data >> 32).to(gl.int32), -1)
    column = data.to(gl.int32)
    bits = gl.convert_layout(
        gl.reshape(bits, [CHUNKS * CHUNK]), gl.SliceLayout(1, TOKENS)
    )
    column = gl.convert_layout(
        gl.reshape(column, [CHUNKS * CHUNK]), gl.SliceLayout(1, TOKENS)
    )

    # reached(low) >= TOPK > reached(high); every entry of the lists reaches the bound.
    low = gl.maximum(gl.load(bounds + row).to(gl.int32, bitcast=True), 0)
    high = gl.max(bits, axis=0) + 1
    reached = total
    while (reached != TOPK) & (high - low > 1):
        middle = low + (high - low) // 2
        now = gl.sum((bits >= middle).to(gl.int32), axis=0)
        enough = now >= TOPK
        low = gl.where(enough, middle, low)
        high = gl.where(enough, high, middle)
        reached = gl.where(enough, now, reached)
    # Keys tied at the last score: the smallest columns.
    above = bits > low
    tied = bits == low
    need = TOPK - gl.sum(above.to(gl.int32), axis=0)
    chosen = above | (tied & (_count_up(tied, COLUMN) <= need))
    place = _count_up(chosen, COLUMN) - 1
    part = gl.arange(0, RATIO, layout=gl.SliceLayout(0, TOKENS))
    gl.store(
        tokens + place[:, None] * RATIO + part[None, :],
        column[:, None] * RATIO + part[None, :],
        mask=(chosen & (place < TOPK))[:, None],
    )
    _store_tail(tokens, TOPK, position, sequence_length, RATIO, ONE)


@gluon.jit
def _qsa_prefill_repair_kernel(
    q,
    k,
    flags,
    row_starts,
    row_ends,
    query_positions,
    sequence_lengths,
    out,
    rows,
    keys,
    stride_out,
    score_scale,
    HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    TOPK: gl.constexpr,
    RATIO: gl.constexpr,
    MMA: gl.constexpr,
    LANES: gl.constexpr,
    TOKENS: gl.constexpr,
    num_warps: gl.constexpr,
):
    """The flagged rows, without lists: bisect the last score that enters, scoring all keys
    again every round, then walk them once more in order. Slow, and exact for any scores."""
    Q_OP: gl.constexpr = gl.DotOperandLayout(0, MMA, 8)
    K_OP: gl.constexpr = gl.DotOperandLayout(1, MMA, 8)
    PAIR: gl.constexpr = gl.SliceLayout(2, LANES)
    ROWS: gl.constexpr = gl.SliceLayout(1, PAIR)
    HALF: gl.constexpr = BLOCK_N // 2
    first_row = gl.program_id(0) * BLOCK_M
    row = first_row + gl.arange(0, BLOCK_M, layout=ROWS)
    in_range = row < rows
    flagged = gl.load(flags + row, mask=in_range, other=0) != 0
    starts = _load_int(row_starts, row, in_range)
    ends = gl.minimum(_load_int(row_ends, row, in_range), keys)
    lengths = ends - starts
    starts = gl.where(flagged, starts, _NO_ROW)
    start = gl.min(starts, axis=0)
    if start == _NO_ROW:
        return
    queries = _load_queries(q, first_row, rows, HEADS, HEAD_DIM, BLOCK_M, Q_OP)
    inverse = 1.0 / score_scale
    offs_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, K_OP))
    half = gl.arange(0, 2, layout=gl.SliceLayout(0, PAIR))
    offs = gl.arange(0, HALF, layout=gl.SliceLayout(0, gl.SliceLayout(1, LANES)))
    part = gl.arange(0, RATIO, layout=gl.SliceLayout(0, gl.SliceLayout(1, TOKENS)))
    tokens = out + row.to(gl.int64) * stride_out
    PLACES: gl.constexpr = gl.SliceLayout(2, TOKENS)
    row_tokens = gl.convert_layout(row, gl.SliceLayout(1, PLACES)).to(gl.int64)
    row_tokens = out + row_tokens * stride_out
    while start != _NO_ROW:
        limit = gl.where(starts == start, lengths, 0)
        tiles = gl.cdiv(gl.max(limit, axis=0), BLOCK_N)
        # reached(low) >= TOPK > reached(high). Scores are not negative, NaN is above all.
        low = gl.zeros([BLOCK_M], gl.int32, layout=ROWS)
        high = gl.full([BLOCK_M], 0x7FFFFFFF, gl.int32, layout=ROWS)
        above = gl.zeros([BLOCK_M], gl.int32, layout=ROWS)
        for _ in range(32):
            middle = low + (high - low) // 2
            now = gl.zeros([BLOCK_M], gl.int32, layout=ROWS)
            for tile in range(tiles):
                scores = _score_keys(
                    queries, k, start + tile * BLOCK_N + offs_n, keys, score_scale,
                    inverse, HEADS, HEAD_DIM, BLOCK_M, K_OP,
                )  # fmt: skip
                piece = gl.convert_layout(gl.reshape(scores, [BLOCK_M, 2, HALF]), LANES)
                bits = gl.maximum(piece.to(gl.int32, bitcast=True), 0)
                cols = tile * BLOCK_N + half[None, :] * HALF
                inside = cols[:, :, None] + offs[None, None, :] < limit[:, None, None]
                hits = inside & (bits >= middle[:, None, None])
                now += gl.sum(gl.sum(hits.to(gl.int32), axis=2), axis=1)
            open_ = high - low > 1
            enough = now >= TOPK
            high = gl.where(open_ & ~enough, middle, high)
            above = gl.where(open_ & ~enough, now, above)
            low = gl.where(open_ & enough, middle, low)
        # ``above`` scores beat ``low``; the first ``need`` of those equal to it enter.
        need = TOPK - above
        written = gl.zeros([BLOCK_M], gl.int32, layout=ROWS)
        for tile in range(tiles):
            scores = _score_keys(
                queries, k, start + tile * BLOCK_N + offs_n, keys, score_scale,
                inverse, HEADS, HEAD_DIM, BLOCK_M, K_OP,
            )  # fmt: skip
            piece = gl.convert_layout(gl.reshape(scores, [BLOCK_M, 2, HALF]), LANES)
            bits = gl.maximum(piece.to(gl.int32, bitcast=True), 0)
            cols = tile * BLOCK_N + half[None, :] * HALF
            inside = cols[:, :, None] + offs[None, None, :] < limit[:, None, None]
            beat = gl.sum((inside & (bits > low[:, None, None])).to(gl.int32), axis=2)
            tied = gl.sum((inside & (bits == low[:, None, None])).to(gl.int32), axis=2)
            # What the first lane of a row takes comes before the second lane's.
            first_tied = gl.sum(gl.where(half[None, :] == 0, tied, 0), axis=1)
            first_beat = gl.sum(gl.where(half[None, :] == 0, beat, 0), axis=1)
            second = half[None, :] == 1
            left = need[:, None] - gl.where(second, first_tied[:, None], 0)
            taken = gl.minimum(first_tied, gl.maximum(need, 0))
            slot = written[:, None] + gl.where(second, (first_beat + taken)[:, None], 0)
            for j in gl.static_range(HALF):
                b = gl.sum(gl.amd.slice(bits, [BLOCK_M, 2, 1], [0, 0, j]), axis=2)
                here = cols + j < limit[:, None]
                equal = here & (b == low[:, None])
                take = (here & (b > low[:, None])) | (equal & (left > 0))
                take = take & (slot < TOPK)  # never past the row, whatever the scores
                block = gl.convert_layout(gl.where(take, cols + j, 0), PLACES)
                place = gl.convert_layout(slot, PLACES)
                gl.store(
                    row_tokens[:, None, None]
                    + (place * RATIO)[:, :, None]
                    + part[None, None, :],
                    (block * RATIO)[:, :, None] + part[None, None, :],
                    mask=gl.convert_layout(take, PLACES)[:, :, None],
                )
                slot += take.to(gl.int32)
                left -= equal.to(gl.int32)
            all_tied = gl.sum(tied, axis=1)
            written += gl.sum(beat, axis=1) + gl.minimum(all_tied, gl.maximum(need, 0))
            need -= all_tied
        start = gl.min(gl.where(starts > start, starts, _NO_ROW), axis=0)

    # The tokens behind the last whole block.
    visible = _load_int(query_positions, row, in_range) + 1
    sequence_length = _load_int(sequence_lengths, row, in_range)
    for j in gl.static_range(2):
        offset = half[None, :] + 2 * j
        tail = (visible // RATIO * RATIO)[:, None] + offset
        valid = (tail < visible[:, None]) & (tail < sequence_length[:, None])
        gl.store(
            tokens[:, None] + TOPK * RATIO + offset,
            gl.where(valid, tail, -1),
            mask=flagged[:, None] & (offset < RATIO - 1),
        )


@functools.lru_cache(maxsize=None)
def _bound_layout(sample: int, num_warps: int):
    """A wave holds the 16 rows and ``sample / num_warps`` neighbouring columns."""
    tiles = (sample // 16 // num_warps).bit_length() - 1
    warps = num_warps.bit_length() - 1
    return gl.amd.AMDWMMALayout(
        3,
        True,
        [[0, 1 << (tiles + i)] for i in range(warps)],
        [[0, 1 << i] for i in range(tiles)],
        [_BLOCK_M, 16, 32],
    )


@functools.lru_cache(maxsize=None)
def _pick_layouts(max_spans: int, chunks: int):
    return dict(
        SCAN=gl.BlockedLayout([max_spans // 32], [32], [1], [0]),
        PLAN=gl.BlockedLayout([chunks // 32, max_spans], [32, 1], [1, 1], [1, 0]),
        READ=gl.BlockedLayout([chunks // 32, _CHUNK], [32, 1], [1, 1], [1, 0]),
        COLUMN=gl.BlockedLayout([chunks * _CHUNK // 32, 1], [32, 1], [1, 1], [1, 0]),
        TOKENS=gl.BlockedLayout(
            [chunks * _CHUNK // 32, _RATIO], [32, 1], [1, 1], [1, 0]
        ),
    )


def launch_bound(q, k, bounds, row_starts, row_ends, sample=1024, rounds=10):
    """8 waves, 256 keys at a time."""
    rows, heads, head_dim = q.shape
    parts = sample // 256
    _qsa_prefill_bound_kernel[(triton.cdiv(rows, _BLOCK_M),)](
        q, k, bounds, row_starts, row_ends, rows, k.shape[0], parts, head_dim**0.5,
        HEADS=heads, HEAD_DIM=head_dim, BLOCK_M=_BLOCK_M, SAMPLE=sample, PARTS=parts,
        TOPK=_TOPK, ROUNDS=rounds, MMA=_bound_layout(256, 8), num_warps=8,
    )  # fmt: skip


def launch_pick(
    bounds, lists, counts, flags, row_starts, row_ends, query_positions,
    sequence_lengths, out, keys, span, chunks=128,
):  # fmt: skip
    rows, spans, cap = lists.shape
    max_spans = max(triton.next_power_of_2(spans), 32)
    _qsa_prefill_pick_kernel[(rows,)](
        bounds, lists, counts, flags, row_starts, row_ends, query_positions,
        sequence_lengths, out, keys, spans, out.stride(0), TOPK=_TOPK, RATIO=_RATIO,
        SPAN=span, CAP=cap, MAX_SPANS=max_spans, CHUNKS=chunks, CHUNK=_CHUNK,
        num_warps=1, **_pick_layouts(max_spans, chunks),
    )  # fmt: skip


def launch_repair(
    q, k, flags, row_starts, row_ends, query_positions, sequence_lengths, out
):
    rows, heads, head_dim = q.shape
    layouts = _filter_layouts(head_dim)
    _qsa_prefill_repair_kernel[(triton.cdiv(rows, _BLOCK_M),)](
        q, k, flags, row_starts, row_ends, query_positions, sequence_lengths, out,
        rows, k.shape[0], out.stride(0), head_dim**0.5, HEADS=heads, HEAD_DIM=head_dim,
        BLOCK_M=_BLOCK_M, BLOCK_N=_BLOCK_N, TOPK=_TOPK, RATIO=_RATIO,
        MMA=layouts["MMA"], LANES=layouts["LANES"],
        TOKENS=gl.BlockedLayout([1, 1, _RATIO], [_BLOCK_M, 2, 1], [1, 1, 1], [2, 1, 0]),
        num_warps=1,
    )  # fmt: skip


def select_sizes(width: int):
    """(sample, span, chunks) for rows of up to ``width`` keys.

    One key in 16 is sampled at least (one in 32 past 32768): about 32 of a row's best 512
    then lie in the sample, and a bound 6 spreads + 6 deeper misses once in 1e8 rows. In
    744k rows of real prompts none missed, 1.1k scores a row passed on average, 1.7k at
    most. A list has room for its whole span: the best blocks of real rows cluster."""
    if width <= 16384:
        return 1024, 2048, 128
    if width <= 32768:
        return 2048, 2048, 128
    return 2048, 2048, 256


def can_select_prefill_tokens(q: torch.Tensor, k: torch.Tensor, width: int) -> bool:
    """Four heads of 128 in bf16, and enough rows and keys. The caller checks the GPU, and
    that it wants 512 blocks of 4 tokens."""
    return (
        q.dtype == k.dtype == torch.bfloat16
        and tuple(q.shape[1:]) == (4, 128)
        and q.shape[0] >= _MIN_ROWS
        and width >= _MIN_WIDTH
    )


def select_prefill_tokens(
    q, k, row_starts, row_ends, query_positions, sequence_lengths, width, out
):
    """``out[row]`` = the tokens of the row's TOPK best blocks, as ``qsa_mqa_gluon`` scores +
    stable top-k + expansion give them. ``k``: [keys, head_dim]; ``width``: at least the
    longest row; int32 or int64 row tensors, all contiguous. Returns the flags of the rows that
    needed the repair (none, unless the sample of a row misled)."""
    rows = q.shape[0]
    sample, span, chunks = select_sizes(width)
    cap = span
    spans = triton.cdiv(width, span)
    step = _LIST_BYTES // (spans * cap * 8) // _BLOCK_M * _BLOCK_M
    step = min(max(step, _BLOCK_M), rows)
    bounds = torch.empty(rows, dtype=torch.float32, device=q.device)
    flags = torch.empty(rows, dtype=torch.int32, device=q.device)
    lists = torch.empty((step, spans, cap), dtype=torch.int64, device=q.device)
    counts = torch.empty((step, spans), dtype=torch.int32, device=q.device)
    launch_bound(q, k, bounds, row_starts, row_ends, sample)
    for a in range(0, rows, step):
        part = slice(a, min(a + step, rows))
        n = part.stop - a
        launch_filter(
            q[part], k, bounds[part], lists[:n], counts[:n], row_starts[part],
            row_ends[part], span, cap,
        )  # fmt: skip
        launch_pick(
            bounds[part], lists[:n], counts[:n], flags[part], row_starts[part],
            row_ends[part], query_positions[part], sequence_lengths[part], out[part],
            k.shape[0], span, chunks,
        )  # fmt: skip
    launch_repair(
        q, k, flags, row_starts, row_ends, query_positions, sequence_lengths, out
    )
    return flags
