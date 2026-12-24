"""QSA prefill block selection without a score matrix, on gfx1250: when it is used, its
scratch memory, its warm-up and the count of its slow rows. The kernels, and how they work,
are in ``qsa_prefill_select_gluon``."""

from __future__ import annotations

import functools
import logging
import time
from typing import Optional

import torch
import triton

from sglang.kernels.ops.attention.qsa_mqa import _is_gfx1250
from sglang.srt.utils.device import is_pin_memory_available

logger = logging.getLogger(__name__)

# Below these sizes the scores, their top-k and the expansion are as fast or faster
# (measured on MI455X, 2304 to 16384 rows by 4096 to 40000 keys).
_MIN_ROWS = 2304
_MIN_WIDTH = 16385
# Keys sampled a row: one in 32 at 256k tokens. The bound lies 6 spreads and 6 keys below
# what the best 512 blocks should leave in the sample.
_SAMPLE = 2048
# Columns of a list, which has room for all of them: the best blocks of real rows cluster.
_SPAN = 2048
_BLOCK_ROWS = 16
# Bytes of lists held at once: more rows go in several rounds. Where the device has less to
# give, half as much and so on down to the minimum, then not at all; a minute later the full
# size is tried again.
_LIST_BYTES = 4 << 30
_MIN_LIST_BYTES = 128 << 20
_SHORT_SECONDS = 60.0
# Rows selected twice are logged this often at most.
_LOG_SECONDS = 30.0
# One counter for each 16 rows of a batch.
_COUNTERS = 1 << 14

# After a failed allocation: the bytes that may be asked for, until when.
_short_of_memory = (0, 0.0)


@functools.lru_cache(maxsize=None)
def _gluon_select():
    try:
        from sglang.kernels.ops.attention import qsa_prefill_select_gluon
    except ImportError:  # Triton without Gluon's gfx1250 (cdna5) ops
        return None
    return qsa_prefill_select_gluon


def can_select_prefill_tokens(
    q: torch.Tensor, k: torch.Tensor, width: int, token_topk: int, compress_ratio: int
) -> bool:
    """Whether a batch selects its blocks here: gfx1250, 512 blocks of 4 tokens a row, four
    index query heads and one key head of 128 in bf16, enough rows and keys, and a Triton
    with the kernels. ``q``: [rows, heads, head_dim]; ``k``: [keys, heads, head_dim];
    ``width``: the longest row."""
    return (
        _is_gfx1250()
        and (token_topk, compress_ratio) == (2048, 4)
        and q.dtype == k.dtype == torch.bfloat16
        and (tuple(q.shape[1:]), tuple(k.shape[1:])) == ((4, 128), (1, 128))
        and q.shape[0] >= _MIN_ROWS
        and width >= _MIN_WIDTH
        and _gluon_select() is not None
    )


def _allocate(rows: int, spans: int, device):
    """(bounds, flags, lists, counts), the last two for as many rows as there is memory for,
    or None."""
    global _short_of_memory
    row_bytes = spans * _SPAN * 8
    allowed, until = _short_of_memory
    budget = _LIST_BYTES if time.monotonic() >= until else allowed
    while budget >= _MIN_LIST_BYTES:
        step = max(budget // (_BLOCK_ROWS * row_bytes), 1) * _BLOCK_ROWS
        step = min(step, rows)
        # Few sizes, so that the allocator keeps few blocks.
        size = triton.next_power_of_2(step * row_bytes)
        try:
            bounds = torch.empty(rows, dtype=torch.float32, device=device)
            flags = torch.empty(rows, dtype=torch.int32, device=device)
            counts = torch.empty((step, spans), dtype=torch.int32, device=device)
            lists = torch.empty(size // 8, dtype=torch.int64, device=device)
        except torch.OutOfMemoryError:
            budget = min(budget, size) // 2
            _short_of_memory = budget, time.monotonic() + _SHORT_SECONDS
            logger.warning(
                "QSA prefill selection: no %d MiB for its lists; %s for the next %.0f s.",
                size >> 20,
                f"at most {budget >> 20} MiB, in more rounds,"
                if budget >= _MIN_LIST_BYTES
                else "back to the score matrix",
                _SHORT_SECONDS,
            )
            continue
        lists = lists[: step * spans * _SPAN].view(step, spans, _SPAN)
        return bounds, flags, lists, counts
    return None


class _RepairLog:
    """How many rows were selected twice. The device counts; a copy of its counters is
    looked at once it has arrived, so nothing ever waits for the device."""

    def __init__(self, device):
        self.counters = torch.zeros(_COUNTERS, dtype=torch.int32, device=device)
        self.rows = self.logged_rows = self.logged = 0
        self.since = time.monotonic()
        self.copy = None

    def add(self, rows: int) -> None:
        self.rows += rows
        if self.copy is not None:
            host, arrived, copied_rows, seconds = self.copy
            if not arrived.query():
                return
            self.copy = None
            repaired = int(host.sum())
            if repaired > self.logged:
                logger.info(
                    "QSA prefill selection: %d of %d rows (over all layers) were selected "
                    "twice in the last %.0f s; that slows a batch by tens of ms.",
                    repaired - self.logged,
                    copied_rows - self.logged_rows,
                    seconds,
                )
            self.logged, self.logged_rows = repaired, copied_rows
            return
        now = time.monotonic()
        if now - self.since < _LOG_SECONDS or torch.cuda.is_current_stream_capturing():
            return
        host = torch.empty(
            _COUNTERS,
            dtype=torch.int32,
            pin_memory=is_pin_memory_available(self.counters.device),
        )
        host.copy_(self.counters, non_blocking=True)
        arrived = torch.cuda.Event()
        arrived.record()
        self.copy = host, arrived, self.rows, now - self.since
        self.since = now


@functools.lru_cache(maxsize=None)
def _repair_log(device: torch.device) -> _RepairLog:
    return _RepairLog(device)


def select_prefill_tokens(
    q, k, row_starts, row_ends, query_positions, sequence_lengths, width, out,
    large_lists=False,
) -> Optional[torch.Tensor]:  # fmt: skip
    """``out[row]`` = the tokens of the row's 512 best blocks, as ``qsa_mqa_gluon`` scores +
    stable top-k + expansion give them. ``k``: [keys, head_dim]; ``width``: at least the
    longest row; everything contiguous. Returns the flags of the rows that were selected twice
    (none, unless the sample of a row misled), or None, with ``out`` untouched, if the device
    has no memory for the lists. ``large_lists``: with the builds for lists of 2 GiB and
    more, whatever their size (for the warm-up)."""
    kernels, log = _gluon_select(), _repair_log(q.device)
    rows = q.shape[0]
    spans = triton.cdiv(width, _SPAN)
    scratch = _allocate(rows, spans, q.device)
    if scratch is None:
        return None
    bounds, flags, lists, counts = scratch
    step = lists.shape[0]
    # As the server passes them. Any other type would be one more build of every kernel.
    row_starts, row_ends, sequence_lengths = (
        x.to(torch.int32) for x in (row_starts, row_ends, sequence_lengths)
    )
    query_positions = query_positions.to(torch.int64)
    # 16 entries each; a row reads all of its lists' chunks at once.
    chunks = 128 if width <= 32768 else 256
    kernels.launch_bound(q, k, bounds, row_starts, row_ends, _SAMPLE)
    for a in range(0, rows, step):
        part = slice(a, min(a + step, rows))
        n = part.stop - a
        some = lists[:n]
        if large_lists:
            # Triton asks an argument for this before it looks at the tensor's storage.
            some.ptr_range = lambda: 1 << 31
        kernels.launch_filter(
            q[part], k, bounds[part], some, counts[:n], row_starts[part],
            row_ends[part], _SPAN, _SPAN,
        )  # fmt: skip
        kernels.launch_pick(
            bounds[part], some, counts[:n], flags[part], row_starts[part],
            row_ends[part], query_positions[part], sequence_lengths[part], out[part],
            k.shape[0], _SPAN, chunks,
        )  # fmt: skip
    kernels.launch_repair(
        q, k, flags, log.counters, row_starts, row_ends, query_positions,
        sequence_lengths, out,
    )  # fmt: skip
    log.add(rows)
    return flags


def prewarm_prefill_selection(profile, dtype, context_len: int, device) -> int:
    """Build every kernel ``select_prefill_tokens`` can reach with the index of ``profile``
    and requests of up to ``context_len`` tokens. The pick has one build up to 32768 keys,
    one up to 65536 and one more for every doubling; filter and pick have each of theirs
    twice, because Triton keys a build by whether a tensor's storage is below 2 GiB, as the
    lists of small batches are. Takes 8 MiB of lists at 256k tokens for either. Returns the
    number of selections run, 0 where no batch is selected here."""
    max_width = context_len // profile.compress_ratio
    q, k = (
        torch.empty((n, heads, profile.head_dim), dtype=dtype, device="meta")
        for n, heads in ((_MIN_ROWS, profile.n_heads), (max_width, profile.kv_heads))
    )
    if not can_select_prefill_tokens(
        q, k, max_width, profile.budget, profile.compress_ratio
    ):
        return 0
    rows, keys = _BLOCK_ROWS, 1024
    q = torch.zeros((rows, 4, 128), dtype=torch.bfloat16, device=device)
    k = torch.zeros((keys, 128), dtype=torch.bfloat16, device=device)
    starts = torch.zeros(rows, dtype=torch.int32, device=device)
    lengths = torch.full_like(starts, 4 * keys)
    positions = lengths.long() - 1
    out = torch.empty((rows, 2051), dtype=torch.int32, device=device)
    width, selections = 32768, 0
    while True:
        for large_lists in (False, True):
            flags = select_prefill_tokens(
                q, k, starts, starts + keys, positions, lengths, width, out, large_lists
            )
            selections += flags is not None
        if width >= max_width:
            return selections
        width *= 2
