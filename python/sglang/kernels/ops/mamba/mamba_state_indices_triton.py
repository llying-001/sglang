"""Fused replay-prep state-indices kernel for the mamba cuda-graph path.

``MambaAttnBackendBase._replay_metadata`` refreshes the captured per-bs
``state_indices_list`` buffer before every cuda-graph replay. The reference
form is a chain of dispatched aten ops whose host cost shows up in the bs=1
MTP inter-phase seam:

    req_pool_indices[valid_bs:] = 0             # zero padded rows (side effect)
    mamba_indices = mapping[req_pool_indices]   # get_mamba_indices gather
    mamba_indices = translate(mamba_indices)    # identity for the static pool
    mamba_indices[valid_bs:] = -1               # padding sentinel
    state_indices[:total_bs].copy_(mamba_indices)

This module fuses that chain into a single launch.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.fast_launch import fast_launch


@triton.jit(do_not_specialize=["valid_bs", "total_bs"])
def _fused_replay_state_indices_kernel(
    req_pool_indices_ptr,  # (total_bs,) int64 — static replay buffer
    mamba_map_ptr,  # (req_pool_size,) int32 — req_index_to_mamba_index_mapping
    out_ptr,  # (total_bs,) int32 — state_indices_list[bs - 1]
    v2p_ptr,  # (num_slots + 1,) int64 — mamba virtual->physical, or unused
    valid_bs,
    total_bs,
    BS_UPPER: tl.constexpr,
    HAS_V2P: tl.constexpr,
):
    offs = tl.arange(0, BS_UPPER)
    in_range = offs < total_bs
    valid = offs < valid_bs
    req = tl.load(req_pool_indices_ptr + offs, mask=valid, other=0)
    idx = tl.load(mamba_map_ptr + req, mask=valid, other=0)
    if HAS_V2P:
        # Must gather before the padding sentinel, as the reference chain does.
        idx = tl.load(v2p_ptr + idx, mask=valid, other=0)
    out_val = tl.where(valid, idx.to(tl.int32), -1)
    tl.store(out_ptr + offs, out_val, mask=in_range)
    # Preserve the reference chain's side effect: padded rows of the static
    # req_pool_indices buffer are zeroed so captured kernels that gather
    # with them stay in-bounds.
    zeros = tl.zeros([BS_UPPER], dtype=req.dtype)
    tl.store(req_pool_indices_ptr + offs, zeros, mask=in_range & (~valid))


def fused_replay_state_indices(
    *,
    req_pool_indices: torch.Tensor,
    mamba_index_mapping: torch.Tensor,
    out_state_indices: torch.Tensor,
    valid_bs: int,
    total_bs: int,
    v2p: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fill the captured replay state-indices buffer in one launch.

    Mapping gather + padding sentinel + store into ``out_state_indices``, plus
    the reference chain's side effect of zeroing the padded rows of
    ``req_pool_indices``. Rows ``[valid_bs, total_bs)`` are padding: they get
    the ``-1`` sentinel (mamba kernels skip ``state_idx < 0``) and their
    ``req_pool_indices`` entries are zeroed.

    ``v2p`` is the mamba virtual->physical slot table, for a pool whose slot
    ids are virtual (the unified memory pool). Pass None when the mapping
    already yields physical slots (the static hybrid pool). The unified
    allocator runs the mamba sub-pool at page_size 1, so its translate is a
    plain table gather and folds into this launch.

    Returns the filled ``out_state_indices[:total_bs]`` view.
    """
    fast_launch(
        _fused_replay_state_indices_kernel,
        (1,),
        req_pool_indices,
        mamba_index_mapping,
        out_state_indices,
        v2p,
        valid_bs,
        total_bs,
        # Floored so one compiled variant serves every replay batch size.
        BS_UPPER=max(triton.next_power_of_2(total_bs), 64),
        HAS_V2P=v2p is not None,
    )
    return out_state_indices[:total_bs]


@triton.jit(do_not_specialize=["valid_bs", "total_bs", "qsl_step"])
def _fused_replay_metadata_kernel(
    req_pool_indices_ptr,  # (>= total_bs,) int64, static replay buffer
    mamba_map_ptr,  # (req_pool_size,) int32
    out_ptr,  # (total_bs,) int32, state_indices_list[bs - 1]
    v2p_ptr,  # mamba virtual->physical, or unused
    rows_ptr,  # (total_bs,) request rows, or unused
    units_ptr,  # (total_bs,) request units, or unused
    track_src_ptr,  # (>= total_bs,) track slots of this replay, or unused
    track_dst_ptr,  # (>= total_bs,) static track buffer, or unused
    qsl_ptr,  # (total_bs + 1,) query_start_loc
    valid_bs,
    total_bs,
    qsl_step,
    BS_UPPER: tl.constexpr,
    HAS_V2P: tl.constexpr,
    HAS_ROWS: tl.constexpr,
    HAS_UNITS: tl.constexpr,
    HAS_TRACK: tl.constexpr,
):
    offs = tl.arange(0, BS_UPPER)
    in_range = offs < total_bs
    valid = offs < valid_bs
    # The state indices, exactly as _fused_replay_state_indices_kernel.
    req = tl.load(req_pool_indices_ptr + offs, mask=valid, other=0)
    idx = tl.load(mamba_map_ptr + req, mask=valid, other=0)
    if HAS_V2P:
        idx = tl.load(v2p_ptr + idx, mask=valid, other=0)
    tl.store(out_ptr + offs, tl.where(valid, idx.to(tl.int32), -1), mask=in_range)
    zeros = tl.zeros([BS_UPPER], dtype=req.dtype)
    tl.store(req_pool_indices_ptr + offs, zeros, mask=in_range & (~valid))
    # _fill_request_source: a padded request is row 0 and unit -1. ``req`` is 0
    # on the padded rows, which is what the zeroed buffer holds for the copy.
    if HAS_ROWS:
        tl.store(rows_ptr + offs, req.to(rows_ptr.dtype.element_ty), mask=in_range)
    if HAS_UNITS:
        unit = tl.where(valid, req.to(units_ptr.dtype.element_ty), -1)
        tl.store(units_ptr + offs, unit, mask=in_range)
    if HAS_TRACK:
        track = tl.load(track_src_ptr + offs, mask=in_range, other=0)
        tl.store(track_dst_ptr + offs, track, mask=in_range)
    # query_start_loc: ``qsl_step`` tokens per request, the padded requests
    # empty, so entry i is min(i, valid_bs) * qsl_step for i in [0, total_bs].
    starts = tl.minimum(offs, valid_bs) * qsl_step
    tl.store(qsl_ptr + offs, starts.to(qsl_ptr.dtype.element_ty), mask=in_range)
    end = valid_bs * qsl_step
    tl.store(qsl_ptr + total_bs, end.to(qsl_ptr.dtype.element_ty))


def fused_replay_metadata(
    *,
    req_pool_indices: torch.Tensor,
    mamba_index_mapping: torch.Tensor,
    out_state_indices: torch.Tensor,
    valid_bs: int,
    total_bs: int,
    query_start_loc: torch.Tensor,
    tokens_per_request: int,
    v2p: Optional[torch.Tensor] = None,
    request_rows: Optional[torch.Tensor] = None,
    request_units: Optional[torch.Tensor] = None,
    track_indices: Optional[torch.Tensor] = None,
    out_track_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``fused_replay_state_indices`` plus the other per-replay refills of the
    mamba graph metadata, in the same launch:

    * ``request_rows[:total_bs]``: the request rows, 0 for a padded request,
    * ``request_units[:total_bs]``: the same rows as units (identity id space
      only), -1 for a padded request,
    * ``out_track_indices[:total_bs] = track_indices[:total_bs]`` (slot ids that
      need no translation only),
    * ``query_start_loc[: total_bs + 1]``: ``tokens_per_request`` tokens for
      every live request, none for a padded one.

    Returns the filled ``out_state_indices[:total_bs]`` view.
    """
    has_track = track_indices is not None
    assert not has_track or track_indices.dtype == out_track_indices.dtype
    fast_launch(
        _fused_replay_metadata_kernel,
        (1,),
        req_pool_indices,
        mamba_index_mapping,
        out_state_indices,
        v2p,
        request_rows,
        request_units,
        track_indices,
        out_track_indices if has_track else None,
        query_start_loc,
        valid_bs,
        total_bs,
        tokens_per_request,
        BS_UPPER=max(triton.next_power_of_2(total_bs), 64),
        HAS_V2P=v2p is not None,
        HAS_ROWS=request_rows is not None,
        HAS_UNITS=request_units is not None,
        HAS_TRACK=has_track,
    )
    return out_state_indices[:total_bs]
