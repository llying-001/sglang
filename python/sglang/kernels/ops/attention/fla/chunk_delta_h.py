# Adapted from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/common/chunk_delta_h.py
# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import functools
import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from torch.fx.experimental.symbolic_shapes import guard_or_false

from sglang.kernels.ops.attention.fla.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from sglang.kernels.ops.attention.fla.op import exp, exp2, safe_exp
from sglang.kernels.ops.attention.fla.utils import (
    autotune_cache_kwargs,
    is_nvidia_hopper,
)
from sglang.srt.utils import is_gfx1250_supported

NUM_WARPS = [2, 4] if is_nvidia_hopper else [2, 4, 8, 16]
CHUNK_SIZE = 64
GDN_CHUNK_H_BV = int(os.getenv("SGLANG_GDN_CHUNK_H_BV", "32"))
GDN_CHUNK_H_NUM_WARPS = int(os.getenv("SGLANG_GDN_CHUNK_H_NUM_WARPS", "4"))
GDN_CHUNK_H_NUM_STAGES = int(os.getenv("SGLANG_GDN_CHUNK_H_NUM_STAGES", "2"))


def _chunk_count_bucket(num_chunks: int) -> int:
    if guard_or_false(num_chunks <= 32):
        return 0
    if guard_or_false(num_chunks <= 128):
        return 1
    return 2


@triton.autotune(
    # Single hardcoded config. The kernel writes ht (final state) back into
    # initial_state in-place; with multiple configs, triton's autotune benchmark
    # phase invokes the kernel many times for timing and corrupts the cache pool,
    # producing silently wrong output on the first user request. Restoring via
    # `restore_value=["initial_state"]` works for unit tests but OOMs on
    # production-scale models (e.g. Kimi-Linear-48B at default mem_fraction)
    # because cloning the cache pool for each benchmark exceeds available memory.
    # NT_BUCKET is kept in the autotune key for forward-compatibility (allows
    # future per-bucket configs once the kernel is refactored to write final
    # state to a separate output buffer). The env knobs keep this single-config
    # property while allowing model/hardware-local validation of the selected
    # tile without corrupting the state pool through multi-config autotune.
    configs=[
        triton.Config(
            {"BV": GDN_CHUNK_H_BV},
            num_warps=GDN_CHUNK_H_NUM_WARPS,
            num_stages=GDN_CHUNK_H_NUM_STAGES,
        )
    ],
    key=["H", "K", "V", "BT", "USE_GK", "NT_BUCKET"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    initial_state,
    initial_state_indices,
    stride_init_state,
    cu_seqlens,
    chunk_offsets,
    track_state,
    track_chunk_idx,
    stride_track_state,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    INPLACE_UPDATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    NT_BUCKET: tl.constexpr,
    USE_EXP2: tl.constexpr,
    TRACK_STATE: tl.constexpr,
    LOAD_AHEAD: tl.constexpr = False,
):
    # Sequence-heads on grid axis 0: axis 1 stops at 65535.
    i_nh, i_v = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    # [BV, BK]
    b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([BV, 64], dtype=tl.float32)

    # calculate offset
    # Widen before the products: casting afterwards only widens a wrapped int32.
    bos, boh = bos.to(tl.int64), boh.to(tl.int64)
    h += (boh * H + i_h) * V * K
    v += (bos * H + i_h) * V
    k += (bos * Hg + i_h // (H // Hg)) * K
    w += (bos * H + i_h) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * H + i_h) * V
    stride_v = H * V
    stride_h = H * V * K
    stride_k = Hg * K
    stride_w = H * K

    # Slot stride comes from the caller (initial_state.stride(0)): the state pool
    # may be an envelope-strided view (page-major / unified memory), where the
    # per-slot pitch spans ALL layers' state, not H*V*K. int64: envelope pitches
    # overflow an int32 index product.
    index = tl.load(initial_state_indices + i_n).to(tl.int64)
    # Padded rows carry the -1 sentinel; the decode kernel guards on it
    # (fused_recurrent.py), the chunked extend path did not.
    valid_state = index >= 0
    h0 = initial_state + index * stride_init_state
    ht = initial_state + index * stride_init_state
    if USE_INITIAL_STATE:
        h0 = h0 + i_h * V * K
    if INPLACE_UPDATE:
        ht = ht + i_h * V * K

    if TRACK_STATE:
        i_track = tl.load(track_chunk_idx + i_n).to(tl.int32)
        p_track_base = track_state + i_n.to(tl.int64) * stride_track_state + i_h * V * K
    else:
        i_track = -1
        p_track_base = track_state

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K
    m_h1 = m_v[:, None] & m_k1[None, :]
    m_h2 = m_v[:, None] & m_k2[None, :]
    m_h3 = m_v[:, None] & m_k3[None, :]
    m_h4 = m_v[:, None] & m_k4[None, :]

    # load initial state
    if USE_INITIAL_STATE and valid_state:
        p_h0_1 = h0 + o_v[:, None] * K + o_k1[None, :]
        b_h1 += tl.load(p_h0_1, mask=m_h1, other=0.0).to(tl.float32)
        if K > 64:
            p_h0_2 = h0 + o_v[:, None] * K + o_k2[None, :]
            b_h2 += tl.load(p_h0_2, mask=m_h2, other=0.0).to(tl.float32)
        if K > 128:
            p_h0_3 = h0 + o_v[:, None] * K + o_k3[None, :]
            b_h3 += tl.load(p_h0_3, mask=m_h3, other=0.0).to(tl.float32)
        if K > 192:
            p_h0_4 = h0 + o_v[:, None] * K + o_k4[None, :]
            b_h4 += tl.load(p_h0_4, mask=m_h4, other=0.0).to(tl.float32)

    # main recurrence
    for i_t in range(NT):
        o_t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
        m_t = o_t < T
        p_h1 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k1[None, :]
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_h1)
        if K > 64:
            p_h2 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k2[None, :]
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=m_h2)
        if K > 128:
            p_h3 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k3[None, :]
            tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), mask=m_h3)
        if K > 192:
            p_h4 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k4[None, :]
            tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), mask=m_h4)

        # The constexpr guard must nest: MUSA triton evaluates both operands of
        # `TRACK_STATE and ...` and dereferences the None track_state pointer.
        # TODO(musa-triton): MUSA's Triton pin (srt_musa: triton==3.2.0) does not
        # short-circuit constexpr operands; upstream Triton >= 3.4 does. Merge
        # the two guards back into `if TRACK_STATE and i_t == i_track:` once the
        # MUSA pin moves to >= 3.4.
        if TRACK_STATE:
            if i_t == i_track:
                p_t1 = p_track_base + o_v[:, None] * K + o_k1[None, :]
                tl.store(p_t1, b_h1, mask=m_h1)
                if K > 64:
                    p_t2 = p_track_base + o_v[:, None] * K + o_k2[None, :]
                    tl.store(p_t2, b_h2, mask=m_h2)
                if K > 128:
                    p_t3 = p_track_base + o_v[:, None] * K + o_k3[None, :]
                    tl.store(p_t3, b_h3, mask=m_h3)
                if K > 192:
                    p_t4 = p_track_base + o_v[:, None] * K + o_k4[None, :]
                    tl.store(p_t4, b_h4, mask=m_h4)

        m_tv = m_t[:, None] & m_v[None, :]
        p_v = v + o_t[:, None] * stride_v + o_v[None, :]
        p_w = w + o_t[:, None] * stride_w + o_k1[None, :]
        b_w1 = tl.load(p_w, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        if LOAD_AHEAD:
            # The chunk's w, v and k do not depend on the state. Loading them together
            # makes each step of the recurrence wait for memory once, not three times.
            if K > 64:
                p_w = w + o_t[:, None] * stride_w + o_k2[None, :]
                b_w2 = tl.load(p_w, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_u = tl.load(p_v, mask=m_tv, other=0.0)
            p_k = k + o_k1[:, None] + o_t[None, :] * stride_k
            b_k1 = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
            if K > 64:
                p_k = k + o_k2[:, None] + o_t[None, :] * stride_k
                b_k2 = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
        b_v = tl.dot(b_w1, tl.trans(b_h1).to(b_w1.dtype))
        if K > 64:
            if not LOAD_AHEAD:
                p_w = w + o_t[:, None] * stride_w + o_k2[None, :]
                b_w2 = tl.load(p_w, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_v += tl.dot(b_w2, tl.trans(b_h2).to(b_w2.dtype))
        if K > 128:
            p_w = w + o_t[:, None] * stride_w + o_k3[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k3[None, :], other=0.0)
            b_v += tl.dot(b_w, tl.trans(b_h3).to(b_w.dtype))
        if K > 192:
            p_w = w + o_t[:, None] * stride_w + o_k4[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k4[None, :], other=0.0)
            b_v += tl.dot(b_w, tl.trans(b_h4).to(b_w.dtype))
        if not LOAD_AHEAD:
            b_u = tl.load(p_v, mask=m_tv, other=0.0)
        b_v = b_u - b_v

        if SAVE_NEW_VALUE:
            p_v = v_new + o_t[:, None] * stride_v + o_v[None, :]
            tl.store(p_v, b_v.to(p_v.dtype.element_ty), mask=m_tv)

        last_idx = min((i_t + 1) * BT, T) - 1
        if USE_G:
            b_g_last = tl.load(g + bos * H + last_idx * H + i_h)
            p_g = g + bos * H + i_h + o_t * H
            b_g = tl.load(p_g, mask=m_t, other=0.0)
            b_v = b_v * safe_exp(b_g_last - b_g)[:, None]
            b_g_last = exp(b_g_last)
            b_h1 = b_h1 * b_g_last
            if K > 64:
                b_h2 = b_h2 * b_g_last
            if K > 128:
                b_h3 = b_h3 * b_g_last
            if K > 192:
                b_h4 = b_h4 * b_g_last

        if USE_GK:
            o_k1 = tl.arange(0, 64)
            b_gk_last1 = tl.load(
                gk + (bos + last_idx) * H * K + i_h * K + o_k1,
                mask=(o_k1 < K),
                other=0.0,
            )
            if USE_EXP2:
                b_h1 *= exp2(b_gk_last1)[None, :]
            else:
                b_h1 *= exp(b_gk_last1)[None, :]
            if K > 64:
                o_k2 = 64 + o_k1
                b_gk_last2 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k2,
                    mask=(o_k2 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h2 *= exp2(b_gk_last2)[None, :]
                else:
                    b_h2 *= exp(b_gk_last2)[None, :]
            if K > 128:
                o_k3 = 128 + o_k1
                b_gk_last3 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k3,
                    mask=(o_k3 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h3 *= exp2(b_gk_last3)[None, :]
                else:
                    b_h3 *= exp(b_gk_last3)[None, :]
            if K > 192:
                o_k4 = 192 + o_k1
                b_gk_last4 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k4,
                    mask=(o_k4 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h4 *= exp2(b_gk_last4)[None, :]
                else:
                    b_h4 *= exp(b_gk_last4)[None, :]
        b_v = b_v.to(k.dtype.element_ty)

        if not LOAD_AHEAD:
            p_k = k + o_k1[:, None] + o_t[None, :] * stride_k
            b_k1 = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_h1 += tl.trans(tl.dot(b_k1, b_v))
        if K > 64:
            if not LOAD_AHEAD:
                p_k = k + o_k2[:, None] + o_t[None, :] * stride_k
                b_k2 = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_h2 += tl.trans(tl.dot(b_k2, b_v))
        if K > 128:
            p_k = k + o_k3[:, None] + o_t[None, :] * stride_k
            b_k = tl.load(p_k, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_h3 += tl.trans(tl.dot(b_k, b_v))
        if K > 192:
            p_k = k + o_k4[:, None] + o_t[None, :] * stride_k
            b_k = tl.load(p_k, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_h4 += tl.trans(tl.dot(b_k, b_v))

    # epilogue
    if INPLACE_UPDATE and valid_state:
        p_ht = ht + o_v[:, None] * K + o_k1[None, :]
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), mask=m_h1)
        if K > 64:
            p_ht = ht + o_v[:, None] * K + o_k2[None, :]
            tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), mask=m_h2)
        if K > 128:
            p_ht = ht + o_v[:, None] * K + o_k3[None, :]
            tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), mask=m_h3)
        if K > 192:
            p_ht = ht + o_v[:, None] * K + o_k4[None, :]
            tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), mask=m_h4)


@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fwd_kernel_h_prefetch(
    k,
    v,
    w,
    v_new,
    g,
    h,
    initial_state,
    initial_state_indices,
    stride_init_state,
    cu_seqlens,
    chunk_offsets,
    track_state,
    track_chunk_idx,
    stride_track_state,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    INPLACE_UPDATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    TRACK_STATE: tl.constexpr,
):
    # chunk_gated_delta_rule_fwd_kernel_h_blockdim64 for K = 128 with a scalar gate,
    # with every expression of the recurrence unchanged (bitwise-equal output). The
    # step is latency bound (one program walks all chunks of its sequence), so the
    # w / k / u / g tiles of chunk t + 1 are loaded during step t: the global-load
    # latency overlaps the two dependent dots instead of preceding them.
    i_nh, i_v = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
    b_h2 = tl.zeros([BV, 64], dtype=tl.float32)

    bos, boh = bos.to(tl.int64), boh.to(tl.int64)
    h += (boh * H + i_h) * V * K
    v += (bos * H + i_h) * V
    k += (bos * Hg + i_h // (H // Hg)) * K
    w += (bos * H + i_h) * K
    g += bos * H + i_h
    if SAVE_NEW_VALUE:
        v_new += (bos * H + i_h) * V
    stride_v = H * V
    stride_h = H * V * K
    stride_k = Hg * K
    stride_w = H * K

    index = tl.load(initial_state_indices + i_n).to(tl.int64)
    valid_state = index >= 0
    h0 = initial_state + index * stride_init_state
    ht = initial_state + index * stride_init_state
    if USE_INITIAL_STATE:
        h0 = h0 + i_h * V * K
    if INPLACE_UPDATE:
        ht = ht + i_h * V * K

    if TRACK_STATE:
        i_track = tl.load(track_chunk_idx + i_n).to(tl.int32)
        p_track_base = track_state + i_n.to(tl.int64) * stride_track_state + i_h * V * K
    else:
        i_track = -1
        p_track_base = track_state

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    o_k2 = 64 + o_k1
    m_h = m_v[:, None] & (o_k1 < 64)[None, :]

    if USE_INITIAL_STATE and valid_state:
        b_h1 += tl.load(h0 + o_v[:, None] * K + o_k1[None, :], mask=m_h, other=0.0).to(
            tl.float32
        )
        b_h2 += tl.load(h0 + o_v[:, None] * K + o_k2[None, :], mask=m_h, other=0.0).to(
            tl.float32
        )

    # Operands of chunk 0. A chunk past the sequence is fully masked (no access).
    o_i = tl.arange(0, BT).to(tl.int64)
    m_t = o_i < T
    n_w1 = tl.load(w + o_i[:, None] * stride_w + o_k1[None, :], mask=m_t[:, None], other=0.0)
    n_w2 = tl.load(w + o_i[:, None] * stride_w + o_k2[None, :], mask=m_t[:, None], other=0.0)
    n_k1 = tl.load(k + o_k1[:, None] + o_i[None, :] * stride_k, mask=m_t[None, :], other=0.0)
    n_k2 = tl.load(k + o_k2[:, None] + o_i[None, :] * stride_k, mask=m_t[None, :], other=0.0)
    n_u = tl.load(
        v + o_i[:, None] * stride_v + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0
    )
    n_g = tl.load(g + o_i * H, mask=m_t, other=0.0)
    # An empty sequence (T = 0) runs no step; its row -1 must not be read.
    n_g_last = tl.load(g + (min(BT, T) - 1) * H, mask=T > 0, other=0.0)

    for i_t in range(NT):
        b_w1, b_w2, b_k1, b_k2, b_u, b_g, b_g_last = n_w1, n_w2, n_k1, n_k2, n_u, n_g, n_g_last
        o_t = i_t * BT + o_i
        m_t = o_t < T
        o_tn = o_t + BT
        m_tn = o_tn < T
        n_w1 = tl.load(w + o_tn[:, None] * stride_w + o_k1[None, :], mask=m_tn[:, None], other=0.0)
        n_w2 = tl.load(w + o_tn[:, None] * stride_w + o_k2[None, :], mask=m_tn[:, None], other=0.0)
        n_k1 = tl.load(k + o_k1[:, None] + o_tn[None, :] * stride_k, mask=m_tn[None, :], other=0.0)
        n_k2 = tl.load(k + o_k2[:, None] + o_tn[None, :] * stride_k, mask=m_tn[None, :], other=0.0)
        n_u = tl.load(
            v + o_tn[:, None] * stride_v + o_v[None, :],
            mask=m_tn[:, None] & m_v[None, :],
            other=0.0,
        )
        n_g = tl.load(g + o_tn * H, mask=m_tn, other=0.0)
        n_g_last = tl.load(g + (min((i_t + 2) * BT, T) - 1) * H)

        p_h1 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k1[None, :]
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_h)
        p_h2 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k2[None, :]
        tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=m_h)

        if TRACK_STATE:
            if i_t == i_track:
                tl.store(p_track_base + o_v[:, None] * K + o_k1[None, :], b_h1, mask=m_h)
                tl.store(p_track_base + o_v[:, None] * K + o_k2[None, :], b_h2, mask=m_h)

        b_v = tl.dot(b_w1, tl.trans(b_h1).to(b_w1.dtype))
        b_v += tl.dot(b_w2, tl.trans(b_h2).to(b_w2.dtype))
        m_tv = m_t[:, None] & m_v[None, :]
        b_v = b_u - b_v

        if SAVE_NEW_VALUE:
            p_vn = v_new + o_t[:, None] * stride_v + o_v[None, :]
            tl.store(p_vn, b_v.to(p_vn.dtype.element_ty), mask=m_tv)

        b_v = b_v * safe_exp(b_g_last - b_g)[:, None]
        b_g_last = exp(b_g_last)
        b_h1 = b_h1 * b_g_last
        b_h2 = b_h2 * b_g_last
        b_v = b_v.to(k.dtype.element_ty)

        b_h1 += tl.trans(tl.dot(b_k1, b_v))
        b_h2 += tl.trans(tl.dot(b_k2, b_v))

    if INPLACE_UPDATE and valid_state:
        p_ht = ht + o_v[:, None] * K + o_k1[None, :]
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), mask=m_h)
        p_ht = ht + o_v[:, None] * K + o_k2[None, :]
        tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), mask=m_h)


@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fwd_kernel_h_o(
    q,
    k,
    v,
    w,
    g,
    A_qk,
    o,
    h,
    initial_state,
    initial_state_indices,
    stride_init_state,
    cu_seqlens,
    chunk_offsets,
    track_state,
    track_chunk_idx,
    stride_track_state,
    scale,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    INPLACE_UPDATE: tl.constexpr,
    SAVE_H: tl.constexpr,
    TRACK_STATE: tl.constexpr,
    FP_FUSION: tl.constexpr,
):
    # chunk_gated_delta_rule_fwd_kernel_h_prefetch (varlen, K = 128, scalar g) that
    # also computes chunk_fwd_kernel_o's output for its (head, V tile) from the state
    # it holds, so neither v_new nor (unless tracking needs it) h goes through HBM.
    # A_qk is chunk_gated_qk's intra-chunk score. Every expression follows the two
    # stock kernels.
    i_nh, i_v = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    bos, eos = (
        tl.load(cu_seqlens + i_n).to(tl.int32),
        tl.load(cu_seqlens + i_n + 1).to(tl.int32),
    )
    T = eos - bos
    NT = tl.cdiv(T, BT)
    boh = tl.load(chunk_offsets + i_n).to(tl.int32)

    b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
    b_h2 = tl.zeros([BV, 64], dtype=tl.float32)

    bos, boh = bos.to(tl.int64), boh.to(tl.int64)
    if SAVE_H:
        h += (boh * H + i_h) * V * K
    v += (bos * H + i_h) * V
    o += (bos * H + i_h) * V
    q += (bos * Hg + i_h // (H // Hg)) * K
    k += (bos * Hg + i_h // (H // Hg)) * K
    w += (bos * H + i_h) * K
    g += bos * H + i_h
    A_qk += (bos * H + i_h) * BT
    stride_v = H * V
    stride_h = H * V * K
    stride_k = Hg * K
    stride_w = H * K
    stride_a = H * BT

    index = tl.load(initial_state_indices + i_n).to(tl.int64)
    valid_state = index >= 0
    h0 = initial_state + index * stride_init_state
    ht = initial_state + index * stride_init_state
    if USE_INITIAL_STATE:
        h0 = h0 + i_h * V * K
    if INPLACE_UPDATE:
        ht = ht + i_h * V * K

    if TRACK_STATE:
        i_track = tl.load(track_chunk_idx + i_n).to(tl.int32)
        p_track_base = track_state + i_n.to(tl.int64) * stride_track_state + i_h * V * K
    else:
        i_track = -1
        p_track_base = track_state

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    o_k2 = 64 + o_k1
    m_h = m_v[:, None] & (o_k1 < 64)[None, :]

    if USE_INITIAL_STATE and valid_state:
        b_h1 += tl.load(h0 + o_v[:, None] * K + o_k1[None, :], mask=m_h, other=0.0).to(
            tl.float32
        )
        b_h2 += tl.load(h0 + o_v[:, None] * K + o_k2[None, :], mask=m_h, other=0.0).to(
            tl.float32
        )

    o_i = tl.arange(0, BT).to(tl.int64)
    o_c = tl.arange(0, BT)
    m_t = o_i < T
    n_w1 = tl.load(w + o_i[:, None] * stride_w + o_k1[None, :], mask=m_t[:, None], other=0.0)
    n_w2 = tl.load(w + o_i[:, None] * stride_w + o_k2[None, :], mask=m_t[:, None], other=0.0)
    n_q1 = tl.load(q + o_i[:, None] * stride_k + o_k1[None, :], mask=m_t[:, None], other=0.0)
    n_q2 = tl.load(q + o_i[:, None] * stride_k + o_k2[None, :], mask=m_t[:, None], other=0.0)
    n_k1 = tl.load(k + o_k1[:, None] + o_i[None, :] * stride_k, mask=m_t[None, :], other=0.0)
    n_k2 = tl.load(k + o_k2[:, None] + o_i[None, :] * stride_k, mask=m_t[None, :], other=0.0)
    n_a = tl.load(A_qk + o_i[:, None] * stride_a + o_c[None, :], mask=m_t[:, None], other=0.0)
    n_u = tl.load(
        v + o_i[:, None] * stride_v + o_v[None, :], mask=m_t[:, None] & m_v[None, :], other=0.0
    )
    n_g = tl.load(g + o_i * H, mask=m_t, other=0.0)
    # An empty sequence (T = 0) runs no step; its row -1 must not be read.
    n_g_last = tl.load(g + (min(BT, T) - 1) * H, mask=T > 0, other=0.0)

    for i_t in range(NT):
        b_w1, b_w2, b_q1, b_q2, b_k1, b_k2 = n_w1, n_w2, n_q1, n_q2, n_k1, n_k2
        b_a, b_u, b_g, b_g_last = n_a, n_u, n_g, n_g_last
        o_t = i_t * BT + o_i
        m_t = o_t < T
        o_tn = o_t + BT
        m_tn = o_tn < T
        n_w1 = tl.load(w + o_tn[:, None] * stride_w + o_k1[None, :], mask=m_tn[:, None], other=0.0)
        n_w2 = tl.load(w + o_tn[:, None] * stride_w + o_k2[None, :], mask=m_tn[:, None], other=0.0)
        n_q1 = tl.load(q + o_tn[:, None] * stride_k + o_k1[None, :], mask=m_tn[:, None], other=0.0)
        n_q2 = tl.load(q + o_tn[:, None] * stride_k + o_k2[None, :], mask=m_tn[:, None], other=0.0)
        n_k1 = tl.load(k + o_k1[:, None] + o_tn[None, :] * stride_k, mask=m_tn[None, :], other=0.0)
        n_k2 = tl.load(k + o_k2[:, None] + o_tn[None, :] * stride_k, mask=m_tn[None, :], other=0.0)
        n_a = tl.load(
            A_qk + o_tn[:, None] * stride_a + o_c[None, :], mask=m_tn[:, None], other=0.0
        )
        n_u = tl.load(
            v + o_tn[:, None] * stride_v + o_v[None, :],
            mask=m_tn[:, None] & m_v[None, :],
            other=0.0,
        )
        n_g = tl.load(g + o_tn * H, mask=m_tn, other=0.0)
        n_g_last = tl.load(g + (min((i_t + 2) * BT, T) - 1) * H)

        if SAVE_H:
            p_h1 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k1[None, :]
            tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_h)
            p_h2 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k2[None, :]
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=m_h)

        if TRACK_STATE:
            if i_t == i_track:
                tl.store(p_track_base + o_v[:, None] * K + o_k1[None, :], b_h1, mask=m_h)
                tl.store(p_track_base + o_v[:, None] * K + o_k2[None, :], b_h2, mask=m_h)

        # Inter-chunk output from the state entering the chunk (chunk_fwd_kernel_o).
        b_o = tl.zeros([BT, BV], dtype=tl.float32)
        b_o += tl.dot(b_q1, tl.trans(b_h1).to(b_q1.dtype))
        b_o += tl.dot(b_q2, tl.trans(b_h2).to(b_q2.dtype))

        b_v = tl.dot(b_w1, tl.trans(b_h1).to(b_w1.dtype))
        b_v += tl.dot(b_w2, tl.trans(b_h2).to(b_w2.dtype))
        m_tv = m_t[:, None] & m_v[None, :]
        b_v = b_u - b_v
        b_vn = b_v.to(k.dtype.element_ty)

        b_o = b_o * exp(b_g)[:, None]
        if FP_FUSION:
            # chunk_fwd_kernel_o's `b_o * scale + dot(A, v) * scale` as FP fusion
            # contracts it there; left to the compiler here it contracts the other way.
            b_o = tl.fma(tl.dot(b_a, b_vn), scale, b_o * scale)
        else:
            b_o = b_o * scale + tl.dot(b_a, b_vn) * scale
        p_o = o + o_t[:, None] * stride_v + o_v[None, :]
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=m_tv)

        b_v = b_v * safe_exp(b_g_last - b_g)[:, None]
        b_g_last = exp(b_g_last)
        b_h1 = b_h1 * b_g_last
        b_h2 = b_h2 * b_g_last
        b_v = b_v.to(k.dtype.element_ty)

        b_h1 += tl.trans(tl.dot(b_k1, b_v))
        b_h2 += tl.trans(tl.dot(b_k2, b_v))

    if INPLACE_UPDATE and valid_state:
        p_ht = ht + o_v[:, None] * K + o_k1[None, :]
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), mask=m_h)
        p_ht = ht + o_v[:, None] * K + o_k2[None, :]
        tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), mask=m_h)


def chunk_gated_delta_rule_fwd_h_o(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    A_qk: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    cu_seqlens: torch.LongTensor,
    chunk_indices: torch.LongTensor,
    inplace_update: bool = True,
    save_h: bool = False,
    track_state: Optional[torch.Tensor] = None,
    track_chunk_idx: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Varlen h recurrence with the chunk output fused in: returns (o, h or None).
    o matches chunk_fwd_o(q, k, v_new, h, g, scale) for chunk size 64."""
    _, T, Hg, K = k.shape
    H, V = u.shape[-2], u.shape[-1]
    assert K == 128 and V == 128 and H % Hg == 0
    N, NT = len(cu_seqlens) - 1, len(chunk_indices)
    chunk_offsets = prepare_chunk_offsets(cu_seqlens, CHUNK_SIZE)
    h = k.new_empty(1, NT, H, V, K) if save_h else None
    o = torch.empty_like(u)
    bv, num_warps, num_stages = _GFX1250_H_O_CONFIG
    chunk_gated_delta_rule_fwd_kernel_h_o[(N * H, triton.cdiv(V, bv))](
        q=q,
        k=k,
        v=u,
        w=w,
        g=g,
        A_qk=A_qk,
        o=o,
        h=h,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        stride_init_state=initial_state.stride(0),
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        track_state=track_state,
        track_chunk_idx=track_chunk_idx,
        stride_track_state=(track_state.stride(0) if track_state is not None else 0),
        scale=scale,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=CHUNK_SIZE,
        BV=bv,
        USE_INITIAL_STATE=True,
        INPLACE_UPDATE=inplace_update,
        SAVE_H=save_h,
        TRACK_STATE=track_state is not None,
        FP_FUSION=_fp_fusion_enabled(),
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return o, h


@functools.cache
def _fp_fusion_enabled() -> bool:
    try:
        from triton import knobs

        return knobs.language.fp_fusion_enabled(None)
    except (ImportError, AttributeError):
        return True


def _gfx1250_h_tuned() -> bool:
    from sglang.srt.environ import envs
    from sglang.srt.utils import is_gfx1250_supported

    return envs.SGLANG_ROCM_GDN_CHUNK_H_TUNED.get() and is_gfx1250_supported()


def _gfx1250_h_prefetch() -> bool:
    from sglang.srt.environ import envs
    from sglang.srt.utils import is_gfx1250_supported

    return envs.SGLANG_ROCM_GDN_CHUNK_H_PREFETCH.get() and is_gfx1250_supported()


# (BV, num_warps, num_stages) of the stock h kernel and of the prefetch kernel on
# gfx1250, measured at Qwen3.8's shape (H 48, Hg 16, K = V = 128) for 2K-16K tokens.
_GFX1250_H_CONFIG = (16, 4, 2)
_GFX1250_H_PREFETCH_CONFIG = (16, 4, 1)
_GFX1250_H_O_CONFIG = (16, 4, 1)


def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    gk: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    initial_state_indices: Optional[torch.Tensor] = None,
    save_new_value: bool = True,
    cu_seqlens: Optional[torch.LongTensor] = None,
    chunk_indices: Optional[torch.LongTensor] = None,
    use_exp2: bool = False,
    inplace_update: bool = True,
    track_state: Optional[torch.Tensor] = None,
    track_chunk_idx: Optional[torch.Tensor] = None,
    chunk_offsets: Optional[torch.Tensor] = None,
    inplace_v_new: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert not (use_exp2 and g is not None), (
        "use_exp2 covers only the per-channel gk path; scalar g stays natural-exp"
    )
    assert (track_state is None) == (track_chunk_idx is None), (
        "track_state and track_chunk_idx must be passed together"
    )
    if track_state is not None:
        # The caller rounds once to the pool dtype; a narrower buffer would
        # silently double-round the snapshot.
        assert track_state.dtype == torch.float32, (
            f"track_state must be fp32, got {track_state.dtype}"
        )
    B, T, Hg, K, V = *k.shape, u.shape[-1]
    H = u.shape[-2]
    BT = CHUNK_SIZE

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, CHUNK_SIZE)
    # N: the actual number of sequences in the batch with either equal or variable lengths
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        # A caller-built chunk_offsets (CUDA-graph capture) must not go through
        # prepare_chunk_offsets: its tensor_cache would replay capture-time values.
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    h = k.new_empty(B, NT, H, V, K)

    if save_new_value:
        # Safe in-place reuse relies on disjoint CTA/chunk RAW access and single-config autotune.
        if inplace_v_new and u.is_contiguous() and not u.requires_grad:
            v_new = u
        else:
            v_new = torch.empty_like(u)
    else:
        v_new = None

    if K == 128 and g is not None and gk is None and _gfx1250_h_prefetch():
        bv, num_warps, num_stages = _GFX1250_H_PREFETCH_CONFIG
        chunk_gated_delta_rule_fwd_kernel_h_prefetch[(N * H, triton.cdiv(V, bv))](
            k=k,
            v=u,
            w=w,
            v_new=v_new,
            g=g,
            h=h,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            stride_init_state=(
                initial_state.stride(0) if initial_state is not None else 0
            ),
            cu_seqlens=cu_seqlens,
            chunk_offsets=chunk_offsets,
            track_state=track_state,
            track_chunk_idx=track_chunk_idx,
            stride_track_state=(track_state.stride(0) if track_state is not None else 0),
            T=T,
            H=H,
            Hg=Hg,
            K=K,
            V=V,
            BT=BT,
            BV=bv,
            USE_INITIAL_STATE=initial_state is not None,
            INPLACE_UPDATE=inplace_update,
            SAVE_NEW_VALUE=v_new is not None,
            IS_VARLEN=cu_seqlens is not None,
            TRACK_STATE=track_state is not None,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return h, v_new

    def grid(meta):
        return (N * H, triton.cdiv(V, meta["BV"]))

    if _gfx1250_h_tuned():
        # The same kernel at the tile measured fastest on gfx1250; skipping the
        # single-config autotuner changes no output.
        bv, num_warps, num_stages = _GFX1250_H_CONFIG
        kernel = functools.partial(
            chunk_gated_delta_rule_fwd_kernel_h_blockdim64.fn[(N * H, triton.cdiv(V, bv))],
            BV=bv,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        kernel = chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid]

    kernel(
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        # Envelope-strided state pools (page-major / unified memory) have a
        # per-slot pitch != H*V*K; contiguous pools pass exactly H*V*K.
        stride_init_state=(initial_state.stride(0) if initial_state is not None else 0),
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        track_state=track_state,
        track_chunk_idx=track_chunk_idx,
        stride_track_state=(track_state.stride(0) if track_state is not None else 0),
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        USE_G=g is not None,
        USE_GK=gk is not None,
        USE_INITIAL_STATE=initial_state is not None,
        INPLACE_UPDATE=inplace_update,
        SAVE_NEW_VALUE=v_new is not None,
        IS_VARLEN=cu_seqlens is not None,
        NT_BUCKET=_chunk_count_bucket(NT),
        USE_EXP2=use_exp2,
        TRACK_STATE=track_state is not None,
        LOAD_AHEAD=is_gfx1250_supported(),
    )
    return h, v_new
