"""QSA indexer front end of a CUDA-graph decode step in one launch
(``SGLANG_QWEN38_OPT_QSA_FRONT``).

Replaces the per-token FP8 quant of the hidden states, the FP8 ``index_qk_proj``
GEMM and ``qsa_index_prep_compress_kernel``: a program takes TILE_M rows (whole
requests) and one index head of the projection, quantizes its rows' hidden states
per token as ``per_token_group_quant_fp8`` does, runs the FP8 dot against the
head's 128 weight rows, and finishes in registers:

* a query head: gemma RMSNorm, (M)RoPE, store into ``q_out``;
* the key head: store the raw key and its RoPE coordinates into the pending ring,
  then compress the group each row owns (mean of its RATIO ring members, gemma
  RMSNorm, RoPE at the group's first member) into the compressed cache. Members
  that are rows of this tile come from registers (a one-hot dot, exact), the
  others from the ring, written by earlier steps.

The head's columns are kept as three groups: the RoPE pairs' first and second
elements (A, B) and the unrotated tail (T), so the rotation pairs A with B.
The epilogue rounds where the eager chain rounds (``qsa_indexer.cuh``); only the
GEMM's accumulation order differs from the aiter kernel it replaces.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _split_head(v, TILE_M: tl.constexpr, HALF: tl.constexpr):
    """[TILE_M, 4 * HALF] -> the RoPE pairs' first and second elements
    ([TILE_M, HALF] each) and the unrotated tail ([TILE_M, 2 * HALF])."""
    lo, tail = tl.split(tl.permute(tl.reshape(v, [TILE_M, 2, 2 * HALF]), [0, 2, 1]))
    a, b = tl.split(tl.permute(tl.reshape(lo, [TILE_M, 2, HALF]), [0, 2, 1]))
    return a, b, tail


@triton.jit
def _member_hit(GroupLocs, loc, rows, rows_ok, load_ok, r, RATIO: tl.constexpr):
    """Group member r of each row and its one-hot [rows, rows] map onto this
    tile's rows (members written in this launch)."""
    member = tl.load(GroupLocs + rows * RATIO + r, mask=load_ok, other=-2).to(tl.int64)
    hit = (member[:, None] == loc[None, :]) & rows_ok[None, :]
    found = tl.max(hit.to(tl.int32), axis=1) > 0
    return member, found, hit.to(tl.bfloat16)


@triton.jit
def _member_ring(KeyState, member, found, load_ok, offs_p, offs_t, D: tl.constexpr, HALF: tl.constexpr):
    """The ring entries of the members not in this tile (written by earlier steps)."""
    from_ring = (load_ok & ~found)[:, None]
    m_row = KeyState + member[:, None] * D
    gA = tl.load(m_row + offs_p[None, :], mask=from_ring, other=0.0)
    gB = tl.load(m_row + HALF + offs_p[None, :], mask=from_ring, other=0.0)
    gT = tl.load(m_row + 2 * HALF + offs_t[None, :], mask=from_ring, other=0.0)
    return gA, gB, gT


@triton.jit
def _cos_sin(CosSin, axis, p0, p1, p2, rows_ok, offs_p, ROT: tl.constexpr, HALF: tl.constexpr):
    """bf16-rounded cos / sin [rows, HALF] of each RoPE pair at the rows' positions."""
    rpos = tl.where(axis[None, :] == 1, p1[:, None], tl.where(axis[None, :] == 2, p2[:, None], p0[:, None]))
    row = CosSin + rpos * ROT
    cos = _bf16(tl.load(row + offs_p[None, :], mask=rows_ok[:, None], other=0.0))
    sin = _bf16(tl.load(row + HALF + offs_p[None, :], mask=rows_ok[:, None], other=0.0))
    return cos, sin


@triton.jit
def _member_value(found, hit, gA, gB, gT, kA, kB, kT):
    return (
        tl.where(found[:, None], tl.dot(hit, kA), gA.to(tl.float32)),
        tl.where(found[:, None], tl.dot(hit, kB), gB.to(tl.float32)),
        tl.where(found[:, None], tl.dot(hit, kT), gT.to(tl.float32)),
    )


@triton.jit
def _qsa_indexer_front_kernel(
    X,
    stride_x,
    W,
    stride_wn,
    stride_wk,
    WScale,
    QOut,
    stride_qo_m,
    stride_qo_h,
    QWeight,
    KWeight,
    CosSin,
    AxisMap,
    Positions,
    stride_pos,
    num_axes,
    CacheLoc,
    KeyState,
    RopePos,
    GroupLocs,
    WriteLocs,
    CompK,
    M,
    K,
    q_eps,
    k_eps,
    fp8_max,
    quant_eps,
    HEADS: tl.constexpr,
    HEADS_PADDED: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    TAIL: tl.constexpr,
    RATIO: tl.constexpr,
    TILE_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_K1: tl.constexpr,
):
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    is_k = h == HEADS
    rows = pid_m * TILE_M + tl.arange(0, TILE_M)
    rows_ok = rows < M
    k_ok = rows_ok & is_k
    offs_k = tl.arange(0, BLOCK_K)
    offs_d = tl.arange(0, D)
    offs_p = tl.arange(0, HALF)
    offs_t = tl.arange(0, TAIL)
    ROT: tl.constexpr = 2 * HALF
    n0 = h * D

    # Loads ordered by dependency level, each level issued before a loop so its
    # latency hides behind it: level 1 before the scale pass, level 2 (reads
    # through level-1 values) before the GEMM; only the key head's cos/sin (its
    # positions come from the ring) wait until after it.
    pos0 = tl.load(Positions + rows, mask=rows_ok, other=0)
    pos1 = tl.load(Positions + tl.minimum(1, num_axes - 1) * stride_pos + rows, mask=rows_ok, other=0)
    pos2 = tl.load(Positions + tl.minimum(2, num_axes - 1) * stride_pos + rows, mask=rows_ok, other=0)
    loc = tl.load(CacheLoc + rows, mask=rows_ok, other=-1).to(tl.int64)
    m0, f0, h0 = _member_hit(GroupLocs, loc, rows, rows_ok, k_ok, 0, RATIO)
    m1, f1, h1 = _member_hit(GroupLocs, loc, rows, rows_ok, k_ok, 1, RATIO)
    m2, f2, h2 = _member_hit(GroupLocs, loc, rows, rows_ok, k_ok, 2, RATIO)
    m3, f3, h3 = _member_hit(GroupLocs, loc, rows, rows_ok, k_ok, 3, RATIO)
    axis = tl.load(AxisMap + offs_p)
    nwA = 1.0 + tl.where(is_k, tl.load(KWeight + offs_p), tl.load(QWeight + offs_p)).to(tl.float32)
    nwB = 1.0 + tl.where(is_k, tl.load(KWeight + HALF + offs_p), tl.load(QWeight + HALF + offs_p)).to(tl.float32)
    nwT = 1.0 + tl.where(is_k, tl.load(KWeight + ROT + offs_t), tl.load(QWeight + ROT + offs_t)).to(tl.float32)
    wsA = tl.load(WScale + n0 + offs_p)
    wsB = tl.load(WScale + n0 + HALF + offs_p)
    wsT = tl.load(WScale + n0 + ROT + offs_t)

    # Per-token FP8 scale of the hidden state, as per_token_group_quant_fp8.
    x_rows = X + rows[:, None].to(tl.int64) * stride_x
    offs_k1 = tl.arange(0, BLOCK_K1)
    amax = tl.zeros([TILE_M], tl.float32)
    for k0 in range(0, K, BLOCK_K1):
        x = tl.load(x_rows + (k0 + offs_k1)[None, :], mask=rows_ok[:, None] & ((k0 + offs_k1)[None, :] < K), other=0.0)
        amax = tl.maximum(amax, tl.max(tl.abs(x.to(tl.float32)), axis=1))
    x_scale = tl.maximum(amax, quant_eps) / fp8_max
    x_inv = 1.0 / x_scale

    # Level 2.
    g0A, g0B, g0T = _member_ring(KeyState, m0, f0, k_ok, offs_p, offs_t, D, HALF)
    g1A, g1B, g1T = _member_ring(KeyState, m1, f1, k_ok, offs_p, offs_t, D, HALF)
    g2A, g2B, g2T = _member_ring(KeyState, m2, f2, k_ok, offs_p, offs_t, D, HALF)
    g3A, g3B, g3T = _member_ring(KeyState, m3, f3, k_ok, offs_p, offs_t, D, HALF)
    # A compressed group rotates at its first member's coordinates.
    hit0 = h0.to(tl.int64)
    ring0 = k_ok & ~f0
    rp0 = tl.where(f0, tl.sum(hit0 * pos0[None, :], 1), tl.load(RopePos + m0 * 3, mask=ring0, other=0))
    rp1 = tl.where(f0, tl.sum(hit0 * pos1[None, :], 1), tl.load(RopePos + m0 * 3 + 1, mask=ring0, other=0))
    rp2 = tl.where(f0, tl.sum(hit0 * pos2[None, :], 1), tl.load(RopePos + m0 * 3 + 2, mask=ring0, other=0))
    q_ok = rows_ok & (h < HEADS)
    cos, sin = _cos_sin(CosSin, axis, pos0, pos1, pos2, q_ok, offs_p, ROT, HALF)

    w_cols = W + (n0 + offs_d)[None, :].to(tl.int64) * stride_wn
    acc = tl.zeros([TILE_M, D], tl.float32)
    for k0 in range(0, K, BLOCK_K):
        x = tl.load(x_rows + (k0 + offs_k)[None, :], mask=rows_ok[:, None] & ((k0 + offs_k)[None, :] < K), other=0.0)
        xq = tl.clamp(x.to(tl.float32) * x_inv[:, None], -fp8_max, fp8_max).to(W.dtype.element_ty)
        w = tl.load(w_cols + (k0 + offs_k)[:, None] * stride_wk, mask=(k0 + offs_k)[:, None] < K, other=0.0)
        acc = tl.dot(xq, w, acc)
    accA, accB, accT = _split_head(acc, TILE_M, HALF)
    vA = _bf16(accA * x_scale[:, None] * wsA[None, :])
    vB = _bf16(accB * x_scale[:, None] * wsB[None, :])
    vT = _bf16(accT * x_scale[:, None] * wsT[None, :])

    if h < HEADS:
        ss = tl.sum(vA * vA, 1) + tl.sum(vB * vB, 1) + tl.sum(vT * vT, 1)
        nf = tl.math.rsqrt(ss / D + q_eps)
        nA = _bf16(vA * nf[:, None] * nwA[None, :])
        nB = _bf16(vB * nf[:, None] * nwB[None, :])
        nT = _bf16(vT * nf[:, None] * nwT[None, :])
        oA = _bf16(_bf16(nA * cos) - _bf16(nB * sin))
        oB = _bf16(_bf16(nB * cos) + _bf16(nA * sin))
        q_row = QOut + rows[:, None].to(tl.int64) * stride_qo_m + h * stride_qo_h
        ty = QOut.dtype.element_ty
        tl.store(q_row + offs_p[None, :], oA.to(ty), mask=rows_ok[:, None])
        tl.store(q_row + HALF + offs_p[None, :], oB.to(ty), mask=rows_ok[:, None])
        tl.store(q_row + ROT + offs_t[None, :], nT.to(ty), mask=rows_ok[:, None])
        for hp in tl.static_range(HEADS, HEADS_PADDED, HEADS):
            if hp + h < HEADS_PADDED:
                z_row = QOut + rows[:, None].to(tl.int64) * stride_qo_m + (hp + h) * stride_qo_h
                tl.store(z_row + offs_d[None, :], tl.zeros([TILE_M, D], ty), mask=rows_ok[:, None])
    else:
        ring_row = KeyState + loc[:, None] * D
        st = KeyState.dtype.element_ty
        tl.store(ring_row + offs_p[None, :], vA.to(st), mask=rows_ok[:, None])
        tl.store(ring_row + HALF + offs_p[None, :], vB.to(st), mask=rows_ok[:, None])
        tl.store(ring_row + ROT + offs_t[None, :], vT.to(st), mask=rows_ok[:, None])
        tl.store(RopePos + loc * 3, pos0, mask=rows_ok)
        tl.store(RopePos + loc * 3 + 1, pos1, mask=rows_ok)
        tl.store(RopePos + loc * 3 + 2, pos2, mask=rows_ok)

        cos, sin = _cos_sin(CosSin, axis, rp0, rp1, rp2, rows_ok, offs_p, ROT, HALF)
        kA = vA.to(tl.bfloat16)
        kB = vB.to(tl.bfloat16)
        kT = vT.to(tl.bfloat16)
        sA, sB, sT = _member_value(f0, h0, g0A, g0B, g0T, kA, kB, kT)
        mA, mB, mT = _member_value(f1, h1, g1A, g1B, g1T, kA, kB, kT)
        sA, sB, sT = sA + mA, sB + mB, sT + mT
        mA, mB, mT = _member_value(f2, h2, g2A, g2B, g2T, kA, kB, kT)
        sA, sB, sT = sA + mA, sB + mB, sT + mT
        mA, mB, mT = _member_value(f3, h3, g3A, g3B, g3T, kA, kB, kT)
        sA, sB, sT = sA + mA, sB + mB, sT + mT
        inv_ratio = 1.0 / RATIO
        mA = _bf16(sA * inv_ratio)
        mB = _bf16(sB * inv_ratio)
        mT = _bf16(sT * inv_ratio)
        ss = tl.sum(mA * mA, 1) + tl.sum(mB * mB, 1) + tl.sum(mT * mT, 1)
        nf = tl.math.rsqrt(ss / D + k_eps)
        nA = _bf16(mA * nf[:, None] * nwA[None, :])
        nB = _bf16(mB * nf[:, None] * nwB[None, :])
        nT = _bf16(mT * nf[:, None] * nwT[None, :])
        oA = _bf16(_bf16(nA * cos) - _bf16(nB * sin))
        oB = _bf16(_bf16(nB * cos) + _bf16(nA * sin))
        dest = tl.load(WriteLocs + rows, mask=rows_ok, other=0).to(tl.int64)
        c_row = CompK + dest[:, None] * D
        ct = CompK.dtype.element_ty
        tl.store(c_row + offs_p[None, :], oA.to(ct), mask=rows_ok[:, None])
        tl.store(c_row + HALF + offs_p[None, :], oB.to(ct), mask=rows_ok[:, None])
        tl.store(c_row + ROT + offs_t[None, :], nT.to(ct), mask=rows_ok[:, None])


# (rows per program, GEMM K step, num_warps, num_stages, scale-pass K step)
_FRONT_CONFIG = (16, 256, 4, 2, 1024)


def qsa_indexer_front(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    axis_map: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cache_loc: torch.Tensor,
    key_state_buffer: torch.Tensor,
    rope_position_buffer: torch.Tensor,
    group_locs: torch.Tensor,
    write_locs: torch.Tensor,
    compressed_k_buffer: torch.Tensor,
    num_q_heads: int,
    q_heads_padded: int,
    rotary_dim: int,
    q_eps: float,
    k_eps: float,
    out_dtype: torch.dtype,
    fp8_max: float,
    quant_eps: float = 1e-10,
    config=None,
) -> torch.Tensor:
    """q [rows, q_heads_padded, head_dim] in ``out_dtype``; writes the ring
    (raw keys, RoPE coordinates) and the compressed cache like
    ``qsa_index_q_prep_compress``. ``weight`` is the FP8 [heads * head_dim,
    hidden] projection (any strides) with one scale per output channel;
    ``positions`` [axes, rows]; NeoX RoPE over the first ``rotary_dim`` dims."""
    rows, hidden = hidden_states.shape
    head_dim = q_weight.shape[0]
    n_out = (num_q_heads + 1) * head_dim
    if weight.shape[0] != n_out:
        weight = weight.t()
    assert weight.shape == (n_out, hidden)
    assert hidden_states.stride(1) == 1
    assert key_state_buffer.is_contiguous() and compressed_k_buffer.is_contiguous()
    half = rotary_dim // 2
    tail = head_dim - rotary_dim
    assert tail == 2 * half and group_locs.shape[1] == 4
    q_out = torch.empty((rows, q_heads_padded, head_dim), dtype=out_dtype, device=hidden_states.device)
    if rows == 0:
        return q_out
    if positions.ndim == 1:
        positions = positions.unsqueeze(0)
    tile_m, block_k, num_warps, num_stages, block_k1 = (tuple(config) + (1024,))[:5] if config else _FRONT_CONFIG
    grid = (triton.cdiv(rows, tile_m), num_q_heads + 1)
    _qsa_indexer_front_kernel[grid](
        hidden_states,
        hidden_states.stride(0),
        weight,
        weight.stride(0),
        weight.stride(1),
        weight_scale.reshape(-1),
        q_out,
        q_out.stride(0),
        q_out.stride(1),
        q_weight,
        k_weight,
        cos_sin_cache,
        axis_map,
        positions,
        positions.stride(0),
        positions.shape[0],
        cache_loc,
        key_state_buffer,
        rope_position_buffer,
        group_locs,
        write_locs,
        compressed_k_buffer,
        rows,
        hidden,
        q_eps,
        k_eps,
        fp8_max,
        quant_eps,
        HEADS=num_q_heads,
        HEADS_PADDED=q_heads_padded,
        D=head_dim,
        HALF=half,
        TAIL=tail,
        RATIO=group_locs.shape[1],
        TILE_M=tile_m,
        BLOCK_K=block_k,
        BLOCK_K1=block_k1,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return q_out
