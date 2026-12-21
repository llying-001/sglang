"""Gluon (gfx1250) kernels of ``hc_mix_opt``: every operand reaches LDS through the Tensor
Data Mover before the program computes anything, so a program waits on memory once.

Triton places each load next to its first use and stages dot operands through LDS behind a
barrier; with the norm folded in, the down projection then waits on memory three to five
times per program (about 1 us each on gfx1250). Here the program issues TDM copies of all
of its tiles (weights, residual, norm weight, and with a pending combine the block output),
waits once, and then normalizes and multiplies out of LDS.
"""

from __future__ import annotations

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.amd import cdna5


@gluon.jit
def _hcg_down_kernel(
    h_ptr,
    y_ptr,
    gp_ptr,
    hout_ptr,
    w_down_ptr,
    w_inject_ptr,
    norm_w_ptr,
    part_ptr,
    ss_ptr,
    num_rows,
    part_rows,
    stride_h,
    stride_y,
    stride_hout,
    inv_hc,
    K: ttgl.constexpr,
    HS: ttgl.constexpr,
    HC: ttgl.constexpr,
    R: ttgl.constexpr,
    NI: ttgl.constexpr,
    NI_ROWS: ttgl.constexpr,
    NB_DOWN: ttgl.constexpr,
    NP: ttgl.constexpr,
    SPB: ttgl.constexpr,
    PENDING: ttgl.constexpr,
    BLOCK_M: ttgl.constexpr,
    BLOCK_N: ttgl.constexpr,
    BK: ttgl.constexpr,
    NUM_K_P2: ttgl.constexpr,
    X_SMEM: ttgl.constexpr,
    W_SMEM: ttgl.constexpr,
    V_SMEM: ttgl.constexpr,
    BLK: ttgl.constexpr,
    ACC: ttgl.constexpr,
):
    KS: ttgl.constexpr = HS // SPB
    NUM_K: ttgl.constexpr = KS // BK
    dt: ttgl.constexpr = h_ptr.dtype.element_ty
    nb = ttgl.program_id(0)
    s = ttgl.program_id(1)
    mb = ttgl.program_id(2)
    branch = s // SPB
    k_base = s * KS
    m0 = mb * BLOCK_M

    # One 3-D copy per operand, [chunk, row, BK] (chunks past NUM_K are zero-filled, not read):
    # the TDM queue keeps only about ten copies in flight.
    x_buf = ttgl.allocate_shared_memory(dt, [NUM_K_P2, BLOCK_M, BK], X_SMEM)
    w_buf = ttgl.allocate_shared_memory(dt, [NUM_K_P2, BLOCK_N, BK], W_SMEM)
    nw_buf = ttgl.allocate_shared_memory(dt, [NUM_K_P2, 1, BK], V_SMEM)
    wd_desc = cdna5.tdm.make_tensor_descriptor(
        base=w_down_ptr + k_base, shape=(NUM_K, R, BK), strides=(BK, K, 1),
        block_shape=(NUM_K_P2, BLOCK_N, BK), layout=W_SMEM,
    )
    wi_desc = cdna5.tdm.make_tensor_descriptor(
        base=w_inject_ptr + k_base, shape=(NUM_K, NI_ROWS, BK), strides=(BK, K, 1),
        block_shape=(NUM_K_P2, BLOCK_N, BK), layout=W_SMEM,
    )
    x_desc = cdna5.tdm.make_tensor_descriptor(
        base=h_ptr + k_base, shape=(NUM_K, num_rows, BK), strides=(BK, stride_h, 1),
        block_shape=(NUM_K_P2, BLOCK_M, BK), layout=X_SMEM,
    )
    nw_desc = cdna5.tdm.make_tensor_descriptor(
        base=norm_w_ptr + k_base, shape=(NUM_K, 1, BK), strides=(BK, BK, 1),
        block_shape=(NUM_K_P2, 1, BK), layout=V_SMEM,
    )
    is_down = (nb < NB_DOWN).to(ttgl.int32)
    cdna5.tdm.async_load(wd_desc, [0, nb * BLOCK_N, 0], w_buf, pred=is_down)
    cdna5.tdm.async_load(wi_desc, [0, 0, 0], w_buf, pred=1 - is_down)
    cdna5.tdm.async_load(x_desc, [0, m0, 0], x_buf)
    cdna5.tdm.async_load(nw_desc, [0, 0, 0], nw_buf)
    ROWS: ttgl.constexpr = ttgl.SliceLayout(1, BLK)
    COLS: ttgl.constexpr = ttgl.SliceLayout(0, BLK)
    offs_m = m0 + ttgl.arange(0, BLOCK_M, layout=ROWS)
    mask_m = offs_m < num_rows
    if PENDING:
        y_buf = ttgl.allocate_shared_memory(dt, [NUM_K_P2, BLOCK_M, BK], X_SMEM)
        y_desc = cdna5.tdm.make_tensor_descriptor(
            base=y_ptr + (k_base - branch * HS), shape=(NUM_K, num_rows, BK), strides=(BK, stride_y, 1),
            block_shape=(NUM_K_P2, BLOCK_M, BK), layout=X_SMEM,
        )
        cdna5.tdm.async_load(y_desc, [0, m0, 0], y_buf)
        gp = ttgl.load(gp_ptr + offs_m * HC + branch, mask=mask_m, other=0.0)
    cdna5.tdm.async_wait(0)

    OPA: ttgl.constexpr = ttgl.DotOperandLayout(0, ACC, 8)
    OPB: ttgl.constexpr = ttgl.DotOperandLayout(1, ACC, 8)
    acc = ttgl.zeros([BLOCK_M, BLOCK_N], ttgl.float32, ACC)
    ss = ttgl.zeros([BLOCK_M], ttgl.float32, ROWS)
    if PENDING:
        gate = 2.0 / (1.0 + ttgl.exp(-gp * inv_hc))
    x_2d = x_buf.reshape([NUM_K_P2 * BLOCK_M, BK])
    w_2d = w_buf.reshape([NUM_K_P2 * BLOCK_N, BK])
    nw_2d = nw_buf.reshape([NUM_K_P2, BK])
    if PENDING:
        y_2d = y_buf.reshape([NUM_K_P2 * BLOCK_M, BK])
    for i in ttgl.static_range(NUM_K):
        x = x_2d.slice(i * BLOCK_M, BLOCK_M).load(layout=BLK)
        if PENDING:
            yv = y_2d.slice(i * BLOCK_M, BLOCK_M).load(layout=BLK)
            x = (x.to(ttgl.float32) + gate[:, None] * yv.to(ttgl.float32)).to(dt)
            if nb == 0:
                offs_k = k_base + i * BK + ttgl.arange(0, BK, layout=COLS)
                ttgl.store(
                    hout_ptr + offs_m[:, None].to(ttgl.int64) * stride_hout + offs_k[None, :],
                    x,
                    mask=mask_m[:, None],
                )
        xf = x.to(ttgl.float32)
        nw = nw_2d.slice(i, 1).load(layout=BLK).to(ttgl.float32)
        ss += ttgl.sum(xf * xf, axis=1)
        a = ttgl.convert_layout((xf * (1.0 + nw)).to(dt), OPA)
        b = w_2d.slice(i * BLOCK_N, BLOCK_N).permute([1, 0]).load(layout=OPB)
        acc = cdna5.wmma(a, b, acc)

    ACC_ROWS: ttgl.constexpr = ttgl.SliceLayout(1, ACC)
    ACC_COLS: ttgl.constexpr = ttgl.SliceLayout(0, ACC)
    om = m0 + ttgl.arange(0, BLOCK_M, layout=ACC_ROWS)
    on = nb * BLOCK_N + ttgl.arange(0, BLOCK_N, layout=ACC_COLS)
    ttgl.store(
        part_ptr + (s * part_rows + om[:, None].to(ttgl.int64)) * NP + on[None, :],
        acc,
        mask=(om < num_rows)[:, None],
    )
    if nb == 0:
        ttgl.store(ss_ptr + s * part_rows + offs_m, ss, mask=mask_m)


def down_layouts(block_m: int, block_n: int, bk: int, num_warps: int, nk: int = 8):
    """(X_SMEM, W_SMEM, V_SMEM, BLK, ACC) for ``_hcg_down_kernel``."""
    x_smem = ttgl.PaddedSharedLayout.with_identity_for([[bk, 8]], [nk, block_m, bk], [2, 1, 0])
    w_smem = ttgl.PaddedSharedLayout.with_identity_for([[bk, 8]], [nk, block_n, bk], [2, 1, 0])
    v_smem = ttgl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    blk = ttgl.BlockedLayout([1, 8], [1, 32], [num_warps, 1], [1, 0])
    # One 16 x 16 output tile per program: every warp computes it (the WMMA work is small).
    warp_bases = [[0, 0]] * (num_warps.bit_length() - 1)
    acc = ttgl.amd.AMDWMMALayout(3, True, warp_bases, [], [16, 16, 32])
    return x_smem, w_smem, v_smem, blk, acc


def launch_down(
    grid,
    h,
    y,
    gp,
    x,
    w_down,
    w_inject,
    norm_weight,
    part,
    ss,
    m,
    inv_hc,
    *,
    k,
    hs,
    hc,
    r,
    ni,
    nb_down,
    np_,
    spb,
    pending,
    block_m,
    block_n,
    bk,
    num_warps,
):
    nk = triton.next_power_of_2(hs // spb // bk)
    x_smem, w_smem, v_smem, blk, acc = down_layouts(block_m, block_n, bk, num_warps, nk)
    _hcg_down_kernel[grid](
        h,
        y,
        gp,
        x,
        w_down,
        w_inject,
        norm_weight,
        part,
        ss,
        m,
        m,
        h.stride(0),
        y.stride(0),
        x.stride(0),
        inv_hc,
        K=k,
        HS=hs,
        HC=hc,
        R=r,
        NI=ni,
        NI_ROWS=max(ni, 1),
        NB_DOWN=nb_down,
        NP=np_,
        SPB=spb,
        PENDING=pending,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BK=bk,
        NUM_K_P2=nk,
        X_SMEM=x_smem,
        W_SMEM=w_smem,
        V_SMEM=v_smem,
        BLK=blk,
        ACC=acc,
        num_warps=num_warps,
    )
