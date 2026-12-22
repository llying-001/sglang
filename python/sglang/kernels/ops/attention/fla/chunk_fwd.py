# Adapted from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk_fwd.py
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.index import prepare_chunk_indices
from sglang.kernels.ops.attention.fla.op import safe_exp
from sglang.kernels.ops.attention.fla.utils import (
    autotune_cache_kwargs,
    is_tf32_supported,
)
from sglang.kernels.ops.attention.fla.wy_fast import recompute_w_u_fwd
from sglang.srt.utils import use_gfx115_kernels

# TF32 for the block-merge dot products (16x16 matmuls) is safe and ~2x faster on SM90.
# The numerically sensitive forward-substitution uses scalar ops, not tl.dot.
if is_tf32_supported:
    _MERGE_DOT_PRECISION = tl.constexpr("tf32")
else:
    _MERGE_DOT_PRECISION = tl.constexpr("ieee")


def kkt_no_fill() -> bool:
    from sglang.srt.environ import envs
    from sglang.srt.utils import is_gfx1250_supported

    return envs.SGLANG_ROCM_GDN_PREFILL_KKT_NO_FILL.get() and is_gfx1250_supported()


def kkt_dot_inv() -> bool:
    from sglang.srt.environ import envs
    from sglang.srt.utils import is_gfx1250_supported

    return envs.SGLANG_ROCM_GDN_PREFILL_KKT_DOT_INV.get() and is_gfx1250_supported()


@triton.jit
def _tril_inv16(b_A, o_i, m_I, PREC: tl.constexpr):
    # (I + b_A)^{-1} for a strictly lower [16, 16] b_A: the inverses of the 2 x 2 diagonal
    # blocks, then merges of b-blocks into 2b-blocks (b = 2, 4, 8) by
    # [[L11, 0], [L21, L22]]^{-1} = [[L11^{-1}, 0], [-L22^{-1} L21 L11^{-1}, L22^{-1}]].
    r = o_i[:, None]
    c = o_i[None, :]
    b_Ai = tl.where(m_I, 1.0, 0.0) - tl.where(r // 2 == c // 2, b_A, 0.0)
    b_N = tl.where((r // 4 == c // 4) & (r // 2 != c // 2), b_A, 0.0)
    b_Ai -= tl.dot(tl.dot(b_Ai, b_N, input_precision=PREC), b_Ai, input_precision=PREC)
    b_N = tl.where((r // 8 == c // 8) & (r // 4 != c // 4), b_A, 0.0)
    b_Ai -= tl.dot(tl.dot(b_Ai, b_N, input_precision=PREC), b_Ai, input_precision=PREC)
    b_N = tl.where(r // 8 != c // 8, b_A, 0.0)
    b_Ai -= tl.dot(tl.dot(b_Ai, b_N, input_precision=PREC), b_Ai, input_precision=PREC)
    return b_Ai


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=[
        triton.Config({"BK": BK}, num_warps=num_warps)
        for BK in [32, 64]
        for num_warps in [1, 2, 4]
    ],
    key=["H", "Hg", "K", "BC"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fwd_kkt_solve_kernel(
    k,
    g,
    beta,
    A,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEAD_MAJOR: tl.constexpr = False,
    DOT_INV: tl.constexpr = False,
):
    """
    Fused kernel: compute beta * K @ K^T (lower triangular) + solve_tril (I+A)^{-1} in one pass.

    This kernel fuses chunk_scaled_dot_kkt_fwd and solve_tril into a single kernel,
    avoiding the HBM round-trip for the intermediate A matrix.

    Steps:
    1. Compute all 10 lower-triangular [BC, BC] blocks of beta * K @ K^T in registers
    2. Apply gate and beta scaling
    3. Forward substitution on diagonal blocks
    4. Block merge to get full (I+A)^{-1}
    5. Write result to A (output)
    """
    # HEAD_MAJOR: heads vary fastest across the grid, so the programs running at once read
    # the same token rows ([T, H, D] puts each head's row of a chunk 4 KB apart)
    if HEAD_MAJOR:
        i_bh, i_t = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    else:
        i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    if i_t * BT >= T:
        return

    i_tc0 = i_t * BT
    i_tc1 = i_t * BT + BC
    i_tc2 = i_t * BT + 2 * BC
    i_tc3 = i_t * BT + 3 * BC

    k += (bos * Hg + i_h // (H // Hg)) * K
    A += (bos * H + i_h) * BT

    o_i = tl.arange(0, BC)
    m_tc0 = (i_tc0 + o_i) < T
    m_tc1 = (i_tc1 + o_i) < T
    m_tc2 = (i_tc2 + o_i) < T
    m_tc3 = (i_tc3 + o_i) < T

    # load beta for each sub-chunk
    p_b0 = beta + bos * H + i_h + (i_tc0 + o_i) * H
    p_b1 = beta + bos * H + i_h + (i_tc1 + o_i) * H
    p_b2 = beta + bos * H + i_h + (i_tc2 + o_i) * H
    p_b3 = beta + bos * H + i_h + (i_tc3 + o_i) * H
    b_b0 = tl.load(p_b0, mask=m_tc0, other=0.0).to(tl.float32)
    b_b1 = tl.load(p_b1, mask=m_tc1, other=0.0).to(tl.float32)
    b_b2 = tl.load(p_b2, mask=m_tc2, other=0.0).to(tl.float32)
    b_b3 = tl.load(p_b3, mask=m_tc3, other=0.0).to(tl.float32)

    # load gate if used
    if USE_G:
        p_g0 = g + bos * H + i_h + (i_tc0 + o_i) * H
        p_g1 = g + bos * H + i_h + (i_tc1 + o_i) * H
        p_g2 = g + bos * H + i_h + (i_tc2 + o_i) * H
        p_g3 = g + bos * H + i_h + (i_tc3 + o_i) * H

        b_g0 = tl.load(p_g0, mask=m_tc0, other=0.0).to(tl.float32)
        b_g1 = tl.load(p_g1, mask=m_tc1, other=0.0).to(tl.float32)
        b_g2 = tl.load(p_g2, mask=m_tc2, other=0.0).to(tl.float32)
        b_g3 = tl.load(p_g3, mask=m_tc3, other=0.0).to(tl.float32)

    ############################################################################
    # Step 1: compute all 10 lower-triangular [BC, BC] blocks of K @ K^T
    ############################################################################

    # 4 diagonal blocks
    b_A00 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A11 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A22 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A33 = tl.zeros([BC, BC], dtype=tl.float32)

    # 6 off-diagonal blocks
    b_A10 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A20 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A21 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A30 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A31 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A32 = tl.zeros([BC, BC], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        p_k0 = k + (i_tc0 + o_i)[:, None] * (Hg * K) + o_k[None, :]
        b_k0 = tl.load(p_k0, mask=m_tc0[:, None] & m_k[None, :], other=0.0)
        # diagonal block 0
        b_A00 += tl.dot(b_k0, tl.trans(b_k0))

        if i_tc1 < T:
            p_k1 = k + (i_tc1 + o_i)[:, None] * (Hg * K) + o_k[None, :]
            b_k1 = tl.load(p_k1, mask=m_tc1[:, None] & m_k[None, :], other=0.0)
            # diagonal block 1
            b_A11 += tl.dot(b_k1, tl.trans(b_k1))
            # off-diagonal (1,0)
            b_A10 += tl.dot(b_k1, tl.trans(b_k0))

            if i_tc2 < T:
                p_k2 = k + (i_tc2 + o_i)[:, None] * (Hg * K) + o_k[None, :]
                b_k2 = tl.load(p_k2, mask=m_tc2[:, None] & m_k[None, :], other=0.0)
                # diagonal block 2
                b_A22 += tl.dot(b_k2, tl.trans(b_k2))
                # off-diagonal (2,0), (2,1)
                b_A20 += tl.dot(b_k2, tl.trans(b_k0))
                b_A21 += tl.dot(b_k2, tl.trans(b_k1))

                if i_tc3 < T:
                    p_k3 = k + (i_tc3 + o_i)[:, None] * (Hg * K) + o_k[None, :]
                    b_k3 = tl.load(p_k3, mask=m_tc3[:, None] & m_k[None, :], other=0.0)
                    # diagonal block 3
                    b_A33 += tl.dot(b_k3, tl.trans(b_k3))
                    # off-diagonal (3,0), (3,1), (3,2)
                    b_A30 += tl.dot(b_k3, tl.trans(b_k0))
                    b_A31 += tl.dot(b_k3, tl.trans(b_k1))
                    b_A32 += tl.dot(b_k3, tl.trans(b_k2))

    ############################################################################
    # Step 2: apply gate and beta scaling
    ############################################################################

    if USE_G:
        # diagonal blocks: g_diff = g_i - g_j within sub-chunk
        b_A00 *= safe_exp(b_g0[:, None] - b_g0[None, :])
        b_A11 *= safe_exp(b_g1[:, None] - b_g1[None, :])
        b_A22 *= safe_exp(b_g2[:, None] - b_g2[None, :])
        b_A33 *= safe_exp(b_g3[:, None] - b_g3[None, :])

        # off-diagonal blocks: g_diff = g_row - g_col (cross sub-chunk)
        b_A10 *= safe_exp(b_g1[:, None] - b_g0[None, :])
        b_A20 *= safe_exp(b_g2[:, None] - b_g0[None, :])
        b_A21 *= safe_exp(b_g2[:, None] - b_g1[None, :])
        b_A30 *= safe_exp(b_g3[:, None] - b_g0[None, :])
        b_A31 *= safe_exp(b_g3[:, None] - b_g1[None, :])
        b_A32 *= safe_exp(b_g3[:, None] - b_g2[None, :])

    # apply beta to row dimension and mask
    m_d = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]

    # diagonal blocks: strictly lower triangular within sub-chunk, scaled by beta
    b_A00 = (
        tl.where(m_d & (m_tc0[:, None] & m_tc0[None, :]), b_A00, 0.0) * b_b0[:, None]
    )
    b_A11 = (
        tl.where(m_d & (m_tc1[:, None] & m_tc1[None, :]), b_A11, 0.0) * b_b1[:, None]
    )
    b_A22 = (
        tl.where(m_d & (m_tc2[:, None] & m_tc2[None, :]), b_A22, 0.0) * b_b2[:, None]
    )
    b_A33 = (
        tl.where(m_d & (m_tc3[:, None] & m_tc3[None, :]), b_A33, 0.0) * b_b3[:, None]
    )

    # off-diagonal blocks: full block, scaled by beta
    b_A10 = b_A10 * b_b1[:, None]
    b_A20 = b_A20 * b_b2[:, None]
    b_A21 = b_A21 * b_b2[:, None]
    b_A30 = b_A30 * b_b3[:, None]
    b_A31 = b_A31 * b_b3[:, None]
    b_A32 = b_A32 * b_b3[:, None]

    ############################################################################
    # Step 3: forward substitution on diagonal blocks -> (I + A_diag)^{-1}
    #
    # Same algorithm as solve_tril, but rows are extracted from in-register
    # [BC, BC] tensor via tl.sum(tl.where(mask, tensor, 0), 0) instead of
    # tl.load from HBM.
    ############################################################################

    if DOT_INV:
        tl.static_assert(BC == 16)
        b_Ai00 = _tril_inv16(b_A00, o_i, m_I, _MERGE_DOT_PRECISION)
        b_Ai11 = _tril_inv16(b_A11, o_i, m_I, _MERGE_DOT_PRECISION)
        b_Ai22 = _tril_inv16(b_A22, o_i, m_I, _MERGE_DOT_PRECISION)
        b_Ai33 = _tril_inv16(b_A33, o_i, m_I, _MERGE_DOT_PRECISION)
    else:
        b_Ai00 = -b_A00
        b_Ai11 = -b_A11
        b_Ai22 = -b_A22
        b_Ai33 = -b_A33

        for i in range(2, min(BC, T - i_tc0)):
            b_a00 = tl.sum(tl.where((o_i == i)[:, None], -b_A00, 0.0), 0)
            b_a00 = tl.where(o_i < i, b_a00, 0.0)
            b_a00 = b_a00 + tl.sum(b_a00[:, None] * b_Ai00, 0)
            b_Ai00 = tl.where((o_i == i)[:, None], b_a00, b_Ai00)
        for i in range(2, min(BC, T - i_tc1)):
            b_a11 = tl.sum(tl.where((o_i == i)[:, None], -b_A11, 0.0), 0)
            b_a11 = tl.where(o_i < i, b_a11, 0.0)
            b_a11 = b_a11 + tl.sum(b_a11[:, None] * b_Ai11, 0)
            b_Ai11 = tl.where((o_i == i)[:, None], b_a11, b_Ai11)
        for i in range(2, min(BC, T - i_tc2)):
            b_a22 = tl.sum(tl.where((o_i == i)[:, None], -b_A22, 0.0), 0)
            b_a22 = tl.where(o_i < i, b_a22, 0.0)
            b_a22 = b_a22 + tl.sum(b_a22[:, None] * b_Ai22, 0)
            b_Ai22 = tl.where((o_i == i)[:, None], b_a22, b_Ai22)
        for i in range(2, min(BC, T - i_tc3)):
            b_a33 = tl.sum(tl.where((o_i == i)[:, None], -b_A33, 0.0), 0)
            b_a33 = tl.where(o_i < i, b_a33, 0.0)
            b_a33 = b_a33 + tl.sum(b_a33[:, None] * b_Ai33, 0)
            b_Ai33 = tl.where((o_i == i)[:, None], b_a33, b_Ai33)

        b_Ai00 += m_I
        b_Ai11 += m_I
        b_Ai22 += m_I
        b_Ai33 += m_I

    ############################################################################
    # Step 4: block merge -> full (I + A)^{-1}
    ############################################################################

    b_Ai10 = -tl.dot(
        tl.dot(b_Ai11, b_A10, input_precision=_MERGE_DOT_PRECISION),
        b_Ai00,
        input_precision=_MERGE_DOT_PRECISION,
    )
    b_Ai21 = -tl.dot(
        tl.dot(b_Ai22, b_A21, input_precision=_MERGE_DOT_PRECISION),
        b_Ai11,
        input_precision=_MERGE_DOT_PRECISION,
    )
    b_Ai32 = -tl.dot(
        tl.dot(b_Ai33, b_A32, input_precision=_MERGE_DOT_PRECISION),
        b_Ai22,
        input_precision=_MERGE_DOT_PRECISION,
    )

    b_Ai20 = -tl.dot(
        b_Ai22,
        tl.dot(b_A20, b_Ai00, input_precision=_MERGE_DOT_PRECISION)
        + tl.dot(b_A21, b_Ai10, input_precision=_MERGE_DOT_PRECISION),
        input_precision=_MERGE_DOT_PRECISION,
    )
    b_Ai31 = -tl.dot(
        b_Ai33,
        tl.dot(b_A31, b_Ai11, input_precision=_MERGE_DOT_PRECISION)
        + tl.dot(b_A32, b_Ai21, input_precision=_MERGE_DOT_PRECISION),
        input_precision=_MERGE_DOT_PRECISION,
    )
    b_Ai30 = -tl.dot(
        b_Ai33,
        tl.dot(b_A30, b_Ai00, input_precision=_MERGE_DOT_PRECISION)
        + tl.dot(b_A31, b_Ai10, input_precision=_MERGE_DOT_PRECISION)
        + tl.dot(b_A32, b_Ai20, input_precision=_MERGE_DOT_PRECISION),
        input_precision=_MERGE_DOT_PRECISION,
    )

    ############################################################################
    # Step 5: store full (I + A)^{-1} to output A
    ############################################################################

    p_A00 = A + (i_tc0 + o_i)[:, None] * (H * BT) + (0 * BC + o_i)[None, :]
    p_A10 = A + (i_tc1 + o_i)[:, None] * (H * BT) + (0 * BC + o_i)[None, :]
    p_A11 = A + (i_tc1 + o_i)[:, None] * (H * BT) + (1 * BC + o_i)[None, :]
    p_A20 = A + (i_tc2 + o_i)[:, None] * (H * BT) + (0 * BC + o_i)[None, :]
    p_A21 = A + (i_tc2 + o_i)[:, None] * (H * BT) + (1 * BC + o_i)[None, :]
    p_A22 = A + (i_tc2 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :]
    p_A30 = A + (i_tc3 + o_i)[:, None] * (H * BT) + (0 * BC + o_i)[None, :]
    p_A31 = A + (i_tc3 + o_i)[:, None] * (H * BT) + (1 * BC + o_i)[None, :]
    p_A32 = A + (i_tc3 + o_i)[:, None] * (H * BT) + (2 * BC + o_i)[None, :]
    p_A33 = A + (i_tc3 + o_i)[:, None] * (H * BT) + (3 * BC + o_i)[None, :]

    tl.store(
        p_A00,
        b_Ai00.to(p_A00.dtype.element_ty),
        mask=m_tc0[:, None] & (o_i < BT)[None, :],
    )
    tl.store(
        p_A10,
        b_Ai10.to(p_A10.dtype.element_ty),
        mask=m_tc1[:, None] & (o_i < BT)[None, :],
    )
    tl.store(
        p_A11,
        b_Ai11.to(p_A11.dtype.element_ty),
        mask=m_tc1[:, None] & ((BC + o_i) < BT)[None, :],
    )
    tl.store(
        p_A20,
        b_Ai20.to(p_A20.dtype.element_ty),
        mask=m_tc2[:, None] & (o_i < BT)[None, :],
    )
    tl.store(
        p_A21,
        b_Ai21.to(p_A21.dtype.element_ty),
        mask=m_tc2[:, None] & ((BC + o_i) < BT)[None, :],
    )
    tl.store(
        p_A22,
        b_Ai22.to(p_A22.dtype.element_ty),
        mask=m_tc2[:, None] & ((2 * BC + o_i) < BT)[None, :],
    )
    tl.store(
        p_A30,
        b_Ai30.to(p_A30.dtype.element_ty),
        mask=m_tc3[:, None] & (o_i < BT)[None, :],
    )
    tl.store(
        p_A31,
        b_Ai31.to(p_A31.dtype.element_ty),
        mask=m_tc3[:, None] & ((BC + o_i) < BT)[None, :],
    )
    tl.store(
        p_A32,
        b_Ai32.to(p_A32.dtype.element_ty),
        mask=m_tc3[:, None] & ((2 * BC + o_i) < BT)[None, :],
    )
    tl.store(
        p_A33,
        b_Ai33.to(p_A33.dtype.element_ty),
        mask=m_tc3[:, None] & ((3 * BC + o_i) < BT)[None, :],
    )


@triton.jit
def _cat_cols(a, b, M: tl.constexpr, N: tl.constexpr):
    # [M, N], [M, N] -> [M, 2N] = [a | b]
    return tl.reshape(tl.permute(tl.join(a, b), (0, 2, 1)), (M, 2 * N))


@triton.jit
def _cat_rows(a, b, M: tl.constexpr, N: tl.constexpr):
    # [M, N], [M, N] -> [2M, N] = [a; b]
    return tl.reshape(tl.permute(tl.join(a, b), (2, 0, 1)), (2 * M, N))


@triton.jit
def _cat_row4(a0, a1, a2, a3, BC: tl.constexpr):
    return _cat_cols(
        _cat_cols(a0, a1, BC, BC), _cat_cols(a2, a3, BC, BC), BC, 2 * BC
    )


@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fwd_intra_qk_kernel(
    q,
    k,
    v,
    g,
    beta,
    w,
    u,
    A_qk,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    V_ROW_STRIDE: tl.constexpr,
    QK: tl.constexpr = True,
    DOT_INV: tl.constexpr = False,
    BW: tl.constexpr = 64,
):
    """chunk_gated_delta_rule_fwd_kkt_solve_kernel, recompute_w_u_fwd_kernel and
    chunk_gated_qk_kernel for one (value head, chunk) of a varlen batch, heads fastest
    across the grid. Each part is the stock kernel's code; (I + A)^{-1} goes from the
    solve to the w / u products in registers, as the bf16 tile recompute_w_u would
    load (zero above the diagonal blocks and in the rows past the sequence).
    QK=False skips chunk_gated_qk (q and A_qk are not accessed); DOT_INV as in
    chunk_gated_delta_rule_fwd_kkt_solve_kernel; BW: w / u column block (each dot still
    reduces over the chunk's BT rows, so the values do not depend on it)."""
    i_h, i_t = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_n, i_t = (
        tl.load(chunk_indices + i_t * 2).to(tl.int32),
        tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64),
    )
    bos, eos = (
        tl.load(cu_seqlens + i_n).to(tl.int32),
        tl.load(cu_seqlens + i_n + 1).to(tl.int32),
    )
    T = eos - bos
    # A captured prefill graph pads the chunk table past the sequence.
    if i_t * BT >= T:
        return

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_A = tl.arange(0, BT)
    if QK:
        # chunk_gated_qk_kernel, for value head i_h only
        o_kq = tl.arange(0, K)
        p_qh = q + (bos.to(tl.int64) * Hg + i_h // (H // Hg)) * K
        p_kh = k + (bos.to(tl.int64) * Hg + i_h // (H // Hg)) * K
        b_q = tl.load(
            p_qh + o_t[:, None] * (Hg * K) + o_kq[None, :],
            mask=m_t[:, None],
            other=0.0,
        )
        # k^T from row loads: the same operand values as the stock transposed load
        b_kt = tl.trans(
            tl.load(
                p_kh + o_t[:, None] * (Hg * K) + o_kq[None, :],
                mask=m_t[:, None],
                other=0.0,
            )
        )
        b_S = tl.zeros([BT, BT], dtype=tl.float32)
        b_S += tl.dot(b_q, b_kt)
        b_gt = tl.load(g + bos * H + i_h + o_t * H, mask=m_t, other=0.0)
        b_S = b_S * safe_exp(b_gt[:, None] - b_gt[None, :])
        b_S = tl.where(o_A[:, None] >= o_A[None, :], b_S, 0)
        p_S = A_qk + (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_A[None, :]
        tl.store(p_S, b_S.to(p_S.dtype.element_ty), mask=m_t[:, None])

    # chunk_gated_delta_rule_fwd_kkt_solve_kernel steps 1-4
    i_tc0 = i_t * BT
    i_tc1 = i_t * BT + BC
    i_tc2 = i_t * BT + 2 * BC
    i_tc3 = i_t * BT + 3 * BC

    k += (bos * Hg + i_h // (H // Hg)) * K

    o_i = tl.arange(0, BC)
    m_tc0 = (i_tc0 + o_i) < T
    m_tc1 = (i_tc1 + o_i) < T
    m_tc2 = (i_tc2 + o_i) < T
    m_tc3 = (i_tc3 + o_i) < T

    p_b0 = beta + bos * H + i_h + (i_tc0 + o_i) * H
    p_b1 = beta + bos * H + i_h + (i_tc1 + o_i) * H
    p_b2 = beta + bos * H + i_h + (i_tc2 + o_i) * H
    p_b3 = beta + bos * H + i_h + (i_tc3 + o_i) * H
    b_b0 = tl.load(p_b0, mask=m_tc0, other=0.0).to(tl.float32)
    b_b1 = tl.load(p_b1, mask=m_tc1, other=0.0).to(tl.float32)
    b_b2 = tl.load(p_b2, mask=m_tc2, other=0.0).to(tl.float32)
    b_b3 = tl.load(p_b3, mask=m_tc3, other=0.0).to(tl.float32)

    p_g0 = g + bos * H + i_h + (i_tc0 + o_i) * H
    p_g1 = g + bos * H + i_h + (i_tc1 + o_i) * H
    p_g2 = g + bos * H + i_h + (i_tc2 + o_i) * H
    p_g3 = g + bos * H + i_h + (i_tc3 + o_i) * H
    b_g0 = tl.load(p_g0, mask=m_tc0, other=0.0).to(tl.float32)
    b_g1 = tl.load(p_g1, mask=m_tc1, other=0.0).to(tl.float32)
    b_g2 = tl.load(p_g2, mask=m_tc2, other=0.0).to(tl.float32)
    b_g3 = tl.load(p_g3, mask=m_tc3, other=0.0).to(tl.float32)

    b_A00 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A11 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A22 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A33 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A10 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A20 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A21 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A30 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A31 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A32 = tl.zeros([BC, BC], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        p_k0 = k + (i_tc0 + o_i)[:, None] * (Hg * K) + o_k[None, :]
        b_k0 = tl.load(p_k0, mask=m_tc0[:, None] & m_k[None, :], other=0.0)
        b_A00 += tl.dot(b_k0, tl.trans(b_k0))

        if i_tc1 < T:
            p_k1 = k + (i_tc1 + o_i)[:, None] * (Hg * K) + o_k[None, :]
            b_k1 = tl.load(p_k1, mask=m_tc1[:, None] & m_k[None, :], other=0.0)
            b_A11 += tl.dot(b_k1, tl.trans(b_k1))
            b_A10 += tl.dot(b_k1, tl.trans(b_k0))

            if i_tc2 < T:
                p_k2 = k + (i_tc2 + o_i)[:, None] * (Hg * K) + o_k[None, :]
                b_k2 = tl.load(p_k2, mask=m_tc2[:, None] & m_k[None, :], other=0.0)
                b_A22 += tl.dot(b_k2, tl.trans(b_k2))
                b_A20 += tl.dot(b_k2, tl.trans(b_k0))
                b_A21 += tl.dot(b_k2, tl.trans(b_k1))

                if i_tc3 < T:
                    p_k3 = k + (i_tc3 + o_i)[:, None] * (Hg * K) + o_k[None, :]
                    b_k3 = tl.load(
                        p_k3, mask=m_tc3[:, None] & m_k[None, :], other=0.0
                    )
                    b_A33 += tl.dot(b_k3, tl.trans(b_k3))
                    b_A30 += tl.dot(b_k3, tl.trans(b_k0))
                    b_A31 += tl.dot(b_k3, tl.trans(b_k1))
                    b_A32 += tl.dot(b_k3, tl.trans(b_k2))

    b_A00 *= safe_exp(b_g0[:, None] - b_g0[None, :])
    b_A11 *= safe_exp(b_g1[:, None] - b_g1[None, :])
    b_A22 *= safe_exp(b_g2[:, None] - b_g2[None, :])
    b_A33 *= safe_exp(b_g3[:, None] - b_g3[None, :])
    b_A10 *= safe_exp(b_g1[:, None] - b_g0[None, :])
    b_A20 *= safe_exp(b_g2[:, None] - b_g0[None, :])
    b_A21 *= safe_exp(b_g2[:, None] - b_g1[None, :])
    b_A30 *= safe_exp(b_g3[:, None] - b_g0[None, :])
    b_A31 *= safe_exp(b_g3[:, None] - b_g1[None, :])
    b_A32 *= safe_exp(b_g3[:, None] - b_g2[None, :])

    m_d = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]
    b_A00 = (
        tl.where(m_d & (m_tc0[:, None] & m_tc0[None, :]), b_A00, 0.0) * b_b0[:, None]
    )
    b_A11 = (
        tl.where(m_d & (m_tc1[:, None] & m_tc1[None, :]), b_A11, 0.0) * b_b1[:, None]
    )
    b_A22 = (
        tl.where(m_d & (m_tc2[:, None] & m_tc2[None, :]), b_A22, 0.0) * b_b2[:, None]
    )
    b_A33 = (
        tl.where(m_d & (m_tc3[:, None] & m_tc3[None, :]), b_A33, 0.0) * b_b3[:, None]
    )
    b_A10 = b_A10 * b_b1[:, None]
    b_A20 = b_A20 * b_b2[:, None]
    b_A21 = b_A21 * b_b2[:, None]
    b_A30 = b_A30 * b_b3[:, None]
    b_A31 = b_A31 * b_b3[:, None]
    b_A32 = b_A32 * b_b3[:, None]

    if DOT_INV:
        tl.static_assert(BC == 16)
        b_Ai00 = _tril_inv16(b_A00, o_i, m_I, _MERGE_DOT_PRECISION)
        b_Ai11 = _tril_inv16(b_A11, o_i, m_I, _MERGE_DOT_PRECISION)
        b_Ai22 = _tril_inv16(b_A22, o_i, m_I, _MERGE_DOT_PRECISION)
        b_Ai33 = _tril_inv16(b_A33, o_i, m_I, _MERGE_DOT_PRECISION)
    else:
        b_Ai00 = -b_A00
        b_Ai11 = -b_A11
        b_Ai22 = -b_A22
        b_Ai33 = -b_A33
        for i in range(2, min(BC, T - i_tc0)):
            b_a00 = tl.sum(tl.where((o_i == i)[:, None], -b_A00, 0.0), 0)
            b_a00 = tl.where(o_i < i, b_a00, 0.0)
            b_a00 = b_a00 + tl.sum(b_a00[:, None] * b_Ai00, 0)
            b_Ai00 = tl.where((o_i == i)[:, None], b_a00, b_Ai00)
        for i in range(2, min(BC, T - i_tc1)):
            b_a11 = tl.sum(tl.where((o_i == i)[:, None], -b_A11, 0.0), 0)
            b_a11 = tl.where(o_i < i, b_a11, 0.0)
            b_a11 = b_a11 + tl.sum(b_a11[:, None] * b_Ai11, 0)
            b_Ai11 = tl.where((o_i == i)[:, None], b_a11, b_Ai11)
        for i in range(2, min(BC, T - i_tc2)):
            b_a22 = tl.sum(tl.where((o_i == i)[:, None], -b_A22, 0.0), 0)
            b_a22 = tl.where(o_i < i, b_a22, 0.0)
            b_a22 = b_a22 + tl.sum(b_a22[:, None] * b_Ai22, 0)
            b_Ai22 = tl.where((o_i == i)[:, None], b_a22, b_Ai22)
        for i in range(2, min(BC, T - i_tc3)):
            b_a33 = tl.sum(tl.where((o_i == i)[:, None], -b_A33, 0.0), 0)
            b_a33 = tl.where(o_i < i, b_a33, 0.0)
            b_a33 = b_a33 + tl.sum(b_a33[:, None] * b_Ai33, 0)
            b_Ai33 = tl.where((o_i == i)[:, None], b_a33, b_Ai33)
        b_Ai00 += m_I
        b_Ai11 += m_I
        b_Ai22 += m_I
        b_Ai33 += m_I

    b_Ai10 = -tl.dot(
        tl.dot(b_Ai11, b_A10, input_precision=_MERGE_DOT_PRECISION),
        b_Ai00,
        input_precision=_MERGE_DOT_PRECISION,
    )
    b_Ai21 = -tl.dot(
        tl.dot(b_Ai22, b_A21, input_precision=_MERGE_DOT_PRECISION),
        b_Ai11,
        input_precision=_MERGE_DOT_PRECISION,
    )
    b_Ai32 = -tl.dot(
        tl.dot(b_Ai33, b_A32, input_precision=_MERGE_DOT_PRECISION),
        b_Ai22,
        input_precision=_MERGE_DOT_PRECISION,
    )
    b_Ai20 = -tl.dot(
        b_Ai22,
        tl.dot(b_A20, b_Ai00, input_precision=_MERGE_DOT_PRECISION)
        + tl.dot(b_A21, b_Ai10, input_precision=_MERGE_DOT_PRECISION),
        input_precision=_MERGE_DOT_PRECISION,
    )
    b_Ai31 = -tl.dot(
        b_Ai33,
        tl.dot(b_A31, b_Ai11, input_precision=_MERGE_DOT_PRECISION)
        + tl.dot(b_A32, b_Ai21, input_precision=_MERGE_DOT_PRECISION),
        input_precision=_MERGE_DOT_PRECISION,
    )
    b_Ai30 = -tl.dot(
        b_Ai33,
        tl.dot(b_A30, b_Ai00, input_precision=_MERGE_DOT_PRECISION)
        + tl.dot(b_A31, b_Ai10, input_precision=_MERGE_DOT_PRECISION)
        + tl.dot(b_A32, b_Ai20, input_precision=_MERGE_DOT_PRECISION),
        input_precision=_MERGE_DOT_PRECISION,
    )

    # The [BT, BT] tile recompute_w_u_fwd_kernel loads: the stores of step 5 rounded to
    # k's dtype, zero where kkt_solve writes nothing.
    dt = k.dtype.element_ty
    b_z = tl.zeros([BC, BC], dtype=dt)
    b_A = _cat_rows(
        _cat_rows(
            _cat_row4(b_Ai00.to(dt), b_z, b_z, b_z, BC),
            _cat_row4(b_Ai10.to(dt), b_Ai11.to(dt), b_z, b_z, BC),
            BC,
            BT,
        ),
        _cat_rows(
            _cat_row4(b_Ai20.to(dt), b_Ai21.to(dt), b_Ai22.to(dt), b_z, BC),
            _cat_row4(b_Ai30.to(dt), b_Ai31.to(dt), b_Ai32.to(dt), b_Ai33.to(dt), BC),
            BC,
            BT,
        ),
        2 * BC,
        BT,
    )
    b_A = tl.where(m_t[:, None], b_A, 0.0).to(dt)

    # recompute_w_u_fwd_kernel (BK = BV = BW)
    p_beta = beta + bos * H + i_h + o_t * H
    p_g = g + (bos * H + i_h) + o_t * H
    b_beta = tl.load(p_beta, mask=m_t, other=0.0)
    b_g = tl.exp(tl.load(p_g, mask=m_t, other=0.0))
    for i_v in range(tl.cdiv(V, BW)):
        o_v = i_v * BW + tl.arange(0, BW)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        if V_ROW_STRIDE == 0:
            p_v = v + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
        else:
            p_v = (
                v
                + bos.to(tl.int64) * V_ROW_STRIDE
                + i_h * V
                + o_t[:, None] * V_ROW_STRIDE
                + o_v[None, :]
            )
        p_u = u + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_v, other=0.0)
        b_vb = (b_v * b_beta[:, None]).to(b_v.dtype)
        b_u = tl.dot(b_A, b_vb, allow_tf32=False)
        tl.store(p_u, b_u.to(p_u.dtype.element_ty), mask=m_v)
    for i_k in range(tl.cdiv(K, BW)):
        o_k = i_k * BW + tl.arange(0, BW)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        p_k = k + o_t[:, None] * (Hg * K) + o_k[None, :]
        p_w = w + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        b_k = tl.load(p_k, mask=m_k, other=0.0)
        b_kb = (b_k * b_beta[:, None] * b_g[:, None]).to(b_k.dtype)
        b_w = tl.dot(b_A, b_kb)
        tl.store(p_w, b_w.to(p_w.dtype.element_ty), mask=m_k)


# num_warps of chunk_gated_delta_rule_fwd_intra_qk_kernel: with more, the solve's 16 x 16
# row reductions cross warps (gfx1250, 16K tokens: 1 warp 278 us, 2 warps 349, 4 warps 503).
INTRA_QK_WARPS = 1


def chunk_gated_delta_rule_fwd_intra_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.LongTensor,
    chunk_indices: torch.LongTensor,
    v_row_stride: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """chunk_gated_delta_rule_fwd_intra (w, u) + chunk_o.chunk_gated_qk (A_qk) in one
    kernel, for varlen [1, T, Hg, K] q / k and [1, T, H, V] v (contiguous, or a view
    with token stride `v_row_stride`, head stride V and unit inner stride)."""
    B, T, Hg, K = k.shape
    H, V = v.shape[-2], v.shape[-1]
    BT = 64
    w = k.new_empty(B, T, H, K)
    u = v.new_empty(B, T, H, V)
    A_qk = q.new_empty(1, T, H, BT)
    chunk_gated_delta_rule_fwd_intra_qk_kernel[(H, len(chunk_indices))](
        q,
        k,
        v,
        g,
        beta,
        w,
        u,
        A_qk,
        cu_seqlens,
        chunk_indices,
        T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BC=16,
        BK=64,
        V_ROW_STRIDE=v_row_stride or 0,
        num_warps=INTRA_QK_WARPS,
    )
    return w, u, A_qk


# launch config of chunk_gated_delta_rule_fwd_kkt_w_u (w / u column block BW): gfx1250,
# 16K tokens, 302 VGPRs, 153 us vs 166-215 for 1 / 2 stages and BW 16 / 64, 188 at 2 warps
KKT_W_U_WARPS = 1
KKT_W_U_STAGES = 2
KKT_W_U_BW = 32


def chunk_gated_delta_rule_fwd_kkt_w_u(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.LongTensor,
    chunk_indices: torch.LongTensor,
    v_row_stride: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """w, u of chunk_gated_delta_rule_fwd_intra from one kernel without the A tensor, for
    varlen [1, T, Hg, K] k and [1, T, H, V] v (contiguous, or a view with token stride
    `v_row_stride`, head stride V and unit inner stride)."""
    B, T, Hg, K = k.shape
    H, V = v.shape[-2], v.shape[-1]
    w = k.new_empty(B, T, H, K)
    u = v.new_empty(B, T, H, V)
    # q / A_qk are not accessed with QK=False
    chunk_gated_delta_rule_fwd_intra_qk_kernel[(H, len(chunk_indices))](
        k,
        k,
        v,
        g,
        beta,
        w,
        u,
        w,
        cu_seqlens,
        chunk_indices,
        T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=64,
        BC=16,
        BK=64,
        V_ROW_STRIDE=v_row_stride or 0,
        QK=False,
        DOT_INV=kkt_dot_inv(),
        BW=KKT_W_U_BW,
        num_warps=KKT_W_U_WARPS,
        num_stages=KKT_W_U_STAGES,
    )
    return w, u


def chunk_gated_delta_rule_fwd_intra(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
    v_row_stride: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""
    GDN intra-chunk forward: fused kkt + solve_tril + recompute_w_u.

    Equivalent to:
        A = chunk_scaled_dot_kkt_fwd(k, g, beta, ...)       # kernel 1
        A = solve_tril(A, ...)                                # kernel 2
        w, u = recompute_w_u_fwd(k, v, beta, A, g, ...)      # kernel 3

    Fuses kernels 1+2 into a single kernel, reducing from 3 to 2 kernel launches
    and eliminating the HBM round-trip for the intermediate A matrix.

    Args:
        k (torch.Tensor):
            The key tensor of shape `[B, T, H, K]`.
        v (torch.Tensor):
            The value tensor of shape `[B, T, H, V]`.
        g (torch.Tensor):
            The cumulative sum of the gate tensor of shape `[B, T, H]`. Default: `None`.
        beta (torch.Tensor):
            The beta tensor of shape `[B, T, H]`.
        cu_seqlens (torch.LongTensor):
            The cumulative sequence lengths. Default: `None`.
        chunk_size (int):
            The chunk size. Default: 64.
        chunk_indices (torch.LongTensor):
            Precomputed chunk indices. Default: `None`.
        v_row_stride (int):
            v's token stride when v is a `[1, T, H, V]` view (head stride V, unit
            inner stride) instead of contiguous. Default: `None`.

    Returns:
        w (torch.Tensor): shape `[B, T, H, K]`
        u (torch.Tensor): shape `[B, T, H, V]`
        A (torch.Tensor): shape `[B, T, H, BT]`, the solved (I+A)^{-1} matrix
    """
    B, T, Hg, K = k.shape
    H = beta.shape[-1]
    BT = chunk_size
    BC = 16

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)

    # Step 1: fused kkt + solve_tril
    no_fill = kkt_no_fill()
    A = (torch.empty if no_fill else torch.zeros)(
        B, T, H, BT, device=k.device, dtype=k.dtype
    )
    head_major = use_gfx115_kernels()
    chunk_gated_delta_rule_fwd_kkt_solve_kernel[
        (B * H, NT) if head_major else (NT, B * H)
    ](
        HEAD_MAJOR=head_major,
        k=k,
        g=g,
        beta=beta,
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        BT=BT,
        BC=BC,
        DOT_INV=kkt_dot_inv(),
    )

    # Step 2: recompute_w_u
    w, u = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        g_cumsum=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        v_row_stride=v_row_stride,
        a_lower_bc=BC if no_fill else 0,
    )
    return w, u, A
