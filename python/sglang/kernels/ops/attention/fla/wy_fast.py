# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/wy_fast.py
# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.index import prepare_chunk_indices
from sglang.srt.utils import use_gfx115_kernels


def gfx1250_launch_cfg() -> bool:
    from sglang.srt.environ import envs
    from sglang.srt.utils import is_gfx1250_supported

    return envs.SGLANG_ROCM_GDN_PREFILL_LAUNCH_CFG.get() and is_gfx1250_supported()


# @triton.autotune(
#     configs=[
#         triton.Config({}, num_warps=num_warps, num_stages=num_stages)
#         for num_warps in [2, 4, 8]
#         for num_stages in [2, 3, 4]
#     ],
#     key=["H", "K", "V", "BT", "BK", "BV", "IS_VARLEN"],
# )
@triton.jit(do_not_specialize=["T"])
def recompute_w_u_fwd_kernel(
    k,
    v,
    beta,
    w,
    u,
    A,
    g,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEAD_MAJOR: tl.constexpr = False,
    V_ROW_STRIDE: tl.constexpr = 0,
    A_LOWER_BC: tl.constexpr = 0,
):
    # HEAD_MAJOR: heads vary fastest across the grid, so the programs running at once read
    # the same token rows ([T, H, D] puts each head's row of a chunk 4 KB apart)
    # V_ROW_STRIDE: v's token stride when v is a view (head stride V); 0: contiguous v.
    # A_LOWER_BC > 0: only A's [A_LOWER_BC, A_LOWER_BC] blocks on or below the diagonal were
    # written (A not zero-filled); the others are read as 0.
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
    # A captured prefill graph pads the chunk table past the sequence; the
    # masked body would write nothing, so skip it as kkt_solve already does.
    if i_t * BT >= T:
        return

    o_t = i_t * BT + tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = o_t < T
    m_A = m_t[:, None] & (o_A[None, :] < BT)
    p_beta = beta + bos * H + i_h + o_t * H
    p_g = g + (bos * H + i_h) + o_t * H
    p_A = A + (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_A[None, :]
    b_beta = tl.load(p_beta, mask=m_t, other=0.0)
    b_A = tl.load(p_A, mask=m_A, other=0.0)
    if A_LOWER_BC > 0:
        o_r = tl.arange(0, BT)
        m_low = (o_A[None, :] // A_LOWER_BC) <= (o_r[:, None] // A_LOWER_BC)
        b_A = tl.where(m_low, b_A, 0.0).to(b_A.dtype)
    b_g = tl.exp(tl.load(p_g, mask=m_t, other=0.0))

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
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

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        p_k = (
            k
            + (bos * Hg + i_h // (H // Hg)) * K
            + o_t[:, None] * (Hg * K)
            + o_k[None, :]
        )
        p_w = w + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        b_k = tl.load(p_k, mask=m_k, other=0.0)
        b_kb = (b_k * b_beta[:, None] * b_g[:, None]).to(b_k.dtype)
        b_w = tl.dot(b_A, b_kb)
        tl.store(p_w, b_w.to(p_w.dtype.element_ty), mask=m_k)


def recompute_w_u_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g_cumsum: torch.Tensor,
    A: torch.Tensor,
    cu_seqlens: Optional[torch.LongTensor],
    chunk_indices: torch.LongTensor | None = None,
    v_row_stride: Optional[int] = None,
    a_lower_bc: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """v_row_stride: v is a [1, T, H, V] view with this token stride (head stride V,
    unit inner stride) instead of a contiguous tensor. a_lower_bc > 0: only A's blocks
    of that size on or below the diagonal hold values (the rest is not initialized)."""
    B, T, Hg, K, V = *k.shape, v.shape[-1]
    H = v.shape[-2]
    BT = A.shape[-1]

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    BK = 64
    BV = 64
    if v_row_stride is None:
        u = torch.empty_like(v)
    else:
        assert B == 1 and v.stride(-1) == 1 and v.stride(-2) == V
        u = v.new_empty(v.shape)
    w = k.new_empty(B, T, H, K)
    head_major = use_gfx115_kernels()
    # The dots reduce over the chunk's BT rows, so warps / stages leave the values unchanged.
    num_warps, num_stages = (1, 4) if gfx1250_launch_cfg() else (4, 3)
    recompute_w_u_fwd_kernel[(B * H, NT) if head_major else (NT, B * H)](
        HEAD_MAJOR=head_major,
        k=k,
        v=v,
        beta=beta,
        w=w,
        u=u,
        A=A,
        g=g_cumsum,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
        IS_VARLEN=cu_seqlens is not None,
        V_ROW_STRIDE=v_row_stride or 0,
        A_LOWER_BC=a_lower_bc,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return w, u


fwd_recompute_w_u = recompute_w_u_fwd
