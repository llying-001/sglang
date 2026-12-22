"""Gluon gfx1250 kernel for the fused GDN h+o step (SGLANG_ROCM_GDN_PREFILL_GLUON_H_O).

fla/chunk_delta_h.py's chunk_gated_delta_rule_fwd_kernel_h_o computed transposed, in the
layout of aiter's chunk_kda walk: the [BV, K] state stays in transposed WMMA accumulators
(four K = 32 quarters, so that each WMMA reads a 32-wide operand slice) and is the A operand
of h w^T and h q^T; v_new^T is the A operand of v_new^T A_qk^T and of the update; every
accumulator -> operand conversion is register-only (assert_trivial); the chunk's w / q / k /
u / A_qk tiles come through a NUM_STAGES-deep ring of tensor-data-mover loads; the gate
exponentials are computed one per lane and then distributed to the tile columns. Each value
is the same sum of the same products in the same order as in the Triton kernel (the K = 128
chains run over the quarters in K order), so the output is bitwise equal.
"""

from typing import Optional, Tuple

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from sglang.kernels.ops.attention.fla.chunk_delta_h import _fp_fusion_enabled
from sglang.kernels.ops.attention.fla.index import prepare_chunk_offsets

CHUNK_SIZE = 64

# (BV, num_warps, num_stages) measured at Qwen3.8's shape (H 48, Hg 16, K = V = 128).
_GLUON_H_O_CONFIG = (32, 2, 2)
_GLUON_H_O_WAIT_CONFIG = (32, 2, 2)
_GLUON_W_U_QK_WARPS = 4
# Persistent producer: programs per CU (two of its LDS tiles leave room for an h+o program).
_GLUON_W_U_QK_PER_CU = 2

_tdm = gl.amd.gfx1250.tdm


@gluon.jit
def _load_chunk(
    dw,
    dq,
    dk,
    du,
    da,
    w_s,
    q_s,
    k_s,
    u_s,
    a_s,
    i,
    flag_p,
    epoch,
    BT: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    FLAG_STRIDE: gl.constexpr,
    POLL: gl.constexpr,
    DEV: gl.constexpr,
):
    """DEV: chunk i's w / u / A_qk come from the side-stream kernel (device-scope stores, a
    barrier, then the flag) and are read at device scope too (.cg), so neither side needs a
    whole-cache writeback / invalidate (what an acquire / release at gpu scope costs).
    POLL: wait for the flag here."""
    s = i % NUM_STAGES
    if POLL:
        gl.atomic_poll(flag_p + i * FLAG_STRIDE, epoch, sem="relaxed", scope="gpu")
    if DEV:
        CM: gl.constexpr = ".cg"
    else:
        CM: gl.constexpr = ""
    uw = _tdm.update_tensor_descriptor(dw, add_offsets=[i * BT, 0], clamp_bounds=True)
    uq = _tdm.update_tensor_descriptor(dq, add_offsets=[i * BT, 0], clamp_bounds=True)
    uk = _tdm.update_tensor_descriptor(dk, add_offsets=[i * BT, 0], clamp_bounds=True)
    uu = _tdm.update_tensor_descriptor(du, add_offsets=[i * BT, 0], clamp_bounds=True)
    ua = _tdm.update_tensor_descriptor(da, add_offsets=[i * BT, 0], clamp_bounds=True)
    if NUM_WARPS == 4:
        _tdm.async_load_fused(
            [
                (uw, w_s.index(s), 0b0001),
                (uq, q_s.index(s), 0b0010),
                (uk, k_s.index(s), 0b0100),
                (uu, u_s.index(s), 0b1000),
            ],
            cache_modifier=CM,
        )
    elif NUM_WARPS == 2:
        if DEV:
            _tdm.async_load_fused(
                [(uw, w_s.index(s), 0b01), (uu, u_s.index(s), 0b10)], cache_modifier=CM
            )
            _tdm.async_load_fused([(uq, q_s.index(s), 0b01), (uk, k_s.index(s), 0b10)])
        else:
            _tdm.async_load_fused([(uw, w_s.index(s), 0b01), (uq, q_s.index(s), 0b10)])
            _tdm.async_load_fused([(uk, k_s.index(s), 0b01), (uu, u_s.index(s), 0b10)])
    else:
        _tdm.async_load(uw, dest=w_s.index(s), cache_modifier=CM)
        _tdm.async_load(uq, dest=q_s.index(s))
        _tdm.async_load(uk, dest=k_s.index(s))
        _tdm.async_load(uu, dest=u_s.index(s), cache_modifier=CM)
    _tdm.async_load(ua, dest=a_s.index(s), cache_modifier=CM)


@gluon.jit
def _state_mm(b0, b1, b2, b3, x, acc, B_OP: gl.constexpr):
    # acc + h x^T with h given as its four bf16 K = 32 quarters: one WMMA chain in K order
    acc = gl.amd.gfx1250.wmma(b0, x.slice(0, 32, dim=1).permute([1, 0]).load(B_OP), acc)
    acc = gl.amd.gfx1250.wmma(b1, x.slice(32, 32, dim=1).permute([1, 0]).load(B_OP), acc)
    acc = gl.amd.gfx1250.wmma(b2, x.slice(64, 32, dim=1).permute([1, 0]).load(B_OP), acc)
    acc = gl.amd.gfx1250.wmma(b3, x.slice(96, 32, dim=1).permute([1, 0]).load(B_OP), acc)
    return acc


@gluon.jit
def _step(
    S0,
    S1,
    S2,
    S3,
    g_c,
    gl_c,
    i,
    g_p,
    w_s,
    q_s,
    k_s,
    u_s,
    a_s,
    o_s,
    o_p,
    h_p,
    s_off,
    T_n,
    scale,
    H: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BV: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    MMA: gl.constexpr,
    A_OP: gl.constexpr,
    B_OP: gl.constexpr,
    G1: gl.constexpr,
    FP_FUSION: gl.constexpr,
    SAVE_H: gl.constexpr,
):
    s = i % NUM_STAGES
    if SAVE_H:
        h_i = h_p + i.to(gl.int64) * (H * V * K)
        gl.amd.gfx1250.buffer_store(S0.to(h_p.dtype.element_ty), h_i, s_off)
        gl.amd.gfx1250.buffer_store(S1.to(h_p.dtype.element_ty), h_i + 32, s_off)
        gl.amd.gfx1250.buffer_store(S2.to(h_p.dtype.element_ty), h_i + 64, s_off)
        gl.amd.gfx1250.buffer_store(S3.to(h_p.dtype.element_ty), h_i + 96, s_off)
    COL: gl.constexpr = gl.SliceLayout(0, MMA)
    e_g = gl.convert_layout(gl.exp(g_c), COL)
    e_gv = gl.convert_layout(
        gl.exp(gl.where(gl_c - g_c <= 0, gl_c - g_c, float("-inf"))), COL
    )
    e_last = gl.exp(gl_c)
    # The next chunk's gates, used one step later. T_n >= 1 here, so the indices are
    # clamped instead of masked (a masked strided load branches per element).
    t1 = (i + 1) * BT + gl.arange(0, BT, G1)
    g_n = gl.load(g_p + gl.minimum(t1, T_n - 1).to(gl.int64) * H)
    g_n = gl.where(t1 < T_n, g_n, 0.0)
    gl_n = gl.load(g_p + (gl.minimum((i + 2) * BT, T_n) - 1).to(gl.int64) * H)

    zero_t = gl.zeros([BV, BT], gl.float32, MMA)
    b0 = gl.convert_layout(S0.to(gl.bfloat16), A_OP, assert_trivial=True)
    b1 = gl.convert_layout(S1.to(gl.bfloat16), A_OP, assert_trivial=True)
    b2 = gl.convert_layout(S2.to(gl.bfloat16), A_OP, assert_trivial=True)
    b3 = gl.convert_layout(S3.to(gl.bfloat16), A_OP, assert_trivial=True)
    # v_new^T = u^T - h w^T
    v = u_s.index(s).permute([1, 0]).load(MMA).to(gl.float32)
    v = v - _state_mm(b0, b1, b2, b3, w_s.index(s), zero_t, B_OP)
    # h = h exp(g_last) + (v_new^T exp(g_last - g)) k, the add kept out of the WMMA
    vgb = gl.convert_layout((v * e_gv[None, :]).to(gl.bfloat16), A_OP, assert_trivial=True)
    k_c = k_s.index(s)
    zero_q = gl.zeros([BV, 32], gl.float32, MMA)
    S0 = S0 * e_last + gl.amd.gfx1250.wmma(vgb, k_c.slice(0, 32, dim=1).load(B_OP), zero_q)
    S1 = S1 * e_last + gl.amd.gfx1250.wmma(vgb, k_c.slice(32, 32, dim=1).load(B_OP), zero_q)
    S2 = S2 * e_last + gl.amd.gfx1250.wmma(vgb, k_c.slice(64, 32, dim=1).load(B_OP), zero_q)
    S3 = S3 * e_last + gl.amd.gfx1250.wmma(vgb, k_c.slice(96, 32, dim=1).load(B_OP), zero_q)
    # o^T = (h q^T) exp(g) * scale + v_new^T A_qk^T * scale, with h before the update
    y = _state_mm(b0, b1, b2, b3, q_s.index(s), zero_t, B_OP) * e_g[None, :]
    vn = gl.convert_layout(v.to(gl.bfloat16), A_OP, assert_trivial=True)
    od = gl.amd.gfx1250.wmma(vn, a_s.index(s).permute([1, 0]).load(B_OP), zero_t)
    if FP_FUSION:
        # The Triton kernel's explicit fma (chunk_fwd_kernel_o's contraction).
        o = gl.fma(od, scale, y * scale)
    else:
        o = y * scale + od * scale
    # o^T goes through LDS so that the global stores run along V.
    o_s.store(o.to(o_s.dtype))
    ot = o_s.permute([1, 0]).load(A_OP)
    r = gl.arange(0, BT, gl.SliceLayout(1, A_OP))[:, None]
    c = gl.arange(0, BV, gl.SliceLayout(0, A_OP))[None, :]
    gl.amd.gfx1250.buffer_store(
        ot,
        o_p + (i * BT).to(gl.int64) * (H * V),
        r * (H * V) + c,
        mask=r < T_n - i * BT,
    )
    return S0, S1, S2, S3, g_n, gl_n


@gluon.jit
def chunk_gdn_h_o_gluon_kernel(
    q_ptr,
    k_ptr,
    u_ptr,
    w_ptr,
    g_ptr,
    a_ptr,
    o_ptr,
    h_ptr,
    state_ptr,
    state_idx_ptr,
    stride_state,
    cu_ptr,
    chunk_off_ptr,
    scale,
    flag_ptr,
    epoch,
    H: gl.constexpr,
    HG: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BV: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    NUM_STAGES: gl.constexpr,
    FP_FUSION: gl.constexpr,
    SAVE_H: gl.constexpr,
    INPLACE_UPDATE: gl.constexpr,
    WAIT_FLAGS: gl.constexpr = False,
):
    """One (sequence, value head, BV rows of V) per program. WAIT_FLAGS: before loading a
    chunk, wait until flag_ptr[chunk, head] == epoch (chunk numbered as in chunk_indices)."""
    gl.static_assert(BT == 64 and K == 128 and V == 128)
    gl.static_assert(BV % (16 * NUM_WARPS) == 0, "warps split the state rows")
    if NUM_WARPS == 1:
        warp_bases: gl.constexpr = []
    elif NUM_WARPS == 2:
        warp_bases: gl.constexpr = [[1, 0]]
    else:
        warp_bases: gl.constexpr = [[1, 0], [2, 0]]
    MMA: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3, transposed=True, warp_bases=warp_bases, instr_shape=[16, 16, 32]
    )
    A_OP: gl.constexpr = gl.DotOperandLayout(0, MMA, 8)
    B_OP: gl.constexpr = gl.DotOperandLayout(1, MMA, 8)
    # the chunk's gates, one per lane
    G1: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    NV: gl.constexpr = V // BV
    # TDM ops per warp and chunk
    STAGE_OPS: gl.constexpr = 2 if NUM_WARPS == 4 else (3 if NUM_WARPS == 2 else 5)
    P: gl.constexpr = NUM_STAGES - 1

    pid = gl.program_id(0)
    i_v = pid % NV
    i_h = (pid // NV) % H
    i_n = pid // (NV * H)
    i_hg = i_h // (H // HG)
    bos = gl.load(cu_ptr + i_n).to(gl.int32)
    T_n = gl.load(cu_ptr + i_n + 1).to(gl.int32) - bos
    nc = gl.cdiv(T_n, BT)

    # offsets of one [BV, 32] quarter of the program's state block
    rv = gl.arange(0, BV, gl.SliceLayout(1, MMA))
    ck = gl.arange(0, 32, gl.SliceLayout(0, MMA))
    s_off = rv[:, None] * K + ck[None, :]
    index = gl.load(state_idx_ptr + i_n).to(gl.int64)
    valid = index >= 0
    s_p = state_ptr + index * stride_state + (i_h * V + i_v * BV) * K
    S0 = gl.zeros([BV, 32], gl.float32, MMA)
    S1 = gl.zeros([BV, 32], gl.float32, MMA)
    S2 = gl.zeros([BV, 32], gl.float32, MMA)
    S3 = gl.zeros([BV, 32], gl.float32, MMA)
    if valid:
        S0 = S0 + gl.amd.gfx1250.buffer_load(s_p, s_off).to(gl.float32)
        S1 = S1 + gl.amd.gfx1250.buffer_load(s_p + 32, s_off).to(gl.float32)
        S2 = S2 + gl.amd.gfx1250.buffer_load(s_p + 64, s_off).to(gl.float32)
        S3 = S3 + gl.amd.gfx1250.buffer_load(s_p + 96, s_off).to(gl.float32)

    SL_K: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[K, 8]], [BT, K], [1, 0]
    )
    SL_V: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BV, 8]], [BT, BV], [1, 0]
    )
    SL_A: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BT, 8]], [BT, BT], [1, 0]
    )
    SL_O: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BT, 8]], [BV, BT], [1, 0]
    )
    w_s = gl.allocate_shared_memory(w_ptr.dtype.element_ty, [NUM_STAGES, BT, K], SL_K)
    q_s = gl.allocate_shared_memory(q_ptr.dtype.element_ty, [NUM_STAGES, BT, K], SL_K)
    k_s = gl.allocate_shared_memory(k_ptr.dtype.element_ty, [NUM_STAGES, BT, K], SL_K)
    u_s = gl.allocate_shared_memory(u_ptr.dtype.element_ty, [NUM_STAGES, BT, BV], SL_V)
    a_s = gl.allocate_shared_memory(a_ptr.dtype.element_ty, [NUM_STAGES, BT, BT], SL_A)
    o_s = gl.allocate_shared_memory(o_ptr.dtype.element_ty, [BV, BT], SL_O)

    # One descriptor per sequence: the clamp zero-fills the rows past T_n.
    tok = bos.to(gl.int64)
    dw = _tdm.make_tensor_descriptor(
        base=w_ptr + tok * (H * K) + i_h * K,
        shape=(T_n, K),
        strides=(H * K, 1),
        block_shape=(BT, K),
        layout=SL_K,
    )
    dq = _tdm.make_tensor_descriptor(
        base=q_ptr + tok * (HG * K) + i_hg * K,
        shape=(T_n, K),
        strides=(HG * K, 1),
        block_shape=(BT, K),
        layout=SL_K,
    )
    dk = _tdm.make_tensor_descriptor(
        base=k_ptr + tok * (HG * K) + i_hg * K,
        shape=(T_n, K),
        strides=(HG * K, 1),
        block_shape=(BT, K),
        layout=SL_K,
    )
    du = _tdm.make_tensor_descriptor(
        base=u_ptr + tok * (H * V) + i_h * V + i_v * BV,
        shape=(T_n, BV),
        strides=(H * V, 1),
        block_shape=(BT, BV),
        layout=SL_V,
    )
    da = _tdm.make_tensor_descriptor(
        base=a_ptr + tok * (H * BT) + i_h * BT,
        shape=(T_n, BT),
        strides=(H * BT, 1),
        block_shape=(BT, BT),
        layout=SL_A,
    )
    o_p = o_ptr + tok * (H * V) + i_h * V + i_v * BV
    if SAVE_H or WAIT_FLAGS:
        boh = gl.load(chunk_off_ptr + i_n).to(gl.int64)
    if SAVE_H:
        h_p = h_ptr + (boh * H + i_h) * (V * K) + i_v * BV * K
    else:
        h_p = h_ptr
    if WAIT_FLAGS:
        flag_p = flag_ptr + boh * H + i_h
    else:
        flag_p = flag_ptr
    g_p = g_ptr + tok * H + i_h
    rt = gl.arange(0, BT, G1)
    g_c = gl.load(g_p + rt.to(gl.int64) * H, mask=rt < T_n, other=0.0)
    gl_c = gl.load(
        g_p + gl.maximum(gl.minimum(BT, T_n) - 1, 0).to(gl.int64) * H,
        mask=T_n > 0,
        other=0.0,
    )

    for j in gl.static_range(P):
        if j < nc:
            _load_chunk(
                dw, dq, dk, du, da, w_s, q_s, k_s, u_s, a_s, j, flag_p, epoch, BT,
                NUM_STAGES, NUM_WARPS, H, WAIT_FLAGS, WAIT_FLAGS,
            )  # fmt: skip
    if WAIT_FLAGS:
        # The side kernel shares the CUs: let this latency-bound loop issue first.
        gl.inline_asm("s_setprio 3")
        # Each chunk's flag is read one step before its tiles are requested, by every lane
        # (no broadcast, no barrier; the load's wait lands at the check a step later). A
        # stale read can only show an older epoch, and then the volatile retry (which
        # drains every counter) reads it at system scope.
        f = gl.load(flag_p + P * H, mask=P < nc, other=epoch, cache_modifier=".cg")
        for i in range(nc - P):
            while f != epoch:
                f = gl.load(flag_p + (i + P) * H, volatile=True, cache_modifier=".cg")
            _load_chunk(
                dw, dq, dk, du, da, w_s, q_s, k_s, u_s, a_s, i + P, flag_p, epoch, BT,
                NUM_STAGES, NUM_WARPS, H, False, True,
            )  # fmt: skip
            f = gl.load(
                flag_p + (i + P + 1) * H,
                mask=i + P + 1 < nc,
                other=epoch,
                cache_modifier=".cg",
            )
            _tdm.async_wait(P * STAGE_OPS)
            S0, S1, S2, S3, g_c, gl_c = _step(
                S0, S1, S2, S3, g_c, gl_c, i, g_p, w_s, q_s, k_s, u_s, a_s, o_s, o_p,
                h_p, s_off, T_n, scale, H, K, V, BT, BV, NUM_STAGES, MMA, A_OP, B_OP, G1,
                FP_FUSION, SAVE_H,
            )  # fmt: skip
    else:
        for i in range(nc - P):
            _load_chunk(
                dw, dq, dk, du, da, w_s, q_s, k_s, u_s, a_s, i + P, flag_p, epoch, BT,
                NUM_STAGES, NUM_WARPS, H, False, False,
            )  # fmt: skip
            _tdm.async_wait(P * STAGE_OPS)
            S0, S1, S2, S3, g_c, gl_c = _step(
                S0, S1, S2, S3, g_c, gl_c, i, g_p, w_s, q_s, k_s, u_s, a_s, o_s, o_p,
                h_p, s_off, T_n, scale, H, K, V, BT, BV, NUM_STAGES, MMA, A_OP, B_OP, G1,
                FP_FUSION, SAVE_H,
            )  # fmt: skip
    for i in range(gl.maximum(nc - P, 0), nc):
        _tdm.async_wait(0)
        S0, S1, S2, S3, g_c, gl_c = _step(
            S0, S1, S2, S3, g_c, gl_c, i, g_p, w_s, q_s, k_s, u_s, a_s, o_s, o_p, h_p,
            s_off, T_n, scale, H, K, V, BT, BV, NUM_STAGES, MMA, A_OP, B_OP, G1,
            FP_FUSION, SAVE_H,
        )  # fmt: skip

    if INPLACE_UPDATE and valid:
        gl.amd.gfx1250.buffer_store(S0.to(state_ptr.dtype.element_ty), s_p, s_off)
        gl.amd.gfx1250.buffer_store(S1.to(state_ptr.dtype.element_ty), s_p + 32, s_off)
        gl.amd.gfx1250.buffer_store(S2.to(state_ptr.dtype.element_ty), s_p + 64, s_off)
        gl.amd.gfx1250.buffer_store(S3.to(state_ptr.dtype.element_ty), s_p + 96, s_off)


@gluon.jit
def chunk_gdn_w_u_qk_gluon_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    beta_ptr,
    w_ptr,
    u_ptr,
    a_ptr,
    g_ptr,
    aqk_ptr,
    cu_ptr,
    ci_ptr,
    stride_v,
    flag_ptr,
    epoch,
    NT,
    H: gl.constexpr,
    HG: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    SET_FLAGS: gl.constexpr,
    PERSISTENT: gl.constexpr = False,
):
    """recompute_w_u_fwd_kernel and chunk_gated_qk_kernel per (head, chunk) task: A, v, k and
    q tiles by TDM, v / k read as WMMA B operands and scaled in registers, warps split the
    output columns. Grid (H, NT), or with PERSISTENT a smaller 1-D grid looping over the NT * H
    tasks; either way heads vary fastest, so chunks complete in order.
    SET_FLAGS: after a task, flag_ptr[chunk * H + head] = epoch, for the h+o kernel."""
    gl.static_assert(BT == 64 and K == 128 and V == 128)
    if NUM_WARPS == 1:
        warp_bases: gl.constexpr = []
    elif NUM_WARPS == 2:
        warp_bases: gl.constexpr = [[0, 1]]
    elif NUM_WARPS == 4:
        warp_bases: gl.constexpr = [[0, 1], [0, 2]]
    else:
        warp_bases: gl.constexpr = [[0, 1], [0, 2], [0, 4]]
    MMA: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3, transposed=True, warp_bases=warp_bases, instr_shape=[16, 16, 32]
    )
    A_OP: gl.constexpr = gl.DotOperandLayout(0, MMA, 8)
    B_OP: gl.constexpr = gl.DotOperandLayout(1, MMA, 8)
    G1: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
    SL_A: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[BT, 8]], [BT, BT], [1, 0])
    SL_K: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[K, 8]], [BT, K], [1, 0])
    a_s = gl.allocate_shared_memory(a_ptr.dtype.element_ty, [BT, BT], SL_A)
    v_s = gl.allocate_shared_memory(v_ptr.dtype.element_ty, [BT, V], SL_K)
    k_s = gl.allocate_shared_memory(k_ptr.dtype.element_ty, [BT, K], SL_K)
    q_s = gl.allocate_shared_memory(q_ptr.dtype.element_ty, [BT, K], SL_K)
    if PERSISTENT:
        # Tasks (chunk, head), heads fastest, dealt round-robin: the grid stays small, so
        # the h+o programs launched next can become resident at once.
        for t in range(gl.program_id(0), NT * H, gl.num_programs(0)):
            _w_u_qk_task(
                q_ptr, k_ptr, v_ptr, beta_ptr, w_ptr, u_ptr, a_ptr, g_ptr, aqk_ptr, cu_ptr,
                ci_ptr, stride_v, flag_ptr, epoch, t % H, t // H, a_s, v_s, k_s, q_s,
                H, HG, K, V, BT, SET_FLAGS, MMA, A_OP, B_OP, G1, SL_A, SL_K,
            )  # fmt: skip
            # the next task's tiles overwrite a_s / v_s / k_s / q_s
            gl.barrier()
    else:
        _w_u_qk_task(
            q_ptr, k_ptr, v_ptr, beta_ptr, w_ptr, u_ptr, a_ptr, g_ptr, aqk_ptr, cu_ptr,
            ci_ptr, stride_v, flag_ptr, epoch, gl.program_id(0), gl.program_id(1), a_s,
            v_s, k_s, q_s, H, HG, K, V, BT, SET_FLAGS, MMA, A_OP, B_OP, G1, SL_A, SL_K,
        )  # fmt: skip


@gluon.jit
def _w_u_qk_task(
    q_ptr, k_ptr, v_ptr, beta_ptr, w_ptr, u_ptr, a_ptr, g_ptr, aqk_ptr, cu_ptr, ci_ptr,
    stride_v, flag_ptr, epoch, i_h, i_c, a_s, v_s, k_s, q_s,
    H: gl.constexpr, HG: gl.constexpr, K: gl.constexpr, V: gl.constexpr, BT: gl.constexpr,
    SET_FLAGS: gl.constexpr, MMA: gl.constexpr, A_OP: gl.constexpr, B_OP: gl.constexpr,
    G1: gl.constexpr, SL_A: gl.constexpr, SL_K: gl.constexpr,
):  # fmt: skip
    i_n = gl.load(ci_ptr + i_c * 2).to(gl.int32)
    i_t = gl.load(ci_ptr + i_c * 2 + 1).to(gl.int32)
    bos = gl.load(cu_ptr + i_n).to(gl.int32)
    T_n = gl.load(cu_ptr + i_n + 1).to(gl.int32) - bos
    # A captured prefill graph pads the chunk table past the sequence.
    if i_t * BT < T_n:
        tok = bos.to(gl.int64)
        t0 = i_t * BT
        i_hg = i_h // (H // HG)
        # One descriptor per sequence: the clamp zero-fills the rows past T_n.
        da = _tdm.make_tensor_descriptor(
            base=a_ptr + tok * (H * BT) + i_h * BT,
            shape=(T_n, BT),
            strides=(H * BT, 1),
            block_shape=(BT, BT),
            layout=SL_A,
        )
        dv = _tdm.make_tensor_descriptor(
            base=v_ptr + tok * stride_v + i_h * V,
            shape=(T_n, V),
            strides=(stride_v, 1),
            block_shape=(BT, V),
            layout=SL_K,
        )
        dk = _tdm.make_tensor_descriptor(
            base=k_ptr + tok * (HG * K) + i_hg * K,
            shape=(T_n, K),
            strides=(HG * K, 1),
            block_shape=(BT, K),
            layout=SL_K,
        )
        dq = _tdm.make_tensor_descriptor(
            base=q_ptr + tok * (HG * K) + i_hg * K,
            shape=(T_n, K),
            strides=(HG * K, 1),
            block_shape=(BT, K),
            layout=SL_K,
        )
        _tdm.async_load(
            _tdm.update_tensor_descriptor(da, add_offsets=[t0, 0], clamp_bounds=True), dest=a_s
        )
        _tdm.async_load(
            _tdm.update_tensor_descriptor(dv, add_offsets=[t0, 0], clamp_bounds=True), dest=v_s
        )
        _tdm.async_load(
            _tdm.update_tensor_descriptor(dk, add_offsets=[t0, 0], clamp_bounds=True), dest=k_s
        )
        _tdm.async_load(
            _tdm.update_tensor_descriptor(dq, add_offsets=[t0, 0], clamp_bounds=True), dest=q_s
        )

        # the chunk's beta / g, one per lane, 0 past the sequence (the stock masks)
        rt = t0 + gl.arange(0, BT, G1)
        m_t = rt < T_n
        p_r = (tok + rt) * H + i_h
        g_raw = gl.load(g_ptr + p_r, mask=m_t, other=0.0)
        ROW_B: gl.constexpr = gl.SliceLayout(1, B_OP)
        b_beta = gl.convert_layout(gl.load(beta_ptr + p_r, mask=m_t, other=0.0), ROW_B)
        b_g = gl.convert_layout(gl.exp(g_raw), ROW_B)

        _tdm.async_wait(0)
        a = a_s.load(A_OP)
        zero = gl.zeros([BT, V], gl.float32, MMA)
        # recompute_w_u: u = A (v * beta), w = A (k * beta * exp(g)), bf16 operands
        vb = (v_s.load(B_OP) * b_beta[:, None]).to(v_ptr.dtype.element_ty)
        u = gl.amd.gfx1250.wmma(a, vb, zero)
        kb = (k_s.load(B_OP) * b_beta[:, None] * b_g[:, None]).to(k_ptr.dtype.element_ty)
        w = gl.amd.gfx1250.wmma(a, kb, zero)
        r = gl.arange(0, BT, gl.SliceLayout(1, MMA))[:, None]
        c = gl.arange(0, V, gl.SliceLayout(0, MMA))[None, :]
        m = r < T_n - t0
        base = (tok + t0) * (H * V) + i_h * V
        # With SET_FLAGS the outputs are stored at device scope (.cg), complete once the
        # store counter drains, and read at device scope by the h+o kernel.
        if SET_FLAGS:
            CM: gl.constexpr = ".cg"
        else:
            CM: gl.constexpr = ""
        gl.amd.gfx1250.buffer_store(
            u.to(u_ptr.dtype.element_ty), u_ptr + base, r * (H * V) + c, mask=m, cache=CM
        )
        gl.amd.gfx1250.buffer_store(
            w.to(w_ptr.dtype.element_ty), w_ptr + base, r * (H * K) + c, mask=m, cache=CM
        )
        # chunk_gated_qk: causal q k^T * safe_exp(g_i - g_j), bf16
        s_qk = gl.amd.gfx1250.wmma(
            q_s.load(A_OP),
            k_s.permute([1, 0]).load(B_OP),
            gl.zeros([BT, BT], gl.float32, MMA),
        )
        g_r = gl.convert_layout(g_raw, gl.SliceLayout(1, MMA))
        g_c = gl.convert_layout(g_raw, gl.SliceLayout(0, MMA))
        d = g_r[:, None] - g_c[None, :]
        s_qk = s_qk * gl.exp(gl.where(d <= 0, d, float("-inf")))
        rj = gl.arange(0, BT, gl.SliceLayout(0, MMA))[None, :]
        s_qk = gl.where(r >= rj, s_qk, 0)
        gl.amd.gfx1250.buffer_store(
            s_qk.to(aqk_ptr.dtype.element_ty),
            aqk_ptr + (tok + t0) * (H * BT) + i_h * BT,
            r * (H * BT) + rj,
            mask=m,
            cache=CM,
        )
    if SET_FLAGS:
        # The barrier waits for every warp's store counter to drain: the device-scope stores
        # are then visible device-wide, and the flag store comes after them.
        gl.barrier()
        gl.atomic_store(flag_ptr + i_c * H + i_h, epoch, sem="relaxed", scope="gpu")


@gluon.jit
def gdn_gate_cumsum_gluon_kernel(
    a,
    b,
    A_log,
    dt_bias,
    g,
    beta,
    cu_ptr,
    ci_ptr,
    stride_a,
    stride_b,
    H: gl.constexpr,
    HP: gl.constexpr,
    BT: gl.constexpr,
    SOFTPLUS_BETA: gl.constexpr,
    THRESHOLD: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """gdn_gfx1250.gdn_gate_cumsum_kernel for one chunk and all heads: a [BT, HP] tile whose
    token axis is spread as the stock 1-D [BT] block at 8 warps (32 lanes x 2 warps), so
    each head's cumsum adds in the same order; the gating expressions are the stock ones."""
    gl.static_assert(BT == 64 and NUM_WARPS % 2 == 0)
    L: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [2, NUM_WARPS // 2], [0, 1])
    i_c = gl.program_id(0)
    i_n = gl.load(ci_ptr + i_c * 2).to(gl.int32)
    i_t = gl.load(ci_ptr + i_c * 2 + 1).to(gl.int32)
    bos = gl.load(cu_ptr + i_n).to(gl.int64)
    T_n = gl.load(cu_ptr + i_n + 1).to(gl.int64) - bos
    o_t = i_t * BT + gl.arange(0, BT, gl.SliceLayout(1, L))
    o_h = gl.arange(0, HP, gl.SliceLayout(0, L))
    m_t = o_t < T_n
    m_h = o_h < H
    m = m_t[:, None] & m_h[None, :]
    row = bos + o_t
    b_a = gl.load(a + row[:, None] * stride_a + o_h[None, :], mask=m, other=0.0)
    b_b = gl.load(b + row[:, None] * stride_b + o_h[None, :], mask=m, other=0.0)
    b_alog = gl.load(A_log + o_h, mask=m_h, other=0.0)
    b_dt = gl.load(dt_bias + o_h, mask=m_h, other=0.0)
    # _gdn_gating_values (tl.sigmoid is 1 / (1 + exp(-x)))
    x = b_a.to(gl.float32) + b_dt.to(gl.float32)[None, :]
    softplus_x = gl.where(
        SOFTPLUS_BETA * x <= THRESHOLD,
        (1 / SOFTPLUS_BETA) * gl.log(1 + gl.exp(SOFTPLUS_BETA * x)),
        x,
    )
    b_g = -gl.exp(b_alog.to(gl.float32))[None, :] * softplus_x
    b_beta = 1 / (1 + gl.exp(-b_b.to(gl.float32)))
    p_o = row[:, None] * H + o_h[None, :]
    gl.store(beta + p_o, b_beta.to(b.dtype.element_ty), mask=m)
    b_g = gl.where(m_t[:, None], b_g.to(g.dtype.element_ty), 0.0)
    gl.store(g + p_o, gl.cumsum(b_g, axis=0), mask=m)


def gdn_gate_cumsum_gluon(A_log, a, b, dt_bias, cu_seqlens, chunk_indices):
    """gdn_gfx1250.gdn_gate_cumsum with one program per chunk (all heads)."""
    T, H = a.shape
    g = torch.empty(1, T, H, dtype=torch.float32, device=a.device)
    beta = torch.empty(1, T, H, dtype=torch.float32, device=a.device)
    nw = 2
    gdn_gate_cumsum_gluon_kernel[(len(chunk_indices),)](
        a,
        b,
        A_log,
        dt_bias,
        g,
        beta,
        cu_seqlens,
        chunk_indices,
        a.stride(0),
        b.stride(0),
        H=H,
        HP=triton.next_power_of_2(H),
        BT=CHUNK_SIZE,
        SOFTPLUS_BETA=1.0,
        THRESHOLD=20.0,
        NUM_WARPS=nw,
        num_warps=nw,
    )
    return g, beta


def gluon_h_o_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    A_qk: torch.Tensor,
    initial_state: torch.Tensor,
    o: Optional[torch.Tensor],
) -> bool:
    """The layouts the kernel addresses: contiguous [1, T, heads, D] q / k / w / u / A_qk / o,
    fp32 [1, T, H] g, and states whose [H, V, K] slot is contiguous."""
    return (
        q.dtype == k.dtype == w.dtype == u.dtype == A_qk.dtype == torch.bfloat16
        and g.dtype == torch.float32
        and k.shape[-1] == 128
        and u.shape[-1] == 128
        and A_qk.shape[-1] == CHUNK_SIZE
        and all(t.is_contiguous() for t in (q, k, w, u, g, A_qk))
        and (o is None or (o.is_contiguous() and o.dtype == u.dtype))
        and initial_state.dim() == 4
        and initial_state.stride()[1:]
        == (initial_state.shape[2] * initial_state.shape[3], initial_state.shape[3], 1)
    )


def chunk_gated_delta_rule_fwd_h_o_gluon(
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
    o: Optional[torch.Tensor] = None,
    flags: Optional[torch.Tensor] = None,
    epoch: int = 0,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """chunk_gated_delta_rule_fwd_h_o without track_state, on the Gluon kernel. With
    `flags`, chunk t of head h is loaded once flags[t * H + h] == epoch."""
    _, T, Hg, K = k.shape
    H, V = u.shape[-2], u.shape[-1]
    N, NT = len(cu_seqlens) - 1, len(chunk_indices)
    h = k.new_empty(1, NT, H, V, K) if save_h else None
    if o is None:
        o = torch.empty_like(u)
    wait = flags is not None
    bv, num_warps, num_stages = _GLUON_H_O_WAIT_CONFIG if wait else _GLUON_H_O_CONFIG
    chunk_gdn_h_o_gluon_kernel[(N * H * (V // bv),)](
        q,
        k,
        u,
        w,
        g,
        A_qk,
        o,
        h if save_h else o,
        initial_state,
        initial_state_indices,
        initial_state.stride(0),
        cu_seqlens,
        (
            prepare_chunk_offsets(cu_seqlens, CHUNK_SIZE)
            if save_h or wait
            else cu_seqlens
        ),
        scale,
        flags if wait else cu_seqlens,
        epoch,
        H=H,
        HG=Hg,
        K=K,
        V=V,
        BT=CHUNK_SIZE,
        BV=bv,
        NUM_WARPS=num_warps,
        NUM_STAGES=num_stages,
        FP_FUSION=_fp_fusion_enabled(),
        SAVE_H=save_h,
        INPLACE_UPDATE=inplace_update,
        WAIT_FLAGS=wait,
        num_warps=num_warps,
    )
    return o, h


def gluon_w_u_qk_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
) -> bool:
    """Contiguous [1, T, Hg, 128] bf16 q / k, [1, T, H, 128] bf16 v with unit inner and
    128 head stride (token stride free), contiguous [1, T, H] g (fp32) and beta."""
    return (
        q.dtype == k.dtype == v.dtype == torch.bfloat16
        and g.dtype == torch.float32
        and beta.dtype in (torch.float32, torch.bfloat16)
        and k.shape[-1] == 128
        and v.shape[-1] == 128
        and q.is_contiguous()
        and k.is_contiguous()
        and g.is_contiguous()
        and beta.is_contiguous()
        and v.stride(-1) == 1
        and v.stride(-2) == v.shape[-1]
        and v.stride(1) % 8 == 0
    )


def recompute_w_u_qk_gluon(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    g: torch.Tensor,
    cu_seqlens: torch.LongTensor,
    chunk_indices: torch.LongTensor,
    w: torch.Tensor,
    u: torch.Tensor,
    A_qk: torch.Tensor,
    flags: Optional[torch.Tensor] = None,
    epoch: int = 0,
    persistent: Optional[bool] = None,
) -> None:
    """recompute_w_u_fwd + chunk_gated_qk into w / u / A_qk; with `flags`, sets
    flags[t * H + h] = epoch once chunk t of head h is written. `persistent` (default:
    with flags) runs _GLUON_W_U_QK_PER_CU programs per CU over all tasks."""
    H, NT = v.shape[-2], len(chunk_indices)
    if persistent is None:
        persistent = flags is not None
    if persistent:
        cus = torch.cuda.get_device_properties(v.device).multi_processor_count
        grid = (max(1, min(_GLUON_W_U_QK_PER_CU * cus, NT * H)),)
    else:
        grid = (H, NT)
    chunk_gdn_w_u_qk_gluon_kernel[grid](
        q,
        k,
        v,
        beta,
        w,
        u,
        A,
        g,
        A_qk,
        cu_seqlens,
        chunk_indices,
        v.stride(1),
        flags if flags is not None else cu_seqlens,
        epoch,
        NT,
        H=H,
        HG=k.shape[-2],
        K=k.shape[-1],
        V=v.shape[-1],
        BT=CHUNK_SIZE,
        NUM_WARPS=_GLUON_W_U_QK_WARPS,
        SET_FLAGS=flags is not None,
        PERSISTENT=persistent,
        num_warps=_GLUON_W_U_QK_WARPS,
    )
