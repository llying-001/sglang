"""GDN chunked prefill for gfx1250.

SGLANG_ROCM_GDN_PREFILL_FUSED_O: the Triton chain of chunk_gated_delta_rule with the
h recurrence and chunk_fwd_o merged into one kernel (fla/chunk_delta_h.py:
chunk_gated_delta_rule_fwd_kernel_h_o): the per-chunk states h and v_new stay on
chip, and h is written only when radix tracking reads it.

SGLANG_ROCM_GDN_PREFILL_FUSED_IO (with FUSED_O): q and k are l2-normalized and v is
read where the qkv split leaves them (no contiguous copies), the gates are computed
inside the chunk-local cumsum, and o is written into the caller's output buffer.

SGLANG_ROCM_GDN_PREFILL_GLUON_H_O (with FUSED_O): the h+o kernel is the Gluon one in
gdn_gfx1250_gluon.py (not with a track snapshot, which only batch-invariant mode asks for).

SGLANG_ROCM_GDN_PREFILL_OVERLAP (with GLUON_H_O): kkt_solve and then the Gluon
recompute_w_u + q k^T kernel run on a side stream; the h+o kernel starts after kkt_solve
and waits per chunk on the flags the side kernel publishes.

SGLANG_ROCM_GDN_PREFILL_GLUON_GATE (with FUSED_IO): the gates + cumsum kernel is the Gluon
one (one program per chunk for all heads) for batches of at least 128 chunks.

SGLANG_ROCM_GDN_PREFILL_FUSED_INTRA: kkt_solve, recompute_w_u and chunk_gated_qk run as one
kernel (fla/chunk_fwd.py: chunk_gated_delta_rule_fwd_intra_qk_kernel).

SGLANG_ROCM_GDN_PREFILL_QK_CU_SPLIT (with GLUON_H_O): chunk_gated_qk on a stream masked to
a quarter of the CUs and the Gluon h+o on a stream with the other CUs, concurrently; h+o
waits per chunk on the flags chunk_gated_qk sets (batches of at least 128 chunks whose
h+o grid fits its CUs).

SGLANG_ROCM_GDN_PREFILL_LAUNCH_CFG: recompute_w_u, chunk_gated_qk and (with FUSED_IO) the
q / k l2norm at the launch configs measured fastest on gfx1250 (bitwise-equal output).

SGLANG_ROCM_GDN_PREFILL_L2NORM_QK (with FUSED_IO; not with FUSED_INTRA, OVERLAP or
QK_CU_SPLIT, which compute the q k^T their own way): the q / k l2norm and chunk_gated_qk
run as one kernel right after the gates, writing the normalized q / k for kkt_solve,
recompute_w_u and h+o.

SGLANG_ROCM_GDN_PREFILL_FUSED_KKT_W_U (not with FUSED_INTRA): kkt_solve and recompute_w_u
run as one kernel (chunk_gated_delta_rule_fwd_intra_qk_kernel without the q k^T part), so
the A tensor is never written or re-read.

Decode and verify stay on the Triton kernels; batches the fused kernel does not
cover take the stock Triton extend.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h_o,
)
from sglang.kernels.ops.attention.fla.chunk_fwd import (
    chunk_gated_delta_rule_fwd_intra,
    chunk_gated_delta_rule_fwd_intra_qk,
    chunk_gated_delta_rule_fwd_kkt_solve_kernel,
    chunk_gated_delta_rule_fwd_kkt_w_u,
)
from sglang.kernels.ops.attention.fla.chunk_o import chunk_gated_qk
from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum
from sglang.kernels.ops.attention.fla.index import prepare_chunk_indices
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.attention.fla.op import safe_exp
from sglang.kernels.ops.attention.fla.utils import has_packed_slots
from sglang.kernels.ops.attention.linear.fused_gdn_gating import (
    _gdn_gating_values,
    fused_gdn_gating,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.utils import use_gfx115_kernels

CHUNK_SIZE = 64
_GLUON_GATE_MIN_CHUNKS = 128


@triton.jit(do_not_specialize=["T"])
def qk_l2norm_strided_kernel(
    q,
    k,
    q_out,
    k_out,
    stride_q,
    stride_k,
    eps,
    T,
    HG: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
):
    # l2norm_fwd_kernel over the [T * HG, D] rows of q (program_id(1) == 0) or k, read
    # with a token stride (head stride D, unit inner stride) and written contiguous.
    # Same block, warps and expressions, so the same reduction.
    i_t = tl.program_id(0).to(tl.int64)
    if tl.program_id(1) == 0:
        x, y, stride_x = q, q_out, stride_q
    else:
        x, y, stride_x = k, k_out, stride_k
    o_r = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, D)
    m_x = (o_r[:, None] < T * HG) & (o_d[None, :] < D)
    p_x = x + ((o_r // HG) * stride_x + (o_r % HG) * D)[:, None] + o_d[None, :]
    p_y = y + o_r[:, None] * D + o_d[None, :]
    b_x = tl.load(p_x, mask=m_x, other=0.0).to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=1)
    b_y = b_x / tl.sqrt(b_var + eps)[:, None]
    tl.store(p_y, b_y.to(p_y.dtype.element_ty), mask=m_x)


@triton.jit(do_not_specialize=["T"])
def gdn_gate_cumsum_kernel(
    a,
    b,
    A_log,
    dt_bias,
    g,
    beta,
    cu_seqlens,
    chunk_indices,
    stride_a,
    stride_b,
    H: tl.constexpr,
    BT: tl.constexpr,
    SOFTPLUS_BETA: tl.constexpr,
    THRESHOLD: tl.constexpr,
):
    # fused_gdn_gating's g and beta for one chunk and head, then
    # chunk_local_cumsum_scalar_kernel's cumsum of g (same block and warps).
    i_t, i_h = tl.program_id(0).to(tl.int64), tl.program_id(1)
    i_n, i_t = (
        tl.load(chunk_indices + i_t * 2).to(tl.int32),
        tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64),
    )
    bos, eos = (
        tl.load(cu_seqlens + i_n).to(tl.int32),
        tl.load(cu_seqlens + i_n + 1).to(tl.int32),
    )
    T = eos - bos
    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    b_a = tl.load(a + (bos + o_t) * stride_a + i_h, mask=m_t, other=0.0)
    b_b = tl.load(b + (bos + o_t) * stride_b + i_h, mask=m_t, other=0.0)
    b_g, b_beta = _gdn_gating_values(
        tl.load(A_log + i_h), b_a, b_b, tl.load(dt_bias + i_h), SOFTPLUS_BETA, THRESHOLD
    )
    p_o = bos * H + i_h + o_t * H
    tl.store(beta + p_o, b_beta.to(b.dtype.element_ty), mask=m_t)
    b_g = tl.where(m_t, b_g.to(g.dtype.element_ty), 0.0)
    tl.store(g + p_o, tl.cumsum(b_g, axis=0), mask=m_t)


def qk_l2norm_strided(q: torch.Tensor, k: torch.Tensor, eps: float = 1e-6):
    """l2norm_fwd(q), l2norm_fwd(k) for [1, T, HG, D] views with a token stride."""
    _, T, HG, D = q.shape
    q_out = q.new_empty(q.shape)
    k_out = k.new_empty(k.shape)
    if envs.SGLANG_ROCM_GDN_PREFILL_LAUNCH_CFG.get():
        BT, num_warps = 32, 4
    else:
        BT, num_warps = 16, 8
    qk_l2norm_strided_kernel[(triton.cdiv(T * HG, BT), 2)](
        q,
        k,
        q_out,
        k_out,
        q.stride(1),
        k.stride(1),
        eps,
        T,
        HG=HG,
        D=D,
        BT=BT,
        num_warps=num_warps,
        num_stages=3,
    )
    return q_out, k_out


@triton.jit(do_not_specialize=["T"])
def qk_l2norm_gated_qk_kernel(
    q,
    k,
    q_out,
    k_out,
    g,
    A,
    cu_seqlens,
    chunk_indices,
    stride_q,
    stride_k,
    eps,
    T,
    H: tl.constexpr,
    HG: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
):
    # qk_l2norm_strided_kernel for the rows of one chunk and key head (the same full-row
    # tiles and expressions, so the same reduction per row), then chunk_gated_qk_kernel on
    # the rounded results (the dot's operands are the values it would load).
    i_t, i_hg = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_n, i_t = (
        tl.load(chunk_indices + i_t * 2).to(tl.int32),
        tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64),
    )
    bos, eos = (
        tl.load(cu_seqlens + i_n).to(tl.int64),
        tl.load(cu_seqlens + i_n + 1).to(tl.int64),
    )
    T = eos - bos
    if i_t * BT >= T:
        return

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_k = tl.arange(0, K)
    o_i = tl.arange(0, BT)
    m_x = m_t[:, None] & (o_k[None, :] < K)
    p_y = ((bos + o_t) * HG + i_hg)[:, None] * K + o_k[None, :]
    b_xq = tl.load(
        q + (bos + o_t)[:, None] * stride_q + i_hg * K + o_k[None, :], mask=m_x, other=0.0
    )
    b_xk = tl.load(
        k + (bos + o_t)[:, None] * stride_k + i_hg * K + o_k[None, :], mask=m_x, other=0.0
    )
    b_x = b_xq.to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=1)
    b_q = (b_x / tl.sqrt(b_var + eps)[:, None]).to(q_out.dtype.element_ty)
    b_x = b_xk.to(tl.float32)
    b_var = tl.sum(b_x * b_x, axis=1)
    b_k = (b_x / tl.sqrt(b_var + eps)[:, None]).to(k_out.dtype.element_ty)
    tl.store(q_out + p_y, b_q, mask=m_x)
    tl.store(k_out + p_y, b_k, mask=m_x)

    b_A0 = tl.zeros([BT, BT], dtype=tl.float32)
    b_A0 += tl.dot(b_q, tl.trans(b_k))
    for j in tl.static_range(H // HG):
        i_h = i_hg * (H // HG) + j
        b_g = tl.load(g + bos * H + i_h + o_t * H, mask=m_t, other=0.0)
        b_A = b_A0 * safe_exp(b_g[:, None] - b_g[None, :])
        b_A = tl.where(o_i[:, None] >= o_i[None, :], b_A, 0)
        p_A = A + (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_i[None, :]
        tl.store(p_A, b_A.to(p_A.dtype.element_ty), mask=m_t[:, None])


def qk_l2norm_gated_qk(
    q, k, g, cu_seqlens, chunk_indices, eps: float = 1e-6, num_warps=16, num_stages=1
):
    """(l2norm_fwd(q), l2norm_fwd(k), chunk_gated_qk of those) for [1, T, HG, D] q / k views
    with a token stride and the chunk-local cumsum g [1, T, H]. 16 warps: the program is
    latency bound (gfx1250, 16000 tokens: 4 warps 85 us, 8 warps 78, 16 warps 74)."""
    _, T, HG, K = q.shape
    H = g.shape[-1]
    q_out = q.new_empty(q.shape)
    k_out = k.new_empty(k.shape)
    A = q.new_empty(1, T, H, CHUNK_SIZE)
    qk_l2norm_gated_qk_kernel[(len(chunk_indices), HG)](
        q,
        k,
        q_out,
        k_out,
        g,
        A,
        cu_seqlens,
        chunk_indices,
        q.stride(1),
        k.stride(1),
        eps,
        T,
        H=H,
        HG=HG,
        K=K,
        BT=CHUNK_SIZE,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return q_out, k_out, A


def gdn_gate_cumsum(A_log, a, b, dt_bias, cu_seqlens, chunk_indices):
    """(chunk_local_cumsum(g), beta) for (g, beta) = fused_gdn_gating(A_log, a, b, dt_bias)."""
    T, H = a.shape
    g = torch.empty(1, T, H, dtype=torch.float32, device=a.device)
    beta = torch.empty(1, T, H, dtype=torch.float32, device=a.device)
    gdn_gate_cumsum_kernel[(len(chunk_indices), H)](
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
        BT=CHUNK_SIZE,
        SOFTPLUS_BETA=1.0,
        THRESHOLD=20.0,
        num_warps=8,
        num_stages=3,
    )
    return g, beta


# device -> [side stream, int32 flags, last epoch, kkt-done event]
_overlap_state = {}


def _overlap_ok(q, k, v, g, beta, initial_state, cu_seqlens, o) -> bool:
    from sglang.srt.layers.attention.linear.kernels import gdn_gfx1250_gluon as glu

    if torch.cuda.is_current_stream_capturing():
        return False
    # The h+o programs spin on the flags, so they must leave every XCD compute units
    # for the side kernel: (round-robin) at most 3/4 of the CUs.
    bv = glu._GLUON_H_O_CONFIG[0]
    grid = (len(cu_seqlens) - 1) * v.shape[-2] * (v.shape[-1] // bv)
    cus = torch.cuda.get_device_properties(k.device).multi_processor_count
    if 4 * grid > 3 * cus:
        return False
    # w / u / A_qk are allocated contiguous; the rest of gluon_h_o_supported:
    s = initial_state
    return (
        glu.gluon_w_u_qk_supported(q, k, v, beta, g)
        and (o is None or (o.is_contiguous() and o.dtype == v.dtype))
        and s.dim() == 4
        and s.stride()[1:] == (s.shape[2] * s.shape[3], s.shape[3], 1)
    )


def _intra_h_o_overlapped(
    q, k, v, g, beta, initial_state, initial_state_indices, cu_seqlens, chunk_indices,
    inplace_update, save_h, o,
):  # fmt: skip
    """chunk_gated_delta_rule_fwd_intra + chunk_gated_qk + the Gluon h+o, with
    recompute_w_u + q k^T on a side stream overlapping h+o."""
    from sglang.srt.layers.attention.linear.kernels import gdn_gfx1250_gluon as glu

    B, T, Hg, K = k.shape
    H, V = v.shape[-2], v.shape[-1]
    NT = len(chunk_indices)
    dev = k.device
    st = _overlap_state.get(dev)
    if st is None:
        st = _overlap_state[dev] = [
            torch.cuda.Stream(dev),
            torch.zeros(0, dtype=torch.int32, device=dev),
            0,
            torch.cuda.Event(),
        ]
    side, flags, epoch, kkt_done = st
    # Earlier calls' kernels are ordered before this point (the final wait_stream), so
    # the flags can be replaced or reset here; a stale flag never equals the new epoch.
    if flags.numel() < NT * H or epoch >= 2**30:
        flags = st[1] = torch.zeros(
            max(NT * H, 2 * flags.numel()), dtype=torch.int32, device=dev
        )
        epoch = 0
    epoch = st[2] = epoch + 1

    A = torch.zeros(B, T, H, CHUNK_SIZE, device=dev, dtype=k.dtype)
    w = k.new_empty(B, T, H, K)
    u = v.new_empty(v.shape)
    A_qk = q.new_empty(1, T, H, CHUNK_SIZE)
    main = torch.cuda.current_stream(dev)
    side.wait_stream(main)
    with torch.cuda.stream(side):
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
            BT=CHUNK_SIZE,
            BC=16,
        )
        kkt_done.record(side)
        # Launched before h+o: on a shared hardware queue the spinning h+o then
        # cannot be ahead of it.
        glu.recompute_w_u_qk_gluon(
            q, k, v, beta, A, g, cu_seqlens, chunk_indices, w, u, A_qk, flags, epoch
        )
    main.wait_event(kkt_done)
    o, h = glu.chunk_gated_delta_rule_fwd_h_o_gluon(
        q=q,
        k=k,
        w=w,
        u=u,
        g=g,
        A_qk=A_qk,
        scale=K**-0.5,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        inplace_update=inplace_update,
        save_h=save_h,
        o=o,
        flags=flags,
        epoch=epoch,
    )
    main.wait_stream(side)
    return o, h


_CU_SPLIT_MIN_CHUNKS = 128
# device -> [h+o stream, q k^T stream, int32 flags, last epoch], or None when the
# CU-masked streams cannot be created
_cu_split_state = {}


def _cu_masked_stream(dev: torch.device, cus: range):
    import ctypes

    try:
        hip = ctypes.CDLL("libamdhip64.so")
    except OSError:
        return None
    words = (ctypes.c_uint32 * ((cus.stop + 31) // 32))()
    for c in cus:
        words[c // 32] |= 1 << (c % 32)
    stream = ctypes.c_void_p()
    with torch.cuda.device(dev):
        err = hip.hipExtStreamCreateWithCUMask(
            ctypes.byref(stream), ctypes.c_uint32(len(words)), words
        )
    return torch.cuda.ExternalStream(stream.value, device=dev) if err == 0 else None


def _qk_h_o_cu_split(
    q, k, w, u, g, initial_state, initial_state_indices, cu_seqlens, chunk_indices,
    inplace_update, save_h, o,
):  # fmt: skip
    """chunk_gated_qk on the last quarter of the CUs and the Gluon h+o on the others,
    concurrently, h+o waiting per chunk on the flags chunk_gated_qk sets; None if the
    batch does not qualify."""
    from sglang.srt.layers.attention.linear.kernels import gdn_gfx1250_gluon as glu

    NT = len(chunk_indices)
    if NT < _CU_SPLIT_MIN_CHUNKS or torch.cuda.is_current_stream_capturing():
        return None
    _, T, Hg, K = k.shape
    H, V = u.shape[-2], u.shape[-1]
    dev = k.device
    cus = torch.cuda.get_device_properties(dev).multi_processor_count
    qk_cus = cus // 4
    # More h+o programs than h+o CUs would run in waves on three quarters of the GPU.
    if (len(cu_seqlens) - 1) * H * (V // glu._GLUON_H_O_WAIT_CONFIG[0]) > cus - qk_cus:
        return None
    A_qk = q.new_empty(1, T, H, CHUNK_SIZE)
    if not glu.gluon_h_o_supported(q, k, w, u, g, A_qk, initial_state, o):
        return None
    if dev not in _cu_split_state:
        # Contiguous CU ranges: interleaved masks (every 4th CU) slowed h+o by 10-35%.
        streams = (
            _cu_masked_stream(dev, range(cus - qk_cus)),
            _cu_masked_stream(dev, range(cus - qk_cus, cus)),
        )
        _cu_split_state[dev] = (
            None
            if None in streams
            else [*streams, torch.zeros(0, dtype=torch.int32, device=dev), 0]
        )
    st = _cu_split_state[dev]
    if st is None:
        return None
    h_o_stream, qk_stream, flags, epoch = st
    # Earlier calls' kernels are ordered before this point (the final wait_streams), so
    # the flags can be replaced or reset here; a stale flag never equals the new epoch.
    if flags.numel() < NT * H or epoch >= 2**30:
        flags = st[2] = torch.zeros(
            max(NT * H, 2 * flags.numel()), dtype=torch.int32, device=dev
        )
        epoch = 0
    epoch = st[3] = epoch + 1
    main = torch.cuda.current_stream(dev)
    h_o_stream.wait_stream(main)
    qk_stream.wait_stream(main)
    with torch.cuda.stream(qk_stream):
        chunk_gated_qk(
            q, k, g, cu_seqlens, chunk_indices, CHUNK_SIZE, A=A_qk, flags=flags, epoch=epoch
        )  # fmt: skip
    with torch.cuda.stream(h_o_stream):
        o, h = glu.chunk_gated_delta_rule_fwd_h_o_gluon(
            q=q,
            k=k,
            w=w,
            u=u,
            g=g,
            A_qk=A_qk,
            scale=K**-0.5,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            inplace_update=inplace_update,
            save_h=save_h,
            o=o,
            flags=flags,
            epoch=epoch,
        )
    main.wait_stream(h_o_stream)
    main.wait_stream(qk_stream)
    return o, h


def chunk_gated_delta_rule_fused_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: Optional[torch.Tensor],
    beta: Optional[torch.Tensor],
    *,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    inplace_update: bool,
    save_h: bool,
    track_state: Optional[torch.Tensor],
    track_chunk_idx: Optional[torch.Tensor],
    gates: Optional[tuple] = None,
    o: Optional[torch.Tensor] = None,
):
    """chunk_gated_delta_rule(..., use_qk_l2norm_in_kernel=True) for varlen bf16
    inputs with K = V = 128; returns (o, h or None).

    With `gates` = (A_log, a, b, dt_bias) instead of g and beta, q / k / v may be
    views with a token stride (head stride 128, unit inner stride), the gates are
    computed with the cumsum, and `o` (contiguous [1, T, H, V]) receives the output.
    """
    if not has_packed_slots(initial_state):
        initial_state = initial_state.contiguous()
    chunk_indices = prepare_chunk_indices(cu_seqlens, CHUNK_SIZE)
    v_row_stride = None
    A_qk = None
    norm_in_qk = (
        gates is not None
        and envs.SGLANG_ROCM_GDN_PREFILL_L2NORM_QK.get()
        and not envs.SGLANG_ROCM_GDN_PREFILL_FUSED_INTRA.get()
        and not envs.SGLANG_ROCM_GDN_PREFILL_OVERLAP.get()
        and not envs.SGLANG_ROCM_GDN_PREFILL_QK_CU_SPLIT.get()
    )
    if gates is None:
        q, k, v, g, beta = (t.contiguous() for t in (q, k, v, g, beta))
        q = l2norm_fwd(q)
        k = l2norm_fwd(k)
        g = chunk_local_cumsum(
            g, chunk_size=CHUNK_SIZE, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
        )
    else:
        if not norm_in_qk:
            q, k = qk_l2norm_strided(q, k)
        # One Gluon program per chunk: short batches leave the GPU mostly idle (in-server
        # per layer: 2048 tokens 7.8 us vs 4.7 stock, 8192 8.0 vs 9.4, 16000 8.5 vs 33.9).
        if (
            envs.SGLANG_ROCM_GDN_PREFILL_GLUON_GATE.get()
            and len(chunk_indices) >= _GLUON_GATE_MIN_CHUNKS
        ):
            from sglang.srt.layers.attention.linear.kernels import gdn_gfx1250_gluon

            g, beta = gdn_gfx1250_gluon.gdn_gate_cumsum_gluon(
                *gates, cu_seqlens, chunk_indices
            )
        else:
            g, beta = gdn_gate_cumsum(*gates, cu_seqlens, chunk_indices)
        if norm_in_qk:
            q, k, A_qk = qk_l2norm_gated_qk(q, k, g, cu_seqlens, chunk_indices)
        v_row_stride = v.stride(1)
    if (
        track_state is None
        and envs.SGLANG_ROCM_GDN_PREFILL_GLUON_H_O.get()
        and envs.SGLANG_ROCM_GDN_PREFILL_OVERLAP.get()
        and _overlap_ok(q, k, v, g, beta, initial_state, cu_seqlens, o)
    ):
        return _intra_h_o_overlapped(
            q, k, v, g, beta, initial_state, initial_state_indices, cu_seqlens,
            chunk_indices, inplace_update, save_h, o,
        )  # fmt: skip
    if envs.SGLANG_ROCM_GDN_PREFILL_FUSED_INTRA.get():
        w, u, A_qk = chunk_gated_delta_rule_fwd_intra_qk(
            q, k, v, g, beta, cu_seqlens, chunk_indices, v_row_stride
        )
    elif envs.SGLANG_ROCM_GDN_PREFILL_FUSED_KKT_W_U.get():
        w, u = chunk_gated_delta_rule_fwd_kkt_w_u(
            k, v, g, beta, cu_seqlens, chunk_indices, v_row_stride
        )
        if A_qk is None:
            A_qk = chunk_gated_qk(q, k, g, cu_seqlens, chunk_indices, CHUNK_SIZE)
    else:
        w, u, A = chunk_gated_delta_rule_fwd_intra(
            k=k,
            v=v,
            g=g,
            beta=beta,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            v_row_stride=v_row_stride,
        )
        del A
        if (
            track_state is None
            and envs.SGLANG_ROCM_GDN_PREFILL_GLUON_H_O.get()
            and envs.SGLANG_ROCM_GDN_PREFILL_QK_CU_SPLIT.get()
        ):
            res = _qk_h_o_cu_split(
                q, k, w, u, g, initial_state, initial_state_indices, cu_seqlens,
                chunk_indices, inplace_update, save_h, o,
            )  # fmt: skip
            if res is not None:
                return res
        if A_qk is None:
            A_qk = chunk_gated_qk(q, k, g, cu_seqlens, chunk_indices, CHUNK_SIZE)
    if track_state is None and envs.SGLANG_ROCM_GDN_PREFILL_GLUON_H_O.get():
        from sglang.srt.layers.attention.linear.kernels import gdn_gfx1250_gluon

        if gdn_gfx1250_gluon.gluon_h_o_supported(q, k, w, u, g, A_qk, initial_state, o):
            return gdn_gfx1250_gluon.chunk_gated_delta_rule_fwd_h_o_gluon(
                q=q,
                k=k,
                w=w,
                u=u,
                g=g,
                A_qk=A_qk,
                scale=k.shape[-1] ** -0.5,
                initial_state=initial_state,
                initial_state_indices=initial_state_indices,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                inplace_update=inplace_update,
                save_h=save_h,
                o=o,
            )
    o, h = chunk_gated_delta_rule_fwd_h_o(
        q=q,
        k=k,
        w=w,
        u=u,
        g=g,
        A_qk=A_qk,
        scale=k.shape[-1] ** -0.5,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        inplace_update=inplace_update,
        save_h=save_h,
        track_state=track_state,
        track_chunk_idx=track_chunk_idx,
        o=o,
    )
    return o, h


def _token_strided(x: torch.Tensor) -> bool:
    # [1, T, heads, 128] with unit inner stride and head stride 128.
    return x.stride(-1) == 1 and x.stride(-2) == x.shape[-1]


class Gfx1250GDNKernel(TritonGDNKernel):
    """TritonGDNKernel whose extend runs chunk_gated_delta_rule_fused_o."""

    @property
    def defers_prefill_gates(self) -> bool:
        return envs.SGLANG_ROCM_GDN_PREFILL_FUSED_IO.get()

    def _fused_supported(self, q, k, v, ssm_states, query_start_loc, kwargs) -> bool:
        return (
            query_start_loc is not None
            and q.dim() == 4
            and q.shape[0] == 1
            # chunk_fwd_o shrinks its chunk below 64 tokens.
            and q.shape[1] >= CHUNK_SIZE
            and q.shape[-1] == 128
            and v.shape[-1] == 128
            and v.shape[-2] % q.shape[-2] == 0
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and ssm_states.dim() == 4
            and kwargs.get("out") is None
            and kwargs.get("output_indices") is None
            and kwargs.get("chunk_indices") is None
            and not is_batch_invariant_mode_enabled()
        )

    def _io_gates(self, q, k, v, kwargs) -> Optional[tuple]:
        a, b = kwargs.get("a"), kwargs.get("b")
        A_log, dt_bias = kwargs.get("A_log"), kwargs.get("dt_bias")
        if any(t is None for t in (a, b, A_log, dt_bias)):
            return None
        if not (
            a.dim() == 2
            and a.shape == b.shape == (q.shape[1], v.shape[-2])
            and a.stride(1) == 1
            and b.stride(1) == 1
            and all(_token_strided(t) for t in (q, k, v))
        ):
            return None
        return A_log, a, b, dt_bias

    def _io_output(self, v, kwargs) -> Optional[torch.Tensor]:
        out = kwargs.get("output")
        if (
            out is not None
            and out.dtype == v.dtype
            and out.shape == v.shape
            and out[0].is_contiguous()
        ):
            return out
        return None

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: Optional[torch.Tensor],
        beta: Optional[torch.Tensor],
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        inplace_update: bool = True,
        use_qk_l2norm_in_kernel: bool = True,
        **kwargs,
    ) -> tuple:
        fused = use_qk_l2norm_in_kernel and self._fused_supported(
            q, k, v, ssm_states, query_start_loc, kwargs
        )
        gates = o = None
        if g is None:
            gates = self._io_gates(q, k, v, kwargs) if fused else None
            if gates is None:
                g, beta = fused_gdn_gating(
                    kwargs["A_log"], kwargs["a"], kwargs["b"], kwargs["dt_bias"]
                )
            else:
                o = self._io_output(v, kwargs)
        if not fused:
            return super().extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                inplace_update=inplace_update,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                **kwargs,
            )
        o, h = chunk_gated_delta_rule_fused_o(
            q,
            k,
            v,
            g,
            beta,
            initial_state=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            inplace_update=inplace_update,
            save_h=bool(kwargs.get("needs_track_state", False)),
            track_state=kwargs.get("track_state"),
            track_chunk_idx=kwargs.get("track_chunk_idx"),
            gates=gates,
            o=o,
        )
        return o, None, h
