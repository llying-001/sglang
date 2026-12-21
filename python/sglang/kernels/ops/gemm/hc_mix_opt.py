"""HC norm + low-rank mix (+ the previous combine) for up to 256 rows, without atomics.

On gfx1250 a kernel inside a CUDA graph costs about 1.3 us to launch plus about 1 us per
dependent round trip to memory, and an acq_rel atomic ticket shared by a few hundred
programs costs tens of us. ``hc_mix_twopass`` pays for a ticket per tile and for three
dependent round trips in its split-K tail. Here every kernel issues all of its loads at
once and no kernel uses atomics:

* down: grid (N block [+ one inject block], K split, row block). A split covers part of
  one branch, so the per-branch sum of squares of the raw residual is complete per split
  group and the RMSNorm folds in: the GEMM runs on ``h * (1 + w)`` and the reduction scales
  each split by its branch's ``rsqrt(mean(h^2) + eps)``. With a pending combine, the
  program first forms ``h + 2 sigmoid(g / HC) * y`` (the previous stage's write-back,
  BF16-rounded); the N block 0 programs store it.
* reduce (only above ``_CFG["UP_REDUCE_MAX_ROWS"]`` rows): sums the split partials once
  into ``t = SiLU(down / HC)`` (BF16), the per-branch rstd and the inject logits.
* up: grid (HS / BLOCK_J, row block): the up projection with the sigmoid gate and the
  branch mean on the normed residual. For few rows it reduces the down partials itself
  (the launch boundary is the grid-wide sync) and its program 0 finishes the inject logits.

Numerics follow ``hc_mix_twopass`` with ``norm_weight``: ``h * (1 + w)`` is rounded to
BF16 before the GEMM instead of ``h * rstd * (1 + w)``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

MAX_ROWS = 256


@triton.jit(do_not_specialize=["num_rows"])
def _hcx_down_kernel(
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
    K: tl.constexpr,
    HS: tl.constexpr,
    HC: tl.constexpr,
    R: tl.constexpr,
    NI: tl.constexpr,
    NB_DOWN: tl.constexpr,
    NP: tl.constexpr,
    SPB: tl.constexpr,
    PENDING: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    nb = tl.program_id(0)
    s = tl.program_id(1)
    mb = tl.program_id(2)
    KS: tl.constexpr = HS // SPB
    branch = s // SPB
    k_base = s * KS
    offs_n = tl.arange(0, BLOCK_N)
    if nb < NB_DOWN:
        n = nb * BLOCK_N + offs_n
        mask_n = n < R
        w_rows = w_down_ptr + n.to(tl.int64) * K
    else:
        n = offs_n
        mask_n = n < NI
        w_rows = w_inject_ptr + n.to(tl.int64) * K
    rows = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = rows < num_rows
    rows64 = rows.to(tl.int64)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    ss = tl.zeros((BLOCK_M,), dtype=tl.float32)
    if PENDING:
        gp = tl.load(gp_ptr + rows * HC + branch, mask=mask_m, other=0.0)
        gate = 2.0 * tl.sigmoid(gp * inv_hc)
    # Unrolled: every chunk's loads are issued before the first dot waits on one.
    for k0 in tl.static_range(0, KS, BLOCK_K):
        k = k_base + k0 + tl.arange(0, BLOCK_K)
        x = tl.load(
            h_ptr + rows64[:, None] * stride_h + k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        if PENDING:
            yv = tl.load(
                y_ptr + rows64[:, None] * stride_y + (k - branch * HS)[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            x = (x.to(tl.float32) + gate[:, None] * yv.to(tl.float32)).to(
                h_ptr.dtype.element_ty
            )
            if nb == 0:
                tl.store(
                    hout_ptr + rows64[:, None] * stride_hout + k[None, :],
                    x,
                    mask=mask_m[:, None],
                )
        xf = x.to(tl.float32)
        ss += tl.sum(xf * xf, axis=1)
        nw = tl.load(norm_w_ptr + k).to(tl.float32)
        xt = (xf * (1.0 + nw)[None, :]).to(h_ptr.dtype.element_ty)
        w = tl.load(w_rows[:, None] + k[None, :], mask=mask_n[:, None], other=0.0)
        acc = tl.dot(xt, tl.trans(w), acc)
    tl.store(
        part_ptr
        + (s * part_rows + rows64[:, None]) * NP
        + (nb * BLOCK_N + offs_n)[None, :],
        acc,
        mask=mask_m[:, None],
    )
    if nb == 0:
        tl.store(ss_ptr + s * part_rows + rows, ss, mask=mask_m)


@triton.jit
def _hcx_scales(
    ss_ptr,
    rows,
    mask_m,
    part_rows,
    eps,
    HS: tl.constexpr,
    HC: tl.constexpr,
    S: tl.constexpr,
    S_P2: tl.constexpr,
    SPB: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Per split and row the branch's rstd [S_P2, BLOCK_M], and per row and branch [BLOCK_M, HC]."""
    offs_s = tl.arange(0, S_P2)
    mask_s = offs_s < S
    s_branch = offs_s // SPB
    offs_c = tl.arange(0, HC)
    sq = tl.load(
        ss_ptr + offs_s[:, None] * part_rows + rows[None, :],
        mask=mask_s[:, None] & mask_m[None, :],
        other=0.0,
    )
    scale = tl.zeros((S_P2, BLOCK_M), dtype=tl.float32)
    rstd_c = tl.zeros((BLOCK_M, HC), dtype=tl.float32)
    for b in tl.static_range(HC):
        in_b = (s_branch == b) & mask_s
        rstd = tl.rsqrt(tl.sum(tl.where(in_b[:, None], sq, 0.0), axis=0) / HS + eps)
        scale = tl.where(in_b[:, None], rstd[None, :], scale)
        rstd_c = tl.where(offs_c[None, :] == b, rstd[:, None], rstd_c)
    return scale, rstd_c


@triton.jit
def _hcx_partial_t(
    part_ptr,
    scale,
    rows64,
    mask_m,
    part_rows,
    inv_hc,
    r0,
    S: tl.constexpr,
    S_P2: tl.constexpr,
    NP: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """SiLU(sum_s scale[s, m] * part[s, m, r0:r0 + BLOCK_R] / HC) in FP32, [BLOCK_M, BLOCK_R]."""
    offs_s = tl.arange(0, S_P2)
    r = r0 + tl.arange(0, BLOCK_R)
    p = tl.load(
        part_ptr
        + (offs_s[:, None, None] * part_rows + rows64[None, :, None]) * NP
        + r[None, None, :],
        mask=(offs_s < S)[:, None, None] & mask_m[None, :, None],
        other=0.0,
    )
    a = tl.sum(p * scale[:, :, None], axis=0) * inv_hc
    return a * tl.sigmoid(a)


@triton.jit
def _hcx_inject_logits(
    part_ptr,
    g_ptr,
    scale,
    rows,
    rows64,
    mask_m,
    part_rows,
    HC: tl.constexpr,
    S: tl.constexpr,
    S_P2: tl.constexpr,
    NP: tl.constexpr,
    G_COL: tl.constexpr,
):
    offs_s = tl.arange(0, S_P2)
    offs_c = tl.arange(0, HC)
    pg = tl.load(
        part_ptr
        + (offs_s[:, None, None] * part_rows + rows64[None, :, None]) * NP
        + G_COL
        + offs_c[None, None, :],
        mask=(offs_s < S)[:, None, None] & mask_m[None, :, None],
        other=0.0,
    )
    g = tl.sum(pg * scale[:, :, None], axis=0)
    tl.store(g_ptr + rows[:, None] * HC + offs_c[None, :], g, mask=mask_m[:, None])


@triton.jit(do_not_specialize=["num_rows"])
def _hcx_reduce_kernel(
    part_ptr,
    ss_ptr,
    t_ptr,
    rstd_ptr,
    g_ptr,
    num_rows,
    part_rows,
    inv_hc,
    eps,
    HS: tl.constexpr,
    HC: tl.constexpr,
    R: tl.constexpr,
    NI: tl.constexpr,
    S: tl.constexpr,
    S_P2: tl.constexpr,
    SPB: tl.constexpr,
    NP: tl.constexpr,
    G_COL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """grid (row block, R / BLOCK_R + 1): t chunks; the last column of programs writes the
    per-branch rstd and the inject logits."""
    mb = tl.program_id(0)
    rc = tl.program_id(1)
    rows = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = rows < num_rows
    rows64 = rows.to(tl.int64)
    scale, rstd_c = _hcx_scales(
        ss_ptr, rows, mask_m, part_rows, eps, HS, HC, S, S_P2, SPB, BLOCK_M
    )
    if rc * BLOCK_R < R:
        t = _hcx_partial_t(
            part_ptr, scale, rows64, mask_m, part_rows, inv_hc, rc * BLOCK_R, S, S_P2, NP, BLOCK_R
        )
        r = rc * BLOCK_R + tl.arange(0, BLOCK_R)
        tl.store(
            t_ptr + rows64[:, None] * R + r[None, :],
            t.to(t_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )
    else:
        offs_c = tl.arange(0, HC)
        tl.store(
            rstd_ptr + rows[:, None] * HC + offs_c[None, :], rstd_c, mask=mask_m[:, None]
        )
        if NI > 0:
            _hcx_inject_logits(
                part_ptr, g_ptr, scale, rows, rows64, mask_m, part_rows, HC, S, S_P2, NP, G_COL
            )


@triton.jit(do_not_specialize=["num_rows"])
def _hcx_up_kernel(
    part_ptr,
    ss_ptr,
    t_ptr,
    rstd_ptr,
    w_up_ptr,
    x_ptr,
    norm_w_ptr,
    out_ptr,
    g_ptr,
    num_rows,
    part_rows,
    stride_x,
    stride_out,
    inv_hc,
    eps,
    HS: tl.constexpr,
    HC: tl.constexpr,
    R: tl.constexpr,
    NI: tl.constexpr,
    S: tl.constexpr,
    S_P2: tl.constexpr,
    SPB: tl.constexpr,
    NP: tl.constexpr,
    G_COL: tl.constexpr,
    REDUCE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """out[m, j] = mean_c sigmoid(t[m] . w_up[c * HS + j]) * normed[m, c * HS + j]. With
    REDUCE, t, the rstd and the inject logits come from the down partials here."""
    pid = tl.program_id(0)
    mb = tl.program_id(1)
    j = pid * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_c = tl.arange(0, HC)
    gj = tl.reshape(offs_c[:, None] * HS + j[None, :], (HC * BLOCK_J,))
    rows = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = rows < num_rows
    rows64 = rows.to(tl.int64)
    if REDUCE:
        scale, rstd_c = _hcx_scales(
            ss_ptr, rows, mask_m, part_rows, eps, HS, HC, S, S_P2, SPB, BLOCK_M
        )
    else:
        rstd_c = tl.load(
            rstd_ptr + rows[:, None] * HC + offs_c[None, :], mask=mask_m[:, None], other=0.0
        )
    logits = tl.zeros((BLOCK_M, HC * BLOCK_J), dtype=tl.float32)
    for r0 in tl.static_range(0, R, BLOCK_R):
        r = r0 + tl.arange(0, BLOCK_R)
        if REDUCE:
            t = _hcx_partial_t(
                part_ptr, scale, rows64, mask_m, part_rows, inv_hc, r0, S, S_P2, NP, BLOCK_R
            ).to(w_up_ptr.dtype.element_ty)
        else:
            t = tl.load(
                t_ptr + rows64[:, None] * R + r[None, :], mask=mask_m[:, None], other=0.0
            )
        w = tl.load(w_up_ptr + gj[:, None].to(tl.int64) * R + r[None, :])
        logits = tl.dot(t, tl.trans(w), logits)
    nw = tl.load(norm_w_ptr + offs_c[:, None] * HS + j[None, :]).to(tl.float32)
    xx = tl.load(
        x_ptr
        + rows64[:, None, None] * stride_x
        + offs_c[None, :, None] * HS
        + j[None, None, :],
        mask=mask_m[:, None, None],
        other=0.0,
    ).to(tl.float32)
    xx = xx * rstd_c[:, :, None] * (1.0 + nw)[None, :, :]
    xx = xx.to(x_ptr.dtype.element_ty).to(tl.float32)
    gate = tl.sigmoid(tl.reshape(logits, (BLOCK_M, HC, BLOCK_J)))
    out = tl.sum(gate * xx, axis=1) * inv_hc
    tl.store(
        out_ptr + rows64[:, None] * stride_out + j[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None],
    )
    if REDUCE and NI > 0:
        if pid == 0:
            _hcx_inject_logits(
                part_ptr, g_ptr, scale, rows, rows64, mask_m, part_rows, HC, S, S_P2, NP, G_COL
            )


# Tuned on MI455 (gfx1250) at K=10240, R=320, HS=2560 with cold weights.
_CFG = dict(
    SPB=2,
    BLOCK_N=16,
    BLOCK_K=256,
    DOWN_BLOCK_M=16,
    DOWN_WARPS=8,
    UP_REDUCE_MAX_ROWS=16,
    RED_BLOCK_M=16,
    RED_BLOCK_R=64,
    RED_WARPS=4,
    BLOCK_J=16,
    BLOCK_R=64,
    UP_BLOCK_M=16,
    UP_WARPS=4,
)


def hc_mix_opt_supported(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    norm_weight: torch.Tensor,
    hc: int,
    hs: int,
    inject_weight: torch.Tensor | None = None,
) -> bool:
    k = hc * hs
    r = w_down.shape[0]
    c = _CFG
    ks = hs // c["SPB"]
    return (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.ndim == 2
        and 1 <= x.shape[0] <= MAX_ROWS
        and x.shape[1] == k
        and x.stride(-1) == 1
        and w_down.dtype == w_up.dtype == norm_weight.dtype == x.dtype
        and w_down.shape == (r, k)
        and w_up.shape == (k, r)
        and norm_weight.shape == (k,)
        and w_down.is_contiguous()
        and w_up.is_contiguous()
        and norm_weight.is_contiguous()
        and hc & (hc - 1) == 0
        and hs % c["SPB"] == 0
        and ks % c["BLOCK_K"] == 0
        and hs % c["BLOCK_J"] == 0
        and r % c["BLOCK_R"] == 0
        and r % c["RED_BLOCK_R"] == 0
        and (
            inject_weight is None
            or (
                inject_weight.shape == (hc, k)
                and inject_weight.dtype == x.dtype
                and inject_weight.is_contiguous()
                and hc <= c["BLOCK_N"]
            )
        )
    )


def hc_mix_opt(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    norm_weight: torch.Tensor,
    hc: int,
    hs: int,
    eps: float,
    inject_weight: torch.Tensor | None = None,
    pending: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    cfg: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Per-branch Gemma RMSNorm + HC mix of the residual x [M, HC * HS] -> (mixed [M, HS],
    inject logits ``normed @ inject_weight.T`` [M, HC] FP32, or None without
    ``inject_weight``).

    ``pending = (h, y, g)`` applies the previous stage's combine first: the residual is
    ``h + 2 sigmoid(g / HC) * y`` per branch (h [M, HC * HS], y [M, HS], g [M, HC] FP32),
    rounded to x's dtype and written into x, which is only written here.
    """
    c = _CFG if cfg is None else {**_CFG, **cfg}
    m, k = x.shape
    r = w_down.shape[0]
    ni = hc if inject_weight is not None else 0
    spb = c["SPB"]
    s = hc * spb
    s_p2 = triton.next_power_of_2(s)
    block_n = c["BLOCK_N"]
    nb_down = triton.cdiv(r, block_n)
    nb = nb_down + (1 if ni else 0)
    np_ = nb * block_n
    g_col = nb_down * block_n
    dev = x.device
    part = torch.empty((s, m, np_), dtype=torch.float32, device=dev)
    ss = torch.empty((s, m), dtype=torch.float32, device=dev)
    out = torch.empty((m, hs), dtype=x.dtype, device=dev)
    g = torch.empty((m, hc), dtype=torch.float32, device=dev) if ni else None
    if pending is not None:
        h, y, gp = pending
        assert h.shape == x.shape and y.shape == (m, hs) and gp.shape == (m, hc)
        assert h.stride(-1) == 1 and y.stride(-1) == 1 and gp.is_contiguous()
    else:
        h, y, gp = x, x, part
    down_bm = c["DOWN_BLOCK_M"]
    _hcx_down_kernel[(nb, s, triton.cdiv(m, down_bm))](
        h,
        y,
        gp,
        x,
        w_down,
        inject_weight if ni else w_down,
        norm_weight,
        part,
        ss,
        m,
        m,
        h.stride(0),
        y.stride(0),
        x.stride(0),
        1.0 / hc,
        K=k,
        HS=hs,
        HC=hc,
        R=r,
        NI=ni,
        NB_DOWN=nb_down,
        NP=np_,
        SPB=spb,
        PENDING=pending is not None,
        BLOCK_M=down_bm,
        BLOCK_N=block_n,
        BLOCK_K=c["BLOCK_K"],
        num_warps=c["DOWN_WARPS"],
    )
    reduce_in_up = m <= c["UP_REDUCE_MAX_ROWS"]
    if reduce_in_up:
        t = rstd = part
    else:
        t = torch.empty((m, r), dtype=x.dtype, device=dev)
        rstd = torch.empty((m, hc), dtype=torch.float32, device=dev)
        red_bm, red_br = c["RED_BLOCK_M"], c["RED_BLOCK_R"]
        _hcx_reduce_kernel[(triton.cdiv(m, red_bm), r // red_br + 1)](
            part,
            ss,
            t,
            rstd,
            g if ni else part,
            m,
            m,
            1.0 / hc,
            eps,
            HS=hs,
            HC=hc,
            R=r,
            NI=ni,
            S=s,
            S_P2=s_p2,
            SPB=spb,
            NP=np_,
            G_COL=g_col,
            BLOCK_M=red_bm,
            BLOCK_R=red_br,
            num_warps=c["RED_WARPS"],
        )
    up_bm = c["UP_BLOCK_M"]
    _hcx_up_kernel[(hs // c["BLOCK_J"], triton.cdiv(m, up_bm))](
        part,
        ss,
        t,
        rstd,
        w_up,
        x,
        norm_weight,
        out,
        g if ni else part,
        m,
        m,
        x.stride(0),
        out.stride(0),
        1.0 / hc,
        eps,
        HS=hs,
        HC=hc,
        R=r,
        NI=ni,
        S=s,
        S_P2=s_p2,
        SPB=spb,
        NP=np_,
        G_COL=g_col,
        REDUCE=reduce_in_up,
        BLOCK_M=up_bm,
        BLOCK_J=c["BLOCK_J"],
        BLOCK_R=c["BLOCK_R"],
        num_warps=c["UP_WARPS"],
    )
    return out, g
