"""HC norm + low-rank mix (+ the previous combine) for up to 256 rows, in two launches.

``hc_mix_twopass`` reduces its split-K partials with an atomic ticket per tile; on gfx1250
the release, the ticket and the reload of the partials cost about 3 us of its 6 us, and
past 16 rows every row block streams the weights again. Here neither kernel uses atomics:

* down: grid (N block [+ one inject block], K split). A split covers part of one branch,
  so the per-branch sum of squares of the raw residual is complete per split group and
  the RMSNorm folds in: the GEMM runs on ``h * (1 + w)`` and the reduction scales each
  split by its branch's ``rsqrt(mean(h^2) + eps)``. Every program loops over all row
  blocks, so each weight tile is read from HBM once per call for any row count. With a
  pending combine, the program first forms ``h + 2 sigmoid(g / HC) * y`` (the previous
  stage's write-back, BF16-rounded), and the N block 0 programs store it.
* up: grid (HS / BLOCK_J). It reduces the down partials itself (the launch boundary is
  the grid-wide sync), applies SiLU(. / HC), the up projection, the sigmoid gate and the
  branch mean on the normed residual; program 0 also finishes the inject logits.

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
    K_STAGES: tl.constexpr,
):
    nb = tl.program_id(0)
    s = tl.program_id(1)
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
    offs_m = tl.arange(0, BLOCK_M)
    for mb in range(0, tl.cdiv(num_rows, BLOCK_M)):
        rows = mb * BLOCK_M + offs_m
        mask_m = rows < num_rows
        rows64 = rows.to(tl.int64)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        ss = tl.zeros((BLOCK_M,), dtype=tl.float32)
        if PENDING:
            gp = tl.load(gp_ptr + rows * HC + branch, mask=mask_m, other=0.0)
            gate = 2.0 * tl.sigmoid(gp * inv_hc)
        for k0 in tl.range(0, KS, BLOCK_K, num_stages=K_STAGES):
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
def _hcx_up_chunk(
    part_ptr,
    w_up_ptr,
    logits,
    scale,
    offs_s,
    mask_s,
    rows64,
    mask_m,
    gj,
    part_rows,
    inv_hc,
    r0,
    R: tl.constexpr,
    NP: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """logits += SiLU(sum_s scale[s, m] * part[s, m, r0:r0 + BLOCK_R] / HC) @ w_up[gj, r]^T"""
    r = r0 + tl.arange(0, BLOCK_R)
    p = tl.load(
        part_ptr
        + (offs_s[:, None, None] * part_rows + rows64[None, :, None]) * NP
        + r[None, None, :],
        mask=mask_s[:, None, None] & mask_m[None, :, None],
        other=0.0,
    )
    a = tl.sum(p * scale[:, :, None], axis=0) * inv_hc
    t = (a * tl.sigmoid(a)).to(w_up_ptr.dtype.element_ty)
    w = tl.load(w_up_ptr + gj[:, None].to(tl.int64) * R + r[None, :])
    return tl.dot(t, tl.trans(w), logits)


@triton.jit(do_not_specialize=["num_rows"])
def _hcx_up_kernel(
    part_ptr,
    ss_ptr,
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
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    R_STAGES: tl.constexpr,
):
    """out[m, j] = mean_c sigmoid(t[m] . w_up[c * HS + j]) * normed[m, c * HS + j],
    t = SiLU(sum_s rstd[m, branch(s)] * part[s, m] / HC)."""
    pid = tl.program_id(0)
    j = pid * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_c = tl.arange(0, HC)
    gj = tl.reshape(offs_c[:, None] * HS + j[None, :], (HC * BLOCK_J,))
    nw = tl.load(norm_w_ptr + offs_c[:, None] * HS + j[None, :]).to(tl.float32)
    offs_s = tl.arange(0, S_P2)
    mask_s = offs_s < S
    s_branch = offs_s // SPB
    offs_m = tl.arange(0, BLOCK_M)
    for mb in range(0, tl.cdiv(num_rows, BLOCK_M)):
        rows = mb * BLOCK_M + offs_m
        mask_m = rows < num_rows
        rows64 = rows.to(tl.int64)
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
        logits = tl.zeros((BLOCK_M, HC * BLOCK_J), dtype=tl.float32)
        if R_STAGES == 0:
            for r0 in tl.static_range(0, R, BLOCK_R):
                logits = _hcx_up_chunk(
                    part_ptr, w_up_ptr, logits, scale, offs_s, mask_s, rows64, mask_m,
                    gj, part_rows, inv_hc, r0, R, NP, BLOCK_R,
                )
        else:
            for r0 in tl.range(0, R, BLOCK_R, num_stages=R_STAGES):
                logits = _hcx_up_chunk(
                    part_ptr, w_up_ptr, logits, scale, offs_s, mask_s, rows64, mask_m,
                    gj, part_rows, inv_hc, r0, R, NP, BLOCK_R,
                )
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
        if NI > 0:
            if pid == 0:
                pg = tl.load(
                    part_ptr
                    + (offs_s[:, None, None] * part_rows + rows64[None, :, None]) * NP
                    + G_COL
                    + offs_c[None, None, :],
                    mask=mask_s[:, None, None] & mask_m[None, :, None],
                    other=0.0,
                )
                g = tl.sum(pg * scale[:, :, None], axis=0)
                tl.store(
                    g_ptr + rows[:, None] * HC + offs_c[None, :],
                    g,
                    mask=mask_m[:, None],
                )


# Tuned on MI455 (gfx1250) at K=10240, R=320, HS=2560 with cold weights.
_CFG = dict(
    SPB=2,
    BLOCK_N=16,
    BLOCK_K=256,
    K_STAGES=2,
    DOWN_BLOCK_M=16,
    DOWN_WARPS=4,
    BLOCK_J=16,
    BLOCK_R=64,
    R_STAGES=0,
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
    block_n = c["BLOCK_N"]
    nb_down = triton.cdiv(r, block_n)
    nb = nb_down + (1 if ni else 0)
    np_ = nb * block_n
    dev = x.device
    part_rows = m
    part = torch.empty((s, part_rows, np_), dtype=torch.float32, device=dev)
    ss = torch.empty((s, part_rows), dtype=torch.float32, device=dev)
    out = torch.empty((m, hs), dtype=x.dtype, device=dev)
    g = torch.empty((m, hc), dtype=torch.float32, device=dev) if ni else None
    if pending is not None:
        h, y, gp = pending
        assert h.shape == x.shape and y.shape == (m, hs) and gp.shape == (m, hc)
        assert h.stride(-1) == 1 and y.stride(-1) == 1 and gp.is_contiguous()
    else:
        h, y, gp = x, x, part
    _hcx_down_kernel[(nb, s)](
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
        part_rows,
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
        BLOCK_M=c["DOWN_BLOCK_M"],
        BLOCK_N=block_n,
        BLOCK_K=c["BLOCK_K"],
        K_STAGES=c["K_STAGES"],
        num_warps=c["DOWN_WARPS"],
    )
    _hcx_up_kernel[(hs // c["BLOCK_J"],)](
        part,
        ss,
        w_up,
        x,
        norm_weight,
        out,
        g if ni else part,
        m,
        part_rows,
        x.stride(0),
        out.stride(0),
        1.0 / hc,
        eps,
        HS=hs,
        HC=hc,
        R=r,
        NI=ni,
        S=s,
        S_P2=triton.next_power_of_2(s),
        SPB=spb,
        NP=np_,
        G_COL=nb_down * block_n,
        BLOCK_M=c["UP_BLOCK_M"],
        BLOCK_J=c["BLOCK_J"],
        BLOCK_R=c["BLOCK_R"],
        R_STAGES=c["R_STAGES"],
        num_warps=c["UP_WARPS"],
    )
    return out, g
