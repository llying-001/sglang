"""HC norm + low-rank mix (+ the previous combine) for up to 256 rows, without atomics.

On gfx1250 a kernel inside a CUDA graph costs about 1.3 us to launch plus about 1 us per
dependent round trip to memory, and an acq_rel atomic ticket shared by a few hundred
programs costs tens of us. ``hc_mix_twopass`` pays for a ticket per tile and for three
dependent round trips in its split-K tail. Here no kernel uses atomics, and every kernel
issues all of its loads before it computes anything: the compiler waits on a load at its
first use, and a dot stages its operands through LDS behind a barrier, so loads written
next to their use (or in a K loop) become a chain of round trips.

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

import json
import os

import torch
import triton
import triton.language as tl

# Up to here the split-K down kernel beats the old path (47 vs 60 us per stage at 350 rows);
# from 512 rows on the old path's BLAS GEMMs win (52 vs 61 us).
MAX_ROWS = 384
# Up to here the combine is deferred into the next stage's mix (with COMBINE_NORM). With the
# block output in registers (G_Y_REG_MIN_ROWS) the 32-wide deferred down kernel takes 127 KB of
# LDS, two programs per WGP; that beats the separate inject kernel by 0.8-1.0 us per stage at
# 49-96 rows and ties at 128 (r32, r33).
DEFER_MAX_ROWS = 128


def _split_pow2(n: int) -> tuple[int, int]:
    """n = a + b with a the largest power of two <= n; b must be 0 or a power of two."""
    a = 1 << (n.bit_length() - 1)
    b = n - a
    if b & (b - 1):
        raise ValueError(f"{n} is not a sum of two powers of two")
    return a, b


@triton.jit
def _hcx_down_chunk(
    acc,
    ss,
    x,
    yv,
    gate,
    nw,
    w,
    hout_ptr,
    rows64,
    mask_m,
    k,
    stride_hout,
    nb,
    PENDING: tl.constexpr,
):
    if PENDING:
        x = (x.to(tl.float32) + gate[:, None] * yv.to(tl.float32)).to(
            hout_ptr.dtype.element_ty
        )
        if nb == 0:
            tl.store(
                hout_ptr + rows64[:, None] * stride_hout + k[None, :],
                x,
                mask=mask_m[:, None],
            )
    xf = x.to(tl.float32)
    ss += tl.sum(xf * xf, axis=1)
    xt = (xf * (1.0 + nw.to(tl.float32))[None, :]).to(hout_ptr.dtype.element_ty)
    return tl.dot(xt, tl.trans(w), acc), ss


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
    KA: tl.constexpr,
    KB: tl.constexpr,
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

    # Every load first, the cold weights before the L2-resident activations.
    ka = k_base + tl.arange(0, KA)
    wa = tl.load(w_rows[:, None] + ka[None, :], mask=mask_n[:, None], other=0.0)
    if KB > 0:
        kb = k_base + KA + tl.arange(0, KB)
        wb = tl.load(w_rows[:, None] + kb[None, :], mask=mask_n[:, None], other=0.0)
    xa = tl.load(
        h_ptr + rows64[:, None] * stride_h + ka[None, :], mask=mask_m[:, None], other=0.0
    )
    nwa = tl.load(norm_w_ptr + ka)
    if KB > 0:
        xb = tl.load(
            h_ptr + rows64[:, None] * stride_h + kb[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        nwb = tl.load(norm_w_ptr + kb)
    if PENDING:
        gp = tl.load(gp_ptr + rows * HC + branch, mask=mask_m, other=0.0)
        ya = tl.load(
            y_ptr + rows64[:, None] * stride_y + (ka - branch * HS)[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        if KB > 0:
            yb = tl.load(
                y_ptr + rows64[:, None] * stride_y + (kb - branch * HS)[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
        gate = 2.0 * tl.sigmoid(gp * inv_hc)
    else:
        ya = xa
        if KB > 0:
            yb = xb
        gate = tl.zeros((BLOCK_M,), dtype=tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    ss = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc, ss = _hcx_down_chunk(
        acc, ss, xa, ya, gate, nwa, wa, hout_ptr, rows64, mask_m, ka, stride_hout, nb, PENDING
    )
    if KB > 0:
        acc, ss = _hcx_down_chunk(
            acc, ss, xb, yb, gate, nwb, wb, hout_ptr, rows64, mask_m, kb, stride_hout, nb, PENDING
        )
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
    sq,
    HS: tl.constexpr,
    HC: tl.constexpr,
    S: tl.constexpr,
    S_P2: tl.constexpr,
    SPB: tl.constexpr,
    BLOCK_M: tl.constexpr,
    eps,
):
    """From the per-split sums of squares [S_P2, BLOCK_M]: the branch's rstd per split and
    row [S_P2, BLOCK_M], and per row and branch [BLOCK_M, HC]."""
    offs_s = tl.arange(0, S_P2)
    mask_s = offs_s < S
    s_branch = offs_s // SPB
    offs_c = tl.arange(0, HC)
    scale = tl.zeros((S_P2, BLOCK_M), dtype=tl.float32)
    rstd_c = tl.zeros((BLOCK_M, HC), dtype=tl.float32)
    for b in tl.static_range(HC):
        in_b = (s_branch == b) & mask_s
        rstd = tl.rsqrt(tl.sum(tl.where(in_b[:, None], sq, 0.0), axis=0) / HS + eps)
        scale = tl.where(in_b[:, None], rstd[None, :], scale)
        rstd_c = tl.where(offs_c[None, :] == b, rstd[:, None], rstd_c)
    return scale, rstd_c


@triton.jit
def _hcx_load_sq(ss_ptr, rows, mask_m, part_rows, S: tl.constexpr, S_P2: tl.constexpr):
    offs_s = tl.arange(0, S_P2)
    return tl.load(
        ss_ptr + offs_s[:, None] * part_rows + rows[None, :],
        mask=(offs_s < S)[:, None] & mask_m[None, :],
        other=0.0,
    )


@triton.jit
def _hcx_load_part(
    part_ptr,
    rows64,
    mask_m,
    part_rows,
    col0,
    S: tl.constexpr,
    S_P2: tl.constexpr,
    NP: tl.constexpr,
    WIDTH: tl.constexpr,
):
    """part[s, m, col0:col0 + WIDTH] for all splits, [S_P2, BLOCK_M, WIDTH]."""
    offs_s = tl.arange(0, S_P2)
    c = col0 + tl.arange(0, WIDTH)
    return tl.load(
        part_ptr + (offs_s[:, None, None] * part_rows + rows64[None, :, None]) * NP + c[None, None, :],
        mask=(offs_s < S)[:, None, None] & mask_m[None, :, None],
        other=0.0,
    )


@triton.jit
def _hcx_t(p, scale, inv_hc):
    """SiLU(sum_s scale[s, m] * p[s, m, :] / HC), FP32."""
    a = tl.sum(p * scale[:, :, None], axis=0) * inv_hc
    return a * tl.sigmoid(a)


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
    offs_c = tl.arange(0, HC)
    sq = _hcx_load_sq(ss_ptr, rows, mask_m, part_rows, S, S_P2)
    if rc * BLOCK_R < R:
        p = _hcx_load_part(part_ptr, rows64, mask_m, part_rows, rc * BLOCK_R, S, S_P2, NP, BLOCK_R)
        scale, rstd_c = _hcx_scales(sq, HS, HC, S, S_P2, SPB, BLOCK_M, eps)
        t = _hcx_t(p, scale, inv_hc)
        r = rc * BLOCK_R + tl.arange(0, BLOCK_R)
        tl.store(
            t_ptr + rows64[:, None] * R + r[None, :],
            t.to(t_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )
    else:
        if NI > 0:
            pg = _hcx_load_part(part_ptr, rows64, mask_m, part_rows, G_COL, S, S_P2, NP, HC)
        scale, rstd_c = _hcx_scales(sq, HS, HC, S, S_P2, SPB, BLOCK_M, eps)
        tl.store(
            rstd_ptr + rows[:, None] * HC + offs_c[None, :], rstd_c, mask=mask_m[:, None]
        )
        if NI > 0:
            g = tl.sum(pg * scale[:, :, None], axis=0)
            tl.store(
                g_ptr + rows[:, None] * HC + offs_c[None, :], g, mask=mask_m[:, None]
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
    RA: tl.constexpr,
    RB: tl.constexpr,
):
    """out[m, j] = mean_c sigmoid(t[m] . w_up[c * HS + j]) * normed[m, c * HS + j]. With
    REDUCE, t, the rstd and the inject logits come from the down partials here."""
    pid = tl.program_id(0)
    mb = tl.program_id(1)
    j = pid * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_c = tl.arange(0, HC)
    gj = tl.reshape(offs_c[:, None] * HS + j[None, :], (HC * BLOCK_J,)).to(tl.int64)
    rows = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = rows < num_rows
    rows64 = rows.to(tl.int64)

    # Every load first, the cold weights before the L2-resident activations.
    ra = tl.arange(0, RA)
    wa = tl.load(w_up_ptr + gj[:, None] * R + ra[None, :])
    if RB > 0:
        rb = RA + tl.arange(0, RB)
        wb = tl.load(w_up_ptr + gj[:, None] * R + rb[None, :])
    nw = tl.load(norm_w_ptr + offs_c[:, None] * HS + j[None, :])
    xx = tl.load(
        x_ptr
        + rows64[:, None, None] * stride_x
        + offs_c[None, :, None] * HS
        + j[None, None, :],
        mask=mask_m[:, None, None],
        other=0.0,
    )
    if REDUCE:
        sq = _hcx_load_sq(ss_ptr, rows, mask_m, part_rows, S, S_P2)
        pa = _hcx_load_part(part_ptr, rows64, mask_m, part_rows, 0, S, S_P2, NP, RA)
        if RB > 0:
            pb = _hcx_load_part(part_ptr, rows64, mask_m, part_rows, RA, S, S_P2, NP, RB)
        if NI > 0:
            pg = _hcx_load_part(part_ptr, rows64, mask_m, part_rows, G_COL, S, S_P2, NP, HC)
        scale, rstd_c = _hcx_scales(sq, HS, HC, S, S_P2, SPB, BLOCK_M, eps)
        ta = _hcx_t(pa, scale, inv_hc).to(w_up_ptr.dtype.element_ty)
        if RB > 0:
            tb = _hcx_t(pb, scale, inv_hc).to(w_up_ptr.dtype.element_ty)
    else:
        ta = tl.load(t_ptr + rows64[:, None] * R + ra[None, :], mask=mask_m[:, None], other=0.0)
        if RB > 0:
            tb = tl.load(
                t_ptr + rows64[:, None] * R + rb[None, :], mask=mask_m[:, None], other=0.0
            )
        rstd_c = tl.load(
            rstd_ptr + rows[:, None] * HC + offs_c[None, :], mask=mask_m[:, None], other=0.0
        )

    logits = tl.dot(ta, tl.trans(wa))
    if RB > 0:
        logits = tl.dot(tb, tl.trans(wb), logits)
    xn = xx.to(tl.float32) * rstd_c[:, :, None] * (1.0 + nw.to(tl.float32))[None, :, :]
    xn = xn.to(x_ptr.dtype.element_ty).to(tl.float32)
    gate = tl.sigmoid(tl.reshape(logits, (BLOCK_M, HC, BLOCK_J)))
    out = tl.sum(gate * xn, axis=1) * inv_hc
    tl.store(
        out_ptr + rows64[:, None] * stride_out + j[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None],
    )
    if REDUCE and NI > 0:
        if pid == 0:
            g = tl.sum(pg * scale[:, :, None], axis=0)
            tl.store(
                g_ptr + rows[:, None] * HC + offs_c[None, :], g, mask=mask_m[:, None]
            )


# Tuned on MI455 (gfx1250) at K=10240, R=320, HS=2560 with cold weights.
_CFG = dict(
    DOWN_IMPL="gluon",
    UP_IMPL="gluon",
    RC=64,
    G_UP_WARPS=4,
    BK=256,
    G_DOWN_WARPS=4,
    SPB=2,
    BLOCK_N=16,
    # 32-wide N blocks halve the N blocks' re-reads of the residual tile (and the block output
    # with the deferred combine); they lose at 1-3 rows. At 33-48 rows with the deferred combine
    # they need G_Y_REG_MIN_ROWS (171 -> 129 KB of LDS per program, one wave).
    BLOCK_N_WIDE=32,
    WIDE_ROWS=((4, MAX_ROWS),),
    DOWN_BLOCK_M=16,
    DOWN_WARPS=8,
    # Gluon kernel switches (r29/r30: each on is faster): the weights' TDM copies last with a
    # wait for the activations first; the full row tile as one [chunk, row, column] tile (no
    # barrier per chunk); from G_Y_REG_MIN_ROWS rows the block output in registers instead of
    # LDS; the inject weights by a branch instead of two predicated copies; the norm weight by
    # plain loads; the up kernel's partials in two copies instead of R / RC.
    G_SPLIT_WAIT=True,
    G_BATCH=True,
    G_Y_REG_MIN_ROWS=33,
    G_INJ_BRANCH=True,
    G_NW_REG=True,
    G_P2=True,
    UP_REDUCE_MAX_ROWS=8,
    # 8 x 64 blocks: 2.4-2.8 us vs 3.0-3.2 at 16 x 64 (r28, r30).
    RED_BLOCK_M=8,
    RED_BLOCK_R=64,
    RED_WARPS=4,
    BLOCK_J=16,
    UP_BLOCK_M=16,
    # Above LARGE_ROWS the up kernel takes 32-row blocks (fewer programs re-reading w_up):
    # -0.3 to -0.6 us per stage at 49-64 rows, neutral at 33-48 (r33).
    UP_BLOCK_M_LARGE=32,
    LARGE_ROWS=48,
    UP_WARPS=4,
)


# A/B overrides of _CFG, e.g. SGLANG_QWEN38_OPT_HC_MIX_CFG='{"UP_IMPL": "gluon"}'.
_CFG.update(json.loads(os.environ.get("SGLANG_QWEN38_OPT_HC_MIX_CFG", "{}")))


def _shape_ok(hs: int, r: int, c: dict) -> bool:
    try:
        _split_pow2(hs // c["SPB"])
        _split_pow2(r)
    except ValueError:
        return False
    return (
        hs % c["SPB"] == 0
        and (hs // c["SPB"]) % c["BK"] == 0
        and hs % c["BLOCK_J"] == 0
        and r % c["RED_BLOCK_R"] == 0
        and r % c["RC"] == 0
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
        and _shape_ok(hs, r, _CFG)
        and (
            inject_weight is None
            or (
                inject_weight.shape == (hc, k)
                and inject_weight.dtype == x.dtype
                and inject_weight.is_contiguous()
                and hc <= min(_CFG["BLOCK_N"], _CFG["BLOCK_N_WIDE"])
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
    ka, kb = _split_pow2(hs // spb)
    ra, rb = _split_pow2(r)
    wide = any(lo <= m <= hi for lo, hi in c["WIDE_ROWS"])
    block_n = c["BLOCK_N_WIDE"] if wide else c["BLOCK_N"]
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
    down_grid = (nb, s, triton.cdiv(m, down_bm))
    if c["DOWN_IMPL"] == "gluon":
        from sglang.kernels.ops.gemm.hc_mix_gluon import launch_down

        # N block i stores chunk i of the combined residual.
        assert pending is None or nb >= hs // spb // c["BK"]

        launch_down(
            down_grid, h, y, gp, x, w_down, inject_weight if ni else w_down, norm_weight, part, ss, m, 1.0 / hc,
            k=k, hs=hs, hc=hc, r=r, ni=ni, nb_down=nb_down, np_=np_, spb=spb, pending=pending is not None,
            block_m=down_bm, block_n=block_n, bk=c["BK"], num_warps=c["G_DOWN_WARPS"],
            split_wait=c["G_SPLIT_WAIT"], batch=c["G_BATCH"], y_reg_min_rows=c["G_Y_REG_MIN_ROWS"],
            inj_branch=c["G_INJ_BRANCH"], nw_reg=c["G_NW_REG"],
        )
    else:
        _hcx_down_kernel[down_grid](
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
            KA=ka,
            KB=kb,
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
    up_bm = c["UP_BLOCK_M_LARGE"] if m > c["LARGE_ROWS"] else c["UP_BLOCK_M"]
    up_grid = (hs // c["BLOCK_J"], triton.cdiv(m, up_bm))
    if c["UP_IMPL"] == "gluon":
        from sglang.kernels.ops.gemm.hc_mix_gluon import launch_up

        launch_up(
            up_grid, part, ss, t, rstd, w_up, x, norm_weight, out, g if ni else part, m, 1.0 / hc, eps,
            hs=hs, hc=hc, r=r, ni=ni, s=s, spb=spb, np_=np_, g_col=g_col, reduce=reduce_in_up,
            block_m=up_bm, block_j=c["BLOCK_J"], rc=c["RC"], num_warps=c["G_UP_WARPS"],
            split_wait=c["G_SPLIT_WAIT"], p2=c["G_P2"],
        )
    else:
        _hcx_up_kernel[up_grid](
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
            RA=ra,
            RB=rb,
            num_warps=c["UP_WARPS"],
        )
    return out, g
