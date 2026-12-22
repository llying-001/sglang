"""Triton HC kernels that GatedResidual selects on HIP.

``hc_combine_norm``: the combine fused with the next sublayer's per-branch
norm. The CUDA decode specialization (``hc_combine_decode``) needs Blackwell
and 2560-wide branches; this kernel covers any power-of-two branch width. One
program per (row, branch): the branch's gate is its own dot product over the
whole normed row, so programs never exchange partial sums.

``hc_combine_parts``: the same (norm optional) for prefill-sized row counts,
with the inject dots summed from partials that the prefill mix-up kernel
computes from the normed tile it already holds.

``hc_mix_prefill``: the low-rank mix at prefill sizes, a BLAS down projection
and one kernel for the up projection with the gate and the branch mean in its
epilogue, so the [rows, HC * HS] gate never reaches memory.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _hc_combine_norm_kernel(
    block,
    residual,
    normed,
    inject_weight,
    norm_weight,
    combined,
    normalized,
    s_block,
    s_residual,
    s_normed,
    s_combined,
    s_normalized,
    eps,
    inv_hc,
    HC: tl.constexpr,
    HS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    branch = tl.program_id(1)
    offs = tl.arange(0, HS)
    logit = 0.0
    for b in tl.static_range(HC):
        x = tl.load(normed + row * s_normed + b * HS + offs).to(tl.float32)
        w = tl.load(inject_weight + branch * (HC * HS) + b * HS + offs).to(tl.float32)
        logit += tl.sum(x * w, axis=0)
    gate = 2.0 * tl.sigmoid(logit * inv_hc)
    y = tl.load(block + row * s_block + offs).to(tl.float32)
    r = tl.load(residual + row * s_residual + branch * HS + offs).to(tl.float32)
    # The combine's BF16 result is what the next sublayer reads; normalize that.
    mixed = (r + gate * y).to(combined.dtype.element_ty)
    tl.store(combined + row * s_combined + branch * HS + offs, mixed)
    mixed = mixed.to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(mixed * mixed, axis=0) / HS + eps)
    nw = tl.load(norm_weight + branch * HS + offs).to(tl.float32)
    tl.store(
        normalized + row * s_normalized + branch * HS + offs,
        (mixed * inv_rms * (1.0 + nw)).to(normalized.dtype.element_ty),
    )


def hc_combine_norm_supported(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    hidden_size: int,
) -> bool:
    return (
        hidden_size >= 64
        and hidden_size & (hidden_size - 1) == 0
        and block_output.dtype == residual.dtype == normed_residual.dtype
        and block_output.dtype in (torch.bfloat16, torch.float16)
        and block_output.ndim == 2
        and residual.ndim == 2
        and normed_residual.ndim == 2
        and block_output.stride(-1) == 1
        and residual.stride(-1) == 1
        and normed_residual.stride(-1) == 1
    )


def hc_combine_norm(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
    hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``combined = residual + 2 sigmoid(normed_residual @ inject_weight.T / hc)
    * block_output`` per branch, and that result's per-branch Gemma RMSNorm.

    Matches ``GatedResidual.combine`` followed by
    ``GroupedGemmaRMSNorm(group_size=hidden_size)``, both accumulated in fp32."""
    rows = residual.shape[0]
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    if rows == 0:
        return combined, normalized
    _hc_combine_norm_kernel[(rows, hc_count)](
        block_output,
        residual,
        normed_residual,
        inject_weight,
        norm_weight,
        combined,
        normalized,
        block_output.stride(0),
        residual.stride(0),
        normed_residual.stride(0),
        combined.stride(0),
        normalized.stride(0),
        eps,
        1.0 / hc_count,
        HC=hc_count,
        HS=hidden_size,
        num_warps=8 if hidden_size >= 2048 else 4,
    )
    return combined, normalized


@triton.jit
def _hc_mix_up_kernel(
    lowrank_act,
    w_up,
    x,
    out,
    n_rows,
    s_act,
    s_up,
    s_x,
    s_out,
    inv_hc,
    HC: tl.constexpr,
    HS: tl.constexpr,
    LOWRANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """out[m, j] = mean_c sigmoid(lowrank_act[m] . w_up[c * HS + j]) * x[m, c * HS + j]"""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_J + tl.arange(0, BLOCK_J)
    row_mask = (rows < n_rows)[:, None]
    rows = rows.to(tl.int64)
    acc = tl.zeros([BLOCK_M, BLOCK_J], tl.float32)
    for c in tl.static_range(HC):
        logits = tl.zeros([BLOCK_M, BLOCK_J], tl.float32)
        for r0 in tl.static_range(0, LOWRANK, BLOCK_R):
            rr = r0 + tl.arange(0, BLOCK_R)
            a = tl.load(
                lowrank_act + rows[:, None] * s_act + rr[None, :],
                mask=row_mask,
                other=0.0,
            )
            b = tl.load(w_up + (c * HS + cols)[None, :] * s_up + rr[:, None])
            logits = tl.dot(a, b, logits)
        xx = tl.load(
            x + rows[:, None] * s_x + c * HS + cols[None, :], mask=row_mask, other=0.0
        )
        acc += tl.sigmoid(logits) * xx.to(tl.float32)
    tl.store(
        out + rows[:, None] * s_out + cols[None, :],
        (acc * inv_hc).to(out.dtype.element_ty),
        mask=row_mask,
    )


@triton.jit
def _hc_mix_up_branches_kernel(
    lowrank_act,
    w_up,
    x,
    out,
    n_rows,
    s_act,
    s_up,
    s_x,
    s_out,
    inv_hc,
    HC: tl.constexpr,
    HS: tl.constexpr,
    LOWRANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
    inject=None,
    parts=None,
    INJ: tl.constexpr = 0,
):
    """``_hc_mix_up_kernel`` with all HC branches in one [BLOCK_M, HC * BLOCK_J]
    accumulator, so each lowrank_act chunk is loaded once rather than per branch.
    With INJ, also this column block's share of the combine's inject dots:
    parts[j_block, m, c] = sum_{b, j} x[m, b * HS + j] * inject[c, b * HS + j]
    (INJ 1: from the tile in registers; 2: one MMA on the tile reloaded)."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_J + tl.arange(0, BLOCK_J)
    row_mask = rows < n_rows
    rows = rows.to(tl.int64)
    offs_c = tl.arange(0, HC)
    up_rows = tl.reshape(offs_c[:, None] * HS + cols[None, :], (HC * BLOCK_J,))
    logits = tl.zeros([BLOCK_M, HC * BLOCK_J], tl.float32)
    # A rolled loop: fully unrolled it runs ~20% slower on gfx1250.
    for r0 in tl.range(0, LOWRANK, BLOCK_R, num_stages=1):
        rr = r0 + tl.arange(0, BLOCK_R)
        a = tl.load(
            lowrank_act + rows[:, None] * s_act + rr[None, :],
            mask=row_mask[:, None],
            other=0.0,
        )
        b = tl.load(w_up + up_rows[:, None] * s_up + rr[None, :])
        logits = tl.dot(a, tl.trans(b), logits)
    gate = tl.sigmoid(tl.reshape(logits, (BLOCK_M, HC, BLOCK_J)))
    xx = tl.load(
        x + rows[:, None, None] * s_x + offs_c[None, :, None] * HS + cols[None, None, :],
        mask=row_mask[:, None, None],
        other=0.0,
    ).to(tl.float32)
    tl.store(
        out + rows[:, None] * s_out + cols[None, :],
        (tl.sum(gate * xx, axis=1) * inv_hc).to(out.dtype.element_ty),
        mask=row_mask[:, None],
    )
    if INJ == 1:
        p = tl.zeros([BLOCK_M, HC], tl.float32)
        for c in tl.static_range(HC):
            wi = tl.load(
                inject + c * (HC * HS) + offs_c[:, None] * HS + cols[None, :]
            ).to(tl.float32)
            d = tl.sum(tl.sum(xx * wi[None, :, :], axis=2), axis=1)
            p = tl.where(offs_c[None, :] == c, d[:, None], p)
        tl.store(
            parts + (tl.program_id(1) * n_rows + rows[:, None]) * HC + offs_c[None, :],
            p,
            mask=row_mask[:, None],
        )
    if INJ == 2:
        # The tile again as [BLOCK_M, HC * BLOCK_J] (an L2 hit) for one MMA with the
        # inject rows, padded to the 16-wide minimum N.
        oc = tl.arange(0, 16)
        x2 = tl.load(
            x + rows[:, None] * s_x + up_rows[None, :],
            mask=row_mask[:, None],
            other=0.0,
        )
        wi = tl.load(
            inject + oc[None, :] * (HC * HS) + up_rows[:, None],
            mask=(oc < HC)[None, :],
            other=0.0,
        )
        p = tl.dot(x2, wi)
        tl.store(
            parts + (tl.program_id(1) * n_rows + rows[:, None]) * HC + oc[None, :],
            p,
            mask=row_mask[:, None] & (oc < HC)[None, :],
        )


@triton.jit
def _hc_combine_parts_branch(
    c,
    rows,
    row_mask,
    block,
    s_block,
    ya,
    yb,
    residual,
    parts,
    norm_weight,
    combined,
    normalized,
    s_residual,
    s_pj,
    s_prow,
    s_combined,
    s_normalized,
    eps,
    inv_hc,
    HS: tl.constexpr,
    HS_A: tl.constexpr,
    HS_B: tl.constexpr,
    NJ: tl.constexpr,
    NJ_P2: tl.constexpr,
    NORM: tl.constexpr,
    LOAD_Y: tl.constexpr,
):
    # LOAD_Y: load the block output here, after the gate (fewer live registers),
    # instead of taking ya / yb.
    oj = tl.arange(0, NJ_P2)
    ja = tl.arange(0, HS_A)
    p = tl.load(
        parts + oj[None, :] * s_pj + rows[:, None] * s_prow + c,
        mask=row_mask & (oj < NJ)[None, :],
        other=0.0,
    )
    g = (2.0 * tl.sigmoid(tl.sum(p, axis=1) * inv_hc))[:, None]
    base = rows[:, None] * s_residual + c * HS
    if LOAD_Y:
        ya = tl.load(
            block + rows[:, None] * s_block + ja[None, :], mask=row_mask, other=0.0
        ).to(tl.float32)
    ra = tl.load(residual + base + ja[None, :], mask=row_mask, other=0.0)
    ma = (ra.to(tl.float32) + g * ya).to(combined.dtype.element_ty)
    tl.store(
        combined + rows[:, None] * s_combined + c * HS + ja[None, :],
        ma,
        mask=row_mask,
    )
    if HS_B > 0:
        jb = HS_A + tl.arange(0, HS_B)
        if LOAD_Y:
            yb = tl.load(
                block + rows[:, None] * s_block + jb[None, :], mask=row_mask, other=0.0
            ).to(tl.float32)
        rb = tl.load(residual + base + jb[None, :], mask=row_mask, other=0.0)
        mb = (rb.to(tl.float32) + g * yb).to(combined.dtype.element_ty)
        tl.store(
            combined + rows[:, None] * s_combined + c * HS + jb[None, :],
            mb,
            mask=row_mask,
        )
    if NORM:
        fa = ma.to(tl.float32)
        ss = tl.sum(fa * fa, axis=1)
        if HS_B > 0:
            fb = mb.to(tl.float32)
            ss += tl.sum(fb * fb, axis=1)
        inv_rms = tl.rsqrt(ss / HS + eps)[:, None]
        nwa = tl.load(norm_weight + c * HS + ja).to(tl.float32)
        tl.store(
            normalized + rows[:, None] * s_normalized + c * HS + ja[None, :],
            (fa * inv_rms * (1.0 + nwa[None, :])).to(normalized.dtype.element_ty),
            mask=row_mask,
        )
        if HS_B > 0:
            nwb = tl.load(norm_weight + c * HS + jb).to(tl.float32)
            tl.store(
                normalized + rows[:, None] * s_normalized + c * HS + jb[None, :],
                (fb * inv_rms * (1.0 + nwb[None, :])).to(normalized.dtype.element_ty),
                mask=row_mask,
            )


@triton.jit
def _hc_combine_parts_kernel(
    block,
    residual,
    parts,
    norm_weight,
    combined,
    normalized,
    n_rows,
    s_block,
    s_residual,
    s_pj,
    s_prow,
    s_combined,
    s_normalized,
    eps,
    inv_hc,
    HC: tl.constexpr,
    HS: tl.constexpr,
    HS_A: tl.constexpr,
    HS_B: tl.constexpr,
    NJ: tl.constexpr,
    NJ_P2: tl.constexpr,
    BLOCK_M: tl.constexpr,
    NORM: tl.constexpr,
    BRANCH_GRID: tl.constexpr = False,
):
    """``_hc_combine_norm_kernel`` for BLOCK_M rows per program, with the inject
    dots summed from the mix-up kernel's partials, so the normed residual is not
    read again. A branch row is held as [BLOCK_M, HS_A] + [BLOCK_M, HS_B] tiles
    (HS_A + HS_B == HS): every element is read once and written once (twice
    with NORM). ``BRANCH_GRID``: one program per (row block, branch), branch
    fastest, instead of one per row block walking the branches."""
    pid = tl.program_id(0)
    if BRANCH_GRID:
        rows = (pid // HC) * BLOCK_M + tl.arange(0, BLOCK_M)
    else:
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = (rows < n_rows)[:, None]
    rows = rows.to(tl.int64)
    if BRANCH_GRID:
        _hc_combine_parts_branch(
            pid % HC,
            rows,
            row_mask,
            block,
            s_block,
            0.0,
            0.0,
            residual,
            parts,
            norm_weight,
            combined,
            normalized,
            s_residual,
            s_pj,
            s_prow,
            s_combined,
            s_normalized,
            eps,
            inv_hc,
            HS,
            HS_A,
            HS_B,
            NJ,
            NJ_P2,
            NORM,
            True,
        )
    else:
        ja = tl.arange(0, HS_A)
        ya = tl.load(
            block + rows[:, None] * s_block + ja[None, :], mask=row_mask, other=0.0
        ).to(tl.float32)
        yb = ya
        if HS_B > 0:
            jb = HS_A + tl.arange(0, HS_B)
            yb = tl.load(
                block + rows[:, None] * s_block + jb[None, :], mask=row_mask, other=0.0
            ).to(tl.float32)
        for c in tl.static_range(HC):
            _hc_combine_parts_branch(
                c,
                rows,
                row_mask,
                block,
                s_block,
                ya,
                yb,
                residual,
                parts,
                norm_weight,
                combined,
                normalized,
                s_residual,
                s_pj,
                s_prow,
                s_combined,
                s_normalized,
                eps,
                inv_hc,
                HS,
                HS_A,
                HS_B,
                NJ,
                NJ_P2,
                NORM,
                False,
            )


# By NORM; MI455 at 16000 rows: 54 us (combine), 92 us (with the norm).
_COMBINE_PARTS_CFG = {
    False: dict(BLOCK_M=2, num_warps=4),
    True: dict(BLOCK_M=8, num_warps=8),
}
# MI455 with the norm: 13.8 vs 19.3 us at 2048 rows (only 256 row blocks for 256
# WGPs), -6.5% at 2999; from 3000 rows no clear winner (-6% to +8%). Without the
# norm it is slower from 2500 rows.
_COMBINE_BRANCH_MAX_ROWS = 3000
_COMBINE_BRANCH_CFG = dict(BLOCK_M=8, num_warps=8)


def _split_pow2(n: int) -> tuple[int, int]:
    """n = a + b with a the largest power of two <= n and b a power of two or 0."""
    a = 1 << (n.bit_length() - 1)
    b = n - a
    return (a, b) if b & (b - 1) == 0 else (0, 0)


def hc_combine_parts_supported(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    parts: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> bool:
    return (
        hc_count & (hc_count - 1) == 0
        and _split_pow2(hidden_size)[0] > 0
        and block_output.dtype == residual.dtype
        and block_output.dtype in (torch.bfloat16, torch.float16)
        and block_output.ndim == residual.ndim == 2
        and block_output.shape == (residual.shape[0], hidden_size)
        and residual.shape[1] == hc_count * hidden_size
        and block_output.stride(-1) == 1
        and residual.stride(-1) == 1
        and parts.dtype == torch.float32
        and parts.ndim == 3
        and parts.shape[1:] == (residual.shape[0], hc_count)
        and parts.stride(2) == 1
    )


def hc_combine_parts(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    parts: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    norm_weight: torch.Tensor | None = None,
    eps: float = 0.0,
    branch_grid: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``GatedResidual.combine`` with the inject dots given as the mix-up
    kernel's [column blocks, rows, hc] partials (``hc_mix_prefill_inject``)
    and, given ``norm_weight``, the per-branch Gemma RMSNorm of the result
    (else None). ``branch_grid``: with the norm and below 3000 rows, one
    program per row block and branch."""
    rows = residual.shape[0]
    combined = torch.empty_like(residual)
    normalized = None if norm_weight is None else torch.empty_like(residual)
    if rows == 0:
        return combined, normalized
    branch_grid = (
        branch_grid and norm_weight is not None and rows < _COMBINE_BRANCH_MAX_ROWS
    )
    if branch_grid:
        cfg = _COMBINE_BRANCH_CFG
    else:
        cfg = _COMBINE_PARTS_CFG[norm_weight is not None]
    hs_a, hs_b = _split_pow2(hidden_size)
    nj = parts.shape[0]
    out_n = combined if normalized is None else normalized
    grid = triton.cdiv(rows, cfg["BLOCK_M"]) * (hc_count if branch_grid else 1)
    _hc_combine_parts_kernel[(grid,)](
        block_output,
        residual,
        parts,
        block_output if norm_weight is None else norm_weight,
        combined,
        out_n,
        rows,
        block_output.stride(0),
        residual.stride(0),
        parts.stride(0),
        parts.stride(1),
        combined.stride(0),
        out_n.stride(0),
        eps,
        1.0 / hc_count,
        HC=hc_count,
        HS=hidden_size,
        HS_A=hs_a,
        HS_B=hs_b,
        NJ=nj,
        NJ_P2=triton.next_power_of_2(nj),
        BLOCK_M=cfg["BLOCK_M"],
        NORM=norm_weight is not None,
        BRANCH_GRID=branch_grid,
        num_warps=cfg["num_warps"],
    )
    return combined, normalized


def _is_gfx1250() -> bool:
    from sglang.kernels.arch import current_arch

    hip = current_arch().hip
    return hip is not None and hip.gcn_arch == "gfx1250"


def hc_mix_prefill_supported(
    x: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, hc: int, hs: int
) -> bool:
    lowrank = w_down.shape[0]
    gfx1250 = _is_gfx1250()
    return (
        x.ndim == 2
        and x.stride(-1) == 1
        and x.dtype in (torch.bfloat16, torch.float16)
        and w_down.dtype == w_up.dtype == x.dtype
        and w_up.shape == (hc * hs, lowrank)
        and w_up.stride(-1) == 1
        and hs % 64 == 0
        and lowrank % (64 if gfx1250 else 128) == 0
        and (not gfx1250 or hc & (hc - 1) == 0)
    )


_MIX_UP_INJ = 2
# The Gluon up kernel splits rows over ~256 / (hs / 64) programs per column block;
# MI455X: slower than the Triton kernel at 2048 rows, faster from 3001.
_GLUON_UP_MIN_ROWS = 3000


def _hc_mix_up_gfx1250(
    lowrank_act, w_up, x, out, hc, hs, inject_weight=None, gluon_up=False
):
    rows, lowrank = lowrank_act.shape
    block_m, block_j = 64, 64
    parts = None
    if inject_weight is not None:
        parts = torch.empty(
            (hs // block_j, rows, hc), dtype=torch.float32, device=x.device
        )
    if gluon_up and rows >= _GLUON_UP_MIN_ROWS:
        from sglang.kernels.ops.gemm import hc_mix_gluon

        if hc_mix_gluon.up_prefill_supported(lowrank_act, w_up, x, hc, hs):
            hc_mix_gluon.launch_up_prefill(
                lowrank_act, w_up, x, out, hc, hs, inject_weight, parts
            )
            return parts
    _hc_mix_up_branches_kernel[(triton.cdiv(rows, block_m), hs // block_j)](
        lowrank_act,
        w_up,
        x,
        out,
        rows,
        lowrank_act.stride(0),
        w_up.stride(0),
        x.stride(0),
        out.stride(0),
        1.0 / hc,
        HC=hc,
        HS=hs,
        LOWRANK=lowrank,
        BLOCK_M=block_m,
        BLOCK_J=block_j,
        BLOCK_R=64,
        num_warps=8,
        inject=inject_weight,
        parts=parts,
        INJ=0 if parts is None else _MIX_UP_INJ,
    )
    return parts


@triton.jit
def _hc_scaled_silu_kernel(y, out, n, scale, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(y + offs, mask=mask, other=0.0).to(tl.float32) * scale
    tl.store(out + offs, (v / (1.0 + tl.exp(-v))).to(out.dtype.element_ty), mask=mask)


# hipBLASLt kernel for the down GEMM [rows, hc * hs] x [lowrank, hc * hs]^T, found by
# tile name (solution indices change between hipBLASLt builds). MI455X, K=10240,
# N=320, bf16: -7% to -10% at 2048-4096 rows, -16% to -19% from 10240 (16000 rows:
# 65.9 vs 78.4 us), but +17% at 8192, so the default GEMM keeps 4097-10239 rows.
_DOWN_HIPB_TILE = "_MT160x128x128_"
_DOWN_HIPB_SKIP_ROWS = (4096, 10240)
_down_hipb_sols: dict = {}


def _down_hipb_solution(x, w_down) -> int:
    key = (x.device.index, x.dtype, tuple(w_down.shape))
    sol = _down_hipb_sols.get(key)
    if sol is None:
        import aiter

        aiter.hipb_create_extension()
        sols = aiter.hipb_findallsols(x, w_down.t(), None, x.dtype)
        sol = next(
            (s for s in sols if _DOWN_HIPB_TILE in aiter.getHipblasltKernelName(s)),
            -1,
        )
        _down_hipb_sols[key] = sol
    return sol


def _mix_lowrank_act_hipb(x, w_down, hc):
    rows = x.shape[0]
    if _DOWN_HIPB_SKIP_ROWS[0] < rows < _DOWN_HIPB_SKIP_ROWS[1] or not (
        x.is_contiguous() and w_down.is_contiguous()
    ):
        return None
    sol = _down_hipb_solution(x, w_down)
    if sol < 0:
        return None
    import aiter

    down = aiter.hipb_mm(x, w_down.t(), sol, None, x.dtype)
    # Not in place: at 16K rows a read-modify-write of the GEMM output right after
    # the GEMM costs ~11 us more than writing a new buffer (MI455X, also for mul_).
    act = torch.empty_like(down)
    n = down.numel()
    block = 2048
    _hc_scaled_silu_kernel[(triton.cdiv(n, block),)](
        down, act, n, 1.0 / hc, BLOCK=block, num_warps=4
    )
    return act


def _mix_lowrank_act(x, w_down, hc, down_alpha, down_hipb=False):
    if down_hipb:
        act = _mix_lowrank_act_hipb(x, w_down, hc)
        if act is not None:
            return act
    if down_alpha and hc & (hc - 1) == 0:
        # 1 / hc is a power of two, so scaling in the GEMM epilogue rounds exactly
        # like scaling the bf16 product; with beta=0 the input is never read.
        down = torch.addmm(x.new_empty(()), x, w_down.t(), beta=0, alpha=1.0 / hc)
    else:
        down = F.linear(x, w_down).mul_(1.0 / hc)
    return F.silu(down)


def hc_mix_prefill_inject_supported(
    x: torch.Tensor, inject_weight: torch.Tensor, hc: int, hs: int
) -> bool:
    return (
        _is_gfx1250()
        and inject_weight.dtype == x.dtype
        and inject_weight.shape == (hc, hc * hs)
        and inject_weight.is_contiguous()
    )


def hc_mix_prefill_inject(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    inject_weight: torch.Tensor,
    hc: int,
    hs: int,
    gluon_up: bool = False,
    down_alpha: bool = False,
    down_hipb: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``hc_mix_prefill`` (gfx1250) plus the combine's inject dots per 64-column
    block of the up kernel, [hs // 64, rows, hc] fp32, for ``hc_combine_parts``."""
    lowrank_act = _mix_lowrank_act(x, w_down, hc, down_alpha, down_hipb)
    out = torch.empty((x.shape[0], hs), dtype=x.dtype, device=x.device)
    parts = _hc_mix_up_gfx1250(
        lowrank_act, w_up, x, out, hc, hs, inject_weight, gluon_up
    )
    return out, parts


def hc_mix_prefill(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    gluon_up: bool = False,
    down_alpha: bool = False,
    down_hipb: bool = False,
) -> torch.Tensor:
    """``GatedResidual._mix_compute`` for prefill-sized row counts. ``gluon_up``:
    on gfx1250, the persistent Gluon up kernel where it applies. ``down_alpha``:
    the 1 / hc scale as the down GEMM's alpha instead of a separate multiply.
    ``down_hipb``: the down GEMM as a fixed hipBLASLt tile where that is faster,
    with the 1 / hc scale fused into the SiLU."""
    lowrank_act = _mix_lowrank_act(x, w_down, hc, down_alpha, down_hipb)
    rows = x.shape[0]
    lowrank = w_down.shape[0]
    out = torch.empty((rows, hs), dtype=x.dtype, device=x.device)
    if _is_gfx1250():
        # 274 vs 343 us for torch.compile at 16384 rows (K=10240, R=320) on MI455.
        _hc_mix_up_gfx1250(lowrank_act, w_up, x, out, hc, hs, gluon_up=gluon_up)
        return out
    block_m, block_j = 64, 64
    _hc_mix_up_kernel[(triton.cdiv(rows, block_m), hs // block_j)](
        lowrank_act,
        w_up,
        x,
        out,
        rows,
        lowrank_act.stride(0),
        w_up.stride(0),
        x.stride(0),
        out.stride(0),
        1.0 / hc,
        HC=hc,
        HS=hs,
        LOWRANK=lowrank,
        BLOCK_M=block_m,
        BLOCK_J=block_j,
        BLOCK_R=128,
        num_warps=4,
        num_stages=1,
    )
    return out
