"""Two-precision greedy LM head for gfx1250: same argmax as the BF16 head, about half the weight bytes.

``logits = X_bf16 @ W_bf16.T`` (FP32 accumulate, rounded to BF16) is bandwidth-bound, so an FP8 copy of W is scanned
first and only vocabulary rows that can still be the argmax are recomputed from the BF16 weight. The output is FP32
``[M, N]``: the BF16 head's own value where a row was recomputed, ``-inf`` elsewhere. Its argmax, ties included, is the
argmax of the full head; nothing else about it may be used (no logprobs, sampling, penalties or grammar masks).

Bound. Per vocabulary row j and hidden row x, with w' the FP8 copy, x' = x1 + x2 the two-piece FP8 activation, c_j the
FP32 result of the scan and s_j the FP32 accumulator of the BF16 head:

    |c_j - s_j| <= |x| |w_j - w'_j|  +  |x - x'| |w'_j|  +  G |x| |w_j|  +  TINY  =: E_j(x)

The first two terms are Cauchy-Schwarz on x.w - x'.w' = x.(w - w') + (x - x').w'. G covers the FP32 accumulation of
both kernels: a sum of K products in any order, each operation off by at most 2^-23 relative, is off by at most
K 2^-23 / (1 - K 2^-23) times |x| |w|, twice, plus the slightly larger norms of the quantized operands.

Rule. L = max_j (c_j - E_j) is a lower bound of the largest accumulator. The BF16 head outputs R(s_j) with R the
monotone round-to-nearest-even to BF16, so R(c_j + E_j) < R(L) implies R(s_j) < max_i R(s_i): row j is neither the
argmax nor tied with it. Every other row, NaN included, is recomputed.
"""

from __future__ import annotations

import dataclasses
from typing import NamedTuple

import torch
import triton
import triton.language as tl

F8 = torch.float8_e4m3fn
F8_MAX = 448.0
# Accumulation error of the scan plus the BF16 head, relative to |x| |w|; see the module docstring (K <= 2560).
ACCUM_REL = 2.0**-10
# Slack for evaluating the bound itself in FP32.
BOUND_SLACK = 1.0 + 2.0**-10
# Absolute slack for flushed denormals.
BOUND_TINY = 1e-6
# ``err`` of a row whose copy may not match its weight: a valid bound for any contents, so the row is recomputed.
STALE_ERR = 1e30
MAX_K = 2560
MAX_M = 64
SCAN_BN, SCAN_BK = 128, 64
REFINE_BN, REFINE_BK = 32, 64


@dataclasses.dataclass
class TwoLevelHead:
    """FP8 copy of a BF16 ``[N, K]`` head and its per-row bound terms (FP32 ``[N]``)."""

    weight: torch.Tensor  # FP8 e4m3 [N, K]
    scale: torch.Tensor  # power of two: w' = weight * scale
    err: torch.Tensor  # (|w - w'| + ACCUM_REL |w|) * slack
    norm: torch.Tensor  # |w'| * slack
    # The weight may have changed since the copy was made: forwards must run the full head.
    stale: bool = False

    def nbytes(self) -> int:
        return sum(
            t.numel() * t.element_size()
            for t in (self.weight, self.scale, self.err, self.norm)
        )


def _pow2_scale(amax: torch.Tensor) -> torch.Tensor:
    """Smallest power of two s with amax / s <= F8_MAX (1 for an all-zero row)."""
    s = torch.exp2(torch.ceil(torch.log2(amax.double() / F8_MAX)))
    s = torch.where(amax.double() / s > F8_MAX, 2 * s, s)
    return torch.where(amax > 0, s, torch.ones_like(s)).float()


@torch.no_grad()
def build(weight: torch.Tensor, chunk: int = 1024) -> TwoLevelHead:
    assert weight.dtype == torch.bfloat16 and weight.dim() == 2
    assert weight.shape[1] <= MAX_K
    n = weight.shape[0]
    head = TwoLevelHead(
        torch.empty(weight.shape, dtype=F8, device=weight.device),
        *(torch.empty(n, dtype=torch.float32, device=weight.device) for _ in range(3)),
    )
    rebuild_(head, weight, chunk)
    return head


@torch.no_grad()
def rebuild_(head: TwoLevelHead, weight: torch.Tensor, chunk: int = 1024) -> None:
    """Rewrite ``head`` for the current ``weight`` in place, ``chunk`` rows of scratch at a time.

    Every ``err`` is STALE_ERR before anything else changes, and a chunk's own comes last. So at any point, also
    where an exception stops it, a row either describes the current weight or has a bound that holds for any
    contents and is always recomputed: a graph captured on these tensors never drops the argmax."""
    assert weight.dtype == torch.bfloat16 and weight.shape == head.weight.shape
    try:
        head.err.fill_(STALE_ERR)
        for i in range(0, weight.shape[0], chunk):
            rows = slice(i, i + chunk)
            w = weight[rows].float()
            s = _pow2_scale(w.abs().amax(1))
            q = (w / s[:, None]).to(F8)
            back = q.float() * s[:, None]
            head.weight[rows] = q
            head.scale[rows] = s
            head.norm[rows] = (back.double().norm(dim=1) * BOUND_SLACK).float()
            d = (w - back).double().norm(dim=1) + ACCUM_REL * w.double().norm(dim=1)
            head.err[rows] = (d * BOUND_SLACK).float()
    finally:
        if weight.is_cuda:
            # The next forward may run on another stream.
            torch.cuda.current_stream().synchronize()


def applies(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None = None) -> bool:
    return (
        x.dim() == w.dim() == 2
        and 0 < x.shape[0] <= MAX_M
        and x.dtype == w.dtype == torch.bfloat16
        and x.is_contiguous()
        and w.is_contiguous()
        and x.shape[1] == w.shape[1] <= MAX_K
        and w.shape[1] % SCAN_BK == 0
        and w.shape[0] % SCAN_BN == 0
        and (out is None or out.dtype == torch.float32)
    )


# ---- reference (any device), the formulas the kernels implement ----


def quantize_hidden(x: torch.Tensor):
    """Two FP8 pieces of each row with power-of-two scales, |x| and |x - x1 - x2| (rounded up)."""
    x = x.float()
    s1 = _pow2_scale(x.abs().amax(1))
    q1 = (x / s1[:, None]).to(F8)
    r = x - q1.float() * s1[:, None]
    s2 = _pow2_scale(r.abs().amax(1))
    q2 = (r / s2[:, None]).to(F8)
    d = r - q2.float() * s2[:, None]
    return (q1, q2), (s1, s2), x.norm(dim=1) * BOUND_SLACK, d.norm(dim=1) * BOUND_SLACK


def keep_mask(c, xnorm, dnorm, head: TwoLevelHead) -> torch.Tensor:
    """Rows to recompute given the scan result ``c [M, N]``."""
    e = xnorm[:, None] * head.err[None] + dnorm[:, None] * head.norm[None] + BOUND_TINY
    low = (c - e).amax(1, keepdim=True).to(torch.bfloat16)
    return ~((c + e).to(torch.bfloat16) < low)


def reference(x: torch.Tensor, w: torch.Tensor, head: TwoLevelHead):
    """(logits, keep mask) with ``torch.matmul`` standing in for both GEMMs."""
    (q1, q2), (s1, s2), xn, dn = quantize_hidden(x)
    wq = head.weight.float()
    c = (q1.float() @ wq.T) * s1[:, None] + (q2.float() @ wq.T) * s2[:, None]
    keep = keep_mask(c * head.scale[None], xn, dn, head)
    full = (x.float() @ w.float().T).to(torch.bfloat16).float()
    return torch.where(keep, full, float("-inf")), keep


# ---- kernels ----


@triton.jit
def _pow2_scale_tl(amax):
    # amax / 448 <= 2^e with e = exponent(amax) - 8: amax < 2^(exp+1) and 448 > 2^8 give amax / 2^(exp-7) < 2^8.
    bits = amax.to(tl.int32, bitcast=True)
    exp = ((bits >> 23) & 0xFF) - 7
    s = (tl.maximum(exp, 1) << 23).to(tl.float32, bitcast=True)
    return tl.where(amax > 0, s, 1.0)


@triton.jit
def _quant_hidden_kernel(
    X, Q, S, XN, DN, M, K: tl.constexpr, B: tl.constexpr, SLACK: tl.constexpr
):
    row = tl.program_id(0)
    k = tl.arange(0, B)
    ok = k < K
    x = tl.load(X + row * K + k, mask=ok, other=0.0).to(tl.float32)
    s1 = _pow2_scale_tl(tl.max(tl.abs(x), axis=0))
    q1 = (x / s1).to(tl.float8e4nv)
    r = x - q1.to(tl.float32) * s1
    s2 = _pow2_scale_tl(tl.max(tl.abs(r), axis=0))
    q2 = (r / s2).to(tl.float8e4nv)
    d = r - q2.to(tl.float32) * s2
    tl.store(Q + row * K + k, q1, mask=ok)
    tl.store(Q + (M + row) * K + k, q2, mask=ok)
    tl.store(S + row, s1)
    tl.store(S + M + row, s2)
    tl.store(XN + row, tl.sqrt(tl.sum(x * x, axis=0)) * SLACK)
    tl.store(DN + row, tl.sqrt(tl.sum(d * d, axis=0)) * SLACK)


@triton.jit
def _scan_kernel(
    Q,
    W8,
    S,
    WS,
    XN,
    DN,
    ERR,
    NORM,
    C,
    LOW,
    M,
    N,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TINY: tl.constexpr,
):
    """C[M, N] = scan result, LOW[tile, M] = max over the tile of c - E."""
    pn = tl.program_id(0)
    m = tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    ok = m < M
    a1p = Q + m[:, None] * K + k[None, :]
    a2p = Q + (M + m[:, None]) * K + k[None, :]
    bp = W8 + n[None, :].to(tl.int64) * K + k[:, None]
    acc1 = tl.zeros((BM, BN), tl.float32)
    acc2 = tl.zeros((BM, BN), tl.float32)
    for _ in range(K // BK):
        b = tl.load(bp, cache_modifier=".cg")
        acc1 = tl.dot(tl.load(a1p, mask=ok[:, None], other=0.0), b, acc1)
        acc2 = tl.dot(tl.load(a2p, mask=ok[:, None], other=0.0), b, acc2)
        a1p += BK
        a2p += BK
        bp += BK
    s1 = tl.load(S + m, mask=ok, other=0.0)
    s2 = tl.load(S + M + m, mask=ok, other=0.0)
    c = (acc1 * s1[:, None] + acc2 * s2[:, None]) * tl.load(WS + n)[None, :]
    xn = tl.load(XN + m, mask=ok, other=0.0)
    dn = tl.load(DN + m, mask=ok, other=0.0)
    e = (
        xn[:, None] * tl.load(ERR + n)[None, :]
        + dn[:, None] * tl.load(NORM + n)[None, :]
    )
    low = c - (e + TINY)
    # A NaN must not hide behind the maximum: it makes the row's limit -inf, so everything is recomputed.
    bad = tl.max((low != low).to(tl.int32), axis=1)
    low = tl.where(bad > 0, float("-inf"), tl.max(low, axis=1))
    tl.store(C + m[:, None] * N + n[None, :], c, mask=ok[:, None])
    tl.store(LOW + pn * M + m, low, mask=ok)


@triton.jit
def _limit_kernel(LOW, LIMIT, M, T: tl.constexpr, B: tl.constexpr):
    """LIMIT[m] = max over tiles of LOW, or -inf when any tile saw a NaN."""
    row = tl.program_id(0)
    t = tl.arange(0, B)
    v = tl.load(LOW + t * M + row, mask=t < T, other=0.0)
    bad = tl.max(((v == float("-inf")) & (t < T)).to(tl.int32), axis=0)
    v = tl.where(t < T, v, float("-inf"))
    tl.store(LIMIT + row, tl.where(bad > 0, float("-inf"), tl.max(v, axis=0)))


@triton.jit
def _refine_tile(
    X,
    W,
    C,
    LIMIT,
    XN,
    DN,
    ERR,
    NORM,
    M,
    N,
    m,
    n,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TINY: tl.constexpr,
):
    """FP32 [BM, BN] of the BF16 head for the weight rows ``n``, -inf where a row was ruled out."""
    k = tl.arange(0, BK)
    ok = m < M
    c = tl.load(C + m[:, None] * N + n[None, :], mask=ok[:, None], other=0.0)
    xn = tl.load(XN + m, mask=ok, other=0.0)
    dn = tl.load(DN + m, mask=ok, other=0.0)
    e = (
        xn[:, None] * tl.load(ERR + n)[None, :]
        + dn[:, None] * tl.load(NORM + n)[None, :]
    )
    high = (c + (e + TINY)).to(tl.bfloat16).to(tl.float32)
    limit = tl.load(LIMIT + m, mask=ok, other=0.0).to(tl.bfloat16).to(tl.float32)
    drop = high < limit[:, None]
    keep = (drop == 0) & ok[:, None]
    y = tl.full((BM, BN), float("-inf"), tl.float32)
    if tl.max(tl.max(keep.to(tl.int32), axis=1), axis=0) > 0:
        # Same instruction and K order as the BF16 head: 16x16x32 WMMA, one accumulator from zero, K ascending.
        ap = X + m[:, None] * K + k[None, :]
        bp = W + n[None, :].to(tl.int64) * K + k[:, None]
        acc = tl.zeros((BM, BN), tl.float32)
        for _ in range(K // BK):
            a = tl.load(ap, mask=ok[:, None], other=0.0)
            acc = tl.dot(a, tl.load(bp, cache_modifier=".cg"), acc)
            ap += BK
            bp += BK
        y = tl.where(keep, acc.to(tl.bfloat16).to(tl.float32), float("-inf"))
    return y


@triton.jit
def _refine_kernel(
    X,
    W,
    C,
    LIMIT,
    XN,
    DN,
    ERR,
    NORM,
    Y,
    M,
    N,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TINY: tl.constexpr,
):
    m = tl.arange(0, BM)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    y = _refine_tile(X, W, C, LIMIT, XN, DN, ERR, NORM, M, N, m, n, K, BM, BN, BK, TINY)
    tl.store(Y + m[:, None] * N + n[None, :], y, mask=(m < M)[:, None])


@triton.jit
def _refine_row_max_kernel(
    X,
    W,
    C,
    LIMIT,
    XN,
    DN,
    ERR,
    NORM,
    VALS,
    INDICES,
    M,
    N,
    T: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TINY: tl.constexpr,
    NAN_IS_MAX: tl.constexpr,
):
    """What the argmax kernels' first launch makes of ``_refine_kernel``'s output, per block of BN columns."""
    pn = tl.program_id(0)
    m = tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    y = _refine_tile(X, W, C, LIMIT, XN, DN, ERR, NORM, M, N, m, n, K, BM, BN, BK, TINY)
    nan = y != y
    if NAN_IS_MAX:
        # chain_greedy_verify._row_argmax_partial_kernel: torch.argmax's rule, the first NaN wins.
        clean = tl.where(nan, float("-inf"), y)
        any_nan = tl.max(nan.to(tl.int32), axis=1) > 0
        val = tl.where(any_nan, float("nan"), tl.max(clean, axis=1))
        idx = tl.where(
            any_nan, tl.argmax(nan.to(tl.int32), axis=1), tl.argmax(clean, axis=1)
        )
    else:
        # topk1._draft_topk1_partial_argmax_kernel: a NaN counts as -1e30.
        clean = tl.where(nan, -1e30, y)
        val = tl.max(clean, axis=1)
        idx = tl.argmax(clean, axis=1)
    tl.store(VALS + m * T + pn, val, mask=m < M)
    tl.store(INDICES + m * T + pn, pn * BN + idx, mask=m < M)


def two_level_logits(
    x: torch.Tensor,
    w: torch.Tensor,
    head: TwoLevelHead,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP32 ``[M, N]`` whose argmax is that of the BF16 head; ``-inf`` where a row was ruled out."""
    assert applies(x, w, out)
    m, k = x.shape
    n = w.shape[0]
    if out is None or tuple(out.shape) != (m, n) or not out.is_contiguous():
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    c, limit, xn, dn = scan(x, head)
    _refine_kernel[(n // REFINE_BN,)](
        x, w, c, limit, xn, dn, head.err, head.norm, out, m, n,
        k, max(16, triton.next_power_of_2(m)), REFINE_BN, REFINE_BK, BOUND_TINY, num_warps=4, num_stages=2,
    )  # fmt: skip
    return out


class RowMax(NamedTuple):
    """Each row's maximum and the lowest index it is at, per block of REFINE_BN vocabulary rows.

    The argmax kernels build the same pairs from logits, per block of 8192, and reduce them in a second launch;
    blocks ascend, so the result does not depend on their size."""

    vals: torch.Tensor  # FP32 [M, N / REFINE_BN]
    indices: torch.Tensor  # int32, same shape

    def rows(self, index) -> RowMax:
        return RowMax(self.vals[index], self.indices[index])

    def to_logits(self) -> torch.Tensor:
        """FP32 ``[M, N]``, -inf but at ``indices``: the same argmax under any rule for ties and NaN. Slow path."""
        m, t = self.vals.shape
        full = self.vals.new_full((m, t * REFINE_BN), float("-inf"))
        return full.scatter_(1, self.indices.long(), self.vals)


def two_level_row_max(
    x: torch.Tensor,
    w: torch.Tensor,
    head: TwoLevelHead,
    out: torch.Tensor | None = None,
    *,
    nan_is_max: bool,
) -> RowMax:
    """``two_level_logits`` reduced to a RowMax in the same launches, in the memory of ``out`` when it is
    ``[M, N]``. ``nan_is_max``: the rule of the target verify's argmax, else the draft's."""
    assert applies(x, w, out)
    m, k = x.shape
    n = w.shape[0]
    t = n // REFINE_BN
    if out is None or tuple(out.shape) != (m, n) or not out.is_contiguous():
        out = torch.empty(2 * m * t, dtype=torch.float32, device=x.device)
    both = out.view(-1)[: 2 * m * t].view(2, m, t)
    row_max = RowMax(both[0], both[1].view(torch.int32))
    c, limit, xn, dn = scan(x, head)
    _refine_row_max_kernel[(t,)](
        x, w, c, limit, xn, dn, head.err, head.norm, *row_max, m, n, t,
        k, max(16, triton.next_power_of_2(m)), REFINE_BN, REFINE_BK, BOUND_TINY, nan_is_max,
        num_warps=4, num_stages=2,
    )  # fmt: skip
    return row_max


def scan(x: torch.Tensor, head: TwoLevelHead) -> tuple[torch.Tensor, ...]:
    """The FP8 pass: (c ``[M, N]``, limit ``[M]``, |x| ``[M]``, |x - x'| ``[M]``), see the module docstring."""
    m, k = x.shape
    n = head.weight.shape[0]
    dev = x.device
    q = torch.empty((2 * m, k), dtype=F8, device=dev)
    s = torch.empty(2 * m, dtype=torch.float32, device=dev)
    xn, dn, limit = (torch.empty(m, dtype=torch.float32, device=dev) for _ in range(3))
    tiles = n // SCAN_BN
    low = torch.empty((tiles, m), dtype=torch.float32, device=dev)
    c = torch.empty((m, n), dtype=torch.float32, device=dev)
    bm = max(16, triton.next_power_of_2(m))
    _quant_hidden_kernel[(m,)](
        x, q, s, xn, dn, m, k, triton.next_power_of_2(k), BOUND_SLACK, num_warps=4
    )
    _scan_kernel[(tiles,)](
        q, head.weight, s, head.scale, xn, dn, head.err, head.norm, c, low, m, n,
        k, bm, SCAN_BN, SCAN_BK, BOUND_TINY, num_warps=4, num_stages=3,
    )  # fmt: skip
    _limit_kernel[(m,)](
        low, limit, m, tiles, triton.next_power_of_2(tiles), num_warps=4
    )
    return c, limit, xn, dn
