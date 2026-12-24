"""The steps of a captured GDN prefill between the input projection and the delta rule for
gfx1250, in one Gluon launch: the causal convolution of q | k | v with its states, the l2norm
of q and k, and the gates with their chunk-local cumsum.

Two kinds of programs, none waits for another: TOKENS tokens of one head's 128 channels, and
the gates of one chunk for GATE_HEADS heads. A convolution program loads all of its rows
before it computes, so it waits for memory once. Both are unrolled, and short on purpose:
between the other kernels of a layer their code is fetched again at every launch. Twice the
tokens and heads (62 KB of code instead of 32) took 29 instead of 9 us at 900 tokens in the
server, though only 12 when launched back to back.

What decides at every length is the arithmetic. Reciprocals are rsqrt(d) ** 2 and rsqrt
instead of correctly rounded fp32 divisions, a third of the instructions of an element; the
products of the convolution stay fp32 and only the results are rounded to bf16. So the last
bits differ from ``_causal_conv1d_fwd_kernel`` + ``l2norm_fwd``, and the error against fp64
is smaller. The states have the same bits; g is summed in another order.

Covers width 4 without a bias, bf16 everywhere but the fp32 gates, and the chunk table of a
captured prefill graph.
"""

from typing import Optional

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl

WIDTH = 4
CHUNK = 64
HEAD_DIM = 128
GATE_HEADS = 8
# Tokens of a convolution program; see above.
TOKENS = 16
SOFTPLUS_THRESHOLD = 20.0
EPS = 1e-6


def supports(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    activation: Optional[str],
    conv_states: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    key_heads: int,
    value_heads: int,
) -> bool:
    channels = (2 * key_heads + value_heads) * HEAD_DIM
    return (
        x.dtype == weight.dtype == conv_states.dtype == torch.bfloat16
        and a.dtype == b.dtype == torch.bfloat16
        and bias is None
        and activation in ("silu", "swish")
        and x.shape[1] == channels
        and x.stride(1) == 1
        and weight.shape == (channels, WIDTH)
        and weight.is_contiguous()
        and conv_states.shape[1:] == (channels, WIDTH - 1)
        and conv_states.stride()[1:] == (WIDTH - 1, 1)
        and value_heads % GATE_HEADS == 0
        and a.stride(1) == b.stride(1) == 1
    )


@gluon.jit
def _pick(words, k: ttgl.constexpr, n: ttgl.constexpr, TILE: ttgl.constexpr):
    """Column ``k`` of ``n`` interleaved ones: element c * n + k of a thread's words."""
    c = ttgl.arange(0, 8, layout=ttgl.SliceLayout(0, ttgl.SliceLayout(1, TILE)))
    at = ttgl.zeros([2, 16, 8], ttgl.int32, TILE) + (c * n + k)[None, None, :]
    y = words[0].gather(at % 8, axis=2)
    for i in ttgl.static_range(1, n):
        y = ttgl.where(at // 8 == i, words[i].gather(at % 8, axis=2), y)
    return y


@gluon.jit
def _update_state(p_state, old, tail, seq_len, half, TILE: ttgl.constexpr):
    """The last three inputs; ``old`` are the ones before the sequence, ``tail`` its last
    rows (zero before its start)."""
    new = ()
    for j in ttgl.static_range(3):
        # Column seq_len + j of (old, inputs): only a sequence of one or two tokens keeps
        # an old one.
        kept = ttgl.where(seq_len + j == 1, old[1], old[2])
        new += (ttgl.where(seq_len - 3 + j >= 0, tail[j], kept),)
    c = ttgl.arange(0, 8, layout=ttgl.SliceLayout(0, ttgl.SliceLayout(1, TILE)))
    for i in ttgl.static_range(3):
        at = ttgl.zeros([2, 16, 8], ttgl.int32, TILE) + (c + i * 8)[None, None, :]
        word = new[0].gather(at // 3, axis=2)
        for k in ttgl.static_range(1, 3):
            word = ttgl.where(at % 3 == k, new[k].gather(at // 3, axis=2), word)
        ttgl.store(p_state + i * 8, word, mask=(half == 0)[:, None, None])


@gluon.jit
def _conv_program(
    x,
    w,
    p_state,
    out,
    has_state,
    row,
    seq_len,
    stride_x,
    stride_out,
    NORM: ttgl.constexpr,
    EPS: ttgl.constexpr,
    R: ttgl.constexpr,
):
    """Tokens ``row`` .. row + 2 R - 1 of a sequence, whose rows start at ``x`` and ``out``."""
    TILE: ttgl.constexpr = ttgl.BlockedLayout(
        [1, 1, 8], [2, 16, 1], [1, 1, 1], [2, 1, 0]
    )
    f32: ttgl.constexpr = ttgl.float32
    dt: ttgl.constexpr = x.dtype.element_ty
    half = ttgl.arange(0, 2, layout=ttgl.SliceLayout(1, ttgl.SliceLayout(2, TILE)))
    g = ttgl.arange(0, 16, layout=ttgl.SliceLayout(0, ttgl.SliceLayout(2, TILE)))
    c = ttgl.arange(0, 8, layout=ttgl.SliceLayout(0, ttgl.SliceLayout(1, TILE)))
    channel = g[None, :, None] * 8 + c[None, None, :]
    first = row + half * R

    history = ()
    for i in ttgl.static_range(R + 3):
        at = first - 3 + i
        ok = (at >= 0) & (at < seq_len)
        at = ttgl.where(ok, at, 0).to(ttgl.int64)
        history += (
            ttgl.load(
                x + at[:, None, None] * stride_x + channel,
                mask=ok[:, None, None],
                other=0.0,
            ),
        )
    words = ()
    for i in ttgl.static_range(4):
        words += (
            ttgl.load(
                w
                + (half * 0)[:, None, None]
                + g[None, :, None] * 32
                + (i * 8 + c)[None, None, :]
            ),
        )
    b_w = ()
    for j in ttgl.static_range(4):
        b_w += (_pick(words, j, 4, TILE),)
    h_0, h_1, h_2 = history[0], history[1], history[2]
    if row == 0:
        p_words = (
            p_state
            + (half * 0)[:, None, None]
            + g[None, :, None] * 24
            + c[None, None, :]
        )
        words_s = ()
        for i in ttgl.static_range(3):
            words_s += (ttgl.load(p_words + i * 8, mask=has_state, other=0.0),)
        old = ()
        for j in ttgl.static_range(3):
            old += (_pick(words_s, j, 3, TILE),)
        tail = ()
        for j in ttgl.static_range(3):
            last = seq_len - 3 + j
            p_x = x + ttgl.where(last >= 0, last, 0).to(ttgl.int64) * stride_x
            tail += (ttgl.load(p_x + (half * 0)[:, None, None] + channel),)
        _update_state(p_words, old, tail, seq_len, half, TILE)
        before = (half == 0)[:, None, None]
        h_0 = ttgl.where(before, old[0], h_0)
        h_1 = ttgl.where(before, old[1], h_1)
        h_2 = ttgl.where(before, old[2], h_2)

    h = (h_0, h_1, h_2)
    for r in ttgl.static_range(R):
        h += (history[r + 3],)
        acc = ttgl.zeros([2, 16, 8], f32, TILE)
        for j in ttgl.static_range(4):
            acc += h[r + j].to(f32) * b_w[j].to(f32)
        root = ttgl.rsqrt(1 + ttgl.exp(-acc))
        y = acc * root * root
        if NORM:
            var = ttgl.sum(ttgl.sum(y * y, axis=2), axis=1)
            y *= ttgl.rsqrt(var + EPS)[:, None, None]
        at = first + r
        ttgl.store(
            out + at.to(ttgl.int64)[:, None, None] * stride_out + channel,
            y.to(dt),
            mask=(at < seq_len)[:, None, None],
        )


@gluon.jit
def _gate_program(
    a,
    b,
    A_log,
    dt_bias,
    g_out,
    beta_out,
    row,
    seq_len,
    stride_ab,
    H: ttgl.constexpr,
    GH: ttgl.constexpr,
    BT: ttgl.constexpr,
    THRESHOLD: ttgl.constexpr,
):
    """g summed over the chunk's tokens and beta: a thread holds ROWS tokens of one head."""
    PARTS: ttgl.constexpr = 32 // GH
    ROWS: ttgl.constexpr = BT // PARTS
    TILE: ttgl.constexpr = ttgl.BlockedLayout(
        [1, ROWS, 1], [PARTS, 1, GH], [1, 1, 1], [2, 1, 0]
    )
    f32: ttgl.constexpr = ttgl.float32
    part = ttgl.arange(0, PARTS, layout=ttgl.SliceLayout(1, ttgl.SliceLayout(2, TILE)))
    t = ttgl.arange(0, ROWS, layout=ttgl.SliceLayout(0, ttgl.SliceLayout(2, TILE)))
    head = ttgl.arange(0, GH, layout=ttgl.SliceLayout(0, ttgl.SliceLayout(1, TILE)))
    at = row + part[:, None, None] * ROWS + t[None, :, None]
    ok = at < seq_len
    at = at.to(ttgl.int64)
    b_a = ttgl.load(a + at * stride_ab + head[None, None, :], mask=ok, other=0.0)
    b_b = ttgl.load(b + at * stride_ab + head[None, None, :], mask=ok, other=0.0)
    x = b_a.to(f32) + ttgl.load(dt_bias + head).to(f32)[None, None, :]
    softplus = ttgl.where(x <= THRESHOLD, ttgl.log(1 + ttgl.exp(x)), x)
    y = -ttgl.exp(ttgl.load(A_log + head).to(f32))[None, None, :] * softplus
    root = ttgl.rsqrt(1 + ttgl.exp(-b_b.to(f32)))
    p = at * H + head[None, None, :]
    ttgl.store(beta_out + p, (root * root).to(b.dtype.element_ty).to(f32), mask=ok)
    y = ttgl.where(ok, y, 0.0)
    # Prefix sums inside a thread by doubling, then the parts before it.
    i = ttgl.zeros([PARTS, ROWS, GH], ttgl.int32, TILE) + t[None, :, None]
    for s in ttgl.static_range(6):
        if (1 << s) < ROWS:
            shifted = y.gather(ttgl.maximum(i - (1 << s), 0), axis=1)
            y += ttgl.where(i >= (1 << s), shifted, 0.0)
    ends = ttgl.where(i == ROWS - 1, y, 0.0)
    for before in ttgl.static_range(PARTS - 1):
        end = ttgl.where((part == before)[:, None, None], ends, 0.0)
        total = ttgl.sum(ttgl.sum(end, axis=1), axis=0)
        y += ttgl.where((part > before)[:, None, None], total[None, None, :], 0.0)
    ttgl.store(g_out + p, y, mask=ok)


@gluon.jit
def _prologue_kernel(
    x,
    w,
    conv_states,
    has_state,
    slots,
    a,
    b,
    A_log,
    dt_bias,
    q_out,
    k_out,
    v_out,
    g_out,
    beta_out,
    cu_seqlens,
    chunk_indices,
    stride_x,
    stride_state,
    stride_ab,
    HK: ttgl.constexpr,
    HV: ttgl.constexpr,
    D: ttgl.constexpr,
    R: ttgl.constexpr,
    GH: ttgl.constexpr,
    BT: ttgl.constexpr,
    EPS: ttgl.constexpr,
    THRESHOLD: ttgl.constexpr,
):
    chunk = ttgl.program_id(0)
    head = ttgl.program_id(1)
    part = ttgl.program_id(2)
    i_n = ttgl.load(chunk_indices + chunk * 2).to(ttgl.int32)
    row = ttgl.load(chunk_indices + chunk * 2 + 1).to(ttgl.int32) * BT + part * (2 * R)
    bos = ttgl.load(cu_seqlens + i_n).to(ttgl.int32)
    seq_len = ttgl.load(cu_seqlens + i_n + 1).to(ttgl.int32) - bos
    # A captured graph pads the chunk table with a chunk past the first sequence.
    if row >= seq_len:
        return
    bos = bos.to(ttgl.int64)
    if head >= 2 * HK + HV:
        if part == 0:
            h0 = (head - 2 * HK - HV) * GH
            _gate_program(
                a + bos * stride_ab + h0,
                b + bos * stride_ab + h0,
                A_log + h0,
                dt_bias + h0,
                g_out + bos * HV + h0,
                beta_out + bos * HV + h0,
                row,
                seq_len,
                stride_ab,
                HV,
                GH,
                BT,
                THRESHOLD,
            )
    else:
        slot = ttgl.load(slots + i_n).to(ttgl.int64)
        # No slot: the padded request of an idle data-parallel rank. As in the Triton
        # convolution its rows stay unwritten; -1 is the last slot of the layer before.
        if slot < 0:
            return
        channel = head * D
        x += bos * stride_x + channel
        w += channel * 4
        p_state = conv_states + slot * stride_state + channel * 3
        old = ttgl.load(has_state + i_n) != 0
        if head < 2 * HK:
            out = q_out
            if head >= HK:
                out = k_out
            out += bos * (HK * D) + (head % HK) * D
            _conv_program(
                x, w, p_state, out, old, row, seq_len, stride_x, HK * D, True, EPS, R
            )
        else:
            out = v_out + bos * (HV * D) + (head - 2 * HK) * D
            _conv_program(
                x, w, p_state, out, old, row, seq_len, stride_x, HV * D, False, EPS, R
            )


def launch(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_states: torch.Tensor,
    has_initial_state: torch.Tensor,
    cache_indices: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    key_heads: int,
    value_heads: int,
) -> tuple[torch.Tensor, ...]:
    """(q, k, v, g, beta) as the delta rule takes them: q and k normalized, [1, T, heads,
    HEAD_DIM]; g summed inside each chunk, [1, T, value heads]. Rows of no sequence stay
    unwritten."""
    tokens = x.shape[0]
    q, k = (x.new_empty(1, tokens, key_heads, HEAD_DIM) for _ in range(2))
    v = x.new_empty(1, tokens, value_heads, HEAD_DIM)
    g, beta = (
        x.new_empty(1, tokens, value_heads, dtype=torch.float32) for _ in range(2)
    )
    heads = 2 * key_heads + value_heads + value_heads // GATE_HEADS
    _prologue_kernel[(len(chunk_indices), heads, CHUNK // TOKENS)](
        x,
        weight,
        conv_states,
        has_initial_state,
        cache_indices,
        a,
        b,
        A_log,
        dt_bias,
        q,
        k,
        v,
        g,
        beta,
        cu_seqlens,
        chunk_indices,
        x.stride(0),
        conv_states.stride(0),
        a.stride(0),
        HK=key_heads,
        HV=value_heads,
        D=HEAD_DIM,
        R=TOKENS // 2,
        GH=GATE_HEADS,
        BT=CHUNK,
        EPS=EPS,
        THRESHOLD=SOFTPLUS_THRESHOLD,
        num_warps=1,
    )
    return q, k, v, g, beta
