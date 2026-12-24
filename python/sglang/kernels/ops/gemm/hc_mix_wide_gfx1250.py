"""The reduce and the up projection of ``hc_mix_opt`` in one launch, for the wide decode steps
of Qwen3.8-Flash-Next on gfx1250 (from 20 rows: 5 requests in the target verify).

``hc_mix_opt`` runs a site in three launches: down (split K), reduce (the 20 split partials to
t = SiLU(sum / 4), the norms and the inject logits) and up. The reduce computes for a few tenths
of a microsecond, but as a launch of its own it costs a start, an issue and an L2 round trip, and
the up projection's cold weights are not asked for before it has ended. Here both run in one grid:

* programs ``[0, n_red)`` reduce. They wait for nobody: they load partials that the launch before
  has written, and publish t with device-scope stores.
* the other programs project up, ``HS / 16`` for each block of ``16 ROW_TILES`` rows. Waves 0 to 3 ask for their weights (four output
  columns of all four streams, the whole K = 320 in registers) and for the residual right away.
  Waves 4 to 7 poll t with device-scope loads, stage it in LDS and meet the others at the
  program's only barrier. Up to one row block the up weights are read once a site.

The hand-off needs no flag, no fence and no reset. t goes into cells of ``part`` that the down
launch before has just set to zero: its inject block writes 64 columns but there are 4 inject
rows, and the Tensor Data Mover returns zero for the rows past them. A 32-bit word of two BF16
values that is zero is "not there yet"; the reducer writes the pair (0, 0) as (-0, -0), which
gives the same products. Every word is checked on its own, so the order in which the stores
arrive does not matter. A residual that is not finite makes these cells NaN, which reads as
"there": such a row's output is NaN either way.

No order of dispatch is assumed. The launch is taken only if all of its programs can be on the
GPU at once (``fits``), so the reducers run whether they start first or last; and they wait for
nobody, so they also end when another queue holds a part of the GPU for a while.

A poll ends after ``POLL_LIMIT`` rounds at the latest. Words that are missing then become NaN: the
launch ends, and the failure shows in the output.

Operations and their order are those of the kernels it replaces: the outputs have the same bits.
"""

import functools

import torch

HC, HS, R, SPB = 4, 2560, 320, 5
S = HC * SPB  # splits of the down projection
BLOCK_N = 64  # N block of the down kernel; ``part`` has R columns and one more block
NP = R + BLOCK_N
G_COL = R  # the inject partials, HC columns
# t of 64 columns (32 words) goes into the zero half of the inject block.
MAIL_COL = R + BLOCK_N // 2
MIN_ROWS, MAX_ROWS = 20, 96

WAVE = 32
UP_WAVES = 4  # up projection waves of a program, and as many that wait for t
UP_COLS = 4  # output columns of an up wave (x 4 streams = the 16 weight rows of a WMMA)
UP_PROGRAMS = HS // (UP_WAVES * UP_COLS)
# A lane reduces 4 columns: 80 lanes a row, and one for the inject logits.
T_QUADS = R // 4
# Words a row of t takes in LDS (4 more keep the lanes off one bank).
T_PITCH = R // 2 + 4
# Rounds. Each is a round trip to the L2, so this is tens of milliseconds.
POLL_LIMIT = 1 << 15
NOT_THERE, ZERO_PAIR, NAN_PAIR = 0, -0x7FFF8000, 0x7FC07FC0
# A word index past every buffer: the load returns zero, without traffic.
OOB = 0x7FFFFFF0 // 4

CFG = dict(
    # s_sleep units (64 clocks) between the start of a program and its first poll. Loads of a
    # program return in order: a first poll that is too early comes back empty behind the weights.
    # Measured with the real weights of all sites, 24 rows: 0 is slower than three launches, 32 best.
    POLL_DELAY=32,
    # 16-row tiles an up program holds. One program with all of 33 to 48 rows (three tiles) is
    # slower than the reduce and the up kernel on their own.
    ROW_TILES=2,
    # Programs of a launch, for one and for more row blocks: with more, the reducers take two
    # waves each.
    MAX_GRID=(256, 512),
)
# Programs a WGP holds at least: eight waves of at most 144 VGPRs each (a SIMD has 1024 or more,
# so seven such waves; a WGP has four SIMDs) and 21.5 KB of the 320 KB LDS.
PROGRAMS_PER_WGP = 3


@functools.lru_cache(maxsize=1)
def available() -> bool:
    try:
        import aiter.ops.flydsl.kernels.buffer_ops  # noqa: F401
        import aiter.ops.flydsl.kernels.tensor_shim  # noqa: F401
        import flydsl.compiler  # noqa: F401
    except ImportError:
        return False
    return True


@functools.lru_cache(maxsize=None)
def fits(device_index: int, rows: int) -> bool:
    """Whether every program can be resident at once. A compute partition or a smaller part has
    fewer WGPs: then programs that wait for t could keep the ones that make it from starting.
    One row block keeps to one program a WGP."""
    count = torch.cuda.get_device_properties(device_index).multi_processor_count
    blocks = row_blocks(rows)
    limit = count if blocks == 1 else PROGRAMS_PER_WGP * count
    return grid_of(rows)[0] + UP_PROGRAMS * blocks <= limit


def supported(x, w_up, norm_weight, inject_weight, hc, hs, spb, block_n) -> bool:
    """The rows and shapes the kernel is written for (``hc_mix_opt`` has checked its own)."""
    return (
        MIN_ROWS <= x.shape[0] <= MAX_ROWS
        and inject_weight is not None  # its block of ``part`` holds the hand-off
        and (hc, hs, spb, block_n) == (HC, HS, SPB, BLOCK_N)
        and tuple(w_up.shape) == (HC * HS, R)
        and x.dtype == w_up.dtype == norm_weight.dtype == torch.bfloat16
        and x.stride(0) % 2 == 0
        and all(t.data_ptr() % 4 == 0 for t in (x, w_up, norm_weight))
        and available()
        and fits(x.get_device(), x.shape[0])
    )


def row_blocks(rows: int) -> int:
    return -(-rows // (16 * CFG["ROW_TILES"]))


def grid_of(rows: int) -> tuple[int, int]:
    """(reduce programs, waves that work in each)."""
    lanes = rows * (T_QUADS + 1)
    one = -(-lanes // WAVE)
    blocks = row_blocks(rows)
    if one + UP_PROGRAMS * blocks <= CFG["MAX_GRID"][blocks > 1]:
        return one, 1
    return -(-lanes // (2 * WAVE)), 2


@functools.lru_cache(maxsize=None)
def _launcher(row_tiles: int, rows_16: bool, eps: float, poll_delay: int):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels import buffer_ops as bo
    from flydsl._mlir.dialects import llvm
    from flydsl.expr import const_expr
    from flydsl.expr import math as fmath
    from flydsl.expr import range_constexpr, rocdl
    from flydsl.expr.typing import T, as_ir_value

    # Cache policy: device scope, the L2 is the first cache that may answer.
    DEV = 2 << 3
    ROWS_P = 16 * row_tiles
    N_POLL = ROWS_P * (R // 8) // (UP_WAVES * WAVE)  # b128 loads a polling lane holds
    N_RSTD = -(-ROWS_P * HC // (UP_WAVES * WAVE))
    STEPS = R // 32

    @fx.struct
    class Lds:
        t: fx.Array[fx.Int32, ROWS_P * T_PITCH, 16]
        rstd: fx.Array[fx.Float32, ROWS_P * HC, 16]

    def rsrc(addr, nbytes):
        return bo.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)

    def load(r, word, n, dtype=None, cm=0):
        v = bo.buffer_load(
            r, word, vec_width=n, dtype=dtype or T.i32, cache_modifier=cm
        )
        return fx.Vector(v) if n > 1 else v

    def uniform(v):
        return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v)))

    def opaque(v):
        # One address register for all loads of a matrix: LLVM folds the constants added to it
        # into the instructions' offsets if it cannot see through it and knows it cannot wrap.
        return (
            fx.Int32(
                llvm.inline_asm(
                    T.i32,
                    [fx.Int32(v).ir_value()],
                    "v_mov_b32 $0, $1",
                    "=v,v",
                    has_side_effects=True,
                )
            )
            & 0x1FFFFFFF
        )

    def keep_order():
        # Loads above stay above: LLVM otherwise puts each next to its use.
        llvm.inline_asm(None, [], "", "~{memory}", has_side_effects=True)

    def lds_barrier():
        # For LDS only: gpu.barrier() would wait for the wave's global loads (the weights) too.
        rocdl.s_wait_dscnt(0)
        rocdl.s_barrier_signal(-1)
        rocdl.s_barrier_wait(-1)

    def lo_hi(w):
        w = fx.Int32(w)
        return (w << 16).bitcast(fx.Float32), (w & -65536).bitcast(fx.Float32)

    def quad(v):
        """Two words -> four BF16 values as f32."""
        a, b = lo_hi(v[0])
        c, d = lo_hi(v[1])
        return [a, b, c, d]

    def pair(a, b):
        v = fx.Vector.from_elements([a, b], fx.Float32).to(fx.BFloat16)
        return v.bitcast(fx.Int32)[0]

    def bf16(a):
        return fx.Float32(fx.Float32(a).to(fx.BFloat16))

    def sigmoid(v):
        e = fx.Float32(rocdl.exp2(T.f32, (v * -1.4426950408889634).ir_value()))
        return fx.Float32(1.0) / (e + 1.0)

    def rstd_of(tot):
        q = tot / fx.Float32(float(HS)) + eps
        return fx.Float32(rocdl.rsq(T.f32, q.ir_value()))

    def branch_sum(e, b):
        """A stream's sum of squares, in the order of the reduce kernel. That is two kernels:
        Triton compiles row counts that are multiples of 16 on their own, with another layout.
        Over 32 slots it adds split = a + 4 w + 16 i first over i, then a ^ 2, a ^ 1 and w;
        for multiples of 16 split = a + 8 w over a ^ 4, a ^ 2, a ^ 1 and w."""
        if rows_16 and b in (0, 2):
            return ((e[0] + e[4]) + e[2]) + (e[1] + e[3])
        if b == 0:
            return ((e[0] + e[2]) + (e[1] + e[3])) + e[4]
        if b == 1:
            return (e[3] + e[4]) + (e[1] + (e[0] + e[2]))
        if b == 2:
            return (e[0] + e[1]) + ((e[2] + e[4]) + e[3])
        return ((e[1] + e[3]) + (e[2] + e[4])) + e[0]

    @flyc.jit
    def reduce_program(r_part, r_ss, r_g, rows, red_waves, bid, tid, wave):
        if wave < red_waves:
            i = bid * (red_waves * WAVE) + tid
            row = i // (T_QUADS + 1)
            q = i - row * (T_QUADS + 1)
            live = row < rows
            cell = opaque(live.select(row, 0))
            sq = [
                fx.Float32(load(r_ss, live.select(cell + rows * s, OOB), 1, T.f32))
                for s in range(S)
            ]
            col = q * 4  # the last lane of a row: the inject partials (G_COL)
            p = [
                load(r_part, live.select((cell + rows * s) * NP + col, OOB), 4, T.f32)
                for s in range(S)
            ]
            rstd = [
                rstd_of(branch_sum(sq[b * SPB : (b + 1) * SPB], b)) for b in range(HC)
            ]
            sc = [rstd[s // SPB] for s in range(S)]
            ts, gs = [], []
            for e in range_constexpr(4):
                f = [
                    fmath.fma(p[k][e], sc[k], p[k + 1][e] * sc[k + 1])
                    for k in range(0, S, 2)
                ]
                a = ((f[0] + f[1]) + (f[2] + f[3])) + ((f[4] + f[5]) + (f[6] + f[7]))
                a = (a + (f[8] + f[9])) * (1.0 / HC)
                ts.append(a * sigmoid(a))
                u = [
                    fmath.fma(p[k][e], sc[k], p[k + 16][e] * sc[k + 16])
                    if k + 16 < S
                    else p[k][e] * sc[k]
                    for k in range(16)
                ]
                v = [(u[k] + u[k + 2]) + (u[k + 1] + u[k + 3]) for k in range(0, 16, 4)]
                gs.append((v[0] + v[2]) + (v[1] + v[3]))
            words = [pair(ts[0], ts[1]), pair(ts[2], ts[3])]
            words = [(w == NOT_THERE).select(fx.Int32(ZERO_PAIR), w) for w in words]
            if live & (q < T_QUADS):
                chunk = q // 16
                bo.buffer_store(
                    fx.Vector.from_elements(words, fx.Int32),
                    r_part,
                    (chunk * rows + row) * NP + MAIL_COL + (q - chunk * 16) * 2,
                    cache_modifier=DEV,
                )
            if live & (q == T_QUADS):
                bo.buffer_store(fx.Vector.from_elements(gs, fx.Float32), r_g, row * HC)

    @flyc.jit
    def poll(load_all, missing):
        """``load_all(None)`` until nothing is ``missing``, at most POLL_LIMIT rounds."""
        v = load_all(None)
        n = fx.Int32(0)
        while missing(v) & (n < POLL_LIMIT):
            rocdl.s_sleep(1)
            v = load_all(v)
            n = n + 1
        return v

    @flyc.jit
    def stage_program(lds_t, lds_rstd, r_part, r_ss, rows, row0, lane_id):
        # The norms of the rows, from the sums of squares (as the reducers take them).
        items = [lane_id + i * (UP_WAVES * WAVE) for i in range(N_RSTD)]
        sqs = []
        for it in items:
            row, b = row0 + it // HC, it % HC
            live = row < rows
            sqs.append(
                [
                    fx.Float32(
                        load(
                            r_ss,
                            live.select((b * SPB + s) * rows + row, OOB),
                            1,
                            T.f32,
                        )
                    )
                    for s in range(SPB)
                ]
            )
        for it, sq in zip(items, sqs):
            b = it % HC
            tot = branch_sum(sq, 0)
            for bb in range_constexpr(1, HC):
                tot = (b == bb).select(branch_sum(sq, bb), tot)
            if it < ROWS_P * HC:
                fx.ptr_store(rstd_of(tot), lds_rstd + it)
        if const_expr(poll_delay > 0):
            rocdl.s_sleep(poll_delay)
        # t: item (row, 8 columns), one b128 each.
        its = [lane_id + i * (UP_WAVES * WAVE) for i in range(N_POLL)]
        rws = [it // (R // 8) for it in its]
        qs = [it - rw * (R // 8) for it, rw in zip(its, rws)]
        lives = [row0 + rw < rows for rw in rws]
        words = [
            ((q // 8) * rows + row0 + rw) * NP + MAIL_COL + (q % 8) * 4
            for q, rw in zip(qs, rws)
        ]

        def there(v, k):
            ok = v[4 * k] != NOT_THERE
            for e in range_constexpr(1, 4):
                ok = ok & (v[4 * k + e] != NOT_THERE)
            return ok

        def load_all(prev):
            # Only what is missing is loaded again; all loads go out before the first select.
            got, dones = [], []
            for k in range_constexpr(N_POLL):
                off = lives[k].select(words[k], OOB)
                if const_expr(prev is not None):
                    done = there(prev, k)
                    off = done.select(OOB, off)
                    dones.append(done)
                got.append(load(r_part, off, 4, cm=DEV))
            if const_expr(prev is None):
                out = [g[e] for g in got for e in range(4)]
            else:
                keep_order()
                out = [
                    dones[k].select(prev[4 * k + e], got[k][e])
                    for k in range(N_POLL)
                    for e in range(4)
                ]
            return fx.Vector.from_elements(out, fx.Int32)

        def missing(v):
            m = lives[0] & ~there(v, 0)
            for k in range_constexpr(1, N_POLL):
                m = m | (lives[k] & ~there(v, k))
            return m

        got = poll(load_all, missing)
        for k in range_constexpr(N_POLL):
            ws = [
                lives[k].select(
                    (got[4 * k + e] == NOT_THERE).select(
                        fx.Int32(NAN_PAIR), got[4 * k + e]
                    ),
                    fx.Int32(0),
                )
                for e in range(4)
            ]
            fx.ptr_store(
                fx.Vector.from_elements(ws, fx.Int32),
                lds_t + (rws[k] * T_PITCH + qs[k] * 4),
            )

    @flyc.jit
    def up_wave(
        lds_t,
        lds_rstd,
        r_w,
        r_x,
        r_n,
        r_out,
        rows,
        stride_x,
        stride_out,
        row0,
        u,
        wave,
        lane,
    ):
        # Lane (n, h): rows n + 16 ct of streams 2 h (accumulators 0 to 3) and 2 h + 1 (4 to 7),
        # output columns j0 to j0 + 3.
        n, h = lane % 16, lane // 16
        j0 = (u * UP_WAVES + wave) * UP_COLS
        # Of the 32 K of a WMMA step a lane holds 8 h to 8 h + 7 and 8 h + 16 to 8 h + 23, as
        # in the up kernel this replaces: the instruction's sum has the same order.
        at = opaque(((n // 4) * HS + j0 + n % 4) * (R // 2) + h * 4)
        w = [
            [load(r_w, at + 16 * k, 4), load(r_w, at + 16 * k + 8, 4)]
            for k in range(STEPS)
        ]
        brs = [h * 2, h * 2 + 1]
        nw = [load(r_n, (b * HS + j0) // 2, 2) for b in brs]
        ts = [n + 16 * ct for ct in range(row_tiles)]
        xs = [
            [
                load(
                    r_x,
                    (row0 + t < rows).select(
                        ((row0 + t) * stride_x + b * HS + j0) // 2, OOB
                    ),
                    2,
                )
                for b in brs
            ]
            for t in ts
        ]
        lds_barrier()
        v4 = T.vec(4, T.i32)
        b_ops = [
            [
                [
                    fx.Vector(
                        fx.ptr_load(
                            lds_t + (t * T_PITCH + 16 * k + h * 4 + 8 * e),
                            result_type=v4,
                        )
                    )
                    for e in range(2)
                ]
                for t in ts
            ]
            for k in range(STEPS)
        ]
        rstd = [
            [fx.Float32(fx.ptr_load(lds_rstd + (t * HC + b))) for b in brs] for t in ts
        ]
        keep_order()

        def operand(two):
            return two[0].shuffle(two[1], list(range(8))).bitcast(fx.BFloat16)

        acc = [fx.Vector.filled(8, 0.0, fx.Float32) for _ in ts]
        for k in range_constexpr(STEPS):
            a = operand(w[k])
            for ct in range_constexpr(row_tiles):
                acc[ct] = fx.Vector(
                    rocdl.wmma_f32_16x16x32_bf16_(
                        T.vec(8, T.f32),
                        as_ir_value(a),
                        as_ir_value(operand(b_ops[k][ct])),
                        as_ir_value(acc[ct]),
                    )
                )
        scale = [[v + 1.0 for v in quad(nw[i])] for i in range(2)]
        for ct in range_constexpr(row_tiles):
            xq = [quad(xs[ct][i]) for i in range(2)]
            out = []
            for e in range_constexpr(UP_COLS):
                part = []
                for i in range_constexpr(2):
                    xn = bf16((xq[i][e] * rstd[ct][i]) * scale[i][e])
                    gate = sigmoid(acc[ct][4 * i + e])
                    # Stream b + 2 comes from the wave's other half.
                    far = (gate * xn).shuffle_xor(fx.Int32(16), fx.Int32(WAVE))
                    part.append(fmath.fma(gate, xn, far))
                out.append((part[0] + part[1]) * (1.0 / HC))
            if (h == 0) & (row0 + ts[ct] < rows):
                bo.buffer_store(
                    fx.Vector.from_elements(
                        [pair(out[0], out[1]), pair(out[2], out[3])], fx.Int32
                    ),
                    r_out,
                    ((row0 + ts[ct]) * stride_out + j0) // 2,
                )

    @flyc.kernel(name=f"hc_mix_wide_reduce_up_{ROWS_P}{'_full' if rows_16 else ''}")
    def kernel(
        part: fx.Int64,
        ss: fx.Int64,
        g: fx.Int64,
        w_up: fx.Int64,
        x: fx.Int64,
        norm_w: fx.Int64,
        out: fx.Int64,
        rows: fx.Int32,
        stride_x: fx.Int32,
        stride_out: fx.Int32,
        n_red: fx.Int32,
        red_waves: fx.Int32,
    ):
        bid = fx.Int32(fx.block_idx.x)
        tid = fx.Int32(fx.thread_idx.x)
        wave = uniform(tid // WAVE)
        lds = fx.SharedAllocator().allocate(Lds).peek()
        lds_t, lds_rstd = lds.t.ptr, lds.rstd.ptr
        # The buffers' real sizes: an access past one is dropped by the hardware.
        r_part = rsrc(part, fx.Int64(rows) * (S * NP * 4))
        r_ss = rsrc(ss, fx.Int64(rows) * (S * 4))
        if bid < n_red:
            reduce_program(
                r_part,
                r_ss,
                rsrc(g, fx.Int64(rows) * (HC * 4)),
                rows,
                red_waves,
                bid,
                tid,
                wave,
            )
        else:
            u = bid - n_red
            block = (u * 205) >> 15  # u // UP_PROGRAMS, for u < 960
            row0 = block * ROWS_P
            if wave < UP_WAVES:
                up_wave(
                    lds_t,
                    lds_rstd,
                    rsrc(w_up, HC * HS * R * 2),
                    rsrc(x, (fx.Int64(rows - 1) * fx.Int64(stride_x) + HC * HS) * 2),
                    rsrc(norm_w, HC * HS * 2),
                    rsrc(out, (fx.Int64(rows - 1) * fx.Int64(stride_out) + HS) * 2),
                    rows,
                    stride_x,
                    stride_out,
                    row0,
                    u - block * UP_PROGRAMS,
                    wave,
                    tid % WAVE,
                )
            else:
                stage_program(
                    lds_t, lds_rstd, r_part, r_ss, rows, row0, tid - UP_WAVES * WAVE
                )
                lds_barrier()

    @flyc.jit
    def launch(
        part: fx.Int64,
        ss: fx.Int64,
        g: fx.Int64,
        w_up: fx.Int64,
        x: fx.Int64,
        norm_w: fx.Int64,
        out: fx.Int64,
        rows: fx.Int32,
        stride_x: fx.Int32,
        stride_out: fx.Int32,
        n_red: fx.Int32,
        red_waves: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            part,
            ss,
            g,
            w_up,
            x,
            norm_w,
            out,
            rows,
            stride_x,
            stride_out,
            n_red,
            red_waves,
        ).launch(
            grid=(fx.Int64(grid), 1, 1),
            block=(2 * UP_WAVES * WAVE, 1, 1),
            stream=stream,
        )

    return launch


def launch_reduce_up(part, ss, g, w_up, x, norm_weight, out, eps: float) -> None:
    """``part`` [S, M, NP] and ``ss`` [S, M] as ``hc_mix_opt``'s down launch, the one right
    before this one, has written them -> the mixed rows ``out`` and the inject logits ``g``."""
    import flydsl.expr as fx
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    m = x.shape[0]
    assert MIN_ROWS <= m <= MAX_ROWS
    assert tuple(part.shape) == (S, m, NP) and tuple(ss.shape) == (S, m)
    assert part.is_contiguous() and ss.is_contiguous() and g.is_contiguous()
    n_red, red_waves = grid_of(m)
    _run_compiled(
        _launcher(CFG["ROW_TILES"], m % 16 == 0, float(eps), int(CFG["POLL_DELAY"])),
        *(int(t.data_ptr()) for t in (part, ss, g, w_up, x, norm_weight, out)),
        m,
        int(x.stride(0)),
        int(out.stride(0)),
        n_red,
        red_waves,
        n_red + UP_PROGRAMS * row_blocks(m),
        fx.Stream(torch.cuda.current_stream(x.device).cuda_stream),
    )
