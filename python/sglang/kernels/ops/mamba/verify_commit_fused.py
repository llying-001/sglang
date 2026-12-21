"""One-launch commit of a speculative verify's recurrent state.

After a target verify accepts a prefix of the draft chain, the accepted step of
every per-step scratch buffer is rolled into its persistent pool:

* GDN SSM state: replayed from the lossless ``(u, k, g)`` tuples
  (``_reconstruct_ssm_from_tuples``) or copied from the per-step snapshots
  (``fused_mamba_state_scatter_with_mask``),
* GDN conv windows (``fused_conv_window_scatter_multi``),
* PLE short-conv state and n-gram context
  (``fused_mamba_state_scatter_with_mask``),

each for the accepted step and, with mamba radix tracking, for the
interval-crossing step into the track slot. The stock path is one launch per
buffer and index set plus the index casts in front of each (24 launches per
step for Qwen4-Exp). ``fused_verify_commit`` runs all of them in one launch:

* the grid is the concatenation of the tasks' program ranges; a program finds
  its task in a pointer table (``make_ptr_table``), as
  ``fused_conv_window_scatter_multi`` does,
* a program serves the accept set and the track set of its tile, so the track
  set costs no programs on the steps that cross no interval,
* the index tensors are read in the integer type they arrive in.

Every task writes exactly the bytes its stock kernel writes: the copies move
raw words, and the tuple replay runs the stock ``_decay_rank1_update`` chain
per element (the accept and the track state are prefixes of the same chain).
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.memory.ptr_table import make_ptr_table

# Pointer-table columns of one copy task.
_SRC, _DST, _ELEM, _S_L, _S_R, _S_S, _S_D, _S_W, _D_L, _D_R = range(10)
_START, _LAST_AXIS, _LAYERS, _BLOCKS, _SRC_ROWS, _SRC_STEPS, _DST_ROWS = range(10, 17)
# Wide enough for the replay row: programs per request, slot counts, 19 strides.
_META_COLS = 24
_MAX_TASKS = 8
# Elements a copy program moves per iteration, and iterations per program: small
# entries (conv windows, PLE state) keep one block per program like the stock
# kernels; large ones (SSM snapshots) run up to _MAX_CHUNK blocks per program.
_BLOCK = 1024
_MAX_CHUNK = 32
_CHUNK_PROGRAMS = 64
# Blocks a contiguous copy moves per loop iteration (measured on MI455: wider
# iterations are slower, 36.7 vs 19.5 us for the Qwen4-Exp snapshot commit at 8).
_WIDE = 1


@triton.jit
def _mul_rn_f32(left, right):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [left, right],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _fma_rn_f32(left, right, addend):
    return tl.inline_asm_elementwise(
        "fma.rn.f32 $0, $1, $2, $3;",
        "=f,f,f,f",
        [left, right, addend],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _decay_rank1_update(h, e, k, u, USE_PTX: tl.constexpr):
    # Same statement sequence as hybrid_linear_attn_backend._decay_rank1_update
    # (target verify's ``b_h *= exp(g); b_h += b_k * b_v``).
    if USE_PTX:
        decayed = _mul_rn_f32(h, e)
        return _fma_rn_f32(k, u, decayed)
    else:
        decayed = h * e
        return tl.fma(k, u, decayed)


@triton.jit
def _copy_range(
    src_ptr,
    dst_ptr,
    src_off,
    dst_off,
    trk_off,
    src_off_trk,
    e,
    rel,
    mask,
    do_main,
    do_trk,
    same_src,
):
    if do_main:
        data = tl.load(src_ptr + src_off + rel, mask=mask)
        tl.store(dst_ptr + dst_off + e, data, mask=mask)
        if do_trk:
            if not same_src:
                data = tl.load(src_ptr + src_off_trk + rel, mask=mask)
            tl.store(dst_ptr + trk_off + e, data, mask=mask)
    else:
        if do_trk:
            data = tl.load(src_ptr + src_off_trk + rel, mask=mask)
            tl.store(dst_ptr + trk_off + e, data, mask=mask)


@triton.jit
def _copy_entry(
    src_ptr,
    dst_ptr,
    src_off,
    dst_off,
    trk_off,
    elem_per_entry,
    start_block,
    num_blocks,
    src_dim_stride,
    src_win_stride,
    last_axis,
    do_main,
    do_trk,
    same_src,
    src_off_trk,
    BLOCK: tl.constexpr,
    WINDOWED: tl.constexpr,
    WIDE: tl.constexpr,
    WIDE_BLOCK: tl.constexpr,
):
    limit = tl.minimum(elem_per_entry, (start_block + num_blocks) * BLOCK)
    if WINDOWED:
        # an address per element: one block per iteration
        for i in range(num_blocks):
            e = (start_block + i) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
            rel = (e // last_axis) * src_dim_stride + (e % last_axis) * src_win_stride
            _copy_range(
                src_ptr,
                dst_ptr,
                src_off,
                dst_off,
                trk_off,
                src_off_trk,
                e,
                rel,
                e < limit,
                do_main,
                do_trk,
                same_src,
            )
    else:
        # contiguous: WIDE blocks per iteration, more bytes in flight per thread
        for i in range((num_blocks + WIDE - 1) // WIDE):
            e = (start_block + i * WIDE) * BLOCK + tl.arange(0, WIDE_BLOCK).to(tl.int64)
            _copy_range(
                src_ptr,
                dst_ptr,
                src_off,
                dst_off,
                trk_off,
                src_off_trk,
                e,
                e,
                e < limit,
                do_main,
                do_trk,
                same_src,
            )


@triton.jit(do_not_specialize=["num_req"])
def _fused_verify_commit_kernel(
    meta_ptr,  # int64 [NUM_TASKS + 2, META_COLS]: tasks, end row, replay row
    dst_idx_ptr,  # [R] persistent slot of each request
    step_ptr,  # [R] accepted step, < 0: nothing to commit
    trk_idx_ptr,  # [R] track slot (unread without HAS_TRACK)
    trk_step_ptr,  # [R] interval-crossing step, < 0: none
    src_row_ptr,  # [R] scratch row (unread with SRC_IS_ROW)
    num_req,
    # tuple replay operands (unread without HAS_RECON)
    ssm_ptr,
    u_ptr,
    k_ptr,
    g_ptr,
    V: tl.constexpr,
    K: tl.constexpr,
    HV: tl.constexpr,
    STEPS: tl.constexpr,
    BV: tl.constexpr,
    BK: tl.constexpr,
    NVB: tl.constexpr,
    USE_PTX: tl.constexpr,
    NUM_TASKS: tl.constexpr,
    META_COLS: tl.constexpr,
    KINDS: tl.constexpr,  # per task: element bytes, negative = windowed source
    BLOCK: tl.constexpr,
    CHUNK_PROGRAMS: tl.constexpr,
    MAX_CHUNK: tl.constexpr,
    WIDE: tl.constexpr,
    WIDE_BLOCK: tl.constexpr,
    HAS_TRACK: tl.constexpr,
    SRC_IS_ROW: tl.constexpr,
    HAS_RECON: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)

    if HAS_RECON:
        # The replay's programs lead the grid: its scalars are the table's last row.
        rrow = meta_ptr + (NUM_TASKS + 1) * META_COLS
        recon_programs = tl.load(rrow + 0) * num_req
        if pid < recon_programs:
            num_slots = tl.load(rrow + 1)
            num_cache_slots = tl.load(rrow + 2)
            s_l = tl.load(rrow + 3)
            s_slot = tl.load(rrow + 4)
            s_hv = tl.load(rrow + 5)
            s_v = tl.load(rrow + 6)
            s_k = tl.load(rrow + 7)
            cu_l = tl.load(rrow + 8)
            cu_slot = tl.load(rrow + 9)
            cu_t = tl.load(rrow + 10)
            cu_hv = tl.load(rrow + 11)
            cu_v = tl.load(rrow + 12)
            ck_l = tl.load(rrow + 13)
            ck_slot = tl.load(rrow + 14)
            ck_t = tl.load(rrow + 15)
            ck_hv = tl.load(rrow + 16)
            ck_k = tl.load(rrow + 17)
            cg_l = tl.load(rrow + 18)
            cg_slot = tl.load(rrow + 19)
            cg_t = tl.load(rrow + 20)
            cg_hv = tl.load(rrow + 21)
            tiles = HV * NVB
            per_layer = num_req * tiles
            pid_l = pid // per_layer
            rem = pid - pid_l * per_layer
            pid_r = rem // tiles
            pid2 = rem - pid_r * tiles
            hv = pid2 // NVB
            vb = pid2 % NVB
            step = tl.load(step_ptr + pid_r).to(tl.int64)
            pool = tl.load(dst_idx_ptr + pid_r).to(tl.int64)
            if SRC_IS_ROW:
                cache = pid_r
            else:
                cache = tl.load(src_row_ptr + pid_r).to(tl.int64)
            # The stock replay's validity rule, per destination.
            base_ok = (
                (pool >= 0)
                & (pool < num_slots)
                & (cache >= 0)
                & (cache < num_cache_slots)
            )
            do_main = base_ok & (step >= 0)
            if HAS_TRACK:
                trk_step = tl.load(trk_step_ptr + pid_r).to(tl.int64)
                trk = tl.load(trk_idx_ptr + pid_r).to(tl.int64)
                do_trk = base_ok & (trk_step >= 0) & (trk >= 0) & (trk < num_slots)
            else:
                trk_step = step
                trk = pool
                do_trk = do_main & (step != step)
            if do_main | do_trk:
                o_v = vb * BV + tl.arange(0, BV)
                o_k = tl.arange(0, BK)
                mv = o_v < V
                mk = o_k < K
                m = mv[:, None] & mk[None, :]
                hv_v_k = hv * s_hv + o_v[:, None] * s_v + o_k[None, :] * s_k
                s_off = pid_l * s_l + pool * s_slot + hv_v_k
                h = tl.load(ssm_ptr + s_off, mask=m, other=0.0).to(tl.float32)
                # Both destinations take a prefix of one chain: after the update
                # of step t the state is the stock replay's for step index t
                # (and the last one for any step past the block, as there). The
                # chain stops at the last step a destination takes: the replay is
                # compute bound (two fp32 ops per state element and step).
                main_at = tl.minimum(step, STEPS - 1)
                trk_at = tl.minimum(trk_step, STEPS - 1)
                last_at = tl.where(do_main, main_at, trk_at)
                if do_trk:
                    last_at = tl.maximum(last_at, trk_at)
                t_off = pid_l * s_l + trk * s_slot + hv_v_k
                for t in range(last_at + 1):
                    g = tl.load(
                        g_ptr + pid_l * cg_l + cache * cg_slot + t * cg_t + hv * cg_hv
                    ).to(tl.float32)
                    u = tl.load(
                        u_ptr
                        + pid_l * cu_l
                        + cache * cu_slot
                        + t * cu_t
                        + hv * cu_hv
                        + o_v * cu_v,
                        mask=mv,
                        other=0.0,
                    ).to(tl.float32)
                    k = tl.load(
                        k_ptr
                        + pid_l * ck_l
                        + cache * ck_slot
                        + t * ck_t
                        + hv * ck_hv
                        + o_k * ck_k,
                        mask=mk,
                        other=0.0,
                    ).to(tl.float32)
                    h = _decay_rank1_update(
                        h, tl.exp(g), k[None, :], u[:, None], USE_PTX
                    )
                    # The source slot is only stored at the chain's end or after
                    # the track store of the same state, never before a read.
                    if do_trk & (t == trk_at):
                        tl.store(
                            ssm_ptr + t_off, h.to(ssm_ptr.dtype.element_ty), mask=m
                        )
                    if do_main & (t == main_at):
                        tl.store(
                            ssm_ptr + s_off, h.to(ssm_ptr.dtype.element_ty), mask=m
                        )
            return

    # A request's programs of one task are contiguous; the table holds the
    # per-request start of each task behind the replay's programs.
    if HAS_RECON:
        copy_pid = pid - tl.load(meta_ptr + (NUM_TASKS + 1) * META_COLS) * num_req
    else:
        copy_pid = pid
    for t in tl.static_range(NUM_TASKS):
        start = tl.load(meta_ptr + t * META_COLS + 10) * num_req
        end = tl.load(meta_ptr + (t + 1) * META_COLS + 10) * num_req
        if (copy_pid >= start) & (copy_pid < end):
            elem_per_entry = tl.load(meta_ptr + t * META_COLS + 2)
            layers = tl.load(meta_ptr + t * META_COLS + 12)
            blocks = tl.load(meta_ptr + t * META_COLS + 13)
            src_rows = tl.load(meta_ptr + t * META_COLS + 14)
            src_steps = tl.load(meta_ptr + t * META_COLS + 15)
            dst_rows = tl.load(meta_ptr + t * META_COLS + 16)
            # programs of one (request, layer): ceil(blocks / chunk), as _programs
            chunk = (blocks + CHUNK_PROGRAMS - 1) // CHUNK_PROGRAMS
            chunk = tl.minimum(tl.maximum(chunk, 1), MAX_CHUNK)
            progs = (blocks + chunk - 1) // chunk
            local = copy_pid - start
            per_req = layers * progs
            pid_r = local // per_req
            rem = local - pid_r * per_req
            pid_l = rem // progs
            pid_b = rem - pid_l * progs

            step = tl.load(step_ptr + pid_r).to(tl.int64)
            dst_idx = tl.load(dst_idx_ptr + pid_r).to(tl.int64)
            if SRC_IS_ROW:
                src_idx = pid_r
            else:
                src_idx = tl.load(src_row_ptr + pid_r).to(tl.int64)
            src_ok = (src_idx >= 0) & (src_idx < src_rows)
            do_main = (
                src_ok
                & (step >= 0)
                & (step < src_steps)
                & (dst_idx >= 0)
                & (dst_idx < dst_rows)
            )
            if HAS_TRACK:
                trk_step = tl.load(trk_step_ptr + pid_r).to(tl.int64)
                trk_idx = tl.load(trk_idx_ptr + pid_r).to(tl.int64)
                do_trk = (
                    src_ok
                    & (trk_step >= 0)
                    & (trk_step < src_steps)
                    & (trk_idx >= 0)
                    & (trk_idx < dst_rows)
                )
            else:
                trk_step = step
                trk_idx = dst_idx
                do_trk = do_main & (step != step)
            if do_main | do_trk:
                c_sl = tl.load(meta_ptr + t * META_COLS + 3)
                c_sr = tl.load(meta_ptr + t * META_COLS + 4)
                c_ss = tl.load(meta_ptr + t * META_COLS + 5)
                c_sd = tl.load(meta_ptr + t * META_COLS + 6)
                c_sw = tl.load(meta_ptr + t * META_COLS + 7)
                c_dl = tl.load(meta_ptr + t * META_COLS + 8)
                c_dr = tl.load(meta_ptr + t * META_COLS + 9)
                last_axis = tl.load(meta_ptr + t * META_COLS + 11)
                src_base = pid_l * c_sl + src_idx * c_sr
                src_off = src_base + step * c_ss
                src_off_trk = src_base + trk_step * c_ss
                dst_off = pid_l * c_dl + dst_idx * c_dr
                trk_off = pid_l * c_dl + trk_idx * c_dr
                start_block = pid_b * chunk
                nblk = tl.minimum(chunk, blocks - start_block)
                same_src = trk_step == step
                src_raw = tl.load(meta_ptr + t * META_COLS + 0)
                dst_raw = tl.load(meta_ptr + t * META_COLS + 1)
                kind = KINDS[t]
                if kind == 2 or kind == -2:
                    _copy_entry(
                        src_raw.to(tl.pointer_type(tl.uint16)),
                        dst_raw.to(tl.pointer_type(tl.uint16)),
                        src_off,
                        dst_off,
                        trk_off,
                        elem_per_entry,
                        start_block,
                        nblk,
                        c_sd,
                        c_sw,
                        last_axis,
                        do_main,
                        do_trk,
                        same_src,
                        src_off_trk,
                        BLOCK,
                        kind < 0,
                        WIDE,
                        WIDE_BLOCK,
                    )
                elif kind == 4 or kind == -4:
                    _copy_entry(
                        src_raw.to(tl.pointer_type(tl.uint32)),
                        dst_raw.to(tl.pointer_type(tl.uint32)),
                        src_off,
                        dst_off,
                        trk_off,
                        elem_per_entry,
                        start_block,
                        nblk,
                        c_sd,
                        c_sw,
                        last_axis,
                        do_main,
                        do_trk,
                        same_src,
                        src_off_trk,
                        BLOCK,
                        kind < 0,
                        WIDE,
                        WIDE_BLOCK,
                    )
                else:
                    _copy_entry(
                        src_raw.to(tl.pointer_type(tl.uint64)),
                        dst_raw.to(tl.pointer_type(tl.uint64)),
                        src_off,
                        dst_off,
                        trk_off,
                        elem_per_entry,
                        start_block,
                        nblk,
                        c_sd,
                        c_sw,
                        last_axis,
                        do_main,
                        do_trk,
                        same_src,
                        src_off_trk,
                        BLOCK,
                        kind < 0,
                        WIDE,
                        WIDE_BLOCK,
                    )


def _is_raw_index(indices: Optional[torch.Tensor]) -> bool:
    return indices is None or (
        indices.ndim == 1
        and indices.is_contiguous()
        and indices.dtype in (torch.int32, torch.int64)
    )


def _entry_contiguous(t: torch.Tensor, start_dim: int) -> bool:
    expected = 1
    for i in range(t.ndim - 1, start_dim - 1, -1):
        if t.shape[i] != 1 and t.stride(i) != expected:
            return False
        expected *= t.shape[i]
    return True


def _copy_task(dst: torch.Tensor, src: torch.Tensor) -> Optional[tuple]:
    """(kind, elem_per_entry, last_axis) of one ``dst[l, slot] = src[l, row, step]``
    copy, or None when the pair is outside what the kernel moves."""
    if (
        dst.device != src.device
        or dst.dtype != src.dtype
        or dst.element_size() not in (2, 4, 8)
        or dst.ndim < 2
        or src.ndim != dst.ndim + 1
        or dst.shape[0] != src.shape[0]
        or dst.shape[2:] != src.shape[3:]
        or dst.numel() == 0
        or src.numel() == 0
        or not _entry_contiguous(dst, 2)
    ):
        return None
    elem = 1
    for d in dst.shape[2:]:
        elem *= d
    if _entry_contiguous(src, 3):
        return dst.element_size(), elem, 1
    # The deduplicated conv windows: an overlapping [..., dim, win] view, read
    # through its last two strides (fused_conv_window_scatter_with_mask).
    if src.ndim != 5:
        return None
    return -dst.element_size(), elem, dst.shape[3]


def _programs(elem: int) -> tuple:
    blocks = triton.cdiv(elem, _BLOCK)
    chunk = min(max((blocks + _CHUNK_PROGRAMS - 1) // _CHUNK_PROGRAMS, 1), _MAX_CHUNK)
    return blocks, triton.cdiv(blocks, chunk)


class VerifyCommitPlan:
    """What stays the same between the commits of one set of buffers: the pointer
    table, the task kinds and the program counts per request. Holds addresses, so
    it is valid while the buffers it was built from are alive and unmoved."""

    __slots__ = (
        "meta",
        "kinds",
        "copy_per_req",
        "recon_per_req",
        "recon",
        "consts",
        "warps",
        "device",
    )

    def launch(
        self,
        state_indices: torch.Tensor,
        step_indices: torch.Tensor,
        track_indices: Optional[torch.Tensor] = None,
        track_steps: Optional[torch.Tensor] = None,
        src_rows: Optional[torch.Tensor] = None,
    ) -> bool:
        """One commit; False (nothing launched) for index tensors the kernel does
        not read raw: each must be 1-D contiguous int32 / int64 on the device."""
        num_req = step_indices.shape[0]
        if num_req == 0:
            return True
        has_track = track_indices is not None
        if (has_track and track_steps is None) or not step_indices.is_cuda:
            return False
        for t in (state_indices, step_indices, track_indices, track_steps, src_rows):
            if t is not None and (not _is_raw_index(t) or t.shape[0] < num_req):
                return False
        total = (self.recon_per_req + self.copy_per_req) * num_req
        if total == 0:
            return True
        has_recon = self.recon is not None
        meta = self.meta
        ssm, u, k, g = self.recon if has_recon else (meta, meta, meta, meta)
        V, K, HV, steps, bv, bk, nvb, ptx = self.consts
        _fused_verify_commit_kernel[(total,)](
            meta,
            state_indices,
            step_indices,
            track_indices if has_track else step_indices,
            track_steps if has_track else step_indices,
            src_rows if src_rows is not None else step_indices,
            num_req,
            ssm,
            u,
            k,
            g,
            V,
            K,
            HV,
            steps,
            bv,
            bk,
            nvb,
            ptx,
            NUM_TASKS=len(self.kinds),
            META_COLS=_META_COLS,
            KINDS=self.kinds,
            BLOCK=_BLOCK,
            CHUNK_PROGRAMS=_CHUNK_PROGRAMS,
            MAX_CHUNK=_MAX_CHUNK,
            WIDE=_WIDE,
            WIDE_BLOCK=_WIDE * _BLOCK,
            HAS_TRACK=has_track,
            SRC_IS_ROW=src_rows is None,
            HAS_RECON=has_recon,
            num_warps=self.warps,
        )
        return True


def build_verify_commit_plan(
    copies: Sequence[tuple],
    recon: Optional[tuple],
    *,
    use_ptx: bool = False,
    recon_tile: tuple = (32, 4),
) -> Optional[VerifyCommitPlan]:
    """The plan for ``copies`` and ``recon`` (see ``fused_verify_commit``), or None
    when a buffer is outside what the kernel handles."""
    if len(copies) > _MAX_TASKS or (not copies and recon is None):
        return None
    rows, kinds = [], []
    per_req = 0
    device = (copies[0][0] if copies else recon[0]).device
    if device.type != "cuda":
        return None
    for dst, src in copies:
        task = _copy_task(dst, src)
        if task is None or dst.device != device:
            return None
        kind, elem, last_axis = task
        blocks, progs = _programs(elem)
        windowed = kind < 0
        row = [0] * _META_COLS
        row[_SRC], row[_DST], row[_ELEM] = src.data_ptr(), dst.data_ptr(), elem
        row[_S_L], row[_S_R], row[_S_S] = src.stride(0), src.stride(1), src.stride(2)
        if windowed:
            row[_S_D], row[_S_W] = src.stride(3), src.stride(4)
        row[_D_L], row[_D_R] = dst.stride(0), dst.stride(1)
        row[_START] = per_req  # per request, behind the replay's programs
        row[_LAST_AXIS], row[_LAYERS], row[_BLOCKS] = last_axis, dst.shape[0], blocks
        row[_SRC_ROWS], row[_SRC_STEPS] = src.shape[1], src.shape[2]
        row[_DST_ROWS] = dst.shape[1]
        rows.append(row)
        kinds.append(kind)
        per_req += dst.shape[0] * progs
    end = [0] * _META_COLS
    end[_START] = per_req
    rows.append(end)
    plan = VerifyCommitPlan()
    plan.kinds = tuple(kinds)
    plan.copy_per_req = per_req
    plan.recon_per_req = 0
    plan.recon = None
    plan.consts = (1, 1, 1, 1, 1, 1, 1, use_ptx)
    plan.warps = 4
    plan.device = device
    rrow = [0] * _META_COLS
    if recon is not None:
        ssm, u, k, g = recon
        if (
            ssm.ndim != 5
            or u.ndim != 5
            or k.ndim != 5
            or g.ndim != 4
            or any(t.device != device for t in recon)
            or not (ssm.shape[0] == u.shape[0] == k.shape[0] == g.shape[0])
            or not (u.shape[1] == k.shape[1] == g.shape[1])
            or not (u.shape[2] == k.shape[2] == g.shape[2])
            or not (ssm.shape[2] == u.shape[3] == k.shape[3] == g.shape[3])
            or ssm.shape[3] != u.shape[4]
            or ssm.shape[4] != k.shape[4]
            or ssm.numel() == 0
        ):
            return None
        L, _, HV, V, K = ssm.shape
        bv, warps = recon_tile
        nvb = triton.cdiv(V, bv)
        plan.recon = (ssm, u, k, g)
        plan.recon_per_req = L * HV * nvb
        plan.consts = (
            V,
            K,
            HV,
            u.shape[2],
            bv,
            triton.next_power_of_2(K),
            nvb,
            use_ptx,
        )
        plan.warps = warps
        rrow[:3] = [plan.recon_per_req, ssm.shape[1], u.shape[1]]
        rrow[3:22] = [*ssm.stride(), *u.stride(), *k.stride(), *g.stride()]
    rows.append(rrow)
    plan.meta = make_ptr_table(rows, device=device)
    return plan


_plan_cache: dict = {}


def _tensor_key(t: torch.Tensor) -> tuple:
    return (t.data_ptr(), t.dtype, tuple(t.shape), tuple(t.stride()))


def fused_verify_commit(
    *,
    copies: Sequence[tuple],
    recon: Optional[tuple],
    state_indices: torch.Tensor,
    step_indices: torch.Tensor,
    track_indices: Optional[torch.Tensor] = None,
    track_steps: Optional[torch.Tensor] = None,
    src_rows: Optional[torch.Tensor] = None,
    use_ptx: bool = False,
    recon_tile: tuple = (32, 4),
) -> bool:
    """Commit the accepted (and interval-crossing) verify step of every buffer in
    one launch; False (nothing launched) when an operand is outside what the
    kernel handles, for the caller to take the per-buffer path.

    ``copies``: ``(dst, src)`` pairs with ``dst [layers, slots, *entry]`` and
    ``src [layers, rows, steps, *entry]`` (or the deduplicated conv-window view);
    request ``i`` writes ``dst[:, state_indices[i]] = src[:, row_i, step_indices[i]]``
    and, with tracking, ``dst[:, track_indices[i]] = src[:, row_i, track_steps[i]]``,
    each only for a step ``>= 0`` and in-range indices. ``row_i`` is
    ``src_rows[i]``, or ``i`` without ``src_rows``.
    ``recon``: ``(ssm_states, u, k, g)`` of the lossless tuple verify, replayed
    from ``ssm_states[:, state_indices[i]]`` as ``_reconstruct_ssm_from_tuples``
    does, into the same slot and into the track slot.
    ``recon_tile``: (V rows per program, warps) of the replay tiles.

    Callers that commit the same buffers every step keep the plan
    (``build_verify_commit_plan``) instead of looking it up here.
    """
    key = (
        tuple((_tensor_key(d), _tensor_key(s)) for d, s in copies),
        None if recon is None else tuple(_tensor_key(t) for t in recon),
        tuple(recon_tile),
        use_ptx,
    )
    if key in _plan_cache:
        plan = _plan_cache[key]
    else:
        plan = build_verify_commit_plan(
            copies, recon, use_ptx=use_ptx, recon_tile=tuple(recon_tile)
        )
        if len(_plan_cache) >= 16:
            _plan_cache.clear()
        _plan_cache[key] = plan
    if plan is None:
        return False
    return plan.launch(
        state_indices, step_indices, track_indices, track_steps, src_rows
    )
