"""Qwen3.8-Flash-Next MoE routing front on gfx1250, one launch (SGLANG_QWEN38_OPT_MOE_ROUTER).

Replaces the router GEMM, ``topkGatingSoftmax``, the shared-expert append and (with
SGLANG_QWEN38_OPT_MOE_SORT, whose fused route path aiter then takes) aiter's route + psum:

* GEMM: router logits ``x [M, 2560] @ W [512, 2560]^T`` plus the shared-expert gate row as
  one more N block, with the WMMA pipeline of aiter's gfx1250 ``gemm_a16w16``
  bandwidth-bound kernel (the same instruction chain over K), so the logits (rounded to
  BF16 as the served GEMM stores them) match it bit for bit. 16 x 16 tiles: 33 x
  ceil(M / 16) programs.
* A grid barrier (every program resident; one monotonic counter per grid size), then
  each warp routes one row: softmax top-10 over the 512 logits with the lowest id winning
  ties, renormalized as ``exp(l - max) * (1 / sum)``, and slot 11 = shared expert 512
  with weight ``sigmoid(shared logit) * scale``.
* Sort tail: every route claims its slot in its expert with an atomic on per-expert
  counters; the last warp to finish scans the counts into aiter's contiguous layout
  (rows, psum, fine tile -> expert map), as ``fused_route_psum_remap`` does, zeroes the
  counters and hands the layout to aiter (``register_qwen38_presort``).

Outputs ``topk_weights`` FP32 ``[M, 11]`` and ``topk_ids`` int32 ``[M, 11]``, the layout
aiter ``fused_moe`` consumes after ``fused_append_shared_experts_with_weights``.
"""

import functools

import torch
import triton
import triton.experimental.gluon.language as gl
from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_a16w16 import (
    create_shared_layouts,
    create_wmma_layouts,
)
from triton.experimental import gluon

N_ROUTED = 512
TOPK = 10
HIDDEN = 2560
MAX_ROWS = 256


@gluon.jit
def _router_topk_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    logit_ptr,
    ctr_ptr,
    ids_ptr,
    wts_ptr,
    cnt_ptr,
    rslot_ptr,
    starts_ptr,
    rows_ptr,
    psum_ptr,
    map_ptr,
    max_tiles,
    M,
    K,
    stride_xm,
    shared_scale,
    N_ROUTED: gl.constexpr,
    TOPK: gl.constexpr,
    LOGIT_STRIDE: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    SHARED_LAYOUT_A: gl.constexpr,
    SHARED_LAYOUT_B: gl.constexpr,
    WMMA_LAYOUT: gl.constexpr,
    OPERAND_LAYOUT_A: gl.constexpr,
    OPERAND_LAYOUT_B: gl.constexpr,
    ROW_LAYOUT: gl.constexpr,
    LANE_LAYOUT: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    DO_GEMM: gl.constexpr,
    DO_ROUTE: gl.constexpr,
    POLL_TIMEOUT_NS: gl.constexpr = 0,
    SORT: gl.constexpr = False,
    N_EXPERTS: gl.constexpr = 513,
    ALIGN: gl.constexpr = 16,
    ETM: gl.constexpr = 16,
    SORT_LAYOUT: gl.constexpr = None,
    SLOT_LAYOUT: gl.constexpr = None,
    MASKED: gl.constexpr = False,
):
    pid = gl.program_id(axis=0)
    nprog = gl.num_programs(axis=0)

    if DO_GEMM:
        num_pid_m = gl.cdiv(M, BLOCK_M)
        pid_m = pid % num_pid_m
        pid_n = pid // num_pid_m
        # N blocks 0 .. N_ROUTED / BLOCK_N - 1 read the router weight; the last one
        # reads the single shared-gate row (the TDM zero-fills its other rows).
        is_shared = pid_n == N_ROUTED // BLOCK_N
        a_base = x_ptr + pid_m * BLOCK_M * stride_xm
        if is_shared:
            b_base = ws_ptr
            n_extent = 1
        else:
            b_base = w_ptr + pid_n * BLOCK_N * K
            n_extent = N_ROUTED - pid_n * BLOCK_N

        a_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=a_base,
            shape=(M - pid_m * BLOCK_M, K),
            strides=(stride_xm, 1),
            block_shape=(BLOCK_M, BLOCK_K),
            layout=SHARED_LAYOUT_A,
        )
        b_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            base=b_base,
            shape=(n_extent, K),
            strides=(K, 1),
            block_shape=(BLOCK_N, BLOCK_K),
            layout=SHARED_LAYOUT_B,
        )
        a_buffer = gl.allocate_shared_memory(
            x_ptr.type.element_ty,
            shape=[NUM_BUFFERS, BLOCK_M, BLOCK_K],
            layout=SHARED_LAYOUT_A,
        )
        b_buffer = gl.allocate_shared_memory(
            w_ptr.type.element_ty,
            shape=[NUM_BUFFERS, BLOCK_N, BLOCK_K],
            layout=SHARED_LAYOUT_B,
        )

        load_idx = 0
        compute_idx = 0
        accumulator = gl.zeros(
            (BLOCK_M, BLOCK_N), dtype=gl.float32, layout=WMMA_LAYOUT
        )
        for _ in gl.static_range(NUM_BUFFERS - 1):
            gl.amd.gfx1250.tdm.async_load(
                a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS)
            )
            gl.amd.gfx1250.tdm.async_load(
                b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS)
            )
            a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[0, BLOCK_K]
            )
            b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[0, BLOCK_K]
            )
            load_idx += 1

        num_k_tiles = gl.cdiv(K, BLOCK_K)
        for _ in range(num_k_tiles - (NUM_BUFFERS - 1) - 1):
            gl.amd.gfx1250.tdm.async_load(
                a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS)
            )
            gl.amd.gfx1250.tdm.async_load(
                b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS)
            )
            gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * 2)
            a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[0, BLOCK_K]
            )
            b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[0, BLOCK_K]
            )
            load_idx += 1
            cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
                a_buffer.index(compute_idx % NUM_BUFFERS), OPERAND_LAYOUT_A
            )
            cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
                b_buffer.index(compute_idx % NUM_BUFFERS).permute([1, 0]),
                OPERAND_LAYOUT_B,
            )
            accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)
            compute_idx += 1

        k_main = (num_k_tiles - 1) * BLOCK_K
        a_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            a_desc, set_bounds=[M - pid_m * BLOCK_M, K - k_main]
        )
        b_desc = gl.amd.gfx1250.tdm.update_tensor_descriptor(
            b_desc, set_bounds=[n_extent, K - k_main]
        )
        gl.amd.gfx1250.tdm.async_load(
            a_desc, [0, 0], a_buffer.index(load_idx % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_load(
            b_desc, [0, 0], b_buffer.index(load_idx % NUM_BUFFERS)
        )
        gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 1) * 2)
        load_idx += 1
        cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
            a_buffer.index(compute_idx % NUM_BUFFERS), OPERAND_LAYOUT_A
        )
        cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
            b_buffer.index(compute_idx % NUM_BUFFERS).permute([1, 0]),
            OPERAND_LAYOUT_B,
        )
        accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)
        compute_idx += 1
        for i in gl.static_range(NUM_BUFFERS - 1):
            gl.amd.gfx1250.tdm.async_wait((NUM_BUFFERS - 2 - i) * 2)
            cur_a = gl.amd.cdna4.async_copy.load_shared_relaxed(
                a_buffer.index(compute_idx % NUM_BUFFERS), OPERAND_LAYOUT_A
            )
            cur_b = gl.amd.cdna4.async_copy.load_shared_relaxed(
                b_buffer.index(compute_idx % NUM_BUFFERS).permute([1, 0]),
                OPERAND_LAYOUT_B,
            )
            accumulator = gl.amd.gfx1250.wmma(cur_a, cur_b, accumulator)
            compute_idx += 1

        offs_m = pid_m * BLOCK_M + gl.arange(
            0, BLOCK_M, layout=gl.SliceLayout(1, WMMA_LAYOUT)
        )
        offs_n = pid_n * BLOCK_N + gl.arange(
            0, BLOCK_N, layout=gl.SliceLayout(0, WMMA_LAYOUT)
        )
        # Routed logits as the served GEMM stores them (BF16); the shared-gate logit
        # stays FP32, as the fused append computes it.
        rounded = accumulator.to(gl.bfloat16).to(gl.float32)
        value = gl.where(offs_n[None, :] < N_ROUTED, rounded, accumulator)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] <= N_ROUTED)
        ptrs = logit_ptr + offs_m[:, None] * LOGIT_STRIDE + offs_n[None, :]
        gl.store(ptrs, value, mask=mask)

    if DO_ROUTE:
        if DO_GEMM:
            # Grid barrier, one arrival per warp: the warp's acq_rel add releases its own
            # logit stores. ctr is a monotonic counter used only by grids of this size,
            # so it is a multiple of the arrivals per launch at every launch start; each
            # warp waits for the next multiple (no reset, one atomic round trip).
            wrow = gl.arange(0, NUM_WARPS, layout=gl.SliceLayout(1, LANE_LAYOUT))
            wcol = gl.arange(0, 32, layout=gl.SliceLayout(0, LANE_LAYOUT))
            zero = (wrow[:, None] * 0 + wcol[None, :] * 0).to(gl.int64)
            lead = (wcol[None, :] == 0) & (wrow[:, None] >= 0)
            total = (nprog * NUM_WARPS).to(gl.int64)
            if MASKED:
                # Program 0 zeroes the per-expert counters before it arrives; every slot
                # claim comes after the barrier.
                if pid == 0:
                    ev = gl.arange(0, 1024, layout=SORT_LAYOUT)
                    gl.store(cnt_ptr + ev, gl.zeros_like(ev))
            old = gl.atomic_add(
                ctr_ptr + zero, zero + 1, mask=lead, sem="acq_rel", scope="gpu"
            )
            old_w = gl.max(gl.where(lead, old, 0), axis=1)
            expected = ((old_w // total + 1) * total)[:, None] + zero
            if POLL_TIMEOUT_NS > 0:
                gl.atomic_poll(
                    ctr_ptr + zero,
                    expected,
                    sem="acquire",
                    scope="gpu",
                    timeout_ns=POLL_TIMEOUT_NS,
                )
            else:
                gl.atomic_poll(ctr_ptr + zero, expected, sem="acquire", scope="gpu")

        rows = gl.arange(0, NUM_WARPS, layout=gl.SliceLayout(1, ROW_LAYOUT))
        cols = gl.arange(0, N_ROUTED, layout=gl.SliceLayout(0, ROW_LAYOUT))
        slots = gl.arange(0, 16, layout=gl.SliceLayout(0, ROW_LAYOUT))
        for r0 in range(pid * NUM_WARPS, M, nprog * NUM_WARPS):
            r = r0 + rows
            rmask = r < M
            lptr = logit_ptr + r[:, None] * LOGIT_STRIDE
            # Other programs wrote these rows: read them from L2 (.cg), past the CU caches.
            logits = gl.load(
                lptr + cols[None, :], mask=rmask[:, None], other=0.0, cache_modifier=".cg"
            )
            shared = gl.load(
                lptr + N_ROUTED + slots[None, :] * 0,
                mask=rmask[:, None],
                other=0.0,
                cache_modifier=".cg",
            )
            # One int32 key per logit: the order-preserving 16-bit code of its BF16 value
            # in the high half, 65535 - id in the low half, so one max reduction yields the
            # largest logit and, among equal ones, the lowest id (as topkGatingSoftmax).
            h = logits.to(gl.int32, bitcast=True) >> 16
            h = h & 0xFFFF
            h = gl.where(h == 0x8000, 0, h)  # -0.0 ties +0.0, as in a float compare
            o = gl.where(h >= 0x8000, 0xFFFF - h, h | 0x8000)
            key = (o - 0x8000) * 65536 + (65535 - cols[None, :])
            key = gl.where(rmask[:, None], key, -2147483647)
            out_ids = gl.full([NUM_WARPS, 16], N_ROUTED, gl.int32, layout=ROW_LAYOUT)
            out_w = gl.zeros([NUM_WARPS, 16], gl.float32, layout=ROW_LAYOUT)
            denom = gl.zeros([NUM_WARPS], gl.float32, layout=gl.SliceLayout(1, ROW_LAYOUT))
            lmax = gl.zeros([NUM_WARPS], gl.float32, layout=gl.SliceLayout(1, ROW_LAYOUT))
            for k in gl.static_range(TOPK):
                kmax = gl.max(key, axis=1)
                idx = 65535 - (kmax & 0xFFFF)
                ob = (kmax >> 16) + 0x8000
                hb = gl.where(ob >= 0x8000, ob & 0x7FFF, 0xFFFF - ob)
                val = (hb << 16).to(gl.float32, bitcast=True)
                if k == 0:
                    lmax = val
                e = gl.exp(val - lmax)
                denom += e
                out_ids = gl.where(slots[None, :] == k, idx[:, None], out_ids)
                out_w = gl.where(slots[None, :] == k, e[:, None], out_w)
                key = gl.where(key == kmax[:, None], -2147483647, key)
            inv = 1.0 / denom
            out_w = out_w * inv[:, None]
            sig = 1.0 / (1.0 + gl.exp(-shared)) * shared_scale
            out_w = gl.where(slots[None, :] == TOPK, sig, out_w)
            omask = rmask[:, None] & (slots[None, :] <= TOPK)
            optr = r[:, None] * (TOPK + 1) + slots[None, :]
            # One lane per slot: single vector stores / atomics rather than 16 masked,
            # serialized ones per lane.
            ids_l = gl.convert_layout(out_ids, SLOT_LAYOUT)
            ptr_l = gl.convert_layout(optr, SLOT_LAYOUT)
            msk_l = gl.convert_layout(omask.to(gl.int32), SLOT_LAYOUT) != 0
            gl.store(ids_ptr + ptr_l, ids_l, mask=msk_l)
            gl.store(wts_ptr + ptr_l, gl.convert_layout(out_w, SLOT_LAYOUT), mask=msk_l)
            if SORT or MASKED:
                # Each route claims its slot inside its expert, as aiter's route phase does.
                one = gl.full([NUM_WARPS, 16], 1, gl.int32, layout=SLOT_LAYOUT)
                slot = gl.atomic_add(
                    cnt_ptr + ids_l, one, mask=msk_l, sem="relaxed", scope="gpu"
                )
                if MASKED:
                    # aiter's masked route row; its quant kernel turns it into the
                    # contiguous one from the counts.
                    gl.store(rows_ptr + ptr_l, slot + ids_l * M, mask=msk_l)
                else:
                    gl.store(rslot_ptr + ptr_l, slot, mask=msk_l)
        if SORT:
            # The last warp to finish its rows builds the contiguous layout (aiter's
            # fused route + psum + remap outputs); the others are done. Its own monotonic
            # counter (the barrier word + 1) needs no reset.
            old2 = gl.atomic_add(
                ctr_ptr + 1 + zero, zero + 1, mask=lead, sem="acq_rel", scope="gpu"
            )
            old2_w = gl.max(gl.max(gl.where(lead, old2, 0), axis=1), axis=0)
            if old2_w % total == total - 1:
                # Counters, starts and psum hold 1024 entries and the route buffers are
                # padded to 1024, so these accesses need no mask and stay vectorized; the
                # counters past expert 512 are always zero.
                ev = gl.arange(0, 1024, layout=SORT_LAYOUT)
                cnt = gl.load(cnt_ptr + ev, cache_modifier=".cg")
                aligned = (cnt + ALIGN - 1) // ALIGN * ALIGN
                starts = gl.cumsum(aligned, axis=0) - aligned
                gl.store(psum_ptr + ev, starts + cnt)
                gl.store(starts_ptr + ev, starts)
                gl.store(cnt_ptr + ev, gl.zeros_like(cnt))
                tile0 = starts // ETM
                ntiles = aligned // ETM
                for j in range(max_tiles):
                    gl.store(map_ptr + tile0 + j, ev, mask=ntiles > j)
                gl.barrier()
                nroutes = M * (TOPK + 1)
                for base in range(0, nroutes, 1024):
                    ri = base + ev
                    e = gl.load(ids_ptr + ri, cache_modifier=".cg") & 1023
                    sl = gl.load(rslot_ptr + ri, cache_modifier=".cg")
                    st = gl.load(starts_ptr + e, cache_modifier=".cg")
                    gl.store(rows_ptr + ri, st + sl)


@functools.lru_cache(maxsize=None)
def _gemm_config(m: int):
    # Each logit is one WMMA chain over K in 32-wide steps whatever the tile, so the
    # tiles are free to favour latency: 16-wide N blocks and 16-row M blocks give
    # 33 x ceil(M / BLOCK_M) programs streaming 80 KB of weight each, with the whole K
    # (5 x 512) in flight. The grid barrier needs every program resident, so fewer
    # buffers (smaller LDS, more workgroups per WGP) as the grid grows: 132 programs at
    # 160 KB, 264 at 128 KB (2 per WGP), 528 at 64 KB (4 per WGP).
    bm, nw = 16, 1
    nb = 5 if m <= 64 else (4 if m <= 128 else 2)
    bn, bk = 16, 512
    cfg = {"waves_per_eu": 0}
    # Warps split M (16-row WMMA tiles); a 16-wide N block is a single WMMA column.
    wmma, op_a, op_b = create_wmma_layouts(
        nw, warp_bases=[(1 << (i + 4), 0) for i in range(nw.bit_length() - 1)]
    )
    sh_a, sh_b = create_shared_layouts(bm, bn, bk, "TN", 16)
    row = gl.BlockedLayout([1, N_ROUTED // 32], [1, 32], [nw, 1], [1, 0])
    lane = gl.BlockedLayout([1, 1], [1, 32], [nw, 1], [1, 0])
    grid = triton.cdiv(m, bm) * (N_ROUTED // bn + 1)
    return dict(
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        NUM_BUFFERS=nb,
        SHARED_LAYOUT_A=sh_a,
        SHARED_LAYOUT_B=sh_b,
        WMMA_LAYOUT=wmma,
        OPERAND_LAYOUT_A=op_a,
        OPERAND_LAYOUT_B=op_b,
        ROW_LAYOUT=row,
        LANE_LAYOUT=lane,
        NUM_WARPS=nw,
        num_warps=nw,
        waves_per_eu=cfg.get("waves_per_eu", 0),
    ), grid


def supported(x: torch.Tensor, gate_weight: torch.Tensor, shared_weight) -> bool:
    return (
        x.dim() == 2
        and 0 < x.shape[0] <= MAX_ROWS
        and x.shape[1] == HIDDEN
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and gate_weight.shape == (N_ROUTED, HIDDEN)
        and gate_weight.dtype == torch.bfloat16
        and gate_weight.is_contiguous()
        and shared_weight is not None
        and tuple(shared_weight.shape) == (1, HIDDEN)
        and shared_weight.dtype == torch.bfloat16
        and shared_weight.is_contiguous()
    )


def routing_for_block(block, hidden_states: torch.Tensor):
    """The fused routing of a Qwen2MoeSparseMoeBlock as a StandardTopKOutput, or None
    where the served routing must run (prefill rows, hooks, unsupported layouts)."""
    from sglang.srt.layers.moe.topk import (
        StandardTopKOutput,
        select_experts_hooks_enabled,
    )

    gw = block.gate.weight
    sw = getattr(block.shared_expert_gate, "weight", None)
    cfg = block.topk.topk_config
    ok = getattr(block, "_qwen38_router_ok", None)
    if ok is None:
        ok = block._qwen38_router_ok = (
            block.num_fused_shared_experts == 1
            and cfg.top_k == TOPK
            and cfg.renormalize
            and cfg.scoring_func == "softmax"
            and cfg.correction_bias is None
            and not cfg.use_grouped_topk
            and cfg.custom_routing_function is None
            and cfg.routed_scaling_factor in (None, 1.0)
            and type(gw.data) is torch.Tensor
        )
    if not ok or not supported(hidden_states, gw, sw):
        return None
    if select_experts_hooks_enabled(cfg):
        return None
    counter = getattr(block, "_qwen38_router_counter", None)
    if counter is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        counter = block._qwen38_router_counter = new_counter(hidden_states.device)
        block._qwen38_router_counts = new_expert_counts(hidden_states.device)
    m = hidden_states.shape[0]
    align = _psumfold_align(m)
    if align is not None:
        from aiter.ops.flydsl.grouped_moe_gfx1250 import register_qwen38_presort

        wts, ids, _, (rows, counts) = qwen38_router_topk(
            hidden_states,
            gw,
            sw,
            block._shared_expert_scale(),
            counter,
            masked=dict(counts=block._qwen38_router_counts),
        )
        register_qwen38_presort(
            dict(kind="masked", topk_ids=ids, rows=rows, counts=counts, route_max_m=m,
                 align=align, experts=N_ROUTED + 1)
        )
        return StandardTopKOutput(topk_weights=wts, topk_ids=ids, router_logits=None)
    presort = _presort_tiles(m)
    if presort is None:
        wts, ids, _ = qwen38_router_topk(
            hidden_states, gw, sw, block._shared_expert_scale(), counter
        )
    else:
        from aiter.ops.flydsl.grouped_moe_gfx1250 import register_qwen38_presort

        align, etm = presort
        wts, ids, _, (rows, psum, tile_map) = qwen38_router_topk(
            hidden_states,
            gw,
            sw,
            block._shared_expert_scale(),
            counter,
            sort=dict(counts=block._qwen38_router_counts, align=align, etm=etm),
        )
        register_qwen38_presort(
            dict(topk_ids=ids, rows=rows, psum=psum, tile_map=tile_map, align=align,
                 etm=etm, experts=N_ROUTED + 1)
        )
    return StandardTopKOutput(topk_weights=wts, topk_ids=ids, router_logits=None)


@functools.lru_cache(maxsize=None)
def _presort_tiles(m: int):
    """(align, etm) of aiter's fused route path at m rows when the presort can serve it:
    SGLANG_QWEN38_OPT_MOE_PRESORT on, SGLANG_QWEN38_OPT_MOE_SORT on (E = 513 takes the
    fused route + psum path) and m * 11 within that path's route limit; else None."""
    from sglang.kernels.ops.moe import qwen38_moe_flags

    if not qwen38_moe_flags.PRESORT:
        return None
    try:
        import aiter.ops.flydsl.grouped_moe_gfx1250 as agm
        from aiter import dtypes
    except ImportError:
        return None
    if not (
        hasattr(agm, "register_qwen38_presort")
        and agm._FUSED_ROUTE_PSUM_WIDE
        and m * (TOPK + 1) <= agm._FUSED_ROUTE_PSUM_MAX_NUMEL
    ):
        return None
    return agm.qwen38_presort_tiles(m, dtypes.fp8)


@functools.lru_cache(maxsize=None)
def _psumfold_align(m: int):
    """Row alignment of aiter's fused route path at m rows when the router can hand it
    masked rows + counts (SGLANG_QWEN38_OPT_MOE_PSUMFOLD and SORT on, aiter with the quant
    kernel's tp_psum prefix, m * 11 within the fused route path's limit); else None."""
    from sglang.kernels.ops.moe import qwen38_moe_flags

    if not qwen38_moe_flags.PSUMFOLD:
        return None
    try:
        import aiter.ops.flydsl.grouped_moe_gfx1250 as agm
        import aiter.ops.flydsl.moe_kernels as amk
        from aiter import dtypes
    except ImportError:
        return None
    if not (
        hasattr(amk, "_routeks_tp_psum_args")
        and agm._FUSED_ROUTE_PSUM_WIDE
        and m * (TOPK + 1) <= agm._FUSED_ROUTE_PSUM_MAX_NUMEL
    ):
        return None
    return agm.qwen38_presort_tiles(m, dtypes.fp8)[0]


def clear_presort():
    try:
        from aiter.ops.flydsl.grouped_moe_gfx1250 import register_qwen38_presort
    except ImportError:
        return
    register_qwen38_presort(None)


_COUNTER_SLOTS = 64


def new_counter(device) -> torch.Tensor:
    """The grid-barrier counters of one call site, one per grid size; allocate it outside
    graph capture."""
    return torch.zeros(_COUNTER_SLOTS, dtype=torch.int64, device=device)


_grid_slot = {}


def _counter_for_grid(counter: torch.Tensor, grid: int) -> torch.Tensor:
    slot = 2 * _grid_slot.setdefault(grid, len(_grid_slot))
    assert slot + 1 < counter.numel(), "more grid sizes than barrier counters"
    return counter[slot : slot + 2]


def _padded(numel: int) -> int:
    return triton.cdiv(numel, 1024) * 1024


def sort_buffers(m: int, device, align: int, etm: int, experts: int = 513):
    numel = m * (TOPK + 1)
    return dict(
        rows=torch.empty(_padded(numel), dtype=torch.int32, device=device),
        psum=torch.empty(1024, dtype=torch.int32, device=device),
        tile_map=torch.empty(
            (numel + experts * align + etm - 1) // etm, dtype=torch.int32, device=device
        ),
    )


def new_expert_counts(device) -> torch.Tensor:
    """Per-expert route counters of one call site, zero between calls (the kernel
    resets them); allocate outside graph capture."""
    return torch.zeros(1024, dtype=torch.int32, device=device)


def qwen38_router_topk(
    x, gate_weight, shared_weight, shared_scale, counter, fused=True, poll_timeout_ns=0,
    sort=None, masked=None,
):
    """``sort`` = dict(counts, align, etm): also build aiter's contiguous route layout and
    return it as a 4th value (rows, psum, tile_map). ``masked`` = dict(counts): instead
    claim each route's slot in its expert and return (masked rows slot + expert * M,
    per-expert counts, all 1024 entries) as a 4th value."""
    """Return (topk_weights FP32 [M, 11], topk_ids int32 [M, 11]); see the module doc.

    ``fused=False`` runs the same code as two launches (GEMM, then routing), for tests.
    """
    m = x.shape[0]
    cfg, grid = _gemm_config(m)
    logits = torch.empty((m, N_ROUTED + 16), dtype=torch.float32, device=x.device)
    numel = m * (TOPK + 1)
    ids = torch.empty(_padded(numel), dtype=torch.int32, device=x.device)
    wts = torch.empty((m, TOPK + 1), dtype=torch.float32, device=x.device)
    slot_layout = gl.BlockedLayout([1, 1], [1, 32], [cfg["NUM_WARPS"], 1], [1, 0])
    if masked is not None:
        assert sort is None and fused
        mrows = torch.empty(_padded(numel), dtype=torch.int32, device=x.device)
        sort_args = (masked["counts"], ids, ids, mrows, ids, ids, 0)
        sort_kw = dict(
            MASKED=True,
            SORT_LAYOUT=gl.BlockedLayout(
                [1024 // (32 * cfg["NUM_WARPS"])], [32], [cfg["NUM_WARPS"]], [0]
            ),
            SLOT_LAYOUT=slot_layout,
        )
    elif sort is not None:
        sb = sort_buffers(m, x.device, sort["align"], sort["etm"])
        rslot = torch.empty(_padded(numel), dtype=torch.int32, device=x.device)
        starts = torch.empty(1024, dtype=torch.int32, device=x.device)
        sort_args = (sort["counts"], rslot, starts, sb["rows"], sb["psum"], sb["tile_map"],
                     triton.cdiv(m, sort["etm"]))
        sort_kw = dict(SORT=True, ALIGN=sort["align"], ETM=sort["etm"],
                       SORT_LAYOUT=gl.BlockedLayout([32], [32], [1], [0]),
                       SLOT_LAYOUT=gl.BlockedLayout([1, 1], [1, 32], [cfg["NUM_WARPS"], 1],
                                                    [1, 0]))
    else:
        sort_args = (ids, ids, ids, ids, ids, ids, 0)
        sort_kw = dict(SLOT_LAYOUT=gl.BlockedLayout([1, 1], [1, 32], [cfg["NUM_WARPS"], 1],
                                                    [1, 0]))
    args = (
        x,
        gate_weight,
        shared_weight,
        logits,
        _counter_for_grid(counter, grid),
        ids,
        wts,
        *sort_args,
        m,
        HIDDEN,
        x.stride(0),
        float(shared_scale),
    )
    common = dict(N_ROUTED=N_ROUTED, TOPK=TOPK, LOGIT_STRIDE=N_ROUTED + 16, **cfg)
    if fused:
        _router_topk_kernel[(grid,)](
            *args, DO_GEMM=True, DO_ROUTE=True, POLL_TIMEOUT_NS=poll_timeout_ns,
            **sort_kw, **common
        )
    else:
        assert sort is None, "the sort tail needs the fused launch"
        slot_kw = dict(SLOT_LAYOUT=sort_kw["SLOT_LAYOUT"])
        _router_topk_kernel[(grid,)](*args, DO_GEMM=True, DO_ROUTE=False, **slot_kw, **common)
        _router_topk_kernel[(grid,)](*args, DO_GEMM=False, DO_ROUTE=True, **slot_kw, **common)
    ids = ids[:numel].view(m, TOPK + 1)
    if masked is not None:
        return wts, ids, logits, (mrows[:numel], masked["counts"])
    if sort is not None:
        rows = sb["rows"][:numel]
        return wts, ids, logits, (rows, sb["psum"][: N_ROUTED + 1], sb["tile_map"])
    return wts, ids, logits
