"""Qwen3.8-Flash-Next MoE routing front on gfx1250, one launch (SGLANG_QWEN38_OPT_MOE_ROUTER).

Replaces the router GEMM, ``topkGatingSoftmax`` and the shared-expert append:

* GEMM: router logits ``x [M, 2560] @ W [512, 2560]^T`` plus the shared-expert gate row as
  one more N block, with the WMMA pipeline of aiter's gfx1250 ``gemm_a16w16``
  bandwidth-bound kernel and its per-M tile config, so the logits (rounded to BF16 as the
  served GEMM stores them) match it bit for bit.
* A self-resetting grid barrier (every program of the grid is resident: at most 72
  workgroups for M <= 256), then each warp routes one row: softmax top-10 over the 512 logits with the
  lowest id winning ties, renormalized as ``exp(l - max) * (1 / sum)``, and slot 11 =
  shared expert 512 with weight ``sigmoid(shared logit) * scale``.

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
            # Self-resetting grid barrier, any grid size, one arrival per warp: the
            # warp's acq_rel add releases its own logit stores. ctr holds
            # generation << 32 | arrivals; the last warp to arrive zeroes the arrivals and
            # bumps the generation in one add; every warp waits for that word.
            wrow = gl.arange(0, NUM_WARPS, layout=gl.SliceLayout(1, LANE_LAYOUT))
            wcol = gl.arange(0, 32, layout=gl.SliceLayout(0, LANE_LAYOUT))
            zero = (wrow[:, None] * 0 + wcol[None, :] * 0).to(gl.int64)
            lead = (wcol[None, :] == 0) & (wrow[:, None] >= 0)
            total = (nprog * NUM_WARPS).to(gl.int64)
            old = gl.atomic_add(
                ctr_ptr + zero, zero + 1, mask=lead, sem="acq_rel", scope="gpu"
            )
            old_w = gl.max(gl.where(lead, old, 0), axis=1)
            gen = old_w >> 32
            last = (old_w & 0xFFFFFFFF) == total - 1
            gl.atomic_add(
                ctr_ptr + zero,
                zero + (4294967296 - total),
                mask=lead & last[:, None],
                sem="release",
                scope="gpu",
            )
            expected = ((gen + 1) << 32)[:, None] + zero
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
            lmax = gl.max(logits, axis=1)
            work = logits
            out_ids = gl.full([NUM_WARPS, 16], N_ROUTED, gl.int32, layout=ROW_LAYOUT)
            out_w = gl.zeros([NUM_WARPS, 16], gl.float32, layout=ROW_LAYOUT)
            denom = gl.zeros([NUM_WARPS], gl.float32, layout=gl.SliceLayout(1, ROW_LAYOUT))
            for k in gl.static_range(TOPK):
                mx = gl.max(work, axis=1)
                idx = gl.min(
                    gl.where(work == mx[:, None], cols[None, :], 2 * N_ROUTED), axis=1
                )
                e = gl.exp(mx - lmax)
                denom += e
                out_ids = gl.where(slots[None, :] == k, idx[:, None], out_ids)
                out_w = gl.where(slots[None, :] == k, e[:, None], out_w)
                work = gl.where(cols[None, :] == idx[:, None], -float("inf"), work)
            inv = 1.0 / denom
            out_w = out_w * inv[:, None]
            sig = 1.0 / (1.0 + gl.exp(-shared)) * shared_scale
            out_w = gl.where(slots[None, :] == TOPK, sig, out_w)
            omask = rmask[:, None] & (slots[None, :] <= TOPK)
            optr = r[:, None] * (TOPK + 1) + slots[None, :]
            gl.store(ids_ptr + optr, out_ids, mask=omask)
            gl.store(wts_ptr + optr, out_w, mask=omask)


@functools.lru_cache(maxsize=None)
def _gemm_config(m: int):
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import get_gemm_config

    cfg, _ = get_gemm_config("GEMM-A16W16", m, N_ROUTED, HIDDEN, backend="gluon")
    cfg = dict(cfg)
    bm, bn, bk = cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["BLOCK_K"]
    nw = cfg["num_warps"]
    nb = min(cfg.get("NUM_BUFFERS", 2), triton.cdiv(HIDDEN, bk))
    wmma, op_a, op_b = create_wmma_layouts(nw)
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
    wts, ids, _ = qwen38_router_topk(
        hidden_states, gw, sw, block._shared_expert_scale(), counter
    )
    return StandardTopKOutput(topk_weights=wts, topk_ids=ids, router_logits=None)


def new_counter(device) -> torch.Tensor:
    """The grid-barrier word of one call site (generation << 32 | arrivals); allocate it
    outside graph capture. Calls with different grid sizes may share it."""
    return torch.zeros(1, dtype=torch.int64, device=device)


def qwen38_router_topk(
    x, gate_weight, shared_weight, shared_scale, counter, fused=True, poll_timeout_ns=0
):
    """Return (topk_weights FP32 [M, 11], topk_ids int32 [M, 11]); see the module doc.

    ``fused=False`` runs the same code as two launches (GEMM, then routing), for tests.
    """
    m = x.shape[0]
    cfg, grid = _gemm_config(m)
    logits = torch.empty((m, N_ROUTED + 16), dtype=torch.float32, device=x.device)
    ids = torch.empty((m, TOPK + 1), dtype=torch.int32, device=x.device)
    wts = torch.empty((m, TOPK + 1), dtype=torch.float32, device=x.device)
    args = (
        x,
        gate_weight,
        shared_weight,
        logits,
        counter,
        ids,
        wts,
        m,
        HIDDEN,
        x.stride(0),
        float(shared_scale),
    )
    common = dict(N_ROUTED=N_ROUTED, TOPK=TOPK, LOGIT_STRIDE=N_ROUTED + 16, **cfg)
    if fused:
        _router_topk_kernel[(grid,)](
            *args, DO_GEMM=True, DO_ROUTE=True, POLL_TIMEOUT_NS=poll_timeout_ns, **common
        )
    else:
        _router_topk_kernel[(grid,)](*args, DO_GEMM=True, DO_ROUTE=False, **common)
        _router_topk_kernel[(grid,)](*args, DO_GEMM=False, DO_ROUTE=True, **common)
    return wts, ids, logits
