"""GDN chunked prefill for gfx1250 (SGLANG_ROCM_GDN_PREFILL_FUSED_O).

The Triton chain of chunk_gated_delta_rule with the h recurrence and chunk_fwd_o
merged into one kernel (fla/chunk_delta_h.py: chunk_gated_delta_rule_fwd_kernel_h_o):
the per-chunk states h and v_new stay on chip, and h is written only when radix
tracking reads it. Decode and verify stay on the Triton kernels; batches the fused
kernel does not cover take the stock Triton extend.
"""

from typing import Optional

import torch

from sglang.kernels.ops.attention.fla.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h_o,
)
from sglang.kernels.ops.attention.fla.chunk_fwd import (
    chunk_gated_delta_rule_fwd_intra,
)
from sglang.kernels.ops.attention.fla.chunk_o import chunk_gated_qk
from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum
from sglang.kernels.ops.attention.fla.index import prepare_chunk_indices
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.kernels.ops.attention.fla.utils import has_packed_slots
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel

CHUNK_SIZE = 64


def chunk_gated_delta_rule_fused_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    inplace_update: bool,
    save_h: bool,
    track_state: Optional[torch.Tensor],
    track_chunk_idx: Optional[torch.Tensor],
):
    """chunk_gated_delta_rule(..., use_qk_l2norm_in_kernel=True) for varlen bf16
    inputs with K = V = 128; returns (o, h or None)."""
    q, k, v, g, beta = (t.contiguous() for t in (q, k, v, g, beta))
    if not has_packed_slots(initial_state):
        initial_state = initial_state.contiguous()
    q = l2norm_fwd(q)
    k = l2norm_fwd(k)
    chunk_indices = prepare_chunk_indices(cu_seqlens, CHUNK_SIZE)
    g = chunk_local_cumsum(
        g, chunk_size=CHUNK_SIZE, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
    )
    w, u, A = chunk_gated_delta_rule_fwd_intra(
        k=k, v=v, g=g, beta=beta, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
    )
    del A
    A_qk = chunk_gated_qk(q, k, g, cu_seqlens, chunk_indices, CHUNK_SIZE)
    o, h = chunk_gated_delta_rule_fwd_h_o(
        q=q,
        k=k,
        w=w,
        u=u,
        g=g,
        A_qk=A_qk,
        scale=k.shape[-1] ** -0.5,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        inplace_update=inplace_update,
        save_h=save_h,
        track_state=track_state,
        track_chunk_idx=track_chunk_idx,
    )
    return o, h


class Gfx1250GDNKernel(TritonGDNKernel):
    """TritonGDNKernel whose extend runs chunk_gated_delta_rule_fused_o."""

    def _fused_supported(self, q, k, v, ssm_states, query_start_loc, kwargs) -> bool:
        return (
            query_start_loc is not None
            and q.dim() == 4
            and q.shape[0] == 1
            # chunk_fwd_o shrinks its chunk below 64 tokens.
            and q.shape[1] >= CHUNK_SIZE
            and q.shape[-1] == 128
            and v.shape[-1] == 128
            and v.shape[-2] % q.shape[-2] == 0
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and ssm_states.dim() == 4
            and kwargs.get("out") is None
            and kwargs.get("output_indices") is None
            and kwargs.get("chunk_indices") is None
            and not is_batch_invariant_mode_enabled()
        )

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        inplace_update: bool = True,
        use_qk_l2norm_in_kernel: bool = True,
        **kwargs,
    ) -> tuple:
        if not (
            use_qk_l2norm_in_kernel
            and self._fused_supported(q, k, v, ssm_states, query_start_loc, kwargs)
        ):
            return super().extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                inplace_update=inplace_update,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                **kwargs,
            )
        o, h = chunk_gated_delta_rule_fused_o(
            q,
            k,
            v,
            g,
            beta,
            initial_state=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            inplace_update=inplace_update,
            save_h=bool(kwargs.get("needs_track_state", False)),
            track_state=kwargs.get("track_state"),
            track_chunk_idx=kwargs.get("track_chunk_idx"),
        )
        return o.to(q.dtype), None, h
