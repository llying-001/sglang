"""Bind the two-precision greedy lm_head (kernels/ops/gemm/lmhead_two_level.py) to an EAGLE/MTP pair."""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel, get_spec
from sglang.srt.utils.device import is_gfx1250_supported

logger = logging.getLogger(__name__)


def _head_and_processor(model: torch.nn.Module):
    from sglang.srt.layers.logits_processor import LogitsProcessor

    processors = [m for m in model.modules() if isinstance(m, LogitsProcessor)]
    head = getattr(model, "lm_head", None)
    return head, processors[0] if len(processors) == 1 else None


def _unsupported(head: Any, processor: Any) -> Optional[str]:
    """Why this lm_head's output is not the plain BF16 GEMM the scan reproduces, or None."""
    from sglang.srt.layers.logits_processor import (
        _aiter_lm_head_ok,
        should_apply_lm_head_quant_method,
    )

    if processor is None:
        return "not exactly one LogitsProcessor"
    weight = getattr(head, "weight", None)
    if weight is None or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        return "the lm_head is not a contiguous BF16 weight"
    if hasattr(head, "set_lora") or should_apply_lm_head_quant_method(
        head, getattr(head, "quant_method", None)
    ):
        return "the lm_head runs another method"
    # A cropped or masked column could set the filter's limit and drop the real argmax.
    if not weight.shape[0] == processor.vocab_size == processor.valid_vocab_limit:
        return "some lm_head rows are not vocabulary"
    if (
        processor.use_fp32_lm_head
        or processor.use_fp32_lm_head_output
        or processor.rl_on_policy_target is not None
        or processor.final_logit_softcapping is not None
        or processor.logit_scale not in (None, 1.0)
        or processor.verify_lm_head is not None
        or processor.beam_trie_output_head is not None
        or processor.return_full_logits
    ):
        return "the logits are not the plain BF16 head's"
    if not _aiter_lm_head_ok(weight[:1], weight):
        return "the BF16 head does not run aiter's GEMM"
    return None


@torch.no_grad()
def bind_greedy_head(
    *, target_runner: Any, draft_runner: Any, topk: int, hot_token_id: Any
) -> Optional[tuple]:
    """Build the FP8 copy and set ``greedy_head`` on both LogitsProcessors; None when off or not applicable."""
    if not envs.SGLANG_GFX1250_TWO_LEVEL_LM_HEAD.get():
        return None
    from sglang.kernels.ops.gemm import lmhead_two_level

    target_head, target_proc = _head_and_processor(target_runner.model)
    draft_head, draft_proc = _head_and_processor(draft_runner.model)
    why = None
    if not is_gfx1250_supported():
        why = "not gfx1250"
    elif get_parallel().tp_size != 1:
        why = "tensor parallelism"
    elif topk != 1 or get_spec().speculative_use_rejection_sampling:
        why = "the draft is not top-1 without rejection sampling"
    elif hot_token_id is not None:
        why = "a draft token map"
    elif target_runner.canary_manager is not None or draft_runner.canary_manager is not None:
        why = "the KV canary reads the logits"
    else:
        why = _unsupported(target_head, target_proc) or _unsupported(
            draft_head, draft_proc
        )
        if why is None and target_head.weight.data_ptr() != draft_head.weight.data_ptr():
            why = "the draft has its own lm_head"
    if why is not None:
        logger.warning("Two-precision greedy lm_head off: %s.", why)
        return None
    head = lmhead_two_level.build(target_head.weight.data)
    target_proc.greedy_head = draft_proc.greedy_head = head
    draft_proc.greedy_head_is_draft = True
    logger.info(
        "Two-precision greedy lm_head on: %d rows, %.2f GB for the FP8 copy.",
        target_head.weight.shape[0],
        head.nbytes() / 1e9,
    )
    return target_proc, target_head


@torch.no_grad()
def refresh_greedy_head(source: tuple) -> None:
    """Rebuild the FP8 copy in place after a weight update; captured graphs keep their pointers."""
    from sglang.kernels.ops.gemm import lmhead_two_level

    processor, lm_head = source
    new = lmhead_two_level.build(lm_head.weight.data)
    for name in ("weight", "scale", "err", "norm"):
        getattr(processor.greedy_head, name).copy_(getattr(new, name))
