"""Bind the two-precision greedy lm_head (kernels/ops/gemm/lmhead_two_level.py) to an EAGLE/MTP pair."""

from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel, get_spec
from sglang.srt.utils.device import is_gfx1250_supported

if TYPE_CHECKING:
    from sglang.kernels.ops.gemm.lmhead_two_level import TwoLevelHead

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class GreedyHeadBinding:
    """The FP8 copy the target and the draft scan, and the lm_heads it was made from."""

    # Also what keeps the copy's memory alive for the graphs captured on it.
    head: TwoLevelHead
    # (lm_head, LogitsProcessor) of the target, then of the draft.
    models: tuple

    def invalidate(self) -> None:
        """Turn the path off before the weights are written, until ``refresh`` succeeds.

        New forwards run the full head, and no graph captured with the copy is replayed
        (``greedy_head_retired``, and ``verify_needs_argmax_only`` for the target's)."""
        self.head.stale = True

    def refresh(self) -> Optional[str]:
        """Bring the copy up to date in place after any weight update, then turn the path on.

        If that fails, the path stays off until a later update rebuilds the copy. Returns a
        sentence for the reply to the update then, else None."""
        from sglang.kernels.ops.gemm import lmhead_two_level

        self.invalidate()
        try:
            (target_head, target_proc), (draft_head, draft_proc) = self.models
            why = _unsupported(target_head, target_proc) or _unsupported(
                draft_head, draft_proc
            )
            if target_head.weight.data_ptr() != draft_head.weight.data_ptr():
                why = why or "the draft has its own lm_head"
            if why is not None:
                raise RuntimeError(why)
            lmhead_two_level.rebuild_(self.head, target_head.weight.data)
        except Exception as e:
            note = (
                "The two-precision greedy lm_head is off: its FP8 copy could not be rebuilt "
                f"({type(e).__name__}, see the server log). Outputs stay those of the full "
                "lm_head, but decoding is slower, as the draft's CUDA graphs were captured "
                "with the copy, until a later weight update rebuilds it or a restart."
            )
            logger.exception(note)
            return note
        self.head.stale = False
        return None


def head_and_processor(model: torch.nn.Module):
    from sglang.srt.layers.logits_processor import LogitsProcessor

    processors = [m for m in model.modules() if isinstance(m, LogitsProcessor)]
    head = getattr(model, "lm_head", None)
    return head, processors[0] if len(processors) == 1 else None


def captured_greedy_head(model: torch.nn.Module) -> Optional[TwoLevelHead]:
    """The greedy head a runner about to capture ``model`` will have in its graphs, or None."""
    _, processor = head_and_processor(model)
    return getattr(processor, "greedy_head", None)


def greedy_head_retired(captured: Optional[TwoLevelHead]) -> bool:
    """Whether graphs captured with ``captured`` (``captured_greedy_head``) must not be replayed now."""
    return captured is not None and captured.stale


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
) -> Optional[GreedyHeadBinding]:
    """Build the FP8 copy and set ``greedy_head`` on both LogitsProcessors; None when off or not applicable."""
    if not envs.SGLANG_GFX1250_TWO_LEVEL_LM_HEAD.get():
        return None
    from sglang.kernels.ops.gemm import lmhead_two_level

    target_head, target_proc = head_and_processor(target_runner.model)
    draft_head, draft_proc = head_and_processor(draft_runner.model)
    why = None
    if not is_gfx1250_supported():
        why = "not gfx1250"
    elif get_parallel().tp_size != 1:
        why = "tensor parallelism"
    elif topk != 1 or get_spec().speculative_use_rejection_sampling:
        why = "the draft is not top-1 without rejection sampling"
    elif hot_token_id is not None:
        why = "a draft token map"
    elif (
        target_runner.canary_manager is not None
        or draft_runner.canary_manager is not None
    ):
        why = "the KV canary reads the logits"
    else:
        why = _unsupported(target_head, target_proc) or _unsupported(
            draft_head, draft_proc
        )
        if (
            why is None
            and target_head.weight.data_ptr() != draft_head.weight.data_ptr()
        ):
            why = "the draft has its own lm_head"
    if why is not None:
        logger.warning("Two-precision greedy lm_head off: %s.", why)
        return None
    head = lmhead_two_level.build(target_head.weight.data)
    target_proc.greedy_head = draft_proc.greedy_head = head
    draft_proc.greedy_head_is_draft = True
    if envs.SGLANG_GFX1250_TWO_LEVEL_LM_HEAD_ROW_MAX.get():
        draft_proc.greedy_row_max = True
        # Only the fused chain verify starts from the maxima; the rest would rebuild logits.
        target_proc.greedy_row_max = (
            envs.SGLANG_OPT_SPEC_FUSED_CHAIN_VERIFY.get()
            and not envs.SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH.get()
        )
    logger.info(
        "Two-precision greedy lm_head on: %d rows, %.2f GB for the FP8 copy, %.2f GB left "
        "before graph capture (each verify size now records two graphs). Row maxima "
        "instead of logits: draft %s, verify %s.",
        target_head.weight.shape[0],
        head.nbytes() / 1e9,
        torch.cuda.mem_get_info()[0] / 1e9,
        draft_proc.greedy_row_max,
        target_proc.greedy_row_max,
    )
    return GreedyHeadBinding(
        head=head, models=((target_head, target_proc), (draft_head, draft_proc))
    )
