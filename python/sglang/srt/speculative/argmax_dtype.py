"""EAGLE/MTP logits left in the lm_head's dtype where only their argmax is read (SGLANG_OPT_SPEC_ARGMAX_IN_HEAD_DTYPE)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel, get_spec
from sglang.srt.utils.device import is_hip

if TYPE_CHECKING:
    from sglang.srt.layers.logits_processor import (
        LogitsProcessor,
        LogitsProcessorOutput,
    )
    from sglang.srt.managers.schedule_batch import ScheduleBatch

logger = logging.getLogger(__name__)


def _logits_processor(model: torch.nn.Module) -> Optional[LogitsProcessor]:
    """The model's LogitsProcessor, None unless it has exactly one."""
    from sglang.srt.layers.logits_processor import LogitsProcessor

    found = [m for m in model.modules() if isinstance(m, LogitsProcessor)]
    return found[0] if len(found) == 1 else None


def bind_argmax_in_head_dtype(
    *, target_runner: Any, draft_runner: Any, topk: int
) -> None:
    """Let both LogitsProcessors skip the FP32 copy on the steps whose argmax kernels
    (draft_chain_postprocess, draft_topk1_*, chain_greedy_verify) convert what they load.
    Call it before graph capture."""
    if not envs.SGLANG_OPT_SPEC_ARGMAX_IN_HEAD_DTYPE.get():
        return
    if (
        not is_hip()
        or topk != 1
        or get_spec().speculative_use_rejection_sampling
        or get_parallel().tp_size != 1
        # the canary reads the logits
        or target_runner.canary_manager is not None
        or draft_runner.canary_manager is not None
    ):
        return
    target = _logits_processor(target_runner.model)
    draft = _logits_processor(draft_runner.model)
    if draft is not None:
        # The draft's prefill (EXTEND) takes a softmax and keeps FP32.
        draft.head_dtype_modes = (ForwardMode.DECODE, ForwardMode.DRAFT_EXTEND_V2)
    if target is not None and envs.SGLANG_OPT_SPEC_FUSED_CHAIN_VERIFY.get():
        target.head_dtype_modes = (ForwardMode.TARGET_VERIFY,)
    logger.info(
        "Speculative argmax reads the lm_head dtype: draft %s, verify %s.",
        draft is not None,
        target is not None and bool(target.head_dtype_modes),
    )


def verify_reads_only_argmax(batch: ScheduleBatch) -> bool:
    """Whether nothing but the argmax of this verify's logits is read: no logprobs, no
    stage that edits them, greedy rows."""
    from sglang.srt.speculative.sharded_verify import sampling_allows_vocab_shards

    info = batch.sampling_info
    return info is not None and sampling_allows_vocab_shards(
        info.facts, return_logprob=batch.return_logprob, has_local_keys=False
    )


def logits_to_fp32(logits_output: LogitsProcessorOutput) -> Optional[torch.Tensor]:
    """The FP32 copy a verify's forward left out, stored back into ``logits_output``.
    Vocabulary shards keep their dtype: their readers convert."""
    logits = logits_output.next_token_logits
    if (
        logits is not None
        and logits_output.next_token_logits_layout is None
        and logits.dtype in (torch.bfloat16, torch.float16)
    ):
        logits = logits_output.next_token_logits = logits.float()
    return logits
