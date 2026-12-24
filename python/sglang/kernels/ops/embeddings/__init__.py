"""Embedding kernels."""

from sglang.kernels import spec
from sglang.kernels.registry import register_op
from sglang.kernels.spec import CapabilityRequirement, KernelBackend

register_op("embeddings.vocab_parallel_embedding", KernelBackend.TRITON)
register_op("embeddings.engram_gather", KernelBackend.TRITON)
register_op(
    "embeddings.engram_gather_host_int8",
    KernelBackend.TRITON,
    capabilities=frozenset({CapabilityRequirement.NPU}),
)
register_op(
    "embeddings.engram_rows_to_token_major",
    KernelBackend.TRITON,
    module="engram_gather",
)
register_op("embeddings.engram_hash_ids", KernelBackend.TRITON, module="engram_hash")
register_op(
    "embeddings.engram_hash_ids_and_commit", KernelBackend.TRITON, module="engram_hash"
)
register_op(
    "embeddings.engram_commit_history", KernelBackend.TRITON, module="engram_hash"
)
register_op("embeddings.fused_engram_gate", KernelBackend.TRITON, module="engram_gate")

__all__ = []


# Public entry points inventoried by logical operator group (RFC #29630).
for _op in (
    "embeddings.fused_qwen4_ngram_hash",
    "embeddings.fused_qwen4_ple_verify_prologue",
    "embeddings.fused_scaled_embed",
    "embeddings.repeat_columns",
):
    register_op(_op, KernelBackend.TRITON, spec.CUDA_ONLY, module="qwen4_ngram")
del _op
