"""Assembly helpers shared by models that carry a QSA indexer."""

from __future__ import annotations

from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
)


def build_qsa_indexer(
    config,
    *,
    layer_id: int,
    quant_config=None,
    prefix: str = "",
    rotary_emb=None,
):

    profile = parse_qsa_profile(config)
    if profile is None:
        raise ValueError(
            "build_qsa_indexer requires a config with a QSA indexer schema"
        )
    from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

    return QSAIndexer(
        config=config,
        layer_id=layer_id,
        quant_config=quant_config,
        prefix=prefix,
        rotary_emb=rotary_emb,
    )


def get_qsa_indexer_metadata(attn_backend, layer_id: int, forward_batch):
    """Fetch indexer metadata from the backend serving this forward."""

    backend = attn_backend.resolve(forward_batch.forward_mode)
    metadata = backend.get_indexer_metadata(layer_id, forward_batch)
    if metadata is None:
        raise RuntimeError("QSA backend did not provide indexer metadata")
    return metadata


@eager_on_graph(True)
def qsa_breakable_indexer_into_bridge(layer, hidden_states, positions, output):
    """The breakable-graph prefill indexer of ``qwen4_exp._breakable_qsa_indexer``
    (SGLANG_ROCM_QSA_PREFILL_TOPK_INTO_BRIDGE): the packed prefill selection is
    written into the bridge rows ``output`` in place, and only the rows after it
    are zeroed, instead of zeroing the whole bridge and copying the selection in
    (about 132 MB each way per QSA layer at 16K tokens). Any other selection
    (a first run without a bridge, decode-like modes, CP) takes the copy."""
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    topk = layer._compute_qsa_topk_indices_eager(
        hidden_states=hidden_states,
        positions=positions,
        forward_batch=forward_batch,
        out=output,
    )
    if output is None:
        output = topk.new_empty((hidden_states.shape[0], topk.shape[1]))
        layer._qsa_prefill_topk_bridges.insert(0, output)
    rows = topk.shape[0]
    if (
        topk.data_ptr() == output.data_ptr()
        and topk.dtype == output.dtype
        and topk.dim() == 2
        and topk.stride() == output.stride()
        and topk.shape[1] == output.shape[1]
        and rows <= output.shape[0]
    ):
        output[rows:].fill_(0)
        return
    output.fill_(0)
    output[:rows].copy_(topk)


__all__ = [
    "build_qsa_indexer",
    "get_qsa_indexer_metadata",
]
