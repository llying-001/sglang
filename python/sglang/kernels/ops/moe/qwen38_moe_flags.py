"""Switches of the Qwen3.8-Flash-Next MoE optimizations (task A); all default off.

SGLANG_QWEN38_OPT_MOE_ROUTER  fused routing front (qwen38_router_topk.py)
SGLANG_QWEN38_OPT_MOE_SORT    read by aiter: fused route+psum sorting for E = 513
SGLANG_QWEN38_OPT_MOE_SMALLM  read by aiter: small-M expert GEMM tiles
SGLANG_QWEN38_OPT_MOE_PRESORT the router also builds aiter's route layout (needs ROUTER and
                              SORT); experimental, slower than aiter's sort kernel above M = 1
SGLANG_QWEN38_OPT_MOE_PSUMFOLD the router claims the route slots and aiter's quant kernel
                              derives the expert starts (no sort launch; needs ROUTER and SORT;
                              takes precedence over PRESORT)
"""

import os


def _on(name: str) -> bool:
    return os.environ.get(name, "0").lower() in ("1", "true", "yes", "on")


ROUTER = _on("SGLANG_QWEN38_OPT_MOE_ROUTER")
SORT = _on("SGLANG_QWEN38_OPT_MOE_SORT")
SMALLM = _on("SGLANG_QWEN38_OPT_MOE_SMALLM")
PRESORT = _on("SGLANG_QWEN38_OPT_MOE_PRESORT")
PSUMFOLD = _on("SGLANG_QWEN38_OPT_MOE_PSUMFOLD")
