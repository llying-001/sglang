"""Debug tools for the Qwen3.8 MoE block (task A). Both are off by default.

SGLANG_QWEN38_OPT_MOE_USTATS=<dir>: distinct experts U per layer per step. For every
MoE call inside a decode / verify / draft CUDA graph, counts the distinct expert ids
(routed + fused shared) the expert GEMMs see, in a device histogram hist[layer row,
M, U]. The ops are recorded into the graph, so every replay adds one count without a
host sync. A daemon thread saves it every 60 s to <dir>/ustats_<pid>.pt. Padded graph
rows are included: the GEMMs process them too.

SGLANG_QWEN38_OPT_MOE_DUMP=<dir>: once per process, at the third eager (prefill) call
of layers 0 and 24 with at least 64 rows (SGLANG_QWEN38_OPT_MOE_DUMP_SKIP), saves the block's input rows, router and
shared-gate weights, the routing it produced and every argument of the aiter
fused_moe call to <dir>/moe_dump_l<layer>.pt, for unit tests and microbenchmarks.
"""

import os
import threading
import time

import torch

USTATS_DIR = os.environ.get("SGLANG_QWEN38_OPT_MOE_USTATS", "")
DUMP_DIR = os.environ.get("SGLANG_QWEN38_OPT_MOE_DUMP", "")
ENABLED = bool(USTATS_DIR or DUMP_DIR)

_MAX_M = 256
_MAX_ROWS = 64
_NUM_IDS = 514  # 0-511 routed, 512 shared, 513 for negative (invalid) ids


def _capturing_decode_graph() -> bool:
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph,
    )
    from sglang.srt.model_executor.runner_utils import capture_mode

    return capture_mode.is_capture_mode and not is_in_breakable_cuda_graph()


class _UStats:
    def __init__(self, device):
        self.hist = torch.zeros(
            _MAX_ROWS, _MAX_M + 1, _NUM_IDS, dtype=torch.int64, device=device
        )
        self.one = torch.ones(1, dtype=torch.int64, device=device)
        self.rows = {}
        self.lock = threading.Lock()
        self.stream = torch.cuda.Stream(device=device)
        os.makedirs(USTATS_DIR, exist_ok=True)
        self.path = os.path.join(USTATS_DIR, f"ustats_{os.getpid()}.pt")
        threading.Thread(target=self._dump_loop, daemon=True).start()

    def row(self, key):
        with self.lock:
            if key not in self.rows:
                self.rows[key] = len(self.rows)
            return self.rows[key]

    def record(self, key, topk_ids: torch.Tensor):
        m = topk_ids.shape[0]
        if m == 0 or m > _MAX_M:
            return
        r = self.row(key)
        if r >= _MAX_ROWS:
            return
        ids = topk_ids.reshape(-1).long()
        ids = torch.where(ids < 0, torch.full_like(ids, _NUM_IDS - 1), ids)
        mask = torch.zeros(_NUM_IDS, dtype=torch.int64, device=ids.device)
        mask.index_fill_(0, ids, 1)
        u = mask[: _NUM_IDS - 1].sum().view(1)
        self.hist[r, m].index_add_(0, u, self.one)

    def save(self):
        with torch.cuda.stream(self.stream):
            hist = self.hist.to("cpu")
        with self.lock:
            rows = dict(self.rows)
        tmp = self.path + ".tmp"
        torch.save({"hist": hist, "rows": rows}, tmp)
        os.replace(tmp, self.path)

    def _dump_loop(self):
        while True:
            time.sleep(60)
            try:
                self.save()
            except Exception as e:  # never take the server down
                print(f"[qwen38_moe_debug] ustats save failed: {e}", flush=True)


_ustats = None


def record_moe_ustats(key, topk_ids: torch.Tensor):
    global _ustats
    if _ustats is None:
        # The histogram must not be allocated (and zeroed) inside a captured graph.
        if torch.cuda.is_current_stream_capturing():
            return
        _ustats = _UStats(topk_ids.device)
    if _capturing_decode_graph():
        _ustats.record(key, topk_ids)


_DUMP_LAYERS = (0, 24)
_dumped = set()
_fused_moe_capture = threading.local()


def _to_cpu(v):
    if isinstance(v, torch.Tensor):
        return v.detach().to("cpu")
    if isinstance(v, (list, tuple)):
        return type(v)(_to_cpu(x) for x in v)
    if isinstance(v, dict):
        return {k: _to_cpu(x) for k, x in v.items()}
    return v


def _install_fused_moe_wrapper():
    import aiter.fused_moe as afm

    if getattr(afm.fused_moe, "_qwen38_dump_wrapped", False):
        return
    orig = afm.fused_moe

    def wrapper(*args, **kwargs):
        slot = getattr(_fused_moe_capture, "slot", None)
        if slot is not None:
            slot["fused_moe_args"] = _to_cpu(args)
            slot["fused_moe_kwargs"] = _to_cpu(
                {k: v for k, v in kwargs.items() if k != "output"}
            )
            if kwargs.get("output") is not None:
                out = kwargs["output"]
                slot["output_spec"] = (tuple(out.shape), out.dtype)
        return orig(*args, **kwargs)

    wrapper._qwen38_dump_wrapped = True
    afm.fused_moe = wrapper


_DUMP_SKIP = int(os.environ.get("SGLANG_QWEN38_OPT_MOE_DUMP_SKIP", "2"))
_dump_seen = {}


def wants_dump(block, hidden_states: torch.Tensor) -> bool:
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph,
    )

    if not (
        bool(DUMP_DIR)
        and not block.is_nextn
        and block.layer_id in _DUMP_LAYERS
        and block.layer_id not in _dumped
        and hidden_states.shape[0] >= 64
        and not torch.cuda.is_current_stream_capturing()
        and not _capturing_decode_graph()
        and not is_in_breakable_cuda_graph()
    ):
        return False
    # Skip the first eligible calls: startup warmups may run dummy rows.
    seen = _dump_seen.get(block.layer_id, 0)
    _dump_seen[block.layer_id] = seen + 1
    return seen >= _DUMP_SKIP


def run_experts_with_dump(block, hidden_states, router_logits, topk_output):
    """Run block.experts once while saving its inputs (see the module docstring)."""
    _install_fused_moe_wrapper()
    slot = {
        "layer_id": block.layer_id,
        "hidden_states": hidden_states[:512].detach().to("cpu"),
        "gate_weight": block.gate.weight.detach().to("cpu"),
        "shared_expert_gate_weight": block.shared_expert_gate.weight.detach().to(
            "cpu"
        ),
        "router_logits": (
            router_logits[:512].detach().to("cpu")
            if router_logits is not None
            else None
        ),
        "topk_ids": topk_output.topk_ids[:512].detach().to("cpu"),
        "topk_weights": topk_output.topk_weights[:512].detach().to("cpu"),
        "topk_config": repr(block.topk.topk_config),
    }
    _fused_moe_capture.slot = slot
    try:
        out = block.experts(hidden_states, topk_output)
    finally:
        _fused_moe_capture.slot = None
    slot["output"] = out[:512].detach().to("cpu")
    _dumped.add(block.layer_id)
    os.makedirs(DUMP_DIR, exist_ok=True)
    path = os.path.join(DUMP_DIR, f"moe_dump_l{block.layer_id}.pt")
    torch.save(slot, path + ".tmp")
    os.replace(path + ".tmp", path)
    print(f"[qwen38_moe_debug] wrote {path}", flush=True)
    return out
