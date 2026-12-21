"""fused_replay_metadata must fill every buffer exactly as the reference chain.

The reference is what ``MambaAttnBackendBase._replay_metadata`` launches for a
static hybrid pool, one or two ops per buffer:

    fused_replay_state_indices(...)                     # state slots, zero padded rows
    track_buf.copy_(track_indices[:bs])                 # mamba-track slots
    query_start_loc: arange(0, bs * N + 1, N), the padded tail at valid_bs * N
    rows[:bs].copy_(req_pool_indices[:bs]); padded rows zeroed
    units[:bs].copy_(req_pool_indices[:bs].to(int32)); padded rows -1

over a bs x num_padding x tokens-per-request matrix, on guard-padded buffers.
"""

import itertools
import unittest

import torch

from sglang.kernels.ops.mamba.mamba_state_indices_triton import (
    fused_replay_metadata,
    fused_replay_state_indices,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

_GUARD = 8
_POISON = -4242
_REQ_POOL_SIZE = 160
_MAMBA_POOL_SIZE = 4096


def _buffers(bs, device):
    def buf(n, dtype):
        return torch.full((n + _GUARD,), _POISON, dtype=dtype, device=device)

    return {
        "state": buf(bs, torch.int32),
        "rows": buf(bs, torch.int64),
        "units": buf(bs, torch.int32),
        "track": buf(bs, torch.int64),
        "qsl": buf(bs + 1, torch.int32),
    }


def _reference(req, mapping, track, out, valid_bs, bs, tokens, v2p, parts):
    fused_replay_state_indices(
        req_pool_indices=req,
        mamba_index_mapping=mapping,
        out_state_indices=out["state"],
        valid_bs=valid_bs,
        total_bs=bs,
        v2p=v2p,
    )
    padding = bs - valid_bs
    if "track" in parts:
        out["track"][:bs].copy_(track[:bs])
    cached = torch.arange(0, 4096 * tokens + 1, tokens, dtype=torch.int32).to(
        req.device
    )
    qsl = out["qsl"][: bs + 1]
    if padding == 0:
        qsl.copy_(cached[: bs + 1])
    else:
        qsl[:valid_bs].copy_(cached[:valid_bs])
        qsl[valid_bs:].fill_(valid_bs * tokens)
    if "rows" in parts:
        out["rows"][:bs].copy_(req[:bs])
        if padding:
            out["rows"][valid_bs:bs].zero_()
    if "units" in parts:
        out["units"][:bs].copy_(req[:bs].to(torch.int32))
        if padding:
            out["units"][valid_bs:bs].fill_(-1)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestFusedReplayMetadata(CustomTestCase):
    def _case(self, bs, padding, tokens, parts, with_v2p, gen):
        device = "cuda"
        valid_bs = bs - padding
        req = torch.randint(
            0, _REQ_POOL_SIZE, (bs + _GUARD,), generator=gen, dtype=torch.int64
        )
        req[bs:] = _POISON
        mapping = torch.randint(
            0, _MAMBA_POOL_SIZE, (_REQ_POOL_SIZE,), generator=gen, dtype=torch.int32
        ).to(device)
        v2p = None
        if with_v2p:
            v2p = torch.randperm(_MAMBA_POOL_SIZE + 1, generator=gen).to(device)
        track = torch.randint(
            -1, _MAMBA_POOL_SIZE, (bs + _GUARD,), generator=gen, dtype=torch.int64
        ).to(device)
        req_ref, req_fused = req.to(device), req.clone().to(device)
        ref, fused = _buffers(bs, device), _buffers(bs, device)
        _reference(req_ref, mapping, track, ref, valid_bs, bs, tokens, v2p, parts)
        view = fused_replay_metadata(
            req_pool_indices=req_fused,
            mamba_index_mapping=mapping,
            out_state_indices=fused["state"],
            valid_bs=valid_bs,
            total_bs=bs,
            query_start_loc=fused["qsl"],
            tokens_per_request=tokens,
            v2p=v2p,
            request_rows=fused["rows"] if "rows" in parts else None,
            request_units=fused["units"] if "units" in parts else None,
            track_indices=track if "track" in parts else None,
            out_track_indices=fused["track"],
        )
        label = f"{bs=} {padding=} {tokens=} {parts=} {with_v2p=}"
        self.assertEqual(view.shape[0], bs, label)
        self.assertTrue(torch.equal(req_ref, req_fused), f"req_pool_indices {label}")
        for name in ref:
            self.assertTrue(
                torch.equal(ref[name], fused[name]),
                f"{name} {label}: {ref[name].tolist()} != {fused[name].tolist()}",
            )

    def test_matches_reference_chain(self):
        gen = torch.Generator().manual_seed(0)
        all_parts = ("rows", "units", "track")
        part_sets = [
            (),
            all_parts,
            ("rows",),
            ("units", "track"),
        ]
        for bs, tokens in itertools.product((1, 2, 3, 7, 32, 63, 64, 65, 200), (1, 4)):
            for padding in sorted({0, 1, bs // 2, bs - 1, bs}):
                if padding > bs:
                    continue
                for parts in part_sets:
                    self._case(bs, padding, tokens, parts, False, gen)
                self._case(bs, padding, tokens, all_parts, True, gen)

    def test_launch_paths_agree(self):
        """The direct launch and Triton's launch fill the same bytes."""
        from sglang.kernels import fast_launch as fl

        gen = torch.Generator().manual_seed(1)
        saved = fl._ENABLED
        try:
            for enabled in (True, False):
                fl._ENABLED = enabled
                for bs, padding in ((1, 0), (5, 2), (64, 0)):
                    self._case(bs, padding, 4, ("rows", "units", "track"), False, gen)
        finally:
            fl._ENABLED = saved


if __name__ == "__main__":
    unittest.main()
