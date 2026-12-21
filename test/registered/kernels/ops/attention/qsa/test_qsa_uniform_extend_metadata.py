"""QSA graph metadata of a draft extend whose requests all extend by the same
number of rows: the one-launch form (mode 3) must fill every graph buffer exactly
as the layout launch + row-metadata launch (mode 2) do from the staged extend
lengths, including the dummy rows of padded requests."""

import itertools
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.qsa.graph_metadata import launch_graph_metadata
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

_RATIO = 4
_RING = 8
_PAGE = 16  # compressed slots per page
_REQS = 12
_POISON = -77


def _metadata(rows, max_pages, device):
    def buf(shape, dtype=torch.int32):
        return torch.full(shape, _POISON, dtype=dtype, device=device)

    indexer = SimpleNamespace(
        graph_compressed_page_table=buf((rows, max_pages)),
        graph_prefix_lengths=buf((rows,)),
        graph_compressed_lengths=buf((rows,)),
        graph_write_locs=buf((rows,)),
        decode_logical_positions=buf((rows,)),
        pending_ring_slots=buf((rows,), torch.int64),
        graph_ring_group_locs=buf((rows, _RATIO)),
        compress_ratio=_RATIO,
    )
    return SimpleNamespace(
        sequence_lengths=buf((rows,)),
        row_req_pool_indices=buf((rows,)),
        indexer_metadata=indexer,
    )


def _all_buffers(metadata):
    indexer = metadata.indexer_metadata
    return {
        "row lengths": metadata.sequence_lengths,
        "row request slots": metadata.row_req_pool_indices,
        "row prefix lengths": indexer.graph_prefix_lengths,
        "compressed lengths": indexer.graph_compressed_lengths,
        "write locs": indexer.graph_write_locs,
        "page table": indexer.graph_compressed_page_table,
        "logical positions": indexer.decode_logical_positions,
        "ring slots": indexer.pending_ring_slots,
        "ring group locs": indexer.graph_ring_group_locs,
    }


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestQSAUniformExtendMetadata(CustomTestCase):
    def _case(self, bs, padding, width, base_lens, gen, seq_dtype):
        device = "cuda"
        rows = bs * width
        full_page = _PAGE * _RATIO
        row_width = 6 * full_page
        max_pages = 6
        pool = SimpleNamespace(qsa_ring_size=_RING, qsa_compressed_page_size=_PAGE)
        # page-aligned request rows: token t of a request sits in its page t // full_page
        pages = torch.randperm(_REQS * 6 + 1, generator=gen)[: _REQS * 6].view(_REQS, 6)
        req_to_token = (
            pages.repeat_interleave(full_page, dim=1) * full_page
            + torch.arange(row_width).remainder(full_page)
        ).to(torch.int32)
        req_to_token[0] = 0
        req_to_token = req_to_token.to(device)
        req_pool = torch.randperm(_REQS - 1, generator=gen)[:bs].add(1).to(device)
        # what the draft extend stages: post-write lengths, padded requests filled
        post = torch.tensor(base_lens[:bs], dtype=seq_dtype) + width
        if padding:
            post[bs - padding :] = 1
            req_pool[bs - padding :] = 0
        post = post.to(device)
        extend_lens = torch.full((bs,), width, dtype=torch.int32, device=device)

        def run(mode):
            metadata = _metadata(rows, max_pages, device)
            launch_graph_metadata(
                mode=mode,
                bs=bs,
                num_rows=rows,
                seq_lens=post,
                req_pool_indices=req_pool,
                extend_lens=extend_lens if mode == 2 else None,
                extend_len=0 if mode == 2 else width,
                num_padding=padding,
                metadata=metadata,
                req_to_token=req_to_token,
                pool=pool,
            )
            return _all_buffers(metadata)

        stock, fused = run(2), run(3)
        label = f"{bs=} {padding=} {width=} {base_lens[:bs]=}"
        for name in stock:
            self.assertFalse(
                name.startswith("row") and bool((stock[name] == _POISON).any()),
                f"{name} left unwritten by the reference, {label}",
            )
            self.assertTrue(
                torch.equal(stock[name], fused[name]),
                f"{name} {label}:\n{stock[name].tolist()}\n{fused[name].tolist()}",
            )

    def test_matches_layout_and_row_launches(self):
        gen = torch.Generator().manual_seed(0)
        lens_sets = [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [63, 64, 65, 127, 128, 129, 255, 256],
            [300, 17, 201, 96, 1, 250, 64, 5],
        ]
        for bs, width, lens in itertools.product((1, 2, 3, 8), (1, 2, 4), lens_sets):
            for padding in sorted({0, 1, bs - 1}):
                if padding >= bs:
                    continue
                for dtype in (torch.int32, torch.int64):
                    self._case(bs, padding, width, lens, gen, dtype)


if __name__ == "__main__":
    unittest.main()
