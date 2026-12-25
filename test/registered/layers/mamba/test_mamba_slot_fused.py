"""Unit tests for the fused conv-slot clear/copy kernels
(srt/mem_cache/mamba_slot_fused.py), checked bit-exact against the per-tensor
reference loop that MambaPool.clear_slots / copy_from fall back to.

Covers heterogeneous conv shapes, single- and multi-layer pools, single /
partial / full index sets, int32 indices, and the strided per-slot-envelope
layout used by page-major / unified pools.

Runs on whichever Triton-capable accelerator is present, not CUDA only: the
descriptor packs ``data_ptr()`` values, which only overflows off CUDA (#35047).
"""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.environ import envs
from sglang.srt.mem_cache import mamba_slot_fused
from sglang.srt.mem_cache.mamba_slot_fused import (
    build_conv_slot_descriptor,
    can_fuse_state_slots,
    fused_clear_conv_slots,
    fused_clear_state_slots,
    fused_copy_conv_slots,
    fused_copy_state_slots,
    warmup_fused_copy_conv_slots,
)
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.utils import get_device, is_gfx1250_supported
from sglang.srt.utils.device import get_device_module
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_xpu_ci,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=13, stage="base-b", runner_config="1-gpu-small")
register_xpu_ci(est_time=20, suite="extra-test-1-gpu-xpu")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")

# Backends these kernels are verified against; extend as others gain Triton.
TRITON_DEVICES = ("cuda", "xpu")


def _triton_device():
    # get_device() raises when the host has no accelerator; importing this
    # module must not.
    try:
        device = get_device()
    except RuntimeError:
        return None
    return device if device in TRITON_DEVICES else None


DEVICE = _triton_device()

CONV_LEN = 3
# Representative hybrid conv-state trailing dims (a couple of KV-projection
# streams + wider residual streams); only the trailing dim differs.
HETERO_DIMS = [128, 128, 256, 256, 6144, 6144]

# (dims, num_layers, pool_size)
CONFIGS = [
    (HETERO_DIMS, 1, 460),  # single-layer draft pool, realistic size
    (HETERO_DIMS, 3, 128),  # multi-layer
    ([128], 1, 64),  # single conv tensor
    ([256, 6144], 2, 32),  # mixed shapes, 2 layers
]


class TestMambaSlotFusedWarmup(CustomTestCase):
    def test_warmup_uses_disjoint_one_slot_cow_indices(self):
        convs = [torch.zeros(1, 2, CONV_LEN, 8, dtype=torch.bfloat16)]
        desc = build_conv_slot_descriptor(convs)
        with patch(
            "sglang.srt.mem_cache.mamba_slot_fused.fused_copy_conv_slots"
        ) as copy:
            warmup_fused_copy_conv_slots(desc)

        copy.assert_called_once()
        called_desc, src, dst = copy.call_args.args
        self.assertIs(called_desc, desc)
        self.assertEqual(src.dtype, torch.int32)
        self.assertEqual(dst.dtype, torch.int32)
        self.assertEqual(src.tolist(), [0])
        self.assertEqual(dst.tolist(), [1])


def _make_convs(dims, num_layers, pool, device, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    return [
        torch.randn(
            num_layers,
            pool,
            CONV_LEN,
            d,
            dtype=torch.bfloat16,
            device=device,
            generator=g,
        )
        for d in dims
    ]


def _envelope_views(buf, dims, num_layers, pool):
    """Strided per-slot-envelope views (page-major / unified layout): each conv
    tensor is a slice inside a shared per-slot entry, so slot_stride is the whole
    envelope, not the feature length."""
    envelope = buf.shape[2]
    views, off = [], 0
    for d in dims:
        views.append(
            torch.as_strided(
                buf,
                size=(num_layers, pool, CONV_LEN, d),
                stride=(pool * envelope, envelope, d, 1),
                storage_offset=off,
            )
        )
        off += CONV_LEN * d
    return views


def _ref_clear(convs, idx):
    for t in convs:
        t[:, idx] = 0


def _ref_copy(convs, src, dst):
    for t in convs:
        t[:, dst] = t[:, src]


@unittest.skipUnless(
    DEVICE is not None,
    f"fused conv-slot kernels need one of {TRITON_DEVICES}",
)
class TestMambaSlotFused(CustomTestCase):
    def test_clear_matches_reference(self):
        dev = DEVICE
        for dims, num_layers, pool in CONFIGS:
            for n in sorted({1, pool // 3, pool}):  # single / partial / all slots
                with self.subTest(dims=dims, num_layers=num_layers, pool=pool, n=n):
                    base = _make_convs(dims, num_layers, pool, dev, seed=0)
                    idx = torch.randperm(pool, device=dev)[:n].to(torch.int64)
                    ref = [t.clone() for t in base]
                    got = [t.clone() for t in base]
                    _ref_clear(ref, idx)
                    fused_clear_conv_slots(build_conv_slot_descriptor(got), idx)
                    get_device_module().synchronize()
                    for r, g in zip(ref, got):
                        self.assertTrue(torch.equal(r, g))
                    # Cleared slots are exactly zero; the rest is untouched.
                    keep = torch.ones(pool, dtype=torch.bool, device=dev)
                    keep[idx] = False
                    for g, b in zip(got, base):
                        self.assertTrue((g[:, idx] == 0).all().item())
                        self.assertTrue(torch.equal(g[:, keep], b[:, keep]))

    def test_copy_matches_reference(self):
        dev = DEVICE
        for dims, num_layers, pool in CONFIGS:
            with self.subTest(dims=dims, num_layers=num_layers, pool=pool):
                base = _make_convs(dims, num_layers, pool, dev, seed=1)
                perm = torch.randperm(pool, device=dev)
                n = max(1, pool // 4)
                src = perm[:n].to(torch.int64)  # disjoint from dst (COW invariant)
                dst = perm[n : 2 * n].to(torch.int64)
                ref = [t.clone() for t in base]
                got = [t.clone() for t in base]
                _ref_copy(ref, src, dst)
                fused_copy_conv_slots(build_conv_slot_descriptor(got), src, dst)
                get_device_module().synchronize()
                for r, g in zip(ref, got):
                    self.assertTrue(torch.equal(r, g))

    def test_strided_envelope_layout(self):
        # Page-major / unified pools store conv tensors as strided views into a
        # shared per-slot envelope (slot_stride = whole entry >> feat). The
        # kernel reads real strides, so it must handle this; the whole envelope
        # buffer (including the other streams' bytes in each slot) must be
        # bit-exact vs the reference, proving no cross-stream clobber.
        dev = DEVICE
        num_layers, pool = 2, 48
        dims = [128, 256, 6144]
        envelope = sum(CONV_LEN * d for d in dims)
        g = torch.Generator(device=dev).manual_seed(4)
        buf = torch.randn(
            num_layers, pool, envelope, dtype=torch.bfloat16, device=dev, generator=g
        )
        v0 = _envelope_views(buf, dims, num_layers, pool)[0]
        self.assertFalse(v0.is_contiguous())  # strided view...
        self.assertTrue(v0[0, 0].is_contiguous())  # ...but per-slot block is not

        idx = torch.tensor([2, 7, 40], dtype=torch.int64, device=dev)
        ref_buf = buf.clone()
        got_buf = buf.clone()
        _ref_clear(_envelope_views(ref_buf, dims, num_layers, pool), idx)
        fused_clear_conv_slots(
            build_conv_slot_descriptor(
                _envelope_views(got_buf, dims, num_layers, pool)
            ),
            idx,
        )
        get_device_module().synchronize()
        self.assertTrue(torch.equal(ref_buf, got_buf))

        # copy on the same strided layout
        src = torch.tensor([1, 20], dtype=torch.int64, device=dev)
        dst = torch.tensor([30, 45], dtype=torch.int64, device=dev)
        ref_buf = buf.clone()
        got_buf = buf.clone()
        _ref_copy(_envelope_views(ref_buf, dims, num_layers, pool), src, dst)
        fused_copy_conv_slots(
            build_conv_slot_descriptor(
                _envelope_views(got_buf, dims, num_layers, pool)
            ),
            src,
            dst,
        )
        get_device_module().synchronize()
        self.assertTrue(torch.equal(ref_buf, got_buf))

    def test_empty_indices_is_noop(self):
        dev = DEVICE
        base = _make_convs(HETERO_DIMS, 1, 16, dev, seed=2)
        got = [t.clone() for t in base]
        empty = torch.empty(0, dtype=torch.int64, device=dev)
        desc = build_conv_slot_descriptor(got)
        fused_clear_conv_slots(desc, empty)
        fused_copy_conv_slots(desc, empty, empty)
        get_device_module().synchronize()
        for b, g in zip(base, got):
            self.assertTrue(torch.equal(b, g))

    def test_int32_indices_accepted(self):
        # deferred-clear/COW indices are staged as int32; the wrappers must upcast.
        dev = DEVICE
        base = _make_convs(HETERO_DIMS, 1, 32, dev, seed=3)
        idx = torch.tensor([1, 5, 9], dtype=torch.int32, device=dev)
        ref = [t.clone() for t in base]
        got = [t.clone() for t in base]
        _ref_clear(ref, idx.long())
        fused_clear_conv_slots(build_conv_slot_descriptor(got), idx)
        get_device_module().synchronize()
        for r, g in zip(ref, got):
            self.assertTrue(torch.equal(r, g))


@unittest.skipUnless(DEVICE == "cuda", "the state-slot kernels serve CUDA / ROCm only")
class TestStateSlotsFused(CustomTestCase):
    def test_state_copy_matches_reference(self):
        # (layers, slots, per-slot shape, dtype, slots to copy); the odd block is
        # shorter than one BLOCK of the kernel.
        for layers, pool, shape, dtype, n in (
            (3, 7, (6, 32, 64), torch.bfloat16, 1),
            (2, 9, (6, 32, 64), torch.float32, 3),
            (2, 5, (3, 4, 20), torch.bfloat16, 2),
        ):
            for index_dtype in (torch.int32, torch.int64):
                with self.subTest(shape=shape, dtype=dtype, index=index_dtype):
                    base = torch.randn(layers, pool, *shape, device=DEVICE).to(dtype)
                    perm = torch.randperm(pool, device=DEVICE).to(index_dtype)
                    src, dst = perm[:n], perm[n : 2 * n]
                    ref, got = base.clone(), base.clone()
                    _ref_copy([ref], src.long(), dst.long())
                    self.assertTrue(can_fuse_state_slots(got))
                    fused_copy_state_slots(got, src, dst)
                    self.assertTrue(torch.equal(ref, got))
                    _ref_clear([ref], src.long())
                    fused_clear_state_slots(got, src)
                    self.assertTrue(torch.equal(ref, got))

    @unittest.skipUnless(DEVICE == "cuda" and is_gfx1250_supported(), "gfx1250 only")
    def test_state_copy_far_offsets(self):
        # A pool of 9.4 GB: a 32-bit byte offset would wrap to another slot. Only the
        # touched slots are written.
        pool = torch.empty(2, 3000, 48, 128, 128, dtype=torch.bfloat16, device=DEVICE)
        src, dst = (torch.tensor([i], device=DEVICE) for i in (2900, 2999))
        value = torch.randn(2, 1, 48, 128, 128).to(torch.bfloat16)
        pool[:, 2900:2901] = value.to(DEVICE)
        pool[:, 2999:] = float("nan")
        fused_copy_state_slots(pool, src, dst)
        self.assertTrue(torch.equal(pool[:, 2999:].cpu(), value))
        self.assertTrue(torch.equal(pool[:, 2900:2901].cpu(), value))
        fused_clear_state_slots(pool, dst)
        self.assertTrue((pool[:, 2999:] == 0).all().item())
        self.assertTrue(torch.equal(pool[:, 2900:2901].cpu(), value))

    def test_state_copy_strided_slots(self):
        # The state inside a wider per-slot entry: the other bytes stay.
        buf = torch.randn(2, 6, 5000, device=DEVICE).to(torch.bfloat16)
        view = lambda b: b[:, :, 200:4296].unflatten(2, (4, 32, 32))
        src = torch.tensor([4, 1], device=DEVICE)
        dst = torch.tensor([0, 5], device=DEVICE)
        ref, got = buf.clone(), buf.clone()
        _ref_copy([view(ref)], src, dst)
        self.assertTrue(can_fuse_state_slots(view(got)))
        fused_copy_state_slots(view(got), src, dst)
        self.assertTrue(torch.equal(ref, got))
        _ref_clear([view(ref)], dst)
        fused_clear_state_slots(view(got), dst)
        self.assertTrue(torch.equal(ref, got))

    def test_declines_slots_without_whole_words(self):
        for shape, dtype, served in (
            ((2, 5, 4, 4), torch.bfloat16, True),
            ((2, 5, 4, 3), torch.bfloat16, False),
            ((2, 5, 4, 2), torch.float32, True),
            ((2, 5, 4, 1), torch.float32, False),
            ((2, 0, 4, 4), torch.bfloat16, False),
        ):
            with self.subTest(shape=shape, dtype=dtype):
                state = torch.ones(shape, dtype=dtype, device=DEVICE)
                self.assertEqual(can_fuse_state_slots(state), served)
                if served:
                    fused_clear_state_slots(state, torch.tensor([1], device=DEVICE))
                    self.assertEqual(state.sum(), state[:, 1:].numel())
        self.assertFalse(can_fuse_state_slots(torch.ones(2, 5, 4, 4)))

    @unittest.skipUnless(is_gfx1250_supported(), "gfx1250 only")
    def test_pool_ops_run_what_the_warmup_built(self):
        kernels = (
            mamba_slot_fused._state_slot_copy_kernel,
            mamba_slot_fused._state_slot_clear_kernel,
        )

        def variants():
            caches = [c for k in kernels for c in k.device_caches.values()]
            return sum(len(c[0] if isinstance(c, tuple) else c) for c in caches)

        shape = Mamba2StateShape.create(
            tp_world_size=1,
            intermediate_size=512,
            n_groups=2,
            num_heads=4,
            head_dim=128,
            state_size=128,
            conv_kernel=4,
        )
        with envs.SGLANG_MAMBA_SSM_DTYPE.override("bfloat16"):
            pool = HybridReqToTokenPool(
                size=4,
                mamba_size=8,
                mamba_spec_state_size=4,
                row_width=16,
                device=DEVICE,
                enable_memory_saver=False,
                cache_params=Mamba2CacheParams(shape=shape, layers=[0, 1]),
                mamba_layer_ids=[0, 1],
                enable_mamba_extra_buffer=False,
                speculative_num_draft_tokens=3,
            ).mamba_pool
        built = variants()
        self.assertGreaterEqual(built, 2)
        states = [pool.mamba_cache.temporal, *pool.mamba_cache.conv]
        for state in states:
            state.normal_()
        want = [state.clone() for state in states]
        with (
            patch.object(
                mamba_slot_fused, "fused_copy_state_slots", wraps=fused_copy_state_slots
            ) as copy,
            patch.object(
                mamba_slot_fused,
                "fused_clear_state_slots",
                wraps=fused_clear_state_slots,
            ) as clear,
        ):
            for dtype in (torch.int64, torch.int32):
                # The batch concatenates slot ids that it cut out of the free list.
                free = torch.arange(1, 9, device=DEVICE, dtype=dtype)
                for src, dst in (
                    (free[:1], torch.cat([free[3:4]])),
                    (torch.cat([free[1:2], free[5:6]]), free[6:8]),
                ):
                    pool.copy_from(src, dst)
                    _ref_copy(want, src.long(), dst.long())
                for slots in (free[2:3], torch.cat([free[4:5], free[1:2]])):
                    pool.clear_slots(slots)
                    _ref_clear(want, slots.long())
        self.assertEqual((copy.call_count, clear.call_count), (4, 4))
        self.assertEqual(variants(), built)
        for state, expected in zip(states, want):
            self.assertTrue(torch.equal(state, expected))


if __name__ == "__main__":
    unittest.main()
