"""gfx1250 HC prefill mix (Triton / Gluon up kernel, inject partials) and the combine
from those partials vs torch."""

import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.elementwise import hc_triton
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=40, stage="base-a-jit-kernel-unit", runner_config="amd")

HC, HS, R, EPS = 4, 2560, 320, 1e-6


def _torch_mix(x, w_down, w_up):
    act = F.silu(F.linear(x.float(), w_down.float()) / HC).to(x.dtype)
    gate = torch.sigmoid(F.linear(act.float(), w_up.float())).view(-1, HC, HS)
    return (gate * x.float().view(-1, HC, HS)).mean(dim=1)


def _torch_parts(x, inject):
    # [HS / 64, rows, HC]: the inject dots per 64-column block of every branch.
    xb = x.float().view(-1, HC, HS // 64, 64)
    return torch.einsum("mcnj,ocnj->nmo", xb, inject.float().view(HC, HC, HS // 64, 64))


def _torch_combine_norm(block, residual, dots, norm_weight):
    gates = (2 * torch.sigmoid(dots / HC)).unsqueeze(-1)
    mixed = (residual.float().view(-1, HC, HS) + gates * block.float().unsqueeze(1)).to(
        residual.dtype
    )
    x = mixed.float()
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS)
    normalized = (x * inv_rms * (1.0 + norm_weight.float().view(1, HC, HS))).to(
        residual.dtype
    )
    return mixed.flatten(1), normalized.flatten(1)


@unittest.skipUnless(
    is_hip() and torch.cuda.is_available() and hc_triton._is_gfx1250(),
    "gfx1250-only kernels",
)
class TestHcMixPrefillHip(CustomTestCase):
    def setUp(self):
        torch.manual_seed(5)
        dev = torch.device("cuda")
        self.w_down = (torch.randn(R, HC * HS, device=dev) * 0.01).to(torch.bfloat16)
        self.w_up = (torch.randn(HC * HS, R, device=dev) * 0.05).to(torch.bfloat16)
        self.inject = (torch.randn(HC, HC * HS, device=dev) * 0.02).to(torch.bfloat16)

    def _x(self, rows):
        return torch.randn(rows, HC * HS, device="cuda").to(torch.bfloat16)

    def test_mix_prefill(self):
        for rows in (2048, 3001):
            x = self._x(rows)
            ref = _torch_mix(x, self.w_down, self.w_up)
            for gluon_up in (False, True):
                with self.subTest(rows=rows, gluon_up=gluon_up):
                    got = hc_triton.hc_mix_prefill(
                        x, self.w_down, self.w_up, HC, HS, gluon_up
                    )
                    torch.testing.assert_close(got.float(), ref, rtol=2e-2, atol=2e-2)

    def test_mix_prefill_inject(self):
        for rows in (2048, 3001):
            x = self._x(rows)
            ref = _torch_mix(x, self.w_down, self.w_up)
            ref_p = _torch_parts(x, self.inject)
            outs = {}
            for gluon_up in (False, True):
                with self.subTest(rows=rows, gluon_up=gluon_up):
                    out, parts = hc_triton.hc_mix_prefill_inject(
                        x, self.w_down, self.w_up, self.inject, HC, HS, gluon_up
                    )
                    torch.testing.assert_close(out.float(), ref, rtol=2e-2, atol=2e-2)
                    torch.testing.assert_close(parts, ref_p, rtol=1e-4, atol=1e-4)
                    outs[gluon_up] = parts
            # Same MMA partial sums in both kernels.
            torch.testing.assert_close(outs[True], outs[False], rtol=0, atol=0)

    def test_down_alpha(self):
        for rows in (2048, 3001):
            x = self._x(rows)
            # beta=0 must ignore the input, even NaN.
            nan_in = torch.full((), float("nan"), device="cuda", dtype=x.dtype)
            act = torch.addmm(nan_in, x, self.w_down.t(), beta=0, alpha=1.0 / HC)
            ref_act = F.linear(x, self.w_down).mul_(1.0 / HC)
            torch.testing.assert_close(act, ref_act, rtol=0, atol=0)
            for gluon_up in (False, True):
                with self.subTest(rows=rows, gluon_up=gluon_up):
                    ref = hc_triton.hc_mix_prefill(
                        x, self.w_down, self.w_up, HC, HS, gluon_up
                    )
                    got = hc_triton.hc_mix_prefill(
                        x, self.w_down, self.w_up, HC, HS, gluon_up, True
                    )
                    torch.testing.assert_close(got, ref, rtol=0, atol=0)
                    ref_o, ref_p = hc_triton.hc_mix_prefill_inject(
                        x, self.w_down, self.w_up, self.inject, HC, HS, gluon_up
                    )
                    got_o, got_p = hc_triton.hc_mix_prefill_inject(
                        x, self.w_down, self.w_up, self.inject, HC, HS, gluon_up, True
                    )
                    torch.testing.assert_close(got_o, ref_o, rtol=0, atol=0)
                    torch.testing.assert_close(got_p, ref_p, rtol=0, atol=0)

    def test_down_hipb(self):
        import aiter

        for rows in (2048, 3001, 6144, 10240, 16001):
            x = self._x(rows)
            served = F.silu(F.linear(x, self.w_down).mul_(1.0 / HC))
            got = hc_triton._mix_lowrank_act(x, self.w_down, HC, False, True)
            lo, hi = hc_triton._DOWN_HIPB_SKIP_ROWS
            with self.subTest(rows=rows):
                if lo < rows < hi:
                    torch.testing.assert_close(got, served, rtol=0, atol=0)
                    continue
                sol = hc_triton._down_hipb_solution(x, self.w_down)
                self.assertGreaterEqual(sol, 0)
                down = aiter.hipb_mm(x, self.w_down.t(), sol, None, x.dtype)
                ref = F.silu(down.mul_(1.0 / HC))
                torch.testing.assert_close(got, ref, rtol=0, atol=0)
                torch.testing.assert_close(got, served, rtol=2**-6, atol=1e-3)
                for gluon_up in (False, True):
                    ref_o = hc_triton.hc_mix_prefill(
                        x, self.w_down, self.w_up, HC, HS, gluon_up
                    )
                    got_o = hc_triton.hc_mix_prefill(
                        x, self.w_down, self.w_up, HC, HS, gluon_up, False, True
                    )
                    torch.testing.assert_close(got_o, ref_o, rtol=2e-2, atol=2e-2)
                    ref_o, ref_p = hc_triton.hc_mix_prefill_inject(
                        x, self.w_down, self.w_up, self.inject, HC, HS, gluon_up
                    )
                    got_o, got_p = hc_triton.hc_mix_prefill_inject(
                        x,
                        self.w_down,
                        self.w_up,
                        self.inject,
                        HC,
                        HS,
                        gluon_up,
                        False,
                        True,
                    )
                    torch.testing.assert_close(got_o, ref_o, rtol=2e-2, atol=2e-2)
                    torch.testing.assert_close(got_p, ref_p, rtol=2e-2, atol=2e-2)

    def test_combine_parts(self):
        for rows in (1, 7, 2048):
            with self.subTest(rows=rows):
                block = torch.randn(rows, HS, device="cuda").to(torch.bfloat16)
                residual = (torch.randn(rows, HC * HS, device="cuda") * 3).to(
                    torch.bfloat16
                )
                parts = torch.randn(HS // 64, rows, HC, device="cuda") * 0.05
                weight = (torch.randn(HC * HS, device="cuda") * 0.1).to(torch.bfloat16)
                self.assertTrue(
                    hc_triton.hc_combine_parts_supported(block, residual, parts, HC, HS)
                )
                ref_c, ref_n = _torch_combine_norm(
                    block, residual, parts.sum(0), weight
                )
                got_c, got_n = hc_triton.hc_combine_parts(
                    block, residual, parts, HC, HS, weight, EPS
                )
                only_c, none_n = hc_triton.hc_combine_parts(
                    block, residual, parts, HC, HS
                )
                self.assertIsNone(none_n)
                for got, ref in ((got_c, ref_c), (got_n, ref_n), (only_c, ref_c)):
                    torch.testing.assert_close(
                        got.float(), ref.float(), rtol=2e-2, atol=2e-2
                    )

    def test_combine_parts_branch_grid(self):
        # 3000 rows and up, and the combine without the norm, keep the row-block grid.
        for rows in (1, 7, 2048, 2999, 3000):
            with self.subTest(rows=rows):
                block = torch.randn(rows, HS, device="cuda").to(torch.bfloat16)
                residual = (torch.randn(rows, HC * HS, device="cuda") * 3).to(
                    torch.bfloat16
                )
                parts = torch.randn(HS // 64, rows, HC, device="cuda") * 0.05
                weight = (torch.randn(HC * HS, device="cuda") * 0.1).to(torch.bfloat16)
                ref_c, ref_n = _torch_combine_norm(
                    block, residual, parts.sum(0), weight
                )
                srv_c, srv_n = hc_triton.hc_combine_parts(
                    block, residual, parts, HC, HS, weight, EPS
                )
                got_c, got_n = hc_triton.hc_combine_parts(
                    block, residual, parts, HC, HS, weight, EPS, branch_grid=True
                )
                only_c, _ = hc_triton.hc_combine_parts(
                    block, residual, parts, HC, HS, branch_grid=True
                )
                torch.testing.assert_close(got_c, srv_c, rtol=0, atol=0)
                torch.testing.assert_close(only_c, srv_c, rtol=0, atol=0)
                torch.testing.assert_close(
                    got_n.float(), ref_n.float(), rtol=2e-2, atol=2e-2
                )
                torch.testing.assert_close(got_n, srv_n, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
