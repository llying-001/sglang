"""ReplaySSM target verify with the GDN gated RMSNorm and the out_proj FP8 quant in its
epilogue (norm_quant=..., SGLANG_ENABLE_GDN_REPLAYSSM_NORM_FUSION): the FP8 output must
equal ReplaySSM (same tiling) -> gated RMSNorm (bf16) -> the same static quant, the scale
must be the bound sqrt(V) * max|w| / 448, and the ring writes must equal the plain
kernel's. Pad requests (state -1) give zeros."""

import math

import pytest
import torch

from sglang.kernels.ops.attention.fla.layernorm_gated import _layer_norm_fwd
from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
    gdn_replayssm_spec_decode,
)
from sglang.srt.utils import is_gfx95_supported, is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, suite="nightly-test-1-gpu-amd-mi35x", nightly=True)

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and is_hip()
        and (is_gfx95_supported() or is_gfx1250_supported())
    ),
    reason="FP8 out_proj input (float8_e4m3fn): ROCm gfx950 / gfx1250",
)

H, HV, K, V = 16, 48, 128, 128
DRAFT, L = 4, 16
EPS = 1e-6
FP8 = torch.float8_e4m3fn


def _case(bs: int, fp32_state: bool, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    rn = lambda *s: torch.randn(*s, device="cuda", generator=g)  # noqa: E731
    slots = bs + 4
    t = bs * DRAFT
    c = {"t": t}
    c["x"] = rn(t, 2 * H * K + 2 * HV * V).bfloat16()  # q | k | v | z
    c["a"] = rn(t, HV).bfloat16()
    c["b"] = rn(t, HV).bfloat16()
    c["A_log"] = (rn(HV) * 0.5).float()
    c["dt_bias"] = (rn(HV) * 0.5).float()
    c["h0"] = (rn(slots, HV, V, K) * 0.05).to(torch.float32 if fp32_state else torch.bfloat16)
    c["d"] = (rn(slots, HV, L, V) * 0.1).bfloat16()
    c["k"] = (rn(slots, H, L, K) * 0.1).bfloat16()
    c["g"] = -(rn(slots, HV, L).abs() * 0.1).float()
    if fp32_state:  # exact raw replay buffers
        c["rawv"] = (rn(slots, HV, L, V) * 0.1).bfloat16()
        c["rawk"] = (rn(slots, H, L, K) * 0.1).bfloat16()
        c["beta"] = rn(slots, HV, L).sigmoid().float()
    else:  # bf16 residual buffers
        c["rawv"] = (rn(slots, HV, L, V) * 0.01).bfloat16()
        c["rawk"] = (rn(slots, H, L, K) * 0.01).bfloat16()
        c["beta"] = None
    c["qsl"] = torch.arange(bs + 1, device="cuda", dtype=torch.int32) * DRAFT
    sidx = torch.randperm(slots, device="cuda", generator=g)[:bs].to(torch.int32)
    if bs > 1:
        sidx[bs // 2] = -1  # a pad request
    c["state_idx"] = sidx
    c["replay_idx"] = torch.randperm(slots, device="cuda", generator=g)[:bs].to(torch.int32)
    wp = torch.randint(0, L - 2 * DRAFT + 1, (slots,), device="cuda", generator=g)
    wp[c["replay_idx"][0]] = 0  # a request without committed history
    c["write_pos"] = wp.to(torch.int32)
    c["cache_base"] = torch.randint(0, L, (slots,), device="cuda", generator=g).to(torch.int32)
    c["is_flush"] = torch.zeros(slots, dtype=torch.int8, device="cuda")
    c["w"] = (torch.rand(V, device="cuda", generator=g) * 1.5 + 0.25).bfloat16()
    return c


def _run(c, norm: bool, nk: int):
    s = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in c.items()}
    x, t = s["x"], s["t"]
    q = x[:, : H * K].unflatten(-1, (H, K))
    k = x[:, H * K : 2 * H * K].unflatten(-1, (H, K))
    v = x[:, 2 * H * K : 2 * H * K + HV * V].unflatten(-1, (HV, V))
    z = x[:, 2 * H * K + HV * V :]
    out = torch.zeros(t, HV, V, device="cuda", dtype=torch.bfloat16)
    nq = None
    if norm:
        nq = dict(
            z=z, weight=s["w"], eps=EPS, activation="sigmoid",
            q=torch.empty(t, HV * V, device="cuda", dtype=FP8),
            scale=torch.empty(t, 1, device="cuda", dtype=torch.float32),
        )  # fmt: skip
    gdn_replayssm_spec_decode(
        q=q, k=k, v=v, a=s["a"], b=s["b"], A_log=s["A_log"], dt_bias=s["dt_bias"],
        checkpoint_state=s["h0"], d_cache=s["d"], k_cache=s["k"], g_cache=s["g"],
        rawv_cache=s["rawv"], rawk_cache=s["rawk"], beta_cache=s["beta"], out=out,
        query_start_loc=s["qsl"], ssm_state_indices=s["state_idx"],
        replay_indices=s["replay_idx"], write_pos=s["write_pos"],
        cache_base=s["cache_base"], is_flush=s["is_flush"], max_cache_len=L,
        max_spec_len=DRAFT, scale=K**-0.5, use_qk_l2norm_in_kernel=True,
        null_block_id=-1, launch_mode="verify", block_v=V, nk=nk, norm_quant=nq,
    )  # fmt: skip
    return s, out, z, nq


@pytest.mark.parametrize("nk", [2, 1])
@pytest.mark.parametrize("fp32_state", [False, True])
@pytest.mark.parametrize("bs", [1, 4, 16, 24])
def test_norm_fusion_matches_unfused(bs: int, fp32_state: bool, nk: int) -> None:
    c = _case(bs, fp32_state, 1000 * bs + 10 * nk + fp32_state)
    sp, out, z, _ = _run(c, norm=False, nk=nk)
    sf, _, _, nq = _run(c, norm=True, nk=nk)
    t = c["t"]

    # Ring writes equal the plain kernel's at the same tiling. With K in one tile (nk 1)
    # the two compiled variants can contract multiply-adds differently: then d may differ
    # by one bf16 step and d + rawv / k + rawk (about 16 significant bits) by 2^-14.
    def close(x, y, rel):
        x, y = x.float(), y.float()
        return bool(((x - y).abs() <= rel * x.abs() + 1e-6 * x.abs().max()).all())

    exact = ("k", "g", "beta", "h0") + (("d", "rawv", "rawk") if nk == 2 else ())
    for name in exact:
        if sp[name] is not None:
            assert torch.equal(sp[name], sf[name]), name
    if nk == 1:
        assert close(sp["d"], sf["d"], 2.0**-7)
        if sp["beta"] is None:
            assert close(sp["d"].float() + sp["rawv"].float(), sf["d"].float() + sf["rawv"].float(), 2.0**-14)
            assert close(sp["k"].float() + sp["rawk"].float(), sf["k"].float() + sf["rawk"].float(), 2.0**-14)
        else:
            assert torch.equal(sp["rawv"], sf["rawv"]) and torch.equal(sp["rawk"], sf["rawk"])

    s_ref = (math.sqrt(V) * c["w"].float().abs().max()).clamp_min(1e-10) / 448.0
    torch.testing.assert_close(nq["scale"].view(-1), s_ref.expand(t), rtol=1e-6, atol=0)

    y, _, _ = _layer_norm_fwd(
        out.view(t * HV, V), c["w"], None, EPS, z=z.unflatten(-1, (HV, V)),
        is_rms_norm=True, activation="sigmoid",
    )  # fmt: skip
    q_ref = torch.clamp(y.view(t, HV * V).float() / s_ref, -448.0, 448.0)
    valid = torch.repeat_interleave(c["state_idx"] >= 0, DRAFT)
    q_ref[~valid] = 0
    a, b = q_ref.to(FP8).float(), nq["q"].float()
    diff = (a - b).abs()
    one_step = (diff <= a.abs() / 8 * 1.01) | ((a.abs() < 2.0**-6) & (b.abs() < 2.0**-6))
    assert bool(one_step.all())
    assert int((diff > 0).sum()) <= max(1, int(1e-4 * diff.numel()))
