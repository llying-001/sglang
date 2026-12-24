"""gfx1250's GDN prologue of a captured prefill (convolution, q / k norm and gates in one
launch) and the decode and norm kernels with rsqrt reciprocals, against the kernels they
replace: conv states and windows have the same bits, everything else is as close to fp64.
Other calls keep the separate kernels."""

import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
from sglang.srt.utils import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and is_gfx1250_supported()),
        reason="gfx1250 kernels",
    ),
]

HK, HV, D, QKV = 16, 48, 128, 80 * 128
BF16 = torch.bfloat16
# Two roundings of the same value: room for their last bits.
ROOM = 1.02


def _layer(slots, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def rand(*shape, scale=1.0):
        return torch.randn(*shape, device="cuda", generator=gen) * scale

    return SimpleNamespace(
        rand=rand,
        weight=rand(QKV, 4, scale=0.5).to(BF16),
        A_log=torch.empty(HV, device="cuda").uniform_(1, 16, generator=gen).log(),
        dt_bias=rand(HV, scale=0.5).to(BF16),
        conv=rand(slots, QKV, 3).to(BF16),
        ssm=rand(slots, HV, D, D, scale=0.05).to(BF16),
    )


def _rms(got, want):
    return float((got.double() - want).square().mean().sqrt())


def _same_bits(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def _conv64(x, history, weight):
    h = torch.cat([history.double().T, x.double()])
    acc = sum(h[j : j + len(x)] * weight[:, j].double() for j in range(4))
    return acc * acc.sigmoid()


def _rule64(qkv, a, b, layer, state):
    """Outputs [n, HV, D] and the state after each token."""
    y = qkv.view(-1, 2 * HK + HV, D)
    q, k = (
        (t / (t.square().sum(-1, keepdim=True) + 1e-6).sqrt()).repeat_interleave(3, 1)
        for t in (y[:, :HK], y[:, HK : 2 * HK])
    )
    g = -layer.A_log.double().exp() * F.softplus(a.double() + layer.dt_bias.double())
    beta, h, out, states = b.double().sigmoid(), state.double(), [], []
    for t in range(len(y)):
        h = h * g[t].exp()[:, None, None]
        delta = (y[t, 2 * HK :] - (h @ k[t][..., None])[..., 0]) * beta[t][:, None]
        h = h + delta[..., None] * k[t][:, None]
        out.append((h @ q[t][..., None])[..., 0] * D**-0.5)
        states.append(h)
    return torch.stack(out), states


@pytest.mark.parametrize("batch", [1, 6, 14, 20])
def test_decode_kernels(batch):
    from sglang.kernels.ops.attention.linear import (
        fused_sigmoid_gating_gfx1250,
        fused_sigmoid_gating_recurrent,
    )
    from sglang.kernels.ops.mamba import causal_conv1d_gfx1250, causal_conv1d_triton

    layer, tokens = _layer(batch + 3, seed=batch), 4 * batch
    x = layer.rand(tokens, QKV, scale=1.5).to(BF16)
    a, b = (layer.rand(tokens, HV, scale=2.0).to(BF16) for _ in range(2))
    slots = torch.randperm(batch + 3, device="cuda")[:batch].int()
    rows = torch.randperm(batch, device="cuda").int()
    cu = torch.arange(batch + 1, dtype=torch.int32, device="cuda") * 4

    def conv():
        state, storage = layer.conv.clone(), x.new_zeros(batch, QKV, 6)
        y = causal_conv1d_triton.causal_conv1d_update(
            x.view(batch, 4, QKV).transpose(1, 2),
            state,
            layer.weight,
            None,
            "silu",
            conv_state_indices=slots,
            intermediate_conv_window=storage.as_strided(
                (batch, 4, QKV, 3), (QKV * 6, 1, 6, 1)
            ),
            intermediate_state_indices=rows,
        )
        return y.transpose(1, 2).reshape(tokens, QKV), state, storage

    def verify(y):
        snapshots = x.new_zeros(batch, 4, HV, D, D)
        q, k, v = (
            part.reshape(1, tokens, -1, D)
            for part in y.split([HK * D, HK * D, HV * D], dim=-1)
        )
        out = fused_sigmoid_gating_recurrent.fused_sigmoid_gating_delta_rule_update(
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=layer.ssm,
            initial_state_indices=slots,
            cu_seqlens=cu,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            use_qk_l2norm_in_kernel=True,
            disable_state_update=True,
            intermediate_states_buffer=snapshots,
            intermediate_state_indices=rows,
            cache_steps=4,
        )
        return out.reshape(tokens, HV, D), snapshots

    with (
        mock.patch.object(causal_conv1d_triton, "gfx1250_kernels", return_value=None),
        mock.patch.object(
            fused_sigmoid_gating_recurrent, "gfx1250_kernels", return_value=None
        ),
    ):
        stock = conv()
        stock += verify(stock[0])
    with (
        mock.patch.object(
            causal_conv1d_gfx1250, "launch", wraps=causal_conv1d_gfx1250.launch
        ) as conv_launch,
        mock.patch.object(
            fused_sigmoid_gating_gfx1250,
            "launch",
            wraps=fused_sigmoid_gating_gfx1250.launch,
        ) as verify_launch,
    ):
        new = conv() + verify(stock[0])
    assert (conv_launch.call_count, verify_launch.call_count) == (1, 1)
    assert _same_bits(stock[1], new[1]) and _same_bits(stock[2], new[2])

    parts = [[], [], []]
    for i, slot in enumerate(slots.tolist()):
        at = slice(4 * i, 4 * i + 4)
        parts[0].append(_conv64(x[at], layer.conv[slot], layer.weight))
        o, states = _rule64(stock[0][at].double(), a[at], b[at], layer, layer.ssm[slot])
        parts[1].append(o)
        parts[2].append(torch.stack(states))
    want = torch.cat(parts[0]), torch.cat(parts[1]), torch.stack(parts[2])
    for name, pick in (
        ("conv", lambda r: (r[0], want[0])),
        ("output", lambda r: (r[3], want[1])),
        ("snapshots", lambda r: (r[4][rows.long()], want[2])),
    ):
        assert _rms(*pick(new)) <= ROOM * _rms(*pick(stock)), name


@pytest.mark.parametrize(
    "lens, fresh, bucket",
    [
        ((1,), (), 64),
        ((64,), (), 64),
        # Without a state the slot may hold anything, also for sequences shorter than the
        # convolution's window.
        ((1, 2, 3, 58), (0, 1, 2), 64),
        ((1, 2, 3, 63, 64, 65, 200), (6,), 512),
        ((700, 300), (1,), 1024),
    ],
)
def test_prefill_prologue(lens, fresh, bucket):
    """Followed by the rest of the extend, against the convolution and the extend that
    normalizes and gates itself."""
    from sglang.kernels.ops.attention.fla import gdn_prologue_gfx1250
    from sglang.kernels.ops.mamba.causal_conv1d_triton import _causal_conv1d_fn_triton
    from sglang.srt.layers.attention.linear.gdn_prefill_graph import (
        GDNPrefillGraphMetadata,
    )
    from sglang.srt.layers.attention.linear.kernels.gdn_gfx1250 import (
        Gfx1250GDNKernel,
    )

    layer, tokens = _layer(len(lens) + 3, seed=bucket), sum(lens)
    x = layer.rand(bucket, QKV + 128, scale=1.5).to(BF16)[:, :QKV]
    a, b = (layer.rand(bucket, HV, scale=2.0).to(BF16) for _ in range(2))
    slots = torch.randperm(len(lens) + 3, device="cuda")[: len(lens)].int()
    prefix = torch.ones(len(lens), dtype=torch.int32, device="cuda")
    prefix[list(fresh)] = 0
    meta = GDNPrefillGraphMetadata.allocate(
        num_tokens=bucket,
        max_seqs_cap=16,
        track=False,
        cache_index_dtype=torch.int32,
        device=torch.device("cuda"),
    )
    meta.fill(
        extend_seq_lens=list(lens),
        cache_indices=slots,
        extend_prefix_lens=prefix,
        track_rows=None,
    )
    kernel = Gfx1250GDNKernel()

    def chain(with_prologue):
        conv, ssm = layer.conv.clone(), layer.ssm.clone()
        common = dict(
            ssm_states=ssm,
            cache_indices=meta.cache_indices,
            query_start_loc=meta.cu_seqlens,
            chunk_indices=meta.chunk_indices,
            A_log=layer.A_log,
            a=a,
            b=b,
            dt_bias=layer.dt_bias,
        )
        if with_prologue:
            args = kernel.prologue(
                x,
                key_heads=HK,
                value_heads=HV,
                weight=layer.weight,
                bias=None,
                activation="silu",
                conv_states=conv,
                has_initial_state=meta.has_initial_state,
                **common,
            )
        else:
            y = _causal_conv1d_fn_triton(
                x.transpose(0, 1),
                layer.weight,
                None,
                conv,
                meta.cu_seqlens,
                None,
                cache_indices=meta.cache_indices,
                has_initial_state=meta.has_initial_state,
                activation="silu",
                block_table=meta.conv_block_table,
            ).transpose(0, 1)
            args = [
                part.reshape(1, bucket, -1, D)
                for part in y.split([HK * D, HK * D, HV * D], dim=-1)
            ] + [None, None]
        o = kernel.extend(
            *args,
            chunk_offsets=meta.chunk_offsets,
            cu_seqlens_by_count=(meta.cu_single, meta.cu_several),
            after_prologue=with_prologue,
            **common,
        )[0]
        assert not o[:, tokens:].any()
        return conv, o[0, :tokens], ssm[slots.long()]

    with mock.patch.object(
        gdn_prologue_gfx1250, "launch", wraps=gdn_prologue_gfx1250.launch
    ) as launch:
        stock, new = chain(False), chain(True)
    assert launch.call_count == 1
    assert _same_bits(stock[0], new[0])

    outputs, states, at = [], [], 0
    for n, slot, start in zip(lens, slots.tolist(), prefix.tolist()):
        rows = slice(at, at + n)
        history = layer.conv[slot] * start
        y = _conv64(x[rows], history, layer.weight)
        o, h = _rule64(y, a[rows], b[rows], layer, layer.ssm[slot])
        outputs.append(o)
        states.append(h[-1])
        at += n
    for name, i, want in (
        ("output", 1, torch.cat(outputs)),
        ("state", 2, torch.stack(states)),
    ):
        assert _rms(new[i], want) <= ROOM * _rms(stock[i], want), name


@pytest.mark.parametrize(
    "change", [None, "batch-invariant", "heads", "short", "bias", "activation", "dtype"]
)
def test_other_prefills_keep_the_separate_kernels(change):
    from sglang.kernels.ops.attention.fla import gdn_prologue_gfx1250
    from sglang.srt.layers.attention.linear.kernels.gdn_gfx1250 import (
        Gfx1250GDNKernel,
    )

    tokens = 32 if change == "short" else 64
    # Two value heads a key head: another output kernel follows.
    hk, hv = (16, 32) if change == "heads" else (HK, HV)
    channels = (2 * hk + hv) * D
    dtype = torch.float32 if change == "dtype" else BF16

    def zeros(*shape, dtype=dtype):
        return torch.zeros(*shape, dtype=dtype, device="cuda")

    ints = zeros(2, dtype=torch.int32)
    with (
        set_batch_invariant_mode(change == "batch-invariant"),
        mock.patch.object(gdn_prologue_gfx1250, "launch") as launch,
    ):
        result = Gfx1250GDNKernel().prologue(
            zeros(tokens, channels),
            key_heads=hk,
            value_heads=hv,
            weight=zeros(channels, 4),
            bias=zeros(channels) if change == "bias" else None,
            activation=None if change == "activation" else "silu",
            conv_states=zeros(2, channels, 3),
            has_initial_state=ints[:1],
            ssm_states=zeros(2, hv, D, D),
            cache_indices=ints[:1],
            query_start_loc=ints,
            chunk_indices=ints.view(1, 2),
            A_log=zeros(hv),
            dt_bias=zeros(hv),
            a=zeros(tokens, hv),
            b=zeros(tokens, hv),
        )
    if change is None:
        launch.assert_called_once()
    else:
        launch.assert_not_called()
        assert result is None


def test_norm_gate_quant():
    from sglang.kernels.ops.attention.fla import (
        layernorm_gated,
        layernorm_gated_gfx1250,
    )

    layer, tokens = _layer(1), 1000
    x = layer.rand(tokens * HV, D).to(BF16)
    z = layer.rand(tokens, HV, D, scale=2.0).to(BF16)
    weight = (1 + layer.rand(D, scale=0.1)).to(BF16)

    def run():
        (q, scale), _, _ = layernorm_gated._layer_norm_fwd(
            x,
            weight,
            None,
            1e-6,
            z=z,
            is_rms_norm=True,
            activation="sigmoid",
            quant_heads=HV,
        )
        return q.float().view(tokens, -1), scale.view(tokens, -1)

    with mock.patch.object(layernorm_gated, "gfx1250_kernels", return_value=None):
        stock = run()
    with mock.patch.object(
        layernorm_gated_gfx1250, "launch", wraps=layernorm_gated_gfx1250.launch
    ) as launch:
        new = run()
    launch.assert_called_once()
    norm = x.double() / (x.double().square().mean(-1, keepdim=True) + 1e-6).sqrt()
    want = (norm * weight.double()).view(tokens, HV, D) * z.double().sigmoid()
    want = want.view(tokens, -1)
    before, after = (_rms(q.double() * scale, want) for q, scale in (stock, new))
    assert after <= ROOM * before
    assert (stock[0] != new[0]).float().mean() < 1e-4


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
