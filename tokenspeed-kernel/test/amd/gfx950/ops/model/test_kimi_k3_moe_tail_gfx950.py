# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Verify Kimi-K3's fused MoE layer tail against the regular decode ops."""

import dataclasses
import os
import tempfile
from contextlib import nullcontext
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.numerics.torch.activation import torch_situ_and_mul
from tokenspeed_kernel.numerics.torch.moe import DequantizedExperts
from tokenspeed_kernel.numerics.torch.quantization import dequantize_mxfp4
from tokenspeed_kernel.ops.activation.triton import attnres_combine, attnres_partial
from tokenspeed_kernel.ops.attention.kda import KdaOutputNorm, apply_kda_output_norm
from tokenspeed_kernel.ops.gemm import (
    kimi3_latent_projection_add3,
    kimi3_shared_down_projection,
    mm,
)
from tokenspeed_kernel.ops.model.kimi_k3 import (
    KimiK3MoeTail,
    KimiK3MoeTailLayer,
    KimiK3MoeTailShape,
    KimiK3NextMix,
    kimi_k3_moe_tail,
    kimi_k3_moe_tail_applies_attn_norm,
    kimi_k3_moe_tail_expert_layout,
    kimi_k3_moe_tail_rows,
    pack_kimi_k3_moe_tail_layer,
    prepare_kimi_k3_moe_tail,
)
from tokenspeed_kernel.ops.moe import (
    latent_moe_input_projections,
    moe_plan,
    moe_process_weights,
    moe_topk,
)
from tokenspeed_kernel.ops.residual import attn_res_fwd
from tokenspeed_kernel.platform import current_platform
from utils import assert_no_triton_compile, make_mxfp4_moe_weights

# Kimi-K3.1 at TP8, one request's speculative verify step; a case sets its own
# rows, one request's decode width.
SHAPE = KimiK3MoeTailShape(
    rows=8,
    hidden_size=7168,
    tp_size=8,
    num_heads=96,
    head_dim=128,
    num_experts=896,
    top_k=16,
    latent_size=3584,
    intermediate_size=3072,
    shared_intermediate_size=6144,
    weight_dtype="mxfp4",
    num_expert_groups=1,
    topk_groups=1,
    scoring_func="sigmoid",
    routed_scaling_factor=1.0,
    renormalize=True,
    situ_beta=4.0,
    situ_linear_beta=25.0,
)
# Kimi-K3.1's norm epsilon.
EPS = 1e-5
# Kimi-K3.1's AttnRes snapshot bank: 93 layers in blocks of 12.
BANK_BLOCKS = 8
# Kimi-K3.1's merged KDA input projection on one rank, whose fourth 1536
# columns are the attention output's gate logits.
KDA_PROJECTION = 6288

# The tail's router takes the mixed rows times the norm weight, rounded to
# BF16 before the norm, and scales its logits by the norm's 1 / rms; the
# regular path rounds the normalized rows. The two paths' biased scores differ
# by those roundings, so a row whose 16th and 17th scores lie closer than this
# may route differently; such rows are left out of the comparison.
ROUTE_MARGIN = 2**-9
# Per compared row: the error's norm against the norm of the row's change, and
# its largest element against the change's root mean square. Each bound is twice
# the largest value measured over every case, both steps and all ranks, rounded
# up to a power of two.
ROW_ERROR = 2**-7
PEAK_ERROR = 2**-3
# A swapped route must move every compared row at least this many times the
# row bound, so that the bound tells a wrong expert from rounding.
SEPARATION = 4

pytestmark = pytest.mark.skipif(
    not current_platform().is_cdna4, reason="the tail is a CDNA4 kernel"
)
# Only the launch tests need the GPUs; the contract tests run on any CDNA4 host.
_TP_GPUS = pytest.mark.skipif(
    torch.cuda.device_count() < SHAPE.tp_size,
    reason="the tail runs one rank on each of eight GPUs",
)


def _weights(
    rank: int, device: torch.device
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """This rank's dense weights by the tail's role names, and its routed
    experts' MXFP4 bytes and scales as the checkpoint stores them. Replicated
    weights are equal on every rank; the attention output projection and the
    shared and routed experts are this rank's shards."""
    hidden, latent, tp = SHAPE.hidden_size, SHAPE.latent_size, SHAPE.tp_size
    attention_width = SHAPE.num_heads // tp * SHAPE.head_dim
    shared_width = SHAPE.shared_intermediate_size // tp
    replicated = torch.Generator(device=device).manual_seed(7)
    local = torch.Generator(device=device).manual_seed(100 + rank)

    def normal(generator, *shape, std):
        return (torch.randn(shape, device=device, generator=generator) * std).bfloat16()

    def norm(width):
        return (torch.rand(width, device=device, generator=replicated) + 0.5).bfloat16()

    weights = {
        "o_proj": normal(
            local, hidden, attention_width, std=(attention_width * tp) ** -0.5
        ),
        "mlp_res_norm": norm(hidden),
        "mlp_res_proj": normal(replicated, hidden, std=1 / 64),
        "post_attention_norm": norm(hidden),
        "router": normal(replicated, SHAPE.num_experts, hidden, std=hidden**-0.5),
        "router_bias": torch.randn(
            SHAPE.num_experts, device=device, generator=replicated
        )
        * 0.02,
        "latent_down": normal(replicated, latent, hidden, std=hidden**-0.5),
        "latent_norm": norm(latent),
        "latent_up": normal(replicated, hidden, latent, std=latent**-0.5),
        "shared_gate_up": normal(local, 2 * shared_width, hidden, std=hidden**-0.5),
        "shared_down": normal(
            local, hidden, shared_width, std=SHAPE.shared_intermediate_size**-0.5
        ),
    }
    experts = make_mxfp4_moe_weights(
        SHAPE.num_experts,
        latent,
        SHAPE.intermediate_size // tp,
        local,
        device=device,
        scale_range=(119, 122),
    )
    return weights, experts


def _inputs(
    rank: int,
    device: torch.device,
    step: int,
    rows: int,
    num_blocks: int,
    restarts_prefix: bool,
    gated_norm: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, KdaOutputNorm | None]:
    """One step's inputs: this rank's gated attention output, and the incoming
    stream and the snapshot bank, equal on every rank. A layer that restarts
    the prefix has stored its incoming stream as the newest snapshot. With
    ``gated_norm`` the attention output is a KDA layer's raw recurrence output
    instead, and the step also has the layer's gated output norm."""
    replicated = torch.Generator(device=device).manual_seed(3000 + step)
    local = torch.Generator(device=device).manual_seed(4000 + 16 * step + rank)
    hidden = SHAPE.hidden_size
    attention_width = SHAPE.num_heads // SHAPE.tp_size * SHAPE.head_dim
    attn_output = torch.randn(
        (rows, attention_width), device=device, generator=local
    ).bfloat16()
    stream = torch.randn((rows, hidden), device=device, generator=replicated).bfloat16()
    blocks = torch.randn(
        (BANK_BLOCKS, rows, hidden), device=device, generator=replicated
    ).bfloat16()
    if restarts_prefix:
        blocks[num_blocks - 1] = stream
    attn_norm = None
    if gated_norm:
        # The tail compiles in the gate's row stride.
        projection = torch.randn(
            (rows, KDA_PROJECTION), device=device, generator=local
        ).bfloat16()
        weight = torch.rand(SHAPE.head_dim, device=device, generator=replicated)
        attn_norm = KdaOutputNorm(
            projection[:, 3 * attention_width : 4 * attention_width],
            (weight + 0.5).bfloat16(),
            EPS,
        )
    return attn_output, stream, blocks, attn_norm


def _tail_mlp_input(layer: KimiK3MoeTailLayer, rows: int) -> torch.Tensor:
    """The rows the tail's last launch, of ``rows`` rows, fed its experts (the
    MLP-side mix after the post-attention norm), which it keeps in its
    scratch."""
    from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail.contract import (
        scratch_layout,
    )

    build = dataclasses.replace(layer.options.build, tokens=rows)
    offset, size = scratch_layout(build)["xrow"]
    values = layer.tail.workspace.scratch[offset : offset + size].view(torch.bfloat16)
    return values.view(rows, SHAPE.hidden_size).clone()


def _fake_quantize_mxfp4(values: torch.Tensor) -> torch.Tensor:
    """MXFP4 round trip as the tail quantizes its expert inputs: a 32-value
    group's scale is ``2 ** ceil(log2(amax / 6))``, and each value rounds to
    the nearest E2M1 value, a tie to the even code."""
    groups = values.float().unflatten(-1, (-1, 32))
    bits = (groups.abs().amax(dim=-1, keepdim=True) * (1.0 / 6.0)).view(torch.int32)
    scale = (((bits + 0x7FFFFF) >> 23).clamp(max=254) << 23).view(torch.float32)
    scaled = groups.abs() / torch.where(scale == 0, 1.0, scale)
    # Even codes first, so that argmin settles a tie on the even code.
    levels = scaled.new_tensor((0.0, 1.0, 2.0, 4.0, 0.5, 1.5, 3.0, 6.0))
    nearest = levels[(scaled.unsqueeze(-1) - levels).abs().argmin(dim=-1)]
    return (nearest * groups.sign() * scale).flatten(-2)


def _routed_experts(
    latent: torch.Tensor,
    experts: dict[str, torch.Tensor],
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    scores: torch.Tensor,
) -> torch.Tensor:
    """This rank's routed experts with the tail's arithmetic: MXFP4 inputs and
    SiTU outputs, FP32 products, each route's output times its weight rounded
    to BF16, and a row's routes added in descending score order with a BF16
    rounding after each add. No regular SiTU MoE quantizes its activations to
    MXFP4 (the regular decode uses FP8), so this is PyTorch."""
    w13 = DequantizedExperts(
        dequantize_mxfp4, experts["w13_weight"], experts["w13_scale"]
    )
    w2 = DequantizedExperts(dequantize_mxfp4, experts["w2_weight"], experts["w2_scale"])
    inputs = _fake_quantize_mxfp4(latent)
    order = scores.gather(-1, topk_ids.long()).argsort(dim=-1, descending=True)
    out = torch.zeros_like(latent)
    for row in range(latent.shape[0]):
        for slot in order[row].tolist():
            expert = int(topk_ids[row, slot])
            gate_up = w13[expert] @ inputs[row]
            activation = torch_situ_and_mul(
                gate_up, SHAPE.situ_beta, SHAPE.situ_linear_beta
            )
            term = (w2[expert] @ _fake_quantize_mxfp4(activation)) * topk_weights[
                row, slot
            ]
            out[row] = (out[row].float() + term.bfloat16().float()).bfloat16()
    return out


def _regular_seam(
    weights: dict[str, torch.Tensor],
    attn_output: torch.Tensor,
    stream: torch.Tensor | None,
    blocks: torch.Tensor,
    num_blocks: int,
    group: dist.ProcessGroup,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The new prefix and the MLP-side input rows, from the regular decode ops:
    the o-projection, its all-reduce and residual add, then the AttnRes mix
    and the post-attention norm."""
    attention = mm(attn_output, weights["o_proj"]).float()
    dist.all_reduce(attention, group=group)
    attention = attention.bfloat16()
    prefix = (
        attention if stream is None else (stream.float() + attention.float()).bfloat16()
    )
    hidden = attn_res_fwd(
        prefix,
        blocks[:num_blocks],
        weights["mlp_res_proj"],
        weights["mlp_res_norm"],
        EPS,
        out_norm_weight=weights["post_attention_norm"],
        out_norm_eps=EPS,
        num_valid_blocks=num_blocks,
    )
    return prefix, hidden


def _regular_moe(
    weights: dict[str, torch.Tensor],
    experts: dict[str, torch.Tensor],
    hidden: torch.Tensor,
    prefix: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    swap_last_route: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The layer output from the MLP-side input rows on, and the router
    logits. ``swap_last_route`` is the control: each row's lowest-scoring
    route goes to its 17th choice instead."""
    logits, latent, shared_input = latent_moe_input_projections(
        hidden,
        weights["router"],
        weights["latent_down"],
        weights["shared_gate_up"],
        gate_clamp=SHAPE.situ_beta,
        up_clamp=SHAPE.situ_linear_beta,
    )
    topk_weights, topk_ids = moe_topk(
        logits,
        SHAPE.top_k,
        SHAPE.scoring_func,
        "topk",
        renormalize=SHAPE.renormalize,
        routed_scaling_factor=SHAPE.routed_scaling_factor,
        correction_bias=weights["router_bias"],
        bias_space="score",
    )
    scores = logits.sigmoid() + weights["router_bias"]
    if swap_last_route:
        ranked = scores.topk(SHAPE.top_k + 1, dim=-1).indices.to(topk_ids.dtype)
        topk_ids = torch.where(topk_ids == ranked[:, -2:-1], ranked[:, -1:], topk_ids)
    routed = _routed_experts(latent, experts, topk_weights, topk_ids, scores)
    shared = kimi3_shared_down_projection(shared_input, weights["shared_down"])
    partials = torch.cat((routed, shared), dim=-1).float()
    dist.all_reduce(partials, group=group)
    routed, shared = partials.bfloat16().split(
        (SHAPE.latent_size, SHAPE.hidden_size), dim=-1
    )
    out = kimi3_latent_projection_add3(
        routed.contiguous(),
        weights["latent_up"],
        prefix,
        shared.contiguous(),
        norm_weight=weights["latent_norm"],
        eps=EPS,
    )
    return out, logits


def _clear_rows(logits: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """The rows whose 16th and 17th biased router scores are apart."""
    scores = (logits.sigmoid() + bias).topk(SHAPE.top_k + 1, dim=-1).values
    return scores[:, -2] - scores[:, -1] > ROUTE_MARGIN


def _row_errors(
    actual: torch.Tensor, expected: torch.Tensor, base: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's error norm against the norm of its change from ``base``,
    and its largest error element against the change's root mean square."""
    change = expected.float() - base.float()
    error = actual.float() - expected.float()
    size = change.norm(dim=-1)
    return (
        error.norm(dim=-1) / size,
        error.abs().amax(dim=-1) / (size / change.shape[-1] ** 0.5),
    )


def _assert_rows_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    base: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    relative, peak = (error[rows] for error in _row_errors(actual, expected, base))
    assert relative.max() <= ROW_ERROR and peak.max() <= PEAK_ERROR, (
        relative.tolist(),
        peak.tolist(),
    )


def _assert_separated(
    swapped: torch.Tensor,
    expected: torch.Tensor,
    base: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    relative = _row_errors(swapped, expected, base)[0][rows]
    assert relative.min() >= SEPARATION * ROW_ERROR, relative.tolist()


def _packed_layers(
    rank: int,
    device: torch.device,
    rows: int,
    layer_indices: tuple[int, ...],
    num_blocks: int,
    restarts_prefix: bool,
    writes_next_mix: bool,
) -> tuple[
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
    KimiK3MoeTail,
    list[KimiK3MoeTailLayer],
]:
    """This rank's weights, a tail prepared for ``rows`` rows, and the same
    layer packed as each of the model layers ``layer_indices``."""
    shape = dataclasses.replace(SHAPE, rows=rows)
    weights, experts = _weights(rank, device)
    # The MoE layer stores its banks in the layout the tail reads.
    moe = torch.nn.Module()
    moe.w13_weight = torch.nn.Parameter(experts["w13_weight"], requires_grad=False)
    moe.w13_weight_scale = torch.nn.Parameter(experts["w13_scale"], requires_grad=False)
    moe.w2_weight = torch.nn.Parameter(experts["w2_weight"], requires_grad=False)
    moe.w2_weight_scale = torch.nn.Parameter(experts["w2_scale"], requires_grad=False)
    plan = moe_plan(
        "mxfp4",
        input_dtype=torch.bfloat16,
        activation="situ",
        routing_mode="precomputed_topk",
        ep_size=1,
        ispp=SHAPE.intermediate_size // SHAPE.tp_size,
        internal_activation_dtype="input",
        expert_layout=kimi_k3_moe_tail_expert_layout(shape),
        hidden=None,
        swiglu_form=None,
        activation_clamped=False,
        expert_id_repeats=False,
        fast_math=True,
        combine_order="rank",
        features=frozenset(),
    )
    moe_process_weights(plan, moe)
    tail = prepare_kimi_k3_moe_tail(
        shape, rank=rank, cpu_group=dist.group.WORLD, device=device
    )
    eps = {"mlp_res": EPS, "post_attention": EPS, "latent": EPS}
    if writes_next_mix:
        eps["next_mix"] = EPS
    layers = [
        pack_kimi_k3_moe_tail_layer(
            tail,
            layer_index=index,
            starts_step=True,
            num_blocks=num_blocks,
            restarts_prefix=restarts_prefix,
            eps=eps,
            tensors={
                **weights,
                "w13": moe.w13_weight,
                "w13_scale": moe.w13_weight_scale,
                "w2": moe.w2_weight,
                "w2_scale": moe.w2_weight_scale,
            },
            writes_next_mix=writes_next_mix,
        )
        for index in layer_indices
    ]
    return weights, experts, tail, layers


def _next_mix_weights(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The next layer's attention-side AttnRes score weight and input norm
    weight."""
    generator = torch.Generator(device=device).manual_seed(5000)
    hidden = SHAPE.hidden_size
    score_weight = (
        (torch.rand(hidden, device=device, generator=generator) + 0.5)
        * torch.randn(hidden, device=device, generator=generator)
        / 64
    ).bfloat16()
    input_norm = (
        torch.rand(hidden, device=device, generator=generator) + 0.5
    ).bfloat16()
    return score_weight, input_norm


def _launch(
    layer: KimiK3MoeTailLayer,
    attn_output: torch.Tensor,
    stream: torch.Tensor,
    blocks: torch.Tensor,
    attn_norm: KdaOutputNorm | None,
    num_blocks: int,
    restarts_prefix: bool,
    mix_weights: tuple[torch.Tensor, torch.Tensor] | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """One tail launch: the layer output and, with ``mix_weights``, the next
    layer's attention input."""
    rows = attn_output.shape[0]
    device = attn_output.device
    next_mix = None
    if mix_weights is not None:
        score_weight, input_norm = mix_weights
        partial = (
            torch.empty(rows, device=device),
            torch.empty(rows, device=device),
            torch.empty((rows, SHAPE.hidden_size), device=device),
        )
        # Of the snapshots, as the next layer would mix them.
        attnres_partial(blocks[:num_blocks], score_weight, EPS, partial)
        next_mix = KimiK3NextMix(
            score_weight, input_norm, partial, torch.empty_like(stream)
        )
    out = kimi_k3_moe_tail(
        layer,
        attn_output,
        None if restarts_prefix else stream,
        blocks,
        torch.empty_like(stream),
        next_mix=next_mix,
        attn_norm=attn_norm,
    )
    return out, (None if next_mix is None else next_mix.out)


def _check(
    rank: int,
    device: torch.device,
    group: dist.ProcessGroup,
    layer_index: int,
    num_blocks: int,
    restarts_prefix: bool,
    writes_next_mix: bool,
    rows: int,
) -> None:
    from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail import (
        gluon_kimi_k3_moe_tail_gfx950,
    )

    # The same layer as two model layers, one a step; the second must not
    # compile again for its own slot or a new step.
    weights, experts, tail, layers = _packed_layers(
        rank,
        device,
        rows,
        (layer_index, layer_index + 1),
        num_blocks,
        restarts_prefix,
        writes_next_mix,
    )
    # Start one step before the step count wraps, so the two steps run across
    # the wrap.
    tail.workspace.steps[0] = (1 << 22) - 1
    score_weight, input_norm = _next_mix_weights(device)
    hidden = SHAPE.hidden_size

    for step, layer in enumerate(layers):
        attn_output, stream, blocks, _ = _inputs(
            rank, device, step, rows, num_blocks, restarts_prefix, False
        )
        next_mix = None
        if writes_next_mix:
            partial = (
                torch.empty(rows, device=device),
                torch.empty(rows, device=device),
                torch.empty((rows, hidden), device=device),
            )
            # Of the snapshots, as the next layer would mix them.
            attnres_partial(blocks[:num_blocks], score_weight, EPS, partial)
            next_mix = KimiK3NextMix(
                score_weight, input_norm, partial, torch.empty_like(stream)
            )
        incoming = None if restarts_prefix else stream
        with (
            assert_no_triton_compile(gluon_kimi_k3_moe_tail_gfx950)
            if step
            else nullcontext()
        ):
            actual = kimi_k3_moe_tail(
                layer,
                attn_output,
                incoming,
                blocks,
                torch.empty_like(stream),
                next_mix=next_mix,
            )
        tail_hidden = _tail_mlp_input(layer, rows)
        prefix, hidden_rows = _regular_seam(
            weights, attn_output, incoming, blocks, num_blocks, group
        )
        zeros = torch.zeros_like(stream)
        every_row = torch.ones(rows, dtype=torch.bool, device=device)
        _assert_rows_close(tail_hidden, hidden_rows, zeros, every_row)
        # The routed experts quantize their inputs to four bits, so a rounding
        # step in one input row flips quantized values and moves the row's
        # output by percents: the MoE half runs on the tail's own input rows,
        # which the line above checked.
        expected, logits = _regular_moe(
            weights, experts, tail_hidden, prefix, group, swap_last_route=False
        )
        swapped, _ = _regular_moe(
            weights, experts, tail_hidden, prefix, group, swap_last_route=True
        )
        clear = _clear_rows(logits, weights["router_bias"])
        assert clear.any()
        base = zeros if incoming is None else incoming
        _assert_rows_close(actual, expected, base, clear)
        _assert_separated(swapped, expected, base, clear)
        if next_mix is not None:
            expected_next = attnres_combine(
                actual, score_weight, input_norm, EPS, next_mix.partial, zeros.clone()
            )
            _assert_rows_close(next_mix.out, expected_next, zeros, every_row)
    assert int(tail.workspace.steps[0]) == 1
    # Peers read this rank's memory until their last launch ends.
    torch.cuda.synchronize()
    dist.barrier()


def _check_split(
    rank: int,
    device: torch.device,
    group: dist.ProcessGroup,
    width: int,
    layer_index: int,
    num_blocks: int,
    restarts_prefix: bool,
    writes_next_mix: bool,
    gated_norm: bool,
) -> None:
    """One launch of two requests' rows (``2 * width``) gives each request's
    rows the bits of that request's own launch: no arithmetic of the tail
    mixes rows, and the 16-row stages keep each row's order of operations."""
    del group
    _, _, _, (layer,) = _packed_layers(
        rank,
        device,
        width,
        (layer_index,),
        num_blocks,
        restarts_prefix,
        writes_next_mix,
    )
    assert kimi_k3_moe_tail_rows(layer) >= {width, 2 * width}
    # The model hands a KDA layer's tail the raw recurrence output, and its
    # verify the input projection unlaunched, where this holds.
    assert kimi_k3_moe_tail_applies_attn_norm(layer)
    mix_weights = _next_mix_weights(device) if writes_next_mix else None

    # Two steps, so the second runs on buffers the first left re-armed, and
    # the requests' launches in between run on buffers a two-request launch
    # left.
    for step in range(2):
        attn_output, stream, blocks, attn_norm = _inputs(
            rank, device, step, 2 * width, num_blocks, restarts_prefix, gated_norm
        )
        joint = _launch(
            layer,
            attn_output,
            stream,
            blocks,
            attn_norm,
            num_blocks,
            restarts_prefix,
            mix_weights,
        )
        for request in range(2):
            rows = slice(request * width, (request + 1) * width)
            norm = None
            if attn_norm is not None:
                norm = KdaOutputNorm(
                    attn_norm.gate[rows], attn_norm.weight, attn_norm.eps
                )
            alone = _launch(
                layer,
                attn_output[rows].contiguous(),
                stream[rows].contiguous(),
                blocks[:, rows].contiguous(),
                norm,
                num_blocks,
                restarts_prefix,
                mix_weights,
            )
            for both, single in zip(joint, alone):
                if single is not None:
                    torch.testing.assert_close(
                        both[rows].view(torch.int16),
                        single.view(torch.int16),
                        atol=0,
                        rtol=0,
                    )
    torch.cuda.synchronize()
    dist.barrier()


def _check_gated_norm(
    rank: int,
    device: torch.device,
    group: dist.ProcessGroup,
    layer_index: int,
    num_blocks: int,
    restarts_prefix: bool,
    writes_next_mix: bool,
) -> None:
    """At every row count the tail takes, applying a KDA layer's gated output
    norm gives the bits of the tail on rows the separate norm launch
    normalized, whether the rows fill whole 32-head-row staging chunks or end
    in a partial one. A layer packed for one row takes every count, as that
    many one-row requests' rows; a second layer at each count must not
    compile again."""
    from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail import (
        gluon_kimi_k3_moe_tail_gfx950,
    )

    del group
    _, _, _, layers = _packed_layers(
        rank,
        device,
        1,
        (layer_index, layer_index + 1),
        num_blocks,
        restarts_prefix,
        writes_next_mix,
    )
    counts = sorted(kimi_k3_moe_tail_rows(layers[0]))
    assert counts == list(range(1, 17))
    # The verify of nine to sixteen one-token requests applies the norm
    # inline, so the model keeps it there; the kernel takes it at any count.
    assert not kimi_k3_moe_tail_applies_attn_norm(layers[0])
    mix_weights = _next_mix_weights(device) if writes_next_mix else None
    for rows in counts:
        for step, layer in enumerate(layers):
            attn_output, stream, blocks, attn_norm = _inputs(
                rank, device, 2 * rows + step, rows, num_blocks, restarts_prefix, True
            )
            # The regular decode applies the norm in a launch of its own.
            normed = apply_kda_output_norm(attn_output, attn_norm)
            with (
                assert_no_triton_compile(gluon_kimi_k3_moe_tail_gfx950)
                if step
                else nullcontext()
            ):
                fused = _launch(
                    layer,
                    attn_output,
                    stream,
                    blocks,
                    attn_norm,
                    num_blocks,
                    restarts_prefix,
                    mix_weights,
                )
                separate = _launch(
                    layer,
                    normed,
                    stream,
                    blocks,
                    None,
                    num_blocks,
                    restarts_prefix,
                    mix_weights,
                )
            for got, want in zip(fused, separate, strict=True):
                if want is not None:
                    torch.testing.assert_close(
                        got.view(torch.int16), want.view(torch.int16), atol=0, rtol=0
                    )
    # Peers read this rank's memory until their last launch ends.
    torch.cuda.synchronize()
    dist.barrier()


def _worker(rank: int, store_path: str, check, args: tuple) -> None:
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    # Gloo exchanges the tail's buffer addresses; RCCL runs the reference's
    # all-reduces.
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=SHAPE.tp_size,
        timeout=timedelta(seconds=180),
    )
    try:
        group = dist.new_group(backend="nccl", timeout=timedelta(seconds=180))
        dist.barrier(group=group, device_ids=[rank])
        check(rank, device, group, *args)
    finally:
        dist.destroy_process_group()


def _spawn(check, args: tuple) -> None:
    # A file store, not a TCP port picked here and bound later by rank 0: in
    # that gap another socket can take the port (EADDRINUSE late in the suite).
    with tempfile.TemporaryDirectory() as d:
        store_path = os.path.join(d, "store")
        mp.spawn(
            _worker, args=(store_path, check, args), nprocs=SHAPE.tp_size, join=True
        )


@_TP_GPUS
@pytest.mark.parametrize(
    ("rows", "layer_index", "num_blocks", "restarts_prefix", "writes_next_mix"),
    [
        # Mixes four snapshots and the incoming stream, and writes the next
        # layer's attention input: at one request's decode (1 row) and
        # speculative verify widths (4 and 8 rows).
        (1, 37, 4, False, True),
        (4, 37, 4, False, True),
        (8, 37, 4, False, True),
        # Starts snapshot 4: mixes five snapshots and a prefix that restarts
        # from zero.
        (8, 48, 5, True, False),
        # Two requests' verify rows (8 and 6 rows each) in one launch: eight
        # snapshots and a block-writing layer.
        (16, 37, 8, False, True),
        (16, 48, 5, True, False),
        (12, 37, 4, False, True),
        # An odd row count above 8: its expert pick table ends in half a
        # cleared block.
        (9, 37, 4, False, True),
    ],
    ids=[
        "plain-rows1",
        "plain-rows4",
        "plain-rows8",
        "block_write-rows8",
        "eight_blocks-rows16",
        "block_write-rows16",
        "plain-rows12",
        "plain-rows9",
    ],
)
def test_kimi_k3_moe_tail_matches_regular_ops(
    rows: int,
    layer_index: int,
    num_blocks: int,
    restarts_prefix: bool,
    writes_next_mix: bool,
) -> None:
    _spawn(
        _check,
        (layer_index, num_blocks, restarts_prefix, writes_next_mix, rows),
    )


@_TP_GPUS
def test_kimi_k3_moe_tail_gated_norm_matches_the_separate_norm() -> None:
    # The KDA layers' configuration: four snapshots, the next layer's input.
    # The separate norm's tail is checked against the regular ops above.
    _spawn(_check_gated_norm, (37, 4, False, True))


@_TP_GPUS
@pytest.mark.parametrize(
    (
        "width",
        "layer_index",
        "num_blocks",
        "restarts_prefix",
        "writes_next_mix",
        "gated_norm",
    ),
    [
        (8, 37, 8, False, True, True),
        (8, 48, 5, True, False, False),
        (6, 37, 4, False, True, False),
        # The gated norm's last staging chunk is partial in both launches.
        (6, 37, 4, False, True, True),
        (5, 37, 4, False, True, True),
    ],
    ids=[
        "eight_blocks_gated_norm-8",
        "block_write-8",
        "plain-6",
        "gated_norm-6",
        "gated_norm-5",
    ],
)
def test_kimi_k3_moe_tail_two_requests_match_their_own_launches(
    width: int,
    layer_index: int,
    num_blocks: int,
    restarts_prefix: bool,
    writes_next_mix: bool,
    gated_norm: bool,
) -> None:
    _spawn(
        _check_split,
        (width, layer_index, num_blocks, restarts_prefix, writes_next_mix, gated_norm),
    )


def test_kimi_k3_moe_tail_wide_launches_keep_to_their_own_regions() -> None:
    """Launches of up to eight rows keep the one-request layouts; wider
    launches' tagged halves and exchange words lie past them, apart from the
    stop flags every launch shares, and every build's scratch regions end
    before its tagged rows."""
    from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail import contract

    narrow, wide = contract.NARROW_ROWS, contract.MAX_ROWS
    flags = contract.flags_offset()
    assert contract.peer_offset(narrow) == 0
    assert contract.peer_bytes(narrow) <= flags
    assert flags + 256 <= contract.sent_offset(narrow)
    narrow_end = contract.sent_offset(narrow) + 2 * contract.sent_half_bytes(narrow)
    assert narrow_end <= contract.peer_offset(wide)
    assert contract.peer_offset(wide) + contract.peer_bytes(
        wide
    ) <= contract.sent_offset(wide)
    assert (
        contract.sent_offset(wide) + 2 * contract.sent_half_bytes(wide)
        == contract.peer_alloc_bytes()
    )
    for rows in range(1, wide + 1):
        for num_blocks in (1, 8):
            build = contract.KimiK3MoeTailBuild(
                tokens=rows,
                nblocks=num_blocks,
                reset=False,
                eps=EPS,
                out_eps=EPS,
                ln_eps=EPS,
                next_mix=True,
                mix_eps=EPS,
            )
            layout = contract.scratch_layout(build)
            assert sum(layout["xrow"]) <= contract.tag_offset(rows)
            assert sum(layout["mixrdy"]) <= contract.scratch_alloc_bytes()


def test_kimi_k3_moe_tail_rejects_gate_strides_past_int32_offsets() -> None:
    """The gated norm's gate offsets are int32 and reach every row of its
    32-head-row staging chunks: sixteen rows stage sixteen, one row's single
    chunk reaches three. Counting each staged row's 1536 columns, a build
    takes the largest gate stride within int32 and rejects the next."""
    from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail import contract

    def build(rows: int, gate_stride: int) -> None:
        contract.KimiK3MoeTailBuild(
            tokens=rows,
            nblocks=4,
            reset=False,
            eps=EPS,
            out_eps=EPS,
            ln_eps=EPS,
            next_mix=False,
            mix_eps=None,
            gated_norm=True,
            gate_stride=gate_stride,
            norm_eps=EPS,
        )

    for rows, staged in ((16, 16), (1, 3)):
        largest = (2**31 - contract.ATTENTION) // (staged - 1)
        build(rows, largest)
        with pytest.raises(ValueError, match="int32"):
            build(rows, largest + 1)
