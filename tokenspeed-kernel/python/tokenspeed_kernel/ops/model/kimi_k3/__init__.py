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

"""Kimi-K3's fused decode MoE layer tail.

One launch runs a decoder layer from its attention output to the layer's
output: the attention o-projection and its all-reduce across the
tensor-parallel ranks, the MLP-side AttnRes mix and post-attention norm, the
router, the latent projections, the shared and routed experts, and their
reduction. It can also write the next layer's attention input (its AttnRes
mix and input norm), which that layer then reads instead of mixing.

The ranks exchange values through each other's memory inside the launch, so
every rank of the group runs the same layers' tails in the same order.

The runtime asks which expert bank layout the tail reads while it builds the
layers (:func:`kimi_k3_moe_tail_expert_layout`), prepares the per-rank buffers
once before graph capture (:func:`prepare_kimi_k3_moe_tail`), packs each
layer's weights (:func:`pack_kimi_k3_moe_tail_layer`), and then runs a layer
per step (:func:`kimi_k3_moe_tail`).

Between two tails, a KDA layer's front can run as one launch as well: the
layer's merged input projection, which also writes the next layer's AttnRes
block partials, and the speculative verify that reads it
(:func:`kimi_k3_kda_front`). The runtime prepares its buffers once before graph
capture (:func:`prepare_kimi_k3_kda_front`) and hands the layer's verify the
projection unlaunched (:class:`KimiK3KdaInputProjection`); where the launch
does not serve a step (:func:`kimi_k3_kda_front_serves`), the projection runs on
its own first (:func:`kimi_k3_kda_project`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from tokenspeed_kernel.ops.attention.kda import KdaRetainedRecords
from tokenspeed_kernel.ops.gemm import linear_attnres_partials
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.registry import KernelRegistry
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "KimiK3KdaFront",
    "KimiK3KdaInputProjection",
    "KimiK3MoeTail",
    "KimiK3MoeTailLayer",
    "KimiK3MoeTailShape",
    "KimiK3NextMix",
    "kimi_k3_kda_front",
    "kimi_k3_kda_front_serves",
    "kimi_k3_kda_project",
    "kimi_k3_moe_tail",
    "kimi_k3_moe_tail_applies_attn_norm",
    "kimi_k3_moe_tail_expert_layout",
    "kimi_k3_moe_tail_rows",
    "pack_kimi_k3_moe_tail_layer",
    "prepare_kimi_k3_kda_front",
    "prepare_kimi_k3_moe_tail",
]


@dataclass(frozen=True)
class KimiK3MoeTailShape:
    """The model and parallel sizes a tail serves.

    Attributes:
        rows: The token rows of every step the tail runs (one request's
            decode or speculative verify).
        hidden_size: The model's hidden size.
        tp_size: The tensor-parallel group size; the attention, the experts
            and the shared experts are all split over it.
        num_heads: The attention heads over all ranks.
        head_dim: The attention value head dimension.
        num_experts: The routed experts.
        top_k: The routed experts per token.
        latent_size: The routed experts' latent hidden size.
        intermediate_size: One routed expert's intermediate size.
        shared_intermediate_size: The shared experts' intermediate size.
        weight_dtype: The routed experts' stored weight format.
        num_expert_groups: The router's expert groups.
        topk_groups: The groups each token's routes come from.
        scoring_func: The router's score function.
        routed_scaling_factor: The routed experts' output scale.
        renormalize: Whether the top-k weights are renormalized to sum to 1.
        situ_beta: The experts' SiTU activation beta.
        situ_linear_beta: The experts' SiTU linear-branch beta.
    """

    rows: int
    hidden_size: int
    tp_size: int
    num_heads: int
    head_dim: int
    num_experts: int
    top_k: int
    latent_size: int
    intermediate_size: int
    shared_intermediate_size: int
    weight_dtype: str
    num_expert_groups: int
    topk_groups: int
    scoring_func: str
    routed_scaling_factor: float
    renormalize: bool
    situ_beta: float
    situ_linear_beta: float | None


@dataclass(frozen=True)
class KimiK3MoeTail:
    """The selected tail kernels and this rank's buffers that every layer's
    launch shares.

    Attributes:
        shape: The sizes the tail serves.
        pack: The selected kernel that packs a layer.
        decode: The selected kernel that runs a layer.
        workspace: This rank's buffers (opaque to the caller).
    """

    shape: KimiK3MoeTailShape
    pack: Any
    decode: Any
    workspace: Any


@dataclass(frozen=True)
class KimiK3MoeTailLayer:
    """One layer packed for its tail launch.

    Attributes:
        tail: The tail the layer runs on.
        weights: The layer's weights as the kernel reads them (opaque).
        options: The layer's fixed launch options (opaque but for
            ``applies_attn_norm``, whether the model hands the decode
            ``attn_norm``).
    """

    tail: KimiK3MoeTail
    weights: Any
    options: Any


@dataclass(frozen=True)
class KimiK3NextMix:
    """The next layer's attention input, which a tail can write as well: the
    next layer's attention-side AttnRes mix of its block partial and this
    layer's output, then its input norm (``attnres_combine``).

    Attributes:
        score_weight: The next layer's attention-side AttnRes score norm
            weight times its score projection, ``[hidden]`` BF16.
        input_norm: The next layer's input norm weight, ``[hidden]`` BF16.
        partial: The next layer's attention-side FP32 block partial
            ``(max [rows], sum [rows], accumulator [rows, hidden])``.
        out: Where the next layer's input goes, ``[rows, hidden]`` BF16.
    """

    score_weight: torch.Tensor
    input_norm: torch.Tensor
    partial: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    out: torch.Tensor


def _select(mode: str, shape: KimiK3MoeTailShape):
    signature = format_signature(hidden_states=dense_tensor_format(torch.bfloat16))
    traits = {
        "rows": shape.rows,
        "hidden_size": shape.hidden_size,
        "tp_size": shape.tp_size,
        "num_heads": shape.num_heads,
        "head_dim": shape.head_dim,
        "num_experts": shape.num_experts,
        "top_k": shape.top_k,
        "latent_size": shape.latent_size,
        "intermediate_size": shape.intermediate_size,
        "shared_intermediate_size": shape.shared_intermediate_size,
        "weight_dtype": shape.weight_dtype,
        "num_expert_groups": shape.num_expert_groups,
        "topk_groups": shape.topk_groups,
        "scoring_func": shape.scoring_func,
        "routed_scaling_factor": shape.routed_scaling_factor,
        "renormalize": shape.renormalize,
        "situ_beta": shape.situ_beta,
        "situ_linear_beta": shape.situ_linear_beta,
        # A tail launch keeps every workgroup resident at once, one a compute
        # unit.
        "compute_units": current_platform().sm_count,
    }
    return select_kernel("kimi_k3", mode, signature, traits=traits)


def kimi_k3_moe_tail_expert_layout(shape: KimiK3MoeTailShape) -> str | None:
    """The routed-expert bank layout the tail reads at ``shape``, for the MoE
    layers to store their banks in; None when no tail kernel serves ``shape``
    on this platform.

    Args:
        shape: The sizes the tail would serve.
    """
    try:
        decode = _select("moe_tail", shape)
    except NoKernelFoundError:
        return None
    (layout,) = KernelRegistry.get().get_by_name(decode.name).traits["expert_layout"]
    return layout


def prepare_kimi_k3_moe_tail(
    shape: KimiK3MoeTailShape,
    *,
    rank: int,
    cpu_group: Any,
    device: torch.device,
) -> KimiK3MoeTail:
    """Build this rank's tail buffers for a ``shape`` that
    :func:`kimi_k3_moe_tail_expert_layout` found a tail for.

    Collective over ``cpu_group``: every rank of the tensor-parallel group
    calls it at the same point, before graph capture, and gets the other
    ranks' buffer addresses.

    Args:
        shape: The sizes the tail serves.
        rank: This rank in the tensor-parallel group.
        cpu_group: The tensor-parallel group's CPU (gloo) process group.
        device: This rank's device.
    """
    prepare = _select("moe_tail_prepare", shape)
    pack = _select("moe_tail_pack", shape)
    decode = _select("moe_tail", shape)
    workspace = prepare(shape=shape, rank=rank, cpu_group=cpu_group, device=device)
    return KimiK3MoeTail(shape=shape, pack=pack, decode=decode, workspace=workspace)


def pack_kimi_k3_moe_tail_layer(
    tail: KimiK3MoeTail,
    *,
    layer_index: int,
    starts_step: bool,
    num_blocks: int,
    restarts_prefix: bool,
    eps: dict[str, float],
    tensors: dict[str, torch.Tensor],
    writes_next_mix: bool,
) -> KimiK3MoeTailLayer:
    """Check a layer's weights and fix its launch options, once before graph
    capture.

    Args:
        tail: The prepared tail.
        layer_index: The layer's index in the model; it keeps the layer's
            handoffs apart from the other layers' within a step.
        starts_step: Whether this is the first layer of a step to launch a
            tail, which advances the step counter that tags every handoff.
        num_blocks: The AttnRes snapshot blocks the MLP-side mix reads.
        restarts_prefix: Whether the layer writes a new snapshot block, so the
            tail starts its residual prefix from zero instead of the incoming
            stream.
        eps: The norms' epsilons: ``"mlp_res"`` (the MLP-side AttnRes score
            norm), ``"post_attention"`` (the post-attention norm),
            ``"latent"`` (the routed experts' latent norm) and, with
            ``writes_next_mix``, ``"next_mix"`` (the next layer's
            attention-side AttnRes score norm, which also normalizes its
            input).
        tensors: The layer's weights by role: ``o_proj``, ``mlp_res_norm``,
            ``mlp_res_proj``, ``post_attention_norm``, ``router``,
            ``router_bias``, ``latent_down``, ``latent_norm``, ``latent_up``,
            ``shared_gate_up``, ``shared_down``, and the routed experts'
            ``w13``, ``w13_scale``, ``w2`` and ``w2_scale`` as the MoE layer
            stores them in the tail's bank layout.
        writes_next_mix: Whether every step's tail also writes the next
            layer's attention input (:class:`KimiK3NextMix`).

    Raises:
        ValueError: When a weight's dtype, shape or layout is not the one the
            kernel reads.
    """
    weights, options = tail.pack(
        workspace=tail.workspace,
        shape=tail.shape,
        layer_index=layer_index,
        starts_step=starts_step,
        num_blocks=num_blocks,
        restarts_prefix=restarts_prefix,
        eps=eps,
        tensors=tensors,
        writes_next_mix=writes_next_mix,
    )
    return KimiK3MoeTailLayer(tail=tail, weights=weights, options=options)


def kimi_k3_moe_tail(
    layer: KimiK3MoeTailLayer,
    attn_output: torch.Tensor,
    stream: torch.Tensor | None,
    block_residual: torch.Tensor,
    out: torch.Tensor,
    *,
    next_mix: KimiK3NextMix | None,
    attn_norm: Any = None,
) -> torch.Tensor:
    """Run one layer's tail.

    Every rank of the group runs the same layers' tails in the same order. A
    layer's first call is collective as well: every rank compiles the launch,
    then the ranks meet before any of them launches.

    Args:
        layer: The packed layer.
        attn_output: This rank's gated attention output, the o-projection's
            input, ``[rows, num_heads / tp_size * head_dim]`` BF16.
        stream: The residual stream entering the layer, ``[rows, hidden]``
            BF16, read only; None on a layer that restarts the prefix.
        block_residual: The AttnRes snapshots, ``[blocks, rows, hidden]``
            with the hidden dimension contiguous.
        out: The layer's output stream, ``[rows, hidden]`` BF16.
        next_mix: The next layer's attention input to write, given exactly
            when the layer was packed with ``writes_next_mix``.
        attn_norm: Where :func:`kimi_k3_moe_tail_applies_attn_norm` holds, a
            KDA layer's gated output norm (``gate``, ``weight``, ``eps``), with
            ``attn_output`` the raw recurrence output it normalizes.

    Returns:
        ``out``.
    """
    layer.tail.decode(
        layer.tail.workspace,
        layer.weights,
        layer.options,
        attn_output=attn_output,
        stream=stream,
        block_residual=block_residual,
        out=out,
        next_mix=next_mix,
        **({} if attn_norm is None else {"attn_norm": attn_norm}),
    )
    return out


def kimi_k3_moe_tail_applies_attn_norm(layer: KimiK3MoeTailLayer) -> bool:
    """Whether :func:`kimi_k3_moe_tail` applies a KDA layer's gated output
    norm to ``layer``'s attention output in place of the norm's own launch.
    It does not where the KDA verify applies the norm inline at a row count
    the layer's tail takes."""
    return layer.options.applies_attn_norm


def kimi_k3_moe_tail_rows(layer: KimiK3MoeTailLayer) -> frozenset[int]:
    """The row counts :func:`kimi_k3_moe_tail` takes for ``layer``: the
    shape's rows, and multiples of them where the kernel takes several
    requests' steps in one launch."""
    return layer.options.rows


@dataclass(frozen=True)
class KimiK3KdaFront:
    """The selected KDA front kernels and this rank's buffers that every KDA
    layer's launch shares.

    Attributes:
        serves: The selected kernel that tells whether one launch serves a
            step.
        launch: The selected kernel that runs a layer's front.
        workspace: This rank's buffers (opaque to the caller).
    """

    serves: Any
    launch: Any
    workspace: Any


@dataclass(frozen=True)
class KimiK3KdaInputProjection:
    """A KDA layer's merged input projection that also writes the next
    layer's AttnRes block partials (``linear_attnres_partials``), handed to the
    layer's verify before it runs. The verify runs it in its own launch where
    :func:`kimi_k3_kda_front_serves` holds, and otherwise runs it first
    (:func:`kimi_k3_kda_project`).

    Attributes:
        front: The prepared front (:func:`prepare_kimi_k3_kda_front`).
        hidden_states: The layer's attention input, ``[rows, hidden]`` BF16.
        weight: The merged projection weight, ``[projection rows, hidden]``
            BF16: the q|k|v, output gate, f_a and beta rows, then padding.
        blocks: The AttnRes snapshots the partials read,
            ``[blocks, rows, hidden]`` BF16.
        score_weight_a: The first partial's score weight, ``[hidden]`` BF16.
        score_weight_b: The second partial's score weight, ``[hidden]`` BF16.
        scratch_a: The first partial's FP32 ``(max, sum, accumulator)``
            outputs, ``([rows], [rows], [rows, hidden])``.
        scratch_b: The second partial's outputs, as ``scratch_a``.
        eps: The partials' RMSNorm epsilon.
        out: The projection's output, contiguous ``[rows, projection rows]``
            BF16. Its column views are the verify's inputs and the gated
            norm's gate, written once the verify returns.
    """

    front: KimiK3KdaFront
    hidden_states: torch.Tensor
    weight: torch.Tensor
    blocks: torch.Tensor
    score_weight_a: torch.Tensor
    score_weight_b: torch.Tensor
    scratch_a: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    scratch_b: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    eps: float
    out: torch.Tensor


def prepare_kimi_k3_kda_front(
    *, hidden_size: int, head_dim: int, device: torch.device
) -> KimiK3KdaFront | None:
    """Select the KDA front kernels and build this rank's buffers, once before
    graph capture; None when no kernel serves these sizes on this platform.

    The buffers persist across launches, in the persistent workspace region
    (``tokenspeed_kernel.workspace.persistent_workspace_region``).

    Args:
        hidden_size: The model's hidden size.
        head_dim: The KDA head dimension.
        device: This rank's device.
    """
    signature = format_signature(hidden_states=dense_tensor_format(torch.bfloat16))
    traits = {"hidden_size": hidden_size, "head_dim": head_dim}
    try:
        launch = select_kernel("kimi_k3", "kda_front", signature, traits=traits)
    except NoKernelFoundError:
        return None
    prepare = select_kernel("kimi_k3", "kda_front_prepare", signature, traits=traits)
    serves = select_kernel("kimi_k3", "kda_front_serves", signature, traits=traits)
    return KimiK3KdaFront(
        serves=serves, launch=launch, workspace=prepare(device=device)
    )


def kimi_k3_kda_front_serves(
    projection: KimiK3KdaInputProjection,
    *,
    batch_size: int,
    draft_token_num: int,
    num_heads: int,
    head_dim: int,
    history_capacity: int,
    lower_bound: float | None,
    ring_dtype: torch.dtype,
) -> bool:
    """Whether one launch runs ``projection`` and the verify of this step.

    Args:
        projection: The layer's unlaunched input projection.
        batch_size: The step's requests.
        draft_token_num: The verify window of each request.
        num_heads: This rank's KDA heads.
        head_dim: The KDA head dimension.
        history_capacity: The retained records' capacity per slot.
        lower_bound: The decay gate's lower bound, or None.
        ring_dtype: The pre-convolution ring's dtype.
    """
    front = projection.front
    return front.serves(
        front.workspace,
        rows=projection.hidden_states.shape[0],
        batch_size=batch_size,
        draft_token_num=draft_token_num,
        num_heads=num_heads,
        head_dim=head_dim,
        projection_rows=projection.weight.shape[0],
        history_capacity=history_capacity,
        lower_bound=lower_bound,
        ring_matches_projection=ring_dtype == projection.out.dtype,
    )


def kimi_k3_kda_project(projection: KimiK3KdaInputProjection) -> torch.Tensor:
    """Run ``projection`` on its own (``linear_attnres_partials``).

    Returns:
        ``projection.out``.
    """
    return linear_attnres_partials(
        projection.hidden_states,
        projection.weight,
        projection.blocks,
        projection.score_weight_a,
        projection.score_weight_b,
        projection.scratch_a,
        projection.scratch_b,
        eps=projection.eps,
        out=projection.out,
    )


def kimi_k3_kda_front(
    projection: KimiK3KdaInputProjection,
    *,
    conv_weights: torch.Tensor,
    f_b_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_pool: torch.Tensor,
    read_indices: torch.Tensor,
    num_heads: int,
    head_dim: int,
    draft_token_num: int,
    lower_bound: float | None,
    retained_records: KdaRetainedRecords,
) -> torch.Tensor:
    """Run ``projection`` and the step's retained verify over its columns in
    one launch, for a step :func:`kimi_k3_kda_front_serves` accepts.

    The results equal :func:`kimi_k3_kda_project` followed by
    ``kda_fused_paged_verify`` over the projection's q|k|v, f_a and beta
    columns (gate projected inside the verify, no output norm), bit for bit.

    Args:
        projection: The layer's unlaunched input projection.
        conv_weights, f_b_weight, A_log, dt_bias, state_pool, read_indices,
        num_heads, head_dim, draft_token_num, lower_bound, retained_records:
            The verify's operands, as ``kda_fused_paged_verify`` takes them;
            ``retained_records`` carries the pre-convolution ring.

    Returns:
        The verify's output, ``[1, rows, num_heads, head_dim]``.
    """
    front = projection.front
    return front.launch(
        front.workspace,
        projection,
        conv_weights=conv_weights,
        f_b_weight=f_b_weight,
        A_log=A_log,
        dt_bias=dt_bias,
        state_pool=state_pool,
        read_indices=read_indices,
        num_heads=num_heads,
        head_dim=head_dim,
        draft_token_num=draft_token_num,
        lower_bound=lower_bound,
        retained_records=retained_records,
    )


# Registers the tail and KDA front kernels with the registry.
import tokenspeed_kernel.ops.model.kimi_k3.gluon  # noqa: E402,F401
