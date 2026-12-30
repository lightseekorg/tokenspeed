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

"""GLM-5.3 decode monokernels (``docs/design/monokernel.md``).

Parts of a layer's decode step have a persistent launch of their own:

* attention: the input norm, the latent projections and their norms, the
  rotary embedding, the KV write, the sparse core over slots that an earlier
  layer selected, the output projection, its all-reduce and the residual add;
* index front, for a layer that selects its own slots: the same up to the
  query of the sparse core, with the index query, its head weights and the
  write of the index keys. The selection follows with the regular kernels;
* index select: the index front and the selection, joined in one launch.

The regular kernels run the rest of the step.

The runtime packs a layer's part once after loading (``prepare_glm5_*``),
compiles its launches on every rank (``glm5_*_compile``) and runs them each
decode step (``glm5_*_decode``).

Launches take a layer boundary without its norm: BF16 rows that are complete
(every rank holds the same whole rows, the residual added). The attention
returns such rows too, and an index front :class:`Glm5IndexFrontOutputs`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "Glm5AttentionInputs",
    "Glm5IndexFrontInputs",
    "Glm5IndexFrontOutputs",
    "Glm5IndexSelectInputs",
    "Glm5LaunchSizes",
    "Glm5LaunchState",
    "Glm5Part",
    "glm5_attention_compile",
    "glm5_attention_decode",
    "glm5_index_front_compile",
    "glm5_index_front_decode",
    "glm5_index_front_outputs",
    "glm5_index_select_compile",
    "glm5_index_select_decode",
    "glm5_launch_rows",
    "prepare_glm5_attention",
    "prepare_glm5_index_front",
    "prepare_glm5_index_select",
]


@dataclass(frozen=True)
class Glm5LaunchSizes:
    """The sizes of a :class:`Glm5LaunchState`, one for every row count and
    every layer of a part.

    Attributes:
        heap_words: int64 words on the TP group's symmetric heap (0 for a
            launch that waits for no other rank).
        local_words: int64 words of the rank's own memory (0 for none).
        counts: int32 launch counters.
    """

    heap_words: int
    local_words: int
    counts: int


@dataclass(frozen=True)
class Glm5LaunchState:
    """The state that the launches of one part share, in every layer and at
    every row count. The caller allocates it, zeroed, and keeps it.

    A launch reads its number from ``counts`` and moves it on, and the number
    selects the words that it writes and those that it clears. So each part
    needs a state of its own, all ranks must run the same launches on it, and
    ``counts``, ``heap_words`` and ``local_words`` must keep their contents
    together.

    Attributes:
        part: The part whose launches use the state (:attr:`Glm5Part.part`).
        heap_words: int64 ``[sizes.heap_words]`` at the same symmetric heap
            offset on every rank.
        local_words: int64 ``[sizes.local_words]``.
        counts: int32 ``[sizes.counts]``.
        bases: int64 ``[world]``: the symmetric heap base of each rank.
        rank: This rank in the group.
    """

    part: str
    heap_words: torch.Tensor
    local_words: torch.Tensor
    counts: torch.Tensor
    bases: torch.Tensor
    rank: int


@dataclass(frozen=True)
class Glm5Part:
    """One part of a layer packed for its launches.

    Attributes:
        part: ``"attention"``, ``"index_front"`` or ``"index_select"``.
        decode: The selected launch kernel.
        compile: The selected compile-only kernel.
        weights: The kernel's operands, read in place (opaque to the caller).
        rows: The token row counts that the launches serve. Steps of other
            row counts keep the regular path.
        sizes: The sizes of the launch state.
    """

    part: str
    decode: Any
    compile: Any
    weights: Any
    rows: tuple[int, ...]
    sizes: Glm5LaunchSizes


@dataclass(frozen=True)
class Glm5AttentionInputs:
    """What an attention launch reads and writes besides its rows and weights.

    Attributes:
        kv_cache: E4M3 ``[slots, 576]``: the layer's latent cache (512 latent,
            then 64 rotated position channels). The launch writes the rows'
            keys into it.
        write_slots: int64 ``[rows]``: the cache slot of each row.
        selected: int32 ``[rows, 2048]``: the cache slots that each row
            attends to. They may include slots that this launch writes.
        selected_counts: int32 ``[rows]``: how many of them count; the launch
            ignores the entries behind.
        positions: int64 ``[rows]``: the token positions.
        cos_sin: FP32 ``[positions, 64]``: the rotary table, 32 cosines then
            32 sines.
    """

    kv_cache: torch.Tensor
    write_slots: torch.Tensor
    selected: torch.Tensor
    selected_counts: torch.Tensor
    positions: torch.Tensor
    cos_sin: torch.Tensor


@dataclass(frozen=True)
class Glm5IndexFrontInputs:
    """What an index front launch reads and writes besides its rows, weights
    and outputs.

    Attributes:
        kv_cache: E4M3 ``[slots, 576]``, as for :class:`Glm5AttentionInputs`.
        index_plane: uint8 ``[pages, 8448]``: the layer's index keys, a page
            of 64 slots: their E4M3 channels ``[64, 128]``, then their FP32
            scales. The launch writes the rows' keys into it.
        write_slots: int64 ``[rows]``: the slot of each row in both.
        positions: int64 ``[rows]``: the token positions.
        cos_sin: FP32 ``[positions, 64]``: the attention's rotary table, 32
            cosines then 32 sines.
        index_cos_sin: The indexer's rotary table, of the same layout.
    """

    kv_cache: torch.Tensor
    index_plane: torch.Tensor
    write_slots: torch.Tensor
    positions: torch.Tensor
    cos_sin: torch.Tensor
    index_cos_sin: torch.Tensor


@dataclass(frozen=True)
class Glm5IndexFrontOutputs:
    """What an index front launch leaves for the selection and the sparse core.

    Attributes:
        query: E4M3 ``[rows, heads, 576]``: the sparse core's query.
        index_query: E4M3 ``[rows, 32, 128]``: the selection's query.
        index_scales: FP32 ``[rows, 32]``: its scale of each head.
        head_weights: BF16 ``[rows, 32]``: its head weights, unscaled.
    """

    query: torch.Tensor
    index_query: torch.Tensor
    index_scales: torch.Tensor
    head_weights: torch.Tensor

    def head(self, rows: int) -> Glm5IndexFrontOutputs:
        """The first ``rows`` rows."""
        return Glm5IndexFrontOutputs(
            self.query[:rows],
            self.index_query[:rows],
            self.index_scales[:rows],
            self.head_weights[:rows],
        )


@dataclass(frozen=True)
class Glm5IndexSelectInputs:
    """What a launch of an index front with its selection reads and writes
    besides its rows, weights and the front's outputs.

    Attributes:
        front: The index front's.
        seq_lens: int32 ``[requests]``: the keys of each request, those of the
            step's rows included. Row ``t`` of a request is its token at
            position ``seq_len - tokens_per_request + t``.
        block_table: int32 ``[requests, pages]``: each request's pages of the
            index plane.
        selected: int32 ``[rows, 2048]``, written: the slots of each row's best
            keys in any order, -1 past the row's count.
        selected_counts: int32 ``[rows]``, written.
    """

    front: Glm5IndexFrontInputs
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    selected: torch.Tensor
    selected_counts: torch.Tensor


def _select(mode: str):
    signature = format_signature(h=dense_tensor_format(torch.bfloat16))
    return select_kernel("monokernel", mode, signature)


def glm5_launch_rows(
    part: str, *, world: int, tokens_per_request: int
) -> tuple[int, ...]:
    """The token row counts at which a part's launches serve decode steps.

    Args:
        part: :attr:`Glm5Part.part`.
        world: Ranks of the tensor-parallel group.
        tokens_per_request: The consecutive rows of one request.

    Returns:
        The row counts, ascending. Empty when the part has no launch on so many
        ranks: the regular kernels run it.

    Raises:
        NoKernelFoundError: No registered kernel serves this platform.
    """
    return _select("glm5_launch_rows")(
        part=part, world=world, tokens_per_request=tokens_per_request
    )


def _check_launch(part: Glm5Part, name: str, state: Glm5LaunchState, rows: int) -> None:
    if part.part != name or state.part != name:
        raise ValueError(
            f"a {name} launch takes a packed {name} part and the {name} state, got "
            f"{part.part} and {state.part}"
        )
    if rows not in part.rows:
        raise ValueError(f"the {name} launch serves {part.rows} rows, got {rows}")


def prepare_glm5_attention(
    *,
    weights: dict[str, torch.Tensor],
    constants: dict[str, float],
    tokens_per_request: int,
    world: int,
) -> Glm5Part:
    """Pack the attention part of a layer that reads the slots of an earlier one.
    The launches read the regular path's weights in place, so no weight is stored
    twice.

    Args:
        weights: This rank's weights, contiguous, with ``A`` output channels
            (its heads times 256). ``input_norm`` BF16 ``[H]``; ``qkv`` E4M3
            ``[2688, H]`` (q latent, kv latent, position channels, padding)
            and ``qkv_scales`` FP32 ``[21, H / 128]``; ``q_norm`` BF16
            ``[2048]``; ``kv_norm`` BF16 ``[512]``; ``q_b`` E4M3 ``[A, 2048]``
            and ``q_b_scales`` FP32 ``[A / 128, 16]``; ``absorb`` BF16
            ``[heads, 512, 192]`` (``w_kc``); ``value`` BF16 ``[heads, 256,
            512]`` (``w_vc``); ``out`` E4M3 ``[H, A]`` and ``out_scales`` FP32
            ``[H / 128, A / 128]``.
        constants: ``input_eps``, ``latent_eps`` (the norms' epsilons) and
            ``softmax_scale``.
        tokens_per_request: The consecutive rows of one request.
        world: Ranks of the tensor-parallel group.

    Returns:
        The packed part.

    Raises:
        NoKernelFoundError: No registered kernel serves this platform.
        ValueError: A weight's dtype, shape or layout is not the one the
            kernel supports.
    """
    packed, rows, sizes = _select("glm5_attention_prepare")(
        weights=weights,
        constants=constants,
        tokens_per_request=tokens_per_request,
        world=world,
    )
    return Glm5Part(
        part="attention",
        decode=_select("glm5_attention_decode"),
        compile=_select("glm5_attention_compile"),
        weights=packed,
        rows=rows,
        sizes=sizes,
    )


def glm5_attention_decode(
    part: Glm5Part,
    state: Glm5LaunchState,
    inputs: Glm5AttentionInputs,
    x: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Run a packed attention part (every rank of the TP group runs it at
    once).

    Args:
        part: From :func:`prepare_glm5_attention`.
        state: The attention launches' state.
        inputs: The step's cache, slots and positions.
        x: BF16 ``[rows, H]``: the complete rows before the input norm.
        out: BF16 ``[rows, H]``, written: ``x`` plus the attention's output,
            before the FFN norm. It must not be ``x``.
    """
    _check_launch(part, "attention", state, x.shape[0])
    part.decode(weights=part.weights, state=state, inputs=inputs, x=x, out=out)


def glm5_attention_compile(
    part: Glm5Part,
    state: Glm5LaunchState,
    inputs: Glm5AttentionInputs,
    x: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Compile the launch that :func:`glm5_attention_decode` runs for the same
    arguments without running it. The binary depends on the size of the
    layer's cache, which is the same in every layer. A launch waits for the
    other ranks, so every rank compiles, and then the ranks synchronize,
    before the first launch."""
    _check_launch(part, "attention", state, x.shape[0])
    part.compile(weights=part.weights, state=state, inputs=inputs, x=x, out=out)


def prepare_glm5_index_front(
    *,
    weights: dict[str, torch.Tensor],
    constants: dict[str, float],
    tokens_per_request: int,
    world: int,
) -> Glm5Part:
    """Pack the index front of a layer that selects its own slots. The
    launches read the regular path's weights in place, so no weight is stored
    twice.

    Args:
        weights: This rank's weights, contiguous: those of
            :func:`prepare_glm5_attention` but ``value``, ``out`` and
            ``out_scales``, and the indexer's: ``index_q`` E4M3 ``[4096,
            2048]`` and ``index_q_scales`` FP32 ``[32, 16]`` (``wq_b``);
            ``index_key`` BF16 ``[160, H]`` (``wk``, then ``weights_proj``);
            ``key_norm`` and ``key_bias`` FP32 ``[128]`` (``k_norm``).
        constants: ``input_eps``, ``latent_eps`` and ``key_eps`` (the norms'
            epsilons).
        tokens_per_request: The consecutive rows of one request.
        world: Ranks of the tensor-parallel group.

    Returns:
        The packed part.

    Raises:
        NoKernelFoundError: No registered kernel serves this platform.
        ValueError: A weight's dtype, shape or layout is not the one the
            kernel supports.
    """
    packed, rows, sizes = _select("glm5_index_front_prepare")(
        weights=weights,
        constants=constants,
        tokens_per_request=tokens_per_request,
        world=world,
    )
    return Glm5Part(
        part="index_front",
        decode=_select("glm5_index_front_decode"),
        compile=_select("glm5_index_front_compile"),
        weights=packed,
        rows=rows,
        sizes=sizes,
    )


def glm5_index_front_outputs(
    rows: int, heads: int, device: torch.device
) -> Glm5IndexFrontOutputs:
    """Allocate the outputs of an index front launch of ``rows`` rows, zeroed,
    for ``heads`` attention heads on this rank. The caller picks the memory
    region and may share them between layers."""
    e4m3 = torch.float8_e4m3fn
    return Glm5IndexFrontOutputs(
        query=torch.zeros(rows, heads, 576, dtype=e4m3, device=device),
        index_query=torch.zeros(rows, 32, 128, dtype=e4m3, device=device),
        index_scales=torch.zeros(rows, 32, dtype=torch.float32, device=device),
        head_weights=torch.zeros(rows, 32, dtype=torch.bfloat16, device=device),
    )


def glm5_index_front_decode(
    part: Glm5Part,
    state: Glm5LaunchState,
    inputs: Glm5IndexFrontInputs,
    x: torch.Tensor,
    out: Glm5IndexFrontOutputs,
) -> None:
    """Run a packed index front. It waits for no other rank.

    Args:
        part: From :func:`prepare_glm5_index_front`.
        state: The index front launches' state.
        inputs: The step's caches, slots and positions.
        x: BF16 ``[rows, H]``: the complete rows before the input norm.
        out: The outputs of ``rows`` rows, written.
    """
    _check_launch(part, "index_front", state, x.shape[0])
    part.decode(weights=part.weights, state=state, inputs=inputs, x=x, out=out)


def glm5_index_front_compile(
    part: Glm5Part,
    state: Glm5LaunchState,
    inputs: Glm5IndexFrontInputs,
    x: torch.Tensor,
    out: Glm5IndexFrontOutputs,
) -> None:
    """Compile the launch that :func:`glm5_index_front_decode` runs for the
    same arguments without running it. The launches that follow it wait for the
    other ranks, so every rank compiles, and then the ranks synchronize,
    before the first launch."""
    _check_launch(part, "index_front", state, x.shape[0])
    part.compile(weights=part.weights, state=state, inputs=inputs, x=x, out=out)


def prepare_glm5_index_select(*, front: Glm5Part, softmax_scale: float) -> Glm5Part:
    """Join a packed index front with the selection of the layer's slots.

    Args:
        front: From :func:`prepare_glm5_index_front`.
        softmax_scale: The factor of the selection's scores.

    Returns:
        The packed part. Its launches have a state of their own, apart from the
        front's, and may serve fewer row counts, or none.
    """
    if front.part != "index_front":
        raise ValueError(f"the launch joins an index_front part, got {front.part}")
    packed, rows, sizes = _select("glm5_index_select_prepare")(
        front=front.weights, softmax_scale=softmax_scale
    )
    return Glm5Part(
        part="index_select",
        decode=_select("glm5_index_select_decode"),
        compile=_select("glm5_index_select_compile"),
        weights=packed,
        rows=rows,
        sizes=sizes,
    )


def glm5_index_select_decode(
    part: Glm5Part,
    state: Glm5LaunchState,
    inputs: Glm5IndexSelectInputs,
    x: torch.Tensor,
    out: Glm5IndexFrontOutputs,
) -> None:
    """Run a packed index front and its selection, with the results of
    :func:`glm5_index_front_decode` and then the regular decode selection. It
    waits for no other rank.

    Args:
        part: From :func:`prepare_glm5_index_select`.
        state: The state of the launches of index fronts with their selection.
        inputs: The step's caches, slots, positions and requests.
        x: BF16 ``[rows, H]``: the complete rows before the input norm.
        out: The front's outputs of ``rows`` rows, written.
    """
    _check_launch(part, "index_select", state, x.shape[0])
    part.decode(weights=part.weights, state=state, inputs=inputs, x=x, out=out)


def glm5_index_select_compile(
    part: Glm5Part,
    state: Glm5LaunchState,
    inputs: Glm5IndexSelectInputs,
    x: torch.Tensor,
    out: Glm5IndexFrontOutputs,
) -> None:
    """:func:`glm5_index_front_compile` for :func:`glm5_index_select_decode`."""
    _check_launch(part, "index_select", state, x.shape[0])
    part.compile(weights=part.weights, state=state, inputs=inputs, x=x, out=out)


# Register the backends (side-effect imports).
import tokenspeed_kernel.ops.model.glm5.monokernel.gluon  # noqa: E402,F401
