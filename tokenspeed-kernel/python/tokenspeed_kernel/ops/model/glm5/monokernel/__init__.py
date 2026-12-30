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

The attention of a layer that reads the slots of an earlier one runs in one
persistent launch: the input norm, the latent projections and their norms, the
rotary embedding, the KV write, the sparse core over these slots, the output
projection, its all-reduce and the residual add. The regular kernels run the rest
of the step.

The runtime packs a layer's part once after loading (``prepare_glm5_*``),
compiles its launches on every rank (``glm5_*_compile``) and runs them each
decode step (``glm5_*_decode``).

A launch takes and returns a layer boundary without its norm: BF16 rows that are
complete (every rank holds the same whole rows, the residual added).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "Glm5AttentionInputs",
    "Glm5LaunchSizes",
    "Glm5LaunchState",
    "Glm5Part",
    "glm5_attention_compile",
    "glm5_attention_decode",
    "glm5_launch_rows",
    "prepare_glm5_attention",
]


@dataclass(frozen=True)
class Glm5LaunchSizes:
    """The sizes of a :class:`Glm5LaunchState`, one for every row count and
    every layer of a part.

    Attributes:
        heap_words: int64 words on the TP group's symmetric heap.
        local_words: int64 words of the rank's own memory.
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
        part: ``"attention"``.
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


def _select(mode: str):
    signature = format_signature(h=dense_tensor_format(torch.bfloat16))
    return select_kernel("monokernel", mode, signature)


def glm5_launch_rows(part: str, *, world: int) -> tuple[int, ...]:
    """The token row counts at which a part's launches serve decode steps.

    Args:
        part: :attr:`Glm5Part.part`.
        world: Ranks of the tensor-parallel group.

    Returns:
        The row counts, ascending. Empty when the part has no launch on so many
        ranks: the regular kernels run it.

    Raises:
        NoKernelFoundError: No registered kernel serves this platform.
    """
    return _select("glm5_launch_rows")(part=part, world=world)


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


# Register the backends (side-effect imports).
import tokenspeed_kernel.ops.model.glm5.monokernel.gluon  # noqa: E402,F401
