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

"""GLM-5.4 decode monokernels (``docs/design/monokernel.md``).

Four launches serve decode steps of 1 to 16 token rows: the attention front
(the projections, norms and cache writes before the sparse core), the MoE FFN,
the experts of the MTP draft, which keeps the regular router, and the attention
of a repeat visit, which reads the history and the loop window. The runtime
prepares the first three once a row count after loading, and the layers of a
model share the prepared buffers. Each row count has its own binary. With decode
graphs, the target runs only the row counts of its captured graphs. The draft's
first steps after a prefill run at any count, so the runtime compiles all of its
launches ahead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "GlmLoopLaunch",
    "compile_glm_loop_attn_front",
    "compile_glm_loop_draft_moe",
    "glm_loop_attn_front_decode",
    "glm_loop_draft_moe_decode",
    "glm_loop_moe_ffn_decode",
    "glm_loop_monokernel_served",
    "glm_loop_repeat_attn_decode",
    "prepare_glm_loop_attn_front",
    "prepare_glm_loop_draft_moe",
    "prepare_glm_loop_moe_ffn",
]


@dataclass(frozen=True)
class GlmLoopLaunch:
    """A launch prepared for one row count.

    Attributes:
        decode: The selected kernel.
        plan: Its plan (opaque to the caller).
        buffers: Its outputs and workspace, which the next launch overwrites.
    """

    decode: Any
    plan: Any
    buffers: Any


def _select(mode: str, rows: int):
    signature = format_signature(h=dense_tensor_format(torch.bfloat16))
    return select_kernel("monokernel", mode, signature, traits={"rows": rows})


def glm_loop_monokernel_served(rows: int) -> bool:
    """Whether this platform has the launches for ``rows`` token rows."""
    try:
        _select("glm_loop_moe_ffn_decode", rows)
    except NoKernelFoundError:
        return False
    return True


def prepare_glm_loop_attn_front(
    kind: str, rows: int, device: torch.device
) -> GlmLoopLaunch:
    """Plan the attention front for ``rows`` token rows and allocate its buffers.

    Args:
        kind: ``"Ib"`` for a layer that computes its index, ``"I"`` for one
            whose index head weights the caller computes, ``"S"`` for a layer
            or repeat visit without an index.
        rows: Token rows of the launch.
        device: Device of the buffers.
    """
    plan, buffers = _select("glm_loop_attn_front_prepare", rows)(kind, rows, device)
    return GlmLoopLaunch(_select("glm_loop_attn_front_decode", rows), plan, buffers)


def prepare_glm_loop_moe_ffn(rows: int, device: torch.device) -> GlmLoopLaunch:
    """Plan the MoE FFN for ``rows`` token rows and allocate its buffers."""
    plan, buffers = _select("glm_loop_moe_ffn_prepare", rows)(rows, device)
    return GlmLoopLaunch(_select("glm_loop_moe_ffn_decode", rows), plan, buffers)


def prepare_glm_loop_draft_moe(rows: int, device: torch.device) -> GlmLoopLaunch:
    """Plan the draft's experts for ``rows`` token rows and allocate the buffers."""
    plan, buffers = _select("glm_loop_draft_moe_prepare", rows)(rows, device)
    return GlmLoopLaunch(_select("glm_loop_draft_moe_decode", rows), plan, buffers)


def compile_glm_loop_attn_front(
    launch: GlmLoopLaunch, inputs: dict[str, torch.Tensor]
) -> None:
    """Compile the kernel of :func:`glm_loop_attn_front_decode` for the same
    arguments, without a launch. The caches need one page and no contents."""
    _select("glm_loop_attn_front_compile", inputs["hidden"].shape[0])(
        launch.plan, launch.buffers, inputs
    )


def compile_glm_loop_draft_moe(
    launch: GlmLoopLaunch, inputs: dict[str, torch.Tensor]
) -> None:
    """Compile the kernel of :func:`glm_loop_draft_moe_decode` for the same
    arguments, without a launch."""
    _select("glm_loop_draft_moe_compile", inputs["hidden"].shape[0])(
        launch.plan, launch.buffers, inputs
    )


def glm_loop_attn_front_decode(
    launch: GlmLoopLaunch, inputs: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Run a prepared attention front, which also writes the layer's caches.

    Args:
        launch: From :func:`prepare_glm_loop_attn_front`.
        inputs: The layer's weights by role, with ``hidden``, ``positions``,
            ``write_slots`` and ``kv_cache``. Kind ``"Ib"`` adds the
            ``index_*`` weights, ``index_write_slots`` and ``index_cache``.
            Kind ``"I"`` also takes the FP32 ``index_head_weights``
            ``[rows, 32]``.

    Returns:
        The ``query``. Kinds ``"I"`` and ``"Ib"`` add ``index_query`` and
        ``index_head_weights``.
    """
    return launch.decode(launch.plan, launch.buffers, inputs)


def glm_loop_moe_ffn_decode(
    launch: GlmLoopLaunch, inputs: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Run a prepared MoE FFN on ``hidden`` and the layer's weights by role.
    ``partial`` of the result is this rank's output before the all-reduce."""
    return launch.decode(launch.plan, launch.buffers, inputs)


def glm_loop_draft_moe_decode(
    launch: GlmLoopLaunch, inputs: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Run the draft's routed and shared experts.

    Args:
        launch: From :func:`prepare_glm_loop_draft_moe`.
        inputs: ``hidden``, the regular router's int32 top-k ``ids`` and FP32
            ``gamma`` ``[rows, 8]``, and the layer's expert weights by role.

    Returns:
        This rank's BF16 output ``[rows, hidden]`` before the all-reduce.
    """
    return launch.decode(launch.plan, launch.buffers, inputs)


def glm_loop_repeat_attn_decode(
    query: torch.Tensor,
    history: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    window: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    weight: torch.Tensor,
    *,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Attend the history and the loop window of a repeat visit.

    Args:
        query: BF16 ``[rows, heads, latent + rope]``.
        history, window: Each a BF16 cache ``[slots, latent + rope]``, the
            int32 slots ``[rows, width]`` each row reads and their int32 counts
            ``[rows]``.
        weight: BF16 value projection ``[heads, value, latent]``.
        softmax_scale: Scale of the attention scores.

    Returns:
        The BF16 values ``[rows, heads * value]``, with their E4M3 codes and
        UE8M0 scales per 32 columns.
    """
    return _select("glm_loop_repeat_attn_decode", query.shape[0])(
        query, history, window, weight, softmax_scale=softmax_scale
    )


# Register the backends (side-effect imports).
import tokenspeed_kernel.ops.model.glm_loop.monokernel.gluon  # noqa: E402,F401
