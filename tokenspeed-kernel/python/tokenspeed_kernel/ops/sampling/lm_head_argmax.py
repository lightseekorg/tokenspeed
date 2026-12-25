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

"""A vocabulary-parallel LM head with its greedy token in one launch.

``lm_head_argmax`` multiplies a rank's BF16 LM-head shard by the hidden
rows, rounds every logit to BF16 (the regular head GEMM's output), and
returns each row's token id over the whole vocabulary: the largest BF16
logit, ties toward the lowest id, NaN logits never selected (a row of only
NaN logits reports -1). That is the regular path's head GEMM, its local
argmax, ``vocab_parallel_argmax_keys``, the group's word MAX and
``argmax_key_index`` in one kernel; the logits match the regular head's up
to the FP32 summation order, and the ids are the argmax of those logits.

A caller prepares the operation once (:func:`prepare_lm_head_argmax`):
the selected kernel, its workspace and, in a tensor-parallel group, the
group's prepared word MAX (the comm backend's ``prepare_word_max`` state),
whose mailbox and call counter the launch shares with every other word MAX
of the group. Every rank makes the same calls in one stream order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "LmHeadArgmax",
    "lm_head_argmax",
    "prepare_lm_head_argmax",
]


@dataclass(frozen=True)
class LmHeadArgmax:
    """A prepared LM head argmax (:func:`prepare_lm_head_argmax`).

    Attributes:
        kernel: The selected launch.
        workspace: The launch's merge state (opaque; every launch leaves it as
            it found it). Persistent: a memory release must keep its contents.
        word_max: The group's prepared word MAX, or None for one rank.
        max_rows: The most hidden rows a call takes.
        vocab_rows: Rows of the rank's LM-head shard.
        hidden: The hidden size.
    """

    kernel: Any
    workspace: torch.Tensor
    word_max: Any
    max_rows: int
    vocab_rows: int
    hidden: int


def _select(mode: str, traits: dict[str, int]):
    signature = format_signature(weight=dense_tensor_format(torch.bfloat16))
    return select_kernel("sampling", mode, signature, traits=traits)


def prepare_lm_head_argmax(
    *,
    max_rows: int,
    vocab_rows: int,
    hidden: int,
    world: int,
    word_max: Any,
    device: torch.device,
) -> LmHeadArgmax:
    """Prepare the fused LM head argmax for one caller (for example the draft
    head, or the target head): one workspace each.

    Args:
        max_rows: The most hidden rows a call takes (16 at most).
        vocab_rows: Rows of this rank's BF16 LM-head shard.
        hidden: The hidden size (the shard's columns).
        world: Ranks of the tensor-parallel group the vocabulary is sharded
            over.
        word_max: With ``world > 1``, the group's prepared Lamport word MAX
            (``tokenspeed_kernel.ops.communication.iris.prepare_iris_lamport_word_max``,
            the comm backend's ``prepare_word_max`` state) for at least
            ``max_rows`` words; None with one rank.
        device: The device of the shard.

    Returns:
        The prepared operation.

    Raises:
        NoKernelFoundError: No kernel serves this platform, or every row count
            up to ``max_rows`` of this shard over ``world`` ranks.
        ValueError: ``word_max`` does not match ``world`` or ``max_rows``.
    """
    if (world > 1) != (word_max is not None):
        raise ValueError("a group of several ranks, and only one, takes its word MAX")
    if word_max is not None and word_max.max_rows < max_rows:
        raise ValueError(f"the word MAX takes {word_max.max_rows} rows, not {max_rows}")
    traits = {
        "max_rows": max_rows,
        "vocab_rows": vocab_rows,
        "hidden": hidden,
        "world": world,
    }
    prepare = _select("lm_head_argmax_prepare", traits)
    workspace = prepare(
        max_rows=max_rows,
        vocab_rows=vocab_rows,
        hidden=hidden,
        world=world,
        device=device,
    )
    return LmHeadArgmax(
        kernel=_select("lm_head_argmax", traits),
        workspace=workspace,
        word_max=word_max,
        max_rows=max_rows,
        vocab_rows=vocab_rows,
        hidden=hidden,
    )


def lm_head_argmax(
    op: LmHeadArgmax,
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    vocab_offset: int,
    out: torch.Tensor,
    logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Each hidden row's greedy token over the vocabulary sharded across the
    group, from this rank's LM-head shard, in one launch.

    Args:
        op: The prepared operation.
        hidden: ``[M, hidden]`` BF16 rows with unit inner stride, ``M <=
            op.max_rows`` (the same rows on every rank).
        weight: Contiguous BF16 ``[op.vocab_rows, hidden]`` shard; row ``i``
            is token ``vocab_offset + i``.
        vocab_offset: This rank's first token id.
        out: int64 ``[M]``: the token ids, the same on every rank.
        logits: Optional BF16 ``[M, op.vocab_rows]`` (unit inner stride):
            this rank's logits, for a caller that also needs them.

    Returns:
        ``out``.
    """
    rows = hidden.shape[0]
    if not 1 <= rows <= op.max_rows:
        raise ValueError(
            f"the LM head argmax takes 1 to {op.max_rows} rows, got {rows}"
        )
    if tuple(weight.shape) != (op.vocab_rows, op.hidden):
        raise ValueError(f"the shard is [{op.vocab_rows}, {op.hidden}]")
    return op.kernel(
        hidden,
        weight,
        vocab_offset=vocab_offset,
        workspace=op.workspace,
        word_max=op.word_max,
        out=out,
        logits=logits,
    )


# Register the backends (side-effect imports).
import tokenspeed_kernel.ops.sampling.gluon  # noqa: E402,F401
