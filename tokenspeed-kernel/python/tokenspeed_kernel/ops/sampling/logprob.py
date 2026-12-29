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

"""Selected-token log-probabilities in the trainer's vocab-parallel order.

Megatron's vocab-parallel cross-entropy computes, per row: the max over the
local vocab shard and a MAX all-reduce; ``shard -= max``; the target logit
gathered from the owning shard (zero elsewhere) and a SUM all-reduce; the
denominator as ``sum(exp)`` over explicitly selected vocab blocks whose partials
are folded in fp32 in block (rank) order; ``nll = log(sum_exp) - target``.
``blockwise_logprobs`` reproduces that order on the full vocabulary one
rank already holds, which is bit-identical to the collective form: the max
is exact, adding the other shards' exact zeros cannot move the target, and
the all-gathered block partials fold in the same order. The one solution-
specific piece is the in-block ``sum(exp)``, the registered
``sampling.block_sumexp`` leaf.

The leaf contract (``register_kernel("sampling", "block_sumexp", ...)``):

* signature ``format_signatures("shifted", "dense", {torch.float32})`` and
  the ``batch_invariant`` feature, which the op REQUIRES — a leaf's tree must
  depend on the block width only, never on the row count;
* call ``leaf(shifted, *, block_size)`` with ``shifted`` fp32 ``[rows,
  vocab]`` already shifted by the row max (``vocab`` a multiple of
  ``block_size``), returning fp32 ``[rows, vocab // block_size]`` where
  column ``j`` is ``sum(exp(shifted[:, j * block_size:(j + 1) *
  block_size]))`` reduced in the leaf's own fixed order;
* the op folds the columns left to right in fp32 (``((p0 + p1) + p2) ...``),
  matching a rank-ordered reduction when the selected block width equals
  the trainer's shard width. Pairing narrower shards before that fold is a
  different FP32 tree and does not promise cross-topology agreement.

A leaf may also declare ``row_max`` and a ``logits`` / ``row_max`` signature.
Then it accepts raw logits and keyword ``row_max`` (FP32 [rows]), widens each
logit to FP32 and subtracts that maximum before the same exp/reduction tree.
Raw logits may be non-contiguous; the leaf must honor their strides.
Omitting ``row_max`` retains the shifted-input contract. This capability is
checked only on the already selected leaf, so overrides keep their tree.

The portable ``torch`` leaf registers at ``Priority.PORTABLE``; a vendor leaf
with the trainer's in-block order (the fixed-order operator kit's
``sumexp`` over 32768-wide blocks) registers the same op above it, so
normal selection prefers it wherever it is installed, and ``solution=`` /
``override=`` pin one explicitly.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.sampling.full_vocab import _helper
from tokenspeed_kernel.profiling import ShapeCapture, kernel_scope
from tokenspeed_kernel.registry import KernelRegistry
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = ["blockwise_logprobs"]

_BATCH_INVARIANT = frozenset({"batch_invariant"})


def blockwise_logprobs(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    vocab_block: int,
    form: str,
    solution: str | None = None,
    override: str | None = None,
    prediction_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return selected-token logprobs with fixed-width blockwise reduction.

    Args:
        logits: ``[rows, vocab]`` logits of the whole vocabulary (any float
            dtype; computed in fp32). ``vocab`` must be a multiple of
            ``vocab_block``.
        target_ids: Integer token ids, one per output.
        prediction_rows: Optional packed row index for each target id. Reductions
            stay on compact logits. Only scalar results are gathered.
        vocab_block: Width of the fixed ``sum(exp)`` blocks (the trainer uses
            32768); the fold across blocks is a fp32 left fold in block order.
        form: "negative-cross-entropy" for -(log(sum_exp) - target), or
            "direct" for target - log(sum_exp); selects the zero sign.
        solution: Optional kernel solution for the block ``sum(exp)`` leaf;
            only leaves declaring the ``batch_invariant`` feature are eligible.
            None takes the highest-priority eligible leaf (a vendor leaf
            registered above the portable one wins).
        override: Optional exact kernel-name or solution override.

    Returns:
        One fp32 log-probability per id in the selected form, with
        ``target = logits[row, id] - max`` and ``sum_exp`` the fp32 left fold
        of the leaf's ``[rows, vocab // vocab_block]`` block partials.
    """
    if form not in ("negative-cross-entropy", "direct"):
        raise ValueError(f"Unknown blockwise logprob form: {form!r}")
    if logits.ndim != 2:
        raise ValueError(f"logits must be [rows, vocab], got {tuple(logits.shape)}")
    rows, vocab = logits.shape
    outputs = rows
    if prediction_rows is not None:
        if prediction_rows.ndim != 1 or prediction_rows.dtype != torch.int64:
            raise ValueError("prediction_rows must be an int64 vector")
        outputs = prediction_rows.numel()
    if target_ids.shape != (outputs,):
        raise ValueError(
            f"target_ids must have shape {(outputs,)}, got {tuple(target_ids.shape)}"
        )
    if target_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"target_ids must be int32 or int64, got {target_ids.dtype}")
    if vocab_block <= 0 or vocab % vocab_block:
        raise ValueError(
            f"vocab {vocab} must be a positive multiple of vocab_block {vocab_block}"
        )
    kernel = select_kernel(
        "sampling",
        "block_sumexp",
        format_signature(shifted=dense_tensor_format(torch.float32)),
        features=_BATCH_INVARIANT,
        solution=solution,
        override=override,
    )
    # Half types widen exactly; promote during subtraction without a full copy.
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        logits = logits.float()
    spec = KernelRegistry.get().get_by_name(kernel.name)
    raw_signature = format_signature(
        logits=dense_tensor_format(logits.dtype),
        row_max=dense_tensor_format(torch.float32),
    )
    fuse_shift = (
        spec is not None
        and "row_max" in spec.features
        and spec.supports_format_signature(raw_signature)
    )
    ids = target_ids.to(torch.int64)
    if (
        prediction_rows is not None
        and not fuse_shift
        and logits.is_cuda
        and torch.version.hip is None
        and logits.is_contiguous()
        and 0 < rows <= 96
        and 0 < vocab <= 262144
        and vocab % 4096 == 0
    ):
        from tokenspeed_kernel.ops.sampling.triton.logprobs import packed_shift

        shifted = packed_shift(logits)
    else:
        row_max = logits.max(dim=-1).values.float()
        if not fuse_shift:
            shifted = logits - row_max.unsqueeze(-1)
    values = logits if fuse_shift else shifted
    if prediction_rows is None:
        target = values.gather(1, ids[:, None]).squeeze(-1)
    else:
        target = values[prediction_rows, ids]
    if fuse_shift:
        maxima = (
            row_max
            if prediction_rows is None
            else row_max.index_select(0, prediction_rows)
        )
        target = target.float() - maxima
    shape_params = {"rows": rows, "vocab": vocab, "vocab_block": vocab_block}
    ShapeCapture.get().record(
        "sampling", "block_sumexp", kernel.name, torch.float32, shape_params
    )
    with kernel_scope(
        "sampling",
        "block_sumexp",
        torch.float32,
        kernel_name=kernel.name,
        **shape_params,
    ):
        if fuse_shift:
            partials = kernel(logits, block_size=vocab_block, row_max=row_max)
        else:
            partials = kernel(shifted, block_size=vocab_block)
    # Megatron's cross-shard reduction: a fp32 left fold in block order.
    sum_exp = _helper("full_vocab_sum", partials)(partials)
    if prediction_rows is not None:
        sum_exp = sum_exp.index_select(0, prediction_rows)
    normalizer = torch.log(sum_exp)
    if form == "direct":
        return target - normalizer
    return -(normalizer - target)
