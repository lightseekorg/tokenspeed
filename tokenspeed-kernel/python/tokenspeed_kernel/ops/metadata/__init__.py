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

"""Generic CUDA-graph replay metadata prep (the "prep tape")."""

import functools
from collections.abc import Sequence
from typing import NamedTuple

import torch
from tokenspeed_kernel.ops.metadata.accepted_frontier import advance_accepted_frontier
from tokenspeed_kernel.ops.metadata.accepted_rows import gather_last_accepted_rows
from tokenspeed_kernel.ops.metadata.admission import (
    DraftHandoff,
    DraftProposals,
    SparseDraftRows,
    invalid_draft_rows,
    torch_prepare_draft_handoff,
)
from tokenspeed_kernel.ops.metadata.block_lengths import broadcast_block_lengths
from tokenspeed_kernel.ops.metadata.block_table_rows import (
    BLOCK_TABLE_ROW_FIELDS,
    expand_block_table_rows,
    uses_compact_block_table_upload,
)
from tokenspeed_kernel.ops.metadata.draft_chain import advance_draft_chain_step
from tokenspeed_kernel.ops.metadata.drafted_rows import commit_drafted_rows
from tokenspeed_kernel.ops.metadata.k_row_lengths import (
    expand_k_row_lengths,
    expand_k_row_requests,
)
from tokenspeed_kernel.ops.metadata.point_window import publish_point_window
from tokenspeed_kernel.ops.metadata.prep_tape import PrepTape, Reg
from tokenspeed_kernel.ops.metadata.stop_conditions import (
    REQUEST_ENDED,
    apply_stop_conditions,
)
from tokenspeed_kernel.ops.metadata.window_slots import causal_window_slots
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.registry import KernelRegistry
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import (
    FormatSignature,
    dense_format_signature,
    dense_tensor_format,
    format_signature,
)

__all__ = [
    "BLOCK_TABLE_ROW_FIELDS",
    "reset_request_rows",
    "bind_stop_rows",
    "DraftHandoff",
    "DraftProposals",
    "SparseDraftRows",
    "invalid_draft_rows",
    "prepare_draft_handoff",
    "fuses_admission_rows",
    "prefill_input_rows",
    "stages_packed_prefill_inputs",
    "uses_packed_prefill_metadata",
    "PrefillAdmission",
    "PrefillTokenIds",
    "PrepTape",
    "REQUEST_ENDED",
    "Reg",
    "advance_accepted_frontier",
    "advance_draft_chain_step",
    "publish_point_window",
    "apply_stop_conditions",
    "broadcast_block_lengths",
    "causal_window_slots",
    "commit_drafted_rows",
    "expand_block_table_rows",
    "uses_compact_block_table_upload",
    "expand_k_row_lengths",
    "expand_k_row_requests",
    "gather_last_accepted_rows",
]


def uses_packed_prefill_metadata(device):
    """Whether the device consumes compact host descriptors for prefill setup."""
    return torch.device(device).type == "npu" and current_platform().is_ascend_950


_RESET_SIGNATURE = format_signature(rows=dense_tensor_format(torch.int64))
_BIND_SIGNATURE = format_signature(token_ids=dense_tensor_format(torch.int32))
_STAGE_SIGNATURE = format_signature(positions=dense_tensor_format(torch.int64))


@functools.cache
def _offers(device_type: str, mode: str, signature: FormatSignature) -> bool:
    """Whether the registry offers ``metadata / mode`` for ``device_type`` tensors."""
    if device_type not in ("cuda", "npu"):
        return False
    platform = current_platform()
    return device_type == ("npu" if platform.is_npu else "cuda") and bool(
        KernelRegistry.get().get_for_operator(
            "metadata",
            mode,
            platform=platform,
            format_signature=signature,
        )
    )


def fuses_admission_rows(device: torch.device | str) -> bool:
    """Whether the device resets admitted slots and binds their stop rows in
    one upload and one launch each (``reset_request_rows``, ``bind_stop_rows``)."""
    device_type = torch.device(device).type
    return _offers(device_type, "reset_request_rows", _RESET_SIGNATURE) and _offers(
        device_type, "bind_stop_rows", _BIND_SIGNATURE
    )


def stages_packed_prefill_inputs(device: torch.device | str) -> bool:
    """Whether the device stages an extend or mixed batch's inputs, slot resets
    and stop rows from one packed descriptor in one launch (``prefill_input_rows``)."""
    return fuses_admission_rows(device) and _offers(
        torch.device(device).type, "prefill_input_rows", _STAGE_SIGNATURE
    )


def reset_request_rows(rows, lengths, valid, ready, stopped, tail, seed):
    """Reset admitted slots in place, including their optional Engram history.

    Rows and lengths are contiguous scheduler vectors with one entry per slot.
    The state vectors and optional row-major tail belong to the request pool.
    """
    kernel = select_kernel(
        "metadata",
        "reset_request_rows",
        format_signature(rows=dense_tensor_format(rows.dtype)),
    )
    return kernel(rows, lengths, valid, ready, stopped, tail, seed)


def bind_stop_rows(slots, criteria, token_ids, token_limits):
    """Upload changed slot IDs, limits and stop IDs together, returning live slot IDs.

    Token limits and stop IDs must fit signed int32. The output stop table sets
    every unused column to -1 so a slot can be rebound to a shorter stop list.
    """
    kernel = select_kernel(
        "metadata",
        "bind_stop_rows",
        format_signature(token_ids=dense_tensor_format(token_ids.dtype)),
    )
    return kernel(slots, criteria, token_ids, token_limits)


def prepare_draft_handoff(
    window: torch.Tensor,
    samples: torch.Tensor,
    proposals: DraftProposals,
    ready: torch.Tensor,
    stopped: torch.Tensor,
    *,
    vocab: int,
    start: int,
) -> DraftHandoff:
    """Bind one implementation for explicit chain handoffs at startup.

    Args:
        window: Integer [pool, width] anchors and candidates, updated in place.
        samples: Recorded int32 [pool, width - 1] draws, consumed in place.
        proposals: Dense probabilities indexed by slot, step and local token,
            sparse chain rows, a verifier's mass lookup, or None for point proposals.
        ready: Per-slot readiness bits, cleared for explicit rows.
        stopped: Per-slot stop bits suppressing errors for ended requests.
        vocab: Global vocabulary size.
        start: First token ID owned by the local probability shard.

    Returns:
        A callable taking distinct int32 or int64 slots and their host anchors.
        It returns one failure bit per row. An anchor of -1 leaves the local
        slot alone and returns False.
        The bound tensors may be updated in place throughout serving.
    """
    pool, width = window.shape
    if (
        samples.shape != (pool, width - 1)
        or ready.shape != (pool,)
        or stopped.shape != (pool,)
    ):
        raise ValueError(
            "Draft state and proposal window must use the same pool and width"
        )
    tables = [samples, ready, stopped]
    probs = proposals.probs if isinstance(proposals, SparseDraftRows) else proposals
    if isinstance(probs, torch.Tensor):
        rows, steps, columns = probs.shape
        if rows != pool or steps < width - 1 or columns < 1:
            raise ValueError("Draft probabilities must cover every slot and step")
        if isinstance(proposals, SparseDraftRows):
            if (
                proposals.ids.shape != probs.shape
                or proposals.slot.shape != window.shape
                or proposals.pos.shape != window.shape
            ):
                raise ValueError(
                    "Sparse draft indices must match their probability and window tables"
                )
            tables.extend(proposals)
        else:
            if not 0 <= start < start + columns <= vocab:
                raise ValueError("Draft probability shard lies outside the vocabulary")
            tables.append(probs)
    if any(t.device != window.device for t in tables):
        raise ValueError("Draft handoff tensors must share a device")

    # Host tensors work without probing for an accelerator. A verifier-owned
    # mass lookup needs the tensor implementation even on a GPU.
    if window.device.type == "cpu":
        prepare = torch_prepare_draft_handoff
    else:
        prepare = select_kernel(
            "metadata",
            "prepare_draft_handoff",
            dense_format_signature(("window",), (window.dtype,)),
            solution="torch" if callable(proposals) else None,
        )
    return prepare(window, samples, proposals, ready, stopped, vocab, start)


class PrefillAdmission(NamedTuple):
    """Request state to rebind with the packed extend on the execution stream."""

    stops: Sequence[tuple[int, int, Sequence[int]]]
    ready: torch.Tensor
    stopped: torch.Tensor
    tail: torch.Tensor | None
    seed: torch.Tensor | None
    stop_ids: torch.Tensor
    limits: torch.Tensor


class PrefillTokenIds(NamedTuple):
    """Host int32 prompt and shifted IDs and their distinct device destinations."""

    prompt: Sequence[int]
    shifted: Sequence[int]
    out: torch.Tensor
    shifted_out: torch.Tensor


def prefill_input_rows(
    counts,
    request_slots,
    execution_slots,
    fresh_slots,
    prefixes,
    prompts,
    row_slots,
    lengths,
    valid,
    prefix_out,
    extends_out,
    prompt_out,
    last_rows,
    positions,
    seqs,
    ids,
    mrope,
    writable,
    tokens,
    pad_slot,
    execution_pad,
    *,
    admission: PrefillAdmission | None = None,
    token_ids: PrefillTokenIds | None = None,
):
    """Stage a packed extend/mixed batch and refresh all active and padding rows.

    Host sequences describe the scheduler's request order. Prefixes and prompts
    cover the leading extends. Trailing decode rows read their committed length.
    The fresh execution-slot prefix is densely packed. All other destination
    input buffers keep their addresses. Optional last_rows receives each request's
    final packed token index for logits selection. Active IDs and MRoPE stay intact.
    """
    kernel = select_kernel(
        "metadata",
        "prefill_input_rows",
        format_signature(positions=dense_tensor_format(positions.dtype)),
    )
    return kernel(
        counts,
        request_slots,
        execution_slots,
        fresh_slots,
        prefixes,
        prompts,
        row_slots,
        lengths,
        valid,
        prefix_out,
        extends_out,
        prompt_out,
        last_rows,
        positions,
        seqs,
        ids,
        mrope,
        writable,
        tokens,
        pad_slot,
        execution_pad,
        admission=admission,
        token_ids=token_ids,
    )
