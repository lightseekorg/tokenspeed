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

"""DCP attention collectives; all probability arithmetic uses natural-log LSE."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.attention.mla import mla_project_value
from tokenspeed_kernel.ops.attention.mla._triton.dcp import (
    combine_dcp_attention_partials,
    dcp_apply_sink,
    dcp_weight_for_reduce_scatter,
    dispatch_dcp_attention_partials,
)
from tokenspeed_kernel.ops.attention.mla.cute_dsl import (
    DcpValueTail,
    create_dcp_value_tail,
)
from tokenspeed_kernel.ops.attention.mla.gluon import create_gluon_dcp_value_tail
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.distributed.comm_ops import (
    acquire_exchange_input,
    all_gather,
    all_gather_single,
    all_reduce,
    all_to_all_single,
    prepare_small_exchange,
    reduce_scatter,
    try_combine_records,
)
from tokenspeed.runtime.distributed.process_group_manager import process_group_manager
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.dcp_value import (
        GluonDcpValueTail,
    )

# Largest per-rank payload of a KVP group's one-hop exchange: the decode
# exchanges up to 64 rows (eight requests of eight tokens) fit; larger ones,
# and prefill's, keep the generic collectives, which win from about this size.
DECODE_EXCHANGE_CAP_BYTES = 1 << 20
# Upper bound when sizing the float-word gather workspace dynamically from
# decode_rows * float_row_bytes: covers high-concurrency KVP=8 decode (e.g.
# bs=128, width=6..8 with FP8 KV) while bounding symmetric memory to 256 MiB
# per rank at KVP=8 (2 * 8 * 16 MiB) and deferring larger gathers to NCCL.
DECODE_FLOAT_EXCHANGE_MAX_BYTES = 16 << 20


def decode_float_exchange_cap_bytes(decode_rows: int, *, float_row_bytes: int) -> int:
    """Compute per-rank float-word gather capacity for a KVP decode exchange.

    Args:
        decode_rows: Most rows of one decode forward.
        float_row_bytes: Per-rank float-word bytes gathered per decode row
            (owned top-k scores plus any query rider).

    Returns:
        A 16-byte-aligned capacity in ``[16, DECODE_FLOAT_EXCHANGE_MAX_BYTES]``.
    """
    if decode_rows <= 0 or float_row_bytes <= 0:
        raise ValueError(
            "decode float exchange sizing requires positive decode_rows and "
            f"float_row_bytes, got {decode_rows} and {float_row_bytes}"
        )
    needed = (decode_rows * float_row_bytes + 15) // 16 * 16
    return min(needed, DECODE_FLOAT_EXCHANGE_MAX_BYTES)


# Each KVP group's fused decode value tail, when prepared: NVIDIA's merges
# then projects; gfx950's (GluonDcpValueTail) projects every source first,
# through the group's weight (ValueProjection.group_weight).
_VALUE_TAILS: dict[tuple[int, ...], DcpValueTail | GluonDcpValueTail] = {}


@dataclass(frozen=True)
class ValueProjection:
    """An MLA decode's value projection, which a KVP combine may apply as it merges.

    ``out = (latent @ weight) * sigmoid(gate)`` per local head, as
    ``mla_project_value`` computes it. With ``fp8_out`` and ``fp8_scales_out``
    (given together; see ``dsa_decode_projected_value``) the projected BF16
    rows are also quantized per 128-column group for an FP8 block-scale GEMM:
    E4M3 codes of ``out``'s shape and FP32 scales ``[rows, out_cols / 128]``,
    as the token-group quantizer's reciprocal form computes them.
    """

    weight: torch.Tensor
    gate: torch.Tensor | None
    out: torch.Tensor
    # Every KVP rank's heads, rank-major, as ``[ranks * heads, 128, 512]``
    # (``gather_group_value_weight``), for a tail that projects before it
    # merges; None takes the merge-first path.
    group_weight: torch.Tensor | None
    fp8_out: torch.Tensor | None = None
    fp8_scales_out: torch.Tensor | None = None


def prepare_decode_exchange(
    group: tuple[int, ...],
    timeout_s: float,
    *,
    value_heads: int | None,
    decode_rows: int,
    float_words: bool,
    float_row_bytes: int | None,
) -> bool:
    """Collectively prepare the KVP group's one-hop exchange of small payloads.

    Every rank of ``group`` calls this once at the same program point, before
    graph capture and before the KV cache is sized. The decode's query, index
    and partial exchanges then take it whenever their payload fits; nothing
    else changes, and every byte arrives as the generic collective delivers it.
    With ``value_heads`` it also prepares the fused decode value tail
    (:func:`combine_project_attention_partials`), and with ``float_words`` the
    float-word gather of an owned decode top-k (:func:`select_owned_dsa_topk`).

    Args:
        group: Global ranks of the KVP group.
        timeout_s: The process group's timeout; in-kernel waits end before it.
        value_heads: Local query heads of an MLA model whose decode projects
            512-wide latents to 128-wide values, or None.
        decode_rows: Most rows of one decode forward.
        float_words: Whether a decode gathers float words; without, no float
            workspace is allocated.
        float_row_bytes: Per-rank float-word bytes gathered per decode row
            when ``float_words=True`` (sizes the float workspace to
            ``decode_rows * float_row_bytes`` up to
            ``DECODE_FLOAT_EXCHANGE_MAX_BYTES``), or None when
            ``float_words=False``.

    Returns:
        Whether the group exchanges through it.
    """
    if float_words and float_row_bytes is None:
        raise ValueError("float_words=True requires float_row_bytes")
    if not float_words and float_row_bytes is not None:
        raise ValueError("float_row_bytes requires float_words=True")
    timeout_ns = int((timeout_s - 30 if timeout_s >= 90 else timeout_s / 2) * 1e9)
    if value_heads is not None and group not in _VALUE_TAILS:
        # Not through the kernel registry: a tail is a collective object built
        # once per group with its own workspace, and each platform has one.
        if current_platform().is_cdna4:
            saver = TorchMemorySaverAdapter.create(
                enable=global_server_args_dict["enable_memory_saver"],
                device=global_server_args_dict["device"],
            )
            with saver.named_region("runtime_states"):
                tail = create_gluon_dcp_value_tail(
                    process_group_manager.get_process_group("gloo", group),
                    torch.device("cuda", torch.cuda.current_device()),
                    heads=value_heads,
                    rows=decode_rows,
                    eligible=True,
                )
        else:
            tail = create_dcp_value_tail(
                process_group_manager.get_process_group("gloo", group),
                torch.device("cuda", torch.cuda.current_device()),
                heads=value_heads,
                rows=decode_rows,
                timeout_ns=timeout_ns,
                eligible=True,
            )
        if tail is not None:
            _VALUE_TAILS[group] = tail
    float_cap = (
        decode_float_exchange_cap_bytes(decode_rows, float_row_bytes=float_row_bytes)
        if float_row_bytes is not None
        else 0
    )
    prepared = prepare_small_exchange(
        group, DECODE_EXCHANGE_CAP_BYTES, float_cap, timeout_ns
    )
    if torch.distributed.get_rank() == group[0]:
        float_info = f" and {float_cap >> 10} KiB float words" if float_cap else ""
        logger.info(
            f"KVP group {group} exchanges up to {DECODE_EXCHANGE_CAP_BYTES >> 10} KiB"
            f"{float_info} per rank "
            f"{'in one hop' if prepared else 'through its collectives'}"
        )
    return prepared


def takes_group_value_weight(group: tuple[int, ...]) -> bool:
    """Whether the KVP group's prepared value tail projects every source
    before the merge, through ``gather_group_value_weight``'s weight."""
    tail = _VALUE_TAILS.get(group)
    return tail is not None and not isinstance(tail, DcpValueTail)


def gather_group_value_weight(
    weight: torch.Tensor, group: tuple[int, ...], out: torch.Tensor | None
) -> torch.Tensor:
    """Gather every KVP rank's value-projection heads in rank-major order.

    Every rank in ``group`` calls this collective with the same local shape
    and call order. A weight update supplies the previous result as ``out``
    so captured graphs keep reading the same allocation.

    Args:
        weight: This rank's ``[heads, 512, 128]`` ``w_vc`` tensor in any
            layout.
        group: Global ranks of the KVP group, including the caller.
        out: Optional contiguous ``[len(group) * heads, 128, 512]`` result to
            refresh in place. None allocates it in the runtime-states region.

    Returns:
        ``out`` (or the new allocation), containing every rank's heads as
        contiguous ``[len(group) * heads, 128, 512]``.
    """
    local = weight.transpose(1, 2).contiguous()
    if out is None:
        saver = TorchMemorySaverAdapter.create(
            enable=global_server_args_dict["enable_memory_saver"],
            device=global_server_args_dict["device"],
        )
        with saver.named_region("runtime_states"):
            out = torch.empty(
                (len(group) * local.shape[0], *local.shape[1:]),
                dtype=local.dtype,
                device=local.device,
            )
    all_gather_single(out.view(-1), local.view(-1), group)
    return out


def _query_payload(query: torch.Tensor) -> torch.Tensor:
    """``[tokens, heads, dim]`` as contiguous ``[tokens, heads * dim]`` rows.

    NCCL wrappers need not expose FP8 dtypes for a byte-preserving gather, so
    FP8 is reinterpreted as bytes rather than cast: quantized values must
    retain their bits.
    """
    tokens, heads, dim = query.shape
    payload = query.reshape(tokens, heads * dim).contiguous()
    if query.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        payload = payload.view(torch.uint8)
    return payload


def gather_query_heads(query: torch.Tensor, group: tuple[int, ...]) -> torch.Tensor:
    """Gather only actual TP query heads after QNorm/RoPE; padding stays local."""
    if len(group) == 1:
        return query
    tokens, heads, dim = query.shape
    # The 2-D inner-dimension collective uses the existing low-latency
    # backend where supported, with its topology/dtype/NCCL fallbacks. Its
    # symmetric buffer is sized for the prefill token budget although decode
    # only ever gathers max_decode_bs * spec_tokens rows; a per-collective
    # capacity needs the symmetric buffers managed in one place first.
    gathered = all_gather(_query_payload(query), group, dim=-1).view(query.dtype)
    return gathered.reshape(tokens, heads * len(group), dim)


def gather_query_heads_lent(
    query: torch.Tensor, group: tuple[int, ...]
) -> torch.Tensor:
    """:func:`gather_query_heads` through the group's exchange input.

    The rows are copied into ``acquire_exchange_input``'s storage, gathered
    rank-major (pulled in place where the backend lends its buffer) and laid
    out token-major in 8-byte words: the same bytes at the same places.
    Only for callers whose ``query`` does not live in that storage.
    """
    if len(group) == 1:
        return query
    tokens, heads, dim = query.shape
    payload = _query_payload(query)
    send = acquire_exchange_input(payload.nbytes, query, group)
    send = send.view(payload.dtype).view(payload.shape)
    send.copy_(payload)
    gathered = payload.new_empty((len(group) * tokens, payload.shape[1]))
    all_gather_single(gathered, send, group)
    rows = gathered.view(torch.uint8).view(len(group), tokens, -1)
    if rows.shape[-1] % 8 == 0:
        # Copy whole 8-byte words: a strided byte copy of an FP8 query is far slower.
        rows = rows.view(torch.int64)
    token_major = rows.transpose(0, 1).contiguous().view(torch.uint8)
    return token_major.view(query.dtype).view(tokens, heads * len(group), dim)


def gather_query_heads_rank_major(
    query: torch.Tensor, group: tuple[int, ...]
) -> torch.Tensor:
    """Gather the group's TP query heads rank-major, as the collective lands them.

    :func:`gather_query_heads` returns gathered head ``r * heads + h`` of a
    token at ``[token, r * heads + h]``, which costs a relayout copy of the
    gathered rows; here it stays at ``[r, token, h]``, for a core that reads
    that layout (``dsa_prefill_dcp_records``).

    Args:
        query: This rank's ``[tokens, heads, dim]`` TP heads.
        group: The KVP subgroup gathering them; every rank holds the same
            tokens.

    Returns:
        ``[len(group), tokens, heads, dim]`` in ``query``'s dtype, a view of
        the gathered buffer (no copy).
    """
    tokens, heads, dim = query.shape
    if len(group) == 1:
        return query.unsqueeze(0)
    payload = _query_payload(query)
    gathered = payload.new_empty((len(group) * tokens, heads * dim))
    all_gather_single(gathered, payload, group)
    return gathered.view(query.dtype).view(len(group), tokens, heads, dim)


def gather_query_heads_padded(
    query: torch.Tensor, group: tuple[int, ...], padded_heads: int
) -> torch.Tensor:
    """Gather the group's TP query heads token-major into a zero-padded query.

    A core that runs only some head counts (trtllm-gen sparse MLA: 64 or 128)
    pads :func:`gather_query_heads`' result with a second copy of every row;
    here the rank-major gather lands in the leading heads with one copy and
    only the padding heads are zeroed.

    Args:
        query: This rank's ``[tokens, heads, dim]`` TP heads.
        group: The KVP subgroup gathering them; every rank holds the same
            tokens.
        padded_heads: The core's head count, at least the gathered heads.

    Returns:
        ``[tokens, padded_heads, dim]`` in ``query``'s dtype: gathered head
        ``r * heads + h`` at ``[token, r * heads + h]`` as
        :func:`gather_query_heads` places it, zeros after.
    """
    return token_major_query_heads(
        gather_query_heads_rank_major(query, group), padded_heads
    )


def token_major_query_heads(gathered: torch.Tensor, padded_heads: int) -> torch.Tensor:
    """Lay a rank-major query gather out token-major, zero-padded.

    Args:
        gathered: Every rank's ``[ranks, tokens, heads, dim]`` TP heads, as
            :func:`gather_query_heads_rank_major` lands them.
        padded_heads: The core's head count, at least the gathered heads.

    Returns:
        ``[tokens, padded_heads, dim]`` in ``gathered``'s dtype: head ``h`` of
        rank ``r`` at ``[token, r * heads + h]`` as :func:`gather_query_heads`
        places it, zeros after; one copy, and a fill only past the heads.
    """
    ranks, tokens, heads, dim = gathered.shape
    if padded_heads < ranks * heads:
        raise ValueError("padded query heads must hold every gathered head")
    padded = gathered.new_empty((tokens, padded_heads, dim))
    rows = padded.view(torch.uint8).view(tokens, -1)
    src = gathered.view(torch.uint8).view(ranks, tokens, -1)
    width = src.shape[-1]
    if width % 8 == 0 and rows.shape[-1] % 8 == 0:
        # Copy whole 8-byte words: a strided byte copy of an FP8 query is far slower.
        rows, src, width = rows.view(torch.int64), src.view(torch.int64), width // 8
    if padded_heads > ranks * heads:
        rows[:, ranks * width :].zero_()
    rows[:, : ranks * width].view(tokens, ranks, width).copy_(src.transpose(0, 1))
    return padded


def combine_attention_records(
    records: torch.Tensor,
    *,
    group: tuple[int, ...],
    head_dim: int,
    partial_dtype: torch.dtype,
    output_dtype: torch.dtype,
    sink: torch.Tensor | None,
) -> torch.Tensor:
    """Send packed partial records to their head owners and combine them there.

    The head-sharded exchange of :func:`combine_attention_partials`, from
    records already packed (``dispatch_dcp_attention_partials``, or a core
    writing that layout, ``dsa_prefill_dcp_records``).

    Args:
        records: Contiguous int32 ``[len(group), tokens, local_heads, words + 1]``:
            row ``r`` goes to group rank ``r``.
        group: The KVP subgroup exchanging them.
        head_dim: Unpadded partial head dimension.
        partial_dtype: The dtype the records pack (FP16, BF16 or FP32).
        output_dtype: Desired output dtype; weighting and summation use FP32.
        sink: Required keyword: TP-local sink logits, or explicitly None.

    Returns:
        Contiguous ``[tokens, local_heads, head_dim]`` of this rank's heads.
    """
    if sink is None:
        combined = try_combine_records(
            records,
            group,
            head_dim=head_dim,
            partial_dtype=partial_dtype,
            output_dtype=output_dtype,
        )
        if combined is not None:
            return combined
    received = torch.empty_like(records)
    all_to_all_single(received.flatten(), records.flatten(), group)
    return combine_dcp_attention_partials(
        received,
        head_dim=head_dim,
        partial_dtype=partial_dtype,
        output_dtype=output_dtype,
        sink=sink,
    )


def _lent_records(
    partials: torch.Tensor, degree: int, group: tuple[int, ...]
) -> torch.Tensor:
    """Storage for ``dispatch_dcp_attention_partials``' records of
    ``partials``, borrowed from the group's exchange input."""
    tokens, heads, dim = partials.shape
    shape = (
        degree,
        tokens,
        heads // degree,
        -(-dim * partials.element_size() // 4) + 1,
    )
    nbytes = shape[0] * shape[1] * shape[2] * shape[3] * 4
    lent = acquire_exchange_input(nbytes, partials, group)
    return lent.view(torch.int32).view(shape)


def combine_attention_partials(
    local_output: torch.Tensor,
    local_lse: torch.Tensor,
    *,
    group: tuple[int, ...],
    rank: int,
    sink: torch.Tensor | None,
    keep_all_heads: bool,
    lend_records: bool = False,
) -> torch.Tensor:
    """Combine partials across context shards, returning the requested heads.

    Args:
        local_output: CUDA local context output [tokens, gathered_heads, head_dim].
        local_lse: Natural-log FP32 LSE [tokens, gathered_heads].
        group: The KVP subgroup (consecutive attention-TP ranks) whose
            partials are merged.
        rank: This process's position in group.
        sink: Required keyword: TP-local sink logits, or explicitly None for
            attention without a sink. There is no implicit sink policy.
        keep_all_heads: Required keyword. ``False`` is the head-sharded form:
            the query heads were gathered from every rank of the group and the
            original partials and LSE are sent to their head owner, which
            weights and sums them in FP32. ``True`` is the head-replicated form
            (a layer holding every head, as under query context parallelism): every
            rank attended all heads over its own pages and the weighted
            partials are all-reduced, so every rank returns every head; no
            sink yet. Both forms split heads by the group's degree, so
            ``heads % len(group) == 0`` holds
            for either.
        lend_records: Pack the head-sharded form's records into the group's
            exchange input (``acquire_exchange_input``), so a backend that
            pulls it in place exchanges and combines them in one step
            (``try_combine_records``). Only for callers whose inputs do not
            live in that storage and who start no other exchange in between.

    Returns:
        Original-dtype output [tokens, heads, head_dim] -- the TP-local heads,
        or every head with ``keep_all_heads`` -- with the sink applied once
        after combining every context shard.
    """
    degree = len(group)
    if not 0 <= rank < degree or local_output.shape[1] % degree:
        raise ValueError("DCP combine topology does not partition query heads")
    if local_lse.shape != local_output.shape[:-1]:
        raise ValueError("DCP combine output and LSE shapes disagree")
    if keep_all_heads and sink is not None:
        raise ValueError("the head-replicated DCP combine takes no sink")
    heads = local_output.shape[1] // degree
    if sink is not None and sink.numel() < heads:
        raise ValueError("DCP sink must cover the TP-local heads")
    tail = _VALUE_TAILS.get(group)
    if (
        not keep_all_heads
        and sink is None
        and isinstance(tail, DcpValueTail)
        and tail.serves_merge(local_output, local_lse)
    ):
        # The prepared value tail's mailboxes exchange and merge in one launch.
        return tail.merge(local_output, local_lse)
    if (
        not keep_all_heads
        and local_output.is_cuda
        and local_output.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and (sink is None or local_output.dtype != torch.float32)
    ):
        packed = dispatch_dcp_attention_partials(
            local_output,
            local_lse.float(),
            degree=degree,
            out=_lent_records(local_output, degree, group) if lend_records else None,
        )
        return combine_attention_records(
            packed,
            group=group,
            head_dim=local_output.shape[-1],
            partial_dtype=local_output.dtype,
            output_dtype=local_output.dtype,
            sink=sink,
        )
    # Gather FP32 bits as 16-bit rows so the shared backend can use its
    # low-latency inner gather. This is a view, never a BF16 conversion:
    # infinities and NaN payloads retain their bits. Other backends fall back.
    tokens, gathered_heads = local_lse.shape
    packed_lse = local_lse.float().contiguous().view(torch.bfloat16)
    gathered_lse = all_gather(packed_lse, group, dim=-1)
    gathered_lse = (
        gathered_lse.view(torch.float32)
        .reshape(tokens, degree, gathered_heads)
        .permute(1, 0, 2)
    )
    weighted, lse = dcp_weight_for_reduce_scatter(local_output, gathered_lse, rank)
    if keep_all_heads:
        # Every head's partial is weighted; the sum over owners is the full
        # attention of every head on every rank.
        return (
            all_reduce(weighted, group)
            .movedim(0, 1)
            .to(dtype=local_output.dtype, memory_format=torch.contiguous_format)
            .contiguous()
        )
    output = reduce_scatter(weighted, group).movedim(0, 1)
    if sink is None:
        # Request token-major storage during the cast to avoid copying twice.
        # Keep contiguous() for FP32, where to() can return the original view.
        return output.to(
            dtype=local_output.dtype, memory_format=torch.contiguous_format
        ).contiguous()
    return dcp_apply_sink(output, lse, sink, dtype=local_output.dtype)


def combine_project_attention_partials(
    local_output: torch.Tensor,
    local_lse: torch.Tensor,
    *,
    group: tuple[int, ...],
    rank: int,
    projection: ValueProjection,
) -> torch.Tensor:
    """Combine head-sharded partials without a sink, then apply ``projection``.

    The combine is :func:`combine_attention_partials`'s. A group with a
    prepared fused value tail runs both in one launch, bit for bit; otherwise
    the combine and ``mla_project_value`` run in turn.

    Args:
        local_output: This rank's partials of every gathered head,
            ``[tokens, ranks * heads, 512]``.
        local_lse: Their natural-log LSEs, ``[tokens, ranks * heads]``.
        group: Global ranks of the KVP group.
        rank: This rank's index in ``group``.
        projection: The value projection to apply, whose ``out`` receives it.

    Returns:
        ``projection.out``, holding this rank's heads combined and projected.
    """
    lse = local_lse.float()
    tail = _VALUE_TAILS.get(group)
    if isinstance(tail, DcpValueTail):
        if tail.serves(
            local_output, lse, projection.weight, projection.gate, projection.out
        ):
            return tail(
                local_output,
                lse,
                projection.weight,
                projection.gate,
                projection.out,
            )
    elif (
        tail is not None
        and projection.group_weight is not None
        and tail.serves_partials(
            local_output,
            lse,
            projection.group_weight,
            projection.gate,
            projection.out,
        )
    ):
        return tail.project_partials(
            local_output,
            lse,
            projection.group_weight,
            projection.gate,
            projection.out,
        )
    latent = combine_attention_partials(
        local_output,
        lse,
        group=group,
        rank=rank,
        sink=None,
        keep_all_heads=False,
    )
    return mla_project_value(
        latent.to(projection.out.dtype),
        projection.weight,
        gate=projection.gate,
        out=projection.out,
    )


def combine_project_attention_records(
    records: torch.Tensor,
    *,
    group: tuple[int, ...],
    head_dim: int,
    projection: ValueProjection,
) -> torch.Tensor:
    """:func:`combine_attention_records` of BF16 records without a sink, then
    ``projection``.

    A group whose prepared value tail projects before it merges serves the
    records in one launch (``GluonDcpValueTail.project_records``); otherwise
    the combine and ``mla_project_value`` run in turn.

    Args:
        records: Contiguous int32
            ``[len(group), tokens, local_heads, head_dim // 2 + 1]`` BF16
            partial records; row ``r`` is destined for group rank ``r``.
        group: Global ranks of the KVP group exchanging the records.
        head_dim: Unpacked latent width. The fused gfx950 tail requires 512.
        projection: Value projection receiving the result. Its rank-major
            ``group_weight`` enables the fused project-before-merge path when
            the prepared tail serves the other operands.

    Returns:
        ``projection.out``, holding this rank's heads combined and projected.
    """
    tail = _VALUE_TAILS.get(group)
    if (
        tail is not None
        and not isinstance(tail, DcpValueTail)
        and projection.group_weight is not None
        and head_dim == 512
        and tail.serves_records(
            records,
            projection.group_weight,
            projection.gate,
            projection.out,
        )
    ):
        return tail.project_records(
            records, projection.group_weight, projection.gate, projection.out
        )
    latent = combine_attention_records(
        records,
        group=group,
        head_dim=head_dim,
        partial_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        sink=None,
    )
    return mla_project_value(
        latent, projection.weight, gate=projection.gate, out=projection.out
    )
