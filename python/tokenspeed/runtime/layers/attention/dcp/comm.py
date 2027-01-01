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
from tokenspeed_kernel.ops.attention.dsa.cute_dsl import multicast_selection_supported
from tokenspeed_kernel.ops.attention.mla import mla_project_value, mla_project_value_fp8
from tokenspeed_kernel.ops.attention.mla._triton.dcp import (
    combine_dcp_attention_partials,
    dcp_apply_sink,
    dcp_weight_for_reduce_scatter,
    dispatch_dcp_attention_partials,
    token_major_rows,
)
from tokenspeed_kernel.ops.attention.mla.cute_dsl import (
    DcpValueTail,
    create_dcp_value_tail,
)
from tokenspeed_kernel.ops.attention.mla.gluon import (
    create_dcp_partials_merge,
    create_gluon_dcp_value_tail,
)
from tokenspeed_kernel.ops.communication.iris import fp8_group_quantize_into
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.distributed.comm_backend import get_global_backend
from tokenspeed.runtime.distributed.comm_ops import (
    acquire_exchange_input,
    all_gather,
    all_gather_single,
    all_reduce,
    all_to_all_single,
    lends_exchange_input,
    prepare_pull_exchange,
    prepare_small_exchange,
    reduce_scatter,
    reserve_pull_exchange,
    try_combine_records,
)
from tokenspeed.runtime.distributed.process_group_manager import process_group_manager
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.attention.mla.gluon import GluonDcpPartialsMerge
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.dcp_value import (
        GluonDcpValueTail,
    )

# Largest per-rank payload of a KVP group's one-hop exchange: the decode
# exchanges up to 64 rows (eight requests of eight tokens) fit; larger ones,
# and prefill's, keep the generic collectives, which win from about this size.
DECODE_EXCHANGE_CAP_BYTES = 1 << 20
# Largest per-rank gather of float words in one call: the owned decode top-k's
# scores and query rider at 64 requests of eight tokens.
DECODE_FLOAT_EXCHANGE_CAP_BYTES = 8 << 20

# Each KVP group's fused decode value tail, when prepared: it projects every
# source first, through the group's weight (ValueProjection.group_weight).
_VALUE_TAILS: dict[tuple[int, ...], DcpValueTail | GluonDcpValueTail] = {}
# Each KVP group's one-launch exchange and merge of head-sharded partials, when
# prepared, for a model whose values project after the merge. A collective
# object like the tails, so not in the kernel registry either.
_PARTIALS_MERGES: dict[tuple[int, ...], GluonDcpPartialsMerge] = {}


@dataclass(frozen=True)
class ValueProjection:
    """An MLA decode's value projection, which a KVP combine may apply as it merges.

    ``out = (latent @ weight) * sigmoid(gate)`` per local head, as
    ``mla_project_value`` computes it. With ``fp8_out`` and ``fp8_scales_out``
    (given together; see ``dsa_decode_projected_value``) the projected BF16
    rows are also quantized per 128-column group for an FP8 block-scale GEMM:
    E4M3 codes of ``out``'s shape and FP32 scales ``[rows, out_cols / 128]``,
    as the token-group quantizer's reciprocal form computes them. An ungated
    projection with them may write only them, leaving ``out`` unwritten, as
    the model's own quantizing value projection does (:func:`project_values`).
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


def quantize_projected_groups(projection: ValueProjection) -> None:
    """Fill ``projection``'s FP8 group outputs, when it carries them, from its
    projected ``out``: routes that project without a quantizing epilogue run
    the standalone reciprocal token-group quantizer, which those epilogues
    match bit for bit."""
    if projection.fp8_out is not None or projection.fp8_scales_out is not None:
        fp8_group_quantize_into(
            projection.out, projection.fp8_out, projection.fp8_scales_out
        )


def project_values(latent: torch.Tensor, projection: ValueProjection) -> torch.Tensor:
    """Apply ``projection`` to combined ``[tokens, heads, latent]`` values.

    An ungated projection with FP8 group outputs takes
    ``mla_project_value_fp8``, whose epilogue writes only those (``out`` is
    left unwritten); otherwise ``out`` receives the projection and the FP8
    outputs, when set, are quantized from it.

    Returns:
        ``projection.out``.
    """
    if projection.fp8_out is not None and projection.gate is None:
        mla_project_value_fp8(
            latent,
            projection.weight,
            codes_out=projection.fp8_out,
            scales_out=projection.fp8_scales_out,
            override=None,
            solution=None,
        )
        return projection.out
    out = mla_project_value(
        latent, projection.weight, gate=projection.gate, out=projection.out
    )
    quantize_projected_groups(projection)
    return out


def partials_merge_shape(
    attentions, kv_cache_dtype: torch.dtype
) -> tuple[int, int] | None:
    """:func:`prepare_decode_exchange`'s ``merge_shape`` for a KVP group.

    Args:
        attentions: The DSA attentions (``GlmDsaSparseAttentionMixin``) that
            decode over the group, with their weights loaded.
        kv_cache_dtype: The KV cache's dtype. Over an FP8 cache the attention
            core writes the exchange's records itself, so nothing is merged.

    Returns:
        ``(local heads, latent width)`` of the attentions whose partials merge
        before they project, or None if there are none or their shapes differ.
        Values of the value tail's width go to that tail instead.
    """
    if kv_cache_dtype != torch.bfloat16:
        return None
    shapes = set()
    for attention in attentions:
        weight = attention.owned_decode_value_weight()
        if weight is None or weight.shape[2] != DcpValueTail.value_dim:
            shapes.add((attention.num_local_heads, attention.kv_lora_rank))
    return shapes.pop() if len(shapes) == 1 else None


def prepare_decode_multicast(group: tuple[int, ...], attentions) -> None:
    """Vote on a score mailbox for target and draft after the ordinary exchange."""
    eligible = any(
        attention.owned_decode_topk
        and attention.index_query_mxfp4
        and attention.indexer is not None
        and multicast_selection_supported(
            index_heads=attention.indexer.index_n_heads,
            head_dim=attention.indexer.index_head_dim,
            topk=attention.index_topk,
            logits_dtype=attention.indexer_logits_dtype,
        )
        for attention in attentions
    )
    # A negative vote is still collective. FP8/FP32 layers keep float exchange.
    get_global_backend().prepare_multicast_selection(group, eligible=eligible)


def _runtime_states_region():
    """The memory saver's region for tensors that live as long as the runtime."""
    saver = TorchMemorySaverAdapter.create(
        enable=global_server_args_dict["enable_memory_saver"],
        device=global_server_args_dict["device"],
    )
    return saver.named_region("runtime_states")


def reserve_decode_exchange(group: tuple[int, ...], *, pull_bytes: int) -> None:
    """Reserve the KVP group's exchange of lent decode inputs
    (:func:`prepare_decode_exchange`'s ``pull_bytes``) before the backend's
    shared buffers exist; every rank of ``group`` calls it with the same size."""
    reserve_pull_exchange(group, pull_bytes)


def prepare_decode_exchange(
    group: tuple[int, ...],
    timeout_s: float,
    *,
    value_heads: int | None,
    merge_shape: tuple[int, int] | None,
    decode_rows: int,
    float_words: bool,
    pull_bytes: int,
    score_pull_bytes: int,
) -> bool:
    """Collectively prepare the KVP group's one-hop exchange of small payloads.

    Every rank of ``group`` calls this once at the same program point, before
    graph capture and before the KV cache is sized. The decode's query, index
    and partial exchanges then take it whenever their payload fits; nothing
    else changes, and every byte arrives as the generic collective delivers it.
    With ``value_heads`` it also prepares the fused decode value tail
    (:func:`combine_project_attention_partials`), and with ``float_words`` the
    float-word gather of an owned decode top-k (:func:`select_owned_dsa_topk`).

    A backend that instead pulls inputs it lends (``acquire_exchange_input``)
    gets an exchange of ``pull_bytes`` per rank, reserved beforehand with
    :func:`reserve_decode_exchange`: the decode's query gather, candidate
    gather and partial records then land in it and move in one hop
    (gfx950's Iris pull exchange).

    The one-hop exchange also lends ``score_pull_bytes`` per rank that peers
    read by address: an owned decode top-k scores its rows there, and its
    selection reads a rank's scores in full where that rank's best ones cannot
    vouch for the rest (``owned_scores``). Unlike the lent input, one buffer
    per group that the same call's gather takes and only exchanges read, these
    scores stay readable beside it, by an attention kernel.

    Args:
        group: Global ranks of the KVP group.
        timeout_s: The process group's timeout; in-kernel waits end before it.
        value_heads: Local query heads of an MLA model whose decode projects
            512-wide latents to 128-wide values, or None.
        merge_shape: Local query heads and latent width of a model whose
            decode partials merge before they project
            (:func:`combine_attention_partials`), or None. The merge takes one
            launch where the platform has a kernel for it.
        decode_rows: Most rows of one decode forward.
        float_words: Whether a decode gathers float words; without, no float
            workspace is allocated.
        pull_bytes: Largest per-rank input one of the decode's lent exchanges
            sends (``kvp_decode_exchange_bytes``), or 0 for none.
        score_pull_bytes: Bytes of one rank's candidate scores its peers read
            in place (``kvp_score_pull_bytes``), or 0 for none.

    Returns:
        Whether the group exchanges through it.
    """
    timeout_ns = int((timeout_s - 30 if timeout_s >= 90 else timeout_s / 2) * 1e9)
    if value_heads is not None and group not in _VALUE_TAILS:
        # Not through the kernel registry: a tail is a collective object built
        # once per group with its own workspace, and each platform has one.
        if current_platform().is_cdna4:
            with _runtime_states_region():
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
    if merge_shape is not None and group not in _PARTIALS_MERGES:
        heads, latent = merge_shape
        with _runtime_states_region():
            merge = create_dcp_partials_merge(
                process_group_manager.get_process_group("gloo", group),
                torch.device("cuda", torch.cuda.current_device()),
                heads=heads,
                latent=latent,
                rows=decode_rows,
                timeout_ns=timeout_ns,
            )
        if merge is not None:
            _PARTIALS_MERGES[group] = merge
            if torch.distributed.get_rank() == group[0]:
                logger.info(
                    f"KVP group {group} merges partials of {heads} heads and up to "
                    f"{decode_rows} rows in one launch"
                )
    float_cap = DECODE_FLOAT_EXCHANGE_CAP_BYTES if float_words else 0
    prepared = prepare_small_exchange(
        group, DECODE_EXCHANGE_CAP_BYTES, float_cap, score_pull_bytes, timeout_ns
    )
    pulled = not prepared and prepare_pull_exchange(group, pull_bytes)
    if torch.distributed.get_rank() == group[0]:
        if prepared:
            route = f"up to {DECODE_EXCHANGE_CAP_BYTES >> 10} KiB per rank in one hop"
        elif pulled:
            route = f"lent inputs of up to {pull_bytes >> 10} KiB per rank in one hop"
        else:
            route = "through its collectives"
        logger.info(f"KVP group {group} exchanges {route}")
    return prepared or pulled


def takes_group_value_weight(group: tuple[int, ...], weight: torch.Tensor) -> bool:
    """Whether the KVP group's prepared value tail projects every source
    before the merge, through ``gather_group_value_weight``'s gather of
    ``weight``, this rank's ``[heads, 512, value_dim]`` ``w_vc``."""
    tail = _VALUE_TAILS.get(group)
    return tail is not None and weight.shape[2] == tail.value_dim


def streams_group_value_projection(group: tuple[int, ...]) -> bool:
    """Whether the KVP group's prepared value tail projects every source first
    at any row count, past its capacity in rounds (``DcpValueTail``): a
    decode without an owned top-k and a sparse prefill can then take
    ``gather_group_value_weight``'s weight too."""
    return isinstance(_VALUE_TAILS.get(group), DcpValueTail)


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
        with _runtime_states_region():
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
    if lends_exchange_input(payload.nbytes, group):
        # A pull exchange gathers only the storage it lends, in one hop; the
        # copy in costs less than the generic gather it replaces.
        send = acquire_exchange_input(payload.nbytes, query, group)
        send = send.view(payload.dtype).view(payload.shape)
        send.copy_(payload)
        payload = send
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
        places it, zeros after; one launch.
    """
    ranks, tokens, heads, dim = gathered.shape
    if padded_heads < ranks * heads:
        raise ValueError("padded query heads must hold every gathered head")
    # The joint LL gather already places each token's heads side by side.
    by_token = gathered.transpose(0, 1)
    if by_token.is_contiguous():
        if padded_heads == ranks * heads:
            return by_token.view(tokens, padded_heads, dim)
        gathered = by_token.view(1, tokens, ranks * heads, dim)
        ranks = 1
    src = gathered.view(torch.uint8).view(ranks, tokens, -1)
    row = padded_heads * dim * gathered.element_size()
    if src.shape[-1] % 8 == 0 and row % 8 == 0:
        # Copy whole 8-byte words: a strided byte copy of an FP8 query is far slower.
        src, row = src.view(torch.int64), row // 8
    rows = token_major_rows(src, row)
    return rows.view(torch.uint8).view(gathered.dtype).view(tokens, padded_heads, dim)


def combine_attention_records(
    records: torch.Tensor,
    *,
    group: tuple[int, ...],
    head_dim: int,
    partial_dtype: torch.dtype,
    output_dtype: torch.dtype,
    sink: torch.Tensor | None,
    local_partial: tuple[torch.Tensor, torch.Tensor] | None = None,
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
        local_partial: Output ``[tokens, local_heads, head_dim]`` in
            ``partial_dtype`` and FP32 LSE of this rank's heads over keys no
            shard holds. It joins the combine as one more source, unexchanged,
            so its keys count once.

    Returns:
        Contiguous ``[tokens, local_heads, head_dim]`` of this rank's heads.
    """
    if sink is None and local_partial is None:
        combined = try_combine_records(
            records,
            group,
            head_dim=head_dim,
            partial_dtype=partial_dtype,
            output_dtype=output_dtype,
        )
        if combined is not None:
            return combined
    degree = len(group)
    sources = degree + (local_partial is not None)
    received = records.new_empty((sources, *records.shape[1:]))
    all_to_all_single(received[:degree].flatten(), records.flatten(), group)
    if local_partial is not None:
        output, lse = local_partial
        if output.dtype != partial_dtype:
            raise TypeError(
                f"the local partial is {output.dtype}, the records {partial_dtype}"
            )
        dispatch_dcp_attention_partials(output, lse, degree=1, out=received[degree:])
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
    local_partial: tuple[torch.Tensor, torch.Tensor] | None = None,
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
        local_partial: As for :func:`combine_attention_records`; the
            head-sharded record exchange only.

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
        and local_partial is None
        and isinstance(tail, DcpValueTail)
        and tail.serves_merge(local_output, local_lse)
    ):
        # The prepared value tail's mailboxes exchange and merge in one launch.
        return tail.merge(local_output, local_lse)
    merge = _PARTIALS_MERGES.get(group)
    if (
        not keep_all_heads
        and sink is None
        and merge is not None
        and merge.serves(local_output, local_lse, local_partial)
    ):
        return merge.merge(local_output, local_lse, local_partial)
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
            local_partial=local_partial,
        )
    if local_partial is not None:
        raise ValueError("a local partial joins the head-sharded record exchange only")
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
    prepared fused value tail and ``projection.group_weight`` projects every
    source first and merges the 128-wide values (``project_partials``; not
    bitwise against merging first); without the weight NVIDIA's tail runs
    both in one launch, bit for bit; otherwise the combine and
    ``mla_project_value`` run in turn.

    Args:
        local_output: This rank's partials of every gathered head,
            ``[tokens, ranks * heads, 512]``.
        local_lse: Their natural-log LSEs, ``[tokens, ranks * heads]``.
        group: Global ranks of the KVP group.
        rank: This rank's index in ``group``.
        projection: The value projection to apply, whose ``out`` receives it.

    Returns:
        ``projection.out``, holding this rank's heads combined and projected
        (see :func:`project_values`); its FP8 group outputs, when set, are
        filled on every route.
    """
    lse = local_lse.float()
    tail = _VALUE_TAILS.get(group)
    if isinstance(tail, DcpValueTail) and projection.group_weight is None:
        if tail.serves(
            local_output, lse, projection.weight, projection.gate, projection.out
        ):
            out = tail(
                local_output,
                lse,
                projection.weight,
                projection.gate,
                projection.out,
            )
            quantize_projected_groups(projection)
            return out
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
        out = tail.project_partials(
            local_output,
            lse,
            projection.group_weight,
            projection.gate,
            projection.out,
        )
        quantize_projected_groups(projection)
        return out
    latent = combine_attention_partials(
        local_output,
        lse,
        group=group,
        rank=rank,
        sink=None,
        keep_all_heads=False,
    )
    return project_values(latent.to(projection.out.dtype), projection)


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
        ``projection.out``, holding this rank's heads combined and projected
        (see :func:`project_values`); its FP8 group outputs, when set, are
        filled on every route.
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
        out = tail.project_records(
            records, projection.group_weight, projection.gate, projection.out
        )
        quantize_projected_groups(projection)
        return out
    latent = combine_attention_records(
        records,
        group=group,
        head_dim=head_dim,
        partial_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        sink=None,
    )
    return project_values(latent, projection)
