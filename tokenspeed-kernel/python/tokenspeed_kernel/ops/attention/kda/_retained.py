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

"""Validation and launch boundary for request-owned KDA records."""

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.kda import (
    KDA_RETAINED_COMMIT_DESCRIPTOR_COLUMNS as DESCRIPTOR_COLUMNS,
)
from tokenspeed_kernel.platform import ArchVersion, current_platform

_CUTEDSL_FOLD_ARCHES = frozenset(
    {ArchVersion(10, 0), ArchVersion(10, 3), ArchVersion(10, 7)}
)


def _cutedsl_fold_supported() -> bool:
    platform = current_platform()
    return (
        platform.is_nvidia
        and platform.arch_version in _CUTEDSL_FOLD_ARCHES
        and has_optional_package("cutlass", "quack")
    )


# Request rows a commit program publishes, and the end programs' row and
# channel block.
_COMMIT_BLOCK = 256
# At most this many end programs per layer share an ended request's heads.
_END_SPLITS = 16
# The fewest requests whose retained prepare copies its moved bases by TDM on
# gfx1250 (K3's twelve heads per rank); fewer pay more for the second launch.
_TDM_COPY_MIN_REQUESTS = 3


def _kernels():
    if current_platform().is_amd:
        from tokenspeed_kernel_amd.ops import _kda_records

        return _kda_records, {"WAVE": 64 if current_platform().is_cdna4 else 32}
    from tokenspeed_kernel.ops.attention.kda._triton import retained

    return retained, {}


def _check_descriptors(descriptors) -> int:
    """Validate the per-layer descriptor table and return its layer count."""
    if (
        descriptors.ndim != 2
        or descriptors.shape[1] != DESCRIPTOR_COLUMNS
        or descriptors.dtype != torch.uint64
        or not descriptors.is_contiguous()
    ):
        raise ValueError(
            f"retained descriptors must be contiguous UINT64 [layers, {DESCRIPTOR_COLUMNS}]"
        )
    return descriptors.shape[0]


def _check_retained_slot_state(retained_slot_state, *, slots, device):
    # Launches write each slot's row independently, so rows must not share
    # elements: a row pitch of at least the two columns (no expanded or
    # overlapping rows).
    if (
        retained_slot_state.shape != (slots, 2)
        or retained_slot_state.stride(1) != 1
        or (slots > 1 and retained_slot_state.stride(0) < 2)
        or retained_slot_state.dtype != torch.int32
        or retained_slot_state.device != device
    ):
        raise ValueError(
            "retained_slot_state must be INT32 [record slots, 2] (count, ring state) "
            "with adjacent columns and disjoint rows"
        )


def _check_records(records, retained_slot_state, shape, device) -> None:
    """Validate ``(correction, key, decay)`` shapes, strides, dtype, and device."""
    if any(x.shape != shape or x.dtype != torch.float32 for x in records):
        raise ValueError(
            "retained records must be FP32 [record slots, layers, heads, "
            "capacity, head_dim]"
        )
    _check_retained_slot_state(retained_slot_state, slots=shape[0], device=device)


def _byte_span(tensor):
    """The [first, last) addresses a non-empty tensor's elements lie within."""
    first = tensor.data_ptr()
    reach = sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    return first, first + (reach + 1) * tensor.element_size()


def _check_separate_retained_state(retained_slot_state, snapshot):
    """Raise ``ValueError`` if ``retained_slot_state`` and ``prepared_round_state`` share any element."""
    if retained_slot_state.numel() == 0 or snapshot.numel() == 0:
        return
    state_first, state_last = _byte_span(retained_slot_state)
    snapshot_first, snapshot_last = _byte_span(snapshot)
    if snapshot_last <= state_first or state_last <= snapshot_first:
        return
    # The spans meet. Row i holds [state_first + i * pitch, + row), and it
    # meets the snapshot exactly when first <= i <= last below.
    rows = retained_slot_state.shape[0]
    row = retained_slot_state.shape[1] * retained_slot_state.element_size()
    pitch = retained_slot_state.stride(0) * retained_slot_state.element_size()
    if rows > 1 and pitch >= row:
        first = max(0, (snapshot_first - state_first - row + pitch) // pitch)
        last = min(rows - 1, (snapshot_last - state_first - 1) // pitch)
        if first > last:
            return
    raise ValueError(
        "retained_slot_state and prepared_round_state must not share memory"
    )


def _check_prepared_round_state(snapshot, *, batch, device):
    if (
        snapshot.shape != (batch, 2)
        or not snapshot.is_contiguous()
        or snapshot.dtype != torch.int32
        or snapshot.device != device
    ):
        raise ValueError(
            "prepared_round_state must be contiguous INT32 [requests, 2] "
            "(applied count, ring head)"
        )


def materialize(
    recurrent,
    *,
    history,
    source_indices,
    recurrent_layout,
    conv_pool,
    qkv_ring,
    retained_slot_state,
):
    """Materialize accepted retained records and seeded ring taps into gathered state."""
    slots, heads, capacity, values = history.correction.shape
    keys = history.key.shape[-1]
    expected = (values, keys) if recurrent_layout == "v_major" else (keys, values)
    if recurrent_layout not in ("v_major", "k_major"):
        raise ValueError("unsupported recurrent layout")
    rows = source_indices.numel()
    if (
        recurrent.shape != (rows, heads, *expected)
        or history.record_slots.numel() < rows
        or recurrent.dtype not in (torch.float32, torch.bfloat16)
        or source_indices.ndim != 1
        or source_indices.dtype not in (torch.int32, torch.int64)
        or source_indices.device != recurrent.device
        or history.correction.device != recurrent.device
    ):
        raise ValueError(
            "gathered recurrent state and source indices must match retained history"
        )
    _check_retained_slot_state(
        retained_slot_state, slots=slots, device=recurrent.device
    )
    if (
        qkv_ring.ndim != 3
        or qkv_ring.shape[0] != slots
        or qkv_ring.shape[1] <= 3
        or qkv_ring.stride(2) != 1
        or conv_pool.ndim != 3
        or conv_pool.shape[1:] != (qkv_ring.shape[2], 3)
        or conv_pool.dtype != qkv_ring.dtype
        or any(x.device != recurrent.device for x in (conv_pool, qkv_ring))
    ):
        raise ValueError(
            "convolution pool [pages, channels, 3] and pre-convolution ring "
            "[record slots, window + 3, channels] must match the retained history"
        )
    if rows == 0:
        return
    kernels, options = _kernels()
    kernels.retained_materialize_kernel[(rows, heads, triton.cdiv(keys * values, 256))](
        recurrent,
        history.correction,
        history.key,
        history.decay,
        retained_slot_state,
        source_indices,
        history.live_state_indices,
        history.record_slots,
        conv_pool,
        qkv_ring,
        recurrent.stride(),
        history.correction.stride(),
        history.key.stride(),
        history.decay.stride(),
        conv_pool.stride(),
        (qkv_ring.stride(0), qkv_ring.stride(1)),
        (
            retained_slot_state.stride(0),
            source_indices.stride(0),
            history.live_state_indices.stride(0),
            history.record_slots.stride(0),
        ),
        slots,
        conv_pool.shape[0],
        K=keys,
        V=values,
        CAPACITY=capacity,
        V_MAJOR=recurrent_layout == "v_major",
        CHANNELS=qkv_ring.shape[2],
        WINDOW=qkv_ring.shape[1] - 3,
        BLOCK=256,
        num_warps=4,
        **options,
    )


def reset_length(retained_slot_state, *, write_indices, record_slots, page_count):
    """Zero the count and ring state of each row whose destination page lies in the pool."""
    if (
        isinstance(page_count, bool)
        or not isinstance(page_count, int)
        or page_count < 1
    ):
        raise ValueError("page_count must be a positive page-pool size")
    _check_retained_slot_state(
        retained_slot_state,
        slots=retained_slot_state.shape[0],
        device=retained_slot_state.device,
    )
    if (
        write_indices.ndim != 1
        or record_slots.ndim != 1
        or record_slots.numel() < write_indices.numel()
        or any(
            x.dtype not in (torch.int32, torch.int64)
            or x.device != retained_slot_state.device
            for x in (write_indices, record_slots)
        )
    ):
        raise ValueError("pages and slots must be integer request vectors")
    if write_indices.numel() == 0:
        return
    kernels, options = _kernels()
    kernels.retained_reset_length_kernel[(triton.cdiv(write_indices.numel(), 256),)](
        retained_slot_state,
        write_indices,
        record_slots,
        record_slots.stride(0),
        retained_slot_state.shape[0],
        page_count,
        write_indices.numel(),
        retained_slot_state.stride(0),
        write_indices.stride(0),
        BLOCK=256,
        num_warps=4,
        **options,
    )


def batched_commit(
    *,
    descriptors,
    group_indices,
    read_indices,
    write_indices,
    accepted_length,
    query_start_loc,
    record_slots,
    record_slot_count,
    retained_correction,
    retained_key,
    retained_decay,
    retained_slot_state,
    prepared_round_state,
    request_slots,
    request_stopped,
    draft_token_num,
    history_capacity,
    num_heads,
    head_dim,
    conv_width,
    conv_state_dtype,
    recurrent_state_dtype,
):
    """Validate descriptors/operands and launch ``retained_batched_commit_kernel``."""
    if (
        num_heads <= 0
        or head_dim <= 0
        or conv_width != 4
        or draft_token_num <= 0
        or history_capacity < draft_token_num
    ):
        raise ValueError("unsupported retained commit geometry")
    types = {
        torch.bfloat16: tl.bfloat16,
        torch.float16: tl.float16,
        torch.float32: tl.float32,
    }
    if current_platform().is_amd:
        from tokenspeed_kernel_amd._triton import gl

        types = {
            torch.bfloat16: gl.bfloat16,
            torch.float16: gl.float16,
            torch.float32: gl.float32,
        }
    if conv_state_dtype not in types or recurrent_state_dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("unsupported retained convolution or recurrent state dtype")
    layers = _check_descriptors(descriptors)
    batch = accepted_length.numel()
    if (
        group_indices.shape != (layers,)
        or not group_indices.is_contiguous()
        or read_indices.ndim != 2
        or read_indices.shape[0] < 1
        or read_indices.shape[1] != batch
        or write_indices.shape != read_indices.shape
        or accepted_length.shape != (batch,)
        or query_start_loc.shape != (batch + 1,)
        or record_slots.shape != (batch,)
        or request_slots.shape != (batch,)
        or record_slot_count <= 0
    ):
        raise ValueError(
            "retained commit requires layer groups, [groups, batch] pages, "
            "packed boundaries and one record and request slot per request"
        )
    if any(
        x.dtype not in (torch.int32, torch.int64)
        for x in (
            group_indices,
            read_indices,
            write_indices,
            accepted_length,
            query_start_loc,
            record_slots,
            request_slots,
        )
    ):
        raise ValueError(
            "retained routing and accepted lengths must be integer tensors"
        )
    records = (retained_correction, retained_key, retained_decay)
    shape = (record_slot_count, layers, num_heads, history_capacity, head_dim)
    _check_records(records, retained_slot_state, shape, descriptors.device)
    _check_prepared_round_state(
        prepared_round_state, batch=batch, device=descriptors.device
    )
    _check_separate_retained_state(retained_slot_state, prepared_round_state)
    if request_stopped.ndim != 1 or request_stopped.dtype != torch.bool:
        raise ValueError("request stop flags must be a bool vector")
    if any(
        x.device != descriptors.device
        for x in (
            group_indices,
            read_indices,
            write_indices,
            accepted_length,
            query_start_loc,
            record_slots,
            request_slots,
            *records,
            request_stopped,
        )
    ):
        raise ValueError("retained commit tensors must share a device")
    if not layers or not batch:
        return
    if _cutedsl_fold_supported():
        from tokenspeed_kernel.ops.attention.kda._cute_dsl.retained_fold import (
            cutedsl_batched_commit,
            cutedsl_batched_commit_eligible,
        )

        if cutedsl_batched_commit_eligible(
            layers=layers,
            batch=batch,
            num_heads=num_heads,
            head_dim=head_dim,
            history_capacity=history_capacity,
            records=records,
        ):
            cutedsl_batched_commit(
                descriptors=descriptors,
                group_indices=group_indices,
                read_indices=read_indices,
                write_indices=write_indices,
                accepted_length=accepted_length,
                query_start_loc=query_start_loc,
                record_slots=record_slots,
                record_slot_count=record_slot_count,
                retained_correction=retained_correction,
                retained_key=retained_key,
                retained_decay=retained_decay,
                retained_slot_state=retained_slot_state,
                prepared_round_state=prepared_round_state,
                request_slots=request_slots,
                request_stopped=request_stopped,
                draft_token_num=draft_token_num,
                history_capacity=history_capacity,
                num_heads=num_heads,
                conv_state_dtype=conv_state_dtype,
                recurrent_state_dtype=recurrent_state_dtype,
            )
            return
    kernels, options = _kernels()
    # Publish programs first, then SPLITS end programs per layer: each loads
    # the stop flags of the batch and materializes its share of the requests
    # that ended.
    splits = min(num_heads, _END_SPLITS)
    if current_platform().is_amd:
        record_stride_args = tuple(x.stride() for x in records)
        tile_kwargs = options
    else:
        keys = triton.next_power_of_2(head_dim)
        rows = min(keys, max(1, 2048 // keys))
        record_stride_args = tuple(s for x in records for s in x.stride())
        tile_kwargs = {
            "CAPACITY": history_capacity,
            "KEYS": keys,
            "ROWS": rows,
            **options,
        }
    kernels.retained_batched_commit_kernel[
        (triton.cdiv(batch, _COMMIT_BLOCK) + layers * splits,)
    ](
        descriptors,
        group_indices,
        read_indices,
        write_indices,
        accepted_length,
        query_start_loc,
        record_slots,
        request_slots,
        request_stopped,
        prepared_round_state,
        retained_slot_state,
        batch,
        layers,
        read_indices.shape[0],
        *read_indices.stride(),
        *write_indices.stride(),
        accepted_length.stride(0),
        query_start_loc.stride(0),
        record_slots.stride(0),
        record_slot_count,
        request_slots.stride(0),
        retained_slot_state.stride(0),
        request_stopped.numel(),
        request_stopped.stride(0),
        *records,
        *record_stride_args,
        WINDOW=draft_token_num,
        CHANNELS=3 * num_heads * head_dim,
        CONV=types[conv_state_dtype],
        STATE=types[recurrent_state_dtype],
        HEADS=num_heads,
        DIM=head_dim,
        SPLITS=splits,
        # Model-fixed bounds of the group and layer counts.
        GROUPS=triton.next_power_of_2(read_indices.shape[0]),
        LAYERS=triton.next_power_of_2(layers),
        BLOCK=_COMMIT_BLOCK,
        num_warps=4,
        **tile_kwargs,
    )


def batched_prepare(
    *,
    descriptors,
    group_indices,
    source_indices,
    live_indices,
    query_start_loc,
    record_slots,
    record_slot_count,
    retained_correction,
    retained_key,
    retained_decay,
    retained_slot_state,
    prepared_round_state,
    history_capacity,
    draft_token_num,
    num_heads,
    head_dim,
    conv_state_dtype,
    recurrent_state_dtype,
):
    """Validate descriptors/operands and launch ``retained_batched_prepare_kernel``."""
    if num_heads <= 0 or head_dim <= 0 or history_capacity <= 0:
        raise ValueError(
            "retained preparation requires positive heads, head_dim and capacity"
        )
    if not 0 < draft_token_num <= history_capacity:
        raise ValueError(
            "retained preparation requires a verify window within the capacity"
        )
    states = {torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}
    convs = {
        torch.bfloat16: tl.bfloat16,
        torch.float16: tl.float16,
        torch.float32: tl.float32,
    }
    if recurrent_state_dtype not in states or conv_state_dtype not in convs:
        raise ValueError("unsupported retained convolution or recurrent state dtype")
    layers = _check_descriptors(descriptors)
    batch = record_slots.numel()
    if (
        group_indices.shape != (layers,)
        or not group_indices.is_contiguous()
        or source_indices.ndim != 2
        or source_indices.shape[0] < 1
        or source_indices.shape[1] != batch
        or live_indices.shape != source_indices.shape
        or query_start_loc.shape != (batch + 1,)
        or record_slots.shape != (batch,)
        or record_slot_count <= 0
    ):
        raise ValueError(
            "retained preparation requires layer groups, [groups, batch] source "
            "and live pages, packed boundaries and one record slot per request"
        )
    routing = (group_indices, source_indices, live_indices, query_start_loc)
    if any(x.dtype not in (torch.int32, torch.int64) for x in (*routing, record_slots)):
        raise ValueError("retained routing must be integer tensors")
    records = (retained_correction, retained_key, retained_decay)
    shape = (record_slot_count, layers, num_heads, history_capacity, head_dim)
    _check_records(records, retained_slot_state, shape, descriptors.device)
    _check_prepared_round_state(
        prepared_round_state, batch=batch, device=descriptors.device
    )
    _check_separate_retained_state(retained_slot_state, prepared_round_state)
    if any(x.device != descriptors.device for x in (*routing, record_slots, *records)):
        raise ValueError("retained preparation tensors must share a device")
    if not layers or not batch:
        return
    platform = current_platform()
    splits = max(1, triton.cdiv(16 * platform.sm_count, layers * batch))
    # Many rows keep their dense base. More head parallelism keeps the
    # smaller set of folding rows from leaving NVIDIA SMs idle.
    if platform.is_nvidia:
        splits *= 4
    # On gfx1250 Kimi K3's twelve heads per rank fold over at least eight
    # splits.
    if platform.is_cdna5 and num_heads == 12:
        splits = max(splits, 8)
    splits = min(num_heads, splits)
    if _cutedsl_fold_supported():
        from tokenspeed_kernel.ops.attention.kda._cute_dsl.retained_fold import (
            cutedsl_batched_prepare,
            cutedsl_batched_prepare_eligible,
        )

        if cutedsl_batched_prepare_eligible(
            layers=layers,
            batch=batch,
            num_heads=num_heads,
            head_dim=head_dim,
            history_capacity=history_capacity,
            records=records,
        ):
            cutedsl_batched_prepare(
                descriptors=descriptors,
                group_indices=group_indices,
                source_indices=source_indices,
                live_indices=live_indices,
                query_start_loc=query_start_loc,
                record_slots=record_slots,
                record_slot_count=record_slot_count,
                retained_correction=retained_correction,
                retained_key=retained_key,
                retained_decay=retained_decay,
                retained_slot_state=retained_slot_state,
                prepared_round_state=prepared_round_state,
                history_capacity=history_capacity,
                draft_token_num=draft_token_num,
                num_heads=num_heads,
                conv_state_dtype=conv_state_dtype,
                recurrent_state_dtype=recurrent_state_dtype,
                splits=(
                    triton.cdiv(num_heads, triton.cdiv(num_heads, splits))
                    if (platform.is_nvidia and 0 < splits < num_heads)
                    else splits
                ),
            )
            return
    # Both vendors share this Triton kernel.
    from tokenspeed_kernel.ops.attention.kda._triton import retained

    keys = triton.next_power_of_2(head_dim)
    # There, from three requests, a moved base that folds nothing goes by TDM,
    # a head per program, before this kernel.
    tdm_copy = (
        platform.is_cdna5
        and num_heads == 12
        and head_dim == 128
        and batch >= _TDM_COPY_MIN_REQUESTS
    )
    if tdm_copy:
        from tokenspeed_kernel_amd.ops.gfx1250.attention.kda.retained_prepare import (
            gluon_kda_retained_prepare_copy_gfx1250,
        )

        gluon_kda_retained_prepare_copy_gfx1250[(layers, batch, num_heads)](
            descriptors,
            group_indices,
            source_indices,
            live_indices,
            query_start_loc,
            record_slots,
            retained_slot_state,
            source_indices.shape[0],
            *source_indices.stride(),
            *live_indices.stride(),
            query_start_loc.stride(0),
            record_slots.stride(0),
            record_slot_count,
            retained_slot_state.stride(0),
            CAPACITY=history_capacity,
            WINDOW=draft_token_num,
            DIM=head_dim,
            STATE=states[recurrent_state_dtype],
            num_warps=4,
        )
    retained.retained_batched_prepare_kernel[(layers, batch, splits)](
        descriptors,
        group_indices,
        source_indices,
        live_indices,
        query_start_loc,
        record_slots,
        retained_slot_state,
        prepared_round_state,
        *records,
        source_indices.shape[0],
        *source_indices.stride(),
        *live_indices.stride(),
        query_start_loc.stride(0),
        record_slots.stride(0),
        record_slot_count,
        retained_slot_state.stride(0),
        *(x.stride() for x in records),
        CAPACITY=history_capacity,
        WINDOW=draft_token_num,
        CHANNELS=3 * num_heads * head_dim,
        CONV=convs[conv_state_dtype],
        STATE=states[recurrent_state_dtype],
        HEADS=num_heads,
        DIM=head_dim,
        KEYS=keys,
        ROWS=min(triton.next_power_of_2(head_dim), max(1, 2048 // keys)),
        SEED_BLOCK=512,
        COPY=not tdm_copy,
        num_warps=4,
    )


def batched_materialize(
    *,
    descriptors,
    group_indices,
    group_starts,
    pages,
    record_slots,
    max_group_rows,
    record_slot_count,
    retained_correction,
    retained_key,
    retained_decay,
    retained_slot_state,
    draft_token_num,
    history_capacity,
    num_heads,
    head_dim,
    conv_state_dtype,
    recurrent_state_dtype,
):
    """Validate descriptors/operands and launch ``retained_batched_materialize_kernel``."""
    if num_heads <= 0 or head_dim <= 0 or history_capacity <= 0:
        raise ValueError(
            "retained materialization requires positive heads, head_dim and capacity"
        )
    if not 0 < draft_token_num <= history_capacity:
        raise ValueError(
            "retained materialization requires a verify window within the capacity"
        )
    if (
        isinstance(max_group_rows, bool)
        or not isinstance(max_group_rows, int)
        or max_group_rows < 0
    ):
        raise ValueError("max_group_rows must be a non-negative integer")
    if current_platform().is_amd:
        from tokenspeed_kernel_amd._triton import gl

        states = {torch.bfloat16: gl.bfloat16, torch.float32: gl.float32}
        convs = {
            torch.bfloat16: gl.bfloat16,
            torch.float16: gl.float16,
            torch.float32: gl.float32,
        }
    else:
        states = {torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}
        convs = {
            torch.bfloat16: tl.bfloat16,
            torch.float16: tl.float16,
            torch.float32: tl.float32,
        }
    if recurrent_state_dtype not in states or conv_state_dtype not in convs:
        raise ValueError("unsupported retained convolution or recurrent state dtype")
    layers = _check_descriptors(descriptors)
    if (
        group_indices.shape != (layers,)
        or not group_indices.is_contiguous()
        or group_starts.ndim != 1
        or group_starts.numel() < 2
        or pages.ndim != 1
        or record_slots.shape != pages.shape
        or record_slot_count <= 0
    ):
        raise ValueError(
            "retained materialization requires layer groups, CSR group_starts, "
            "matching 1D pages and record_slots, and positive record_slot_count"
        )
    routing = (group_indices, group_starts, pages, record_slots)
    if any(x.dtype not in (torch.int32, torch.int64) for x in routing):
        raise ValueError("retained materialization routing must be integer tensors")
    records = (retained_correction, retained_key, retained_decay)
    shape = (record_slot_count, layers, num_heads, history_capacity, head_dim)
    _check_records(records, retained_slot_state, shape, descriptors.device)
    if any(x.device != descriptors.device for x in (*routing, *records)):
        raise ValueError("retained materialization tensors must share a device")
    if not layers or max_group_rows == 0 or pages.numel() == 0:
        return
    kernels, options = _kernels()
    group_count = group_starts.numel() - 1
    splits = min(
        num_heads,
        max(1, triton.cdiv(16 * current_platform().sm_count, layers * max_group_rows)),
    )
    if current_platform().is_amd:
        tile_kwargs = {"BLOCK": 256, **options}
    else:
        keys = triton.next_power_of_2(head_dim)
        tile_kwargs = {
            "KEYS": keys,
            "ROWS": min(keys, max(1, 2048 // keys)),
            "CONV_BLOCK": 256,
        }
    kernels.retained_batched_materialize_kernel[(layers, max_group_rows, splits)](
        descriptors,
        group_indices,
        group_starts,
        pages,
        record_slots,
        retained_slot_state,
        *records,
        group_count,
        group_starts.stride(0),
        pages.stride(0),
        record_slots.stride(0),
        record_slot_count,
        retained_slot_state.stride(0),
        *(x.stride() for x in records),
        CAPACITY=history_capacity,
        WINDOW=draft_token_num,
        CHANNELS=3 * num_heads * head_dim,
        CONV=convs[conv_state_dtype],
        STATE=states[recurrent_state_dtype],
        HEADS=num_heads,
        DIM=head_dim,
        num_warps=4,
        **tile_kwargs,
    )
