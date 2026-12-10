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

"""FlashInfer PrimTS QSA adapter over TokenSpeed's existing KV cache."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import cache
from weakref import WeakValueDictionary

import torch
from flashinfer.attention.prims_ts.decode import (
    suggest_q_token_kv_block_sparse_group_size,
)
from flashinfer.attention.prims_ts.q_token_kv_block_sparse_metadata import (
    QTokenKvBlockSparsePagedTSWrapper,
    get_q_token_kv_block_sparse_workspace_size,
)
from tokenspeed_kernel.ops.attention.qsa.metadata import QSASparseMetadata, QSAWorkspace
from tokenspeed_kernel.ops.tuning import (
    get_autotune_max_num_tokens,
    is_autotuning,
    is_warming_up,
)
from tokenspeed_kernel.workspace import retain_for_capture


def _tensor_layout(tensor: torch.Tensor) -> tuple:
    return (tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)


def _group_offsets(offsets: tuple[int, ...], group_size: int) -> tuple[int, ...]:
    """Partition each request independently, preserving short final groups."""
    return tuple(
        offset
        for begin, end in zip(offsets, offsets[1:])
        for offset in range(begin, end, group_size)
    ) + (offsets[-1],)


@cache
def _warmup_group_sizes(
    q_heads: int, kv_heads: int, max_rows: int, *, group_size_limit: int
) -> tuple[int, ...]:
    """Cache native-legal groups for one head geometry and startup row budget."""
    # Keep the private policy dependency inside startup group enumeration.
    from flashinfer.attention.prims_ts.decode import (
        validate_q_token_kv_block_sparse_group_size,
    )
    from flashinfer.attention.prims_ts.variants.q_token_kv_block_sparse_metadata.selection import (
        SUPPORTED_GROUP_SIZES,
    )

    offsets = torch.tensor([0, max_rows], dtype=torch.int32, device="cpu")
    # Validate the geometry before filtering unsupported groups, so invalid
    # model heads or row budgets still raise instead of returning no groups.
    validate_q_token_kv_block_sparse_group_size(
        offsets, max_rows, q_heads, kv_heads, group_size=1
    )
    groups = []
    # The public validator owns the membership and head-tile limits; do not
    # copy them into the adapter.
    for group in SUPPORTED_GROUP_SIZES:
        if group > min(max_rows, group_size_limit):
            continue
        try:
            validate_q_token_kv_block_sparse_group_size(
                offsets, max_rows, q_heads, kv_heads, group_size=group
            )
        except ValueError:
            continue
        groups.append(group)
    return tuple(groups)


@dataclass
class _PrimTSQSAPlan:
    wrapper: QTokenKvBlockSparsePagedTSWrapper
    qo_indptr: torch.Tensor


class _PrimTSQSARunner:
    """Per-pool plans sharing a growable workspace on one device.

    Plans retain cache views and route offsets, but no request-owned history.
    Each launch rewrites its live routing data. FlashInfer's sparse split-KV
    plans use a separate reduction that reads the active partials from the
    preceding kernel and does not consume completion counters. Ordered runs
    can share scratch across layouts without depending on its previous contents.
    """

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        self._workspace: torch.Tensor | None = None
        self._plans: dict[tuple[int, int], OrderedDict[tuple, _PrimTSQSAPlan]] = {}
        self._captured_plans: WeakValueDictionary[tuple, _PrimTSQSAPlan] = (
            WeakValueDictionary()
        )
        self._warmed: set[tuple] = set()

    def warmup(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        metadata: QSASparseMetadata,
        *,
        max_rows: int,
        kv_scale_factors: tuple[torch.Tensor, torch.Tensor] | None,
        split_kv: bool,
    ) -> None:
        """Prepare native group, scheduler and split variants using scratch KV."""
        q_heads, head_dim = q.shape[1:]
        kv_heads = k_cache.shape[1]
        topk = metadata.selected_blocks.shape[1]
        fp4_kv = k_cache.dtype == torch.uint8
        decode_warmup_shape = metadata.decode_warmup_shape
        if split_kv and decode_warmup_shape is None:
            # A standalone uniform decode may supply only its current width.
            decode_width = metadata.query_start_loc[1]
            decode_warmup_shape = (max_rows // decode_width, decode_width)
        key = (
            q_heads,
            kv_heads,
            head_dim,
            q.dtype,
            k_cache.dtype,
            k_cache.shape[-1],
            v_cache.dtype,
            metadata.page_size,
            metadata.block_size,
            topk,
            metadata.block_table.shape[1],
            metadata.query_positions.dtype,
            max_rows,
            decode_warmup_shape,
        )
        if key in self._warmed:
            return

        # Packed batch sizes are dynamic. One route and more than one SM wave
        # cover the native static/persistent scheduler choices. Every request
        # has one query so short groups also cover ragged batches at every G.
        route_counts = {1, min(max_rows, self._sm_count + 1)}
        # The native FP4 packed-query policy can also choose G16 or G32
        # for small sparse blocks. BF16 and larger blocks use up to G8.
        group_size_limit = 32 if fp4_kv and metadata.block_size <= 16 else 8
        warmup_shapes = {
            (group_size, routes, False)
            for group_size in _warmup_group_sizes(
                q_heads, kv_heads, max_rows, group_size_limit=group_size_limit
            )
            for routes in route_counts
        }
        if fp4_kv and decode_warmup_shape is not None:
            from flashinfer.attention.prims_ts.variants.decode.kernel.config import (
                get_max_active_clusters_for_cluster_size,
            )

            max_requests, verify_width = decode_warmup_shape
            with torch.cuda.device(self._device):
                one_wave = get_max_active_clusters_for_cluster_size(1) // kv_heads
            # Split fanout specializes below one wave. Beyond it, the planner
            # uses the persistent one-partition variants warmed above.
            for width in {1, verify_width}:
                for batch in range(1, min(max_requests, one_wave) + 1):
                    group_size = self._suggest_group_size(
                        q,
                        k_cache,
                        metadata,
                        num_requests=batch,
                        query_width=width,
                        split_kv=True,
                        nvfp4_kv=True,
                    )
                    routes = batch * ((width + group_size - 1) // group_size)
                    if routes <= one_wave:
                        warmup_shapes.add((group_size, routes, True))

        rows = max(routes for _, routes, _ in warmup_shapes)
        scratch_q = torch.zeros(
            (rows, q_heads, head_dim), dtype=q.dtype, device=self._device
        )
        scratch_k = torch.zeros(
            (metadata.page_size, kv_heads, k_cache.shape[-1]),
            dtype=k_cache.dtype,
            device=self._device,
        )
        scratch_v = torch.zeros_like(scratch_k, dtype=v_cache.dtype)
        scratch_scales = None
        if kv_scale_factors is not None:
            scratch_scales = tuple(
                scale.new_zeros((metadata.page_size, kv_heads, scale.shape[-1]))
                for scale in kv_scale_factors
            )
        table = torch.zeros(
            (rows, metadata.block_table.shape[1]),
            dtype=torch.int32,
            device=self._device,
        )
        blocks = torch.full((rows, topk), -1, dtype=torch.int32, device=self._device)
        requests = torch.arange(rows, dtype=torch.int32, device=self._device)
        positions = torch.zeros(
            rows, dtype=metadata.query_positions.dtype, device=self._device
        )
        seq_lens = torch.ones(rows, dtype=torch.int32, device=self._device)
        # Keep scratch plans and their workspace out of serving/graph state.
        scratch_workspace = QSAWorkspace()
        scratch_runner = _get_runner(scratch_workspace, self._device)
        for group_size, routes, warm_split in sorted(warmup_shapes):
            scratch_metadata = QSASparseMetadata(
                blocks[:routes],
                table[:routes],
                requests[:routes],
                positions[:routes],
                tuple(range(routes + 1)),
                metadata.page_size,
                metadata.block_size,
                scratch_workspace,
                seq_lens=seq_lens[:routes],
            )
            scratch_runner._run(
                scratch_q[:routes],
                scratch_k,
                scratch_v,
                scratch_metadata,
                group_size=group_size,
                scale=1.0,
                v_scale=1.0,
                kv_scale_factors=scratch_scales,
                split_kv=warm_split,
            )
        self._warmed.add(key)

    def _suggest_group_size(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        metadata: QSASparseMetadata,
        *,
        num_requests: int,
        query_width: int,
        split_kv: bool,
        nvfp4_kv: bool,
    ) -> int:
        return suggest_q_token_kv_block_sparse_group_size(
            num_requests,
            query_width,
            metadata.selected_blocks.shape[1] * metadata.block_size
            + metadata.block_size
            - 1,
            q.shape[1],
            k_cache.shape[1],
            self._sm_count,
            head_dim=q.shape[2],
            q_dtype=q.dtype,
            split_kv=split_kv,
            kv_block_size=metadata.block_size,
            nvfp4_kv=nvfp4_kv,
            packed_query=True,
        )

    def run(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        metadata: QSASparseMetadata,
        *,
        scale: float,
        v_scale: float,
        kv_scale_factors: tuple[torch.Tensor, torch.Tensor] | None,
        split_kv: bool,
    ) -> torch.Tensor:
        lengths = tuple(
            end - begin
            for begin, end in zip(
                metadata.query_start_loc, metadata.query_start_loc[1:]
            )
        )
        group_size = self._suggest_group_size(
            q,
            k_cache,
            metadata,
            num_requests=len(lengths),
            query_width=max(lengths),
            split_kv=split_kv,
            nvfp4_kv=k_cache.dtype == torch.uint8,
        )
        return self._run(
            q,
            k_cache,
            v_cache,
            metadata,
            group_size=group_size,
            scale=scale,
            v_scale=v_scale,
            kv_scale_factors=kv_scale_factors,
            split_kv=split_kv,
        )

    def _run(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        metadata: QSASparseMetadata,
        *,
        group_size: int,
        scale: float,
        v_scale: float,
        kv_scale_factors: tuple[torch.Tensor, torch.Tensor] | None,
        split_kv: bool,
    ) -> torch.Tensor:
        q = q.contiguous()
        out_dtype = torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
        page_size = metadata.page_size

        # HND is the logical ABI; PrimTS accepts the underlying NHD strides.
        def paged_hnd(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(-1, page_size, *tensor.shape[1:]).transpose(1, 2)

        k, v = paged_hnd(k_cache), paged_hnd(v_cache)
        if kv_scale_factors is not None:
            k_sf, v_sf = kv_scale_factors
            kv_scale_factors = (
                paged_hnd(k_sf).view(torch.float8_e4m3fn),
                paged_hnd(v_sf).view(torch.float8_e4m3fn),
            )
        topk = metadata.selected_blocks.shape[1]
        key = (
            _tensor_layout(q),
            _tensor_layout(k),
            _tensor_layout(v),
            # PrimTS binds K/V storage in its prepared attention plan. Separate
            # warmed wrappers let each layer capture without rebinding inputs.
            k.data_ptr(),
            v.data_ptr(),
            *((_tensor_layout(sf), sf.data_ptr()) for sf in kv_scale_factors or ()),
            _tensor_layout(metadata.block_table),
            _tensor_layout(metadata.selected_blocks),
            _tensor_layout(metadata.query_positions),
            _tensor_layout(metadata.token_to_request),
            metadata.query_start_loc,
            metadata.block_size,
            group_size,
            split_kv,
        )
        binding = (k.data_ptr(), v.data_ptr())
        plans = self._plans.setdefault(binding, OrderedDict())
        plan = self._captured_plans.get(key)
        if plan is None:
            plan = plans.get(key)
        new_plan = plan is None
        if new_plan:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm up the PrimTS QSA geometry before capture")
            offsets = _group_offsets(metadata.query_start_loc, group_size)
            # New packed geometries also occur during serving, which forbids
            # synchronizing host-to-device copies.
            host_indptr = torch.tensor(
                offsets, dtype=torch.int32, device="cpu", pin_memory=True
            )
            with metadata.workspace.allocation_region():
                qo_indptr = host_indptr.to(self._device, non_blocking=True)
            max_kv = metadata.block_table.shape[1] * page_size
            # Completed current blocks compete for top-k; only a partial tail is appended.
            size = get_q_token_kv_block_sparse_workspace_size(
                q,
                k,
                metadata.block_table,
                block_topk=topk,
                max_seq_len_kv=max_kv,
                out_dtype=out_dtype,
                qo_indptr=qo_indptr,
                group_size=group_size,
                kv_block_size=metadata.block_size,
                split_kv=split_kv,
                share_pattern_across_kv_heads=True,
                count_current_block_in_topk=True,
            )
            if self._workspace is None or size > self._workspace.numel():
                # Older plans retain their allocation, including plans owned
                # by graphs. Growing eager scratch never changes their addresses.
                with metadata.workspace.allocation_region():
                    self._workspace = torch.zeros(
                        1 << (size - 1).bit_length(),
                        dtype=torch.uint8,
                        device=self._device,
                    )
            else:
                # Initialize the new geometry's sections. Every launch rewrites
                # the live data consumed by its attention and split reduction.
                # Reload warmup can reuse workspace allocated in inference mode.
                with torch.inference_mode():
                    self._workspace.zero_()
            wrapper = QTokenKvBlockSparsePagedTSWrapper()
            wrapper.plan(
                len(offsets) - 1,
                q.shape[1],
                k.shape[1],
                q.shape[2],
                metadata.block_size,
                page_size,
                topk,
                max_kv,
                device=self._device,
                workspace_buffer=self._workspace,
                group_size=group_size,
                packed_query=True,
                split_kv=split_kv,
                share_pattern_across_kv_heads=True,
                count_current_block_in_topk=True,
                mask_type="causal",
                q_dtype=q.dtype,
                kv_dtype=k.dtype,
                out_dtype=out_dtype,
            )
            plan = _PrimTSQSAPlan(wrapper, qo_indptr)
        elif key in plans:
            plans.move_to_end(key)
        if torch.cuda.is_current_stream_capturing():
            retain_for_capture(plan)
            self._captured_plans[key] = plan
            plans.pop(key, None)
            if not plans:
                del self._plans[binding]
        output = plan.wrapper.run(
            q,
            (k, v),
            metadata.block_table,
            metadata.selected_blocks,
            metadata.token_to_request,
            metadata.query_positions,
            qo_indptr=plan.qo_indptr,
            sm_scale=scale,
            v_scale=v_scale,
            out=torch.empty_like(q, dtype=out_dtype),
            kv_scale_factors=kv_scale_factors,
        )
        if new_plan:
            if group_size == 1:
                # Clear the frozen plan's tensor defaults in place. The outer
                # plan checks the tuple to route the live single-query inputs.
                attention = plan.wrapper._prepared_plan._attention_plan
                object.__setattr__(
                    attention,
                    "_direct_q1_inputs",
                    (None,) * len(attention._direct_q1_inputs),
                )
            # Bound eager geometries per layer. Captures own their plans
            # outside this LRU.
            if len(plans) >= 64:
                plans.popitem(last=False)
            plans[key] = plan
        return output


def _get_runner(workspace: QSAWorkspace, device: torch.device) -> _PrimTSQSARunner:
    # Calls, including graph replays, must be ordered across streams because
    # the runner shares mutable scratch on this device.
    runner = workspace.runners.get(device)
    if runner is None:
        runner = _PrimTSQSARunner(device)
        workspace.runners[device] = runner
    return runner


def qsa_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    metadata: QSASparseMetadata,
    *,
    scale: float,
    v_scale: float,
    kv_scale_factors: tuple[torch.Tensor, torch.Tensor] | None,
    split_kv: bool,
) -> torch.Tensor:
    """Run grouped causal QSA attention with paged K/V and logical IDs.

    Args:
        q: Packed BF16 or E4M3 FP8 queries [tokens, heads, head_dim].
        k_cache: Flattened BF16, E4M3 FP8, or packed FP4 keys [slots, kv_heads, width].
        v_cache: Flattened values matching the keys.
        metadata: Logical block selection and request geometry.
        scale: Softmax scale, including any query and key descales.
        v_scale: Scalar value descale applied to the output.
        kv_scale_factors: FP4 scale planes, with token-major K and interleaved V.
            Pass ``None`` for BF16 or inline FP4 scales.
        split_kv: Allow FlashInfer to split KV work for uniform FP4 decode.

    Returns:
        A new BF16 output tensor with the query shape.
    """
    runner = _get_runner(metadata.workspace, q.device)
    if is_autotuning() or (k_cache.dtype == torch.uint8 and is_warming_up()):
        runner.warmup(
            q,
            k_cache,
            v_cache,
            metadata,
            max_rows=get_autotune_max_num_tokens(),
            kv_scale_factors=kv_scale_factors,
            split_kv=split_kv,
        )
    return runner.run(
        q,
        k_cache,
        v_cache,
        metadata,
        scale=scale,
        v_scale=v_scale,
        kv_scale_factors=kv_scale_factors,
        split_kv=split_kv,
    )
