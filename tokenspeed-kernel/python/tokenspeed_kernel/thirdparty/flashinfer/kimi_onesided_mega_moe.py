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

"""One-sided GenPhase MegaMoE runner for multi-rank MXFP4/MXFP8 SiTU experts.

Wraps the vendored Blackwell one-sided NVLink GenPhase engine under the same
workspace and input-buffer contract as :mod:`kimi_mega_moe`, sharing backing
local and symmetric memory across capacity buckets while enabling
SM-partitioned concurrent shared-expert execution for capacities up to
:data:`CONCURRENT_SHARED_MAX_TOKENS`.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.tuning import get_autotune_max_num_tokens
from tokenspeed_kernel.thirdparty.flashinfer.k3_onesided_quant import (
    load_quant_module,
    quant_mxfp8_sentinel_safe,
)

logger = logging.getLogger(__name__)

_SCALE_BLOCK = 32
#: Largest per-rank capacity whose one-sided kernel reserves SMs for a
#: concurrent side-stream shared expert without deadlock.
CONCURRENT_SHARED_MAX_TOKENS = 128

_CANONICAL_BUCKETS = (
    1,
    2,
    4,
    8,
    16,
    24,
    32,
    48,
    64,
    80,
    96,
    128,
    160,
    192,
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
    8192,
)
#: Hard upper bound of the Blackwell GenPhase engine (tokens per rank).
MAX_SUPPORTED_TOKENS = _CANONICAL_BUCKETS[-1]

# (low_capacity, high_capacity, reserved_sms) for concurrent shared overlap.
# Small buckets keep 16 SMs so TP-sharded shared GEMMs can overlap routed work;
# 64..128 only need 4 SMs for the lighter tail.
_SM_RESERVATIONS = (
    (1, 48, 16),
    (64, CONCURRENT_SHARED_MAX_TOKENS, 4),
)

_ENGINE_KNOBS = (
    (1, 32, {"combine_reduce_threads": 32}),
    (24, 48, {"just_in_time_claims": True}),
    (33, 96, {"combine_reduce_threads": 64}),
    (128, 256, {"dispatch_protocol": "pull", "combine_protocol": "counter"}),
    (128, 128, {"combine_reduce_threads": 128, "pull_warps": 0}),
    (384, 384, {"just_in_time_claims": True}),
    (384, MAX_SUPPORTED_TOKENS, {"dispatch_protocol": "pull"}),
)

_JOINT_PROJ_MAX_ROWS = 128
# Compiled RankAndStage kernel geometry (num_experts, hidden, top_k).
_JOINT_PROJ_GEOMETRY = (896, 3584, 16)

_runners: dict[tuple, KimiOneSidedMegaMoERunner] = {}
_BUCKET_WORKSPACE_CLS: type | None = None


def _round_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _frontend():
    from tokenspeed_kernel.thirdparty.flashinfer.k3_onesided_engine.frontend import (
        genphase,
    )

    return genphase


def _comm():
    from tokenspeed_kernel.thirdparty.flashinfer.k3_onesided_engine.frontend import (
        comm,
    )

    return comm


@dataclass(slots=True)
class KimiOneSidedWeights:
    """Prepared block-major MXFP4 routed legs for this rank's local experts."""

    fc1: tuple
    fc2: tuple


def prepare_kimi_onesided_mega_moe_weights(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
) -> KimiOneSidedWeights:
    """Convert one rank's checkpoint MXFP4 experts to block-major GenPhase layout.

    Args:
        w13: Packed E2M1 ``[experts, 2 * intermediate, hidden // 2]`` uint8,
            gate rows first.
        w13_scale: E8M0 bytes ``[experts, 2 * intermediate, hidden // 32]``.
        w2: Packed E2M1 ``[experts, hidden, intermediate // 2]`` uint8.
        w2_scale: E8M0 bytes ``[experts, hidden, intermediate // 32]``.

    Returns:
        :class:`KimiOneSidedWeights` holding transformed FC1 and FC2 legs.
    """
    experts, hidden_size, packed_intermediate_size = w2.shape
    intermediate_size = packed_intermediate_size * 2
    expected = (
        (w13, (experts, 2 * intermediate_size, hidden_size // 2)),
        (w13_scale, (experts, 2 * intermediate_size, hidden_size // _SCALE_BLOCK)),
        (w2, (experts, hidden_size, intermediate_size // 2)),
        (w2_scale, (experts, hidden_size, intermediate_size // _SCALE_BLOCK)),
    )
    for tensor, shape in expected:
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != torch.uint8
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 16
        ):
            raise ValueError(
                "Kimi OneSided MegaMoE expert tensors must be contiguous, "
                f"16-byte-aligned CUDA uint8 of shape {shape}; "
                f"got {tuple(tensor.shape)} {tensor.dtype}"
            )
    frontend = _frontend()
    fc1, fc2 = frontend.preprocess_genphase_prequantized_weights(
        w13,
        w2,
        w13_scale.view(torch.float8_e8m0fnu),
        w2_scale.view(torch.float8_e8m0fnu),
        quant_kind="mxfp4_mxfp8",
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        weight_layout="blockmajor",
    )
    return KimiOneSidedWeights(fc1=fc1, fc2=fc2)


def load_kimi_onesided_shard(
    param: torch.nn.Parameter,
    loaded_weight: torch.Tensor,
    shard_id: str,
    local_expert_id: int,
    *,
    rows: int,
    columns: int,
    is_scale: bool,
    is_fc1: bool,
) -> None:
    """Copy one checkpoint shard into an existing block-major parameter.

    Rows and columns describe one expert before interleaving, in packed bytes.
    Only EP is supported. A partial gate or up update leaves its sibling intact.
    """
    if shard_id not in (("w1", "w3", "w13") if is_fc1 else ("w2",)):
        raise ValueError(f"Unexpected K3 expert shard {shard_id}")
    if shard_id == "w13":
        if loaded_weight.shape != (rows, columns):
            raise ValueError(f"Expected fused K3 shard of shape {(rows, columns)}")
        for name, half in zip(("w1", "w3"), loaded_weight.chunk(2), strict=True):
            load_kimi_onesided_shard(
                param,
                half,
                name,
                local_expert_id,
                rows=rows,
                columns=columns,
                is_scale=is_scale,
                is_fc1=True,
            )
        return
    expected = (rows // 2 if is_fc1 else rows, columns)
    if loaded_weight.shape != expected or loaded_weight.dtype not in (
        torch.uint8,
        param.dtype,
    ):
        raise ValueError(f"Expected packed K3 {shard_id} bytes of shape {expected}")
    source = loaded_weight.contiguous().view(torch.uint8)
    # The K-major weight view transposes the two physical dimensions.
    target = param.data[local_expert_id].view(torch.uint8)
    if not is_scale:
        target = target.T
    # Both layouts use 128-row blocks. Gate and up alternate every 16
    # rows. Scale atoms transpose the four 32-row groups and their lanes.
    width = 4 if is_scale else 64
    blocks = rows // 128
    stripes = 1 if is_fc1 else 2
    src = source.view(blocks, 4, stripes, 16, columns // width, width)
    dst = target.view(blocks, columns // width, 4, 2, 16, width)
    if is_scale:
        dst = dst.view(blocks, columns // width, 2, 16, 4, width).permute(
            0, 1, 4, 2, 3, 5
        )
    if is_fc1:
        dst = dst.narrow(3, int(shard_id == "w3"), 1)
    dst.copy_(src.permute(0, 4, 1, 2, 3, 5))


def _canonical_top(max_tokens: int) -> int:
    if max_tokens < 1:
        raise ValueError(
            f"Kimi OneSided MegaMoE requires max_tokens >= 1, got {max_tokens}"
        )
    if max_tokens > MAX_SUPPORTED_TOKENS:
        raise ValueError(
            f"Kimi OneSided MegaMoE supports at most {MAX_SUPPORTED_TOKENS} tokens "
            f"per rank, got {max_tokens}. Lower --chunked-prefill-size to <= "
            f"{MAX_SUPPORTED_TOKENS} or set "
            "TOKENSPEED_KERNEL_OVERRIDE_MOE_APPLY="
            "flashinfer_mxfp4_situ_mega_moe_apply."
        )
    return next(c for c in _CANONICAL_BUCKETS if c >= max_tokens)


def _select_capacity(tokens: int, capacities: tuple[int, ...]) -> int:
    # All ranks use the same maximum, including ranks with no local rows.
    for capacity in capacities:
        if tokens <= capacity:
            return capacity
    raise ValueError(f"Step needs {tokens} rows, prepared at most {capacities[-1]}")


def _bucket_plan(
    max_tokens: int,
    *,
    num_sms: int,
) -> tuple[tuple[int, ...], tuple[dict | None, ...]]:
    top = _canonical_top(max_tokens)
    capacities = tuple(c for c in _CANONICAL_BUCKETS if c <= top)
    bands = []
    for capacity in capacities:
        overrides: dict = {}
        for low, high, band in _ENGINE_KNOBS:
            if low <= capacity <= high:
                overrides.update(band)
        for low, high, reserved in _SM_RESERVATIONS:
            if low <= capacity <= high:
                overrides["max_sm_count"] = num_sms - reserved
        bands.append(overrides or None)
    return capacities, tuple(bands)


def _share_onesided_layouts(
    entries: list[tuple[object, object]],
) -> dict[str, object]:
    """Overlay per-bucket local scratch and counter-combine symmetric storage.

    Safety invariants across consecutive launches of arbitrary buckets:
    - Local ``tail_reset`` regions stay at their original offsets ``[0, tail)``,
      preserving small-batch cache-line placement; each launch zeroes its own
      leading span before exiting on the same CUDA stream.
    - Local persistent regions (``zero_on_first_allocate`` state and seeded
      ``gather_index`` planes) get disjoint per-bucket offsets after
      ``max_local_tail``, except that overlaid Counter-combine buckets share
      one ``sentinel_control_region`` (epoch/landing-set) and one
      ``tail_barrier.phase_counter_region`` so consecutive launches across
      different Counter buckets strictly alternate Set 0 / Set 1 in lockstep.
    - Local ``data`` scratch regions (``fc1_output``, ``fc1_token_pool``, etc.)
      overlay one shared span sized for the largest bucket.
    - Symmetric workspaces of Sentinel-combine buckets (no all-rank tail
      barrier and/or ``0xFF``-armed landing regions) receive disjoint sub-slices
      of the single root symmetric allocation with unmodified layouts.
    - Symmetric workspaces of Pull-dispatch + Counter-combine buckets (all end
      with an all-rank ``SetNvlinkBarrier`` and maintain the same
      ``topk_ready`` clear/signal protocol) share one overlaid double-buffered
      sub-slice: ``tail_reset`` stays at ``[0, tail)``, the shared epoch domain
      shares one ``tail_barrier.signal_region`` and one ``topk_ready_region``
      (so Set 0/1 alternation and previous-round ``topk_ready`` clearing stay
      consistent across bucket transitions), Sentinel-armed inboxes stay
      disjoint per bucket, and large ``data`` regions
      (``pre_reduced_activation``, etc.) overlay one max-sized span.
    """
    isolated_indices: list[int] = []
    overlaid_indices: list[int] = []
    for idx, (cfg, kernel) in enumerate(entries):
        if (
            cfg.combine_protocol == "counter"
            and cfg.dispatch_protocol == "pull"
            and not getattr(cfg, "pull_walk_dedup", False)
            and getattr(kernel, "tail_barrier", None) is not None
        ):
            overlaid_indices.append(idx)
        else:
            isolated_indices.append(idx)
    overlaid_set = set(overlaid_indices)

    # --- Local workspace layout ---
    max_local_tail = max(
        (int(k._device_workspace.tail_reset_bytes("local")) for _, k in entries),
        default=0,
    )
    local_private_cursor = _round_up(max_local_tail, 128)

    # Overlaid counter-combine buckets share one local epoch/phase state so
    # switching buckets strictly alternates Set 0 / Set 1 of the shared slab.
    shared_overlaid_local_offsets: dict[str, int] = {}
    if overlaid_indices:
        ref_kernel = entries[overlaid_indices[0]][1]
        ref_ws = ref_kernel._device_workspace
        for name in (
            ref_kernel.token_comm.sentinel_control_region,
            ref_kernel.tail_barrier.phase_counter_region,
        ):
            if any(r.name == name for r in ref_ws.regions("local")):
                align = max(
                    entries[i][1]._device_workspace.byte_alignment(name)
                    for i in overlaid_indices
                )
                nbytes = max(
                    entries[i][1]._device_workspace.nbytes(name)
                    for i in overlaid_indices
                )
                local_private_cursor = _round_up(local_private_cursor, align)
                shared_overlaid_local_offsets[name] = local_private_cursor
                local_private_cursor += nbytes

    local_new_offsets: list[dict[str, int]] = []
    for idx, (cfg, kernel) in enumerate(entries):
        ws = kernel._device_workspace
        offsets: dict[str, int] = {}
        if idx in overlaid_set:
            offsets.update(shared_overlaid_local_offsets)
        private_names = {
            r.name for r in ws.regions("local") if r.reset == "zero_on_first_allocate"
        }
        if cfg.gather_padding_spread:
            private_names.add(kernel.token_comm.gather_index_region)
        if getattr(cfg, "resolved_die_local_weights", False):
            private_names.add(kernel.scheduler.sm_die_table_region)
        for r in sorted(ws.regions("local"), key=lambda r: ws.offset(r.name)):
            if r.name not in private_names or r.name in offsets:
                continue
            local_private_cursor = _round_up(
                local_private_cursor, ws.byte_alignment(r.name)
            )
            offsets[r.name] = local_private_cursor
            local_private_cursor += ws.nbytes(r.name)
        local_new_offsets.append(offsets)

    shared_local_data_start = _round_up(local_private_cursor, 128)
    total_local_bytes = shared_local_data_start
    for (_, kernel), new_offsets in zip(entries, local_new_offsets, strict=True):
        ws = kernel._device_workspace
        cursor = shared_local_data_start
        for r in sorted(ws.regions("local"), key=lambda r: ws.offset(r.name)):
            if r.reset != "data" or r.name in new_offsets:
                continue
            cursor = _round_up(cursor, ws.byte_alignment(r.name))
            new_offsets[r.name] = cursor
            cursor += ws.nbytes(r.name)
        total_local_bytes = max(total_local_bytes, _round_up(cursor, 128))

    for (_, kernel), new_offsets in zip(entries, local_new_offsets, strict=True):
        ws = kernel._device_workspace
        for name, off in new_offsets.items():
            ws._offset[name] = off
        ws._total["local"] = total_local_bytes
        ws._zero_leading["local"] = shared_local_data_start

    # --- Shared symmetric workspace layout ---
    shared_cursor = 0
    bucket_shared_spans: dict[int, tuple[int, int]] = {}
    for idx in isolated_indices:
        _, kernel = entries[idx]
        span_bytes = 2 * int(kernel.shared_set_bytes)
        shared_cursor = _round_up(shared_cursor, 4096)
        bucket_shared_spans[idx] = (shared_cursor, shared_cursor + span_bytes)
        shared_cursor += span_bytes

    if overlaid_indices:
        max_shared_tail = max(
            (
                int(entries[idx][1]._device_workspace.tail_reset_bytes("shared"))
                for idx in overlaid_indices
            ),
            default=0,
        )
        shared_private_cursor = _round_up(max_shared_tail, 128)
        ref_kernel = entries[overlaid_indices[0]][1]
        ref_ws = ref_kernel._device_workspace
        shared_overlaid_sym_offsets: dict[str, int] = {}
        for name in (
            ref_kernel.tail_barrier.signal_region,
            ref_kernel.token_comm.topk_ready_region,
        ):
            if any(r.name == name for r in ref_ws.regions("shared")):
                align = max(
                    entries[i][1]._device_workspace.byte_alignment(name)
                    for i in overlaid_indices
                )
                nbytes = max(
                    entries[i][1]._device_workspace.nbytes(name)
                    for i in overlaid_indices
                )
                shared_private_cursor = _round_up(shared_private_cursor, align)
                shared_overlaid_sym_offsets[name] = shared_private_cursor
                shared_private_cursor += nbytes

        shared_new_offsets: dict[int, dict[str, int]] = {}
        for idx in overlaid_indices:
            _, kernel = entries[idx]
            ws = kernel._device_workspace
            offsets = dict(shared_overlaid_sym_offsets)
            private_names = {
                r.name
                for r in ws.regions("shared")
                if r.reset == "zero_on_first_allocate"
            }
            # Sentinel-armed inboxes (e.g. topk_index_inbox, topk_count_inbox)
            # stay disjoint per bucket so 0xFF arming is never disturbed.
            private_names.update(kernel.sentinel_landing_regions)
            for r in sorted(ws.regions("shared"), key=lambda r: ws.offset(r.name)):
                if r.name not in private_names or r.name in offsets:
                    continue
                shared_private_cursor = _round_up(
                    shared_private_cursor, ws.byte_alignment(r.name)
                )
                offsets[r.name] = shared_private_cursor
                shared_private_cursor += ws.nbytes(r.name)
            shared_new_offsets[idx] = offsets

        shared_data_start = _round_up(shared_private_cursor, 128)
        max_set_end = shared_data_start
        data_row_lcm = 4096
        for idx in overlaid_indices:
            _, kernel = entries[idx]
            ws = kernel._device_workspace
            new_offsets = shared_new_offsets[idx]
            cursor = shared_data_start
            for r in sorted(ws.regions("shared"), key=lambda r: ws.offset(r.name)):
                if r.reset != "data" or r.name in new_offsets:
                    continue
                cursor = _round_up(cursor, ws.byte_alignment(r.name))
                new_offsets[r.name] = cursor
                cursor += ws.nbytes(r.name)
            max_set_end = max(max_set_end, cursor)
            data_row_bytes = (
                int(kernel.token_comm.plain_activation_row_elements)
                * int(kernel.token_comm.activation_dtype.width)
                // 8
            )
            data_row_lcm = math.lcm(data_row_lcm, data_row_bytes)

        unified_set_bytes = _round_up(max_set_end, data_row_lcm)
        for idx in overlaid_indices:
            _, kernel = entries[idx]
            ws = kernel._device_workspace
            for name, off in shared_new_offsets[idx].items():
                ws._offset[name] = off
            ws._total["shared"] = unified_set_bytes
            ws._zero_leading["shared"] = shared_data_start
            data_row_bytes = (
                int(kernel.token_comm.plain_activation_row_elements)
                * int(kernel.token_comm.activation_dtype.width)
                // 8
            )
            kernel.shared_set_bytes = unified_set_bytes
            kernel.token_comm.shared_set_bytes = unified_set_bytes
            kernel.gather_set_row_offset = unified_set_bytes // data_row_bytes

        shared_cursor = _round_up(shared_cursor, 4096)
        overlaid_span = (shared_cursor, shared_cursor + 2 * unified_set_bytes)
        for idx in overlaid_indices:
            bucket_shared_spans[idx] = overlaid_span
        shared_cursor += 2 * unified_set_bytes

    total_shared_bytes = _round_up(max(shared_cursor, 1), 128)
    return {
        "total_local_bytes": total_local_bytes,
        "total_shared_bytes": total_shared_bytes,
        "bucket_shared_spans": bucket_shared_spans,
    }


def _slice_sym_tensor(root: torch.Tensor, start: int, end: int) -> torch.Tensor:
    view = root[start:end]
    view._mega_sym_root = root._mega_sym_root
    if hasattr(root, "_mega_symm_handle"):
        view._mega_symm_handle = root._mega_symm_handle
    return view


class _SharedOneSidedBuffers:
    """Backing staging, local scratch, and symmetric storage shared by all buckets."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        entries: list[tuple[object, object]],
        layout: dict[str, object],
        device: torch.device,
    ) -> None:
        max_cfg = entries[-1][0]
        max_padded = max(int(cfg.padded_tokens_per_rank) for cfg, _ in entries)
        sf_cols_set = {
            int(k.token_comm.plain_activation_sf_row_elements) for _, k in entries
        }
        if len(sf_cols_set) != 1:
            raise ValueError(
                f"Expected uniform activation SF column width across buckets, got {sf_cols_set}"
            )
        self.sf_cols = next(iter(sf_cols_set))
        self.device = device
        self.process_group = group

        self.topk_idx = torch.full(
            (max_padded, max_cfg.num_topk), -1, dtype=torch.int32, device=device
        )
        if self.topk_idx.data_ptr() % 16 != 0:
            raise RuntimeError("routing index tensor must be 16-byte aligned.")
        self.output_activation = torch.zeros(
            (max_padded, max_cfg.hidden), dtype=torch.bfloat16, device=device
        )
        # Single local workspace shared across all buckets.
        total_local_bytes = int(layout["total_local_bytes"])
        self.local_workspace = torch.zeros(
            (max(total_local_bytes, 1),), dtype=torch.uint8, device=device
        )
        self._entries = entries
        self._layout = layout
        self._max_padded = max_padded
        self._allocate_symmetric()

    def _allocate_symmetric(self) -> None:
        comm = _comm()
        entries, layout = self._entries, self._layout
        max_cfg = entries[-1][0]
        max_padded = self._max_padded
        group = self.process_group
        # Single symmetric allocation for x, x_sf, and topk_weights (1 rendezvous).
        staging = comm.sym_zeros_views(
            (
                ((max_padded, max_cfg.hidden), max_cfg.torch_act_data_dtype),
                ((max_padded, self.sf_cols), max_cfg.torch_act_sf_dtype),
                ((max_padded, max_cfg.num_topk), torch.float32),
            ),
            group,
        )
        self.x, self.x_sf, self.topk_weights = staging
        self.staging_base, self.staging_peer_offsets = comm.compute_peer_offsets(
            self.x, max_cfg.world_size
        )

        # Single symmetric workspace shared across all buckets (2nd rendezvous).
        total_shared_bytes = int(layout["total_shared_bytes"])
        self.shared_workspace_root = comm.sym_zeros(
            (total_shared_bytes,), torch.uint8, group
        )
        if (
            self.local_workspace.data_ptr() % 128 != 0
            or self.shared_workspace_root.data_ptr() % 128 != 0
        ):
            raise RuntimeError("block-scaled mega workspaces must be 128-byte aligned.")

        # Seed per-bucket local gather_index planes and arm 0xFF Sentinel landing regions.
        spans: dict[int, tuple[int, int]] = layout["bucket_shared_spans"]
        armed_any = False
        for idx, (cfg, kernel) in enumerate(entries):
            ws = kernel._device_workspace
            if cfg.gather_padding_spread:
                region = kernel.token_comm.gather_index_region
                start = ws.offset(region)
                gather_index = self.local_workspace[
                    start : start + ws.nbytes(region)
                ].view(torch.int32)
                dense_rows = cfg.world_size * cfg.padded_tokens_per_rank
                torch.remainder(
                    torch.arange(
                        gather_index.numel(),
                        dtype=torch.int32,
                        device=gather_index.device,
                    ),
                    dense_rows,
                    out=gather_index,
                )
            if kernel.sentinel_landing_regions:
                armed_any = True
                span_start, span_end = spans[idx]
                sub_shared = self.shared_workspace_root[span_start:span_end]
                set_bytes = int(kernel.shared_set_bytes)
                for landing_set in range(2):
                    for region in kernel.sentinel_landing_regions:
                        rstart = landing_set * set_bytes + ws.offset(region)
                        sub_shared[rstart : rstart + ws.nbytes(region)].fill_(0xFF)
        if armed_any and not comm._no_dist():
            torch.cuda.synchronize()
            dist.barrier(group=group)

    def release_symmetric(self) -> None:
        for tensor in (
            self.x,
            self.x_sf,
            self.topk_weights,
            self.shared_workspace_root,
        ):
            _comm().free_sym_tensor(tensor)
        self.x = self.x_sf = self.topk_weights = self.shared_workspace_root = None

    def restore_symmetric(self) -> None:
        # New peer buffers start at epoch zero. Reset local barriers and seed
        # gather indices again without changing any CPU-backed storage address.
        self.local_workspace.zero_()
        self.topk_idx.fill_(-1)
        self.output_activation.zero_()
        self._allocate_symmetric()

    def destroy(self) -> None:
        self.local_workspace = None
        self.topk_idx = None
        self.output_activation = None


def _bucket_workspace_cls() -> type:
    """Lazily define and cache the shared-backing workspace subclass once."""
    global _BUCKET_WORKSPACE_CLS
    if _BUCKET_WORKSPACE_CLS is not None:
        return _BUCKET_WORKSPACE_CLS
    frontend = _frontend()
    comm = _comm()
    base_cls = frontend.Sm100GenphaseSymmBuffer

    class _BucketWorkspace(base_cls):
        def __init__(
            self,
            config: object,
            kernel: object,
            buffers: _SharedOneSidedBuffers,
            shared_span: tuple[int, int],
            group: dist.ProcessGroup,
        ) -> None:
            self.config = config
            self.process_group = group
            self.device = buffers.device
            self.kernel = kernel
            self.sf_cols = buffers.sf_cols
            self._compiled = None
            self._shared_span = shared_span
            self.bind_buffers(buffers)

        def bind_buffers(self, buffers: _SharedOneSidedBuffers) -> None:
            config, kernel = self.config, self.kernel
            shared_span = self._shared_span
            padded = int(config.padded_tokens_per_rank)
            self.x = buffers.x[:padded]
            self.x_sf = buffers.x_sf[:padded]
            self.topk_weights = buffers.topk_weights[:padded]
            self.topk_idx = buffers.topk_idx[:padded]
            self.output_activation = buffers.output_activation[:padded]
            self.fc1_alpha = self.fc2_alpha = self.fc1_norm_const = None
            self.local_workspace = buffers.local_workspace
            start, end = shared_span
            self.shared_workspace = _slice_sym_tensor(
                buffers.shared_workspace_root, start, end
            )
            self._symmetric_base, self._peer_offsets = comm.compute_peer_offsets(
                self.shared_workspace, config.world_size
            )
            self._staging_base = buffers.staging_base
            self._staging_peer_offsets = buffers.staging_peer_offsets
            ws = kernel._device_workspace
            region = kernel.pre_reduced_activation_region
            rstart = ws.offset(region)
            rend = rstart + ws.nbytes(region)
            self._pre_reduced_activation = self.shared_workspace[rstart:rend].view(
                padded,
                getattr(kernel, "combine_slots_per_token", config.num_topk),
                -1,
            )
            self._pre_reduced_activation_sf = None
            self._launch_key = None
            self._launch_kwargs = None
            self._launch_weights = None
            self._staged_tokens = None
            self._destroyed = False

        def unbind_buffers(self) -> None:
            # Compiled code takes addresses and peer offsets at launch. Drop
            # every DLPack binding before freeing the symmetric roots.
            self._launch_key = None
            self._launch_kwargs = None
            self._launch_weights = None
            self._pre_reduced_activation = None
            self._pre_reduced_activation_sf = None
            self.x = self.x_sf = self.topk_weights = None
            self.shared_workspace = self.local_workspace = None
            self.topk_idx = self.output_activation = None
            self._destroyed = True

        def destroy(self) -> None:
            self.unbind_buffers()
            self._compiled = None

    _BUCKET_WORKSPACE_CLS = _BucketWorkspace
    return _BucketWorkspace


def _make_bucket_workspace(
    config: object,
    kernel: object,
    buffers: _SharedOneSidedBuffers,
    shared_span: tuple[int, int],
    group: dist.ProcessGroup,
) -> object:
    """Create a GenPhase workspace view backed by :class:`_SharedOneSidedBuffers`."""
    return _bucket_workspace_cls()(config, kernel, buffers, shared_span, group)


class KimiOneSidedMegaMoERunner:
    """Bucketed one-sided GenPhase workspaces shared across matching MoE layers."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        top_k: int,
        situ_beta: float,
        situ_linear_beta: float,
        max_tokens: int,
        weights: KimiOneSidedWeights,
    ) -> None:
        comm = _comm()
        frontend = _frontend()
        comm.ensure_not_capturing("one-sided GenPhase workspace allocation")
        frontend.Sm100GenphaseSymmBuffer._require_device()

        self.group = group
        self.world_size = dist.get_world_size(group)
        if self.world_size < 2:
            raise ValueError(
                f"One-sided MegaMoE requires EP > 1, got {self.world_size}"
            )
        self.rank = dist.get_rank(group)
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.top_k = top_k

        device = torch.device("cuda", torch.cuda.current_device())
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        num_sms = sms - sms % 2
        max_reserved = max(r for _, _, r in _SM_RESERVATIONS)
        if num_sms < max_reserved + 2:
            raise ValueError("Not enough SMs for concurrent K3 shared experts")

        self._quant = load_quant_module(group)
        self.joint_rows = (
            _JOINT_PROJ_MAX_ROWS
            if (num_experts, hidden_size, top_k) == _JOINT_PROJ_GEOMETRY
            else 0
        )
        capacities, knobs = _bucket_plan(max_tokens, num_sms=num_sms)
        self.capacities = capacities

        configs = []
        for capacity, overrides in zip(capacities, knobs, strict=True):
            fields = frontend.nvlink_one_sided_tiling(
                capacity, self.world_size, num_experts, top_k
            )
            ov = dict(overrides) if overrides else {}
            fields.update(ov)
            if (
                "dispatch_protocol" not in ov
                and fields["dispatch_protocol"] == "pull"
                and fields["combine_protocol"] != "counter"
            ):
                fields["dispatch_protocol"] = "counter"
            if "dispatch_rounds" not in ov:
                both_counter = (
                    fields["dispatch_protocol"]
                    == fields["combine_protocol"]
                    == "counter"
                )
                fields["dispatch_rounds"] = (
                    frontend.counter_dispatch_rounds(
                        capacity, self.world_size, num_experts
                    )
                    if both_counter
                    else 1
                )
            configs.append(
                frontend.Sm100GenphaseMoeConfig(
                    num_total_experts=num_experts,
                    max_tokens_per_rank=capacity,
                    num_topk=top_k,
                    hidden=hidden_size,
                    intermediate=intermediate_size,
                    rank=self.rank,
                    world_size=self.world_size,
                    quant_kind="mxfp4_mxfp8",
                    weight_layout="blockmajor",
                    activation="situ",
                    situ_beta=float(situ_beta),
                    situ_linear_beta=float(situ_linear_beta),
                    gate_up_clamp=None,
                    die_local_weights=False,
                    reduce_topk_in_kernel=False,
                    shared_expert=None,
                    apply_routing_weights_before_fc2=False,
                    **fields,
                )
            )

        proposal = []
        for config in configs:
            item = dataclasses.asdict(config)
            item.pop("rank")
            proposal.append(item)
        proposals = [None] * self.world_size
        dist.all_gather_object(proposals, proposal, group=group)
        if any(other != proposal for other in proposals):
            raise ValueError("Kimi OneSided MegaMoE configurations differ across ranks")

        entries = [
            (config, frontend.Sm100GenphaseSymmBuffer._build_kernel(config))
            for config in configs
        ]
        layout = _share_onesided_layouts(entries)
        self._released = False
        self._closed = False
        self._shared_buffers = _SharedOneSidedBuffers(group, entries, layout, device)
        spans: dict[int, tuple[int, int]] = layout["bucket_shared_spans"]
        self.workspaces: dict[int, object] = {
            capacity: _make_bucket_workspace(
                config, kernel, self._shared_buffers, spans[idx], group
            )
            for idx, (capacity, (config, kernel)) in enumerate(
                zip(capacities, entries, strict=True)
            )
        }
        logger.info(
            f"Kimi OneSided MegaMoE prepared {len(capacities)} buckets up to "
            f"{capacities[-1]} tokens/rank: "
            f"{self._shared_buffers.local_workspace.numel() / 2**20:.0f} MiB local, "
            f"{self._shared_buffers.shared_workspace_root.numel() / 2**20:.0f} MiB "
            f"shared with peers (concurrent shared up to "
            f"{CONCURRENT_SHARED_MAX_TOKENS}, device SMs={num_sms})"
        )

        # Warm up every bucket and the Triton live-request route mask before
        # CUDA graph capture so serving triggers zero JIT compilation.
        row = torch.zeros(1, hidden_size, dtype=torch.bfloat16, device=device)
        ids = torch.full((1, top_k), -1, dtype=torch.int32, device=device)
        scores = torch.zeros(1, top_k, dtype=torch.float32, device=device)
        live_probe = torch.tensor([1, 1], dtype=torch.int32, device=device)
        torch.cuda.synchronize()
        dist.barrier(group=group)
        for index, capacity in enumerate(capacities):
            self.run(
                row,
                ids,
                scores,
                weights,
                capacity,
                live_requests=live_probe if index == 0 else None,
            )
        torch.cuda.synchronize()
        dist.barrier(group=group)

    def _bucket_capacity(self, max_tokens: int) -> int:
        return _select_capacity(max(1, int(max_tokens)), self.capacities)

    def input_buffers(
        self, tokens: int, max_tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return activation, scale, expert-ID and route-weight views for producers."""
        if self._released:
            raise RuntimeError("One-sided MegaMoE workspace is released")
        ws = self.workspaces[self._bucket_capacity(max_tokens)]
        return (
            ws.x[:tokens],
            ws.x_sf[:tokens],
            ws.topk_idx[:tokens],
            ws.topk_weights[:tokens],
        )

    # Return the owner itself as the factory. Cached layer references stay
    # valid when the runtime rebuilds communication storage before recapture.
    __call__ = input_buffers

    def stage_joint(self, x, packed_weight, correction_bias, inputs, routing):
        """Project router and latent rows together and write the runner's staging views."""
        rows = x.shape[0]
        expected_out = self.num_experts + self.hidden_size
        if rows > self.joint_rows or packed_weight.shape != (expected_out, x.shape[1]):
            raise ValueError("Invalid K3 joint projection shape")
        projected = torch.mm(x, packed_weight.T, out_dtype=torch.float32)
        activation, scales = inputs
        scores, ids = routing
        self._quant.rank_and_stage(
            projected,
            correction_bias,
            scores,
            ids,
            activation.view(torch.uint8),
            scales.view(torch.int32),
        )
        return inputs

    def run(
        self,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        weights: KimiOneSidedWeights,
        max_tokens: int,
        live_requests: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one-sided dispatch, MXFP4 SiTU experts, and combine."""
        if self._released:
            raise RuntimeError("One-sided MegaMoE workspace is released")
        staged = isinstance(x, tuple)
        if topk_weights.dtype != torch.float32 or (
            not staged and x.dtype != torch.bfloat16
        ):
            raise TypeError(
                "Expected BF16 or staged MXFP8 inputs and FP32 route weights"
            )
        tokens = x[0].shape[0] if staged else x.shape[0]
        if tokens > max_tokens:
            raise ValueError(
                f"Kimi OneSided MegaMoE got {tokens} rows for a step of {max_tokens}"
            )
        capacity = self._bucket_capacity(max_tokens)
        ws = self.workspaces[capacity]

        if tokens:
            for target, source in (
                (ws.topk_idx[:tokens], topk_ids),
                (ws.topk_weights[:tokens], topk_weights),
            ):
                if not (
                    target.data_ptr() == source.data_ptr()
                    and target.dtype == source.dtype
                    and target.stride() == source.stride()
                ):
                    target.copy_(source)

        if live_requests is None:
            if tokens < ws.topk_idx.shape[0]:
                ws.topk_idx[tokens:].fill_(-1)
        else:
            from tokenspeed_kernel.ops.moe._triton.row_mask import mask_padded_routes

            mask_padded_routes(ws.topk_idx, tokens, live_requests)

        if staged:
            # Only the selected plan's own views can bypass quantization.
            for tensor, target in zip(
                x, (ws.x[:tokens], ws.x_sf[:tokens]), strict=True
            ):
                if (
                    tensor.data_ptr() != target.data_ptr()
                    or tensor.shape != target.shape
                    or tensor.dtype != target.dtype
                    or tensor.stride() != target.stride()
                    or tensor.device != target.device
                ):
                    raise ValueError(
                        "Staged MXFP8 must alias the active K3 input buffers"
                    )
        elif tokens:
            x_fp8 = ws.x[:tokens].view(torch.uint8)
            x_sf_i32 = ws.x_sf[:tokens].view(torch.uint8).view(torch.int32)
            quant_mxfp8_sentinel_safe(x, x_fp8, x_sf_i32)

        ws.note_staged_tokens(tokens)
        ws.launch(weights.fc1, weights.fc2, shared_legs=None)
        return ws.output_activation[:tokens]

    def release(self) -> None:
        """Fence peer readers collectively and release communication buffers."""
        if self._released:
            return
        _comm().ensure_not_capturing("one-sided GenPhase workspace free")
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        for ws in self.workspaces.values():
            ws.unbind_buffers()
        self._shared_buffers.release_symmetric()
        self._released = True

    def restore(self) -> None:
        """Rebuild peer mappings before the runtime recaptures its graphs."""
        if self._closed or not self._released:
            return
        _comm().ensure_not_capturing("one-sided GenPhase workspace restore")
        try:
            self._shared_buffers.restore_symmetric()
            for ws in self.workspaces.values():
                ws.bind_buffers(self._shared_buffers)
        except BaseException:
            # A failed restore may already own one root or a few views.
            # Close and retry must both start from the released state.
            for ws in self.workspaces.values():
                ws.unbind_buffers()
            self._shared_buffers.release_symmetric()
            raise
        self._released = False

    def close(self) -> None:
        """Drop the shared runner on shutdown, including while asleep."""
        if self._closed:
            return
        self.release()
        for ws in self.workspaces.values():
            ws.destroy()
        self._shared_buffers.destroy()
        self._closed = True
        for key, value in list(_runners.items()):
            if value is self:
                _runners.pop(key, None)

    destroy = close


def get_kimi_onesided_mega_moe_runner(
    plan: dict, w: torch.nn.Module
) -> KimiOneSidedMegaMoERunner:
    """Return the shared one-sided runner for matching dimensions and EP group."""
    group = plan["process_group"]
    num_experts = w.num_experts
    hidden_size = w.hidden_size
    intermediate_size = w.intermediate_size
    top_k = w.top_k
    situ_beta = w.activation_situ_beta
    situ_linear_beta = w.activation_situ_linear_beta
    max_tokens = _canonical_top(max(1, int(get_autotune_max_num_tokens())))
    key = (
        id(group),
        torch.cuda.current_device(),
        num_experts,
        hidden_size,
        intermediate_size,
        top_k,
        situ_beta,
        situ_linear_beta,
        max_tokens,
    )
    runner = _runners.get(key)
    if runner is None:
        runner = _runners[key] = KimiOneSidedMegaMoERunner(
            group,
            num_experts,
            hidden_size,
            intermediate_size,
            top_k,
            situ_beta,
            situ_linear_beta,
            max_tokens,
            w._moe_backend_state,
        )
    return runner
