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

"""Projection collective dispatch with separately owned persistent workspaces."""

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
import torch.distributed as dist

from tokenspeed.runtime.distributed.mapping import Group
from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.utils.tensor import prepare_padded_rows

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.communication._cute_dsl.gemm_reduce_scatter import (
        GemmReduceScatterState,
    )

    from tokenspeed.runtime.distributed.comm_backend.base import CommBackend
    from tokenspeed.runtime.execution.workspace import WorkspacePool


# Minimum physical subgroup maximum for automatic fusion, independent of bucket.
# Other TP sizes keep ordinary dispatch; direct kernel calls remain available.
_FUSED_COL_TP_SIZES = (2, 4)
_FUSED_BF16_COL_MIN_ROWS = 32
_FUSED_FP8_COL_MIN_ROWS = 64
_FUSED_ROW_TP_SIZES = (2, 4)
_FUSED_BF16_ROW_MIN_ROWS = 64
_FUSED_FP8_ROW_MIN_ROWS = 64

logger = logging.getLogger(__name__)


def _fused_min_rows(kind: Literal["column", "row"], bf16: bool) -> int:
    if kind == "row":
        return _FUSED_BF16_ROW_MIN_ROWS if bf16 else _FUSED_FP8_ROW_MIN_ROWS
    return _FUSED_BF16_COL_MIN_ROWS if bf16 else _FUSED_FP8_COL_MIN_ROWS


@dataclass(frozen=True)
class ProjectionSpec:
    """Static layout and allocation bounds, identical on every subgroup peer.

    Sequential layers may share a prepared object with the same spec. Separate
    streams or concurrently executing models must prepare separate objects.
    Sizes are full (unsharded) widths; max_tokens is physical rows per owner.
    Weight dtype fixes native GEMM preparation and is part of the sharing key.

    Column and row projections take owner rows and return them complete. A
    gather projection returns every owner's rows through this rank's output
    shard, a scatter projection reduces every rank's partial of all rows into
    owner rows, and a transpose projection returns owner rows complete from
    every rank's output shard of all rows.
    """

    group: Group
    kind: Literal["column", "row", "gather", "scatter", "transpose"]
    input_size: int
    output_size: int
    max_tokens: int
    dtype: torch.dtype
    weight_dtype: torch.dtype
    device: torch.device

    @property
    def scratch_specs(self) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
        """Simultaneously live send, receive and GEMM buffers for this layout."""
        rows, size = self.max_tokens, len(self.group)
        # Send, receive and GEMM row widths; a transpose returns its send buffer.
        sent, received, projected = {
            "column": (self.input_size, self.output_size, self.input_size),
            "row": (self.input_size, self.input_size, self.output_size),
            "gather": (self.input_size, 0, self.input_size),
            "scatter": (0, 0, self.output_size),
            "transpose": (self.output_size, self.output_size, 0),
        }[self.kind]
        return (
            ((rows * sent,), self.dtype),
            ((rows * received,), self.dtype),
            ((size * rows, projected), self.dtype),
        )


class CopyEngineGather:
    """This rank's padded owner rows in symmetric memory, pulled by peers' copy engines.

    A gather writes the rows and passes a barrier before peers pull them. A
    second barrier, on the copy stream after this rank's pulls, passes once
    every peer has pulled; the gather joins it before returning, so the next
    gather may rewrite the rows.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        max_rows: int,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        from torch.distributed import _symmetric_memory as symm_mem

        self.rank = group.rank()
        self.rows = symm_mem.empty((max_rows, width), dtype=dtype, device=device)
        self.handle = symm_mem.rendezvous(self.rows, group.group_name)
        self.peer_rows = [
            self.handle.get_buffer(peer, self.rows.shape, dtype)
            for peer in range(group.size())
        ]
        self.stream = torch.cuda.Stream(device)

    def gather_mm(
        self,
        inputs: torch.Tensor,
        rows: int,
        weight: torch.Tensor,
        out: torch.Tensor,
        gathered: torch.Tensor,
    ) -> torch.Tensor:
        """``projection_gather_mm``, projecting each owner's rows as they land.

        The copy engine pulls peers' rows while this rank's rows project, so
        the SMs stay on the GEMMs.
        """
        from tokenspeed_kernel.ops.gemm import mm

        size = len(self.peer_rows)
        own = self.rows[:rows]
        own[: inputs.shape[0]].copy_(inputs)
        own[inputs.shape[0] :].zero_()
        self.handle.barrier(channel=0)
        main = torch.cuda.current_stream()
        self.stream.wait_stream(main)
        landed = []
        with torch.cuda.stream(self.stream):
            for step in range(1, size):
                peer = (self.rank + step) % size
                block = slice(peer * rows, (peer + 1) * rows)
                gathered[block].copy_(self.peer_rows[peer][:rows])
                event = torch.cuda.Event()
                event.record()
                landed.append((block, event))
            self.handle.barrier(channel=1)
        mm(own, weight, out=out[self.rank * rows : (self.rank + 1) * rows])
        for block, event in landed:
            main.wait_event(event)
            mm(gathered[block], weight, out=out[block])
        main.wait_stream(self.stream)
        return out


class OwnerRowStores:
    """Every owner's complete output rows in symmetric memory, which every
    rank's projection fills with its output shard.

    A projection waits, behind the GEMM of this rank's own rows, until every
    peer has reached it, so no peer still reads its previous rows; it then
    stores each owner's block straight into that owner's rows and passes a
    second barrier before returning this owner's rows.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        max_rows: int,
        width: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        from torch.distributed import _symmetric_memory as symm_mem

        self.rank = group.rank()
        self.rows = symm_mem.empty((max_rows, width), dtype=dtype, device=device)
        self.handle = symm_mem.rendezvous(self.rows, group.group_name)
        self.peer_rows = [
            self.handle.get_buffer(peer, self.rows.shape, dtype)
            for peer in range(group.size())
        ]
        self.stream = torch.cuda.Stream(device)

    def mm_to_owners(
        self, inputs: torch.Tensor, rows: int, weight: torch.Tensor
    ) -> torch.Tensor:
        """``projection_mm_to_owners`` with no exchange after the GEMMs.

        Returns this owner's rows, borrowed until the next projection.
        """
        from tokenspeed_kernel.ops.gemm import mm

        size, shard = len(self.peer_rows), weight.shape[0]
        columns = slice(self.rank * shard, (self.rank + 1) * shard)
        main = torch.cuda.current_stream()
        self.stream.wait_stream(main)
        with torch.cuda.stream(self.stream):
            self.handle.barrier(channel=0)
        for step in range(size):
            owner = (self.rank + step) % size
            first = owner * rows
            valid = max(0, min(rows, inputs.shape[0] - first))
            if step == 1:
                main.wait_stream(self.stream)
            if valid:
                mm(
                    inputs[first : first + valid],
                    weight,
                    out=self.peer_rows[owner][:valid, columns],
                )
        self.handle.barrier(channel=1)
        owned = self.rows[:rows]
        valid = max(0, min(rows, inputs.shape[0] - self.rank * rows))
        owned[valid:].zero_()
        return owned


class ProjectionWorkspace:
    """Own scratch tensors and native resources for one prepared projection.

    The backend installs eligible native resources during preparation. This
    object keeps their storage alive until collective teardown; dispatch and
    layout conversion belong to the backend. Sequential layers may share
    generic scratch across shapes while retaining separate native resources.
    Intermediate tensors borrow storage only for the current projection;
    consumers finish on the same stream before another projection reuses it.
    Independent preparations own separate allocations. Final inverse-A2A/RS
    outputs are caller-owned except fused BF16 TP4 columns; these and a
    transpose's owner rows are borrowed until the next projection. Destroy
    referencing CUDA graphs before close().
    """

    def __init__(
        self,
        spec: ProjectionSpec,
        backend: "CommBackend",
        scratch_pool: "WorkspacePool | None" = None,
    ):
        if (
            spec.kind not in ("column", "row", "gather", "scatter", "transpose")
            or len(spec.group) < 2
            or min(spec.input_size, spec.output_size, spec.max_tokens) <= 0
        ):
            raise ValueError("Invalid prepared projection dimensions")
        reduced = spec.kind in ("row", "scatter")
        width = spec.input_size if reduced else spec.output_size
        if width % len(spec.group):
            raise ValueError("Projection channel width must be divisible by TP")
        self.spec = spec
        self.backend = backend
        self.closed = False
        if scratch_pool is None:
            # env -> server_args -> comm_ops imports this module before envs
            # exists. Load the env-dependent allocator only at preparation.
            from tokenspeed.runtime.execution.workspace import WorkspacePool

            scratch_pool = WorkspacePool(spec.device, initial_nbytes=0)
            scratch_pool.allocate(*spec.scratch_specs)
            scratch_pool.freeze()
        if scratch_pool.device != spec.device or not scratch_pool.frozen:
            raise ValueError("Projection scratch must be frozen on the same device")
        # Projection retains these views until teardown. Keep their addresses
        # independent of the executor-managed global pool, which can be unfrozen
        # and grown during reconfiguration.
        self.scratch_pool: "WorkspacePool | None" = scratch_pool
        self.send, self.received, gemm = scratch_pool.allocate(*spec.scratch_specs)
        self.gathered = gemm if spec.kind in ("column", "gather") else None
        self.partial = gemm if reduced else None
        self.gather = None
        self.gather_quant = None
        self.a2a = None
        self.reduction = None
        self.fused_column = None
        self.fused_row = None
        self.copy_engine: CopyEngineGather | None = None
        self.gemm_reduce_scatter: "GemmReduceScatterState | None" = None
        self.owner_rows: OwnerRowStores | None = None

    def close(self) -> None:
        """Collectively release native resources and owned scratch references.

        Call on every subgroup rank after consumers finish and referencing CUDA
        graphs are destroyed, before process-group teardown. Repeated calls are
        harmless. Borrowed tensor views must also be dropped to reclaim storage;
        caller-owned final outputs remain valid.
        """
        if self.closed:
            return
        if self.spec.device.type == "cuda":
            torch.cuda.synchronize(self.spec.device)
        dist.barrier(group=pg_manager.get_device_process_group(self.spec.group))
        if self.fused_column is not None:
            self.fused_column.close()
            self.fused_column = None
        if self.fused_row is not None:
            self.fused_row.close()
            self.fused_row = None
        self.a2a = None
        self.copy_engine = None
        self.gemm_reduce_scatter = None
        self.owner_rows = None
        if self.gather is not None:
            self.gather.close()
            self.gather = self.gather_quant = None
        if self.reduction is not None:
            self.reduction.close()
            self.reduction = None
        self.send = self.received = self.gathered = self.partial = None
        self.scratch_pool = None
        self.closed = True


def prepare_projection_workspace(
    spec: ProjectionSpec,
    backend: "CommBackend",
    scratch_pool: "WorkspacePool | None",
) -> ProjectionWorkspace:
    """Allocate and warm model-owned scratch using backend's ordinary collectives."""
    workspace = ProjectionWorkspace(spec, backend, scratch_pool)
    _warmup_projection(workspace)
    return workspace


def _warmup_projection(workspace: ProjectionWorkspace) -> None:
    spec = workspace.spec
    backend = workspace.backend
    # Exercise the selected paths before capture, including optional fusion.
    # Generic backends use ordinary collectives; Auto may use native resources.
    # Scatters and transposes send nothing ahead of their GEMM.
    if spec.kind == "scatter":
        probe = workspace.partial[:1]
    elif spec.kind == "transpose":
        probe = workspace.send[: spec.output_size].view(1, spec.output_size)
    else:
        probe = workspace.send[: spec.input_size].view(1, spec.input_size)
    probe.zero_()
    if spec.kind == "transpose":
        local = probe.new_zeros(len(spec.group), spec.output_size // len(spec.group))
        backend.projection_all_to_all(local, 1, True, False, probe, workspace)
    elif spec.kind == "gather":
        backend.projection_all_gather(probe, 1, False, workspace)
    elif spec.kind == "scatter":
        partial = backend.acquire_projection_output(1, workspace)
        partial.zero_()
        backend.projection_reduce_scatter(partial, 1, workspace)
    elif spec.kind == "column":
        backend.projection_all_gather(probe, 1, False, workspace)
        backend.projection_all_gather(probe, 1, True, workspace)
        local = probe.new_zeros(len(spec.group), spec.output_size // len(spec.group))
        backend.projection_all_to_all(
            local, 1, True, False, probe.new_empty(1, spec.output_size), workspace
        )
    else:
        backend.projection_all_to_all(probe, 1, False, False, None, workspace)
        backend.projection_all_to_all(probe, 1, False, True, None, workspace)
        if (
            spec.dtype == torch.bfloat16
            and spec.input_size % (128 * len(spec.group)) == 0
        ):
            # Warm empty-owner FP8 exchange, including the ordinary fallback
            # used beyond native capacity. Both mask padding at capacity one.
            empty = probe[:0].to(torch.float8_e4m3fn)
            empty_scales = torch.ones(
                (0, spec.input_size // 128), dtype=torch.float32, device=spec.device
            )
            backend.projection_all_to_all(
                empty, 1, False, False, None, workspace, input_scales=empty_scales
            )
            if workspace.a2a is not None:
                projection_all_to_all(
                    empty,
                    1,
                    False,
                    False,
                    None,
                    workspace,
                    backend,
                    input_scales=empty_scales,
                )
        partial = backend.acquire_projection_output(1, workspace)
        partial.zero_()
        backend.projection_reduce_scatter(partial, 1, workspace)
    # Warm fallbacks even when all probes selected a small-message kernel.
    small = probe.new_zeros(len(spec.group), 1)
    backend.all_to_all_single(
        torch.empty_like(small),
        small,
        spec.group,
        output_split_sizes=None,
        input_split_sizes=None,
    )
    backend.all_gather_single(small, probe.new_zeros(1, 1), spec.group)
    backend.reduce_scatter(small, spec.group)


def _check_workspace(
    rows: int, workspace: ProjectionWorkspace, backend: "CommBackend"
) -> None:
    if workspace.backend is not backend:
        raise ValueError("Projection workspace belongs to another backend")
    if workspace.closed or not 0 < rows <= workspace.spec.max_tokens:
        raise RuntimeError("Projection communication is closed or exceeds capacity")


def _check_gather(weight: torch.Tensor, workspace: ProjectionWorkspace) -> None:
    spec = workspace.spec
    # gemm.mm infers the weight layout from its shape, so a square one is ambiguous.
    if (
        spec.kind != "gather"
        or weight.shape != (spec.output_size // len(spec.group), spec.input_size)
        or weight.shape[0] == weight.shape[1]
    ):
        raise ValueError(
            "A gather GEMM takes its gather workspace's non-square [N / TP, K] shard"
        )


def _check_a2a_options(inverse: bool, quantize: bool, out: torch.Tensor | None) -> None:
    if inverse and (quantize or out is None):
        raise ValueError("Inverse A2A requires owned output and no quantization")
    if not inverse and out is not None:
        # Forward can return BF16 or FP8 borrowed scratch, not an owned output.
        raise ValueError("Forward A2A returns borrowed output; out must be None")


def projection_all_gather(
    inputs: torch.Tensor,
    rows: int,
    quantize: bool,
    workspace: ProjectionWorkspace,
    backend: "CommBackend",
) -> tuple[torch.Tensor, None]:
    """Gather padded owner rows through backend into borrowed activation scratch.

    quantize permits fusion; this generic path returns unquantized values and
    None for scales so the Linear uses its ordinary quantization/GEMM path.
    """
    _check_workspace(rows, workspace, backend)
    send = prepare_padded_rows(inputs, rows, workspace.send, alignment_bytes=16)
    gathered = workspace.gathered[: len(workspace.spec.group) * rows]
    backend.all_gather_single(gathered, send, workspace.spec.group)
    return gathered, None


def projection_gather_mm(
    inputs: torch.Tensor,
    rows: int,
    weight: torch.Tensor,
    out: torch.Tensor,
    workspace: ProjectionWorkspace,
    backend: "CommBackend",
) -> torch.Tensor:
    """Gather padded owner rows through backend, then project them into ``out``."""
    from tokenspeed_kernel.ops.gemm import mm

    _check_gather(weight, workspace)
    gathered, _ = backend.projection_all_gather(inputs, rows, False, workspace)
    return mm(gathered, weight, out=out)


def _check_scatter(
    inputs: torch.Tensor,
    rows: int,
    weight: torch.Tensor,
    workspace: ProjectionWorkspace,
) -> None:
    spec = workspace.spec
    # gemm.mm infers the weight layout from its shape, so a square one is ambiguous.
    if (
        spec.kind != "scatter"
        or inputs.shape[0] > len(spec.group) * rows
        or weight.shape != (spec.output_size, spec.input_size // len(spec.group))
        or weight.shape[0] == weight.shape[1]
    ):
        raise ValueError(
            "A scatter GEMM takes at most TP * rows rows and its scatter "
            "workspace's non-square [N, K / TP] shard"
        )


def projection_mm_reduce_scatter(
    inputs: torch.Tensor,
    rows: int,
    weight: torch.Tensor,
    workspace: ProjectionWorkspace,
    backend: "CommBackend",
) -> torch.Tensor:
    """Project all rows into borrowed partials, then reduce them through backend."""
    from tokenspeed_kernel.ops.gemm import mm

    _check_scatter(inputs, rows, weight, workspace)
    partial = backend.acquire_projection_output(rows, workspace)
    mm(inputs, weight, out=partial[: inputs.shape[0]])
    partial[inputs.shape[0] :].zero_()
    return backend.projection_reduce_scatter(partial, rows, workspace)


def _check_transpose(
    inputs: torch.Tensor,
    rows: int,
    weight: torch.Tensor,
    workspace: ProjectionWorkspace,
) -> None:
    spec = workspace.spec
    # gemm.mm infers the weight layout from its shape, so a square one is ambiguous.
    if (
        spec.kind != "transpose"
        or inputs.shape[0] > len(spec.group) * rows
        or weight.shape != (spec.output_size // len(spec.group), spec.input_size)
        or weight.shape[0] == weight.shape[1]
    ):
        raise ValueError(
            "A transpose GEMM takes at most TP * rows rows and its transpose "
            "workspace's non-square [N / TP, K] shard"
        )


def projection_mm_to_owners(
    inputs: torch.Tensor,
    rows: int,
    weight: torch.Tensor,
    workspace: ProjectionWorkspace,
    backend: "CommBackend",
) -> torch.Tensor:
    """Project all rows through this rank's shard; return owner rows through backend."""
    from tokenspeed_kernel.ops.gemm import mm

    _check_workspace(rows, workspace, backend)
    _check_transpose(inputs, rows, weight, workspace)
    # The exchange's output must not share storage with its input.
    projected = inputs.new_empty((len(workspace.spec.group) * rows, weight.shape[0]))
    mm(inputs, weight, out=projected[: inputs.shape[0]])
    projected[inputs.shape[0] :].zero_()
    width = workspace.spec.output_size
    owned = workspace.send[: rows * width].view(rows, width)
    backend.projection_all_to_all(projected, rows, True, False, owned, workspace)
    return owned


def projection_all_to_all(
    inputs: torch.Tensor,
    rows: int,
    inverse: bool,
    quantize: bool,
    out: torch.Tensor | None,
    workspace: ProjectionWorkspace,
    backend: "CommBackend",
    *,
    input_scales: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exchange token/channel axes using backend's ordinary AllToAll.

    Forward returns borrowed padded channel shards, preserving prequantized
    values and their per-128 scales when supplied. No quantization is repeated.
    Inverse restores complete owner rows into the caller-provided out tensor.
    """
    from tokenspeed_kernel.ops.communication.triton import (
        triton_pack_channel_shards_for_a2a,
    )

    _check_workspace(rows, workspace, backend)
    _check_a2a_options(inverse, quantize, out)
    spec = workspace.spec
    size = len(spec.group)
    width = spec.output_size if inverse else spec.input_size
    shard = width // size
    if input_scales is not None:
        # FP8 row-input workload: exchange prequantized values and their scales.
        if (
            inverse
            or quantize
            or spec.kind != "row"
            or spec.dtype != torch.bfloat16
            or shard % 128
            or inputs.dtype != torch.float8_e4m3fn
            or input_scales.shape != (inputs.shape[0], width // 128)
            or input_scales.dtype != torch.float32
            or input_scales.device != inputs.device
        ):
            raise ValueError(
                "Prequantized A2A requires FP8 row inputs and per-128 scales"
            )
        # FP8 values plus FP32 per-128 scales fit in the prepared BF16 storage.
        # Keep both alive until GEMM consumes them, without growing the workspace.
        count = rows * width
        scale_bytes = count // 128 * 4
        send_bytes = workspace.send.view(torch.uint8)
        receive_bytes = workspace.received.view(torch.uint8)
        # Pack raw bytes so padding never converts integers to FP8.
        sent = triton_pack_channel_shards_for_a2a(
            inputs.view(torch.uint8), send_bytes[:count].view(size, rows, shard)
        )
        received = receive_bytes[:count].view(inputs.dtype).view(size * rows, shard)
        backend.all_to_all_single(
            received.view(torch.uint8),
            sent.view(torch.uint8),
            spec.group,
            output_split_sizes=None,
            input_split_sizes=None,
        )
        sent_scales = triton_pack_channel_shards_for_a2a(
            input_scales,
            send_bytes[count : count + scale_bytes]
            .view(torch.float32)
            .view(size, rows, shard // 128),
        )
        scales = (
            receive_bytes[count : count + scale_bytes]
            .view(torch.float32)
            .view(size * rows, shard // 128)
        )
        backend.all_to_all_single(
            scales,
            sent_scales,
            spec.group,
            output_split_sizes=None,
            input_split_sizes=None,
        )
    else:
        # Unquantized workload: shard row-projection inputs before GEMM, or
        # return column-projection outputs to their token owners after GEMM.
        scales = None
        received = workspace.received[: rows * width].view(size * rows, shard)
        if inverse:
            sent = inputs.contiguous()
        else:
            scratch = workspace.send[: rows * width].view(size, rows, shard)
            sent = triton_pack_channel_shards_for_a2a(inputs, scratch)
        backend.all_to_all_single(
            received,
            sent,
            spec.group,
            output_split_sizes=None,
            input_split_sizes=None,
        )
        if inverse:
            out.view(rows, size, shard).copy_(
                received.view(size, rows, shard).transpose(0, 1)
            )
            received = out
    return received, scales


def acquire_projection_output(
    rows: int, workspace: ProjectionWorkspace, backend: "CommBackend"
) -> torch.Tensor:
    """Borrow [TP*rows,N] ordinary GEMM scratch for a following ReduceScatter."""
    _check_workspace(rows, workspace, backend)
    return workspace.partial[: len(workspace.spec.group) * rows]


def projection_reduce_scatter(
    partial: torch.Tensor,
    rows: int,
    workspace: ProjectionWorkspace,
    backend: "CommBackend",
) -> torch.Tensor:
    """Reduce [TP*rows,N] partials through backend into owned [rows,N] outputs."""
    _check_workspace(rows, workspace, backend)
    return backend.reduce_scatter(partial, workspace.spec.group)


def _gemm_reduce_scatter_supported(spec: ProjectionSpec) -> bool:
    from tokenspeed_kernel.ops.communication.cute_dsl import (
        gemm_reduce_scatter_supported,
    )
    from tokenspeed_kernel.ops.communication.multimem import multimem_available

    size = len(spec.group)
    return multimem_available() and gemm_reduce_scatter_supported(
        size, spec.output_size, spec.input_size // size, spec.dtype, spec.device
    )


class ProjectionBackend:
    """Dispatch prepared projection operations through native or fallback kernels.

    AutoBackend composes this dispatcher, like TritonRSAGBackend. Generic
    fallbacks above reuse its ordinary collectives and numerics. Workspaces are
    passed explicitly, so one dispatcher can serve independent models/streams.
    Physical subgroup rows select the same path on every peer, including empty
    owners. All workspace allocation and warmup precedes capture.
    """

    def __init__(self, fallback: "CommBackend"):
        self._fallback = fallback

    def prepare(
        self,
        spec: ProjectionSpec,
        use_lamport: bool,
        use_lamport_reduction: bool,
        batch_invariant: bool,
        scratch_pool: "WorkspacePool | None",
    ) -> ProjectionWorkspace:
        """Allocate and warm a workspace bound to this dispatcher's backend."""
        workspace = ProjectionWorkspace(spec, self._fallback, scratch_pool)
        fused_disabled_reason = (
            "Lamport transport is unavailable for this device, dtype, or routing policy"
        )
        if use_lamport:
            # Agree on peer-memory reachability before collective allocation.
            from tokenspeed_kernel.ops.communication.cute_dsl import (
                fused_tp_column_projection_supported,
                fused_tp_row_projection_supported,
            )
            from tokenspeed_kernel.ops.communication.fabric import (
                group_has_fabric,
                host_identity,
            )

            kind = spec.kind
            if kind in ("gather", "transpose"):
                fused_disabled_reason = f"a {kind} has no fused projection"
            elif batch_invariant:
                fused_disabled_reason = "batch-invariant collectives are enabled"
            elif kind == "scatter":
                fused_disabled_reason = (
                    None
                    if _gemm_reduce_scatter_supported(spec)
                    else "unsupported device or dimensions for the GEMM reduce-scatter"
                )
            else:
                supported = (
                    fused_tp_row_projection_supported
                    if kind == "row"
                    else fused_tp_column_projection_supported
                )
                fused_tp_sizes = (
                    _FUSED_ROW_TP_SIZES if kind == "row" else _FUSED_COL_TP_SIZES
                )
                min_fused_rows = _fused_min_rows(
                    kind, spec.weight_dtype == torch.bfloat16
                )
                if len(spec.group) not in fused_tp_sizes:
                    fused_disabled_reason = (
                        f"automatic TP{len(spec.group)} fusion is disabled"
                    )
                elif spec.max_tokens < min_fused_rows:
                    fused_disabled_reason = (
                        f"prepared capacity {spec.max_tokens} is below the "
                        f"TP{len(spec.group)} minimum of {min_fused_rows} rows"
                    )
                elif not supported(
                    len(spec.group),
                    spec.input_size,
                    spec.output_size,
                    spec.max_tokens,
                    spec.dtype,
                    spec.device,
                    weight_dtype=spec.weight_dtype,
                ):
                    fused_disabled_reason = (
                        "unsupported device, activation dtype, or projection dimensions"
                    )
                else:
                    fused_disabled_reason = None
            hosts = [None] * len(spec.group)
            dist.all_gather_object(
                hosts,
                (
                    host_identity(),
                    batch_invariant,
                    fused_disabled_reason is None,
                ),
                group=pg_manager.get_process_group("gloo", spec.group),
            )
            if len({value[1] for value in hosts}) != 1:
                raise ValueError(
                    "Batch-invariant collective setting differs across ranks"
                )
            node_local = len({value[0] for value in hosts}) == 1
            if node_local or group_has_fabric(spec.group):
                self._prepare_lamport(workspace, use_lamport_reduction)
                if spec.kind == "gather":
                    workspace.copy_engine = CopyEngineGather(
                        pg_manager.get_device_process_group(spec.group),
                        spec.max_tokens,
                        spec.input_size,
                        spec.dtype,
                        spec.device,
                    )
                elif spec.kind == "transpose":
                    workspace.owner_rows = OwnerRowStores(
                        pg_manager.get_device_process_group(spec.group),
                        spec.max_tokens,
                        spec.output_size,
                        spec.dtype,
                        spec.device,
                    )
                elif all(value[2] for value in hosts):
                    from tokenspeed_kernel.ops.communication.cute_dsl import (
                        create_fused_tp_column_projection_state,
                        create_gemm_reduce_scatter_state,
                    )

                    if spec.kind == "scatter":
                        size = len(spec.group)
                        workspace.gemm_reduce_scatter = (
                            create_gemm_reduce_scatter_state(
                                pg_manager.get_device_process_group(spec.group),
                                spec.device,
                                size * spec.max_tokens,
                                spec.output_size,
                                spec.input_size // size,
                            )
                        )
                    elif spec.kind == "row":
                        from tokenspeed_kernel.ops.communication.cute_dsl import (
                            create_fused_tp_row_projection_state,
                        )

                        workspace.fused_row = create_fused_tp_row_projection_state(
                            pg_manager.get_device_process_group(spec.group),
                            spec.device,
                            spec.max_tokens,
                            spec.input_size,
                            spec.output_size,
                            weight_dtype=spec.weight_dtype,
                        )
                    else:
                        workspace.fused_column = (
                            create_fused_tp_column_projection_state(
                                pg_manager.get_device_process_group(spec.group),
                                spec.device,
                                spec.max_tokens,
                                spec.input_size,
                                spec.output_size,
                                weight_dtype=spec.weight_dtype,
                            )
                        )
                elif fused_disabled_reason is None:
                    fused_disabled_reason = "one or more peers cannot prepare fusion"
            else:
                fused_disabled_reason = (
                    "the cross-node projection group lacks NVLink fabric"
                )

        if (
            spec.kind not in ("gather", "transpose")
            and workspace.fused_column is None
            and workspace.fused_row is None
            and workspace.gemm_reduce_scatter is None
            and dist.get_rank() == spec.group[0]
        ):
            logger.info(
                f"Fused TP projection not prepared for group {spec.group}: "
                f"{fused_disabled_reason}; using ordinary projection"
            )

        _warmup_projection(workspace)
        return workspace

    def column_input_buffer(
        self, owner_rows: tuple[int, ...], workspace: ProjectionWorkspace
    ) -> torch.Tensor | None:
        """The selected fused kernel's destination for the input producer."""
        if (
            workspace.fused_column is None
            or workspace.spec.weight_dtype != torch.bfloat16
            or max(owner_rows) < _fused_min_rows("column", True)
        ):
            return None
        from tokenspeed_kernel.ops.communication.cute_dsl import (
            fused_tp_column_input_buffer,
        )

        return fused_tp_column_input_buffer(workspace.fused_column, owner_rows)

    def try_fused_dp_column_linear(
        self,
        inputs: torch.Tensor,
        weight: torch.Tensor,
        weight_scales: torch.Tensor | None,
        owner_rows: tuple[int, ...],
        workspace: ProjectionWorkspace,
    ) -> torch.Tensor | None:
        """Return fused output, borrowed when the prepared kernel supports it."""
        # Use the subgroup maximum so unequal or empty owners take the same
        # collective path. Each weight format has one cutoff across row buckets.
        rows = max(owner_rows)
        if len(owner_rows) not in _FUSED_COL_TP_SIZES:
            return None
        bf16 = workspace.spec.weight_dtype == torch.bfloat16
        if (
            workspace.fused_column is None
            or rows < _fused_min_rows("column", bf16)
            or weight.dtype != workspace.spec.weight_dtype
            or not weight.is_contiguous()
        ):
            return None
        if bf16:
            if inputs.dtype != torch.bfloat16 or weight_scales is not None:
                return None
            from tokenspeed_kernel.ops.communication.cute_dsl import (
                cute_dsl_fused_bf16_dp_column_linear as fused,
            )
        else:
            if (
                weight.dtype != torch.float8_e4m3fn
                or weight_scales is None
                or weight_scales.dtype != torch.float32
                or not weight_scales.is_contiguous()
            ):
                return None
            from tokenspeed_kernel.ops.communication.cute_dsl import (
                cute_dsl_fused_fp8_dp_column_linear as fused,
            )

        _check_workspace(rows, workspace, self._fallback)
        direct_input = self.column_input_buffer(owner_rows, workspace)
        out = (
            None
            if direct_input is not None
            else inputs.new_empty((inputs.shape[0], workspace.spec.output_size))
        )
        return fused(
            workspace.fused_column,
            inputs,
            weight,
            weight_scales,
            owner_rows,
            out,
        )

    def try_fused_dp_row_linear(
        self,
        inputs: torch.Tensor,
        input_scales: torch.Tensor | None,
        weight: torch.Tensor,
        weight_scales: torch.Tensor | None,
        owner_rows: tuple[int, ...],
        out: torch.Tensor,
        workspace: ProjectionWorkspace,
    ) -> bool:
        """Run fused DP row-linear, or leave out untouched and return False."""
        # Use the subgroup maximum so unequal or empty owners take the same
        # collective path. Smaller owners still pad to the common row bucket.
        rows = max(owner_rows)
        if len(owner_rows) not in _FUSED_ROW_TP_SIZES:
            return False
        bf16 = workspace.spec.weight_dtype == torch.bfloat16
        if (
            workspace.fused_row is None
            or rows < _fused_min_rows("row", bf16)
            or weight.dtype != workspace.spec.weight_dtype
            or not weight.is_contiguous()
        ):
            return False
        if bf16:
            if (
                inputs.dtype != torch.bfloat16
                or input_scales is not None
                or weight_scales is not None
            ):
                return False
            from tokenspeed_kernel.ops.communication.cute_dsl import (
                cute_dsl_fused_bf16_dp_row_linear,
            )

            _check_workspace(rows, workspace, self._fallback)
            cute_dsl_fused_bf16_dp_row_linear(
                workspace.fused_row,
                inputs,
                weight,
                None,
                owner_rows,
                out[: inputs.shape[0]],
            )
            return True
        if (
            weight.dtype != torch.float8_e4m3fn
            or weight_scales is None
            or weight_scales.dtype != torch.float32
            or not weight_scales.is_contiguous()
        ):
            return False
        from tokenspeed_kernel.ops.communication.cute_dsl import (
            cute_dsl_fused_fp8_dp_row_linear,
        )

        _check_workspace(rows, workspace, self._fallback)
        cute_dsl_fused_fp8_dp_row_linear(
            workspace.fused_row,
            inputs,
            weight,
            weight_scales,
            owner_rows,
            out[: inputs.shape[0]],
            input_scales=input_scales,
        )
        return True

    def _prepare_lamport(
        self, workspace: ProjectionWorkspace, use_reduction: bool
    ) -> None:
        from tokenspeed_kernel.ops.communication.cuda import TokenSpeedA2ALamportState
        from tokenspeed_kernel.ops.communication.trtllm import (
            TrtllmAllGatherQuantState,
            TrtllmAllGatherState,
            TrtllmReduceScatterState,
        )
        from tokenspeed_kernel.ops.gemm.flashinfer import has_flashinfer_fp8_blockscale

        spec = workspace.spec
        size = len(spec.group)
        group = pg_manager.get_device_process_group(spec.group)
        sms = torch.cuda.get_device_properties(spec.device).multi_processor_count
        if (
            spec.kind in ("column", "gather")
            and size in (2, 4, 8, 16)
            and spec.input_size % 128 == 0
        ):
            if size in (2, 4) and has_flashinfer_fp8_blockscale():
                workspace.gather_quant = TrtllmAllGatherQuantState(
                    group, min(spec.max_tokens, 128), spec.input_size, spec.device, sms
                )
                workspace.gather = workspace.gather_quant
            else:
                workspace.gather = TrtllmAllGatherState(
                    group, min(spec.max_tokens, 128), spec.input_size, spec.device, True
                )
        if (
            spec.kind in ("row", "scatter")
            and use_reduction
            and size in (2, 4, 8, 16)
            and spec.output_size % 8 == 0
        ):
            workspace.reduction = TrtllmReduceScatterState(
                group, min(spec.max_tokens, 128), spec.output_size, spec.device
            )
        channels = spec.input_size if spec.kind == "row" else spec.output_size
        if (
            spec.kind in ("column", "row", "transpose")
            and size in (2, 4, 8)
            and channels % (2 * size) == 0
        ):
            workspace.a2a = TokenSpeedA2ALamportState(
                group, min(spec.max_tokens, 512), channels, spec.device, min(128, sms)
            )
            if channels % (8 * size) == 0:
                workspace.a2a.prepare_chunk_exchange(threshold_bytes=8 * 2**20 + 1)
            if spec.kind == "row" and channels % (128 * size) == 0:
                workspace.a2a.prepare_fp8_quantization()

    def all_gather(
        self,
        inputs: torch.Tensor,
        rows: int,
        quantize: bool,
        workspace: ProjectionWorkspace,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if workspace.gather is None or rows > workspace.gather.max_rows:
            return projection_all_gather(
                inputs, rows, quantize, workspace, self._fallback
            )
        from tokenspeed_kernel.ops.communication.trtllm import (
            trtllm_allgather,
            trtllm_allgather_fp8_quantize,
        )

        _check_workspace(rows, workspace, self._fallback)
        send = prepare_padded_rows(inputs, rows, workspace.send, alignment_bytes=16)
        if quantize and workspace.gather_quant is not None:
            return trtllm_allgather_fp8_quantize(workspace.gather_quant, send)
        return trtllm_allgather(workspace.gather, send), None

    def gather_mm(
        self,
        inputs: torch.Tensor,
        rows: int,
        weight: torch.Tensor,
        out: torch.Tensor,
        workspace: ProjectionWorkspace,
    ) -> torch.Tensor:
        # Lamport gathers the rows it holds; the copy engine takes larger ones.
        if workspace.copy_engine is None or (
            workspace.gather is not None and rows <= workspace.gather.max_rows
        ):
            return projection_gather_mm(
                inputs, rows, weight, out, workspace, self._fallback
            )
        _check_workspace(rows, workspace, self._fallback)
        _check_gather(weight, workspace)
        return workspace.copy_engine.gather_mm(
            inputs, rows, weight, out, workspace.gathered
        )

    def mm_reduce_scatter(
        self,
        inputs: torch.Tensor,
        rows: int,
        weight: torch.Tensor,
        workspace: ProjectionWorkspace,
    ) -> torch.Tensor:
        # Lamport reduces the rows it holds; one fused kernel takes larger ones.
        state = workspace.gemm_reduce_scatter
        if state is None or (
            workspace.reduction is not None and rows <= workspace.reduction.max_rows
        ):
            return projection_mm_reduce_scatter(
                inputs, rows, weight, workspace, self._fallback
            )
        from tokenspeed_kernel.ops.communication.cute_dsl import (
            cute_dsl_gemm_reduce_scatter,
        )

        _check_workspace(rows, workspace, self._fallback)
        _check_scatter(inputs, rows, weight, workspace)
        padding = len(workspace.spec.group) * rows - inputs.shape[0]
        if padding:
            inputs = torch.nn.functional.pad(inputs, (0, 0, 0, padding))
        # Not through select_kernel: a collective with state prepared before capture.
        return cute_dsl_gemm_reduce_scatter(state, inputs, weight)

    def mm_to_owners(
        self,
        inputs: torch.Tensor,
        rows: int,
        weight: torch.Tensor,
        workspace: ProjectionWorkspace,
    ) -> torch.Tensor:
        # Lamport exchanges the rows it holds; larger blocks go straight to owners.
        if workspace.owner_rows is None or (
            workspace.a2a is not None and rows <= workspace.a2a.max_rows
        ):
            return projection_mm_to_owners(
                inputs, rows, weight, workspace, self._fallback
            )
        _check_workspace(rows, workspace, self._fallback)
        _check_transpose(inputs, rows, weight, workspace)
        return workspace.owner_rows.mm_to_owners(inputs, rows, weight)

    def all_to_all(
        self,
        inputs: torch.Tensor,
        rows: int,
        inverse: bool,
        quantize: bool,
        out: torch.Tensor | None,
        workspace: ProjectionWorkspace,
        *,
        input_scales: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if workspace.a2a is None or rows > workspace.a2a.max_rows:
            return projection_all_to_all(
                inputs,
                rows,
                inverse,
                quantize,
                out,
                workspace,
                self._fallback,
                input_scales=input_scales,
            )
        from tokenspeed_kernel.ops.communication.cuda import (
            tokenspeed_a2a_lamport,
            tokenspeed_a2a_lamport_fp8,
            tokenspeed_a2a_lamport_fp8_quantize,
        )

        _check_workspace(rows, workspace, self._fallback)
        _check_a2a_options(inverse, quantize, out)
        if input_scales is not None:
            # FP8 row inputs carry their existing scales through one exchange.
            if inverse or quantize or workspace.spec.kind != "row":
                raise ValueError(
                    "Prequantized A2A requires FP8 row inputs and per-128 scales"
                )
            # Local layout differences must not change the collective chosen
            # by the subgroup. Normalize only ranks that need a copy.
            values = inputs.contiguous()
            if values.data_ptr() % 4:
                values = values.clone()
            return tokenspeed_a2a_lamport_fp8(
                workspace.a2a, values, input_scales.contiguous(), rows
            )
        else:
            # BF16 exchange, optionally quantizing received shards before GEMM.
            sent = (
                inputs.contiguous()
                if inverse
                else prepare_padded_rows(
                    inputs, rows, workspace.send, alignment_bytes=16
                )
            )
            if quantize and workspace.a2a.fp8_output is not None:
                return tokenspeed_a2a_lamport_fp8_quantize(workspace.a2a, sent)
            return (
                tokenspeed_a2a_lamport(workspace.a2a, sent, inverse=inverse, out=out),
                None,
            )

    def acquire_output(self, rows: int, workspace: ProjectionWorkspace) -> torch.Tensor:
        if workspace.reduction is None or rows > workspace.reduction.max_rows:
            return acquire_projection_output(rows, workspace, self._fallback)
        _check_workspace(rows, workspace, self._fallback)
        return workspace.reduction.input_buffer(rows)

    def reduce_scatter(
        self, partial: torch.Tensor, rows: int, workspace: ProjectionWorkspace
    ) -> torch.Tensor:
        if workspace.reduction is None or rows > workspace.reduction.max_rows:
            return projection_reduce_scatter(partial, rows, workspace, self._fallback)
        from tokenspeed_kernel.ops.communication.trtllm import trtllm_reduce_scatter

        _check_workspace(rows, workspace, self._fallback)
        return trtllm_reduce_scatter(workspace.reduction, partial, rows)
