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

"""NCCL communication backend.

Looks up pre-created process groups from pg_manager. Optionally uses
PyNccl communicators for better performance. Supports torch.compile
via custom ops.
"""

import math

import torch
import torch.distributed
from tokenspeed_kernel.op_profile import (
    OpProfile,
    current_op_metadata,
    profile_function,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.profile_communication import (
    profile_all_reduce,
    profile_all_to_all,
    record_communication_route,
)

from tokenspeed.runtime.distributed.comm_backend.base import (
    CommBackend,
    CommWork,
    Group,
)
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    BreakableCapture,
    break_here,
)


def _interleave_rank_chunks(
    gathered: torch.Tensor, world_size: int, input_size: torch.Size, dim: int
) -> torch.Tensor:
    """Rank-major ``[world_size * input_size[0], ...]`` as the ranks' inputs
    concatenated along ``dim``.

    Each rank's chunk of an outer index is one contiguous run, copied as 8-byte
    words when its length allows: a byte-wise strided copy (an FP8 query's)
    runs at a fraction of the bandwidth.
    """
    outer = math.prod(input_size[:dim])
    run = math.prod(input_size[dim:]) * gathered.element_size()
    shape = input_size[:dim] + (world_size * input_size[dim],) + input_size[dim + 1 :]
    if outer == 1:
        return gathered.view(shape)
    out = gathered.new_empty(shape)
    src = gathered.view(torch.uint8).view(world_size, outer, run)
    dst = out.view(torch.uint8).view(outer, world_size, run)
    if run % 8 == 0:
        src, dst = src.view(torch.int64), dst.view(torch.int64)
    dst.copy_(src.transpose(0, 1))
    return out


class NcclBackend(CommBackend):
    """Backend using NCCL via PyNccl or torch.distributed.

    Caches per-group resources (process group handle, PyNccl comm)
    keyed by group tuple. Process groups are looked up from pg_manager
    on first use.
    """

    def __init__(self, *, group_name: str | None = None):
        self._resources = {}  # group_tuple → {pynccl_comm, device_group, world_size}
        self._use_pynccl = False
        # The process groups the collectives run on: the shared ones (None)
        # or a named copy (``ProcessGroupManager.init_process_group``).
        self._group_name = group_name

    def configure(self, use_pynccl: bool = False) -> None:
        self._use_pynccl = use_pynccl

    def for_named_groups(self, name: str) -> "NcclBackend":
        # torch.distributed only: PyNccl builds its communicator at a group's
        # first collective, which on a named group may fall inside a forward.
        return NcclBackend(group_name=name)

    def _sum_in_place(self, tensor: torch.Tensor, group: Group) -> None:
        res = self._get_or_create_resources(group)
        torch.distributed.all_reduce(tensor, group=res["device_group"])

    def _get_or_create_resources(self, group: Group):
        if group in self._resources:
            return self._resources[group]

        from tokenspeed.runtime.distributed.process_group_manager import (
            process_group_manager as pg_manager,
        )

        device_group = pg_manager.get_process_group(
            "nccl", group, name=self._group_name
        )
        world_size = len(group)

        pynccl_comm = None
        if self._use_pynccl and world_size > 1:
            try:
                from tokenspeed.runtime.distributed.device_communicators.pynccl import (
                    PyNcclCommunicator,
                )

                gloo_group = pg_manager.get_process_group(
                    "gloo", group, name=self._group_name
                )
                pynccl_comm = PyNcclCommunicator(
                    group=gloo_group,
                    device=torch.device(f"cuda:{torch.cuda.current_device()}"),
                )
            except Exception:
                pynccl_comm = None

        self._resources[group] = {
            "pynccl_comm": pynccl_comm,
            "device_group": device_group,
            "world_size": world_size,
        }
        return self._resources[group]

    def _record_reduction(self, metadata, group, op, res):
        metadata.update(
            ranks=group,
            group_name=self._group_name,
            is_sum=op is None or op == torch.distributed.ReduceOp.SUM,
        )
        if res["world_size"] == 1:
            return
        record_communication_route(
            ranks=tuple(group),
            group_name=self._group_name,
            backend="nccl",
            workspace=None,
            algorithm=None,
            protocol=None,
        )
        metadata["comm_api"] = (
            "pynccl"
            if res["pynccl_comm"] is not None and not res["pynccl_comm"].disabled
            else "torch.distributed"
        )

    # ---- Public CommBackend interface ----

    @profile_all_reduce("nccl_all_reduce")
    def all_reduce(
        self,
        tensor: torch.Tensor | tuple[torch.Tensor, ...],
        group: Group,
        op=None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if not isinstance(tensor, torch.Tensor):
            return super().all_reduce(tensor, group, op=op)
        res = self._get_or_create_resources(group)
        if (metadata := current_op_metadata()) is not None:
            self._record_reduction(metadata, group, op, res)
        if res["world_size"] == 1:
            return tensor
        if op is None:
            op = torch.distributed.ReduceOp.SUM
        pynccl = res["pynccl_comm"]
        if pynccl is not None and not pynccl.disabled:
            pynccl.all_reduce(tensor, op=op)
        elif (
            (cap := BreakableCapture.current()) is not None
            and cap.eager_nccl_sum
            and self._group_name is None
            and op == torch.distributed.ReduceOp.SUM
        ):
            # Rebind the in-place input and reuse this worker's communicator.
            # No output handoff or extra copy is needed.
            break_here(NcclBackend._sum_in_place, None, self, tensor, group)
        else:
            torch.distributed.all_reduce(tensor, op=op, group=res["device_group"])
        return tensor

    @profile_all_reduce("nccl_all_reduce_two")
    def all_reduce_two(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        group: Group,
        op=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reduce two tensors in one grouped NCCL launch.

        NCCL group semantics aggregate the two collectives into a single
        kernel launch, so callers get single-launch latency WITHOUT first
        copying the operands into one contiguous buffer -- the copy-free
        alternative to a cat + single all-reduce. Falls back to two ordinary
        collectives when the coalescing manager is unavailable (pynccl-driven
        groups, torch without ``_coalescing_manager``).
        """
        res = self._get_or_create_resources(group)
        if (metadata := current_op_metadata()) is not None:
            self._record_reduction(metadata, group, op, res)
        if res["world_size"] == 1:
            return first, second
        if op is None:
            op = torch.distributed.ReduceOp.SUM
        pynccl = res["pynccl_comm"]
        coalescing = getattr(torch.distributed, "_coalescing_manager", None)
        if coalescing is None or (pynccl is not None and not pynccl.disabled):
            return (
                self.all_reduce(first, group, op=op),
                self.all_reduce(second, group, op=op),
            )
        device_group = res["device_group"]
        with coalescing(group=device_group):
            torch.distributed.all_reduce(first, op=op, group=device_group)
            torch.distributed.all_reduce(second, op=op, group=device_group)
        return first, second

    @profile_function(
        "communication",
        "all_gather",
        implementation="nccl_all_gather",
        profile=OpProfile("nccl_all_gather.v1", scalar_args=("dim",)),
    )
    def all_gather(
        self, tensor: torch.Tensor, group: Group, dim: int = 0
    ) -> torch.Tensor:
        res = self._get_or_create_resources(group)
        ws = res["world_size"]
        if (metadata := current_op_metadata()) is not None:
            metadata.update(ranks=tuple(group), group_name=self._group_name)
        if ws == 1:
            return tensor
        if dim < 0:
            dim += tensor.dim()

        input_size = tensor.size()
        output_size = (input_size[0] * ws,) + input_size[1:]
        output_tensor = torch.empty(
            output_size, dtype=tensor.dtype, device=tensor.device
        )

        self.all_gather_single(output_tensor, tensor, group)
        if dim == 0:
            return output_tensor
        if current_platform().is_amd:
            return _interleave_rank_chunks(output_tensor, ws, input_size, dim)
        # torch.cat moves the rank blocks ~3.7x faster than a movedim copy.
        return torch.cat(output_tensor.reshape((ws,) + input_size).unbind(0), dim=dim)

    def all_gather_single(
        self, output: torch.Tensor, input: torch.Tensor, group: Group
    ) -> None:
        res = self._get_or_create_resources(group)
        pynccl = res["pynccl_comm"]
        if pynccl is not None and not pynccl.disabled:
            pynccl.all_gather(output, input)
        else:
            torch.distributed.all_gather_into_tensor(
                output, input, group=res["device_group"]
            )

    def all_gather_single_async(
        self, output: torch.Tensor, input: torch.Tensor, group: Group
    ) -> CommWork:
        res = self._get_or_create_resources(group)
        # PyNccl has no asynchronous form; torch.distributed runs the
        # collective on the process group's own stream.
        return torch.distributed.all_gather_into_tensor(
            output, input, group=res["device_group"], async_op=True
        )

    @profile_all_to_all("nccl_all_to_all")
    def all_to_all_single(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        group: Group,
        output_split_sizes: list[int] | None = None,
        input_split_sizes: list[int] | None = None,
    ) -> None:
        res = self._get_or_create_resources(group)
        ws = res["world_size"]
        if ws == 1:
            if (metadata := current_op_metadata()) is not None:
                metadata.update(ranks=tuple(group), group_name=self._group_name)
            output.copy_(input)
            return
        if (metadata := current_op_metadata()) is not None:
            in_bytes = input.numel() * input.element_size()
            out_bytes = output.numel() * output.element_size()
            in_even = input_split_sizes is None or (
                len(input_split_sizes) == ws
                and len(set(input_split_sizes)) == 1
                and sum(input_split_sizes) == input.shape[0]
            )
            out_even = output_split_sizes is None or (
                len(output_split_sizes) == ws
                and len(set(output_split_sizes)) == 1
                and sum(output_split_sizes) == output.shape[0]
            )
            symmetric = (
                in_even and out_even and in_bytes == out_bytes and in_bytes % ws == 0
            )
            local_rank: int | None = None
            device_group = res.get("device_group")
            if device_group is not None and torch.distributed.is_initialized():
                local_rank = int(torch.distributed.get_rank(group=device_group))
            metadata.update(
                input_split_sizes=(
                    tuple(int(s) for s in input_split_sizes)
                    if input_split_sizes is not None
                    else None
                ),
                output_split_sizes=(
                    tuple(int(s) for s in output_split_sizes)
                    if output_split_sizes is not None
                    else None
                ),
                comm_local_rank=local_rank,
                comm_split_symmetric=symmetric,
            )
            record_communication_route(
                ranks=tuple(group),
                group_name=self._group_name,
                backend="nccl",
                workspace="nccl",
                algorithm="all_to_all",
                protocol="sendrecv" if symmetric else None,
            )
        # PyNccl has no all_to_all wrapper
        torch.distributed.all_to_all_single(
            output,
            input,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
            group=res["device_group"],
        )

    def reduce_scatter(self, tensor: torch.Tensor, group: Group) -> torch.Tensor:
        res = self._get_or_create_resources(group)
        ws = res["world_size"]
        if ws == 1:
            return tensor
        input_size = tuple(tensor.size())
        output_tensor = torch.empty(
            (input_size[0] // ws,) + input_size[1:],
            dtype=tensor.dtype,
            device=tensor.device,
        )
        pynccl = res["pynccl_comm"]
        if pynccl is not None and not pynccl.disabled:
            pynccl.reduce_scatter(output_tensor, tensor)
        else:
            torch.distributed.reduce_scatter_tensor(
                output_tensor, tensor, group=res["device_group"]
            )
        return output_tensor

    def send(self, tensor: torch.Tensor, dst: int, group: Group) -> None:
        res = self._get_or_create_resources(group)
        pynccl = res["pynccl_comm"]
        if pynccl is not None and not pynccl.disabled:
            pynccl.send(tensor, dst)
        else:
            torch.distributed.send(tensor, group[dst], group=res["device_group"])

    def recv(
        self,
        size: torch.Size,
        dtype: torch.dtype,
        device: torch.device,
        src: int,
        group: Group,
    ) -> torch.Tensor:
        res = self._get_or_create_resources(group)
        tensor = torch.empty(size, dtype=dtype, device=device)
        pynccl = res["pynccl_comm"]
        if pynccl is not None and not pynccl.disabled:
            pynccl.recv(tensor, src)
        else:
            torch.distributed.recv(tensor, group[src], group=res["device_group"])
        return tensor

    def token_all_gather(
        self,
        tensor: torch.Tensor,
        group: Group,
        scattered_num_tokens: list[int],
    ) -> torch.Tensor:
        """NCCL token_all_gather with padding for uneven token distribution.

        Pads each rank's slice to max_tokens rows, all-gathers, then strips padding.
        Equal counts return the gathered allocation directly; no compaction is needed.
        """
        tp_size = len(scattered_num_tokens)
        max_tokens = max(scattered_num_tokens)
        hidden = tensor.size(-1)

        local_tokens = tensor.size(0)
        if local_tokens < max_tokens:
            pad = torch.zeros(
                max_tokens - local_tokens,
                hidden,
                dtype=tensor.dtype,
                device=tensor.device,
            )
            padded = torch.cat([tensor, pad], dim=0)
        else:
            padded = tensor

        output = torch.empty(
            tp_size * max_tokens, hidden, dtype=tensor.dtype, device=tensor.device
        )
        self.all_gather_single(output, padded.contiguous(), group)
        if min(scattered_num_tokens) == max_tokens:
            return output

        chunks = []
        for i, n in enumerate(scattered_num_tokens):
            chunks.append(output[i * max_tokens : i * max_tokens + n])
        return torch.cat(chunks, dim=0)

    def token_reduce_scatter(
        self,
        tensor: torch.Tensor,
        group: Group,
        scattered_num_tokens: list[int],
    ) -> torch.Tensor:
        """NCCL token_reduce_scatter with padding for uneven token distribution.

        Pads the gathered tensor to a uniform layout, reduce-scatters, then strips padding.
        """
        tp_size = len(scattered_num_tokens)
        max_tokens = max(scattered_num_tokens)
        hidden = tensor.size(-1)

        padded_input = torch.zeros(
            tp_size * max_tokens, hidden, dtype=tensor.dtype, device=tensor.device
        )
        offset = 0
        for i, n in enumerate(scattered_num_tokens):
            padded_input[i * max_tokens : i * max_tokens + n].copy_(
                tensor[offset : offset + n]
            )
            offset += n

        output = torch.empty(
            max_tokens, hidden, dtype=tensor.dtype, device=tensor.device
        )
        res = self._get_or_create_resources(group)
        torch.distributed.reduce_scatter_tensor(
            output, padded_input.contiguous(), group=res["device_group"]
        )
        rank = group.index(torch.distributed.get_rank())
        return output[: scattered_num_tokens[rank]].contiguous()
