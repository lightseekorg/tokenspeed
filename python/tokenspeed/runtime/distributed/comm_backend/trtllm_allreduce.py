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

"""TRT-LLM workspace all-reduce backend.

Routes plain SUM all-reduces through the group's fusion workspace (IPC
lamport single-node, mnnvl fabric cross-node) with the strategy resolved by
size: one-shot inside its traffic window, two-shot up to the workspace's
token capacity, and up to twice that as two two-shot calls where
``SPLIT_ALL_REDUCE_MAX_BYTES`` measured the pair faster than NCCL. Falls back
to the provided backend for unsupported shapes and every other op.

The workspace is owned by the kernel package's per-group registry -- the
same workspace the fused-pattern wrappers use. ``configure_group`` arms it
once at init; model-level preparation may later grow it in place.
"""

import torch
from tokenspeed_kernel.op_profile import current_op_metadata
from tokenspeed_kernel.ops.communication import DeferredExpertRows
from tokenspeed_kernel.ops.quantization import MXFP8Rows
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.profile_communication import profile_all_reduce

from tokenspeed.runtime.distributed.comm_backend.base import CommBackend, Group

# Public: dispatch layers route tensor COLLECTIONS by this one-shot window.
MAX_ONESHOT_BYTES = 2 * 1024 * 1024

# Payload bytes, by group size, up to which a plain all-reduce past the
# workspace's row capacity still runs on the workspace as two near-equal row
# chunks instead of NCCL. 4 B300s, bf16: the two two-shots take 0.6-0.9x
# NCCL's time up to 4096 rows of 4608 lanes (36 MiB), 1.0-1.1x from 44 MiB.
# On 2 ranks they lose from 2560 rows; group sizes without an entry keep NCCL.
SPLIT_ALL_REDUCE_MAX_BYTES = {4: 36 * 1024 * 1024}


class LamportAllGather:
    """A prepared column all-gather on a group's armed mnnvl workspace.

    One lamport exchange of 16-bit rows, bit for bit: ``run`` returns
    ``[T, world * W]`` with rank ``r``'s rows in columns ``r * W``.
    """

    def __init__(self, device_group: torch.distributed.ProcessGroup) -> None:
        self._device_group = device_group

    def can_run(self, tensor: torch.Tensor) -> bool:
        """Whether the workspace serves ``[T, W]`` rows of this shape."""
        from tokenspeed_kernel.ops.communication.trtllm import (
            trtllm_workspace_all_gather_serves,
        )

        return trtllm_workspace_all_gather_serves(tensor, self._device_group)

    def run(self, tensor: torch.Tensor) -> torch.Tensor:
        """Gather ``[T, W]`` rows that ``can_run`` accepts."""
        from tokenspeed_kernel.ops.communication.trtllm import (
            trtllm_workspace_all_gather,
        )

        gathered = trtllm_workspace_all_gather(tensor, self._device_group)
        if gathered is None:
            raise RuntimeError(
                f"the mnnvl workspace does not serve {tuple(tensor.shape)} "
                f"{tensor.dtype} rows; check can_run first"
            )
        return gathered


class TrtllmAllReduceBackend(CommBackend):
    """Backend routing plain SUM all-reduces through the fusion workspace.

    Keyed per-group: ``configure_group`` arms the kernel package's shared
    per-group workspace and records the device group here. Only
    ``all_reduce`` (SUM) is accelerated; every other op delegates to
    *fallback*.
    """

    def __init__(self, fallback: CommBackend):
        self._fallback = fallback
        self._resources = {}  # group_tuple -> {device_group, rank, ...}

    def _load_comm(self):
        return current_platform().is_nvidia

    # ------------------------------------------------------------------
    # Group configuration
    # ------------------------------------------------------------------

    def configure_group(
        self,
        rank: int,
        group: Group,
        max_token_num: int,
        hidden_dim: int,
        use_fp32_lamport: bool = False,
    ) -> bool:
        """Arm the group's shared fusion workspace.  Returns True on success."""
        if group in self._resources:
            return True

        if not self._load_comm():
            return False

        try:
            from tokenspeed.runtime.distributed.process_group_manager import (
                process_group_manager as pg_manager,
            )

            device_group = pg_manager.get_process_group("nccl", group)

            from tokenspeed_kernel.ops.communication.trtllm import (
                MNNVL_TWOSHOT_MAX_TOKEN,
                ensure_workspace_initialized,
                group_spans_nodes,
            )

            if group_spans_nodes(device_group):
                # Cross-node arms mnnvl only; size it for the two-shot range.
                max_token_num = max(max_token_num, MNNVL_TWOSHOT_MAX_TOKEN)

            # Nothing armed reports False; the group keeps routing through NCCL.
            if not ensure_workspace_initialized(
                rank=rank,
                group=device_group,
                max_token_num=max_token_num,
                hidden_dim=hidden_dim,
                use_fp32_lamport=use_fp32_lamport,
            ):
                return False

            self._resources[group] = {
                "rank": rank,
                "max_token_num": max_token_num,
                "hidden_dim": hidden_dim,
                "device_group": device_group,
            }

            return True

        except Exception:
            return False

    def supports_all_reduce_mhc_norm(
        self,
        x: torch.Tensor,
        norm_weight: torch.Tensor,
        group: Group,
        *,
        routed_top_k: int | None = None,
    ) -> bool:
        resource = self._resources.get(group)
        if resource is None:
            return False
        from tokenspeed_kernel.ops.communication.trtllm import (
            supports_allreduce_mhc_post_norm,
        )

        return supports_allreduce_mhc_post_norm(
            x, norm_weight, resource["device_group"], routed_top_k=routed_top_k
        )

    def all_reduce_mhc_norm(
        self,
        x: torch.Tensor | DeferredExpertRows,
        residual,
        post,
        comb,
        pre,
        weight,
        eps,
        group: Group,
        *,
        fp8_out: MXFP8Rows | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        resource = self._resources[group]
        from tokenspeed_kernel.ops.communication.trtllm import allreduce_mhc_post_norm

        return allreduce_mhc_post_norm(
            x,
            residual,
            post,
            comb,
            pre,
            weight,
            eps,
            resource["device_group"],
            fp8_out=fp8_out,
        )

    def supports_all_reduce_sconv(
        self, x: torch.Tensor, weight: torch.Tensor, group: Group
    ) -> bool:
        resource = self._resources.get(group)
        if resource is None:
            return False
        from tokenspeed_kernel.ops.communication.trtllm import (
            supports_allreduce_sconv,
        )

        return supports_allreduce_sconv(x, weight, resource["device_group"])

    def all_reduce_sconv(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        ring: torch.Tensor,
        cu_seqlens: torch.Tensor,
        seq_idx: torch.Tensor,
        cache_indices: torch.Tensor,
        has_initial_state: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        checkpoint: torch.Tensor,
        output_scale: float,
        group: Group,
        *,
        fp32_acc: bool,
    ) -> torch.Tensor:
        """The convolution of x's sum, summed as ``all_reduce`` (``fp32_acc``
        False) or ``ordered_all_reduce`` (True) sum it."""
        from tokenspeed_kernel.ops.communication.trtllm import allreduce_sconv

        return allreduce_sconv(
            x,
            weight,
            ring,
            cu_seqlens,
            seq_idx,
            cache_indices,
            has_initial_state,
            seq_lens,
            block_table,
            checkpoint,
            output_scale=output_scale,
            fp32_acc=fp32_acc,
            group=self._resources[group]["device_group"],
        )

    def has_trtllm_ar(self, group: Group) -> bool:
        return group in self._resources

    def oneshot_hidden_dim(self, group: Group) -> int:
        """Hidden lane width the group's workspace is armed for (0 if unarmed)."""
        res = self._resources.get(group)
        if res is None:
            return 0
        from tokenspeed_kernel.ops.communication.trtllm import (
            armed_workspace_hidden_dim,
        )

        return armed_workspace_hidden_dim(res["device_group"])

    def ensure_group_lane(self, group: Group, hidden_dim: int) -> bool:
        """Widen *group*'s one-shot lane to at least *hidden_dim*.

        Collective (all ranks of *group* must call in the same order); only
        widens an already-configured group -- initial arming stays with
        ``configure_group``. Returns True when the lane covers *hidden_dim*.
        """
        res = self._resources.get(group)
        if res is None:
            return False
        if res["hidden_dim"] >= hidden_dim:
            return True
        from tokenspeed_kernel.ops.communication.trtllm import (
            armed_workspace_hidden_dim,
            ensure_workspace_initialized,
        )

        try:
            ok = ensure_workspace_initialized(
                rank=res["rank"],
                group=res["device_group"],
                max_token_num=res["max_token_num"],
                hidden_dim=hidden_dim,
            )
        except Exception:
            self._resources.pop(group, None)
            return False
        if not ok:
            # A graph-freeze refusal keeps the old lane; a failed grow unarms it.
            if armed_workspace_hidden_dim(res["device_group"]) == 0:
                self._resources.pop(group, None)
            return False
        res["hidden_dim"] = hidden_dim
        return True

    # ------------------------------------------------------------------
    # CommBackend interface
    # ------------------------------------------------------------------

    @profile_all_reduce("trtllm_all_reduce")
    def all_reduce(
        self,
        tensor: torch.Tensor | tuple[torch.Tensor, ...],
        group: Group,
        op=None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if not isinstance(tensor, torch.Tensor):
            result = super().all_reduce(tensor, group, op=op)
            metadata = current_op_metadata()
            if metadata is not None and len(tensor) > 1:
                # Individual payloads may select different strategies. Keep
                # their aggregate traffic, without claiming one route capacity.
                for key in (
                    "comm_algorithm",
                    "comm_protocol",
                    "comm_transport",
                    "comm_transport_source",
                ):
                    metadata.pop(key, None)
                metadata["comm_route_unavailable"] = "multiple payload route decisions"
            return result

        if op is None:
            op = torch.distributed.ReduceOp.SUM

        res = self._resources.get(group)

        if res is not None and op == torch.distributed.ReduceOp.SUM:
            from tokenspeed_kernel.ops.communication.trtllm import (
                trtllm_workspace_allreduce,
            )

            result = trtllm_workspace_allreduce(
                tensor, res["device_group"], fp32_acc=False
            )
            if result is None and self._splits_in_two(tensor, res):
                result = self._chunked_workspace_allreduce(
                    tensor, res, chunks=2, fp32_acc=False
                )
            if result is not None:
                return result

        return self._fallback.all_reduce(tensor, group, op=op)

    @staticmethod
    def _workspace_rows(res: dict) -> int:
        """Rows one workspace call serves at most on every strategy."""
        from tokenspeed_kernel.ops.communication.trtllm import (
            MNNVL_TWOSHOT_MAX_TOKEN,
        )

        return min(res["max_token_num"], MNNVL_TWOSHOT_MAX_TOKEN)

    def _splits_in_two(self, tensor: torch.Tensor, res: dict) -> bool:
        """Whether a plain all-reduce the workspace refused runs as two
        two-shot calls (``SPLIT_ALL_REDUCE_MAX_BYTES``); only a workspace
        armed through the whole two-shot range splits."""
        from tokenspeed_kernel.ops.communication.trtllm import (
            MNNVL_TWOSHOT_MAX_TOKEN,
        )

        if tensor.dim() == 0 or tensor.numel() == 0:
            return False
        rows = tensor.numel() // tensor.shape[-1]
        max_bytes = SPLIT_ALL_REDUCE_MAX_BYTES.get(res["device_group"].size(), 0)
        return (
            self._workspace_rows(res) == MNNVL_TWOSHOT_MAX_TOKEN
            and MNNVL_TWOSHOT_MAX_TOKEN < rows <= 2 * MNNVL_TWOSHOT_MAX_TOKEN
            and tensor.numel() * tensor.element_size() <= max_bytes
        )

    @staticmethod
    def _chunked_workspace_allreduce(
        tensor: torch.Tensor, res: dict, chunks: int, fp32_acc: bool
    ) -> torch.Tensor | None:
        """Sum ``tensor`` through the workspace as ``chunks`` near-equal row
        chunks; None when a chunk is not served."""
        from tokenspeed_kernel.ops.communication.trtllm import (
            trtllm_workspace_allreduce,
        )

        rows = tensor.numel() // tensor.shape[-1]
        step = -(-rows // chunks)
        source = tensor.reshape(rows, tensor.shape[-1])
        out = torch.empty(source.shape, dtype=source.dtype, device=source.device)
        for start in range(0, rows, step):
            if (
                trtllm_workspace_allreduce(
                    source[start : start + step],
                    res["device_group"],
                    fp32_acc=fp32_acc,
                    out=out[start : start + step],
                )
                is None
            ):
                return None
        return out.view(tensor.shape)

    def ordered_all_reduce(
        self, tensor: torch.Tensor, group: Group
    ) -> torch.Tensor | None:
        """SUM all-reduce folding ranks 0..n-1 in fp32 with one rounding.

        The workspace kernels sum in this order on every strategy, so the
        result is the rank-ordered fold bit for bit. Rows beyond what the
        fold serves (the armed capacity, at most the two-shot range) fold in
        near-equal chunks: a row's fold does not depend on the rows around
        it. None when no armed workspace serves the call.
        """
        res = self._resources.get(group)
        if res is None:
            return None
        from tokenspeed_kernel.ops.communication.trtllm import (
            trtllm_workspace_allreduce,
        )

        if tensor.dim() == 0 or tensor.numel() == 0:
            return None
        rows = tensor.numel() // tensor.shape[-1]
        capacity = self._workspace_rows(res)
        if rows <= capacity:
            return trtllm_workspace_allreduce(
                tensor, res["device_group"], fp32_acc=True
            )
        return self._chunked_workspace_allreduce(
            tensor, res, chunks=-(-rows // capacity), fp32_acc=True
        )

    def prepared_lamport_all_gather(
        self, group: Group, dtype: torch.dtype
    ) -> LamportAllGather | None:
        """The group's lamport column all-gather of ``dtype`` rows.

        None when no workspace is armed for the group or ``dtype`` is not
        16-bit.
        """
        res = self._resources.get(group)
        if res is None or dtype.itemsize != 2:
            return None
        return LamportAllGather(res["device_group"])

    def lamport_all_gather(
        self, tensor: torch.Tensor, group: Group
    ) -> torch.Tensor | None:
        """All-gather along the last dim through the armed mnnvl workspace;
        None when it does not serve the call."""
        res = self._resources.get(group)
        if res is None:
            return None
        from tokenspeed_kernel.ops.communication.trtllm import (
            trtllm_workspace_all_gather,
        )

        return trtllm_workspace_all_gather(tensor, res["device_group"])

    # ---- Delegate everything else to fallback ----

    def all_gather(
        self, tensor: torch.Tensor, group: Group, dim: int = 0
    ) -> torch.Tensor:
        return self._fallback.all_gather(tensor, group, dim)

    def all_gather_single(
        self, output: torch.Tensor, input: torch.Tensor, group: Group
    ) -> None:
        return self._fallback.all_gather_single(output, input, group)

    def reduce_scatter(self, tensor: torch.Tensor, group: Group) -> torch.Tensor:
        return self._fallback.reduce_scatter(tensor, group)

    def all_to_all_single(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        group: Group,
        output_split_sizes: list[int] | None = None,
        input_split_sizes: list[int] | None = None,
    ) -> None:
        return self._fallback.all_to_all_single(
            output,
            input,
            group,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
        )

    def token_all_gather(
        self,
        tensor: torch.Tensor,
        group: Group,
        scattered_num_tokens: list[int],
    ) -> torch.Tensor:
        raise NotImplementedError("Use AutoBackend for token-aware ops")

    def token_reduce_scatter(
        self,
        tensor: torch.Tensor,
        group: Group,
        scattered_num_tokens: list[int],
    ) -> torch.Tensor:
        raise NotImplementedError("Use AutoBackend for token-aware ops")
