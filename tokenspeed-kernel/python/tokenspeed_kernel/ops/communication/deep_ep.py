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

from __future__ import annotations

import logging
import os
from enum import Enum, IntEnum, auto
from typing import Any

import torch
import torch.distributed as dist
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.ops.communication.fabric import fabric_allocation_supported
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.platform import current_platform

__all__ = [
    "Buffer",
    "DeepEPBuffer",
    "DeepEPDispatchMode",
    "DeepEPDispatcher",
    "DeepEPMode",
    "prepare_deepep_buffer",
]

logger = logging.getLogger(__file__)

# FP8 block-scale granularity shared by the dispatch quantization and the
# per-local-expert receive alignment DeepGEMM's contiguous layout requires.
_FP8_BLOCK = 128

# Reserve the BF16 input staging width even for dispatchers that quantize
# payloads to FP8. Startup preparation and runtime acquisition must agree.
_DEEPEP_BUFFER_ELEMENT_BYTES = 2

# MNNVL/fabric buffers need the full IMEX stack, which only exists on multi-node
# NVLink domains such as GB200 NVL72. TS_DEEPEP_ALLOW_MNNVL=0/1 forces the
# decision; when unset, the shared fabric-allocation probe decides.
_ALLOW_MNNVL_ENV = "TS_DEEPEP_ALLOW_MNNVL"
_allow_mnnvl_resolved: bool | None = None


def _resolve_allow_mnnvl(device_index: int) -> bool:
    """Decide once per process whether DeepEP may use MNNVL/fabric buffers.

    ``TS_DEEPEP_ALLOW_MNNVL`` ("0"/"1") wins when set; otherwise the fabric
    allocation probe decides. The result is cached because every rank must
    hand the same choice to every DeepEP buffer it creates.
    """
    global _allow_mnnvl_resolved
    if _allow_mnnvl_resolved is None:
        override = os.environ.get(_ALLOW_MNNVL_ENV)
        if override is not None:
            _allow_mnnvl_resolved = override == "1"
            source = f"{_ALLOW_MNNVL_ENV}={override}"
        elif current_platform().is_ppu:
            _allow_mnnvl_resolved = False
            source = "PPU intranode ICN"
        else:
            _allow_mnnvl_resolved = fabric_allocation_supported(device_index)
            source = "fabric allocation probe"
        logger.info(f"DeepEP allow_mnnvl={_allow_mnnvl_resolved!s} ({source!s})")
    return _allow_mnnvl_resolved


def _raise_deepep_unavailable() -> None:
    raise ImportError(
        "DeepEP is not available. Install the `deep_ep` package to use DeepEP "
        "communication."
    )


class _MissingBufferMeta(type):
    def __getattr__(cls, name):
        del name
        _raise_deepep_unavailable()


class _MissingBuffer(metaclass=_MissingBufferMeta):
    def __init__(self, *args, **kwargs):
        del args, kwargs
        _raise_deepep_unavailable()


if current_platform().is_nvidia and has_optional_package("deep_ep"):
    from deep_ep import Buffer
elif current_platform().is_ppu and has_optional_package("deep_ep"):
    from tokenspeed_kernel.thirdparty.sail_deep_ep import get_buffer_class

    Buffer = get_buffer_class()
else:
    Buffer = _MissingBuffer


def _get_available_gpu_memory(gpu_id: int, empty_cache: bool = True) -> float:
    if torch.cuda.current_device() != gpu_id:
        logger.warning(
            f"current device is not {gpu_id!s}, but {torch.cuda.current_device()!s}, "
            "which may cause useless memory allocation for torch CUDA context.",
        )
    if empty_cache:
        torch.cuda.empty_cache()
    free_gpu_memory, _ = torch.cuda.mem_get_info(gpu_id)
    return free_gpu_memory / (1 << 30)


class DeepEPMode(Enum):
    normal = "normal"
    low_latency = "low_latency"
    auto = "auto"

    def enable_normal(self):
        return self in [DeepEPMode.normal, DeepEPMode.auto]

    def enable_low_latency(self):
        return self in [DeepEPMode.low_latency, DeepEPMode.auto]

    def resolve(self, low_latency: bool | None):
        """Pick the concrete mode for one dispatch/combine round.

        Args:
            low_latency: Whether the caller wants the low-latency legs for this
                round. Only consulted by ``auto``; the caller must derive it
                from a value all ranks in the group agree on (e.g. "every rank
                is decoding") because the two modes are separate collectives.

        Returns:
            ``DeepEPMode.normal`` or ``DeepEPMode.low_latency``.
        """
        if self != DeepEPMode.auto:
            return self
        if low_latency is None:
            raise ValueError(
                "DeepEPMode.auto requires an explicit low_latency decision per "
                "dispatch/combine round"
            )
        return DeepEPMode.low_latency if low_latency else DeepEPMode.normal


class DeepEPDispatchMode(IntEnum):
    NORMAL = auto()
    LOW_LATENCY = auto()


class DeepEPBuffer:
    _buffer = None
    _dispatch_mode: DeepEPDispatchMode | None = None
    _hidden_size: int | None = None
    _num_max_dispatch_tokens_per_rank: int | None = None
    _num_experts: int | None = None
    _deepep_mode: DeepEPMode | None = None

    @classmethod
    def get_deepep_buffer(
        cls,
        group: dist.ProcessGroup,
        hidden_size: int,
        param_bytes: int,
        deepep_mode: DeepEPMode,
        num_max_dispatch_tokens_per_rank: int = None,
        num_experts: int = None,
    ):
        if cls._buffer is not None:
            cls._check_reuse(
                hidden_size,
                deepep_mode,
                num_max_dispatch_tokens_per_rank,
                num_experts,
            )
            return cls._buffer

        cls._hidden_size = hidden_size
        cls._num_max_dispatch_tokens_per_rank = num_max_dispatch_tokens_per_rank
        cls._num_experts = num_experts
        cls._deepep_mode = deepep_mode

        num_nvl_bytes, num_rdma_bytes = 0, 0
        if deepep_mode.enable_normal():
            hidden_bytes = hidden_size * param_bytes
            for config in (
                Buffer.get_dispatch_config(group.size()),
                Buffer.get_combine_config(group.size()),
            ):
                num_nvl_bytes = max(
                    config.get_nvl_buffer_size_hint(hidden_bytes, group.size()),
                    num_nvl_bytes,
                )
                num_rdma_bytes = max(
                    config.get_rdma_buffer_size_hint(hidden_bytes, group.size()),
                    num_rdma_bytes,
                )
        if deepep_mode.enable_low_latency():
            assert num_max_dispatch_tokens_per_rank is not None
            assert num_experts is not None and num_experts % group.size() == 0
            num_rdma_bytes = max(
                Buffer.get_low_latency_rdma_size_hint(
                    num_max_dispatch_tokens_per_rank,
                    hidden_size,
                    group.size(),
                    num_experts,
                ),
                num_rdma_bytes,
            )

        # Calculate num_qps_per_rank consistently with DeepEP examples:
        # refer: https://github.com/deepseek-ai/DeepEP/blob/main/tests/test_internode.py#L235
        if deepep_mode == DeepEPMode.normal:
            num_qps_per_rank = Buffer.num_sms
        elif deepep_mode == DeepEPMode.low_latency:
            # refer: https://github.com/deepseek-ai/DeepEP/blob/main/tests/test_low_latency.py#L176
            num_qps_per_rank = num_experts // group.size()
        elif deepep_mode == DeepEPMode.auto:
            # low-latency and normal mode all need run
            num_qps_per_rank = max(Buffer.num_sms, num_experts // group.size())
        else:
            raise NotImplementedError

        free_gpu_memory_begin = _get_available_gpu_memory(torch.cuda.current_device())
        cls._buffer = Buffer(
            group,
            num_nvl_bytes,
            num_rdma_bytes,
            low_latency_mode=deepep_mode.enable_low_latency(),
            num_qps_per_rank=num_qps_per_rank,
            allow_mnnvl=_resolve_allow_mnnvl(torch.cuda.current_device()),
        )
        free_gpu_memory_end = _get_available_gpu_memory(torch.cuda.current_device())
        logger.info(
            f"DeepEPBuffer use memory {free_gpu_memory_begin - free_gpu_memory_end!s} "
            "GB",
        )
        return cls._buffer

    @classmethod
    def _check_reuse(
        cls,
        hidden_size: int,
        deepep_mode: DeepEPMode,
        num_max_dispatch_tokens_per_rank: int | None,
        num_experts: int | None,
    ) -> None:
        """Reject reuse requests the one process-wide buffer cannot serve.

        The buffer is sized once, from the first requesting layer. Silently
        handing it to a layer that needs more room (a larger hidden size, more
        experts, a bigger low-latency capacity, or a mode whose leg was never
        allocated) would corrupt dispatch instead of failing.
        """
        if hidden_size != cls._hidden_size or num_experts != cls._num_experts:
            raise ValueError(
                "DeepEP buffer was allocated for hidden_size="
                f"{cls._hidden_size}, num_experts={cls._num_experts}; cannot "
                f"reuse it for hidden_size={hidden_size}, "
                f"num_experts={num_experts}"
            )
        if deepep_mode.enable_normal() and not cls._deepep_mode.enable_normal():
            raise ValueError(
                "DeepEP buffer was allocated without the normal-mode legs; "
                f"cannot serve deepep_mode={deepep_mode.value}"
            )
        if deepep_mode.enable_low_latency():
            if not cls._deepep_mode.enable_low_latency():
                raise ValueError(
                    "DeepEP buffer was allocated without the low-latency legs; "
                    f"cannot serve deepep_mode={deepep_mode.value}"
                )
            if num_max_dispatch_tokens_per_rank > cls._num_max_dispatch_tokens_per_rank:
                raise ValueError(
                    "DeepEP low-latency buffer holds "
                    f"{cls._num_max_dispatch_tokens_per_rank} tokens per rank; "
                    f"cannot serve {num_max_dispatch_tokens_per_rank}"
                )

    @classmethod
    def clean_buffer(cls):
        if cls._buffer is None:
            return
        if not cls._buffer.low_latency_mode:
            return
        cls._buffer.clean_low_latency_buffer(
            cls._num_max_dispatch_tokens_per_rank,
            cls._hidden_size,
            cls._num_experts,
        )

    @classmethod
    def set_dispatch_mode_as_normal(cls):
        cls._dispatch_mode = DeepEPDispatchMode.NORMAL

    @classmethod
    def set_dispatch_mode_as_low_latency(cls):
        if cls._dispatch_mode == DeepEPDispatchMode.NORMAL:
            cls.clean_buffer()
        cls._dispatch_mode = DeepEPDispatchMode.LOW_LATENCY


def prepare_deepep_buffer(
    *,
    group: dist.ProcessGroup,
    hidden_size: int,
    num_experts: int,
    deepep_mode: str,
    max_dispatch_tokens_per_rank: int | None,
) -> None:
    """Reserve shared communication storage before the KV cache is sized.

    All EP ranks call this during common MoE weight processing. It performs no
    token dispatch and reuses a compatible buffer through the ordinary runtime
    acquisition path. Kernel-specific dispatcher settings remain unchanged.

    Args:
        group: The process group used by the selected DeepEP MoE plan.
        hidden_size: Width of unquantized dispatch inputs, not packed weights.
        num_experts: Global expert count across the process group.
        deepep_mode: Selected normal, low_latency or auto communication mode.
        max_dispatch_tokens_per_rank: Configured source-row capacity; may be
            None when only normal-mode buffers are required.

    Returns:
        None. Dispatchers later acquire the same persistent buffer.
    """
    if group is None:
        raise ValueError("DeepEP MoE plan is missing its process_group")
    if hidden_size <= 0 or num_experts <= 0:
        raise ValueError("DeepEP hidden size and expert count must be positive")
    mode = DeepEPMode(deepep_mode)
    if mode.enable_low_latency() and (
        max_dispatch_tokens_per_rank is None or max_dispatch_tokens_per_rank <= 0
    ):
        raise ValueError("DeepEP low-latency mode requires a positive token capacity")
    DeepEPBuffer.get_deepep_buffer(
        group=group,
        hidden_size=hidden_size,
        param_bytes=_DEEPEP_BUFFER_ELEMENT_BYTES,
        deepep_mode=mode,
        num_max_dispatch_tokens_per_rank=max_dispatch_tokens_per_rank,
        num_experts=num_experts,
    )


class _DeepEPDispatcherImplBase:
    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        router_topk: int,
        permute_fusion: bool,
        num_experts: int,
        num_local_experts: int,
        hidden_size: int,
        params_dtype: torch.dtype,
        deepep_mode: DeepEPMode,
        low_latency_max_num_tokens_per_gpu: int,
    ):
        self.group = group
        self.router_topk = router_topk
        self.permute_fusion = permute_fusion
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.hidden_size = hidden_size
        self.params_dtype = params_dtype
        self.deepep_mode = deepep_mode

        self.params_bytes = _DEEPEP_BUFFER_ELEMENT_BYTES
        self.num_max_dispatch_tokens_per_rank = low_latency_max_num_tokens_per_gpu

        self.handle = None

    def dispatch_a(
        self,
        hidden_states: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        raise NotImplementedError

    def dispatch_b(self, *args, **kwargs):
        raise NotImplementedError

    def combine_a(
        self,
        hidden_states: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        moe_origin_input: torch.Tensor = None,
    ):
        raise NotImplementedError

    def combine_b(self, *args, **kwargs):
        raise NotImplementedError

    def _get_buffer(self):
        raise NotImplementedError


class _DeepEPDispatcherImplNormal(_DeepEPDispatcherImplBase):
    def __init__(
        self,
        async_finish: bool,
        use_fp8: bool = False,
        ue8m0_scales: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.async_finish = async_finish
        self.use_fp8 = use_fp8
        self.ue8m0_scales = ue8m0_scales
        self.src2dst = None

    def dispatch_a(
        self,
        hidden_states: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        if self.use_fp8:
            # FP8 on the wire, mirroring the low-latency leg: dispatch carries
            # (fp8 tokens, 1x128 block scales) instead of a single bf16 tensor.
            if self.ue8m0_scales:
                from tokenspeed_kernel.ops.moe._deep_gemm.ue8m0 import (
                    per_token_group_quant_fp8_ue8m0,
                )

                # Power-of-two scales, in the token-major FP32 layout DeepEP
                # transmits (the repo's packed UE8M0 layout cannot be sent).
                hidden_states = per_token_group_quant_fp8_ue8m0(
                    hidden_states, _FP8_BLOCK
                )
            else:
                quantized, scales = quantize_fp8(
                    hidden_states,
                    granularity="token_group",
                    group_size=_FP8_BLOCK,
                )
                hidden_states = (quantized, scales)
        topk_idx = topk_idx.to(torch.int64)
        topk_weights = topk_weights.to(torch.float32)
        previous_event = Buffer.capture() if self.async_finish else None
        return hidden_states, topk_idx, topk_weights, previous_event

    def dispatch_b(self, hidden_states, topk_idx, topk_weights, previous_event):
        (
            hidden_states,
            topk_idx,
            topk_weights,
            num_recv_tokens_per_expert_list,
            event,
        ) = self._dispatch_core(hidden_states, topk_idx, topk_weights, previous_event)
        event.current_stream_wait() if self.async_finish else ()

        return (
            hidden_states,
            topk_idx,
            topk_weights,
            None,  # reorder_topk_ids
            num_recv_tokens_per_expert_list,
            None,  # seg_indptr
            None,  # masked_m
        )

    def _dispatch_core(
        self,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        previous_event,
    ):
        # Note: We intentionally do not switch devices here.
        # DeepEP buffer is initialized on a specific device context and
        # switching devices during dispatch can cause "invalid resource handle" errors.
        # The caller is responsible for ensuring tensors are on the correct device.
        buffer = self._get_buffer()
        (
            num_tokens_per_rank,
            num_tokens_per_rdma_rank,
            num_tokens_per_expert,
            is_token_in_rank,
            previous_event,
        ) = buffer.get_dispatch_layout(
            topk_idx,
            self.num_experts,
            previous_event=previous_event,
            async_finish=self.async_finish,
            allocate_on_comm_stream=previous_event is not None,
        )

        # In principle ``handle`` should travel alongside the dispatched tokens
        # into combine(). Today that path triggers a synchronization issue, so
        # keep the handle on the dispatcher instance instead.

        (
            recv_x,
            recv_topk_idx,
            recv_topk_weights,
            num_recv_tokens_per_expert_list,
            self.handle,
            event,
        ) = buffer.dispatch(
            x,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            is_token_in_rank=is_token_in_rank,
            num_tokens_per_expert=num_tokens_per_expert,
            previous_event=previous_event,
            async_finish=self.async_finish,
            allocate_on_comm_stream=(previous_event is not None) and self.async_finish,
            # Per-local-expert receive counts come back rounded up to this, so
            # the permuted buffer the grouped GEMM consumes is already tiled on
            # DeepGEMM's contiguous-layout block size.
            expert_alignment=_FP8_BLOCK,
        )

        return (
            recv_x,
            recv_topk_idx,
            recv_topk_weights,
            num_recv_tokens_per_expert_list,
            event,
        )

    def combine_a(
        self,
        hidden_states: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: tuple[torch.Tensor, torch.Tensor],
        moe_origin_input: torch.Tensor = None,
    ):
        previous_event = Buffer.capture() if self.async_finish else None
        return hidden_states, previous_event

    def combine_b(
        self,
        output: torch.Tensor,
        previous_event,
        topk_idx: torch.Tensor,
        topk_weights: tuple[torch.Tensor, torch.Tensor],
        moe_origin_input: torch.Tensor = None,
    ):
        hidden_states, event = self._combine_core(
            output, previous_event, topk_idx, topk_weights, moe_origin_input
        )
        event.current_stream_wait() if self.async_finish else ()
        self.handle = None
        self.src2dst = None
        return hidden_states

    def _combine_core(
        self,
        x: torch.Tensor,
        previous_event,
        topk_idx: torch.Tensor,
        topk_weights: tuple[torch.Tensor, torch.Tensor],
        moe_origin_input: torch.Tensor = None,
    ):
        topk_idx_ori, topk_weights_ori, topk_weights_recv = (
            (topk_idx, topk_weights[0], topk_weights[1])
            if moe_origin_input is not None
            else (topk_idx, None, topk_weights)
        )
        buffer = self._get_buffer()
        combine_args = {
            "x": x,
            "handle": self.handle,
            "async_finish": self.async_finish,
            "previous_event": previous_event,
            "allocate_on_comm_stream": previous_event is not None,
        }
        if moe_origin_input is not None:
            combine_args.update(
                {
                    "topk_weights": topk_weights_recv,
                    "topk_idx_ori": topk_idx_ori,
                    "topk_weights_ori": topk_weights_ori,
                    "x_ori": moe_origin_input,
                }
            )
        combined_x, _, event = buffer.combine(**combine_args)
        return combined_x, event

    def _get_buffer(self):
        DeepEPBuffer.set_dispatch_mode_as_normal()
        return DeepEPBuffer.get_deepep_buffer(
            self.group,
            self.hidden_size,
            self.params_bytes,
            self.deepep_mode,
            self.num_max_dispatch_tokens_per_rank,
            self.num_experts,
        )


class _DeepEPDispatcherImplLowLatency(_DeepEPDispatcherImplBase):
    def __init__(
        self,
        return_recv_hook: bool,
        use_fp8: bool = False,
        ue8m0_scales: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)

        """
        num_max_dispatch_tokens_per_rank: the actual batch size in the decoding engine should be less than 256
        https://github.com/deepseek-ai/DeepEP?tab=readme-ov-file#example-use-in-inference-decoding
        """
        self.return_recv_hook = return_recv_hook
        self.use_fp8 = use_fp8
        self.ue8m0_scales = ue8m0_scales

    def dispatch_a(
        self,
        hidden_states: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        # DeepEP needs contiguous tensors with standard strides, int64 expert
        # indices (C++ API requirement) and fp32 routing weights (precision).
        # No private copy is needed: the send-phase kernel stages the tokens into
        # the symmetric buffer before it returns, and stream order keeps these
        # tensors alive and unmodified until then. ``.to()`` already allocates a
        # fresh contiguous tensor whenever the dtype actually changes.
        if hidden_states.shape[0] > self.num_max_dispatch_tokens_per_rank:
            raise ValueError(
                f"low-latency dispatch got {hidden_states.shape[0]} tokens but "
                f"the buffer holds {self.num_max_dispatch_tokens_per_rank} per "
                "rank; raise --low-latency-max-num-tokens-per-gpu or route "
                "this batch through normal mode"
            )
        hidden_states = hidden_states.contiguous()
        topk_idx = topk_idx.to(torch.int64).contiguous()
        topk_weights = topk_weights.to(torch.float32).contiguous()
        hidden_states, masked_m, event, hook = self._dispatch_core(
            hidden_states,
            topk_idx,
            use_fp8=self.use_fp8,
        )
        return (
            hidden_states,
            topk_idx,
            topk_weights,
            masked_m,
            event,
            hook,
        )

    def dispatch_b(
        self,
        hidden_states,
        topk_idx,
        topk_weights,
        masked_m,
        event,
        hook,
    ):
        hook() if self.return_recv_hook else event.current_stream_wait()

        return (
            hidden_states,
            topk_idx,
            topk_weights,
            None,  # reorder_topk_ids
            None,  # num_recv_tokens_per_expert_list
            None,  # seg_indptr
            masked_m,
        )

    def _dispatch_core(
        self,
        hidden_states: torch.Tensor,
        topk_idx: torch.Tensor,
        use_fp8: bool = False,
    ):
        """
        # For H20, there will be an CUDA error: DeepEP/csrc/kernels/internode_ll.cu:337 'too many blocks in cooperative launch'.
        # Please make sure to change DeepEP code in internode_ll.cu dispatch / combine as below first and then reinstall.
        # More details refer: https://github.com/deepseek-ai/DeepEP/issues/15#issuecomment-2709715782

        diff --git a/csrc/kernels/internode_ll.cu b/csrc/kernels/internode_ll.cu
        index 76ae2e2..8ecd08f 100644
        --- a/csrc/kernels/internode_ll.cu
        +++ b/csrc/kernels/internode_ll.cu
        @@ -310,8 +310,8 @@ void dispatch(void* packed_recv_x, float* packed_recv_x_scales,
                    int num_topk, int num_experts, int rank, int num_ranks, bool use_fp8,
                    void* workspace, cudaStream_t stream, int phases) {
            constexpr int kNumMaxTopK = 9;
        -    constexpr int kNumWarpsPerGroup = 10;
        -    constexpr int kNumWarpGroups = 3;
        +    constexpr int kNumWarpsPerGroup = 8;
        +    constexpr int kNumWarpGroups = 4;
            EP_STATIC_ASSERT(kNumMaxTopK + 1 <= kNumWarpGroups * kNumWarpsPerGroup, "Too many top-k selections");

            const auto num_warps = kNumWarpGroups * kNumWarpsPerGroup;
        @@ -501,8 +501,8 @@ void combine(void* combined_x,
                    int num_combined_tokens, int hidden, int num_max_dispatch_tokens_per_rank,
                    int num_topk, int num_experts, int rank, int num_ranks,
                    void* workspace, cudaStream_t stream, int phases) {
        -    constexpr int kNumWarpsPerGroup = 10;
        -    constexpr int kNumWarpGroups = 3;
        +    constexpr int kNumWarpsPerGroup = 8;
        +    constexpr int kNumWarpGroups = 4;
            constexpr int kNumMaxTopk = 9;

            const auto num_warps = kNumWarpGroups * kNumWarpsPerGroup;
        """
        buffer = self._get_buffer()
        packed_recv_hidden, packed_recv_count, self.handle, event, hook = (
            buffer.low_latency_dispatch(
                hidden_states,
                topk_idx,
                self.num_max_dispatch_tokens_per_rank,
                self.num_experts,
                use_fp8=use_fp8,
                # Ask DeepEP to both round and pack the scales in the
                # column-major TMA layout its low-latency API exposes. On
                # sm100+ this can feed DeepGEMM's 1d1d recipe directly.
                round_scale=self.ue8m0_scales,
                use_ue8m0=self.ue8m0_scales,
                async_finish=not self.return_recv_hook,
                return_recv_hook=self.return_recv_hook,
            )
        )
        return packed_recv_hidden, packed_recv_count, event, hook

    def combine_a(
        self,
        hidden_states: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        moe_origin_input: torch.Tensor = None,
    ):
        hidden_states, event, hook = self._combine_core(
            hidden_states, topk_idx, topk_weights, moe_origin_input
        )
        return hidden_states, event, hook

    def combine_b(self, hidden_states, event, hook):
        hook() if self.return_recv_hook else event.current_stream_wait()
        return hidden_states

    def _combine_core(
        self,
        hidden_states: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        moe_origin_input: torch.Tensor = None,
    ):
        buffer = self._get_buffer()
        combine_kwargs = {}
        if moe_origin_input is not None:
            # Trees whose low-latency combine carries the identity-expert leg
            # (routing weight on a -1 id folds moe_origin_input back in) take
            # the original tokens as ``x_ori`` — and their device kernel
            # asserts the pointer whenever any routing weight is nonzero, so
            # it must be forwarded rather than dropped.
            combine_kwargs["x_ori"] = moe_origin_input
        combined_hidden_states, event, hook = buffer.low_latency_combine(
            hidden_states,
            topk_idx,
            topk_weights,
            self.handle,
            async_finish=not self.return_recv_hook,
            return_recv_hook=self.return_recv_hook,
            **combine_kwargs,
        )
        self.handle = None
        return combined_hidden_states, event, hook

    def _get_buffer(self):
        DeepEPBuffer.set_dispatch_mode_as_low_latency()
        return DeepEPBuffer.get_deepep_buffer(
            self.group,
            self.hidden_size,
            self.params_bytes,
            self.deepep_mode,
            self.num_max_dispatch_tokens_per_rank,
            self.num_experts,
        )


class DeepEPDispatcher:
    def __init__(
        self,
        config: Any,
        deepep_mode: DeepEPMode = DeepEPMode.auto,
        async_finish: bool = True,
        return_recv_hook: bool = True,
        use_fp8: bool = False,
        ue8m0_scales: bool = False,
    ):
        """Own one MoE layer's DeepEP dispatch/combine legs.

        Args:
            config: Layer geometry (top_k, num_experts, hidden_size, world_size,
                group, params_dtype, low_latency_max_num_tokens_per_gpu).
            deepep_mode: Which legs to allocate; ``auto`` allocates both and lets
                each round choose.
            async_finish: Normal-mode legs overlap with the current stream.
            return_recv_hook: Low-latency legs return a receive hook instead of
                waiting inline.
            use_fp8: Cast tokens to FP8 on the wire and return block scales.
            ue8m0_scales: Quantize with power-of-two scales, required when the
                consuming GEMM reads scales as UE8M0 (sm100+ DeepGEMM).
        """
        self.deepep_mode = deepep_mode

        common_kwargs = dict(
            group=config.group,
            router_topk=config.top_k,
            permute_fusion=True,
            num_experts=config.num_experts,
            num_local_experts=config.num_experts // config.world_size,
            hidden_size=config.hidden_size,
            params_dtype=config.params_dtype,
            deepep_mode=deepep_mode,
            low_latency_max_num_tokens_per_gpu=config.low_latency_max_num_tokens_per_gpu,
        )

        if self.deepep_mode.enable_low_latency():
            self._low_latency_dispatcher = _DeepEPDispatcherImplLowLatency(
                return_recv_hook=return_recv_hook,
                use_fp8=use_fp8,
                ue8m0_scales=ue8m0_scales,
                **common_kwargs,
            )
        if self.deepep_mode.enable_normal():
            self._normal_dispatcher = _DeepEPDispatcherImplNormal(
                async_finish=async_finish,
                use_fp8=use_fp8,
                ue8m0_scales=ue8m0_scales,
                **common_kwargs,
            )

    def dispatch(self, *args, **kwargs) -> tuple:
        self.dispatch_a(*args, **kwargs)
        return self.dispatch_b()

    def dispatch_a(
        self,
        hidden_states: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        low_latency: bool | None = None,
    ):
        topk_idx = topk_idx.to(torch.int64)
        inner_state = self._get_impl(low_latency).dispatch_a(
            hidden_states=hidden_states,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
        )
        self._dispatch_intermediate_state = low_latency, inner_state

    def dispatch_b(self):
        low_latency, inner_state = self._dispatch_intermediate_state
        del self._dispatch_intermediate_state
        return self._get_impl(low_latency).dispatch_b(*inner_state)

    def combine(self, *args, **kwargs) -> tuple:
        self.combine_a(*args, **kwargs)
        return self.combine_b()

    def combine_a(
        self,
        hidden_states: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        low_latency: bool | None = None,
        moe_origin_input: torch.Tensor = None,
    ):
        topk_idx = topk_idx.to(torch.int64)
        inner_state = self._get_impl(low_latency).combine_a(
            hidden_states=hidden_states,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            moe_origin_input=moe_origin_input,
        )
        self._combine_intermediate_state = (
            low_latency,
            inner_state,
            topk_idx,
            topk_weights,
            moe_origin_input,
        )

    def combine_b(self):
        low_latency, inner_state, topk_idx, topk_weights, moe_origin_input = (
            self._combine_intermediate_state
        )
        if self.deepep_mode.resolve(low_latency) == DeepEPMode.normal:
            inner_state = inner_state + (topk_idx, topk_weights, moe_origin_input)
        del self._combine_intermediate_state
        return self._get_impl(low_latency).combine_b(*inner_state)

    def _get_impl(self, low_latency: bool | None) -> _DeepEPDispatcherImplBase:
        resolved_deepep_mode = self.deepep_mode.resolve(low_latency)
        if resolved_deepep_mode == DeepEPMode.normal:
            return self._normal_dispatcher
        if resolved_deepep_mode == DeepEPMode.low_latency:
            return self._low_latency_dispatcher
        raise ValueError(f"Invalid deepep_mode: {self.deepep_mode}")
