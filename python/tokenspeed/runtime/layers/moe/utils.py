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
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import TYPE_CHECKING

from tokenspeed_kernel.platform import current_platform

if TYPE_CHECKING:
    import torch
    from tokenspeed_kernel.ops.moe.gluon import GluonPetitCapacity

    from tokenspeed.runtime.configs.model_config import ModelConfig
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.utils.server_args import ServerArgs

logger = logging.getLogger(__name__)


def mega_moe_capacity(*, is_dspark_draft: bool) -> int:
    """Return the largest per-rank input to MegaMoE for this worker's role."""
    from tokenspeed.runtime.utils.env import global_server_args_dict
    from tokenspeed.runtime.utils.spec_block_geometry import resolve_draft_query_width

    args = global_server_args_dict
    if is_dspark_draft:
        # V4.1 DSpark seeds context KV without running the draft experts.
        max_bs = args["max_num_seqs"] // args["mapping"].attn.dp_size
        return max_bs * resolve_draft_query_width(
            args["speculative_num_draft_tokens"], sample_from_anchor=True
        )

    role = args["disaggregation_mode"]
    decode_rows = 0
    if role != "prefill":
        # The decode graph ladder is capped at the rank's request limit.
        decode_rows = decode_tokens_per_rank(
            args["max_num_seqs"],
            args["mapping"].attn.dp_size,
            args["speculative_algorithm"],
            args["speculative_num_draft_tokens"],
        )
    if role == "decode":
        return decode_rows

    # Mixed batches and padded prefill graphs fit within the chunk budget.
    prefill_rows = args["chunked_prefill_size"] or 0
    if prefill_rows <= 0:
        max_model_len = args["max_model_len"]
        if max_model_len is None or max_model_len <= 0:
            raise ValueError(
                "MegaMoE requires a positive --max-model-len "
                "when chunked prefill is disabled"
            )
        prefill_rows = args["max_prefill_tokens"] + max_model_len
        if not args["disable_prefill_graph"]:
            prefill_rows = max(prefill_rows, args["prefill_graph_max_tokens"] or 0)
    return max(prefill_rows, decode_rows)


class RoutingMethodType(IntEnum):
    Default = 0
    Renormalize = 1
    DeepSeekV3 = 2
    Llama4 = 3
    RenormalizeNaive = 4
    TopK = 5
    SigmoidRenorm = 6
    MiniMax2 = 7
    Unspecified = 8


class All2AllBackend(Enum):

    NONE = "none"
    AGRS = "agrs"
    DEEPEP = "deepep"
    FLASHINFER = "flashinfer"
    GLUON_PETIT = "gluon_petit"

    @classmethod
    def _missing_(cls, value):
        if value is None:
            return cls.NONE
        for member in cls:
            if value == member.value:
                return member
        raise ValueError(f"No {cls.__name__} member for value {value}")

    def is_none(self):
        return self == All2AllBackend.NONE

    def is_deepep(self):
        return self == All2AllBackend.DEEPEP

    def is_gluon_petit(self):
        return self == All2AllBackend.GLUON_PETIT


class MoeBackend(Enum):

    AUTO = "auto"
    TRITON = "triton"
    GLUON = "gluon"
    MARLIN = "marlin"
    FLASHINFER_TRTLLM = "flashinfer_trtllm"
    FLASHINFER_CUTLASS = "flashinfer_cutlass"
    FLASHINFER_CUTEDSL = "flashinfer_cutedsl"
    FLASHINFER_CAKE = "flashinfer_cake"
    GLUON_PETIT = "gluon_petit"

    DEEP_GEMM = "deep_gemm"
    DEEP_GEMM_MEGA_MOE = "deep_gemm_mega_moe"
    MEGA_MOE = "mega_moe"

    @classmethod
    def _missing_(cls, value):
        # Built-in names describe runner-specific behavior. Plugin providers
        # participate through registration and need no new enum member here.
        from tokenspeed_kernel.registry import KernelRegistry

        # Name validation reads declarations; SDK availability belongs to planning.
        if not isinstance(value, str) or not any(
            spec.solution == value
            for spec in KernelRegistry.get().list_kernels(family="moe", mode="apply")
        ):
            return None
        member = object.__new__(cls)
        member._name_ = value
        member._value_ = value
        return cls._value2member_map_.setdefault(value, member)

    def is_auto(self):
        return self == MoeBackend.AUTO

    def is_triton(self):
        return self == MoeBackend.TRITON

    def is_gluon(self):
        return self == MoeBackend.GLUON

    def is_marlin(self):
        return self == MoeBackend.MARLIN

    def is_flashinfer_trtllm(self):
        return self == MoeBackend.FLASHINFER_TRTLLM

    def is_flashinfer_cutlass(self):
        return self == MoeBackend.FLASHINFER_CUTLASS

    def is_flashinfer_cutedsl(self):
        return self == MoeBackend.FLASHINFER_CUTEDSL

    def is_flashinfer_cake(self):
        return self == MoeBackend.FLASHINFER_CAKE

    def is_gluon_petit(self):
        return self == MoeBackend.GLUON_PETIT

    def is_deep_gemm(self):
        return self == MoeBackend.DEEP_GEMM

    def is_deep_gemm_mega_moe(self):
        return self == MoeBackend.DEEP_GEMM_MEGA_MOE

    def is_mega_moe(self):
        return self in (MoeBackend.MEGA_MOE, MoeBackend.DEEP_GEMM_MEGA_MOE)


class DeepEPMode(Enum):
    """Which DeepEP dispatch/combine legs a deployment may use.

    ``AUTO`` allocates both and lets every forward choose through
    :func:`use_deepep_low_latency`.
    """

    NORMAL = "normal"
    LOW_LATENCY = "low_latency"
    AUTO = "auto"

    def enable_normal(self) -> bool:
        return self in [DeepEPMode.NORMAL, DeepEPMode.AUTO]

    def enable_low_latency(self) -> bool:
        return self in [DeepEPMode.LOW_LATENCY, DeepEPMode.AUTO]

    def is_normal(self) -> bool:
        return self == DeepEPMode.NORMAL

    def is_low_latency(self) -> bool:
        return self == DeepEPMode.LOW_LATENCY

    def is_auto(self) -> bool:
        return self == DeepEPMode.AUTO


def use_deepep_low_latency(ctx: ForwardContext, attn_dp_size: int) -> bool:
    """Whether this forward should take DeepEP's low-latency legs.

    The low-latency dispatch is bounded by a preallocated per-GPU capacity
    (``--low-latency-max-num-tokens-per-gpu``), so only decode-shaped forwards
    fit; extend-shaped ones need the normal legs. The two are separate
    collectives, so every rank of the EP group must reach the same answer.

    Without DP attention the whole EP group forwards one batch, so the local
    ``forward_mode`` already is that shared answer. With DP attention each rank
    has its own batch and its own mode, and the only agreed-upon value is the
    replicated ``all_decode_or_idle`` flag -- so a single extending rank moves
    the entire group onto the normal legs.

    Args:
        ctx: Forward context for the current forward.
        attn_dp_size: Attention data-parallel degree, i.e. whether per-rank
            forward modes can diverge at all.

    Returns:
        True for the low-latency legs, False for the normal legs.
    """
    # A pinned mode leaves no choice: only AUTO allocates both legs, and a
    # low_latency-only deployment has no normal buffers to fall back to.
    mode = get_deepep_mode()
    if mode is DeepEPMode.LOW_LATENCY:
        return True
    if mode is DeepEPMode.NORMAL:
        return False
    if attn_dp_size > 1:
        return ctx.all_decode_or_idle
    return ctx.forward_mode is not None and ctx.forward_mode.is_decode_or_idle()


ALL2ALL_BACKEND: All2AllBackend | None = None
MOE_BACKEND: MoeBackend | None = None
DEEPEP_MODE: DeepEPMode | None = None
DISABLE_FLASHINFER_CUTLASS_MOE_FP4_ALLGATHER: bool | None = None


def initialize_moe_config(server_args: ServerArgs):
    global ALL2ALL_BACKEND
    global MOE_BACKEND
    global DEEPEP_MODE
    global DISABLE_FLASHINFER_CUTLASS_MOE_FP4_ALLGATHER

    ALL2ALL_BACKEND = All2AllBackend(server_args.all2all_backend)
    MOE_BACKEND = MoeBackend(server_args.moe_backend)
    DEEPEP_MODE = DeepEPMode(server_args.deepep_mode)
    DISABLE_FLASHINFER_CUTLASS_MOE_FP4_ALLGATHER = (
        server_args.disable_flashinfer_cutlass_moe_fp4_allgather
    )


def get_all2all_backend() -> All2AllBackend:
    global ALL2ALL_BACKEND
    if ALL2ALL_BACKEND is None:
        logger.warning("ALL2ALL_BACKEND is not initialized, using default backend")
        ALL2ALL_BACKEND = All2AllBackend.NONE
    return ALL2ALL_BACKEND


def get_moe_backend() -> MoeBackend:
    global MOE_BACKEND
    if MOE_BACKEND is None:
        logger.warning("MOE_BACKEND is not initialized, using auto backend")
        MOE_BACKEND = MoeBackend.AUTO
    return MOE_BACKEND


def get_deepep_mode() -> DeepEPMode:
    global DEEPEP_MODE
    if DEEPEP_MODE is None:
        logger.warning("DEEPEP_MODE is not initialized, using auto mode")
        DEEPEP_MODE = DeepEPMode.AUTO
    return DEEPEP_MODE


@dataclass(frozen=True)
class MoeLiveRequests:
    """A MoE apply kernel that routes only a padded replay's live rows.

    Attributes:
        apply_kernel_name: The registered MoE apply kernel that reads ``pair``.
        pair: The device's int32 ``(live, padded)`` counts, shape ``[2]``:
            requests in a padded decode replay, token rows in a prefill
            stage; ``(1, 1)`` routes every row.
    """

    apply_kernel_name: str
    pair: torch.Tensor


def moe_live_requests(
    backend: MoeBackend, device: torch.device | str
) -> MoeLiveRequests | None:
    """The live-request pair ``backend``'s MegaMoE kernel reads, or None.

    Every launch of that kernel, target and drafter alike, dispatches and
    combines only the first ``num_tokens * live // padded`` of its rows. A
    padded graph replay writes its counts into the pair before it runs and
    (1, 1) after, so its filler rows reach no expert. Both writers take the
    pair from here, so a backend serves both or neither: ForwardStepRunner
    around a padded decode replay, and PrefillGraph around each stage of a
    narrowed attention-DP prefill replay (``dp_prefill_graph_live_counts``).

    A prefill stage writes token-row counts, one row per token with its live
    rows first. A padded decode replay writes request counts, so its share is
    exactly the live rows only when every model calling the kernel passes it
    its attention-DP group's whole padded batch, request-major, with the same
    number of rows for every request and the filler requests last.
    ForwardStepRunner arms the pair only under such layouts
    (``mega_moe_stages_whole_batches``) and unpacked queries; a model that
    reorders or slices those rows before the MoE would lose live rows.

    Args:
        backend: The configured MoE backend.
        device: The device whose pair to return.

    Returns:
        The kernel and its pair, or None when the backend's kernels route
        every row.
    """
    # The pair is staging state shared by every MegaMoE layer, target and
    # drafter alike, not a kernel op: hooks on a registered kernel are reached
    # through a MoE layer's plan, and the decode runner holds no MoE layer.
    if backend.is_mega_moe():
        from tokenspeed_kernel.ops.moe.deep_gemm import mega_moe_live_requests

        return MoeLiveRequests(
            "deep_gemm_mxfp4_mega_moe_apply", mega_moe_live_requests(device)
        )
    if backend.is_gluon_petit():
        from tokenspeed_kernel.ops.moe.gluon import gluon_petit_live_requests

        return MoeLiveRequests(
            "gluon_petit_mxfp4_megamoe_apply", gluon_petit_live_requests(device)
        )
    return None


def decode_tokens_per_rank(
    max_num_seqs: int,
    attn_dp_size: int,
    speculative_algorithm: str | None,
    speculative_num_draft_tokens: int | None,
) -> int:
    """Tokens one attention-DP rank feeds a full decode step: its share of
    --max-num-seqs, each request at the speculative verify width.

    Args:
        max_num_seqs: The server's ``--max-num-seqs``.
        attn_dp_size: The number of attention data-parallel ranks.
        speculative_algorithm: The speculative algorithm, or None without
            speculation.
        speculative_num_draft_tokens: The tokens each request verifies per
            step. Resolved whenever ``speculative_algorithm`` is set; None, and
            unused, without speculation.
    """
    verify_tokens = (
        speculative_num_draft_tokens if speculative_algorithm is not None else 1
    )
    return max_num_seqs // attn_dp_size * verify_tokens


def gluon_petit_model_capacity(
    server_args: ServerArgs,
    model_config: ModelConfig,
    draft_model_config: ModelConfig | None,
) -> GluonPetitCapacity | None:
    """Gluon Petit's per-rank token capacity for the served models, or None
    without Petit on CDNA4.

    The smallest capacity among the routed-expert shapes the target's model
    class and the draft's report (``get_routed_expert_shape``) at this EP size;
    a draft class that reports none has no routed experts. Raises ValueError
    when the target reports no shape, or a shape Petit does not serve.
    """
    if server_args.all2all_backend != "gluon_petit" or not current_platform().is_cdna4:
        return None
    # A capacity query for the selected backend, not a kernel call: no plan to
    # select through the registry exists before the model is built.
    from tokenspeed_kernel.ops.moe.gluon import gluon_petit_capacity

    from tokenspeed.runtime.model_loader import get_model_architecture

    model_class, architecture = get_model_architecture(model_config)
    if not hasattr(model_class, "get_routed_expert_shape"):
        raise ValueError(
            f"--all2all-backend gluon_petit sizes its workspace from the model's "
            f"routed experts, but {architecture} does not report them; implement "
            f"{model_class.__name__}.get_routed_expert_shape"
        )
    shapes = [model_class.get_routed_expert_shape(model_config.hf_config)]
    if draft_model_config is not None:
        draft_class, _ = get_model_architecture(draft_model_config)
        if hasattr(draft_class, "get_routed_expert_shape"):
            shapes.append(
                draft_class.get_routed_expert_shape(draft_model_config.hf_config)
            )
    ep_size = server_args.mapping.moe.ep_size
    capacities = []
    for shape in shapes:
        capacity = gluon_petit_capacity(
            shape.num_experts,
            shape.top_k,
            shape.hidden_size,
            shape.intermediate_size,
            ep_size,
        )
        if capacity is None:
            raise ValueError(
                f"Gluon Petit MegaMoE has no profile for {shape} at EP{ep_size}"
            )
        capacities.append(capacity)
    return min(capacities, key=lambda capacity: capacity.max_tokens_per_rank)
