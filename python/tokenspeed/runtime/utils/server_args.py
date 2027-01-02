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

"""The arguments of the server."""

import argparse
import dataclasses
import json
import math
import os
import random
import socket
import warnings
from collections.abc import Sequence
from typing import Literal

from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.configs.checkpoints import CheckpointConfig
from tokenspeed.runtime.configs.numerics import (
    BITWISE_ENVELOPES,
    BLOCKWISE_LOGPROB_ORDERS,
    DSA_SLOT_ORDERS,
    LAYER_BOUNDARY_NORMS,
    LOGPROB_ORDERS,
    MLA_LORA_SCALES,
    MOE_COMBINE_ORDERS,
    NUMERICS_ENVELOPES,
    RL_BITWISE_SAMPLING_BACKENDS,
    ROUTER_TOPKS,
    SAMPLING_STREAMS,
    YARN_FREQUENCY_DEVICES,
    YARN_RAMP_MASK_DEVICES,
    resolve_numerics_envelope,
)
from tokenspeed.runtime.distributed.mapping import Mapping, _resolve_parallelism_sizes
from tokenspeed.runtime.execution.drafter.eagle_harness.config import (
    validate_server_args as validate_eagle_harness_args,
)
from tokenspeed.runtime.metrics.config import resolve_metrics_options
from tokenspeed.runtime.models.engram_group_store import tcp_store_address
from tokenspeed.runtime.moe.dispatch_algorithm import (
    EP_DISPATCH_ALGORITHMS,
    STATIC_EP_DISPATCH_ALGORITHMS,
)
from tokenspeed.runtime.utils import (
    get_amdgpu_memory_capacity,
    get_colorful_logger,
    get_nvgpu_memory_capacity,
    is_valid_ipv6_address,
    maybe_model_redirect,
    nullable_str,
)
from tokenspeed.runtime.utils.launcher import check_dist_init_port, detect_topology
from tokenspeed.runtime.utils.network import (
    is_port_available,
    join_host_port,
    split_host_port,
)
from tokenspeed.runtime.utils.spec_block_geometry import (
    BLOCK_SPEC_ALGORITHMS,
    BLOCK_SPEC_RULES,
)

logger = get_colorful_logger(__name__)

_SHORT_PREFILL_AGING_MODES = ("bypass", "wait-rounds", "none", "wait-time")

# Spec-decode overshoot spans the physical KV extent must absorb past the
# logical context_len. The overlap scheduler steps a finished request at most
# ONE extra iteration (the depth-1 event loop commits the previous step every
# round, so the Finish event reaches the C++ scheduler before the next plan).
# The device cuts a round at max_new_tokens and stops the request, but a
# finish only the control plane decides (a stop string) leaves the rounds
# uncut, so verify can still commit past context_len for exactly that window:
#   1. the finishing step's own accept (up to spec_num_tokens past the limit),
#   2. the single lingering step's accept,
#   3. the lingering step laying out its next draft block after that accept.
# Hence 3 spans. Everything written past context_len belongs to a request
# whose output is already truncated by max_new_tokens; the garbage KV is
# evicted with the request one step later.
_SPEC_OVERSHOOT_SPANS = 3


def spec_rope_positions(context: int, verify_width: int) -> int:
    """How many positions a RoPE table needs for a context.

    The RoPE kernels index the table by raw position, and speculative
    decoding writes up to ServerArgs.spec_context_pad positions past the
    context (_SPEC_OVERSHOOT_SPANS verify widths). The table covers the
    context, that pad and one more verify width of headroom; the verify width
    is 0 without speculative decoding.
    """
    return context + (_SPEC_OVERSHOOT_SPANS + 1) * verify_width


# Speculative algorithms a prefill server runs on the chunk pipeline
# (--pipeline-parallel-size > 1). The drafter executes on the last stage, the
# only stage that samples: an MTP (NextN) draft needs only that stage's final
# hidden states, and DSPARK produces its draft context across stages. EAGLE3
# is excluded because its aux taps come from several stages and nothing
# carries them through the stage boundary. See
# ServerArgs.resolve_disaggregation.
PIPELINE_SPEC_ALGORITHMS = ("DSPARK", "MTP")
#: Drafters fed by the target's aux hidden-state taps (``eagle3_layers_to_capture``).
AUX_CAPTURE_SPEC_ALGORITHMS = ("EAGLE3", "EAGLE4")
#: Drafters that propose one token per draft step (a chain of steps + 1 tokens, or a tree).
STEP_SPEC_ALGORITHMS = ("EAGLE3", "EAGLE4", "MTP")
#: Drafters whose prefill rounds replay graphs recorded at each request count.
EXTEND_GRAPH_SPEC_ALGORITHMS = (*STEP_SPEC_ALGORITHMS, "DFLASH", "DSPARK")
# Drafters whose topk=1 chain can record sampled proposals for block
# verification (flashinfer or triton) or synthetic rejection (flashinfer).
# Block verification reads a dense q, which every DFLASH draft records under
# it: a base draft's rows, a v2 Domino corrector's candidate pool and a DFlash2
# walk's candidates.
BLOCK_REJECTION_ALGORITHMS = ("DSPARK", "EAGLE3", "DFLASH")
# Verify rules, named as vLLM's rejection_sample_method.
REJECTION_SAMPLE_METHODS = ("standard", "block", "synthetic")


def expert_placement_requested(server_args) -> bool:
    """Whether serving needs an expert placement beyond the trivial identity.

    Redundant experts, a non-trivial initial location, load recording and
    online rebalancing all need the placement tables
    (``moe/expert_location.py``); plain EP serving does not and keeps its
    routing untouched.
    """
    return (
        server_args.ep_num_redundant_experts > 0
        or (
            server_args.draft_ep_num_redundant_experts is not None
            and server_args.draft_ep_num_redundant_experts > 0
        )
        or server_args.init_expert_location != "trivial"
        or server_args.expert_distribution_recorder_mode is not None
        or server_args.enable_eplb
    )


def _checkpoint_architectures(
    model: str,
    revision: str | None,
    download: bool = False,
    download_dir: str | None = None,
) -> list[str] | None:
    """The ``architectures`` of ``model``'s ``config.json``: from the model
    directory (or synced object-store metadata cache), else from the local
    Hugging Face cache, else, with ``download``, by downloading that file alone
    as ``get_config`` resolves a hub id (HF_HUB_OFFLINE keeps it to the cache;
    a ModelScope id is not looked up on the Hugging Face Hub). None when it
    cannot be read.
    """
    if not model:
        return []
    from tokenspeed.runtime.model_loader.object_store import (
        is_object_store_uri,
        resolve_checkpoint_metadata_dir,
    )

    local_dir = resolve_checkpoint_metadata_dir(
        model,
        download_dir=download_dir,
        sync=download,
    )
    if local_dir is not None:
        path = os.path.join(local_dir, "config.json")
    elif is_object_store_uri(model):
        return None
    else:
        from tokenspeed.runtime import model_hub
        from tokenspeed.runtime.utils.env import envs

        try:
            path = model_hub.try_to_load_from_cache(
                model, "config.json", revision=revision
            )
            if (
                not isinstance(path, str)
                and download
                and not envs.TOKENSPEED_USE_MODELSCOPE.get()
            ):
                from tokenspeed.runtime.model_loader.weight_utils import get_lock

                with get_lock(model):
                    path = model_hub.hf_hub_download(
                        model,
                        "config.json",
                        revision=revision,
                        local_files_only=model_hub.is_offline(),
                    )
        except Exception:  # not a repo id, offline and not cached, unreachable
            return None
        if not isinstance(path, str):
            return None
    try:
        with open(path) as file:
            config = json.load(file)
    except (OSError, ValueError):
        return None
    architectures = config.get("architectures") if isinstance(config, dict) else None
    return list(architectures) if isinstance(architectures, list) else []


# Checkpoint architectures with decode monokernels (--decode-monokernel). A
# model adds its architecture here with its monokernel seam.
DECODE_MONOKERNEL_ARCHITECTURES = (
    "DeepseekV41ForCausalLM",
    # GLM-5.3-Flash, under its own name and its checkpoints' legacy one.
    "Glm53FlashForConditionalGeneration",
    "Glm5NextForConditionalGeneration",
    "GlmLoopForConditionalGeneration",
    "GlmMoeDsaForCausalLM",
    "Inkling2ForConditionalGeneration",
    "Inkling2LoopForConditionalGeneration",
    "MuseSparkForConditionalGeneration",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
)
# Checkpoint architectures that run --dense-fp8-small-m's FP8 projections.
DENSE_FP8_SMALL_M_ARCHITECTURES = ("MuseSparkForConditionalGeneration",)
# Target architectures whose MTP drafts take --speculative-draft-moe-
# quantization. Qwen4 MoE targets run the Qwen4-Exp runtime and share its MTP
# draft.
DRAFT_MOE_QUANTIZATION_ARCHITECTURES = (
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4MoeForCausalLM",
    "Qwen4MoeForConditionalGeneration",
)
# Target architectures whose MTP drafts take --speculative-draft-lm-head-
# quantization (their drafts implement quantize_lm_head).
DRAFT_LM_HEAD_QUANTIZATION_ARCHITECTURES = (
    *DRAFT_MOE_QUANTIZATION_ARCHITECTURES,
    # GLM-5.3-Flash, under its own name and its checkpoints' legacy one.
    "Glm53FlashForConditionalGeneration",
    "Glm5NextForConditionalGeneration",
)
# Draft architectures with decode monokernels, and the target architectures
# whose drafts they serve. Under --decode-monokernel such a draft of such a
# target takes the switch too; any other draft (a Qwen3.8 target's DFlash2
# draft, a Muse Spark target's other drafts) keeps its regular layers.
DRAFT_MONOKERNEL_TARGETS = {
    "DFlash2DraftModel": ("MuseSparkForConditionalGeneration",),
    "GlmLoopForConditionalGenerationNextN": ("GlmLoopForConditionalGeneration",),
    "GlmMoeDsaForCausalLMNextN": ("GlmMoeDsaForCausalLM",),
    # The same-checkpoint DSpark draft of a DeepSeek V4.1 target.
    "DeepseekV41ForCausalLMDSpark": ("DeepseekV41ForCausalLM",),
    # The MTP draft of a Qwen3.8 target (hf_transformers_utils renames the
    # draft's architecture to it).
    "Qwen4ExpForCausalLMNextN": (
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
    ),
}


def draft_takes_decode_monokernel(
    switch: bool, target_architectures: list[str], draft_architectures: list[str]
) -> bool:
    """Whether a draft under ``--decode-monokernel`` (``switch``) builds its
    layers from its monokernel class: only a draft in DRAFT_MONOKERNEL_TARGETS
    of one of the targets it lists."""
    return switch and any(
        target in DRAFT_MONOKERNEL_TARGETS.get(draft, ())
        for draft in draft_architectures
        for target in target_architectures
    )


def decode_monokernel_refusal(architectures: list[str]) -> str | None:
    """Why ``--decode-monokernel`` cannot serve a checkpoint of
    ``architectures``, or None when a monokernel exists for one of them."""
    if any(a in DECODE_MONOKERNEL_ARCHITECTURES for a in architectures):
        return None
    return (
        f"--decode-monokernel: no decode monokernel for {architectures or 'this model'} "
        f"(models with one: {', '.join(DECODE_MONOKERNEL_ARCHITECTURES)})"
    )


def draft_quantization_refusal(
    architectures: list[str],
    speculative_algorithm: str | None,
    served_architectures: tuple[str, ...],
) -> str | None:
    """Why a draft-only quantization option cannot serve a target of
    ``architectures`` drafting with ``speculative_algorithm``, or None when
    its MTP draft takes it.

    Args:
        architectures: The target checkpoint's architectures.
        speculative_algorithm: The ``--speculative-algorithm`` value.
        served_architectures: The target architectures whose MTP drafts take
            the option (``DRAFT_LM_HEAD_QUANTIZATION_ARCHITECTURES`` or
            ``DRAFT_MOE_QUANTIZATION_ARCHITECTURES``).
    """
    if speculative_algorithm == "MTP" and any(
        a in served_architectures for a in architectures
    ):
        return None
    return (
        f"no quantized draft for {architectures or 'this model'} with "
        f"--speculative-algorithm {speculative_algorithm} (MTP drafts of: "
        f"{', '.join(served_architectures)})"
    )


def dense_fp8_small_m_refusal(architectures: list[str]) -> str | None:
    """Why ``--dense-fp8-small-m`` cannot serve a checkpoint of
    ``architectures``, or None when one of them runs its FP8 projections."""
    if any(a in DENSE_FP8_SMALL_M_ARCHITECTURES for a in architectures):
        return None
    return (
        f"no FP8 projections for {architectures or 'this model'} (models with "
        f"them: {', '.join(DENSE_FP8_SMALL_M_ARCHITECTURES)})"
    )


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {value!r}")


def _uint16(value: str) -> int:
    """argparse type for values packed as a two-byte identity (``<H``)."""
    index = int(value)
    if not 0 <= index <= 0xFFFF:
        raise argparse.ArgumentTypeError(f"value must be in [0, 65535], got {value}")
    return index


def _nonempty_str(value: str) -> str:
    """argparse type for string flags that must not be empty."""
    if not value.strip():
        raise argparse.ArgumentTypeError("value must be a non-empty string")
    return value


def kernel_override_env_key(family: str, mode: str) -> str:
    """The variable ``tokenspeed_kernel.selection.select_kernel`` reads."""
    return f"TOKENSPEED_KERNEL_OVERRIDE_{family.upper()}_{mode.upper()}"


def validate_context_parallel_roles(
    *,
    kvp_size: int,
    dcp_size: int,
    qcp_size: int,
    disaggregation_mode: str,
) -> None:
    """Validate KVP/DCP roles and the PD-prefill-only QCP layout.

    Aggregated and PD decode engines require explicit DCP matching KVP.
    """
    if dcp_size < 1:
        raise ValueError(
            f"--decode-context-parallel-size must be a positive integer, got {dcp_size}"
        )
    if kvp_size > 1 and disaggregation_mode not in ("null", "prefill", "decode"):
        raise ValueError(
            "--kv-parallel-size > 1 requires --disaggregation-mode null, prefill "
            f"or decode (got {disaggregation_mode!r})"
        )
    if qcp_size > 1:
        if disaggregation_mode != "prefill":
            raise ValueError(
                "--query-context-parallel-size > 1 requires --disaggregation-mode "
                f"prefill (got {disaggregation_mode!r}): the query shard is a "
                "prefill-role layout whose decode arm runs every row on every "
                "rank (the drafter's steps only), which no engine serving "
                "steady-state decode should pay"
            )
        if kvp_size not in (1, qcp_size):
            raise ValueError(
                "--query-context-parallel-size must equal --kv-parallel-size "
                f"when KVP is enabled (got qcp={qcp_size}, kvp={kvp_size}): "
                "page owners must span the whole query shard group"
            )
    if dcp_size > 1:
        if disaggregation_mode not in ("null", "decode"):
            raise ValueError(
                "--decode-context-parallel-size > 1 requires --disaggregation-mode "
                f"null or decode (got {disaggregation_mode!r})"
            )
        if dcp_size != kvp_size:
            raise ValueError(
                "--decode-context-parallel-size must equal --kv-parallel-size "
                f"(got dcp={dcp_size}, kvp={kvp_size}): every rank of the KVP "
                "group owns pages of every request, so all of them merge the "
                "partials"
            )
    elif kvp_size > 1 and disaggregation_mode in ("null", "decode"):
        raise ValueError(
            f"--kv-parallel-size > 1 on --disaggregation-mode {disaggregation_mode} requires "
            f"--decode-context-parallel-size {kvp_size}: decode over sharded "
            "pages is DCP, and the launch names it explicitly"
        )


# Muse Spark's --owned-attention-output choices.
OWNED_ATTENTION_OUTPUTS = ("reduce-scatter", "all-to-all")
# Muse Spark's --prefill-collective-payload choices (the Iris state's
# MUSE_PAYLOADS; a test checks they match).
PREFILL_COLLECTIVE_PAYLOADS = ("bf16", "int8-block16")
# --allreduce-quantization choices: the payload formats of the quantized fused
# all-reduce + residual + RMSNorm (tokenspeed_kernel's
# QUANTIZED_ALL_REDUCE_FORMATS), or none.
ALLREDUCE_QUANTIZATIONS = ("none", "int8", "fp8")


DEFAULT_LINEAR_ATTN_HISTORY_CAPACITY = 16
FLASHINFER_GDN_VERIFY_BACKENDS = ("flashinfer", "flashinfer_paged")


def validate_linear_attn_history_capacity(capacity: int, *, verify_width: int) -> int:
    """Return a capacity large enough for a full verify window and its int32 count."""
    if type(capacity) is not int or not verify_width <= capacity < (1 << 31):
        raise ValueError(
            "Linear-attention history capacity must be an integer less than 2**31 "
            f"and at least the verify window of {verify_width} tokens (got {capacity!r})"
        )
    return capacity


def _require_choice(flag: str, value: str, choices: tuple[str, ...]) -> None:
    """Refuse a launch value outside ``flag``'s closed set of ``choices``.

    ServerArgs is the one place a closed-set flag is validated; consumers
    read the resolved value and trust it.
    """
    if value not in choices:
        raise ValueError(f"{flag} must be one of {list(choices)}, got {value!r}")


def validate_qcp(
    *,
    qcp_size: int,
    attn_tp_size: int,
    attn_dp_size: int,
    dense_tp_size: int,
    moe_tp_ep_size: int,
    enable_mixed_batch: bool,
) -> None:
    """Reject query-context-parallel layouts the first landing does not serve.

    QCP shards an extend forward's rows over the attention TP group; the
    decode arm serves only the drafter's steps, every row on every rank.
    These are the layout gaps that rule; the role and size relations live in
    ``validate_context_parallel_roles``, the shard width in ``Mapping``, and
    the backend, device and KV-cache capabilities in ``AttnConfig``, which
    sees them resolved. ``qcp_size == 1`` is off and passes.
    """
    if qcp_size == 1:
        return
    if attn_dp_size != 1:
        raise ValueError(
            "--query-context-parallel-size > 1 requires attention DP 1 (got "
            f"attn_dp_size={attn_dp_size}): the sampled-row table of a shard is "
            "per DP group and the DP metadata gather does not carry it"
        )
    if dense_tp_size not in (1, attn_tp_size) or moe_tp_ep_size not in (
        1,
        attn_tp_size,
    ):
        raise ValueError(
            "--query-context-parallel-size > 1 requires --dense-tp-size and the "
            f"MoE TP x EP group to be 1 or the attention TP width {attn_tp_size} "
            f"(got dense {dense_tp_size}, MoE {moe_tp_ep_size}): attention returns "
            "complete rows (head-replicated weights, or the head-TP tail), so the "
            "drafter's replicated decode rows are never scattered and a narrower "
            "dense or MoE group has no rows to gather"
        )
    if enable_mixed_batch:
        raise ValueError(
            "--query-context-parallel-size > 1 does not support "
            "--enable-mixed-batch: a MIXED round would carry sharded extend rows "
            "and replicated decode rows in one forward"
        )


def _filesystem_type(path: str) -> str:
    """The type of the filesystem whose mount point is ``path``'s longest
    prefix in ``/proc/self/mounts``; ``path`` need not exist yet."""
    path = os.path.realpath(path)
    best, fs_type = "", "unknown"
    with open("/proc/self/mounts") as mounts:
        for line in mounts:
            fields = line.split()
            mount_point = fields[1].replace("\\040", " ")
            inside = path == mount_point or path.startswith(
                mount_point.rstrip("/") + "/"
            )
            if inside and len(mount_point) >= len(best):
                best, fs_type = mount_point, fields[2]
    return fs_type


@dataclasses.dataclass
class ServerArgs:
    # Model and tokenizer
    model: str
    tokenizer: str | None = None
    tokenizer_mode: str = "auto"
    load_format: str = "auto"
    model_loader_extra_config: str | dict | None = None
    trust_remote_code: bool = False
    dtype: str = "auto"
    kv_cache_dtype: str = "auto"
    kv_cache_quant_method: str = "none"
    quantization: str | None = None
    quantization_param_path: nullable_str = None
    max_model_len: int | None = None
    device: str = "cuda"
    served_model_name: str | None = None
    revision: str | None = None
    language_model_only: bool = False

    # The frontend handshake endpoint dialed by each engine rank: the
    # frontend binds the handshake/input/output sockets of the msgpack wire.
    data_parallel_address: str = "127.0.0.1"
    # Default chosen to avoid the 20000-29999 range used for derived
    # per-worker handshake ports and common rendezvous defaults of
    # co-located services.
    data_parallel_rpc_port: int = 30500
    zmq_engine_index: int = 0

    # Engine host and base port for derived control-plane endpoints.
    host: str = "127.0.0.1"
    port: int = 8000

    # Memory and scheduling
    gpu_memory_utilization: float | None = None
    gpu_memory_reserve_gib: float = dataclasses.field(default=0.0, kw_only=True)
    max_num_seqs: int | None = None
    # Additional resident requests per attention-DP rank; forwards still use
    # max_num_seqs. Omission adds one rank-local batch on decode; zero disables
    # the extra capacity.
    disaggregation_decode_extra_slots: int | None = None
    max_total_tokens: int | None = None
    chunked_prefill_size: int | None = None
    max_prefill_tokens: int = 8192
    # Optional bound on summed per-request KV pages in a local prefill batch.
    chunk_prefill_kv_size: int | None = None
    # Opt-in, prefill servers: the most tokens a prefill chunk that cannot
    # finish its prompt gives up, page-aligned, so that bootstrapped prompts
    # waiting behind it that fit whole run in the same forward
    # (docs/design/scheduler.md section 1.1). 0 is off; at most half of
    # chunked_prefill_size; a decode server ignores it.
    prefill_chunk_yield_tokens: int = 0
    enable_mixed_batch: bool = False
    # Decode rounds owed to the running decodes after each prefill round; 0 is
    # off (docs/design/scheduler.md §3.3).
    prefill_decode_interval: int = 0
    # The same, owed even while an overdue prompt suspends the interval.
    prefill_decode_min_interval: int = 0
    # The most back-to-back prefill rounds an overdue prompt may suspend the
    # interval for; 0 keeps the unbounded suspension.
    max_consecutive_prefill_rounds: int = 0
    # The interval is owed only while at least this many requests are ready
    # to decode; below it --max-consecutive-prefill-rounds still ends a run of
    # prefill rounds that hold a decode back. 0 always owes the interval.
    prefill_interval_min_decoding: int = 0
    # None preserves the legacy short-prefill flag and its default FIFO order.
    prefill_scheduling_policy: str | None = None
    enable_short_prefill_first: bool = False
    short_prefill_aging: str = "bypass"
    short_prefill_wait_seconds: int | None = None
    # The fused engine's prefill-delay gate (docs/design/prefill-delay.md):
    # prefill work is held for a window of decode rounds and then batched, so
    # a scattered prompt does not interrupt every rank's decode. Unset keeps
    # the engine planning prefill every round.
    # Rounds between ALL attempt points: every rank that would decode also
    # has prefill work, so the group's prefills land in the same rounds.
    prefill_attempt_interval: int | None = None
    # Rounds between ANY attempt points: one rank's backlog opens the gate,
    # bounding how long a prefill waits. Must be >= prefill_attempt_interval.
    prefill_any_attempt_interval: int | None = None
    # One prefill round per window: the round after a prefill round is not
    # an ALL point while any rank decodes, so a backlog does not drain in
    # consecutive prefill rounds. Requires prefill_attempt_interval.
    prefill_single_round: bool = False
    # Suffixes strictly below this threshold can use an early window.
    prefill_delay_min_tokens: int = dataclasses.field(default=0, kw_only=True)
    # Number of scheduling rounds after an empty ANY point that accept an early-window vote.
    prefill_delay_release_window: int = dataclasses.field(default=0, kw_only=True)
    # Opt-in: the prefill forward that spans a long prompt's last prefix-page
    # boundary before its replay tail (normally the final token) also writes
    # the recurrent state there, where hybrid models publish a checkpoint;
    # no chunk is cut for it. The prompt end that checkpoint covers and a
    # fused finish past the prompt end then publish no state and no KV tail:
    # a next turn that re-renders the end of the prompt and its reply cannot
    # resume there. A finish also demotes the in-forward checkpoint its
    # conversation published two turns back, which both cache tiers then evict
    # early. On a prefill server a prompt too short for the in-forward
    # checkpoint whose end lies inside a page publishes no state and no KV tail
    # there either (docs/design/scheduler.md section 1.2).
    enable_state_checkpoint_in_forward: bool = False
    # Hybrid models: a State checkpoint a later request's checkpoint extends
    # ranks, under cache pressure, as if last used this many new requests ago. None
    # is the scheduler's default, 16 times the per-rank batch size.
    checkpoint_retention_requests: int | None = None
    prefix_cache_evict_policy: str = "lru"
    kv_cache_proactive_eviction_watermark: float | None = None
    kv_cache_proactive_eviction_fraction: float | None = None
    prefix_cache_gds_prefill_cost: list[float] | None = None
    prefix_cache_gds_disk_read_cost: list[float] | None = None
    # Checkpoints within this many later requests of the newest on their
    # branch rank as it does. None is the scheduler's default, 0.
    checkpoint_retention_leaf_distance: int | None = None
    checkpoint_retention_short_reply: list[int] | None = dataclasses.field(
        default=None, kw_only=True
    )
    # JSON on the CLI, normalized once to generic runtime options.
    kv_offload_config: str | dict | None = None
    # special kv cache
    mamba_ssm_dtype: str = "float32"

    # Other runtime options
    stream_interval: int = 1
    seed: int | None = None
    cpu_collective_timeout_seconds: float | None = None
    distributed_timeout_seconds: int | None = None
    bootstrap_send_timeout_seconds: float = 300.0
    download_dir: str | None = None
    # Used for customizing extensible models
    ext_yaml: str | None = None
    base_gpu_id: int = 0
    gpu_id_step: int = 1

    # Logging
    log_level: str = "info"
    enable_async_logging: bool = False
    enable_log_request_stats: bool = False
    enable_metrics: bool = False
    decode_log_interval: int = 40
    metrics_reporters: list[str] | None = None
    metrics_reporter_config: str | None = None
    # Port for the engine's Prometheus /metrics HTTP endpoint, served from the
    # engine's main process when --enable-metrics is on. None auto-allocates a
    # free port (logged at startup).
    metrics_port: int | None = None
    # Bind host for the /metrics endpoint. None binds the engine's --host.
    metrics_host: str | None = None
    app_key: str | None = None
    # Optional positive integer upper bounds for bucketing prefill execution
    # time by uncached prompt tokens (prompt_tokens - cached_tokens).
    prefill_execution_time_new_tokens_buckets: list[int] | None = None

    # Cache events
    kv_events_config: str | None = None

    # OTLP tracing: an OTLP/HTTP traces endpoint (a collector's /v1/traces,
    # Jaeger, Langfuse) and the share of requests it samples. 0 disables.
    otlp_traces_endpoint: str | None = None
    trace_sample_ratio: float = 0.0
    trace_provider: str | None = None

    # Version identifier for the model weights: the L3 cache's namespace,
    # which a flushed weight update that names a new version replaces.
    weight_version: str = "default"
    # Model Updater SDK (the ``UpdateWeightsFromMooncake`` control operation).
    # The config is an opaque JSON object handed to the SDK; the other three
    # are required with it and must stay unset without it (validated in
    # ``validate``).
    model_update_config: str | None = None
    # Import path of the SDK module exposing ``make_model_updater``,
    # ``ModelUpdaterConfig``, ``EngineType``, ``MooncakeWeightStore``,
    # ``FluentLlmEngineConfig`` and ``FluentLlmModelUpdateInitConfig``.
    model_update_sdk_module: str | None = None
    # ``EngineType`` member name the SDK resolves this engine as.
    model_update_engine_type: str | None = None
    # Whether an update also streams the speculative draft model's weights.
    model_update_draft_weights: Literal["retain", "refresh"] | None = None

    # Data parallelism
    data_parallel_size: int | None = None
    # Pipeline parallelism (prefill-only): number of stages. Only supported on
    # PD-disaggregated prefill servers; see resolve_disaggregation.
    pipeline_parallel_size: int = 1
    # Optional explicit per-stage layer counts, front to back (e.g.
    # "8,11,11,8"). Default None = even split, remainder to the front. Use to
    # lighten the embed (first) and lm_head (last) stages.
    pp_layer_partition: tuple[int, ...] | None = None

    # Expert parallelism
    ep_size: int = 1
    init_expert_location: str = "trivial"
    ep_num_redundant_experts: int = 0
    draft_ep_num_redundant_experts: int | None = None
    ep_dispatch_algorithm: (
        Literal[
            "static",
            "dynamic",
            "fake",
            "static_with_zero_expert",
            "dynamic_with_zero_expert",
        ]
        | None
    ) = None
    eplb_algorithm: str = "auto"
    # 'stat': int64 route counters per physical expert, read by the
    # EXPERT_LOAD profile activity and by --enable-eplb.
    expert_distribution_recorder_mode: Literal["stat"] | None = None
    # Online expert rebalancing requires a positive snapshot interval.
    enable_eplb: bool = False
    eplb_rebalance_num_iterations: int | None = None
    eplb_rebalance_layers_per_chunk: int | None = None
    eplb_window_size: int | None = None
    eplb_balance_draft: bool | None = None

    # Dense GEMM selection is independent of routed-expert kernels.
    dense_gemm_backend: str = "auto"
    # Online W8A8 for Qwen3.5/Qwen4-Exp attention projections only.
    enable_fp8_attn_proj: bool = False

    # MoE backend
    moe_backend: str = "auto"
    draft_moe_backend: str | None = None
    # GEMM2 atomic expert combine for unquantized FlashInfer CUTLASS MoE.
    moe_cutlass_fused_finalize: bool = True
    # Opt-in: run MXFP4 routed experts with FP8 activations (FlashInfer cutlass
    # W4A8 on Hopper). Off keeps the checkpoint's BF16 activation contract.
    moe_mxfp4_fp8_activation: bool = False
    all2all_backend: str = "none"
    deepep_mode: Literal["auto", "normal", "low_latency"] = "auto"
    disable_flashinfer_cutlass_moe_fp4_allgather: bool = False

    # KVStore
    enable_kvstore: bool = False
    kvstore_ratio: float = 2.0
    kvstore_size: int = 0
    kvstore_host_register_chunk_size: float = 0.0
    kvstore_host_register_serialize: bool = False
    release_host_cache_on_sleep: bool = False
    release_snapshot_on_sleep: bool = False
    kvstore_host_headroom_gib: int = 10
    kvstore_release_checkpoint_cache: bool = False
    kvstore_io_backend: str = "kernel"
    kvstore_huffman_config: str | None = None
    # When Device prefix-cache pages are copied to Host L2 (--kvstore-write-policy).
    kvstore_write_policy: str = "write_through"
    # The Host store hold (--kvstore-store-hold-max-plans/-blocks,
    # docs/design/scheduler.md section 2): how long a write-through store may
    # wait for a plan that carries other cache work. Wherever such stores
    # exist, None means 0 (no hold; see store_hold_caps); elsewhere only 0
    # (no hold) is accepted.
    kvstore_store_hold_max_plans: int | None = None
    kvstore_store_hold_max_blocks: int | None = None
    kvstore_evict_tail_checkpoints_first: bool = False
    # Optional L3 storage beneath the compact Host cache.
    encoder_storage_backend: str | None = dataclasses.field(default=None, kw_only=True)
    encoder_storage_backend_extra_config: str | None = dataclasses.field(
        default=None, kw_only=True
    )
    kvstore_storage_backend: str | None = None
    kvstore_storage_backend_extra_config: str | None = None
    # A paged L2 pool shared by every prefill rank, in place of their Host L2
    # (--shared-l2-config, a JSON object).
    shared_l2_config: str | None = None
    # Peer prefix sharing (docs/rfcs/0004-peer-prefix-sharing.md): the port
    # the node's replica leaders share for external control messages;
    # None turns it off.
    peer_prefix_port: int | None = None
    peer_prefix_preconnect: bool = False
    # The host other replicas and the router reach this replica's endpoint at;
    # its name is host:port. None takes this host's detected address.
    peer_prefix_host: str | None = None
    peer_prefix_answer_timeout_ms: int = 50
    peer_prefix_min_fetch_tokens: int = 256
    # Where a peer prefix lands: "device" (the request's admitted Device
    # pages) or "host" (Host blocks before its admission). Required with
    # peer sharing; no default.
    peer_prefix_landing_tier: str | None = None
    peer_prefix_max_host_landing_size: float | None = None
    # The Disk tier: the node's local SSD below Host L2
    # (docs/rfcs/0006-disk-tier.md). One directory per drive; None turns it
    # off. The I/O backend and the write budget have no default.
    disk_tier_paths: list[str] | None = None
    disk_tier_size_gb: float = 0.0
    disk_tier_io: str | None = None
    disk_tier_write_mbps: int | None = None
    disk_tier_config: str | None = None
    # Retraction snapshot pool (pinned Host, per rank) and its slot-state
    # arena rows: a retracted request is suspended with its image and
    # resumed by restore; a victim whose image does not fit is aborted
    # instead. Sized like the KVStore: an explicit size in gigabytes wins
    # (0 = not set), else a ratio of this rank's Device KV capacity (an
    # explicit 0 disables the pool: every capacity block then aborts its
    # victim), else derived at device build -- 0.1 of the Device KV without
    # L2, the tails of ``retraction_snapshot_max_requests`` images with L2
    # (cache/l2/sizing.py). When 0, the request cap derives from rank-local
    # resident capacity, including decode extra slots (resolve_retraction_snapshot_options).
    retraction_snapshot_host_gb: float = 0.0
    retraction_snapshot_ratio: float | None = None
    retraction_snapshot_max_requests: int = 0
    # Test knob: every |N| plans the scheduler retracts the oldest quiescent
    # Decoding (N > 0) or Prefilling (N < 0) request without capacity
    # pressure, to exercise the suspend/restore path. 0 (off) in serving.
    debug_force_retraction_interval: int = 0
    # None preserves unlimited debug injection; a supplied cap is positive.
    # Capacity-triggered retractions do not consume this per-admission budget.
    debug_force_retraction_max_per_request: int | None = None

    # Multi-node distributed serving. ``None`` means "not given by the user",
    # which is what lets the launcher environment fill them in.
    dist_init_addr: str | None = None
    nnodes: int | None = None
    node_rank: int | None = None

    # Hugging Face model config overrides in JSON
    hf_overrides: str = "{}"
    extra_server_args: dict[str, object] = dataclasses.field(default_factory=dict)

    # Kernel backend
    attention_backend: str | None = None
    min_kv_split: int | None = None
    kda_backend: str = "auto"
    # Records kept per history slot and layer, including the verify window.
    linear_attn_history_capacity: int | None = None
    # Compatibility input for KDA targets.
    kda_history_capacity: int | None = None
    drafter_attention_backend: str | None = None
    # BLASST skip-softmax sparsity, gluon MHA prefill only (gfx950). 0.0
    # (default) is exact dense attention; see --skip-softmax-threshold help.
    skip_softmax_threshold: float = 0.0
    # None permits direct FP8 reads only. A BF16 KV copy requires True.
    enable_qsa_prefill_bf16_scratch: bool | None = None
    enable_ple_hot_cache: bool = False
    sampling_backend: str | None = None
    # Accepted for compatibility and ignored: flashinfer always samples from
    # its batch stream, deepinfer and draft proposals from per-request streams.
    sampling_stream: str | None = None
    dp_sampling: bool = False
    dp_sampling_min_bs: int | None = None
    attention_use_fp4_indexer_cache: bool | None = None
    use_trtllm_ragged_deepseek_prefill: bool | None = None

    # KV parallelism: shard the full-history KV pages page-cyclically over a
    # consecutive subgroup of attention TP (1 = off).
    kv_parallel_size: int = 1
    # Decode context parallelism in aggregated or PD decode engines: attend owned
    # pages and merge the partials across the KVP group (1 = off; equals
    # kv_parallel_size when on). Names the compute; the backends key the DCP
    # path on the mapping's kvp_size, which the drafter's steps on a sharded
    # prefill engine take as well.
    decode_context_parallel_size: int = 1
    # Query context parallelism on the PD prefill role: shard every extend
    # forward's rows over the attention TP group (1 = off; equals
    # kv_parallel_size when on).
    query_context_parallel_size: int = 1
    disable_deepseek_v41_token_blacklist: bool = False
    deepseek_v41_attention_query_swa_min_tokens: int = 4096
    deepseek_v41_attention_query_min_tokens: int = 1024
    deepseek_v41_attention_query_parallel_size: int = 1
    deepseek_v41_indexer_query_parallel_size: int = 1
    deepseek_v4_mega_moe_max_num_tokens: int = 0
    deepseek_v4_indexer_prefill_max_logits_mb: int = 512
    # DeepSeek V4.1 Engram host tables. Off by default (GPU-sharded).
    engram_host_table: bool = False
    engram_group_size: int | None = None
    engram_group_store: str | None = None
    engram_host_table_dir: str | None = None
    engram_host_table_layout: str = "auto"
    engram_host_table_alloc: str = "auto"
    engram_host_table_numa: str = "interleave"
    # Run each decoder layer's small decode steps as one persistent
    # monokernel launch (DECODE_MONOKERNEL_ARCHITECTURES). Off by default.
    decode_monokernel: bool = False
    # A directory for each rank's decode monokernel stuck-poll record file
    # (None: the records stay in pinned memory).
    monokernel_stuck_record_dir: str | None = None
    # A variable-loop Inkling2 checkpoint's loop passes (None: the
    # checkpoint's num_passes), and whether all passes of a core layer share
    # one KV cache (False: one per pass, the checkpoint's layout).
    inkling2_loop_num_passes: int | None = None
    inkling2_loop_share_cache: bool = False

    # Grammar backend. None means the checkpoint default has not been resolved.
    grammar_backend: str | None = None
    # Model-declared constrained decoding policy, reported through server info.
    constrained_decoding: Literal["requested", "always"] | None = None
    # Lets the host defer json_schema grammars past the model's reasoning
    # channel (``reasoning_structural_tag.reasoning_grammar``).
    reasoning_parser: str | None = None
    grammar_compile_timeout_secs: float = 30.0
    grammar_compile_max_retries: int = 2
    disable_any_whitespace: bool = False
    # Force the synchronous eager grammar fallback even on CUDA. Useful
    # for parity-testing against the captured-grammar path (output should
    # match; throughput will be lower since the sync stalls every step).
    disable_capturable_grammar: bool = False

    # Speculative decoding
    draft_model_path_use_base: bool | None = False
    speculative_config: str | None = None
    speculative_algorithm: str | None = None
    speculative_draft_model_path: str | None = None
    speculative_draft_model_revision: str | None = None
    speculative_draft_model_quantization: str | None = "unquant"
    # Draft-only quantization of an MTP draft's LM head and routed experts
    # (docs/configuration/server.md); "none" keeps them as loaded.
    speculative_draft_lm_head_quantization: str = "none"
    speculative_draft_moe_quantization: str = "none"
    speculative_num_steps: int = 3
    speculative_eagle_topk: int = 1
    speculative_num_draft_tokens: int | None = None
    enable_adaptive_verify: bool = False
    enable_dsv41_adaptive_dspark: bool = False
    dsv41_dspark_min_batch_size: int = 32
    synthetic_acceptance_length: float | None = None
    # Verify rule, named as vLLM's rejection_sample_method. "standard" is the
    # existing token-wise rule; "block" is block verification of a sampled
    # DSpark or EAGLE3 topk=1 chain; "synthetic" forces benchmark acceptance
    # lengths (set by --synthetic-acceptance-length).
    speculative_rejection_sample_method: Literal["standard", "block", "synthetic"] = (
        "standard"
    )
    speculative_greedy_drafts: bool = False
    enable_replay_ssm: bool = True
    gdn_verify_backend: str = "triton"
    enable_deferred_gdn_state: bool = False
    eagle3_layers_to_capture: str | None = None
    # EAGLE-Harness dynamic draft trees for EAGLE4 (see the flags' help).
    speculative_exec_mode: int = -1
    speculative_data_path: str | None = None
    speculative_compute_intensity: str = "high_intensity"
    # EAGLE-Harness chains: the verify width per live batch size ("MIN_BS:WIDTH,...", or "off").
    speculative_chain_width_table: str = "off"
    # Logprob support flags — all OFF by default. Enabling extends the
    # captured CUDA-graph footprint; requests asking for logprobs on a
    # server started without the matching flag will receive empty logprobs.
    enable_output_logprobs: bool = False
    # Fixed graph width for opt-in full-vocabulary binary output; 0 disables it.
    full_vocab_top_k: int = 0
    # Optional diagnostics over the same distribution as output logprobs.
    enable_output_cumulative_probs: bool = False
    # Sizing knob for prompt (input) logprobs: prompt rows pushed through the
    # LM head per chunk, bounding the transient [rows, vocab] logits
    # (chunk x vocab x (2 + 2 + 4) bytes: bf16 shard, bf16 gathered, fp32
    # log-softmax).
    input_logprob_chunk_tokens: int = 256

    # Runtime options
    disable_pdl: bool = False
    enable_prefix_caching: bool = True
    disable_kvstore: bool = False
    enforce_eager: bool = False
    enable_dp_local_cuda_graph: bool = False
    disable_cuda_graph_padding: bool = False
    disable_autotune: bool = False
    enable_startup_requests: bool = False
    enable_cudagraph_gc: bool = False
    disable_nccl_nvls: bool = False
    disable_symm_mem: bool = False
    disable_overlap_schedule: bool = False
    disable_tf32: bool = False
    force_deterministic_rsag: bool = False
    batch_invariant_collectives: bool = False
    disable_sampling_tp_sync: bool = False
    # Numerics envelope: "auto" keeps every performance default; "rl-bitwise"
    # asks for bitwise run-to-run and batch-composition invariance and the
    # trainer's operation order, and folds the determinism and trainer-order
    # switches below (resolve_numerics). Each folded switch can still be set
    # individually; the umbrella only ever tightens.
    numerics: str = "auto"
    # Muse Spark: the payload encoding of the owned-row prefill collectives
    # (the QKVG all-to-all and the attention and expert reduce-scatters) in
    # extend forwards. "bf16" transfers the rows as produced. "int8-block16"
    # transfers INT8 codes with an FP32 scale per 16 elements, decoded to BF16
    # by the receiver before the collective's arithmetic: 1.25 bytes an
    # element instead of 2, and a numerics change. Decode and verify forwards
    # stay BF16.
    prefill_collective_payload: str = "bf16"
    # Muse Spark: how owned-row prefill (extend) forwards return attention
    # outputs to the token owners. "reduce-scatter": every rank projects its
    # heads of all rows and the partial sums are reduce-scattered.
    # "all-to-all": each owner receives its rows of every rank's heads and
    # projects them through the whole output projection, gathered on every
    # rank after loading (128 MiB a layer, about 7.75 GiB a rank over 62
    # layers); fewer bytes, a different summation order. Refused where Iris
    # owned rows do not run.
    owned_attention_output: str = "reduce-scatter"
    # Muse Spark's dense FP8 projections on gfx950 (docs/configuration/server.md).
    dense_fp8_small_m: str = "none"
    # Trainer-operation-order switches (docs/design/numerics.md,
    # alignment.trainer). Each keeps the engine's own form by default and is
    # folded to the trainer's form by --numerics rl-bitwise.
    # Device that computes the deepseek_yarn linear ramp mask.
    yarn_ramp_mask_device: str = "cuda"
    # Device that computes deepseek_yarn powers, divisions and interpolation.
    yarn_frequency_device: str = "cuda"
    # Where LongCat-style MLA applies its sqrt(hidden / lora_rank) norm scales:
    # folded into the q_a/kv_a layernorm weights at load, or multiplied at
    # runtime after q_b_proj / kv_a_layernorm as the trainer does.
    mla_lora_scale: str = "folded"
    # The norm at each physical layer boundary (a layer's first norm, the
    # final norm): the fused add+norm kernel, or a bf16 `hidden + residual`
    # materialized first as the trainer does.
    layer_boundary_norm: str = "fused"
    # Correction-bias MoE routing: the fused CUDA kernel, or fp32 torch.softmax
    # + torch.topk(probs + bias) in PyTorch tie order as the trainer does.
    router_topk: str = "fused"
    # Order of the selected-token log-softmax: torch.log_softmax, or
    # Megatron's vocab-parallel cross-entropy over fixed 32768-wide vocab
    # blocks. Changes the reported logprobs only, never the sampled tokens.
    logprob_order: str = "torch"
    # How a token's routed-expert contributions meet across the MoE TP-EP
    # group: per-rank partials summed by the host (rank), or folded in fp32
    # slot order inside the MoE leaf as the trainer does (slot).
    moe_combine_order: str = "rank"
    # The order the sparse attention cores reduce a token's selected KV slots
    # in: as the top-k leaf emitted them (selection), or ascending (sorted,
    # batch-invariant whenever the selected set is).
    dsa_slot_order: str = "selection"
    # Storage of Kimi-K3.1's DSA indexer key plane; None keeps its default.
    # Other models refuse a set value.
    dsa_index_k_format: str | None = None
    indexer_logits_dtype: str = "float32"
    enable_prefill_throwaway: bool = False
    low_latency_max_num_tokens_per_gpu: int = 256
    max_cudagraph_capture_size: int | None = None
    disable_prefill_graph: bool | None = False
    disable_kda_prefill_graph: bool = False
    # Breakable prefill graph bucket cap: None = auto min(8192, chunk); 0 disables.
    prefill_graph_max_tokens: int | None = None
    # Explicit prefill bucket list; unset = the relative-stride ladder (see get_prefill_token_buckets).
    prefill_graph_capture_sizes: list[int] | None = None
    # CED decoder token rows. An empty or omitted list uses window-based sizes.
    prefill_graph_decoder_capture_token_sizes: list[int] | None = None
    # Request capacities for inline attention; unset keeps the minimum per bucket.
    prefill_graph_capture_batch_sizes: list[int] | None = None
    # Eager prefills pad to the row tile their model's fast paths take; refused
    # where none does.
    enable_eager_prefill_padding: bool = False
    cudagraph_capture_sizes: list[int] | None = None
    enable_nan_detection: bool = False
    enable_nvtx: bool = False
    weight_loader_prefetch_checkpoints: bool = True
    weight_loader_prefetch_num_threads: int = 8
    enable_memory_saver: bool = False
    # Dev: permit the reload_forward control call; nothing reloads until it arrives.
    allow_reload_forward: bool = False
    weight_memory_policy: Literal["cpu_backup", "discard"] | None = None
    acl_graph_memory_policy: Literal["discard", "cpu_backup"] = dataclasses.field(
        default="discard", kw_only=True
    )
    disable_cudagraph_memory_reserve: bool = False
    mla_disable_ragged: bool = False

    # parallel strategy
    nprocs_per_node: int | None = None
    world_size: int | None = None
    attn_tp_size: int | None = None
    # Decode-side layouts under attention DP: head-shard the MLA head
    # projections / vocab-shard the LM head over contiguous DP ranks, and
    # make the sharded o_proj / dense down_proj column-parallel on hidden so
    # no cross-rank reduction remains outside MoE (TP batch invariance).
    attn_head_tp_size: int | None = None
    # Rows per rank the head-TP Lamport exchanges are prepared for. The
    # scratch is allocated before graph capture, so larger forwards fall
    # back to the generic all-to-all instead of growing it at runtime.
    head_tp_exchange_max_rows: int = 256
    ple_table_layout: str = "global_sharded"
    lm_head_tp_size: int | None = None
    tp_batch_invariant: Literal["none", "attn", "attn+dense"] = "none"
    dense_tp_size: int | None = None
    moe_tp_size: int | None = None
    moe_weight_sharing_size: int | None = None
    dense_weight_sharing_size: int | None = None
    mapping: Mapping | None = None
    emulate_rank_zero: bool = False

    mla_chunk_multiplier: int = 4
    mm_attention_backend: str | None = None
    mm_encoder_tp_mode: Literal["weights", "data"] = "weights"

    # For PD/EPD disaggregation: "null", "prefill", "decode", or "encode" (vision-tower-only).
    enable_external_encoder: bool = False
    epd_admission_max_waiting: int | None = None
    epd_embedding_budget_mib: int | None = None
    disaggregation_mode: str = "null"
    # Prefill role only; None resolves to "early" there (resolve_disaggregation).
    disaggregation_decode_allocation_policy: str | None = None
    # None uses the default 60-second CancelAck wait.
    disaggregation_retirement_timeout: float | None = None
    disaggregation_bootstrap_port: int = 8998
    disaggregation_transfer_backend: str = "mooncake"
    disaggregation_ib_device: str | None = None
    disaggregation_layerwise_interval: int = 1
    # Opt-in: a PD prefill role streaming KV layerwise also replays the prefill
    # graphs of a model whose attention keeps every cache write at eager breaks
    # (ModelConfig.dsa_padded_prefill_replay).
    enable_layerwise_prefill_graph: bool = False

    # For communication + norm fusion
    comm_fusion_max_num_tokens: int = 2048
    enable_allreduce_fusion: bool = False
    # Payload format of the fused all-reduce + residual + RMSNorm launches
    # past comm_fusion_max_num_tokens rows (ALLREDUCE_QUANTIZATIONS); "none"
    # keeps those rows on the exact, unfused reduction.
    allreduce_quantization: str = "none"

    enable_expert_parallel: bool = False

    # Resolved in __post_init__; not options.
    _extra_server_args_ready: bool = dataclasses.field(
        default=False, init=False, repr=False, compare=False
    )
    _extra_server_args_cache: dict = dataclasses.field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __getstate__(self):
        # A worker reconstructs its shared plugin arguments from plain launch
        # values. Do not pickle plugin classes or another process's cache.
        return {**self.__dict__, "_extra_server_args_cache": {}}

    _grammar_backend_unset: bool = dataclasses.field(
        default=False, init=False, repr=False
    )
    _beam_checkpoint: bool | None = dataclasses.field(
        default=False, init=False, repr=False
    )
    _beam_grammar_none_warned: bool = dataclasses.field(
        default=False, init=False, repr=False
    )
    _speculative_widths_explicit: bool = dataclasses.field(
        default=False, init=False, repr=False
    )

    @property
    def spec_context_pad(self) -> int:
        """Tokens the physical KV extent must hold past the logical context_len.

        Zero without speculative decoding; see _SPEC_OVERSHOOT_SPANS for the
        derivation. Sizing consumers (page tables, graph capture widths) add
        this pad; user-semantic consumers (input validation, max_new_tokens
        folding, stop checks) keep the logical context_len.
        """
        if self.speculative_algorithm is None:
            return 0
        return _SPEC_OVERSHOOT_SPANS * int(self.speculative_num_draft_tokens)

    def store_hold_caps(self) -> tuple[int, int] | tuple[None, None]:
        """The Host store hold's (max plans, max blocks) for the scheduler:
        None, None where no pinned Host store exists, else the flags, 0 and 0
        (no hold) when they are not given."""
        if not self.holds_pinned_host_stores:
            return None, None
        if self.kvstore_store_hold_max_plans is None:
            return 0, 0
        return self.kvstore_store_hold_max_plans, self.kvstore_store_hold_max_blocks

    def validate_store_hold(self) -> None:
        """Check the Host store hold's two caps: given together, not
        negative, both 0 (no hold) or both positive, and positive only on a
        fused server with pinned Host stores (every prefill-server step
        carries a prefill chunk or no forward, so it holds nothing)."""
        hold = (self.kvstore_store_hold_max_plans, self.kvstore_store_hold_max_blocks)
        if hold == (None, None):
            return
        plans, blocks = hold
        if plans is None or blocks is None:
            raise ValueError(
                "--kvstore-store-hold-max-plans and --kvstore-store-hold-max-blocks "
                "must be given together"
            )
        if plans < 0 or blocks < 0:
            raise ValueError(
                "--kvstore-store-hold-max-plans and --kvstore-store-hold-max-blocks "
                f"must not be negative; got {plans} and {blocks}"
            )
        if (plans == 0) != (blocks == 0):
            raise ValueError(
                "--kvstore-store-hold-max-plans and --kvstore-store-hold-max-blocks "
                f"must both be 0 (no hold) or both positive; got {plans} and {blocks}"
            )
        if plans > 0 and (
            not self.holds_pinned_host_stores or self.disaggregation_mode == "prefill"
        ):
            raise ValueError(
                "positive --kvstore-store-hold-max-plans and --kvstore-store-hold-max-blocks "
                "apply only to --kvstore-write-policy write_through with the local "
                "Host L2 on a fused server"
            )

    def validate_prefix_cache_eviction(self) -> None:
        watermark = self.kv_cache_proactive_eviction_watermark
        fraction = self.kv_cache_proactive_eviction_fraction
        if (watermark is None) != (fraction is None):
            raise ValueError(
                "--kv-cache-proactive-eviction-watermark and "
                "--kv-cache-proactive-eviction-fraction must be set together"
            )
        if watermark is not None and not 0 < watermark < 1:
            raise ValueError(
                "--kv-cache-proactive-eviction-watermark must be in (0, 1)"
            )
        if fraction is not None and not 0 < fraction <= 1:
            raise ValueError("--kv-cache-proactive-eviction-fraction must be in (0, 1]")
        if watermark is not None and not self.enable_prefix_caching:
            raise ValueError("proactive eviction requires prefix caching")
        if self.prefix_cache_evict_policy not in ("lru", "gds"):
            raise ValueError("prefix-cache-evict-policy must be lru or gds")
        if self.checkpoint_retention_short_reply is not None and (
            self.disaggregation_mode != "null"
            or not self.enable_prefix_caching
            or not self.checkpoint_config.retention.demote_superseded
        ):
            raise ValueError(
                "--checkpoint-retention-short-reply requires fused serving, "
                "LRU, prefix caching and --enable-state-checkpoint-in-forward"
            )
        if self.kvstore_evict_tail_checkpoints_first and (
            self.kvstore_write_policy != "write_back"
            or self.prefix_cache_evict_policy != "lru"
            or not self.enable_prefix_caching
        ):
            raise ValueError(
                "--kvstore-evict-tail-checkpoints-first requires write_back, lru and prefix caching"
            )
        cost = self.prefix_cache_gds_prefill_cost
        disk_cost = self.prefix_cache_gds_disk_read_cost
        if disk_cost is not None:
            if self.prefix_cache_evict_policy != "gds" or self.disk_tier_paths is None:
                raise ValueError(
                    "prefix-cache-gds-disk-read-cost requires gds with a Disk tier"
                )
            if (
                len(disk_cost) != 2
                or not all(math.isfinite(v) for v in disk_cost)
                or disk_cost[0] < 0
                or disk_cost[1] <= 0
            ):
                raise ValueError("GDS Disk read cost requires finite A >= 0 and B > 0")
        elif (
            self.prefix_cache_evict_policy == "gds" and self.disk_tier_paths is not None
        ):
            raise ValueError(
                "GDS with Disk requires explicit --prefix-cache-gds-disk-read-cost A B"
            )
        if self.prefix_cache_evict_policy == "lru":
            if cost is not None:
                raise ValueError(
                    "prefix-cache-gds-prefill-cost requires the gds policy"
                )
            return
        if not self.enable_prefix_caching:
            raise ValueError("gds requires prefix caching")
        if cost is None or len(cost) != 2:
            raise ValueError(
                "gds requires explicit --prefix-cache-gds-prefill-cost D E"
            )
        d, e = cost
        if not math.isfinite(d) or d <= 0 or not math.isfinite(e) or e < 0:
            raise ValueError("GDS prefill cost requires finite D > 0 and E >= 0")

    def __post_init__(self):
        if self.cpu_collective_timeout_seconds is not None and not (
            0 < self.cpu_collective_timeout_seconds < float("inf")
        ):
            raise ValueError(
                "--cpu-collective-timeout-seconds must be finite and positive"
            )
        limits = self.checkpoint_retention_short_reply
        if limits is not None and (
            len(limits) != 3
            or not all(type(n) is int and 0 < n < 2**31 for n in limits)
            or limits[2] < 2
        ):
            raise ValueError(
                "--checkpoint-retention-short-reply requires three positive "
                "int32 token limits with MAX_REPLY at least 2"
            )
        self.validate_prefix_cache_eviction()
        self.validate_decode_extra_slots()
        self.validate_weight_memory_policy()
        self.validate_forward_reload()
        self.resolve_basic_defaults()
        self.resolve_model_defaults()
        self.resolve_launcher_topology()
        self.resolve_parallelism()
        self.resolve_memory_and_scheduling()
        self.resolve_kernel_backends()
        self.resolve_cache()
        self.resolve_speculative_decoding()
        if self.enable_memory_saver and self.device == "npu":
            from tokenspeed.runtime.utils.ascend_memory_saver_state import (
                validate_memory_saver_scope,
            )

            validate_memory_saver_scope(
                has_draft_weights=self.speculative_draft_model_path is not None,
                weight_policy=self.weight_memory_policy,
                draft_policy=self.model_update_draft_weights,
            )
        self.resolve_communication()
        self.resolve_numerics()
        self.resolve_disaggregation()
        self.normalize_adaptive_verify()
        self.validate_full_vocab_topk()
        self.validate_output_cumulative_probs()
        self.validate_dp_local_cuda_graph()
        self.validate_dsv41_adaptive_dspark()
        self.validate()
        self._extra_server_args_ready = True

    def validate_dp_local_cuda_graph(self):
        if not self.enable_dp_local_cuda_graph:
            return
        if self.disaggregation_mode in ("prefill", "encode"):
            raise ValueError("DP-local CUDA graphs require a decode-capable worker")
        if self.enforce_eager:
            raise ValueError("DP-local CUDA graphs require CUDA graphs")
        if self.speculative_algorithm != "DSPARK":
            raise ValueError("DP-local CUDA graphs currently require DSPARK")
        mega_moe_backends = ("mega_moe", "deep_gemm_mega_moe")
        if (
            self.moe_backend not in mega_moe_backends
            or (self.draft_moe_backend or self.moe_backend) not in mega_moe_backends
        ):
            raise ValueError(
                "DP-local CUDA graphs require MegaMoE for both target and draft"
            )
        if (
            self.mapping.attn.tp_size != 1
            or self.mapping.dense.tp_size != 1
            or self.mapping.moe.tp_size != 1
            or self.mapping.lm_head.tp_size != 1
            or self.mapping.attn.has_head_tp
            or self.pipeline_parallel_size != 1
            or self.kv_parallel_size != 1
            or self.decode_context_parallel_size != 1
            or self.query_context_parallel_size != 1
            or self.dp_sampling
        ):
            raise ValueError(
                "DP-local CUDA graphs require attention/dense/MoE/LM-head TP1, "
                "no head TP, PP1/KVP1/DCP1/QCP1 and no DP sampling"
            )
        # Block or synthetic verification of sampled drafts runs on the
        # fixed-width flashinfer verifier. Its collectives span only the
        # attention TP group, one rank here, so each rank replays it at its own
        # capacity.
        flashinfer_fixed_verify = (
            self.sampling_backend == "flashinfer"
            and self.speculative_rejection_sample_method in ("block", "synthetic")
        )
        if (
            self.sampling_backend not in ("deepinfer", "greedy", "sonic")
            and not flashinfer_fixed_verify
        ):
            raise ValueError(
                "DP-local CUDA graphs require deepinfer, greedy or sonic sampling, "
                "or flashinfer with block or synthetic verification"
            )

    def normalize_adaptive_verify(self):
        self.enable_adaptive_verify |= self.enable_dsv41_adaptive_dspark
        if self.enable_adaptive_verify and self.speculative_algorithm == "DSPARK":
            self.enable_dsv41_adaptive_dspark = True

    def validate_dsv41_adaptive_dspark(self) -> None:
        """Validate adaptive DeepSeek-V4.1 DSpark flags and backend pairing."""
        from tokenspeed.runtime.utils.env import envs

        if self.enable_adaptive_verify:
            if self.speculative_algorithm not in ("DSPARK", "DFLASH") or (
                self.enable_dsv41_adaptive_dspark
                and self.speculative_algorithm != "DSPARK"
            ):
                raise ValueError(
                    "adaptive verification requires a supported chain drafter"
                )
            if (
                self.synthetic_acceptance_length is not None
                or envs.TOKENSPEED_SPEC_SIMULATED_ACCEPT_LEN.get()
            ):
                raise ValueError("adaptive verification requires real acceptance")
        if self.enable_adaptive_verify and self.speculative_algorithm == "DFLASH":
            if self.numerics in BITWISE_ENVELOPES:
                raise ValueError(
                    f"adaptive DFlash is incompatible with --numerics {self.numerics} "
                    "because the verify width can change the sampled trajectory"
                )
            if self.linear_attn_history_capacity is not None:
                raise ValueError(
                    "adaptive DFlash does not support --linear-attn-history-capacity"
                )
            if self.enable_deferred_gdn_state:
                raise ValueError(
                    "adaptive verification does not support deferred GDN state"
                )
            if self.enable_output_cumulative_probs:
                raise ValueError(
                    "adaptive verification does not support --enable-output-cumulative-probs"
                )
            if self.enforce_eager:
                raise ValueError("adaptive DFlash requires CUDA graphs")
            if self.dp_sampling or self.speculative_draft_tree:
                raise ValueError(
                    "adaptive DFlash requires chain sampling without DP sampling"
                )
            if self.sampling_backend not in ("flashinfer", "triton", "deepinfer"):
                raise ValueError(
                    "adaptive DFlash requires a packed-capable sampler "
                    "(--sampling-backend flashinfer, triton or deepinfer)"
                )
        if (
            type(self.dsv41_dspark_min_batch_size) is not int
            or self.dsv41_dspark_min_batch_size < 1
        ):
            raise ValueError("DSpark minimum batch size must be a positive integer")
        if not self.enable_dsv41_adaptive_dspark:
            return
        if self.enforce_eager:
            raise ValueError("adaptive DSpark requires CUDA graphs")

        if self.speculative_algorithm != "DSPARK" or self.sampling_backend not in (
            "deepinfer",
            "greedy",
            "sonic",
        ):
            raise ValueError(
                "V4.1 adaptive verification requires DSPARK and deepinfer, greedy or sonic sampling"
            )
        if self.sampling_backend != "greedy" and self.mapping.attn.tp_size != 1:
            raise ValueError("Sampled adaptive V4.1 DSpark requires attention TP1")
        if not self.disable_prefill_graph:
            raise ValueError(
                "V4.1 adaptive verification requires --disable-prefill-graph"
            )
        if (
            self.kv_parallel_size != 1
            or self.decode_context_parallel_size != 1
            or self.query_context_parallel_size != 1
            or self.pipeline_parallel_size != 1
            or self.dp_sampling
        ):
            raise ValueError(
                "V4.1 adaptive verification requires QCP1/KVP1/DCP1 and PP1"
            )
        if (
            self.mapping.attn.has_head_tp
            or self.mapping.lm_head.tp_size != self.mapping.attn.tp_size
        ):
            raise ValueError(
                "adaptive DSpark requires head and vocabulary groups to follow attention TP"
            )
        if self.enable_output_cumulative_probs:
            raise ValueError(
                "V4.1 adaptive verification does not support "
                "--enable-output-cumulative-probs"
            )
        if (
            self.speculative_draft_tree
            or envs.TOKENSPEED_SPEC_SIMULATED_ACCEPT_LEN.get()
            or self.disable_sampling_tp_sync
        ):
            raise ValueError(
                "V4.1 adaptive verification requires chain sampling "
                "and TP synchronization"
            )

    def validate_full_vocab_topk(self):
        from tokenspeed.runtime.configs.numerics import BLOCKWISE_LOGPROB_ORDERS
        from tokenspeed.runtime.utils.env import envs

        if self.full_vocab_top_k == 0:
            return
        if not 1 <= self.full_vocab_top_k <= 128:
            raise ValueError("--full-vocab-top-k must be 0 (off) or between 1 and 128")
        if (
            not self.enable_output_logprobs
            or self.logprob_order not in BLOCKWISE_LOGPROB_ORDERS
        ):
            raise ValueError(
                "--full-vocab-top-k requires output logprobs and blockwise logprob order"
            )
        if self.mapping.has_pp or self.dp_sampling:
            raise ValueError(
                "--full-vocab-top-k requires full logits on each sampler and no pipeline"
            )
        if self.enable_adaptive_verify:
            # Packed adaptive queries do not preserve fixed-width score row order.
            raise ValueError(
                "--full-vocab-top-k does not support --enable-adaptive-verify (or --enable-dsv41-adaptive-dspark)"
            )
        if (
            self.synthetic_acceptance_length is not None
            or envs.TOKENSPEED_SPEC_SIMULATED_ACCEPT_LEN.get()
        ):
            raise ValueError("--full-vocab-top-k does not support synthetic acceptance")
        if self.eagle_harness and self.speculative_exec_mode == 2:
            raise ValueError(
                "--full-vocab-top-k does not support synthetic harness output tokens"
            )

    def validate_output_cumulative_probs(self):
        from tokenspeed.runtime.utils.env import envs

        if not self.enable_output_cumulative_probs:
            return
        if not self.enable_output_logprobs:
            raise ValueError(
                "--enable-output-cumulative-probs requires --enable-output-logprobs"
            )
        # Synthetic acceptance needs no check here: resolve_speculative_decoding
        # already refuses it with --enable-output-logprobs.
        if envs.TOKENSPEED_SPEC_SIMULATED_ACCEPT_LEN.get():
            raise ValueError(
                "--enable-output-cumulative-probs does not support "
                "TOKENSPEED_SPEC_SIMULATED_ACCEPT_LEN"
            )
        if self.speculative_draft_tree:
            raise ValueError(
                "--enable-output-cumulative-probs currently supports chain "
                "verification only, without draft trees or EAGLE-Harness"
            )
        if self.dp_sampling or self.mapping.has_attn_dp:
            raise ValueError(
                "--enable-output-cumulative-probs currently requires DP1 without DP sampling"
            )
        if self.pipeline_parallel_size != 1 or self.disaggregation_mode != "null":
            raise ValueError(
                "--enable-output-cumulative-probs currently requires one pipeline stage "
                "and aggregated serving"
            )

    def resolve_basic_defaults(self):
        resolve_metrics_options(self)
        self.model = maybe_model_redirect(self.model)

        if self.kv_cache_dtype == "fp8":
            self.kv_cache_dtype = "fp8_e4m3"

        self.resolve_config_aliases()

        if self.tokenizer_mode == "slow":
            logger.warning(
                "--tokenizer-mode slow is ignored: the engine always reads the "
                "gateway's tokenizer."
            )

        # Set missing default values
        if self.tokenizer is None:
            self.tokenizer = self.model

        if self.served_model_name is None:
            self.served_model_name = self.model

        if (
            self.ep_num_redundant_experts > 0
            or (
                self.draft_ep_num_redundant_experts is not None
                and self.draft_ep_num_redundant_experts > 0
            )
        ) and self.ep_dispatch_algorithm is None:
            self.ep_dispatch_algorithm = "static"

        if self.seed is None:
            self.seed = random.randint(0, 1 << 30)

        self._grammar_backend_unset = self.grammar_backend is None
        if self.grammar_backend is None:
            self.grammar_backend = "none"

    def resolve_model_defaults(self, download: bool = False):
        """Model defaults that must be known before any process starts.

        ModelConfig applies a model's other defaults in the scheduler, but TF32
        follows the environment the launch exports before it starts the
        scheduler (``engine._set_envs_and_config``), so the checkpoint is read
        here (``_checkpoint_architectures``). Beam serves without TF32: its FP32
        router hands rows past the decode GEMV leaf's 16 to a Torch FP32
        matmul, which TF32 would run with a 10-bit mantissa. Without the
        network, ``_beam_checkpoint`` is None for a hub id the cache does not
        hold yet; engine setup calls this again with ``download``.
        """
        architectures = _checkpoint_architectures(
            self.model,
            self.revision,
            download,
            download_dir=self.download_dir,
        )
        if (
            self.engram_group_size is not None
            and architectures is not None
            and "DeepseekV41ForCausalLM" not in architectures
        ):
            raise ValueError(
                f"Engram group shards require a DeepSeek V4.1 target, got {architectures}"
            )
        if (
            (
                self.owned_attention_output != "reduce-scatter"
                or self.prefill_collective_payload != "bf16"
            )
            and architectures is not None
            and "MuseSparkForConditionalGeneration" not in architectures
        ):
            raise ValueError(
                "--prefill-collective-payload and --owned-attention-output apply "
                "to Muse Spark's owned-row prefill only; this checkpoint is "
                f"{architectures}"
            )
        if self.decode_monokernel and architectures is not None:
            refusal = decode_monokernel_refusal(architectures)
            if refusal is not None:
                raise ValueError(refusal)
        if architectures is not None:
            for flag, value, served in self._draft_quantization_options():
                if value == "none":
                    continue
                refusal = draft_quantization_refusal(
                    architectures, self.speculative_algorithm, served
                )
                if refusal is not None:
                    raise ValueError(f"{flag} {value}: {refusal}")
        if self.dense_fp8_small_m != "none" and architectures is not None:
            refusal = dense_fp8_small_m_refusal(architectures)
            if refusal is not None:
                raise ValueError(
                    f"--dense-fp8-small-m {self.dense_fp8_small_m}: {refusal}"
                )
        self._beam_checkpoint = (
            None if architectures is None else "BeamForCausalLM" in architectures
        )
        if self._beam_checkpoint and not self.disable_tf32:
            self.disable_tf32 = True
            logger.info(
                "Beam default disable_tf32=True: the FP32 router runs without TF32."
            )
        if (
            self._beam_checkpoint
            and self._grammar_backend_unset
            and self.grammar_backend == "none"
        ):
            self.grammar_backend = "xgrammar"
            logger.info("Beam default grammar_backend=xgrammar.")
        elif (
            self._beam_checkpoint
            and not self._grammar_backend_unset
            and self.grammar_backend == "none"
            and not self._beam_grammar_none_warned
        ):
            self._beam_grammar_none_warned = True
            logger.warning(
                "Beam was explicitly launched with --grammar-backend none; "
                "constrained decoding requests will be rejected. This override is "
                "intended only for benchmarking."
            )

    def resolve_config_aliases(self):
        # Whether the block-drafter widths were given rather than defaulted.
        self._speculative_widths_explicit = (
            self.speculative_num_steps != ServerArgs.speculative_num_steps
            or self.speculative_num_draft_tokens is not None
        )

        if self.use_trtllm_ragged_deepseek_prefill is not None:
            self.mla_disable_ragged = not self.use_trtllm_ragged_deepseek_prefill

        # Classify explicit DSpark arguments before cache validation, matching
        # the speculative-config path below. Model aliases that resolve to the
        # target checkpoint must use the same fail-closed cache contract.
        if self.speculative_config is None and self.speculative_algorithm == "DSPARK":
            explicit_draft_model = self.speculative_draft_model_path
            if (
                self.draft_model_path_use_base
                or explicit_draft_model is None
                or maybe_model_redirect(explicit_draft_model) == self.model
            ):
                self.draft_model_path_use_base = True

        if self.speculative_config is not None:
            try:
                config = json.loads(self.speculative_config)
            except json.JSONDecodeError as exc:
                raise ValueError("--speculative-config must be valid JSON") from exc

            if not isinstance(config, dict):
                raise ValueError("--speculative-config must be a JSON object")

            if "synthetic_acceptance_length" in config:
                length = config["synthetic_acceptance_length"]
                if (
                    isinstance(length, bool)
                    or not isinstance(length, (int, float))
                    or not math.isfinite(length)
                ):
                    raise ValueError(
                        "synthetic_acceptance_length must be a finite number"
                    )
                if (
                    self.synthetic_acceptance_length is not None
                    and self.synthetic_acceptance_length != length
                ):
                    raise ValueError(
                        "--synthetic-acceptance-length conflicts with "
                        "synthetic_acceptance_length in --speculative-config"
                    )
                if self.synthetic_acceptance_length is None:
                    self.synthetic_acceptance_length = length

            if "rejection_sample_method" in config:
                rejection = config["rejection_sample_method"]
                if rejection not in REJECTION_SAMPLE_METHODS:
                    raise ValueError(
                        f"rejection_sample_method must be one of "
                        f"{REJECTION_SAMPLE_METHODS}, got {rejection!r}"
                    )
                if (
                    self.speculative_rejection_sample_method != "standard"
                    and self.speculative_rejection_sample_method != rejection
                ):
                    raise ValueError(
                        "--speculative-rejection-sample-method conflicts with "
                        "rejection_sample_method in --speculative-config"
                    )
                self.speculative_rejection_sample_method = rejection

            for removed in (
                "draft_sample_method",
                "enable_speculative_sampling",
                "spec_reject_draft_prob_threshold",
            ):
                if removed in config:
                    raise ValueError(
                        f"Remove {removed} from --speculative-config. Speculative decoding always uses rejection sampling."
                    )

            method = config.get("method")
            if method is not None and self.speculative_algorithm is None:
                self.speculative_algorithm = str(method).upper()

            draft_model = config.get("model")
            if draft_model is not None and self.speculative_draft_model_path is None:
                self.speculative_draft_model_path = str(draft_model)

            dspark_draft_model = self.speculative_draft_model_path
            dspark_uses_base_model = self.speculative_algorithm == "DSPARK" and (
                self.draft_model_path_use_base
                or dspark_draft_model is None
                or maybe_model_redirect(dspark_draft_model) == self.model
            )
            if dspark_uses_base_model:
                self.draft_model_path_use_base = True

            num_speculative_tokens = config.get("num_speculative_tokens")
            if num_speculative_tokens is not None:
                num_speculative_tokens = int(num_speculative_tokens)
                self._speculative_widths_explicit = True
                if self.speculative_algorithm == "DFLASH" or (
                    self.speculative_algorithm == "DSPARK"
                    and not dspark_uses_base_model
                ):
                    if self.speculative_num_draft_tokens is None:
                        self.speculative_num_draft_tokens = num_speculative_tokens
                    self.speculative_num_steps = max(num_speculative_tokens - 1, 0)
                elif self.speculative_algorithm == "DSPARK":
                    self.speculative_num_steps = num_speculative_tokens
                    if self.speculative_num_draft_tokens is None:
                        self.speculative_num_draft_tokens = num_speculative_tokens + 1
                else:
                    self.speculative_num_steps = num_speculative_tokens

        if self.speculative_eagle_topk != 1:
            if self.speculative_algorithm is None:
                raise ValueError(
                    f"--speculative-eagle-topk {self.speculative_eagle_topk} needs "
                    "--speculative-algorithm"
                )
            if self.speculative_num_draft_tokens is None:
                raise ValueError(
                    "--speculative-eagle-topk > 1 drafts a tree; set its node budget "
                    "with --speculative-num-draft-tokens"
                )
        if self.speculative_num_draft_tokens is None:
            self.speculative_num_draft_tokens = self.speculative_num_steps + 1

    def resolve_memory_and_scheduling(self):
        if current_platform().is_amd:
            gpu_mem = get_amdgpu_memory_capacity()
        elif current_platform().is_nvidia:
            gpu_mem = get_nvgpu_memory_capacity()
        else:
            # GPU memory is not known yet or no GPU is available.
            gpu_mem = None

        # Set GPU memory utilization.
        if self.gpu_memory_utilization is None:
            self.gpu_memory_utilization = 0.95
        if (
            not math.isfinite(self.gpu_memory_reserve_gib)
            or self.gpu_memory_reserve_gib < 0
        ):
            raise ValueError("--gpu-memory-reserve-gib must be finite and non-negative")

        # Set CUDA graph max capture size.
        if self.max_cudagraph_capture_size is None:
            # Based on detailed statistics, when serving TP1/TP2 models on lower-end GPUs with HBM<25G, you can either disable CUDA graph or set max_cudagraph_capture_size to a very small value to reduce graph memory overhead, with almost no impact on performance. TP4/TP8 serving still needs CUDA graph for high performance, and 80 is enough for lower-end GPUs.
            if gpu_mem is not None and gpu_mem < 25_000:
                if self.mapping.world_size < 4:
                    self.max_cudagraph_capture_size = 8
                else:
                    self.max_cudagraph_capture_size = 80
            elif self.speculative_algorithm:
                self.max_cudagraph_capture_size = 80
            else:
                self.max_cudagraph_capture_size = 160
            # A derived cap must not drop explicitly requested sizes.
            if self.cudagraph_capture_sizes:
                self.max_cudagraph_capture_size = max(
                    self.max_cudagraph_capture_size, max(self.cudagraph_capture_sizes)
                )
        elif (
            self.cudagraph_capture_sizes
            and max(self.cudagraph_capture_sizes) > self.max_cudagraph_capture_size
        ):
            raise ValueError(
                f"--cudagraph-capture-sizes includes {max(self.cudagraph_capture_sizes)}, "
                f"above --max-cudagraph-capture-size {self.max_cudagraph_capture_size}; "
                "raise the max or drop the larger sizes."
            )

        # Set max number of sequences.
        if self.max_num_seqs is None:
            if self.speculative_algorithm:
                self.max_num_seqs = 80
            else:
                self.max_num_seqs = 160

        if self.disaggregation_decode_extra_slots is None:
            self.disaggregation_decode_extra_slots = (
                self.max_num_seqs // self.mapping.attn.dp_size
                if self.disaggregation_mode == "decode"
                else 0
            )

    def resolve_kernel_backends(self):
        _require_choice(
            "--dense-gemm-backend",
            self.dense_gemm_backend,
            ("auto", "trtllm_cutedsl", "deepgemm"),
        )
        from tokenspeed.runtime.sampling.registry import (
            DEFAULT_SAMPLING_BACKEND,
            resolve_sampling_backend_name,
        )

        if self.sampling_backend is None and self.numerics in BITWISE_ENVELOPES:
            self.sampling_backend = (
                "greedy" if current_platform().is_amd else DEFAULT_SAMPLING_BACKEND
            )
        else:
            self.sampling_backend = resolve_sampling_backend_name(self.sampling_backend)
        if self.sampling_stream is not None:
            _require_choice("--sampling-stream", self.sampling_stream, SAMPLING_STREAMS)
            logger.warning(
                f"--sampling-stream {self.sampling_stream} is ignored: flashinfer "
                "samples from its batch stream, deepinfer from per-request streams"
            )
        # The numerics switches (docs/design/numerics.md) are closed sets.
        for flag, value, choices in (
            (
                "--yarn-ramp-mask-device",
                self.yarn_ramp_mask_device,
                YARN_RAMP_MASK_DEVICES,
            ),
            (
                "--yarn-frequency-device",
                self.yarn_frequency_device,
                YARN_FREQUENCY_DEVICES,
            ),
            ("--mla-lora-scale", self.mla_lora_scale, MLA_LORA_SCALES),
            ("--layer-boundary-norm", self.layer_boundary_norm, LAYER_BOUNDARY_NORMS),
            ("--router-topk", self.router_topk, ROUTER_TOPKS),
            ("--logprob-order", self.logprob_order, LOGPROB_ORDERS),
            ("--moe-combine-order", self.moe_combine_order, MOE_COMBINE_ORDERS),
            ("--dsa-slot-order", self.dsa_slot_order, DSA_SLOT_ORDERS),
            (
                "--allreduce-quantization",
                self.allreduce_quantization,
                ALLREDUCE_QUANTIZATIONS,
            ),
        ):
            _require_choice(flag, value, choices)

    def resolve_launcher_topology(self):
        """Fill in unset multi-node arguments from the launcher environment."""
        topology = detect_topology()
        if topology is None:
            self.nnodes = 1 if self.nnodes is None else self.nnodes
            self.node_rank = 0 if self.node_rank is None else self.node_rank
            return

        for flag, given, found in (
            ("--nnodes", self.nnodes, topology.nnodes),
            ("--node-rank", self.node_rank, topology.node_rank),
        ):
            if given is not None and given != found:
                raise ValueError(
                    f"{flag}={given} contradicts the {topology.source} environment, "
                    f"which reports {found}. Drop the flag to use the launcher's "
                    f"value, or correct the launch."
                )

        derived = []
        if self.nnodes is None:
            self.nnodes = topology.nnodes
            derived.append(f"--nnodes {self.nnodes}")
        if self.node_rank is None:
            self.node_rank = topology.node_rank
            derived.append(f"--node-rank {self.node_rank}")
        if self.dist_init_addr is None:
            check_dist_init_port(topology.dist_init_port)
            self.dist_init_addr = topology.dist_init_addr
            derived.append(f"--dist-init-addr {self.dist_init_addr}")
        if derived:
            logger.info(
                f"node {self.node_rank}/{self.nnodes} on {socket.gethostname()}: "
                f"derived from {topology.source}: {' '.join(derived)}"
            )

    def resolve_parallelism(self):
        world_size = self.world_size
        nprocs_per_node = self.nprocs_per_node
        nnodes = 1 if self.nnodes is None else self.nnodes
        pp_size = self.pipeline_parallel_size

        attn_tp_size = self.attn_tp_size
        attn_dp_size = self.data_parallel_size

        if world_size is None:
            world_size = pp_size
            if attn_tp_size is not None:
                world_size *= attn_tp_size
            if attn_dp_size is not None:
                world_size *= attn_dp_size
            logger.info(
                f"Inferred world_size ({world_size!s}) from attn_tp_size ("
                f"{attn_tp_size!s}) x attn_dp_size ({attn_dp_size!s}) x pp_size "
                f"({pp_size!s})",
            )
        else:
            logger.info(f"Specified world_size ({world_size!s})")

        # Pipeline stages are the outermost split: every per-layer-type
        # parallelism resolves inside one stage's world.
        if world_size % pp_size != 0:
            raise ValueError(
                f"world_size ({world_size}) must be divisible by "
                f"--pipeline-parallel-size ({pp_size})"
            )
        stage_world_size = world_size // pp_size

        attn_tp_size, attn_dp_size = _resolve_parallelism_sizes(
            stage_world_size, attn_tp_size, attn_dp_size
        )

        # Dense layers default to the attention replica's TP width
        # (attn_tp_size == world_size // attn_dp_size). Without DP attention
        # this is the full world, unchanged from before; with DP attention it
        # keeps each dense all-reduce inside one replica (matching attn)
        # instead of spanning the whole world, which would otherwise cross
        # nodes and force attn_tp != dense_tp. Pass --dense-tp-size to override.
        dense_tp_size = self.dense_tp_size
        if self.dense_tp_size is None:
            dense_tp_size = attn_tp_size
        dense_dp_size = None

        # --enable-expert-parallel auto-sets ep_size = the stage world (the
        # whole world when PP is off).
        if self.enable_expert_parallel and self.ep_size == 1:
            self.ep_size = stage_world_size
            logger.info(
                f"--enable-expert-parallel: auto-setting ep_size={stage_world_size!s}",
            )

        # MoE parallel sizes default to consuming the full stage world unless
        # the user overrides them explicitly.
        moe_ep_size = 1 if self.ep_size is None else self.ep_size
        moe_tp_size = (
            stage_world_size // moe_ep_size
            if self.moe_tp_size is None
            else self.moe_tp_size
        )
        moe_dp_size = None

        # The colocated multimodal encoder lives inside each attention TP
        # group. ``weights`` preserves the legacy weight-TP layout; ``data``
        # replicates the encoder weights and assigns whole multimodal items to
        # the ranks in that group.
        if self.mm_encoder_tp_mode not in ("weights", "data"):
            raise ValueError(
                "mm_encoder_tp_mode must be one of {'weights', 'data'}, got "
                f"{self.mm_encoder_tp_mode!r}"
            )
        if self.mm_encoder_tp_mode == "data":
            vision_tp_size = 1
            vision_dp_size = attn_tp_size
        else:
            vision_tp_size = attn_tp_size
            vision_dp_size = 1

        self.mapping = Mapping(
            world_size=world_size,
            attn_tp_size=attn_tp_size,
            attn_dp_size=attn_dp_size,
            attn_kvp_size=self.kv_parallel_size,
            attn_head_tp_size=self.attn_head_tp_size,
            lm_head_tp_size=self.lm_head_tp_size,
            attn_qcp_size=self.query_context_parallel_size,
            dense_tp_size=dense_tp_size,
            dense_dp_size=dense_dp_size,
            moe_tp_size=moe_tp_size,
            moe_ep_size=moe_ep_size,
            moe_dp_size=moe_dp_size,
            moe_weight_sharing_size=self.moe_weight_sharing_size,
            dense_weight_sharing_size=self.dense_weight_sharing_size,
            vision_tp_size=vision_tp_size,
            vision_dp_size=vision_dp_size,
            pp_size=pp_size,
            pp_layer_partition=self.pp_layer_partition,
            nprocs_per_node=nprocs_per_node,
            nnodes=nnodes,
            base_gpu_id=self.base_gpu_id,
            gpu_id_step=self.gpu_id_step,
        )

        if self.dense_weight_sharing_size is not None:
            if self.device != "cuda":
                raise ValueError("Dense weight sharing requires CUDA peer storage")
            if (
                self.disaggregation_mode != "prefill"
                or self.mapping.requires_forward_coordination
                or not self.enforce_eager
                or not self.disable_prefill_graph
            ):
                raise ValueError(
                    "Dense weight sharing currently requires eager prefill with local execution groups"
                )
        if self.moe_weight_sharing_size is not None:
            if self.load_format not in ("auto", "safetensors", "dummy"):
                raise ValueError(
                    "Peer expert weights require auto, safetensors, or dummy checkpoint loading"
                )
            if self.mapping.uses_shared_expert_decode_ep:
                if self.disaggregation_mode != "null":
                    raise ValueError(
                        "DWDP prefill with owner-aligned EP decode uses an aggregated worker"
                    )
                if self.device != "npu":
                    raise ValueError(
                        "DWDP prefill with EP decode currently requires Ascend NPU"
                    )
                if not self.mapping.requires_forward_coordination:
                    raise ValueError(
                        "DWDP prefill with EP decode requires forward coordination"
                    )
            elif self.device != "npu" and self.disaggregation_mode != "prefill":
                raise ValueError(
                    "Peer expert weights currently require a prefill instance"
                )
            elif self.disaggregation_mode not in ("prefill", "decode", "null"):
                raise ValueError(
                    "Peer expert weights require prefill, decode, or aggregated serving"
                )
            elif self.mapping.requires_forward_coordination:
                raise ValueError(
                    "Peer expert weights require fully local execution groups"
                )
            if self.kvstore_storage_backend is not None:
                raise ValueError(
                    "Peer expert weights do not support shared L3 cache control"
                )
            if self.enable_eplb:
                raise ValueError(
                    "Peer expert weights are immutable and do not support expert rebalancing"
                )

        # Impl constraints:
        if self.deepseek_v41_attention_query_swa_min_tokens < 1:
            raise ValueError(
                "--deepseek-v41-attention-query-swa-min-tokens must be positive"
            )
        if self.deepseek_v41_attention_query_min_tokens < 1:
            raise ValueError(
                "--deepseek-v41-attention-query-min-tokens must be positive"
            )
        if self.deepseek_v41_attention_query_parallel_size not in (1, attn_tp_size):
            raise ValueError(
                "--deepseek-v41-attention-query-parallel-size must be 1 or the "
                f"attention TP size {attn_tp_size}"
            )
        if self.deepseek_v41_indexer_query_parallel_size not in (1, attn_tp_size):
            raise ValueError(
                "--deepseek-v41-indexer-query-parallel-size must be 1 or the "
                f"attention TP size {attn_tp_size}"
            )
        validate_context_parallel_roles(
            kvp_size=self.mapping.attn.kvp_size,
            dcp_size=self.decode_context_parallel_size,
            qcp_size=self.mapping.attn.qcp_size,
            disaggregation_mode=self.disaggregation_mode,
        )
        validate_qcp(
            qcp_size=self.mapping.attn.qcp_size,
            attn_tp_size=self.mapping.attn.tp_size,
            attn_dp_size=self.mapping.attn.dp_size,
            dense_tp_size=self.mapping.dense.tp_size,
            moe_tp_ep_size=self.mapping.moe.tp_ep_size,
            enable_mixed_batch=self.enable_mixed_batch,
        )
        # Mixed MoE TP x EP masks experts, so every rank must hold every token.
        if (
            self.mapping.moe.has_tp
            and self.mapping.moe.has_ep
            and (self.all2all_backend != "none" or self.mapping.attn.has_dp)
        ):
            raise ValueError(
                "MoE TP and EP can both be > 1 only with --all2all-backend none "
                "and without attention DP"
            )
        self._validate_decode_tp_layouts()

        if self.mm_encoder_tp_mode == "data":
            if self.disaggregation_mode not in ("null", "prefill"):
                raise ValueError(
                    "--mm-encoder-tp-mode data currently requires "
                    "--disaggregation-mode null (aggregate serving) or prefill"
                )
            if self.mapping.nnodes != 1:
                logger.warning("--mm-encoder-tp-mode data on nnodes>1 is experimental")

        logger.info(f"Parallelism configuration:\n{self.mapping!s}")

    def _validate_decode_tp_layouts(self):
        """Constraints of the TP layouts over ranks holding different rows:
        the decode-side layouts under attention DP, and head TP over the
        query shards of a prefill engine.

        The structural rules (head TP needs attention TP 1 or a full-TP query
        shard, is the query-shard group under QCP, tiles the stage world; LM
        head TP under DP needs attention TP 1) live in ``Mapping``; the
        prefill role's rules in ``validate_qcp``. This checks what only the
        server knows: the engine role and the batch-invariance selection. The
        weights' quantization is checked once the checkpoint's is resolved
        (:meth:`validate_tp_batch_invariant_weights`).
        """
        if self.head_tp_exchange_max_rows < 1:
            raise ValueError("--head-tp-exchange-max-rows must be positive")
        attn = self.mapping.attn
        if attn.head_tp_serves_decode_only:
            # Head TP over attention-DP ranks serves absorbed decode rows
            # only: an expanded prefill would need every head's K/V for the
            # cached prefix, which the head-sharded kv_b_proj cannot produce.
            # Over the query shards (attn.has_qcp) the extend rows run the
            # absorbed sparse prefill through the exchange;
            # validate_context_parallel_roles pinned the prefill role and the
            # GPU DSA backend declares its prefill eager under a shard.
            if self.disaggregation_mode != "decode":
                raise ValueError(
                    "--attn-head-tp-size > 1 serves decode rows only and "
                    "requires --disaggregation-mode decode (or, on the prefill "
                    "role, --query-context-parallel-size equal to it)"
                )
            # The prefill CUDA graph records extend forwards, and startup
            # would capture (and tune on) extend-shaped dummies this layout
            # cannot run; the decode engine's warmup is decode-shaped instead
            # (ModelExecutor.autotune).
            if not self.disable_prefill_graph:
                logger.info(
                    "--attn-head-tp-size > 1 serves decode rows only: disabling "
                    "the prefill CUDA graph (--disable-prefill-graph)"
                )
                self.disable_prefill_graph = True
        if attn.has_head_tp and self.mapping.nprocs_per_node % attn.head_tp_size:
            logger.warning(
                f"attention head TP group of {attn.head_tp_size} ranks spans "
                f"nodes ({self.mapping.nprocs_per_node} ranks per node); the "
                "per-layer head exchanges will cross the network"
            )
        if self.tp_batch_invariant not in ("none", "attn", "attn+dense"):
            raise ValueError(
                "--tp-batch-invariant must be one of none, attn, attn+dense; got "
                f"{self.tp_batch_invariant!r}"
            )
        if self.tp_batch_invariant != "none" and not attn.has_head_tp:
            raise ValueError(
                f"--tp-batch-invariant {self.tp_batch_invariant} makes o_proj "
                "column-parallel over the attention head TP group and needs "
                "--attn-head-tp-size > 1"
            )
        if (
            self.tp_batch_invariant == "attn+dense"
            and self.mapping.dense.tp_size <= attn.tp_size
        ):
            # The batch-invariant dense tail replaces the token reduce-scatter
            # of a dense group wider than attention TP (CommManager refuses
            # it otherwise). Under query sharding the dense group is 1 or the
            # attention TP width (validate_qcp), so the selection has no
            # layout to apply to there.
            raise ValueError(
                "--tp-batch-invariant attn+dense makes the dense down_proj "
                "column-parallel over the dense TP group and needs a dense TP "
                f"group wider than attention TP (got --dense-tp-size "
                f"{self.mapping.dense.tp_size} with attention TP {attn.tp_size})"
                + (
                    "; under --query-context-parallel-size the dense group is 1 "
                    "or the attention TP width, so only --tp-batch-invariant attn "
                    "applies"
                    if attn.has_qcp
                    else ""
                )
            )
        if (
            self.dp_sampling
            and attn.has_dp
            and self.mapping.lm_head.has_tp
            and self.mapping.lm_head.tp_size != attn.tp_size
        ):
            raise ValueError(
                "--dp-sampling requires a sharded LM head to use the "
                "same TP group as attention"
            )

    def validate_tp_batch_invariant_weights(
        self,
        resolved_quantization: str | None,
        disable_quant_module: Sequence[str],
    ) -> None:
        """``--tp-batch-invariant`` needs an unquantized ``o_proj`` and, for
        ``attn+dense``, an unquantized or weight-only block FP8 ``down_proj``.
        Both dense layouts preserve the full-K reduction with BF16 activations;
        activation-quantized layouts do not.

        ``resolved_quantization`` is the checkpoint's method after
        ``ModelConfig`` has merged ``--quantization`` with the checkpoint's own
        declaration. A quantized checkpoint must exclude ``self_attn`` in
        ``disable_quant_module``; ``attn+dense`` also requires ``dense_mlp`` or
        ``mlps`` there unless the resolved method is ``w8a16_fp8_block``.
        The layers check their own ``quant_config`` once built; this is the
        early, whole-deployment form of that check.
        """
        if self.tp_batch_invariant == "none" or resolved_quantization is None:
            return
        excluded = set(disable_quant_module)
        if "self_attn" not in excluded:
            raise ValueError(
                f"--tp-batch-invariant {self.tp_batch_invariant} needs an "
                f"unquantized o_proj, but the {resolved_quantization} checkpoint "
                "quantizes attention (disable_quant_module lacks 'self_attn')"
            )
        if (
            self.tp_batch_invariant == "attn+dense"
            and resolved_quantization != "w8a16_fp8_block"
            and not ({"dense_mlp", "mlps"} & excluded)
        ):
            raise ValueError(
                "--tp-batch-invariant attn+dense needs an unquantized dense "
                f"down_proj, but the {resolved_quantization} checkpoint quantizes "
                "the dense MLPs (disable_quant_module lacks 'dense_mlp' / 'mlps')"
            )

    def resolve_cache(self):
        self.resolve_kv_offload()
        # Handle KVStore settings.
        self._handle_kvstore()
        self.validate_cache_options()
        self.validate_startup_requests()
        self.resolve_retraction_snapshot_options()

    @property
    def retracting_role(self) -> bool:
        """Whether this engine can retract at all: the fused and decode roles."""
        return self.disaggregation_mode not in ("prefill", "encode")

    @property
    def holds_pinned_host_stores(self) -> bool:
        """Whether the scheduler streams write-through stores to a local Host
        L2 (the fused and prefill roles), the stores the Host store hold
        applies to; mirrors ``SchedulerConfig::HoldsPinnedHostStores``."""
        return (
            self.enable_kvstore
            and self.kvstore_write_policy == "write_through"
            and self.shared_l2_config is None
            and self.disaggregation_mode != "decode"
        )

    @property
    def streams_kv_layerwise(self) -> bool:
        """Whether this engine sends prompt KV layer by layer during the
        forward: a prefill role with a positive layerwise interval, whose
        attention backends tick a transfer step counter."""
        return (
            self.disaggregation_mode == "prefill"
            and self.disaggregation_layerwise_interval > 0
        )

    @property
    def replays_layerwise_prefill_graphs(self) -> bool:
        """Whether this engine replays prefill graphs while streaming KV
        layerwise (``--enable-layerwise-prefill-graph``). The step counter
        keeps every replay on the ordinary route (attention at eager breaks),
        so the inline attention variants are not captured
        (``PrefillGraph.capture_plan``)."""
        return self.enable_layerwise_prefill_graph and self.streams_kv_layerwise

    @property
    def has_host_tier(self) -> bool:
        """Whether this engine's scheduler has a Host tier: the local Host L2,
        or a shared L2 pool in its place."""
        return self.enable_kvstore or self.shared_l2_config is not None

    @property
    def checkpoint_config(self) -> CheckpointConfig:
        """Derive checkpoint rules without depending on startup phase ordering."""
        return CheckpointConfig.resolve(
            in_forward=self.enable_state_checkpoint_in_forward,
            role=self.disaggregation_mode,
            eviction_policy=self.prefix_cache_evict_policy,
        )

    @property
    def writes_state_checkpoints_in_forward(self) -> bool:
        """Whether this engine's prefill forwards write in-forward State checkpoints.

        This is the flag, except on a decode server, whose prompts arrive by
        transfer. Its scheduler then also skips the dead prompt-end and finish
        checkpoints and demotes superseded in-forward checkpoints; a decode
        server publishes the former as ever.
        """
        return self.checkpoint_config.production.in_forward

    @property
    def drops_short_prompt_end_checkpoints(self) -> bool:
        """Whether this engine's scheduler drops short prompts' end checkpoints.

        A prefill server does where it writes in-forward checkpoints; no other
        role does (a fused server keeps its short prompt ends).
        """
        return self.checkpoint_config.publication.drop_short_prompt_end

    @property
    def scheduler_prefill_chunk_yield_tokens(self) -> int:
        """The tokens this engine's prefill chunks give up for whole prompts
        waiting behind them: the flag on a prefill server, 0 on a decode
        server, which computes no prompt (validate_cache_options refuses the
        flag on every other server)."""
        if self.disaggregation_mode != "prefill":
            return 0
        return self.prefill_chunk_yield_tokens

    @property
    def retraction_snapshot_pool_disabled(self) -> bool:
        """Whether no image can ever be taken, so a capacity block aborts.

        The one way to ask for that on a retracting role is
        ``--retraction-snapshot-ratio 0`` without a size override; the roles
        that never retract are resolved to the same knobs.
        """
        return (
            self.retraction_snapshot_host_gb == 0
            and self.retraction_snapshot_ratio == 0
        )

    def resolve_retraction_snapshot_options(self):
        """Resolve the retraction snapshot pool's knobs the way the KVStore's are.

        ``--retraction-snapshot-host-gb`` is the explicit size and wins when
        set (0 = not set); ``--retraction-snapshot-ratio`` sizes the pool as
        a fraction of this rank's Device KV capacity, an explicit 0 disabling
        it; neither given means the device builder derives the size
        (``cache/l2/sizing.py``). ``--retraction-snapshot-max-requests`` 0
        derives to rank-local resident capacity C: max-num-seqs over the
        attention-DP ranks plus decode extra slots. Explicit positive caps
        are preserved; snapshot request rows and Host memory are separate limits.
        The prefill and encode roles never retract: their knobs are resolved
        to no pool here with a log, as the KVStore's are off on the encode
        role.
        """
        forced_cap = self.debug_force_retraction_max_per_request
        if forced_cap is not None:
            if type(forced_cap) is not int or not 1 <= forced_cap <= 2**31 - 1:
                raise ValueError(
                    "--debug-force-retraction-max-per-request must be an integer in [1, INT32_MAX]"
                )
            if self.debug_force_retraction_interval == 0:
                raise ValueError(
                    "--debug-force-retraction-max-per-request requires a nonzero "
                    "--debug-force-retraction-interval"
                )
            if not self.retracting_role:
                raise ValueError(
                    "--debug-force-retraction-max-per-request requires a role that can retract"
                )
        host_gb = self.retraction_snapshot_host_gb
        ratio = self.retraction_snapshot_ratio
        max_requests = self.retraction_snapshot_max_requests
        if host_gb < 0 or max_requests < 0 or (ratio is not None and ratio < 0):
            raise ValueError(
                "--retraction-snapshot-host-gb, --retraction-snapshot-ratio and "
                "--retraction-snapshot-max-requests must be non-negative"
            )
        if self.kv_offload_config is not None:
            if host_gb > 0 or ratio not in (None, 0) or max_requests > 0:
                raise ValueError(
                    "KV offloading aborts requests under decode memory pressure; "
                    "retraction snapshot pools are unsupported. Remove the "
                    "--retraction-snapshot-host-gb, --retraction-snapshot-ratio "
                    "and --retraction-snapshot-max-requests overrides "
                    "(a ratio of 0 is allowed)."
                )
            if self.debug_force_retraction_interval != 0:
                raise ValueError(
                    "KV offloading has no recovery images; "
                    "--debug-force-retraction-interval is unsupported."
                )
            # Reuse the scheduler's no-pool capacity abort path. Host history
            # and fixed hot partitions follow the ordinary request ownership.
            self.retraction_snapshot_host_gb = 0.0
            self.retraction_snapshot_ratio = 0.0
            self.retraction_snapshot_max_requests = 0
            return
        if self.shared_l2_config is not None and self.retracting_role:
            # A retraction image's Host part would go to the pool's proxy
            # tier, which holds no bytes.
            forced = self.debug_force_retraction_interval != 0
            if host_gb > 0 or ratio not in (None, 0) or max_requests > 0 or forced:
                raise ValueError(
                    "a rank with --shared-l2-config does not retract; remove the "
                    "--retraction-snapshot-host-gb, --retraction-snapshot-ratio, "
                    "--retraction-snapshot-max-requests and "
                    "--debug-force-retraction-interval overrides (a ratio of 0 is "
                    "allowed)."
                )
            self.retraction_snapshot_host_gb = 0.0
            self.retraction_snapshot_ratio = 0.0
            self.retraction_snapshot_max_requests = 0
            return
        if not self.retracting_role:
            forced = self.debug_force_retraction_interval != 0
            if host_gb > 0 or ratio is not None or max_requests > 0 or forced:
                logger.info(
                    f"{self.disaggregation_mode!s} instance never retracts; ignoring "
                    "the retraction snapshot pool arguments"
                    + (" and --debug-force-retraction-interval" if forced else "")
                )
            self.retraction_snapshot_host_gb = 0.0
            self.retraction_snapshot_ratio = 0.0
            self.retraction_snapshot_max_requests = 0
            # The scheduler refuses the knob on a pool-less engine.
            self.debug_force_retraction_interval = 0
            return
        if self.retraction_snapshot_pool_disabled:
            if max_requests > 0:
                raise ValueError(
                    "--retraction-snapshot-ratio 0 disables the retraction snapshot "
                    "pool; --retraction-snapshot-max-requests has no rows to size"
                )
            if self.debug_force_retraction_interval != 0:
                raise ValueError(
                    "--debug-force-retraction-interval forces retractions, which the "
                    "pool --retraction-snapshot-ratio 0 disabled"
                )
            return
        if max_requests == 0:
            # Extra slots are already rank-local; only the execution limit
            # is divided by attention DP. __post_init__ resolves both first.
            if (
                self.mapping is None
                or self.max_num_seqs is None
                or self.disaggregation_decode_extra_slots is None
            ):
                raise ValueError(
                    "resolve_parallelism() and resolve_memory_and_scheduling() must "
                    "run before resolve_cache(): the derived "
                    "--retraction-snapshot-max-requests uses rank-local "
                    "execution capacity plus resolved decode extra slots"
                )
            dp_size = max(self.mapping.attn.dp_size, 1)
            self.retraction_snapshot_max_requests = (
                self.max_num_seqs // dp_size + self.disaggregation_decode_extra_slots
            )
            if self.retraction_snapshot_max_requests == 0:
                raise ValueError(
                    "the retraction snapshot pool derives its request cap from "
                    f"--max-num-seqs ({self.max_num_seqs}) per attention-DP rank "
                    f"({dp_size}) plus --disaggregation-decode-extra-slots "
                    f"({self.disaggregation_decode_extra_slots}), which is 0 here; "
                    "raise --max-num-seqs to at "
                    "least the attention-DP size or pass "
                    "--retraction-snapshot-max-requests"
                )

    def resolve_kv_offload(self):
        """Validate deployment options without model-specific cache geometry."""
        options = self.kv_offload_config
        if options is None:
            return
        if isinstance(options, str):
            try:
                options = json.loads(options)
            except json.JSONDecodeError as exc:
                raise ValueError("--kv-offload-config must be valid JSON") from exc
        required = {"layers", "hot_tokens", "host_gb", "overlap"}
        optional = {"independent_host_groups"}
        if (
            not isinstance(options, dict)
            or not required <= options.keys() <= required | optional
        ):
            raise ValueError(
                f"--kv-offload-config requires {sorted(required)}; optional: {sorted(optional)}"
            )
        if type(options.get("independent_host_groups", False)) is not bool:
            raise ValueError("independent_host_groups must be a bool")
        layers = options["layers"]
        if (
            not isinstance(layers, list)
            or not layers
            or any(type(layer) is not int or layer < 0 for layer in layers)
            or len(set(layers)) != len(layers)
        ):
            raise ValueError("offload layers must be unique nonnegative integer IDs")
        hot = options["hot_tokens"]
        if type(hot) is not int or hot <= 0 or hot & (hot - 1):
            raise ValueError("offload hot_tokens must be a positive power of two")
        host = options["host_gb"]
        if (
            type(host) not in (int, float)
            or not math.isfinite(host)
            or host <= 0
            or int(host * (1 << 30)) <= 0
        ):
            raise ValueError("offload host_gb must be a finite positive GiB budget")
        if type(options["overlap"]) is not bool:
            raise ValueError("offload overlap must be an explicit bool")
        self.kv_offload_config = dict(options, layers=list(layers))

    def resolve_speculative_decoding(self):
        if self.speculative_algorithm == "DUMMY":
            if (
                self.speculative_draft_model_path is not None
                or self.draft_model_path_use_base
            ):
                raise ValueError("DUMMY drafting does not accept a draft model path")
            if int(self.speculative_num_draft_tokens) <= 1:
                raise ValueError(
                    "DUMMY drafting requires --speculative-num-draft-tokens > 1"
                )
        if self.speculative_rejection_sample_method not in REJECTION_SAMPLE_METHODS:
            raise ValueError(
                f"--speculative-rejection-sample-method must be one of "
                f"{REJECTION_SAMPLE_METHODS}, got "
                f"{self.speculative_rejection_sample_method!r}"
            )
        if self.synthetic_acceptance_length is not None:
            # A synthetic length selects synthetic rejection, as on main.
            if self.speculative_rejection_sample_method == "block":
                raise ValueError(
                    "--synthetic-acceptance-length selects the synthetic rejection "
                    "method; it cannot be combined with "
                    "--speculative-rejection-sample-method block"
                )
            self.speculative_rejection_sample_method = "synthetic"
        elif self.speculative_rejection_sample_method == "synthetic":
            raise ValueError(
                "--speculative-rejection-sample-method synthetic requires "
                "--synthetic-acceptance-length"
            )
        if self.synthetic_acceptance_length is not None:
            length = self.synthetic_acceptance_length
            if (
                isinstance(length, bool)
                or not isinstance(length, (int, float))
                or not math.isfinite(length)
            ):
                raise ValueError("synthetic_acceptance_length must be a finite number")
            if self.speculative_algorithm is None:
                raise ValueError(
                    "--synthetic-acceptance-length requires speculative decoding"
                )
            # Block checkpoints may replace the default width in ModelConfig.
            # SamplingBackend checks the final width before allocating buffers.
            checkpoint_sets_width = (
                self.speculative_algorithm in BLOCK_SPEC_ALGORITHMS
                and not self._speculative_widths_explicit
            )
            if length < 1 or (
                not checkpoint_sets_width and length > self.speculative_num_draft_tokens
            ):
                raise ValueError(
                    "synthetic_acceptance_length must be in "
                    f"[1, {self.speculative_num_draft_tokens}] "
                    "(the speculative verify width including the target token)"
                )
            if self.sampling_backend not in ("greedy", "sonic", "flashinfer"):
                raise ValueError(
                    "--synthetic-acceptance-length requires --sampling-backend "
                    "greedy or sonic, or --sampling-backend flashinfer"
                )
            if self.speculative_eagle_topk != 1:
                raise ValueError(
                    "--synthetic-acceptance-length does not support draft trees"
                )
            if self.enable_output_logprobs:
                raise ValueError(
                    "--synthetic-acceptance-length does not support "
                    "--enable-output-logprobs"
                )
            logger.warning(
                f"Synthetic acceptance length {length:.4f} enabled for benchmarking. "
                "Generated text is synthetic and must not be used for correctness "
                "or accuracy evaluation."
            )

        if self.min_kv_split is not None:
            if type(self.min_kv_split) is not int or not 1 <= self.min_kv_split <= 256:
                raise ValueError("min_kv_split must be an integer in [1, 256]")
            if self.attention_backend != "tokenspeed_mla" or (
                self.speculative_algorithm is not None
                and self.drafter_attention_backend not in (None, "tokenspeed_mla")
            ):
                raise ValueError(
                    "--min-kv-split requires tokenspeed_mla for target and draft attention"
                )

        # Keep drafter backend consistent with the main model unless explicitly set.
        if (
            self.speculative_algorithm is not None
            and self.drafter_attention_backend is None
        ):
            self.drafter_attention_backend = self.attention_backend

        if (
            self.speculative_algorithm in ("MTP", "DSPARK")
            and self.speculative_draft_model_path is None
        ):
            self.draft_model_path_use_base = True

        if self.draft_model_path_use_base:
            self.speculative_draft_model_path = self.model

        if self.speculative_draft_model_path == self.model:
            self.draft_model_path_use_base = True

        draft_revision = self.speculative_draft_model_revision
        if draft_revision is not None and self.speculative_draft_model_path is None:
            raise ValueError(
                "--speculative-draft-model-revision applies only to a draft in its "
                "own repository, but no draft model is set. Pass "
                f"--speculative-draft-model-path (got {draft_revision!r})."
            )
        if draft_revision is not None and self.draft_model_path_use_base:
            raise ValueError(
                "--speculative-draft-model-revision applies only to a draft in its "
                "own repository, but this draft is the target checkpoint. Set "
                f"--revision instead (got {draft_revision!r})."
            )

        if self.speculative_draft_model_quantization == "unquant":
            self.speculative_draft_model_quantization = None

        if self.speculative_algorithm in BLOCK_SPEC_ALGORITHMS:
            expected_steps = max(int(self.speculative_num_draft_tokens) - 1, 0)
            if self.speculative_num_steps == ServerArgs.speculative_num_steps:
                self.speculative_num_steps = expected_steps
            elif self.speculative_num_steps != expected_steps:
                raise ValueError(
                    f"{self.speculative_algorithm} requires "
                    "speculative_num_steps to equal "
                    "speculative_num_draft_tokens - 1. "
                    f"Got {self.speculative_num_steps=} and "
                    f"{self.speculative_num_draft_tokens=}. "
                    f"{BLOCK_SPEC_RULES}"
                )

        if self.eagle3_layers_to_capture is not None:
            self.eagle3_layers_to_capture = [
                int(x) for x in self.eagle3_layers_to_capture.split(",")
            ]

        validate_eagle_harness_args(self)
        if self.speculative_draft_tree:
            self._validate_tree_speculation()
        elif (
            self.speculative_algorithm in STEP_SPEC_ALGORITHMS
            and self.speculative_num_draft_tokens != self.speculative_num_steps + 1
        ):
            raise ValueError(
                f"a draft chain verifies speculative_num_steps + 1 = "
                f"{self.speculative_num_steps + 1} tokens, got "
                f"speculative_num_draft_tokens={self.speculative_num_draft_tokens}"
            )

        # Block verification, and synthetic rejection over sampled drafts, run
        # the sampled-chain verify on the flashinfer backend (block also on
        # triton); greedy and sonic force the synthetic length over their own
        # verify.
        sampled_chain_verify = self.speculative_rejection_sample_method == "block" or (
            self.speculative_rejection_sample_method == "synthetic"
            and self.sampling_backend not in ("greedy", "sonic")
        )
        if sampled_chain_verify:
            if (
                self.speculative_algorithm not in BLOCK_REJECTION_ALGORITHMS
                or self.speculative_eagle_topk != 1
                or not (
                    self.sampling_backend == "flashinfer"
                    or self._block_verifies_on_triton
                )
                or self.pipeline_parallel_size != 1
            ):
                raise ValueError(
                    f"--speculative-rejection-sample-method "
                    f"{self.speculative_rejection_sample_method} with sampled drafts "
                    "requires a DSPARK, EAGLE3 or DFLASH chain "
                    "(--speculative-eagle-topk 1), "
                    "the flashinfer sampling backend (or triton for block), and "
                    "no pipeline parallelism"
                )
            if self.speculative_rejection_sample_method == "synthetic":
                logger.warning(
                    "Synthetic rejection over sampled drafts: drafts are sampled "
                    "and recorded, but the accepted length is forced and the "
                    "verify outcome is discarded."
                )
        if self.speculative_greedy_drafts and (
            self.speculative_algorithm != "MTP"
            or self.speculative_eagle_topk != 1
            or self.speculative_draft_tree
            or self.sampling_backend == "deepinfer"
        ):
            raise ValueError(
                "--speculative-greedy-drafts requires an MTP chain "
                "(--speculative-eagle-topk 1) and does not support the "
                "deepinfer sampling backend"
            )
        if self.speculative_algorithm is not None:
            self._validate_speculative_sampling()

    @property
    def _block_verifies_on_triton(self) -> bool:
        """Block verification on the triton backend, which reads the dense q."""
        return (
            self.speculative_rejection_sample_method == "block"
            and self.sampling_backend == "triton"
        )

    @property
    def eagle_harness(self) -> bool:
        """EAGLE-4 drafting through the EAGLE-Harness dynamic trees."""
        return (
            self.speculative_algorithm == "EAGLE4" and self.speculative_exec_mode >= 0
        )

    @property
    def speculative_draft_tree(self) -> bool:
        """Whether drafts go through the draft-tree path: ``topk > 1``, or any
        EAGLE-Harness round (a ``chain_intensity`` chain is a one-child tree)."""
        return self.speculative_algorithm is not None and (
            self.speculative_eagle_topk != 1 or self.eagle_harness
        )

    def _validate_tree_speculation(self) -> None:
        """Draft trees: EAGLE3/EAGLE4/MTP with a node budget the draft can fill and a mask word can hold."""
        topk = self.speculative_eagle_topk
        steps = self.speculative_num_steps
        nodes = self.speculative_num_draft_tokens
        if self.speculative_algorithm not in STEP_SPEC_ALGORITHMS:
            raise ValueError(
                f"speculative_eagle_topk={topk} (tree drafting) needs "
                f"--speculative-algorithm EAGLE3, EAGLE4 or MTP, got {self.speculative_algorithm}"
            )
        # EAGLE-Harness trees have their own limits (eagle_harness/config.py).
        if not self.eagle_harness and (not 1 <= topk <= 16 or not 1 <= steps <= 10):
            raise ValueError(
                f"tree drafting needs 1..16 children per node and 1..10 steps: {topk=}, {steps=}"
            )
        if not self.eagle_harness and (steps - 1) * topk > nodes:
            raise ValueError(
                f"tree drafting writes (steps - 1) * topk = {(steps - 1) * topk} lane slots per "
                f"request into its {nodes}-slot draft window "
                "(--speculative-num-draft-tokens); lower topk or steps"
            )
        candidates = topk + (steps - 1) * topk * topk
        if not 2 <= nodes <= min(64, candidates + 1):
            raise ValueError(
                f"speculative_num_draft_tokens={nodes} must be in [2, {min(64, candidates + 1)}] "
                f"for topk={topk} over {steps} steps (root + drafted nodes, at most 64)"
            )
        if self.grammar_backend != "none" or self.enable_mixed_batch:
            raise ValueError(
                "tree drafting does not support structured output or mixed batches yet: "
                f"{self.grammar_backend=}, {self.enable_mixed_batch=}"
            )
        if self.disaggregation_mode != "null" or self.pipeline_parallel_size > 1:
            raise ValueError(
                "tree drafting does not carry the draft tree across prefill/decode "
                f"disaggregation or pipeline stages yet: {self.disaggregation_mode=}, "
                f"{self.pipeline_parallel_size=}"
            )
        if self.mapping.has_attn_dp:
            raise ValueError(
                "tree drafting does not support attention data parallelism yet: "
                f"attention DP size {self.mapping.attn.dp_size}"
            )

    def _validate_speculative_sampling(self):
        """Check capabilities that are known before loading the draft model."""
        if self.speculative_draft_tree and self.sampling_backend not in (
            "flashinfer",
            "triton",
            "greedy",
        ):
            raise ValueError(
                f"{self.sampling_backend} has no recursive tree rejection sampler"
            )

    def resolve_communication(self):
        from tokenspeed_kernel.ops.communication.iris_support import (
            iris_kernels_supported,
        )

        # Auto-enable allreduce fusion on supported single-node TP configurations,
        # and for Beam on Hopper or newer at any node count: across nodes Beam's
        # boundaries fuse only where the attention TP group has an MNNVL
        # workspace and keep the unfused chain otherwise (beam_sandwich_fusion.py).
        # On AMD the fused all-reduce + norm runs on Iris; on GPUs outside Iris's
        # architectures it is no faster than the unfused chain, so only GPUs
        # with Iris kernels qualify.
        platform = current_platform()
        if (
            not self.enable_allreduce_fusion
            and not self.emulate_rank_zero
            and (platform.is_hopper_plus or iris_kernels_supported(platform))
            and (
                self.mapping.nnodes == 1
                or (self._beam_checkpoint and platform.is_hopper_plus)
            )
            and self.mapping.has_attn_tp
            and not self.mapping.has_attn_dp
        ):
            self.enable_allreduce_fusion = True
            logger.info("Auto-enabled allreduce fusion")

        if self.mapping.attn.tp_size != self.mapping.dense.tp_size:
            self.comm_fusion_max_num_tokens = -1
            self.enable_allreduce_fusion = False
            logger.info(
                "allreduce is forbidden due to different attn_tp_size: "
                f"{self.mapping.attn.tp_size!s} and dense_tp_size: "
                f"{self.mapping.dense.tp_size!s}!",
            )

        if (
            self.all2all_backend == "deepep"
            and self.deepep_mode == "normal"
            and not self.enforce_eager
        ):
            # A decode graph captures the MoE's dispatch and combine. Only the
            # low-latency legs replay; the normal dispatch reads its
            # per-expert receive counts on the host, which a graph cannot
            # capture (the prefill graph is off under DeepEP for the same
            # reason).
            self.enforce_eager = True
            logger.info("CUDA graph is disabled under --deepep-mode normal")

    def resolve_numerics(self):
        """Fold the ``--numerics`` envelope into the individual switches.

        ``rl-bitwise`` is the RL rollout contract: within one deployment the
        same request produces bitwise-identical tokens and logprobs across
        runs and regardless of batch composition, and the forward follows the
        training framework's operation order wherever the two engines differ
        (``_resolve_rl_bitwise``). The umbrella only ever tightens: it sets
        every switch it governs to its tight value and refuses explicit
        choices it cannot tighten (a named MoE or sampling backend without the
        guarantee). Each derived switch remains individually available for
        auto mode. Whether the served model is verified under the envelope is
        checked once its profile is known (``require_verified_numerics``).
        Runs after ``resolve_communication`` so it can veto the fused
        all-reduce that resolver auto-enables.
        """
        from tokenspeed.runtime.plugins import ensure_loaded

        ensure_loaded()
        from tokenspeed.runtime.plugins.server_args import validate_extra_server_args

        validate_extra_server_args(self)
        from tokenspeed.runtime.sampling.registry import validate_sampling_backend_name

        validate_sampling_backend_name(self.sampling_backend)
        _require_choice("--numerics", self.numerics, NUMERICS_ENVELOPES)
        if (
            self.mapping.uses_shared_expert_decode_ep
            and self.numerics not in BITWISE_ENVELOPES
        ):
            raise ValueError(
                "DWDP prefill with EP decode requires batch-invariant numerics "
                "(for example --numerics rl-bitwise)"
            )
        _require_choice(
            "--owned-attention-output",
            self.owned_attention_output,
            OWNED_ATTENTION_OUTPUTS,
        )
        if (
            self.numerics == "rl-bitwise"
            and self.owned_attention_output != "reduce-scatter"
        ):
            # It moves the attention output's sum to another order; the
            # envelope promises the trainer's bits.
            raise ValueError(
                "--owned-attention-output all-to-all changes prefill numerics; "
                "--numerics rl-bitwise needs reduce-scatter"
            )
        _require_choice(
            "--prefill-collective-payload",
            self.prefill_collective_payload,
            PREFILL_COLLECTIVE_PAYLOADS,
        )
        if self.numerics == "rl-bitwise" and self.prefill_collective_payload != "bf16":
            # The envelope promises the trainer's bits; the INT8 payload rounds
            # every prefill collective's inputs.
            raise ValueError(
                "--prefill-collective-payload int8-block16 changes prefill "
                "numerics; --numerics rl-bitwise needs bf16"
            )
        resolve_numerics_envelope(self)
        _require_choice(
            "--speculative-draft-lm-head-quantization",
            self.speculative_draft_lm_head_quantization,
            ("none", "fp8_weight_only"),
        )
        _require_choice(
            "--speculative-draft-moe-quantization",
            self.speculative_draft_moe_quantization,
            ("none", "mxfp4"),
        )
        for flag, value, _ in self._draft_quantization_options():
            if value != "none" and self.numerics in BITWISE_ENVELOPES:
                # The batch-invariant logits path plans the dense head only,
                # and the draft GEMV's summation order follows its row count.
                raise ValueError(
                    f"{flag} {value} is not batch-invariant: it cannot run "
                    f"under --numerics {self.numerics}"
                )
        if self.speculative_draft_moe_quantization != "none" and self.decode_monokernel:
            # The monokernel reads MXFP4 routed experts only next to an MXFP4
            # shared expert, and the draft's shared expert stays BF16.
            raise ValueError(
                f"--speculative-draft-moe-quantization "
                f"{self.speculative_draft_moe_quantization} cannot run with "
                "--decode-monokernel: the draft layer's monokernel reads MXFP4 "
                "routed experts only with an MXFP4 shared expert"
            )
        _require_choice(
            "--dense-fp8-small-m",
            self.dense_fp8_small_m,
            ("none", "qkv"),
        )
        if self.dense_fp8_small_m != "none" and (
            self.numerics in BITWISE_ENVELOPES or self.batch_invariant_collectives
        ):
            # Only batches inside the FP8 row windows project in FP8; other
            # batches stay BF16, so a row's bits depend on the batch's row count.
            # Run-to-run determinism (--force-deterministic-rsag) still holds
            # and is not refused.
            raise ValueError(
                f"--dense-fp8-small-m {self.dense_fp8_small_m} is not "
                f"batch-invariant: it cannot run under --numerics {self.numerics} "
                f"or --batch-invariant-collectives"
            )
        if self.batch_invariant_collectives:
            # The fused all-reduce+norm sums off the fold; some layers fuse by token count alone.
            self.enable_allreduce_fusion = False
            self.comm_fusion_max_num_tokens = -1
        # Individual switches that veto a fusion resolve_communication may
        # have auto-enabled, whatever the envelope. CommManager.should_fuse
        # re-derives the veto from the switches, so the fused kernels stay off
        # even where this flag is read before the fold.
        if self.layer_boundary_norm == "unfused":
            # The fused all-reduce+norm kernels add the residual inside the
            # fusion; the unfused boundary norm needs the bf16 sum first.
            self.enable_allreduce_fusion = False
            self.comm_fusion_max_num_tokens = -1
        if self.moe_combine_order == "slot":
            # The MoE leaf returns complete rows; a fused all-reduce+norm at
            # the next layer boundary would sum them tp_size times.
            self.enable_allreduce_fusion = False
            # The slot-order fold runs over the EP group inside the MoE leaf:
            # a K-split (MoE TP) down projection would need a second,
            # rank-ordered fold after it. Under --all2all-backend deepep the
            # leaf must itself own the exchange and fold the routes in slot
            # order: the MoE plan selects only a kernel declaring both traits
            # and refuses the launch otherwise.
            if self.mapping.moe.tp_size != 1:
                raise ValueError(
                    "--moe-combine-order slot needs MoE TP 1: a K-split down "
                    "projection would need a second, rank-ordered fold after "
                    f"the slot-order one (got --moe-tp-size {self.mapping.moe.tp_size})"
                )

    def _resolve_rl_bitwise(self):
        """Resolve the built-in RL policy; plugins provide their own resolver."""
        # Collectives: one association order per reduction. NCCL's ring
        # chunks by message size, so a plain NCCL sum is run-stable but not
        # batch-size-invariant; batch_invariant_collectives routes every
        # reduction to the rank-ordered fp32 fold (comm_backend/auto.py).
        # Gathers move bytes and keep the multicast kernels;
        # force_deterministic_rsag, which also moves them to NCCL, stays the
        # user's knob and the envelope does not set it.
        self.batch_invariant_collectives = True
        self.enable_allreduce_fusion = False
        self.comm_fusion_max_num_tokens = -1
        # Kernels: heuristic tactics only (autotune picks shape-dependent
        # tactics), no TF32, and no programmatic dependent launches.
        self.disable_autotune = True
        self.disable_tf32 = True
        self.disable_pdl = True
        self.moe_cutlass_fused_finalize = False
        # MoE keeps auto or the user's provider restriction. The expert
        # plan checks the batch_invariant feature against actual layer geometry.
        # The NPU alignment contract compares model logits for the same history.
        # Serving keeps its configured sampler and random stream.
        if self.device != "npu":
            if self.sampling_backend not in RL_BITWISE_SAMPLING_BACKENDS:
                raise ValueError(
                    f"--numerics {self.numerics} needs a sampling backend with "
                    "canonical greedy tie-breaking "
                    f"({sorted(RL_BITWISE_SAMPLING_BACKENDS)}); --sampling-backend "
                    f"{self.sampling_backend} resolves exact ties in reduction order"
                )
        # Keep the trainer's selection order. The envelope still requires
        # batch-invariant top-k and attention leaves.
        self.dsa_slot_order = "selection"
        # Trainer alignment: the training framework's operation order wherever
        # the two engines are known to differ. Each switch is documented in
        # ``docs/design/numerics.md`` under "alignment.trainer".
        # The trainer constructs the ramp on CPU, then computes powers,
        # divisions and interpolation on CUDA. Both choices affect rounding.
        self.yarn_ramp_mask_device = "cpu"
        self.yarn_frequency_device = "cuda"
        # The trainer multiplies the LoRA norm scales as separate bf16 ops.
        self.mla_lora_scale = "runtime"
        # The trainer materializes each layer's bf16 output before the next
        # layer's norm reads it.
        self.layer_boundary_norm = "unfused"
        # The trainer's router is softmax + topk(scores + bias) in torch.
        self.router_topk = "torch"
        # The trainer's logprobs come from its vocab-parallel cross-entropy.
        if self.logprob_order not in BLOCKWISE_LOGPROB_ORDERS:
            self.logprob_order = "blockwise"
        # The trainer's grouped MLP applies the router weight inside the
        # activation and folds a token's slots in fp32 slot order.
        self.moe_combine_order = "slot"
        # Layouts stay explicit: the envelope does not fold them in. A
        # head-sharded o_proj that still sums its head partials across ranks
        # is batch-invariant under the envelope, but its bits are not the
        # full-K GEMM a replicated or column-parallel o_proj computes. Every
        # batch-invariant reduction (the exchanging forward's reduce-scatter,
        # a TP-W engine's all-reduce) is the same rank-ordered fold, so it does
        # equal a TP-W engine's all-reduced o_proj; docs/design/numerics.md,
        # "Layout invariance of query context parallelism".
        if self.mapping.attn.has_head_tp and self.tp_batch_invariant == "none":
            logger.warning(
                "--numerics rl-bitwise with --attn-head-tp-size > 1 but without "
                "--tp-batch-invariant attn: the o_proj head partials are summed "
                "across ranks by the rank-ordered fold, which is batch-invariant "
                "and equals a TP-W engine's o_proj, but differs from the full-K "
                "o_proj of a TP1 or --tp-batch-invariant engine"
            )

    def resolve_disaggregation(self):
        timeout = self.disaggregation_retirement_timeout
        if timeout is not None:
            # Rust Duration rounds to nanoseconds and stores whole seconds in u64.
            if not 5e-10 <= timeout < 2**64:
                raise ValueError(
                    "--disaggregation-retirement-timeout must be finite and positive "
                    "and fit a nonzero duration (at least 0.5 ns and below 2**64 seconds)"
                )
            if self.disaggregation_mode != "decode":
                raise ValueError(
                    "--disaggregation-retirement-timeout requires --disaggregation-mode decode"
                )
        if self.enable_layerwise_prefill_graph and not self.streams_kv_layerwise:
            raise ValueError(
                "--enable-layerwise-prefill-graph requires --disaggregation-mode "
                "prefill with --disaggregation-layerwise-interval > 0"
            )
        # Pipeline parallelism is a prefill-node-only capability: the chunk
        # pipeline needs the P role's structural guarantees (no decode token
        # feedback, no overlap schedule).
        if self.pipeline_parallel_size > 1:
            # Debug escape hatch: run PP without PD to validate the stage
            # pipeline numerically (prefill + first token only — decode
            # autoregression is NOT correct with in-flight depth > 0).
            pp_debug = os.environ.get("TS_PP_DEBUG_ALLOW_NON_PREFILL") == "1"
            if self.disaggregation_mode != "prefill" and not pp_debug:
                raise ValueError(
                    "--pipeline-parallel-size > 1 requires "
                    "--disaggregation-mode prefill; PP is a prefill-node "
                    "chunk-pipeline feature"
                )
            if pp_debug and self.disaggregation_mode == "null":
                logger.warning(
                    "TS_PP_DEBUG_ALLOW_NON_PREFILL=1: running PP without PD "
                    "for pipeline validation; only prefill/first-token output "
                    "is meaningful"
                )
            # A pipeline stage threads its boundary state through an eager
            # stage forward (ModelExecutor._run_target_forward); no graph
            # subsystem captures that, so every stage runs eager.
            self.enforce_eager = True
            logger.info("CUDA graph is disabled under pipeline parallelism")
            if self.mapping.has_attn_dp:
                raise ValueError(
                    "--pipeline-parallel-size > 1 with attention DP is not "
                    "supported yet"
                )
            if self.speculative_algorithm is not None:
                # Pipeline speculation is a prefill-server feature: only the
                # last stage samples, so it alone runs the drafter and owns
                # the draft cache; the candidates ride the remote decode to
                # the peer. A decode role (or the PP debug mode) has no
                # token feedback on the chunk pipeline to draft against.
                if self.disaggregation_mode != "prefill":
                    raise ValueError(
                        "--pipeline-parallel-size > 1 supports speculation only "
                        "on a prefill server (--disaggregation-mode prefill)"
                    )
                # DSPARK produces its draft context across stages (each stage
                # projects the target taps it owns); an MTP (NextN) draft
                # needs only the last stage's captured hidden states.
                if self.speculative_algorithm not in PIPELINE_SPEC_ALGORITHMS:
                    raise ValueError(
                        f"--speculative-algorithm {self.speculative_algorithm} "
                        "is not supported with --pipeline-parallel-size > 1; "
                        f"pipeline speculation supports {PIPELINE_SPEC_ALGORITHMS}"
                    )
                # A draft layout limit rather than a PP limit: the DSPARK
                # draft reduces its attention-TP embedding partials over the
                # dense TP group. MTP drafts embed with an ordinary reduced
                # vocab-parallel lookup, so only DSPARK carries the rule.
                # Both TP groups are stride-1 over the stage, so equal widths
                # mean equal groups (the mapping has no rank yet here).
                if (
                    self.speculative_algorithm == "DSPARK"
                    and self.mapping.dense.tp_size != self.mapping.attn.tp_size
                ):
                    raise ValueError(
                        "Pipeline DSPARK requires matching dense/attention TP groups"
                    )
            if (
                self.pp_layer_partition is not None
                and len(self.pp_layer_partition) != self.pipeline_parallel_size
            ):
                raise ValueError(
                    f"--pp-layer-partition {self.pp_layer_partition} has "
                    f"{len(self.pp_layer_partition)} entries but "
                    f"--pipeline-parallel-size is {self.pipeline_parallel_size}"
                )
        elif self.pp_layer_partition is not None:
            raise ValueError(
                "--pp-layer-partition requires --pipeline-parallel-size > 1"
            )
        if self.epd_admission_max_waiting is not None:
            if not 0 < self.epd_admission_max_waiting <= 65536:
                raise ValueError("--epd-admission-max-waiting must be in [1, 65536]")
            if self.disaggregation_mode not in ("prefill", "decode"):
                raise ValueError("EPD admission requires a prefill or decode worker")
            if self.disaggregation_decode_allocation_policy == "deferred":
                raise ValueError("EPD admission requires early PD")
            if (
                self.disaggregation_mode == "prefill"
                and not self.epd_embedding_budget_mib
            ):
                raise ValueError(
                    "EPD admission on prefill requires --epd-embedding-budget-mib"
                )
        if self.epd_embedding_budget_mib is not None and (
            self.epd_admission_max_waiting is None
            or self.disaggregation_mode != "prefill"
            or self.epd_embedding_budget_mib <= 0
        ):
            raise ValueError(
                "--epd-embedding-budget-mib requires EPD admission on prefill"
            )
        if self.enable_external_encoder and self.disaggregation_mode not in (
            "null",
            "prefill",
        ):
            raise ValueError(
                "--enable-external-encoder requires aggregated or prefill serving"
            )
        # Only the prefill role has a decode allocation policy. Omitted, it is
        # early: a prompt waits for its Decode destination before it is
        # admitted, as every prefill server did before the flag existed.
        if self.disaggregation_mode == "prefill":
            if self.disaggregation_decode_allocation_policy is None:
                self.disaggregation_decode_allocation_policy = "early"
            _require_choice(
                "--disaggregation-decode-allocation-policy",
                self.disaggregation_decode_allocation_policy,
                ("early", "deferred"),
            )
        elif self.disaggregation_decode_allocation_policy is not None:
            raise ValueError(
                "--disaggregation-decode-allocation-policy requires "
                "--disaggregation-mode prefill"
            )
        if self.disaggregation_decode_allocation_policy == "deferred":
            # Experimental: one attention rank per prompt, no external
            # encoder, and the KV sent from the computed prompt rather than
            # streamed during its forward. Refused, never rewritten; a
            # multimodal model is refused by the rank, which reads the model
            # (HostBootstrap).
            unsupported = [
                setting
                for setting, refused in (
                    ("attention TP > 1", self.mapping.attn.tp_size > 1),
                    ("--kv-parallel-size > 1", self.mapping.attn.kvp_size > 1),
                    ("--pipeline-parallel-size > 1", self.mapping.has_pp),
                    ("--enable-external-encoder", self.enable_external_encoder),
                    (
                        "--disaggregation-layerwise-interval other than 0",
                        self.disaggregation_layerwise_interval != 0,
                    ),
                )
                if refused
            ]
            if unsupported:
                raise ValueError(
                    "--disaggregation-decode-allocation-policy deferred does "
                    f"not support {', '.join(unsupported)}"
                )
        # PD disaggregation. The prefill role keeps the ordinary graph flags:
        # it never runs a decode step, so the decode graph has nothing to
        # capture (ModelExecutorConfig.prefill_only), while its extend
        # forwards replay the prefill graph like any server's.
        if self.disaggregation_mode == "decode":
            # Prefix caching stays configurable for decode servers.
            logger.info(
                f"enable_prefix_caching={self.enable_prefix_caching!r} for decode "
                "server",
            )
        elif self.disaggregation_mode == "encode":
            # Encode server: vision tower only, no LM / KV pool / prefix cache.
            # enforce_eager left as-is (the vision tower keeps its own CUDA graph).
            if self.mapping.has_attn_dp:
                raise ValueError(
                    "disaggregation_mode=encode currently supports "
                    "data_parallel_size == 1 inside one encode server; run "
                    "multiple independent encode servers for horizontal scale."
                )
            self.enable_prefix_caching = False

    def _handle_kvstore(self):
        if (
            self.encoder_storage_backend is not None
            and self.disaggregation_mode != "encode"
        ):
            raise ValueError(
                "--encoder-storage-backend requires --disaggregation-mode encode"
            )
        if (
            self.encoder_storage_backend_extra_config is not None
            and self.encoder_storage_backend is None
        ):
            raise ValueError(
                "--encoder-storage-backend-extra-config requires --encoder-storage-backend"
            )
        if self.disaggregation_mode == "encode":
            self.enable_kvstore = False
            logger.info(
                f"{self.disaggregation_mode!s} instance has set enable_kvstore to "
                "False!",
            )
        elif not self.disable_kvstore:
            self.enable_kvstore = True

        if self.kvstore_storage_backend is not None and not self.enable_kvstore:
            raise ValueError(
                "L3 storage (--kvstore-storage-backend) requires Host L2; "
                "unset --disable-kvstore"
            )

    def validate_startup_requests(self):
        if not self.enable_startup_requests:
            return
        # A disaggregated node's requests need a peer node, dropping the
        # startup prefixes would delete an L3 store's shared namespace, and it
        # would leave them in a shared L2 pool.
        if self.disaggregation_mode != "null":
            raise ValueError(
                "--enable-startup-requests is not supported with --disaggregation-mode"
            )
        if self.kvstore_storage_backend is not None:
            raise ValueError(
                "--enable-startup-requests is not supported with "
                "--kvstore-storage-backend"
            )
        if self.shared_l2_config is not None:
            raise ValueError(
                "--enable-startup-requests is not supported with --shared-l2-config"
            )

    def validate_peer_prefix_options(self):
        """``--peer-prefix-port`` and its settings: what peer prefix sharing
        runs with (``docs/rfcs/0004-peer-prefix-sharing.md``)."""
        decode_only = self.disaggregation_mode == "decode"
        if self.peer_prefix_preconnect and (
            self.peer_prefix_port is None or not self.enable_memory_saver or decode_only
        ):
            logger.warning(
                "Skipping --peer-prefix-preconnect because there are no peer links "
                "to warm on KV resume"
            )
        if self.peer_prefix_port is None:
            if self.peer_prefix_max_host_landing_size is not None:
                raise ValueError(
                    "--peer-prefix-max-host-landing-size requires --peer-prefix-port"
                )
            if self.peer_prefix_landing_tier is not None:
                raise ValueError(
                    "--peer-prefix-landing-tier requires --peer-prefix-port"
                )
            return
        # Decode only exports cached prefixes. Accept tier values from older launchers.
        if not decode_only or self.peer_prefix_landing_tier is not None:
            _require_choice(
                "--peer-prefix-landing-tier",
                self.peer_prefix_landing_tier,
                ("device", "host") if decode_only else ("host",),
            )
        if self.peer_prefix_max_host_landing_size is not None and (
            not math.isfinite(self.peer_prefix_max_host_landing_size)
            or self.peer_prefix_max_host_landing_size < 1e-9
            or decode_only
        ):
            raise ValueError(
                "--peer-prefix-max-host-landing-size requires a reader and a finite size of at least one byte (in decimal GB)"
            )
        if self.enable_memory_saver:
            weight_version = self.weight_version.strip()
            missing = [
                requirement
                for supported, requirement in (
                    (
                        self.disaggregation_mode in ("null", "prefill", "decode"),
                        "a unified, Prefill or Decode worker",
                    ),
                    (
                        self.mapping.attn.tp_size == self.mapping.attn.kvp_size == 1,
                        "one member per replica (attention TP1/KVP1)",
                    ),
                    (
                        self.speculative_algorithm in (None, "DFLASH"),
                        "target-only or DFlash cache layout",
                    ),
                    (
                        self.speculative_algorithm is None
                        or self.model_update_draft_weights != "refresh",
                        "retained draft weights",
                    ),
                    (
                        weight_version not in ("", "default"),
                        "an explicit --weight-version",
                    ),
                    (
                        self.model_update_config is not None
                        or self.load_format != "dummy",
                        "checkpoint-backed target weights",
                    ),
                    (
                        self.disk_tier_paths is None and self.shared_l2_config is None,
                        "local Device/Host cache tiers",
                    ),
                )
                if not supported
            ]
            if missing:
                raise ValueError("Peer memory saver requires " + ", ".join(missing))
        unsupported = [
            setting
            for setting, refused in (
                (
                    "--disable-kvstore (device-only peer sharing requires decode "
                    "TP1/KVP1)",
                    not self.enable_kvstore
                    # Match the Decode transfer-contract topology in build_device_side.
                    and not (
                        decode_only
                        and self.mapping.attn.tp_size == 1
                        and self.mapping.attn.kvp_size == 1
                    ),
                ),
                ("--disable-prefix-caching", not self.enable_prefix_caching),
                ("--kv-offload-config", self.kv_offload_config is not None),
                (
                    "--kvstore-storage-backend",
                    self.kvstore_storage_backend is not None,
                ),
                (
                    "--pipeline-parallel-size > 1",
                    self.pipeline_parallel_size > 1,
                ),
                (
                    "--query-context-parallel-size > 1",
                    self.query_context_parallel_size > 1,
                ),
            )
            if refused
        ]
        if unsupported:
            raise ValueError(
                "--peer-prefix-port is not supported with " + ", ".join(unsupported)
            )
        if not 1 <= self.peer_prefix_port <= 65535:
            raise ValueError(
                f"--peer-prefix-port must be in 1..65535; got {self.peer_prefix_port}"
            )
        if self.peer_prefix_answer_timeout_ms <= 0:
            raise ValueError("--peer-prefix-answer-timeout-ms must be positive")
        if self.peer_prefix_min_fetch_tokens <= 0:
            raise ValueError("--peer-prefix-min-fetch-tokens must be positive")

    def validate_disk_tier_options(self):
        """``--disk-tier-paths`` and its settings: what the Disk tier runs
        with (``docs/rfcs/0006-disk-tier.md``)."""
        if self.disk_tier_paths is None:
            for flag, value in (
                ("--disk-tier-io", self.disk_tier_io),
                ("--disk-tier-write-mbps", self.disk_tier_write_mbps),
                ("--disk-tier-config", self.disk_tier_config),
            ):
                if value is not None:
                    raise ValueError(f"{flag} requires --disk-tier-paths")
            return
        unsupported = [
            setting
            for setting, refused in (
                ("--disable-kvstore (no Host L2)", not self.enable_kvstore),
                (
                    "--kvstore-write-policy other than write_back",
                    self.kvstore_write_policy != "write_back",
                ),
                ("--disable-prefix-caching", not self.enable_prefix_caching),
                ("--kv-offload-config", self.kv_offload_config is not None),
                (
                    "--kvstore-storage-backend",
                    self.kvstore_storage_backend is not None,
                ),
                (
                    "--pipeline-parallel-size > 1",
                    self.pipeline_parallel_size > 1,
                ),
            )
            if refused
        ]
        if unsupported:
            raise ValueError(
                "--disk-tier-paths is not supported with " + ", ".join(unsupported)
            )
        if not self.disk_tier_paths:
            raise ValueError("--disk-tier-paths needs at least one directory")
        if self.disk_tier_size_gb <= 0:
            raise ValueError("--disk-tier-size-gb must be positive")
        _require_choice("--disk-tier-io", self.disk_tier_io, ("io_uring", "psync"))
        if self.disk_tier_write_mbps is None or self.disk_tier_write_mbps <= 0:
            raise ValueError("--disk-tier-write-mbps must be a positive budget")
        from tokenspeed.runtime.cache.disk import DiskTierTuning

        DiskTierTuning.from_json(self.disk_tier_config)

    def validate_cache_options(self):
        import math
        import mmap

        chunk_gib = self.kvstore_host_register_chunk_size
        if self.release_snapshot_on_sleep and (
            not self.retracting_role
            or self.retraction_snapshot_pool_disabled
            or self.kv_offload_config is not None
        ):
            raise ValueError(
                "--release-snapshot-on-sleep requires a retraction snapshot pool"
            )
        sleep_options = []
        if self.release_host_cache_on_sleep:
            sleep_options.append("--release-host-cache-on-sleep")
        if self.release_snapshot_on_sleep:
            sleep_options.append("--release-snapshot-on-sleep")
        if sleep_options:
            options = " and ".join(sleep_options)
            if not self.enable_memory_saver or self.device != "cuda":
                raise ValueError(
                    f"Using {options} requires CUDA and --enable-memory-saver"
                )
            if not self.enable_kvstore or chunk_gib <= 0:
                raise ValueError(
                    f"Using {options} requires local Host L2 and a "
                    "positive --kvstore-host-register-chunk-size"
                )
            if (
                self.shared_l2_config is not None
                or self.kvstore_storage_backend is not None
                or self.disk_tier_paths is not None
                or self.peer_prefix_port is not None
            ):
                raise ValueError(
                    f"Using {options} does not support shared L2, "
                    "L3, Disk or peer prefix sharing"
                )
        if not math.isfinite(chunk_gib) or chunk_gib < 0:
            raise ValueError(
                "--kvstore-host-register-chunk-size must be finite and nonnegative"
            )
        if chunk_gib > 0:
            chunk_bytes = chunk_gib * 1024**3
            if not self.enable_kvstore:
                raise ValueError("--kvstore-host-register-chunk-size requires KVStore")
            if (
                not math.isfinite(chunk_bytes)
                or chunk_bytes != int(chunk_bytes)
                or int(chunk_bytes) % mmap.PAGESIZE
            ):
                raise ValueError(
                    "--kvstore-host-register-chunk-size must specify whole OS pages"
                )
        elif self.kvstore_host_register_serialize:
            raise ValueError(
                "--kvstore-host-register-serialize requires a positive chunk size"
            )
        self.validate_peer_prefix_options()
        self.validate_disk_tier_options()
        if self.kvstore_storage_backend is not None and self.pipeline_parallel_size > 1:
            raise ValueError(
                "Asynchronous L3 currently requires --pipeline-parallel-size 1"
            )
        # Host tiers and L3 use the same cyclic owner translation. L3 page
        # keys name a replica, so a new Host allocation can have another owner.
        # Device construction validates that sharded payloads are replicated
        # within the owner subgroup; head-partitioned payloads are rejected.
        # Same-checkpoint DSpark's KVStore support depends on where the draft
        # keeps its context; the engine decides once the draft config resolves
        # (resolve_dspark_prefix_replay_tokens).
        if (
            self.enable_kvstore
            and not self.enable_prefix_caching
            and self.disaggregation_mode != "decode"
        ):
            raise ValueError(
                "KVStore and disabled prefix caching are mutually exclusive "
                "and cannot be used at the same time. Please use only one of them."
            )
        if self.writes_state_checkpoints_in_forward:
            if not self.enable_prefix_caching:
                raise ValueError(
                    "--enable-state-checkpoint-in-forward writes a checkpoint only "
                    "the prefix cache can reuse; it requires prefix caching"
                )
        if self.shared_l2_config is not None:
            from tokenspeed.runtime.cache.shared_l2.client import SharedL2ClientConfig

            SharedL2ClientConfig.from_json(self.shared_l2_config)
            # The pool takes the Host L2's place on prefill and fused ranks
            # of attention TP 1 (docs/configuration/server.md, "Shared L2
            # pool"). Any other sharded cache group is refused when the cache
            # is built.
            unsupported = [
                setting
                for setting, refused in (
                    ("the local Host L2 (pass --disable-kvstore)", self.enable_kvstore),
                    (
                        "--kvstore-storage-backend",
                        self.kvstore_storage_backend is not None,
                    ),
                    ("--kv-offload-config", self.kv_offload_config is not None),
                    (
                        "--disaggregation-mode decode or encode",
                        self.disaggregation_mode in ("decode", "encode"),
                    ),
                    ("attention TP > 1", self.mapping.attn.tp_size != 1),
                    (
                        "--kv-parallel-size > 1 (the first version of the pool "
                        "holds replicated KV only)",
                        self.kv_parallel_size > 1,
                    ),
                    ("--pipeline-parallel-size > 1", self.mapping.has_pp),
                    ("disabled prefix caching", not self.enable_prefix_caching),
                    # A sleep unmaps the Device cache, which the pool's client
                    # registered for RDMA once, and a wake maps other memory.
                    ("--enable-memory-saver", self.enable_memory_saver),
                )
                if refused
            ]
            if unsupported:
                raise ValueError(
                    f"--shared-l2-config does not support {', '.join(unsupported)}"
                )
        _require_choice(
            "--kvstore-write-policy",
            self.kvstore_write_policy,
            ("write_through", "write_back"),
        )
        self.validate_store_hold()
        if self.kvstore_write_policy == "write_back":
            # L3 staging would split what is written back; pipeline stages and query context
            # parallelism have not run write-back. Attention TP and
            # --kv-parallel-size need no refusal: a written-back segment
            # publishes once every rank of the replica has acknowledged it
            # (docs/design/scheduler.md section 3.1). More than 64 cache
            # groups are refused by SchedulerConfig.Validate, once the model's
            # cache groups exist.
            unsupported = [
                setting
                for setting, refused in (
                    # A pool is written when a page is published.
                    ("--shared-l2-config", self.shared_l2_config is not None),
                    ("--disable-kvstore (no Host L2)", not self.enable_kvstore),
                    (
                        "--kvstore-storage-backend",
                        self.kvstore_storage_backend is not None,
                    ),
                    (
                        "--query-context-parallel-size > 1",
                        self.query_context_parallel_size > 1,
                    ),
                    ("--pipeline-parallel-size > 1", self.mapping.has_pp),
                )
                if refused
            ]
            if unsupported:
                raise ValueError(
                    "--kvstore-write-policy write_back does not support "
                    f"{', '.join(unsupported)}"
                )
        if self.kvstore_huffman_config is not None:
            from tokenspeed.runtime.cache.l2.huffman.config import HuffmanSettings

            HuffmanSettings.from_json(self.kvstore_huffman_config)
            if (
                self.mapping.world_size != 1
                or self.kvstore_io_backend != "kernel"
                or self.kvstore_write_policy != "write_back"
                or self.prefix_cache_evict_policy != "lru"
                or not self.enable_prefix_caching
                or self.disk_tier_paths is not None
                or self.peer_prefix_port is not None
            ):
                raise ValueError(
                    "--kvstore-huffman-config requires single-rank local L2 with prefix caching, "
                    "kernel IO, LRU and write_back, without Disk or peer sharing"
                )
        # The yield belongs to the prefill scheduler, which never retracts; a
        # decode server takes the flag as a no-op, so a PD launcher may pass
        # it to both roles.
        if self.prefill_chunk_yield_tokens < 0:
            raise ValueError(
                "--prefill-chunk-yield-tokens must be non-negative; got "
                f"{self.prefill_chunk_yield_tokens}"
            )
        if self.prefill_chunk_yield_tokens > 0:
            if self.disaggregation_mode not in ("prefill", "decode"):
                raise ValueError(
                    "--prefill-chunk-yield-tokens is for prefill servers "
                    "(--disaggregation-mode prefill; a decode server ignores it)"
                )

    def validate_chunked_prefill_size(self):
        """Refuse a --chunked-prefill-size the rest of the launch cannot use."""
        if self.chunked_prefill_size is None:
            return
        if (
            self.mapping.has_attn_dp
            and self.chunked_prefill_size > self.max_prefill_tokens
        ):
            raise ValueError(
                f"chunked_prefill_size must be <= max_prefill_tokens: {self.chunked_prefill_size=} > {self.max_prefill_tokens=}"
            )
        if (
            self.prefill_chunk_yield_tokens > 0
            and self.disaggregation_mode == "prefill"
            and self.prefill_chunk_yield_tokens > self.chunked_prefill_size // 2
        ):
            raise ValueError(
                "--prefill-chunk-yield-tokens must be at most half of "
                f"--chunked-prefill-size ({self.chunked_prefill_size}); got "
                f"{self.prefill_chunk_yield_tokens}"
            )

    def validate_forward_reload(self):
        """A forward reload recaptures graphs, which tagged pools cannot, and spans one engine, which PD roles are not."""
        if not self.allow_reload_forward:
            return
        if self.enable_memory_saver:
            raise ValueError(
                "--allow-reload-forward cannot be combined with --enable-memory-saver: "
                "a tagged CUDA-graph pool cannot be discarded and captured again"
            )
        if self.disaggregation_mode != "null":
            raise ValueError(
                "--allow-reload-forward does not support prefill/decode disaggregation: "
                "each role would reload and resume on its own, mixing code versions in "
                "one request"
            )

    @property
    def backup_device_kv(self) -> bool:
        """An Ascend CPU-backed target can reuse its prefixes across sleep."""
        return (
            self.device == "npu"
            and self.enable_memory_saver
            and self.weight_memory_policy == "cpu_backup"
        )

    def validate_weight_memory_policy(self):
        """Memory saving chooses its weight semantics explicitly."""
        if self.weight_memory_policy not in (None, "cpu_backup", "discard"):
            raise ValueError("--weight-memory-policy must be cpu_backup or discard")
        if self.enable_memory_saver and self.weight_memory_policy is None:
            raise ValueError("--enable-memory-saver requires --weight-memory-policy")
        if self.weight_memory_policy == "discard":
            if self.device == "npu":
                if not self.enable_memory_saver:
                    raise ValueError("Weight discard requires memory saver")
            else:
                if not self.enable_memory_saver or self.model_update_config is None:
                    raise ValueError(
                        "Weight discard requires memory saver and Model Updater configuration"
                    )
                if (
                    self.peer_prefix_port is None
                    or self.speculative_algorithm is not None
                ) and self.model_update_draft_weights not in ("retain", "refresh"):
                    raise ValueError(
                        "Weight discard requires an explicit draft update policy"
                    )
            # Quantization is checked against the resolved model config by
            # WeightMemoryState; CLI names alone cannot prove safe regeneration.
            if self.enable_eplb:
                raise ValueError(
                    "Weight discard currently requires running without EPLB"
                )
            if self.dense_fp8_small_m != "none":
                # The FP8 weight copies are made once, after loading, and a
                # weight update refuses to start with them; discarding them
                # would leave nothing that rebuilds them.
                raise ValueError(
                    f"--dense-fp8-small-m {self.dense_fp8_small_m} cannot run "
                    "with --weight-memory-policy discard: its FP8 weight copies "
                    "are made once after loading, and no weight update rebuilds "
                    "them after a discard"
                )

    def _draft_quantization_options(
        self,
    ) -> tuple[tuple[str, str, tuple[str, ...]], ...]:
        """The draft-only quantization flags, their values, and the target
        architectures whose MTP drafts take each."""
        return (
            (
                "--speculative-draft-lm-head-quantization",
                self.speculative_draft_lm_head_quantization,
                DRAFT_LM_HEAD_QUANTIZATION_ARCHITECTURES,
            ),
            (
                "--speculative-draft-moe-quantization",
                self.speculative_draft_moe_quantization,
                DRAFT_MOE_QUANTIZATION_ARCHITECTURES,
            ),
        )

    def validate_model_update_options(self):
        """Require the Model Updater SDK flags together, or none of them.

        The config alone cannot select the SDK module, the engine type, or
        the policy for an installed draft. Target-only peers do
        not load or restore a draft.
        """
        peer_saver = self.enable_memory_saver and self.peer_prefix_port is not None
        companions = {
            "--model-update-sdk-module": self.model_update_sdk_module,
            "--model-update-engine-type": self.model_update_engine_type,
            "--model-update-draft-weights": self.model_update_draft_weights,
        }
        if self.model_update_config is None:
            if (
                self.enable_memory_saver
                and (
                    self.peer_prefix_port is not None
                    or self.weight_memory_policy == "discard"
                )
                and self.model_update_draft_weights == "retain"
            ):
                companions.pop("--model-update-draft-weights")
            given = [flag for flag, value in companions.items() if value is not None]
            if given:
                raise ValueError(f"{', '.join(given)} require --model-update-config")
            return
        if (
            peer_saver
            and self.speculative_algorithm is None
            and self.model_update_draft_weights is None
        ):
            companions.pop("--model-update-draft-weights")
        missing = [flag for flag, value in companions.items() if value is None]
        if missing:
            raise ValueError(f"--model-update-config requires {', '.join(missing)}")
        try:
            parsed = json.loads(self.model_update_config)
        except json.JSONDecodeError as exc:
            raise ValueError("--model-update-config must be valid JSON") from exc
        if not isinstance(parsed, dict):
            raise ValueError("--model-update-config must be a JSON object")
        if self.model_update_draft_weights not in (None, "retain", "refresh"):
            raise ValueError(
                "--model-update-draft-weights must be 'retain' or 'refresh'"
            )
        for flag, value, _ in self._draft_quantization_options():
            if value != "none":
                # The draft's quantized copies are made once at startup from
                # the target's head and the checkpoint's BF16 experts; no
                # weight update rebuilds them.
                raise ValueError(
                    f"{flag} {value} cannot run with --model-update-config: "
                    "the draft's quantized weights are made once at startup, "
                    "and no weight update rebuilds them"
                )
        if self.dense_fp8_small_m != "none":
            # Every weight update refuses to start while the FP8 copies exist
            # (MuseSparkForConditionalGeneration.begin_weight_update).
            raise ValueError(
                f"--dense-fp8-small-m {self.dense_fp8_small_m} cannot run with "
                "--model-update-config: its FP8 weight copies are made once "
                "after loading, and no weight update rebuilds them"
            )

    def _validate_object_store_options(self) -> None:
        from tokenspeed.runtime.model_loader.object_store import is_object_store_uri

        for flag, value in (
            ("--model", self.model),
            ("--tokenizer", self.tokenizer),
            ("--speculative-draft-model-path", self.speculative_draft_model_path),
        ):
            if not (isinstance(value, str) and is_object_store_uri(value)):
                continue
            if self.load_format != "runai_streamer":
                raise ValueError(
                    f"{flag}={value!r} is an object-store URI and requires "
                    f"--load-format runai_streamer, got {self.load_format!r}"
                )
            if flag in ("--model", "--tokenizer") and self.revision is not None:
                raise ValueError(
                    f"--revision={self.revision!r} is not supported with "
                    f"object-store URI {flag}={value!r}; object-store "
                    "checkpoints always stream live bucket state"
                )
            if flag == "--speculative-draft-model-path":
                if self.speculative_draft_model_revision is not None:
                    raise ValueError(
                        "--speculative-draft-model-revision="
                        f"{self.speculative_draft_model_revision!r} is not "
                        f"supported with object-store URI {flag}={value!r}; "
                        "object-store checkpoints always stream live bucket state"
                    )
                if self.draft_model_path_use_base and self.revision is not None:
                    raise ValueError(
                        f"--revision={self.revision!r} is not supported with "
                        f"object-store URI {flag}={value!r}; object-store "
                        "checkpoints always stream live bucket state"
                    )

    def _validate_futuretensor_options(self) -> None:
        if self.load_format not in ("futuretensor", "mooncake"):
            return
        import torch

        from tokenspeed.runtime.configs.load_config import LoadFormat
        from tokenspeed.runtime.model_loader.loader import (
            validate_futuretensor_environment,
        )

        validate_futuretensor_environment(
            LoadFormat(self.load_format),
            device=torch.device(self.device),
            collective=False,
        )

    def _parse_model_loader_extra_config(self) -> None:
        raw = self.model_loader_extra_config
        if raw is None or raw == "":
            self.model_loader_extra_config = {}
            return
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "--model-loader-extra-config must be valid JSON"
                ) from exc
            if not isinstance(parsed, dict):
                raise ValueError("--model-loader-extra-config must be a JSON object")
            self.model_loader_extra_config = parsed
            return
        if isinstance(raw, dict):
            self.model_loader_extra_config = dict(raw)
            return
        raise ValueError("--model-loader-extra-config must be a JSON object or dict")

    def validate_petit_moe_options(self):
        """Validate shared backend, model, and scheduling options for Petit.

        MoELayer owns hardware, MoE topology, and expert compatibility checks.
        """
        active_moe_backends = [("target", self.moe_backend)]
        if self.speculative_algorithm is not None:
            active_moe_backends.append(
                ("draft", self.draft_moe_backend or self.moe_backend)
            )
        gluon_petit_roles = [
            role for role, backend in active_moe_backends if backend == "gluon_petit"
        ]
        if self.all2all_backend == "gluon_petit":
            mismatched_roles = [
                f"{role}={backend}"
                for role, backend in active_moe_backends
                if backend != "gluon_petit"
            ]
            if mismatched_roles:
                raise ValueError(
                    "Gluon Petit MegaMoE requires every active MoE backend to "
                    "match --all2all-backend gluon_petit; incompatible "
                    + ", ".join(mismatched_roles)
                )
        elif gluon_petit_roles:
            raise ValueError(
                "Gluon Petit MegaMoE requires --all2all-backend gluon_petit "
                f"for the active {', '.join(gluon_petit_roles)} MoE backend"
            )

        if gluon_petit_roles:
            if self.dtype != "bfloat16":
                raise ValueError(
                    "Gluon Petit MegaMoE requires --dtype bfloat16; "
                    f"configured dtype={self.dtype}"
                )
            if self.mapping.attn.tp_size != 1 or self.mapping.dense.tp_size != 1:
                raise ValueError(
                    "Gluon Petit MegaMoE requires attention TP1 and dense TP1"
                )
            if self.chunked_prefill_size is not None and self.chunked_prefill_size <= 0:
                raise ValueError(
                    "Gluon Petit MegaMoE sizes its workspace from "
                    "--chunked-prefill-size; set it to a positive value"
                )

    def validate_rank_emulation(self):
        """Reject layouts ``--emulate-rank-zero`` cannot stand in for.

        The emulated rank replaces collectives through the comm backend and
        one-member process groups. Paths that exchange per-rank state outside
        them, or that keep their own peer communicators, need real peers.
        """
        if not self.emulate_rank_zero:
            return
        if not current_platform().is_amd:
            raise ValueError("--emulate-rank-zero is supported on AMD GPUs only")
        if self.mapping.world_size == 1:
            raise ValueError(
                "--emulate-rank-zero needs a parallel layout of more than one rank"
            )
        unsupported = []
        if self.mapping.nnodes != 1:
            unsupported.append(f"--nnodes {self.mapping.nnodes}")
        if self.mapping.has_pp:
            unsupported.append("pipeline parallelism")
        if self.mapping.attn.has_qcp:
            unsupported.append("query context parallelism")
        if self.mapping.has_attn_dp:
            unsupported.append("attention data parallelism")
        if self.mapping.moe.tp_ep_size != self.mapping.attn.tp_size:
            unsupported.append("an MoE TP x EP size other than the attention TP size")
        if self.mm_encoder_tp_mode == "data":
            unsupported.append("--mm-encoder-tp-mode data")
        if self.disaggregation_mode != "null":
            unsupported.append(f"--disaggregation-mode {self.disaggregation_mode}")
        if self.all2all_backend != "none":
            unsupported.append(f"--all2all-backend {self.all2all_backend}")
        if self.enable_allreduce_fusion:
            unsupported.append("--enable-allreduce-fusion")
        if self.enable_eplb:
            unsupported.append("--enable-eplb")
        if unsupported:
            raise ValueError(
                f"--emulate-rank-zero does not support {', '.join(unsupported)}"
            )

    def effective_eplb_layers_per_chunk(self, num_layers: int) -> int:
        """Resolve the default once the target's MoE layer count is known."""
        return self.eplb_rebalance_layers_per_chunk or min(8, num_layers)

    def validate_expert_placement_options(self):
        """Check the expert placement flags (redundant experts, recorded load).

        Under rl-bitwise, dispatch must be deterministic because replicated-input
        EP relies on every rank choosing the same replica for a route. Online rebalancing
        (``--enable-eplb``) requires the load counters, a static dispatch
        algorithm and the snapshot interval.
        """
        if self.enable_eplb:
            if self.expert_distribution_recorder_mode != "stat":
                raise ValueError(
                    "--enable-eplb rebalances from the routing load counters; "
                    "pass --expert-distribution-recorder-mode stat explicitly."
                )
            if self.ep_dispatch_algorithm not in STATIC_EP_DISPATCH_ALGORITHMS:
                raise ValueError(
                    "--enable-eplb needs a static replica choice "
                    "(--ep-dispatch-algorithm static or static_with_zero_expert); "
                    f"got {self.ep_dispatch_algorithm!r}."
                )
            if (
                self.eplb_rebalance_num_iterations is None
                or self.eplb_rebalance_num_iterations <= 0
            ):
                raise ValueError(
                    "--enable-eplb requires --eplb-rebalance-num-iterations N > 0: "
                    "the forwards between two load snapshots."
                )
            if (
                self.eplb_rebalance_layers_per_chunk is not None
                and self.eplb_rebalance_layers_per_chunk < 1
            ):
                raise ValueError(
                    "--eplb-rebalance-layers-per-chunk must be positive: "
                    "the MoE layers whose experts move in one scheduling round "
                    "(at most the model's MoE layer count)."
                )
            if self.mapping.moe.ep_size <= 1:
                raise ValueError(
                    "--enable-eplb balances expert load across expert-parallel "
                    f"ranks, but the MoE layers run with ep_size="
                    f"{self.mapping.moe.ep_size}; enable expert parallelism."
                )
            if self.eplb_window_size is not None and not (
                1 <= self.eplb_window_size <= self.eplb_rebalance_num_iterations
            ):
                raise ValueError(
                    "--eplb-window-size must be in [1, --eplb-rebalance-num-iterations]"
                )
            if self.numerics != "auto" and self.moe_combine_order != "slot":
                # Under a bitwise envelope the rank-order MoE combine makes the
                # output depend on the placement, which a rebalance changes;
                # the slot-order combine is placement-independent. The
                # envelope folds it in resolve_numerics, so this only guards
                # that fold.
                raise ValueError(
                    f"--enable-eplb under --numerics {self.numerics} requires "
                    "--moe-combine-order slot (a placement-independent MoE "
                    f"combine); got {self.moe_combine_order!r}."
                )
        elif (
            self.eplb_rebalance_num_iterations is not None
            or self.eplb_rebalance_layers_per_chunk is not None
            or self.eplb_window_size is not None
            or self.eplb_balance_draft is not None
        ):
            raise ValueError(
                "Online EPLB options have no effect without --enable-eplb."
            )
        if self.expert_distribution_recorder_mode not in (None, "stat"):
            raise ValueError(
                "--expert-distribution-recorder-mode supports only 'stat' (per "
                "physical expert route counters dumped by the EXPERT_LOAD profile "
                f"activity), got {self.expert_distribution_recorder_mode!r}."
            )
        if self.ep_num_redundant_experts < 0:
            raise ValueError("--ep-num-redundant-experts must be non-negative")
        if self.ep_num_redundant_experts > 0 and self.mapping.moe.ep_size <= 1:
            raise ValueError(
                f"--ep-num-redundant-experts {self.ep_num_redundant_experts} "
                "replicates experts across expert-parallel ranks, but the MoE "
                f"layers run with ep_size={self.mapping.moe.ep_size}; enable "
                "expert parallelism (--ep-size > 1) or drop the redundant experts."
            )
        if self.draft_ep_num_redundant_experts is not None:
            if self.draft_ep_num_redundant_experts < 0:
                raise ValueError(
                    "--draft-ep-num-redundant-experts must be non-negative"
                )
            if (
                self.draft_ep_num_redundant_experts > 0
                and self.mapping.moe.ep_size <= 1
            ):
                raise ValueError(
                    "--draft-ep-num-redundant-experts "
                    f"{self.draft_ep_num_redundant_experts} replicates draft "
                    "experts across expert-parallel ranks, but the MoE layers "
                    f"run with ep_size={self.mapping.moe.ep_size}; enable "
                    "expert parallelism (--ep-size > 1) or drop the redundant experts."
                )
        if expert_placement_requested(self):
            if self.ep_dispatch_algorithm is None:
                raise ValueError(
                    "--ep-dispatch-algorithm is required for expert placement "
                    "without redundant experts. Use static_with_zero_expert "
                    "for models with zero experts, static otherwise."
                )
            if (
                self.numerics == "rl-bitwise"
                and self.ep_dispatch_algorithm not in STATIC_EP_DISPATCH_ALGORITHMS
            ):
                raise ValueError(
                    "--numerics rl-bitwise needs a deterministic expert placement; "
                    f"--ep-dispatch-algorithm {self.ep_dispatch_algorithm} picks "
                    "replicas at random. Use static or static_with_zero_expert."
                )
        elif self.ep_dispatch_algorithm is not None:
            raise ValueError(
                f"--ep-dispatch-algorithm {self.ep_dispatch_algorithm} has no effect "
                "without an expert placement (--ep-num-redundant-experts, "
                "--init-expert-location or --expert-distribution-recorder-mode)."
            )

    def validate_engram_group(self) -> None:
        if self.engram_group_size is None and self.engram_group_store is None:
            return
        if (
            type(self.engram_group_size) is not int
            or self.engram_group_size < 2
            or (self.device != "npu" and not self.engram_group_store)
        ):
            raise ValueError(
                "Engram group shards need --engram-group-size >= 2 and --engram-group-store"
            )
        if self.device == "npu":
            if self.engram_group_size != self.mapping.world_size:
                raise ValueError(
                    "Ascend Engram shards require one group containing all engine ranks"
                )
            if (
                self.engram_group_store is not None
                or self.engram_host_table
                or self.engram_host_table_alloc != "auto"
            ):
                raise ValueError(
                    "Ascend Engram shards use the device process group and NPU HBM"
                )
        if self.engram_group_store is not None:
            # Reject malformed tcp://HOST:PORT before the model starts loading.
            tcp_store_address(self.engram_group_store)
        if (
            self.engram_group_size < self.mapping.world_size
            and self.mapping.world_size % self.engram_group_size != 0
        ):
            raise ValueError(
                "Engram group size must either divide the engine world size "
                "or include all GPUs of the participating engines"
            )
        if self.disaggregation_mode == "encode":
            raise ValueError("An encoder-only engine has no Engram tables to share")
        if self.enable_memory_saver or self.model_update_config is not None:
            raise ValueError(
                "Engram group shards are immutable and stay mapped while peers serve"
            )
        # Apart from dummy weights, each format loads only this rank's Engram
        # table rows: the safetensors paths use get_slice, and runai_streamer
        # range-reads those rows from object-store checkpoints.
        if self.load_format not in ("auto", "safetensors", "runai_streamer", "dummy"):
            raise ValueError(
                "Engram group shards require safetensors, auto, runai_streamer "
                "or dummy loading"
            )
        if (
            self.engram_host_table_layout != "auto"
            or self.engram_host_table_alloc == "mmap"
            or self.engram_host_table_dir is not None
            or self.engram_host_table_numa != "interleave"
        ):
            raise ValueError(
                "Engram group shards use one cuMem slice per GPU; use --engram-host-table to place it in host NUMA memory"
            )

    def validate_allreduce_quantization(self):
        """--allreduce-quantization quantizes the fused all-reduce + residual
        + RMSNorm, so it needs that fusion after every veto, on gfx950, and
        no fused caller that asks for an output the quantized kernel lacks."""
        if self.allreduce_quantization == "none":
            return
        if not current_platform().is_cdna4:
            raise ValueError(
                f"--allreduce-quantization {self.allreduce_quantization} runs on "
                "AMD gfx950 (Iris), not on this platform"
            )
        if not self.enable_allreduce_fusion or self.comm_fusion_max_num_tokens < 0:
            raise ValueError(
                f"--allreduce-quantization {self.allreduce_quantization} quantizes "
                "the fused all-reduce + residual + RMSNorm, which this "
                "configuration disables (--enable-allreduce-fusion, auto-enabled "
                "for single-node attention TP, and the numerics switches that "
                "veto it)"
            )
        if self.speculative_algorithm in ("EAGLE3", "EAGLE4"):
            # Eagle3DecoderLayer (EAGLE-4's base) asks its fused
            # post-attention norm for block-FP8 rows whenever its MLP is
            # quantized, at any row count; RMSNorm refuses that on quantized
            # rows only once a prefill chunk passes the exact kernels' range.
            raise ValueError(
                f"--allreduce-quantization {self.allreduce_quantization} cannot "
                f"serve --speculative-algorithm {self.speculative_algorithm}: "
                "the EAGLE draft layer fuses its post-attention all-reduce + "
                "norm with a block-FP8 output, which the quantized fused "
                "all-reduce does not produce"
            )

    def resolve_linear_attn_history_capacity(self, backend: str | None) -> int | None:
        """Resolve the target's explicit history capacity after model selection."""
        capacity = self.linear_attn_history_capacity
        if self.gdn_verify_backend in FLASHINFER_GDN_VERIFY_BACKENDS:
            if backend != "gdn" or self.disaggregation_mode == "prefill":
                raise ValueError(
                    "FlashInfer retained verify requires a GDN decode target"
                )
            if self.enable_deferred_gdn_state or not self.speculative_algorithm:
                raise ValueError(
                    "FlashInfer retained verify requires speculative chain verification"
                )
            capacity = 16 if capacity is None else capacity
            width = self.speculative_num_draft_tokens or 1
            if not 2 <= width <= 8 or not width <= capacity <= 16:
                raise ValueError(
                    "FlashInfer verify requires 2..8 tokens and at most 16 retained positions"
                )
        legacy_capacity = self.kda_history_capacity
        if legacy_capacity is not None:
            if backend != "kda":
                raise ValueError("--kda-history-capacity requires a KDA target")
            if capacity is not None and capacity != legacy_capacity:
                raise ValueError(
                    "--kda-history-capacity conflicts with --linear-attn-history-capacity"
                )
            warnings.warn(
                "--kda-history-capacity is deprecated. "
                "Use --linear-attn-history-capacity instead.",
                FutureWarning,
                stacklevel=2,
            )
            capacity = legacy_capacity
        if capacity is None:
            return None
        if backend not in ("gdn", "kda"):
            raise ValueError(
                "--linear-attn-history-capacity requires a GDN or KDA target"
            )
        if self.disaggregation_mode == "prefill":
            validate_linear_attn_history_capacity(capacity, verify_width=1)
            return None

        width = (
            (self.speculative_num_draft_tokens or 1)
            if self.speculative_algorithm
            else 1
        )
        if backend == "gdn":
            if not self.enable_replay_ssm:
                raise ValueError("GDN history requires ReplaySSM")
            if (
                self.speculative_draft_tree
                or self.decode_monokernel
                or self.pipeline_parallel_size != 1
            ):
                raise ValueError(
                    "GDN history requires chain verify with one pipeline stage and no monokernel"
                )
        return validate_linear_attn_history_capacity(capacity, verify_width=width)

    def validate(self):
        # Disaggregation resolution can disable caching (the encode role).
        self.validate_prefix_cache_eviction()
        self.validate_engram_group()
        self.validate_decode_extra_slots()
        self.validate_allreduce_quantization()
        self.validate_weight_memory_policy()
        self.validate_forward_reload()
        if (
            self.gdn_verify_backend in FLASHINFER_GDN_VERIFY_BACKENDS
            and self.mamba_ssm_dtype != "bfloat16"
        ):
            raise ValueError(
                f"--gdn-verify-backend {self.gdn_verify_backend} requires "
                f"--mamba-ssm-dtype bfloat16 (got {self.mamba_ssm_dtype})"
            )
        if self.acl_graph_memory_policy not in ("discard", "cpu_backup"):
            raise ValueError("--acl-graph-memory-policy must be discard or cpu_backup")
        if self.acl_graph_memory_policy == "cpu_backup" and (
            self.device != "npu" or not self.enable_memory_saver
        ):
            raise ValueError(
                "--acl-graph-memory-policy cpu_backup requires --device npu "
                "and --enable-memory-saver"
            )
        if self.low_latency_max_num_tokens_per_gpu <= 0:
            raise ValueError("--low-latency-max-num-tokens-per-gpu must be positive")
        if self.input_logprob_chunk_tokens <= 0:
            raise ValueError("--input-logprob-chunk-tokens must be positive")
        if self.chunk_prefill_kv_size is not None and self.chunk_prefill_kv_size <= 0:
            raise ValueError("--chunk-prefill-kv-size must be positive")
        if self.prefill_scheduling_policy is not None:
            _require_choice(
                "--prefill-scheduling-policy",
                self.prefill_scheduling_policy,
                ("fifo", "short-prefill-first"),
            )
            if self.enable_short_prefill_first:
                raise ValueError(
                    "--prefill-scheduling-policy cannot be combined with "
                    "--enable-short-prefill-first; choose one prefill policy"
                )
        if self.short_prefill_aging == "wait-time":
            # Rank-local clocks can cross the threshold in different rounds.
            if not self.emulate_rank_zero and (
                self.mapping.has_pp or self.mapping.attn.tp_size > 1
            ):
                raise ValueError(
                    "--short-prefill-aging wait-time requires a single rank per replica"
                )
            if (
                self.short_prefill_wait_seconds is None
                or not 0 < self.short_prefill_wait_seconds < 2**31
            ):
                raise ValueError(
                    "wait-time requires positive int32 --short-prefill-wait-seconds"
                )
        elif self.short_prefill_wait_seconds is not None:
            raise ValueError(
                "--short-prefill-wait-seconds requires --short-prefill-aging wait-time"
            )
        if self.short_prefill_aging not in _SHORT_PREFILL_AGING_MODES:
            raise ValueError(
                f"Unknown --short-prefill-aging: {self.short_prefill_aging!r}"
            )
        if (
            self.short_prefill_aging != "bypass"
            and not self.enable_short_prefill_first
            and self.prefill_scheduling_policy != "short-prefill-first"
        ):
            raise ValueError(
                f"--short-prefill-aging {self.short_prefill_aging} requires short-prefill-first scheduling"
            )
        if self.prefill_decode_interval < 0:
            raise ValueError("--prefill-decode-interval must be non-negative")
        if self.prefill_decode_interval and self.disaggregation_mode != "null":
            raise ValueError(
                "--prefill-decode-interval needs --disaggregation-mode null: a "
                "prefill engine runs no decodes and a decode engine no local "
                "prefill rounds"
            )
        if self.prefill_decode_min_interval < 0:
            raise ValueError("--prefill-decode-min-interval must be non-negative")
        if self.prefill_decode_min_interval and self.disaggregation_mode != "null":
            raise ValueError(
                "--prefill-decode-min-interval needs --disaggregation-mode null: "
                "a prefill engine runs no decodes and a decode engine no local "
                "prefill rounds"
            )
        if self.max_consecutive_prefill_rounds < 0:
            raise ValueError("--max-consecutive-prefill-rounds must be non-negative")
        if (
            self.moe_weight_sharing_size is not None
            and self.disaggregation_mode != "prefill"
            and not self.mapping.uses_shared_expert_decode_ep
            and not self.enforce_eager
        ):
            raise ValueError(
                "Peer expert weights on decode or aggregated workers require --enforce-eager"
            )
        if self.max_consecutive_prefill_rounds and not self.prefill_decode_interval:
            raise ValueError(
                "--max-consecutive-prefill-rounds needs --prefill-decode-interval: "
                "it bounds how long an overdue prompt suspends the interval"
            )
        if self.dp_sampling:
            from tokenspeed.runtime.sampling.registry import (
                sampling_backend_supports_dp_verify,
            )

            if not sampling_backend_supports_dp_verify(self.sampling_backend):
                raise ValueError(
                    f"--dp-sampling is not supported by sampling backend "
                    f"{self.sampling_backend!r}; use --sampling-backend flashinfer "
                    "or a DP-capable plugin sampling backend"
                )
        if self.prefill_interval_min_decoding < 0:
            raise ValueError("--prefill-interval-min-decoding must be non-negative")
        if (
            self.prefill_interval_min_decoding
            and not self.max_consecutive_prefill_rounds
        ):
            raise ValueError(
                "--prefill-interval-min-decoding needs "
                "--max-consecutive-prefill-rounds: below the threshold the round "
                "cap is what still bounds how long running decodes stall"
            )
        if self.monokernel_stuck_record_dir is not None:
            fs_type = _filesystem_type(self.monokernel_stuck_record_dir)
            if fs_type != "tmpfs":
                # The record file is mapped and registered as GPU-visible host
                # memory. On a disk filesystem the kernel's periodic dirty-page
                # writeback of those pages stalls decode for 1-2 s every few
                # seconds; tmpfs pages are never written back.
                raise ValueError(
                    "--monokernel-stuck-record-dir must be on tmpfs (for "
                    f"example /dev/shm); {self.monokernel_stuck_record_dir} is "
                    f"on {fs_type}"
                )
        if self.monokernel_stuck_record_dir is not None and not self.decode_monokernel:
            raise ValueError(
                "--monokernel-stuck-record-dir needs --decode-monokernel: only "
                "the monokernel launches write stuck-poll records"
            )
        if self.inkling2_loop_num_passes is not None and (
            self.inkling2_loop_num_passes < 1
        ):
            raise ValueError(
                "--inkling2-loop-num-passes must be at least 1, got "
                f"{self.inkling2_loop_num_passes}"
            )
        if self.device == "npu":
            if not self.disable_prefill_graph:
                raise ValueError("NPU execution requires --disable-prefill-graph")
            if not self.disable_pdl:
                raise ValueError("NPU execution requires --disable-pdl")

        self.validate_petit_moe_options()
        self.validate_rank_emulation()
        self.validate_prefill_delay()

        if (
            self.max_num_seqs is not None
            and self.max_num_seqs < self.mapping.attn.dp_size
        ):
            raise ValueError(
                f"max_num_seqs must be >= attn_dp_size: {self.max_num_seqs=} < {self.mapping.attn.dp_size=}"
            )

        self.validate_model_update_options()
        self._validate_object_store_options()
        self._validate_futuretensor_options()
        self._parse_model_loader_extra_config()

        if (
            self.speculative_algorithm is not None
            and self.disaggregation_mode != "prefill"
            and self.max_num_seqs is not None
            # Only FlashInfer's distributed tactic selection (NVIDIA) needs
            # every attention TP peer in lockstep; elsewhere startup tuning
            # runs no cross-rank collectives, and the draft warmup stays
            # within the request cap (ModelExecutor.autotune).
            and current_platform().is_nvidia
        ):
            dp_size = self.mapping.attn.dp_size
            tp_size = self.mapping.attn.tp_size
            # Draft startup uses one request per TP peer, even when tactic
            # profiling is disabled. Fewer would leave empty tuning peers.
            if self.max_num_seqs // dp_size < tp_size:
                raise ValueError(
                    "Speculative decode warmup requires max_num_seqs // "
                    "data_parallel_size >= attn_tp_size, got "
                    f"{self.max_num_seqs} // {dp_size} < {tp_size}. "
                    f"Set --max-num-seqs to at least {dp_size * tp_size}."
                )

        if self.quantization == "fp8_weight_only":
            # A draft-weight format: its GEMV is decode-shaped, so a target's
            # prefill rows would re-read every weight per 32-row chunk.
            raise ValueError(
                "fp8_weight_only quantizes draft weights only; pass it as "
                "--speculative-draft-model-quantization"
            )

        self.validate_chunked_prefill_size()

        self.validate_expert_placement_options()

        if not self.disable_pdl:
            os.environ.setdefault("TORCHINDUCTOR_ENABLE_PDL", "1")
            # Enable PDL for fused attention kernels.
            os.environ.setdefault("TRTLLM_ENABLE_PDL", "1")
        os.environ.setdefault("TLLM_LOG_LEVEL", "INFO")

    def validate_decode_extra_slots(self) -> None:
        extra = self.disaggregation_decode_extra_slots
        if extra is None:
            return
        if type(extra) is not int or extra < 0:
            raise ValueError(
                "--disaggregation-decode-extra-slots must be a non-negative integer"
            )
        if extra and self.disaggregation_mode != "decode":
            raise ValueError(
                "--disaggregation-decode-extra-slots requires --disaggregation-mode decode"
            )

    def validate_prefill_delay(self) -> None:
        intervals = self.prefill_delay
        minimum = self.prefill_delay_min_tokens
        window = self.prefill_delay_release_window
        if minimum < 0 or window < 0:
            raise ValueError(
                "--prefill-delay-min-tokens and --prefill-delay-release-window "
                "must be non-negative"
            )
        if minimum or window:
            if minimum < 2:
                raise ValueError(
                    "Early prefill window requires --prefill-delay-min-tokens >= 2"
                )
            if minimum >= 2**31:
                raise ValueError(
                    "--prefill-delay-min-tokens must be smaller than 2**31"
                )
            if intervals is None:
                raise ValueError(
                    "Early prefill window requires --prefill-attempt-interval "
                    "and --prefill-any-attempt-interval"
                )
            if not self.mapping.has_attn_dp:
                raise ValueError("Early prefill window requires attention DP")
            if not (
                self.mapping.requires_forward_coordination
                or self.kvstore_storage_backend is not None
            ):
                raise ValueError(
                    "Early prefill window requires attention DP with at least one TP or EP "
                    "group spanning multiple ranks, or --kvstore-storage-backend"
                )
            if window >= intervals[1]:
                raise ValueError(
                    "--prefill-delay-release-window must be smaller than the ANY interval"
                )
        if intervals is None:
            return
        attempt, any_attempt, _ = intervals
        if attempt < 1:
            raise ValueError(f"--prefill-attempt-interval must be >= 1, got {attempt}")
        if any_attempt < attempt:
            raise ValueError(
                "--prefill-any-attempt-interval must be >= --prefill-attempt-interval "
                f"(got {any_attempt} < {attempt})"
            )
        if self.disaggregation_mode != "null":
            raise ValueError(
                "the prefill delay gate applies to a fused engine "
                "(--disaggregation-mode null) only"
            )
        for flag, interval in (
            ("--prefill-decode-interval", self.prefill_decode_interval),
            ("--prefill-decode-min-interval", self.prefill_decode_min_interval),
        ):
            if interval:
                raise ValueError(
                    f"{flag} cannot be combined with "
                    "--prefill-attempt-interval and --prefill-any-attempt-interval: "
                    "local decode intervals and the attention-DP gate use "
                    "different prefill windows"
                )

    @property
    def prefill_delay(self) -> tuple[int, int, bool] | None:
        """The gate's (attempt, any, single_round) settings, or None; reject
        an incompletely configured gate."""
        attempt = self.prefill_attempt_interval
        any_attempt = self.prefill_any_attempt_interval
        if attempt is None and any_attempt is None:
            if self.prefill_single_round:
                raise ValueError(
                    "--prefill-single-round requires --prefill-attempt-interval "
                    "and --prefill-any-attempt-interval"
                )
            return None
        if attempt is None or any_attempt is None:
            raise ValueError(
                "--prefill-attempt-interval and --prefill-any-attempt-interval "
                "must be set together"
            )
        return (attempt, any_attempt, self.prefill_single_round)

    @staticmethod
    def add_cli_args(parser: argparse.ArgumentParser):
        from tokenspeed.runtime.plugins import ensure_loaded
        from tokenspeed.runtime.plugins.server_args import add_extra_server_args

        ensure_loaded()
        add_extra_server_args(parser)
        parser.allow_abbrev = False

        # Model and port args
        parser.add_argument(
            "model_path",
            nargs="?",
            metavar="model",
            default=None,
            help="The model name or path (positional argument). Equivalent to --model.",
        )
        parser.add_argument(
            "--model",
            "--model-path",
            metavar="MODEL",
            type=str,
            default=None,
            help="The path of the model weights. This can be a local folder or a Hugging Face repo ID.",
        )
        parser.add_argument(
            "--tokenizer",
            metavar="TOKENIZER",
            type=str,
            default=ServerArgs.tokenizer,
            help="The path of the tokenizer.",
        )
        parser.add_argument(
            "--host", type=str, default=ServerArgs.host, help="The host of the server."
        )
        parser.add_argument(
            "--port", type=int, default=ServerArgs.port, help="The port of the server."
        )
        parser.add_argument(
            "--tokenizer-mode",
            type=str,
            default=ServerArgs.tokenizer_mode,
            choices=["auto", "slow"],
            help="Accepted for compatibility and ignored: the engine always "
            "reads the gateway's tokenizer.",
        )
        parser.add_argument(
            "--language-model-only",
            action="store_true",
            default=ServerArgs.language_model_only,
            help="Skip vision/audio encoders on a multimodal checkpoint and "
            "run text-only. Multimodal requests are rejected.",
        )
        parser.add_argument(
            "--data-parallel-address",
            type=_nonempty_str,
            default=ServerArgs.data_parallel_address,
            help="Host of the frontend-bound handshake ROUTER the engine "
            "ranks connect to (default "
            f"{ServerArgs.data_parallel_address}).",
        )
        parser.add_argument(
            "--data-parallel-rpc-port",
            type=_uint16,
            default=ServerArgs.data_parallel_rpc_port,
            help="Port of the frontend-bound handshake ROUTER (default "
            f"{ServerArgs.data_parallel_rpc_port}, outside the smg frontend's "
            "derived-port band 20000..=29999). `smg serve --backend "
            "tokenspeed --connection-mode zmq` passes an explicit port "
            "derived from the worker's ipc:// URL instead.",
        )
        parser.add_argument(
            "--zmq-engine-index",
            type=_uint16,
            default=ServerArgs.zmq_engine_index,
            help="This engine's index on the msgpack wire; used as the two-byte "
            "little-endian ZMQ routing identity SMG addresses it by "
            "(0..65535).",
        )
        parser.add_argument("--ext-yaml", type=str, default=None)
        parser.add_argument(
            "--load-format",
            type=str,
            default=ServerArgs.load_format,
            choices=[
                "auto",
                "pt",
                "safetensors",
                "futuretensor",
                "mooncake",
                "runai_streamer",
                "npcache",
                "dummy",
                "extensible",
            ],
            help="The format of the model weights to load. "
            '"auto" will try to load the weights in the safetensors format '
            "and fall back to the pytorch bin format if safetensors format "
            "is not available. "
            '"pt" will load the weights in the pytorch bin format. '
            '"safetensors" will load the weights in the safetensors format. '
            '"futuretensor" loads safetensors directly to CUDA. '
            '"mooncake" reads prewarmed safetensors through FutureTensor. '
            '"runai_streamer" streams safetensors weights from local storage '
            "or cloud object stores (gs://, s3://) via Run:ai Model Streamer. "
            '"npcache" will load the weights in pytorch format and store '
            "a numpy cache to speed up the loading. "
            '"dummy" will initialize the weights with random values.',
        )
        parser.add_argument(
            "--model-loader-extra-config",
            type=str,
            default=ServerArgs.model_loader_extra_config,
            help="Optional JSON object of extra options for the selected "
            "model loader (e.g., concurrency, memory_limit, distributed for "
            "--load-format runai_streamer).",
        )
        parser.add_argument(
            "--trust-remote-code",
            action=argparse.BooleanOptionalAction,
            default=ServerArgs.trust_remote_code,
            help="Whether or not to allow for custom models defined on the Hub in their own modeling files.",
        )
        parser.add_argument(
            "--dtype",
            type=str,
            default=ServerArgs.dtype,
            choices=["auto", "half", "float16", "bfloat16", "float", "float32"],
            help="Data type for model weights and activations.\n\n"
            '* "auto" will use FP16 precision for FP32 and FP16 models, and '
            "BF16 precision for BF16 models.\n"
            '* "half" for FP16. Recommended for AWQ quantization.\n'
            '* "float16" is the same as "half".\n'
            '* "bfloat16" for a balance between precision and range.\n'
            '* "float" is shorthand for FP32 precision.\n'
            '* "float32" for FP32 precision.',
        )
        parser.add_argument(
            "--kv-cache-dtype",
            type=str,
            default=ServerArgs.kv_cache_dtype,
            choices=["auto", "bfloat16", "fp8", "fp8_e4m3", "mxfp8", "nvfp4"],
            help='Data type for attention KV storage. "auto" defaults to BF16 and '
            'selects FP8 E4M3 when the checkpoint declares FP8 KV. "fp8" is an alias for '
            '"fp8_e4m3" (unit scale, or the checkpoint\'s per-tensor KV-cache '
            'scales where the model loads them). "mxfp8" stores '
            "block-scaled fp8-e4m3 (one UE8M0 scale per 32 head_dim elements) and "
            "requires an MHA attention backend. "
            '"nvfp4" stores packed E2M1 payloads with one E4M3 scale per 16 '
            "head_dim elements and requires Qwen4-Exp QSA attention. FlatKV "
            "stores the scales inline. The plane-based layout uses separate scales.",
        )
        parser.add_argument(
            "--kv-cache-quant-method",
            type=str,
            default=ServerArgs.kv_cache_quant_method,
            choices=["none", "per_token_head"],
            help="kv cache quant method",
        )
        parser.add_argument(
            "--quantization",
            type=str,
            default=ServerArgs.quantization,
            choices=[
                "fp8",
                "mxfp4",
                "nvfp4",
                "w8a8_fp8",
                "w8a16_fp8_block",
                "compressed-tensors",
            ],
            help="The quantization method.",
        )
        parser.add_argument(
            "--quantization-param-path",
            type=nullable_str,
            default=None,
            help="Path to the JSON file containing the KV cache "
            "scaling factors. FP8 KV cache runs unscaled, so under FP8 every "
            "factor in the file must be 1.0.",
        )
        parser.add_argument(
            "--max-model-len",
            metavar="MAX_MODEL_LEN",
            type=int,
            default=ServerArgs.max_model_len,
            help="The model's maximum context length. Defaults to None (will use the value from the model's config.json instead).",
        )
        parser.add_argument(
            "--device",
            type=str,
            default="cuda",
            choices=["cuda", "npu"],
            help="The device type.",
        )
        parser.add_argument(
            "--served-model-name",
            type=str,
            default=ServerArgs.served_model_name,
            help="The model's name in metric labels. Under `ts serve`, requests may also name "
            "the model by it.",
        )
        parser.add_argument(
            "--revision",
            type=str,
            default=None,
            help="The specific model version to use. It can be a branch "
            "name, a tag name, or a commit id. If unspecified, will use "
            "the default version.",
        )
        # Memory and scheduling
        parser.add_argument(
            "--gpu-memory-utilization",
            metavar="GPU_MEMORY_UTILIZATION",
            type=float,
            default=ServerArgs.gpu_memory_utilization,
            help="Fraction of free GPU memory at distributed initialization to use "
            "for weights and cache. Lower it to leave more runtime headroom.",
        )
        parser.add_argument(
            "--gpu-memory-reserve-gib",
            type=float,
            default=ServerArgs.gpu_memory_reserve_gib,
            help="Additional GiB per GPU to leave out of the cache budget for "
            "growth of other processes, on top of --gpu-memory-utilization "
            "headroom. Memory already in use is excluded automatically.",
        )
        parser.add_argument(
            "--max-num-seqs",
            metavar="MAX_NUM_SEQS",
            type=int,
            default=ServerArgs.max_num_seqs,
            help="Maximum number of sequences to process concurrently.",
        )
        parser.add_argument(
            "--disaggregation-decode-extra-slots",
            type=int,
            default=ServerArgs.disaggregation_decode_extra_slots,
            help="Additional resident request slots per attention-DP rank on a "
            "decode server. These receive KV without increasing the execution "
            "concurrency set by --max-num-seqs. If omitted, defaults to "
            "--max-num-seqs divided by the attention DP size (integer division) "
            "on decode, and zero on other roles. Set to zero to disable the "
            "extra capacity. Persistent request state grows with resident "
            "capacity and can reduce the KV budget; all requests share one KV "
            "pool. The snapshot request limit defaults to resident capacity "
            "unless explicitly configured.",
        )
        parser.add_argument(
            "--max-total-tokens",
            type=int,
            default=ServerArgs.max_total_tokens,
            help="The maximum number of tokens in the memory pool. If not specified, it will be automatically calculated based on the memory usage fraction. "
            "This overrides the automatically calculated token pool size.",
        )
        parser.add_argument(
            "--chunked-prefill-size",
            metavar="CHUNKED_PREFILL_SIZE",
            type=int,
            default=ServerArgs.chunked_prefill_size,
            help="Maximum number of tokens the scheduler may issue in a single iteration. Setting this to -1 disables chunked prefill.",
        )
        parser.add_argument(
            "--prefill-chunk-yield-tokens",
            type=int,
            default=ServerArgs.prefill_chunk_yield_tokens,
            metavar="N",
            help="Prefill servers: the room, in tokens, a prefill chunk that "
            "cannot finish its prompt makes for bootstrapped prompts waiting "
            "behind it that fit whole (counted past their prefix hit), so they "
            "run complete in the same forward instead of waiting for the long "
            "prompt's chunk to pass. The chunk ends on an earlier page and gives "
            "up fewer than N plus one page, only while such prompts wait and "
            "only what they take. 0 (default) is off: no chunk gives way; at "
            "most half of --chunked-prefill-size. A decode server ignores it. "
            "Whatever N, a prefill server fills the budget a chunk leaves on "
            "its own with bootstrapped prompts that fit whole in it. See "
            "docs/design/scheduler.md section 1.1.",
        )
        parser.add_argument(
            "--prefill-scheduling-policy",
            choices=("fifo", "short-prefill-first"),
            default=ServerArgs.prefill_scheduling_policy,
            help="Local prefill scheduling policy: fifo preserves submission "
            "order; short-prefill-first ranks remaining work after Device/Host "
            "prefix reuse, including replay, with stable ties. By default, the oldest "
            "waiting request gains priority after eight successful bypasses; "
            "resident chunks retain priority. Applies to fused and prefill "
            "roles. Omitted by default to preserve the legacy selector. "
            "Cannot be combined with --enable-short-prefill-first.",
        )
        parser.add_argument(
            "--enable-short-prefill-first",
            action="store_true",
            default=ServerArgs.enable_short_prefill_first,
            help="Legacy flag temporarily retained for backward compatibility. "
            "Use --prefill-scheduling-policy short-prefill-first instead. "
            "Prefer new local prefill requests with less uncached work, with "
            "oldest-request starvation protection. Off by default; resident "
            "chunks retain priority. Applies to fused and prefill roles. "
            "Cannot be combined with --prefill-scheduling-policy.",
        )
        parser.add_argument(
            "--short-prefill-wait-seconds",
            type=int,
            help="With wait-time aging, prioritize first chunks waiting this many seconds in arrival order.",
        )
        parser.add_argument(
            "--short-prefill-aging",
            choices=_SHORT_PREFILL_AGING_MODES,
            default=ServerArgs.short_prefill_aging,
            help="With short-prefill-first scheduling, bypass promotes the oldest "
            "prompt after eight later admissions. From its fourth eligible "
            "prefill round, wait-rounds ranks each waiting prompt at no more "
            "than one chunk of work. On single-rank replicas, wait-time promotes "
            "prompts after --short-prefill-wait-seconds. "
            "With none, a long prompt can wait indefinitely "
            "for its first chunk while shorter prompts keep arriving.",
        )
        parser.add_argument(
            "--enable-mixed-batch",
            action="store_true",
            dest="enable_mixed_batch",
            default=ServerArgs.enable_mixed_batch,
            help="Allow the scheduler to issue prefill and decode requests in the "
            "same iteration.",
        )
        parser.add_argument(
            "--prefill-decode-interval",
            type=int,
            default=ServerArgs.prefill_decode_interval,
            help="After a round that runs a prefill chunk, run this many decode "
            "rounds before the next prefill round, unless no decode can run. "
            "Every chunk starts a new interval, but no prompt is held back "
            "more than this many decode rounds in total. Trades TTFT for "
            "fewer decode stalls. Aggregated serving only. 0 (the default) is "
            "off.",
        )
        parser.add_argument(
            "--prefill-decode-min-interval",
            type=int,
            default=ServerArgs.prefill_decode_min_interval,
            help="After every round that runs a prefill chunk, run at least "
            "this many decode rounds before the next prefill round, unless no "
            "decode can run, even while --prefill-decode-interval is suspended "
            "for a prompt it has held back in full. A long prompt's chunks "
            "then alternate with decode rounds instead of stalling the decodes "
            "back to back. Aggregated serving only. 0 (the default) is off.",
        )
        parser.add_argument(
            "--max-consecutive-prefill-rounds",
            type=int,
            default=ServerArgs.max_consecutive_prefill_rounds,
            help="With --prefill-decode-interval: the most back-to-back prefill "
            "rounds that hold a decode back while an overdue prompt suspends "
            "the interval; the round that reaches it owes the decodes the whole "
            "interval again, and a prompt's held-back count restarts whenever "
            "one of its chunks runs. 0 (the default) keeps the unbounded "
            "suspension.",
        )
        parser.add_argument(
            "--prefill-interval-min-decoding",
            type=int,
            default=ServerArgs.prefill_interval_min_decoding,
            help="With --max-consecutive-prefill-rounds (which needs "
            "--prefill-decode-interval): owe the "
            "--prefill-decode-interval and --prefill-decode-min-interval decode "
            "rounds only while at least this many requests are ready to decode. "
            "With fewer, waiting prompts are prefilled at once, but once "
            "--max-consecutive-prefill-rounds prefill rounds in a row have held "
            "a decode back, the next round decodes. Aggregated serving only. "
            "0 (the default) always owes them.",
        )
        parser.add_argument(
            "--enable-state-checkpoint-in-forward",
            action="store_true",
            dest="enable_state_checkpoint_in_forward",
            default=ServerArgs.enable_state_checkpoint_in_forward,
            help="Hybrid (recurrent-state) models: the prefill forward that spans "
            "the last prefix-page boundary before a long prompt's replay tail "
            "(normally the final token) also writes the recurrent state there, so "
            "a later request that resends the prompt or diverges from it after "
            "that boundary resumes there. No extra prefill round; that forward "
            "holds one more state block. The prompt end in the page that "
            "boundary starts and every finish past the prompt end then publish "
            "no recurrent state and no KV tail to the prefix cache, since a next "
            "turn that re-renders the end of the previous prompt and its reply "
            "cannot resume there (a prompt end published at the request's "
            "finish, as on a prefill server, is kept if the state at the "
            "boundary has left the cache); a next turn that repeats the "
            "previous reply verbatim resumes at an earlier checkpoint instead "
            "and recomputes the reply. When a request publishes an in-forward "
            "checkpoint past the one it resumed from, which its own predecessor "
            "wrote past an earlier one, that earlier checkpoint -- two turns "
            "back on the conversation -- is evicted early from the device and "
            "host caches, and no new store or eviction write-back copies it to "
            "host, unless another request also resumed from it, or acquired or "
            "republished it after the conversation's previous turn resumed "
            "there. On a prefill server, a prompt too short for the in-forward "
            "checkpoint (by default, one no longer than the chunk budget) whose "
            "end lies inside a prefix page publishes only its full pages, no "
            "recurrent state and no KV tail at its end, since a next turn that "
            "re-renders the end of the prompt cannot resume there; a page-aligned "
            "prompt end keeps its state, and a fused server keeps short prompt "
            "ends. Requires prefix caching; a decode server ignores it. See "
            "docs/design/scheduler.md section 1.2.",
        )
        parser.add_argument(
            "--kv-cache-proactive-eviction-watermark",
            type=float,
            default=ServerArgs.kv_cache_proactive_eviction_watermark,
            help="Target Device KV occupancy in (0, 1) for proactive eviction. "
            "Set together with --kv-cache-proactive-eviction-fraction. "
            "Omit both to disable proactive eviction.",
        )
        parser.add_argument(
            "--kv-cache-proactive-eviction-fraction",
            type=float,
            default=ServerArgs.kv_cache_proactive_eviction_fraction,
            help="Fraction of the missing KV headroom to reclaim per round in (0, 1]. "
            "Set together with --kv-cache-proactive-eviction-watermark.",
        )
        parser.add_argument(
            "--prefix-cache-evict-policy",
            choices=("lru", "gds"),
            default=ServerArgs.prefix_cache_evict_policy,
            help="Prefix-cache retention policy. GDS jointly manages Device and "
            "Host retention and requires State cache groups, prefix caching and "
            "explicit prefill cost D E. Disk keeps its existing replacement policy.",
        )
        parser.add_argument(
            "--prefix-cache-gds-prefill-cost",
            type=float,
            nargs=2,
            metavar=("D", "E"),
            default=None,
            help="GDS cost C(a,b)=D*(b-a)+E*(b*b-a*a)/200000; finite D>0, E>=0.",
        )
        parser.add_argument(
            "--prefix-cache-gds-disk-read-cost",
            type=float,
            nargs=2,
            metavar=("A", "B"),
            default=None,
            help="Required with GDS and Disk: read cost A per block plus B per aligned byte, "
            "in prefill-cost units; finite A>=0, B>0.",
        )
        parser.add_argument(
            "--checkpoint-retention-requests",
            type=int,
            dest="checkpoint_retention_requests",
            default=ServerArgs.checkpoint_retention_requests,
            help="Hybrid (recurrent-state) models: under cache pressure, a State "
            "checkpoint that a later request's checkpoint extends is evicted "
            "before cache entries used within this many new requests on its "
            "attention-DP rank, while entries unused for longer are evicted "
            "first. 0 evicts every entry by its own last use (plain LRU). Set "
            "it to about 16 times the expected concurrent requests per "
            "attention-DP rank. "
            "Default: 16 times --max-num-seqs per attention-DP rank. See "
            "docs/design/cache-concepts.md.",
        )
        parser.add_argument(
            "--checkpoint-retention-leaf-distance",
            type=int,
            dest="checkpoint_retention_leaf_distance",
            default=ServerArgs.checkpoint_retention_leaf_distance,
            help="Hybrid (recurrent-state) models: State checkpoints within this "
            "many later requests of the newest on their branch rank as the newest "
            "does under --checkpoint-retention-requests. 0 protects only the "
            "newest request's checkpoints; 1 also the previous turn's. From 0 "
            "to 4. Default: 0.",
        )
        parser.add_argument(
            "--checkpoint-retention-short-reply",
            type=int,
            nargs=3,
            metavar=("MIN_RESUME", "MAX_EXTENSION", "MAX_REPLY"),
            help="Prefer the resumed State checkpoint after a short reply. "
            "Set positive limits in tokens for minimum hit depth, maximum "
            "checkpoint advance and maximum reply length (at least 2). "
            "Requires fused LRU serving with "
            "--enable-state-checkpoint-in-forward. Disabled by default.",
        )

        # KVStore
        parser.add_argument(
            "--kv-offload-config",
            type=str,
            default=ServerArgs.kv_offload_config,
            help='Sparse KV offload JSON object with explicit "layers", "hot_tokens", '
            '"host_gb" (GiB), and "overlap". Optional "independent_host_groups" gives '
            "fully offloaded history its own Host page capacity on supported recipes. "
            "Model-specific options remain in --extra-server-args.",
        )
        parser.add_argument(
            "--disable-kvstore",
            action="store_true",
            help="Disable KVStore",
        )
        parser.add_argument(
            "--kvstore-ratio",
            type=float,
            default=ServerArgs.kvstore_ratio,
            help="The ratio of Host L2 LCM block count to Device LCM block count. "
            "Host blocks use compact payload packing, so this is not a ratio of allocated bytes. "
            "Capped, with a warning, to what fits in this rank's share of the Host memory its node has available.",
        )
        parser.add_argument(
            "--kvstore-host-register-chunk-size",
            type=float,
            default=ServerArgs.kvstore_host_register_chunk_size,
            help="NVIDIA Host L2 and retraction snapshot registration chunk size in GiB. "
            "Positive values register each pool in sequential chunks. "
            "Zero keeps the PyTorch allocator.",
        )
        parser.add_argument(
            "--kvstore-host-register-serialize",
            action="store_true",
            help="Serialize chunked Host L2 and retraction snapshot registrations "
            "across this node's worker processes.",
        )
        parser.add_argument(
            "--release-host-cache-on-sleep",
            action="store_true",
            help="Return local Host L2 pages on weight "
            "sleep, then wake empty. KV-only pauses keep L2. Requires "
            "NVIDIA CUDA, memory saver and chunked Host registration.",
        )
        parser.add_argument(
            "--release-snapshot-on-sleep",
            action="store_true",
            help="Return idle retraction snapshot pages on weight sleep independently "
            "of Host L2. Requires a snapshot pool, NVIDIA CUDA, memory saver "
            "and chunked Host registration.",
        )
        parser.add_argument(
            "--kvstore-size",
            type=int,
            default=ServerArgs.kvstore_size,
            help="The size of the KVStore host memory pool in gigabytes, which will override kvstore_ratio if set. "
            "An external Host L2 allocator caps it to the smallest requested or available block count across ranks. "
            "With the built-in allocator, refused at startup if it does not fit in this rank's share of Host memory, "
            "or if ranks resolve different page counts, as pipeline stages may (use --kvstore-ratio there).",
        )
        parser.add_argument(
            "--kvstore-io-backend",
            type=str,
            choices=["direct", "kernel"],
            default=ServerArgs.kvstore_io_backend,
            help="The IO backend for KVStore transfer between CPU and GPU.",
        )
        parser.add_argument(
            "--kvstore-huffman-config",
            type=str,
            default=ServerArgs.kvstore_huffman_config,
            help="Lossless Host KV compression for local single-rank write_back. "
            "JSON with packing, optional group_id, and either table_path "
            "or online (groups_per_kind and target_pages).",
        )
        parser.add_argument(
            "--kvstore-release-checkpoint-cache",
            action="store_true",
            help="Advise Linux to evict local safetensors checkpoint pages after loading, before pinning the Host cache.",
        )
        parser.add_argument(
            "--kvstore-host-headroom-gib",
            type=int,
            default=ServerArgs.kvstore_host_headroom_gib,
            help="GiB of available Host memory per local rank to reserve outside the pinned cache and retraction pools.",
        )
        parser.add_argument(
            "--kvstore-write-policy",
            type=str,
            choices=["write_through", "write_back"],
            default=ServerArgs.kvstore_write_policy,
            help="What feeds Host L2 (the KVStore) from the GPU prefix cache. "
            "'write_through' (the default) attempts to copy pages the fused or "
            "prefill role caches. "
            "'write_back' copies only the pages the GPU evicts, in the "
            "scheduling step that evicts them (that step's forward waits for "
            "the copy), so the two tiers hold mostly different pages; on "
            "--disaggregation-mode decode a remote admission then loads its "
            "Host hit and the prefill node sends only the rest. "
            "write_back is refused with "
            "--disable-kvstore, --kvstore-storage-backend, "
            "--pipeline-parallel-size > 1 or --query-context-parallel-size > 1, "
            "and at startup for a model with more than 64 cache groups; see "
            "docs/configuration/server.md.",
        )
        parser.add_argument(
            "--kvstore-store-hold-max-plans",
            type=int,
            default=ServerArgs.kvstore_store_hold_max_plans,
            help="Under write_through, the most scheduling steps a Host store "
            "may wait for a step that already carries other cache work (an "
            "extend, a step without a forward, or another copy), so a "
            "decode-only step launches no copy. Give it with "
            "--kvstore-store-hold-max-blocks; both 0 (the default) hold "
            "nothing. Positive values are refused without write_through to "
            "the local Host L2 or on a prefill or decode server; see "
            "docs/configuration/cache-tiers.md.",
        )
        parser.add_argument(
            "--kvstore-store-hold-max-blocks",
            type=int,
            default=ServerArgs.kvstore_store_hold_max_blocks,
            help="With --kvstore-store-hold-max-plans, the most block transfers "
            "(GPU pages pinned) held stores may copy before the next step emits "
            "them all.",
        )
        parser.add_argument(
            "--kvstore-evict-tail-checkpoints-first",
            action="store_true",
            help="Under local Host write-back pressure, evict dirty Host-only partial-page "
            "State checkpoints before other dirty Host-only entries. Requires LRU and prefix caching.",
        )
        parser.add_argument(
            "--shared-l2-config",
            type=str,
            default=ServerArgs.shared_l2_config,
            help="JSON object joining a shared L2 pool, which takes the place of "
            "this rank's Host L2 (requires --disable-kvstore; prefill and fused "
            "instances of attention TP 1; not with L3 storage, KV offloading, "
            "retraction, --enable-memory-saver or --kvstore-write-policy "
            "write_back). Fields: owner_address, device_names, "
            "request_timeout_ms, join_timeout_s, read_workers, write_workers, "
            "scheduler {max_writes_in_flight, max_keys_per_write}; see "
            "docs/configuration/server.md.",
        )
        parser.add_argument(
            "--encoder-storage-backend",
            choices=["mooncake", "memory"],
            default=ServerArgs.encoder_storage_backend,
            help="Shared embedding storage for encode workers. Use memory for in-process tests.",
        )
        parser.add_argument(
            "--encoder-storage-backend-extra-config",
            default=ServerArgs.encoder_storage_backend_extra_config,
            help="JSON with processor_id, storage connection settings and async limits.",
        )
        parser.add_argument(
            "--kvstore-storage-backend",
            type=str,
            choices=["mooncake", "memory"],
            default=ServerArgs.kvstore_storage_backend,
            help="L3 store under compact Host (flat) KV. "
            "'mooncake' is Mooncake Store (SGLang/vLLM HiCache equivalent). "
            "'memory' is an in-process dict for tests. Requires Host L2 "
            "(do not pass --disable-kvstore).",
        )
        parser.add_argument(
            "--kvstore-storage-backend-extra-config",
            type=str,
            default=ServerArgs.kvstore_storage_backend_extra_config,
            help="JSON object of extra L3 backend settings. For mooncake: "
            "master_server_address, local_hostname, metadata_server, "
            "global_segment_size, protocol, device_name, tenant_id.",
        )
        parser.add_argument(
            "--peer-prefix-preconnect",
            action="store_true",
            help="Warm reader links within the memory domain on KV resume. Skipped for decode-only workers.",
        )
        parser.add_argument(
            "--peer-prefix-port",
            type=int,
            default=ServerArgs.peer_prefix_port,
            help="Share prefix caches with other replicas: a request the router "
            "sends with a peer holder reads the prefix that replica caches, in "
            "its Device or Host cache, over RDMA, instead of computing it, and "
            "this replica serves its own cache the same way. Its endpoint binds "
            "one port shared by the node's attention-DP replicas. Needs the Host "
            "tier (--enable-kvstore) and prefix caching; refused with "
            "--kvstore-storage-backend, "
            "--pipeline-parallel-size > 1 and --query-context-parallel-size > 1. "
            "A --disaggregation-mode decode replica serves the history it "
            "decoded but never reads: its prefill node sends what it lacks. "
            "Replicas share only with replicas of "
            "the same model, cache layout, weights and parallel layout. RDMA "
            "devices come from --disaggregation-ib-device. See "
            "docs/rfcs/0004-peer-prefix-sharing.md.",
        )
        parser.add_argument(
            "--peer-prefix-host",
            type=str,
            default=ServerArgs.peer_prefix_host,
            help="The host other replicas and the router reach this replica's peer "
            "endpoint at; nonzero DP ranks append /rank to host:port. A holder hint "
            "must name it exactly so. Defaults to this host's detected address.",
        )
        parser.add_argument(
            "--peer-prefix-answer-timeout-ms",
            type=int,
            default=ServerArgs.peer_prefix_answer_timeout_ms,
            help="How long a request waits for the peer holder's answer to each "
            "step (lookup, pin, release) before it computes the prefix itself.",
        )
        parser.add_argument(
            "--peer-prefix-min-fetch-tokens",
            type=int,
            default=ServerArgs.peer_prefix_min_fetch_tokens,
            help="Minimum possible gain over the local prefix required to issue a peer lookup.",
        )
        parser.add_argument(
            "--peer-prefix-landing-tier",
            type=str,
            choices=["device", "host"],
            default=ServerArgs.peer_prefix_landing_tier,
            help="Prefill and fused readers require 'host'. Omit this option on "
            "decode-only holders, which export from their available cache tiers.",
        )
        parser.add_argument(
            "--peer-prefix-max-host-landing-size",
            type=float,
            default=ServerArgs.peer_prefix_max_host_landing_size,
            help="Maximum decimal GB per rank held by in-flight and ready peer landings. "
            "Defaults to half the usable Host L2 size.",
        )
        parser.add_argument(
            "--disk-tier-paths",
            type=str,
            nargs="+",
            default=ServerArgs.disk_tier_paths,
            help="Cache prefixes on the node's local SSD below Host L2: one "
            "directory per drive, on a file system that supports O_DIRECT "
            "(XFS or ext4, not tmpfs); each rank keeps one file in one of them. "
            "Host L2 writes its entries back to the file in the background and "
            "a request whose prefix only the file holds reads it into Host "
            "before its admission. The file's contents never outlive the "
            "process. Needs --kvstore-write-policy write_back and prefix "
            "caching; refused with --kvstore-storage-backend and "
            "--pipeline-parallel-size > 1. See docs/rfcs/0006-disk-tier.md.",
        )
        parser.add_argument(
            "--disk-tier-size-gb",
            type=float,
            default=ServerArgs.disk_tier_size_gb,
            help="The Disk tier's size per rank, in gigabytes.",
        )
        parser.add_argument(
            "--disk-tier-io",
            type=str,
            choices=["io_uring", "psync"],
            default=ServerArgs.disk_tier_io,
            help="How the Disk tier reaches its file: 'io_uring' (needs a "
            "kernel and seccomp policy that allow it) or 'psync', a pool of "
            "threads calling pread/pwrite. Required with --disk-tier-paths.",
        )
        parser.add_argument(
            "--disk-tier-write-mbps",
            type=int,
            default=ServerArgs.disk_tier_write_mbps,
            help="The bytes per second, in MB, each rank may write to its Disk "
            "tier file: the SSD's endurance budget. Required with "
            "--disk-tier-paths.",
        )
        parser.add_argument(
            "--disk-tier-config",
            type=str,
            default=ServerArgs.disk_tier_config,
            help="JSON object of Disk tier tuning settings; see "
            "docs/configuration/server.md for the keys and their defaults.",
        )
        # Retraction snapshot pool
        parser.add_argument(
            "--retraction-snapshot-host-gb",
            type=float,
            default=ServerArgs.retraction_snapshot_host_gb,
            help="Per-rank pinned Host pool, in gigabytes, that images a retracted "
            "request's unaligned tail pages, its groups Host L2 never holds, and "
            "its slot state (the hash-complete blocks go to Host L2 and stay "
            "pinned there until the request is restored; with --disable-kvstore "
            "the pool must hold whole images). A retracted request is suspended "
            "with its image and resumes exactly where it stopped once the image "
            "is copied back; nothing is recomputed. A victim whose image does not "
            "fit the Host (L2 pins, the pool or its rows) is aborted instead of "
            "imaged and the client told why, so the pool bounds how much can be "
            "suspended at once, never how long an admission waits. The explicit "
            "size, overriding --retraction-snapshot-ratio when set; 0 (the "
            "default) means not set. The prefill and encode roles never retract "
            "and ignore it.",
        )
        parser.add_argument(
            "--retraction-snapshot-ratio",
            type=float,
            default=ServerArgs.retraction_snapshot_ratio,
            help="Size of the retraction snapshot pool as a fraction of this rank's "
            "Device KV capacity (the base --kvstore-ratio uses). An explicit 0 "
            "disables the pool: no image can be taken and every capacity block "
            "aborts its victim -- the only way to get abort-only behaviour. "
            "Unset (the default) derives the size: 0.1 of the Device KV without "
            "the KVStore (whole images; an on-by-default pool must stay cheap to "
            "pin; 1 uses Device KV's usable LCM-block count, with image rows "
            "limited separately), else the tails "
            "of --retraction-snapshot-max-requests images (one page per group "
            "that publishes to Host L2, a request's worst case for a group that "
            "never does), the slot-state arena coming on top.",
        )
        parser.add_argument(
            "--retraction-snapshot-max-requests",
            type=int,
            default=ServerArgs.retraction_snapshot_max_requests,
            help="Slot-state image rows of the retraction snapshot pool, i.e. the "
            "most requests suspended at once. 0 (the default) derives to this "
            "rank's resident capacity C: --max-num-seqs / attention-DP size "
            "plus --disaggregation-decode-extra-slots. An explicit positive "
            "limit is preserved. Image rows and "
            "Host KV space are separate limits; when no eligible image fits, "
            "capacity recovery aborts a resident rather than imaging it. "
            "Refused with --retraction-snapshot-ratio 0.",
        )
        parser.add_argument(
            "--debug-force-retraction-interval",
            type=int,
            default=ServerArgs.debug_force_retraction_interval,
            help="TEST ONLY. Every |N| scheduler plans retract the oldest quiescent "
            "decoding request (N > 0) or the one prefilling request between its "
            "chunks (N < 0) without capacity pressure, so the suspend/restore "
            "path runs on every request of a test run. Refused with "
            "--retraction-snapshot-ratio 0. 0 (the default) is off; never set it "
            "in serving.",
        )
        parser.add_argument(
            "--debug-force-retraction-max-per-request",
            type=int,
            default=ServerArgs.debug_force_retraction_max_per_request,
            help="TEST ONLY. Bound successfully imaged forced retractions per "
            "request admission. Omission preserves unlimited forcing. An explicit "
            "value must be positive and requires a nonzero "
            "--debug-force-retraction-interval. Failed attempts and waits do not "
            "consume it; ordinary capacity retractions are unaffected.",
        )
        # Mamba Cache
        parser.add_argument(
            "--mamba-ssm-dtype",
            type=str,
            default=ServerArgs.mamba_ssm_dtype,
            choices=["float32", "bfloat16"],
            help="Dtype of the stored linear-attention recurrent state (GDN "
            "and KDA SSM state). Scans accumulate in float32 either way; "
            "bfloat16 halves the state memory.",
        )
        parser.add_argument(
            "--max-prefill-tokens",
            metavar="MAX_PREFILL_TOKENS",
            type=int,
            default=ServerArgs.max_prefill_tokens,
            help=(
                "Maximum prefill-token budget used when chunked prefill is "
                "disabled. Per-iteration scheduling is controlled by "
                "--chunked-prefill-size."
            ),
        )
        parser.add_argument(
            "--chunk-prefill-kv-size",
            type=int,
            default=ServerArgs.chunk_prefill_kv_size,
            help=(
                "Prefill batch KV capacity in tokens, including cached prefixes. "
                "Converted to a page budget; each request is rounded up separately "
                "before summing. Its page-aligned capacity must exceed the maximum "
                "prompt length; an undersized budget fails startup. Omit to keep "
                "the existing unbounded batch policy."
            ),
        )
        delay = parser.add_argument_group(
            "Prefill Delay",
            "Fused attention-DP scheduling. Set both attempt intervals to enable "
            "the gate. Short-prompt windows are optional and default to zero.",
        )
        delay.add_argument(
            "--prefill-attempt-interval",
            metavar="ROUNDS",
            type=int,
            default=ServerArgs.prefill_attempt_interval,
            help="Rounds between ALL attempt points. On an "
            "ALL point the attention-DP ranks that would decode and also "
            "have prefill work open the group's prefill gate together, so "
            "the group batches prefills instead of each rank interrupting "
            "the others' decode rounds alone. Unset plans prefill every "
            "round. Requires --prefill-any-attempt-interval.",
        )
        delay.add_argument(
            "--prefill-any-attempt-interval",
            metavar="ROUNDS",
            type=int,
            default=ServerArgs.prefill_any_attempt_interval,
            help="Rounds between ANY attempt points, where "
            "one rank's backlog opens the gate, bounding how long a prefill "
            "waits. Must be >= --prefill-attempt-interval.",
        )
        delay.add_argument(
            "--prefill-single-round",
            action="store_true",
            default=ServerArgs.prefill_single_round,
            help="One prefill round per window. The round "
            "after a prefill round is not an ALL point while any rank would "
            "decode, so a backlog does not drain in consecutive prefill "
            "rounds; the next ALL point is --prefill-attempt-interval rounds "
            "later. An idle engine still admits at once. Requires "
            "--prefill-attempt-interval.",
        )
        delay.add_argument(
            "--prefill-delay-min-tokens",
            metavar="TOKENS",
            type=int,
            default=ServerArgs.prefill_delay_min_tokens,
            help="Allow one idle replica to request an early prefill window when its "
            "sole waiting prompt has an uncached suffix strictly shorter than this "
            "threshold, excluding replayed cache tokens. Requires attention DP, both "
            "gate intervals, and either a TP or EP group spanning multiple ranks or "
            "--kvstore-storage-backend. Set to at least 2 (and < 2**31), or 0 to disable.",
        )
        delay.add_argument(
            "--prefill-delay-release-window",
            metavar="ROUNDS",
            type=int,
            default=ServerArgs.prefill_delay_release_window,
            help="Number of scheduling rounds after an empty ANY point that "
            "allow an early-window vote. Requires --prefill-delay-min-tokens. Must be "
            "smaller than the ANY interval. Zero limits early windows to closed ALL points.",
        )

        # Other runtime options
        parser.add_argument(
            "--stream-interval",
            type=int,
            default=ServerArgs.stream_interval,
            help="Streaming buffer size in generated tokens: send the first step's "
            "tokens at once, then whenever at least this many tokens are unsent. A "
            "smaller value streams more smoothly; a larger value sends fewer, "
            "larger chunks.",
        )
        parser.add_argument(
            "--seed",
            metavar="SEED",
            type=int,
            default=ServerArgs.seed,
            help="The random seed.",
        )
        parser.add_argument(
            "--bootstrap-send-timeout-seconds",
            type=float,
            default=ServerArgs.bootstrap_send_timeout_seconds,
            help="Maximum time to send launch arguments to one native rank; "
            "does not limit model loading or readiness.",
        )
        parser.add_argument(
            "--distributed-timeout-seconds",
            metavar="DISTRIBUTED_TIMEOUT_SECONDS",
            type=int,
            default=ServerArgs.distributed_timeout_seconds,
            help="Set the timeout of the torch.distributed process groups "
            "(initialization and collectives); the fused KVP history "
            "all-gather's in-kernel waits end before it (see "
            "docs/serving/parallelism.md).",
        )
        parser.add_argument(
            "--cpu-collective-timeout-seconds",
            type=float,
            default=ServerArgs.cpu_collective_timeout_seconds,
            help="Optional total timeout for active Rust CPU collectives; idle frontend relay waits are excluded. Choose a budget that covers rank skew during model operations.",
        )
        parser.add_argument(
            "--download-dir",
            type=str,
            default=ServerArgs.download_dir,
            help="Model download directory for huggingface.",
        )
        parser.add_argument(
            "--base-gpu-id",
            type=int,
            default=ServerArgs.base_gpu_id,
            help="The base GPU ID to start allocating GPUs from. Useful when running multiple instances on the same machine.",
        )
        parser.add_argument(
            "--gpu-id-step",
            type=int,
            default=ServerArgs.gpu_id_step,
            help="The delta between consecutive GPU IDs that are used. For example, setting it to 2 will use GPU 0,2,4,...",
        )

        # Logging
        parser.add_argument(
            "--enable-async-logging",
            action=argparse.BooleanOptionalAction,
            default=ServerArgs.enable_async_logging,
            help=(
                "Write Rust host and default Python root logs on background "
                "threads. Bounded queues drop new records when full. Disabled "
                "by default; incompatible with TOKENSPEED_LOGGING_CONFIG_PATH."
            ),
        )
        parser.add_argument(
            "--log-level",
            type=str,
            default=ServerArgs.log_level,
            help="The logging level of all loggers.",
        )
        parser.add_argument(
            "--enable-log-request-stats",
            "--enable-request-time-stats-logging",
            action=argparse.BooleanOptionalAction,
            default=ServerArgs.enable_log_request_stats,
            help=(
                "Log a one-line per-request performance summary when each request "
                "finishes or aborts: timings (queue/prefill/ttft/total/preemption), "
                "token counts (prompt/cache/output), cache-hit rate, decode "
                "throughput, and spec-decode acceptance. Measured entirely on the "
                "host (no GPU sync), so it adds no engine slowdown."
            ),
        )
        parser.add_argument(
            "--enable-metrics",
            action="store_true",
            help="Enable the selected metrics reporters.",
        )
        parser.add_argument(
            "--metrics-reporters",
            action="append",
            default=None,
            help="Select prometheus or a registered metrics reporter (repeat for multiple; defaults to prometheus).",
        )
        parser.add_argument(
            "--metrics-reporter-config",
            type=str,
            default=ServerArgs.metrics_reporter_config,
            help="JSON file mapping external metrics reporter names to their configurations.",
        )
        parser.add_argument(
            "--metrics-port",
            type=int,
            default=ServerArgs.metrics_port,
            help="Port for the engine's Prometheus /metrics HTTP endpoint, served "
            "by the engine's main process when --enable-metrics is on. Defaults "
            "to an automatically allocated free port (logged at startup); 0 "
            "also auto-allocates.",
        )
        parser.add_argument(
            "--metrics-host",
            type=str,
            default=ServerArgs.metrics_host,
            help="Bind host for the /metrics endpoint. Defaults to --host.",
        )
        parser.add_argument(
            "--prefill-execution-time-new-tokens-buckets",
            type=str,
            default=ServerArgs.prefill_execution_time_new_tokens_buckets,
            help=(
                "Comma-separated positive integer upper bounds for bucketing "
                "prefill execution time by uncached prompt tokens "
                "(prompt_tokens - cached_tokens), e.g. "
                "'1024,4096,16384,65536,131072'. Requests above the largest "
                "bound are recorded under gt_<max>."
            ),
        )

        parser.add_argument(
            "--app-key",
            type=str,
            default=ServerArgs.app_key,
            help="Set app key of the server",
        )

        parser.add_argument(
            "--decode-log-interval",
            type=int,
            default=ServerArgs.decode_log_interval,
            help="The log interval of decode batch.",
        )
        parser.add_argument(
            "--kv-events-config",
            type=str,
            default=ServerArgs.kv_events_config,
            help=(
                "JSON KV cache event publisher config. Set "
                "'enable_kv_cache_events': true and publisher 'zmq' to "
                "publish device prefix-cache mutations."
            ),
        )
        parser.add_argument(
            "--otlp-traces-endpoint",
            type=str,
            default=ServerArgs.otlp_traces_endpoint,
            help=(
                "OTLP/HTTP traces endpoint (a collector's /v1/traces, "
                "Jaeger, or Langfuse). Each finished request exports one "
                "span built from its lifecycle timestamps; the serving "
                "loop never blocks on it."
            ),
        )
        parser.add_argument(
            "--trace-sample-ratio",
            type=float,
            default=ServerArgs.trace_sample_ratio,
            help="The share of requests the OTLP endpoint traces (0..1).",
        )

        parser.add_argument(
            "--trace-provider",
            type=str,
            default=ServerArgs.trace_provider,
            help="Registered plugin provider of custom trace context; omission retains native generation.",
        )

        # Data parallelism
        parser.add_argument(
            "--data-parallel-size",
            metavar="DATA_PARALLEL_SIZE",
            type=int,
            default=ServerArgs.data_parallel_size,
            help="The data parallelism size. If not set, inferred from world_size and attn_tp_size.",
        )
        parser.add_argument(
            "--pipeline-parallel-size",
            metavar="PIPELINE_PARALLEL_SIZE",
            type=int,
            default=ServerArgs.pipeline_parallel_size,
            help="Number of pipeline stages for prefill chunk pipelining. "
            "Only supported with --disaggregation-mode prefill.",
        )
        parser.add_argument(
            "--pp-layer-partition",
            metavar="PP_LAYER_PARTITION",
            type=lambda arg: tuple(int(v) for v in arg.split(",")),
            default=ServerArgs.pp_layer_partition,
            help="Explicit per-stage layer counts for pipeline parallelism, "
            'front to back, e.g. "8,11,11,8". Must have one entry per stage '
            "and sum to the model's layer count. Default: even split with "
            "the remainder on the front stages.",
        )

        # Expert parallelism
        parser.add_argument(
            "--expert-parallel-size",
            "--ep-size",
            type=int,
            default=ServerArgs.ep_size,
            help="The expert parallelism size.",
        )
        parser.add_argument(
            "--init-expert-location",
            type=str,
            default=ServerArgs.init_expert_location,
            help="Expert placement: 'trivial'; inline JSON (starts with '{'); "
            "a directory of per-rank *.expert-load.pt records; a .pt/.json "
            "file; otherwise a glob over record files. A 'logical_count' "
            "[layers, experts] load record derives the placement with the EPLB "
            "algorithm, a 'physical_to_logical_map' [layers, slots] pins it "
            "exactly. The EXPERT_LOAD profile activity writes load records.",
        )
        parser.add_argument(
            "--ep-num-redundant-experts",
            type=int,
            default=ServerArgs.ep_num_redundant_experts,
            help="Add this many physical expert slots per MoE layer for replicas "
            "of hot experts; the total must divide over the EP size.",
        )
        parser.add_argument(
            "--draft-ep-num-redundant-experts",
            type=int,
            default=ServerArgs.draft_ep_num_redundant_experts,
            help="Override --ep-num-redundant-experts for the draft model's MoE "
            "layers when target and draft expert counts have different "
            "remainders modulo ep_size.",
        )
        parser.add_argument(
            "--ep-dispatch-algorithm",
            type=str,
            default=ServerArgs.ep_dispatch_algorithm,
            choices=list(EP_DISPATCH_ALGORITHMS),
            help="How routing picks among an expert's replicas. Defaults to static "
            "with redundant experts. Other placements require an explicit choice. "
            "Use static_with_zero_expert for LongCat. Dynamic variants draw at random.",
        )
        parser.add_argument(
            "--eplb-algorithm",
            type=str,
            default=ServerArgs.eplb_algorithm,
            help="EPLB algorithm deriving the placement from a load record: "
            "auto, deepseek or deepseek_hierarchical.",
        )
        parser.add_argument(
            "--expert-distribution-recorder-mode",
            type=str,
            default=ServerArgs.expert_distribution_recorder_mode,
            choices=["stat"],
            help="'stat' counts the routes to every physical expert so the "
            "EXPERT_LOAD profile activity can dump a load record and "
            "--enable-eplb can rebalance from it.",
        )
        parser.add_argument(
            "--enable-eplb",
            action="store_true",
            help="Online expert rebalancing: every --eplb-rebalance-num-iterations "
            "forwards the sampled routing load is balanced "
            "with the EPLB algorithm and the expert weights move between slots, "
            "--eplb-rebalance-layers-per-chunk layers per scheduling round. "
            "Requires --expert-distribution-recorder-mode stat and a static "
            "--ep-dispatch-algorithm. The RebalanceExpertsReqInput "
            "control operation triggers one rebalance manually.",
        )
        parser.add_argument(
            "--eplb-rebalance-num-iterations",
            type=int,
            default=ServerArgs.eplb_rebalance_num_iterations,
            help="Forwards between two expert load snapshots under --enable-eplb "
            "(required with it).",
        )
        parser.add_argument(
            "--eplb-rebalance-layers-per-chunk",
            type=int,
            default=ServerArgs.eplb_rebalance_layers_per_chunk,
            help="Maximum MoE layers moved per scheduling round under --enable-eplb. "
            "Defaults to 8 or the target's MoE layer count, whichever is smaller.",
        )
        parser.add_argument(
            "--eplb-window-size",
            type=int,
            default=ServerArgs.eplb_window_size,
            help="Take the first snapshot after W forwards and sample the last W "
            "forwards of each subsequent interval (default: the full interval).",
        )
        parser.add_argument(
            "--eplb-balance-draft",
            action=argparse.BooleanOptionalAction,
            default=ServerArgs.eplb_balance_draft,
            help="Choose whether to rebalance the draft. Required with --enable-eplb "
            "when the draft supports online expert placement.",
        )
        parser.add_argument(
            "--enable-fp8-attn-proj",
            action="store_true",
            default=ServerArgs.enable_fp8_attn_proj,
            help="Use online block-FP8 QKV/O and GDN QKVZ/output projections "
            "in the Qwen3.5/Qwen4-Exp target model. GDN BA uses floating precision "
            "and MTP draft projections follow the checkpoint.",
        )
        parser.add_argument(
            "--dense-gemm-backend",
            type=str,
            default=ServerArgs.dense_gemm_backend,
            choices=["auto", "trtllm_cutedsl", "deepgemm"],
            help="Backend for standard 128x128 block-FP8 dense linears. "
            "auto prefers compatible CuTe-DSL on Blackwell at M > 16 GEMM rows. "
            "trtllm_cutedsl requires Blackwell and preserves checkpoint FP8 "
            "weights and FP32 scales without requantization. "
            "deepgemm preserves FP32 scales on Hopper; SM100/SM103/SM107 use "
            "UE8M0 weight requantization and packed activation scales. "
            "Other quantization formats and routed experts are unchanged.",
        )
        parser.add_argument(
            "--moe-backend",
            type=str,
            default=ServerArgs.moe_backend,
            help="MoE runner backend: auto, triton, gluon, flashinfer_trtllm, "
            "flashinfer_cutlass, flashinfer_cutedsl, flashinfer_cake, deep_gemm, "
            "mega_moe, gluon_petit, or a registered plugin solution. Under "
            "--numerics rl-bitwise the selected kernel must declare batch invariance.",
        )
        parser.add_argument(
            "--moe-cutlass-fused-finalize",
            action=argparse.BooleanOptionalAction,
            default=ServerArgs.moe_cutlass_fused_finalize,
            help="Enable GEMM2 atomic expert combine for unquantized FP16/BF16 "
            "MoE on flashinfer_cutlass, and NVFP4 SiTU and MXFP4 ClampedRelu2 MoE "
            "on flashinfer_cutedsl, for target and draft models. On by default; "
            "the fused reduction is not run-to-run reproducible. Forced off by "
            "--numerics rl-bitwise.",
        )
        parser.add_argument(
            "--moe-mxfp4-fp8-activation",
            action="store_true",
            help="Run MXFP4 routed experts with FP8 activations (on Hopper the "
            "FlashInfer cutlass W4A8 Humming MoE: about 1.8x faster than the "
            "default W4A16 path, a few percent of relative error on the expert "
            "outputs; validate the served model before relying on it). Applies to "
            "every MXFP4 expert layer, target and draft; the MoE plan fails at "
            "startup where the selected backend has no FP8-activation kernel for "
            "the layer.",
        )
        parser.add_argument(
            "--draft-moe-backend",
            type=str,
            default=ServerArgs.draft_moe_backend,
            help="MoE runner backend for the draft model in speculative decoding. "
            "If not set, defaults to --moe-backend.",
        )
        parser.add_argument(
            "--all2all-backend",
            metavar="ALL2ALL_BACKEND",
            type=str,
            default=ServerArgs.all2all_backend,
            choices=["none", "agrs", "deepep", "flashinfer", "gluon_petit"],
            help="MoE communication backend. agrs and flashinfer explicitly select "
            "the Kimi-K3 attention-DP transport; gluon_petit selects the fused "
            "Petit MegaMoE transport; none preserves existing behavior.",
        )
        parser.add_argument(
            "--deepep-mode",
            type=str,
            choices=["normal", "low_latency", "auto"],
            default=ServerArgs.deepep_mode,
            help="Select the mode when enable DeepEP MoE, could be `normal`, `low_latency` or `auto`. Default is `auto`, which means `low_latency` for decode batch and `normal` for prefill batch.",
        )
        parser.add_argument(
            "--disable-flashinfer-cutlass-moe-fp4-allgather",
            action="store_true",
            help="Disable flashinfer cutlass MoE FP4 allgather.",
        )

        # Multi-node distributed serving
        parser.add_argument(
            "--dist-init-addr",
            type=str,
            help="The host address for initializing distributed backend (e.g., `192.168.0.2:25000`, "
            "or `[fd00::2]:25000` for IPv6). "
            "Derived from the launcher environment under a multi-node Slurm step.",
        )
        parser.add_argument(
            "--nnodes",
            type=int,
            default=ServerArgs.nnodes,
            help="The number of nodes. Derived from SLURM_STEP_NUM_NODES when unset.",
        )
        parser.add_argument(
            "--node-rank",
            type=int,
            default=ServerArgs.node_rank,
            help="The node rank. Derived from SLURM_NODEID when unset.",
        )

        # Model override args
        parser.add_argument(
            "--hf-overrides",
            metavar="HF_OVERRIDES",
            type=str,
            help="A dictionary in JSON string format used to override default model configurations.",
            default=ServerArgs.hf_overrides,
        )

        # Kernel backend. Names are validated against the backend registry
        # after plugin discovery, so plugins can add their own.
        attention_backend_names = (
            "mha, mla, fa3, fa4, triton, gluon, flashinfer, trtllm, trtllm_mla, "
            "flashmla, tokenspeed_mla, hybrid_linear_attn"
        )
        parser.add_argument(
            "--attention-backend",
            type=str,
            default=ServerArgs.attention_backend,
            help="Choose the kernels for attention layers: "
            f"{attention_backend_names}, or a name a plugin registers. 'mha' "
            "selects compatible registered MHA kernels; 'gluon' forces "
            "registered Gluon MLA kernels.",
        )
        parser.add_argument(
            "--min-kv-split",
            type=int,
            default=None,
            help="Minimum decode KV splits for tokenspeed_mla target and draft attention "
            "(1–256). Omit to retain automatic selection. Larger values can improve "
            "long-context decoding at the cost of workspace and short-context latency.",
        )
        parser.add_argument(
            "--kda-backend",
            type=str,
            choices=["auto", "triton", "flashkda", "cutedsl_kda", "cudnn"],
            default=ServerArgs.kda_backend,
            help="KDA (Kimi Delta Attention) prefill kernel policy. On AMD, "
            "this setting is ignored and compatible kernels are selected using "
            "registry priority. On NVIDIA, 'auto' selects the fastest available "
            "backend "
            "(cutedsl_kda > flashkda > triton). Named backends are NVIDIA-specific: "
            "'triton' uses the portable Triton scan from flash-linear-attention "
            "(fla), 'flashkda' uses the optional "
            "FlashKDA library (source build, SM90+), and 'cutedsl_kda' uses the "
            "FlashInfer CuTe DSL KDA prefill kernel on SM100/SM103/SM107. 'cudnn' uses FlashInfer's "
            "cuDNN KDA prefill engine on SM100/SM103. Decode is unaffected.",
        )
        parser.add_argument(
            "--linear-attn-history-capacity",
            type=int,
            default=ServerArgs.linear_attn_history_capacity,
            help="FP32 decode records per execution slot and GDN or KDA layer, "
            "including the full verify window. Supported KDA targets and GDN "
            "verify windows wider than one token default to "
            f"{DEFAULT_LINEAR_ATTN_HISTORY_CAPACITY}; GDN at verify width 1 "
            "retains history only when set.",
        )
        legacy_history_args = parser.add_argument_group(
            "Deprecated linear-attention capacity options"
        )
        legacy_history_args.add_argument(
            "--kda-history-capacity",
            type=int,
            default=ServerArgs.kda_history_capacity,
            help="Compatibility alias for --linear-attn-history-capacity on KDA targets.",
        )
        parser.add_argument(
            "--drafter-attention-backend",
            type=str,
            help="Attention backend for drafter model in speculative decoding "
            f"({attention_backend_names}, or a plugin's). If not specified, uses "
            "the same backend as the main model (attention_backend).",
        )
        parser.add_argument(
            "--skip-softmax-threshold",
            type=float,
            default=ServerArgs.skip_softmax_threshold,
            help="BLASST skip-softmax sparsity threshold for the gluon MHA "
            "prefill kernel (gfx950 only). A K/V block is skipped only when "
            "every row in the query tile has exp(block_max_score - "
            "running_max) below this threshold. 0.0 (default) is exact "
            "dense attention; the skip rate for a given threshold must be "
            "calibrated per model and sequence length. Only takes effect "
            "when every request in the batch has a zero-length cached "
            "prefix and the planner routes the batch to prefill; if any "
            "request in the batch has a cache hit, or the backend's "
            "registered prefill kernel does not clear the planner's "
            "performance cutoff (as with FP8/MXFP8 KV cache and the triton "
            "backend), the whole batch falls through to the KV-cache-extend "
            "path, which never reaches this kernel and silently ignores the "
            "threshold. Backends that do reach kernel selection raise an "
            "error there if they lack gluon skip-softmax support, rather "
            "than silently ignoring it.",
        )
        qsa_prefill = parser.add_mutually_exclusive_group()
        qsa_prefill.add_argument(
            "--enable-qsa-prefill-bf16-scratch",
            action="store_true",
            dest="enable_qsa_prefill_bf16_scratch",
            default=ServerArgs.enable_qsa_prefill_bf16_scratch,
            help="Enable optimized large target QSA prefills with FP8 E4M3 KV. "
            "Eligible SM107 layouts read the cache directly by default on "
            "unified workers and reserve only the BF16 output. For disaggregated "
            "serving, enable on both workers. Explicit enable also permits copying "
            "KV to BF16 scratch on other supported SM100 to SM107 layouts. "
            "Requires QSA and a prefill chunk of at least 2048 rows. "
            "The decode role reserves no scratch.",
        )
        qsa_prefill.add_argument(
            "--disable-qsa-prefill-bf16-scratch",
            action="store_false",
            dest="enable_qsa_prefill_bf16_scratch",
            default=ServerArgs.enable_qsa_prefill_bf16_scratch,
            help="Keep ordinary QSA prefill even when direct FP8 cache reads "
            "would be selected automatically on SM107.",
        )
        parser.add_argument(
            "--enable-ple-hot-cache",
            action="store_true",
            default=ServerArgs.enable_ple_hot_cache,
            help="Cache frequently read rows of eligible offloaded Qwen4-Exp PLE "
            "tables in GPU memory. Disabled by default. "
            "Requires PLE offloading and a supported table format and CUDA kernel. "
            "Small lookups and CUDA graphs use regular host gather. "
            "TOKENSPEED_PLE_HOST_CACHE_SLOTS must be a power of two greater than one.",
        )
        parser.add_argument(
            "--sampling-backend",
            type=str,
            default=ServerArgs.sampling_backend,
            help="Sampling backend, including names registered by runtime plugins. "
            "'flashinfer' (default on NVIDIA): temperature/top_k/top_p via fused "
            "softmax + top_k_top_p_sampling_from_probs on FlashInfer's batch "
            "stream; min_p and penalties silently ignored; finite top_k < 128. "
            "'deepinfer' (default on Ascend): per-request temperature, "
            "top-k, top-p, min-p, penalties, logit bias, grammar and dense chain "
            "verification; the --numerics rl-bitwise sampler. Uses full "
            "vocabulary rows and slot-indexed count and bias tables. "
            "'greedy' (default on AMD): argmax and exact-match verification. "
            "'triton': temperature/top_k/top_p via logits-to-Gumbel-Max. "
            "Does not apply min_p or penalties. "
            "'sonic': fused sampling and chain verification covering greedy, "
            "temperature/top_k/top_p/min_p, penalties, logit_bias and grammar for both "
            "single-step sampling and chain verification; a request with no top_k, top_p "
            "or min_p samples its whole vocabulary, the others select among its top-128 "
            "candidates. bf16 logits are ranked at bf16 resolution; fp32 logits "
            "(soft-capped heads) are sampled exactly in fp32. "
            "Its kernel config per batch size comes from a table measured on "
            "Blackwell, so nothing is tuned at startup. Allocates slot-indexed "
            "[max_req_pool_size, vocab_size] token counts and logit bias: about 10 bytes "
            "per element on device (substantial memory).",
        )
        parser.add_argument(
            "--sampling-stream",
            type=str,
            default=ServerArgs.sampling_stream,
            choices=list(SAMPLING_STREAMS),
            help="Ignored; kept for compatibility. flashinfer always samples "
            "from its batch stream, deepinfer and draft proposals from "
            "per-request (seed, position) streams.",
        )
        parser.add_argument(
            "--dp-sampling",
            action="store_true",
            default=ServerArgs.dp_sampling,
            help=(
                "Enable Batch-DP spec-verify sampling. Requires flashinfer or "
                "a DP-capable plugin sampling backend. Backend selection defaults "
                "to auto; override with TOKENSPEED_DP_SAMPLING_BACKEND."
            ),
        )
        parser.add_argument(
            "--dp-sampling-min-bs",
            type=int,
            default=ServerArgs.dp_sampling_min_bs,
            help="Minimum effective decode batch for Batch-DP spec-verify. "
            "Defaults to 2 * TP size.",
        )
        parser.add_argument(
            "--attention-use-fp4-indexer-cache",
            "--attention-config.use-fp4-indexer-cache",
            "--attention_config.use_fp4_indexer_cache",
            type=str_to_bool,
            nargs="?",
            const=True,
            default=ServerArgs.attention_use_fp4_indexer_cache,
            help="Use the MXFP4 sparse attention indexer cache layout.",
        )
        parser.add_argument(
            "--attention-config.use-trtllm-ragged-deepseek-prefill",
            "--attention-config.use_trtllm_ragged_deepseek_prefill",
            "--attention_config.use_trtllm_ragged_deepseek_prefill",
            dest="use_trtllm_ragged_deepseek_prefill",
            type=str_to_bool,
            nargs="?",
            const=True,
            default=ServerArgs.use_trtllm_ragged_deepseek_prefill,
            help="Use ragged prefill for DeepSeek MLA attention.",
        )
        parser.add_argument(
            "--deepseek-v4-mega-moe-max-num-tokens",
            type=int,
            default=ServerArgs.deepseek_v4_mega_moe_max_num_tokens,
            help=(
                "DeepSeek V4.1 MegaMoE staging-buffer cap on tokens per forward "
                "(0 = derive from chunked-prefill / cuda-graph budgets)."
            ),
        )
        parser.add_argument(
            "--deepseek-v4-indexer-prefill-max-logits-mb",
            type=int,
            default=ServerArgs.deepseek_v4_indexer_prefill_max_logits_mb,
            help=(
                "Sparse indexer workspace cap (MiB) for one logits tile of a "
                "prefill or mixed forward: its extend rows, and under KV "
                "parallelism a mixed forward's decode rows."
            ),
        )
        parser.add_argument(
            "--engram-host-table",
            action=argparse.BooleanOptionalAction,
            default=ServerArgs.engram_host_table,
            help=(
                "DeepSeek V4.1 Engram: store the two FP8 n-gram tables in host "
                "memory and gather rows through UVA. Frees HBM for KV cache. "
                "See --engram-host-table-layout. Requires enough host RAM."
            ),
        )
        parser.add_argument(
            "--engram-group-size",
            type=int,
            default=ServerArgs.engram_group_size,
            help="Workers sharing V4.1 Engram tables in one NVLink or Ascend scale-up domain. "
            "On CUDA, a value dividing the engine world size partitions the engine into "
            "disjoint contiguous shard groups (for example, one group per node). "
            "NVLink workers require a shared IMEX channel and --engram-group-store.",
        )
        parser.add_argument(
            "--engram-group-store",
            default=ServerArgs.engram_group_store,
            help="Startup rendezvous of the Engram group, fresh for each launch: "
            "tcp://HOST:PORT of a store served by `python -m "
            "tokenspeed.runtime.models.engram_group_store --serve HOST:PORT`, or "
            "a directory on a filesystem every worker sees.",
        )
        parser.add_argument(
            "--engram-host-table-dir",
            type=str,
            default=ServerArgs.engram_host_table_dir,
            help=(
                "Directory for shared Engram mmap files. Default: /dev/shm "
                "when it has enough free space, otherwise /scratch or /tmp. "
                "Used only when several ranks share tables in mmap memory (see "
                "--engram-host-table-alloc). Docker often caps /dev/shm at "
                "32-64 GiB, too small for a full V4.1 table."
            ),
        )
        parser.add_argument(
            "--engram-host-table-layout",
            type=str,
            choices=["auto", "shared", "sharded"],
            default=ServerArgs.engram_host_table_layout,
            help=(
                "Host Engram layout when --engram-host-table is set. shared: one "
                "full copy per node, skip the lookup all-reduce. sharded: each "
                "attention-TP rank holds a host shard and keeps the all-reduce "
                "(anonymous mapping, huge-page friendly). auto: sharded when "
                "attention TP > 1, else shared."
            ),
        )
        parser.add_argument(
            "--engram-host-table-alloc",
            type=str,
            choices=["auto", "cumem", "mmap"],
            default=ServerArgs.engram_host_table_alloc,
            help=(
                "Host memory of shared Engram tables. cumem: pinned host-NUMA "
                "memory from CUDA virtual memory management, which GPUs map "
                "with 2 MiB pages, so random-row lookups miss the GPU TLB far "
                "less than with the 4-64 KiB base pages of a registered shared "
                "file; the ranks of a host share one copy through FABRIC handles; "
                "fails if unavailable. mmap: a registered shared file (see "
                "--engram-host-table-dir), or registered anonymous memory for "
                "a single rank. auto: cumem when every rank can use it, "
                "otherwise mmap on every rank (with a warning on NVIDIA)."
            ),
        )
        parser.add_argument(
            "--engram-host-table-numa",
            type=str,
            choices=["interleave", "writer"],
            default=ServerArgs.engram_host_table_numa,
            help=(
                "Placement of cumem Engram tables. interleave: alternate 2 GiB "
                "chunks over the host NUMA nodes of the GPUs the job's ranks "
                "use on that host. writer: keep them on the NUMA node of the "
                "GPU of the rank that loads them. A single rank's table stays "
                "on its own GPU's node either way."
            ),
        )
        parser.add_argument(
            "--decode-monokernel",
            action=argparse.BooleanOptionalAction,
            default=ServerArgs.decode_monokernel,
            help=(
                "Run each decoder layer's decode step as one persistent "
                "monokernel launch, for small decode and speculative verify "
                "steps (each model's seam names the steps and parallel "
                "layouts its kernels serve). Models: "
                f"{', '.join(DECODE_MONOKERNEL_ARCHITECTURES)} on gfx950. "
                "Startup fails when a layer cannot be packed for its "
                "monokernel. A speculative draft with monokernels of its "
                "own takes the switch too when its target is one they serve ("
                + "; ".join(
                    f"{draft}: {', '.join(targets)}"
                    for draft, targets in DRAFT_MONOKERNEL_TARGETS.items()
                )
                + "); every other draft keeps the regular path. Other steps "
                "keep the regular path."
            ),
        )
        parser.add_argument(
            "--monokernel-stuck-record-dir",
            type=str,
            default=ServerArgs.monokernel_stuck_record_dir,
            help=(
                "With --decode-monokernel: a directory on tmpfs (for example "
                "/dev/shm) where each rank keeps "
                "its stuck-poll record file (stuck-rank<N>-pid<P>.bin and a "
                ".json sidecar). A launch poll that gives up writes what it "
                "waited for there before the launch traps, so the record "
                "outlives the process; a run without a stuck poll removes the "
                "files at exit. Without it the records stay in pinned memory "
                "and are logged when the failure reaches Python. GLM-5.3's "
                "launches write no records, so its startup refuses the option."
            ),
        )
        parser.add_argument(
            "--inkling2-loop-num-passes",
            type=int,
            default=ServerArgs.inkling2_loop_num_passes,
            help=(
                "Loop passes per token for an inkling2_loop checkpoint with "
                "loop_config.is_varloop=true (at least 1); each pass runs "
                "the loop core's layers once more. Default: the "
                "checkpoint's num_passes. A draft model needs the "
                "checkpoint's count: it reads fixed layer visits."
            ),
        )
        parser.add_argument(
            "--inkling2-loop-share-cache",
            action="store_true",
            default=ServerArgs.inkling2_loop_share_cache,
            help=(
                "For an inkling2_loop checkpoint with loop_config.is_varloop="
                "true: every loop pass of a core layer reads and writes that "
                "layer's one KV cache, so later tokens attend to the last "
                "pass's K/V, instead of one cache per pass. Cuts the loop "
                "core's KV memory; convolution state stays one per pass."
            ),
        )
        parser.add_argument(
            "--grammar-backend",
            type=str,
            choices=["xgrammar", "none"],
            default=ServerArgs.grammar_backend,
            help=(
                "Grammar backend. 'none' disables grammar-guided decoding "
                "entirely; requests with json_schema, regex, ebnf or "
                "structural_tag are then rejected as invalid requests. The default "
                "is checkpoint-specific."
            ),
        )
        parser.add_argument(
            "--reasoning-parser",
            type=str,
            default=ServerArgs.reasoning_parser,
            help=(
                "Reasoning parser name (e.g. 'minimax', 'kimi_k25'). "
                "Used to defer json_schema grammars past the model's "
                "reasoning channel."
            ),
        )
        parser.add_argument(
            "--grammar-compile-timeout-secs",
            type=float,
            default=ServerArgs.grammar_compile_timeout_secs,
            help="Per-compile wallclock budget before the request is aborted.",
        )
        parser.add_argument(
            "--grammar-compile-max-retries",
            type=int,
            default=ServerArgs.grammar_compile_max_retries,
            help="Compile timeouts allowed before a grammar key is permanently rejected.",
        )
        parser.add_argument(
            "--disable-any-whitespace",
            action="store_true",
            default=ServerArgs.disable_any_whitespace,
            help="Compile xgrammar JSON grammars in tight mode (no arbitrary "
            "whitespace between tokens). Mitigates models that wedge into "
            "endless whitespace until length cutoff. xgrammar only.",
        )
        parser.add_argument(
            "--disable-capturable-grammar",
            action="store_true",
            default=ServerArgs.disable_capturable_grammar,
            help="Force the synchronous eager grammar fallback even on CUDA. "
            "For parity-testing the captured-grammar path: output should "
            "match; throughput will be lower (sync stall every step).",
        )
        parser.add_argument(
            "--mla-disable-ragged",
            action="store_true",
            help="Disable the ragged prefill wrapper on MLA kernel backends during EXTEND.",
        )

        # Speculative decoding
        parser.add_argument(
            "--enable-dp-local-cuda-graph",
            action="store_true",
            default=ServerArgs.enable_dp_local_cuda_graph,
            help="Select decode CUDA graph capacities independently on attention-DP "
            "ranks. Currently requires a supported DSPARK drafter, target and draft "
            "MegaMoE, and TP1 for attention/dense/MoE/LM head. The sampler must be "
            "deepinfer, greedy, sonic, or flashinfer with "
            "--speculative-rejection-sample-method block or synthetic.",
        )
        parser.add_argument(
            "--enable-adaptive-verify",
            action="store_true",
            default=ServerArgs.enable_adaptive_verify,
            help="Reduce target query rows using adaptive verification. "
            "For DFlash, initial packed MHA admission is restricted to SM90 "
            "(Hopper) GPUs; SM100 (Blackwell) and other architectures will be "
            "admitted after hardware verification.",
        )
        parser.add_argument(
            "--enable-dsv41-adaptive-dspark",
            action="store_true",
            default=ServerArgs.enable_dsv41_adaptive_dspark,
            help="Adapt DeepSeek V4.1 DSpark verification capacity using confidence "
            "and calibrated step costs. Requires graphs, --disable-prefill-graph "
            "and deepinfer, greedy or sonic. Sampled verification requires attention TP1.",
        )
        parser.add_argument(
            "--dsv41-dspark-min-batch-size",
            type=int,
            default=ServerArgs.dsv41_dspark_min_batch_size,
            help="Enable adaptive DSpark when the maximum actual local decode "
            "batch size across attention ranks reaches this threshold. Uneven "
            "or idle DP ranks share the selected physical query capacity.",
        )
        parser.add_argument(
            "--draft-model-path-use-base",
            action="store_true",
            help="The path of the draft model weights use the path of the base model",
        )
        parser.add_argument(
            "--speculative-config",
            "--speculative_config",
            type=str,
            default=ServerArgs.speculative_config,
            help="JSON speculative decoding configuration. Supported keys are method, model, num_speculative_tokens, synthetic_acceptance_length and rejection_sample_method.",
        )
        parser.add_argument(
            "--speculative-algorithm",
            type=str,
            help="Speculative algorithm. In-tree: EAGLE3, EAGLE4, MTP, DFLASH, "
            "DSPARK, DUMMY; plugins may register more (validated after plugin "
            "discovery).",
        )
        parser.add_argument(
            "--speculative-draft-model-path",
            type=str,
            help="The path of the draft model weights. This can be a local folder or a Hugging Face repo ID.",
        )
        parser.add_argument(
            "--speculative-draft-model-revision",
            type=str,
            default=None,
            help="The draft model version to use when the draft has its own "
            "repository: a branch name, a tag name, or a commit id. If "
            "unspecified, the draft uses its repository's default version. A "
            "draft inside the target checkpoint uses --revision.",
        )
        parser.add_argument(
            "--speculative-draft-model-quantization",
            type=str,
            default=ServerArgs.speculative_draft_model_quantization,
            help="Quantization method for the draft model. Defaults to 'unquant'.",
        )
        parser.add_argument(
            "--speculative-draft-lm-head-quantization",
            type=str,
            default=ServerArgs.speculative_draft_lm_head_quantization,
            choices=["none", "fp8_weight_only"],
            help="Qwen3.8, Qwen4 MoE and GLM-5.3-Flash MTP: the draft steps "
            "project through a copy of the target's LM head with E4M3 rows and one FP32 scale per "
            "vocabulary row (fp8_weight_only), made at startup; the target's "
            "verify keeps its BF16 head. A draft numerics change. none shares "
            "the target's head.",
        )
        parser.add_argument(
            "--speculative-draft-moe-quantization",
            type=str,
            default=ServerArgs.speculative_draft_moe_quantization,
            choices=["none", "mxfp4"],
            help="Qwen3.8 and Qwen4 MoE MTP: quantize the draft layer's BF16 "
            "routed experts to MXFP4 at load, with the Quark scheme of the "
            "target's experts (mxfp4), so the draft runs the target's MXFP4 MoE "
            "kernels. A draft numerics change. none keeps them BF16.",
        )
        parser.add_argument(
            "--speculative-num-steps",
            type=int,
            help="The number of steps sampled from draft model in Speculative Decoding.",
            default=ServerArgs.speculative_num_steps,
        )
        parser.add_argument(
            "--speculative-eagle-topk",
            type=int,
            help="Children each draft node expands to per step; above 1 the draft is a tree "
            "(EAGLE3, or EAGLE-style MTP), and --speculative-num-draft-tokens is its node budget.",
            default=ServerArgs.speculative_eagle_topk,
        )
        parser.add_argument(
            "--speculative-num-draft-tokens",
            type=int,
            help="The number of tokens sampled from the draft model in Speculative Decoding.",
            default=ServerArgs.speculative_num_draft_tokens,
        )
        parser.add_argument(
            "--speculative-exec-mode",
            type=int,
            choices=[-1, 0, 1, 2],
            help="EAGLE4 drafting: -1 for static trees only. EAGLE-Harness sizes "
            "chains and trees from --speculative-data-path in mode 0 (serving) "
            "or 1 (evaluation). Mode 2 measures that cost data.",
            default=ServerArgs.speculative_exec_mode,
        )
        parser.add_argument(
            "--speculative-data-path",
            type=str,
            help="EAGLE-Harness cost data directory (the cost/bs_<N> tree).",
            default=ServerArgs.speculative_data_path,
        )
        parser.add_argument(
            "--speculative-compute-intensity",
            type=str,
            choices=["high_intensity", "low_intensity", "chain_intensity"],
            help="EAGLE-Harness policy tier (high_intensity: the verify buckets "
            "and thresholds of compute-bound targets; chain_intensity: a one-child "
            "chain of dynamic depth, with --speculative-eagle-topk 1).",
            default=ServerArgs.speculative_compute_intensity,
        )
        parser.add_argument(
            "--speculative-chain-width-table",
            type=str,
            help="EAGLE-Harness chains (chain_intensity, exec modes 0 and 1): "
            "'MIN_BS:WIDTH,...'. A round of B >= MIN_BS live requests (the entry "
            "with the largest such MIN_BS) drafts WIDTH - 1 tokens per request (a "
            "verify tree of WIDTH nodes) without the confidence rule; smaller "
            "batches keep the rule, which decides at most 256 requests. Widths "
            "are capped at --speculative-num-draft-tokens. 'off' (the default): "
            "the rule decides every round, of at most 256 requests. The verify "
            "still runs every node of the window, so calibrate a table per "
            "workload (e.g. '64:4,384:3'). Ignored by trees and by the cost "
            "measurement (exec mode 2).",
            default=ServerArgs.speculative_chain_width_table,
        )
        parser.add_argument(
            "--synthetic-acceptance-length",
            type=float,
            default=ServerArgs.synthetic_acceptance_length,
            help="Benchmark-only mean accepted length including the guaranteed "
            "target token, in [1, speculative_num_draft_tokens]. Forces a "
            "floor/ceil acceptance distribution; generated text is not valid "
            "for correctness evaluation. Selects the synthetic rejection method. "
            "Requires greedy, sonic or flashinfer without DP sampling or output logprobs.",
        )
        parser.add_argument(
            "--speculative-rejection-sample-method",
            type=str,
            choices=REJECTION_SAMPLE_METHODS,
            default=ServerArgs.speculative_rejection_sample_method,
            help="Verify rule, as vLLM's rejection_sample_method. 'standard': the "
            "existing token-wise rule. 'block': block verification of a sampled "
            "DSPARK, DFLASH or EAGLE3 chain (--speculative-eagle-topk 1); requires "
            "flashinfer or triton. Synthetic forces acceptance lengths for benchmarking.",
        )
        parser.add_argument(
            "--speculative-greedy-drafts",
            action="store_true",
            default=ServerArgs.speculative_greedy_drafts,
            help="Propose each MTP draft step's most likely token instead of a sample "
            "from the draft distribution. The target still samples, so the output "
            "distribution is unchanged; sampled requests usually accept fewer drafts.",
        )
        parser.add_argument(
            "--gdn-verify-backend",
            choices=("triton", *FLASHINFER_GDN_VERIFY_BACKENDS),
            default=ServerArgs.gdn_verify_backend,
            help="Retained GDN chain verify implementation. FlashInfer on Rubin "
            "requires BF16 activations and --mamba-ssm-dtype bfloat16. "
            "Experimental flashinfer_paged stores the FP16 base in the live State page.",
        )
        parser.add_argument(
            "--enable-deferred-gdn-state",
            action="store_true",
            default=ServerArgs.enable_deferred_gdn_state,
            help="Defer accepted GDN recurrent replay by one round (BF16 T4 chains) "
            "when --linear-attn-history-capacity is omitted.",
        )
        parser.add_argument(
            "--disable-replay-ssm",
            dest="enable_replay_ssm",
            action="store_false",
            default=ServerArgs.enable_replay_ssm,
            help="Stage every verify position's recurrent state instead of "
            "replaying the accepted tokens (ReplaySSM, on by default for "
            "supported Qwen GDN and Nemotron-H Mamba2 targets).",
        )
        parser.add_argument(
            "--enable-replay-ssm",
            dest="enable_replay_ssm",
            action="store_true",
            help="Deprecated: ReplaySSM is on by default.",
        )
        parser.add_argument(
            "--full-vocab-top-k",
            type=int,
            default=ServerArgs.full_vocab_top_k,
            help="Fixed K (1..128) for opt-in binary full-vocabulary head/tail output; 0 disables it.",
        )
        parser.add_argument(
            "--enable-output-logprobs",
            action="store_true",
            default=ServerArgs.enable_output_logprobs,
            help="Enable per-token sampled-token logprobs. OFF by default; enabling extends the captured CUDA-graph footprint. Requests asking for logprobs on a server without this flag receive empty logprobs.",
        )
        parser.add_argument(
            "--enable-output-cumulative-probs",
            action="store_true",
            default=ServerArgs.enable_output_cumulative_probs,
            help="Return probability mass preceding each sampled token, ordered by "
            "descending probability and then ascending token ID, for sampling "
            "calibration. Requires output logprobs. Every sampling step keeps a "
            "copy of the score logits plus bounded temporaries; prefill and mixed "
            "steps sample outside any CUDA graph, so this memory comes from "
            "runtime headroom (leave room with --gpu-memory-utilization).",
        )
        parser.add_argument(
            "--input-logprob-chunk-tokens",
            type=int,
            default=ServerArgs.input_logprob_chunk_tokens,
            help="Prompt rows pushed through the LM head per chunk when a request asks for prompt (input) logprobs (SGLang logprob_start_len). A sizing knob only: the transient per-chunk cost is about chunk x vocab x 8 bytes (bf16 logits shard, bf16 TP-gathered logits, fp32 log-softmax) and the value never changes a result.",
        )
        parser.add_argument(
            "--eagle3-layers-to-capture",
            type=str,
            help="The layers of Eagle3 to capture.",
            default=ServerArgs.eagle3_layers_to_capture,
        )

        # Runtime options
        parser.add_argument(
            "--disable-pdl",
            action="store_true",
            help="Disable PDL launch.",
        )
        prefix_cache_group = parser.add_mutually_exclusive_group()
        prefix_cache_group.add_argument(
            "--enable-prefix-caching",
            action="store_true",
            default=ServerArgs.enable_prefix_caching,
            help="Enable prefix caching.",
        )
        prefix_cache_group.add_argument(
            "--disable-prefix-caching",
            dest="enable_prefix_caching",
            action="store_false",
            help="Disable prefix caching.",
        )
        parser.add_argument(
            "--enforce-eager",
            action="store_true",
            help="Disable CUDA graph.",
        )
        parser.add_argument(
            "--disable-cuda-graph-padding",
            action="store_true",
            help="Disable cuda graph when padding is needed. Still uses cuda graph when padding is not needed.",
        )
        parser.add_argument(
            "--disable-autotune",
            "--disable-flashinfer-autotune",
            action="store_true",
            help="Skip profiling missing kernel tactics during startup; kernel "
            "compilation warmup still runs. A matching "
            "persistent FlashInfer cache is still loaded; uncovered shapes use "
            "the library's heuristic fallback.",
        )
        parser.add_argument(
            "--enable-startup-requests",
            action="store_true",
            default=ServerArgs.enable_startup_requests,
            help="Before registering with the frontend, serve a few requests of "
            "the engine's own (one short, one of a full prefill chunk, then a "
            "full batch) through the ordinary serving path, so the first client "
            "requests do not compile what that path reaches. Not supported with "
            "--disaggregation-mode, --kvstore-storage-backend or "
            "--shared-l2-config.",
        )
        parser.add_argument(
            "--enable-cudagraph-gc",
            action="store_true",
            help="Enable garbage collection during CUDA graph capture. If disabled (default), GC is frozen during capture to speed up the process.",
        )
        parser.add_argument(
            "--disable-nccl-nvls",
            action="store_true",
            help="Disable NCCL NVLS even when an MNNVL-capable fabric is detected.",
        )
        parser.add_argument(
            "--disable-symm-mem",
            action="store_true",
            help="Disable NCCL cuMem support even when an MNNVL-capable fabric is detected.",
        )
        parser.add_argument(
            "--disable-overlap-schedule",
            action="store_true",
            help="Disable the overlap scheduler, which overlaps the CPU scheduler with GPU model worker. "
            "On a PD prefill server at PP=1 this also returns the event loop to in-flight depth 0; "
            "under PP the chunk pipeline keeps one forward per stage in flight.",
        )
        parser.add_argument(
            "--disable-tf32",
            action="store_true",
            help="Disable forcing TF32 on for cuBLAS/cuDNN. By default the server sets "
            "NVIDIA_TF32_OVERRIDE=1 and TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1.",
        )
        parser.add_argument(
            "--max-cudagraph-capture-size",
            metavar="MAX_CUDAGRAPH_CAPTURE_SIZE",
            type=int,
            default=ServerArgs.max_cudagraph_capture_size,
            help="Set the maximum batch size for CUDA graph capture. The default "
            "covers --cudagraph-capture-sizes; an explicit max below one of them "
            "is an error.",
        )
        parser.add_argument(
            "--cudagraph-capture-sizes",
            metavar="CUDAGRAPH_CAPTURE_SIZE",
            type=int,
            nargs="+",
            help="Set the list of batch sizes for CUDA graph capture.",
        )
        parser.add_argument(
            "--disable-prefill-graph",
            action="store_true",
            help="Disable cuda graph for prefill.",
        )
        parser.add_argument(
            "--disable-kda-prefill-graph",
            action="store_true",
            help="Disable KDA prefill CUDA graphs while retaining ordinary "
            "prefill and decode graph settings. KDA prefill attention whose "
            "kernel plans from capacity (cutedsl_kda, cudnn, AMD gfx950) is "
            "included in prefill graphs by default.",
        )
        parser.add_argument(
            "--prefill-graph-max-tokens",
            type=int,
            default=ServerArgs.prefill_graph_max_tokens,
            help="Largest encoder or ordinary prefill token bucket captured by the CUDA "
            "graph. Default (unset) = min(8192, chunked-prefill size); "
            "0 disables.",
        )
        prefill_token_sizes = parser.add_mutually_exclusive_group()
        prefill_token_sizes.add_argument(
            "--prefill-graph-capture-token-sizes",
            dest="prefill_graph_capture_sizes",
            metavar="TOKENS",
            type=int,
            nargs="+",
            help="Total input-token capacities per forward, summed across the "
            "batch; not per-request sequence lengths. Shorter inputs are padded. "
            "For pure prefill, count newly computed tokens, excluding cached "
            "prefixes. Unset: a relative-stride ladder with ~12.5%% spacing, "
            "subject to a 16-token minimum step and a 512-token maximum step.",
        )
        prefill_token_sizes.add_argument(
            "--prefill-graph-capture-sizes",
            dest="prefill_graph_capture_sizes",
            metavar="TOKENS",
            type=int,
            nargs="+",
            help="Compatibility alias for --prefill-graph-capture-token-sizes. "
            "Specify only one spelling.",
        )
        parser.add_argument(
            "--prefill-graph-decoder-capture-token-sizes",
            metavar="ROWS",
            type=int,
            nargs="+",
            help="CED decoder CUDA graph capacities in retained token rows. "
            "Explicit sizes are independent of the encoder buckets. By default, "
            "capture powers of two below the decoder window, then window-sized "
            "steps with coarser spacing for larger batches.",
        )
        parser.add_argument(
            "--prefill-graph-capture-batch-sizes",
            metavar="BS",
            type=int,
            nargs="+",
            help="Request capacities for inline prefill attention capture; "
            "replay rounds up to the smallest fitting captured batch size. "
            "Indexed GDN captures one capacity per token bucket, capped by its "
            "token count. It uses the largest configured capacity or defaults to "
            "--max-num-seqs per data-parallel rank. Empty slots consume zero tokens. "
            "Other recurrent scans capture one variant per compatible count and "
            "default to 4 within the bucket's valid range. "
            "Batches without a fitting capacity retain the ordinary attention breaks.",
        )
        parser.add_argument(
            "--enable-eager-prefill-padding",
            action="store_true",
            help="Pad an eager prefill to whole row tiles where the model's fast "
            "paths take only those (Kimi-K3's TP8 Iris MoE tail on gfx950), the "
            "way a prefill graph replay pads. Refused where no such path runs.",
        )
        parser.add_argument(
            "--enable-nan-detection",
            action="store_true",
            help="Enable the NaN guard: sanitize non-finite logits before "
            "sampling, detect requests whose logits contained NaN (or whose "
            "sampled token id escaped the vocab range), and terminate only "
            "those requests with a numerical error so corruption cannot "
            "spread to the rest of the batch.",
        )
        parser.add_argument(
            "--enable-nvtx",
            action="store_true",
            help="Emit NVTX ranges around input_prep / target_forward / "
            "sampling / drafter stages for nsys profiling. Off by default "
            "(true no-op — no NVTX calls are made). Also enabled by "
            "TOKENSPEED_NVTX=1.",
        )
        parser.add_argument(
            "--disable-weight-loader-prefetch-checkpoints",
            dest="weight_loader_prefetch_checkpoints",
            action="store_false",
            default=ServerArgs.weight_loader_prefetch_checkpoints,
            help=(
                "Disable prefetching safetensors checkpoint shards into the OS "
                "page cache. Prefetch is enabled by default: shards are read "
                "in parallel ranges a bounded window ahead of weight loading "
                "(min(40 GiB, 25%% of available host memory)), so weight copies "
                "hit the cache at streaming bandwidth instead of demand-faulting "
                "cold pages from shared filesystems."
            ),
        )
        parser.add_argument(
            "--weight-loader-prefetch-num-threads",
            type=int,
            default=ServerArgs.weight_loader_prefetch_num_threads,
            help="Maximum concurrent checkpoint range readers per rank.",
        )
        parser.add_argument(
            "--enable-memory-saver",
            action="store_true",
            help="Allow saving memory using release_memory_occupation and resume_memory_occupation",
        )
        parser.add_argument(
            "--allow-reload-forward",
            action="store_true",
            help="Development: allow the reload_forward control call (ts reload-forward), "
            "which drains the engine, re-executes edited model, layer and kernel modules "
            "in place, warms their kernels and recaptures the CUDA graphs. Nothing "
            "reloads until the call arrives.",
        )
        parser.add_argument(
            "--weight-memory-policy",
            choices=["cpu_backup", "discard"],
            default=None,
            help=(
                "Required with memory saver: back up weights to CPU, or discard "
                "them until a complete update. Frozen draft weights retain CPU backup."
            ),
        )
        parser.add_argument(
            "--acl-graph-memory-policy",
            choices=["discard", "cpu_backup"],
            default=ServerArgs.acl_graph_memory_policy,
            help="Ascend memory saver policy for the decode graph private pool. "
            "Discard temporaries on release (default), or back them up to CPU.",
        )
        parser.add_argument(
            "--disable-cudagraph-memory-reserve",
            action="store_true",
            help="Do not reserve the projected CUDA-graph pool memory, nor what startup "
            "keeps resident on CUDA, in the KV cache budget.",
        )
        parser.add_argument(
            "--tensor-parallel-size",
            "--tp",
            type=int,
            default=None,
            help="Sets tensor parallelism size uniformly (equivalent to --attn-tp-size). "
            "Cannot be used together with --attn-tp-size.",
        )
        parser.add_argument(
            "--enable-expert-parallel",
            action="store_true",
            help="Enable expert parallelism by automatically setting ep_size to world_size.",
        )

        # Specify different parallel strategies, different combinations correspond to different communication groups and weight partitioning, as well as different communication methods
        parser.add_argument(
            "--attn-tp-size",
            type=int,
            default=ServerArgs.attn_tp_size,
            help="Specify tp size for attn part",
        )
        parser.add_argument(
            "--kv-parallel-size",
            type=int,
            default=ServerArgs.kv_parallel_size,
            help="KV parallelism (KVP): shard full-history KV pages (MLA/DSA "
            "latent, DeepSeek V4 compressed KV) cyclically over a consecutive "
            "subgroup of attention TP, each rank storing one shard of every "
            "request's pages. Must divide --attn-tp-size. Aggregated and PD "
            "decode engines require equal --decode-context-parallel-size; "
            "the PD prefill role writes the shards and "
            "may split its query rows over them with "
            "--query-context-parallel-size. Works with the Host KVStore and the "
            "retraction snapshot pool; not with L3 storage "
            "(--kvstore-storage-backend).",
        )
        parser.add_argument(
            "--decode-context-parallel-size",
            type=int,
            default=ServerArgs.decode_context_parallel_size,
            help="Decode context parallelism (DCP) in aggregated or PD decode engines: every "
            "rank attends the KV pages it owns under --kv-parallel-size and the "
            "partials are merged across the KVP group by their log-sum-exp. "
            "Requires --disaggregation-mode null or decode and must equal "
            "--kv-parallel-size.",
        )
        parser.add_argument(
            "--attn-head-tp-size",
            type=int,
            default=ServerArgs.attn_head_tp_size,
            help="Shard the MLA head projections (q_b_proj, kv_b_proj, o_proj) "
            "by heads over this many contiguous ranks that hold different rows; "
            "the attention exchanges heads for tokens around core attention. "
            "Either attention-DP ranks of a decode engine (requires attention "
            "TP 1, attention DP and --disaggregation-mode decode; every rank "
            "keeps its own KV cache), or the query shards of a prefill engine "
            "(must equal --query-context-parallel-size; the extend rows run "
            "the absorbed sparse prefill through the exchange). Defaults to the "
            "ranks holding the same rows: the attention TP size, or 1 "
            "(head-replicated) under --query-context-parallel-size.",
        )
        parser.add_argument(
            "--head-tp-exchange-max-rows",
            type=int,
            default=ServerArgs.head_tp_exchange_max_rows,
            help="Rows per rank the head-TP Lamport exchanges are prepared for "
            "(the absorbed query, the latent attention output, and the TP-BI "
            "o_proj rows). The symmetric-memory scratch is allocated before "
            "graph capture; larger forwards fall back to the generic all-to-all. "
            "Only used with --attn-head-tp-size > 1.",
        )
        parser.add_argument(
            "--ple-table-layout",
            choices=["global_sharded", "attn_tp_sharded", "shared", "peer_sharded"],
            default=ServerArgs.ple_table_layout,
            help="PLE vocabulary layout: global_sharded splits across stage ranks; "
            "attn_tp_sharded splits within attention TP; shared maps one full host table "
            "per node; peer_sharded directly reads mapped host shards on one node.",
        )
        parser.add_argument(
            "--lm-head-tp-size",
            type=int,
            default=ServerArgs.lm_head_tp_size,
            help="Vocab-shard the LM head over this many contiguous ranks. "
            "Under attention DP the default 1 keeps the head replicated. "
            "A sharded head supports --dp-sampling when its TP group matches "
            "the attention TP group. "
            "Without attention DP it must equal the attention TP size.",
        )
        parser.add_argument(
            "--tp-batch-invariant",
            type=str,
            choices=["none", "attn", "attn+dense"],
            default=ServerArgs.tp_batch_invariant,
            help="Replace the reduce-scatter after a head-sharded o_proj "
            "(attn) and after a TP dense down_proj (attn+dense) with "
            "column-parallel GEMMs on hidden fed by an all-gather of the "
            "reduction dimension and followed by an all-to-all back to each "
            "rank's own rows. Every collective is then a permutation, so the "
            "bits match a TP1 full-K GEMM. attn needs --attn-head-tp-size > 1; "
            "attn+dense also needs --dense-tp-size > 1; both need unquantized "
            "o_proj / down_proj weights.",
        )
        parser.add_argument(
            "--disable-deepseek-v41-token-blacklist",
            action="store_true",
            default=ServerArgs.disable_deepseek_v41_token_blacklist,
            help="Allow DeepSeek V4.1 to generate BOS, PAD, and image "
            "control/placeholder token IDs 0, 2, and 129262..129264. "
            "They are masked by default.",
        )
        parser.add_argument(
            "--deepseek-v41-attention-query-swa-min-tokens",
            type=int,
            default=ServerArgs.deepseek_v41_attention_query_swa_min_tokens,
            help="Additional minimum query rows per request for SWA-only V4.1 "
            "attention QCP head exchange (default: 4096). The larger of this and "
            "--deepseek-v41-attention-query-min-tokens applies. Tune for the "
            "deployment; this is not a hardware auto-tuner.",
        )
        parser.add_argument(
            "--deepseek-v41-attention-query-min-tokens",
            type=int,
            default=ServerArgs.deepseek_v41_attention_query_min_tokens,
            help="Minimum query rows per request in the current prefill window "
            "for V4.1 attention QCP head exchange (default: 1024). Also requires "
            "at least one query per rank. This threshold does not enable "
            "exchange or auto-tune for the GPU/interconnect.",
        )
        parser.add_argument(
            "--deepseek-v41-attention-query-parallel-size",
            type=int,
            default=ServerArgs.deepseek_v41_attention_query_parallel_size,
            help="Enable DeepSeek V4.1 prefill attention QCP via query/head exchange "
            "over attention TP. Set 1 to disable (default), or attention TP "
            "size to enable for eligible long requests with 64 total heads. "
            "KV storage and model projections remain unchanged.",
        )
        parser.add_argument(
            "--deepseek-v41-indexer-query-parallel-size",
            type=int,
            default=ServerArgs.deepseek_v41_indexer_query_parallel_size,
            help="Enable DeepSeek V4.1 long-prefill encoder indexer QCP for query "
            "projections and scoring over attention TP. Set 1 to disable "
            "(default), or the attention TP size to enable. KV remains "
            "replicated; this does not enable the generic QCP execution path.",
        )
        parser.add_argument(
            "--query-context-parallel-size",
            type=int,
            default=ServerArgs.query_context_parallel_size,
            help="Query context parallelism (QCP) on the PD prefill role: shard "
            "every extend forward's query rows over the attention TP group, rank "
            "r computing a contiguous slice of the chunk's rows against the "
            "gathered KV history of its requests. Requires --disaggregation-mode "
            "prefill, must equal --attn-tp-size and keeps the prefill eager. "
            "--kv-parallel-size must be 1 or equal to it. GPU DSA attention "
            "needs it equal to --kv-parallel-size and a bf16 KV cache; its "
            "attention weights are head-replicated unless --attn-head-tp-size "
            "equals it, which shards them over the shard group. DeepSeek V4.1 "
            "keeps its attention weights head-replicated; this model-wide layout "
            "is separate from its operator-level "
            "--deepseek-v41-*-query-parallel-size options.",
        )
        parser.add_argument(
            "--dense-tp-size",
            type=int,
            default=ServerArgs.dense_tp_size,
            help="Specify tp size for dense part. Defaults to the attention "
            "TP width: the full world without DP attention, one replica with "
            "it.",
        )
        parser.add_argument(
            "--moe-weight-sharing-size",
            type=int,
            default=ServerArgs.moe_weight_sharing_size,
            help="Share immutable expert weights across this many workers (DWDP). "
            "Omission keeps resident weights. Local DWDP prefill uses TP1/EP1. "
            "On CUDA, expert-only sharing supports eager execution or breakable "
            "prefill graphs. On Ascend, supported adapters can combine DWDP "
            "prefill and EP decode with "
            "--disaggregation-mode null, MoE TP1, and --ep-size equal to the "
            "sharing size.",
        )
        parser.add_argument(
            "--dense-weight-sharing-size",
            type=int,
            default=ServerArgs.dense_weight_sharing_size,
            help="Share processed dense weights across the expert DWDP group. "
            "Requires the same --moe-weight-sharing-size and eager prefill; "
            "omission keeps dense weights resident.",
        )
        parser.add_argument(
            "--moe-tp-size",
            type=int,
            default=ServerArgs.moe_tp_size,
            help="Specify tp size for MoE part, default equals nprocs-per-node, if non dp_attn && combine_dense mode, this parameter will be overridden by attn_tp_size",
        )
        parser.add_argument(
            "--nprocs-per-node",
            type=int,
            default=ServerArgs.nprocs_per_node,
            help="Number of processes to start per node",
        )
        parser.add_argument(
            "--world-size",
            type=int,
            default=ServerArgs.world_size,
            help="Total number of processes across all nodes.",
        )
        parser.add_argument(
            "--emulate-rank-zero",
            action="store_true",
            help="Run only global rank 0 of the configured parallel layout, "
            "on one GPU. Collectives become local stand-ins that keep the "
            "real shapes but not the values, so kernels, weight shards and "
            "cache sizing match rank 0 of the full deployment while outputs "
            "are meaningless. AMD GPUs only; requires one node and no "
            "pipeline, context or attention data parallelism.",
        )
        parser.add_argument(
            "--force-deterministic-rsag",
            action="store_true",
            help="NCCL and the rank-ordered fold only: no symmetric-memory "
            "path -- neither the Triton multicast all-gather/reduce-scatter, "
            "nor the trtllm and Triton all-reduce tiers, nor the distributed "
            "argmax. With --batch-invariant-collectives every reduction takes "
            "the fold; without it, NCCL. Not folded in by --numerics "
            "rl-bitwise, whose gathers keep the multicast kernels.",
        )
        parser.add_argument(
            "--batch-invariant-collectives",
            action="store_true",
            help="One association order per reduction, independent of the "
            "batch: every reduction is a fixed-rank-order fp32 fold, on the "
            "trtllm workspace kernels where one is armed, otherwise as data "
            "movement plus the fold, which for an all-reduce costs "
            "world_size times the traffic. NCCL sums are run-stable but chunk "
            "by message size, and the NVLS in-switch reduction's order moves "
            "with a row's offset in the buffer, so neither is "
            "batch-invariant. Gathers keep the multicast kernels. Turns off "
            "the fused all-reduce+norm. Folded in by --numerics rl-bitwise.",
        )
        parser.add_argument(
            "--owned-attention-output",
            type=str,
            default=ServerArgs.owned_attention_output,
            choices=list(OWNED_ATTENTION_OUTPUTS),
            help="Muse Spark: how owned-row prefill (extend) forwards return "
            "attention outputs to the token owners. all-to-all sends each owner "
            "its rows of every rank's heads and projects them through the whole "
            "output projection, gathered on every rank after loading: 128 MiB "
            "(8192 x 8192 BF16) a layer, about 7.75 GiB a rank over 62 layers, "
            "taken from the KV pool. A numerics change. Refused where Iris owned "
            "rows do not run.",
        )
        parser.add_argument(
            "--prefill-collective-payload",
            type=str,
            default=ServerArgs.prefill_collective_payload,
            choices=list(PREFILL_COLLECTIVE_PAYLOADS),
            help="Muse Spark: the payload encoding of the owned-row prefill "
            "collectives in extend forwards. int8-block16 sends INT8 codes with "
            "an FP32 scale per 16 elements (a numerics change); decode stays "
            "BF16, and so do the heads of --owned-attention-output all-to-all.",
        )
        parser.add_argument(
            "--dense-fp8-small-m",
            type=str,
            default=ServerArgs.dense_fp8_small_m,
            choices=["none", "qkv"],
            help="Muse Spark on gfx950: run decode and verify forwards' QKV "
            "projection at 33-128 rows as an FP8 GEMM (qkv); prompt K / V "
            "stays BF16. Startup refuses what it cannot serve. A numerics "
            "change, refused under --numerics rl-bitwise and "
            "--batch-invariant-collectives. none keeps BF16.",
        )
        parser.add_argument(
            "--numerics",
            type=str,
            choices=list(NUMERICS_ENVELOPES),
            default=ServerArgs.numerics,
            help="Numerics envelope. rl-bitwise folds the determinism "
            "switches (batch-invariant collectives, no autotune/TF32/PDL, no "
            "fused all-reduce, the batch-invariant MoE leaves, per-request "
            "sampling, batch-invariant DFLASH draft forward) so outputs and "
            "logprobs are bitwise identical across "
            "runs and batch compositions within one deployment, and the "
            "trainer-operation-order switches (docs/design/numerics.md, "
            "alignment.trainer) so a teacher-forced pass reproduces the RL "
            "trainer's logprobs; a model serves it only once its profile "
            "declares it verified. Plugins may register additional envelopes.",
        )
        parser.add_argument(
            "--yarn-ramp-mask-device",
            type=str,
            choices=list(YARN_RAMP_MASK_DEVICES),
            default=ServerArgs.yarn_ramp_mask_device,
            help="Device that computes the deepseek_yarn linear ramp mask. "
            "Defaults to cuda, independently of --yarn-frequency-device. "
            "Folded to cpu by --numerics rl-bitwise.",
        )
        parser.add_argument(
            "--yarn-frequency-device",
            type=str,
            choices=list(YARN_FREQUENCY_DEVICES),
            default=ServerArgs.yarn_frequency_device,
            help="Device that computes deepseek_yarn powers, divisions and "
            "interpolation. Defaults to cuda, independently of --yarn-ramp-mask-device. "
            "Folded to cuda by --numerics rl-bitwise, overriding explicit cpu. "
            "Use cuda with --yarn-ramp-mask-device cpu for CUDA frequencies "
            "with a CPU-built ramp. CPU and CUDA arithmetic can round differently.",
        )
        parser.add_argument(
            "--mla-lora-scale",
            type=str,
            choices=list(MLA_LORA_SCALES),
            default=ServerArgs.mla_lora_scale,
            help="Where LongCat-style MLA applies its sqrt(hidden / lora_rank) "
            "norm scales. 'folded': into the q_a_layernorm / kv_a_layernorm "
            "weights after loading. 'runtime': as separate bf16 multiplies "
            "after q_b_proj and after kv_a_layernorm, as the trainer does; the "
            "norm weights are never rewritten and the DSA indexer reads the "
            "unscaled q_lora. Folded to runtime by --numerics rl-bitwise.",
        )
        parser.add_argument(
            "--layer-boundary-norm",
            type=str,
            choices=list(LAYER_BOUNDARY_NORMS),
            default=ServerArgs.layer_boundary_norm,
            help="The norm at each physical layer boundary (a layer's first "
            "norm and the final norm). 'fused': the fused add+norm kernel, "
            "whose residual sum stays fp32 into the norm. 'unfused': "
            "hidden + residual is materialized in bf16 first, then a "
            "standalone RMSNorm, as the trainer does; all-reduce+norm fusion "
            "is vetoed with it. Folded to unfused by --numerics rl-bitwise.",
        )
        parser.add_argument(
            "--router-topk",
            type=str,
            choices=list(ROUTER_TOPKS),
            default=ServerArgs.router_topk,
            help="Correction-bias MoE routing (LongCat). 'fused': the fused "
            "CUDA softmax+bias+top-k kernel. 'torch': fp32 torch.softmax, "
            "torch.topk(probs + bias, sorted=True) in PyTorch tie order, "
            "weights = unbiased probs x routed_scaling_factor, zero experts "
            "become id -1 and keep their weight, as the trainer does. Folded "
            "to torch by --numerics rl-bitwise.",
        )
        parser.add_argument(
            "--logprob-order",
            type=str,
            choices=list(LOGPROB_ORDERS),
            default=ServerArgs.logprob_order,
            help="Order of the selected-token log-softmax behind every "
            "returned logprob. 'torch': torch.log_softmax. 'blockwise': the "
            "fixed-width blockwise reduction (row max, shift, "
            "sum(exp) over fixed 32768-wide vocab blocks folded in block "
            "order), returning -(log(sum_exp) - target). 'blockwise-direct': "
            "the same reduction, returning target - log(sum_exp). "
            "Suffix either with -16384 to select 16384-wide blocks, "
            "independently of serving TP. "
            "Requests asking for "
            "temperature- or top-p-normalised logprobs are refused. Changes "
            "logprobs only, never the sampled tokens. Folded to blockwise by "
            "--numerics rl-bitwise, overriding an explicit torch; an explicit "
            "blockwise form and block width are preserved.",
        )
        parser.add_argument(
            "--moe-combine-order",
            type=str,
            choices=list(MOE_COMBINE_ORDERS),
            default=ServerArgs.moe_combine_order,
            help="How a token's routed-expert contributions meet across the "
            "MoE TP-EP group. 'rank': the MoE kernel returns this rank's "
            "partial and the host sums the partials (all-reduce or "
            "reduce-scatter), adding the identity zero-expert residual once "
            "around it. 'slot': the MoE kernel folds the token's top-k slots "
            "in fp32 slot order across the EP group itself, zero-expert "
            "residual included, as the trainer's grouped MLP does, and the "
            "host reduces nothing; needs MoE TP 1 and a kernel declaring the "
            "combine_order trait with slot (a registered batch-invariant leaf), "
            "and vetoes all-reduce+norm fusion. Folded to slot by --numerics "
            "rl-bitwise.",
        )
        parser.add_argument(
            "--dsa-slot-order",
            type=str,
            choices=list(DSA_SLOT_ORDERS),
            default=ServerArgs.dsa_slot_order,
            help="The order the sparse (DSA) attention cores reduce a token's "
            "selected KV slots in. 'selection': as the top-k leaf emitted "
            "them (every core). 'sorted': ascending token position, so the "
            "reduction is batch-invariant whenever the selected set is; "
            "served only by cores declaring the slot_order trait (the "
            "registered batch-invariant leaves). Folded to selection by --numerics "
            "rl-bitwise.",
        )
        parser.add_argument(
            "--dsa-index-k-format",
            type=str,
            choices=["fp8_scaled", "mxfp4"],
            default=ServerArgs.dsa_index_k_format,
            help="Storage of Kimi-K3.1's DSA indexer key cache; other models "
            "refuse the flag. 'fp8_scaled' (the default): FP8 keys with one "
            "fp32 scale per 128 elements, 132 bytes per token per layer. "
            "'mxfp4': E2M1 keys with one UE8M0 scale per 32 elements, 68 "
            "bytes, scored against MXFP4 queries on gfx950 and sm100-sm103; "
            "refused under bitwise numerics.",
        )
        parser.add_argument(
            "--enable-prefill-throwaway",
            action="store_true",
            help="Enable Kimi-K3.1-Pro throwaway top-k for prefill batches where "
            "any query sees at least 65,536 keys on NVIDIA SM100/103. Disabled by "
            "default. In disaggregated serving, set only on the prefill worker.",
        )
        parser.add_argument(
            "--indexer-logits-dtype",
            choices=["float32", "bfloat16"],
            default=ServerArgs.indexer_logits_dtype,
            help="DSA indexer score precision. 'float32' preserves FP32 head "
            "reduction and logits. 'bfloat16' uses BF16 head reduction and "
            "logits with supported DeepGEMM FP8/MXFP4 index-K kernels.",
        )
        parser.add_argument(
            "--disable-sampling-tp-sync",
            action="store_true",
            help="Skip broadcasting sampler outputs across the attention TP "
            "group. Only safe when the sampling kernels are deterministic.",
        )
        parser.add_argument(
            "--low-latency-max-num-tokens-per-gpu",
            type=int,
            default=ServerArgs.low_latency_max_num_tokens_per_gpu,
            help="DeepEP low-latency send capacity per rank. Defaults to 256; "
            "set explicitly to cover the largest batch sent through low latency.",
        )

        parser.add_argument(
            "--mla-chunk-multiplier",
            type=int,
            default=ServerArgs.mla_chunk_multiplier,
            help=(
                "Per-iter MLA chunked-prefill chunk capacity multiplier; "
                "the actual capacity is chunked_prefill_size * mla_chunk_multiplier."
            ),
        )

        # Multimodal
        mm_attention_backend_choices = [
            "fa3",
            "fa4",
            "triton_attn",
            "flashinfer_cudnn",
        ]
        parser.add_argument(
            "--mm-attention-backend",
            type=str,
            choices=mm_attention_backend_choices,
            default=ServerArgs.mm_attention_backend,
            help="Set multimodal attention backend.",
        )
        parser.add_argument(
            "--mm-encoder-tp-mode",
            type=str,
            choices=["weights", "data"],
            default=ServerArgs.mm_encoder_tp_mode,
            help=(
                "Multimodal encoder parallelism within each attention TP "
                "group. 'weights' shards encoder weights with TP (default); "
                "'data' replicates encoder weights and distributes whole "
                "multimodal items across the TP ranks."
            ),
        )
        # Disaggregation
        parser.add_argument(
            "--enable-external-encoder",
            action="store_true",
            help="Receive external encoder embeddings in aggregated or prefill serving.",
        )
        parser.add_argument(
            "--disaggregation-mode",
            type=str,
            default="null",
            choices=["null", "prefill", "decode", "encode"],
            help='Used for PD/EPD disaggregation. "prefill" for prefill-only server, "decode" for decode-only server, and "encode" for a vision-tower-only server that ships image embeddings to a prefill server. If not specified, it is not disaggregated',
        )
        parser.add_argument(
            "--disaggregation-retirement-timeout",
            type=float,
            default=ServerArgs.disaggregation_retirement_timeout,
            help="Seconds Decode waits for CancelAck after the first cancellation send "
            "attempt (default: 60). If acknowledgments are missing at expiry, Decode "
            "releases that request's pages; late remote writes may corrupt reused pages.",
        )
        parser.add_argument(
            "--epd-admission-max-waiting",
            type=int,
            help="Enable embedding-gated admission for an external encoder pool using early PD. "
            "Maximum waiting requests per replica. Configure on both P and D.",
        )
        parser.add_argument(
            "--epd-embedding-budget-mib",
            type=int,
            help="Per-prefill-rank MiB available for outstanding embedding tensors, "
            "in addition to the fixed receive pool.",
        )
        parser.add_argument(
            "--disaggregation-decode-allocation-policy",
            type=str,
            choices=["early", "deferred"],
            default=ServerArgs.disaggregation_decode_allocation_policy,
            help="Prefill servers only: what a request's Decode allocation "
            "gates. 'early' (the default) starts the prefill once every Decode "
            "rank has allocated the destination; it is deprecated and will be "
            "removed once 'deferred' supports the layouts that still need it. "
            "'deferred' (experimental) starts the prefill without waiting for "
            "the allocation, which the Decode server makes once the prefill "
            "server holds every page of the prompt, and holds only its KV "
            "transfer until then. deferred requires attention TP 1, "
            "--kv-parallel-size 1, --pipeline-parallel-size 1, no "
            "--enable-external-encoder, --disaggregation-layerwise-interval 0 "
            "and a model without multimodal input (or --language-model-only). "
            "Refused with any other --disaggregation-mode; see "
            "docs/configuration/server.md.",
        )
        parser.add_argument(
            "--comm-fusion-max-num-tokens",
            type=int,
            default=ServerArgs.comm_fusion_max_num_tokens,
            help=(
                "Maximum tokens for the communication fusion workspace. "
                "A value of 0 also disables the staged Iris prefill reduction."
            ),
        )
        parser.add_argument(
            "--allreduce-quantization",
            type=str,
            choices=list(ALLREDUCE_QUANTIZATIONS),
            default=ServerArgs.allreduce_quantization,
            help="Payload format of fused tensor-parallel all-reduce + residual "
            "+ RMSNorm launches with more rows than --comm-fusion-max-num-tokens "
            "(prefill chunks): 'int8' or 'fp8' (E4M3) codes with an FP32 scale "
            "per 32 elements, in both halves of a two-shot exchange, about 1.1 "
            "instead of 2 bytes per element on the fabric. Changes numerics "
            "(the reduced rows carry two quantization errors; int8 is the more "
            "accurate) but keeps every rank's residual stream identical. "
            "'none' (default) keeps those rows on the exact, unfused "
            "reduction. AMD gfx950, TP4/TP8, with --enable-allreduce-fusion; "
            "not with EAGLE3/EAGLE4 drafts.",
        )
        parser.add_argument(
            "--enable-allreduce-fusion",
            action="store_true",
            help="Enable allreduce fusion for improved decode performance. Auto-enabled on supported single-node TP configurations, and for Beam on any number of nodes (its boundaries fuse where an MNNVL workspace serves them).",
        )
        parser.add_argument(
            "--disaggregation-bootstrap-port",
            type=int,
            default=ServerArgs.disaggregation_bootstrap_port,
            help="Bootstrap server port on the prefill server. Default is 8998.",
        )
        parser.add_argument(
            "--disaggregation-transfer-backend",
            type=str,
            default=ServerArgs.disaggregation_transfer_backend,
            choices=["mooncake"],
            help="The backend for disaggregation transfer. Default is mooncake.",
        )
        parser.add_argument(
            "--disaggregation-ib-device",
            type=str,
            default=ServerArgs.disaggregation_ib_device,
            help="The InfiniBand devices for disaggregation transfer, accepts single device (e.g., --disaggregation-ib-device mlx5_0) "
            "or multiple comma-separated devices (e.g., --disaggregation-ib-device mlx5_0,mlx5_1). "
            "Default is None, which triggers automatic device detection when mooncake backend is enabled.",
        )
        parser.add_argument(
            "--disaggregation-layerwise-interval",
            type=int,
            default=ServerArgs.disaggregation_layerwise_interval,
            help="The interval of layerwise transfer for disaggregation. Default is 1.",
        )
        parser.add_argument(
            "--enable-layerwise-prefill-graph",
            action="store_true",
            help="On a PD prefill role with layerwise KV transfer "
            "(--disaggregation-layerwise-interval > 0), also replay the prefill "
            "CUDA graphs of a DSA model that keeps every attention cache write "
            "at the graphs' eager breaks (Kimi-K3.1, GLM-DSA). Only the ordinary "
            "graphs are captured, since the transfer's step counter keeps inline "
            "attention out of every replay. Refused on other roles.",
        )

        parser.add_argument(
            "--weight-version",
            type=str,
            default=ServerArgs.weight_version,
            help="Initial model-weight version: the L3 cache's namespace, which a "
            "flushed weight update naming a new version replaces. For sharded peer "
            "sharing with a draft, explicitly version the target and draft as one pair; "
            "change the version whenever either checkpoint changes.",
        )
        parser.add_argument(
            "--model-update-config",
            type=str,
            default=ServerArgs.model_update_config,
            help="JSON object handed to the Model Updater SDK for the "
            "UpdateWeightsFromMooncake control operation. Requires "
            "--model-update-sdk-module, "
            "--model-update-engine-type and --model-update-draft-weights.",
        )
        parser.add_argument(
            "--model-update-sdk-module",
            type=str,
            default=ServerArgs.model_update_sdk_module,
            help="Import path of the Model Updater SDK module (imported lazily "
            "on the first Mooncake weight update).",
        )
        parser.add_argument(
            "--model-update-engine-type",
            type=str,
            default=ServerArgs.model_update_engine_type,
            help="Model Updater SDK EngineType member name for this engine "
            "(resolved as EngineType[value.upper()]).",
        )
        parser.add_argument(
            "--model-update-draft-weights",
            type=str,
            choices=["retain", "refresh"],
            default=ServerArgs.model_update_draft_weights,
            help="Whether a Mooncake weight update also streams the "
            "speculative draft model's weights: 'retain' updates the target "
            "only, 'refresh' updates target and draft. For Ascend disk weight "
            "discard with a draft model, pass 'retain' explicitly.",
        )

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace):
        from tokenspeed.runtime.plugins.server_args import collect_extra_server_args

        args.extra_server_args = collect_extra_server_args(args)
        args.ep_size = args.expert_parallel_size

        # Resolve model (positional model arg vs --model)
        positional_model = getattr(args, "model_path", None)
        if positional_model is not None and args.model is not None:
            raise ValueError(
                "Cannot specify model both as a positional argument and --model. "
                "Use one or the other."
            )
        if positional_model is not None:
            args.model = positional_model
        if args.model is None:
            raise ValueError(
                "Model is required. Provide it as a positional argument "
                "(e.g., `tokenspeed serve <model>`) or via --model/--model-path."
            )

        # --tensor-parallel-size → --attn-tp-size
        tensor_parallel_size = getattr(args, "tensor_parallel_size", None)
        if tensor_parallel_size is not None:
            if args.attn_tp_size is not None:
                raise ValueError(
                    "Cannot specify both --tensor-parallel-size and --attn-tp-size. "
                    "--tensor-parallel-size is an alias for --attn-tp-size."
                )
            args.attn_tp_size = tensor_parallel_size

        # Only pass fields that argparse actually produced. Falling back to
        # ``None`` for missing attrs would silently clobber dataclass defaults
        # for non-CLI-exposed fields.
        attrs = [attr.name for attr in dataclasses.fields(cls)]
        return cls(
            **{attr: getattr(args, attr) for attr in attrs if hasattr(args, attr)}
        )

    def url(self):
        if is_valid_ipv6_address(self.host):
            return f"http://[{self.host}]:{self.port}"
        return f"http://{self.host}:{self.port}"

    def zmq_handshake_endpoint(self) -> str:
        """The frontend handshake endpoint the engine ranks dial, composed from
        ``--data-parallel-address``/``--data-parallel-rpc-port`` (an IPv6
        address bracketed)."""
        address = join_host_port(
            self.data_parallel_address, self.data_parallel_rpc_port
        )
        return f"tcp://{address}"


def prepare_server_args(argv: list[str]) -> ServerArgs:
    """
    Prepare the server arguments from the command line arguments.

    Args:
        args: The command line arguments. Typically, it should be `sys.argv[1:]`.

    Returns:
        The server arguments.
    """
    parser = argparse.ArgumentParser(allow_abbrev=False)
    ServerArgs.add_cli_args(parser)
    raw_args = parser.parse_args(argv)
    server_args = ServerArgs.from_cli_args(raw_args)
    return server_args


ZMQ_TCP_PORT_DELTA = 233


@dataclasses.dataclass
class PortArgs:
    # Reserved in the port cluster; no process binds it.
    tokenizer_ipc_name: str
    # Reserved in the port cluster; no process binds it.
    scheduler_input_ipc_name: str

    # The port for nccl initialization (torch.dist)
    nccl_port: int

    # The resolved rendezvous address after moving past busy local ports.
    dist_init_addr: str

    # Reserved in the port cluster; no process binds it.
    rpc_ipc_name: str

    # The ipc filename for Scheduler to send metrics
    metrics_ipc_name: str

    # The ipc filename for Tokenizer and worker tokenizer
    tokenizer_worker_ipc_name: str | None

    # Plain producer settings; live output resources remain in their owner process.
    metrics_producer_configs: dict[str, dict[str, object]] = dataclasses.field(
        default_factory=dict, repr=False
    )

    @staticmethod
    def init_new(server_args: ServerArgs, dp_rank: int | None = None) -> "PortArgs":
        port = server_args.port + random.randint(100, 1000)
        while True:
            if is_port_available(port):
                break
            if port < 60000:
                port += 42
            else:
                port -= 43

        # DP attention. Use TCP + port to handle both single-node and multi-node.
        if server_args.mapping.nnodes == 1 and server_args.dist_init_addr is None:
            # Only use default port fallback when dp_size == 1
            # For dp_size > 1, we need explicit dist_init_addr to avoid port conflicts
            if server_args.mapping.has_attn_dp:
                raise ValueError(
                    f"When dp_size > 1 (dp_size={server_args.mapping.attn.dp_size}), you must provide --dist-init-addr. "
                    f"Example: --dist-init-addr 127.0.0.1:4000"
                )
            dist_init_addr = ("127.0.0.1", server_args.port + ZMQ_TCP_PORT_DELTA)
        elif server_args.dist_init_addr is None:
            raise ValueError(
                f"--dist-init-addr is required for nnodes={server_args.mapping.nnodes} "
                "and could not be derived from the launcher environment. "
                "Example: --dist-init-addr <head-node-ip>:20000"
            )
        else:
            try:
                dist_init_addr = split_host_port(server_args.dist_init_addr)
            except ValueError:
                raise ValueError(
                    "please provide --dist-init-addr as host:port (or [ipv6]:port) "
                    "of head node"
                ) from None

        dist_init_host, dist_init_port = dist_init_addr
        dist_init_port = int(dist_init_port)

        # Scan forward until we find a port cluster where all derived ports are
        # free. This handles the case where a previous engine instance left
        # ports in TIME_WAIT or its child processes haven't fully terminated
        # yet. Note: the port at offset +1 (formerly detokenizer_port) is
        # intentionally skipped so the rest of the port layout stays stable for
        # any external tooling that indexed off the historical port cluster.
        #
        # The whole cluster is bound on node 0 alone, so scanning is only
        # meaningful there: is_port_available binds the local wildcard, and a
        # follower moving its own base would simply address ports the head
        # never bound. Multi-node therefore takes the cluster as derived and
        # reports a conflict instead of relocating it.
        while True:
            port_base = dist_init_port + 1
            rpc_port = port_base + 2
            metrics_ipc_port = port_base + 3
            if dp_rank is None:
                scheduler_input_port = port_base + 4
            else:
                scheduler_input_port = port_base + 2 + 1 + dp_rank
            rpc_ipc_port = scheduler_input_port + 1
            cluster = [
                dist_init_port,
                port_base,
                rpc_port,
                metrics_ipc_port,
                scheduler_input_port,
                rpc_ipc_port,
            ]
            if server_args.mapping.nnodes > 1:
                if server_args.node_rank == 0:
                    busy = [p for p in cluster if not is_port_available(p)]
                    if busy:
                        raise ValueError(
                            f"control-plane ports {busy} are already in use on the "
                            "head node. Every node derives this cluster from "
                            "--dist-init-addr, so it cannot be moved on one node "
                            "alone; restart with a different --dist-init-addr port."
                        )
                break
            if all(is_port_available(p) for p in cluster):
                break
            dist_init_port += 10

        return PortArgs(
            tokenizer_ipc_name=f"tcp://{join_host_port(dist_init_host, port_base)}",
            scheduler_input_ipc_name=f"tcp://{join_host_port(dist_init_host, scheduler_input_port)}",
            nccl_port=port,
            dist_init_addr=join_host_port(dist_init_host, dist_init_port),
            rpc_ipc_name=f"tcp://{join_host_port(dist_init_host, rpc_port)}",
            metrics_ipc_name=f"tcp://{join_host_port(dist_init_host, metrics_ipc_port)}",
            tokenizer_worker_ipc_name=None,
        )
