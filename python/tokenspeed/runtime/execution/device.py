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

"""The control plane's entire handle on the GPU.

``ModelExecutor`` owns the device: the execution stream, the runtime states,
the input buffers, the CUDA graphs, the attention backends and their forward
metadata. All of it must be touched by one thread — the forward thread — or
two threads race on one stream and a control-plane write lands in the middle
of a forward's own writes. Neither failure crashes; both surface much later
as a wrong token.

So the event loop does not hold a ``ModelExecutor``. It holds one of these,
and the operations below are the complete list of what it can do to the GPU.
(The PD transfer peer is the one object it also holds directly, for the
control-plane half of the transport — bootstrap, event polling; its
execution half is reached only through this handle.)
The host's forward thread (``engine/rust_host.py``) runs them, one at a time
in the order the control plane queued them. The control thread itself calls
only the completion query ``poll_cache_results``, which reads what landed
and touches no stream. There is no accessor here for the executor, a
backend, a buffer, or a stream. The rule "the control plane issues no CUDA
work, and what it hands over it does not touch again" therefore does not
need to be remembered or asserted — the loop cannot reach anything it could
violate it with. What it cannot see, it cannot change.

``build_device_side`` is why that holds at construction too. The model
runners, the attention backends and the KV pools are locals of that function
and the loop never names them, so it cannot keep one by accident. Startup
itself runs on the building thread, before the forward thread starts, which
is why weight loading, autotuning and CUDA graph capture can touch the
device directly in there.

What comes back is one ``DeviceBuild``, split by how long the caller may
hold each piece:

- ``DeviceSpecs`` — plain values the control plane plans with (cache
  geometry, speculation widths, capability flags). No device object, safe to
  keep forever, and reading one never goes through the handle.
- ``transfer`` — the PD transfer peer's CONTROL face (bootstrap
  register/abort, event polling), or None outside PD. Built here too: its
  execution face lives inside the handle, and everything its construction
  needs is ``server_args`` or an object this builder already owns.
- ``encoder_model_facts`` — a startup-only callable for the EPD receive,
  resolved past its gate because a text-only model has no vision tower.
- ``host_cache`` — startup-only Host storage and immutable payload facts,
  consumed by Host-only storage construction outside the device builder.
- ``shared_l2_client_config`` — the rank's client config for the shared L2
  pool (``--shared-l2-config``), or None without a pool. The rank's client of the
  pool's owner runs in the engine host.
- ``DeviceHandle`` — the running handle, and the only piece the loop stores.

Startup steps that need a real device object (the layerwise step counter,
the peer's KV description) happen INSIDE the builder, so no such object ever
comes back out. A new device interaction belongs in here if it runs once at
startup, and on ``DeviceHandle`` only if the running loop genuinely needs it
— the second widens what the loop can do to the GPU mid-flight.

One thread, one ordering: NCCL collectives on a shared communicator are
issued in the same order on every rank because every rank's forward thread
runs the same operation sequence (the redundant schedulers plan
identically), and a stage's launch-queue backpressure or a blocking stage
recv stalls only the forward thread. Depth 0/1/pp_size only changes how
long a launched forward may stay uncommitted, not where work runs. A
drafter may leave its round pending after a forward and finish it inside
the next one (``BaseDrafter.finish_round``); every other operation here
finishes it first (``settle``).

The capture contract
--------------------

The two planes exchange information ONLY through the two channels below.

1. Outbound is a queued operation's arguments, and only those: plain values
   (lists, bytes, the scheduler's plan moved into a Python object), from
   which the data plane builds what a forward reads (``PlannedForward``).
   Passing something by parking it on a shared object — a field on the
   executor, on an attention backend, on a request's state — is not a
   channel; it is a race waiting for a deep enough queue.

2. Launched means frozen. What a launched forward reads is not edited while
   it may still run: no attribute rebinding, no in-place edit, no releasing
   a resource it holds. Build plain values or a snapshot, and release a
   request's resources through the queue, which runs the release behind the
   forwards that read them.

3. Inbound is the launched forward's result, and only that: its host copies
   land behind its copy event, which the commit waits on before it reads
   them (``HostDataPlane.complete``). Nothing else crosses back.

4. Device-side state is not reachable from the control plane at all. The
   execution stream, ``runtime_states``, ``input_buffers``, and every
   attention backend's forward metadata live behind ``DeviceHandle``, which
   hands back no device object at all. Rules 1 and 2 are enforced by that
   shape rather than by anyone remembering them: what the loop cannot see,
   it cannot pass implicitly or mutate afterwards.

5. Three registered exceptions — and new ones belong in this list, not in a
   comment at the call site:

   - Grammar matchers. ``GrammarStepInputs.grammars`` holds handles to the
     control plane's live matchers (``HostGrammar``), and ownership is split
     by path. Under capturable grammar the side-stream host node advances
     them and the commit path deliberately does not; under eager grammar the
     data plane reads them during the fill and the commit path advances
     them, so the control plane commits its in-flight forwards before
     dispatching a grammar batch. Copying a matcher per round is not free,
     which is why this stays an exception rather than becoming rule 2.

   - Multimodal items. The gather's snapshot is shallow on purpose: the
     ``MultimodalDataItem`` objects stay shared, and the data plane WRITES
     through them mid-forward — the embedder fills ``item.encoded`` and
     drops the raw ``feature``/``feature_shm`` it no longer needs, and EPD
     publishes ``encoded`` into them. The discipline is ordering, not
     freezing: the forward thread makes every such write and runs the
     release of the shared SHM handles, behind any forward still reading
     them. What the shallow copy does freeze is the OUTER struct —
     ``mrope_positions`` and its siblings, which the next gather rebinds.

   - Shared L2 proxy pages. With a shared L2 pool the control thread hands
     the host's pool client the pool page behind each proxy Host block an
     answer created (``map_proxy_blocks``), and the forward thread's
     hand-over of a plan's load-backs reads that map
     (``SharedL2LoadExecutor.submit_load_backs``, through the host's shared
     L2 handle, ``SharedL2Handle.submit_load``). The discipline is ordering:
     the map is
     written right before the plan that may load from those blocks is
     queued, and the scheduler holds a proxy block a planned
     load reads until the load is acknowledged, so no later answer remaps it
     first.
"""

from __future__ import annotations

import contextlib
import enum
import json
import os
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch
from tokenspeed_engine.scheduler import Cache
from tokenspeed_kernel.ops.kvcache import copy_byte_ranges, zero_byte_ranges
from tokenspeed_kernel.platform import current_platform
from torch.utils._python_dispatch import TorchDispatchMode

from tokenspeed.runtime.cache.disk import host_block_alignment
from tokenspeed.runtime.cache.l2.sizing import (
    NO_POOL,
    RetractionPoolRequest,
    tail_lcm_blocks_per_request,
)
from tokenspeed.runtime.cache.transfer.lanes import CompletionQueue
from tokenspeed.runtime.cache.transfer.observations import (
    cache_observation_capacity_from_env,
)
from tokenspeed.runtime.cache.transfer.ops import RestoreOp
from tokenspeed.runtime.distributed.comm_backend.registry import (
    CommLifecycleOwner,
    comm_lifecycle_owners,
    unregister_comm_lifecycle_owner,
)
from tokenspeed.runtime.distributed.cuda_stack import (
    restore_cuda_stack,
    trim_cuda_stack,
)
from tokenspeed.runtime.distributed.nccl_suspend import (
    resume_nccl_communicators,
    suspend_nccl_communicators,
)
from tokenspeed.runtime.engine.scheduler_utils import is_device_cache_op
from tokenspeed.runtime.epd.recv_pool import recv_pool_bytes
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.types import (
    DpForwardMetadata,
    ModelExecutionResult,
    PlannedForward,
)
from tokenspeed.runtime.execution.weight_memory import WeightMemoryState
from tokenspeed.runtime.moe.expert_location import (
    ExpertLoadSnapshot,
    get_global_expert_location_metadata,
    preserve_expert_load_for_warmup,
)
from tokenspeed.runtime.moe.expert_rebalance import ExpertRebalanceSpecs, SlotMoves
from tokenspeed.runtime.utils import get_colorful_logger
from tokenspeed.runtime.utils.env import envs
from tokenspeed.runtime.utils.host_sync import allow_host_sync
from tokenspeed.runtime.utils.startup_timing import startup_phase

logger = get_colorful_logger(__name__)

if TYPE_CHECKING:
    from tokenspeed_kernel.graph_archive import GraphArchive

    from tokenspeed.runtime.cache.host_allocation import HostCacheSleep
    from tokenspeed.runtime.cache.host_storage import (
        HostCacheResources,
        HostL2Allocator,
    )
    from tokenspeed.runtime.cache.peer import PeerGeometry
    from tokenspeed.runtime.cache.shared_l2.client import SharedL2ClientConfig
    from tokenspeed.runtime.configs.model_config import ModelConfig
    from tokenspeed.runtime.engine.host_signal_emitter import HostSignalEmitter
    from tokenspeed.runtime.engine.scheduler_utils import SchedulerCacheGeometry
    from tokenspeed.runtime.execution.forward_reload import ForwardReloader
    from tokenspeed.runtime.execution.model_executor import ModelExecutor
    from tokenspeed.runtime.execution.model_runner import ModelRunner
    from tokenspeed.runtime.execution.prefill_graph import PrefillGraph
    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
    from tokenspeed.runtime.layers.attention.kv_cache.base import CachePool
    from tokenspeed.runtime.layers.attention.registry import AttentionBuild
    from tokenspeed.runtime.moe.expert_location import ExpertLocationMetadata
    from tokenspeed.runtime.utils.server_args import ServerArgs


def _any_rank(flag: bool) -> bool:
    """Agree on a lifecycle transition even on ranks without local workspaces."""
    if not torch.distributed.is_initialized():
        return flag
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )

    world = tuple(range(torch.distributed.get_world_size()))
    process_group_manager.init_process_group(world, backend="gloo")
    group = process_group_manager.get_process_group("gloo", world)
    value = torch.tensor(int(flag), device="cpu")
    torch.distributed.all_reduce(value, op=torch.distributed.ReduceOp.MAX, group=group)
    return bool(value.item())


@contextlib.contextmanager
def memory_resume_stage(stage: str) -> Iterator[None]:
    """Host timings only. Never add a synchronization to diagnose a stall."""
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    label = f"memory resume rank={rank} pid={os.getpid()} stage={stage}"
    logger.info(f"{label} start")
    start = time.monotonic()
    success = False
    try:
        yield
        success = True
    finally:
        elapsed_ms = (time.monotonic() - start) * 1000
        logger.info(f"{label} end success={success} elapsed_ms={elapsed_ms:.1f}")


def _collect_lifecycle_error(
    action: Callable[[], None], errors: list[Exception]
) -> None:
    try:
        action()
    except Exception as exc:  # noqa: BLE001
        errors.append(exc)


def _raise_lifecycle_errors(
    phase: str, errors: list[Exception], any_failed: bool
) -> None:
    if not any_failed:
        return
    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise ExceptionGroup(f"communication lifecycle {phase} failed", errors)
    raise RuntimeError(f"peer rank failed during communication lifecycle {phase}")


@dataclass(frozen=True)
class EncoderModelFacts:
    """The narrow model facts the EPD receive needs, without the model.

    Attributes:
        device: The engine's device.
        hidden: Encoder output width, independent of the language hidden width.
        num_deepstack: Number of deepstack embeddings, 0 when unsupported.
        dtype: Encoder output dtype, which may be integer for discrete tokens.
    """

    device: Any
    hidden: int
    num_deepstack: int
    dtype: Any

    @classmethod
    def from_model(cls, model: Any, *, device: Any) -> EncoderModelFacts:
        output_spec = getattr(model, "get_encoder_output_spec", None)
        if output_spec is not None:
            hidden, dtype = output_spec()
        else:
            hidden = model.config.hidden_size
            vision = next(
                module
                for module in (
                    getattr(model, name, None)
                    for name in ("visual", "vision_tower", "vision")
                )
                if module is not None
            )
            dtype = getattr(vision, "dtype", None)
            if dtype is None:
                dtype = next(vision.parameters()).dtype
        if hidden <= 0:
            raise ValueError("Encoder output width must be positive")
        return cls(
            device=device,
            hidden=hidden,
            num_deepstack=getattr(model, "num_deepstack_embeddings", 0),
            dtype=dtype,
        )


@dataclass(frozen=True)
class DeviceSpecs:
    """What building the device side determined, as plain values.

    Facts, not operations. The control plane plans with these — scheduler
    capacity, cache groups, speculation widths, capability flags — and none
    of them is a handle to anything a forward touches, so they are safe to
    copy around and keep. They are returned ALONGSIDE the ``DeviceHandle``
    rather than read off it, so that the handle is only ever used to ask for
    work; a caller that just needs to know something never has to hold the
    thing that can do something.

    Attributes:
        cache_geometry: Page/token capacity and prefix granularity the C++
            scheduler is configured from.
        cache_groups: Per-group cache descriptors for the scheduler.
        cache_storage: Allocated-bytes report, republished in engine info.
        multimodal_encoder_dtype: The vision tower's dtype, or None.
        spec_num_steps: Draft steps per verify, 0 without speculation.
        spec_num_tokens: Verify width, 0 without speculation.
        require_remote_draft_probs: This rank sends or receives complete
            proposal distributions for the first PD window.
        replay_retirement_enabled: The backend can leave pending recurrent
            replay that must be written back when the request exits.
        uses_eager_grammar: Grammar masks are filled inline by the forward
            (rather than by the capturable side-stream executor), which is
            what makes a grammar batch depend on the pending commit.
        supports_disaggregation: The KV arena can hand pages to a peer node.
        supports_pd_layerwise_finalization: This rank can finalize layerwise
            KV writes with speculation on, required for PD layerwise
            transfer: the draft-field writer (producer or drafter) declares
            it, and a pipeline stage owning no draft fields has nothing to
            finalize.
        supports_prompt_logprobs: This engine can serve a request that asks
            for prompt (input) logprobs: either it never computes the prompt
            rows (the PD decode role, whose prefill node returns them) or its
            LM head scores every prompt row on this rank (no row narrowing,
            no pipeline split). The ingress refuses such requests otherwise.
        cache_state_group_ids: Group ids of the state cache groups,
            for the per-group page-usage debug line. Empty for pools with no
            recurrent/conv state.
        num_host_pages: The L2 host tier's page count (incl. the null page),
            sized here because it depends on the pools' transfer layout; 0
            without ``--enable-kvstore``. The scheduler is configured from it.
        num_snapshot_pages: The retraction snapshot pool's page count (incl.
            the null page), resolved like the L2 tier's size
            (``cache/l2/sizing.py``); 1 (the null page alone) without a
            pool, when nothing can be imaged and a capacity-blocked round
            aborts a resident instead.
        host_group_packing: Virtual children per compact Host parent, for
            both Host tiers; independent of Device kernel strides.
        max_retracted_requests: Slot-state image rows of the snapshot pool,
            i.e. how many requests may be retracted at once; 0 without a
            pool.
        expert_rebalance: The expert placement's geometry and this rank's
            position in its EP group, for the online rebalance controller;
            None unless the server started with ``--enable-eplb``.
        draft_expert_rebalance: Geometry of a separately placed draft, when enabled.
        cache_observation_capacity: Startup capacity of optional completed
            CPU copy observations; zero when diagnostics are disabled.
    """

    cache_geometry: Any
    cache_groups: Any
    cache_storage: Any
    multimodal_encoder_dtype: Any
    spec_num_steps: int
    spec_num_tokens: int
    require_remote_draft_probs: bool
    replay_retirement_enabled: bool
    uses_eager_grammar: bool
    supports_disaggregation: bool
    requires_forward_coordination: bool
    supports_pd_layerwise_finalization: bool
    supports_prompt_logprobs: bool
    cache_state_group_ids: tuple[str, ...]
    num_host_pages: int
    num_snapshot_pages: int
    host_group_packing: tuple[int, ...]
    host_cache_block_bytes: tuple[int, ...]
    max_retracted_requests: int
    expert_rebalance: ExpertRebalanceSpecs | None
    cache_observation_capacity: int = 0
    draft_expert_rebalance: ExpertRebalanceSpecs | None = None
    retraction_parent_reserve: int = 0


def speculative_widths(
    spec_algo: str | None, spec_num_steps: int | None, spec_num_tokens: int | None
) -> tuple[int, int]:
    """The ``DeviceSpecs`` speculation widths: (draft steps, verify width).

    ``ServerArgs`` keeps its default widths with speculation off, so the
    algorithm, not the widths, says whether speculation is on. Both are 0
    without it: the accept-length log views verify rows by them.
    """
    if spec_algo is None:
        return 0, 0
    return spec_num_steps or 0, spec_num_tokens or 0


@dataclass(frozen=True)
class DeviceBuild:
    """What constructing the device side produces, split by how long the
    caller may hold each piece.

    Attributes:
        specs: Plain values the control plane plans with; safe to keep.
        transfer: The PD transfer peer's control face — bootstrap
            register/abort, event polling — or None outside PD.
        host_cache: Startup-only Host resources and immutable payload facts,
            or None without an L2 Host allocation. Contains no Device buffers.
        shared_l2_client_config: The rank's client config for the shared L2
            pool (``--shared-l2-config``), or None without a pool. The pool's
            loads run behind ``handle`` like Host L2 loads.
        handle: The running handle; the loop's only reach into the device.
        encoder_model_facts: Zero-argument callable extracting the facts the
            EPD receive needs (``EncoderModelFacts``). A callable, not a
            value: reading the vision tower's dtype raises on a text-only
            model, so it must only run after the EPD receive's gate has
            decided the node is a multimodal prefill node. Startup-only, like
            the rest of this object.
        peer_geometry: With peer prefix sharing, where this rank's cache
            blocks live, for the host's peer endpoint; None without.
    """

    specs: DeviceSpecs
    transfer: Any
    handle: "DeviceHandle"
    host_cache: HostCacheResources | None
    shared_l2_client_config: SharedL2ClientConfig | None
    encoder_model_facts: Any
    peer_geometry: PeerGeometry | None
    peer_deployment_id: str | None = None


class DeviceRole(enum.Enum):
    """How this engine divides a scheduler plan between its two executors.

    Fixed at startup by the deployment mode: the values ARE
    ``server_args.disaggregation_mode``, and the split mirrors the C++
    scheduler's own (``config_.role``). A value rather than a class hierarchy: the
    three roles differ by about a dozen lines, and giving each a subclass
    forced the handle to publish its own internals so those subclasses could
    call back into it — a reference cycle for no gain.
    """

    #: No disaggregation: the model runs every batch, and the plan carries
    #: no remote streams.
    PLAIN = "null"
    #: Prefills prompts; a completed prompt's KV goes out on
    #: ``plan.remote_decode`` for the node that will decode it.
    PD_PREFILL = "prefill"
    #: Decodes prompts another node prefilled; ``plan.remote_prefill`` pulls
    #: an admitted prompt's KV in.
    PD_DECODE = "decode"


def _thread_device(device) -> torch.device:
    """``device`` with the index the calling thread uses: an index-less GPU
    device means the thread's current one."""
    resolved = torch.device(device)
    if resolved.type in ("cuda", "npu") and resolved.index is None:
        index = torch.get_device_module(resolved.type).current_device()
        resolved = torch.device(resolved.type, index)
    return resolved


class DeviceHandle:
    """What the running control plane may ask of the GPU, and nothing else.

    The forward thread calls every method but the completion queries, which
    the control thread calls (see the module docstring); none of them returns
    anything the caller could then use to bypass the rest.
    """

    _additional_discard_reload_types: tuple[type, ...] = ()
    _signal_emitter: HostSignalEmitter | None = None

    def __init__(
        self,
        executor,
        *,
        host_cache_executor=None,
        host_cache_sleep: HostCacheSleep | None = None,
        kv_transfer=None,
        weight_memory: WeightMemoryState | None = None,
        rebuild_peer_geometry: Callable[[str], PeerGeometry] | None = None,
        forward_reloader: ForwardReloader | None = None,
        peer_outbox=None,
        fence_l2_transfers_before_forward: bool,
        l2_tier_enabled: bool = False,
        release_host_cache_on_sleep: bool = False,
    ) -> None:
        """Bind the device-side executors behind the control-plane handle.

        Args:
            executor: The model executor owning streams, pools, and forwards.
            host_cache_executor: Optional Host L2 / snapshot or Shared L2
                cache executor.
            host_cache_sleep: Rank-local mappings that follow weight sleep.
            kv_transfer: Optional PD transfer peer execution handle.
            weight_memory: Optional memory-saver weight state tracker.
            rebuild_peer_geometry: Optional callback rebuilding peer KV
                geometry after an online weight update.
            forward_reloader: Optional dev forward-path reloader.
            peer_outbox: Optional peer prefix-sharing outbox.
            fence_l2_transfers_before_forward: Whether to order the default
                stream behind unretired kernel-IO L2 transfers right before
                launching a forward (needed for cooperative all-SM kernels
                such as MegaMoE and Gluon Petit).
            l2_tier_enabled: Whether Host L2 prefix caching is enabled
                (``--enable-kvstore``), controlling unified HostPool sleep/wake
                preservation vs. release ownership.
            release_host_cache_on_sleep: Whether full sleep releases Host L2
                pages (``--release-host-cache-on-sleep``).
        """
        self._rebuild_peer_geometry = rebuild_peer_geometry
        # Private by convention AND by absence: nothing below returns it.
        self._executor = executor
        self._signal_emitter: HostSignalEmitter | None = None
        # State commit fences (``ExecutionPlan.state_commit_fence``): each
        # one's ACK waits on an event behind its plan's folds and device copies.
        # Its own queue, as the fence needs no Host cache.
        self._state_commits = CompletionQueue()
        self._weight_memory = weight_memory
        # Development only (--allow-reload-forward); None refuses reload_forward.
        self._forward_reloader = forward_reloader
        # Resolved here, on the building thread, whose current device the
        # distributed init set: torch starts every new thread on device 0.
        self._forward_device = _thread_device(executor.device)
        self._awake_cuda_stack_limit: int | None = None
        self._released_comm_owners: tuple[CommLifecycleOwner, ...] = ()
        self._released_dp_projections: tuple[tuple[ModelRunner, int], ...] | None = None
        self._comm_workspaces_released: bool = False
        # The compact Host cache -- the L2 prefix tier, the retraction
        # snapshot pool, or both -- or None with neither. Behind the handle
        # for the same reason the pools are: its submit path launches
        # transfers and records events. Snapshot stores ride ``execute``
        # with the write-backs and restores with the load-backs; their ACKs
        # ride the cache poll.
        self._l2 = host_cache_executor
        self._host_cache_sleep = host_cache_sleep
        self._replay_retirements: deque[tuple[Any, int, torch.Tensor | None]] = deque()
        self._completed_replay_retirement = 0
        # The PD transfer peer held by this handle: on Decode, its receives
        # write KV-pool device memory over RDMA and order behind forwards and
        # page zeroing here; on Prefill, completed remote decodes publish on
        # the control thread and this handle uses the peer for sleep/wake
        # cache registration lifecycle.
        self._kv_transfer = kv_transfer
        self._role = _resolve_role(kv_transfer)
        # With peer prefix sharing, where the host learns that a plan's
        # landings may be read (``PeerOutbox.reads_ready``); None without.
        self._peer_outbox = peer_outbox
        self._fence_l2_transfers_before_forward: bool = (
            fence_l2_transfers_before_forward
        )
        self._l2_tier_enabled: bool = bool(l2_tier_enabled)
        self._release_host_cache_on_sleep: bool = bool(release_host_cache_on_sleep)
        self._last_restored_host_regions: set[str] = set()

    def bind_device_thread(self) -> None:
        """Bind the calling thread to this rank's device. Called once per
        host worker thread before its first device or event operation."""
        device = self._forward_device
        if device.type in ("cuda", "npu"):
            torch.get_device_module(device.type).set_device(device.index)

    def settle(self) -> None:
        """Finish a draft round the last forward left pending
        (``complete_pending_drafting``). Every forward-thread task but a
        forward runs behind it; a forward finishes the round itself, at the
        point where it overlaps the most (``docs/design/event-loop.md``)."""
        self._executor.complete_pending_drafting()

    def settle_for_epd_rebuild(self) -> None:
        """Order admission-time broadcasts after the previous forward."""
        self.settle()
        if self._forward_device.type == "cuda":
            # NCCL can occupy SMs needed by an in-flight grid-wide barrier.
            # A local copy may have landed several forwards before admission.
            executor = self._executor
            executor.default_stream.wait_stream(executor.execution_stream)

    # ------------------------------------------------------------------
    # Per-round work
    # ------------------------------------------------------------------

    def record_embedding_read_fence(self):
        """Fence the execution stream that scatters external embedding rows."""
        event = self._executor.device_module.Event()
        event.record(self._executor.execution_stream)
        return event

    def supports_cache_signals(self) -> bool:
        """Whether the host can acknowledge cache transfers without Python."""
        from tokenspeed.runtime.cache.l2.executor import HostCacheExecutor

        return (
            not isinstance(self._l2, HostCacheExecutor) or self._l2.host_tails is None
        )

    def attach_signal_poller(self, handle: Any) -> HostSignalEmitter | None:
        """Create and bind a ``HostSignalEmitter`` on CUDA/NPU devices.

        Binds the device sequence table via ``kv_persistent_region()`` so
        weights-only sleep keeps L2 cache signals mapped while full sleep backs
        it up and unmaps it without mixing with discardable KV/weight pools or
        pinning an ordinary allocator segment.
        """
        if self._forward_device.type not in ("cuda", "npu"):
            return None
        from tokenspeed.runtime.cache.l2.executor import HostCacheExecutor
        from tokenspeed.runtime.engine.host_signal_emitter import HostSignalEmitter

        emitter = HostSignalEmitter(
            handle,
            self._forward_device,
            memory_saver_adapter=self._executor.memory_saver_adapter,
            probe_streams=(self._executor.execution_stream,),
        )
        self._signal_emitter = emitter
        if isinstance(self._l2, HostCacheExecutor):
            self._l2.set_signal_emitter(emitter)
        return emitter

    def retire_replay(self, retirement_id: int, slots: Sequence[int]) -> None:
        """Materialize old slots after settling drafting, ahead of their reuse."""
        event = None
        staged_slots = None
        if slots:
            executor = self._executor
            # Keep the pinned upload alive until the execution stream uses it.
            staged_slots = torch.tensor(slots, dtype=torch.int64, pin_memory=True)
            with executor.device_module.stream(executor.execution_stream):
                device_slots = staged_slots.to(executor.device, non_blocking=True)
                executor.attn_backend.materialize_recurrent_state(device_slots)
                event = executor.device_module.Event()
                event.record(executor.execution_stream)
            executor.default_stream.wait_event(event)
        if self._signal_emitter is not None:
            completed = self._signal_emitter.completed_replay_retirement()
            while (
                self._replay_retirements and self._replay_retirements[0][1] <= completed
            ):
                self._replay_retirements.popleft()
            self._signal_emitter.emit_replay_retirement(
                retirement_id,
                stream=self._executor.execution_stream if slots else None,
                immediate=not bool(slots),
            )
        self._replay_retirements.append((event, retirement_id, staged_slots))

    def execute(
        self,
        execution_plan,
        planned: "PlannedForward | None",
        *,
        cache_ops: Sequence,
        retirement_slots: Sequence[int] = (),
        retirement_id: int | None = None,
    ) -> ModelExecutionResult | None:
        """Execute one scheduler plan; never waits for the device on the
        per-round path.

        The whole plan, explicitly ordered streams, in an order
        that IS the correctness argument for same-round page reuse: the
        retraction victims' state completed in their live pages first
        (``state_folds``: the pages a retraction publishes and, unless its
        image is refused, images), then the Host-bound stores
        (``WriteBackOp`` and ``SnapshotOp``: the
        stream-ordered ones -- a retraction image's two legs (the L2
        write-back of the victim's hash-complete pages, the snapshot store of
        its tail pages and slot state) and, under ``--kvstore-write-policy
        write_back``, the L2 write-back of what the plan's admissions and
        restores evicted -- read pages this plan re-grants, so they ride the
        write stream consecutively and ONE completion event fences the forward
        thread's default stream before anything else of the plan is enqueued;
        a pinned write-back -- an ordinary publication under write-through,
        whose sources the scheduler holds until the ACK -- rides the write
        stream and fences nothing), then the Device-to-Device block copies
        (``pages_to_copy``: a prefix hit's private copy of the block holding
        its boundary, an owner's move off the block it just published, a
        block a lone request's compaction moves; the source may be re-granted
        by this very plan, so the copy precedes the zeroing; the execution
        stream waits for the copies, so a later plan's stores, which order
        behind it, read what they wrote even when no forward ran between; with
        peers, ``state_commit_fence`` is recorded on the execution stream right
        behind both ``state_folds`` and ``pages_to_copy``, so a peer pins those
        pages only once the fold or copy has landed on-device),
        then page zeroing (the new owner's sanitization), then the
        Device-bound copies (``LoadBackOp`` and ``RestoreOp``, ordered behind
        the zeroing and the forwards in flight, which may still write a
        block freed by an abort and granted here; both overwrite their
        destinations whole), a D-node ``remote_prefill``'s slot preparation,
        the ``ForwardBatch``, and last the D-node remote prefill's pull, whose
        wait on the zeroing fence would otherwise hold the forward's launch
        until the step in flight ends. (P-node ``remote_decode`` transfers
        publish on the control thread off the forward queue.) The loop hands
        the round over and does not branch on it.

        A store's ``request_pool_index`` names the victim's slot, which the
        scheduler frees in the same plan build: the slot's next owner first
        writes it in a forward, and every forward of this plan is enqueued
        behind the store fence, so the slot-state export reads the victim's
        bytes. A restore's names the resumed request's new slot.

        Args:
            execution_plan: The round's plan, a per-round value copy out of
                C++. Its cache operations were adapted once by the caller
                (``cache_ops_from_plan``), which passes the Device-copy subset
                below.
            planned: The round's forward, as the data plane built it from the
                control plane's values (sampling params, live grammar
                matchers, the multimodal snapshot, DP metadata). None when no
                batch runs this round, which the plan alone cannot always
                say: an empty ``ForwardBatch`` could be read off it, but a
                DP-idle rank is the outcome of the control plane's agreement.
                Either way the plan's page zeroing and cache transfers —
                retraction writebacks, load-back destinations — still run;
                they do not depend on a forward.

            cache_ops: The plan's Device-copy operations, the ones the control
                plane counts; its storage operations go to the L3 executor.
            retirement_slots: Slots of old owners to materialize before this
                plan touches their pages.
            retirement_id: Host fence covering the retirements, if issued.

        Returns:
            The launched forward's result, its host copies landing behind its
            copy event, or None on rounds that run no batch — DP-idle, an
            empty plan, or a D-role round whose only work was the peer's.
        """
        if retirement_slots and retirement_id is None:
            raise ValueError("Replay retirement slots require a host fence")
        if planned is not None and self._weight_memory is not None:
            self._weight_memory.require_usable()
        cache_ops = tuple(cache_ops)
        for operation in cache_ops:
            if not is_device_cache_op(operation):
                raise TypeError(
                    f"unsupported Device cache op: {type(operation).__name__}"
                )
        if cache_ops and self._l2 is None:
            raise RuntimeError("Device cache operations require a Host cache executor")

        executor = self._executor
        copies = {
            group_id: pairs
            for group_id, pairs in execution_plan.pages_to_copy_arrays().items()
            if len(pairs)
        }
        host_copies_fn = getattr(execution_plan, "host_pages_to_copy_arrays", None)
        host_copies = (
            {
                group_id: pairs
                for group_id, pairs in host_copies_fn().items()
                if len(pairs)
            }
            if host_copies_fn is not None
            else {}
        )
        compacted_slots = tuple(
            getattr(execution_plan, "host_compacted_request_slots", ())
        )
        # The plan lists every group, empty or not; only groups with pages
        # are work, so an idle round launches no zeroing.
        pages = {
            group_id: page_ids
            for group_id, page_ids in execution_plan.pages_to_zero.items()
            if len(page_ids)
        }
        l2 = self._l2
        host_primary_ids = (
            l2.host_primary_group_ids
            if l2 is not None and getattr(l2, "host_primary_group_ids", None)
            else frozenset()
        )
        host_zero_pages = (
            {gid: ids for gid, ids in pages.items() if gid in host_primary_ids}
            if host_primary_ids
            else {}
        )
        device_zero_pages = (
            {gid: ids for gid, ids in pages.items() if gid not in host_primary_ids}
            if host_primary_ids
            else pages
        )
        # A retraction victim's live blocks in groups that defer their decode
        # state, as (n, 2) rows of (page, execution_slot),
        # ordered ahead of any fresh-slot reset on the execution stream.
        folds = {
            group_id: torch.from_numpy(rows.copy())
            for group_id, rows in execution_plan.state_folds_arrays().items()
            if len(rows)
        }
        fence = execution_plan.state_commit_fence
        peer = self._kv_transfer
        remote_prefill = execution_plan.remote_prefill
        if (
            cache_ops
            or copies
            or host_copies
            or compacted_slots
            or pages
            or folds
            or fence is not None
            or retirement_slots
            or remote_prefill is not None
        ):
            # The round's tasks besides its forward run behind a pending
            # draft round.
            self.settle()
        if retirement_id is not None:
            self.retire_replay(retirement_id, retirement_slots)
        if folds:
            # The victims' last forwards ran on the execution stream, and the
            # stores, the copies, the zeroing and this plan's forward all
            # order behind it, so each of them reads the completed pages.
            executor.attn_backend.fold_deferred_state(
                folds, stream=executor.execution_stream
            )
        # Safe-point AoS HostCompact / Host-primary CoW copies run BEFORE
        # SnapshotOp D2H (which may reuse a vacated Host parent in this plan)
        # and BEFORE Host page zeroing. On Hopper+ NVIDIA CUDA, acyclic copy
        # waves execute asynchronously on default_stream via CuTeDSL with ZERO
        # CPU sync; CPU and non-Hopper GPUs fall back to synchronized CPU ops.
        arena = getattr(getattr(executor, "token_to_kv_pool", None), "arena", None)
        if host_copies:
            if l2 is None or l2.host_storage is None:
                raise RuntimeError(
                    "Host-primary block copies require a unified HostCacheStorage"
                )
            if torch.device(executor.device).type == "cpu":
                l2.host_storage.copy_blocks(host_copies)
            elif _can_use_cute_host_byte_ops(executor.device):
                plan_waves = getattr(l2.host_storage, "copy_byte_range_waves", None)
                if plan_waves is not None:
                    waves, has_cycle = plan_waves(host_copies)
                else:
                    waves, has_cycle = [], True
                if not has_cycle:
                    if waves:
                        executor.default_stream.wait_stream(executor.execution_stream)
                        offload = (
                            getattr(arena, "offload", None)
                            if arena is not None
                            else None
                        )
                        if offload is not None:
                            for stream_name in ("write_stream", "prefetch_stream"):
                                stream = getattr(offload, stream_name, None)
                                if stream is not None:
                                    executor.default_stream.wait_stream(stream)
                        # Do NOT wait on l2.{write,load}_stream here: L2/Snapshot/
                        # Restore transfers only touch Device-primary Host blocks
                        # pinned in TierTransferManager until their CUDA events
                        # retire, so they never overlap Host-primary host_copies.
                        # Skipping that wait preserves 0-stall overlap with in-flight
                        # async SnapshotOp(source_pinned=true) / write_through D2H.
                        stream_ctx = (
                            executor.device_module.stream(executor.default_stream)
                            if hasattr(executor, "device_module")
                            and hasattr(executor.device_module, "stream")
                            else contextlib.nullcontext()
                        )
                        with stream_ctx:
                            for wave in waves:
                                copy_byte_ranges(
                                    l2.host_storage.host_buffer,
                                    wave,
                                    device=executor.device,
                                )
                        # Order downstream writers/readers (same-plan SnapshotOp
                        # / WriteBackOp on l2.write_stream, LoadBackOp / RestoreOp
                        # on l2.load_stream, and execution_stream forwards/resets)
                        # behind the async host_copies without CPU sync.
                        for stream_name in ("write_stream", "load_stream"):
                            stream = getattr(l2, stream_name, None)
                            if stream is not None:
                                stream.wait_stream(executor.default_stream)
                        executor.execution_stream.wait_stream(executor.default_stream)
                else:
                    _drain_gpu_for_cpu_host_ops(
                        executor,
                        arena,
                        l2,
                        reason="drain GPU writers before cyclic HostCacheStorage safe-point block copies",
                    )
                    l2.host_storage.copy_blocks(host_copies)
            else:
                _drain_gpu_for_cpu_host_ops(
                    executor,
                    arena,
                    l2,
                    reason="drain GPU writers before CPU HostCacheStorage safe-point block copies",
                )
                l2.host_storage.copy_blocks(host_copies)
        if l2 is not None and cache_ops:
            # Ahead of the zeroing: a stream-ordered store's sources may be
            # this very plan's pages_to_zero, and its fence lands on the
            # default stream the zeroing runs on, before the zeroing is
            # enqueued. The copies themselves order behind the execution
            # stream, where the forwards wrote the pages.
            l2.submit_write_backs(
                cache_ops,
                prerequisite_stream=executor.execution_stream,
                fence_stream=executor.default_stream,
            )
        # Between the stores and the zeroing: a copy's source may be a block
        # this plan re-grants (and zeroes); its destination is already in the
        # hitter's table and is never zeroed. Stream order on the default
        # stream, behind the execution stream, is the whole argument.
        if copies:
            executor.copy_cache_pages(copies)
        if fence is not None:
            # A peer reads from outside the streams: the scheduler lets it pin
            # the pages this plan's folds or compaction copies made visible
            # once every replica member acknowledges the fence recorded behind
            # both on the execution stream (copy_cache_pages orders the
            # execution stream behind the copies).
            if self._signal_emitter is not None and self._signal_emitter.cache_lanes:
                from tokenspeed.runtime.engine.host_signal_emitter import (
                    LANE_STATE_COMMIT,
                )

                self._signal_emitter.emit_cache_op(
                    LANE_STATE_COMMIT,
                    "StateCommitDoneEvent",
                    [int(fence)],
                    stream=executor.execution_stream,
                )
            else:
                committed = executor.device_module.Event()
                committed.record(executor.execution_stream)
                done = Cache.StateCommitDoneEvent()
                done.op_id = fence
                self._state_commits.push(committed, done)
        if device_zero_pages:
            executor.zero_cache_pages(device_zero_pages)
        if host_zero_pages:
            if l2 is None or l2.host_storage is None:
                raise RuntimeError(
                    "Host-primary block zeroing requires a unified HostCacheStorage"
                )
            if torch.device(executor.device).type == "cpu":
                l2.host_storage.zero_blocks(host_zero_pages)
            elif _can_use_cute_host_byte_ops(executor.device):
                # Zero newly allocated Host-primary blocks asynchronously on
                # default_stream without stalling the CPU-GPU pipeline.
                # Do NOT wait on l2.{write,load}_stream here: those streams only
                # touch Device-primary Host copies pinned in TierTransferManager
                # until completion, so newly allocated Host-primary pages are
                # physically disjoint — waiting on l2.write_stream would stall
                # execution_stream behind same-step async SnapshotOp(source_pinned=true).
                ranges = l2.host_storage.block_byte_ranges(host_zero_pages)
                if ranges:
                    executor.default_stream.wait_stream(executor.execution_stream)
                    offload = (
                        getattr(arena, "offload", None) if arena is not None else None
                    )
                    if offload is not None:
                        for stream_name in ("write_stream", "prefetch_stream"):
                            stream = getattr(offload, stream_name, None)
                            if stream is not None:
                                executor.default_stream.wait_stream(stream)
                    stream_ctx = (
                        executor.device_module.stream(executor.default_stream)
                        if hasattr(executor, "device_module")
                        and hasattr(executor.device_module, "stream")
                        else contextlib.nullcontext()
                    )
                    with stream_ctx:
                        zero_byte_ranges(
                            l2.host_storage.host_buffer,
                            ranges,
                            device=executor.device,
                        )
                    executor.execution_stream.wait_stream(executor.default_stream)
            else:
                _drain_gpu_for_cpu_host_ops(
                    executor,
                    arena,
                    l2,
                    reason="drain GPU writers before CPU HostCacheStorage safe-point block zeroing",
                )
                l2.host_storage.zero_blocks(host_zero_pages)
        # Invalidate SparseKVOffload partitions (seeded[req_slot] = 0, keys = -1,
        # LRU reset) for requests relocated by HostCompact or resumed via RestoreOp.
        restore_slots = [
            int(op.request_pool_index) for op in cache_ops if isinstance(op, RestoreOp)
        ]
        offload_reset_slots = sorted(
            {int(slot) for slot in (*compacted_slots, *restore_slots) if int(slot) > 0}
        )
        if (
            offload_reset_slots
            and arena is not None
            and getattr(arena, "offload", None) is not None
        ):
            reset_device = torch.device(executor.device)
            if reset_device.type == "cuda":
                reset_stream_ctx = (
                    executor.device_module.stream(executor.execution_stream)
                    if hasattr(executor, "device_module")
                    and hasattr(executor.device_module, "stream")
                    else contextlib.nullcontext()
                )
                with reset_stream_ctx:
                    reset_slot_tensor = torch.tensor(
                        offload_reset_slots, dtype=torch.int64, pin_memory=True
                    ).to(reset_device, non_blocking=True)
            else:
                reset_slot_tensor = torch.tensor(
                    offload_reset_slots, dtype=torch.int64, device=reset_device
                )
            arena.offload.reset_requests(
                reset_slot_tensor,
                stream=executor.execution_stream,
            )
        if l2 is not None:
            if cache_ops:
                # A load's or restore's destination may be a block that a
                # forward still in flight writes: an abort frees its request's
                # blocks at once, and this plan may grant one to a Host hit.
                # The copies and the zeroing wait for those forwards, but a
                # plan may have neither (a hit whose new tokens fit its tail
                # block), so the loads wait for them here.
                executor.default_stream.wait_stream(executor.execution_stream)
            # Behind the store fence, the zeroing and the forwards in flight,
            # all on the default stream, the prerequisite the loads order
            # after. Every plan makes the call, with a load or not: it points the
            # layerwise load waits at this plan's load or at none, so neither
            # an eager layer nor a prefill graph replay of this plan waits on
            # an earlier plan's load. Without cache ops it enqueues nothing,
            # and a draft round still pending from the previous forward began
            # in that forward, behind the waits for that plan's load.
            l2.submit_load_backs(cache_ops, prerequisite_stream=executor.default_stream)
        # PD receives write Device pages and must follow their previous users.
        # Peer cache reads target exclusively reserved Host blocks.
        landing_fences = []
        if remote_prefill is not None:
            executor.default_stream.wait_stream(executor.execution_stream)
            fence_streams = [executor.default_stream]
            if l2 is not None and cache_ops:
                fence_streams.append(l2.load_stream)
            # Keep the Host-load fence separate: putting its wait on the
            # default stream would stall ordinary (and DMA-backed cooperative)
            # forwards behind the entire load instead of layerwise waits.
            # Cooperative all-SM forwards still fence pending kernel-IO loads
            # right before launch via ``_fence_l2_before_forward``.
            for stream in fence_streams:
                fence = executor.device_module.Event()
                fence.record(stream)
                landing_fences.append(fence)

        # A peer prefill needs destination slots even on a DP-idle round.
        if remote_prefill is not None:
            # D role: the prompt prefills on the peer; pull its KV into the
            # pages this plan admitted (and may be zeroing). The slots are
            # prepared here; the pull follows the round's forward below.
            self._prepare_remote_prefill_slots(remote_prefill)

        if planned is not None:
            self._fence_l2_before_forward()

        if planned is None:
            result = None
        elif self._role is DeviceRole.PD_PREFILL:
            # A prefill chunk; the host armed its layerwise KV streaming, if
            # on, when it handed this plan over.
            result = self._launch_forward(planned, capture_next_input_ids=True)
        else:
            # Plain engine, or a D-role decode (the D role runs no local
            # prefill: a retracted request resumes by restore, not by
            # recompute). A constrained request's matcher was advanced past
            # the prefill node's token when its RemotePrefillDoneEvent
            # landed, so masking continues from the right state.
            result = self._launch_forward(planned)

        # A PD receive writes outside Device streams. Hand its landing fences
        # directly to the host outbox worker after launching the independent
        # forward so ts-forward never blocks waiting on device completion.
        if remote_prefill is not None:
            dev = torch.device(executor.device)
            fence_device = (dev.type, dev.index) if dev.index is not None else None
            peer.execute(
                remote_prefill,
                landing_fences=landing_fences,
                fence_device=fence_device,
            )
        return result

    @property
    def role(self) -> DeviceRole:
        """How this engine divides a plan; see ``DeviceRole``."""
        return self._role

    def _launch_forward(
        self,
        planned,
        *,
        capture_next_input_ids: bool = False,
    ) -> ModelExecutionResult:
        """Launch this round's model forward; never waits for it.

        ``planned`` is the single source of everything the round hands over
        (see ``PlannedForward``'s field-by-field capture notes).

        Args:
            planned: The round's ``PlannedForward``.
            capture_next_input_ids: Whether to keep the round's sampled rows
                (P role: the commit path folds them into the final chunk's
                ExtendResult as the bootstrap payload).

        Returns:
            The forward's result, whose host copies land behind its copy
            event; the commit waits on it.
        """
        phase_range = contextlib.nullcontext()
        # The C++ profiler-enabled query is thread-local and stays false on
        # pre-existing workers under all-thread capture. This installed
        # PyTorch process-global flag is validated by profile startup.
        if getattr(torch.autograd.profiler, "_is_profiler_enabled", False):
            batch = planned.forward_op
            num_extends = batch.num_extends()
            metadata = {
                "mode": ForwardMode.from_num_extends(
                    num_extends, len(batch.request_ids)
                ).name,
                "num_extends": num_extends,
                "request_ids": batch.request_ids,
                "input_lengths": batch.input_lengths,
                "prefill_lengths": batch.prefill_lengths,
                "extend_prefix_lens": batch.extend_prefix_lens,
            }
            phase_range = torch.profiler.record_function(
                f"tokenspeed.forward.v1:{json.dumps(metadata, separators=(',', ':'))}"
            )
        with phase_range:
            return self._executor.execute_forward_op(
                planned.forward_op,
                planned.sampling_params_list,
                dp_metadata=planned.dp_metadata,
                grammar_inputs=planned.grammar_inputs,
                multimodal_context=planned.multimodal_context,
                capture_next_input_ids=capture_next_input_ids,
                ngram_inputs=planned.ngram_inputs,
                request_history_seeds=planned.request_history_seeds,
                input_logprob_plan=planned.input_logprob_plan,
                sampled_top_k=planned.sampled_top_k,
                stop_criteria=planned.stop_criteria,
                admission_ids=planned.admission_ids,
            )

    def poll_cache_results(self) -> list:
        """Collect completed cache ops; never blocks.

        Yields the scheduler's ACK kinds -- the Host cache's (both tiers)
        ``WriteBackDoneEvent``, ``LoadBackDoneEvent``, ``SnapshotDoneEvent``,
        ``RestoreDoneEvent``, and the state commit fences'
        ``StateCommitDoneEvent`` -- for the control plane to
        replica-intersect and advance.

        The control thread calls it, deliberately: completion is CUDA event
        queries plus queue drains (serialized against the forward thread's
        submissions by the executor's own lock). Queued behind the forward
        thread's work, the round head would wait for every forward still
        being launched. A rank with a shared L2 pool is not asked: the host
        acknowledges its loads from its own loader.

        Returns:
            The completed ops' scheduler events; empty when nothing finished.
        """
        results = self._state_commits.pop_ready()
        if self._l2 is not None:
            results.extend(self._l2.poll_results())
        return results

    def poll_replay_retirement(self) -> int:
        """Return the latest completed host fence without waiting for CUDA."""
        while self._replay_retirements:
            event, retirement_id, _staged_slots = self._replay_retirements[0]
            if event is not None and not event.query():
                break
            self._replay_retirements.popleft()
            self._completed_replay_retirement = retirement_id
        return self._completed_replay_retirement

    def poll_cache_observations(self) -> tuple[list[dict], int]:
        """Drain completed CPU diagnostics only; no event query or device work."""
        if self._l2 is None:
            return [], 0
        return self._l2.poll_cache_observations()

    def shutdown_model(self) -> None:
        """Drain readers and close registered communication lifecycle owners.

        The forward thread releases shared peer weights collectively as its last task.
        """
        from tokenspeed.runtime.layers.moe.peer_weights import PeerWeightOwner

        close_errors: list[Exception] = []
        if owners := comm_lifecycle_owners():
            with allow_host_sync("close communication lifecycle owners"):
                _collect_lifecycle_error(self.synchronize, close_errors)
                _collect_lifecycle_error(self._executor.release_graphs, close_errors)
                for owner in owners:
                    try:
                        _collect_lifecycle_error(owner.close, close_errors)
                    finally:
                        unregister_comm_lifecycle_owner(owner)

        model = self._executor.model_runner.model
        if isinstance(model, PeerWeightOwner):
            try:
                model.close_peer_weights()
            except Exception as exc:
                if not close_errors:
                    raise
                close_errors.append(exc)
        if close_errors:
            raise ExceptionGroup("model shutdown failed", close_errors)

    def shutdown_cache(self) -> None:
        """Close the Host cache (the L2 tier and the snapshot pool), once the
        forward thread has stopped, having finished a drafter's pending
        round; a no-op without one."""
        if self._l2 is not None:
            self._l2.shutdown()

    def _fence_l2_before_forward(self) -> None:
        """Order cooperative forwards behind in-flight kernel-IO L2 work."""
        if self._l2 is not None and self._fence_l2_transfers_before_forward:
            self._l2.fence_pending_transfers(self._executor.default_stream)

    def run_idle_forward(self, dp_metadata: DpForwardMetadata) -> None:
        """Run a zero-token forward so this DP rank joins the round's collectives.

        Args:
            dp_metadata: The round's CPU-gathered DP metadata.
        """
        if self._weight_memory is not None:
            self._weight_memory.require_usable()
        self.settle()
        self._fence_l2_before_forward()
        self._executor.execute_idle_forward(dp_metadata)

    def _prepare_remote_prefill_slots(self, remote_prefill) -> None:
        """Prepare a remote-prefill stream's slots, ahead of the round's
        forward.

        Slot preparation and the cache-length reset touch the execution
        stream, each behind the default stream (the store fence: the slot
        may be a victim's this plan imaged, and its slot-state export reads
        it on the write stream). Stream-ordered, so it never blocks.

        Args:
            remote_prefill: The plan's remote-prefill stream; supplies the
                admitted rows.
        """
        executor = self._executor
        num_extends = remote_prefill.num_extends()
        executor.prepare_remote_cache_slots(
            list(remote_prefill.request_pool_indices[:num_extends]),
            remote_prefill=remote_prefill,
        )
        executor.reset_remote_prefill_cache_lengths(remote_prefill)

    # ------------------------------------------------------------------
    # Memory-saver release/wake (see engine/memory_occupation.py)
    # ------------------------------------------------------------------

    def synchronize(self) -> None:
        """Wait for all device work before a memory region is unmapped."""
        self.settle()
        self._executor.device_module.synchronize()

    @contextlib.contextmanager
    def complete_memory_transition(self) -> Iterator[None]:
        """Wait for device work before reporting a successful transition."""
        with allow_host_sync(
            "memory transitions wait for the device before rank agreement"
        ):
            yield
            self.synchronize()

    def check_memory_transition(
        self, tags: list[str], *, release: bool
    ) -> tuple[bool, str]:
        """Check the local weight and KV state without changing either."""
        if self._weight_memory is not None:
            try:
                self._weight_memory.check_memory_transition(tags, release=release)
            except RuntimeError as error:
                return False, str(error)
        return True, ""

    def empty_cache(self) -> None:
        """Release eager cuBLAS workspaces and allocator blocks after GPU work drains."""
        if self._forward_device.type == "cuda" and (
            self._executor.config.enforce_eager
            or self._released_dp_projections is not None
        ):
            # Graphs may retain these addresses; eager GEMMs acquire new workspaces lazily.
            with allow_host_sync(
                "release eager cuBLAS workspaces after device work drains"
            ):
                self.synchronize()
                clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
                if clear is not None:
                    clear()
        self._executor.device_module.empty_cache()

    def prepare_kv_release(self) -> None:
        """Quiesce everything that can touch the KV arena before it is unmapped.

        The arena's own copy streams (sparse KV offload) and the device are
        synchronized, transient offload step tensors are dropped, then the
        arena is deregistered from the PD transfer engine: a registration pins
        the physical pages the release frees.
        """
        self.settle()
        arena = self._executor.token_to_kv_pool.arena
        prepare_release = getattr(arena, "prepare_release", None)
        if prepare_release is not None:
            prepare_release()
        else:
            arena.synchronize()
            offload = getattr(arena, "offload", None)
            if offload is not None:
                offload.clear_step_state()
        for attn_backend in self._attention_backends():
            if hasattr(attn_backend, "prepare_kv_release"):
                attn_backend.prepare_kv_release()
        self._release_attention_forward_caches()
        if self._l2 is not None:
            for stream_name in ("write_stream", "load_stream"):
                stream = getattr(self._l2, stream_name, None)
                if stream is not None:
                    stream.synchronize()
        self._executor.device_module.synchronize()
        if self._kv_transfer is not None:
            self._kv_transfer.release_cache_registration()
        # When Host L2 is active on unified_host_storage, preserve Host L2
        # across KV-only pauses (and across full sleep when
        # release_host_cache_on_sleep=False). Full sleep with
        # release_host_cache_on_sleep=True releases unified_host_storage in
        # release_weights() after KV release has already deregistered PD MRs.
        preserve_unified_l2 = (
            self._l2_tier_enabled
            and getattr(arena, "unified_host_storage", None) is not None
        )
        release_host = getattr(arena, "release_host_storage", None)
        if release_host is not None and not preserve_unified_l2:
            release_host(synchronized=True)
        if self._weight_memory is not None:
            self._weight_memory.mark_kv_released()

    def _attention_backends(self) -> list:
        """The target's attention backend and a distinct draft backend (MTP or
        a block drafter), which holds its own per-forward caches."""
        backends = []
        for name in ("attn_backend", "draft_attn_backend"):
            backend = getattr(self._executor, name, None)
            if backend is not None and all(backend is not seen for seen in backends):
                backends.append(backend)
        return backends

    def _release_attention_forward_caches(self) -> None:
        for attn_backend in self._attention_backends():
            if hasattr(attn_backend, "release_forward_caches"):
                attn_backend.release_forward_caches()

    def describe_resumed_peer_cache(self, weight_version: str) -> PeerGeometry:
        """Fence restored KV and describe the mappings the peer will register."""
        if self._rebuild_peer_geometry is None:
            raise RuntimeError("Peer KV re-registration is unavailable")
        self.synchronize()
        return self._rebuild_peer_geometry(weight_version)

    def before_kv_resume(self) -> set[str]:
        """Validate weight state and restore released Host KV before GPU remap."""
        if self._weight_memory is not None:
            self._weight_memory.before_kv_resume()
        pool = getattr(self._executor, "token_to_kv_pool", None)
        arena = getattr(pool, "arena", None) if pool is not None else None
        restore_host = getattr(arena, "restore_host_storage", None)
        if restore_host is not None:
            restored = set(restore_host() or ())
            self._last_restored_host_regions = set(restored)
            return restored
        self._last_restored_host_regions = set()
        return set()

    def rollback_kv_resume_host(self) -> None:
        """Release Host KV restored in before_kv_resume if GPU remap fails."""
        if not self._last_restored_host_regions:
            return
        self._last_restored_host_regions = set()
        pool = getattr(self._executor, "token_to_kv_pool", None)
        arena = getattr(pool, "arena", None) if pool is not None else None
        release_host = getattr(arena, "release_host_storage", None)
        if release_host is not None:
            release_host(synchronized=True)

    def _weight_models(self) -> list:
        models = [self._executor.model_runner.model]
        draft_runner = self._executor.draft_model_runner
        if draft_runner is not None:
            models.append(draft_runner.model)
        return models

    def _peer_weight_controllers(self) -> list:
        from tokenspeed.runtime.layers.moe.peer_weights import (
            peer_weights_controller_for,
        )

        controllers = []
        for model in self._weight_models():
            controller = peer_weights_controller_for(model)
            if controller is not None:
                controllers.append(controller)
        return controllers

    def _external_weight_controllers(self) -> list:
        from tokenspeed.runtime.layers.moe.expert import MoELayer

        controllers = self._peer_weight_controllers()
        for model in self._weight_models():
            for layer in model.modules():
                if isinstance(layer, MoELayer) and layer.weight_storage is not None:
                    controllers.append(layer.weight_storage)
        return controllers

    def release_weights(self, adapter) -> None:
        """Discard or back up weights only after device and KV work drained."""
        self.synchronize()
        # A weights-only sleep skips prepare_kv_release.
        self._release_attention_forward_caches()
        controllers = self._external_weight_controllers()
        backup = (
            self._weight_memory is None or self._weight_memory.policy == "cpu_backup"
        )

        def operation() -> None:
            # External weight backups may need the RAM occupied by Host KV.
            if self._host_cache_sleep is not None:
                self._host_cache_sleep.release()
            if self._l2_tier_enabled and self._release_host_cache_on_sleep:
                pool = getattr(self._executor, "token_to_kv_pool", None)
                arena = getattr(pool, "arena", None) if pool is not None else None
                if (
                    arena is not None
                    and getattr(arena, "unified_host_storage", None) is not None
                ):
                    if self._l2 is not None:
                        for stream_name in ("write_stream", "load_stream"):
                            stream = getattr(self._l2, stream_name, None)
                            if stream is not None:
                                stream.synchronize()
                    release_host = getattr(arena, "release_host_storage", None)
                    if release_host is not None:
                        release_host(synchronized=True)
            for controller in controllers:
                controller.release_storage(backup=backup)
            adapter.pause(tag="weights")

        if self._weight_memory is None:
            operation()
        else:
            self._weight_memory.release(operation)

    def resume_weights(self, adapter) -> None:
        """Remap storage and restore constants; discarded parameters stay invalid."""
        controllers = self._external_weight_controllers()
        backup = (
            self._weight_memory is None or self._weight_memory.policy == "cpu_backup"
        )

        def operation() -> None:
            adapter.resume(tag="weights")
            for controller in controllers:
                controller.resume_storage(backup=backup)
            # Re-pin only after the controllers have dropped their CPU backups.
            if self._host_cache_sleep is not None:
                self._host_cache_sleep.restore()

        if self._weight_memory is None:
            operation()
        else:
            self._weight_memory.resume(operation)

    def _restore_kv_contents(
        self,
        *,
        freshly_restored_host_regions: AbstractSet[str] = frozenset(),
    ) -> None:
        skip_host = set(freshly_restored_host_regions)
        pool = getattr(self._executor, "token_to_kv_pool", None)
        arena = getattr(pool, "arena", None) if pool is not None else None
        if (
            self._l2_tier_enabled
            and arena is not None
            and getattr(arena, "unified_host_storage", None) is not None
        ):
            # With L2 active on unified_host_storage: if full sleep released
            # it, before_kv_resume() already re-faulted zeroed pages; if not
            # released (KV-only pause or release_host_cache_on_sleep=False),
            # L2 prefix cache entries stay live and must not be wiped.
            skip_host.add("unified_host_storage")
        if skip_host:
            self._executor.token_to_kv_pool.clear_kv_buffers(
                freshly_restored_host_regions=frozenset(skip_host)
            )
        else:
            self._executor.token_to_kv_pool.clear_kv_buffers()

    def finish_kv_resume(
        self,
        *,
        synchronize_before_registration: bool,
        freshly_restored_host_regions: AbstractSet[str] = frozenset(),
    ) -> None:
        """Repair the KV arena after a memory-saver wake re-maps its storage.

        The target and draft share an arena. Restore its contents before
        registering the new physical pages with the PD transfer engine.
        """
        self._last_restored_host_regions = set()
        self.settle()
        self._restore_kv_contents(
            freshly_restored_host_regions=freshly_restored_host_regions
        )
        if self._kv_transfer is not None:
            if synchronize_before_registration:
                # NPU transfer registration can expose pages without ordering
                # against the stream that cleared them.
                self._executor.device_module.synchronize()
            self._kv_transfer.restore_cache_registration()
        if self._weight_memory is not None:
            self._weight_memory.mark_kv_resumed()

    @allow_host_sync("drain device work and release communication workspaces")
    def suspend_nccl(self) -> None:
        """Release registered communication owners and DP workspaces before suspending NCCL."""
        self.synchronize()
        if not self._comm_workspaces_released:
            executor = self._executor
            if self._released_dp_projections is not None:
                owners = self._released_comm_owners
                projections = self._released_dp_projections
                rebuild_graphs = True
            else:
                owners = comm_lifecycle_owners()
                projections = tuple(
                    (runner, capacity)
                    for runner in (executor.model_runner, executor.draft_model_runner)
                    if runner is not None
                    if (capacity := runner.dp_linear_max_tokens) is not None
                )
                rebuild_graphs = _any_rank(bool(projections or owners))
            if rebuild_graphs:
                self._released_dp_projections = projections
                self._released_comm_owners = owners
                # A peer with live graphs cannot safely join collective owner hooks.
                graph_errors: list[Exception] = []
                _collect_lifecycle_error(executor.release_graphs, graph_errors)
                _raise_lifecycle_errors(
                    "graph release", graph_errors, _any_rank(bool(graph_errors))
                )
                owner_errors: list[Exception] = []
                for owner in owners:
                    _collect_lifecycle_error(owner.release, owner_errors)
                _raise_lifecycle_errors(
                    "release", owner_errors, _any_rank(bool(owner_errors))
                )
                # Coordinated retry ends here: projection release cannot retry rank-locally.
                for runner, _ in projections:
                    runner.release_dp_linear_communication()
                self._comm_workspaces_released = True
        suspend_nccl_communicators()
        self.empty_cache()
        if self._forward_device.type == "cuda" and torch.version.hip is None:
            self._awake_cuda_stack_limit = trim_cuda_stack()

    def resume_nccl(self) -> None:
        """Restore the NCCL communicators suspended by :meth:`suspend_nccl`."""
        self.settle()
        if self._awake_cuda_stack_limit is not None:
            restore_cuda_stack(self._awake_cuda_stack_limit)
            self._awake_cuda_stack_limit = None
        resume_nccl_communicators()

    def _suspend_layerwise_publication(self) -> contextlib.AbstractContextManager[None]:
        # Only live batches have host reservations. Keep the counter bound so
        # dummy forwards still select the layerwise attention breaks on recapture.
        if self._role is DeviceRole.PD_PREFILL:
            counter = self._executor.attn_backend.step_counter
            if counter is not None:
                return counter.suspend_publication()
        return contextlib.nullcontext()

    def finish_memory_resume(self) -> None:
        """Restore registered communication owners and DP workspaces before graph capture."""
        if self._released_dp_projections is None:
            return
        from tokenspeed.runtime.execution.memory_delta import NULL_MEMORY_DELTA_OBSERVER

        with allow_host_sync("restore DP projection workspaces and CUDA graphs"):
            owner_errors: list[Exception] = []
            for index, owner in enumerate(self._released_comm_owners):
                stage = memory_resume_stage(f"owner[{index}].{type(owner).__name__}")
                _collect_lifecycle_error(stage(owner.restore), owner_errors)
            with memory_resume_stage("owner_agreement"):
                _raise_lifecycle_errors(
                    "restore", owner_errors, _any_rank(bool(owner_errors))
                )
            # Coordinated retry ends here: projection setup and capture cannot retry rank-locally.
            for index, (runner, capacity) in enumerate(self._released_dp_projections):
                with memory_resume_stage(f"dp_projection[{index}]"):
                    runner.prepare_dp_linear_communication(capacity)
            with (
                memory_resume_stage("graph_capture"),
                torch.random.fork_rng(devices=[self._forward_device.index]),
                self._suspend_layerwise_publication(),
            ):
                self._executor.forget_served_inputs()
                self._executor.capture_graphs(
                    entries=None, observer=NULL_MEMORY_DELTA_OBSERVER
                )
        self._released_dp_projections = None
        self._released_comm_owners = ()
        self._comm_workspaces_released = False

    def run_remote_prefill_landing(
        self,
        candidate_info: tuple[int, list[int], bytes | None] | None,
        remote_cache_slot: int | None,
    ) -> None:
        """Apply a completed remote prefill's device-side effects, in order.

        Candidates and q must land before the first verify reads the slot.

        Args:
            candidate_info: The slot, candidate IDs and optional dense q.
            remote_cache_slot: The slot to arm for first-decode hydration, or
                None when the request no longer needs one.
        """
        self.settle()
        executor = self._executor
        if candidate_info is not None:
            executor.write_remote_spec_candidate_ids(*candidate_info)
        if remote_cache_slot is not None:
            executor.mark_remote_cache_ready(remote_cache_slot)

    def reset_expert_load(self) -> None:
        """Zero the router's expert load counters, ordered against forwards.

        The counters are bumped on the execution stream by every forward's
        routing, so the reset rides that stream too: it lands after the
        forwards already issued and before the next one.
        """
        self.settle()
        placement = _recording_expert_placement()
        executor = self._executor
        with executor.device_module.stream(executor.execution_stream):
            placement.reset_load()

    def dump_expert_load(self, path: str) -> dict[str, torch.Tensor | int]:
        """Write this rank's expert load counted since the last reset to ``path``.

        The counters are read back on the forward thread (the one deliberate
        host wait) and saved unreduced, as this rank's record: its physical and
        logical counts, the placement that produced them and its EP rank.
        No collective runs here -- a profile stop reaches attention-DP
        workers independently, so a rank reducing inside the request would
        wait on a peer still synchronizing its round. The ranks' records are
        summed where they are consumed (``merge_expert_load_records``, which
        ``--init-expert-location <dir>`` applies).

        Args:
            path: Destination ``.pt`` file; parent directories are created.

        Returns:
            The saved record.
        """
        self.settle()
        placement = _recording_expert_placement()
        executor = self._executor
        with executor.device_module.stream(executor.execution_stream):
            with allow_host_sync("expert load dump"):
                physical = placement.physical_load.cpu()
                record = placement.load_record(physical)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(record, path)
        return record

    def snapshot_expert_load(self, *, draft: bool) -> ExpertLoadSnapshot:
        """Read this rank's sampled expert load and reset the window's counters.

        The online rebalance's recording window: the counters are copied to
        the host (the one deliberate host wait) and zeroed on the execution
        stream, behind the in-flight forward and ahead of the next one, so the
        boundary is exact at forward granularity. Rank-local like
        ``dump_expert_load``; the caller reduces the result over the EP group
        where that is needed (inside the same-round gate, never here).

        Args:
            draft: Read and reset the draft runner's counters when true, or
                the target's recording placement when false.

        Returns:
            Per-slot counts, the current placement and per-expert counts at dispatch.
        """
        self.settle()
        placement = (
            self._executor.draft_model_runner.expert_placement
            if draft
            else _recording_expert_placement()
        )
        executor = self._executor
        with executor.device_module.stream(executor.execution_stream):
            with allow_host_sync("expert load snapshot"):
                return placement.snapshot_load()

    def set_expert_recording(self, enabled: bool) -> None:
        """Toggle expert-load recording at the edges of a short window."""
        self.settle()
        executor = self._executor
        with executor.device_module.stream(executor.execution_stream):
            for runner in (executor.model_runner, executor.draft_model_runner):
                if runner is not None and runner.expert_location_updater is not None:
                    placement = runner.expert_placement
                    if enabled:
                        placement.reset_load()
                    placement.load_rows.recording_enabled.fill_(enabled)

    def apply_expert_placement(
        self,
        layer_ids: Sequence[int],
        new_rows: torch.Tensor,
        moves_by_layer: Mapping[int, SlotMoves],
        *,
        draft: bool,
    ) -> None:
        """Move one chunk of layers' expert weights and switch their routing tables.

        Runs inside the execution stream: the P2P over the EP group and the
        slot copies land behind the in-flight forward, each layer's tables
        switch right after its slots, and the next forward is enqueued after
        the whole chunk. The stream is synchronized at the
        end -- a deliberate, low-rate host wait like ``update_weights`` -- so a
        P2P failure surfaces in this call rather than in a later forward.

        Args:
            layer_ids: The chunk's layers.
            new_rows: ``[len(layer_ids), num_physical]`` host rows of the
                committed placement.
            moves_by_layer: This rank's ``SlotMoves`` per layer.
            draft: Apply the chunk to the draft runner when true or the target
                runner when false. Layer IDs are relative to that runner.

        Raises:
            RuntimeError: The server did not start with ``--enable-eplb``.
        """
        self.settle()
        runner = (
            self._executor.draft_model_runner if draft else self._executor.model_runner
        )
        updater = runner.expert_location_updater
        if updater is None:
            raise RuntimeError(
                "expert placement updates need the server to start with --enable-eplb"
            )
        executor = self._executor
        with executor.device_module.stream(executor.execution_stream):
            updater.apply(layer_ids, new_rows, moves_by_layer)
            with allow_host_sync("expert placement chunk"):
                executor.execution_stream.synchronize()

    def check_weight_update(self, req) -> tuple[bool, str]:
        """Check a weight load's local prerequisites without changing anything.

        The control plane MIN-reduces this result over the replica before any
        rank runs a loader, so a rank that would refuse never strands a ready
        peer inside a loading collective, and a refusal leaves every rank's
        weights untouched.

        Args:
            req: A weight-load request (disk, distributed or Mooncake).

        Returns:
            ``(ready, message)``; the message explains a refusal.

        Raises:
            TypeError: Not a weight-load request.
        """
        from tokenspeed.runtime.engine.io_struct import (
            UpdateWeightFromDiskReqInput,
            UpdateWeightsFromDistributedReqInput,
            UpdateWeightsFromMooncakeReqInput,
        )
        from tokenspeed.runtime.execution.model_update import MODEL_UPDATER_REQUIRED
        from tokenspeed.runtime.models.base.weight_update import (
            complete_weight_update_names,
            weight_update_causal_lms,
        )

        if type(req) not in (
            UpdateWeightFromDiskReqInput,
            UpdateWeightsFromDistributedReqInput,
            UpdateWeightsFromMooncakeReqInput,
        ):
            raise TypeError(f"unsupported weight-load request {type(req).__name__}")
        controllers = self._peer_weight_controllers()
        if controllers:
            if type(req) is UpdateWeightsFromDistributedReqInput:
                return (
                    False,
                    "Peer expert weights do not support distributed broadcast updates",
                )
            if any(controller.released for controller in controllers):
                return False, "Resume weight storage before updating"
            if any(not controller.owned_updates_enabled for controller in controllers):
                return (
                    False,
                    "Peer expert weights are immutable for this model; "
                    "restart to change the checkpoint",
                )
        if (
            type(req) is UpdateWeightsFromMooncakeReqInput
            and self._executor.model_runner.model_update is None
        ):
            return False, MODEL_UPDATER_REQUIRED
        models = (
            self._mooncake_update_models()
            if type(req) is UpdateWeightsFromMooncakeReqInput
            else [self._executor.model_runner.model]
        )
        for model in models:
            for causal_lm in weight_update_causal_lms(model):
                reason = causal_lm.weight_update_rejection(
                    distributed=type(req) is UpdateWeightsFromDistributedReqInput
                )
                if reason is not None:
                    return False, reason
        state = self._weight_memory
        if state is None:
            return True, "ready for weight update"
        if (
            type(req) is UpdateWeightFromDiskReqInput
            and self._rebuild_peer_geometry is not None
            and self._executor.model_runner.server_args.model_update_config is not None
        ):
            return (
                False,
                "Remappable peers configured with Model Updater require a WeightStore load",
            )
        if (
            state.policy == "discard"
            and type(req) is not UpdateWeightsFromMooncakeReqInput
            and type(req) not in self._additional_discard_reload_types
        ):
            return False, "Discard policy requires a complete Model Updater SDK update"
        try:
            state.check_update()
            if type(req) is UpdateWeightFromDiskReqInput:
                self._executor.model_runner.check_disk_reloadable(req.model_path)
            if (
                state.policy == "cpu_backup"
                and self._rebuild_peer_geometry is not None
                and type(req) is not UpdateWeightsFromDistributedReqInput
            ):
                # Peer identity can advance only after a complete replacement.
                # Refuse an unsupported model while the old weights and KV are valid.
                for model in models:
                    complete_weight_update_names(model)
        except Exception as exc:
            return False, str(exc)
        return True, "ready for weight update"

    def update_weights(self, req) -> tuple[bool, str]:
        """Apply one in-place RL weight-sync request, ordered against forwards.

        Type-dispatched on the request — join the trainer's NCCL group,
        receive and apply one broadcast, read one committed version from the
        Mooncake weight store, reload a checkpoint from disk, or tear the group
        down. One entry point because
        it is one capability: rewriting model parameters in place, which must
        be ordered against forwards rather than raced with them.

        Args:
            req: An ``io_struct`` weight-update request.

        Returns:
            ``(ok, message)`` from the model runner.

        Raises:
            TypeError: Not a weight-update request.
        """
        from tokenspeed.runtime.engine.io_struct import (
            DestroyWeightsUpdateGroupReqInput,
            InitWeightsUpdateGroupReqInput,
            UpdateWeightFromDiskReqInput,
            UpdateWeightsFromDistributedReqInput,
            UpdateWeightsFromMooncakeReqInput,
        )

        self.settle()
        runner = self._executor.model_runner
        handlers = {
            InitWeightsUpdateGroupReqInput: runner.init_weights_update_group,
            UpdateWeightsFromDistributedReqInput: (
                runner.update_weights_from_distributed
            ),
            UpdateWeightsFromMooncakeReqInput: (
                lambda req: runner.update_weights_from_mooncake(
                    req.version,
                    self._mooncake_update_models(),
                    require_complete=require_complete,
                    snapshot=req.snapshot,
                )
            ),
            DestroyWeightsUpdateGroupReqInput: runner.destroy_weights_update_group,
            UpdateWeightFromDiskReqInput: runner.update_weights_from_disk,
        }
        handler = handlers.get(type(req))
        if handler is None:
            raise TypeError(f"unsupported weight-update request {type(req).__name__}")
        loads_weights = type(req) in (
            UpdateWeightsFromDistributedReqInput,
            UpdateWeightsFromMooncakeReqInput,
            UpdateWeightFromDiskReqInput,
        )

        state = self._weight_memory
        require_complete = False
        if loads_weights:
            # The control plane already agreed these prerequisites across the
            # replica; re-checking keeps a direct caller from loading unchecked.
            ready, message = self.check_weight_update(req)
            if not ready:
                return False, message
            if state is not None:
                require_complete = state.begin_update()
        try:
            result = handler(req)
            if loads_weights and result[0] and self._executor.drafter is not None:
                self._executor.drafter.on_target_weights_updated()
            if loads_weights and state is not None:
                state.finish_update(success=bool(result[0]))
            return result
        except Exception as exc:
            # The reply carries only the message; keep the traceback that
            # explains a failed (and, under the memory saver, poisoning) load.
            logger.exception(f"weight operation {type(req).__name__} failed")
            if loads_weights and state is not None and state.updating:
                state.finish_update(success=False)
            return False, str(exc)

    def reload_forward(self, req) -> tuple[bool, str]:
        """Reload edited forward code with every peer, warm its kernels and recapture the graphs (``ReloadForwardReqInput``)."""
        if self._forward_reloader is None:
            return False, (
                "forward reload is off: it is a development operation; start the "
                "server with --allow-reload-forward"
            )
        self.settle()
        executor = self._executor
        server_args = executor.model_runner.server_args
        # Startup warmed and captured from clean dummy inputs; serving left its own in them.
        executor.forget_served_inputs()

        def warm() -> None:
            with current_platform().restore_stack_limit():
                executor.autotune(keep_loaded_tactics=True)

        def recapture() -> None:
            # A rollback's recapture follows a failed capture, which left its own dummy inputs.
            executor.forget_served_inputs()
            recapture_graphs(executor, server_args)

        def retire_native() -> None:
            from tokenspeed_kernel.native_reload import release_inactive_native_builds

            release_inactive_native_builds()

        with (
            allow_host_sync("a forward reload warms kernels and captures graphs"),
            self._suspend_layerwise_publication(),
            preserve_expert_load_for_warmup(
                _warmup_expert_placements(executor), executor.execution_stream
            ),
        ):
            return self._forward_reloader.reload(
                req.modules,
                warm=warm,
                recapture=recapture,
                retire_native=retire_native,
            )

    def commit_weight_update(self, success: bool) -> None:
        """Apply the replica-wide result before KV wake or another forward."""
        if self._weight_memory is not None:
            self._weight_memory.commit_update(success)
        if success and self._rebuild_peer_geometry is not None:
            runner = self._executor.model_runner
            if runner.server_args.model_update_config is not None:
                runner.peer_checkpoint_id = None
            else:
                # Enter the forward group only after the Host agreed the load succeeded.
                runner.agree_peer_checkpoint_id()

    def _mooncake_update_models(self) -> list:
        """The modules a Mooncake update streams into, target first.

        ``--model-update-draft-weights refresh`` adds the speculative draft
        model when one is loaded; ``retain`` keeps the draft's weights.
        """
        runner = self._executor.model_runner
        models = [runner.model]
        draft_runner = self._executor.draft_model_runner
        if (
            runner.server_args.model_update_draft_weights == "refresh"
            and draft_runner is not None
        ):
            models.append(draft_runner.model)
        return models


def _recording_expert_placement():
    placement = get_global_expert_location_metadata()
    if placement is None or placement.physical_load is None:
        raise RuntimeError(
            "expert load is not being recorded; start the server with "
            "--expert-distribution-recorder-mode stat"
        )
    return placement


def _warmup_expert_placements(
    executor: ModelExecutor,
) -> tuple[ExpertLocationMetadata, ...]:
    """Placements whose load counters a synthetic forward can change."""
    target = get_global_expert_location_metadata()
    if target is None or target.physical_load is None:
        return ()
    draft = executor.draft_model_runner
    if draft is not None and draft.expert_placement is not None:
        return target, draft.expert_placement
    return (target,)


def start_expert_load_window(executor: ModelExecutor) -> None:
    """Clear startup routes and open the first serving window.

    Autotune, warm-up and graph capture route tokens through the MoE layers,
    and none of that is traffic: the first window a rebalance
    (``--enable-eplb``) or an ``EXPERT_LOAD`` profile sees must start at the
    first served forward. The device is drained first so no startup kernel
    is still bumping the counters, then the reset rides the execution stream
    like the serving-time resets. A no-op without load recording.
    """
    placements = _warmup_expert_placements(executor)
    if not placements:
        return
    executor.device_module.synchronize()
    with executor.device_module.stream(executor.execution_stream):
        for placement in placements:
            placement.reset_load()
            if placement.load_rows.recording_enabled is not None:
                placement.load_rows.recording_enabled.fill_(True)


def arm_data_plane_sync_debug(device: str) -> None:
    """Arm torch's sync-debug mode for the serving phase; it cannot be off.

    Startup synchronizes on purpose -- weight loading, tuning, graph capture,
    the PD transfer and L2 executor builders, the EPD receive's NCCL
    warm-up in the rank's bootstrap -- so the rank arms the mode as its
    very last step before serving. It is process-wide:
    the control plane's ``copy_event.synchronize()`` and non-blocking D2H
    copies are not flagged, so what it reports is exactly the host
    synchronization that serializes the data plane against the step in
    flight -- ``.cpu()``, ``.item()``, ``.tolist()``, ``bool(tensor)``,
    ``nonzero``, pageable host<->device copies, ``stream.synchronize()``.
    ``TOKENSPEED_DATA_PLANE_SYNC_DEBUG`` picks whether a report warns or
    raises.
    """
    mode = envs.TOKENSPEED_DATA_PLANE_SYNC_DEBUG.get()
    if mode not in ("warn", "error"):
        raise ValueError(
            f"TOKENSPEED_DATA_PLANE_SYNC_DEBUG must be warn or error, got {mode!r}; "
            "the data-plane sync check cannot be disabled"
        )
    if torch.device(device).type != "cuda":
        logger.info(
            f"Data-plane sync check unavailable on {device!s}: sync-debug mode "
            "is a CUDA facility"
        )
        return
    torch.cuda.set_sync_debug_mode(mode)
    logger.info(
        f"Data-plane sync debug armed ({mode!s}): host synchronizations on the "
        "serving path are reported"
    )


def _forward_reloader(server_args: ServerArgs, global_rank: int) -> ForwardReloader:
    """The development reloader, planning on the first rank of the world group."""
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )
    from tokenspeed.runtime.execution.forward_reload import ForwardReloader

    mapping = server_args.mapping
    world = mapping.world_group
    planner_rank = world[0] if world else global_rank
    if global_rank == planner_rank:
        logger.warning(
            "--allow-reload-forward: development mode, the reload_forward control "
            "call re-executes edited code in this server; never use it in production"
        )
    return ForwardReloader(
        group=(
            pg_manager.get_process_group("gloo", world)
            if mapping.world_size > 1
            else None
        ),
        planner_rank=planner_rank,
        is_planner=global_rank == planner_rank,
    )


def _check_prefill_graph_startup(
    prefill_graph: PrefillGraph,
    server_args: ServerArgs,
    model_config: ModelConfig,
    prefill_archive: GraphArchive | None,
) -> None:
    """Choose the collective from instance-wide facts, never a rank's local graph settings."""
    from tokenspeed.runtime.execution.prefill_graph import (
        check_rank_uniform_prefill_plan,
        check_rank_uniform_prefill_warmups,
    )

    role = server_args.disaggregation_mode
    if role == "prefill" or (role == "null" and model_config.dsa_padded_prefill_replay):
        check_rank_uniform_prefill_plan(prefill_graph, server_args, prefill_archive)
    elif role == "null" and server_args.mapping.world_size > 1:
        # Even without collectives at eager breaks, warmup forwards can issue them.
        check_rank_uniform_prefill_warmups(prefill_graph, server_args, prefill_archive)


def _warm_rebound_draft(executor, server_args: ServerArgs, *, has_draft: bool) -> None:
    """Initialize the BLAS handle of the DFlash draft's auxiliary stream, which a rebind recreates, before capture."""
    if (
        has_draft
        and server_args.speculative_algorithm == "DFLASH"
        and not executor.config.prefill_only
    ):
        with torch.no_grad():
            executor.forward_step.warmup_decode_path(
                batch_sizes=(1,), graph_phase=False
            )


def _capture_serving_graphs(
    executor, server_args: ServerArgs, *, prefill_archive: GraphArchive | None = None
) -> None:
    """Capture serving graphs. Only the initial boot supplies an archive."""
    from tokenspeed.runtime.execution.memory_delta import NULL_MEMORY_DELTA_OBSERVER
    from tokenspeed.runtime.utils import set_random_seed

    executor.capture_graphs(
        entries=None,
        observer=NULL_MEMORY_DELTA_OBSERVER,
        prefill_archive=prefill_archive,
    )
    if executor.drafter is not None:
        with startup_phase("drafter.profile"):
            executor.drafter.profile_startup(executor)
    # Release unused startup blocks; live graph pools retain their addresses.
    device_module = torch.get_device_module(server_args.device)
    before = device_module.memory_reserved() - device_module.memory_allocated()
    device_module.empty_cache()
    after = device_module.memory_reserved() - device_module.memory_allocated()
    logger.info(
        f"post-capture allocator cache: {before / 2**30:.2f} -> "
        f"{after / 2**30:.2f} GiB"
    )
    # Tuning and capture draw from the generator; this is the state startup leaves.
    set_random_seed(48)


def recapture_graphs(executor, server_args: ServerArgs) -> None:
    """Drop the graphs and rebuild their owners on the bound pools, then capture again as startup does after its rebind."""
    executor.release_graphs()
    torch.get_device_module(server_args.device).empty_cache()
    executor.set_cache_pool(executor.token_to_kv_pool, executor.draft_token_to_kv_pool)
    _warm_rebound_draft(
        executor, server_args, has_draft=executor.draft_model_runner is not None
    )
    _capture_serving_graphs(executor, server_args)


def _cudagraph_probe_refusal(server_args: ServerArgs) -> str | None:
    """Why this boot cannot use a probe, or None when it can.

    ``enforce_eager`` captures nothing to measure.
    """
    if server_args.disable_cudagraph_memory_reserve:
        return "--disable-cudagraph-memory-reserve is set"
    if server_args.enforce_eager:
        return "--enforce-eager captures no graphs"
    if server_args.enable_memory_saver:
        # torch_memory_saver 0.0.9 cannot dispose a tagged graph pool and then
        # capture again: empty_cache in the next capture fails with an invalid
        # CUDA free. Keep the serving capture, without a throwaway probe.
        return "memory saver cannot discard a tagged CUDA-graph probe pool"
    return None


@dataclass(frozen=True)
class PoolViews:
    """What the boot derives from one bound pool."""

    token_to_kv_pool: CachePool
    draft_token_to_kv_pool: CachePool | None
    cache_geometry: SchedulerCacheGeometry
    cache_groups: list


def pool_views(attention: AttentionBuild) -> PoolViews:
    """Derive all four together, from the pool the caller was handed.

    A rebind that refreshes the pools but leaves the scheduler geometry on the
    probe arena admits against a handful of blocks while the pool holds
    thousands, and fails at serving rather than at boot. Named fields rather
    than a tuple: positional unpacking makes transposing target and draft, or
    binding a geometry to the wrong name, invisible at the call site.
    """
    from tokenspeed.runtime.engine.scheduler_utils import (
        pool_to_cache_groups,
        scheduler_cache_geometry_from_pool,
    )

    pool = attention.token_to_kv_pool
    cache_groups = pool_to_cache_groups(pool)
    # The State groups whose decode state the backend commits to the live
    # block only at a request's end or a retraction: the scheduler lists a
    # retraction victim's live blocks there for the fold, and withholds the
    # endpoints it publishes from peers until the data plane acknowledges it.
    deferred = attention.attn_backend.deferred_decode_state_groups()
    for group in cache_groups:
        group.deferred_decode_state = group.group_id in deferred
    return PoolViews(
        token_to_kv_pool=pool,
        draft_token_to_kv_pool=attention.draft_token_to_kv_pool,
        cache_geometry=scheduler_cache_geometry_from_pool(pool),
        cache_groups=cache_groups,
    )


def _rebind_under_reserve(
    executor: ModelExecutor,
    build_components: Callable[..., AttentionBuild],
    server_args: ServerArgs,
    gpu_id: int,
    probe: AttentionBuild,
    requested_backends: tuple[str | None, str | None],
    *,
    startup_resident_bytes: int,
) -> tuple[AttentionBuild, PoolViews]:
    """Rebuild the real pool under the probe's reserve, and its views with it.

    Returned together so no caller can pair the rebuilt pool with views still
    derived from the probe arena. The probe build wrote its backend resolution
    into ``server_args``; the rebuild resolves again from the operator's
    ``requested_backends``, so both builds pick the same backend and geometry.
    """
    from tokenspeed.runtime.execution.cudagraph_memory import reserve_and_rebind

    server_args.attention_backend, server_args.drafter_attention_backend = (
        requested_backends
    )
    attention = reserve_and_rebind(
        executor,
        build_components,
        server_args,
        gpu_id,
        profiled_cache_bytes=probe.profiled_cache_bytes,
        startup_resident_bytes=startup_resident_bytes,
    )
    return attention, pool_views(attention)


def probe_arena_floor(
    server_args: ServerArgs,
    model_config: ModelConfig,
    max_forward_tokens: int,
    *,
    decoder_rows_per_request: int | None,
) -> int:
    """Parent blocks a probe arena needs for the widest row the boot fabricates.

    The resolved prefill-graph ceiling and the request capacities determine
    how many rows a prefill fabricates. Budget for the widest indexed GDN
    capture because the selected scan's indexing support is resolved when
    the backend binds its state pool.
    A narrowing model's decoder ladder (``decoder_rows_per_request`` is its
    ``max_decoder_rows_per_request``, None for other models) fabricates one
    request per decoder window of a bucket within the forward's token budget,
    and never more than ``max_num_seqs``. A chain drafter records its extend
    rounds' decode steps, and a block drafter its block draft, at every request
    count up to ``EXTEND_DECODE_MAX_REQUESTS``, and never more than
    ``max_num_seqs``.
    """
    from tokenspeed.runtime.execution.cudagraph_memory import probe_arena_parent_blocks
    from tokenspeed.runtime.execution.drafter.base import EXTEND_DECODE_MAX_REQUESTS
    from tokenspeed.runtime.execution.model_executor import (
        _resolve_prefill_graph_max_tokens,
    )
    from tokenspeed.runtime.execution.prefill_graph import (
        PREFILL_DEFAULT_CAPTURE_REQUESTS,
        prefill_token_bucket_ceiling,
    )
    from tokenspeed.runtime.layers.attention.registry import (
        resolve_model_linear_attention,
    )
    from tokenspeed.runtime.utils.server_args import EXTEND_GRAPH_SPEC_ALGORITHMS

    prefill_graph_tokens = _resolve_prefill_graph_max_tokens(server_args)
    tokens = max(max_forward_tokens, prefill_graph_tokens)
    capture_batch_sizes = server_args.prefill_graph_capture_batch_sizes
    if capture_batch_sizes is None:
        default_requests = PREFILL_DEFAULT_CAPTURE_REQUESTS
        if (
            resolve_model_linear_attention(model_config) == "gdn"
            and prefill_graph_tokens > 0
            and not server_args.disable_prefill_graph
            and decoder_rows_per_request is None
            and server_args.mapping.attn.dp_size == 1
        ):
            default_requests = prefill_token_bucket_ceiling(
                prefill_graph_tokens, server_args.chunked_prefill_size
            )
        capture_batch_sizes = [min(default_requests, server_args.max_num_seqs)]
    return probe_arena_parent_blocks(
        max_forward_tokens=tokens,
        context_len=model_config.context_len,
        capture_batch_sizes=capture_batch_sizes,
        decoder_requests=(
            0
            if decoder_rows_per_request is None
            else min(-(-tokens // decoder_rows_per_request), server_args.max_num_seqs)
        ),
        drafter_requests=(
            min(server_args.max_num_seqs, EXTEND_DECODE_MAX_REQUESTS)
            if server_args.speculative_algorithm in EXTEND_GRAPH_SPEC_ALGORITHMS
            else 0
        ),
    )


def _can_use_cute_host_byte_ops(device: str | torch.device) -> bool:
    """Return whether CuTeDSL GPU-driven host byte range kernels are supported."""
    if torch.device(device).type != "cuda" or torch.version.hip is not None:
        return False
    try:
        return bool(current_platform().is_hopper_plus)
    except Exception:
        return False


def _drain_gpu_for_cpu_host_ops(executor, arena, l2, *, reason: str) -> None:
    """Drain GPU writers/readers before mutating HostCacheStorage on CPU."""
    with allow_host_sync(reason):
        executor.execution_stream.synchronize()
        if arena is not None:
            arena.synchronize()
        for stream_name in ("write_stream", "load_stream"):
            stream = getattr(l2, stream_name, None)
            if stream is not None:
                stream.synchronize()


def _use_unified_snapshot_storage(
    *,
    unified_host_storage,
    enable_kvstore: bool,
    snapshot_pool: RetractionPoolRequest,
    huffman_config,
    shared_l2_config,
    release_snapshot_on_sleep: bool = False,
    release_host_cache_on_sleep: bool = False,
) -> bool:
    """Whether retraction snapshots share the unified HostPool instead of a separate pool."""
    if unified_host_storage is not None:
        return True
    return (
        enable_kvstore
        and not snapshot_pool.disabled
        and snapshot_pool.host_gb == 0
        and snapshot_pool.ratio is None
        and huffman_config is None
        and shared_l2_config is None
        and not (release_snapshot_on_sleep and not release_host_cache_on_sleep)
    )


def _compute_retraction_parent_reserve(
    *,
    host_cache_executor,
    snapshot_pool: RetractionPoolRequest,
    l2_tier: bool,
) -> int:
    """Compute HostPool parents reserved strictly for retraction snapshots."""
    if (
        host_cache_executor is None
        or not getattr(host_cache_executor, "unified_snapshot_storage", False)
        or snapshot_pool.disabled
        or host_cache_executor.host_storage is None
    ):
        return 0
    num_parents = int(host_cache_executor.host_storage.num_host_lcm_blocks)
    if num_parents <= 1:
        return 0
    needed = max(1, int(snapshot_pool.tail_lcm_blocks_per_request or 1))
    if not l2_tier:
        return min(needed, max(1, num_parents // 2), num_parents - 1)
    return min(needed, num_parents - 1)


def _warn_if_unified_host_kvstore_sizing_ignored(
    server_args, *, unified_host_storage
) -> None:
    """Warn if non-default --kvstore-size/--kvstore-ratio are ignored under unified HostPool."""
    if unified_host_storage is None:
        return
    from tokenspeed.runtime.utils.server_args import ServerArgs

    if (
        server_args.kvstore_size > 0
        or server_args.kvstore_ratio != ServerArgs.kvstore_ratio
    ):
        logger.warning(
            "Unified HostPool is active (sized from kv_offload_config['host_gb']); "
            "ignoring --kvstore-size=%s and --kvstore-ratio=%s.",
            server_args.kvstore_size,
            server_args.kvstore_ratio,
        )


def _retraction_pool_request(
    server_args,
    contract,
    *,
    host_group_packing,
    max_batch_size: int,
    max_resident_requests: int,
    max_context_len: int,
    decode_input_tokens: int,
    overlap_schedule_depth: int,
    has_unified_host_storage: bool = False,
) -> RetractionPoolRequest:
    """The snapshot pool's knobs plus the tail unit a derived size counts in.

    The tail unit comes from the scheduler's own ``CapacityModel`` over the
    bound contract's groups, under the same limits the pool was sized for, so
    an image's tail is counted the way the scheduler will later claim it.
    Skipped (0) when the knobs settle the size without it.
    """
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.scheduler_bridge import (
        SchedulerLimits,
        capacity_model,
        scheduler_role,
    )

    tail_lcm_blocks = 0
    snapshots_disabled = (
        server_args.retraction_snapshot_host_gb == 0
        and server_args.retraction_snapshot_ratio == 0
    )
    needs_l2_tail = (
        server_args.enable_kvstore
        and not snapshots_disabled
        and (
            (has_unified_host_storage and bool(host_group_packing))
            or (
                server_args.retraction_snapshot_host_gb == 0
                and server_args.retraction_snapshot_ratio is None
            )
        )
    )
    needs_unified_no_l2_reserve = (
        has_unified_host_storage
        and not server_args.enable_kvstore
        and not snapshots_disabled
        and bool(host_group_packing)
    )
    if needs_l2_tail or needs_unified_no_l2_reserve:
        model = capacity_model(
            contract.group_specs,
            prefix_granularity=contract.prefix_granularity,
            virtual_packing=host_group_packing,
            limits=SchedulerLimits(
                role=scheduler_role(server_args.disaggregation_mode),
                max_batch_size=max_batch_size,
                max_resident_requests=max_resident_requests,
                max_scheduled_tokens=int(server_args.chunked_prefill_size),
                max_context_len=max_context_len,
                decode_input_tokens=decode_input_tokens,
                overlap_schedule_depth=overlap_schedule_depth,
                disable_prefix_cache=not server_args.enable_prefix_caching,
            ),
            independent_group_ids=tuple(contract.independent_group_ids),
        )
        if needs_l2_tail:
            tail_lcm_blocks = tail_lcm_blocks_per_request(
                model, contract.group_specs, max_context_len
            )
        else:
            # With L2 off on unified HostPool, every Device-primary group's full
            # single-request pages must fit in the retraction reserve (CapacityModel
            # skips primary_tier=Host groups automatically).
            worst_case = model.single_request_group_pages(max_context_len)
            tail_lcm_blocks = int(
                model.lcm_blocks_needed_for([max(1, int(p)) for p in worst_case])
            )
    return RetractionPoolRequest(
        host_gb=server_args.retraction_snapshot_host_gb,
        ratio=server_args.retraction_snapshot_ratio,
        max_retracted_requests=server_args.retraction_snapshot_max_requests,
        tail_lcm_blocks_per_request=tail_lcm_blocks,
    )


def _uses_cooperative_mega_moe(server_args: ServerArgs) -> bool:
    """Check whether target or draft MoE runs cooperative all-SM kernels.

    Covers CUDA MegaMoE and AMD Gluon Petit MegaMoE, whose persistent all-SM
    kernels synchronize across the whole grid and cannot share compute units
    with concurrent L2 transfer streams.

    Args:
        server_args: Parsed server arguments selecting the MoE backends.

    Returns:
        True when target or draft MoE uses a cooperative MegaMoE backend.
    """
    from tokenspeed.runtime.layers.moe.utils import MoeBackend

    backends = [MoeBackend(server_args.moe_backend)]
    if server_args.draft_moe_backend is not None:
        backends.append(MoeBackend(server_args.draft_moe_backend))
    return any(
        backend.is_mega_moe() or backend.is_gluon_petit() for backend in backends
    )


def build_device_side(
    *,
    server_args,
    prefill_archive: GraphArchive | None = None,
    model_config,
    draft_model_config,
    gpu_id: int,
    global_rank: int,
    attn_tp_rank: int,
    min_per_gpu_mem,
    overlap_schedule_depth: int,
    decode_input_tokens: int,
    max_batch_size: int,
    max_resident_requests: int,
    kv_transfer_builder,
    peer_outbox,
    shared_l2_handle,
    host_l2_allocator: HostL2Allocator | None,
) -> DeviceBuild:
    """Construct the whole device side and return the three views of it.

    The model runners, attention backends, KV pools and executor are locals
    of this function and never leave it. What comes back is split by how long
    the caller may hold it: specs it may keep forever, the transfer peer's
    control face and the encoder-facts callable it consumes at startup, and
    the handle it runs with.

    The chain is linear and the order is load-bearing: the multimodal runtime
    and persistent communication buffers must be prepared after weights are
    loaded and before ``create_attn_components`` profiles memory for the KV
    budget (the EPD receive pool, which the rank's bootstrap allocates later,
    is left out of that budget instead).

    Args:
        server_args: Parsed server arguments.
        model_config: The target model's config.
        draft_model_config: The draft model's config, or None.
        gpu_id: Local device index.
        global_rank: This worker's global rank.
        attn_tp_rank: Attention-TP rank; only rank 0 logs the memory
            breakdown.
        min_per_gpu_mem: Free-memory floor from distributed init, used to
            size the KV budget.
        overlap_schedule_depth: Decode KV reservation depth.
        decode_input_tokens: Tokens each decode step feeds per request.
        max_batch_size: Rank-local scheduler execution bound.
        max_resident_requests: Rank-local request-pool bound. Null row 0 and
            the graph-padding row sit outside the live range.
        kv_transfer_builder: Builds the PD transfer peer from the finished
            attention build, or returns None outside disaggregation: the
            host's ``build_host_peer`` (``pd/host_peer.py``), bound to the
            outbox its Rust peer reads.
        peer_outbox: With peer prefix sharing, the host's ``PeerOutbox``,
            which the handle tells when a plan's landings may be read (see
            ``cache/peer.py``); None without.
        shared_l2_handle: The host's shared L2 handle (``SharedL2Handle``),
            where a rank with ``--shared-l2-config`` starts its client of the
            pool's owner and hands over its loads (see
            ``cache/shared_l2/rank.py``); a rank without a pool leaves it
            unused.
        host_l2_allocator: Local pool selected at startup, or None for built-in allocation.

    Returns:
        A ``DeviceBuild``. No device object escapes except inside the
        handle; the specs hold none at all.
    """
    cache_observation_capacity = cache_observation_capacity_from_env(os.environ)
    # Imported here: these pull in the model/backend registries, which
    # import execution types — a module-level import would cycle.
    from tokenspeed.runtime.distributed.comm_ops import (
        prepare_all_reduce_runtime,
        prepare_broadcast,
        prepare_lamport_two_shot,
        prepare_quantized_allreduce,
        prepare_word_max,
        reserve_lamport_two_shot,
        reserve_quantized_allreduce,
    )
    from tokenspeed.runtime.distributed.utils import in_kernel_wait_timeout_ns
    from tokenspeed.runtime.engine.scheduler_utils import log_gpu_memory_summary
    from tokenspeed.runtime.execution.distributed_initializer import (
        DistributedConfig,
    )
    from tokenspeed.runtime.execution.drafter import needs_pd_draft_probs
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.factory import (
        ModelExecutorConfig,
        create_model_executor,
        create_model_runner,
    )
    from tokenspeed.runtime.execution.memory_delta import (
        NULL_MEMORY_DELTA_OBSERVER,
        DriverMemoryDeltaObserver,
    )
    from tokenspeed.runtime.execution.prefill_graph import narrowing_prefill_model
    from tokenspeed.runtime.execution.request_slots import RequestSlotLayout
    from tokenspeed.runtime.layers.attention.configs.base import resolve_dtype
    from tokenspeed.runtime.layers.attention.dcp.cache import (
        prepare_prefix_history_transport,
    )
    from tokenspeed.runtime.layers.attention.dcp.comm import (
        gather_group_value_weight,
        partials_merge_shape,
        prepare_decode_exchange,
        reserve_decode_exchange,
        streams_group_value_projection,
        takes_group_value_weight,
    )
    from tokenspeed.runtime.layers.attention.registry import (
        create_attn_components,
    )
    from tokenspeed.runtime.layers.logits_processor import prepare_logits_exchanges
    from tokenspeed.runtime.models.deepseek_v41_engram import RowShardedEngramEmbedding
    from tokenspeed.runtime.models.glm5 import GlmDsaSparseAttentionMixin
    from tokenspeed.runtime.sampling.backends.base import (
        padded_sampling_rows,
        verify_outputs_words,
    )

    target, draft = create_model_runner(
        server_args, model_config, draft_model_config, gpu_id, global_rank
    )
    drafter_impl = draft.drafter_impl if draft is not None else None

    def prepare_multimodal():
        with startup_phase("multimodal.init"):
            if server_args.disaggregation_mode in ("null", "prefill"):
                target.prepare_multimodal_runtime()

    # CDNA4 encoders share the fixed Iris heap with the language model.
    communication_first = current_platform().is_cdna4
    if not communication_first:
        prepare_multimodal()
    max_forward_tokens = (
        server_args.chunked_prefill_size
        if server_args.chunked_prefill_size > 0
        else server_args.max_prefill_tokens + server_args.max_model_len
    )
    max_forward_tokens = max(
        max_forward_tokens,
        max_batch_size * decode_input_tokens,
    )
    # The quantized fused all-reduce runs the target's fused norms and a
    # draft's, whose width may differ; each width gets its own state.
    quantized_allreduce_widths: set[int] = set()
    if server_args.allreduce_quantization != "none":
        quantized_allreduce_widths.add(model_config.hidden_size)
        if draft_model_config is not None:
            quantized_allreduce_widths.add(draft_model_config.hidden_size)
    # The KVP decode's DSA attentions (target and draft), and the most bytes
    # one of their exchanges lends per rank.
    kvp_group = tuple(server_args.mapping.attn.kvp_group)
    dsa_attentions = (
        [
            module
            for runner in (target, draft)
            if runner is not None
            for module in runner.model.modules()
            if isinstance(module, GlmDsaSparseAttentionMixin)
        ]
        if server_args.mapping.attn.has_kvp
        else []
    )
    kvp_pull_bytes = max(
        (
            attention.kvp_decode_exchange_bytes(max_batch_size * decode_input_tokens)
            for attention in dsa_attentions
        ),
        default=0,
    )
    # The groups whose decode all-reduces a model routes to the Lamport
    # two-shot (target and draft may share one), with the most elements one
    # carries. Every rank lists them in the same order.
    lamport_two_shots: dict[tuple[tuple[int, ...], torch.dtype], int] = {}
    for runner in (target, draft):
        if runner is not None:
            capacities = runner.lamport_two_shot_capacities(
                max_batch_size * decode_input_tokens
            )
            for group, numel in capacities.items():
                key = (group, runner.model_config.dtype)
                lamport_two_shots[key] = max(numel, lamport_two_shots.get(key, 0))
    with startup_phase("communication.prepare"):
        # The quantized fused all-reduce's mailboxes, the KVP decode's lent
        # exchange and the Lamport two-shots join the Iris heap, which the
        # preparations below create.
        for (group, dtype), numel in lamport_two_shots.items():
            reserve_lamport_two_shot(group, numel, dtype, backend=None)
        for hidden_size in sorted(quantized_allreduce_widths):
            reserve_quantized_allreduce(
                server_args.mapping.attn.tp_group,
                hidden_size,
                max_forward_tokens,
            )
        if server_args.mapping.attn.has_kvp:
            reserve_decode_exchange(kvp_group, pull_bytes=kvp_pull_bytes)
        target.prepare_communication_runtime(max_forward_tokens)
        if draft is not None:
            draft.prepare_communication_runtime(max_forward_tokens)
        # Persistent head exchange buffers must reduce the KV allocation budget.
        for runner in (target, draft):
            if runner is not None:
                prepare_logits_exchanges(
                    runner.model, max_tokens=max_batch_size * decode_input_tokens
                )
        if (
            draft is not None
            and drafter_impl is not None
            and issubclass(drafter_impl, BaseDrafter)
        ):
            drafter_impl.prepare_decode_projections(target, draft)
        prepare_prefix_history_transport(
            server_args,
            model_config,
            [runner.model for runner in (target, draft) if runner is not None],
            torch.device(server_args.device, gpu_id),
        )
        if server_args.mapping.attn.has_kvp:
            value_attentions = []
            for attention in dsa_attentions:
                weight = attention.owned_decode_value_weight()
                if weight is not None:
                    value_attentions.append((attention, weight))
            value_heads = {
                attention.num_local_heads for attention, _ in value_attentions
            }
            prepare_decode_exchange(
                kvp_group,
                (
                    server_args.distributed_timeout_seconds
                    if server_args.distributed_timeout_seconds is not None
                    else DistributedConfig.distributed_timeout_seconds
                ),
                value_heads=value_heads.pop() if len(value_heads) == 1 else None,
                merge_shape=partials_merge_shape(
                    dsa_attentions, resolve_dtype(server_args.kv_cache_dtype)
                ),
                decode_rows=max_batch_size * decode_input_tokens,
                # The DSA attentions' owned decode top-k gathers float words.
                float_words=bool(dsa_attentions),
                pull_bytes=kvp_pull_bytes,
                score_pull_bytes=max(
                    (
                        attention.kvp_score_pull_bytes(
                            max_batch_size * decode_input_tokens
                        )
                        for attention in dsa_attentions
                    ),
                    default=0,
                ),
            )
            streams = streams_group_value_projection(kvp_group)
            for attention, weight in value_attentions:
                attention.group_value_streams = streams
                if takes_group_value_weight(kvp_group, weight):
                    attention.group_value_weight = gather_group_value_weight(
                        weight, kvp_group, None
                    )
        # Large startup batches can select RCCL while a later prefix hit selects
        # Iris. Prepare that small-batch route before the serving sync guard.
        groups = server_args.mapping.all_reduce_groups
        prepare_all_reduce_runtime(groups, model_config.dtype, backend=None)
        if draft_model_config is not None:
            prepare_all_reduce_runtime(groups, draft_model_config.dtype, backend=None)
        # The two-shots join the ordinary states, before graph capture.
        for (group, dtype), numel in lamport_two_shots.items():
            if (
                prepare_lamport_two_shot(group, numel, dtype, backend=None)
                and global_rank == group[0]
            ):
                logger.info(
                    f"All-reduce group {group} reduces up to {numel} elements "
                    "through the Lamport two-shot"
                )
        # The fused all-reduce + norm launches past the exact kernels' rows
        # (CommManager.should_fuse), on the attention TP group: the same
        # ranks as the dense TP group of the final norms, since
        # resolve_communication turns the fusion off when their sizes
        # differ. A width the kernel does not serve fails here, not on the
        # first large prefill chunk.
        for hidden_size in sorted(quantized_allreduce_widths):
            prepare_quantized_allreduce(
                server_args.mapping.attn.tp_group,
                hidden_size,
                max_forward_tokens,
                server_args.allreduce_quantization,
            )
        # The greedy argmax over the vocab-sharded head (target and draft)
        # reduces one packed key per sampled row.
        prepare_word_max(
            server_args.mapping.lm_head.tp_group,
            max_batch_size * decode_input_tokens,
            backend=None,
        )
        # The sampler's packed verify outputs leave attention-TP rank 0 in one hop.
        if (
            len(server_args.mapping.attn.tp_group) > 1
            and not server_args.disable_sampling_tp_sync
        ):
            words = verify_outputs_words(
                padded_sampling_rows(
                    max_batch_size, len(server_args.mapping.attn.tp_group)
                ),
                decode_input_tokens,
            )
            pack_bytes = 4 * words
            # The capacity is a whole number of 16-byte LL units.
            cap_bytes = -(-pack_bytes // 16) * 16
            one_hop = prepare_broadcast(
                server_args.mapping.attn.tp_group,
                cap_bytes,
                in_kernel_wait_timeout_ns(server_args.distributed_timeout_seconds),
                backend=None,
            )
            if global_rank == server_args.mapping.attn.tp_group[0]:
                logger.info(
                    f"Attention TP group {server_args.mapping.attn.tp_group} "
                    f"broadcasts {pack_bytes} B of sampler outputs "
                    f"{'in one hop' if one_hop else 'through its collective'}"
                )
    if communication_first:
        prepare_multimodal()

    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )
    from tokenspeed.runtime.plugins.registry import (
        PostModelInitContext,
        get_post_model_init_hooks,
        get_post_profile_reserve_hooks,
    )

    hooks = get_post_model_init_hooks()
    if hooks:
        with startup_phase("model.post_init"):
            mapping = server_args.mapping
            context = PostModelInitContext(
                server_args=server_args,
                model_config=model_config,
                draft_model_config=draft_model_config,
                mapping=mapping,
                device=torch.device(server_args.device, gpu_id),
                world_cpu_group=(
                    pg_manager.get_process_group("gloo", mapping.world_group)
                    if mapping.world_size > 1
                    else None
                ),
            )
            for hook in hooks:
                hook(context)

    post_profile_bytes = recv_pool_bytes(server_args, model_config.is_multimodal_active)
    if post_profile_bytes:
        logger.info(
            f"KV cache budget leaves out the {post_profile_bytes / (1 << 30):.2f} GiB "
            "EPD receive pool (TOKENSPEED_EPD_RECV_POOL_SLOTS x "
            "TOKENSPEED_EPD_RECV_POOL_SLOT_MB)"
        )
    for hook_name, reserve_hook in get_post_profile_reserve_hooks():
        extra_bytes = reserve_hook(server_args, max_batch_size)
        if extra_bytes < 0:
            raise ValueError(
                f"Post-profile reserve hook {hook_name!r} returned negative bytes: {extra_bytes}"
            )
        if extra_bytes:
            post_profile_bytes += extra_bytes
            logger.info(
                f"KV cache budget leaves out {extra_bytes / (1 << 30):.2f} GiB "
                f"for plugin workspace ({hook_name})"
            )

    @startup_phase("kv.build")
    def build_components(
        *,
        graph_reserve_bytes: int,
        probe_batch_rows: int | None,
        profiled_cache_bytes: int | None,
        reuse_target_backend: AttentionBackend | None,
        reuse_draft_backend: AttentionBackend | None,
    ) -> AttentionBuild:
        return create_attn_components(
            server_args,
            model_config,
            gpu_id,
            global_rank,
            min_per_gpu_mem,
            server_args.enable_memory_saver,
            draft_model_config,
            decode_input_tokens=decode_input_tokens,
            overlap_schedule_depth=overlap_schedule_depth,
            graph_reserve_bytes=graph_reserve_bytes,
            post_profile_bytes=post_profile_bytes,
            probe_batch_rows=probe_batch_rows,
            profiled_cache_bytes=profiled_cache_bytes,
            reuse_target_backend=reuse_target_backend,
            reuse_draft_backend=reuse_draft_backend,
        )

    requested_backends = (
        server_args.attention_backend,
        server_args.drafter_attention_backend,
    )
    refusal = _cudagraph_probe_refusal(server_args)
    if refusal is not None:
        logger.info(
            f"CUDA-graph memory reserve off, startup residue unreserved: {refusal}"
        )
    probing = refusal is None
    narrowing = narrowing_prefill_model(target.model)
    attention = build_components(
        graph_reserve_bytes=0,
        probe_batch_rows=(
            probe_arena_floor(
                server_args,
                model_config,
                max_forward_tokens,
                decoder_rows_per_request=(
                    None
                    if narrowing is None
                    else narrowing.max_decoder_rows_per_request
                ),
            )
            if probing
            else None
        ),
        profiled_cache_bytes=None,
        reuse_target_backend=None,
        reuse_draft_backend=None,
    )
    views = pool_views(attention)

    # On CUDA, what startup keeps resident after the probe build joins the reserve.
    startup_memory = (
        DriverMemoryDeltaObserver(torch.get_device_module(server_args.device), gpu_id)
        if probing and current_platform().is_nvidia
        else NULL_MEMORY_DELTA_OBSERVER
    )
    with startup_memory.measure("startup"), startup_phase("executor.init"):
        executor = create_model_executor(
            server_args=server_args,
            config=ModelExecutorConfig.from_server_args(
                server_args=server_args,
                model_config=model_config,
                model=target.model,
                max_req_pool_size=RequestSlotLayout(max_resident_requests).padding,
                gpu_id=gpu_id,
                global_rank=global_rank,
                prefix_granularity=views.cache_geometry.prefix_granularity,
                overlap_schedule_depth=overlap_schedule_depth,
            ),
            model_runner=target,
            draft_model_runner=draft,
            attn_backend=attention.attn_backend,
            token_to_kv_pool=views.token_to_kv_pool,
            draft_attn_backend=attention.draft_attn_backend,
            draft_token_to_kv_pool=views.draft_token_to_kv_pool,
        )
    _check_prefill_graph_startup(
        executor.prefill_graph, server_args, model_config, prefill_archive
    )
    # Once per process, before the probe: a graph keeps its capture-time tactic.
    with (
        startup_memory.measure("startup"),
        startup_phase("kernels.autotune"),
        current_platform().restore_stack_limit(),
    ):
        executor.autotune(keep_loaded_tactics=False)
    if probing and current_platform().is_nvidia:
        # After empty_cache, reserved minus allocated is residue pinned by live buffers.
        device_module = torch.get_device_module(server_args.device)
        pinned = device_module.memory_reserved() - device_module.memory_allocated()
        logger.info(
            f"startup allocator cache after empty_cache: {pinned / 2**30:.2f} GiB"
        )
    if probing:
        # Consumers above keep the probe's: they read only block-count-invariant fields.
        with startup_phase("graph.probe_rebind"):
            attention, views = _rebind_under_reserve(
                executor,
                build_components,
                server_args,
                gpu_id,
                attention,
                requested_backends,
                startup_resident_bytes=sum(startup_memory.samples.get("startup", ())),
            )
        _warm_rebound_draft(executor, server_args, has_draft=draft is not None)
        if current_platform().is_amd:
            # Kernels warmed above read the probe's small KV arena. On AMD,
            # Triton keys a compilation on whether each tensor's storage fits
            # in 2 GB (buffer ops address it with 32-bit offsets), so a kernel
            # that specializes the arena's pointers does not serve the
            # full-size arena: without this, it compiles on its first live
            # batch instead, mid-serve. Kernels that do not specialize the
            # arena's pointers compile once and are not affected. Other
            # platforms' kernels do not key on the arena's size and skip the
            # second warm-up. Warm again on the final pools with the tactics
            # tuned above; tuning now would allocate workspaces outside the
            # reserve the rebind sized.
            with (
                startup_phase("kernels.rewarm"),
                current_platform().restore_stack_limit(),
            ):
                executor.warm_kernels()

    # The compact Host cache: the L2 prefix tier (--enable-kvstore), the
    # retraction snapshot pool (on by default on the roles that retract), or
    # both in one executor over the same field geometry. The executor is the
    # model executor's peer: it lays out the slot-state exporters the model
    # executor lists, so it is built after it. It is built before the graphs
    # are captured, over the final pools: a prefill graph's capture notes,
    # through the layerwise load trackers it registers on them, which layer
    # each captured segment's cache accesses reach, for its replays to wait
    # for (BreakableCapture.wait_before_segment).
    host_cache_executor = None
    host_cache = None
    host_tails = None
    host_plan = None
    huffman_config = None
    host_tail_packing = {}
    contract = views.token_to_kv_pool.arena.runtime_contract
    unified_host_storage = getattr(
        views.token_to_kv_pool.arena, "unified_host_storage", None
    )
    if unified_host_storage is not None:
        unsupported_unified = [
            flag
            for flag, active in (
                ("--shared-l2-config", server_args.shared_l2_config is not None),
                (
                    "--peer-prefix-port",
                    server_args.peer_prefix_port is not None or peer_outbox is not None,
                ),
                (
                    "--kvstore-storage-backend",
                    server_args.kvstore_storage_backend is not None,
                ),
                ("--disk-tier-paths", server_args.disk_tier_paths is not None),
            )
            if active
        ]
        if unsupported_unified:
            raise ValueError(
                "Unified HostPool cannot be combined with "
                f"{', '.join(unsupported_unified)}"
            )
    if server_args.enable_kvstore or peer_outbox is not None:
        from tokenspeed.runtime.cache.transfer.layout import (
            combine_cache_transfer_layouts,
        )

        layout = combine_cache_transfer_layouts(
            views.token_to_kv_pool.cache_transfer_layout(),
            (
                views.draft_token_to_kv_pool.cache_transfer_layout()
                if views.draft_token_to_kv_pool is not None
                else None
            ),
            group_ids=tuple(spec.group_id for spec in contract.group_specs),
        )
    if unified_host_storage is not None:
        shards = {spec.group_id: spec.shard_count for spec in contract.group_specs}
        host_tail_packing = {
            group_id: packing * shards[group_id]
            for group_id, packing in zip(
                unified_host_storage.group_ids,
                unified_host_storage.group_packing,
                strict=True,
            )
        }
    if server_args.enable_kvstore:
        from tokenspeed.runtime.cache.host_storage import HostCachePlan

        host_plan = HostCachePlan.build(
            layout,
            group_specs=contract.group_specs,
            block_alignment=host_block_alignment(server_args),
            host_primary_group_ids=(
                unified_host_storage.host_primary_group_ids
                if unified_host_storage is not None
                else ()
            ),
        )
        if unified_host_storage is None:
            host_tail_packing = {
                group.group_id: packing
                for group, packing in zip(
                    layout.groups, host_plan.virtual_packing, strict=True
                )
            }
        if server_args.kvstore_huffman_config is not None:
            from tokenspeed.runtime.cache.l2.huffman.config import HuffmanSettings

            huffman_config = HuffmanSettings.from_json(
                server_args.kvstore_huffman_config
            ).resolve(layout, contract.group_specs, parent_bytes=host_plan.parent_bytes)
    snapshot_pool = _retraction_pool_request(
        server_args,
        contract,
        host_group_packing=host_tail_packing,
        max_batch_size=max_batch_size,
        max_resident_requests=max_resident_requests,
        max_context_len=model_config.context_len + server_args.spec_context_pad,
        decode_input_tokens=decode_input_tokens,
        overlap_schedule_depth=overlap_schedule_depth,
        has_unified_host_storage=unified_host_storage is not None,
    )
    shared_l2_client_config = None
    if (
        server_args.has_host_tier
        or not snapshot_pool.disabled
        or unified_host_storage is not None
    ):
        from tokenspeed.runtime.distributed.process_group_manager import (
            process_group_manager as pg_manager,
        )

        # What the Host cache executor's side and a shared L2 pool both
        # read: the world's Gloo group, for their collectives, and the groups
        # whose checkpoints are coarser than a page, part of the identity L3
        # names its objects under and a pool admits its ranks by.
        cpu_group = (
            pg_manager.get_process_group("gloo", server_args.mapping.world_group)
            if server_args.mapping.world_size > 1
            else None
        )
    checkpoint_granularities = tuple(
        (spec.group_id, spec.checkpoint_granularity)
        for spec in contract.group_specs
        if spec.checkpoint_granularity is not None and spec.checkpoint_granularity > 1
    )
    if server_args.shared_l2_config is not None:
        from tokenspeed.runtime.cache.shared_l2.rank import join_shared_l2_pool

        # The pool is this rank's Host L2: the scheduler's Host tier is its
        # proxy and Host loads read it by RDMA, so its executor takes the
        # Host cache executor's place (no local Host bytes, no snapshot pool).
        shared_l2_client_config, host_cache_executor = join_shared_l2_pool(
            server_args,
            model_config,
            draft_model_config,
            device_pool=views.token_to_kv_pool,
            draft_pool=views.draft_token_to_kv_pool,
            cache_groups=views.cache_groups,
            prefix_granularity=views.cache_geometry.prefix_granularity,
            checkpoint_granularities=checkpoint_granularities,
            attention_backend_name=attention.attention_backend_name,
            draft_attention_backend_name=attention.draft_attention_backend_name,
            world_cpu_group=cpu_group,
            gpu_id=gpu_id,
            shared_l2_handle=shared_l2_handle,
        )
        if cache_observation_capacity > 0:
            # TODO: record the pool's loads in the engine host's loader, which
            # runs them. Until then a pool rank records no completed copy, so
            # its plans keep the loads in their unobserved form.
            logger.warning(
                "TOKENSPEED_CACHE_EVENT_LOG=1 logs no prefix_load_completed "
                "record on a shared L2 rank: the engine host runs its loads"
            )
            cache_observation_capacity = 0
    elif (
        server_args.enable_kvstore
        or not snapshot_pool.disabled
        or unified_host_storage is not None
    ):
        from tokenspeed.runtime.cache.l2.executor import HostCacheExecutor

        if server_args.kvstore_release_checkpoint_cache:
            from tokenspeed.runtime.cache.l2.executor import (
                release_checkpoint_file_cache,
            )

            configs = (
                [model_config]
                if draft_model_config is None
                else [model_config, draft_model_config]
            )
            release_checkpoint_file_cache(
                [config.model_path for config in configs],
                node_leader=(global_rank % server_args.mapping.nprocs_per_node == 0),
                cpu_group=cpu_group,
            )
        _warn_if_unified_host_kvstore_sizing_ignored(
            server_args, unified_host_storage=unified_host_storage
        )
        use_unified_snapshots = _use_unified_snapshot_storage(
            unified_host_storage=unified_host_storage,
            enable_kvstore=server_args.enable_kvstore,
            snapshot_pool=snapshot_pool,
            huffman_config=huffman_config,
            shared_l2_config=server_args.shared_l2_config,
            release_snapshot_on_sleep=server_args.release_snapshot_on_sleep,
            release_host_cache_on_sleep=server_args.release_host_cache_on_sleep,
        )
        host_cache_executor = HostCacheExecutor(
            views.token_to_kv_pool,
            draft_pool=views.draft_token_to_kv_pool,
            l2_tier=server_args.enable_kvstore,
            host_ratio=server_args.kvstore_ratio,
            host_size_gb=server_args.kvstore_size,
            host_register_chunk_bytes=int(
                server_args.kvstore_host_register_chunk_size * 1024**3
            ),
            host_register_serialize=server_args.kvstore_host_register_serialize,
            host_l2_allocator=host_l2_allocator,
            release_host_cache_on_sleep=server_args.release_host_cache_on_sleep,
            release_snapshot_on_sleep=server_args.release_snapshot_on_sleep,
            host_headroom_bytes=server_args.kvstore_host_headroom_gib * 1024**3,
            snapshot_pool=snapshot_pool,
            slot_state_exporters=executor.slot_state_exporters(),
            io_backend=server_args.kvstore_io_backend,
            block_alignment=host_block_alignment(server_args),
            attn_tp_rank=attn_tp_rank,
            kvp_rank=server_args.mapping.attn.kvp_rank,
            nprocs_per_node=server_args.mapping.nprocs_per_node,
            cache_observation_capacity=cache_observation_capacity,
            world_cpu_group=cpu_group,
            host_plan=host_plan,
            huffman_config=huffman_config,
            host_storage=unified_host_storage,
            unified_snapshot_storage=use_unified_snapshots,
            host_primary_group_ids=tuple(contract.independent_group_ids),
        )
        host_tails = host_cache_executor.host_tails
        if unified_host_storage is not None and hasattr(
            views.token_to_kv_pool.arena, "bind_host_cache_executor"
        ):
            views.token_to_kv_pool.arena.bind_host_cache_executor(host_cache_executor)
    elif attn_tp_rank == 0:
        # With an executor the line comes from its resolved sizing.
        logger.info(
            NO_POOL.describe(host_lcm_block_bytes=0, blob_bytes=0, l2_tier=False)
        )

    with startup_phase("graph.capture"):
        _capture_serving_graphs(executor, server_args, prefill_archive=prefill_archive)
        start_expert_load_window(executor)

    # Per-rank GPU memory breakdown (weights by group, KV/graph/non-torch).
    if attn_tp_rank == 0:
        draft_model = draft.model if draft is not None else None
        host_backed_parameter_ids: set[int] = set()
        for model in (target.model, draft_model):
            if model is None:
                continue
            for module in model.modules():
                if isinstance(module, RowShardedEngramEmbedding) and module.host_backed:
                    host_backed_parameter_ids.update(
                        (id(module.weight), id(module.scale))
                    )
        log_gpu_memory_summary(
            target.model,
            gpu_id,
            global_rank,
            logger,
            device=server_args.device,
            draft_model=draft_model,
            kv_pool=views.token_to_kv_pool,
            draft_kv_pool=views.draft_token_to_kv_pool,
            host_backed_parameter_ids=host_backed_parameter_ids,
        )

    if host_cache_executor is not None and host_cache_executor.host_storage is not None:
        from tokenspeed.runtime.cache.host_storage import HostCacheResources

        assert host_cache_executor.block_owners is not None
        arena = views.token_to_kv_pool.arena
        host_cache = HostCacheResources(
            storage=host_cache_executor.host_storage,
            ownership=host_cache_executor.block_owners,
            host_tails=host_tails,
            groups=host_cache_executor.layout.groups,
            memory_plan=(
                arena.pd_memory_plan()
                if unified_host_storage is not None
                else arena.plan
            ),
            attention_backend_name=attention.attention_backend_name,
            draft_attention_backend_name=attention.draft_attention_backend_name,
            checkpoint_granularities=checkpoint_granularities,
        )

    peer_geometry = None
    rebuild_peer_geometry = None
    peer_deployment_id = None
    if peer_outbox is not None:
        from tokenspeed.runtime.cache.l3.factory import cache_layout_deployment_id
        from tokenspeed.runtime.cache.peer import build_peer_geometry, peer_semantic_id
        from tokenspeed.runtime.plugins.registry import get_peer_host_region_planner

        arena = views.token_to_kv_pool.arena
        peer_deployment_id = cache_layout_deployment_id(
            server_args,
            model_config,
            draft_model_config,
            cache_layout=layout,
            checkpoint_granularities=checkpoint_granularities,
            group_shard_counts=tuple(spec.shard_count for spec in contract.group_specs),
            attention_backend_name=attention.attention_backend_name,
            draft_attention_backend_name=attention.draft_attention_backend_name,
            world_cpu_group=None,
            for_peer=True,
        )
        from tokenspeed.runtime.layers.attention.kv_cache.recipes.transfer import (
            CacheTransferSchema,
            build_cache_transfer_schema,
        )
        from tokenspeed.runtime.pd.cache_protocol import (
            build_peer_cache_transfer_contract,
        )

        state_abi = attention.peer_state_abi
        model_namespace = server_args.served_model_name
        if server_args.enable_memory_saver:
            from tokenspeed.runtime.cache.peer import remappable_peer_state_abi

            model_namespace = model_namespace or server_args.model
            state_abi = remappable_peer_state_abi(
                state_abi,
                ordinary_layout=(
                    peer_deployment_id if attention.ordinary_target_only else None
                ),
                target_config=model_config.hf_config,
                draft_config=(
                    draft_model_config.hf_config
                    if draft_model_config is not None
                    else None
                ),
            )

        def identity_for_version(version: str) -> bytes:
            abi = state_abi
            if target.peer_checkpoint_id is not None:
                abi = {**abi, "target_checkpoint": target.peer_checkpoint_id}
            return peer_semantic_id(
                model_namespace,
                model_config.revision,
                version,
                abi,
                paired_weights=draft_model_config is not None,
            )

        semantic_id = identity_for_version(server_args.weight_version)
        if semantic_id and (
            draft_model_config is None or server_args.speculative_algorithm == "DFLASH"
        ):
            schema = build_cache_transfer_schema(
                arena.plan,
                model_config=model_config,
                draft_model_config=draft_model_config,
            )
        else:
            # The existing deployment identity includes attention topology and
            # cache representation. No cross-layout read without a recipe ABI.
            import hashlib

            identity = [
                "peer-same-layout-v1",
                peer_deployment_id,
                server_args.weight_version,
                server_args.mapping.attn.tp_size,
                server_args.mapping.attn.kvp_size,
            ]
            semantic_id = hashlib.sha256(json.dumps(identity).encode()).digest()
            schema = CacheTransferSchema()
        transfer_contract = build_peer_cache_transfer_contract(
            arena.plan,
            arena.cache_group_specs,
            schema,
            disaggregation_mode=server_args.disaggregation_mode,
        ).to_wire_bytes()

        def describe_peer_geometry(digest: bytes) -> PeerGeometry:
            return build_peer_geometry(
                scheduler_group_ids=tuple(
                    spec.group_id for spec in arena.runtime_contract.group_specs
                ),
                groups=layout.groups,
                field_addresses={
                    field.field_id: arena.field_address(field.field_id)
                    for group in layout.groups
                    for field in group.fields
                },
                device_regions=(
                    arena.device_registration_regions()
                    if host_cache is not None
                    and hasattr(arena, "device_registration_regions")
                    else arena.registration_regions()
                ),
                host_storage=host_cache.storage if host_cache is not None else None,
                transfer_contract=transfer_contract,
                semantic_id=digest,
                host_virtual_bounds=(
                    host_cache.ownership.host_virtual_counts
                    if host_cache is not None
                    else ()
                ),
                host_region_planner=(
                    get_peer_host_region_planner(server_args.device)
                    if host_cache is not None
                    else None
                ),
            )

        peer_geometry = describe_peer_geometry(semantic_id)
        if server_args.enable_memory_saver:

            def rebuild_peer_geometry(weight_version: str) -> PeerGeometry:
                return describe_peer_geometry(identity_for_version(weight_version))

    kv_transfer = kv_transfer_builder(
        server_args,
        executor,
        cache_fields_by_stage=attention.cache_fields_by_stage,
        producer_fields_by_step=attention.producer_fields_by_step,
        logical_plan=attention.logical_plan,
        model_config=model_config,
        draft_model_config=draft_model_config,
        gpu_id=gpu_id,
        global_rank=global_rank,
    )
    _arm_layerwise_streaming(server_args, executor, kv_transfer, gpu_id)

    spec_num_steps, spec_num_tokens = speculative_widths(
        executor.config.spec_algo,
        executor.config.spec_num_steps,
        executor.config.spec_num_tokens,
    )
    specs = DeviceSpecs(
        cache_observation_capacity=cache_observation_capacity,
        cache_geometry=views.cache_geometry,
        cache_groups=views.cache_groups,
        cache_storage=attention.cache_storage,
        multimodal_encoder_dtype=target.multimodal_encoder_dtype,
        spec_num_steps=spec_num_steps,
        spec_num_tokens=spec_num_tokens,
        require_remote_draft_probs=needs_pd_draft_probs(server_args, drafter_impl),
        replay_retirement_enabled=executor.attn_backend.replay_retirement_enabled(),
        uses_eager_grammar=executor.eager_grammar_buffers is not None,
        supports_disaggregation=views.token_to_kv_pool.arena.supports_disaggregation,
        requires_forward_coordination=server_args.mapping.requires_forward_coordination,
        supports_pd_layerwise_finalization=_supports_pd_layerwise_finalization(
            executor, server_args.mapping
        ),
        supports_prompt_logprobs=(
            server_args.disaggregation_mode == "decode"
            or executor.supports_prompt_logprobs
        ),
        cache_state_group_ids=tuple(
            str(spec.group_id)
            for spec in views.token_to_kv_pool.arena.cache_group_specs
            if spec.attn_kind == "state"
        ),
        num_host_pages=(
            host_cache_executor.num_host_pages if host_cache_executor is not None else 0
        ),
        num_snapshot_pages=(
            host_cache_executor.num_snapshot_pages
            if host_cache_executor is not None
            else 1
        ),
        host_group_packing=(
            host_cache_executor.host_group_packing
            if host_cache_executor is not None
            else ()
        ),
        host_cache_block_bytes=(
            tuple(host_cache_executor.host_storage.host_cache_block_bytes)
            if host_cache_executor is not None
            and host_cache_executor.host_storage is not None
            else ()
        ),
        max_retracted_requests=(
            host_cache_executor.max_retracted_requests
            if host_cache_executor is not None
            else 0
        ),
        retraction_parent_reserve=_compute_retraction_parent_reserve(
            host_cache_executor=host_cache_executor,
            snapshot_pool=snapshot_pool,
            l2_tier=server_args.enable_kvstore,
        ),
        expert_rebalance=(
            target.expert_location_updater.specs
            if target.expert_location_updater is not None
            else None
        ),
        draft_expert_rebalance=(
            draft.expert_location_updater.specs
            if draft is not None and draft.expert_location_updater is not None
            else None
        ),
    )

    def encoder_model_facts() -> EncoderModelFacts:
        return EncoderModelFacts.from_model(target.model, device=executor.device)

    weight_memory = None
    if server_args.enable_memory_saver:
        update_models = [target.model]
        if (
            server_args.model_update_draft_weights == "refresh"
            and executor.draft_model_runner is not None
        ):
            update_models.append(executor.draft_model_runner.model)
        weight_memory = WeightMemoryState(
            policy=server_args.weight_memory_policy, models=update_models
        )

    handle_type: type[DeviceHandle] = DeviceHandle
    if server_args.enable_memory_saver and executor.device == "npu":
        from tokenspeed.runtime.execution.ascend_memory_saver_device import (
            AscendMemorySaverDeviceHandle,
        )

        handle_type = AscendMemorySaverDeviceHandle
    return DeviceBuild(
        host_cache=host_cache,
        shared_l2_client_config=shared_l2_client_config,
        peer_geometry=peer_geometry,
        peer_deployment_id=peer_deployment_id,
        specs=specs,
        transfer=kv_transfer,
        encoder_model_facts=encoder_model_facts,
        handle=handle_type(
            executor,
            host_cache_executor=host_cache_executor,
            host_cache_sleep=(
                host_cache_executor.sleep_buffers
                if host_cache_executor is not None
                and (
                    server_args.release_host_cache_on_sleep
                    or server_args.release_snapshot_on_sleep
                )
                else None
            ),
            kv_transfer=kv_transfer,
            weight_memory=weight_memory,
            rebuild_peer_geometry=rebuild_peer_geometry,
            forward_reloader=(
                _forward_reloader(server_args, global_rank)
                if server_args.allow_reload_forward
                else None
            ),
            peer_outbox=peer_outbox,
            fence_l2_transfers_before_forward=_uses_cooperative_mega_moe(server_args),
            l2_tier_enabled=server_args.enable_kvstore,
            release_host_cache_on_sleep=server_args.release_host_cache_on_sleep,
        ),
    )


@runtime_checkable
class TransferPeer(Protocol):
    """Protocol for a PD transfer peer driven by ``DeviceHandle``.

    ``mode`` is the peer's role, a ``DeviceRole`` value (``"prefill"`` or
    ``"decode"``). Decode peers additionally implement
    :class:`DecodeTransferPeer` so ``DeviceHandle`` can hand over
    ``plan.remote_prefill`` (with deferred ``landing_fences`` synchronized
    before CPU-issued RDMA work); Prefill peers publish ``plan.remote_decode``
    directly from the control thread off the forward queue.

    Attributes:
        mode: Peer role, a ``DeviceRole`` value (``"prefill"`` or
            ``"decode"``).
    """

    mode: str


@runtime_checkable
class DecodeTransferPeer(TransferPeer, Protocol):
    """A Decode rank's transfer peer: hands over ``plan.remote_prefill``."""

    def execute(
        self,
        op: Any,
        *,
        landing_fences: Sequence[Any],
        fence_device: tuple[str, int] | None = None,
    ) -> None:
        """Hand off a plan's remote prefill stream to the transfer peer.

        When ``landing_fences`` is empty, device prerequisites are already met
        and the peer may send immediately. Otherwise the call may precede fence
        completion, and the peer synchronizes every fence before issuing
        CPU-side transfer work.

        Args:
            op: Remote prefill op from the current plan.
            landing_fences: Device events that must complete before transfer
                writes touch the admitted pages; empty when prerequisites are
                already satisfied.
            fence_device: ``(device_type, device_index)`` identifying the device
                context for off-thread fence synchronization, or ``None`` when
                the executor device has no explicit index (for example CPU test
                devices).
        """
        ...


def _only_aliases_inputs(func) -> bool:
    """Whether ``func`` is a metadata-only op: every output aliases an input.

    View/slice/alias ops carry non-writing alias annotations in their schema
    (``Tensor(a) -> Tensor(a)``) and issue no device work at all — no kernel,
    no CUDA API call — so the guard lets them touch CUDA tensors. Anything
    that materializes data dispatches a separate non-aliasing op (a lazy
    ``reshape`` copy arrives as ``aten.clone``) and is still caught. In-place
    ops alias too but with ``is_write`` set; they launch kernels, so they
    stay banned.
    """
    try:
        returns = func._schema.returns
    except AttributeError:
        return False
    if not returns:
        return False
    return all(r.alias_info is not None and not r.alias_info.is_write for r in returns)


class _NoDeviceWork(TorchDispatchMode):
    """Raise on any torch op that puts device work on this thread.

    Thread-local by construction (dispatch modes are per-thread stacks), so
    pushing it on the Rust host's control thread -- for the completion
    queries it runs in Python -- bans device work THERE while the forward
    thread runs free: the per-thread "no CUDA context" that CUDA's
    process-wide primary context cannot give us.

    Deliberately porous in exactly the shape of the contract:

    - ``cuda.Event`` create/query/synchronize are not dispatch ops, so the
      inbound channel (a result's copy-event wait, cache-result polling)
      passes untouched. The flip side: raw stream/event API misuse is not
      caught — this guard covers tensor ops (launches, copies, allocations),
      the dominant accident class.
    - Metadata-only ops (views, slices) on CUDA tensors pass: they issue no
      device work (see ``_only_aliases_inputs``).
    - Classic ``torch.distributed`` collectives bypass ``__torch_dispatch__``;
      a CUDA collective on the control plane would only be caught via the
      tensor ops that prepare it.
    """

    def __init__(self) -> None:
        super().__init__()
        self._alias_only: dict = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        stack = list(args) + list(kwargs.values())
        while stack:
            value = stack.pop()
            if isinstance(value, torch.Tensor):
                if value.device.type == "cuda":
                    allowed = self._alias_only.get(func)
                    if allowed is None:
                        allowed = self._alias_only[func] = _only_aliases_inputs(func)
                    if allowed:
                        break
                    raise RuntimeError(
                        f"control-plane thread ran {func} on a CUDA tensor; "
                        "device work crosses only through DeviceHandle — see "
                        "docs/design/event-loop.md Principle 1"
                    )
            elif isinstance(value, torch.device):
                if value.type == "cuda":
                    raise RuntimeError(
                        f"control-plane thread ran CUDA factory {func}; "
                        "device work crosses only through DeviceHandle — see "
                        "docs/design/event-loop.md Principle 1"
                    )
            elif isinstance(value, (list, tuple)):
                stack.extend(value)
        return func(*args, **kwargs)


def maybe_control_plane_guard():
    """The control thread's enforcement of Principle 1, on by default.

    ``TOKENSPEED_GUARD_CONTROL_PLANE=0`` disables it — the escape hatch for a
    deployment that trips on a control-plane device op we have not routed
    yet; please report such a trip rather than living with the flag. The
    cost while enabled is the dispatch-mode hook (~10us) on each of the
    control thread's few CPU tensor ops per round.

    Returns:
        A context manager: the guard mode unless disabled, else a null
        context.
    """
    if os.environ.get("TOKENSPEED_GUARD_CONTROL_PLANE", "1") == "0":
        return contextlib.nullcontext()
    return _NoDeviceWork()


def _resolve_role(kv_transfer) -> DeviceRole:
    """Read the engine's role off its transfer peer. Fixed for the process."""
    if kv_transfer is None:
        return DeviceRole.PLAIN
    if not isinstance(kv_transfer, TransferPeer):
        raise TypeError("kv_transfer must be a prefill or decode transfer peer")
    role = DeviceRole(kv_transfer.mode)
    if role is DeviceRole.PLAIN:
        raise TypeError("kv_transfer must be a prefill or decode transfer peer")
    if role is DeviceRole.PD_DECODE and not isinstance(kv_transfer, DecodeTransferPeer):
        raise TypeError("decode kv_transfer must implement execute()")
    return role


def _supports_pd_layerwise_finalization(executor, mapping) -> bool:
    """Whether this rank can finalize layerwise CachePD writes with speculation on.

    The draft cache fields are the last pipeline stage's trailing producer
    step (``CacheLayerOwnership``), so a stage before it owns none: its
    readiness is the target layers' alone and nothing remains to finalize.
    The owning stage, like a non-PP engine, answers for the executor's
    ``draft_field_writer``. Without speculation the answer is unused.
    """
    if mapping.has_pp and not mapping.is_last_pp_rank:
        return True
    writer = executor.draft_field_writer
    return writer is not None and writer.supports_pd_layerwise_finalization


def _arm_layerwise_streaming(server_args, executor, kv_transfer, gpu_id: int) -> None:
    """P-side layerwise KV streaming: one counter, ticked by the attention
    backends as each layer's KV lands and read by the transfer peer, whichever
    builder made it."""
    interval = server_args.disaggregation_layerwise_interval
    if kv_transfer is None or kv_transfer.mode != "prefill" or interval <= 0:
        return
    from tokenspeed.runtime.pd.utils import StepCounter

    with executor.memory_saver_adapter.named_region("cache_transfer"):
        step_counter = StepCounter(executor.device, gpu_id)
    executor.attn_backend.register_step_counter(step_counter)
    if executor.draft_attn_backend is not None:
        executor.register_draft_final_step_counter(step_counter)
    kv_transfer.register_layerwise_step_counter(step_counter, interval)
