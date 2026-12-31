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

"""An EPD encode rank: the Python half of the host's encode mode.

The encode node runs the vision tower only and ships each item's embedding
to the prefill ranks waiting for it. The host (``ts-host``) runs the rest:
the first rank takes the frontend's requests and relays them across the
attention-TP group, the loop (``ts-control``'s ``encode``) batches them and
leases each item a slot of the send ring, and the sender (``ts-pd``'s
``epd::sender``) writes the rows to the prefill ranks. Python owns the vision
tower, the cached tensors and the ring's memory. Its data plane, on the
forward thread:

* ``admit``: take requests, map shared pixels on every rank before the first
  rank unlinks their names;
* ``apply_cache``: execute the host's placements and attach TP-agreed hits;
* ``encode``: run the tower on a batch's other items, cache the results, and
  copy each item's rows into its send slot;

and, as a completion query on the control thread, ``encoded``: the items
whose copies finished, which the host then hands to the sender.
"""

from __future__ import annotations

import faulthandler
import logging
import math
import os
import threading
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import TYPE_CHECKING, Any, ClassVar

import torch
import torch.distributed as dist

from tokenspeed.runtime.cache.embedding_cache import EmbeddingStorage
from tokenspeed.runtime.cache.l2.embedding import PAGE_BYTES
from tokenspeed.runtime.engine import zmq_wire
from tokenspeed.runtime.engine.gc_hooks import (
    FULL_COLLECTION_INTERVAL,
    GcHooks,
    freeze_startup_heap,
)
from tokenspeed.runtime.engine.io_struct import MsgpackDecoder
from tokenspeed.runtime.epd.encode_worker import EncodeRequest
from tokenspeed.runtime.epd.recv_pool import RVQ_HTTP_MAX_SHARD_BYTES, use_http_rvq
from tokenspeed.runtime.metrics.config import metrics_enabled
from tokenspeed.runtime.metrics.service import metrics_service
from tokenspeed.runtime.multimodal.embedder import _item_token_count
from tokenspeed.runtime.multimodal.inputs import MultimodalDataItem
from tokenspeed.runtime.multimodal.shm_transport import ShmTensorHandle
from tokenspeed.runtime.pd.host_peer import (
    enable_mooncake_ipv6_for_host,
    mooncake_library,
    mooncake_protocol,
)
from tokenspeed.runtime.utils import configure_logger
from tokenspeed.runtime.utils.env import envs, global_server_args_dict_update
from tokenspeed.runtime.utils.jit_compile_check import (
    install_jit_compile_check,
    mark_jit_compile_serving,
)
from tokenspeed.runtime.utils.network import (
    get_ip,
    get_local_ip_by_remote,
    join_host_port,
    split_host_port,
)
from tokenspeed.runtime.utils.server_args import PortArgs, ServerArgs

if TYPE_CHECKING:
    from tokenspeed.runtime.cache.l3.embedding import EmbeddingL3

logger = logging.getLogger(__name__)

# A send slot's bytes without TOKENSPEED_EPD_ENCODE_RING_SLOT_MB.
_DEFAULT_RING_SLOT_BYTES = 256 << 20


def assign_encoded_embeddings(
    items: list[MultimodalDataItem], output: torch.Tensor, model
) -> None:
    """Scatter a packed vision-tower output onto each item, in place.

    ``output`` is the tower's ``[sum_tokens, width]`` result for ``items`` in
    order (``width = hidden``, or ``hidden * (1 + n_deepstack)`` for
    deepstack models like Qwen3.5). Each item's row span is its post-merge
    token count (``_item_token_count``); for deepstack models the rows are
    column-split by ``model.separate_deepstack_embeds`` into the main
    ``[N, hidden]`` and deepstack ``[N, hidden * n_deepstack]`` halves. The
    results are contiguous: a TP-gathered tower output may not be, and the
    transfer ships raw row-major bytes.

    Sets ``item.encoded`` and ``item.encoded_deepstack`` (None without
    deepstack), the form the prefill ``VisionEmbedder`` takes in place of
    running the tower.
    """
    output = output.reshape(-1, output.shape[-1])
    per_item_tokens = [_item_token_count(item) for item in items]
    total = sum(per_item_tokens)
    if output.shape[0] != total:
        raise ValueError(
            f"vision-tower output has {output.shape[0]} rows but items sum to "
            f"{total} post-merge tokens; check the token-count / grid contract"
        )
    has_deepstack = getattr(model, "num_deepstack_embeddings", 0) > 0
    for item, emb in zip(items, torch.split(output, per_item_tokens, dim=0)):
        if has_deepstack:
            main, deep = model.separate_deepstack_embeds(emb)
            item.encoded = main.contiguous()
            item.encoded_deepstack = deep.contiguous()
        else:
            item.encoded = emb.contiguous()
            item.encoded_deepstack = None


def embedding_cache_bytes(env_field) -> int:
    """A whole-MiB cache capacity knob, in bytes; negative is refused."""
    mb = env_field.get()
    if mb < 0:
        raise ValueError(f"{env_field.name} must be >= 0 MiB, got {mb}")
    return mb * 1024 * 1024


def encode_send_ring_on_host(disaggregation_mode: str) -> bool:
    """Whether a server's encode ranks keep their send ring (``SendRing``) in
    pinned Host memory, which each pins whole at startup: with the HTTP RVQ
    transport (``use_http_rvq``), as ``TOKENSPEED_EPD_ENCODE_RING_SLOTS``
    slots of at most ``RVQ_HTTP_MAX_SHARD_BYTES``. Otherwise the ring lives in
    device memory.

    Args:
        disaggregation_mode: ``--disaggregation-mode``.

    Returns:
        True on an encode server whose ranks send RVQ embeddings over HTTP.
    """
    return disaggregation_mode == "encode" and use_http_rvq()


class SendRing:
    """The send ring: equal slots the transfer engine reads each item's rows
    (and deepstack rows) from, registered by the host's sender once.

    Every item goes through a slot: the transfer engine needs its sources
    registered, and registering each item's own tensor would overlap the
    caching allocator's reused ranges.
    """

    def __init__(
        self,
        *,
        slots: int,
        slot_bytes: int,
        deepstack: bool,
        device: Any,
        http_rvq: bool,
    ) -> None:
        self.slots = slots
        self.slot_bytes = slot_bytes
        self.http_rvq = http_rvq
        if http_rvq and deepstack:
            raise ValueError("HTTP EPD requires RVQ without deepstack")
        self.buffer = torch.empty(
            slots * slot_bytes,
            dtype=torch.uint8,
            device="cpu" if http_rvq else device,
            pin_memory=http_rvq and torch.device(device).type in ("cuda", "npu"),
        )
        self.deepstack_buffer = (
            torch.empty(slots * slot_bytes, dtype=torch.uint8, device=device)
            if deepstack
            else None
        )

    def regions(self) -> tuple[tuple[int, int], ...]:
        """The buffers as ``(address, bytes)``."""
        buffers = [self.buffer]
        if self.deepstack_buffer is not None:
            buffers.append(self.deepstack_buffer)
        return tuple((buffer.data_ptr(), buffer.numel()) for buffer in buffers)

    def _copy(self, buffer: torch.Tensor, slot: int, rows: torch.Tensor) -> int:
        nbytes = rows.numel() * rows.element_size()
        if nbytes > self.slot_bytes:
            if self.http_rvq:
                raise ValueError(
                    f"EPD RVQ HTTP embedding {nbytes} B exceeds the "
                    f"{self.slot_bytes} B send slot limit"
                )
            raise ValueError(
                f"EPD encode embedding {nbytes} B exceeds the send slot's "
                f"{self.slot_bytes} B; raise TOKENSPEED_EPD_ENCODE_RING_SLOT_MB"
            )
        start = slot * self.slot_bytes
        buffer[start : start + nbytes].view(rows.dtype).copy_(
            rows.reshape(-1), non_blocking=self.http_rvq
        )
        return nbytes

    def copy_into(self, slot: int, item: MultimodalDataItem) -> tuple:
        """Copy ``item``'s rows (and deepstack rows) into ``slot``, on the
        current stream; ``(rows, hidden, dtype, bytes, deepstack width,
        deepstack bytes)``."""
        encoded = item.encoded
        if self.http_rvq and encoded.dtype != torch.int32:
            raise ValueError("HTTP EPD accepts only int32 RVQ rows")
        nbytes = self._copy(self.buffer, slot, encoded)
        deep_width = deep_nbytes = 0
        deep = item.encoded_deepstack
        if deep is not None and deep.numel() > 0:
            if self.deepstack_buffer is None:
                raise ValueError("a deepstack embedding without a deepstack ring")
            deep_width = deep.shape[1]
            deep_nbytes = self._copy(self.deepstack_buffer, slot, deep)
        return (
            encoded.shape[0],
            encoded.shape[1],
            str(encoded.dtype),
            nbytes,
            deep_width,
            deep_nbytes,
        )


@dataclass(frozen=True)
class EncodeSettings:
    """What the host's encode mode starts from (``ts-host``'s ``encode``).

    Attributes:
        rank: This rank.
        tp_ranks: The attention-TP group, in rank order; its first rank takes
            the frontend's requests and hosts the bootstrap server.
        attn_tp_rank: This rank's position in that group, used by native
            transfer metrics.
        collective_bind_host: Where the rank listens for the other ranks'
            collective connections.
        handshake_address: On the first rank, the frontend's handshake
            endpoint it dials to take encode requests; else None.
        engine_index: The engine identity the first rank registers as.
        ready_response: On the first rank, the msgpack-encoded
            ``WireEngineCoreReadyResponse`` it registers with; else None.
        bootstrap_port: On the first rank, the bootstrap server's port; else
            None.
        bootstrap_url: The bootstrap server's ``/route``, which every rank
            registers with.
        library: The Mooncake library with the TokenSpeed C entry points.
        local_ip: Where prefill ranks reach this rank.
        protocol: The Mooncake transport selected for this rank's device.
        ib_device: The RDMA devices to use, comma-separated; empty for all.
        bootstrap_timeout_s: How long an item waits for its prefill ranks to
            ask before it fails
            (``TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT``).
        transfer_workers: Rooms written concurrently
            (``TOKENSPEED_DISAGGREGATION_QUEUE_SIZE``).
        ring_slots: The send ring's slots.
        ring_slot_bytes: A slot's bytes, in either buffer.
        ring_base: The rows' buffer.
        ring_deepstack_base: The deepstack rows' buffer; 0 without
            deepstack.
        max_batch_tokens: The most vision tokens a forward embeds.
        max_batch_items: The most items a forward embeds.
        cache_device_bytes: Device bytes available to the embedding cache.
        cache_host_pages: Whole pages in this rank's Host buffer.
        cache_page_bytes: Size of each Host page in bytes.
        storage: Optional shared embedding store and its Host arena.
    """

    rank: int
    tp_ranks: tuple[int, ...]
    collective_bind_host: str
    cpu_collective_timeout_seconds: float | None
    handshake_address: str | None
    engine_index: int
    ready_response: bytes | None
    bootstrap_port: int | None
    bootstrap_url: str
    http_rvq: bool
    library: str
    local_ip: str
    protocol: str
    ib_device: str
    bootstrap_timeout_s: float
    transfer_workers: int
    ring_slots: int
    ring_slot_bytes: int
    ring_base: int
    ring_deepstack_base: int
    max_batch_tokens: int
    max_batch_items: int
    cache_device_bytes: int
    cache_host_pages: int
    cache_page_bytes: ClassVar[int] = PAGE_BYTES
    metrics_enabled: bool
    metrics_prometheus_dir: str | None
    metrics_relay_endpoint: str | None
    metrics_model_name: str
    metrics_app_key: str
    storage: EmbeddingL3 | None = None

    @property
    def attn_tp_rank(self) -> int:
        """The group-local rank consumed by the native encode host."""
        return self.tp_ranks.index(self.rank)


class EncodeDataPlane:
    """An encode rank's device side, which the host's forward thread and
    control thread call.

    The host agrees on hits before issuing a batch. Each rank may use
    different local pages for the same embedding.
    """

    def __init__(
        self,
        *,
        model,
        cache: EmbeddingStorage,
        ring: SendRing,
        device: Any,
        tp_cpu_group,
        metrics_options: dict | None = None,
        storage: EmbeddingL3 | None = None,
    ) -> None:
        self._metrics_options = metrics_options
        self._metric_observers: list[Any] = []
        self._model = model
        self._cache = cache
        self._storage = storage
        self._cache_copies: list[tuple[int, Any]] = []
        self._ring = ring
        self._device = torch.device(device)
        # The attention-TP group the shared-memory pixels are opened over;
        # None with one rank.
        self._tp_cpu_group = tp_cpu_group
        self._decoder = MsgpackDecoder(EncodeRequest)
        # Admission -> (item, whether its feature is a private SHM mapping).
        self._items: dict[int, tuple[MultimodalDataItem, bool]] = {}
        # (the event after a batch's ring copies, its items' outcomes), in
        # batch order: appended by the forward thread, read by the control
        # thread.
        self._copies: list[tuple[Any | None, list[tuple]]] = []
        self._lock = threading.Lock()
        self._gc_hooks = GcHooks(full_collection_interval=FULL_COLLECTION_INTERVAL)

    def _observe(self, phase: str, items: list) -> None:
        active = []
        for observer in self._metric_observers:
            try:
                observer(phase, items)
                active.append(observer)
            except Exception:
                logger.warning("encoder metric observer disabled", exc_info=True)
        self._metric_observers = active

    def enter_forward_thread(self) -> None:
        """Called once by the host's forward thread, before its first
        operation."""
        threading.current_thread().name = "tokenspeed::forward"
        if self._device.type in ("cuda", "npu"):
            torch.get_device_module(self._device.type).set_device(self._device)
        if self._metrics_options is not None:
            factories = {
                spec.make_metrics_observer
                for spec in self._model.get_multimodal_encoder_specs().values()
                if spec.make_metrics_observer is not None
            }
            for factory in factories:
                try:
                    self._metric_observers.append(factory(**self._metrics_options))
                except Exception:
                    logger.warning("encoder metric observer unavailable", exc_info=True)
        self._observe("start", [])

    def _map_pixels(
        self, handles: list[ShmTensorHandle]
    ) -> dict[ShmTensorHandle, torch.Tensor]:
        """Keep private mappings valid even after the producer reuses a name."""
        mappings = {}
        owners = {}
        for handle in handles:
            name = handle.shm_name.removeprefix("/")
            if not name or "/" in name or name in (".", ".."):
                raise ValueError(f"Invalid pixel SHM name {handle.shm_name!r}")
            # from_file closes the descriptor after mmap. A queued image only
            # holds the mapping, even if prefill has no receive slot yet.
            mappings[handle] = torch.from_file(
                f"/dev/shm/{name}",
                shared=False,
                size=math.prod(handle.shape),
                dtype=handle.dtype,
                device="cpu",
            ).reshape(handle.shape)
            owners[name] = handle

        group = self._tp_cpu_group
        if group is not None:
            dist.barrier(group=group)
        # One unlink per publication. A late reader must never unlink a new
        # segment published under the same name.
        if group is None or dist.get_rank(group) == 0:
            for handle in owners.values():
                handle.release()
        return mappings

    def admit(self, requests: list[tuple[int, list[bytes]]]) -> None:
        """Map shared inputs until the TP group agrees on hits or drops the item."""
        decoded = [
            (admission, self._decoder.decode(frames)) for admission, frames in requests
        ]
        # Even a malformed multi-item request transfers ownership of its pixels.
        handles = [
            item.feature_shm
            for _, request in decoded
            for item in request.items
            if item.feature_shm is not None
        ]
        mappings = self._map_pixels(handles) if handles else {}
        for admission, request in decoded:
            if len(request.items) != 1:
                continue
            item = request.items[0]
            handle = item.feature_shm
            if handle is not None:
                item.feature = mappings.pop(handle)
                item.feature_shm = None
            self._observe("admit", [item])
            self._items[admission] = (item, handle is not None)

    def apply_cache(self, loads, hits, fill, evictions, discard, transfer=None) -> None:
        """Apply one ordered cache plan from the encode loop."""
        if transfer is not None:
            if self._storage is None:
                raise RuntimeError("encoder storage transfer without an L3 backend")
            fence, mirror, restored = transfer
            for key, rows in restored:
                self._cache.require_host().restore(
                    key, rows, self._storage.widths, self._storage.dtype
                )
        for admission, value in self._cache.apply(
            loads, hits, fill, evictions, discard
        ):
            item, _ = self._items[admission]
            item.feature = None
            item.encoded, item.encoded_deepstack = value
        if transfer is not None:
            if mirror is not None:
                self._cache.publish(*mirror)
            event = self._cache.require_host().record_event()
            with self._lock:
                self._cache_copies.append((fence, event))

    def completed_copies(self) -> list[int]:
        """Only release pages once the copy stream has finished with them."""
        done = []
        with self._lock:
            for fence, event in self._cache_copies:
                if event is not None and not event.query():
                    break
                done.append(fence)
            del self._cache_copies[: len(done)]
        return done

    def drain_cache(self) -> None:
        if self._storage is not None:
            self._cache.require_host().synchronize()

    def release(self, admissions: list[int]) -> None:
        """Forget admitted requests that will not be encoded."""
        for admission in admissions:
            self._items.pop(admission, None)

    def _feature_fn(self, modality):
        get_specs = getattr(self._model, "get_multimodal_encoder_specs", None)
        if not callable(get_specs):
            raise ValueError("model does not register multimodal encoders")
        spec = get_specs().get(modality)
        if spec is None:
            raise ValueError(f"unsupported modality for encode: {modality}")
        return spec.fn

    def _pin_pixels(self, items: list[MultimodalDataItem]) -> str | None:
        failure = None
        try:
            for item in items:
                item.feature = item.feature.pin_memory()
        except Exception as error:
            logger.exception("failed to pin EPD inputs")
            failure = f"failed to pin encoder inputs: {error}"

        # A local allocation failure must not leave peers in tower collectives.
        if self._tp_cpu_group is not None:
            ready = torch.tensor(
                [int(failure is None)], dtype=torch.int32, device="cpu"
            )
            dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=self._tp_cpu_group)
            if not ready.item() and failure is None:
                return "another TP rank failed to pin encoder inputs"
        return failure

    def encode(self, batch: list[tuple[int, int]]) -> None:
        """Publish cached rows first, then encode the misses in this batch.

        A pinning or tower failure affects only the batch's misses. A failed
        copy into a send slot affects only that item.
        """
        hits, misses, mapped_misses = [], [], []
        for admission, slot in batch:
            item, mapped = self._items.pop(admission)
            if item.encoded is not None:
                hits.append((admission, slot, item))
            else:
                misses.append((admission, slot, item))
                if mapped:
                    mapped_misses.append(item)

        if hits:
            self._publish(hits, from_cache=True, failure=None)
        if misses:
            failure = self._pin_pixels(mapped_misses) if mapped_misses else None
            if failure is None:
                failure = self._run_tower(misses)
            self._publish(misses, from_cache=False, failure=failure)
        self._observe("encoded", [])
        self._gc_hooks.note_round(forwarded=True)

    def _run_tower(
        self, misses: list[tuple[int, int, MultimodalDataItem]]
    ) -> str | None:
        try:
            by_modality: dict = {}
            for _, _, item in misses:
                by_modality.setdefault(item.modality, []).append(item)
            with torch.inference_mode():
                for modality, items in by_modality.items():
                    output = self._feature_fn(modality)(items)
                    assign_encoded_embeddings(items, output, self._model)
        except Exception as error:
            logger.exception("an EPD encode batch failed")
            return f"the vision tower failed: {error}"
        return None

    def _publish(self, entries, *, from_cache: bool, failure: str | None) -> None:
        outcomes: list[tuple[int, str | tuple]] = []
        for admission, slot, item in entries:
            if failure is not None:
                outcomes.append((admission, failure))
                continue
            try:
                result = self._ring.copy_into(slot, item)
            except ValueError as error:
                outcomes.append((admission, str(error)))
                continue
            outcomes.append((admission, result))
            if not from_cache and item.hash is not None:
                self._cache.stage(admission, (item.encoded, item.encoded_deepstack))
        event = None
        if self._device.type in ("cuda", "npu"):
            event = torch.get_device_module(self._device.type).Event()
            event.record()
        with self._lock:
            self._copies.append((event, outcomes))

    def encoded(self) -> list[tuple]:
        """The items whose rows reached their slots since the last call:
        ``(admission, failure or None, rows, hidden, dtype, bytes, deepstack
        width, deepstack bytes)`` each; a completion query, on the control
        thread."""
        done = []
        with self._lock:
            pending = []
            for event, outcomes in self._copies:
                if event is None or event.query():
                    done.extend(outcomes)
                else:
                    pending.append((event, outcomes))
            self._copies = pending
        return [
            (
                (admission, outcome, 0, 0, "", 0, 0, 0)
                if isinstance(outcome, str)
                else (admission, None, *outcome)
            )
            for admission, outcome in done
        ]

    def rvq_bytes(self, slot: int, nbytes: int) -> bytes:
        """Snapshot a pinned slot after its encode-copy event completed."""
        ring = self._ring
        if (
            not ring.http_rvq
            or not 0 <= slot < ring.slots
            or not 0 < nbytes <= ring.slot_bytes
        ):
            raise ValueError("Invalid EPD HTTP RVQ send slot or byte count")
        start = slot * ring.slot_bytes
        return ring.buffer[start : start + nbytes].numpy().tobytes()


class EncodeBootstrap:
    """One encode rank, built: the settings the host starts from and the
    data plane it calls."""

    #: Which host mode this rank runs (``HostBootstrap`` serves a language
    #: model).
    mode = "encode"

    def __init__(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        connection: Connection,
        metrics_relay_endpoint: str | None,
    ) -> None:
        from tokenspeed_engine import _host

        if server_args.encoder_storage_backend and not getattr(
            _host, "epd_embedding_l3_v1", False
        ):
            raise RuntimeError(
                "Encoder L3 requires a newer tokenspeed-engine. Upgrade or rebuild the engine."
            )

        # Older hosts expect hit decisions from admit even with caching disabled.
        if not getattr(_host, "epd_embedding_cache_v1", False):
            raise RuntimeError(
                "EPD encode requires native embedding cache support. "
                "Upgrade or rebuild tokenspeed-engine together with this runtime."
            )

        from tokenspeed.runtime.configs.model_config import ModelConfig
        from tokenspeed.runtime.distributed.process_group_manager import (
            process_group_manager as pg_manager,
        )
        from tokenspeed.runtime.execution.distributed_initializer import (
            DistributedConfig,
            DistributedInitializer,
        )
        from tokenspeed.runtime.execution.factory import create_model_runner

        self._server_args = server_args
        self._connection = connection
        mapping = server_args.mapping
        if mapping.attn.dp_size != 1:
            raise ValueError(
                "disaggregation_mode=encode currently supports encode "
                f"data_parallel_size == 1, got {mapping.attn.dp_size}"
            )
        global_rank = mapping.rank
        attn_tp_rank = mapping.attn.tp_rank
        gpu_id = mapping.gpu_id
        device = torch.device(server_args.device, gpu_id)
        http_rvq = use_http_rvq()
        faulthandler.enable()
        configure_logger(server_args, prefix=f" ATTN TP RANK {attn_tp_rank}")
        install_jit_compile_check()

        model_config = ModelConfig(
            server_args.model,
            trust_remote_code=server_args.trust_remote_code,
            revision=server_args.revision,
            context_length=server_args.max_model_len,
            model_override_args=server_args.hf_overrides,
            dtype=server_args.dtype,
            quantization=server_args.quantization,
            server_args=server_args,
        )
        # The communication backend's probes read the resolved launch from
        # this dict; publish before the distributed init runs them.
        global_server_args_dict_update(server_args)
        DistributedInitializer.initialize(
            DistributedConfig.from_server_args(
                server_args=server_args,
                port_args=port_args,
                gpu_id=gpu_id,
                global_rank=global_rank,
                hidden_size=model_config.hidden_size,
                max_num_tokens=server_args.chunked_prefill_size or 8192,
            )
        )
        # Built vision-only (``disaggregation_mode == "encode"`` skips the
        # language model and its weights); no cache pool is allocated.
        model_runner = create_model_runner(
            server_args, model_config, None, gpu_id, global_rank
        )[0]
        model_runner.prepare_multimodal_runtime()
        model = model_runner.model
        self._model_config = model_config
        self._multimodal_encoder_dtype = model_runner.multimodal_encoder_dtype

        slot_mb = envs.TOKENSPEED_EPD_ENCODE_RING_SLOT_MB.get()
        slot_bytes = slot_mb << 20 if slot_mb else _DEFAULT_RING_SLOT_BYTES
        ring = SendRing(
            slots=envs.TOKENSPEED_EPD_ENCODE_RING_SLOTS.get(),
            slot_bytes=(
                min(slot_bytes, RVQ_HTTP_MAX_SHARD_BYTES) if http_rvq else slot_bytes
            ),
            deepstack=getattr(model, "num_deepstack_embeddings", 0) > 0,
            device=device,
            http_rvq=http_rvq,
        )
        cache = EmbeddingStorage(
            embedding_cache_bytes(envs.TOKENSPEED_EPD_ENCODE_EMBED_CACHE_MB),
            embedding_cache_bytes(envs.TOKENSPEED_EPD_ENCODE_EMBED_CACHE_DRAM_MB),
            torch.device(device),
        )
        host_pages = cache.host.page_count if cache.host else 0
        logger.info(
            f"EPD embedding cache per rank: L1={cache.device_bytes >> 20} MiB, L2={host_pages} pages"
        )
        tp_ranks = tuple(mapping.attn.tp_group)
        tp_cpu_group = (
            pg_manager.get_process_group("gloo", mapping.attn.tp_group)
            if len(tp_ranks) > 1
            else None
        )
        storage = None
        if server_args.encoder_storage_backend:
            from tokenspeed.runtime.cache.l3.embedding import embedding_l3
            from tokenspeed.runtime.execution.device import EncoderModelFacts

            storage = embedding_l3(
                server_args,
                model_config,
                cache=cache,
                output=EncoderModelFacts.from_model(model, device=device),
                tp_group=tp_cpu_group,
            )
        self._world_cpu_group = pg_manager.get_process_group(
            "gloo", mapping.world_group
        )
        self._collective_host = "127.0.0.1" if mapping.nnodes == 1 else get_ip()

        local_ip = get_local_ip_by_remote()
        enable_mooncake_ipv6_for_host(local_ip)
        # Rank 0 hosts the node's bootstrap server; every rank registers with
        # it.
        bootstrap_host = (
            split_host_port(server_args.dist_init_addr)[0]
            if server_args.dist_init_addr
            else local_ip
        )
        first = attn_tp_rank == 0
        regions = ring.regions()
        ready_response = zmq_wire.encode_ready_response(
            server_args=server_args,
            hf_config=model_config.hf_config,
            dtype=self._multimodal_encoder_dtype or model_config.dtype,
            bootstrap=(bootstrap_host, server_args.disaggregation_bootstrap_port),
        )
        #: What the host starts from.
        self.config = EncodeSettings(
            rank=global_rank,
            tp_ranks=tp_ranks,
            collective_bind_host=self._collective_host,
            cpu_collective_timeout_seconds=server_args.cpu_collective_timeout_seconds,
            handshake_address=(server_args.zmq_handshake_endpoint() if first else None),
            engine_index=server_args.zmq_engine_index,
            ready_response=zmq_wire.encode(ready_response) if first else None,
            bootstrap_port=server_args.disaggregation_bootstrap_port if first else None,
            bootstrap_url=(
                f"http://{join_host_port(bootstrap_host, server_args.disaggregation_bootstrap_port)}"
                "/route"
            ),
            http_rvq=http_rvq,
            library="" if http_rvq else mooncake_library(),
            local_ip=local_ip,
            protocol="" if http_rvq else mooncake_protocol(),
            ib_device=server_args.disaggregation_ib_device or "",
            bootstrap_timeout_s=float(
                envs.TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT.get()
            ),
            transfer_workers=envs.TOKENSPEED_DISAGGREGATION_QUEUE_SIZE.get(),
            ring_slots=ring.slots,
            ring_slot_bytes=ring.slot_bytes,
            ring_base=regions[0][0],
            ring_deepstack_base=regions[1][0] if len(regions) > 1 else 0,
            max_batch_tokens=server_args.chunked_prefill_size or 8192,
            max_batch_items=server_args.max_num_seqs,
            cache_device_bytes=cache.device_bytes,
            cache_host_pages=host_pages,
            storage=storage,
            metrics_enabled=server_args.enable_metrics,
            metrics_prometheus_dir=(
                os.environ["PROMETHEUS_MULTIPROC_DIR"]
                if metrics_enabled(server_args, "prometheus")
                else None
            ),
            metrics_relay_endpoint=metrics_relay_endpoint,
            metrics_model_name=server_args.served_model_name,
            metrics_app_key=server_args.app_key or "",
        )
        metrics_options = None
        if server_args.enable_metrics and first:
            metrics_service.connect(port_args.metrics_producer_configs)
            metrics_options = dict(
                labels={
                    "model_name": server_args.served_model_name,
                    "app_key": server_args.app_key or "",
                    "dp_rank": "0",
                },
                enabled=True,
                reporters=server_args.metrics_reporters or ["prometheus"],
                event_sink=metrics_service.get_event_sink(),
            )
        #: The data plane the host's threads call.
        self.data_plane = EncodeDataPlane(
            model=model,
            cache=cache,
            storage=storage,
            ring=ring,
            device=device,
            tp_cpu_group=tp_cpu_group,
            metrics_options=metrics_options,
        )

    def collective_addresses(self, port: int) -> list[str]:
        """Every rank's collective address, in rank order, given this rank's
        port."""
        gathered: list = [None] * self._world_cpu_group.size()
        dist.all_gather_object(
            gathered,
            join_host_port(self._collective_host, port),
            group=self._world_cpu_group,
        )
        return gathered

    def report_ready(self) -> None:
        """Report readiness. An encode rank has no KV token capacity."""
        server_args = self._server_args
        context_len = self._model_config.context_len
        self._connection.send(
            {
                "status": "ready",
                "max_total_num_tokens": 0,
                "max_req_input_len": context_len,
                "max_single_request_tokens": context_len,
                "max_num_seqs": server_args.max_num_seqs,
                "chunked_prefill_size": server_args.chunked_prefill_size,
                "max_model_len": context_len,
                "multimodal_encoder_dtype": self._multimodal_encoder_dtype,
                # No language model here: nothing scores prompt rows.
                "supports_prompt_logprobs": False,
            }
        )

    def enter_serving(self) -> None:
        """End startup: from here on a kernel compilation is a stall, and
        full garbage collections run between batches (``GcHooks``)."""
        mark_jit_compile_serving()
        freeze_startup_heap()
