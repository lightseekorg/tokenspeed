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

import math
import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.metadata.synthetic_lengths import draw_synthetic_lengths
from tokenspeed_kernel.ops.sampling import (
    DeferredTargetProbs,
    sample_synthetic_targets,
    write_synthetic_verify_outputs,
)

from tokenspeed.runtime.configs.numerics import SAMPLING_STREAMS
from tokenspeed.runtime.distributed.comm_backend import get_global_backend
from tokenspeed.runtime.execution.slot_state import (
    PREPARED_MARKER_BYTES,
    pack_slot_rows,
    read_prepared_marker,
    slot_state_image_bytes,
    unpack_slot_rows,
    write_prepared_marker,
)
from tokenspeed.runtime.sampling.prefill import PrefillSamplingState
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
from tokenspeed.runtime.utils import is_pin_memory_available

if TYPE_CHECKING:
    import numpy as np
    from tokenspeed.runtime.configs.protocols import ConfigLike as PretrainedConfig

    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.layers.sampled_vocab_shard import SampledVocabShard
    from tokenspeed.runtime.sampling.dp_sampling_config import DpSamplingRuntimeConfig
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.sampling.tree_verify import DraftTreeQ, TreeVerifyBatch
    from tokenspeed.runtime.utils.server_args import ServerArgs

from tokenspeed.runtime.sampling.registry import DEFAULT_RANDOM_SEED

CUDA_GRAPH_VARIANT_DEFAULT = "default"
SPECULATIVE_ACCEPT_THRESHOLD_SINGLE = 1.0
SPECULATIVE_ACCEPT_THRESHOLD_ACC = 1.0
_D2H_RING_SLOTS = 8


class _PinnedLease(np.ndarray):
    """Weak-referenceable ndarray view tied to a pinned host slab's StorageImpl.

    ``torch.from_numpy(lease)`` attaches ``lease`` to the underlying C++
    ``StorageImpl`` deleter, so ``weakref.ref(lease)`` stays alive across every
    derived ``torch.Tensor`` slice, sub-slice, and ``.numpy()`` view until all
    consumers drop them.
    """


class _PinnedOutputSlot:
    """One reusable host slab slot fenced by StorageImpl lifetime and D2H event."""

    __slots__ = ("buf", "np_buf", "done_event", "lease_ref")

    def __init__(self, buf: torch.Tensor) -> None:
        self.buf: torch.Tensor = buf
        self.np_buf: np.ndarray = buf.numpy()
        self.done_event: object | None = None
        self.lease_ref: weakref.ref[_PinnedLease] | None = None

    def is_free(self) -> bool:
        ref = self.lease_ref
        if ref is not None and ref() is not None:
            return False
        event = self.done_event
        if event is not None and not event.query():
            return False
        return True

    def acquire(self, size: int) -> torch.Tensor:
        lease = self.np_buf[:size].view(_PinnedLease)
        self.lease_ref = weakref.ref(lease)
        return torch.from_numpy(lease)


def verify_outputs_words(max_rows: int, max_n: int) -> int:
    """Return the int32 word count of the packed verify outputs.

    ``broadcast_verify_outputs`` sends predict and accept_index,
    ``max_rows * max_n`` words each, then ``max_rows`` accept lengths.
    """
    return 2 * max_rows * max_n + max_rows


def padded_sampling_rows(max_bs: int, tp_size: int) -> int:
    """Rows a sampler pads ``max_bs`` to on a TP group of ``tp_size`` ranks."""
    return -(-max_bs // tp_size) * tp_size


@dataclass(frozen=True)
class SpeculativeSamplingPools:
    """The verifier's pool-indexed per-request scalars a drafter reads
    to sample its proposals from the request's own distribution. Each is ``[max_req_pool_size + 1]``,
    indexed by ``req_pool_idx``; the backend scatters them on admission."""

    temperature: torch.Tensor  # fp32
    top_k: torch.Tensor  # int32; greedy requests carry 1
    top_p: torch.Tensor  # fp32
    seed: torch.Tensor  # int64 Philox seed


@dataclass
class SamplingBackendConfig:
    synthetic_acceptance_length: float | None
    # Compatibility field: accepts "batch" or "per-request" and selects no path.
    # FlashInfer always uses its batch stream; DeepInfer and draft proposals
    # always use per-request (seed, position) streams.
    sampling_stream: str
    # Selected-token logprob recipe (see
    # ServerArgs.logprob_order). Behaviour-selecting, so no default either.
    logprob_order: str
    # Packed CSR vs fixed-width speculative verification. Behaviour-selecting,
    # so every constructor names it explicitly.
    enable_packed_verify: bool

    enable_nan_detection: bool = False

    # Optional logprob features — OFF by default. These are checked at server
    # start / graph capture time so the fast path has zero extra compute.
    # Enabling any of these enlarges the captured graph footprint.
    enable_output_logprobs: bool = False
    # Consumed by the common Engine sampling boundary. Backends keep their
    # existing token and logprob computation and need no diagnostic hooks;
    # they only declare _SUPPORTS_OUTPUT_CUMULATIVE_PROBS.
    enable_output_cumulative_probs: bool = False

    # Size the graph-stable per-backend buffers.
    max_bs: int = 1
    max_draft_tokens_per_req: int = 1
    # Sizing like max_bs: with draft trees (``ServerArgs.speculative_draft_tree``) a backend allocates and warms its tree verify; the ``tree`` argument of ``verify`` picks the rule.
    draft_tree: bool = False

    # Sizing for backend-owned per-request state (e.g. token-count buffers
    # for penalties in DeepInferSamplingBackend). Indexed by req_pool_idx, not
    # batch row, so the data survives batch membership changes.
    max_req_pool_size: int = 0
    vocab_size: int = 0

    device: torch.device | None = None
    random_seed: int = DEFAULT_RANDOM_SEED

    # Attention TP group for sampler-output broadcast (rank 0 wins).
    tp_group: tuple[int, ...] | None = None
    enable_tp_sync: bool = True

    # Optional peer role. Standalone samplers have no PD peer.
    disaggregation_mode: str | None = None
    # Terminal ID for rows with no legal logits.
    eos_token_id: int = 0

    def __post_init__(self) -> None:
        if self.sampling_stream not in SAMPLING_STREAMS:
            raise ValueError(
                f"Unknown sampling_stream {self.sampling_stream!r}; "
                f"expected one of {SAMPLING_STREAMS}"
            )

    @classmethod
    def from_server_args(
        cls,
        server_args: ServerArgs,
        *,
        hf_config: PretrainedConfig,
        eos_token_ids: set[int] | None = None,
        max_bs: int,
        max_draft_tokens_per_req: int,
        device: str,
        random_seed: int = DEFAULT_RANDOM_SEED,
        max_req_pool_size: int = 0,
        vocab_size: int = 0,
        tp_group: tuple[int, ...] | None = None,
    ) -> SamplingBackendConfig:
        eos = getattr(hf_config, "eos_token_id", None)
        if isinstance(eos, (list, tuple)):
            eos = eos[0] if eos else None
        if eos_token_ids and eos not in eos_token_ids:
            eos = min(eos_token_ids)
        prefill_only = server_args.disaggregation_mode == "prefill"
        return cls(
            synthetic_acceptance_length=(
                None if prefill_only else server_args.synthetic_acceptance_length
            ),
            # --sampling-stream is an ignored compatibility flag.
            sampling_stream=(
                server_args.sampling_stream
                if server_args.sampling_stream is not None
                else "per-request"
            ),
            logprob_order=server_args.logprob_order,
            disaggregation_mode=server_args.disaggregation_mode,
            eos_token_id=0 if eos is None else eos,
            enable_nan_detection=server_args.enable_nan_detection,
            enable_output_logprobs=server_args.enable_output_logprobs,
            enable_output_cumulative_probs=server_args.enable_output_cumulative_probs,
            max_bs=max_bs,
            # Prefill samples one target token; only its drafter needs the
            # proposal width. No multi-token verification scratch is needed.
            max_draft_tokens_per_req=(
                1 if prefill_only else max(max_draft_tokens_per_req, 1)
            ),
            draft_tree=server_args.speculative_draft_tree,
            max_req_pool_size=max_req_pool_size,
            vocab_size=vocab_size,
            device=device,
            random_seed=random_seed,
            tp_group=tp_group,
            enable_tp_sync=not server_args.disable_sampling_tp_sync,
            enable_packed_verify=server_args.enable_dsv41_adaptive_dspark,
        )


class SamplingBackend(ABC):
    """Shared contract for single-step sampling and multi-step spec-decode verification.

    Both methods return (output_tokens, accept_lengths). For sample(),
    accept_lengths is all-ones so the downstream contract matches verify().

    prepare_step() and prepare_capture() refill RNG-backed buffers outside
    CUDA graph capture so replay reads fresh state from persistent storage.

    Requests asking for params a backend doesn't implement are NOT rejected;
    the backend silently applies only what it supports, so all requests go
    through the same captured graph.

    Per-slot state is part of the retraction image (``SlotStateExporter``):
    a restored request samples exactly as it would have unretracted, so the
    import suppresses the admission-change reset for the restored slot.
    """

    # Admission checks this exclusive bound. None means the backend handles
    # every positive finite top_k itself, before writing device scalars.
    top_k_exclusive_max: int | None = 128
    # Backends whose verify() takes draft trees (tree=TreeVerifyBatch).
    supports_tree_verify: bool = False
    # Packed target rows use query_start_loc CSR offsets; candidates and
    # outputs retain their fixed per-request width (see verify()).
    supports_packed_verify: bool = False
    supports_packed_verify_filters: bool = False
    supports_packed_verify_output_logprobs: bool = True
    verify_reads_slots: bool = True
    # Backends that can consume a deferred decode NanGuard logits audit inside
    # their fused verify-sampling kernel.
    supports_deferred_nan_audit: bool = False
    # Backends that can consume zero-copy 3-D untransposed decode logits
    # ``[rows, tp_size, vocab_shard]`` directly from all-to-all exchange.
    supports_untransposed_logits: bool = False
    force_applied: bool = False
    # Adaptive V4.1 DSpark policy attributes read from the resolved backend class.
    dspark_adaptive_min_gain: float = 0.02
    dspark_uses_latest_confidence: bool = False
    dspark_requires_fp32_base_logits: bool = False

    # Subclasses that hold per-pool-idx state (scalars like temperature /
    # top_k, plus large rows like _counts / _logit_bias) flip this to True
    # so prepare_step() performs flip detection + _reset_slot. False skips
    # pool-state work only; shared synthetic lengths still need refreshing.
    _HAS_POOL_STATE: bool = False
    _USES_OFFSET_POOL: bool = False
    _SUPPORTS_DP_VERIFY: bool = False
    _SUPPORTS_SYNTHETIC_ACCEPTANCE: bool = False
    # The common diagnostic boundary (sampling/diagnostics.py) needs sample()
    # and verify() to return one token per score row, in output order, and to
    # write next_token_logprobs aligned with them on every route. A backend
    # declares that it does; the engine refuses the diagnostic at startup
    # otherwise, rather than at the first live step that breaks it.
    _SUPPORTS_OUTPUT_CUMULATIVE_PROBS: bool = False

    constant_slot_state: tuple[str, ...] = ()
    # Recomputed from the current frontier before every consumer; no restore.
    token_derived_slot_state: tuple[str, ...] = ("_sampling_offsets_pool",)

    def __init__(self, config: SamplingBackendConfig) -> None:

        self.config = config
        self._prefill_state: PrefillSamplingState | None = None
        if (
            config.enable_output_cumulative_probs
            and not self._SUPPORTS_OUTPUT_CUMULATIVE_PROBS
        ):
            raise ValueError(
                f"{type(self).__name__} does not declare aligned output logprobs "
                "(_SUPPORTS_OUTPUT_CUMULATIVE_PROBS), which "
                "--enable-output-cumulative-probs requires"
            )

        self._synthetic_generator: torch.Generator | None = None
        self._synthetic_lengths: torch.Tensor | None = None
        self._synthetic_coins: torch.Tensor | None = None
        self._synthetic_floor: int = 0
        self._synthetic_frac: float = 0.0
        self._synthetic_is_integer: bool = True
        self._synthetic_limited: bool = False
        if config.synthetic_acceptance_length is not None:
            if not self._SUPPORTS_SYNTHETIC_ACCEPTANCE:
                raise ValueError(
                    "synthetic acceptance requires the greedy or sonic sampling "
                    "backend, or the flashinfer backend over sampled drafts"
                )
            al = config.synthetic_acceptance_length
            if not math.isfinite(al) or not 1 <= al <= config.max_draft_tokens_per_req:
                raise ValueError(
                    f"synthetic_acceptance_length {al} must be within the verify width "
                    f"[1, {config.max_draft_tokens_per_req}]"
                )
            self._synthetic_floor = math.floor(al)
            self._synthetic_frac = al % 1
            self._synthetic_is_integer = self._synthetic_frac == 0.0
            self._synthetic_generator = torch.Generator(
                device=config.device
            ).manual_seed(config.random_seed)
            self._synthetic_lengths = torch.full(
                (config.max_bs,),
                self._synthetic_floor,
                dtype=torch.int32,
                device=config.device,
            )

            if not self._synthetic_is_integer:
                self._synthetic_coins = torch.empty(
                    (config.max_bs,), device=config.device
                )
                # On CUDA one launch draws a step's lengths
                # (draw_synthetic_lengths), keyed by the seed and this counter.
                self._synthetic_seed = config.random_seed
                self._synthetic_step = torch.zeros(
                    (1,), dtype=torch.int32, device=config.device
                )

        # The admission whose sampling state was prepared in each slot.
        # A reused external request ID must still reset its previous state.
        pool_rows = config.max_req_pool_size + 1 if self._HAS_POOL_STATE else 0
        self._last_admission_per_slot: list[int | None] = [None] * pool_rows

        # Batch-aggregate facts (the Triton route/pad) follow the admissions
        # actually scheduled, not all prepared slots. A restored admission
        # already owns its slot, and equally sized resident batches may
        # alternate without any slot changing owners.
        self._batch_composition_epoch: int = 0
        self._last_step_admission_ids: tuple[int, ...] | None = None

        # Pool-indexed Triton kernels take int32 pool indices and a
        # pool-indexed offsets table; see _req_pool_indices_for_kernels and
        # _prepare_sampling_offsets. Backends with DP padding re-carve them.
        self._req_pool_indices_i32: torch.Tensor = torch.empty(
            (0,), dtype=torch.int32, device=config.device
        )
        self._sampling_offsets_pool: torch.Tensor | None = (
            torch.zeros(
                (config.max_req_pool_size + 1,), dtype=torch.int64, device=config.device
            )
            if self._USES_OFFSET_POOL
            else None
        )
        if self._USES_OFFSET_POOL:
            self._allocate_pool_index_buffer(config.max_bs)

        # Resolved once; None means maybe_broadcast is a no-op.
        self._tp_pg = None
        self._tp_src_global_rank: int | None = None
        if (
            config.enable_tp_sync
            and config.tp_group is not None
            and len(config.tp_group) > 1
        ):
            from tokenspeed.runtime.distributed.process_group_manager import (
                process_group_manager as pg_manager,
            )

            self._tp_pg = pg_manager.get_device_process_group(config.tp_group)
            self._tp_src_global_rank = config.tp_group[0]

        # Verify outputs, request_ends, and nan_flags live in one contiguous
        # int32 slab (_output_slab_buf). The leading verify_outputs_words slice
        # (_output_pack_buf) holds predict, accept_length, and accept_index so a
        # single TP broadcast syncs only the verify triple, while one packed D2H
        # ships predict, accept_length, request_ends, and nan_flags together.
        # Backends with DP padding re-carve the slab for their padded batch.
        self._max_output_rows: int = 0
        self._predict_max: int = 0
        self._request_ends_offset: int = 0
        self._nan_flags_offset: int = 0
        self._output_slab_buf: torch.Tensor = torch.empty(
            (0,), dtype=torch.int32, device=config.device
        )
        self._output_pack_buf: torch.Tensor = self._output_slab_buf
        self._host_outputs_buf: torch.Tensor = self._output_slab_buf
        self._predict_buf: torch.Tensor = self._output_slab_buf
        self._accept_length_buf: torch.Tensor = self._output_slab_buf
        self._accept_index_buf: torch.Tensor = self._output_slab_buf
        # Per row, whether the device ended the request; the executor's stop
        # conditions write it.
        self.request_ends_buf: torch.Tensor = self._output_slab_buf
        self._request_ends_buf: torch.Tensor = self._output_slab_buf
        self._nan_flags_buf: torch.Tensor = self._output_slab_buf
        self._d2h_pin_memory: bool = (
            config.device is not None
            and torch.device(config.device).type != "cpu"
            and is_pin_memory_available()
        )
        self._d2h_ring: list[_PinnedOutputSlot] = []
        self._d2h_ring_cursor: int = 0
        self._allocate_verify_outputs(config.max_bs, config.max_draft_tokens_per_req)

    @staticmethod
    def _pack_single_verify_result(
        tokens: torch.Tensor,
        *,
        predict: torch.Tensor,
        accept_index: torch.Tensor,
        accept_length: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write one output per request into caller-owned verify buffers.

        ``tokens`` and ``predict`` are [bs], ``accept_index`` is [bs, 1], and
        ``accept_length`` is [bs]. Lengths count emitted tokens, including the
        sole target token. Explicit destinations also serve DP-local buffers;
        this adapter performs no sampling, communication or count updates.
        """
        predict.copy_(tokens)
        accept_length.fill_(1)
        torch.arange(
            tokens.numel(),
            dtype=accept_index.dtype,
            device=accept_index.device,
            out=accept_index.view(-1),
        )
        return predict, accept_length

    def _verify_single(
        self, logits_output: LogitsProcessorOutput, sampling_info: SamplingBatchInfo
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, _ = self.sample(logits_output, sampling_info)
        bs = tokens.numel()
        return self._pack_single_verify_result(
            tokens,
            predict=self._predict_buf[:bs],
            accept_index=self._accept_index_buf[:bs].view(bs, 1),
            accept_length=self._accept_length_buf[:bs],
        )

    def _validate_draft_probs(
        self,
        draft_probs: torch.Tensor | None,
        num_tokens_per_req: int,
        *,
        shard_columns: int | None = None,
    ) -> torch.Tensor | None:
        """Check chain storage before touching RNG, logits or penalty counts."""
        if num_tokens_per_req == 1:
            return None
        if draft_probs is None:
            raise RuntimeError("Multi-token verify requires recorded FP32 draft_probs")
        # Include the reserved write slot after all resident request slots.
        pool_rows = self.config.max_req_pool_size + 1
        device = self._predict_buf.device
        expected_geometry = (
            num_tokens_per_req,
            shard_columns or self.config.vocab_size,
        )
        if (
            draft_probs.ndim != 3
            or draft_probs.shape[0] < pool_rows
            or draft_probs.device != device
            or draft_probs.dtype != torch.float32
            or not draft_probs.is_contiguous()
            or num_tokens_per_req > self.config.max_draft_tokens_per_req
            or tuple(draft_probs.shape[1:]) != expected_geometry
        ):
            raise RuntimeError(
                f"draft_probs geometry must cover {pool_rows} slots with contiguous "
                f"FP32 rows of shape {expected_geometry} on {device}, "
                f"got {tuple(draft_probs.shape)} {draft_probs.dtype} on {draft_probs.device}"
            )
        return draft_probs

    def _allocate_verify_outputs(self, max_rows: int, max_n: int) -> None:
        """Carve verify outputs, request_ends, and nan_flags out of one slab.

        Contiguous int32 slab layout:
        - ``[0, max_rows * max_n)``: ``predict``
        - ``[max_rows * max_n, max_rows * max_n + max_rows)``: ``accept_length``
        - ``[max_rows * max_n + max_rows, verify_words)``: ``accept_index``
        - ``[verify_words, verify_words + max_rows)``: ``request_ends``
        - ``[verify_words + max_rows, verify_words + 2 * max_rows)``: ``nan_flags``

        ``_output_pack_buf`` is the leading ``verify_words`` view sent by
        ``broadcast_verify_outputs``, keeping TP broadcast restricted to the
        verify triple. Each region is flat so ``[:bs * n].view(bs, n)`` is
        contiguous for any bs/n.
        """
        self._max_output_rows = max_rows
        self._predict_max = max_rows * max_n
        verify_words = verify_outputs_words(max_rows, max_n)
        self._allocate_output_pack(verify_words, max_rows)
        self._predict_buf = self._output_pack_buf[: self._predict_max]
        self._accept_length_buf = self._output_pack_buf[
            self._predict_max : self._predict_max + max_rows
        ]
        self._accept_index_buf = self._output_pack_buf[
            self._predict_max + max_rows : verify_words
        ]

    def request_ends_view(self, max_bs: int) -> torch.Tensor:
        """Return the ``[max_bs]`` int32 ``request_ends`` slice of the output slab."""
        if max_bs < 0 or max_bs > self._max_output_rows:
            raise ValueError(
                f"request_ends view size {max_bs} out of range [0, {self._max_output_rows}]"
            )
        return self._request_ends_buf[:max_bs]

    def nan_flags_view(self, max_bs: int) -> torch.Tensor:
        """Return the ``[max_bs]`` int32 ``nan_flags`` slice of the output slab."""
        if max_bs < 0 or max_bs > self._max_output_rows:
            raise ValueError(
                f"nan_flags view size {max_bs} out of range [0, {self._max_output_rows}]"
            )
        return self._nan_flags_buf[:max_bs]

    def _acquire_d2h_host_slot(
        self, size: int
    ) -> tuple[torch.Tensor, _PinnedOutputSlot | None]:
        """Acquire a free ring-buffered pinned host slab, or allocate fresh."""
        ring = self._d2h_ring
        ring_len = len(ring)
        if ring_len > 0:
            start = self._d2h_ring_cursor
            for offset in range(ring_len):
                idx = (start + offset) % ring_len
                slot = ring[idx]
                if slot.buf.numel() >= size and slot.is_free():
                    self._d2h_ring_cursor = (idx + 1) % ring_len
                    return slot.acquire(size), slot
        return (
            torch.empty(size, dtype=torch.int32, pin_memory=self._d2h_pin_memory),
            None,
        )

    def _allocate_output_pack(self, words: int, max_rows: int) -> None:
        """Allocate packed outputs, ``request_ends``, and ``nan_flags`` in one slab.

        ``_output_pack_buf`` is the leading ``words`` slice sent by
        ``broadcast_verify_outputs``. Both ``request_ends_buf`` and
        ``_nan_flags_buf`` start on 16-byte boundaries behind it so Triton
        kernels see aligned pointers and one D2H can ship all step outputs.
        """
        ends_at = -(-words // 4) * 4
        nan_flags_at = ends_at + -(-max_rows // 4) * 4
        slab_words = nan_flags_at + max_rows
        self._max_output_rows = max_rows
        self._request_ends_offset = ends_at
        self._nan_flags_offset = nan_flags_at
        self._output_slab_buf = torch.zeros(
            (slab_words,), dtype=torch.int32, device=self.config.device
        )
        self._output_pack_buf = self._output_slab_buf[:words]
        self._host_outputs_buf = self._output_slab_buf[: ends_at + max_rows]
        self.request_ends_buf = self._output_slab_buf[ends_at : ends_at + max_rows]
        self._request_ends_buf = self.request_ends_buf
        self._nan_flags_buf = self._output_slab_buf[nan_flags_at:slab_words]
        self._d2h_ring = [
            _PinnedOutputSlot(
                torch.empty(
                    (slab_words,), dtype=torch.int32, pin_memory=self._d2h_pin_memory
                )
            )
            for _ in range(_D2H_RING_SLOTS)
        ]
        self._d2h_ring_cursor = 0

    def _allocate_pool_index_buffer(self, max_rows: int) -> None:
        """Size the int32 pool-index staging buffer for up to ``max_rows`` rows."""
        self._req_pool_indices_i32 = torch.empty(
            (max_rows,), dtype=torch.int32, device=self.config.device
        )

    def _req_pool_indices_for_kernels(
        self, req_pool_indices: torch.Tensor, rows: int
    ) -> torch.Tensor:
        """The first ``rows`` pool indices as the int32 the pool kernels take.

        int64 indices (the scheduler's) are staged into a persistent buffer
        with an in-graph copy; int32 ones are handed over as they are.
        """
        req_pool_indices = req_pool_indices[:rows]
        if req_pool_indices.dtype == torch.int32:
            return req_pool_indices
        if req_pool_indices.dtype != torch.int64:
            raise ValueError(
                "pool-indexed sampling requires int32/int64 req_pool_indices, "
                f"got {req_pool_indices.dtype}"
            )
        out = self._req_pool_indices_i32[:rows]
        out.copy_(req_pool_indices, non_blocking=True)
        return out

    def _prepare_sampling_offsets(
        self, sampling_info: SamplingBatchInfo
    ) -> torch.Tensor:
        """Prepare just this sampler call's slots, on the sampling stream.

        Offsets are scratch for the pool-kernel ABI, not request state. Slot
        zero remains the padding sentinel; omitted/open-prefill rows do no work.
        """
        if sampling_info.valid_cache_lengths is None:
            raise ValueError(
                "Sampling offsets require valid_cache_lengths, including during "
                "warmup and CUDA graph capture"
            )
        from tokenspeed_kernel.ops.sampling import prepare_sampling_offsets

        assert self._sampling_offsets_pool is not None
        prepare_sampling_offsets(
            sampling_info.valid_cache_lengths,
            sampling_info.req_pool_indices,
            sampling_info.extend_lengths,
            out=self._sampling_offsets_pool,
        )
        return self._sampling_offsets_pool

    def warmup_sampling_offsets(self, valid_cache_lengths: torch.Tensor) -> None:
        """Compile the sampling-offset kernel for decode and extend batches.

        Addresses only padding slot 0 (which is never written) and is a no-op
        when this backend does not maintain a pool-indexed offset table.

        Args:
            valid_cache_lengths: Pool-indexed valid cache lengths tensor on
                this backend's device.
        """
        if self._sampling_offsets_pool is None:
            return
        device = self._sampling_offsets_pool.device
        sample_padding = torch.zeros((1,), dtype=torch.int64, device=device)
        ones_i32 = torch.ones((1,), dtype=torch.int32, device=device)
        for extend_lengths in (None, ones_i32):
            self._prepare_sampling_offsets(
                SamplingBatchInfo(
                    req_pool_indices=sample_padding,
                    valid_cache_lengths=valid_cache_lengths,
                    extend_lengths=extend_lengths,
                    vocab_size=self.config.vocab_size,
                    device=device,
                )
            )

    def warmup_prefill_sampling(self, logits: torch.Tensor | None) -> None:
        """Compile eager prefill sampling kernels during startup warmup.

        Implementations must address only scratch/padding state and must not
        advance any request RNG state. Default is a no-op.
        """
        del logits

    def warmup_verify_sampling(
        self,
        logits: torch.Tensor | None,
        *,
        num_tokens_per_req: int,
        draft_probs: torch.Tensor | None,
        draft_q: DraftTreeQ | None,
        variants: Sequence[str] | None = None,
    ) -> None:
        """Compile eager speculative verification kernels for declared variants.

        Implementations must address only scratch/padding state and must not
        advance any request RNG state. Default is a no-op.
        """
        del logits, num_tokens_per_req, draft_probs, draft_q, variants

    def broadcast_verify_outputs(self) -> None:
        """Broadcast the packed verify triple from tp_group[0] in one collective.

        Rank 0 wins on predict, accept_length and accept_index together,
        including stale rows past the live batch. No-op when sync is off or
        tp_size <= 1. Graph-safe.
        """
        self.maybe_broadcast(self._output_pack_buf)

    def accepted_path(self, bs: int, num_nodes: int) -> torch.Tensor:
        """``[bs, N]`` accepted path (root first, ``-1`` past it) of the last
        tree verify, as agreed across TP ranks."""
        return self._accept_index_buf[: bs * num_nodes].view(bs, num_nodes)

    def vocab_shard_top_k(self) -> int | None:
        """Most candidates per row this backend selects from vocabulary shards.

        A backend returning a count reads a ``LogitsProcessorOutput`` whose
        sampled rows stayed vocab-sharded (``vocab_shard``): it selects each
        row's best candidates per shard where its route needs no more, and
        gathers whole rows otherwise. None (the default) reads whole rows
        only, so the processor gathers them.
        """
        return None

    def supports_vocab_shard(
        self, dtype: torch.dtype, columns: int, tp_size: int
    ) -> bool:
        """Whether this backend selects candidates from vocabulary shards of this geometry.

        The default fits the shared shard selection (``vocab_shard_topk``) and
        merge at ``vocab_shard_top_k`` candidates.

        Args:
            dtype: The shard logits' dtype, as the processor hands them over.
            columns: Real vocabulary columns of the narrowest shard: every
                shard's, or the last one's where the vocabulary ends inside
                the padded head.
            tp_size: Ranks the vocabulary is sharded over.
        """
        from tokenspeed_kernel.ops.sampling import (
            vocab_shard_topk_supports,
            vocab_topk_merge_supports,
        )

        top_k = self.vocab_shard_top_k()
        return (
            top_k is not None
            and vocab_shard_topk_supports(dtype, columns, top_k)
            and vocab_topk_merge_supports(tp_size, top_k)
        )

    def verifies_vocab_shard_draft_probs(self) -> bool:
        """Whether ``verify`` takes ``draft_probs`` over each rank's vocabulary shard.

        With sharded target logits, a
        drafter whose head is sharded alike can then record each rank's
        columns of ``q`` only (``[P, N, V / tp]``), and never gather its
        logits. The default reads whole-vocabulary rows.
        """
        return False

    def warmup_vocab_shard_sampling(
        self,
        shard: SampledVocabShard,
        candidates: torch.Tensor,
        *,
        draft_q: DraftTreeQ | None,
        with_vocab_mask: bool,
        draft_probs: torch.Tensor | None,
    ) -> None:
        """Compile what ``sample`` and ``verify`` run on vocabulary shards.

        A backend whose ``vocab_shard_top_k`` returns a count overrides it.
        Startup calls it on every TP rank before serving.

        Args:
            shard: Shard logits of the processor that feeds this backend,
                one row per column of ``candidates``.
            candidates: One request's ``[1, N]`` verify window, in the dtype
                and width the server verifies.
            draft_q: The draft q every verify reads, or None when the server
                verifies without one.
            with_vocab_mask: Whether the server applies grammar masks.
            draft_probs: The runtime's dense draft distributions every verify
                reads (whole rows, or this rank's columns), or None.

        Raises:
            NotImplementedError: This backend reads whole rows only.
        """
        raise NotImplementedError(
            f"{type(self).__name__} reads whole rows only; it has no "
            "vocab-shard sampling to warm"
        )

    def create_dflash_verify(self, drafter):
        """Bind a provider for the sampler's recorded proposal law."""
        from tokenspeed.runtime.execution.drafter.dflash_verify import DFlashVerifyState

        return DFlashVerifyState.create(
            width=drafter.spec_num_tokens,
            max_bs=drafter.input_buffers.max_bs,
            device=drafter.device,
            mapping=drafter.target_model.mapping,
            variants=self.cuda_graph_capture_variants(drafter.spec_num_tokens),
        )

    def packed_profile_variants(self, verify_width: int) -> tuple[str, ...]:
        """Replay variants reachable by packed verification."""
        return tuple(
            dict.fromkeys(
                (
                    CUDA_GRAPH_VARIANT_DEFAULT,
                    *self.cuda_graph_capture_variants(verify_width),
                )
            )
        )

    def packed_profile_sampling_parameters(self, variant: str) -> tuple[int, float]:
        """Representative target filters for startup decode measurements."""
        return 1 << 30, 1.0

    def packed_verify_kinds(self) -> frozenset[str]:
        """Supported CSR proposal laws, independent of the legacy packed flag."""
        return frozenset()

    # Optional whole-row checks for the dense P/D payload before the H2D copy.
    validate_remote_draft: Callable[[list[int], np.ndarray], bool] | None = None
    # Whether local decode handoffs verify recorded dense proposals on every
    # round, even without an explicit anchor.
    validates_local_drafts: bool = False

    # Context-only drafters may use a local verifier that owns its own q pool.
    # A provider returns the FP32 mass for each ID in [batch, steps].
    local_draft_mass: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None

    def reads_sparse_draft_q(self) -> bool:
        """Whether ``verify`` reads DFlash2's sparse ``RuntimeStates.future_draft_q``
        rather than the dense ``RuntimeStates.draft_probs`` rows."""
        return False

    def reads_only_argmax(self) -> bool:
        """Whether ``sample`` and ``verify`` need nothing of the target logits
        but each row's argmax, which they then take from
        ``LogitsProcessorOutput.next_token_ids``."""
        return False

    def configure_dp_sampling(self, runtime: DpSamplingRuntimeConfig) -> None:
        """Configure optional DP sampling state.

        Stateless or unsupported backends ignore this; DP-capable backends
        override it to initialize backend-local communication buffers.
        """

    def create_draft_sampler(
        self, *, runtime_states, input_buffers, spec_num_tokens, vocab_map
    ):
        """Pair the proposal writer with the verifier and its random streams."""
        from tokenspeed.runtime.execution.drafter.speculative_sampling import (
            DraftProposalSampler,
        )

        return DraftProposalSampler(
            pools=self.speculative_sampling_pools(),
            runtime_states=runtime_states,
            input_buffers=input_buffers,
            spec_num_tokens=spec_num_tokens,
            sampling_stream=self.config.sampling_stream,
            vocab_map=vocab_map,
            device=runtime_states.draft_probs.device,
        )

    def speculative_sampling_pools(self) -> SpeculativeSamplingPools:
        """The pool-indexed scalars a chain drafter samples its proposals with.

        Raises:
            NotImplementedError: This backend cannot provide proposal parameters.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no draft probability verifier"
        )

    def maybe_broadcast(self, *tensors: torch.Tensor) -> None:
        """Broadcast each tensor from tp_group[0] so all attention-TP ranks
        agree. No-op when sync is off or tp_size <= 1. Graph-safe."""
        if self._tp_pg is None:
            return
        for t in tensors:
            if (
                self.config.tp_group is not None
                and get_global_backend().broadcast_from_first_rank(
                    t, self.config.tp_group
                )
            ):
                continue
            dist.broadcast(t, src=self._tp_src_global_rank, group=self._tp_pg)

    def set_prefill_chunks(
        self,
        prefix_lengths: Sequence[int],
        input_lengths: Sequence[int],
        prompt_lengths: Sequence[int],
    ) -> None:
        """Describe the next step's leading prefill rows before prepare_step.

        An unfinished chunk's provisional sample is discarded. Backends can
        use the host lengths to avoid committing RNG or token history for it.
        """

        if self._prefill_state is not None:
            self._prefill_state.set_chunks(
                prefix_lengths, input_lengths, prompt_lengths
            )

    def prepare_step(
        self,
        admission_ids: Sequence[int],
        request_pool_indices: list[int],
        sampling_params_list: list[SamplingParams],
        num_tokens_per_req: int = 1,
    ) -> None:
        """Called once per step, outside the CUDA graph.

        Synthetic lengths refresh even for backends without pool state so
        graph replay sees fresh lengths. Pool-state backends also perform:

        1. Flip detection: a slot's admission identity changed since last step.
           External request IDs can be reused after retirement. Delegates to
           _reset_slot which scatters all per-slot persistent state
           (scalars, counts, bias, generators).
        2. Per-step dynamic refill: coin buffers, etc. Delegated to the
           subclass via _prepare_step_hook.

        Stateless backends (greedy) skip these two pool-state phases.
        """

        self._prepare_synthetic_acceptance()
        if not self._HAS_POOL_STATE:
            return

        assert (
            len(admission_ids) == len(request_pool_indices) == len(sampling_params_list)
        ), (
            f"prepare_step expects aligned per-request lists; got "
            f"admissions={len(admission_ids)}, pool_indices={len(request_pool_indices)}, "
            f"sp_list={len(sampling_params_list)}"
        )

        pool_rows = len(self._last_admission_per_slot)
        step_admission_ids = tuple(admission_ids)
        membership_changed = step_admission_ids != self._last_step_admission_ids
        for admission_id, pool_idx, sp in zip(
            admission_ids, request_pool_indices, sampling_params_list
        ):
            assert (
                0 <= pool_idx < pool_rows
            ), f"pool_idx {pool_idx} out of range [0, {pool_rows}) for admission_id={admission_id}"
            if self._last_admission_per_slot[pool_idx] != admission_id:
                self._reset_slot(pool_idx, sp)
                self._last_admission_per_slot[pool_idx] = admission_id
                membership_changed = True
        if membership_changed:
            self._batch_composition_epoch += 1
        self._last_step_admission_ids = step_admission_ids

        if self._prefill_state is not None:
            self._prefill_state.prepare(capture=False)
        self._prepare_step_hook(
            num_tokens_per_req=num_tokens_per_req,
            bs=len(request_pool_indices),
            request_pool_indices=request_pool_indices,
        )

    def prepare_capture(self, bs: int, num_tokens_per_req: int = 1) -> None:
        """Refill buffers before capture/warm-up without slot ownership changes.

        Synthetic lengths and backend RNG buffers must be written before
        capture so captured operations read initialized persistent storage.
        Capture must not advance the synthetic sequence seen by serving.
        """
        synthetic_generator = self._synthetic_generator
        synthetic_state = (
            synthetic_generator.get_state() if synthetic_generator is not None else None
        )
        synthetic_step = (
            None if self._synthetic_is_integer else self._synthetic_step.clone()
        )
        try:
            self._prepare_synthetic_acceptance()
            if self._prefill_state is not None:
                self._prefill_state.prepare(capture=True)
            self._prepare_step_hook(
                num_tokens_per_req=num_tokens_per_req,
                bs=bs,
                request_pool_indices=None,
            )
        finally:
            if synthetic_state is not None:
                synthetic_generator.set_state(synthetic_state)
            if synthetic_step is not None:
                self._synthetic_step.copy_(synthetic_step)

    def _prepare_synthetic_acceptance(self) -> None:
        if self._synthetic_lengths is None:
            return
        if self._synthetic_is_integer:
            if self._synthetic_limited:
                self._synthetic_lengths.fill_(self._synthetic_floor)
                self._synthetic_limited = False
            return
        # Refill outside capture, like the rejection sampler's coin buffers.
        if self._synthetic_lengths.is_cuda:
            # One launch, keyed by a device step counter: no host state.
            draw_synthetic_lengths(
                self._synthetic_lengths,
                self._synthetic_step,
                self._synthetic_seed,
                self._synthetic_frac,
                self._synthetic_floor,
            )
            return
        # A private device generator avoids host copies and global RNG state.
        self._synthetic_coins.uniform_(generator=self._synthetic_generator)
        torch.lt(
            self._synthetic_coins, self._synthetic_frac, out=self._synthetic_lengths
        )
        self._synthetic_lengths.add_(self._synthetic_floor)

    def synthetic_lengths(
        self, candidates: torch.Tensor, row_offset: int
    ) -> torch.Tensor:
        """Read lengths in full-batch order; row_offset skips any prefill rows."""
        bs, n = candidates.shape
        return self._synthetic_lengths[row_offset : row_offset + bs].clamp(max=n)

    def limit_synthetic_acceptance(
        self, force_single_token: torch.Tensor, row_offset: int
    ) -> None:
        """Bootstrap rows without draft candidates must sample one target token."""
        self._synthetic_lengths[
            row_offset : row_offset + force_single_token.numel()
        ].masked_fill_(force_single_token, 1)
        self._synthetic_limited = True

    @staticmethod
    def sample_synthetic_targets(
        target_probs: torch.Tensor,
        lengths: torch.Tensor,
        slots: torch.Tensor,
        seeds: torch.Tensor,
        frontiers: torch.Tensor,
        *,
        deferred_target: DeferredTargetProbs | None = None,
    ) -> torch.Tensor:
        """Draw each row's correction/bonus token from the target distribution.

        Args:
            target_probs: ``[bs, N, V]`` verify target probabilities (after
                temperature / top-k / top-p; filtered rows only when
                ``deferred_target`` is provided).
            lengths: ``[bs]`` synthetic lengths in ``[1, N]``; the token lands
                at verify position ``length - 1``.
            slots: ``[bs]`` request slots in target row order.
            seeds: Pool-indexed int64 request seeds.
            frontiers: Pool-indexed accepted input lengths before forward.
            deferred_target: Optional deferred target descriptors for uncut
                and greedy rows.

        Returns:
            ``[bs]`` int64 token ids. Position-keyed Gumbel-max sampling:
            greedy rows return their argmax; zero-probability tokens cannot win.
        """
        return sample_synthetic_targets(
            target_probs,
            lengths,
            slots,
            seeds,
            frontiers,
            deferred_target=deferred_target,
        )

    def write_synthetic_outputs(
        self,
        candidates: torch.Tensor,
        targets: torch.Tensor,
        lengths: torch.Tensor,
        predict: torch.Tensor,
        accept_index: torch.Tensor,
        accept_length: torch.Tensor,
    ) -> None:
        """Commit a draft prefix followed by its target correction/bonus token.

        ``targets`` is each row's token, or its ``[bs, n]`` target row whose
        token at the cutoff is taken; ``lengths`` past ``n`` count as ``n``.
        """
        write_synthetic_verify_outputs(
            candidates, targets, lengths, predict, accept_index, accept_length
        )

    def cuda_graph_capture_variants(self, num_tokens_per_req: int) -> tuple[str, ...]:
        """Return sampler-specific CUDA graph variants to capture."""
        return (CUDA_GRAPH_VARIANT_DEFAULT,)

    def prepare_capture_variant(
        self,
        bs: int,
        num_tokens_per_req: int,
        variant: str,
    ) -> None:
        if variant != CUDA_GRAPH_VARIANT_DEFAULT:
            raise ValueError(f"Unsupported CUDA graph variant: {variant}")
        self.prepare_capture(bs=bs, num_tokens_per_req=num_tokens_per_req)

    def cuda_graph_replay_variant(self, num_tokens_per_req: int) -> str:
        return CUDA_GRAPH_VARIANT_DEFAULT

    def _prepare_step_hook(
        self,
        num_tokens_per_req: int,
        bs: int,
        request_pool_indices: list[int] | None,
    ) -> None:
        """Subclass hook for per-step dynamic state (coin buffers, etc).
        request_pool_indices=None is the capture path; otherwise the CPU
        list from forward_op.request_pool_indices.
        Default: no-op."""

    def _reset_slot(self, pool_idx: int, sp: SamplingParams) -> None:
        """Scatter all per-slot persistent state for a newly-assigned slot.
        Called from prepare_step on flip. Stateful backends override."""
        raise NotImplementedError

    def reset_capture_state(self) -> None:
        """Clear any per-pool state that warm-up iterations may have dirtied
        before CUDA graph capture. Warm-up runs sample()/verify() against
        pool row 0 (see ForwardStepRunner capture path); stateful backends
        override this to zero whatever row 0 accumulates. Default: no-op."""

    # ------------------------------------------------------------------
    # Slot-state image (SlotStateExporter)
    # ------------------------------------------------------------------

    def slot_state_rows(self, slot: int) -> list[torch.Tensor]:
        """The per-slot Device rows a retraction snapshot images, in a fixed order.

        Everything ``_reset_slot`` scatters for a new occupant -- the
        sampling scalars, the penalty counts, the logit bias -- because the
        restore suppresses that reset for the restored slot. A stateless
        backend keeps the empty default.
        """
        del slot
        return []

    def slot_state_bytes(self) -> int:
        # A pool-stateful backend images the prepared marker ahead of its
        # payload (``slot_state.py``); a stateless one images nothing.
        if not self._HAS_POOL_STATE:
            return 0
        return PREPARED_MARKER_BYTES + self._slot_payload_bytes()

    def _slot_payload_bytes(self) -> int:
        """Bytes of the slot's rows behind the marker; subclasses add theirs."""
        return slot_state_image_bytes(self.slot_state_rows(0))

    def _export_slot_payload(self, slot: int, out: torch.Tensor, stream) -> None:
        pack_slot_rows(self.slot_state_rows(slot), out, stream)

    def _import_slot_payload(self, slot: int, src: torch.Tensor, stream) -> None:
        unpack_slot_rows(self.slot_state_rows(slot), src, stream)

    def export_slot_state(
        self, slot: int, out: torch.Tensor, stream, *, admission_id: int
    ) -> None:
        if not self._HAS_POOL_STATE:
            return
        # The slot holds ``admission_id``'s state only once prepare_step ran a
        # forward for it there; a victim retracted before its first forward
        # (a PD decode role's landed request) still holds the previous
        # occupant's, so the image carries the marker alone.
        prepared = self._last_admission_per_slot[slot] == admission_id
        write_prepared_marker(out, prepared)
        if prepared:
            self._export_slot_payload(slot, out[PREPARED_MARKER_BYTES:], stream)

    def import_slot_state(
        self, slot: int, src: torch.Tensor, stream, *, admission_id: int
    ) -> None:
        if not self._HAS_POOL_STATE:
            return
        if read_prepared_marker(src):
            self._import_slot_payload(slot, src[PREPARED_MARKER_BYTES:], stream)
            # The next prepare_step sees the same admission and preserves
            # the restored rows instead of initializing a new occupant.
            self._last_admission_per_slot[slot] = admission_id
        else:
            # Nobody's: the first prepare_step resets the slot from the
            # request's own SamplingParams, as it would have unretracted.
            self._last_admission_per_slot[slot] = None

    def get_packed_output_d2h(
        self,
        output_tokens: torch.Tensor,
        output_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """One D2H of the output tokens, their lengths and ``request_ends_buf``.

        Applies when both outputs alias into ``_output_pack_buf``, where
        ``verify()`` lands them (and a backend's ``sample()`` may). Otherwise
        returns None and the caller falls back to one D2H each.
        """
        if (
            output_tokens.data_ptr() != self._output_pack_buf.data_ptr()
            or output_lengths.data_ptr() != self._accept_length_buf.data_ptr()
        ):
            return None
        n_t = output_tokens.numel()
        n_l = output_lengths.numel()
        # Copy the leading output pack and request_ends in one host transfer.
        size = self._host_outputs_buf.numel()
        cpu_pack, slot = self._acquire_d2h_host_slot(size)
        cpu_pack.copy_(self._host_outputs_buf, non_blocking=True)
        tokens_cpu = cpu_pack[:n_t].view(output_tokens.shape)
        lengths_cpu = cpu_pack[self._predict_max : self._predict_max + n_l]
        ends_cpu = cpu_pack[-self.request_ends_buf.numel() :]
        if slot is not None:
            done_event = None
            if output_tokens.device.type != "cpu":
                done_event = torch.get_device_module(output_tokens.device).Event()
                done_event.record()
            slot.done_event = done_event
        return tokens_cpu, lengths_cpu, ends_cpu

    def copy_packed_step_outputs_d2h(
        self,
        output_tokens: torch.Tensor,
        output_lengths: torch.Tensor,
        request_ends: torch.Tensor,
        nan_flags: torch.Tensor | None,
        *,
        done_event: object | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
        """Copy predict, accept_length, request_ends, and optional nan_flags in one D2H.

        Applies when each contiguous device tensor aliases its slice of
        ``_output_slab_buf``. Uses the event- and weakref-fenced pinned host
        ring to avoid per-step ``cudaHostAlloc`` while never overwriting a slot
        still in flight on the GPU or held by the completion thread. Returns
        ``None`` when any tensor does not alias the slab so the caller falls
        back to individual copies.

        Args:
            output_tokens: Device int32 token tensor.
            output_lengths: Device int32 accepted-length tensor.
            request_ends: Device int32 per-request end flags.
            nan_flags: Optional device int32 per-request NaN/invalid flags.
            done_event: Device event recorded on the active D2H stream right
                after this copy so the ring slot cannot be reused while DMA is
                still running, or ``None`` on synchronous CPU execution.

        Returns:
            ``(tokens_cpu, lengths_cpu, request_ends_cpu, nan_flags_cpu)``
            views into one host slab, or ``None`` for incompatible views.

        Raises:
            ValueError: A device copy has no completion event.
        """
        n_t = output_tokens.numel()
        n_l = output_lengths.numel()
        bs = request_ends.numel()
        if (
            bs <= 0
            or not output_tokens.is_contiguous()
            or not output_lengths.is_contiguous()
            or not request_ends.is_contiguous()
            or output_tokens.dtype != torch.int32
            or output_lengths.dtype != torch.int32
            or request_ends.dtype != torch.int32
            or output_tokens.data_ptr() != self._output_slab_buf.data_ptr()
            or output_lengths.data_ptr() != self._accept_length_buf.data_ptr()
            or request_ends.data_ptr() != self._request_ends_buf.data_ptr()
            or n_t > self._predict_max
            or n_l > self._max_output_rows
            or bs > self._max_output_rows
        ):
            return None
        if nan_flags is not None:
            if (
                not nan_flags.is_contiguous()
                or nan_flags.dtype != torch.int32
                or nan_flags.data_ptr() != self._nan_flags_buf.data_ptr()
                or nan_flags.numel() != bs
            ):
                return None
            size = self._nan_flags_offset + bs
        else:
            size = self._request_ends_offset + bs
        if done_event is None and self._output_slab_buf.device.type != "cpu":
            raise ValueError("Asynchronous packed copies require a done_event")
        cpu_pack, slot = self._acquire_d2h_host_slot(size)
        cpu_pack.copy_(self._output_slab_buf[:size], non_blocking=True)
        tokens_cpu = cpu_pack[:n_t].view(output_tokens.shape)
        lengths_cpu = cpu_pack[self._predict_max : self._predict_max + n_l]
        ends_cpu = cpu_pack[self._request_ends_offset : self._request_ends_offset + bs]
        if nan_flags is not None:
            nan_cpu = cpu_pack[self._nan_flags_offset : self._nan_flags_offset + bs]
        else:
            nan_cpu = None
        if slot is not None:
            slot.done_event = done_event
        return tokens_cpu, lengths_cpu, ends_cpu, nan_cpu

    @abstractmethod
    def sample(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    @abstractmethod
    def verify(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        candidates: torch.Tensor,
        *,
        tree: TreeVerifyBatch | None,
        query_start_loc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Verify each request's draft window.

        ``tree`` is the draft tree (``None`` for a chain) and requires
        ``supports_tree_verify``; tree verification leaves its agreed path
        in ``accepted_path``.

        Only backends declaring ``supports_packed_verify`` accept
        ``query_start_loc``: ``[bs + 1]`` CSR offsets into the target logits.
        Request i uses rows ``[query_start_loc[i], query_start_loc[i + 1])``;
        trailing logits rows may be graph padding. Candidates remain
        ``[bs, N]`` at the native width, and outputs remain flat ``[bs * N]``
        tokens plus ``[bs]`` accepted lengths, including the residual or bonus
        token. Only each output's accepted prefix is valid. Unsupported
        backends must reject packed offsets rather than ignore them; callers
        omit the keyword for backends that do not declare the capability.
        """
