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

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.sampling import (
    FUSED_SMALL_K_MAX_DRAFT,
    FUSED_SMALL_K_MAX_K,
    FUSED_SMALL_K_MAX_VOCAB,
    FUSED_SMALL_K_MIN_VOCAB,
)
from tokenspeed_kernel.ops.sampling import argmax as sampling_argmax
from tokenspeed_kernel.ops.sampling import (
    chain_verify_coins,
    fused_small_k_chain_verify,
    fused_small_k_sample,
    fused_small_k_supports,
)
from tokenspeed_kernel.ops.sampling.block_verify import block_speculative_sampling
from tokenspeed_kernel.ops.sampling.cuda import (
    block_speculative_sampling_sparse_q,
    chain_speculative_sampling_sparse_q,
    chain_speculative_sampling_target_only,
    deferred_chain_verify_supports,
)
from tokenspeed_kernel.ops.sampling.cuda import (
    fused_topk_topp_available as _FUSED_TOPK_TOPP_AVAILABLE,
)
from tokenspeed_kernel.ops.sampling.cuda import (
    fused_topk_topp_prepare,
    fused_topk_topp_renorm,
)
from tokenspeed_kernel.ops.sampling.cuda import (
    sparse_speculative_sampling_available as _SPARSE_SPECULATIVE_SAMPLING_AVAILABLE,
)
from tokenspeed_kernel.ops.sampling.flashinfer import (
    DeferredTargetProbs,
    softmax,
    softmax_batch_invariant,
    top_k_renorm_prob,
    top_k_top_p_sampling_from_probs,
    top_p_renorm_prob,
    try_verify_softmax,
    try_verify_softmax_deferred,
    verify_softmax_deferred_supports,
)
from tokenspeed_kernel.ops.sampling.triton import (
    gather_and_expand_scalars,
    gumbel_sample_from_pools_generic,
)
from tokenspeed_kernel.platform import pdl_enabled

from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.distributed.dp_sampling_comm import DpSamplingComm
from tokenspeed.runtime.execution.drafter.eagle_harness.tree_verify import (
    TreeRejectionSampler,
)
from tokenspeed.runtime.execution.slot_state import aligned_slot_state_bytes
from tokenspeed.runtime.sampling.backends.base import (
    CUDA_GRAPH_VARIANT_DEFAULT,
    SPECULATIVE_ACCEPT_THRESHOLD_ACC,
    SPECULATIVE_ACCEPT_THRESHOLD_SINGLE,
    SamplingBackend,
    SamplingBackendConfig,
    SpeculativeSamplingPools,
    padded_sampling_rows,
)
from tokenspeed.runtime.sampling.backends.dspark_renorm import (
    _FUSED_TOPK_TOPP_MIN_VOCAB,
)
from tokenspeed.runtime.sampling.backends.dspark_renorm import (
    dspark_topk_topp_workspace_size as _dspark_topk_topp_workspace_size,
)
from tokenspeed.runtime.sampling.backends.dspark_renorm import (
    renorm_dspark_probabilities as _renorm_dspark_probabilities,
)
from tokenspeed.runtime.sampling.backends.greedy import (
    _verify_chain_greedy,
    verify_packed_chain_greedy,
)
from tokenspeed.runtime.sampling.dp_sampling_config import (
    DpSamplingRuntimeConfig,
    slice_dp_vocab_mask,
)
from tokenspeed.runtime.sampling.prefill import PrefillSamplingState
from tokenspeed.runtime.sampling.sampling_batch_info import DRAFT_REJECT_THRESHOLD
from tokenspeed.runtime.sampling.sampling_params import _TOP_K_DISABLED
from tokenspeed.runtime.sampling.tree_verify import (
    accepted_path_rows,
)
from tokenspeed.runtime.sampling.utils import (
    coin_eps,
    gather_packed_token_logprobs,
    gather_token_logprobs,
)
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.nvtx import nvtx_range

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.sampling.tree_verify import DraftTreeQ, TreeVerifyBatch


# Greedy requests normalize to top_k=1 and ride the pool route, whose
# stochastic kernels resolve EXACT logit ties in reduction order: run-stable,
# not batch-invariant. Under the bitwise envelope (rl-bitwise) the helpers
# below give greedy rows the canonical lowest-index argmax instead. Both are
# elementwise over rows, so the graph-captured path stays one path.


def canonical_greedy_tokens(
    logits: torch.Tensor, top_ks: torch.Tensor, token_ids: torch.Tensor
) -> torch.Tensor:
    """Replace greedy rows' sampled tokens with the lowest-index argmax.

    Args:
        logits: ``[bs, vocab]`` logits the greedy choice maximizes.
        top_ks: ``[bs]`` per-row top-k; greedy rows carry 1.
        token_ids: ``[bs]`` tokens the pool route sampled.

    Returns:
        ``[bs]`` tokens in ``token_ids``' dtype.
    """
    greedy_rows = top_ks == 1
    canonical = sampling_argmax(logits, active_mask=greedy_rows)
    return torch.where(greedy_rows, canonical.to(token_ids.dtype), token_ids)


def canonical_greedy_verify(
    *,
    logits: torch.Tensor,
    top_ks: torch.Tensor,
    candidates: torch.Tensor,
    predict: torch.Tensor,
    accept_index: torch.Tensor,
    accept_length: torch.Tensor,
) -> None:
    """Rewrite greedy rows' verify outputs with the exact-match chain rule.

    Without ties the one-hot target makes chain speculative sampling accept
    exactly the drafts that equal the argmax, so this changes only tied rows.

    Args:
        logits: ``[bs * n, vocab]`` flat verify logits.
        top_ks: ``[bs * n]`` per-position top-k; greedy requests carry 1.
        candidates: ``[bs, n]`` draft chains.
        predict: ``[bs * n]`` int32 predictions, rewritten in place.
        accept_index: ``[bs, n]`` int32 accepted positions, rewritten in place.
        accept_length: ``[bs]`` int32 accepted draft counts (before the bonus
            token is added), rewritten in place.
    """
    bs, n = candidates.shape
    greedy_positions = top_ks == 1
    target_predict = sampling_argmax(logits, active_mask=greedy_positions).reshape(
        bs, n
    )
    # Greedy rows need all target slots initialized for the logprob gather;
    # the GPU mask leaves stochastic rows untouched, including rejected tails.
    _verify_chain_greedy(
        predicts=predict,
        accept_index=accept_index,
        accept_token_num=accept_length,
        candidates=candidates.to(torch.int32),
        target_predict=target_predict,
        batch_size=bs,
        num_draft_tokens=n,
        active_mask=greedy_positions.view(bs, n)[:, 0],
    )


CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K = "flashinfer_small_k"


class FlashInferSamplingBackend(SamplingBackend):
    """Fast backend: fused softmax(temperature) + top_k_top_p_sampling_from_probs
    for stochastic single-step sampling; cuda chain kernels (greedy +
    rejection) for multi-step verification.

    Scope is deliberately narrow — temperature / top_k / top_p only —
    keeping the hot path to 2 kernels. Requests asking for min_p, penalties,
    or logit_bias are silently ignored; use `flashinfer_full` if any of those
    matter for the workload.

    ``config.sampling_stream == "per-request"`` swaps the single-step kernel
    for the Gumbel-max pool route (``_sample_per_request``), including
    verification at N == 1. Multi-token chain verification uses independent
    coins for each round, keyed by request seed and first target position.
    Sampled adaptive V4.1 DSpark uses position-keyed CuTe probability sampling
    for every width.
    """

    _HAS_POOL_STATE = True
    supports_tree_verify = True
    supports_packed_verify: bool = True
    supports_packed_verify_filters: bool = True
    _SUPPORTS_DP_VERIFY = True
    _SUPPORTS_FUSED_SMALL_K = True
    _SUPPORTS_OUTPUT_CUMULATIVE_PROBS = True
    # Only over sampled drafts (speculative sampling); checked in __init__.
    _SUPPORTS_SYNTHETIC_ACCEPTANCE = True
    # Maximum chain width supported by ``block_speculative_sampling_sparse_q``.
    _SPARSE_BLOCK_MAX_WIDTH = 32

    def __init__(self, config: SamplingBackendConfig) -> None:
        self._dspark_sampling = bool(
            global_server_args_dict["enable_dsv41_adaptive_dspark"]
            and config.max_draft_tokens_per_req > 1
        )
        if self._dspark_sampling and (
            config.sampling_stream != "per-request"
            or global_server_args_dict["speculative_rejection_sample_method"]
            != "standard"
            or config.synthetic_acceptance_length is not None
        ):
            raise ValueError(
                "sampled adaptive DSpark requires the per-request sampling stream, "
                "standard rejection sampling, and no synthetic acceptance length"
            )
        # The rejection method is a server-wide choice read from the server
        # args like ``numerics``; block verification only applies under
        # speculative sampling.
        self._block_verify = (
            global_server_args_dict["speculative_rejection_sample_method"] == "block"
            and config.max_draft_tokens_per_req > 1
        )
        super().__init__(config)
        # Batch sampling and tree verify need legacy generators and coin
        # refills. Sampled adaptive DSpark uses its own position-keyed sampler.
        self._uses_legacy_coins = not self._dspark_sampling and (
            config.sampling_stream != "per-request" or config.draft_tree
        )
        if self._uses_legacy_coins:
            self._prefill_state = PrefillSamplingState(count_weights=None)
        self._init_dp_sampling(config)
        self._init_shared_buffers(config)
        self._init_pool_scalars(config)
        self._tree_sampler = TreeRejectionSampler(self._dp_max_pad_bs, config.device)
        # Auto-routing state for direct-from-logits small-K fusion (both eager
        # and CUDA-graph variant selection). Refreshed only when batch
        # membership changes in prepare_step().
        self._all_small_k_batch: bool = False
        self._small_k_epoch: int = -1
        self._fused_small_k_sample_warmed_dtypes: set[torch.dtype] = set()
        self._fused_small_k_verify_warmed_dtypes: set[torch.dtype] = set()
        self._fused_small_k_verify_warmed_keys: set[tuple[torch.dtype, bool]] = set()
        # Reusable 4-slot contiguous CPU pinned ring buffers for legacy coin H2D
        # refills (eliminates 2x per-step cudaHostAlloc/cudaFreeHost on
        # ts-forward; resides strictly in host pinned RAM with 0 B GPU memory).
        self._coin_ring_slots: int = 4
        self._coin_ring_cursor: int = 0
        self._cpu_coins_ring: torch.Tensor | None = None
        self._cpu_final_coins_ring: torch.Tensor | None = None
        self._cpu_coins_scratch: torch.Tensor | None = None
        if self._uses_legacy_coins:
            pinned = torch.cuda.is_available()
            self._cpu_coins_ring = torch.empty(
                (
                    self._coin_ring_slots,
                    self._dp_max_pad_bs,
                    config.max_draft_tokens_per_req,
                ),
                dtype=torch.float32,
                pin_memory=pinned,
            )
            self._cpu_final_coins_ring = torch.empty(
                (self._coin_ring_slots, self._dp_max_pad_bs),
                dtype=torch.float32,
                pin_memory=pinned,
            )
            self._cpu_coins_scratch = torch.empty(
                (self._dp_max_pad_bs, config.max_draft_tokens_per_req + 1),
                dtype=torch.float32,
            )
        if _FUSED_TOPK_TOPP_AVAILABLE:
            # Pre-create the fused renorm side stream: cudaStreamCreate is
            # illegal inside capture, and verify() runs from the captured graph.
            fused_topk_topp_prepare(config.device)

    def _init_dp_sampling(self, config: SamplingBackendConfig) -> None:
        self._dp_tp_group = config.tp_group
        self._dp_tp_size = (
            len(self._dp_tp_group) if self._dp_tp_group is not None else 1
        )
        self._dp_rank = 0
        self._dp_comm: DpSamplingComm | None = None
        self._dp_comm_vocab_size = 0

        if self._dp_tp_size <= 1:
            self._dp_max_pad_bs = config.max_bs
            self._dp_max_reqs_per_rank = config.max_bs
            return

        self._dp_max_pad_bs = padded_sampling_rows(config.max_bs, self._dp_tp_size)
        self._dp_max_reqs_per_rank = self._dp_max_pad_bs // self._dp_tp_size

    def configure_dp_sampling(self, runtime: DpSamplingRuntimeConfig) -> None:
        if not runtime.enabled:
            return
        if (
            runtime.vocab_size is None
            or runtime.max_bucket_bs is None
            or runtime.topology is None
            or runtime.device is None
        ):
            raise RuntimeError("enabled DP sampling runtime is incomplete")
        topology = runtime.topology
        if topology.tp_size != self._dp_tp_size:
            raise RuntimeError(
                f"DP sampling runtime tp_size={topology.tp_size} "
                f"does not match backend tp_size={self._dp_tp_size}"
            )
        if topology.tp_group != self._dp_tp_group:
            raise RuntimeError("DP sampling runtime tp_group does not match backend")
        if self._dp_tp_group is None:
            raise RuntimeError("dp_sampling requires a tp_group")
        self._dp_rank = topology.tp_rank
        if runtime.max_bucket_bs > self._dp_max_pad_bs:
            raise RuntimeError(
                f"DP sampling max_bucket_bs={runtime.max_bucket_bs} exceeds "
                f"backend max_pad_bs={self._dp_max_pad_bs}"
            )
        if runtime.vocab_size % self._dp_tp_size != 0:
            raise RuntimeError(
                f"DP sampling vocab_size={runtime.vocab_size} must be divisible by "
                f"tp_size={self._dp_tp_size}"
            )
        self._init_dp_verify_buffers(runtime.device)
        if runtime.vocab_size == self._dp_comm_vocab_size:
            return
        if self._dp_comm is not None and self._dp_comm.is_initialized:
            raise RuntimeError("Cannot resize DP sampling comm after use")
        self._dp_comm_vocab_size = runtime.vocab_size
        self._dp_comm = DpSamplingComm(
            tp_size=self._dp_tp_size,
            rank=self._dp_rank,
            group=self._dp_tp_group,
            max_pad_bs=self._dp_max_pad_bs,
            num_tokens_per_req=runtime.num_tokens_per_req,
            vocab_size=runtime.vocab_size,
            logits_dtype=None,
            device=runtime.device,
        )

    def _init_dp_verify_buffers(self, device: torch.device | str) -> None:
        if self._predict_local_buf is not None:
            return

        max_n = self.config.max_draft_tokens_per_req
        self._predict_local_buf = torch.zeros(
            (self._dp_max_reqs_per_rank * max_n,), dtype=torch.int32, device=device
        )
        self._accept_index_local_buf = torch.zeros(
            (self._dp_max_reqs_per_rank * max_n,), dtype=torch.int32, device=device
        )
        self._accept_length_local_buf = torch.zeros(
            (self._dp_max_reqs_per_rank,), dtype=torch.int32, device=device
        )

    def _init_pool_scalars(self, config: SamplingBackendConfig) -> None:
        # Capture warm-up reads row 0 with req_pool_indices zeroed, so row 0
        # must carry neutral-sampling values that can't produce nan/inf.
        pool_rows = config.max_req_pool_size + 1

        self._temperature_pool = torch.ones(
            (pool_rows,), dtype=torch.float32, device=config.device
        )
        # Padding must not trigger a top-k pass on one shard of a top-p batch.
        self._top_k_pool = torch.full(
            (pool_rows,), _TOP_K_DISABLED, dtype=torch.int32, device=config.device
        )
        self._top_p_pool = torch.ones(
            (pool_rows,), dtype=torch.float32, device=config.device
        )
        self._seed_pool = torch.zeros(
            (pool_rows,), dtype=torch.int64, device=config.device
        )

        # The legacy coin stream advances outside the graph and its retraction
        # image carries the generator state. The position-keyed chain stream
        # needs only the seed and the restored cache frontier.
        self._cpu_generator_per_slot: list[torch.Generator | None] = [None] * pool_rows
        self._cpu_generator_per_slot[0] = self._capture_gen
        self._generator_state_bytes = (
            torch.Generator(device="cpu").get_state().numel()
            if self._uses_legacy_coins
            else 0
        )
        self._generator_image_bytes = aligned_slot_state_bytes(
            self._generator_state_bytes
        )

    def speculative_sampling_pools(self) -> SpeculativeSamplingPools:
        return SpeculativeSamplingPools(
            temperature=self._temperature_pool,
            top_k=self._top_k_pool,
            top_p=self._top_p_pool,
            seed=self._seed_pool,
        )

    @property
    def block_verify(self) -> bool:
        """Whether verify checks sampled draft chains by block verification."""
        return self._block_verify

    def reads_sparse_draft_q(self) -> bool:
        """CUDA FlashInfer chain and <=32-token block verify read sparse ``DraftTreeQ`` rows."""
        if (
            self._dspark_sampling
            or global_server_args_dict["enable_adaptive_verify"]
            or not _SPARSE_SPECULATIVE_SAMPLING_AVAILABLE
        ):
            return False
        if (
            self._block_verify
            and self.config.max_draft_tokens_per_req > self._SPARSE_BLOCK_MAX_WIDTH
        ):
            return False
        return True

    def uses_canonical_sparse_draft_q(self) -> bool:
        """Match the dense FlashInfer canonical softmax/Gumbel reduction order."""
        return self.reads_sparse_draft_q()

    def _validate_draft_q(self, draft_q: DraftTreeQ, num_tokens_per_req: int) -> None:
        """Validate sparse ``DraftTreeQ`` geometry before launching CUDA sparse verify."""
        pool_rows = self.config.max_req_pool_size + 1
        device = self._predict_buf.device
        num_slots = num_tokens_per_req - 1
        if (
            draft_q.q.ndim != 3
            or draft_q.q_ids.shape != draft_q.q.shape
            or draft_q.slot.ndim != 2
            or draft_q.pos.shape != draft_q.slot.shape
            or draft_q.q.shape[0] < pool_rows
            or draft_q.slot.shape[0] < pool_rows
            or draft_q.q.shape[1] < num_slots
            or draft_q.q.shape[2] < 1
            or draft_q.slot.shape[1] < num_tokens_per_req
            or draft_q.q.dtype != torch.float32
            or draft_q.q_ids.dtype != torch.int32
            or draft_q.slot.dtype != torch.int32
            or draft_q.pos.dtype != torch.int32
            or draft_q.q.device != device
            or draft_q.q_ids.device != device
            or draft_q.slot.device != device
            or draft_q.pos.device != device
            or not draft_q.q.is_contiguous()
            or not draft_q.q_ids.is_contiguous()
            or not draft_q.slot.is_contiguous()
            or not draft_q.pos.is_contiguous()
        ):
            raise RuntimeError(
                f"sparse draft_q geometry must cover {pool_rows} slots, "
                f"{num_slots} proposal steps, and {num_tokens_per_req} nodes on {device}"
            )

    def _reset_slot(self, pool_idx: int, sp: SamplingParams) -> None:
        self._temperature_pool[pool_idx].fill_(float(sp.temperature))
        self._top_k_pool[pool_idx].fill_(int(sp.top_k))
        self._top_p_pool[pool_idx].fill_(float(sp.top_p))
        self._seed_pool[pool_idx].fill_(int(sp.seed))

        if self._uses_legacy_coins:
            cpu_gen = torch.Generator(device="cpu")
            cpu_gen.manual_seed(int(sp.seed))
            self._cpu_generator_per_slot[pool_idx] = cpu_gen

    # ------------------------------------------------------------------
    # Slot-state image (SlotStateExporter): the scalars and the coin generator
    # ------------------------------------------------------------------

    def slot_state_rows(self, slot: int) -> list[torch.Tensor]:
        return [
            self._temperature_pool[slot],
            self._top_k_pool[slot],
            self._top_p_pool[slot],
            self._seed_pool[slot],
        ]

    def _slot_payload_bytes(self) -> int:
        return self._generator_image_bytes + super()._slot_payload_bytes()

    def _export_slot_payload(self, slot: int, out: torch.Tensor, stream) -> None:
        if self._uses_legacy_coins:
            # The base checks the prepared marker before exporting, so every
            # imaged slot already owns its CPU generator.
            generator = self._cpu_generator_per_slot[slot]
            if generator is None or generator.device.type != "cpu":
                raise RuntimeError(
                    f"sampling slot {slot} has no per-request coin generator to image"
                )
            out[: self._generator_state_bytes].copy_(generator.get_state())
        super()._export_slot_payload(slot, out[self._generator_image_bytes :], stream)

    def _import_slot_payload(self, slot: int, src: torch.Tensor, stream) -> None:
        if self._uses_legacy_coins:
            generator = torch.Generator(device="cpu")
            generator.set_state(src[: self._generator_state_bytes].clone())
            self._cpu_generator_per_slot[slot] = generator
        super()._import_slot_payload(slot, src[self._generator_image_bytes :], stream)

    def _init_shared_buffers(self, config: SamplingBackendConfig) -> None:

        max_pad_bs = self._dp_max_pad_bs
        max_n = config.max_draft_tokens_per_req
        # Persistent coin buffers, filled within verify() for the position-keyed
        # chain stream and outside the graph for the legacy stream.
        self._coins_buf = torch.zeros(
            (max_pad_bs, max_n),
            dtype=torch.float32,
            device=config.device,
        )
        self._final_coins_buf = torch.zeros(
            (max_pad_bs,), dtype=torch.float32, device=config.device
        )

        # Stub generator used during CUDA-graph capture/warm-up (no requests yet).
        self._capture_gen: torch.Generator | None = None
        if self._uses_legacy_coins:
            self._capture_gen = torch.Generator(device=config.device)
            self._capture_gen.manual_seed(config.random_seed)

        # Pre-allocated persistent buffers — no per-step alloc in the hot path.
        self._ones_buf = torch.ones(
            (max_pad_bs,), dtype=torch.int32, device=config.device
        )
        # DP padding may need more verify rows than max_bs.
        if max_pad_bs != config.max_bs:
            self._allocate_verify_outputs(max_pad_bs, max_n)
            self._allocate_pool_index_buffer(max_pad_bs)

        self._predict_local_buf: torch.Tensor | None = None
        self._accept_index_local_buf: torch.Tensor | None = None
        self._accept_length_local_buf: torch.Tensor | None = None

        # Every speculative verifier (CuTe, Triton block, native chain, and full
        # backend) addresses the RuntimeStates proposal pool directly via pool
        # indices, so no gather buffer is needed.
        if config.max_draft_tokens_per_req > 1 and config.vocab_size <= 0:
            raise ValueError(
                "Multi-token verification needs vocab_size > 0 for "
                f"proposal distributions, got {config.vocab_size}"
            )

        # The per-request stream route (``_sample_per_request``) writes its
        # token ids into a caller-owned buffer.
        self._per_request_out = torch.empty(
            (max_pad_bs,), dtype=torch.int32, device=config.device
        )

    def _verify_softmax(
        self, logits: torch.Tensor, *, temperature: torch.Tensor
    ) -> torch.Tensor:
        normalize = (
            softmax_batch_invariant
            if global_server_args_dict["numerics"] in BITWISE_ENVELOPES
            else softmax
        )
        return normalize(logits, temperature=temperature)

    def _native_verify_probabilities(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
    ) -> torch.Tensor:
        """Build the target law for a fixed-width verify window."""
        # Materialized standard chain rejection has no target fallback on empty
        # residual mass; preserve out-of-place FP32 renormalization here. The
        # deferred chain path below adds that target fallback on uncut rows.
        synthetic = self.config.synthetic_acceptance_length is not None
        if (
            (synthetic or self._block_verify)
            and global_server_args_dict["numerics"] not in BITWISE_ENVELOPES
            and self._uses_fused_filter(logits)
        ):
            probs = try_verify_softmax(logits, temperatures, top_ks)
            if probs is not None:
                # The softmax already wrote one-hot greedy rows. The filter
                # leaves those and unfiltered stochastic rows untouched.
                return fused_topk_topp_renorm(probs, top_ks, top_ps, in_place_skip=True)
        probs = self._verify_softmax(logits, temperature=temperatures)
        return self._filter_target_probs(logits, probs, top_ks, top_ps)

    def _native_verify_probabilities_for_chain(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        *,
        can_defer: bool,
    ) -> tuple[torch.Tensor, DeferredTargetProbs | None]:
        """Build dense filtered target rows and optional deferred descriptors.

        When ``can_defer`` is True on large vocabularies outside bitwise
        envelopes with fused Top-K/Top-P enabled, greedy and uncut rows skip
        materializing FP32 probability rows in softmax pass 2 and are
        evaluated on demand by downstream tiled verification and synthetic
        target kernels. Filtered rows are materialized and renormalized in
        place inside the same single CUDA graph.

        Args:
            logits: ``[bs * n, vocab]`` verify target logits.
            temperatures: ``[bs * n]`` FP32 per-row temperatures.
            top_ks: ``[bs * n]`` int32 per-row top-k limits.
            top_ps: ``[bs * n]`` FP32 per-row top-p thresholds.
            can_defer: Whether all downstream consumers accept deferred
                descriptors for uncut and greedy rows.

        Returns:
            ``(probs, deferred_target)`` where ``deferred_target`` is ``None``
            when every row of ``probs`` is materialized.
        """
        if (
            can_defer
            and global_server_args_dict["numerics"] not in BITWISE_ENVELOPES
            and self._uses_fused_filter(logits)
        ):
            deferred_result = try_verify_softmax_deferred(
                logits, temperatures, top_ks, top_ps
            )
            if deferred_result is not None:
                probs, deferred_target = deferred_result
                probs = fused_topk_topp_renorm(
                    probs, top_ks, top_ps, in_place_skip=True
                )
                return probs, deferred_target
        return (
            self._native_verify_probabilities(logits, temperatures, top_ks, top_ps),
            None,
        )

    def _sample_per_request(
        self,
        logits: torch.Tensor,
        sampling_info: SamplingBatchInfo,
        *,
        min_p_pool: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample every row from its request's own Gumbel-max stream.

        flashinfer's ``*_sampling_from_probs`` kernels read one seed and
        offset and seed curand with the batch row, so a request's draw moves
        with its co-batch. The pool kernel keys the stream by
        ``(seed_pool[pool_idx], offsets_pool[pool_idx])`` — the request's seed
        and absolute target position — so the draw is the same alone and in
        any batch (``--sampling-stream per-request``). Temperature, top-k, top-p and
        min-p are read from the pool rows (no expanded per-row scalars are
        built); finite top-k is capped at the kernel's 128 candidates.

        Args:
            logits: ``[bs, vocab]`` logits (penalties already applied).
            sampling_info: Batch info carrying the pool indices and the
                borrowed frontier and prefill lengths.
            min_p_pool: Pool-indexed min-p values, or None for backends
                without min-p.

        Returns:
            ``(token_ids, top_ks)``: the ``[bs]`` int32 token ids and each
            row's top-k, which the bitwise envelopes' greedy overlay reads.
        """
        bs = logits.shape[0]
        pool_indices = self._req_pool_indices_for_kernels(
            sampling_info.req_pool_indices, bs
        )
        token_ids = gumbel_sample_from_pools_generic(
            logits,
            pool_indices,
            self._temperature_pool,
            self._top_k_pool,
            self._top_p_pool,
            self._seed_pool,
            self._prepare_sampling_offsets(sampling_info),
            self._per_request_out[:bs],
            min_p_pool=min_p_pool,
        )
        return token_ids, self._top_k_pool.index_select(0, pool_indices)

    def _can_use_fused_small_k_sample(self) -> bool:
        """Whether eager single-token sample() can route small-K batches to the fused path."""
        return (
            self._SUPPORTS_FUSED_SMALL_K
            and not self._dspark_sampling
            and self.config.sampling_stream != "per-request"
            and not self.config.draft_tree
            and self._dp_comm is None
            and FUSED_SMALL_K_MIN_VOCAB
            <= self.config.vocab_size
            <= FUSED_SMALL_K_MAX_VOCAB
        )

    def _can_use_fused_small_k_verify(self, num_tokens_per_req: int) -> bool:
        """Whether multi-token verify() (eager and decode CUDA graphs) can use the fused path."""
        return (
            self._can_use_fused_small_k_sample()
            and 2 <= num_tokens_per_req <= FUSED_SMALL_K_MAX_DRAFT
            and not self._block_verify
            and self.config.synthetic_acceptance_length is None
        )

    @property
    def _fused_small_k_sample_warmed(self) -> bool:
        return bool(self._fused_small_k_sample_warmed_dtypes)

    @property
    def _fused_small_k_verify_warmed(self) -> bool:
        return bool(self._fused_small_k_verify_warmed_dtypes)

    def warmup_prefill_sampling(self, logits: torch.Tensor | None) -> None:
        """Compile fused small-K prefill sampling kernels on a 1-row scratch call."""
        if (
            logits is None
            or logits.ndim != 2
            or logits.shape[0] == 0
            or logits.dtype in self._fused_small_k_sample_warmed_dtypes
            or not self._can_use_fused_small_k_sample()
        ):
            return
        row_logits = logits[:1]
        if not fused_small_k_supports(row_logits, num_draft=1):
            return
        device = row_logits.device
        slot0 = torch.zeros((1,), dtype=torch.int64, device=device)
        zero_offsets = torch.zeros(
            (self._seed_pool.numel(),), dtype=torch.int64, device=device
        )
        temperatures, top_ks, top_ps, _, seeds, offsets = gather_and_expand_scalars(
            slot0,
            temperature=self._temperature_pool,
            top_k=self._top_k_pool,
            top_p=self._top_p_pool,
            seed=self._seed_pool,
            offsets=zero_offsets,
        )
        fused_small_k_sample(
            row_logits,
            temperatures,
            top_ks,
            top_ps,
            seeds,
            offsets,
            torch.empty((1,), dtype=torch.int32, device=device),
            max_k=FUSED_SMALL_K_MAX_K,
            enable_pdl=None,
        )
        self._fused_small_k_sample_warmed_dtypes.add(row_logits.dtype)

    def _fused_small_k_greedy_raw_logit_argmax(
        self,
        logits: torch.Tensor,
        *,
        can_defer: bool,
    ) -> bool:
        """Whether fused small-K verify selects K=1 winners from raw logits.

        Matches the default chain route so adding an unfiltered peer never
        changes a greedy token: use raw-logit argmax when the default route
        would run deferred verification or the small-vocab non-fused filter,
        and FP32-probability ranking otherwise.
        """
        if not self._uses_fused_filter(logits):
            return True
        return (
            can_defer
            and global_server_args_dict["numerics"] not in BITWISE_ENVELOPES
            and verify_softmax_deferred_supports(logits)
        )

    def warmup_verify_sampling(
        self,
        logits: torch.Tensor | None,
        *,
        num_tokens_per_req: int,
        draft_probs: torch.Tensor | None,
        draft_q: DraftTreeQ | None,
        variants: Sequence[str] | None = None,
    ) -> None:
        """Compile fused small-K verify kernels on a 1-request scratch call."""
        active_variants = (
            self.cuda_graph_capture_variants(num_tokens_per_req)
            if variants is None
            else tuple(variants)
        )
        use_sparse_q = draft_probs is None and draft_q is not None
        if (
            CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K not in active_variants
            or logits is None
            or logits.ndim != 2
            or logits.shape[0] < num_tokens_per_req
            or (logits.dtype, use_sparse_q) in self._fused_small_k_verify_warmed_keys
            or (draft_probs is None and draft_q is None)
            or not self._can_use_fused_small_k_verify(num_tokens_per_req)
        ):
            return
        verify_logits = logits[:num_tokens_per_req]
        if not fused_small_k_supports(verify_logits, num_draft=num_tokens_per_req):
            return
        raw_draft_probs: torch.Tensor | None = None
        raw_draft_q: DraftTreeQ | None = None
        if use_sparse_q:
            assert draft_q is not None
            self._validate_draft_q(draft_q, num_tokens_per_req)
            raw_draft_q = draft_q
        else:
            raw_draft_probs = self._validate_draft_probs(
                draft_probs, num_tokens_per_req
            )
            assert raw_draft_probs is not None
        device = verify_logits.device
        slot0 = torch.zeros((1,), dtype=torch.int64, device=device)
        temperatures, top_ks, top_ps, _, _, _ = gather_and_expand_scalars(
            slot0,
            temperature=self._temperature_pool,
            top_k=self._top_k_pool,
            top_p=self._top_p_pool,
            n=num_tokens_per_req,
        )
        candidates = torch.zeros(
            (1, num_tokens_per_req), dtype=torch.int32, device=device
        )
        coins = torch.full(
            (1, num_tokens_per_req),
            0.5,
            dtype=self._coins_buf.dtype,
            device=device,
        )
        final_coins = torch.full(
            (1,), 0.5, dtype=self._final_coins_buf.dtype, device=device
        )
        draft_pool_indices = torch.zeros((1,), dtype=torch.int32, device=device)
        predicts = torch.empty((num_tokens_per_req,), dtype=torch.int32, device=device)
        accept_index = torch.full(
            (1, num_tokens_per_req), -1, dtype=torch.int32, device=device
        )
        accept_token_num = torch.empty((1,), dtype=torch.int32, device=device)
        can_defer = (
            raw_draft_probs is not None
            and not self.config.enable_output_logprobs
            and deferred_chain_verify_supports(
                predicts=predicts,
                accept_index=accept_index,
                accept_token_num=accept_token_num,
                candidates=candidates,
                uniform_samples=coins,
                uniform_samples_for_final_sampling=final_coins,
                logits=verify_logits,
                draft_probs=raw_draft_probs,
                threshold_single=SPECULATIVE_ACCEPT_THRESHOLD_SINGLE,
                threshold_acc=SPECULATIVE_ACCEPT_THRESHOLD_ACC,
                use_draft_prob=True,
                reject_draft_prob_threshold=DRAFT_REJECT_THRESHOLD,
                draft_pool_indices=draft_pool_indices,
            )
        )
        fused_small_k_chain_verify(
            logits=verify_logits,
            temperatures=temperatures,
            top_ks=top_ks,
            top_ps=top_ps,
            candidates=candidates,
            coins=coins,
            final_coins=final_coins,
            draft_probs=raw_draft_probs,
            draft_pool_indices=draft_pool_indices,
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_token_num,
            max_k=FUSED_SMALL_K_MAX_K,
            reject_draft_prob_threshold=DRAFT_REJECT_THRESHOLD,
            seed_unscored_argmax=self.config.enable_output_logprobs,
            greedy_raw_logit_argmax=self._fused_small_k_greedy_raw_logit_argmax(
                verify_logits, can_defer=can_defer
            ),
            enable_pdl=None,
            draft_q=raw_draft_q.q if raw_draft_q is not None else None,
            draft_q_ids=raw_draft_q.q_ids if raw_draft_q is not None else None,
            draft_q_slot=raw_draft_q.slot if raw_draft_q is not None else None,
            draft_q_pos=raw_draft_q.pos if raw_draft_q is not None else None,
        )
        self._fused_small_k_verify_warmed_dtypes.add(verify_logits.dtype)
        self._fused_small_k_verify_warmed_keys.add((verify_logits.dtype, use_sparse_q))

    def _set_small_k_mode(self, enabled: bool) -> None:
        if enabled == self._all_small_k_batch:
            return
        self._all_small_k_batch = enabled
        # Slot 0 serves dummy capture and CUDA-graph padding rows: keep
        # top_k=1 on the small-K route so padding never triggers the fallback
        # kernel, and restore _TOP_K_DISABLED on the default route.
        self._top_k_pool[0].fill_(1 if enabled else _TOP_K_DISABLED)

    def prepare_step(
        self,
        admission_ids: Sequence[int],
        request_pool_indices: list[int],
        sampling_params_list: list[SamplingParams],
        num_tokens_per_req: int = 1,
    ) -> None:
        super().prepare_step(
            admission_ids,
            request_pool_indices,
            sampling_params_list,
            num_tokens_per_req=num_tokens_per_req,
        )
        if self._small_k_epoch != self._batch_composition_epoch:
            all_small_k = (
                self._can_use_fused_small_k_sample()
                and bool(sampling_params_list)
                and all(
                    sp.temperature == 0.0 or (1 <= sp.top_k <= FUSED_SMALL_K_MAX_K)
                    for sp in sampling_params_list
                )
            )
            self._set_small_k_mode(all_small_k)
            self._small_k_epoch = self._batch_composition_epoch

    def prepare_capture(self, bs: int, num_tokens_per_req: int = 1) -> None:
        self._set_small_k_mode(False)
        self._small_k_epoch = -1
        super().prepare_capture(bs=bs, num_tokens_per_req=num_tokens_per_req)

    def cuda_graph_capture_variants(self, num_tokens_per_req: int) -> tuple[str, ...]:
        if self._can_use_fused_small_k_verify(num_tokens_per_req):
            return (
                CUDA_GRAPH_VARIANT_DEFAULT,
                CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K,
            )
        return (CUDA_GRAPH_VARIANT_DEFAULT,)

    def prepare_capture_variant(
        self,
        bs: int,
        num_tokens_per_req: int,
        variant: str,
    ) -> None:
        if variant not in self.cuda_graph_capture_variants(num_tokens_per_req):
            raise ValueError(f"Unsupported CUDA graph variant: {variant}")
        self.prepare_capture(bs=bs, num_tokens_per_req=num_tokens_per_req)
        self._set_small_k_mode(variant == CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K)
        # Force refresh on the next real prepare_step even if admissions repeat.
        self._small_k_epoch = -1

    def cuda_graph_replay_variant(self, num_tokens_per_req: int) -> str:
        if self._all_small_k_batch and self._can_use_fused_small_k_verify(
            num_tokens_per_req
        ):
            return CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K
        return CUDA_GRAPH_VARIANT_DEFAULT

    def _prepare_step_hook(
        self,
        num_tokens_per_req: int,
        bs: int,
        request_pool_indices: list[int] | None = None,
    ) -> None:
        """Refill legacy coins outside the graph, for batch sampling and trees."""
        if bs > 0 and self._uses_legacy_coins:
            self._refill_legacy_coins(
                num_tokens_per_req=num_tokens_per_req,
                bs=bs,
                request_pool_indices=request_pool_indices,
            )

    def _refill_legacy_coins(
        self,
        *,
        num_tokens_per_req: int,
        bs: int,
        request_pool_indices: list[int] | None,
    ) -> None:
        """Advance per-step generators and fill the verifier's coin buffers.

        Live requests use their CPU generators; capture uses the stub stream.
        This is the existing coin protocol, not position-keyed randomness.
        """
        n = min(num_tokens_per_req, self.config.max_draft_tokens_per_req)
        lo = coin_eps(self._coins_buf.dtype)
        if request_pool_indices is None:
            assert self._capture_gen is not None
            self._coins_buf[:bs, :n].uniform_(lo, 1.0, generator=self._capture_gen)
            self._final_coins_buf[:bs].uniform_(lo, 1.0, generator=self._capture_gen)
            return

        if (
            self._cpu_coins_ring is not None
            and self._cpu_final_coins_ring is not None
            and self._cpu_coins_scratch is not None
            and bs <= self._dp_max_pad_bs
        ):
            slot_idx = self._coin_ring_cursor
            self._coin_ring_cursor = (slot_idx + 1) % self._coin_ring_slots
            cpu_coins = self._cpu_coins_ring[slot_idx, :bs, :n]
            cpu_final = self._cpu_final_coins_ring[slot_idx, :bs]
            scratch = self._cpu_coins_scratch
        else:
            cpu_coins = torch.empty((bs, n), dtype=torch.float32, pin_memory=True)
            cpu_final = torch.empty((bs,), dtype=torch.float32, pin_memory=True)
            scratch = torch.empty((bs, n + 1), dtype=torch.float32)

        assert self._prefill_state is not None
        # Draw all n + 1 coins per request in a single uniform_() call into
        # contiguous scratch; PyTorch's CPU Generator produces bitwise-identical
        # outputs and final RNG state as separate uniform_(n) + uniform_(1)
        # calls while halving per-request Python/ATen dispatch overhead.
        generators = self._cpu_generator_per_slot
        n_plus_1 = n + 1
        n_rows = len(request_pool_indices)
        if self._prefill_state.has_incomplete:
            for i, pool_idx in enumerate(request_pool_indices):
                gen = generators[pool_idx]
                if gen is None:
                    raise RuntimeError(
                        f"sampling slot {pool_idx} was not initialized before "
                        "coin-buffer refill"
                    )
                gen = self._prefill_state.generator_for_row(i, gen)
                scratch[i, :n_plus_1].uniform_(lo, 1.0, generator=gen)
        else:
            for i, pool_idx in enumerate(request_pool_indices):
                gen = generators[pool_idx]
                if gen is None:
                    raise RuntimeError(
                        f"sampling slot {pool_idx} was not initialized before "
                        "coin-buffer refill"
                    )
                scratch[i, :n_plus_1].uniform_(lo, 1.0, generator=gen)

        cpu_coins[:n_rows].copy_(scratch[:n_rows, :n])
        cpu_final[:n_rows].copy_(scratch[:n_rows, n])

        self._coins_buf[:bs, :n].copy_(cpu_coins, non_blocking=True)
        self._final_coins_buf[:bs].copy_(cpu_final, non_blocking=True)

    def _chain_verify_coins(
        self,
        sampling_info: SamplingBatchInfo,
        pool_indices: torch.Tensor,
        *,
        width: int,
        row_offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bs = pool_indices.numel()
        if self.config.sampling_stream == "per-request":
            # The CUDA verifier takes contiguous [bs, width] input even when
            # the backing scratch was allocated for a wider verify window.
            coins = self._coins_buf.view(-1)[: bs * width].view(bs, width)
            final_coins = self._final_coins_buf[:bs]
            # DP verify only draws its local rows. The offsets are prepared
            # for the real requests before their local padded indices read them.
            chain_verify_coins(
                pool_indices,
                self._seed_pool,
                self._prepare_sampling_offsets(sampling_info),
                coins=coins,
                final_coins=final_coins,
            )
            return coins, final_coins

        # Legacy coins were filled in full-batch order. Skip prefill rows in
        # a mixed batch, or take the verifier's DP shard.
        rows = slice(row_offset, row_offset + bs)
        return self._coins_buf[rows, :width], self._final_coins_buf[rows]

    @nvtx_range("sampling:sample", color="yellow")
    def sample(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        logits = logits_output.next_token_logits

        if self._dspark_sampling:
            from tokenspeed_kernel.ops.sampling.packed_verify import (
                RNG_TAG_BONUS,
                sample_probs,
            )

            if sampling_info.vocab_mask is not None:
                sampling_info.apply_vocab_mask(
                    logits=logits, vocab_mask=sampling_info.vocab_mask
                )
            slots = sampling_info.req_pool_indices
            bs = logits.shape[0]
            sampled = self._predict_buf[:bs]
            sample_probs(
                probs=self._dspark_probabilities(logits, slots),
                seeds=self._seed_pool.index_select(0, slots),
                positions=self._prepare_sampling_offsets(sampling_info).index_select(
                    0, slots
                ),
                output=sampled,
                rng_tag=RNG_TAG_BONUS,
            )
            lengths = self._accept_length_buf[:bs]
            lengths.fill_(1)
            self.maybe_broadcast(sampled)
            if self.config.enable_output_logprobs:
                logits_output.next_token_logprobs = gather_token_logprobs(
                    logits,
                    sampled,
                    logprob_order=self.config.logprob_order,
                    scores=logits_output.logprob_scores,
                )
            return sampled, lengths

        # Grammar bitmask apply — captured inside the CUDA graph. Buffer is
        # pre-bound by bind_grammar_mask_buf; non-grammar rows stay all-ones.
        if sampling_info.vocab_mask is not None:
            sampling_info.apply_vocab_mask(
                logits=logits, vocab_mask=sampling_info.vocab_mask
            )

        # Greedy requests normalize to top_k=1 (SamplingParams.__post_init__),
        # so the pool route serves them too — same path the CUDA graph
        # captures. Equivalence to argmax is pinned by
        # test_greedy_route_equivalence.py.
        if self.config.sampling_stream == "per-request":
            batch_next_token_ids, top_ks = self._sample_per_request(
                logits, sampling_info, min_p_pool=None
            )
        else:
            temperatures, top_ks, top_ps, _, seeds, offsets = gather_and_expand_scalars(
                sampling_info.req_pool_indices,
                temperature=self._temperature_pool,
                top_k=self._top_k_pool,
                top_p=self._top_p_pool,
                seed=self._seed_pool,
                offsets=self._prepare_sampling_offsets(sampling_info),
            )
            if (
                self._all_small_k_batch
                and self._can_use_fused_small_k_sample()
                and fused_small_k_supports(logits, num_draft=1)
            ):
                bs = logits.shape[0]
                batch_next_token_ids = fused_small_k_sample(
                    logits,
                    temperatures,
                    top_ks,
                    top_ps,
                    seeds,
                    offsets,
                    self._per_request_out[:bs],
                    max_k=FUSED_SMALL_K_MAX_K,
                    enable_pdl=None,
                )
            else:
                probs = softmax(
                    logits,
                    temperature=temperatures.view(-1, 1),
                )
                batch_next_token_ids = top_k_top_p_sampling_from_probs(
                    probs,
                    top_ks,
                    top_ps,
                    filter_apply_order="joint",
                    seed=seeds,
                    offset=offsets,
                    deterministic=True,
                )
        if global_server_args_dict["numerics"] in BITWISE_ENVELOPES:
            batch_next_token_ids = canonical_greedy_tokens(
                logits, top_ks, batch_next_token_ids
            )

        bs = logits.shape[0]
        # Land the tokens in the packed output region so both outputs alias
        # _output_pack_buf and get_packed_output_d2h's single-D2H fast path
        # fires on the eager path exactly as it does after a verify().
        sampled = self._predict_buf[:bs]
        sampled.copy_(batch_next_token_ids)
        lengths = self._accept_length_buf[:bs]
        lengths.fill_(1)

        # TP-rank sync: rank 0 wins.
        self.maybe_broadcast(sampled)

        if self.config.enable_output_logprobs:
            logits_output.next_token_logprobs = gather_token_logprobs(
                logits,
                sampled,
                logprob_order=self.config.logprob_order,
                scores=logits_output.logprob_scores,
            )

        return sampled, lengths

    @nvtx_range("sampling:verify", color="yellow")
    def verify(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        candidates: torch.Tensor,
        *,
        tree: TreeVerifyBatch | None,
        query_start_loc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._dspark_sampling:
            if tree is not None:
                raise ValueError(
                    "sampled adaptive DSpark requires plain chain verification"
                )
            return self._verify_dspark(
                logits_output, sampling_info, candidates, query_start_loc
            )
        if query_start_loc is not None:
            from tokenspeed.runtime.sampling.packed_verify import packed_verify_kind

            kind = packed_verify_kind(
                dense_q=sampling_info.draft_probs is not None,
                sparse_q=sampling_info.draft_q is not None,
                dp_sampling=logits_output.logits_layout_plan is not None,
                grammar=sampling_info.vocab_mask is not None,
            )
            if tree is not None or kind not in self.packed_verify_kinds():
                raise ValueError(
                    "FlashInfer packed verify requires a supported standard chain"
                )
            return self._verify_packed_chain(
                logits_output,
                sampling_info,
                candidates,
                query_start_loc,
                dspark=False,
            )
        if tree is not None:
            return self._verify_tree(logits_output, sampling_info, candidates, tree)

        bs = candidates.shape[0]
        num_tokens_per_req = candidates.shape[1]
        raw_draft_probs: torch.Tensor | None = None
        raw_draft_q: DraftTreeQ | None = None
        if num_tokens_per_req > 1:
            if (
                sampling_info.draft_probs is not None
                and sampling_info.draft_q is not None
            ):
                raise RuntimeError(
                    "verify received both dense draft_probs and sparse draft_q"
                )
            if sampling_info.draft_q is not None:
                raw_draft_q = sampling_info.draft_q
                self._validate_draft_q(raw_draft_q, num_tokens_per_req)
            else:
                raw_draft_probs = self._validate_draft_probs(
                    sampling_info.draft_probs, num_tokens_per_req
                )
        vocab_mask = sampling_info.vocab_mask
        logits_layout_plan = logits_output.logits_layout_plan
        dp_sampling = logits_layout_plan is not None
        synthetic = self.config.synthetic_acceptance_length is not None
        synthetic_lengths = (
            self.synthetic_lengths(candidates, sampling_info.batch_row_offset)
            if synthetic
            else None
        )

        if dp_sampling:
            if self._dp_comm is None:
                raise RuntimeError(
                    "dp_sampling requires tp_size > 1, a resolved tp_group, "
                    "and a configured DP comm"
                )
            dp_comm = self._dp_comm
            tp_size = self._dp_tp_size
            rank = self._dp_rank
            effective_bs = logits_layout_plan.effective_bs
            pad_bs = logits_layout_plan.bucket_bs
            if effective_bs != bs:
                raise RuntimeError(
                    f"DP sampling effective_bs={effective_bs} must match "
                    f"candidate batch size {bs}"
                )
            if (
                pad_bs < effective_bs
                or pad_bs > self._dp_max_pad_bs
                or pad_bs % tp_size != 0
            ):
                raise RuntimeError(
                    f"invalid DP sampling pad_bs={pad_bs} for effective_bs={effective_bs}, "
                    f"max_pad_bs={self._dp_max_pad_bs}, tp_size={tp_size}"
                )
            bs = pad_bs // tp_size

            # Shard by request so each request's draft chain stays on one rank.
            shard = slice(rank * bs, (rank + 1) * bs)
            if pad_bs > effective_bs:
                candidates = torch.nn.functional.pad(
                    candidates, (0, 0, 0, pad_bs - effective_bs)
                )[shard]
                pool_indices = torch.nn.functional.pad(
                    sampling_info.req_pool_indices, (0, pad_bs - effective_bs)
                )[shard]
                if synthetic_lengths is not None:
                    synthetic_lengths = torch.nn.functional.pad(
                        synthetic_lengths, (0, pad_bs - effective_bs), value=1
                    )
            else:
                candidates = candidates[shard]
                pool_indices = sampling_info.req_pool_indices[shard]
            if synthetic_lengths is not None:
                synthetic_lengths = synthetic_lengths[shard]
            vocab_mask = slice_dp_vocab_mask(
                vocab_mask,
                full_bs=effective_bs,
                pad_bs=pad_bs,
                num_tokens_per_req=num_tokens_per_req,
                shard=shard,
            )
            coin_row_offset = rank * bs
            if (
                self._predict_local_buf is None
                or self._accept_index_local_buf is None
                or self._accept_length_local_buf is None
            ):
                raise RuntimeError("DP sampling verify buffers are not initialized")
            predict = self._predict_local_buf[: bs * num_tokens_per_req]
            accept_index = (
                self._accept_index_local_buf[: bs * num_tokens_per_req]
                .view(bs, num_tokens_per_req)
                .fill_(-1)
            )
            accept_length = self._accept_length_local_buf[:bs]
        else:
            pool_indices = sampling_info.req_pool_indices
            coin_row_offset = sampling_info.batch_row_offset
            predict = self._predict_buf[: bs * num_tokens_per_req]
            accept_index = (
                self._accept_index_buf[: bs * num_tokens_per_req]
                .view(bs, num_tokens_per_req)
                .fill_(-1)
            )
            accept_length = self._accept_length_buf[:bs]

        logits = logits_output.next_token_logits
        if dp_sampling:
            expected_rows = bs * num_tokens_per_req
            if logits.shape[0] != expected_rows:
                raise RuntimeError(
                    f"DP sampling logits rows {logits.shape[0]} != expected "
                    f"{expected_rows}"
                )

        # Per-draft-position grammar bitmask: buffer shape
        # [bs * num_tokens_per_req, V/32] matches the flat target logits.
        if vocab_mask is not None:
            sampling_info.apply_vocab_mask(
                logits=logits,
                vocab_mask=vocab_mask,
            )

        # Greedy verifies through the same pool route (top_k=1); see sample().
        # Each request's N verified positions share one (temp, top_k, top_p)
        # tuple; flat [bs*N] per-row knobs match the flat [bs*N, vocab] logits.
        n = num_tokens_per_req

        per_request_stream = self.config.sampling_stream == "per-request"
        has_draft_candidates = n > 1
        # Random-stream policy and verification geometry are independent.
        # A one-token window needs only a target draw; wider windows must
        # retain acceptance and residual sampling, even under per-request.
        if per_request_stream and not has_draft_candidates:
            sampled, top_ks = self._sample_per_request(
                logits,
                replace(sampling_info, req_pool_indices=pool_indices),
                min_p_pool=None,
            )
            if global_server_args_dict["numerics"] in BITWISE_ENVELOPES:
                sampled = canonical_greedy_tokens(logits, top_ks, sampled)
            predict, accept_length = self._pack_single_verify_result(
                sampled,
                predict=predict,
                accept_index=accept_index,
                accept_length=accept_length,
            )
            # Match sample(): publish rank 0's direct draw on replicated TP.
            needs_tp_sync = True
        else:
            coins, final_coins = self._chain_verify_coins(
                sampling_info,
                pool_indices,
                width=n,
                row_offset=coin_row_offset,
            )
            temperatures, top_ks, top_ps, _, _, _ = gather_and_expand_scalars(
                pool_indices,
                temperature=self._temperature_pool,
                top_k=self._top_k_pool,
                top_p=self._top_p_pool,
                n=n,
            )

            # Both chain and block verification read the RuntimeStates proposal
            # pool directly via pool_indices.
            use_draft_prob = n > 1
            if (self._block_verify or synthetic) and not use_draft_prob:
                raise RuntimeError(
                    "block verification and synthetic acceptance on this backend "
                    "require recorded draft probabilities"
                )
            use_fused_small_k_verify = (
                self._all_small_k_batch
                and self._can_use_fused_small_k_verify(n)
                and use_draft_prob
                and not dp_sampling
                and (raw_draft_probs is not None or raw_draft_q is not None)
                and fused_small_k_supports(logits, num_draft=n)
            )
            use_chain_draft_pool = (
                use_draft_prob
                and raw_draft_q is None
                and not (self._block_verify and not synthetic)
            )
            draft_pool_indices = (
                self._req_pool_indices_for_kernels(pool_indices, bs)
                if use_chain_draft_pool
                else None
            )
            can_defer = (
                use_chain_draft_pool
                and not self.config.enable_output_logprobs
                and deferred_chain_verify_supports(
                    predicts=predict,
                    accept_index=accept_index,
                    accept_token_num=accept_length,
                    candidates=candidates,
                    uniform_samples=coins,
                    uniform_samples_for_final_sampling=final_coins,
                    logits=logits,
                    draft_probs=raw_draft_probs,
                    threshold_single=SPECULATIVE_ACCEPT_THRESHOLD_SINGLE,
                    threshold_acc=SPECULATIVE_ACCEPT_THRESHOLD_ACC,
                    use_draft_prob=use_draft_prob,
                    reject_draft_prob_threshold=DRAFT_REJECT_THRESHOLD,
                    draft_pool_indices=draft_pool_indices,
                )
            )
            target_probs: torch.Tensor | None = None
            deferred_target = None
            if use_fused_small_k_verify:
                fused_pool_indices = (
                    draft_pool_indices
                    if draft_pool_indices is not None
                    else self._req_pool_indices_for_kernels(pool_indices, bs)
                )
                use_sparse_q = raw_draft_q is not None
                fused_small_k_chain_verify(
                    logits=logits,
                    temperatures=temperatures,
                    top_ks=top_ks,
                    top_ps=top_ps,
                    candidates=candidates,
                    coins=coins,
                    final_coins=final_coins,
                    draft_probs=None if use_sparse_q else raw_draft_probs,
                    draft_pool_indices=fused_pool_indices,
                    predicts=predict,
                    accept_index=accept_index,
                    accept_token_num=accept_length,
                    max_k=FUSED_SMALL_K_MAX_K,
                    reject_draft_prob_threshold=DRAFT_REJECT_THRESHOLD,
                    seed_unscored_argmax=self.config.enable_output_logprobs,
                    greedy_raw_logit_argmax=self._fused_small_k_greedy_raw_logit_argmax(
                        logits, can_defer=can_defer
                    ),
                    enable_pdl=None,
                    draft_q=raw_draft_q.q if raw_draft_q is not None else None,
                    draft_q_ids=raw_draft_q.q_ids if raw_draft_q is not None else None,
                    draft_q_slot=raw_draft_q.slot if raw_draft_q is not None else None,
                    draft_q_pos=raw_draft_q.pos if raw_draft_q is not None else None,
                )
                self._fused_small_k_verify_warmed_dtypes.add(logits.dtype)
                self._fused_small_k_verify_warmed_keys.add((logits.dtype, use_sparse_q))
            else:
                target_probs, deferred_target = (
                    self._native_verify_probabilities_for_chain(
                        logits,
                        temperatures,
                        top_ks,
                        top_ps,
                        can_defer=can_defer,
                    )
                )
                target_probs = target_probs.reshape(bs, n, -1)

                if self.config.enable_output_logprobs and n > 1:
                    # The verifier writes prefix and bonus; seed the unscored tail.
                    predict.copy_(target_probs.argmax(dim=-1).reshape(-1))
                # Synthetic acceptance mirrors vLLM's rejection_sample_method
                # "synthetic": the standard draft-probability chain rule below runs
                # for its cost, then the forced lengths replace its outcome. The
                # block verifier is a different rejection method and is not run.
                if self._block_verify and not synthetic:
                    if raw_draft_q is not None:
                        block_speculative_sampling_sparse_q(
                            predicts=predict,
                            accept_index=accept_index,
                            accept_token_num=accept_length,
                            candidates=candidates,
                            uniform_samples=coins,
                            uniform_samples_for_final_sampling=final_coins,
                            target_probs=target_probs,
                            draft_q=raw_draft_q.q,
                            draft_q_ids=raw_draft_q.q_ids,
                            draft_q_slot=raw_draft_q.slot,
                            draft_q_pos=raw_draft_q.pos,
                            strict_sums=False,
                            deterministic=per_request_stream or not dp_sampling,
                            draft_pool_indices=self._req_pool_indices_for_kernels(
                                pool_indices, bs
                            ),
                        )
                    else:
                        assert raw_draft_probs is not None
                        block_speculative_sampling(
                            predicts=predict,
                            accept_index=accept_index,
                            accept_token_num=accept_length,
                            candidates=candidates,
                            uniform_samples=coins,
                            uniform_samples_for_final_sampling=final_coins,
                            target_probs=target_probs,
                            draft_probs=raw_draft_probs,
                            draft_pool_indices=pool_indices,
                            reject_draft_prob_threshold=DRAFT_REJECT_THRESHOLD,
                        )
                elif raw_draft_q is not None:
                    chain_speculative_sampling_sparse_q(
                        predicts=predict,
                        accept_index=accept_index,
                        accept_token_num=accept_length,
                        candidates=candidates,
                        uniform_samples=coins,
                        uniform_samples_for_final_sampling=final_coins,
                        target_probs=target_probs,
                        draft_q=raw_draft_q.q,
                        draft_q_ids=raw_draft_q.q_ids,
                        draft_q_slot=raw_draft_q.slot,
                        draft_q_pos=raw_draft_q.pos,
                        deterministic=per_request_stream or not dp_sampling,
                        draft_pool_indices=self._req_pool_indices_for_kernels(
                            pool_indices, bs
                        ),
                    )
                else:
                    chain_speculative_sampling_target_only(
                        predicts=predict,
                        accept_index=accept_index,
                        accept_token_num=accept_length,
                        candidates=candidates,
                        uniform_samples=coins,
                        uniform_samples_for_final_sampling=final_coins,
                        target_probs=target_probs,
                        draft_probs=raw_draft_probs,
                        threshold_single=SPECULATIVE_ACCEPT_THRESHOLD_SINGLE,
                        threshold_acc=SPECULATIVE_ACCEPT_THRESHOLD_ACC,
                        deterministic=per_request_stream or not dp_sampling,
                        use_draft_prob=use_draft_prob,
                        draft_pool_indices=draft_pool_indices,
                        reject_draft_prob_threshold=DRAFT_REJECT_THRESHOLD,
                        deferred_target=deferred_target,
                    )
            if global_server_args_dict["numerics"] in BITWISE_ENVELOPES:
                canonical_greedy_verify(
                    logits=logits,
                    top_ks=top_ks,
                    candidates=candidates,
                    predict=predict,
                    accept_index=accept_index,
                    accept_length=accept_length,
                )
            if synthetic:
                self.write_synthetic_outputs(
                    candidates,
                    self.sample_synthetic_targets(
                        target_probs,
                        synthetic_lengths,
                        pool_indices,
                        self._seed_pool,
                        sampling_info.valid_cache_lengths,
                        deferred_target=deferred_target,
                    ),
                    synthetic_lengths,
                    predict,
                    accept_index,
                    accept_length,
                )

            accept_length += 1
            # This is the chain implementation's agreement requirement, not
            # a property of the request's random-stream policy. The fused
            # renorm path skips TP sync only when PDL is disabled. The block
            # verifier meets the same requirement: fixed grids, per-program
            # reductions and no atomics, so equal inputs give equal outputs
            # on every rank.
            needs_tp_sync = pdl_enabled() or (
                not use_fused_small_k_verify and not self._uses_fused_filter(logits)
            )
        logprobs_local = None
        if self.config.enable_output_logprobs and dp_sampling:
            # DP verify logits are still sharded by request at this point.
            # Compute scalar logprobs for local predictions before gathering
            # predictions to full-batch shape; the non-DP writer requires
            # matching logits/token row counts.
            logprobs_local = gather_token_logprobs(
                logits,
                predict,
                logprob_order=self.config.logprob_order,
                scores=logits_output.logprob_scores,
            ).view(bs, num_tokens_per_req)

        if dp_sampling:
            n = num_tokens_per_req
            dp_comm.prepare_verify_outputs(logits_output.next_token_logits.dtype)
            (
                predict_full,
                accept_index_full,
                accept_length_full,
            ) = dp_comm.gather_verify_outputs(
                predict_local=predict.view(bs, n),
                accept_index_local=accept_index,
                accept_length_local=accept_length,
                pad_bs=pad_bs,
            )
            predict = predict_full.view(-1)[: effective_bs * n]
            accept_index = accept_index_full[:effective_bs]
            accept_length = accept_length_full[:effective_bs]
            if logprobs_local is not None:
                logprobs_full = dp_comm.gather_verify_logprobs(
                    logprobs_local,
                    pad_bs=pad_bs,
                )
                logits_output.next_token_logprobs = logprobs_full.view(-1)[
                    : effective_bs * n
                ]
        # DP above assembles disjoint request rows. Replicated TP follows
        # the selected implementation's agreement requirement instead.
        elif needs_tp_sync:
            self.broadcast_verify_outputs()

        if self.config.enable_output_logprobs and not dp_sampling:
            logits_output.next_token_logprobs = gather_token_logprobs(
                logits,
                predict,
                logprob_order=self.config.logprob_order,
                scores=logits_output.logprob_scores,
            )

        return predict, accept_length

    def dspark_topk_topp_workspace_size(self, max_rows: int, vocab_size: int) -> int:
        """Byte size of static scratch for in-place DSpark Top-K/Top-P renorm."""
        return _dspark_topk_topp_workspace_size(
            max_rows, vocab_size, device=self._temperature_pool.device
        )

    def renorm_dspark_probabilities(
        self,
        probs: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        *,
        workspace: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply request Top-K / Top-P filtering to normalized DSpark probabilities.

        Callers must pass probabilities whose ``top_k == 1`` rows are already
        canonical one-hot argmax (lowest-index tie-broken):
        ``fused_topk_topp_renorm(..., in_place_skip=True)`` and the
        sub-1024-vocab fallback both leave ``top_k == 1`` rows untouched rather
        than recomputing ``argmax`` from ``logits``.
        """
        return _renorm_dspark_probabilities(
            probs,
            top_ks,
            top_ps,
            workspace=workspace,
            small_vocab_renorm=lambda p, k, top_p: self._apply_small_vocab_topk_topp(
                p,
                k,
                top_p,
                greedy_one_hot=p,
                in_place=True,
            ),
        )

    @staticmethod
    def _apply_small_vocab_topk_topp(
        probabilities: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
        *,
        greedy_one_hot: torch.Tensor | None,
        logits: torch.Tensor | None = None,
        in_place: bool,
    ) -> torch.Tensor:
        """Apply generic Top-K/Top-P renorm and pin greedy rows to one-hot argmax."""
        filtered = top_p_renorm_prob(
            top_k_renorm_prob(probabilities, top_ks), top_ps, is_deterministic=True
        )
        greedy = top_ks == 1
        if greedy_one_hot is not None:
            result = torch.where(greedy[:, None], greedy_one_hot, filtered)
            if in_place and result.is_cuda:
                probabilities.copy_(result)
                return probabilities
            return result
        maximum = sampling_argmax(logits).view(-1, 1)
        values = filtered.gather(1, maximum)
        values = torch.where(greedy[:, None], 1.0, values)
        filtered.mul_((~greedy)[:, None])
        filtered.scatter_(1, maximum, values)
        return filtered

    def _verify_probabilities(self, logits, temperatures, top_ks, top_ps):
        """The same target law for native, packed and DSpark verification."""
        if logits.shape[0] == 0:
            return logits.to(torch.float32).contiguous()
        probabilities = softmax(logits, temperature=temperatures)
        return self._filter_target_probs(logits, probabilities, top_ks, top_ps)

    @staticmethod
    def _uses_fused_filter(logits: torch.Tensor) -> bool:
        return (
            _FUSED_TOPK_TOPP_AVAILABLE and logits.shape[1] >= _FUSED_TOPK_TOPP_MIN_VOCAB
        )

    def _filter_target_probs(
        self,
        logits: torch.Tensor,
        probabilities: torch.Tensor,
        top_ks: torch.Tensor,
        top_ps: torch.Tensor,
    ) -> torch.Tensor:
        # Sub-tile vocabularies need the generic filter; the fused radix
        # implementation can leave those probability rows empty.
        if self._uses_fused_filter(logits):
            return fused_topk_topp_renorm(
                probabilities, top_ks, top_ps, in_place_skip=False
            )
        return self._apply_small_vocab_topk_topp(
            probabilities,
            top_ks,
            top_ps,
            greedy_one_hot=None,
            logits=logits,
            in_place=False,
        )

    def _verify_row_probabilities(self, logits, pool_indices):
        """Gather the original request filters for each compact target row."""
        temperatures, top_ks, top_ps, _, _, _ = gather_and_expand_scalars(
            pool_indices,
            temperature=self._temperature_pool,
            top_k=self._top_k_pool,
            top_p=self._top_p_pool,
            n=1,
        )
        return self._verify_probabilities(logits, temperatures, top_ks, top_ps), top_ks

    def _dspark_probabilities(self, logits, pool_indices):
        """Normalize target and proposal with the same request filters."""
        return self._verify_row_probabilities(logits, pool_indices)[0]

    def sample_dspark_proposals(
        self,
        logits: torch.Tensor,
        pool_indices: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Draw proposals into ``output`` and return their distributions.

        Args:
            logits: Proposal logits with shape ``[rows, vocab]``.
            pool_indices: Request slot for each row, selecting its filters and seed.
            positions: Per-row position keys for the proposal RNG.
            output: Buffer overwritten with one sampled token per row.

        Returns:
            Normalized ``[rows, vocab]`` probability rows for the caller to record
            and reuse during verification.
        """
        from tokenspeed_kernel.ops.sampling.packed_verify import (
            RNG_TAG_DRAFT,
            sample_probs,
        )

        if not self._dspark_sampling:
            raise ValueError(
                "DSpark proposal sampling requires sampled adaptive verification"
            )
        probabilities = self._dspark_probabilities(logits, pool_indices)
        sample_probs(
            probs=probabilities,
            seeds=self._seed_pool.index_select(0, pool_indices),
            positions=positions,
            output=output,
            rng_tag=RNG_TAG_DRAFT,
        )
        return probabilities

    def packed_profile_sampling_parameters(self, variant: str) -> tuple[int, float]:
        if variant == CUDA_GRAPH_VARIANT_FLASHINFER_SMALL_K:
            # Profile the small-K graph variant on its fused fast path rather
            # than disabling top-k and measuring the full-vocab fallback.
            return 20, 0.95
        # Default graph variant handles all row filters; profile the nucleus
        # path rather than only the cheaper unfiltered case.
        return 1 << 30, 0.95

    def packed_verify_kinds(self):
        if (
            not self.supports_packed_verify
            or self._block_verify
            or self.config.synthetic_acceptance_length is not None
        ):
            return frozenset()
        return frozenset(("dense",))

    def _verify_dspark(self, logits_output, sampling_info, candidates, query_start_loc):
        return self._verify_packed_chain(
            logits_output,
            sampling_info,
            candidates,
            query_start_loc,
            dspark=True,
        )

    def _verify_packed_chain(
        self,
        logits_output,
        sampling_info,
        candidates,
        query_start_loc,
        *,
        dspark,
    ):
        """Verify candidate chains against packed target-logit rows.

        ``query_start_loc`` gives CSR row bounds per request; ``None`` uses the
        uniform candidate width. Proposal-probability sentinels stop a chain
        without locally recorded proposals. Writes ``_predict_buf``,
        ``_accept_index_buf`` and ``_accept_length_buf`` in place, returning
        prediction and acceptance-length views.
        """
        from tokenspeed_kernel.ops.sampling.packed_verify import verify_packed_chain

        from tokenspeed.runtime.sampling.packed_verify import packed_row_coordinates

        if logits_output.logits_layout_plan is not None:
            raise ValueError("packed FlashInfer verify does not support DP sampling")
        if sampling_info.draft_probs is None:
            raise ValueError("packed dense RS requires recorded proposal distributions")
        bs, width = candidates.shape
        logits = logits_output.next_token_logits
        if sampling_info.vocab_mask is not None:
            sampling_info.apply_vocab_mask(
                logits=logits, vocab_mask=sampling_info.vocab_mask
            )
        slots = sampling_info.req_pool_indices
        if query_start_loc is None:
            query_start_loc = (
                torch.arange(bs + 1, device=logits.device, dtype=torch.int64) * width
            )
        coordinates = packed_row_coordinates(query_start_loc, logits.shape[0])
        requests, _, _ = coordinates
        row_slots = slots.index_select(0, requests)
        predict = self._predict_buf[: bs * width]
        indices = self._accept_index_buf[: bs * width].view(bs, width)
        lengths = self._accept_length_buf[:bs]
        if not dspark:
            self._validate_draft_probs(sampling_info.draft_probs, width)
            from tokenspeed.runtime.sampling.packed_verify import (
                packed_dense_proposal_status,
            )

            packed_dense_proposal_status(
                sampling_info,
                candidates,
                query_start_loc,
                logits.shape[0],
                vocab_size=logits.shape[1],
                reject_threshold=DRAFT_REJECT_THRESHOLD,
                coordinates=coordinates,
            )
        verify_packed_chain(
            predicts=predict,
            accept_index=indices,
            accept_length=lengths,
            candidates=candidates.to(torch.int32),
            target_probs=self._dspark_probabilities(logits, row_slots),
            draft_probs=sampling_info.draft_probs,
            draft_pool_indices=slots,
            reject_draft_prob_threshold=DRAFT_REJECT_THRESHOLD,
            query_start_loc=query_start_loc,
            seeds=self._seed_pool.index_select(0, slots),
            positions=self._prepare_sampling_offsets(sampling_info).index_select(
                0, slots
            ),
        )
        if not dspark and global_server_args_dict["numerics"] in BITWISE_ENVELOPES:
            # Match the native bitwise exact-match overlay, including greedy
            # rows with an unavailable q and tied target logits.
            greedy_predict = torch.empty_like(predict)
            greedy_indices = torch.empty_like(indices)
            greedy_lengths = torch.empty_like(lengths)
            verify_packed_chain_greedy(
                greedy_predict,
                greedy_indices,
                greedy_lengths,
                candidates,
                sampling_argmax(logits),
                query_start_loc,
            )
            greedy = self._top_k_pool.index_select(0, slots) == 1
            predict.copy_(
                torch.where(greedy.repeat_interleave(width), greedy_predict, predict)
            )
            indices.copy_(torch.where(greedy[:, None], greedy_indices, indices))
            lengths.copy_(torch.where(greedy, greedy_lengths, lengths))
        self.broadcast_verify_outputs()
        if self.config.enable_output_logprobs:
            logits_output.next_token_logprobs = gather_packed_token_logprobs(
                logits,
                predict,
                indices,
                query_start_loc,
                logprob_order=self.config.logprob_order,
                scores=logits_output.logprob_scores,
            )
        return predict, lengths

    def _verify_tree(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        candidates: torch.Tensor,
        tree: TreeVerifyBatch,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Accept each request's draft tree by rejection sampling (``TreeRejectionSampler``)."""
        if logits_output.logits_layout_plan is not None:
            raise NotImplementedError("draft trees take no DP sampling")
        bs, n = candidates.shape
        row0 = sampling_info.batch_row_offset
        logits = logits_output.next_token_logits
        predict = self._predict_buf[: bs * n]
        path = self._accept_index_buf[: bs * n].view(bs, n)
        accept_length = self._accept_length_buf[:bs]
        temperatures, top_ks, top_ps, _, _, _ = gather_and_expand_scalars(
            sampling_info.req_pool_indices,
            temperature=self._temperature_pool,
            top_k=self._top_k_pool,
            top_p=self._top_p_pool,
            n=n,
        )
        # The target p': the softmax at the request's temperature, cut to its
        # top-k and top-p and renormalized (a row that cuts nothing keeps its
        # softmax values). The unfused cut reads every row, so only the fused
        # one lets greedy rows skip the softmax and the cut.
        fused = self._uses_fused_filter(logits)
        probs = softmax(
            logits,
            temperature=temperatures,
            skip_greedy_top_ks=top_ks if fused else None,
        )
        if fused:
            probs = fused_topk_topp_renorm(probs, top_ks, top_ps, in_place_skip=True)
        else:
            cut = top_k_renorm_prob(probs, top_ks)
            cut = top_p_renorm_prob(cut, top_ps, is_deterministic=True)
            uncut = (top_ks >= probs.shape[1]) & (top_ps >= 1.0)
            probs = torch.where(uncut[:, None], probs, cut)
        self._tree_sampler(
            probs,
            logits,
            candidates,
            tree,
            sampling_info.req_pool_indices,
            top_ks,
            coins=self._coins_buf[row0 : row0 + bs, :n],
            final_coins=self._final_coins_buf[row0 : row0 + bs],
            path=path,
            predict=predict,
            accept_length=accept_length,
            row_stats=None,
        )
        # Rank 0's outputs win: the renorm is not bit-identical across ranks.
        self.broadcast_verify_outputs()
        if self.config.enable_output_logprobs:
            # predict is packed along the path; score it against the path's own rows.
            prediction_rows = accepted_path_rows(path)
            logits_output.next_token_logprobs = gather_token_logprobs(
                logits,
                predict,
                logprob_order=self.config.logprob_order,
                scores=logits_output.logprob_scores,
                prediction_rows=prediction_rows,
            )
        return predict, accept_length
