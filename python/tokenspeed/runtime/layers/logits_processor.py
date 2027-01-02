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

"""Logits processing."""

import dataclasses
import functools
from collections.abc import Callable, Iterator
from itertools import accumulate, pairwise
from typing import TYPE_CHECKING, cast

import torch
from tokenspeed_kernel.ops.communication.cute_dsl import (
    create_fused_tp_column_projection_state,
    fused_tp_column_projection_supported,
)
from tokenspeed_kernel.ops.communication.fabric import (
    MulticastUnavailable,
    multicast_reachable,
)
from tokenspeed_kernel.ops.communication.iris_support import iris_kernels_supported
from tokenspeed_kernel.ops.communication.triton import (
    TritonRSAGState,
    all_gather_inner,
    create_state,
)
from tokenspeed_kernel.ops.gemm import MV_FP8_WEIGHT_MAX_M
from tokenspeed_kernel.ops.gemm import mm as kernel_mm
from tokenspeed_kernel.ops.gemm import mv_fp8_weight
from tokenspeed_kernel.ops.sampling import argmax as sampling_argmax
from tokenspeed_kernel.ops.sampling.cute_dsl import (
    DistArgmaxState,
    distributed_argmax,
)
from tokenspeed_kernel.ops.sampling.cute_dsl import (
    is_available as dist_argmax_available,
)
from tokenspeed_kernel.ops.sampling.cute_dsl import (
    supports_dist_argmax_shape,
    try_create_dist_argmax_state,
)
from tokenspeed_kernel.ops.sampling.triton.vocab_parallel_argmax import (
    argmax_key_index,
    vocab_parallel_argmax_keys,
)
from tokenspeed_kernel.platform import current_platform
from torch import nn

from tokenspeed.runtime.configs.numerics import (
    BITWISE_ENVELOPES,
    BLOCKWISE_LOGPROB_ORDERS,
)
from tokenspeed.runtime.distributed.comm_backend.registry import get_global_backend
from tokenspeed.runtime.distributed.comm_manager import (
    dp_group_row_counts,
    gather_sampled_rows,
)
from tokenspeed.runtime.distributed.comm_ops import (
    all_gather_single,
    all_reduce,
    all_to_all_transpose,
    prepare_shard_exchange,
    token_all_gather,
    token_all_gather_rows,
)
from tokenspeed.runtime.distributed.process_group_manager import (
    process_group_manager as pg_manager,
)
from tokenspeed.runtime.execution.adaptive_verify_layout import AdaptiveVerifyLayout
from tokenspeed.runtime.execution.context import ForwardContext, InputLogprobRows
from tokenspeed.runtime.execution.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
)
from tokenspeed.runtime.execution.query_shard import QueryShardPlan
from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
from tokenspeed.runtime.layers.sampled_vocab_shard import SampledVocabShard
from tokenspeed.runtime.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from tokenspeed.runtime.sampling.dp_sampling_config import (
    DpSamplingRuntimeConfig,
)
from tokenspeed.runtime.sampling.logits_layout import (
    LogitsLayoutExecutor,
    LogitsLayoutPlan,
)
from tokenspeed.runtime.sampling.utils import (
    gather_token_logprobs,
    gather_token_logprobs_torch,
    top_token_logprobs,
)
from tokenspeed.runtime.utils import get_colorful_logger
from tokenspeed.runtime.utils.device_stream import is_current_stream_capturing
from tokenspeed.runtime.utils.triton import tl, triton

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.communication._cute_dsl.bf16_tp_projection import (
        Bf16TPColumnProjectionState,
    )

logger = get_colorful_logger(__name__)


_UNQUANTIZED_LM_HEAD_METHODS = frozenset(
    {"UnquantizedEmbeddingMethod", "UnquantizedLinearMethod"}
)


def _aligned_projection_operand(tensor: torch.Tensor) -> torch.Tensor:
    # A sliced operand may be misaligned on one rank. Keep the collective
    # identical across ranks and copy only where needed.
    if tensor.is_contiguous() and tensor.data_ptr() % 16 == 0:
        return tensor
    return tensor.clone(memory_format=torch.contiguous_format)


def _has_lm_head_runtime_attrs(lm_head, attr_names: tuple[str, ...]) -> bool:
    return all(hasattr(lm_head, attr_name) for attr_name in attr_names)


def should_apply_lm_head_quant_method(lm_head, quant_method) -> bool:
    """Whether ``lm_head``'s quant method should run the logits GEMM.

    Returns ``True`` only when the head is genuinely quantized and its runtime
    tensor layout matches the method (so a packed weight is never matmul'd, and
    a mismatched/stale method never runs). Otherwise the caller falls back to a
    dense ``weight`` matmul.
    """
    if (
        quant_method is None
        or not hasattr(lm_head, "weight")
        or not callable(getattr(quant_method, "apply", None))
    ):
        return False

    method_name = type(quant_method).__name__
    if method_name in _UNQUANTIZED_LM_HEAD_METHODS:
        return False

    if method_name == "Nvfp4W4A16LinearMethod":
        return lm_head.weight.dtype == torch.uint8 and _has_lm_head_runtime_attrs(
            lm_head,
            (
                "weight_scale",
                "alpha",
                "input_size_per_partition",
                "output_size_per_partition",
            ),
        )

    return True


def _force_deterministic_rsag() -> bool:
    """``--force-deterministic-rsag``: NCCL only, even for the pure-data-movement
    multicast gather of the logits."""
    from tokenspeed.runtime.utils.env import global_server_args_dict

    return bool(global_server_args_dict.get("force_deterministic_rsag", False))


def _dist_argmax_vetoed() -> bool:
    """Whether the distributed argmax (a cross-rank reduction over symmetric
    memory) stays off: under ``--force-deterministic-rsag`` like every
    symmetric-memory path, and under the bitwise envelope, which was verified
    with the gather plus the canonical local argmax and pins that form."""
    from tokenspeed.runtime.utils.env import global_server_args_dict

    return (
        _force_deterministic_rsag()
        or global_server_args_dict["numerics"] in BITWISE_ENVELOPES
    )


def prepare_logits_exchanges(model: nn.Module, *, max_tokens: int) -> None:
    """Budget gate-independent head exchanges before KV-cache sizing.

    Args:
        model: Loaded target or draft, including nested language models.
        max_tokens: Maximum local logits rows exchanged in a decode step.
    """
    for owner in model.modules():
        processor = owner._modules.get("logits_processor")
        if isinstance(processor, LogitsProcessor):
            if processor.dp_lm_head_tp and processor._row_replicas == 1:
                from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
                    initialize_communication,
                )

                initialize_communication(
                    functools.partial(
                        prepare_shard_exchange,
                        processor.tp_group,
                        owner.lm_head.num_embeddings_per_partition * processor.tp_size,
                        max_tokens,
                        torch.bfloat16,
                    )
                )


def prepare_logits_communication(model: nn.Module, *, max_tokens: int) -> None:
    """Prepare exchanges and argmax after the sampling configuration is wired.

    Args:
        model: Loaded target or draft, including nested language models.
        max_tokens: Maximum local logits rows exchanged in a decode step.

    Exchanges prepared before KV sizing reuse their storage. Argmax state
    is resolved only after sampling determines whether it will be used.
    """
    prepare_logits_exchanges(model, max_tokens=max_tokens)
    for owner in model.modules():
        processor = owner._modules.get("logits_processor")
        if isinstance(processor, LogitsProcessor):
            processor.prepare_communication(owner.lm_head)


class VocabParallelArgmax:
    """Greedy token ids from logits left sharded over the vocabulary.

    Each rank packs its shard's row maximum and global index into an int64
    key, and an all-reduce MAX over the group picks the same token the
    argmax of the gathered row would. It exchanges 8 bytes per row instead
    of the logits shards, through the group's prepared word MAX where the
    backend has one.
    """

    def __init__(self, tp_group: tuple[int, ...], vocab_offset: int):
        self.tp_group = tp_group
        self.vocab_offset = vocab_offset

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        # One launch where the group's prepared word MAX serves the rows.
        ids = get_global_backend().vocab_argmax(
            logits, self.tp_group, self.vocab_offset
        )
        if ids is not None:
            return ids
        keys = torch.empty(logits.shape[0], dtype=torch.int64, device=logits.device)
        vocab_parallel_argmax_keys(logits, vocab_offset=self.vocab_offset, out=keys)
        if not get_global_backend().try_word_max(keys, self.tp_group):
            keys = all_reduce(keys, self.tp_group, op=torch.distributed.ReduceOp.MAX)
        return argmax_key_index(keys, out=torch.empty_like(keys))


@dataclasses.dataclass(frozen=True)
class DistArgmaxPrepared:
    """Distributed-argmax states resolved once at startup.

    ``states`` maps each supported logits dtype to its prepared state (the
    fused kernel state, or the portable packed-key all-reduce when the kernel
    is unavailable); the forward selects by ``logits.dtype`` and never
    constructs. ``fallback`` serves a logits dtype outside the prepared set.
    """

    states: dict[torch.dtype, object]
    fallback: VocabParallelArgmax


def _prompt_chunks(
    counts: list[int], chunk_tokens: int, *, rank: int, replicas: int
) -> Iterator[tuple[int, int, list[int]]]:
    """Yield local prompt bounds and the corresponding row counts on every rank."""
    if replicas == 1:
        # All-to-all returns only the owner's rows. Each owner has its own budget.
        for offset in range(0, max(counts), chunk_tokens):
            sizes = [min(chunk_tokens, max(0, n - offset)) for n in counts]
            begin = min(offset, counts[rank])
            yield begin, begin + sizes[rank], sizes
        return

    # Attention TP peers replicate each DP's rows. The full-vocabulary gather
    # materializes all distinct rows on every rank, so it has one shared budget.
    owners = counts[::replicas]
    if any(n != owners[i // replicas] for i, n in enumerate(counts)):
        raise ValueError("Attention TP peers must have identical LM-head row counts")
    starts = list(accumulate(owners, initial=0))
    owner = rank // replicas
    for offset in range(0, starts[-1], chunk_tokens):
        begin = min(owners[owner], max(0, offset - starts[owner]))
        sizes = [
            max(0, min(end, offset + chunk_tokens) - max(start, offset))
            for start, end in pairwise(starts)
            for _ in range(replicas)
        ]
        yield begin, begin + sizes[rank], sizes


@dataclasses.dataclass
class LogitsMetadata:
    forward_mode: ForwardMode
    # The rows ``hidden_states`` holds are this rank's shard of the forward
    # (query context parallelism); None when they are the whole forward. It
    # selects the row-selection path (gathers over the TP group or local
    # indexing), so every constructor names it.
    query_shard: QueryShardPlan | None = dataclasses.field(kw_only=True)
    capture_hidden_mode: CaptureHiddenMode = CaptureHiddenMode.NULL
    gather_ids: torch.Tensor | None = None
    logits_rows_selected: bool = False
    # Prompt rows whose next-token logprob the forward returns (SGLang
    # ``logprob_start_len``); None when none is wanted.
    input_logprob_rows: InputLogprobRows | None = None
    prompt_logprob_ranks: frozenset[int] = frozenset()
    # Counts for this projection when sampled and prompt rows were exchanged together.
    lm_head_row_counts: list[int] | None = None
    # The forward's per-rank row tables (attention DP), for the LM-head TP
    # group's row counts; see LogitsProcessor._lm_head_tp_row_counts.
    all_decode_or_idle: bool = False
    global_num_tokens: list[int] | None = None
    collective_global_num_tokens: list[int] | None = None
    adaptive_verify_layout: AdaptiveVerifyLayout | None = None

    # DP attention metadata. Not needed when DP attention is not used.
    # Number of tokens in the request.
    global_num_tokens_gpu: torch.Tensor | None = None
    # The start position of local hidden states.
    dp_local_start_pos: torch.Tensor | None = None
    dp_local_num_tokens: torch.Tensor | None = None
    gathered_buffer: torch.Tensor | None = None
    # Buffer to gather logits from all ranks.
    forward_batch_gathered_buffer: torch.Tensor | None = None

    def needs_prompt_scoring(self, dp_head_group: tuple[int, ...] | None) -> bool:
        """Join prompt scoring for local rows or a peer sharing the head."""
        return self.input_logprob_rows is not None or (
            dp_head_group is not None
            and bool(self.prompt_logprob_ranks)
            and not self.prompt_logprob_ranks.isdisjoint(dp_head_group)
        )

    @classmethod
    def from_forward_context(cls, ctx: ForwardContext):
        return cls(
            forward_mode=ctx.forward_mode,
            # A drafter whose sink took every tap as the target produced it
            # reads no hidden capture, so none is concatenated or stored.
            capture_hidden_mode=(
                CaptureHiddenMode.NULL
                if ctx.target_capture_sink is not None
                else ctx.capture_hidden_mode
            ),
            gather_ids=ctx.gather_ids,
            logits_rows_selected=ctx.logits_rows_selected,
            input_logprob_rows=ctx.input_logprob_rows,
            prompt_logprob_ranks=ctx.prompt_logprob_ranks,
            query_shard=ctx.query_shard,
            all_decode_or_idle=ctx.all_decode_or_idle,
            global_num_tokens=ctx.global_num_tokens,
            collective_global_num_tokens=ctx.collective_global_num_tokens,
            adaptive_verify_layout=ctx.adaptive_verify_layout,
        )


_FUSED_LM_HEAD_GEMM = None


def _get_fused_lm_head_gemm():
    """Lazily import the fused lm_head GEMM kernel.

    The kernel is only present when tokenspeed-kernel was built with a
    compatible nvcc. Cache a sentinel when unavailable so we fall back
    to ``torch.matmul`` silently on subsequent calls.
    """
    global _FUSED_LM_HEAD_GEMM
    if _FUSED_LM_HEAD_GEMM is not None:
        return _FUSED_LM_HEAD_GEMM
    if not current_platform().is_nvidia:
        _FUSED_LM_HEAD_GEMM = (None, None)
        return _FUSED_LM_HEAD_GEMM
    try:
        from tokenspeed_kernel.thirdparty.cuda.lm_head_gemm import (
            lm_head_gemm,
            should_use_fused,
        )

        _FUSED_LM_HEAD_GEMM = (should_use_fused, lm_head_gemm)
    except Exception:
        _FUSED_LM_HEAD_GEMM = (None, None)
    return _FUSED_LM_HEAD_GEMM


def _lm_head_matmul(hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``hidden_states @ weight.T``.

    Routes to the fused ``lm_head_gemm`` when the shape matches a compiled
    template and the bench-driven perf gate accepts (``should_use_fused``).
    Otherwise falls back to ``torch.matmul``.

    Only enabled for Kimi (``model_type == "kimi_k2"``) at the call site —
    on DSv3 the fused kernel's PDL launch surface caused a downstream EAGLE3
    spec decode AR regression that we have not characterised end-to-end; on
    Kimi the perf win is the largest and the regression has not been
    reproduced, so we gate the fused path to Kimi only.
    """
    cast_hidden = hidden_states.to(weight.dtype)
    should_use_fused, lm_head_gemm = _get_fused_lm_head_gemm()
    if should_use_fused is not None and should_use_fused(cast_hidden, weight):
        return lm_head_gemm(cast_hidden, weight)
    return torch.matmul(cast_hidden, weight.T)


class LogitsProcessor(nn.Module):

    _LOGITS_AG_MAX_TOKENS = 128
    _LOGITS_AG_STATE_UNINITIALIZED = object()
    _LOGITS_AG_STATES = {}

    _LOGITS_DIST_ARGMAX_MAX_TOKENS = 8192
    _LOGITS_DIST_ARGMAX_UNINITIALIZED = object()
    _LOGITS_DIST_ARGMAX_STATES = {}
    # Prepare every dtype supported by the fused kernel; quantized weight
    # storage does not determine which logits dtype a forward emits.
    _LOGITS_DIST_ARGMAX_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

    def __init__(
        self,
        config,
        skip_all_gather: bool = False,
        do_argmax: bool = False,
        logit_scale: float | None = None,
        tp_rank: int | None = None,
        tp_size: int | None = None,
        tp_group: tuple[int, ...] | None = None,
        *,
        dp_lm_head_tp: bool,
        attn_tp_size: int,
    ):
        """``tp_*`` describe the group ``lm_head`` is vocab-sharded over.

        ``dp_lm_head_tp`` marks a vocabulary-sharded head under attention DP.
        Ranks in the same attention TP group already have the same input rows.
        A head spanning multiple DP replicas gathers their rows before the
        GEMM. Both layouts set ``skip_all_gather`` to use their own exchange.
        """
        super().__init__()
        self.config = config
        self.skip_all_gather = skip_all_gather
        self.do_argmax = do_argmax
        # Bind hidden rows now. Only the verifier has the completed grammar mask.
        self.decode_argmax: (
            Callable[
                [torch.Tensor], Callable[[torch.Tensor | None], torch.Tensor] | None
            ]
            | None
        ) = None
        self.dp_sampling_enabled = False
        self.dp_num_tokens_per_req = 1
        self.dp_sampling_min_bs = 0
        self.logit_scale = logit_scale
        self._logits_layout_executor: LogitsLayoutExecutor | None = None
        from tokenspeed.runtime.utils.env import global_server_args_dict

        # --logprob-order: the log-softmax behind input (prompt) logprobs.
        self.logprob_order: str = global_server_args_dict["logprob_order"]
        blockwise_order = BLOCKWISE_LOGPROB_ORDERS.get(self.logprob_order)
        if blockwise_order is not None and config.vocab_size % blockwise_order[0] != 0:
            # The logits every logprob reads are sliced to config.vocab_size
            # (_get_logits), and the trainer's sum(exp) folds fixed-width
            # blocks of them; refuse at construction, not on the forward thread.
            raise ValueError(
                f"--logprob-order {self.logprob_order} folds sum(exp) over fixed "
                f"{blockwise_order[0]}-wide vocabulary blocks and needs a "
                f"vocab_size that is a multiple of it; got {config.vocab_size}"
            )

        if tp_rank is None:
            if tp_size is not None or tp_group is not None:
                raise ValueError("tp_size and tp_group require tp_rank.")
            tp_rank, tp_size = 0, 1
        elif tp_size is None:
            raise ValueError("tp_size is required when tp_rank is provided.")
        if not 0 <= tp_rank < tp_size:
            raise ValueError(f"Invalid tensor-parallel rank: {tp_rank}/{tp_size}.")
        if tp_size != 1 and tp_group is None:
            raise ValueError("tp_group is required when tp_size > 1.")
        self.tp_rank, self.tp_size, self.tp_group = tp_rank, tp_size, tp_group
        if dp_lm_head_tp and (tp_size == 1 or not skip_all_gather):
            raise ValueError(
                "dp_lm_head_tp needs a vocab-sharded head (tp_size > 1) and "
                "skip_all_gather=True"
            )
        self.dp_lm_head_tp = dp_lm_head_tp
        self.attn_tp_size = attn_tp_size
        if attn_tp_size < 1:
            raise ValueError("attention TP size must be positive")
        if dp_lm_head_tp and max(tp_size, attn_tp_size) % min(tp_size, attn_tp_size):
            raise ValueError("LM head and attention TP groups must tile each other")
        self._row_replicas = min(attn_tp_size, tp_size) if dp_lm_head_tp else 1
        self._head_spans_dp = dp_lm_head_tp and tp_size > attn_tp_size

        # DP head gathers contain the sampled/verify rows across DP groups,
        # not all prefill tokens. Larger prompt-logprob batches use NCCL.
        self._logits_ag_max_tokens = self._LOGITS_AG_MAX_TOKENS
        if dp_lm_head_tp:
            max_requests = global_server_args_dict.get("max_num_seqs") or 0
            verify_tokens = (
                global_server_args_dict.get("speculative_num_draft_tokens") or 1
                if global_server_args_dict.get("speculative_algorithm") is not None
                else 1
            )
            self._logits_ag_max_tokens = max(
                self._logits_ag_max_tokens, max_requests * verify_tokens
            )
        self._all_gather_state = self._LOGITS_AG_STATE_UNINITIALIZED
        self._dist_argmax_state = self._LOGITS_DIST_ARGMAX_UNINITIALIZED
        self._dist_argmax_binding: tuple[object, ...] | None = None

        self.final_logit_softcapping = getattr(
            self.config, "final_logit_softcapping", None
        )
        if (
            self.final_logit_softcapping is not None
            and self.final_logit_softcapping < 0
        ):
            self.final_logit_softcapping = None

        # Gate the fused lm_head GEMM to Kimi only. See ``_lm_head_matmul``.
        self._use_fused_lm_head = getattr(self.config, "model_type", None) == "kimi_k2"
        self._decode_projection: Bf16TPColumnProjectionState | None = None
        # Global token id of this rank's first vocabulary column when the
        # sampled rows stay vocab-sharded; see keep_sampled_logits_vocab_sharded.
        self._sampled_shard_start: int | None = None
        # When enabled by a sampler that reads zero-copy 3-D
        # ``[rows, tp_size, vocab_shard]`` logits directly, decode
        # ``all_to_all_transpose`` skips the materializing transpose copy.
        self._allow_untransposed_decode_logits: bool = False

    @torch.inference_mode(False)
    def prepare_decode_projection(
        self, lm_head: VocabParallelEmbedding, max_rows: int
    ) -> None:
        """Prepare the peer exchange for eligible uniform decode graphs."""
        weight = lm_head.weight
        if (
            not self._head_spans_dp
            or self._row_replicas != 1
            or not weight.is_cuda
            or lm_head.num_added_embeddings
            or self._use_fused_lm_head
            or should_apply_lm_head_quant_method(lm_head, lm_head.quant_method)
            or _dist_argmax_vetoed()
        ):
            return
        assert self.tp_group is not None
        group = pg_manager.get_device_process_group(self.tp_group)
        if not multicast_reachable(group):
            return
        channels = weight.shape[0] * self.tp_size
        supported = (
            weight.dtype == torch.bfloat16
            and channels == self.config.vocab_size
            and weight.is_contiguous()
            and weight.data_ptr() % 16 == 0
            and fused_tp_column_projection_supported(
                self.tp_size,
                weight.shape[1],
                channels,
                max_rows,
                weight.dtype,
                weight.device,
                weight_dtype=weight.dtype,
            )
        )
        if not self._agree_across_tp(supported, group, weight.device):
            return
        # The head already owns its standard TP exchange. Prepare only the
        # fused state to avoid allocating a second full-width receive buffer.
        try:
            state = create_fused_tp_column_projection_state(
                group,
                weight.device,
                max_rows,
                weight.shape[1],
                channels,
                weight_dtype=weight.dtype,
            )
        except MulticastUnavailable:
            # Even a reachable group can lack a mapping for this allocation.
            return
        projection = cast("Bf16TPColumnProjectionState", state)
        # Cache the full-vocabulary mask before capture, separately from the shard mask.
        self._mask_logits(projection.borrow_column_output((1,) * self.tp_size), 0)
        if self._decode_projection is not None:
            self._decode_projection.close()
        self._decode_projection = projection

    def _mask_logits(self, logits: torch.Tensor, start: int) -> torch.Tensor:
        """Apply model-specific vocabulary exclusions starting at global column start."""
        return logits

    def allow_untransposed_decode_logits(self, enabled: bool = True) -> None:
        """Allow decode LM-head all-to-all to return zero-copy 3-D logits."""
        self._allow_untransposed_decode_logits = bool(enabled)

    def require_full_vocab_logits(self) -> None:
        """Turn the fused draft argmax off so every forward returns full-vocab logits.

        Draft models construct with ``do_argmax=True``: under tensor
        parallelism the fused path reduces the argmax across the vocab shards
        and hands back the local shard's logits, which only a greedy proposal
        can live with. A consumer that samples from the draft distribution
        calls this once after construction
        and before the first forward; the ordinary vocab all-gather then runs
        on every draft step. This also disables cross-DP sharded argmax,
        so the head returns each DP group's full-vocabulary rows.
        Returns None.
        """
        self.do_argmax = False

    def fuse_argmax(self) -> None:
        """Emit ``next_token_ids`` from every forward, as draft models do.

        For a target model whose sampler reads only each row's argmax (greedy
        sampling without logprobs or grammar masks). Under tensor parallelism
        the argmax is then reduced across the vocabulary shards, and
        ``next_token_logits`` stays this rank's shard instead of the gathered
        vocabulary. Call once after construction and before the first forward.
        Returns None.
        """
        if self._sampled_shard_start is not None:
            raise RuntimeError(
                "the sampled rows already stay vocab-sharded for a sampler that "
                "selects candidates; it does not read the fused argmax"
            )
        self.do_argmax = True

    @property
    def sampled_logits_vocab_sharded(self) -> bool:
        """Whether ``keep_sampled_logits_vocab_sharded`` turned the shard on:
        ``forward`` then returns the sampled rows as ``vocab_shard``."""
        return self._sampled_shard_start is not None

    def sampled_shard_dtype(self, lm_head: VocabParallelEmbedding) -> torch.dtype:
        """The dtype of the shard logits ``sampled_vocab_shard`` hands the sampler: the head's projection dtype."""
        return lm_head.weight.dtype

    def sampled_shard_softcap(self) -> tuple[float | None, str | None]:
        """The softcap ``_finish_logits`` applies, as ``vocab_shard_topk``'s
        ``(softcap, softcap_form)``: the fused sigmoid form."""
        cap = self.final_logit_softcapping
        return (cap, "sigmoid") if cap else (None, None)

    def projects_vocab_shards(self, lm_head: VocabParallelEmbedding) -> bool:
        """Whether every rank projects whole columns of one unquantized head.

        Plain TP vocabulary sharding, without the attention-DP row exchanges or
        DP sampling, which the vocabulary-shard consumers all require.
        """
        return not (
            self.skip_all_gather or self.dp_lm_head_tp
        ) and self._projects_head_columns(lm_head)

    def _projects_head_columns(self, lm_head: VocabParallelEmbedding) -> bool:
        """Whether every rank projects whole columns of one unquantized
        vocab-parallel head, without DP sampling."""
        # Plain vocab-parallel heads only (a replicated or absent head has no
        # vocabulary shard).
        if not isinstance(lm_head, VocabParallelEmbedding):
            return False
        return not (
            self.tp_size <= 1
            or self.dp_sampling_enabled
            # A quantized head's method; a dense head's (Inkling2's FP32
            # output) only chooses the GEMM's output precision.
            or (
                should_apply_lm_head_quant_method(lm_head, lm_head.quant_method)
                and not isinstance(lm_head.quant_method, UnquantizedEmbeddingMethod)
            )
        )

    @property
    def head_rows_replicated(self) -> bool:
        """Whether every rank of the head's group projects the same rows: no
        attention-DP head spans DP replicas, so none gathers their rows."""
        return not self._head_spans_dp

    def gathers_shard_projections(self, lm_head: VocabParallelEmbedding) -> bool:
        """Whether the gathered logits are the ranks' ``_project_logits`` side by side.

        Equal, unpadded shards without added tokens tile the vocabulary, and
        nothing scales or caps the logits after the projection. A processor
        that caps them elsewhere than ``sampled_shard_softcap`` overrides this.
        An attention-DP head within one attention TP group also qualifies: its
        ranks project the same rows and gather the shards without a row exchange.
        """
        if not (
            self.projects_vocab_shards(lm_head)
            or (
                self.dp_lm_head_tp
                and self.head_rows_replicated
                and self._projects_head_columns(lm_head)
            )
        ):
            return False
        shard = lm_head.shard_indices
        columns = int(shard.num_org_elements)
        return (
            self.logit_scale is None
            and self.sampled_shard_softcap() == (None, None)
            and int(shard.num_added_elements) == 0
            and int(shard.num_org_elements_padded) == columns
            and columns * self.tp_size == self.config.vocab_size
            and int(shard.org_vocab_start_index) == columns * self.tp_rank
        )

    def keep_sampled_logits_vocab_sharded(
        self,
        lm_head: VocabParallelEmbedding,
        supports: Callable[[torch.dtype, int, int], bool],
    ) -> bool:
        """Leave the sampled rows' logits as this rank's vocabulary shard.

        For a sampler that selects each row's best ``top_k`` candidates per
        vocabulary shard and gathers only those (``SampledVocabShard``):
        ``forward`` then returns ``next_token_logits=None`` with
        ``vocab_shard`` set, and skips the whole-row vocab all-gather and the
        softcap, which the sampler's selection or its own whole-row gather
        applies. A fused greedy verifier may instead receive a deferred
        projection that also consumes its mask. Prompt logprobs still gather
        whole rows. Call once after construction and before the first forward.

        Args:
            lm_head: The vocab-parallel head the processor projects through.
            supports: The sampler's ``supports_vocab_shard``: whether it
                selects from shards of a dtype, columns per shard and rank count.

        Returns:
            Whether the head's layout allows it (then it is on): plain TP
            vocabulary sharding of a dense 16-bit head (its rows padded past
            the vocabulary at most in the last shards) whose token ids are
            exact in the fp32 the candidates travel in, in shards the sampler
            takes.
        """
        if (
            not self.projects_vocab_shards(lm_head)
            or self.do_argmax
            or self.config.vocab_size > 2**24
        ):
            return False
        shard = lm_head.shard_indices
        weight = lm_head.weight
        columns = int(shard.num_org_elements)
        vocab_size = self.config.vocab_size
        # The real vocabulary ends in the last shard; the head's padding
        # rows past it are never sampled (the gathered rows drop them).
        last = vocab_size - columns * (self.tp_size - 1)
        if (
            int(shard.num_added_elements) != 0
            or int(shard.num_org_elements_padded) != columns
            or not 0 < last <= columns
            or int(shard.org_vocab_start_index) != columns * self.tp_rank
            or weight.dtype not in (torch.bfloat16, torch.float16)
            or not supports(self.sampled_shard_dtype(lm_head), last, self.tp_size)
        ):
            return False
        self._sampled_shard_start = columns * self.tp_rank
        return True

    def sampled_vocab_shard(
        self, logits: torch.Tensor, lm_head: VocabParallelEmbedding
    ) -> SampledVocabShard:
        """The sampled rows of this rank's raw head logits, as a vocabulary shard.

        Call it only after ``keep_sampled_logits_vocab_sharded`` turns the
        shard on.

        Args:
            logits: ``[rows, shard]`` LM-head GEMM output of this rank.
            lm_head: The vocab-parallel head that produced them.

        Returns:
            The shard ``forward`` hands the sampler as ``vocab_shard``.
        """
        assert self._sampled_shard_start is not None
        softcap, softcap_form = self.sampled_shard_softcap()
        start = self._sampled_shard_start
        return SampledVocabShard(
            logits=logits,
            columns=min(logits.shape[1], self.config.vocab_size - start),
            vocab_start=start,
            logit_scale=self.logit_scale,
            softcap=softcap,
            softcap_form=softcap_form,
            tp_size=self.tp_size,
            tp_group=self.tp_group,
            gather_full=functools.partial(
                self._finish_logits,
                lm_head=lm_head,
                plan=None,
                lm_head_tp_row_counts=None,
                local_dp_rows=None,
                require_full_vocab=False,
                is_decode=False,
            ),
        )

    @property
    def dp_sampling_replicated_head(self) -> bool:
        """Whether batch-DP verification can split rows before the head GEMM."""
        return self.skip_all_gather and not self.dp_lm_head_tp

    def configure_dp_logits_layout(self, runtime: DpSamplingRuntimeConfig) -> None:
        if self.dp_lm_head_tp and self.tp_size != self.attn_tp_size:
            raise ValueError(
                "DP sampling requires aligned attention and LM head TP groups"
            )
        if (
            not runtime.enabled
            or runtime.topology is None
            or runtime.min_bs is None
            or runtime.max_bucket_bs is None
            or runtime.vocab_size is None
            or runtime.device is None
        ):
            raise RuntimeError("enabled DP sampling runtime is incomplete")
        topology = runtime.topology
        self.dp_sampling_enabled = True
        self.dp_num_tokens_per_req = runtime.num_tokens_per_req
        self.dp_sampling_min_bs = runtime.min_bs
        self._logits_layout_executor = LogitsLayoutExecutor(
            tp_rank=topology.tp_rank,
            tp_size=topology.tp_size,
            tp_group=topology.tp_group,
            max_bucket_bs=runtime.max_bucket_bs,
            num_tokens_per_req=runtime.num_tokens_per_req,
            vocab_size=runtime.vocab_size,
            device=runtime.device,
        )

    def _resolve_logits_layout_plan(
        self,
        hidden_states: torch.Tensor,
        logits_metadata: LogitsMetadata,
    ) -> LogitsLayoutPlan | None:
        if not self.dp_sampling_enabled:
            return None
        if not logits_metadata.forward_mode.is_decode():
            return None
        n = self.dp_num_tokens_per_req
        rows = hidden_states.shape[0]
        if rows % n != 0:
            raise ValueError(f"hidden_states have {rows} rows, not divisible by N={n}")
        effective_bs = rows // n
        bucket_bs = ((effective_bs + self.tp_size - 1) // self.tp_size) * self.tp_size
        if effective_bs < self.dp_sampling_min_bs:
            return None
        return LogitsLayoutPlan(
            effective_bs=effective_bs,
            bucket_bs=bucket_bs,
            tp_size=self.tp_size,
            num_tokens_per_req=n,
        )

    def _tp_group_multicast_reachable(self) -> bool:
        """Whether the gather's symmetric buffer can map multicast here.

        Topology now only admits: an NVLink domain can span hosts, so a
        host-spread group is asked of the fabric rather than refused outright,
        and without fabric the rendezvous hangs rather than failing over. The
        rank count cannot stand in for the topology test -- a strided group can
        be smaller than one host's device count while living on two.

        The world fabric map is gathered during distributed initialization, so
        the group verdict is a local lookup with no dispatch-time collective.
        """
        if self.tp_group is None:
            return False

        from tokenspeed_kernel.ops.communication.fabric import (
            group_has_fabric,
        )

        from tokenspeed.runtime.utils.env import global_server_args_dict

        mapping = global_server_args_dict.get("mapping")
        nprocs_per_node = getattr(mapping, "nprocs_per_node", None)
        spans_hosts = bool(nprocs_per_node) and (
            len({rank // nprocs_per_node for rank in self.tp_group}) > 1
        )
        if not spans_hosts:
            return True
        return group_has_fabric(self.tp_group)

    def _init_all_gather_state(
        self, lm_head: VocabParallelEmbedding, words_per_logit: int
    ) -> TritonRSAGState | None:
        if not current_platform().is_nvidia or _force_deterministic_rsag():
            return None

        if (
            self.tp_size == 1
            or (self.skip_all_gather and not self.dp_lm_head_tp)
            or not self._tp_group_multicast_reachable()
        ):
            return None

        # A quantized head may keep its weight transposed, so read the shard width, not its rows.
        vocab_padded = lm_head.num_embeddings_per_partition * self.tp_size
        if vocab_padded % (self.tp_size * 8) != 0:
            return None

        key = (
            self.tp_group,
            vocab_padded * words_per_logit,
            self._logits_ag_max_tokens,
        )
        if key not in self._LOGITS_AG_STATES:
            self._LOGITS_AG_STATES[key] = create_state(
                group=pg_manager.get_process_group("nccl", self.tp_group),
                rank_in_group=self.tp_rank,
                max_tokens=self._logits_ag_max_tokens,
                hidden_size=vocab_padded * words_per_logit,
                device=None,
            )
        return self._LOGITS_AG_STATES[key]

    def _agree_across_tp(self, ok: bool, group, device: torch.device) -> bool:
        """Reduce a per-rank verdict so the whole group takes the same path."""
        vote = torch.tensor([int(ok)], dtype=torch.int32, device=device)
        torch.distributed.all_reduce(
            vote, op=torch.distributed.ReduceOp.MIN, group=group
        )
        return bool(vote.item())

    def acquire_dist_argmax_state(
        self,
        lm_head: VocabParallelEmbedding,
        *,
        max_M: int,
        skip_ping_pong: bool,
        dtype: torch.dtype,
    ) -> DistArgmaxState | None:
        """Build this TP group's distributed-argmax state, or None to fall back.

        Shared by the sampler and the drafters. Construction rendezvouses and
        barriers, so a rank deciding alone would strand the others: platform
        eligibility and the build outcome are both reduced with MIN. Callers
        apply their own config-uniform gates first, which may return early
        because those cost no collective work.

        Args:
            lm_head: The vocab-parallel head whose shard the argmax reduces.
            max_M: Largest row count the caller will ever pass.
            skip_ping_pong: Pin the slot band instead of alternating; only
                when the caller synchronizes across ranks between calls.
            dtype: Value dtype of the logits selected by the caller.

        Returns:
            The state, or None when this group must use the gather path.
        """
        device = lm_head.weight.device
        key = (
            self.tp_group,
            lm_head.num_embeddings_per_partition,
            max_M,
            skip_ping_pong,
            dtype,
            device,
        )
        if key in self._LOGITS_DIST_ARGMAX_STATES:
            return self._LOGITS_DIST_ARGMAX_STATES[key]
        if is_current_stream_capturing(device):
            return None  # never rendezvous inside capture; warmup probes first

        group = pg_manager.get_device_process_group(self.tp_group)
        if self._agree_across_tp(
            current_platform().is_nvidia and dist_argmax_available(), group, device
        ):
            state = try_create_dist_argmax_state(
                group=group,
                rank_in_group=self.tp_rank,
                max_M=max_M,
                dtype=dtype,
                device=device,
                skip_ping_pong=skip_ping_pong,
            )
            if not self._agree_across_tp(state is not None, group, device):
                state = None
        else:
            state = None
        self._LOGITS_DIST_ARGMAX_STATES[key] = state
        return state

    def can_fuse_decode_head(self) -> bool:
        """Whether this target can replace dense decode logits with distributed IDs."""
        return (
            (self.do_argmax or self._sampled_shard_start is not None)
            and not self.dp_lm_head_tp
            and self._dist_argmax_eligible()
        )

    def _dist_argmax_eligible(self) -> bool:
        # The kernel's cross-rank reduce is a single warp shuffle.
        return (
            not _dist_argmax_vetoed()
            and 2 <= self.tp_size <= 32
            and (not self.skip_all_gather or self.dp_lm_head_tp)
            and not self.dp_sampling_enabled
        )

    def _init_dist_argmax_state(
        self, lm_head: VocabParallelEmbedding, logits_dtype: torch.dtype
    ):
        if not self._dist_argmax_eligible():
            return None

        # A quantized head may keep its weight transposed or packed, so take the shard width and logits dtype instead.
        vocab_per_rank = lm_head.num_embeddings_per_partition
        if vocab_per_rank * self.tp_size != self.config.vocab_size:
            return None  # padded vocab: sharded argmax could pick a pad column
        state = None
        if supports_dist_argmax_shape(vocab_per_rank, logits_dtype, self.tp_size):
            state = self.acquire_dist_argmax_state(
                lm_head,
                max_M=self._LOGITS_DIST_ARGMAX_MAX_TOKENS,
                # DP heads can run consecutively without a group-wide barrier.
                skip_ping_pong=not self.dp_lm_head_tp,
                dtype=logits_dtype,
            )
        if state is None and not is_current_stream_capturing(lm_head.weight.device):
            state = VocabParallelArgmax(self.tp_group, self.tp_rank * vocab_per_rank)
        return state

    def prepare_communication(self, lm_head: VocabParallelEmbedding) -> None:
        """Resolve distributed argmax once at startup, outside graph capture.

        A None state is a prepared fallback, distinct from the uninitialized
        sentinel. The kernel state is built per logits dtype because the
        runtime logits dtype is only known on the forward path (a quantized
        head may store its weight transposed or packed, in a narrower dtype):
        every supported dtype is prepared up front and the forward selects by
        ``logits.dtype``. The state depends on head geometry, not weight
        values, so in-place weight updates reuse it; a startup head
        replacement reprobes only when its shard width, device or the
        sampling gate changes.
        """
        enabled = self.do_argmax and self._dist_argmax_eligible()
        geometry = (
            (lm_head.num_embeddings_per_partition, lm_head.weight.device)
            if enabled
            else None
        )
        binding = (
            self.do_argmax,
            self.skip_all_gather,
            self.dp_sampling_enabled,
            self.tp_group,
            self.tp_rank,
            self.tp_size,
            self.config.vocab_size,
            geometry,
        )
        if (
            self._dist_argmax_state is not self._LOGITS_DIST_ARGMAX_UNINITIALIZED
            and self._dist_argmax_binding == binding
        ):
            return
        if enabled and is_current_stream_capturing(lm_head.weight.device):
            raise RuntimeError(
                "Distributed argmax must be prepared before CUDA graph capture"
            )
        self._dist_argmax_state = (
            self._prepare_dist_argmax_states(lm_head) if enabled else None
        )
        self._dist_argmax_binding = binding

    def _prepare_dist_argmax_states(
        self, lm_head: VocabParallelEmbedding
    ) -> DistArgmaxPrepared | None:
        """Build the per-dtype states; None when the head cannot shard-argmax."""
        states = {
            dtype: self._init_dist_argmax_state(lm_head, dtype)
            for dtype in self._LOGITS_DIST_ARGMAX_DTYPES
        }
        if all(state is None for state in states.values()):
            return None  # padded vocab: gather, then argmax the full vocab
        fallback = next(
            (
                state
                for state in states.values()
                if isinstance(state, VocabParallelArgmax)
            ),
            None,
        )
        if fallback is None:
            fallback = VocabParallelArgmax(
                self.tp_group, self.tp_rank * lm_head.num_embeddings_per_partition
            )
        return DistArgmaxPrepared(states=states, fallback=fallback)

    def _prepared_dist_argmax_state(self, logits_dtype: torch.dtype):
        """The startup-prepared state for ``logits_dtype``; None to gather.

        Never constructs: every rendezvous belongs to ``prepare_communication``.
        An uninitialized or rejected gate gathers (or argmaxes locally); a
        prepared dtype outside the startup set uses the portable fallback.
        """
        prepared = self._dist_argmax_state
        if prepared is None or prepared is self._LOGITS_DIST_ARGMAX_UNINITIALIZED:
            return None
        return prepared.states.get(logits_dtype, prepared.fallback)

    def forward(
        self,
        input_ids,
        hidden_states,
        lm_head: VocabParallelEmbedding,
        logits_metadata: LogitsMetadata,
        aux_hidden_states: torch.Tensor | None = None,
    ) -> LogitsProcessorOutput:
        """The model exit: prompt logprobs, the sampled rows, their logits.

        ``hidden_states`` are every input row of the forward, or this rank's
        shard of them under query context parallelism
        (``logits_metadata.query_shard``), or -- when the model selected its
        logits rows itself (``logits_rows_selected``) -- the sampled rows
        already. Prompt logprobs are scored first, where the activations
        live, then the sampled rows are selected: ``hidden_states[gather_ids]``
        on whole rows, :func:`gather_sampled_rows` over the group on a shard
        (every rank ends with the batch's ``[bs, hidden]`` rows in request
        order, so the LM head and the vocab all-gather run as without a
        shard). A FULL hidden capture is the rows as given -- the shard under
        a shard, which is what a drafter's extend step consumes; a LAST
        capture is the selected ``[bs, hidden]`` rows (the aux taps', when the
        model has them), whole on every rank.
        """
        shard = self._query_shard(logits_metadata)
        empty_selection = (
            logits_metadata.logits_rows_selected and hidden_states.shape[0] == 0
        )
        if empty_selection and logits_metadata.input_logprob_rows is not None:
            raise ValueError("selected logits rows cannot provide input logprobs")
        input_token_logprobs = input_top = input_token_ids_logprobs = None
        if logits_metadata.needs_prompt_scoring(
            self.tp_group if self._head_spans_dp else None
        ):
            if self._head_spans_dp:
                # The prompt exchange also supplies the sampled projection's
                # row counts. Keep them local to this invocation.
                logits_metadata = dataclasses.replace(logits_metadata)
            input_token_logprobs, input_top, input_token_ids_logprobs = (
                self.compute_input_token_logprobs(
                    hidden_states, lm_head, logits_metadata, shard
                )
            )

        # Cache-only chunks may have no logits rows. DP heads still join
        # their peers' exchange, and every layout retains the empty taps.
        if empty_selection:
            capture = None
            if logits_metadata.capture_hidden_mode.need_capture():
                capture = (
                    torch.cat(aux_hidden_states, dim=-1)
                    if aux_hidden_states
                    else hidden_states
                )
            next_token_ids = None
            if self.dp_lm_head_tp and self.do_argmax:
                logits, next_token_ids = self._get_dp_greedy_output(
                    hidden_states,
                    lm_head,
                    logits_metadata,
                    plan=None,
                )
            elif self.dp_lm_head_tp:
                logits = self._get_logits(
                    hidden_states,
                    lm_head,
                    logits_metadata,
                    require_full_vocab=False,
                )
            else:
                logits = hidden_states.new_empty(
                    (0, self.config.vocab_size), dtype=torch.float32
                )
            return LogitsProcessorOutput(
                next_token_logits=logits,
                next_token_ids=next_token_ids,
                hidden_states=capture,
            )

        # Get the last hidden states and last logits for the next token prediction
        gather_ids = logits_metadata.gather_ids
        # Only a LAST capture stores the sampled rows of the aux hidden states
        # (Eagle3's layer taps), so only then are they selected -- on a shard,
        # gathered: a collective per tap per forward otherwise spent for
        # nothing. Uniform across the group: the mode rides the context.
        aux_pruned_states: list[torch.Tensor] | None = None
        select_aux = (
            aux_hidden_states is not None
            and logits_metadata.capture_hidden_mode.is_last()
        )
        if gather_ids is not None:
            if logits_metadata.logits_rows_selected or (
                # Shapes align iff midlayer already pruned to one row per
                # request (draft first-step reduce). Other paths emit [N, H]
                # with N > bs. A shard's rows are never pre-selected.
                shard is None
                and gather_ids.shape[0] == hidden_states.shape[0]
            ):
                pruned_states = hidden_states
                if select_aux:
                    aux_pruned_states = list(aux_hidden_states)
            elif shard is not None:
                pruned_states = gather_sampled_rows(
                    hidden_states, shard, group=self.tp_group
                )
                if select_aux:
                    aux_pruned_states = [
                        gather_sampled_rows(h, shard, group=self.tp_group)
                        for h in aux_hidden_states
                    ]
            else:
                pruned_states = hidden_states[gather_ids]
                if select_aux:
                    aux_pruned_states = [h[gather_ids] for h in aux_hidden_states]
        else:
            if logits_metadata.forward_mode.is_extend_or_mixed():
                raise RuntimeError(
                    "EXTEND/MIXED forward must set gather_ids on ForwardContext"
                )
            pruned_states = hidden_states
            if select_aux:
                aux_pruned_states = list(aux_hidden_states)

        # Compute logits for the sampled tokens.
        vocab_shard = None
        next_token_ids = None
        deferred_argmax = None
        select = None
        if (
            self.decode_argmax is not None
            and logits_metadata.forward_mode.is_decode()
            and logits_metadata.input_logprob_rows is None
            # DFlash2 sets decode_query_indptr together with the adaptive
            # layout. Packed rows require the ordinary logits before masking.
            and logits_metadata.adaptive_verify_layout is None
            and shard is None
            and not self.dp_lm_head_tp
        ):
            select = self.decode_argmax(pruned_states)
        if self._sampled_shard_start is not None:
            # The sampler selects per shard, or gathers whole rows itself
            # through the same tail as the whole-row path.
            logits_layout_plan = None
            sampled_logits = None
            if select is not None:
                deferred_argmax = select
            else:
                vocab_shard = self.sampled_vocab_shard(
                    self._project_logits(pruned_states, lm_head, None), lm_head
                )
        else:
            logits_layout_plan = self._resolve_logits_layout_plan(
                pruned_states, logits_metadata
            )
            if self.do_argmax and select is not None and logits_layout_plan is None:
                next_token_ids = select(None)
            if next_token_ids is not None:
                sampled_logits = None
            elif self.do_argmax and self.dp_lm_head_tp:
                sampled_logits, next_token_ids = self._get_dp_greedy_output(
                    pruned_states,
                    lm_head,
                    logits_metadata,
                    plan=logits_layout_plan,
                )
            else:
                sampled_logits = self._get_logits(
                    pruned_states,
                    lm_head,
                    logits_metadata,
                    plan=logits_layout_plan,
                    require_full_vocab=False,
                )

        hidden_states_to_store: torch.Tensor | None = None
        if logits_metadata.capture_hidden_mode.need_capture():
            if logits_metadata.capture_hidden_mode.is_full():
                if aux_hidden_states is not None:
                    aux_hidden_states = (
                        aux_hidden_states[0]
                        if len(aux_hidden_states) == 1
                        else torch.cat(aux_hidden_states, dim=-1)
                    )
                    hidden_states_to_store = aux_hidden_states
                else:
                    hidden_states_to_store = hidden_states
            elif logits_metadata.capture_hidden_mode.is_last():
                # Get the last token hidden states; pruned states only contain
                # the last tokens already (on a shard: the batch's gathered
                # [bs, hidden] rows, so the capture is whole on every rank).
                if aux_pruned_states is not None:
                    hidden_states_to_store = (
                        aux_pruned_states[0]
                        if len(aux_pruned_states) == 1
                        else torch.cat(aux_pruned_states, dim=-1)
                    )
                else:
                    hidden_states_to_store = pruned_states
            else:
                raise RuntimeError("Should never reach")

        # Greedy draft path: emit token ids here, fusing the cross-rank
        # vocab reduction into the argmax when gated on.
        if self.do_argmax and next_token_ids is None:
            next_token_ids = self._argmax(sampled_logits)
        return LogitsProcessorOutput(
            next_token_logits=sampled_logits,
            next_token_ids=next_token_ids,
            hidden_states=hidden_states_to_store,
            logits_layout_plan=logits_layout_plan,
            vocab_shard=vocab_shard,
            deferred_argmax=deferred_argmax,
            deferred_argmax_rows=(
                pruned_states.shape[0] if deferred_argmax is not None else None
            ),
            untransposed_vocab_size=(
                self.config.vocab_size
                if sampled_logits is not None and sampled_logits.ndim == 3
                else None
            ),
            input_token_logprobs=input_token_logprobs,
            input_top_logprobs_val=None if input_top is None else input_top[0],
            input_top_logprobs_idx=None if input_top is None else input_top[1],
            input_token_ids_logprobs_val=input_token_ids_logprobs,
        )

    def _query_shard(self, logits_metadata: LogitsMetadata) -> QueryShardPlan | None:
        """The forward's query shard when ``hidden_states`` are a shard.

        The shard's collectives (the sampled-row gather, the gather of the
        planned prompt rows) run over this processor's TP group: it is the LM
        head's vocab-shard group, every rank of which must hold the same rows
        for the vocab all-gather to be consistent, and query context
        parallelism shards queries over exactly that group
        (``Mapping``: ``qcp_size == attn_tp_size``). A plan of another
        width, or a replicated head (attention DP), names a layout this
        processor cannot serve.
        """
        plan = logits_metadata.query_shard
        if plan is None or plan.size == 1:
            return None
        if plan.size != self.tp_size or self.skip_all_gather:
            head = (
                "a replicated LM head"
                if self.skip_all_gather
                else f"an LM head sharded over {self.tp_size} ranks"
            )
            raise ValueError(
                f"query shard of {plan.size} ranks over {head}: the sampled rows "
                "and prompt logprobs are gathered over the head's vocab-shard "
                "group, so the query shard group must be it"
            )
        return plan

    def compute_input_token_logprobs(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        logits_metadata: LogitsMetadata,
        shard: QueryShardPlan | None,
    ) -> tuple[
        torch.Tensor | None,
        tuple[torch.Tensor, torch.Tensor] | None,
        torch.Tensor | None,
    ]:
        """Logprob of each named prompt row's next token, position-chunked.

        The rows (``logits_metadata.input_logprob_rows``) are pushed through the
        LM head ``chunk_tokens`` at a time so the transient ``[rows, vocab]``
        logits stay bounded; each chunk takes the same ``_get_logits`` route
        as the sampled rows (quantized head, rl-bitwise GEMM, TP gather,
        softcap) and the sampler's own ``gather_token_logprobs`` in the
        launch's ``--logprob-order``, so prompt and output logprobs of one
        token agree bitwise. Both orders are row-local, so the chunk size
        never changes a value. The chunks ask for
        a private full-vocab tensor (``require_full_vocab=True``): the
        multicast gather returns a view of the TP group's shared buffer that
        the next chunk's gather on a faster rank would overwrite while this
        rank still reads it, so the chunk loop never takes that path.

        Under a query shard (``InputLogprobRows.rows_per_rank`` is set) the
        rows this rank holds are the plan's rows inside its shard. The head
        is vocab-sharded over the same group, so a row's full-vocabulary
        logits need every rank's slice *of that row*: the planned rows'
        activations are all-gathered first (one collective with the
        per-rank counts, then put back in row order) and the chunk loop then
        runs over the whole plan on every rank, exactly as without a shard.
        Every rank ends with the same fp32 vector -- the unsharded forward's
        bit for bit, since each row meets the same operands -- so no result
        gather follows and the per-request NaN audit agrees across the
        group. A rank without any planned row contributes no activation and
        still joins the gather and every chunk's vocab all-gather.

        Args:
            hidden_states: The ``[num_input_rows, hidden]`` activations this
                rank holds, one row per input token it computed.
            lm_head: The vocab-parallel head.
            logits_metadata: Carries ``input_logprob_rows``.
            shard: The forward's query shard as ``forward`` resolved it
                (``_query_shard``): the plan whose rows ``hidden_states`` are,
                ``None`` when they are the whole forward's.

        With the plan's ``top_k`` each chunk's rows also get their ``top_k``
        most likely tokens from ``top_token_logprobs``, the function the
        sampled rows' alternatives come from, so a row's alternatives are
        the same whether it is a prompt row or a sampled one, and a target's
        value equals its own top-k entry bit for bit. Top-k is taken in
        torch's logprob order only (the ingress refuses it otherwise).

        With the plan's token ids (the requests' ``token_ids_logprob_rows``)
        the loop computes each chunk's fp32 log-softmax once and reads the
        prompt logprobs, the top-k and the requested ids from that one
        tensor, so the value at a row's own target is that row's prompt
        logprob bit for bit. The ids are this rank's own rows', like the
        targets, so nothing about them is exchanged. A forward without token
        ids runs as before. Torch's logprob order only, like top-k.

        Returns:
            fp32 ``[plan rows]`` logprobs in row order, the whole plan's, and
            with a ``top_k`` the ``([plan rows, top_k]`` fp32 values,
            ``[plan rows, top_k]`` int64 ids``) of each row's most likely next
            tokens, most likely first; None without one. With token ids,
            their fp32 ``[ids]`` logprobs flat in row then id order; None
            without any. A peer participating only in the head exchanges
            returns three None values.

        Raises:
            ValueError: The model narrowed its logits rows (``hidden_states``
                does not cover every input row it computed), so prompt rows
                have no activations to read.
        """
        plan = logits_metadata.input_logprob_rows
        local_plan = plan is not None
        prompt_counts = None
        chunk_tokens = plan.chunk_tokens if plan is not None else 0
        if self._head_spans_dp:
            # Cross-DP heads have no query shard. The sampled projection
            # keeps preselected rows or one row per gather index.
            gather_ids = logits_metadata.gather_ids
            sampled = (
                hidden_states.shape[0]
                if logits_metadata.logits_rows_selected or gather_ids is None
                else gather_ids.shape[0]
            )
            num_rows = plan.num_result_rows if plan is not None else 0
            headers = self._gather_lm_head_counts(sampled, num_rows, chunk_tokens)
            logits_metadata.lm_head_row_counts = [n for n, _, _ in headers]
            prompt_counts = [n for _, n, _ in headers]
            if not any(prompt_counts):
                return None, None, None
            chunk_tokens = min(chunk for _, n, chunk in headers if n)
            if chunk_tokens <= 0:
                raise ValueError("input_logprob_chunk_tokens must be positive")
            if plan is None:
                empty = torch.empty(0, dtype=torch.int64, device=hidden_states.device)
                plan = InputLogprobRows(
                    rows=empty,
                    targets=empty,
                    slots=empty,
                    num_input_rows=hidden_states.shape[0],
                    chunk_tokens=chunk_tokens,
                    rows_per_rank=None,
                    gathered_to_rows=None,
                )
        assert plan is not None
        if (logits_metadata.logits_rows_selected and local_plan) or (
            hidden_states.shape[0] != plan.num_input_rows
        ):
            raise ValueError(
                "input logprobs need one activation row per input token; this "
                f"model narrowed {plan.num_input_rows} input rows to "
                f"{hidden_states.shape[0]} logits rows"
            )
        if plan.chunk_tokens <= 0:
            raise ValueError("input_logprob_chunk_tokens must be positive")
        if (plan.rows_per_rank is None) != (shard is None) or (
            plan.gathered_to_rows is None
        ) != (shard is None):
            raise ValueError(
                "input logprob rows were staged for "
                f"{'a sharded' if plan.rows_per_rank is not None else 'an unsharded'} "
                f"forward but the forward is {'sharded' if shard else 'not'}"
            )
        if shard is None:
            # Chunks index the activations in place: no [rows, hidden] copy.
            source, index = hidden_states, plan.rows
            staged_rows = index.shape[0]
        else:
            if plan.rows.shape[0] != plan.rows_per_rank[shard.rank]:
                raise ValueError(
                    f"query shard rank {shard.rank} staged {plan.rows.shape[0]} "
                    f"prompt rows but its share of the plan is "
                    f"{plan.rows_per_rank[shard.rank]}"
                )
            source = token_all_gather_rows(
                hidden_states[plan.rows], self.tp_group, list(plan.rows_per_rank)
            ).index_select(0, plan.gathered_to_rows)
            index = None
            staged_rows = source.shape[0]
        num_rows = plan.num_result_rows
        if staged_rows != num_rows:
            raise ValueError(
                f"{num_rows} prompt-logprob targets for {staged_rows} rows"
            )
        # A k larger than the vocabulary returns every token
        # (``top_token_logprobs``), so the buffers below hold that many.
        top_k = min(plan.top_k, self.config.vocab_size)
        if top_k > 0 and self.logprob_order != "torch":
            raise ValueError(
                "top-k prompt logprobs need --logprob-order torch, not "
                f"{self.logprob_order}"
            )
        token_id_out = None
        if plan.token_ids is not None:
            if self.logprob_order != "torch":
                raise ValueError(
                    "token id prompt logprobs need --logprob-order torch, not "
                    f"{self.logprob_order}"
                )
            token_id_out = torch.empty(
                plan.token_ids.shape[0],
                dtype=torch.float32,
                device=hidden_states.device,
            )
        out = torch.empty(num_rows, dtype=torch.float32, device=hidden_states.device)
        top = None
        if top_k > 0:
            top = (
                torch.empty(
                    (num_rows, top_k), dtype=torch.float32, device=hidden_states.device
                ),
                torch.empty(
                    (num_rows, top_k), dtype=torch.int64, device=hidden_states.device
                ),
            )
        if prompt_counts is None:
            metadata = logits_metadata
            chunks = _prompt_chunks([num_rows], chunk_tokens, rank=0, replicas=1)
        else:
            # Reuse a separate copy so sampled rows retain their original counts.
            metadata = dataclasses.replace(logits_metadata)
            chunks = _prompt_chunks(
                prompt_counts,
                chunk_tokens,
                rank=self.tp_rank,
                replicas=self._row_replicas,
            )
        for begin, end, sizes in chunks:
            rows = source[begin:end] if index is None else source[index[begin:end]]
            if prompt_counts is not None:
                metadata.lm_head_row_counts = sizes
            logits = self._get_logits(
                rows,
                lm_head,
                metadata,
                plan=None,
                require_full_vocab=True,
            )
            if begin < end:
                logprobs = None
                if token_id_out is None:
                    out[begin:end] = gather_token_logprobs(
                        logits,
                        plan.targets[begin:end],
                        logprob_order=self.logprob_order,
                    )
                else:
                    # One fp32 log-softmax for the chunk: its prompt logprobs,
                    # its top-k and its requested ids are read from it.
                    logprobs = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
                    out[begin:end] = gather_token_logprobs_torch(
                        logits, plan.targets[begin:end], logprobs=logprobs
                    )
                    lo, hi = plan.token_id_offsets[begin], plan.token_id_offsets[end]
                    token_id_out[lo:hi] = logprobs[
                        plan.token_id_rows[lo:hi] - begin, plan.token_ids[lo:hi]
                    ]
                if top is not None:
                    top[0][begin:end], top[1][begin:end] = top_token_logprobs(
                        logits, top_k, logprobs=logprobs
                    )
                del logprobs
            del logits
        return (out, top, token_id_out) if local_plan else (None, None, None)

    def _gather_lm_head_counts(self, *counts: int) -> list[list[int]]:
        """Exchange host-known counts without synchronizing the forward stream."""
        group = pg_manager.get_process_group("gloo", self.tp_group, name="lm_head_rows")
        local = torch.tensor([counts], dtype=torch.int64, device="cpu")
        gathered = local.new_empty((self.tp_size, len(counts)))
        torch.distributed.all_gather_into_tensor(gathered, local, group=group)
        return gathered.tolist()

    def _lm_head_tp_row_counts(
        self, hidden_states: torch.Tensor, logits_metadata: LogitsMetadata
    ) -> list[int]:
        """Rows each LM-head TP rank brings to the logits GEMM.

        On the decode path every rank's logits rows follow the forward's
        host-side tables -- its decode tokens, or the live rows a narrowing
        drafter reported (``collective_global_num_tokens``) -- so the counts
        are read, not exchanged, and the step stays free of host syncs. The
        other shapes have no table: a prefill keeps one row per request or the
        logprob rows, a MIXED round mixes both, and a model selecting its own
        rows is on its own. Those forwards exchange counts on the host.
        Graph capture records a uniform padded batch on every rank.
        """
        rows = hidden_states.shape[0]
        if logits_metadata.lm_head_row_counts is not None:
            return logits_metadata.lm_head_row_counts
        if logits_metadata.all_decode_or_idle and not (
            logits_metadata.input_logprob_rows is not None
            or logits_metadata.logits_rows_selected
        ):
            table = (
                logits_metadata.collective_global_num_tokens
                if logits_metadata.collective_global_num_tokens is not None
                else logits_metadata.global_num_tokens
            )
            return dp_group_row_counts(
                table, self.tp_group, self.tp_group[self.tp_rank], rows
            )
        if is_current_stream_capturing(hidden_states.device):
            return [rows] * self.tp_size
        return [n for (n,) in self._gather_lm_head_counts(rows)]

    def _project_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """This rank's LM-head GEMM: ``[rows, vocab shard]`` raw logits."""
        quant_method = getattr(lm_head, "quant_method", None)
        if should_apply_lm_head_quant_method(lm_head, quant_method):
            return quant_method.apply(lm_head, hidden_states, embedding_bias)
        if not hasattr(lm_head, "weight"):
            # GGUF models
            return quant_method.apply(lm_head, hidden_states, embedding_bias)
        from tokenspeed.runtime.utils.env import global_server_args_dict

        if global_server_args_dict["numerics"] in BITWISE_ENVELOPES:
            # The weight owner plans with its actual dtype, padding and TP
            # geometry during construction. The processor must not guess
            # that geometry or select from the first runtime batch.
            from tokenspeed.runtime.layers.dense.unquant import (
                UnquantizedLinearMethod,
            )
            from tokenspeed.runtime.layers.vocab_parallel_embedding import (
                UnquantizedEmbeddingMethod,
            )

            if not isinstance(
                quant_method, (UnquantizedLinearMethod, UnquantizedEmbeddingMethod)
            ):
                raise ValueError(
                    "Batch-invariant dense logits require a planned unquantized LM-head method"
                )
            return quant_method.apply(
                lm_head, hidden_states.to(lm_head.weight.dtype), embedding_bias
            )
        cast_hidden = hidden_states.to(lm_head.weight.dtype)
        if current_platform().is_amd:
            fp8 = getattr(lm_head, "fp8_weight", None)
            if (
                fp8 is not None
                and cast_hidden.is_cuda
                and fp8.shape[0] == lm_head.weight.shape[0]
                and cast_hidden.shape[0] <= MV_FP8_WEIGHT_MAX_M
            ):
                # A head with an E4M3 copy (a scale a row): half the bytes.
                return mv_fp8_weight(cast_hidden, fp8, lm_head.fp8_scale)
            return kernel_mm(cast_hidden, lm_head.weight)
        if self._use_fused_lm_head:
            return _lm_head_matmul(cast_hidden, lm_head.weight)
        return self._dense_logits_matmul(cast_hidden, lm_head.weight)

    def _dense_logits_matmul(self, hidden_states: torch.Tensor, weight: torch.Tensor):
        """Dense vocabulary projection after quantized and bitwise plans are resolved."""
        return torch.matmul(hidden_states, weight.T)

    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        logits_metadata: LogitsMetadata | None,
        embedding_bias: torch.Tensor | None = None,
        plan: LogitsLayoutPlan | None = None,
        *,
        require_full_vocab: bool,
    ) -> torch.Tensor:
        """Get logits from hidden_states.

        Args:
            logits_metadata: Forward metadata for the step, or ``None`` when
                projecting rows directly without a forward context (treated as
                not-decode; valid only when the ``dp_lm_head_tp`` row-count
                exchange is inactive).
            require_full_vocab: The caller reads the whole distribution of
                every row and keeps the tensor across further device work
                (prompt logprobs). Under TP this disables two shortcuts the
                sampled rows take: a ``do_argmax`` processor with the
                distributed argmax active keeps its logits TP-sharded for
                ``_argmax``, and the multicast all-gather returns a view of the
                group's shared comm buffer without an entry barrier (safe only
                because a whole forward separates consecutive sampled-row
                gathers). With it set the TP gather is the NCCL collective
                into a private tensor. ``False`` is the sampled-row route.
        """
        logits, lm_head_tp_row_counts, local_dp_rows = self._compute_logits(
            hidden_states,
            lm_head,
            logits_metadata,
            embedding_bias=embedding_bias,
            plan=plan,
        )
        return self._finish_logits(
            logits,
            lm_head,
            plan,
            lm_head_tp_row_counts,
            local_dp_rows=local_dp_rows,
            require_full_vocab=require_full_vocab,
            is_decode=(
                logits_metadata is not None and logits_metadata.forward_mode.is_decode()
            ),
        )

    def _compute_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        logits_metadata: LogitsMetadata | None,
        *,
        embedding_bias: torch.Tensor | None,
        plan: LogitsLayoutPlan | None,
    ) -> tuple[torch.Tensor, list[int] | None, slice | None]:
        """Arrange the head's input rows and return raw logits with their row layout."""
        dp_sampling = plan is not None
        if dp_sampling and not self.dp_sampling_enabled:
            raise RuntimeError(
                "DP logits layout plan was provided but LogitsProcessor was not "
                "configured with dp_sampling"
            )

        if dp_sampling and self.dp_sampling_replicated_head:
            if self._logits_layout_executor is None:
                raise RuntimeError(
                    "dp_sampling logits layout executor is not configured"
                )
            hidden_states = self._logits_layout_executor.slice_hidden_states(
                hidden_states, plan
            )

        counts: list[int] | None = None
        local_dp_rows: slice | None = None
        if self.dp_lm_head_tp and not dp_sampling:
            if self._row_replicas == self.tp_size:
                # The head stays within one attention TP group. Every peer
                # already owns the same hidden rows; no input exchange is needed.
                local_dp_rows = slice(0, hidden_states.shape[0])
            else:
                if logits_metadata is None:
                    raise RuntimeError(
                        "dp_lm_head_tp row-count exchange requires logits_metadata"
                    )
                counts = self._lm_head_tp_row_counts(hidden_states, logits_metadata)
                if self._row_replicas == 1:
                    rows = counts[0]
                    projection = self._decode_projection
                    if (
                        projection is not None
                        and not self.do_argmax
                        and embedding_bias is None
                        and logits_metadata.forward_mode.is_decode()
                        and logits_metadata.all_decode_or_idle
                        and not logits_metadata.logits_rows_selected
                        and is_current_stream_capturing(hidden_states.device)
                        and 0 < rows <= projection.max_rows
                        and counts == [rows] * self.tp_size
                    ):
                        logits = projection.run(
                            _aligned_projection_operand(hidden_states),
                            _aligned_projection_operand(lm_head.weight),
                            tuple(counts),
                        )
                        return self._mask_logits(logits, 0), None, None
                    hidden_states = token_all_gather(
                        hidden_states, self.tp_group, counts
                    )
                else:
                    # Attention TP peers hold identical rows. Only one peer writes
                    # each DP slot, so the LM-head GEMM sees each token once.
                    replicas = self._row_replicas
                    for begin in range(0, self.tp_size, replicas):
                        if any(
                            n != counts[begin] for n in counts[begin : begin + replicas]
                        ):
                            raise ValueError(
                                "Attention TP peers must have identical "
                                "LM-head row counts"
                            )
                    dp_counts = counts[::replicas]
                    dp_rank = self.tp_rank // replicas
                    start = sum(dp_counts[:dp_rank])
                    local_dp_rows = slice(start, start + hidden_states.shape[0])
                    gathered = hidden_states.new_zeros(
                        (sum(dp_counts), hidden_states.shape[1])
                    )
                    if self.tp_rank % replicas == 0:
                        gathered[local_dp_rows].copy_(hidden_states)
                    hidden_states = (
                        all_reduce(gathered, self.tp_group)
                        if gathered.shape[0]
                        else gathered
                    )
        logits = self._project_logits(hidden_states, lm_head, embedding_bias)
        return logits, counts, local_dp_rows

    def _get_dp_greedy_output(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        logits_metadata: LogitsMetadata,
        *,
        plan: LogitsLayoutPlan | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select greedy token IDs and return this attention DP's output rows."""
        logits, lm_head_tp_row_counts, local_dp_rows = self._compute_logits(
            hidden_states,
            lm_head,
            logits_metadata,
            embedding_bias=None,
            plan=plan,
        )
        state = self._prepared_dist_argmax_state(logits.dtype)
        if (
            state is not None
            and not self.final_logit_softcapping
            and logits.shape[0] <= self._LOGITS_DIST_ARGMAX_MAX_TOKENS
        ):
            if self.logit_scale is not None:
                logits.mul_(self.logit_scale)
            next_token_ids = (
                self._argmax(logits)
                if logits.shape[0]
                else torch.empty(0, dtype=torch.int64, device=logits.device)
            )
            # Reduce the same rows on every peer before selecting this DP's
            # rows, including when the local DP is idle.
            if local_dp_rows is None:
                assert lm_head_tp_row_counts is not None
                start = sum(lm_head_tp_row_counts[: self.tp_rank])
                local_dp_rows = slice(
                    start, start + lm_head_tp_row_counts[self.tp_rank]
                )
            return logits[local_dp_rows], next_token_ids[local_dp_rows]

        logits = self._finish_logits(
            logits,
            lm_head,
            plan,
            lm_head_tp_row_counts,
            local_dp_rows=local_dp_rows,
            require_full_vocab=False,
            is_decode=False,
        )
        # A DP fallback has already gathered the full vocabulary. Never apply
        # the prepared distributed argmax to these DP-local, unrelated rows.
        return logits, sampling_argmax(logits)

    def _finish_logits(
        self,
        logits: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        plan: LogitsLayoutPlan | None,
        lm_head_tp_row_counts: list[int] | None,
        *,
        local_dp_rows: slice | None,
        require_full_vocab: bool,
        is_decode: bool,
    ) -> torch.Tensor:
        """Whole scaled, softcapped rows from this rank's raw head logits.

        The layout step of ``_get_logits`` after the GEMM: the vocab
        all-gather (or the DP / LM-head-TP transposes), the slice to the real
        vocabulary, the scale and the softcap. ``local_dp_rows`` preserves
        the owning DP slot selected before projection; plain TP has no slice.
        """
        dp_sampling = plan is not None
        # Each gathered shard stores independently padded base and added
        # vocabulary blocks. Reassemble them before slicing by global token ID.
        split_vocab = (
            self.dp_lm_head_tp
            and isinstance(lm_head, VocabParallelEmbedding)
            and lm_head.num_added_embeddings > 0
        )
        # With a softcap, the softcap kernel applies the scale after the
        # gathers below: they only move rows, so the result is the same.
        if self.logit_scale is not None and not self.final_logit_softcapping:
            logits.mul_(self.logit_scale)

        if local_dp_rows is not None:
            # Reassemble the vocabulary, then give both attention TP peers the
            # same DP slot. The slice is a view; no token rows are duplicated
            # in the GEMM or summed across vocabulary shards.
            if logits.shape[0]:
                logits = self._gather_vocab_logits(
                    logits, lm_head, require_full_vocab=require_full_vocab
                )
            else:
                logits = logits.new_empty((0, logits.shape[1] * self.tp_size))
            logits = logits[local_dp_rows]
        elif lm_head_tp_row_counts is not None:
            # [T_full, V / W] -> [T_own, V]: this rank's rows with every
            # rank's vocab shard, in rank order like the plain all-gather.
            keep_3d = (
                is_decode
                and self._allow_untransposed_decode_logits
                and not split_vocab
                and not require_full_vocab
                and not self.final_logit_softcapping
                and not self.do_argmax
                and logits.dtype in (torch.bfloat16, torch.float32)
                and self.tp_size > 1
                and logits.shape[0] > 0
            )
            if keep_3d:
                logits = all_to_all_transpose(
                    logits,
                    self.tp_group,
                    input_split_sizes=lm_head_tp_row_counts,
                    return_untransposed=True,
                )
                if logits.ndim == 3:
                    return logits
            else:
                logits = all_to_all_transpose(
                    logits,
                    self.tp_group,
                    input_split_sizes=lm_head_tp_row_counts,
                )
        elif dp_sampling and not self.dp_sampling_replicated_head:
            if self._logits_layout_executor is None:
                raise RuntimeError(
                    "dp_sampling logits layout executor is not configured"
                )
            logits = self._logits_layout_executor.swap_batch_vocab(logits, plan)

        elif not dp_sampling and self.tp_size > 1 and not self.skip_all_gather:
            if self.do_argmax and not require_full_vocab:
                if self._dist_argmax_state is self._LOGITS_DIST_ARGMAX_UNINITIALIZED:
                    raise RuntimeError(
                        "Distributed argmax must be prepared before forwarding"
                    )

                argmax_state = self._prepared_dist_argmax_state(logits.dtype)
                if (
                    argmax_state is not None
                    and not self.final_logit_softcapping
                    and logits.size(0) <= self._LOGITS_DIST_ARGMAX_MAX_TOKENS
                ):
                    return logits

            logits = self._gather_vocab_logits(
                logits, lm_head, require_full_vocab=require_full_vocab
            )

        if split_vocab:
            shards = logits.unflatten(
                1, (self.tp_size, lm_head.num_embeddings_per_partition)
            )
            base_width = lm_head.shard_indices.num_org_elements_padded
            base = shards[:, :, :base_width].flatten(1)[:, : lm_head.org_vocab_size]
            added = shards[:, :, base_width:].flatten(1)[
                :, : lm_head.num_added_embeddings
            ]
            logits = torch.cat((base, added), dim=1)
        logits = self._vocab_logits(logits[:, : self.config.vocab_size])

        if self.final_logit_softcapping:
            fused_softcap_generic(
                logits,
                self.final_logit_softcapping,
                1.0 if self.logit_scale is None else self.logit_scale,
            )

        return logits

    def _gather_vocab_logits(
        self,
        logits: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        *,
        require_full_vocab: bool,
    ) -> torch.Tensor:
        """Gather full-vocabulary logits, using a private buffer when required."""
        # The multicast kernel moves BF16 words, or two words per FP32 logit.
        # A private full-vocab result never uses the shared buffer either.
        words_per_logit = (
            {torch.bfloat16: 1, torch.float32: 2}.get(logits.dtype, 0)
            if not require_full_vocab
            else 0
        )
        state = self._all_gather_state if words_per_logit else None
        if state is self._LOGITS_AG_STATE_UNINITIALIZED:
            # create_state rendezvouses; leave it for an eager call.
            if is_current_stream_capturing(logits.device):
                state = None
            else:
                state = self._all_gather_state = self._init_all_gather_state(
                    lm_head, words_per_logit
                )

        words = logits.view(torch.bfloat16) if words_per_logit else None
        if (
            state is not None
            and logits.size(0) <= self._logits_ag_max_tokens
            and words.size(-1) * self.tp_size <= state.hidden_dim
        ):
            # DP target and draft share this buffer; retain its entry barrier.
            # The existing plain TP path has intervening synchronization.
            logits = all_gather_inner(
                state,
                words,
                tp_hidden_dim=words.size(-1) * self.tp_size,
                skip_entry_sync=not self.dp_lm_head_tp,
                safe=False,
            ).view(logits.dtype)
        elif (
            iris_kernels_supported(current_platform())
            and not require_full_vocab
            and (
                iris := get_global_backend().get_prepared_all_gather(
                    self.tp_group, logits.dtype
                )
            )
            is not None
            and iris.can_run(logits)
        ):
            logits = iris.run(logits)
        else:
            num_rows = logits.size(0)
            local_vocab_size = logits.size(1)
            gathered_logits = torch.empty(
                self.tp_size * num_rows,
                local_vocab_size,
                dtype=logits.dtype,
                device=logits.device,
            )
            all_gather_single(gathered_logits, logits, self.tp_group)
            # Copies whole shard rows, several times faster than a transpose copy.
            logits = torch.cat(
                gathered_logits.view(self.tp_size, num_rows, local_vocab_size).unbind(
                    0
                ),
                dim=1,
            )
        return logits

    def _vocab_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """The vocabulary columns as a tensor the caller owns. ``logits`` is a
        column slice, possibly a view of the group's shared gather buffer."""
        return logits.contiguous()

    def _argmax(self, logits: torch.Tensor) -> torch.Tensor:
        state = self._prepared_dist_argmax_state(logits.dtype)
        if (
            state is not None
            and not self.final_logit_softcapping
            and logits.size(0) <= self._LOGITS_DIST_ARGMAX_MAX_TOKENS
        ):
            if isinstance(state, VocabParallelArgmax):
                return state(logits)
            _, idx = distributed_argmax(state, logits)
            return idx
        else:
            return sampling_argmax(logits)


@triton.jit
def fused_softcap_kernel(
    full_logits_ptr,
    logit_scale,
    softcapping_value,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # Load values
    x = tl.load(full_logits_ptr + offsets, mask=mask).to(tl.float32)

    # Scale and round to the logits' dtype first, exactly as an in-place
    # multiply of the stored logits would.
    x = (x * logit_scale).to(full_logits_ptr.dtype.element_ty).to(tl.float32)

    # Perform operations in-place
    x = x / softcapping_value

    # Stable tanh form; the exp ratio overflows to inf/inf for large logits.
    x = 2 * tl.sigmoid(2 * x) - 1

    x = x * softcapping_value

    # Store result
    tl.store(full_logits_ptr + offsets, x, mask=mask)


def fused_softcap(full_logits, final_logit_softcapping, logit_scale):
    """Scale, then softcap ``full_logits`` in place.

    Args:
        full_logits: Logits to update in place.
        final_logit_softcapping: The softcap ``c`` in ``c * tanh(x / c)``.
        logit_scale: Multiplier applied to each logit (rounded to the logits'
            dtype) before the softcap; 1.0 for none.

    Returns:
        ``full_logits``.
    """
    n_elements = full_logits.numel()
    BLOCK_SIZE = 1024
    grid = ((n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE, 1, 1)

    fused_softcap_kernel[grid](
        full_logits_ptr=full_logits,
        logit_scale=logit_scale,
        softcapping_value=final_logit_softcapping,
        n_elements=n_elements,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return full_logits


def fused_softcap_generic(full_logits, final_logit_softcapping, logit_scale):
    return fused_softcap(full_logits, final_logit_softcapping, logit_scale)
