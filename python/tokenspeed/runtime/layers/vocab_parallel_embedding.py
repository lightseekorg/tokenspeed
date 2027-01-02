# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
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


from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.gemm import mm as kernel_mm
from tokenspeed_kernel.ops.gemm import plan_dense_gemm
from torch.nn.parameter import Parameter, UninitializedParameter

from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.distributed.comm_ops import (
    acquire_all_reduce_outputs,
    all_reduce,
    can_acquire_all_reduce_outputs,
    token_all_gather_rows,
    token_reduce_scatter,
)
from tokenspeed.runtime.distributed.utils import divide
from tokenspeed.runtime.execution.query_shard import QueryShardPlan
from tokenspeed.runtime.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
    method_has_implemented_embedding,
)
from tokenspeed.runtime.utils import set_weight_attrs

DEFAULT_VOCAB_PADDING_SIZE = 64
_FLOAT8_DTYPES = tuple(
    dtype
    for name in (
        "float8_e4m3fn",
        "float8_e4m3fnuz",
        "float8_e5m2",
        "float8_e5m2fnuz",
    )
    if (dtype := getattr(torch, name, None)) is not None
)
# Weight dtypes the fused vocab-shard gather kernel is registered for.
_FUSED_GATHER_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


class UnquantizedEmbeddingMethod(QuantizeMethodBase):
    """Unquantized method for embeddings."""

    def __init__(self):
        from tokenspeed.runtime.utils.env import global_server_args_dict

        self.batch_invariant = global_server_args_dict["numerics"] in BITWISE_ENVELOPES
        self.kernel_plan = None

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        """Create weights for embedding layer."""
        weight = Parameter(
            torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)
        if self.batch_invariant:
            self.kernel_plan = plan_dense_gemm(
                mode="mm",
                input_size=input_size_per_partition,
                output_size=sum(output_partition_sizes),
                dtype=params_dtype,
                batch_size=None,
                batch_invariant=True,
            )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.batch_invariant:
            if self.kernel_plan is None:
                raise RuntimeError(
                    "Batch-invariant LM head requires a plan before execution"
                )
            return kernel_mm(x, layer.weight, bias=bias, plan=self.kernel_plan)
        return F.linear(x, layer.weight, bias)

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_, layer.weight)


def pad_vocab_size(vocab_size: int, pad_to: int = DEFAULT_VOCAB_PADDING_SIZE) -> int:
    """Pad the vocab size to the given value."""
    return ((vocab_size + pad_to - 1) // pad_to) * pad_to


def vocab_range_from_per_partition_vocab_size(
    per_partition_vocab_size: int, rank: int, offset: int = 0
) -> Sequence[int]:
    index_f = rank * per_partition_vocab_size
    index_l = index_f + per_partition_vocab_size
    return index_f + offset, index_l + offset


def vocab_range_from_global_vocab_size(
    global_vocab_size: int, rank: int, world_size: int, offset: int = 0
) -> Sequence[int]:
    per_partition_vocab_size = divide(global_vocab_size, world_size)
    return vocab_range_from_per_partition_vocab_size(
        per_partition_vocab_size, rank, offset=offset
    )


@dataclass
class VocabParallelEmbeddingShardIndices:
    """Indices for a shard of a vocab parallel embedding."""

    padded_org_vocab_start_index: int
    padded_org_vocab_end_index: int
    padded_added_vocab_start_index: int
    padded_added_vocab_end_index: int

    org_vocab_start_index: int
    org_vocab_end_index: int
    added_vocab_start_index: int
    added_vocab_end_index: int

    @property
    def num_org_elements(self) -> int:
        return self.org_vocab_end_index - self.org_vocab_start_index

    @property
    def num_added_elements(self) -> int:
        return self.added_vocab_end_index - self.added_vocab_start_index

    @property
    def num_org_elements_padded(self) -> int:
        return self.padded_org_vocab_end_index - self.padded_org_vocab_start_index

    @property
    def num_added_elements_padded(self) -> int:
        return self.padded_added_vocab_end_index - self.padded_added_vocab_start_index

    @property
    def num_org_vocab_padding(self) -> int:
        return self.num_org_elements_padded - self.num_org_elements

    @property
    def num_elements_padded(self) -> int:
        return self.num_org_elements_padded + self.num_added_elements_padded

    def __post_init__(self):
        # sanity checks
        assert self.padded_org_vocab_start_index <= self.padded_org_vocab_end_index
        assert self.padded_added_vocab_start_index <= self.padded_added_vocab_end_index

        assert self.org_vocab_start_index <= self.org_vocab_end_index
        assert self.added_vocab_start_index <= self.added_vocab_end_index

        assert self.org_vocab_start_index <= self.padded_org_vocab_start_index
        assert self.added_vocab_start_index <= self.padded_added_vocab_start_index
        assert self.org_vocab_end_index <= self.padded_org_vocab_end_index
        assert self.added_vocab_end_index <= self.padded_added_vocab_end_index

        assert self.num_org_elements <= self.num_org_elements_padded
        assert self.num_added_elements <= self.num_added_elements_padded


def get_masked_input_and_mask(
    input_: torch.Tensor,
    org_vocab_start_index: int,
    org_vocab_end_index: int,
    num_org_vocab_padding: int,
    added_vocab_start_index: int,
    added_vocab_end_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    org_vocab_mask = (input_ >= org_vocab_start_index) & (input_ < org_vocab_end_index)
    added_vocab_mask = (input_ >= added_vocab_start_index) & (
        input_ < added_vocab_end_index
    )
    added_offset = (
        added_vocab_start_index
        - (org_vocab_end_index - org_vocab_start_index)
        - num_org_vocab_padding
    )
    valid_offset = (org_vocab_start_index * org_vocab_mask) + (
        added_offset * added_vocab_mask
    )
    vocab_mask = org_vocab_mask | added_vocab_mask
    input_ = vocab_mask * (input_ - valid_offset)
    return input_, ~vocab_mask


class VocabParallelEmbedding(torch.nn.Module):
    """Embedding parallelized in the vocabulary dimension.

    The vocabulary size is padded so it is divisible by the number of model
    parallel GPUs.

    In order to support various loading methods, we ensure that LoRA-added
    embeddings are always at the end of TP-sharded tensors. In other words,
    we shard base embeddings and LoRA embeddings separately (both padded),
    and place them in the same tensor.
    In this example, we will have the original vocab size = 1010,
    added vocab size = 16 and padding to 64. Therefore, the total
    vocab size with padding will be 1088 (because we first pad 1010 to
    1024, add 16, and then pad to 1088).
    Therefore, the tensor format looks like the following:
    TP1, rank 0 (no sharding):
                            |< --------BASE-------- >|< -BASE PADDING-- >|< -----LORA------ >|< -LORA PADDING-- >|
    corresponding token_id: |  0  |  1  | ... | 1009 |  -1  | ... |  -1  | 1010 | ... | 1015 |  -1  | ... |  -1  |
                     index: |  0  |  1  | ... | 1009 | 1010 | ... | 1023 | 1024 | ... | 1039 | 1040 | ... | 1087 |

    TP2, rank 0:
                            |< --------------------BASE--------------------- >|< -----LORA------ >|< -LORA PADDING- >|
    corresponding token_id: |  0  |  1  |  2  | ... | 497  | 498 | ...  | 511 | 1000 | ... | 1015 |  -1  | ... |  -1 |
                     index: |  0  |  1  |  2  | ... | 497  | 498 | ...  | 511 | 512  | ... | 527  |  520 | ... | 543 |
    TP2, rank 1:
                            |< -----------BASE----------- >|< -BASE PADDING- >|< -----------LORA PADDING----------- >|
    corresponding token_id: | 512 | 513 | 514 | ... | 1009 | -1  | ...  | -1  |  -1  | ... |  -1  | -1  | ... |   -1 |
                     index: |  0  |  1  |  2  | ... | 497  | 498 | ...  | 511 | 512  | ... | 519  | 520 | ... |  543 |

    Args:
        num_embeddings: vocabulary size.
        embedding_dim: size of hidden state.
        params_dtype: type of the parameters.
        org_num_embeddings: original vocabulary size (without LoRA).
        padding_size: padding size for the vocabulary.
        quant_config: quant config for the layer
        prefix: full name of the layer in the state dict
    """  # noqa: E501

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        params_dtype: torch.dtype | None = None,
        org_num_embeddings: int | None = None,
        padding_size: int = DEFAULT_VOCAB_PADDING_SIZE,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        tp_rank: int | None = None,
        tp_size: int | None = None,
        tp_group: tuple[int, ...] | None = None,
        use_presharded_weights: bool = False,
    ):
        super().__init__()
        self.quant_config = quant_config

        if tp_rank is None:
            assert tp_size is None
            assert tp_group is None
            self.tp_rank, self.tp_size, self.tp_group = 0, 1, None
        else:
            assert tp_size is not None
            assert tp_group is not None
            self.tp_rank, self.tp_size, self.tp_group = tp_rank, tp_size, tp_group

        self.num_embeddings = num_embeddings
        self.padding_size = padding_size
        self.org_vocab_size = org_num_embeddings or num_embeddings
        num_added_embeddings = num_embeddings - self.org_vocab_size
        self.use_presharded_weights = use_presharded_weights
        if use_presharded_weights:
            assert (
                num_added_embeddings == 0
            ), "Lora is not supported with presharded weights."

        self.org_vocab_size_padded = pad_vocab_size(
            self.org_vocab_size, self.padding_size
        )
        self.num_embeddings_padded = pad_vocab_size(
            self.org_vocab_size_padded + num_added_embeddings, self.padding_size
        )
        assert self.org_vocab_size_padded <= self.num_embeddings_padded

        self.shard_indices = self._get_indices(
            self.num_embeddings_padded,
            self.org_vocab_size_padded,
            self.num_embeddings,
            self.org_vocab_size,
            self.tp_rank,
            self.tp_size,
        )
        self.embedding_dim = embedding_dim

        quant_method: QuantizeMethodBase = UnquantizedEmbeddingMethod()

        # If we are making an embedding layer, then our quantization linear
        # method must implement the embedding operation. If we are another
        # layer type like ParallelLMHead, this is not important.
        is_embedding_layer = type(self) is VocabParallelEmbedding

        if not is_embedding_layer and quant_config is not None:
            from tokenspeed.runtime.layers.dense import UnquantizedLinearMethod
            from tokenspeed.runtime.layers.quantization.modelopt_mixed import (
                ModelOptMixedConfig,
            )

            if isinstance(quant_config, ModelOptMixedConfig):
                method = quant_config.get_quant_method(self, prefix=prefix)
                if method is not None and not isinstance(
                    method, UnquantizedLinearMethod
                ):
                    quant_method = method

        quant_method_implements_embedding = method_has_implemented_embedding(
            type(quant_method)
        )
        if is_embedding_layer and not quant_method_implements_embedding:
            raise NotImplementedError(
                f"The class {type(quant_method).__name__} must implement "
                "the 'embedding' method, see UnquantizedEmbeddingMethod."
            )

        self.quant_method: QuantizeMethodBase = quant_method

        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
        # Divide the weight matrix along the vocaburaly dimension.
        self.num_added_embeddings = self.num_embeddings - self.org_vocab_size
        self.num_embeddings_per_partition = divide(
            self.num_embeddings_padded, self.tp_size
        )
        assert (
            self.shard_indices.num_elements_padded == self.num_embeddings_per_partition
        )
        self.num_org_embeddings_per_partition = (
            self.shard_indices.org_vocab_end_index
            - self.shard_indices.org_vocab_start_index
        )
        self.num_added_embeddings_per_partition = (
            self.shard_indices.added_vocab_end_index
            - self.shard_indices.added_vocab_start_index
        )

        self.interleave_linear_and_gate = False
        self.override_kernel_name = None
        self.quant_method.create_weights(
            self,
            self.embedding_dim,
            [self.num_embeddings_per_partition],
            self.embedding_dim,
            self.num_embeddings_padded,
            params_dtype=params_dtype,
            weight_loader=self.weight_loader,
        )

    @classmethod
    def _get_indices(
        cls,
        vocab_size_padded: int,
        org_vocab_size_padded: int,
        vocab_size: int,
        org_vocab_size: int,
        tp_rank: int,
        tp_size: int,
    ) -> VocabParallelEmbeddingShardIndices:
        """Get start and end indices for vocab parallel embedding, following the
        layout outlined in the class docstring, based on the given tp_rank and
        tp_size."""
        num_added_embeddings_padded = vocab_size_padded - org_vocab_size_padded
        padded_org_vocab_start_index, padded_org_vocab_end_index = (
            vocab_range_from_global_vocab_size(org_vocab_size_padded, tp_rank, tp_size)
        )
        padded_added_vocab_start_index, padded_added_vocab_end_index = (
            vocab_range_from_global_vocab_size(
                num_added_embeddings_padded, tp_rank, tp_size, offset=org_vocab_size
            )
        )
        # remove padding
        org_vocab_start_index = min(padded_org_vocab_start_index, org_vocab_size)
        org_vocab_end_index = min(padded_org_vocab_end_index, org_vocab_size)
        added_vocab_start_index = min(padded_added_vocab_start_index, vocab_size)
        added_vocab_end_index = min(padded_added_vocab_end_index, vocab_size)
        return VocabParallelEmbeddingShardIndices(
            padded_org_vocab_start_index,
            padded_org_vocab_end_index,
            padded_added_vocab_start_index,
            padded_added_vocab_end_index,
            org_vocab_start_index,
            org_vocab_end_index,
            added_vocab_start_index,
            added_vocab_end_index,
        )

    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor):
        output_dim = getattr(param, "output_dim", None)

        if isinstance(param, UninitializedParameter):
            shape = list(loaded_weight.shape)
            if output_dim is not None:
                shape[output_dim] = shape[output_dim] // self.tp_size
            param.materialize(tuple(shape), dtype=loaded_weight.dtype)

        # If parameter does not have output dim, then it should
        # be copied onto all gpus (e.g. g_idx for act_order gptq).
        if output_dim is None:
            # A per-tensor scale may be stored as a scalar (an FP8 LM head's).
            if (
                getattr(param, "needs_scalar_to_array", False)
                or loaded_weight.dim() == 0
            ):
                loaded_weight = loaded_weight.reshape(param.data.shape)
            assert param.data.shape == loaded_weight.shape
            param.data.copy_(loaded_weight)
            return

        # Shard indexes for loading the weight
        start_idx = self.shard_indices.org_vocab_start_index
        shard_size = self.shard_indices.org_vocab_end_index - start_idx

        assert loaded_weight.shape[output_dim] == (
            self.org_vocab_size // (self.tp_size if self.use_presharded_weights else 1)
        ), f"{self.org_vocab_size=} {self.use_presharded_weights=} {loaded_weight.shape[output_dim]=}"

        # Copy the data.
        if not self.use_presharded_weights:
            loaded_weight = loaded_weight.narrow(output_dim, start_idx, shard_size)
        param[: loaded_weight.shape[0]].data.copy_(loaded_weight)
        param[loaded_weight.shape[0] :].data.fill_(0)

    def alias_weight(self, weight: torch.Tensor) -> None:
        """Make another model's table (a draft sharing its target's) this
        module's weight.

        The table must have this module's partition: the lookup indexes its
        weight by shard-local ids, so a whole table under a vocab-sharded
        module (or a shard under a whole-vocab one) reads other tokens' rows.

        Args:
            weight: ``[num_embeddings_per_partition, embedding_dim]`` table.

        Raises:
            ValueError: The table's rows are another partition.
        """
        expected = (self.num_embeddings_per_partition, self.embedding_dim)
        if tuple(weight.shape) != expected:
            raise ValueError(
                f"cannot alias a {tuple(weight.shape)} embedding table into a "
                f"module holding {expected} rows of vocab shard "
                f"{self.tp_rank}/{self.tp_size}: the lookup would read other "
                "tokens' rows"
            )
        del self.weight
        self.weight = weight

    def replicated_dense_table(self) -> torch.Tensor | None:
        """Return the plain lookup table when embedding needs no dequantization or collective."""
        if (
            self.tp_size == 1
            and type(self.quant_method) is UnquantizedEmbeddingMethod
            and self.weight.dtype in _FUSED_GATHER_DTYPES
        ):
            return self.weight
        return None

    def _fused_shard_gather(self, input_: torch.Tensor) -> bool:
        """Whether the plain table lookup can run as one masked gather kernel.

        Quantized embedding methods and the FP8 PLE table keep the two-step
        mask-then-lookup path; their lookups are not a row gather of
        ``self.weight``.
        """
        return (
            input_.is_cuda
            and type(self.quant_method) is UnquantizedEmbeddingMethod
            # The gather kernel's dtypes (no FP8) and its unit-column-stride reads.
            and self.weight.dtype in _FUSED_GATHER_DTYPES
            and self.weight.stride(-1) == 1
            and self.weight.is_cuda
        )

    def forward(
        self,
        input_: torch.Tensor,
        reduce_results: bool = True,
        *,
        query_shard: QueryShardPlan | None = None,
    ) -> torch.Tensor:
        """Forward pass for the vocabulary parallel embedding.

        Args:
            input_: The input tensor.
            reduce_results: Whether to reduce the results across all the model parallel GPUs.
            query_shard: The forward's query shard when ``input_`` holds this
                rank's rows of a sharded extend (query context parallelism;
                ``ctx.query_shard``). ``None`` -- the default, every other
                caller -- means the ids are the same on every rank of the
                group. Under a shard every vocab shard must see every row's
                id, so the ids are all-gathered to the span, the partial
                lookup runs over the span and the sum is reduce-scattered
                back to the shard's rows (the gather and the reduce-scatter
                share the shard's gather order, so no permutation is
                needed): the same bytes as the replicated all-reduce, the
                rows this rank holds.

        Returns:
            The output tensor.

        """
        sharded = query_shard is not None and query_shard.size > 1
        if sharded and self.tp_size > 1:
            if not reduce_results:
                raise ValueError("a query-sharded embedding lookup reduces its rows")
            if input_.dim() != 1 or input_.shape[0] != query_shard.local_rows:
                raise ValueError(
                    f"query shard rank {query_shard.rank} embeds "
                    f"{query_shard.local_rows} rows, got {tuple(input_.shape)}"
                )
            if len(self.tp_group) != query_shard.size:
                raise ValueError(
                    f"the embedding's TP group of {len(self.tp_group)} ranks is not "
                    f"the query shard group of {query_shard.size}"
                )
            counts = list(query_shard.row_counts)
            ids = token_all_gather_rows(
                input_.reshape(-1, 1), self.tp_group, counts
            ).reshape(-1)
            return token_reduce_scatter(
                self._partial_lookup(ids), self.tp_group, counts
            )
        if self.tp_size > 1 and reduce_results:
            shape = (*input_.shape, self.embedding_dim)
            if self._fused_shard_gather(input_) and can_acquire_all_reduce_outputs(
                (shape,), self.weight, self.tp_group
            ):
                # The gather writes the partial into the reduction's producer
                # memory, which the reduction reads in place: no staging copy.
                (partial,) = acquire_all_reduce_outputs(
                    (shape,), self.weight, self.tp_group
                )
                self._partial_lookup(input_, out=partial)
                return all_reduce((partial,), self.tp_group)[0]
            return all_reduce(self._partial_lookup(input_), self.tp_group)
        return self._partial_lookup(input_)

    def tiles_vocab(self, vocab_size: int) -> bool:
        """Whether all TP shards equally tile ``vocab_size`` with no padding or added tokens."""
        return (
            self.num_added_embeddings == 0
            and self.org_vocab_size == vocab_size
            and self.num_embeddings_padded == vocab_size
        )

    def restore_vocab_order(
        self, logits: torch.Tensor, vocab_size: int | None = None
    ) -> torch.Tensor:
        """Restore global token-ID order from rank-major gathered split-vocab logits.

        Excludes both base and added padding regions and truncates to
        ``vocab_size`` (defaults to ``self.num_embeddings``) in one concat.
        """
        limit = (
            self.num_embeddings
            if vocab_size is None
            else min(vocab_size, self.num_embeddings)
        )
        shards = logits.unflatten(1, (self.tp_size, self.num_embeddings_per_partition))
        base_width = self.shard_indices.num_org_elements_padded
        added_width = self.shard_indices.num_added_elements_padded
        base_count = min(self.org_vocab_size, limit)
        added_count = max(0, limit - self.org_vocab_size)
        parts: list[torch.Tensor] = []
        for offset, width, count in (
            (0, base_width, base_count),
            (base_width, added_width, added_count),
        ):
            for rank in range(self.tp_size):
                take = min(width, count - rank * width)
                if take <= 0:
                    break
                parts.append(shards[:, rank, offset : offset + take])
        return (
            torch.cat(parts, dim=1) if parts else logits.new_empty((logits.shape[0], 0))
        )

    def _partial_lookup(
        self, input_: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """This rank's vocab shard's contribution to every row of ``input_``:
        the embedding of ids inside the shard, zero rows for the others. The
        sum over the TP group is the full embedding; a single rank's shard is
        the whole table. ``out`` (the fused gather's destination) is for the
        fused gather only."""
        if out is not None and not self._fused_shard_gather(input_):
            raise ValueError("only the fused shard gather writes into out")
        if self._fused_shard_gather(input_):
            # One gather resolves the shard mask, the local index and the
            # zeroing of other ranks' rows.
            from tokenspeed_kernel.ops.embedding import vocab_shard_embedding

            return vocab_shard_embedding(
                self.weight,
                input_.contiguous(),
                (
                    self.shard_indices.org_vocab_start_index,
                    self.shard_indices.org_vocab_end_index,
                ),
                self.shard_indices.num_org_vocab_padding,
                (
                    self.shard_indices.added_vocab_start_index,
                    self.shard_indices.added_vocab_end_index,
                ),
                out=out,
            )
        if self.tp_size == 1 and not self.num_added_embeddings:
            # No shard mask or base-padding gap here: clamp out-of-range ids
            # CUDA-graph capture warmup can feed.
            masked_input = input_.clamp(min=0, max=self.num_embeddings_padded - 1)
            return self.quant_method.embedding(self, masked_input)
        # Build the mask.
        masked_input, input_mask = get_masked_input_and_mask(
            input_,
            self.shard_indices.org_vocab_start_index,
            self.shard_indices.org_vocab_end_index,
            self.shard_indices.num_org_vocab_padding,
            self.shard_indices.added_vocab_start_index,
            self.shard_indices.added_vocab_end_index,
        )
        output_parallel = self.quant_method.embedding(self, masked_input)
        # Mask the output embedding.
        output_mask = input_mask.unsqueeze(-1)
        if output_parallel.dtype in _FLOAT8_DTYPES:
            # CUDA does not implement masked_fill_ for FP8. PLE keeps its
            # n-gram table in FP8 and dequantizes after this sharded
            # lookup, so preserve the FP8 payload while zeroing rows that
            # belong to another TP rank with the supported pointwise op.
            return torch.where(output_mask, 0.0, output_parallel)
        output_parallel.masked_fill_(output_mask, 0)
        return output_parallel

    def extra_repr(self) -> str:
        s = f"num_embeddings={self.num_embeddings_per_partition}"
        s += f", embedding_dim={self.embedding_dim}"
        s += f", org_vocab_size={self.org_vocab_size}"
        s += f", num_embeddings_padded={self.num_embeddings_padded}"
        s += f", tp_size={self.tp_size}"
        return s


class ParallelLMHead(VocabParallelEmbedding):
    """Parallelized LM head.

    Output logits weight matrices used in the Sampler. The weight and bias
    tensors are padded to make sure they are divisible by the number of
    model parallel GPUs.

    Args:
        num_embeddings: vocabulary size.
        embedding_dim: size of hidden state.
        bias: whether to use bias.
        params_dtype: type of the parameters.
        org_num_embeddings: original vocabulary size (without LoRA).
        padding_size: padding size for the vocabulary.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
        params_dtype: torch.dtype | None = None,
        org_num_embeddings: int | None = None,
        padding_size: int = DEFAULT_VOCAB_PADDING_SIZE,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        tp_rank: int | None = None,
        tp_size: int | None = None,
        tp_group: tuple[int, ...] | None = None,
        use_presharded_weights: bool = False,
    ):
        super().__init__(
            num_embeddings,
            embedding_dim,
            params_dtype,
            org_num_embeddings,
            padding_size,
            quant_config,
            prefix,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            use_presharded_weights=use_presharded_weights,
        )
        self.quant_config = quant_config
        # An E4M3 copy of the weight and its FP32 row scales, for a model
        # whose logits read it (DeepSeek V4.1 under the decode monokernel).
        self.fp8_weight: torch.Tensor | None = None
        self.fp8_scale: torch.Tensor | None = None
        if bias:
            self.bias = Parameter(
                torch.empty(self.num_embeddings_per_partition, dtype=params_dtype)
            )
            set_weight_attrs(
                self.bias,
                {
                    "output_dim": 0,
                    "weight_loader": self.weight_loader,
                },
            )
        else:
            self.register_parameter("bias", None)

    def forward(self, input_):
        del input_
        raise RuntimeError("LMHead's weights should be used in the sampler.")
