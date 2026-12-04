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


from typing import TYPE_CHECKING

import torch
from torch.nn.parameter import Parameter

from tokenspeed.runtime.distributed.comm_backend import CommBackend, get_global_backend
from tokenspeed.runtime.distributed.comm_backend.projection import (
    ProjectionSpec,
    ProjectionWorkspace,
)
from tokenspeed.runtime.distributed.comm_ops import (
    acquire_projection_output,
    all_gather,
    all_reduce,
    prepare_projection_collectives,
    projection_all_gather,
    projection_all_to_all,
    projection_reduce_scatter,
    try_fused_dp_column_linear,
    try_fused_dp_row_linear,
)
from tokenspeed.runtime.distributed.mapping import DenseLayerMapping
from tokenspeed.runtime.distributed.utils import divide, split_tensor_along_last_dim
from tokenspeed.runtime.execution.workspace import WorkspacePool
from tokenspeed.runtime.layers.dense import (
    Fp8LinearMethod,
    Mxfp4LinearMethod,
    Nvfp4LinearMethod,
    UnquantizedLinearMethod,
    W8A8Fp8LinearMethod,
)
from tokenspeed.runtime.layers.dense.w8a16_fp8_block import W8A16Fp8BlockLinearMethod
from tokenspeed.runtime.layers.parameter import (
    BaseWeightParameter,
    BlockQuantScaleParameter,
    PackedColumnParameter,
    PackedWeightParameter,
    PerTensorScaleParameter,
    RowParallelWeightParameter,
)
from tokenspeed.runtime.layers.quantization import (
    Fp8Config,
    Fp8WeightOnlyConfig,
    ModelOptMixedConfig,
    Mxfp4Config,
    Nvfp4Config,
    W8A8Fp8Config,
)
from tokenspeed.runtime.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from tokenspeed.runtime.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
    CompressedTensorsLinearMethod,
)
from tokenspeed.runtime.layers.quantization.utils import (
    should_exclude_quant_module,
    should_ignore_quant_layer,
)
from tokenspeed.runtime.utils import get_colorful_logger, set_weight_attrs

logger = get_colorful_logger(__name__)

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.context import ForwardContext

# These methods create parameters implementing the V2 sharded-loading protocol.
# Subclasses must preserve that contract; other methods retain the legacy loader.
WEIGHT_LOADER_V2_METHODS = (
    Fp8LinearMethod,
    CompressedTensorsLinearMethod,
    W8A16Fp8BlockLinearMethod,
)


def adjust_marlin_shard(param, shard_size, shard_offset):
    marlin_tile_size = getattr(param, "marlin_tile_size", None)
    if marlin_tile_size is None:
        return shard_size, shard_offset

    return shard_size * marlin_tile_size, shard_offset * marlin_tile_size


def adjust_bitsandbytes_4bit_shard(
    param: Parameter, qkv_offsets: dict[str, tuple[int, int]], loaded_shard_id: str
) -> tuple[int, int]:
    """Adjust the quantization offsets and sizes for BitsAndBytes sharding."""

    total, _ = qkv_offsets["total"]
    orig_offset, orig_size = qkv_offsets[loaded_shard_id]

    quantized_total = param.data.shape[0]
    quantized_offset = orig_offset * quantized_total // total
    quantized_size = orig_size * quantized_total // total

    return quantized_size, quantized_offset


def adjust_scalar_to_fused_array(param, loaded_weight, shard_id):
    """For fused modules (QKV and MLP) we have an array of length
    N that holds 1 scale for each "logical" matrix. So the param
    is an array of length N. The loaded_weight corresponds to
    one of the shards on disk. Here, we slice the param based on
    the shard_id for loading.
    """
    qkv_idxs = {"q": 0, "k": 1, "v": 2}

    if isinstance(shard_id, str):
        shard_id = qkv_idxs[shard_id]
    elif not isinstance(shard_id, int):
        raise ValueError(f"Unknown Shard Id {shard_id}")

    # AutoFP8 scales do not have a shape
    # compressed-tensors scales do have a shape
    if len(loaded_weight.shape) != 0:
        assert loaded_weight.shape[0] == 1
        loaded_weight = loaded_weight[0]

    return param[shard_id], loaded_weight


class LinearBase(torch.nn.Module):
    """Base linear layer.

    Args:
        input_size: input dimension of the linear layer.
        output_size: output dimension of the linear layer.
        bias: If true, add bias.
        skip_bias_add: If true, skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
        override_kernel_name: Optional kernel name passed down to the
            quant method's underlying ``tokenspeed_kernel.ops.gemm.mm`` dispatch
            (e.g. ``"cublaslt_mm_nvfp4"``). Lets the model force a
            specific kernel for a particular layer.
        interleave_linear_and_gate: If true, quantized post-load processing
            prepares a 64-row linear/gate interleaved weight view for
            fused GEMM+SwiGLU kernels.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        override_kernel_name: str | None = None,
        interleave_linear_and_gate: bool = False,
    ):
        super().__init__()

        # Keep input parameters
        self.input_size = input_size
        self.output_size = output_size
        self.skip_bias_add = skip_bias_add
        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
        self.params_dtype = params_dtype
        self.prefix = prefix
        self.override_kernel_name = override_kernel_name
        self.interleave_linear_and_gate = interleave_linear_and_gate

        self.quant_config = quant_config
        if quant_config is None or should_ignore_quant_layer(
            prefix=prefix, ignored_layers=quant_config.ignored_layers
        ):
            self.quant_method: QuantizeMethodBase | None = UnquantizedLinearMethod()
        elif isinstance(quant_config, Nvfp4Config):
            # For NVFP4, excluded layers use unquantized (bf16)
            if should_exclude_quant_module(prefix, quant_config.exclude_modules):
                self.quant_method = UnquantizedLinearMethod()
            else:
                self.quant_method = Nvfp4LinearMethod(quant_config)
        elif isinstance(quant_config, Mxfp4Config):
            fp8_route = quant_config.fp8_override_route(prefix)
            if fp8_route == "w8a8":
                self.quant_method = W8A8Fp8LinearMethod(quant_config.fp8_config)
            elif fp8_route == "block":
                # Block-FP8 module of an MXFP4 checkpoint: the block-FP8
                # linear path, unchanged.
                self.quant_method = Fp8LinearMethod(quant_config.fp8_block_config)
            elif fp8_route == "dequant":
                # Raw-consumed weight, dequantized to BF16 during load.
                self.quant_method = UnquantizedLinearMethod()
            elif quant_config.use_dynamic_mxfp4_activations:
                self.quant_method = Mxfp4LinearMethod(quant_config)
            else:
                # Existing MXFP4 support applies to MoE weights; dense weights
                # remain unquantized unless the checkpoint stores dense MXFP4.
                self.quant_method = UnquantizedLinearMethod()
        elif isinstance(quant_config, CompressedTensorsConfig):
            # get_quant_method resolves the scheme (setting layer.scheme),
            # honors the checkpoint's ignored layers, and refuses unsupported
            # combinations such as a quantized MLA kv_b_proj.
            self.quant_method = quant_config.get_quant_method(self, prefix)
        elif isinstance(quant_config, ModelOptMixedConfig):
            self.quant_method = quant_config.get_quant_method(self, prefix)
        elif isinstance(quant_config, Fp8WeightOnlyConfig):
            self.quant_method = quant_config.get_quant_method(self, prefix)
        else:
            if isinstance(quant_config, Fp8Config):
                if should_exclude_quant_module(prefix, quant_config.ignored_layers):
                    self.quant_method = UnquantizedLinearMethod()
                else:
                    self.quant_method = quant_config.get_quant_method(self, prefix)
            if isinstance(quant_config, W8A8Fp8Config):
                self.quant_method = W8A8Fp8LinearMethod(quant_config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ReplicatedLinear(LinearBase):
    """Replicated linear layer.

    Args:
        input_size: input dimension of the linear layer.
        output_size: output dimension of the linear layer.
        bias: If true, add bias.
        skip_bias_add: If true, skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
        prefix: The name of the layer in the state dict, including all parents
                        (e.g. model.layers.0.qkv_proj)
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__(
            input_size,
            output_size,
            skip_bias_add,
            params_dtype,
            quant_config,
            prefix=prefix,
        )

        # All the linear layer supports quant method.
        assert self.quant_method is not None
        self.quant_method.create_weights(
            layer=self,
            input_size_per_partition=self.input_size,
            output_partition_sizes=[self.output_size],
            input_size=self.input_size,
            output_size=self.output_size,
            params_dtype=self.params_dtype,
            weight_loader=self.weight_loader,
        )

        if bias:
            self.bias = Parameter(
                torch.empty(self.output_size, dtype=self.params_dtype)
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

    def weight_loader(
        self,
        param: Parameter,
        loaded_weight: torch.Tensor,
        shard_id=None,
        begin_size=None,
    ):
        # If the weight on disk does not have a shape, give it one
        # (such scales for AutoFp8).
        if len(loaded_weight.shape) == 0:
            loaded_weight = loaded_weight.reshape(1)

        if begin_size is not None:
            shard_size = loaded_weight.shape[0]
            param[begin_size : begin_size + shard_size].data.copy_(loaded_weight)
        elif shard_id is not None:
            shard_size = loaded_weight.shape[0]
            param[shard_id * shard_size : (shard_id + 1) * shard_size].data.copy_(
                loaded_weight
            )
        else:
            assert param.size() == loaded_weight.size()
            param.data.copy_(loaded_weight)

    def forward(
        self,
        x: torch.Tensor,
        block_scale=None,
        output_dtype=None,
        *,
        ctx: "ForwardContext | None" = None,
    ) -> torch.Tensor:
        # ctx keeps the DP Linear call interface; replicated GEMM needs no owner counts.
        bias = self.bias if not self.skip_bias_add else None
        assert self.quant_method is not None
        if block_scale is not None:
            # Note: block_scale is not None means flashinfer reduce-scatter fusion is used for fp8 block quant
            # in this case, the input_ is already quantized to a fp8 tensor
            output = self.quant_method.apply(self, x, bias, block_scale, output_dtype)
        else:
            output = self.quant_method.apply(self, x, bias)
        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias

    def forward_with_activation(
        self, input_: torch.Tensor, activation: torch.nn.Module
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply ``activation`` before this linear, fusing when prepared."""
        bias = self.bias if not self.skip_bias_add else None
        assert self.quant_method is not None
        apply_with_activation = getattr(
            self.quant_method, "apply_with_activation", None
        )
        output = (
            apply_with_activation(self, input_, activation, bias=bias)
            if apply_with_activation is not None
            else self.quant_method.apply(self, activation(input_), bias=bias)
        )
        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias

    def extra_repr(self) -> str:
        s = f"in_features={self.input_size}"
        s += f", output_features={self.output_size}"
        s += f", bias={self.bias is not None}"
        return s


class ColumnParallelLinear(LinearBase):
    """Linear layer with column parallelism.

    The linear layer is defined as Y = XA + b. A is parallelized along
    its second dimension as A = [A_1, ..., A_p].

    Args:
        input_size: first dimension of matrix A.
        output_size: second dimension of matrix A.
        bias: If true, add bias.
        gather_output: If true, call all-gather on output and make Y available
                       to all GPUs, otherwise, every GPU will have its output
                       which is Y_i = XA_i
        skip_bias_add: This was added to enable performance optimizations where
                       bias can be fused with other element-wise operations. we
                       skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
        output_sizes: list of output sizes packed into one output, like for QKV
                       the list would be size 3.
        prefix: The name of the layer in the state dict, including all parents
                        (e.g. model.layers.0.qkv_proj)
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        gather_output: bool = False,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        output_sizes: list[int] | None = None,
        prefix: str = "",
        tp_rank: int | None = None,
        tp_size: int | None = None,
        tp_group: tuple[int, ...] | None = None,
        use_presharded_weights: bool = False,
        override_kernel_name: str | None = None,
        interleave_linear_and_gate: bool = False,
    ):
        super().__init__(
            input_size,
            output_size,
            skip_bias_add,
            params_dtype,
            quant_config,
            prefix,
            override_kernel_name,
            interleave_linear_and_gate,
        )
        self.gather_output = gather_output
        self.use_presharded_weights = use_presharded_weights
        assert self.quant_method is not None

        if tp_rank is None:
            assert tp_size is None
            assert tp_group is None
            tp_rank, tp_size = 0, 1
        assert 0 <= tp_rank < tp_size
        assert tp_size == 1 or tp_group is not None
        self.tp_rank, self.tp_size, self.tp_group = tp_rank, tp_size, tp_group

        self.output_size_per_partition = divide(self.output_size, self.tp_size)
        if output_sizes is None:
            self.output_sizes = [self.output_size]
            self.output_partition_sizes = [self.output_size_per_partition]
        else:
            self.output_sizes = output_sizes
            # If QKV or MergedColumn, use output size of each partition.
            self.output_partition_sizes = [
                divide(output_size, self.tp_size) for output_size in self.output_sizes
            ]

        self.quant_method.create_weights(
            layer=self,
            input_size_per_partition=self.input_size,
            output_partition_sizes=self.output_partition_sizes,
            input_size=self.input_size,
            output_size=self.output_size,
            params_dtype=self.params_dtype,
            weight_loader=(
                self.weight_loader_v2
                if isinstance(self.quant_method, WEIGHT_LOADER_V2_METHODS)
                else self.weight_loader
            ),
        )
        if bias:
            self.bias = Parameter(
                torch.empty(self.output_size_per_partition, dtype=params_dtype)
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

    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor):
        output_dim = getattr(param, "output_dim", None)

        use_bitsandbytes_4bit = getattr(param, "use_bitsandbytes_4bit", False)

        param_data = param.data
        # bitsandbytes loads the weights of the specific portion
        # no need to narrow here
        if output_dim is not None and not use_bitsandbytes_4bit:
            shard_size = param_data.shape[output_dim]
            start_idx = self.tp_rank * shard_size
            if not self.use_presharded_weights:
                loaded_weight = loaded_weight.narrow(output_dim, start_idx, shard_size)

        # Special case for loading scales off disk, which often do not
        # have a shape (such as in the case of AutoFP8).
        if len(loaded_weight.shape) == 0:
            loaded_weight = loaded_weight.reshape(1)

        assert param_data.shape == loaded_weight.shape
        param_data.copy_(loaded_weight)

    def weight_loader_v2(self, param: Parameter, loaded_weight: torch.Tensor):
        # Special case for loading scales off disk, which often do not
        # have a shape (such as in the case of AutoFP8).
        if len(loaded_weight.shape) == 0:
            assert loaded_weight.numel() == 1
            loaded_weight = loaded_weight.reshape(1)

        from tokenspeed.runtime.layers.parameter import _ColumnParallelWeightParameter

        if isinstance(param, _ColumnParallelWeightParameter):
            param.load_column_parallel_weight(
                loaded_weight,
                tp_rank=self.tp_rank,
                use_presharded_weights=self.use_presharded_weights,
            )
        else:
            # Some DeepSeek V3 AWQ checkpoints still reach the generic column
            # loader path instead of the _ColumnParallelWeightParameter specialization.
            param.load_column_parallel_weight(loaded_weight)

    def forward(
        self,
        input_,
        block_scale=None,
        output_dtype=None,
        *,
        ctx: "ForwardContext | None" = None,
    ):
        # ctx keeps the DP Linear call interface; ordinary TP needs no owner counts.
        bias = self.bias if not self.skip_bias_add else None

        # Matrix multiply.
        assert self.quant_method is not None
        if block_scale is not None:
            # Note: block_scale is not None means flashinfer all-reduce fusion is used for fp8 block quant
            # in this case, the input_ is already quantized to a fp8 tensor
            output_parallel = self.quant_method.apply(
                self, input_, bias, block_scale, output_dtype
            )
        else:
            output_parallel = self.quant_method.apply(self, input_, bias)
        if self.gather_output and self.tp_size > 1:
            # All-gather across the partitions.
            output = all_gather(output_parallel, self.tp_group, dim=-1)
        else:
            output = output_parallel
        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias

    def extra_repr(self) -> str:
        s = f"in_features={self.input_size}"
        s += f", output_features={self.output_size_per_partition}"
        s += f", bias={self.bias is not None}"
        s += f", tp_size={self.tp_size}"
        s += f", gather_output={self.gather_output}"
        return s


class MergedColumnParallelLinear(ColumnParallelLinear):
    """Packed linear layers with column parallelism.

    Similar to ColumnParallelLinear, but the weight matrix is concatenated
    along the output dimension. When the weight matrix is loaded, the
    different partitions are sharded separately.

    Args:
        input_size: input dimension of the linear layer.
        output_sizes: list of output dimensions of the linear layer.
        bias: If true, add bias.
        gather_output: If true, call all-gather on output and make the output
                       available to all GPUs, otherwise, every GPU will have
                       its own output.
        skip_bias_add: This was added to enable performance optimizations where
                       bias can be fused with other element-wise operations. we
                       skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
        prefix: The name of the layer in the state dict, including all parents
                        (e.g. model.layers.0.qkv_proj)
    """

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = True,
        gather_output: bool = False,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        tp_rank: int | None = None,
        tp_size: int | None = None,
        tp_group: tuple[int, ...] | None = None,
        use_presharded_weights: bool = False,
        override_kernel_name: str | None = None,
        interleave_linear_and_gate: bool = False,
    ):
        super().__init__(
            input_size=input_size,
            output_size=sum(output_sizes),
            bias=bias,
            gather_output=gather_output,
            skip_bias_add=skip_bias_add,
            params_dtype=params_dtype,
            quant_config=quant_config,
            output_sizes=output_sizes,
            prefix=prefix,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            use_presharded_weights=use_presharded_weights,
            override_kernel_name=override_kernel_name,
            interleave_linear_and_gate=interleave_linear_and_gate,
        )

    def weight_loader(
        self,
        param: Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int | None = None,
    ):
        param_data = param.data
        output_dim = getattr(param, "output_dim", None)
        # Special case for AQLM codebooks.
        is_metadata = getattr(param, "is_metadata", False)
        # Special case for per-tensor scale to load scalar into fused array.
        needs_scalar_to_array = getattr(param, "needs_scalar_to_array", False)

        if loaded_shard_id is None:
            # Loaded weight is already fused on disk (qkv/mlp).
            if output_dim is None:
                if needs_scalar_to_array:
                    param_data, loaded_weight = adjust_scalar_to_fused_array(
                        param_data, loaded_weight, 0
                    )

                assert param_data.shape == loaded_weight.shape
                param_data.copy_(loaded_weight)
                return
            current_shard_offset = 0
            shard_offsets: list[tuple[int, int, int]] = []
            for i, output_size in enumerate(self.output_sizes):
                shard_offsets.append((i, current_shard_offset, output_size))
                current_shard_offset += output_size
            packed_dim = getattr(param, "packed_dim", None)
            for shard_id, shard_offset, shard_size in shard_offsets:
                # Special case for Quantization.
                # If quantized, we need to adjust the offset and size to account
                # for the packing.
                if packed_dim == output_dim:
                    shard_size = shard_size // param.pack_factor
                    shard_offset = shard_offset // param.pack_factor
                    # Special case for Marlin.
                    shard_size, shard_offset = adjust_marlin_shard(
                        param, shard_size, shard_offset
                    )

                loaded_weight_shard = loaded_weight.narrow(
                    output_dim, shard_offset, shard_size
                )
                self.weight_loader(param, loaded_weight_shard, shard_id)
            return

        assert loaded_shard_id < len(self.output_sizes)
        if output_dim is not None:
            shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
            shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
            # Special case for quantization.
            # If quantized, we need to adjust the offset and size to account
            # for the packing.
            packed_dim = getattr(param, "packed_dim", None)
            if packed_dim == output_dim:
                shard_size = shard_size // param.pack_factor
                shard_offset = shard_offset // param.pack_factor
                # Special case for Marlin.
                shard_size, shard_offset = adjust_marlin_shard(
                    param, shard_size, shard_offset
                )

            use_bitsandbytes_4bit = getattr(param, "use_bitsandbytes_4bit", False)
            if use_bitsandbytes_4bit:
                shard_size = loaded_weight.shape[output_dim]
                shard_offset = loaded_weight.shape[output_dim] * loaded_shard_id

            param_data = param_data.narrow(output_dim, shard_offset, shard_size)
            start_idx = self.tp_rank * shard_size
            # bitsandbytes loads the weights of the specific portion
            # no need to narrow here
            if not use_bitsandbytes_4bit and not self.use_presharded_weights:
                loaded_weight = loaded_weight.narrow(output_dim, start_idx, shard_size)
        # Special case for AQLM codebooks.
        elif is_metadata:
            # metadata indicates fixed size concatenated along dim 0
            shard_size = loaded_weight.shape[0]
            shard_offset = loaded_shard_id * shard_size
            param_data = param_data.narrow(0, shard_offset, shard_size)

        # Special case for per-tensor scales in fused case.
        elif needs_scalar_to_array:
            param_data, loaded_weight = adjust_scalar_to_fused_array(
                param_data, loaded_weight, loaded_shard_id
            )

        else:
            ignore_warning = getattr(param, "ignore_warning", False)
            if not ignore_warning:
                logger.warning(
                    "Loading a weight without `output_dim` attribute in "
                    "MergedColumnParallelLinear, assume the weight is "
                    "the same for all partitions."
                )

        assert param_data.shape == loaded_weight.shape
        param_data.copy_(loaded_weight)

    def _load_fused_module_from_checkpoint(
        self, param: BaseWeightParameter, loaded_weight: torch.Tensor
    ):
        """
        Handle special case for models where MLP layers are already
        fused on disk. In this case, we have no shard id. This function
        determmines the shard id by splitting these layers and then calls
        the weight loader using the shard id.

        An example of a model with these fused layers:
        https://huggingface.co/microsoft/Phi-3-mini-4k-instruct
        """

        current_shard_offset = 0
        shard_offsets: list[tuple[int, int, int]] = []
        for i, output_size in enumerate(self.output_sizes):
            shard_offsets.append((i, current_shard_offset, output_size))
            current_shard_offset += output_size

        for shard_id, shard_offset, shard_size in shard_offsets:
            # Special case for Quantization.
            # If quantized, we need to adjust the offset and size to account
            # for the packing.
            if (
                isinstance(param, (PackedColumnParameter, PackedWeightParameter))
                and param.packed_dim == param.output_dim
            ):
                shard_size, shard_offset = param.adjust_shard_indexes_for_packing(
                    shard_size=shard_size, shard_offset=shard_offset
                )
            # Special case for block-wise quantization scales.
            # The scale tensor is smaller than the weight tensor by a factor
            # of block_n, so we need to adjust offset and size accordingly.
            elif isinstance(param, BlockQuantScaleParameter):
                weight_block_size = self.quant_method.quant_config.weight_block_size
                block_n = weight_block_size[0]
                shard_offset = (shard_offset + block_n - 1) // block_n
                shard_size = (shard_size + block_n - 1) // block_n

            loaded_weight_shard = loaded_weight.narrow(
                param.output_dim, shard_offset, shard_size
            )
            self.weight_loader_v2(param, loaded_weight_shard, shard_id)

    def weight_loader_v2(
        self,
        param: BaseWeightParameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int | None = None,
    ):
        if loaded_shard_id is None:
            if isinstance(param, PerTensorScaleParameter):
                param.load_merged_column_weight(loaded_weight=loaded_weight, shard_id=0)
                return
            elif type(param) in (RowParallelWeightParameter, BaseWeightParameter):
                param.load_merged_column_weight(loaded_weight=loaded_weight)
                return
            self._load_fused_module_from_checkpoint(param, loaded_weight)
            return

        assert loaded_shard_id < len(self.output_sizes)

        if isinstance(param, BlockQuantScaleParameter):
            weight_block_size = self.quant_method.quant_config.weight_block_size
            block_n, _ = weight_block_size[0], weight_block_size[1]
            shard_offset = (
                (sum(self.output_sizes[:loaded_shard_id]) + block_n - 1) // block_n
            ) // self.tp_size
            shard_size = (
                (self.output_sizes[loaded_shard_id] + block_n - 1)
                // block_n
                // self.tp_size
            )
        else:
            shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
            shard_size = self.output_sizes[loaded_shard_id] // self.tp_size

        param.load_merged_column_weight(
            loaded_weight=loaded_weight,
            shard_id=loaded_shard_id,
            tp_rank=self.tp_rank,
            shard_offset=shard_offset,
            shard_size=shard_size,
            use_presharded_weights=self.use_presharded_weights,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return None


class QKVParallelLinear(ColumnParallelLinear):
    """Linear layers for the attention's QKV transformation.

    Linear layers for the linear transformation of the query, key, and value
    vectors in the attention layer. The weight matrix is concatenated along
    the output dimension. The layer is parallelized along the head dimension.
    When the number of key/value heads is smaller than the number of query
    heads (e.g., multi-query/grouped-query attention), the key/value head may
    be replicated while the query heads are partitioned.

    Args:
        hidden_size: input hidden state size of the transformer.
        head_size: size of each attention head.
        total_num_heads: total number of attention query heads.
        total_num_kv_heads: total number of attention key/value heads. If
                            None, assume total_num_kv_heads = total_num_heads.
        bias: If true, add bias.
        skip_bias_add: This was added to enable performance optimizations where
                       bias can be fused with other element-wise operations. we
                       skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
        prefix: The name of the layer in the state dict, including all parents
                        (e.g. model.layers.0.qkv_proj)
    """

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = True,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        tp_rank: int | None = None,
        tp_size: int | None = None,
        tp_group: tuple[int, ...] | None = None,
        load_presharded_attn: bool = False,
    ):
        self.hidden_size = hidden_size
        self.head_size = head_size
        self.total_num_heads = total_num_heads
        if total_num_kv_heads is None:
            total_num_kv_heads = total_num_heads
        self.total_num_kv_heads = total_num_kv_heads

        tp_size = 1 if tp_size is None else tp_size
        self.num_heads = divide(self.total_num_heads, tp_size)

        if tp_size >= self.total_num_kv_heads:
            self.num_kv_heads = 1
            self.num_kv_head_replicas = divide(tp_size, self.total_num_kv_heads)
        else:
            self.num_kv_heads = divide(self.total_num_kv_heads, tp_size)
            self.num_kv_head_replicas = 1
        input_size = self.hidden_size
        output_size = (
            (self.num_heads + 2 * self.num_kv_heads) * tp_size * self.head_size
        )
        output_sizes = [
            self.num_heads * self.head_size * tp_size,  # q_proj
            self.num_kv_heads * self.head_size * tp_size,  # k_proj
            self.num_kv_heads * self.head_size * tp_size,  # v_proj
        ]
        super().__init__(
            input_size=input_size,
            output_size=output_size,
            bias=bias,
            gather_output=False,
            skip_bias_add=skip_bias_add,
            params_dtype=params_dtype,
            quant_config=quant_config,
            output_sizes=output_sizes,
            prefix=prefix,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            use_presharded_weights=load_presharded_attn,
        )

    def _get_shard_offset_mapping(self, loaded_shard_id: str):
        shard_offset_mapping = {
            "q": 0,
            "k": self.num_heads * self.head_size,
            "v": (self.num_heads + self.num_kv_heads) * self.head_size,
            "total": (self.num_heads + 2 * self.num_kv_heads) * self.head_size,
        }
        return shard_offset_mapping.get(loaded_shard_id)

    def _get_shard_size_mapping(self, loaded_shard_id: str):
        shard_size_mapping = {
            "q": self.num_heads * self.head_size,
            "k": self.num_kv_heads * self.head_size,
            "v": self.num_kv_heads * self.head_size,
        }
        return shard_size_mapping.get(loaded_shard_id)

    def _load_fused_module_from_checkpoint(
        self, param: BaseWeightParameter, loaded_weight: torch.Tensor
    ):
        """
        Handle special case for models where QKV layers are already
        fused on disk. In this case, we have no shard id. This function
        determmines the shard id by splitting these layers and then calls
        the weight loader using the shard id.

        An example of a model with these fused layers:
        https://huggingface.co/microsoft/Phi-3-mini-4k-instruct
        """
        shard_offsets = [
            # (shard_id, shard_offset, shard_size)
            ("q", 0, self.total_num_heads * self.head_size),
            (
                "k",
                self.total_num_heads * self.head_size,
                self.total_num_kv_heads * self.head_size,
            ),
            (
                "v",
                (self.total_num_heads + self.total_num_kv_heads) * self.head_size,
                self.total_num_kv_heads * self.head_size,
            ),
        ]

        for shard_id, shard_offset, shard_size in shard_offsets:
            # Special case for Quantization.
            # If quantized, we need to adjust the offset and size to account
            # for the packing.
            if (
                isinstance(param, (PackedColumnParameter, PackedWeightParameter))
                and param.packed_dim == param.output_dim
            ):
                shard_size, shard_offset = param.adjust_shard_indexes_for_packing(
                    shard_size=shard_size, shard_offset=shard_offset
                )

            if not self.use_presharded_weights:
                loaded_weight_shard = loaded_weight.narrow(
                    param.output_dim, shard_offset, shard_size
                )
            self.weight_loader_v2(param, loaded_weight_shard, shard_id)

    def weight_loader_v2(
        self,
        param: BaseWeightParameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: str | None = None,
    ):
        if loaded_shard_id is None:  # special case for certain models
            if isinstance(param, PerTensorScaleParameter):
                param.load_qkv_weight(loaded_weight=loaded_weight, shard_id=0)
                return
            elif type(param) in (RowParallelWeightParameter, BaseWeightParameter):
                param.load_qkv_weight(loaded_weight=loaded_weight)
                return
            self._load_fused_module_from_checkpoint(param, loaded_weight)
            return

        assert loaded_shard_id in ["q", "k", "v"]

        shard_offset = self._get_shard_offset_mapping(loaded_shard_id)
        shard_size = self._get_shard_size_mapping(loaded_shard_id)

        if isinstance(param, BlockQuantScaleParameter):
            weight_block_size = self.quant_method.quant_config.weight_block_size
            block_n, _ = weight_block_size[0], weight_block_size[1]
            shard_offset = (shard_offset + block_n - 1) // block_n
            shard_size = (shard_size + block_n - 1) // block_n

        param.load_qkv_weight(
            loaded_weight=loaded_weight,
            num_heads=self.num_kv_head_replicas,
            shard_id=loaded_shard_id,
            shard_offset=shard_offset,
            shard_size=shard_size,
            tp_rank=self.tp_rank,
            use_presharded_weights=self.use_presharded_weights,
        )

    def weight_loader(
        self,
        param: Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: str | None = None,
    ):
        param_data = param.data
        output_dim = getattr(param, "output_dim", None)
        # Special case for AQLM codebooks.
        is_metadata = getattr(param, "is_metadata", False)

        # Special case for per-tensor scales in fused case.
        needs_scalar_to_array = getattr(param, "needs_scalar_to_array", False)

        if loaded_shard_id is None:
            # Loaded weight is already fused on disk (qkv/mlp).
            if output_dim is None:
                if needs_scalar_to_array:
                    param_data, loaded_weight = adjust_scalar_to_fused_array(
                        param_data, loaded_weight, 0
                    )

                assert param_data.shape == loaded_weight.shape
                param_data.copy_(loaded_weight)
                return
            shard_offsets = [
                # (shard_id, shard_offset, shard_size)
                ("q", 0, self.total_num_heads * self.head_size),
                (
                    "k",
                    self.total_num_heads * self.head_size,
                    self.total_num_kv_heads * self.head_size,
                ),
                (
                    "v",
                    (self.total_num_heads + self.total_num_kv_heads) * self.head_size,
                    self.total_num_kv_heads * self.head_size,
                ),
            ]
            use_bitsandbytes_4bit = getattr(param, "use_bitsandbytes_4bit", False)

            packed_dim = getattr(param, "packed_dim", None)
            for shard_id, shard_offset, shard_size in shard_offsets:
                # Special case for Quantized Weights.
                # If quantized, we need to adjust the offset and size to account
                # for the packing.
                if packed_dim == output_dim:
                    shard_size = shard_size // param.pack_factor
                    shard_offset = shard_offset // param.pack_factor

                    # Special case for Marlin.
                    shard_size, shard_offset = adjust_marlin_shard(
                        param, shard_size, shard_offset
                    )

                if use_bitsandbytes_4bit:
                    orig_qkv_offsets = {
                        "q": (0, self.total_num_heads * self.head_size),
                        "k": (
                            self.total_num_heads * self.head_size,
                            self.total_num_kv_heads * self.head_size,
                        ),
                        "v": (
                            (self.total_num_heads + self.total_num_kv_heads)
                            * self.head_size,
                            self.total_num_kv_heads * self.head_size,
                        ),
                        "total": (
                            (self.total_num_heads + 2 * self.total_num_kv_heads)
                            * self.head_size,
                            0,
                        ),
                    }

                    shard_size, shard_offset = adjust_bitsandbytes_4bit_shard(
                        param, orig_qkv_offsets, shard_id
                    )

                if not self.use_presharded_weights:
                    loaded_weight_shard = loaded_weight.narrow(
                        output_dim, shard_offset, shard_size
                    )
                self.weight_loader(param, loaded_weight_shard, shard_id)
            return

        assert loaded_shard_id in ["q", "k", "v"]

        # If output dim is defined, use the default loading process.
        if output_dim is not None:
            if loaded_shard_id == "q":
                shard_offset = 0
                shard_size = self.num_heads * self.head_size
            elif loaded_shard_id == "k":
                shard_offset = self.num_heads * self.head_size
                shard_size = self.num_kv_heads * self.head_size
            elif loaded_shard_id == "v":
                shard_offset = (self.num_heads + self.num_kv_heads) * self.head_size
                shard_size = self.num_kv_heads * self.head_size
            # Special case for Quantized Weights.
            # If quantized, we need to adjust the offset and size to account
            # for the packing.
            packed_dim = getattr(param, "packed_dim", None)
            if packed_dim == output_dim:
                shard_size = shard_size // param.pack_factor
                shard_offset = shard_offset // param.pack_factor

                # Special case for Marlin.
                shard_size, shard_offset = adjust_marlin_shard(
                    param, shard_size, shard_offset
                )

            use_bitsandbytes_4bit = getattr(param, "use_bitsandbytes_4bit", False)
            if use_bitsandbytes_4bit:
                orig_qkv_offsets = {
                    "q": (0, self.num_heads * self.head_size),
                    "k": (
                        self.num_heads * self.head_size,
                        self.num_kv_heads * self.head_size,
                    ),
                    "v": (
                        (self.num_heads + self.num_kv_heads) * self.head_size,
                        self.num_kv_heads * self.head_size,
                    ),
                    "total": (
                        (self.num_heads + 2 * self.num_kv_heads) * self.head_size,
                        0,
                    ),
                }
                shard_size, shard_offset = adjust_bitsandbytes_4bit_shard(
                    param, orig_qkv_offsets, loaded_shard_id
                )

            param_data = param_data.narrow(output_dim, shard_offset, shard_size)
            if loaded_shard_id == "q":
                shard_id = self.tp_rank
            else:
                shard_id = self.tp_rank // self.num_kv_head_replicas
            start_idx = shard_id * shard_size

            # bitsandbytes loads the weights of the specific portion
            # no need to narrow here
            if not use_bitsandbytes_4bit and not self.use_presharded_weights:
                loaded_weight = loaded_weight.narrow(output_dim, start_idx, shard_size)

        # Special case for for AQLM codebooks.
        elif is_metadata:
            # metadata indicates fixed size concatenated along dim 0
            shard_size = loaded_weight.shape[0]
            shard_index = ["q", "k", "v"].index(loaded_shard_id)
            param_data = param_data.narrow(0, shard_index * shard_size, shard_size)
        # Special case for per-tensor scales in fused case.
        elif needs_scalar_to_array:
            param_data, loaded_weight = adjust_scalar_to_fused_array(
                param_data, loaded_weight, loaded_shard_id
            )
        else:
            ignore_warning = getattr(param, "ignore_warning", False)
            if not ignore_warning:
                logger.warning(
                    "Loading a weight without `output_dim` attribute in "
                    "QKVParallelLinear, assume the weight is the same "
                    "for all partitions."
                )

        assert param_data.shape == loaded_weight.shape
        param_data.copy_(loaded_weight)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return None


class RowParallelLinear(LinearBase):
    """Linear layer with row parallelism.

    The linear layer is defined as Y = XA + b. A is parallelized along
    its first dimension and X along its second dimension as:
               -   -
              | A_1 |
              | .   |
          A = | .   |        X = [X_1, ..., X_p]
              | .   |
              | A_p |
               -   -
    Arguments:
        input_size: first dimension of matrix A.
        output_size: second dimension of matrix A.
        bias: If true, add bias. Note that bias is not parallelized.
        input_is_parallel: If true, we assume that the input is already
                           split across the GPUs and we do not split
                           again.
        skip_bias_add: This was added to enable performance optimization where
                       bias can be fused with other element-wise operations.
                       We skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.

    Attributes:
        supports_fp8_group128_input: Accepts prequantized E4M3 activations with
            per-128 FP32 scales and produces BF16 output.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        input_is_parallel: bool = True,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        reduce_results: bool = True,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        tp_rank: int | None = None,
        tp_size: int | None = None,
        tp_group: tuple[int, ...] | None = None,
        use_presharded_weights: bool = False,
        override_kernel_name: str | None = None,
        interleave_linear_and_gate: bool = False,
    ):
        super().__init__(
            input_size,
            output_size,
            skip_bias_add,
            params_dtype,
            quant_config,
            prefix,
            override_kernel_name,
            interleave_linear_and_gate,
        )

        self.input_is_parallel = input_is_parallel
        self.reduce_results = reduce_results
        assert self.quant_method is not None
        self.use_presharded_weights = use_presharded_weights

        if tp_rank is None:
            assert tp_size is None
            assert tp_group is None
            tp_rank, tp_size = 0, 1
        assert 0 <= tp_rank < tp_size
        assert tp_size == 1 or tp_group is not None
        self.tp_rank, self.tp_size, self.tp_group = tp_rank, tp_size, tp_group

        method = self.quant_method
        self.supports_fp8_group128_input = (
            self.params_dtype == torch.bfloat16
            and (self.input_is_parallel or self.tp_size == 1)
            and isinstance(method, Fp8LinearMethod)
            and method.block_quant
            and method.quant_config.weight_block_size[1] == 128
            and method.quant_config.weight_scale_dtype == torch.float32
        )

        self.input_size_per_partition = divide(input_size, self.tp_size)

        self.quant_method.create_weights(
            layer=self,
            input_size_per_partition=self.input_size_per_partition,
            output_partition_sizes=[self.output_size],
            input_size=self.input_size,
            output_size=self.output_size,
            params_dtype=self.params_dtype,
            weight_loader=(
                self.weight_loader_v2
                if isinstance(self.quant_method, WEIGHT_LOADER_V2_METHODS)
                else self.weight_loader
            ),
        )

        if bias:
            self.bias = Parameter(torch.empty(self.output_size, dtype=params_dtype))
            set_weight_attrs(
                self.bias,
                {
                    "output_dim": 0,
                    "weight_loader": self.weight_loader,
                },
            )
        else:
            self.register_parameter("bias", None)

    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor):
        input_dim = getattr(param, "input_dim", None)
        use_bitsandbytes_4bit = getattr(param, "use_bitsandbytes_4bit", False)

        param_data = param.data
        # bitsandbytes loads the weights of the specific portion
        # no need to narrow here
        if (
            input_dim is not None
            and not use_bitsandbytes_4bit
            and not self.use_presharded_weights
        ):
            shard_size = param_data.shape[input_dim]
            start_idx = self.tp_rank * shard_size
            loaded_weight = loaded_weight.narrow(input_dim, start_idx, shard_size)

        # Special case for loading scales off disk, which often do not
        # have a shape (such as in the case of AutoFP8).
        if len(loaded_weight.shape) == 0:
            loaded_weight = loaded_weight.reshape(1)

        assert (
            param_data.shape == loaded_weight.shape
        ), f"{param_data.shape=} {loaded_weight.shape=}"
        param_data.copy_(loaded_weight)

    def weight_loader_v2(self, param: BaseWeightParameter, loaded_weight: torch.Tensor):

        # Special case for loading scales off disk, which often do not
        # have a shape (such as in the case of AutoFP8).
        if len(loaded_weight.shape) == 0:
            assert loaded_weight.numel() == 1
            loaded_weight = loaded_weight.reshape(1)

        if isinstance(param, RowParallelWeightParameter):
            # This `BaseWeightParameter` is defined in tokenspeed/runtime/layers/parameter.py,
            # It supports additional parameters like tp_rank and use_presharded_weights.
            param.load_row_parallel_weight(
                loaded_weight,
                tp_rank=self.tp_rank,
                use_presharded_weights=self.use_presharded_weights,
            )
        else:
            # Generic parameters do not support extra loading options.
            param.load_row_parallel_weight(loaded_weight)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return None

    def forward(
        self,
        input_,
        scale=None,
        *,
        ctx: "ForwardContext | None" = None,
        out: torch.Tensor | None = None,
    ):
        # ctx keeps the DP Linear call interface; ordinary TP needs no owner counts.
        if self.input_is_parallel:
            input_parallel = input_
        else:
            splitted_input = split_tensor_along_last_dim(
                input_, num_partitions=self.tp_size
            )
            input_parallel = splitted_input[self.tp_rank].contiguous()

        # Matrix multiply.
        assert self.quant_method is not None
        # Only fuse bias add into GEMM for rank 0 (this ensures that
        # bias will not get added more than once in TP>1 case)
        bias_ = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias

        if out is not None:
            output_parallel = self.quant_method.apply_into(
                self,
                input_parallel,
                bias_,
                scale,
                torch.bfloat16 if scale is not None else input_parallel.dtype,
                out,
            )
        elif scale is not None:
            output_parallel = self.quant_method.apply(
                self, input_parallel, bias_, scale, torch.bfloat16
            )
        else:
            output_parallel = self.quant_method.apply(self, input_parallel, bias=bias_)
        if self.reduce_results and self.tp_size > 1:
            output = all_reduce(output_parallel, self.tp_group)
        else:
            output = output_parallel

        output_bias = self.bias if self.skip_bias_add else None

        return output, output_bias

    def forward_with_activation(
        self, input_: torch.Tensor, activation: torch.nn.Module
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Apply ``activation`` before this linear, fusing when prepared."""
        if not self.input_is_parallel:
            return self.forward(activation(input_))
        input_parallel = input_

        assert self.quant_method is not None
        bias_ = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
        apply_with_activation = getattr(
            self.quant_method, "apply_with_activation", None
        )
        output_parallel = (
            apply_with_activation(self, input_parallel, activation, bias=bias_)
            if apply_with_activation is not None
            else self.quant_method.apply(self, activation(input_parallel), bias=bias_)
        )
        if self.reduce_results and self.tp_size > 1:
            output = all_reduce(output_parallel, self.tp_group)
        else:
            output = output_parallel
        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias

    def extra_repr(self) -> str:
        s = f"input_features={self.input_size_per_partition}"
        s += f", output_features={self.output_size}"
        s += f", bias={self.bias is not None}"
        s += f", tp_size={self.tp_size}"
        s += f", reduce_results={self.reduce_results}"
        return s


def _projection_rows(
    inputs: torch.Tensor,
    ctx: "ForwardContext",
    parallel: DenseLayerMapping,
    workspace: ProjectionWorkspace | None,
    input_scales: torch.Tensor | None,
) -> tuple[int, tuple[int, ...]]:
    """Read explicit physical owner counts, including graph padding, by global rank.

    Projection TP/DP sizes describe weight sharding, not attention row ownership;
    they cannot supply missing counts or imply replicated inputs.

    Returns:
        Maximum physical rows in the subgroup and owner counts in subgroup order.
    """
    if workspace is None:
        raise RuntimeError("DP linear communication must be prepared before forward")
    counts = (
        ctx.collective_global_num_tokens
        if ctx.collective_global_num_tokens is not None
        else ctx.global_num_tokens
    )
    if counts is None:
        raise ValueError(
            "DP linear requires explicit physical owner counts in "
            "ForwardContext.collective_global_num_tokens or global_num_tokens; "
            "counts cannot be inferred from the projection TP/DP mapping"
        )
    spec = workspace.spec
    if (
        len(counts) != parallel.world_size
        or any(count < 0 for count in counts)
        or inputs.ndim != 2
        or inputs.shape != (counts[parallel.rank], spec.input_size)
        or inputs.dtype
        != (torch.float8_e4m3fn if input_scales is not None else spec.dtype)
        or inputs.device != spec.device
    ):
        raise ValueError("DP linear requires matching physical per-rank token counts")
    if input_scales is not None and (
        spec.dtype != torch.bfloat16
        or input_scales.shape != (inputs.shape[0], spec.input_size // 128)
        or input_scales.dtype != torch.float32
        or input_scales.device != inputs.device
    ):
        raise ValueError("Prequantized DP linear requires FP32 per-128 input scales")
    owner_rows = tuple(counts[rank] for rank in parallel.tp_group)
    rows = max(owner_rows)
    if rows > spec.max_tokens:
        raise ValueError("DP linear exceeds its prepared per-rank row capacity")
    return rows, owner_rows


class DPColumnParallelLinear(ColumnParallelLinear):
    """Column-sharded weights with the replicated Linear's local-row contract.

    Inputs contain all channels of locally owned tokens; ctx supplies explicit
    physical per-rank row counts. Outputs preserve those tokens and their order.
    The parent owns weight creation, sharded loading and quantization. Stored
    output_size includes checkpoint padding; logical_output_size is returned.
    Forward composes AG -> GEMM -> inverse A2A through comm_ops, without knowing
    which communication kernel implements those operations. Bias is unsupported.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        padded_output_size: int,
        parallel: DenseLayerMapping,
        params_dtype: torch.dtype,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ):
        if parallel.tp_size <= 1 or not 0 < output_size <= padded_output_size:
            raise ValueError("DP column linear requires TP > 1 and valid output widths")
        super().__init__(
            input_size=input_size,
            output_size=padded_output_size,
            bias=False,
            gather_output=False,
            skip_bias_add=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            output_sizes=None,
            prefix=prefix,
            tp_rank=parallel.tp_rank,
            tp_size=parallel.tp_size,
            tp_group=parallel.tp_group,
            use_presharded_weights=False,
            override_kernel_name=None,
            interleave_linear_and_gate=False,
        )
        self.parallel = parallel
        self.logical_output_size = output_size
        self.projection_workspace: ProjectionWorkspace | None = None
        self.comm_backend: CommBackend | None = None

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        ctx: "ForwardContext",
    ) -> tuple[torch.Tensor, None]:
        output = self._forward_projection(inputs, ctx=ctx, borrow_output=False)
        return output, None

    def forward_intermediate(
        self, inputs: torch.Tensor, *, ctx: "ForwardContext"
    ) -> torch.Tensor:
        """Project local rows for consumption before the next same-stream call."""
        return self._forward_projection(inputs, ctx=ctx, borrow_output=True)

    def _forward_projection(
        self,
        inputs: torch.Tensor,
        *,
        ctx: "ForwardContext",
        borrow_output: bool,
    ) -> torch.Tensor:
        workspace = self.projection_workspace
        rows, owner_rows = _projection_rows(inputs, ctx, self.parallel, workspace, None)
        if rows == 0:
            return inputs.new_empty((0, self.logical_output_size))
        borrowed = None
        if borrow_output and workspace.fused_column is not None:
            borrowed = workspace.fused_column.borrow_column_output(owner_rows)
        output = (
            borrowed
            if borrowed is not None
            else inputs.new_empty((rows, self.output_size))
        )
        weight_scales = (
            self.weight_scale_inv
            if isinstance(self.quant_method, Fp8LinearMethod)
            and self.quant_method.block_quant
            and tuple(self.quant_method.quant_config.weight_block_size) == (128, 128)
            else None
        )
        if try_fused_dp_column_linear(
            inputs,
            self.weight,
            weight_scales,
            owner_rows,
            output,
            workspace,
            self.comm_backend,
        ):
            return output[: inputs.shape[0], : self.logical_output_size]
        if borrowed is not None:
            output = inputs.new_empty((rows, self.output_size))
        values, _ = projection_all_gather(
            inputs, rows, False, workspace, self.comm_backend
        )
        local, _ = super().forward(values, block_scale=None, output_dtype=None)
        output, _ = projection_all_to_all(
            local,
            rows,
            True,
            False,
            output,
            workspace,
            self.comm_backend,
        )
        return output[: inputs.shape[0], : self.logical_output_size]


class DPRowParallelLinear(RowParallelLinear):
    """Row-sharded weights with complete outputs for the original local tokens.

    Inputs contain all channels of locally owned tokens; ctx supplies explicit
    physical per-rank row counts. Outputs preserve those tokens and their order.
    A2A -> GEMM -> RS lives here; backends own padding and communication scratch.
    Parent reduction is disabled to avoid reducing GEMM partials twice. All
    subgroup ranks participate, including empty local owners. Bias is unsupported.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        parallel: DenseLayerMapping,
        params_dtype: torch.dtype,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ):
        if parallel.tp_size <= 1 or input_size % parallel.tp_size:
            raise ValueError("DP row linear requires TP > 1 dividing input channels")
        super().__init__(
            input_size=input_size,
            output_size=output_size,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=False,
            params_dtype=params_dtype,
            reduce_results=False,
            quant_config=quant_config,
            prefix=prefix,
            tp_rank=parallel.tp_rank,
            tp_size=parallel.tp_size,
            tp_group=parallel.tp_group,
            use_presharded_weights=False,
            override_kernel_name=None,
            interleave_linear_and_gate=False,
        )
        self.supports_fp8_group128_input = (
            self.supports_fp8_group128_input
            and self.input_size_per_partition % 128 == 0
        )
        self.parallel = parallel
        self.projection_workspace: ProjectionWorkspace | None = None
        self.comm_backend: CommBackend | None = None

    def forward(
        self,
        inputs: torch.Tensor,
        scale: torch.Tensor | None = None,
        *,
        ctx: "ForwardContext",
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None]:
        """Project locally owned rows, optionally into a caller-owned out tensor.

        scale supplies FP32 per-128 scales for prequantized E4M3 inputs, which
        produce BF16 outputs. Omit scale for unquantized activation rows.
        """
        if scale is not None and not self.supports_fp8_group128_input:
            raise ValueError("This DP row linear does not support prequantized inputs")
        rows, owner_rows = _projection_rows(
            inputs, ctx, self.parallel, self.projection_workspace, scale
        )
        output_dtype = self.projection_workspace.spec.dtype
        if out is not None and (
            out.shape != (inputs.shape[0], self.output_size)
            or out.dtype != output_dtype
            or out.device != inputs.device
            or not out.is_contiguous()
        ):
            raise ValueError("DP row linear requires a matching contiguous output")
        if rows == 0:
            return (
                out
                if out is not None
                else inputs.new_empty((0, self.output_size), dtype=output_dtype)
            ), None
        weight_scales = (
            self.weight_scale_inv
            if isinstance(self.quant_method, Fp8LinearMethod)
            and self.quant_method.block_quant
            and tuple(self.quant_method.quant_config.weight_block_size) == (128, 128)
            else None
        )
        fused_output = (
            out
            if out is not None
            else inputs.new_empty(
                (inputs.shape[0], self.output_size), dtype=output_dtype
            )
        )
        if try_fused_dp_row_linear(
            inputs,
            scale,
            self.weight,
            weight_scales,
            owner_rows,
            fused_output,
            self.projection_workspace,
            self.comm_backend,
        ):
            return fused_output, None
        values, scales = projection_all_to_all(
            inputs,
            rows,
            False,
            False,
            None,
            self.projection_workspace,
            self.comm_backend,
            input_scales=scale,
        )
        destination = acquire_projection_output(
            rows, self.projection_workspace, self.comm_backend
        )
        partial, _ = super().forward(values, scale=scales, out=destination)
        output = projection_reduce_scatter(
            partial, rows, self.projection_workspace, self.comm_backend
        )
        output = output[: inputs.shape[0]]
        if out is not None:
            out.copy_(output)
            output = out
        return output, None


def prepare_dp_linear_communication(
    model: torch.nn.Module,
    max_tokens: int,
    model_activation_dtype: torch.dtype,
    backend: CommBackend | None,
) -> bool:
    """Bind model-owned communication before cache profiling.

    Models only select DP Linear modules. This generic preparation discovers the
    modules, binds their backend and creates their groups. Sequential projections
    share one fixed scratch pool per device; matching specs also share native
    resources. Concurrent models or streams need separate preparations.
    Repeated preparation with the same backend and capacity preserves captured
    pointers; replacing/growing an allocation requires destroying its graphs.
    """
    linears = [
        module
        for module in model.modules()
        if isinstance(module, (DPColumnParallelLinear, DPRowParallelLinear))
    ]
    if not linears:
        return False
    if backend is None:
        backend = get_global_backend()
    prepared = {
        module.projection_workspace.spec: module.projection_workspace
        for module in linears
        if module.projection_workspace is not None
    }
    specs = [
        ProjectionSpec(
            group=module.tp_group,
            kind="column" if isinstance(module, DPColumnParallelLinear) else "row",
            input_size=module.input_size,
            output_size=module.output_size,
            max_tokens=max_tokens,
            dtype=model_activation_dtype,
            weight_dtype=module.weight.dtype,
            device=module.weight.device,
        )
        for module in linears
    ]
    pools = {}
    for module, spec in zip(linears, specs):
        if module.projection_workspace is not None and (
            module.projection_workspace.spec != spec
            or module.projection_workspace.backend is not backend
            or module.projection_workspace.closed
        ):
            raise RuntimeError("Cannot replace prepared DP linear communication")
        if module.projection_workspace is not None:
            pools[spec.device] = module.projection_workspace.scratch_pool
    # Size private pools before any workspace holds views. Reusing a prepared
    # pool keeps it frozen, so a larger request cannot invalidate graph pointers.
    for spec in specs:
        if spec.device not in pools:
            pools[spec.device] = WorkspacePool(spec.device, initial_nbytes=0)
        pools[spec.device].allocate(*spec.scratch_specs)
    for pool in pools.values():
        if not pool.frozen:
            pool.freeze()
    for module, spec in zip(linears, specs):
        if spec not in prepared:
            prepared[spec] = prepare_projection_collectives(
                spec, backend, scratch_pool=pools[spec.device]
            )
        module.projection_workspace = prepared[spec]
        module.comm_backend = backend
    return True


def release_dp_linear_communication(model: torch.nn.Module) -> None:
    """Release a model's DP projection workspaces and allow preparation again.

    All subgroup ranks must call with the same module order, after forwards
    finish and their CUDA graphs are destroyed, before process groups close.
    Shared workspaces close once, in first-use module order. This releases only
    DP Linear resources, not other communication owned by the model. Repeated
    release is harmless; callers must also drop borrowed intermediate views.
    """
    linears = [
        module
        for module in model.modules()
        if isinstance(module, (DPColumnParallelLinear, DPRowParallelLinear))
    ]
    workspaces = dict.fromkeys(
        module.projection_workspace
        for module in linears
        if module.projection_workspace is not None
    )
    for workspace in workspaces:
        workspace.close()
    for module in linears:
        module.projection_workspace = None
        module.comm_backend = None
