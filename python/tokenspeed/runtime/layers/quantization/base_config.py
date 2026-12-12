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

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import torch
from torch import nn


class QuantizeMethodBase(ABC):
    """Base class for different quantized methods."""

    @abstractmethod
    def create_weights(
        self, layer: torch.nn.Module, *weight_args, **extra_weight_attrs
    ):
        """Create weights for a layer.

        The weights will be set as attributes of the layer."""
        raise NotImplementedError

    @abstractmethod
    def apply(self, layer: torch.nn.Module, *args, **kwargs) -> torch.Tensor:
        """Apply the weights in layer to the input tensor.

        Expects create_weights to have been called before on the layer."""
        raise NotImplementedError

    def static_fp8_input_scale(self, layer: nn.Module) -> torch.Tensor | None:
        """The per-tensor FP8 scale ``apply`` quantizes its input with, which a producer may apply instead."""
        return None

    def nvfp4_global_scale(self, layer: nn.Module) -> torch.Tensor | None:
        """The global scale ``apply`` hands ``fp4_quantize`` for its input, which a producer may apply instead."""
        return None

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        """Process the weight after loading.

        This can be used for example, to transpose weights for computation.
        """
        return


class QuantizationConfig(ABC):
    """Base class for quantization configs."""

    # Separate from the model opt-in: complete updates must regenerate all
    # encoded operands/scales in place after their storage has been discarded.
    supports_weight_discard: ClassVar[bool] = False

    def __init__(
        self,
        ignored_layers: list[str] | None = None,
        exclude_modules: list[str] | None = None,
    ) -> None:
        self.ignored_layers = ignored_layers or []
        self.exclude_modules = exclude_modules or []

    @abstractmethod
    def get_name(self) -> str:
        """Name of the quantization method."""
        raise NotImplementedError

    def moe_weight_dtype(self, prefix: str = "") -> str:
        """Logical MoE weight dtype fed to ``moe_plan`` as the ``weight_dtype`` trait.

        Must name a concrete dtype the kernels register against (``fp8``,
        ``nvfp4``, ``mxfp4``), not the quant method. Configs whose name already
        is the dtype need no override; container formats (compressed-tensors)
        resolve it from the parsed scheme. Mixed-precision configs resolve it
        per layer from ``prefix`` (the MoE experts module); single-algorithm
        configs ignore the argument.
        """
        return self.get_name()

    def quantizes_any(self, prefix: str) -> bool:
        """Whether the checkpoint quantizes some module under ``prefix``.

        A single-algorithm config covers every module it does not exclude;
        mixed-precision configs answer from their per-module entries.
        """
        return True

    def stores_fp8_embedding(self, prefix: str) -> bool:
        """Whether the checkpoint stores the embedding table at ``prefix`` in FP8.

        Such a table ships FP8 rows plus a per-tensor ``weight_scale``.
        Linear layers are covered by ``get_quant_method``; this answers for
        embedding tables that some exports quantize as well.
        """
        return False

    def get_moe_quant_config(self, prefix: str) -> "QuantizationConfig":
        """Return the concrete quantization config for a routed MoE layer."""
        return self

    def apply_checkpoint_name_replacements(
        self, replacements: tuple[tuple[str, str], ...]
    ) -> None:
        """Rewrite checkpoint module names in this config to runtime naming.

        Called by the model loader with the model's ordered (old, new)
        substring table. Only configs keyed by checkpoint module names
        (mixed precision) need to override; the default is a no-op.
        """

        return

    @abstractmethod
    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        """List of supported activation dtypes."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def get_min_capability(cls) -> int:
        """Minimum GPU capability to support the quantization method.

        E.g., 90 for Hopper, 100 for Blackwell.
        This requirement is due to the custom CUDA kernels used by the
        quantization method.
        """
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_config_filenames() -> list[str]:
        """List of filenames to search for in the model directory."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def from_config(cls, config: dict[str, Any]) -> "QuantizationConfig":
        """Create a config class from the model's quantization config."""
        raise NotImplementedError

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant) -> str | None:
        """
        Detects if this quantization method can support a given checkpoint
        format by overriding the user specified quantization method --
        this method should only be overwritten by subclasses in exceptional
        circumstances
        """
        return None

    @staticmethod
    def get_from_keys(config: dict[str, Any], keys: list[str]) -> Any:
        """Get a value from the model's quantization config."""
        for key in keys:
            if key in config:
                return config[key]
        raise ValueError(
            f"Cannot find any of {keys} in the model's " "quantization config."
        )

    @staticmethod
    def get_from_keys_or(config: dict[str, Any], keys: list[str], default: Any) -> Any:
        """Get a optional value from the model's quantization config."""
        try:
            return QuantizationConfig.get_from_keys(config, keys)
        except ValueError:
            return default

    @abstractmethod
    def get_scaled_act_names(self) -> list[str]:
        """Returns the activation function names that should be post-scaled.

        For now, this is only used by AWQ.
        """
        raise NotImplementedError


class LinearMethodBase(QuantizeMethodBase):
    """Base class for different (maybe quantized) linear methods."""

    @abstractmethod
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
        """Create weights for a linear layer.
           The weights will be set as attributes of the layer.

        Args:
            layer: The layer that is using the LinearMethodBase factory.
            input_size_per_partition: Size of the weight input dim on rank X.
            output_partition_sizes: Sizes of the output dim of each logical
                weight on rank X. E.g., output_partition_sizes for QKVLinear
                is a list contains the width of Wq, Wk, Wv on rank X.
            input_size: Size of the input dim of the weight across all ranks.
            output_size: Size of the output dim of the weight across all ranks.
            params_dtype: Datatype of the parameters.
        """
        raise NotImplementedError

    @abstractmethod
    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the weights in layer to the input tensor.
        Expects create_weights to have been called before on the layer."""
        raise NotImplementedError

    def apply_with_activation(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        activation: nn.Module,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply an activation followed by the linear operation.

        Quantized methods may override this semantic boundary when their
        prepared kernel supports fused activation and input quantization.
        """
        return self.apply(layer, activation(x), bias)

    def apply_into(self, layer, x, bias, block_scale, output_dtype, out):
        """Apply into caller-owned storage; methods may override to avoid staging.

        Return the supplied tensor itself, not another view of its storage.
        This keeps ownership explicit and avoids redundant self-copies.
        """
        if block_scale is None:
            output = self.apply(layer, x, bias)
        else:
            output = self.apply(layer, x, bias, block_scale, output_dtype)
        if (
            out.shape != output.shape
            or out.dtype != output.dtype
            or out.device != output.device
        ):
            raise ValueError("Linear destination must match the computed output")
        out.copy_(output)
        return out


def method_has_implemented_embedding(method_class: type[QuantizeMethodBase]) -> bool:
    return "embedding" in method_class.__dict__
