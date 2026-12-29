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

"""Composite BF16/MXFP8 linears with packed MXFP4 routed experts.

Modeled on :mod:`tokenspeed.runtime.layers.quantization.mxfp8_nvfp4`, this
module covers checkpoints whose routed experts are serialized packed MXFP4
(uint8 E2M1 codes + uint8 E8M0 scales per 32 elements) while dense linear
projections are either unquantized BF16 (NemoChonk-Flash) or 1x32 MXFP8
(NemoChonk-Nano, stored as BF16 ``weight`` + FP32 power-of-two
``qscale_weight`` and quantized at load time without per-tensor host syncs).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any, Literal

import torch

from tokenspeed.runtime.layers.quantization.base_config import (
    LinearMethodBase,
    QuantizationConfig,
)
from tokenspeed.runtime.layers.quantization.fp8 import Mxfp8Config
from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
from tokenspeed.runtime.layers.quantization.utils import should_exclude_quant_module

LinearQuantMode = Literal["mxfp8", "bf16"]
_VALID_LINEAR_QUANT_MODES = frozenset({"mxfp8", "bf16"})
_MXFP8_BLOCK_SIZE = [1, 32]
_MXFP8_VALUE_DTYPE = torch.float8_e4m3fn


class Mxfp8Mxfp4Config(Mxfp8Config):
    """Composite config: BF16 or 1x32 MXFP8 linears + packed MXFP4 routed experts.

    Inherits from :class:`Mxfp8Config` so ``LinearBase`` delegates linear-method
    selection to :meth:`get_quant_method`, while routed MoE layers delegate to
    :meth:`get_moe_quant_config` (which returns a serialized
    :class:`Mxfp4Config`).

    Args:
        linear_quant: Explicit linear precision mode (no default):
            ``"mxfp8"`` serves non-excluded dense projections as 1x32 UE8M0
            MXFP8 (NemoChonk-Nano); ``"bf16"`` keeps every dense projection
            unquantized BF16 (NemoChonk-Flash).
        ignored_layers: Checkpoint module names or ``re:`` patterns left
            unquantized (checked by ``LinearBase`` and ``MoELayer``).
        exclude_modules: ModelOpt-style glob patterns (e.g. ``"*lm_head"``,
            ``"*routed_expert_down_proj"``) left unquantized in BF16.
        weight_block_size: MXFP8 weight scale block shape (must be ``[1, 32]``).
        scale_fmt: MXFP8 scale encoding (default ``"ue8m0"``).
    """

    def __init__(
        self,
        *,
        linear_quant: LinearQuantMode,
        ignored_layers: list[str] | None = None,
        exclude_modules: list[str] | None = None,
        weight_block_size: list[int] | None = None,
        scale_fmt: str = "ue8m0",
    ) -> None:
        if linear_quant not in _VALID_LINEAR_QUANT_MODES:
            raise ValueError(
                f"linear_quant must be 'mxfp8' or 'bf16', got {linear_quant!r}"
            )
        block_size = (
            list(_MXFP8_BLOCK_SIZE)
            if weight_block_size is None
            else list(weight_block_size)
        )
        if block_size != _MXFP8_BLOCK_SIZE:
            raise ValueError(
                f"Mxfp8Mxfp4Config requires weight_block_size=[1, 32], got {block_size}"
            )
        super().__init__(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            ignored_layers=ignored_layers,
            weight_block_size=block_size,
            scale_fmt=scale_fmt,
        )
        self.linear_quant: LinearQuantMode = linear_quant
        self.exclude_modules = list(exclude_modules) if exclude_modules else []
        self.mxfp4_config = Mxfp4Config(
            is_checkpoint_mxfp4_serialized=True,
            quant_method="mxfp4",
        )

    @classmethod
    def get_name(cls) -> str:
        return "mxfp8_mxfp4"

    @classmethod
    def get_min_capability(cls) -> int:
        return 90

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Mxfp8Mxfp4Config:
        quant_method = str(config.get("quant_method", "")).lower()
        linear_quant = config.get("linear_quant")
        if linear_quant is None:
            if quant_method in (
                "bf16_mxfp4",
                "mistral_bf16_mxfp4_mxfp8_routed_experts",
            ):
                linear_quant = "bf16"
            else:
                linear_quant = "mxfp8"
        quant_section = config.get("quantization")
        if not isinstance(quant_section, Mapping):
            quant_section = {}
        ignored_layers = cls.get_from_keys_or(
            config, ["ignored_layers", "modules_to_not_convert"], None
        )
        exclude_modules = (
            config.get("exclude_modules")
            or quant_section.get("exclude_modules")
            or None
        )
        return cls(
            linear_quant=linear_quant,
            ignored_layers=ignored_layers,
            exclude_modules=exclude_modules,
            weight_block_size=config.get("weight_block_size")
            or list(_MXFP8_BLOCK_SIZE),
            scale_fmt=config.get("scale_fmt") or "ue8m0",
        )

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant) -> str | None:
        if not isinstance(hf_quant_cfg, dict):
            return None
        quant_method = str(hf_quant_cfg.get("quant_method", "")).lower()
        quant_section = hf_quant_cfg.get("quantization")
        packed_mxfp4 = isinstance(quant_section, Mapping) and bool(
            quant_section.get("packed_mxfp4_routed_experts", False)
        )
        if quant_method in (
            "mxfp8_mxfp4",
            "bf16_mxfp4",
            "mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts",
            "mistral_bf16_mxfp4_mxfp8_routed_experts",
        ) and user_quant in (None, "mxfp8", "mxfp4", cls.get_name()):
            return cls.get_name()
        if (
            quant_method == "mxfp8"
            and (hf_quant_cfg.get("moe_quant_algo") == "MXFP4" or packed_mxfp4)
            and user_quant in (None, "mxfp8", cls.get_name())
        ):
            return cls.get_name()
        return None

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> LinearMethodBase:
        if self.linear_quant == "bf16" or should_exclude_quant_module(
            prefix, self.exclude_modules
        ):
            from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod

            return UnquantizedLinearMethod()
        return super().get_quant_method(layer, prefix)

    def get_moe_quant_config(self, prefix: str) -> QuantizationConfig:
        del prefix
        return self.mxfp4_config

    def moe_weight_dtype(self, prefix: str = "") -> str:
        return self.mxfp4_config.moe_weight_dtype(prefix)


def _e8m0_power_of_two(e8m0: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
    """Decode E8M0 ``uint8`` exponents to their FP32 scale ``2**(e - 127)``.

    Byte 0 is ``2**-127`` (a subnormal), not zero, so an all-zero block stays
    finite. ``inverse`` returns the exact reciprocal ``2**(127 - e)``, which is
    finite for every byte below 255 and avoids dividing by a subnormal.
    Byte 255 is NaN in the OCP MX spec, so it fails the load (a ``ValueError``
    on CPU, an asynchronous device assert elsewhere) instead of decoding to an
    infinity.
    """
    not_nan = torch.all(e8m0 != 255)
    if e8m0.device.type == "cpu":
        if not bool(not_nan.item()):
            raise ValueError("MXFP8 E8M0 scale byte 255 is NaN")
    else:
        torch._assert_async(not_nan, "MXFP8 E8M0 scale byte 255 is NaN")
    biased = e8m0.to(torch.int32)
    if inverse:
        # 2**(127 - e) has biased exponent 254 - e; e = 254 gives 2**-127.
        biased = 254 - biased
    # Biased exponent 0 is the subnormal 2**-127 (mantissa MSB only).
    bits = torch.where(biased == 0, 1 << 22, biased << 23)
    return bits.view(torch.float32)


def mxfp8_scale_exponents(scale: torch.Tensor) -> torch.Tensor:
    """Convert positive power-of-two FP32 MXFP8 scales to E8M0 ``uint8`` exponents.

    Validates that every scale is a positive normal power of two with biased
    exponent in ``[1, 254]``. On CPU an invalid scale raises ``ValueError``. On
    accelerators (CUDA) the check is an asynchronous device-side assert, so
    loading tens of thousands of tensors incurs no per-tensor host sync; an
    invalid scale fails the load at the next synchronization instead of
    serving weights whose E8M0 scale disagrees with the quantized values.

    Args:
        scale: FP32 (or castable floating-point) scale tensor.

    Returns:
        ``uint8`` E8M0 biased exponent tensor with the same shape and device as
        ``scale``.
    """
    if scale.dtype == torch.uint8:
        return scale
    if not scale.is_floating_point():
        raise TypeError(
            f"MXFP8 scales must be floating-point or uint8 E8M0, got {scale.dtype}"
        )
    scale_f32 = scale.float().contiguous()
    bits = scale_f32.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    # Positive normal power-of-two IEEE-754 float32: sign=0, mantissa=0, and
    # biased exponent in [1, 254].
    pow2 = torch.all((bits & 0x807FFFFF) == 0)
    in_range = torch.all((exp >= 1) & (exp <= 254))
    if scale_f32.device.type == "cpu":
        if not bool(pow2.item()):
            raise ValueError("MXFP8 weight scales must be positive powers of 2")
        if not bool(in_range.item()):
            raise ValueError("MXFP8 scale exponent out of E8M0 range [1, 254]")
    else:
        torch._assert_async(
            pow2 & in_range,
            "MXFP8 weight scales must be positive normal powers of 2",
        )
    return exp.to(torch.uint8)


def quantize_weight_to_mxfp8(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D BF16/FP16 weight using its FP32 ``qscale_weight`` or E8M0 scale.

    Computes ``clamp(weight / scale, -448, 448).to(float8_e4m3fn)`` per block
    and encodes ``scale`` as E8M0 ``uint8`` exponents, without per-tensor host
    syncs on CUDA.

    Args:
        weight: 2D weight tensor shaped ``[N, K]``.
        scale: 2D block scale tensor shaped ``[m, n]`` dividing ``[N, K]``
            evenly (for 1x32 MXFP8, ``m = N`` and ``n = K // 32``), in FP32 or
            ``uint8`` E8M0.
        device: Optional target device for staging and quantization.

    Returns:
        ``(qweight, e8m0)`` where ``qweight`` is ``float8_e4m3fn`` ``[N, K]``
        and ``e8m0`` is ``uint8`` ``[m, n]``.
    """
    if weight.ndim != 2 or scale.ndim != 2:
        raise ValueError(
            "quantize_weight_to_mxfp8 requires 2D weight and scale, got "
            f"{tuple(weight.shape)} and {tuple(scale.shape)}"
        )
    m, n = scale.shape
    if weight.shape[0] % m != 0 or weight.shape[1] % n != 0:
        raise ValueError(
            f"Weight shape {tuple(weight.shape)} is not divisible by scale "
            f"shape {tuple(scale.shape)}"
        )
    if device is not None:
        if weight.device != device:
            weight = weight.to(device, non_blocking=True)
        if scale.device != device:
            scale = scale.to(device, non_blocking=True)
    elif scale.device != weight.device:
        scale = scale.to(weight.device, non_blocking=True)

    if scale.dtype == torch.uint8:
        e8m0 = scale
        inv_scale = _e8m0_power_of_two(e8m0, inverse=True)
    else:
        e8m0 = mxfp8_scale_exponents(scale)
        inv_scale = scale.float().reciprocal()

    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    scaled = (weight.view(m, bm, n, bn) * inv_scale.view(m, 1, n, 1)).reshape_as(weight)
    finfo = torch.finfo(_MXFP8_VALUE_DTYPE)
    qweight = scaled.clamp(finfo.min, finfo.max).to(_MXFP8_VALUE_DTYPE)
    return qweight, e8m0


def dequantize_mxfp8_weight_to_bf16(
    weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Dequantize an FP8 E4M3 weight + FP32 or E8M0 block/tensor scale to BF16."""
    if scale.device != weight.device:
        scale = scale.to(weight.device, non_blocking=True)
    if scale.dtype == torch.uint8:
        scale_f32 = _e8m0_power_of_two(scale)
    else:
        scale_f32 = scale.float()
    if scale_f32.ndim == 0 or scale_f32.numel() == 1:
        return (weight.float() * scale_f32).to(torch.bfloat16)
    m, n = scale_f32.shape
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    deq = weight.float().view(m, bm, n, bn) * scale_f32.view(m, 1, n, 1)
    return deq.reshape_as(weight).to(torch.bfloat16)


def collect_mxfp8_linear_prefixes(
    root: torch.nn.Module,
    *,
    packed_modules_mapping: Mapping[str, Sequence[str]] | None = None,
) -> frozenset[str]:
    """Return checkpoint-expanded module prefixes of MXFP8 linear layers under ``root``.

    Used with :func:`preprocess_mxfp8_mxfp4_weights` so only target MXFP8
    linears buffer unpaired ``weight`` / ``qscale_weight`` tensors while BF16
    linears and MXFP4 experts stream straight through.
    """
    from tokenspeed.runtime.layers.dense.fp8 import Fp8LinearMethod
    from tokenspeed.runtime.layers.linear import LinearBase

    mapping = packed_modules_mapping or {}
    mxfp8_linears: set[str] = set()
    for name, module in root.named_modules():
        if not isinstance(module, LinearBase):
            continue
        if not isinstance(module.quant_method, Fp8LinearMethod):
            continue
        if module.weight.dtype != _MXFP8_VALUE_DTYPE:
            continue
        parent, dot, leaf = name.rpartition(".")
        shards = mapping.get(leaf, (leaf,))
        for shard in shards:
            mxfp8_linears.add(f"{parent}{dot}{shard}")
    return frozenset(mxfp8_linears)


def preprocess_mxfp8_mxfp4_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    quant_config: QuantizationConfig | None,
    *,
    mxfp8_modules: AbstractSet[str],
    quantize_device: torch.device | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Adapt a checkpoint weight stream for :class:`Mxfp8Mxfp4Config`.

    * Drops ``*.qscale_act`` tensors (runtime uses dynamic activations).
    * For ``linear_quant == "bf16"`` (Flash): drops any ``*.qscale_weight`` on
      non-expert modules and passes BF16 weights and packed MXFP4 experts
      through unchanged.
    * For ``linear_quant == "mxfp8"`` (Nano): for every module in
      ``mxfp8_modules``, pairs its BF16 ``.weight`` with its FP32
      ``.qscale_weight`` (in either arrival order), quantizes to FP8 E4M3 +
      E8M0 ``uint8`` via :func:`quantize_weight_to_mxfp8` without per-tensor
      host syncs, and yields ``<module>.weight`` and
      ``<module>.weight_scale_inv`` (the parameter name registered by
      :class:`Fp8LinearMethod`). Pre-quantized FP8 ``.weight`` tensors keep
      their bytes and convert ``.qscale_weight`` via
      :func:`mxfp8_scale_exponents`.
    * All other tensors (packed MXFP4 experts, BF16 linears, norms, biases)
      pass through untouched.

    Raises:
        RuntimeError: If any module in ``mxfp8_modules`` is left with an
            unpaired ``weight`` or ``qscale_weight`` at end of stream.
    """
    if not isinstance(quant_config, Mxfp8Mxfp4Config):
        yield from weights
        return

    if quant_config.linear_quant == "bf16":
        for name, tensor in weights:
            _, _, leaf = name.rpartition(".")
            if leaf in ("qscale_act", "qscale_weight"):
                continue
            yield name, tensor
        return

    pending_bf16: dict[str, torch.Tensor] = {}
    pending_scales: dict[str, torch.Tensor] = {}
    already_fp8: set[str] = set()

    for name, tensor in weights:
        module, _, leaf = name.rpartition(".")
        if leaf == "qscale_act":
            continue
        if module not in mxfp8_modules:
            if leaf == "qscale_weight":
                continue
            yield name, tensor
            continue

        if leaf == "qscale_weight":
            if module in pending_bf16:
                bf16_w = pending_bf16.pop(module)
                qweight, e8m0 = quantize_weight_to_mxfp8(
                    bf16_w, tensor, device=quantize_device
                )
                yield f"{module}.weight", qweight
                yield f"{module}.weight_scale_inv", e8m0
            elif module in already_fp8:
                already_fp8.remove(module)
                scale = (
                    tensor.to(quantize_device, non_blocking=True)
                    if quantize_device is not None and tensor.device != quantize_device
                    else tensor
                )
                yield f"{module}.weight_scale_inv", mxfp8_scale_exponents(scale)
            else:
                # The stream owns ``tensor`` only until the next one is
                # requested: the half of a pair that waits is kept as a copy.
                pending_scales[module] = tensor.clone()
            continue

        if leaf == "weight":
            if tensor.dtype == _MXFP8_VALUE_DTYPE:
                yield name, tensor
                if module in pending_scales:
                    scale = pending_scales.pop(module)
                    if quantize_device is not None and scale.device != quantize_device:
                        scale = scale.to(quantize_device, non_blocking=True)
                    yield f"{module}.weight_scale_inv", mxfp8_scale_exponents(scale)
                else:
                    already_fp8.add(module)
            else:
                if module in pending_scales:
                    scale = pending_scales.pop(module)
                    qweight, e8m0 = quantize_weight_to_mxfp8(
                        tensor, scale, device=quantize_device
                    )
                    yield name, qweight
                    yield f"{module}.weight_scale_inv", e8m0
                else:
                    pending_bf16[module] = tensor.clone()
            continue

        yield name, tensor

    if pending_bf16:
        raise RuntimeError(
            "MXFP8 target layers missing qscale_weight at end of stream: "
            f"{sorted(pending_bf16)[:8]}"
        )
    if pending_scales:
        raise RuntimeError(
            "MXFP8 qscale_weight missing paired weight at end of stream: "
            f"{sorted(pending_scales)[:8]}"
        )
    if already_fp8:
        raise RuntimeError(
            "Pre-quantized FP8 target layers missing qscale_weight at end of stream: "
            f"{sorted(already_fp8)[:8]}"
        )


__all__ = [
    "LinearQuantMode",
    "Mxfp8Mxfp4Config",
    "collect_mxfp8_linear_prefixes",
    "dequantize_mxfp8_weight_to_bf16",
    "mxfp8_scale_exponents",
    "preprocess_mxfp8_mxfp4_weights",
    "quantize_weight_to_mxfp8",
]
