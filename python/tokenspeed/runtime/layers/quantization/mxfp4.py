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

import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

import torch
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config
from tokenspeed.runtime.layers.quantization.utils import (
    check_equal_or_regex_match,
    should_ignore_quant_layer,
)
from tokenspeed.runtime.layers.quantization.w8a8_fp8 import W8A8Fp8Config


def _is_fp4_e8m0_per_group(stage: object, *, is_dynamic: bool | None = None) -> bool:
    if not isinstance(stage, Mapping):
        return False
    if is_dynamic is not None and stage.get("is_dynamic") is not is_dynamic:
        return False
    return (
        str(stage.get("dtype", "")).lower() in {"fp4", "mxfp4"}
        and str(stage.get("qscheme", "")).lower() == "per_group"
        and stage.get("group_size") in {32, "32"}
        and str(stage.get("scale_format", "")).lower() == "e8m0"
    )


def _is_amd_quark_w_mxfp4_a_fp8(config: Mapping[str, Any]) -> bool:
    if not isinstance(config, Mapping):
        return False
    if not current_platform().is_amd:
        return False
    if str(config.get("quant_method", "")).lower() != "quark":
        return False
    global_quant_config = config.get("global_quant_config") or {}
    export = config.get("export") or {}
    if not isinstance(global_quant_config, Mapping) or not isinstance(export, Mapping):
        return False
    input_tensors = global_quant_config.get("input_tensors") or {}
    weight = global_quant_config.get("weight") or {}
    return (
        isinstance(input_tensors, Mapping)
        and "fp8" in str(input_tensors.get("dtype", "")).lower()
        and _is_fp4_e8m0_per_group(weight, is_dynamic=False)
        and str(export.get("pack_method", "")).lower() == "reorder"
        and str(export.get("weight_format", "")).lower() == "real_quantized"
    )


def _is_amd_quark_dynamic_mxfp4(config: Mapping[str, Any]) -> bool:
    if not isinstance(config, Mapping):
        return False
    if not current_platform().is_amd:
        return False
    if str(config.get("quant_method", "")).lower() != "quark":
        return False
    global_quant_config = config.get("global_quant_config") or {}
    export = config.get("export") or {}
    if not isinstance(global_quant_config, Mapping) or not isinstance(export, Mapping):
        return False
    input_tensors = global_quant_config.get("input_tensors") or {}
    weight = global_quant_config.get("weight") or {}
    if not (
        _is_fp4_e8m0_per_group(input_tensors, is_dynamic=True)
        and _is_fp4_e8m0_per_group(weight, is_dynamic=False)
        and str(export.get("pack_method", "")).lower() == "reorder"
        and str(export.get("weight_format", "")).lower() == "real_quantized"
    ):
        return False
    # Every MXFP4 activation quantizer (dense and MoE) picks scales in
    # Quark's "even" mode; exports without the field predate other modes.
    mode = str(input_tensors.get("scale_calculation_mode") or "even").lower()
    if mode != "even":
        raise ValueError(
            "dynamic MXFP4 activations support Quark scale_calculation_mode "
            f"'even' only, got {mode!r}"
        )
    return True


def _is_amd_quark_mxfp4_checkpoint(config: dict) -> bool:
    if not isinstance(config, Mapping):
        return False
    return _is_amd_quark_w_mxfp4_a_fp8(config) or _is_amd_quark_dynamic_mxfp4(config)


# Raw-consumed attention weights: model code reads these as BF16 tensors
# (Kimi-K3's KDA backend GEMV reads f_b_proj; MLA absorbs kv_b_proj into
# w_kc/w_vc after load), so FP8 checkpoints dequantize them during load.
_FP8_OVERRIDE_DEQUANT_LEAVES = frozenset({"f_b_proj", "kv_b_proj"})


def _is_fp8_per_channel_w8a8_spec(spec: object) -> bool:
    """Whether a per-layer override is FP8 W8A8 with per-channel weight scales.

    Weights are static FP8 E4M3 with one scale per output channel; activations
    are quantized to FP8 per token at runtime, which the config labels
    ``per_channel`` on the token axis.
    """
    if not isinstance(spec, Mapping):
        return False
    weight = spec.get("weight") or {}
    inputs = spec.get("input_tensors") or {}
    if not isinstance(weight, Mapping) or not isinstance(inputs, Mapping):
        return False
    return (
        str(weight.get("dtype", "")).lower() == "fp8_e4m3"
        and weight.get("is_dynamic") is False
        and str(weight.get("qscheme", "")).lower() == "per_channel"
        and weight.get("ch_axis") in {0, "0"}
        and str(inputs.get("dtype", "")).lower() == "fp8_e4m3"
        and inputs.get("is_dynamic") is True
        and str(inputs.get("qscheme", "")).lower() == "per_channel"
        and spec.get("output_tensors") is None
    )


def _is_fp8_per_tensor_table_spec(spec: object) -> bool:
    """Whether a per-layer override is a static per-tensor FP8 E4M3 weight.

    It is the scheme of an embedding table: FP8 rows with one scale for the
    whole table. A lookup quantizes no activation, so the input spec must be
    absent or static (exporters record one anyway).
    """
    if not isinstance(spec, Mapping):
        return False
    weight = spec.get("weight") or {}
    inputs = spec.get("input_tensors")
    if not isinstance(weight, Mapping):
        return False
    return (
        str(weight.get("dtype", "")).lower() == "fp8_e4m3"
        and weight.get("is_dynamic") is False
        and str(weight.get("qscheme", "")).lower() == "per_tensor"
        and (
            inputs is None
            or (isinstance(inputs, Mapping) and inputs.get("is_dynamic") is False)
        )
        and spec.get("output_tensors") is None
    )


# The block-FP8 layout the runtime's block-FP8 linear and MoE paths implement
# (the ``weight_scale_inv`` layout of the DeepSeek and GLM FP8 checkpoints).
_FP8_BLOCK_SIZE = (128, 128)

# Fused runtime projections in MXFP4 checkpoints with channelwise FP8 weights.
_CHANNELWISE_FUSED_PROJECTIONS = {
    "gate_up_proj": ["gate_proj", "up_proj"],
    "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
    "in_proj_ba": ["in_proj_b", "in_proj_a"],
    "in_proj_qkvzba": ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"],
}

# Runtime modules that fuse several checkpoint modules, keyed by leaf name.
# A fused module follows its components' scheme, which must be the same.
_FUSED_MODULE_COMPONENTS: dict[str, tuple[str, ...]] = {
    "fused_qkv_a_proj_with_mqa": ("q_a_proj", "kv_a_proj_with_mqa"),
    "gate_up_proj": ("gate_proj", "up_proj"),
    # GLM-5.3-Flash KDA input projection.
    "fused_qkvbfg_a_proj": (
        "q_proj",
        "k_proj",
        "v_proj",
        "b_proj",
        "f_a_proj",
        "g_a_proj",
    ),
}


def _is_fp8_block_w8a8_spec(spec: object) -> bool:
    """Whether a per-layer override is block-FP8 W8A8.

    Weights are static FP8 E4M3 with one FP32 scale per 128x128 block
    (``weight_scale`` ``[ceil(N/128), ceil(K/128)]``, a multiplier:
    ``W = codes * scale``); activations are quantized to FP8 E4M3 at runtime
    with one scale per token per 128 input channels. That is what
    ``Fp8LinearMethod`` runs for ``weight_block_size=[128, 128]``.
    """
    if not isinstance(spec, Mapping):
        return False
    weight = spec.get("weight") or {}
    inputs = spec.get("input_tensors") or {}
    if not isinstance(weight, Mapping) or not isinstance(inputs, Mapping):
        return False
    block_size = weight.get("block_size")
    return (
        str(weight.get("dtype", "")).lower() == "fp8_e4m3"
        and weight.get("is_dynamic") is False
        and str(weight.get("qscheme", "")).lower() == "per_block"
        and isinstance(block_size, (list, tuple))
        and tuple(block_size) == _FP8_BLOCK_SIZE
        and weight.get("symmetric") in {True, None}
        and str(inputs.get("dtype", "")).lower() == "fp8_e4m3"
        and inputs.get("is_dynamic") is True
        and str(inputs.get("qscheme", "")).lower() == "per_group"
        and inputs.get("group_size") in {_FP8_BLOCK_SIZE[1], str(_FP8_BLOCK_SIZE[1])}
        and inputs.get("ch_axis") in {-1, "-1"}
        and inputs.get("symmetric") in {True, None}
        and spec.get("output_tensors") is None
        and spec.get("bias") is None
    )


def _checked_fp8_block_layer_name(name: str) -> str:
    """Return a block-FP8 override's module name, rejecting unsupported ones.

    Block-FP8 entries must name modules exactly: the per-module lookups
    (fused modules, MoE expert sets, checkpoint tensor names) rely on it, and
    it is how Quark writes them.
    """
    if "*" in name or name.startswith("re:"):
        raise ValueError(
            f"Unsupported block-FP8 layer pattern {name!r}; block-FP8 "
            "overrides must name each module exactly"
        )
    if name.rsplit(".", 1)[-1] == "f_b_proj":
        raise ValueError(
            f"Unsupported block-FP8 override for {name!r}; f_b_proj is "
            "consumed as a raw BF16 weight"
        )
    return name


def _fused_ignored_layer_names(ignored: Iterable[str]) -> list[str]:
    """Fused runtime modules whose checkpoint components are all excluded.

    GLM-5.3-Flash fuses six excluded KDA projections into
    ``fused_qkvbfg_a_proj``, a name ``should_ignore_quant_layer`` does not
    resolve, so the fused module would be built as an MXFP4 linear. Quark
    may list the components as tensor names (``....q_proj.weight``).
    """
    excluded = {
        name.removesuffix(".weight") for name in ignored if isinstance(name, str)
    }
    leaf = "fused_qkvbfg_a_proj"
    components = _FUSED_MODULE_COMPONENTS[leaf]
    fused: list[str] = []
    for name in sorted(excluded):
        parent, _, last = name.rpartition(".")
        if last != components[0] or not parent:
            continue
        if all(f"{parent}.{component}" in excluded for component in components):
            fused.append(f"{parent}.{leaf}")
    return fused


def _fp8_override_layer_patterns(
    config: Mapping[str, Any],
) -> tuple[list[str], list[str], list[str]]:
    """Collect the modules of the checkpoint's per-layer FP8 overrides.

    ``layer_quant_config`` maps module globs (e.g. ``*self_attn*``) to a scheme
    that replaces the global MXFP4 one for matching modules. Three FP8 schemes
    are supported: W8A8 with per-channel weight scales (linear layers), W8A8
    with 128x128 block weight scales (linear layers and routed experts, named
    exactly) and a static per-tensor FP8 weight (embedding tables, e.g.
    Qwen4-Exp's PLE n-gram table). Any other scheme would otherwise silently
    load as MXFP4, so it is rejected. The globs are normalized like
    ignored-layer patterns.

    Returns:
        ``(linear_patterns, table_patterns, block_names)``: globs of
        per-channel W8A8 linear modules and of per-tensor FP8 embedding
        tables, and the checkpoint names of the block-FP8 modules.
    """
    layer_quant_config = config.get("layer_quant_config") or {}
    if not isinstance(layer_quant_config, Mapping):
        raise ValueError("layer_quant_config must map module globs to schemes")
    linear_patterns: list[str] = []
    table_patterns: list[str] = []
    block_names: list[str] = []
    for glob, spec in layer_quant_config.items():
        if _is_fp8_per_channel_w8a8_spec(spec):
            linear_patterns.append(glob)
        elif _is_fp8_per_tensor_table_spec(spec):
            table_patterns.append(glob)
        elif _is_fp8_block_w8a8_spec(spec):
            block_names.append(_checked_fp8_block_layer_name(str(glob)))
        else:
            raise ValueError(
                f"Unsupported per-layer quantization scheme for {glob!r}; only "
                "static FP8 E4M3 weights with per-channel scales and dynamic "
                "per-token FP8 activations, or with 128x128 block scales and "
                "dynamic per-token-per-128-channel FP8 activations (linear "
                "layers), and static per-tensor FP8 E4M3 weights (embedding "
                "tables) are supported"
            )
    return (
        _normalize_ignored_layer_patterns(linear_patterns),
        _normalize_ignored_layer_patterns(table_patterns),
        block_names,
    )


def _iter_ignored_layer_pattern_aliases(raw: str):
    yield raw
    # Some exporters (AMD Quark) list tensor names; layers match module names.
    if raw.endswith(".weight"):
        yield from _iter_ignored_layer_pattern_aliases(raw.removesuffix(".weight"))
        return
    if raw.startswith("language_model."):
        yield raw.removeprefix("language_model.")
        return

    if "model.language_model." in raw:
        yield raw.replace("model.language_model.", "model.")
        return

    if raw.startswith("re:"):
        regex = raw[3:]
        for prefix in ("language_model.", re.escape("language_model.")):
            if regex.startswith(prefix):
                yield f"re:{regex.removeprefix(prefix)}"
                return


def _to_ignore_pattern(raw: str) -> str:
    if raw.startswith("re:") or "*" not in raw:
        return raw
    regex = re.escape(raw).replace(r"\*", ".*")
    return f"re:{regex}"


def _normalize_ignored_layer_patterns(patterns: list[str] | None) -> list[str]:
    """Normalize ignored-layer patterns into the form understood by
    ``should_ignore_quant_layer``.

    Some checkpoint exporters write shell-style globs such as
    ``"*lm_head"`` or ``"*self_attn*"``. ``should_ignore_quant_layer``
    expects either an exact name or a regex prefixed with ``re:``. Convert
    glob-like entries to regex while passing through plain literals.
    """
    if not patterns:
        return []
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in patterns:
        if not isinstance(raw, str) or not raw:
            continue
        for alias in _iter_ignored_layer_pattern_aliases(raw):
            pattern = _to_ignore_pattern(alias)
            if pattern in seen:
                continue
            seen.add(pattern)
            normalized.append(pattern)
    return normalized


class Mxfp4Config(QuantizationConfig):

    def __init__(
        self,
        ignored_layers: list[str] | None = None,
        is_checkpoint_mxfp4_serialized: bool = False,
        is_w4a8_fp8: bool = False,
        use_dynamic_mxfp4_activations: bool = False,
        quant_method: str | None = None,
        fp8_layer_patterns: list[str] | None = None,
        fp8_table_patterns: list[str] | None = None,
        fp8_block_layer_names: list[str] | None = None,
        activation_scale_calculation_mode: str | None = None,
    ):
        super().__init__(ignored_layers=ignored_layers)
        self.is_checkpoint_mxfp4_serialized = is_checkpoint_mxfp4_serialized
        self.is_w4a8_fp8 = is_w4a8_fp8
        self.use_dynamic_mxfp4_activations = use_dynamic_mxfp4_activations
        # Existing dynamic MXFP4 configs use Quark's even scales. T-HEAD's
        # mixed export explicitly selects ceil (ROUND_UP) instead.
        self.activation_scale_calculation_mode = (
            activation_scale_calculation_mode or "even"
            if use_dynamic_mxfp4_activations
            else None
        )
        self.quant_method = quant_method
        self.group_size = 32
        # Per-layer FP8 overrides from the checkpoint (e.g. ``*self_attn*``),
        # matched like ignored-layer patterns against runtime and checkpoint
        # module names: W8A8 linear modules, and embedding tables stored as
        # FP8 with one per-tensor scale.
        self.fp8_layer_patterns = fp8_layer_patterns or []
        self.fp8_table_patterns = fp8_table_patterns or []
        self.fp8_config: W8A8Fp8Config | None = (
            W8A8Fp8Config(is_checkpoint_fp8_serialized=True)
            if self.fp8_layer_patterns
            else None
        )
        # Modules the checkpoint stores as block FP8 (128x128 FP32 weight
        # scales, dynamic FP8 activations per token per 128 channels), under
        # every name a model may use for them (``model.language_model.`` and
        # ``model.`` roots).
        self.fp8_block_layer_names: frozenset[str] = frozenset(
            alias
            for name in fp8_block_layer_names or []
            for alias in _iter_ignored_layer_pattern_aliases(name)
        )
        self.fp8_block_config: Fp8Config | None = (
            Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
                weight_block_size=list(_FP8_BLOCK_SIZE),
            )
            if self.fp8_block_layer_names
            else None
        )
        # Model loaders read this to place block scales of fused modules and
        # to dequantize raw-consumed block-FP8 weights (GLM indexer ``wk``).
        self.weight_block_size: list[int] | None = (
            list(_FP8_BLOCK_SIZE) if self.fp8_block_layer_names else None
        )

    @classmethod
    def from_config(cls, config):
        quant_method = str(config.get("quant_method", "")).lower()
        is_thead_mxfp4 = quant_method == "mxfp4" and "fp8_channelwise_layers" in config
        is_w4a8_fp8 = _is_amd_quark_w_mxfp4_a_fp8(config)
        use_dynamic_mxfp4_activations = (
            _is_amd_quark_dynamic_mxfp4(config) or is_thead_mxfp4
        )
        is_checkpoint_mxfp4_serialized = (
            "mxfp4" in quant_method or is_w4a8_fp8 or use_dynamic_mxfp4_activations
        )

        raw_ignored = cls.get_from_keys_or(config, ["ignored_layers", "exclude"], None)
        if raw_ignored is None and quant_method == "mxfp4":
            # The exporter names the experts, but MoE looks up their parent
            # block. Expand those names before converting globs to regexes.
            raw_ignored = list(config.get("ignore") or [])
            raw_ignored += [
                name.removesuffix(".experts")
                for name in raw_ignored
                if isinstance(name, str)
                and name.endswith(".experts")
                and not name.startswith("re:")
            ]
        is_amd_quark = _is_amd_quark_mxfp4_checkpoint(config)
        if is_amd_quark and raw_ignored:
            # Fused runtime modules made of excluded components.
            raw_ignored = list(raw_ignored) + _fused_ignored_layer_names(raw_ignored)
        ignored_layers = _normalize_ignored_layer_patterns(raw_ignored)
        fp8_layer_patterns, fp8_table_patterns, fp8_block_layer_names = (
            _fp8_override_layer_patterns(config) if is_amd_quark else ([], [], [])
        )
        if is_thead_mxfp4:
            fp8_layer_patterns = _normalize_ignored_layer_patterns(
                config["fp8_channelwise_layers"]
            )

        return cls(
            ignored_layers=ignored_layers,
            is_checkpoint_mxfp4_serialized=is_checkpoint_mxfp4_serialized,
            is_w4a8_fp8=is_w4a8_fp8,
            use_dynamic_mxfp4_activations=use_dynamic_mxfp4_activations,
            quant_method=quant_method,
            fp8_layer_patterns=fp8_layer_patterns,
            fp8_table_patterns=fp8_table_patterns,
            fp8_block_layer_names=fp8_block_layer_names,
            activation_scale_calculation_mode="ceil" if is_thead_mxfp4 else None,
        )

    def _is_fp8_block_module(self, module_name: str) -> bool:
        """Whether ``module_name`` is stored as block FP8.

        A fused runtime module is block FP8 when all its checkpoint
        components are; a partial match is rejected.
        """
        if not self.fp8_block_layer_names:
            return False
        if module_name in self.fp8_block_layer_names:
            return True
        parent, _, leaf = module_name.rpartition(".")
        components = _FUSED_MODULE_COMPONENTS.get(leaf)
        if components is None or not parent:
            return False
        matches = [
            f"{parent}.{component}" in self.fp8_block_layer_names
            for component in components
        ]
        if any(matches) and not all(matches):
            raise ValueError(
                f"{module_name}: its checkpoint modules {list(components)} mix "
                "block FP8 with another scheme; the fused module needs one"
            )
        return all(matches)

    def _moe_experts_are_fp8_block(self, prefix: str) -> bool:
        """Whether the routed experts of the MoE layer at ``prefix`` are block FP8.

        ``prefix`` is the MoE block (``...mlp``) or its experts module. All
        three projections of every listed expert must be block FP8; expert
        tensors of another format then fail at load on their dtype or shape,
        so a layer mixing schemes cannot load silently.
        """
        if not self.fp8_block_layer_names:
            return False
        experts = prefix if prefix.endswith(".experts") else f"{prefix}.experts"
        counts = {"gate_proj": 0, "up_proj": 0, "down_proj": 0}
        for name in self.fp8_block_layer_names:
            if not name.startswith(f"{experts}."):
                continue
            leaf = name.rsplit(".", 1)[-1]
            if leaf not in counts:
                raise ValueError(f"Unexpected block-FP8 expert module {name!r}")
            counts[leaf] += 1
        if not any(counts.values()):
            return False
        if len(set(counts.values())) != 1:
            raise ValueError(
                f"{experts}: block-FP8 overrides cover the expert projections "
                f"unevenly ({counts}); a routed MoE layer needs one scheme"
            )
        return True

    def moe_activation(self) -> tuple[str, str | None]:
        """Resolve routed-expert activation dtype and scale rounding."""
        if self.is_w4a8_fp8:
            return "fp8", None
        if self.use_dynamic_mxfp4_activations:
            return "mxfp4", self.activation_scale_calculation_mode
        # Weight-only MXFP4 checkpoints use dynamic W4A4 on PPU for experts
        # only. Dense layers retain their own activation policy.
        if self.quant_method == "mxfp4" and current_platform().is_ppu:
            return "mxfp4", "ceil"
        return "input", None

    def get_moe_quant_config(self, prefix: str) -> QuantizationConfig:
        """Block-FP8 routed experts use the block-FP8 MoE path."""
        if self._moe_experts_are_fp8_block(prefix):
            return self.fp8_block_config
        return self

    def _matches_fp8_table(self, module_name: str) -> bool:
        return bool(self.fp8_table_patterns) and should_ignore_quant_layer(
            prefix=module_name, ignored_layers=self.fp8_table_patterns
        )

    def fp8_override_route(self, module_name: str) -> str | None:
        """Return how a module under a per-layer FP8 override is loaded and run.

        Returns ``"w8a8"`` for FP8-resident modules with per-channel scales,
        ``"block"`` for FP8-resident modules with block scales, which run
        ``Fp8LinearMethod`` with ``fp8_block_config``, ``"dequant"`` for
        weights model code consumes raw (dequantized to BF16 at load), or
        ``None`` when no FP8 override applies (the module keeps the global
        scheme).

        Raises:
            ValueError: ``module_name`` falls under a per-tensor FP8 table
                override, which only embedding tables support
                (:meth:`stores_fp8_embedding`).
        """
        is_fp8_block = self._is_fp8_block_module(module_name)
        if not (is_fp8_block or self.fp8_layer_patterns or self.fp8_table_patterns):
            # No override can apply; skip the scan of the ignored layers,
            # which checkpoint loading would repeat for every tensor.
            return None
        if should_ignore_quant_layer(
            prefix=module_name, ignored_layers=self.ignored_layers
        ):
            return None
        if self._matches_fp8_table(module_name):
            raise ValueError(
                f"{module_name} falls under a per-tensor FP8 layer_quant_config "
                "override, which TokenSpeed supports for embedding tables only"
            )
        if is_fp8_block:
            return "block"
        if not self.fp8_layer_patterns:
            return None
        if self.quant_method == "mxfp4":
            matches = check_equal_or_regex_match(
                module_name, self.fp8_layer_patterns
            ) or should_ignore_quant_layer(
                prefix=module_name,
                ignored_layers=self.fp8_layer_patterns,
                fused_mapping=_CHANNELWISE_FUSED_PROJECTIONS,
            )
        else:
            matches = should_ignore_quant_layer(
                prefix=module_name, ignored_layers=self.fp8_layer_patterns
            )
        if not matches:
            return None
        leaf = module_name.rsplit(".", 1)[-1]
        return "dequant" if leaf in _FP8_OVERRIDE_DEQUANT_LEAVES else "w8a8"

    def stores_fp8_embedding(self, prefix: str) -> bool:
        """Whether a per-tensor FP8 override covers the embedding table at
        ``prefix``; its checkpoint holds FP8 rows and one ``weight_scale``."""
        return self._matches_fp8_table(prefix) and not should_ignore_quant_layer(
            prefix=prefix, ignored_layers=self.ignored_layers
        )

    @classmethod
    def override_quantization_method(cls, hf_quant_cfg, user_quant) -> str | None:
        """Select mxfp4 for AMD checkpoints whose global scheme has MXFP4 weights."""
        if user_quant in {"mxfp4", None} and _is_amd_quark_mxfp4_checkpoint(
            hf_quant_cfg
        ):
            return "mxfp4"
        return None

    @classmethod
    def get_min_capability(cls) -> int:
        return 15 if current_platform().is_ppu else 90

    @classmethod
    def get_name(cls) -> str:
        return "mxfp4"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    def is_static_cfg(self):
        return self.is_checkpoint_mxfp4_serialized

    def get_scaled_act_names(self) -> list[str]:
        return []


_FP8_WEIGHT_DTYPES = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
# E2M1 code -> value; the sign is the code's high bit.
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def dequantize_mxfp4_to_bf16(
    packed: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Dequantize a serialized MXFP4 weight to BF16.

    Args:
        packed: ``[N, K // 2]`` uint8, two E2M1 codes per byte, the even
            element in the low nibble (OCP MX packing).
        scales: ``[N, K // 32]`` uint8 E8M0 exponents, one per 32 elements.

    Returns:
        ``[N, K]`` BF16 weight.
    """
    if packed.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise TypeError("MXFP4 dequant expects uint8 codes and E8M0 scales")
    rows, half_k = packed.shape
    if scales.shape != (rows, half_k * 2 // 32):
        raise ValueError(
            f"MXFP4 scale shape {tuple(scales.shape)} does not match codes "
            f"{tuple(packed.shape)}"
        )
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=packed.device)
    lut = torch.cat((lut, -lut))
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(rows, -1)
    values = lut[codes.long()].view(rows, -1, 32)
    scale = torch.exp2(scales.float() - 127.0).unsqueeze(-1)
    return (values * scale).reshape(rows, -1).to(torch.bfloat16)


def quantize_bf16_to_mxfp4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 16-bit weight to serialized MXFP4 as AMD Quark does.

    Quark's MX weight quantization with ``scale_calculation_mode: even`` and
    ``round_method: half_even``: each 32-value group's amax is first rounded
    to E2M1's one mantissa bit (adding ``0x200000`` to its FP32 bits), and the
    group's E8M0 scale is that amax's exponent minus 2, so the largest value
    lands at most at 6 after scaling; scaled values round to the nearest E2M1
    value with ties to the even code, saturating at 6. The inverse of
    :func:`dequantize_mxfp4_to_bf16`.

    Args:
        weight: ``[N, K]`` BF16 or FP16 weight, ``K`` a multiple of 32.

    Returns:
        ``(packed, scales)``: ``[N, K // 2]`` uint8 E2M1 codes, the even
        element in the low nibble, and ``[N, K // 32]`` uint8 E8M0 exponents.
    """
    if weight.dtype not in (torch.bfloat16, torch.float16) or weight.ndim != 2:
        raise TypeError(
            f"MXFP4 quantization expects a 2D 16-bit weight, got {weight.dtype} "
            f"{tuple(weight.shape)}"
        )
    rows, k = weight.shape
    if k % 32:
        raise ValueError(f"MXFP4 quantization needs K divisible by 32, got {k}")
    groups = weight.float().view(rows, k // 32, 32)
    amax = groups.abs().amax(dim=-1, keepdim=True)
    # The biased exponent of the rounded amax, minus E2M1's largest exponent.
    biased = ((amax.view(torch.int32) + 0x200000) >> 23) - 2
    biased = biased.clamp(0, 254)
    # Dividing by a power of two is exact.
    scaled = groups.abs() / torch.exp2(biased.float() - 127.0)
    grid = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=weight.device)
    midpoints = (grid[1:] + grid[:-1]) / 2
    # Index of the nearest grid value; at a midpoint between codes i and i + 1
    # the even one, which is i + 1 exactly when i is odd.
    odd = torch.arange(7, device=weight.device) % 2 == 1
    above = scaled.unsqueeze(-1) > midpoints
    tie_up = (scaled.unsqueeze(-1) == midpoints) & odd
    codes = (above | tie_up).sum(dim=-1, dtype=torch.uint8)
    # Quark keeps the sign bit of negatives that round to zero.
    codes |= groups.signbit().to(torch.uint8) << 3
    codes = codes.view(rows, k // 2, 2)
    packed = codes[..., 0] | (codes[..., 1] << 4)
    return packed.contiguous(), biased.view(rows, k // 32).to(torch.uint8)


def preprocess_mxfp4_checkpoint_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    quant_config: QuantizationConfig | None,
    dequantize_mxfp4_module: Callable[[str], bool],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Adapt an MXFP4 checkpoint stream with per-layer FP8 overrides to runtime.

    * FP8 ``"w8a8"`` modules pass their codes through; the per-channel
      ``weight_scale`` ``[N]`` is reshaped to the ``[N, 1]`` parameter layout.
    * FP8 ``"block"`` modules pass through; their FP32 block scales
      (``weight_scale`` ``[ceil(N/128), ceil(K/128)]``) take the runtime's
      name for that tensor, ``weight_scale_inv`` (same layout and meaning:
      ``W = codes * scale``).
    * Per-tensor FP8 embedding tables (``stores_fp8_embedding``) pass through.
    * FP8 ``"dequant"`` modules (raw-consumed weights) and the MXFP4 modules
      selected by ``dequantize_mxfp4_module`` pair each weight with its
      ``weight_scale`` and are yielded as one BF16 ``.weight``.

    Everything else passes through. At most one unpaired tensor is buffered
    per dequantized module.
    """
    if not isinstance(quant_config, Mxfp4Config):
        yield from weights
        return

    pending: dict[str, dict[str, torch.Tensor]] = {}
    for name, weight in weights:
        is_scale = name.endswith(".weight_scale")
        if not (is_scale or name.endswith(".weight")):
            yield name, weight
            continue
        module = name.rsplit(".", 1)[0]
        if quant_config.stores_fp8_embedding(module):
            # A per-tensor FP8 table loads as stored: its rows and one scale.
            yield name, weight
            continue
        route = quant_config.fp8_override_route(module)
        if route == "w8a8":
            yield name, weight.reshape(-1, 1) if is_scale else weight
            continue
        if route == "block":
            if not is_scale:
                yield name, weight
                continue
            if not weight.is_floating_point() or weight.dim() != 2:
                raise ValueError(
                    f"{name}: block-FP8 weight scales must be a 2D float "
                    f"tensor, got {weight.dtype} {tuple(weight.shape)}"
                )
            yield f"{name}_inv", weight
            continue
        if route is None and (
            not dequantize_mxfp4_module(module)
            or (not is_scale and weight.dtype != torch.uint8)
        ):
            # Not selected, or a module the checkpoint keeps in BF16.
            yield name, weight
            continue
        entry = pending.setdefault(module, {})
        # The stream owns ``weight`` only until the next tensor is requested:
        # the half of a pair that waits is kept as a copy.
        paired = ("weight" if is_scale else "scale") in entry
        entry["scale" if is_scale else "weight"] = weight if paired else weight.clone()
        if "weight" not in entry or "scale" not in entry:
            continue
        del pending[module]
        codes, scale = entry["weight"], entry["scale"]
        if codes.dtype in _FP8_WEIGHT_DTYPES:
            dequantized = (codes.float() * scale.float().reshape(-1, 1)).to(
                torch.bfloat16
            )
        else:
            dequantized = dequantize_mxfp4_to_bf16(codes, scale)
        yield module + ".weight", dequantized
    if pending:
        raise RuntimeError(
            "Dequantized modules missing their weight/weight_scale pair "
            f"at end of checkpoint stream: {sorted(pending)}"
        )
