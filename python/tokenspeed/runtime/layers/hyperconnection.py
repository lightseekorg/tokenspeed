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

"""Hyper-connection layers used by Qwen4-Exp."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.activation.deferred_moe import DeferredMoEOutput
from tokenspeed_kernel.ops.layernorm import (
    gated_residual_combine_norm,
    grouped_gemma_rmsnorm,
)
from tokenspeed_kernel.ops.residual import (
    gated_residual_combine,
    gated_residual_finalize_combine_norm,
    gated_residual_mix,
    gated_residual_prefill_packed_rows,
    pad_gated_residual_projection_weight,
    prepare_gated_residual_up_weight,
    try_gated_residual_prefill,
)
from tokenspeed_kernel.ops.residual.workspace import (
    set_gated_residual_workspace_region,
)
from torch import nn

from tokenspeed.runtime.layers.moe.deferred_output import (
    DeferredSharedGateMoEOutput,
    finalized,
)
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.context import ForwardContext


def register_workspace_region(adapter: TorchMemorySaverAdapter) -> None:
    """Keep fused HC workspaces, including ones grown later, in ``adapter``'s workspace region."""
    set_gated_residual_workspace_region(partial(adapter.named_region, "workspace"))


@dataclass(frozen=True)
class HyperConnectionConfig:
    """Shape and normalization parameters for a hyper-connection stream."""

    hc_count: int
    hidden_size: int
    hc_lowrank: int
    rms_norm_eps: float = 1e-6
    params_dtype: torch.dtype = torch.bfloat16
    hc_per_branch_norm: bool = True

    def __post_init__(self) -> None:
        if self.hc_count <= 1:
            raise ValueError("hc_count must be greater than one")
        if self.hidden_size <= 0 or self.hc_lowrank <= 0:
            raise ValueError("hidden_size and hc_lowrank must be positive")


class _PrefillResidual(NamedTuple):
    """A fused prefill boundary retains its FP32 gate and native BF16 logits."""

    hyper_input: torch.Tensor
    gate: torch.Tensor
    inject_logits: torch.Tensor


_ResidualState = (
    tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | _PrefillResidual
)


def _matching_rows(base: torch.Tensor, derived: torch.Tensor):
    """Row offset of ``derived`` inside ``base``, or ``None`` when unrelated.

    Attention communication either hands the residual back untouched (all-reduce)
    or replaces it with a contiguous row slice of itself (reduce-scatter), so any
    row-wise transform of ``base`` stays valid for ``derived`` in both cases.
    """
    if derived.dtype is not base.dtype or derived.device != base.device:
        return None
    if derived.shape[1:] != base.shape[1:] or derived.stride() != base.stride():
        return None
    if derived.untyped_storage().data_ptr() != base.untyped_storage().data_ptr():
        return None
    row_stride = base.stride(0)
    delta = derived.storage_offset() - base.storage_offset()
    if row_stride <= 0 or delta < 0 or delta % row_stride:
        return None
    start = delta // row_stride
    if start + derived.shape[0] > base.shape[0]:
        return None
    return start


class GroupedGemmaRMSNorm(nn.Module):
    """GPU Gemma RMSNorm with optional independently-normalized feature groups."""

    def __init__(self, hidden_size: int, eps: float, group_size: int | None = None):
        super().__init__()
        if group_size is not None and hidden_size % group_size:
            raise ValueError("hidden_size must be divisible by group_size")
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
        self.group_size = group_size
        self.register_buffer("gemma_weight", self.weight.data + 1.0, persistent=False)
        self.register_buffer("prefill_gemma_weight", None, persistent=False)
        self.weight.weight_loader = self._weight_loader

    def _weight_loader(self, param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        if param.size() != loaded_weight.size():
            raise ValueError(
                f"Shape mismatch: {param.size()} != {loaded_weight.size()}."
            )
        param.data.copy_(loaded_weight)
        torch.add(param.data, 1.0, out=self.gemma_weight)
        if self.prefill_gemma_weight is not None:
            self.prefill_gemma_weight.copy_(param.data).add_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return grouped_gemma_rmsnorm(
            x,
            self.weight,
            self.group_size,
            self.variance_epsilon,
        )


class GatedResidualSimple(nn.Module):
    """Low-rank gated mixing and gated sublayer injection for HC streams."""

    def __init__(
        self,
        config: HyperConnectionConfig,
        *,
        use_mix: bool = True,
        use_combine: bool = True,
    ) -> None:
        super().__init__()
        self.config = config
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.hc_lowrank = config.hc_lowrank
        self.use_mix = use_mix
        self.use_combine = use_combine
        hc_size = self.hc_count * self.hidden_size
        group_size = self.hidden_size if config.hc_per_branch_norm else None
        norm_size = hc_size if config.hc_per_branch_norm else self.hidden_size
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_size, config.rms_norm_eps, group_size=group_size
        )
        # The low-rank mix gate and the inject logits both read the whole
        # normalized stream, so fuse their projections into one GEMM and fetch it
        # once: rows [0, hc_lowrank) hold the mix-down weight and the next
        # hc_count rows the inject weight. Checkpoint shards are routed there by
        # the stacked mapping in load_qwen4_exp_weights. Both projections are
        # scaled by 1 / hc_count. Fold that scale only when it is an exact
        # binary exponent change; non-power-of-two counts scale projection
        # results at runtime instead of quantizing the checkpoint weights.
        self._fold_projection_scale = not (self.hc_count & (self.hc_count - 1))
        self._projection_scale = (
            1.0 if self._fold_projection_scale else 1.0 / self.hc_count
        )
        projection_rows = (config.hc_lowrank if use_mix else 0) + (
            self.hc_count if use_combine else 0
        )
        self._projection_rows = projection_rows
        self.mix_inject_proj = (
            nn.Linear(hc_size, projection_rows, bias=False) if projection_rows else None
        )
        if self.mix_inject_proj is not None:
            self.mix_inject_proj.weight.weight_loader = self._load_projection_shard
        self.register_buffer("prefill_projection", None, persistent=False)
        self.register_buffer("packed_up_weight", None, persistent=False)
        self.input_mix_weight_up = (
            nn.Linear(config.hc_lowrank, hc_size, bias=False) if use_mix else None
        )
        if self.input_mix_weight_up is not None:
            self.input_mix_weight_up.weight.weight_loader = self._load_up_weight

    @staticmethod
    def process_weights_after_loading(module: GatedResidualSimple) -> None:
        """Prepare mix weights, including dummy/sharded loading."""
        if module.use_mix:
            module._pad_projection_weight()
            module._prepare_up_weight()

    def _pad_projection_weight(self) -> None:
        weight = self.mix_inject_proj.weight
        weight.data = pad_gated_residual_projection_weight(
            weight.data, projection_rows=self._projection_rows
        )
        self.mix_inject_proj.out_features = weight.shape[0]

    def _load_up_weight(self, param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        """Load the fixed-shape up projection."""
        if param.shape != loaded_weight.shape:
            raise ValueError(
                f"hyper-connection up weight shape mismatch: param "
                f"{tuple(param.shape)}, loaded {tuple(loaded_weight.shape)}"
            )
        param.data.copy_(loaded_weight)
        self._prepare_up_weight()

    def _prepare_up_weight(self) -> None:
        packed = prepare_gated_residual_up_weight(
            self.input_mix_weight_up.weight.data,
            self.hc_count,
            self.hidden_size,
            self.hc_lowrank,
        )
        if packed is None:
            self.packed_up_weight = None
        elif self.packed_up_weight is None:
            self.packed_up_weight = packed
        else:
            # Captured graphs retain this address across checkpoint reloads.
            self.packed_up_weight.copy_(packed)

    def _load_projection_shard(
        self,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
        shard_id: str,
    ) -> None:
        """Route a checkpoint projection into the fused weight's row range."""
        mix_rows = self.hc_lowrank if self.use_mix else 0
        inject_rows = self.hc_count if self.use_combine else 0
        offsets = {"mix": (0, mix_rows), "inject": (mix_rows, inject_rows)}
        start, size = offsets[shard_id]
        if size == 0:
            # This stream does not use that half of the projection.
            return
        if loaded_weight.shape != (size, param.shape[1]):
            raise ValueError(
                f"hyper-connection {shard_id} shard shape mismatch: param "
                f"{tuple(param.shape)}, loaded {tuple(loaded_weight.shape)}"
            )
        weight = (
            loaded_weight / self.hc_count
            if self._fold_projection_scale
            else loaded_weight
        )
        param.data[start : start + size].copy_(weight.to(param.device, param.dtype))
        # Allocate padding on the first shard only. Later shards and reloads
        # write directly into the same parameter storage used by CUDA graphs.
        if self.use_mix:
            self._pad_projection_weight()

        if self.prefill_projection is not None:
            self._pack_prefill_projection(start, size)

    def _pack_prefill_projection(self, start: int, size: int) -> None:
        # The prefill kernel applies the 1 / hc_count scale after projection.
        rows = slice(start, start + size)
        torch.mul(
            self.mix_inject_proj.weight.data[rows],
            self.hc_count,
            out=self.prefill_projection[rows],
        )
        self.prefill_projection[self._projection_rows :].zero_()

    def _inject_logits(self, normalized: torch.Tensor):
        """Inject logits alone, for residual rows ``mix`` never saw."""
        if not self.use_combine:
            return None
        weight = self.mix_inject_proj.weight
        if self.use_mix:
            weight = weight[self.hc_lowrank : self._projection_rows]
        logits = F.linear(normalized, weight)
        if self._projection_scale != 1.0:
            logits = logits * self._projection_scale
        return logits

    def _normalize(self, hyper_input: torch.Tensor) -> torch.Tensor:
        if self.config.hc_per_branch_norm:
            return self.hc_norm(hyper_input)
        return self.hc_norm(
            hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
        ).flatten(-2)

    def norm_for(
        self, value: torch.Tensor, residuals: _ResidualState
    ) -> _ResidualState:
        """Align the saved normalization or FP32 gate and logits with residual rows.

        Communication can return the original tensor, a contiguous row slice, or
        new values. Only the new values need a fresh normalization and projection.
        """
        hyper_input = residuals[0]
        if value is hyper_input:
            return residuals
        start = _matching_rows(hyper_input, value)
        if start is None:
            # Replacing the rows invalidates both the norm and injection gate.
            fresh = self._normalize(value)
            return value, fresh, self._inject_logits(fresh)
        rows = slice(start, start + value.shape[0])
        if isinstance(residuals, _PrefillResidual):
            return _PrefillResidual(
                value, residuals.gate[rows], residuals.inject_logits[rows]
            )
        _, normalized, inject_logits = residuals
        if start == 0 and value.shape[0] == hyper_input.shape[0]:
            return value, normalized, inject_logits
        return value, normalized[rows], inject_logits[rows]

    def mix(self, hyper_input: torch.Tensor, *, normalized: torch.Tensor | None):
        """Mix ``hc_count`` residual branches into one sublayer input.

        Args:
            hyper_input: Residual streams shaped ``[..., hc_count * hidden_size]``.
            normalized: This mixer's normalization of ``hyper_input``, returned
                by :meth:`combine_norm`, or ``None`` to normalize here.

        Returns:
            A pair containing the mixed ``[..., hidden_size]`` input and the
            residual tuple required by :meth:`combine`.
        """
        expected = self.hc_count * self.hidden_size
        if hyper_input.shape[-1] != expected:
            raise ValueError(
                f"hyper input width must be {expected}, got {hyper_input.shape[-1]}"
            )
        if normalized is None:
            normalized = self._normalize(hyper_input)
        mixed, inject_logits = gated_residual_mix(
            normalized,
            self.mix_inject_proj.weight,
            self.input_mix_weight_up.weight,
            self.hc_count,
            self.hidden_size,
            self.hc_lowrank,
            projection_rows=self._projection_rows,
            projection_scale=self._projection_scale,
            weights_independent=True,
            packed_up_weight=self.packed_up_weight,
        )
        mixed = mixed.to(self.config.params_dtype)
        return mixed, (
            hyper_input,
            normalized,
            inject_logits,
        )

    def combine_mix(
        self,
        block_output: torch.Tensor | DeferredSharedGateMoEOutput,
        residuals: _ResidualState,
        ctx: ForwardContext,
    ) -> tuple[torch.Tensor, _ResidualState]:
        """Inject the preceding output and mix this sublayer's input."""
        if (
            self.prefill_projection is not None
            and ctx.forward_mode.is_extend_or_mixed()
            and not torch.are_deterministic_algorithms_enabled()
        ):
            hyper_input, _, inject_logits = residuals
            # Finalize once: the mixer below reuses the tensor when the fused
            # prefill declines the shape.
            block_output = finalized(block_output)
            outputs = try_gated_residual_prefill(
                block_output,
                hyper_input,
                inject_logits,
                residuals.gate if isinstance(residuals, _PrefillResidual) else None,
                self.prefill_projection,
                self.hc_norm.weight,
                self.hc_norm.prefill_gemma_weight,
                self.input_mix_weight_up.weight,
                self.hc_norm.variance_epsilon,
            )
            if outputs is not None:
                mixed, combined, gate, inject_logits = outputs
                return mixed, _PrefillResidual(combined, gate, inject_logits)
        combined, normalized = self.combine_norm(block_output, residuals)
        return self.mix(combined, normalized=normalized)

    def combine(
        self, block_output: torch.Tensor | DeferredSharedGateMoEOutput, residuals
    ) -> torch.Tensor:
        """Inject one sublayer output back into every residual branch."""
        hyper_input, _, inject_logits = residuals
        return gated_residual_combine(
            finalized(block_output),
            hyper_input,
            inject_logits,
            self.hc_count,
            self.hidden_size,
        ).to(self.config.params_dtype)

    def combine_norm(
        self, block_output: torch.Tensor | DeferredSharedGateMoEOutput, residuals
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse the preceding sublayer's injection with this mixer's norm.

        Args:
            block_output: Preceding sublayer output, shaped ``[..., hidden_size]``,
                or a deferred MoE output, whose finalize joins this launch.
            residuals: Residual tuple from the preceding mixer's :meth:`mix`.
                The sublayer must have already consumed these residual streams,
                so they can be preloaded before waiting for its output under PDL.

        Returns:
            Updated residual streams and their normalization using this mixer's
            weights, both shaped ``[..., hc_count * hidden_size]``. Pass both
            tensors to :meth:`mix` to avoid a separate normalization launch.
        """
        hyper_input, _, inject_logits = residuals
        if isinstance(block_output, DeferredSharedGateMoEOutput):
            return gated_residual_finalize_combine_norm(
                DeferredMoEOutput(
                    route_outputs=block_output.route_outputs,
                    route_rows=block_output.route_rows,
                    route_weights=block_output.route_weights,
                    moe_input=block_output.moe_input,
                    shared_gate_weight=block_output.shared_gate_weight,
                    shared_output=block_output.shared_output,
                ),
                hyper_input,
                inject_logits,
                self.hc_norm.weight,
                self.hc_count,
                self.hidden_size,
                self.hc_norm.variance_epsilon,
            )
        return gated_residual_combine_norm(
            block_output,
            hyper_input,
            inject_logits,
            self.hc_norm.weight,
            self.hc_count,
            self.hidden_size,
            self.hc_norm.variance_epsilon,
            preload_residual=True,
        )


@torch.no_grad()
def prepare_gated_residual_prefill_weights(sites: list[GatedResidualSimple]) -> None:
    """Pack a target's identically configured mixers in two shared weights allocations."""
    sites = [
        site
        for site in sites
        if site.use_mix and site.use_combine and site.config.hc_per_branch_norm
    ]
    if not sites:
        return
    reference = sites[0]
    weight = reference.mix_inject_proj.weight
    packed_rows = gated_residual_prefill_packed_rows(
        weight, reference.hc_count, reference.hidden_size, reference.hc_lowrank
    )
    if packed_rows is None:
        return
    if reference.prefill_projection is None:
        # Model postprocessing runs inside the checkpoint's weights region.
        # Each site's view keeps its bank alive and keeps its address on refit.
        width = weight.shape[1]
        projections = weight.new_empty((len(sites), packed_rows, width))
        norms = weight.new_empty((len(sites), width), dtype=torch.float32)
        for site, projection, norm in zip(sites, projections, norms, strict=True):
            site.prefill_projection = projection
            site.hc_norm.prefill_gemma_weight = norm
    for site in sites:
        site._pack_prefill_projection(0, site._projection_rows)
        site.hc_norm.prefill_gemma_weight.copy_(site.hc_norm.weight).add_(1.0)


__all__ = [
    "GatedResidualSimple",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
    "prepare_gated_residual_prefill_weights",
]
