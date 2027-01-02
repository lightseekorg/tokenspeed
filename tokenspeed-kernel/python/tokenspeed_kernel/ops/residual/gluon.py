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

"""Registration shims for AMD Gluon residual kernels."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.residual.triton import (
    _launch_projection_epilogue,
    _mhc_mixes_impl,
    _mhc_pre_impl,
    _mhc_pre_layer_triton_kernel,
    _mhc_prenorm_gemm_triton,
)
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import (
    dense_tensor_format,
    format_signature,
    format_signatures,
)
from tokenspeed_kernel.workspace import add_state_region_setter

try:
    from tokenspeed_kernel_amd.ops.gfx950.attention.kda.attn_res import (
        attn_res_rmsnorm_gfx950 as _attn_res_rmsnorm_gfx950_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.kda.attn_res import (
        attn_res_rmsnorm_gfx1250 as _attn_res_rmsnorm_gfx1250_impl,
    )
except ImportError as exc:
    # Keep the message only: an exception object carries its traceback, which
    # pins every frame that was importing at the time for the process lifetime.
    _IMPORT_ERROR_MESSAGE = str(exc)
    _attn_res_rmsnorm_gfx950_impl = None
    _attn_res_rmsnorm_gfx1250_impl = None
else:
    _IMPORT_ERROR_MESSAGE = None


if _attn_res_rmsnorm_gfx950_impl is not None:

    @register_kernel(
        "residual",
        "attn_res_fwd",
        name="gluon_attn_res_fwd_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("layer_residual", "block_residual"), "dense", {torch.bfloat16}
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "delta_compatible": frozenset({True}),
            "fused_output_norm": frozenset({False, True}),
            "has_delta": frozenset({False, True}),
            "hidden_dimension_contiguous": frozenset({True}),
            "inputs_on_same_gpu": frozenset({True}),
            "large_prefill": frozenset({False, True}),
            "hidden_size": frozenset({4096, 5120, 6144, 7168, 8192}),
            "partial_block_storage": frozenset({False, True}),
            "separate_output_eps": frozenset({False, True}),
            "writes_block": frozenset({False, True}),
        },
    )
    def gluon_attn_res_fwd_gfx950(
        *,
        layer_residual: torch.Tensor,
        block_residual: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        eps: float,
        out_norm_weight: torch.Tensor | None,
        out_norm_eps: float,
        delta: torch.Tensor | None,
        num_valid_blocks: int,
        block_write_idx: int,
    ) -> torch.Tensor:
        """Adapt block-major runtime storage to the Gluon token-major kernel."""
        return _attn_res_rmsnorm_gfx950_impl(
            layer_residual=layer_residual,
            block_residual=block_residual.transpose(0, 1),
            res_weight=res_weight,
            score_rms_weight=rms_weight,
            score_eps=eps,
            output_rms_weight=out_norm_weight,
            output_eps=out_norm_eps,
            delta=delta,
            num_valid_blocks=num_valid_blocks,
            warmup=is_warming_up(),
            block_write_idx=block_write_idx,
        )

    @register_kernel(
        "residual",
        "attn_res_fwd",
        name="gluon_attn_res_fwd_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("layer_residual", "block_residual"), "dense", {torch.bfloat16}
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "delta_compatible": frozenset({True}),
            "fused_output_norm": frozenset({True}),
            "has_delta": frozenset({False, True}),
            "hidden_dimension_contiguous": frozenset({True}),
            "inputs_on_same_gpu": frozenset({True}),
            "large_prefill": frozenset({False, True}),
            "hidden_size": frozenset({4096, 5120, 6144, 7168, 8192}),
            "partial_block_storage": frozenset({False, True}),
            "separate_output_eps": frozenset({False, True}),
            "writes_block": frozenset({False, True}),
        },
    )
    def gluon_attn_res_fwd_gfx1250(
        *,
        layer_residual: torch.Tensor,
        block_residual: torch.Tensor,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        eps: float,
        out_norm_weight: torch.Tensor | None,
        out_norm_eps: float,
        delta: torch.Tensor | None,
        num_valid_blocks: int,
        block_write_idx: int,
    ) -> torch.Tensor:
        """Adapt block-major runtime storage to the gfx1250 kernel."""
        if out_norm_weight is None:
            raise ValueError("Gluon AttnRes forward requires an output RMSNorm")
        return _attn_res_rmsnorm_gfx1250_impl(
            layer_residual=layer_residual,
            block_residual=block_residual.transpose(0, 1),
            res_weight=res_weight,
            score_rms_weight=rms_weight,
            score_eps=eps,
            output_rms_weight=out_norm_weight,
            output_eps=out_norm_eps,
            delta=delta,
            num_valid_blocks=num_valid_blocks,
            block_write_idx=block_write_idx,
        )

else:

    def gluon_attn_res_fwd_gfx950(**kwargs) -> torch.Tensor:
        raise ImportError(
            "gluon_attn_res_fwd_gfx950 requires tokenspeed-kernel-amd: "
            f"{_IMPORT_ERROR_MESSAGE}"
        )

    def gluon_attn_res_fwd_gfx1250(**kwargs) -> torch.Tensor:
        raise ImportError(
            "gluon_attn_res_fwd_gfx1250 requires tokenspeed-kernel-amd: "
            f"{_IMPORT_ERROR_MESSAGE}"
        )


if current_platform().is_amd:
    from tokenspeed_kernel_amd.ops.gfx950.mhc import (
        launch_gluon_mhc_pre_decode_gfx950 as _mhc_pre_decode_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.mhc import (
        launch_gluon_mhc_prefill_gfx950 as _mhc_prefill_impl,
    )

    _MHC_PRE_SIGNATURES = frozenset(
        {
            format_signature(
                residual=dense_tensor_format(torch.bfloat16),
                fn=dense_tensor_format(torch.float32),
                hc_scale=dense_tensor_format(torch.float32),
                hc_base=dense_tensor_format(torch.float32),
            )
        }
    )
    # Decode-sized batches: one CTA per token mixes the streams after the
    # split-K projection. Up to 256 rows it beats the separate projection,
    # reduction and RMSNorm kernels; larger batches take the prefill kernel.
    _MHC_PRE_DECODE_TRAITS = {
        "num_tokens_max": frozenset({256}),
        # The FP8 groups and the projection's K tiles; one CTA keeps a row
        # of up to 8192 values in registers.
        "hidden_size_align": frozenset({128}),
        "hidden_size_max": frozenset({8192}),
        "buffer_offsets_fit_int32": frozenset({True}),
        "hc_mult": frozenset({4}),
    }

    @register_kernel(
        "residual",
        "mhc_pre",
        name="gluon_mhc_pre_decode_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=_MHC_PRE_SIGNATURES,
        traits=_MHC_PRE_DECODE_TRAITS,
        priority=Priority.SPECIALIZED,
    )
    def gluon_mhc_pre_decode_gfx950(
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
        norm_weight: torch.Tensor | None,
        norm_eps: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the GFX950 split-K projection, then the per-token coefficients,
        stream collapse and optional RMSNorm in a second launch."""
        return _mhc_pre_decode_impl(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            norm_weight,
            norm_eps,
            quantize=False,
        )

    @register_kernel(
        "residual",
        "mhc_pre_fp8_group128",
        name="gluon_mhc_pre_decode_fp8_group128_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=_MHC_PRE_SIGNATURES,
        traits=_MHC_PRE_DECODE_TRAITS,
        priority=Priority.SPECIALIZED,
    )
    def gluon_mhc_pre_decode_fp8_group128_gfx950(
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``gluon_mhc_pre_decode_gfx950`` with RMSNorm whose second launch also
        writes the layer input's group-128 E4M3 codes and FP32 scales."""
        return _mhc_pre_decode_impl(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            norm_weight,
            norm_eps,
            quantize=True,
        )

    @register_kernel(
        "residual",
        "mhc_pre",
        name="gluon_mhc_prefill_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    residual=dense_tensor_format(torch.bfloat16),
                    fn=dense_tensor_format(torch.float32),
                    hc_scale=dense_tensor_format(torch.float32),
                    hc_base=dense_tensor_format(torch.float32),
                )
            }
        ),
        traits={
            "num_tokens_min": frozenset({257}),
            "buffer_offsets_fit_int32": frozenset({True}),
            "hc_mult": frozenset({4}),
            "hidden_size": frozenset({4096, 7168}),
            "sinkhorn_iters": frozenset({20}),
        },
        priority=Priority.SPECIALIZED - 1,
    )
    def gluon_mhc_prefill_gfx950(
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
        norm_weight: torch.Tensor | None,
        norm_eps: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the complete GFX950 four-stream Gluon prefill operation."""
        return _mhc_prefill_impl(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
        )


if current_platform().is_amd:
    from tokenspeed_kernel_amd._scratch import set_scratch_region
    from tokenspeed_kernel_amd.ops.gfx950.hyperconnection import (
        launch_gluon_hyperconnection_mix_gfx950,
        launch_gluon_hyperconnection_mix_up_prefill_gfx950,
        supports_gluon_hyperconnection_mix_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.mhc import (
        SHIFTED_DECODE_MAX_TOKENS,
        SHIFTED_MIN_TOKENS,
        launch_gluon_mhc_apply_pre_gfx950,
        launch_gluon_mhc_mixes_gfx950,
        launch_gluon_mhc_post_gfx950,
        launch_gluon_mhc_shifted_post_pre_norm_gfx950,
        prepare_gluon_mhc_shifted_weight_gfx950,
        set_mega_mhc_counters_region,
    )

    add_state_region_setter(set_mega_mhc_counters_region)
    # The hyper-connection mix's cached workspaces.
    add_state_region_setter(set_scratch_region)

    _GFX950 = CapabilityRequirement(
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
        vendors=frozenset({"amd"}),
    )

    @register_kernel(
        "residual",
        "mhc_mixes",
        name="gluon_mhc_mixes_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=frozenset(
            {format_signature(residual=dense_tensor_format(torch.bfloat16))}
        ),
        traits={
            "buffer_offsets_fit_int32": frozenset({True}),
            # The projection tiles K = 4 * hidden_size by 64.
            "hidden_size": frozenset({4096, 5120, 6144, 7168, 8192}),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_mhc_mixes_gfx950(
        residual, weight, scale, base, rms_eps, hc_eps, sinkhorn_iters
    ):
        """Run the single-pass GFX950 hc=4 mixes projection and reduction."""
        return launch_gluon_mhc_mixes_gfx950(
            residual, weight, scale, base, rms_eps, hc_eps, sinkhorn_iters
        )

    @register_kernel(
        "residual",
        "mhc_post",
        name="gluon_mhc_post_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=frozenset(
            {
                format_signature(
                    hidden_states=dense_tensor_format(torch.bfloat16),
                    residual=dense_tensor_format(torch.bfloat16),
                    post=dense_tensor_format(torch.float32),
                    comb=dense_tensor_format(torch.float32),
                )
            }
        ),
        traits={
            "buffer_offsets_fit_int32": frozenset({True}),
            "hc_mult": frozenset({4}),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_mhc_post_gfx950(
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        """Run the vectorized GFX950 hc=4 post-mapping."""
        return launch_gluon_mhc_post_gfx950(hidden_states, residual, post, comb)

    @register_kernel(
        "residual",
        "mhc_apply_pre",
        name="gluon_mhc_apply_pre_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=frozenset(
            {
                format_signature(
                    residual=dense_tensor_format(torch.bfloat16),
                    pre=dense_tensor_format(torch.float32),
                )
            }
        ),
        traits={
            "buffer_offsets_fit_int32": frozenset({True}),
            "fused_norm": frozenset({False, True}),
            "hc_mult": frozenset({4}),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_mhc_apply_pre_gfx950(
        residual: torch.Tensor,
        pre: torch.Tensor,
        *,
        norm_weight: torch.Tensor | None,
        norm_eps: float | None,
    ) -> torch.Tensor:
        """Collapse four streams with ``pre`` and optional fused RMSNorm."""
        return launch_gluon_mhc_apply_pre_gfx950(
            residual, pre, norm_weight=norm_weight, norm_eps=norm_eps, quantize=False
        )

    @register_kernel(
        "residual",
        "mhc_apply_pre_fp8_group32",
        name="gluon_mhc_apply_pre_fp8_group32_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=frozenset(
            {
                format_signature(
                    residual=dense_tensor_format(torch.bfloat16),
                    pre=dense_tensor_format(torch.float32),
                )
            }
        ),
        traits={
            "buffer_offsets_fit_int32": frozenset({True}),
            "hc_mult": frozenset({4}),
            "scale_layout": frozenset({"canonical"}),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_mhc_apply_pre_fp8_group32_gfx950(
        residual, pre, norm_weight, norm_eps, *, scale_layout: str
    ):
        """Collapse four streams with RMSNorm and emit group-32 E4M3 codes."""
        if scale_layout != "canonical":
            raise ValueError(
                f"gluon_mhc_apply_pre_fp8_group32_gfx950 requires canonical scales, "
                f"got {scale_layout!r}"
            )
        return launch_gluon_mhc_apply_pre_gfx950(
            residual, pre, norm_weight=norm_weight, norm_eps=norm_eps, quantize=True
        )

    # The prepared BF16 weight terms select these kernels; the FP32 weight
    # selects the CUDA ones.
    _SHIFTED_SIGNATURE = format_signature(
        residual=dense_tensor_format(torch.bfloat16),
        weight=dense_tensor_format(torch.bfloat16),
    )
    _SHIFTED_TRAITS = {
        "buffer_offsets_fit_int32": frozenset({True}),
        "hc_mult": frozenset({4}),
    }

    def _shifted_post_pre_norm_gfx950(
        hidden_states,
        residual,
        pre,
        post,
        comb,
        weight_terms,
        scale,
        base,
        rms_eps,
        hc_eps,
        sinkhorn_iters,
        norm_weight,
        norm_eps,
        quantize,
    ):
        tokens, hidden = hidden_states.shape
        # Declined batches and shapes fall back to the unfused path.
        if (
            SHIFTED_DECODE_MAX_TOKENS < tokens < SHIFTED_MIN_TOKENS
            or hidden == 0
            or hidden % 128
            or weight_terms.shape != (4, 24, 4 * hidden)
            or not weight_terms.is_contiguous()
        ):
            return None
        return launch_gluon_mhc_shifted_post_pre_norm_gfx950(
            hidden_states,
            residual,
            pre,
            post,
            comb,
            weight_terms,
            scale,
            base,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            norm_weight,
            norm_eps,
            quantize,
        )

    @register_kernel(
        "residual",
        "mhc_shifted_post_pre_norm",
        name="gluon_mhc_shifted_post_pre_norm_gfx950",
        solution="gluon",
        features={"canonical_mhc_boundary"},
        capability=_GFX950,
        signatures=frozenset({_SHIFTED_SIGNATURE}),
        traits=_SHIFTED_TRAITS,
        priority=Priority.SPECIALIZED,
    )
    def gluon_mhc_shifted_post_pre_norm_gfx950(
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        pre: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        weight_terms: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        rms_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> tuple[torch.Tensor, ...] | None:
        """Fuse the hc=4 post, shifted input RMSNorm and next mixes.

        Returns None for more than SHIFTED_DECODE_MAX_TOKENS and fewer than
        SHIFTED_MIN_TOKENS rows, where the unfused path is faster.

        Args:
            hidden_states: BF16 sublayer output ``[T, H]``.
            residual: BF16 residual streams before that sublayer ``[T, 4, H]``.
            pre: FP32 previous pre-mix ``[T, 4]``.
            post: FP32 sublayer output mix ``[T, 4]``.
            comb: FP32 residual mix ``[T, 4, 4]``.
            weight_terms: BF16 weight terms ``[2, 24, 4 * H]`` from
                ``prepare_mhc_shifted_weight``.
            scale: FP32 next pre/post/combination scales ``[3]``.
            base: FP32 next mixing biases ``[24]``.
            rms_eps: Epsilon of the next mixes' RMS normalization.
            hc_eps: Epsilon of the pre-mix and Sinkhorn normalization.
            sinkhorn_iters: Positive number of Sinkhorn iterations.
            norm_weight: BF16 input RMSNorm weight ``[H]``.
            norm_eps: Input RMSNorm epsilon.

        Returns:
            The tuple of the new BF16 residual ``[T, 4, H]``, the BF16 normalized
            input ``[T, H]``, and the FP32 next pre ``[T, 4]``, post ``[T, 4]``
            and combination ``[T, 4, 4]``, or None as above.
        """
        return _shifted_post_pre_norm_gfx950(
            hidden_states,
            residual,
            pre,
            post,
            comb,
            weight_terms,
            scale,
            base,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            norm_weight,
            norm_eps,
            False,
        )

    @register_kernel(
        "residual",
        "mhc_shifted_post_pre_norm_quantize_fp8",
        name="gluon_mhc_shifted_post_pre_norm_quantize_fp8_gfx950",
        solution="gluon",
        features={"canonical_mhc_boundary"},
        capability=_GFX950,
        signatures=frozenset({_SHIFTED_SIGNATURE}),
        traits=_SHIFTED_TRAITS,
        priority=Priority.SPECIALIZED,
    )
    def gluon_mhc_shifted_post_pre_norm_quantize_fp8_gfx950(
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        pre: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        weight_terms: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        rms_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
        norm_weight: torch.Tensor,
        norm_eps: float,
    ) -> tuple[torch.Tensor, ...] | None:
        """The shifted boundary, also returning group-32 E4M3 codes and scales.

        Returns None for more than SHIFTED_DECODE_MAX_TOKENS and fewer than
        SHIFTED_MIN_TOKENS rows.

        Args:
            hidden_states: BF16 sublayer output ``[T, H]``.
            residual: BF16 residual streams before that sublayer ``[T, 4, H]``.
            pre: FP32 previous pre-mix ``[T, 4]``.
            post: FP32 sublayer output mix ``[T, 4]``.
            comb: FP32 residual mix ``[T, 4, 4]``.
            weight_terms: BF16 weight terms ``[2, 24, 4 * H]`` from
                ``prepare_mhc_shifted_weight``.
            scale: FP32 next pre/post/combination scales ``[3]``.
            base: FP32 next mixing biases ``[24]``.
            rms_eps: Epsilon of the next mixes' RMS normalization.
            hc_eps: Epsilon of the pre-mix and Sinkhorn normalization.
            sinkhorn_iters: Positive number of Sinkhorn iterations.
            norm_weight: BF16 input RMSNorm weight ``[H]``.
            norm_eps: Input RMSNorm epsilon.

        Returns:
            The seven-element tuple of the five outputs of
            ``gluon_mhc_shifted_post_pre_norm_gfx950``, then the E4M3 codes
            ``[T, H]`` and the uint8 UE8M0 scales ``[T, H // 32]``, or None as above.
        """
        return _shifted_post_pre_norm_gfx950(
            hidden_states,
            residual,
            pre,
            post,
            comb,
            weight_terms,
            scale,
            base,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            norm_weight,
            norm_eps,
            True,
        )

    @register_kernel(
        "residual",
        "mhc_shifted_weight",
        name="gluon_mhc_shifted_weight_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=frozenset(
            {format_signature(weight=dense_tensor_format(torch.float32))}
        ),
        priority=Priority.SPECIALIZED,
    )
    def gluon_mhc_shifted_weight_gfx950(
        weight: torch.Tensor,
    ) -> torch.Tensor | None:
        """Split an FP32 mixer into the GFX950 shifted boundary's BF16 terms.

        Args:
            weight: Contiguous FP32 CUDA mixing projection ``[24, 4 * H]``,
                with H a positive multiple of 128.

        Returns:
            The BF16 weight terms ``[4, 24, 4 * H]``, or None for mixers the
            shifted kernels do not serve.
        """
        if not (
            weight.is_cuda
            and weight.dim() == 2
            and weight.shape[0] == 24
            and weight.shape[1] > 0
            # 4 * H with H % 128 == 0.
            and weight.shape[1] % 512 == 0
            and weight.is_contiguous()
        ):
            return None
        return prepare_gluon_mhc_shifted_weight_gfx950(weight)

    @register_kernel(
        "residual",
        "hyperconnection_mix",
        name="gluon_hyperconnection_mix_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=format_signatures(
            ("normalized", "projection_weight", "up_weight"),
            "dense",
            {torch.bfloat16, torch.float16},
        ),
        traits={
            "hc_count": frozenset({4}),
            # Qwen3.8-Flash-Next and Qwen4-35B-A3B.
            "hidden_size": frozenset({2048, 2560}),
            "lowrank": frozenset({256, 320}),
            "contiguous": frozenset({True}),
            "deterministic": frozenset({False, True}),
            "weights_independent": frozenset({False, True}),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_hyperconnection_mix_gfx950(
        normalized: torch.Tensor,
        projection_weight: torch.Tensor,
        up_weight: torch.Tensor,
        hc_count: int,
        hidden_size: int,
        lowrank: int,
        projection_rows: int,
        projection_scale: float,
        weights_independent: bool,
        packed_up_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Mix through the split-K decode launches or the prefill up projection.

        Batches the split-K pair serves (``supports_gluon_hyperconnection_mix_gfx950``:
        up to 192 rows, and up to 256 rows while the down launch stays within
        its workgroup bound) run the split-K down projection and the gated
        up projection. Larger batches, where the weights are no longer the
        dominant traffic, keep the down projection a GEMM with its scale/SiLU
        epilogue and fuse the up projection with the gated branch sum, so the
        ``[rows, hc_count * hidden_size]`` gate never reaches memory.

        ``weights_independent`` only matters to PDL producers, which GFX950
        does not have; the result is deterministic either way.
        """
        del weights_independent
        rows = normalized.shape[0]
        if supports_gluon_hyperconnection_mix_gfx950(
            rows, hc_count, hidden_size, lowrank
        ):
            return launch_gluon_hyperconnection_mix_gfx950(
                normalized,
                projection_weight,
                up_weight,
                hc_count,
                hidden_size,
                lowrank,
                projection_rows,
                projection_scale,
            )
        # Model loading aligns the GEMM output width; drop only the padding.
        projected = F.linear(normalized, projection_weight)[:, :projection_rows]
        activated, inject = _launch_projection_epilogue(
            projected, lowrank, hc_count, projection_scale
        )
        mixed = launch_gluon_hyperconnection_mix_up_prefill_gfx950(
            activated, up_weight, normalized, hc_count, hidden_size, lowrank
        )
        return mixed, inject


if current_platform().is_amd:
    from tokenspeed_kernel_amd.ops.gfx1250.mhc import (
        launch_gluon_mhc_apply_pre_gfx1250,
        launch_gluon_mhc_mixes_gfx1250,
        launch_gluon_mhc_mixes_reduce_gfx1250,
        launch_gluon_mhc_post_gfx1250,
        use_gluon_mhc_mixes_project_gfx1250,
    )

    _GFX1250 = CapabilityRequirement(
        min_arch_version=ArchVersion(12, 5),
        max_arch_version=ArchVersion(12, 5),
        vendors=frozenset({"amd"}),
    )

    @register_kernel(
        "residual",
        "mhc_pre",
        name="gluon_mhc_pre_gfx1250",
        solution="gluon",
        capability=_GFX1250,
        signatures=frozenset(
            {
                format_signature(
                    residual=dense_tensor_format(torch.bfloat16),
                    fn=dense_tensor_format(torch.float32),
                    hc_scale=dense_tensor_format(torch.float32),
                    hc_base=dense_tensor_format(torch.float32),
                )
            }
        ),
        traits={"hc_mult": frozenset({4})},
        priority=Priority.SPECIALIZED,
    )
    def gluon_mhc_pre_gfx1250(
        residual: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        rms_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
        norm_weight: torch.Tensor | None,
        norm_eps: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the hc=4 mixes and stream collapse on GFX1250 Gluon.

        The plain collapse stays on the portable kernel, which is as fast and
        keeps its rounding; a fused RMSNorm uses the Gluon collapse.
        """
        if (norm_weight is None) != (norm_eps is None):
            raise ValueError("norm_weight and norm_eps must be provided together")
        hidden_size = residual.shape[-1]
        if residual.is_contiguous() and use_gluon_mhc_mixes_project_gfx1250(
            4 * hidden_size
        ):
            outer_shape = residual.shape[:-2]
            flat = residual.view(-1, 4, hidden_size)
            pre, post, comb = launch_gluon_mhc_mixes_gfx1250(
                flat, fn, hc_scale, hc_base, rms_eps, hc_eps, sinkhorn_iters
            )
            if norm_weight is not None:
                layer_input = launch_gluon_mhc_apply_pre_gfx1250(
                    flat, pre, norm_weight, norm_eps, quantize=False
                )
            else:
                layer_input = residual.new_empty((flat.shape[0], hidden_size))
                if flat.shape[0]:
                    _mhc_pre_layer_triton_kernel[
                        (flat.shape[0], (hidden_size + 1023) // 1024)
                    ](
                        pre,
                        flat,
                        layer_input,
                        hidden_size=hidden_size,
                        hc_mult=4,
                        block_h=1024,
                        num_warps=4,
                    )
            return (
                layer_input.view(*outer_shape, hidden_size),
                post.view(*outer_shape, 4, 1),
                comb.view(*outer_shape, 4, 4),
            )
        return _mhc_pre_impl(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            _mhc_prenorm_gemm_triton,
            norm_weight,
            norm_eps,
            pre_mix_impl=launch_gluon_mhc_mixes_reduce_gfx1250,
        )

    @register_kernel(
        "residual",
        "mhc_mixes",
        name="gluon_mhc_mixes_gfx1250",
        solution="gluon",
        capability=_GFX1250,
        signatures=frozenset(
            {format_signature(residual=dense_tensor_format(torch.bfloat16))}
        ),
        priority=Priority.SPECIALIZED,
    )
    def gluon_mhc_mixes_gfx1250(
        residual: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        rms_eps: float,
        hc_eps: float,
        sinkhorn_iters: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the hc=4 prenorm projection and reduction on GFX1250 Gluon."""
        if use_gluon_mhc_mixes_project_gfx1250(4 * residual.shape[-1]):
            return launch_gluon_mhc_mixes_gfx1250(
                residual, weight, scale, base, rms_eps, hc_eps, sinkhorn_iters
            )
        return _mhc_mixes_impl(
            residual,
            weight,
            scale,
            base,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            _mhc_prenorm_gemm_triton,
            launch_gluon_mhc_mixes_reduce_gfx1250,
        )

    @register_kernel(
        "residual",
        "mhc_apply_pre_fp8_group32",
        name="gluon_mhc_apply_pre_fp8_group32_gfx1250",
        solution="gluon",
        capability=_GFX1250,
        signatures=frozenset(
            {
                format_signature(
                    residual=dense_tensor_format(torch.bfloat16),
                    pre=dense_tensor_format(torch.float32),
                )
            }
        ),
        traits={
            "buffer_offsets_fit_int32": frozenset({True}),
            "hc_mult": frozenset({4}),
            "scale_layout": frozenset({"canonical"}),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_mhc_apply_pre_fp8_group32_gfx1250(
        residual, pre, norm_weight, norm_eps, *, scale_layout: str
    ):
        """Collapse four streams with RMSNorm and emit group-32 E4M3 codes."""
        if scale_layout != "canonical":
            raise ValueError(
                f"gluon_mhc_apply_pre_fp8_group32_gfx1250 requires canonical scales, "
                f"got {scale_layout!r}"
            )
        return launch_gluon_mhc_apply_pre_gfx1250(
            residual, pre, norm_weight, norm_eps, quantize=True
        )

    @register_kernel(
        "residual",
        "mhc_apply_pre",
        name="gluon_mhc_apply_pre_gfx1250",
        solution="gluon",
        capability=_GFX1250,
        signatures=frozenset(
            {
                format_signature(
                    residual=dense_tensor_format(torch.bfloat16),
                    pre=dense_tensor_format(torch.float32),
                )
            }
        ),
        traits={
            "buffer_offsets_fit_int32": frozenset({True}),
            # The portable plain collapse is as fast.
            "fused_norm": frozenset({True}),
            "hc_mult": frozenset({4}),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_mhc_apply_pre_gfx1250(
        residual: torch.Tensor,
        pre: torch.Tensor,
        *,
        norm_weight: torch.Tensor | None,
        norm_eps: float | None,
    ) -> torch.Tensor:
        """Collapse four streams with ``pre`` and optional fused RMSNorm."""
        return launch_gluon_mhc_apply_pre_gfx1250(
            residual, pre, norm_weight, norm_eps, quantize=False
        )

    @register_kernel(
        "residual",
        "mhc_post",
        name="gluon_mhc_post_gfx1250",
        solution="gluon",
        capability=_GFX1250,
        signatures=frozenset(
            {
                format_signature(
                    hidden_states=dense_tensor_format(torch.bfloat16),
                    residual=dense_tensor_format(torch.bfloat16),
                    post=dense_tensor_format(torch.float32),
                    comb=dense_tensor_format(torch.float32),
                )
            }
        ),
        traits={
            "buffer_offsets_fit_int32": frozenset({True}),
            "hc_mult": frozenset({4}),
            # The portable kernel's smaller tiles are faster for decode.
            "num_tokens_min": frozenset({257}),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_mhc_post_gfx1250(
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        """Run the vectorized GFX1250 hc=4 post-mapping."""
        return launch_gluon_mhc_post_gfx1250(hidden_states, residual, post, comb)


if current_platform().is_amd:
    _GFX1151 = CapabilityRequirement(
        min_arch_version=ArchVersion(11, 5),
        max_arch_version=ArchVersion(11, 5),
        vendors=frozenset({"amd"}),
    )

    @register_kernel(
        "residual",
        "hyperconnection_mix",
        name="gluon_hyperconnection_mix_gfx1151",
        solution="gluon",
        capability=_GFX1151,
        signatures=format_signatures(
            ("normalized", "projection_weight", "up_weight"), "dense", {torch.bfloat16}
        ),
        traits={
            "num_tokens": frozenset(range(1, 17)),
            "hc_count": frozenset({4}),
            "hidden_size": frozenset({2048}),
            "lowrank": frozenset({256}),
            "contiguous": frozenset({True}),
            "fused_tma_aligned": frozenset({True}),
            "deterministic": frozenset({False}),
            "weights_independent": frozenset({False, True}),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_hyperconnection_mix_gfx1151(
        normalized: torch.Tensor,
        projection_weight: torch.Tensor,
        up_weight: torch.Tensor,
        hc_count: int,
        hidden_size: int,
        lowrank: int,
        projection_rows: int,
        projection_scale: float,
        weights_independent: bool,
        packed_up_weight: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Preserve down and inject numerics and fuse the BF16 gate with mixing."""
        if (
            not _GFX1151.satisfied_by(current_platform())
            or torch.are_deterministic_algorithms_enabled()
            or (hc_count, hidden_size, lowrank) != (4, 2048, 256)
            or not 1 <= normalized.shape[0] <= 16
            or any(
                not t.is_contiguous() or t.dtype != torch.bfloat16 or t.data_ptr() % 16
                for t in (normalized, projection_weight, up_weight)
            )
        ):
            raise ValueError("Unsupported gfx1151 hyperconnection mix")
        from tokenspeed_kernel_amd.ops.gfx1151.residual import (
            launch_gluon_hyperconnection_mix_gfx1151,
        )

        projected = F.linear(normalized, projection_weight)[:, :projection_rows]
        activated, inject = _launch_projection_epilogue(
            projected, lowrank, hc_count, projection_scale
        )
        return (
            launch_gluon_hyperconnection_mix_gfx1151(activated, up_weight, normalized),
            inject,
        )
