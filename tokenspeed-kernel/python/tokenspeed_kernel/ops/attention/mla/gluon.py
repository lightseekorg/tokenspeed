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

"""Registration shims for AMD Gluon MLA attention kernels."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.embedding.triton import (
    MLARopeSetKVBufferLaunch,
    launch_mla_rope_set_kv_buffer,
)
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import traits_problem_filter
from tokenspeed_kernel.signature import (
    dense_tensor_format,
    format_signature,
    format_signatures,
)
from tokenspeed_kernel.workspace import zeroed_state

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.dcp_value import (
        GluonDcpValueTail,
    )

if current_platform().is_amd:
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.decode import (
        gluon_mla_decode_bf16xfp8_gfx950 as _mla_decode_bf16xfp8_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.decode import (
        gluon_mla_decode_fp8xfp8_gfx950 as _mla_decode_fp8xfp8_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.decode import (
        launch_gluon_mla_decode_bf16xbf16_gfx950_bh16_multiblock as _mla_decode_bf16xbf16_bh16_multiblock_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.decode import (
        launch_gluon_mla_decode_bf16xbf16_gfx950_bh16bn64 as _mla_decode_bf16xbf16_bh16bn64_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.decode import (
        launch_gluon_mla_decode_bf16xbf16_gfx950_bh64 as _mla_decode_bf16xbf16_bh64_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.decode import (
        launch_gluon_mla_decode_bf16xbf16_gfx950_bh64_small as _mla_decode_bf16xbf16_bh64_small_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.decode import (
        launch_gluon_mla_decode_fp8_query_blocks_gfx950 as _mla_decode_fp8_query_blocks_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.decode import (
        launch_gluon_mla_decode_projected_value_gfx950 as _mla_decode_projected_value_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.decode import (
        launch_gluon_mla_decode_query_rows_gfx950 as _mla_decode_query_rows_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.extend import (
        launch_gluon_mla_extend_gfx950 as _mla_extend_gfx950_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.normalize_project_query import (
        launch_gluon_mla_normalize_project_query_gfx950 as _mla_normalize_project_query_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.prefill import (
        launch_gluon_mla_prefill_gfx950 as _mla_prefill_gfx950_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.prefill_8wave import (
        launch_gluon_mla_prefill_8wave_gfx950 as _mla_prefill_8wave_gfx950_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla.project_value import (
        launch_gluon_mla_project_value_gfx950 as _mla_project_value_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.heads import (
        MLAWriteFold,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.heads import (
        launch_gluon_bmm_a16w16_heads_gfx950 as _heads_bmm_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (
        gluon_grouped_mm_a16w16_decode_num_counters_gfx950 as _grouped_decode_counters,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (
        launch_gluon_grouped_mm_a16w16_decode_gfx950 as _grouped_decode_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import (
        supports_gluon_grouped_mm_a16w16_decode_gfx950 as _supports_grouped_decode,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mla.decode import (
        launch_gluon_mla_decode_gfx1250 as _mla_decode_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mla.decode import (
        launch_gluon_mla_decode_projected_value_gfx1250 as _mla_decode_projected_value_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mla.decode import (
        launch_gluon_mla_decode_query_blocks_gfx1250 as _mla_decode_query_blocks_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mla.decode import (
        launch_gluon_mla_decode_query_blocks_projected_value_gfx1250 as _mla_decode_query_blocks_projected_value_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mla.extend import (
        launch_gluon_mla_extend_gfx1250 as _mla_extend_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mla.normalize_project_query import (
        launch_gluon_mla_normalize_project_query_gfx1250 as _mla_normalize_project_query_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mla.prefill import (
        launch_gluon_mla_prefill_gfx1250 as _mla_prefill_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mla.project_value import (
        launch_gluon_grouped_mla_project_value_gfx1250 as _grouped_mla_project_value_gfx1250_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mla.project_value import (
        launch_gluon_mla_project_value_gfx1250 as _mla_project_value_gfx1250_impl,
    )

    @register_kernel(
        "attention",
        "mla_decode_with_kvcache",
        name="gluon_mla_decode_bf16xbf16_gfx950_bh16bn64",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "kv_cache"),
            "dense",
            {torch.bfloat16},
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": frozenset({1}),
            "num_q_heads": frozenset(range(1, 17)),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "sliding_window": frozenset({False}),
        },
    )
    def gluon_mla_decode_bf16xbf16_gfx950_bh16bn64(*args, **kwargs):
        return _mla_decode_bf16xbf16_bh16bn64_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_decode_with_kvcache",
        name="gluon_mla_decode_bf16xbf16_gfx950_bh16_multiblock",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "kv_cache"),
            "dense",
            {torch.bfloat16},
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "batch_size": frozenset({1}),
            "q_len": frozenset({1}),
            "num_q_heads": frozenset({64}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "sliding_window": frozenset({False}),
        },
    )
    def gluon_mla_decode_bf16xbf16_gfx950_bh16_multiblock(*args, **kwargs):
        return _mla_decode_bf16xbf16_bh16_multiblock_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_decode_with_kvcache",
        name="gluon_mla_decode_bf16xbf16_gfx950_bh64_small",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "kv_cache"),
            "dense",
            {torch.bfloat16},
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "batch_size": frozenset({2, 4}),
            "q_len": frozenset({1}),
            "num_q_heads": frozenset({64}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "sliding_window": frozenset({False}),
        },
    )
    def gluon_mla_decode_bf16xbf16_gfx950_bh64_small(*args, **kwargs):
        return _mla_decode_bf16xbf16_bh64_small_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_decode_with_kvcache",
        name="gluon_mla_decode_bf16xfp8_gfx950_bh16bn128",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            format_signature(
                q=dense_tensor_format(q_dtype),
                kv_cache=dense_tensor_format(kv_dtype),
            )
            for q_dtype, kv_dtype in (
                (torch.bfloat16, torch.float8_e4m3fn),
                (torch.bfloat16, torch.float8_e5m2),
            )
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": frozenset({1}),
            "num_q_heads": frozenset(range(1, 17)),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "sliding_window": frozenset({False}),
        },
    )
    def gluon_mla_decode_bf16xfp8_gfx950_bh16bn128(*args, **kwargs):
        return _mla_decode_bf16xfp8_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_decode_with_kvcache",
        name="gluon_mla_decode_fp8xfp8_gfx950_bh16bn128",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.float8_e4m3fn),
                    kv_cache=dense_tensor_format(torch.float8_e4m3fn),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": frozenset({1}),
            "num_q_heads": frozenset(range(1, 17)),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "sliding_window": frozenset({False}),
        },
    )
    def gluon_mla_decode_fp8xfp8_gfx950_bh16bn128(*args, **kwargs):
        return _mla_decode_fp8xfp8_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_decode_with_kvcache",
        name="gluon_mla_decode_fp8_query_blocks_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(("q", "kv_cache"), "dense", {torch.float8_e4m3fn}),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": frozenset(range(2, 17)),
            "page_size": frozenset({64, 128, 256}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "sliding_window": frozenset({False}),
            "block_on_query_axis": frozenset({True}),
            "noncausal_block_size": frozenset({1}),
        },
    )
    def gluon_mla_decode_fp8_query_blocks_gfx950(*args, **kwargs):
        return _mla_decode_fp8_query_blocks_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_decode_query_rows",
        name="gluon_mla_decode_query_rows_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            format_signature(
                q=dense_tensor_format(q_dtype),
                kv_cache=dense_tensor_format(kv_dtype),
            )
            for q_dtype, kv_dtype in (
                (torch.bfloat16, torch.float8_e4m3fn),
                (torch.bfloat16, torch.float8_e5m2),
                (torch.float8_e4m3fn, torch.float8_e4m3fn),
            )
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": frozenset(range(1, 17)),
            "page_size": frozenset({64}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "return_lse": frozenset({False, True}),
        },
    )
    def gluon_mla_decode_query_rows_gfx950(*args, **kwargs):
        return _mla_decode_query_rows_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_decode_projected_value",
        name="gluon_mla_decode_projected_value_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.float8_e4m3fn),
                    kv_cache=dense_tensor_format(torch.float8_e4m3fn),
                    value_weight=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.bfloat16),
                ),
                format_signature(
                    q=dense_tensor_format(torch.float8_e5m2),
                    kv_cache=dense_tensor_format(torch.float8_e5m2),
                    value_weight=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.bfloat16),
                ),
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "batch_size": frozenset({1, 2, 4}),
            "q_len": frozenset({1}),
            "num_q_heads": frozenset({12, 16}),
            "value_head_dim": frozenset({128}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "gate_kind": frozenset({"none", "sigmoid"}),
            "logit_cap": frozenset({False}),
        },
    )
    def gluon_mla_decode_projected_value_gfx950(*args, **kwargs):
        return _mla_decode_projected_value_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_project_value",
        name="gluon_mla_project_value_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    attention=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "batch_size": frozenset({1, 2, 4}),
            "num_q_heads": frozenset({12, 16}),
            "value_head_dim": frozenset({128}),
            "kv_lora_rank": frozenset({512}),
            "gate_kind": frozenset({"none", "sigmoid"}),
            "inputs_contiguous": frozenset({True}),
        },
    )
    def gluon_mla_project_value_gfx950(*args, **kwargs):
        return _mla_project_value_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_project_value_fp8",
        name="gluon_mla_project_value_fp8_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    attention=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.float8_e4m3fn),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            # The per-head GEMM's measured (N, K): GLM-5.3's w_vc.
            "value_head_dim": frozenset({256}),
            "kv_lora_rank": frozenset({512}),
            "weight_k_major": frozenset({True}),
        },
    )
    def gluon_mla_project_value_fp8_gfx950(
        *,
        attention: torch.Tensor,
        weight: torch.Tensor,
        codes_out: torch.Tensor,
        scales_out: torch.Tensor,
    ) -> None:
        """The per-head GEMM with its token-group quantizing epilogue: E4M3
        codes and FP32 scales bit for bit as the quantizer writes them for
        the BF16 projection, which is never materialized."""
        batch, heads, _ = attention.shape
        _heads_bmm_impl(
            attention,
            weight,
            codes_out.view(batch, heads, weight.shape[2]),
            scales=scales_out,
            quant_group=128,
            mla_write=None,
        )

    # Past this many token-heads the absorbing prologue absorbs in the
    # per-head GEMM, writing the query's absorbed part directly in its dtype.
    # The GEMM and the one-launch Triton write tie at 512 rows of 16 heads and
    # 1024 of 8 (GLM-5.3, NoPE, FP8 cache); past that the GEMM gains with the
    # row count over bmm then the assembling prologue, which writes the BF16
    # absorbed query and reads it back.
    _ABSORB_PROLOGUE_GEMM_MIN_TOKEN_HEADS = 8192

    def _absorbs_in_heads_gemm(num_tokens: int, num_q_heads: int) -> bool:
        return num_tokens * num_q_heads > _ABSORB_PROLOGUE_GEMM_MIN_TOKEN_HEADS

    @register_kernel(
        "attention",
        "mla_absorb_prologue",
        name="gluon_mla_absorb_prologue_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    query=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        # Ahead of the one-launch Triton write wherever both take the rows.
        priority=Priority.SPECIALIZED + 1,
        traits={
            # The per-head GEMM's measured (N, K): GLM-5.3's w_kc.
            "qk_nope_head_dim": frozenset({192}),
            "kv_lora_rank": frozenset({512}),
            # Every GEMM lane moves 16 bytes of a row or a K-major weight column.
            "inputs_aligned": frozenset({True}),
            "rotary": frozenset({False, True}),
            "weight_k_major": frozenset({True}),
            "problem_filter": frozenset(
                {
                    traits_problem_filter(
                        _absorbs_in_heads_gemm, "num_tokens", "num_q_heads"
                    )
                }
            ),
        },
    )
    def gluon_mla_absorb_prologue_gfx950(
        *,
        launch: MLARopeSetKVBufferLaunch,
        q_nope: torch.Tensor,
        w_kc: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        """The per-head GEMM absorbing ``q_nope`` into ``out``, which for a
        NoPE write also makes ``launch``'s RoPE part and latent rows
        (``MLAWriteFold``) with the Triton prologue's store conversions and
        clamp; a rotary write runs the prologue's own launch beside it."""
        if launch.constexprs["APPLY_ROPE"]:
            # The rotation keeps the prologue's own launch, whose FMA
            # rounding the per-head GEMM does not reproduce.
            _heads_bmm_impl(
                q_nope, w_kc, out, scales=None, quant_group=0, mla_write=None
            )
            launch_mla_rope_set_kv_buffer(launch, enable_pdl=False)
            return
        # mla_rope_set_kv_buffer_args' leading arguments are the write's
        # tensors; its write mask follows the token count (args[10]).
        q_rope, k_nope, k_rope, q_rope_out, kv_buffer, loc = launch.args[:6]
        _heads_bmm_impl(
            q_nope,
            w_kc,
            out,
            scales=None,
            quant_group=0,
            mla_write=MLAWriteFold(
                q_pe=q_rope,
                query_rope=q_rope_out,
                k_nope=k_nope,
                k_rope=k_rope,
                kv_buffer=kv_buffer,
                loc=loc,
                write_mask=launch.args[10],
                sanitize=launch.constexprs["SANITIZE"],
                max_finite=launch.constexprs["MAX_FINITE"],
            ),
        )

    @register_kernel(
        "attention",
        "mla_project_value",
        name="gluon_grouped_mla_project_value_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    attention=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "num_q_heads": frozenset({12}),
            "value_head_dim": frozenset({128}),
            "kv_lora_rank": frozenset({512}),
            "gate_kind": frozenset({"none", "sigmoid"}),
            "weight_k_major": frozenset({True}),
        },
    )
    def gluon_grouped_mla_project_value_gfx950(
        *,
        attention: torch.Tensor,
        weight: torch.Tensor,
        gate: torch.Tensor | None,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """One grouped decode GEMM over the heads, the gate in its epilogue.

        Fall back to torch.bmm then sigmoid_mul for row counts without a
        measured config and for unaligned attention rows.
        """
        batch, heads, latent = attention.shape
        value = weight.shape[2]
        out_view = out.view(batch, heads, value)
        if (
            _supports_grouped_decode(batch, heads, value, latent)
            and attention.stride(2) == 1
            and attention.stride(0) % 8 == 0
            and attention.stride(1) % 8 == 0
            and attention.data_ptr() % 16 == 0
        ):
            counters = zeroed_state(
                _grouped_decode_counters(batch, heads, value, latent),
                dtype=torch.int32,
                device=attention.device,
            )
            _grouped_decode_impl(
                attention,
                weight.transpose(1, 2),
                counters,
                False,
                out=out_view,
                gate=None if gate is None else gate.view(batch, heads, value),
            )
            return out
        torch.bmm(attention.transpose(0, 1), weight, out=out_view.transpose(0, 1))
        if gate is not None:
            from tokenspeed_kernel.ops.activation.triton import sigmoid_mul

            sigmoid_mul(out, gate)
        return out

    @register_kernel(
        "attention",
        "mla_normalize_project_query",
        name="gluon_mla_normalize_project_query_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    query=dense_tensor_format(torch.bfloat16),
                    kv=dense_tensor_format(torch.bfloat16),
                    projection_weight=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.bfloat16),
                ),
                format_signature(
                    query=dense_tensor_format(torch.bfloat16),
                    kv=dense_tensor_format(torch.bfloat16),
                    projection_weight=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.bfloat16),
                    tail_out=dense_tensor_format(torch.bfloat16),
                ),
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "num_tokens": frozenset({1}),
            "query_width": frozenset({1536}),
            "kv_width": frozenset({512}),
            "output_width": frozenset({2304, 3072}),
            "output_prefix_width": frozenset({128, 2304, 3072}),
            "output_tail_width": frozenset({0, 64}),
            "inputs_contiguous": frozenset({True}),
            "outputs_inner_contiguous": frozenset({True}),
            "split_output": frozenset({False, True}),
        },
    )
    def gluon_mla_normalize_project_query_gfx950(*args, **kwargs):
        return _mla_normalize_project_query_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_normalize_project_query",
        name="gluon_mla_normalize_project_query_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    query=dense_tensor_format(torch.bfloat16),
                    kv=dense_tensor_format(torch.bfloat16),
                    projection_weight=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.bfloat16),
                ),
                format_signature(
                    query=dense_tensor_format(torch.bfloat16),
                    kv=dense_tensor_format(torch.bfloat16),
                    projection_weight=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.bfloat16),
                    tail_out=dense_tensor_format(torch.bfloat16),
                ),
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "num_tokens": frozenset({1}),
            "query_width": frozenset({1536}),
            "kv_width": frozenset({512}),
            "output_width": frozenset({2304, 3072}),
            "output_prefix_width": frozenset({128, 2304, 3072}),
            "output_tail_width": frozenset({0, 64}),
            "inputs_contiguous": frozenset({True}),
            "outputs_inner_contiguous": frozenset({True}),
            "split_output": frozenset({False, True}),
        },
    )
    def gluon_mla_normalize_project_query_gfx1250(*args, **kwargs):
        return _mla_normalize_project_query_gfx1250_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_decode_with_kvcache",
        name="gluon_mla_decode_bf16xbf16_gfx950_bh64",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "kv_cache"),
            "dense",
            {torch.bfloat16},
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "batch_size_align": frozenset({64}),
            "q_len": frozenset({1}),
            "num_q_heads": frozenset({64, 128}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "sliding_window": frozenset({False}),
        },
    )
    def gluon_mla_decode_bf16xbf16_gfx950_bh64(*args, **kwargs):
        return _mla_decode_bf16xbf16_bh64_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_decode_with_kvcache",
        name="gluon_mla_decode_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "kv_cache"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": frozenset({1}),
            "num_q_heads": frozenset(range(1, 129)),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "sliding_window": frozenset({False}),
        },
    )
    def gluon_mla_decode_gfx1250(*args, **kwargs):
        return _mla_decode_gfx1250_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_decode_with_kvcache",
        name="gluon_mla_decode_query_blocks_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "kv_cache"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": frozenset(range(2, 17)),
            "num_q_heads": frozenset(range(1, 129)),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "sliding_window": frozenset({False}),
            "block_on_query_axis": frozenset({True}),
            "noncausal_block_size": frozenset({1}),
        },
    )
    def gluon_mla_decode_query_blocks_gfx1250(*args, **kwargs):
        return _mla_decode_query_blocks_gfx1250_impl(*args, **kwargs)

    # A block draft's windowed attention, causal or over the whole block,
    # handed over on the query axis: one page-table row and block-end length
    # per request.
    @register_kernel(
        "attention",
        "mla_decode_with_kvcache",
        name="gluon_mla_window_decode_query_blocks_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "kv_cache"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "q_len": frozenset(range(2, 17)),
            "num_q_heads": frozenset(range(1, 129)),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
            "sliding_window": frozenset({True}),
            "block_on_query_axis": frozenset({True}),
            "noncausal_block_size": frozenset(range(1, 17)),
        },
    )
    def gluon_mla_window_decode_query_blocks_gfx1250(*args, **kwargs):
        return _mla_decode_query_blocks_gfx1250_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_decode_projected_value",
        name="gluon_mla_decode_projected_value_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.float8_e4m3fn),
                    kv_cache=dense_tensor_format(torch.float8_e4m3fn),
                    value_weight=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.bfloat16),
                ),
                format_signature(
                    q=dense_tensor_format(torch.float8_e5m2),
                    kv_cache=dense_tensor_format(torch.float8_e5m2),
                    value_weight=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.bfloat16),
                ),
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "batch_size": frozenset({1, 2, 4, 8}),
            "q_len": frozenset({1}),
            "num_q_heads": frozenset({12, 16}),
            "value_head_dim": frozenset({128}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "gate_kind": frozenset({"none", "sigmoid"}),
            "logit_cap": frozenset({False}),
        },
    )
    def gluon_mla_decode_projected_value_gfx1250(*args, **kwargs):
        return _mla_decode_projected_value_gfx1250_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_decode_projected_value",
        name="gluon_mla_decode_query_blocks_projected_value_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    q=dense_tensor_format(torch.float8_e4m3fn),
                    kv_cache=dense_tensor_format(torch.float8_e4m3fn),
                    value_weight=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.bfloat16),
                ),
                format_signature(
                    q=dense_tensor_format(torch.float8_e5m2),
                    kv_cache=dense_tensor_format(torch.float8_e5m2),
                    value_weight=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.bfloat16),
                ),
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            # Every (token, head) row reloads its value-weight slice, so past
            # 16 rows the batched projection GEMM wins.
            "batch_size": frozenset({1, 2, 3, 4}),
            "q_len": frozenset({2, 3, 4}),
            "num_q_heads": frozenset(range(1, 129)),
            "value_head_dim": frozenset({128}),
            "qk_nope_head_dim": frozenset({128}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "gate_kind": frozenset({"none", "sigmoid"}),
            "logit_cap": frozenset({False}),
            "sliding_window": frozenset({False}),
            "block_on_query_axis": frozenset({True}),
            "noncausal_block_size": frozenset({1}),
        },
    )
    def gluon_mla_decode_query_blocks_projected_value_gfx1250(*, q, **kwargs):
        counters = zeroed_state(
            q.shape[0] * q.shape[1] * q.shape[2], dtype=torch.int32, device=q.device
        )
        return _mla_decode_query_blocks_projected_value_gfx1250_impl(
            q=q, counters=counters, **kwargs
        )

    @register_kernel(
        "attention",
        "mla_project_value",
        name="gluon_mla_project_value_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    attention=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "batch_size": frozenset({1, 2, 4, 8}),
            "num_q_heads": frozenset({12, 16}),
            "value_head_dim": frozenset({128}),
            "kv_lora_rank": frozenset({512}),
            "gate_kind": frozenset({"none", "sigmoid"}),
            "inputs_contiguous": frozenset({True}),
        },
    )
    def gluon_mla_project_value_gfx1250(*args, **kwargs):
        return _mla_project_value_gfx1250_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_project_value",
        name="gluon_mla_project_value_k_major_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    attention=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "batch_size": frozenset(range(1, 129)),
            "num_q_heads": frozenset({12, 16}),
            "value_head_dim": frozenset({128}),
            "kv_lora_rank": frozenset({512}),
            "gate_kind": frozenset({"none", "sigmoid"}),
            "weight_k_major": frozenset({True}),
        },
    )
    def gluon_mla_project_value_k_major_gfx1250(
        *,
        attention: torch.Tensor,
        weight: torch.Tensor,
        gate: torch.Tensor | None,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """The projection reading K-major ``w_vc`` in place.

        A strided gate row is read in place; attention or a gate without a
        unit inner stride is made contiguous first.
        """
        if gate is not None and gate.stride(-1) != 1:
            gate = gate.contiguous()
        return _mla_project_value_gfx1250_impl(
            attention.contiguous(), weight, gate=gate, out=out
        )

    # Past this many rows an ungated projection runs faster as torch.bmm.
    _GROUPED_PROJECT_VALUE_GFX1250_MAX_UNGATED_ROWS = 2048

    @register_kernel(
        "attention",
        "mla_project_value",
        name="gluon_grouped_mla_project_value_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            {
                format_signature(
                    attention=dense_tensor_format(torch.bfloat16),
                    weight=dense_tensor_format(torch.bfloat16),
                    out=dense_tensor_format(torch.bfloat16),
                )
            }
        ),
        priority=Priority.SPECIALIZED + 1,
        traits={
            # 96: every head of a KVP group of eight that projects first.
            "num_q_heads": frozenset({12, 16, 96}),
            "value_head_dim": frozenset({128}),
            "kv_lora_rank": frozenset({512}),
            "gate_kind": frozenset({"none", "sigmoid"}),
            "weight_k_major": frozenset({True}),
        },
    )
    def gluon_grouped_mla_project_value_gfx1250(
        *,
        attention: torch.Tensor,
        weight: torch.Tensor,
        gate: torch.Tensor | None,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """One grouped WMMA launch over the heads, the gate in its epilogue.

        Reads K-major ``w_vc`` and a strided gate row in place; a gate without
        a unit inner stride is made contiguous first. Ungated batches past
        ``_GROUPED_PROJECT_VALUE_GFX1250_MAX_UNGATED_ROWS`` rows run torch.bmm
        into the output instead.
        """
        batch, heads, _ = attention.shape
        if gate is None and batch > _GROUPED_PROJECT_VALUE_GFX1250_MAX_UNGATED_ROWS:
            torch.bmm(
                attention.transpose(0, 1),
                weight,
                out=out.view(batch, heads, -1).transpose(0, 1),
            )
            return out
        if gate is not None and gate.stride(-1) != 1:
            gate = gate.contiguous()
        return _grouped_mla_project_value_gfx1250_impl(
            attention, weight, gate=gate, out=out
        )

    @register_kernel(
        "attention",
        "mla_extend_with_kvcache",
        name="gluon_mla_extend_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "kv_cache"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        priority=Priority.SPECIALIZED,
        traits={
            # Absorbed attention wins only for short cached extends; longer
            # queries should use expanded prefix replay.
            "max_seqlen_q": frozenset(range(1, 257)),
            "num_q_heads": frozenset(range(1, 129)),
            "qk_nope_head_dim": frozenset({128}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "is_causal": frozenset({True}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False}),
        },
    )
    def gluon_mla_extend_gfx1250(*args, **kwargs):
        return _mla_extend_gfx1250_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_extend_with_kvcache",
        name="gluon_mla_extend_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=frozenset(
            format_signature(
                q=dense_tensor_format(q_dtype),
                kv_cache=dense_tensor_format(torch.float8_e4m3fn),
            )
            for q_dtype in (torch.float8_e4m3fn, torch.bfloat16)
        ),
        priority=Priority.SPECIALIZED,
        traits={
            # Absorbed extend spends 512 + 576 MACs per (query, key) pair and
            # head; prefix replay spends 192 + 128 plus a one-off expansion of
            # every prefix token to per-head K/V. Absorbed wins below roughly
            # 200 query tokens at this kernel's FP8 throughput.
            "max_seqlen_q": frozenset(range(1, 257)),
            "num_q_heads": frozenset(range(1, 129)),
            "qk_nope_head_dim": frozenset({128}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "is_causal": frozenset({True}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False}),
        },
    )
    def gluon_mla_extend_gfx950(*args, **kwargs):
        return _mla_extend_gfx950_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_extend_with_kvcache",
        name="gluon_mla_extend_bf16_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(("q", "kv_cache"), "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
        traits={
            # Same cost model as the FP8-cache kernel, at the BF16 kernel's
            # lower (register-bound) throughput.
            "max_seqlen_q": frozenset(range(1, 17)),
            "num_q_heads": frozenset(range(1, 129)),
            "qk_nope_head_dim": frozenset({128}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "is_causal": frozenset({True}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False}),
        },
    )
    def gluon_mla_extend_bf16_gfx950(*args, **kwargs):
        return _mla_extend_gfx950_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_prefill",
        name="gluon_mla_prefill_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "k", "v"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({192}),
            "value_head_dim": frozenset({128}),
            "is_causal": frozenset({False, True}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
        },
    )
    def gluon_mla_prefill_gfx950(*args, **kwargs):
        return _mla_prefill_gfx950_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_prefill",
        name="gluon_mla_prefill_8wave_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        # Registered for FP8 only for now. gluon_mla_prefill_gfx950 covers
        # 16-bit inputs; measure and register support for 16-bit if needs arise.
        signatures=format_signatures(
            ("q", "k", "v"),
            "dense",
            {torch.float8_e4m3fn, torch.float8_e5m2},
        ),
        # Preferred over gluon_mla_prefill_gfx950 wherever both apply.
        priority=Priority.SPECIALIZED + 1,
        # For FP8 both kernels cover 256 query rows per block, so the 8-wave
        # pipeline wins once each sequence has enough keys to pay off
        # refilling it for every block. The threshold comes from cold-cache
        # measurements of Kimi-K3 prefill shapes. mla_prefill_traits rounds
        # avg_kv_len down to a power of two, so keep this minimum one too.
        traits={
            "avg_kv_len_min": frozenset({1024}),
            "head_dim": frozenset({192}),
            "value_head_dim": frozenset({128}),
            "is_causal": frozenset({False, True}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
        },
    )
    def gluon_mla_prefill_8wave_gfx950(*args, **kwargs):
        return _mla_prefill_8wave_gfx950_impl(*args, **kwargs)

    @register_kernel(
        "attention",
        "mla_prefill",
        name="gluon_mla_prefill_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "k", "v"),
            "dense",
            {
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
            },
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({192}),
            "value_head_dim": frozenset({128}),
            "is_causal": frozenset({False, True}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
        },
    )
    def gluon_mla_prefill_gfx1250(*args, **kwargs):
        return _mla_prefill_gfx1250_impl(*args, **kwargs)


def create_gluon_dcp_value_tail(
    group: torch.distributed.ProcessGroup,
    device: torch.device,
    *,
    heads: int,
    rows: int,
    eligible: bool,
) -> GluonDcpValueTail | None:
    """Collectively build a KVP group's gfx950 decode value tail, or None.

    The tail (``GluonDcpValueTail``) merges the eight ranks' partials of this
    rank's ``heads`` heads and projects them through ``W_UV`` in one launch,
    projecting each source before the merge. Every rank of the group calls
    this at the same program point, before graph capture and before the KV
    cache is sized; every refusal is voted on, so all ranks get a tail or
    None.

    Args:
        group: CPU (gloo) process group over eight ranks.
        device: This rank's device, with its index.
        heads: Local query heads per rank, equal on every rank.
        rows: Most decode rows of one call, equal on every rank.
        eligible: The caller's own verdict for this rank, voted on with the rest.

    Returns:
        The tail, or None on every rank.
    """
    import torch.distributed as dist

    local_ok = (
        eligible
        and current_platform().is_cdna4
        and device.type == "cuda"
        and group.size() == 8
        and 0 < heads
        and 0 < rows
    )
    if local_ok:
        # Imported before the vote: a rank failing after it would strand its peers.
        try:
            from tokenspeed_kernel_amd.ops.gfx950.attention.mla.dcp_value import (
                GluonDcpValueTail,
                dcp_value_tail_supported,
            )
        except Exception as exc:  # noqa: BLE001 - local failure is voted on
            logger.warning(
                f"gluon dcp value tail: kernel module import failed: {exc!r}"
            )
            local_ok = False
        else:
            local_ok = dcp_value_tail_supported(heads, rows)
    votes = torch.tensor([int(local_ok), heads, -heads, rows, -rows], dtype=torch.int64)
    dist.all_reduce(votes, op=dist.ReduceOp.MIN, group=group)
    ok, low_heads, high_heads, low_rows, high_rows = votes.tolist()
    if ok and (low_heads != -high_heads or low_rows != -high_rows):
        raise ValueError(
            "gluon dcp value tail: heads or rows differ across ranks "
            f"{dist.get_process_group_ranks(group)}"
        )
    if not ok:
        return None
    return GluonDcpValueTail(
        group,
        dist.get_group_rank(group, dist.get_rank()),
        device,
        heads=heads,
        max_rows=rows,
    )


def gluon_dcp_combine_project_supported(
    records: torch.Tensor,
    weight: torch.Tensor,
    gate: torch.Tensor | None,
    out: torch.Tensor,
) -> bool:
    """Whether :func:`gluon_dcp_combine_project` serves these operands: on
    CDNA5, received BF16 records of 512-wide latents, a k-major ``[heads,
    512, 128]`` weight and contiguous BF16 output rows. Host values only."""
    if not current_platform().is_cdna5:
        return False
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mla.dcp_combine_project import (
        gluon_dcp_combine_project_supported_gfx1250,
    )

    return gluon_dcp_combine_project_supported_gfx1250(records, weight, gate, out)


def gluon_dcp_combine_project(
    records: torch.Tensor,
    weight: torch.Tensor,
    *,
    gate: torch.Tensor | None,
    out: torch.Tensor,
) -> torch.Tensor:
    """``mla_project_value`` of the BF16 rows ``combine_dcp_attention_partials``
    merges from ``records`` (BF16 partials, no sink) in one launch, bit for
    bit the grouped gfx1250 projection that ``mla_project_value`` runs on
    them; for operands :func:`gluon_dcp_combine_project_supported` takes.
    Returns ``out``."""
    from tokenspeed_kernel_amd.ops.gfx1250.attention.mla.dcp_combine_project import (
        launch_gluon_dcp_combine_project_gfx1250,
    )

    return launch_gluon_dcp_combine_project_gfx1250(records, weight, gate=gate, out=out)
