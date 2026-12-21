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

"""Paged MXFP4 scoring for Kimi's six-token causal verification."""

import torch
from tokenspeed_kernel.ops.attention.dsa import MXFP4_INDEX_QUERY_FORMAT
from tokenspeed_kernel.ops.attention.dsa._triton.topk import mxfp4_scoring_weights
from tokenspeed_kernel.ops.attention.dsa.deep_gemm import _check_out
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from tokenspeed_kernel.thirdparty.cuda.throwaway_decode import module

_PLATFORM = current_platform()
_CAPABILITY = CapabilityRequirement(
    min_arch_version=ArchVersion(10, 0),
    max_arch_version=ArchVersion(10, 3),
    vendors=frozenset({"nvidia"}),
)

if _CAPABILITY.satisfied_by(_PLATFORM):

    @register_kernel(
        "attention",
        "dsa_decode_topk",
        name="cuda_throwaway_dsa_decode_topk_mxfp4",
        solution="cuda_throwaway",
        capability=_CAPABILITY,
        signatures=frozenset(
            format_signature(
                q=MXFP4_INDEX_QUERY_FORMAT, weights=dense_tensor_format(dtype)
            )
            for dtype in (torch.bfloat16, torch.float32)
        ),
        traits={
            "head_dim": frozenset({128}),
            "index_heads": frozenset({32}),
            "index_k_format": frozenset({"mxfp4"}),
            "index_k_layout": frozenset({"packed"}),
            "logits_dtype": frozenset({torch.bfloat16}),
            "q_len": frozenset({6}),
            "page_size": frozenset({64}),
            "topk": frozenset({2048}),
        },
        priority=Priority.PORTABLE - 1,
    )
    def cuda_throwaway_dsa_decode_topk_mxfp4(
        q,
        weights,
        seq_lens,
        block_table,
        *,
        logits_dtype,
        page_size,
        topk,
        softmax_scale,
        q_scales,
        index_k_cache,
        index_k_format,
        q_len_per_req,
        seq_lens_2d,
        plan,
        out,
        lens_out,
    ):
        """Return physical slots and lengths for each row of a six-token verify.

        Q and the paged K plane contain packed MXFP4 codes. Query scale words
        are separate. The request lengths determine causal bounds directly,
        so this scorer needs no per-row DeepGEMM scheduling metadata.
        """
        out, lens_out = _check_out(
            out, lens_out, tokens=q.shape[0], topk=topk, device=q.device
        )
        if q.shape[0] == 0:
            return out, lens_out
        width = block_table.shape[1] * page_size
        if width < topk:
            raise ValueError("The page table must hold at least topk keys")
        folded = mxfp4_scoring_weights(weights, softmax_scale, logits_dtype)
        kernels = module()
        scores = torch.empty((q.shape[0], width), device=q.device, dtype=logits_dtype)
        kernels.paged_scores(
            q,
            q_scales,
            index_k_cache,
            folded,
            seq_lens,
            block_table,
            scores,
            _PLATFORM.sm_count,
        )
        kernels.select_slots(
            scores, seq_lens, block_table, out, lens_out, _PLATFORM.sm_count
        )
        return out, lens_out
