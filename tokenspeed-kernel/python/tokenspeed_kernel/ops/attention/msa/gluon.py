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

import torch
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import (
    MXFP8_BLOCK_SCALE,
    NVFP4_BLOCK_SCALE,
    dense_tensor_format,
    format_signature,
    tensor_format,
)


@register_kernel(
    "attention",
    "msa_decode_scores",
    name="gluon_msa_nvfp4_decode_scores_gfx950",
    solution="gluon",
    capability=CapabilityRequirement(
        vendors=frozenset({"amd"}),
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
    ),
    signatures=frozenset(
        {
            format_signature(
                index_q=dense_tensor_format(torch.bfloat16),
                index_k_cache=tensor_format(
                    "nvfp4", torch.uint8, scale=NVFP4_BLOCK_SCALE
                ),
            )
        }
    ),
    traits={"index_head_dim": frozenset({128})},
    priority=Priority.SPECIALIZED,
)
def gluon_msa_nvfp4_decode_scores_gfx950(
    index_q: torch.Tensor,
    index_k_cache: torch.Tensor,
    scores: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    decode_query_len: int,
    scale: float,
    init_blocks: int,
    local_blocks: int,
) -> None:
    """Convert NVFP4 keys in registers and score with gfx950 BF16 MFMA."""
    from tokenspeed_kernel_amd.ops.gfx950.attention.msa.indexer import (
        launch_gluon_msa_nvfp4_decode_scores_gfx950,
    )

    # A fixed grid keeps graph capture independent of live context lengths.
    # 256 splits is the measured setting for the long-context verify workload.
    launch_gluon_msa_nvfp4_decode_scores_gfx950(
        index_q,
        index_k_cache,
        scores,
        block_table,
        seq_lens,
        decode_query_len=decode_query_len,
        scale=scale,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        chunks=256,
    )


@register_kernel(
    "attention",
    "msa_store_mxfp4_index",
    name="gluon_msa_mxfp4_store_gfx950",
    solution="gluon",
    capability=CapabilityRequirement(
        vendors=frozenset({"amd"}),
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
    ),
    signatures=frozenset(
        {
            format_signature(
                index_k=dense_tensor_format(torch.bfloat16),
                index_k_cache=tensor_format(
                    "mxfp4", torch.uint8, scale=MXFP8_BLOCK_SCALE
                ),
            )
        }
    ),
    traits={"index_head_dim": frozenset({128})},
    priority=Priority.SPECIALIZED,
)
def gluon_msa_mxfp4_store_gfx950(index_k, index_k_cache, slot_mapping):
    from tokenspeed_kernel_amd.ops.gfx950.attention.msa.mxfp4 import (
        launch_gluon_msa_mxfp4_store_gfx950,
    )

    launch_gluon_msa_mxfp4_store_gfx950(index_k, index_k_cache, slot_mapping)


@register_kernel(
    "attention",
    "msa_decode_scores",
    name="gluon_msa_mxfp4_decode_scores_gfx950",
    solution="gluon",
    capability=CapabilityRequirement(
        vendors=frozenset({"amd"}),
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
    ),
    signatures=frozenset(
        {
            format_signature(
                index_q=dense_tensor_format(torch.bfloat16),
                index_k_cache=tensor_format(
                    "mxfp4", torch.uint8, scale=MXFP8_BLOCK_SCALE
                ),
            )
        }
    ),
    traits={"index_head_dim": frozenset({128})},
    priority=Priority.SPECIALIZED,
)
def gluon_msa_mxfp4_decode_scores_gfx950(
    index_q,
    index_k_cache,
    scores,
    block_table,
    seq_lens,
    *,
    decode_query_len,
    scale,
    init_blocks,
    local_blocks,
):
    from tokenspeed_kernel_amd.ops.gfx950.attention.msa.mxfp4 import (
        launch_gluon_msa_mxfp4_decode_scores_gfx950,
    )

    launch_gluon_msa_mxfp4_decode_scores_gfx950(
        index_q,
        index_k_cache,
        scores,
        block_table,
        seq_lens,
        decode_query_len=decode_query_len,
        scale=scale,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        chunks=256,
    )
