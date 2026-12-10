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

"""Ascend NPU DFlash preparation, KV scatter, and draft-sampling primitives."""

from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.registry import error_fn


def is_dflash_op_available_npu(_name: str) -> bool:
    return False


dflash_embed_and_init_residual_npu = error_fn
dflash_kv_scatter_npu = error_fn
dflash_scatter_anchor_embed_and_init_residual_npu = error_fn
dflash_swiglu_npu = error_fn
draft_local_argmax_pack_npu = error_fn
draft_reduce_and_publish_npu = error_fn
extract_draft_proposal_hidden_npu = error_fn
kda_replay_commit_slice_npu = error_fn
pack_context_taps_npu = error_fn
supports_dflash_kv_scatter_npu = error_fn
try_create_dflash_shmem_tp_owner = error_fn
write_spec_candidates_drafted_npu = error_fn

if current_platform().is_npu:
    from tokenspeed_kernel_npu.ops.dflash import (
        dflash_embed_and_init_residual_npu,
        dflash_kv_scatter_npu,
        dflash_scatter_anchor_embed_and_init_residual_npu,
        dflash_swiglu_npu,
        draft_local_argmax_pack_npu,
        draft_reduce_and_publish_npu,
        extract_draft_proposal_hidden_npu,
        is_dflash_op_available_npu,
        kda_replay_commit_slice_npu,
        pack_context_taps_npu,
        supports_dflash_kv_scatter_npu,
        try_create_dflash_shmem_tp_owner,
        write_spec_candidates_drafted_npu,
    )

__all__ = [
    "dflash_embed_and_init_residual_npu",
    "dflash_kv_scatter_npu",
    "dflash_scatter_anchor_embed_and_init_residual_npu",
    "dflash_swiglu_npu",
    "draft_local_argmax_pack_npu",
    "draft_reduce_and_publish_npu",
    "extract_draft_proposal_hidden_npu",
    "is_dflash_op_available_npu",
    "kda_replay_commit_slice_npu",
    "pack_context_taps_npu",
    "supports_dflash_kv_scatter_npu",
    "try_create_dflash_shmem_tp_owner",
    "write_spec_candidates_drafted_npu",
]
