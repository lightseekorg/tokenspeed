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

"""Stable TokenSpeed entry points for Ascend sampling kernels."""

from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.registry import ErrorClass, error_fn


def has_mega_verify_sampling() -> bool:
    return False


SamplingWorkspace = ErrorClass
accumulate_accepted_prefix_npu = error_fn
accumulate_counts_single_npu = error_fn
chain_speculative_sampling_minp_target_only = error_fn
chain_speculative_sampling_target_only = error_fn
fused_topk_topp_renorm = error_fn
gather_and_expand_scalars = error_fn
mega_verify_sampling = error_fn
min_p_renorm_prob = error_fn
nan_merge_oov_decode_npu = error_fn
prepare_sampling_scores = error_fn
prepare_sampling_scores_audited = error_fn
sample_from_probs = error_fn
supports_fused_minp_chain = error_fn
verify_chain_greedy = error_fn

if current_platform().is_npu:
    from tokenspeed_kernel_npu.ops.sampling import (
        SamplingWorkspace,
        accumulate_accepted_prefix_npu,
        accumulate_counts_single_npu,
        chain_speculative_sampling_minp_target_only,
        chain_speculative_sampling_target_only,
        fused_topk_topp_renorm,
        gather_and_expand_scalars,
        has_mega_verify_sampling,
        mega_verify_sampling,
        min_p_renorm_prob,
        nan_merge_oov_decode_npu,
        prepare_sampling_scores,
        prepare_sampling_scores_audited,
        sample_from_probs,
        supports_fused_minp_chain,
        verify_chain_greedy,
    )

__all__ = [
    "SamplingWorkspace",
    "accumulate_accepted_prefix_npu",
    "accumulate_counts_single_npu",
    "chain_speculative_sampling_minp_target_only",
    "chain_speculative_sampling_target_only",
    "fused_topk_topp_renorm",
    "gather_and_expand_scalars",
    "has_mega_verify_sampling",
    "mega_verify_sampling",
    "min_p_renorm_prob",
    "nan_merge_oov_decode_npu",
    "prepare_sampling_scores",
    "prepare_sampling_scores_audited",
    "sample_from_probs",
    "supports_fused_minp_chain",
    "verify_chain_greedy",
]
