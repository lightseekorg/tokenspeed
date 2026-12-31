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

"""Triton sampling kernel entry points."""

from tokenspeed_kernel.ops.sampling.triton.common import (
    TOP_K_DISABLED,
    gather_and_expand_scalars,
)
from tokenspeed_kernel.ops.sampling.triton.domino_pool import (
    domino_merge_pool,
    domino_shard_pool,
)
from tokenspeed_kernel.ops.sampling.triton.domino_rollout import (
    domino_context_attention,
    domino_correction,
    domino_project,
    domino_score,
    domino_slot_attention,
    domino_start_streams,
    domino_take_best,
)
from tokenspeed_kernel.ops.sampling.triton.draft_prob_verify import (
    chain_verify_draft_probs,
    target_probs_from_pools,
    tree_verify_coins,
)
from tokenspeed_kernel.ops.sampling.triton.draft_tree import (
    draft_tree_expand,
    draft_tree_finalize,
    load_tree_ancestry,
)
from tokenspeed_kernel.ops.sampling.triton.dspark_block import (
    dspark_block_candidate_tiles,
    dspark_block_greedy_ascend,
    dspark_block_greedy_ascend_prefers_step_major,
    dspark_block_greedy_ascend_supported,
    dspark_block_greedy_resolve,
    dspark_block_greedy_step,
    dspark_markov_shard_logits,
    verify_chain_greedy_triton,
)
from tokenspeed_kernel.ops.sampling.triton.dspark_markov import (
    DsparkMarkovSampleWorkspace,
    dspark_markov_sample_workspace,
    triton_dspark_markov_softmax,
    triton_dspark_markov_softmax_inplace,
    triton_dspark_probs_sample_direct,
    triton_dspark_probs_scatter_and_sample,
    triton_dspark_probs_scatter_filtered,
)
from tokenspeed_kernel.ops.sampling.triton.generic import (
    gumbel_sample_from_pools_generic,
)
from tokenspeed_kernel.ops.sampling.triton.gumbel import (
    gumbel_sample_from_pools,
    gumbel_sample_from_pools_compact,
    gumbel_scratch_shape,
)
from tokenspeed_kernel.ops.sampling.triton.large_vocab_softmax import (
    triton_large_vocab_softmax,
    triton_large_vocab_softmax_deferred,
    triton_sparse_large_vocab_softmax,
)
from tokenspeed_kernel.ops.sampling.triton.logprob_topk import logprob_topk
from tokenspeed_kernel.ops.sampling.triton.logprobs import selected_token_logprobs
from tokenspeed_kernel.ops.sampling.triton.min_p import (
    gumbel_sample_min_p_from_pools,
    gumbel_sample_min_p_from_pools_parallel,
)
from tokenspeed_kernel.ops.sampling.triton.penalties import (
    accumulate_counts_inplace,
    apply_penalties_logit_bias_inplace,
)
from tokenspeed_kernel.ops.sampling.triton.probability import min_p_renorm_prob
from tokenspeed_kernel.ops.sampling.triton.rejection import (
    DRAFT_SAMPLE_OFFSET_SALT,
    block_verify_coins_from_pools,
    verify_rows_no_filter_from_pools,
    verify_rows_no_filter_scratch_shape,
)
from tokenspeed_kernel.ops.sampling.triton.softmax import softmax_row_stats
from tokenspeed_kernel.ops.sampling.triton.spec_path import (
    CanonicalSparseWalkWorkspace,
    canonical_sparse_walk_workspace,
    dflash2_sample_path,
    dflash2_sample_path_canonical,
    dflash2_sample_step,
)
from tokenspeed_kernel.ops.sampling.triton.topk_topp import (
    _QRITA_PERCENTILE_TO_STD_TABLE,
    gumbel_sample_top_k_top_p_from_candidates,
    gumbel_sample_top_k_top_p_from_pools,
    gumbel_sample_top_k_top_p_qrita_from_pools,
    verify_rows_top_k_top_p_from_candidates,
    verify_rows_top_k_top_p_from_pools,
)
from tokenspeed_kernel.ops.sampling.triton.topp import (
    gumbel_sample_top_p_parallel_from_pools,
)
from tokenspeed_kernel.ops.sampling.triton.tree_verify import verify_tree
from tokenspeed_kernel.ops.sampling.triton.verify import (
    verify_chain_row_decisions,
    verify_chain_target_sampled,
)

__all__ = [
    "_QRITA_PERCENTILE_TO_STD_TABLE",
    "chain_verify_draft_probs",
    "softmax_row_stats",
    "target_probs_from_pools",
    "tree_verify_coins",
    "gather_and_expand_scalars",
    "gumbel_sample_from_pools",
    "gumbel_sample_from_pools_compact",
    "gumbel_scratch_shape",
    "gumbel_sample_min_p_from_pools",
    "gumbel_sample_min_p_from_pools_parallel",
    "gumbel_sample_from_pools_generic",
    "gumbel_sample_top_p_parallel_from_pools",
    "gumbel_sample_top_k_top_p_from_candidates",
    "gumbel_sample_top_k_top_p_from_pools",
    "gumbel_sample_top_k_top_p_qrita_from_pools",
    "TOP_K_DISABLED",
    "CanonicalSparseWalkWorkspace",
    "DRAFT_SAMPLE_OFFSET_SALT",
    "block_verify_coins_from_pools",
    "canonical_sparse_walk_workspace",
    "dflash2_sample_path",
    "dflash2_sample_path_canonical",
    "dflash2_sample_step",
    "domino_context_attention",
    "domino_correction",
    "domino_merge_pool",
    "domino_project",
    "domino_score",
    "domino_shard_pool",
    "domino_slot_attention",
    "domino_start_streams",
    "domino_take_best",
    "dspark_block_candidate_tiles",
    "dspark_block_greedy_ascend",
    "dspark_block_greedy_ascend_prefers_step_major",
    "dspark_block_greedy_ascend_supported",
    "dspark_block_greedy_resolve",
    "dspark_block_greedy_step",
    "dspark_markov_shard_logits",
    "verify_chain_greedy_triton",
    "DsparkMarkovSampleWorkspace",
    "dspark_markov_sample_workspace",
    "triton_dspark_markov_softmax",
    "triton_dspark_markov_softmax_inplace",
    "triton_dspark_probs_sample_direct",
    "triton_dspark_probs_scatter_and_sample",
    "triton_dspark_probs_scatter_filtered",
    "triton_large_vocab_softmax",
    "triton_large_vocab_softmax_deferred",
    "triton_sparse_large_vocab_softmax",
    "min_p_renorm_prob",
    "apply_penalties_logit_bias_inplace",
    "accumulate_counts_inplace",
    "selected_token_logprobs",
    "verify_chain_row_decisions",
    "verify_chain_target_sampled",
    "verify_rows_no_filter_from_pools",
    "verify_rows_no_filter_scratch_shape",
    "verify_rows_top_k_top_p_from_candidates",
    "verify_rows_top_k_top_p_from_pools",
    "draft_tree_expand",
    "draft_tree_finalize",
    "logprob_topk",
    "load_tree_ancestry",
    "verify_tree",
]
