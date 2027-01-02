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

"""Sonic exposes node draws only. Reject trees before sampler warmup."""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(
    est_time=5,
    suite="runtime-1gpu",
    disabled_on_runners=["amd-*"],
    disabled_on_runners_reason="sonic's kernels need NVIDIA's libdevice (fast_logf).",
)

from tokenspeed_kernel.platform import current_platform  # noqa: E402

from tokenspeed.runtime.layers.logits_processor import (  # noqa: E402
    LogitsProcessorOutput,
)
from tokenspeed.runtime.sampling.backends.base import (  # noqa: E402
    SamplingBackendConfig,
)
from tokenspeed.runtime.sampling.backends.sonic import (  # noqa: E402
    SonicSamplingBackend,
)
from tokenspeed.runtime.sampling.sampling_batch_info import (  # noqa: E402
    SamplingBatchInfo,
)
from tokenspeed.runtime.sampling.tree_verify import TreeVerifyBatch  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().is_nvidia),
    reason="sonic's kernels run on NVIDIA GPUs",
)

VOCAB = 1024
POOL = 8
BS = 4
# The root, two children, two grandchildren under the first child.
PARENTS = [-1, 0, 0, 1, 1]
DEPTHS = [0, 1, 1, 2, 2]
N = len(PARENTS)


def _backend(
    vocab: int = VOCAB, logprobs: bool = False, tree: bool = True
) -> SonicSamplingBackend:
    return SonicSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="per-request",
            logprob_order="torch",
            enable_output_logprobs=logprobs,
            max_bs=BS,
            max_draft_tokens_per_req=N,
            draft_tree=tree,
            max_req_pool_size=POOL,
            vocab_size=vocab,
            device="cuda",
            enable_packed_verify=False,
        )
    )


@pytest.mark.parametrize("logprobs", [False, True])
def test_sonic_tree_requires_recursive_rejection_at_startup(logprobs):
    with pytest.raises(ValueError, match="recursive tree rejection"):
        _backend(logprobs=logprobs)


@pytest.mark.parametrize("sampled", [False, True])
def test_chain_sampler_refuses_tree_before_scoring_or_updating_counts(sampled):
    from tokenspeed.runtime.sampling.tree_verify import DraftTreeQ

    backend = _backend(tree=False)
    slots = torch.arange(1, BS + 1, device="cuda")
    counts = backend.state.decode_counts.clone()
    q = DraftTreeQ.zeros(POOL + 1, N, 2, N, "cuda") if sampled else None
    tree = TreeVerifyBatch(
        parents=torch.tensor(PARENTS, device="cuda", dtype=torch.int32).repeat(BS, 1),
        depths=torch.tensor(DEPTHS, device="cuda", dtype=torch.int32).repeat(BS, 1),
        draft_q=q,
    )
    output = LogitsProcessorOutput(
        next_token_logits=torch.zeros(BS * N, VOCAB, device="cuda")
    )
    with pytest.raises(ValueError, match="recursive tree rejection"):
        backend.verify(
            output,
            SamplingBatchInfo(req_pool_indices=slots),
            torch.zeros(BS, N, device="cuda", dtype=torch.int32),
            tree=tree,
        )
    assert torch.equal(backend.state.decode_counts, counts)
