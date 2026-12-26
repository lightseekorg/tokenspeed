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

"""Every sampling path applies top-k first, then top-p on the renormalized top-k.

Prefill rows sample() and decode rows verify(), so one request draws its first
token and its later tokens through different paths. They must share one
filter law. The row below separates the two laws FlashInfer offers:

    probs [0.5, 0.15, 0.10, 0.05 x 5], top_k=3, top_p=0.7
    top_k_first: top-3 renormalized to [0.667, 0.2, 0.133]; token 2 starts
                 at cumulative mass 0.867 >= 0.7, so it is filtered out.
    joint:       token 2 starts at full-distribution mass 0.65 < 0.7, so it
                 is kept with probability 2/15.

With 256 independently seeded rows, a path that keeps token 2 emits it with
probability 1 - (13/15)^256 (about 1 - 1e-16).
"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, suite="runtime-1gpu")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA",
)

ROWS = 256
PROBS = [0.5, 0.15, 0.10] + [0.05] * 5


def _backend(name: str, stream: str, vocab: int):
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig

    config = SamplingBackendConfig(
        synthetic_acceptance_length=None,
        sampling_stream=stream,
        logprob_order="torch",
        max_bs=ROWS,
        max_draft_tokens_per_req=1,
        max_req_pool_size=ROWS,
        vocab_size=vocab,
        device="cuda",
        enable_packed_verify=False,
    )
    if name == "flashinfer":
        from tokenspeed.runtime.sampling.backends.flashinfer import (
            FlashInferSamplingBackend as Backend,
        )
    elif name == "flashinfer_full":
        from tokenspeed.runtime.sampling.backends.flashinfer_full import (
            FlashInferFullSamplingBackend as Backend,
        )
    elif name == "triton":
        from tokenspeed.runtime.sampling.backends.triton import (
            TritonSamplingBackend as Backend,
        )
    else:
        from tokenspeed.runtime.sampling.backends.triton_full import (
            TritonFullSamplingBackend as Backend,
        )
    return Backend(config)


def _draw(name: str, stream: str, op: str, vocab: int) -> torch.Tensor:
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    backend = _backend(name, stream, vocab)
    params = []
    for i in range(ROWS):
        sp = SamplingParams(temperature=1.0, top_k=3, top_p=0.7, min_p=0.0, seed=i)
        sp.resolve_seed(f"order_{i}")
        sp.normalize(None)
        params.append(sp)
    backend.prepare_step(
        admission_ids=list(range(1, ROWS + 1)),
        request_pool_indices=list(range(ROWS)),
        sampling_params_list=params,
        num_tokens_per_req=1,
    )
    row = torch.full((vocab,), -80.0, dtype=torch.float32, device="cuda")
    row[: len(PROBS)] = torch.tensor(PROBS, device="cuda").log()
    output = LogitsProcessorOutput(next_token_logits=row.expand(ROWS, vocab).clone())
    info = SamplingBatchInfo(
        req_pool_indices=torch.arange(ROWS, dtype=torch.int64, device="cuda"),
        valid_cache_lengths=torch.arange(
            100, 100 + ROWS + 1, dtype=torch.int32, device="cuda"
        ),
        vocab_size=vocab,
        device="cuda",
    )
    if op == "sample":
        tokens, _ = backend.sample(output, info)
    else:
        candidates = torch.zeros((ROWS, 1), dtype=torch.int32, device="cuda")
        tokens, accept = backend.verify(output, info, candidates, tree=None)
        assert accept.eq(1).all()
    return tokens.view(-1)[:ROWS].cpu()


@pytest.mark.parametrize("vocab", [512, 32768], ids=["small_vocab", "fused_filter"])
@pytest.mark.parametrize("op", ["sample", "verify"])
@pytest.mark.parametrize(
    "name,stream",
    [
        ("flashinfer", "batch"),
        ("flashinfer", "per-request"),
        ("flashinfer_full", "batch"),
        ("flashinfer_full", "per-request"),
        ("triton", "batch"),
        ("triton_full", "batch"),
    ],
)
def test_top_k_filters_before_top_p(name, stream, op, vocab, monkeypatch):
    from tokenspeed.runtime.utils.env import global_server_args_dict

    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    tokens = _draw(name, stream, op, vocab)
    # Support is exactly {0, 1}: token 2 only survives the joint law.
    assert set(tokens.tolist()) == {0, 1}
