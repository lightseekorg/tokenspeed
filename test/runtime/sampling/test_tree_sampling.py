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

"""Recursive rejection, accepted paths and target scores for draft trees."""

import pytest
import torch

from tokenspeed.runtime.execution.tree_spec import TreeSpec, TreeSpecConfig
from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.backends.flashinfer import FlashInferSamplingBackend
from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend
from tokenspeed.runtime.sampling.backends.triton import TritonSamplingBackend
from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
from tokenspeed.runtime.sampling.sampling_params import SamplingParams
from tokenspeed.runtime.sampling.tree_verify import TreeVerifyBatch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

VOCAB, POOL, BS, N = 512, 8, 3, 4
PARAMS = {
    "greedy": dict(temperature=0.0, top_k=-1, top_p=1.0),
    "top_k_top_p": dict(temperature=0.8, top_k=40, top_p=0.95),
    "top_p": dict(temperature=0.7, top_k=-1, top_p=0.9),
    "temperature": dict(temperature=1.0, top_k=-1, top_p=1.0),
}


def _config(logprobs: bool) -> SamplingBackendConfig:
    return SamplingBackendConfig(
        synthetic_acceptance_length=None,
        max_bs=BS,
        max_draft_tokens_per_req=N,
        max_req_pool_size=POOL,
        vocab_size=VOCAB,
        device="cuda",
        enable_output_logprobs=logprobs,
        draft_tree=True,
        sampling_stream="batch",
        logprob_order="torch",
        enable_packed_verify=False,
    )


def _backend(
    route: str,
    cls: type[TritonSamplingBackend | FlashInferSamplingBackend],
    logprobs: bool = False,
) -> tuple[TritonSamplingBackend | FlashInferSamplingBackend, torch.Tensor]:
    backend = cls(_config(logprobs))
    params = []
    for i in range(BS):
        sp = SamplingParams(**PARAMS[route])
        sp.resolve_seed(f"tree_{i}")
        sp.normalize(None)
        params.append(sp)
    pool = [2, 5, 7]
    backend.prepare_step(
        admission_ids=[i + 1 for i in range(BS)],
        request_pool_indices=pool,
        sampling_params_list=params,
        num_tokens_per_req=N,
    )
    return backend, torch.tensor(pool, dtype=torch.int64, device="cuda")


def _info(req, target_positions) -> SamplingBatchInfo:
    # Internal draw helpers consume target positions; runtime metadata carries
    # the preceding input frontier and derives the target position at sampling.
    return SamplingBatchInfo(
        req_pool_indices=req,
        valid_cache_lengths=target_positions - 1,
        vocab_size=VOCAB,
        device="cuda",
    )


def _tree(parent: list[int], req: torch.Tensor) -> TreeSpec:
    spec = TreeSpec(
        TreeSpecConfig(topk=2, num_steps=N - 1, num_nodes=N),
        BS,
        torch.device("cuda"),
    )
    parent_map = torch.tensor(parent, dtype=torch.int32, device="cuda").repeat(
        POOL + 1, 1
    )
    spec.load_step(
        BS, req, parent_map, torch.zeros(BS * N, dtype=torch.int64, device="cuda")
    )
    return spec


def _batch(tree: TreeSpec) -> TreeVerifyBatch:
    return TreeVerifyBatch(
        parents=tree.parent_buf[:BS], depths=tree.depth_buf[:BS], draft_q=None
    )


@pytest.mark.parametrize("route", list(PARAMS))
def test_chain_shaped_tree_verifies_like_chain(route):
    # Point targets make the accepted prefix and correction independent of
    # which random stream each verifier uses. The third proposal must fail.
    offsets = torch.arange(50, 50 + POOL + 1, dtype=torch.int32, device="cuda")
    backend, req = _backend(route, TritonSamplingBackend)
    target = torch.arange(BS * N, device="cuda").view(BS, N) + 10
    logits = torch.full((BS, N, VOCAB), -1000.0, device="cuda")
    logits.scatter_(2, target.unsqueeze(-1), 0.0)
    candidates = torch.zeros(BS, N, dtype=torch.int32, device="cuda")
    candidates[:, 1:] = target[:, :-1]
    candidates[:, -1] += 1
    recorded = torch.zeros(POOL + 1, N, VOCAB, device="cuda")
    recorded[req, :-1] = torch.nn.functional.one_hot(
        candidates[:, 1:].long(), VOCAB
    ).float()
    info = _info(req, offsets)
    info.draft_probs = recorded
    for tree in (None, _batch(_tree([-1, 0, 1, 2], req))):
        predict, lengths = backend.verify(
            LogitsProcessorOutput(next_token_logits=logits.flatten(0, 1).clone()),
            info if tree is None else _info(req, offsets),
            candidates,
            tree=tree,
        )
        assert lengths.tolist() == [3] * BS
        assert torch.equal(predict.view(BS, N)[:, :3], target[:, :3])
    assert backend.accepted_path(BS, N).tolist() == [[0, 1, 2, -1]] * BS


@pytest.mark.parametrize("route", list(PARAMS))
def test_sibling_rejection_uses_the_accepted_parents_distribution(route):
    backend, req = _backend(route, TritonSamplingBackend, logprobs=True)
    offsets = torch.arange(70, 70 + POOL + 1, dtype=torch.int32, device="cuda")
    tree = _batch(_tree([-1, 0, 0, 2], req))
    # The root rejects child 1, accepts child 2 and continues to node 3.
    # A draw from the rejected sibling would emit 29, not 13.
    candidates = torch.tensor(
        [[5, 9, 11, 13]], dtype=torch.int32, device="cuda"
    ).repeat(BS, 1)
    logits = torch.full((BS, N, VOCAB), -1000.0, device="cuda")
    logits[:, 0, 11] = logits[:, 1, 29] = logits[:, 2, 13] = 0.0
    logits[:, 3, 17:19] = torch.tensor([0.0, -0.25], device="cuda")
    raw = logits.log_softmax(-1)
    observed = []
    for _ in range(2):
        output = LogitsProcessorOutput(next_token_logits=logits.flatten(0, 1).clone())
        predict, lengths = backend.verify(
            output, _info(req, offsets), candidates, tree=tree
        )
        assert lengths.tolist() == [3] * BS
        assert backend.accepted_path(BS, N).tolist() == [[0, 2, 3, -1]] * BS
        tokens = predict.view(BS, N)[:, :3].long()
        assert tokens[:, :2].tolist() == [[11, 13]] * BS
        assert ((tokens[:, 2] == 17) | (tokens[:, 2] == 18)).all()
        expected = raw[:, [0, 2, 3]].gather(2, tokens.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(
            output.next_token_logprobs.view(BS, N)[:, :3],
            expected,
            rtol=1e-5,
            atol=1e-6,
        )
        observed.append(tokens.clone())
    assert torch.equal(*observed)


@pytest.mark.parametrize("backend_name", ["greedy", "triton", "flashinfer"])
def test_greedy_tree_verify_walks_the_argmax_with_logprobs(backend_name):
    torch.manual_seed(2)
    offsets = torch.arange(30, 30 + POOL + 1, dtype=torch.int32, device="cuda")
    logits = torch.randn(BS * N, VOCAB, device="cuda") * 3
    target = logits.argmax(-1).view(BS, N)
    if backend_name == "greedy":
        backend = GreedySamplingBackend(_config(True))
        req = torch.tensor([2, 5, 7], dtype=torch.int64, device="cuda")
    else:
        cls = (
            FlashInferSamplingBackend
            if backend_name == "flashinfer"
            else TritonSamplingBackend
        )
        backend, req = _backend("greedy", cls, logprobs=True)

    # Node 1 misses, node 2 (its sibling) matches, node 3 under node 2 matches for request 0 only.
    parent = [-1, 0, 0, 2]
    tree = _tree(parent, req)
    candidates = torch.randint(0, VOCAB, (BS, N), dtype=torch.int32, device="cuda")
    candidates[:, 1] = (target[:, 0] + 1) % VOCAB
    candidates[:, 2] = target[:, 0]
    candidates[:, 3] = (target[:, 2] + 1) % VOCAB
    candidates[0, 3] = target[0, 2]

    out = LogitsProcessorOutput(next_token_logits=logits.clone())
    predict, accept = backend.verify(
        out, _info(req, offsets), candidates, tree=_batch(tree)
    )
    path = backend.accepted_path(BS, N).cpu().tolist()

    logprobs = torch.log_softmax(logits.float(), -1)
    for b in range(BS):
        want_path, node = [0], 0
        while True:
            kids = [
                j
                for j in range(N)
                if parent[j] == node and int(candidates[b, j]) == int(target[b, node])
            ]
            if not kids:
                break
            node = kids[0]
            want_path.append(node)
        assert int(accept[b]) == len(want_path)
        assert path[b] == want_path + [-1] * (N - len(want_path))
        for d, node in enumerate(want_path):
            assert int(predict[b * N + d]) == int(target[b, node])
            torch.testing.assert_close(
                out.next_token_logprobs[b * N + d].float(),
                logprobs[b * N + node, target[b, node]],
                atol=1e-3,
                rtol=1e-3,
            )
