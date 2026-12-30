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

import copy
import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, suite="runtime-1gpu")

from tokenspeed_kernel.ops.sampling.triton import domino_merge_pool, domino_shard_pool

from tokenspeed.runtime.configs.model_config import _is_dflash2_mla
from tokenspeed.runtime.execution.drafter import dflash2_domino as domino_drafter
from tokenspeed.runtime.execution.drafter import get_drafter_impl
from tokenspeed.runtime.execution.drafter.dflash2_domino import DFlash2Domino
from tokenspeed.runtime.execution.input_buffer import InputBuffers
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.layers.dense.fp8_weight_only import quantize_fp8_weight_rows
from tokenspeed.runtime.layers.quantization.fp8_weight_only import (
    Fp8WeightOnlyConfig,
)
from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
from tokenspeed.runtime.models import dflash2_domino as domino_model
from tokenspeed.runtime.models.dflash2 import DFlash2DraftModel
from tokenspeed.runtime.models.dflash2_domino import (
    DFlash2DominoDraftModel,
    DominoCorrector,
    domino_propose,
)
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.backends.triton import TritonSamplingBackend
from tokenspeed.runtime.sampling.sampling_params import SamplingParams
from tokenspeed.runtime.utils.env import global_server_args_dict

_CUDA_ONLY = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)

_HIDDEN = 24
_WIDTH = 16
_EMB = 12
_VOCAB = 40
_EPS = 1e-5
_CORRECTOR = {
    "context_attention": True,
    "context_window": 5,
    "d_model": _WIDTH,
    "heads": 2,
    "layers": 2,
}


def test_a_corrector_draft_dispatches_to_its_runtime() -> None:
    model = DFlash2DominoDraftModel.__new__(DFlash2DominoDraftModel)
    assert get_drafter_impl("DFLASH", model) is DFlash2Domino
    config = SimpleNamespace(
        architectures=["DFlash2DominoDraftModel"],
        dflash_config={"attention_mode": "mla"},
    )
    assert _is_dflash2_mla(config, config)


def _v2_config(**overrides) -> SimpleNamespace:
    dflash_config = {
        "projector_type": "domino",
        "conditional_head": "transformer",
        "corrector": dict(_CORRECTOR),
        "emb_dim": _EMB,
        "pure_draft_prefix_len": 0,
        "shift_label": False,
    }
    dflash_config.update(overrides)
    return SimpleNamespace(
        hidden_size=_HIDDEN,
        vocab_size=_VOCAB,
        rms_norm_eps=_EPS,
        dflash_config=dflash_config,
    )


def _build_draft(config) -> DFlash2DominoDraftModel:
    """The v2 draft's own modules on a stand-in backbone."""

    def backbone_init(self, **kwargs) -> None:
        torch.nn.Module.__init__(self)
        self.config = kwargs["config"]
        self.fc = torch.nn.Linear(1, 1, bias=False)

    with mock.patch.object(DFlash2DraftModel, "__init__", backbone_init):
        return DFlash2DominoDraftModel(config, mapping=None)


def test_the_draft_names_its_corrector_weights_as_the_checkpoint_does() -> None:
    draft = _build_draft(_v2_config())
    expected = {
        "corrector.input_hidden.weight": (_WIDTH, _HIDDEN),
        "corrector.input_token.weight": (_WIDTH, _HIDDEN),
        "corrector.output_norm.weight": (_WIDTH,),
        "embed_proj.0.weight": (_EMB, _HIDDEN + _WIDTH),
        "embed_proj.2.weight": (_VOCAB, _EMB),
    }
    for layer in range(2):
        block = f"corrector.blocks.{layer}."
        expected.update(
            {
                block + "cross_kv.weight": (2 * _WIDTH, _HIDDEN),
                block + "cross_norm.weight": (_WIDTH,),
                block + "cross_out.weight": (_WIDTH, _WIDTH),
                block + "cross_q.weight": (_WIDTH, _WIDTH),
                block + "mlp_down.weight": (_WIDTH, 4 * _WIDTH),
                block + "mlp_gate_up.weight": (8 * _WIDTH, _WIDTH),
                block + "mlp_norm.weight": (_WIDTH,),
                block + "self_norm.weight": (_WIDTH,),
                block + "self_out.weight": (_WIDTH, _WIDTH),
                block + "self_qkv.weight": (3 * _WIDTH, _WIDTH),
            }
        )
    actual = {
        name: tuple(param.shape)
        for name, param in draft.named_parameters()
        if name.startswith(("corrector.", "embed_proj."))
    }
    assert actual == expected
    assert draft._build_candidate_selector(torch.bfloat16, "") is None


def _random_corrector(
    seed: int,
    hidden: int = _HIDDEN,
    config: dict = _CORRECTOR,
    emb: int = _EMB,
    vocab: int = _VOCAB,
) -> tuple[DominoCorrector, torch.nn.Sequential]:
    torch.manual_seed(seed)
    corrector = DominoCorrector(hidden, config, _EPS)
    for name, param in corrector.named_parameters():
        if name.endswith("norm.weight"):
            torch.nn.init.normal_(param, 1.0, 0.2)
    embed_proj = torch.nn.Sequential(
        torch.nn.Linear(hidden + corrector.width, emb, bias=False),
        torch.nn.SiLU(),
        torch.nn.Linear(emb, vocab, bias=False),
    )
    return corrector, embed_proj


def _rms(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return weight * x / torch.sqrt(x.square().mean() + _EPS)


def _rope(x: torch.Tensor, position: int) -> torch.Tensor:
    """Rotate each pair (d, d + D/2) of ``x [..., D]`` by ``position`` angles."""
    half = x.shape[-1] // 2
    exponents = torch.arange(half, dtype=torch.float64) * 2 / x.shape[-1]
    angle = position * 10000.0**-exponents
    first, second = x[..., :half], x[..., half:]
    return torch.cat(
        (
            first * angle.cos() - second * angle.sin(),
            second * angle.cos() + first * angle.sin(),
        ),
        dim=-1,
    )


def _attend(query: torch.Tensor, keys: list, values: list) -> torch.Tensor:
    if not keys:
        return torch.zeros(query.numel(), dtype=query.dtype)
    probs = torch.einsum("hd,nhd->hn", query, torch.stack(keys)).softmax(-1)
    return torch.einsum("hn,nhd->hd", probs, torch.stack(values)).flatten()


def _reference_scores(
    corrector: DominoCorrector,
    embed_proj: torch.nn.Sequential,
    *,
    hidden: torch.Tensor,
    anchors: torch.Tensor,
    embeddings: torch.Tensor,
    context: torch.Tensor,
    context_valid: torch.Tensor,
    base_scores: torch.Tensor,
    candidate_ids: torch.Tensor,
    picks: torch.Tensor,
) -> torch.Tensor:
    """FP64 ``[bs, slots, pool]`` corrected scores, one request, slot and
    stream at a time, each slot following ``picks``."""
    p = {name: t.detach().double() for name, t in corrector.state_dict().items()}
    head_in = embed_proj[0].weight.detach().double()
    head_out = embed_proj[2].weight.detach().double()
    width, heads = corrector.width, corrector.heads
    dim = width // heads
    window = context.shape[1]
    bs, num_slots = picks.shape
    scores = torch.empty(base_scores.shape, dtype=torch.float64)
    for b in range(bs):
        history = [([], []) for _ in corrector.blocks]
        previous = int(anchors[b])
        for i in range(num_slots):
            position = i + 1
            token = p["input_token.weight"] @ embeddings[previous].double()
            draft = hidden[b, i].double()
            streams = [token, token + p["input_hidden.weight"] @ draft]
            for j in range(corrector.num_layers):
                weight = {
                    name.removeprefix(f"blocks.{j}.").removesuffix(".weight"): t
                    for name, t in p.items()
                    if name.startswith(f"blocks.{j}.")
                }
                qkv = [
                    weight["self_qkv"] @ _rms(s, weight["self_norm"]) for s in streams
                ]
                keys, values = history[j]
                keys.append(_rope(qkv[0][width : 2 * width].view(heads, dim), position))
                values.append(qkv[0][2 * width :].view(heads, dim))
                for s in range(2):
                    query = _rope(qkv[s][:width].view(heads, dim), position) / dim**0.5
                    attended = _attend(query, keys, values)
                    streams[s] = streams[s] + weight["self_out"] @ attended
                rows = [r for r in range(window) if context_valid[b, r]]
                row_kv = [context[b, r, j].double() for r in rows]
                context_keys = [
                    _rope(kv[:width].view(heads, dim), r - window)
                    for r, kv in zip(rows, row_kv)
                ]
                context_values = [kv[width:].view(heads, dim) for kv in row_kv]
                for s in range(2):
                    query = weight["cross_q"] @ _rms(streams[s], weight["cross_norm"])
                    query = _rope(query.view(heads, dim), position) / dim**0.5
                    attended = _attend(query, context_keys, context_values)
                    streams[s] = streams[s] + weight["cross_out"] @ attended
                for s in range(2):
                    gate, up = (
                        weight["mlp_gate_up"] @ _rms(streams[s], weight["mlp_norm"])
                    ).chunk(2)
                    streams[s] = streams[s] + weight["mlp_down"] @ (F.silu(gate) * up)
            state = _rms(streams[1], p["output_norm.weight"])
            correction = F.silu(head_in @ torch.cat((draft, state)))
            scores[b, i] = (
                base_scores[b, i].double() + head_out[candidate_ids[b]] @ correction
            )
            previous = int(picks[b, i])
    return scores


def _eager_case() -> tuple:
    """An FP32 corrector on the CPU, its embeddings, context, rollout inputs
    and plan."""
    corrector, embed_proj = _random_corrector(0)
    bs, num_slots, pool, window = 3, 4, 7, _CORRECTOR["context_window"]
    torch.manual_seed(1)
    embeddings = torch.randn(_VOCAB, _HIDDEN)
    hidden = torch.randn(bs, num_slots, _HIDDEN)
    anchors = torch.randint(_VOCAB, (bs,))
    plan = corrector.plan(num_slots, embed_proj)
    with torch.no_grad():
        context = plan.project_context(torch.randn(bs * window, _HIDDEN))
    context = context.view(bs, window, corrector.num_layers, 2 * _WIDTH)
    # Request 1 holds the last two rows of its window, request 2 none.
    context_valid = torch.ones(bs, window, dtype=torch.bool)
    context_valid[1, :3] = False
    context_valid[2] = False
    candidate_ids = torch.stack([torch.randperm(_VOCAB)[:pool] for _ in range(bs)])
    base_scores = 0.1 * torch.randn(bs, num_slots, pool)
    with torch.no_grad():
        token_table = F.linear(embeddings, corrector.input_token.weight)
        hidden_query = F.linear(hidden, corrector.input_hidden.weight)
    inputs = dict(
        hidden=hidden,
        hidden_query=hidden_query,
        anchors=anchors,
        token_table=token_table,
        context_valid=context_valid,
        base_scores=base_scores,
        candidate_ids=candidate_ids,
    )
    return corrector, embed_proj, embeddings, context, inputs, plan


def _worst_pick(seen: list):
    """A pick taking each row's lowest corrected score; ``seen`` gets every
    slot's scores."""

    def pick(slot, scores, candidate_ids):
        assert slot == len(seen)
        seen.append(scores.clone())
        return candidate_ids.gather(1, scores.argmin(-1, keepdim=True))[:, 0]

    return pick


def test_the_rollout_takes_the_best_corrected_candidate_of_every_slot() -> None:
    corrector, embed_proj, embeddings, context, inputs, plan = _eager_case()
    candidate_ids, base_scores = inputs["candidate_ids"], inputs["base_scores"]
    picks = domino_propose(plan, context=context, **inputs)

    is_candidate = candidate_ids[:, None, :] == picks[..., None]
    assert is_candidate.any(-1).all()
    reference = _reference_scores(
        corrector,
        embed_proj,
        embeddings=embeddings,
        context=context,
        picks=picks,
        **{k: v for k, v in inputs.items() if k not in ("hidden_query", "token_table")},
    )
    chosen = reference.gather(2, is_candidate.int().argmax(-1, keepdim=True))[..., 0]
    torch.testing.assert_close(chosen, reference.amax(-1), atol=1e-4, rtol=0)
    # The corrector moves some pick off the head's own best candidate.
    assert (picks != candidate_ids.gather(1, base_scores.argmax(-1))).any()
    # Rows outside a request's window do not count.
    scrambled = context.clone()
    scrambled[1, :3] = 1e4 * torch.randn_like(scrambled[1, :3])
    scrambled[2] = 1e4 * torch.randn_like(scrambled[2])
    assert torch.equal(domino_propose(plan, context=scrambled, **inputs), picks)


def test_the_rollout_follows_the_picks_it_is_handed() -> None:
    corrector, embed_proj, embeddings, context, inputs, plan = _eager_case()
    seen = []
    picks = domino_propose(plan, context=context, **inputs, pick=_worst_pick(seen))

    reference = _reference_scores(
        corrector,
        embed_proj,
        embeddings=embeddings,
        context=context,
        picks=picks,
        **{k: v for k, v in inputs.items() if k not in ("hidden_query", "token_table")},
    )
    # Each slot scores its candidates after the picks taken before it.
    torch.testing.assert_close(
        torch.stack(seen, 1).double(), reference, atol=1e-4, rtol=0
    )
    worst = inputs["candidate_ids"].gather(1, reference.argmin(-1))
    assert torch.equal(picks, worst)
    assert not torch.equal(picks, domino_propose(plan, context=context, **inputs))


_FUSED_HIDDEN, _FUSED_EMB, _FUSED_VOCAB = 48, 32, 300
_FUSED_CORRECTOR = {
    "context_attention": True,
    "context_window": 32,
    "d_model": 64,
    "heads": 2,
    "layers": 2,
}


def _fused_case(bs: int, num_slots: int, pool: int) -> SimpleNamespace:
    """A BF16 corrector on the GPU, sized for the fused rollout, with inputs;
    ``reference`` keeps the same values in FP32 on the CPU."""
    corrector, embed_proj = _random_corrector(
        11, _FUSED_HIDDEN, _FUSED_CORRECTOR, _FUSED_EMB, _FUSED_VOCAB
    )
    corrector.to(torch.bfloat16).float()
    embed_proj.to(torch.bfloat16).float()
    window, width = _FUSED_CORRECTOR["context_window"], corrector.width
    torch.manual_seed(12)
    embeddings = torch.randn(_FUSED_VOCAB, _FUSED_HIDDEN).bfloat16().float()
    with torch.no_grad():
        context = corrector.plan(num_slots, embed_proj).project_context(
            torch.randn(bs * window, _FUSED_HIDDEN)
        )
    context = context.view(bs, window, corrector.num_layers, 2 * width)
    # Request 1 holds the last 8 rows of its window, request 2 none.
    context_valid = torch.ones(bs, window, dtype=torch.bool)
    context_valid[1, :-8] = False
    context_valid[2] = False
    reference = dict(
        hidden=torch.randn(bs, num_slots, _FUSED_HIDDEN).bfloat16().float(),
        anchors=torch.randint(_FUSED_VOCAB, (bs,)),
        context=context.bfloat16().float(),
        context_valid=context_valid,
        base_scores=0.1 * torch.randn(bs, num_slots, pool),
        candidate_ids=torch.stack(
            [torch.randperm(_FUSED_VOCAB)[:pool] for _ in range(bs)]
        ),
    )
    device = torch.device("cuda")
    gpu_corrector = copy.deepcopy(corrector).to(device, torch.bfloat16)
    gpu_head = copy.deepcopy(embed_proj).to(device, torch.bfloat16)
    inputs = {name: t.to(device) for name, t in reference.items()}
    for name in ("hidden", "context"):
        inputs[name] = inputs[name].bfloat16()
    with torch.no_grad():
        inputs["token_table"] = F.linear(
            embeddings.to(device).bfloat16(), gpu_corrector.input_token.weight
        )
        inputs["hidden_query"] = F.linear(
            inputs["hidden"], gpu_corrector.input_hidden.weight
        )
    return SimpleNamespace(
        corrector=corrector,
        embed_proj=embed_proj,
        plan=gpu_corrector.plan(num_slots, gpu_head),
        embeddings=embeddings,
        reference=reference,
        inputs=inputs,
    )


@_CUDA_ONLY
def test_the_fused_rollout_takes_the_best_corrected_candidate_of_every_slot() -> None:
    case = _fused_case(bs=3, num_slots=7, pool=64)
    eager = AssertionError("took the eager rollout")
    with mock.patch.object(domino_model, "_domino_propose_eager", side_effect=eager):
        picks = domino_propose(case.plan, **case.inputs).cpu()

    candidate_ids = case.reference["candidate_ids"]
    is_candidate = candidate_ids[:, None, :] == picks[..., None]
    assert is_candidate.any(-1).all()
    reference = _reference_scores(
        case.corrector,
        case.embed_proj,
        embeddings=case.embeddings,
        picks=picks,
        **case.reference,
    )
    chosen = reference.gather(2, is_candidate.int().argmax(-1, keepdim=True))[..., 0]
    # BF16 streams, rounded as the eager rollout rounds them, against FP64.
    torch.testing.assert_close(chosen, reference.amax(-1), atol=5e-3, rtol=0)
    base_best = candidate_ids.gather(1, case.reference["base_scores"].argmax(-1))
    assert (picks != base_best).any()
    scrambled = case.inputs["context"].clone()
    scrambled[1, :-8] = 1e4 * torch.randn_like(scrambled[1, :-8])
    scrambled[2] = 1e4 * torch.randn_like(scrambled[2])
    inputs = {**case.inputs, "context": scrambled}
    assert torch.equal(domino_propose(case.plan, **inputs).cpu(), picks)


@_CUDA_ONLY
def test_the_fused_rollout_follows_the_picks_it_is_handed() -> None:
    case = _fused_case(bs=3, num_slots=7, pool=64)
    seen = []
    eager = AssertionError("took the eager rollout")
    with mock.patch.object(domino_model, "_domino_propose_eager", side_effect=eager):
        picks = domino_propose(case.plan, **case.inputs, pick=_worst_pick(seen))
    picks = picks.cpu()

    reference = _reference_scores(
        case.corrector,
        case.embed_proj,
        embeddings=case.embeddings,
        picks=picks,
        **case.reference,
    )
    # BF16 streams, rounded as the eager rollout rounds them, against FP64.
    torch.testing.assert_close(
        torch.stack(seen, 1).cpu().double(), reference, atol=5e-3, rtol=0
    )
    assert not torch.equal(picks, domino_propose(case.plan, **case.inputs).cpu())


@_CUDA_ONLY
def test_the_fused_rollout_replays_in_a_cuda_graph() -> None:
    case = _fused_case(bs=3, num_slots=7, pool=64)
    inputs, plan = case.inputs, case.plan
    out = torch.zeros(3, 7, dtype=torch.int32, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        domino_propose(plan, out=out, **inputs)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        domino_propose(plan, out=out, **inputs)

    inputs["hidden"].copy_(torch.randn_like(inputs["hidden"]))
    inputs["hidden_query"].copy_(torch.randn_like(inputs["hidden_query"]))
    inputs["anchors"].copy_(torch.randint_like(inputs["anchors"], _FUSED_VOCAB))
    inputs["base_scores"].copy_(torch.randn_like(inputs["base_scores"]))
    graph.replay()
    assert torch.equal(out.long(), domino_propose(plan, **inputs))


def _ring_drafter(window: int, verify: int, num_slots: int) -> DFlash2Domino:
    """A drafter with only its context window; each projected row is its
    one-value target row."""
    drafter = DFlash2Domino.__new__(DFlash2Domino)
    drafter._adaptive_verify = None
    drafter.device = torch.device("cpu")
    drafter.spec_num_tokens = verify
    drafter.context_rows = window + verify
    drafter.context_ring = torch.zeros(1 + num_slots * drafter.context_rows, 1, 1)
    drafter.context_floor = torch.zeros(num_slots, dtype=torch.int32)
    drafter._context_admissions = [None] * num_slots
    drafter.context_offsets = torch.arange(-window, 0)
    drafter._window_locs = None
    drafter._fused_kv_enabled = False
    drafter.rollout_plan = SimpleNamespace(project_context=lambda rows: rows[:, None])
    drafter.draft_model_runner = SimpleNamespace(
        model=SimpleNamespace(write_context_kv=lambda *args, **kwargs: None)
    )
    drafter.token_to_kv_pool = drafter.attn_backend = None
    drafter.runtime_states = SimpleNamespace(
        valid_cache_lengths=torch.zeros(num_slots, dtype=torch.int32)
    )
    return drafter


def _write_round(drafter: DFlash2Domino, requests: list, num_extends: int) -> None:
    """One round's context write: ``requests`` holds each request's slot,
    first position and row values, extends first."""
    positions = torch.cat(
        [start + torch.arange(len(values)) for _, start, values in requests]
    )
    values = torch.tensor([v for _, _, row in requests for v in row], dtype=torch.float)
    drafter.input_buffers = SimpleNamespace(
        positions_buf=positions,
        state_write_req_pool_indices_buf=torch.tensor(
            [slot for slot, _, _ in requests]
        ),
        input_lengths_buf=torch.tensor(
            [len(row) for _, _, row in requests], dtype=torch.int32
        ),
    )
    ctx = SimpleNamespace(
        input_num_tokens=positions.numel(), bs=len(requests), num_extends=num_extends
    )
    drafter._prepare_proposal_features(ctx, None, None)
    drafter._write_context(values[:, None], positions, None, num_extends == 0)


def _window(drafter: DFlash2Domino, slot: int, anchor: int) -> list:
    """The window before a block at ``anchor``: its rows, None where invalid."""
    drafter.input_buffers.req_pool_indices_buf = torch.tensor([slot])
    drafter.block_positions_buf = torch.tensor([[anchor]])
    rows, valid = drafter._context_window(1)
    return [float(row) if ok else None for row, ok in zip(rows.flatten(), valid[0])]


def _truth(base: int, first: int, anchor: int, window: int) -> list:
    return [
        float(base + p) if p >= first else None for p in range(anchor - window, anchor)
    ]


def test_the_window_holds_exactly_the_committed_rows_before_each_block() -> None:
    window, verify = 6, 4
    drafter = _ring_drafter(window, verify, num_slots=3)
    # A fresh 14-token prompt in slot 0; a prompt in slot 1 whose first 5
    # tokens came from the prefix cache.
    drafter.runtime_states.valid_cache_lengths[:2] = torch.tensor([0, 5])
    drafter.prepare_request_state([7, 8], [0, 1], num_extends=2)
    _write_round(
        drafter,
        [
            (0, 0, [1000 + p for p in range(14)]),
            (1, 5, [2000 + p for p in range(5, 9)]),
        ],
        num_extends=2,
    )
    anchors = {0: 14, 1: 9}
    firsts = {0: 0, 1: 5}
    bases = {0: 1000, 1: 2000}
    for slot in (0, 1):
        assert _window(drafter, slot, anchors[slot]) == _truth(
            bases[slot], firsts[slot], anchors[slot], window
        )

    # Verify rounds write the whole block; rejected rows carry another token's
    # row (-1) until a later block commits their positions.
    for accepted in ((0, 2), (3, 0), (1, 3), (3, 3), (2, 1)):
        requests = []
        for slot, count in zip((0, 1), accepted):
            start = anchors[slot]
            row = [bases[slot] + start + t if t <= count else -1 for t in range(verify)]
            requests.append((slot, start, row))
            anchors[slot] = start + count + 1
        drafter.prepare_request_state([7, 8], [0, 1], num_extends=0)
        _write_round(drafter, requests, num_extends=0)
        for slot in (0, 1):
            assert _window(drafter, slot, anchors[slot]) == _truth(
                bases[slot], firsts[slot], anchors[slot], window
            )

    # Retraction images slot 1's window; the slot's next owner overwrites it.
    image = torch.empty(drafter.slot_state_bytes(), dtype=torch.uint8)
    drafter.export_slot_state(1, image, None, admission_id=8)
    saved = _window(drafter, 1, anchors[1])
    drafter.runtime_states.valid_cache_lengths[1] = 0
    drafter.prepare_request_state([9], [1], num_extends=1)
    _write_round(drafter, [(1, 0, [3000 + p for p in range(30)])], num_extends=1)
    assert _window(drafter, 1, 30) == _truth(3000, 0, 30, window)
    drafter.import_slot_state(1, image, None, admission_id=8)
    drafter.prepare_request_state([8], [1], num_extends=0)
    assert _window(drafter, 1, anchors[1]) == saved

    # In one round: a new request in slot 0 starts from a 20-token
    # prefix-cache hit and sees none of the previous owner's rows, and the
    # resumed request verifies its next block.
    drafter.runtime_states.valid_cache_lengths[0] = 20
    drafter.prepare_request_state([10, 8], [0, 1], num_extends=1)
    start = anchors[1]
    verified = [2000 + start + t if t <= 2 else -1 for t in range(verify)]
    _write_round(drafter, [(0, 20, [4020, 4021]), (1, start, verified)], num_extends=1)
    anchors[1] = start + 3
    assert _window(drafter, 0, 22) == _truth(4000, 20, 22, window)
    assert _window(drafter, 1, anchors[1]) == _truth(2000, 5, anchors[1], window)


def _pool_drafter(
    logits: torch.Tensor, pool: int, num_slots: int, tp_size: int, rank: int | None
) -> DFlash2Domino:
    """A drafter over ``logits [rows, vocab]``: the whole head, or shard
    ``rank`` of ``tp_size`` with a padding column after its own."""
    drafter = DFlash2Domino.__new__(DFlash2Domino)
    drafter.pool_size = pool
    vocab = logits.shape[-1]
    if rank is None:
        drafter._head_columns, drafter._head_start = vocab, 0
        drafter._pool_buffers = None
        drafter._head_logits = lambda rows: logits
        return drafter
    columns = vocab // tp_size
    shard = logits[:, rank * columns : (rank + 1) * columns]
    padded = torch.cat((shard, torch.full_like(shard[:, :1], 1e4)), dim=1)
    bs = logits.shape[0] // num_slots
    width = (num_slots + 1) * pool
    drafter._head_columns, drafter._head_start = columns, rank * columns
    drafter._pool_buffers = (
        logits.new_empty(bs, width, dtype=torch.float32),
        logits.new_empty(tp_size * bs, width, dtype=torch.float32),
    )
    drafter._head_logits = lambda rows: padded
    drafter.logits_processor = SimpleNamespace(
        tp_size=tp_size, tp_group=tuple(range(tp_size))
    )
    return drafter


def _by_token(ids: torch.Tensor, scores: torch.Tensor):
    order = ids.argsort(dim=-1)
    return ids.gather(1, order), scores.gather(2, order[:, None, :].expand_as(scores))


@_CUDA_ONLY
def test_sharded_heads_exchange_the_whole_vocabularys_pool() -> None:
    bs, num_slots, pool, vocab, tp_size = 3, 4, 6, 32, 4
    torch.manual_seed(2)
    # Distinct integers, exact in BF16, so the whole head's pool is unique.
    logits = torch.randperm(bs * num_slots * vocab) - bs * num_slots * vocab // 2
    logits = logits.view(bs * num_slots, vocab).to("cuda", torch.bfloat16)
    hidden = torch.empty(bs, num_slots, 1)
    whole = _by_token(
        *_pool_drafter(logits, pool, num_slots, 1, None)._candidate_pool(hidden)
    )
    assert whole[1].dtype == torch.float32
    drafters = [
        _pool_drafter(logits, pool, num_slots, tp_size, rank) for rank in range(tp_size)
    ]
    staged = {}

    def record(rank):
        def gather(rows, landing, tp, group):
            staged[rank] = rows.clone()
            return rows.new_zeros(tp, *rows.shape)

        return gather

    for rank, drafter in enumerate(drafters):
        with mock.patch.object(domino_drafter, "gather_topk_pairs", record(rank)):
            drafter._candidate_pool(hidden)

    def exchange(rows, landing, tp, group):
        return torch.stack([staged[rank] for rank in range(tp)])

    with mock.patch.object(domino_drafter, "gather_topk_pairs", exchange):
        for drafter in drafters:
            ids, scores = _by_token(*drafter._candidate_pool(hidden))
            assert torch.equal(ids, whole[0])
            assert torch.equal(scores, whole[1])


@_CUDA_ONLY
def test_the_pool_kernels_keep_the_lowest_ids_among_equal_logits() -> None:
    dtype = torch.bfloat16
    bs, num_slots, pool, columns, tp_size = 3, 7, 300, 1500, 4
    torch.manual_seed(13)
    # 80 distinct values, so many logits tie at the edge of every pool.
    shape = (tp_size, bs * num_slots, columns + 5)
    logits = (torch.randint(-40, 40, shape, device="cuda") / 4).to(dtype)
    width = (num_slots + 1) * pool
    staged = torch.empty(tp_size, bs, width, device="cuda")
    for rank in range(tp_size):
        domino_shard_pool(
            logits[rank], num_slots, columns, rank * columns, staged[rank]
        )
    whole = logits[..., :columns].float().view(tp_size, bs, num_slots, columns)
    whole = whole.permute(1, 2, 0, 3).reshape(bs, num_slots, tp_size * columns)
    ranked = torch.sort(-whole.amax(1), dim=-1, stable=True).indices[:, :pool]
    expected = ranked.sort(dim=-1).values
    # Rank-major rows, and the prepared gather's interleaved ones.
    for gathered in (staged, staged.transpose(0, 1).contiguous().transpose(0, 1)):
        ids, scores = domino_merge_pool(
            gathered,
            dtype,
            torch.empty(bs, pool, dtype=torch.int64, device="cuda"),
            torch.empty(bs, num_slots, pool, device="cuda"),
        )
        assert torch.equal(ids, expected)
        assert torch.equal(
            scores, whole.gather(2, expected[:, None, :].expand(-1, num_slots, -1))
        )


def _block_drafter(device: torch.device) -> DFlash2Domino:
    """A drafter proposing four slots from an 8-candidate pool, for two
    requests in pool slots 2 and 1 of 3."""
    corrector, embed_proj = _random_corrector(5)
    corrector, embed_proj = corrector.to(device), embed_proj.to(device)
    num_slots, request_slots = 4, 3
    window = _CORRECTOR["context_window"]
    drafter = DFlash2Domino.__new__(DFlash2Domino)
    drafter._adaptive_enabled = False
    drafter._adaptive_verify = None
    drafter._fused_kv_enabled = False
    drafter.corrector = corrector
    draft = DFlash2DominoDraftModel.__new__(DFlash2DominoDraftModel)
    torch.nn.Module.__init__(draft)
    draft.embed_proj = embed_proj
    draft.quant_config = None
    draft.fp8_head = None
    drafter.model = draft
    target = torch.nn.Module()
    target.lm_head = ParallelLMHead(
        _VOCAB,
        _HIDDEN,
        params_dtype=torch.bfloat16,
        tp_rank=0,
        tp_size=1,
        tp_group=(0,),
    ).to(device)
    drafter.target_model = target
    drafter.num_slots, drafter.device = num_slots, device
    drafter.rollout_plan = corrector.plan(num_slots, embed_proj)
    drafter.draft_vocab_size = _VOCAB
    drafter.pool_size = 8
    drafter._head_columns, drafter._head_start = _VOCAB, 0
    drafter._pool_buffers = None
    head = torch.randn(_VOCAB, _HIDDEN, device=device)
    drafter._head_logits = lambda rows: rows @ head.T
    drafter.token_table = torch.randn(_VOCAB, _WIDTH, device=device)
    drafter.context_rows = window + num_slots + 1
    drafter.context_ring = torch.randn(
        1 + request_slots * drafter.context_rows,
        corrector.num_layers,
        2 * _WIDTH,
        device=device,
    )
    drafter.context_floor = torch.tensor([0, 3, 0], dtype=torch.int32, device=device)
    drafter.context_offsets = torch.arange(-window, 0, device=device)
    drafter.input_buffers = SimpleNamespace(
        req_pool_indices_buf=torch.tensor([2, 1], device=device)
    )
    drafter.block_positions_buf = torch.tensor([[9], [6]], device=device)
    drafter.draft_sampler = None
    return drafter


def test_domino_refuses_unrecorded_proposals() -> None:
    drafter = _block_drafter(torch.device("cpu"))
    block = torch.zeros(2, 5, dtype=torch.int32)
    out = torch.full_like(block, -1)
    with pytest.raises(RuntimeError, match="bound proposal sampler"):
        drafter._sample_block(torch.zeros(2, 5, _HIDDEN), block, out)
    assert (out == -1).all()


def test_a_weight_update_rebuilds_the_rollout_in_place() -> None:
    drafter = _block_drafter(torch.device("cpu"))
    embedding = torch.randn(_VOCAB, _HIDDEN)
    drafter.embed_tokens = lambda ids, reduce_results: embedding[ids]
    drafter.token_table = drafter._build_token_table()
    plan_ptrs = [t.data_ptr() for t in drafter.rollout_plan.tensors()]
    table_ptr = drafter.token_table.data_ptr()
    with torch.no_grad():
        for param in (
            *drafter.corrector.parameters(),
            *drafter.model.embed_proj.parameters(),
        ):
            param.add_(torch.randn_like(param))
        embedding.mul_(2)

    drafter.on_target_weights_updated()

    fresh = drafter.corrector.plan(drafter.num_slots, drafter.model.embed_proj)
    kept = drafter.rollout_plan.tensors()
    assert [t.data_ptr() for t in kept] == plan_ptrs
    for tensor, expected in zip(kept, fresh.tensors(), strict=True):
        assert torch.equal(tensor, expected)
    assert drafter.token_table.data_ptr() == table_ptr
    expected_table = F.linear(embedding, drafter.corrector.input_token.weight)
    assert torch.equal(drafter.token_table, expected_table)


def _fp8_head_drafter(rows: int) -> tuple:
    """A drafter whose draft holds an FP8 copy of a 64-wide target head (the
    narrowest a dedicated FP8 GEMV takes), with ``rows`` hidden states."""
    torch.manual_seed(rows)
    head = ParallelLMHead(
        _VOCAB,
        64,
        params_dtype=torch.bfloat16,
        tp_rank=0,
        tp_size=1,
        tp_group=(0,),
    ).to("cuda")
    with torch.no_grad():
        head.weight.copy_(torch.randn_like(head.weight))
    draft = DFlash2DominoDraftModel.__new__(DFlash2DominoDraftModel)
    torch.nn.Module.__init__(draft)
    draft.fp8_head = quantize_fp8_weight_rows(head.weight[:_VOCAB])
    drafter = DFlash2Domino.__new__(DFlash2Domino)
    drafter.model, drafter.lm_head = draft, head
    hidden = torch.randn(rows, 64, device="cuda", dtype=torch.bfloat16)
    return drafter, head, hidden


@_CUDA_ONLY
def test_the_head_projects_through_the_fp8_copy_where_a_dedicated_gemv_serves() -> None:
    """Rows a dedicated FP8 GEMV serves (this platform's, or a stand-in where
    there is none) project through the FP8 head copy."""
    from contextlib import nullcontext

    from tokenspeed_kernel.ops.gemm import mv_fp8_weight_supported

    drafter, _, hidden = _fp8_head_drafter(7)
    q, scale = drafter.model.fp8_head
    served = (
        nullcontext()
        if mv_fp8_weight_supported(hidden, q)
        else mock.patch.object(
            domino_drafter, "mv_fp8_weight_supported", return_value=True
        )
    )
    with served:
        logits = drafter._head_logits(hidden)
    dequantized = q.double() * scale.double()[:, None]
    torch.testing.assert_close(
        logits, (hidden.double() @ dequantized.T).bfloat16(), rtol=2**-7, atol=1e-3
    )


@_CUDA_ONLY
@pytest.mark.parametrize(
    "rows,supported",
    [(40, None), (7, False)],
    ids=["past_one_launch", "no_dedicated_kernel"],
)
def test_the_head_keeps_16_bits_where_no_dedicated_fp8_gemv_serves(
    rows: int, supported: bool | None
) -> None:
    """Rows past one FP8 GEMV launch, and rows on a platform without a
    dedicated FP8 GEMV, project through the 16-bit head. The copy's scales are
    zeroed, so projecting through it would fail the match."""
    drafter, head, hidden = _fp8_head_drafter(rows)
    drafter.model.fp8_head[1].zero_()
    if supported is None:
        logits = drafter._head_logits(hidden)
    else:
        with mock.patch.object(
            domino_drafter, "mv_fp8_weight_supported", return_value=supported
        ):
            logits = drafter._head_logits(hidden)
    torch.testing.assert_close(logits, hidden @ head.weight.T)


def test_a_weight_update_requantizes_the_fp8_head_in_place() -> None:
    drafter = _block_drafter(torch.device("cpu"))
    embedding = torch.randn(_VOCAB, _HIDDEN)
    drafter.embed_tokens = lambda ids, reduce_results: embedding[ids]
    drafter.token_table = drafter._build_token_table()
    head = drafter.target_model.lm_head
    with torch.no_grad():
        head.weight.copy_(torch.randn_like(head.weight))
    drafter.model.quant_config = Fp8WeightOnlyConfig()
    drafter.target_model.logits_processor = SimpleNamespace(dp_lm_head_tp=False)
    with mock.patch(
        "tokenspeed.runtime.models.dflash2.mv_fp8_weight_supported", return_value=True
    ):
        drafter.model.copy_target_head_fp8(drafter.target_model)
    q, scale = drafter.model.fp8_head
    with torch.no_grad():
        head.weight.mul_(-2.0)

    drafter.on_target_weights_updated()

    expected_q, expected_scale = quantize_fp8_weight_rows(head.weight[:_VOCAB])
    assert drafter.model.fp8_head[0] is q and drafter.model.fp8_head[1] is scale
    assert torch.equal(q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(scale, expected_scale)


def test_the_corrector_replicates_a_head_shared_over_attention_dp(
    monkeypatch,
) -> None:
    # The shared-head path samples through the processor and would skip the
    # corrector, so the drafter keeps a replicated head as DFlash2 does.
    replicated = []
    monkeypatch.setattr(
        DFlash2Domino,
        "_replicate_head_over_attention_dp",
        lambda self: replicated.append(self),
    )
    drafter = DFlash2Domino.__new__(DFlash2Domino)
    drafter.input_buffers = SimpleNamespace(max_bs=4)
    drafter.logits_processor = SimpleNamespace(dp_lm_head_tp=True, tp_size=8)

    drafter._configure_target_head()

    assert replicated == [drafter]
    assert drafter._shares_dp_head is False


def _sampling_drafter(monkeypatch, device: torch.device) -> tuple:
    """``_block_drafter`` bound to a Triton block verifier under speculative
    sampling: pool slot 2 samples at temperature 0.7, slot 1 is greedy."""
    monkeypatch.setitem(
        global_server_args_dict, "speculative_rejection_sample_method", "block"
    )
    drafter = _block_drafter(device)
    bs, verify, request_slots = 2, 5, 3
    backend = TritonSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="batch",
            logprob_order="torch",
            max_bs=bs,
            max_draft_tokens_per_req=verify,
            max_req_pool_size=request_slots,
            vocab_size=_VOCAB,
            device=device,
            enable_packed_verify=False,
        )
    )
    states = RuntimeStates(
        req_pool_size=request_slots,
        input_vocab_size=_VOCAB,
        vocab_size=_VOCAB,
        output_length=verify,
        device=device,
    )
    states.init_draft_probs(spec_num_tokens=verify, reject_threshold=2.0)
    buffers = InputBuffers(bs, bs * verify, request_slots, device)
    buffers.req_pool_indices_buf[:bs] = torch.tensor([2, 1], device=device)
    buffers.state_write_req_pool_indices_buf[:bs] = torch.tensor([2, 1], device=device)
    params = [SamplingParams(temperature=0.7, seed=7), SamplingParams(temperature=0)]
    for p in params:
        p.normalize(None)
    backend.prepare_step([2, 1], [2, 1], params, verify)
    drafter.runtime_states, drafter.input_buffers = states, buffers
    drafter.spec_num_tokens, drafter.device = verify, device
    drafter._shares_dp_head = False
    drafter.logits_processor = SimpleNamespace(require_full_vocab_logits=lambda: None)
    drafter.bind_sampling_backend(backend)
    return drafter, states


@_CUDA_ONLY
def test_sampled_picks_record_their_q_over_the_pool(monkeypatch) -> None:
    device = torch.device("cuda")
    drafter, states = _sampling_drafter(monkeypatch, device)
    drawn = []
    propose = drafter.draft_sampler.propose

    def recording(logits, *, step):
        tokens = propose(logits, step=step)
        drawn.append((logits.clone(), tokens.clone()))
        return tokens

    drafter.draft_sampler.propose = recording
    bs, verify = 2, 5
    draft_hidden = torch.randn(bs, verify, _HIDDEN, device=device)
    block_ids = torch.randint(_VOCAB, (bs, verify), device=device)
    out = torch.zeros(bs, verify, dtype=torch.int32, device=device)
    drafter._sample_block(draft_hidden, block_ids, out)

    candidate_ids, _ = drafter._candidate_pool(draft_hidden[:, 1:])
    in_pool = torch.zeros(bs, _VOCAB, dtype=torch.bool, device=device)
    in_pool.scatter_(1, candidate_ids, True)
    assert len(drawn) == verify - 1
    for step, (logits, tokens) in enumerate(drawn):
        # A pick's logits are its corrected scores at the pool, -inf off it.
        assert torch.equal(torch.isfinite(logits), in_pool)
        assert torch.equal(out[:, step + 1], tokens.to(out.dtype))
        q = states.draft_probs[:, step]
        # Row 0 (slot 2) samples: q is softmax(scores / T), zero off the pool.
        torch.testing.assert_close(q[2], torch.softmax(logits[0] / 0.7, dim=-1))
        assert in_pool[0, tokens[0]]
        # Row 1 (slot 1) is greedy: its best candidate, a point mass.
        assert tokens[1] == logits[1].argmax()
        assert torch.equal(q[1], F.one_hot(logits[1].argmax(), _VOCAB).float())


@_CUDA_ONLY
def test_the_sampled_block_proposal_replays_in_a_cuda_graph(monkeypatch) -> None:
    device = torch.device("cuda")
    drafter, states = _sampling_drafter(monkeypatch, device)
    bs, verify = 2, 5
    draft_hidden = torch.randn(bs, verify, _HIDDEN, device=device)
    block_ids = torch.randint(_VOCAB, (bs, verify), device=device)
    out = torch.zeros(bs, verify, dtype=torch.int32, device=device)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        drafter._sample_block(draft_hidden, block_ids, out)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        drafter._sample_block(draft_hidden, block_ids, out)

    draft_hidden.copy_(torch.randn_like(draft_hidden))
    block_ids.copy_(torch.randint_like(block_ids, _VOCAB))
    graph.replay()
    replayed = states.draft_probs.clone()
    expected = drafter._sample_block(
        draft_hidden.clone(), block_ids.clone(), torch.zeros_like(out)
    )
    assert torch.equal(out, expected)
    assert torch.equal(states.draft_probs, replayed)
