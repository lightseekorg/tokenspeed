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

"""Independent fixed-coin oracles for Ascend chain sampling."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="requires Ascend")


def new_backend(width, *, role=None):
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig

    return AscendFullSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="batch",
            logprob_order="torch",
            enable_packed_verify=False,
            max_bs=4,
            max_draft_tokens_per_req=width,
            max_req_pool_size=5,
            vocab_size=512,
            device="npu",
            enable_tp_sync=False,
            disaggregation_mode=role,
        )
    )


def backend_and_slots(width):
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    backend = new_backend(width)
    slots = [4, 2, 1, 3]
    backend.prepare_step(
        [11, 12, 13, 14],
        slots,
        [SamplingParams(temperature=1.0, seed=i) for i in slots],
        num_tokens_per_req=width,
    )
    return backend, torch.tensor(slots, device="npu")


@pytest.mark.parametrize("sparse", [False, True])
def test_w8_graph_reads_new_proposals_at_the_same_slots(sparse):
    """With a fixed coin of .75 and p=.5, changing q from .5 to 1 rejects."""
    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.tree_verify import DraftTreeQ

    backend, slots = backend_and_slots(width=8)
    candidates = torch.ones((4, 8), device="npu", dtype=torch.int32)
    logits = torch.full((32, 512), -100.0, device="npu")
    logits[:, 1:3] = 0
    proposals = torch.zeros((6, 8, 512), device="npu")
    proposals[:, :7, 1:3] = 0.5
    info = SamplingBatchInfo(req_pool_indices=slots, draft_probs=proposals)
    backend._coins_buf.fill_(0.75)
    backend._final_coins_buf.fill_(0.75)

    def run():
        return backend.verify(
            LogitsProcessorOutput(logits), info, candidates, tree=None
        )

    lanes = DraftTreeQ.zeros(6, 7, 2, 8, "npu")
    info.draft_q = lanes
    with pytest.raises(ValueError, match="exactly one"):
        run()
    info.draft_probs = None
    info.draft_q = None
    with pytest.raises(RuntimeError, match="recorded FP32 draft_probs"):
        run()
    info.draft_probs = proposals[:, :7]
    with pytest.raises(RuntimeError, match="draft_probs geometry"):
        run()
    if sparse:
        info.draft_probs = None
        lanes.slot[:, 1:] = torch.arange(7, dtype=torch.int32, device="npu")
        lanes.q_ids[:] = torch.tensor([1, 2], dtype=torch.int32, device="npu")
        lanes.q.fill_(0.5)
        info.draft_q = lanes
        pair = lanes.q[2, 3]
    else:
        info.draft_probs = proposals
        pair = proposals[2, 3, 1:3]
    _, lengths = run()
    assert lengths.tolist() == [8] * 4
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        tokens, lengths = run()
    pair.copy_(torch.tensor([1.0, 0.0], device="npu"))
    graph.replay()
    assert lengths.tolist() == [8, 4, 8, 8]
    assert tokens.view(4, 8)[1, :4].tolist() == [1, 1, 1, 2]
    pair.fill_(0.5)
    graph.replay()
    assert lengths.tolist() == [8] * 4
    if sparse:
        # A missing proposal ends the prefix even if the target redraws the same ID.
        lanes.slot[2, 4] = -1
        backend._final_coins_buf.fill_(0.25)
        graph.replay()
        assert lengths.tolist() == [8, 4, 8, 8]
        assert tokens.view(4, 8)[1, 3].item() == 1


def test_position_draws_follow_each_rejection_or_bonus():
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo

    backend, slots = backend_and_slots(width=8)
    proposals = torch.zeros((6, 8, 512), device="npu")
    proposals[:, :7, 1] = 1
    info = SamplingBatchInfo(req_pool_indices=slots, draft_probs=proposals)
    candidates = torch.ones((4, 8), device="npu", dtype=torch.int32)
    target = torch.zeros((4, 8, 512), device="npu")
    target[:, :, 1:4] = torch.tensor([0.5, 0.25, 0.25], device="npu")
    stops = torch.tensor([0, 1, 3, 7], device="npu")
    positions = torch.arange(8, device="npu")
    accept = torch.where(positions < stops[:, None], 0.25, 0.75)
    # Only the draw at each row's stopping point selects token 3.
    final = torch.where(positions == stops[:, None], 0.9, 0.1)
    backend._verify_proposals(
        info,
        slots,
        candidates,
        target,
        accept,
        final,
        backend._predict_buf,
        backend._accept_index_buf.view(4, 8),
        backend._accept_length_buf,
    )
    assert backend._accept_length_buf.tolist() == [1, 2, 4, 8]
    tokens = backend._predict_buf.view(4, 8)
    assert tokens.gather(1, stops[:, None]).flatten().tolist() == [3] * 4


@pytest.mark.parametrize("target_width", [1, 3], ids=["prefill", "decode"])
@pytest.mark.parametrize("native", [True, False])
def test_proposals_preserve_anchor_and_shared_padding(
    target_width, native, monkeypatch
):
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    backend, slots = backend_and_slots(target_width)
    buffers = InputBuffers(5, 15, 5, device="npu")
    assert buffers.req_pool_indices_buf.data_ptr() % 32 == 16
    buffers.req_pool_indices_buf[:4].copy_(slots)
    write = buffers.state_write_req_pool_indices_buf[:4]
    write.copy_(slots)
    states = RuntimeStates(5, 512, 512, 3, device="npu")
    states.init_draft_probs(spec_num_tokens=3, reject_threshold=2.0)
    if not native:
        monkeypatch.setattr(
            "tokenspeed.runtime.sampling.backends.ascend_full.resolve_draft_writer",
            lambda *args: None,
        )
    sampler = backend.create_draft_sampler(
        runtime_states=states, input_buffers=buffers, spec_num_tokens=3, vocab_map=None
    )
    if native and sampler._draft_op is None:
        pytest.skip("No native proposal writer on this build")
    backend.prepare_step(
        [11, 12, 13, 14],
        slots.tolist(),
        [SamplingParams(temperature=1.0, seed=i) for i in slots.tolist()],
        num_tokens_per_req=target_width,
    )
    assert (backend._draft_coins > 0).all()
    backend._temperature_pool[4] = 0
    backend._temperature_pool[2] = 1e-10
    backend._top_k_pool[2] = 1
    logits = torch.full((2, 4, 512), -1e32, dtype=torch.bfloat16, device="npu")
    logits[:, :, 11] = 1e32
    logits[0, 2, 7] = torch.nan
    logits[1, 3, 8] = torch.inf
    # Two equally likely tokens make the coin layout observable.
    logits[1, 2, 8] = logits[1, 2, 11]
    backend._draft_coins[2, 1] = 0.25
    out = torch.full((4, 3), 99, dtype=torch.int32, device="npu")

    def run():
        sampler.propose(logits, step=0, out=out[:, 1:])

    run()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    table = states.draft_probs
    table.zero_()
    states.draft_sample_ids.fill_(-1)
    out[:, 1:].fill_(-2)
    graph.replay()
    assert out.tolist() == [[99, 11, 11], [99, 11, 11], [99, 0, 8], [99, 11, 0]]
    assert torch.equal(states.draft_sample_ids[slots], out[:, 1:])
    assert not states.invalid_draft_rows(slots[:2], out[:2, 1:]).any()
    assert states.invalid_draft_rows(slots[:2], out[:2, 1:] + 1).all()
    assert table[1, 1, [8, 11]].tolist() == [0.5, 0.5]
    assert not table[:, 2].any() and not table[0].any()
    one_hot = torch.zeros_like(table[4, :2])
    one_hot[:, 11] = 1
    for slot in (4, 2):
        assert torch.equal(table[slot, :2], one_hot)
    assert table[1, 0].eq(states.draft_probs_sentinel).all()
    assert table[3, 1].eq(states.draft_probs_sentinel).all()
    for actual in (2, 0):
        write[actual:].fill_(5)
        table.fill_(-7)
        states.draft_sample_ids.fill_(-1)
        graph.replay()
        assert states.draft_sample_ids[-1].eq(-1).all()
        assert torch.equal(states.draft_sample_ids[slots[:actual]], out[:actual, 1:])
        expected = torch.full_like(table, -7)
        for slot in (4, 2)[:actual]:
            expected[slot, :2] = one_hot
        assert torch.equal(table, expected)


@pytest.mark.parametrize("occupied", [False, True])
def test_retracted_w8_resumes_at_the_same_draw_in_another_slot(occupied):
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    backend = new_backend(8)
    states = RuntimeStates(5, 512, 512, 8, device="npu")
    states.init_draft_probs(spec_num_tokens=8, reject_threshold=2.0)
    backend.create_draft_sampler(
        runtime_states=states,
        input_buffers=InputBuffers(5, 40, 5, device="npu"),
        spec_num_tokens=8,
        vocab_map=None,
    )
    params = SamplingParams(
        seed=291,
        temperature=0.8,
        top_k=10,
        top_p=0.9,
        min_p=0.1,
        logit_bias={4: 2.0},
        frequency_penalty=0.25,
        presence_penalty=0.5,
        repetition_penalty=1.5,
    )

    def advance(slot):
        backend.prepare_step([100], [slot], [params], num_tokens_per_req=8)
        return torch.cat((backend._coins_packed[0], backend._draft_coins[0]))

    advance(1)
    backend._counts[1, 4] = 9
    image = torch.empty(backend.slot_state_bytes(), dtype=torch.uint8, pin_memory=True)
    backend.export_slot_state(1, image, None, admission_id=100)
    torch.npu.synchronize()
    expected = advance(1)
    dst = 2
    if occupied:
        previous = SamplingParams(temperature=0.35, seed=391)
        backend.prepare_step([200], [dst], [previous], num_tokens_per_req=8)
    backend.import_slot_state(dst, image, None, admission_id=100)
    assert torch.equal(advance(dst), expected)
    assert backend._counts[dst, 4].item() == 9
    assert backend._logit_bias[dst, 4].item() == 2.0
    for before, after in zip(
        backend.slot_state_rows(1), backend.slot_state_rows(dst), strict=True
    ):
        assert torch.equal(before, after)


def test_pd_first_verify_does_not_reuse_prefill_draws():
    from transformers import PretrainedConfig

    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams
    from tokenspeed.runtime.utils.server_args import ServerArgs

    args = ServerArgs(model="", device="cpu")
    args.device = "npu"
    args.speculative_algorithm = "DFLASH"
    args.speculative_num_draft_tokens = 8
    args.sampling_backend = "ascend_full"

    def draws(mode):
        args.disaggregation_mode = mode
        config = SamplingBackendConfig.from_server_args(
            args,
            hf_config=PretrainedConfig(),
            max_bs=4,
            max_draft_tokens_per_req=8,
            max_req_pool_size=5,
            vocab_size=512,
            device="npu",
        )
        backend = AscendFullSamplingBackend(config)
        if mode == "prefill":
            backend.set_prefill_chunks([0] * 4, [8] * 4, [8] * 4)
        backend.prepare_step(
            [1, 2, 3, 4],
            [1, 2, 3, 4],
            [SamplingParams(seed=i, temperature=1.0) for i in (0, 1, 191, 2**32 - 1)],
            num_tokens_per_req=8,
        )
        return backend._coins_packed.cpu()

    prefill = draws("prefill")
    decode = draws("decode")
    assert not (prefill[:, :1] == decode).any()
    assert torch.equal(decode, draws("decode"))
    assert torch.equal(prefill[:, 0], draws("null")[:, 0])


def chain_inputs():
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates

    backend, slots = backend_and_slots(8)
    buffers = InputBuffers(5, 40, 5, device="npu")
    buffers.req_pool_indices_buf[:4].copy_(slots)
    buffers.state_write_req_pool_indices_buf[:4].copy_(slots)
    states = RuntimeStates(5, 512, 512, 8, device="npu")
    states.init_draft_probs(spec_num_tokens=8, reject_threshold=2.0)
    return backend, slots, buffers, states


@pytest.mark.parametrize("algorithm", ["MTP", "EAGLE3"])
def test_stepwise_w8_replays_with_new_draws(algorithm):
    from transformers import PretrainedConfig

    from tokenspeed.runtime.execution.drafter.base import BaseDrafter
    from tokenspeed.runtime.execution.drafter.eagle import Eagle
    from tokenspeed.runtime.execution.drafter.mtp import Mtp
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo

    backend, slots, buffers, states = chain_inputs()
    # Supply logits directly in place of a draft checkpoint.
    cls = Mtp if algorithm == "MTP" else Eagle
    drafter = cls.__new__(cls)
    processor = LogitsProcessor(
        PretrainedConfig(vocab_size=512),
        do_argmax=True,
        dp_lm_head_tp=False,
        attn_tp_size=1,
    )
    runner = SimpleNamespace(model=SimpleNamespace(logits_processor=processor))
    BaseDrafter.__init__(
        drafter,
        8,
        draft_model_runner=runner,
        runtime_states=states,
        input_buffers=buffers,
        vocab_size=512,
    )
    hot = algorithm == "EAGLE3"
    if hot:
        drafter.hot_token_ids = torch.arange(511, -1, -2, device="npu")
    drafter.bind_sampling_backend(backend)
    assert not processor.do_argmax
    backend._draft_coins.fill_(0.25)
    backend._coins_buf.fill_(0.75)
    backend._final_coins_buf.fill_(0.75)
    logits = torch.full((4, 256 if hot else 512), -torch.inf, device="npu")
    logits[:, 1:3] = 0
    first, second = (509, 507) if hot else (1, 2)
    target = torch.full((32, 512), -torch.inf, device="npu")
    target[:, first] = 0
    info = SamplingBatchInfo(req_pool_indices=slots, draft_probs=states.draft_probs)
    candidates = torch.zeros((4, 8), dtype=torch.int32, device="npu")

    def run():
        for step in range(7):
            ids = drafter.sample_draft_step(LogitsProcessorOutput(logits), step=step)
            candidates[:, step + 1] = drafter._map_hot(ids) if hot else ids
        return backend.verify(
            LogitsProcessorOutput(target), info, candidates, tree=None
        )

    _, lengths = run()
    assert lengths.tolist() == [8] * 4
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        tokens, lengths = run()
    backend._draft_coins[1, 3] = 0.75
    graph.replay()
    assert lengths.tolist() == [8, 4, 8, 8]
    assert tokens.view(4, 8)[1, :4].tolist() == [first] * 4
    assert candidates[1, 4].item() == second
    assert not states.invalid_draft_rows(slots, candidates[:, 1:]).any()
    assert states.draft_probs[2, 3, [first, second]].tolist() == [0.5, 0.5]
    assert states.draft_probs[2, 3].sum().item() == 1
    assert not states.draft_probs[:, -1].any()


def bind_block_drafter(cls, backend, buffers, states):
    from tokenspeed.runtime.execution.drafter.base import BaseDrafter

    drafter = cls.__new__(cls)
    BaseDrafter.__init__(
        drafter, 8, runtime_states=states, input_buffers=buffers, vocab_size=512
    )
    drafter.device = torch.device("npu")
    drafter._shares_dp_head = True
    drafter.draft_vocab_size = 512
    drafter.model = SimpleNamespace(monokernel_state=None)
    drafter.bind_sampling_backend(backend)
    return drafter


def test_dflash2_w8_follows_the_sampled_lane():
    from tokenspeed.runtime.execution.drafter.dflash2 import DFlash2

    backend, slots, buffers, states = chain_inputs()
    drafter = bind_block_drafter(DFlash2, backend, buffers, states)
    backend._draft_coins.fill_(0.25)
    ids = torch.tensor([9, 10], device="npu").expand(4, 7, 2)
    scores = torch.full((4, 7, 2, 2), -torch.inf, device="npu")
    scores[:, 0] = 0
    scores[:, 1:, 0, 0] = scores[:, 1:, 1, 1] = 0
    anchors = torch.arange(4, dtype=torch.int32, device="npu")
    out = torch.empty((4, 8), dtype=torch.int32, device="npu")
    drafter._sample_dense(ids, scores, anchors, out)
    assert out[:, 1:].eq(9).all()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        drafter._sample_dense(ids, scores, anchors, out)
    backend._draft_coins[1, 0] = 0.75
    graph.replay()
    assert out[1].tolist() == [1] + [10] * 7
    assert not states.invalid_draft_rows(slots, out[:, 1:]).any()


@torch.no_grad()
def test_dspark_w8_bias_follows_previous_proposal():
    from tokenspeed.runtime.execution.drafter.dspark import DSpark
    from tokenspeed.runtime.models.dspark import VanillaMarkov

    backend, slots, buffers, states = chain_inputs()
    drafter = bind_block_drafter(DSpark, backend, buffers, states)
    drafter.markov_head = VanillaMarkov(vocab_size=512, markov_rank=16).to("npu")
    backend._draft_coins.fill_(0.5)
    backend._top_k_pool.fill_(1)
    head = drafter.markov_head
    head.markov_w1.weight.zero_()
    head.markov_w2.weight.zero_()
    head.markov_w1.weight[1, 0] = head.markov_w1.weight[2, 1] = 1
    head.markov_w2.weight[2, 0] = head.markov_w2.weight[1, 1] = 4
    logits = torch.zeros((7, 4, 512), device="npu")
    anchors = torch.ones(4, dtype=torch.int32, device="npu")
    out = torch.empty((4, 8), dtype=torch.int32, device="npu")
    drafter._sampled_walk(logits, anchors, out)
    assert out.tolist() == [[1, 2] * 4] * 4
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        drafter._sampled_walk(logits, anchors, out)
    anchors.fill_(2)
    graph.replay()
    assert out.tolist() == [[2, 1] * 4] * 4
    assert not states.invalid_draft_rows(slots, out[:, 1:]).any()


def test_dummy_w8_consumes_deterministic_proposals():
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.drafter.dummy import DummyDrafter
    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo

    backend, slots, buffers, states = chain_inputs()
    drafter = DummyDrafter(
        8, runtime_states=states, input_buffers=buffers, vocab_size=512
    )
    drafter.bind_sampling_backend(backend)
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=4,
        num_extends=4,
        input_num_tokens=4,
        forward_mode=None,
        output_layout=None,
    )
    anchors = torch.arange(4, dtype=torch.int32, device="npu")
    candidates = drafter.run(ctx, None, anchors, None)
    assert not states.invalid_draft_rows(slots, candidates[:, 1:]).any()
    logits = torch.full((4, 8, 512), -torch.inf, device="npu")
    logits[:, :7].scatter_(2, candidates[:, 1:, None].long(), 0.0)
    logits[:, 7, 13] = 0
    info = SamplingBatchInfo(req_pool_indices=slots, draft_probs=states.draft_probs)
    tokens, lengths = backend.verify(
        LogitsProcessorOutput(logits.flatten(0, 1)), info, candidates, tree=None
    )
    assert lengths.tolist() == [8] * 4
    assert torch.equal(tokens.view(4, 8)[:, :7], candidates[:, 1:])
    assert tokens.view(4, 8)[:, 7].tolist() == [13] * 4


@pytest.mark.parametrize("width", [1, 8])
@pytest.mark.parametrize(
    "penalty", ["presence_penalty", "frequency_penalty", "repetition_penalty"]
)
def test_pd_counts_remote_anchor_once_across_replay_and_restore(width, penalty):
    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    backend = new_backend(width, role="decode")
    params = SamplingParams(temperature=0.0, **{penalty: 2.0})
    slots = torch.tensor([1], device="npu")
    candidates = torch.full((1, width), 17, dtype=torch.int32, device="npu")
    logits = torch.full((width, 512), -100.0, device="npu")
    # The remote first token is 17. Any of these penalties puts 18 ahead of it.
    logits[:, 17] = 2
    logits[:, 18] = 1.5
    info = SamplingBatchInfo(req_pool_indices=slots)
    if width > 1:
        info.draft_probs = torch.zeros((6, width, 512), device="npu")
        info.draft_probs[:, :-1, 17] = 1

    def run():
        return backend.verify(
            LogitsProcessorOutput(logits), info, candidates, tree=None
        )

    backend.prepare_step([10], [1], [params], width)
    run()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        tokens, lengths = run()

    # Reuse the warm-up slot for a fresh admission under the captured graph.
    backend.prepare_step([11], [1], [params], width)
    graph.replay()
    assert (tokens[0].item(), lengths.item()) == (18, 1)
    assert backend._counts[1, 17:19].tolist() == [1, 1]

    image = torch.empty(backend.slot_state_bytes(), dtype=torch.uint8, pin_memory=True)
    backend.export_slot_state(1, image, None, admission_id=11)
    torch.npu.synchronize()
    backend.prepare_step([12], [2], [params], width)
    backend.import_slot_state(2, image, None, admission_id=11)
    slots.fill_(2)
    candidates[:, 0] = 18
    logits[:, 19] = 5
    backend.prepare_step([11], [2], [params], width)
    graph.replay()
    assert tokens[0].item() == 19
    assert backend._counts[2, 17:20].tolist() == [1, 1, 1]


@pytest.mark.parametrize("mapped", [False, True])
def test_invalid_greedy_proposals_fail_pd_export(mapped, monkeypatch):
    backend, slots, buffers, states = chain_inputs()
    if not mapped:
        monkeypatch.setattr(
            "tokenspeed.runtime.sampling.backends.ascend_full.resolve_draft_writer",
            lambda: None,
        )
    mapping = torch.arange(511, -1, -2, device="npu") if mapped else None
    sampler = backend.create_draft_sampler(
        runtime_states=states,
        input_buffers=buffers,
        spec_num_tokens=8,
        vocab_map=mapping,
    )
    backend._top_k_pool.fill_(1)
    backend._draft_coins.fill_(0.5)
    logits = torch.zeros((7, 4, 256 if mapped else 512), device="npu")
    logits[:, :, 10] = 2
    logits[0, 0, 8] = torch.nan
    logits[0, 1, 9] = torch.inf
    logits[0, 2] = -torch.inf
    out = torch.zeros((4, 8), dtype=torch.int32, device="npu")
    sampler.propose(logits, step=0, out=out[:, 1:])
    assert out[:, 1].tolist() == [0, 0, 0, 10]
    if mapped:
        out[:, 1:] = mapping[out[:, 1:].long()]
    states.publish_draft_window(slots, out, proposed=True)
    assert states.invalid_draft_rows(slots, out[:, 1:]).tolist() == [
        True,
        True,
        True,
        False,
    ]
    rows = states.bootstrap_draft_probs(slots)
    assert rows[:, 0].gather(1, out[:, 1:2].long()).flatten().tolist() == [0, 0, 0, 1]


def _new_per_request_backend(width, *, max_bs=4, max_pool=5):
    from tokenspeed.runtime.sampling.backends.ascend_full import (
        AscendFullSamplingBackend,
    )
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig

    return AscendFullSamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            sampling_stream="per-request",
            logprob_order="torch",
            enable_packed_verify=False,
            max_bs=max_bs,
            max_draft_tokens_per_req=width,
            max_req_pool_size=max_pool,
            vocab_size=512,
            device="npu",
            enable_tp_sync=False,
        )
    )


def test_per_request_verify_replays_in_npu_graph_and_matches_eager():
    from tokenspeed.runtime.layers.logits_processor_output import LogitsProcessorOutput
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    backend = _new_per_request_backend(8)
    slots = torch.tensor([4, 2, 1, 3], device="npu")
    params = [SamplingParams(temperature=1.0, seed=100 + s) for s in (1, 2, 3, 4)]
    backend.prepare_step([11, 12, 13, 14], [1, 2, 3, 4], params, num_tokens_per_req=8)

    # Non-uniform distribution across 4 tokens so acceptance & redraw depend on coins.
    logits = torch.full((32, 512), -100.0, device="npu")
    logits[:, 1:5] = torch.tensor([0.2, 0.5, -0.1, 0.4], device="npu")
    proposals = torch.zeros((6, 8, 512), device="npu")
    proposals[:, :7, 1:5] = 0.25
    candidates = torch.tensor(
        [[1, 2, 3, 4, 1, 2, 3, 4]] * 4, dtype=torch.int32, device="npu"
    )
    frontiers = torch.tensor([0, 10, 20, 30, 40, 0], dtype=torch.int32, device="npu")
    info = SamplingBatchInfo(
        req_pool_indices=slots.clone(),
        draft_probs=proposals,
        valid_cache_lengths=frontiers,
    )

    def run():
        return backend.verify(
            LogitsProcessorOutput(logits), info, candidates, tree=None
        )

    # Warm up Triton kernel before graph capture.
    run()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        g_tokens, g_lengths = run()

    # Mutate cache frontiers and permute slots (including padding slot 0), then replay.
    frontiers.copy_(
        torch.tensor([99, 55, 17, 83, 41, 0], dtype=torch.int32, device="npu")
    )
    info.req_pool_indices.copy_(torch.tensor([3, 1, 4, 0], device="npu"))
    backend._counts.zero_()
    graph.replay()
    replayed_tokens = g_tokens.clone()
    replayed_lengths = g_lengths.clone()

    backend._counts.zero_()
    eager_tokens, eager_lengths = run()
    assert torch.equal(replayed_tokens, eager_tokens)
    assert torch.equal(replayed_lengths, eager_lengths)


def test_per_request_batch_invariance_and_draft_domain_separation():
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.sampling.sampling_batch_info import SamplingBatchInfo
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    alone = _new_per_request_backend(4, max_bs=1, max_pool=5)
    batched = _new_per_request_backend(4, max_bs=4, max_pool=5)
    target_param = SamplingParams(temperature=1.0, seed=4242)
    alone.prepare_step([10], [1], [target_param], num_tokens_per_req=4)
    batched.prepare_step(
        [20, 21, 10, 22],
        [4, 2, 3, 1],
        [
            SamplingParams(temperature=1.0, seed=7),
            SamplingParams(temperature=1.0, seed=8),
            target_param,
            SamplingParams(temperature=1.0, seed=9),
        ],
        num_tokens_per_req=4,
    )

    frontiers_alone = torch.tensor([0, 12, 0, 0, 0, 0], dtype=torch.int32, device="npu")
    frontiers_batch = torch.tensor(
        [0, 5, 9, 12, 19, 0], dtype=torch.int32, device="npu"
    )
    vc_alone, vf_alone = alone._verification_coins(
        SamplingBatchInfo(
            req_pool_indices=torch.tensor([1], device="npu"),
            valid_cache_lengths=frontiers_alone,
        ),
        1,
        4,
    )
    vc_batch, vf_batch = batched._verification_coins(
        SamplingBatchInfo(
            req_pool_indices=torch.tensor([4, 2, 3, 1], device="npu"),
            valid_cache_lengths=frontiers_batch,
        ),
        4,
        4,
    )
    assert torch.equal(vc_alone[0], vc_batch[2])
    assert torch.equal(vf_alone[0], vf_batch[2])

    # Draft proposals are also batch-invariant and domain-separated from verify coins.
    def draft_draws(backend, slots, frontiers, accept_len):
        states = RuntimeStates(5, 512, 512, 4, device="npu")
        states.init_draft_probs(spec_num_tokens=4, reject_threshold=2.0)
        states.valid_cache_lengths.copy_(frontiers)
        buffers = InputBuffers(5, 20, 5, device="npu")
        buffers.req_pool_indices_buf[: len(slots)].copy_(
            torch.tensor(slots, device="npu")
        )
        buffers.state_write_req_pool_indices_buf[: len(slots)].copy_(
            torch.tensor(slots, device="npu")
        )
        sampler = backend.create_draft_sampler(
            runtime_states=states,
            input_buffers=buffers,
            spec_num_tokens=4,
            vocab_map=None,
        )
        sampler.prepare_round(
            torch.tensor(accept_len, dtype=torch.int32, device="npu"), num_extends=0
        )
        return backend._draft_coins[: len(slots)].clone()

    dc_alone = draft_draws(alone, [1], frontiers_alone, [1])
    dc_batch = draft_draws(batched, [4, 2, 3, 1], frontiers_batch, [2, 3, 1, 1])
    assert torch.equal(dc_alone[0], dc_batch[2])
    # Same (seed=4242, position=13), verify vs draft must differ due to DRAFT_SEED_DOMAIN.
    assert not torch.equal(dc_alone[0], vc_alone[0, :3])
