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

"""GDN history through real verify, acceptance, graph replay and retraction."""

import sys
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.platform import current_platform

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))
from test.ci_system.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=45,
    suite="runtime-1gpu",
    disabled_on_runners=["amd-*"],
    disabled_on_runners_reason="Deferred WY requires NVIDIA SM90+",
)

if not torch.cuda.is_available() or not current_platform().is_hopper_plus:
    pytest.skip("deferred GDN requires NVIDIA SM90+", allow_module_level=True)
pytest.importorskip("cutlass")

from test.runtime.test_gdn_cute_dsl_replay import make_case

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode


def case(
    defer,
    history_capacity=None,
    gdn_verify_backend="triton",
    *,
    tokens=4,
    state_dtype=torch.bfloat16,
    enable_memory_saver=False,
    preallocate_workspace=True,
):
    return make_case(
        tokens=tokens,
        head_dim=128,
        value_head_dim=128,
        vheads=4,
        state_dtype=state_dtype,
        replay=True,
        tree=False,
        defer_recurrent_state=defer,
        history_capacity=history_capacity,
        gdn_verify_backend=gdn_verify_backend,
        enable_memory_saver=enable_memory_saver,
        preallocate_workspace=preallocate_workspace,
    )


def refresh(case, slots, *, pages=None, live_pages=None, execution_slots=None):
    count = len(slots)
    if case.execution_slots is not None:
        execution_slots = slots if execution_slots is None else execution_slots
        case.execution_slots[:count].copy_(torch.tensor(execution_slots))
        case.execution_slots[count:].fill_(3)
    live_pages = (
        [5 if slot == 1 else 6 for slot in slots] if live_pages is None else live_pages
    )
    reads = live_pages if pages is None else pages
    rows = list(zip(reads, live_pages)) + [(0, 0)] * (2 - count)
    block_table = torch.tensor(rows, device="cuda", dtype=torch.int32)
    case.backend.refresh_decode_metadata(
        2,
        count,
        torch.tensor([*slots, *([0] * (2 - count))], device="cuda", dtype=torch.int32),
        torch.full((2,), 16, device="cuda", dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
        for_graph_replay=False,
        block_tables={"linear_attention": block_table},
    )


def run(case, slots, frontier, stopped, accepted):
    case.backend.bind_request_stop_flags(stopped)
    case.backend.prepare_pending_recurrent_state(slots, frontier, allow_defer=True)
    output = case.forward()
    case.backend.prepare_recurrent_state_acceptance(stopped, frontier, allow_defer=True)
    case.backend.commit_verified_state(accepted, accepted_path=None)
    return output


def fold(case, *page_slots):
    case.backend.fold_deferred_state(
        {"linear_attention": torch.tensor(page_slots, dtype=torch.int32)},
        stream=torch.cuda.current_stream(),
    )


def conv(case):
    return case.pool.get_component(0, "conv_state")


def test_retained_history_folds_only_the_pages_listed_by_the_scheduler():
    reference, retained = case(False), case(False, 16)
    initial = retained.state[5:7].clone()
    initial_conv = conv(retained)[5:7].clone()
    slots = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    frontier = torch.zeros(10, device="cuda", dtype=torch.int32)
    stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
    accepted = torch.tensor([3, 2], device="cuda", dtype=torch.int32)
    refresh(reference, [1, 2])
    refresh(retained, [1, 2], execution_slots=[2, 1])
    run(reference, slots, frontier, stopped, accepted)
    run(retained, slots, frontier, stopped, accepted)
    torch.testing.assert_close(retained.state[5:7], initial)

    torch.testing.assert_close(conv(retained)[5:7], initial_conv, atol=0, rtol=0)
    # The scheduler selected the owner of page 5, which runs in slot 2.
    for _ in range(2):
        fold(retained, (5, 2))
        torch.testing.assert_close(
            retained.state[5], reference.state[5], rtol=2e-2, atol=1e-3
        )
        torch.testing.assert_close(retained.state[6], initial[1], atol=0, rtol=0)
        torch.testing.assert_close(
            conv(retained)[5], conv(reference)[5], atol=0, rtol=0
        )
        torch.testing.assert_close(conv(retained)[6], initial_conv[1], atol=0, rtol=0)


def test_retained_commit_rejects_acceptance_without_a_prepared_round():
    value = case(False, 16)
    history = value.backend._retained_history
    assert history is not None
    slots = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    frontier = torch.zeros(10, device="cuda", dtype=torch.int32)
    stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
    accepted = torch.tensor([3, 2], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="requires a prepared round"):
        history.commit(accepted, stopped)
    refresh(value, [1, 2])
    run(value, slots, frontier, stopped, accepted)
    with pytest.raises(RuntimeError, match="requires a prepared round"):
        history.commit(accepted, stopped)


def test_retained_history_folds_only_when_the_next_window_no_longer_fits():
    reference, retained = case(False), case(True, 9)
    slots = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    frontier = torch.zeros(10, device="cuda", dtype=torch.int32)
    stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
    accepted = torch.tensor([3, 1], device="cuda", dtype=torch.int32)
    initial_base = retained.state[5:7].clone()

    def step():
        refresh(reference, [1, 2])
        refresh(retained, [1, 2])
        expected = run(reference, slots, frontier, stopped, accepted)
        actual = run(retained, slots, frontier, stopped, accepted)
        torch.testing.assert_close(actual, expected, atol=8e-4, rtol=2e-2)
        frontier.index_add_(0, slots.long(), accepted)

    for _ in range(2):
        step()
        torch.testing.assert_close(retained.state[5:7], initial_base, atol=0, rtol=0)
    after_two = reference.state[5].clone()
    step()
    torch.testing.assert_close(retained.state[5], after_two, atol=1e-3, rtol=2e-2)
    torch.testing.assert_close(retained.state[6], initial_base[1], atol=0, rtol=0)

    fold(retained, (6, 2))
    torch.testing.assert_close(
        retained.state[6], reference.state[6], atol=1e-3, rtol=2e-2
    )
    torch.testing.assert_close(retained.state[5], after_two, atol=1e-3, rtol=2e-2)
    fold(retained, (5, 1), (6, 2))
    torch.testing.assert_close(
        retained.state[5:7], reference.state[5:7], atol=1e-3, rtol=2e-2
    )


@pytest.mark.parametrize("backend", ["triton", "flashinfer", "flashinfer_paged"])
def test_retained_history_folds_before_another_request_reuses_the_execution_slot(
    backend,
):
    if backend != "triton" and torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("FlashInfer retained verify requires Rubin")
    reference, retained = case(False), case(True, 16, gdn_verify_backend=backend)
    frontier = torch.zeros(10, device="cuda", dtype=torch.int32)
    stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
    accepted = torch.tensor([2, 1], device="cuda", dtype=torch.int32)
    live = retained.state[5:7]
    if backend == "flashinfer_paged":
        # The live pages hold FP16 bases until their owners publish.
        initial_state = live.half()
        live = live.view(torch.float16)
    else:
        initial_state = live.clone()

    def step(request_slots, execution_slots):
        slots = torch.tensor(request_slots, device="cuda", dtype=torch.int32)
        refresh(reference, request_slots)
        refresh(retained, request_slots, execution_slots=execution_slots)
        expected = run(reference, slots, frontier, stopped, accepted)
        actual = run(retained, slots, frontier, stopped, accepted)
        torch.testing.assert_close(actual, expected, atol=8e-4, rtol=2e-2)
        frontier.index_add_(0, slots.long(), accepted)

    # Request slot 8 is outside the execution arena. It keeps execution slot 1
    # even when its batch row changes.
    step([8, 1], [1, 2])
    step([1, 8], [2, 1])
    assert torch.equal(live, initial_state)

    # Retraction publishes the old owner's checkpoint before its slot is reused.
    fold(retained, (6, 1))
    retained.backend.reset_execution_workspace(
        torch.tensor([1], device="cuda"), stream=torch.cuda.current_stream()
    )
    torch.testing.assert_close(
        retained.state[6], reference.state[6], atol=1e-3, rtol=2e-2
    )
    assert torch.equal(live[0], initial_state[0])
    # Give a different request the same slot and page with a new checkpoint.
    for value in (reference, retained):
        value.state[6].copy_(value.state[7])
        conv(value)[6].copy_(conv(value)[7])
    step([7, 1], [1, 2])
    fold(retained, (6, 1), (5, 2))
    torch.testing.assert_close(
        retained.state[5:7], reference.state[5:7], atol=1e-3, rtol=2e-2
    )


@pytest.mark.parametrize("capacity", [6, 16])
def test_retained_history_copies_or_folds_the_base_when_the_page_moves(capacity):
    regular, retained = case(False), case(False, capacity)
    slots = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
    frontier = torch.zeros(10, device="cuda", dtype=torch.int32)
    stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
    accepted = torch.tensor([3], device="cuda", dtype=torch.int32)
    base = retained.state[5].clone()
    original_taps = conv(retained)[5].clone()
    live_taps = conv(retained)[7].clone()
    for value in (regular, retained):
        refresh(value, [1])
        run(value, slots, frontier, stopped, accepted)
    dense_prefix = regular.state[5].clone()
    frontier[1] = 3

    for value in (regular, retained):
        refresh(value, [1], pages=[5], live_pages=[7])
    expected = run(regular, slots, frontier, stopped, accepted)
    actual = run(retained, slots, frontier, stopped, accepted)
    torch.testing.assert_close(actual[:, :4], expected[:, :4], rtol=2e-2, atol=8e-4)
    torch.testing.assert_close(retained.state[5], base, atol=0, rtol=0)
    torch.testing.assert_close(conv(retained)[5], original_taps, atol=0, rtol=0)
    torch.testing.assert_close(conv(retained)[7], live_taps, atol=0, rtol=0)
    if capacity >= 7:
        torch.testing.assert_close(retained.state[7], base, atol=0, rtol=0)
    else:
        torch.testing.assert_close(
            retained.state[7], dense_prefix, rtol=2e-2, atol=1e-3
        )

    fold(retained, (7, 1))
    torch.testing.assert_close(
        retained.state[7], regular.state[7], rtol=2e-2, atol=1e-3
    )
    torch.testing.assert_close(conv(retained)[7], conv(regular)[7], atol=0, rtol=0)


def test_ordinary_decode_without_history_uses_no_verify_workspace():
    plain = case(False, tokens=1, preallocate_workspace=False)
    assert plain.backend.preallocate_verify_workspace(2, 4) == 0


@pytest.mark.parametrize("history_capacity", [16, None])
def test_startup_sizes_ordinary_history_with_the_effective_width(
    tmp_path, history_capacity
):
    from transformers import Qwen3_5Config, Qwen3_5TextConfig

    from tokenspeed.runtime.configs.model_config import ModelConfig
    from tokenspeed.runtime.layers.attention.registry import create_attn_components
    from tokenspeed.runtime.utils.server_args import ServerArgs

    Qwen3_5Config(
        architectures=["Qwen3_5ForConditionalGeneration"],
        text_config=Qwen3_5TextConfig(
            vocab_size=128,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=128,
            layer_types=["linear_attention", "full_attention"],
            full_attention_interval=2,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
        ),
    ).save_pretrained(tmp_path)
    args = ServerArgs(
        model=str(tmp_path),
        device="cuda",
        dtype="bfloat16",
        attention_backend="triton",
        world_size=1,
        max_model_len=256,
        max_num_seqs=2,
        mamba_ssm_dtype="bfloat16",
        # Ordinary decode retains history only when the capacity is set.
        linear_attn_history_capacity=history_capacity,
        speculative_algorithm=None,
        speculative_num_draft_tokens=4,
    )
    args.mapping.rank = 0
    model = ModelConfig(
        model_path=args.model,
        context_length=args.max_model_len,
        model_override_args="{}",
        dtype=args.dtype,
        server_args=args,
    )
    build = create_attn_components(
        args,
        model,
        gpu_id=0,
        rank=0,
        gpu_memory=0,
        graph_reserve_bytes=0,
        post_profile_bytes=0,
        probe_batch_rows=None,
        profiled_cache_bytes=64 << 20,
        reuse_target_backend=None,
        reuse_draft_backend=None,
    )
    assert build.attn_backend.spec_num_tokens == 1
    workspace = build.attn_backend.preallocate_verify_workspace(2, 1)
    assert (workspace > 0) == (history_capacity is not None)


def test_ordinary_decode_retains_history_until_the_slot_is_folded():
    regular, retained = case(False, tokens=1), case(False, 4, tokens=1)
    reqs = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    frontier = torch.zeros(10, device="cuda", dtype=torch.int32)
    stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
    accepted = torch.ones(2, device="cuda", dtype=torch.int32)
    original_state = retained.state[5:7].clone()
    original_conv = conv(retained)[5:7].clone()
    for _ in range(3):
        for name in ("mixed_qkv", "a", "b"):
            data = torch.randn_like(regular.inputs[name])
            regular.inputs[name].copy_(data)
            retained.inputs[name].copy_(data)
        for value in (regular, retained):
            refresh(value, [1, 2])
        expected = run(regular, reqs, frontier, stopped, accepted)
        actual = run(retained, reqs, frontier, stopped, accepted)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=8e-4)
        frontier.index_add_(0, reqs.long(), accepted)
    torch.testing.assert_close(retained.state[5:7], original_state, atol=0, rtol=0)
    torch.testing.assert_close(conv(retained)[5:7], original_conv, atol=0, rtol=0)
    fold(retained, (5, 1), (6, 2))
    torch.testing.assert_close(
        retained.state[5:7], regular.state[5:7], rtol=2e-2, atol=1e-3
    )
    torch.testing.assert_close(conv(retained)[5:7], conv(regular)[5:7], atol=0, rtol=0)


@pytest.mark.parametrize("backend", ["triton", "flashinfer", "flashinfer_paged"])
def test_prefill_restores_recurrent_history_into_the_gathered_input(backend):
    if backend != "triton" and torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("FlashInfer retained verify requires Rubin")
    regular, retained = case(False), case(False, 16, gdn_verify_backend=backend)
    reqs = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    frontier = torch.zeros(10, device="cuda", dtype=torch.int32)
    stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
    accepted = torch.tensor([3, 2], device="cuda", dtype=torch.int32)
    source, destination = torch.tensor(
        [[5], [7]], dtype=torch.int32, device="cuda"
    ).unbind(0)
    for value in (regular, retained):
        refresh(value, [1, 2])
        run(value, reqs, frontier, stopped, accepted)

    prior = retained.state[7].clone()
    initial, has_history = retained.backend._prepare_prefill_state_inputs(
        0, conv(retained), retained.state, source, destination, dtype=torch.float32
    )
    assert has_history.tolist() == [True]
    torch.testing.assert_close(
        initial[0], regular.state[5].float(), rtol=2e-2, atol=1e-3
    )
    torch.testing.assert_close(retained.state[7], prior, atol=0, rtol=0)
    torch.testing.assert_close(conv(retained)[7], conv(regular)[5], atol=0, rtol=0)

    fold(retained, (7, 1), (6, 2))
    torch.testing.assert_close(retained.state[7], prior, atol=0, rtol=0)
    torch.testing.assert_close(
        retained.state[6], regular.state[6], rtol=2e-2, atol=1e-3
    )


def test_mixed_prefill_restores_only_the_continuation():
    from test.runtime.test_gdn_state_paging import _extend_kwargs

    regular, retained = case(False), case(False, 16)
    slots = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    frontier = torch.zeros(10, device="cuda", dtype=torch.int32)
    stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
    accepted = torch.tensor([3, 2], device="cuda", dtype=torch.int32)
    original_state = retained.state[6].clone()
    original_taps = conv(retained)[6].clone()
    for value in (regular, retained):
        refresh(value, [1, 2], execution_slots=[2, 1])
        run(value, slots, frontier, stopped, accepted)
    frontier.index_add_(0, slots.long(), accepted)

    state_pages = torch.tensor([[5, 7], [6, 6]], dtype=torch.int32, device="cuda")
    for value in (regular, retained):
        value.backend.init_forward_metadata(
            2,
            1,
            slots,
            torch.tensor([7, 6], dtype=torch.int32, device="cuda"),
            ForwardMode.MIXED,
            block_tables={"linear_attention": state_pages},
            **_extend_kwargs(
                torch,
                torch.tensor([4], dtype=torch.int32),
                torch.tensor([3], dtype=torch.int32),
                "cuda",
            ),
        )
    for name in ("mixed_qkv", "a", "b"):
        data = torch.randn_like(regular.inputs[name]) * 0.1
        regular.inputs[name].copy_(data)
        retained.inputs[name].copy_(data)
    expected = regular.forward_with_metadata(ForwardMode.MIXED)
    actual = retained.forward_with_metadata(ForwardMode.MIXED)
    for value in (regular, retained):
        value.backend.commit_state_after_acceptance(
            accepted, num_extends=1, accepted_path=None
        )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=8e-4)
    torch.testing.assert_close(
        retained.state[7], regular.state[7], rtol=2e-2, atol=1e-3
    )
    torch.testing.assert_close(conv(retained)[7], conv(regular)[7], atol=0, rtol=0)
    torch.testing.assert_close(retained.state[6], original_state, atol=0, rtol=0)
    torch.testing.assert_close(conv(retained)[6], original_taps, atol=0, rtol=0)

    fold(retained, (6, 1))
    torch.testing.assert_close(
        retained.state[6], regular.state[6], rtol=2e-2, atol=1e-3
    )
    torch.testing.assert_close(conv(retained)[6], conv(regular)[6], atol=0, rtol=0)


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize(
    ("history_capacity", "backend"),
    [(None, "triton"), (9, "triton"), (9, "flashinfer"), (9, "flashinfer_paged")],
)
def test_repeated_steps_reorder_dropout_and_stop(graph, history_capacity, backend):
    if backend != "triton" and torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("FlashInfer retained verify requires Rubin")
    regular, deferred = (
        case(False),
        case(True, history_capacity, gdn_verify_backend=backend),
    )
    slots = torch.tensor([1, 8], device="cuda", dtype=torch.int32)
    frontiers = [torch.zeros(10, device="cuda", dtype=torch.int32) for _ in range(2)]
    stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
    accepted = torch.tensor([4, 4], device="cuda", dtype=torch.int32)
    for value in (regular, deferred):
        refresh(value, [1, 8], execution_slots=[1, 2])
    tape = None
    if graph:
        for _ in range(2):
            for value, frontier in zip((regular, deferred), frontiers):
                refresh(value, [1, 8], execution_slots=[1, 2])
                run(value, slots, frontier, stopped, accepted)
                frontier.index_add_(0, slots.long(), accepted)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        tape = torch.cuda.CUDAGraph()
        refresh(deferred, [1, 8], execution_slots=[1, 2])
        with torch.cuda.graph(tape, stream=stream):
            deferred.backend.prepare_pending_recurrent_state(
                slots, frontiers[1], allow_defer=True
            )
            graphed_output = deferred.forward()
        torch.cuda.current_stream().wait_stream(stream)
    schedule = [
        ([1, 8], [0, 4]),
        ([8, 1], [1, 2]),
        ([1], [3, 0]),
        ([8], [4, 0]),
        ([1, 8], [2, 1]),
        ([8, 1], [4, 4]),
    ]
    for step, (request_slots, lengths) in enumerate(schedule):
        slots.copy_(
            torch.tensor(
                [*request_slots, *([0] * (2 - len(request_slots)))],
                device="cuda",
                dtype=torch.int32,
            )
        )
        accepted.copy_(torch.tensor(lengths, device="cuda", dtype=torch.int32))
        if step == len(schedule) - 1:
            stopped[1] = True
        # Vary each round's actual convolution inputs rather than rereading one payload.
        for name in ("mixed_qkv", "a", "b"):
            data = torch.randn_like(regular.inputs[name]) * 0.1
            regular.inputs[name].copy_(data)
            deferred.inputs[name].copy_(data)
        if history_capacity is not None and len(request_slots) == 1:
            absent_page = 6 if request_slots[0] == 1 else 5
            old_state = deferred.state[absent_page].clone()
            old_conv = conv(deferred)[absent_page].clone()
        refresh(regular, request_slots)
        refresh(
            deferred,
            request_slots,
            execution_slots=[1 if slot == 1 else 2 for slot in request_slots],
        )
        expected = run(regular, slots, frontiers[0], stopped, accepted)
        if tape is None:
            actual = run(deferred, slots, frontiers[1], stopped, accepted)
        else:
            tape.replay()
            deferred.backend.prepare_recurrent_state_acceptance(
                stopped, frontiers[1], allow_defer=True
            )
            deferred.backend.commit_verified_state(
                accepted[: len(request_slots)], accepted_path=None
            )
            actual = graphed_output
        if history_capacity is not None and len(request_slots) == 1:
            torch.testing.assert_close(
                deferred.state[absent_page], old_state, atol=0, rtol=0
            )
            torch.testing.assert_close(
                conv(deferred)[absent_page], old_conv, atol=0, rtol=0
            )
        torch.testing.assert_close(
            actual[:, : len(request_slots) * 4],
            expected[:, : len(request_slots) * 4],
            rtol=2e-2,
            atol=8e-4,
        )
        for frontier in frontiers:
            frontier.index_add_(0, slots.long(), accepted)
    torch.testing.assert_close(
        deferred.state[5], regular.state[5], rtol=2e-2, atol=1e-3
    )
    if history_capacity is None:
        deferred.backend.materialize_recurrent_state(None)
    else:
        torch.testing.assert_close(conv(deferred)[5], conv(regular)[5], atol=0, rtol=0)
        fold(deferred, (6, 2))
    torch.testing.assert_close(
        deferred.state[5:7], regular.state[5:7], rtol=2e-2, atol=1e-3
    )
    torch.testing.assert_close(conv(deferred)[5:7], conv(regular)[5:7], atol=0, rtol=0)


def test_first_decode_commits_distinct_source_before_pending_and_masked_materialization():
    deferred = case(True)
    frontier = torch.zeros(4, device="cuda", dtype=torch.int32)
    stopped = torch.zeros(4, device="cuda", dtype=torch.bool)
    slots = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    accepted = torch.tensor([4, 2], device="cuda", dtype=torch.int32)
    refresh(deferred, [1, 2], pages=[2, 3])
    run(deferred, slots, frontier, stopped, accepted)
    pending = deferred.backend._pending_state
    assert not pending.valid.any().item()
    # A subsequent decode reads the live page in place and can defer replay.
    frontier.index_add_(0, slots.long(), accepted)
    refresh(deferred, [1, 2])
    run(deferred, slots, frontier, stopped, accepted)
    assert (pending.records[1:3, 1] >= 0).all().item()
    deferred.backend.materialize_recurrent_state(torch.tensor([1], device="cuda"))
    assert pending.records[1, 1].item() == -1
    assert pending.records[2, 1].item() >= 0
    deferred.backend.materialize_recurrent_state(None)
    assert not pending.valid.any().item()


def test_deferred_snapshot_matches_each_request_after_a_page_move():
    regular, deferred = case(False), case(True)
    frontier = torch.zeros(4, device="cuda", dtype=torch.int32)
    stopped = torch.zeros(4, device="cuda", dtype=torch.bool)
    slots = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    accepted = torch.tensor([1, 3], device="cuda", dtype=torch.int32)
    for value in (regular, deferred):
        refresh(value, [1, 2])
        run(value, slots, frontier, stopped, accepted)
    frontier.index_add_(0, slots.long(), accepted)

    slots.copy_(slots.flip(0))
    for value in (regular, deferred):
        refresh(value, [2, 1], pages=[4, 5])
        value.backend.prepare_pending_recurrent_state(slots, frontier, allow_defer=True)
    expected = regular.forward()
    actual = deferred.forward()
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=8e-4)
    # Request 2 changed source page. Its old prefix must land on page 6.
    torch.testing.assert_close(
        deferred.state[6], regular.state[6], rtol=2e-2, atol=1e-3
    )
    torch.testing.assert_close(deferred.state[4], regular.state[4], rtol=0, atol=0)


@pytest.mark.parametrize("history_capacity", [None, 9])
def test_padded_verify_commits_the_live_rotated_state(history_capacity):
    regular, deferred = case(False), case(True, history_capacity)
    slots = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
    frontier = torch.zeros(4, device="cuda", dtype=torch.int32)
    stopped = torch.zeros(4, device="cuda", dtype=torch.bool)
    accepted = torch.tensor([3], device="cuda", dtype=torch.int32)
    before = deferred.state[5:7].clone()
    for value in (regular, deferred):
        refresh(value, [1], pages=[2])
        run(value, slots, frontier, stopped, accepted)
    assert not torch.equal(regular.state[5], before[0])
    if history_capacity is not None:
        torch.testing.assert_close(deferred.state[5], deferred.state[2], atol=0, rtol=0)
        fold(deferred, (5, 1))
    torch.testing.assert_close(
        deferred.state[5], regular.state[5], rtol=2e-2, atol=1e-3
    )
    torch.testing.assert_close(deferred.state[6], before[1], rtol=0, atol=0)


def test_retracted_replay_metadata_round_trips_to_a_new_slot():
    from tokenspeed.runtime.execution.slot_state import SlotStateLayout

    value = case(True)
    slots = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    frontier = torch.zeros(10, device="cuda", dtype=torch.int32)
    stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
    accepted = torch.tensor([4, 2], device="cuda", dtype=torch.int32)
    refresh(value, [1, 2])
    run(value, slots, frontier, stopped, accepted)
    pending = value.backend._pending_state
    assert pending.records[1, 1].item() >= 0

    layout = SlotStateLayout(value.backend.slot_state_exporters())
    image = torch.empty(layout.nbytes, dtype=torch.uint8, pin_memory=True)
    write_stream = torch.cuda.Stream()
    load_stream = torch.cuda.Stream()
    value.backend.materialize_recurrent_state(slots[:1])
    write_stream.wait_stream(torch.cuda.current_stream())
    layout.export(1, image, write_stream, admission_id=17)
    load_stream.wait_stream(write_stream)
    layout.import_(3, image, load_stream, admission_id=17)
    torch.cuda.current_stream().wait_stream(load_stream)

    torch.testing.assert_close(pending.records[3], pending.records[1])
    assert pending.records[3, 1].item() == -1
    assert pending.records[3, 2].item() == 4


@pytest.mark.parametrize(
    "single_round, configured_capacity, width, enable_replay, backend",
    [
        (True, None, 4, True, "triton"),
        (False, None, 4, True, "triton"),
        (False, 9, 4, True, "triton"),
        (False, 9, 4, True, "flashinfer"),
        (False, 9, 4, True, "flashinfer_paged"),
        (True, 9, 4, True, "triton"),
        (False, None, 1, True, "triton"),
        (False, 9, 1, True, "triton"),
        (False, None, 1, False, "triton"),
    ],
)
def test_deferred_workspace_budget_matches_owned_storage(
    single_round, configured_capacity, width, enable_replay, backend
):
    from dataclasses import replace
    from test.runtime.test_gdn_state_paging import _mamba_config_pair

    from transformers import PretrainedConfig

    from tokenspeed.runtime.layers.attention.backends.state.gdn_pending import (
        deferred_gdn_metadata_bytes,
    )
    from tokenspeed.runtime.layers.attention.configs.linear_attn import LinearAttnConfig
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.qwen35 import (
        QwenGDNRecipe,
    )
    from tokenspeed.runtime.utils.server_args import ServerArgs

    history_capacity = (
        16
        if configured_capacity is None
        and not single_round
        and enable_replay
        and width > 1
        else configured_capacity
    )
    if backend != "triton" and torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("FlashInfer retained verify requires Rubin")
    deferred = case(
        single_round, history_capacity, tokens=width, gdn_verify_backend=backend
    )
    if history_capacity is None and width == 1:
        replay_bytes = 0
    elif history_capacity is None:
        pending = deferred.backend._pending_state
        metadata = deferred_gdn_metadata_bytes(
            layers=1, capacity=2, request_slot_count=10
        )
        assert pending.nbytes == pending.payload.nbytes + metadata
        replay_bytes = pending.nbytes + pending.parameters.nbytes
    else:
        history = deferred.backend._retained_history
        assert history.ring.shape[1] == 4
        replay_bytes = history.nbytes
    config, spec = _mamba_config_pair(
        torch,
        heads=2,
        head_dim=128,
        spec_tokens=width,
        max_bs=2,
        device="cuda",
        replay_ssm=True,
        draft_tree=False,
    )
    linear = replace(
        config.component(LinearAttnConfig),
        num_v_heads=4,
        history_capacity=configured_capacity,
        gdn_verify_backend=backend,
    )
    spec = replace(spec, cache_layer_types=("linear_attention", "full_attention"))
    config = replace(config, components=(spec, linear), max_resident_requests=8)
    args = ServerArgs(
        model="unused",
        enable_deferred_gdn_state=single_round,
        enable_replay_ssm=enable_replay,
        linear_attn_history_capacity=configured_capacity,
        mamba_ssm_dtype="bfloat16",
        speculative_algorithm="MTP" if width > 1 else None,
        speculative_num_steps=width - 1,
        speculative_num_draft_tokens=width,
        speculative_eagle_topk=1,
    )
    recipe = QwenGDNRecipe(
        server_args=args,
        model_config=None,
        attn_config=config,
        draft_model_config=(
            PretrainedConfig(num_attention_layers=1) if width > 1 else None
        ),
        draft_attn_config=config if width > 1 else None,
        cache_budget_bytes=1 << 28,
        probe_batch_rows=None,
        decode_input_tokens=width,
        overlap_schedule_depth=1,
    )
    assert linear.history_capacity == history_capacity
    if history_capacity is None and width > 1:
        assert recipe._replay_payload_bytes(width) == replay_bytes
        return

    assert recipe.workspace_bytes() == replay_bytes
    assert deferred.backend.preallocate_verify_workspace(2, width) == replay_bytes
    if history_capacity is not None:
        with pytest.raises(ValueError, match="differs from the target width"):
            deferred.backend.preallocate_verify_workspace(2, width + 1)

    from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp import (
        Qwen4ExpBackend,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.qwen4_exp import (
        Qwen4ExpRecipe,
    )

    qwen4 = Qwen4ExpRecipe(
        server_args=args,
        model_config=PretrainedConfig(
            hf_text_config=PretrainedConfig(
                ple_layer_ids=(1,),
                short_conv_layer_ids=(1,),
                ngram_context_len=2,
                short_conv_state_shape=(4, 3),
            )
        ),
        attn_config=config,
        draft_model_config=recipe.draft_model_config,
        draft_attn_config=recipe.draft_attn_config,
        cache_budget_bytes=1 << 28,
        probe_batch_rows=None,
        decode_input_tokens=width,
        overlap_schedule_depth=1,
    )
    if width == 1:
        backend = Qwen4ExpBackend(config, deferred.backend, None, None)
        assert qwen4.workspace_bytes() == replay_bytes
        assert backend.preallocate_verify_workspace(2, width) == replay_bytes
    else:
        # PLE stages 16 bytes of context and 24 bytes of conv state per row.
        # It also reserves an int64 source and destination index per request
        # and a destination stride for its one convolution layer.
        ple_bytes = 2 * (width + 1) * 40 + (2 * 2 + 1) * 8
        assert qwen4.workspace_bytes() == replay_bytes + ple_bytes


def test_graph_target_with_eager_acceptance_reenables_deferral_after_prefill():
    regular, deferred = case(False), case(True)
    slots = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    frontiers = [torch.zeros(10, device="cuda", dtype=torch.int32) for _ in range(2)]
    stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
    accepted = torch.tensor([4, 2], device="cuda", dtype=torch.int32)
    for _ in range(2):
        for value, frontier in zip((regular, deferred), frontiers):
            refresh(value, [1, 2])
            run(value, slots, frontier, stopped, accepted)
            frontier.index_add_(0, slots.long(), accepted)
    refresh(deferred, [1, 2])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    tape = torch.cuda.CUDAGraph()
    # The production runner replays target/draft work, then accepts eagerly.
    with torch.cuda.graph(tape, stream=stream):
        deferred.backend.prepare_pending_recurrent_state(
            slots, frontiers[1], allow_defer=True
        )
        output = deferred.forward()
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(3):
        deferred.backend.prepare_pending_recurrent_state(
            slots, frontiers[1], allow_defer=False
        )
        for value in (regular, deferred):
            refresh(value, [1, 2])
        expected = run(regular, slots, frontiers[0], stopped, accepted)
        tape.replay()
        deferred.backend.prepare_recurrent_state_acceptance(
            stopped, frontiers[1], allow_defer=True
        )
        deferred.backend.commit_verified_state(accepted, accepted_path=None)
        assert deferred.backend._pending_state.valid.any().item()
        torch.testing.assert_close(output, expected, rtol=2e-2, atol=8e-4)
        for frontier in frontiers:
            frontier.index_add_(0, slots.long(), accepted)
    deferred.backend.materialize_recurrent_state(None)
    torch.testing.assert_close(
        deferred.state[5:7], regular.state[5:7], rtol=2e-2, atol=1e-3
    )


def test_runtime_release_retires_replay_on_the_execution_stream():
    from dataclasses import dataclass
    from test.runtime.test_rust_host import _data_plane, _resolved

    import msgspec
    from tokenspeed_engine.scheduler import (
        AttnKind,
        CacheGroupConfig,
        ExecutionEvent,
        ForwardEvent,
        RequestSpec,
        Scheduler,
        SchedulerConfig,
    )

    from tokenspeed.runtime.execution.device import DeviceHandle
    from tokenspeed.runtime.execution.types import ModelExecutionResult
    from tokenspeed.runtime.layers.attention.backends.state.gdn import GdnAttnBackend

    config = SchedulerConfig()
    config.prefix_granularity = 16
    config.max_scheduled_tokens = 16
    config.max_batch_size = 2
    config.max_resident_requests = 2
    config.num_device_pages = 64
    config.num_snapshot_pages = 1
    config.overlap_schedule_depth = 0
    config.decode_input_tokens = 4
    config.disable_l2_cache = True
    config.cache_groups = [
        CacheGroupConfig(
            group_id="full",
            block_granularity=16,
            total_pages=64,
            attn_kind=AttnKind.Full,
        )
    ]
    scheduler = Scheduler(config)
    requests = []
    for rid, prompt in (("finished", [1, 2, 3]), ("aborted", [7, 8, 9])):
        request = RequestSpec()
        request.request_id = rid
        request.tokens = prompt
        request.max_new_tokens = 32
        requests.append(request)
    scheduler.submit_requests(requests)
    scheduler.next_execution_plan()
    prefill_results = ExecutionEvent()
    for request in requests:
        result = ForwardEvent.ExtendResult()
        result.request_id, result.tokens = request.request_id, [4]
        prefill_results.add_event(result)
    scheduler.advance(prefill_results)
    decode = scheduler.next_execution_plan()
    decode_results = ExecutionEvent()
    for request in requests:
        result = ForwardEvent.ExtendResult()
        result.request_id, result.tokens = request.request_id, [5, 6, 7, 8]
        decode_results.add_event(result)
    finish = ForwardEvent.Finish()
    finish.request_id = requests[0].request_id
    abort = ForwardEvent.Abort()
    abort.request_id = requests[1].request_id
    scheduler.advance(decode_results.add_event(finish).add_event(abort))
    assert scheduler.active_lcm_blocks() == 0

    value, reference = case(True), case(False)
    request_slots = decode.forward[0].request_pool_indices
    slots = torch.tensor(request_slots, device="cuda", dtype=torch.int32)
    frontier = torch.zeros(10, device="cuda", dtype=torch.int32)
    stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
    accepted = torch.tensor([4, 2], device="cuda", dtype=torch.int32)
    refresh(reference, request_slots)
    run(reference, slots, frontier, stopped, accepted)

    @dataclass
    class Executor:
        # Model weights/drafting are absent; all state and CUDA work is real.
        attn_backend: GdnAttnBackend
        execution_stream: torch.cuda.Stream
        default_stream: torch.cuda.Stream
        device: str = "cuda"
        device_module: object = torch.cuda

        def complete_pending_drafting(self):
            pass

        def copy_cache_pages(self, copies):
            # The scheduler's full-attention fixture does not supply model KV.
            assert set(copies) == {"full"}

        def zero_cache_pages(self, pages, *, stream):
            assert set(pages) == {"full"}

        def execute_forward_op(self, *_args, **_kwargs):
            with torch.cuda.stream(self.execution_stream):
                refresh(value, request_slots)
                run(value, slots, frontier, stopped, accepted)
            return ModelExecutionResult(torch.ones(2, dtype=torch.int32))

    executor = Executor(value.backend, torch.cuda.Stream(), torch.cuda.current_stream())
    executor.execution_stream.wait_stream(executor.default_stream)
    handle = DeviceHandle(executor, fence_l2_transfers_before_forward=False)
    plane = _data_plane(
        handle,
        defer_recurrent_state=value.backend.replay_retirement_enabled(),
    )
    assert plane.replay_retirement_enabled()
    rids = [request.request_id for request in requests]
    plane.admit(
        [
            (rid, index, msgspec.msgpack.encode(_resolved(rid)), [], 128, None)
            for index, rid in enumerate(rids, 1)
        ]
    )
    plane.execute(decode, None, None, None, (None, 0), None)
    previous_debug = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        plane.release(rids, retirement_id=1)
        # An unscheduled admission can exit without acquiring a slot. Its
        # fence still follows the earlier batch's materialization.
        plane.admit(
            [
                (
                    "waiting",
                    3,
                    msgspec.msgpack.encode(_resolved("waiting")),
                    [],
                    128,
                    None,
                )
            ]
        )
        plane.release(["waiting"], retirement_id=2)
    finally:
        torch.cuda.set_sync_debug_mode(previous_debug)
    executor.default_stream.synchronize()
    torch.testing.assert_close(
        value.state[5:7], reference.state[5:7], rtol=2e-2, atol=1e-3
    )
    assert plane.poll_replay_retirement() == 2
    assert not value.backend._pending_state.valid.any().item()
    assert handle.poll_cache_results() == []


def test_pending_metadata_and_mode_switch_materialization_do_not_recompile():
    import importlib.util
    from pathlib import Path

    from tokenspeed_kernel.ops.attention.gdn._triton.pending import pending_metadata
    from tokenspeed_kernel.ops.attention.gdn.triton import (
        _gdn_replay_commit_kernel,
        _gdn_replay_commit_ring_kernel,
        _gdn_selected_requests,
    )

    path = Path(__file__).resolve().parents[2] / "tokenspeed-kernel/test/utils.py"
    spec = importlib.util.spec_from_file_location("gdn_kernel_test_utils", path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    value = case(True)
    slots = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    retiring_slots = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int64)[1:]
    frontier = torch.zeros(10, device="cuda", dtype=torch.int32)
    stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
    accepted = torch.tensor([4, 2], device="cuda", dtype=torch.int32)
    # Startup capture prepares the target's metadata; acceptance is warmed
    # by workspace construction and must compile nothing on its first use.
    refresh(value, [1, 2])
    value.backend.prepare_pending_recurrent_state(
        torch.zeros_like(slots), frontier, allow_defer=True
    )
    with helper.assert_no_triton_compile(
        pending_metadata,
        _gdn_replay_commit_kernel,
        _gdn_replay_commit_ring_kernel,
        _gdn_selected_requests,
    ):
        refresh(value, [1, 2])
        run(value, slots, frontier, stopped, accepted)
        frontier.index_add_(0, slots.long(), accepted)
        value.backend.materialize_recurrent_state(retiring_slots[:1])
        pending = value.backend._pending_state
        assert pending is not None
        pending.discard(retiring_slots)
        value.backend.materialize_recurrent_state(retiring_slots[:0])
        refresh(value, [1])
        run(value, slots[:1], frontier, stopped, accepted[:1])
        value.backend.prepare_pending_recurrent_state(
            slots, frontier, allow_defer=False
        )


@pytest.mark.parametrize("history_capacity", [None, 9])
def test_discarded_replay_cannot_write_to_the_next_owner_of_the_same_slot_and_page(
    history_capacity,
):
    value, reference = case(True, history_capacity), case(False)
    slots = torch.tensor([1, 0], device="cuda", dtype=torch.int64)
    frontier = torch.zeros(10, device="cuda", dtype=torch.int32)
    stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
    accepted = torch.tensor([4, 0], device="cuda", dtype=torch.int32)
    refresh(value, [1])
    run(value, slots, frontier, stopped, accepted)
    state_before_discard = value.state[5].clone()
    if history_capacity is None:
        pending = value.backend._pending_state
        assert pending is not None
        pending.discard(slots[:1])
        value.backend.materialize_recurrent_state(slots[:1])
    else:
        value.backend.reset_execution_workspace(
            slots[:1], stream=torch.cuda.current_stream()
        )
        fold(value, (5, 1))
    torch.testing.assert_close(value.state[5], state_before_discard, rtol=0, atol=0)

    # The new owner starts at the same frontier on the same page. Only the
    # discarded replay would distinguish it from a fresh reference forward.
    frontier[1] = 4
    value.state[5].copy_(reference.state[5])
    conv = value.pool.get_component(0, "conv_state")
    conv[5].copy_(reference.pool.get_component(0, "conv_state")[5])
    refresh(value, [1])
    refresh(reference, [1])
    actual = run(value, slots, frontier, stopped, accepted)
    expected = run(reference, slots, frontier, stopped, accepted)
    torch.testing.assert_close(actual[:, :4], expected[:, :4], rtol=2e-2, atol=8e-4)


@pytest.mark.parametrize("backend", ["flashinfer", "flashinfer_paged"])
def test_flashinfer_retirement_then_padded_replay(backend):
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("FlashInfer retained verify requires Rubin")
    ref, fi = case(False), case(False, 16, gdn_verify_backend=backend)
    requests = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
    frontier = torch.zeros_like(stopped, dtype=torch.int32)
    for rows, accepts, exits in [
        ([1, 2], [3, 2], []),
        ([1, 2], [2, 1], [2]),
        ([1], [3], []),
        ([1], [1], [1]),
    ]:
        count = len(rows)
        stopped.fill_(False)
        stopped[exits] = True
        keep = requests.new_tensor(accepts)
        for value in [ref, fi]:
            refresh(value, rows)
        expected = run(ref, requests, frontier, stopped, keep)
        actual = run(fi, requests, frontier, stopped, keep)
        torch.testing.assert_close(
            actual[:, : count * 4], expected[:, : count * 4], atol=8e-4, rtol=2e-2
        )
        if count == 1:
            assert actual[:, 4:].count_nonzero() == 0
        for slot in exits:
            page = 4 + slot
            torch.testing.assert_close(
                fi.state[page], ref.state[page], atol=1e-3, rtol=2e-2
            )
            torch.testing.assert_close(conv(fi)[page], conv(ref)[page], atol=0, rtol=0)
        frontier.index_add_(0, requests[:count].long(), keep)


@pytest.mark.parametrize("backend", ["triton", "flashinfer", "flashinfer_paged"])
def test_idle_replay_leaves_retained_history_untouched(backend):
    if backend != "triton" and torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("FlashInfer retained verify requires Rubin")
    value = case(False, 16, gdn_verify_backend=backend)
    slots = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    frontier = torch.zeros(10, device="cuda", dtype=torch.int32)
    stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
    accepted = torch.tensor([3, 2], device="cuda", dtype=torch.int32)
    refresh(value, [1, 2])
    run(value, slots, frontier, stopped, accepted)
    history = value.backend._retained_history
    private = (
        (history.state, history.keys, history.updates, history.gates)
        if backend != "triton"
        else (history.records,)
    )
    # Unused lanes may hold arbitrary floating-point bits, so compare bytes.
    tensors = [
        x[:, 1:3].view(torch.uint8) for x in (*private, history.ring) if x is not None
    ]
    tensors.append(value.state[5:7].view(torch.uint8))
    tensors.append(history.slot_state[1:3].view(torch.uint8))
    before = [x.clone() for x in tensors]
    # No row is live, so the verifier must skip the slots of the earlier round.
    refresh(value, [])
    value.forward()
    for actual, expected in zip(tensors, before, strict=True):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tokens,history_capacity", [(4, 16), (6, 32), (8, 32)])
def test_retained_history_selects_cute_dsl_and_does_not_recompile(
    state_dtype, tokens, history_capacity, tmp_path
):
    import importlib.util
    import json

    from tokenspeed_kernel.profiling import ShapeCapture

    if not current_platform().is_blackwell:
        pytest.skip("CuTeDSL retained GDN requires NVIDIA Blackwell")

    path = Path(__file__).resolve().parents[2] / "tokenspeed-kernel/test/utils.py"
    spec = importlib.util.spec_from_file_location("gdn_kernel_test_utils", path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)

    reference = case(False, tokens=tokens, state_dtype=state_dtype)
    retained = case(False, history_capacity, tokens=tokens, state_dtype=state_dtype)

    slots = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    frontiers = [torch.zeros(10, device="cuda", dtype=torch.int32) for _ in range(2)]
    stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
    accepted = torch.tensor(
        [tokens - 1, min(tokens, 2)], device="cuda", dtype=torch.int32
    )
    refresh(reference, [1, 2])
    refresh(retained, [1, 2])
    expected = run(reference, slots, frontiers[0], stopped, accepted)

    capture = ShapeCapture.get()
    previous_capture = capture.enabled
    capture.enabled = True
    try:
        actual = run(retained, slots, frontiers[1], stopped, accepted)
    finally:
        capture.enabled = previous_capture
    trace = tmp_path / "retained_dispatch.json"
    capture.dump(trace)
    records = [
        record
        for record in json.loads(trace.read_text())
        if record["mode"] == "gdn_decode_mtp"
    ]
    assert records
    assert records[-1]["kernel_name"] == "cute_dsl_gdn_decode_mtp_retained"

    torch.testing.assert_close(actual, expected, atol=8e-4, rtol=2e-2)
    for frontier in frontiers:
        frontier.index_add_(0, slots.long(), accepted)

    with helper.assert_no_cute_compile():
        for request_slots, lengths in (
            ([1, 2], [tokens, 1]),
            ([1], [tokens - 1, 0]),
            ([2, 1], [2, tokens]),
            ([1, 2], [tokens, tokens]),
        ):
            slots.copy_(
                torch.tensor(
                    [*request_slots, *([0] * (2 - len(request_slots)))],
                    device="cuda",
                    dtype=torch.int32,
                )
            )
            accepted.copy_(torch.tensor(lengths, device="cuda", dtype=torch.int32))
            refresh(reference, request_slots)
            refresh(retained, request_slots)
            expected = run(reference, slots, frontiers[0], stopped, accepted)
            actual = run(retained, slots, frontiers[1], stopped, accepted)
            torch.testing.assert_close(
                actual[:, : len(request_slots) * tokens],
                expected[:, : len(request_slots) * tokens],
                atol=8e-4,
                rtol=2e-2,
            )
            for frontier in frontiers:
                frontier.index_add_(0, slots.long(), accepted)

    fold(retained, (5, 1), (6, 2))
    torch.testing.assert_close(
        retained.state[5:7], reference.state[5:7], atol=1e-3, rtol=2e-2
    )


def test_flashinfer_paged_shared_prefix_move_and_stop():
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("requires SM107")
    dense = case(False, 16, "flashinfer")
    paged = case(False, 16, "flashinfer_paged")
    # An abandoned refresh, even with the same read and write page, must
    # leave both the checkpoint and a subsequent refresh intact.
    initial = paged.state[5:7].clone()
    refresh(paged, [1, 2])
    assert torch.equal(paged.state[5:7], initial)
    prefix = paged.state[4].clone()
    prefix_conv = conv(paged)[4].clone()
    frontier = torch.zeros(10, device="cuda", dtype=torch.int32)
    stopped = torch.zeros(10, device="cuda", dtype=torch.bool)
    slots = torch.tensor([8, 1], device="cuda", dtype=torch.int32)
    reads = [4, 4]
    for step in range(12):
        # Move one owner after a flush. Both started from the same prefix.
        live = [5 if step < 8 else 7, 6]
        accepted = torch.tensor(
            [step % 4 + 1, 4 - step % 4], device="cuda", dtype=torch.int32
        )
        stopped[8] = step == 11
        for value in (dense, paged):
            refresh(value, [8, 1], pages=reads, live_pages=live, execution_slots=[1, 2])
        expected = run(dense, slots, frontier, stopped, accepted)
        assert torch.equal(run(paged, slots, frontier, stopped, accepted), expected)
        assert torch.equal(paged.state[4], prefix)
        assert torch.equal(conv(paged)[4], prefix_conv)
        frontier.index_add_(0, slots.long(), accepted)
        reads = live
    for value in (dense, paged):
        fold(value, (6, 2))
    assert torch.equal(paged.state[6:8], dense.state[6:8])
    assert torch.equal(conv(paged)[6:8], conv(dense)[6:8])
