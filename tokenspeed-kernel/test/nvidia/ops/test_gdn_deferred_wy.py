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

"""Accepted-state fusion against an independent double-precision recurrence."""

from dataclasses import replace

import pytest
import torch
from tokenspeed_kernel import platform

# The CUDA driver bindings exist only on NVIDIA builds: skip before importing
# them, as test_gdn_wy_cute_dsl (whose helpers this test reuses) does.
if not platform.current_platform().is_hopper_plus:
    pytest.skip("CuTe GDN WY requires NVIDIA SM90+", allow_module_level=True)

from cuda.bindings import driver as cu
from test_gdn_wy_cute_dsl import make_case, recurrence, reference
from tokenspeed_kernel.ops.attention.gdn import (
    GdnConvolutionPendingReplay,
    GdnPendingReplay,
    gdn_decode_mtp,
)
from tokenspeed_kernel.ops.attention.gdn._cute_dsl import deferred_wy
from tokenspeed_kernel.ops.conv import causal_conv1d_update
from utils import assert_no_cute_compile, cuda_graph_edges, move_pages_past_int32


def accepted_state(case, counts):
    """FP64 state of each chain request after its first ``counts`` tokens."""
    _, states = recurrence(case)
    initial = case["initial_state"][case["initial_state_indices"].long()].double()
    steps = counts.long().to(states.device)
    accepted = states[torch.arange(states.shape[0]), (steps - 1).clamp_min(0)]
    return torch.where((steps > 0)[:, None, None, None], accepted, initial)


@pytest.mark.parametrize(
    ("strided", "state_scale", "strong_gate", "normalize"),
    [
        (False, 0.02, False, True),
        (False, 4.0, False, True),
        (False, 0.02, True, False),
        (True, 0.02, False, True),
        (True, 4.0, False, False),
        (True, 0.02, True, True),
    ],
)
def test_deferred_wy(state_scale, strong_gate, strided, normalize):
    case = make_case(
        batch=5,
        tokens=4,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        tree=False,
        strided=strided,
        heads=1,
        vheads=4,
    )
    case["use_qk_l2norm"] = normalize
    if not normalize:
        case["q"].mul_(128**-0.5)
        case["k"].mul_(128**-0.5)
    case["initial_state"].mul_(state_scale / 0.02)
    if strong_gate:
        case["a"].fill_(10)
    counts = torch.tensor([0, 1, 2, 3, 4], device="cuda", dtype=torch.int32)
    expected_state = accepted_state(case, counts)
    pending = make_pending(case, counts, capacity=5, bank=0)
    # Previous acceptance and current verification must use different inputs.
    # Otherwise replaying current K/V instead of the retained bank can pass.
    case["q"].neg_()
    case["k"].mul_(-0.75)
    case["v"].add_(0.125)
    case["a"].add_(0.25)
    case["b"].sub_(0.375)
    indices = case["initial_state_indices"]
    expected_case = dict(case)
    pool = case["initial_state"].double().clone()
    pool[indices.long()] = expected_state
    expected_case["initial_state"] = pool
    expected = reference(expected_case)
    actual = gdn_decode_mtp(**case, pending_replay=pending)
    torch.testing.assert_close(actual.double(), expected, rtol=8e-3, atol=5e-4)
    torch.testing.assert_close(
        case["initial_state"][indices.long()],
        expected_state.bfloat16(),
        rtol=8e-3,
        atol=5e-4,
    )


def make_pending(case, counts, *, capacity, bank):
    batch, tokens, heads, dim = case["k"].shape
    vheads = case["v"].shape[2]
    width = heads * dim + vheads * 128 + 2 * vheads
    payload = torch.zeros(
        2, 1, capacity * 4, width, device="cuda", dtype=torch.bfloat16
    )
    payload[bank, 0, : batch * 4].copy_(
        torch.cat(
            [
                case["k"].reshape(batch * tokens, -1),
                case["v"].reshape(batch * tokens, -1),
                case["a"].reshape(batch * tokens, -1),
                case["b"].reshape(batch * tokens, -1),
            ],
            -1,
        )
    )
    steps = torch.zeros(2, capacity, device="cuda", dtype=torch.int32)
    pages = torch.full((2, 1, capacity), -1, device="cuda", dtype=torch.int32)
    steps[bank, :batch].copy_(counts)
    pages[bank, 0, :batch].copy_(case["initial_state_indices"])
    return GdnPendingReplay(
        payload,
        0,
        torch.arange(batch, device="cuda", dtype=torch.int32) + bank * capacity,
        steps,
        pages,
        torch.tensor([1 - bank], device="cuda", dtype=torch.int32),
    )


@pytest.mark.parametrize(("batch", "heads", "vheads"), ((5, 1, 4), (32, 8, 24)))
def test_deferred_wy_replays_distinct_rank_weights_and_key_fragments(
    batch, heads, vheads
):
    case = make_case(
        batch=batch,
        tokens=4,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        tree=False,
        strided=False,
        heads=heads,
        vheads=vheads,
    )
    previous = dict(case, k=torch.zeros_like(case["k"]), v=case["v"] + 0.25)
    for rank, (first, second) in enumerate(((0, 7), (29, 35), (52, 63), (111, 125))):
        previous["k"][:, rank, :, first] = 0.1875 * (rank + 1)
        previous["k"][:, rank, :, second] = -0.3125
    gates = torch.tensor([-5.0, -0.5, 0.75, -3.0], device="cuda", dtype=torch.bfloat16)
    previous["a"] = gates[None, :, None].expand_as(case["a"])
    counts = torch.arange(batch, device="cuda", dtype=torch.int32) % 5
    pending = make_pending(previous, counts, capacity=batch + 2, bank=1)

    expected_state = accepted_state(previous, counts)
    indices = case["initial_state_indices"].long()
    verify_state = case["initial_state"].double()
    verify_state[indices] = expected_state
    expected = reference(dict(case, initial_state=verify_state))

    actual = gdn_decode_mtp(**case, pending_replay=pending)
    torch.testing.assert_close(actual.double(), expected, rtol=8e-3, atol=5e-4)
    torch.testing.assert_close(
        case["initial_state"][indices], expected_state.bfloat16(), rtol=8e-3, atol=5e-4
    )


@pytest.mark.parametrize("prepared_lengths", [False, True])
def test_deferred_wy_runtime_batch_capacity_bank_and_scale_do_not_recompile(
    prepared_lengths, monkeypatch
):
    assert platform.pdl_enabled()
    monkeypatch.setattr(deferred_wy, "_COMPILED", {})
    cases = []
    for batch, capacity, bank in ((1, 2, 0), (3, 17, 1), (17, 48, 0)):
        case = make_case(
            batch=batch,
            tokens=4,
            dtype=torch.bfloat16,
            state_dtype=torch.bfloat16,
            tree=False,
            strided=False,
            heads=1,
            vheads=4,
        )
        counts = torch.arange(batch, device="cuda", dtype=torch.int32) % 5
        pending = make_pending(case, counts, capacity=capacity, bank=bank)
        if prepared_lengths:
            pending = replace(pending, steps=counts[None])
        cases.append((case, pending))
    case, pending = cases[0]
    expected = reference(case)  # The first call accepts zero previous tokens.
    output = gdn_decode_mtp(**case, pending_replay=pending)
    torch.testing.assert_close(output.double(), expected, rtol=8e-3, atol=5e-4)
    # One narrow layout, separate and packed wide Q/K, and retained keys
    # for packed Q/K with prepared lengths cover all standalone launches.
    (variants,) = deferred_wy._COMPILED.values()
    assert len(variants) <= 3 + int(prepared_lengths)
    with assert_no_cute_compile():
        for case, pending in cases[1:]:
            case["scale"] = 0.23
            result = gdn_decode_mtp(**case, pending_replay=pending)
            assert torch.isfinite(result).all().item()


def test_deferred_wy_state_offsets_exceed_int32():
    case = make_case(
        batch=2,
        tokens=4,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        tree=False,
        strided=False,
        heads=1,
        vheads=4,
    )
    counts = torch.tensor([4, 2], device="cuda", dtype=torch.int32)
    expected_state = accepted_state(case, counts)
    expected_case = dict(case)
    pool = case["initial_state"].double().clone()
    pool[case["initial_state_indices"].long()] = expected_state
    expected_case["initial_state"] = pool
    expected = reference(expected_case)
    (large,), indices = move_pages_past_int32(
        (case["initial_state"],), case["initial_state_indices"]
    )
    case["initial_state"], case["initial_state_indices"] = large, indices
    pending = make_pending(case, counts, capacity=3, bank=1)
    output = gdn_decode_mtp(**case, pending_replay=pending)
    torch.testing.assert_close(output.double(), expected, rtol=8e-3, atol=5e-4)
    torch.testing.assert_close(
        large[indices.long()], expected_state.bfloat16(), rtol=8e-3, atol=5e-4
    )


@pytest.mark.parametrize(
    ("batch", "heads", "vheads"),
    [(1, 16, 48), (16, 16, 48), (32, 8, 24), (64, 8, 24), (128, 4, 12)],
)
def test_deferred_wy_real_model_geometry(batch, heads, vheads):
    case = make_case(
        batch=batch,
        tokens=4,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        tree=False,
        strided=False,
        heads=heads,
        vheads=vheads,
    )
    counts = torch.arange(batch, device="cuda", dtype=torch.int32) % 5
    if batch == 1:
        counts.fill_(4)
    expected_state = accepted_state(case, counts)
    pending = make_pending(case, counts, capacity=batch + 1, bank=1)
    case["k"].neg_()
    case["v"].add_(0.125)
    expected_case = dict(case)
    indices = case["initial_state_indices"].long()
    pool = case["initial_state"].double().clone()
    pool[indices] = expected_state
    expected_case["initial_state"] = pool
    actual = gdn_decode_mtp(**case, pending_replay=pending)
    torch.testing.assert_close(
        actual.double(), reference(expected_case), rtol=8e-3, atol=5e-4
    )
    torch.testing.assert_close(
        case["initial_state"][indices], expected_state.bfloat16(), rtol=8e-3, atol=5e-4
    )


@pytest.mark.parametrize(
    ("batch", "heads", "vheads", "packed_qk"),
    (
        (63, 4, 12, False),
        (64, 4, 12, False),
        (32, 8, 24, True),
        (64, 4, 12, True),
    ),
)
def test_deferred_wy_graph_replays_both_payload_banks(batch, heads, vheads, packed_qk):
    case = make_case(
        batch=batch,
        tokens=4,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        tree=False,
        strided=False,
        heads=heads,
        vheads=vheads,
    )
    rows = torch.arange(batch, device="cuda", dtype=torch.int32)
    previous = (
        dict(case, k=-case["k"], v=case["v"] + 0.125),
        dict(case, k=case["k"] * 0.75, b=case["b"] - 0.375),
    )
    counts = (rows % 5, (rows + 2) % 5)
    pending = make_pending(previous[0], counts[0], capacity=batch + 1, bank=0)
    other = make_pending(previous[1], counts[1], capacity=batch + 1, bank=1)
    pending.payload[1].copy_(other.payload[1])
    pending.pages[1].copy_(other.pages[1])
    pending.steps[1].copy_(other.steps[1])

    state = case["initial_state"]
    initial = state.clone()
    indices = case["initial_state_indices"].long()
    gdn_decode_mtp(**case, pending_replay=pending)
    if packed_qk:
        # Warmup starts with separate allocations. Verify the packed views
        # can enter the captured forward without triggering compilation.
        qk = torch.cat((case["q"], case["k"]), dim=2)
        case["q"], case["k"] = qk.split(heads, dim=2)
    graph = torch.cuda.CUDAGraph()
    with assert_no_cute_compile(), torch.cuda.graph(graph):
        actual = gdn_decode_mtp(**case, pending_replay=pending)
    state.copy_(initial)

    for bank in (0, 1, 0, 1):
        payload_case = previous[bank]
        pending.rows.copy_(rows + bank * pending.steps.shape[1])
        pending.write_bank.fill_(1 - bank)
        committed = state.clone()
        accepted = accepted_state(
            dict(payload_case, initial_state=committed), counts[bank]
        )
        verify_state = committed.double()
        verify_state[indices] = accepted
        expected = reference(dict(case, initial_state=verify_state))

        graph.replay()
        committed[indices] = accepted.bfloat16()
        torch.testing.assert_close(actual.double(), expected, rtol=8e-3, atol=5e-4)
        torch.testing.assert_close(state, committed, rtol=8e-3, atol=5e-4)


def _checked(result):
    assert result[0] == cu.CUresult.CUDA_SUCCESS, result
    return result[1:]


def _graph_kernel_edges(graph):
    """Return (source name, target name, dependency type) for each graph edge."""
    sources, targets, edge_types = cuda_graph_edges(graph)
    names = {}
    for handle in dict.fromkeys(sources + targets):
        node = cu.CUgraphNode(handle)
        (kind,) = _checked(cu.cuGraphNodeGetType(node))
        if kind == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            (params,) = _checked(cu.cuGraphKernelNodeGetParams(node))
            (name,) = _checked(cu.cuFuncGetName(params.func))
            names[handle] = name.decode()
    return [
        (names.get(source, ""), names.get(target, ""), edge_type)
        for source, target, edge_type in zip(sources, targets, edge_types)
    ]


@pytest.mark.parametrize(
    ("batch", "heads", "vheads"),
    [(32, 8, 24), (64, 8, 24), (40, 16, 48), (48, 16, 48)],
)
def test_deferred_wy_graph_waits_for_convolution_with_prepared_prefix(
    batch, heads, vheads
):
    assert platform.pdl_enabled()
    case = make_case(
        batch=batch,
        tokens=4,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        tree=False,
        strided=False,
        heads=heads,
        vheads=vheads,
    )
    previous = dict(case, k=-case["k"], v=case["v"] + 0.125)
    counts = torch.arange(batch, device="cuda", dtype=torch.int32) % 5
    payload = make_pending(previous, counts, capacity=batch + 1, bank=0)
    lengths = torch.empty_like(counts)
    pending = GdnConvolutionPendingReplay(
        payload.payload,
        payload.layer,
        payload.rows,
        lengths[None],
        payload.pages,
        payload.write_bank,
    )

    widths = (heads * 128, heads * 128, vheads * 128)
    mixed = torch.cat(tuple(case[name].flatten(2) for name in ("q", "k", "v")), dim=2)
    conv_output = torch.empty_like(mixed)
    width = mixed.shape[-1]
    conv_state = mixed.new_zeros((batch, 4, width)).transpose(1, 2)
    weight = mixed.new_zeros((width, 2))
    weight[:, -1].fill_(1)
    qkv = tuple(part.unflatten(2, (-1, 128)) for part in conv_output.split(widths, 2))
    verify = dict(case, q=qkv[0], k=qkv[1], v=qkv[2])

    def step():
        lengths.copy_(counts)
        causal_conv1d_update(
            mixed.transpose(1, 2),
            conv_state,
            weight,
            parent_indices=None,
            ready_history_row_step=None,
            out=conv_output.transpose(1, 2),
        )
        return gdn_decode_mtp(**verify, pending_replay=pending)

    state = case["initial_state"]
    initial = state.clone()
    initial_conv = conv_state.clone()
    initial_payload = payload.payload.clone()
    indices = case["initial_state_indices"].long()
    step()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with assert_no_cute_compile(), torch.cuda.graph(graph):
        actual = step()
    edges = _graph_kernel_edges(graph)
    convolution_dependencies = [
        edge_type
        for source, target, edge_type in edges
        if "causal_conv1d" in source and "GdnDeferredWYKernel" in target
    ]
    assert convolution_dependencies == [0], edges

    for _ in range(2):
        state.copy_(initial)
        conv_state.copy_(initial_conv)
        payload.payload.copy_(initial_payload)
        counts.add_(1).remainder_(5)
        mixed.neg_()
        accepted = accepted_state(previous, counts)
        expected_pool = initial.double()
        expected_pool[indices] = accepted
        q, k, v = tuple(part.unflatten(2, (-1, 128)) for part in mixed.split(widths, 2))
        expected = reference(dict(case, q=q, k=k, v=v, initial_state=expected_pool))

        graph.replay()
        first_output = actual.clone()
        first_state = state.clone()
        first_conv = conv_state.clone()
        first_payload = payload.payload.clone()
        state.copy_(initial)
        conv_state.copy_(initial_conv)
        payload.payload.copy_(initial_payload)
        graph.replay()
        torch.testing.assert_close(actual, first_output, rtol=0, atol=0)
        torch.testing.assert_close(state, first_state, rtol=0, atol=0)
        torch.testing.assert_close(conv_state, first_conv, rtol=0, atol=0)
        torch.testing.assert_close(payload.payload, first_payload, rtol=0, atol=0)
        torch.testing.assert_close(actual.double(), expected, rtol=8e-3, atol=5e-4)
        torch.testing.assert_close(
            state[indices], accepted.bfloat16(), rtol=8e-3, atol=5e-4
        )


def test_deferred_wy_rejects_non_k_last_state_rows():
    case = make_case(
        batch=2,
        tokens=4,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        tree=False,
        strided=False,
        heads=1,
        vheads=4,
    )
    counts = torch.tensor([1, 4], device="cuda", dtype=torch.int32)
    pending = make_pending(case, counts, capacity=2, bank=0)
    case["initial_state"] = case["initial_state"].transpose(-1, -2)
    with pytest.raises(ValueError, match="dense K-last state rows"):
        gdn_decode_mtp(**case, pending_replay=pending)
