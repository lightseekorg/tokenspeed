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

"""gfx950 Kimi-K3 KDA decode-verify front: one launch against the two it replaces, bit for bit."""

from __future__ import annotations

import pytest
import torch
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip(
        "AMD CDNA4 is required for the gfx950 KDA front tests",
        allow_module_level=True,
    )

from tokenspeed_kernel_amd.ops.gfx950.attention.kda.decode import (  # noqa: E402
    launch_gluon_kda_retained_verify_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.linear_attnres_partials_gfx950 import (  # noqa: E402
    launch_gluon_linear_attnres_partials_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.kda_front import (  # noqa: E402
    KdaFrontWorkspace,
    gluon_kimi_k3_kda_front_gfx950,
    kda_front_supported,
    kda_front_workspace_sizes,
    launch_gluon_kimi_k3_kda_front_gfx950,
)

# Kimi-K3.1 at TP8: 12 local heads of 128, the merged projection [q|k|v|g|f_a|beta|pad].
_HEADS, _DIM, _HIDDEN = 12, 128, 7168
_WIDTH = _HEADS * _DIM
_PROJECTION_ROWS = 4 * _WIDTH + _DIM + _HEADS + 4
_CAPACITY = 16
_EPS = 1e-6


def _inputs(batch: int, window: int, start: int, num_blocks: int, seed: int) -> dict:
    """One layer's operands: the projection's and partials', and the verify's caches at ``start`` records."""
    g = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, scale=1.0, dtype=torch.bfloat16):
        return (torch.randn(*shape, device="cuda", generator=g) * scale).to(dtype)

    rows = batch * window
    slots = pages = batch + 2
    state = randn(pages, _HEADS, _DIM, _DIM, scale=0.02, dtype=torch.float32)
    records = torch.zeros(slots, 3, _HEADS, _CAPACITY, _DIM, device="cuda")
    correction, key, decay = records.unbind(1)
    correction.normal_(std=0.02, generator=g)
    key.copy_(
        torch.nn.functional.normalize(
            randn(slots, _HEADS, _CAPACITY, _DIM, dtype=torch.float32), dim=-1
        )
    )
    decay.uniform_(0.7, 0.99, generator=g)
    length = torch.zeros(slots, 1, device="cuda", dtype=torch.int32)
    length[1 : batch + 1] = start
    live = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    return dict(
        hidden_states=randn(rows, _HIDDEN),
        weight=randn(_PROJECTION_ROWS, _HIDDEN, scale=0.006),
        blocks=randn(num_blocks, rows, _HIDDEN),
        score_weight_a=randn(_HIDDEN, scale=0.05),
        score_weight_b=randn(_HIDDEN, scale=0.05),
        verify=dict(
            qkv_ring=randn(slots, window + 3, 3 * _WIDTH, scale=0.5),
            qkv_ring_heads=torch.full((batch,), 3, device="cuda", dtype=torch.int32),
            conv_weights=randn(3 * _WIDTH, 4, scale=0.3),
            f_b_weight=randn(_WIDTH, _DIM, scale=0.05),
            A_log=randn(_HEADS, scale=0.1, dtype=torch.float32) - 1.0,
            dt_bias=randn(_WIDTH, scale=0.1, dtype=torch.float32),
            state_pool=state,
            read_indices=live.clone(),
            query_start_loc=torch.arange(batch + 1, device="cuda", dtype=torch.int32)
            * window,
            correction=correction,
            retained_key=key,
            retained_decay=decay,
            retained_length=length,
            live_indices=live,
            record_slots=torch.arange(1, batch + 1, device="cuda", dtype=torch.int64),
            num_heads=_HEADS,
            head_dim=_DIM,
            draft_token_num=window,
            lower_bound=-5.0,
        ),
        records=records,
    )


def _scratch(rows: int):
    return tuple(
        (
            torch.zeros(rows, device="cuda"),
            torch.zeros(rows, device="cuda"),
            torch.zeros(rows, _HIDDEN, device="cuda"),
        )
        for _ in range(2)
    )


def _workspace() -> KdaFrontWorkspace:
    pairs, ctas = kda_front_workspace_sizes(torch.device("cuda"))
    return KdaFrontWorkspace(
        scratch=torch.zeros(pairs, dtype=torch.int64, device="cuda"),
        steps=torch.zeros(ctas, dtype=torch.int32, device="cuda"),
    )


def _mutable(case: dict) -> tuple[torch.Tensor, ...]:
    """What the verify writes besides its output: the records and the ring."""
    return case["records"], case["verify"]["qkv_ring"]


def _reference(case: dict):
    """The partials-GEMV launch, then the split verify over its columns."""
    rows = case["hidden_states"].shape[0]
    projection = torch.empty(
        rows, _PROJECTION_ROWS, device="cuda", dtype=torch.bfloat16
    )
    scratch = _scratch(rows)
    launch_gluon_linear_attnres_partials_gfx950(
        case["hidden_states"],
        case["weight"],
        case["blocks"],
        case["score_weight_a"],
        case["score_weight_b"],
        *scratch,
        eps=_EPS,
        out=projection,
    )
    output = launch_gluon_kda_retained_verify_gfx950(
        mixed_qkv=projection[:, : 3 * _WIDTH],
        raw_g=None,
        f_a_out=projection[:, 4 * _WIDTH : 4 * _WIDTH + _DIM],
        beta_logits=projection[:, 4 * _WIDTH + _DIM : 4 * _WIDTH + _DIM + _HEADS],
        **case["verify"],
    )
    return projection, scratch, output


def _front(case: dict, workspace: KdaFrontWorkspace):
    rows = case["hidden_states"].shape[0]
    projection = torch.empty(
        rows, _PROJECTION_ROWS, device="cuda", dtype=torch.bfloat16
    )
    scratch = _scratch(rows)
    output = launch_gluon_kimi_k3_kda_front_gfx950(
        hidden_states=case["hidden_states"],
        weight=case["weight"],
        projection=projection,
        blocks=case["blocks"],
        score_weight_a=case["score_weight_a"],
        score_weight_b=case["score_weight_b"],
        scratch_a=scratch[0],
        scratch_b=scratch[1],
        eps=_EPS,
        workspace=workspace,
        **case["verify"],
    )
    return projection, scratch, output


def _supported(batch: int, window: int) -> bool:
    return kda_front_supported(
        rows=batch * window,
        batch=batch,
        draft_token_num=window,
        num_heads=_HEADS,
        head_dim=_DIM,
        hidden=_HIDDEN,
        projection_rows=_PROJECTION_ROWS,
        capacity=_CAPACITY,
        lower_bound=-5.0,
        ring_matches_projection=True,
        compute_units=torch.cuda.get_device_properties(0).multi_processor_count,
    )


@pytest.mark.parametrize(
    "batch, window, start, num_blocks",
    [
        (1, 8, 0, 4),
        (1, 8, 4, 8),
        (1, 8, 8, 1),
        (1, 5, 3, 4),
        (1, 6, 4, 4),
        # Two and three requests: the launch verifies with fewer value splits
        # than the split verify's plan. At twelve rows and more the tiles of
        # the CTAs that host no verify task load whole activation lines.
        (2, 5, 4, 4),
        (2, 4, 12, 8),
        (2, 8, 4, 4),
        (2, 8, 8, 8),
        (2, 6, 0, 1),
        (3, 4, 4, 4),
        (3, 5, 8, 11),
    ],
)
def test_matches_partials_projection_and_split_verify(batch, window, start, num_blocks):
    assert _supported(batch, window)
    case = _inputs(
        batch, window, start, num_blocks, seed=batch * 100 + window * 10 + start
    )
    initial = [t.clone() for t in _mutable(case)]
    expected = _reference(case)
    expected_side = [t.clone() for t in _mutable(case)]
    for tensor, saved in zip(_mutable(case), initial, strict=True):
        tensor.copy_(saved)
    workspace = _workspace()
    # Twice: the second launch runs on the first one's tags.
    for _ in range(2):
        actual = _front(case, workspace)
        torch.cuda.synchronize()
        assert torch.equal(actual[0], expected[0])
        for got, want in zip(actual[1], expected[1], strict=True):
            for g, w in zip(got, want, strict=True):
                assert torch.equal(g, w)
        assert torch.equal(actual[2], expected[2])
        for got, want in zip(_mutable(case), expected_side, strict=True):
            assert torch.equal(got, want)
        for tensor, saved in zip(_mutable(case), initial, strict=True):
            tensor.copy_(saved)


def test_unsupported_steps():
    # One row is the partials launch's FMA path; seventeen rows pass the GEMV's MFMA tile.
    assert not _supported(1, 1)
    assert not _supported(17, 1)
    # Four requests take the head verify plan.
    assert not _supported(4, 4)


def test_padded_projection_is_refused():
    # The projection tiles store rows at the projection width, so a view
    # whose rows are padded is refused rather than written past each row.
    case = _inputs(1, 8, 4, 4, seed=7)
    padded = torch.zeros(8, _PROJECTION_ROWS + 16, device="cuda", dtype=torch.bfloat16)
    scratch = _scratch(8)
    with pytest.raises(ValueError, match="projection must be contiguous"):
        launch_gluon_kimi_k3_kda_front_gfx950(
            hidden_states=case["hidden_states"],
            weight=case["weight"],
            projection=padded[:, :_PROJECTION_ROWS],
            blocks=case["blocks"],
            score_weight_a=case["score_weight_a"],
            score_weight_b=case["score_weight_b"],
            scratch_a=scratch[0],
            scratch_b=scratch[1],
            eps=_EPS,
            workspace=_workspace(),
            **case["verify"],
        )
    assert not padded.any()


def test_no_recompile_across_steps():
    workspace = _workspace()
    # One request of six or eight tokens, two of four, six or eight.
    shapes = ((1, 6), (1, 8), (2, 4), (2, 6), (2, 8))
    cases = {
        shape: [
            _inputs(*shape, start, blocks, seed=start + blocks)
            for start, blocks in ((0, 1), (4, 6), (8, 11))
        ]
        for shape in shapes
    }
    for shape in shapes:
        _front(cases[shape][0], workspace)
    torch.cuda.synchronize()
    with assert_no_triton_compile(gluon_kimi_k3_kda_front_gfx950):
        for case_index in (1, 2, 0):
            for shape in reversed(shapes):
                _front(cases[shape][case_index], workspace)
        torch.cuda.synchronize()


@torch.no_grad()
def test_registered_front_matches_projection_then_fused_verify():
    """The registered front against the projection and fused verify ops it
    replaces, eager and in a graph."""
    from tokenspeed_kernel.ops.attention.kda import (
        KdaQkvRing,
        KdaRetainedHistory,
        KdaRetainedRecords,
        kda_fused_paged_verify,
    )
    from tokenspeed_kernel.ops.model.kimi_k3 import (
        KimiK3KdaInputProjection,
        kimi_k3_kda_front,
        kimi_k3_kda_front_serves,
        kimi_k3_kda_project,
        prepare_kimi_k3_kda_front,
    )

    front = prepare_kimi_k3_kda_front(
        hidden_size=_HIDDEN, head_dim=_DIM, device=torch.device("cuda")
    )
    assert front is not None
    case = _inputs(1, 8, 4, 4, seed=7)
    verify = case["verify"]
    rows = case["hidden_states"].shape[0]

    def projection() -> KimiK3KdaInputProjection:
        scratch_a, scratch_b = _scratch(rows)
        return KimiK3KdaInputProjection(
            front=front,
            hidden_states=case["hidden_states"],
            weight=case["weight"],
            blocks=case["blocks"],
            score_weight_a=case["score_weight_a"],
            score_weight_b=case["score_weight_b"],
            scratch_a=scratch_a,
            scratch_b=scratch_b,
            eps=_EPS,
            out=torch.empty(
                rows, _PROJECTION_ROWS, device="cuda", dtype=torch.bfloat16
            ),
        )

    fused, regular = projection(), projection()
    records = KdaRetainedRecords(
        history=KdaRetainedHistory(
            correction=verify["correction"],
            key=verify["retained_key"],
            decay=verify["retained_decay"],
            length=verify["retained_length"],
            live_state_indices=verify["live_indices"],
            record_slots=verify["record_slots"],
        ),
        qkv_ring=KdaQkvRing(verify["qkv_ring"], verify["qkv_ring_heads"]),
        query_start_loc=verify["query_start_loc"],
    )
    operands = dict(
        conv_weights=verify["conv_weights"],
        f_b_weight=verify["f_b_weight"],
        A_log=verify["A_log"],
        dt_bias=verify["dt_bias"],
        state_pool=verify["state_pool"],
        read_indices=verify["read_indices"],
        num_heads=_HEADS,
        head_dim=_DIM,
        draft_token_num=8,
        lower_bound=verify["lower_bound"],
        retained_records=records,
    )
    assert kimi_k3_kda_front_serves(
        fused,
        batch_size=1,
        draft_token_num=8,
        num_heads=_HEADS,
        head_dim=_DIM,
        history_capacity=_CAPACITY,
        lower_bound=verify["lower_bound"],
        ring_dtype=verify["qkv_ring"].dtype,
    )
    initial = [tensor.clone() for tensor in _mutable(case)]

    def restore() -> None:
        for tensor, saved in zip(_mutable(case), initial, strict=True):
            tensor.copy_(saved)

    out = kimi_k3_kda_project(regular)
    expected = kda_fused_paged_verify(
        out[:, : 3 * _WIDTH],
        verify["conv_weights"],
        out[:, 4 * _WIDTH : 4 * _WIDTH + _DIM],
        verify["f_b_weight"],
        out[:, 4 * _WIDTH + _DIM : 4 * _WIDTH + _DIM + _HEADS],
        verify["A_log"],
        verify["dt_bias"],
        state_pool=verify["state_pool"],
        read_indices=verify["read_indices"],
        num_heads=_HEADS,
        head_dim=_DIM,
        draft_token_num=8,
        retained_records=records,
        output_norm=None,
        recurrent_layout="v_major",
        lower_bound=verify["lower_bound"],
        override=None,
        solution=None,
    )
    expected_side = [tensor.clone() for tensor in _mutable(case)]

    def check(output: torch.Tensor) -> None:
        torch.cuda.synchronize()
        assert torch.equal(output, expected)
        assert torch.equal(fused.out, out)
        for got, want in zip(
            fused.scratch_a + fused.scratch_b,
            regular.scratch_a + regular.scratch_b,
            strict=True,
        ):
            assert torch.equal(got, want)
        for got, want in zip(_mutable(case), expected_side, strict=True):
            assert torch.equal(got, want)

    restore()
    check(kimi_k3_kda_front(fused, **operands))
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        replayed = kimi_k3_kda_front(fused, **operands)
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(2):
        fused.out.zero_()
        restore()
        graph.replay()
        check(replayed)
