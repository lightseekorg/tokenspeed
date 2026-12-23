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

"""Output-only WY verify against the token recurrence, including graph replay."""

import json

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.gdn import (
    gdn_gate,
    gdn_l2norm,
    torch_gdn_recurrence,
)
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from tokenspeed_kernel.profiling import ShapeCapture, shape_capture

if not current_platform().is_hopper_plus:
    pytest.skip("CuTe GDN WY requires NVIDIA SM90+", allow_module_level=True)
pytest.importorskip("cutlass")

from tokenspeed_kernel.ops.attention.gdn._cute_dsl import wy
from tokenspeed_kernel.ops.attention.gdn.cute_dsl import (
    cute_dsl_gdn_decode_mtp as run_wy,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup


def make_case(*, batch, tokens, dtype, state_dtype, tree, strided, heads, vheads):
    generator = torch.Generator(device="cuda").manual_seed(8273)

    def rand(*shape, dtype=dtype):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=generator)

    q, k = (rand(batch, tokens, heads, 256 if strided else 128) for _ in range(2))
    v = rand(batch, tokens, vheads, 256 if strided else 128) * 0.5
    a, b = (rand(batch, tokens, vheads * 2 if strided else vheads) for _ in range(2))
    if strided:
        q, k, v, a, b = (x[..., ::2] for x in (q, k, v, a, b))
    # Retain the padded physical row stride in the state pool.
    backing = rand(batch + 3, vheads + 1, 128, 128, dtype=state_dtype) * 0.02
    state = backing[:, :vheads]
    indices = torch.arange(batch, 0, -1, device="cuda", dtype=torch.int32)
    ancestors = None
    if tree:
        masks = []
        for request in range(batch):
            row = []
            for node in range(tokens):
                parent = (node - 1) // 2 if node and node != 7 else -1
                row.append((1 << node) | (row[parent] if parent >= 0 else 0))
            masks.append(row)
        ancestors = torch.tensor(masks, device="cuda", dtype=torch.int64)
    return dict(
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=rand(vheads, dtype=torch.float32),
        dt_bias=rand(vheads, dtype=torch.float32),
        initial_state=state,
        initial_state_indices=indices,
        num_householder=1,
        decay_lower_bound=None,
        scale=128**-0.5,
        disable_state_update=True,
        use_qk_l2norm=True,
        intermediate_states_buffer=None,
        output_state_indices=None,
        output_state=None,
        tree_ancestors=ancestors,
        replay_payload=None,
    )


def recurrence(case):
    """FP64 token-recurrence outputs and per-node K-last states of ``case``;
    a negative state index starts from zeros."""
    q, k, v = (case[name].double() for name in ("q", "k", "v"))
    if case["use_qk_l2norm"]:
        q, k = gdn_l2norm(q, 1e-6), gdn_l2norm(k, 1e-6)
    gate = gdn_gate(
        case["a"].double(), case["dt_bias"].double(), case["A_log"].double()
    )
    indices = case["initial_state_indices"].long()
    initial = case["initial_state"][indices.clamp_min(0)].double()
    initial = torch.where((indices >= 0)[:, None, None, None], initial, 0)
    parents = None
    if case["tree_ancestors"] is not None:
        # A node's parent is its deepest ancestor other than itself.
        parents = [
            [(mask ^ (1 << node)).bit_length() - 1 for node, mask in enumerate(row)]
            for row in case["tree_ancestors"].cpu().tolist()
        ]
    return torch_gdn_recurrence(
        q,
        k,
        v,
        gate,
        case["b"].double().sigmoid(),
        initial,
        scale=128**-0.5 if case["scale"] is None else case["scale"],
        parents=parents,
        compute_dtype=torch.float64,
    )


def reference(case):
    return recurrence(case)[0]


@pytest.mark.parametrize(
    "dtype,state_dtype",
    [
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float16),
        (torch.float16, torch.float32),
    ],
)
@pytest.mark.parametrize(
    "tokens,tree,strided",
    [(3, False, False), (8, False, True), (13, True, True), (16, True, False)],
)
def test_wy_recurrence(dtype, state_dtype, tokens, tree, strided):
    case = make_case(
        batch=2,
        tokens=tokens,
        dtype=dtype,
        state_dtype=state_dtype,
        tree=tree,
        strided=strided,
        heads=2,
        vheads=6,
    )
    before = case["initial_state"].clone()
    actual = run_wy(**case)
    torch.testing.assert_close(actual.double(), reference(case), atol=1e-4, rtol=2**-7)
    assert torch.equal(case["initial_state"], before)


@pytest.mark.parametrize("tree", [False, True])
@pytest.mark.parametrize("tokens", [4, 8, 16])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_wy_wide_tile_and_payload(tree, tokens, dtype):
    case = make_case(
        batch=12,
        tokens=tokens,
        dtype=dtype,
        state_dtype=dtype,
        tree=tree,
        strided=True,
        heads=8,
        vheads=24,
    )
    width = 8 * 128 + 24 * 128 + 2 * 24
    backing = torch.full(
        (12 * tokens + 2, width), float("nan"), device="cuda", dtype=dtype
    )
    case["replay_payload"] = backing[1:-1]
    state_before = case["initial_state"].clone()
    actual = run_wy(**case)
    torch.testing.assert_close(actual.double(), reference(case), atol=1e-4, rtol=2**-7)
    expected = torch.cat(
        (case["k"].flatten(2), case["v"].flatten(2), case["a"], case["b"]), -1
    ).flatten(0, 1)
    assert torch.equal(case["replay_payload"], expected)
    assert backing[0].isnan().all() and backing[-1].isnan().all()
    assert torch.equal(case["initial_state"], state_before)


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize(
    "tokens,gate_node", [(4, 0), (4, 1), (16, 0), (16, 1), (16, 7)]
)
def test_wy_unit_state_negative_row_and_strong_gate(normalize, tokens, gate_node):
    case = make_case(
        batch=2,
        tokens=tokens,
        dtype=torch.bfloat16,
        state_dtype=torch.float32,
        tree=True,
        strided=False,
        heads=2,
        vheads=6,
    )
    case["initial_state"].mul_(50)
    case["initial_state_indices"][-1] = -1
    case["use_qk_l2norm"] = normalize
    if not normalize:
        for name in ("q", "k"):
            tensor = case[name].float()
            case[name] = (
                tensor / (tensor.square().sum(-1, keepdim=True) + 1e-6).sqrt()
            ).to(case[name].dtype)
    # A huge decay at any ancestor must not erase the segment decays
    # between its descendants through cancellation. Node7 is a separate root.
    case["A_log"].zero_()
    case["dt_bias"].zero_()
    case["a"][:, gate_node] = 1e20
    actual = run_wy(**case)
    torch.testing.assert_close(actual.double(), reference(case), atol=1e-4, rtol=2**-7)
    assert actual.isfinite().all()


@pytest.mark.parametrize("tree", [False, True])
@pytest.mark.parametrize("tokens,warm_tokens", [(3, 4), (5, 8), (13, 16)])
def test_wy_graph_refreshes_inputs_and_runtime_geometry(tree, tokens, warm_tokens):
    warm = make_case(
        batch=1,
        tokens=warm_tokens,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        tree=tree,
        strided=False,
        heads=2,
        vheads=6,
    )
    run_wy(**warm)
    case = make_case(
        batch=5,
        tokens=tokens,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        tree=tree,
        strided=True,
        heads=2,
        vheads=6,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run_wy(**case)
    graph.replay()
    torch.testing.assert_close(output.double(), reference(case), atol=1e-4, rtol=2**-7)
    before = output.clone()
    for name in ("q", "k", "v", "a", "b", "A_log", "dt_bias", "initial_state"):
        case[name].mul_(-0.75)
    case["initial_state_indices"].copy_(case["initial_state_indices"].flip(0))
    if tree:
        steps = torch.arange(tokens, device="cuda", dtype=torch.int64)
        case["tree_ancestors"].copy_(((1 << (steps + 1)) - 1).expand(5, tokens))
    pool = case["initial_state"].clone()
    graph.replay()
    torch.testing.assert_close(output.double(), reference(case), atol=1e-4, rtol=2**-7)
    assert not torch.equal(output, before)
    assert torch.equal(case["initial_state"], pool)
    torch.testing.assert_close(output, run_wy(**case), rtol=0, atol=0)


@pytest.mark.parametrize("tokens", [5, 8, 9, 16])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_wy_pipeline_chunk_boundaries_and_graph_refresh(tokens, state_dtype):
    from utils import assert_no_cute_compile

    heads, vheads = 8, 32
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    batch = max(256, 2 * sm_count) // vheads + 1
    case = make_case(
        batch=batch,
        tokens=tokens,
        dtype=torch.bfloat16,
        state_dtype=state_dtype,
        tree=False,
        strided=False,
        heads=heads,
        vheads=vheads,
    )
    chunk = 4 if tokens <= 8 else 8
    case["initial_state_indices"][0] = -1
    case["k"][:, chunk:].mul_(-0.5)
    case["v"][:, chunk:].mul_(2.0)
    case["a"][:, chunk - 1] = -4.0
    case["b"][:, chunk - 1] = 4.0
    payload_width = (heads + vheads) * 128 + 2 * vheads
    replay = case["q"].new_full((batch * tokens, payload_width), float("nan"))
    case["replay_payload"] = replay
    warm = dict(case)
    for name in ("q", "k", "v", "a", "b", "initial_state_indices"):
        warm[name] = case[name][:1]
    warm["replay_payload"] = replay[:tokens]
    with kernel_warmup(enabled=True):
        run_wy(**warm)
    state_before = case["initial_state"].clone()

    with assert_no_cute_compile():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run_wy(**case)
        for _ in range(2):
            for name in ("q", "k", "v", "a", "b"):
                case[name].mul_(-0.75)
            case["initial_state_indices"].copy_(case["initial_state_indices"].roll(1))
            replay.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(
                output.double(), reference(case), atol=1e-4, rtol=2**-7
            )
            expected = torch.cat(
                [case[name].flatten(2) for name in ("k", "v", "a", "b")], dim=-1
            )
            torch.testing.assert_close(replay, expected.flatten(0, 1), atol=0, rtol=0)
    assert torch.equal(case["initial_state"], state_before)


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_wy_t16_warmup_covers_wide_state_tiles(state_dtype):
    from utils import assert_no_cute_compile

    heads, vheads = 4, 12
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count

    def inputs(batch, tokens, *, strided):
        return make_case(
            batch=batch,
            tokens=tokens,
            dtype=torch.bfloat16,
            state_dtype=state_dtype,
            tree=True,
            strided=strided,
            heads=heads,
            vheads=vheads,
        )

    wy._COMPILED.clear()
    with kernel_warmup(enabled=True):
        run_wy(**inputs(1, 16, strided=True))

    wide_batch = 2 * sm_count // vheads + 1
    with assert_no_cute_compile():
        for batch, tokens, unaligned_state in (
            (1, 9, False),
            ((sm_count + vheads - 1) // vheads, 13, False),
            (wide_batch, 16, False),
            (wide_batch, 9, True),
        ):
            case = inputs(batch, tokens, strided=False)
            names = ("q", "k", "v")
            widths = (heads * 128, heads * 128, vheads * 128)
            projection = torch.cat([case[name].flatten(2) for name in names], dim=-1)
            for name, part in zip(names, projection.split(widths, dim=-1), strict=True):
                case[name] = part.view(batch, tokens, -1, 128)
            if unaligned_state:
                pool = case["initial_state"]
                shifted = pool.new_empty((pool.numel() + 1,))[1:].view_as(pool)
                shifted.copy_(pool)
                case["initial_state"] = shifted
            case["initial_state_indices"][0] = -1
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = run_wy(**case)
            graph.replay()
            torch.testing.assert_close(
                output.double(), reference(case), atol=1e-4, rtol=2**-7
            )


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("batch,heads,vheads,offset", [(9, 2, 6, 1), (12, 8, 24, 0)])
def test_wy_graph_with_unaligned_state_rows(state_dtype, batch, heads, vheads, offset):
    dtype = torch.float16 if state_dtype == torch.float16 else torch.bfloat16
    case = make_case(
        batch=batch,
        tokens=8,
        dtype=dtype,
        state_dtype=state_dtype,
        tree=False,
        strided=True,
        heads=heads,
        vheads=vheads,
    )
    row_stride = vheads * 128 * 128 + 1
    generator = torch.Generator(device="cuda").manual_seed(2147)
    backing = (
        torch.randn(
            (batch + 3) * row_stride + offset,
            device="cuda",
            dtype=state_dtype,
            generator=generator,
        )
        * 0.02
    )
    case["initial_state"] = torch.as_strided(
        backing,
        (batch + 3, vheads, 128, 128),
        (row_stride, 128 * 128, 128, 1),
        storage_offset=offset,
    )
    # Odd row strides mix aligned and unaligned rows in the same invocation.
    # Graph replay must reevaluate alignment after the physical indices change.
    case["initial_state_indices"][-1] = -1
    before = backing.clone()
    run_wy(**case)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run_wy(**case)
    graph.replay()
    torch.testing.assert_close(output.double(), reference(case), atol=1e-4, rtol=2**-7)
    initial_output = output.clone()
    case["initial_state_indices"].copy_(case["initial_state_indices"].roll(1))
    graph.replay()
    torch.testing.assert_close(output.double(), reference(case), atol=1e-4, rtol=2**-7)
    assert not torch.equal(output, initial_output)
    assert torch.equal(backing, before)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tokens", [4, 8, 16])
def test_wy_graph_with_mixed_qkv_row_alignment(dtype, tokens):
    case = make_case(
        batch=2,
        tokens=tokens,
        dtype=dtype,
        state_dtype=torch.float32,
        tree=True,
        strided=False,
        heads=2,
        vheads=6,
    )
    backing = []
    for name in ("q", "k", "v"):
        source = case[name]
        batch, count, heads, width = source.shape
        storage = torch.full(
            (batch * count * heads * (width + 1) + 1,),
            float("nan"),
            device="cuda",
            dtype=dtype,
        )
        view = torch.as_strided(
            storage,
            source.shape,
            (count * heads * (width + 1), heads * (width + 1), width + 1, 1),
            storage_offset=1,
        )
        view.copy_(source)
        case[name] = view
        backing.append(storage)
    # Unit inner strides can still alternate aligned and unaligned physical rows.
    width = 2 * 128 + 6 * 128 + 2 * 6
    case["replay_payload"] = torch.empty(2 * tokens, width, device="cuda", dtype=dtype)
    state = case["initial_state"].clone()
    run_wy(**case)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run_wy(**case)
    graph.replay()
    torch.testing.assert_close(output.double(), reference(case), atol=1e-4, rtol=2**-7)
    case["q"].neg_()
    case["k"].neg_()
    graph.replay()
    torch.testing.assert_close(output.double(), reference(case), atol=1e-4, rtol=2**-7)
    expected = torch.cat(
        (case["k"].flatten(2), case["v"].flatten(2), case["a"], case["b"]), -1
    ).flatten(0, 1)
    assert torch.equal(case["replay_payload"], expected)
    assert torch.equal(case["initial_state"], state)
    for storage in backing:
        assert storage[::129].isnan().all()


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_wy_two_value_heads_per_key_with_pdl(state_dtype):
    case = make_case(
        batch=1,
        tokens=4,
        dtype=torch.bfloat16,
        state_dtype=state_dtype,
        tree=False,
        strided=False,
        heads=16,
        vheads=32,
    )
    case["replay_payload"] = torch.empty(
        4,
        16 * 128 + 32 * 128 + 2 * 32,
        device="cuda",
        dtype=torch.bfloat16,
    )
    before = case["initial_state"].clone()
    previous = pdl_enabled()
    try:
        pdl_enabled(True)
        run_wy(**case)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run_wy(**case)
        graph.replay()
        torch.testing.assert_close(
            output.double(), reference(case), atol=1e-4, rtol=2**-7
        )
        case["v"].mul_(0.5)
        case["a"].add_(0.25)
        case["b"].sub_(0.5)
        case["A_log"].add_(0.1)
        case["dt_bias"].sub_(0.25)
        graph.replay()
        torch.testing.assert_close(
            output.double(), reference(case), atol=1e-4, rtol=2**-7
        )
    finally:
        pdl_enabled(previous)
    expected = torch.cat(
        (case["k"].flatten(2), case["v"].flatten(2), case["a"], case["b"]),
        -1,
    ).flatten(0, 1)
    assert torch.equal(case["replay_payload"], expected)
    assert torch.equal(case["initial_state"], before)


def test_wy_pdl_equivalence():
    case = make_case(
        batch=2,
        tokens=8,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        tree=True,
        strided=True,
        heads=2,
        vheads=6,
    )
    previous = pdl_enabled()
    try:
        pdl_enabled(False)
        plain = run_wy(**case)
        pdl_enabled(True)
        pdl = run_wy(**case)
        torch.testing.assert_close(plain, pdl, rtol=0, atol=0)
    finally:
        pdl_enabled(previous)


@pytest.mark.parametrize(
    "argument",
    [
        "disable_state_update",
        "intermediate_states_buffer",
        "output_state_indices",
        "output_state",
    ],
)
def test_wy_rejects_state_writes(argument):
    case = make_case(
        batch=1,
        tokens=4,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        tree=False,
        strided=False,
        heads=2,
        vheads=6,
    )
    case[argument] = (
        False if argument == "disable_state_update" else case["initial_state"]
    )
    with pytest.raises(ValueError, match="output-only"):
        run_wy(**case)


@pytest.mark.parametrize("tree", [False, True])
@pytest.mark.parametrize("solution", [None, "cute_dsl"])
def test_wy_registry_selection(tmp_path, tree, solution):
    from tokenspeed_kernel.ops.attention import gdn

    case = make_case(
        batch=2,
        tokens=8,
        dtype=torch.bfloat16,
        state_dtype=torch.float32,
        tree=tree,
        strided=True,
        heads=2,
        vheads=6,
    )
    pool = case["initial_state"].clone()
    path = tmp_path / "selection.json"
    ShapeCapture.get().clear()
    with shape_capture(path):
        output = gdn.gdn_decode_mtp(
            **case,
            solution=solution,
            pending_replay=None,
        )
    selected = json.loads(path.read_text())
    assert selected[-1]["kernel_name"] == "cute_dsl_gdn_decode_mtp"
    torch.testing.assert_close(output.double(), reference(case), atol=1e-4, rtol=2**-7)
    assert torch.equal(case["initial_state"], pool)


@pytest.mark.parametrize("tokens,state_update", [(17, False), (8, True)])
def test_wy_selection_refuses_unsupported_execution(tokens, state_update):
    from tokenspeed_kernel.ops.attention.gdn import gdn_decode_mtp
    from tokenspeed_kernel.selection import NoKernelFoundError

    case = make_case(
        batch=1,
        tokens=tokens,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        tree=False,
        strided=False,
        heads=2,
        vheads=6,
    )
    case["disable_state_update"] = not state_update
    with pytest.raises(NoKernelFoundError):
        gdn_decode_mtp(
            **case,
            solution="cute_dsl",
            pending_replay=None,
        )


@pytest.mark.parametrize("tokens,scale", [(1, None), (4, 0.25)])
def test_wy_scale_and_int64_indices(tokens, scale):
    case = make_case(
        batch=2,
        tokens=tokens,
        dtype=torch.float16,
        state_dtype=torch.float16,
        tree=False,
        strided=True,
        heads=2,
        vheads=6,
    )
    case["scale"] = scale
    case["initial_state_indices"] = case["initial_state_indices"].long()
    torch.testing.assert_close(
        run_wy(**case).double(), reference(case), atol=1e-4, rtol=2**-7
    )


@pytest.mark.parametrize("parameter_dtype", [torch.float16, torch.bfloat16])
def test_wy_float32_gates_and_half_parameters(parameter_dtype):
    case = make_case(
        batch=1,
        tokens=8,
        dtype=torch.bfloat16,
        state_dtype=torch.float32,
        tree=True,
        strided=False,
        heads=2,
        vheads=6,
    )
    for name in ("a", "b"):
        case[name] = case[name].float()
    for name in ("A_log", "dt_bias"):
        case[name] = case[name].to(parameter_dtype)
    torch.testing.assert_close(
        run_wy(**case).double(), reference(case), atol=1e-4, rtol=2**-7
    )


def test_wy_empty_batch():
    case = make_case(
        batch=0,
        tokens=4,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        tree=False,
        strided=False,
        heads=2,
        vheads=6,
    )
    result = run_wy(**case)
    assert result.shape == (0, 4, 6, 128) and result.numel() == 0


@pytest.mark.parametrize(
    "head_dim,value_head_dim,tokens,output_only,tree,expected",
    [
        (128, 128, 1, True, False, "cute_dsl_gdn_decode_mtp"),
        (128, 128, 16, True, True, "cute_dsl_gdn_decode_mtp"),
        (128, 128, 17, True, False, "flashinfer_gdn_decode_mtp"),
        (64, 128, 4, True, False, "triton_gdn_decode_mtp"),
        (128, 32, 8, True, True, "triton_gdn_decode_mtp"),
        (128, 64, 8, True, True, "cute_dsl_gdn_decode_mtp"),
        (128, 64, 4, True, False, "cute_dsl_gdn_decode_mtp"),
        (128, 128, 8, False, True, "triton_gdn_decode_mtp"),
        (128, 128, 8, False, False, "flashinfer_gdn_decode_mtp"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_wy_selection_traits(
    dtype, head_dim, value_head_dim, tokens, output_only, tree, expected
):
    from tokenspeed_kernel.ops.attention._signature import attention_format_signature
    from tokenspeed_kernel.registry import KernelRegistry
    from tokenspeed_kernel.selection import select_kernel

    if (
        expected == "flashinfer_gdn_decode_mtp"
        and KernelRegistry.get().get_by_name(expected) is None
    ):
        expected = "triton_gdn_decode_mtp"
    probe = torch.empty(0, dtype=dtype, device="meta")
    assert (
        select_kernel(
            "attention",
            "gdn_decode_mtp",
            attention_format_signature(q=probe, k=probe, v=probe),
            traits={
                "head_dim": head_dim,
                "value_head_dim": value_head_dim,
                "verify_tokens": tokens,
                "output_only": output_only,
                "tree": tree,
                "chunked_chain": False,
                "replay_payload": False,
            },
        ).name
        == expected
    )


def test_wy_selection_on_other_vendor(mi350_platform):
    from tokenspeed_kernel.ops.attention._signature import attention_format_signature
    from tokenspeed_kernel.selection import select_kernel

    probe = torch.empty(0, dtype=torch.bfloat16, device="meta")
    assert (
        select_kernel(
            "attention",
            "gdn_decode_mtp",
            attention_format_signature(q=probe, k=probe, v=probe),
            platform=mi350_platform,
            traits={
                "head_dim": 128,
                "value_head_dim": 128,
                "verify_tokens": 8,
                "output_only": True,
                "tree": True,
            },
        ).name
        == "triton_gdn_decode_mtp"
    )


def test_wy_explicit_solution_is_preserved():
    from tokenspeed_kernel.ops.attention.gdn import gdn_decode_mtp
    from tokenspeed_kernel.selection import NoKernelFoundError

    case = make_case(
        batch=1,
        tokens=8,
        dtype=torch.bfloat16,
        state_dtype=torch.float32,
        tree=True,
        strided=False,
        heads=2,
        vheads=6,
    )
    # The portable kernel's state pool is packed rather than row-padded.
    case["initial_state"] = case["initial_state"].contiguous()
    actual = gdn_decode_mtp(
        **case,
        solution="triton",
        pending_replay=None,
    )
    torch.testing.assert_close(actual.double(), reference(case), atol=1e-4, rtol=2**-7)
    with pytest.raises(NoKernelFoundError):
        gdn_decode_mtp(
            **case,
            solution="flashinfer",
            pending_replay=None,
        )


@pytest.mark.parametrize(
    "state_dtype,strided,solution,expected",
    [
        (torch.bfloat16, False, None, "cute_dsl_gdn_decode_mtp"),
        (torch.float32, False, None, "cute_dsl_gdn_decode_mtp"),
        (torch.bfloat16, True, None, "cute_dsl_gdn_decode_mtp"),
        (torch.bfloat16, False, "triton", "triton_gdn_decode_mtp_chain"),
        (torch.float32, False, "triton", "triton_gdn_decode_mtp"),
        (torch.bfloat16, True, "triton", "triton_gdn_decode_mtp"),
    ],
)
def test_mtp_selects_chain_kernel(tmp_path, state_dtype, strided, solution, expected):
    from tokenspeed_kernel.ops.attention import gdn
    from tokenspeed_kernel.platform import current_platform

    if (
        not current_platform().is_blackwell
        and expected == "triton_gdn_decode_mtp_chain"
    ):
        expected = "triton_gdn_decode_mtp"
    case = make_case(
        batch=2,
        tokens=4,
        dtype=torch.bfloat16,
        state_dtype=state_dtype,
        tree=False,
        strided=strided,
        heads=2,
        vheads=6,
    )
    if expected == "triton_gdn_decode_mtp":
        # The general portable fallback uses a packed state pool.
        case["initial_state"] = case["initial_state"].contiguous()
    before = case["initial_state"].clone()
    path = tmp_path / "selection.json"
    ShapeCapture.get().clear()
    with shape_capture(path):
        actual = gdn.gdn_decode_mtp(
            **case,
            solution=solution,
            pending_replay=None,
        )
    selected = json.loads(path.read_text())
    assert selected[-1]["mode"] == "gdn_decode_mtp"
    assert selected[-1]["kernel_name"] == expected
    torch.testing.assert_close(actual.double(), reference(case), atol=1e-4, rtol=2**-7)
    assert torch.equal(case["initial_state"], before)


@pytest.mark.parametrize("tokens", [4, 8])
@pytest.mark.parametrize("solution", [None, "triton"])
def test_verify_kernel_warmup_preserves_inputs(tokens, solution):
    from tokenspeed_kernel.ops.attention.gdn import gdn_decode_mtp

    case = make_case(
        batch=1,
        tokens=tokens,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        tree=False,
        strided=False,
        heads=4,
        vheads=12,
    )
    case["initial_state"] = case["initial_state"].contiguous()
    expected = reference(case)
    tensors = [value for value in case.values() if isinstance(value, torch.Tensor)]
    before = [value.clone() for value in tensors]
    with kernel_warmup(enabled=True):
        actual = gdn_decode_mtp(
            **case,
            solution=solution,
            pending_replay=None,
        )
    torch.testing.assert_close(actual.double(), expected, atol=1e-4, rtol=2**-7)
    assert all(torch.equal(value, saved) for value, saved in zip(tensors, before))


@pytest.mark.parametrize("warmup_batch", [6, 1])
@pytest.mark.parametrize("tokens", [13, 16])
def test_general_verify_warmup_covers_batch_changes(warmup_batch, tokens):
    from tokenspeed_kernel.ops.attention.gdn import gdn_decode_mtp
    from tokenspeed_kernel.ops.attention.gdn.triton import (
        _fused_gdn_decode_update_kernel,
        _gdn_tree_verify_chunked_kernel,
    )
    from utils import assert_no_triton_compile

    # Each direction must warm from scratch, independent of earlier tests.
    _fused_gdn_decode_update_kernel.device_caches.clear()
    _gdn_tree_verify_chunked_kernel.device_caches.clear()

    pool = torch.randn(2, 4, 24, 32, device="cuda", dtype=torch.float32) * 0.02
    before = pool.clone()

    def inputs(batch):
        return dict(
            q=torch.randn(batch, tokens, 2, 32, device="cuda", dtype=torch.bfloat16),
            k=torch.randn(batch, tokens, 2, 32, device="cuda", dtype=torch.bfloat16),
            v=torch.randn(batch, tokens, 4, 24, device="cuda", dtype=torch.bfloat16),
            a=torch.zeros(batch, tokens, 4, device="cuda", dtype=torch.bfloat16),
            b=torch.zeros(batch, tokens, 4, device="cuda", dtype=torch.bfloat16),
            A_log=torch.zeros(4, device="cuda", dtype=torch.float32),
            dt_bias=torch.zeros(4, device="cuda", dtype=torch.float32),
            initial_state=pool,
            initial_state_indices=torch.ones(batch, device="cuda", dtype=torch.int32),
            scale=32**-0.5,
            use_qk_l2norm=True,
            disable_state_update=True,
            tree_ancestors=None,
        )

    with kernel_warmup(enabled=True):
        actual = gdn_decode_mtp(
            **inputs(warmup_batch),
            pending_replay=None,
            num_householder=1,
            decay_lower_bound=None,
        )
    assert actual.isfinite().all()
    # Cross the step/tree threshold in both directions and the value-tile boundary.
    boundary = current_platform().sm_count // 4
    with assert_no_triton_compile(
        _fused_gdn_decode_update_kernel, _gdn_tree_verify_chunked_kernel
    ):
        for batch in (1, 2, 6, max(6, boundary), max(6, boundary + 1), 64):
            case = inputs(batch)
            actual = gdn_decode_mtp(
                **case, pending_replay=None, num_householder=1, decay_lower_bound=None
            )
            assert actual.isfinite().all()
            if batch == 1:
                torch.testing.assert_close(
                    actual.double(), reference(case), atol=1e-4, rtol=2**-7
                )
    assert torch.equal(pool, before)


@pytest.mark.parametrize("mode,tokens", [("gdn_decode_step", 1), ("gdn_decode_mtp", 4)])
@pytest.mark.parametrize("solution", [None, "flashinfer"])
def test_bf16_write_dispatch_preserves_padding_contract(
    tmp_path, require, mode, tokens, solution
):
    from tokenspeed_kernel.ops.attention import gdn

    if solution is not None:
        require("attention", mode, solution, torch.bfloat16, "q")
    case = make_case(
        batch=2,
        tokens=tokens,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        tree=False,
        strided=False,
        heads=2,
        vheads=4,
    )
    case["initial_state"] = case["initial_state"].contiguous()
    case["initial_state"][0].zero_()
    case["initial_state_indices"][-1] = -1
    before = case["initial_state"].clone()
    expected = reference(case)
    path = tmp_path / "dispatch.json"
    ShapeCapture.get().clear()
    with shape_capture(path):
        if mode == "gdn_decode_mtp":
            case["disable_state_update"] = False
            actual = gdn.gdn_decode_mtp(
                **case,
                solution=solution,
                pending_replay=None,
            )
        else:
            arguments = {
                name: case[name]
                for name in (
                    "q",
                    "k",
                    "v",
                    "A_log",
                    "a",
                    "dt_bias",
                    "b",
                    "initial_state",
                    "initial_state_indices",
                    "scale",
                    "use_qk_l2norm",
                )
            }
            actual = gdn.gdn_decode_step(
                **arguments,
                solution=solution,
                num_householder=1,
                decay_lower_bound=None,
            )
    torch.testing.assert_close(actual[0].double(), expected[0], atol=1e-4, rtol=2**-7)
    assert not torch.equal(case["initial_state"][2], before[2])
    if solution is None:
        assert torch.equal(case["initial_state"][0], before[0])
    if mode == "gdn_decode_mtp":
        records = json.loads(path.read_text())
        expected_kernel = (
            "triton_gdn_decode_mtp" if solution is None else "flashinfer_gdn_decode_mtp"
        )
        assert records[-1]["kernel_name"] == expected_kernel


def test_flashinfer_bf16_state_rejects_unsupported_value_dim(require):
    require("attention", "gdn_decode_mtp", "flashinfer", torch.bfloat16, "q")
    from tokenspeed_kernel.ops.attention.gdn.flashinfer import flashinfer_gdn_decode_mtp

    case = make_case(
        batch=1,
        tokens=4,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        tree=False,
        strided=False,
        heads=2,
        vheads=6,
    )
    case["v"] = case["v"][..., :64].contiguous()
    case["initial_state"] = case["initial_state"][..., :64, :].contiguous()
    with pytest.raises(NotImplementedError, match="BF16.*K=V=128"):
        flashinfer_gdn_decode_mtp(**case)


@pytest.mark.parametrize(
    "tokens,state_writes", [(8, "none"), (17, "none"), (8, "per_token")]
)
@pytest.mark.parametrize("state_dtype", ["bfloat16", "float32"])
def test_wy_benchmark_preparation(tokens, state_writes, state_dtype):
    from tokenspeed_kernel.benchmark.generators.gdn import prepare_gdn_decode_mtp
    from tokenspeed_kernel.benchmark.harness import (
        BenchmarkCaseError,
        BenchmarkRequest,
        BenchmarkStatus,
    )

    request = BenchmarkRequest(
        family="attention",
        mode="gdn_decode_mtp",
        parameters={
            "model_profile": "qwen38_flash_tp2",
            "dtype": "bfloat16",
            "state_dtype": state_dtype,
            "batch": 1,
            "tokens": tokens,
            "state_writes": state_writes,
        },
        solution="cute_dsl",
        registration=None,
        cold_cache=False,
        seed=8273,
    )
    if tokens > 16 or state_writes != "none":
        with pytest.raises(BenchmarkCaseError) as error:
            prepare_gdn_decode_mtp(request, current_platform())
        assert error.value.status == BenchmarkStatus.NOT_APPLICABLE
    else:
        prepared = prepare_gdn_decode_mtp(request, current_platform())
        assert prepared.parameters["state_dtype"] == state_dtype
        result = prepared.invocation.invoke()
        assert result.shape == (1, tokens, 24, 128) and result.isfinite().all()


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("warm_strided", [False, True])
@pytest.mark.parametrize("warm_unaligned", [False, True])
def test_wy_graph_switches_transport_layout(state_dtype, warm_strided, warm_unaligned):
    def make_inputs(*, batch, tokens, strided, unaligned):
        case = make_case(
            batch=batch,
            tokens=tokens,
            dtype=torch.bfloat16,
            state_dtype=state_dtype,
            tree=False,
            strided=strided,
            heads=2,
            vheads=6,
        )
        if unaligned:
            pool = case["initial_state"]
            pitch = pool.shape[1] * 128 * 128 + 1
            storage = torch.empty(
                pool.shape[0] * pitch + 1, device=pool.device, dtype=pool.dtype
            )
            view = torch.as_strided(storage[1:], pool.shape, (pitch, 128 * 128, 128, 1))
            view.copy_(pool)
            case["initial_state"] = view
        return case

    # Start cold so an earlier test cannot accidentally warm the required path.
    wy._COMPILED.clear()
    warm = make_inputs(
        batch=1, tokens=8, strided=warm_strided, unaligned=warm_unaligned
    )
    run_wy(**warm)
    case = make_inputs(
        batch=3, tokens=5, strided=not warm_strided, unaligned=not warm_unaligned
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run_wy(**case)
    graph.replay()
    torch.testing.assert_close(output.double(), reference(case), atol=1e-4, rtol=2**-7)

    case["q"].mul_(-0.75)
    case["initial_state_indices"][0] = -1
    before = case["initial_state"].clone()
    graph.replay()
    torch.testing.assert_close(output.double(), reference(case), atol=1e-4, rtol=2**-7)
    assert torch.equal(case["initial_state"], before)


@pytest.mark.parametrize("tokens", [4, 8])
@pytest.mark.parametrize("unaligned", [False, True])
def test_wy_wide_graph_with_strong_gate_and_negative_state(tokens, unaligned):
    case = make_case(
        batch=12,
        tokens=tokens,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
        tree=True,
        strided=False,
        heads=8,
        vheads=24,
    )
    case["initial_state"].mul_(50)
    if unaligned:
        pool = case["initial_state"]
        pitch = pool.shape[1] * 128 * 128 + 1
        backing = torch.empty(
            pool.shape[0] * pitch + 1, device=pool.device, dtype=pool.dtype
        )
        view = torch.as_strided(backing[1:], pool.shape, (pitch, 128 * 128, 128, 1))
        view.copy_(pool)
        case["initial_state"] = view
    case["initial_state_indices"][-1] = -1
    case["A_log"].zero_()
    case["dt_bias"].zero_()
    case["a"][:, 1] = 1e20
    before = case["initial_state"].clone()
    run_wy(**case)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run_wy(**case)
    graph.replay()
    torch.testing.assert_close(output.double(), reference(case), atol=1e-4, rtol=2**-7)
    initial_output = output.clone()
    case["initial_state_indices"].copy_(case["initial_state_indices"].roll(1))
    graph.replay()
    torch.testing.assert_close(output.double(), reference(case), atol=1e-4, rtol=2**-7)
    assert not torch.equal(output, initial_output)
    assert output.isfinite().all()
    assert torch.equal(case["initial_state"], before)


def _make_gdp_wy_case(
    *,
    batch: int,
    tokens: int,
    heads: int,
    vheads: int,
    value_dim: int = 64,
    num_householder: int = 3,
    decay_lower_bound: float | None = -20.0,
    state_dtype: torch.dtype = torch.float32,
    tree: bool = False,
    strided: bool = False,
    seed: int = 9182,
):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=gen)

    if strided:
        q_dim = heads * 128
        k_dim = heads * num_householder * 128
        v_dim = vheads * num_householder * value_dim
        proj = rand(batch * tokens, q_dim + k_dim + v_dim + vheads * value_dim)
        ab = rand(batch * tokens, vheads + vheads * num_householder + 16)
        q = proj[:, :q_dim].view(batch, tokens, heads, 128)
        k = proj[:, q_dim : q_dim + k_dim].view(
            batch, tokens, heads, num_householder, 128
        )
        v = (
            proj[:, q_dim + k_dim : q_dim + k_dim + v_dim].view(
                batch, tokens, vheads, num_householder, value_dim
            )
            * 0.5
        )
        a = ab[:, :vheads].view(batch, tokens, vheads) * 6.0 + 3.0
        b = (
            ab[:, vheads : vheads + vheads * num_householder].view(
                batch, tokens, vheads, num_householder
            )
            * 3.0
        )
    else:
        q = rand(batch, tokens, heads, 128)
        k = rand(batch, tokens, heads, num_householder, 128)
        v = rand(batch, tokens, vheads, num_householder, value_dim) * 0.5
        a = rand(batch, tokens, vheads) * 6.0 + 3.0
        b = rand(batch, tokens, vheads, num_householder) * 3.0
    backing = rand(batch + 3, vheads + 1, value_dim, 128, dtype=state_dtype) * 0.2
    state = backing[:, :vheads]
    indices = torch.arange(batch, 0, -1, device="cuda", dtype=torch.int32)
    if batch >= 3:
        indices[1] = -1
    ancestors = None
    if tree:
        masks = []
        for _ in range(batch):
            row = []
            for node in range(tokens):
                parent = (node - 1) // 2 if node and node != 7 else -1
                row.append((1 << node) | (row[parent] if parent >= 0 else 0))
            masks.append(row)
        ancestors = torch.tensor(masks, device="cuda", dtype=torch.int64)
    return dict(
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=torch.empty(vheads, device="cuda", dtype=torch.float32).uniform_(
            -0.5, 2.0, generator=gen
        ),
        dt_bias=rand(vheads, dtype=torch.float32) * 0.5,
        initial_state=state,
        initial_state_indices=indices,
        num_householder=num_householder,
        decay_lower_bound=decay_lower_bound,
        scale=128**-0.5,
        disable_state_update=True,
        use_qk_l2norm=True,
        intermediate_states_buffer=None,
        output_state_indices=None,
        output_state=None,
        tree_ancestors=ancestors,
        replay_payload=None,
    )


def _gdp_reference(case):
    q, k, v = (case[name].double() for name in ("q", "k", "v"))
    if case["use_qk_l2norm"]:
        q, k = gdn_l2norm(q, 1e-6), gdn_l2norm(k, 1e-6)
    gate = gdn_gate(
        case["a"].double(),
        case["dt_bias"].double(),
        case["A_log"].double(),
        decay_lower_bound=case["decay_lower_bound"],
    )
    indices = case["initial_state_indices"].long()
    initial = case["initial_state"][indices.clamp_min(0)].double()
    initial = torch.where((indices >= 0)[:, None, None, None], initial, 0)
    parents = None
    if case["tree_ancestors"] is not None:
        parents = [
            [(mask ^ (1 << node)).bit_length() - 1 for node, mask in enumerate(row)]
            for row in case["tree_ancestors"].cpu().tolist()
        ]
    out, _ = torch_gdn_recurrence(
        q,
        k,
        v,
        gate,
        case["b"].double().sigmoid(),
        initial,
        scale=128**-0.5 if case["scale"] is None else case["scale"],
        parents=parents,
        compute_dtype=torch.float64,
    )
    return out


@pytest.mark.parametrize("heads", [5, 24, 40])
@pytest.mark.parametrize("tokens", [1, 4, 8, 16])
@pytest.mark.parametrize("decay_lower_bound", [None, -20.0])
@pytest.mark.parametrize("tree", [False, True])
def test_wy_gdp_v64_n3_matches_reference(heads, tokens, decay_lower_bound, tree):
    """CuTe DSL WY V=64, n=3 matches FP64 recurrence across H={5, 24, 40}, T={1,4,8,16}, trees, and lower bounds."""
    case = _make_gdp_wy_case(
        batch=3,
        tokens=tokens,
        heads=heads,
        vheads=heads,
        value_dim=64,
        num_householder=3,
        decay_lower_bound=decay_lower_bound,
        state_dtype=torch.float32,
        tree=tree,
        strided=(tokens == 4),
    )
    before = case["initial_state"].clone()
    actual = run_wy(**case)
    expected = _gdp_reference(case)
    torch.testing.assert_close(actual.double(), expected, atol=2e-2, rtol=2e-2)
    assert torch.equal(case["initial_state"], before)


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_wy_gdp_v64_n3_replay_payload_and_selection(tmp_path, state_dtype):
    """Default gdn_decode_mtp selects cute_dsl_gdn_decode_mtp for V=64, n=3 and fills replay_payload."""
    from tokenspeed_kernel.ops.attention.gdn import gdn_decode_mtp

    batch, tokens, H, V, n = 3, 4, 24, 64, 3
    case = _make_gdp_wy_case(
        batch=batch,
        tokens=tokens,
        heads=H,
        vheads=H,
        value_dim=V,
        num_householder=n,
        decay_lower_bound=-20.0,
        state_dtype=state_dtype,
        tree=False,
        strided=False,
    )
    width = H * n * 128 + H * n * V + H * (1 + n)
    payload = torch.empty(batch * tokens, width, device="cuda", dtype=torch.bfloat16)
    case["replay_payload"] = payload
    path = tmp_path / "gdp_selection.json"
    ShapeCapture.get().clear()
    with shape_capture(path):
        actual = gdn_decode_mtp(
            case["q"],
            case["k"],
            case["v"],
            A_log=case["A_log"],
            a=case["a"],
            dt_bias=case["dt_bias"],
            b=case["b"],
            initial_state=case["initial_state"],
            initial_state_indices=case["initial_state_indices"],
            num_householder=n,
            decay_lower_bound=-20.0,
            scale=case["scale"],
            disable_state_update=True,
            use_qk_l2norm=True,
            tree_ancestors=None,
            pending_replay=None,
            replay_payload=payload,
        )
    selected = json.loads(path.read_text())
    assert selected[-1]["kernel_name"] == "cute_dsl_gdn_decode_mtp"
    torch.testing.assert_close(
        actual.double(), _gdp_reference(case), atol=2e-2, rtol=2e-2
    )
    expected_payload = torch.cat(
        [
            case["k"].reshape(batch * tokens, H * n * 128),
            case["v"].reshape(batch * tokens, H * n * V),
            case["a"].reshape(batch * tokens, H),
            case["b"].reshape(batch * tokens, H * n),
        ],
        dim=-1,
    )
    assert torch.equal(payload, expected_payload)


def test_wy_gdp_no_recompile_across_runtime_args():
    """Varying B, T within bucket, strides, scale, and decay_lower_bound does not recompile CuTe WY."""
    warm = _make_gdp_wy_case(
        batch=2,
        tokens=4,
        heads=24,
        vheads=24,
        value_dim=64,
        num_householder=3,
        decay_lower_bound=-20.0,
        state_dtype=torch.float32,
        tree=False,
        strided=False,
    )
    run_wy(**warm)
    before = len(wy._COMPILED)
    for batch, tokens, lb, strided, scale in (
        (1, 2, -20.0, False, None),
        (3, 3, -15.0, True, 0.125),
        (5, 4, -10.0, False, 128**-0.5),
    ):
        case = _make_gdp_wy_case(
            batch=batch,
            tokens=tokens,
            heads=24,
            vheads=24,
            value_dim=64,
            num_householder=3,
            decay_lower_bound=lb,
            state_dtype=torch.float32,
            tree=False,
            strided=strided,
        )
        case["scale"] = scale
        out = run_wy(**case)
        torch.testing.assert_close(
            out.double(), _gdp_reference(case), atol=2e-2, rtol=2e-2
        )
    assert len(wy._COMPILED) == before
