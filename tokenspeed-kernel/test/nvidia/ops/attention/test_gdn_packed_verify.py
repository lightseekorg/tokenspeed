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

"""Packed GDN versus the same native Triton recurrence and private state."""

import pytest
import torch
from tokenspeed_kernel.ops.attention.gdn import (
    gdn_decode_mtp,
    gdn_decode_packed,
    gdn_decode_step,
    gdn_replay_commit,
)
from tokenspeed_kernel.ops.conv import causal_conv1d_packed_verify
from tokenspeed_kernel.ops.conv.triton import triton_causal_conv1d_update
from tokenspeed_kernel.ops.kvcache.triton import (
    copy_state_rows,
    state_verify_commit_rows,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("counts", [(1, 7), (3, 8), (0, 3, 0)])
def test_packed_gdn_verify_state_and_replay(counts):
    torch.manual_seed(41)
    dev, dtype = "cuda", torch.bfloat16
    bs, width, H, HV, K, V = len(counts), 8, 2, 4, 128, 128
    channels = 2 * H * K + HV * V
    capacity = min(bs * width, sum(counts) + 2)
    indptr = torch.tensor(
        [0, *torch.tensor(counts).cumsum(0).tolist()], device=dev, dtype=torch.int32
    )
    source = [r * width + j for r, n in enumerate(counts) for j in range(n)]
    bases = torch.arange(bs, device=dev, dtype=torch.int32) * (width + 1)
    grid = bases[:, None] + torch.arange(1, width + 1, device=dev, dtype=torch.int32)
    live_states = [
        r * (width + 1) + j + 1 for r, n in enumerate(counts) for j in range(n)
    ]
    dead_states = [
        r * (width + 1) + j + 1 for r, n in enumerate(counts) for j in range(n, width)
    ]
    native_x = torch.randn(bs * width, channels, device=dev, dtype=dtype) * 0.2
    x = torch.full((capacity, channels), 99.0, device=dev, dtype=dtype)
    x[: len(source)].copy_(native_x[source])
    weight = torch.randn(channels, 4, device=dev, dtype=dtype) * 0.2
    bias = torch.randn(channels, device=dev, dtype=dtype) * 0.1
    conv_seed = torch.randn(
        bs * (width + 1), 3, channels, device=dev, dtype=dtype
    ).transpose(1, 2)
    conv_native, conv_packed = conv_seed.clone(), conv_seed.clone()
    native_conv = (
        triton_causal_conv1d_update(
            native_x.clone().view(bs, width, channels).transpose(1, 2),
            conv_native,
            weight,
            bias,
            "silu",
            conv_state_indices=bases,
            output_state_indices=grid,
            parent_indices=None,
            ready_history_row_step=None,
        )
        .transpose(1, 2)
        .reshape(-1, channels)
    )
    a = torch.randn(bs * width, HV, device=dev, dtype=dtype)
    b = torch.randn_like(a)
    pa = torch.zeros(capacity, HV, device=dev, dtype=dtype)
    pb = torch.zeros_like(pa)
    pa[: len(source)].copy_(a[source])
    pb[: len(source)].copy_(b[source])
    A_log = torch.randn(HV, device=dev, dtype=torch.float32) * 0.15
    dt = torch.randn_like(A_log) * 0.15
    state = torch.randn(bs * (width + 1), HV, V, K, device=dev, dtype=dtype) * 0.03
    native_state, packed_state = state.clone(), state.clone()

    def qkv(rows, shape):
        q, k, v = rows.split((H * K, H * K, HV * V), dim=-1)
        return (q.view(*shape, H, K), k.view(*shape, H, K), v.view(*shape, HV, V))

    def native_scan(rows, state):
        return gdn_decode_mtp(
            *qkv(rows, (bs, width)),
            A_log=A_log,
            a=a.view(bs, width, HV),
            dt_bias=dt,
            b=b.view(bs, width, HV),
            initial_state=state,
            initial_state_indices=bases,
            num_householder=1,
            decay_lower_bound=None,
            disable_state_update=False,
            output_state_indices=grid,
            tree_ancestors=None,
            pending_replay=None,
            solution="triton",
        ).reshape(bs * width, HV, V)

    native = native_scan(native_conv, native_state)
    payload = torch.full(
        (bs * width, H * K + HV * V + 2 * HV), -123, device=dev, dtype=dtype
    )

    def run():
        conv = causal_conv1d_packed_verify(
            x,
            conv_packed,
            weight,
            bias,
            "silu",
            query_start_loc=indptr,
            conv_state_indices=bases,
            output_state_indices=grid,
            replay_payload=(payload, pa, pb),
        )
        out = gdn_decode_packed(
            *qkv(conv, (1, capacity)),
            A_log=A_log,
            a=pa.unsqueeze(0),
            dt_bias=dt,
            b=pb.unsqueeze(0),
            initial_state=packed_state,
            initial_state_indices=bases,
            output_state=None,
            output_state_indices=grid,
            query_start_loc=indptr,
            verify_width=width,
        )
        return conv, out[0]

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        conv, out = run()
    graph.replay()
    torch.testing.assert_close(
        conv[: len(source)], native_conv[source], atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(out[: len(source)], native[source], atol=2e-3, rtol=2e-2)
    assert torch.count_nonzero(out[len(source) :]) == 0
    assert torch.equal(conv_packed[live_states], conv_native[live_states])
    torch.testing.assert_close(
        packed_state[live_states], native_state[live_states], atol=2e-3, rtol=2e-2
    )
    assert torch.equal(conv_packed[dead_states], conv_seed[dead_states])
    assert torch.equal(packed_state[dead_states], state[dead_states])
    assert torch.equal(packed_state[bases], state[bases])

    def publish(scratch, original, accepted):
        dst = original.clone()
        pages = torch.arange(1, bs + 1, device=dev, dtype=torch.int32)
        pages.masked_fill_(accepted == 0, -1)
        src_rows, dst_rows = torch.empty(
            bs, device=dev, dtype=torch.int32
        ), torch.empty(bs, device=dev, dtype=torch.int32)
        state_verify_commit_rows(
            accepted,
            pages,
            src_rows,
            dst_rows,
            verify_width=width,
            num_layers=1,
            group_indices=None,
        )
        address = lambda t: torch.tensor([t.data_ptr()], device=dev, dtype=torch.uint64)
        stride = lambda t: torch.tensor(
            [t.stride(0) * t.element_size() // 4], device=dev, dtype=torch.int64
        )
        copy_state_rows(
            address(scratch),
            address(dst),
            src_rows,
            dst_rows,
            row_bytes=scratch[0].numel() * scratch.element_size(),
            src_row_strides=stride(scratch),
            dst_row_strides=stride(dst),
        )
        return dst

    payload_native = (
        torch.cat((native_conv[:, H * K :], a, b), dim=-1).unsqueeze(0).contiguous()
    )
    payload_packed = payload.unsqueeze(0)
    torch.testing.assert_close(
        payload_packed[0, source], payload_native[0, source], atol=1e-3, rtol=1e-3
    )
    inactive = sorted(set(range(bs * width)) - set(source))
    assert torch.all(payload[inactive] == -123)
    params = torch.stack((A_log, dt)).unsqueeze(0).contiguous()
    read_pages = bases.unsqueeze(0)
    initial = state.clone()

    def replay(payload, accepted):
        pool = initial.clone()
        writes = torch.arange(1, bs + 1, device=dev, dtype=torch.int32).unsqueeze(0)
        writes.masked_fill_(accepted.unsqueeze(0) == 0, -1)
        gdn_replay_commit(
            payload,
            params,
            state_addresses=torch.tensor(
                [pool.data_ptr()], device=dev, dtype=torch.uint64
            ),
            state_row_strides=torch.tensor(
                [pool.stride(0)], device=dev, dtype=torch.int64
            ),
            read_indices=read_pages,
            write_indices=writes,
            accepted_length=accepted,
            request_mask=None,
            selected_requests=None,
            draft_token_num=width,
            geometry=(H, HV, K, V),
            state_dtype=dtype,
            rows_aligned=True,
            num_householder=1,
            decay_lower_bound=None,
        )
        return pool

    for cut in range(width + 1):
        accepted = torch.tensor(
            [min(cut, n) for n in counts], device=dev, dtype=torch.int32
        )
        native_conv_state = publish(conv_native, conv_seed, accepted)
        packed_conv_state = publish(conv_packed, conv_seed, accepted)
        assert torch.equal(native_conv_state, packed_conv_state)
        native_tape_state = publish(native_state, state, accepted)
        packed_tape_state = publish(packed_state, state, accepted)
        torch.testing.assert_close(
            native_tape_state, packed_tape_state, atol=2e-3, rtol=2e-2
        )
        native_committed, packed_committed = replay(payload_native, accepted), replay(
            payload_packed, accepted
        )
        torch.testing.assert_close(
            native_committed, packed_committed, atol=2e-3, rtol=2e-2
        )
        # Next W1 from the published endpoint, including unchanged zero commits.
        next_x = native_x[:bs].clone()
        pages = torch.arange(1, bs + 1, device=dev, dtype=torch.int32)
        reads = torch.where(accepted > 0, pages, bases)
        next_a, next_b = a[:bs].view(bs, 1, HV), b[:bs].view(bs, 1, HV)

        def next_step(conv_state, ssm):
            conv = triton_causal_conv1d_update(
                next_x.clone().unsqueeze(-1),
                conv_state,
                weight,
                bias,
                "silu",
                conv_state_indices=reads,
                parent_indices=None,
                ready_history_row_step=None,
            ).squeeze(-1)
            return gdn_decode_step(
                *qkv(conv, (bs, 1)),
                A_log=A_log,
                a=next_a,
                dt_bias=dt,
                b=next_b,
                initial_state=ssm,
                initial_state_indices=reads,
                num_householder=1,
                decay_lower_bound=None,
                solution="triton",
            )

        torch.testing.assert_close(
            next_step(native_conv_state, native_committed),
            next_step(packed_conv_state, packed_committed),
            atol=2e-3,
            rtol=2e-2,
        )

    # Same capture addresses, different CSR offsets and live mapping.
    changed = counts[1:] + counts[:1]
    source2 = [row * width + j for row, n in enumerate(changed) for j in range(n)]
    indptr.copy_(
        torch.tensor(
            [0, *torch.tensor(changed).cumsum(0).tolist()],
            device=dev,
            dtype=torch.int32,
        )
    )
    x[: len(source2)].copy_(native_x[source2])
    pa[: len(source2)].copy_(a[source2])
    pb[: len(source2)].copy_(b[source2])
    conv_packed.copy_(conv_seed)
    packed_state.copy_(state)
    from tokenspeed_kernel.ops.attention.gdn.triton import (
        _fused_gdn_decode_update_kernel,
    )
    from tokenspeed_kernel.ops.conv.triton import _packed_verify_conv_kernel
    from utils import assert_no_triton_compile

    with assert_no_triton_compile(
        _fused_gdn_decode_update_kernel, _packed_verify_conv_kernel
    ):
        run()
    graph.replay()
    torch.testing.assert_close(
        out[: len(source2)], native[source2], atol=2e-3, rtol=2e-2
    )
    assert torch.count_nonzero(out[len(source2) :]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("aligned_qkv", [True, False])
def test_packed_output_only_wy_graph(state_dtype, aligned_qkv, tmp_path):
    import json

    from tokenspeed_kernel.profiling import ShapeCapture, shape_capture
    from utils import assert_no_cute_compile, kernel_supported, move_pages_past_int32

    if not kernel_supported("cute_dsl_gdn_decode_packed"):
        pytest.skip("requires Hopper+ and CuTe DSL")
    torch.manual_seed(42)
    bs, width, H, HV, K = 32, 8, 4, 16, 128
    dtype = torch.bfloat16
    device = "cuda"
    channels = (2 * H + HV) * K
    # Strided projections, including an unaligned view to exercise scalar loads.
    native = torch.randn(bs, width, channels, dtype=dtype, device=device) * 0.15
    capacity = bs * 4 + 2
    packed_storage = torch.empty(
        capacity + 3, channels + (0 if aligned_qkv else 1), dtype=dtype, device=device
    )
    packed = packed_storage[:capacity, :channels]
    a = torch.randn(bs, width, HV, dtype=dtype, device=device) * 0.2
    b = torch.randn_like(a)
    pa = torch.empty(capacity + 3, HV, dtype=dtype, device=device)
    pb = torch.empty_like(pa)
    A_log = torch.randn(HV, device=device) * 0.1
    dt_bias = torch.randn_like(A_log) * 0.1
    state = torch.randn(bs, HV, K, K, dtype=state_dtype, device=device) * 0.03
    original = state.clone()
    indices = torch.arange(bs, dtype=torch.int32, device=device)
    indptr = torch.empty(bs + 1, dtype=torch.int64, device=device)

    def qkv(rows):
        q, k, v = rows.split((H * K, H * K, HV * K), dim=-1)
        return (
            q.view(*rows.shape[:-1], H, K),
            k.view(*rows.shape[:-1], H, K),
            v.view(*rows.shape[:-1], HV, K),
        )

    reference = gdn_decode_mtp(
        *qkv(native),
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=state,
        initial_state_indices=indices,
        num_householder=1,
        decay_lower_bound=None,
        disable_state_update=True,
        tree_ancestors=None,
        pending_replay=None,
        solution="triton",
    ).view(bs * width, HV, K)

    if state_dtype == torch.bfloat16 and not aligned_qkv:
        # Exercise a checkpoint row beyond int32 element offsets.
        (state,), indices = move_pages_past_int32((state,), indices)

    def publish(counts):
        source = [r * width + j for r, n in enumerate(counts) for j in range(n)]
        indptr.copy_(
            torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], device=device)
        )
        packed_storage.fill_(99)
        packed[: len(source)].copy_(native.reshape(-1, channels)[source])
        pa[: len(source)].copy_(a.reshape(-1, HV)[source])
        pb[: len(source)].copy_(b.reshape(-1, HV)[source])
        return source

    def run(rows=packed):
        n = rows.shape[0]
        return gdn_decode_packed(
            *qkv(rows.unsqueeze(0)),
            A_log=A_log,
            a=pa[:n].unsqueeze(0),
            dt_bias=dt_bias,
            b=pb[:n].unsqueeze(0),
            initial_state=state,
            initial_state_indices=indices,
            output_state=None,
            output_state_indices=None,
            query_start_loc=indptr,
            verify_width=width,
        )[0]

    def check(out, source):
        torch.testing.assert_close(
            out[: len(source)], reference[source], atol=2e-3, rtol=2e-2
        )
        assert torch.count_nonzero(out[len(source) :]) == 0
        assert torch.equal(state.index_select(0, indices.long()), original)

    source = publish([4] * bs)
    path = tmp_path / "selection.json"
    ShapeCapture.get().clear()
    with shape_capture(path):
        check(run(), source)
    selected = json.loads(path.read_text())
    assert selected[-1]["kernel_name"] == "cute_dsl_gdn_decode_packed"
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with assert_no_cute_compile(), torch.cuda.graph(graph):
        out = run()
    graph.replay()
    check(out, source)
    # Different boundaries, idle requests and tail rows on the same capture.
    source = publish([0, 1, 7, 8] * (bs // 4))
    graph.replay()
    check(out, source)
    # Capacity changes alone must not trigger a new CuTe specialization.
    with assert_no_cute_compile():
        check(run(packed_storage[:, :channels]), source)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_conv_far_state_rows():
    from tokenspeed_kernel.ops.conv.triton import _packed_verify_conv_kernel
    from utils import assert_no_triton_compile, move_pages_past_int32

    device, dtype = "cuda", torch.bfloat16
    torch.manual_seed(43)
    x = torch.randn(3, 128, device=device, dtype=dtype)
    weight = torch.randn(128, 4, device=device, dtype=dtype)
    state = torch.randn(3, 128, 3, device=device, dtype=dtype)
    indptr = torch.tensor([0, 2], device=device, dtype=torch.int32)
    read = torch.tensor([0], device=device, dtype=torch.int32)
    write = torch.tensor([[1, 2]], device=device, dtype=torch.int32)
    (far,), far_indices = move_pages_past_int32((state,), torch.cat((read, write[0])))

    def conv(rows, pool, src, dst):
        return causal_conv1d_packed_verify(
            rows,
            pool,
            weight,
            None,
            "silu",
            query_start_loc=indptr,
            conv_state_indices=src,
            output_state_indices=dst,
        )

    expected = conv(x, state, read, write)
    actual = conv(x, far, far_indices[:1], far_indices[1:].view(1, 2))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.equal(far[far_indices.long()], state)
    with assert_no_triton_compile(_packed_verify_conv_kernel):
        larger = conv(
            torch.cat((x, x[:1])), far, far_indices[:1], far_indices[1:].view(1, 2)
        )
    torch.testing.assert_close(larger[:2], expected[:2], atol=0, rtol=0)
    assert torch.count_nonzero(larger[2:]) == 0


@pytest.mark.parametrize("beta_shape", [(1, 2, 3), (1, 2, 1, 3)])
def test_packed_gdn_rejects_multiple_updates_per_token(beta_shape):
    q = torch.zeros(1, 2, 1, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="invalid packed GDN geometry"):
        gdn_decode_packed(
            q,
            q,
            q,
            A_log=torch.zeros(1),
            a=torch.zeros(1, 2, 1),
            b=torch.zeros(beta_shape),
            dt_bias=torch.zeros(1),
            initial_state=torch.zeros(1, 1, 128, 128),
            initial_state_indices=torch.zeros(1, dtype=torch.int32),
            output_state=None,
            output_state_indices=None,
            query_start_loc=torch.tensor([0, 2]),
            verify_width=2,
        )


@pytest.mark.parametrize("which", ["initial", "output"])
@pytest.mark.parametrize("bad_dtype", [False, True])
def test_packed_gdn_rejects_unsupported_index_views(which, bad_dtype):
    bs, width = 2, 4
    q = torch.zeros(1, bs, 1, 128, dtype=torch.bfloat16)
    gate = torch.zeros(1, bs, 1, dtype=torch.bfloat16)
    initial = torch.arange(bs, dtype=torch.int32)
    output = torch.arange(bs * width, dtype=torch.int32).view(bs, width)
    if which == "initial":
        initial = (
            initial.float()
            if bad_dtype
            else torch.arange(bs * 2, dtype=torch.int32)[::2]
        )
    else:
        output = (
            output.float()
            if bad_dtype
            else torch.arange(bs * width * 2, dtype=torch.int32).view(bs, width * 2)[
                :, ::2
            ]
        )
    with pytest.raises(ValueError, match="contiguous integer state indices"):
        gdn_decode_packed(
            q,
            q,
            q,
            A_log=torch.zeros(1),
            a=gate,
            b=gate,
            dt_bias=torch.zeros(1),
            initial_state=torch.zeros(bs * width, 1, 128, 128),
            initial_state_indices=initial,
            output_state=None,
            output_state_indices=output,
            query_start_loc=torch.arange(bs + 1, dtype=torch.int32),
            verify_width=width,
        )


@pytest.mark.parametrize(
    "bad",
    [
        "weight_channels",
        "state_channels",
        "state_history",
        "bias_channels",
        "bias_stride",
    ],
)
def test_packed_convolution_rejects_mismatched_geometry(bad):
    bs, width, channels = 2, 4, 8
    x = torch.zeros(bs, channels)
    state = torch.zeros(bs * width, channels, 3)
    weight = torch.zeros(channels, 4)
    bias = torch.zeros(channels)
    if bad == "weight_channels":
        weight = weight[:-1]
    elif bad == "state_channels":
        state = state[:, :-1]
    elif bad == "state_history":
        state = state[:, :, :-1]
    elif bad == "bias_channels":
        bias = bias[:-1]
    else:
        bias = torch.zeros(channels * 2)[::2]
    with pytest.raises(ValueError, match="weight, state or bias geometry"):
        causal_conv1d_packed_verify(
            x,
            state,
            weight,
            bias,
            "silu",
            query_start_loc=torch.arange(bs + 1, dtype=torch.int32),
            conv_state_indices=torch.arange(bs, dtype=torch.int32),
            output_state_indices=torch.arange(bs * width, dtype=torch.int32).view(
                bs, width
            ),
        )
