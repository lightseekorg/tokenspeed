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

"""Deferred GDN verify on PPU across graph replays and state-page transitions."""

import json
import shutil
from dataclasses import replace

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.gdn import (
    gdn_gate,
    gdn_l2norm,
    torch_gdn_recurrence,
)
from tokenspeed_kernel.ops.attention.gdn import (
    GdnPendingReplay,
    gdn_chain_verify,
    gdn_decode_mtp,
    gdn_pending_replay_supported,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.profiling import shape_capture
from tokenspeed_kernel.selection import NoKernelFoundError, kernel_override
from utils import assert_no_triton_compile, move_pages_past_int32

pytestmark = pytest.mark.skipif(not current_platform().is_ppu, reason="requires PPU")


requires_hgcc = pytest.mark.skipif(shutil.which("hgcc") is None, reason="requires hgcc")


def test_deferred_gdn_supported_widths():
    options = dict(
        geometry=(2, 4, 128, 128),
        state_dtype=torch.bfloat16,
        num_householder=1,
        decay_lower_bound=None,
    )
    assert gdn_pending_replay_supported(torch.bfloat16, **options)
    for width in (1, 2, 4, 8, 9):
        supported = gdn_pending_replay_supported(
            torch.bfloat16, verify_width=width, **options
        )
        assert supported == (2 <= width <= 8)
    with kernel_override("attention", "gdn_decode_mtp", "ppu_hgcc_gdn_deferred_mtp"):
        assert not gdn_pending_replay_supported(
            torch.bfloat16, verify_width=8, **options
        )


@pytest.mark.parametrize(
    "dim,tokens,normalize,large_offset,vheads,state_scale,native",
    [(128, t, True, False, 4, 1.0, False) for t in range(2, 9)]
    + [
        (64, 2, True, False, 4, 1.0, False),
        (64, 8, False, False, 4, 1.0, False),
        pytest.param(64, 4, True, False, 32, 8.0, True, marks=requires_hgcc),
        (128, 4, True, False, 32, 32.0, False),
        (128, 4, True, False, 48, 1.0, False),
        (128, 4, False, True, 4, 1.0, False),
        (128, 6, True, False, 32, 32.0, False),
        (128, 8, False, False, 4, 1.0, False),
        pytest.param(128, 4, True, False, 32, 8.0, True, marks=requires_hgcc),
        pytest.param(128, 4, True, True, 32, 1.0, True, marks=requires_hgcc),
    ],
)
def test_deferred_gdn_state_and_outputs(
    dim, tokens, normalize, large_offset, vheads, state_scale, native
):
    from tokenspeed_kernel_ppu.ops.attention.gdn.deferred_verify import (
        gdn_deferred_verify_kernel,
    )

    # Include all accepted lengths, an already committed row, and a stale page.
    batch, capacity = tokens + 3, tokens + 5
    heads = vheads // 2 if native else 2
    assert gdn_pending_replay_supported(
        torch.bfloat16,
        geometry=(heads, vheads, dim, dim),
        state_dtype=torch.bfloat16,
        num_householder=1,
        decay_lower_bound=None,
        verify_width=tokens,
    )
    rng = torch.Generator(device="cuda").manual_seed(173)

    def rand(*shape):
        return (torch.randn(shape, device="cuda", generator=rng) * 0.125).bfloat16()

    def window():
        if native:
            qkv = rand(batch, tokens, 2 * heads + vheads, dim)
            q, k, v = qkv.split((heads, heads, vheads), dim=2)
            b, a = rand(batch, tokens, 2 * vheads).chunk(2, dim=-1)
            return q, k, v, a, b
        q, k = [rand(batch, tokens, heads, dim * 2)[..., ::2] for _ in range(2)]
        return (
            q,
            k,
            rand(batch, tokens, vheads, dim),
            rand(batch, tokens, vheads),
            rand(batch, tokens, vheads),
        )

    log_a, dt_bias = (rand(vheads).float() for _ in range(2))
    state = rand(batch + 1, vheads + 1, dim, dim)[:, :vheads]
    state.mul_(state_scale)
    pages = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    if large_offset:
        (state,), pages = move_pages_past_int32((state,), pages)
    live = pages.long()
    initial = state[live].clone()
    old = [window(), window()]
    q, k, v, a, b = window()
    width = (heads + vheads) * dim + 2 * vheads
    payload = torch.zeros(
        2, 2, capacity * tokens, width, device="cuda", dtype=torch.bfloat16
    )
    steps = torch.zeros(2, capacity, device="cuda", dtype=torch.int32)
    saved_pages = torch.full((2, 2, capacity), -1, device="cuda", dtype=torch.int32)
    for bank, (_, pk, pv, pa, pb) in enumerate(old):
        shape = (batch * tokens, -1)
        payload[bank, 1, : batch * tokens] = torch.cat(
            [t.reshape(shape) for t in (pk, pv, pa, pb)], -1
        )
        steps[bank, :batch] = (torch.arange(batch, device="cuda") + bank) % (tokens + 1)
        saved_pages[bank, 1, :batch] = pages
        saved_pages[bank, 1, batch - 1] = -1
    rows = torch.arange(batch - 1, -1, -1, device="cuda", dtype=torch.int32)
    # The new batch has reversed order. One request has no retained payload.
    codes = rows.clone()
    codes[1] = -1
    indices = pages.flip(0).contiguous()
    next_bank = torch.ones(1, device="cuda", dtype=torch.int32)
    lengths = steps if large_offset else torch.zeros_like(steps[:1, :batch])

    def forward(rows):
        batch_lengths = lengths[:, :rows] if lengths.shape[0] == 1 else lengths
        return gdn_decode_mtp(
            q[:rows],
            k[:rows],
            v[:rows],
            a=a[:rows],
            b=b[:rows],
            A_log=log_a,
            dt_bias=dt_bias,
            initial_state=state,
            initial_state_indices=indices[:rows],
            num_householder=1,
            decay_lower_bound=None,
            scale=0.0625,
            disable_state_update=True,
            use_qk_l2norm=normalize,
            solution="ppu" if native else "triton",
            intermediate_states_buffer=None,
            output_state_indices=None,
            output_state=None,
            tree_ancestors=None,
            replay_payload=None,
            pending_replay=GdnPendingReplay(
                payload, 1, codes[:rows], batch_lengths, saved_pages, next_bank
            ),
        )

    def reference(inputs, start):
        rq, rk, rv, ra, rb = (x.double() for x in inputs)
        if normalize:
            rq, rk = gdn_l2norm(rq, 1e-6), gdn_l2norm(rk, 1e-6)
        return torch_gdn_recurrence(
            rq,
            rk,
            rv,
            gdn_gate(ra, dt_bias.double(), log_a.double()),
            rb.sigmoid(),
            start,
            scale=0.0625,
            parents=None,
            compute_dtype=torch.float64,
        )

    with kernel_warmup(enabled=True):
        forward(1)
    with assert_no_triton_compile(gdn_deferred_verify_kernel):
        forward(batch)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = forward(batch)
    state[live] = initial
    for bank in (0, 1):
        next_bank.fill_(1 - bank)
        codes.copy_(rows + bank * capacity)
        codes[1] = -1
        before = state[live].double()
        _, history = reference(old[bank], before)
        count = steps[bank, :batch].long()
        owns = (count > 0) & (saved_pages[bank, 1, :batch] == pages)
        owns[batch - 2] = False
        if lengths.shape[0] == 1:
            # Snapshot filters stale pages and lays out lengths in the new batch order.
            codes[0] = -1
            lengths[0].copy_(torch.where(owns, count, 0).flip(0))
        accepted = torch.where(
            owns[:, None, None, None],
            history[torch.arange(batch), (count - 1).clamp_min(0)],
            before,
        )
        expected, _ = reference((q, k, v, a, b), accepted.flip(0))
        graph.replay()
        torch.testing.assert_close(out.double(), expected, atol=5e-4, rtol=8e-3)
        torch.testing.assert_close(
            state[live], accepted.bfloat16(), atol=5e-4, rtol=8e-3
        )
        assert torch.equal(state[live][~owns], before.bfloat16()[~owns])


@pytest.fixture(params=[64, 128])
def hgcc_chain(request):
    from tokenspeed_kernel_ppu.ops.attention.gdn.hgcc_verify import (
        _library,
        _prefer_native,
    )

    platform = current_platform()
    device = torch.cuda.current_device()
    dim = request.param
    lib = _library(device, dim)
    assert lib is not None
    heads, vheads = 16, 32
    waves = 1 if dim == 64 else 2
    batch = waves * lib[1] * platform.sm_count // vheads
    if not _prefer_native(batch * vheads, platform.sm_count, lib[1], dim):
        pytest.skip("device residency favors Triton")
    generator = torch.Generator(device="cuda").manual_seed(462)

    def rand(*dims):
        return (
            torch.randn(*dims, generator=generator, device="cuda") * 0.125
        ).bfloat16()

    q, k = (rand(batch, 4, heads, dim) for _ in range(2))
    v = rand(batch, 4, vheads, dim)
    a, b = (rand(batch, 4, vheads) for _ in range(2))
    loga, bias = (rand(vheads).float() for _ in range(2))
    state = rand(1, vheads, dim, dim)
    ids = torch.zeros(batch, dtype=torch.int32, device="cuda")
    width = (heads + vheads) * dim + 2 * vheads
    pending = GdnPendingReplay(
        torch.full(
            (2, 1, batch * 4, width), float("nan"), device="cuda", dtype=q.dtype
        ),
        0,
        torch.full_like(ids, -1),
        torch.zeros((2, batch), dtype=torch.int32, device="cuda"),
        torch.zeros((2, 1, batch), dtype=torch.int32, device="cuda"),
        torch.zeros(1, dtype=torch.int32, device="cuda"),
    )

    def launch(query, **kwargs):
        n = query.shape[0]
        return gdn_decode_mtp(
            query,
            k[:n],
            v[:n],
            a=a[:n],
            b=b[:n],
            A_log=loga,
            dt_bias=bias,
            initial_state=state,
            initial_state_indices=ids[:n],
            num_householder=1,
            decay_lower_bound=None,
            tree_ancestors=None,
            pending_replay=replace(pending, rows=pending.rows[:n]),
            **kwargs,
        )

    return launch, q, state


@requires_hgcc
def test_hgcc_reused_null_page(hgcc_chain):
    launch, q, state = hgcc_chain
    original = state.clone()
    expected = launch(q, solution="ppu")
    assert torch.isfinite(expected).all()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = launch(q)
    # Many readers of page zero stress the handoff between the AIU and TC02.
    for _ in range(64):
        graph.replay()
        assert torch.equal(expected.view(torch.int16), out.view(torch.int16))
    assert torch.equal(state.view(torch.int16), original.view(torch.int16))


@requires_hgcc
def test_deferred_registry_dispatch(hgcc_chain, tmp_path):
    launch, q, state = hgcc_chain
    original = state.clone()
    triton = "triton_gdn_deferred_mtp"
    hgcc = "ppu_hgcc_gdn_deferred_mtp"
    # Same shape, different vector alignment. The registry must not reuse the winner.
    bad = q.new_empty(q.numel() + 1)[1:].view_as(q).copy_(q)
    trace = tmp_path / "kernels.json"
    with shape_capture(trace):
        native = launch(q)
        baseline = launch(q, solution="triton")
        by_name = launch(q, override=triton)
        with kernel_override("attention", "gdn_decode_mtp", triton):
            by_context = launch(q)
        fallback = launch(bad)
        launch(q[:1])
        launch(q[:1], solution="ppu")
        again = launch(q)
    names = [
        r["kernel_name"]
        for r in json.loads(trace.read_text())
        if r["mode"] == "gdn_decode_mtp"
    ]
    assert names == [hgcc, triton, triton, triton, triton, triton, hgcc, hgcc]
    for actual in (native, by_name, by_context, fallback, again):
        torch.testing.assert_close(actual, baseline, atol=5e-4, rtol=8e-3)
    with pytest.raises(NoKernelFoundError):
        launch(bad, solution="ppu")
    with pytest.raises(ValueError, match="HGCC"):
        launch(bad, override=hgcc)
    with pytest.raises(ValueError, match="HGCC"):
        launch(q, override=hgcc, use_qk_l2norm=False)
    assert torch.equal(state, original)


@pytest.mark.parametrize(
    ("width", "dimension"), [(1, 128), (3, 128), (4, 128), (4, 256)]
)
def test_chain_verify_short_rows_preserve_results_across_value_tiles(
    device, width, dimension
):
    """A whole batch and its two halves read the same pages across the large tier."""
    batch = 16
    heads, value_heads = 8, 24
    generator = torch.Generator(device=device).manual_seed(31)

    def random_tensor(shape, dtype):
        return torch.randn(shape, dtype=dtype, device=device, generator=generator)

    q, k = [
        random_tensor((batch, width, heads, dimension), torch.bfloat16)
        for _ in range(2)
    ]
    v = random_tensor((batch, width, value_heads, dimension), torch.bfloat16)
    a, b = [random_tensor((batch, width, value_heads), torch.float32) for _ in range(2)]
    A_log, dt_bias = [random_tensor((value_heads,), torch.float32) for _ in range(2)]
    pool = random_tensor((batch + 1, value_heads, dimension, dimension), torch.bfloat16)
    pages = (
        torch.randperm(batch, device=device, dtype=torch.int32, generator=generator) + 1
    )
    pages[2] = -1

    def run(rows):
        return gdn_chain_verify(
            q[rows],
            k[rows],
            v[rows],
            a=a[rows],
            b=b[rows],
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=pool,
            num_householder=1,
            decay_lower_bound=None,
            initial_state_indices=pages[rows],
            scale=None,
            use_qk_l2norm=True,
            solution="triton",
        )

    halves = torch.cat([run(slice(0, 8)), run(slice(8, 16))])
    assert torch.equal(run(slice(None)), halves)
