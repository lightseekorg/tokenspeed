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

"""gfx950 Gluon ReplaySSM commit against the portable Triton commit."""

import pytest
import torch
import torch.nn.functional as F
from tokenspeed_kernel.numerics.torch.attention.gdn import (
    gdn_gate,
    torch_gdn_recurrence,
)
from utils import assert_no_triton_compile, is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel.ops.attention.gdn import (  # noqa: E402
    _attention_format_signature,
    gdn_replay_commit,
)
from tokenspeed_kernel.selection import select_kernel  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.attention.gdn.replay_commit import (  # noqa: E402
    gluon_gdn_replay_commit_gfx950,
)

DEVICE = "cuda"
K = 128
# (key heads, value heads): Qwen4-35B-A3B and Qwen3.8-Flash-Next at TP1.
QWEN4_HEADS = (16, 32)
QWEN38_HEADS = (16, 48)


def _pool_tables(pools: list) -> tuple[torch.Tensor, torch.Tensor]:
    """The runtime's per-layer pool address and row-stride tables."""
    return (
        torch.tensor([p.data_ptr() for p in pools], dtype=torch.uint64, device=DEVICE),
        torch.tensor([p.stride(0) for p in pools], dtype=torch.int64, device=DEVICE),
    )


class _Batch:
    """One replay batch over per-layer pools, packed like the runtime."""

    def __init__(
        self,
        *,
        layers: int,
        batch: int,
        tokens: int,
        heads: tuple[int, int],
        value_dim: int,
        state_dtype: torch.dtype,
        pool_rows: int,
        seed: int,
    ):
        num_k_heads, num_v_heads = heads
        gen = torch.Generator(device=DEVICE).manual_seed(seed)
        self.geometry = (num_k_heads, num_v_heads, K, value_dim)
        self.tokens = tokens
        width = num_k_heads * K + num_v_heads * value_dim + 2 * num_v_heads
        # Spare capacity past B * T, like the runtime's maximum-batch payload.
        self.payload = torch.randn(
            layers, batch * tokens + 5, width, device=DEVICE, generator=gen
        ).bfloat16()
        self.parameters = (
            torch.randn(layers, 2, num_v_heads, device=DEVICE, generator=gen) * 0.5
        )
        self.pools = [
            (
                torch.randn(
                    pool_rows, num_v_heads, value_dim, K, device=DEVICE, generator=gen
                )
                * 0.05
            ).to(state_dtype)
            for _ in range(layers)
        ]
        rows = [
            torch.randperm(pool_rows, device=DEVICE, generator=gen)
            for _ in range(layers)
        ]
        self.read = torch.stack([r[:batch] for r in rows]).int()
        self.write = torch.stack([r[batch : 2 * batch] for r in rows]).int()
        self.accepted = torch.randint(
            0, tokens + 1, (batch,), device=DEVICE, generator=gen
        ).int()

    def commit(
        self, solution: str | None, pools=None, rows_aligned=True, **selection
    ) -> list:
        pools = [p.clone() for p in self.pools] if pools is None else pools
        self.commit_tables(
            solution,
            _pool_tables(pools),
            pools[0].dtype,
            rows_aligned=rows_aligned,
            **selection,
        )
        return pools

    def commit_tables(
        self,
        solution: str | None,
        tables: tuple[torch.Tensor, torch.Tensor],
        state_dtype: torch.dtype,
        rows_aligned=True,
        **selection,
    ) -> None:
        addresses, strides = tables
        gdn_replay_commit(
            self.payload,
            self.parameters,
            state_addresses=addresses,
            state_row_strides=strides,
            read_indices=self.read,
            write_indices=self.write,
            accepted_length=self.accepted,
            request_mask=selection.get("request_mask"),
            selected_requests=selection.get("selected_requests"),
            draft_token_num=self.tokens,
            geometry=self.geometry,
            state_dtype=state_dtype,
            rows_aligned=rows_aligned,
            solution=solution,
        )

    def reference(self, layer: int, request: int) -> torch.Tensor:
        """FP64 state of one request after its accepted tokens."""
        num_k_heads, num_v_heads, _, value_dim = self.geometry
        steps = int(self.accepted[request].clamp(0, self.tokens))
        read = int(self.read[layer, request])
        pool = self.pools[layer]
        state = (
            pool[read].double()
            if read >= 0
            else torch.zeros(pool.shape[1:], device=DEVICE, dtype=torch.float64)
        )
        if steps == 0:
            return state
        first = request * self.tokens
        rows = self.payload[layer, first : first + steps]
        k, v, a, b = rows.double().split(
            (num_k_heads * K, num_v_heads * value_dim, num_v_heads, num_v_heads), -1
        )
        k = F.normalize(k.view(1, steps, num_k_heads, K), dim=-1, eps=1e-6)
        A_log, dt_bias = self.parameters[layer].double()
        _, states = torch_gdn_recurrence(
            k,
            k,
            v.view(1, steps, num_v_heads, value_dim),
            gdn_gate(a.view(1, steps, num_v_heads), dt_bias, A_log),
            torch.sigmoid(b.view(1, steps, num_v_heads)),
            state[None],
            scale=1.0,
            parents=None,
            compute_dtype=torch.float64,
        )
        return states[0, steps - 1]


def _assert_matches_triton(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """FP32 pools agree to FP32 rounding; 16-bit pools differ for a few
    entries by one unit in the last place (the K sums are ordered
    differently, so an FP32 value near a rounding boundary may round to the
    other neighbor) or, for entries cancelled to near zero, by FP32 noise."""
    if actual.dtype == torch.float32:
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        return
    ulps = (actual.view(torch.int16).int() - expected.view(torch.int16).int()).abs()
    near_zero = (actual.float() - expected.float()).abs() <= 1e-6
    assert bool(((ulps <= 1) | near_zero).all())
    assert (ulps != 0).float().mean() < 1e-4


@pytest.mark.parametrize(
    "probe",
    [
        ((128, 128, torch.bfloat16, 4), "gluon_gdn_replay_commit_gfx950"),
        ((128, 128, torch.float32, 4), "gluon_gdn_replay_commit_gfx950"),
        ((128, 48, torch.float16, 8), "gluon_gdn_replay_commit_gfx950"),
        ((128, 256, torch.bfloat16, 1), "gluon_gdn_replay_commit_gfx950"),
        ((128, 128, torch.bfloat16, 9), "triton_gdn_replay_commit"),
        ((128, 136, torch.bfloat16, 4), "triton_gdn_replay_commit"),
        ((64, 128, torch.bfloat16, 4), "triton_gdn_replay_commit"),
    ],
)
def test_supported_geometry_selects_gluon(probe):
    """K = 128, V a multiple of 16 up to 256 and T <= 8 select the gfx950
    commit; other shapes route to the portable kernel."""
    (head_dim, value_dim, state_dtype, tokens), expected = probe
    meta = torch.empty(0, dtype=torch.bfloat16, device="meta")
    kernel = select_kernel(
        "attention",
        "gdn_replay_commit",
        _attention_format_signature(q=meta, k=meta, v=meta),
        traits={
            "flat_state": True,
            "head_dim": head_dim,
            "value_head_dim": value_dim,
            "state_dtype": state_dtype,
            "verify_tokens": tokens,
        },
    )
    assert kernel.name == expected


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("heads", "value_dim"), [(QWEN4_HEADS, 128), (QWEN38_HEADS, 128), ((2, 4), 48)]
)
def test_matches_triton_commit(state_dtype, heads, value_dim):
    """Mixed accepted lengths including zero and out-of-range counts (clamped
    to [0, T]), a fresh request (negative read row), a padding request
    (negative write row) and an in-place request (read row == write row, the
    serving steady state) over three layers."""
    replay = _Batch(
        layers=3,
        batch=8,
        tokens=4,
        heads=heads,
        value_dim=value_dim,
        state_dtype=state_dtype,
        pool_rows=16,
        seed=3,
    )
    replay.accepted.copy_(torch.tensor([0, 1, 2, 3, 4, 4, -1, 6], dtype=torch.int32))
    replay.read[:, 2] = -1
    replay.write[:, 5] = -1
    replay.write[:, 3] = replay.read[:, 3]
    gluon = replay.commit("gluon")
    triton = replay.commit("triton")
    for layer in range(3):
        _assert_matches_triton(gluon[layer], triton[layer])
        # Rows nobody writes (padding destinations included) are untouched.
        written = torch.zeros(16, dtype=torch.bool, device=DEVICE)
        written[replay.write[layer][replay.write[layer] >= 0].long()] = True
        assert torch.equal(gluon[layer][~written], replay.pools[layer][~written])
        for request in (0, 2, 3, 4, 6, 7):
            row = int(replay.write[layer, request])
            torch.testing.assert_close(
                gluon[layer][row].double(),
                replay.reference(layer, request),
                rtol=1e-5 if state_dtype == torch.float32 else 1e-2,
                atol=1e-6 if state_dtype == torch.float32 else 2e-4,
            )


@pytest.mark.parametrize("tokens", [1, 3, 8])
def test_verify_widths_match_triton(tokens):
    """The token bucket follows T: non-power-of-2 and the widest window."""
    replay = _Batch(
        layers=2,
        batch=5,
        tokens=tokens,
        heads=QWEN4_HEADS,
        value_dim=128,
        state_dtype=torch.bfloat16,
        pool_rows=12,
        seed=tokens,
    )
    replay.accepted[0] = tokens
    gluon = replay.commit("gluon")
    triton = replay.commit("triton")
    for layer in range(2):
        _assert_matches_triton(gluon[layer], triton[layer])


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_unaligned_pool_rows(state_dtype):
    """Row strides off the 16-byte grid (rows_aligned=False) commit the same
    states and leave each row's padding alone."""
    replay = _Batch(
        layers=2,
        batch=4,
        tokens=4,
        heads=QWEN4_HEADS,
        value_dim=128,
        state_dtype=state_dtype,
        pool_rows=9,
        seed=11,
    )
    row_elements = replay.pools[0][0].numel()
    padded = []
    for pool in replay.pools:
        storage = torch.full(
            (pool.shape[0], row_elements + 3), 7.0, device=DEVICE, dtype=state_dtype
        )
        storage[:, :row_elements] = pool.flatten(1)
        padded.append(storage)
    views = [
        s[:, :row_elements].unflatten(1, replay.pools[0].shape[1:]) for s in padded
    ]
    replay.commit("gluon", pools=views, rows_aligned=False)
    triton = replay.commit("triton")
    for layer in range(2):
        _assert_matches_triton(views[layer].contiguous(), triton[layer])
        assert bool((padded[layer][:, row_elements:] == 7.0).all())


@pytest.mark.parametrize("precompacted", [False, True])
def test_selection_skips_unselected_requests(precompacted):
    """Unselected requests are neither read nor written: their rows point far
    outside the pools and the result still matches the Triton commit."""
    replay = _Batch(
        layers=2,
        batch=4,
        tokens=4,
        heads=QWEN4_HEADS,
        value_dim=128,
        state_dtype=torch.bfloat16,
        pool_rows=10,
        seed=5,
    )
    mask = torch.tensor([True, False, True, False], device=DEVICE)
    replay.read[:, ~mask] = 2**30
    replay.write[:, ~mask] = 2**30
    selection = (
        {"selected_requests": torch.tensor([0, 2, 0, 0, 2], device=DEVICE).int()}
        if precompacted
        else {"request_mask": mask}
    )
    gluon = replay.commit("gluon", **selection)
    triton = replay.commit("triton", **selection)
    for layer in range(2):
        _assert_matches_triton(gluon[layer], triton[layer])
        untouched = torch.ones(10, dtype=torch.bool, device=DEVICE)
        untouched[replay.write[layer][mask].long()] = False
        assert torch.equal(gluon[layer][untouched], replay.pools[layer][untouched])


@pytest.mark.parametrize("selected", ["none", "one", "all"])
@pytest.mark.parametrize("precompacted", [False, True])
def test_selection_strides_over_selected_requests(selected, precompacted):
    """A selection runs a capped grid over the selected requests' blocks; the
    mask is compacted in the kernel across several 256-request scan blocks
    (B = 300), and empty selections write nothing."""
    replay = _Batch(
        layers=1,
        batch=300,
        tokens=4,
        heads=(2, 4),
        value_dim=128,
        state_dtype=torch.bfloat16,
        pool_rows=600,
        seed=17,
    )
    mask = torch.zeros(300, dtype=torch.bool, device=DEVICE)
    if selected == "one":
        mask[287] = True
    elif selected == "all":
        mask[:] = True
    if precompacted:
        rows = mask.nonzero().flatten().int()
        selection = torch.zeros(301, dtype=torch.int32, device=DEVICE)
        selection[: rows.numel()] = rows
        selection[300] = rows.numel()
        kwargs = {"selected_requests": selection}
    else:
        kwargs = {"request_mask": mask}
    gluon = replay.commit("gluon", **kwargs)
    triton = replay.commit("triton", **kwargs)
    _assert_matches_triton(gluon[0], triton[0])
    untouched = torch.ones(600, dtype=torch.bool, device=DEVICE)
    untouched[replay.write[0][mask].long()] = False
    assert torch.equal(gluon[0][untouched], replay.pools[0][untouched])


def test_far_state_rows_beyond_int32():
    """Qwen4 BF16 pool rows past 2^31 elements: row offsets are 64-bit."""
    num_k_heads, num_v_heads = QWEN4_HEADS
    row_elements = num_v_heads * 128 * K
    rows = 2**31 // row_elements + 3
    pool = torch.empty(rows, num_v_heads, 128, K, device=DEVICE, dtype=torch.bfloat16)
    replay = _Batch(
        layers=1,
        batch=2,
        tokens=4,
        heads=QWEN4_HEADS,
        value_dim=128,
        state_dtype=torch.bfloat16,
        pool_rows=4,
        seed=9,
    )
    replay.accepted.copy_(torch.tensor([4, 2], dtype=torch.int32))
    near = replay.commit("triton")[0]
    near_writes = replay.write[0].tolist()
    far_reads, far_writes = [rows - 1, rows - 3], [rows - 2, rows - 4]
    for request in range(2):
        pool[far_reads[request]] = replay.pools[0][int(replay.read[0, request])]
    replay.read[0] = torch.tensor(far_reads, dtype=torch.int32)
    replay.write[0] = torch.tensor(far_writes, dtype=torch.int32)
    replay.commit("gluon", pools=[pool])
    for request in range(2):
        _assert_matches_triton(pool[far_writes[request]], near[near_writes[request]])


def test_graph_replay_follows_updated_acceptance():
    """A captured commit replays with the accepted lengths and rows the
    runtime rewrites in place before each replay (padding rows included)."""
    replay = _Batch(
        layers=2,
        batch=6,
        tokens=4,
        heads=QWEN4_HEADS,
        value_dim=128,
        state_dtype=torch.bfloat16,
        pool_rows=14,
        seed=13,
    )
    pools = [p.clone() for p in replay.pools]
    tables = _pool_tables(pools)
    replay.commit_tables("gluon", tables, torch.bfloat16)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay.commit_tables("gluon", tables, torch.bfloat16)
    for accepted, padded in (([4, 0, 2, 1, 3, 4], 5), ([1, 1, 4, 2, 0, 3], 0)):
        for pool, original in zip(pools, replay.pools):
            pool.copy_(original)
        replay.accepted.copy_(torch.tensor(accepted, dtype=torch.int32))
        write = replay.write.clone()
        replay.write[:, padded] = -1
        graph.replay()
        triton = replay.commit("triton")
        for layer in range(2):
            _assert_matches_triton(pools[layer], triton[layer])
        replay.write.copy_(write)


def test_compiles_once_across_batches_windows_and_layers():
    """Batch, layer count, payload capacity and T within a token bucket are
    runtime values: no recompilation as they change."""

    def run(batch: int, tokens: int, layers: int) -> None:
        _Batch(
            layers=layers,
            batch=batch,
            tokens=tokens,
            heads=QWEN4_HEADS,
            value_dim=128,
            state_dtype=torch.bfloat16,
            pool_rows=2 * batch,
            seed=batch,
        ).commit("gluon")

    run(1, 4, 2)
    run(16, 3, 3)
    with assert_no_triton_compile(gluon_gdn_replay_commit_gfx950):
        for batch, layers in ((2, 1), (5, 3), (17, 2), (64, 4)):
            run(batch, 4, layers)
            run(batch, 3, layers)


def test_compiles_once_across_index_pointer_alignments():
    """The runtime packs the write rows with the source rows into one
    ``[2, layers * batch]`` buffer and slices the read rows out of a stack, so
    these pointers sit at any 4-byte offset: no recompilation as it changes."""

    def shifted(values: torch.Tensor, elements: int) -> torch.Tensor:
        pool = torch.zeros(values.numel() + 8, dtype=values.dtype, device=DEVICE)
        view = pool[elements : elements + values.numel()].view(values.shape)
        view.copy_(values)
        return view

    def run(shift: int) -> None:
        replay = _Batch(
            layers=2,
            batch=6,
            tokens=4,
            heads=QWEN4_HEADS,
            value_dim=128,
            state_dtype=torch.bfloat16,
            pool_rows=12,
            seed=shift,
        )
        replay.read = shifted(replay.read, shift)
        replay.write = shifted(replay.write, shift)
        replay.accepted = shifted(replay.accepted, shift)
        pools = replay.commit("gluon")
        triton = replay.commit("triton")
        for layer in range(2):
            _assert_matches_triton(pools[layer], triton[layer])

    run(0)
    with assert_no_triton_compile(gluon_gdn_replay_commit_gfx950):
        for shift in (1, 2, 3, 4, 5):
            run(shift)
