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

"""gfx950 deferred-state GDN verify against the Gluon commit then the Gluon
verify (bitwise) and against an FP64 recurrence."""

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
    GdnPendingReplay,
    _attention_format_signature,
    gdn_decode_mtp,
    gdn_pending_replay_supported,
    gdn_replay_commit,
)
from tokenspeed_kernel.ops.attention.kda import KdaOutputNorm  # noqa: E402
from tokenspeed_kernel.ops.tuning import kernel_warmup  # noqa: E402
from tokenspeed_kernel.selection import select_kernel  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.attention.gdn.deferred_mtp import (  # noqa: E402
    gluon_gdn_deferred_mtp_gfx950,
    launch_gluon_gdn_deferred_mtp_gfx950,
)

DEVICE = "cuda"
K = 128
T = 4
# (key heads, value heads): Qwen4-35B-A3B and Qwen3.8-Flash-Next at TP1.
QWEN4_HEADS = (16, 32)
QWEN38_HEADS = (16, 48)


class _Cycle:
    """One verify forward over the runtime's two payload banks: request ``n``
    of the current batch has pending code ``codes[n]`` (bank * C + row, or
    -1) and reads pool row ``reads[n]``."""

    def __init__(
        self,
        *,
        heads: tuple[int, int],
        layers: int,
        capacity: int,
        codes: list[int],
        pool_rows: int,
        state_dtype: torch.dtype,
        seed: int,
        output_norm: bool = False,
    ):
        num_k_heads, num_v_heads = heads
        gen = torch.Generator(device=DEVICE).manual_seed(seed)
        batch = len(codes)
        width = num_k_heads * K + num_v_heads * K + 2 * num_v_heads
        self.heads = heads
        self.layer = layers - 1
        self.capacity = capacity
        self.payload = torch.randn(
            2, layers, capacity * T, width, device=DEVICE, generator=gen
        ).bfloat16()
        self.steps = torch.randint(
            0, T + 1, (2, capacity), device=DEVICE, generator=gen
        ).int()
        self.pages = torch.randint(
            1, pool_rows, (2, layers, capacity), device=DEVICE, generator=gen
        ).int()
        self.pool = (
            torch.randn(pool_rows, num_v_heads, K, K, device=DEVICE, generator=gen)
            * 0.05
        ).to(state_dtype)
        self.reads = (
            torch.randperm(pool_rows - 1, device=DEVICE, generator=gen)[:batch] + 1
        ).int()
        self.codes = torch.tensor(codes, device=DEVICE, dtype=torch.int32)
        # A pending replay belongs to the page its request reads (in place).
        for request, code in enumerate(codes):
            if code >= 0:
                bank, row = divmod(code, capacity)
                self.pages[bank, self.layer, row] = self.reads[request]
        packed = torch.randn(
            batch * T, (2 * num_k_heads + num_v_heads) * K, device=DEVICE, generator=gen
        ).bfloat16()
        q, k, v = packed.split(
            (num_k_heads * K, num_k_heads * K, num_v_heads * K), dim=-1
        )
        self.q = q.view(batch, T, num_k_heads, K)
        self.k = k.view(batch, T, num_k_heads, K)
        self.v = v.view(batch, T, num_v_heads, K)
        gates = torch.randn(
            batch, T, 2 * num_v_heads, device=DEVICE, generator=gen
        ).bfloat16()
        self.a, self.b = gates[..., num_v_heads:], gates[..., :num_v_heads]
        self.A_log = torch.randn(num_v_heads, device=DEVICE, generator=gen) * 0.5
        self.dt_bias = torch.randn(num_v_heads, device=DEVICE, generator=gen) * 0.5
        self.norm = None
        if output_norm:
            self.norm = KdaOutputNorm(
                gate=torch.randn(
                    batch * T, num_v_heads * K, device=DEVICE, generator=gen
                ).bfloat16(),
                weight=torch.randn(K, device=DEVICE, generator=gen).bfloat16(),
                eps=1e-6,
            )

    def descriptor(self) -> GdnPendingReplay:
        bank = torch.zeros(1, device=DEVICE, dtype=torch.int32)
        return GdnPendingReplay(
            self.payload, self.layer, self.codes, self.steps, self.pages, bank
        )

    def replayed(self, request: int) -> bool:
        """Whether the request's pending tokens apply (in place, live row)."""
        code, read = int(self.codes[request]), int(self.reads[request])
        if code < 0 or read <= 0:
            return False
        bank, row = divmod(code, self.capacity)
        return int(self.pages[bank, self.layer, row]) == read

    def deferred(self, pool: torch.Tensor) -> torch.Tensor:
        """The deferred verify through kernel selection."""
        return gdn_decode_mtp(
            self.q, self.k, self.v, A_log=self.A_log, a=self.a,
            dt_bias=self.dt_bias, b=self.b, initial_state=pool,
            initial_state_indices=self.reads, tree_ancestors=None,
            pending_replay=self.descriptor(), output_norm=self.norm,
        )  # fmt: skip

    def launch(self, pool: torch.Tensor) -> torch.Tensor:
        """The launcher directly (any supported pool dtype)."""
        return launch_gluon_gdn_deferred_mtp_gfx950(
            self.q, self.k, self.v, self.a, self.b, self.A_log, self.dt_bias,
            state=pool, read_indices=self.reads, payload=self.payload,
            layer=self.layer, pending_rows=self.codes, pending_steps=self.steps,
            pending_pages=self.pages, scale=K**-0.5, use_qk_l2norm=True,
            norm_gate=None if self.norm is None else self.norm.gate,
            norm_weight=None if self.norm is None else self.norm.weight,
            norm_eps=None if self.norm is None else self.norm.eps,
            warm_variants=False,
        )  # fmt: skip

    def commit_then_verify(self, pool: torch.Tensor) -> torch.Tensor:
        """The two-launch sequence: Gluon commit of each bank's replayed
        rows in place, then the Gluon committed-state verify."""
        layers = self.payload.shape[1]
        parameters = torch.zeros(layers, 2, self.heads[1], device=DEVICE)
        parameters[self.layer, 0] = self.A_log
        parameters[self.layer, 1] = self.dt_bias
        for bank in range(2):
            rows = torch.full(
                (layers, self.capacity), -1, device=DEVICE, dtype=torch.int32
            )
            for request, code in enumerate(self.codes.tolist()):
                if code // self.capacity == bank and self.replayed(request):
                    rows[self.layer, code % self.capacity] = self.reads[request]
            gdn_replay_commit(
                self.payload[bank],
                parameters,
                state_addresses=torch.tensor(
                    [pool.data_ptr()] * layers, dtype=torch.uint64, device=DEVICE
                ),
                state_row_strides=torch.tensor(
                    [pool.stride(0)] * layers, dtype=torch.int64, device=DEVICE
                ),
                read_indices=rows,
                write_indices=rows,
                accepted_length=self.steps[bank],
                request_mask=None,
                selected_requests=None,
                draft_token_num=T,
                geometry=(*self.heads, K, K),
                state_dtype=pool.dtype,
                rows_aligned=True,
                solution="gluon",
            )
        return gdn_decode_mtp(
            self.q, self.k, self.v, A_log=self.A_log, a=self.a,
            dt_bias=self.dt_bias, b=self.b, initial_state=pool,
            initial_state_indices=self.reads, tree_ancestors=None,
            pending_replay=None, output_norm=self.norm, solution="gluon",
        )  # fmt: skip

    def reference_state(self, request: int) -> torch.Tensor:
        """FP64 accepted state of one request."""
        num_k_heads, num_v_heads = self.heads
        read = int(self.reads[request])
        state = (
            self.pool[read].double()
            if read >= 0
            else torch.zeros(self.pool.shape[1:], device=DEVICE, dtype=torch.float64)
        )
        if not self.replayed(request):
            return state
        bank, row = divmod(int(self.codes[request]), self.capacity)
        steps = int(self.steps[bank, row].clamp(0, T))
        if steps == 0:
            return state
        rows = self.payload[bank, self.layer, row * T : row * T + steps].double()
        k, v, a, b = rows.split(
            (num_k_heads * K, num_v_heads * K, num_v_heads, num_v_heads), -1
        )
        k = F.normalize(k.view(1, steps, num_k_heads, K), dim=-1, eps=1e-6)
        _, states = torch_gdn_recurrence(
            k,
            k,
            v.view(1, steps, num_v_heads, K),
            gdn_gate(
                a.view(1, steps, num_v_heads),
                self.dt_bias.double(),
                self.A_log.double(),
            ),
            torch.sigmoid(b.view(1, steps, num_v_heads)),
            state[None],
            scale=1.0,
            parents=None,
            compute_dtype=torch.float64,
        )
        return states[0, steps - 1]

    def reference_output(self, accepted: torch.Tensor) -> torch.Tensor:
        """FP64 verify outputs from the stored accepted states."""
        initial = accepted[self.reads.clamp(min=0).long()].double()
        initial[self.reads < 0] = 0
        out, _ = torch_gdn_recurrence(
            F.normalize(self.q.double(), dim=-1, eps=1e-6),
            F.normalize(self.k.double(), dim=-1, eps=1e-6),
            self.v,
            gdn_gate(self.a.double(), self.dt_bias.double(), self.A_log.double()),
            torch.sigmoid(self.b.double()),
            initial,
            scale=K**-0.5,
            parents=None,
            compute_dtype=torch.float64,
        )
        return out


# Codes over both banks (capacity 8): pending rows of every length 0..4, a
# fresh request (-1), a padding request (read row -1), and a pending row whose
# page is not its read row.
_CAPACITY = 8
_CODES = [2, 8 + 4, -1, 5, 8 + 0, 1, 3, 8 + 5]


def _cycle(heads, state_dtype, *, output_norm=False, seed=0) -> _Cycle:
    cycle = _Cycle(
        heads=heads,
        layers=3,
        capacity=_CAPACITY,
        codes=_CODES,
        pool_rows=20,
        state_dtype=state_dtype,
        seed=seed,
        output_norm=output_norm,
    )
    # Replayed lengths: code 2 -> 0, 12 -> 3, 5 -> 6 (clamped to 4), 8 -> -1
    # (clamped to 0), 3 -> 2, 13 -> 1; code 1's page is foreign.
    cycle.steps.copy_(
        torch.tensor(
            [[1, 4, 0, 2, 3, 6, 2, 1], [-1, 4, 2, 1, 3, 1, 4, 1]], dtype=torch.int32
        )
    )
    cycle.reads[2] = -1
    cycle.pages[0, cycle.layer, 1] = (cycle.reads[5] % 19) + 1
    return cycle


@pytest.mark.parametrize("heads", [QWEN4_HEADS, QWEN38_HEADS, (2, 4)])
def test_pending_replay_selects_gluon(heads):
    """The runtime gate finds the gfx950 kernel; committed-state verifies
    keep selecting the ordinary verify."""
    assert gdn_pending_replay_supported(
        torch.bfloat16, geometry=(*heads, K, K), state_dtype=torch.bfloat16
    )
    meta = torch.empty(0, dtype=torch.bfloat16, device="meta")
    traits = {
        "head_dim": K,
        "value_head_dim": K,
        "verify_tokens": T,
        "output_only": True,
        "tree": False,
    }
    signature = _attention_format_signature(q=meta, k=meta, v=meta)
    pending = select_kernel(
        "attention",
        "gdn_decode_mtp",
        signature,
        traits={**traits, "pending_replay": True, "output_norm": True},
    )
    committed = select_kernel(
        "attention",
        "gdn_decode_mtp",
        signature,
        traits={**traits, "pending_replay": False, "output_norm": True},
    )
    assert pending.name == "gluon_gdn_deferred_mtp_gfx950"
    assert committed.name == "gluon_gdn_decode_mtp_gfx950"


@pytest.mark.parametrize("output_norm", [False, True])
@pytest.mark.parametrize("heads", [QWEN4_HEADS, QWEN38_HEADS, (2, 4)])
def test_matches_commit_then_verify_bitwise(heads, output_norm):
    """Stored states equal the Gluon commit's and outputs a commit followed by
    the Gluon verify, bit for bit; untouched rows stay untouched."""
    cycle = _cycle(heads, torch.bfloat16, output_norm=output_norm, seed=sum(heads))
    actual_pool = cycle.pool.clone()
    expected_pool = cycle.pool.clone()
    actual = cycle.deferred(actual_pool)
    expected = cycle.commit_then_verify(expected_pool)
    live = cycle.reads >= 0
    assert torch.equal(actual_pool, expected_pool)
    assert torch.equal(actual[live], expected[live])
    replayed = [n for n in range(len(_CODES)) if cycle.replayed(n)]
    written = cycle.reads[replayed].long()
    unwritten = torch.ones(cycle.pool.shape[0], dtype=torch.bool, device=DEVICE)
    unwritten[written] = False
    assert torch.equal(actual_pool[unwritten], cycle.pool[unwritten])
    # Every kind of request is present: replays of 1..4 tokens and of none.
    lengths = {
        int(cycle.steps.view(-1)[int(cycle.codes[n])].clamp(0, T)) for n in replayed
    }
    assert lengths == {0, 1, 2, 3, 4}


@pytest.mark.parametrize("output_norm", [False, True])
@pytest.mark.parametrize("batch", [8, 24, 48])
def test_every_wave_variant_matches_bitwise(batch, output_norm):
    """The batch picks four, two or one waves per head (Qwen4 heads on
    MI350X); every variant keeps the two-launch sequence's bits. A different
    summation order flips about 2e-5 of the outputs by one unit, so each
    variant draws about 10^6 outputs (the fused norm's row sums once did)."""
    for draw in range(8 * 8 // batch + 1):
        gen = torch.Generator().manual_seed(1000 * batch + draw)
        codes = torch.randperm(2 * batch, generator=gen)[:batch].tolist()
        codes = [-1 if n % 7 == 3 else code for n, code in enumerate(codes)]
        cycle = _Cycle(
            heads=QWEN4_HEADS,
            layers=2,
            capacity=batch,
            codes=codes,
            pool_rows=batch + 3,
            state_dtype=torch.bfloat16,
            seed=1000 * batch + draw,
            output_norm=output_norm,
        )
        actual_pool = cycle.pool.clone()
        expected_pool = cycle.pool.clone()
        actual = cycle.deferred(actual_pool)
        expected = cycle.commit_then_verify(expected_pool)
        assert torch.equal(actual_pool, expected_pool)
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("heads", [QWEN4_HEADS, QWEN38_HEADS])
def test_matches_fp64_recurrence(heads, state_dtype):
    """Accepted states match an FP64 replay to one pool rounding, and outputs
    an FP64 verify of the stored states to the output rounding; the FP32 pool
    also matches the two-launch sequence bit for bit."""
    cycle = _cycle(heads, state_dtype, seed=7)
    pool = cycle.pool.clone()
    out = cycle.launch(pool)
    fp32 = state_dtype == torch.float32
    for request in range(len(_CODES)):
        read = int(cycle.reads[request])
        if read < 0:
            continue
        torch.testing.assert_close(
            pool[read].double(),
            cycle.reference_state(request),
            rtol=1e-5 if fp32 else 1e-2,
            atol=1e-6 if fp32 else 2e-4,
        )
    live = cycle.reads >= 0
    expected = cycle.reference_output(pool)
    torch.testing.assert_close(out[live].double(), expected[live], rtol=4e-3, atol=2e-5)
    if fp32:
        two_launch = cycle.pool.clone()
        assert torch.equal(out[live], cycle.commit_then_verify(two_launch)[live])
        assert torch.equal(pool, two_launch)


def test_far_state_rows_beyond_int32():
    """BF16 pool rows past 2^31 elements: the row offsets are 64-bit."""
    num_v_heads = QWEN4_HEADS[1]
    rows = 2**31 // (num_v_heads * K * K) + 3 + len(_CODES)
    cycle = _cycle(QWEN4_HEADS, torch.bfloat16, seed=3)
    near_pool = cycle.pool.clone()
    expected = cycle.deferred(near_pool)
    replayed = [cycle.replayed(n) for n in range(len(_CODES))]
    near_reads = cycle.reads.clone()
    live = near_reads >= 0
    far_reads = torch.arange(rows - 1, rows - 1 - len(_CODES), -1, device=DEVICE).int()
    far_reads[~live] = -1
    far = torch.empty(rows, num_v_heads, K, K, device=DEVICE, dtype=torch.bfloat16)
    far[far_reads[live].long()] = cycle.pool[near_reads[live].long()]
    for request, code in enumerate(_CODES):
        if code >= 0:
            bank, row = divmod(code, cycle.capacity)
            # Replayed rows follow their read row; the others keep a foreign page.
            cycle.pages[bank, cycle.layer, row] = (
                far_reads[request] if replayed[request] else 1
            )
    cycle.reads = far_reads
    actual = cycle.deferred(far)
    assert torch.equal(actual[live], expected[live])
    assert torch.equal(far[far_reads[live].long()], near_pool[near_reads[live].long()])


def test_graph_replay_follows_updated_metadata():
    """A captured verify replays with the codes, accepted lengths, pages and
    read rows the runtime rewrites in place, including a code moving to the
    other bank and a request turning into padding."""
    cycle = _cycle(QWEN4_HEADS, torch.bfloat16, seed=11)
    pool = cycle.pool.clone()
    cycle.deferred(pool)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = cycle.deferred(pool)
    for codes, steps in (
        (
            [8 + 2, 4, 0, -1, 1, 8 + 3, 8 + 1, 5],
            [[2, 4, 1, 3, 0, 4, 3, 1], [4, 1, 3, 2, 4, 2, 1, 3]],
        ),
        (
            [1, -1, 8 + 4, 2, 0, 8 + 2, 3, 8 + 0],
            [[4, 4, 4, 4, 4, 4, 4, 4], [1, 2, 3, 4, 1, 2, 3, 4]],
        ),
    ):
        cycle.codes.copy_(torch.tensor(codes, dtype=torch.int32))
        cycle.steps.copy_(torch.tensor(steps, dtype=torch.int32))
        cycle.reads.copy_(cycle.reads.roll(1))
        for request, code in enumerate(codes):
            if code >= 0 and int(cycle.reads[request]) > 0:
                bank, row = divmod(code, cycle.capacity)
                cycle.pages[bank, cycle.layer, row] = cycle.reads[request]
        expected_pool = pool.clone()
        expected = cycle.commit_then_verify(expected_pool)
        graph.replay()
        live = cycle.reads >= 0
        assert torch.equal(pool, expected_pool)
        assert torch.equal(captured[live], expected[live])


def test_compiles_once_across_batches_capacities_and_layers():
    """Batch, bank capacity, layer and the rows are runtime values; the waves
    per head follow the batch in three buckets, which startup warmup
    compiles together."""

    def run(batch: int, capacity: int, layers: int) -> None:
        codes = [(3 * n) % (2 * capacity) if n % 3 else -1 for n in range(batch)]
        cycle = _Cycle(
            heads=QWEN4_HEADS,
            layers=layers,
            capacity=capacity,
            codes=codes,
            pool_rows=batch + 2,
            state_dtype=torch.bfloat16,
            seed=batch,
        )
        cycle.deferred(cycle.pool)

    with kernel_warmup(enabled=True):
        run(2, 64, 2)
    with assert_no_triton_compile(gluon_gdn_deferred_mtp_gfx950):
        for batch, capacity, layers in (
            (1, 1, 2),
            (5, 8, 3),
            (16, 16, 1),
            (17, 32, 4),
            (33, 64, 1),
            (64, 64, 3),
        ):
            run(batch, capacity, layers)
