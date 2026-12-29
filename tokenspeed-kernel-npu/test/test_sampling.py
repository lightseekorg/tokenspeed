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

"""Operator-owned scratch and min-p filtering survive changed-input NPU Graph replay."""

import pytest
import torch

pytest.importorskip("torch_npu")
pytestmark = pytest.mark.skipif(
    not torch.npu.is_available(), reason="requires Ascend NPU"
)


@pytest.mark.parametrize("rows,vocab", [(1, 4), (3, 1025), (32, 163840)])
def test_sampling_dispatch_matches_cpu_and_replays(rows, vocab):
    from tokenspeed_kernel_npu.ops.sampling import (
        SamplingWorkspace,
        min_p_renorm_prob,
        sample_from_probs,
    )

    workspace = SamplingWorkspace.create(rows, vocab, "npu")
    probs = torch.empty((rows, vocab), dtype=torch.float32, device="npu")
    coins = torch.empty(rows, dtype=torch.float32, device="npu")
    min_ps = torch.empty_like(coins)
    out = torch.empty(rows, dtype=torch.int32, device="npu")

    def run():
        return sample_from_probs(
            min_p_renorm_prob(probs, min_ps), coins, workspace, out=out
        )

    def update(variant):
        values = (torch.arange(vocab).remainder(31) + 1).double()
        if variant:
            values = values.flip(0)
        host = values.expand(rows, -1).clone()
        host_min = torch.linspace(0.0, 0.8, rows)
        host_coins = torch.linspace(0.123456, 0.891234, rows)
        kept = host * (host >= host.amax(1, keepdim=True) * host_min[:, None])
        expected = (
            torch.searchsorted(
                kept.cumsum(1),
                host_coins.double()[:, None] * kept.sum(1, keepdim=True),
                right=True,
            )
            .squeeze(1)
            .int()
        )
        probs.copy_(host.float())
        min_ps.copy_(host_min)
        coins.copy_(host_coins)
        return expected

    expected = update(0)
    result = run()
    assert result.data_ptr() == out.data_ptr()
    assert torch.equal(result.cpu(), expected)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = run()
    for variant in (1, 0):
        expected = update(variant)
        graph.replay()
        assert captured.data_ptr() == out.data_ptr()
        assert torch.equal(captured.cpu(), expected)


def test_sampling_workspace_rejects_invalid_geometry():
    from tokenspeed_kernel_npu.ops.sampling import SamplingWorkspace

    for rows, vocab in ((0, 4), (1, 0)):
        with pytest.raises(ValueError, match="must be positive"):
            SamplingWorkspace.create(rows, vocab, "meta")


def _make_score_inputs(device, dtype, width):
    vocab = 16
    pool_rows = 4
    slots = torch.tensor([2, 1], dtype=torch.int64, device=device)
    logits = torch.linspace(
        -2.0, 2.0, steps=slots.numel() * width * vocab, device=device, dtype=dtype
    ).view(slots.numel() * width, vocab)
    logits[0, 3] = -torch.inf
    counts = torch.zeros((pool_rows, vocab), dtype=torch.int32, device=device)
    counts[2, 1] = 2
    counts[1, 5] = 1
    logit_bias = torch.zeros((pool_rows, vocab), dtype=torch.bfloat16, device=device)
    logit_bias[2, 4] = 0.5
    logit_bias[2, 3] = 1.0
    logit_bias[1, 7] = -0.25
    rep = torch.tensor([1.0, 1.25, 1.5, 1.0], dtype=torch.bfloat16, device=device)
    freq = torch.tensor([0.0, 0.25, 0.5, 0.0], dtype=torch.bfloat16, device=device)
    pres = torch.tensor([0.0, 0.125, 0.25, 0.0], dtype=torch.bfloat16, device=device)
    temp = torch.tensor([1.0, 0.5, 2.0, 1.0], dtype=torch.float32, device=device)
    candidates = (
        None
        if width == 1
        else torch.tensor(
            [[9, 1, 4, -1], [0, 5, 5, 2]], dtype=torch.int32, device=device
        )
    )
    return (
        logits,
        slots,
        counts,
        logit_bias,
        rep,
        freq,
        pres,
        temp,
        candidates,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
@pytest.mark.parametrize("width", [1, 4], ids=["sample", "verify"])
@pytest.mark.parametrize("native_available", [False, True], ids=["fallback", "native"])
def test_prepare_sampling_scores_dispatch_and_fallback(
    monkeypatch, dtype, width, native_available
):
    import tokenspeed_kernel_npu.ops.sampling as sampling_ops

    dispatched = []

    def stub_native(*args):
        dispatched.append((args[0].device.type, args[0].dtype))
        return sampling_ops._torch_prepare_sampling_scores(*args)

    monkeypatch.setattr(
        sampling_ops,
        "_native_prepare_sampling_scores",
        (lambda: stub_native) if native_available else (lambda: None),
    )

    inputs = _make_score_inputs("npu", dtype, width)
    logits, slots = inputs[0], inputs[1]
    out = sampling_ops.prepare_sampling_scores(*inputs)
    expected = sampling_ops._torch_prepare_sampling_scores(*inputs)
    assert out.dtype == torch.float32
    assert out.shape == logits.shape
    torch.testing.assert_close(out.cpu(), expected.cpu(), atol=0, rtol=0)
    assert torch.isneginf(out[0, 3].cpu())

    # Request 0 (slot 2): rep=1.5, freq=0.5, pres=0.25, temp=2.0, committed count[1]=2.
    raw_01 = logits[0, 1].float().cpu().item()
    penalized_01 = (raw_01 / 1.5 if raw_01 > 0 else raw_01 * 1.5) - 0.5 * 2 - 0.25
    assert out[0, 1].cpu().item() == pytest.approx(penalized_01 / 2.0, rel=0, abs=1e-6)
    if width == 4:
        raw_11 = logits[1, 1].float().cpu().item()
        penalized_11 = (raw_11 / 1.5 if raw_11 > 0 else raw_11 * 1.5) - 0.5 * 3 - 0.25
        assert out[1, 1].cpu().item() == pytest.approx(
            penalized_11 / 2.0, rel=0, abs=1e-6
        )
        raw_24 = logits[2, 4].float().cpu().item()
        penalized_24 = (
            (raw_24 / 1.5 if raw_24 > 0 else raw_24 * 1.5) - 0.5 * 1 - 0.25 + 0.5
        )
        assert out[2, 4].cpu().item() == pytest.approx(
            penalized_24 / 2.0, rel=0, abs=1e-6
        )

    expect_native = native_available and dtype in (torch.bfloat16, torch.float32)
    assert dispatched == ([("npu", dtype)] if expect_native else [])

    empty = sampling_ops.prepare_sampling_scores(
        logits[:0], slots[:0], *inputs[2:-1], None
    )
    assert empty.shape == (0, logits.shape[1])
    assert empty.dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_prepare_sampling_scores_native_matches_torch_and_replays(dtype):
    import tokenspeed_kernel_npu.ops.sampling as sampling_ops

    if sampling_ops._native_prepare_sampling_scores() is None:
        pytest.skip(
            "installed flash_ops does not provide custom::npu_prepare_sampling_scores"
        )

    inputs = _make_score_inputs("npu", dtype, width=4)
    logits = inputs[0]
    actual = sampling_ops.prepare_sampling_scores(*inputs)
    expected = sampling_ops._torch_prepare_sampling_scores(*inputs)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), atol=1e-5, rtol=1e-5)
    assert torch.isneginf(actual[0, 3].cpu())

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = sampling_ops.prepare_sampling_scores(*inputs)
    logits.neg_()
    logits[0, 3] = -torch.inf
    graph.replay()
    replayed_expected = sampling_ops._torch_prepare_sampling_scores(*inputs)
    torch.testing.assert_close(
        captured.cpu(), replayed_expected.cpu(), atol=1e-5, rtol=1e-5
    )
    assert torch.isneginf(captured[0, 3].cpu())


def _ref_philox4x32_uniform(
    seed: int, c0: int, c1: int, c2: int = 0, c3: int = 0
) -> float:
    m0, m1 = 0xD2511F53, 0xCD9E8D57
    w0, w1 = 0x9E3779B9, 0xBB67AE85
    mask = 0xFFFFFFFF
    s = seed & 0xFFFFFFFFFFFFFFFF
    k0, k1 = s & mask, (s >> 32) & mask
    x0, x1, x2, x3 = c0 & mask, c1 & mask, c2 & mask, c3 & mask
    for _ in range(10):
        p0 = x0 * m0
        p1 = x2 * m1
        x0 = (((p1 >> 32) & mask) ^ x1 ^ k0) & mask
        x2 = (((p0 >> 32) & mask) ^ x3 ^ k1) & mask
        x1 = p1 & mask
        x3 = p0 & mask
        k0 = (k0 + w0) & mask
        k1 = (k1 + w1) & mask
    uniform = float((x0 >> 8) & 0xFFFFFF) * (1.0 / (1 << 24))
    return max(uniform, torch.finfo(torch.float32).tiny)


def _load_kernel_test_utils():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "sampling_kernel_test_utils",
        Path(__file__).resolve().parents[2] / "tokenspeed-kernel/test/utils.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_chain_verify_coins_ascend_matches_reference_and_replays():
    from tokenspeed_kernel.ops.sampling import chain_verify_coins
    from tokenspeed_kernel.ops.sampling.triton.ascend import _ascend_chain_verify_coins
    from tokenspeed_kernel.selection import select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    selected = select_kernel(
        "sampling",
        "chain_verify_coins",
        format_signature(coins=dense_tensor_format(torch.float32)),
    )
    assert selected.name == "ascend_chain_verify_coins"

    position = torch.iinfo(torch.int32).max
    seeds = torch.tensor(
        [0, 17, 17, 17 + 2**40, 17, -1, -(1 << 62)], dtype=torch.int64, device="npu"
    )
    positions = torch.tensor(
        [0, position, position, position, position - 1, 123456, 789],
        dtype=torch.int64,
        device="npu",
    )
    slots = torch.tensor([1, 2, 3, 4, 5, 6, 0, 0], dtype=torch.int32, device="npu")

    def run(req_slots, width):
        rows = req_slots.numel()
        accept = torch.empty((rows, width), dtype=torch.float32, device="npu")
        final = torch.empty((rows,), dtype=torch.float32, device="npu")
        chain_verify_coins(req_slots, seeds, positions, coins=accept, final_coins=final)
        return accept, final

    accept, final = run(slots, 8)
    assert ((accept > 0) & (accept < 1)).all()
    assert ((final > 0) & (final < 1)).all()
    assert torch.equal(accept[0], accept[1])
    assert torch.equal(final[0], final[1])
    assert torch.equal(accept[6], accept[7])
    assert torch.equal(final[6], final[7])
    # Change only the high seed bits (slot 1 vs 3), then only round position (slot 1 vs 4).
    assert not torch.equal(accept[0], accept[2])
    assert not torch.equal(final[0], final[2])
    assert not torch.equal(accept[0], accept[3])
    assert not torch.equal(final[0], final[3])
    assert not torch.equal(accept[3, 1:], accept[0, :-1])
    assert (accept != final[:, None]).any(dim=0).all()

    accept_cpu, final_cpu = accept.cpu(), final.cpu()
    seeds_cpu, pos_cpu, slots_cpu = seeds.cpu(), positions.cpu(), slots.cpu()
    for row in range(slots.numel()):
        slot = int(slots_cpu[row].item())
        seed = int(seeds_cpu[slot].item())
        round_tag = (int(pos_cpu[slot].item()) & 0xFFFFFFFF) | 0x80000000
        assert final_cpu[row].item() == _ref_philox4x32_uniform(seed, 0, round_tag)
        for depth in range(8):
            assert accept_cpu[row, depth].item() == _ref_philox4x32_uniform(
                seed, depth + 1, round_tag
            )

    # Width 1 compiles its own BLOCK=1 bucket; test it before the reuse guard.
    actual_a1, actual_f1 = run(slots[:1], 1)
    assert torch.equal(actual_a1, accept[:1, :1])
    assert torch.equal(actual_f1, final[:1])

    helper = _load_kernel_test_utils()
    with helper.assert_no_triton_compile(_ascend_chain_verify_coins):
        for rows, width, stride in ((3, 5, 1), (7, 6, 2), (13, 7, 3)):
            row_order = torch.arange(rows - 1, -1, -1, device="npu") % slots.numel()
            reordered = torch.empty_strided(
                (rows,), (stride,), dtype=slots.dtype, device="npu"
            )
            reordered.copy_(slots[row_order])
            actual_accept, actual_final = run(reordered, width)
            assert torch.equal(actual_accept, accept[row_order, :width])
            assert torch.equal(actual_final, final[row_order])

    # Verify NPU Graph capture and replay with mutated request slots.
    g_slots = torch.zeros(4, dtype=torch.int32, device="npu")
    g_accept = torch.empty((4, 8), dtype=torch.float32, device="npu")
    g_final = torch.empty((4,), dtype=torch.float32, device="npu")
    chain_verify_coins(g_slots, seeds, positions, coins=g_accept, final_coins=g_final)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        chain_verify_coins(
            g_slots, seeds, positions, coins=g_accept, final_coins=g_final
        )
    for live in ([4, 1, 0, 5], [2, 3, 1, 6]):
        g_slots.copy_(torch.tensor(live, dtype=torch.int32, device="npu"))
        g_accept.zero_()
        g_final.zero_()
        graph.replay()
        expected_accept, expected_final = run(g_slots, 8)
        assert torch.equal(g_accept, expected_accept)
        assert torch.equal(g_final, expected_final)
    graph.reset()


def test_chain_verify_coins_ascend_read_slot_past_int32_offset():
    from tokenspeed_kernel.ops.sampling import chain_verify_coins

    stride = 2**30 + 1
    free_bytes, _ = torch.npu.mem_get_info()
    if free_bytes < (2 * stride + 1) * 4 + 2**30:
        pytest.skip("requires an 8 GiB strided slot buffer")
    compact = torch.tensor([1, 2, 3], dtype=torch.int32, device="npu")
    slots = torch.empty_strided((3,), (stride,), dtype=compact.dtype, device="npu")
    slots.copy_(compact)
    seeds = torch.tensor([0, 100, 200, 300], dtype=torch.int64, device="npu")
    positions = torch.tensor([0, 1024, 2048, 4096], dtype=torch.int64, device="npu")
    expected_accept = torch.empty((3, 4), dtype=torch.float32, device="npu")
    expected_final = torch.empty((3,), dtype=torch.float32, device="npu")
    actual_accept = torch.empty_like(expected_accept)
    actual_final = torch.empty_like(expected_final)
    chain_verify_coins(
        compact, seeds, positions, coins=expected_accept, final_coins=expected_final
    )
    chain_verify_coins(
        slots, seeds, positions, coins=actual_accept, final_coins=actual_final
    )
    assert torch.equal(actual_accept, expected_accept)
    assert torch.equal(actual_final, expected_final)


def test_tree_verify_coins_ascend_matches_reference_and_replays():
    from tokenspeed_kernel.ops.sampling.triton.ascend import _ascend_tree_verify_coins
    from tokenspeed_kernel.ops.sampling.triton.draft_prob_verify import (
        tree_verify_coins,
    )
    from tokenspeed_kernel.selection import select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    selected = select_kernel(
        "sampling",
        "tree_verify_coins",
        format_signature(coins=dense_tensor_format(torch.float32)),
    )
    assert selected.name == "ascend_tree_verify_coins"

    seeds = torch.tensor(
        [17, 17, 99, 17, 17, -1, -(1 << 62), 17, 17, 17],
        dtype=torch.int64,
        device="npu",
    )
    offsets = torch.tensor(
        [
            10,
            10,
            10,
            11,
            9,
            42,
            1000,
            (1 << 30) + 10,
            (1 << 31) + 10,
            (1 << 32) + 10,
        ],
        dtype=torch.int64,
        device="npu",
    )
    slots = torch.arange(seeds.numel(), dtype=torch.int32, device="npu")
    depths = torch.tensor(
        [
            [0, 1, 1, 2, 2, 3, 1, 4],
            [0, 1, 1, 2, 2, 3, 1, 4],
            [0, 1, 1, 2, 2, 3, 1, 4],
            [0, 1, 1, 2, 2, 3, 1, 4],
            [0, 1, 1, 2, 2, 3, 1, 4],
            [0, 1, 2, 2, 3, 3, 4, 4],
            [0, 0, 1, 2, 3, 4, 5, 6],
            [0, 1, 1, 2, 2, 3, 1, 4],
            [0, 1, 1, 2, 2, 3, 1, 4],
            [0, 1, 1, 2, 2, 3, 1, 4],
        ],
        dtype=torch.int32,
        device="npu",
    )

    def run(row_slots, row_depths, *, depths_stride=None, coins_stride=None):
        bs, num_nodes = row_depths.shape
        if depths_stride is not None:
            padded = torch.empty(
                (bs, depths_stride), dtype=row_depths.dtype, device="npu"
            )
            padded[:, :num_nodes].copy_(row_depths)
            row_depths = padded[:, :num_nodes]
        c_stride = num_nodes if coins_stride is None else coins_stride
        coins = torch.empty((bs, c_stride), dtype=torch.float32, device="npu")[
            :, :num_nodes
        ]
        final = torch.empty((bs,), dtype=torch.float32, device="npu")
        tree_verify_coins(row_slots, seeds, offsets, row_depths, coins, final)
        torch.npu.synchronize()
        return coins, final

    coins, final = run(slots, depths)
    # Same seed and offset yield identical coins; distinct seed/offset (including
    # offsets differing only in bit 30, bit 31, or bit 32) produce distinct draws.
    assert torch.equal(coins[0], coins[1])
    assert torch.equal(final[0], final[1])
    assert not torch.equal(coins[0], coins[2])
    assert not torch.equal(final[0], final[3])
    assert not torch.equal(final[0], final[4])
    for high_row in (7, 8, 9):
        assert not torch.equal(coins[0], coins[high_row])
        assert not torch.equal(final[0], final[high_row])
    assert (coins > 0).all() and (coins < 1).all()
    assert (final > 0).all() and (final < 1).all()

    coins_cpu, final_cpu = coins.cpu(), final.cpu()
    seeds_cpu, off_cpu = seeds.cpu(), offsets.cpu()
    depths_cpu, slots_cpu = depths.cpu(), slots.cpu()
    for row in range(slots.numel()):
        slot = int(slots_cpu[row].item())
        seed = int(seeds_cpu[slot].item())
        offset = int(off_cpu[slot].item())
        assert final_cpu[row].item() == _ref_philox4x32_uniform(
            seed,
            0,
            offset & 0xFFFFFFFF,
            (offset >> 32) & 0xFFFFFFFF,
            0x40000000,
        )
        for node in range(depths.shape[1]):
            depth = int(depths_cpu[row, node].item())
            pos = offset + max(depth - 1, 0)
            assert coins_cpu[row, node].item() == _ref_philox4x32_uniform(
                seed,
                node + 1,
                pos & 0xFFFFFFFF,
                (pos >> 32) & 0xFFFFFFFF,
                0x40000000,
            )

    helper = _load_kernel_test_utils()
    with helper.assert_no_triton_compile(_ascend_tree_verify_coins):
        for bs, num_nodes, d_stride, c_stride in (
            (3, 5, 8, 9),
            (5, 6, 7, 10),
            (7, 7, 12, 13),
        ):
            row_order = torch.arange(bs - 1, -1, -1, device="npu") % slots.numel()
            actual_coins, actual_final = run(
                slots[row_order],
                depths[row_order, :num_nodes],
                depths_stride=d_stride,
                coins_stride=c_stride,
            )
            assert torch.equal(actual_coins, coins[row_order, :num_nodes])
            assert torch.equal(actual_final, final[row_order])

    # Verify NPU Graph capture and replay with updated offsets and depths.
    g_slots = slots[:4].clone()
    g_offsets = offsets.clone()
    g_depths = depths[:4].clone()
    g_coins = torch.empty((4, 8), dtype=torch.float32, device="npu")
    g_final = torch.empty((4,), dtype=torch.float32, device="npu")
    tree_verify_coins(g_slots, seeds, g_offsets, g_depths, g_coins, g_final)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        tree_verify_coins(g_slots, seeds, g_offsets, g_depths, g_coins, g_final)
    for new_depths in (depths[2:6], depths[3:7]):
        g_offsets.add_(100)
        g_depths.copy_(new_depths)
        g_coins.zero_()
        g_final.zero_()
        graph.replay()
        expected_coins = torch.empty_like(g_coins)
        expected_final = torch.empty_like(g_final)
        tree_verify_coins(
            g_slots, seeds, g_offsets, g_depths, expected_coins, expected_final
        )
        assert torch.equal(g_coins, expected_coins)
        assert torch.equal(g_final, expected_final)
    graph.reset()


def test_tree_verify_coins_ascend_past_int32_offset():
    from tokenspeed_kernel.ops.sampling.triton.draft_prob_verify import (
        tree_verify_coins,
    )

    bs, num_nodes = 3, 4
    stride = 2**30 + 1  # row 2 reaches element offset 2**31 + 2 (> int32 max)
    needed_bytes = ((bs - 1) * stride + num_nodes) * 4
    free_bytes, _ = torch.npu.mem_get_info()
    if free_bytes < needed_bytes + 2**30:
        pytest.skip("requires an 8 GiB strided buffer")

    compact_slots = torch.tensor([1, 2, 3], dtype=torch.int32, device="npu")
    compact_depths = torch.tensor(
        [[0, 1, 1, 2], [0, 1, 2, 3], [0, 0, 1, 2]],
        dtype=torch.int32,
        device="npu",
    )
    seeds = torch.tensor([0, 100, 200, 300], dtype=torch.int64, device="npu")
    offsets = torch.tensor([0, 1024, 2048, 4096], dtype=torch.int64, device="npu")

    expected_coins = torch.empty((bs, num_nodes), dtype=torch.float32, device="npu")
    expected_final = torch.empty((bs,), dtype=torch.float32, device="npu")
    tree_verify_coins(
        compact_slots, seeds, offsets, compact_depths, expected_coins, expected_final
    )

    # 1) slot_stride > int32 offset
    big_slots = torch.empty_strided((bs,), (stride,), dtype=torch.int32, device="npu")
    big_slots.copy_(compact_slots)
    actual_coins = torch.empty_like(expected_coins)
    actual_final = torch.empty_like(expected_final)
    tree_verify_coins(
        big_slots, seeds, offsets, compact_depths, actual_coins, actual_final
    )
    assert torch.equal(actual_coins, expected_coins)
    assert torch.equal(actual_final, expected_final)
    del big_slots

    # 2) depths_row_stride > int32 offset
    big_depths = torch.empty_strided(
        (bs, num_nodes), (stride, 1), dtype=torch.int32, device="npu"
    )
    big_depths.copy_(compact_depths)
    actual_coins = torch.empty_like(expected_coins)
    actual_final = torch.empty_like(expected_final)
    tree_verify_coins(
        compact_slots, seeds, offsets, big_depths, actual_coins, actual_final
    )
    assert torch.equal(actual_coins, expected_coins)
    assert torch.equal(actual_final, expected_final)
    del big_depths

    # 3) coins_row_stride > int32 offset
    big_coins = torch.empty_strided(
        (bs, num_nodes), (stride, 1), dtype=torch.float32, device="npu"
    )
    actual_final = torch.empty_like(expected_final)
    tree_verify_coins(
        compact_slots, seeds, offsets, compact_depths, big_coins, actual_final
    )
    assert torch.equal(big_coins, expected_coins)
    assert torch.equal(actual_final, expected_final)
    del big_coins
