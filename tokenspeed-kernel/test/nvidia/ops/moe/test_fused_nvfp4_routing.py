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


"""Validate the graph-replayable NVFP4 quantizer and expert routing frontend."""

from functools import cache

import pytest
import torch
from utils import assert_no_cute_compile

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 7),
    reason="requires SM107",
)


def _inputs(rows, seed, active_experts):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, 2560, device="cuda", generator=generator).bfloat16()
    # Different block scales, including a zero block and an all-zero token.
    x[:, :16] = 0
    x[:, 16:32] *= 16
    x[0] = 0
    logits = torch.randn(rows, 512, device="cuda", generator=generator).bfloat16()
    logits[:, active_experts:] = -32
    # Tie at the cutoff, with equal winners on both sides of a warp boundary.
    logits[0] = -16
    logits[0, 26:40] = 3
    # At 512 rows this expert occurs in both mask words of every 8-CTA cluster rank.
    logits[:, 15] = 8
    # One lane owns all ten winners and must return them in slot order.
    logits[1].fill_(-16)
    logits[1, 32:42] = torch.arange(10, device=logits.device) + 1
    return x, logits


def _check_routing(logits, ids, weights, routing):
    # A stable descending sort breaks BF16 ties by increasing expert id.
    logits = logits.float().cpu()
    expected_ids = logits.argsort(dim=1, descending=True, stable=True)[:, :10]
    torch.testing.assert_close(ids.long().cpu(), expected_ids, atol=0, rtol=0)
    scores = logits.gather(1, expected_ids).softmax(1).bfloat16()
    torch.testing.assert_close(weights.cpu(), scores, atol=0, rtol=0.0078125)

    counts = expected_ids.flatten().bincount(minlength=512)
    tile = routing.tile_n
    tiles_per_expert = (counts + tile - 1) // tile
    tiles = int(tiles_per_expert.sum())
    padded = tiles * tile
    assert int(routing.num_non_exiting_ctas.item()) == tiles
    assert int(routing.total_num_padded_tokens.item()) == padded
    assert torch.equal(routing.num_tokens_per_expert.cpu(), counts.int())

    expert = routing.cta_idx_xy_to_batch_idx[:tiles].long().cpu()
    assert torch.equal(expert.bincount(minlength=512), tiles_per_expert)
    destination = routing.expanded_idx_to_permuted_idx[: ids.numel()].long().cpu()
    assert ((0 <= destination) & (destination < padded)).all()
    assert destination.unique().numel() == ids.numel()
    assert torch.equal(expert[destination // tile], expected_ids.flatten())

    # Physical row order within an expert may vary. Check both directions of
    # the live maps, as well as each CTA's exclusive row limit and -1 padding.
    token = routing.permuted_idx_to_token_idx[:padded].cpu()
    assert torch.equal(token[destination], torch.arange(len(ids)).repeat_interleave(10))
    occupied = torch.zeros(padded, dtype=torch.bool)
    occupied[destination] = True
    limits = routing.cta_idx_xy_to_mn_limit[:tiles].long().cpu()
    starts = torch.arange(tiles) * tile
    assert ((starts < limits) & (limits <= starts + tile)).all()
    assert torch.equal(occupied, torch.arange(padded) < limits.repeat_interleave(tile))
    assert (token[~occupied] == -1).all()


def _check_quant(x, scale, packed, scales, enable_pdl):
    from flashinfer import fp4_quantize

    expected_packed, expected_scales = fp4_quantize(
        x, scale, is_sf_swizzled_layout=False, enable_pdl=enable_pdl
    )
    assert torch.equal(scales.view(torch.uint8), expected_scales.view(torch.uint8))
    # E2M1 has two encodings for zero. Every other signed nibble must match.
    for shift in (0, 4):
        actual = (packed >> shift) & 15
        expected = (expected_packed.view(torch.uint8) >> shift) & 15
        assert ((actual == expected) | (((actual | expected) & 7) == 0)).all()


def _check_quant_and_routes_on_replay(rows, tile, enable_pdl):
    from tokenspeed_kernel.thirdparty.cute_dsl.fused_nvfp4_routing import (
        fused_nvfp4_routing,
    )
    from tokenspeed_kernel.thirdparty.flashinfer.trtllm_moe import allocate_routing_slot

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x, logits = _inputs(rows, 19, 512)
        scale = torch.tensor([37.0], dtype=torch.float32, device=x.device)
        ids = torch.empty((rows, 10), dtype=torch.int32, device=x.device)
        weights = torch.empty_like(ids, dtype=torch.bfloat16)
        packed = torch.empty((rows, 1280), dtype=torch.uint8, device=x.device)
        scales = torch.empty((rows, 160), dtype=torch.uint8, device=x.device)
        routing = allocate_routing_slot(ids, weights, num_experts=512, tile_n=tile)

        def run(count, slot):
            fused_nvfp4_routing(
                logits[:count],
                x[:count],
                scale,
                packed=packed[:count],
                scales=scales[:count],
                ids=ids[:count],
                weights=weights[:count],
                routing=slot,
                enable_pdl=enable_pdl,
            )

        # Rows vary between decode steps within the same launch geometry.
        smaller = allocate_routing_slot(
            ids[:-1], weights[:-1], num_experts=512, tile_n=tile
        )
        run(rows - 1, smaller)
        with assert_no_cute_compile():
            run(rows, routing)
        _check_routing(logits, ids, weights, routing)
        _check_quant(x, scale, packed, scales, enable_pdl)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run(rows, routing)

        for seed, active_experts, global_scale in [(23, 64, 71.0), (31, 512, 18.0)]:
            new_x, new_logits = _inputs(rows, seed, active_experts)
            x.copy_(new_x)
            logits.copy_(new_logits)
            scale.fill_(global_scale)
            graph.replay()
            _check_routing(logits, ids, weights, routing)
            _check_quant(x, scale, packed, scales, enable_pdl)


@pytest.mark.parametrize(
    "rows,tile,enable_pdl", [(128, 32, False), (320, 64, True), (512, 64, True)]
)
def test_fused_nvfp4_routing_updates_quant_and_routes_on_replay(rows, tile, enable_pdl):
    _check_quant_and_routes_on_replay(rows, tile, enable_pdl)


def test_fused_nvfp4_routing_two_mask_words(monkeypatch):
    from tokenspeed_kernel.thirdparty.cute_dsl import fused_nvfp4_routing as router

    if router._cluster_size(torch.cuda.current_device()) == 8:
        pytest.skip("The native 512-row replay already exercises both mask words")

    # The normal compile cache assumes a fixed cluster size per device. Give
    # this launch its own cache so the forced geometry stays local to the test.
    monkeypatch.setattr(router, "_cluster_size", lambda device: 8)
    monkeypatch.setattr(router, "_compiled", cache(router._compiled.__wrapped__))
    _check_quant_and_routes_on_replay(512, 64, enable_pdl=True)


@pytest.mark.parametrize("rows,tile", [(33, 32), (320, 32), (480, 64)])
def test_dual_domain_routing_replay(rows, tile):
    from tokenspeed_kernel.thirdparty.cute_dsl.fused_nvfp4_routing import (
        fused_nvfp4_dual_domain_routing,
    )
    from tokenspeed_kernel.thirdparty.flashinfer.trtllm_moe import (
        allocate_dual_domain_routing,
    )

    x, logits = _inputs(rows, 19, 512)
    scale = x.new_tensor([37.0], dtype=torch.float32)
    ids = x.new_empty((rows, 10), dtype=torch.int32)
    weights = x.new_empty(ids.shape)
    packed = x.new_empty((rows, 1280), dtype=torch.uint8)
    scales = packed.new_empty((rows, 160))
    storage, slots = allocate_dual_domain_routing(
        ids, weights, num_experts=512, tile_n=tile
    )
    # The body workspace can include slack after its last padded token.
    second_output_row = slots[0].permuted_idx_to_token_idx.numel() + 63

    def run():
        fused_nvfp4_dual_domain_routing(
            logits,
            x,
            scale,
            packed=packed,
            scales=scales,
            ids=ids,
            weights=weights,
            storage=storage,
            second_output_row=second_output_row,
            enable_pdl=True,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for domain in (None, 0, 1):
        new_x, scores = _inputs(rows, 23, 512)
        if domain is not None:
            scores[:, (1 - domain) * 256 : (2 - domain) * 256] = -100
        x.copy_(new_x)
        logits.copy_(scores)
        with assert_no_cute_compile():
            graph.replay()
        cpu_scores = scores.float().cpu()
        expected = cpu_scores.argsort(dim=1, descending=True, stable=True)[:, :10]
        torch.testing.assert_close(ids.cpu(), expected.int(), atol=0, rtol=0)
        expected_weights = cpu_scores.gather(1, expected).softmax(1).bfloat16()
        torch.testing.assert_close(
            weights.cpu(),
            expected_weights,
            atol=0,
            rtol=0.0078125,
        )
        _check_quant(x, scale, packed, scales, True)
        joined = storage.expanded_idx_to_permuted_idx.cpu().long().view(rows, 10)
        for i, slot in enumerate(slots):
            mask = expected // 256 == i
            experts = expected[mask] % 256
            counts = experts.bincount(minlength=256)
            tiles = (counts + tile - 1) // tile
            num_tiles = int(tiles.sum())
            assert torch.equal(slot.num_tokens_per_expert.cpu(), counts.int())
            assert slot.num_non_exiting_ctas.item() == num_tiles
            assert slot.total_num_padded_tokens.item() == num_tiles * tile
            tile_experts = slot.cta_idx_xy_to_batch_idx[:num_tiles].long().cpu()
            assert torch.equal(tile_experts.bincount(minlength=256), tiles)
            dest = joined[mask] - i * second_output_row
            assert dest.unique().numel() == dest.numel()
            assert ((dest >= 0) & (dest < num_tiles * tile)).all()
            assert torch.equal(tile_experts[dest // tile], experts)
            tokens = slot.permuted_idx_to_token_idx[: num_tiles * tile].cpu()
            assert torch.equal(tokens[dest], mask.nonzero()[:, 0].int())
            valid = torch.zeros(num_tiles * tile, dtype=torch.bool)
            valid[dest] = True
            limits = (
                slot.cta_idx_xy_to_mn_limit[:num_tiles].cpu().repeat_interleave(tile)
            )
            assert torch.equal(valid, torch.arange(num_tiles * tile) < limits)
            assert (tokens[~valid] == -1).all()
