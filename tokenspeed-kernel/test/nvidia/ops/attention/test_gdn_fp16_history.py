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


import pytest
import torch
from tokenspeed_kernel.ops.attention.gdn._triton.fp16_history import (
    prepare_fp16_history,
    publish_fp16_history,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("fresh", [0, 1, 2])
def test_prepare_seeds_only_fresh_slots_from_grouped_pages(fresh):
    dev = torch.device("cuda")
    # Keep a gap between public pages and between rows of the group table.
    pool = torch.randn((2, 4, 4, 128, 128), dtype=torch.bfloat16, device=dev)
    public = pool[:, :, :3]
    reads = torch.tensor(
        [[2, 3, 1, 2, 3], [1, 2, 0, 1, 2]], dtype=torch.int32, device=dev
    )[:, :4]
    private = torch.full((2, 6, 3, 128, 128), -7, dtype=torch.float16, device=dev)
    expected = private.clone()
    # Rows 0 and 2 can be fresh. Row 1 is retained and row 3 is padding.
    slots = torch.tensor([3, 1, 4, 2], device=dev)
    slot_state = torch.ones((6, 2), dtype=torch.int32, device=dev)
    if fresh >= 1:
        slot_state[3].zero_()
        expected[0, 3] = public[0, 1]
        expected[1, 3] = public[1, 2]
    if fresh == 2:
        slot_state[4].zero_()
        expected[0, 4].zero_()
        expected[1, 4] = public[1, 1]
    slot_state[2].zero_()
    fi_slots, lengths, starts, heads = slot_state.new_empty((4, 4))
    prepare_fp16_history(
        slots,
        slot_state,
        bases=slot_state.new_zeros(6),
        fi_slots=fi_slots,
        lengths=lengths,
        starts=starts,
        heads=heads,
        selected=slot_state.new_empty(5),
        reads=reads,
        writes=torch.ones_like(reads),
        addresses=torch.tensor(
            [x.data_ptr() for x in public], dtype=torch.uint64, device=dev
        ),
        strides=torch.tensor([x.stride(0) for x in public], device=dev),
        groups=torch.tensor([1, 0], device=dev),
        private=private,
        live=3,
    )
    assert torch.equal(private, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_publish_wrapped_and_empty_slots_preserves_public_guards():
    dev = torch.device("cuda")
    state = torch.full((2, 4, 2, 128, 128), 0.5, device=dev, dtype=torch.float16)
    keys = torch.zeros((2, 4, 1, 32, 128), device=dev, dtype=torch.bfloat16)
    updates = torch.zeros((2, 4, 2, 32, 128), device=dev, dtype=torch.float16)
    gates = torch.zeros((2, 4, 2, 32), device=dev, dtype=torch.float32)
    keys[:, 1, :, 31] = 1.0
    keys[:, 1, :, 0] = 0.5
    updates[:, 1, :, 31] = 0.25
    updates[:, 1, :, 0] = 0.125
    updates[1, 1, :, 0] = 0.25
    # The public pool has a gap between pages; each layer uses a different group.
    backing = torch.full((2, 4, 3, 128, 128), -2, dtype=torch.bfloat16, device=dev)
    public = backing[:, :, :2]
    expected = backing.clone()
    expected[0, 2, :2] = 0.8125
    expected[1, 1, :2] = 0.875
    expected[0, 1, :2] = 0.5
    expected[1, 2, :2] = 0.5
    publish_fp16_history(
        state,
        keys,
        updates,
        gates,
        lengths=torch.tensor([0, 2, 0, 0], dtype=torch.int32, device=dev),
        bases=torch.tensor([0, 31, 0, 0], dtype=torch.int32, device=dev),
        slots=torch.tensor([1, 2, -1, 3], device=dev),
        pages=torch.tensor([[1, 2, 3, 0], [2, 1, 3, 0]], dtype=torch.int32, device=dev),
        state_addresses=torch.tensor(
            [x.data_ptr() for x in public], dtype=torch.uint64, device=dev
        ),
        state_row_strides=torch.tensor([x.stride(0) for x in public], device=dev),
        group_indices=torch.tensor([1, 0], device=dev),
    )
    assert torch.equal(backing, expected)
    assert torch.all(state == 0.5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_direct_verify_matches_packed_with_padding_and_fold():
    if torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("requires SM107")
    from flashinfer.gdn_kernels.gdn_replay_mtp_umma_rubin import (
        gated_delta_rule_mtp_ucache_flush_umma_rubin,
    )
    from tokenspeed_kernel.thirdparty.flashinfer.gdn_fp16_history import (
        verify_fp16_history,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(741)
    batch, t, h, hv, dim = 4, 4, 2, 6, 128

    def random(shape, dtype):
        return (torch.randn(shape, device=dev, generator=gen) * 0.05).to(dtype)

    data = random((batch, t, (2 * h + hv) * dim), torch.bfloat16)
    q, k, v = [
        part.unflatten(-1, (-1, dim))
        for part in data.split((h * dim, h * dim, hv * dim), dim=-1)
    ]
    ba = random((batch, t, 128 + 2 * hv), torch.bfloat16)
    b, a = ba[..., 128:].split(hv, dim=-1)
    pages = torch.tensor([0, 2, -1, 1], device=dev, dtype=torch.int32)
    lengths = torch.tensor([0, 3, 0, 14], device=dev, dtype=torch.int32)
    bases = torch.tensor([0, 31, 0, 24], device=dev, dtype=torch.int32)
    al = random((hv,), torch.float32)
    dt = random((hv,), torch.float32)
    state = random((3, hv, dim, dim), torch.float16)
    keys = random((3, h, 32, dim), torch.bfloat16)
    updates = random((3, hv, 32, dim), torch.float16)
    gates = torch.zeros((3, hv, 32), device=dev)
    expected = [x.clone() for x in (state, keys, updates, gates)]
    out = torch.full((batch, t, hv, dim), -9.0, device=dev, dtype=torch.bfloat16)
    reference = out.clone()
    gated_delta_rule_mtp_ucache_flush_umma_rubin(
        al,
        a,
        dt,
        q=q,
        k=k,
        v=v,
        b=b,
        initial_state_source=expected[0],
        initial_state_indices=pages,
        k_cache=expected[1],
        u_cache=expected[2],
        g_cache=expected[3],
        hist_len=lengths,
        cache_base=bases,
        output=reference,
        scale=dim**-0.5,
        flush_min=13,
        use_qk_l2norm_in_kernel=True,
        restart_hist_on_flush=False,
        persistent=False,
    )
    result = verify_fp16_history(
        q,
        k,
        v,
        a=a,
        b=b,
        A_log=al,
        dt_bias=dt,
        state=state,
        pages=pages,
        keys=keys,
        updates=updates,
        gates=gates,
        lengths=lengths,
        bases=bases,
        output=out,
        scale=dim**-0.5,
        flush_min=13,
    )
    assert result.data_ptr() == out.data_ptr()
    assert torch.all(out[2] == -9)
    for actual, wanted in zip(
        (out, state, keys, updates, gates), (reference, *expected), strict=True
    ):
        assert torch.equal(actual, wanted)
