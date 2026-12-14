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

"""Six-token FP32 KDA verification across checkpoint layouts and decode rounds."""

import pytest
import torch
from kda_fused_verify_helpers import (
    make_output_norm,
    ready_records,
    run_fused,
    run_verify,
)
from kda_retained_reference import publish, retained_slot_state
from test_kda_cute_dsl_fused_verify_window import (
    _assert_matches,
    _assert_same_bytes,
    _inputs,
    _packed_records,
    _split,
    _takes_tensor_cores,
)
from utils import assert_no_cute_compile

WINDOW, CAPACITY = 6, 18


def _case(batch):
    x = _inputs(batch, WINDOW, seed=600 + batch)
    pages = x["state_pool"].shape[0]
    indices = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
    indices[:5] = indices.new_tensor([pages - 1, 0, -1, pages, 1])
    x["state_indices"] = indices
    return x


def _pitched(pool, *, pad, offset):
    """Keep each value-major tile dense, with gaps between heads and pages."""
    pages, heads, values, keys = pool.shape
    head_stride = values * keys + pad
    page_stride = heads * head_stride + pad
    storage = pool.new_full((pages * page_stride + offset,), -7.0)
    view = storage.as_strided(pool.shape, (page_stride, head_stride, keys, 1), offset)
    return view.copy_(pool), storage


@pytest.mark.parametrize(
    ("pad", "offset"), [(0, 0), (0, 1), (1, 0)], ids=["dense", "base", "strides"]
)
def test_fp32_window_matches_dense_split_at_page_boundaries(pad, offset):
    """A misaligned base or outer stride must still give valid verify results."""
    x = _case(24)
    prefix = CAPACITY - WINDOW
    expected = _split(x, CAPACITY, history_length=prefix)
    x["state_pool"], storage = _pitched(x["state_pool"], pad=pad, offset=offset)
    before, conv = storage.clone(), x["conv_states"].clone()
    actual = run_fused(x, CAPACITY, history_length=prefix)
    tensor_cores = not (pad or offset) and _takes_tensor_cores(x, CAPACITY)
    _assert_matches(x, expected, actual, CAPACITY, tensor_cores)
    assert not actual[0][0, WINDOW : 4 * WINDOW].any()
    _assert_same_bytes(storage, before)
    _assert_same_bytes(x["conv_states"], conv)


def test_fp32_window_replays_published_prefixes_on_pitched_pages():
    # Same whole-head grid bucket, different batch, page count and pitches.
    # Four FP32 elements give 16-byte alignment, even at odd multiples of four.
    warm = _case(48)
    warm["state_pool"], _ = _pitched(warm["state_pool"], pad=4, offset=4)
    warm_records, _ = _packed_records(warm, CAPACITY, 0)
    run_verify(warm, warm_records, make_output_norm(warm, torch.bfloat16))

    x = _case(49)
    pool, storage = _pitched(x["state_pool"], pad=12, offset=4)
    pitched = dict(x, state_pool=pool)
    before, conv = storage.clone(), x["conv_states"].clone()
    norm = make_output_norm(x, torch.bfloat16)
    records, buffers = _packed_records(x, CAPACITY, WINDOW)
    reference, expected = _packed_records(x, CAPACITY, WINDOW)
    state = retained_slot_state(records.history)
    target = retained_slot_state(reference.history)
    state[::2, 0] = 0
    target.copy_(state)
    graph = torch.cuda.CUDAGraph()
    with assert_no_cute_compile(), torch.cuda.graph(graph):
        out = run_verify(pitched, records, norm, prepare=False)

    def check_replay():
        # Prepare and publish outside the graph, just as in decode.
        ready_records(pitched, records)
        graph.replay()
        _assert_same_bytes(state, target)
        eager = run_verify(x, reference, norm)
        _assert_same_bytes(out, eager)
        for got, want in zip(buffers, expected, strict=True):
            _assert_same_bytes(got, want)
        _assert_same_bytes(storage, before)
        _assert_same_bytes(x["conv_states"], conv)

    check_replay()
    pages = x["state_indices"]
    take = torch.arange(pages.numel(), device="cuda", dtype=torch.int32) % WINDOW + 1
    publish(
        records.history,
        pool,
        pages,
        records.query_start_loc,
        take,
        width=WINDOW,
        qkv_ring=records.qkv_ring,
        conv=x["conv_states"],
    )
    live = ((pages > 0) & (pages < pool.shape[0])).nonzero().flatten()
    target[live, 0] += take[live]
    target[live, 1] = (3 + take[live]) % (WINDOW + 3) + 1
    _assert_same_bytes(state, target)

    # Refresh in place: a new request order, wrapped heads and prefixes up to C - W.
    x["mixed_qkv"].neg_()
    pages.copy_(pages.roll(1))
    for history in (records.history, reference.history):
        history.record_slots.copy_(history.record_slots.roll(1))
    check_replay()
