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

"""Packed vocabulary candidates across GVR tiles and graph replays."""

import multiprocessing
from dataclasses import replace

import pytest
import torch
from tokenspeed_kernel.numerics.torch.sampling import torch_vocab_shard_topk
from tokenspeed_kernel.ops.sampling import vocab_shard_topk
from tokenspeed_kernel.ops.sampling._cute_dsl.vocab_topk import (
    _encode_vocab_keys,
    _pack_vocab_topk,
    _refine_vocab_cutoff,
)
from tokenspeed_kernel.ops.sampling.triton.vocab_topk import (
    _vocab_shard_topk_kernel,
    _vocab_topk_merge_kernel,
)
from tokenspeed_kernel.ops.tuning import kernel_warmup
from tokenspeed_kernel.platform import ArchVersion, current_platform, pdl_enabled
from tokenspeed_kernel.selection import kernel_override, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from utils import assert_no_cute_compile, assert_no_triton_compile

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="SM 10.0, 10.3 and 10.7 GVR vocabulary selection",
)


@pytest.fixture(params=[False, True], ids=["pdl-off", "pdl-on"], autouse=True)
def pdl_mode(request):
    previous = pdl_enabled()
    pdl_enabled(request.param)
    try:
        yield
    finally:
        torch.cuda.synchronize()
        pdl_enabled(previous)


def _select(logits, scale, out):
    # These tests cover the GVR leaf even below its performance cutoff.
    with kernel_override(
        "sampling", "vocab_shard_topk", "cute_dsl_gvr_vocab_shard_topk"
    ):
        vocab_shard_topk(
            logits,
            out.shape[1] // 2,
            scale,
            202048,
            out,
            max_rows=logits.shape[0],
            softcap=None,
            softcap_form=None,
            vocab_mask=None,
            values_out=None,
            halo_out=None,
        )


def _check(logits, scale, out):
    k = out.shape[1] // 2
    x = logits if scale is None else (logits.float() * scale).to(logits.dtype)
    bits_dtype = torch.int32 if x.dtype == torch.float32 else torch.int16
    sign = 1 << (8 * bits_dtype.itemsize - 1)
    mask = 2 * sign - 1
    bits = x.contiguous().view(bits_dtype).long() & mask
    key = torch.where(bits >= sign, bits ^ mask, bits ^ sign)
    key.masked_fill_(x.isnan(), mask)
    ids = key.argsort(dim=1, descending=True, stable=True)[:, :k]
    values = x.gather(1, ids).float()
    assert torch.equal(out[:, k:], (ids + 202048).float())
    torch.testing.assert_close(out[:, :k], values, atol=0, rtol=0, equal_nan=True)
    assert torch.equal(
        torch.signbit(out[:, :k][values == 0]), torch.signbit(values[values == 0])
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scale", [None, -0.1875])
def test_ties_strides_and_padding(dtype, scale):
    # Odd width, misaligned base, a strided destination, and winners on both tiles.
    width = 50513
    x = torch.zeros((7, width + 7), dtype=dtype, device="cuda")[:, 1 : width + 1]
    x[0, 1::2] = -0.0
    x[1].fill_(-float("inf"))
    x[2, ::2048] = float("nan")
    x[2, 1::2048] = float("inf")
    x[3, ::4093] = 3.0
    x[3, 1::128] = 2.0
    x[4].fill_(float("nan"))
    x[5].normal_()
    # One and two units in the last place above +0 in the original dtype.
    bits_dtype = torch.int32 if dtype == torch.float32 else torch.int16
    x[6, ::4001] = torch.tensor([1], dtype=bits_dtype, device="cuda").view(dtype)
    x[6, 1::7001] = torch.tensor([2], dtype=bits_dtype, device="cuda").view(dtype)
    out = torch.empty((7, 35), dtype=torch.float32, device="cuda")[:, 1:33]
    _select(x, scale, out)
    _check(x, scale, out)


def test_fp32_low_mantissa_bits_break_a_cutoff_tie_across_tiles():
    width = 50513
    bits = 0x3F800000 + torch.arange(width, dtype=torch.int32, device="cuda") % 191
    x = torch.stack((bits.view(torch.float32), -bits.view(torch.float32)))
    x[:, -3:] = float("inf")
    out = torch.empty((2, 32), dtype=torch.float32, device="cuda")
    _select(x, None, out)
    _check(x, None, out)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("columns", [12628, 25256, 50512, 101024])
def test_pair_selection_crosses_the_workload_cutoff(dtype, columns):
    below = ((1 << 20) - 1) // columns
    x = torch.randn(below + 1, columns, dtype=dtype, device="cuda")
    out = torch.empty((below + 1, 32), device="cuda")
    signature = format_signature(logits=dense_tensor_format(dtype))
    for rows, expected in (
        (below, "triton_vocab_shard_topk"),
        (below + 1, "cute_dsl_gvr_vocab_shard_topk"),
        (below, "triton_vocab_shard_topk"),
    ):
        selected = select_kernel(
            "sampling",
            "vocab_shard_topk",
            signature,
            traits={
                "m": rows,
                "n": columns,
                "k": 16,
                "softcap": False,
                "softcap_form": None,
                "vocab_mask": False,
                "values_out": False,
                "halo_out": False,
            },
        )
        assert selected.name == expected
        vocab_shard_topk(
            x[:rows],
            16,
            1.0,
            202048,
            out[:rows],
            max_rows=x.shape[0],
            softcap=None,
            softcap_form=None,
            vocab_mask=None,
            values_out=None,
            halo_out=None,
        )
        _check(x[:rows], 1.0, out[:rows])


def test_arch_and_k_selection():
    for arch, name, sms, gvr_enabled in (
        (ArchVersion(9, 0), "H100", 132, False),
        (ArchVersion(10, 0), "B200", 148, True),
        (ArchVersion(10, 3), "GB300", 148, True),
        (ArchVersion(10, 7), "Rubin", 148, True),
    ):
        platform = replace(
            current_platform(),
            arch_version=arch,
            device_name=name,
            sm_count=sms,
        )
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for rows in (7, 112):
                selected = select_kernel(
                    "sampling",
                    "vocab_shard_topk",
                    format_signature(logits=dense_tensor_format(dtype)),
                    platform=platform,
                    traits={
                        "m": rows,
                        "n": 25256,
                        "k": 16,
                        "softcap": False,
                        "softcap_form": None,
                        "vocab_mask": False,
                        "values_out": False,
                        "halo_out": False,
                    },
                )
                expected = (
                    "cute_dsl_gvr_vocab_shard_topk"
                    if gvr_enabled and rows * 25256 >= (1 << 20)
                    else "triton_vocab_shard_topk"
                )
                assert selected.name == expected
    for k, expected in (
        (8, "triton_vocab_shard_topk"),
        (9, "cute_dsl_gvr_vocab_shard_topk"),
        (2048, "cute_dsl_gvr_vocab_shard_topk"),
        (4096, "triton_vocab_shard_topk"),
    ):
        selected = select_kernel(
            "sampling",
            "vocab_shard_topk",
            format_signature(logits=dense_tensor_format(torch.bfloat16)),
            traits={
                "m": 64,
                "n": 25256,
                "k": k,
                "softcap": False,
                "softcap_form": None,
                "vocab_mask": False,
                "values_out": False,
                "halo_out": False,
            },
        )
        assert selected.name == expected


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "feature",
    [
        "plain",
        "mask",
        "softcap",
        "logprobs",
        "top1",
        "top3",
        "top8",
        "top9",
        "top64",
        "top128",
    ],
)
def test_common_entry_selects_by_requested_features(dtype, feature):
    rows, columns = 48, 25256
    x = torch.randn(rows, columns, dtype=dtype, device="cuda")
    x[:, :32] = 1000
    k = {"top1": 1, "top3": 3, "top8": 8, "top9": 9, "top64": 64, "top128": 128}.get(
        feature, 16
    )
    out = torch.empty((rows, 2 * k), device="cuda")
    expected = torch.empty_like(out)
    options = dict(
        softcap=None, softcap_form=None, vocab_mask=None, values_out=None, halo_out=None
    )
    if feature == "mask":
        mask = torch.full(
            (rows, (columns + 31) // 32), -1, dtype=torch.int32, device="cuda"
        )
        mask[:, 0] = 0
        options["vocab_mask"] = mask
    elif feature == "softcap":
        options.update(softcap=2.0, softcap_form="sigmoid")
    elif feature == "logprobs":
        options.update(
            values_out=torch.empty_like(x),
            halo_out=torch.empty((rows, 8), device="cuda"),
        )
    traits = {"m": rows, "n": columns, "k": k}
    traits.update(
        {
            name: value if name == "softcap_form" else value is not None
            for name, value in options.items()
        }
    )
    selected = select_kernel(
        "sampling",
        "vocab_shard_topk",
        format_signature(logits=dense_tensor_format(dtype)),
        traits=traits,
    )
    assert selected.name == (
        "cute_dsl_gvr_vocab_shard_topk"
        if feature in ("plain", "top9", "top64", "top128")
        else "triton_vocab_shard_topk"
    )
    vocab_shard_topk(x, k, 0.125, 0, out, max_rows=rows, **options)
    actual_values = (
        None if options["values_out"] is None else options["values_out"].clone()
    )
    actual_halo = None if options["halo_out"] is None else options["halo_out"].clone()
    torch_vocab_shard_topk(x, k, 0.125, 0, expected, **options)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    if actual_values is not None:
        torch.testing.assert_close(actual_values, options["values_out"], rtol=0, atol=0)
        torch.testing.assert_close(actual_halo, options["halo_out"], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_pair_graphs_keep_both_dispatch_paths_and_replay_new_scores(dtype):
    x = torch.randn(112, 25256, dtype=dtype, device="cuda")
    out = torch.empty((112, 32), device="cuda")
    with kernel_warmup(enabled=True):
        vocab_shard_topk(
            x[:7],
            16,
            None,
            202048,
            out[:7],
            max_rows=112,
            softcap=None,
            softcap_form=None,
            vocab_mask=None,
            values_out=None,
            halo_out=None,
        )
    graphs = {}
    with assert_no_cute_compile(), assert_no_triton_compile(
        _vocab_shard_topk_kernel,
        _vocab_topk_merge_kernel,
        _encode_vocab_keys,
        _refine_vocab_cutoff,
        _pack_vocab_topk,
    ):
        for rows in (7, 112, 14, 56):
            vocab_shard_topk(
                x[:rows],
                16,
                None,
                202048,
                out[:rows],
                max_rows=x.shape[0],
                softcap=None,
                softcap_form=None,
                vocab_mask=None,
                values_out=None,
                halo_out=None,
            )
            _check(x[:rows], None, out[:rows])
        for rows in (7, 112):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                vocab_shard_topk(
                    x[:rows],
                    16,
                    None,
                    202048,
                    out[:rows],
                    max_rows=x.shape[0],
                    softcap=None,
                    softcap_form=None,
                    vocab_mask=None,
                    values_out=None,
                    halo_out=None,
                )
            graphs[rows] = graph
        pdl_enabled(not pdl_enabled())
        x.zero_()
        x[:, -9:] = 5
        for rows, graph in graphs.items():
            out.fill_(float("nan"))
            graph.replay()
            _check(x[:rows], None, out[:rows])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_warmup_covers_row_tiers_and_graph_replays_new_scores(dtype):
    width = 202048 // 4
    x = torch.randn(320, width, dtype=dtype, device="cuda")
    out = torch.empty((320, 32), device="cuda")
    _select(x[:1], None, out[:1])
    with assert_no_cute_compile(), assert_no_triton_compile(
        _encode_vocab_keys, _refine_vocab_cutoff, _pack_vocab_topk
    ):
        for rows in (7, 56, 96, 320):
            _select(x[:rows], None, out[:rows])
            _check(x[:rows], None, out[:rows])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _select(x, None, out)
        pdl_enabled(not pdl_enabled())
        x.zero_()
        x[:, -9:] = 5
        graph.replay()
        _check(x, None, out)


def _check_startup_warmup(dtype, pdl, k):
    pdl_enabled(pdl)
    x = torch.randn(24, 50512, dtype=dtype, device="cuda")
    out = torch.empty((24, 2 * k), device="cuda")
    # TP4 with three proposals per request: startup sees B1 and B4, then B8
    # crosses into GVR. No earlier test in this fresh process warms its plans.
    vocab_shard_topk(
        x[:3],
        k,
        1.0,
        202048,
        out[:3],
        max_rows=24,
        softcap=None,
        softcap_form=None,
        vocab_mask=None,
        values_out=None,
        halo_out=None,
    )
    with kernel_warmup(enabled=True):
        vocab_shard_topk(
            x[:12],
            k,
            1.0,
            202048,
            out[:12],
            max_rows=24,
            softcap=None,
            softcap_form=None,
            vocab_mask=None,
            values_out=None,
            halo_out=None,
        )
    with assert_no_cute_compile(), assert_no_triton_compile(
        _vocab_shard_topk_kernel,
        _vocab_topk_merge_kernel,
        _encode_vocab_keys,
        _refine_vocab_cutoff,
        _pack_vocab_topk,
    ):
        for rows in (24, 3, 12):
            vocab_shard_topk(
                x[:rows],
                k,
                1.0,
                202048,
                out[:rows],
                max_rows=24,
                softcap=None,
                softcap_form=None,
                vocab_mask=None,
                values_out=None,
                halo_out=None,
            )
            _check(x[:rows], 1.0, out[:rows])
    torch.cuda.synchronize()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("k", [10, 128])
def test_small_startup_warms_larger_serving_dispatch(dtype, k):
    process = multiprocessing.get_context("spawn").Process(
        target=_check_startup_warmup, args=(dtype, pdl_enabled(), k)
    )
    process.start()
    try:
        process.join(timeout=300)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join()
        process.close()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_row_offsets_beyond_int32(dtype):
    stride = (1 << 30) + 64
    x = torch.empty_strided((3, 50513), (stride, 1), dtype=dtype, device="cuda")
    out = torch.empty_strided((3, 32), (stride, 1), device="cuda")
    # Each factor fits int32, but the last row offset exceeds 2**31. Only
    # three short rows are touched. Low mantissa ties force FP32 cutoff
    # refinement to read the far-end logits.
    bits = 0x3F800000 + torch.arange(x.shape[1], dtype=torch.int32, device="cuda") % 191
    x[0].copy_(bits.view(torch.float32))
    x[1].copy_(-bits.view(torch.float32))
    x[2].copy_(-bits.view(torch.float32))
    _select(x, None, out)
    _check(x, None, out)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "columns,k",
    [
        (1, 1),
        (3, 2),
        (7, 7),
        (129, 127),
        (50513, 1),
        (50513, 3),
        (50513, 10),
        (50513, 17),
        (50513, 32),
        (50513, 64),
        (50513, 128),
        (50513, 256),
        (50513, 512),
        (50513, 1024),
        (50513, 2048),
    ],
)
def test_general_k_keeps_exact_scores_and_ids(dtype, columns, k):
    x = torch.randn(3, columns, dtype=dtype, device="cuda")
    x[0].zero_()
    x[1, ::3] = float("inf")
    out = torch.empty((3, 2 * k), device="cuda")
    _select(x, 0.125, out)
    _check(x, 0.125, out)


@pytest.mark.parametrize("k", [1, 3, 10, 17, 64, 128, 256, 512, 1024, 2048])
def test_general_k_refines_fp32_cutoff_across_tiles(k):
    columns = 50513
    bits = 0x3F800000 + torch.arange(columns, dtype=torch.int32, device="cuda") % 191
    x = torch.stack((bits.view(torch.float32), -bits.view(torch.float32)))
    out = torch.empty((2, 2 * k), device="cuda")
    _select(x, None, out)
    _check(x, None, out)
