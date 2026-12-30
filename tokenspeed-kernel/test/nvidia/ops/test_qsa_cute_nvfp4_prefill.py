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

"""Direct inline NVFP4 QSA and the target-only prefill dispatch boundary."""

from dataclasses import replace

import pytest
import torch
from tokenspeed_kernel.numerics.torch.attention.qsa import torch_qsa_selected_attention
from tokenspeed_kernel.numerics.torch.kvcache import torch_dequantize_fp4_kv
from tokenspeed_kernel.ops.attention.qsa import (
    QSASparseMetadata,
    QSAWorkspace,
    qsa_sparse_attention,
    select_qsa_sparse_attention_kernel,
)
from tokenspeed_kernel.ops.attention.qsa.triton import qwen4_exp_qsa_selected_slots
from tokenspeed_kernel.platform import ArchVersion, current_platform
from tokenspeed_kernel.selection import kernel_override
from tokenspeed_kernel.workspace import capture_session
from utils import assert_no_cute_compile

pytestmark = pytest.mark.skipif(
    not current_platform().is_nvidia
    or current_platform().arch_version != ArchVersion(10, 7),
    reason="Inline NVFP4 byte union uses SM107 tensor cores",
)


def _slots(metadata):
    return qwen4_exp_qsa_selected_slots(
        metadata.selected_blocks,
        ((metadata.query_positions + 1) // metadata.block_size).int(),
        metadata.query_positions,
        metadata.token_to_request,
        metadata.block_table,
        metadata.page_size,
        metadata.block_size,
        metadata.selected_blocks.shape[1] * metadata.block_size,
        enable_pdl=False,
    )


def _inputs(rows, pages):
    # One empty request between a short request and a chunk at a long prefix.
    page_size = 64
    prefix = 32768
    offsets = (0, 65, 65, rows)
    seq_lens = (offsets[1], 0, prefix + rows - offsets[2])
    q = torch.randn((rows, 16, 256), dtype=torch.bfloat16, device="cuda")
    pos = torch.arange(rows, device="cuda")
    pos[offsets[2] :] += prefix - offsets[2]
    owner = (pos >= prefix).int() * 2
    # Keep the alias and hole even when the last chunk spans fewer than four pages.
    first_page = prefix // page_size
    columns = max(first_page + 4, (max(seq_lens) + page_size - 1) // page_size)
    table = torch.randint(1, pages, (3, columns), dtype=torch.int32, device="cuda")
    table[0, 0] = 0
    table[2, first_page : first_page + 4] = torch.tensor([7, 0, 7, 3], device="cuda")
    complete = ((pos + 1) // 4).int()
    blocks = (
        complete[:, None] - 1 - torch.arange(512, device="cuda", dtype=torch.int32)
    ).clamp_min(-1)
    metadata = QSASparseMetadata(
        selected_blocks=blocks,
        block_table=table,
        token_to_request=owner,
        query_positions=pos,
        query_start_loc=offsets,
        page_size=page_size,
        block_size=4,
        workspace=QSAWorkspace(),
        seq_lens=torch.tensor(seq_lens, device="cuda", dtype=torch.int32),
        cu_query_lens=torch.tensor(offsets, device="cuda", dtype=torch.int32),
        num_target_extends=3,
    )
    # Exercise all nibble pairs. Different scales in every 16-channel group.
    cache = torch.randint(
        256, (2, pages * page_size, 2, 144), device="cuda", dtype=torch.uint8
    )
    cache[..., 128:].random_(32, 49)
    cache[:, :page_size, :, 128:] = 127
    return q, *cache.unbind(), _slots(metadata), metadata


def _attention(q, k, v, slots, metadata):
    return qsa_sparse_attention(
        q,
        k,
        v,
        slots,
        scale=0.0625,
        max_seqlen_q=None,
        metadata_capacity_rows=None,
        k_scale=None,
        v_scale=None,
        sparse_metadata=metadata,
        override=None,
        solution=None,
    )


def _selected(q, k, v, slots, metadata, *, scale):
    return select_qsa_sparse_attention_kernel(
        q,
        k,
        v,
        slots,
        max_seqlen_q=None,
        k_scale=None,
        v_scale=None,
        sparse_metadata=metadata,
        override=None,
        solution=None,
        scale=scale,
    ).name


def _check(q, k, v, slots, output):
    probes = (0, 62, 63, 64, 65, 66, 67, 68, 70, 126, 193)
    rows = [r for r in probes if r < len(q) - 1] + [len(q) - 1]
    keys, values = (torch_dequantize_fp4_kv(t[..., :128], t[..., 128:]) for t in (k, v))
    expected = torch_qsa_selected_attention(
        q[rows], keys, values, slots[rows], 0.0625, 1.0, 1.0
    )
    torch.testing.assert_close(output[rows], expected, atol=0.004, rtol=0.01)
    assert torch.isfinite(output).all()
    assert not torch.count_nonzero(output[:64])


def test_inline_nvfp4_union_dispatch_and_replay():
    torch.manual_seed(18)
    inputs = _inputs(323, 32)
    q, k, v, slots, metadata = inputs
    assert _selected(*inputs, scale=0.0625) == "cute_dsl_nvfp4_qsa_sparse_prefill"
    for other in (
        replace(metadata, num_target_extends=None),
        replace(metadata, num_target_extends=2),
        replace(metadata, cu_query_lens=None),
    ):
        assert (
            _selected(q, k, v, slots, other, scale=0.0625)
            == "triton_qsa_sparse_attention"
        )
    _check(q, k, v, slots, _attention(*inputs))
    graph = torch.cuda.CUDAGraph()
    with capture_session(graph), torch.cuda.graph(graph):
        output = _attention(*inputs)
    for _ in range(2):
        fresh = _inputs(len(q), 32)
        for dst, src in zip(inputs[:4], fresh[:4]):
            dst.copy_(src)
        metadata.block_table.copy_(fresh[-1].block_table)
        output.fill_(float("nan"))
        graph.replay()
        _check(q, k, v, slots, output)
    changed = _inputs(271, 41)
    with assert_no_cute_compile():
        result = _attention(*changed)
    _check(*changed[:4], result)


def test_inline_nvfp4_union_slot_width_and_small_prefill():
    q, k, v, slots, metadata = _inputs(128, 32)
    wide = slots.long()
    assert (
        _selected(q, k, v, wide, metadata, scale=0.0625)
        == "cute_dsl_nvfp4_qsa_sparse_prefill"
    )
    expected = _attention(q, k, v, slots, metadata)
    _check(q, k, v, slots, expected)
    with assert_no_cute_compile():
        actual = _attention(q, k, v, wide, metadata)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    # A forced kernel bypasses the automatic size policy, never the mask contract.
    small = _inputs(127, 32)
    assert _selected(*small, scale=0.0625) == "triton_qsa_sparse_attention"
    with kernel_override(
        "attention", "qsa_sparse_attention", "cute_dsl_nvfp4_qsa_sparse_prefill"
    ):
        _check(*small[:4], _attention(*small))
        with pytest.raises(ValueError, match="target prefill metadata"):
            _attention(*small[:4], replace(small[-1], num_target_extends=None))


def test_inline_nvfp4_union_scale_selection():
    inputs = _inputs(128, 16)
    for scale in (0.0, -1.0, float("nan"), float("inf"), -float("inf")):
        assert _selected(*inputs, scale=scale) == "triton_qsa_sparse_attention"
    assert _selected(*inputs, scale=None) == "cute_dsl_nvfp4_qsa_sparse_prefill"


def test_inline_nvfp4_union_online_softmax():
    q, k, v, _, metadata = _inputs(128, 16)
    # The long request sees four complete 128-token tiles and no causal tail.
    first = metadata.query_start_loc[2]
    metadata.block_table.zero_()
    metadata.block_table[2, :8] = torch.arange(1, 9, device="cuda")
    metadata.selected_blocks.fill_(-1)
    metadata.selected_blocks[first:, :128] = torch.arange(128, device="cuda")
    slots = _slots(metadata)

    # With unit E4M3 scales, the first two E2M1 channels yield logits
    # 0, 48, 49, 50. The second tile exceeds 64 in base 2 and each
    # subsequent tile raises the maximum while earlier values still matter.
    q.zero_()
    q[..., 0] = 768
    q[..., 1] = 16
    k.zero_()
    v.zero_()
    k[..., 128:] = 0x38
    v[..., 128:] = 0x38
    for tile, (key, value) in enumerate(
        ((0x00, 0x22), (0x02, 0x44), (0x22, 0xAA), (0x42, 0x22))
    ):
        start = metadata.page_size + tile * 128
        k[start : start + 128, :, 0] = key
        v[start : start + 128, :, :128] = value

    inputs = q, k, v, slots, metadata
    assert _selected(*inputs, scale=0.0625) == "cute_dsl_nvfp4_qsa_sparse_prefill"
    # Equal tile lengths and constant values let us check every output head.
    weights = torch.tensor([0.0, 48.0, 49.0, 50.0]).softmax(0)
    expected = torch.zeros_like(q)
    expected[first:] = (weights @ torch.tensor([1.0, 2.0, -1.0, 1.0])).item()
    for _ in range(4):
        torch.testing.assert_close(_attention(*inputs), expected, atol=0.004, rtol=0)


def test_inline_nvfp4_union_large_offset():
    # Touch just the final page beyond 2 GiB, including the last scale byte.
    page = 2**31 // (64 * 2 * 144) + 1
    q, _, _, _, metadata = _inputs(256, 16)
    k, v = torch.empty((2, (page + 1) * 64, 2, 144), dtype=torch.uint8, device="cuda")
    k[-64:].zero_()
    v[-64:, :, :128] = 0x21
    v[-64:, :, 128:] = 0x38
    metadata.block_table.fill_(page)
    out = _attention(q, k, v, _slots(metadata), metadata)
    assert (out[..., 0::2] == 0.5).all()
    assert (out[..., 1::2] == 1.0).all()


def _check_release():
    import gc

    from torch_memory_saver import TorchMemorySaver

    saver = TorchMemorySaver()
    with saver.region(tag="weights", enable_cpu_backup=True):
        inputs = _inputs(271, 24)
    pointers = [t.data_ptr() for t in inputs[:4]]
    reference = _attention(*inputs).cpu()
    # Grow the temporary union, then drain before both release cycles.
    for rows in (512, 1024):
        _attention(*_inputs(rows, 32))
        gc.collect()
        torch.cuda.synchronize()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        ordinary = sum(
            seg["total_size"]
            for seg in torch.cuda.memory_snapshot()
            if seg["device"] == torch.cuda.current_device()
            and tuple(seg["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, ordinary
        saver.resume(tag="weights")
        assert [t.data_ptr() for t in inputs[:4]] == pointers
        torch.testing.assert_close(_attention(*inputs).cpu(), reference, rtol=0, atol=0)


def test_inline_nvfp4_union_release_resume():
    import subprocess
    import sys
    from pathlib import Path

    memory_saver = pytest.importorskip("torch_memory_saver")
    path = Path(__file__).resolve()
    test_root = path.parents[2]
    paths = [str(test_root), str(test_root.parent / "python")]
    # runpy does not load conftest.py, which puts the local utils first.
    source = (
        "import runpy, sys; "
        f"sys.path[:0] = {paths!r}; "
        f"runpy.run_path({str(path)!r})['_check_release']()"
    )
    with memory_saver.configure_subprocess():
        subprocess.run([sys.executable, "-c", source], check=True, timeout=180)
