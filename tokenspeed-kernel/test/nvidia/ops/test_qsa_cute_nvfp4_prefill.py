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


def _inputs(rows, pages):
    # One empty request between a short request and a chunk at a long prefix.
    q = torch.randn((rows, 16, 256), dtype=torch.bfloat16, device="cuda")
    pos = torch.arange(rows, device="cuda")
    pos[65:] += 32768 - 65
    owner = (pos >= 32768).int() * 2
    offsets = (0, 65, 65, rows)
    table = torch.randint(1, pages, (3, 520), dtype=torch.int32, device="cuda")
    table[0, 0] = 0
    # Two logical pages alias the same physical page. The multiplicity matters.
    table[2, 512:516] = torch.tensor([7, 0, 7, 3], device="cuda")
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
        page_size=64,
        block_size=4,
        workspace=QSAWorkspace(),
        seq_lens=torch.tensor(
            [65, 0, 32768 + rows - 65], device="cuda", dtype=torch.int32
        ),
        cu_query_lens=torch.tensor(offsets, device="cuda", dtype=torch.int32),
        num_target_extends=3,
    )
    slots = qwen4_exp_qsa_selected_slots(
        blocks,
        complete,
        pos,
        owner,
        table,
        64,
        4,
        2048,
        enable_pdl=False,
    )
    # Exercise all nibble pairs. Different scales in every 16-channel group.
    cache = torch.randint(
        256, (2, pages * 64, 2, 144), device="cuda", dtype=torch.uint8
    )
    cache[..., 128:].random_(32, 49)
    cache[:, :64, :, 128:] = 127
    return q, *cache.unbind(), slots, metadata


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


def _selected(q, k, v, slots, metadata):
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
        scale=0.0625,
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
    assert _selected(*inputs) == "cute_dsl_nvfp4_qsa_sparse_prefill"
    for other in (
        replace(metadata, num_target_extends=None),
        replace(metadata, num_target_extends=2),
        replace(metadata, cu_query_lens=None),
    ):
        assert _selected(q, k, v, slots, other) == "triton_qsa_sparse_attention"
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
    assert _selected(q, k, v, wide, metadata) == "cute_dsl_nvfp4_qsa_sparse_prefill"
    expected = _attention(q, k, v, slots, metadata)
    _check(q, k, v, slots, expected)
    with assert_no_cute_compile():
        actual = _attention(q, k, v, wide, metadata)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    # A forced kernel bypasses the automatic size policy, never the mask contract.
    small = _inputs(127, 32)
    assert _selected(*small) == "triton_qsa_sparse_attention"
    with kernel_override(
        "attention", "qsa_sparse_attention", "cute_dsl_nvfp4_qsa_sparse_prefill"
    ):
        _check(*small[:4], _attention(*small))
        with pytest.raises(ValueError, match="target prefill metadata"):
            _attention(*small[:4], replace(small[-1], num_target_extends=None))


def test_inline_nvfp4_union_large_offset():
    # Touch just the final page beyond 2 GiB, including the last scale byte.
    page = 2**31 // (64 * 2 * 144) + 1
    q, _, _, slots, metadata = _inputs(256, 16)
    k, v = torch.empty((2, (page + 1) * 64, 2, 144), dtype=torch.uint8, device="cuda")
    k[-64:].zero_()
    v[-64:, :, :128] = 0x21
    v[-64:, :, 128:] = 0x38
    metadata.block_table.fill_(page)
    slots = qwen4_exp_qsa_selected_slots(
        metadata.selected_blocks,
        ((metadata.query_positions + 1) // 4).int(),
        metadata.query_positions,
        metadata.token_to_request,
        metadata.block_table,
        64,
        4,
        2048,
        enable_pdl=False,
    )
    out = _attention(q, k, v, slots, metadata)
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

    memory_saver = pytest.importorskip("torch_memory_saver")
    with memory_saver.configure_subprocess():
        subprocess.run(
            [
                sys.executable,
                "-c",
                f"import runpy; runpy.run_path({__file__!r})['_check_release']()",
            ],
            check=True,
            timeout=180,
        )
