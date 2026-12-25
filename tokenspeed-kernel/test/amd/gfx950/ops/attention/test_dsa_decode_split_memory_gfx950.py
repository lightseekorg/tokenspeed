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

"""Check gfx950 DSA split scratch across graph release and recapture."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("gfx950 DSA split scratch", allow_module_level=True)


def _check_split_scratch_release():
    from tokenspeed_kernel.ops.attention.dsa import (
        dsa_decode,
        dsa_decode_projected_value,
    )
    from tokenspeed_kernel.ops.attention.mla import mla_project_value

    heads, topk, max_rows = 8, 2051, 64
    inputs_pool = torch.cuda.MemPool()
    generator = torch.Generator(device="cuda").manual_seed(65)
    with torch.cuda.use_mem_pool(inputs_pool):
        q = torch.randn(
            (max_rows, heads, 576),
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        kv = torch.randn(
            (4096, 576), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        weight = torch.randn(
            (heads, 256, 512), device="cuda", dtype=torch.bfloat16, generator=generator
        ).transpose(1, 2)
        slots = (
            torch.arange(topk, device="cuda", dtype=torch.int32)
            .expand(max_rows, -1)
            .contiguous()
        )
        lengths = torch.full((max_rows,), 33, device="cuda", dtype=torch.int32)
        latent = torch.empty(
            (max_rows, heads, 512), device="cuda", dtype=torch.bfloat16
        )
        lse = torch.empty((max_rows, heads), device="cuda", dtype=torch.float32)
        separate = torch.empty(
            (max_rows, heads * 256), device="cuda", dtype=torch.bfloat16
        )
        fused = torch.empty_like(separate)

    def run(rows):
        inputs = dict(
            q=q[:rows],
            kv_cache=kv,
            topk_slots=slots[:rows],
            topk_lens=lengths[:rows],
            max_seqlen_k=4096,
            qk_nope_head_dim=192,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            softmax_scale=256**-0.5,
            page_size=64,
            slot_order="selection",
        )
        dsa_decode(**inputs, sparse_kv_cache=None, out=latent[:rows])
        mla_project_value(latent[:rows], weight, gate=None, out=separate[:rows])
        history, history_lse = dsa_decode(
            **inputs, sparse_kv_cache=None, q_len_per_req=4, return_lse=True
        )
        latent[:rows].copy_(history)
        lse[:rows].copy_(history_lse)
        dsa_decode_projected_value(
            **inputs, value_weight=weight, gate=None, out=fused[:rows]
        )

    def result(rows):
        return tuple(tensor[:rows].cpu() for tensor in (latent, lse, separate, fused))

    pointers = tuple(
        tensor.data_ptr() for tensor in (q, kv, weight, latent, lse, separate, fused)
    )
    saved_inputs = (q.cpu(), kv.cpu(), weight.cpu())
    stream = torch.cuda.Stream()
    expected = {}
    for rows in (16, 64, 16):
        # ROCm uses a private pool for persistent inputs in place of the
        # memory saver's weights region. Graph scratch is discardable.
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            run(rows)
            reference = expected.setdefault(rows, result(rows))
            with torch.cuda.graph(graph, stream=stream):
                run(rows)
        torch.cuda.current_stream().wait_stream(stream)
        graph.replay()
        actual = result(rows)
        assert all(torch.equal(a, b) for a, b in zip(actual, reference, strict=True))
        torch.cuda.synchronize()
        graph.reset()
        # Match the runtime's release of eager BLAS workspaces after graphs
        # drop their references.
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        ordinary_segments = [
            segment
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        ]
        assert not ordinary_segments, ordinary_segments
        assert pointers == tuple(
            tensor.data_ptr()
            for tensor in (q, kv, weight, latent, lse, separate, fused)
        )
        assert all(
            torch.equal(tensor.cpu(), saved)
            for tensor, saved in zip((q, kv, weight), saved_inputs, strict=True)
        )
        run(rows)
        assert all(
            torch.equal(a, b) for a, b in zip(result(rows), reference, strict=True)
        )


def test_dsa_decode_split_scratch_releases_default_pool():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, '.'); "
            "from amd.gfx950.ops.attention.test_dsa_decode_split_memory_gfx950 "
            "import _check_split_scratch_release; _check_split_scratch_release()",
        ],
        cwd=Path(__file__).resolve().parents[4],
        check=True,
        timeout=600,
    )
