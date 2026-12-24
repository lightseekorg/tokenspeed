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


from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from tokenspeed_kernel.ops.attention._signature import attention_format_signature
from tokenspeed_kernel.ops.attention.gdn import GdnRetainedReplay, gdn_decode_mtp
from tokenspeed_kernel.platform import ArchVersion, current_platform
from tokenspeed_kernel.selection import select_kernel
from utils import assert_warmup_covers, recorded_triton_launches

_NAME = "gluon_gdn_decode_mtp_retained_gfx1151"
_PORTABLE = "triton_gdn_decode_mtp_retained"
_gpu = pytest.mark.skipif(
    not current_platform().is_amd
    or current_platform().arch_version != ArchVersion(11, 5),
    reason="requires RDNA 3.5",
)


@pytest.mark.skipif(not current_platform().is_amd, reason="AMD kernel selection")
def test_retained_selection(mi350_platform):
    def choose(arch, *, dtype=torch.bfloat16, solution=None, **changes):
        x = torch.empty(0, device="meta", dtype=dtype)
        traits = {
            "state_dtype": torch.float32,
            "verify_tokens": 2,
            "head_dim": 128,
            "value_head_dim": 128,
            "dense_chain_rows": True,
            "aligned_qk": True,
            "supported_gate_params": True,
        }
        return select_kernel(
            "attention",
            "gdn_decode_mtp_retained",
            attention_format_signature(q=x, k=x, v=x),
            platform=replace(
                mi350_platform, arch_version=arch, sm_features=frozenset()
            ),
            traits=traits | changes,
            solution=solution,
        ).name

    halo = ArchVersion(11, 5)
    assert choose(halo) == _NAME
    assert choose(halo, solution="triton") == _PORTABLE
    for arch in (ArchVersion(9, 5), ArchVersion(12, 0), ArchVersion(12, 5)):
        assert choose(arch) != _NAME
        assert choose(arch, solution="triton") == _PORTABLE
    for change in (
        {"dtype": torch.float16},
        {"state_dtype": torch.bfloat16},
        {"head_dim": 64},
        {"value_head_dim": 64},
        {"verify_tokens": 5},
        {"dense_chain_rows": False},
        {"aligned_qk": False},
        {"supported_gate_params": False},
    ):
        assert choose(halo, **change) == _PORTABLE


def _inputs(batch, tokens, *, capacity=64, pad=0, heads=(2, 6)):
    gen = torch.Generator(device="cuda").manual_seed(791)
    h, hv = heads

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=gen)

    q, k, v = (
        rand(batch, tokens, n + pad, 128).bfloat16()[:, :, :n] for n in (h, h, hv)
    )
    a, b = rand(batch, tokens, hv * 2).bfloat16().chunk(2, dim=-1)
    state = rand(batch, hv + pad, 128, 128)[:, :hv]
    indices = torch.arange(batch, device="cuda", dtype=torch.int32)
    records = rand(batch + 2, capacity, h * 128 + hv * 129)
    records[:, :, -hv:] = -records[:, :, -hv:].abs() * 0.02
    replay = GdnRetainedReplay(
        records,
        indices.long() + 1,
        indices + batch,
        torch.zeros(2, batch, device="cuda", dtype=torch.int32),
    )
    return {
        "q": q,
        "k": k,
        "v": v,
        "a": a,
        "b": b,
        "A_log": rand(hv) - 2,
        "dt_bias": rand(hv),
        "initial_state": state,
        "initial_state_indices": indices,
        "num_householder": 1,
        "decay_lower_bound": None,
        "tree_ancestors": None,
        "pending_replay": replay,
    }


@_gpu
@pytest.mark.parametrize("tokens,norm", [(1, False), (2, True), (3, False), (4, True)])
def test_retained_replay(tokens, norm):
    data = _inputs(8, tokens, pad=1)
    data.update(use_qk_l2norm=norm, scale=0.2)
    state = data["initial_state"].clone()
    replay = data["pending_replay"]
    control = replace(replay, records=replay.records.clone())
    # The reference uses a contiguous page map. Exercise a strided view of it.
    pages = data["initial_state_indices"]
    data["initial_state_indices"] = torch.stack([pages, pages], dim=1)[:, 0]
    ref = {**data, "pending_replay": control, "initial_state_indices": pages}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        with recorded_triton_launches() as launches:
            gdn_decode_mtp(**data)
        assert set(launches) == {_NAME}
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = gdn_decode_mtp(**data)
        for step in range(2):
            # Include an empty history, both sides of tile boundaries and a
            # second metadata bank. The graph sees the slot map change.
            replay.previous_lengths[1].copy_(
                torch.tensor([0, 1, 15, 16, 17, 31, 32, 47], device="cuda")
            )
            if step:
                replay.previous_rows[1] = -1
                pages[2] = -1
                data["initial_state_indices"][2] = -1
                replay.slots[3] = 0
                replay.slots[4] = len(replay.records) - 1
                replay.slots[5] = -1
                replay.slots[6:] = replay.slots[6:].flip(0)
                data["A_log"][0] = 100.0
            replay.records.copy_(control.records)
            expected = gdn_decode_mtp(**ref, solution="triton")
            graph.replay()
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
            assert torch.equal(
                replay.records.view(torch.int32), control.records.view(torch.int32)
            )
            assert torch.equal(state, data["initial_state"])
    stream.synchronize()


@_gpu
@pytest.mark.parametrize("tokens,capacity", [(5, 8), (4, 3)])
def test_retained_launcher_rejects_wrong_geometry(tokens, capacity):
    from tokenspeed_kernel_amd.ops.gfx1151.retained import (
        launch_gluon_gdn_decode_mtp_retained_gfx1151,
    )

    data = _inputs(2, tokens, capacity=capacity)
    replay = data.pop("pending_replay")
    for key in ("num_householder", "decay_lower_bound", "tree_ancestors"):
        del data[key]
    with pytest.raises(ValueError, match="1-4 dense" if tokens > 4 else "history"):
        launch_gluon_gdn_decode_mtp_retained_gfx1151(
            **data,
            records=replay.records,
            slots=replay.slots,
            previous_rows=replay.previous_rows,
            previous_lengths=replay.previous_lengths,
            scale=1.0,
            use_qk_l2norm=True,
        )


@_gpu
def test_retained_warmup():
    from tokenspeed_kernel_amd.ops.gfx1151.retained import (
        gluon_gdn_decode_mtp_retained_gfx1151,
    )

    def run(n):
        return gdn_decode_mtp(**_inputs(n, n % 4 + 1, capacity=17 + n, pad=n % 3))

    assert_warmup_covers(
        [gluon_gdn_decode_mtp_retained_gfx1151],
        lambda: run(1),
        run,
        [2, 3, 4, 5, 8, 16],
    )


@_gpu
def test_retained_large_slot():
    # Use only the last live slot. Its first FP32 element lies beyond 2**31.
    data = _inputs(1, 2)
    replay = data["pending_replay"]
    stride = replay.records.stride(0)
    slot = (1 << 31) // stride + 1
    if torch.cuda.mem_get_info()[0] < (slot + 2) * stride * 4 + 2**26:
        pytest.skip("requires room for a record offset above 2**31 FP32 elements")
    arena = replay.records.new_empty((slot + 2, *replay.records.shape[1:]))
    arena[slot].copy_(replay.records[1])
    replay.previous_lengths.fill_(17)
    expected = gdn_decode_mtp(**data, solution="triton")
    data["pending_replay"] = replace(replay, records=arena, slots=replay.slots * slot)
    actual = gdn_decode_mtp(**data)
    assert torch.equal(actual, expected)
    assert torch.equal(arena[slot], replay.records[1])


def _release_resume():
    import gc

    from torch_memory_saver import TorchMemorySaver

    saver = TorchMemorySaver()
    with saver.region(tag="weights", enable_cpu_backup=True):
        small = _inputs(1, 2)
        large = _inputs(8, 4)
    for data in (small, large, small):
        replay = data["pending_replay"]
        replay.previous_lengths.fill_(17)
        control = replace(replay, records=replay.records.clone())
        expected = gdn_decode_mtp(
            **{**data, "pending_replay": control}, solution="triton"
        ).cpu()
        assert torch.equal(gdn_decode_mtp(**data).cpu(), expected)
        assert torch.equal(replay.records, control.records)
        del control
        tensors = [x for x in data.values() if isinstance(x, torch.Tensor)]
        tensors.extend(
            (
                replay.records,
                replay.slots,
                replay.previous_rows,
                replay.previous_lengths,
            )
        )
        saved = [(t, t.data_ptr(), t.cpu()) for t in tensors]
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        saver.pause(tag="weights")
        torch.cuda.empty_cache()
        assert not any(
            seg["total_size"]
            for seg in torch.cuda.memory_snapshot()
            if seg["device"] == torch.cuda.current_device()
            and tuple(seg["segment_pool_id"]) == (0, 0)
        )
        saver.resume(tag="weights")
        for tensor, addr, value in saved:
            assert tensor.data_ptr() == addr
            assert torch.equal(tensor.cpu(), value)
        assert torch.equal(gdn_decode_mtp(**data).cpu(), expected)


@_gpu
def test_retained_release_resume():
    import subprocess
    import sys
    from pathlib import Path

    memory_saver = pytest.importorskip("torch_memory_saver")
    path = Path(__file__).resolve()
    source = (
        "import runpy, sys; "
        f"sys.path[:0] = [{str(path.parents[2])!r}, "
        f"{str(path.parents[3] / 'python')!r}, "
        f"{str(path.parents[4] / 'tokenspeed-kernel-amd' / 'python')!r}]; "
        f"runpy.run_path({str(path)!r})['_release_resume']()"
    )
    with memory_saver.configure_subprocess():
        subprocess.run([sys.executable, "-c", source], check=True, timeout=300)
