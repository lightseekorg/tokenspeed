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

"""Ascend stop conditions preserve the CPU oracle in eager and Graph execution."""

import pytest
import torch

pytest.importorskip("torch_npu")

from tokenspeed_kernel.ops.metadata import apply_stop_conditions
from tokenspeed_kernel.ops.metadata.stop_conditions import _apply_stop_conditions_torch
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

pytestmark = pytest.mark.skipif(
    not torch.npu.is_available(), reason="Ascend NPU required"
)


@pytest.mark.parametrize(
    "batch,extends,outputs,width,padding",
    [
        (9, 0, 0, 8, None),
        (8, 1, 0, 3, None),
        (8, 1, 1, 3, -1),
        (8, 1, 1, 3, 1 << 40),
        (12, 5, 3, 8, None),
        (6, 6, 0, 1, None),
        (6, 6, 6, 1, None),
        (1, 0, 0, 1, None),
        (200, 70, 70, 5, None),
    ],
)
@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("stop_count", [0, 16])
@pytest.mark.parametrize("implementation", ["public", "triton"])
def test_stop_conditions_match_cpu(
    batch,
    extends,
    outputs,
    width,
    capture,
    stop_count,
    implementation,
    padding,
):
    gen = torch.Generator().manual_seed(batch + width)
    pool = batch + 4
    slots = torch.cat(
        (
            torch.zeros(1, dtype=torch.int64),
            torch.randperm(pool - 2, generator=gen)[: batch - 1] + 1,
        )
    )
    padding_index = pool - 1 if padding is None else padding
    if batch > 1:
        slots[-2:] = padding_index
    valid = torch.randint(0, 50, (pool,), generator=gen, dtype=torch.int32)
    limits = valid + torch.randint(
        0, width + 3, (pool,), generator=gen, dtype=torch.int32
    )
    stop_ids = torch.randint(
        -2, 12, (pool, stop_count), generator=gen, dtype=torch.int32
    )
    stopped = torch.rand(pool, generator=gen) < 0.2
    stopped[0] = False
    if padding is None:
        stopped[padding_index] = False
    stop_ids[0] = -1
    limits[0] = valid[0] + width * 3 + 1
    tokens = torch.randint(
        0, 12, (outputs + (batch - extends) * width,), generator=gen, dtype=torch.int32
    )
    accepts = torch.randint(0, width + 1, (batch,), generator=gen, dtype=torch.int32)
    accepts[:extends] = 1
    inputs = torch.full((batch,), width, dtype=torch.int32)
    prompt_slots = torch.where(slots[:extends] == padding_index, 0, slots[:extends])
    prompts = (valid[prompt_slots] + inputs[:extends]).clone()
    prompts[::2] += 3
    initial = [
        slots,
        tokens,
        accepts,
        inputs,
        prompts,
        valid,
        stop_ids,
        limits,
        stopped,
        # Every row's request end is written; start from a value never reported.
        torch.full((batch,), -1, dtype=torch.int32),
    ]
    device = [tensor.to("npu") for tensor in initial]
    kwargs = dict(
        num_extends=extends,
        num_prefill_outputs=outputs,
        decode_width=width,
        padding_index=padding_index,
    )
    if implementation == "triton":
        # Restrict the solution while retaining capability filtering: a plugin
        # must not hide the portable Ascend fallback's numerical behavior.
        kernel = select_kernel(
            "metadata",
            "apply_stop_conditions",
            format_signature(req_pool_indices=dense_tensor_format(torch.int64)),
            solution="triton",
        )

    def run():
        if implementation == "public":
            apply_stop_conditions(*device, **kwargs)
        else:
            kernel(*device, extends, outputs, width, padding_index)

    run()  # compile before capture
    if capture:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            run()
        # Replay must read updated buffers, including stop IDs and accepted widths.
        initial[1] = (tokens + 3) % 12
        initial[6] = torch.where(stop_ids >= 0, (stop_ids + 2) % 12, stop_ids)
        for dst, src in zip(device, initial, strict=True):
            dst.copy_(src)
        graph.replay()
    expected = [tensor.clone() for tensor in initial]
    _apply_stop_conditions_torch(*expected, **kwargs)
    torch.npu.synchronize()
    torch.testing.assert_close(device[2].cpu(), expected[2], rtol=0, atol=0)
    torch.testing.assert_close(device[8].cpu(), expected[8], rtol=0, atol=0)
    torch.testing.assert_close(device[9].cpu(), expected[9], rtol=0, atol=0)


def _load_kernel_test_utils():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "stop_conditions_kernel_test_utils",
        Path(__file__).resolve().parents[2] / "tokenspeed-kernel/test/utils.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stop_conditions_ascend_deterministic_and_no_recompile():
    from tokenspeed_kernel.ops.metadata.stop_conditions import (
        _apply_stop_conditions_ascend_kernel,
    )

    def make_case(batch, extends, outputs, width, stop_count, padding):
        gen = torch.Generator().manual_seed(batch + width + stop_count)
        pool = batch + 4
        slots = torch.cat(
            (
                torch.zeros(1, dtype=torch.int64),
                torch.randperm(pool - 2, generator=gen)[: batch - 1] + 1,
            )
        )
        padding_index = pool - 1 if padding is None else padding
        if batch > 1:
            slots[-2:] = padding_index
        valid = torch.randint(0, 50, (pool,), generator=gen, dtype=torch.int32)
        limits = valid + torch.randint(
            0, width + 3, (pool,), generator=gen, dtype=torch.int32
        )
        stop_ids = torch.randint(
            -2, 12, (pool, stop_count), generator=gen, dtype=torch.int32
        )
        stopped = torch.rand(pool, generator=gen) < 0.2
        stopped[0] = False
        if padding is None:
            stopped[padding_index] = False
        stop_ids[0] = -1
        limits[0] = valid[0] + width * 3 + 1
        tokens = torch.randint(
            0,
            12,
            (outputs + (batch - extends) * width,),
            generator=gen,
            dtype=torch.int32,
        )
        accepts = torch.randint(
            0, width + 1, (batch,), generator=gen, dtype=torch.int32
        )
        accepts[:extends] = 1
        inputs = torch.full((batch,), width, dtype=torch.int32)
        prompt_slots = torch.where(slots[:extends] == padding_index, 0, slots[:extends])
        prompts = (valid[prompt_slots] + inputs[:extends]).clone()
        prompts[::2] += 3
        initial = [
            slots,
            tokens,
            accepts,
            inputs,
            prompts,
            valid,
            stop_ids,
            limits,
            stopped,
            torch.full((batch,), -1, dtype=torch.int32),
        ]
        kwargs = dict(
            num_extends=extends,
            num_prefill_outputs=outputs,
            decode_width=width,
            padding_index=padding_index,
        )
        return initial, kwargs

    # Exercise the Ascend Triton leaf directly from an empty JIT cache so
    # earlier tests or higher-priority plugins cannot mask specialization bugs.
    kernel = select_kernel(
        "metadata",
        "apply_stop_conditions",
        format_signature(req_pool_indices=dense_tensor_format(torch.int64)),
        solution="triton",
    )
    assert kernel.name == "ascend_triton_apply_stop_conditions"
    _apply_stop_conditions_ascend_kernel.device_caches.clear()

    # Warm the int32 padding_index specialization before checking reuse.
    initial, kwargs = make_case(12, 5, 3, 8, 16, None)
    device = [t.to("npu") for t in initial]
    expected = [t.clone() for t in initial]
    _apply_stop_conditions_torch(*expected, **kwargs)
    kernel(
        *device,
        kwargs["num_extends"],
        kwargs["num_prefill_outputs"],
        kwargs["decode_width"],
        kwargs["padding_index"],
    )
    torch.npu.synchronize()

    helper = _load_kernel_test_utils()
    with helper.assert_no_triton_compile(_apply_stop_conditions_ascend_kernel):
        # Repeat the previously flaky case 20 times on reused buffers.
        for _ in range(20):
            for dst, src in zip(device, initial, strict=True):
                dst.copy_(src)
            kernel(
                *device,
                kwargs["num_extends"],
                kwargs["num_prefill_outputs"],
                kwargs["decode_width"],
                kwargs["padding_index"],
            )
            torch.npu.synchronize()
            torch.testing.assert_close(device[2].cpu(), expected[2], rtol=0, atol=0)
            torch.testing.assert_close(device[8].cpu(), expected[8], rtol=0, atol=0)
            torch.testing.assert_close(device[9].cpu(), expected[9], rtol=0, atol=0)

        def make_unaligned_view(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.numel() == 0:
                return tensor
            backing = torch.empty(
                (tensor.numel() + 1,), dtype=tensor.dtype, device=tensor.device
            )
            view = backing[1 : 1 + tensor.numel()].view_as(tensor)
            view.copy_(tensor)
            return view

        # Varying batch size, widths, stop-table width, int32 padding, empty/non-empty
        # buffers (prefill <-> pure decode), and non-16B-aligned slices must reuse.
        for case in (
            (1, 0, 0, 1, 0, None),
            (8, 1, 1, 3, 4, -1),
            (12, 0, 0, 8, 16, None),
            (200, 70, 70, 5, 16, None),
        ):
            case_init, case_kwargs = make_case(*case)
            case_dev = [t.to("npu") for t in case_init]
            # output_tokens, accept_lengths, input_lengths, prompt_lengths, stop_token_ids
            for idx in (1, 2, 3, 4, 6):
                case_dev[idx] = make_unaligned_view(case_dev[idx])
            case_exp = [t.clone() for t in case_init]
            _apply_stop_conditions_torch(*case_exp, **case_kwargs)
            kernel(
                *case_dev,
                case_kwargs["num_extends"],
                case_kwargs["num_prefill_outputs"],
                case_kwargs["decode_width"],
                case_kwargs["padding_index"],
            )
            torch.npu.synchronize()
            torch.testing.assert_close(case_dev[2].cpu(), case_exp[2], rtol=0, atol=0)
            torch.testing.assert_close(case_dev[8].cpu(), case_exp[8], rtol=0, atol=0)
            torch.testing.assert_close(case_dev[9].cpu(), case_exp[9], rtol=0, atol=0)
