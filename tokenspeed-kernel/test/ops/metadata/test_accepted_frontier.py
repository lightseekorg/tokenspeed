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

"""Parity tests: the fused frontier advance must equal the eager op chain."""

import pytest
import torch
from tokenspeed_kernel.numerics.torch.metadata import (
    torch_advance_accepted_frontier,
)
from tokenspeed_kernel.ops.metadata import (
    FrontierNextInputs,
    advance_accepted_frontier,
)


def _accelerator_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    try:
        import torch_npu
    except ImportError:
        torch_npu = None
    if torch_npu is not None and torch_npu.npu.is_available():
        return "npu"
    pytest.skip("CUDA or NPU required", allow_module_level=True)


_DEVICE = _accelerator_device()


def _synchronize() -> None:
    torch.get_device_module(_DEVICE).synchronize()


def _batch(batch, num_extends, pool, padding_rows, seed):
    torch.manual_seed(seed)
    slots = torch.randperm(pool - 1)[:batch].to(device=_DEVICE, dtype=torch.int64)
    slots[batch - padding_rows :] = pool - 1
    input_lengths = torch.randint(1, 6, (batch,), dtype=torch.int32).to(_DEVICE)
    input_lengths[num_extends:] = 6
    accept_lengths = torch.randint(1, 7, (batch,), dtype=torch.int32).to(_DEVICE)
    accept_lengths[:num_extends] = 0
    valid = torch.randint(0, 500, (pool,), dtype=torch.int32).to(_DEVICE)
    return slots, input_lengths, accept_lengths, valid


@pytest.mark.parametrize(
    ("batch", "num_extends", "padding_rows"),
    (
        (7, 3, 0),
        (16, 0, 5),
        (4, 4, 0),
        (33, 1, 2),
        (1, 0, 0),
        # Several programs.
        (5000, 1700, 9),
    ),
)
def test_fused_advance_matches_eager_chain(batch, num_extends, padding_rows):
    pool = max(64, batch + 1)
    slots, inputs, accepts, valid = _batch(
        batch, num_extends, pool, padding_rows, seed=batch
    )
    expected = valid.clone()
    torch_advance_accepted_frontier(
        slots, inputs, accepts, expected, num_extends, pool - 1
    )

    advance_accepted_frontier(slots, inputs, accepts, valid, num_extends, pool - 1)
    _synchronize()

    assert torch.equal(valid, expected)


def test_fused_advance_rejects_mistyped_cache_lengths():
    pool = 16
    slots, inputs, accepts, valid = _batch(5, 2, pool, 1, seed=11)
    with pytest.raises(ValueError, match="int32"):
        advance_accepted_frontier(slots, inputs, accepts, valid.long(), 2, pool - 1)


def test_fused_advance_compiles_once_across_batch_shapes():
    """Batch and extend counts change every round; none may key a new binary."""
    from tokenspeed_kernel.ops.metadata.accepted_frontier import (
        _advance_accepted_frontier_ascend_kernel,
        _advance_accepted_frontier_kernel,
    )
    from utils import assert_no_triton_compile

    # The pool and its padding slot are fixed for a server's lifetime.
    pool = 512

    def run(batch, num_extends):
        slots, inputs, accepts, valid = _batch(batch, num_extends, pool, 0, seed=batch)
        expected = valid.clone()
        torch_advance_accepted_frontier(
            slots, inputs, accepts, expected, num_extends, pool - 1
        )
        advance_accepted_frontier(slots, inputs, accepts, valid, num_extends, pool - 1)
        assert torch.equal(valid, expected)

    run(7, 3)
    kernel = (
        _advance_accepted_frontier_ascend_kernel
        if _DEVICE == "npu"
        else _advance_accepted_frontier_kernel
    )
    with assert_no_triton_compile(kernel):
        for batch, num_extends in (
            (1, 0),
            (1, 1),
            (16, 16),
            (17, 1),
            (64, 5),
            (300, 33),
        ):
            run(batch, num_extends)


@pytest.mark.skipif(_DEVICE != "cuda", reason="the Triton kernel's binaries")
def test_fused_advance_compiles_once_across_length_offsets():
    """The accepted lengths are a slice of the sampler's packed outputs, at an
    offset that follows the server's buffer sizes; none may key a new
    binary."""
    from tokenspeed_kernel.ops.metadata.accepted_frontier import (
        _advance_accepted_frontier_kernel,
    )
    from utils import assert_no_triton_compile

    pool = 512

    def run(offset):
        slots, inputs, accepts, valid = _batch(9, 2, pool, 1, seed=offset)
        packed = torch.zeros(offset + 9, dtype=torch.int32, device=_DEVICE)
        packed[offset:] = accepts
        expected = valid.clone()
        torch_advance_accepted_frontier(slots, inputs, accepts, expected, 2, pool - 1)
        advance_accepted_frontier(slots, inputs, packed[offset:], valid, 2, pool - 1)
        assert torch.equal(valid, expected)

    run(0)
    with assert_no_triton_compile(_advance_accepted_frontier_kernel):
        for offset in (1, 2, 3, 5):
            run(offset)


def test_advance_runs_on_cpu_tensors_as_tensor_ops():
    """CPU takes the tensor path."""
    pool = 16
    slots, inputs, accepts, valid = _batch(6, 2, pool, 1, seed=5)
    cpu = [t.cpu() for t in (slots, inputs, accepts, valid)]
    advance_accepted_frontier(slots, inputs, accepts, valid, 2, pool - 1)
    advance_accepted_frontier(*cpu, 2, pool - 1)
    _synchronize()
    assert torch.equal(valid.cpu(), cpu[3])
    with pytest.raises(ValueError, match="colocated"):
        advance_accepted_frontier(cpu[0], inputs, accepts, valid, 2, pool - 1)


@pytest.mark.parametrize(
    ("batch", "num_extends", "prefill_outputs", "decode_width", "padding_rows"),
    (
        (8, 0, 0, 1, 0),
        (8, 0, 0, 1, 3),
        (8, 0, 0, 4, 2),
        (6, 6, 4, 1, 0),
        (10, 4, 2, 3, 2),
        (300, 12, 9, 2, 17),
    ),
)
def test_fused_advance_with_next_inputs_matches_eager(
    batch, num_extends, prefill_outputs, decode_width, padding_rows
):
    pool = max(64, batch + 2)
    slots, inputs, accepts, valid = _batch(
        batch, num_extends, pool, padding_rows, seed=batch + decode_width
    )
    decode_requests = batch - num_extends
    emitted = torch.randint(
        0,
        1000,
        (prefill_outputs + decode_requests * decode_width,),
        dtype=torch.int32,
        device=_DEVICE,
    )
    future_gpu = torch.full(
        (pool, max(decode_width, 4)), -7, dtype=torch.int32, device=_DEVICE
    )
    future_ref = future_gpu.clone()
    valid_ref = valid.clone()

    # CPU reference via tensor path
    advance_accepted_frontier(
        slots.cpu(),
        inputs.cpu(),
        accepts.cpu(),
        valid_ref_cpu := valid_ref.cpu(),
        num_extends,
        pool - 1,
        next_inputs=FrontierNextInputs(
            emitted.cpu(),
            future_ref_cpu := future_ref.cpu(),
            prefill_outputs,
            decode_requests,
            decode_width,
        ),
    )

    advance_accepted_frontier(
        slots,
        inputs,
        accepts,
        valid,
        num_extends,
        pool - 1,
        next_inputs=FrontierNextInputs(
            emitted, future_gpu, prefill_outputs, decode_requests, decode_width
        ),
    )
    _synchronize()

    assert torch.equal(valid.cpu(), valid_ref_cpu)
    assert torch.equal(future_gpu.cpu(), future_ref_cpu)
    # Padding slot must stay untouched.
    assert torch.all(future_gpu[pool - 1] == -7)


def test_fused_advance_next_inputs_compiles_once_across_shapes():
    """Varying batch, extend/decode counts, decode width, and strides must not recompile."""
    from tokenspeed_kernel.ops.metadata.accepted_frontier import (
        _advance_accepted_frontier_ascend_kernel,
        _advance_accepted_frontier_kernel,
    )
    from utils import assert_no_triton_compile

    def run(batch, num_extends, prefill_outputs, decode_width, future_cols):
        pool = 512
        slots, inputs, accepts, valid = _batch(batch, num_extends, pool, 1, seed=batch)
        decode_requests = batch - num_extends
        emitted = torch.arange(
            prefill_outputs + decode_requests * decode_width,
            dtype=torch.int32,
            device=_DEVICE,
        )
        future = torch.zeros((pool, future_cols), dtype=torch.int32, device=_DEVICE)
        advance_accepted_frontier(
            slots,
            inputs,
            accepts,
            valid,
            num_extends,
            pool - 1,
            next_inputs=FrontierNextInputs(
                emitted, future, prefill_outputs, decode_requests, decode_width
            ),
        )

    run(8, 0, 0, 1, 1)
    kernel = (
        _advance_accepted_frontier_ascend_kernel
        if _DEVICE == "npu"
        else _advance_accepted_frontier_kernel
    )
    with assert_no_triton_compile(kernel):
        for cfg in (
            (1, 0, 0, 1, 1),
            (4, 0, 0, 1, 4),
            (16, 4, 2, 3, 4),
            (64, 0, 0, 5, 8),
            (260, 10, 10, 1, 2),
        ):
            run(*cfg)


@pytest.mark.skipif(_DEVICE != "cuda", reason="int64 offset test on CUDA")
def test_fused_advance_next_inputs_handles_int32_overflow_offset():
    """Global-memory offsets past 2^31 elements in future_inputs must stay in int64."""
    stride0 = 1 << 20
    # Logical slot index 2050 * 2^20 = 2,149,580,800 > 2^31 - 1.
    # Back the strided view with a single-row buffer aliased at stride 0? No: use a
    # real far-end allocation large enough in bytes (>2^31 bytes = 2.05 GiB) so the
    # far-end write lands on valid GPU memory without wrapping into negative int32.
    num_rows = 2050
    width = 1
    big_bytes = num_rows * (1 << 18)  # 537M int32 elems = 2.15 GiB (> 2^31 bytes)
    storage = torch.zeros(big_bytes, dtype=torch.int32, device=_DEVICE)
    future = storage.as_strided((num_rows, width), (1 << 18, 1))
    slots = torch.tensor([0, num_rows - 2], dtype=torch.int64, device=_DEVICE)
    inputs = torch.tensor([1, 1], dtype=torch.int32, device=_DEVICE)
    accepts = torch.tensor([1, 1], dtype=torch.int32, device=_DEVICE)
    valid = torch.zeros(num_rows, dtype=torch.int32, device=_DEVICE)
    emitted = torch.tensor([123, 456], dtype=torch.int32, device=_DEVICE)

    advance_accepted_frontier(
        slots,
        inputs,
        accepts,
        valid,
        0,
        num_rows - 1,
        next_inputs=FrontierNextInputs(emitted, future, 0, 2, 1),
    )
    _synchronize()
    assert int(future[0, 0]) == 123
    assert int(future[num_rows - 2, 0]) == 456
    assert int(valid[num_rows - 2]) == 1
    del storage, future
    torch.cuda.empty_cache()
