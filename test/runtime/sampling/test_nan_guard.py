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

"""Unit tests and Ascend decode parity for the executor NaN guard."""

from __future__ import annotations

import os

import pytest
import torch

from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.nan_guard import NanGuard
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput
from tokenspeed.runtime.sampling.logits_layout import LogitsLayoutPlan

NAN = float("nan")


def _ctx(bs: int, num_extends: int = 0, width: int = 1):
    return ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        input_num_tokens=num_extends + (bs - num_extends) * width,
        forward_mode=ForwardMode.from_num_extends(num_extends, bs),
        bs=bs,
        num_extends=num_extends,
        output_layout=ForwardOutputLayout(
            num_extends, num_extends, bs - num_extends, width
        ),
    )


def _logits_output(logits: torch.Tensor, layout_plan=None):
    return LogitsProcessorOutput(
        next_token_logits=logits, logits_layout_plan=layout_plan
    )


def test_audit_logits_flags_per_extend_row():
    guard = NanGuard(max_bs=4, device="cpu")
    logits = torch.zeros((3, 8))
    logits[1, 5] = NAN

    guard.audit_logits(_logits_output(logits), _ctx(bs=3, num_extends=3))

    assert guard.flags.tolist() == [0, 1, 0, 0]
    assert torch.isfinite(logits).all()  # sanitized in place


def test_audit_logits_reduces_verify_rows_per_decode_slot():
    """Spec-verify layout: ne extend rows then nd*n verify rows reduce to
    one flag per request slot."""
    guard = NanGuard(max_bs=4, device="cpu")
    # 1 extend row + 2 decode slots x 3 verify rows.
    logits = torch.zeros((7, 8))
    logits[5, 0] = NAN  # decode slot 1 (rows 4-6), middle row

    guard.audit_logits(_logits_output(logits), _ctx(bs=3, num_extends=1, width=3))

    assert guard.flags.tolist() == [0, 0, 1, 0]


def test_audit_logits_accumulates_and_reset_clears():
    """Flags OR across cycles (multi-cycle decode graphs); reset zeroes."""
    guard = NanGuard(max_bs=2, device="cpu")
    bad = torch.full((2, 4), 0.0)
    bad[0, 0] = NAN

    guard.audit_logits(_logits_output(bad.clone()), _ctx(bs=2, num_extends=2))
    # A clean later cycle must not clear the flag.
    guard.audit_logits(_logits_output(torch.zeros((2, 4))), _ctx(bs=2, num_extends=2))
    assert guard.flags.tolist() == [1, 0]

    guard.reset(2)
    assert guard.flags.tolist() == [0, 0]


def test_audit_logits_skips_attribution_for_dp_sharded_layout():
    """With a logits_layout_plan (Batch-DP verify), rows don't map onto this
    rank's batch: no flags, but sanitize still applies."""
    guard = NanGuard(max_bs=2, device="cpu")
    logits = torch.zeros((2, 4))
    logits[0, 0] = NAN

    guard.audit_logits(
        _logits_output(logits, layout_plan=object()), _ctx(bs=2, num_extends=2)
    )

    assert guard.flags.tolist() == [0, 0]
    assert torch.isfinite(logits).all()


def test_audit_logits_ignores_inf_but_sanitizes_it():
    """Only NaN flags a request — +-inf logits are legitimate (vocab masks,
    logit bias) — yet sanitize maps them to large finite values."""
    guard = NanGuard(max_bs=2, device="cpu")
    logits = torch.zeros((2, 4))
    logits[0, 1] = float("inf")
    logits[1, 2] = float("-inf")

    guard.audit_logits(_logits_output(logits), _ctx(bs=2, num_extends=2))

    assert guard.flags.tolist() == [0, 0]
    expected = float(torch.tensor(1e30, dtype=torch.float32))
    assert logits[0, 1].item() == expected
    assert logits[1, 2].item() == -expected


def test_merge_oov_flags_decode_slots():
    guard = NanGuard(max_bs=3, device="cpu")
    # 1 extend token + 2 decode slots x 2 predictions.
    tokens = torch.tensor([5, 7, 9, -1, 11])

    guard.merge_oov(tokens, _ctx(bs=3, num_extends=1, width=3), vocab_size=100)

    assert guard.flags.tolist() == [0, 0, 1]


def test_merge_oov_flags_above_vocab():
    guard = NanGuard(max_bs=2, device="cpu")
    tokens = torch.tensor([100, 99])

    guard.merge_oov(tokens, _ctx(bs=2, num_extends=2), vocab_size=100)

    assert guard.flags.tolist() == [1, 0]


def test_disabled_guard_is_inert():
    guard = NanGuard.create(False, 4, "cpu")
    logits = torch.zeros((1, 4))
    logits[0, 0] = NAN

    guard.reset(1)
    guard.audit_logits(_logits_output(logits), _ctx(bs=1, num_extends=1))
    guard.merge_oov(torch.tensor([-1]), _ctx(bs=1, num_extends=1), vocab_size=10)

    assert guard.flags_cpu is None
    # Disabled guard must not touch the logits either.
    assert torch.isnan(logits[0, 0])


def test_flags_cpu_returns_this_steps_flags():
    guard = NanGuard.create(True, 4, "cpu")
    guard.reset(2)
    guard.flags[1] = 1

    flags = guard.flags_cpu

    assert flags.device.type == "cpu"
    assert flags.tolist() == [0, 1]


@pytest.fixture
def npu_device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires Ascend NPU")
    return torch.device("npu", torch.npu.current_device())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("sharded", [False, True])
def test_npu_decode_audit_and_oov_match_torch(npu_device, dtype, sharded):
    bs, width, vocab_size = 4, 3, 4099
    ctx = _ctx(bs=bs, width=width)
    plan = LogitsLayoutPlan(bs, bs, bs, width) if sharded else None
    rows = width if sharded else bs * width
    logits = torch.full((rows, vocab_size + 5), 17.0, dtype=dtype)
    logits[-1, vocab_size - 1] = NAN
    logits[0, 0] = float("inf")
    logits[1, 1] = float("-inf")

    token_storage = torch.full((bs * width + 1, 2), -1, dtype=torch.int32)
    tokens = token_storage[:, 0]
    tokens.copy_(torch.arange(tokens.shape[0], dtype=torch.int32))
    tokens[width - 1] = -1
    tokens[3 * width - 1] = vocab_size
    tokens[-1] = -1  # Outside the logical output span.

    cpu_storage, npu_storage = logits.clone(), logits.to(npu_device)
    cpu_guard, npu_guard = NanGuard(bs + 1, "cpu"), NanGuard(bs + 1, npu_device)
    for guard in (cpu_guard, npu_guard):
        guard.flags[1] = 1  # Retain flags from an earlier cycle.
    for guard, storage in ((cpu_guard, cpu_storage), (npu_guard, npu_storage)):
        guard.audit_logits(_logits_output(storage[:, :vocab_size], plan), ctx)

    assert cpu_guard.flags.tolist() == [0, 1, 0, int(not sharded), 0]
    assert torch.equal(npu_guard.flags.cpu(), cpu_guard.flags)
    assert torch.equal(npu_storage.cpu(), cpu_storage)
    assert torch.all(cpu_storage[:, vocab_size:] == 17)

    cpu_guard.merge_oov(tokens, ctx, vocab_size)
    npu_guard.merge_oov(token_storage.to(npu_device)[:, 0], ctx, vocab_size)
    assert cpu_guard.flags.tolist() == [1, 1, 1, int(not sharded), 0]
    assert torch.equal(npu_guard.flags.cpu(), cpu_guard.flags)


def test_npu_decode_audit_uses_64_bit_row_offsets(npu_device):
    if torch.npu.mem_get_info()[0] < 10 * 1024**3:
        pytest.skip("requires 10 GiB of free device memory")
    row_stride = (1 << 31) + 64
    storage = torch.empty(row_stride + 64, dtype=torch.float32, device=npu_device)
    logits = storage.as_strided((2, 64), (row_stride, 1))
    logits[0].fill_(1)
    logits[1].fill_(NAN)
    guard = NanGuard(2, npu_device)

    guard.audit_logits(_logits_output(logits), _ctx(bs=2))

    assert guard.flags.cpu().tolist() == [0, 1]
    assert torch.equal(logits[0].cpu(), torch.ones(64))
    assert torch.equal(logits[1].cpu(), torch.full((64,), -1e30))


@pytest.mark.skipif(
    os.environ.get("RUN_NPU_MEMORY_SAVER_TESTS") != "1",
    reason="requires RUN_NPU_MEMORY_SAVER_TESTS=1 and an exclusively assigned NPU",
)
def test_npu_decode_audit_replays_after_repeated_release(npu_device):
    pytest.importorskip("torch_npu_memory_saver")
    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    saver = TorchMemorySaverAdapter.create(enable=True, device=str(npu_device))
    ctx = _ctx(bs=2, width=3)
    with saver.named_region("runtime_states"):
        guard = NanGuard(2, npu_device)
        logits = torch.zeros((6, 4099), device=npu_device)
    output = _logits_output(logits)
    ptr = guard.flags.data_ptr()
    saver.validate_allocations(
        [("weights", "NaN flags", ptr, guard.flags.untyped_storage().nbytes())],
        graphs=[],
    )

    guard.audit_logits(output, ctx)
    torch.npu.synchronize(npu_device)
    torch.npu.empty_cache()
    ordinary_bytes = torch.npu.memory_reserved(npu_device)
    graph = torch.npu.NPUGraph()
    try:
        with saver.npu_graph(
            graph,
            pool=None,
            stream=torch.npu.Stream(device=npu_device),
            tag="acl_graph",
            policy="discard",
            pool_scope="decode",
            auto_dispatch_capture=True,
        ):
            guard.audit_logits(output, ctx)
        for row in (2, 5, 2):
            guard.reset(2)
            logits.zero_()
            logits[row, -1] = NAN
            graph.replay()
            torch.npu.synchronize(npu_device)
            expected = [int(row < 3), int(row >= 3)]
            assert guard.flags.cpu().tolist() == expected
            assert logits[row, -1].item() == torch.tensor(-1e30).item()

            saver.pause("acl_graph")
            saver.pause("weights")
            torch.npu.empty_cache()
            assert torch.npu.memory_reserved(npu_device) <= ordinary_bytes
            saver.resume("weights")
            saver.resume("acl_graph")
            assert guard.flags.data_ptr() == ptr
            assert guard.flags.cpu().tolist() == expected
    finally:
        saver.resume()
        graph.reset()
        torch.npu.synchronize(npu_device)
