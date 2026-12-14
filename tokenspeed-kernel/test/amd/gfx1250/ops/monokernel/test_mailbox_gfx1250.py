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


"""Tagged-pair mailboxes on gfx1250."""

from __future__ import annotations

import time

import pytest
import torch
from utils import is_cdna5

if not is_cdna5():
    pytest.skip("AMD CDNA5 is required", allow_module_level=True)

from tokenspeed_kernel_amd._triton import gl, gluon  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    LAYER_SLOTS,
    Plan,
    Stage,
    launch_tag,
)
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import mailbox, trace  # noqa: E402


@gluon.jit
def _exchange_kernel(
    scratch,
    step_ptr,
    bad,
    fail,
    PRODUCERS: gl.constexpr,
    PER: gl.constexpr,
    CONSUMERS: gl.constexpr,
    PLAN: gl.constexpr,
):
    # Producers sit on the highest CTAs, consumers on the lowest: a
    # consumer waits on CTAs that start after it.
    pid = gl.program_id(0)
    tag = mailbox.launch_tag(step_ptr, 3)
    first_producer = gl.num_programs(0) - PRODUCERS
    if pid >= first_producer:
        layout: gl.constexpr = trace.lane_layout(gl.num_warps())
        i = gl.arange(0, PER, layout)
        p = pid - first_producer
        mailbox.put(scratch, p * PER + i, p * 65536 + i + tag, tag)
    elif pid < CONSUMERS:
        total: gl.constexpr = PRODUCERS * PER
        per_thread: gl.constexpr = total // (32 * gl.num_warps())
        layout2: gl.constexpr = gl.BlockedLayout(
            [per_thread], [32], [gl.num_warps()], [0]
        )
        j = gl.arange(0, total, layout2)
        got = mailbox.poll(scratch, j, tag, PLAN, fail)
        expect = (j // PER) * 65536 + j % PER + tag
        gl.store(bad + pid, gl.sum((got != expect).to(gl.int32), axis=0))


def _exchange(step_value):
    producers, per, consumers, grid = 64, 64, 128, 256
    scratch = torch.zeros(producers * per, dtype=torch.int64, device="cuda")
    bad = torch.full((grid,), -1, dtype=torch.int32, device="cuda")
    fail = torch.zeros(1, dtype=torch.int32, device="cuda")
    step = torch.zeros(1, dtype=torch.int32, device="cuda")
    for value in step_value:
        step.fill_(value)
        bad.fill_(-1)
        _exchange_kernel[(grid,)](
            scratch,
            step,
            bad,
            fail,
            producers,
            per,
            consumers,
            Plan(grid=grid, stages=(), regions=(), rows=1, chain=1).key,
            num_warps=8,
        )
        torch.cuda.synchronize()
        assert fail.item() == 0
        assert bad[:consumers].tolist() == [0] * consumers
    return scratch


def test_every_consumer_reads_the_current_launch_pairs():
    scratch = _exchange((7, 8))
    # The pairs carry the last launch's tag.
    assert (int(scratch[0].item()) >> 32) & 0xFFFFFFFF == launch_tag(8, 3)


def test_a_tag_past_bit_31_still_matches():
    # The int32 tag wraps negative after about 2**31 / LAYER_SLOTS steps.
    # The pair holds its 32 bits, so the poll must still match it.
    value = (1 << 31) // LAYER_SLOTS
    assert launch_tag(value, 3) >= 1 << 31
    scratch = _exchange((value,))
    assert (int(scratch[0].item()) >> 32) & 0xFFFFFFFF == launch_tag(value, 3)


_ROUNDS_PLAN = Plan(
    grid=8, stages=(Stage("s", 21, 5),), regions=(), rows=1, chain=1
).key


@gluon.jit
def _rounds_kernel(ran, PLAN: gl.constexpr):
    task, rounds = schedule.stage_rounds(PLAN, "s")
    for i in range(rounds):
        gl.atomic_add(ran + task + i * 8, gl.program_id(0) + 1)


def test_stage_rounds_run_every_task_once_on_its_cta():
    ran = torch.zeros(21, dtype=torch.int32, device="cuda")
    _rounds_kernel[(8,)](ran, _ROUNDS_PLAN, num_warps=1)
    # Task t runs once, on CTA (5 + t) % 8. The kernel records CTA + 1.
    assert ran.tolist() == [(5 + t) % 8 + 1 for t in range(21)]


@gluon.jit
def _stuck_kernel(scratch, step_ptr, out, fail, PLAN: gl.constexpr):
    # Every CTA polls pairs that no one writes.
    tag = mailbox.launch_tag(step_ptr, 0)
    lanes = gl.arange(0, 32 * gl.num_warps(), trace.lane_layout(gl.num_warps()))
    got = mailbox.poll(scratch, lanes, tag, PLAN, fail)
    gl.store(out + gl.program_id(0) * 32 * gl.num_warps() + lanes, got)


def _stuck(fail_before, shift):
    grid = 4
    scratch = torch.zeros(128, dtype=torch.int64, device="cuda")
    step = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.zeros(grid * 128, dtype=torch.int32, device="cuda")
    fail = torch.full((1,), fail_before, dtype=torch.int32, device="cuda")
    plan = Plan(
        grid=grid,
        stages=(),
        regions=(),
        rows=1,
        chain=1,
        poll_check=64,
        poll_timeout_shift=shift,
    )
    # Compile first, so the clock below times the launch alone.
    _stuck_kernel[(grid,)](scratch, step, out, fail.clone(), plan.key, num_warps=4)
    torch.cuda.synchronize()
    start = time.monotonic()
    _stuck_kernel[(grid,)](scratch, step, out, fail, plan.key, num_warps=4)
    torch.cuda.synchronize()
    return fail.item(), time.monotonic() - start


def test_a_poll_that_never_completes_counts_on_the_fail_word_and_returns():
    """Fail-stop with a fail word: a missing producer makes the poll give up
    after its bound (11 << 10 ticks, about 0.1 ms), and the launch ends."""
    failed, _ = _stuck(0, 10)
    # A CTA that sees another's failure first gives up without counting.
    assert 1 <= failed <= 4


def test_a_set_fail_word_stops_every_poll_at_its_next_check():
    """With the fail word already set, a poll gives up at its first check,
    long before its bound (11 << 24 ticks, about 1.8 s)."""
    failed, seconds = _stuck(1, 24)
    assert failed == 1
    assert seconds < 1.0


_WORDS_PLAN = Plan(
    grid=256,
    stages=(Stage("produce", 64, 192, writes=("words", "flags")), Stage("consume", 128, 0, reads=("words", "flags"))),
    regions=(("words", 64 * 256), ("flags", 64)),
    rows=1,
    chain=1,
).key


@gluon.jit
def _words_kernel(scratch, step_ptr, bad, fail, PLAN: gl.constexpr):
    # 64 producers (CTAs 192-255) each store 512 words under one flag; 128
    # consumers (CTAs 0-127, other XCDs included) poll every flag and check
    # every word.
    box = mailbox.Mailbox(scratch, mailbox.launch_tag(step_ptr, 5), PLAN, None, fail)
    PER: gl.constexpr = 512
    layout: gl.constexpr = gl.BlockedLayout([PER // (32 * gl.num_warps())], [32], [gl.num_warps()], [0])
    task, active = schedule.stage_task(PLAN, "produce")
    if active:
        i = gl.arange(0, PER, layout)
        box.store_words("words", task * PER + i, task * 100003 + i + box.tag)
        box.raise_flag("flags", task)
    task, active = schedule.stage_task(PLAN, "consume")
    if active:
        flags = gl.arange(0, 64, gl.BlockedLayout([1], [32], [gl.num_warps()], [0]))
        box.poll_flags("flags", flags)
        j = gl.arange(0, 64 * PER, gl.BlockedLayout([64 * PER // (32 * gl.num_warps())], [32], [gl.num_warps()], [0]))
        got = box.load_words("words", j)
        expect = (j // PER) * 100003 + j % PER + box.tag
        gl.store(bad + task, gl.sum((got != expect).to(gl.int32), axis=0))


def test_words_under_a_flag_reach_consumers_on_every_xcd():
    pairs = Plan(grid=256, stages=(), regions=(("words", 64 * 256), ("flags", 64)), rows=1, chain=1).scratch_pairs
    scratch = torch.zeros(pairs, dtype=torch.int64, device="cuda")
    step = torch.zeros(1, dtype=torch.int32, device="cuda")
    fail = torch.zeros(1, dtype=torch.int32, device="cuda")
    bad = torch.full((128,), -1, dtype=torch.int32, device="cuda")
    # Several steps reuse the buffer: each must see only its own words.
    for value in (1, 2, 3):
        step.fill_(value)
        bad.fill_(-1)
        _words_kernel[(256,)](scratch, step, bad, fail, _WORDS_PLAN, num_warps=8)
        torch.cuda.synchronize()
        assert fail.item() == 0
        assert bad.tolist() == [0] * 128
