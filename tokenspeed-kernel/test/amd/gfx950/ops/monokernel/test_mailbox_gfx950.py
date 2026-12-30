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

"""Tagged-pair mailboxes on gfx950."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from dataclasses import replace

import pytest
import torch
from utils import is_cdna4

# The CPU-side helpers come from the AMD kernel package, which other vendors
# do not install.
pytest.importorskip("tokenspeed_kernel_amd")

from tokenspeed_kernel_amd.ops.gfx950.monokernel import stuck  # noqa: E402
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    LAYER_SLOTS,
    POLL_TIMEOUT_MANTISSA,
    Plan,
    Stage,
    launch_tag,
)

# Zero-sentinel words that read back as themselves or, all ones, as SENT_NAN:
# 0, all ones (a NaN), the sign bit, SENT_NAN itself, its complement, FP32
# NaNs and infinities, and the extremes.
SENT_NAN = -4128832
ZS_VALUES = [
    0, -1, -(2**31), SENT_NAN, 4128831, 0x7FC00000, -4194304, 0x7F800000,
    -8388608, 0x7F800001, 1, 2**31 - 1, -2,
]  # fmt: skip


def _zs_plan() -> Plan:
    """Consumers (CTAs 0-1) announce themselves in "go"; producers (CTAs
    2-3) then put pairs of p0-p2 and store zero-sentinel words of the fixed
    region z, past a fixed region nothing writes."""
    return Plan(
        grid=4,
        stages=(
            Stage("go", 2, 0, writes=("go",)),
            Stage("produce", 2, 2, reads=("go",), writes=("p0", "p1", "p2", "z")),
            Stage("consume", 2, 0, reads=("p0", "p1", "p2", "z"), clears=("z",)),
        ),
        regions=(("pad", 3), ("go", 2), ("p0", 512), ("p1", 512), ("p2", 512)),
        rows=1,
        chain=1,
        fixed=(("zpad", 3), ("z", 1536)),
        fixed_base=2048,
    )


def _zs_read(values: torch.Tensor) -> torch.Tensor:
    """What a zero-sentinel word of each of ``values`` reads back as."""
    return torch.where(values == -1, SENT_NAN, values).to(torch.int32)


if is_cdna4():
    from tokenspeed_kernel_amd._extern import extern_compile_options
    from tokenspeed_kernel_amd._triton import gl, gluon, triton
    from tokenspeed_kernel_amd.ops.gfx950.monokernel import bf16, mailbox, schedule

    @gluon.jit
    def _exchange_kernel(
        scratch,
        step_ptr,
        bad,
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
            layout: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
            i = gl.arange(0, PER, layout)
            p = pid - first_producer
            mailbox.put(scratch, p * PER + i, p * 65536 + i + tag, tag)
        elif pid < CONSUMERS:
            lanes = gl.arange(
                0, 64 * gl.num_warps(), mailbox.lane_layout(gl.num_warps())
            )
            # One hint per producer: its last pair.
            hint = gl.minimum(lanes, PRODUCERS - 1) * PER + PER - 1
            mailbox.pre_poll(scratch, hint, tag, PLAN)
            total: gl.constexpr = PRODUCERS * PER
            per_thread: gl.constexpr = total // (64 * gl.num_warps())
            layout2: gl.constexpr = gl.BlockedLayout(
                [per_thread], [64], [gl.num_warps()], [0]
            )
            j = gl.arange(0, total, layout2)
            got = mailbox.poll(scratch, j, tag, PLAN)
            expect = (j // PER) * 65536 + j % PER + tag
            gl.store(bad + pid, gl.sum((got != expect).to(gl.int32), axis=0))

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

    def test_every_consumer_reads_the_current_launch_pairs():
        producers, per, consumers, grid = 64, 64, 128, 256
        scratch = torch.zeros(producers * per, dtype=torch.int64, device="cuda")
        bad = torch.full((grid,), -1, dtype=torch.int32, device="cuda")
        step = torch.zeros(1, dtype=torch.int32, device="cuda")
        for value in (7, 8):
            step.fill_(value)
            bad.fill_(-1)
            _exchange_kernel[(grid,)](
                scratch,
                step,
                bad,
                producers,
                per,
                consumers,
                Plan(grid=grid, stages=(), regions=(), rows=1, chain=1).key,
                num_warps=8,
            )
            torch.cuda.synchronize()
            assert bad[:consumers].tolist() == [0] * consumers
        # The pairs carry the last launch's tag.
        assert (int(scratch[0].item()) >> 32) & 0xFFFFFFFF == launch_tag(8, 3)

    @gluon.jit
    def _word_rows_kernel(
        scratch,
        step_ptr,
        out,
        KS: gl.constexpr,
        R: gl.constexpr,
        PLAN: gl.constexpr,
    ):
        # bf16.load_word_rows of rows 0 .. R - 1, then its whole LDS image
        # (rows padded to a power of two, KP 32-value groups a row) to out.
        mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step_ptr, 3), PLAN, None)
        x = bf16.load_word_rows(mb, "w", "flag", 1, KS, R)
        RP: gl.constexpr = triton.next_power_of_2(R)
        KP: gl.constexpr = triton.next_power_of_2(KS // 32)
        layout: gl.constexpr = gl.BlockedLayout(
            [1, 1, 8], [1, 16, 4], [1, gl.num_warps(), 1], [2, 1, 0]
        )
        r = gl.arange(0, RP, gl.SliceLayout(1, gl.SliceLayout(2, layout)))
        k = gl.arange(0, KP, gl.SliceLayout(0, gl.SliceLayout(2, layout)))
        e = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(1, layout)))
        at = r[:, None, None] * (KP * 32) + k[None, :, None] * 32 + e[None, None, :]
        gl.store(out + at, x.load(layout))

    # KS 8192 (the pool's rows) loads the words straight into LDS; KS 96
    # takes the register path (its 48 words do not fill a 64-word LDS row).
    # Both flag polls: the tagged polls' loop and gl.atomic_poll
    # (Plan.flag_poll_loop).
    @pytest.mark.parametrize("loop", [True, False])
    @pytest.mark.parametrize("ks", [8192, 96])
    @pytest.mark.parametrize("rows", [1, 3, 8])
    def test_word_rows_land_in_lds_as_published(ks, rows, loop):
        """Each LDS row holds its row's published words, the rows past the
        last repeat it, and the words past a row's last are 0."""
        words = ks // 2
        plan = Plan(
            grid=1,
            stages=(Stage("s", 1, 0, reads=("w", "flag")),),
            regions=(("pad", 2), ("w", words // 2), ("flag", 2)),
            rows=rows,
            chain=1,
            external=("w", "flag"),
            flag_poll_loop=loop,
        )
        g = torch.Generator().manual_seed(11)
        published = torch.randint(
            -(2**31), 2**31, (rows, words), dtype=torch.int64, generator=g
        ).to(torch.int32)
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64)
        tag = launch_tag(5, 3)
        as_words = scratch.view(torch.int32)
        for row in range(rows):
            at = 2 * (row * plan.row_pairs + plan.offset("w"))
            as_words[at : at + words] = published[row]
            scratch[row * plan.row_pairs + plan.offset("flag")] = (tag << 32) | 1
        rp = 1 << (rows - 1).bit_length()
        kp = 1 << (ks // 32 - 1).bit_length()
        out = torch.zeros(rp, kp * 32, dtype=torch.bfloat16, device="cuda")
        _word_rows_kernel[(1,)](
            scratch.cuda(),
            torch.full((1,), 5, dtype=torch.int32, device="cuda"),
            out,
            ks,
            rows,
            plan.key,
            num_warps=8,
        )
        want = torch.zeros(rp, kp * 16, dtype=torch.int32)
        want[:, :words] = published[[min(r, rows - 1) for r in range(rp)]]
        assert torch.equal(out.cpu().view(torch.int32), want)

    def test_a_tag_past_bit_31_still_matches():
        # The int32 tag wraps negative after about 2**31 / LAYER_SLOTS steps.
        # The pair holds its 32 bits, so the poll must still match it.
        producers, per, consumers, grid = 64, 64, 128, 256
        scratch = torch.zeros(producers * per, dtype=torch.int64, device="cuda")
        bad = torch.full((grid,), -1, dtype=torch.int32, device="cuda")
        value = (1 << 31) // LAYER_SLOTS
        assert launch_tag(value, 3) >= 1 << 31
        step = torch.full((1,), value, dtype=torch.int32, device="cuda")
        _exchange_kernel[(grid,)](
            scratch,
            step,
            bad,
            producers,
            per,
            consumers,
            Plan(grid=grid, stages=(), regions=(), rows=1, chain=1).key,
            num_warps=8,
        )
        torch.cuda.synchronize()
        assert bad[:consumers].tolist() == [0] * consumers
        assert (int(scratch[0].item()) >> 32) & 0xFFFFFFFF == launch_tag(value, 3)

    def _late_flags_plan(loop):
        # CTA 0 reads, CTAs 1-4 store.
        return Plan(
            grid=5,
            stages=(
                Stage("go", 1, 0, writes=("go",)),
                Stage("store", 4, 1, reads=("go",), writes=("w", "flag")),
                Stage("read", 1, 0, reads=("w", "flag")),
            ),
            regions=(("go", 1), ("w", 128), ("flag", 4)),
            rows=1,
            chain=1,
            # A retry that never finds a late flag traps after about 0.1 s.
            poll_timeout_shift=20,
            flag_poll_loop=loop,
        )

    @gluon.jit
    def _late_flags_kernel(scratch, step_ptr, out, PLAN: gl.constexpr):
        # The reader announces itself, then polls all four flags. Producer p
        # waits for it and then sleeps about p * 15 us before it stores its
        # words and raises its flag, so flags arrive one after another, long
        # after the poll's first loads.
        mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step_ptr, 3), PLAN, None)
        i = gl.arange(0, 64, mailbox.lane_layout(1))
        pid = gl.program_id(0)
        if pid == 0:
            mb.put("go", i * 0, i * 0 + 1, i == 0)
            mb.poll_flags("flag", i % 4)
            gl.barrier()
            for p in gl.static_range(4):
                gl.store(out + p * 64 + i, mb.load_words("w", p * 64 + i))
        else:
            p = pid - 1
            mb.poll("go", i * 0)
            for _ in range(4 * p):
                gl.inline_asm("s_sleep 127")
            mb.store_words("w", p * 64 + i, (p * 64 + i) * 3 + mb.tag)
            mb.raise_flag("flag", p)

    @pytest.mark.parametrize("loop", [True, False], ids=["loop", "atomic_poll"])
    def test_a_flag_poll_waits_for_flags_that_arrive_late(loop):
        """Flags raised long after the poll's first loads end the wait, in
        the tagged polls' loop (Plan.flag_poll_loop) and in gl.atomic_poll:
        a retry reads them again. The second launch finds the first one's
        flags, whose tag is old."""
        plan = _late_flags_plan(loop)
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
        for launch in (5, 6):
            step = torch.full((1,), launch, dtype=torch.int32, device="cuda")
            out = torch.zeros(256, dtype=torch.int32, device="cuda")
            _late_flags_kernel[(plan.grid,)](
                scratch, step, out, plan.key, num_warps=1, **extern_compile_options()
            )
            torch.cuda.synchronize()
            want = torch.arange(256) * 3 + launch_tag(launch, 3)
            assert out.tolist() == want.tolist()

    @gluon.jit
    def _waves_kernel(scratch, step_ptr, out, SPIN: gl.constexpr, PLAN: gl.constexpr):
        # CTA 1 publishes pairs 0 .. 1023. CTA 0's waves below SPIN poll two
        # tensors of them; the other waves point at pairs that no one writes.
        pid = gl.program_id(0)
        tag = mailbox.launch_tag(step_ptr, 3)
        lanes = gl.arange(0, 64 * gl.num_warps(), mailbox.lane_layout(gl.num_warps()))
        if pid == 1:
            mailbox.put(scratch, lanes, lanes * 3 + tag, tag)
            mailbox.put(scratch, 512 + lanes, lanes * 5 + tag, tag)
        else:
            spin = lanes // 64 < SPIN
            first, second = mailbox.poll_many_waves(
                scratch,
                (
                    gl.where(spin, lanes, 2048 + lanes),
                    512 + gl.where(spin, lanes, 2048),
                ),
                tag,
                spin.to(gl.int32),
                PLAN,
            )
            gl.store(out + lanes, first, mask=spin)
            gl.store(out + 512 + lanes, second, mask=spin)

    def test_waves_without_spin_skip_the_poll():
        scratch = torch.zeros(4096, dtype=torch.int64, device="cuda")
        out = torch.full((1024,), -1, dtype=torch.int32, device="cuda")
        step = torch.full((1,), 5, dtype=torch.int32, device="cuda")
        # The waves past 3 would wait for ever on pairs that no CTA writes.
        _waves_kernel[(2,)](
            scratch,
            step,
            out,
            3,
            Plan(grid=2, stages=(), regions=(), rows=1, chain=1).key,
            num_warps=8,
        )
        torch.cuda.synchronize()
        tag = launch_tag(5, 3)
        lanes = torch.arange(192)
        assert out[:192].tolist() == (lanes * 3 + tag).tolist()
        assert out[512:704].tolist() == (lanes * 5 + tag).tolist()
        assert (out[192:512] == -1).all() and (out[704:] == -1).all()

    @gluon.constexpr_function
    def _pair_region(k):
        return f"p{k}"

    @gluon.constexpr_function
    def _mixed_regions(np_, nw):
        return tuple(f"p{k}" for k in range(np_)) + ("z",) * nw

    @gluon.jit
    def _zs_kernel(
        scratch,
        step_ptr,
        values,
        out,
        NP: gl.constexpr,
        NW: gl.constexpr,
        PLAN: gl.constexpr,
    ):
        # Producers 2-3 start once both consumers have announced themselves, so
        # the consumers' first checks find pairs and words still missing.
        # Producer p puts pairs p * 256 .. of each of NP regions and stores
        # word blocks p * NW .. p * NW + NW - 1 of 512; consumer c polls the
        # pairs and words of index c mod 2, both producers', in one spin, then
        # zeroes the words it read.
        pid = gl.program_id(0)
        mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step_ptr, 3), PLAN, None)
        lanes = gl.arange(0, 64 * gl.num_warps(), mailbox.lane_layout(gl.num_warps()))
        two: gl.constexpr = gl.BlockedLayout([2], [64], [gl.num_warps()], [0])
        j = gl.arange(0, 512, two)
        if pid >= 2:
            p = pid - 2
            mb.poll("go", lanes % 2)
            for k in gl.static_range(NP):
                i = p * 256 + lanes
                mb.put(_pair_region(k), i, i * (k + 3) + mb.tag)
            for k in gl.static_range(NW):
                w = (p * NW + k) * 512 + j
                mb.store_zs("z", w, gl.load(values + w))
        else:
            mb.put("go", lanes * 0 + pid, lanes * 0 + 1, lanes == 0)
            indices = ()
            for k in gl.static_range(NP):
                indices += (2 * lanes + pid,)
            for k in gl.static_range(NW):
                indices += (2 * (k * 512 + j) + pid,)
            got = mb.poll_mixed(_mixed_regions(NP, NW), indices)
            at = out + pid * (NP * 256 + NW * 512)
            for k in gl.static_range(NP):
                gl.store(at + k * 256 + lanes, got[k])
            for k in gl.static_range(NW):
                gl.store(at + NP * 256 + k * 512 + j, got[NP + k])
            for k in gl.static_range(NW):
                mb.rearm_zs("z", indices[NP + k])

    # No pair tensor (words alone) to three pair tensors with one word
    # tensor (the asm's four forms), and three word tensors with no pair
    # tensor or one.
    @pytest.mark.parametrize("np_,nw", [(0, 1), (1, 1), (2, 1), (3, 1), (0, 3), (1, 3)])
    def test_zero_sentinel_words_come_back_with_the_pairs_and_rearm(np_, nw):
        """poll_mixed returns every pair's payload and every word's value (all
        ones as SENT_NAN) once all have landed, though their producers start
        after the consumers poll; the readers then zero every word, so the
        next launch's poll waits for that launch's words."""
        plan = _zs_plan()
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
        words = scratch.view(torch.int32)
        z = 2 * plan.offset("z")
        step = torch.zeros(1, dtype=torch.int32, device="cuda")
        g = torch.Generator().manual_seed(17)
        for launch, shift in ((7, 0), (8, 5)):
            values = torch.randint(
                -(2**31), 2**31, (nw * 1024,), dtype=torch.int64, generator=g
            ).to(torch.int32)
            values[shift : shift + len(ZS_VALUES)] = torch.tensor(
                ZS_VALUES, dtype=torch.int64
            ).to(torch.int32)
            out = torch.full(
                (2, np_ * 256 + nw * 512), 0x5A5A5A5A, dtype=torch.int32, device="cuda"
            )
            step.fill_(launch)
            _zs_kernel[(4,)](
                scratch, step, values.cuda(), out, np_, nw, plan.key, num_warps=4
            )
            torch.cuda.synchronize()
            tag, out = launch_tag(launch, 3), out.cpu()
            for c in range(2):
                i = 2 * torch.arange(256) + c
                for k in range(np_):
                    want = (i * (k + 3) + tag).to(torch.int32)
                    assert torch.equal(out[c, k * 256 : (k + 1) * 256], want)
                for k in range(nw):
                    w = 2 * (k * 512 + torch.arange(512)) + c
                    at = np_ * 256 + k * 512
                    assert torch.equal(out[c, at : at + 512], _zs_read(values[w]))
            # Every word the launch stored is zero again, and so is the rest.
            assert not words[z - 64 : z + 2 * 1536].any()

    @gluon.jit
    def _flags_kernel(scratch, step_ptr, out, PLAN: gl.constexpr):
        # CTA 1 stores words and raises the flags of all rows but row 2 at
        # once. CTA 0 polls those flags and copies the words.
        mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step_ptr, 3), PLAN, None)
        lanes = gl.arange(0, 64 * gl.num_warps(), mailbox.lane_layout(gl.num_warps()))
        rows = lanes % 4
        if gl.program_id(0) == 1:
            mb.store_words("words", lanes, lanes * 7 + mb.tag)
            flags = gl.arange(0, 8, mailbox.lane_layout(gl.num_warps()))
            mb.raise_flags_at(
                "ready", mb.row_offset(flags) + 1, (flags < 4) & (flags != 2)
            )
        else:
            mb.poll_flags("ready", mb.row_offset(gl.where(rows == 2, 0, rows)) + 1)
            gl.barrier()
            gl.store(out + lanes, mb.load_words("words", lanes))

    def test_raise_flags_at_publishes_the_masked_rows():
        plan = Plan(
            grid=2,
            stages=(
                Stage("produce", 1, 1, writes=("words", "ready")),
                Stage("consume", 1, 0, reads=("words", "ready")),
            ),
            regions=(("words", 128), ("ready", 2)),
            rows=4,
            chain=1,
        )
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
        out = torch.zeros(256, dtype=torch.int32, device="cuda")
        step = torch.zeros(1, dtype=torch.int32, device="cuda")
        for value in (5, 6):
            step.fill_(value)
            _flags_kernel[(2,)](
                scratch, step, out, plan.key, num_warps=4, **extern_compile_options()
            )
            torch.cuda.synchronize()
            tag = launch_tag(value, 3)
            assert out.tolist() == (torch.arange(256) * 7 + tag).tolist()
            first = plan.offset("ready")
            flags = [
                scratch[first + row * plan.row_pairs :][:2].tolist() for row in range(4)
            ]
            raised, missing = [0, (tag << 32) | 1], [0, 0]
            assert flags == [raised, raised, missing, raised]

    # A poll whose pair never arrives, with a short timeout (11 << 10 ticks
    # of the 100 MHz clock: about 0.1 ms, checked every 64 retries) so that
    # the test is quick. It runs in its own process: the trap ends the
    # process's GPU context.
    _STUCK_POLL = textwrap.dedent("""
        import torch
        from tokenspeed_kernel_amd._triton import gl, gluon
        from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox
        from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan

        @gluon.jit
        def _stuck_kernel(scratch, step_ptr, out, PLAN: gl.constexpr):
            tag = mailbox.launch_tag(step_ptr, 0)
            lanes = gl.arange(
                0, 64 * gl.num_warps(), mailbox.lane_layout(gl.num_warps())
            )
            gl.store(out + lanes, mailbox.poll(scratch, lanes, tag, PLAN))

        scratch = torch.zeros(256, dtype=torch.int64, device="cuda")
        step = torch.zeros(1, dtype=torch.int32, device="cuda")
        out = torch.zeros(256, dtype=torch.int32, device="cuda")
        plan = Plan(grid=1, stages=(), regions=(), rows=1, chain=1,
                    poll_check=64, poll_timeout_shift=10)
        _stuck_kernel[(1,)](scratch, step, out, plan.key, num_warps=4)
        torch.cuda.synchronize()
        print("the poll returned")
        """)

    def _trapped(stderr: str) -> bool:
        """Whether a process's stderr reports a GPU trap. The trap reaches the
        host as a failed launch; some runtimes report it as an illegal memory
        access (hipErrorIllegalAddress). Where the runtime handles GPU
        exceptions itself (with GPU core dumps on), it aborts the queue and
        the process instead."""
        return any(
            m in stderr
            for m in (
                "launch failure",
                "illegal memory access",
                "HSA_STATUS_ERROR_EXCEPTION",
            )
        )

    def test_a_poll_that_never_completes_stops_the_process(tmp_path):
        """Fail-stop: a missing producer makes the poll trap, and the process
        gets a GPU error instead of hanging."""
        script = tmp_path / "stuck_poll.py"  # a JIT function needs a file
        script.write_text(_STUCK_POLL)
        result = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode != 0
        assert "the poll returned" not in result.stdout
        assert _trapped(result.stderr), result.stderr

    # A stuck poll with a record buffer in a file (it outlives the process):
    # region "want" of row 1 carries this launch's tag except pair 37, which
    # holds the step before's. CTA 1 polls row 1 and traps; CTA 0 polls row
    # 0, which is complete, and writes no record.
    _STUCK_RECORD = textwrap.dedent("""
        import sys
        import torch
        from tokenspeed_kernel_amd._triton import gl, gluon
        from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, stuck
        from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (
            Plan,
            Stage,
            launch_tag,
        )

        @gluon.jit
        def _stuck_kernel(scratch, step_ptr, rec, out, PLAN: gl.constexpr):
            mb = mailbox.Mailbox(
                scratch, mailbox.launch_tag(step_ptr, 3), PLAN, None, None, rec
            )
            lanes = gl.arange(
                0, 64 * gl.num_warps(), mailbox.lane_layout(gl.num_warps())
            )
            row = gl.program_id(0)
            gl.store(out + row * 256 + lanes, mb.row(row).poll("want", lanes))

        plan = Plan(
            grid=2,
            stages=(Stage("s", 2, 0, reads=("want",)),),
            regions=(("pad", 5), ("want", 256)),
            rows=2,
            chain=1,
            external=("want",),
            poll_check=64,
            poll_timeout_shift=10,
        )
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
        buf = stuck.stuck_buffer(plan.grid, 4, sys.argv[1], scratch.data_ptr(), 3)
        tag, old = launch_tag(5, 3), launch_tag(4, 3)
        for row in range(2):
            at = row * plan.row_pairs + plan.offset("want")
            scratch[at : at + 256] = (tag << 32) | torch.arange(256, device="cuda")
        at = plan.row_pairs + plan.offset("want") + 37
        scratch[at] = (old << 32) | 0x1234
        step = torch.full((1,), 5, dtype=torch.int32, device="cuda")
        out = torch.zeros(512, dtype=torch.int32, device="cuda")
        _stuck_kernel[(2,)](scratch, step, buf.tensor, out, plan.key, num_warps=4)
        torch.cuda.synchronize()
        print("the poll returned")
        """)

    def test_a_stuck_poll_records_what_it_waited_for(tmp_path):
        """The record names the region, row and pair of the stale pair, the
        launch's tag and the stale one, and only the stuck CTA writes one."""
        script = tmp_path / "stuck_record.py"  # a JIT function needs a file
        script.write_text(_STUCK_RECORD)
        path = tmp_path / "stuck.bin"
        result = subprocess.run(
            [sys.executable, str(script), str(path)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode != 0
        assert "the poll returned" not in result.stdout
        assert _trapped(result.stderr), result.stderr
        plan = Plan(
            grid=2,
            stages=(Stage("s", 2, 0, reads=("want",)),),
            regions=(("pad", 5), ("want", 256)),
            rows=2,
            chain=1,
            external=("want",),
            poll_check=64,
            poll_timeout_shift=10,
        )
        t = stuck.read_file(str(path))
        head = stuck.header(t)
        assert head["rank"] == 3
        recs = stuck.records(t)
        assert [r["cta"] for r in recs] == [1]
        (rec,) = recs
        assert rec["expected"] == launch_tag(5, 3)
        assert rec["observed"] == launch_tag(4, 3)
        assert rec["payload"] == 0x1234
        pair = (rec["address"] - head["scratch_ptr"]) // 8
        assert stuck.locate(plan, pair) == ("want", 1, 37, 0)
        assert stuck.stages_at(plan, 1, "want") == ["s"]
        # The wait ran past the 0.11 ms timeout, by the realtime clock.
        assert rec["trap"] - rec["start"] >= POLL_TIMEOUT_MANTISSA << 10
        (line,) = stuck.decode(t, lambda layer: [plan] if layer == 3 else [])
        assert (
            "rank 3 CTA 1 wave 0: stage s waited for region want row 1 pair 37" in line
        )
        assert "step 4 layer 3" in line and "step 5 layer 3" in line

    # A trap may abort other waves before they record, even with a shared
    # deadline. Run the record that a flag poll writes when it gives up
    # (mailbox._stuck_record, comparing whole pairs) without the poll's
    # trap, then join the waves before the trap, so both completed records
    # are guaranteed to survive.
    _TWO_WAVE_RECORD = textwrap.dedent("""
        import sys
        import torch
        from tokenspeed_kernel_amd._triton import gl, gluon
        from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, stuck, trace
        from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (
            POLL_TIMEOUT_MANTISSA,
        )

        # The tagged polls' bound at poll_timeout_shift 10, in ns.
        TIMEOUT_NS = gl.constexpr((POLL_TIMEOUT_MANTISSA << 10) * trace.TICK_NS)
        FLAG = gl.constexpr((7 << 32) | 1)

        @gluon.constexpr_function
        def _record_asm(outputs, inputs):
            (pair,), (tmp,), (lane,), (mask,), (saved,) = outputs
            (ptr,), (want,), (start,), (now,), (rec,), (slot,) = inputs
            lines = [f"s_mov_b64 {saved}, exec"]
            lines += [f"global_load_dwordx2 {pair}, {ptr}, off sc0 sc1"]
            lines += ["s_waitcnt vmcnt(0)"]
            lines += mailbox._stuck_record(
                [pair], [ptr], tmp, lane, mask, want, start, now, rec, slot, True
            )
            lines += [f"s_mov_b64 exec, {saved}"]
            return "\\n".join(lines)

        @gluon.jit
        def _two_wave_kernel(scratch, rec):
            lanes = gl.arange(0, 128, mailbox.lane_layout(2))
            ptrs = scratch + lanes // 64
            start = trace.now()
            # Wait out the bound, as a poll does before it records.
            gl.atomic_poll(
                ptrs, gl.full((128,), FLAG, gl.int64, lanes.type.layout),
                sem="relaxed", scope="gpu",
                timeout_ns=gl.full((), TIMEOUT_NS, gl.int64),
            )
            now = trace.now()
            gl.inline_asm(
                _record_asm,
                ("=&v", "=&v", "=&s", "=&s", "=&s", "v", "s", "s", "s", "s",
                 "s,~{vcc},~{scc},~{exec}"),
                (ptrs, gl.full((), FLAG, gl.int64), start, now,
                 rec.to(gl.int64, bitcast=True), mailbox._stuck_slot()),
                (ptrs.type.with_element_ty(gl.int64), mailbox._lane_type(2),
                 gl.int32, gl.int64, gl.int64),
                is_pure=False,
            )
            # The record drains its system-scope stores; all waves must
            # finish their records before any wave stops the process.
            gl.barrier()
            mailbox._trap()

        scratch = torch.zeros(2, dtype=torch.int64, device="cuda")
        buf = stuck.stuck_buffer(1, 2, sys.argv[1], scratch.data_ptr(), 0)
        _two_wave_kernel[(1,)](scratch, buf.tensor, num_warps=2)
        torch.cuda.synchronize()
        print("the poll returned")
        """)

    # The same with the record of a gl.atomic_poll flag poll (a plan without
    # flag_poll_loop): mailbox._record_flag_timeout, from its failure bits.
    _TWO_WAVE_ATOMIC_RECORD = textwrap.dedent("""
        import sys
        import torch
        from tokenspeed_kernel_amd._triton import gl, gluon
        from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, stuck, trace
        from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (
            POLL_TIMEOUT_MANTISSA,
        )

        # The tagged polls' bound at poll_timeout_shift 10, in ns.
        TIMEOUT_NS = gl.constexpr((POLL_TIMEOUT_MANTISSA << 10) * trace.TICK_NS)

        @gluon.jit
        def _two_wave_kernel(scratch, rec):
            lanes = gl.arange(0, 128, mailbox.lane_layout(2))
            ptrs = scratch + lanes // 64
            start = trace.now()
            ready = gl.atomic_poll(
                ptrs, gl.full((128,), (7 << 32) | 1, gl.int64, lanes.type.layout),
                sem="relaxed", scope="gpu",
                timeout_ns=gl.full((), TIMEOUT_NS, gl.int64),
            )
            now = trace.now()
            mailbox._record_flag_timeout(
                ptrs, ~ready, gl.full((), 7, gl.int32), start, now, rec
            )
            # The recorder drains system-scope stores; all waves must finish
            # their records before any wave stops the process.
            gl.barrier()
            mailbox._trap()

        scratch = torch.zeros(2, dtype=torch.int64, device="cuda")
        buf = stuck.stuck_buffer(1, 2, sys.argv[1], scratch.data_ptr(), 0)
        _two_wave_kernel[(1,)](scratch, buf.tensor, num_warps=2)
        torch.cuda.synchronize()
        print("the poll returned")
        """)

    @pytest.mark.parametrize("loop", [True, False])
    def test_two_stuck_waves_keep_distinct_records_before_trapping(tmp_path, loop):
        script = tmp_path / "two_wave_record.py"
        script.write_text(_TWO_WAVE_RECORD if loop else _TWO_WAVE_ATOMIC_RECORD)
        path = tmp_path / "two_wave.bin"
        result = subprocess.run(
            [sys.executable, str(script), str(path)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode != 0
        assert "the poll returned" not in result.stdout
        assert _trapped(result.stderr), result.stderr
        t = stuck.read_file(str(path))
        head = stuck.header(t)
        recs = stuck.records(t)
        assert [(r["cta"], r["wave"]) for r in recs] == [(0, 0), (0, 1)]
        assert [(r["address"] - head["scratch_ptr"]) // 8 for r in recs] == [0, 1]
        assert all(r["expected"] == 7 and r["observed"] == 0 for r in recs)
        assert all(r["trap"] > r["start"] for r in recs)

    # Flags have a known payload as well as a tag. The never-raised flag
    # holds the current tag with a zero payload: a poll of the tag alone
    # would pass it.
    _STUCK_FLAG = textwrap.dedent("""
        import sys
        import torch
        from tokenspeed_kernel_amd._triton import gl, gluon
        from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, stuck
        from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (
            Plan,
            Stage,
            launch_tag,
        )

        @gluon.jit
        def _stuck_flag_kernel(scratch, step_ptr, rec, PLAN: gl.constexpr):
            mb = mailbox.Mailbox(
                scratch, mailbox.launch_tag(step_ptr, 3), PLAN, None, None, rec
            )
            layout: gl.constexpr = gl.BlockedLayout([1, 1], [8, 8], [2, 2], [1, 0])
            r = gl.arange(0, 16, gl.SliceLayout(1, layout))[:, None]
            c = gl.arange(0, 32, gl.SliceLayout(0, layout))[None, :]
            mb.row(gl.program_id(0)).poll_flags("flag", r * 32 + c)

        plan = Plan(
            grid=2,
            stages=(Stage("s", 2, 0, reads=("flag",)),),
            regions=(("pad", 5), ("flag", 512)),
            rows=2,
            chain=1,
            external=("flag",),
            poll_timeout_shift=10,
            flag_poll_loop=sys.argv[3] == "loop",
        )
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
        buf = stuck.stuck_buffer(plan.grid, 4, sys.argv[1], scratch.data_ptr(), 3)
        tag = launch_tag(5, 3)
        for row in range(2):
            at = row * plan.row_pairs + plan.offset("flag")
            scratch[at : at + 512] = (tag << 32) | 1
        at = plan.row_pairs + plan.offset("flag") + 37
        scratch[at] = int(sys.argv[2])
        step = torch.full((1,), 5, dtype=torch.int32, device="cuda")
        _stuck_flag_kernel[(2,)](scratch, step, buf.tensor, plan.key, num_warps=4)
        torch.cuda.synchronize()
        print("the poll returned")
        """)

    @pytest.mark.parametrize("loop", [True, False])
    def test_a_flag_that_is_never_raised_stops_and_records(tmp_path, loop):
        """A missing flag traps and records its pair, even if its tag matches,
        in the tagged polls' loop and in gl.atomic_poll."""
        script = tmp_path / "stuck_flag.py"
        script.write_text(_STUCK_FLAG)
        path = tmp_path / "stuck_flag.bin"
        observed = launch_tag(5, 3) << 32
        result = subprocess.run(
            [
                sys.executable,
                str(script),
                str(path),
                str(observed),
                "loop" if loop else "atomic",
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode != 0
        assert "the poll returned" not in result.stdout
        assert _trapped(result.stderr), result.stderr
        plan = Plan(
            grid=2,
            stages=(Stage("s", 2, 0, reads=("flag",)),),
            regions=(("pad", 5), ("flag", 512)),
            rows=2,
            chain=1,
            external=("flag",),
            poll_timeout_shift=10,
            flag_poll_loop=loop,
        )
        t = stuck.read_file(str(path))
        head = stuck.header(t)
        assert head["rank"] == 3
        (rec,) = stuck.records(t)
        assert rec["cta"] == 1
        assert rec["expected"] == launch_tag(5, 3)
        assert rec["observed"] == observed >> 32
        assert rec["payload"] == 0
        pair = (rec["address"] - head["scratch_ptr"]) // 8
        assert stuck.locate(plan, pair) == ("flag", 1, 37, 0)
        assert rec["trap"] - rec["start"] >= POLL_TIMEOUT_MANTISSA << 10

    # A mixed poll whose pair 37 holds the step before's tag ("pair") or
    # whose word 37 is still 0 ("word"), or a poll of words alone whose word
    # 37 is still 0 ("alone"): the other lanes' operands are in.
    _STUCK_MIXED = textwrap.dedent("""
        import sys
        import torch
        from tokenspeed_kernel_amd._triton import gl, gluon
        from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, stuck
        from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (
            Plan,
            Stage,
            launch_tag,
        )

        @gluon.jit
        def _stuck_mixed_kernel(
            scratch, step_ptr, rec, out, PLAN: gl.constexpr, ALONE: gl.constexpr
        ):
            mb = mailbox.Mailbox(
                scratch, mailbox.launch_tag(step_ptr, 3), PLAN, None, None, rec
            )
            lanes = gl.arange(
                0, 64 * gl.num_warps(), mailbox.lane_layout(gl.num_warps())
            )
            if ALONE:
                got = mb.poll_mixed(("z",), (lanes,))
                gl.store(out + lanes, got[0])
            else:
                pair, word = mb.poll_mixed(("want", "z"), (lanes, lanes))
                gl.store(out + lanes, pair ^ word)

        plan = Plan(
            grid=1,
            stages=(Stage("s", 1, 0, reads=("want", "z")),),
            regions=(("pad", 5), ("want", 256)),
            rows=1,
            chain=1,
            external=("want", "z"),
            fixed=(("zpad", 3), ("z", 128)),
            fixed_base=1024,
            poll_check=64,
            poll_timeout_shift=10,
        )
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
        buf = stuck.stuck_buffer(plan.grid, 4, sys.argv[1], scratch.data_ptr(), 3)
        tag = launch_tag(5, 3)
        at = plan.offset("want")
        scratch[at : at + 256] = (tag << 32) | torch.arange(256, device="cuda")
        words = scratch.view(torch.int32)
        z = 2 * plan.offset("z")
        words[z : z + 256] = ~torch.arange(256, dtype=torch.int32, device="cuda")
        if sys.argv[2] in ("word", "alone"):
            words[z + 37] = 0
        else:
            scratch[at + 37] = (launch_tag(4, 3) << 32) | 0x1234
        step = torch.full((1,), 5, dtype=torch.int32, device="cuda")
        out = torch.zeros(256, dtype=torch.int32, device="cuda")
        _stuck_mixed_kernel[(1,)](
            scratch, step, buf.tensor, out, plan.key, sys.argv[2] == "alone",
            num_warps=4,
        )
        torch.cuda.synchronize()
        print("the poll returned")
        """)

    @pytest.mark.parametrize("late", ["word", "pair", "alone"])
    def test_a_stuck_mixed_poll_records_its_late_word_or_pair(tmp_path, late):
        """A mixed poll traps, and its record names the late zero-sentinel
        word (observed 0) or the stale pair, as a tagged poll's does; so
        does a poll of words alone, whose record stages through a VGPR pair
        of its own."""
        script = tmp_path / "stuck_mixed.py"  # a JIT function needs a file
        script.write_text(_STUCK_MIXED)
        path = tmp_path / "stuck_mixed.bin"
        result = subprocess.run(
            [sys.executable, str(script), str(path), late],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode != 0
        assert "the poll returned" not in result.stdout
        assert _trapped(result.stderr), result.stderr
        plan = Plan(
            grid=1,
            stages=(Stage("s", 1, 0, reads=("want", "z")),),
            regions=(("pad", 5), ("want", 256)),
            rows=1,
            chain=1,
            external=("want", "z"),
            fixed=(("zpad", 3), ("z", 128)),
            fixed_base=1024,
            poll_check=64,
            poll_timeout_shift=10,
        )
        t = stuck.read_file(str(path))
        head = stuck.header(t)
        (rec,) = stuck.records(t)
        assert (rec["cta"], rec["wave"]) == (0, 0)
        assert rec["expected"] == launch_tag(5, 3)
        assert rec["trap"] - rec["start"] >= POLL_TIMEOUT_MANTISSA << 10
        (line,) = stuck.decode(t, lambda layer: [plan] if layer == 3 else [])
        offset = rec["address"] - head["scratch_ptr"]
        if late in ("word", "alone"):
            # The thread's first word follows its one pair, if any.
            assert rec["operand"] == (1 if late == "word" else 0)
            assert (rec["observed"], rec["payload"]) == (0, 0)
            assert offset == 8 * plan.offset("z") + 4 * 37
            assert "stage s waited for region z word 37" in line
            assert "saw 0 (not stored in this launch)" in line
        else:
            assert rec["operand"] == 0
            assert rec["observed"] == launch_tag(4, 3)
            assert rec["payload"] == 0x1234
            assert stuck.locate(plan, offset // 8) == ("want", 0, 37, 0)
            assert "stage s waited for region want row 0 pair 37" in line

    # Mailbox.check_parity: a launch fails stop when its peer-region parity
    # repeats the last launch's (the copies must alternate, see Peers).
    def _parity_plan():
        return Plan(
            grid=1,
            stages=(Stage("s", 1, 0),),
            regions=(("pad", 3), ("parity", 1)),
            rows=1,
            chain=1,
        )

    @gluon.jit
    def _parity_kernel(scratch, step_ptr, parity, PLAN: gl.constexpr):
        mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step_ptr, 0), PLAN, None)
        mb.check_parity(parity)

    def test_alternating_launches_pass_the_parity_check():
        plan = _parity_plan()
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
        step = torch.zeros(1, dtype=torch.int32, device="cuda")
        for parity in (0, 1, 0, 1):
            _parity_kernel[(1,)](scratch, step, parity, plan.key, num_warps=4)
            torch.cuda.synchronize()
            # The region keeps the last parity plus one.
            assert int(scratch[plan.offset("parity")]) == parity + 1

    _REPEATED_PARITY = textwrap.dedent("""
        import torch
        from tokenspeed_kernel_amd._triton import gl, gluon
        from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox
        from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Plan, Stage

        @gluon.jit
        def _parity_kernel(scratch, step_ptr, parity, PLAN: gl.constexpr):
            mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step_ptr, 0), PLAN, None)
            mb.check_parity(parity)

        plan = Plan(
            grid=1,
            stages=(Stage("s", 1, 0),),
            regions=(("pad", 3), ("parity", 1)),
            rows=1,
            chain=1,
        )
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
        step = torch.zeros(1, dtype=torch.int32, device="cuda")
        for parity in (1, 1):
            _parity_kernel[(1,)](scratch, step, parity, plan.key, num_warps=4)
            torch.cuda.synchronize()
        print("the repeated parity passed")
        """)

    def test_a_repeated_parity_stops_the_process(tmp_path):
        """Two launches of the same parity in a row trap, as a stuck poll does."""
        script = tmp_path / "repeated_parity.py"  # a JIT function needs a file
        script.write_text(_REPEATED_PARITY)
        result = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode != 0
        assert "the repeated parity passed" not in result.stdout
        assert _trapped(result.stderr), result.stderr

    # The branch-free puts (mailbox.put_branch_free, raise_flag_branch_free,
    # raise_flags_branch_free)
    # against the Mailbox methods they mirror.
    def _branch_free_plan():
        return Plan(
            grid=1,
            stages=(Stage("s", 1, 0, writes=("a", "b", "c", "f")),),
            regions=(("pad", 3), ("a", 256), ("b", 64), ("c", 64), ("f", 4)),
            rows=1,
            chain=1,
        )

    @gluon.jit
    def _branch_free_kernel(
        scratch, step_ptr, BRANCH_FREE: gl.constexpr, PLAN: gl.constexpr
    ):
        # a: a pair a lane, every third lane masked off. b: FP32 payloads that
        # every wave holds (one store a pair). c: a 2-D tensor whose lanes
        # repeat its columns, with a row mask broadcast over the columns.
        # f: a flag, then two more, of which the mask takes one.
        mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step_ptr, 0), PLAN, None)
        nw: gl.constexpr = gl.num_warps()
        i = gl.arange(0, 256, mailbox.lane_layout(nw))
        j = gl.arange(0, 64, gl.BlockedLayout([1], [64], [nw], [0]))
        cl: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [nw, 1], [1, 0])
        row = gl.arange(0, 8, gl.SliceLayout(1, cl))[:, None]
        col = gl.arange(0, 8, gl.SliceLayout(0, cl))[None, :]
        at = row * 8 + col
        row0 = gl.program_id(0)
        if BRANCH_FREE:
            mailbox.put_branch_free(mb, "a", i, i * 3 + 7, (i % 3) != 1)
            mailbox.put_branch_free(mb, "b", j, j.to(gl.float32) * 0.5 - 3.0)
            mailbox.put_branch_free(mb, "c", at, at * 11 - 2, (row < 5) & (col >= 0))
            mailbox.raise_flag_branch_free(mb, "f", 1)
            mailbox.raise_flags_branch_free(mb, "f", (2, 3), (row0 == 1, row0 == 0))
        else:
            mb.put("a", i, i * 3 + 7, (i % 3) != 1)
            mb.put("b", j, j.to(gl.float32) * 0.5 - 3.0)
            mb.put("c", at, at * 11 - 2, (row < 5) & (col >= 0))
            mb.raise_flag("f", 1)
            mb.raise_flags("f", (2, 3), (row0 == 1, row0 == 0))

    def test_branch_free_puts_write_the_pairs_the_mailbox_puts_write():
        """The branch-free puts write the pairs that Mailbox.put, raise_flag
        and raise_flags write, and nothing else: masked-off lanes and flags,
        and lanes that repeat another lane's pair, store nothing."""
        plan = _branch_free_plan()
        step = torch.full((1,), 5, dtype=torch.int32, device="cuda")
        sentinel = 0x5A5A5A5A5A5A5A5A
        got = {}
        for branch_free in (False, True):
            scratch = torch.full(
                (plan.scratch_pairs,), sentinel, dtype=torch.int64, device="cuda"
            )
            # The flags' helpers call _extern.release_wait_vmem.
            _branch_free_kernel[(1,)](
                scratch,
                step,
                branch_free,
                plan.key,
                num_warps=4,
                **extern_compile_options(),
            )
            torch.cuda.synchronize()
            got[branch_free] = scratch.cpu()
        tag = launch_tag(5, 0)

        def pairs(payload):
            word = payload.to(torch.int64) & 0xFFFFFFFF
            return word | (tag << 32)

        want = torch.full((plan.scratch_pairs,), sentinel, dtype=torch.int64)
        i = torch.arange(256)
        i = i[i % 3 != 1]
        want[plan.offset("a") + i] = pairs(i * 3 + 7)
        j = torch.arange(64)
        b = (j.to(torch.float32) * 0.5 - 3.0).view(torch.int32)
        want[plan.offset("b") + j] = pairs(b)
        c = torch.arange(40)
        want[plan.offset("c") + c] = pairs(c * 11 - 2)
        for flag in (1, 3):
            want[plan.offset("f") + flag] = pairs(torch.ones(1, dtype=torch.int32))
        assert torch.equal(got[False], want)
        assert torch.equal(got[True], want)

    @gluon.jit
    def _flags_at_kernel(scratch, step_ptr, PLAN: gl.constexpr):
        # Thread i raises flag i // 4 where i is 2 or 5 above a multiple of
        # 64: threads of every wave, two of them in wave 0.
        mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step_ptr, 0), PLAN, None)
        nw: gl.constexpr = gl.num_warps()
        i = gl.arange(0, 64 * nw, mailbox.lane_layout(nw))
        mb.raise_flags_at("f", i // 4, (i == 2) | (i % 64 == 5))

    def test_raise_flags_at_puts_a_flag_a_masked_thread():
        """Mailbox.raise_flags_at puts the flag pair at each masked thread's
        index, in every wave, and nothing else."""
        plan = Plan(
            grid=1,
            stages=(Stage("s", 1, 0, writes=("f",)),),
            regions=(("pad", 3), ("f", 64)),
            rows=1,
            chain=1,
        )
        step = torch.full((1,), 5, dtype=torch.int32, device="cuda")
        sentinel = 0x5A5A5A5A5A5A5A5A
        scratch = torch.full(
            (plan.scratch_pairs,), sentinel, dtype=torch.int64, device="cuda"
        )
        # The flags' helpers call _extern.release_wait_vmem.
        _flags_at_kernel[(1,)](
            scratch, step, plan.key, num_warps=4, **extern_compile_options()
        )
        torch.cuda.synchronize()
        want = torch.full((plan.scratch_pairs,), sentinel, dtype=torch.int64)
        for thread in (2, 5, 69, 133, 197):
            want[plan.offset("f") + thread // 4] = (launch_tag(5, 0) << 32) | 1
        assert torch.equal(scratch.cpu(), want)

    def _does_not_compile(match, kernel, *args):
        """``kernel`` of ``args``, the last of them a plan, fails to compile
        with ``match`` in its errors."""
        # warmup compiles without launching, so a lost guard fails the test
        # instead of running the kernel.
        with pytest.raises(Exception) as err:
            kernel.warmup(
                *args[:-1],
                args[-1].key,
                grid=(1,),
                num_warps=4,
                **extern_compile_options(),
            )
        chain, e = [], err.value
        while e is not None:
            chain.append(str(e))
            e = e.__cause__ or e.__context__
        if not any(match in m for m in chain):
            pytest.fail(f"no {match!r} in {chain}")

    @gluon.jit
    def _row_view_kernel(
        scratch,
        step_ptr,
        bases,
        OP: gl.constexpr,
        ROW: gl.constexpr,
        PLAN: gl.constexpr,
    ):
        peers = mailbox.load_peers(bases, 0, gl.load(step_ptr) & 1, 2)
        mb = mailbox.Mailbox(
            scratch, mailbox.launch_tag(step_ptr, 0), PLAN, None, peers
        )
        i = gl.arange(0, 256, mailbox.lane_layout(gl.num_warps()))
        if ROW:
            mb = mb.row(1)
        if OP == "store_zs":
            mb.store_zs("z", i, i)
        elif OP == "store_zs_peer":
            mb.store_zs_peer("zp", 1, i, i)
        elif OP == "zs_peer_words":
            mb.store_zs_words(mb.zs_peer_words("zp", 1), i, i)
        elif OP == "poll_mixed":
            mb.store_zs("z", i, mb.poll_mixed(("z",), (i,))[0])
        else:
            mb.rearm_zs("z", i)

    @pytest.mark.parametrize(
        "op", ["store_zs", "store_zs_peer", "zs_peer_words", "poll_mixed", "rearm_zs"]
    )
    def test_a_fixed_region_through_a_row_view_does_not_compile(op):
        """A fixed region has one place for every row; a row view would shift
        it by the row. The same call on the launch's mailbox compiles."""
        plan = Plan(
            grid=1,
            stages=(
                Stage("go", 1, 0, writes=("go",)),
                Stage("store", 1, 0, reads=("go",), writes=("z", "zp")),
                Stage("read", 1, 0, reads=("z", "zp"), clears=("z", "zp")),
            ),
            regions=(("go", 2),),
            rows=2,
            chain=1,
            world=2,
            peers=("go", "zp"),
            fixed=(("z", 128), ("zp", 128)),
            fixed_base=1024,
        )
        args = (
            torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda"),
            torch.full((1,), 5, dtype=torch.int32, device="cuda"),
            torch.zeros(2, dtype=torch.int64, device="cuda"),
            op,
        )
        _does_not_compile("not a row view", _row_view_kernel, *args, True, plan)
        _row_view_kernel.warmup(*args, False, plan.key, grid=(1,), num_warps=4)

    @gluon.jit
    def _format_kernel(
        scratch,
        step_ptr,
        bases,
        OP: gl.constexpr,
        LOCAL: gl.constexpr,
        PEER: gl.constexpr,
        PLAN: gl.constexpr,
    ):
        peers = mailbox.load_peers(bases, 0, gl.load(step_ptr) & 1, 2)
        mb = mailbox.Mailbox(
            scratch, mailbox.launch_tag(step_ptr, 0), PLAN, None, peers
        )
        i = gl.arange(0, 256, mailbox.lane_layout(gl.num_warps()))
        if OP == "store_words":
            mb.store_words(LOCAL, i, i)
        elif OP == "store_words_peer":
            mb.store_words_peer(PEER, 1, i, i)
        elif OP == "load_words":
            mb.store_words("w", i, mb.load_words(LOCAL, i))
        elif OP == "put":
            mb.put(LOCAL, i, i)
        elif OP == "put_peer":
            mb.put_peer(PEER, 1, i, i)
        elif OP == "put_branch_free":
            mailbox.put_branch_free(mb, LOCAL, i, i)
        elif OP == "put_peer_branch_free":
            mailbox.put_peer_branch_free(mb, PEER, 1, i, i)
        elif OP == "poll":
            mb.store_words("w", i, mb.poll(LOCAL, i))
        elif OP == "poll_many":
            mb.store_words("w", i, mb.poll_many(("p", LOCAL), (i, i))[1])
        elif OP == "poll_mixed":
            mb.store_words("w", i, mb.poll_mixed((LOCAL, "z"), (i, i))[0])
        elif OP == "pre_poll":
            mb.pre_poll(LOCAL, i)
        else:
            gl.static_assert(OP == "raise_flag", "an unknown OP")
            mb.raise_flag(LOCAL, 0)

    _WORD_OPS = ("store_words", "store_words_peer", "load_words")
    _PAIR_OPS = (
        "put",
        "put_peer",
        "put_branch_free",
        "put_peer_branch_free",
        "poll",
        "poll_many",
        "poll_mixed",
        "pre_poll",
        "raise_flag",
    )

    @pytest.mark.parametrize("op", _WORD_OPS + _PAIR_OPS)
    def test_a_region_in_another_format_does_not_compile(op):
        """With Plan.words set, plain words go only to the regions that it
        names and tagged pairs only to the others: the same call on a region
        of its own format compiles, and without the declaration (None) both
        do."""
        plan = Plan(
            grid=1,
            stages=(Stage("all", 1, 0, writes=("w", "p", "wp", "pp")),),
            regions=(("w", 128), ("p", 256), ("wp", 128), ("pp", 256)),
            rows=1,
            chain=1,
            world=2,
            peers=("wp", "pp"),
            external=("z",),
            fixed=(("z", 128),),
            fixed_base=4096,
            words=("w", "wp"),
        )
        args = (
            torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda"),
            torch.full((1,), 5, dtype=torch.int32, device="cuda"),
            torch.zeros(2, dtype=torch.int64, device="cuda"),
            op,
        )
        words, pairs = ("w", "wp"), ("p", "pp")
        right, wrong, match = (
            (words, pairs, "does not hold plain words")
            if op in _WORD_OPS
            else (pairs, words, "does not hold tagged pairs")
        )
        _does_not_compile(match, _format_kernel, *args, *wrong, plan)
        options = dict(grid=(1,), num_warps=4, **extern_compile_options())
        _format_kernel.warmup(*args, *right, plan.key, **options)
        unchecked = replace(plan, words=None)
        _format_kernel.warmup(*args, *wrong, unchecked.key, **options)

    @gluon.jit
    def _rearmed_poll_kernel(
        scratch, step_ptr, out, MIXED: gl.constexpr, PLAN: gl.constexpr
    ):
        mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step_ptr, 0), PLAN, None)
        i = gl.arange(0, 256, mailbox.lane_layout(gl.num_warps()))
        if MIXED:
            _, word = mb.poll_mixed(("d", "z"), (i, i))
        else:
            mb.poll("d", i)
            (word,) = mb.poll_mixed(("z",), (i,))
        gl.store(out + i, word)

    @gluon.jit
    def _zero_kernel(scratch, step_ptr, PLAN: gl.constexpr):
        mb = mailbox.Mailbox(scratch, mailbox.launch_tag(step_ptr, 0), PLAN, None)
        mb.rearm_zs("z", gl.arange(0, 256, mailbox.lane_layout(gl.num_warps())))

    def test_zeroing_a_region_that_no_stage_names_does_not_compile():
        """rearm_zs needs a stage that names the region in Stage.rearms or
        Stage.clears, so that the plan has checked its order."""
        reader = Stage("read", 1, 0, reads=("z",))
        plan = Plan(
            grid=1,
            stages=(reader,),
            regions=(),
            rows=1,
            chain=1,
            external=("z",),
            fixed=(("z", 128),),
        )
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
        step = torch.full((1,), 5, dtype=torch.int32, device="cuda")
        _does_not_compile(
            "names the region in rearms or clears", _zero_kernel, scratch, step, plan
        )
        named = replace(plan, stages=(replace(reader, clears=("z",)),))
        _zero_kernel.warmup(scratch, step, named.key, grid=(1,), num_warps=4)

    def test_a_mixed_poll_of_a_rearmed_region_does_not_compile():
        """Pairs that prove a re-arm and the re-armed words in one poll fail
        to compile: a word read before its re-arm would keep the last
        launch's value (``Plan.mixed_pairs``). One poll after the other
        compiles."""
        plan = Plan(
            grid=1,
            stages=(
                Stage("first", 1, 0, writes=("c",), rearms=("z",)),
                Stage("store", 1, 0, reads=("c",), writes=("d", "z")),
                Stage("read", 1, 0, reads=("d", "z")),
            ),
            regions=(("c", 1), ("d", 256)),
            rows=1,
            chain=1,
            world=2,
            peers=("c", "z"),
            fixed=(("z", 128),),
            fixed_base=1024,
        )
        scratch = torch.zeros(plan.scratch_pairs, dtype=torch.int64, device="cuda")
        step = torch.full((1,), 5, dtype=torch.int32, device="cuda")
        out = torch.zeros(256, dtype=torch.int32, device="cuda")
        _does_not_compile(
            "polled on their own", _rearmed_poll_kernel, scratch, step, out, True, plan
        )
        _rearmed_poll_kernel.warmup(
            scratch, step, out, False, plan.key, grid=(1,), num_warps=4
        )

    def test_a_branch_free_put_past_its_reach_does_not_compile():
        """A region whose last pair a branch-free put's descriptor does not
        reach (here 2**28 pairs, one past PUT_RECORD_BYTES) fails at compile
        time instead of dropping that pair's stores."""
        plan = replace(_branch_free_plan(), regions=(("pad", 3), ("a", 2**28),
                       ("b", 64), ("c", 64), ("f", 4)))  # fmt: skip
        assert not plan.put_reach_fits("a")
        scratch = torch.zeros(64, dtype=torch.int64, device="cuda")
        step = torch.full((1,), 5, dtype=torch.int32, device="cuda")
        _does_not_compile(
            "a branch-free put reaches", _branch_free_kernel, scratch, step, True, plan
        )
