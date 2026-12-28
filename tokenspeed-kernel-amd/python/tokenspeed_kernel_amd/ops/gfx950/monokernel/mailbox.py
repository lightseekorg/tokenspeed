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

"""Tagged-pair mailboxes: how monokernel CTAs hand values to each other.

Each 32-bit value that one CTA gives another is an aligned 8-byte pair
``(tag << 32) | payload``. One 64-bit store writes the pair. The tag is unique
per launch (:func:`launch_tag`), so a pair is its own ready flag: the consumer
re-loads it until the tag matches. The protocol needs no flag, fence or
clearing, as long as all launches that share the buffer use one region layout
and each region holds pairs in all of them or plain words in all of them
(``Plan.words`` declares which)
("Mailboxes" in ``README.md``).

Memory rules on gfx950 (coarse-grained VRAM):

* Stores and polls are agent-scope (``sc1``): relaxed ``gpu``-scope atomics.
  The vL1D serves a plain or ``sc0`` load, which can then spin forever on a
  stale line.
* The 64-bit store and load are single-copy atomic, so a pair never mixes an
  old payload with a new tag.
* Only throttled polling is safe. With every thread of every CTA spinning, the
  ``sc1`` load flood starves the producers' stores and the grid livelocks.
  :func:`pre_poll` lets one wave spin on one hint pair per producer before the
  payload :func:`poll`. The poll then usually succeeds on its first load.

Across ranks (a plan of ``world`` > 1 on Iris's symmetric heap), a stage
puts into another rank's copy of a peer region (:meth:`Mailbox.put_peer`):
a system-scope store over the GPU links. A poll of a peer region is
system-scope (``sc0 sc1``), so the local L2 never serves a stale line of
it.

Data under a flag: words that a flag publishes are stored write-through
(:meth:`Mailbox.store_words`, :meth:`Mailbox.store_words_peer`), so the L2
holds nothing dirty that a release would have to write back, and loaded past
the caches (:meth:`Mailbox.load_words`). A plain store under a flag would
need a real release (an L2 write-back), and a plain load could hit a stale L2
line. Data that a later launch reads on another XCD of the same GPU (a
draft's taps: each rank's launch stores them and its draft reads them, from
CTAs on any XCD) follows the same rule: write-through stores, loads past the
caches, since an XCD's L2 does not see another XCD's stores.

Zero-sentinel words (:meth:`Mailbox.store_zs`, :meth:`Mailbox.store_zs_peer`,
:meth:`Mailbox.poll_mixed`, :meth:`Mailbox.rearm_zs`): a 32-bit word that is
its own ready flag, at half a tagged pair's bytes. The producer stores the
value complemented (:func:`zs_enc`: never 0), and a word that reads 0 has not
arrived. "Zero-sentinel words" in ``README.md`` has all of their rules: who
zeroes them and when, and what writers and readers must wait for.

Fail-stop: a poll gives up after about a minute of waiting (the realtime
clock, read every ``Plan.poll_check`` retries only) and executes
``s_trap 2``. The runtime then reports a GPU exception and the process
stops. A deadlock or a missing producer thus stops the server with an error
instead of hanging it.

Stuck-poll record: a mailbox made with a ``stuck`` buffer (``int64
[grid * waves + 1, STUCK_WORDS]``, host-visible) has each poll write, only
when it gives up and before the trap, one record into its wave's slot: the
expected tag, the stale pair as observed and its address, the clock at the
poll's first check and at the trap, the stale operand's index in the poll,
and the record's offset. The host
decodes the region, row and offset from the address and the plan, and the
step and layer from the tag (``stuck.decode``). Without a ``stuck`` buffer
a poll writes nothing.
"""

from __future__ import annotations

from tokenspeed_kernel_amd import _extern
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import LAYER_SLOTS as _SLOTS
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (
    POLL_TIMEOUT_MANTISSA,
    PUT_RECORD_BYTES,
)

LAYER_SLOTS = gl.constexpr(_SLOTS)  # the device copy of plan.LAYER_SLOTS
# int64 words of a wave's stuck-poll record: expected tag, observed pair, stale
# pair address, clock at the first check, clock at the trap, the stale
# operand's index in the poll, the record's byte offset (wave slot * 64), unused.
STUCK_WORDS = 8
STUCK_RECORD_BYTES = gl.constexpr(STUCK_WORDS * 8)  # the device copy
# Zero-sentinel words (zs_enc): all ones, the one value whose complement is
# 0, stores ZS_ONES instead and reads back as SENT_NAN, 0xFFC0FFC0 (a NaN as
# FP32 and in each BF16 half).
SENT_NAN = gl.constexpr(-4128832)  # 0xFFC0FFC0
ZS_ONES = gl.constexpr(4128831)  # 0x003F003F, ~SENT_NAN


@gluon.jit
def launch_tag(step_ptr, layer):
    """This launch's tag: ``step * LAYER_SLOTS + layer + 1`` (wraps at 2**32).

    ``step_ptr`` points at the device step counter that a step's metadata
    kernel advances, so graph replays advance it too.
    """
    return gl.load(step_ptr) * LAYER_SLOTS + layer + 1


@gluon.jit
def count_tag(count):
    """The tag of launch ``count`` (uint32) of a kernel that counts its own
    launches in its own scratch. No layer shares the count, so the tag has no
    layer slots and comes back only after 2**32 - 1 launches."""
    return count + 1


@gluon.jit
def next_count(count):
    """The count (uint32) after ``count``. It skips 2**32 - 1, whose tag would
    be 0, the tag of a pair that was never written."""
    return gl.where(count >= 0xFFFFFFFE, 0, count + 1).to(gl.uint32)


@gluon.jit
def put(scratch, offsets, payload, tag, mask=None):
    """Publish ``payload`` (32-bit values) at pair ``offsets`` of ``scratch``.

    Args:
        scratch: ``int64`` pointer to the mailbox buffer.
        offsets: Pair indices, any distributed layout.
        payload: ``int32``/``uint32``/``float32`` values, layout of ``offsets``.
        tag: This launch's tag.
        mask: Optional lanes to publish.
    """
    _put(scratch + offsets, payload, tag, mask, "gpu")


@gluon.jit
def _put(ptrs, payload, tag, mask, SCOPE: gl.constexpr):
    bits = payload.to(gl.int32, bitcast=True).to(gl.int64) & 0xFFFFFFFF
    pair = (tag.to(gl.int64) << 32) | bits
    gl.atomic_store(ptrs, pair, mask=mask, sem="relaxed", scope=SCOPE)


@gluon.constexpr_function
def _lane_type(num_warps):
    """``int64`` tensor type with exactly one element per thread."""
    return gl.distributed_type(gl.int64, [64 * num_warps], lane_layout(num_warps))


@gluon.constexpr_function
def _poll_constraints(groups, spin=True):
    """Constraints of a poll of ``groups`` index tensors, one per operand
    group (inline_asm repeats each for every element of its group).

    Outputs: every group's pairs, one scratch VGPR pair, one SGPR pair, the
    retry count (one SGPR), the saved EXEC mask (one SGPR pair), the clock at
    the first check (one SGPR pair). Inputs: every group's pointers, the tag,
    the poll check interval and timeout shift (immediates), then the wave's
    "spin" flag. The spin flag is one value per thread, so its entry also
    names the clobbers. A retry reloads only the late pairs' lanes with EXEC
    narrowed, and restores it before every way out, so EXEC is not a
    clobber: one would make the compiler keep the enclosing branches' masks
    in SGPRs around every poll.

    Without ``spin`` (a flag poll: every wave spins) there is no spin flag
    and the last immediate's entry names the clobbers.
    """
    return (
        ("=&v",) * groups
        + ("=&v", "=&s", "=&s", "=&s", "=&s")
        + ("v",) * groups
        + ("s", "n")
        + _poll_tail(spin, "~{vcc},~{scc}")
    )


@gluon.constexpr_function
def _poll_constraints_stuck(groups, spin=True):
    """:func:`_poll_constraints` of a poll that writes a stuck-poll record:
    the record buffer's address and the wave's record offset (SGPR pairs)
    come in before the spin flag, and the record's stores clobber EXEC."""
    return (
        ("=&v",) * groups
        + ("=&v", "=&s", "=&s", "=&s", "=&s")
        + ("v",) * groups
        + ("s", "s", "s", "n")
        + _poll_tail(spin, "~{vcc},~{scc},~{exec}")
    )


@gluon.constexpr_function
def _poll_tail(spin, clobbers):
    """A poll's last constraints: the timeout shift, then the spin flag if
    any; the last of them names ``clobbers``."""
    return ("n", "v," + clobbers) if spin else ("n," + clobbers,)


# Load modifiers of a poll by scope: agent scope bypasses the vL1D; system
# scope also bypasses the L2, which another GPU's stores do not update.
_POLL_CACHE = {"agent": "sc1", "system": "sc0 sc1"}


@gluon.constexpr_function
def _poll_asm_agent(outputs, inputs):
    return _poll_asm(outputs, inputs, _POLL_CACHE["agent"], False)


@gluon.constexpr_function
def _poll_asm_system(outputs, inputs):
    return _poll_asm(outputs, inputs, _POLL_CACHE["system"], False)


@gluon.constexpr_function
def _poll_asm_stuck_agent(outputs, inputs):
    return _poll_asm(outputs, inputs, _POLL_CACHE["agent"], True)


@gluon.constexpr_function
def _poll_asm_stuck_system(outputs, inputs):
    return _poll_asm(outputs, inputs, _POLL_CACHE["system"], True)


# Flag polls (Mailbox.poll_flags): the same loop, comparing whole pairs, on
# every wave (no spin flag).
@gluon.constexpr_function
def _poll_asm_flag_agent(outputs, inputs):
    return _poll_asm(outputs, inputs, _POLL_CACHE["agent"], False, flag=True)


@gluon.constexpr_function
def _poll_asm_flag_system(outputs, inputs):
    return _poll_asm(outputs, inputs, _POLL_CACHE["system"], False, flag=True)


@gluon.constexpr_function
def _poll_asm_flag_stuck_agent(outputs, inputs):
    return _poll_asm(outputs, inputs, _POLL_CACHE["agent"], True, flag=True)


@gluon.constexpr_function
def _poll_asm_flag_stuck_system(outputs, inputs):
    return _poll_asm(outputs, inputs, _POLL_CACHE["system"], True, flag=True)


@gluon.constexpr_function
def _poll_asm(outputs, inputs, cache, stuck, flag=False):
    """One wave-uniform retry loop over all of a thread's pairs.

    All loads issue before one ``vmcnt`` wait. While any lane's tag differs,
    the wave loads again only the pairs whose tag differs: a retry of a
    large poll then carries only the late pairs, and a pair that lands
    during the retry is seen one memory round trip later. The wave traps
    after about a minute of waiting. A wave whose ``spin`` flag is zero skips
    the loop (``pre_poll`` keeps one wave per CTA spinning).

    Every ``Plan.poll_check`` retries the wave reads the realtime clock: the
    first reading starts the wait's clock, a later one past the timeout traps
    (the 64-bit compare runs on the VALU, whose 64-bit add and compare take
    the SGPR pairs whole).

    ``flag``: the pairs are flags, whose payload is known as well as their
    tag: the tag operand is then the whole expected pair, and the checks
    compare whole pairs (a flag with this launch's tag and another payload
    is still late). Every wave spins: there is no spin flag.
    """
    if flag:
        (poll_check,), (timeout_shift,) = inputs[-2:]
        inputs = inputs[:-2]
    else:
        (poll_check,), (timeout_shift,) = inputs[-3:-1]
        inputs = inputs[:-3] + inputs[-1:]
    groups = len(inputs) - (2 if stuck else 0) - (1 if flag else 2)
    pairs = [p for group in outputs[:groups] for p in group]
    ptrs = [p for group in inputs[:groups] for p in group]
    (tmp,), (acc,), (retries,), (save,), (start,) = outputs[groups : groups + 5]
    (tag,) = inputs[groups]
    lines = []
    if not flag:
        # Branch on SCC, not VCCZ: the hardware does not interlock a VALU
        # write of VCC with s_cbranch_vccz. Also, LLVM's hazard recognizer
        # cannot see inside inline asm.
        (spin,) = inputs[-1]
        lines += [
            f"v_cmp_ne_u32 vcc, 0, {spin}",
            "s_cmp_eq_u64 vcc, 0",
            "s_cbranch_scc1 2f",
        ]
    record = []
    if stuck:
        (rec,), (slot,) = inputs[groups + 1], inputs[groups + 2]
        record = _stuck_record(
            pairs, ptrs, tmp, retries, save, tag, start, acc, rec, slot, flag
        )
    operands = [
        (f"global_load_dwordx2 {p}, {a}, off {cache}", _late(p, tag, tmp, flag))
        for p, a in zip(pairs, ptrs)
    ]
    lines += _poll_loop(
        operands, tmp, acc, retries, save, start, poll_check, timeout_shift, record
    )
    return "\n".join(lines)


@gluon.constexpr_function
def _poll_loop(
    operands, tmp, acc, retries, save, start, poll_check, timeout_shift, record
):
    """The lines of every poll's retry loop, for :func:`_poll_asm` and
    :func:`_poll_mixed_asm`. ``operands``: for each, the line that loads it
    and the lines that set VCC on the lanes where it is late. ``record``: the
    lines that write the stuck-poll record before the trap. The loop ends at
    label 2, past the trap."""
    lines = [f"s_mov_b32 {retries}, 0", f"s_mov_b64 {start}, 0"]
    lines += [load for load, _ in operands]
    lines += ["1:", "s_waitcnt vmcnt(0)", f"s_mov_b64 {acc}, 0"]
    for _, late in operands:
        lines += late + [f"s_or_b64 {acc}, {acc}, vcc"]
    lines += [f"s_cmp_eq_u64 {acc}, 0", "s_cbranch_scc1 2f"]
    # Only a retry counts, so a poll that succeeds at once costs nothing more,
    # and only every plan.poll_check-th retry reads the clock.
    lines += [
        f"s_add_u32 {retries}, {retries}, 1",
        f"s_cmp_lt_u32 {retries}, {poll_check}",
        "s_cbranch_scc1 4f",
        f"s_mov_b32 {retries}, 0",
        f"s_memrealtime {acc}",
        "s_waitcnt lgkmcnt(0)",
        f"s_cmp_eq_u64 {start}, 0",
        "s_cbranch_scc0 5f",
        f"s_mov_b64 {start}, {acc}",
        "s_branch 4f",
        "5:",
        f"s_mov_b64 {save}, {POLL_TIMEOUT_MANTISSA}",
        f"s_lshl_b64 {save}, {save}, {timeout_shift}",
        f"v_mov_b64 {tmp}, {start}",
        f"v_lshl_add_u64 {tmp}, {save}, 0, {tmp}",
        f"v_cmp_lt_u64 vcc, {tmp}, {acc}",
        "s_cmp_lg_u64 vcc, 0",
        "s_cbranch_scc1 3f",
        "4:",
        "s_sleep 1",
        f"s_mov_b64 {save}, exec",
    ]
    # Load again the late operands only, each on its late lanes. EXEC returns
    # to the saved mask after each.
    for load, late in operands:
        lines += late + [
            f"s_and_b64 exec, {save}, vcc",
            load,
            f"s_mov_b64 exec, {save}",
        ]
    return lines + ["s_branch 1b", "3:"] + record + ["s_trap 2", "2:"]


@gluon.constexpr_function
def _late(pair, tag, tmp, flag):
    """The lines that set VCC on the lanes whose ``pair`` is late: its tag
    half differs from ``tag``, or with ``flag`` the whole pair differs."""
    if flag:
        return [f"v_cmp_ne_u64 vcc, {tag}, {pair}"]
    return [f"v_lshrrev_b64 {tmp}, 32, {pair}", f"v_cmp_ne_u64 vcc, {tag}, {tmp}"]


@gluon.constexpr_function
def _stuck_record(
    pairs, ptrs, tmp, lane, mask, tag, start, now, rec, slot, flag, failed=None
):
    """The lines that write a stuck poll's record (see the module docstring)
    from the first lane of the first operand whose pair is stale, then wait
    for the stores to land: only the trap branch runs them. ``now`` holds the
    clock of the check that trapped; ``slot`` is the wave's record offset in
    bytes (the kernel scales the slot: v_lshl_add_u64 shifts by 4 at most).
    ``flag``: ``tag`` is a flag's whole expected pair (see :func:`_late`);
    the record keeps its tag half, as for a tagged poll. ``failed``: None,
    or a gl.atomic_poll flag poll's per-pair failure bits, which then tell
    the stale pairs (:func:`_record_flag_timeout`)."""
    operands = []
    for j, (p, a) in enumerate(zip(pairs, ptrs)):
        late = (
            _late(p, tag, tmp, flag)
            if failed is None
            else [f"v_cmp_ne_u32 vcc, 0, {failed[j]}"]
        )
        observed = [f"global_store_dwordx2 {tmp}, {p}, off offset:8 sc0 sc1"]
        operands += [(late, a, observed, p)]
    return _record_lines(operands, tmp, lane, mask, tag, start, now, rec, slot, flag)


@gluon.constexpr_function
def _record_lines(operands, tmp, lane, mask, tag, start, now, rec, slot, flag):
    """The lines of every stuck-poll record (:func:`_stuck_record`,
    :func:`_stuck_record_mixed`). ``operands``: for each, the lines that set
    VCC on the lanes where it is late, its address, the lines that store what
    the poll observed, and a VGPR pair that may then stage the other
    fields."""
    lines = []
    for j, (late, _, _, _) in enumerate(operands):
        lines += late + ["s_cmp_eq_u64 vcc, 0", f"s_cbranch_scc0 {10 + j}f"]
    lines += ["s_branch 9f"]
    for j, (_, a, observed, stage) in enumerate(operands):
        lines += [
            f"{10 + j}:",
            # The late lane alone writes: its operand and address are its own.
            f"s_ff1_i32_b64 {lane}, vcc",
            f"s_lshl_b64 {mask}, 1, {lane}",
            f"s_mov_b64 exec, {mask}",
            f"v_mov_b64 {tmp}, {rec}",
            f"v_lshl_add_u64 {tmp}, {slot}, 0, {tmp}",
        ]
        # X2 and X1 stores have no Table 11 writedata VGPR overwrite hazard.
        lines += observed + [f"global_store_dwordx2 {tmp}, {a}, off offset:16 sc0 sc1"]
        for offset, value in (
            (24, start),
            (32, now),
            (40, str(j)),
            (48, slot),
            (0, tag),
        ):
            # A flag's tag operand is its whole pair: record the tag half.
            if flag and offset == 0:
                lines += [f"v_lshrrev_b64 {stage}, 32, {tag}"]
            else:
                lines += [f"v_mov_b64 {stage}, {value}"]
            lines += [
                f"global_store_dwordx2 {tmp}, {stage}, off offset:{offset} sc0 sc1"
            ]
        lines += ["s_waitcnt vmcnt(0)", "s_branch 9f"]
    return lines + ["9:"]


@gluon.constexpr_function
def _poll_timeout_ns(plan):
    """The compiled plan's tagged-poll time bound, in ns, for flag polls."""
    return (POLL_TIMEOUT_MANTISSA << plan.plan.poll_timeout_shift) * trace.TICK_NS


@gluon.constexpr_function
def _flag_stuck_asm(outputs, inputs):
    pairs, (tmp,), (lane,), (mask,), (saved_exec,) = outputs
    ptrs, failed, (tag,), (start,), (now,), (rec,), (slot,) = inputs
    # Reload once after timeout: atomic_poll returns only success bits.
    lines = [f"s_mov_b64 {saved_exec}, exec"]
    lines += [f"global_load_dwordx2 {p}, {a}, off sc0 sc1" for p, a in zip(pairs, ptrs)]
    lines += ["s_waitcnt vmcnt(0)"]
    lines += _stuck_record(
        pairs, ptrs, tmp, lane, mask, tag, start, now, rec, slot, False, failed
    )
    # _stuck_record narrows EXEC to the recording lane; restore it before _trap.
    lines += [f"s_mov_b64 exec, {saved_exec}"]
    return "\n".join(lines)


@gluon.jit
def _stuck_slot():
    # The wave's record offset in bytes. This layout gives each wave 64
    # consecutive indices, so the value is wave-uniform: the compiler passes
    # it to the asm's SGPR operand without a per-lane copy.
    lanes = gl.arange(0, 64 * gl.num_warps(), lane_layout(gl.num_warps()))
    return (
        gl.program_id(0).to(gl.int64) * gl.num_warps() + lanes // 64
    ) * STUCK_RECORD_BYTES


@gluon.jit
def _record_flag_timeout(ptrs, failed, tag, start, now, stuck):
    # asm: reuse the tagged poll's lane selection and ordered record stores
    # (_stuck_record), so a flag poll writes the same record as a tagged
    # poll. _extern.wave_ballot_i64 could select the lane, but then every
    # kernel that polls flags with a stuck buffer would have to link the
    # extern library, including kernels that poll flags but raise none
    # (see trace.now).
    # Save EXEC separately: _stuck_record narrows it to the recording lane.
    gl.inline_asm(
        _flag_stuck_asm,
        (
            "=&v",
            "=&v",
            "=&s",
            "=&s",
            "=&s",
            "v",
            "v",
            "s",
            "s",
            "s",
            "s",
            "s,~{vcc},~{scc},~{exec}",
        ),
        (
            ptrs,
            failed.to(gl.int32),
            tag.to(gl.int64) & 0xFFFFFFFF,
            start,
            now,
            stuck.to(gl.int64, bitcast=True),
            _stuck_slot(),
        ),
        (
            ptrs.type.with_element_ty(gl.int64),
            _lane_type(gl.num_warps()),
            gl.int32,
            gl.int64,
            gl.int64,
        ),
        is_pure=False,
    )


@gluon.constexpr_function
def _is_tensor(t):
    return isinstance(t, gl.distributed_type)


@gluon.constexpr_function
def _no_buffer(buf):
    """Whether ``buf`` is the "no buffer" ``None`` (plain or constexpr)."""
    return buf is None or (isinstance(buf, gl.constexpr) and buf.value is None)


@gluon.jit
def _trap():
    """The fail-stop of a stuck poll (``s_trap 2``), for a broken invariant."""
    # asm: llvm.trap is noreturn, so the compiler treats the code after it
    # as unreachable and reshapes the surrounding control flow and register
    # allocation; this s_trap returns to the compiler, which keeps the
    # caller's code as written.
    # The dummy SGPR output is there because inline_asm needs a result.
    gl.inline_asm("s_trap 2\ns_mov_b32 $0, 0", "=s", [], gl.int32, is_pure=False)


@gluon.jit
def _spin_all():
    lanes = gl.arange(0, 64 * gl.num_warps(), lane_layout(gl.num_warps()))
    return gl.full_like(lanes, 1)


@gluon.jit
def _payload(pairs):
    return (pairs & 0xFFFFFFFF).to(gl.int32)


@gluon.constexpr_function
def _group_end(first, count):
    return min(first + 4, count)


@gluon.constexpr_function
def _poll_types(offsets, num_warps):
    """Result types of a poll of the index tensors of tuple type
    ``offsets``: their pairs, then the poll's five scratch operands."""
    pairs = [t.with_element_ty(gl.int64) for t in offsets.types]
    return pairs + [_lane_type(num_warps), gl.int64, gl.int32, gl.int64, gl.int64]


@gluon.jit
def _poll_n(
    scratch,
    offsets,
    tag,
    spin,
    SCOPE: gl.constexpr,
    stuck,
    plan: gl.constexpr,
    FLAG: gl.constexpr,
):
    """Spin until every pair at the index tensors ``offsets`` (a tuple, any
    layouts) carries ``tag``, in one round trip. Return the tuple of their
    pairs. Waves whose ``spin`` is zero skip the loop. ``stuck``: None, or
    the stuck-poll record buffer (see the module docstring). ``FLAG``: the
    pairs are flags, so wait for each to hold exactly ``(tag << 32) | 1``,
    on every wave (``spin`` is None)."""
    ptrs = ()
    for k in gl.static_range(len(offsets)):
        ptrs += (scratch + offsets[k],)
    last = (schedule.poll_check(plan), schedule.poll_timeout_shift(plan))
    if not FLAG:
        last += (spin,)
    # The pair's high dword holds the tag's 32 bits and the poll shifts it
    # down zero-extended, so compare with the zero-extended tag. A
    # sign-extended tag never matches once the tag wraps past bit 31. A
    # flag poll compares the whole pair, built as raise_flag builds it.
    want = (tag.to(gl.int64) << 32) | 1 if FLAG else tag.to(gl.int64) & 0xFFFFFFFF
    gl.static_assert(SCOPE == "agent" or SCOPE == "system", "scope: agent or system")
    # The bound travels as immediate operands from PLAN, so it is keyed and
    # the asm callback never depends on mutable module state.
    # asm: one loop over up to four pairs a lane that compares only their
    # tag halves (a flag's whole pair), reloads only the late lanes (one
    # round trip a retry), and exits per wave under its own time bound and
    # stuck record. Data pairs have no known payload, so gl.atomic_poll
    # (whole-value compare) does not apply to them; on flags it reads and
    # waits for the clock on every retry and never sleeps.
    if stuck is None:
        out = gl.inline_asm(
            (
                (_poll_asm_flag_system if SCOPE == "system" else _poll_asm_flag_agent)
                if FLAG
                else (_poll_asm_system if SCOPE == "system" else _poll_asm_agent)
            ),
            _poll_constraints(len(offsets), not FLAG),
            ptrs + (want,) + last,
            _poll_types(offsets.type, gl.num_warps()),
        )
    else:
        out = gl.inline_asm(
            (
                (
                    _poll_asm_flag_stuck_system
                    if SCOPE == "system"
                    else _poll_asm_flag_stuck_agent
                )
                if FLAG
                else (
                    _poll_asm_stuck_system
                    if SCOPE == "system"
                    else _poll_asm_stuck_agent
                )
            ),
            _poll_constraints_stuck(len(offsets), not FLAG),
            ptrs
            + (
                want,
                stuck.to(gl.int64, bitcast=True),
                # The wave's record, in bytes from the buffer's start.
                _stuck_slot(),
            )
            + last,
            _poll_types(offsets.type, gl.num_warps()),
        )
    pairs = ()
    for k in gl.static_range(len(offsets)):
        pairs += (out[k],)
    return pairs


@gluon.jit
def poll(scratch, offsets, tag, plan: gl.constexpr):
    """Spin until every pair at ``offsets`` carries ``tag``. Return the payloads.

    ``plan`` is the compile-time plan key, including the poll bound.
    Every thread polls the pairs that it holds in ``offsets``'s layout. Keep a
    thread's pairs few (about 12) to bound live registers. For few pairs per
    CTA, a direct poll is faster than :func:`pre_poll` first (one round trip
    instead of two). For many pairs, pre-poll to throttle the load flood.

    Returns:
        ``int32`` payloads in ``offsets``'s layout.
    """
    return _payload(
        _poll_n(scratch, (offsets,), tag, _spin_all(), "agent", None, plan, False)[0]
    )


@gluon.jit
def poll_many_waves(scratch, offsets, tag, spin, plan: gl.constexpr):
    """:func:`poll` of a tuple of at most four index tensors (any layouts) in
    one round trip, by the waves whose ``spin`` (one value per thread, in
    :func:`lane_layout`) is non-zero. The other waves skip the loop, and
    their payloads are undefined. Returns the tuple of their payloads."""
    return _poll_many_waves(scratch, offsets, tag, spin, "agent", None, plan)


@gluon.jit
def _poll_many_waves(
    scratch, offsets, tag, spin, SCOPE: gl.constexpr, stuck, plan: gl.constexpr
):
    gl.static_assert(len(offsets) <= 4, "one round trip polls four tensors")
    pairs = _poll_n(scratch, offsets, tag, spin, SCOPE, stuck, plan, False)
    payloads = ()
    for k in gl.static_range(len(offsets)):
        payloads += (_payload(pairs[k]),)
    return payloads


@gluon.jit
def _poll_many(scratch, offsets, tag, SCOPE: gl.constexpr, stuck, plan: gl.constexpr):
    payloads = ()
    for first in gl.static_range(0, len(offsets), 4):
        group = ()
        for k in gl.static_range(first, _group_end(first, len(offsets))):
            group += (offsets[k],)
        pairs = _poll_n(scratch, group, tag, _spin_all(), SCOPE, stuck, plan, False)
        for k in gl.static_range(len(group)):
            payloads += (_payload(pairs[k]),)
    return payloads


@gluon.jit
def zs_enc(w):
    """The zero-sentinel word that carries ``int32`` ``w``: ``~w``, never 0.
    All ones (an FP32 NaN), whose complement is 0, stores ``ZS_ONES`` and
    reads back as ``SENT_NAN``, also a NaN; every other value reads back
    exactly (:func:`zs_dec`)."""
    e = w ^ -1
    return gl.where(e == 0, ZS_ONES, e)


@gluon.jit
def zs_dec(e):
    """The value that zero-sentinel word ``e`` (``int32``, not 0) carries."""
    return e ^ -1


@gluon.constexpr_function
def _poll_mixed_constraints(groups, stuck, stage=False, spin=False):
    """Constraints of a :func:`_poll_mixed` of ``groups`` index tensors:
    those of :func:`_poll_constraints` with every wave spinning (no spin
    flag), so the timeout shift's entry names the clobbers. With ``stuck``
    the record buffer's address and the wave's record offset follow the tag,
    and the record's stores clobber EXEC. With ``stage`` (a stuck record of
    words alone) one more scratch VGPR pair follows the scratch operands.
    With ``spin`` (:func:`_pre_poll_zs`) the wave's spin flag comes last."""
    clobbers = "~{vcc},~{scc},~{exec}" if stuck else "~{vcc},~{scc}"
    return (
        ("=&v",) * groups
        + ("=&v", "=&s", "=&s", "=&s", "=&s")
        + (("=&v",) if stage else ())
        + ("v",) * groups
        + (("s", "s", "s") if stuck else ("s",))
        + ("n",)
        + _poll_tail(spin, clobbers)
    )


@gluon.constexpr_function
def _poll_mixed_types(pairs, words, num_warps, stage=False):
    """Result types of a :func:`_poll_mixed` of the index tensors of tuple
    types ``pairs`` and ``words``: their pairs, their words, then the poll's
    five scratch operands (as :func:`_poll_types`), and with ``stage`` the
    stuck record's VGPR pair."""
    return (
        [t.with_element_ty(gl.int64) for t in pairs.types]
        + [t.with_element_ty(gl.int32) for t in words.types]
        + [_lane_type(num_warps), gl.int64, gl.int32, gl.int64, gl.int64]
        + ([_lane_type(num_warps)] if stage else [])
    )


@gluon.constexpr_function
def _poll_mixed_asm(outputs, inputs, pair_groups, stuck, spin=False):
    """:func:`_poll_loop` over a thread's tagged pairs (the first
    ``pair_groups`` operand groups: ``sc1`` loads, in when the tag half
    matches) and zero-sentinel words (the other groups: ``sc0 sc1`` loads,
    past the L2 that another XCD's store does not update, in when not 0).

    Every wave spins, or with ``spin`` the waves whose spin flag (the last
    input) is not zero. The wave leaves only after a check, made once every
    load has returned, finds all of its lanes' pairs and words in; the
    caller uses the registers that check read. A retry reloads only the
    late lanes of each operand: a pair or word, once in, keeps its value for
    the rest of the launch (one producer store; only its reader zeroes a
    word, after its last use), so a value kept from an earlier try is the
    value a reload would read.
    """
    lines = []
    if spin:
        # As _poll_asm's: branch on SCC, not VCCZ.
        (flag,) = inputs[-1]
        inputs = inputs[:-1]
        lines += [
            f"v_cmp_ne_u32 vcc, 0, {flag}",
            "s_cmp_eq_u64 vcc, 0",
            "s_cbranch_scc1 2f",
        ]
    (poll_check,), (timeout_shift,) = inputs[-2:]
    inputs = inputs[:-2]
    groups = len(inputs) - (3 if stuck else 1)
    pairs = [p for group in outputs[:pair_groups] for p in group]
    words = [w for group in outputs[pair_groups:groups] for w in group]
    pair_ptrs = [a for group in inputs[:pair_groups] for a in group]
    word_ptrs = [a for group in inputs[pair_groups:groups] for a in group]
    (tmp,), (acc,), (retries,), (save,), (start,) = outputs[groups : groups + 5]
    (tag,) = inputs[groups]
    pair_cache, word_cache = _POLL_CACHE["agent"], _POLL_CACHE["system"]
    record = []
    if stuck:
        (rec,), (slot,) = inputs[groups + 1], inputs[groups + 2]
        # The first pair's registers stage the record's fields; a poll of
        # words alone has a VGPR pair of its own for them.
        stage = pairs[0] if pairs else outputs[groups + 5][0]
        record = _stuck_record_mixed(
            pairs, pair_ptrs, words, word_ptrs, tmp, retries, save, tag, start,
            acc, rec, slot, stage,
        )  # fmt: skip
    operands = [
        (f"global_load_dwordx2 {p}, {a}, off {pair_cache}", _late(p, tag, tmp, False))
        for p, a in zip(pairs, pair_ptrs)
    ]
    operands += [
        (f"global_load_dword {w}, {a}, off {word_cache}", _late_word(w))
        for w, a in zip(words, word_ptrs)
    ]
    return "\n".join(
        lines
        + _poll_loop(
            operands, tmp, acc, retries, save, start, poll_check, timeout_shift, record
        )
    )


@gluon.constexpr_function
def _late_word(word):
    """The lines that set VCC on the lanes whose zero-sentinel ``word`` has
    not arrived."""
    return [f"v_cmp_eq_u32 vcc, 0, {word}"]


@gluon.constexpr_function
def _stuck_record_mixed(
    pairs,
    pair_ptrs,
    words,
    word_ptrs,
    tmp,
    lane,
    mask,
    tag,
    start,
    now,
    rec,
    slot,
    stage,
):
    """The lines of :func:`_stuck_record` for a :func:`_poll_mixed`: the
    first lane of its first late operand, a pair or a word, writes the
    record. A word's record holds the word as observed (0, so both halves of
    the observed pair are 0) and the word's address; the expected tag is the
    launch's, which is never 0 (an empty record's is). ``stage``, a VGPR
    pair (the first pair's registers when the poll has pairs), stages the
    other fields."""
    operands = [
        (
            _late(p, tag, tmp, False),
            a,
            [f"global_store_dwordx2 {tmp}, {p}, off offset:8 sc0 sc1"],
            stage,
        )
        for p, a in zip(pairs, pair_ptrs)
    ]
    operands += [
        (
            _late_word(w),
            a,
            [
                f"global_store_dword {tmp}, {w}, off offset:8 sc0 sc1",
                f"global_store_dword {tmp}, {w}, off offset:12 sc0 sc1",
            ],
            stage,
        )
        for w, a in zip(words, word_ptrs)
    ]
    return _record_lines(operands, tmp, lane, mask, tag, start, now, rec, slot, False)


@gluon.constexpr_function
def _poll_mixed_asm_0(outputs, inputs):
    return _poll_mixed_asm(outputs, inputs, 0, False)


@gluon.constexpr_function
def _poll_mixed_asm_1(outputs, inputs):
    return _poll_mixed_asm(outputs, inputs, 1, False)


@gluon.constexpr_function
def _poll_mixed_asm_2(outputs, inputs):
    return _poll_mixed_asm(outputs, inputs, 2, False)


@gluon.constexpr_function
def _poll_mixed_asm_3(outputs, inputs):
    return _poll_mixed_asm(outputs, inputs, 3, False)


@gluon.constexpr_function
def _poll_mixed_asm_stuck_0(outputs, inputs):
    return _poll_mixed_asm(outputs, inputs, 0, True)


@gluon.constexpr_function
def _poll_mixed_asm_stuck_1(outputs, inputs):
    return _poll_mixed_asm(outputs, inputs, 1, True)


@gluon.constexpr_function
def _poll_mixed_asm_stuck_2(outputs, inputs):
    return _poll_mixed_asm(outputs, inputs, 2, True)


@gluon.constexpr_function
def _poll_mixed_asm_stuck_3(outputs, inputs):
    return _poll_mixed_asm(outputs, inputs, 3, True)


@gluon.constexpr_function
def _poll_words_asm_spin(outputs, inputs):
    return _poll_mixed_asm(outputs, inputs, 0, False, True)


@gluon.constexpr_function
def _poll_words_asm_stuck_spin(outputs, inputs):
    return _poll_mixed_asm(outputs, inputs, 0, True, True)


@gluon.jit
def _pre_poll_zs(scratch, words, tag, stuck, plan: gl.constexpr):
    """Wave 0 spins until the zero-sentinel words at ``words`` (word offsets
    from ``scratch``, in :func:`lane_layout`) are not 0, then the CTA waits
    at a barrier: :func:`_pre_poll` for words."""
    lanes = gl.arange(0, 64 * gl.num_warps(), lane_layout(gl.num_warps()))
    spin = (lanes < 64).to(gl.int32)
    ptr = scratch.to(gl.pointer_type(gl.int32), bitcast=True) + words
    tag64 = tag.to(gl.int64) & 0xFFFFFFFF
    pairs = ()
    held = (words,)
    if stuck is None:
        gl.inline_asm(
            _poll_words_asm_spin,
            _poll_mixed_constraints(1, False, False, True),
            (
                ptr,
                tag64,
                schedule.poll_check(plan),
                schedule.poll_timeout_shift(plan),
                spin,
            ),
            _poll_mixed_types(pairs.type, held.type, gl.num_warps()),
            is_pure=False,
        )
    else:
        gl.inline_asm(
            _poll_words_asm_stuck_spin,
            _poll_mixed_constraints(1, True, True, True),
            (
                ptr,
                tag64,
                stuck.to(gl.int64, bitcast=True),
                _stuck_slot(),
                schedule.poll_check(plan),
                schedule.poll_timeout_shift(plan),
                spin,
            ),
            _poll_mixed_types(pairs.type, held.type, gl.num_warps(), True),
            is_pure=False,
        )
    gl.barrier()


@gluon.jit
def _poll_mixed(scratch, pairs, words, tag, stuck, plan: gl.constexpr):
    """Spin until every pair at the index tensors ``pairs`` (pair offsets
    from ``scratch``) carries ``tag`` and every zero-sentinel word at
    ``words`` (word offsets from ``scratch``) is not 0: one round trip once
    they are in. Every wave spins. Returns the pairs, then the words, as the
    check that found them all in read them. ``stuck``: None, or the
    stuck-poll record buffer."""
    gl.static_assert(len(words) >= 1, "a poll of pairs alone is _poll_n")
    gl.static_assert(len(pairs) + len(words) <= 4, "one round trip polls four tensors")
    ptrs = ()
    for k in gl.static_range(len(pairs)):
        ptrs += (scratch + pairs[k],)
    word_base = scratch.to(gl.pointer_type(gl.int32), bitcast=True)
    for k in gl.static_range(len(words)):
        ptrs += (word_base + words[k],)
    # asm: one loop over a thread's tagged pairs and zero-sentinel words that
    # tests each kind its own way (the tag half against the tag, the word
    # against 0), reloads only the late lanes (one round trip a retry), and
    # exits per wave under its own time bound and stuck record. A word's
    # value is not known, so gl.atomic_poll (wait for one whole value) does
    # not apply, and Gluon has no volatile load that a loop keeps.
    if stuck is None:
        out = gl.inline_asm(
            (
                _poll_mixed_asm_0
                if len(pairs) == 0
                else (
                    _poll_mixed_asm_1
                    if len(pairs) == 1
                    else (_poll_mixed_asm_2 if len(pairs) == 2 else _poll_mixed_asm_3)
                )
            ),
            _poll_mixed_constraints(len(ptrs), False),
            ptrs
            + (
                tag.to(gl.int64) & 0xFFFFFFFF,
                schedule.poll_check(plan),
                schedule.poll_timeout_shift(plan),
            ),
            _poll_mixed_types(pairs.type, words.type, gl.num_warps()),
            is_pure=False,
        )
    else:
        out = gl.inline_asm(
            (
                _poll_mixed_asm_stuck_0
                if len(pairs) == 0
                else (
                    _poll_mixed_asm_stuck_1
                    if len(pairs) == 1
                    else (
                        _poll_mixed_asm_stuck_2
                        if len(pairs) == 2
                        else _poll_mixed_asm_stuck_3
                    )
                )
            ),
            _poll_mixed_constraints(len(ptrs), True, len(pairs) == 0),
            ptrs
            + (
                tag.to(gl.int64) & 0xFFFFFFFF,
                stuck.to(gl.int64, bitcast=True),
                # The wave's record, in bytes from the buffer's start.
                _stuck_slot(),
                schedule.poll_check(plan),
                schedule.poll_timeout_shift(plan),
            ),
            _poll_mixed_types(pairs.type, words.type, gl.num_warps(), len(pairs) == 0),
            is_pure=False,
        )
    got = ()
    for k in gl.static_range(len(ptrs)):
        got += (out[k],)
    return got


@gluon.constexpr_function
def _leading_pairs(plan, regions):
    """How many of ``regions`` (a :meth:`Mailbox.poll_mixed`'s) are pair
    regions. Fails to compile for a mix that ``Plan.mixed_pairs`` refuses."""
    return plan.plan.mixed_pairs(regions)


@gluon.constexpr_function
def _per_row(regions, rows):
    """``regions`` repeated once per row."""
    return tuple(regions) * rows


@gluon.jit
def _row_indices(indices, ROWS: gl.constexpr, plan: gl.constexpr):
    """``indices`` shifted to each row, rows major."""
    out = ()
    for r in gl.static_range(ROWS):
        for k in gl.static_range(len(indices)):
            out += (indices[k] + r * schedule.row_pairs(plan),)
    return out


@gluon.jit
def pre_poll(scratch, hints, tag, plan: gl.constexpr):
    """Wave 0 spins on ``hints`` (one pair per producer), then the CTA waits at a
    barrier.

    A throttle only: :func:`poll` still checks every payload pair afterwards.
    Every thread must call it.

    Args:
        hints: Pair indices in the one-element-per-thread layout of
            :func:`lane_layout`. The function ignores the lanes of waves
            other than 0.
        plan: Compile-time plan key, including the poll bound.
    """
    _pre_poll(scratch, hints, tag, "agent", None, plan)


@gluon.jit
def _pre_poll(scratch, hints, tag, SCOPE: gl.constexpr, stuck, plan: gl.constexpr):
    lanes = gl.arange(0, 64 * gl.num_warps(), lane_layout(gl.num_warps()))
    _poll_n(
        scratch, (hints,), tag, (lanes < 64).to(gl.int32), SCOPE, stuck, plan, False
    )
    gl.barrier()


@gluon.constexpr_function
def _numel(shape):
    n = 1
    for d in shape:
        n *= int(d)
    return n


@gluon.constexpr_function
def _wave_layout(n, num_warps):
    """``[n]`` held whole by every wave (``n / 64`` a lane, at least one)."""
    per = max(int(n) // 64, 1)
    return gl.SliceLayout(
        0, gl.BlockedLayout([1, per], [1, 64], [int(num_warps), 1], [1, 0])
    )


@gluon.constexpr_function
def lane_layout(num_warps):
    """One-element-per-thread 1-D layout: thread ``i`` holds element ``i``."""
    return gl.BlockedLayout([1], [64], [num_warps], [0])


@aggregate
class Peers:
    """A rank's view of the other ranks of a plan of ``world`` > 1.

    The mailbox buffer sits on Iris's symmetric heap, so a region has the
    same offset on every rank. ``deltas`` holds, for every rank, its heap
    base minus this rank's: :meth:`Peers.load` reads the bases once per
    launch (``IrisGroup.bases``), so a put to another rank needs no load.
    ``parity`` (0 or 1) selects this launch's copy of every peer region (a
    fixed peer region has one): it must alternate from one launch to the
    next on every rank.
    """

    deltas: gl.tensor
    parity: gl.tensor

    @gluon.constexpr_function
    def __init__(self, deltas, parity):
        self.deltas = deltas
        self.parity = parity

    @gluon.jit
    def translate(self, ptrs, peer):
        """``ptrs`` (on this rank's heap) as seen on rank ``peer``'s heap."""
        i = gl.arange(0, self.deltas.shape[0], self.deltas.type.layout)
        delta = gl.sum(gl.where(i == peer, self.deltas, 0), axis=0)
        # In elements: the heap bases are 16-byte aligned, so the pointer
        # keeps its alignment (16-byte accesses; a peer store a lane of 4
        # bytes runs at a quarter of the links' rate).
        EB: gl.constexpr = ptrs.dtype.element_ty.primitive_bitwidth // 8
        return ptrs + gl.multiple_of(delta // EB, 16 // EB)

    @gluon.jit
    def translate_lanes(self, ptrs, peers):
        """``ptrs`` (on this rank's heap), each as seen on the rank in
        ``peers`` (a tensor like ``ptrs``; values past the group map to the
        last rank)."""
        i = gl.arange(0, self.deltas.shape[0], self.deltas.type.layout)
        delta = gl.zeros(ptrs.shape, gl.int64, ptrs.type.layout)
        for p in gl.static_range(self.deltas.shape[0]):
            d = gl.sum(gl.where(i == p, self.deltas, 0), axis=0)
            delta = gl.where(gl.minimum(peers, self.deltas.shape[0] - 1) == p, d, delta)
        EB: gl.constexpr = ptrs.dtype.element_ty.primitive_bitwidth // 8
        return ptrs + delta // EB


@gluon.jit
def load_peers(bases, rank: gl.constexpr, parity, WORLD: gl.constexpr):
    """:class:`Peers` from the ``int64 [WORLD]`` heap bases of the group."""
    layout: gl.constexpr = gl.BlockedLayout([WORLD], [64], [gl.num_warps()], [0])
    b = gl.load(bases + gl.arange(0, WORLD, layout))
    return Peers(b - gl.load(bases + rank), parity)


@gluon.constexpr_function
def _scope(plan, region):
    return "system" if plan.plan.is_peer(region) else "agent"


@gluon.constexpr_function
def _scopes(plan, regions):
    peer = any(plan.plan.is_peer(region) for region in regions)
    return "system" if peer else "agent"


# ``plan`` below is a ``PlanKey`` (see plan.py).
@aggregate
class Mailbox:
    """A launch's mailbox buffer, tag, plan, optional LDS stamp table
    (``trace.allocate``), for a plan of ``world`` > 1 its :class:`Peers`, and
    an optional stuck-poll record buffer (see the module docstring).

    A caller addresses a region by name, with pair indices relative to the
    region's row 0. :meth:`row` gives the view of another row, so a
    stage written for one row serves any row through that view. A fixed
    region does not move with the rows: only the launch's mailbox, not a
    :meth:`row` view (``row_view``), addresses it.
    """

    scratch: gl.tensor
    tag: gl.tensor
    plan: gl.constexpr
    trace: gl.shared_memory_descriptor | gl.constexpr
    peers: Peers | gl.constexpr
    stuck: gl.tensor | gl.constexpr
    row_view: gl.constexpr

    @gluon.constexpr_function
    def __init__(
        self, scratch, tag, plan, trace_table, peers=None, stuck=None, row_view=False
    ):
        self.scratch = scratch
        self.tag = tag
        self.plan = gl.constexpr(plan)
        self.trace = gl.constexpr(None) if trace.disabled(trace_table) else trace_table
        self.peers = gl.constexpr(None) if peers is None else peers
        self.stuck = gl.constexpr(None) if _no_buffer(stuck) else stuck
        self.row_view = gl.constexpr(row_view)

    @gluon.jit
    def row_offset(self, row):
        """Pair offset of row ``row``'s copy of every region (any
        tensor of rows). Rows past the launch's rows are padding: they map to
        its last row, which a poll may read. A put must mask them."""
        return gl.minimum(row, schedule.rows(self.plan) - 1) * schedule.row_pairs(
            self.plan
        )

    @gluon.jit
    def row(self, row):
        """This mailbox as seen by row ``row``: every region index
        addresses that row's copy of the region. The view does not compile
        with a fixed region, whose place it would shift."""
        return Mailbox(
            self.scratch + row * schedule.row_pairs(self.plan),
            self.tag,
            self.plan,
            self.trace,
            self.peers,
            self.stuck,
            True,
        )

    @gluon.jit
    def _check_fixed(self):
        """A fixed region is addressed from the launch's mailbox: a row
        view's ``scratch`` starts at the row."""
        gl.static_assert(
            not self.row_view,
            "a fixed region does not move with the rows: use the launch's "
            "mailbox, not a row view",
        )

    @gluon.jit
    def check_parity(self, parity):
        """Fail-stop (``s_trap 2``) unless ``parity`` differs from the last
        launch's on this rank: the peer regions' copy must alternate from one
        launch to the next (:class:`Peers`). The plan's one-pair region
        ``parity`` keeps it (plus one; 0: no launch yet). Call it from CTA 0
        before any put. It costs CTA 0 a load, a barrier and a store before
        the launch's first put, so callers whose launches alternate by
        construction (serving) leave it off; tests and benches turn it on."""
        at = self.scratch + schedule.region(self.plan, "parity")
        prev = gl.load(at)
        # Every wave reads the last launch's value before any wave writes
        # this launch's.
        gl.barrier()
        if prev == parity + 1:
            _trap()
        # prev * 0: an int64 value whether ``parity`` is a tensor or a
        # specialized constant.
        gl.store(at, prev * 0 + parity + 1)

    @gluon.jit
    def stamp(self, stage: gl.constexpr, point: gl.constexpr):
        """Trace ``point`` of ``stage`` for this CTA (see ``trace.py``)."""
        trace.stamp(self.trace, schedule.stage_event(self.plan, stage, point))

    @gluon.jit
    def _base(self, region: gl.constexpr):
        """Pair offset of ``region`` in this launch: its copy by parity for a
        peer region, the one copy of a fixed region (a fixed peer region
        too)."""
        if schedule.is_fixed(self.plan, region):
            self._check_fixed()
            return schedule.region(self.plan, region)
        elif schedule.is_peer(self.plan, region):
            return schedule.region(self.plan, region) + self.peers.parity * (
                schedule.peer_copy(self.plan, region)
            )
        else:
            return schedule.region(self.plan, region)

    @gluon.jit
    def _pair_base(self, region: gl.constexpr):
        """:meth:`_base` for an access to ``region``'s tagged pairs (flags
        too): it does not compile on a region of another format."""
        gl.static_assert(
            schedule.may_hold(self.plan, region, "pairs"),
            "the region does not hold tagged pairs (Plan.words, Plan.fixed)",
        )
        return self._base(region)

    @gluon.jit
    def _check_words(self, region: gl.constexpr):
        """``region`` holds plain words, if the plan declares its format."""
        gl.static_assert(
            schedule.may_hold(self.plan, region, "words"),
            "the region does not hold plain words: name it in Plan.words",
        )

    @gluon.jit
    def put(self, region: gl.constexpr, index, payload, mask=None):
        """Publish ``payload`` at ``index`` of this rank's copy of ``region``."""
        _put(
            self.scratch + self._pair_base(region) + index,
            payload,
            self.tag,
            mask,
            "sys" if schedule.is_peer(self.plan, region) else "gpu",
        )

    @gluon.jit
    def _check_world(self):
        """The :class:`Peers` cover the plan's ranks (``load_peers``'s
        ``WORLD`` is ``Plan.world``)."""
        gl.static_assert(
            self.peers.deltas.shape[0] == schedule.world(self.plan),
            "load_peers WORLD must equal the plan's world",
        )

    @gluon.jit
    def put_peer(self, region: gl.constexpr, peer, index, payload, mask=None):
        """Publish ``payload`` at ``index`` of rank ``peer``'s copy of peer
        region ``region`` (a system-scope store; ``peer`` may be this rank)."""
        gl.static_assert(
            schedule.is_peer(self.plan, region), "put_peer needs a peer region"
        )
        gl.static_assert(
            not schedule.is_fixed(self.plan, region),
            "a fixed peer region has one copy: use store_zs_peer",
        )
        self._check_world()
        ptrs = self.peers.translate(
            self.scratch + self._pair_base(region) + index, peer
        )
        _put(ptrs, payload, self.tag, mask, "sys")

    @gluon.jit
    def put_lanes(self, region: gl.constexpr, peers, index, payload, mask=None):
        """:meth:`put_peer` with a rank a value: ``payload[i]`` to rank
        ``peers[i]``'s copy (``peers`` a tensor like ``index``)."""
        gl.static_assert(
            schedule.is_peer(self.plan, region), "put_lanes needs a peer region"
        )
        self._check_world()
        ptrs = self.peers.translate_lanes(
            self.scratch + self._base(region) + index, peers
        )
        _put(ptrs, payload, self.tag, mask, "sys")

    @gluon.jit
    def _words(self, region: gl.constexpr):
        """``int32`` base pointer of this rank's copy of ``region``'s 32-bit
        words (a region of ``n`` pairs holds ``2 n`` words)."""
        return (self.scratch + self._base(region)).to(
            gl.pointer_type(gl.int32), bitcast=True
        )

    @gluon.jit
    def store_words(self, region: gl.constexpr, index, values, mask=None):
        """Store 32-bit ``values`` at word ``index`` of ``region`` without
        tags, for a producer that writes many values and one flag
        (:meth:`raise_flag`) instead of a tagged pair each.

        The stores are vector buffer stores that write through to memory
        (``sc0 sc1``), so a consumer on another XCD reads them past its L2
        after it sees the flag (:meth:`load_words`). Word indices count
        from row 0's copy: row ``r``'s copy starts at word
        ``2 * row_offset(r)``."""
        gl.static_assert(
            not schedule.is_peer(self.plan, region),
            "store_words is local: use store_words_peer",
        )
        self._check_words(region)
        gl.amd.cdna4.buffer_store(
            values.to(gl.int32, bitcast=True),
            self._words(region),
            index,
            mask=mask,
            cache=".wt",
        )

    @gluon.jit
    def raise_flag(self, region: gl.constexpr, index):
        """Publish the CTA's earlier :meth:`store_words` with the flag pair
        ``index`` of ``region``: every wave waits for its stores to land (on
        gfx9 ``vmcnt`` counts stores), the CTA meets at a barrier, then one
        thread puts the pair. A consumer polls the flag, then loads the
        words."""
        gl.static_assert(
            not schedule.is_peer(self.plan, region),
            "raise_flag is local: use raise_flag_peers",
        )
        # Wait for this wave's stores before the CTA publishes the flag.
        _extern.release_wait_vmem()
        gl.barrier()
        lanes = gl.arange(0, 64 * gl.num_warps(), lane_layout(gl.num_warps()))
        _put(
            self.scratch + self._pair_base(region) + index + lanes * 0,
            gl.full(lanes.shape, 1, gl.int32, lanes.type.layout),
            self.tag,
            lanes == 0,
            "gpu",
        )

    @gluon.jit
    def raise_flags(self, region: gl.constexpr, indices, mask):
        """:meth:`raise_flag` for several flags at once: the pairs
        ``indices[i]`` (scalars) of ``region`` where ``mask[i]``."""
        gl.static_assert(
            not schedule.is_peer(self.plan, region),
            "raise_flags is local: use raise_flag_peers",
        )
        _extern.release_wait_vmem()
        gl.barrier()
        lanes = gl.arange(0, 64 * gl.num_warps(), lane_layout(gl.num_warps()))
        for i in gl.static_range(len(indices)):
            _put(
                self.scratch + self._pair_base(region) + indices[i] + lanes * 0,
                gl.full(lanes.shape, 1, gl.int32, lanes.type.layout),
                self.tag,
                (lanes == 0) & mask[i],
                "gpu",
            )

    @gluon.jit
    def raise_flags_at(self, region: gl.constexpr, indices, mask):
        """Publish a tensor of local flags after this CTA's bulk stores."""
        gl.static_assert(not schedule.is_peer(self.plan, region))
        _extern.release_wait_vmem()
        gl.barrier()
        values = gl.full(indices.shape, 1, gl.int32, indices.type.layout)
        self.put(region, indices, values, mask)

    @gluon.jit
    def store_words_peer(self, region: gl.constexpr, peer, index, values, mask=None):
        """:meth:`store_words` into rank ``peer``'s copy of peer region
        ``region`` (``peer`` may be this rank), published with
        :meth:`raise_flag_peers`. The write-through stores cross the links
        to the peer's memory; ``vmcnt`` counts them until they land there."""
        gl.static_assert(
            schedule.is_peer(self.plan, region), "store_words_peer needs a peer region"
        )
        gl.static_assert(
            not schedule.is_fixed(self.plan, region),
            "a fixed peer region has one copy: use store_zs_peer",
        )
        self._check_words(region)
        self._check_world()
        base = self.peers.translate(self._words(region), peer)
        gl.amd.cdna4.buffer_store(
            values.to(gl.int32, bitcast=True), base, index, mask=mask, cache=".wt"
        )

    @gluon.jit
    def raise_flag_peers(self, region: gl.constexpr, index):
        """Publish the CTA's earlier :meth:`store_words_peer` with the flag
        pair ``index`` of every rank's copy of peer region ``region``: every
        wave waits for its stores to land (``vmcnt`` counts stores on gfx9,
        remote ones until the peer's memory acknowledges them), the CTA
        meets at a barrier, then thread ``p`` puts rank ``p``'s flag at
        system scope."""
        gl.static_assert(
            schedule.is_flag(self.plan, region),
            "raise_flag_peers needs a peer region declared in Plan.flags",
        )
        self._check_world()
        # Wait for this wave's peer stores before the CTA publishes the flags.
        _extern.release_wait_vmem()
        gl.barrier()
        W: gl.constexpr = schedule.world(self.plan)
        lanes = gl.arange(0, 64 * gl.num_warps(), lane_layout(gl.num_warps()))
        ptrs = self.peers.translate_lanes(
            self.scratch + self._pair_base(region) + index + lanes * 0, lanes
        )
        _put(
            ptrs,
            gl.full(lanes.shape, 1, gl.int32, lanes.type.layout),
            self.tag,
            lanes < W,
            "sys",
        )

    @gluon.jit
    def raise_flag_peer(self, region: gl.constexpr, peer, index):
        """:meth:`raise_flag_peers` on rank ``peer``'s copy only, for a
        producer whose :meth:`store_words_peer` went to that rank alone."""
        gl.static_assert(
            schedule.is_flag(self.plan, region),
            "raise_flag_peer needs a peer region declared in Plan.flags",
        )
        self._check_world()
        _extern.release_wait_vmem()
        gl.barrier()
        lanes = gl.arange(0, 64 * gl.num_warps(), lane_layout(gl.num_warps()))
        ptrs = self.peers.translate(
            self.scratch + self._pair_base(region) + index + lanes * 0, peer
        )
        _put(
            ptrs,
            gl.full(lanes.shape, 1, gl.int32, lanes.type.layout),
            self.tag,
            lanes == 0,
            "sys",
        )

    @gluon.jit
    def load_words(self, region: gl.constexpr, index):
        """Load the 32-bit words at ``index`` of ``region`` (int32) that a
        producer published with :meth:`raise_flag`, past the caches
        (``sc0 sc1``). Call it after the CTA polled the flags and met at a
        barrier, so no load issues before the poll returns."""
        self._check_words(region)
        return gl.amd.cdna4.buffer_load(self._words(region), index, cache=".cv")

    @gluon.jit
    def poll_flags(self, region: gl.constexpr, indices):
        """Wait for all flag pairs at ``indices`` of ``region`` (any layout,
        or one index for the whole CTA).

        Flags carry exactly ``(tag << 32) | 1``. With ``Plan.flag_poll_loop``
        each wave waits for its own threads' flags in the tagged polls' loop
        (:func:`_poll_n`, comparing whole pairs), which on a timeout records
        the late pair, when a stuck buffer is supplied, and stops the kernel.
        The waves do not meet here: meet at a barrier before reading what
        another wave's flags publish (:meth:`load_words`). A peer region must
        be declared in ``Plan.flags``.

        A plan without ``flag_poll_loop`` (the default; ``indices`` a tensor)
        spins on up to 256 flags with wave 0 alone when no stuck buffer is
        supplied (the waves meet at the caller's barrier). Otherwise it waits
        in ``gl.atomic_poll``, which reads the clock and waits for it on every
        retry; its failure bits are summed over the CTA, so the waves meet
        here, and a timeout records the failed pair
        (:func:`_record_flag_timeout`) and stops the kernel.
        """
        gl.static_assert(
            not schedule.is_peer(self.plan, region)
            or schedule.is_flag(self.plan, region),
            "poll_flags on a peer region needs it declared in Plan.flags",
        )
        if schedule.flag_poll_loop(self.plan):
            if _is_tensor(indices.type):
                index = indices
            else:
                lanes = gl.arange(0, 64 * gl.num_warps(), lane_layout(gl.num_warps()))
                index = indices + lanes * 0
            _poll_n(
                self.scratch + self._pair_base(region),
                (index,),
                self.tag,
                None,
                _scope(self.plan, region),
                self.stuck,
                self.plan,
                True,
            )
        else:
            N: gl.constexpr = _numel(indices.shape)
            if N <= 256 and self.stuck is None:
                # Wave 0 alone spins, a lane a flag (up to 4), then the CTA
                # waits at the caller's barrier: every lane of every wave
                # spinning on the same few lines delays the producers' stores
                # to them. A flag carries the tag, so the tag check suffices.
                flat = indices
                if len(indices.shape) > 1:
                    flat = gl.reshape(indices, [N])
                flat = gl.convert_layout(flat, _wave_layout(N, gl.num_warps()))
                lanes = gl.arange(0, 64 * gl.num_warps(), lane_layout(gl.num_warps()))
                _poll_n(
                    self.scratch + self._pair_base(region),
                    (flat,),
                    self.tag,
                    (lanes < 64).to(gl.int32),
                    _scope(self.plan, region),
                    None,
                    self.plan,
                    False,
                )
            else:
                self._poll_flags_all(region, indices)

    @gluon.jit
    def _poll_flags_all(self, region: gl.constexpr, indices):
        """:meth:`poll_flags` with every lane spinning on its flags."""
        ptrs = self.scratch + self._pair_base(region) + indices
        expected = (self.tag.to(gl.int64) << 32) | 1
        # The clock reads serve only the stuck record: a mailbox without a
        # stuck buffer skips them.
        if self.stuck is not None:
            start = trace.now()
        ready = gl.atomic_poll(
            ptrs,
            expected,
            sem="relaxed",
            scope="sys" if schedule.is_peer(self.plan, region) else "gpu",
            timeout_ns=gl.full((), _poll_timeout_ns(self.plan), gl.int64),
        )
        failed = (~ready).to(gl.int32)
        for _ in gl.static_range(len(indices.shape)):
            failed = gl.sum(failed, 0)
        if failed != 0:
            if self.stuck is not None:
                now = trace.now()
                _record_flag_timeout(ptrs, ~ready, self.tag, start, now, self.stuck)
            _trap()

    @gluon.jit
    def poll(self, region: gl.constexpr, index):
        return _payload(
            _poll_n(
                self.scratch + self._pair_base(region),
                (index,),
                self.tag,
                _spin_all(),
                _scope(self.plan, region),
                self.stuck,
                self.plan,
                False,
            )[0]
        )

    @gluon.jit
    def poll_waves(self, region: gl.constexpr, index, spin):
        return _payload(
            _poll_n(
                self.scratch + self._pair_base(region),
                (index,),
                self.tag,
                spin,
                _scope(self.plan, region),
                self.stuck,
                self.plan,
                False,
            )[0]
        )

    @gluon.jit
    def poll_many_waves(self, regions: gl.constexpr, indices, spin):
        """:meth:`poll_many` of at most four index tensors, by the waves
        whose ``spin`` is non-zero (:func:`poll_many_waves`)."""
        offsets = ()
        for k in gl.static_range(len(regions)):
            offsets += (self.pairs(regions[k], indices[k]),)
        return _poll_many_waves(
            self.scratch,
            offsets,
            self.tag,
            spin,
            _scopes(self.plan, regions),
            self.stuck,
            self.plan,
        )

    @gluon.jit
    def poll_many(self, regions: gl.constexpr, indices):
        """Poll ``indices[k]`` (pairs from region ``regions[k]``'s row 0) for
        every ``k``, four index tensors per round trip. Returns the tuple of
        payloads. A poll that includes a peer region is system-scope."""
        offsets = ()
        for k in gl.static_range(len(regions)):
            offsets += (self.pairs(regions[k], indices[k]),)
        return _poll_many(
            self.scratch,
            offsets,
            self.tag,
            _scopes(self.plan, regions),
            self.stuck,
            self.plan,
        )

    @gluon.jit
    def pairs(self, region: gl.constexpr, index):
        """Mailbox pair offsets of pairs ``index`` of ``region``, for
        :meth:`poll_pairs` (one index tensor may then mix local regions)."""
        return index + self._pair_base(region)

    @gluon.jit
    def poll_pairs(self, offsets):
        """Poll a tuple of tensors of :meth:`pairs` offsets of local regions,
        four per round trip. Poll peer regions with :meth:`poll_many`."""
        return _poll_many(
            self.scratch, offsets, self.tag, "agent", self.stuck, self.plan
        )

    @gluon.jit
    def poll_rows(self, regions: gl.constexpr, indices, ROWS: gl.constexpr):
        """Poll ``indices[k]`` of region ``regions[k]`` in rows
        ``0 .. ROWS - 1`` (see :meth:`poll_many`).

        Args:
            regions: A tuple of region names.
            indices: A tuple of index tensors, one per region.

        Returns:
            ``payloads[row][k]``: a tuple per row of the regions' payloads.
        """
        polled = self.poll_many(
            _per_row(regions, ROWS), _row_indices(indices, ROWS, self.plan)
        )
        payloads = ()
        for r in gl.static_range(ROWS):
            payloads += (polled[r * len(regions) : (r + 1) * len(regions)],)
        return payloads

    @gluon.jit
    def pre_poll_spread(self, region: gl.constexpr, N: gl.constexpr):
        """:meth:`pre_poll` on up to 64 of a region's first ``N`` pairs,
        spread evenly. Use it for a region whose producers each end with one
        of those pairs, such as MXFP4 exponents."""
        lanes = gl.arange(0, 64 * gl.num_warps(), lane_layout(gl.num_warps()))
        self.pre_poll(region, gl.minimum(lanes * N // 64, N - 1))

    @gluon.jit
    def pre_poll(self, region: gl.constexpr, hints):
        _pre_poll(
            self.scratch + self._pair_base(region),
            hints,
            self.tag,
            _scope(self.plan, region),
            self.stuck,
            self.plan,
        )

    @gluon.jit
    def store_zs(self, region: gl.constexpr, index, values, mask=None):
        """Store 32-bit ``values`` at words ``index`` of fixed region
        ``region`` as zero-sentinel words (:func:`zs_enc`), write-through
        (``sc0 sc1``). Each word is its own ready flag: the producer neither
        waits for its stores nor raises a flag. Word indices count from the
        region's start, for every row. ``README.md``, "Zero-sentinel words",
        has the rules."""
        gl.static_assert(
            schedule.is_fixed(self.plan, region),
            "zero-sentinel words need a fixed region",
        )
        gl.static_assert(
            not schedule.is_peer(self.plan, region),
            "store_zs is local: use store_zs_peer",
        )
        gl.amd.cdna4.buffer_store(
            zs_enc(values.to(gl.int32, bitcast=True)),
            self._words(region),
            index,
            mask=mask,
            cache=".wt",
        )

    @gluon.jit
    def store_zs_peer(self, region: gl.constexpr, peer, index, values, mask=None):
        """:meth:`store_zs` into rank ``peer``'s copy of fixed peer region
        ``region`` (``peer`` may be this rank): zero-sentinel words that
        cross the links write-through (``sc0 sc1``), with no wait and no
        flag. Call it only after this launch waited, through a peer region,
        for rank ``peer``'s part of it (``README.md``, "Zero-sentinel
        words", rule 4)."""
        gl.static_assert(
            schedule.is_fixed(self.plan, region),
            "zero-sentinel words need a fixed region",
        )
        gl.static_assert(
            schedule.is_peer(self.plan, region),
            "store_zs_peer needs a fixed peer region",
        )
        self._check_world()
        base = self.peers.translate(self._words(region), peer)
        gl.amd.cdna4.buffer_store(
            zs_enc(values.to(gl.int32, bitcast=True)),
            base,
            index,
            mask=mask,
            cache=".wt",
        )

    @gluon.jit
    def zs_peer_words(self, region: gl.constexpr, peer):
        """The ``int32`` base of rank ``peer``'s copy of fixed peer region
        ``region``'s words: :meth:`store_zs_peer`'s base. A caller that
        stores to one peer many times computes it once and stores with
        :meth:`store_zs_words`."""
        gl.static_assert(
            schedule.is_fixed(self.plan, region),
            "zero-sentinel words need a fixed region",
        )
        gl.static_assert(
            schedule.is_peer(self.plan, region),
            "zs_peer_words needs a fixed peer region",
        )
        self._check_world()
        return self.peers.translate(self._words(region), peer)

    @gluon.jit
    def store_zs_words(self, base, index, values, mask=None):
        """:meth:`store_zs_peer` at a base from :meth:`zs_peer_words`: the
        same zero-sentinel words at the same places, write-through (``sc0
        sc1``), with no wait and no flag."""
        gl.amd.cdna4.buffer_store(
            zs_enc(values.to(gl.int32, bitcast=True)),
            base,
            index,
            mask=mask,
            cache=".wt",
        )

    @gluon.jit
    def poll_mixed(self, regions: gl.constexpr, indices):
        """Poll tagged pairs and zero-sentinel words in one spin: one round
        trip once they are in. ``indices[k]`` indexes region ``regions[k]``:
        first pairs of local regions, if any (from row 0, as
        :meth:`poll_many`), then words of fixed regions (from the region's
        start, as :meth:`store_zs`; this rank's copy of a fixed peer region);
        four regions at most. Returns the tuple of the pairs' payloads and
        the words' values (:func:`zs_dec`).

        Every wave spins, and leaves only when one check finds all of its
        pairs and words in, after every load has returned; the values are
        the registers that check read. Add the row offset to the pairs'
        indices (:meth:`row_offset`): the poll does not compile on a
        :meth:`row` view. A re-armed region (``Stage.rearms``) is polled on
        its own, after what proves the re-arm (``README.md``, "Zero-sentinel
        words", rule 6)."""
        PAIRS: gl.constexpr = _leading_pairs(self.plan, regions)
        self._check_fixed()
        pairs = ()
        for k in gl.static_range(PAIRS):
            gl.static_assert(
                not schedule.is_peer(self.plan, regions[k]),
                "poll_mixed polls local pairs",
            )
            pairs += (self.pairs(regions[k], indices[k]),)
        words = ()
        for k in gl.static_range(PAIRS, len(regions)):
            words += (indices[k] + 2 * schedule.region(self.plan, regions[k]),)
        got = _poll_mixed(self.scratch, pairs, words, self.tag, self.stuck, self.plan)
        out = ()
        for k in gl.static_range(PAIRS):
            out += (_payload(got[k]),)
        for k in gl.static_range(PAIRS, len(regions)):
            out += (zs_dec(got[k]),)
        return out

    @gluon.jit
    def pre_poll_zs(self, region: gl.constexpr, hints):
        """:meth:`pre_poll` for zero-sentinel words: wave 0 spins until the
        words ``hints`` of fixed region ``region`` (from the region's start,
        in :func:`lane_layout`; one word a producer) are not 0, then the CTA
        waits at a barrier. A throttle only: the poll after it checks every
        word."""
        gl.static_assert(
            schedule.is_fixed(self.plan, region),
            "zero-sentinel words need a fixed region",
        )
        self._check_fixed()
        _pre_poll_zs(
            self.scratch,
            hints + 2 * schedule.region(self.plan, region),
            self.tag,
            self.stuck,
            self.plan,
        )

    @gluon.jit
    def rearm_zs(self, region: gl.constexpr, index, mask=None):
        """Store 0 at words ``index`` of this rank's copy of fixed region
        ``region`` (write-through), so that the next writer's store is the
        next value its reader finds. Only a stage that names the region in
        ``Stage.clears`` or ``Stage.rearms`` calls it; one that re-arms waits
        for these stores to land before its first put (``README.md``,
        "Zero-sentinel words", rules 3 and 5)."""
        gl.static_assert(
            schedule.is_fixed(self.plan, region),
            "zero-sentinel words need a fixed region",
        )
        gl.static_assert(
            schedule.is_zeroed(self.plan, region),
            "rearm_zs needs a stage that names the region in rearms or clears",
        )
        gl.amd.cdna4.buffer_store(
            gl.zeros_like(index),
            self._words(region),
            index,
            mask=mask,
            cache=".wt",
        )


# Branch-free puts, for a kernel near LLVM's 128 KB short-branch range. A
# masked put stores in a then-block, and LLVM may place that block after the
# kernel's end: the branches to the block and back then become long jumps.
# These puts store the same pairs with no branch around the store
# (:func:`_put_branch_free`). They take the mailbox as an argument, so the
# :class:`Mailbox` of the kernels that do not use them stays unchanged.


@gluon.jit
def _check_put_reach(mb, region: gl.constexpr):
    """The branch-free puts' buffer descriptor covers every pair of
    ``region`` from its base (``Plan.put_reach``)."""
    gl.static_assert(
        schedule.put_reach_fits(mb.plan, region),
        "region passes the 2 GB a branch-free put reaches: use put",
    )


@gluon.jit
def put_branch_free(mb, region: gl.constexpr, index, payload, mask=None):
    """:meth:`Mailbox.put` with no branch around its store."""
    _check_put_reach(mb, region)
    _put_branch_free(
        mb.scratch + mb._pair_base(region),
        index,
        payload,
        mb.tag,
        mask,
        "sys" if schedule.is_peer(mb.plan, region) else "gpu",
    )


@gluon.jit
def put_peer_branch_free(mb, region: gl.constexpr, peer, index, payload, mask=None):
    """:meth:`Mailbox.put_peer` with no branch around its store."""
    gl.static_assert(schedule.is_peer(mb.plan, region), "put_peer needs a peer region")
    gl.static_assert(
        not schedule.is_fixed(mb.plan, region),
        "a fixed peer region has one copy: use store_zs_peer",
    )
    _check_put_reach(mb, region)
    mb._check_world()
    base = mb.peers.translate(mb.scratch + mb._pair_base(region), peer)
    _put_branch_free(base, index, payload, mb.tag, mask, "sys")


@gluon.jit
def raise_flag_branch_free(mb, region: gl.constexpr, index):
    """:meth:`Mailbox.raise_flag` with no branch around the flag's store."""
    _check_put_reach(mb, region)
    gl.static_assert(
        not schedule.is_peer(mb.plan, region),
        "raise_flag is local: use raise_flag_peers",
    )
    # Wait for this wave's stores before the CTA publishes the flag.
    _extern.release_wait_vmem()
    gl.barrier()
    lanes = gl.arange(0, 64 * gl.num_warps(), lane_layout(gl.num_warps()))
    _put_branch_free(
        mb.scratch + mb._pair_base(region),
        index + lanes * 0,
        gl.full(lanes.shape, 1, gl.int32, lanes.type.layout),
        mb.tag,
        lanes == 0,
        "gpu",
    )


@gluon.jit
def raise_flags_branch_free(mb, region: gl.constexpr, indices, mask):
    """:meth:`Mailbox.raise_flags` with no branch around the flags' stores."""
    _check_put_reach(mb, region)
    gl.static_assert(
        not schedule.is_peer(mb.plan, region),
        "raise_flags is local: use raise_flag_peers",
    )
    _extern.release_wait_vmem()
    gl.barrier()
    lanes = gl.arange(0, 64 * gl.num_warps(), lane_layout(gl.num_warps()))
    for i in gl.static_range(len(indices)):
        _put_branch_free(
            mb.scratch + mb._pair_base(region),
            indices[i] + lanes * 0,
            gl.full(lanes.shape, 1, gl.int32, lanes.type.layout),
            mb.tag,
            (lanes == 0) & mask[i],
            "gpu",
        )


# Bytes that a branch-free put's buffer descriptor covers from the region's
# base; :func:`_check_put_reach` keeps every pair of the region below it.
_PUT_RECORDS = gl.constexpr(PUT_RECORD_BYTES)


@gluon.jit
def _put_branch_free(base, index, payload, tag, mask, SCOPE: gl.constexpr):
    """:func:`_put` at pairs ``index`` (``int32``) of ``base`` (an ``int64``
    pointer), through a buffer descriptor: the same relaxed 64-bit store at
    the same scope (``sc1``, or ``sc0 sc1`` at system scope, no fence). A
    masked-off lane gets an out-of-range offset, and the hardware drops it,
    so no branch goes around the store."""
    bits = payload.to(gl.int32, bitcast=True).to(gl.int64) & 0xFFFFFFFF
    pair = (tag.to(gl.int64) << 32) | bits
    desc = gl.amd.cdna4.buffer.make_buffer_descriptor(base, _PUT_RECORDS)
    gl.amd.cdna4.buffer.atomic_store(
        pair, desc, index, mask=mask, sem="relaxed", scope=SCOPE
    )


__all__ = [
    "LAYER_SLOTS",
    "Mailbox",
    "Peers",
    "SENT_NAN",
    "STUCK_RECORD_BYTES",
    "STUCK_WORDS",
    "ZS_ONES",
    "load_peers",
    "lane_layout",
    "count_tag",
    "launch_tag",
    "next_count",
    "poll",
    "poll_many_waves",
    "pre_poll",
    "put",
    "put_branch_free",
    "put_peer_branch_free",
    "raise_flag_branch_free",
    "raise_flags_branch_free",
    "zs_dec",
    "zs_enc",
]


@gluon.jit
def warm_code(SPAN: gl.constexpr):
    """Read the kernel's code from here on (``SPAN`` bytes at most, clamped
    at the code object's text end) into this XCD's L2: a dword of each
    128-byte line. The CTA waits for the loads."""
    NW: gl.constexpr = gl.num_warps()
    pc, tail = gl.inline_asm(
        ".hidden _etext\ns_getpc_b64 $0\ns_mov_b32 $1, _etext@rel32@lo+4",
        "=s,=s",
        [],
        (gl.int64, gl.int32),
    )
    base = pc & -128
    size = tail + (pc & 127).to(gl.int32)
    ll: gl.constexpr = gl.BlockedLayout([1], [64], [NW], [0])
    lines = gl.arange(0, 64 * NW, ll)
    code = base.to(gl.pointer_type(gl.int32))
    acc = gl.zeros([64 * NW], gl.int32, ll)
    for k in gl.static_range((SPAN + 64 * NW * 128 - 1) // (64 * NW * 128)):
        line = k * 64 * NW + lines
        acc = acc | gl.load(code + line * 32, mask=line * 128 < size, other=0)
    gl.inline_asm("; code warm $0", "v", [acc])
