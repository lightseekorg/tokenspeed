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
"""Alternating zero-sentinel words: hand-offs that need no tag, flag or re-arm.

A word is 64 bits, stored and loaded as one single-copy-atomic access, and
carries its payload complemented: a stored word is never 0, and 0 means "not
here yet". Its reader polls the word itself. The values come back with the
poll, a word is all payload (a tagged pair is half tag), and the writer
neither waits for its stores nor raises a flag.

Every region has two copies, and launch ``count`` uses copy ``count & 1``
(``tag.copy_of``). A launch zeroes the other copy, which the launch before
used: the CTA that reads a word does it, or, for a region that many CTAs read,
every CTA zeroes a share. That needs no order within the launch:

* Its last readers are done: they ran in this rank's previous launch, which
  ended before this one started.
* Its next writers have not started: they run in launch ``count + 1``, on this
  rank after this launch, and on another rank only after that rank finished
  launch ``count``, which needs this rank's part of it.

So a CTA zeroes its words of a peer region, and waits until the zeros land,
before it stores anything that a rank needs to finish this launch
(:func:`clear`, then any poll or ``_extern.wait_vmem``, then the stores).
A local region's zeros only have to land before the launch ends.

So do those of one peer region, the parts of the FFN's result:
``ffn_reduce.pull``, their only reader, zeroes the copy that it has just read,
not the other one. Another rank stores into that copy again in launch
``count + 2``. It starts that one after it finished launch ``count + 1``, which
needs this rank's part of it, and this rank stores that part after launch
``count`` ended here.

The zeros cover the words of ``dims.MAX_ROWS`` rows, since the launch before
can have served another row count; a region's place does not depend on the
rows.

The payload whose complement is 0 (all ones) is stored as ``ONES``: as four
BF16 values it is four NaNs, and they read back as NaNs. A payload that is
not floating point must never be all ones: another value would arrive.
(``ffn_input`` flips code bits for that.)
"""

from __future__ import annotations

from tokenspeed_kernel_amd import _extern
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule

ALIGN_WORDS = 32  # a region starts on its own 256-byte line
# Stored for an all-ones payload: reads back as 0xFFC0 in each BF16 lane.
ONES = gl.constexpr(0x003F003F003F003F)


class WordTable:
    """Places of the regions of an alternating word buffer (host side).

    Args:
        regions: ``(name, words)`` of each region: the 64-bit words of one
            copy.
    """

    def __init__(self, regions: tuple[tuple[str, int], ...]):
        self._place = {}
        end = 0
        for name, words in regions:
            if name in self._place:
                raise ValueError(f"duplicate word region {name!r}")
            words = -(-words // ALIGN_WORDS) * ALIGN_WORDS
            self._place[name] = (end, words)
            end += 2 * words
        # Buffer stores take int32 byte offsets from the buffer's base.
        if 8 * end >= 2**31:
            raise ValueError(f"{end} words pass an int32 byte offset")
        self.words = end  # int64 words of the buffer

    def offset(self, name: str) -> int:
        """First word of ``name``'s copy 0."""
        return self._place[name][0]

    def copy_words(self, name: str) -> int:
        """Words between ``name``'s two copies."""
        return self._place[name][1]


@gluon.jit
def encode(payload):
    """The word that carries int64 ``payload``: never 0."""
    e = payload ^ -1
    return gl.where(e == 0, ONES, e)


@gluon.jit
def store(ptrs, payload, mask, SCOPE: gl.constexpr):
    """Store int64 ``payload`` at ``ptrs`` (int64 pointers on this rank or,
    through ``Peers.translate``, on another; ``SCOPE`` ``"sys"`` for a peer
    region, ``"gpu"`` for a local one)."""
    gl.atomic_store(ptrs, encode(payload), mask=mask, sem="relaxed", scope=SCOPE)


@gluon.jit
def clear(words, index, mask):
    """Zero ``words`` at ``index`` (of the launch's other copy)."""
    gl.amd.cdna4.buffer_store(
        gl.zeros(index.shape, gl.int64, index.type.layout),
        words,
        index,
        mask=mask,
        cache=".wt",
    )


@gluon.constexpr_function
def _poll_constraints(groups, stuck):
    clobbers = "~{vcc},~{scc},~{exec}" if stuck else "~{vcc},~{scc}"
    return (
        ("=&v",) * groups
        + ("=&v", "=&s", "=&s", "=&s", "=&s")
        + ("v",) * groups
        + (("s", "s", "s") if stuck else ())
        + ("n", "n", "v," + clobbers)
    )


@gluon.constexpr_function
def _poll_asm(outputs, inputs, cache, stuck):
    """``mailbox._poll_loop`` over a lane's words: late while 0. Waves whose
    spin flag (the last input) is zero skip the loop."""
    (poll_check,), (timeout_shift,), spin = inputs[-3:]
    groups = len(inputs) - 3 - (3 if stuck else 0)
    got = [w for group in outputs[:groups] for w in group]
    ptrs = [a for group in inputs[:groups] for a in group]
    (tmp,), (acc,), (retries,), (save,), (start,) = outputs[groups : groups + 5]
    late = [[f"v_cmp_eq_u64 vcc, 0, {w}"] for w in got]
    record = []
    if stuck:
        (tag,), (rec,), (slot,) = inputs[groups : groups + 3]
        record = mailbox._record_lines(
            [
                (z, a, [f"global_store_dwordx2 {tmp}, {w}, off offset:8 sc0 sc1"], w)
                for z, a, w in zip(late, ptrs, got)
            ],
            tmp, retries, save, tag, start, acc, rec, slot, False,
        )  # fmt: skip
    operands = [
        (f"global_load_dwordx2 {w}, {a}, off {cache}", z)
        for w, a, z in zip(got, ptrs, late)
    ]
    lines = [
        f"v_cmp_ne_u32 vcc, 0, {spin[0]}",
        "s_cmp_eq_u64 vcc, 0",
        "s_cbranch_scc1 2f",
    ]
    lines += mailbox._poll_loop(
        operands, tmp, acc, retries, save, start, poll_check, timeout_shift, record
    )
    return "\n".join(lines)


@gluon.constexpr_function
def _poll_asm_gpu(outputs, inputs):
    return _poll_asm(outputs, inputs, "sc1", False)


@gluon.constexpr_function
def _poll_asm_sys(outputs, inputs):
    return _poll_asm(outputs, inputs, "sc0 sc1", False)


@gluon.constexpr_function
def _poll_asm_stuck_gpu(outputs, inputs):
    return _poll_asm(outputs, inputs, "sc1", True)


@gluon.constexpr_function
def _poll_asm_stuck_sys(outputs, inputs):
    return _poll_asm(outputs, inputs, "sc0 sc1", True)


@gluon.constexpr_function
def _poll_types(ptrs, num_warps):
    return [t.with_element_ty(gl.int64) for t in ptrs.types] + [
        mailbox._lane_type(num_warps), gl.int64, gl.int32, gl.int64, gl.int64,
    ]  # fmt: skip


@gluon.jit
def poll(mb, words, indices, spin, SCOPE: gl.constexpr):
    """Wait for the words at the index tensors ``indices`` (a tuple, any
    layouts) of ``words``, in one round trip once they are in.

    Args:
        mb: The launch's mailbox: its plan's time bound and its stuck-poll
            record serve this poll too.
        words: int64 base pointer.
        indices: Word indices.
        spin: One int32 a thread (``mailbox.lane_layout``): waves whose value
            is 0 skip the poll, and their payloads are undefined.
        SCOPE: ``"sys"`` for a peer region, ``"gpu"`` for a local one.

    Returns:
        The tuple of int64 payloads.

    Launch with ``_extern.extern_compile_options``.
    """
    ptrs = ()
    for k in gl.static_range(len(indices)):
        ptrs += (words + indices[k],)
    last = (schedule.poll_check(mb.plan), schedule.poll_timeout_shift(mb.plan), spin)
    # asm: mailbox._poll_loop's bounded retry loop on a value that is only
    # known not to be 0. gl.atomic_poll waits for one whole value, and Gluon
    # has no volatile load that a loop keeps.
    # A lane may store what the other lanes of its wave wait for here, so the
    # poll must stay one instruction for all of them.
    _extern.convergent_marker()
    if mb.stuck is None:
        got = gl.inline_asm(
            _poll_asm_sys if SCOPE == "sys" else _poll_asm_gpu,
            _poll_constraints(len(ptrs), False),
            ptrs + last,
            _poll_types(ptrs.type, gl.num_warps()),
            is_pure=False,
        )
    else:
        got = gl.inline_asm(
            _poll_asm_stuck_sys if SCOPE == "sys" else _poll_asm_stuck_gpu,
            _poll_constraints(len(ptrs), True),
            ptrs
            + (
                mb.tag.to(gl.int64) & 0xFFFFFFFF,
                mb.stuck.to(gl.int64, bitcast=True),
                mailbox._stuck_slot(),
            )
            + last,
            _poll_types(ptrs.type, gl.num_warps()),
            is_pure=False,
        )
    out = ()
    for k in gl.static_range(len(indices)):
        out += (got[k] ^ -1,)
    return out


@gluon.jit
def everyone():
    """The ``spin`` of a :func:`poll` that every wave takes part in."""
    NW: gl.constexpr = gl.num_warps()
    return gl.full([64 * NW], 1, gl.int32, mailbox.lane_layout(NW))


@gluon.jit
def unpack4(word):
    """int64 ``[M, N]`` as the FP32 values ``[M, 4 N]`` of their BF16 fields."""
    lo = word.to(gl.int32)
    hi = (word >> 32).to(gl.int32)
    MASK: gl.constexpr = -65536
    v0 = (lo << 16).to(gl.float32, bitcast=True)
    v1 = (lo & MASK).to(gl.float32, bitcast=True)
    v2 = (hi << 16).to(gl.float32, bitcast=True)
    v3 = (hi & MASK).to(gl.float32, bitcast=True)
    x = gl.join(gl.join(v0, v2), gl.join(v1, v3))
    return gl.reshape(x, [word.shape[0], 4 * word.shape[1]])


__all__ = [
    "ALIGN_WORDS",
    "ONES",
    "WordTable",
    "clear",
    "encode",
    "everyone",
    "poll",
    "store",
    "unpack4",
]
