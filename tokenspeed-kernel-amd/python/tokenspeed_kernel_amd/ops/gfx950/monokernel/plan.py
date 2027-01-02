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

"""Static work plan of a persistent decode monokernel.

A monokernel launch keeps ``grid`` CTAs resident and runs a
fixed list of stages. Stage ``X`` has ``tasks`` independent tasks. Task ``t``
runs on CTA ``(base + t) % grid``. Every CTA walks the stages in plan order
and runs its tasks of each stage, if it has any. A stage with more tasks than
CTAs runs in rounds: task ``t + grid`` runs on the CTA of task ``t``, after it.
Stages hand values to each other only through mailbox regions in a scratch
buffer (``mailbox.py``).

Deadlock freedom rests on one rule, which :class:`Plan` checks: a stage reads
only regions that an earlier stage writes. A CTA then never waits on a task
that it, or a CTA still behind it, has not reached yet. The rule needs every
CTA to be resident at once. One CTA per CU always is. A launch with more needs
a compiled kernel whose waves, LDS and registers let them share a CU, and a
test of that for every plan it serves.

A kernel takes its plan as the compile-time string :attr:`Plan.key` (the
plan's canonical JSON), not as the object. Triton's compile hooks serialize
every compile-time argument to JSON, and the full text keeps the compile
cache key exact. The key carries the plan object for the kernel's
compile-time helpers (:class:`PlanKey`).

Placement (``base``) is the main tuning knob. Put a stage on CTAs whose
earlier tasks end early. Put a weight-streaming stage on CTAs that are idle
while other stages produce its inputs. Its weight loads then overlap the wait.
"""

from __future__ import annotations

import functools
import json
from dataclasses import asdict, dataclass, field, replace
from typing import Any

# A region starts on its own 256-byte line, so producers of different regions
# never write the same cache line.
REGION_ALIGN_PAIRS = 32

# Production poll bound: check every ~0.5 ms and trap after about 59 s. The
# timeout is POLL_TIMEOUT_MANTISSA << shift ticks of the 100 MHz clock: the
# mantissa is fixed, so the bound is one compile-time shift.
POLL_TIMEOUT_MANTISSA = 11
DEFAULT_POLL_CHECK = 4096
DEFAULT_POLL_TIMEOUT_SHIFT = 29

# Bytes that a branch-free put's buffer descriptor covers from a region's
# base (``mailbox._put_branch_free``): the largest multiple of 8 below 2**31.
# A buffer offset is 32 bits, and a store at or past this bound is dropped,
# so a region that branch-free puts write must end below it
# (``Plan.put_reach``).
PUT_RECORD_BYTES = 0x7FFFFFF8


def _aligned(pairs: int) -> int:
    return -(-pairs // REGION_ALIGN_PAIRS) * REGION_ALIGN_PAIRS


@dataclass(frozen=True)
class Stage:
    """One stage of a plan.

    Args:
        name: Stage name, unique in the plan.
        tasks: Independent tasks the stage runs per launch (in rounds when
            more than the grid).
        base: CTA that runs task 0.
        reads: Mailbox regions the stage polls.
        writes: Mailbox regions the stage fills.
        rearms: Fixed peer regions whose zero-sentinel words the stage zeroes
            before this launch's writers store them.
        clears: Fixed regions whose zero-sentinel words the stage zeroes
            after their last use in the launch. ``README.md``,
            "Zero-sentinel words", has the rules of both.
    """

    name: str
    tasks: int
    base: int
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    rearms: tuple[str, ...] = ()
    clears: tuple[str, ...] = ()


@dataclass(frozen=True)
class Plan:
    """Stages, their placement and the mailbox regions of one monokernel launch.

    Args:
        grid: Resident CTAs of the launch.
        stages: Stages in execution order.
        regions: ``(name, pairs)`` of every mailbox region, per row.
        rows: Token rows the launch serves. Row ``r`` of a region sits
            ``r * row_pairs`` pairs after row 0.
        chain: Consecutive rows that are one request's consecutive tokens
            (1 for decode, ``k + 1`` for a speculative verify of ``k`` draft
            tokens). Row ``r`` is token ``r % chain`` of request
            ``r // chain``. A request's state carries from token to token.
        external: Regions the host fills before the launch (for example in a
            test that runs a suffix of a layer's stages). The host also
            zeroes a fixed region that a slice (:meth:`only`) writes when
            the stage that would zero it is left out.
        world: Ranks that run the plan together (a tensor-parallel group).
            Every rank runs the same plan, so the deadlock rule holds across
            ranks too: the earliest unfinished stage on any rank reads only
            regions that earlier stages on every rank have written.
        peers: Regions that other ranks write (``Mailbox.put_peer``). A peer
            region holds two copies that alternate by launch: a rank can
            start its next launch while another rank still reads this one,
            but it cannot get two launches ahead, because finishing the next
            launch needs every rank's part of it. A fixed peer region (also
            in ``fixed``) holds one copy instead (see ``fixed``).
        flags: The peer regions whose pairs are flags
            (``Mailbox.raise_flag_peers``: exactly ``(tag << 32) | 1``).
            ``raise_flag_peers`` and ``Mailbox.poll_flags`` on a peer region
            require it, so a host that stands in for absent ranks (the layer
            bench) knows which pairs to write with that payload.
        poll_check: Retries between realtime clock checks in tagged polls.
            Omission selects the production interval (4096 retries).
        poll_timeout_shift: Poll timeout in 100 MHz ticks is
            ``POLL_TIMEOUT_MANTISSA << shift``.
            Omission selects the production bound (29, about 59 seconds).
            Both bounds are compile-time choices included in the plan key.
        flag_poll_loop: With True, ``Mailbox.poll_flags`` waits in the
            tagged polls' asm loop; by default in ``gl.atomic_poll``. A
            compile-time choice; the key holds it only when True.
        standins: Ranks of ``world`` that do not run (a test or bench on
            fewer GPUs): before each launch the host writes their part of
            every peer region, as they would have put it. A stage that
            re-arms a fixed peer region leaves their part as the host wrote
            it. Empty in serving; the key holds it only when set.
        dims: The model's dimensions that the stages read at compile time
            (``schedule.dims``), a frozen dataclass that is part of the plan
            key; None for a model whose stages hold them as constants.
        fixed: ``(name, pairs)`` of the regions that do not move with the
            rows: one copy each, from ``fixed_base`` on, at the same address
            for every row count. They hold zero-sentinel words
            (``Mailbox.store_zs``). A fixed region in ``peers`` (a fixed peer
            region) has one copy on each rank, which every rank's writers
            store into (``Mailbox.store_zs_peer``). ``README.md``,
            "Zero-sentinel words", has the rules, and which of them the plan
            checks.
        fixed_base: Pair offset of the first fixed region: past
            ``rows * row_pairs`` of every plan that shares the buffer.
        words: The regions that hold plain words (``Mailbox.store_words``).
            With it set, an empty tuple included, every region has one
            format (:meth:`word_format`), and a mailbox access in another
            format does not compile. None: not checked. Set it on a plan
            whose launches mix plain words and tagged pairs in a scratch
            buffer that several launches share: a plain word can have the
            bits of a later launch's tag, so a place must keep its format in
            all of them. The key holds it only when set.
    """

    grid: int
    stages: tuple[Stage, ...]
    regions: tuple[tuple[str, int], ...]
    rows: int
    chain: int
    external: tuple[str, ...] = ()
    world: int = 1
    peers: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    poll_check: int = DEFAULT_POLL_CHECK
    poll_timeout_shift: int = DEFAULT_POLL_TIMEOUT_SHIFT
    dims: Any = None
    flag_poll_loop: bool = False
    standins: tuple[int, ...] = ()
    fixed: tuple[tuple[str, int], ...] = ()
    fixed_base: int = 0
    words: tuple[str, ...] | None = None
    # Token parallel: each rank runs the per-row stages on its own rows
    # (rows / world of them, from rank * rows / world).
    token_parallel: bool = False
    # __post_init__ derives these fields: the pairs of one row of every
    # region, and the pair offset of each region in row 0.
    row_pairs: int = field(init=False)
    _offsets: dict = field(init=False, compare=False, hash=False, repr=False)
    # And the pair offset past the fixed regions (fixed_base with none).
    _fixed_end: int = field(init=False, compare=False, hash=False, repr=False)

    def __post_init__(self) -> None:
        offsets, offset = {}, 0
        for name, pairs in self.regions:
            if name in offsets:
                raise ValueError(f"duplicate mailbox region {name!r}")
            offsets[name] = offset
            copies = 2 if name in self.peers else 1
            offset += copies * _aligned(pairs)
        fixed_end = self.fixed_base
        for name, pairs in self.fixed:
            if name in offsets:
                raise ValueError(f"duplicate mailbox region {name!r}")
            offsets[name] = fixed_end
            fixed_end += _aligned(pairs)
        object.__setattr__(self, "_offsets", offsets)
        object.__setattr__(self, "row_pairs", offset)
        object.__setattr__(self, "_fixed_end", fixed_end)
        self._check()

    def _check(self) -> None:
        if not 1 <= self.poll_check <= 0xFFFFFFFF:
            raise ValueError("poll_check must fit a positive uint32")
        if not 0 <= self.poll_timeout_shift <= 56:
            raise ValueError("poll_timeout_shift must be between 0 and 56 (int64 ns)")
        if self.rows < 1:
            raise ValueError("a plan serves one row at least")
        if self.chain < 1 or self.rows % self.chain:
            raise ValueError(
                f"{self.rows} rows are not requests of {self.chain} tokens"
            )
        if self.world < 1:
            raise ValueError("a plan runs on one rank at least")
        unknown = [r for r in self.peers if r not in self._offsets]
        if unknown:
            raise ValueError(f"unknown peer regions {unknown}")
        if self.peers and self.world == 1:
            raise ValueError("peer regions need a plan of more than one rank")
        if (
            list(self.standins) != sorted(set(self.standins))
            or not all(0 <= r < self.world for r in self.standins)
            or len(self.standins) >= self.world
        ):
            raise ValueError(
                f"standins {self.standins}: sorted distinct ranks of the "
                f"{self.world}, not all of them"
            )
        not_peers = [r for r in self.flags if r not in self.peers]
        if not_peers:
            raise ValueError(f"flag regions {not_peers} are not peer regions")
        fixed = dict(self.fixed)
        if self.fixed_base < 0 or (self.fixed_base and not fixed):
            raise ValueError(
                "fixed_base places fixed regions: none, or a negative base"
            )
        if fixed and self.rows * self.row_pairs > self.fixed_base:
            raise ValueError(
                f"fixed regions at pair {self.fixed_base} overlap the rows' "
                f"{self.rows * self.row_pairs} pairs"
            )
        # Mailbox.poll_mixed addresses a fixed region's 32-bit words with
        # int32 offsets from the buffer start, which keeps its polls in
        # 32-bit address math.
        if 2 * self._fixed_end > 2**31:
            raise ValueError(
                f"fixed regions end at pair {self._fixed_end}: their words "
                "pass an int32 offset"
            )
        # The zero-sentinel stores write a fixed region through a buffer
        # descriptor from its base, which drops a store past its record.
        unreachable = [r for r in fixed if not self.put_reach_fits(r)]
        if unreachable:
            raise ValueError(
                f"fixed regions {unreachable} pass the 2 GB a buffer store "
                "reaches from the region base"
            )
        fixed_flags = [r for r in self.flags if r in fixed]
        if fixed_flags:
            raise ValueError(
                f"fixed regions {fixed_flags} hold zero-sentinel words, not flags"
            )
        not_words = [
            r
            for r in self.words or ()
            if r not in self._offsets or r in fixed or r in self.flags
        ]
        if not_words:
            raise ValueError(
                f"word regions {not_words} are unknown, fixed (zero-sentinel "
                "words) or flags"
            )
        written = set(self.external)
        names = set()
        # Fixed regions a stage wrote that no later stage has read yet.
        unread = {}
        # The earlier stages that wrote each region, and for each stage the
        # stages it waits for through the regions it reads: True when the
        # chain crosses a peer region, so the wait holds on every rank.
        writers, waits = {}, {}
        # Whether a stage reads a peer region, directly or through the
        # stages it waits for.
        on_peers = {}
        # The stages that re-arm each fixed region, before its writers; those
        # that read it; and those that clear it, after its readers.
        rearmers, readers, clearers = {}, {}, {}
        # A re-armed region holds the last launch's words until the stage
        # that re-arms it runs, so a poll of it can pass at once: reading it
        # is no wait, and its reader needs one through its other reads.
        # Re-arms precede every writer, so every reader too.
        rearmed = {r for stage in self.stages for r in stage.rearms}
        for stage in self.stages:
            if stage.name in names:
                raise ValueError(f"duplicate stage {stage.name!r}")
            names.add(stage.name)
            if stage.tasks < 1 or not 0 <= stage.base < self.grid:
                raise ValueError(
                    f"stage {stage.name!r}: {stage.tasks} tasks at base "
                    f"{stage.base} do not fit a grid of {self.grid}"
                )
            for region in stage.reads + stage.writes + stage.rearms + stage.clears:
                if region not in self._offsets:
                    raise ValueError(f"stage {stage.name!r}: unknown region {region!r}")
            # The deadlock-freedom rule: inputs come from earlier stages.
            late = [r for r in stage.reads if r not in written]
            if late:
                raise ValueError(
                    f"stage {stage.name!r} reads {late} before any earlier stage "
                    "writes them"
                )
            self._check_rearms(stage, fixed, written)
            for region in stage.reads + stage.writes:
                if region in clearers:
                    raise ValueError(
                        f"stage {stage.name!r} uses {region!r} after stage "
                        f"{clearers[region][0]!r} clears it"
                    )
            for region in stage.clears:
                if region not in fixed:
                    raise ValueError(
                        f"stage {stage.name!r} clears {region!r}, which is not a "
                        "fixed region"
                    )
                if region in rearmed:
                    raise ValueError(
                        f"stage {stage.name!r} clears {region!r}, which a stage "
                        "re-arms: one of the two zeroes it"
                    )
                if region not in written:
                    raise ValueError(
                        f"stage {stage.name!r} clears {region!r} before any "
                        "earlier stage writes it"
                    )
            # Only fixed regions need the waits, so a plan without them skips
            # tracking them.
            if fixed:
                mine, peer = {}, False
                for region in stage.reads:
                    if region in rearmed:
                        continue
                    crossed = region in self.peers
                    peer = peer or crossed
                    for writer in writers.get(region, ()):
                        peer = peer or on_peers[writer]
                        mine[writer] = mine.get(writer, False) or crossed
                        for name, through in waits[writer].items():
                            mine[name] = mine.get(name, False) or through or crossed
                waits[stage.name], on_peers[stage.name] = mine, peer
                for region in stage.writes:
                    if region in fixed:
                        self._check_fixed_writer(stage, region, rearmers, mine, peer)
                for region in stage.reads:
                    for name in rearmers.get(region, ()):
                        if name not in mine:
                            raise ValueError(
                                f"stage {stage.name!r} reads {region!r} but does "
                                f"not wait for stage {name!r}, which re-arms it, "
                                "through its other reads"
                            )
                for region in stage.clears:
                    for name in readers.get(region, ()):
                        if name not in mine:
                            raise ValueError(
                                f"stage {stage.name!r} clears {region!r} but does "
                                f"not wait for stage {name!r}, which reads it"
                            )
            for region in stage.rearms:
                rearmers.setdefault(region, []).append(stage.name)
            for region in stage.clears:
                clearers.setdefault(region, []).append(stage.name)
            for region in stage.reads:
                readers.setdefault(region, []).append(stage.name)
                unread.pop(region, None)
            written.update(stage.writes)
            for region in stage.writes:
                writers.setdefault(region, []).append(stage.name)
            unread.update(
                (r, stage.name)
                for r in stage.writes
                if r in fixed and r not in self.external
            )
        if unread:
            raise ValueError(
                f"fixed regions {sorted(unread)} are written but no later stage "
                "reads them"
            )
        # Words that nothing zeroes would read as arrived in the next launch.
        set_forever = [
            region
            for region in fixed
            if region in writers
            and region not in rearmed
            and region not in clearers
            and region not in self.external
        ]
        if set_forever:
            raise ValueError(
                f"fixed regions {set_forever} are written but no stage zeroes "
                "them: name them in Stage.clears of a stage after their readers, "
                "or in Stage.rearms of one before their writers"
            )

    def _check_rearms(self, stage: Stage, fixed: dict, written: set) -> None:
        """``stage`` re-arms only fixed peer regions, and before any stage
        (or the host) writes them in the launch."""
        for region in stage.rearms:
            if region not in fixed or region not in self.peers:
                raise ValueError(
                    f"stage {stage.name!r} re-arms {region!r}, which is not a "
                    "fixed peer region (a stage after its readers clears a "
                    "local one: Stage.clears)"
                )
            if region in written or region in stage.writes:
                raise ValueError(
                    f"stage {stage.name!r} re-arms {region!r} after it is written "
                    "in the launch"
                )

    def _check_fixed_writer(
        self,
        stage: Stage,
        region: str,
        rearmers: dict,
        waits: dict,
        on_peers: bool,
    ) -> None:
        """``stage``, a writer of fixed region ``region``, waits for what its
        one copy needs. A fixed peer region's writer reads a peer region
        (``on_peers``), so that it can wait for every rank it stores into,
        and waits (``waits``: the stages ``stage`` waits for) through a peer
        region for each stage that re-arms the region: the re-arm of every
        rank's copy comes first."""
        if region in self.peers and not on_peers:
            raise ValueError(
                f"stage {stage.name!r} stores into fixed peer region {region!r} "
                "but reads no peer region"
            )
        for name in rearmers.get(region, ()):
            if not waits.get(name, False):
                raise ValueError(
                    f"stage {stage.name!r} writes {region!r} but does not wait "
                    f"through a peer region for stage {name!r}, which re-arms it"
                )

    def only(self, names: tuple[str, ...]) -> Plan:
        """This plan with only the stages ``names`` (for example, to test a
        module's stages alone). The regions that those stages read before one
        of them writes become ``external``, for the host to fill, and so do
        the fixed regions they write whose zeroing stage is left out, for the
        host to zero."""
        stages = tuple(stage for stage in self.stages if stage.name in names)
        missing = set(names) - {stage.name for stage in stages}
        if missing:
            raise KeyError(f"no stages {sorted(missing)}")
        written, external = set(self.external), list(self.external)
        for stage in stages:
            external += [r for r in stage.reads + stage.clears if r not in written]
            written.update(stage.reads + stage.writes)
        kept = {r for stage in stages for r in stage.rearms + stage.clears}
        for stage in self.stages:
            for region in stage.rearms + stage.clears:
                if region in written and region not in kept:
                    external.append(region)
        return Plan(
            grid=self.grid,
            stages=stages,
            regions=self.regions,
            rows=self.rows,
            chain=self.chain,
            external=tuple(dict.fromkeys(external)),
            world=self.world,
            peers=self.peers,
            flags=self.flags,
            fixed=self.fixed,
            fixed_base=self.fixed_base,
            poll_check=self.poll_check,
            poll_timeout_shift=self.poll_timeout_shift,
            dims=self.dims,
            flag_poll_loop=self.flag_poll_loop,
            standins=self.standins,
            words=self.words,
            token_parallel=self.token_parallel,
        )

    def with_rows(self, rows: int) -> Plan:
        """This plan for ``rows`` rows of one token each (``chain`` 1), with
        the same stages and regions: the plan of a part of a launch that
        serves only some of its rows. A mailbox of it at the part's first
        row addresses those rows' regions."""
        return _with_rows(self, rows)

    def stage(self, name: str) -> Stage:
        """The stage named ``name``. Raises ``KeyError`` when the plan has no
        such stage."""
        for stage in self.stages:
            if stage.name == name:
                return stage
        raise KeyError(name)

    def has_stage(self, name: str) -> bool:
        """Whether the plan has a stage named ``name``."""
        return any(stage.name == name for stage in self.stages)

    def offset(self, region: str) -> int:
        """Pair offset of row 0 of ``region`` in the scratch buffer (copy 0
        of a peer region; the one copy of a fixed region)."""
        return self._offsets[region]

    def is_peer(self, region: str) -> bool:
        """Whether other ranks write ``region``."""
        return region in self.peers

    def is_flag(self, region: str) -> bool:
        """Whether peer region ``region`` holds flags (``flags``)."""
        return region in self.flags

    def is_fixed(self, region: str) -> bool:
        """Whether ``region`` is a fixed region (``fixed``): one copy that
        does not move with the rows."""
        return region in dict(self.fixed)

    def word_format(self, region: str) -> str | None:
        """What ``region`` holds: ``"zero-sentinel"`` words in a fixed
        region; in the others, for a plan that sets ``words``, plain
        ``"words"`` or tagged ``"pairs"``, and None (not declared) for one
        that does not."""
        if self.is_fixed(region):
            return "zero-sentinel"
        if self.words is None:
            return None
        return "words" if region in self.words else "pairs"

    def is_rearmed(self, region: str) -> bool:
        """Whether a stage of the plan re-arms ``region`` (``Stage.rearms``)."""
        return any(region in stage.rearms for stage in self.stages)

    def is_zeroed(self, region: str) -> bool:
        """Whether a stage of the plan zeroes fixed region ``region``'s words
        (``Stage.rearms``, ``Stage.clears``)."""
        return any(region in stage.rearms + stage.clears for stage in self.stages)

    def mixed_pairs(self, regions: tuple[str, ...]) -> int:
        """How many of ``regions``, the regions of one
        ``Mailbox.poll_mixed``, are pair regions: those before the first
        fixed region. Raises ``ValueError`` when a pair region follows a
        fixed one, or when a re-armed region shares the poll with any other
        kind. A re-armed word can hold the last launch's value until the
        re-arm has run, and a retry reloads only the words that are still 0:
        polled together with the pair or word that proves the re-arm, the
        old value would stay. So the proof is polled first, on its own."""
        fixed = [self.is_fixed(region) for region in regions]
        first = fixed.index(True) if True in fixed else len(fixed)
        if not all(fixed[first:]):
            raise ValueError(f"poll_mixed: pair regions come first, got {regions}")
        rearmed = [region for region in regions if self.is_rearmed(region)]
        if rearmed and len(rearmed) < len(regions):
            raise ValueError(
                f"poll_mixed: re-armed regions {rearmed} are polled on their own, "
                f"after what proves their re-arm, got {regions}"
            )
        return first

    def peer_copy(self, region: str) -> int:
        """Pairs between the two copies of peer region ``region``. A fixed
        peer region has one copy."""
        if region not in self.peers:
            raise ValueError(f"{region} is not a peer region")
        if self.is_fixed(region):
            raise ValueError(f"{region} is a fixed peer region: one copy")
        return _aligned(dict(self.regions)[region])

    def put_reach(self, region: str) -> int:
        """Bytes from the base of ``region``'s copy that a put to it can
        reach: through the 8-byte pair of its last row (one row for a fixed
        region). A branch-free put needs it within ``PUT_RECORD_BYTES``."""
        if self.is_fixed(region):
            return 8 * dict(self.fixed)[region]
        return 8 * ((self.rows - 1) * self.row_pairs + dict(self.regions)[region])

    def put_reach_fits(self, region: str) -> bool:
        """Whether a branch-free put reaches every pair of ``region``:
        ``put_reach`` within ``PUT_RECORD_BYTES``."""
        return self.put_reach(region) <= PUT_RECORD_BYTES

    @property
    def scratch_pairs(self) -> int:
        """Pairs of the scratch buffer this plan needs."""
        return max(self.rows * self.row_pairs, self._fixed_end)

    @property
    def key(self) -> PlanKey:
        """Canonical JSON of the plan, the form a kernel takes it in."""
        fields = {
            "grid": self.grid,
            "stages": [_stage_fields(stage) for stage in self.stages],
            "regions": self.regions,
            "rows": self.rows,
            "chain": self.chain,
            "external": self.external,
            "world": self.world,
            "peers": self.peers,
            "flags": self.flags,
            "poll_check": self.poll_check,
            "poll_timeout_shift": self.poll_timeout_shift,
        }
        # Only a plan with fixed regions names them, so every other plan
        # keeps its key.
        if self.fixed:
            fields["fixed"] = self.fixed
            fields["fixed_base"] = self.fixed_base
        if self.dims is not None:
            fields["dims"] = asdict(self.dims)
        if self.flag_poll_loop:
            fields["flag_poll_loop"] = True
        if self.standins:
            fields["standins"] = self.standins
        if self.words is not None:
            fields["words"] = self.words
        if self.token_parallel:
            fields["token_parallel"] = True
        return PlanKey(json.dumps(fields, separators=(",", ":")), self)


@functools.cache
def _with_rows(plan: Plan, rows: int) -> Plan:
    return replace(plan, rows=rows, chain=1)


def _stage_fields(stage: Stage) -> dict:
    """``stage``'s fields in the plan key. Only a stage that re-arms or
    clears names ``rearms`` or ``clears``, so every other plan keeps its
    key."""
    fields = asdict(stage)
    for name in ("rearms", "clears"):
        if not fields[name]:
            del fields[name]
    return fields


class PlanKey(str):
    """A plan's canonical JSON text that also carries the plan.

    As a ``str`` it serializes, hashes and compares by its text, so it is a
    valid compile-time kernel argument. The kernel's compile-time helpers read
    the plan from :attr:`plan`.
    """

    plan: Plan

    def __new__(cls, text: str, plan: Plan) -> PlanKey:
        key = super().__new__(cls, text)
        key.plan = plan
        return key


def placement(bases: dict[str, int], names: tuple[str, ...]) -> tuple[int, ...]:
    """The base CTA of each stage ``names`` from ``bases``, a stage module's
    placement table, which must name exactly those stages in that order."""
    if tuple(bases) != names:
        raise ValueError(f"bases must place {names}, got {tuple(bases)}")
    return tuple(bases.values())


# Layers sharing one step counter tell their launches apart by layer slot.
LAYER_SLOTS = 64


def launch_tag(step: int, layer: int) -> int:
    """Host copy of the device tag of ``layer``'s launch at ``step``."""
    return (step * LAYER_SLOTS + layer + 1) & 0xFFFFFFFF


def count_tag(count: int) -> int:
    """Host copy of the device tag of a kernel's launch number ``count``, for a
    kernel that counts its own launches (``mailbox.count_tag``)."""
    return count % 0xFFFFFFFF + 1


__all__ = [
    "DEFAULT_POLL_CHECK",
    "DEFAULT_POLL_TIMEOUT_SHIFT",
    "LAYER_SLOTS",
    "POLL_TIMEOUT_MANTISSA",
    "PUT_RECORD_BYTES",
    "Plan",
    "PlanKey",
    "REGION_ALIGN_PAIRS",
    "Stage",
    "count_tag",
    "launch_tag",
    "placement",
]
