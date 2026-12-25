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

"""Monokernel plans: the deadlock rule, region layout, keys and slices."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

import pytest

# The CPU-side helpers come from the AMD kernel package, which other vendors
# do not install.
pytest.importorskip("tokenspeed_kernel_amd")

from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (  # noqa: E402
    PUT_RECORD_BYTES,
    Plan,
    Stage,
    placement,
)


def test_plan_rejects_a_stage_reading_a_later_stage():
    with pytest.raises(ValueError, match="before any earlier stage"):
        Plan(
            grid=256,
            stages=(
                Stage("consume", 4, 0, reads=("x",)),
                Stage("produce", 4, 8, writes=("x",)),
            ),
            regions=(("x", 16),),
            rows=1,
            chain=1,
        )


def test_plan_regions_start_on_their_own_line():
    plan = Plan(
        grid=256,
        stages=(Stage("produce", 4, 0, writes=("a", "b")),),
        regions=(("a", 33), ("b", 1)),
        rows=2,
        chain=1,
    )
    assert plan.offset("a") == 0
    assert plan.offset("b") == 64
    assert plan.row_pairs == 96
    assert plan.scratch_pairs == 192


def test_plan_key_is_json_text_that_tells_plans_apart():
    def plan(base):
        return Plan(
            grid=256,
            stages=(Stage("produce", 4, base, writes=("a",)),),
            regions=(("a", 8),),
            rows=1,
            chain=1,
        )

    key = plan(0).key
    # Triton's compile hooks serialize compile-time arguments to JSON.
    assert json.loads(json.dumps(key)) == key
    assert key.plan.stage("produce").base == 0
    assert key == plan(0).key
    assert key != plan(1).key


def test_plan_rejects_a_base_outside_the_grid_or_no_tasks():
    with pytest.raises(ValueError, match="do not fit"):
        Plan(grid=256, stages=(Stage("s", 4, 256),), regions=(), rows=1, chain=1)
    with pytest.raises(ValueError, match="do not fit"):
        Plan(grid=256, stages=(Stage("s", 0, 0),), regions=(), rows=1, chain=1)


def test_plan_rows_are_whole_requests():
    assert Plan(grid=8, stages=(), regions=(), rows=4, chain=2).chain == 2
    with pytest.raises(ValueError, match="requests of 3 tokens"):
        Plan(grid=8, stages=(), regions=(), rows=4, chain=3)
    with pytest.raises(ValueError, match="requests of 0 tokens"):
        Plan(grid=8, stages=(), regions=(), rows=4, chain=0)


def test_plan_row_copies_of_regions_follow_row_zero():
    plan = Plan(
        grid=8,
        stages=(Stage("s", 1, 0, writes=("a",)),),
        regions=(("a", 40),),
        rows=3,
        chain=1,
    )
    # The plan pads one row of regions to whole 256-byte lines. Rows follow it.
    assert plan.row_pairs == 64
    assert plan.scratch_pairs == 3 * 64


def test_plan_with_rows_keeps_each_rows_regions():
    """A plan for some of a launch's rows keeps the stages and the regions'
    offsets and row stride, so its mailbox at a row addresses that row's
    regions; its rows are tokens of their own (chain 1)."""
    plan = Plan(
        grid=8,
        stages=(Stage("s", 1, 0, writes=("a", "b")),),
        regions=(("a", 40), ("b", 8)),
        rows=8,
        chain=4,
    )
    part = plan.with_rows(3)
    assert (part.rows, part.chain) == (3, 1)
    assert part.stages == plan.stages and part.row_pairs == plan.row_pairs
    assert part.offset("b") == plan.offset("b")
    assert part.key != plan.key
    assert plan.with_rows(3) is part


def _chain_plan() -> Plan:
    return Plan(
        grid=8,
        stages=(
            Stage("a", 1, 0, writes=("x",)),
            Stage("b", 1, 1, reads=("x",), writes=("y",)),
            Stage("c", 1, 2, reads=("x", "y"), writes=("z",)),
        ),
        regions=(("x", 4), ("y", 4), ("z", 4)),
        rows=2,
        chain=1,
    )


def test_plan_slice_takes_the_inputs_of_dropped_stages_from_the_host():
    full = _chain_plan()
    part = full.only(("c",))
    assert [stage.name for stage in part.stages] == ["c"]
    assert part.external == ("x", "y")
    # The slice keeps the full plan's placement and mailbox layout.
    assert part.stage("c") == full.stage("c")
    assert part.offset("z") == full.offset("z")
    assert part.scratch_pairs == full.scratch_pairs
    assert full.only(("b", "c")).external == ("x",)


def test_placement_must_name_the_module_stages_in_order():
    assert placement({"b1": 28, "b3": 30}, ("b1", "b3")) == (28, 30)
    with pytest.raises(ValueError, match="must place"):
        placement({"b3": 30, "b1": 28}, ("b1", "b3"))
    with pytest.raises(ValueError, match="must place"):
        placement({"b1": 28}, ("b1", "b3"))


def _peer_plan(world, peers):
    return Plan(
        grid=4,
        stages=(
            Stage("push", 2, 0, writes=("part",)),
            Stage("sum", 2, 2, reads=("part",)),
        ),
        regions=(("part", 40), ("local", 8)),
        rows=1,
        chain=1,
        world=world,
        peers=peers,
    )


def test_plan_peer_regions_hold_two_aligned_copies():
    plan = _peer_plan(8, ("part",))
    # 40 pairs round up to 64 per copy; the local region follows both copies.
    assert plan.peer_copy("part") == 64
    assert plan.offset("local") == 128
    assert plan.is_peer("part") and not plan.is_peer("local")
    assert json.loads(plan.key)["peers"] == ["part"]
    assert plan.only(("sum",)).peers == ("part",)


def test_plan_rejects_peer_regions_on_one_rank_or_unknown_names():
    with pytest.raises(ValueError, match="more than one rank"):
        _peer_plan(1, ("part",))
    with pytest.raises(ValueError, match="unknown peer regions"):
        _peer_plan(8, ("nope",))


def test_plan_flags_are_peer_regions_and_part_of_the_key():
    """Flag regions (Plan.flags) are peer regions a host stands in for with
    raised flags; they tell plans apart."""
    plain = _peer_plan(8, ("part",))
    flagged = replace(plain, flags=("part",))
    assert flagged.is_flag("part") and not plain.is_flag("part")
    assert json.loads(flagged.key)["flags"] == ["part"]
    assert flagged.key != plain.key
    assert flagged.only(("sum",)).flags == ("part",)
    with pytest.raises(ValueError, match="not peer regions"):
        replace(plain, flags=("local",))


@dataclass(frozen=True)
class _Dims:
    width: int


def test_plan_dims_are_part_of_the_key_and_kept_by_slices():
    """A model's dimensions (Plan.dims) select its geometry's compiled
    launches: they tell keys apart, reach the compile-time helpers, and a
    test's slice keeps them."""
    plain = Plan(
        grid=2,
        stages=(Stage("a", 1, 0, writes=("x",)), Stage("b", 1, 1, reads=("x",))),
        regions=(("x", 8),),
        rows=1,
        chain=1,
    )
    narrow, wide = replace(plain, dims=_Dims(8)), replace(plain, dims=_Dims(16))
    assert "dims" not in json.loads(plain.key)
    assert json.loads(narrow.key)["dims"] == {"width": 8}
    assert len({plain.key, narrow.key, wide.key}) == 3
    assert narrow.key.plan.dims == _Dims(8)
    assert narrow.only(("b",)).dims == _Dims(8)


def _fixed_plan(rows=2) -> Plan:
    # Stage w writes row region x and fixed region z; stage r reads both and
    # clears z.
    return Plan(
        grid=8,
        stages=(
            Stage("w", 1, 0, writes=("x", "z")),
            Stage("r", 1, 1, reads=("x", "z"), clears=("z",)),
        ),
        regions=(("x", 40),),
        rows=rows,
        chain=1,
        fixed=(("z", 100),),
        fixed_base=1024,
    )


def test_plan_fixed_regions_keep_one_offset_for_every_row_count():
    """A fixed region (Plan.fixed) is one copy from fixed_base on, at the
    same pair offset for every row count; the scratch covers it, and a
    slice keeps it."""
    two, four = _fixed_plan(rows=2), _fixed_plan(rows=4)
    assert two.is_fixed("z") and not two.is_fixed("x")
    assert two.offset("z") == four.offset("z") == 1024
    # The rows' regions do not make room for it.
    assert two.row_pairs == four.row_pairs == 64
    # One copy of 100 pairs, padded to whole lines.
    assert two.scratch_pairs == four.scratch_pairs == 1024 + 128
    sliced = two.only(("w", "r"))
    assert (sliced.fixed, sliced.fixed_base) == (two.fixed, 1024)
    assert sliced.offset("z") == 1024 and sliced.key == two.key


def test_plan_fixed_regions_are_in_the_key_only_when_present():
    """A plan without fixed regions keeps the key it had before they
    existed; fixed regions and their base tell keys apart."""
    plain = Plan(
        grid=8,
        stages=(Stage("w", 1, 0, writes=("x",)), Stage("r", 1, 1, reads=("x",))),
        regions=(("x", 40),),
        rows=2,
        chain=1,
    )
    assert not {"fixed", "fixed_base"} & set(json.loads(plain.key))
    fields = json.loads(_fixed_plan().key)
    assert (fields["fixed"], fields["fixed_base"]) == ([["z", 100]], 1024)
    assert replace(_fixed_plan(), fixed_base=2048).key != _fixed_plan().key


@pytest.mark.parametrize(
    "change,match",
    [
        # The rows' 2 * 64 pairs reach past the base.
        (dict(fixed_base=100), "overlap the rows"),
        (dict(fixed_base=-128), "negative base"),
        (dict(fixed=(("x", 8),)), "duplicate mailbox region"),
        # A fixed peer region's writer must wait for a peer region.
        (dict(world=2, peers=("z",)), "reads no peer region"),
    ],
)
def test_plan_rejects_misplaced_fixed_regions(change, match):
    with pytest.raises(ValueError, match=match):
        replace(_fixed_plan(), **change)


def test_plan_rejects_a_base_without_fixed_regions():
    with pytest.raises(ValueError, match="fixed_base places fixed regions"):
        Plan(grid=1, stages=(), regions=(), rows=1, chain=1, fixed_base=1024)


def test_plan_rejects_a_fixed_region_no_later_stage_reads():
    """A fixed region written after its last reader would hold words that no
    stage of the launch takes."""
    with pytest.raises(ValueError, match=r"fixed regions \['z'\] are written"):
        replace(
            _fixed_plan(),
            stages=(
                Stage("w", 1, 0, writes=("x", "z")),
                Stage("r", 1, 1, reads=("x", "z")),
                Stage("again", 1, 2, writes=("z",)),
            ),
        )


def _cleared_plan(*tail: Stage) -> Plan:
    # Stage w writes fixed region z; r reads it and puts into row region y;
    # ``tail`` follows.
    return Plan(
        grid=8,
        stages=(
            Stage("w", 1, 0, writes=("x", "z")),
            Stage("r", 4, 1, reads=("z",), writes=("y",)),
        )
        + tail,
        regions=(("x", 40), ("y", 8)),
        rows=2,
        chain=1,
        fixed=(("z", 100),),
        fixed_base=1024,
    )


def test_plan_takes_a_clear_by_a_stage_that_waits_for_the_readers():
    """The stage that zeroes a fixed region's words after their last use
    (Stage.clears) is their reader, or a stage after every reader. The key
    names it; a slice that starts at it has the host fill the region."""
    plan = _cleared_plan(Stage("late", 1, 2, reads=("y",), clears=("z",)))
    stages = json.loads(plan.key)["stages"]
    assert stages[2]["clears"] == ["z"]
    assert "clears" not in stages[0] and "clears" not in stages[1]
    assert plan.only(("late",)).external == ("y", "z")
    own = _cleared_plan(Stage("last", 1, 2, reads=("y", "z"), clears=("z",)))
    assert own.stage("last").clears == ("z",)


@pytest.mark.parametrize(
    "tail,match",
    [
        # Nothing makes the clear wait for r's tasks.
        (
            (Stage("late", 1, 2, reads=("x",), clears=("z",)),),
            "'late' clears 'z' but does not wait for stage 'r', which reads it",
        ),
        # The zeros can land before a later reader's loads.
        (
            (
                Stage("late", 1, 2, reads=("y",), clears=("z",)),
                Stage("again", 1, 3, reads=("z",)),
            ),
            "'again' uses 'z' after stage 'late' clears it",
        ),
        ((Stage("late", 1, 2, reads=("y",), clears=("x",)),), "not a fixed region"),
        ((Stage("late", 1, 2, reads=("y",), clears=("q",)),), "unknown region"),
    ],
    ids=["no-wait", "later-reader", "not-fixed", "unknown"],
)
def test_plan_rejects_a_clear_that_is_not_after_every_reader(tail, match):
    with pytest.raises(ValueError, match=match):
        _cleared_plan(*tail)


def test_plan_rejects_a_fixed_region_that_nothing_zeroes():
    """Without a stage that zeroes them, z's words would read as arrived in
    the next launch. A slice without that stage leaves it to the host."""
    with pytest.raises(ValueError, match=r"fixed regions \['z'\] .* no stage zeroes"):
        _cleared_plan()
    plan = _cleared_plan(Stage("late", 1, 2, reads=("y",), clears=("z",)))
    assert plan.only(("w", "r")).external == ("z",)
    # The writer alone: its reader, which also clears z, is left out too.
    assert _fixed_plan().only(("w",)).external == ("z",)
    rearmed = _peer_fixed_plan()
    assert rearmed.only(("second", "store", "read")).external == ("a", "z")


def test_plan_rejects_a_clear_of_a_rearmed_region_or_before_its_writer():
    plan = _peer_fixed_plan()
    reader = Stage("read", 1, 3, reads=("c", "z"), clears=("z",))
    with pytest.raises(ValueError, match="'read' clears 'z', which a stage re-arms"):
        replace(plan, stages=plan.stages[:3] + (reader,))
    first = Stage("first", 1, 0, writes=("a",), clears=("z",))
    with pytest.raises(ValueError, match="'first' clears 'z' before any earlier stage"):
        replace(plan, stages=(first,) + plan.stages[1:])


def _peer_fixed_plan(stages=None, **change) -> Plan:
    # A fixed peer region z: "first" re-arms its words that several tasks
    # read, then puts into peer region a; "second" polls a and puts into
    # peer region b; "store" polls b, stores z on every rank and puts into
    # c; "read" polls c, then z.
    fields = dict(
        grid=8,
        stages=stages
        or (
            Stage("first", 1, 0, writes=("a",), rearms=("z",)),
            Stage("second", 1, 1, reads=("a",), writes=("b",)),
            Stage("store", 1, 2, reads=("b",), writes=("z", "c")),
            Stage("read", 1, 3, reads=("c", "z")),
        ),
        regions=(("a", 8), ("b", 8), ("c", 8)),
        rows=2,
        chain=1,
        world=2,
        peers=("a", "b", "z"),
        fixed=(("z", 100),),
        fixed_base=1024,
    )
    fields.update(change)
    return Plan(**fields)


def test_plan_fixed_peer_regions_hold_one_copy():
    """A fixed region that is also a peer region has one copy at the fixed
    base, like any fixed region: no parity copy."""
    plan = _peer_fixed_plan()
    assert plan.is_peer("z") and plan.is_fixed("z")
    assert plan.offset("z") == 1024
    assert plan.scratch_pairs == 1024 + 128
    assert plan.peer_copy("a") == 32
    with pytest.raises(ValueError, match="fixed peer region: one copy"):
        plan.peer_copy("z")


def test_plan_rearms_are_in_the_key_only_when_present():
    """A stage that re-arms names its regions in the key; every other stage
    keeps the fields it had before Stage.rearms existed, so every plan
    without re-arms keeps its key."""
    plan = _peer_fixed_plan()
    stages = json.loads(plan.key)["stages"]
    assert stages[0]["rearms"] == ["z"]
    for stage in stages[1:]:
        assert set(stage) == {"name", "tasks", "base", "reads", "writes"}
    # The same plan with the words cleared by their reader.
    plain = replace(
        plan,
        stages=(replace(plan.stages[0], rearms=()),)
        + plan.stages[1:3]
        + (replace(plan.stages[3], clears=("z",)),),
    )
    assert "rearms" not in json.loads(plain.key)["stages"][0]
    assert plain.key != plan.key
    assert plan.only(("first", "second", "store", "read")).key == plan.key


def test_plan_rejects_a_rearm_of_a_local_region():
    """Only a fixed peer region is re-armed. A stage of the same launch can
    clear a local one after its readers (Stage.clears)."""
    with pytest.raises(ValueError, match="'first' re-arms 'z', which is not a fixed"):
        _peer_fixed_plan(peers=("a", "b"))


@pytest.mark.parametrize("other", ["a", "c"])
def test_plan_takes_a_reader_that_waits_for_the_rearm(other):
    """The reader of a re-armed region waits for the re-arming stage through
    any region that is not re-armed: directly (a) or through a writer (c)."""
    plan = _peer_fixed_plan()
    read = Stage("read", 2, 3, reads=(other, "z"))
    assert replace(plan, stages=plan.stages[:3] + (read,)).stage("read") == read


def test_plan_rejects_a_reader_that_waits_only_through_a_rearmed_region():
    """Two re-armed regions give each other's reader no wait: both can hold
    the last launch's words."""
    with pytest.raises(
        ValueError, match="'read' reads 'z' but does not wait for stage 'first'"
    ):
        _peer_fixed_plan(
            (
                Stage("first", 1, 0, writes=("a",), rearms=("z", "y")),
                Stage("store", 1, 1, reads=("a",), writes=("z", "y")),
                Stage("read", 2, 2, reads=("z", "y")),
            ),
            peers=("a", "b", "z", "y"),
            fixed=(("z", 100), ("y", 100)),
        )


def test_plan_rejects_a_reader_that_does_not_wait_for_the_rearm():
    """Until "first" zeroes z, it holds the last launch's words: a reader
    that polls only z can take them. It reads its own rank's copy, so a wait
    through a local region is enough (``_peer_fixed_plan``'s "read" polls
    c)."""
    plan = _peer_fixed_plan()
    with pytest.raises(
        ValueError, match="'read' reads 'z' but does not wait for stage 'first'"
    ):
        replace(plan, stages=plan.stages[:3] + (Stage("read", 1, 3, reads=("z",)),))


def test_plan_rejects_a_writer_that_waits_only_through_a_rearmed_region():
    """A re-armed region holds the last launch's words until its re-arm, so
    "mid" can pass its poll of z at once and store y before "first" zeroes
    y: reading z gives neither a wait for "first" nor one through a peer
    region."""
    with pytest.raises(ValueError, match="'mid' stores into fixed peer region 'y'"):
        _peer_fixed_plan(
            (
                Stage("first", 1, 0, writes=("a",), rearms=("z", "y")),
                Stage("store", 1, 2, reads=("a",), writes=("z",)),
                Stage("mid", 1, 3, reads=("z",), writes=("y",)),
                Stage("read", 2, 4, reads=("y",)),
            ),
            peers=("a", "b", "z", "y"),
            fixed=(("z", 100), ("y", 100)),
        )


def test_plan_refuses_a_mixed_poll_of_a_rearmed_region():
    """A re-armed word can hold the last launch's value until its re-arm has
    run, and a poll's retry reloads only the words that are still 0. Polled
    together with the pairs or words that prove the re-arm, that value would
    stay: a re-armed region is polled on its own."""
    plan = _peer_fixed_plan(
        (
            Stage("first", 1, 0, writes=("a",), rearms=("z",)),
            Stage("store", 1, 2, reads=("a",), writes=("z", "y", "c")),
            Stage("read", 1, 3, reads=("c", "y", "z"), clears=("y",)),
        ),
        peers=("a", "b", "z", "y"),
        fixed=(("z", 100), ("y", 100)),
    )
    assert plan.is_rearmed("z") and not plan.is_rearmed("y")
    assert plan.is_zeroed("z") and plan.is_zeroed("y") and not plan.is_zeroed("a")
    assert plan.mixed_pairs(("z", "z")) == 0
    assert plan.mixed_pairs(("c", "y")) == 1
    for mix in (("c", "z"), ("y", "z"), ("z", "y"), ("c", "y", "z")):
        with pytest.raises(ValueError, match=r"re-armed regions \['z'\] are polled"):
            plan.mixed_pairs(mix)
    with pytest.raises(ValueError, match="pair regions come first"):
        plan.mixed_pairs(("y", "c"))


def test_plan_without_fixed_regions_rejects_rearms():
    with pytest.raises(ValueError, match="re-arms 'a', which is not a fixed peer"):
        Plan(
            grid=2,
            stages=(Stage("w", 1, 0, writes=("a",), rearms=("a",)),),
            regions=(("a", 8),),
            rows=1,
            chain=1,
        )


def test_plan_put_reach_fits_up_to_the_descriptor_bound():
    """A one-row region of 2**28 - 1 pairs ends at PUT_RECORD_BYTES and fits
    a branch-free put; one more pair does not."""
    for pairs, fits in ((2**28 - 1, True), (2**28, False)):
        plan = Plan(grid=1, stages=(), regions=(("x", pairs),), rows=1, chain=1)
        assert plan.put_reach_fits("x") is fits


def test_plan_keeps_fixed_region_words_within_an_int32_offset():
    """poll_mixed reaches a fixed region's words by int32 word offsets from
    the buffer start: the fixed regions must end by word 2**31. The stores
    that write a fixed region reach 2**28 - 1 pairs from its base."""

    def plan(pairs, base):
        return Plan(
            grid=2,
            stages=(
                Stage("w", 1, 0, writes=("z",)),
                Stage("r", 1, 1, reads=("z",), clears=("z",)),
            ),
            regions=(("x", 8),),
            rows=1,
            chain=1,
            fixed=(("z", pairs),),
            fixed_base=base,
        )

    assert 2 * plan(64, 2**30 - 64).scratch_pairs == 2**31
    with pytest.raises(ValueError, match="pass an int32 offset"):
        plan(65, 2**30 - 64)
    assert plan(2**28 - 1, 64).put_reach_fits("z")
    with pytest.raises(ValueError, match="a buffer store reaches"):
        plan(2**28, 64)


def test_plan_put_reach_counts_from_the_region_base():
    """A branch-free put's descriptor starts at the region's base, so its
    reach is that region's rows (and an 8-byte store), not the whole
    scratch: two regions of 1 GB each fit; a region whose last row's pair
    ends past PUT_RECORD_BYTES does not."""
    big = 2**27
    plan = Plan(grid=1, stages=(), regions=(("x", big), ("y", big)), rows=1, chain=1)
    assert 8 * plan.scratch_pairs > PUT_RECORD_BYTES
    assert plan.put_reach("x") == plan.put_reach("y") == 8 * big
    assert plan.put_reach("y") <= PUT_RECORD_BYTES
    two = replace(plan, rows=2)
    assert two.put_reach("x") == 8 * (two.row_pairs + big)
    assert two.put_reach("x") > PUT_RECORD_BYTES
    fixed = Plan(
        grid=2,
        stages=(
            Stage("w", 1, 0, writes=("z",)),
            Stage("r", 1, 1, reads=("z",), clears=("z",)),
        ),
        regions=(("x", 8),),
        rows=4,
        chain=1,
        fixed=(("z", 3),),
        fixed_base=1024,
    )
    assert fixed.put_reach("z") == 8 * 3
    assert fixed.put_reach("x") == 8 * (3 * fixed.row_pairs + 8)


@pytest.mark.parametrize(
    "stages,change,match",
    [
        # Flags are tagged pairs; a fixed region holds zero-sentinel words.
        (None, dict(flags=("z",)), "not flags"),
        # The writer of a fixed peer region waits for no peer region.
        (
            (
                Stage("local", 1, 0, writes=("c",)),
                Stage("store", 1, 2, reads=("c",), writes=("z",)),
                Stage("read", 1, 3, reads=("z",)),
            ),
            {},
            "'store' stores into fixed peer region 'z' but reads no peer region",
        ),
        # Only fixed regions are re-armed.
        (
            (
                Stage("first", 1, 0, writes=("a",), rearms=("a",)),
                Stage("store", 1, 2, reads=("a",), writes=("z",)),
                Stage("read", 1, 3, reads=("z",)),
            ),
            {},
            "re-arms 'a', which is not a fixed peer region",
        ),
        # A re-arm after the launch's writer would zero its words.
        (
            (
                Stage("first", 1, 0, writes=("a",)),
                Stage("store", 1, 2, reads=("a",), writes=("z",)),
                Stage("late", 1, 4, rearms=("z",)),
                Stage("read", 1, 3, reads=("z",)),
            ),
            {},
            "re-arms 'z' after it is written",
        ),
        # The writer does not wait for the re-arming stage at all.
        (
            (
                Stage("first", 1, 0, rearms=("z",)),
                Stage("go", 1, 1, writes=("a",)),
                Stage("store", 1, 2, reads=("a",), writes=("z",)),
                Stage("read", 1, 3, reads=("z",)),
            ),
            {},
            "does not wait through a peer region for stage 'first'",
        ),
        # It waits for it only through a local region: on its own rank.
        (
            (
                Stage("go", 1, 1, writes=("a",)),
                Stage("first", 1, 0, writes=("c",), rearms=("z",)),
                Stage("store", 1, 2, reads=("a", "c"), writes=("z",)),
                Stage("read", 1, 3, reads=("z",)),
            ),
            {},
            "does not wait through a peer region for stage 'first'",
        ),
    ],
    ids=["flags", "no-peer", "not-fixed", "late-rearm", "no-wait", "local-wait"],
)
def test_plan_rejects_unordered_fixed_peer_region_writers(stages, change, match):
    """Every rank stores into a fixed peer region's one copy: a writer waits
    for a peer region, and for every stage that re-arms the region through
    a peer region, so the zeros of every rank land before its stores."""
    with pytest.raises(ValueError, match=match):
        _peer_fixed_plan(stages, **change)


@pytest.mark.parametrize(
    "poll_check,poll_timeout_shift", [(64, 29), (4096, 10), (64, 10)]
)
def test_poll_bound_changes_the_key_without_changing_layout(
    poll_check, poll_timeout_shift
):
    production = Plan(
        grid=2,
        stages=(Stage("s", 1, 0, writes=("a",)),),
        regions=(("a", 33),),
        rows=2,
        chain=1,
    )
    explicit = replace(production, poll_check=4096, poll_timeout_shift=29)
    short = replace(
        production, poll_check=poll_check, poll_timeout_shift=poll_timeout_shift
    )
    assert production == explicit
    assert production.key == explicit.key
    assert short.key != production.key
    assert short.offset("a") == production.offset("a")
    assert short.row_pairs == production.row_pairs
    assert short.scratch_pairs == production.scratch_pairs
    sliced = short.only(("s",))
    assert sliced.poll_check == poll_check
    assert sliced.poll_timeout_shift == poll_timeout_shift
    assert sliced.key == short.key


def test_plan_flag_poll_loop_is_in_the_key_only_when_on():
    """The flag-poll choice is part of the key only off its default, so the
    default plans keep their keys; it changes no layout, and slices and row
    parts keep it."""
    atomic = Plan(
        grid=2,
        stages=(Stage("s", 1, 0, writes=("a",)),),
        regions=(("a", 33),),
        rows=2,
        chain=1,
    )
    loop = replace(atomic, flag_poll_loop=True)
    assert atomic.flag_poll_loop is False
    assert "flag_poll_loop" not in json.loads(atomic.key)
    assert json.loads(loop.key)["flag_poll_loop"] is True
    assert loop.key != atomic.key
    assert loop.offset("a") == atomic.offset("a")
    assert loop.scratch_pairs == atomic.scratch_pairs
    assert loop.only(("s",)).flag_poll_loop is True
    assert loop.only(("s",)).key == loop.key
    assert loop.with_rows(1).flag_poll_loop is True


def test_plan_standins_are_in_the_key_only_when_set():
    """The ranks a test or bench stands in for are part of the key only when
    set, so serving's plans (every rank runs) keep their keys; they change
    no layout, and slices and row parts keep them."""
    served = _peer_fixed_plan(world=8)
    two = replace(served, standins=tuple(range(2, 8)))
    assert served.standins == ()
    assert "standins" not in json.loads(served.key)
    assert json.loads(two.key)["standins"] == list(range(2, 8))
    assert two.key != served.key
    for name in ("a", "z"):
        assert two.offset(name) == served.offset(name)
    assert two.scratch_pairs == served.scratch_pairs
    assert two.only(("first", "second", "store", "read")).standins == two.standins
    assert two.with_rows(1).standins == two.standins


def test_plan_words_are_in_the_key_only_when_set():
    """The regions of plain words are part of the key only when declared, an
    empty tuple too, so the plans that do not declare them keep their keys;
    they change no layout, and slices and row parts keep them."""
    free = _peer_fixed_plan()
    none = replace(free, words=())
    some = replace(free, words=("a",))
    assert free.words is None
    assert "words" not in json.loads(free.key)
    assert json.loads(none.key)["words"] == []
    assert json.loads(some.key)["words"] == ["a"]
    assert len({free.key, none.key, some.key}) == 3
    assert some.offset("a") == free.offset("a")
    assert some.scratch_pairs == free.scratch_pairs
    assert some.only(("first", "second", "store", "read")).words == ("a",)
    assert some.with_rows(1).words == ("a",)
    # A region has one format; only a fixed region's is known undeclared.
    assert [p.word_format("a") for p in (free, none, some)] == [None, "pairs", "words"]
    assert {p.word_format("z") for p in (free, none, some)} == {"zero-sentinel"}


# Unknown, a fixed region (zero-sentinel words), or a flag (a tagged pair).
@pytest.mark.parametrize("change", [{}, {"words": ("z",)}, {"flags": ("a",)}])
def test_plan_rejects_word_regions_that_cannot_hold_plain_words(change):
    words = change.get("words", ("a",) if "flags" in change else ("nowhere",))
    with pytest.raises(ValueError, match="word regions"):
        _peer_fixed_plan(**{**change, "words": words})


# Not sorted, repeated, outside the world, or every rank.
@pytest.mark.parametrize("standins", [(3, 2), (2, 2), (8,), (-1,), tuple(range(8))])
def test_plan_rejects_standins_that_are_not_some_of_the_ranks(standins):
    with pytest.raises(ValueError, match="standins"):
        _peer_fixed_plan(world=8, standins=standins)


# Bounds past what the kernel's poll counters hold.
@pytest.mark.parametrize(
    "bounds", [dict(poll_check=2**32), dict(poll_timeout_shift=57)]
)
def test_plan_rejects_poll_bounds_that_do_not_fit(bounds):
    with pytest.raises(ValueError, match="poll_"):
        Plan(grid=1, stages=(), regions=(), rows=1, chain=1, **bounds)
