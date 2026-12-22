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

"""Plain words and tagged pairs never share a place in a Muse Spark mailbox.

A tagged pair is ready when its upper word is the launch's tag. A plain word
(``Mailbox.store_words``) can have any bits, so one that an earlier launch
left where a later launch polls a pair can read as that pair, with the word
next to it as the payload. This test reads from the stages' source how each
region is used, lays the regions of every launch that shares a scratch buffer
over each other, and checks that every pair of the buffer has one use. It needs
no GPU."""

import ast
import inspect

import pytest
import torch
from utils import is_cdna4

if not is_cdna4():
    pytest.skip("AMD CDNA4 is required", allow_module_level=True)

from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import (  # noqa: E402
    attention,
    attn_tail,
    draft_attn,
    draft_context,
    draft_head,
    draft_layer,
    draft_mlp,
    layer,
    moe_experts,
    moe_pool,
    moe_route,
    moe_tail,
    qkvg,
)

WORDS = ("store_words", "store_words_peer", "load_words")
ZERO_SENTINEL = ("store_zs", "store_zs_peer", "rearm_zs", "zs_peer_words")
PAIRS = (
    "put",
    "put_peer",
    "put_bf16",
    "put_branch_free",
    "put_peer_branch_free",
    "peer_ptrs",
    "raise_flag",
    "raise_flags",
    "raise_flag_peers",
    "poll",
    "poll_flags",
    "poll_many",
    "poll_many_waves",
    "poll_waves",
    "pre_poll",
    "pre_poll_spread",
)
LAYER = (attention, attn_tail, layer, moe_experts, moe_pool, moe_route, moe_tail, qkvg)
DRAFT = (draft_attn, draft_context, draft_head, draft_layer, draft_mlp)


def _uses(modules) -> dict[str, set[str]]:
    """How the stages of ``modules`` use each region that a mailbox call
    names in place: "words", "pairs" or "zero-sentinel". ``poll_mixed``
    takes both of the last two and is left out: its pairs are also put."""
    kinds = {name: "words" for name in WORDS}
    kinds |= {name: "zero-sentinel" for name in ZERO_SENTINEL}
    kinds |= {name: "pairs" for name in PAIRS}
    uses: dict[str, set[str]] = {}
    for module in modules:
        for call in ast.walk(ast.parse(inspect.getsource(module))):
            if not isinstance(call, ast.Call):
                continue
            name = getattr(call.func, "attr", getattr(call.func, "id", None))
            if name not in kinds:
                continue
            # The region, or a tuple of them, is the first argument, or the
            # second after the mailbox.
            for arg in call.args[:2]:
                for at in arg.elts if isinstance(arg, ast.Tuple) else [arg]:
                    if isinstance(at, ast.Constant) and isinstance(at.value, str):
                        uses.setdefault(at.value, set()).add(kinds[name])
    return uses


def _layer_plans() -> list:
    return [
        layer.layer_plan(
            full=full,
            rows=rows,
            chain=chain,
            warm_next=False,
            own_qkvg=own,
            next_qkvg=nxt,
            check_parity=False,
        )
        for rows in range(1, layer.MAX_ROWS + 1)
        for chain in range(1, rows + 1)
        if rows % chain == 0
        for full in (False, True)
        for own in (False, True)
        for nxt in ((False, True) if rows > 1 else (False,))
    ]


def _draft_layer_plans() -> list:
    return [
        draft_layer.layer_plan(rows, last) for rows in (8, 16) for last in (False, True)
    ]


@pytest.mark.parametrize(
    "modules,plans",
    [
        (LAYER, _layer_plans),
        (DRAFT, _draft_layer_plans),
        (DRAFT, lambda: [draft_context.context_plan(r) for r in (1, 8, 16)]),
        (DRAFT, lambda: [draft_head.head_plan(r) for r in (8, 16)]),
    ],
    ids=["layer", "draft-layer", "draft-context", "draft-head"],
)
def test_launches_that_share_a_scratch_use_each_pair_one_way(modules, plans):
    uses, plans = _uses(modules), plans()
    mixed = {name: kinds for name, kinds in uses.items() if len(kinds) > 1}
    assert not mixed
    used = torch.zeros(max(p.scratch_pairs for p in plans), dtype=torch.uint8)
    kinds = ("", "words", "pairs", "zero-sentinel")
    layouts = {(p.rows, p.row_pairs, p.regions, p.peers, p.fixed): p for p in plans}
    for plan in layouts.values():
        for name, pairs in plan.regions + plan.fixed:
            if name not in uses:
                continue
            (kind,) = uses[name]
            fixed = plan.is_fixed(name)
            if plan.is_peer(name) and not fixed:
                pairs += plan.peer_copy(name)
            for row in range(1 if fixed else plan.rows):
                at = plan.offset(name) + row * plan.row_pairs
                here = used[at : at + pairs]
                other = here[(here != 0) & (here != kinds.index(kind))]
                assert not len(other), (name, kind, kinds[int(other[0])], plan.rows)
                here[:] = kinds.index(kind)


def test_every_layer_region_has_a_known_use():
    """A region that no call names in place would escape the check above."""
    plan = _layer_plans()[0]
    names = {name for name, _ in plan.regions + plan.fixed}
    assert names - set(_uses(LAYER)) == set()
