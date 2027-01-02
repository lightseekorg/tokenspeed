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

"""EAGLE-Harness: EAGLE-4's cost-driven dynamic draft trees.

``EagleHarness`` grows each round's tree one depth at a time and decides after
each depth, from measured cost data, whether to stop and how many nodes to
verify. The decisions run on the device (``DevicePolicy``), bit for bit
EAGLE-4's, into slots the draft kernels read, so one captured graph per padded
batch and depth serves every round and the host reads no round's values but
its go flags and, for a narrow verify, its ``verify_num`` (below). The
captured graphs chain on the GPU (``DeviceChain``): each depth's graph, after
its decision, launches the next depth while its go flag is set, else the
finalize, so the host launches depth 1 only, behind the decode graph
(``replay_decode_graph``); an eager round has the host poll a pinned flag to
launch each depth (the event loop's one named host-polling exception). Where
the platform has no device-side graph launch (ROCm), every round runs like an
eager one over its captured depth graphs: the host launches each depth once
its go flag lands. The round drafts on the drafter's round stream, which owns
the kernel workspace until the next forward's settle (``complete_round``)
joins it.

There, one request's tree round also verifies only its tree (a narrow verify):
the decode graph is captured at 8, 16, 32, ... rows below the full window
``N`` and at ``N`` (``decode_graph_query_capacities``), and the next forward
replays the narrowest that holds the round's ``verify_num`` nodes
(``prepare_decode_graph_token_layout``). Under per-round verify caps
(``RoundCaps``, which an integration injects: ``use_round_caps``) a batch
does too, at the same widths per request, where the target's attention
packs it (``packed_tree_verify_supported``): it forwards each request's
leading ``R`` window rows, gathered request-major with their tree metadata
(``target_forward_context``). The round's finalize mirrors
``verify_num`` to a pinned host word, tagged with the round as the go flags
(``eagle_harness_policy_select_verify``); after ``complete_round`` the host
waits on the finalize's event, which the depths' launches already waited
behind, and reads it. ``pad_verify_rows`` pads the target's outputs back to
``N`` rows per request. A batch holding a request whose tree the last round
did not draft (another request's round ran since, or its slot was reset:
``on_slots_reset``), batches without round caps, chains, attention DP and
vocabulary-sharded logits verify the full window.

Round caps may also make a round W=0 (cap 0): it drafts no depth, and its
settle writes each request's root alone as its tree (``_write_root_tree``).
Where the target's attention verifies a root alone exactly
(``root_verify_decode_supported``) and the caps opt in (``RootVerifyCaps``,
``use_round_caps(..., root_verify=True)``), the next forward verifies the
roots one row per request, on a one-row decode graph; its draft step keeps
the draft's K/V and drops its outputs, so that round is W=0 too, and the
first round that drafts again verifies the roots at the next width.

The online verify caps (``OnlineRoundCaps``, an opt-in policy:
``TOKENSPEED_EAGLE_HARNESS_W_POLICY=online``) are the round caps serving
injects (``EagleHarness._use_online_caps``): each decode round's cap is the
one ``online_w`` prices fastest, in accepted tokens per millisecond of the
round costs measure_run's round pass fitted (``round_costs``), W=0 included
where the target verifies a root alone. They learn from the rounds they cap
(``RoundCapsFeedback``): each verify's width, each round's depth and, a
round late, each verify's delivered tokens. ``sweep`` runs every cap in turn
for that pass, timing the rounds.
Exec mode 2 drains the GPU around each round's depths to time them; it
measures, it does not serve.

A chain's width table (``--speculative-chain-width-table``) fixes the width
``W`` of the rounds whose live batch size it covers: such a round drafts
depths 1 to ``W - 2`` (depth 1 always runs) and writes a verify tree of ``W``
nodes, the window's other slots never accepted, as in any round that stops
early. Its start writes every slot, go flag and count of the round, so it
reads no work deltas or cost data, the decisions launched in its depths
change nothing, and an eager round's host launches its depths at once
instead of polling their go flags. The confidence rule decides the other rounds, of at most 256
requests (its cost data's batch sizes); chains serve up to 512, the table
deciding above 256. A padded batch captures the depth graphs its rounds can
reach, over the live batch sizes that pad to it (``decode_graph_floors``, from
the decode graph ladder): all of them where the confidence rule decides one
of those sizes, else up to the table's deepest ``max(W - 2, 1)``. A round that
can reach a depth its padded batch did not capture raises before it launches.

Where it departs from ``docs/design/tree-speculation.md``:

* Its chains (``chain_intensity``) are one-child trees on the tree path.
* Its ROCm tree rounds verify ``R < N`` rows per request, the narrowest
  captured width holding the trees (above), over the same ``W = N`` window,
  whose keys past ``R`` are masked out: the target's verify writes the first
  ``R`` keys of each request's window only.
* Its lane windows exceed ``(S - 1) * K <= N``: up to 128 slots, so a lane
  row's ancestor mask takes two 64-bit words (bit ``j % 64`` of word
  ``j // 64``), and its deepest lanes can write past the reserved next verify
  window, costing draft acceptance only. Its depth update writes the lane
  masks in place of ``draft_tree_expand``.
* Sampled trees and chains draw each
  node's children from the draft q (``RuntimeStates.future_draft_q``), which
  the verifier (the flashinfer or triton sampling backend) accepts by
  recursive rejection sampling (``TreeRejectionSampler``). A sampled round stops at a depth planned before
  its draws, so where it stops never depends on them.
"""
