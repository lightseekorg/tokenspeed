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

"""Behavioral contracts of packed row geometry and proposal laws."""

from test.ci_system.ci_register import register_cuda_ci
from test.runtime.test_dflash_adaptive_verify import Info, layout

import pytest
import torch

register_cuda_ci(est_time=5, suite="runtime-1gpu")


@pytest.mark.parametrize("counts", [(1, 7), (3, 8), (0, 3, 0)])
def test_mha_cache_lengths(counts):
    from tokenspeed.runtime.execution.adaptive_verify_layout import (
        mark_verify_live_rows,
        packed_cache_lengths,
    )

    capacity = min(len(counts) * 8, sum(counts) + 2)
    l = layout(counts, capacity)
    l.live_rows = torch.empty(capacity, dtype=torch.bool)
    mark_verify_live_rows(l.live_rows, l.query_start_loc, actual_bs=len(counts))
    seq_lens = torch.arange(len(counts)) * 64 + 65
    lengths = torch.zeros_like(seq_lens)
    ptr = lengths.data_ptr()
    for shift in [0, 1]:
        ends = seq_lens + shift
        packed_cache_lengths(ends, l.query_start_loc, 8, out=lengths)
        assert lengths.tolist() == [int(end) - 8 + n for end, n in zip(ends, counts)]
        assert lengths.data_ptr() == ptr


@pytest.mark.parametrize(
    "accepted,expected",
    [([0, 0, 0], [0, 0, 0]), ([1, 9, 5], [1, 7, 0]), ([1, 3, 0], [1, 3, 0])],
)
def test_packed_recurrent_commit_caps_to_live_rows(accepted, expected):
    from tokenspeed.runtime.execution.adaptive_verify_layout import (
        packed_commit_lengths,
    )

    assert (
        packed_commit_lengths(
            torch.tensor(accepted), torch.tensor([0, 1, 8, 8])
        ).tolist()
        == expected
    )


@pytest.mark.parametrize(
    "top_k, top_p, temperature", [(-1, 0.95, 1.0), (20, 0.95, 1.0), (20, 1.0, 1.0)]
)
def test_filtered_sampling_admission(top_k, top_p, temperature):
    from tokenspeed.runtime.sampling.packed_verify import packed_sampling_supported
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    sp = SamplingParams(temperature=temperature, top_p=top_p, top_k=top_k)
    assert packed_sampling_supported(sp, allow_filters=True)
    assert not packed_sampling_supported(sp)
    assert not packed_sampling_supported(
        SamplingParams(top_k=20, top_p=0.95, frequency_penalty=0.2), allow_filters=True
    )


@pytest.mark.parametrize(
    "unsupported",
    [
        {"min_p": 0.1},
        {"frequency_penalty": 0.2},
        {"presence_penalty": 0.2},
        {"repetition_penalty": 1.1},
        {"logit_bias": {"1": 1.0}},
    ],
)
def test_packed_filter_flag_does_not_admit_other_processing(unsupported):
    from tokenspeed.runtime.sampling.packed_verify import packed_sampling_supported
    from tokenspeed.runtime.sampling.sampling_params import SamplingParams

    assert not packed_sampling_supported(
        SamplingParams(temperature=1.0, top_p=0.95, **unsupported), allow_filters=True
    )


def test_sparse_native_row_validation_ignores_unverified_and_idle_nodes():
    from tokenspeed.runtime.sampling.packed_verify import (
        packed_row_coordinates,
        validate_sparse_proposals,
    )
    from tokenspeed.runtime.sampling.tree_verify import DraftTreeQ

    layout_ = layout([2, 0, 1], 5)
    q = DraftTreeQ.zeros(3, 7, 2, 8, "cpu")
    candidates = torch.zeros(3, 8, dtype=torch.int32)
    q.slot[0, 1] = 0
    q.q[0, 0] = torch.tensor([0.75, 0.25])
    q.q_ids[0, 0] = torch.tensor([0, 1])
    # Unverified next node and idle request may contain unused data.
    q.slot[0, 2] = 100
    q.slot[1, 1] = 100
    owners, columns, live = packed_row_coordinates(layout_.query_start_loc, 5)

    def validate():
        validate_sparse_proposals(
            q, candidates, layout_.query_start_loc, owners, columns, live, owners, 2
        )

    validate()
    q.pos[0, 1] = 1
    with pytest.raises(RuntimeError, match="invalid sparse"):
        validate()
    q.pos[0, 1] = 0
    q.slot[0, 1] = 1
    q.q[0, 1] = q.q[0, 0]
    q.q_ids[0, 1] = q.q_ids[0, 0]
    with pytest.raises(RuntimeError, match="invalid sparse"):
        validate()
    q.slot[0, 1] = -1
    validate()


def test_dense_proposal_validation_reuses_row_coordinates():
    from tokenspeed.runtime.sampling.packed_verify import (
        packed_dense_proposal_status,
        packed_row_coordinates,
    )

    l = layout([2, 1, 0], 6)
    candidates = torch.zeros(3, 8, dtype=torch.int32)
    info = Info(torch.arange(3), draft_probs=torch.full((3, 8, 2), 0.5))
    kwargs = dict(vocab_size=2, reject_threshold=2.0)
    expected = packed_dense_proposal_status(
        info, candidates, l.query_start_loc, 6, **kwargs
    )
    coordinates = packed_row_coordinates(l.query_start_loc, 6)
    got = packed_dense_proposal_status(
        info, candidates, l.query_start_loc, 6, coordinates=coordinates, **kwargs
    )
    for a, b in zip(got, expected, strict=True):
        assert torch.equal(a, b)
    info.draft_probs[0, 0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="invalid recorded proposal"):
        packed_dense_proposal_status(
            info, candidates, l.query_start_loc, 6, coordinates=coordinates, **kwargs
        )


def test_pd_export_and_packed_feedback_follow_the_same_proposal_slots():
    from tokenspeed.runtime.execution.drafter.dflash_verify import proposal_statistics
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.sampling.sampling_batch_info import DRAFT_REJECT_THRESHOLD

    states = RuntimeStates(3, 2, 2, 3, "cpu")
    states.init_draft_probs(spec_num_tokens=3, reject_threshold=DRAFT_REJECT_THRESHOLD)
    slots = torch.tensor([3, 1])
    window = torch.tensor([[0, 1, 0], [1, 0, 1]], dtype=torch.int32)
    laws = torch.tensor([[[0.2, 0.8], [0.7, 0.3]], [[0.4, 0.6], [0.9, 0.1]]])
    states.draft_probs[slots, :-1] = laws
    states.record_draft_samples(slots, window[:, 1:], step=0)
    states.publish_draft_window(slots, window, proposed=True)
    exported = states.bootstrap_draft_probs(slots.flip(0))
    torch.testing.assert_close(exported, laws.flip(0))
    peak, selected, _, valid = proposal_statistics(
        states, slots, window[:, 1:], width=3
    )
    torch.testing.assert_close(peak, laws.amax(-1))
    torch.testing.assert_close(selected, torch.tensor([[0.8, 0.7], [0.4, 0.1]]))
    assert valid.all()
    states.reset_draft_probs(slots[:1])
    _, _, _, valid = proposal_statistics(states, slots, window[:, 1:], width=3)
    assert valid.tolist() == [[False, False], [True, True]]
    with pytest.raises(ValueError, match="require recorded draft probabilities"):
        states.write_remote_spec_candidate_ids(3, window[0].tolist(), None)
