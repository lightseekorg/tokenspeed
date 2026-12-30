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

import gc
import weakref

import numpy as np
import pytest
import torch

from tokenspeed.runtime.engine.result_buffers import (
    completed_result,
    result_buffer,
    unpack_draft_probs,
)
from tokenspeed.runtime.execution.types import ForwardLogprobs, ModelExecutionResult


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.int32, torch.int64]
)
def test_result_buffer_preserves_values_shape_dtype_and_storage(dtype):
    tensor = torch.arange(12, dtype=dtype, device="cpu").reshape(3, 4)[:, ::2]
    view = result_buffer(tensor)
    assert view.shape == (3, 2)
    assert view.itemsize == tensor.element_size()
    assert view.tolist() == [[0, 2], [4, 6], [8, 10]]
    # Exporting is a view. The Rust query copies it while the result owns the
    # storage, before its reuse lease can be released.
    tensor[0, 0] = 27
    assert view.tolist()[0][0] == 27
    del tensor
    gc.collect()
    assert view.tolist() == [[27, 2], [4, 6], [8, 10]]
    owner = weakref.ref(view)
    del view
    gc.collect()
    assert owner() is None


def test_missing_and_empty_result_buffers():
    assert result_buffer(None) is None
    assert (
        result_buffer(torch.empty(0, dtype=torch.float32, device="cpu")).tolist() == []
    )


def test_ordinary_host_logprobs_reuse_existing_cpu_storage():
    values = torch.tensor([[-0.25, -1.0, -2.0, -3.0]])[:, ::2]
    ids = torch.tensor([[3, 4, 5, 6]], dtype=torch.int64)[:, ::2]
    landed = ForwardLogprobs(
        input_token_logprobs=values[0],
        output_top_logprobs_val=values,
        output_top_logprobs_idx=ids,
    ).to_host()
    assert landed.input_token_logprobs.data_ptr() == values[0].data_ptr()
    assert landed.output_top_logprobs_val.data_ptr() == values.data_ptr()
    assert landed.output_top_logprobs_idx.data_ptr() == ids.data_ptr()
    assert landed.output_top_logprobs_val.stride() == values.stride()
    assert landed.output_top_logprobs_idx.stride() == ids.stride()
    values[0, 0] = -7.0
    assert landed.output_top_logprobs_val[0, 0].item() == -7.0


def test_result_export_rejects_a_tensor_that_is_not_on_the_cpu():
    tensor = torch.empty(2, dtype=torch.float32, device="meta")
    with pytest.raises(ValueError, match="already be on the CPU"):
        result_buffer(tensor)


class _CopyEvent:
    def __init__(self):
        self.waits = 0

    def synchronize(self):
        self.waits += 1


def test_completed_result_exports_every_column_after_the_copy_lands():
    event = _CopyEvent()
    result = ModelExecutionResult(
        output_tokens=torch.tensor([7], dtype=torch.int32, device="cpu"),
        output_lengths=torch.tensor([1], dtype=torch.int32, device="cpu"),
        output_logprobs=torch.tensor([-0.5], dtype=torch.float32, device="cpu"),
        output_nan_flags=torch.tensor([0], dtype=torch.int32, device="cpu"),
        output_request_ends=torch.tensor([1], dtype=torch.int32, device="cpu"),
        next_input_ids=torch.tensor([[1, 2]], dtype=torch.int32, device="cpu"),
        input_token_logprobs=torch.tensor(
            [-0.25, -1.0], dtype=torch.float32, device="cpu"
        ),
        input_top_logprobs_val=torch.tensor(
            [[-0.25, -2.0], [-1.0, -3.0]], dtype=torch.float32, device="cpu"
        ),
        input_top_logprobs_idx=torch.tensor(
            [[70000, 1], [70001, 2]], dtype=torch.int64, device="cpu"
        ),
        input_token_ids_logprobs=torch.tensor(
            [-0.75, -4.0, -0.25], dtype=torch.float32, device="cpu"
        ),
        output_top_logprobs_val=torch.tensor(
            [[-0.5, -2.0]], dtype=torch.float32, device="cpu"
        ),
        output_top_logprobs_idx=torch.tensor([[7, 8]], dtype=torch.int64, device="cpu"),
        output_token_cumulative_probs=torch.tensor(
            [0.875], dtype=torch.float32, device="cpu"
        ),
        copy_event=event,
    )
    result.sync()
    exported = completed_result(
        result, serving_compiles=(3, 0.25), grammar_terminated_at=[2]
    )
    assert event.waits == 1
    assert isinstance(exported[0], np.ndarray)
    assert isinstance(exported[1], np.ndarray)
    assert exported[0].dtype == np.int32 and exported[0].tolist() == [7]
    assert exported[1].dtype == np.int32 and exported[1].tolist() == [1]
    assert exported[2].tolist() == [-0.5]
    assert isinstance(exported[3], np.ndarray)
    assert exported[3].dtype == np.int32 and exported[3].tolist() == [0]
    assert exported[4:7] == ([[1, 2]], (3, 0.25), [2])
    assert exported[7][0].tolist() == [-0.25, -1.0]
    assert exported[7][1][0].tolist() == [[-0.25, -2.0], [-1.0, -3.0]]
    assert exported[7][1][1].tolist() == [[70000, 1], [70001, 2]]
    assert exported[7][2][0].tolist() == [[-0.5, -2.0]]
    assert exported[7][2][1].tolist() == [[7, 8]]
    assert exported[7][3] is None
    assert exported[7][4].dtype == "float32"
    assert exported[7][4].tolist() == [-0.75, -4.0, -0.25]
    del result
    gc.collect()
    assert exported[8].tolist() == [0.875]
    assert isinstance(exported[9], np.ndarray)
    assert exported[9].dtype == np.int32 and exported[9].tolist() == [1]
    assert exported[10] is None


def test_completed_result_keeps_absent_columns_absent():
    result = ModelExecutionResult(
        output_tokens=torch.tensor([7], dtype=torch.int32, device="cpu"),
        output_lengths=torch.tensor([1], dtype=torch.int32, device="cpu"),
    )
    exported = completed_result(
        result, serving_compiles=None, grammar_terminated_at=None
    )
    assert isinstance(exported[0], np.ndarray)
    assert isinstance(exported[1], np.ndarray)
    assert exported[0].tolist() == [7]
    assert exported[1].tolist() == [1]
    assert exported[2:] == (None,) * 9


def test_completed_result_core_outputs_are_zero_copy_views_and_handle_empty():
    tokens = torch.tensor([10, 20], dtype=torch.int32, device="cpu")
    lengths = torch.tensor([1, 2], dtype=torch.int32, device="cpu")
    nan_flags = torch.tensor([0, 1], dtype=torch.int32, device="cpu")
    request_ends = torch.tensor([0, 1], dtype=torch.int32, device="cpu")
    result = ModelExecutionResult(
        output_tokens=tokens,
        output_lengths=lengths,
        output_nan_flags=nan_flags,
        output_request_ends=request_ends,
    )
    exported = completed_result(
        result, serving_compiles=None, grammar_terminated_at=None
    )
    for tensor, view in (
        (tokens, exported[0]),
        (lengths, exported[1]),
        (nan_flags, exported[3]),
        (request_ends, exported[9]),
    ):
        assert isinstance(view, np.ndarray)
        assert view.dtype == np.int32
        assert view.flags.c_contiguous
        assert view.ctypes.data == tensor.data_ptr()

    # In-place mutation of the backing CPU tensor is reflected immediately,
    # proving no per-element copy was made.
    tokens[0] = 99
    assert exported[0].tolist() == [99, 20]

    empty_result = ModelExecutionResult(
        output_tokens=torch.empty(0, dtype=torch.int32, device="cpu"),
        output_lengths=torch.empty(0, dtype=torch.int32, device="cpu"),
        output_nan_flags=torch.empty(0, dtype=torch.int32, device="cpu"),
        output_request_ends=torch.empty(0, dtype=torch.int32, device="cpu"),
    )
    empty_exported = completed_result(
        empty_result, serving_compiles=None, grammar_terminated_at=None
    )
    for idx in (0, 1, 3, 9):
        assert isinstance(empty_exported[idx], np.ndarray)
        assert empty_exported[idx].dtype == np.int32
        assert empty_exported[idx].shape == (0,)
        assert empty_exported[idx].tolist() == []


def test_completed_result_exports_owned_binary_rows_with_their_sampled_scores():
    packed = torch.arange(12, dtype=torch.int32).reshape(2, 6)
    sampled = torch.tensor([-0.5, -1.25], dtype=torch.float32)
    result = ModelExecutionResult(
        output_tokens=torch.tensor([3, 4], dtype=torch.int32),
        output_lengths=torch.tensor([1, 1], dtype=torch.int32),
        full_vocab_topk=packed,
        full_vocab_logprobs=sampled,
    )
    exported = completed_result(
        result, serving_compiles=None, grammar_terminated_at=None
    )[7][3]
    assert exported[0].tolist() == sampled.tolist()
    assert exported[1].tobytes() == packed.numpy().astype("<i4", copy=False).tobytes()
    del result, packed, sampled
    gc.collect()
    assert exported[0].tolist() == [-0.5, -1.25]


def test_completed_result_exports_only_the_final_draft_rows():
    q = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3) / 32
    expected = [b"\0" + row.numpy().astype("<f4", copy=False).tobytes() for row in q]
    result = ModelExecutionResult(
        output_tokens=torch.tensor([0, 1, 2]),
        output_lengths=torch.tensor([0, 1, 1]),
        next_input_ids=torch.tensor([[0, 0, 0], [1, 2, 3], [2, 1, 0]]),
        bootstrap_draft_probs=([1, 2], q),
    )
    exported = completed_result(
        result, serving_compiles=None, grammar_terminated_at=None
    )
    q.zero_()
    assert exported[4] == [[0, 0, 0], [1, 2, 3], [2, 1, 0]]
    assert exported[10] == dict(enumerate(expected, start=1))
    for index, payload in exported[10].items():
        assert unpack_draft_probs(payload) == expected[index - 1][1:]


def test_candidate_only_landing_has_no_draft_probabilities():
    assert unpack_draft_probs(None) is None


@pytest.mark.parametrize("payload", [b"", b"\x01" + bytes(4)])
def test_landing_rejects_unknown_draft_format(payload):
    with pytest.raises(ValueError, match="unknown draft bootstrap format"):
        unpack_draft_probs(payload)


@pytest.mark.parametrize("score_rows,packed_rows", [(1, 2), (2, 1)])
def test_completed_result_rejects_mismatched_binary_columns(score_rows, packed_rows):
    result = ModelExecutionResult(
        output_tokens=torch.tensor([3, 4], dtype=torch.int32),
        output_lengths=torch.tensor([1, 1], dtype=torch.int32),
        full_vocab_topk=torch.zeros((packed_rows, 6), dtype=torch.int32),
        full_vocab_logprobs=torch.zeros(score_rows, dtype=torch.float32),
    )
    with pytest.raises(ValueError, match="different lengths"):
        completed_result(result, serving_compiles=None, grammar_terminated_at=None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for D2H")
def test_packed_device_results_land_once_and_keep_independent_host_storage():
    from tokenspeed_kernel.ops.sampling import FullVocabTopK

    from tokenspeed.runtime.execution.types import ForwardLogprobs

    scorer = FullVocabTopK(k=2, vocab_block=8, form="direct", solution="torch")
    for count in (0, 2):
        logits = torch.arange(count * 8, dtype=torch.float32, device="cuda").reshape(
            count, 8
        )
        tokens = torch.zeros(count, dtype=torch.int64, device="cuda")
        rows, scores = scorer.prepare(logits).pack(tokens, prediction_rows=None)
        landed = ForwardLogprobs(
            full_vocab_topk=rows, full_vocab_logprobs=scores
        ).to_host()
        event = torch.cuda.Event()
        event.record()
        event.synchronize()
        expected_rows, expected_scores = rows.cpu(), scores.cpu()
        rows.zero_()
        scores.zero_()
        if count:
            assert landed.full_vocab_topk.is_pinned()
            assert landed.full_vocab_logprobs.is_pinned()
        assert torch.equal(landed.full_vocab_topk, expected_rows)
        assert torch.equal(
            landed.full_vocab_logprobs.view(torch.int32),
            expected_scores.view(torch.int32),
        )
