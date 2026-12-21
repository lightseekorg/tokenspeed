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

"""Rows past the current batch must never keep a prior batch's page ids.

CUDA-graph replay reads padded_bs rows straight off the draft router's
full-history stack (row i IS batch position i, so the req-pool sink row does
not shield it). A stale id left by an earlier, larger batch routes the
multi-step draft's KV writes into another request's pages; the victim then
mispredicts permanently (#955: M3 EAGLE3 accept 0.665 -> 0.0015). The
router's fill contract carries the scrub now: rows [actual_bs, bs) and every
idle row are the null page 0.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from test.runtime.cache_pool_test_utils import make_mha_pool_for_groups

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.model_executor import ModelExecutor
from tokenspeed.runtime.execution.types import DpForwardMetadata
from tokenspeed.runtime.layers.attention.backends.base import CachePoolBinding
from tokenspeed.runtime.layers.attention.backends.paged.cache_group_geometry import (
    CacheGroupGeometry,
)
from tokenspeed.runtime.layers.attention.backends.paged.router import CacheGroupRouter
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec

FULL = "full_attention"


class _Leaf(CachePoolBinding):
    """Metadata-only leaf stub (the scrub lives in the router's stack)."""

    kernel_page_size = 128
    max_num_pages = 4
    verify_floor = 1

    def __init__(self):
        self._init_pool_binding()

    def init_cuda_graph_state(self, max_bs):
        pass

    def refresh_decode_metadata(self, *args, **kwargs):
        pass

    def validate_cache_group_read_range(self, cache_pool, group_id):
        pass

    def decode_buffer_targets(self, bs):
        return None

    def set_request_slots(self, req_pool_indices):
        pass

    def init_forward_metadata_capture_cuda_graph(self, *args, **kwargs):
        pass


def _draft_router(rows: int = 8, *, device: str) -> CacheGroupRouter:
    router = CacheGroupRouter(
        None, is_draft=True, spec_num_tokens=4, device=device, consumed_group_ids=None
    )
    router.bind(
        CacheGroupGeometry(
            granularities={FULL: 128},
            attn_kinds={FULL: "full_history"},
            full_history_group_id=FULL,
            row_geometry={FULL: (128, 1)},
            windows={FULL: None},
        ),
        {FULL: _Leaf()},
    )
    router.set_cache_pool(
        make_mha_pool_for_groups(
            (CacheGroupSpec(FULL, "full_history", 128, 1, replayable=False),),
            device=device,
        )
    )
    router.init_cuda_graph_state(rows)
    return router


def _refresh(router, bs, actual_bs, table):
    router.refresh_decode_metadata(
        bs,
        actual_bs,
        torch.arange(bs, dtype=torch.int32, device=router.device),
        torch.ones(bs, dtype=torch.int32, device=router.device),
        forward_mode=ForwardMode.DECODE,
        block_tables={FULL: table} if table is not None else {},
    )


class TestDraftHistoryScrubTest:
    def test_smaller_batch_clears_prior_rows(self):
        router = _draft_router(device="cpu")
        _refresh(router, 8, 6, torch.full((6, 4), 7, dtype=torch.int32))
        _refresh(router, 8, 2, torch.full((2, 4), 3, dtype=torch.int32))
        view = router.draft_history_view()
        _pytest_expr_1 = (view.table[2:] == 0).all()
        _pytest_msg_2 = view.table
        assert _pytest_expr_1, _pytest_msg_2
        assert (view.table[:2] == 3).all()

    def test_padded_replay_rows_resolve_to_the_dummy_slot(self):
        router = _draft_router(device="cpu")
        _refresh(router, 8, 6, torch.full((6, 4), 7, dtype=torch.int32))
        _refresh(router, 4, 1, torch.full((1, 4), 3, dtype=torch.int32))
        out = torch.zeros(8, dtype=torch.int64)
        router.draft_write_locations_uniform(
            out, cache_start=torch.zeros(4, dtype=torch.int32), num_tokens=2
        )
        # Rows 1..3 are padding: their pages are null, so slots are 0.
        assert (out[2:].tolist()) == ([0] * 6)

    def test_idle_refresh_zeroes_every_row(self):
        router = _draft_router(device="cpu")
        _refresh(router, 8, 8, torch.full((8, 4), 9, dtype=torch.int32))
        _refresh(router, 8, 0, None)
        assert (router.draft_history_view().table == 0).all()


class TestInt64DraftSlots:
    @pytest.mark.parametrize("device", ["cpu", "npu", "cuda"])
    def test_uniform_draft_keeps_int64_scratch_and_published_slots(self, device):
        if device == "npu":
            pytest.importorskip("torch_npu")
            if not torch.npu.is_available():
                pytest.skip("NPU unavailable")
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        router = _draft_router(device=device)
        page = (1 << 31) // 128 + 1
        table = torch.tensor(
            [[page, 0, page, 0], [0] * 4, [page] * 4, [page] * 4],
            dtype=torch.int32,
            device=device,
        )
        _refresh(router, 4, 4, table)
        published = router.stacks.decode_locations(FULL, 4, 1)
        original = published.clone()
        pointer = published.data_ptr()
        starts = torch.tensor([126, 0, 512, 126], dtype=torch.int32, device=device)
        out = torch.full((18,), -7, dtype=torch.int64, device=device)
        result = router.draft_write_locations_uniform(out, starts, 4)
        assert result.data_ptr() == out.data_ptr() and result.dtype == torch.int64
        assert out.tolist() == (
            [page * 128 + 126, page * 128 + 127]
            + [0] * 10
            + [page * 128 + 126, page * 128 + 127, page * 128, page * 128 + 1]
            + [-7] * 2
        )
        assert published.data_ptr() == pointer
        torch.testing.assert_close(published, original)


class TestIdleReplayScrubTest:
    """A DP rank that served a large batch and then goes idle replays the
    captured drafter graph at padded_bs while another rank decodes; the idle
    refresh must present null rows to the drafter's recorded kernels."""

    def test_idle_replay_sees_zeroed_rows(self):
        padded_bs = 4
        captured = {}
        router = _draft_router(device="cpu")
        _refresh(router, 8, 6, torch.full((6, 4), 7, dtype=torch.int32))

        class _Step:
            def can_run(self, bs, ctx):
                return True

            def padded_bs(self, bs, ctx):
                return padded_bs

            def __call__(self, bs, ctx, sampling_info, **extend_kwargs):
                # The runner's idle metadata prep refreshed the draft router
                # with placeholders before this call; snapshot what the
                # drafter's recorded kernels would read.
                captured["extend_kwargs"] = extend_kwargs
                captured["attn_backend"] = ctx.attn_backend
                _refresh(router, padded_bs, 0, None)
                captured["rows"] = router.draft_history_view().table[:padded_bs].clone()

        ex = SimpleNamespace(
            attn_backend=object(),
            token_to_kv_pool=None,
            input_buffers=SimpleNamespace(
                req_pool_indices_buf=torch.zeros(8, dtype=torch.int64),
                extend_prefix_lens_buf=torch.zeros(8, dtype=torch.int32),
                extend_prefix_lens_cpu=torch.zeros(8, dtype=torch.int32),
                extend_seq_lens_buf=torch.zeros(8, dtype=torch.int32),
                extend_seq_lens_cpu=torch.zeros(8, dtype=torch.int32),
                extend_replay_lens_cpu=torch.zeros(8, dtype=torch.int32),
                extend_prompt_lens_cpu=torch.zeros(8, dtype=torch.int32),
                fill_dummy_decode_buffers=lambda batch_size, total_tokens: None,
            ),
            runtime_states=SimpleNamespace(
                valid_cache_lengths=torch.zeros(8, dtype=torch.int32),
                input_vocab_size=32,
                vocab_size=32,
            ),
            device="cpu",
            device_module=torch.cpu,
            default_stream=torch.cpu.current_stream(),
            execution_stream=torch.cpu.Stream(),
            config=SimpleNamespace(output_length=1),
            capturable_grammar=None,
            forward_step=_Step(),
        )
        ModelExecutor.execute_idle_forward(
            ex,
            DpForwardMetadata(
                prompt_logprob_ranks=frozenset(),
                global_num_tokens=[0],
                global_batch_size=[0],
                global_num_decodes=[0],
                global_forward_mode=[int(ForwardMode.IDLE)],
                all_decode_or_idle=True,
                all_extend=False,
                need_idle_forward=True,
            ),
        )
        _pytest_expr_3 = (captured["rows"] == 0).all()
        _pytest_msg_4 = captured["rows"]
        assert _pytest_expr_3, _pytest_msg_4
        assert (captured["attn_backend"]) is (ex.attn_backend)
        # The idle replay hands the runner empty extend slices, never None.
        extend_kwargs = captured["extend_kwargs"]
        assert (extend_kwargs["extend_with_prefix"]) is (False)
        for name in (
            "extend_prefix_lens",
            "extend_prefix_lens_cpu",
            "extend_seq_lens",
            "extend_seq_lens_cpu",
        ):
            _pytest_first_5 = extend_kwargs[name].numel()
            _pytest_second_6 = 0
            _pytest_msg_7 = name
            assert _pytest_first_5 == _pytest_second_6, _pytest_msg_7
        # And the runner's required host tables: no request, no groups.
        assert (extend_kwargs["block_tables_cpu"]) == ({})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
