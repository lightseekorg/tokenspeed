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

"""Tests for slot-indexed state block tables, in-graph decode refresh, and in-graph verify commit."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

_TEST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _TEST_DIR)
sys.path.insert(0, os.path.dirname(_TEST_DIR))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-1gpu")

from test.runtime.test_gdn_state_paging import (  # noqa: E402
    _ContractPool,
    _mamba_config_pair,
)

from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.layers.attention.backends.cache_metadata import (  # noqa: E402
    BatchBlockTables,
    CacheBatchMetadata,
)
from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (  # noqa: E402
    HybridLinearAttnBackend,
)
from tokenspeed.runtime.layers.attention.backends.state.gdn import (  # noqa: E402
    GdnAttnBackend,
)
from tokenspeed.runtime.layers.attention.backends.state.mamba import (  # noqa: E402
    MambaAttnBackend,
)
from tokenspeed.runtime.layers.attention.configs.linear_attn import (  # noqa: E402
    LinearAttnConfig,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (  # noqa: E402
    CacheRuntimeContract,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (  # noqa: E402
    CacheGroupSpec,
)
from tokenspeed.runtime.utils.torch_memory_saver_adapter import (  # noqa: E402
    TorchMemorySaverAdapter,
)

STATE_G0 = "linear_attention_0"
STATE_G1 = "linear_attention_1"


class _StateForwardOp:
    """Minimal forward-op stand-in exposing scheduler block-table views."""

    def __init__(self, slots, windows, spans) -> None:
        self.request_pool_indices = slots
        self._windows = windows
        self._spans = spans

    def block_table_windows(self):
        return self._windows

    def block_table_spans(self):
        return self._spans


def _make_state_pool(
    device: str,
    *,
    num_groups: int = 1,
    num_pages: int = 64,
    heads: int = 4,
    head_dim: int = 128,
    conv_width: int = 4,
    ssm_dtype: torch.dtype = torch.float32,
    saver: TorchMemorySaverAdapter | None = None,
) -> _ContractPool:
    channels = 3 * heads * head_dim
    components = {}
    gids = [STATE_G0] if num_groups == 1 else [STATE_G0, STATE_G1]
    for layer_id, gid in enumerate(gids):
        conv = torch.zeros(
            (num_pages, channels, conv_width - 1), dtype=torch.bfloat16, device=device
        )
        ssm = torch.zeros(
            (num_pages, heads, head_dim, head_dim), dtype=ssm_dtype, device=device
        )
        components[layer_id] = (gid, conv, ssm)
    pool = _ContractPool(components)
    if saver is not None:
        pool.arena.memory_saver_adapter = saver
    return pool


def _make_state_contract(
    group_ids: tuple[str, ...], pages: int = 64
) -> CacheRuntimeContract:
    specs = tuple(
        CacheGroupSpec(
            group_id=gid,
            attn_kind="state",
            rows_per_page=None,
            entry_stride_tokens=None,
            sliding_window_tokens=None,
            shard_count=1,
            replayable=False,
        )
        for gid in group_ids
    )
    return CacheRuntimeContract(
        group_specs=specs,
        prefix_granularity=64,
        num_lcm_blocks=pages - 1,
        token_capacity=(pages - 1) * 64,
        group_page_counts={gid: pages for gid in group_ids},
        group_packing={gid: 1 for gid in group_ids},
    )


def _make_mamba_backend(
    device: str,
    *,
    num_groups: int = 1,
    max_bs: int = 8,
    num_slots: int = 16,
    spec_tokens: int = 1,
    replay_ssm: bool = False,
    is_draft: bool = False,
    cls=MambaAttnBackend,
    history_capacity: int | None = None,
    defer_recurrent_state: bool = False,
    ssm_dtype: torch.dtype = torch.float32,
    saver: TorchMemorySaverAdapter | None = None,
):
    pool = _make_state_pool(
        device,
        num_groups=num_groups,
        ssm_dtype=ssm_dtype,
        saver=saver,
    )
    config, spec = _mamba_config_pair(
        torch,
        heads=4,
        head_dim=128,
        spec_tokens=spec_tokens,
        max_bs=max_bs,
        device=device,
        replay_ssm=replay_ssm,
    )
    layer_ids = tuple(range(num_groups))
    linear = replace(
        config.component(LinearAttnConfig),
        layer_ids=layer_ids,
        history_capacity=history_capacity,
    )
    config = replace(config, is_draft=is_draft, components=(spec, linear))
    if cls is GdnAttnBackend:
        backend = GdnAttnBackend(
            config,
            spec,
            writes_state_checkpoints_in_forward=False,
            defer_recurrent_state=defer_recurrent_state,
        )
    else:
        backend = cls(config, spec)
    backend.set_kv_pool(pool)
    backend.init_cuda_graph_state(max_bs, incremental_slot_count=num_slots)
    return backend, pool


# ----------------------------------------------------------------------
# G5-state: Persistent Slot-Indexed State Block Tables + Delta H2D
# ----------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_state_slot_tables_zero_h2d_on_unchanged_and_delta_updates(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires GPU")
    backend, _ = _make_mamba_backend(device, num_groups=2, max_bs=4, num_slots=16)
    contract = _make_state_contract((STATE_G0, STATE_G1))

    op1 = _StateForwardOp(
        slots=[3, 11],
        windows={
            STATE_G0: (np.array([[10, 11], [0, 21]], dtype=np.int32), 2),
            STATE_G1: (np.array([[30, 31], [0, 41]], dtype=np.int32), 2),
        },
        spans={
            STATE_G0: np.array([[0, 2], [0, 2]], dtype=np.int32),
            STATE_G1: np.array([[0, 2], [0, 2]], dtype=np.int32),
        },
    )
    st1 = backend.prepare_incremental_decode_tables(op1, [101, 102])
    assert set(st1) == {STATE_G0, STATE_G1}
    assert st1[STATE_G0].row_slots is None and st1[STATE_G0].row_pages is None
    assert backend._slot_state_tables[0, 3].cpu().tolist() == [10, 11]
    assert backend._slot_state_tables[0, 11].cpu().tolist() == [0, 21]
    assert backend._slot_state_tables[1, 3].cpu().tolist() == [30, 31]
    assert backend._slot_state_tables[1, 11].cpu().tolist() == [0, 41]

    # CacheBatchMetadata skips dense upload completely when all groups are in slot_tables.
    meta1 = CacheBatchMetadata.from_forward_op(
        op1,
        device=device,
        contract=contract,
        num_requests=2,
        validate_page_ids=False,
        host_tables=False,
        slot_tables=st1,
    )
    bt1 = meta1.tables(active_forward_op=op1)
    assert isinstance(bt1, BatchBlockTables)
    assert len(bt1) == 0
    assert set(bt1.slot_tables) == {STATE_G0, STATE_G1}

    # Unchanged steady-state decode: 0 pinned allocs, 0 H2D copies, 0 scatter kernels!
    with (
        patch(
            "tokenspeed.runtime.layers.attention.backends.slot_tables.update_slot_state_tables",
            side_effect=AssertionError("scatter kernel should not launch"),
        ),
        patch.object(
            torch.Tensor,
            "to",
            side_effect=AssertionError("H2D .to() should not be called"),
        ),
    ):
        st_same = backend.prepare_incremental_decode_tables(op1, [101, 102])
    assert set(st_same) == {STATE_G0, STATE_G1}

    # Checkpoint rotation on slot 3 only (s0: 10->0 for G0, 30->0 for G1); slot 11 unchanged.
    op2 = _StateForwardOp(
        slots=[3, 11],
        windows={
            STATE_G0: (np.array([[0, 11], [0, 21]], dtype=np.int32), 2),
            STATE_G1: (np.array([[0, 31], [0, 41]], dtype=np.int32), 2),
        },
        spans={
            STATE_G0: np.array([[0, 2], [0, 2]], dtype=np.int32),
            STATE_G1: np.array([[0, 2], [0, 2]], dtype=np.int32),
        },
    )
    seen_updates: list[int] = []
    from tokenspeed_kernel.ops.metadata.state_decode import (
        update_slot_state_tables as real_update,
    )

    def _spy_update(slot_tables, updates):
        seen_updates.append(int(updates.shape[0]))
        real_update(slot_tables, updates)

    with patch(
        "tokenspeed.runtime.layers.attention.backends.slot_tables.update_slot_state_tables",
        side_effect=_spy_update,
    ):
        backend.prepare_incremental_decode_tables(op2, [101, 102])
    # Only the 2 changed (group, slot=3) entries uploaded, not slot 11!
    assert seen_updates == [2]
    assert backend._slot_state_tables[0, 3].cpu().tolist() == [0, 11]
    assert backend._slot_state_tables[1, 3].cpu().tolist() == [0, 31]

    # Retraction restore into slot 11 with same admission_id invalidates mirror.
    backend.import_slot_state(
        11, torch.empty((0,), dtype=torch.uint8), None, admission_id=102
    )
    op3 = _StateForwardOp(
        slots=[3, 11],
        windows={
            STATE_G0: (np.array([[0, 11], [0, 21]], dtype=np.int32), 2),
            STATE_G1: (np.array([[0, 31], [0, 41]], dtype=np.int32), 2),
        },
        spans={
            STATE_G0: np.array([[0, 2], [0, 2]], dtype=np.int32),
            STATE_G1: np.array([[0, 2], [0, 2]], dtype=np.int32),
        },
    )
    seen_updates.clear()
    with patch(
        "tokenspeed.runtime.layers.attention.backends.slot_tables.update_slot_state_tables",
        side_effect=_spy_update,
    ):
        backend.prepare_incremental_decode_tables(op3, [101, 102])
    assert seen_updates == [2]

    # Slot reuse with a new admission_id re-uploads even if page IDs happen to match.
    seen_updates.clear()
    with patch(
        "tokenspeed.runtime.layers.attention.backends.slot_tables.update_slot_state_tables",
        side_effect=_spy_update,
    ):
        backend.prepare_incremental_decode_tables(op3, [101, 999])
    assert seen_updates == [2]

    # reset_incremental_slot_tables invalidates all slots.
    backend.reset_incremental_slot_tables()
    seen_updates.clear()
    with patch(
        "tokenspeed.runtime.layers.attention.backends.slot_tables.update_slot_state_tables",
        side_effect=_spy_update,
    ):
        backend.prepare_incremental_decode_tables(op3, [101, 999])
    assert seen_updates == [4]


def test_state_empty_window_evicted_and_unallocated_slots():
    backend, _ = _make_mamba_backend("cpu", num_groups=1, max_bs=4, num_slots=16)
    spans = np.array([[1, 1]], dtype=np.int32)
    op = _StateForwardOp(
        slots=[2],
        windows={STATE_G0: (np.empty((1, 0), dtype=np.int32), 2)},
        spans={STATE_G0: spans},
    )
    tables = backend.prepare_incremental_decode_tables(op, [5])
    assert tables[STATE_G0].slot_table[2].tolist() == [0, -1]
    assert backend.prepare_incremental_decode_tables(op, [5]) is tables
    spans[0] = (2, 2)
    backend.prepare_incremental_decode_tables(op, [5])
    assert tables[STATE_G0].slot_table[2].tolist() == [0, 0]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_set_cache_pool_rebind_rebuilds_slot_state_tables(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires GPU")
    backend, _ = _make_mamba_backend(device, num_groups=1, max_bs=4, num_slots=16)
    old_ptr = backend._slot_state_tables.data_ptr()

    op = _StateForwardOp(
        slots=[2],
        windows={STATE_G0: (np.array([[5, 6]], dtype=np.int32), 2)},
        spans={STATE_G0: np.array([[0, 2]], dtype=np.int32)},
    )
    backend.prepare_incremental_decode_tables(op, [1])
    assert backend._slot_state_tables[0, 2].cpu().tolist() == [5, 6]

    # Rebind to a fresh pool with matching geometry: clears slot tables & mirror.
    new_pool = _make_state_pool(device, num_groups=1)
    backend.set_cache_pool(new_pool)
    assert backend._slot_state_tables is None
    assert not backend.prepare_incremental_decode_tables(op, [1])

    backend.init_cuda_graph_state(4, incremental_slot_count=16)
    assert backend._slot_state_tables is not None
    assert (backend._slot_state_tables == -1).all()
    if device == "cuda":
        # Re-upload works cleanly after rebind.
        backend.prepare_incremental_decode_tables(op, [1])
        assert backend._slot_state_tables[0, 2].cpu().tolist() == [5, 6]
    del old_ptr


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_eager_refresh_decode_metadata_consumes_slot_tables_with_stopped_mask(
    device: str,
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires GPU")
    backend, _ = _make_mamba_backend(device, num_groups=2, max_bs=4, num_slots=16)
    contract = _make_state_contract((STATE_G0, STATE_G1))

    stopped = torch.zeros((16,), dtype=torch.bool, device=device)
    stopped[11] = True
    backend.bind_request_stop_flags(stopped)

    op = _StateForwardOp(
        slots=[3, 11],
        windows={
            STATE_G0: (np.array([[10, 11], [20, 21]], dtype=np.int32), 2),
            STATE_G1: (np.array([[0, 31], [40, 41]], dtype=np.int32), 2),
        },
        spans={
            STATE_G0: np.array([[0, 2], [0, 2]], dtype=np.int32),
            STATE_G1: np.array([[0, 2], [0, 2]], dtype=np.int32),
        },
    )
    st = backend.prepare_incremental_decode_tables(op, [1, 2])
    meta = CacheBatchMetadata.from_forward_op(
        op,
        device=device,
        contract=contract,
        num_requests=2,
        validate_page_ids=False,
        host_tables=False,
        slot_tables=st,
    )
    req_slots = torch.tensor([3, 11, 0, 0], dtype=torch.int64, device=device)
    seq_lens = torch.tensor([8, 8, 1, 1], dtype=torch.int32, device=device)
    backend.refresh_decode_metadata(
        4,
        2,
        req_slots,
        seq_lens,
        forward_mode=ForwardMode.DECODE,
        block_tables=meta.tables(active_forward_op=op),
        for_graph_replay=True,
    )
    assert backend.state_in_tables[3].cpu().tolist() == [
        [10, -1, -1, -1],
        [31, -1, -1, -1],
    ]
    assert backend.state_out_tables[3].cpu().tolist() == [
        [11, -1, -1, -1],
        [31, -1, -1, -1],
    ]
    assert backend.query_start_loc_list[3].cpu().tolist() == [0, 1, 2, 2, 2]


# ----------------------------------------------------------------------
# G6-state: supports_in_graph_decode_refresh + In-Graph Refresh + Hybrid
# ----------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_supports_in_graph_decode_refresh_matrix() -> None:
    # 1. Ordinary MambaAttnBackend on CUDA -> True; CPU -> False; draft -> False.
    mamba_cuda, _ = _make_mamba_backend("cuda", spec_tokens=1)
    assert mamba_cuda.supports_in_graph_decode_refresh() is True

    mamba_cpu, _ = _make_mamba_backend("cpu", spec_tokens=1)
    assert mamba_cpu.supports_in_graph_decode_refresh() is False

    mamba_draft, _ = _make_mamba_backend("cuda", spec_tokens=1, is_draft=True)
    assert mamba_draft.supports_in_graph_decode_refresh() is False

    # 2. Ordinary GDN (spec=1 and staged/ReplaySSM spec=4, no retained history) -> True.
    gdn_plain, _ = _make_mamba_backend("cuda", spec_tokens=1, cls=GdnAttnBackend)
    assert gdn_plain.supports_in_graph_decode_refresh() is True

    gdn_verify, _ = _make_mamba_backend(
        "cuda", spec_tokens=4, replay_ssm=True, cls=GdnAttnBackend
    )
    assert gdn_verify.supports_in_graph_decode_refresh() is True

    # 3. GDN with retained history or deferred recurrent state -> False.
    gdn_retained, _ = _make_mamba_backend(
        "cuda", spec_tokens=4, history_capacity=16, cls=GdnAttnBackend
    )
    assert gdn_retained.supports_in_graph_decode_refresh() is False
    assert gdn_retained.prepare_graph_state_commit(4) is None

    gdn_deferred, _ = _make_mamba_backend(
        "cuda",
        spec_tokens=4,
        replay_ssm=True,
        defer_recurrent_state=True,
        cls=GdnAttnBackend,
    )
    assert gdn_deferred.supports_in_graph_decode_refresh() is False
    assert gdn_deferred.prepare_graph_state_commit(4) is None

    # 4. KDA -> False (always uses retained history).
    from test.runtime.conftest import make_kimi_pool
    from test.runtime.test_kimi_k3_kda import _backend_config

    from tokenspeed.runtime.layers.attention.backends.state.kda import KdaAttnBackend

    kda_cfg, kda_spec = _backend_config("cuda")
    kda_cfg = replace(kda_cfg, max_bs=4, max_resident_requests=8)
    kda = KdaAttnBackend(
        kda_cfg,
        kda_spec,
        enable_prefill_graph=False,
        kda_backend="auto",
        writes_state_checkpoints_in_forward=False,
    )
    kda.set_kv_pool(make_kimi_pool("cuda", usable_pages=24))
    kda.init_cuda_graph_state(4, incremental_slot_count=10)
    assert kda.supports_in_graph_decode_refresh() is False
    assert kda.prepare_graph_state_commit(4) is None

    # 5. HybridLinearAttnBackend conjunction & delegation.
    class _FakeFullBackend:
        def __init__(self, supported: bool) -> None:
            self.device = "cuda"
            self._supported = supported
            self.calls: list[dict] = []

        def supports_in_graph_decode_refresh(self) -> bool:
            return self._supported

        def refresh_decode_metadata_in_graph(self, **kwargs) -> None:
            self.calls.append(kwargs)

        def prepare_incremental_decode_tables(self, forward_op, admission_ids):
            del forward_op, admission_ids
            return {"full_attention": "full_slot_table"}

    full_yes = _FakeFullBackend(True)
    full_no = _FakeFullBackend(False)
    hybrid_yes = HybridLinearAttnBackend(full_yes, gdn_plain, full_attn_layers=[0])
    hybrid_no_full = HybridLinearAttnBackend(full_no, gdn_plain, full_attn_layers=[0])
    hybrid_no_lin = HybridLinearAttnBackend(
        full_yes, gdn_retained, full_attn_layers=[0]
    )
    assert hybrid_yes.supports_in_graph_decode_refresh() is True
    assert hybrid_no_full.supports_in_graph_decode_refresh() is False
    assert hybrid_no_lin.supports_in_graph_decode_refresh() is False

    op = _StateForwardOp(
        slots=[2],
        windows={STATE_G0: (np.array([[7, 8]], dtype=np.int32), 2)},
        spans={STATE_G0: np.array([[0, 2]], dtype=np.int32)},
    )
    combined = hybrid_yes.prepare_incremental_decode_tables(op, [55])
    assert combined["full_attention"] == "full_slot_table"
    assert STATE_G0 in combined

    actual_bs_dev = torch.tensor([1], dtype=torch.int32, device="cuda")
    req_slots = torch.tensor([2, 0, 0, 0], dtype=torch.int64, device="cuda")
    seq_lens = torch.tensor([5, 1, 1, 1], dtype=torch.int32, device="cuda")
    stopped = torch.zeros((16,), dtype=torch.bool, device="cuda")
    hybrid_yes.refresh_decode_metadata_in_graph(
        padded_bs=4,
        actual_bs_dev=actual_bs_dev,
        req_pool_indices=req_slots,
        seq_lens=seq_lens,
        stopped=stopped,
    )
    assert len(full_yes.calls) == 1
    assert gdn_plain.state_in_tables[3].cpu().tolist() == [[7, -1, -1, -1]]
    assert gdn_plain.state_out_tables[3].cpu().tolist() == [[8, -1, -1, -1]]
    assert gdn_plain.query_start_loc_list[3].cpu().tolist() == [0, 1, 1, 1, 1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_in_graph_state_decode_refresh_capture_replay_and_no_jit() -> None:
    from tokenspeed_kernel.ops.metadata.state_decode import (
        _refresh_state_decode_metadata_kernel,
        _update_slot_state_tables_kernel,
    )

    sys.path.insert(
        0,
        str(Path(__file__).resolve().parents[2] / "tokenspeed-kernel" / "test"),
    )
    from utils import assert_no_triton_compile

    backend, _ = _make_mamba_backend(
        "cuda", num_groups=2, max_bs=8, num_slots=16, spec_tokens=1, cls=GdnAttnBackend
    )
    backend.warmup_decode_kernels()

    padded_bs = 4
    actual_bs_dev = torch.zeros((1,), dtype=torch.int32, device="cuda")
    req_slots = torch.zeros((padded_bs,), dtype=torch.int64, device="cuda")
    seq_lens = torch.ones((padded_bs,), dtype=torch.int32, device="cuda")
    stopped = torch.zeros((16,), dtype=torch.bool, device="cuda")

    with (
        assert_no_triton_compile(_update_slot_state_tables_kernel),
        assert_no_triton_compile(_refresh_state_decode_metadata_kernel),
    ):
        # Capture refresh_decode_metadata_in_graph directly into a CUDA graph.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            backend.refresh_decode_metadata_in_graph(
                padded_bs=padded_bs,
                actual_bs_dev=actual_bs_dev,
                req_pool_indices=req_slots,
                seq_lens=seq_lens,
                stopped=stopped,
            )

        # Replay 1: 3 live requests, slot 6 stopped, slot 2 has checkpoint rotation.
        op1 = _StateForwardOp(
            slots=[2, 6, 9],
            windows={
                STATE_G0: (np.array([[10, 11], [20, 21], [0, 31]], dtype=np.int32), 2),
                STATE_G1: (np.array([[40, 41], [50, 51], [0, 61]], dtype=np.int32), 2),
            },
            spans={
                STATE_G0: np.array([[0, 2], [0, 2], [0, 2]], dtype=np.int32),
                STATE_G1: np.array([[0, 2], [0, 2], [0, 2]], dtype=np.int32),
            },
        )
        backend.prepare_incremental_decode_tables(op1, [1, 2, 3])
        req_slots.copy_(torch.tensor([2, 6, 9, 0], dtype=torch.int64, device="cuda"))
        actual_bs_dev.fill_(3)
        stopped.zero_()
        stopped[6] = True
        graph.replay()
        torch.cuda.synchronize()
        assert backend.state_in_tables[padded_bs - 1].cpu().tolist() == [
            [10, -1, 31, -1],
            [40, -1, 61, -1],
        ]
        assert backend.state_out_tables[padded_bs - 1].cpu().tolist() == [
            [11, -1, 31, -1],
            [41, -1, 61, -1],
        ]
        assert backend.query_start_loc_list[padded_bs - 1].cpu().tolist() == [
            0,
            1,
            2,
            3,
            3,
        ]

        # Replay 2: slot 2 rotates to in-place (0, 11); actual_bs = 2, unstop slot 6.
        op2 = _StateForwardOp(
            slots=[2, 6],
            windows={
                STATE_G0: (np.array([[0, 11], [20, 21]], dtype=np.int32), 2),
                STATE_G1: (np.array([[0, 41], [50, 51]], dtype=np.int32), 2),
            },
            spans={
                STATE_G0: np.array([[0, 2], [0, 2]], dtype=np.int32),
                STATE_G1: np.array([[0, 2], [0, 2]], dtype=np.int32),
            },
        )
        backend.prepare_incremental_decode_tables(op2, [1, 2])
        stopped.zero_()
        actual_bs_dev.fill_(2)
        graph.replay()
        torch.cuda.synchronize()
        assert backend.state_in_tables[padded_bs - 1].cpu().tolist() == [
            [11, 20, -1, -1],
            [41, 50, -1, -1],
        ]
        assert backend.state_out_tables[padded_bs - 1].cpu().tolist() == [
            [11, 21, -1, -1],
            [41, 51, -1, -1],
        ]
        assert backend.query_start_loc_list[padded_bs - 1].cpu().tolist() == [
            0,
            1,
            2,
            2,
            2,
        ]


# ----------------------------------------------------------------------
# G4: Zero-Alloc In-Graph State Verify Commit (`prepare_graph_state_commit`)
# ----------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("replay_ssm", [False, True])
def test_g4_graph_state_commit_zero_alloc_and_cuda_graph_parity(
    replay_ssm: bool,
) -> None:
    from tokenspeed_kernel.ops.attention.gdn import gdn_replay_commit_supported

    if replay_ssm and not gdn_replay_commit_supported(
        torch.bfloat16, num_householder=1, decay_lower_bound=None
    ):
        pytest.skip("GDN ReplaySSM kernel unavailable")

    torch.manual_seed(42)
    padded_bs, width = 4, 3
    heads, head_dim, conv_width = 4, 128, 4
    channels = 3 * heads * head_dim
    ssm_dtype = torch.bfloat16 if replay_ssm else torch.float32

    # Build two identical backends: one runs in-graph commit, one runs eager reference.
    graph_backend, graph_pool = _make_mamba_backend(
        "cuda",
        num_groups=1,
        max_bs=padded_bs,
        num_slots=16,
        spec_tokens=width,
        replay_ssm=replay_ssm,
        cls=GdnAttnBackend,
        ssm_dtype=ssm_dtype,
    )
    eager_backend, eager_pool = _make_mamba_backend(
        "cuda",
        num_groups=1,
        max_bs=padded_bs,
        num_slots=16,
        spec_tokens=width,
        replay_ssm=replay_ssm,
        cls=GdnAttnBackend,
        ssm_dtype=ssm_dtype,
    )

    # Seed identical initial conv and recurrent states in both pools.
    conv_g, ssm_g = graph_pool.get_component(0, "conv_state"), graph_pool.get_component(
        0, "recurrent_state"
    )
    conv_e, ssm_e = eager_pool.get_component(0, "conv_state"), eager_pool.get_component(
        0, "recurrent_state"
    )
    conv_g.copy_(0.1 * torch.randn_like(conv_g))
    ssm_g.copy_(0.05 * torch.randn_like(ssm_g))
    conv_g[0].zero_()
    ssm_g[0].zero_()
    conv_e.copy_(conv_g)
    ssm_e.copy_(ssm_g)

    graph_backend.preallocate_verify_workspace(padded_bs, width)
    eager_backend.preallocate_verify_workspace(padded_bs, width)
    graph_backend.warmup_decode_kernels()
    eager_backend.warmup_decode_kernels()

    # Build synthetic per-token verify inputs (fixed addresses for CUDA graph).
    mixed_qkv = torch.randn(
        padded_bs * width, channels, dtype=torch.bfloat16, device="cuda"
    )
    conv_weights = 0.2 * torch.randn(
        channels, conv_width, dtype=torch.bfloat16, device="cuda"
    )
    a = torch.randn(padded_bs * width, heads, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(padded_bs * width, heads, dtype=torch.bfloat16, device="cuda")
    A_log = 0.1 * torch.randn(heads, dtype=torch.float32, device="cuda")
    dt_bias = 0.1 * torch.randn(heads, dtype=torch.float32, device="cuda")

    def run_layer(backend, pool):
        return backend.forward_decode(
            None,
            None,
            None,
            layer=None,
            token_to_kv_pool=pool,
            bs=padded_bs,
            mixed_qkv=mixed_qkv,
            conv_weights=conv_weights,
            bias=None,
            activation="silu",
            key_dim=heads * head_dim,
            value_dim=heads * head_dim,
            attention_tp_size=1,
            head_k_dim=head_dim,
            head_v_dim=head_dim,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            D=None,
            layer_id=0,
            seq_len=padded_bs * width,
        )

    actual_bs_dev = torch.zeros((1,), dtype=torch.int32, device="cuda")
    req_slots = torch.zeros((padded_bs,), dtype=torch.int64, device="cuda")
    seq_lens = torch.full((padded_bs,), 12, dtype=torch.int32, device="cuda")
    stopped = torch.zeros((16,), dtype=torch.bool, device="cuda")
    accept_lengths = torch.zeros((padded_bs,), dtype=torch.int32, device="cuda")

    # Warmup on padding rows (actual_bs_dev == 0) so all kernels & ReplaySSM params init cleanly.
    graph_backend.init_forward_metadata_capture_cuda_graph(
        padded_bs, req_slots, seq_lens, ForwardMode.DECODE
    )
    graph_backend.refresh_decode_metadata_in_graph(
        padded_bs=padded_bs,
        actual_bs_dev=actual_bs_dev,
        req_pool_indices=req_slots,
        seq_lens=seq_lens,
        stopped=stopped,
    )
    run_layer(graph_backend, graph_pool)
    graph_commit = graph_backend.prepare_graph_state_commit(padded_bs)
    assert graph_commit is not None
    with graph_commit.during_draft(accept_lengths):
        pass
    torch.cuda.synchronize()

    # Check ZERO dynamic GPU allocations inside during_draft / commit_verified_state!
    torch.cuda.reset_peak_memory_stats()
    allocs_before = torch.cuda.memory_stats()["allocation.all.allocated"]
    with graph_commit.during_draft(accept_lengths):
        pass
    allocs_after = torch.cuda.memory_stats()["allocation.all.allocated"]
    assert (
        allocs_after == allocs_before
    ), f"commit_verified_state made {allocs_after - allocs_before} dynamic GPU allocations"

    # Capture refresh + verify forward + in-graph state commit into ONE CUDA graph!
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_backend.refresh_decode_metadata_in_graph(
            padded_bs=padded_bs,
            actual_bs_dev=actual_bs_dev,
            req_pool_indices=req_slots,
            seq_lens=seq_lens,
            stopped=stopped,
        )
        run_layer(graph_backend, graph_pool)
        with graph_commit.during_draft(accept_lengths):
            pass

    # Prepare replay: 3 live requests (slots 2, 5, 8) + 1 padding row (row 3).
    # Row 0 (slot 2): cp=10 -> live=11, accepts 2 tokens.
    # Row 1 (slot 5): in-place (0, 22), accepts 3 tokens.
    # Row 2 (slot 8): cp=30 -> live=31, accepts 0 tokens (must NOT modify page 31!).
    # Row 3 (padding): slot 12 has page 41 in slot table (must NOT modify page 41!).
    op = _StateForwardOp(
        slots=[2, 5, 8, 12],
        windows={
            STATE_G0: (
                np.array([[10, 11], [0, 22], [30, 31], [0, 41]], dtype=np.int32),
                2,
            )
        },
        spans={STATE_G0: np.array([[0, 2], [0, 2], [0, 2], [0, 2]], dtype=np.int32)},
    )
    graph_backend.prepare_incremental_decode_tables(op, [1, 2, 3, 4])
    page31_conv_before = conv_g[31].clone()
    page31_ssm_before = ssm_g[31].clone()
    page41_conv_before = conv_g[41].clone()
    page41_ssm_before = ssm_g[41].clone()

    req_slots.copy_(torch.tensor([2, 5, 8, 12], dtype=torch.int64, device="cuda"))
    actual_bs_dev.fill_(3)
    accept_lengths.copy_(torch.tensor([2, 3, 0, 2], dtype=torch.int32, device="cuda"))

    graph_commit.prepare_replay()
    graph.replay()
    torch.cuda.synchronize()

    # Zero-count row (page 31) and padding row (page 41) MUST remain untouched!
    assert torch.equal(conv_g[31], page31_conv_before)
    assert torch.equal(ssm_g[31], page31_ssm_before)
    assert torch.equal(conv_g[41], page41_conv_before)
    assert torch.equal(ssm_g[41], page41_ssm_before)

    # Compare committed live rows (pages 11 and 22) against eager reference!
    eager_tables = torch.tensor([[10, 11], [0, 22]], dtype=torch.int32, device="cuda")
    eager_backend.refresh_decode_metadata(
        padded_bs,
        2,
        req_slots,
        seq_lens,
        forward_mode=ForwardMode.DECODE,
        block_tables={STATE_G0: eager_tables},
        for_graph_replay=False,
    )
    run_layer(eager_backend, eager_pool)
    eager_backend.commit_verified_state(
        torch.tensor([2, 3], dtype=torch.int32, device="cuda"), accepted_path=None
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(conv_g[11], conv_e[11], atol=0, rtol=0)
    torch.testing.assert_close(ssm_g[11], ssm_e[11], atol=0, rtol=0)
    torch.testing.assert_close(conv_g[22], conv_e[22], atol=0, rtol=0)
    torch.testing.assert_close(ssm_g[22], ssm_e[22], atol=0, rtol=0)

    # Rebinding or re-initializing invalidates stale GraphStateCommit bindings.
    graph_backend.init_cuda_graph_state(padded_bs, incremental_slot_count=16)
    with pytest.raises(RuntimeError, match="stale"):
        graph_commit.prepare_replay()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_g4_eager_commit_above_max_bs_preserves_captured_scratch_pointers() -> None:
    """Eager commit with bs > max_bs must not reallocate graph-captured scratch."""
    torch.manual_seed(7)
    max_bs, width = 2, 3
    heads, head_dim, conv_width = 4, 128, 4
    channels = 3 * heads * head_dim
    backend, pool = _make_mamba_backend(
        "cuda",
        num_groups=1,
        max_bs=max_bs,
        num_slots=16,
        spec_tokens=width,
        replay_ssm=False,
        cls=GdnAttnBackend,
        ssm_dtype=torch.float32,
    )
    conv, ssm = pool.get_component(0, "conv_state"), pool.get_component(
        0, "recurrent_state"
    )
    conv.copy_(0.1 * torch.randn_like(conv))
    ssm.copy_(0.05 * torch.randn_like(ssm))
    conv[0].zero_()
    ssm[0].zero_()
    eager_bs = 4
    backend.preallocate_verify_workspace(eager_bs, width)
    backend.warmup_decode_kernels()

    actual_bs_dev = torch.zeros((1,), dtype=torch.int32, device="cuda")
    req_slots = torch.zeros((max_bs,), dtype=torch.int64, device="cuda")
    seq_lens = torch.full((max_bs,), 12, dtype=torch.int32, device="cuda")
    stopped = torch.zeros((16,), dtype=torch.bool, device="cuda")
    accept_lengths = torch.zeros((max_bs,), dtype=torch.int32, device="cuda")

    backend.init_forward_metadata_capture_cuda_graph(
        max_bs, req_slots, seq_lens, ForwardMode.DECODE
    )
    commit = backend.prepare_graph_state_commit(max_bs)
    assert commit is not None
    ptrs_before = (
        backend._verify_commit_rows.data_ptr(),
        backend._verify_commit_write_buf.data_ptr(),
        backend._verify_commit_steps_buf.data_ptr(),
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        backend.refresh_decode_metadata_in_graph(
            padded_bs=max_bs,
            actual_bs_dev=actual_bs_dev,
            req_pool_indices=req_slots,
            seq_lens=seq_lens,
            stopped=stopped,
        )
        with commit.during_draft(accept_lengths):
            pass

    # Now run an eager commit with bs > max_bs (bs = 4 > max_bs = 2) using a
    # dense table: must fall back to temporary buffers and leave captured
    # scratch pointers untouched.
    assert backend._verify_commit_max_bs == max_bs
    dense_tables = torch.tensor(
        [[10, 11], [12, 13], [14, 15], [16, 17]], dtype=torch.int32, device="cuda"
    )
    backend._verify_commit_ctx = (
        {STATE_G0: dense_tables},
        width,
        {STATE_G0: dense_tables[:, 0]},
    )
    backend._verify_commit_packed = False
    backend.commit_verified_state(
        torch.tensor([1, 2, 3, 1], dtype=torch.int32, device="cuda"),
        accepted_path=None,
    )
    torch.cuda.synchronize()

    ptrs_after = (
        backend._verify_commit_rows.data_ptr(),
        backend._verify_commit_write_buf.data_ptr(),
        backend._verify_commit_steps_buf.data_ptr(),
    )
    assert ptrs_after == ptrs_before

    # The previously captured graph must still replay cleanly with valid pointers.
    op = _StateForwardOp(
        slots=[2, 5],
        windows={STATE_G0: (np.array([[20, 21], [0, 22]], dtype=np.int32), 2)},
        spans={STATE_G0: np.array([[0, 2], [0, 2]], dtype=np.int32)},
    )
    backend.prepare_incremental_decode_tables(op, [1, 2])
    conv_scratch, ssm_scratch = backend._verify_scratch[0]
    conv_scratch[2].fill_(3.25)
    ssm_scratch[2].fill_(1.5)
    req_slots.copy_(torch.tensor([2, 5], dtype=torch.int64, device="cuda"))
    actual_bs_dev.fill_(1)
    accept_lengths.copy_(torch.tensor([2, 0], dtype=torch.int32, device="cuda"))
    commit.prepare_replay()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.all(conv[21] == 3.25)
    assert torch.all(ssm[21] == 1.5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_in_graph_uniform_replay_ignores_stale_packed_verify_flag() -> None:
    """Packed verify followed by uniform in-graph replay must not run packed_commit_lengths."""
    torch.manual_seed(9)
    padded_bs, width = 4, 3
    backend, pool = _make_mamba_backend(
        "cuda",
        num_groups=1,
        max_bs=padded_bs,
        num_slots=16,
        spec_tokens=width,
        replay_ssm=False,
        cls=GdnAttnBackend,
        ssm_dtype=torch.float32,
    )
    conv, ssm = pool.get_component(0, "conv_state"), pool.get_component(
        0, "recurrent_state"
    )
    backend.preallocate_verify_workspace(padded_bs, width)
    backend.warmup_decode_kernels()

    actual_bs_dev = torch.zeros((1,), dtype=torch.int32, device="cuda")
    req_slots = torch.zeros((padded_bs,), dtype=torch.int64, device="cuda")
    seq_lens = torch.full((padded_bs,), 12, dtype=torch.int32, device="cuda")
    stopped = torch.zeros((16,), dtype=torch.bool, device="cuda")

    # Capture uniform in-graph decode refresh (commit will run outside graph).
    backend.init_forward_metadata_capture_cuda_graph(
        padded_bs, req_slots, seq_lens, ForwardMode.DECODE
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        backend.refresh_decode_metadata_in_graph(
            padded_bs=padded_bs,
            actual_bs_dev=actual_bs_dev,
            req_pool_indices=req_slots,
            seq_lens=seq_lens,
            stopped=stopped,
        )
    # Clear capture ctx as if a prior step already committed.
    backend._verify_commit_ctx = None

    # Simulate an intervening packed/adaptive verify that leaves stale
    # packed_verify=True and an incompatible query_start_loc on forward_metadata.
    backend.forward_metadata = SimpleNamespace(
        packed_verify=True,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
    )

    # Replay uniform in-graph decode with 2 live requests and commit via
    # commit_state_after_acceptance (host never re-runs refresh_decode_metadata).
    op = _StateForwardOp(
        slots=[3, 7],
        windows={STATE_G0: (np.array([[10, 11], [0, 22]], dtype=np.int32), 2)},
        spans={STATE_G0: np.array([[0, 2], [0, 2]], dtype=np.int32)},
    )
    backend.prepare_incremental_decode_tables(op, [10, 20])
    conv_scratch, ssm_scratch = backend._verify_scratch[0]
    # Request 0 accepts 2 -> row 0*(3+1)+2 = 2; Request 1 accepts 3 -> row 1*(3+1)+3 = 7.
    conv_scratch[2].fill_(2.5)
    ssm_scratch[2].fill_(4.0)
    conv_scratch[7].fill_(5.5)
    ssm_scratch[7].fill_(6.0)
    req_slots.copy_(torch.tensor([3, 7, 0, 0], dtype=torch.int64, device="cuda"))
    actual_bs_dev.fill_(2)
    graph.replay()
    backend.commit_state_after_acceptance(
        torch.tensor([2, 3], dtype=torch.int32, device="cuda"),
        num_extends=0,
        accepted_path=None,
    )
    torch.cuda.synchronize()
    assert torch.all(conv[11] == 2.5)
    assert torch.all(ssm[11] == 4.0)
    assert torch.all(conv[22] == 5.5)
    assert torch.all(ssm[22] == 6.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_hybrid_gdn_mha_executor_in_graph_decode_refresh_after_build_and_rebind() -> (
    None
):
    """HybridLinearAttnBackend (GDN + MHA) with model_is_mrope=True enables
    _in_graph_decode_refresh_enabled after _build_graph_owners and preserves it
    across set_cache_pool rebinds."""
    from test.runtime.test_router_slot_tables import FULL, _StubLeaf

    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.model_executor import (
        ModelExecutor,
        ModelExecutorConfig,
    )
    from tokenspeed.runtime.execution.runtime_states import RuntimeStates
    from tokenspeed.runtime.layers.attention.backends.paged.router import (
        CacheGroupRouter,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (
        CacheRuntimeContract,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
        CacheGroupSpec,
    )

    class _HybridPool:
        def __init__(self, state_pool, paged_spec, state_spec):
            self._state_pool = state_pool
            self.state_group_by_layer = state_pool.state_group_by_layer
            self.paged_group_ids = (paged_spec.group_id,)
            specs = (paged_spec, state_spec)
            paged_packing = 64 // paged_spec.rows_per_page
            page_counts = {
                paged_spec.group_id: 63 * paged_packing + 1,
                state_spec.group_id: 64,
            }
            contract = CacheRuntimeContract(
                group_specs=specs,
                prefix_granularity=64,
                num_lcm_blocks=63,
                token_capacity=63 * 64,
                group_page_counts=page_counts,
                group_packing={
                    paged_spec.group_id: paged_packing,
                    state_spec.group_id: 1,
                },
            )
            self.arena = SimpleNamespace(
                cache_group_specs=specs,
                cache_group_page_counts=page_counts,
                runtime_contract=contract,
                memory_saver_adapter=TorchMemorySaverAdapter.create(
                    enable=False, device="cuda"
                ),
                offload=None,
            )

        def get_component(self, layer_id: int, component: str):
            return self._state_pool.get_component(layer_id, component)

        def atom_pages_per_block(self, gid: str, page_size: int, *, write_slot_dtype):
            del gid, write_slot_dtype
            return 64 // page_size

    def _make_hybrid_pool():
        state_pool = _make_state_pool("cuda", num_groups=1, ssm_dtype=torch.float32)
        paged_spec = CacheGroupSpec(
            group_id=FULL,
            attn_kind="full_history",
            rows_per_page=8,
            entry_stride_tokens=1,
            sliding_window_tokens=None,
            shard_count=1,
            replayable=False,
        )
        state_spec = CacheGroupSpec(
            group_id=STATE_G0,
            attn_kind="state",
            rows_per_page=None,
            entry_stride_tokens=None,
            sliding_window_tokens=None,
            shard_count=1,
            replayable=False,
        )
        return _HybridPool(state_pool, paged_spec, state_spec)

    pool1 = _make_hybrid_pool()
    router = CacheGroupRouter(
        lambda gid, gran: _StubLeaf(
            kernel_page_size=4, max_num_pages=64, device="cuda"
        ),
        is_draft=False,
        spec_num_tokens=1,
        device="cuda",
        consumed_group_ids=frozenset({FULL}),
    )
    config, spec = _mamba_config_pair(
        torch, heads=4, head_dim=128, spec_tokens=1, max_bs=8, device="cuda"
    )
    linear = replace(
        config.component(LinearAttnConfig), layer_ids=(0,), history_capacity=None
    )
    config = replace(config, is_draft=False, components=(spec, linear))
    gdn = GdnAttnBackend(
        config,
        spec,
        writes_state_checkpoints_in_forward=False,
        defer_recurrent_state=False,
    )
    hybrid = HybridLinearAttnBackend(router, gdn, full_attn_layers=[1])
    hybrid.set_cache_pool(pool1)
    # Before init_cuda_graph_state, slot tables and state_in_tables are empty.
    assert hybrid.supports_in_graph_decode_refresh() is False

    # Construct a real ModelExecutorConfig and drive _build_graph_owners()
    # + set_cache_pool() with model_is_mrope=True.
    exec_config = ModelExecutorConfig(
        max_req_pool_size=15,
        output_length=1,
        enforce_eager=False,
        acl_graph_memory_policy="default",
        enable_dp_local_cuda_graph=False,
        prefix_granularity=64,
        max_num_seqs=8,
        chunked_prefill_size=16,
        vocab_size=128,
        input_vocab_size=128,
        context_len=128,
        physical_context_len=128,
        device="cuda",
        gpu_id=0,
        global_rank=0,
        cudagraph_capture_sizes=[1, 8],
        disable_cuda_graph_padding=False,
        spec_topk=1,
        max_cudagraph_capture_size=8,
        model_is_mrope=True,
        autotune_cache_key=None,
        prefill_only=False,
        decode_only_attention=False,
        prefill_graph_capture_batch_sizes=None,
        input_logprob_chunk_tokens=16,
        full_vocab_top_k=0,
        enable_adaptive_verify=False,
        query_shard_size=1,
        query_shard_rank=0,
        enable_memory_saver=False,
        disable_prefill_graph=True,
        overlap_schedule_depth=1,
        grammar_backend="none",
    )
    executor = ModelExecutor.__new__(ModelExecutor)
    executor.device = "cuda"
    executor.config = exec_config
    executor.memory_saver_adapter = TorchMemorySaverAdapter.create(
        enable=False, device="cuda"
    )
    executor.attn_backend = hybrid
    executor.token_to_kv_pool = pool1
    executor.draft_attn_backend = None
    executor.draft_token_to_kv_pool = None
    executor.drafter = None
    executor.dspark_context_producer = None
    executor.tree_spec = None
    executor.grammar_runtime = None
    executor.sampling_backend = None
    executor.model_runner = SimpleNamespace(
        model=SimpleNamespace(),
        model_config=SimpleNamespace(requires_request_token_history=False),
    )
    executor._draft_model_runner = None
    executor.input_buffers = InputBuffers(
        max_bs=8,
        max_num_tokens=16,
        state_write_padding_pool_index=15,
        device="cuda",
    )
    executor.runtime_states = RuntimeStates(
        req_pool_size=15,
        input_vocab_size=128,
        vocab_size=128,
        output_length=1,
        device="cuda",
    )
    executor._graph_support = SimpleNamespace(decode_graph=True, prefill_graph=False)
    executor._capture_stream = torch.cuda.Stream()
    executor._gather_decode_ids_in_forward = True
    executor._validate_page_ids = False
    executor._in_graph_decode_refresh_enabled = False
    executor._update_runtime_state_in_forward = False
    executor._steady_decode_key = None
    executor._cached_slot_tables_src = None
    executor._cached_slot_block_tables = None
    executor._cache_runtime_contract = pool1.arena.runtime_contract
    executor._published_group_ids = (FULL, STATE_G0)
    executor._state_group_ids_cached = (STATE_G0,)

    executor._build_graph_owners()
    assert hybrid.supports_in_graph_decode_refresh() is True
    assert executor._in_graph_decode_refresh_enabled is True
    assert executor.forward_step.in_graph_decode_refresh_enabled is True

    # Pool rebind resets slot tables until set_cache_pool rebuilds graph owners.
    pool2 = _make_hybrid_pool()
    hybrid.set_cache_pool(pool2)
    assert hybrid.supports_in_graph_decode_refresh() is False
    with (
        patch("tokenspeed.runtime.execution.model_executor.validate_scheduler_config"),
        patch("tokenspeed.runtime.execution.model_executor.bind_cache_groups"),
    ):
        executor.set_cache_pool(pool2, None)
    assert hybrid.supports_in_graph_decode_refresh() is True
    assert executor._in_graph_decode_refresh_enabled is True
    assert executor.forward_step.in_graph_decode_refresh_enabled is True


# ----------------------------------------------------------------------
# VMM Memory-Saver 2-Cycle Pause / Resume Zero-Occupancy Test
# ----------------------------------------------------------------------


@torch.inference_mode()
def _check_state_slot_tables_release() -> None:
    """Verify persistent state slot tables and verify-commit scratch survive VMM release."""
    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    with saver.named_region("attention_state"):
        backend, _ = _make_mamba_backend(
            "cuda",
            num_groups=2,
            max_bs=4,
            num_slots=16,
            spec_tokens=4,
            replay_ssm=True,
            cls=GdnAttnBackend,
            ssm_dtype=torch.bfloat16,
            saver=saver,
        )
        backend.preallocate_verify_workspace(4, 4)
        req_slots = torch.tensor([3, 11, 0, 0], dtype=torch.int64, device="cuda")
        seq_lens = torch.tensor([12, 12, 1, 1], dtype=torch.int32, device="cuda")
        actual_bs_dev = torch.tensor([2], dtype=torch.int32, device="cuda")
        stopped = torch.zeros((16,), dtype=torch.bool, device="cuda")
        accepted = torch.tensor([2, 4, 0, 0], dtype=torch.int32, device="cuda")
    backend.warmup_decode_kernels()
    commit = backend.prepare_graph_state_commit(4)
    assert commit is not None

    op1 = _StateForwardOp(
        slots=[3, 11],
        windows={
            STATE_G0: (np.array([[10, 11], [0, 21]], dtype=np.int32), 2),
            STATE_G1: (np.array([[30, 31], [0, 41]], dtype=np.int32), 2),
        },
        spans={
            STATE_G0: np.array([[0, 2], [0, 2]], dtype=np.int32),
            STATE_G1: np.array([[0, 2], [0, 2]], dtype=np.int32),
        },
    )
    backend.prepare_incremental_decode_tables(op1, [101, 102])
    backend.refresh_decode_metadata_in_graph(
        padded_bs=4,
        actual_bs_dev=actual_bs_dev,
        req_pool_indices=req_slots,
        seq_lens=seq_lens,
        stopped=stopped,
    )
    assert backend.state_in_tables[3].cpu().tolist() == [
        [10, 21, -1, -1],
        [30, 41, -1, -1],
    ]

    slot_tensor = backend._slot_state_tables
    io_tensor = backend._state_io_tables
    commit_rows = backend._verify_commit_rows
    assert slot_tensor is not None and io_tensor is not None and commit_rows is not None

    for cycle in range(2):
        torch.cuda.synchronize()
        ptrs = (slot_tensor.data_ptr(), io_tensor.data_ptr(), commit_rows.data_ptr())
        slot_snap = slot_tensor.contiguous().view(torch.uint8).cpu()
        gc.collect()
        torch.cuda.empty_cache()
        saver.pause()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        ordinary = sum(
            segment["total_size"]
            for segment in torch.cuda.memory_snapshot()
            if segment["device"] == torch.cuda.current_device()
            and tuple(segment["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, f"cycle {cycle}: ordinary CUDA pool leaked {ordinary} B"
        saver.resume()
        assert (
            slot_tensor.data_ptr(),
            io_tensor.data_ptr(),
            commit_rows.data_ptr(),
        ) == ptrs
        assert torch.equal(slot_tensor.contiguous().view(torch.uint8).cpu(), slot_snap)

        # Post-resume 0-delta refresh, then delta rotation refresh.
        backend.refresh_decode_metadata_in_graph(
            padded_bs=4,
            actual_bs_dev=actual_bs_dev,
            req_pool_indices=req_slots,
            seq_lens=seq_lens,
            stopped=stopped,
        )
        if cycle == 0:
            assert backend.state_in_tables[3].cpu().tolist() == [
                [10, 21, -1, -1],
                [30, 41, -1, -1],
            ]

        new_s0 = 0 if cycle == 0 else 15
        op_delta = _StateForwardOp(
            slots=[3, 11],
            windows={
                STATE_G0: (np.array([[new_s0, 11], [0, 21]], dtype=np.int32), 2),
                STATE_G1: (np.array([[0, 31], [0, 41]], dtype=np.int32), 2),
            },
            spans={
                STATE_G0: np.array([[0, 2], [0, 2]], dtype=np.int32),
                STATE_G1: np.array([[0, 2], [0, 2]], dtype=np.int32),
            },
        )
        backend.prepare_incremental_decode_tables(op_delta, [101, 102])
        backend.refresh_decode_metadata_in_graph(
            padded_bs=4,
            actual_bs_dev=actual_bs_dev,
            req_pool_indices=req_slots,
            seq_lens=seq_lens,
            stopped=stopped,
        )
        expected_g0_r0 = new_s0 if new_s0 > 0 else 11
        assert backend.state_in_tables[3].cpu().tolist() == [
            [expected_g0_r0, 21, -1, -1],
            [31, 41, -1, -1],
        ]
        # Verify commit_verified_state runs cleanly post-resume with zero allocs.
        allocs_before = torch.cuda.memory_stats()["allocation.all.allocated"]
        with commit.during_draft(accepted):
            pass
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocs_before


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_state_slot_tables_survive_memory_saver_release() -> None:
    """Verify persistent state slot tables and verify-commit scratch survive 2 VMM cycles."""
    memory_saver = pytest.importorskip("torch_memory_saver")
    repo_root = Path(__file__).resolve().parents[2]
    with memory_saver.configure_subprocess():
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [
                str(repo_root),
                str(repo_root / "python"),
                str(repo_root / "tokenspeed-kernel" / "python"),
            ]
        )
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_state_in_graph_decode import "
                "_check_state_slot_tables_release; _check_state_slot_tables_release()",
            ],
            cwd=repo_root,
            env=env,
            check=True,
            timeout=300,
        )
