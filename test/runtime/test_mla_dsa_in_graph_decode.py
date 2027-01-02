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

"""In-graph decode metadata refresh for MLA leaves and DSABackend."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_TEST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _TEST_DIR)
sys.path.insert(0, os.path.dirname(_TEST_DIR))

from test.runtime.test_router_slot_tables import (  # noqa: E402
    FULL,
    _contract_for,
    _SlotForwardOp,
    _StubPool,
)

from ci_system.ci_register import register_cuda_ci  # noqa: E402

from tokenspeed.runtime.execution.cache_loc_kernel import (  # noqa: E402
    fused_decode_input_prep_padded,
    fused_decode_input_prep_padded_kernel,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.input_buffer import InputBuffers  # noqa: E402
from tokenspeed.runtime.execution.runtime_states import RuntimeStates  # noqa: E402
from tokenspeed.runtime.layers.attention.backends.cache_metadata import (  # noqa: E402
    CacheBatchMetadata,
)
from tokenspeed.runtime.layers.attention.backends.paged.dsa import (  # noqa: E402
    DSABackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.flashmla import (  # noqa: E402
    FlashMLABackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.mla import (  # noqa: E402
    MLAAttnBackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.router import (  # noqa: E402
    CacheGroupRouter,
)
from tokenspeed.runtime.layers.attention.backends.paged.tokenspeed_mla import (  # noqa: E402
    CuteDSLMLABackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.tree_verify import (  # noqa: E402
    TreeVerifyInputs,
)
from tokenspeed.runtime.layers.attention.backends.paged.trtllm_mla import (  # noqa: E402
    TRTLLMMLABackend,
)
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig  # noqa: E402
from tokenspeed.runtime.layers.attention.configs.dsa import DSAConfig  # noqa: E402
from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig  # noqa: E402
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (  # noqa: E402
    CacheGroupSpec,
)
from tokenspeed.runtime.utils.env import global_server_args_dict  # noqa: E402

register_cuda_ci(
    est_time=90,
    suite="runtime-1gpu",
    exclusive_gpu="verifies MLA and DSA in-graph decode refresh and VMM release/resume",
)

_KERNEL_TEST_DIR = os.path.join(os.path.dirname(_TEST_DIR), "tokenspeed-kernel", "test")
if _KERNEL_TEST_DIR not in sys.path:
    sys.path.insert(0, _KERNEL_TEST_DIR)


def _mla_spec(backend_name: str | None = None) -> MLAConfig:
    return MLAConfig(
        backend_name=backend_name,
        num_attention_heads=16,
        num_kv_heads=1,
        head_dim=576,
        attn_tp_size=1,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        scaling=192**-0.5,
        kv_cache_dim=576,
    )


def _dsa_spec() -> DSAConfig:
    return DSAConfig(
        backend_name="dsa",
        num_attention_heads=16,
        num_kv_heads=1,
        attn_tp_size=1,
        head_dim=576,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        scaling=192**-0.5,
        kv_cache_dim=576,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=64,
        index_k_format="fp8_scaled",
        indexer_logits_dtype=torch.float32,
    )


def _attn_config(
    spec,
    *,
    device: str = "cuda",
    context_len: int = 2048,
    max_bs: int = 16,
    spec_num_tokens: int = 1,
    is_draft: bool = False,
    draft_block_decode: bool = False,
    kvp_size: int = 1,
    kernel_page_size: int = 64,
) -> AttnConfig:
    return AttnConfig(
        device=device,
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kernel_page_size=kernel_page_size,
        context_len=context_len,
        max_bs=max_bs,
        max_resident_requests=max_bs,
        kv_cache_quant_method="none",
        speculative_num_draft_tokens=spec_num_tokens,
        is_draft=is_draft,
        draft_block_decode=draft_block_decode,
        kvp_size=kvp_size,
        kvp_rank=0,
        kvp_group=tuple(range(kvp_size)),
        components=(spec,),
    )


def _single_group_specs(block_granularity: int = 64) -> tuple[CacheGroupSpec, ...]:
    return (
        CacheGroupSpec(
            group_id=FULL,
            attn_kind="full_history",
            rows_per_page=block_granularity,
            entry_stride_tokens=1,
            sliding_window_tokens=None,
            shard_count=1,
            replayable=False,
        ),
    )


class _MLAPool(_StubPool):
    def validate_int32_read_slots(
        self, group_id: str, page_size: int, *, consumer: str
    ) -> None:
        del group_id, page_size, consumer


def _make_routed_leaf(
    leaf_factory,
    *,
    max_bs: int = 16,
    num_slots: int = 32,
    spec_num_tokens: int = 1,
    block_granularity: int = 64,
    kernel_page_size: int = 64,
    device: str = "cuda",
):
    specs = _single_group_specs(block_granularity=block_granularity)
    pool = _MLAPool(specs, {FULL: 1})
    router = CacheGroupRouter(
        leaf_factory,
        is_draft=False,
        spec_num_tokens=spec_num_tokens,
        device=device,
        consumed_group_ids=(FULL,),
    )
    router.set_cache_pool(pool)
    router.init_cuda_graph_state(
        max_bs,
        incremental_slot_count=num_slots,
        max_tokens_per_req=spec_num_tokens,
        overlap_schedule_depth=1,
    )
    return router, pool, specs


def _dynamic_steps() -> list[tuple]:
    """Sequence of (actual_bs, slots, adms, windows, spans) covering
    0 -> 3 -> 3 (steady) -> 8 (full + page growth) -> 2 (shrink + reuse) -> 0."""
    return [
        (0, [], [], None, None),
        (
            3,
            [3, 11, 20],
            [101, 102, 103],
            {
                FULL: (
                    np.array(
                        [[10, 11, 12], [20, 21, -1], [30, 31, 32]], dtype=np.int32
                    ),
                    3,
                )
            },
            {FULL: np.array([[0, 3], [0, 2], [0, 3]], dtype=np.int32)},
        ),
        (
            3,
            [3, 11, 20],
            [101, 102, 103],
            {
                FULL: (
                    np.array(
                        [[10, 11, 12], [20, 21, -1], [30, 31, 32]], dtype=np.int32
                    ),
                    3,
                )
            },
            {FULL: np.array([[0, 3], [0, 2], [0, 3]], dtype=np.int32)},
        ),
        (
            8,
            [3, 11, 20, 4, 5, 6, 7, 8],
            [101, 102, 103, 104, 105, 106, 107, 108],
            {
                FULL: (
                    np.array(
                        [
                            [10, 11, 12, 13],
                            [20, 21, -1, -1],
                            [30, 31, 32, -1],
                            [14, 15, -1, -1],
                            [16, 17, -1, -1],
                            [18, 19, -1, -1],
                            [22, 23, -1, -1],
                            [24, 25, -1, -1],
                        ],
                        dtype=np.int32,
                    ),
                    4,
                )
            },
            {
                FULL: np.array(
                    [[0, 4], [0, 2], [0, 3], [0, 2], [0, 2], [0, 2], [0, 2], [0, 2]],
                    dtype=np.int32,
                )
            },
        ),
        (
            2,
            [3, 11],
            [201, 102],
            {FULL: (np.array([[80, 81], [20, 99]], dtype=np.int32), 2)},
            {FULL: np.array([[0, 2], [0, 2]], dtype=np.int32)},
        ),
        (0, [], [], None, None),
    ]


def _run_in_graph_vs_dense_parity(
    leaf_factory,
    *,
    spec_num_tokens: int,
    extra_triton_kernels: tuple = (),
    extra_assert=None,
    block_granularity: int = 64,
    kernel_page_size: int = 64,
) -> None:
    from tokenspeed_kernel.ops.metadata.decode_tables import (
        _decode_tables_kernel,
        _update_slot_block_tables_kernel,
    )
    from utils import assert_no_triton_compile

    padded_bs = 8
    max_bs = 16
    num_slots = 32
    pad_slot = num_slots - 1
    width = spec_num_tokens
    max_tokens = max_bs * width

    router, _, specs = _make_routed_leaf(
        leaf_factory,
        max_bs=max_bs,
        num_slots=num_slots,
        spec_num_tokens=width,
        block_granularity=block_granularity,
        kernel_page_size=kernel_page_size,
    )
    ref_router, _, _ = _make_routed_leaf(
        leaf_factory,
        max_bs=max_bs,
        num_slots=0,
        spec_num_tokens=width,
        block_granularity=block_granularity,
        kernel_page_size=kernel_page_size,
    )
    assert router.supports_in_graph_decode_refresh() is True
    contract = _contract_for(specs)

    ib = InputBuffers(
        max_bs=max_bs,
        max_num_tokens=max_tokens,
        state_write_padding_pool_index=pad_slot,
        device="cuda",
    )
    states = RuntimeStates(
        req_pool_size=pad_slot,
        input_vocab_size=256,
        vocab_size=128,
        output_length=width,
        device="cuda",
    )
    actual_bs_dev = torch.zeros((1,), dtype=torch.int32, device="cuda")

    ib.warmup_kernels(states.valid_cache_lengths)
    router.warmup_decode_kernels()
    for s in range(1, pad_slot):
        states.valid_cache_lengths[s] = 10 + s

    # Seed capture metadata before graph capture (mirrors ForwardStepRunner._capture_one).
    placeholder = {FULL: torch.zeros((padded_bs, 1), dtype=torch.int32, device="cuda")}
    seed_slots = torch.zeros((padded_bs,), dtype=torch.int64, device="cuda")
    seed_lens = torch.full((padded_bs,), width, dtype=torch.int32, device="cuda")
    router.init_forward_metadata_capture_cuda_graph(
        padded_bs,
        seed_slots,
        seed_lens,
        ForwardMode.DECODE,
        block_tables=placeholder,
    )

    def prologue():
        fused_decode_input_prep_padded(
            req_pool_indices=ib.req_pool_indices_buf,
            valid_cache_lengths=states.valid_cache_lengths,
            positions=ib.positions_buf,
            seq_lens=ib.seq_lens_buf,
            state_write_req_pool_indices=ib.state_write_req_pool_indices_buf,
            input_lengths=ib.input_lengths_buf,
            input_ids=ib.input_ids_buf,
            mrope_positions=ib.mrope_positions_buf,
            actual_bs=0,
            actual_bs_dev=actual_bs_dev,
            padded_bs=padded_bs,
            clear_bs=ib.max_bs,
            clear_tokens=ib.max_num_tokens,
            clear_input_lengths=ib.max_num_tokens,
            clear_mrope_tokens=0,
            input_ids_clear_start=padded_bs * width,
            uniform_input_length=width,
            req_pool_padding_slot=0,
            state_write_padding_slot=pad_slot,
        )
        router.refresh_decode_metadata_in_graph(
            padded_bs=padded_bs,
            actual_bs_dev=actual_bs_dev,
            req_pool_indices=ib.req_pool_indices_buf[:padded_bs],
            seq_lens=ib.seq_lens_buf[:padded_bs],
            stopped=states.stopped,
        )

    watched = (
        _decode_tables_kernel,
        _update_slot_block_tables_kernel,
        fused_decode_input_prep_padded_kernel,
        *extra_triton_kernels,
    )

    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with assert_no_triton_compile(*watched):
        with torch.cuda.stream(cap_stream):
            actual_bs_dev.zero_()
            prologue()
        cap_stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cap_stream):
            with torch.cuda.graph(graph, stream=cap_stream):
                prologue()
        cap_stream.synchronize()

    for mode in ("graph", "eager"):
        for actual_bs, slots_val, adms_val, windows, spans in _dynamic_steps():
            actual_bs_dev.fill_(actual_bs)
            with assert_no_triton_compile(*watched):
                if actual_bs > 0:
                    op = _SlotForwardOp(slots=slots_val, windows=windows, spans=spans)
                    router.prepare_incremental_decode_tables(op, adms_val)
                    ib.req_pool_indices_buf[:actual_bs] = torch.tensor(
                        slots_val, dtype=torch.int64, device="cuda"
                    )
                if mode == "graph":
                    graph.replay()
                else:
                    prologue()
                torch.cuda.synchronize()

            if actual_bs > 0:
                dense_meta = CacheBatchMetadata.from_forward_op(
                    op,
                    device="cuda",
                    contract=contract,
                    num_requests=actual_bs,
                    validate_page_ids=False,
                    host_tables=False,
                )
                dense_bt = dense_meta.tables(active_forward_op=op)
            else:
                dense_bt = {}

            ref_router.refresh_decode_metadata(
                padded_bs,
                actual_bs,
                ib.req_pool_indices_buf[:padded_bs],
                ib.seq_lens_buf[:padded_bs],
                forward_mode=ForwardMode.DECODE,
                block_tables=dense_bt,
                for_graph_replay=(mode == "graph"),
            )
            torch.testing.assert_close(
                router.stacks.tables[:, :padded_bs],
                ref_router.stacks.tables[:, :padded_bs],
                atol=0,
                rtol=0,
            )
            torch.testing.assert_close(
                router.stacks.decode_locs[:, : padded_bs * width],
                ref_router.stacks.decode_locs[:, : padded_bs * width],
                atol=0,
                rtol=0,
            )
            leaf = router.leaves[FULL]
            ref_leaf = ref_router.leaves[FULL]
            md = leaf.forward_decode_metadata
            ref_md = ref_leaf.forward_decode_metadata
            torch.testing.assert_close(md.page_table, ref_md.page_table, atol=0, rtol=0)
            torch.testing.assert_close(md.seq_lens_k, ref_md.seq_lens_k, atol=0, rtol=0)
            assert md.num_extends == ref_md.num_extends == 0
            if extra_assert is not None:
                extra_assert(leaf, ref_leaf, mode, padded_bs)
    graph.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("spec_num_tokens", [1, 4])
@torch.inference_mode()
def test_trtllm_mla_in_graph_decode_refresh(spec_num_tokens: int) -> None:
    """TRTLLMMLABackend supports in-graph refresh (graph + eager) and handles
    wider padded page_table_buf while preserving trailing zero columns."""
    spec = _mla_spec("trtllm_mla")
    cfg = _attn_config(spec, spec_num_tokens=spec_num_tokens, kernel_page_size=64)

    _run_in_graph_vs_dense_parity(
        lambda gid, gran: TRTLLMMLABackend(cfg, spec, kernel_page_size=64),
        spec_num_tokens=spec_num_tokens,
    )

    # Verify non-contiguous wider page_table_buf slice keeps padded tail at 0.
    router, _, _ = _make_routed_leaf(
        lambda gid, gran: TRTLLMMLABackend(cfg, spec, kernel_page_size=64),
        max_bs=8,
        num_slots=16,
        spec_num_tokens=spec_num_tokens,
    )
    leaf = router.leaves[FULL]
    wider_cols = leaf.max_num_pages + 8
    leaf.page_table_buf = torch.zeros((8, wider_cols), dtype=torch.int32, device="cuda")
    leaf._decode_views_by_bs.clear()
    seq_target, table_target = leaf.decode_buffer_targets(4)
    assert seq_target.shape == (4,)
    assert table_target.shape == (4, leaf.max_num_pages)
    assert table_target.stride(0) == wider_cols
    assert table_target.stride(1) == 1

    op = _SlotForwardOp(
        slots=[2, 5],
        windows={FULL: (np.array([[7, 8], [9, 10]], dtype=np.int32), 2)},
        spans={FULL: np.array([[0, 2], [0, 2]], dtype=np.int32)},
    )
    router.prepare_incremental_decode_tables(op, [11, 12])
    router.refresh_decode_metadata_in_graph(
        padded_bs=4,
        actual_bs_dev=torch.tensor([2], dtype=torch.int32, device="cuda"),
        req_pool_indices=torch.tensor([2, 5, 0, 0], dtype=torch.int64, device="cuda"),
        seq_lens=torch.tensor([100, 110, 1, 1], dtype=torch.int32, device="cuda"),
    )
    assert leaf.page_table_buf[0, :2].tolist() == [7, 8]
    assert leaf.page_table_buf[1, :2].tolist() == [9, 10]
    assert leaf.page_table_buf[:, leaf.max_num_pages :].eq(0).all()

    # Gating: block decode, tree_verify, subclass override, and rebind disable it.
    block_cfg = _attn_config(
        spec,
        spec_num_tokens=4,
        is_draft=True,
        draft_block_decode=True,
        kernel_page_size=64,
    )
    block_router, _, _ = _make_routed_leaf(
        lambda gid, gran: TRTLLMMLABackend(block_cfg, spec, kernel_page_size=64),
        max_bs=4,
        num_slots=16,
        spec_num_tokens=4,
    )
    assert block_router.supports_in_graph_decode_refresh() is False

    leaf.bind_tree_verify(
        TreeVerifyInputs(
            mask=torch.ones((16,), dtype=torch.int64, device="cuda"),
            num_nodes=4,
            parent=torch.full((4, 4), -1, dtype=torch.int32, device="cuda"),
        )
    )
    assert router.supports_in_graph_decode_refresh() is False

    class _CustomRefreshTRTLLM(TRTLLMMLABackend):
        def refresh_decode_metadata(self, *args, **kwargs):
            return super().refresh_decode_metadata(*args, **kwargs)

    sub_router, _, _ = _make_routed_leaf(
        lambda gid, gran: _CustomRefreshTRTLLM(cfg, spec, kernel_page_size=64),
        max_bs=4,
        num_slots=16,
    )
    assert sub_router.supports_in_graph_decode_refresh() is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("spec_num_tokens", [1, 4])
@torch.inference_mode()
def test_mla_backend_in_graph_decode_refresh(spec_num_tokens: int, monkeypatch) -> None:
    """MLAAttnBackend supports in-graph refresh when copy-only and gates off DCP,
    block decode, and subclasses overriding refresh_decode_metadata."""
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    spec = _mla_spec("mla")
    cfg = _attn_config(spec, spec_num_tokens=spec_num_tokens, kernel_page_size=64)

    _run_in_graph_vs_dense_parity(
        lambda gid, gran: MLAAttnBackend(cfg, spec, kernel_page_size=64),
        spec_num_tokens=spec_num_tokens,
    )

    # DCP (kvp_size > 1) must disable in-graph refresh.
    dcp_cfg = _attn_config(spec, kvp_size=2, kernel_page_size=64)
    dcp_router, _, _ = _make_routed_leaf(
        lambda gid, gran: MLAAttnBackend(dcp_cfg, spec, kernel_page_size=64),
        max_bs=4,
        num_slots=16,
    )
    assert dcp_router.supports_in_graph_decode_refresh() is False

    # Block decode must disable in-graph refresh.
    block_cfg = _attn_config(
        spec,
        spec_num_tokens=4,
        is_draft=True,
        draft_block_decode=True,
        kernel_page_size=64,
    )
    block_router, _, _ = _make_routed_leaf(
        lambda gid, gran: MLAAttnBackend(block_cfg, spec, kernel_page_size=64),
        max_bs=4,
        num_slots=16,
        spec_num_tokens=4,
    )
    assert block_router.supports_in_graph_decode_refresh() is False

    # Subclass overriding refresh_decode_metadata (like AscendMLABackend) disables it.
    class _CustomRefreshMLA(MLAAttnBackend):
        def refresh_decode_metadata(self, *args, **kwargs):
            return super().refresh_decode_metadata(*args, **kwargs)

    sub_router, _, _ = _make_routed_leaf(
        lambda gid, gran: _CustomRefreshMLA(cfg, spec, kernel_page_size=64),
        max_bs=4,
        num_slots=16,
    )
    assert sub_router.supports_in_graph_decode_refresh() is False


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA for FlashMLA",
)
@pytest.mark.parametrize("spec_num_tokens", [1, 4])
@torch.inference_mode()
def test_flashmla_in_graph_decode_refresh(spec_num_tokens: int) -> None:
    """FlashMLABackend supports in-graph refresh, renews tile metadata on eager
    decode steps, and binds a kept-alive tile schedule during CUDA graph capture."""
    spec = _mla_spec("flashmla")
    cfg = _attn_config(spec, spec_num_tokens=spec_num_tokens, kernel_page_size=64)

    seen_eager_tiles: list[object] = []

    def _check_flashmla(leaf, ref_leaf, mode, padded_bs):
        del ref_leaf, padded_bs
        if mode == "eager":
            assert leaf._decode_tile_metadata is not None
            if seen_eager_tiles:
                assert leaf._decode_tile_metadata is not seen_eager_tiles[-1]
            seen_eager_tiles.append(leaf._decode_tile_metadata)
        else:
            # Capture recorded a kept-alive tile metadata object.
            assert len(leaf._decode_tile_metadata_keepalive) >= 1

    _run_in_graph_vs_dense_parity(
        lambda gid, gran: FlashMLABackend(cfg, spec, kernel_page_size=64),
        spec_num_tokens=spec_num_tokens,
        extra_assert=_check_flashmla,
    )

    # DCP (kvp_size > 1) and block decode disable in-graph refresh.
    dcp_cfg = _attn_config(spec, kvp_size=2, kernel_page_size=64)
    dcp_specs = _single_group_specs(block_granularity=64)
    dcp_pool = _MLAPool(dcp_specs, {FULL: 1})
    dcp_router = CacheGroupRouter(
        lambda gid, gran: FlashMLABackend(dcp_cfg, spec, kernel_page_size=64),
        is_draft=False,
        spec_num_tokens=1,
        device="cuda",
        consumed_group_ids=(FULL,),
    )
    dcp_router.set_cache_pool(dcp_pool)
    dcp_leaf = dcp_router.leaves[FULL]
    dcp_leaf.kvp_block_granularity = 64
    dcp_leaf.kvp_virtual_block_count = 64
    dcp_router.init_cuda_graph_state(
        4, incremental_slot_count=16, max_tokens_per_req=1, overlap_schedule_depth=1
    )
    assert dcp_router.supports_in_graph_decode_refresh() is False

    block_cfg = _attn_config(
        spec,
        spec_num_tokens=4,
        is_draft=True,
        draft_block_decode=True,
        kernel_page_size=64,
    )
    block_router, _, _ = _make_routed_leaf(
        lambda gid, gran: FlashMLABackend(block_cfg, spec, kernel_page_size=64),
        max_bs=4,
        num_slots=16,
        spec_num_tokens=4,
    )
    assert block_router.supports_in_graph_decode_refresh() is False


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] != 10,
    reason="CuteDSLMLABackend requires Blackwell SM100",
)
@pytest.mark.parametrize("spec_num_tokens", [1, 4])
@torch.inference_mode()
def test_tokenspeed_mla_in_graph_decode_refresh(spec_num_tokens: int) -> None:
    """CuteDSLMLABackend supports in-graph refresh including in-place split-KV plan
    refreshes with exact parity and zero JIT recompilations."""
    try:
        from tokenspeed_mla.mla_decode import _mla_decode_split_kvs_kernel
    except ImportError:
        pytest.skip("tokenspeed_mla package not installed in this environment")

    spec = _mla_spec("tokenspeed_mla")
    cfg = _attn_config(spec, spec_num_tokens=spec_num_tokens, kernel_page_size=64)

    def _check_split_kvs(leaf, ref_leaf, mode, padded_bs):
        del mode
        torch.testing.assert_close(
            leaf._decode_split_kvs_buf[:padded_bs],
            ref_leaf._decode_split_kvs_buf[:padded_bs],
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            leaf._decode_split_offsets_buf[: padded_bs + 1],
            ref_leaf._decode_split_offsets_buf[: padded_bs + 1],
            atol=0,
            rtol=0,
        )
        torch.testing.assert_close(
            leaf._decode_split_tasks_buf,
            ref_leaf._decode_split_tasks_buf,
            atol=0,
            rtol=0,
        )

    _run_in_graph_vs_dense_parity(
        lambda gid, gran: CuteDSLMLABackend(cfg, spec, kernel_page_size=64),
        spec_num_tokens=spec_num_tokens,
        extra_triton_kernels=(_mla_decode_split_kvs_kernel,),
        extra_assert=_check_split_kvs,
    )

    # DCP (kvp_size > 1) and block decode disable in-graph refresh.
    dcp_cfg = _attn_config(spec, kvp_size=2, kernel_page_size=64)
    dcp_router, _, _ = _make_routed_leaf(
        lambda gid, gran: CuteDSLMLABackend(dcp_cfg, spec, kernel_page_size=64),
        max_bs=4,
        num_slots=16,
    )
    assert dcp_router.supports_in_graph_decode_refresh() is False

    block_cfg = _attn_config(
        spec,
        spec_num_tokens=4,
        is_draft=True,
        draft_block_decode=True,
        kernel_page_size=64,
    )
    block_router, _, _ = _make_routed_leaf(
        lambda gid, gran: CuteDSLMLABackend(block_cfg, spec, kernel_page_size=64),
        max_bs=4,
        num_slots=16,
        spec_num_tokens=4,
    )
    assert block_router.supports_in_graph_decode_refresh() is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("spec_num_tokens", [1, 4])
@torch.inference_mode()
def test_dsa_in_graph_decode_refresh(spec_num_tokens: int, monkeypatch) -> None:
    """DSABackend supports in-graph refresh (expand_k_row_lengths + dsa_plan inside
    CUDA graph capture & eager decode) with exact parity and zero JIT compiles."""
    from tokenspeed_kernel.ops.metadata.k_row_lengths import (
        _expand_k_row_lengths_kernel,
    )

    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    monkeypatch.setitem(global_server_args_dict, "dsa_slot_order", "selection")
    spec = _dsa_spec()
    cfg = _attn_config(spec, spec_num_tokens=spec_num_tokens, kernel_page_size=64)

    def _check_dsa(leaf, ref_leaf, mode, padded_bs):
        del mode, padded_bs
        md = leaf.forward_decode_metadata
        ref_md = ref_leaf.forward_decode_metadata
        torch.testing.assert_close(
            md._dsa_seq_lens_2d, ref_md._dsa_seq_lens_2d, atol=0, rtol=0
        )
        if spec_num_tokens > 1:
            assert md._dsa_kv_seq_lens is not None
            torch.testing.assert_close(
                md._dsa_kv_seq_lens, ref_md._dsa_kv_seq_lens, atol=0, rtol=0
            )
        else:
            assert md._dsa_kv_seq_lens is None
        assert md._dsa_plan is not None and ref_md._dsa_plan is not None
        if ref_md._dsa_plan.schedule is not None:
            torch.testing.assert_close(
                md._dsa_plan.schedule, ref_md._dsa_plan.schedule, atol=0, rtol=0
            )

    _run_in_graph_vs_dense_parity(
        lambda gid, gran: DSABackend(cfg, spec, kernel_page_size=64),
        spec_num_tokens=spec_num_tokens,
        extra_triton_kernels=(_expand_k_row_lengths_kernel,),
        extra_assert=_check_dsa,
    )

    # KVP > 1 and subclasses overriding refresh_decode_metadata (like AscendDSABackend)
    # must disable in-graph refresh.
    import tokenspeed.runtime.layers.attention.backends.paged.dsa as dsa_mod

    monkeypatch.setattr(dsa_mod, "connect_row_exchange", lambda *args, **kwargs: None)
    kvp_cfg = _attn_config(spec, kvp_size=2, kernel_page_size=64)
    kvp_router, _, _ = _make_routed_leaf(
        lambda gid, gran: DSABackend(kvp_cfg, spec, kernel_page_size=64),
        max_bs=4,
        num_slots=16,
    )
    assert kvp_router.supports_in_graph_decode_refresh() is False

    class _CustomRefreshDSA(DSABackend):
        def refresh_decode_metadata(self, *args, **kwargs):
            return super().refresh_decode_metadata(*args, **kwargs)

    sub_router, _, _ = _make_routed_leaf(
        lambda gid, gran: _CustomRefreshDSA(cfg, spec, kernel_page_size=64),
        max_bs=4,
        num_slots=16,
    )
    assert sub_router.supports_in_graph_decode_refresh() is False


@torch.inference_mode()
def _check_dsa_in_graph_refresh_memory_saver_release() -> None:
    """Verify DSABackend in-graph decode refresh (expand_k_row_lengths + dsa_plan)
    achieves 0 ordinary-pool occupancy across 3 VMM pause/resume cycles."""
    from functools import partial

    import tokenspeed_kernel.workspace as workspace

    from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
        TorchMemorySaverAdapter,
    )

    global_server_args_dict["numerics"] = "auto"
    global_server_args_dict["dsa_slot_order"] = "selection"

    saver = TorchMemorySaverAdapter.create(enable=True, device="cuda")
    workspace.set_zeroed_state_region(partial(saver.named_region, "workspace"))
    workspace.register_workspace_region(partial(saver.named_region, "workspace"))
    padded_bs, max_bs, num_slots, width = 4, 8, 16, 1
    pad_slot = num_slots - 1
    spec = _dsa_spec()
    cfg = _attn_config(spec, max_bs=max_bs, spec_num_tokens=width, kernel_page_size=64)

    with saver.named_region("runtime_states"):
        decode_step_ctrl = torch.zeros(2, dtype=torch.int32, device="cuda")
        states = RuntimeStates(
            req_pool_size=pad_slot,
            input_vocab_size=64,
            vocab_size=64,
            output_length=width,
            device="cuda",
        )
    with saver.named_region("executor_inputs"):
        ib = InputBuffers(
            max_bs=max_bs,
            max_num_tokens=max_bs * width,
            state_write_padding_pool_index=pad_slot,
            device="cuda",
        )
    with saver.named_region("attention_state"):
        router, _, _ = _make_routed_leaf(
            lambda gid, gran: DSABackend(cfg, spec, kernel_page_size=64),
            max_bs=max_bs,
            num_slots=num_slots,
            spec_num_tokens=width,
        )

    assert router.supports_in_graph_decode_refresh() is True
    ib.warmup_kernels(states.valid_cache_lengths)
    router.warmup_decode_kernels()
    states.valid_cache_lengths[3] = 128
    states.valid_cache_lengths[11] = 256

    op = _SlotForwardOp(
        slots=[3, 11],
        windows={FULL: (np.array([[10, 11, 12], [20, 21, 22]], dtype=np.int32), 3)},
        spans={FULL: np.array([[0, 3], [0, 3]], dtype=np.int32)},
    )
    router.prepare_incremental_decode_tables(op, [101, 102])

    with saver.named_region("executor_inputs"):
        placeholder = {
            FULL: torch.zeros((padded_bs, 1), dtype=torch.int32, device="cuda")
        }
    router.init_forward_metadata_capture_cuda_graph(
        padded_bs,
        torch.zeros((padded_bs,), dtype=torch.int64, device="cuda"),
        torch.ones((padded_bs,), dtype=torch.int32, device="cuda"),
        ForwardMode.DECODE,
        block_tables=placeholder,
    )
    del placeholder

    def prologue():
        fused_decode_input_prep_padded(
            req_pool_indices=ib.req_pool_indices_buf,
            valid_cache_lengths=states.valid_cache_lengths,
            positions=ib.positions_buf,
            seq_lens=ib.seq_lens_buf,
            state_write_req_pool_indices=ib.state_write_req_pool_indices_buf,
            input_lengths=ib.input_lengths_buf,
            input_ids=ib.input_ids_buf,
            mrope_positions=ib.mrope_positions_buf,
            actual_bs=0,
            actual_bs_dev=decode_step_ctrl[:1],
            padded_bs=padded_bs,
            clear_bs=ib.max_bs,
            clear_tokens=ib.max_num_tokens,
            clear_input_lengths=ib.max_num_tokens,
            clear_mrope_tokens=0,
            input_ids_clear_start=padded_bs * width,
            uniform_input_length=width,
            req_pool_padding_slot=0,
            state_write_padding_slot=pad_slot,
        )
        router.refresh_decode_metadata_in_graph(
            padded_bs=padded_bs,
            actual_bs_dev=decode_step_ctrl[:1],
            req_pool_indices=ib.req_pool_indices_buf[:padded_bs],
            seq_lens=ib.seq_lens_buf[:padded_bs],
            stopped=states.stopped,
        )

    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        decode_step_ctrl.zero_()
        prologue()
    cap_stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(cap_stream):
        with saver.cuda_graph(graph, pool=None, stream=cap_stream, tag="cuda_graph"):
            prologue()
    cap_stream.synchronize()

    leaf = router.leaves[FULL]
    md = leaf.forward_decode_metadata
    seq2d_ptr = md._dsa_seq_lens_2d.data_ptr()
    sched_ptr = (
        None if md._dsa_plan.schedule is None else md._dsa_plan.schedule.data_ptr()
    )

    decode_step_ctrl.copy_(
        torch.tensor([2, padded_bs], dtype=torch.int32, pin_memory=True),
        non_blocking=True,
    )
    ib.req_pool_indices_buf[:2].copy_(
        torch.tensor([3, 11], dtype=torch.int64, pin_memory=True), non_blocking=True
    )
    graph.replay()
    torch.cuda.synchronize()
    assert md._dsa_seq_lens_2d.view(-1).tolist() == [129, 257, 1, 1]
    assert md.page_table[0, :3].tolist() == [10, 11, 12]
    assert md.page_table[1, :3].tolist() == [20, 21, 22]

    for cycle in range(3):
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        saver.pause(tag="cuda_graph")
        saver.pause(tag="weights")
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        ordinary = sum(
            s["total_size"]
            for s in torch.cuda.memory_snapshot()
            if s["device"] == torch.cuda.current_device()
            and tuple(s["segment_pool_id"]) == (0, 0)
        )
        assert ordinary == 0, f"cycle {cycle}: leaked {ordinary} bytes in (0, 0)"
        saver.resume(tag="weights")
        saver.resume(tag="cuda_graph")
        assert md._dsa_seq_lens_2d.data_ptr() == seq2d_ptr
        if sched_ptr is not None:
            assert md._dsa_plan.schedule.data_ptr() == sched_ptr
        graph.replay()
        torch.cuda.synchronize()
        assert md._dsa_seq_lens_2d.view(-1).tolist() == [129, 257, 1, 1]
        assert md.page_table[0, :3].tolist() == [10, 11, 12]

    graph.reset()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires native CUDA VMM memory-saver hooks",
)
def test_dsa_in_graph_refresh_memory_saver_zero_occupancy() -> None:
    """Subprocess 3-cycle VMM release/resume check for DSABackend in-graph refresh."""
    memory_saver = pytest.importorskip("torch_memory_saver")
    repo_root = Path(__file__).resolve().parents[2]
    with memory_saver.configure_subprocess():
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [
                str(repo_root / "python"),
                str(repo_root / "tokenspeed-kernel" / "python"),
                str(repo_root),
            ]
        )
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from test.runtime.test_mla_dsa_in_graph_decode import "
                "_check_dsa_in_graph_refresh_memory_saver_release; "
                "_check_dsa_in_graph_refresh_memory_saver_release()",
            ],
            cwd=repo_root,
            env=env,
            check=True,
            timeout=300,
        )
