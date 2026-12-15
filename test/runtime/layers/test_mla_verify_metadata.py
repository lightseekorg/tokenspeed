from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.layers.attention.backends.paged import mla as mla_backend


def _run_mla_decode(
    monkeypatch,
    *,
    is_draft: bool,
    bs: int = 2,
    q_len_per_req: int = 2,
    data_type: torch.dtype = torch.float32,
    page_size: int = 16,
    draft_block_decode: bool = False,
    causal: bool = False,
    sliding_window_size: int = -1,
    query_blocks: bool = False,
    block_size: int | None = None,
    num_extends: int = 0,
) -> dict[str, torch.Tensor]:
    captured = {}

    def fake_mla_decode_with_kvcache(**kwargs):
        captured.update(kwargs)
        return torch.zeros(*kwargs["q"].shape[:-1], 4)

    monkeypatch.setattr(
        mla_backend, "mla_decode_with_kvcache", fake_mla_decode_with_kvcache
    )

    def probe(**kwargs):
        assert kwargs["noncausal_block_size"] == (
            q_len_per_req if draft_block_decode and not causal else 1
        )
        return query_blocks

    monkeypatch.setattr(mla_backend, "supports_mla_decode_query_blocks", probe)
    backend = object.__new__(mla_backend.MLAAttnBackend)
    spec = block_size or q_len_per_req
    metadata_rows = bs * spec if draft_block_decode else bs
    seq_lens = torch.tensor([64, 128], dtype=torch.int32)[:bs]
    block_seq_lens = seq_lens
    if draft_block_decode:
        seq_lens = seq_lens.repeat_interleave(spec)
    elif num_extends:
        # Extend requests precede the decode requests in a mixed round.
        metadata_rows += num_extends
        seq_lens = torch.cat(
            (torch.full((num_extends,), 999, dtype=torch.int32), seq_lens)
        )
    backend.forward_decode_metadata = SimpleNamespace(
        num_extends=num_extends,
        page_table=torch.zeros(metadata_rows, 1, dtype=torch.int32),
        seq_lens=seq_lens,
        # Built once per forward alongside the expanded rows above.
        block_page_table=torch.zeros(bs, 1, dtype=torch.int32),
        block_seq_lens=block_seq_lens,
    )
    backend.is_draft = is_draft
    backend.draft_block_decode = draft_block_decode
    backend.draft_block_causal = causal
    backend.spec_num_tokens = spec if draft_block_decode else 1
    backend.max_context_len = 256
    backend.kernel_page_size = page_size
    backend.kv_lora_rank = 2
    backend.qk_nope_head_dim = 2
    backend.qk_rope_head_dim = 2
    backend.kv_cache_dim = 4
    backend.data_type = data_type
    backend.kernel_solution = None
    backend.decode_kernel_plan = None
    backend._query_block_decode = {}
    backend._query_rows = {}

    layer = SimpleNamespace(
        tp_q_head_num=1,
        head_dim=4,
        v_head_dim=4,
        scaling=1.0,
        logit_cap=0.0,
        layer_id=0,
        sliding_window_size=sliding_window_size,
    )
    token_to_kv_pool = SimpleNamespace(
        get_key_buffer=lambda layer_id: torch.zeros(page_size, 4).to(data_type)
    )

    backend.forward_decode(
        q=torch.zeros(bs * q_len_per_req, 4).to(data_type),
        k=None,
        v=None,
        layer=layer,
        out_cache_loc=torch.empty(0, dtype=torch.int32),
        token_to_kv_pool=token_to_kv_pool,
        bs=bs,
    )
    return captured


def test_target_verify_cache_seqlens_count_back_from_final_lengths(monkeypatch):
    cache_seqlens = _run_mla_decode(monkeypatch, is_draft=False)["cache_seqlens"]

    assert cache_seqlens.tolist() == [63, 64, 127, 128]


def test_draft_cache_seqlens_count_forward_from_base_lengths(monkeypatch):
    cache_seqlens = _run_mla_decode(monkeypatch, is_draft=True)["cache_seqlens"]

    assert cache_seqlens.tolist() == [64, 65, 128, 129]


@pytest.mark.parametrize("is_draft,expected", [(False, [64, 128]), (True, [67, 131])])
def test_causal_query_blocks_pass_per_request_final_lengths(
    monkeypatch, is_draft, expected
):
    """Query i sees cache_seqlens - q_len + i + 1 tokens on the query axis.

    Target verify publishes the final length. Draft catch-up publishes the
    length its first query sees, so the final length is q_len - 1 further.
    """
    captured = _run_mla_decode(
        monkeypatch,
        is_draft=is_draft,
        q_len_per_req=4,
        query_blocks=True,
        num_extends=1,
    )

    assert captured["q"].shape[:2] == (2, 4)
    assert captured["page_table"].shape[0] == 2
    assert captured["cache_seqlens"].tolist() == expected
    assert captured["noncausal_block_size"] == 1
    assert captured["window_left"] == -1


def test_fp8_decode_dispatches_with_native_fp8_query(monkeypatch):
    captured = _run_mla_decode(
        monkeypatch,
        is_draft=False,
        bs=1,
        q_len_per_req=1,
        data_type=torch.float8_e4m3fn,
        page_size=64,
    )

    assert captured["q"].dtype == torch.float8_e4m3fn


def test_dflash2_block_decode_passes_exact_sliding_window(monkeypatch):
    captured = _run_mla_decode(
        monkeypatch,
        is_draft=True,
        bs=2,
        q_len_per_req=8,
        draft_block_decode=True,
        # PagedAttention stores HF's inclusive window as window_left.
        sliding_window_size=4095,
    )

    assert captured["window_left"] == 4095
    assert captured["noncausal_block_size"] == 8
    assert captured["q"].shape[0] == 16


@pytest.mark.parametrize("window", [4095, -1])
def test_a_block_folds_onto_the_query_axis_when_a_kernel_takes_it(monkeypatch, window):
    """One row per request instead of one per block position, same mask.

    The flattened metadata repeats each request's page table and block-end
    length once per block position, so the un-expanded rows are the request.
    The layout follows the kernel and not the mask: a draft mixes windowed and
    full-attention layers over one metadata buffer, so both fold whenever a
    kernel says it reads the query-axis form.
    """
    captured = _run_mla_decode(
        monkeypatch,
        is_draft=True,
        bs=2,
        q_len_per_req=8,
        draft_block_decode=True,
        sliding_window_size=window,
        query_blocks=True,
    )

    assert captured["q"].shape[:2] == (2, 8)
    assert captured["page_table"].shape[0] == 2
    assert captured["cache_seqlens"].tolist() == [64, 128]
    assert captured["noncausal_block_size"] == 8
    assert captured["window_left"] == window


def test_a_block_layer_keeps_the_flattened_rows_when_no_kernel_reads_the_fold(
    monkeypatch,
):
    """Declining leaves the contract every other configuration has always sent."""
    captured = _run_mla_decode(
        monkeypatch,
        is_draft=True,
        bs=2,
        q_len_per_req=8,
        draft_block_decode=True,
        sliding_window_size=4095,
        query_blocks=False,
    )

    assert captured["q"].shape[:2] == (16, 1)
    assert captured["page_table"].shape[0] == 16


@pytest.mark.parametrize("query_blocks", [True, False])
def test_a_causal_windowed_block_folds_when_a_kernel_takes_it(
    monkeypatch, query_blocks
):
    """Kimi-K3.1's DFlash2 draft: causal blocks over sliding-window layers.

    On the query axis the kernel backs each query off the request's block-end
    length; declined, every position keeps its own flattened row.
    """
    captured = _run_mla_decode(
        monkeypatch,
        is_draft=True,
        bs=2,
        q_len_per_req=8,
        draft_block_decode=True,
        causal=True,
        sliding_window_size=1023,
        query_blocks=query_blocks,
    )

    assert captured["noncausal_block_size"] == 1
    assert captured["window_left"] == 1023
    if query_blocks:
        assert captured["q"].shape[:2] == (2, 8)
        assert captured["page_table"].shape[0] == 2
        assert captured["cache_seqlens"].tolist() == [64, 128]
    else:
        assert captured["q"].shape[:2] == (16, 1)
        assert captured["page_table"].shape[0] == 16


def test_a_causal_block_without_a_window_never_asks_for_the_fold(monkeypatch):
    """Kimi-K3.1's DSpark draft keeps the query-row decision it always had."""
    monkeypatch.setattr(
        mla_backend, "supports_mla_decode_query_rows", lambda **kwargs: False
    )
    captured = _run_mla_decode(
        monkeypatch,
        is_draft=True,
        bs=2,
        q_len_per_req=8,
        draft_block_decode=True,
        causal=True,
        query_blocks=True,
    )

    assert captured["q"].shape[:2] == (16, 1)
    assert captured["window_left"] == -1


def test_a_flattened_block_never_skips_metadata_rows_for_extends(monkeypatch):
    """A block round has no extend split to apply.

    ``refresh_decode_metadata`` expands rows ``[0, bs)`` into
    ``[0, bs * block)`` and the drafter's query covers those same requests, so
    skipping metadata rows while keeping every query row runs the kernel off
    the end of both, and a drafter that is not ``kimi_mla`` reports
    ``num_extends == bs`` -- enough to empty the slice outright.
    """
    captured = _run_mla_decode(
        monkeypatch,
        is_draft=True,
        bs=2,
        q_len_per_req=8,
        draft_block_decode=True,
        query_blocks=False,
        num_extends=2,
    )

    assert captured["q"].shape[0] == 16
    assert captured["page_table"].shape[0] == 16
    assert captured["cache_seqlens"].shape[0] == 16


def test_a_narrower_draft_forward_than_its_block_keeps_the_flattened_rows(monkeypatch):
    """Un-expanding is only valid on the stride the metadata was built with.

    ``resolve_speculative_num_tokens`` reconciles the draft's forward width
    with its block for every drafter in tree, so this is the arithmetic's
    guard rather than a live configuration: a forward narrower than its block
    would stride into the next request's rows.
    """
    captured = _run_mla_decode(
        monkeypatch,
        is_draft=True,
        bs=2,
        q_len_per_req=7,
        draft_block_decode=True,
        sliding_window_size=-1,
        query_blocks=True,
        block_size=8,
    )
    assert captured["q"].shape[:2] == (14, 1)
    assert captured["noncausal_block_size"] == 8


def test_the_metadata_fold_rows_are_every_spec_th_expanded_row() -> None:
    """The fold reads the rows the block was expanded from.

    The block entries are the per-request rows repeated ``spec`` times, so the
    rows the fold reads have to equal every ``spec``-th expanded entry.
    """
    bs, spec, pages = 2, 4, 3
    backend = object.__new__(mla_backend.MLAAttnBackend)
    backend.spec_num_tokens = spec
    backend.max_context_len = 256
    backend.max_num_pages = pages
    backend.draft_block_decode = True  # block_decode_active/_expansion derive
    backend._decode_views_by_bs = {}
    backend._block_page_table_buf = None
    backend._block_seq_lens_buf = None
    backend.page_table_buf = torch.zeros(bs * spec, pages, dtype=torch.int32)
    backend.seq_lens_buf = torch.zeros(bs * spec, dtype=torch.int32)

    page_table = torch.arange(bs * pages, dtype=torch.int32).view(bs, pages)
    seq_lens = torch.tensor([64, 128], dtype=torch.int32)
    backend.refresh_decode_metadata(bs, bs, seq_lens, page_table)
    backend.fill_block_decode_seq_lens(bs, seq_lens)
    metadata = backend.forward_decode_metadata

    torch.testing.assert_close(metadata.block_page_table, metadata.page_table[0::spec])
    torch.testing.assert_close(metadata.block_seq_lens, metadata.seq_lens[0::spec])


def _encode_split_tasks(split_kvs: torch.Tensor) -> torch.Tensor:
    """The planner's packed int64 chunk map: ``(request << 32) | split``."""
    return torch.tensor(
        [
            (request << 32) | split
            for request, count in enumerate(split_kvs.tolist())
            for split in range(count)
        ],
        dtype=torch.int64,
    )


def _run_cutedsl_decode(
    monkeypatch,
    *,
    bs: int = 2,
    q_len_per_req: int = 8,
    draft_block_decode: bool = True,
    block_size: int = 8,
    sliding_window_size: int = -1,
    num_extends: int = 0,
    split_kvs: torch.Tensor | None = None,
) -> dict:
    """The CuteDSL leaf's decode call, with the kernel replaced by a probe."""
    from tokenspeed.runtime.layers.attention.backends.paged import (
        tokenspeed_mla as cutedsl_backend,
    )

    captured = {}

    def fake_tokenspeed_mla_decode(**kwargs):
        captured.update(kwargs)
        return torch.zeros(*kwargs["query"].shape[:-1], 4)

    monkeypatch.setattr(
        cutedsl_backend, "tokenspeed_mla_decode", fake_tokenspeed_mla_decode
    )
    backend = object.__new__(cutedsl_backend.CuteDSLMLABackend)
    backend._dcp = None
    backend.min_kv_split = 1
    spec = block_size if draft_block_decode else 1
    seq_lens = torch.tensor([64, 128], dtype=torch.int32)[:bs]
    backend.forward_decode_metadata = cutedsl_backend.CuteDSLMLADecodeMetadata(
        num_extends=num_extends,
        page_table=torch.zeros(bs * spec, 1, dtype=torch.int32),
        max_seq_len_k=256,
        seq_lens_k=seq_lens.repeat_interleave(spec),
        block_page_table=torch.zeros(bs, 1, dtype=torch.int32),
        block_seq_lens=seq_lens,
    )
    backend.draft_block_decode = draft_block_decode
    backend.draft_block_causal = False
    backend.spec_num_tokens = spec
    backend.is_draft = draft_block_decode
    backend.data_type = torch.float32
    backend.kv_lora_rank = 2
    backend.qk_rope_head_dim = 2
    backend.kv_cache_dim = 4
    backend.kernel_page_size = 32
    backend._cutedsl_workspace = lambda q_len: torch.empty(0, dtype=torch.int8)
    backend._logged_block_layouts = set()
    backend.tree_verify = None
    backend.tree_draft = None
    backend._decode_split_kvs_buf = split_kvs
    backend._decode_split_offsets_buf = (
        torch.cat((torch.zeros(1, dtype=torch.int32), split_kvs.cumsum(0).int()))
        if split_kvs is not None
        else None
    )
    backend._decode_split_tasks_buf = (
        _encode_split_tasks(split_kvs) if split_kvs is not None else None
    )

    layer = SimpleNamespace(
        tp_q_head_num=1,
        head_dim=4,
        v_head_dim=4,
        scaling=1.0,
        layer_id=0,
        sliding_window_size=sliding_window_size,
    )
    backend.forward_decode(
        q=torch.zeros(bs * q_len_per_req, 4),
        k=None,
        v=None,
        layer=layer,
        out_cache_loc=torch.empty(0, dtype=torch.int32),
        token_to_kv_pool=SimpleNamespace(
            get_key_buffer=lambda layer_id: torch.zeros(32, 4)
        ),
        bs=bs,
    )
    return captured


@pytest.mark.parametrize("window", [4095, -1])
def test_the_cutedsl_block_decode_carries_its_window_on_the_query_axis(
    monkeypatch, window
):
    """The same fold on the CuteDSL leaf, under either mask."""
    splits = torch.tensor([7, 3], dtype=torch.int32)
    captured = _run_cutedsl_decode(
        monkeypatch, sliding_window_size=window, split_kvs=splits
    )

    assert captured["query"].shape[:2] == (2, 8)
    assert captured["block_tables"].shape[0] == 2
    assert captured["seq_lens"].tolist() == [64, 128]
    assert captured["window_left"] == window
    assert captured["causal_mask"] is False
    if window >= 0:
        assert captured["block_split_kvs"] is None
        assert captured["block_split_tasks"] is None
    else:
        torch.testing.assert_close(captured["block_split_kvs"], splits)
        # Offsets slice by request; the task map passes whole, indexed absolutely.
        torch.testing.assert_close(
            captured["block_split_tasks"], _encode_split_tasks(splits)
        )


def test_the_cutedsl_target_verify_path_keeps_its_causal_windowless_call(monkeypatch):
    splits = torch.tensor([7, 3], dtype=torch.int32)
    captured = _run_cutedsl_decode(
        monkeypatch, q_len_per_req=2, draft_block_decode=False, split_kvs=splits
    )

    assert captured["query"].shape[:2] == (2, 2)
    assert captured["seq_lens"].tolist() == [64, 128]
    assert captured["window_left"] == -1
    assert captured["causal_mask"] is True
    torch.testing.assert_close(captured["block_split_kvs"], splits)
    torch.testing.assert_close(
        captured["block_split_tasks"], _encode_split_tasks(splits)
    )


def test_a_narrower_cutedsl_draft_forward_refuses_to_drop_the_window(monkeypatch):
    with pytest.raises(ValueError, match="query axis"):
        _run_cutedsl_decode(monkeypatch, q_len_per_req=7, sliding_window_size=4095)


def test_a_flattened_cutedsl_block_never_skips_metadata_rows_for_extends(monkeypatch):
    captured = _run_cutedsl_decode(
        monkeypatch, q_len_per_req=7, sliding_window_size=-1, num_extends=2
    )

    assert captured["query"].shape[0] == 14
    assert captured["block_tables"].shape[0] == 16
    assert captured["seq_lens"].shape[0] == 16


def test_the_cutedsl_metadata_carries_the_rows_the_block_expanded_from() -> None:
    """Same invariant as the shared leaf: the fold rows are every spec-th entry."""
    from tokenspeed.runtime.layers.attention.backends.paged import (
        tokenspeed_mla as cutedsl_backend,
    )

    bs, spec, pages = 2, 4, 3
    backend = object.__new__(cutedsl_backend.CuteDSLMLABackend)
    backend._dcp = None
    backend.spec_num_tokens = spec
    backend.max_context_len = 256
    backend.draft_block_decode = True
    backend.draft_block_causal = False
    backend._decode_views_by_bs = {}
    backend._block_page_table_buf = None
    backend._block_seq_lens_buf = None
    backend._decode_split_kvs_buf = None
    backend.page_table_buf = torch.zeros(bs * spec, pages, dtype=torch.int32)
    backend.seq_lens_buf = torch.zeros(bs * spec, dtype=torch.int32)

    page_table = torch.arange(bs * pages, dtype=torch.int32).view(bs, pages)
    seq_lens = torch.tensor([64, 128], dtype=torch.int32)
    backend.refresh_decode_metadata(bs, bs, seq_lens, page_table)
    metadata = backend.forward_decode_metadata

    torch.testing.assert_close(metadata.block_page_table, metadata.page_table[0::spec])
    torch.testing.assert_close(metadata.block_seq_lens, metadata.seq_lens_k[0::spec])


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="requires an SM100-family GPU",
)
@pytest.mark.parametrize("cache_dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize("mode", ["verify", "chain", "mtp", "block"])
def test_split_counts_follow_live_lengths_during_graph_replay(cache_dtype, mode):
    from tokenspeed_mla import tokenspeed_mla_decode_split_kvs

    from tokenspeed.runtime.layers.attention.backends.paged.tokenspeed_mla import (
        CuteDSLMLABackend,
    )
    from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
    from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig

    spec = MLAConfig(
        backend_name="tokenspeed_mla",
        num_attention_heads=96,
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
    config = AttnConfig(
        device="cuda",
        dtype=torch.bfloat16,
        kv_cache_dtype=cache_dtype,
        kv_cache_quant_method="",
        context_len=16384,
        max_bs=4,
        max_resident_requests=4,
        speculative_num_draft_tokens=4,
        is_draft=mode != "verify",
        draft_block_decode=mode == "block",
        components=(spec,),
    )
    leaf = CuteDSLMLABackend(config, spec, kernel_page_size=64)
    leaf.init_cuda_graph_state(4)
    lengths = torch.tensor([512, 8192], dtype=torch.int32, device="cuda")
    tables = torch.zeros((2, 256), dtype=torch.int32, device="cuda")
    leaf.refresh_decode_metadata(2, 2, lengths, tables)
    counts = leaf._decode_split_kvs_buf[:2]

    def update():
        if mode == "block":
            leaf.fill_block_decode_seq_lens(2, lengths)
        elif mode == "chain":
            leaf.advance_draft_forward_metadata(lengths)
        elif mode == "mtp":
            leaf.update_draft_forward_metadata(lengths)
        else:
            leaf.refresh_decode_metadata(2, 2, lengths, tables)

    def planned(values):
        expected = torch.empty(2, dtype=torch.int32, device="cuda")
        tokenspeed_mla_decode_split_kvs(
            torch.tensor(values, dtype=torch.int32, device="cuda"),
            expected,
            torch.empty(3, dtype=torch.int32, device="cuda"),
            torch.empty_like(leaf._decode_split_tasks_buf),
            num_heads=96,
            q_len=1 if mode == "chain" else 4,
            max_seq_len=16384,
            min_split_kv=1,
            dtype=cache_dtype,
        )
        return expected.tolist()

    update()
    expected = planned([512, 8192])
    assert expected[0] < expected[1]
    assert counts.tolist() == expected
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        update()
    lengths.copy_(lengths.flip(0))
    graph.replay()
    assert counts.tolist() == expected[::-1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
