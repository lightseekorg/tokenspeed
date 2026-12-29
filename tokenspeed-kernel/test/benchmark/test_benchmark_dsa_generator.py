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

from __future__ import annotations

from typing import Any

import pytest
import tokenspeed_kernel.benchmark.generators.dsa as dsa_generator
import torch
from dsa_helpers import make_dsa_decode_plan
from tokenspeed_kernel.benchmark.harness import (
    BenchmarkCaseError,
    BenchmarkRequest,
    BenchmarkStatus,
)

_GLM53_CONFIG = {
    "model_profile": "glm53_flash_tp4",
    "dtype": "bfloat16",
    "kv_cache_dtype": "bfloat16",
    "index_heads": 32,
    "index_head_dim": 128,
    "local_attention_heads": 16,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 256,
    "qk_rope_head_dim": 0,
    "pool_size": 4,
    "index_page_stride_bytes": 23296,
    "kv_page_size": 64,
    "topk_tokens": 2048,
    "max_context": 131072,
    "max_logits_bytes": 512 * 1024 * 1024,
}


def _request(
    mode: str = "test",
    parameters: dict[str, Any] | None = None,
) -> BenchmarkRequest:
    return BenchmarkRequest(
        family="attention",
        mode=mode,
        parameters=parameters or {},
        solution=None,
        registration=None,
        cold_cache=True,
        seed=42,
    )


def _config(**overrides: object) -> dsa_generator._DSAConfig:
    request = _request(parameters={**_GLM53_CONFIG, **overrides})
    return dsa_generator._resolve_config(request, dsa_generator._KPOOL_MODEL_PROFILES)


def test_dsa_generator_resolves_explicit_config_and_derived_geometry() -> None:
    config = _config()

    assert config.dtype is torch.bfloat16
    assert config.kv_cache_dtype is torch.bfloat16
    assert config.index_heads == 32
    assert config.local_attention_heads == 16
    assert config.index_rows_per_page == 16
    assert config.topk_pools == 512
    assert config.selected_width == 2051
    assert config.qk_head_dim == 512
    assert config.dsa_softmax_scale == pytest.approx(256**-0.5)
    assert dsa_generator._common_parameters(config)["attention_heads"] == 16


def test_dsa_generator_supports_fp8_kv_cache_configuration() -> None:
    config = _config(kv_cache_dtype="float8_e4m3fn")

    assert config.dtype is torch.bfloat16
    assert config.kv_cache_dtype is torch.float8_e4m3fn
    assert dsa_generator._common_parameters(config)["kv_cache_dtype"] == "float8_e4m3fn"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("model_profile", "unknown"),
        ("dtype", "float32"),
        ("kv_cache_dtype", "float32"),
    ],
)
def test_dsa_generator_rejects_unimplemented_config_values(
    name: str,
    value: str,
) -> None:
    with pytest.raises(BenchmarkCaseError, match=f"Implemented DSA {name}"):
        _config(**{name: value})


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"index_head_dim": 64}, "index_head_dim must be divisible"),
        ({"topk_tokens": 2050}, "topk_tokens must be divisible"),
        ({"kv_page_size": 65}, "kv_page_size must be divisible"),
        ({"index_page_stride_bytes": 2000}, "fit and align"),
    ],
)
def test_dsa_generator_rejects_inconsistent_derived_geometry(
    overrides: dict[str, int],
    message: str,
) -> None:
    with pytest.raises(BenchmarkCaseError, match=message):
        _config(**overrides)


def test_dsa_generator_rejects_unsupported_validation() -> None:
    request = _request(parameters={"validation": {"runs": 1}})
    with pytest.raises(BenchmarkCaseError, match="not implemented"):
        dsa_generator._resolve_config(request, dsa_generator._KPOOL_MODEL_PROFILES)


@pytest.mark.parametrize(
    ("mode", "prepare", "shape", "trait_name", "trait_value"),
    [
        (
            "kpool_prefill_topk",
            dsa_generator.prepare_kpool_prefill_topk,
            {"batch": 1, "prefix_tokens": 0, "query_tokens_per_sequence": 64},
            "has_prefill_plan",
            True,
        ),
        (
            "kpool_decode_topk",
            dsa_generator.prepare_kpool_decode_topk,
            {"batch": 1, "q_len_per_req": 4, "sequence_length": 8192},
            "q_len",
            4,
        ),
    ],
)
def test_kpool_generator_selection_traits_match_operation_api(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    prepare: Any,
    shape: dict[str, object],
    trait_name: str,
    trait_value: object,
) -> None:
    captured: dict[str, object] = {}

    def capture_selection(*_args, traits, **_kwargs):
        captured.update(traits)
        raise RuntimeError("selection captured")

    monkeypatch.setattr(dsa_generator, "load_builtin_kernels", lambda: None)
    monkeypatch.setattr(dsa_generator, "_select_registration", capture_selection)
    request = _request(mode, {**_GLM53_CONFIG, **shape})

    with pytest.raises(RuntimeError, match="selection captured"):
        prepare(request, None)

    assert captured[trait_name] == trait_value


def test_dsa_generator_builds_page_aligned_prefill_metadata() -> None:
    metadata = dsa_generator._prefill_metadata(
        2,
        0,
        68,
        config=_config(),
        device="cpu",
    )

    assert metadata["query_start_loc"].tolist() == [0, 68, 136]
    assert metadata["req_ids"].tolist() == [0] * 68 + [1] * 68
    assert metadata["pool_workspace_slots"].tolist() == (
        list(range(17)) + list(range(32, 49))
    )
    assert metadata["row_starts"].tolist() == [0] * 68 + [17] * 68
    assert metadata["row_ends"][[0, 63, 64, 67, 68, 131, 132, 135]].tolist() == [
        0,
        16,
        16,
        17,
        17,
        33,
        33,
        34,
    ]
    assert metadata["max_num_pools"] == 17


def test_dsa_generator_uses_configured_index_page_stride(monkeypatch) -> None:
    original_empty = torch.empty
    config = _config()

    def cpu_randn(shape, *, generator, dtype):
        _ = generator
        return torch.randn(shape, dtype=dtype)

    monkeypatch.setattr(dsa_generator, "_randn", cpu_randn)
    monkeypatch.setattr(
        dsa_generator.torch,
        "empty",
        lambda shape, *, dtype, device: original_empty(shape, dtype=dtype),
    )
    cache, values, scales = dsa_generator._packed_index_cache(
        3,
        config=config,
        generator=torch.Generator(device="cpu"),
    )

    assert cache.shape == (3, 2112)
    assert cache.stride() == (23296, 1)
    assert values.shape == (3, 16, 128)
    assert scales.shape == (3, 16, 1)
    assert values.stride(0) == 23296
    assert scales.stride(0) == 5824


def test_dsa_generator_reuses_runtime_history_table_for_index_and_kv() -> None:
    index_table, kv_table, pages_per_request = dsa_generator._page_tables(
        2,
        128,
        config=_config(),
        device="cpu",
    )

    assert pages_per_request == 2
    assert index_table.tolist() == [[0, 1], [2, 3]]
    assert kv_table is index_table


def test_dsa_generator_uses_positive_decode_append_pages() -> None:
    table, index_pages = dsa_generator._decode_append_page_table(
        3,
        8192,
        config=_config(),
        device="cpu",
    )

    assert table.shape == (3, 128)
    assert table[:, 0].tolist() == [1, 2, 3]
    assert torch.all(table > 0)
    assert int(table.max()) < index_pages
    assert index_pages == 4


def test_dsa_generator_matches_configured_decode_tail_widths() -> None:
    config = _config()

    assert dsa_generator._decode_tail_width(1, config=config) == 4
    assert dsa_generator._decode_tail_width(4, config=config) == 8


def test_dsa_generator_preserves_fused_projection_weight_stride(monkeypatch) -> None:
    def cpu_randn(shape, *, generator, dtype):
        _ = generator
        return torch.randn(shape, dtype=dtype)

    monkeypatch.setattr(dsa_generator, "_randn", cpu_randn)
    weights = dsa_generator._kpool_scoring_weights(
        3,
        config=_config(),
        generator=torch.Generator(device="cpu"),
    )

    assert weights.shape == (3, 32)
    assert weights.stride() == (160, 1)
    assert weights.storage_offset() == 128
    assert not weights.is_contiguous()


def test_dsa_generator_builds_request_local_selected_slots() -> None:
    causal_lens = torch.tensor([2048, 2049, 2050, 2051, 2048], dtype=torch.int32)
    req_ids = torch.tensor([0, 0, 0, 0, 1], dtype=torch.int32)

    slots, valid_lens = dsa_generator._strided_selected_slots(
        causal_lens,
        req_ids,
        config=_config(),
        region_slots=4096,
        device="cpu",
    )

    assert valid_lens.tolist() == [2048, 2049, 2050, 2051, 2048]
    assert slots.shape == (5, 2051)
    assert torch.all(slots[:4][slots[:4] >= 0] < 4096)
    assert torch.all(slots[4][slots[4] >= 0] >= 4096)
    assert slots[0, 2048:].tolist() == [-1, -1, -1]


def test_dsa_generator_state_reset_restores_mutated_buffers() -> None:
    tail = torch.arange(12, dtype=torch.float32).view(3, 4)
    index = torch.arange(8, dtype=torch.float32).view(2, 4)
    reset = dsa_generator._snapshot_reset(tail, index)

    tail.zero_()
    index.add_(100)
    reset()

    assert tail.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    assert index.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]


# Full GLM-5.3 at attention TP4: single-token selections (no KPool) and a
# 64-dim RoPE tail on the 512-dim latent.
_FULL_GLM53_CONFIG = {
    **_GLM53_CONFIG,
    "model_profile": "glm53_tp4",
    "kv_cache_dtype": "float8_e4m3fn",
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "pool_size": 1,
    "index_page_stride_bytes": 8448,
    "max_context": 1048576,
}


def test_full_glm53_profile_runs_sparse_attention_cores_only(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def capture_selection(*_args, traits, **_kwargs):
        captured.update(traits)
        raise RuntimeError("selection captured")

    monkeypatch.setattr(dsa_generator, "load_builtin_kernels", lambda: None)
    monkeypatch.setattr(dsa_generator, "_select_registration", capture_selection)
    decode = {"batch": 1, "q_len_per_req": 4, "sequence_length": 8192}
    with pytest.raises(RuntimeError, match="selection captured"):
        dsa_generator.prepare_dsa_decode(
            _request("dsa_decode", {**_FULL_GLM53_CONFIG, **decode}), None
        )

    # The cores select over whole-token top-k slots with the RoPE tail.
    assert captured["topk"] == 2048
    assert captured["qk_rope_head_dim"] == 64
    assert captured["q_len"] == 4
    with pytest.raises(BenchmarkCaseError, match="Implemented DSA model_profile"):
        dsa_generator.prepare_kpool_decode_topk(
            _request("kpool_decode_topk", {**_FULL_GLM53_CONFIG, **decode}), None
        )


def test_full_glm53_selected_slots_are_single_tokens_of_each_history() -> None:
    config = dsa_generator._resolve_config(
        _request(parameters=_FULL_GLM53_CONFIG),
        dsa_generator._SPARSE_ATTENTION_MODEL_PROFILES,
    )
    causal_lens = torch.tensor([100, 2048, 5000, 3000], dtype=torch.int32)
    req_ids = torch.tensor([0, 0, 0, 1], dtype=torch.int32)

    slots, valid_lens = dsa_generator._strided_selected_slots(
        causal_lens, req_ids, config=config, region_slots=8192, device="cpu"
    )

    assert config.selected_width == 2048
    assert valid_lens.tolist() == [100, 2048, 2048, 2048]
    assert slots.shape == (4, 2048)
    assert torch.all(slots[0, 100:] == -1)
    # Every valid slot is a token of its own request's causal history.
    offsets = slots.to(torch.int64) - req_ids.to(torch.int64).unsqueeze(1) * 8192
    valid = slots >= 0
    assert torch.all(offsets[valid] >= 0)
    assert torch.all((offsets < causal_lens.to(torch.int64).unsqueeze(1))[valid])


def _overlapping_positions(causal_lens: torch.Tensor, seed: int) -> torch.Tensor:
    return dsa_generator._overlapping_positions(
        causal_lens, topk=2048, generator=torch.Generator().manual_seed(seed)
    )


def _keys_per_row(positions: torch.Tensor, rows: int) -> float:
    """Distinct keys of each group of ``rows`` consecutive rows, per row."""
    groups = positions[: positions.shape[0] // rows * rows].view(-1, rows, 2048)
    distinct = [torch.unique(group).numel() for group in groups]
    return sum(distinct) / len(distinct) / 2048


def test_overlapping_selections_share_most_keys_with_neighbouring_rows() -> None:
    # An appended turn over a 131K-token prefix, as the GLM-5.3 cases run.
    positions = _overlapping_positions(torch.arange(131073, 131073 + 256), seed=1)

    # GLM-5.3's indexer on real text: the union of 2 consecutive rows'
    # top-2048 is 1.09-1.14 times one row, of 4 rows 1.18-1.29 times.
    assert 1.05 < _keys_per_row(positions, 2) < 1.15
    assert 1.15 < _keys_per_row(positions, 4) < 1.3
    # Any two neighbours share keys, not only those of an aligned group.
    assert 1.05 < _keys_per_row(positions[1:], 2) < 1.15
    # Distant rows drift apart.
    near = torch.isin(positions[0], positions[1]).sum()
    far = torch.isin(positions[0], positions[-1]).sum()
    assert far < near - 200


def test_overlapping_selections_are_distinct_causal_keys_in_order() -> None:
    # A cold prefill crossing the top-k width: rows that see at most 2048
    # keys select all of them.
    causal_lens = torch.arange(2040, 2040 + 64)
    positions = _overlapping_positions(causal_lens, seed=2)

    live = positions >= 0
    assert live.sum(dim=1).tolist() == causal_lens.clamp(max=2048).tolist()
    assert torch.equal(
        positions[:9], torch.arange(2048).expand(9, -1).where(live[:9], -1)
    )
    # Each row's keys are distinct, ascending and causal, sinks included.
    assert torch.all((positions[:, 1:] > positions[:, :-1]) | ~live[:, 1:])
    assert torch.all(positions.max(dim=1).values < causal_lens)
    assert torch.all(positions[:, :16] == torch.arange(16))


def test_overlapping_selections_follow_the_seed() -> None:
    causal_lens = torch.arange(8193, 8193 + 32)

    first = _overlapping_positions(causal_lens, seed=3)

    assert torch.equal(first, _overlapping_positions(causal_lens, seed=3))
    assert not torch.equal(first, _overlapping_positions(causal_lens, seed=4))


def test_overlapping_slots_map_each_request_through_its_pages() -> None:
    config = dsa_generator._resolve_config(
        _request(parameters=_FULL_GLM53_CONFIG),
        dsa_generator._SPARSE_ATTENTION_MODEL_PROFILES,
    )
    metadata = dsa_generator._prefill_metadata(2, 4096, 64, config=config, device="cpu")
    causal_lens, req_ids = metadata["causal_lens"], metadata["req_ids"]
    # 65 pages of 64 tokens hold each request's 4160 tokens.
    page_table = torch.arange(130).flip(0).view(2, 65)

    slots, lens = dsa_generator._overlapping_selected_slots(
        causal_lens,
        req_ids,
        page_table,
        config=config,
        generator=torch.Generator().manual_seed(5),
    )

    # The requests draw their selections in order from one generator.
    generator = torch.Generator().manual_seed(5)
    for request in range(2):
        positions = dsa_generator._overlapping_positions(
            causal_lens[req_ids == request], topk=2048, generator=generator
        )
        pages = page_table[request][positions // 64]
        expected = pages * 64 + positions % 64
        assert torch.equal(slots[req_ids == request].to(torch.int64), expected)
    assert slots.dtype == torch.int32
    assert lens.tolist() == [2048] * 128


@pytest.mark.parametrize("selection", ["overlapping", "strided"])
def test_sparse_selection_keeps_each_request_on_its_own_pool_pages(
    selection: str,
) -> None:
    config = dsa_generator._resolve_config(
        _request(parameters=_FULL_GLM53_CONFIG),
        dsa_generator._SPARSE_ATTENTION_MODEL_PROFILES,
    )
    metadata = dsa_generator._prefill_metadata(
        2, 4032, 128, config=config, device="cpu"
    )
    causal_lens, req_ids = metadata["causal_lens"], metadata["req_ids"]

    selected = dsa_generator._sparse_selection(
        selection,
        causal_lens,
        req_ids,
        batch=2,
        sequence_length=4160,
        config=config,
        generator=torch.Generator().manual_seed(7),
    )

    # Two requests of 65 pages of 64 tokens.
    assert selected.kv_pool_slots == 2 * 65 * 64
    assert selected.lens.tolist() == [2048] * 256
    live = selected.slots >= 0
    assert torch.all(live.sum(dim=1) == 2048)
    assert torch.all(selected.slots < selected.kv_pool_slots)
    pages = [
        set((selected.slots[req_ids == r] // 64).flatten().tolist()) for r in (0, 1)
    ]
    assert not pages[0] & pages[1]


def test_shuffled_page_table_scatters_every_pool_page_once() -> None:
    config = dsa_generator._resolve_config(
        _request(parameters=_FULL_GLM53_CONFIG),
        dsa_generator._SPARSE_ATTENTION_MODEL_PROFILES,
    )

    table = dsa_generator._shuffled_page_table(
        3, 1000, config=config, generator=torch.Generator().manual_seed(6)
    )

    assert table.shape == (3, 16)
    assert torch.equal(torch.sort(table.flatten()).values, torch.arange(48))
    assert not torch.equal(table.flatten(), torch.arange(48))


@pytest.mark.parametrize(
    ("config", "selection", "message"),
    [
        (_FULL_GLM53_CONFIG, "random", "Implemented DSA selection"),
        # KPool selections pick pools of keys plus a tail.
        (_GLM53_CONFIG, "overlapping", "pool_size 1"),
    ],
)
def test_dsa_prefill_rejects_unimplemented_selections(
    config, selection, message
) -> None:
    shape = {
        "batch": 1,
        "prefix_tokens": 4096,
        "query_tokens_per_sequence": 64,
        "selection": selection,
    }
    with pytest.raises(BenchmarkCaseError, match=message):
        dsa_generator.prepare_dsa_prefill(
            _request("dsa_prefill", {**config, **shape}), None
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"kvp_size": 0}, "kvp_size must be a positive integer"),
        ({"kvp_size": 2.0}, "kvp_size must be a positive integer"),
        ({"kvp_size": 2048}, "every rank at least q_len_per_req"),
    ],
)
def test_dsa_decode_rejects_invalid_kv_parallel_split(overrides, message) -> None:
    shape = {"batch": 1, "q_len_per_req": 4, "sequence_length": 4096, **overrides}
    with pytest.raises(BenchmarkCaseError, match=message):
        dsa_generator.prepare_dsa_decode(
            _request("dsa_decode", {**_FULL_GLM53_CONFIG, **shape}), None
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize(
    ("mode", "prepare", "shape", "tokens"),
    [
        (
            "dsa_decode",
            dsa_generator.prepare_dsa_decode,
            {"batch": 2, "q_len_per_req": 4, "sequence_length": 8192},
            8,
        ),
        *(
            (
                "dsa_prefill",
                dsa_generator.prepare_dsa_prefill,
                {
                    "batch": 2,
                    "prefix_tokens": 4096,
                    "query_tokens_per_sequence": 128,
                    "selection": selection,
                },
                256,
            )
            for selection in ("overlapping", "strided")
        ),
    ],
)
def test_full_glm53_sparse_attention_runs_over_fp8_cache(
    mode, prepare, shape, tokens
) -> None:
    from tokenspeed_kernel.platform import current_platform

    prepared = prepare(
        _request(mode, {**_FULL_GLM53_CONFIG, **shape}), current_platform()
    )
    out = prepared.invocation.invoke()
    torch.cuda.synchronize()

    assert out.shape == (tokens, 16, 512)
    assert torch.isfinite(out.float()).all()


_K31_CONFIG = {
    "model_profile": "kimi_k31_tp8",
    "dtype": "bfloat16",
    "kv_cache_dtype": "float8_e4m3fn",
    "index_heads": 32,
    "index_head_dim": 128,
    "index_k_format": "mxfp4",
    "local_attention_heads": 12,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "kv_page_size": 64,
    "topk_tokens": 2048,
    "max_context": 1048560,
}


def _k31_config(**overrides: object) -> dsa_generator._IndexerConfig:
    request = _request(parameters={**_K31_CONFIG, **overrides})
    return dsa_generator._resolve_indexer_config(request)


def test_indexer_config_derives_kimi_k31_geometry() -> None:
    config = _k31_config()

    assert config.kv_cache_dtype is torch.float8_e4m3fn
    assert config.qk_head_dim == 576
    assert config.index_row_bytes == 68
    assert config.table_columns == 16384
    assert config.index_score_scale == pytest.approx(128**-0.5 * 32**-0.5)
    assert config.attention_softmax_scale == pytest.approx(192**-0.5)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"model_profile": "glm53_flash_tp4"}, "model_profile"),
        ({"index_k_format": "bf16"}, "index_k_format"),
        ({"kv_cache_dtype": "float16"}, "kv_cache_dtype"),
        ({"validation": {"runs": 1}}, "not implemented"),
    ],
)
def test_indexer_config_rejects_unimplemented_values(
    overrides: dict[str, object], message: str
) -> None:
    with pytest.raises(BenchmarkCaseError, match=message):
        _k31_config(**overrides)


def test_indexer_config_rejects_exact_registration() -> None:
    request = BenchmarkRequest(
        family="attention",
        mode="dsa_decode_topk",
        parameters=dict(_K31_CONFIG),
        solution=None,
        registration="gluon_dsa_decode_topk_mxfp4_rows_gfx950",
        cold_cache=True,
        seed=42,
    )
    with pytest.raises(BenchmarkCaseError, match="not an exact registration"):
        dsa_generator._resolve_indexer_config(request)


@pytest.mark.parametrize(
    "shape",
    [
        {"batch": 1, "q_len_per_req": 8, "sequence_length": 2047},
        {"batch": 1, "q_len_per_req": 8, "sequence_length": 1048561},
        {"batch": 0, "q_len_per_req": 8, "sequence_length": 4096},
        {"batch": 1, "q_len_per_req": 8.0, "sequence_length": 4096},
    ],
)
def test_indexer_decode_rejects_invalid_verify_shapes(shape) -> None:
    request = _request("dsa_decode_topk", {**_K31_CONFIG, **shape})
    with pytest.raises(BenchmarkCaseError):
        dsa_generator._verify_shape(request, _k31_config())


def test_indexer_verify_rows_follow_each_window_causally() -> None:
    requests, causal_lens = dsa_generator.verify_rows(2, 3, 100, device="cpu")

    assert requests.tolist() == [0, 0, 0, 1, 1, 1]
    assert causal_lens.tolist() == [98, 99, 100, 98, 99, 100]


def test_indexer_owned_page_table_follows_runtime_cache_placement() -> None:
    config = _k31_config(max_context=64 * 20)
    scheduler = dsa_generator._scheduler_page_table(
        2, 64 * 9 + 1, config=config, device="cpu"
    )

    # Ten live pages per request at the decode width; the rest are null.
    assert scheduler.shape == (2, 20)
    assert scheduler[0, :10].tolist() == list(range(1, 11))
    assert scheduler[1, :10].tolist() == list(range(11, 21))
    assert torch.all(scheduler[:, 10:] == 0)

    rank0 = dsa_generator._owned_page_table(scheduler, kvp_size=8, kvp_rank=0)
    rank3 = dsa_generator._owned_page_table(scheduler, kvp_size=8, kvp_rank=3)

    # Rank r owns block b when (b - 1) % 8 == r, as local page (b - 1) // 8 + 1.
    assert rank0[0].tolist()[:10] == [1] + [-1] * 7 + [2, -1]
    assert rank0[1].tolist()[:10] == [-1] * 6 + [3] + [-1] * 3
    assert rank3[0].tolist()[:10] == [-1] * 3 + [1] + [-1] * 6
    assert torch.all(rank0[:, 10:] == -1)


def test_indexer_spread_slots_stay_in_each_rows_history() -> None:
    requests, causal_lens = dsa_generator.verify_rows(2, 4, 3000, device="cpu")
    slots, lens = dsa_generator.spread_slots(
        causal_lens, requests, topk=2048, region_slots=3000, device="cpu"
    )

    assert slots.shape == (8, 2048)
    assert lens.tolist() == [2048] * 8
    offsets = slots.to(torch.int64) - requests.to(torch.int64).unsqueeze(1) * 3000
    assert torch.all(offsets >= 0)
    assert torch.all(offsets < causal_lens.unsqueeze(1))
    # Spread over the history rather than its first or last top-k tokens.
    assert len(set(slots[0].tolist())) > 2000


def _capture_generator_selection(monkeypatch, mode, prepare, config, shape):
    captured = {}

    def capture(_request, _platform, selected_mode, signature, traits, *_features):
        captured.update(mode=selected_mode, signature=signature, traits=traits)
        raise RuntimeError("selection captured")

    monkeypatch.setattr(dsa_generator, "load_builtin_kernels", lambda: None)
    monkeypatch.setattr(dsa_generator, "_select_indexer_registration", capture)
    with pytest.raises(RuntimeError, match="selection captured"):
        prepare(_request(mode, {**config, **shape}), None)
    return captured


def _capture_operation_selection(monkeypatch, call):
    import tokenspeed_kernel.ops.attention.dsa as dsa_ops

    captured = {}

    def capture(_family, mode, signature, *, traits, **_kwargs):
        captured.update(mode=mode, signature=signature, traits=traits)
        raise RuntimeError("selection captured")

    monkeypatch.setattr(dsa_ops, "select_kernel", capture)
    with pytest.raises(RuntimeError, match="selection captured"):
        call(dsa_ops)
    return captured


def _index_operands(rows: int, slots: int = 64 * 4):
    q = torch.zeros((rows, 32, 64), dtype=torch.uint8)
    q_scales = torch.zeros((rows, 32), dtype=torch.int32)
    weights = torch.zeros((rows, 160), dtype=torch.bfloat16)[:, 128:]
    plane = torch.zeros((slots, 68), dtype=torch.uint8)
    return q, q_scales, weights, plane


def _decode_topk_call(dsa_ops):
    q, _, weights, plane = _index_operands(16)
    return make_dsa_decode_plan(
        q,
        weights,
        torch.full((2,), 4096, dtype=torch.int32),
        plane,
        page_size=64,
        topk=2048,
        batch_invariant=False,
        q_len_per_req=8,
        slot_order="selection",
        index_k_format="mxfp4",
        logits_dtype=torch.float32,
    )


def _index_candidates_call(dsa_ops):
    q, q_scales, weights, plane = _index_operands(48)
    return dsa_ops.dsa_index_candidates(
        q,
        weights,
        plane,
        torch.zeros((8, 16384), dtype=torch.int32),
        torch.zeros(48, dtype=torch.int32),
        torch.full((48,), 4096, dtype=torch.int32),
        page_size=64,
        topk=2048,
        softmax_scale=1.0,
        initial_tokens=0,
        local_tokens=0,
        solution=None,
        q_scales=q_scales,
        query_group_size=6,
        index_k_format="mxfp4",
        logits_dtype=torch.float32,
    )


def _select_owned_call(dsa_ops):
    rows, query_words = 48, 48 * 12 * 576 // 4
    gathered = torch.zeros((8, rows * 2048 + query_words), dtype=torch.float32)
    return dsa_ops.dsa_select_owned_candidates(
        gathered[:, : rows * 2048].view(8, rows, 2048),
        torch.zeros((rows, 2048), dtype=torch.int32),
        torch.zeros((8, 16384), dtype=torch.int32),
        torch.zeros(rows, dtype=torch.int32),
        rank=0,
        topk=2048,
        page_size=64,
        solution=None,
    )


def _projected_value_call(dsa_ops):
    rows = 16
    gate = torch.zeros((rows, 12 * 128), dtype=torch.bfloat16)
    return dsa_ops.dsa_decode_projected_value(
        torch.zeros((rows, 12, 576), dtype=torch.float8_e4m3fn),
        torch.zeros((64, 1, 576), dtype=torch.float8_e4m3fn),
        torch.zeros((rows, 2048), dtype=torch.int32),
        torch.zeros(rows, dtype=torch.int32),
        1048560,
        128,
        512,
        64,
        1.0,
        64,
        torch.zeros((12, 128, 512), dtype=torch.bfloat16).transpose(1, 2),
        gate=gate,
        out=torch.empty_like(gate),
        q_len_per_req=8,
        slot_order="selection",
    )


def _dcp_records_call(dsa_ops):
    rows = 48
    return dsa_ops.dsa_decode_dcp_records(
        q=torch.zeros((8, rows, 12, 576), dtype=torch.float8_e4m3fn),
        kv_cache=torch.zeros((64, 1, 576), dtype=torch.float8_e4m3fn),
        topk_slots=torch.zeros((rows, 2048), dtype=torch.int32),
        topk_lens=torch.zeros(rows, dtype=torch.int32),
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=1.0,
        page_size=64,
        q_len_per_req=6,
        slot_order="selection",
    )


@pytest.mark.parametrize(
    ("mode", "prepare", "shape", "operation"),
    [
        (
            "dsa_decode_topk",
            dsa_generator.prepare_dsa_decode_topk,
            {"batch": 2, "q_len_per_req": 8, "sequence_length": 4096},
            _decode_topk_call,
        ),
        (
            "dsa_index_candidates",
            dsa_generator.prepare_dsa_index_candidates,
            {"batch": 8, "q_len_per_req": 6, "sequence_length": 4096, "kvp_size": 8},
            _index_candidates_call,
        ),
        (
            "dsa_select_owned_candidates",
            dsa_generator.prepare_dsa_select_owned_candidates,
            {"batch": 8, "q_len_per_req": 6, "sequence_length": 4096, "kvp_size": 8},
            _select_owned_call,
        ),
        (
            "dsa_decode_projected_value",
            dsa_generator.prepare_dsa_decode_projected_value,
            {"batch": 2, "q_len_per_req": 8, "sequence_length": 4096},
            _projected_value_call,
        ),
        (
            "dsa_decode_dcp_records",
            dsa_generator.prepare_dsa_decode_dcp_records,
            {"batch": 8, "q_len_per_req": 6, "sequence_length": 4096, "kvp_size": 8},
            _dcp_records_call,
        ),
    ],
)
def test_indexer_generator_selection_matches_operation_api(
    monkeypatch: pytest.MonkeyPatch, mode, prepare, shape, operation
) -> None:
    generator = _capture_generator_selection(
        monkeypatch, mode, prepare, _K31_CONFIG, shape
    )
    operation_selection = _capture_operation_selection(monkeypatch, operation)

    assert generator == operation_selection


# GLM-5.3's indexer: FP8 keys with one FP32 scale a row, scored with BF16
# queries.
_GLM53_INDEXER_CONFIG = {
    **_K31_CONFIG,
    "model_profile": "glm53_tp4",
    "index_k_format": "fp8_scaled",
    "local_attention_heads": 16,
    "qk_nope_head_dim": 192,
    "v_head_dim": 256,
    "max_context": 1048576,
}


def test_indexer_config_derives_glm53_fp8_scaled_geometry() -> None:
    config = dsa_generator._resolve_indexer_config(
        _request(parameters=_GLM53_INDEXER_CONFIG)
    )

    # 128 E4M3 key bytes and one FP32 scale per row.
    assert config.index_row_bytes == 132
    assert config.qk_head_dim == 576
    assert config.attention_softmax_scale == pytest.approx(256**-0.5)


def _fp8_scaled_decode_topk_call(dsa_ops):
    rows = 8
    return make_dsa_decode_plan(
        torch.zeros((rows, 32, 128), dtype=torch.bfloat16),
        torch.zeros((rows, 160), dtype=torch.bfloat16)[:, 128:],
        torch.full((2,), 4096, dtype=torch.int32),
        torch.zeros((64 * 4, 132), dtype=torch.uint8),
        page_size=64,
        topk=2048,
        batch_invariant=False,
        q_len_per_req=4,
        slot_order="selection",
        index_k_format="fp8_scaled",
        logits_dtype=torch.float32,
    )


def test_indexer_fp8_scaled_decode_topk_selection_matches_operation_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = _capture_generator_selection(
        monkeypatch,
        "dsa_decode_topk",
        dsa_generator.prepare_dsa_decode_topk,
        _GLM53_INDEXER_CONFIG,
        {"batch": 2, "q_len_per_req": 4, "sequence_length": 4096},
    )
    operation_selection = _capture_operation_selection(
        monkeypatch, _fp8_scaled_decode_topk_call
    )

    assert generator == operation_selection


def test_decode_topk_benchmark_reports_unavailable_kernel(
    fresh_registry, b200_platform, monkeypatch
) -> None:
    monkeypatch.setattr(dsa_generator, "load_builtin_kernels", lambda: None)
    shape = {"batch": 2, "q_len_per_req": 6, "sequence_length": 4096}
    request = _request("dsa_decode_topk", {**_K31_CONFIG, **shape})
    with pytest.raises(BenchmarkCaseError) as exc:
        dsa_generator.prepare_dsa_decode_topk(request, b200_platform)
    assert exc.value.status == BenchmarkStatus.NOT_APPLICABLE


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_indexer_fp8_scaled_decode_topk_selects_within_each_history() -> None:
    from tokenspeed_kernel.platform import current_platform

    shape = {"batch": 2, "q_len_per_req": 4, "sequence_length": 4096}
    prepared = dsa_generator.prepare_dsa_decode_topk(
        _request("dsa_decode_topk", {**_GLM53_INDEXER_CONFIG, **shape}),
        current_platform(),
    )
    slots, lens = prepared.invocation.invoke()
    torch.cuda.synchronize()

    # Each of the 8 verify rows keeps a full top-k of distinct history slots.
    assert slots.shape == (8, 2048)
    assert lens.tolist() == [2048] * 8
    assert all(len(set(row)) == 2048 for row in slots.tolist())


@pytest.mark.parametrize("fmt", ["mxfp4", "fp8_scaled"])
@pytest.mark.parametrize("mode", ["dsa_decode_topk", "dsa_decode_index_candidates"])
def test_indexer_decode_benchmark_provider(mode, fmt):
    from tokenspeed_kernel.platform import current_platform

    if not torch.cuda.is_available() or not current_platform().is_blackwell:
        pytest.skip("Requires the Blackwell paged scorer")
    params = dict(
        _K31_CONFIG,
        index_k_format=fmt,
        batch=2,
        q_len_per_req=6,
        sequence_length=4096,
        max_context=4096,
        kvp_size=2,
    )
    request = _request(mode, params)
    prepare = (
        dsa_generator.prepare_dsa_decode_topk
        if mode == "dsa_decode_topk"
        else dsa_generator.prepare_dsa_index_candidates
    )
    case = prepare(request, current_platform())
    assert case.registration.mode == mode
    assert case.registration.solution == "trtllm_cutedsl"
    slots, result = case.invocation.invoke()
    assert slots.shape == (12, 2048)
    if mode == "dsa_decode_index_candidates":
        assert result.dtype == torch.float32
    else:
        assert result.eq(2048).all()
