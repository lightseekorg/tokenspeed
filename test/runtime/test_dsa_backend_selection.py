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

"""One DSA launch name selects the device implementation and its constraints."""

import logging
import os
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.platform import ArchVersion, current_platform
from tokenspeed_kernel.selection import NoKernelFoundError
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=1, suite="runtime-1gpu")

from tokenspeed.runtime.configs.model_config import AttentionArch  # noqa: E402
from tokenspeed.runtime.layers.attention.backends.paged import dsa  # noqa: E402
from tokenspeed.runtime.layers.attention.configs import base as configs  # noqa: E402
from tokenspeed.runtime.layers.attention.configs import dsa as dsa_configs  # noqa: E402
from tokenspeed.runtime.layers.attention.configs.dsa import DSAConfig  # noqa: E402
from tokenspeed.runtime.layers.attention.registry import (  # noqa: E402
    _get_backend_cls,
    validate_attention_backend_name,
)


def _config(monkeypatch, device, backend_name, **overrides):
    # The NPU device spelling is registered only when torch_npu is installed.
    # Exercise the device-dependent config policy on CPU/CUDA CI as well.
    monkeypatch.setattr(
        configs,
        "torch",
        SimpleNamespace(
            device=lambda name: SimpleNamespace(type=name),
            bfloat16=torch.bfloat16,
            int8=torch.int8,
        ),
    )
    packed_width = overrides.pop("packed_width", 576)
    spec = DSAConfig(
        backend_name=backend_name,
        paged_backend_cls=overrides.pop("paged_backend_cls", None),
        num_attention_heads=64,
        num_kv_heads=1,
        attn_tp_size=8,
        head_dim=192,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        scaling=1.0,
        kv_cache_dim=packed_width,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=16,
        index_k_format="bf16",
        indexer_logits_dtype=torch.float32,
    )
    fields = dict(
        device=device,
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        context_len=4096,
        max_bs=4,
        max_resident_requests=4,
        kvp_size=8,
        kvp_rank=0,
        kvp_group=tuple(range(8)),
        components=(spec,),
    )
    fields.update(overrides)
    return configs.AttnConfig(**fields), spec


@pytest.mark.parametrize("name", [None, "dsa"])
def test_dsa_name_resolves_to_the_device_implementation(name):
    if current_platform().is_npu:
        from tokenspeed.runtime.layers.attention.backends.paged.ascend_dsa import (
            AscendDSABackend,
        )

        expected = AscendDSABackend
    else:
        expected = dsa.DSABackend
    validate_attention_backend_name(name, flag="--attention-backend")
    assert _get_backend_cls(name, AttentionArch.DSA) is expected


@pytest.mark.parametrize("device", ["cuda", "npu"])
@pytest.mark.parametrize("name", [None, "dsa"])
def test_dsa_storage_accepts_a_selected_numerical_backend(monkeypatch, device, name):
    class ModelDSABackend(dsa.DSABackend):
        pass

    config, _ = _config(monkeypatch, device, name, paged_backend_cls=ModelDSABackend)
    assert config.kvp_size == 8
    assert _get_backend_cls(name, AttentionArch.DSA, config) is ModelDSABackend


@pytest.mark.parametrize("device", ["cuda", "npu"])
def test_dsa_storage_rejects_unregistered_backend_names(monkeypatch, device):
    with pytest.raises(ValueError, match="kv-parallel-size"):
        _config(monkeypatch, device, "plugin_dsa_numerics")


@pytest.mark.parametrize("name", [None, "dsa"])
@pytest.mark.parametrize("device", ["cuda", "npu"])
def test_dsa_dcp_config_accepts_the_common_name(monkeypatch, device, name):
    config, _ = _config(monkeypatch, device, name)
    assert config.kvp_size == 8


def test_dsa_dcp_still_rejects_cpu(monkeypatch):
    with pytest.raises(ValueError, match="requires CUDA or Ascend NPU"):
        _config(monkeypatch, "cpu", "dsa")


def test_gpu_dsa_dcp_still_rejects_block_drafts(monkeypatch):
    with pytest.raises(ValueError, match="non-causal block drafts"):
        _config(monkeypatch, "cuda", "dsa", is_draft=True, draft_block_decode=True)


def test_ascend_draft_constraint_is_owned_by_the_backend(monkeypatch):
    config, spec = _config(monkeypatch, "npu", "dsa", is_draft=True)

    def initialize_base(self, config, spec, *, kernel_page_size):
        self.is_draft = config.is_draft

    monkeypatch.setattr(dsa.DSABackend, "__init__", initialize_base)
    backend = _get_backend_cls("dsa", AttentionArch.DSA)
    # CUDA CI verifies the NPU guard directly, before native ops initialize.
    if not current_platform().is_npu:
        from tokenspeed.runtime.layers.attention.backends.paged.ascend_dsa import (
            AscendDSABackend,
        )

        backend = AscendDSABackend
    with pytest.raises(ValueError, match="draft attention is disabled"):
        backend(config, spec, kernel_page_size=128)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))


def test_ascend_bf16_kv_keeps_native_row_layout(monkeypatch):
    config, spec = _config(monkeypatch, "npu", "dsa")
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.ordinary import (
        mla_layer_fields,
    )

    fields = mla_layer_fields(config, 128, 0, 0)
    assert fields[0].shape == (128, 1, 576)
    assert fields[0].dtype == "bfloat16"
    assert fields[0].payload_bytes == 128 * 576 * 2
    assert spec.cache_cell_size(config) == (576 + 128) * 2


@pytest.mark.parametrize("device", ["cuda", "npu"])
@pytest.mark.parametrize("width", [576, 672])
def test_int8_cache_is_rejected_before_storage_planning(monkeypatch, device, width):
    with pytest.raises(ValueError, match="INT8 KV cache is not supported"):
        _config(
            monkeypatch, device, "dsa", kv_cache_dtype=torch.int8, packed_width=width
        )


def test_int8_cache_is_rejected_by_server_arguments():
    import argparse

    from tokenspeed.runtime.utils.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    with pytest.raises(SystemExit) as error:
        parser.parse_args(["--model", "x", "--kv-cache-dtype", "int8"])
    assert error.value.code == 2


# A K3.1 DSA leaf as the sparse-leaf log sees it: kvp 1, BF16 KV, 8-token DSpark verify.
_K31_SPARSE_LEAF = dict(
    device="cpu",
    kernel_page_size=64,
    kvp_group=(0,),
    kvp_rank=0,
    qcp_group=(0,),
    num_local_heads=12,
    data_type=torch.bfloat16,
    q_data_type=torch.bfloat16,
    qk_nope_head_dim=128,
    kv_lora_rank=512,
    qk_rope_head_dim=64,
    index_topk=2048,
    index_n_heads=32,
    index_head_dim=128,
    index_k_format="fp8_scaled",
    indexer_logits_dtype=torch.float32,
    slot_order="selection",
    spec_num_tokens=8,
    kernel_solution=None,
    prefill_kernel_plan=None,
    decode_kernel_plan=None,
    kpool_runtime=None,
    kvp_prefill_query_layout=False,
    _dcp_records_core=False,
    _dcp_padded_query=False,
    _dcp_padded_decode_query=False,
    _dcp_decode_records_core=False,
    _row_shard_prefill=False,
    _gfx950_row_shard=False,
)


def _sparse_leaf_backend(monkeypatch, **fields):
    """A DSA leaf holding only what the sparse-leaf log reads (K3.1 geometry),
    with fake selection and registry and a fresh log-once set. Selection
    finds no verify-width decode core."""
    backend = object.__new__(dsa.DSABackend)
    values = dict(_K31_SPARSE_LEAF)
    values.update(fields)
    for name, value in values.items():
        setattr(backend, name, value)
    calls = []

    def select(family, mode, signature, *, traits, solution, features=None):
        assert family == "attention"
        calls.append((mode, signature, traits, solution))
        if mode == "dsa_decode" and traits["q_len"] > 1:
            raise NoKernelFoundError("no verify-width core")
        return SimpleNamespace(name=f"fake_{mode}")

    priorities = {
        "fake_dsa_prefill": 12,
        "fake_dsa_decode": 4,
        "fake_dsa_index_candidates": 9,
        "planned_prefill": 8,
        "planned_decode": 8,
    }
    registry = SimpleNamespace(
        get_by_name=lambda name: (
            SimpleNamespace(priority=priorities[name]) if name in priorities else None
        )
    )
    monkeypatch.setattr(dsa, "select_kernel", select)
    monkeypatch.setattr(dsa, "KernelRegistry", SimpleNamespace(get=lambda: registry))
    monkeypatch.setattr(dsa, "current_platform", lambda: SimpleNamespace(is_npu=False))
    monkeypatch.setattr(dsa, "_LOGGED_SPARSE_LEAVES", set())
    return backend, calls


def _sparse_leaf_records(caplog, level):
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == dsa.__name__ and record.levelno == level
    ]


def test_dsa_logs_sparse_leaves_once(monkeypatch, caplog):
    backend, calls = _sparse_leaf_backend(monkeypatch)
    with caplog.at_level(logging.INFO, logger=dsa.__name__):
        # The router's post-bind hook probes once the leaf is final.
        backend.configure_runtime(
            block_granularity=128, virtual_block_count=1, shard_count=1
        )
    (line,) = _sparse_leaf_records(caplog, logging.INFO)
    assert (
        "dsa_prefill(q_len=1, return_lse=False)=fake_dsa_prefill [SPECIALIZED]" in line
    )
    assert "dsa_decode(q_len=1, return_lse=False)=fake_dsa_decode [PORTABLE]" in line
    assert "dsa_decode(q_len=8, return_lse=False)=none" in line
    assert "dsa_index_candidates" not in line
    (warning,) = _sparse_leaf_records(caplog, logging.WARNING)
    assert "dsa_decode(q_len=8" in warning and "no verify-width core" in warning
    # One probe per facade call the forward makes, with its selection inputs.
    assert [(mode, traits["q_len"]) for mode, _, traits, _ in calls] == [
        ("dsa_prefill", 1),
        ("dsa_decode", 1),
        ("dsa_decode", 8),
    ]
    bf16 = format_signature(q=dense_tensor_format(torch.bfloat16))
    for _, signature, traits, solution in calls:
        assert signature == bf16 and solution is None
        assert traits["return_lse"] is False
        assert traits["topk"] == 2048 and traits["page_size"] == 64
        assert traits["has_kv_cache"] and not traits["has_sparse_kv_cache"]
        assert traits["slot_order"] == "selection"

    # A rebind reconfigures the leaf; its configuration is logged already.
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=dsa.__name__):
        backend.configure_runtime(
            block_granularity=128, virtual_block_count=1, shard_count=1
        )
    assert not _sparse_leaf_records(caplog, logging.INFO)
    assert not _sparse_leaf_records(caplog, logging.WARNING)
    assert len(calls) == 3


@pytest.mark.parametrize("index_k_format", ["fp8_scaled", "bf16"])
def test_dsa_sparse_leaf_log_follows_fp8_kv_and_dcp(
    monkeypatch, caplog, index_k_format
):
    backend, calls = _sparse_leaf_backend(
        monkeypatch,
        data_type=torch.float8_e4m3fn,
        kvp_group=(0, 1, 2, 3),
        spec_num_tokens=1,
        index_k_format=index_k_format,
    )
    with caplog.at_level(logging.INFO, logger=dsa.__name__):
        backend._log_sparse_leaves()
    (line,) = _sparse_leaf_records(caplog, logging.INFO)
    assert "kvp=4" in line
    # Cores take the forward's FP8 query and return the LSE that the DCP combine merges.
    cores = [call for call in calls if call[0] != "dsa_index_candidates"]
    assert [(mode, traits["q_len"]) for mode, _, traits, _ in cores] == [
        ("dsa_prefill", 1),
        ("dsa_decode", 1),
    ]
    fp8 = format_signature(q=dense_tensor_format(torch.float8_e4m3fn))
    for _, signature, traits, _ in cores:
        assert signature == fp8 and traits["return_lse"] is True
    assert "dsa_decode(q_len=1, return_lse=True)=fake_dsa_decode [PORTABLE]" in line
    candidates = [call for call in calls if call[0] == "dsa_index_candidates"]
    if index_k_format == "fp8_scaled":
        ((_, signature, traits, solution),) = candidates
        assert signature == format_signature(
            q=dense_tensor_format(torch.bfloat16),
            weights=dense_tensor_format(torch.bfloat16),
        )
        assert traits == {
            "logits_dtype": torch.float32,
            "index_heads": 32,
            "head_dim": 128,
            "page_size": 64,
            "index_k_format": "fp8_scaled",
            "index_k_layout": "packed",
        }
        assert solution is None
        assert (
            "dsa_index_candidates(general)=fake_dsa_index_candidates [PERFORMANT+1]"
            in line
        )
        assert not _sparse_leaf_records(caplog, logging.WARNING)
    else:
        # The facade refuses a bf16 plane before it selects.
        assert not candidates
        assert "dsa_index_candidates(general)=unresolved" in line
        (warning,) = _sparse_leaf_records(caplog, logging.WARNING)
        assert "index_k_format is 'bf16'" in warning


def _plan(name, validations, error=None):
    """A batch-invariant plan of kernel ``name`` recording its validations."""

    def validate(*args):
        validations.append(args)
        if error is not None:
            raise error

    return SimpleNamespace(kernel=SimpleNamespace(name=name), validate=validate)


def test_dsa_sparse_leaf_log_names_planned_kernels(monkeypatch, caplog):
    validations = []
    backend, calls = _sparse_leaf_backend(
        monkeypatch,
        prefill_kernel_plan=_plan("planned_prefill", validations),
        decode_kernel_plan=_plan("planned_decode", validations),
    )
    with caplog.at_level(logging.INFO, logger=dsa.__name__):
        backend._log_sparse_leaves()
    (line,) = _sparse_leaf_records(caplog, logging.INFO)
    assert (
        "dsa_prefill(q_len=1, return_lse=False)=planned_prefill "
        "[PERFORMANT, planned]" in line
    )
    for q_len in (1, 8):
        assert (
            f"dsa_decode(q_len={q_len}, return_lse=False)=planned_decode "
            "[PERFORMANT, planned]" in line
        )
    # Facades launch a plan's kernel without reselection, after validating each launch.
    assert not calls
    bf16 = format_signature(q=dense_tensor_format(torch.bfloat16))
    assert [(args[1], args[3]["q_len"]) for args in validations] == [
        ("dsa_prefill", 1),
        ("dsa_decode", 1),
        ("dsa_decode", 8),
    ]
    for family, _, signature, traits, features, solution, override in validations:
        assert family == "attention" and signature == bf16
        assert traits["return_lse"] is False and traits["topk"] == 2048
        assert features is None and solution is None and override is None


def test_dsa_sparse_leaf_log_reports_plans_the_forward_rejects(monkeypatch, caplog):
    # Planned for a model-dtype query, but FP8 KV passes FP8: the forward would raise.
    rejected = ValueError("Input contract changed for planned kernel planned")
    backend, calls = _sparse_leaf_backend(
        monkeypatch,
        data_type=torch.float8_e4m3fn,
        prefill_kernel_plan=_plan("planned_prefill", [], rejected),
        decode_kernel_plan=_plan("planned_decode", []),
    )
    with caplog.at_level(logging.INFO, logger=dsa.__name__):
        backend._log_sparse_leaves()
    (line,) = _sparse_leaf_records(caplog, logging.INFO)
    assert "dsa_prefill(q_len=1, return_lse=False)=unresolved" in line
    assert (
        "dsa_decode(q_len=1, return_lse=False)=planned_decode "
        "[PERFORMANT, planned]" in line
    )
    (warning,) = _sparse_leaf_records(caplog, logging.WARNING)
    assert "dsa_prefill" in warning and "ValueError" in warning
    assert "Input contract changed" in warning
    assert not calls


def test_dsa_sparse_leaf_probes_widen_for_a_kpool_tail(monkeypatch, caplog):
    # GLM-5.3-Flash: cores take index_topk + pool_size - 1 slots, the registered 2051.
    backend, calls = _sparse_leaf_backend(
        monkeypatch,
        kpool_runtime=SimpleNamespace(pool_size=4),
        qk_nope_head_dim=256,
        qk_rope_head_dim=0,
    )
    with caplog.at_level(logging.INFO, logger=dsa.__name__):
        backend._log_sparse_leaves()
    assert [(mode, traits["topk"]) for mode, _, traits, _ in calls] == [
        ("dsa_prefill", 2051),
        ("dsa_decode", 2051),
        ("dsa_decode", 2051),
    ]


def test_dsa_sparse_leaf_log_prints_once_per_kvp_group(monkeypatch, caplog):
    backend, calls = _sparse_leaf_backend(
        monkeypatch, kvp_group=(0, 1, 2, 3), kvp_rank=2
    )
    with caplog.at_level(logging.INFO, logger=dsa.__name__):
        backend._log_sparse_leaves()
    # The group's other ranks hold the same configuration; only rank 0 logs.
    assert not _sparse_leaf_records(caplog, logging.INFO)
    assert not _sparse_leaf_records(caplog, logging.WARNING)
    assert not calls
    backend.kvp_rank = 0
    with caplog.at_level(logging.INFO, logger=dsa.__name__):
        backend._log_sparse_leaves()
    (line,) = _sparse_leaf_records(caplog, logging.INFO)
    assert "kvp=4" in line


def test_dsa_sparse_leaf_log_never_fails_startup(monkeypatch, caplog):
    backend, calls = _sparse_leaf_backend(monkeypatch)
    del backend.slot_order
    with caplog.at_level(logging.INFO, logger=dsa.__name__):
        backend._log_sparse_leaves()
    assert not _sparse_leaf_records(caplog, logging.INFO)
    (warning,) = _sparse_leaf_records(caplog, logging.WARNING)
    assert "AttributeError" in warning
    assert not calls

    # The Ascend leaf launches its own operators, so NPU probes nothing.
    backend.slot_order = "selection"
    monkeypatch.setattr(dsa, "current_platform", lambda: SimpleNamespace(is_npu=True))
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=dsa.__name__):
        backend._log_sparse_leaves()
    assert not _sparse_leaf_records(caplog, logging.INFO)
    assert not _sparse_leaf_records(caplog, logging.WARNING)
    assert not calls


class _SelectionProbe(Exception):
    """Raised by the patched facade selection once it recorded its inputs."""


@pytest.mark.parametrize("kvp", [1, 4])
@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_dsa_sparse_leaf_probes_match_the_facade_selections(monkeypatch, kv_dtype, kvp):
    # Record the forward's facade selections; the probes must ask for the same leaves.
    from tokenspeed_kernel.ops.attention import dsa as dsa_ops

    from tokenspeed.runtime.layers.attention.dcp.indexer import (
        build_dcp_index_metadata,
        select_dsa_topk,
    )

    backend, _ = _sparse_leaf_backend(
        monkeypatch, data_type=kv_dtype, kvp_group=tuple(range(kvp))
    )
    for name, value in dict(
        is_draft=False,
        max_context_len=4096,
        num_local_heads=2,
        num_attention_heads=2 * kvp,
        kvp_block_granularity=128,
        kvp_virtual_block_count=17,
        query_shard_metadata=None,
        step_counter=None,
        _dense_backend=SimpleNamespace(
            forward_decode_metadata=SimpleNamespace(
                num_extends=0,
                seq_lens_k=torch.tensor([600], dtype=torch.int32),
                max_seq_len_k=600,
                _dsa_kv_seq_lens=None,
            )
        ),
    ).items():
        setattr(backend, name, value)
    recorded = []

    def select(family, mode, signature, *, traits, solution, **kwargs):
        assert family == "attention"
        recorded.append((mode, signature, traits, solution))
        raise _SelectionProbe

    def gather(q, group):
        return q.new_empty((q.shape[0], q.shape[1] * len(group), q.shape[2]))

    monkeypatch.setattr(dsa_ops, "select_kernel", select)
    monkeypatch.setattr(dsa, "gather_query_heads", gather)
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=2,
        head_dim=576,
        v_head_dim=512,
        scaling=0.1,
        logit_cap=0.0,
    )
    pool = SimpleNamespace(
        quant_method=None,
        get_key_buffer=lambda layer_id: torch.empty(17 * 128, 576, dtype=kv_dtype),
    )

    def selection(rows):
        slots = torch.full((rows, 2048), -1, dtype=torch.int32)
        slots[:, :4] = torch.tensor([128, 256, 384, 512])
        return slots

    with pytest.raises(_SelectionProbe):
        backend.forward_sparse_prefill(
            q=torch.zeros(2, 2, 576, dtype=torch.bfloat16),
            layer=layer,
            token_to_kv_pool=pool,
            kv_seq_lens=torch.tensor([300, 301], dtype=torch.int32),
            topk_slots=selection(2),
            topk_lens=torch.tensor([4, 3], dtype=torch.int32),
            max_seq_len=301,
        )
    for q_len in (1, backend.spec_num_tokens):
        with pytest.raises(_SelectionProbe):
            backend.forward_sparse_decode(
                q=torch.zeros(q_len, 2, 576, dtype=torch.bfloat16),
                layer=layer,
                token_to_kv_pool=pool,
                bs=1,
                topk_indices=selection(q_len),
                topk_lens=None,
            )
    if kvp > 1:
        # Probe the general candidate leaf with the model's input formats.
        rows = backend.spec_num_tokens
        query = torch.zeros(rows, 32, 128, dtype=torch.bfloat16)
        weights = torch.zeros(rows, 32, dtype=torch.bfloat16)
        cache = torch.zeros(17 * 128, 132, dtype=torch.uint8)
        metadata = build_dcp_index_metadata(
            query,
            weights,
            cache,
            torch.tensor([[2, 3, 4, 5]], dtype=torch.int32),
            torch.zeros(rows, dtype=torch.int32),
            torch.full((rows,), 200, dtype=torch.int32),
            query_group_size=None,
            placement=backend.cache_placement(layer),
            page_size=64,
            logits_dtype=torch.float32,
        )
        with pytest.raises(_SelectionProbe):
            select_dsa_topk(
                query,
                weights,
                cache,
                metadata,
                row_owner=False,
                page_size=64,
                topk=2048,
                softmax_scale=0.1,
                initial_tokens=0,
                local_tokens=0,
                max_logits_bytes=None,
            )
    probes = [
        (mode, signature, traits, solution)
        for _, mode, signature, traits, solution, _ in backend._sparse_leaf_probes()
    ]
    assert recorded == probes


def test_dsa_sparse_leaf_log_sees_a_router_factory_solution_pin(monkeypatch, caplog):
    # A leaf factory's solution pin precedes configure_runtime, so the probes honor it.
    from test.runtime.cache_pool_test_utils import make_mha_pool_for_groups

    from tokenspeed.runtime.layers.attention.backends.paged.router import (
        CacheGroupRouter,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec

    built = []

    def leaf_factory(group_id, block_granularity):
        leaf, calls = _sparse_leaf_backend(monkeypatch)
        leaf.set_cache_pool = lambda pool: None
        leaf.kernel_solution = "triton"
        built.append(calls)
        return leaf

    spec = CacheGroupSpec(
        group_id="dsa",
        attn_kind="full_history",
        rows_per_page=64,
        entry_stride_tokens=1,
        replayable=False,
    )
    pool = make_mha_pool_for_groups((spec,), device="cpu")
    router = CacheGroupRouter(
        leaf_factory,
        is_draft=False,
        spec_num_tokens=8,
        device="cpu",
        consumed_group_ids=None,
    )
    router.set_cache_pool(pool)
    (calls,) = built
    assert not calls
    with caplog.at_level(logging.INFO, logger=dsa.__name__):
        router.configure_runtime()
    assert [(mode, solution) for mode, _, _, solution in calls] == [
        ("dsa_prefill", "triton"),
        ("dsa_decode", "triton"),
        ("dsa_decode", "triton"),
    ]
    (line,) = _sparse_leaf_records(caplog, logging.INFO)
    assert "solution=triton" in line


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or not current_platform().is_hopper_plus,
    reason="the K3.1 DSA leaves register on NVIDIA Hopper+ GPUs",
)
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.bfloat16])
def test_dsa_sparse_leaf_log_names_the_real_selection(monkeypatch, caplog, kv_dtype):
    # K3.1 at KVP 8 on the real registry: each probe resolves to select_kernel's pick.
    from tokenspeed_kernel.selection import select_kernel

    backend = object.__new__(dsa.DSABackend)
    values = dict(_K31_SPARSE_LEAF, data_type=kv_dtype, kvp_group=tuple(range(8)))
    for name, value in values.items():
        setattr(backend, name, value)
    monkeypatch.setattr(dsa, "_LOGGED_SPARSE_LEAVES", set())
    with caplog.at_level(logging.INFO, logger=dsa.__name__):
        backend._log_sparse_leaves()
    (line,) = _sparse_leaf_records(caplog, logging.INFO)
    assert not _sparse_leaf_records(caplog, logging.WARNING)
    assert "=none" not in line and "=unresolved" not in line
    probes = backend._sparse_leaf_probes()
    assert [mode for _, mode, *_ in probes] == [
        "dsa_prefill",
        "dsa_decode",
        "dsa_decode",
        "dsa_index_candidates",
    ]
    for label, mode, signature, traits, solution, _ in probes:
        kernel = select_kernel(
            "attention", mode, signature, traits=traits, solution=solution
        )
        assert f"{label}={kernel.name} [" in line


@pytest.mark.parametrize(
    "case",
    [
        "triton",
        "trtllm_core",
        "other_core",
        "planned",
        "no_kvp",
        "bf16_cache",
    ],
)
def test_dcp_records_core_follows_the_ordinary_prefill_selection(monkeypatch, case):
    """The qlayout lever's core stands in for the Triton dsa_prefill only, and
    its padded query for the trtllm-gen one only.

    configure_runtime, once the solution pin has landed, asks the forward's
    own LSE prefill selection (an FP8 query on the FP8 cache); the records op
    selects per prefill size instead. A planned leaf keeps its core and a
    leaf without KVP runs no head-sharded prefill, so neither asks. Nor does a
    BF16 cache, although its selection here is the Triton core: its query
    keeps the ordinary gather, which takes the multicast kernels where they
    reach.
    """
    backend, _ = _sparse_leaf_backend(
        monkeypatch,
        data_type=torch.bfloat16 if case == "bf16_cache" else torch.float8_e4m3fn,
        kvp_group=(0,) if case == "no_kvp" else (0, 1, 2, 3),
        kernel_solution="triton",
        prefill_kernel_plan=_plan("planned_prefill", []) if case == "planned" else None,
    )
    calls = []

    def select(family, mode, signature, *, traits, solution):
        assert family == "attention"
        calls.append((mode, signature, traits, solution))
        if mode == "dsa_prefill" and traits["return_lse"]:
            core = {
                "other_core": "fake_dsa_prefill",
                "trtllm_core": "flashinfer_trtllm_dsa_prefill",
            }.get(case, "triton_dsa_prefill")
            return SimpleNamespace(name=core)
        return SimpleNamespace(name=f"fake_{mode}")

    monkeypatch.setattr(dsa, "select_kernel", select)
    backend.configure_runtime(
        block_granularity=128,
        virtual_block_count=17,
        shard_count=len(backend.kvp_group),
    )
    assert backend._dcp_records_core is (case == "triton")
    assert backend._dcp_padded_query is (case == "trtllm_core")
    assert not [call for call in calls if call[0] == "dsa_prefill_dcp_records"]
    if case in ("planned", "no_kvp", "bf16_cache"):
        return
    # The probe precedes the startup log.
    prefill = calls[0]
    assert prefill[0] == "dsa_prefill"
    _, signature, traits, solution = prefill
    assert signature == format_signature(q=dense_tensor_format(torch.float8_e4m3fn))
    assert traits["return_lse"] is True and traits["topk"] == 2048
    assert solution == "triton"


@pytest.mark.parametrize(
    "case",
    [
        "gfx950",
        "verify_other_core",
        "planned",
        "bf16_cache",
    ],
)
def test_dcp_decode_records_core_follows_every_decode_selection(monkeypatch, case):
    """The decode records core stands in for gfx950's dense decode core only,
    and only where both decode selections pick it: one row per request and
    the verify rows. A planned decode keeps its core and a BF16 cache's query
    keeps the ordinary gather.
    """
    backend, _ = _sparse_leaf_backend(
        monkeypatch,
        data_type=torch.bfloat16 if case == "bf16_cache" else torch.float8_e4m3fn,
        kvp_group=(0, 1, 2, 3),
        decode_kernel_plan=_plan("planned_decode", []) if case == "planned" else None,
    )

    def select(family, mode, signature, *, traits, solution):
        assert family == "attention"
        if mode == "dsa_decode":
            other = case == "verify_other_core" and traits["q_len"] > 1
            return SimpleNamespace(
                name="triton_dsa_decode" if other else "gluon_dsa_decode_gfx950"
            )
        return SimpleNamespace(name=f"fake_{mode}")

    monkeypatch.setattr(dsa, "select_kernel", select)
    backend.configure_runtime(
        block_granularity=128,
        virtual_block_count=17,
        shard_count=len(backend.kvp_group),
    )
    assert backend._dcp_decode_records_core is (case == "gfx950")


@pytest.mark.parametrize(
    "case", ["trtllm", "verify_other_core", "planned", "bf16_cache", "no_kvp"]
)
def test_dcp_padded_decode_query_follows_every_decode_selection(monkeypatch, case):
    """A KVP decode lands its gathered heads in the trtllm-gen core's padded
    query only where both decode selections pick that core: one row per
    request and the verify rows. A planned decode keeps its core, a BF16
    cache's query keeps the ordinary gather, and a leaf without KVP gathers
    nothing.
    """
    backend, _ = _sparse_leaf_backend(
        monkeypatch,
        data_type=torch.bfloat16 if case == "bf16_cache" else torch.float8_e4m3fn,
        kvp_group=(0,) if case == "no_kvp" else (0, 1, 2, 3),
        decode_kernel_plan=_plan("planned_decode", []) if case == "planned" else None,
    )

    def select(family, mode, signature, *, traits, solution):
        assert family == "attention"
        if mode == "dsa_decode":
            other = case == "verify_other_core" and traits["q_len"] > 1
            return SimpleNamespace(
                name="triton_dsa_decode" if other else "flashinfer_trtllm_dsa_decode"
            )
        return SimpleNamespace(name=f"fake_{mode}")

    monkeypatch.setattr(dsa, "select_kernel", select)
    backend.configure_runtime(
        block_granularity=128,
        virtual_block_count=17,
        shard_count=len(backend.kvp_group),
    )
    assert backend._dcp_padded_decode_query is (case == "trtllm")
    assert not backend._dcp_padded_query
    with pytest.raises(ValueError, match="sparse mode"):
        backend._probe_dcp_padded_query("dsa_verify")


@pytest.mark.parametrize("kvp", [1, 8])
def test_trtllm_sparse_buffers_are_reserved_before_any_forward(monkeypatch, kvp):
    """configure_runtime reserves the trtllm-gen cores' persistent buffers for
    each sparse call that selects one, at the heads that call carries (the
    KVP group's 96 gathered heads, as every head, or one rank's 12) and with
    its LSE; the call that selects another core, and a CPU leaf, reserve
    nothing."""
    backend, _ = _sparse_leaf_backend(
        monkeypatch,
        device="cuda",
        data_type=torch.float8_e4m3fn,
        kvp_group=tuple(range(kvp)),
        num_local_heads=12,
        num_attention_heads=96,
    )

    def select(family, mode, signature, *, traits, solution):
        if mode == "dsa_decode" and traits["q_len"] > 1:
            return SimpleNamespace(name="triton_dsa_decode")
        return SimpleNamespace(name=f"flashinfer_trtllm_{mode}")

    reserved = []
    monkeypatch.setattr(dsa, "select_kernel", select)
    monkeypatch.setattr(
        dsa,
        "reserve_flashinfer_trtllm_dsa_buffers",
        lambda device, *, num_heads, return_lse: reserved.append(
            (device, num_heads, return_lse)
        ),
    )
    backend.configure_runtime(
        block_granularity=128, virtual_block_count=17, shard_count=kvp
    )
    heads = 96 if kvp > 1 else 12
    # dsa_prefill and the one-row dsa_decode; the verify-width decode runs Triton.
    assert reserved == [("cuda", heads, kvp > 1)] * 2

    reserved.clear()
    backend.device = "cpu"
    backend.configure_runtime(
        block_granularity=128, virtual_block_count=17, shard_count=kvp
    )
    assert not reserved


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.cuda is None
    or not current_platform().is_hopper_plus,
    reason="the K3.1 DSA leaves register on NVIDIA Hopper+ GPUs",
)
@pytest.mark.parametrize("solution", [None, "triton", "flashmla"])
@pytest.mark.parametrize("kvp", [1, 8])
def test_dcp_records_core_on_the_real_k31_selection(monkeypatch, solution, kvp):
    # Blackwell prefers Prims-TS; explicit solution pins keep their own core.
    backend = object.__new__(dsa.DSABackend)
    values = dict(
        _K31_SPARSE_LEAF,
        data_type=torch.float8_e4m3fn,
        kvp_group=tuple(range(kvp)),
        kernel_solution=solution,
    )
    for name, value in values.items():
        setattr(backend, name, value)
    monkeypatch.setattr(dsa, "_LOGGED_SPARSE_LEAVES", set())
    backend.configure_runtime(
        block_granularity=128, virtual_block_count=17, shard_count=kvp
    )
    trtllm_outranks = current_platform().is_blackwell
    assert backend._dcp_records_core is (
        kvp > 1 and (solution == "triton" or (solution is None and not trtllm_outranks))
    )
    prims = current_platform().is_nvidia and (10, 0) <= tuple(
        torch.cuda.get_device_capability()
    ) <= (10, 3)
    assert backend._dcp_padded_query is (
        kvp > 1 and solution is None and trtllm_outranks and not prims
    )
    # SM107's KVP decodes of 96+ heads take the batch-invariant core.
    batch_invariant = tuple(torch.cuda.get_device_capability()) == (10, 7)
    assert backend._dcp_padded_decode_query is (
        kvp > 1
        and solution is None
        and trtllm_outranks
        and not prims
        and not batch_invariant
    )
    if solution is None and batch_invariant and kvp > 1:
        for _, mode, signature, traits, pin, _ in backend._sparse_leaf_probes():
            if mode == "dsa_decode":
                core = dsa.select_kernel(
                    "attention", mode, signature, traits=traits, solution=pin
                )
                assert core.name == "flashinfer_batch_invariant_dsa_decode"
    if solution is None and prims:
        for _, mode, signature, traits, pin, _ in backend._sparse_leaf_probes():
            if mode in ("dsa_prefill", "dsa_decode"):
                core = dsa.select_kernel(
                    "attention", mode, signature, traits=traits, solution=pin
                )
                assert core.name == f"flashinfer_prims_{mode}"


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not current_platform().is_amd
    or current_platform().arch_version != ArchVersion(9, 5),
    reason="the gfx950 DSA decode core registers on AMD gfx950 GPUs",
)
@pytest.mark.parametrize("solution", [None, "triton"])
def test_dcp_decode_records_core_on_the_real_k31_selection(monkeypatch, solution):
    # K3.1's FP8 cache at KVP8 with its 4 verify rows (the 3.1 drafter's three
    # tokens) against the real registry: gfx950's dense core decodes both
    # widths, so the records core stands in unless another solution is pinned.
    backend = object.__new__(dsa.DSABackend)
    values = dict(
        _K31_SPARSE_LEAF,
        data_type=torch.float8_e4m3fn,
        kvp_group=tuple(range(8)),
        kernel_solution=solution,
        spec_num_tokens=4,
    )
    for name, value in values.items():
        setattr(backend, name, value)
    monkeypatch.setattr(dsa, "_LOGGED_SPARSE_LEAVES", set())
    backend.configure_runtime(
        block_granularity=128, virtual_block_count=17, shard_count=8
    )
    assert backend._dcp_decode_records_core is (solution != "triton")


def _row_shard_leaf(monkeypatch, platform, *, core_shards_rows=False, **settings):
    config, spec = _config(
        monkeypatch,
        "cpu",
        "dsa",
        kvp_size=1,
        kvp_group=(0,),
        attn_tp_group=tuple(range(8)),
    )
    # A KVP config names a GPU; the leaf's tensors stay on the CPU.
    monkeypatch.setattr(configs.torch, "device", lambda _: SimpleNamespace(type="cuda"))
    spec = replace(
        spec,
        num_attention_heads=settings.pop("heads", 64),
        attn_tp_size=settings.pop("tp", 8),
    )
    config = replace(config, components=(spec,), **settings)
    monkeypatch.setattr(dsa, "current_platform", lambda: platform)
    monkeypatch.setattr(dsa_configs, "current_platform", lambda: platform)
    # The registry holds the host's cores, not those of ``platform``.
    monkeypatch.setattr(
        dsa_configs, "_dsa_prefill_core_shards_rows", lambda _: core_shards_rows
    )
    monkeypatch.setattr(
        dsa.DSABackend,
        "_make_dense_leaf",
        staticmethod(
            lambda config, spec, platform, page: dsa.MLAAttnBackend(
                config, replace(spec, backend_name=None), kernel_page_size=page
            )
        ),
    )
    monkeypatch.setattr(dsa, "select_dsa_prefill_topk_for_rows", lambda **kwargs: None)
    monkeypatch.setitem(dsa.global_server_args_dict, "dsa_slot_order", "selection")
    connected = []
    monkeypatch.setattr(
        dsa, "connect_row_exchange", lambda group, device: connected.append(group)
    )
    leaf = dsa.DSABackend(config, spec, kernel_page_size=64)
    return leaf, connected


@pytest.mark.parametrize("vendor", ["amd", "nvidia"])
@pytest.mark.parametrize(
    "settings,amd,nvidia",
    [
        ({}, True, True),
        ({"heads": 96}, True, True),
        ({"heads": 128}, False, True),
        ({"heads": 136}, False, False),
        ({"heads": 64, "tp": 4, "attn_tp_group": tuple(range(4))}, False, True),
        ({"tp": 1, "attn_tp_group": (0,)}, False, False),
        ({"attn_tp_group": (0, 1)}, False, False),
        ({"kvp_group": (0, 1)}, False, False),
        ({"kvp_size": 8, "kvp_group": tuple(range(8))}, True, False),
        ({"kvp_size": 8, "kvp_group": tuple(range(8)), "is_draft": True}, False, False),
        ({"qcp_group": (0, 1)}, False, False),
        ({"dtype": torch.float16}, False, True),
        ({"kv_cache_dtype": torch.float8_e4m3fn}, False, True),
        ({"numerics": "rl-bitwise"}, False, False),
        ({"solution": "triton"}, False, True),
        ({"solution": "missing"}, False, True),
        ({"arch": ArchVersion(12, 5)}, False, True),
    ],
)
def test_row_shard_prefill_admission(monkeypatch, vendor, settings, amd, nvidia):
    settings = settings.copy()
    arch = settings.pop("arch", ArchVersion(9, 5))
    platform = replace(current_platform(), vendor=vendor, arch_version=arch)
    monkeypatch.setitem(
        dsa.global_server_args_dict, "numerics", settings.pop("numerics", "auto")
    )
    solution = settings.pop("solution", None)
    plan = _plan("planned", [])
    plan.spec = SimpleNamespace(name="planned", features=frozenset())
    monkeypatch.setattr(dsa.KernelPlan, "select", lambda *args, **kwargs: plan)

    def select(family, mode, signature, *, traits, solution):
        if solution == "missing":
            raise NoKernelFoundError("missing solution")
        name = "triton" if solution == "triton" else "gluon"
        target = "gfx950" if arch == ArchVersion(9, 5) else "gfx1250"
        return SimpleNamespace(name=f"{name}_{mode}_{target}")

    monkeypatch.setattr(dsa, "select_kernel", select)
    leaf, connected = _row_shard_leaf(monkeypatch, platform, **settings)
    assert connected == ([leaf.attn_tp_group] if platform.is_nvidia and nvidia else [])
    leaf.kernel_solution = solution
    for _ in range(2):
        leaf.configure_runtime(
            block_granularity=128,
            virtual_block_count=17,
            shard_count=len(leaf.kvp_group),
        )
    expected = nvidia if platform.is_nvidia else amd
    assert leaf._row_shard_prefill is expected
    assert connected == ([leaf.attn_tp_group] if expected else [])


@pytest.mark.parametrize(
    "core,expected",
    [("gluon_dsa_prefill_gfx950", True), ("flashinfer_trtllm_dsa_prefill", False)],
)
def test_kvp_row_shard_prefill_follows_the_registry(monkeypatch, core, expected):
    # A selective prefill gathers its KVP history on every vendor. The selected
    # core, not the vendor, decides whether its rows are split.
    platform = replace(current_platform(), vendor="nvidia")
    monkeypatch.setitem(dsa.global_server_args_dict, "numerics", "auto")
    monkeypatch.setitem(dsa.global_server_args_dict, "enable_prefill_throwaway", True)
    monkeypatch.setattr(
        dsa, "select_kernel", lambda *a, **kw: SimpleNamespace(name=core)
    )
    leaf, connected = _row_shard_leaf(
        monkeypatch, platform, kvp_size=8, kvp_group=tuple(range(8))
    )
    assert not leaf._row_shard_prefill and not connected
    leaf.configure_runtime(block_granularity=128, virtual_block_count=17, shard_count=8)
    assert leaf._row_shard_prefill is expected
    assert connected == ([leaf.attn_tp_group] if expected else [])


@pytest.mark.parametrize("is_draft", [False, True])
def test_kvp_history_rows_split_over_the_owners(monkeypatch, is_draft):
    # A core that declares ``row_shard`` splits the gathered rows over the KVP
    # group. The leaf then has no row shard over attention TP.
    platform = replace(current_platform(), vendor="nvidia")
    monkeypatch.setitem(dsa.global_server_args_dict, "numerics", "auto")
    monkeypatch.setitem(dsa.global_server_args_dict, "enable_prefill_throwaway", False)
    monkeypatch.setattr(
        dsa,
        "select_kernel",
        lambda *a, **kw: SimpleNamespace(name="flashinfer_trtllm_dsa_prefill"),
    )
    owners = tuple(range(8, 16))
    leaf, connected = _row_shard_leaf(
        monkeypatch,
        platform,
        core_shards_rows=True,
        kvp_size=8,
        kvp_group=owners,
        is_draft=is_draft,
    )
    leaf.configure_runtime(block_granularity=128, virtual_block_count=17, shard_count=8)
    assert leaf._history_prefill is leaf._history_rows_sharded is (not is_draft)
    assert not leaf._row_shard_prefill
    assert connected == ([] if is_draft else [owners])


@pytest.mark.parametrize(
    "vendor,heads,minimum,core_heads",
    [("amd", 64, 3072, 64), ("amd", 96, 4096, 96), ("nvidia", 96, 4096, 128)],
)
def test_row_shard_prefill_cutoff_and_heads(
    monkeypatch, vendor, heads, minimum, core_heads
):
    from tokenspeed.runtime.layers.paged_attention import PagedAttention

    platform = replace(
        current_platform(), vendor=vendor, arch_version=ArchVersion(9, 5)
    )
    monkeypatch.setitem(dsa.global_server_args_dict, "numerics", "auto")
    leaf, _ = _row_shard_leaf(monkeypatch, platform, heads=heads, attn_tp_rank=3)
    monkeypatch.setattr(
        dsa,
        "select_kernel",
        lambda *a, **kw: SimpleNamespace(name="gluon_dsa_prefill_gfx950"),
    )
    leaf.configure_runtime(block_granularity=128, virtual_block_count=17, shard_count=1)
    local = heads // 8
    layer = PagedAttention(
        local, 576, 0.125, 1, 0, v_head_dim=512, rotary_emb=None, qk_norm=None
    )
    cache = torch.empty(64, 576, dtype=torch.bfloat16)
    pool = SimpleNamespace(get_key_buffer=lambda _: cache)
    lens = torch.arange(minimum + 1, dtype=torch.int32)
    slots = lens[:, None].expand(-1, 2048)

    def exchange(q, group, rank, counts, padded_heads):
        return q.new_empty((counts[rank], padded_heads, 576), device="meta")

    monkeypatch.setattr(dsa, "exchange_query_rows_padded", exchange)

    def core(*, q, topk_slots, topk_lens, kv_seq_lens, **kwargs):
        assert torch.equal(topk_lens, topk_slots[:, 0])
        assert torch.equal(kv_seq_lens, topk_lens + 1)
        raise _SelectionProbe(q.shape[:2], int(topk_lens[0]))

    monkeypatch.setattr(dsa, "dsa_prefill", core)

    def run(rows, q_heads, dtype, **overrides):
        inputs = dict(
            topk_slots=slots[:rows], topk_lens=lens[:rows], kv_seq_lens=lens[:rows] + 1
        )
        leaf.forward_sparse_prefill(
            q=torch.empty(1, q_heads, 576, dtype=dtype).expand(rows, -1, -1),
            layer=layer,
            token_to_kv_pool=pool,
            max_seq_len=minimum + 1,
            **(inputs | overrides),
        )

    for rows in (minimum - 1, minimum, minimum + 1):
        with pytest.raises(_SelectionProbe) as exc:
            run(rows, local, torch.bfloat16)
        expected = (
            ((rows, local), 0)
            if rows < minimum
            else ((minimum // 8, core_heads), 3 * (minimum // 8) + rows - minimum)
        )
        assert exc.value.args == expected
    with pytest.raises(_SelectionProbe) as exc:
        run(minimum, heads, torch.bfloat16)
    assert exc.value.args == ((minimum, heads), 0)
    if platform.is_amd:
        with pytest.raises(_SelectionProbe) as exc:
            run(minimum, local, torch.float16)
        assert exc.value.args == ((minimum, local), 0)
        with pytest.raises(RuntimeError, match="one length per row"):
            run(minimum, local, torch.bfloat16, topk_lens=lens[:minimum, None])
    else:
        rows = dsa._ROW_SHARD_MIN_ROWS
        source = (0, slots[:1].expand(rows, -1), lens[:1].expand(rows), 64)
        assert (
            leaf.forward_row_shard_prefill_pair(
                q=cache[:local].expand(rows, -1, -1),
                token_to_kv_pool=pool,
                history=source,
                window=source,
                softmax_scale=layer.scaling,
                slot_order="selection",
            )
            is None
        )
    for key in ("topk_slots", "topk_lens", "kv_seq_lens"):
        with pytest.raises(RuntimeError, match="mismatch"):
            run(minimum, local, torch.bfloat16, **{key: lens})


def test_gfx950_gathered_history_splits_long_groups_only(monkeypatch):
    """Under KVP the row shard runs over gathered pages, never over the pool,
    and does not limit the gathered history."""
    platform = replace(current_platform(), vendor="amd", arch_version=ArchVersion(9, 5))
    monkeypatch.setitem(dsa.global_server_args_dict, "numerics", "auto")
    monkeypatch.setattr(
        dsa,
        "select_kernel",
        lambda *a, **kw: SimpleNamespace(name="gluon_dsa_prefill_gfx950"),
    )
    group = tuple(range(8))
    leaf, _ = _row_shard_leaf(monkeypatch, platform, kvp_size=8, kvp_group=group)
    leaf.configure_runtime(block_granularity=128, virtual_block_count=17, shard_count=8)
    assert leaf._history_prefill and not leaf._history_rows_sharded
    layer = SimpleNamespace(head_dim=576, logit_cap=0, scaling=0.125)
    kv = torch.empty(64, 512, dtype=torch.bfloat16)
    sharded = []
    monkeypatch.setattr(
        leaf,
        "_forward_row_shard_sparse_prefill",
        lambda **kw: sharded.append(kw["q_view"].shape[0]) or kw["kv_cache"],
    )
    monkeypatch.setattr(dsa, "dsa_prefill", lambda **kw: "local")
    monkeypatch.setattr(dsa, "_with_local_partial", lambda state, partial: state)
    minimum = dsa._GFX950_ROW_SHARD_MIN_ROWS

    def run(rows, partial=None):
        slots = torch.zeros(1, 2048, dtype=torch.int32).expand(rows, -1)
        q = torch.empty(1, 8, 576, dtype=torch.bfloat16).expand(rows, -1, -1)
        return leaf._prefill_rows(layer, q, kv, slots, slots[:, 0], None, 64, partial)

    assert run(minimum) is kv and sharded == [minimum]
    assert run(minimum - 1) == run(minimum, (kv, kv)) == "local"
    assert sharded == [minimum]

    leaf.history_prefill = SimpleNamespace(groups=())
    monkeypatch.setattr(leaf, "_attend_history_pages", lambda groups, **kw: kv)
    slots = torch.zeros(minimum, 2048, dtype=torch.int32)
    leaf.forward_sparse_prefill(
        q=torch.empty(minimum, 8, 576, dtype=torch.bfloat16),
        layer=SimpleNamespace(**vars(layer), layer_id=0, v_head_dim=512),
        token_to_kv_pool=SimpleNamespace(get_key_buffer=lambda _: kv),
        kv_seq_lens=None,
        topk_slots=slots,
        topk_lens=slots[:, 0],
        max_seq_len=64,
    )
    assert sharded == [minimum]


@pytest.mark.parametrize("kvp", [False, True])
def test_gfx950_prefill_pair_matches_local_heads(monkeypatch, kvp):
    import math
    from functools import partial

    from tokenspeed_kernel.numerics.torch.attention.dsa import (
        torch_dsa_sparse_attention,
    )
    from tokenspeed_kernel.numerics.torch.attention.mha import (
        torch_merge_attention_states,
    )

    from tokenspeed.runtime.layers.attention import prefill_head_exchange as exchange

    rows, world, heads = 9, 8, 2
    monkeypatch.setattr(dsa, "_GFX950_ROW_SHARD_MIN_ROWS", rows)
    monkeypatch.setitem(dsa.global_server_args_dict, "numerics", "auto")
    platform = replace(current_platform(), vendor="amd", arch_version=ArchVersion(9, 5))
    gen = torch.Generator().manual_seed(19)

    def data(*shape):
        return torch.randint(-2, 3, shape, generator=gen).bfloat16()

    cache = [data(256, 576), data(256, 576)]
    pool = SimpleNamespace(get_key_buffer=cache.__getitem__)
    query = data(rows + 1, world * heads, 576)
    query[-1].fill_(99)
    scale = 1 / 32

    def source(layer_id, width, counts):
        lens = torch.tensor(counts, dtype=torch.int32)
        logical = (torch.arange(width) + 17 * torch.arange(rows)[:, None]) % 256
        pages = torch.tensor([3, 1, 0, 2])
        slots = (pages[logical // 64] * 64 + logical % 64).int()
        slots[torch.arange(width) >= lens[:, None]] = -1
        return layer_id, slots, lens, 64

    history = source(0, 1024, [0, 1, 33, 4, 65, 3, 7, 9, 23])
    window = source(1, 512, [128, 5, 3, 1, 32, 100, 81, 4, 8])
    original = [t.clone() for source_ in (history, window) for t in source_[1:3]]

    def reference(q, kv, slots, lens):
        value = torch_dsa_sparse_attention(
            q, kv[:, :512], kv[:, 512:], slots, lens, scale
        )
        # The Torch reference returns only values. Compute natural-log LSE on live slots.
        lse = torch.stack(
            [
                (row.float() @ kv[ids[ids >= 0].long()].float().T * scale).logsumexp(-1)
                for row, ids in zip(q, slots)
            ]
        )
        return value, lse

    merge = partial(torch_merge_attention_states, lse_scale_log2=math.log2(math.e))
    monkeypatch.setattr(dsa, "attn_merge_state", merge)

    def core(*, q, kv_cache, topk_slots, topk_lens, **kw):
        assert kw["return_lse"] and kw["slot_order"] == "selection"
        assert kw["softmax_scale"] == scale and kw["page_size"] == 64
        assert kw["max_seqlen_k"] == topk_slots.shape[1]
        assert q.shape[1] == world * heads
        return reference(q, kv_cache, topk_slots, topk_lens)

    monkeypatch.setattr(dsa, "dsa_prefill", core)

    def select(family, mode, signature, *, traits, solution):
        if traits["return_lse"]:
            assert solution is None
            if traits["page_size"] != 64 or traits["topk"] not in (512, 1024):
                return SimpleNamespace(name="triton_dsa_prefill")
        return SimpleNamespace(name="gluon_dsa_prefill_gfx950")

    monkeypatch.setattr(dsa, "select_kernel", select)
    blocks = query[:-1].chunk(world, 1)
    counts = [2, 1, 1, 1, 1, 1, 1, 1]
    sent, received, results = [], [], []
    queries = []
    for rank, block in enumerate(blocks):
        leaf, _ = _row_shard_leaf(
            monkeypatch,
            platform,
            heads=world * heads,
            attn_tp_rank=rank,
            **(dict(kvp_size=world, kvp_group=tuple(range(world))) if kvp else {}),
        )
        leaf.kernel_solution = "gluon"
        leaf.configure_runtime(
            block_granularity=128,
            virtual_block_count=2,
            shard_count=len(leaf.kvp_group),
        )
        gathers = []
        if kvp:
            plane = torch.full((64, 576), 99, dtype=torch.bfloat16)
            pool = SimpleNamespace(get_key_buffer=[plane, cache[1]].__getitem__)
            leaf._history_workspace = SimpleNamespace(kv=None)

            def gather(kv, row_bytes, fetch_pages, workspace):
                assert kv is plane and row_bytes == 1152
                gathers.append(fetch_pages)
                return cache[0]

            monkeypatch.setattr(leaf, "_gather_history_pages", gather)

        def transfer(output, value, group, *, input_split_sizes, output_split_sizes):
            assert group == tuple(range(world))
            if value.dtype == torch.uint8:
                queries.append(rank)
                assert input_split_sizes == counts
                assert output_split_sizes == [counts[rank]] * world
                assert torch.equal(value.view(torch.bfloat16).view_as(block), block)
                peers = torch.cat([b.split(counts)[rank] for b in blocks])
                output.copy_(peers.view(torch.uint8).flatten(1))
            else:
                assert input_split_sizes == [counts[rank]] * world
                assert output_split_sizes == counts
                sent.append(value.chunk(world))
                received.append(output)

        monkeypatch.setattr(exchange, "all_to_all_single", transfer)
        inputs = dict(
            q=block,
            token_to_kv_pool=pool,
            history=history,
            window=window,
            softmax_scale=scale,
            slot_order="selection",
        )
        if kvp:
            for plan in (None, SimpleNamespace(groups=("a", "b"))):
                leaf.history_prefill = plan
                assert leaf.forward_row_shard_prefill_pair(**inputs) is None
            leaf.history_prefill = SimpleNamespace(
                groups=(SimpleNamespace(fetch_pages="all"),)
            )
        if rank == 0 and not kvp:
            for change in (
                dict(q=block[:-1]),
                dict(q=query[:-1]),
                dict(q=block.float()),
                dict(window=(*window[:3], 32)),
                dict(history=(0, history[1][:, :513], history[2], 64)),
            ):
                assert leaf.forward_row_shard_prefill_pair(**(inputs | change)) is None
            cache[1] = cache[1].float()
            assert leaf.forward_row_shard_prefill_pair(**inputs) is None
            cache[1] = cache[1].bfloat16()
            with pytest.raises(RuntimeError, match="metadata mismatch"):
                leaf.forward_row_shard_prefill_pair(
                    **(inputs | dict(window=(1, window[1], window[2][:-1], 64)))
                )
        result = leaf.forward_row_shard_prefill_pair(**inputs)
        assert result.shape == (rows, heads, 512)
        assert gathers == (["all"] if kvp else [])
        results.append(result)

    # Complete the inverse all-to-all after all eight owners produced their rows.
    assert queries == list(range(world)) and len(sent) == world
    for rank, block in enumerate(blocks):
        received[rank].copy_(torch.cat([owner[rank] for owner in sent]))
        expected, _ = merge(
            *reference(block, cache[0], *history[1:3]),
            *reference(block, cache[1], *window[1:3]),
        )
        assert torch.equal(results[rank], expected)
    for before, after in zip(original, (*history[1:3], *window[1:3])):
        assert torch.equal(before, after)
