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

"""Real DSA initialization and execution with a public reference provider."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed_kernel.ops.attention.dsa import dsa_decode, dsa_prefill
from tokenspeed_kernel.registry import KernelRegistry, KernelSpec
from tokenspeed_kernel.selection import NoKernelFoundError
from tokenspeed_kernel.signature import format_signatures

from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend
from tokenspeed.runtime.layers.attention.backends.paged.mla import MLADecodeMetadata
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.dsa import DSAConfig
from tokenspeed.runtime.utils.env import global_server_args_dict


@pytest.fixture
def registry(monkeypatch):
    registry = KernelRegistry()
    monkeypatch.setattr(KernelRegistry, "_instance", registry)
    monkeypatch.setitem(global_server_args_dict, "numerics", "rl-bitwise")
    monkeypatch.setitem(global_server_args_dict, "dsa_slot_order", "selection")
    return registry


def _register(registry, invariant, *, graph, indexer_graph=True):
    def reference(*, q, kv_cache, topk_slots, topk_lens, softmax_scale, **kwargs):
        result = []
        flat = kv_cache.reshape(-1, q.shape[-1]).float()
        for row in range(len(q)):
            keys = flat[topk_slots[row, : int(topk_lens[row])].long()]
            scores = (q[row].float()[:, None, :] * keys[None, :, :]).sum(-1)
            probability = torch.softmax(scores * softmax_scale, dim=-1)
            result.append(
                (probability[:, :, None] * keys[None, :, :512]).sum(1).to(q.dtype)
            )
        return torch.stack(result)

    for mode in ("dsa_prefill", "dsa_decode"):
        registry.register(
            KernelSpec(
                name=f"public_{mode}",
                family="attention",
                mode=mode,
                solution="public_reference",
                format_signatures=format_signatures("q", "dense", {torch.bfloat16}),
                features=(frozenset({"batch_invariant"}) if invariant else frozenset())
                | (frozenset({"cuda_graph"}) if graph else frozenset()),
                traits={
                    "slot_order": frozenset({"selection"}),
                    "q_len": frozenset({1, 2}),
                },
            ),
            reference,
        )

    registry.register(
        KernelSpec(
            name="public_topk",
            family="attention",
            mode="dsa_decode_topk",
            solution="public_reference",
            format_signatures=format_signatures(
                ("q", "weights"), "dense", {torch.bfloat16}
            ),
            features=frozenset({"batch_invariant"})
            | (frozenset({"cuda_graph"}) if indexer_graph else frozenset()),
            traits={
                "slot_order": frozenset({"selection"}),
                "q_len": frozenset({1, 2}),
                "index_k_layout": frozenset({"packed"}),
                "logits_dtype": frozenset({torch.float32}),
            },
        ),
        lambda *, seq_lens, **kwargs: (seq_lens, seq_lens),
    )

    # The AMD dense delegate (MLAAttnBackend) plans its own batch-invariant
    # leaves at construction; these only satisfy planning and never run.
    def dense_unused(**kwargs):
        raise AssertionError("the sparse path must not call dense MLA")

    for mode in ("mla_extend_with_kvcache", "mla_decode_with_kvcache"):
        registry.register(
            KernelSpec(
                name=f"public_{mode}",
                family="attention",
                mode=mode,
                solution="public_reference",
                format_signatures=format_signatures(
                    ("q", "kv_cache"), "dense", {torch.bfloat16}
                ),
                features=frozenset({"batch_invariant"}),
            ),
            dense_unused,
        )


def _backend(index_k_format="bf16", backend_cls=DSABackend, *, index_kpool=None):
    spec = DSAConfig(
        backend_name="dsa",
        num_attention_heads=4,
        num_kv_heads=1,
        head_dim=576,
        attn_tp_size=1,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        kv_cache_dim=576,
        scaling=192**-0.5,
        index_topk=4,
        index_kpool=index_kpool,
        index_head_dim=128,
        index_n_heads=16,
        index_k_format=index_k_format,
        indexer_logits_dtype=torch.float32,
    )
    config = AttnConfig(
        device="cuda",
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        context_len=128,
        max_bs=2,
        max_resident_requests=2,
        components=(spec,),
        speculative_num_draft_tokens=2,
    )
    return backend_cls(config, spec, kernel_page_size=64)


@pytest.fixture
def decode_metadata():
    return MLADecodeMetadata(
        num_extends=0,
        page_table=torch.zeros((1, 1), dtype=torch.int32),
        seq_lens=torch.tensor([8], dtype=torch.int32),
    )


def test_dots3_keeps_page_planar_topk_with_batch_invariant_attention(
    registry, decode_metadata
):
    from tokenspeed.runtime.layers.attention.backends.dots3_note import (
        Dots3NoteDSABackend,
    )

    _register(registry, True, graph=False)
    # Only the attention cores require batch invariance on this path.
    registry.register(
        KernelSpec(
            name="page_planar_topk",
            family="attention",
            mode="dsa_decode_topk",
            solution="public_reference",
            format_signatures=format_signatures(
                ("q", "weights"), "dense", {torch.bfloat16}
            ),
            traits={
                "index_k_layout": frozenset({"page_planar"}),
                "logits_dtype": frozenset({torch.float32}),
            },
        ),
        lambda **kwargs: pytest.fail("planning must not run the scorer"),
    )
    backend = _backend(index_k_format="fp8_scaled", backend_cls=Dots3NoteDSABackend)
    backend._refresh_indexer_plan(decode_metadata, decode_metadata.seq_lens[:, None])
    plan = decode_metadata._dsa_plan
    assert plan.kernel.name == "page_planar_topk"
    assert plan.schedule is None


@pytest.mark.parametrize("fmt", ["bf16", "fp8_scaled"])
def test_replicated_decode_pins_the_indexer_at_initialization(
    registry, decode_metadata, fmt
):
    _register(registry, True, graph=False)
    backend = _backend(index_k_format=fmt)
    registry._unregister("public_topk")
    for batch, width in ((1, 2), (2, 1)):
        rows = torch.full((batch, width), 8, dtype=torch.int32)
        backend._refresh_indexer_plan(decode_metadata, rows)
        plan = decode_metadata._dsa_plan
        assert plan.kernel.name == "public_topk"
        assert plan.shape == (batch, width)
        assert plan.schedule is None


def test_sparse_plans_keep_their_provider_across_batches_and_registry_changes(registry):
    _register(registry, True, graph=False)
    backend = _backend()
    for mode in ("dsa_prefill", "dsa_decode"):
        registry._unregister(f"public_{mode}")
    q = torch.randn(2, 4, 576, device="cuda", dtype=torch.bfloat16) * 0.1
    cache = torch.randn(64, 576, device="cuda", dtype=torch.bfloat16) * 0.1
    slots = torch.tensor([[0, 1, 2], [0, 2, 3]], device="cuda", dtype=torch.int32)
    lengths = torch.full((2,), 3, device="cuda", dtype=torch.int32)
    common = dict(
        kv_cache=cache,
        sparse_kv_cache=None,
        max_seqlen_k=64,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=192**-0.5,
        page_size=64,
        slot_order="selection",
    )
    expected = dsa_prefill(
        q,
        topk_slots=slots,
        topk_lens=lengths,
        kernel_plan=backend.prefill_kernel_plan,
        **common,
    )
    for width in (1, 2):
        actual = dsa_decode(
            q,
            topk_slots=slots,
            topk_lens=lengths,
            q_len_per_req=width,
            kernel_plan=backend.decode_kernel_plan,
            **common,
        )
        assert torch.equal(actual, expected)
    solo = dsa_decode(
        q[1:2],
        topk_slots=slots[1:2],
        topk_lens=lengths[1:2],
        kernel_plan=backend.decode_kernel_plan,
        **common,
    )
    assert torch.equal(solo, expected[1:2])


def test_sparse_backend_rejects_missing_invariance_at_initialization(registry):
    _register(registry, False, graph=False)
    with pytest.raises(NoKernelFoundError):
        _backend()


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("indexer_graph", [False, True])
def test_sparse_plans_decide_decode_graph_capture(registry, graph, indexer_graph):
    _register(registry, True, graph=graph, indexer_graph=indexer_graph)
    support = _backend().cuda_graph_support
    assert support.decode_graph is (graph and indexer_graph)
    # DSA keeps prefills eager whatever the planned leaf declares.
    assert not support.prefill_graph


def test_pinned_prefill_plan_keeps_its_core_for_kvp_prefill(registry):
    _register(registry, True, graph=False)
    backend = _backend()
    assert backend.prefill_kernel_plan is not None
    # The rank-major query layout would replace the pinned plan's sparse core.
    assert backend.kvp_prefill_query_layout is False


def test_unplanned_leaf_takes_the_kvp_prefill_query_layout(registry, monkeypatch):
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    monkeypatch.setitem(global_server_args_dict, "dsa_slot_order", "selection")
    backend = _backend()
    assert backend.prefill_kernel_plan is None
    assert backend.kvp_prefill_query_layout is True


@pytest.mark.parametrize("degree", [1, 4])
@pytest.mark.parametrize("overflow", [False, True])
def test_dsa_read_range_checks_virtual_selected_slots(registry, degree, overflow):
    from test.runtime.cache_pool_test_utils import make_mla_pool_at_read_limit

    _register(registry, True, graph=False)
    backend = _backend()
    pool = make_mla_pool_at_read_limit(degree, overflow=overflow)
    if overflow:
        with pytest.raises(ValueError, match="DSA selected read slots"):
            backend.validate_cache_group_read_range(pool, "history")
    else:
        backend.validate_cache_group_read_range(pool, "history")


def test_kpool_owns_its_indexer_without_a_regular_topk_kernel(
    registry, monkeypatch, decode_metadata
):
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    backend = _backend(index_k_format="fp8_scaled", index_kpool=4)
    assert backend.require_kpool_runtime().pool_size == 4
    backend._refresh_indexer_plan(decode_metadata, decode_metadata.seq_lens[:, None])
    assert decode_metadata._dsa_plan is None
