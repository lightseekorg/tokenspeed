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

"""Qwen4 cache consumers are assembled per view and budgeted independently.

Cover target consumer combinations and the draft/width-one allocation gates;
draft views never own GDN or PLE consumers.
"""

from test.runtime.cache_pool_test_utils import make_mha_pool_for_groups
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import tokenspeed.runtime.layers.attention.registry as registry
from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (
    HybridLinearAttnBackend,
)
from tokenspeed.runtime.layers.attention.backends.paged.router import CacheGroupRouter
from tokenspeed.runtime.layers.attention.backends.specific.qwen4_exp import (
    Qwen4ExpBackend,
)
from tokenspeed.runtime.layers.attention.backends.support import (
    resolve_cuda_graph_support,
)
from tokenspeed.runtime.layers.attention.configs.base import SoftmaxAttnConfig
from tokenspeed.runtime.layers.attention.configs.linear_attn import LinearAttnConfig
from tokenspeed.runtime.layers.attention.kv_cache.qwen4_exp import (
    QWEN4_EXP_PLE_CACHE_GROUP,
    QWEN4_EXP_QSA_CACHE_GROUP,
    QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    FULL_ATTENTION,
    CacheGroupSpec,
)
from tokenspeed.runtime.layers.attention.registry import _prepare_fixed_workspaces
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.server_args import ServerArgs


def _config(*, is_draft: bool, width: int):
    spec = SimpleNamespace(
        num_attention_heads=8, num_kv_heads=1, attn_tp_size=2, head_dim=16
    )
    return SimpleNamespace(
        component=lambda component_type: spec,
        device="cpu",
        dtype=torch.bfloat16,
        is_draft=is_draft,
        speculative_num_draft_tokens=width,
        context_len=512,
        max_bs=4,
        max_resident_requests=4,
        qcp_size=1,
        kvp_size=1,
    )


@pytest.mark.parametrize(
    "is_draft,has_ple,has_qsa,hybrid",
    [
        (False, False, False, False),
        (False, True, False, False),
        (False, False, True, False),
        (False, True, True, False),
        (False, True, True, True),
        (True, False, False, False),
        (True, False, True, False),
    ],
)
def test_composition_uses_local_fields_without_requiring_linear_layers(
    has_ple, has_qsa, is_draft, hybrid
):
    config = _config(is_draft=is_draft, width=4)
    groups = [QWEN4_EXP_PLE_CACHE_GROUP] if has_ple else []
    if has_qsa:
        groups += [QWEN4_EXP_QSA_CACHE_GROUP, QWEN4_EXP_QSA_RECENT_CACHE_GROUP]
    fields = [
        SimpleNamespace(field_id=f"layer.3.{group}", group_id=group) for group in groups
    ]
    # A shared arena also publishes other views' fields. They must not create
    # consumers in this view merely because a family exists in the contract.
    fields += [
        SimpleNamespace(field_id=f"layer.9.{group}", group_id=group)
        for group in (
            QWEN4_EXP_PLE_CACHE_GROUP,
            QWEN4_EXP_QSA_CACHE_GROUP,
            QWEN4_EXP_QSA_RECENT_CACHE_GROUP,
        )
    ]
    pool = SimpleNamespace(
        field_layer_range=range(3, 4),
        layer_num=1,
        arena=SimpleNamespace(plan=SimpleNamespace(fields=fields)),
    )
    full = SimpleNamespace(device="cpu", spec_num_tokens=4)
    attention = (
        HybridLinearAttnBackend(full, SimpleNamespace(), [3]) if hybrid else full
    )
    backend = Qwen4ExpBackend.from_cache_view(config, pool, attention)
    assert backend.attention_backend is attention
    assert (backend.ple_backend is not None) == has_ple
    assert (backend.indexer_backend is not None) == has_qsa
    # The public contract is available even when the child has no head/dtype fields.
    assert backend.device == "cpu"
    assert backend.dtype == torch.bfloat16
    assert backend.is_draft is is_draft
    assert backend.spec_num_tokens == 4
    assert backend.num_qo_heads == 4
    assert backend.num_kv_heads == 1
    assert backend.head_dim == 16
    assert backend.cache_pool is None
    if backend.ple_backend is not None:
        assert backend.ple_backend.cache_pool is None
    if backend.indexer_backend is not None:
        assert backend.indexer_backend.full_attn_backend is full
        assert backend.indexer_backend.cache_pool is None


@pytest.mark.parametrize("enable_memory_saver", [False, True])
def test_memory_saver_turns_off_prefill_graphs_only(monkeypatch, enable_memory_saver):
    """Under the memory saver the composite captures no prefill graph, and its
    decode graphs stay on."""
    monkeypatch.setitem(
        global_server_args_dict, "enable_memory_saver", enable_memory_saver
    )
    config = _config(is_draft=False, width=4)
    attention = AttentionBackend(config, config.component(SoftmaxAttnConfig))
    support = resolve_cuda_graph_support(Qwen4ExpBackend(config, attention, None, None))
    assert support.prefill_graph is not enable_memory_saver
    assert support.decode_graph


@pytest.mark.parametrize("is_draft", [False, True])
@pytest.mark.parametrize(
    "missing_group", [QWEN4_EXP_QSA_CACHE_GROUP, QWEN4_EXP_QSA_RECENT_CACHE_GROUP]
)
def test_composition_rejects_incomplete_local_qsa_groups(is_draft, missing_group):
    fields = [
        SimpleNamespace(field_id=f"layer.3.{group}", group_id=group)
        for group in (QWEN4_EXP_QSA_CACHE_GROUP, QWEN4_EXP_QSA_RECENT_CACHE_GROUP)
        if group != missing_group
    ]
    # Another view's field must not complete this view's QSA group pair.
    fields.append(
        SimpleNamespace(field_id=f"layer.9.{missing_group}", group_id=missing_group)
    )
    pool = SimpleNamespace(
        field_layer_range=range(3, 4),
        arena=SimpleNamespace(plan=SimpleNamespace(fields=fields)),
    )
    with pytest.raises(ValueError, match="both compressed and recent cache groups"):
        Qwen4ExpBackend.from_cache_view(
            _config(is_draft=is_draft, width=4), pool, SimpleNamespace()
        )


@pytest.mark.parametrize(
    "width,is_draft,has_gdn,has_ple,has_qsa",
    [
        (4, False, False, False, False),
        (4, False, False, False, True),
        (4, False, False, True, False),
        (4, False, False, True, True),
        (4, False, True, False, False),
        (4, False, True, False, True),
        (4, False, True, True, False),
        (4, False, True, True, True),
        (1, False, True, True, True),
        (4, True, False, False, True),
    ],
)
def test_verify_workspace_counts_each_consumer_once_and_checks_zero_budget(
    width, has_gdn, has_ple, has_qsa, is_draft
):
    calls = []

    def consumer(name, nbytes):
        def preallocate(max_bs, draft_token_num):
            calls.append((name, max_bs, draft_token_num))
            return nbytes

        return SimpleNamespace(
            preallocate_verify_workspace=preallocate,
            preallocate_prefill_workspace=lambda pool_options=None: 0,
        )

    config = _config(is_draft=is_draft, width=width)
    config.max_bs = 2
    config.max_resident_requests = 2
    attention = AttentionBackend(config, config.component(SoftmaxAttnConfig))
    if has_gdn:
        attention = HybridLinearAttnBackend(attention, consumer("gdn", 3), [0])
    root = Qwen4ExpBackend(
        config,
        attention,
        consumer("ple", 5) if has_ple else None,
        consumer("qsa", 7) if has_qsa else None,
    )
    kwargs = dict(
        verify_width=width,
        config=config,
        backend=root,
        draft_backend=None,
        uses_paged_state_verify=True,
        is_inkling=False,
        qsa_bf16_scratch=None,
    )
    target_verify = width > 1 and not is_draft
    gdn_history = has_gdn and not is_draft
    verify_bytes = (5 * has_ple + 7 * has_qsa) if target_verify else 0
    expected_bytes = 3 * gdn_history + verify_bytes
    _prepare_fixed_workspaces(**kwargs, expected_bytes=expected_bytes)
    assert calls == (
        ([("gdn", 2, width)] if gdn_history else [])
        + ([("ple", 2, width)] if target_verify and has_ple else [])
        + ([("qsa", 2, width)] if target_verify and has_qsa else [])
    )
    with pytest.raises(RuntimeError, match="does not match allocated tensors"):
        _prepare_fixed_workspaces(**kwargs, expected_bytes=expected_bytes + 1)


@pytest.mark.parametrize("is_qwen4", [False, True])
@pytest.mark.parametrize(
    "has_linear_config,has_local_state", [(False, False), (True, False), (True, True)]
)
def test_hybrid_factory_selects_gdn_only_for_local_state(
    monkeypatch, is_qwen4, has_linear_config, has_local_state
):
    full = SimpleNamespace(device="cpu", spec_num_tokens=1)
    gdn = SimpleNamespace(set_kv_pool=Mock(), commit_state_after_acceptance=Mock())
    factory = Mock(return_value=gdn)
    # The registry's GDN factory constructs this class; its real constructor
    # reads the model's linear-attention geometry, which this test does not build.
    monkeypatch.setattr(
        "tokenspeed.runtime.layers.attention.backends.state.gdn.GdnAttnBackend",
        factory,
    )
    config = _config(is_draft=False, width=1)
    components = {
        SoftmaxAttnConfig: config.component(SoftmaxAttnConfig),
        LinearAttnConfig: (
            SimpleNamespace(layer_ids=(0 if has_local_state else 3,))
            if has_linear_config
            else None
        ),
    }
    config.component = components.get
    pool = SimpleNamespace(
        state_group_by_layer={0: "linear_attention"} if has_local_state else {},
        field_layer_range=range(2),
        layer_num=2,
        arena=SimpleNamespace(plan=SimpleNamespace(fields=[])),
    )
    monkeypatch.setattr(registry, "is_qwen4_exp", lambda hf_config: is_qwen4)
    monkeypatch.setattr(
        registry, "_create_attn_backend_with_name", lambda name, arch, config: full
    )
    backend = registry._create_hybrid_linear_attn_backend(
        ServerArgs(model="x"),
        SimpleNamespace(
            hf_config=SimpleNamespace(full_attention_layer_ids=[1]),
            attention_arch="mha",
        ),
        config,
        pool=pool,
        full_attn_backend_name=None,
        linear_attention="gdn",
    )
    assert isinstance(backend, Qwen4ExpBackend) == is_qwen4
    attention = backend.attention_backend if is_qwen4 else backend
    if has_local_state:
        assert isinstance(attention, HybridLinearAttnBackend)
        assert attention.full_attn_backend is full
        factory.assert_called_once_with(
            config,
            components[SoftmaxAttnConfig],
            writes_state_checkpoints_in_forward=False,
            defer_recurrent_state=False,
        )
        gdn.set_kv_pool.assert_not_called()
        accepted = torch.tensor([1, 3], dtype=torch.int32)
        backend.commit_state_after_acceptance(
            accepted, num_extends=0, accepted_path=None
        )
        gdn.commit_state_after_acceptance.assert_called_once_with(
            accepted, num_extends=0, accepted_path=None
        )
    else:
        factory.assert_not_called()
        assert attention is full


@pytest.fixture(params=[False, True], ids=["router", "hybrid"])
def attention_root(request):
    router = CacheGroupRouter(
        lambda group, page_size: Mock(),
        is_draft=False,
        spec_num_tokens=4,
        device="cpu",
        consumed_group_ids=(FULL_ATTENTION,),
    )
    # The router reads group specs and geometry from its bound pool.
    router.set_cache_pool(
        make_mha_pool_for_groups(
            (CacheGroupSpec(FULL_ATTENTION, "full_history", 256, 1, replayable=False),),
            device="cpu",
        )
    )
    attention = (
        HybridLinearAttnBackend(
            router, SimpleNamespace(init_prefill_graph_state=Mock()), [0]
        )
        if request.param
        else router
    )
    return (
        Qwen4ExpBackend(_config(is_draft=False, width=4), attention, None, None),
        router,
    )


def test_draft_hooks_and_sparse_share_reach_the_full_router(attention_root):
    root, router = attention_root
    seq_lens = torch.zeros(2, dtype=torch.int32)
    # The router hands each hook to the leaf's hook of the same name (a leaf
    # with per-row metadata re-expands its k-row shape in update_...).
    leaf = SimpleNamespace(
        advance_draft_forward_metadata=Mock(wraps=seq_lens.copy_),
        update_draft_forward_metadata=Mock(wraps=seq_lens.copy_),
        fill_block_decode_seq_lens=lambda bs, out: out[:bs].copy_(seq_lens[:bs]),
    )
    router.leaves = {FULL_ATTENTION: leaf}
    indexer = SimpleNamespace(
        advance_draft_forward_metadata=Mock(),
        update_draft_forward_metadata=Mock(),
        fill_block_decode_seq_lens=Mock(),
    )
    root.indexer_backend = indexer
    advance = torch.tensor([8, 12], dtype=torch.int32)
    frontier = torch.tensor([5, 9], dtype=torch.int32)
    root.advance_draft_forward_metadata(advance)
    torch.testing.assert_close(seq_lens, advance)
    root.update_draft_forward_metadata(frontier)
    lengths = torch.full((3,), -1, dtype=torch.int32)
    root.fill_block_decode_seq_lens(2, lengths)
    assert lengths.tolist() == [5, 9, -1]
    leaf.advance_draft_forward_metadata.assert_called_once_with(advance)
    leaf.update_draft_forward_metadata.assert_called_once_with(frontier)
    indexer.advance_draft_forward_metadata.assert_called_once_with(advance)
    indexer.update_draft_forward_metadata.assert_called_once_with(frontier)
    indexer.fill_block_decode_seq_lens.assert_called_once_with(2, lengths)
    root.sparse_topk.decode = frontier
    assert router.sparse_topk.decode is frontier
    router.sparse_topk.clear()
    assert root.sparse_topk.decode is None


def test_runtime_and_draft_setup_reach_attention_leaves(attention_root):
    root, router = attention_root
    leaf = SimpleNamespace(
        configure_runtime=Mock(),
        init_prefill_graph_state=Mock(),
        supports_layer_sliding_window=True,
    )
    router.leaves = {FULL_ATTENTION: leaf}
    pool = object()
    root.configure_runtime(token_to_kv_pool=pool)
    root.init_prefill_graph_state(16, 4)
    leaf.configure_runtime.assert_called_once()
    assert leaf.configure_runtime.call_args.kwargs["token_to_kv_pool"] is pool
    leaf.init_prefill_graph_state.assert_called_once_with(16, 4)
    # A GDN child resets its retained prefill-graph metadata too.
    if isinstance(root.attention_backend, HybridLinearAttnBackend):
        linear = root.attention_backend.linear_attn_backend
        linear.init_prefill_graph_state.assert_called_once_with(16, 4)
    assert root.supports_layer_sliding_window
    slots = torch.empty(4, dtype=torch.int32)
    starts = torch.tensor([8, 12], dtype=torch.int32)
    router.draft_write_locations_uniform = Mock(return_value=slots)
    assert root.draft_write_locations_uniform(slots, starts, 2) is slots
    router.draft_write_locations_uniform.assert_called_once_with(slots, starts, 2)
