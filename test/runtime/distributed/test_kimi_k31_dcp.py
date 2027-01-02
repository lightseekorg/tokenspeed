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

"""Kimi-K3.1 sparse MLA under decode context parallelism, on two GPUs.

Each rank runs one real K3.1 DSA layer as a rank of a KVP 2 group that is
also its attention-TP group: the full-attention blocks, and with them the
index keys, are dealt across the two ranks. A decode step exchanges
candidates and partials over NCCL; a prefill whose history fits the gather
workspace (``dsa_kvp_history_prefill``) gathers it from its owners instead,
and a longer one takes the sharded arm too.
"""

import sys
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

_TEST_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_TEST_DIR))  # ``ci_system``
sys.path.insert(0, str(_TEST_DIR.parent))  # ``test.runtime.*``
from test.runtime.rank_workers_test_utils import RankWorkers

from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=240, suite="runtime-2gpu", exclusive_group="process-groups")

_HEADS = 12
# A rank may still compile a cold kernel for minutes while its peer waits.
_GROUP_TIMEOUT_S = 600


def _rank_heads(attention, rank: int) -> None:
    """Give this rank its own query, value and output heads, as attention TP
    does. The query LoRA, the latent row and the indexer stay replicated:
    every rank selects with the same index keys and writes the same latent
    rows to the blocks it owns."""
    from tokenspeed.runtime.models.deepseek_v3 import _prepare_mla_kv_b_proj_weights

    generator = torch.Generator(device="cuda").manual_seed(100 + rank)
    # The fused A projection's rows: query LoRA (128), latent (576), gate.
    gate = attention.fused_qkv_a_proj_with_mqa.weight[128 + 576 :]
    with torch.no_grad():
        for weight in (
            attention.q_b_proj.weight,
            attention.kv_b_proj.weight,
            attention.o_proj.weight,
            gate,
        ):
            weight.normal_(0.0, 0.05, generator=generator)
    attention.w_kc, attention.w_vc = _prepare_mla_kv_b_proj_weights(
        attention.kv_b_proj.weight, attention
    )


def _sharded_layer(
    rank: int,
    *,
    kv_cache_dtype,
    spec_width: int,
    index_topk: int,
    heads: int = _HEADS,
    dsa_kernel_solution: str | None,
):
    from test.runtime.test_kimi_k31 import _k31_attention_stack

    torch.manual_seed(5)
    stack = _k31_attention_stack(
        kv_cache_dtype=kv_cache_dtype,
        spec_width=spec_width,
        heads=heads,
        index_topk=index_topk,
        kvp_size=2,
        kvp_rank=rank,
        dsa_kernel_solution=dsa_kernel_solution,
    )
    _rank_heads(stack[0], rank)
    return stack


def _dense_case(
    rank: int, kv_cache_dtype, spec_width: int, fraction: float, heads: int
):
    """History within index_topk: sparse MLA must equal dense MLA, ``heads``
    per rank."""
    from test.runtime.test_kimi_k31 import (
        _assert_close_to_reference,
        _dense_gated_mla,
        _prefill_then_decode_twice,
    )

    attention, comm, router, pool = _sharded_layer(
        rank,
        kv_cache_dtype=kv_cache_dtype,
        spec_width=spec_width,
        index_topk=2048,
        heads=heads,
        dsa_kernel_solution=None,
    )
    if heads * 2 >= 96 and torch.cuda.get_device_capability() == (10, 7):
        from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend

        (leaf,) = [
            leaf for leaf in router.leaves.values() if isinstance(leaf, DSABackend)
        ]
        # SM107 decodes 96 gathered heads over 2048 slots with the batch-invariant core.
        assert not leaf._dcp_padded_decode_query
        for _, mode, *selection in leaf._sparse_leaf_probes():
            if mode == "dsa_decode":
                name, _ = leaf._resolve_sparse_leaf(mode, *selection)
                assert name == "flashinfer_batch_invariant_dsa_decode"
    prompt = 300
    hidden = torch.randn(
        prompt + 2 * spec_width,
        256,
        device="cuda",
        dtype=torch.bfloat16,
        generator=torch.Generator(device="cuda").manual_seed(7),
    )
    reference = _dense_gated_mla(attention, hidden, heads)
    # Owners (block - 1) % 2: rank 1, rank 0, rank 1.
    prefill, eager, replayed, _ = _prefill_then_decode_twice(
        attention,
        comm,
        router,
        pool,
        hidden,
        prompt=prompt,
        spec_width=spec_width,
        blocks=[4, 7, 2],
    )
    _assert_close_to_reference(prefill, reference[:prompt], fraction)
    _assert_close_to_reference(eager, reference[prompt : prompt + spec_width], fraction)
    _assert_close_to_reference(replayed, reference[prompt + spec_width :], fraction)


def _prepare_value_tail(attention, heads: int):
    """Prepare the KVP group's decode exchange with the fused value tail of
    ``heads`` heads and give ``attention`` every rank's W_UV heads.

    As the device setup does; returns the tail and a patch that counts its
    projection-first calls.
    """
    from unittest import mock

    from tokenspeed_kernel.ops.attention.mla.cute_dsl import DcpValueTail
    from tokenspeed_kernel.ops.communication.fabric import gather_fabric_map

    from tokenspeed.runtime.distributed.comm_backend import get_global_backend
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.layers.attention.dcp import comm
    from tokenspeed.runtime.utils.env import global_server_args_dict

    group = tuple(global_server_args_dict["mapping"].attn.kvp_group)
    gather_fabric_map()
    process_group_manager.register_process_group(
        "gloo", group, dist.new_group(backend="gloo")
    )
    comm.prepare_decode_exchange(
        group,
        _GROUP_TIMEOUT_S,
        value_heads=heads,
        merge_shape=None,
        decode_rows=64,
        float_words=True,
        pull_bytes=0,
        score_pull_bytes=0,
    )
    # This FP8 indexer needs the float exchange but not the score mailbox.
    comm.prepare_decode_multicast(group, [attention])
    assert get_global_backend().multicast_selection(group) is None
    weight = attention.owned_decode_value_weight()
    assert comm.takes_group_value_weight(group, weight)
    # The tail refuses values twice as wide as its own.
    assert not comm.takes_group_value_weight(group, torch.cat((weight, weight), 2))
    attention.group_value_weight = comm.gather_group_value_weight(weight, group, None)
    attention.group_value_streams = comm.streams_group_value_projection(group)
    assert attention.group_value_streams
    return (
        comm._VALUE_TAILS[group],
        mock.patch.object(
            DcpValueTail,
            "project_partials",
            autospec=True,
            side_effect=DcpValueTail.project_partials,
        ),
    )


def _selection_case(
    rank: int,
    kv_cache_dtype,
    spec_width: int,
    fraction: float,
    fused_query: bool,
    value_tail: bool,
    heads: int,
    dsa_kernel_solution: str | None,
):
    """History past index_topk: the group selects what one rank holding the
    whole history selects, and attends it to the same output; with
    ``value_tail`` its prefill and decode project every source first and merge
    the values in the fused tail, except a row-sharded prefill, which projects
    the rows it hands back. ``heads`` per rank and ``dsa_kernel_solution`` as
    ``_sharded_layer``."""
    from test.runtime.test_kimi_k31 import (
        _assert_close_to_reference,
        _k31_attention_stack,
        _prefill_then_decode_twice,
    )

    from tokenspeed_kernel.platform import current_platform

    from tokenspeed.runtime.layers.attention.dcp.placement import (
        compact_owned_cache_slots,
    )

    sharded = _sharded_layer(
        rank,
        kv_cache_dtype=kv_cache_dtype,
        spec_width=spec_width,
        index_topk=512,
        heads=heads,
        dsa_kernel_solution=dsa_kernel_solution,
    )
    whole = _k31_attention_stack(
        kv_cache_dtype=kv_cache_dtype,
        spec_width=spec_width,
        heads=heads,
        index_topk=512,
        kvp_size=1,
        kvp_rank=0,
        dsa_kernel_solution=dsa_kernel_solution,
    )
    with torch.no_grad():
        for source, target in zip(
            sharded[0].parameters(), whole[0].parameters(), strict=True
        ):
            target.copy_(source)
    whole[0].w_kc, whole[0].w_vc = sharded[0].w_kc, sharded[0].w_vc
    if dsa_kernel_solution is not None:
        from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend

        (leaf,) = [
            leaf for leaf in sharded[2].leaves.values() if isinstance(leaf, DSABackend)
        ]
        assert leaf._dcp_padded_decode_query
    if fused_query:
        sharded[0].prepare_indexer_projections()
        whole[0].prepare_indexer_projections()
    prompt = 1200
    hidden = torch.randn(
        prompt + 2 * spec_width,
        256,
        device="cuda",
        dtype=torch.bfloat16,
        generator=torch.Generator(device="cuda").manual_seed(7),
    )
    blocks = [9, 2, 7, 4, 11, 6, 1, 8, 3, 10]
    run = dict(prompt=prompt, spec_width=spec_width, blocks=blocks)
    if value_tail:
        assert sharded[0].owned_decode_value_weight() is not None
        from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend

        tail, projecting = _prepare_value_tail(sharded[0], heads)
        (leaf,) = [
            leaf for leaf in sharded[2].leaves.values() if isinstance(leaf, DSABackend)
        ]
        # A row-sharded prefill projects the rows it hands back, without the tail.
        calls, rounds = (2, 2) if leaf._history_rows_sharded else (3, 4)
        torch.cuda.synchronize()
        before = int(tail.mailbox.ctrl[0])
        with projecting as tail_calls:
            *outputs, (slots, counts) = _prefill_then_decode_twice(
                *sharded, hidden, **run
            )
        torch.cuda.synchronize()
        # The prefill, the eager decode and the captured one; the replay too.
        assert tail_calls.call_count >= calls
        assert int(tail.mailbox.ctrl[0]) - before >= rounds
    else:
        *outputs, (slots, counts) = _prefill_then_decode_twice(*sharded, hidden, **run)
    *expected, (expected_slots, expected_counts) = _prefill_then_decode_twice(
        *whole, hidden, **run
    )
    if sharded[2].takes_owned_decode_topk(sharded[0].attn_mqa):
        # Each rank keeps the selected keys it owns, as local slots.
        expected_slots, expected_counts = compact_owned_cache_slots(
            expected_slots,
            expected_counts,
            sharded[2].cache_placement(sharded[0].attn_mqa),
        )
        total = counts.clone()
        dist.all_reduce(total)
        assert (total == 512).all()
    else:
        assert (counts == 512).all()
    # gfx950 scores KVP candidates with the Triton leaf and one rank with Gluon's.
    if current_platform().is_amd:
        return
    assert torch.equal(counts, expected_counts)
    for row in range(spec_width):
        live = int(counts[row])
        assert sorted(slots[row, :live].tolist()) == sorted(
            expected_slots[row, :live].tolist()
        )
    for got, reference in zip(outputs, expected, strict=True):
        _assert_close_to_reference(got, reference.float(), fraction)


def _overlap_case(rank: int, kv_cache_dtype, spec_width: int, fraction: float):
    """An owned top-k's decode query is absorbed beside the indexer.

    The absorption runs on the fork's stream beside the top-k on main, which
    joins it before reading a rider. The round selects and attends as on one
    stream, eagerly and replayed from a CUDA graph.
    """
    from test.runtime.test_kimi_k31 import (
        _assert_close_to_reference,
        _prefill_then_decode_twice,
    )

    from tokenspeed.runtime.utils.cuda_stream import StreamFork

    hidden = torch.randn(
        1200 + 2 * spec_width,
        256,
        device="cuda",
        dtype=torch.bfloat16,
        generator=torch.Generator(device="cuda").manual_seed(7),
    )
    blocks = [9, 2, 7, 4, 11, 6, 1, 8, 3, 10]
    run = dict(prompt=1200, spec_width=spec_width, blocks=blocks)
    attention, *rest = _sharded_layer(
        rank,
        kv_cache_dtype=kv_cache_dtype,
        spec_width=spec_width,
        index_topk=512,
        dsa_kernel_solution=None,
    )
    expected = _prefill_then_decode_twice(attention, *rest, hidden, **run)
    aux = torch.cuda.Stream()
    fork = attention.decode_topk_fork = StreamFork(aux)
    absorb = attention.forward_absorb_qkv_proj
    select = attention._compute_decode_topk_indices
    absorbed, selected = [], []

    def record_absorb(*args, **kwargs):
        absorbed.append(torch.cuda.current_stream())
        return absorb(*args, **kwargs)

    def record_select(*args, **kwargs):
        rider = kwargs["query_rider"] is not None
        selected.append((torch.cuda.current_stream(), rider, kwargs["rider_fork"]))
        return select(*args, **kwargs)

    # The prefill rewrites what the first round's decode read.
    with patch.object(
        attention, "forward_absorb_qkv_proj", record_absorb
    ), patch.object(attention, "_compute_decode_topk_indices", record_select):
        *outputs, (slots, counts) = _prefill_then_decode_twice(
            attention, *rest, hidden, **run
        )
    # The eager step and the capture each absorb on the fork's stream.
    assert absorbed.count(aux) == 2
    assert len(selected) == 2
    for stream, rider, rider_fork in selected:
        assert stream != aux
        assert rider_fork is (fork if rider else None)
    *expected, (expected_slots, expected_counts) = expected
    # The KVP selection's order, and with it the rounding, varies run to run.
    assert torch.equal(counts, expected_counts)
    for row in range(spec_width):
        live = int(counts[row])
        assert sorted(slots[row, :live].tolist()) == sorted(
            expected_slots[row, :live].tolist()
        )
    for got, reference in zip(outputs, expected, strict=True):
        _assert_close_to_reference(got, reference.float(), fraction)


def _prefix_case(rank: int, kv_cache_dtype, spec_width: int, fraction: float):
    """Prefix caching under KVP: the extend selects over and attends the
    rows an earlier forward dealt to both ranks, as a one-shot prefill does."""
    from test.runtime.test_kimi_k31 import (
        _assert_close_to_reference,
        _extend_over_a_cached_prefix,
    )

    stacks = [
        _sharded_layer(
            rank,
            kv_cache_dtype=kv_cache_dtype,
            spec_width=spec_width,
            index_topk=512,
            dsa_kernel_solution=None,
        )
        for _ in range(2)
    ]
    hidden = torch.randn(
        1200,
        256,
        device="cuda",
        dtype=torch.bfloat16,
        generator=torch.Generator(device="cuda").manual_seed(7),
    )
    resumed, expected = _extend_over_a_cached_prefix(
        *stacks, hidden, prefix=640, blocks=[9, 2, 7, 4, 11, 6, 1, 8, 3, 10]
    )
    _assert_close_to_reference(resumed, expected.float(), fraction)


def _segmented_prefix_case(rank: int, kv_cache_dtype, fraction: float):
    """A history past the row-sharded arm's workspace (512 rows, four pages a
    rank): the extend gathers and attends its latent pages in segments and
    merges their states, as one gather of the whole history does."""
    from test.runtime.test_kimi_k31 import (
        _assert_close_to_reference,
        _extend_over_a_cached_prefix,
    )

    from tokenspeed_kernel.selection import kernel_override

    from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend

    segments = []
    attend = DSABackend._attend_history_segments

    def record(self, layer, query, pool, group, *args):
        segments.append(-(-group.send_pages // self._history_kv_segment_pages()))
        return attend(self, layer, query, pool, group, *args)

    hidden = torch.randn(
        1200,
        256,
        device="cuda",
        dtype=torch.bfloat16,
        generator=torch.Generator(device="cuda").manual_seed(7),
    )
    blocks = [9, 2, 7, 4, 11, 6, 1, 8, 3, 10]
    # Only a core that shards rows takes the row-sharded arm; SM100's default prefill core does not.
    with kernel_override("attention", "dsa_prefill", "flashinfer_trtllm_dsa_prefill"):
        stacks = [
            _sharded_layer(
                rank,
                kv_cache_dtype=kv_cache_dtype,
                spec_width=1,
                index_topk=512,
                dsa_kernel_solution=None,
            )
            for _ in range(3)
        ]
        stacks[0][2].preallocate_history_gather_workspace(512)
        with patch.object(DSABackend, "_attend_history_segments", record):
            segmented, expected = _extend_over_a_cached_prefix(
                stacks[0], stacks[1], hidden, prefix=640, blocks=blocks
            )
        single, _ = _extend_over_a_cached_prefix(
            stacks[2], stacks[1], hidden, prefix=640, blocks=blocks
        )
    # The prefill's 640-token history gathers in two segments, the extend's 1200 in three.
    assert segments == [2, 3]
    _assert_close_to_reference(segmented, expected.float(), fraction)
    errors = [
        ((got.float() - want.float()).norm() / want.float().norm()).item()
        for got, want in (
            (segmented, expected),
            (single, expected),
            (segmented, single),
        )
    ]
    print(f"segmented, single-gather vs one prefill, segmented vs single: {errors}")
    assert errors[0] <= errors[1] * 1.25 + 1e-3
    assert errors[2] <= fraction


def _setup(rank: int, world_size: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    # Runtime imports may initialize CUDA, so select the rank's device first.
    from tokenspeed.runtime.distributed.comm_backend.registry import (
        initialize_comm_backend,
    )
    from tokenspeed.runtime.distributed.mapping import KVP_HISTORY_GROUP_NAME, Mapping
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        device_id=torch.device("cuda", rank),
        timeout=timedelta(seconds=_GROUP_TIMEOUT_S),
    )
    mapping = Mapping(
        rank=rank,
        world_size=world_size,
        attn_tp_size=world_size,
        attn_dp_size=1,
        attn_kvp_size=world_size,
    )
    process_group_manager.register_process_group(
        "nccl", mapping.world_group, dist.group.WORLD
    )
    process_group_manager.init_process_group(
        mapping.attn.kvp_group, backend="nccl", name=KVP_HISTORY_GROUP_NAME
    )
    # The dense delegate sizes its prefix chunks from the launch's chunk size.
    global_server_args_dict.update(mapping=mapping, chunked_prefill_size=8192)
    initialize_comm_backend(use_pynccl=False)


@pytest.fixture(scope="module")
def ranks(tmp_path_factory):
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires two GPUs")
    workers = RankWorkers(_setup, tmp_path_factory.mktemp("ranks"), timeout_s=600)
    yield workers
    workers.close()


# One-GPU test tolerances: BF16 activations and probabilities; FP8 rows and queries.
_DTYPES = [
    (torch.bfloat16, 1, 1e-2),
    (torch.bfloat16, 4, 1e-2),
    (torch.float8_e4m3fn, 1, 8e-2),
]


@pytest.mark.parametrize("kv_cache_dtype, spec_width, fraction", _DTYPES)
def test_kvp2_attention_matches_dense_mla_and_replays_in_a_decode_graph(
    ranks, kv_cache_dtype, spec_width, fraction
):
    ranks.run(2, _dense_case, kv_cache_dtype, spec_width, fraction, _HEADS)


@pytest.mark.parametrize("spec_width", [1, 8])
def test_kvp2_batch_invariant_decode_matches_dense_mla_and_replays(ranks, spec_width):
    """K3.1's 96 gathered heads (48 x KVP2) on an FP8 cache: SM107 decodes them
    with the batch-invariant core, eager and replayed, as dense MLA does."""
    if torch.cuda.is_available() and torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("the batch-invariant DSA decode registers on SM107")
    ranks.run(2, _dense_case, torch.float8_e4m3fn, spec_width, 8e-2, 48)


@pytest.mark.parametrize("fused_query", [False, True])
@pytest.mark.parametrize("kv_cache_dtype, spec_width, fraction", _DTYPES)
def test_kvp2_selects_and_attends_like_one_rank_holding_the_history(
    ranks, kv_cache_dtype, spec_width, fraction, fused_query
):
    ranks.run(
        2,
        _selection_case,
        kv_cache_dtype,
        spec_width,
        fraction,
        fused_query,
        False,
        _HEADS,
        None,
    )


@pytest.mark.parametrize("kv_cache_dtype, spec_width, fraction", _DTYPES)
def test_kvp2_value_tail_merges_and_projects_like_one_rank(
    ranks, kv_cache_dtype, spec_width, fraction
):
    if torch.cuda.is_available() and torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ):
        pytest.skip("the fused decode value tail runs on SM100, SM103 and SM107")
    ranks.run(
        2,
        _selection_case,
        kv_cache_dtype,
        spec_width,
        fraction,
        False,
        True,
        _HEADS,
        None,
    )
    # The group keeps its decode exchange and value tail for its lifetime.
    ranks.close()


@pytest.mark.parametrize("spec_width", [1, 4])
def test_kvp2_padded_decode_query_merges_and_projects_like_one_rank(ranks, spec_width):
    """K3.1's 96 gathered heads (48 x KVP2) on an FP8 cache, trtllm-gen pinned:
    the padded decode query's strided partials take the value tail as K3.1's
    decode does, and select and attend as one rank holding the history."""
    from tokenspeed_kernel.platform import current_platform

    if torch.cuda.is_available() and not current_platform().is_blackwell:
        pytest.skip("the padded decode query serves the trtllm-gen core")
    ranks.run(
        2,
        _selection_case,
        torch.float8_e4m3fn,
        spec_width,
        8e-2,
        False,
        True,
        48,
        "flashinfer_trtllm",
    )
    ranks.close()


@pytest.mark.parametrize("kv_cache_dtype, spec_width, fraction", _DTYPES)
def test_kvp2_absorbs_the_decode_query_beside_the_indexer(
    ranks, kv_cache_dtype, spec_width, fraction
):
    from tokenspeed_kernel.platform import current_platform

    if torch.cuda.is_available() and not current_platform().is_nvidia:
        pytest.skip("only NVIDIA decode rounds fork the top-k")
    ranks.run(2, _overlap_case, kv_cache_dtype, spec_width, fraction)


@pytest.mark.parametrize(
    "kv_cache_dtype, fraction",
    # As the one-GPU prefix test: the runs project different row counts.
    [(torch.bfloat16, 1e-2), (torch.float8_e4m3fn, 3e-2)],
)
def test_kvp2_extend_over_a_cached_prefix_matches_one_prefill(
    ranks, kv_cache_dtype, fraction
):
    ranks.run(2, _prefix_case, kv_cache_dtype, 1, fraction)


@pytest.mark.parametrize(
    "kv_cache_dtype, fraction",
    [(torch.bfloat16, 1e-2), (torch.float8_e4m3fn, 3e-2)],
)
def test_kvp2_extend_past_the_row_workspace_attends_in_segments(
    ranks, kv_cache_dtype, fraction
):
    from tokenspeed_kernel.platform import current_platform

    if torch.cuda.is_available() and not current_platform().is_blackwell:
        pytest.skip("the row-sharded arm serves the trtllm-gen core")
    ranks.run(2, _segmented_prefix_case, kv_cache_dtype, fraction)
