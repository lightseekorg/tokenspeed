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

"""The query-context-parallel history gather, on CPU over gloo.

Four ranks own the pages of a sharded cache group cyclically. Each rank holds
its owned rows of a deterministic reference plane; the gather must rebuild
every request group's history in position order on every rank, with the
per-rank split counted on the host from the page table. Also covered: a rank
that owns no row of a group still joins the collective, every rank sends an
equal share (its rows, then a null-page tail), rows of any dtype (packed
index-K bytes, fp32 scales, fp8 latent, odd byte widths) land byte-identical,
the replicated (``placement=None``) path is a local gather, the host owner
rule agrees with the kernel's per-rank translation, and
the DSA leaf's index-K history gather rebuilds the plane in its own format
(``fp8_scaled`` bytes and scales, or ``bf16`` keys), and the KVP history
prefill's page gathers land every history row of both planes at the slot its
plan maps the row to.
"""

from __future__ import annotations

import socket
import sys
from pathlib import Path
from test.runtime.dsa_index_k_test_utils import (
    expected_index_k_rows,
    index_k_pool,
    write_index_k_plane,
)
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenspeed_kernel.ops.kvcache.index_k_scale import index_k_scale_dtype
from tokenspeed_kernel.ops.kvcache.triton_cache_placement import virtual_slots_to_local

from tokenspeed.runtime.layers.attention.dcp.cache import (
    all_gather_history_rows,
    gather_history_rows,
    plan_history_gather,
)
from tokenspeed.runtime.layers.attention.dcp.placement import (
    CachePlacement,
    cyclic_slot_owner,
    owned_history_rows,
)
from tokenspeed.runtime.layers.attention.kv_cache.dsa import split_index_k_rows
from tokenspeed.runtime.layers.attention.page_table import (
    build_prefill_kv_workspace_slots,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-1gpu", exclusive_group="process-groups")


WORLD = 4
PAGE = 2  # kernel page size
GRANULARITY = 4  # scheduler block: two kernel pages
VIRTUAL_BLOCKS = 1 + 12
DIM = 8


def _reference(virtual_slots: torch.Tensor) -> torch.Tensor:
    """The replicated plane: row v is ``[v, v + 1, ...]`` in bf16."""
    base = virtual_slots.to(torch.float32).unsqueeze(1)
    return (base + torch.arange(DIM, dtype=torch.float32)).to(torch.bfloat16)


def _page_table() -> torch.Tensor:
    """Three requests over distinct scheduler blocks (virtual kernel pages).

    Request 2 uses blocks 9 and 10 only, so rank 0 (owner of blocks 1, 5, 9)
    and rank 1 (owner of 2, 6, 10) hold its rows while ranks 2 and 3 own
    nothing of it.
    """
    blocks = torch.tensor(
        [[1, 2, 3, 4], [5, 6, 7, 0], [9, 10, 0, 0]], dtype=torch.int64
    )
    pages = blocks.unsqueeze(-1) * (GRANULARITY // PAGE) + torch.arange(
        GRANULARITY // PAGE
    )
    pages = torch.where(blocks.unsqueeze(-1) > 0, pages, 0)
    return pages.reshape(3, -1).to(torch.int32)


SEQ_LENS = torch.tensor([15, 11, 7], dtype=torch.int64)


def _placement(rank: int) -> CachePlacement:
    return CachePlacement(
        block_granularity=GRANULARITY,
        virtual_block_count=VIRTUAL_BLOCKS,
        group=tuple(range(WORLD)),
        rank=rank,
    )


def _local_plane(rank: int) -> torch.Tensor:
    """This rank's physical plane: every virtual slot it owns at its local slot."""
    placement = _placement(rank)
    local_pages = 1 + (VIRTUAL_BLOCKS - 1 + WORLD - 1) // WORLD
    plane = torch.full(
        (local_pages * GRANULARITY, DIM), float("nan"), dtype=torch.bfloat16
    )
    every = torch.arange(VIRTUAL_BLOCKS * GRANULARITY, dtype=torch.int64)
    local, owned = virtual_slots_to_local(
        every,
        rows_per_page=GRANULARITY,
        virtual_block_count=VIRTUAL_BLOCKS,
        degree=WORLD,
        rank=rank,
    )
    plane[local[owned]] = _reference(every)[owned]
    return plane


def _get_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _worker(rank: int, run, port: int, errors, *args) -> None:
    try:
        run(rank, port, *args)
    except Exception:  # pragma: no cover - reported to the parent
        import traceback

        errors[rank] = traceback.format_exc()


def _spawn(run, *args) -> None:
    """``run(rank, port, *args)`` on every rank, raising the ranks' errors."""
    port = _get_open_port()
    errors = mp.Manager().dict()
    mp.spawn(_worker, args=(run, port, errors, *args), nprocs=WORLD, join=True)
    if errors:
        raise RuntimeError("\n".join(f"rank {r}: {e}" for r, e in errors.items()))


def _join_kvp_group(rank: int, port: int, wrap=lambda backend: backend):
    """Join the KVP group over gloo, whose process group also stands in for
    its NCCL one, and register ``wrap`` of the NCCL backend."""
    from tokenspeed.runtime.distributed.comm_backend import registry
    from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )
    from tokenspeed.runtime.utils.env import global_server_args_dict

    mapping = Mapping(
        rank=rank, world_size=WORLD, attn_tp_size=WORLD, attn_kvp_size=WORLD
    )
    pg_manager.init_distributed(
        mapping, distributed_init_method=f"tcp://127.0.0.1:{port}", backend="gloo"
    )
    group = mapping.attn.kvp_group
    pg_manager.init_process_group(group, backend="gloo")
    pg_manager.register_process_group(
        "nccl", group, pg_manager.get_process_group("gloo", group)
    )
    global_server_args_dict["force_deterministic_rsag"] = False
    backend = wrap(NcclBackend())
    registry._global_backend = backend
    return backend


class _RecordingBackend:
    """Records the history gathers' equal-share all-gathers (the shape every
    rank sends) and delegates the data movement to the NCCL backend; the
    history gather must not take the token all-gather, whose low-latency
    solution is bf16-only."""

    def __init__(self, delegate) -> None:
        self.delegate = delegate
        self.sent_shapes: list[tuple[int, ...]] = []

    def all_gather_single(self, output, input, group):
        assert output.shape[0] == len(group) * input.shape[0]
        self.sent_shapes.append(tuple(input.shape))
        return self.delegate.all_gather_single(output, input, group)

    def token_all_gather(self, tensor, group, scattered_num_tokens, *, safe=True):
        _ = safe
        raise AssertionError("the history gather took the token all-gather")

    def __getattr__(self, name):
        return getattr(self.delegate, name)


def _run(rank: int, port: int) -> None:
    backend = _join_kvp_group(rank, port, _RecordingBackend)
    placement = _placement(rank)
    table = _page_table()
    owned = owned_history_rows(table, SEQ_LENS, page_size=PAGE, placement=placement)
    assert owned.shape == (WORLD, 3)
    assert owned.sum(dim=0).tolist() == SEQ_LENS.tolist()
    plane = _local_plane(rank)
    workspace = torch.empty((int(SEQ_LENS.sum()), DIM), dtype=torch.bfloat16)

    # Group A: requests 0 and 1 together; group B: request 2 alone (two
    # owners hold rows, two own nothing and still join the gather).
    for requests in (slice(0, 2), slice(2, 3)):
        rows = int(SEQ_LENS[requests].sum())
        virtual_slots = build_prefill_kv_workspace_slots(
            page_table=table[requests],
            seq_lens=SEQ_LENS[requests],
            max_seq_len=int(SEQ_LENS[requests].max()),
            page_size=PAGE,
            device=torch.device("cpu"),
            num_tokens=rows,
        )
        counts = owned[:, requests].sum(dim=1).tolist()
        plan = plan_history_gather(
            virtual_slots, placement=placement, owned_rows_per_rank=counts
        )
        assert plan.rows == rows and plan.send_rows == max(counts)
        local = plane.index_select(0, plan.send_slots)
        assert local.shape[0] == max(counts)
        assert not torch.isnan(
            local[: counts[rank]].float()
        ).any(), "fetched a row this rank does not own"
        # The tail is the null page (slot 0), which no rank's rows occupy.
        assert torch.equal(
            plan.send_slots[counts[rank] :],
            plan.send_slots.new_zeros(max(counts) - counts[rank]),
        )
        out = gather_history_rows(plan, local, out=workspace)
        torch.testing.assert_close(out, _reference(virtual_slots), rtol=0, atol=0)
        # Without the read-back the rows stay rank-major: position i is row
        # gathered_index[i] of the all-gather output.
        rank_major = all_gather_history_rows(
            plan,
            plane.index_select(0, plan.send_slots),
            out=torch.empty(
                (len(plan.group) * plan.send_rows + 1, DIM), dtype=local.dtype
            ),
        )
        assert rank_major.shape[0] == len(plan.group) * plan.send_rows
        torch.testing.assert_close(
            rank_major[plan.gathered_index.to(torch.int64)],
            _reference(virtual_slots),
            rtol=0,
            atol=0,
        )
        if requests == slice(2, 3):
            assert counts[2] == 0 and counts[3] == 0

        # The non-bf16 payloads of the indexer (packed uint8 index-K rows,
        # fp32 scales), an fp8 latent and an odd byte width travel as their
        # bytes and land byte-identical.
        reference = _reference(virtual_slots)
        for dtype, width in (
            (torch.uint8, 132),
            (torch.uint8, 3),
            (torch.float32, 3),
            (torch.float8_e4m3fn, DIM),
        ):
            full = _typed_rows(reference, dtype, width)
            local_typed = _typed_rows(local, dtype, width)
            out = gather_history_rows(
                plan,
                local_typed,
                out=torch.empty((rows + 3, width), dtype=dtype),
            )
            assert out.dtype == dtype and out.shape == (rows, width)
            assert torch.equal(out.view(torch.uint8), full.view(torch.uint8))
            rank_major = all_gather_history_rows(
                plan,
                _typed_rows(plane.index_select(0, plan.send_slots), dtype, width),
                out=torch.empty((len(plan.group) * plan.send_rows, width), dtype=dtype),
            )
            assert torch.equal(
                rank_major.view(torch.uint8)[plan.gathered_index.to(torch.int64)],
                full.view(torch.uint8),
            )
        with pytest.raises(ValueError, match="sends"):
            gather_history_rows(
                plan,
                torch.zeros((max(counts) + 1, 3), dtype=torch.uint8),
                out=torch.empty((rows, 3), dtype=torch.uint8),
            )
    assert backend.sent_shapes

    dist.barrier()
    dist.destroy_process_group()


def _typed_rows(rows: torch.Tensor, dtype: torch.dtype, width: int) -> torch.Tensor:
    """Rows of ``dtype`` whose bytes derive from ``rows``' bf16 bytes: the
    row's byte pattern repeated to ``width`` elements."""
    raw = rows.contiguous().view(torch.uint8)
    width_bytes = width * torch.tensor([], dtype=dtype).element_size()
    repeats = -(-width_bytes // raw.shape[1])
    return raw.repeat(1, repeats)[:, :width_bytes].contiguous().view(dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn, torch.uint8])
@pytest.mark.parametrize("rows", [0, 1, 5])
def test_rank_major_history_preserves_single_owner_bytes(dtype, rows):
    plan = plan_history_gather(
        torch.arange(rows), placement=None, owned_rows_per_rank=[rows]
    )
    width = 4
    row_bytes = width * torch.empty((), dtype=dtype).element_size()
    # Raw bytes exercise NaNs and signed zero without numerical comparison.
    pattern = torch.tensor([0, 128, 255, 127], dtype=torch.uint8)
    payload = pattern.repeat((rows * row_bytes + 3) // 4)[: rows * row_bytes]
    local = payload.reshape(rows, row_bytes).view(dtype)
    out = torch.empty((rows + 1, width), dtype=dtype)
    out.view(torch.uint8).fill_(37)
    result = all_gather_history_rows(plan, local, out=out)
    assert result.shape == (rows, width)
    assert torch.equal(result.view(torch.uint8), local.view(torch.uint8))
    assert torch.all(out[rows:].view(torch.uint8) == 37)


@pytest.mark.parametrize("invalid", ["send_rows", "capacity", "width", "dtype"])
def test_rank_major_history_rejects_invalid_buffers(invalid):
    plan = plan_history_gather(torch.arange(3), placement=None, owned_rows_per_rank=[3])
    local = torch.zeros((2 if invalid == "send_rows" else 3, 4))
    out = torch.empty(
        (2 if invalid == "capacity" else 3, 5 if invalid == "width" else 4),
        dtype=torch.int32 if invalid == "dtype" else torch.float32,
    )
    with pytest.raises(ValueError):
        all_gather_history_rows(plan, local, out=out)


def test_history_gather_rebuilds_every_group_in_position_order():
    _spawn(_run)


# --- the DSA leaf's index-K history gather, per plane format ------------------

INDEX_HEAD_DIM = 128


def _index_k_keys() -> torch.Tensor:
    """The replicated index-K history: virtual slot ``v`` holds the key
    ``v + i / 4`` (``i`` the element), in bf16."""
    v = torch.arange(VIRTUAL_BLOCKS * GRANULARITY, dtype=torch.float32).unsqueeze(1)
    return (v + torch.arange(INDEX_HEAD_DIM, dtype=torch.float32) / 4).to(
        torch.bfloat16
    )


def _local_index_k_planes(
    index_k_format: str, page_size: int = GRANULARITY
) -> list[torch.Tensor]:
    """Every rank's physical index-K plane: the virtual slots it owns, written
    at their local slots through the pool's production write path (built in
    the parent, so the gloo workers stay host-only)."""
    local_pages = 1 + (VIRTUAL_BLOCKS - 1 + WORLD - 1) // WORLD
    every = torch.arange(VIRTUAL_BLOCKS * GRANULARITY, dtype=torch.int64)
    keys = _index_k_keys()
    planes = []
    for rank in range(WORLD):
        local, owned = virtual_slots_to_local(
            every,
            rows_per_page=GRANULARITY,
            virtual_block_count=VIRTUAL_BLOCKS,
            degree=WORLD,
            rank=rank,
        )
        planes.append(
            write_index_k_plane(
                index_k_format,
                head_dim=INDEX_HEAD_DIM,
                page_size=page_size,
                slots=local_pages * GRANULARITY,
                loc=local[owned],
                keys=keys[owned],
            )
        )
    return planes


def _dsa_leaf(
    rank: int,
    index_k_format: str,
    *,
    max_model_len: int,
    history_prefill: bool = False,
    kv_row_elements: int = DIM,
    lengths: int = 1,
):
    """A GPU DSA leaf over the sharded cache, with the fields the index-K
    history gather reads (no device, no kernels); ``history_prefill`` gives
    it the KVP history prefill's shared workspace buffer, of ``lengths``
    model lengths."""
    from tokenspeed.runtime.layers.attention.backends.paged import dsa

    backend = object.__new__(dsa.DSABackend)
    backend.kernel_page_size = PAGE
    backend.device = "cpu"
    backend.data_type = torch.bfloat16
    backend.kv_row_elements = kv_row_elements
    backend.index_head_dim = INDEX_HEAD_DIM
    backend.index_k_format = index_k_format
    backend.kvp_group = tuple(range(WORLD))
    backend.kvp_rank = rank
    backend.kvp_block_granularity = GRANULARITY
    backend.kvp_virtual_block_count = VIRTUAL_BLOCKS
    backend._history_prefill = history_prefill
    backend._history_lengths = lengths
    backend._history_workspace = None
    backend.preallocate_history_gather_workspace(max_model_len)
    return backend


def _run_index_k(
    rank: int,
    port: int,
    index_k_format: str,
    planes: list[torch.Tensor],
    expected: tuple[torch.Tensor, torch.Tensor | None],
) -> None:
    from tokenspeed.runtime.layers.attention.backends.paged.dsa import (
        QueryShardHistoryGroup,
    )

    backend_comm = _join_kvp_group(rank, port, _RecordingBackend)
    leaf = _dsa_leaf(rank, index_k_format, max_model_len=int(SEQ_LENS.sum()))
    pool = index_k_pool(planes[rank], head_dim=INDEX_HEAD_DIM, page_size=GRANULARITY)
    expected_keys, expected_scale = expected
    placement = leaf.cache_placement(None)
    assert placement == _placement(rank)
    table = _page_table()
    owned = owned_history_rows(table, SEQ_LENS, page_size=PAGE, placement=placement)
    row_base = 0
    for requests in (slice(0, 2), slice(2, 3)):
        rows = int(SEQ_LENS[requests].sum())
        virtual_slots = build_prefill_kv_workspace_slots(
            page_table=table[requests],
            seq_lens=SEQ_LENS[requests],
            max_seq_len=int(SEQ_LENS[requests].max()),
            page_size=PAGE,
            device=torch.device("cpu"),
            num_tokens=rows,
        )
        group_ = QueryShardHistoryGroup(
            requests=requests,
            row_base=row_base,
            rows=rows,
            local_query=slice(0, 0),
            gather=plan_history_gather(
                virtual_slots,
                placement=placement,
                owned_rows_per_rank=owned[:, requests].sum(dim=1).tolist(),
            ),
        )
        keys, scale = leaf.gather_history_index_k(0, pool, group_)
        workspace = leaf.history_gather_workspace()
        assert keys.shape == (rows, INDEX_HEAD_DIM)
        assert keys.data_ptr() == workspace.index_k.data_ptr()
        assert torch.equal(keys, expected_keys[virtual_slots])
        if index_k_format == "fp8_scaled":
            assert keys.dtype == torch.uint8 and scale.dtype == index_k_scale_dtype()
            assert torch.equal(scale, expected_scale[virtual_slots])
        else:
            assert keys.dtype == torch.bfloat16 and scale is None
        row_base += rows
    assert backend_comm.sent_shapes

    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize("index_k_format", ["fp8_scaled", "bf16"])
def test_the_dsa_leaf_gathers_the_index_k_history_in_the_planes_format(
    index_k_format,
):
    """``DSABackend.gather_history_index_k`` over page-sharded planes rebuilds
    every group's index-K history in position order on every rank in the
    plane's own format -- the bytes the pool's write path stored: FP8 bytes
    plus fp32 scales, or bf16 keys with no scale (the
    ``index_k_fp8``/``index_k_scale`` and ``index_k_bf16`` rows of
    ``dsa_prefill_topk``) -- through one equal-share byte all-gather."""
    planes = _local_index_k_planes(index_k_format)
    expected = expected_index_k_rows(index_k_format, _index_k_keys())
    _spawn(_run_index_k, index_k_format, planes, expected)


# --- the KVP history prefill's page gathers -----------------------------------

# Chunks continuing cached prefixes of SEQ_LENS - EXTEND rows.
EXTEND = torch.tensor([3, 2, 7], dtype=torch.int64)


def _run_history_pages(
    rank: int,
    port: int,
    planes: list[torch.Tensor],
    expected: tuple[torch.Tensor, torch.Tensor],
) -> None:
    _join_kvp_group(rank, port)
    # 16 pages: requests 0 and 1 share a group (the busiest owner sends 4 of
    # their pages, 16 gathered); request 2 gathers alone.
    leaf = _dsa_leaf(rank, "fp8_scaled", max_model_len=32)
    leaf._history_prefill = True
    table = _page_table()
    plan = leaf._plan_history_prefill(
        leaf._history_page_owners(
            num_extends=3,
            page_table_cpu=table,
            extend_seq_lens_cpu=EXTEND,
            extend_prefix_lens_cpu=SEQ_LENS - EXTEND,
        )
    )
    latent = _local_plane(rank)
    index_pool = index_k_pool(planes[rank], head_dim=INDEX_HEAD_DIM, page_size=PAGE)
    pool = SimpleNamespace(
        get_key_buffer=lambda layer_id: latent,
        get_index_k_buffer=index_pool.get_index_k_buffer,
        index_k_page_size=PAGE,
    )
    layer = SimpleNamespace(layer_id=0)
    expected_keys, expected_scale = expected
    first = 0
    for group_ in plan.groups:
        rows = int(SEQ_LENS[group_.requests].sum())
        virtual_slots = build_prefill_kv_workspace_slots(
            page_table=table[group_.requests],
            seq_lens=SEQ_LENS[group_.requests],
            max_seq_len=int(SEQ_LENS[group_.requests].max()),
            page_size=PAGE,
            device=torch.device("cpu"),
            num_tokens=rows,
        )
        slots = plan.slots[first : first + rows]
        first += rows
        # Every history row at its slot; no slot reaches a padding page (the
        # foreign rows of a rank's plane are NaN).
        kv = leaf.gather_history_kv_pages(layer, pool, group_)
        assert kv.shape == (WORLD * group_.send_pages * PAGE, DIM)
        torch.testing.assert_close(kv[slots], _reference(virtual_slots), rtol=0, atol=0)
        plane = leaf.gather_history_index_k_pages(0, pool, group_)
        keys, scale = split_index_k_rows(
            index_k_pool(
                plane, head_dim=INDEX_HEAD_DIM, page_size=PAGE
            ).gather_index_k_rows(0, slots, index_k_format="fp8_scaled"),
            index_head_dim=INDEX_HEAD_DIM,
            index_k_format="fp8_scaled",
        )
        assert torch.equal(keys, expected_keys[virtual_slots])
        assert torch.equal(scale, expected_scale[virtual_slots])
    assert first == int(SEQ_LENS.sum())

    dist.barrier()
    dist.destroy_process_group()


def test_the_history_prefill_gathers_every_row_to_its_planned_slot():
    """The KVP history prefill's page gathers over page-sharded ``fp8_scaled``
    planes (one all-gather per plane and request group) land every history
    row of the latent and index-K planes at the slot its plan maps it to, on
    every rank -- the slots the prefill top-k scores through and the sparse
    core reads."""
    planes = _local_index_k_planes("fp8_scaled", page_size=PAGE)
    expected = expected_index_k_rows("fp8_scaled", _index_k_keys())
    _spawn(_run_history_pages, planes, expected)


def _run_joined_index_pages(
    rank: int,
    port: int,
    index_k_format: str,
    planes: list[torch.Tensor],
    expected: tuple[torch.Tensor, torch.Tensor | None],
) -> None:
    _join_kvp_group(rank, port)
    # 512-byte latent rows: the 32-row buffer they share with the index-K
    # rows (132 or 256 bytes) holds both request groups' index-K pages (24
    # gathered).
    leaf = _dsa_leaf(
        rank,
        index_k_format,
        max_model_len=32,
        history_prefill=True,
        kv_row_elements=256,
    )
    leaf._history_index_blocks = True
    table = _page_table()
    plan = leaf._plan_history_prefill(
        leaf._history_page_owners(
            num_extends=3,
            page_table_cpu=table,
            extend_seq_lens_cpu=EXTEND,
            extend_prefix_lens_cpu=SEQ_LENS - EXTEND,
        )
    )
    assert [group_.requests for group_ in plan.groups] == [slice(0, 2), slice(2, 3)]
    [joined] = plan.index_groups
    assert joined.requests == slice(0, 3)
    assert joined.send_pages == sum(group_.send_pages for group_ in plan.groups)
    index_pool = index_k_pool(planes[rank], head_dim=INDEX_HEAD_DIM, page_size=PAGE)
    pool = SimpleNamespace(
        get_index_k_buffer=index_pool.get_index_k_buffer, index_k_page_size=PAGE
    )
    plane = leaf.gather_history_index_k_pages(0, pool, joined)
    assert plane.data_ptr() == leaf.history_gather_workspace().kv.data_ptr()
    keys, scale = split_index_k_rows(
        index_k_pool(
            plane, head_dim=INDEX_HEAD_DIM, page_size=PAGE
        ).gather_index_k_rows(0, plan.index_slots, index_k_format=index_k_format),
        index_head_dim=INDEX_HEAD_DIM,
        index_k_format=index_k_format,
    )
    virtual_slots = build_prefill_kv_workspace_slots(
        page_table=table,
        seq_lens=SEQ_LENS,
        max_seq_len=int(SEQ_LENS.max()),
        page_size=PAGE,
        device=torch.device("cpu"),
        num_tokens=int(SEQ_LENS.sum()),
    )
    expected_keys, expected_scale = expected
    assert torch.equal(keys, expected_keys[virtual_slots])
    if index_k_format == "fp8_scaled":
        assert torch.equal(scale, expected_scale[virtual_slots])
    else:
        assert scale is None

    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize("index_k_format", ["fp8_scaled", "bf16"])
def test_a_joined_index_group_gathers_every_row_to_its_index_slot(index_k_format):
    """Request groups whose index-K pages fit the history buffer together
    (``_history_index_blocks``) gather them in one all-gather, each rank
    sending its pages of one group after the other's, and every history row
    of every group lands at the slot the plan's index slot map names."""
    planes = _local_index_k_planes(index_k_format, page_size=PAGE)
    expected = expected_index_k_rows(index_k_format, _index_k_keys())
    _spawn(_run_joined_index_pages, index_k_format, planes, expected)


def _run_joined_kv_pages(rank: int, port: int) -> None:
    _join_kvp_group(rank, port)
    # Two model lengths of 32 rows: request groups formed in one (requests 0
    # and 1, then 2) gather their latent pages together.
    leaf = _dsa_leaf(
        rank, "fp8_scaled", max_model_len=32, history_prefill=True, lengths=2
    )
    table = _page_table()
    plan = leaf._plan_history_prefill(
        leaf._history_page_owners(
            num_extends=3,
            page_table_cpu=table,
            extend_seq_lens_cpu=EXTEND,
            extend_prefix_lens_cpu=SEQ_LENS - EXTEND,
        )
    )
    assert [group_.requests for group_ in plan.groups] == [slice(0, 2), slice(2, 3)]
    assert plan.index_groups is plan.groups
    [joined] = plan.kv_groups
    assert joined.requests == slice(0, 3) and joined.query == slice(0, 12)
    assert joined.send_pages == sum(group_.send_pages for group_ in plan.groups)
    latent = _local_plane(rank)
    pool = SimpleNamespace(get_key_buffer=lambda layer_id: latent)
    kv = leaf.gather_history_kv_pages(SimpleNamespace(layer_id=0), pool, joined)
    assert kv.shape == (WORLD * joined.send_pages * PAGE, DIM)
    assert kv.data_ptr() == leaf.history_gather_workspace().kv.data_ptr()
    virtual_slots = build_prefill_kv_workspace_slots(
        page_table=table,
        seq_lens=SEQ_LENS,
        max_seq_len=int(SEQ_LENS.max()),
        page_size=PAGE,
        device=torch.device("cpu"),
        num_tokens=int(SEQ_LENS.sum()),
    )
    torch.testing.assert_close(
        kv[plan.slots], _reference(virtual_slots), rtol=0, atol=0
    )

    dist.barrier()
    dist.destroy_process_group()


def test_a_joined_kv_group_gathers_every_row_to_its_slot():
    """Request groups whose latent pages fit a workspace of several model
    lengths together (``kv_groups``) gather them in one all-gather, each rank
    sending its pages of one group after the other's, and every history row
    of every group lands at the slot the plan's slot map names: the slots
    the sparse core reads."""
    _spawn(_run_joined_kv_pages)


def test_replicated_group_gathers_locally_without_a_collective():
    table = _page_table()
    owned = owned_history_rows(table, SEQ_LENS, page_size=PAGE, placement=None)
    assert owned.tolist() == [SEQ_LENS.tolist()]
    rows = int(SEQ_LENS.sum())
    virtual_slots = build_prefill_kv_workspace_slots(
        page_table=table,
        seq_lens=SEQ_LENS,
        max_seq_len=int(SEQ_LENS.max()),
        page_size=PAGE,
        device=torch.device("cpu"),
        num_tokens=rows,
    )
    plan = plan_history_gather(
        virtual_slots, placement=None, owned_rows_per_rank=[rows]
    )
    assert plan.group == (0,) and torch.equal(plan.send_slots, virtual_slots)
    plane = _reference(torch.arange(VIRTUAL_BLOCKS * GRANULARITY))
    out = gather_history_rows(
        plan,
        plane.index_select(0, plan.send_slots),
        out=torch.empty((rows, DIM), dtype=torch.bfloat16),
    )
    torch.testing.assert_close(out, _reference(virtual_slots), rtol=0, atol=0)


@pytest.mark.parametrize("degree", [1, 2, 4])
def test_host_owner_rule_agrees_with_the_kernel_translation(degree):
    placement = CachePlacement(
        block_granularity=GRANULARITY,
        virtual_block_count=VIRTUAL_BLOCKS,
        group=tuple(range(degree)),
        rank=0,
    )
    slots = torch.arange(-3, (VIRTUAL_BLOCKS + 2) * GRANULARITY, dtype=torch.int64)
    owner = cyclic_slot_owner(slots, placement)
    for rank in range(degree):
        _local, owned = virtual_slots_to_local(
            slots,
            rows_per_page=GRANULARITY,
            virtual_block_count=VIRTUAL_BLOCKS,
            degree=degree,
            rank=rank,
        )
        assert torch.equal(owner == rank, owned)
    unowned = (slots < GRANULARITY) | (slots >= VIRTUAL_BLOCKS * GRANULARITY)
    assert torch.equal(owner == -1, unowned)
    assert cyclic_slot_owner(slots, None).eq(0).all()


def test_owned_history_rows_refuses_holes_below_the_length():
    table = _page_table().clone()
    table[0, 1] = 0  # a hole inside request 0's 15 rows
    with pytest.raises(ValueError, match="holes"):
        owned_history_rows(table, SEQ_LENS, page_size=PAGE, placement=_placement(0))
    with pytest.raises(ValueError, match="does not cover"):
        owned_history_rows(
            _page_table(), torch.tensor([99, 1, 1]), page_size=PAGE, placement=None
        )


def test_gather_plan_checks_its_counts():
    virtual_slots = torch.arange(GRANULARITY, 3 * GRANULARITY, dtype=torch.int64)
    with pytest.raises(ValueError, match="one owner"):
        plan_history_gather(virtual_slots, placement=None, owned_rows_per_rank=[4, 4])
    with pytest.raises(ValueError, match="sum to"):
        plan_history_gather(
            virtual_slots, placement=_placement(0), owned_rows_per_rank=[1, 1, 1, 1]
        )
