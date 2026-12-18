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

"""Compile the Iris K3 fusions for gfx1250 without launching them.

Every K3 Iris kernel that gfx1250 can build compiles at its gfx1250 launch
shapes. Kernels that call gfx950-only device code stay out: the AttnRes row
mix (``_attn_res_mix_gfx950``) of the fused mix gathers, the gated GEMV tile
of ``iris_k3attn_gated_projection_twoshot``, and the MFMA senders of the
decode gather tail and latent gather.
"""

import importlib.util
import re

import pytest
from tokenspeed_kernel.platform import ArchVersion, current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_amd, reason="Iris requires AMD ROCm"
)

_TARGETS = {"gfx1250": ("gfx1250", 32), "gfx950": ("gfx950", 64)}
_ARCHS = {"gfx1250": ArchVersion(12, 5), "gfx950": ArchVersion(9, 5)}


@pytest.fixture(autouse=True)
def _require_iris():
    pytest.importorskip("tokenspeed_kernel.ops.communication._iris")


def _backedge_cycles(lines):
    """Return the (label, branch) line spans of every backward branch."""
    labels = {
        match[1]: index
        for index, line in enumerate(lines)
        if (match := re.match(r"^(\.LBB\w+):", line))
    }
    cycles = []
    for index, line in enumerate(lines):
        match = re.search(r"\bs_(?:cbranch_\w+|branch)\s+(\.LBB\w+)", line)
        if match and labels.get(match[1], index) < index:
            cycles.append((labels[match[1]], index))
    return cycles


# Row-sharded kernels and the K3LaunchConfig tile, warp and grid fields their
# launches read. The attention gather also runs beside a GEMM at a fixed shape.
_LAUNCH_FIELDS = {
    "moe_pull_scatter": ("reduce_block", "reduce_warps", "reduce_programs"),
    "attn_pull_scatter": ("reduce_block", "reduce_warps", "reduce_programs"),
    "moe_push_gather": ("gather_block", "gather_warps", "gather_programs"),
    "attn_push_gather": ("gather_block", "gather_warps", "plain_gather_programs"),
}
# (grid kind, kernel, constexprs beyond the launch shape and policy)
_ROW_SHARDED = (
    ("moe_pull_scatter", "iris_k3moe_pull_scatter", {}),
    ("attn_pull_scatter", "iris_k3attn_pull_scatter", {"HAS_RESIDUAL": True}),
    (
        "attn_pull_scatter",
        "iris_k3attn_pull_scatter",
        {"HAS_RESIDUAL": True, "RESIDUAL_IS_SHARDED": True},
    ),
    ("attn_pull_scatter", "iris_k3attn_pull_scatter", {"HAS_RESIDUAL": False}),
    ("moe_push_gather", "iris_k3moe_push_gather", {"PREFIX_IS_SHARDED": False}),
    ("moe_push_gather", "iris_k3moe_push_gather", {"PREFIX_IS_SHARDED": True}),
    ("attn_push_gather", "iris_k3attn_push_gather", {}),
)
# Fixed-shape kernels: (id, module, kernel, num_warps, constexprs).
_FIXED = (
    (
        "attn_side_gather",
        "allreduce_sharded",
        "iris_k3attn_push_gather",
        4,
        {"BLOCK_ELEMENTS": 2048, "NUM_PROGRAMS": 32},
    ),
    (
        "attn_pull_scatter_published",
        "allreduce_sharded",
        "iris_k3attn_pull_scatter_published",
        4,
        {
            "TILE_ROWS": 256,
            "BLOCK_ELEMENTS": 2048,
            "NUM_PROGRAMS": 32,
            "HAS_RESIDUAL": True,
            "RESIDUAL_IS_SHARDED": True,
        },
    ),
    (
        "moe_input_push_gather",
        "allreduce_sharded",
        "iris_k3moe_input_push_gather",
        4,
        {"BLOCK": None, "NUM_PROGRAMS": 64},
    ),
    (
        "push_gather_partition",
        "allreduce_sharded",
        "iris_k3_push_gather_partition",
        4,
        {"WIDTH": 2112, "BLOCK_ELEMENTS": 2048, "NUM_PROGRAMS": 128},
    ),
    (
        "pull_gather_topk_rows",
        "allreduce_sharded",
        "iris_k3_pull_gather_topk_rows",
        4,
        {
            "TOPK": 2048,
            "MAX_LOCAL_ROWS": 1024,
            "BLOCK_ELEMENTS": 2048,
            "NUM_PROGRAMS": 64,
        },
    ),
    (
        "attnres_push_oneshot",
        "attnres",
        "iris_k3attn_push_oneshot",
        16,
        {
            "WORLD_SIZE": 8,
            "HIDDEN": 7168,
            "BLOCK": 8192,
            "MAX_ELEMENTS": 16 * 7168,
            "READY_SLOT_STRIDE": 16 * 8,
            "EPS": 1e-6,
            "ELEMENTS_PER_THREAD": 8,
        },
    ),
    (
        "attnres_lamport_twoshot",
        "attnres",
        "iris_k3attn_lamport_twoshot",
        16,
        {
            "WORLD_SIZE": 8,
            "HIDDEN": 7168,
            "BLOCK": 8192,
            "TILE": 128,
            "MAX_SLOT_ELEMENTS": 32 * 7168 // 8,
            "NUM_STAGES": 3,
            "EPS": 1e-6,
            "ELEMENTS_PER_THREAD": 8,
        },
    ),
    (
        "attnres_rows",
        "attnres",
        "iris_k3attn_attnres_rows",
        16,
        {"HIDDEN": 7168, "BLOCK": 8192, "EPS": 1e-6, "ELEMENTS_PER_THREAD": 8},
    ),
    (
        "moe_lamport_allreduce_topk",
        "moe_reduce",
        "iris_k3moe_lamport_allreduce_topk",
        1,
        {
            "WORLD_SIZE": 8,
            "ROUTED_WIDTH": 3584,
            "TOPK": 16,
            "MAX_ELEMENTS": 192 * 1024,
            "NUM_STAGES": 3,
        },
    ),
    (
        "moe_lamport_twoshot_topk",
        "moe_reduce",
        "iris_k3moe_lamport_twoshot_topk",
        1,
        {
            "WORLD_SIZE": 8,
            "TOTAL_ELEMENTS": 8 * 10752,
            "ROUTED_ELEMENTS": 8 * 3584,
            "ROUTED_WIDTH": 3584,
            "TOPK": 16,
            "MAX_SHARD_ELEMENTS": 192 * 10752 // 8,
            "NUM_STAGES": 3,
        },
    ),
    (
        "moe_lamport_twoshot_shared_rs",
        "moe_reduce",
        "iris_k3moe_lamport_twoshot_shared_rs",
        1,
        {
            "WORLD_SIZE": 8,
            "ROUTED_WIDTH": 3584,
            "SHARED_WIDTH": 7168,
            "TOPK": 16,
            "MAX_SHARD_ELEMENTS": 192 * 10752 // 8,
            "NUM_STAGES": 3,
        },
    ),
    (
        "lamport_twoshot",
        "all_reduce",
        "iris_lamport_twoshot_bf16_allreduce",
        1,
        {"WORLD_SIZE": 8, "MAX_SHARD_ELEMENTS": 192 * 10752 // 8, "NUM_STAGES": 3},
    ),
    (
        "pull_exchange",
        "pull_exchange",
        "_iris_pull_exchange",
        2,
        {"WORLD": 8, "ITERS": 2, "CYCLIC": False},
    ),
    (
        "pull_exchange_cyclic",
        "pull_exchange",
        "_iris_pull_exchange",
        2,
        {"WORLD": 8, "ITERS": 2, "CYCLIC": True},
    ),
    (
        "pull_exchange_one_subgroup",
        "pull_exchange",
        "_iris_pull_exchange",
        1,
        {"WORLD": 8, "ITERS": 1, "CYCLIC": False},
    ),
    (
        "pull_combine_records",
        "pull_exchange",
        "_iris_pull_combine_records",
        4,
        {"WORLD": 8, "WORDS": 288, "BLOCK": 512, "MIN_NORMAL": 1.1754943508222875e-38},
    ),
    (
        "word_max",
        "word_max",
        "iris_lamport_word_max",
        4,
        {"MAX_ROWS": 1024},
    ),
)
_MODULES = {
    "allreduce_sharded": "tokenspeed_kernel.ops.communication._iris.kimi_k3.allreduce_sharded",
    "attnres": "tokenspeed_kernel.ops.communication._iris.kimi_k3.attnres",
    "moe_reduce": "tokenspeed_kernel.ops.communication._iris.kimi_k3.moe_reduce",
    "all_reduce": "tokenspeed_kernel.ops.communication._iris.all_reduce",
    "pull_exchange": "tokenspeed_kernel.ops.communication._iris.pull_exchange",
    "word_max": "tokenspeed_kernel.ops.communication._iris.word_max",
}
# Argument types other than BF16 pointers and the eight 64-bit heap bases.
_INT32 = {
    "ROWS",
    "LOCAL_ROWS",
    "DATA_WORDS",
    "SCALE_WORDS",
    "ROUTE_WORDS",
    "TARGET_0",
    "TARGET_1",
    "TARGET_2",
    "TARGET_3",
    "TARGET_4",
    "TARGET_5",
    "TARGET_6",
    "TARGET_7",
    "NUM_EXCHANGERS",
    "TOTAL_ELEMENTS",
    "ROUTED_ELEMENTS",
    "total_elements",
    "words",
    "source_offset",
    "records",
    "rows",
}
_POINTERS = {
    "ready_flags": "*i32",
    "counters": "*i32",
    "generations": "*i32",
    "epochs": "*i32",
    "calls_ptr": "*i32",
    "ready_ptr": "*i32",
    "done_ptr": "*i32",
    "state_ptr": "*i32",
    "scratch_m_ptr": "*fp32",
    "scratch_s_ptr": "*fp32",
    "scratch_acc_ptr": "*fp32",
    "data_ptr": "*i32",
    "scale_ptr": "*i32",
    "ids_ptr": "*i32",
    "weights_ptr": "*i32",
    "words_ptr": "*i64",
    "out_ptr": "*i64",
    "mailbox": "*u32",
}
_KERNEL_POINTERS = {
    "iris_k3_pull_gather_topk_rows": {
        "selection_ptr": "*i32",
        "lens_ptr": "*i32",
        "publish_ptr": "*i16",
        "lens_publish_ptr": "*i32",
        "output_ptr": "*i16",
        "lens_output_ptr": "*i32",
    },
    "_iris_pull_exchange": {"output_ptr": "*i32", "buffer_ptr": "*i32"},
    "_iris_pull_combine_records": {"output_ptr": "*i32", "buffer_ptr": "*i32"},
}
# Tuples of peer bases: the eight Lamport regions, or each rank's heap.
_TUPLES = {"regions", "heaps"}


def _compile(arch, module, name, num_warps, constexprs, rank, world_size=8):
    """Compile ``module.name`` for ``arch`` as ``rank``, with its policy."""
    from tokenspeed_kernel._triton import gluon, triton
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_arch_policy,
    )

    fn = getattr(importlib.import_module(_MODULES[module]), name)
    policy = iris_arch_policy(_ARCHS[arch])
    constexprs = dict(constexprs, RANK=rank, NUM_WARPS=num_warps)
    if constexprs.get("BLOCK", 0) is None:
        # Four 32-bit words a lane.
        constexprs["BLOCK"] = 4 * _TARGETS[arch][1] * num_warps
    for field, value in (
        ("PEER_PAYLOAD_LOAD_CACHE", policy.peer_payload_load),
        ("PEER_PAYLOAD_STORE_CACHE", policy.peer_payload_store),
        ("PEER_SIGNAL_STORE_CACHE", policy.peer_signal_store),
        ("WAIT_STORES", policy.wait_stores),
        ("WAIT_VMEM", policy.wait_vmem),
    ):
        if field in fn.arg_names:
            constexprs[field] = value
    constexprs = {
        key: value for key, value in constexprs.items() if key in fn.arg_names
    }
    signature = {}
    attrs = {}
    pointers = dict(_POINTERS, **_KERNEL_POINTERS.get(name, {}))
    for index, arg in enumerate(fn.arg_names):
        if arg in constexprs:
            signature[arg] = "constexpr"
        elif arg in _TUPLES:
            signature[arg] = ("i64",) * world_size
            for peer in range(world_size):
                attrs[(index, peer)] = [["tt.divisibility", 16]]
        elif arg in _INT32:
            signature[arg] = "i32"
        elif arg == "STRIDE_BLOCK_N":
            signature[arg] = "i64"
        elif re.fullmatch(r"(?:heap_base|region)_\d", arg):
            signature[arg] = "i64"
            attrs[(index,)] = [["tt.divisibility", 16]]
        else:
            signature[arg] = pointers.get(arg, "*bf16")
            attrs[(index,)] = [["tt.divisibility", 16]]
    source = gluon._runtime.GluonASTSource(
        fn, signature, constexprs=constexprs, attrs=attrs
    )
    return triton.compile(
        source,
        target=triton.backends.compiler.GPUTarget("hip", *_TARGETS[arch]),
        options={"num_warps": num_warps},
    )


def _cases():
    """Every ported K3 kernel at each of its gfx1250 launch shapes."""
    # Collection runs before _require_iris skips; any other import error fails.
    if importlib.util.find_spec("iris") is None:
        return []
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.allreduce_sharded import (
        _K3_LAUNCHES,
    )

    cases = []
    for row, (_, launch, _) in enumerate(_K3_LAUNCHES[_ARCHS["gfx1250"]]):
        for kind, name, extra in _ROW_SHARDED:
            block, num_warps, programs = (
                getattr(launch, field) for field in _LAUNCH_FIELDS[kind]
            )
            constexprs = dict(extra, BLOCK_ELEMENTS=block, NUM_PROGRAMS=programs)
            if kind == "moe_pull_scatter":
                constexprs.update(FIRST_WIDTH=3584, SECOND_WIDTH=7168)
            suffix = "-".join(f"{key}={value}" for key, value in extra.items())
            cases.append(
                pytest.param(
                    kind,
                    ("allreduce_sharded", name, num_warps, constexprs),
                    id=f"{kind}-row{row}" + (f"-{suffix}" if suffix else ""),
                )
            )
    for case_id, module, name, num_warps, constexprs in _FIXED:
        cases.append(
            pytest.param(case_id, (module, name, num_warps, constexprs), id=case_id)
        )
    return cases


_PUSHES = {
    "moe_push_gather",
    "attn_push_gather",
    "attn_side_gather",
    "moe_input_push_gather",
    "push_gather_partition",
    "attnres_push_oneshot",
}
_PULLS = {
    "moe_pull_scatter",
    "attn_pull_scatter",
    "attn_pull_scatter_published",
    "pull_gather_topk_rows",
}
# The exchange's runtime word count keeps its masked loads 32-bit wide.
_EXCHANGES = {"pull_exchange", "pull_exchange_cyclic", "pull_exchange_one_subgroup"}
_LAMPORT = {
    "attnres_lamport_twoshot",
    "moe_lamport_allreduce_topk",
    "moe_lamport_twoshot_topk",
    "moe_lamport_twoshot_shared_rs",
    "lamport_twoshot",
    "word_max",
}


@pytest.mark.parametrize("rank", (0, 7))
@pytest.mark.parametrize("kind,kernel", _cases())
def test_iris_k3_codegen_gfx1250(kind, kernel, rank, tmp_path):
    """The K3 fusions build for wave32 and publish with system-scope releases.

    Peer payloads move as plain accesses, the only non-temporal loads are
    flag and mailbox polls on their retry loops, and gathers drain their peer
    stores before the release that publishes them. Lamport mailboxes move
    whole 32-bit words, so a word's arrival is never seen half written.
    """
    module, name, num_warps, constexprs = kernel
    world_size = 4 if kind == "word_max" and rank == 0 else 8
    assembly = _compile(
        "gfx1250", module, name, num_warps, constexprs, rank, world_size
    ).asm["amdgcn"]
    (tmp_path / f"{kind}-rank{rank}.amdgcn").write_text(assembly)
    lines = assembly.splitlines()
    assert "vmcnt" not in assembly
    assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", assembly)

    loads = [line for line in lines if re.search(r"\b(global|buffer)_load_", line)]
    non_temporal = [line for line in loads if "TH_LOAD_NT" in line]
    assert all("SCOPE_SYS" in line for line in non_temporal), non_temporal
    polls = [
        index
        for index, line in enumerate(lines)
        if re.search(r"\b(global|buffer)_load_\w+\s.*SCOPE_SYS", line)
    ]
    cycles = _backedge_cycles(lines)
    assert all(
        any(start <= poll <= end for start, end in cycles) for poll in polls
    ), "a peer flag poll was hoisted out of its retry loop"
    stores = [
        index
        for index, line in enumerate(lines)
        if re.search(r"\b(global|buffer)_store_", line)
    ]
    # Plain stores reach peers; only local publication and resets keep a policy.
    plain_stores = [index for index in stores if "th:" not in lines[index]]
    releases = [
        index
        for index, line in enumerate(lines)
        if re.search(r"\bglobal_atomic_\w+.*SCOPE_SYS", line)
    ]

    if kind == "attnres_rows":
        assert not polls and not releases
        return
    assert polls, "every K3 collective polls a flag or mailbox"
    if kind in _PUSHES:
        payload = [i for i in stores if re.search(r"\bbuffer_store_b128\b", lines[i])]
        assert sum(index in plain_stores for index in payload) >= 7, payload
        assert releases, "epochs must be published with system-scope atomics"
        publish = next(index for index in releases if index > payload[0])
        last_store = max(index for index in payload if index < publish)
        assert any(
            "s_wait_storecnt 0x0" in line for line in lines[last_store:publish]
        ), "peer stores must drain before their epoch is released"
    if kind in _PULLS | _EXCHANGES:
        width = r"b128" if kind in _PULLS else r"b(?:32|64|96|128)"
        peer_loads = [
            line
            for line in loads
            if re.search(rf"\bbuffer_load_{width}\b", line) and "th:" not in line
        ]
        assert len(peer_loads) >= 8, peer_loads
        assert releases, "pulls acquire their producers through system scope"
    if kind in _LAMPORT:
        assert plain_stores, "Lamport payloads go to peers as plain stores"
        # Local inputs may load in pieces; mailbox words never move that way.
        # The shared reduce-scatter's local result rows start at a runtime
        # offset whose alignment the compiler cannot prove, on gfx950 too.
        if kind != "moe_lamport_twoshot_shared_rs":
            assert not re.search(
                r"\b(?:global|buffer)_store_(?:b8|b16|d16\w*)\b", assembly
            ), "a mailbox word was stored in pieces"
        assert not any(
            re.search(r"_load_(?:u8|u16|i8|i16|b8|b16|d16)", lines[index])
            for index in polls
        ), "a mailbox word was polled in pieces"
        resets = [lines[index] for index in stores if "th:" in lines[index]]
        assert resets and all("SCOPE_SYS" in line for line in resets), resets


@pytest.mark.parametrize("kind,kernel", _cases())
def test_iris_k3_codegen_gfx950(kind, kernel):
    """The same kernels still build for gfx950 with write-through peer stores.

    gfx950's policy keeps ".cg" peer loads and ".wt" peer stores, and its row
    gathers publish epochs with write-through stores rather than atomics.
    """
    module, name, num_warps, constexprs = kernel
    assembly = _compile("gfx950", module, name, num_warps, constexprs, 7)
    assembly = assembly.asm["amdgcn"]
    assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", assembly)
    if kind in _PUSHES - {"attnres_push_oneshot"}:
        peer_stores = re.findall(r"\bbuffer_store_dwordx4\b.*\bsc0 sc1\b", assembly)
        assert len(peer_stores) >= 7, peer_stores
        assert not re.search(r"\bglobal_atomic_swap\b", assembly)
        assert re.search(r"\bglobal_store_dword\b.*\bsc0 sc1\b", assembly)
    if kind in ("moe_pull_scatter", "attn_pull_scatter"):
        peer_loads = re.findall(r"\bbuffer_load_dwordx4\b.*\bnt\b", assembly)
        assert len(peer_loads) >= 8, peer_loads


def test_pull_exchange_decode_input_capacity():
    """Only the record return can use the extra capacity after the query gather."""
    from types import SimpleNamespace

    import torch
    from tokenspeed_kernel.ops.communication._iris.pull_exchange import IrisPullExchange

    exchange = object.__new__(IrisPullExchange)
    exchange.peers = SimpleNamespace(world_size=8)
    exchange.buffer = torch.empty(4096, dtype=torch.int32, device="cpu")
    exchange._input_capacity = exchange.max_bytes
    assert not exchange._cyclic_share(96 * 3776, 3776)
    assert exchange.reserve_record_input(2048) is exchange.buffer
    assert exchange.reserve_record_input(2048) is exchange.buffer
    assert exchange.input(2048).data_ptr() == exchange.buffer.data_ptr()
    assert exchange.input(2049) is None
    assert exchange.max_bytes == 16384
    for invalid in (0, 4096, exchange.max_bytes):
        with pytest.raises(ValueError):
            exchange.reserve_record_input(invalid)
    assert exchange.input_capacity == 2048


def test_pull_exchange_cyclic_peer_order():
    """Verify the six-row dispatch boundary and both record widths."""
    from types import SimpleNamespace

    import torch
    from tokenspeed_kernel.ops.communication._iris.pull_exchange import IrisPullExchange

    exchange = object.__new__(IrisPullExchange)
    exchange.peers = SimpleNamespace(world_size=8)
    exchange.buffer = torch.empty(288 * 8 * 3084, dtype=torch.int32, device="cpu")
    exchange._input_capacity = exchange.max_bytes
    exchange.reserve_record_input(288 * (2048 * 4 + 12 * 576 * 2))
    for width in (2048 + 12 * 576 // 4, 12 * (512 // 2 + 1)):
        for rows in range(1, 301):
            expected = rows in range(96, 289, 6)
            assert exchange._cyclic_share(rows * width, width) == expected
            assert not exchange._cyclic_share(rows * width - 1, width)
    exchange.peers.world_size = 4
    assert not exchange._cyclic_share(96 * 3084, 3084)
