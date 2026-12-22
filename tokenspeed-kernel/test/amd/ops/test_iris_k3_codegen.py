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
from iris_dist_utils import require_iris
from tokenspeed_kernel.platform import ArchVersion, current_platform
from utils import storecnt_zero_before_barrier, vmcnt_zero_before_barrier

pytestmark = pytest.mark.skipif(
    not current_platform().is_amd, reason="Iris requires AMD ROCm"
)

_TARGETS = {"gfx1250": ("gfx1250", 32), "gfx950": ("gfx950", 64)}
_ARCHS = {"gfx1250": ArchVersion(12, 5), "gfx950": ArchVersion(9, 5)}


@pytest.fixture(autouse=True)
def _require_iris():
    require_iris()


@pytest.mark.parametrize("target,limit", [("gfx950", 16384), ("gfx1250", 8192)])
def test_sharded_capacity_matches_launch_table(monkeypatch, target, limit):
    from dataclasses import replace

    import torch
    from tokenspeed_kernel.ops.communication._iris.kimi_k3 import (
        allreduce_sharded as sharded,
    )

    platform = replace(current_platform(), arch_version=_ARCHS[target])
    monkeypatch.setattr(sharded, "current_platform", lambda: platform)
    validate = sharded.IrisAllReduceShardedState.validate_capacity
    for rows in (256, 264, 1024, 1032, 4096, 7680, 8192, 8200, 16384):
        capacity = rows * (7168 + 3584)
        if rows > limit:
            with pytest.raises(ValueError):
                validate(rows, 8, torch.bfloat16, capacity)
            continue
        validate(rows, 8, torch.bfloat16, capacity)
        launch = sharded.k3_launch_config(rows)
        if target == "gfx1250":
            assert launch.reduce_programs == (
                48 if rows <= 256 else 84 if rows <= 1024 else 192
            )
            assert not sharded.k3_fuses_mix(rows, 1)
        else:
            assert sharded.k3_fuses_mix(rows, 6) == (rows < 1024 or rows >= 4096)
            assert sharded.k3_fuses_mix(rows, 8) == (rows >= 7680)
            assert not sharded.k3_fuses_mix(rows, 9)
    with pytest.raises(ValueError):
        validate(limit, 8, torch.bfloat16, limit * (7168 + 3584) - 1)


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
        {"WORLD": 8, "ITERS": 2},
    ),
    (
        "pull_exchange_one_iter",
        "pull_exchange",
        "_iris_pull_exchange",
        2,
        {"WORLD": 8, "ITERS": 1},
    ),
    (
        "pull_exchange_one_subgroup",
        "pull_exchange",
        "_iris_pull_exchange",
        1,
        {"WORLD": 8, "ITERS": 1},
    ),
    (
        "pull_combine_records",
        "pull_exchange",
        "_iris_pull_combine_records",
        4,
        {"WORLD": 8, "WORDS": 288, "BLOCK": 512, "MIN_NORMAL": 1.1754943508222875e-38},
    ),
    *[
        (
            f"pull_combine_k31_{warps}",
            "pull_exchange",
            "_iris_pull_combine_records",
            warps,
            {
                "WORLD": 8,
                "WORDS": 256,
                "BLOCK": 256,
                "MIN_NORMAL": 1.1754943508222875e-38,
            },
        )
        for warps in (1, 4)
    ],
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
    "M",
    "prefix_stride",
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
        ("PUBLISH_WITH_RELEASE", policy.publish_with_release),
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
        elif arg == "eps":
            signature[arg] = "fp32"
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
        options={
            "num_warps": num_warps,
            "enable_fp_fusion": name != "_iris_pull_combine_records",
        },
    )


def _cases(target):
    """Keep cross-target coverage and include each native launch shape once."""
    # Collection runs before _require_iris skips; any other import error fails.
    if importlib.util.find_spec("iris") is None:
        return []
    from tokenspeed_kernel.ops.communication._iris.kimi_k3.allreduce_sharded import (
        _K3_LAUNCHES,
    )

    cases = []
    arches = ("gfx1250",) if target == "gfx1250" else ("gfx1250", "gfx950")
    launches = dict.fromkeys(
        launch for arch in arches for _, launch, _ in _K3_LAUNCHES[_ARCHS[arch]]
    )
    for row, launch in enumerate(launches):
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
_EXCHANGES = {kind for kind, module, *_ in _FIXED if module == "pull_exchange"}
_LAMPORT = {
    "attnres_lamport_twoshot",
    "moe_lamport_allreduce_topk",
    "moe_lamport_twoshot_topk",
    "moe_lamport_twoshot_shared_rs",
    "lamport_twoshot",
    "word_max",
}


@pytest.mark.parametrize("rank", (0, 7))
@pytest.mark.parametrize("kind,kernel", _cases("gfx1250"))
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
    if kind in _PUSHES | {"pull_gather_topk_rows"} and num_warps > 1:
        publications = storecnt_zero_before_barrier(
            assembly, name, r"\bglobal_atomic_swap_b32\b.*SCOPE_SYS"
        )
        assert publications and all(
            waited for _, waited, _ in publications
        ), publications
    if kind in _PUSHES:
        # AttnRes also writes the local output after the peer rendezvous.
        publish = next(i for i in releases if "atomic_swap" in lines[i])
        payload = [
            i
            for i in plain_stores
            if i < publish and re.search(r"\bbuffer_store_b128\b", lines[i])
        ]
        assert len(payload) >= 7, payload
    if kind in _PULLS | _EXCHANGES:
        width = r"b128" if kind in _PULLS else r"b(?:32|64|96|128)"
        # Prefill first loads its own slots and lengths to publish them.
        # Only loads after the ready poll can be reads of peer payloads.
        peer_loads = [
            i
            for i, line in enumerate(lines)
            if i > polls[0]
            and re.search(rf"\bbuffer_load_{width}\b", line)
            and "th:" not in line
        ]
        assert len(peer_loads) >= 8, peer_loads
        assert releases, "pulls acquire their producers through system scope"
        if kind in _EXCHANGES or kind in {
            "moe_pull_scatter",
            "attn_pull_scatter",
            "pull_gather_topk_rows",
        }:
            first_read = peer_loads[0]
            # LLVM lowers a system acquire to a system atomic followed by
            # invalidation of the shader engine's cache, not a SYS invalidate.
            assert any(
                polls[0] < atomic < first_read
                and any("global_inv" in line for line in lines[atomic:first_read])
                for atomic in releases
            ), "ready polling needs an acquire before ordinary peer loads"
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


@pytest.mark.parametrize("kind,kernel", _cases("gfx950"))
def test_iris_k3_codegen_gfx950(kind, kernel):
    """The same kernels still build for gfx950 with write-through peer stores.

    gfx950's policy keeps ".cg" peer loads and ".wt" peer stores, and its row
    gathers publish epochs with write-through stores rather than atomics.
    """
    module, name, num_warps, constexprs = kernel
    assembly = _compile("gfx950", module, name, num_warps, constexprs, 7)
    assembly = assembly.asm["amdgcn"]
    assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", assembly)
    if kind in {"attnres_push_oneshot", "pull_gather_topk_rows"}:
        publications = vmcnt_zero_before_barrier(
            assembly, name, r"\bglobal_atomic_swap\b.*\bsc1\b"
        )
        assert publications and all(
            waited for _, waited, _ in publications
        ), publications
    if kind in _PUSHES - {"attnres_push_oneshot"}:
        peer_stores = re.findall(r"\bbuffer_store_dwordx4\b.*\bsc0 sc1\b", assembly)
        assert len(peer_stores) >= 7, peer_stores
        assert not re.search(r"\bglobal_atomic_swap\b", assembly)
        flags = vmcnt_zero_before_barrier(
            assembly, name, r"\bglobal_store_dword\b.*\bsc0 sc1\b"
        )
        assert flags and all(waited for _, waited, _ in flags), flags
    if kind in ("moe_pull_scatter", "attn_pull_scatter"):
        peer_loads = re.findall(r"\bbuffer_load_dwordx4\b.*\bnt\b", assembly)
        assert len(peer_loads) >= 8, peer_loads
