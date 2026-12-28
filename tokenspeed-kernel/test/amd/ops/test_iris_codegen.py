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

"""Compile an Iris collective without launching it to check its cache policy."""

import re

import pytest
from iris_dist_utils import require_iris
from tokenspeed_kernel.platform import ArchVersion, current_platform

pytestmark = pytest.mark.skipif(
    not current_platform().is_amd, reason="Iris requires AMD ROCm"
)

_ARCH_VERSIONS = {"gfx950": ArchVersion(9, 5), "gfx1250": ArchVersion(12, 5)}

# Codegen cross-compiles for an explicit target, so any AMD host checks both.
_ARCHS = ("gfx950", "gfx1250")


@pytest.fixture(autouse=True)
def _require_iris():
    require_iris()


def _compile_allgather_columns(arch_name, world_size, input_published):
    """Compile the column all-gather for ``arch_name`` without launching.

    The kernel stores barrier epochs into peer memory in both cases. With
    input_published=False it also publishes the input before the barrier.
    """
    from tokenspeed_kernel._triton import gluon, triton
    from tokenspeed_kernel.ops.communication._iris import all_gather as ag
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_arch_policy,
    )

    policy = iris_arch_policy(_ARCH_VERSIONS[arch_name])
    subgroup_size = triton.backends.amd.compiler.HIPOptions(arch=arch_name).warp_size
    fn = ag.iris_pull_allgather_columns
    pointers = ("input_ptr", "input_sym_ptr", "output_ptr", "ready_flags")
    signature = {name: "*bf16" for name in pointers[:3]}
    signature.update({"ready_flags": "*i32", "heaps": ("i64",) * 8})
    signature["LOCAL_WORDS"] = "i32"
    constexprs = {
        "RANK": 0,
        "WORLD_SIZE": world_size,
        "LOCAL_HIDDEN_WORDS": 256,
        "TOTAL_HIDDEN_WORDS": world_size * 256,
        "BLOCK_WORDS": 4 * subgroup_size,
        "NUM_WARPS": 1,
        "WORDS_PER_LANE": 4,
        "INPUT_PUBLISHED": input_published,
        "PEER_PAYLOAD_LOAD_CACHE": policy.peer_payload_load,
        "PEER_SIGNAL_STORE_CACHE": policy.peer_signal_store,
    }
    signature.update({name: "constexpr" for name in constexprs})
    attrs = {
        (index,): [["tt.divisibility", 16]]
        for index, name in enumerate(fn.arg_names)
        if name in pointers
    }
    source = gluon._runtime.GluonASTSource(
        fn, signature, constexprs=constexprs, attrs=attrs
    )
    return triton.compile(
        source,
        target=triton.backends.compiler.GPUTarget("hip", arch_name, subgroup_size),
        options={"num_warps": 1},
    )


_LOAD = re.compile(r"\b(?:global|buffer)_load_(\w+)")
# Flags are 32-bit; the BF16 payload is always loaded in wider words.
_FLAG_WIDTHS = ("dword", "b32")


def _policy(line):
    """Return the cache-policy fields of a memory instruction."""
    return " ".join(re.findall(r"\b(?:sc0|sc1|nt|th:\w+|scope:\w+)\b", line))


def _seeds_atomic_expansion(lines, index):
    """Return whether the load at ``index`` seeds an expanded atomic.

    LLVM may expand an atomic RMW into a compare-and-swap loop, which opens
    with a plain load of the current value; that load falls through into the
    loop header LLVM names ``%atomicrmw.start``.
    """
    for line in lines[index + 1 :]:
        if re.match(r"^\.LBB\w+:", line):
            return "%atomicrmw.start" in line
    return False


def _backedge_cycles(lines):
    """Return the line spans that a backward branch closes."""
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


# gfx12 spells the cache policy as th:/scope: fields, gfx9 as sc0/sc1/nt bits.
_ISA = {
    "gfx950": {
        "flag_load": "sc0 sc1",
        "payload_loads": {"", "nt"},
        "flag_store": (r"\bglobal_store_dword\s", "sc0 sc1"),
        "system": r"\bsc1\b",
    },
    "gfx1250": {
        "flag_load": "th:TH_LOAD_NT scope:SCOPE_SYS",
        "payload_loads": {""},
        "flag_store": (r"\bglobal_store_b32\b", ""),
        "system": r"\bSCOPE_SYS\b",
    },
}


@pytest.mark.parametrize("input_published", (True, False))
@pytest.mark.parametrize("world_size", (4, 8))
@pytest.mark.parametrize("arch", _ARCHS)
def test_iris_arch_policy_codegen(arch, world_size, input_published, tmp_path):
    """Peer accesses carry their architecture's IrisArchPolicy.

    gfx950 reads peer data non-temporally and writes peer barrier epochs
    write-through. On gfx1250 both carry no cache policy. Flag polls and epoch
    atomics are system-scoped everywhere, and each poll stays on its retry loop.
    The pull all-reduce reads the same table and shares the barrier helper, so
    one kernel demonstrates the policy.
    """
    isa = _ISA[arch]
    kernel = _compile_allgather_columns(arch, world_size, input_published)
    assembly = kernel.asm["amdgcn"]
    (tmp_path / f"{arch}-allgather-columns.amdgcn").write_text(assembly)
    lines = assembly.splitlines()

    loads = [
        (index, match[1])
        for index, line in enumerate(lines)
        if (match := _LOAD.search(line)) and not _seeds_atomic_expansion(lines, index)
    ]
    polls = [index for index, width in loads if width in _FLAG_WIDTHS]
    payload = [lines[index] for index, width in loads if width not in _FLAG_WIDTHS]
    assert len(polls) == 2, [lines[index] for index in polls]
    assert all(_policy(lines[index]) == isa["flag_load"] for index in polls)
    assert all(_policy(line) in isa["payload_loads"] for line in payload), payload
    if arch == "gfx950":
        assert any(_policy(line) == "nt" for line in payload), payload

    cycles = _backedge_cycles(lines)
    assert all(
        any(start <= poll <= end for start, end in cycles) for poll in polls
    ), "a peer flag poll was hoisted out of its retry loop"

    store, store_policy = isa["flag_store"]
    stores = [line for line in lines if re.search(store, line)]
    assert stores
    assert all(_policy(line) == store_policy for line in stores), stores
    atomics = [line for line in lines if re.search(r"\bglobal_atomic_", line)]
    assert atomics
    assert all(re.search(isa["system"], line) for line in atomics), atomics

    assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", assembly)


@pytest.mark.skipif(not current_platform().is_cdna4, reason="gfx950 codegen")
@pytest.mark.parametrize("exit_barrier", [False, True])
@pytest.mark.parametrize("rank_ordered", [False, True])
def test_iris_pull_twoshot_stores_reach_l2_before_release(exit_barrier, rank_ordered):
    """Every subgroup's partition stores reach L2 before the readiness release.

    All eight subgroups store the reduced partition, and one thread runs the
    release. Compile without launching and check that, on every path, each
    subgroup runs s_waitcnt vmcnt(0) before the barrier preceding the entry
    and partition releases, as the compiler emits ahead of a release atomic.
    """
    from tokenspeed_kernel._triton import gl, gluon, triton
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        iris_arch_policy,
        iris_pull_twoshot,
    )
    from utils import vmcnt_zero_before_barrier

    policy = iris_arch_policy(ArchVersion(9, 5))
    fn = iris_pull_twoshot
    pointers = ("input_sym_ptr", "scratch_sym_ptr", "output_ptr", "ready_flags")
    signature = {name: "*bf16" for name in pointers[:3]}
    signature["ready_flags"] = "*i32"
    signature.update({f"heap_base_{peer}": "i64" for peer in range(8)})
    signature.update({"PARTITION_WORDS": "i32", "NUM_PROGRAMS": "i32"})
    signature["NUM_TILES"] = "i32"
    constexprs = {
        "RANK": 3,
        "WORLD_SIZE": 8,
        "BLOCK_WORDS": 128,
        "NUM_WARPS": 8,
        "WORDS_PER_LANE": 2,
        "ELEMENT_DTYPE": gl.bfloat16,
        "ELEMENTS_PER_WORD": 4,
        "EXIT_BARRIER": exit_barrier,
        "RANK_ORDERED": rank_ordered,
        "PEER_PAYLOAD_LOAD_CACHE": policy.peer_payload_load,
        "PEER_SIGNAL_STORE_CACHE": policy.peer_signal_store,
        "residual": None,
        "post": None,
        "comb": None,
        "HIDDEN_WORDS": 0,
        "HC_POST": False,
    }
    signature.update({name: "constexpr" for name in constexprs})
    attrs = {
        (index,): [["tt.divisibility", 16]]
        for index, name in enumerate(fn.arg_names)
        if name in pointers
    }
    source = gluon._runtime.GluonASTSource(
        fn, signature, constexprs=constexprs, attrs=attrs
    )
    kernel = triton.compile(
        source,
        target=triton.backends.compiler.GPUTarget("hip", "gfx950", 64),
        options={"num_warps": 8},
    )
    releases = vmcnt_zero_before_barrier(
        kernel.asm["amdgcn"], "iris_pull_twoshot", r"\bglobal_atomic_add\b.*sc0 sc1"
    )
    # The exit release only reports returned peer reads, so it needs a barrier
    # after them; its local output stores need not reach L2.
    assert len(releases) == 2 + exit_barrier, releases
    assert all(waited for _, waited, _ in releases[:2]), releases
    assert all(barrier for _, _, barrier in releases), releases


@pytest.mark.skipif(not current_platform().is_cdna4, reason="gfx950 codegen")
def test_iris_staged_oneshot_stores_reach_l2_before_release():
    """Every subgroup's staged input reaches L2 before the readiness release.

    All four subgroups stage part of the block's input, and one thread runs
    the release. Compile without launching and check that, on every path,
    each subgroup runs s_waitcnt vmcnt(0) before the barrier preceding the
    release, as the compiler emits ahead of a release atomic.
    """
    from tokenspeed_kernel._triton import triton
    from tokenspeed_kernel.ops.communication._iris.all_reduce import (
        StagedPullOneShot,
        iris_arch_policy,
        iris_pull_oneshot_staged,
    )
    from utils import vmcnt_zero_before_barrier

    fn = iris_pull_oneshot_staged
    pointers = ("input_ptr", "input_sym_ptr", "output_ptr", "ready_flags")
    signature = {name: "*bf16" for name in pointers[:3]}
    signature.update(ready_flags="*i32", heap_bases="*i64", NUMEL="i32")
    constexprs = {
        "RANK": 1,
        "WORLD_SIZE": 4,
        "BLOCK_SIZE": StagedPullOneShot.BLOCK_SIZE,
        "SLOT_STRIDE": 1 << 20,
        "NUM_SLOTS": StagedPullOneShot.INPUT_SLOTS,
        "PEER_PAYLOAD_LOAD_CACHE": iris_arch_policy(
            ArchVersion(9, 5)
        ).peer_payload_load,
    }
    signature.update({name: "constexpr" for name in constexprs})
    attrs = {
        (index,): [["tt.divisibility", 16]]
        for index, name in enumerate(fn.arg_names)
        if name in pointers
    }
    kernel = triton.compile(
        triton.compiler.ASTSource(fn, signature, constexprs=constexprs, attrs=attrs),
        target=triton.backends.compiler.GPUTarget("hip", "gfx950", 64),
        options={"num_warps": StagedPullOneShot.NUM_SUBGROUPS},
    )
    releases = vmcnt_zero_before_barrier(
        kernel.asm["amdgcn"], fn.fn.__name__, r"\bglobal_atomic_swap\b.*\bsc1\b"
    )
    assert len(releases) == 1, releases
    assert releases[0][1], releases


@pytest.mark.skipif(not current_platform().is_cdna4, reason="gfx950 codegen")
def test_iris_allgather_rmsnorm_mxfp4_stores_reach_l2_before_release():
    """Every subgroup's staged shard reaches L2 before the readiness release.

    At TP4 the 1024-feature shard spans two of the eight subgroups, and one
    thread runs the release. Compile without launching and check that, on
    every path, each subgroup runs s_waitcnt vmcnt(0) before the barrier
    preceding the release, as the compiler emits ahead of a release atomic.
    The later completion release only reports returned peer reads, so it
    needs just a barrier after them.
    """
    from tokenspeed_kernel._triton import gluon, triton
    from tokenspeed_kernel.ops.communication._iris.all_gather import (
        iris_fused_pull_allgather_rmsnorm_mxfp4 as fn,
    )
    from utils import vmcnt_zero_before_barrier

    pointers = ("local_input", "symmetric_input", "weight", "ready_flags")
    signature = {name: "*bf16" for name in pointers[:3]}
    signature.update(packed_output="*u8", scale_output="*u8", ready_flags="*i32")
    signature.update(heaps=("i64",) * 4)
    signature.update(scale_stride_linear="i32", scale_stride_mblock="i32")
    constexprs = {
        "rank": 1,
        "local_width": 1024,
        "total_width": 4096,
        "eps": 1e-6,
        "weight_offset": 1.0,
        "block_k": 4096,
        "input_published": False,
        "num_warps": 8,
    }
    signature.update({name: "constexpr" for name in constexprs})
    signature = {name: signature[name] for name in fn.arg_names}
    attrs = {
        (index,): [["tt.divisibility", 16]]
        for index, name in enumerate(fn.arg_names)
        if name in pointers or name.endswith("output")
    }
    kernel = triton.compile(
        gluon._runtime.GluonASTSource(
            fn, signature, constexprs=constexprs, attrs=attrs
        ),
        target=triton.backends.compiler.GPUTarget("hip", "gfx950", 64),
        options={"num_warps": 8},
    )
    releases = vmcnt_zero_before_barrier(
        kernel.asm["amdgcn"], fn.fn.__name__, r"\bglobal_atomic_add\b.*sc0 sc1"
    )
    assert len(releases) == 2, releases
    assert releases[0][1], releases
    assert releases[1][2], releases


@pytest.mark.parametrize("world_size", (2, 4, 8))
def test_iris_lamport_codegen_gfx1250(world_size, tmp_path):
    """Each lane moves two 16-byte packs, and every peer read retries.

    Publication goes to peers with plain stores, which reach the fabric an order
    of magnitude faster than write-through ones on gfx1250. Only the local
    sentinel reset keeps its cache bypass.
    """
    from tokenspeed_kernel._triton import gluon, triton
    from tokenspeed_kernel.ops.communication._iris import all_reduce as ar

    policy = ar.iris_arch_policy(_ARCH_VERSIONS["gfx1250"])
    fn = ar.iris_lamport_allreduce
    signature = {
        name: "*i32" if name == "epochs" else "*bf16" for name in fn.arg_names[:4]
    }
    signature.update({name: "i64" for name in fn.arg_names[4:12]})
    signature["TOTAL_ELEMENTS"] = "i32"
    source = gluon._runtime.GluonASTSource(
        fn,
        signature,
        constexprs={
            "RANK": world_size - 1,
            "WORLD_SIZE": world_size,
            "MAX_ELEMENTS": 6 * 10752,
            "NUM_STAGES": ar.ProducerLamport.NUM_STAGES,
            "PEER_SIGNAL_STORE_CACHE": policy.peer_signal_store,
        },
        attrs={(index,): [["tt.divisibility", 16]] for index in range(13)},
    )
    kernel = triton.compile(
        source,
        target=triton.backends.compiler.GPUTarget("hip", "gfx1250", 32),
        options={"num_warps": ar.ProducerLamport.NUM_SUBGROUPS},
    )
    assembly = kernel.asm["amdgcn"]
    (tmp_path / f"lamport-ws{world_size}.amdgcn").write_text(assembly)
    lines = assembly.splitlines()

    peer_reads = 2 * (world_size - 1)
    polls = [
        index
        for index, line in enumerate(lines)
        if re.search(r"\bbuffer_load_b128\s.*SCOPE_SYS", line)
    ]
    assert len(polls) == peer_reads
    cycles = _backedge_cycles(lines)
    assert any(
        all(start <= poll <= end for poll in polls) for start, end in cycles
    ), "every peer read must execute again on a retry"
    stores = [line for line in lines if re.search(r"\bbuffer_store_", line)]
    assert all("buffer_store_b128" in line for line in stores), stores
    resets = [line for line in stores if "th:" in line]
    assert len(resets) == peer_reads
    assert all("SCOPE_SYS" in line for line in resets), resets
    # Peer publications plus this rank's output.
    assert len(stores) - len(resets) == peer_reads + 2
    assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", assembly)


@pytest.mark.parametrize("arch_name", _ARCHS)
@pytest.mark.parametrize("world_size", [4, 8])
def test_allgather_columns_issues_every_peer_load_before_a_store(arch_name, world_size):
    """The column all-gather has every peer read in flight before it stores.

    Storing each peer's words right after reading them would serialize the
    remote reads: the compiler must assume a store may alias a later peer's
    buffer, so a load-store pair per peer waits for every read in turn.
    """
    kernel = _compile_allgather_columns(arch_name, world_size, input_published=True)
    # With the input published, every payload load is a peer read of the copy
    # loop. LLVM may rotate the loop so its stores come first in the text, so
    # require one run of all of them that no payload store interrupts.
    longest = run = total = 0
    for line in kernel.asm["amdgcn"].splitlines():
        line = line.strip()
        if re.match(r"(?:global|buffer)_store_", line):
            if not line.split()[0].endswith(_FLAG_WIDTHS):
                run = 0
        elif (match := _LOAD.search(line)) and match[1] not in _FLAG_WIDTHS:
            run += 1
            total += 1
            longest = max(longest, run)
    assert total >= world_size and longest == total, (longest, total)
