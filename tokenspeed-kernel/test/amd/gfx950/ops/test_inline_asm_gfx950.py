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

"""Offline gfx950 compile of the kernels that contain inline asm: the gate.

The compiler places wait states and keeps values out of written registers
only for code it can see, and it does not see inside an inline asm block. So
inline asm is allowed only where no compiler-visible operation exists, and
every compiled variant here is checked for:

- asm blocks from a helper not listed in ``INLINE_ASM`` (each entry states
  why no compiler-visible operation serves and what would retire it), and a
  listed helper without an ``# asm:`` reason at its source;
- asm templates that write a register they do not declare (including the
  implicit SCC and VCC), or an output that is not early clobber before the
  template's last input read;
- asm instructions reading an MFMA result, a transcendental result or a
  VALU-written SGPR inside the producer's hazard window.

Compiles without a GPU, at 8 rows and at 16 where a 16-row launch compiles a
different variant (the few-row GEMV at 4, the largest row count it serves).
The Muse Spark monokernels compile through their own launchers, at the row
counts serving launches (1, 8 and 16 target rows; the DFlash2 draft's 8 and
16, its head's 7 and 14). The GLM-5.3 launches compile at 12.
Inline asm that existed before this gate is listed separately in
``INLINE_ASM_ON_MAIN``.
"""

import importlib
import inspect
import re
import sys
from functools import cache
from pathlib import Path

import pytest
import torch
from asm_checks import (
    inline_asm_helpers,
    inline_asm_input_hazards,
    inline_asm_templates,
    undeclared_asm_writes,
)
from test_iris_muse_spark import _compile_gfx950
from tokenspeed_kernel.platform import ArchVersion
from utils import is_cdna4

# The cases compile gfx950 Gluon kernels from the AMD kernel package and Iris,
# which other platforms' runners do not install.
pytestmark = pytest.mark.skipif(not is_cdna4(), reason="gfx950 inline asm checks")

sys.path.insert(0, str(Path(__file__).resolve().parent / "monokernel"))


def _peer_signal_store():
    from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_arch_policy

    return iris_arch_policy(ArchVersion(9, 5)).peer_signal_store


def _sched_options():
    from tokenspeed_kernel_amd._extern import extern_compile_options

    return extern_compile_options()


# ---------------------------------------------------------------------------
# The kernels, as their launches compile them
# ---------------------------------------------------------------------------


# The attention shapes of one TP8 rank: 16 query heads over 2 KV heads of 64,
# FP8 pages of 64 tokens, 8 verify positions per request.
_ATTENTION = dict(
    Q_STRIDE_B=1024,
    Q_STRIDE_H=64,
    Q_STRIDE_D=1,
    SM_SCALE=0.125 * 1.4426950408889634,
    PAGE_TABLE_STRIDE=4096,
    PAGE_SIZE=64,
    MAX_SEQLEN_Q=8,
    NUM_Q_HEADS=16,
    NUM_KV_HEADS=2,
    HEAD_DIM=64,
    BLOCK_M=64,
    BLOCK_N=64,
    NUM_WARPS=4,
    IS_FP8=True,
    NUM_STAGES=2,
)
_ATTENTION_POINTERS = {
    "q_ptr": "*fp8e4nv",
    "k_cache_ptr": "*fp8e4nv",
    "v_cache_ptr": "*fp8e4nv",
    "page_table_ptr": "*i32",
    "cache_seqlens_ptr": "*i32",
    "mid_o_ptr": "*fp32",
    "mid_lse_ptr": "*fp32",
}


def _mha_decode_sliding_split():
    # Muse's 2048-token sliding window: 8 splits merged by the last arriver.
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.decode import (
        _mha_decode_sliding_split_atomic as fn,
    )

    types = dict(
        _ATTENTION_POINTERS,
        out_ptr="*bf16",
        sink_ptr="*fp8e4nv",
        counters_ptr="*i32",
        gate_ptr="*bf16",
        gate_stride="i32",
    )
    constexprs = dict(
        _ATTENTION, NUM_KV_SPLITS=8, WINDOW_LEFT=2047, HAS_SINK=False, GATE_EPS=1e-6,
        HAS_GATE=True, UNIFORM_ROWS=False,
    )  # fmt: skip
    return _compile_gfx950(fn, types, constexprs, 4, options=_sched_options())


def _mha_decode_split():
    # Full attention split over the KV pages; the reduce kernel merges.
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.decode import (
        gluon_mha_decode_gfx950 as fn,
    )

    constexprs = dict(
        _ATTENTION,
        NUM_KV_SPLITS=8,
        IS_SLIDING=False,
        WINDOW_LEFT=-1,
        UNIFORM_ROWS=False,
    )
    return _compile_gfx950(fn, _ATTENTION_POINTERS, constexprs, 4, (), _sched_options())


def _mha_decode_balanced():
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.decode import (
        gluon_mha_decode_balanced_gfx950 as fn,
    )

    types = dict(_ATTENTION_POINTERS, num_requests="i32", schedule_ptr="*i32")
    return _compile_gfx950(
        fn, types, dict(_ATTENTION), 4, ("num_requests",), _sched_options()
    )


def _sliding_tail(rows):
    from tokenspeed_kernel.ops.communication._iris.muse_spark.attntail import (
        iris_fused_sliding_attention_twoshot_muse_attntail as fn,
    )

    types = dict(
        _ATTENTION_POINTERS,
        counters_ptr="*i32",
        gate_ptr="*bf16",
        gate_stride="i32",
        weight_ptr="*bf16",
        att_buffer="*bf16",
        epochs="*i32",
        region="*bf16",
        rs_peers=("i64",) * 8,
        sums="*i64",
        sums_peers=("i64",) * 8,
        stream_ptr="*fp32",
        post_weight_ptr="*bf16",
        alpha_ptr="*fp32",
        beta_ptr="*fp32",
        pre_weight_ptr="*bf16",
        out_stream_ptr="*fp32",
        pre_fp32_ptr="*fp32",
        pre_bf16_ptr="*bf16",
        rows="i32",
    )
    constexprs = dict(_ATTENTION)
    constexprs.pop("NUM_WARPS")
    constexprs.update(
        NUM_KV_SPLITS=8,
        WINDOW_LEFT=2047,
        NUM_REQUESTS=rows // 8,
        WIDTH=8192,
        RANK=5,
        WORLD_SIZE=8,
        MAX_SHARD_ELEMENTS=16 * 1024,
        MAX_ROWS=16,
        PARTS=8 if rows <= 8 else 4,
        GATE_EPS=1e-6,
        POST_EPS=1e-6,
        POST_WEIGHT_OFFSET=1.0,
        PRE_EPS=1e-6,
        PRE_WEIGHT_OFFSET=1.0,
        POST_HAS_WEIGHT=True,
        RESERVED_LDS=128 * 1024,
        PEER_SIGNAL_STORE_CACHE=_peer_signal_store(),
    )
    return _compile_gfx950(
        fn, types, constexprs, 4, ("rows", "gate_stride"), _sched_options()
    )


def _attntail_lamport():
    from tokenspeed_kernel.ops.communication._iris.muse_spark.attntail import (
        iris_fused_lamport_allreduce_muse_attntail as fn,
    )

    types = {
        "branch_ptr": "*bf16",
        "mailbox_ptr": "*bf16",
        "stream_ptr": "*fp32",
        "post_weight_ptr": "*bf16",
        "alpha_ptr": "*fp32",
        "beta_ptr": "*fp32",
        "pre_weight_ptr": "*bf16",
        "out_stream_ptr": "*fp32",
        "pre_fp32_ptr": "*fp32",
        "pre_bf16_ptr": "*bf16",
        "epochs": "*i32",
        "heaps": ("i64",) * 8,
    }
    constexprs = dict(
        RANK=5,
        WORLD_SIZE=8,
        WIDTH=8192,
        MAX_ROWS=26,
        POST_EPS=1e-6,
        POST_WEIGHT_OFFSET=1.0,
        PRE_EPS=1e-6,
        PRE_WEIGHT_OFFSET=1.0,
        POST_HAS_WEIGHT=True,
        SENDERS=8,
        ROTATE_PEERS=False,
        ELEMENTS_PER_THREAD=8,
        NUM_WARPS=16,
        PEER_SIGNAL_STORE_CACHE=_peer_signal_store(),
    )
    return _compile_gfx950(fn, types, constexprs, 16)


def _routed_lamport():
    from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_arch_policy
    from tokenspeed_kernel.ops.communication._iris.muse_spark.routed_moe import (
        iris_fused_lamport_allreduce_routed_rmsnorm_sum as fn,
    )

    policy = iris_arch_policy(ArchVersion(9, 5))
    types = {
        "routes": "*bf16",
        "route_map": "*i32",
        "route_weights": "*fp32",
        "norm_weight": "*bf16",
        "output": "*bf16",
        "region": "*bf16",
        "epochs": "*i32",
        "regions": ("i64",) * 8,
        "row_stride": "i32",
    }
    constexprs = dict(
        RANK=5,
        WIDTH=4096,
        EPS=1e-5,
        MAX_ELEMENTS=43 * 4096,
        PORTABLE_MATH=False,
        PEER_SIGNAL_STORE_CACHE=policy.peer_signal_store,
        WAIT_STORES=policy.wait_stores,
    )
    return _compile_gfx950(fn, types, constexprs, 1)


def _residual_rmsnorm(moe_combine_fp8: bool):
    # The plain all-reduce + RMSNorm passes placeholders for the unread MoE
    # and FP8 operands, as its launcher does; the other variant finalizes a
    # MoE layer's deferred routes and also writes the FP8 group codes.
    from tokenspeed_kernel.ops.communication._iris.all_reduce import iris_arch_policy
    from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
        iris_lamport_residual_rmsnorm as fn,
    )

    policy = iris_arch_policy(ArchVersion(9, 5))
    types = {
        "input_ptr": "*bf16",
        "residual_ptr": "*bf16",
        "weight_ptr": "*bf16",
        "norm_out_ptr": "*bf16",
        "residual_out_ptr": "*bf16",
        "scatter_ptr": "*bf16",
        "gather_ptr": "*bf16",
        "heaps": ("i64",) * 8,
        "rows": "i32",
        "route_weights_ptr": "*fp32" if moe_combine_fp8 else "*bf16",
        "shared_ptr": "*bf16",
        "fp8_out_ptr": "*fp8e4nv" if moe_combine_fp8 else "*bf16",
        "fp8_scales_ptr": "*fp32" if moe_combine_fp8 else "*bf16",
    }
    constexprs = dict(
        RANK=5,
        WIDTH=8192,
        MAX_LOCAL_ROWS=16,
        EPS=1e-6,
        CHUNKS=8,
        ELEMENTS_PER_THREAD=8,
        NUM_WARPS=16,
        PEER_SIGNAL_STORE_CACHE=policy.peer_signal_store,
        WAIT_STORES=policy.wait_stores,
        MOE_COMBINE=moe_combine_fp8,
        TOP_K=8 if moe_combine_fp8 else 1,
        HAS_SHARED=moe_combine_fp8,
        FP8_OUT=moe_combine_fp8,
    )
    return _compile_gfx950(fn, types, constexprs, 16, unspecialized=("rows",))


def _rows_gemv(rows):
    # The pre-expert projection of one TP8 rank: 512 outputs over K = 8192.
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16 import decode_gemv

    fn = decode_gemv.gluon_rowcta_bf16_gemv_rows_gfx950
    block_k, waves, outputs_per_wave, num_warps = decode_gemv._rows_config(
        rows, 512, 8192
    )
    types = {"x_ptr": "*bf16", "weight_ptr": "*bf16", "out_ptr": "*bf16"}
    types.update(M="i32", N="i32")
    constexprs = dict(
        K=8192,
        BLOCK_M=rows,
        BLOCK_K=block_k,
        WAVES_PER_OUTPUT=waves,
        OUTPUTS_PER_WAVE=outputs_per_wave,
        NUM_WARPS=num_warps,
    )
    return _compile_gfx950(fn, types, constexprs, num_warps, ("M",), _sched_options())


_MOETAIL = dict(
    RANK=5,
    WORLD_SIZE=8,
    MAX_ELEMENTS=43 * 4096,
    POST_EPS=1e-5,
    POST_WEIGHT_OFFSET=1.0,
    PRE_EPS=1e-5,
    PRE_WEIGHT_OFFSET=1.0,
    HAS_PRE=True,
)
# The TP8 launches also take the monokernel handoffs, absent here.
_MOETAIL_NO_HANDOFF = dict(
    step_ptr=None,
    owned_ptr=None,
    lens_ptr=None,
    row_lens_ptr=None,
    chain=None,
)
_MOETAIL_POINTERS = {
    "region": "*bf16",
    "epochs": "*i32",
    "regions": ("i64",) * 8,
    "stream_ptr": "*fp32",
    "post_weight_ptr": "*bf16",
    "alpha_ptr": "*fp32",
    "beta_ptr": "*fp32",
    "pre_weight_ptr": "*bf16",
    "out_stream_ptr": "*fp32",
    "pre_bf16_ptr": "*bf16",
    "M": "i32",
}


def _moetail_fused():
    from tokenspeed_kernel.ops.communication._iris.muse_spark.moetail import (
        iris_fused_gemv_lamport_allgather_muse_moetail as fn,
    )

    types = dict(_MOETAIL_POINTERS, x_ptr="*bf16", weight_ptr="*bf16")
    constexprs = dict(
        _MOETAIL,
        **_MOETAIL_NO_HANDOFF,
        K=4096,
        LOCAL_WIDTH=1024,
        BLOCK_M=8,
        BLOCK_K=512,
        WAVES_PER_OUTPUT=4,
        PEER_SIGNAL_STORE_CACHE=_peer_signal_store(),
    )
    return _compile_gfx950(fn, types, constexprs, 16, ("region", "M"), _sched_options())


def _moetail_columns():
    from tokenspeed_kernel.ops.communication._iris.muse_spark import (
        _MUSE_BOUNDARY_WIDTH,
        _MUSE_MOETAIL_COLUMN_OUTPUTS,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark.moetail import (
        iris_columns_lamport_allgather_muse_moetail as fn,
    )

    types = dict(_MOETAIL_POINTERS, y_ptr="*bf16")
    constexprs = dict(
        _MOETAIL,
        **_MOETAIL_NO_HANDOFF,
        LOCAL_WIDTH=_MUSE_BOUNDARY_WIDTH // 8,
        BLOCK_M=16,
        OUTPUTS=_MUSE_MOETAIL_COLUMN_OUTPUTS,
        PEER_SIGNAL_STORE_CACHE=_peer_signal_store(),
    )
    return _compile_gfx950(fn, types, constexprs, 16, ("region", "M"))


def _moetail_parts(write_fp8):
    # TP4: 2,048 columns a rank.
    from tokenspeed_kernel.ops.communication._iris.muse_spark import (
        _MUSE_BOUNDARY_WIDTH,
        _MUSE_MOETAIL_COLUMN_OUTPUTS,
        _MUSE_MOETAIL_PARTS_BLOCK_M,
    )
    from tokenspeed_kernel.ops.communication._iris.muse_spark.moetail import (
        iris_parts_lamport_allgather_muse_moetail as fn,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.skinny import SKINNY_PARTIAL_M

    types = dict(
        _MOETAIL_POINTERS,
        regions=("i64",) * 4,
        partial_ptr="*fp32",
        pre_fp8_ptr="*fp8e4nv",
        pre_scale_ptr="*fp32",
    )
    constexprs = dict(
        _MOETAIL,
        RANK=3,
        WORLD_SIZE=4,
        MAX_ELEMENTS=80 * 4096,
        LOCAL_WIDTH=_MUSE_BOUNDARY_WIDTH // 4,
        PARTIAL_M=SKINNY_PARTIAL_M,
        SPLIT_K=8,
        BLOCK_M=_MUSE_MOETAIL_PARTS_BLOCK_M,
        OUTPUTS=_MUSE_MOETAIL_COLUMN_OUTPUTS,
        WRITE_FP8=write_fp8,
        PEER_SIGNAL_STORE_CACHE=_peer_signal_store(),
    )
    return _compile_gfx950(fn, types, constexprs, 16, ("region", "M"))


# The router of one rank: 256 experts over K = 8192, FP32.
def _router_gemv():
    # Up to 8 rows run the GEMV.
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp32 import router_gemv

    types = {"x_ptr": "*fp32", "weight_ptr": "*fp32", "out_ptr": "*fp32", "M": "i32"}
    constexprs = dict(
        K=8192, N=256, BLOCK_M=8, VECTOR=router_gemv._VECTOR, MULTIPLIER=1.0
    )  # fmt: skip
    return _compile_gfx950(
        router_gemv.gluon_fp32_router_gemv_gfx950,
        types,
        constexprs,
        router_gemv._NUM_WARPS,
        ("M",),
    )


def _router_splitk():
    # 9-64 rows run the split-K MFMA GEMM (one variant: M is not specialized).
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp32 import router_gemv

    block_m, block_n, split_k, waves, chunks = router_gemv._choose_splitk_config(
        16, 256, 8192
    )
    types = {
        "x_ptr": "*fp32",
        "weight_ptr": "*fp32",
        "out_ptr": "*fp32",
        "partial_ptr": "*fp32",
        "counter_ptr": "*i32",
        "M": "i32",
    }
    constexprs = dict(
        K=8192, N=256, BLOCK_M=block_m, BLOCK_N=block_n, SPLIT_K=split_k,
        CHUNKS=chunks, MULTIPLIER=1.0,
    )  # fmt: skip
    return _compile_gfx950(
        router_gemv.gluon_fp32_router_gemv_splitk_gfx950,
        types,
        constexprs,
        waves,
        ("M",),
        _sched_options(),
    )


def _router_with_mm(rows):
    # The router beside the 512 x 8192 pre-expert decode GEMM in one launch.
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp32 import router_gemv

    block_m, block_n, split_k, waves, chunks = router_gemv._WITH_MM_ROUTER_CONFIG
    router_programs = (
        router_gemv.gluon_fp32_router_gemv_mm_a16w16_num_counters_gfx950(rows, 256)
        * split_k
    )
    mm_block_m, mm_block_n, mm_block_k, warps_m, warps_n, buffers, mm_split, xcds = (
        router_gemv._choose_decode_config(rows, 512, 8192)
    )
    types = {
        "x_ptr": "*fp32",
        "weight_ptr": "*fp32",
        "out_ptr": "*fp32",
        "router_partial_ptr": "*fp32",
        "router_counter_ptr": "*i32",
        "a_ptr": "*bf16",
        "b_ptr": "*bf16",
        "c_ptr": "*bf16",
        "partial_ptr": "*fp32",
        "counter_ptr": "*i32",
        "M": "i32",
        "MM_N": "i32",
        "stride_am": "i32",
        "stride_bn": "i32",
        "stride_cm": "i32",
    }
    constexprs = dict(
        K=8192, N=256, BLOCK_M=block_m, BLOCK_N=block_n, SPLIT_K=split_k,
        CHUNKS=chunks, MULTIPLIER=1.0, ROUTER_PROGRAMS=router_programs,
        MM_K=8192, MM_BLOCK_M=mm_block_m, MM_BLOCK_N=mm_block_n,
        MM_BLOCK_K=mm_block_k, MM_WARPS_M=warps_m, MM_WARPS_N=warps_n,
        MM_NUM_BUFFERS=buffers, MM_SPLIT_K=mm_split, MM_NUM_XCDS=xcds,
    )  # fmt: skip
    options = dict(_sched_options(), llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"),))
    return _compile_gfx950(
        router_gemv.gluon_fp32_router_gemv_mm_a16w16_gfx950,
        types,
        constexprs,
        waves,
        ("M",),
        options,
    )


def _mha_extend_warp_pipelined():
    # The 8-wave tile (16-bit K/V of head dim 64), which votes on its maxima.
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha import extend

    block_m, block_q, block_n, num_warps = extend._select_extend_tile(2048, 8, True)
    types = {
        "q_ptr": "*bf16",
        "k_cache_ptr": "*bf16",
        "v_cache_ptr": "*bf16",
        "page_table_ptr": "*i32",
        "output_ptr": "*bf16",
        "lse_ptr": "*bf16",
        "sink_ptr": "*bf16",
        "cu_seqlens_q_ptr": "*i32",
        "cache_seqlens_ptr": "*i32",
        "num_seqs": "i32",
        "rows_per_owner": "i32",
    }
    constexprs = dict(
        Q_STRIDE_T=1024, Q_STRIDE_H=64, Q_STRIDE_D=1,
        SM_SCALE=0.125 * 1.4426950408889634, PAGE_TABLE_STRIDE=4096,
        PAGE_SIZE=64, N_HEADS=16, N_KV_HEADS=2, HEAD_DIM=64, BLOCK_M=block_m,
        BLOCK_Q=block_q, BLOCK_N=block_n, NUM_WARPS=num_warps, IS_CAUSAL=True,
        HAS_SINK=False, HAS_LSE=False, WINDOW_LEFT=-1, IS_FP8=False,
        RAGGED=False, NUM_STAGES=extend._EXTEND_STAGES, owner_addresses=None,
    )  # fmt: skip
    return _compile_gfx950(
        extend.gluon_mha_extend_gfx950,
        types,
        constexprs,
        num_warps,
        ("num_seqs", "rows_per_owner"),
        _sched_options(),
    )


def _mla_prefill_8wave():
    from tokenspeed_kernel_amd.ops.gfx950.attention.mla import prefill_8wave

    config = prefill_8wave.get_config(
        q=torch.empty(1, 16, 192, dtype=torch.bfloat16),
        k=torch.empty(1, 16, 192, dtype=torch.bfloat16),
    )
    types = {
        "q_ptr": "*bf16",
        "k_ptr": "*bf16",
        "v_ptr": "*bf16",
        "output_ptr": "*bf16",
        "lse_ptr": "*fp32",
        "cu_seqlens_q_ptr": "*i32",
        "cu_seqlens_kv_ptr": "*i32",
        "batch_size": "i32",
        "max_seqlen_q": "i32",
    }
    constexprs = dict(
        Q_STRIDE_T=16 * 192, Q_STRIDE_H=192, K_STRIDE_T=16 * 192, K_STRIDE_H=192,
        V_STRIDE_T=16 * 128, V_STRIDE_H=128, O_STRIDE_T=16 * 128, O_STRIDE_H=128,
        LSE_STRIDE_T=16, LSE_STRIDE_H=1, N_HEADS=config.n_heads,
        N_KV_HEADS=config.n_kv_heads, HEAD_DIM=config.head_dim,
        ROPE_DIM=config.rope_dim, SM_SCALE=0.0721, IS_CAUSAL=True,
        HAS_LSE=False, BLOCK_M=config.block_m, BLOCK_N=config.block_n,
        NUM_WARPS=config.num_warps, IS_FP8=False,
    )  # fmt: skip
    return _compile_gfx950(
        prefill_8wave.gluon_mla_prefill_8wave_gfx950,
        types,
        constexprs,
        config.num_warps,
        ("batch_size", "max_seqlen_q"),
        dict(_sched_options(), llvm_fn_attrs=(("amdgpu-agpr-alloc", "0,0"),)),
    )


def _dsa_persistent_topk():
    # The persistent radix top-2048 of decode rows.
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import sparse_mla

    types = {
        "logits": "*fp32",
        "histograms": "*i32",
        "pass_arrivals": "*i32",
        "pass_done": "*i32",
        "reset_arrivals": "*i32",
        "output_counters": "*i32",
        "block_table": "*i32",
        "row_starts": "*i32",
        "row_ends": "*i32",
        "out": "*i32",
        "lens_out": "*i32",
        "logits_stride": "i32",
        "block_table_cols": "i32",
        "groups_per_row": "i32",
    }
    constexprs = dict(
        out_stride=2048, page_size=64, q_len_per_req=1, IS_DECODE=True,
        EMIT_POSITIONS=False, TOPK=2048, BLOCK_N=sparse_mla._PERSISTENT_BLOCK_N,
        FLASHINFER_TIES=False,
    )  # fmt: skip
    return _compile_gfx950(
        sparse_mla._dsa_persistent_radix_topk_kernel,
        types,
        constexprs,
        sparse_mla._PERSISTENT_NUM_WARPS,
        unspecialized=sparse_mla._dsa_persistent_radix_topk_kernel.do_not_specialize,
        options=_sched_options(),
    )


def _dsa_prefill_union_build():
    # The union of two rows' top-2048 selections (16 heads a rank).
    from tokenspeed_kernel_amd.ops.gfx950.attention.dsa import union_prefill

    types = {
        "topk_slots": "*i32",
        "topk_lens": "*i32",
        "union_entries": "*i32",
        "union_lens": "*i32",
        "stride_topk_t": "i32",
        "num_rows": "i32",
    }
    constexprs, options = union_prefill._union_build_config(2, 2048)
    num_warps = options.pop("num_warps")
    return _compile_gfx950(
        union_prefill.gluon_dsa_prefill_union_build_gfx950,
        types,
        constexprs,
        num_warps,
        ("num_rows",),
        options,
    )


# ---------------------------------------------------------------------------
# The Muse Spark monokernels, through their own launchers
# ---------------------------------------------------------------------------
#
# A monokernel launch packs its operands into nested tuples, so these run the
# real launcher with ``compile_only`` and replace only the step that needs a
# device: the launcher's ``warmup``, which here binds the same arguments with
# Triton's own binder (the launch's signature and specialization) and
# compiles for gfx950. The tensors are CPU placeholders of the launch's
# shapes and dtypes; only their types, strides and alignment matter.


def _kimi_k3_moe_tail():
    # One layer's tail at 8 rows that also writes the next layer's input.
    from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail import kernel

    key = kernel.KimiK3MoeTailBuild(
        tokens=8, nblocks=3, reset=False, eps=1e-5, out_eps=1e-5, ln_eps=1e-5,
        next_mix=True, mix_eps=1e-5,
    )  # fmt: skip
    types, constexprs = kernel.compile_signature(key)
    options = dict(num_stages=1, enable_fp_fusion=False, **kernel.compile_options())
    return _compile_gfx950(
        kernel.gluon_kimi_k3_moe_tail_gfx950,
        types,
        constexprs,
        8,
        ("rank", "slot", "blk_sm", "blk_sr"),
        options,
    )


def _offline_warmup(fn, compiled):
    """A ``fn.warmup`` that compiles for gfx950 without a device and appends
    the kernel to ``compiled``."""
    from tokenspeed_kernel._triton import gluon, triton

    target = triton.backends.compiler.GPUTarget("hip", "gfx950", 64)
    backend = triton.compiler.make_backend(target)
    binder = triton.runtime.jit.create_function_from_signature(
        fn.signature, fn.params, backend
    )

    def warmup(*args, grid, **kwargs):
        bound, specialization, _ = binder(*args, **kwargs)
        options, signature, constexprs, attrs = fn._pack_args(
            backend, kwargs, bound, specialization
        )
        source = gluon._runtime.GluonASTSource(fn, signature, constexprs, attrs)
        kernel = triton.compile(source, target=target, options=options.__dict__)
        compiled.append(kernel)
        return kernel

    return warmup


def _compile_launch(fn, launch, *args, **kwargs):
    """``launch(*args, **kwargs, compile_only=True)`` compiled offline: the
    kernel of ``fn`` (the launcher's jit function) that the launch compiles."""
    compiled = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fn, "warmup", _offline_warmup(fn, compiled))
        launch(*args, **kwargs, compile_only=True)
    (kernel,) = compiled
    return kernel


def _zeros(*shape, dtype=torch.bfloat16):
    return torch.zeros(*shape, dtype=dtype)


_I64 = torch.int64
_F32 = torch.float32
_I32 = torch.int32


def _meta(dtype, *shape):
    return torch.empty(shape or (16,), dtype=dtype, device="meta")


def _glm5_index_ops(rows):
    """The projection and index tensors of a GLM-5.3 indexer front launch and
    the query that it writes, at TP8 (shapes only)."""
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import index_proj

    x, bf16 = _meta(torch.bfloat16, rows, 6144), _meta(torch.bfloat16)
    fp8, f32, i64 = _meta(torch.float8_e4m3fn), _meta(_F32), _meta(_I64)
    kv = _meta(torch.float8_e4m3fn, 1 << 10, 576)
    plane = _meta(torch.uint8, 16, 4 * int(index_proj.PAGE_WORDS))
    proj = (x, bf16, fp8, f32, bf16, bf16, fp8, f32, bf16, kv, i64, i64, f32)
    index = (fp8, f32, bf16, f32, f32, plane, i64, i64, f32, fp8, f32, bf16)
    return proj, index, fp8


def _glm5_index_front(rows, chain):
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (
        attn_words,
        dims,
        index_front,
    )

    plan = index_front.index_front_plan(dims.GLM53_TP8, rows, chain)
    words = _meta(_I64, attn_words.buffer_words(plan))
    kernel, compiled = index_front.gluon_glm5_index_front_gfx950, []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kernel, "warmup", _offline_warmup(kernel, compiled))
        index_front.compile_gluon_glm5_index_front_gfx950(
            plan, (words, _meta(_I32), *_glm5_index_ops(rows)),
            None,
            input_eps=1e-5, latent_eps=1e-6, key_eps=1e-6,
        )  # fmt: skip
    (kernel,) = compiled
    return kernel


def _glm5_index_topk(rows, chain):
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import index_topk

    kernel, compiled = index_topk.gluon_glm5_index_topk_gfx950, []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kernel, "warmup", _offline_warmup(kernel, compiled))
        index_topk.compile_gluon_glm5_index_topk_gfx950(
            _meta(_I64, index_topk.WORDS), _meta(torch.float8_e4m3fn, rows, 32, 128),
            _meta(_F32, rows, 32), _meta(torch.bfloat16, rows, 32),
            _meta(_I32, rows // chain), _meta(_I32, rows // chain, 4096),
            _meta(torch.uint8, 16, int(index_topk.PAGE_BYTES)),
            softmax_scale=0.0884, reqs=rows // chain, q_len_per_req=chain,
            out=_meta(_I32, rows, int(index_topk.TOPK)), lens_out=_meta(_I32, rows),
            trace_buf=None,
        )  # fmt: skip
    (kernel,) = compiled
    return kernel


def _glm5_index_select(rows, chain):
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (
        attn_words,
        dims,
        index_select,
        index_topk,
    )

    plan = index_select.index_select_plan(dims.GLM53_TP8, rows, chain)
    words = _meta(_I64, attn_words.buffer_words(plan))
    kernel, compiled = index_select.gluon_glm5_index_select_gfx950, []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kernel, "warmup", _offline_warmup(kernel, compiled))
        index_select.compile_gluon_glm5_index_select_gfx950(
            plan,
            (
                words, _meta(_I32), _meta(_I64, index_topk.WORDS),
                *_glm5_index_ops(rows), _meta(_I32, rows // chain),
                _meta(_I32, rows // chain, 4096),
                _meta(_I32, rows, int(index_topk.TOPK)), _meta(_I32, rows),
            ),
            None,
            softmax_scale=0.0884, input_eps=1e-5, latent_eps=1e-6, key_eps=1e-6,
        )  # fmt: skip
    (kernel,) = compiled
    return kernel


@cache
def _layer_weights(full):
    from muse_spark_reference import preprocessed_experts
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import weights as w

    # The regular path's MXFP4 preprocessing: its layout and strides.
    experts = preprocessed_experts(0, w.EXPERTS, torch.device("cpu"))
    row, pooled = _zeros(w.HIDDEN, dtype=_F32), _zeros(w.POOLED, dtype=_F32)
    return w.pack_layer(
        rank=5, full=full, qkvg=_zeros(w.QKVG, w.HIDDEN), o=_zeros(w.HIDDEN, w.Q),
        alpha1=row, beta1=row, pre_gain=row, router=_zeros(w.HIDDEN, 256, dtype=_F32),
        router_bias=_zeros(256, dtype=_F32), pool=_zeros(w.POOLED, w.HIDDEN),
        experts=experts, pre_exp_gain=pooled,
        pen_gain=pooled, post=_zeros(w.HIDDEN, w.POOLED), post_gain=row,
        alpha2=row, beta2=row, in_gain=row,
    )  # fmt: skip


def _layer(rows, chain, full, tap=False, trace=False, parity=False):
    """A target layer launch of ``rows`` rows, requests of ``chain`` tokens,
    as serving launches a layer between two fused ones: past one row it reads
    its q | k | v projection from the previous launch and ends with the next
    layer's; at one row it warms the next layer's weights. ``tap``: it also
    stores a draft's tap; ``trace``: a bench's traced launch; ``parity``:
    a test's or bench's launch that checks the peer copy alternates."""
    from tokenspeed_kernel_amd.ops.gfx950.monokernel import trace as trace_module
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import layer, qkvg

    weights = _layer_weights(full)
    # Past one row the launch projects the next layer in place of the warm.
    one = rows == 1
    plan = layer.layer_plan(
        full=full,
        rows=rows,
        chain=chain,
        warm_next=one,
        own_qkvg=one,
        next_qkvg=not one,
        check_parity=parity,
    )
    proj = _zeros(2, layer.MAX_ROWS, int(qkvg.PROJ_WORDS), dtype=_I32)
    cache = _zeros(1 << 16, 2, 64, dtype=torch.float8_e4m3fn)
    return _compile_launch(
        layer.gluon_muse_spark_layer_gfx950,
        layer.launch_gluon_muse_spark_layer_gfx950,
        weights,
        h=_zeros(rows, 1024, dtype=_F32), a=_zeros(rows, 8192),
        h_out=_zeros(rows, 1024, dtype=_F32), a_out=_zeros(rows, 8192),
        seq_len=_zeros(rows, dtype=_I32), slot=_zeros(rows, dtype=_I32),
        page_table=_zeros(rows // chain, 4096, dtype=_I32), k_cache=cache,
        v_cache=cache.clone(), cos_sin=_zeros(1 << 16, 64, dtype=_F32),
        scratch=_zeros(plan.scratch_pairs, dtype=_I64), step=_zeros(1, dtype=_I32),
        peer_bases=_zeros(8, dtype=_I64), layer=5, chain=chain, whole_rows=False,
        tap=_zeros(layer.MAX_ROWS, 4, 8192) if tap else None, tap_slot=1 if tap else None,
        warm_next=weights, proj_in=None if rows == 1 else proj[1],
        proj_out=None if rows == 1 else proj[0],
        trace_buf=(
            _zeros(plan.grid, int(trace_module.EVENTS), 8, dtype=_I64) if trace else None
        ),
        stuck_rec=_zeros(layer.STUCK_ROWS, 8, dtype=_I64), check_parity=parity,
    )  # fmt: skip


def _draft_layer(rows, last, chained):
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import draft_layer

    shapes = {
        "input_norm": (8192,), "post_norm": (8192,), "attn_coef": (2048, 8192),
        "mlp_coef": (2048, 8192), "attn_base": (2, 2, 8192), "mlp_base": (2, 2, 8192),
        "qkv": (1280, 8192), "q_norm": (128,), "k_norm": (128,),
        "o_proj": (8192, 1024), "gate_up": (7168, 8192), "down": (8192, 3584),
    }  # fmt: skip
    weights = draft_layer.pack_draft_layer(
        {name: _zeros(*shape) for name, shape in shapes.items()}, 5
    )
    plan = draft_layer.layer_plan(rows, last)
    cache = _zeros(1 << 16, 1, 128)
    return _compile_launch(
        draft_layer.gluon_muse_spark_draft_layer_gfx950,
        draft_layer.launch_gluon_muse_spark_draft_layer_gfx950,
        weights,
        x=_zeros(rows, 8192), residual=_zeros(rows, 8192),
        residual_out=_zeros(rows, 8192), out=None if last else _zeros(rows, 8192),
        final_gain=_zeros(1024, dtype=_F32) if last else None,
        normed=_zeros(rows, 8192) if last else None,
        seq_len=_zeros(rows // 8, dtype=_I32), positions=_zeros(rows, dtype=_I32),
        slots=_zeros(rows, dtype=_I64), page_table=_zeros(2, 4096, dtype=_I32),
        k_cache=cache, v_cache=cache.clone(), cos_sin=_zeros(1 << 16, 128, dtype=_F32),
        scratch=_zeros(plan.scratch_pairs, dtype=_I64), step=_zeros(1, dtype=_I32),
        peer_bases=_zeros(8, dtype=_I64), layer=4 if last else 1, trace_buf=None,
        chained=chained,
    )  # fmt: skip


def _draft_head(requests):
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import draft_head as h

    tensors = {
        "lm_head": torch.empty(int(h.SHARD), int(h.HIDDEN), dtype=torch.bfloat16),
        "hidden_proj": _zeros(int(h.RANK_DIM), int(h.HIDDEN)),
        "pred_codebook": torch.empty(h.VOCAB, int(h.RANK_DIM), dtype=torch.bfloat16),
        "succ_codebook": torch.empty(h.VOCAB, int(h.RANK_DIM), dtype=torch.bfloat16),
    }
    weights = h.pack_draft_head(tensors, 5, 1.0, 30.0)
    rows = requests * h.STEPS
    return _compile_launch(
        h.gluon_muse_spark_draft_head_gfx950,
        h.launch_gluon_muse_spark_draft_head_gfx950,
        weights,
        x=_zeros(rows, 8192), first_token=_zeros(requests, dtype=_I32),
        anchor=_zeros(requests, dtype=_I64), cand_ids=_zeros(rows, 16, dtype=_I64),
        unary=_zeros(rows, 16, dtype=_F32), scores=_zeros(rows, 16, 16, dtype=_F32),
        scratch=_zeros(h.head_plan(rows).scratch_pairs, dtype=_I64),
        step=_zeros(1, dtype=_I32), peer_bases=_zeros(8, dtype=_I64), trace_buf=None,
    )  # fmt: skip


def _draft_context(rows):
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark import (
        draft_context as c,
    )

    layers = int(c.LAYERS)
    tensors = {
        "fc": torch.empty(int(c.OWNED), int(c.TAPS_K), dtype=torch.bfloat16),
        "hidden_norm": _zeros(int(c.HIDDEN)),
        **{f"qkv_{i}": _zeros(1280, int(c.HIDDEN)) for i in range(layers)},
        **{f"k_norm_{i}": _zeros(int(c.HEAD)) for i in range(layers)},
    }
    caches = tuple(_zeros(1 << 16, 1, int(c.HEAD)) for _ in range(2 * layers))
    return _compile_launch(
        c.gluon_muse_spark_draft_context_gfx950,
        c.launch_gluon_muse_spark_draft_context_gfx950,
        c.pack_draft_context(tensors, 5),
        taps=_zeros(rows, int(c.TAPS_K)), positions=_zeros(rows, dtype=_I32),
        slots=_zeros(rows, dtype=_I64), k_caches=caches[:layers],
        v_caches=caches[layers:], cos_sin=_zeros(1 << 16, 128, dtype=_F32),
        scratch=_zeros(c.context_plan(rows).scratch_pairs, dtype=_I64),
        step=_zeros(1, dtype=_I32), peer_bases=_zeros(8, dtype=_I64), trace_buf=None,
    )  # fmt: skip


def _glm5_layer(rows, chain):
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (
        attn_words,
        dims,
        layer,
    )

    def meta(dtype, *shape):
        return torch.empty(shape or (16,), dtype=dtype, device="meta")

    d = dims.GLM53_TP8
    plan = layer.layer_plan(d, rows, chain)
    x, bf16 = meta(torch.bfloat16, rows, d.hidden), meta(torch.bfloat16)
    cache, fp8 = meta(torch.float8_e4m3fn, 1 << 20, 576), meta(torch.float8_e4m3fn)
    f32, i32, i64 = meta(_F32), meta(_I32), meta(_I64)
    kernel, compiled = layer.gluon_glm5_layer_gfx950, []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(kernel, "warmup", _offline_warmup(kernel, compiled))
        layer.compile_gluon_glm5_layer_gfx950(
            plan,
            (
                meta(_I64, attn_words.buffer_words(plan)),
                meta(_I64, layer.word_table(d).words), i32, i64,
            ),
            (
                (x, bf16, fp8, f32, bf16, bf16, fp8, f32, bf16, cache, i64, i32, f32),
                (cache, i32, i32, i64, bf16, fp8),
                (x, fp8, f32, x),
            ),
            (bf16, bf16, f32, (meta(torch.uint8),) * 8),
            None, None, rank=5, softmax_scale=0.0625, input_eps=1e-5, latent_eps=1e-6,
        )  # fmt: skip
    (kernel,) = compiled
    return kernel


VARIANTS = {
    "mha_decode_split": _mha_decode_split,
    "mha_decode_sliding_split": _mha_decode_sliding_split,
    "mha_decode_balanced": _mha_decode_balanced,
    "sliding_tail-rows8": lambda: _sliding_tail(8),
    "sliding_tail-rows16": lambda: _sliding_tail(16),
    "attntail_lamport": _attntail_lamport,
    "routed_lamport": _routed_lamport,
    "residual_rmsnorm": lambda: _residual_rmsnorm(False),
    "residual_rmsnorm-moe_combine_fp8": lambda: _residual_rmsnorm(True),
    "rows_gemv-rows4": lambda: _rows_gemv(4),
    "moetail_fused-rows8": _moetail_fused,
    "moetail_columns-rows16": _moetail_columns,
    "moetail_parts-tp4": lambda: _moetail_parts(False),
    "moetail_parts-tp4-fp8": lambda: _moetail_parts(True),
    "router_gemv-rows8": _router_gemv,
    "router_splitk-rows16": _router_splitk,
    "router_with_mm-rows8": lambda: _router_with_mm(8),
    "mha_extend_warp_pipelined": _mha_extend_warp_pipelined,
    "mla_prefill_8wave": _mla_prefill_8wave,
    "dsa_persistent_topk": _dsa_persistent_topk,
    "dsa_prefill_union_build": _dsa_prefill_union_build,
    "kimi_k3_moe_tail-rows8": _kimi_k3_moe_tail,
    # The GLM-5.3 indexer layers: the front, the selection, and both at once.
    "glm5_index_front-rows12": lambda: _glm5_index_front(12, 6),
    "glm5_index_topk-rows12": lambda: _glm5_index_topk(12, 6),
    "glm5_index_select-rows12": lambda: _glm5_index_select(12, 6),
    # The target layer: decode (1 row), one verify (8) and two (16).
    "muse_layer-rows1-sliding": lambda: _layer(1, 1, False),
    "muse_layer-rows1-full": lambda: _layer(1, 1, True),
    "muse_layer-rows8-sliding": lambda: _layer(8, 8, False),
    "muse_layer-rows8-full": lambda: _layer(8, 8, True),
    "muse_layer-rows16-sliding": lambda: _layer(16, 8, False),
    "muse_layer-rows16-full": lambda: _layer(16, 8, True),
    "muse_layer-rows8-sliding-tap": lambda: _layer(8, 8, False, tap=True),
    "muse_layer-rows8-sliding-trace": lambda: _layer(8, 8, False, trace=True),
    "muse_layer-rows8-sliding-parity": lambda: _layer(8, 8, False, parity=True),
    # The DFlash2 draft: its layers, head (7 steps a request) and context write.
    "muse_draft_layer-rows8": lambda: _draft_layer(8, False, False),
    "muse_draft_layer-rows16": lambda: _draft_layer(16, False, False),
    "muse_draft_layer-rows8-last": lambda: _draft_layer(8, True, False),
    "muse_draft_layer-rows16-last": lambda: _draft_layer(16, True, False),
    "muse_draft_layer-chained-rows8": lambda: _draft_layer(8, False, True),
    "muse_draft_layer-chained-rows16": lambda: _draft_layer(16, False, True),
    "muse_draft_layer-chained-rows8-last": lambda: _draft_layer(8, True, True),
    "muse_draft_layer-chained-rows16-last": lambda: _draft_layer(16, True, True),
    "muse_draft_head-rows7": lambda: _draft_head(1),
    "muse_draft_head-rows14": lambda: _draft_head(2),
    "muse_draft_context-rows8": lambda: _draft_context(8),
    "muse_draft_context-rows16": lambda: _draft_context(16),
    # The whole GLM-5.3 layer: the attention's stages and the FFN's.
    "glm5_layer-rows12": lambda: _glm5_layer(12, 6),
}


@cache
def _compiled(name):
    kernel = VARIANTS[name]()
    return kernel.asm["amdgcn"], kernel.asm["llir"]


# ---------------------------------------------------------------------------
# The listed inline asm
# ---------------------------------------------------------------------------

# The inline asm these kernels may contain, by the helper it comes from (the
# innermost function at the asm block): (where it is defined, as
# "module:name"; why no compiler-visible operation serves; the compiler
# support that would retire it). A helper not listed here fails the gate.
_AMD = "tokenspeed_kernel_amd.ops.gfx950."
_MONO = _AMD + "monokernel."
INLINE_ASM = {
    # The monokernels' mailbox, code warm-up, trace and expert routing.
    "_poll_n": (
        _MONO + "mailbox:_poll_n",
        "a loop of uncached loads that retries only the late pairs' lanes",
        "a volatile load that a loop keeps, and a Gluon ballot (wave vote) op",
    ),
    "_trap": (
        _MONO + "mailbox:_trap",
        "stops the kernel on a stuck poll or broken invariant; llvm.trap is"
        " noreturn, so the compiler reshapes the code around it",
        "a trap intrinsic that leaves the code after it reachable",
    ),
    "_record_flag_timeout": (
        _MONO + "mailbox:_record_flag_timeout",
        "reuses the tagged poll's lane selection and ordered stuck-record stores",
        "a Gluon ballot (wave vote) op that links no extern library",
    ),
    "_poll_mixed": (
        _MONO + "mailbox:_poll_mixed",
        "a loop of uncached loads of tagged pairs and zero-sentinel words that"
        " retries only the late lanes",
        "a volatile load that a loop keeps, a Gluon ballot (wave vote) op, and"
        " a not-equal poll",
    ),
    "code_pointer": (
        _MONO + "code_warm:code_pointer",
        "reads the program counter (s_getpc_b64)",
        "an intrinsic for the program counter in the extern library",
    ),
    "stamp": (
        _MONO + "trace:stamp",
        "a clock read and its LDS store, in order (bench traces only)",
        "a Gluon clock op and an ordered LDS store",
    ),
    "topk_stage": (
        _MONO + "muse_spark.moe_route:topk_stage",
        "a wave's top 8 by lane masks in SGPRs (v_cmp, s_ff1, v_readlane)",
        "compiler lowering matching the measured asm code size",
    ),
    "_ballot_slots": (
        _MONO + "muse_spark.moe_experts:_ballot_slots",
        "the picks' slots by lane reads and ballots (up to 64 picks)",
        "compiler lowering matching the measured asm code size",
    ),
    "_ballot_slots2": (
        _MONO + "muse_spark.moe_experts:_ballot_slots2",
        "the picks' slots by lane reads and ballots (128 picks)",
        "compiler lowering matching the measured asm code size",
    ),
    "_ballot_slots_bits": (
        _MONO + "muse_spark.moe_experts:_ballot_slots_bits",
        "the picks' slots by id-bit ballots and lane masks (8 rows, 64 picks)",
        "compiler lowering matching the measured asm code size",
    ),
    "_slot_expert_ballot": (
        _MONO + "muse_spark.moe_experts:_slot_expert_ballot",
        "a slot's expert by a ballot, s_ff1 and v_readlane (8 rows)",
        "a Gluon ballot (wave vote) op and a lane read at a scalar lane",
    ),
    # The GLM-5.3 launches: polls of untagged words, and code that only some
    # waves of a CTA run.
    "poll": (
        _MONO + "glm5.words:poll",
        "a loop of uncached loads of zero-sentinel words that retries only the"
        " late lanes",
        "a volatile load that a loop keeps, and a not-equal poll",
    ),
    "wave_index": (
        _MONO + "glm5.wave_lds:wave_index",
        "a wave's index as a scalar that a branch takes",
        "a Gluon wave index op",
    ),
    "any_lane": (
        _MONO + "glm5.wave_lds:any_lane",
        "a wave vote whose result is a scalar that a branch takes",
        "a Gluon ballot (wave vote) op with a scalar result",
    ),
    "_address": (
        _MONO + "glm5.wave_lds:_address",
        "a shared-memory allocation's LDS address, for the extern library's"
        " masked accesses that add no workgroup barrier",
        "a Gluon op that exposes a shared-memory allocation's address",
    ),
    # The GLM-5.3 index selection: a poll, an empty type bridge (no
    # instruction) and a wait.
    "_take_words": (
        _MONO + "glm5.topk_select:_take_words",
        "a loop of uncached loads of a row's listed words, a lane's at constant"
        " offsets of one address",
        "a volatile load that a loop keeps, and a not-equal poll",
    ),
    "scalar": (
        _MONO + "glm5.wave_lds:scalar",
        "types a value that all lanes of a wave share as a scalar that a branch"
        " takes, which may differ between waves",
        "a Gluon op that reads a wave's lane as a scalar",
    ),
    "_first_keys": (
        _MONO + "glm5.index_select:_first_keys",
        "waits for a wave's last load, so that the loads issued before it are done",
        "a Gluon op that waits for issued loads",
    ),
    # The Kimi-K3 MoE tail's two empty type bridges (no instruction).
    "wave_pending": (
        _AMD + "kimi_k3.moe_tail._stages.common:wave_pending",
        "types a wave vote, already one scalar per wave, as a scalar that a"
        " loop or branch condition takes",
        "a Gluon ballot (wave vote) op with a scalar result",
    ),
    "shared_address": (
        _AMD + "kimi_k3.moe_tail._stages.lds:shared_address",
        "a shared-memory allocation's LDS address, for the extern library's"
        " masked accesses that add no workgroup barrier",
        "a Gluon op that exposes a shared-memory allocation's address",
    ),
    # The DSA union build's hash table (an empty type bridge).
    "_lds_address": (
        _AMD + "attention.dsa.union_prefill:_lds_address",
        "a shared-memory allocation's LDS address, for the extern library's"
        " LDS atomics",
        "Gluon shared-memory atomics, or an op that exposes the address",
    ),
}
# Inline asm that existed before this gate, which the kernels above compile in.
INLINE_ASM_ON_MAIN = {
    "now": (
        _MONO + "trace:now",
        "reads the realtime clock; the extern library's s.memrealtime would"
        " make every kernel that polls flags link that library",
        "a Gluon realtime clock op",
    ),
    "_keep_in_cluster": (
        _AMD + "attention._common:_keep_in_cluster",
        "keeps the ops producing a value in its warp-pipeline cluster",
        "a Gluon op that pins a value to a program point",
    ),
    "gluon_fp32_router_gemv_gfx950": (
        _AMD + "gemm.fp32.router_gemv:gluon_fp32_router_gemv_gfx950",
        "keeps each K step's FMAs at their step (an empty template)",
        "a Gluon op that pins a value to a program point",
    ),
    "_iris_subgroup_any": (
        "tokenspeed_kernel.ops.communication._iris.all_reduce:_iris_subgroup_any",
        "a wave vote whose result is one scalar per lane, which an extern"
        " (elementwise) call cannot return",
        "a Gluon ballot (wave vote) op",
    ),
    "_wait": (
        "tokenspeed_kernel.ops.communication._iris.synchronization:_wait",
        "Iris waits: as intrinsics, they make the backend add a wait after"
        " each rendezvous flag store",
        "a backend that adds no wait there for a visible s_waitcnt",
    ),
}  # fmt: skip
# Known input hazards, by helper, until their fix lands: the reason.
KNOWN_INPUT_HAZARDS: dict[str, str] = {}


@pytest.mark.parametrize("name", VARIANTS)
def test_inline_asm_is_listed(name):
    """Every inline asm block comes from a listed helper."""
    assembly, _ = _compiled(name)
    helpers = inline_asm_helpers(assembly)
    listed = set(INLINE_ASM) | set(INLINE_ASM_ON_MAIN)
    assert sorted(set(helpers) - listed) == [], helpers


@pytest.mark.parametrize("name", VARIANTS)
def test_inline_asm_declares_its_writes(name):
    """Inline asm writes only its outputs and declared clobbers (implicit
    SCC and VCC included), and writes no output before its last input read
    unless that output is early clobber: the compiler keeps values in every
    other register across the block."""
    _, llir = _compiled(name)
    problems = {
        template: undeclared_asm_writes(template, constraints)
        for template, constraints in inline_asm_templates(llir)
    }
    assert {t: p for t, p in problems.items() if p} == {}


@pytest.mark.parametrize("name", VARIANTS)
def test_inline_asm_inputs_are_past_their_hazards(name):
    """No inline asm instruction reads a register inside its producer's
    hazard window: the compiler pads the wait states for its own
    instructions only."""
    assembly, _ = _compiled(name)
    problems = inline_asm_input_hazards(assembly)
    unknown = [p for p in problems if p[0] not in KNOWN_INPUT_HAZARDS]
    assert unknown == []
    known = sorted({helper for helper, _ in problems})
    if known:
        pytest.xfail("; ".join(f"{h}: {KNOWN_INPUT_HAZARDS[h]}" for h in known))


@pytest.mark.parametrize("name", VARIANTS)
def test_library_calls_are_linked(name):
    """Every LLVM library function the kernel calls was linked and inlined:
    a launch without the library's ``extern_libs`` still compiles, into a
    call to an undefined symbol that fails only when the kernel loads."""
    assembly, _ = _compiled(name)
    assert re.findall(r"\b__tokenspeed_\w+@", assembly) == []


@pytest.mark.parametrize("helper", INLINE_ASM)
def test_listed_helpers_state_their_reason(helper):
    """Each listed helper's source says why it is inline asm (``# asm:``)."""
    module, _, name = INLINE_ASM[helper][0].partition(":")
    function = importlib.import_module(module)
    for part in name.split("."):
        function = getattr(function, part)
    assert "# asm:" in inspect.getsource(getattr(function, "fn", function))


def test_inline_asm_checks_catch_their_cases():
    """The inline asm checks on small cases: undeclared and input writes, an
    output that may share an input's register, and an MFMA result read by
    asm without (and with) its wait states."""
    assert undeclared_asm_writes("s_mov_b32 s80, $1\n\ts_mov_b32 $0, s80", "=s,s") == [
        "s_mov_b32 writes undeclared s80"
    ]
    # s_getpc_b64 leaves SCC alone; s_add_u32 writes it.
    assert undeclared_asm_writes("s_getpc_b64 $0", "=s") == []
    # EXEC narrowed and restored before every way out needs no clobber; left
    # narrowed at a branch, or narrowed without a saved copy, it does.
    restored = "s_mov_b64 $0, exec\ns_and_b64 exec, $0, vcc\nglobal_load_dwordx2 $1, $2, off\ns_mov_b64 exec, $0\ns_branch 1b"
    assert undeclared_asm_writes(restored, "=&s,=&v,v,~{vcc},~{scc}") == []
    leaked = (
        "s_mov_b64 $0, exec\ns_and_b64 exec, $0, vcc\ns_branch 1b\ns_mov_b64 exec, $0"
    )
    assert undeclared_asm_writes(leaked, "=&s,~{vcc},~{scc}") == [
        "s_and_b64 writes undeclared exec",
        "s_mov_b64 writes undeclared exec",
    ]
    assert undeclared_asm_writes("s_mov_b64 exec, vcc", "~{vcc}") == [
        "s_mov_b64 writes undeclared exec"
    ]
    assert undeclared_asm_writes("s_add_u32 $1, $1, 1", "=s,s") == [
        "s_add_u32 writes input $1",
        "s_add_u32 writes undeclared scc",
    ]
    assert undeclared_asm_writes(
        "v_add_u32 $0, $1, $2\nv_add_u32 $0, $0, $3", "=v,v,v,v"
    ) == ["output $0 written before the last input read"]
    assert (
        undeclared_asm_writes("v_add_u32 $0, $1, $2\nv_add_u32 $0, $0, $3", "=&v,v,v,v")
        == []
    )
    assert (
        undeclared_asm_writes(
            "s_xor_b32 $0, s64, $1\n\ts_or_b32 $0, $0, s80",
            "=&s,s,~{scc},~{s[64:79]},~{s80}",
        )
        == []
    )
    mfma = "\tv_mfma_f32_16x16x32_bf16 v[2:5], v[8:11], v[12:15], v[2:5]\n"
    asm = "\t;;#ASMSTART\n\tds_write_b32 v10, v2\n\t;;#ASMEND\n\ts_endpgm\n"
    assert len(inline_asm_input_hazards(mfma + asm)) == 1
    assert inline_asm_input_hazards(mfma + "\ts_nop 7\n" * 3 + asm) == []
    trans = "\tv_exp_f32_e32 v3, v1\n"
    read = "\t;;#ASMSTART\n\tv_mov_b32 v4, v3\n\t;;#ASMEND\n\ts_endpgm\n"
    assert len(inline_asm_input_hazards(trans + read)) == 1
    assert inline_asm_input_hazards(trans + "\ts_nop 0\n" + read) == []
