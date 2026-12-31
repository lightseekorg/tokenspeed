# Adapted from SGLang (Apache-2.0).
"""TileLang kernels for query-sparse attention on PPU 1.5."""

import tilelang
import torch
from tilelang import language as T
from tilelang.layout import (
    Fragment,
    make_half_bank_swizzled_layout,
    make_quarter_bank_swizzled_layout,
    make_swizzled_layout,
)
from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.common import (
    _SMEM_ALIGN,
    MAX_SLOTS,
    _get_ppu_backend,
)

_FP8_HELPER_SOURCE = """
#include <tl_templates/ppu/hggc_fp8.h>
static __device__ __forceinline__ void qsa_st_e4m3x4(void* dst, float a, float b, float c, float d) {
  __hg_fp8x2_storage_t lo = __hg_cvt_float2_to_fp8x2(make_float2(a, b), __HG_SATFINITE, __HG_E4M3);
  __hg_fp8x2_storage_t hi = __hg_cvt_float2_to_fp8x2(make_float2(c, d), __HG_SATFINITE, __HG_E4M3);
  *reinterpret_cast<unsigned*>(dst) = (unsigned)lo | ((unsigned)hi << 16);
}
static __device__ __forceinline__ void qsa_softmax_e4m3x4_acc(
    void* dst, float* row_sum_ptr,
    float s0, float s1, float s2, float s3,
    float scale_log2, float neg_max) {
  float p0 = exp2f(fmaf(s0, scale_log2, neg_max));
  float p1 = exp2f(fmaf(s1, scale_log2, neg_max));
  float p2 = exp2f(fmaf(s2, scale_log2, neg_max));
  float p3 = exp2f(fmaf(s3, scale_log2, neg_max));
  __hg_fp8x2_storage_t lo = __hg_cvt_float2_to_fp8x2(make_float2(p0, p1), __HG_SATFINITE, __HG_E4M3);
  __hg_fp8x2_storage_t hi = __hg_cvt_float2_to_fp8x2(make_float2(p2, p3), __HG_SATFINITE, __HG_E4M3);
  *reinterpret_cast<unsigned*>(dst) = (unsigned)lo | ((unsigned)hi << 16);
  // Accumulate exactly the E4M3 probabilities consumed by the PV MMA.
  float2 x = __half22float2(static_cast<__half2>(__hg_cvt_fp8x2_to_halfraw2(lo, __HG_E4M3)));
  float2 y = __half22float2(static_cast<__half2>(__hg_cvt_fp8x2_to_halfraw2(hi, __HG_E4M3)));
  *row_sum_ptr += (x.x + x.y) + (y.x + y.y);
}
static __device__ __forceinline__ unsigned qsa_ld_bf16x4_to_e4m3x4(const void* src) {
  uint2 raw = *reinterpret_cast<const uint2*>(src);
  __ppu_bfloat162 lo = *reinterpret_cast<const __ppu_bfloat162*>(&raw.x);
  __ppu_bfloat162 hi = *reinterpret_cast<const __ppu_bfloat162*>(&raw.y);
  __hg_fp8x2_storage_t p0 = __tl_cvt_bfloat162_to_fp8x2(lo, __HG_E4M3);
  __hg_fp8x2_storage_t p1 = __tl_cvt_bfloat162_to_fp8x2(hi, __HG_E4M3);
  return (unsigned)p0 | ((unsigned)p1 << 16);
}
static __device__ __forceinline__ void qsa_cvt_bf16x16_to_e4m3x16(void* dst, const void* src) {
  const uint2* s = reinterpret_cast<const uint2*>(src);
  uint4 out;
  out.x = qsa_ld_bf16x4_to_e4m3x4(s + 0);
  out.y = qsa_ld_bf16x4_to_e4m3x4(s + 1);
  out.z = qsa_ld_bf16x4_to_e4m3x4(s + 2);
  out.w = qsa_ld_bf16x4_to_e4m3x4(s + 3);
  *reinterpret_cast<uint4*>(dst) = out;
}
static __device__ __forceinline__ unsigned qsa_p_word(const void* p, int i) {
  return reinterpret_cast<const unsigned*>(p)[i];
}
static __device__ __forceinline__ void qsa_st_f32x4(
    void* dst, float a, float b, float c, float d) {
  *reinterpret_cast<float4*>(dst) = make_float4(a, b, c, d);
}
static __device__ __forceinline__ void qsa_fma_f32x4(
    const void* src, float w, float* o0, float* o1, float* o2, float* o3) {
  float4 v = *reinterpret_cast<const float4*>(src);
  *o0 += w * v.x;
  *o1 += w * v.y;
  *o2 += w * v.z;
  *o3 += w * v.w;
}
"""


def _epilogue_store_source(q_per_kv: int, num_q_heads: int, head_dim: int) -> str:
    # Keep row/head division in int32; widen only the final linear offset to int64.
    return f"""
static __device__ __forceinline__ void qsa_epilogue_store(
    bfloat16_t* out, int q_base, int kv_head, int h, int d,
    float val, int num_queries) {{
  int q = q_base + h / {q_per_kv};
  if (q >= num_queries) return;
  int head = kv_head * {q_per_kv} + h % {q_per_kv};
  out[(static_cast<int64_t>(q) * {num_q_heads} + head) * {head_dim} + d] = bfloat16_t(val);
}}
static __device__ __forceinline__ void qsa_epilogue_store_x4(
    bfloat16_t* out, int q, int head, int d,
    float a, float b, float c, float e) {{
  __ppu_bfloat162 lo = __float22bfloat162_rn(make_float2(a, b));
  __ppu_bfloat162 hi = __float22bfloat162_rn(make_float2(c, e));
  uint2 packed;
  packed.x = *reinterpret_cast<const unsigned*>(&lo);
  packed.y = *reinterpret_cast<const unsigned*>(&hi);
  *reinterpret_cast<uint2*>(
      out + (static_cast<int64_t>(q) * {num_q_heads} + head) * {head_dim} + d) = packed;
}}
"""


_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    # PPU15 auto-swzl ignores kv_shared's explicit 32B/64B swizzle layout in T.gemm.
    tilelang.PassConfigKey.TL_DISABLE_LDMAT_SWZL: True,
}


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def sparse_qsa_attention(
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    topk: int,
    sm_scale: float,
    kv_dtype: torch.dtype,
    block_q: int = 5,
    stages: int = 2,
    block_n: int = 64,
    threads: int = 256,
    num_splits: int = 1,
    int64_kv_addr: bool = False,
    q_dtype: torch.dtype | None = None,
):
    target, TensorCoreIntrinEmitter = _get_ppu_backend()
    assert (
        target.get("kind") == "ppu"
    ), f"sparse_qsa_attention only supports PPU target, got {target}"

    num_queries = T.dynamic("num_queries")
    num_slots = T.dynamic("num_slots")
    num_groups = T.dynamic("num_groups")

    assert kv_dtype in (torch.bfloat16, torch.float8_e4m3fn)
    if q_dtype is None:
        q_dtype = kv_dtype
    fp8 = kv_dtype == torch.float8_e4m3fn
    if fp8:
        assert q_dtype in (
            torch.bfloat16,
            torch.float8_e4m3fn,
        ), f"FP8 KV requires BF16 or FP8 Q, got {q_dtype}"
    else:
        assert q_dtype == torch.bfloat16, f"BF16 KV requires BF16 Q, got {q_dtype}"
    q_bf16_to_fp8 = fp8 and q_dtype == torch.bfloat16

    assert num_splits in (1, 2, 4, 8, 16, 32)
    dtype = T.float8_e4m3fn if fp8 else T.bfloat16
    q_tensor_dtype = T.bfloat16 if q_bf16_to_fp8 else dtype
    elem_bytes = 1 if fp8 else 2
    _MMA_M = 16
    _MMA_N = 16
    _MMA_K = 32 if fp8 else 16
    _MMA_N_PV_FP8 = 32

    assert num_q_heads % num_kv_heads == 0
    q_per_kv = num_q_heads // num_kv_heads
    assert 1 <= block_q <= 16
    assert 1 <= stages <= 4
    assert block_n > 0 and block_n % _MMA_N == 0 and block_n % _MMA_K == 0
    num_warps = threads // 32

    _IMPORT_SOURCE = _FP8_HELPER_SOURCE + _epilogue_store_source(
        q_per_kv, num_q_heads, head_dim
    )

    m_tiles = (block_q * q_per_kv + _MMA_M - 1) // _MMA_M
    block_m = m_tiles * _MMA_M
    group_rows = block_q * q_per_kv
    assert threads % (m_tiles * 32) == 0, (
        f"threads must be m_tiles * 32 * n_warps, got threads={threads}, "
        f"m_tiles={m_tiles}, block_q={block_q}, q_per_kv={q_per_kv}"
    )
    n_warps = threads // (m_tiles * 32)
    use_shortcut = n_warps == 1
    assert block_n % (n_warps * _MMA_M) == 0, (
        f"block_n must be divisible by n_warps * 16, got block_n={block_n}, "
        f"n_warps={n_warps}"
    )
    # BF16 non-shortcut T.gemm(FullRow) relies on TileLang's fragment layout,
    # whereas FP8 non-shortcut uses explicit layouts + 1-barrier reduce_smem
    # and supports any m_tiles >= 1 and any n_warps >= 1.
    if not fp8 and not use_shortcut:
        assert (m_tiles & (m_tiles - 1)) == 0 and (n_warps & (n_warps - 1)) == 0, (
            f"BF16 n_warps > 1 requires power-of-two m_tiles and n_warps, got "
            f"m_tiles={m_tiles}, n_warps={n_warps}, threads={threads}, block_q={block_q}"
        )

    elems_per_thread_row = block_n // n_warps // 4
    n_cols_per_warp = block_n // n_warps
    n_tiles_per_warp = n_cols_per_warp // _MMA_N
    k_tiles = head_dim // _MMA_K

    fp8_score_layout = (
        Fragment(
            (block_m, block_n),
            forward_thread_fn=lambda i, j: (
                (i // _MMA_M) * (n_warps * 32)
                + (j // n_cols_per_warp) * 32
                + (i % 8) * 4
                + (j % 8) // 2
            ),
            forward_index_fn=lambda i, j: (
                ((j % n_cols_per_warp) // 8) * 4 + ((i % _MMA_M) // 8) * 2 + (j % 2)
            ),
        )
        if fp8
        else None
    )

    qk_emitter = (
        TensorCoreIntrinEmitter(
            a_dtype="float8_e4m3fn",
            b_dtype="float8_e4m3fn",
            accum_dtype="float32",
            a_transposed=False,
            b_transposed=True,
            block_row_warps=m_tiles,
            block_col_warps=1,
            warp_row_tiles=block_m // m_tiles,
            warp_col_tiles=block_n,
            chunk=head_dim,
        )
        if use_shortcut and fp8
        else None
    )

    # Padding rows point at bit 15 of UnionedMasks, requiring block_q <= 15.
    assert block_q < 16 or block_m == block_q * q_per_kv

    if fp8:
        if use_shortcut:
            pv_m_warps, pv_n_warps, pv_n_cols = num_warps, 1, head_dim
        else:
            pv_m_warps = None
            pv_load = None
            for n_pv in range(num_warps, 0, -1):
                if num_warps % n_pv != 0 or head_dim % n_pv != 0:
                    continue
                m_pv = num_warps // n_pv
                n_cols = head_dim // n_pv
                if m_tiles % m_pv != 0 or n_cols % _MMA_N_PV_FP8 != 0:
                    continue
                load = block_n * (m_pv * head_dim + n_pv * block_m)
                if pv_load is None or load < pv_load:
                    pv_m_warps, pv_n_warps, pv_n_cols = m_pv, n_pv, n_cols
                    pv_load = load
            assert pv_m_warps is not None, (
                f"no fp8 PV warp split with a multiple of {_MMA_N_PV_FP8} columns "
                f"per warp, block_m={block_m}, head_dim={head_dim}, threads={threads}"
            )
        pv_rows = m_tiles // pv_m_warps
        assert pv_n_cols % _MMA_N_PV_FP8 == 0, (
            f"fp8 PV columns per warp must be a multiple of {_MMA_N_PV_FP8}, "
            f"got {pv_n_cols}"
        )
        pv_cols = pv_n_cols // _MMA_N
        # When pv_m_warps == m_tiles (so pv_n_warps == n_warps and pv_rows == 1),
        # QK and PV assign the exact same 16-row tile (warp_id // n_warps) to
        # every warp, so output_acc rescales directly from register rescale
        # before waiting on V — eliminating row_scale smem completely.
        direct_rescale_fp8 = (not use_shortcut) and (pv_m_warps == m_tiles)
    else:
        pv_m_warps = pv_n_warps = pv_n_cols = pv_rows = pv_cols = 0
        direct_rescale_fp8 = False

    if fp8 and not use_shortcut:
        assert (
            block_n % 64 == 0
        ), "block_n must be a multiple of 64 for fp8 P half-bank swizzle"
    fp8_output_layout = (
        Fragment(
            (block_m, head_dim),
            forward_thread_fn=lambda i, j: (
                (i // (pv_rows * 16)) * pv_n_warps * 32
                + (j // pv_n_cols) * 32
                + (i % 8) * 4
                + (j % 16) // 4
            ),
            forward_index_fn=lambda i, j: (
                ((i // 16) % pv_rows) * pv_cols * 8
                + ((j // 16) % pv_cols) * 8
                + ((i % 16) // 8) * 2
                + (j % 4) // 2
                + (j % 2) * 4
            ),
        )
        if fp8
        else None
    )

    # Power-of-two ring buffer depth (>= stages + 1) replaces modulo-3 division
    # with a 1-cycle bitmask in load_slots/load_kv. Pad ring/mask shared buffers
    # to 1024-byte boundaries so swizzled kv_shared and p_shared tiles stay
    # 1024-byte aligned for conflict-free tix_ldmatrix_swzl / ptx_ldmatrix.
    ring_size = 1 << stages.bit_length()
    ring_mask = ring_size - 1
    slots_col_align = max(1, 256 // ring_size)
    union_slots_cols = tilelang.cdiv(block_n, slots_col_align) * slots_col_align
    mask_pad = tilelang.cdiv(block_n * 2, 1024) * 512

    stat_len = tilelang.cdiv(block_m * 4, _SMEM_ALIGN) * _SMEM_ALIGN // 4
    max_blocks = tilelang.cdiv(block_q * topk, block_n)
    capacity = tilelang.cdiv(block_q * topk * 4, _SMEM_ALIGN) * _SMEM_ALIGN // 4
    sm_scale_log2 = sm_scale * 1.4426950408889634
    # Fast 1-barrier reduce uses explicit fp8_score_layout; BF16 relies on
    # TileLang's T.gemm fragment inference and must access score via T.Parallel.
    use_fast_reduce = fp8 and not use_shortcut

    max_slots = (
        MAX_SLOTS
        if int64_kv_addr
        else min((2**31 - 1) // (num_kv_heads * head_dim), MAX_SLOTS)
    )
    max_queries = min((2**31 - 1) // (num_q_heads * head_dim), (2**31 - 1) // topk)

    @T.macro
    def load_slots(
        UnionedSlots,
        slot_ring,
        group_idx,
        start_block,
        fill_blocks,
        valid_blocks,
        valid_count,
        tid,
        num_threads,
        block_base,
    ):
        _RING_CHUNK = 4
        chunks_per_block = block_n // _RING_CHUNK
        fill_chunks = fill_blocks * chunks_per_block
        for p in T.unroll(tilelang.cdiv(fill_chunks, num_threads)):
            idx = tid + p * num_threads
            if idx < fill_chunks:
                block = start_block + idx // chunks_per_block
                chunk = (idx % chunks_per_block) * _RING_CHUNK
                base = (block_base + block) * block_n + chunk
                ring_idx = block & ring_mask
                if block < valid_blocks and base < valid_count:
                    T.ptx_cp_async(
                        T.access_ptr(
                            slot_ring[ring_idx, chunk],
                            "w",
                            _RING_CHUNK,
                        ),
                        T.access_ptr(
                            UnionedSlots[group_idx, base],
                            "r",
                            _RING_CHUNK,
                        ),
                        _RING_CHUNK,
                    )
                else:
                    for e in T.unroll(_RING_CHUNK):
                        slot_ring[ring_idx, chunk + e] = 1

    @T.macro
    def load_mask(
        UnionedMasks,
        mask_block,
        group_idx,
        block,
        valid_blocks,
        valid_count,
        tx,
        block_base,
    ):
        _MASK_CHUNK = 8
        chunks = block_n // _MASK_CHUNK
        for p in T.unroll(tilelang.cdiv(chunks, threads)):
            idx = tx + p * threads
            if idx < chunks:
                chunk = idx * _MASK_CHUNK
                base = (block_base + block) * block_n + chunk
                if block < valid_blocks and base < valid_count:
                    T.ptx_cp_async(
                        T.access_ptr(mask_block[chunk], "w", _MASK_CHUNK),
                        T.access_ptr(UnionedMasks[group_idx, base], "r", _MASK_CHUNK),
                        _MASK_CHUNK,
                    )
                else:
                    for e in T.unroll(_MASK_CHUNK):
                        mask_block[chunk + e] = T.cast(0, T.int16)

    @T.macro
    def load_kv(
        kv,
        kv_shared,
        indices,
        row_index,
        kv_head,
        block,
        slot,
        tx,
    ):
        _GATHER_LANES = 8
        _CP_ELEMS = 16 // elem_bytes
        assert head_dim % (_GATHER_LANES * _CP_ELEMS) == 0
        row_chunks = head_dim // _CP_ELEMS
        lane_chunks = row_chunks // _GATHER_LANES
        k_rows_per_pass = threads // _GATHER_LANES
        k_row_passes = (block_n + k_rows_per_pass - 1) // k_rows_per_pass

        use_slots_dbuf = k_row_passes > lane_chunks
        ring = block & ring_mask
        lane_row = tx // _GATHER_LANES
        lane_col = tx % _GATHER_LANES
        if use_slots_dbuf:
            slot_id = T.alloc_local((2,), T.int32)
            if lane_row < block_n:
                slot_id[0] = indices[ring, lane_row]

        for r in range(k_row_passes) if use_slots_dbuf else T.unroll(k_row_passes):
            if use_slots_dbuf and r + 1 < k_row_passes:
                row_n = lane_row + (r + 1) * k_rows_per_pass
                if row_n < block_n:
                    slot_id[(r + 1) % 2] = indices[ring, row_n]
            row = lane_row + r * k_rows_per_pass
            if row < block_n:
                src_index = slot_id[r % 2] if use_slots_dbuf else indices[ring, row]
                T.assume(src_index >= 0)
                T.assume(src_index < num_slots)
                T.assume(src_index < max_slots)
                kv_row = T.cast(src_index, T.int64) if int64_kv_addr else src_index
                for c in T.unroll(lane_chunks):
                    col = (c * _GATHER_LANES + lane_col) * _CP_ELEMS
                    T.ptx_cp_async(
                        T.access_ptr(kv_shared[slot, row, col], "w", _CP_ELEMS),
                        T.access_ptr(kv[kv_row, kv_head, col], "r", _CP_ELEMS),
                        _CP_ELEMS,
                    )

    @T.macro
    def load_q_fragment(Q, q_local, q_base, kv_head, tx):
        if fp8:
            warp_m = (tx // 32) // n_warps
            lane = tx % 32
            row_in_8 = lane // 4
            t_col = lane % 4
            if q_bf16_to_fp8:
                for octave in T.unroll(2):
                    h = warp_m * _MMA_M + octave * 8 + row_in_8
                    q_idx = T.min(q_base + h // q_per_kv, num_queries - 1)
                    head = kv_head * q_per_kv + h % q_per_kv
                    for c in T.unroll(head_dim // 16):
                        q_local[c * 2 + octave] = T.call_extern(
                            T.uint32,
                            "qsa_ld_bf16x4_to_e4m3x4",
                            T.access_ptr(Q[q_idx, head, (c * 4 + t_col) * 4], "r", 4),
                        )
            else:
                Q_u32 = T.view(
                    Q, shape=(num_queries, num_q_heads, head_dim // 4), dtype=T.uint32
                )
                for octave in T.unroll(2):
                    h = warp_m * _MMA_M + octave * 8 + row_in_8
                    q_idx = T.min(q_base + h // q_per_kv, num_queries - 1)
                    head = kv_head * q_per_kv + h % q_per_kv
                    for c in T.unroll(head_dim // 16):
                        q_local[c * 2 + octave] = Q_u32[q_idx, head, c * 4 + t_col]
        else:
            for h, col in T.Parallel(block_m, head_dim):
                q_local[h, col] = Q[
                    T.min(q_base + h // q_per_kv, num_queries - 1),
                    kv_head * q_per_kv + h % q_per_kv,
                    col,
                ]

    @T.macro
    def load_q_shared(Q, q_shared, q_base, kv_head, tx):
        _CP_ELEMS = 16 // elem_bytes
        row_chunks = head_dim // _CP_ELEMS
        total = block_m * row_chunks
        for p in T.unroll(tilelang.cdiv(total, threads)):
            idx = tx + p * threads
            if idx < total:
                row = idx // row_chunks
                col = (idx % row_chunks) * _CP_ELEMS
                q_idx = T.min(q_base + row // q_per_kv, num_queries - 1)
                head = kv_head * q_per_kv + row % q_per_kv
                if q_bf16_to_fp8:
                    T.call_extern(
                        "void",
                        "qsa_cvt_bf16x16_to_e4m3x16",
                        T.access_ptr(q_shared[row, col], "w", _CP_ELEMS),
                        T.access_ptr(Q[q_idx, head, col], "r", _CP_ELEMS),
                    )
                else:
                    T.ptx_cp_async(
                        T.access_ptr(q_shared[row, col], "w", _CP_ELEMS),
                        T.access_ptr(Q[q_idx, head, col], "r", _CP_ELEMS),
                        _CP_ELEMS,
                    )

    @T.macro
    def load_k_tile_fp8(kv_shared, k_slot, b_local, buf_idx, n_warp, k_tile, lane):
        for nt in T.unroll(n_tiles_per_warp):
            b_row = (
                n_warp * n_cols_per_warp + nt * _MMA_M + (lane & 7) + ((lane >> 4) * 8)
            )
            b_col = k_tile * 32 + (((lane >> 3) & 1) * 16)
            T.ptx_ldmatrix(
                False,
                4,
                T.access_ptr(kv_shared[k_slot, b_row, b_col], "r", 16),
                T.access_ptr(b_local[buf_idx, nt * 4], "w", 4),
            )

    @T.macro
    def matmul_qk(
        score_frag,
        kv_shared,
        k_slot,
        q_shared,
        q_local,
        mask_block,
        block,
        row_bit,
        row_mul,
        row_bit_lo,
        row_mul_lo,
        valid_count,
        tx,
        block_base,
    ):
        n_warp = (tx // 32) % n_warps if fp8 else tx // (m_tiles * 32)
        warp_m = (tx // 32) // n_warps if fp8 else (tx // 32) % m_tiles
        lane = tx % 32
        row_in_8 = lane // 4
        t_col = lane % 4
        if block_q == 1:
            for h, col in T.Parallel(block_m, block_n):
                score_frag[h, col] = T.if_then_else(
                    h < block_q * q_per_kv,
                    0,
                    -T.infinity(T.float32),
                )
            global_block = block_base + block
            if (global_block + 1) * block_n > valid_count:
                for h, col in T.Parallel(block_m, block_n):
                    score_frag[h, col] = T.if_then_else(
                        (col + global_block * block_n) < valid_count,
                        score_frag[h, col],
                        -T.infinity(T.float32),
                    )
        elif fp8 and not use_shortcut:
            # Map masked-out bits directly to IEEE-754 -inf (0xFF800000) with
            # 12 mask loads and 2 ALU ops per element (no cmp/csel/sreg pressure).
            mask_u32 = T.view(mask_block, shape=(mask_pad // 2,), dtype=T.uint32)
            for g in T.unroll(n_cols_per_warp // 8):
                col_pair = (n_warp * n_cols_per_warp + g * 8) // 2 + t_col
                inv_pair = T.bitwise_not(mask_u32[col_pair])
                base_col = col_pair * 2
                for octave in T.unroll(2):
                    h = warp_m * _MMA_M + octave * 8 + row_in_8
                    rb = row_bit_lo[octave]
                    rm = row_mul_lo[octave]
                    for c in T.unroll(2):
                        inv_m = inv_pair if c == 0 else (inv_pair >> T.uint32(16))
                        score_frag[h, base_col + c] = T.reinterpret(
                            (inv_m & rb) * rm, T.float32
                        )
        else:
            # Map masked-out bits directly to IEEE-754 -inf (0xFF800000).
            mask_u32 = T.view(mask_block, shape=(mask_pad // 2,), dtype=T.uint32)
            for h, col in T.Parallel(block_m, block_n):
                inv_pair = T.bitwise_not(mask_u32[col // 2])
                inv_mask = T.if_then_else((col & 1) == 0, inv_pair, inv_pair >> 16)
                score_frag[h, col] = T.reinterpret(
                    (inv_mask & row_bit[h]) * row_mul[h],
                    T.float32,
                )
        if use_shortcut:
            T.gemm(
                q_shared,
                kv_shared[k_slot, :, :],
                score_frag,
                transpose_B=True,
                policy=T.GemmWarpPolicy.FullRow,
            )
        elif fp8:
            b_local = T.alloc_local((1, n_tiles_per_warp * 4), T.uint32)
            for kt in T.unroll(k_tiles):
                load_k_tile_fp8(kv_shared, k_slot, b_local, 0, n_warp, kt, lane)
                for nt in T.unroll(n_tiles_per_warp):
                    c_row = warp_m * _MMA_M + (lane // 4)
                    c_col = n_warp * n_cols_per_warp + nt * _MMA_M + (lane % 4) * 2
                    T.call_extern(
                        "handle",
                        "tl::mma_sync<tl::DataType::kFloat8_e4m3, tl::DataType::kFloat8_e4m3, tl::DataType::kFloat32, 16, 16, 32, false, true>",
                        T.access_ptr(score_frag[c_row, c_col], "rw", 8),
                        T.access_ptr(q_local[kt * 4], "r", 4),
                        T.access_ptr(b_local[0, nt * 4], "r", 4),
                    )
        else:
            T.gemm(
                q_local,
                kv_shared[k_slot, :, :],
                score_frag,
                transpose_B=True,
                policy=T.GemmWarpPolicy.FullRow,
            )

    @T.macro
    def qk_step(
        j,
        k_slot,
        score,
        kv_shared,
        q_shared,
        q_local,
        union_slots,
        mask_block,
        UnionedMasks,
        group_idx,
        row_bit,
        row_mul,
        row_bit_lo,
        row_mul_lo,
        tx,
        num_blocks,
        K,
        V,
        row_index,
        kv_head,
        valid_count,
        block_base,
    ):
        qk_wait = min(stages - 1, 2) if block_q > 1 else stages - 1
        k_ahead_blocks = stages // 2
        k_ahead_is_k = stages % 2 == 0
        if block_q > 1 and j == 0:
            T.ptx_wait_group(0)
        else:
            T.ptx_wait_group(qk_wait)
        T.sync_threads()
        matmul_qk(
            score,
            kv_shared,
            k_slot,
            q_shared,
            q_local,
            mask_block,
            j,
            row_bit,
            row_mul,
            row_bit_lo,
            row_mul_lo,
            valid_count,
            tx,
            block_base,
        )
        T.sync_threads()
        if block_q > 1 and j + 1 < num_blocks:
            load_mask(
                UnionedMasks,
                mask_block,
                group_idx,
                j + 1,
                num_blocks,
                valid_count,
                tx,
                block_base,
            )
            T.ptx_commit_group()
        if j + k_ahead_blocks < num_blocks:
            load_kv(
                K if k_ahead_is_k else V,
                kv_shared,
                union_slots,
                row_index,
                kv_head,
                j + k_ahead_blocks,
                k_slot,
                tx,
            )
        T.ptx_commit_group()

    @T.macro
    def fast_reduce_max_and_softmax_fp8(
        j,
        score,
        row_max_local,
        row_sum_local,
        rescale_local,
        reduce_smem,
        row_scale,
        p_shared,
        output_acc,
        tx,
    ):
        warp_id = tx // 32
        warp_m = warp_id // n_warps
        n_warp = warp_id % n_warps
        lane = tx % 32
        row_in_8 = lane // 4
        t_col = lane % 4
        m_val = T.alloc_local((2,), T.float32)
        cur = T.alloc_var(T.float32)
        new_max = T.alloc_var(T.float32)

        # 1. Local + 4-lane intra-warp max reduction (zero barriers, branch-free).
        for octave in T.unroll(2):
            h = warp_m * _MMA_M + octave * 8 + row_in_8
            cur = row_max_local[octave]
            for g in T.unroll(n_cols_per_warp // 8):
                c0 = n_warp * n_cols_per_warp + g * 8 + t_col * 2
                for c in T.unroll(2):
                    cur = T.max(cur, score[h, c0 + c])
            cur = T.max(cur, T.shfl_xor(cur, 2))
            cur = T.max(cur, T.shfl_xor(cur, 1))
            m_val[octave] = cur
            reduce_smem[n_warp, h * 4 + t_col] = cur

        # 2. Single barrier for cross-warp max reduction.
        T.sync_threads()

        # 3. Combine across n_warps & compute rescale (branch-free across lanes).
        for octave in T.unroll(2):
            h = warp_m * _MMA_M + octave * 8 + row_in_8
            prev_max = row_max_local[octave]
            new_max = m_val[octave]
            if n_warps == 2:
                new_max = T.max(new_max, reduce_smem[1 - n_warp, h * 4 + t_col])
            else:
                for w in T.unroll(n_warps):
                    new_max = T.max(new_max, reduce_smem[w, h * 4 + t_col])
            row_max_local[octave] = new_max
            rescale_local[octave] = T.exp2((prev_max - new_max) * sm_scale_log2)
            if not direct_rescale_fp8:
                row_scale[h * 4 + t_col] = rescale_local[octave]

        # 4. Fuse exp2 + e4m3 store + row_sum accumulation (branch-free).
        for octave in T.unroll(2):
            h = warp_m * _MMA_M + octave * 8 + row_in_8
            neg_max = 8.0 - row_max_local[octave] * sm_scale_log2
            row_sum_local[octave] = row_sum_local[octave] * rescale_local[octave]
            for g in T.unroll(n_cols_per_warp // 16):
                base = n_warp * n_cols_per_warp + g * 16
                dst = base + t_col * 4
                lo = base + t_col * 2
                hi = lo + 8
                T.call_extern(
                    "void",
                    "qsa_softmax_e4m3x4_acc",
                    T.access_ptr(p_shared[h, dst], "w", 4),
                    T.access_ptr(row_sum_local[octave], "rw", 1),
                    score[h, lo],
                    score[h, lo + 1],
                    score[h, hi],
                    score[h, hi + 1],
                    T.float32(sm_scale_log2),
                    neg_max,
                )

        # Overlap output_acc rescaling with in-flight V cp.async when pv_m_warps == m_tiles.
        if direct_rescale_fp8:
            if j > 0:
                m_base = warp_m * _MMA_M
                n_base = n_warp * pv_n_cols
                for octave in T.unroll(2):
                    h = m_base + octave * 8 + row_in_8
                    s = rescale_local[octave]
                    for ct in T.unroll(pv_cols):
                        d_base = n_base + ct * 16 + t_col * 4
                        for k in T.unroll(4):
                            output_acc[h, d_base + k] = output_acc[h, d_base + k] * s

    @T.macro
    def softmax_step_generic(score, rescale, row_max, row_sum, p_shared, p_local):
        for h in T.Parallel(block_m):
            row_sum[h] = row_sum[h] * rescale[h]
        for h, col in T.Parallel(block_m, block_n):
            if fp8:
                # +8 bias scales max weight to 256 < 448 (E4M3 range).
                p = T.exp2(
                    score[h, col] * sm_scale_log2 + (8.0 - row_max[h] * sm_scale_log2)
                )
            else:
                p = T.exp2(score[h, col] * sm_scale_log2 - row_max[h] * sm_scale_log2)
            score[h, col] = T.Cast(T.float32, T.Cast(dtype, p)) if fp8 else p
            if not use_shortcut:
                p_shared[h, col] = p
        for h, col in T.Parallel(block_m, block_n):
            row_sum[h] = row_sum[h] + score[h, col]
        if use_shortcut:
            T.copy(score, p_local)

    @T.macro
    def pv_gemm_fp8_reg(p_local, kv_shared, v_slot, output_acc):
        A_atom = T.alloc_local((pv_rows * 16,), dtype)
        B_atom = T.alloc_local((4,), T.uint32)
        raw_low = T.alloc_local((4,), T.uint32)
        raw_high = T.alloc_local((4,), T.uint32)
        for ki in T.unroll(block_n // 32):
            for mi in T.unroll(pv_rows):
                base = mi * (block_n // 16) * 2 + ki * 4
                word0 = T.call_extern(T.uint32, "qsa_p_word", p_local.data, base)
                word1 = T.call_extern(T.uint32, "qsa_p_word", p_local.data, base + 1)
                word2 = T.call_extern(T.uint32, "qsa_p_word", p_local.data, base + 2)
                word3 = T.call_extern(T.uint32, "qsa_p_word", p_local.data, base + 3)
                A_atom.vstore(
                    [mi * 16],
                    T.reinterpret(
                        T.call_pure_extern(
                            T.uint32, "__byte_perm", word0, word1, 0x5410
                        ),
                        "float8_e4m3fnx4",
                    ),
                )
                A_atom.vstore(
                    [mi * 16 + 4],
                    T.reinterpret(
                        T.call_pure_extern(
                            T.uint32, "__byte_perm", word0, word1, 0x7632
                        ),
                        "float8_e4m3fnx4",
                    ),
                )
                A_atom.vstore(
                    [mi * 16 + 8],
                    T.reinterpret(
                        T.call_pure_extern(
                            T.uint32, "__byte_perm", word2, word3, 0x5410
                        ),
                        "float8_e4m3fnx4",
                    ),
                )
                A_atom.vstore(
                    [mi * 16 + 12],
                    T.reinterpret(
                        T.call_pure_extern(
                            T.uint32, "__byte_perm", word2, word3, 0x7632
                        ),
                        "float8_e4m3fnx4",
                    ),
                )
            for pair in T.unroll(head_dim // 32):
                T.tix_ldmatrix_swzl(
                    True,
                    4,
                    T.access_ptr(kv_shared[v_slot, ki * 32, pair * 32], "r", 16),
                    T.access_ptr(raw_low[0], "w", 4),
                    1,
                    False,
                )
                T.tix_ldmatrix_swzl(
                    True,
                    4,
                    T.access_ptr(kv_shared[v_slot, ki * 32 + 16, pair * 32], "r", 16),
                    T.access_ptr(raw_high[0], "w", 4),
                    1,
                    False,
                )
                for half in T.unroll(2):
                    lo0 = raw_low[half * 2]
                    lo1 = raw_low[half * 2 + 1]
                    hi0 = raw_high[half * 2]
                    hi1 = raw_high[half * 2 + 1]
                    B_atom[0] = T.call_pure_extern(
                        T.uint32, "__byte_perm", lo0, lo1, 0x6420
                    )
                    B_atom[1] = T.call_pure_extern(
                        T.uint32, "__byte_perm", hi0, hi1, 0x6420
                    )
                    B_atom[2] = T.call_pure_extern(
                        T.uint32, "__byte_perm", lo0, lo1, 0x7531
                    )
                    B_atom[3] = T.call_pure_extern(
                        T.uint32, "__byte_perm", hi0, hi1, 0x7531
                    )
                    for mi in T.unroll(pv_rows):
                        T.ptx_mma(
                            T.float32,
                            "m16n16k32",
                            "row",
                            "col",
                            "e4m3",
                            "e4m3",
                            "fp32",
                            A_atom.data,
                            mi * 16,
                            B_atom.data,
                            0,
                            output_acc.data,
                            (mi * pv_cols + pair * 2 + half) * 8,
                            T.bool(False),
                        )

    @T.macro
    def pv_gemm_fp8_shared(p_shared, kv_shared, v_slot, output_acc, tx):
        A_atom = T.alloc_local((pv_rows * 4,), T.uint32)
        B_atom = T.alloc_local((4,), T.uint32)
        raw_low = T.alloc_local((4,), T.uint32)
        raw_high = T.alloc_local((4,), T.uint32)
        warp_id = tx // 32
        warp_m = warp_id // pv_n_warps
        warp_n = warp_id % pv_n_warps
        m_base = warp_m * pv_rows * 16
        n_base = warp_n * pv_n_cols

        for ki in T.serial(block_n // 32):
            for mi in T.unroll(pv_rows):
                T.tix_ldmatrix_swzl(
                    False,
                    4,
                    T.access_ptr(p_shared[m_base + mi * 16, ki * 32], "r", 16),
                    T.access_ptr(A_atom[mi * 4], "w", 4),
                    1,
                    False,
                )
            for pair in T.unroll(pv_n_cols // 32):
                v_col = n_base + pair * 32
                T.tix_ldmatrix_swzl(
                    True,
                    4,
                    T.access_ptr(kv_shared[v_slot, ki * 32, v_col], "r", 16),
                    T.access_ptr(raw_low[0], "w", 4),
                    1,
                    False,
                )
                T.tix_ldmatrix_swzl(
                    True,
                    4,
                    T.access_ptr(kv_shared[v_slot, ki * 32 + 16, v_col], "r", 16),
                    T.access_ptr(raw_high[0], "w", 4),
                    1,
                    False,
                )
                for half in T.unroll(2):
                    lo0 = raw_low[half * 2]
                    lo1 = raw_low[half * 2 + 1]
                    hi0 = raw_high[half * 2]
                    hi1 = raw_high[half * 2 + 1]
                    B_atom[0] = T.call_pure_extern(
                        T.uint32, "__byte_perm", lo0, lo1, 0x6420
                    )
                    B_atom[1] = T.call_pure_extern(
                        T.uint32, "__byte_perm", hi0, hi1, 0x6420
                    )
                    B_atom[2] = T.call_pure_extern(
                        T.uint32, "__byte_perm", lo0, lo1, 0x7531
                    )
                    B_atom[3] = T.call_pure_extern(
                        T.uint32, "__byte_perm", hi0, hi1, 0x7531
                    )
                    for mi in T.unroll(pv_rows):
                        T.ptx_mma(
                            T.float32,
                            "m16n16k32",
                            "row",
                            "col",
                            "e4m3",
                            "e4m3",
                            "fp32",
                            A_atom.data,
                            mi * 4,
                            B_atom.data,
                            0,
                            output_acc.data,
                            (mi * pv_cols + pair * 2 + half) * 8,
                            T.bool(False),
                        )

    @T.macro
    def pv_step(
        j,
        v_slot,
        p_shared,
        p_local,
        kv_shared,
        output_acc,
        union_slots,
        tx,
        num_blocks,
        K,
        V,
        row_index,
        kv_head,
        UnionedSlots,
        group_idx,
        valid_count,
        row_scale,
        group_scale,
        rescale,
        block_base,
    ):
        v_ahead_blocks = (stages + 1) // 2
        v_ahead_is_k = stages % 2 == 1
        tile_acc = T.alloc_fragment((block_m, head_dim), T.float32) if fp8 else None
        if fp8:
            T.annotate_layout({tile_acc: fp8_output_layout})
            T.fill(tile_acc, 0)
        if use_shortcut:
            if j > 0:
                for h, d in T.Parallel(block_m, head_dim):
                    output_acc[h, d] = output_acc[h, d] * rescale[h]
            T.ptx_wait_group(stages - 1)
            T.sync_threads()
            if fp8:
                pv_gemm_fp8_reg(p_local, kv_shared, v_slot, tile_acc)
                for h, d in T.Parallel(block_m, head_dim):
                    output_acc[h, d] += tile_acc[h, d]
            else:
                T.gemm(
                    p_local,
                    kv_shared[v_slot, :, :],
                    output_acc,
                    policy=T.GemmWarpPolicy.FullRow,
                )
        else:
            T.ptx_wait_group(stages - 1)
            T.sync_threads()
            if fp8:
                if (not direct_rescale_fp8) and j > 0:
                    warp_id = tx // 32
                    warp_m = warp_id // pv_n_warps
                    warp_n = warp_id % pv_n_warps
                    m_base = warp_m * pv_rows * 16
                    n_base = warp_n * pv_n_cols
                    lane = tx % 32
                    row_in_8 = lane // 4
                    t_col = lane % 4
                    for mi in T.unroll(pv_rows):
                        for octave in T.unroll(2):
                            h = m_base + mi * 16 + octave * 8 + row_in_8
                            s = row_scale[h * 4 + t_col]
                            for ct in T.unroll(pv_cols):
                                d_base = n_base + ct * 16 + t_col * 4
                                for k in T.unroll(4):
                                    output_acc[h, d_base + k] = (
                                        output_acc[h, d_base + k] * s
                                    )
                pv_gemm_fp8_shared(p_shared, kv_shared, v_slot, tile_acc, tx)
                for h, d in T.Parallel(block_m, head_dim):
                    output_acc[h, d] += tile_acc[h, d]
            else:
                if j > 0:
                    for h in T.Parallel(block_m):
                        group_scale[h] = row_scale[h * 4]
                    for h, d in T.Parallel(block_m, head_dim):
                        output_acc[h, d] = output_acc[h, d] * group_scale[h]
                T.gemm(
                    p_shared,
                    kv_shared[v_slot, :, :],
                    output_acc,
                    policy=(
                        T.GemmWarpPolicy.FullCol
                        if head_dim % (_MMA_M * (threads // 32)) == 0
                        else T.GemmWarpPolicy.Square
                    ),
                )
        T.sync_threads()
        if j + v_ahead_blocks < num_blocks:
            load_kv(
                K if v_ahead_is_k else V,
                kv_shared,
                union_slots,
                row_index,
                kv_head,
                j + v_ahead_blocks,
                v_slot,
                tx,
            )
        if j + stages + 1 < num_blocks:
            load_slots(
                UnionedSlots,
                union_slots,
                group_idx,
                j + stages + 1,
                1,
                num_blocks,
                valid_count,
                tx,
                threads,
                block_base,
            )
        T.ptx_commit_group()

    @T.macro
    def prologue_gather_kv(t, kv, kv_shared, union_slots, row_index, kv_head, tx):
        load_kv(
            kv,
            kv_shared,
            union_slots,
            row_index,
            kv_head,
            t // 2,
            t,
            tx,
        )
        T.ptx_commit_group()

    def prologue_gathers_kv(kv_shared, union_slots, row_index, kv_head, K, V, tx):
        for t in range(stages):
            prologue_gather_kv(
                t,
                K if t % 2 == 0 else V,
                kv_shared,
                union_slots,
                row_index,
                kv_head,
                tx,
            )

    @T.macro
    def store_output(Output, output_acc, inv_sum, q_base, kv_head, tx):
        if fp8:
            # In fp8_output_layout, each thread owns 4 consecutive columns
            # [d_base .. d_base+3] of each owned row -> vectorized 64-bit stores
            # with hoisted row bounds and inv_sum loads.
            warp_id = tx // 32
            warp_m = warp_id // pv_n_warps
            warp_n = warp_id % pv_n_warps
            m_base = warp_m * pv_rows * 16
            n_base = warp_n * pv_n_cols
            lane = tx % 32
            row_in_8 = lane // 4
            t_col = lane % 4
            for mi in T.unroll(pv_rows):
                for octave in T.unroll(2):
                    h = m_base + mi * 16 + octave * 8 + row_in_8
                    if h < group_rows:
                        q_idx = q_base + h // q_per_kv
                        if q_idx < num_queries:
                            head = kv_head * q_per_kv + h % q_per_kv
                            inv_s = inv_sum[h]
                            for ct in T.unroll(pv_cols):
                                d_base = n_base + ct * 16 + t_col * 4
                                T.call_extern(
                                    "void",
                                    "qsa_epilogue_store_x4",
                                    T.access_ptr(Output[0, 0, 0], "w", 1),
                                    q_idx,
                                    head,
                                    d_base,
                                    output_acc[h, d_base] * inv_s,
                                    output_acc[h, d_base + 1] * inv_s,
                                    output_acc[h, d_base + 2] * inv_s,
                                    output_acc[h, d_base + 3] * inv_s,
                                )
        else:
            for h, d in T.Parallel(group_rows, head_dim):
                if q_base + h // q_per_kv < num_queries:
                    Output[
                        q_base + h // q_per_kv,
                        kv_head * q_per_kv + h % q_per_kv,
                        d,
                    ] = (
                        output_acc[h, d] * inv_sum[h]
                    )

    @T.prim_func
    def _sparse_qsa_fwd(
        Q: T.Tensor((num_queries, num_q_heads, head_dim), q_tensor_dtype),
        K: T.Tensor((num_slots, num_kv_heads, head_dim), dtype),
        V: T.Tensor((num_slots, num_kv_heads, head_dim), dtype),
        UnionedSlots: T.Tensor((num_groups, capacity), T.int32),
        UnionedMasks: T.Tensor((num_groups, capacity), T.int16),
        Count: T.Tensor((num_groups,), T.int32),
        PartialMax: T.Tensor(
            (num_groups, num_kv_heads, num_splits, group_rows), T.float32
        ),
        PartialSum: T.Tensor(
            (num_groups, num_kv_heads, num_splits, group_rows), T.float32
        ),
        PartialAcc: T.Tensor(
            (num_groups, num_kv_heads, num_splits, group_rows, head_dim),
            T.float32,
        ),
        Counters: T.Tensor((num_groups, num_kv_heads), T.int32),
        Output: T.Tensor((num_queries, num_q_heads, head_dim), T.bfloat16),
    ):
        # Place query groups on blockIdx.x so adjacent SMs co-schedule nearby
        # groups sharing the same kv_head (maximizing L2 KV hit rate in prefill
        # and multi-query verify).
        if num_splits == 1:
            kernel_grid = (T.ceildiv(num_queries, block_q), num_kv_heads)
        else:
            kernel_grid = (
                T.ceildiv(num_queries, block_q),
                num_kv_heads,
                num_splits,
            )
        with T.Kernel(*kernel_grid, threads=threads) as block_ids:
            grid_x = block_ids[1]
            grid_y = block_ids[0]
            T.assume(num_slots <= max_slots)

            kv_shared = T.alloc_shared((stages, block_n, head_dim), dtype)
            q_shared = (
                T.alloc_shared((block_m, head_dim), dtype) if use_shortcut else None
            )
            q_local = (
                None
                if use_shortcut
                else (
                    T.alloc_local((head_dim // 8,), T.uint32)
                    if fp8
                    else T.alloc_fragment((block_m, head_dim), dtype)
                )
            )
            p_shared = (
                None if use_shortcut else T.alloc_shared((block_m, block_n), dtype)
            )
            p_local = (
                T.alloc_fragment((block_m, block_n), dtype) if use_shortcut else None
            )
            reduce_smem = (
                T.alloc_shared((n_warps, block_m * 4), T.float32)
                if use_fast_reduce
                else None
            )
            row_scale = (
                None
                if (use_shortcut or direct_rescale_fp8)
                else T.alloc_shared((block_m * 4,), T.float32)
            )
            inv_sum = T.alloc_shared((stat_len,), T.float32)
            union_slots = T.alloc_shared((ring_size, union_slots_cols), T.int32)
            mask_block = T.alloc_shared((mask_pad,), T.int16) if block_q > 1 else None
            score = T.alloc_fragment((block_m, block_n), T.float32)
            layouts = {
                kv_shared: (
                    make_half_bank_swizzled_layout(kv_shared)
                    if elem_bytes == 1
                    else make_quarter_bank_swizzled_layout(kv_shared)
                ),
            }
            if use_shortcut:
                layouts[q_shared] = make_swizzled_layout(q_shared)
                if fp8:
                    layouts[p_local] = qk_emitter.make_mma_store_layout(p_local)
            else:
                if fp8:
                    layouts[score] = fp8_score_layout
                    layouts[p_shared] = make_half_bank_swizzled_layout(p_shared)
            output_acc = T.alloc_fragment((block_m, head_dim), T.float32)
            if fp8:
                layouts[output_acc] = fp8_output_layout
            T.annotate_layout(layouts)

            row_bit = (
                T.alloc_fragment((block_m,), T.int32) if not use_fast_reduce else None
            )
            row_mul = (
                T.alloc_fragment((block_m,), T.uint32) if not use_fast_reduce else None
            )
            row_bit_lo = T.alloc_local((2,), T.uint32) if use_fast_reduce else None
            row_mul_lo = T.alloc_local((2,), T.uint32) if use_fast_reduce else None
            row_max = (
                T.alloc_fragment((block_m,), T.float32) if not use_fast_reduce else None
            )
            previous_max = (
                T.alloc_fragment((block_m,), T.float32) if not use_fast_reduce else None
            )
            rescale = (
                T.alloc_fragment((block_m,), T.float32) if not use_fast_reduce else None
            )
            row_sum = (
                T.alloc_fragment((block_m,), T.float32) if not use_fast_reduce else None
            )
            row_max_local = T.alloc_local((2,), T.float32) if use_fast_reduce else None
            row_sum_local = T.alloc_local((2,), T.float32) if use_fast_reduce else None
            rescale_local = T.alloc_local((2,), T.float32) if use_fast_reduce else None
            group_scale = (
                T.alloc_fragment((block_m,), T.float32)
                if (not use_shortcut and not fp8)
                else None
            )
            if num_splits > 1:
                # Allocate after swizzled tiles to preserve their alignment.
                last_arrival = T.alloc_shared((1,), T.int32)
                split_weights = (
                    T.alloc_shared((num_splits, block_m), T.float32) if fp8 else None
                )
                merged_max = (
                    T.alloc_fragment((block_m,), T.float32) if not fp8 else None
                )
                merged_sum = (
                    T.alloc_fragment((block_m,), T.float32) if not fp8 else None
                )
            row_index = T.alloc_var(T.int32)
            num_union_local = T.alloc_var(T.int32)

            tx = T.get_thread_binding()
            kv_head = grid_x
            q_base = grid_y * block_q
            T.assume(num_queries <= max_queries)
            T.assume(q_base >= 0)
            T.assume(q_base < max_queries)

            num_union_local = Count[grid_y]
            if num_splits == 1:
                block_base = 0
                num_blocks = (num_union_local + block_n - 1) // block_n
                T.assume(num_blocks >= 0)
            else:
                split_idx = block_ids[2]
                union_blocks = (num_union_local + block_n - 1) // block_n
                blocks_per_split = (union_blocks + num_splits - 1) // num_splits
                block_base = split_idx * blocks_per_split
                num_blocks = T.max(
                    T.min(union_blocks - block_base, blocks_per_split), 0
                )
                T.assume(num_blocks >= 0)
            T.assume(num_blocks <= max_blocks)

            if fp8:
                T.import_source(_IMPORT_SOURCE)

            load_slots(
                UnionedSlots,
                union_slots,
                grid_y,
                0,
                stages + 1,
                num_blocks,
                num_union_local,
                tx,
                threads,
                block_base,
            )
            T.ptx_commit_group()

            if use_shortcut and not q_bf16_to_fp8:
                load_q_shared(Q, q_shared, q_base, kv_head, tx)
                T.ptx_commit_group()

            T.ptx_wait_group(1 if (use_shortcut and not q_bf16_to_fp8) else 0)
            T.sync_threads()
            prologue_gathers_kv(kv_shared, union_slots, row_index, kv_head, K, V, tx)
            if block_q > 1:
                # The mask can alias the slot ring in shared memory.
                # Every warp must finish reading its gather addresses first.
                T.sync_threads()
                load_mask(
                    UnionedMasks,
                    mask_block,
                    grid_y,
                    0,
                    num_blocks,
                    num_union_local,
                    tx,
                    block_base,
                )
                T.ptx_commit_group()

            if use_shortcut and q_bf16_to_fp8:
                # Overlaps BF16->FP8 Q conversion with prologue K/V cp.async gathers.
                load_q_shared(Q, q_shared, q_base, kv_head, tx)
            elif not use_shortcut:
                load_q_fragment(Q, q_local, q_base, kv_head, tx)

            if fp8 and not use_shortcut:
                if block_q > 1:
                    warp_m_init = (tx // 32) // n_warps
                    row_in_8_init = (tx % 32) // 4
                    for octave in T.unroll(2):
                        h_init = warp_m_init * _MMA_M + octave * 8 + row_in_8_init
                        bit_pos = T.cast(
                            T.if_then_else(
                                h_init // q_per_kv < block_q, h_init // q_per_kv, 15
                            ),
                            T.uint32,
                        )
                        rb = T.shift_left(T.cast(1, T.uint32), bit_pos)
                        row_bit_lo[octave] = rb
                        row_mul_lo[octave] = T.shift_right(
                            T.cast(0xFF800000, T.uint32), bit_pos
                        )
            else:
                for h in T.Parallel(block_m):
                    bit_pos = T.cast(
                        T.if_then_else(h // q_per_kv < block_q, h // q_per_kv, 15),
                        T.uint32,
                    )
                    row_bit[h] = T.shift_left(T.cast(1, T.uint32), bit_pos)
                    row_mul[h] = T.shift_right(T.cast(0xFF800000, T.uint32), bit_pos)

            if not use_fast_reduce:
                T.fill(row_sum, 0)
                T.fill(row_max, -(2**30))
            else:
                for octave in T.unroll(2):
                    row_sum_local[octave] = 0.0
                    row_max_local[octave] = -(2**30)
            T.fill(output_acc, 0)

            if use_shortcut and not q_bf16_to_fp8:
                T.ptx_wait_group(stages + (1 if block_q > 1 else 0))
                T.sync_threads()

            for j in T.serial(num_blocks):
                k_slot = T.truncmod(2 * j, stages)
                v_slot = T.truncmod(2 * j + 1, stages)
                qk_step(
                    j,
                    k_slot,
                    score,
                    kv_shared,
                    q_shared,
                    q_local,
                    union_slots,
                    mask_block,
                    UnionedMasks,
                    grid_y,
                    row_bit,
                    row_mul,
                    row_bit_lo,
                    row_mul_lo,
                    tx,
                    num_blocks,
                    K,
                    V,
                    row_index,
                    kv_head,
                    num_union_local,
                    block_base,
                )

                if use_fast_reduce:
                    fast_reduce_max_and_softmax_fp8(
                        j,
                        score,
                        row_max_local,
                        row_sum_local,
                        rescale_local,
                        reduce_smem,
                        row_scale,
                        p_shared,
                        output_acc,
                        tx,
                    )
                else:
                    T.copy(row_max, previous_max)
                    T.reduce_max(score, row_max, dim=1, clear=False, batch=2)
                    for h in T.Parallel(block_m):
                        rescale[h] = T.exp2(
                            (previous_max[h] - row_max[h]) * sm_scale_log2
                        )
                        if not use_shortcut:
                            row_scale[h * 4 + tx % 4] = rescale[h]
                    softmax_step_generic(
                        score, rescale, row_max, row_sum, p_shared, p_local
                    )

                pv_step(
                    j,
                    v_slot,
                    p_shared,
                    p_local,
                    kv_shared,
                    output_acc,
                    union_slots,
                    tx,
                    num_blocks,
                    K,
                    V,
                    row_index,
                    kv_head,
                    UnionedSlots,
                    grid_y,
                    num_union_local,
                    row_scale,
                    group_scale,
                    rescale,
                    block_base,
                )

            # Drain any unreached prologue gathers before reusing smem in epilogue.
            T.ptx_wait_group(0)
            T.sync_threads()

            n_warp_ep = (tx // 32) % n_warps if fp8 else tx // (m_tiles * 32)
            warp_m_ep = (tx // 32) // n_warps if fp8 else (tx // 32) % m_tiles
            lane_ep = tx % 32
            row_in_8_ep = lane_ep // 4
            t_col_ep = lane_ep % 4
            s_val_ep = T.alloc_var(T.float32)
            tot_ep = T.alloc_var(T.float32)

            if not use_fast_reduce:
                for h, col in T.Parallel(block_m, block_n):
                    score[h, col] = row_sum[h]
                T.reduce_sum(score, row_sum, dim=1, batch=2)
            else:
                for octave in T.unroll(2):
                    h = warp_m_ep * _MMA_M + octave * 8 + row_in_8_ep
                    s_val_ep = row_sum_local[octave]
                    s_val_ep = s_val_ep + T.shfl_xor(s_val_ep, 2)
                    s_val_ep = s_val_ep + T.shfl_xor(s_val_ep, 1)
                    reduce_smem[n_warp_ep, h * 4 + t_col_ep] = s_val_ep
                T.sync_threads()
                if n_warp_ep == 0 and t_col_ep == 0:
                    for octave in T.unroll(2):
                        h = warp_m_ep * _MMA_M + octave * 8 + row_in_8_ep
                        tot_ep = 0.0
                        for w in T.unroll(n_warps):
                            tot_ep = tot_ep + reduce_smem[w, h * 4]
                        row_sum_local[octave] = tot_ep

            if num_splits == 1:
                if not use_fast_reduce:
                    for h in T.Parallel(block_m):
                        inv_sum[h] = T.if_then_else(
                            row_sum[h] > 0,
                            float(elems_per_thread_row) / row_sum[h],
                            0.0,
                        )
                else:
                    if n_warp_ep == 0 and t_col_ep == 0:
                        for octave in T.unroll(2):
                            h = warp_m_ep * _MMA_M + octave * 8 + row_in_8_ep
                            inv_sum[h] = T.if_then_else(
                                row_sum_local[octave] > 0,
                                1.0 / row_sum_local[octave],
                                0.0,
                            )
                T.sync_threads()
                store_output(Output, output_acc, inv_sum, q_base, kv_head, tx)
            else:
                if not use_fast_reduce:
                    for h in T.Parallel(block_m):
                        if h < group_rows:
                            PartialMax[grid_y, kv_head, split_idx, h] = row_max[h]
                            PartialSum[grid_y, kv_head, split_idx, h] = row_sum[h]
                else:
                    if n_warp_ep == 0 and t_col_ep == 0:
                        for octave in T.unroll(2):
                            h = warp_m_ep * _MMA_M + octave * 8 + row_in_8_ep
                            if h < group_rows:
                                PartialMax[grid_y, kv_head, split_idx, h] = (
                                    row_max_local[octave]
                                )
                                PartialSum[grid_y, kv_head, split_idx, h] = (
                                    row_sum_local[octave]
                                )
                warp_id_sp = tx // 32
                warp_m_pv = warp_id_sp // pv_n_warps if fp8 else 0
                warp_n_pv = warp_id_sp % pv_n_warps if fp8 else 0
                m_base_pv = warp_m_pv * pv_rows * 16
                n_base_pv = warp_n_pv * pv_n_cols
                if fp8:
                    for mi in T.unroll(pv_rows):
                        for octave in T.unroll(2):
                            h = m_base_pv + mi * 16 + octave * 8 + row_in_8_ep
                            if h < group_rows:
                                for ct in T.unroll(pv_cols):
                                    d_base = n_base_pv + ct * 16 + t_col_ep * 4
                                    T.call_extern(
                                        "void",
                                        "qsa_st_f32x4",
                                        T.access_ptr(
                                            PartialAcc[
                                                grid_y, kv_head, split_idx, h, d_base
                                            ],
                                            "w",
                                            4,
                                        ),
                                        output_acc[h, d_base],
                                        output_acc[h, d_base + 1],
                                        output_acc[h, d_base + 2],
                                        output_acc[h, d_base + 3],
                                    )
                else:
                    for h, d in T.Parallel(group_rows, head_dim):
                        PartialAcc[grid_y, kv_head, split_idx, h, d] = output_acc[h, d]
                T.sync_threads()
                if tx == 0:
                    arrival = T.atomic_add(
                        Counters[grid_y, kv_head],
                        1,
                        memory_order="acq_rel",
                        return_prev=True,
                    )
                    last_arrival[0] = T.if_then_else(arrival == num_splits - 1, 1, 0)
                T.sync_threads()
                if last_arrival[0] == 1:
                    if fp8:
                        # Single-barrier split merge: compute all split weights &
                        # inv_sum in one pass, then vector-accumulate PartialAcc.
                        pmax_local = T.alloc_local((num_splits,), T.float32)
                        m_max_sp = T.alloc_var(T.float32)
                        m_sum_sp = T.alloc_var(T.float32)
                        sum_scale = float(elems_per_thread_row) if use_shortcut else 1.0
                        if tx < group_rows:
                            m_max_sp = -(2**30)
                            for part in T.unroll(num_splits):
                                pm = PartialMax[grid_y, kv_head, part, tx]
                                pmax_local[part] = pm
                                m_max_sp = T.max(m_max_sp, pm)
                            m_sum_sp = 0.0
                            for part in T.unroll(num_splits):
                                w = T.exp2(
                                    (pmax_local[part] - m_max_sp) * sm_scale_log2
                                )
                                split_weights[part, tx] = w
                                m_sum_sp = (
                                    m_sum_sp + w * PartialSum[grid_y, kv_head, part, tx]
                                )
                            inv_sum[tx] = T.if_then_else(
                                m_sum_sp > 0, sum_scale / m_sum_sp, 0.0
                            )
                        T.sync_threads()
                        T.fill(output_acc, 0)
                        for part in T.unroll(num_splits):
                            for mi in T.unroll(pv_rows):
                                for octave in T.unroll(2):
                                    h = m_base_pv + mi * 16 + octave * 8 + row_in_8_ep
                                    if h < group_rows:
                                        w = split_weights[part, h]
                                        for ct in T.unroll(pv_cols):
                                            d_base = n_base_pv + ct * 16 + t_col_ep * 4
                                            T.call_extern(
                                                "void",
                                                "qsa_fma_f32x4",
                                                T.access_ptr(
                                                    PartialAcc[
                                                        grid_y, kv_head, part, h, d_base
                                                    ],
                                                    "r",
                                                    4,
                                                ),
                                                w,
                                                T.access_ptr(
                                                    output_acc[h, d_base], "rw", 1
                                                ),
                                                T.access_ptr(
                                                    output_acc[h, d_base + 1], "rw", 1
                                                ),
                                                T.access_ptr(
                                                    output_acc[h, d_base + 2], "rw", 1
                                                ),
                                                T.access_ptr(
                                                    output_acc[h, d_base + 3], "rw", 1
                                                ),
                                            )
                        store_output(Output, output_acc, inv_sum, q_base, kv_head, tx)
                    else:
                        sum_scale = float(elems_per_thread_row)
                        T.fill(merged_max, -(2**30))
                        T.fill(merged_sum, 0)
                        T.fill(output_acc, 0)
                        for part in T.serial(num_splits):
                            for h in T.Parallel(block_m):
                                if h < group_rows:
                                    merged_max[h] = T.max(
                                        merged_max[h],
                                        PartialMax[grid_y, kv_head, part, h],
                                    )
                        for part in T.serial(num_splits):
                            for h in T.Parallel(block_m):
                                if h < group_rows:
                                    weight = T.exp2(
                                        (
                                            PartialMax[grid_y, kv_head, part, h]
                                            - merged_max[h]
                                        )
                                        * sm_scale_log2
                                    )
                                    inv_sum[h] = weight
                                    merged_sum[h] += (
                                        weight * PartialSum[grid_y, kv_head, part, h]
                                    )
                            T.sync_threads()
                            for h, d in T.Parallel(group_rows, head_dim):
                                output_acc[h, d] += (
                                    inv_sum[h] * PartialAcc[grid_y, kv_head, part, h, d]
                                )
                            T.sync_threads()
                        for h in T.Parallel(block_m):
                            if h < group_rows:
                                inv_sum[h] = T.if_then_else(
                                    merged_sum[h] > 0,
                                    sum_scale / merged_sum[h],
                                    0.0,
                                )
                        T.sync_threads()
                        store_output(Output, output_acc, inv_sum, q_base, kv_head, tx)
                    T.sync_threads()
                    if tx == 0:
                        T.atomic_store(
                            Counters[grid_y, kv_head],
                            0,
                            memory_order="release",
                        )

    return _sparse_qsa_fwd


def split_buffers(
    num_queries: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_q: int,
    num_splits: int,
    device: torch.device,
    *,
    zeroed_state,
) -> tuple:
    """Return ``(PartialMax, PartialSum, PartialAcc, Counters)`` for one launch."""
    if num_splits == 1:
        return None, None, None, None
    if num_splits not in (2, 4, 8, 16, 32):
        raise ValueError(
            f"num_splits must be one of 1, 2, 4, 8, 16, 32, got {num_splits}"
        )
    groups = (num_queries + block_q - 1) // block_q
    rows = block_q * (num_q_heads // num_kv_heads)
    shape = (groups, num_kv_heads, num_splits, rows)
    return (
        torch.empty(shape, dtype=torch.float32, device=device),
        torch.empty(shape, dtype=torch.float32, device=device),
        torch.empty((*shape, head_dim), dtype=torch.float32, device=device),
        # The final split resets its counter. The runtime gives graph
        # captures private storage and orders eager reuse per stream.
        zeroed_state(groups * num_kv_heads, dtype=torch.int32, device=device).view(
            groups, num_kv_heads
        ),
    )
