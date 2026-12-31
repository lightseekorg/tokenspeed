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

"""Pipelined GDN replay with SDK-specific async copies and no L1 assembly."""

from tokenspeed_kernel_ppu._triton import gl, gluon, tl

# Match the reduction order of per-tile replay on PPU.
RING_OPTIONS = {"SPT_K": 4}


def can_pipeline(num_k_heads: int, num_v_heads: int, head_v_dim: int) -> bool:
    # A single tile lowers the BF16 async copy to an unsupported two-byte access.
    return num_k_heads != num_v_heads or head_v_dim != 64


@gluon.constexpr_function
def _has_async_load():
    return hasattr(gl.nvidia.ampere.async_copy, "async_load")


@gluon.jit
def stage_async(dst, src, mask):
    # Older PPU SDKs expose only the original name. Newer Gluon retains
    # that name as a stub that raises at compile time.
    if not _has_async_load():
        gl.nvidia.ampere.async_copy.async_copy_global_to_shared(dst, src, mask=mask)
    else:
        gl.nvidia.ampere.async_copy.async_load(dst, src, mask=mask)


@gluon.jit(do_not_specialize=["B", "T", "PAYLOAD_LAYER_STRIDE", "L"])
def replay_commit_ring_kernel(
    payload,
    parameters,
    state_addresses,
    state_row_strides,
    read_indices,
    write_indices,
    accepted_length,
    selected_requests,
    B,
    T,
    PAYLOAD_LAYER_STRIDE,
    L,
    H: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BK: gl.constexpr,
    BV: gl.constexpr,
    ENABLE_PDL: gl.constexpr,
    WARP_SIZE: gl.constexpr,
    THREADS_V: gl.constexpr,
    SPT_K: gl.constexpr,
    TOKENS_PER_CHUNK: gl.constexpr,
    STAGES: gl.constexpr,
    TILES_ALLOC: gl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    GROUP: gl.constexpr = HV // H
    NV: gl.constexpr = V // BV
    TILES: gl.constexpr = GROUP * NV
    work_begin, work_end, work_stride = 0, 1, 1
    if selected_requests is not None:
        work_begin = gl.program_id(0).to(gl.int64)
        work_end = gl.load(selected_requests + B).to(gl.int64) * L * H
        work_stride = gl.num_programs(0)
    for item in range(work_begin, work_end, work_stride):
        work = gl.program_id(0)
        if selected_requests is not None:
            work = item
        i_n = work // H
        i_l = gl.program_id(1)
        if selected_requests is not None:
            i_l = i_n % L
            i_n = gl.load(selected_requests + i_n // L).to(gl.int64)
        i_h = (work % H).to(gl.int32)
        first_hv = i_h * GROUP
        # Register layout of the [BK, BV] state tile: the reference kernel's.
        layout: gl.constexpr = gl.BlockedLayout(
            [SPT_K, 1], [WARP_SIZE // THREADS_V, THREADS_V], [1, gl.num_warps()], [0, 1]
        )
        o_k = gl.arange(0, BK, layout=gl.SliceLayout(1, layout))
        o_v = gl.arange(0, BV, layout=gl.SliceLayout(0, layout))
        mask_h = (o_k < K)[:, None] & (o_v < BV)[None, :]

        key_width: gl.constexpr = H * K
        value_width: gl.constexpr = HV * V
        payload_width: gl.constexpr = key_width + value_width + 2 * HV
        request_base = (
            i_l.to(gl.int64) * PAYLOAD_LAYER_STRIDE
            + i_n.to(gl.int64) * T * payload_width
        )
        layer_request = i_l.to(gl.int64) * B + i_n
        read_idx = gl.load(read_indices + layer_request).to(gl.int64)
        write_idx = gl.load(write_indices + layer_request).to(gl.int64)
        steps = gl.load(accepted_length + i_n).to(gl.int32)
        steps = gl.minimum(gl.maximum(steps, 0), T)
        state_pool = gl.load(state_addresses + i_l).to(gl.pointer_type(gl.bfloat16))
        state_row_stride = gl.load(state_row_strides + i_l).to(gl.int64)
        has_state = read_idx >= 0
        read_base = gl.multiple_of(
            state_pool + gl.maximum(read_idx, 0) * state_row_stride, 16
        )

        # cp.async: one 16-byte chunk (8 bf16 along K) per thread access.
        copy_layout: gl.constexpr = gl.BlockedLayout(
            [1, 8], [WARP_SIZE // (BK // 8), BK // 8], [gl.num_warps(), 1], [1, 0]
        )
        vcopy_layout: gl.constexpr = gl.BlockedLayout(
            [1, 8], [WARP_SIZE // (BV // 8), BV // 8], [gl.num_warps(), 1], [1, 0]
        )
        plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        ring = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BV, BK], plain)
        values_smem = gl.allocate_shared_memory(
            gl.bfloat16, [TILES_ALLOC, TOKENS_PER_CHUNK, BV], plain
        )
        c_v = gl.arange(0, BV, layout=gl.SliceLayout(1, copy_layout))
        c_k = gl.arange(0, BK, layout=gl.SliceLayout(0, copy_layout))
        # A missing committed state (read index < 0) zero-fills the tile.
        state_mask = (c_v < BV)[:, None] & (c_k < BK)[None, :] & has_state
        tile_offsets = c_v[:, None] * K + c_k[None, :]

        # Value rows of every tile, joined to the first state stage's copy group.
        p_rows = gl.multiple_of(payload + request_base, 16)
        t_v = gl.arange(0, TOKENS_PER_CHUNK, layout=gl.SliceLayout(1, vcopy_layout))
        c_vv = gl.arange(0, BV, layout=gl.SliceLayout(0, vcopy_layout))
        for jt in gl.static_range(TILES):
            src = (
                p_rows
                + t_v.to(gl.int64)[:, None] * payload_width
                + key_width
                + (first_hv + jt // NV) * V
                + (jt % NV) * BV
                + c_vv[None, :]
            )
            stage_async(
                values_smem.index(jt),
                src,
                mask=(t_v < steps)[:, None] & (c_vv < BV)[None, :],
            )
        for s in gl.static_range(STAGES - 1):
            if s < TILES:
                stage_async(
                    ring.index(s),
                    read_base
                    + (first_hv + s // NV) * (V * K)
                    + (s % NV) * (BV * K)
                    + tile_offsets,
                    mask=state_mask,
                )
            gl.nvidia.ampere.async_copy.commit_group()

        # The key head, normalized once with the reference load and arithmetic.
        key_layout: gl.constexpr = gl.BlockedLayout(
            [1, 4], [THREADS_V, WARP_SIZE // THREADS_V], [gl.num_warps(), 1], [1, 0]
        )
        key_read_layout: gl.constexpr = gl.BlockedLayout(
            [1, SPT_K], [THREADS_V, WARP_SIZE // THREADS_V], [gl.num_warps(), 1], [1, 0]
        )
        shared_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        shared_k = gl.allocate_shared_memory(
            gl.float32, [TOKENS_PER_CHUNK, BK], shared_layout
        )
        key_nodes = gl.arange(0, TOKENS_PER_CHUNK, layout=gl.SliceLayout(1, key_layout))
        keys = gl.arange(0, BK, layout=gl.SliceLayout(0, key_layout))
        key_tokens = key_nodes
        key_rows = payload + request_base + key_tokens.to(gl.int64) * payload_width
        keys_raw = gl.load(
            key_rows[:, None] + i_h * K + keys[None, :],
            mask=(key_tokens < steps)[:, None] & (keys < K)[None, :],
            other=0,
        ).to(gl.float32)
        keys_normalized = (
            keys_raw / gl.sqrt(gl.sum(keys_raw * keys_raw, 1) + 1e-6)[:, None]
        )
        shared_k.store(keys_normalized)
        token_valid = key_tokens < steps
        gate_layout: gl.constexpr = gl.BlockedLayout(
            [1], [WARP_SIZE], [gl.num_warps()], [0]
        )
        write_base = state_pool + write_idx * state_row_stride

        for j in range(TILES):
            gl.nvidia.ampere.async_copy.wait_group(STAGES - 2)
            # Tile j (and, the first time, the value rows and normalized keys) are
            # visible to every thread, and every thread finished reading the stage
            # the next copy reuses.
            gl.barrier()
            jn = j + STAGES - 1
            if jn < TILES:
                stage_async(
                    ring.index(jn % STAGES),
                    read_base
                    + (first_hv + jn // NV) * (V * K)
                    + (jn % NV) * (BV * K)
                    + tile_offsets,
                    mask=state_mask,
                )
            gl.nvidia.ampere.async_copy.commit_group()

            i_hv = first_hv + j // NV
            i_v = j % NV
            b_h = ring.index(j % STAGES).permute([1, 0]).load(layout).to(gl.float32)
            parameter_base = i_l * 2 * HV + i_hv
            raw_A = gl.load(parameters + parameter_base).to(gl.float32)
            b_dt_bias = gl.load(parameters + parameter_base + HV).to(gl.float32)
            b_A = -gl.exp(raw_A)
            raw_a = gl.load(
                key_rows + key_width + value_width + i_hv, mask=token_valid, other=0
            ).to(gl.float32)
            raw_b = gl.load(
                key_rows + key_width + value_width + HV + i_hv,
                mask=token_valid,
                other=0,
            ).to(gl.float32)
            x = raw_a + b_dt_bias
            softplus = gl.where(x <= 20.0, gl.log(1.0 + gl.exp(x)), x)
            decay = gl.exp(b_A * softplus)
            beta = 1.0 / (1.0 + gl.exp(-raw_b))
            decay = gl.convert_layout(decay, gate_layout)
            beta = gl.convert_layout(beta, gate_layout)
            # The reference's chunk loop (one pass for T <= TOKENS_PER_CHUNK) is kept:
            # without it the compiler contracts the step math differently.
            for start in range(0, steps, TOKENS_PER_CHUNK):
                for step in gl.static_range(0, TOKENS_PER_CHUNK):
                    if start + step < steps:
                        index = gl.full([1], step, gl.int32, layout=gate_layout)
                        b_decay = gl.sum(gl.gather(decay, index, 0), 0)
                        b_beta = gl.sum(gl.gather(beta, index, 0), 0)
                        b_k = gl.convert_layout(
                            gl.reshape(
                                shared_k.slice(step, 1).load(key_read_layout), [BK]
                            ),
                            gl.SliceLayout(1, layout),
                        )
                        b_v = gl.convert_layout(
                            gl.reshape(
                                values_smem.index(j)
                                .slice(step, 1)
                                .load(layout)
                                .to(gl.float32),
                                [BV],
                            ),
                            gl.SliceLayout(0, layout),
                        )
                        next_h = b_h * b_decay
                        delta = b_v - gl.sum(next_h * b_k[:, None], 0)
                        next_h += b_k[:, None] * (delta * b_beta)[None, :]
                        b_h = next_h
                gl.barrier()

            if write_idx >= 0:
                out = gl.multiple_of(write_base + i_hv * (V * K) + i_v * (BV * K), 16)
                gl.store(
                    out + o_v[None, :] * K + o_k[:, None],
                    b_h.to(gl.bfloat16),
                    mask=mask_h,
                )
        gl.nvidia.ampere.async_copy.wait_group(0)
        gl.barrier()
