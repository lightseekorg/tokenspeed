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

"""Merge, project and quantize the attention of a repeat visit in one launch."""

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950._xcd import _remap_xcd
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import dims

SPLITS = 32
_COMPUTE_UNITS = 256
_XCDS = 8
_LOG2E = 1.4426950408889634
# The splits whose product the regular reduction rounds before it adds. The others are one FMA each.
_ROUNDED_SPLITS = 0b1110


@gluon.jit
def _split_weights(lse, floor):
    """``exp(lse - floor)``, and zero for an empty split."""
    valid = lse > -float("inf")
    return gl.where(valid, gl.exp(gl.where(valid, lse, 0.0) - floor), 0.0)


def _launch_metadata(grid, kernel, args):
    """Count the merge of each program, the projection and the outputs."""
    tokens, latent = args["num_tokens"], args["D_V"]
    # A program merges its tokens' history splits and window by itself.
    merged = grid[0] * args["BLOCK_T"] * latent
    weights = grid[0] * args["BLOCK_N"] * latent * args["weight"].element_size()
    partials = merged * args["SPLITS"] * args["partial_out"].element_size()
    window = merged * args["window_out"].element_size()
    lses = args["partial_lse"].nbytes + args["window_lse"].nbytes
    return {
        "name": f"{kernel.name} (rows={tokens})",
        "flops": 2 * merged * (args["SPLITS"] + 1)
        + 2 * tokens * args["HEADS"] * args["N"] * latent,
        "bytes": partials
        + window
        + weights
        + lses * (args["N"] // args["BLOCK_N"])
        + sum(args[name].nbytes for name in ("out", "codes", "scales")),
    }


@gluon.jit(launch_metadata=_launch_metadata, do_not_specialize=("num_tokens",))
def gluon_glm_loop_repeat_value_gfx950(
    partial_out,
    partial_lse,
    window_out,
    window_lse,
    weight,
    out,
    codes,
    scales,
    num_tokens,
    HEADS: gl.constexpr,
    D_V: gl.constexpr,
    N: gl.constexpr,
    SPLITS: gl.constexpr,
    BLOCK_T: gl.constexpr,
    BLOCK_N: gl.constexpr,
    ROUNDED: gl.constexpr,
    LSE_SCALE: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    """Repeat the split reduction, ``attn_merge_state``, the value product and the group-32 quantizer bit for bit.

    A program owns ``BLOCK_T`` tokens of one head and ``BLOCK_N`` value columns. It merges the latents itself, so it
    waits for no other program. All inputs are contiguous: ``partial_out`` ``[tokens, heads, splits, D_V]``,
    ``partial_lse`` ``[tokens, heads, splits]``, ``window_out`` ``[tokens, heads, D_V]``, ``window_lse``
    ``[tokens, heads]`` and ``weight`` ``[heads, N, D_V]``.
    """
    NUM_WARPS: gl.constexpr = gl.num_warps()
    num_t = gl.cdiv(num_tokens, BLOCK_T)
    num_n: gl.constexpr = N // BLOCK_N
    pid = _remap_xcd(gl.program_id(0), HEADS * num_t * num_n, NUM_XCDS)
    head = pid // (num_t * num_n)
    t0 = (pid % (num_t * num_n)) // num_n * BLOCK_T
    n0 = pid % num_n * BLOCK_N

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[1, NUM_WARPS],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)
    comb: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [1, NUM_WARPS], [1, 0])
    lse_layout: gl.constexpr = gl.BlockedLayout([1, 1], [64, 1], [NUM_WARPS, 1], [1, 0])
    flat: gl.constexpr = gl.SwizzledSharedLayout(
        vec=1, per_phase=1, max_phase=1, order=[1, 0]
    )

    offs_ls = gl.arange(0, SPLITS, layout=gl.SliceLayout(1, lse_layout))
    offs_lt = t0 + gl.arange(0, BLOCK_T, layout=gl.SliceLayout(0, lse_layout))
    lse = gl.amd.cdna4.buffer_load(
        ptr=partial_lse,
        offsets=offs_ls[:, None] + ((offs_lt * HEADS + head) * SPLITS)[None, :],
        mask=offs_lt[None, :] < num_tokens,
        other=-float("inf"),
    )
    offs_ct = t0 + gl.arange(0, BLOCK_T, layout=gl.SliceLayout(1, comb))
    offs_cv = gl.arange(0, D_V, layout=gl.SliceLayout(0, comb))
    window_row = offs_ct * HEADS + head
    live = offs_ct < num_tokens
    lse_b = gl.amd.cdna4.buffer_load(
        ptr=window_lse, offsets=window_row, mask=live, other=0.0
    )
    window = gl.amd.cdna4.buffer_load(
        ptr=window_out,
        offsets=window_row[:, None] * D_V + offs_cv[None, :],
        mask=live[:, None],
        other=0.0,
    )

    # Row s * BLOCK_T + t of the staged partials holds split s of token t0 + t.
    p_copy: gl.constexpr = gl.BlockedLayout([1, 4], [1, 64], [NUM_WARPS, 1], [1, 0])
    smem_p = gl.allocate_shared_memory(gl.float32, [SPLITS * BLOCK_T, D_V], flat)
    offs_pr = gl.arange(0, SPLITS * BLOCK_T, layout=gl.SliceLayout(1, p_copy))
    offs_pv = gl.arange(0, D_V, layout=gl.SliceLayout(0, p_copy))
    p_token = t0 + offs_pr % BLOCK_T
    p_row = (p_token * HEADS + head) * SPLITS + offs_pr // BLOCK_T
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smem_p,
        partial_out,
        p_row[:, None] * D_V + offs_pv[None, :],
        mask=(p_token < num_tokens)[:, None],
    )
    gl.amd.cdna4.async_copy.commit_group()

    w_copy: gl.constexpr = gl.BlockedLayout([8, 1], [64, 1], [1, NUM_WARPS], [0, 1])
    sh_w: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]], [D_V, BLOCK_N], [0, 1]
    )
    smem_w = gl.allocate_shared_memory(gl.bfloat16, [D_V, BLOCK_N], sh_w)
    offs_wk = gl.arange(0, D_V, layout=gl.SliceLayout(1, w_copy))
    offs_wn = head * N + n0 + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, w_copy))
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        smem_w, weight, offs_wn[None, :] * D_V + offs_wk[:, None]
    )
    gl.amd.cdna4.async_copy.commit_group()

    max_lse = gl.max(lse, axis=0)
    floor = gl.where(max_lse > -float("inf"), max_lse, 0.0)
    smem_l = gl.allocate_shared_memory(gl.float32, [SPLITS, BLOCK_T], flat)
    smem_l.store(_split_weights(lse, floor[None, :]))
    smem_floor = gl.allocate_shared_memory(gl.float32, [1, BLOCK_T], flat)
    smem_floor.store(floor[None, :])
    gl.amd.cdna4.async_copy.wait_group(1)
    gl.barrier()

    denom = gl.zeros([BLOCK_T, 1], gl.float32, comb)
    acc = gl.zeros([BLOCK_T, D_V], gl.float32, comb)
    for split in gl.static_range(SPLITS):
        weight_s = smem_l.slice(split, 1, 0).permute([1, 0]).load(comb)
        partial = gl.amd.cdna4.async_copy.load_shared_relaxed(
            smem_p.slice(split * BLOCK_T, BLOCK_T, 0), comb
        )
        if (ROUNDED >> split) & 1:
            acc = acc + weight_s * partial
        else:
            acc = gl.fma(weight_s, partial, acc)
        denom += weight_s
    filled = denom > 0.0
    safe_denom = gl.where(filled, denom, 1.0)
    history = gl.where(filled, acc / safe_denom, 0.0).to(gl.bfloat16).to(gl.float32)
    floor_c = smem_floor.permute([1, 0]).load(comb)
    lse_a = gl.where(filled, floor_c + gl.log(safe_denom), -float("inf"))

    # attn_merge_state: both weights are exp2 of one FMA, and the history product is fused onto the window product.
    lse_b = lse_b[:, None]
    peak = -gl.maximum(lse_a * LSE_SCALE, lse_b * LSE_SCALE)
    weight_a = gl.exp2(gl.fma(lse_a, gl.full_like(lse_a, LSE_SCALE), peak))
    weight_b = gl.exp2(gl.fma(lse_b, gl.full_like(lse_b, LSE_SCALE), peak))
    latent = gl.fma(weight_a, history, weight_b * window.to(gl.float32)) / (
        weight_a + weight_b
    )

    # MFMA rows past BLOCK_T read stale LDS; their outputs are never stored.
    sh_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[512, 16]], [16, D_V], [1, 0]
    )
    smem_a = gl.allocate_shared_memory(gl.bfloat16, [16, D_V], sh_a)
    smem_a.slice(0, BLOCK_T, 0).store(latent.to(gl.bfloat16))
    gl.amd.cdna4.async_copy.wait_group(0)
    gl.barrier()
    values = gl.amd.cdna4.mfma(
        smem_a.load(dot_a),
        gl.amd.cdna4.async_copy.load_shared_relaxed(smem_w, dot_b),
        gl.zeros([16, BLOCK_N], gl.float32, mfma),
    ).to(gl.bfloat16)

    offs_m = gl.arange(0, 16, layout=gl.SliceLayout(1, mfma))
    offs_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, mfma))
    row_mask = (offs_m < BLOCK_T) & (t0 + offs_m < num_tokens)
    offsets = ((t0 + offs_m) * (HEADS * N) + head * N + n0)[:, None] + offs_n[None, :]
    gl.amd.cdna4.buffer_store(values, out, offsets, mask=row_mask[:, None])

    # The group-32 quantizer of the output projection's input.
    wide = values.to(gl.float32)
    for group in gl.static_range(BLOCK_N // dims.MXFP8_GROUP):
        mine = offs_n // dims.MXFP8_GROUP == group
        amax = gl.maximum(
            gl.max(gl.where(mine[None, :], gl.abs(wide), 0.0), axis=1), 1.0e-4
        )
        bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
        exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
        inverse = 1.0 / (exponent << 23).to(gl.float32, bitcast=True)
        gl.amd.cdna4.buffer_store(
            (wide * inverse[:, None]).to(gl.float8e4nv),
            codes,
            offsets,
            mask=row_mask[:, None] & mine[None, :],
        )
        gl.amd.cdna4.buffer_store(
            exponent.to(gl.uint8),
            scales,
            (t0 + offs_m) * (HEADS * N // dims.MXFP8_GROUP)
            + (head * N + n0) // dims.MXFP8_GROUP
            + group,
            mask=row_mask,
        )


def launch_gluon_glm_loop_repeat_value_gfx950(
    partial_out: torch.Tensor,
    partial_lse: torch.Tensor,
    window_out: torch.Tensor,
    window_lse: torch.Tensor,
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the BF16 values ``[tokens, heads * N]`` with their E4M3 codes and UE8M0 scales per 32 columns."""
    tokens = partial_out.shape[0]
    heads, splits, latent, columns = dims.HEADS, SPLITS, dims.KV_LORA, dims.VALUE
    # buffer_load and buffer_store take int32 offsets.
    if not 1 <= tokens <= 16:
        raise ValueError(f"repeat values require 1 to 16 rows, got {tokens}")
    for name, tensor, shape, dtype in (
        ("partial_out", partial_out, (tokens, heads, splits, latent), torch.float32),
        ("partial_lse", partial_lse, (tokens, heads, splits), torch.float32),
        ("window_out", window_out, (tokens, heads, latent), torch.bfloat16),
        ("window_lse", window_lse, (tokens, heads), torch.float32),
        ("weight", weight, (heads, columns, latent), torch.bfloat16),
    ):
        if tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError(f"requires contiguous {name} {shape} {dtype}")
    out = weight.new_empty((tokens, heads * columns))
    codes = torch.empty(out.shape, dtype=torch.float8_e4m3fn, device=out.device)
    scales = torch.empty(
        (tokens, heads * columns // dims.MXFP8_GROUP),
        dtype=torch.uint8,
        device=out.device,
    )
    # The FP32 partials of one token fill 64 KB of LDS, so a program takes one token and a compute unit one program.
    block_t = 1
    block_n = 32 if tokens * heads * (columns // 32) <= _COMPUTE_UNITS else 64
    programs = heads * triton.cdiv(tokens, block_t) * (columns // block_n)
    gluon_glm_loop_repeat_value_gfx950[(programs,)](
        partial_out,
        partial_lse,
        window_out,
        window_lse,
        weight,
        out,
        codes,
        scales,
        tokens,
        HEADS=heads,
        D_V=latent,
        N=columns,
        SPLITS=splits,
        BLOCK_T=block_t,
        BLOCK_N=block_n,
        ROUNDED=_ROUNDED_SPLITS,
        LSE_SCALE=_LOG2E,
        NUM_XCDS=_XCDS,
        num_warps=4,
        # The regular kernels round some products before they add. The FMAs above are explicit.
        enable_fp_fusion=False,
    )
    return out, codes, scales
