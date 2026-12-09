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

"""GFX950 chain causal conv1d update that writes per-token state windows.

One wave owns one request and ``64 * VEC`` channels; a lane owns ``VEC``
consecutive channels, which are ``3 * VEC`` contiguous elements of the
``[dim, 3]`` state rows and ``4 * VEC`` of the ``[dim, 4]`` weights. Each lane
loads and stores those runs directly (a ``VEC = 2`` lane moves 12 contiguous
bytes of state, so a wave's accesses are contiguous), separates the per-channel
columns and re-interleaves the per-token windows in registers with
``v_perm_b32``, and rounds with ``v_cvt_pk_bf16_f32``. The strided
two-byte accesses of the portable kernel (three per channel and token) become
dword accesses; the numerics are those of the portable kernel.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon, triton

__all__ = [
    "causal_conv1d_update_lane_channels",
    "launch_gluon_causal_conv1d_update_gfx950",
]

_WIDTH = 4
_STATE_LEN = _WIDTH - 1
# Channels a lane owns: the narrow width up to this many one-wave programs
# (measured on MI350X: 2048 programs tie, 2560 and more favor the wide width
# by 4-11%), the wide width past it.
_NARROW_LANE_CHANNELS = 2
_WIDE_LANE_CHANNELS = 4
_MAX_NARROW_PROGRAMS = 2048


def _perm_asm(
    src_of_output: dict[tuple[int, int], tuple[int, int]],
    n_in: int,
    n_out: int,
    vec: int,
):
    """Inline asm moving 16-bit elements between lane-resident ``vec``-element vectors.

    ``src_of_output[(v, e)]`` is the ``(vector, element)`` of the input holding
    output element ``e`` of output vector ``v``. Each vector is ``vec // 2``
    32-bit registers of two elements; every output register is one ``v_perm_b32``.
    """
    regs = vec // 2
    items = []
    for v in range(n_out):
        for r in range(regs):
            (va, ea), (vb, eb) = (
                src_of_output[(v, 2 * r)],
                src_of_output[(v, 2 * r + 1)],
            )
            reg_a, half_a = va * regs + ea // 2, ea % 2
            reg_b, half_b = vb * regs + eb // 2, eb % 2
            # Byte selectors 0-3 read the second source operand, 4-7 the first.
            if reg_a == reg_b:
                sel = [2 * half_a, 2 * half_a + 1, 2 * half_b, 2 * half_b + 1]
            else:
                sel = [2 * half_a, 2 * half_a + 1, 4 + 2 * half_b, 4 + 2 * half_b + 1]
            items.append(
                (
                    sel[0] | sel[1] << 8 | sel[2] << 16 | sel[3] << 24,
                    v * regs + r,
                    reg_a,
                    reg_b,
                )
            )
    items.sort()
    lines, current = [], None
    for sel, out_reg, reg_a, reg_b in items:
        if sel != current:
            # gfx9 VOP3 has no literal operand: select through a scratch SGPR.
            lines.append(f"s_mov_b32 s96, 0x{sel:08x}")
            current = sel
        lines.append(
            f"v_perm_b32 ${out_reg}, ${regs * n_out + reg_b}, ${regs * n_out + reg_a}, s96"
        )
    constraints = ",".join(
        ["=&v"] * (regs * n_out) + ["v"] * (regs * n_in) + ["~{s96}"]
    )
    return gl.constexpr("\n".join(lines)), gl.constexpr(constraints)


# n flat vectors (channel k, column j at flat n * k + j) -> n column vectors.
def _columns_from_flat(n: int, vec: int):
    return _perm_asm(
        {
            (j, k): ((n * k + j) // vec, (n * k + j) % vec)
            for j in range(n)
            for k in range(vec)
        },
        n,
        n,
        vec,
    )


# n column vectors -> n flat vectors.
def _flat_from_columns(n: int, vec: int):
    return _perm_asm(
        {
            (m, i): ((vec * m + i) % n, (vec * m + i) // n)
            for m in range(n)
            for i in range(vec)
        },
        n,
        n,
        vec,
    )


def _asm_pair(builder, n: int):
    return {vec: builder(n, vec) for vec in (2, 4, 8)}


_ASM = {
    "columns3": _asm_pair(_columns_from_flat, 3),
    "columns4": _asm_pair(_columns_from_flat, 4),
    "flat3": _asm_pair(_flat_from_columns, 3),
}


@gluon.constexpr_function
def _asm_text(name, vec):
    return _ASM[name][vec][0]


@gluon.constexpr_function
def _asm_constraints(name, vec):
    return _ASM[name][vec][1]


@gluon.jit
def _columns3(a, b, c, VEC: gl.constexpr):
    # asm: the three-way de-interleave of lane-resident 16-bit elements (state
    # column j of channel k is element 3 * k + j of the lane's run) is a fixed
    # register permutation, and Gluon's reshape/permute/join need power-of-two
    # extents; a shared-memory gather costs 24 reads a lane.
    return gl.inline_asm_elementwise(
        _asm_text("columns3", VEC),
        _asm_constraints("columns3", VEC),
        [a, b, c],
        [a.dtype, a.dtype, a.dtype],
        is_pure=True,
        pack=VEC,
    )


@gluon.jit
def _columns4(a, b, c, d, VEC: gl.constexpr):
    # asm: the four-way de-interleave of the weight run, as _columns3.
    return gl.inline_asm_elementwise(
        _asm_text("columns4", VEC),
        _asm_constraints("columns4", VEC),
        [a, b, c, d],
        [a.dtype, a.dtype, a.dtype, a.dtype],
        is_pure=True,
        pack=VEC,
    )


@gluon.jit
def _flat3(a, b, c, VEC: gl.constexpr):
    # asm: the inverse of _columns3, turning a window's three columns back into
    # the contiguous state run.
    return gl.inline_asm_elementwise(
        _asm_text("flat3", VEC),
        _asm_constraints("flat3", VEC),
        [a, b, c],
        [a.dtype, a.dtype, a.dtype],
        is_pure=True,
        pack=VEC,
    )


@gluon.jit
def _to_bfloat16(x):
    """FP32 to BF16 with round-to-nearest-even, two values per instruction."""
    # asm: Gluon's float32 to bfloat16 cast compiles to a software rounding
    # sequence (bit extract, add, NaN compare and select), not this instruction.
    return gl.inline_asm_elementwise(
        "v_cvt_pk_bf16_f32 $0, $1, $2",
        "=v,v,v",
        [x],
        gl.bfloat16,
        is_pure=True,
        pack=2,
    )


@gluon.jit
def _round_to_bfloat16(x):
    """FP32 values rounded to BF16 precision, kept as FP32."""
    # asm: as _to_bfloat16, and the rounded pair is unpacked in the same block.
    return gl.inline_asm_elementwise(
        "v_cvt_pk_bf16_f32 $1, $2, $3\n"
        "v_lshlrev_b32 $0, 16, $1\n"
        "v_and_b32 $1, 0xffff0000, $1",
        "=&v,=&v,v,v",
        [x],
        gl.float32,
        is_pure=True,
        pack=2,
    )


def _launch_metadata(grid, kernel, args):
    rows = grid[0]
    channels = args["dim"]
    seqlen = args["SEQLEN"]
    return {
        "name": kernel.name,
        "bytes": rows * channels * 2 * (2 * seqlen + _STATE_LEN * (1 + seqlen)),
        "flops32": rows * channels * 2 * seqlen * _WIDTH,
    }


@gluon.jit(launch_metadata=_launch_metadata)
def gluon_causal_conv1d_update_gfx950(
    x_ptr,
    w_ptr,
    bias_ptr,
    state_ptr,
    state_indices_ptr,
    output_state_indices_ptr,
    o_ptr,
    payload_ptr,
    gate_a_ptr,
    gate_b_ptr,
    bank_ptr,
    bank_stride,
    dim,
    stride_x_seq,
    stride_x_token,
    stride_state_seq,
    stride_state_indices,
    stride_out_indices_seq,
    stride_out_indices_step,
    stride_o_seq,
    stride_o_token,
    stride_payload_row,
    stride_gate_a_row,
    stride_gate_b_row,
    SEQLEN: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    SILU_ACTIVATION: gl.constexpr,
    HAS_REPLAY_PAYLOAD: gl.constexpr,
    HAS_REPLAY_BANK: gl.constexpr,
    REPLAY_FIRST_CHANNEL: gl.constexpr,
    GATE_HEADS: gl.constexpr,
    GATE_BLOCK: gl.constexpr,
    PAD_SLOT_ID: gl.constexpr,
    EVEN_CHANNELS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    VEC: gl.constexpr,
):
    WIDTH: gl.constexpr = 4
    STATE_LEN: gl.constexpr = 3
    CB: gl.constexpr = 64 * VEC * NUM_WARPS
    ROWS: gl.constexpr = 64 * NUM_WARPS
    layout: gl.constexpr = gl.BlockedLayout([1, VEC], [64, 1], [NUM_WARPS, 1], [1, 0])

    request = gl.program_id(0).to(gl.int64)
    block = gl.program_id(1)
    chan0 = block * CB
    row_ids = gl.arange(0, ROWS, layout=gl.SliceLayout(1, layout))
    lane_ids = gl.arange(0, VEC, layout=gl.SliceLayout(0, layout))
    # A lane owns the VEC consecutive channels [chan0 + VEC * row, ...) of the
    # block, i.e. 3 * VEC contiguous state and 4 * VEC contiguous weight elements.
    local = row_ids[:, None] * VEC + lane_ids[None, :]
    channels = chan0 + local
    if EVEN_CHANNELS:
        limit = 1 << 30
    else:
        limit = dim
    # dim is a multiple of VEC, so a lane's channels are all in range or all out.
    in_range = (chan0 + row_ids[:, None] * VEC) < limit

    if HAS_REPLAY_PAYLOAD:
        payload = payload_ptr
        if HAS_REPLAY_BANK:
            payload += gl.load(bank_ptr).to(gl.int64) * bank_stride
        if block == 0:
            # Channel block 0 copies the gates: payload row = [channels from
            # REPLAY_FIRST_CHANNEL on | a | b].
            gate_layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
            g = gl.arange(0, GATE_BLOCK, layout=gate_layout)
            gate_token = g // GATE_HEADS
            gate_head = g - gate_token * GATE_HEADS
            gate_mask = g < SEQLEN * GATE_HEADS
            gate_row = request * SEQLEN + gate_token
            gate_a = gl.load(
                gate_a_ptr + gate_row * stride_gate_a_row + gate_head, mask=gate_mask
            )
            gate_b = gl.load(
                gate_b_ptr + gate_row * stride_gate_b_row + gate_head, mask=gate_mask
            )
            gate_dst = (
                payload
                + gate_row * stride_payload_row
                + (dim - REPLAY_FIRST_CHANNEL)
                + gate_head
            )
            gl.store(gate_dst, gate_a, mask=gate_mask)
            gl.store(gate_dst + GATE_HEADS, gate_b, mask=gate_mask)

    slot = gl.load(state_indices_ptr + request * stride_state_indices).to(gl.int64)
    out_slots = ()
    for t in gl.static_range(SEQLEN):
        out_slots = out_slots + (
            gl.load(
                output_state_indices_ptr
                + request * stride_out_indices_seq
                + t * stride_out_indices_step
            ).to(gl.int64),
        )
    # Loads that do not depend on the slot are issued before the slot is
    # tested, so their latency overlaps the state load that does.
    x_base = x_ptr + request * stride_x_seq
    xs = ()
    for t in gl.static_range(SEQLEN):
        xs = xs + (
            gl.amd.cdna4.buffer_load(
                x_base, channels + t * stride_x_token, mask=in_range, other=0.0
            ),
        )
    weight_offsets = (
        chan0 * WIDTH + row_ids[:, None] * (VEC * WIDTH) + lane_ids[None, :]
    )
    ws = ()
    for m in gl.static_range(WIDTH):
        ws = ws + (
            gl.amd.cdna4.buffer_load(
                w_ptr, weight_offsets + VEC * m, mask=in_range, other=0.0
            ),
        )
    if HAS_BIAS:
        bias = gl.amd.cdna4.buffer_load(
            bias_ptr, channels, mask=in_range, other=0.0
        ).to(gl.float32)
    if slot == PAD_SLOT_ID:
        return
    state_offsets = (
        chan0 * STATE_LEN + row_ids[:, None] * (VEC * STATE_LEN) + lane_ids[None, :]
    )
    state_in = state_ptr + slot * stride_state_seq
    ss = ()
    for m in gl.static_range(STATE_LEN):
        ss = ss + (
            gl.amd.cdna4.buffer_load(
                state_in, state_offsets + VEC * m, mask=in_range, other=0.0
            ),
        )

    s0, s1, s2 = _columns3(ss[0], ss[1], ss[2], VEC)
    w0, w1, w2, w3 = _columns4(ws[0], ws[1], ws[2], ws[3], VEC)
    cols = (s0, s1, s2) + xs
    w_cols = (w0, w1, w2, w3)
    cols_f32 = ()
    for p in gl.static_range(SEQLEN + STATE_LEN):
        cols_f32 = cols_f32 + (cols[p].to(gl.float32),)
    w_f32 = ()
    for j in gl.static_range(WIDTH):
        w_f32 = w_f32 + (w_cols[j].to(gl.float32),)

    o_base = o_ptr + request * stride_o_seq
    if HAS_REPLAY_PAYLOAD:
        payload_base = payload + request * SEQLEN * stride_payload_row
    for t in gl.static_range(SEQLEN):
        if HAS_BIAS:
            acc = bias
        else:
            acc = gl.zeros([ROWS, VEC], gl.float32, layout)
        for j in gl.static_range(WIDTH):
            # The portable kernel multiplies in the input dtype before
            # accumulating: the product is rounded to BF16 first.
            acc += _round_to_bfloat16(cols_f32[t + j] * w_f32[j])
        if SILU_ACTIVATION:
            acc = acc / (1 + gl.exp(-acc))
        y = _to_bfloat16(acc)
        gl.amd.cdna4.buffer_store(
            y, o_base, channels + t * stride_o_token, mask=in_range
        )
        if HAS_REPLAY_PAYLOAD:
            gl.amd.cdna4.buffer_store(
                y,
                payload_base,
                t * stride_payload_row + (channels - REPLAY_FIRST_CHANNEL),
                mask=in_range & (channels >= REPLAY_FIRST_CHANNEL),
            )
        # The window after consuming token t is columns t + 1 .. t + 3.
        f0, f1, f2 = _flat3(cols[t + 1], cols[t + 2], cols[t + 3], VEC)
        out_slot = out_slots[t]
        if out_slot >= 0:
            state_out = state_ptr + out_slot * stride_state_seq
            gl.amd.cdna4.buffer_store(
                f0, state_out, state_offsets, mask=in_range, cache=".cs"
            )
            gl.amd.cdna4.buffer_store(
                f1, state_out, state_offsets + VEC, mask=in_range, cache=".cs"
            )
            gl.amd.cdna4.buffer_store(
                f2, state_out, state_offsets + 2 * VEC, mask=in_range, cache=".cs"
            )


def causal_conv1d_update_lane_channels(batch: int, dim: int) -> int:
    """Channels a lane owns (``vec``) for a launch of ``batch`` requests.

    Two channels a lane give the shortest wave, which is what a launch waits
    for while every wave has a place to run. Past ``_MAX_NARROW_PROGRAMS``
    one-wave programs the launch is bound by the memory instructions all
    waves issue, and four channels a lane halve the waves at the same
    instructions per wave.
    """
    narrow_programs = batch * triton.cdiv(dim, 64 * _NARROW_LANE_CHANNELS)
    if narrow_programs <= _MAX_NARROW_PROGRAMS:
        return _NARROW_LANE_CHANNELS
    return _WIDE_LANE_CHANNELS


def _launch_arguments(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    silu: bool,
    conv_state_indices: torch.Tensor,
    output_state_indices: torch.Tensor,
    out: torch.Tensor,
    payload: torch.Tensor | None,
    gate_a: torch.Tensor | None,
    gate_b: torch.Tensor | None,
    replay_bank: torch.Tensor | None,
    replay_bank_stride: int,
    replay_first_channel: int,
    pad_slot_id: int,
    num_warps: int,
    vec: int,
) -> tuple[tuple[int, int], tuple, dict]:
    """The grid, arguments and constants of one launch."""
    batch, dim, seqlen = x.shape
    gate_heads = 0 if gate_a is None else gate_a.shape[-1]
    payload_args = (payload, gate_a, gate_b) if payload is not None else (out, out, out)
    grid = (batch, triton.cdiv(dim, 64 * vec * num_warps))
    args = (
        x,
        weight,
        bias if bias is not None else weight,
        conv_state,
        conv_state_indices,
        output_state_indices,
        out,
        *payload_args,
        replay_bank if replay_bank is not None else conv_state_indices,
        replay_bank_stride,
        dim,
        x.stride(0),
        x.stride(2),
        conv_state.stride(0),
        conv_state_indices.stride(0),
        output_state_indices.stride(0),
        output_state_indices.stride(1),
        out.stride(0),
        out.stride(2),
        payload.stride(0) if payload is not None else 0,
        gate_a.stride(0) if gate_a is not None else 0,
        gate_b.stride(0) if gate_b is not None else 0,
    )
    constants = dict(
        SEQLEN=seqlen,
        HAS_BIAS=bias is not None,
        SILU_ACTIVATION=silu,
        HAS_REPLAY_PAYLOAD=payload is not None,
        HAS_REPLAY_BANK=replay_bank is not None,
        REPLAY_FIRST_CHANNEL=replay_first_channel,
        GATE_HEADS=max(gate_heads, 1),
        GATE_BLOCK=triton.next_power_of_2(max(seqlen * gate_heads, 1)),
        PAD_SLOT_ID=pad_slot_id,
        EVEN_CHANNELS=dim % (64 * vec * num_warps) == 0,
        NUM_WARPS=num_warps,
        VEC=vec,
        num_warps=num_warps,
    )
    return grid, args, constants


def launch_gluon_causal_conv1d_update_gfx950(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    silu: bool,
    conv_state_indices: torch.Tensor,
    output_state_indices: torch.Tensor,
    out: torch.Tensor,
    payload: torch.Tensor | None,
    gate_a: torch.Tensor | None,
    gate_b: torch.Tensor | None,
    replay_bank: torch.Tensor | None,
    replay_bank_stride: int,
    replay_first_channel: int,
    pad_slot_id: int,
    num_warps: int,
    vec: int,
    warm_variants: bool,
) -> None:
    """Launch the width-4 chain conv1d update over ``batch`` requests.

    For each request and token ``t`` it convolves the request's state window
    and tokens ``0..t``, writes the BF16 result, and stores the window after
    token ``t`` to its own state row. The launcher does not validate its
    arguments (the registered shim does).

    Args:
        x: BF16 ``[batch, dim, seqlen]`` input with unit channel stride and
            even batch and token strides; ``dim`` is a multiple of ``vec``.
        conv_state: BF16 ``[rows, dim, 3]`` state pool whose ``[dim, 3]``
            rows are contiguous; row offsets are computed in int64.
        weight: Contiguous BF16 ``[dim, 4]`` filter taps.
        bias: Contiguous BF16 ``[dim]`` bias, or None for no bias.
        silu: Whether to apply SiLU to each output.
        conv_state_indices: Integer ``[batch]`` state rows to read, any
            stride; a row equal to ``pad_slot_id`` skips the request (no
            output, state, or payload channel writes).
        output_state_indices: Integer ``[batch, seqlen]`` state rows that
            receive the window after each token, any strides; a negative
            entry skips that token's window store.
        out: BF16 ``[batch, dim, seqlen]`` output with unit channel stride
            and even batch and token strides; may alias ``x``.
        payload: Optional BF16 ``[batch * seqlen, width]`` replay rows with
            unit inner stride, row ``n * seqlen + t`` for request ``n``'s
            token ``t``: the outputs of channels ``replay_first_channel``
            onward, then ``gate_a``'s and ``gate_b``'s heads. Given with
            ``gate_a`` and ``gate_b``; None for no replay copy.
        gate_a: BF16 ``[batch * seqlen, heads]`` gates with unit inner
            stride, copied into ``payload``; None without ``payload``.
        gate_b: As ``gate_a``, stored after it in each payload row.
        replay_bank: Optional device int32 ``[1]`` bank index; the payload
            base advances by ``replay_bank * replay_bank_stride`` elements.
            None uses ``payload`` as given. Needs ``payload``.
        replay_bank_stride: Elements between payload banks; 0 without
            ``replay_bank``.
        replay_first_channel: First channel saved in ``payload``, in
            ``[0, dim)``; 0 without ``payload``.
        pad_slot_id: Padding sentinel of ``conv_state_indices``.
        num_warps: Waves per program, each owning ``64 * vec`` channels: 1,
            2, 4, or 8.
        vec: Consecutive channels a lane owns: 2, 4, or 8 (see
            :func:`causal_conv1d_update_lane_channels`).
        warm_variants: Also compile, without launching, the other lane width
            that function selects: the width follows the batch, so a server's
            first batch on the other side of the threshold would otherwise
            compile on the forward thread.

    Writes ``out`` for every request that is not padding, the state rows that
    ``output_state_indices`` names, and, with ``payload``, the saved channels
    and both gates of every token (the gates also for padding requests).
    """
    operands = (
        x,
        conv_state,
        weight,
        bias,
        silu,
        conv_state_indices,
        output_state_indices,
        out,
        payload,
        gate_a,
        gate_b,
        replay_bank,
        replay_bank_stride,
        replay_first_channel,
        pad_slot_id,
        num_warps,
    )
    if warm_variants:
        for other in (_NARROW_LANE_CHANNELS, _WIDE_LANE_CHANNELS):
            if other != vec:
                _, args, constants = _launch_arguments(*operands, other)
                compile_ahead(gluon_causal_conv1d_update_gfx950, *args, **constants)
    grid, args, constants = _launch_arguments(*operands, vec)
    gluon_causal_conv1d_update_gfx950[grid](*args, **constants)
