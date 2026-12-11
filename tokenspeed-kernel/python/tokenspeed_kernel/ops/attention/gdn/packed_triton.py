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

"""Portable Triton gated delta net chunked prefill + decode/MTP.

The public ``gdn_chunk_prefill`` contract (initial_state/final_state/h) is
K-last ``[N, H, V, K]`` (v-major), matching the flashinfer backend's native
layout and the runtime's SSM state pool. This Triton backend's own FLA math
is natively ``[N, H, K, V]``, so this wrapper (not the ``.jit`` kernel itself)
transposes K-last -> FLA on the way in and FLA -> K-last on the way out.

``gdn_decode_step``/``gdn_decode_mtp`` (below) are the portable fallback for
flashinfer's Hopper+-only decode/MTP kernels (see
``flashinfer/gated_delta_rule.py``): same K-last state-pool contract, but the
``.jit`` kernel itself addresses the pool K-last directly (no transpose --
the state pool is large and mutated in place every decode step, so a
transpose-and-materialize wrapper like the prefill one above would be far too
expensive here).
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import libdevice, tl, triton
from tokenspeed_kernel.platform import CapabilityRequirement, pdl_enabled
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures


@triton.jit
def _latest_ancestor(ancestors_row, step, valid):
    """Parent of ``step`` (scalar or vector) in a tree's ancestor-or-self bitmask row: the highest bit below its own, -1 for a root."""
    above = tl.load(ancestors_row + step, mask=valid, other=0) & (
        (tl.full([], 1, tl.int64) << step.to(tl.int64)) - 1
    )
    return 63 - libdevice.clz(above)


@triton.jit(
    do_not_specialize=["T", "h0_row_stride", "ht_row_stride", "intermediate_row_stride"]
)
def _fused_gdn_decode_update_kernel(
    A_log,
    a,
    dt_bias,
    softplus_beta,
    softplus_threshold,
    q,
    k,
    v,
    b,
    o,
    h0_source,
    ht_dest,
    h0_row_stride,
    ht_row_stride,
    h0_indices,
    output_state_indices,
    intermediate_states_buffer,
    intermediate_row_stride,
    per_token_output_state_indices,
    tree_ancestors,
    query_start_loc,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    DISABLE_STATE_UPDATE: tl.constexpr,
    CACHE_INTERMEDIATE_STATES: tl.constexpr,
    HAS_OUTPUT_STATE_INDICES: tl.constexpr,
    HAS_PER_TOKEN_OUTPUT_STATE_INDICES: tl.constexpr,
    HAS_TREE: tl.constexpr,
    PACKED: tl.constexpr,
    T_BLOCK: tl.constexpr,
    Q_STRIDES: tl.constexpr,
    K_STRIDES: tl.constexpr,
    V_STRIDES: tl.constexpr,
    A_STRIDES: tl.constexpr,
    B_STRIDES: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Dense-batch (no varlen) sigmoid-gating delta-rule decode/MTP update.

    q, k: [B, T, H, K]; v: [B, T, HV, V]; a, b: [B, T, HV]; o: [B, T, HV, V]
    (input strides are explicit so decode can consume packed QKV views
    without intermediate copies). h0_source is the K-last
    ``[pool_size, HV, V, K]`` SSM state pool (matches gdn_chunk_prefill's
    contract); h0_indices ([B]) selects each batch entry's read row, ``-1``
    skipped (state contribution treated as zero -- mirrors flashinfer's
    float32 legacy decode path; output for that batch entry is undefined).
    ``ht_dest`` is the K-last pool both output-state index forms address; it
    may be ``h0_source`` itself. All state row strides, including the dense
    intermediate buffer's, stay runtime so both tree-output forms keep the
    same layout and rounding of their reductions.

    T=1 is a plain decode step; T>1 is an MTP verify step. Three independent,
    mutually-exclusive-by-convention state-output mechanisms:
    - HAS_OUTPUT_STATE_INDICES: after the LAST processed step, write to the
      single ``ht_dest`` row ``output_state_indices[i_n]`` (``[B]``-shaped;
      T=1 decode's dual-index paging remap).
    - CACHE_INTERMEDIATE_STATES: after EVERY step (every branch point under
      HAS_TREE), write to the batch-scoped
      ``intermediate_states_buffer[i_n, step]`` (``[B, T, HV, V, K]``,
      K-last -- matches flashinfer's MTP intermediate-state-buffer convention).
    - HAS_PER_TOKEN_OUTPUT_STATE_INDICES: after EVERY step, write directly to
      the ``ht_dest`` row ``per_token_output_state_indices[i_n, step]``
      (``[B, T]``), matching FlashInfer 0.6.15's ``ssm_state_indices`` contract.
    DISABLE_STATE_UPDATE additionally gates a final write-back to
    ``h0_indices[i_n]`` (the read row) when neither of the above applies.

    HAS_TREE (draft trees, with per-token output rows or the intermediate
    buffer): step t continues from the state after its parent, its latest
    ancestor in ``tree_ancestors[i_n, t]`` (the initial state for a root),
    instead of step t - 1, reloading it from that step's output row or
    intermediate-buffer entry when the parent is not t - 1. The intermediate buffer then receives
    only the branch points' states (steps with a child other than the next
    step), the only entries a later step reloads.
    """
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        # Release successor setup; its wait still guards all dependent reads.
        tl.extra.cuda.gdc_launch_dependents()
    i_k, i_v, i_nh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    if PACKED:
        start = tl.load(query_start_loc + i_n).to(tl.int64)
        steps = tl.load(query_start_loc + i_n + 1) - start
        if steps <= 0:
            return
        q_base = start * Q_STRIDES[1]
        k_base = start * K_STRIDES[1]
        v_base = start * V_STRIDES[1]
        b_base = start * B_STRIDES[1]
        a_base = start * A_STRIDES[1]
        o_base = start
    else:
        steps = T
        q_base = i_n.to(tl.int64) * Q_STRIDES[0]
        k_base = i_n.to(tl.int64) * K_STRIDES[0]
        v_base = i_n.to(tl.int64) * V_STRIDES[0]
        b_base = i_n.to(tl.int64) * B_STRIDES[0]
        a_base = i_n.to(tl.int64) * A_STRIDES[0]
        o_base = i_n.to(tl.int64) * T
    p_q = q + q_base + i_h * Q_STRIDES[2] + o_k * Q_STRIDES[3]
    p_k = k + k_base + i_h * K_STRIDES[2] + o_k * K_STRIDES[3]
    p_v = v + v_base + i_hv * V_STRIDES[2] + o_v * V_STRIDES[3]
    p_b = b + b_base + i_hv * B_STRIDES[2]
    p_o = o + (o_base * HV + i_hv) * V + o_v

    p_A_log = A_log + i_hv
    p_a = a + a_base + i_hv * A_STRIDES[2]
    p_dt_bias = dt_bias + i_hv

    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    idx = tl.load(h0_indices + i_n).to(tl.int64)
    if idx >= 0:
        # K-last [.., HV, V, K]: row v (stride K), col k (stride 1) -- the
        # opposite of this kernel's own [BK, BV] (K-row, V-col) tile layout,
        # which stays FLA-native in registers; only the pool addressing below
        # is K-last.
        p_h0 = (
            h0_source
            + idx * h0_row_stride
            + i_hv * V * K
            + o_v[None, :] * K
            + o_k[:, None]
        )
        b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    if HAS_TREE and CACHE_INTERMEDIATE_STATES:
        nodes = tl.arange(0, T_BLOCK)
        parents = _latest_ancestor(tree_ancestors + i_n * T, nodes, nodes < T)

    # Prefetch the next step's operands to overlap the current state update.
    b_A_log = tl.load(p_A_log).to(tl.float32)
    b_dt_bias = tl.load(p_dt_bias).to(tl.float32)
    n_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
    n_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
    n_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
    n_b = tl.load(p_b).to(tl.float32)
    n_a = tl.load(p_a).to(tl.float32)
    for step_idx in range(0, steps):
        b_q = n_q
        b_k = n_k
        b_v = n_v
        b_b = n_b
        b_a = n_a
        has_next = step_idx + 1 < steps
        n_q = tl.load(p_q + Q_STRIDES[1], mask=mask_k & has_next, other=0).to(
            tl.float32
        )
        n_k = tl.load(p_k + K_STRIDES[1], mask=mask_k & has_next, other=0).to(
            tl.float32
        )
        n_v = tl.load(p_v + V_STRIDES[1], mask=mask_v & has_next, other=0).to(
            tl.float32
        )
        n_b = tl.load(p_b + B_STRIDES[1], mask=has_next, other=0).to(tl.float32)
        n_a = tl.load(p_a + A_STRIDES[1], mask=has_next, other=0).to(tl.float32)
        if HAS_TREE:
            parent = _latest_ancestor(tree_ancestors + i_n * T, step_idx, True)
            if parent != step_idx - 1:
                # The parent's row was written by this program over the same tile.
                tl.debug_barrier()
                if CACHE_INTERMEDIATE_STATES:
                    # Replay verify: node states live in the intermediate buffer only.
                    if parent < 0:
                        p_parent = (
                            h0_source
                            + idx * h0_row_stride
                            + i_hv * V * K
                            + o_v[None, :] * K
                            + o_k[:, None]
                        )
                        b_h = tl.load(p_parent, mask=mask_h & (idx >= 0), other=0).to(
                            tl.float32
                        )
                    else:
                        p_parent = (
                            intermediate_states_buffer
                            + (i_n.to(tl.int64) * T + parent) * intermediate_row_stride
                            + i_hv * V * K
                            + o_v[None, :] * K
                            + o_k[:, None]
                        )
                        b_h = tl.load(p_parent, mask=mask_h, other=0).to(tl.float32)
                elif parent < 0:
                    p_parent = (
                        h0_source
                        + idx * h0_row_stride
                        + i_hv * V * K
                        + o_v[None, :] * K
                        + o_k[:, None]
                    )
                    b_h = tl.load(p_parent, mask=mask_h & (idx >= 0), other=0).to(
                        tl.float32
                    )
                else:
                    # Non-root parents were written to the destination pool.
                    row = tl.load(per_token_output_state_indices + i_n * T + parent).to(
                        tl.int64
                    )
                    p_parent = (
                        ht_dest
                        + row * ht_row_stride
                        + i_hv * V * K
                        + o_v[None, :] * K
                        + o_k[:, None]
                    )
                    b_h = tl.load(p_parent, mask=mask_h & (row >= 0), other=0).to(
                        tl.float32
                    )
        x = b_a + b_dt_bias
        beta_x = softplus_beta * x
        softplus_x = tl.where(
            beta_x <= softplus_threshold,
            (1.0 / softplus_beta) * tl.log(1.0 + tl.exp(beta_x)),
            x,
        )
        b_g = -tl.exp(b_A_log) * softplus_x
        b_beta = 1.0 / (1.0 + tl.exp(-b_b))

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q / (tl.sqrt(tl.sum(b_q * b_q) + 1e-6))
            b_k = b_k / (tl.sqrt(tl.sum(b_k * b_k) + 1e-6))
        b_q = b_q * scale

        b_h *= tl.exp(b_g)
        b_v -= tl.sum(b_h * b_k[:, None], 0)
        b_v *= b_beta
        b_h += b_k[:, None] * b_v[None, :]

        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        if CACHE_INTERMEDIATE_STATES:
            cache_ptr = (
                intermediate_states_buffer
                + (i_n.to(tl.int64) * T + step_idx) * intermediate_row_stride
                + i_hv * V * K
                + o_v[None, :] * K
                + o_k[:, None]
            )
            if HAS_TREE:
                child = (parents == step_idx) & (nodes > step_idx + 1)
                if tl.max(child.to(tl.int32), axis=0) != 0:
                    tl.store(cache_ptr, b_h.to(cache_ptr.dtype.element_ty), mask=mask_h)
            else:
                tl.store(cache_ptr, b_h.to(cache_ptr.dtype.element_ty), mask=mask_h)

        if HAS_PER_TOKEN_OUTPUT_STATE_INDICES:
            out_idx = tl.load(
                per_token_output_state_indices + i_n.to(tl.int64) * T + step_idx
            ).to(tl.int64)
            if out_idx >= 0:
                p_step_out = (
                    ht_dest
                    + out_idx * ht_row_stride
                    + i_hv * V * K
                    + o_v[None, :] * K
                    + o_k[:, None]
                )
                tl.store(
                    p_step_out,
                    b_h.to(p_step_out.dtype.element_ty),
                    mask=mask_h,
                )

        p_q += Q_STRIDES[1]
        p_k += K_STRIDES[1]
        p_v += V_STRIDES[1]
        p_b += B_STRIDES[1]
        p_o += HV * V
        p_a += A_STRIDES[1]

    if HAS_OUTPUT_STATE_INDICES:
        out_idx = tl.load(output_state_indices + i_n).to(tl.int64)
        if out_idx >= 0:
            p_out = (
                ht_dest
                + out_idx * ht_row_stride
                + i_hv * V * K
                + o_v[None, :] * K
                + o_k[:, None]
            )
            tl.store(p_out, b_h.to(p_out.dtype.element_ty), mask=mask_h)
    elif not DISABLE_STATE_UPDATE and not HAS_PER_TOKEN_OUTPUT_STATE_INDICES:
        if idx >= 0:
            p_out = (
                h0_source
                + idx * h0_row_stride
                + i_hv * V * K
                + o_v[None, :] * K
                + o_k[:, None]
            )
            tl.store(p_out, b_h.to(p_out.dtype.element_ty), mask=mask_h)


def _launch_fused_gdn_decode_update(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    output_state: torch.Tensor | None,
    scale: float | None,
    use_qk_l2norm: bool,
    disable_state_update: bool,
    output_state_indices: torch.Tensor | None,
    intermediate_states_buffer: torch.Tensor | None,
    per_token_output_state_indices: torch.Tensor | None,
    tree_ancestors: torch.Tensor | None,
    compile_only: bool,
    query_start_loc: torch.Tensor | None = None,
    verify_width: int | None = None,
) -> torch.Tensor:
    """Shared launcher for the ``gdn_decode_step`` (T=1) / ``gdn_decode_mtp``
    (T>1) Triton fallback kernels. q/k: [B, T, H, K]; v: [B, T, HV, V]; a/b:
    [B, T, HV]; initial_state is the K-last [pool_size, HV, V, K] SSM state
    pool (the shared runtime contract -- see module docstring); output_state
    is the K-last pool the output-state indices address (None: initial_state).
    ``compile_only`` prepares the specialization without launching it.
    """
    enable_pdl = pdl_enabled()
    B, T, H, K = q.shape
    packed = query_start_loc is not None
    if packed:
        if B != 1 or verify_width is None:
            raise ValueError("packed GDN requires [1, capacity, H, K] and verify width")
        B, T = query_start_loc.numel() - 1, verify_width
    HV = v.shape[2]
    V = v.shape[3]
    if scale is None:
        scale = K**-0.5
    for state in (initial_state, output_state):
        if state is not None and (
            state.shape[1:] != (HV, V, K)
            or state.stride()[1:] != (V * K, K, 1)
            or state.stride(0) < HV * V * K
        ):
            raise ValueError(
                "Triton GDN decode requires dense K-last state pages, got "
                f"shape {tuple(state.shape)} and strides {state.stride()}"
            )

    o = q.new_zeros(1, q.shape[1], HV, V) if packed else q.new_empty(B, T, HV, V)

    # Empty batches have no state updates and must not launch a zero grid.
    if B == 0 and not compile_only:
        return o

    # Serial tree verify needs narrow V tiles for parallelism; chains keep BV=32.
    BK, BV = triton.next_power_of_2(K), min(
        triton.next_power_of_2(V), 8 if tree_ancestors is not None else 32
    )
    NK, NV = triton.cdiv(K, BK), triton.cdiv(V, BV)
    assert NK == 1, "NK > 1 is not supported yet"

    grid = (NK, NV, B * HV)
    arguments = dict(
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=q,
        k=k,
        v=v,
        b=b,
        o=o,
        h0_source=initial_state,
        ht_dest=initial_state if output_state is None else output_state,
        h0_row_stride=initial_state.stride(0),
        ht_row_stride=(initial_state if output_state is None else output_state).stride(
            0
        ),
        h0_indices=initial_state_indices,
        output_state_indices=output_state_indices,
        intermediate_states_buffer=intermediate_states_buffer,
        intermediate_row_stride=HV * V * K,
        per_token_output_state_indices=per_token_output_state_indices,
        tree_ancestors=tree_ancestors,
        query_start_loc=query_start_loc,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm,
        DISABLE_STATE_UPDATE=disable_state_update,
        CACHE_INTERMEDIATE_STATES=intermediate_states_buffer is not None,
        HAS_OUTPUT_STATE_INDICES=output_state_indices is not None,
        HAS_PER_TOKEN_OUTPUT_STATE_INDICES=(per_token_output_state_indices is not None),
        HAS_TREE=tree_ancestors is not None,
        PACKED=packed,
        T_BLOCK=1 if tree_ancestors is None else triton.next_power_of_2(T),
        Q_STRIDES=(0, *q.stride()[1:]) if packed else q.stride(),
        K_STRIDES=(0, *k.stride()[1:]) if packed else k.stride(),
        V_STRIDES=(0, *v.stride()[1:]) if packed else v.stride(),
        A_STRIDES=(0, *a.stride()[1:]) if packed else a.stride(),
        B_STRIDES=(0, *b.stride()[1:]) if packed else b.stride(),
        num_warps=1,
        num_stages=3,
        ENABLE_PDL=enable_pdl,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    if compile_only:
        _fused_gdn_decode_update_kernel.warmup(**arguments, grid=grid)
    else:
        _fused_gdn_decode_update_kernel[grid](**arguments)
    return o


@register_kernel(
    "attention",
    "gdn_decode_packed",
    name="triton_gdn_decode_packed",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures(
        ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16}
    ),
    priority=Priority.PORTABLE,
)
def triton_gdn_decode_packed(
    q,
    k,
    v,
    *,
    A_log,
    a,
    dt_bias,
    b,
    initial_state,
    initial_state_indices,
    output_state,
    output_state_indices,
    query_start_loc,
    verify_width,
    scale,
    use_qk_l2norm,
):
    return _launch_fused_gdn_decode_update(
        q,
        k,
        v,
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        output_state=output_state,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        disable_state_update=output_state_indices is None,
        output_state_indices=None,
        intermediate_states_buffer=None,
        per_token_output_state_indices=output_state_indices,
        tree_ancestors=None,
        compile_only=False,
        query_start_loc=query_start_loc,
        verify_width=verify_width,
    )
