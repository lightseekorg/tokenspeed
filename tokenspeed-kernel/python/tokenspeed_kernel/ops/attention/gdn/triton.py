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
from tokenspeed_kernel._triton import gl, gluon, libdevice, tl, triton
from tokenspeed_kernel.ops.attention.gdn import (
    GDN_CHAIN_VERIFY_CHUNKED_MIN_STATES,
    GDN_TREE_VERIFY_CHUNKED_MAX_NODES,
    GdnChainVerifyForm,
    GdnCheckpointLayout,
    GdnChunkPrefillResult,
    GdnRetainedReplay,
    GdnStateCheckpoints,
    _chain_rows_dense,
    gdn_chain_verify_form,
    gdn_chain_verify_supported,
)
from tokenspeed_kernel.ops.attention.gdn._triton.causal_conv1d_metadata import (
    CAUSAL_CONV1D_BLOCK_M,
    CausalConv1dPrefillMetadata,
    build_causal_conv1d_capacity_metadata,
    build_causal_conv1d_prefill_metadata,
    refresh_causal_conv1d_capacity_metadata,
)
from tokenspeed_kernel.ops.attention.gdn._triton.chain_verify import (
    gdn_chain_verify_warm_batch_sizes,
    launch_gdn_chain_verify,
    supports_fp32_retained_chain,
)
from tokenspeed_kernel.ops.attention.gdn._triton.chunk import (
    chunk_gated_delta_rule,
)
from tokenspeed_kernel.ops.attention.gdn._triton.chunk_delta_h import CHUNK_SIZE
from tokenspeed_kernel.ops.attention.gdn._triton.index import (
    clear_chunk_plan_cache,
    prepare_chunk_indices,
    set_total_chunks_hint,
    set_total_chunks_hint_uniform,
)
from tokenspeed_kernel.ops.attention.gdn._triton.prefill_state_inputs import (
    prepare_prefill_state_inputs,
)
from tokenspeed_kernel.ops.attention.gdn._triton.qkv_split import (
    fused_qkv_split_gdn_prefill,
    pack_gdn_projection,
)
from tokenspeed_kernel.ops.attention.gdn._triton.retained import (
    GDN_HISTORY_TILE,
    gdn_retained_commit_kernel,
    project_gdn_history,
)
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

# The payload stores take ptxas to 172 registers, a CTA per SM fewer; 168 keeps three CTAs.
_TREE_VERIFY_REPLAY_MAX_REGISTERS = 168
# BF16 state tree verify on gfx950: the whole K row in one chunk, one wave per 64-wide V
# tile, halved while the programs do not yet fill the SMs.
_TREE_VERIFY_BF16_STATE_BV = 64
_TREE_VERIFY_BF16_STATE_NUM_WARPS = 1


# Process-wide cache of the constant chain ancestor bitmasks, keyed by device
# and batch geometry, so they are built once instead of on every verify call.
_CHAIN_ANCESTORS: dict[tuple[torch.device, int, int], torch.Tensor] = {}


def _chain_ancestors(q: torch.Tensor) -> torch.Tensor:
    batch, tokens = q.shape[:2]
    key = (q.device, batch, tokens)
    ancestors = _CHAIN_ANCESTORS.get(key)
    if ancestors is None:
        steps = torch.arange(tokens, device=q.device, dtype=torch.int64)
        ancestors = ((1 << (steps + 1)) - 1).repeat(batch, 1)
        _CHAIN_ANCESTORS[key] = ancestors
    return ancestors


@register_kernel(
    "attention",
    "gdn_chunk_prefill",
    name="triton_gdn_chunk_prefill",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures(
        ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16}
    ),
    priority=Priority.PORTABLE,
    traits={
        "output_h": frozenset({False, True}),
        "qk_l2norm": frozenset({False, True}),
        "state_checkpoints": frozenset({False, True}),
        "decay_lower_bound": frozenset({False, True}),
    },
)
def triton_gdn_chunk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: float | None,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_householder: int,
    decay_lower_bound: float | None,
    qk_l2norm: bool = False,
    output_final_state: bool = True,
    output_h: bool = False,
    state_checkpoints: GdnStateCheckpoints | None = None,
) -> GdnChunkPrefillResult:
    # initial_state arrives K-last [N, H, V, K] (the shared contract); this
    # backend's FLA math needs [N, H, K, V], so transpose in (materialized:
    # the Triton kernel below has no dynamic-stride support for h0).
    initial_state_fla = initial_state.transpose(-2, -1).contiguous()
    result = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state_fla,
        output_final_state=output_final_state or output_h,
        cu_seqlens=cu_seqlens,
        head_first=False,
        use_qk_l2norm_in_kernel=qk_l2norm,
        output_h=output_h,
        state_checkpoints=state_checkpoints,
        num_householder=num_householder,
        decay_lower_bound=decay_lower_bound,
    )
    if output_h:
        out, final_state, h = result
        final_state_klast = (
            final_state.transpose(-2, -1) if final_state is not None else None
        )
        return GdnChunkPrefillResult(
            out=out,
            final_state=final_state_klast,
            h=h.transpose(-2, -1),
            h_layout=GdnCheckpointLayout.FLA,
        )
    out, final_state = result
    final_state_klast = (
        final_state.transpose(-2, -1) if final_state is not None else None
    )
    return GdnChunkPrefillResult(out=out, final_state=final_state_klast)


# ===-----------------------------------------------------------------------===#
# GDN decode / MTP (K-last, portable fallback for flashinfer's Hopper+ kernels)
# ===-----------------------------------------------------------------------===#


@triton.jit
def _latest_ancestor(ancestors_row, step, valid):
    """Parent of ``step`` (scalar or vector) in a tree's ancestor-or-self bitmask row: the highest bit below its own, -1 for a root."""
    above = tl.load(ancestors_row + step, mask=valid, other=0) & (
        (tl.full([], 1, tl.int64) << step.to(tl.int64)) - 1
    )
    return 63 - libdevice.clz(above)


@triton.jit(
    do_not_specialize=[
        "T",
        "h0_row_stride",
        "ht_row_stride",
        "intermediate_row_stride",
        "q_stride_b",
        "q_stride_t",
        "q_stride_h",
        "k_stride_b",
        "k_stride_t",
        "k_stride_h",
        "k_stride_n",
        "v_stride_b",
        "v_stride_t",
        "v_stride_h",
        "v_stride_n",
        "a_stride_b",
        "a_stride_t",
        "a_stride_h",
        "b_stride_b",
        "b_stride_t",
        "b_stride_h",
        "b_stride_n",
        "decay_lower_bound",
    ],
    do_not_specialize_on_alignment=["q", "k", "v", "a", "b"],
)
def _fused_gdn_decode_update_kernel(
    A_log,
    a,
    dt_bias,
    softplus_beta,
    softplus_threshold,
    decay_lower_bound,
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
    scale,
    T,
    q_stride_b,
    q_stride_t,
    q_stride_h,
    k_stride_b,
    k_stride_t,
    k_stride_h,
    k_stride_n,
    v_stride_b,
    v_stride_t,
    v_stride_h,
    v_stride_n,
    a_stride_b,
    a_stride_t,
    a_stride_h,
    b_stride_b,
    b_stride_t,
    b_stride_h,
    b_stride_n,
    q_stride_d: tl.constexpr,
    k_stride_d: tl.constexpr,
    v_stride_d: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
    HAS_DECAY_LOWER_BOUND: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    DISABLE_STATE_UPDATE: tl.constexpr,
    CACHE_INTERMEDIATE_STATES: tl.constexpr,
    HAS_OUTPUT_STATE_INDICES: tl.constexpr,
    HAS_PER_TOKEN_OUTPUT_STATE_INDICES: tl.constexpr,
    HAS_TREE: tl.constexpr,
    T_BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    """Dense-batch (no varlen) sigmoid-gating delta-rule / DeltaProduct decode/MTP update.

    q: [B, T, H, K]; k: [B, T, H, n, K]; v: [B, T, HV, n, V]; a: [B, T, HV];
    b: [B, T, HV, n]; o: [B, T, HV, V] (input strides are runtime so decode
    can consume packed or projection-strided views without copies or
    recompilation). h0_source is the K-last ``[pool_size, HV, V, K]`` SSM state
    pool (matches gdn_chunk_prefill's contract); h0_indices ([B]) selects each
    batch entry's read row, ``-1`` skipped (state contribution treated as zero
    -- mirrors flashinfer's float32 legacy decode path; output for that batch
    entry is undefined). ``ht_dest`` is the K-last pool both output-state index
    forms address; it may be ``h0_source`` itself. All state row strides,
    including the dense intermediate buffer's, stay runtime so both tree-output
    forms keep the same layout and rounding of their reductions.

    Per token t: decay ``S *= exp(g_t)`` is applied once (with ``g_t`` clamped
    at ``decay_lower_bound`` when ``HAS_DECAY_LOWER_BOUND``), then
    ``NUM_HOUSEHOLDER`` rank-1 delta updates run with ``S`` in registers, then
    one readout ``o_t = scale * S q_t`` is written.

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
    i_n = (i_nh // HV).to(tl.int64)
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)

    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)

    p_q = q + i_n * q_stride_b + i_h.to(tl.int64) * q_stride_h + o_k * q_stride_d
    p_k = k + i_n * k_stride_b + i_h.to(tl.int64) * k_stride_h + o_k * k_stride_d
    p_v = v + i_n * v_stride_b + i_hv.to(tl.int64) * v_stride_h + o_v * v_stride_d
    p_b = b + i_n * b_stride_b + i_hv.to(tl.int64) * b_stride_h
    p_o = o + (i_n * T * HV + i_hv) * V + o_v

    p_A_log = A_log + i_hv
    p_a = a + i_n * a_stride_b + i_hv.to(tl.int64) * a_stride_h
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

    b_A_log = tl.load(p_A_log).to(tl.float32)
    b_dt_bias = tl.load(p_dt_bias).to(tl.float32)
    n_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
    n_a = tl.load(p_a).to(tl.float32)
    if NUM_HOUSEHOLDER == 1:
        n_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        n_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        n_b = tl.load(p_b).to(tl.float32)
    for step_idx in range(0, T):
        b_q = n_q
        b_a = n_a
        has_next = step_idx + 1 < T
        n_q = tl.load(p_q + q_stride_t, mask=mask_k & has_next, other=0).to(tl.float32)
        n_a = tl.load(p_a + a_stride_t, mask=has_next, other=0).to(tl.float32)
        if NUM_HOUSEHOLDER == 1:
            b_k = n_k
            b_v = n_v
            b_b = n_b
            n_k = tl.load(p_k + k_stride_t, mask=mask_k & has_next, other=0).to(
                tl.float32
            )
            n_v = tl.load(p_v + v_stride_t, mask=mask_v & has_next, other=0).to(
                tl.float32
            )
            n_b = tl.load(p_b + b_stride_t, mask=has_next, other=0).to(tl.float32)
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
                            + (i_n * T + parent) * intermediate_row_stride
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
        if HAS_DECAY_LOWER_BOUND:
            b_g = tl.maximum(b_g, decay_lower_bound)

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q / (tl.sqrt(tl.sum(b_q * b_q) + 1e-6))
        b_q = b_q * scale

        # Decay the state once per real token, then apply NUM_HOUSEHOLDER
        # rank-1 delta updates while b_h stays in registers.
        b_h *= tl.exp(b_g)
        if NUM_HOUSEHOLDER == 1:
            b_beta = 1.0 / (1.0 + tl.exp(-b_b))
            if USE_QK_L2NORM_IN_KERNEL:
                b_k = b_k / (tl.sqrt(tl.sum(b_k * b_k) + 1e-6))
            b_v -= tl.sum(b_h * b_k[:, None], 0)
            b_v *= b_beta
            b_h += b_k[:, None] * b_v[None, :]
        else:
            for j in tl.static_range(NUM_HOUSEHOLDER):
                b_kj = tl.load(p_k + j * k_stride_n, mask=mask_k, other=0).to(
                    tl.float32
                )
                b_vj = tl.load(p_v + j * v_stride_n, mask=mask_v, other=0).to(
                    tl.float32
                )
                b_bj = tl.load(p_b + j * b_stride_n).to(tl.float32)
                b_beta = 1.0 / (1.0 + tl.exp(-b_bj))
                if USE_QK_L2NORM_IN_KERNEL:
                    b_kj = b_kj / (tl.sqrt(tl.sum(b_kj * b_kj) + 1e-6))
                b_vj -= tl.sum(b_h * b_kj[:, None], 0)
                b_vj *= b_beta
                b_h += b_kj[:, None] * b_vj[None, :]

        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        if CACHE_INTERMEDIATE_STATES:
            cache_ptr = (
                intermediate_states_buffer
                + (i_n * T + step_idx) * intermediate_row_stride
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
            out_idx = tl.load(per_token_output_state_indices + i_n * T + step_idx).to(
                tl.int64
            )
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

        p_q += q_stride_t
        p_k += k_stride_t
        p_v += v_stride_t
        p_b += b_stride_t
        p_o += HV * V
        p_a += a_stride_t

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
    num_householder: int,
    decay_lower_bound: float | None,
    scale: float | None,
    use_qk_l2norm: bool,
    disable_state_update: bool,
    output_state_indices: torch.Tensor | None,
    intermediate_states_buffer: torch.Tensor | None,
    per_token_output_state_indices: torch.Tensor | None,
    tree_ancestors: torch.Tensor | None,
    compile_only: bool,
) -> torch.Tensor:
    """Shared launcher for the ``gdn_decode_step`` (T=1) / ``gdn_decode_mtp``
    (T>1) Triton fallback kernels. q: [B, T, H, K]; k: [B, T, H, (n,) K];
    v: [B, T, HV, (n,) V]; a: [B, T, HV]; b: [B, T, HV (, n)]; initial_state
    is the K-last [pool_size, HV, V, K] SSM state pool (the shared runtime
    contract -- see module docstring); output_state is the K-last pool the
    output-state indices address (None: initial_state). ``compile_only``
    prepares the specialization without launching it.
    """
    enable_pdl = pdl_enabled()
    if k.ndim == 4:
        k = k.unsqueeze(3)
    if v.ndim == 4:
        v = v.unsqueeze(3)
    if b.ndim == 3:
        b = b.unsqueeze(3)
    B, T, H, K = q.shape
    HV = v.shape[2]
    V = v.shape[4]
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

    o = q.new_empty(B, T, HV, V)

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
        decay_lower_bound=(
            0.0 if decay_lower_bound is None else float(decay_lower_bound)
        ),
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
        scale=scale,
        T=T,
        q_stride_b=q.stride(0),
        q_stride_t=q.stride(1),
        q_stride_h=q.stride(2),
        k_stride_b=k.stride(0),
        k_stride_t=k.stride(1),
        k_stride_h=k.stride(2),
        k_stride_n=k.stride(3),
        v_stride_b=v.stride(0),
        v_stride_t=v.stride(1),
        v_stride_h=v.stride(2),
        v_stride_n=v.stride(3),
        a_stride_b=a.stride(0),
        a_stride_t=a.stride(1),
        a_stride_h=a.stride(2),
        b_stride_b=b.stride(0),
        b_stride_t=b.stride(1),
        b_stride_h=b.stride(2),
        b_stride_n=b.stride(3),
        q_stride_d=q.stride(3),
        k_stride_d=k.stride(4),
        v_stride_d=v.stride(4),
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        NUM_HOUSEHOLDER=num_householder,
        HAS_DECAY_LOWER_BOUND=decay_lower_bound is not None,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm,
        DISABLE_STATE_UPDATE=disable_state_update,
        CACHE_INTERMEDIATE_STATES=intermediate_states_buffer is not None,
        HAS_OUTPUT_STATE_INDICES=output_state_indices is not None,
        HAS_PER_TOKEN_OUTPUT_STATE_INDICES=(per_token_output_state_indices is not None),
        HAS_TREE=tree_ancestors is not None,
        T_BLOCK=1 if tree_ancestors is None else triton.next_power_of_2(T),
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
    "gdn_decode_step",
    name="triton_gdn_decode_step",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures(
        ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16}
    ),
    priority=Priority.PORTABLE,
    traits={
        "strided_qkv": frozenset({False, True}),
        "strided_state": frozenset({False, True}),
        "padding_safe": frozenset({False, True}),
        "decay_lower_bound": frozenset({False, True}),
    },
)
def triton_gdn_decode_step(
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
    num_householder: int,
    decay_lower_bound: float | None,
    scale: float | None = None,
    output_state_indices: torch.Tensor | None = None,
    use_qk_l2norm: bool = True,
) -> torch.Tensor:
    """Portable Triton implementation for ``gdn_decode_step`` (GDN and GDP).

    State is always updated: to ``output_state_indices`` when given, else back
    to ``initial_state_indices`` in place.
    """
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
        output_state=None,
        num_householder=num_householder,
        decay_lower_bound=decay_lower_bound,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        disable_state_update=False,
        output_state_indices=output_state_indices,
        intermediate_states_buffer=None,
        per_token_output_state_indices=None,
        tree_ancestors=None,
        compile_only=False,
    )


@triton.jit(
    do_not_specialize=[
        "T",
        "h0_row_stride",
        "record_slot_stride",
        "record_slot_count",
        "decay_lower_bound",
    ],
    do_not_specialize_on_alignment=["a", "b"],
)
def _gdn_tree_verify_chunked_kernel(
    A_log,
    a,
    dt_bias,
    softplus_beta,
    softplus_threshold,
    decay_lower_bound,
    q,
    k,
    v,
    b,
    o,
    h0_source,
    h0_row_stride,
    h0_indices,
    tree_ancestors,
    replay,
    records,
    record_slots,
    previous_rows,
    previous_lengths,
    record_slot_stride,
    record_slot_count,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    T_BLOCK: tl.constexpr,
    HAS_REPLAY: tl.constexpr,
    HAS_RETAINED: tl.constexpr,
    HAS_DECAY_LOWER_BOUND: tl.constexpr,
    LOG2_T_BLOCK: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
    Q_STRIDES: tl.constexpr,
    K_STRIDES: tl.constexpr,
    V_STRIDES: tl.constexpr,
    A_STRIDES: tl.constexpr,
    B_STRIDES: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
    RAW_DOT: tl.constexpr,
):
    """ReplaySSM draft-tree GDN verify of up to ``T_BLOCK`` nodes at once, in the chunked form.

    q, k, v, a, b, o and the K-last state pool are as in
    ``_fused_gdn_decode_update_kernel``; ``tree_ancestors`` is the ``[B, T]``
    int64 ancestor-or-self bitmask. With ``G_t`` the gate summed over node t's
    root path, ``D[t, s] = exp(G_t - G_s)`` for each ancestor s (summed over
    the path segment, not subtracted), and ``U`` the beta-scaled delta updates
    solving ``(I + beta * D_strict * k k^T) U = beta * (v - exp(G) * k h0)``,
    node t's output is ``exp(G_t) q_t h0 + sum_s D[t, s] (q_t . k_s) U_s``:
    the recurrence along that path, without its serial steps. The pool is left
    untouched. With ``HAS_REPLAY`` it also copies each node's k, v, a and b, as
    loaded, into its ``replay`` row ``[k | v | a | b]`` (the ReplaySSM payload).
    With ``RAW_DOT`` (a bf16 state with bf16 q and k) the four Gram products take
    the loaded bf16 q, k and state rows as MMA operands, accumulate in fp32 and
    apply the l2norm/scale factors to the products, instead of upcasting the
    operands for IEEE fp32 dots.
    """
    # The retained records store normalized fp32 keys, which RAW_DOT never forms.
    tl.static_assert(not (RAW_DOT and HAS_RETAINED))
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = (i_nh // HV).to(tl.int64), i_nh % HV
    i_h = i_hv // (HV // H)
    nodes = tl.arange(0, T_BLOCK)
    valid = nodes < T
    o_v = i_v * BV + tl.arange(0, BV)
    mask_v = o_v < V

    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        # Release successor setup; its wait still guards all dependent reads.
        tl.extra.cuda.gdc_launch_dependents()

    b_A = tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    b_dt_bias = tl.load(dt_bias + i_hv).to(tl.float32)

    p_q = q + i_n * Q_STRIDES[0] + nodes[:, None] * Q_STRIDES[1] + i_h * Q_STRIDES[2]
    p_k = k + i_n * K_STRIDES[0] + nodes[:, None] * K_STRIDES[1] + i_h * K_STRIDES[2]
    idx = tl.load(h0_indices + i_n).to(tl.int64)
    p_h0 = h0_source + idx * h0_row_stride + i_hv * V * K + o_v[:, None] * K
    if HAS_RETAINED:
        slot = tl.load(record_slots + i_n).to(tl.int64)
        live_slot = (slot > 0) & (slot < record_slot_count - 1) & (idx >= 0)
        previous = tl.load(previous_rows + i_n).to(tl.int64)
        length = tl.load(previous_lengths + previous, live_slot & (previous >= 0), 0)
        record_base = records + slot * record_slot_stride
        RECORD_WIDTH: tl.constexpr = H * K + HV * (V + 1)
        candidates = record_base + (length.to(tl.int64) + nodes) * RECORD_WIDTH

    b_v = tl.load(
        v
        + i_n * V_STRIDES[0]
        + nodes[:, None] * V_STRIDES[1]
        + i_hv * V_STRIDES[2]
        + o_v[None, :] * V_STRIDES[3],
        mask=valid[:, None] & mask_v[None, :],
        other=0,
    )
    b_a = tl.load(
        a + i_n * A_STRIDES[0] + nodes * A_STRIDES[1] + i_hv * A_STRIDES[2],
        mask=valid,
        other=0,
    )
    b_b = tl.load(
        b + i_n * B_STRIDES[0] + nodes * B_STRIDES[1] + i_hv * B_STRIDES[2],
        mask=valid,
        other=0,
    )
    REPLAY_WIDTH: tl.constexpr = H * K + HV * V + 2 * HV
    p_replay = replay + (i_n * T + nodes).to(tl.int64) * REPLAY_WIDTH
    # Gates come from each value head's first V tile, k from each key head's first value head.
    writes_k = HAS_REPLAY & (i_v == 0) & (i_hv % (HV // H) == 0)
    if HAS_REPLAY:
        tl.store(
            p_replay[:, None] + H * K + i_hv * V + o_v[None, :],
            b_v,
            mask=valid[:, None] & mask_v[None, :],
        )
        tl.store(p_replay + H * K + HV * V + i_hv, b_a, mask=valid & (i_v == 0))
        tl.store(p_replay + H * K + HV * V + HV + i_hv, b_b, mask=valid & (i_v == 0))
    b_v = b_v.to(tl.float32)
    b_a = b_a.to(tl.float32)
    b_b = b_b.to(tl.float32)

    r_q = tl.full([T_BLOCK], 1.0, tl.float32) * scale
    r_k = tl.full([T_BLOCK], 1.0, tl.float32)
    if USE_QK_L2NORM_IN_KERNEL:
        sq_q = tl.zeros([T_BLOCK], dtype=tl.float32)
        sq_k = tl.zeros([T_BLOCK], dtype=tl.float32)
        for kc in tl.static_range(0, K, BK):
            o_k = kc + tl.arange(0, BK)
            mask_qk = valid[:, None] & (o_k < K)[None, :]
            x_q = tl.load(p_q + o_k[None, :] * Q_STRIDES[3], mask=mask_qk, other=0)
            x_k = tl.load(p_k + o_k[None, :] * K_STRIDES[3], mask=mask_qk, other=0)
            sq_q += tl.sum(x_q.to(tl.float32) * x_q.to(tl.float32), 1)
            sq_k += tl.sum(x_k.to(tl.float32) * x_k.to(tl.float32), 1)
        r_q = scale / tl.sqrt(sq_q + 1e-6)
        r_k = 1.0 / tl.sqrt(sq_k + 1e-6)

    # K-chunked so the h0 tile and the normalized rows never all sit in registers.
    kk = tl.zeros([T_BLOCK, T_BLOCK], dtype=tl.float32)
    qk = tl.zeros([T_BLOCK, T_BLOCK], dtype=tl.float32)
    kh = tl.zeros([T_BLOCK, BV], dtype=tl.float32)
    qh = tl.zeros([T_BLOCK, BV], dtype=tl.float32)
    # Pipelined: a small grid is latency-bound on the cold state rows.
    for kc in tl.range(0, K, BK, num_stages=3):
        o_k = kc + tl.arange(0, BK)
        mask_qk = valid[:, None] & (o_k < K)[None, :]
        c_q = tl.load(p_q + o_k[None, :] * Q_STRIDES[3], mask=mask_qk, other=0)
        c_k = tl.load(p_k + o_k[None, :] * K_STRIDES[3], mask=mask_qk, other=0)
        if HAS_REPLAY:
            tl.store(
                p_replay[:, None] + i_h * K + o_k[None, :], c_k, mask=mask_qk & writes_k
            )
        # The K-last pool row loads as [BV, BK] with K contiguous.
        c_h = tl.load(
            p_h0 + o_k[None, :],
            mask=(idx >= 0) & mask_v[:, None] & (o_k < K)[None, :],
            other=0,
        )
        if RAW_DOT:
            kk += tl.dot(c_k, tl.trans(c_k))
            qk += tl.dot(c_q, tl.trans(c_k))
            kh += tl.dot(c_k, tl.trans(c_h))
            qh += tl.dot(c_q, tl.trans(c_h))
        else:
            c_q = c_q.to(tl.float32) * r_q[:, None]
            c_k = c_k.to(tl.float32) * r_k[:, None]
            c_h = c_h.to(tl.float32)
            kk += tl.dot(c_k, tl.trans(c_k), input_precision=DOT_PRECISION)
            qk += tl.dot(c_q, tl.trans(c_k), input_precision=DOT_PRECISION)
            kh += tl.dot(c_k, tl.trans(c_h), input_precision=DOT_PRECISION)
            qh += tl.dot(c_q, tl.trans(c_h), input_precision=DOT_PRECISION)
        if HAS_RETAINED:
            # Each key is shared by a group of value heads and all its tiles.
            store_key = live_slot & (i_v == 0) & (i_hv % (HV // H) == 0)
            tl.store(
                candidates[:, None] + i_h * K + o_k[None, :],
                c_k,
                mask=mask_qk & store_key,
            )
    if RAW_DOT:
        kk = kk * r_k[:, None] * tl.reshape(r_k, (1, T_BLOCK))
        qk = qk * r_q[:, None] * tl.reshape(r_k, (1, T_BLOCK))
        kh = kh * r_k[:, None]
        qh = qh * r_q[:, None]

    if HAS_RETAINED:
        qhT, khT = project_gdn_history(
            tl.trans(qh),
            tl.trans(kh),
            record_base,
            length,
            p_q,
            p_k,
            r_q,
            r_k,
            valid,
            o_v,
            i_h,
            i_hv,
            H,
            HV,
            K,
            V,
            BK,
            Q_STRIDES[3],
            K_STRIDES[3],
            DOT_PRECISION,
            0,
        )
        qh, kh = tl.trans(qhT), tl.trans(khT)

    x = b_a + b_dt_bias
    beta_x = softplus_beta * x
    softplus_x = tl.where(
        beta_x <= softplus_threshold,
        (1.0 / softplus_beta) * tl.log(1.0 + tl.exp(beta_x)),
        x,
    )
    # A finite floor keeps an infinite gate's zero decay out of 0 * inf below.
    gate_floor = decay_lower_bound if HAS_DECAY_LOWER_BOUND else -1e30
    b_g = tl.maximum(-b_A * softplus_x, gate_floor)
    b_beta = 1.0 / (1.0 + tl.exp(-b_b))

    if HAS_RETAINED:
        b_g = tl.where(valid, b_g, 0.0)
        b_beta = tl.where(valid, b_beta, 0.0)
        anc = nodes[None, :] <= nodes[:, None]
    else:
        bits = tl.load(tree_ancestors + i_n * T + nodes, mask=valid, other=0)
        anc = ((bits[:, None] >> nodes[None, :].to(tl.int64)) & 1) != 0
    path_gates = tl.where(anc, b_g[None, :], 0.0)
    gate = tl.sum(path_gates, 1)
    # Sum each segment's gates exactly: the gates on t's path off s's path.
    segment = tl.dot(
        path_gates, tl.trans(tl.where(anc, 0.0, 1.0)), input_precision="ieee"
    )
    decay = tl.where(anc, tl.exp(segment), 0.0)
    m = tl.where(
        anc & (nodes[:, None] != nodes[None, :]), b_beta[:, None] * decay * kk, 0.0
    )
    # (I + m)^-1 by doubling diagonal blocks: [[A, 0], [C, B]]^-1 = [[A^-1, 0], [-B^-1 C A^-1, B^-1]].
    block = nodes[:, None] ^ nodes[None, :]
    inv = (block == 0).to(tl.float32) - tl.where(block == 1, m, 0.0)
    for level in tl.static_range(1, LOG2_T_BLOCK):
        c = tl.where((block >> level) == 1, m, 0.0)
        inv -= tl.dot(
            inv,
            tl.dot(c, inv, input_precision=DOT_PRECISION),
            input_precision=DOT_PRECISION,
        )

    decay_h0 = tl.exp(gate)[:, None]
    # A vanished decay drops the h0 terms even where an extreme state overflowed them.
    kh = tl.where(decay_h0 > 0, decay_h0 * kh, 0.0)
    qh = tl.where(decay_h0 > 0, decay_h0 * qh, 0.0)
    u = tl.dot(inv, b_beta[:, None] * (b_v - kh), input_precision=DOT_PRECISION)
    if HAS_RETAINED:
        tl.store(
            candidates[:, None] + H * K + i_hv * V + o_v[None, :],
            u,
            mask=live_slot & valid[:, None] & mask_v[None, :],
        )
        tl.store(
            candidates + H * K + HV * V + i_hv,
            b_g,
            mask=live_slot & valid & (i_v == 0),
        )
    b_o = qh + tl.dot(decay * qk, u, input_precision=DOT_PRECISION)
    if HAS_RETAINED:
        b_o = tl.where(idx >= 0, b_o, 0.0)
    tl.store(
        o + ((i_n * T + nodes[:, None]) * HV + i_hv) * V + o_v[None, :],
        b_o.to(o.dtype.element_ty),
        mask=valid[:, None] & mask_v[None, :],
    )


def _launch_gdn_tree_verify_chunked(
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
    decay_lower_bound: float | None,
    scale: float | None,
    use_qk_l2norm: bool,
    tree_ancestors: torch.Tensor | None,
    replay_payload: torch.Tensor | None,
    retained: GdnRetainedReplay | None,
    compile_only: bool,
) -> torch.Tensor:
    enable_pdl = pdl_enabled()
    if k.ndim == 5:
        k = k.squeeze(3)
    if v.ndim == 5:
        v = v.squeeze(3)
    if b.ndim == 4:
        b = b.squeeze(3)
    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[3]
    if scale is None:
        scale = K**-0.5
    if replay_payload is not None and (
        replay_payload.shape != (B * T, H * K + HV * V + 2 * HV)
        or not replay_payload.is_contiguous()
        or {replay_payload.dtype, k.dtype, v.dtype, a.dtype, b.dtype} != {q.dtype}
    ):
        raise ValueError(
            "replay_payload must be a contiguous [B * T, H * K + HV * V + 2 * HV] "
            "tensor of the dtype of q, k, v, a and b"
        )
    o = q.new_empty(B, T, HV, V)
    # Once the (request, head) programs outnumber the SMs, fewer and wider V tiles are faster.
    wide = B * HV > current_platform().sm_count
    key_tile = max(16, triton.next_power_of_2(K))
    value_tile = max(16, triton.next_power_of_2(V))
    BV = min(value_tile, 128 if wide else 64)
    # Half-width V tiles (>= 16 for tl.dot) fill the SMs at a few requests, up to two programs per SM.
    if BV >= 32 and triton.cdiv(V, BV // 2) * B * HV <= 2 * current_platform().sm_count:
        BV //= 2
    if not 1 <= T <= GDN_TREE_VERIFY_CHUNKED_MAX_NODES:
        raise ValueError(
            f"the chunked tree verify holds 1 to {GDN_TREE_VERIFY_CHUNKED_MAX_NODES} "
            f"nodes, got {T}"
        )
    # One tile of the tree's size: 16 rows (the smallest tl.dot operand) or 32.
    T_BLOCK = max(16, triton.next_power_of_2(T))
    # gfx950 tiles for 32-row trees; 16-row ones keep the tiles they had.
    amd_32 = current_platform().is_cdna4 and T_BLOCK == 32
    # On gfx950, the only AMD target it is measured on, a bf16 state with bf16 q
    # and k feeds the MMAs directly; that path is bound by the state rows and
    # fastest with single-wave V tiles. FP16 is not a
    # --mamba-ssm-dtype choice, so an fp16 state keeps the validated fp32 path.
    # The retained-history verify keeps the IEEE fp32 path: its history projection
    # needs more registers than one wave holds.
    raw_dot = (
        current_platform().is_cdna4
        and retained is None
        and initial_state.dtype == q.dtype == k.dtype
        and q.dtype == torch.bfloat16
    )
    if raw_dot:
        BV = min(value_tile, _TREE_VERIFY_BF16_STATE_BV)
        if BV >= 32 and triton.cdiv(V, BV) * B * HV <= current_platform().sm_count:
            BV //= 2
    arguments = dict(
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        decay_lower_bound=(
            0.0 if decay_lower_bound is None else float(decay_lower_bound)
        ),
        q=q,
        k=k,
        v=v,
        b=b,
        o=o,
        h0_source=initial_state,
        h0_row_stride=initial_state.stride(0),
        h0_indices=initial_state_indices,
        tree_ancestors=tree_ancestors,
        replay=o if replay_payload is None else replay_payload,
        records=None if retained is None else retained.records,
        record_slots=None if retained is None else retained.slots,
        previous_rows=None if retained is None else retained.previous_rows,
        previous_lengths=None if retained is None else retained.previous_lengths,
        record_slot_stride=0 if retained is None else retained.records.stride(0),
        record_slot_count=0 if retained is None else retained.records.shape[0],
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        # Half as many K steps, in the same K order for every V tile.
        BK=key_tile if raw_dot else max(16, min(key_tile, 64 if amd_32 else 32)),
        BV=BV,
        T_BLOCK=T_BLOCK,
        HAS_REPLAY=replay_payload is not None,
        HAS_RETAINED=retained is not None,
        HAS_DECAY_LOWER_BOUND=decay_lower_bound is not None,
        LOG2_T_BLOCK=T_BLOCK.bit_length() - 1,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm,
        # Three TF32 products per FP32 one keep FP32 accuracy on tensor cores.
        DOT_PRECISION="tf32x3" if current_platform().is_nvidia else "ieee",
        Q_STRIDES=q.stride(),
        K_STRIDES=k.stride(),
        V_STRIDES=v.stride(),
        A_STRIDES=a.stride(),
        B_STRIDES=b.stride(),
        ENABLE_PDL=enable_pdl,
        RAW_DOT=raw_dot,
        num_warps=_TREE_VERIFY_BF16_STATE_NUM_WARPS if raw_dot else 4,
        **({"num_stages": 1} if raw_dot else {}),
        # 16x16 MFMA tiles: the 32x32 ones the compiler picks take 1.6x as long.
        # The raw-MMA path keeps the compiler's pick, 1.25x faster there at 32 requests.
        **({"matrix_instr_nonkdim": 16} if amd_32 and not raw_dot else {}),
        **({"launch_pdl": True} if enable_pdl else {}),
        **(
            {"maxnreg": _TREE_VERIFY_REPLAY_MAX_REGISTERS}
            if replay_payload is not None and current_platform().is_nvidia
            else {}
        ),
    )
    if compile_only or is_warming_up():
        # Include the wide and half-width tiles reachable at later batches.
        tiles = {min(value_tile, width) for width in (64, 128)}
        tiles |= {tile // 2 for tile in tiles if tile >= 32}
        if raw_dot:
            tiles = {min(value_tile, _TREE_VERIFY_BF16_STATE_BV)}
            tiles |= {tile // 2 for tile in tiles if tile >= 32}
        for tile in sorted(tiles):
            _gdn_tree_verify_chunked_kernel.warmup(
                **{**arguments, "BV": tile},
                grid=(triton.cdiv(V, tile), B * HV),
            )
    if not compile_only:
        _gdn_tree_verify_chunked_kernel[(triton.cdiv(V, BV), B * HV)](**arguments)
    return o


@register_kernel(
    "attention",
    "gdn_decode_mtp",
    name="triton_gdn_decode_mtp",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures(
        ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16}
    ),
    priority=Priority.PORTABLE,
    traits={
        "tree": frozenset({False, True}),
        "padding_safe": frozenset({False, True}),
        "separate_output_state": frozenset({False, True}),
        "strided_qkv": frozenset({False, True}),
        "strided_state": frozenset({False, True}),
        "decay_lower_bound": frozenset({False, True}),
    },
)
def triton_gdn_decode_mtp(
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
    num_householder: int,
    decay_lower_bound: float | None,
    scale: float | None = None,
    disable_state_update: bool = True,
    use_qk_l2norm: bool = True,
    intermediate_states_buffer: torch.Tensor | None = None,
    output_state_indices: torch.Tensor | None = None,
    output_state: torch.Tensor | None = None,
    tree_ancestors: torch.Tensor | None,
    replay_payload: torch.Tensor | None = None,
) -> torch.Tensor:
    """Portable Triton implementation for ``gdn_decode_mtp`` (GDN and GDP).

    Supports both batch-scoped intermediate-state caching and direct per-token
    pool scatter through ``output_state_indices``, and draft trees: for
    ``num_householder == 1``, ReplaySSM trees given no
    ``intermediate_states_buffer`` run in the chunked form (which also fills
    ``replay_payload``), while all other cases (including ``num_householder >
    1``) run step by step with state in registers.
    """
    if (
        num_householder == 1
        and tree_ancestors is None
        and disable_state_update
        and intermediate_states_buffer is None
        and output_state_indices is None
        and output_state is None
    ):
        form = gdn_chain_verify_form(
            q.shape[1], q.shape[0] * v.shape[2], initial_state.dtype, chain_form=False
        )
        if (
            is_warming_up()
            and form is GdnChainVerifyForm.STEP
            and gdn_chain_verify_form(
                q.shape[1],
                GDN_CHAIN_VERIFY_CHUNKED_MIN_STATES,
                initial_state.dtype,
                chain_form=False,
            )
            is GdnChainVerifyForm.TREE
        ):
            _launch_gdn_tree_verify_chunked(
                q,
                k,
                v,
                A_log=A_log,
                a=a,
                dt_bias=dt_bias,
                b=b,
                initial_state=initial_state,
                initial_state_indices=initial_state_indices,
                decay_lower_bound=decay_lower_bound,
                scale=scale,
                use_qk_l2norm=use_qk_l2norm,
                # Compile-only warmup needs the mask's pointer type, not its data.
                tree_ancestors=torch.empty(1, dtype=torch.int64, device=q.device),
                replay_payload=replay_payload,
                retained=None,
                compile_only=True,
            )
        if form is GdnChainVerifyForm.TREE:
            if is_warming_up() and replay_payload is None:
                # A smaller serving batch can select the step form instead.
                _launch_fused_gdn_decode_update(
                    q,
                    k,
                    v,
                    A_log=A_log,
                    a=a,
                    dt_bias=dt_bias,
                    b=b,
                    initial_state=initial_state,
                    initial_state_indices=initial_state_indices,
                    output_state=None,
                    num_householder=num_householder,
                    decay_lower_bound=decay_lower_bound,
                    scale=scale,
                    use_qk_l2norm=use_qk_l2norm,
                    disable_state_update=True,
                    output_state_indices=None,
                    intermediate_states_buffer=None,
                    per_token_output_state_indices=None,
                    tree_ancestors=None,
                    compile_only=True,
                )
            tree_ancestors = _chain_ancestors(q)
    if (
        num_householder == 1
        and tree_ancestors is not None
        and output_state_indices is None
        and intermediate_states_buffer is None
    ):
        return _launch_gdn_tree_verify_chunked(
            q,
            k,
            v,
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            decay_lower_bound=decay_lower_bound,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
            tree_ancestors=tree_ancestors,
            replay_payload=replay_payload,
            retained=None,
            compile_only=False,
        )
    if replay_payload is not None:
        raise ValueError("only a chunked ReplaySSM tree verify fills replay_payload")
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
        num_householder=num_householder,
        decay_lower_bound=decay_lower_bound,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        disable_state_update=disable_state_update,
        output_state_indices=None,
        intermediate_states_buffer=intermediate_states_buffer,
        per_token_output_state_indices=output_state_indices,
        tree_ancestors=tree_ancestors,
        compile_only=False,
    )


@register_kernel(
    "attention",
    "gdn_decode_mtp_retained",
    name="triton_gdn_decode_mtp_retained",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures(
        ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16}
    ),
    priority=Priority.PORTABLE,
    traits={
        "state_dtype": frozenset({torch.bfloat16, torch.float16, torch.float32}),
        # Retained chains verify in the chunked tree form off Blackwell, so to 32 tokens on
        # gfx950, where 17 to 32 run 1.4x to 5x as fast as the step form.
        "verify_tokens": frozenset(range(1, GDN_TREE_VERIFY_CHUNKED_MAX_NODES + 1)),
    },
)
def triton_gdn_decode_mtp_retained(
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
    scale: float | None,
    use_qk_l2norm: bool,
    pending_replay: GdnRetainedReplay,
) -> torch.Tensor:
    """Read the retained GDN history and record this chain's candidates."""
    platform = current_platform()
    if (
        platform.is_nvidia
        and platform.arch_version >= ArchVersion(10, 0)
        and (
            gdn_chain_verify_supported(q.shape[-1], v.shape[-1], initial_state.dtype)
            or supports_fp32_retained_chain(
                q.shape[-1], v.shape[-1], q.shape[1], initial_state.dtype
            )
        )
        and _chain_rows_dense(q, k, v, a, b)
    ):
        return launch_gdn_chain_verify(
            q,
            k,
            v,
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
            retained=pending_replay,
        )
    return _launch_gdn_tree_verify_chunked(
        q,
        k,
        v,
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        decay_lower_bound=None,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        tree_ancestors=None,
        replay_payload=None,
        retained=pending_replay,
        compile_only=False,
    )


@register_kernel(
    "attention",
    "gdn_decode_mtp",
    name="triton_gdn_deferred_mtp",
    solution="triton",
    capability=CapabilityRequirement(
        vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
    ),
    signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
    # A solution-wide "triton" override skips platform and trait filters.
    # Keep the ordinary chain first and gate deferred replay by its own trait.
    priority=Priority.SPECIALIZED,
    traits={
        "head_dim": frozenset({64, 128}),
        "value_head_dim": frozenset({64, 128}),
        "verify_tokens": frozenset(range(2, 9)),
        "num_householder": frozenset({1}),
        "decay_lower_bound": frozenset({False}),
        "output_only": frozenset({True}),
        "tree": frozenset({False}),
        "varlen": frozenset({False}),
        "pending_replay": frozenset({True}),
        "replay_payload": frozenset({False}),
        "output_norm": frozenset({False}),
        "strided_qkv": frozenset({False, True}),
        "strided_state": frozenset({False, True}),
    },
)
def triton_gdn_deferred_mtp(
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
    scale: float | None,
    disable_state_update: bool,
    use_qk_l2norm: bool,
    intermediate_states_buffer: torch.Tensor | None,
    output_state_indices: torch.Tensor | None,
    output_state: torch.Tensor | None,
    tree_ancestors: torch.Tensor | None,
    replay_payload: torch.Tensor | None,
    pending_replay=None,
    num_householder: int,
    decay_lower_bound: float | None,
) -> torch.Tensor:
    """Replay the accepted prefix into its live page while verifying the next chain."""
    if pending_replay is None or not current_platform().is_ppu:
        raise ValueError("deferred Triton replay requires a pending PPU chain")
    if num_householder != 1 or decay_lower_bound is not None:
        raise ValueError(
            "deferred replay requires num_householder=1 and decay_lower_bound=None"
        )
    if not disable_state_update or any(
        x is not None
        for x in (
            intermediate_states_buffer,
            output_state_indices,
            output_state,
            tree_ancestors,
            replay_payload,
        )
    ):
        raise ValueError("deferred replay requires output-only chains")
    from tokenspeed_kernel_ppu.ops.attention.gdn.deferred_verify import (
        launch_gdn_deferred_verify,
    )

    return launch_gdn_deferred_verify(
        q,
        k,
        v,
        pending=pending_replay,
        sm_count=current_platform().sm_count,
        warmup=is_warming_up(),
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
    )


@register_kernel(
    "attention",
    "gdn_decode_mtp",
    name="triton_gdn_decode_mtp_chain",
    solution="triton",
    capability=CapabilityRequirement(
        vendors=frozenset({"nvidia", "thead"}),
        vendor_min_arch_versions={
            "nvidia": ArchVersion(10, 0),
            "thead": ArchVersion(1, 5),
        },
        max_arch_version=ArchVersion(10, 7),
    ),
    signatures=format_signatures(
        ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16}
    ),
    priority=Priority.SPECIALIZED + 1,
    traits={
        "chunked_chain": frozenset({True}),
        "pending_replay": frozenset({False}),
        "verify_tokens": frozenset(range(2, 17)),
        "num_householder": frozenset({1}),
        "decay_lower_bound": frozenset({False}),
        "output_only": frozenset({True}),
        "tree": frozenset({False}),
        "replay_payload": frozenset({False}),
        "strided_qkv": frozenset({False, True}),
        "strided_state": frozenset({False, True}),
        "separate_output_state": frozenset({False}),
    },
)
def triton_gdn_decode_mtp_chain(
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
    num_householder: int,
    decay_lower_bound: float | None,
    scale: float | None,
    disable_state_update: bool,
    use_qk_l2norm: bool,
    intermediate_states_buffer: torch.Tensor | None,
    output_state_indices: torch.Tensor | None,
    output_state: torch.Tensor | None,
    tree_ancestors: torch.Tensor | None,
    replay_payload: torch.Tensor | None,
) -> torch.Tensor:
    """Chunked chain candidate for the common MTP output-only contract.

    Tensor arguments and scaling follow ``gdn_decode_mtp``. State updates must
    be disabled; intermediate states, output destinations, tree masks and a
    replay-payload destination must be absent. Returns ``[B, T, HV, V]`` in
    the query dtype without writing the committed state.
    """
    if num_householder != 1 or decay_lower_bound is not None:
        raise ValueError(
            "the chunked chain kernel requires num_householder=1 and "
            f"decay_lower_bound=None, got {num_householder=}, {decay_lower_bound=}"
        )
    if k.ndim == 5:
        k = k.squeeze(3)
    if v.ndim == 5:
        v = v.squeeze(3)
    if b.ndim == 4:
        b = b.squeeze(3)
    if not disable_state_update or any(
        x is not None
        for x in (
            intermediate_states_buffer,
            output_state_indices,
            output_state,
            tree_ancestors,
            replay_payload,
        )
    ):
        raise ValueError("the chunked chain kernel requires output-only chains")
    return launch_gdn_chain_verify(
        q,
        k,
        v,
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        retained=None,
    )


@register_kernel(
    "attention",
    "gdn_chain_verify",
    name="triton_gdn_chain_verify",
    solution="triton",
    # Its small 16-bit dots are not validated on AMD.
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "thead"})),
    signatures=format_signatures(
        ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16}
    ),
    priority=Priority.PORTABLE,
    traits={
        "strided_state": frozenset({False, True}),
        "num_householder": frozenset({1}),
        "decay_lower_bound": frozenset({False}),
    },
)
def triton_gdn_chain_verify(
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
    num_householder: int,
    decay_lower_bound: float | None,
    scale: float | None,
    use_qk_l2norm: bool,
) -> torch.Tensor:
    """Read-only chain verify in the chunked form (see ``gdn_chain_verify``)."""
    if num_householder != 1 or decay_lower_bound is not None:
        raise ValueError(
            "triton_gdn_chain_verify requires num_householder=1 and "
            f"decay_lower_bound=None, got {num_householder=}, {decay_lower_bound=}"
        )
    if k.ndim == 5:
        k = k.squeeze(3)
    if v.ndim == 5:
        v = v.squeeze(3)
    if b.ndim == 4:
        b = b.squeeze(3)
    return launch_gdn_chain_verify(
        q,
        k,
        v,
        A_log=A_log,
        a=a,
        dt_bias=dt_bias,
        b=b,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        retained=None,
    )


# ===-----------------------------------------------------------------------===#
# ReplaySSM accepted-prefix commit
# ===-----------------------------------------------------------------------===#


@triton.jit(do_not_specialize=["B"])
def _gdn_selected_requests(mask, selected, B, BLOCK: tl.constexpr):
    count = tl.full((), 0, tl.int32)
    for first in range(tl.cdiv(B, BLOCK)):
        row = first.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        keep = tl.load(mask + row, row < B, False)
        prefix = tl.cumsum(keep.to(tl.int32))
        tl.store(selected + (count + prefix - 1).to(tl.int64), row.to(tl.int32), keep)
        count += tl.sum(keep.to(tl.int32))
    tl.store(selected + B, count)


def _retained_fold_tiles(geometry, state_dtype, capacity, *, fp32_tile_limit):
    platform = current_platform()
    heads, value_heads, key_dim, value_dim = geometry
    use_bf16_dot = platform.is_nvidia and state_dtype != torch.float32
    single_history_tile = capacity <= GDN_HISTORY_TILE.value
    wide_values = use_bf16_dot and single_history_tile
    key_tile_limit = 64 if use_bf16_dot else fp32_tile_limit
    value_tile_limit = 128 if wide_values else key_tile_limit
    bk = max(16, min(triton.next_power_of_2(key_dim), key_tile_limit))
    bv = max(16, min(triton.next_power_of_2(value_dim), value_tile_limit))
    tiles = value_heads * triton.cdiv(key_dim, bk) * triton.cdiv(value_dim, bv)
    cta_budget = 16 * platform.sm_count if wide_values else 1024
    return (
        tiles,
        cta_budget,
        dict(
            H=heads,
            HV=value_heads,
            K=key_dim,
            V=value_dim,
            BK=bk,
            BV=bv,
            DOT_PRECISION=(
                "bf16" if use_bf16_dot else "tf32x3" if platform.is_nvidia else "ieee"
            ),
            SINGLE_HISTORY_TILE=single_history_tile,
        ),
    )


@register_kernel(
    "attention",
    "gdn_retained_commit",
    name="triton_gdn_retained_commit",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures(("q", "k", "v"), "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def triton_gdn_retained_commit(
    records: torch.Tensor,
    *,
    slots: torch.Tensor,
    lengths: torch.Tensor,
    state_addresses: torch.Tensor,
    state_row_strides: torch.Tensor,
    read_indices: torch.Tensor,
    write_indices: torch.Tensor,
    request_mask: torch.Tensor | None,
    request_workspace: torch.Tensor,
    geometry: tuple[int, int, int, int],
    state_dtype: torch.dtype,
    group_indices: torch.Tensor | None,
) -> None:
    """Fold selected accepted GDN records into their destination pages."""
    batch = slots.numel()
    layers = records.shape[0]
    if layers == 0:
        return
    if request_mask is not None:
        _gdn_selected_requests[(1,)](
            request_mask, request_workspace, batch, BLOCK=128, num_warps=4
        )
    tiles, cta_budget, config = _retained_fold_tiles(
        geometry, state_dtype, records.shape[2], fp32_tile_limit=32
    )
    enable_pdl = pdl_enabled()
    ctas_per_layer = min(batch * tiles, triton.cdiv(cta_budget, layers))
    gdn_retained_commit_kernel[(ctas_per_layer, layers)](
        records,
        slots,
        lengths,
        state_addresses,
        state_row_strides,
        group_indices,
        read_indices,
        write_indices,
        request_workspace,
        batch,
        records.stride(1),
        records.stride(0),
        read_indices.stride(0),
        write_indices.stride(0),
        STATE_DTYPE={
            torch.float16: tl.float16,
            torch.bfloat16: tl.bfloat16,
            torch.float32: tl.float32,
        }[state_dtype],
        GROUPED=group_indices is not None,
        ENABLE_PDL=enable_pdl,
        **config,
        **({"launch_pdl": True} if enable_pdl else {}),
    )


@register_kernel(
    "attention",
    "gdn_retained_conv_update",
    name="triton_gdn_retained_conv_update",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures(
        ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16}
    ),
    priority=Priority.PORTABLE,
)
def triton_gdn_retained_conv_update(
    qkv,
    weights,
    *,
    conv_state,
    ring,
    heads,
    slots,
    read_indices,
    write_indices,
    query_start_loc,
    verify_width,
    activation,
    bias,
):
    from tokenspeed_kernel.ops.conv._triton.ring import retained_conv1d_update

    return retained_conv1d_update(
        qkv,
        weights,
        read_indices,
        live_indices=write_indices,
        ring=ring,
        ring_heads=heads,
        record_slots=slots,
        page_count=conv_state.shape[0],
        conv_state=conv_state,
        activation=activation,
        draft_token_num=verify_width,
        query_start_loc=query_start_loc,
        bias=bias,
    )


@register_kernel(
    "attention",
    "gdn_retained_round",
    name="triton_gdn_retained_round",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures(("q", "k", "v"), "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def triton_gdn_retained_round(
    records,
    ring,
    *,
    slot_state,
    slots,
    read_pages,
    write_pages,
    request_slots,
    stopped,
    accepted,
    prepared_lengths,
    prepared_heads,
    state_addresses,
    state_strides,
    conv_addresses,
    conv_strides,
    group_indices,
    geometry,
    state_dtype,
    verify_width,
    taps,
    fold_stream=None,
    fold_ready_event=None,
    fold_done_event=None,
    round_scratch=None,
    round_count=None,
):
    from tokenspeed_kernel.ops.attention.gdn._triton.retained import (
        GDN_HISTORY_TILE,
        gdn_retained_round_compact_tile_kernel,
        gdn_retained_round_head_fold_kernel,
        gdn_retained_round_select_kernel,
    )

    groups, batch = write_pages.shape
    if batch == 0:
        return
    layers, slot_count, capacity, _ = records.shape
    state_tl_dtype = {
        torch.float16: tl.float16,
        torch.bfloat16: tl.bfloat16,
        torch.float32: tl.float32,
    }[state_dtype]

    if (round_scratch is None) != (round_count is None):
        raise ValueError(
            "round_scratch and round_count must both be provided or both omitted"
        )
    device = write_pages.device
    used_temp_scratch = round_scratch is None
    if not used_temp_scratch:
        assert round_scratch is not None and round_count is not None
        selected_rows = round_scratch[0, :batch]
        selected_lens = round_scratch[1, :batch]
        selected_heads = (
            round_scratch[2, :batch] if accepted is not None else selected_rows
        )
        selected_count = round_count
    else:
        selected_rows = torch.empty((batch,), dtype=torch.int32, device=device)
        selected_lens = torch.empty((batch,), dtype=torch.int32, device=device)
        selected_heads = (
            torch.empty((batch,), dtype=torch.int32, device=device)
            if accepted is not None
            else selected_rows
        )
        selected_count = torch.empty((1,), dtype=torch.int32, device=device)

    enable_pdl = pdl_enabled()
    pdl_kw = {"launch_pdl": True} if enable_pdl else {}
    gdn_retained_round_select_kernel[(1,)](
        slot_state,
        slots,
        read_pages,
        write_pages,
        request_slots,
        stopped,
        accepted,
        prepared_lengths,
        prepared_heads,
        selected_rows,
        selected_lens,
        selected_heads,
        selected_count,
        batch,
        slot_count,
        0 if stopped is None else stopped.numel(),
        read_pages.stride(0),
        write_pages.stride(0),
        GROUPS=groups,
        GROUP_BLOCK=triton.next_power_of_2(groups),
        WIDTH=verify_width,
        CAPACITY=capacity,
        TAPS=taps,
        ACCEPT=accepted is not None,
        BLOCK=256,
        ENABLE_PDL=enable_pdl,
        num_warps=4,
        **pdl_kw,
    )
    platform = current_platform()
    heads, value_heads, key_dim, value_dim = geometry
    single_history_tile = capacity <= GDN_HISTORY_TILE.value
    use_async_stream = (
        fold_stream is not None
        and fold_ready_event is not None
        and fold_done_event is not None
    )
    if use_async_stream:
        caller_stream = torch.cuda.current_stream(device)
        fold_ready_event.record(caller_stream)
        fold_stream.wait_event(fold_ready_event)
        if used_temp_scratch:
            selected_rows.record_stream(fold_stream)
            selected_lens.record_stream(fold_stream)
            if accepted is not None:
                selected_heads.record_stream(fold_stream)
            selected_count.record_stream(fold_stream)
        read_pages.record_stream(fold_stream)
        write_pages.record_stream(fold_stream)

    def _launch_fold() -> None:
        if (
            accepted is None
            and single_history_tile
            and state_dtype == torch.float32
            and key_dim <= 128
            and value_dim >= 16
        ):
            bk = max(16, triton.next_power_of_2(key_dim))
            bv = 16
            n_progs = min(16 * platform.sm_count, batch * layers * value_heads)
            dot_precision = "tf32x3" if platform.is_nvidia else "ieee"
            num_warps = 4 if platform.is_nvidia else 2
            gdn_retained_round_head_fold_kernel[(n_progs,)](
                records,
                slots,
                read_pages,
                write_pages,
                selected_rows,
                selected_lens,
                selected_count,
                state_addresses,
                state_strides,
                group_indices,
                read_pages.stride(0),
                write_pages.stride(0),
                records.stride(1),
                records.stride(0),
                LAYERS=layers,
                H=heads,
                HV=value_heads,
                K=key_dim,
                V=value_dim,
                BK=bk,
                BV=bv,
                STATE_DTYPE=state_tl_dtype,
                DOT_PRECISION=dot_precision,
                ENABLE_PDL=enable_pdl,
                num_warps=num_warps,
                num_stages=2,
                **pdl_kw,
            )
            return

        tiles, _budget, config = _retained_fold_tiles(
            geometry,
            state_dtype,
            capacity,
            fp32_tile_limit=64 if platform.is_nvidia else 32,
        )
        # ACCEPT rarely stops requests (0 in steady decode); cap grid at 2*SM
        # so empty-exit launches avoid 2K+ CTA startup overhead.
        grid_mult = 2 if accepted is not None else 16
        n_progs = min(grid_mult * platform.sm_count, batch * layers * tiles)
        gdn_retained_round_compact_tile_kernel[(n_progs,)](
            records,
            ring,
            slots,
            read_pages,
            write_pages,
            selected_rows,
            selected_lens,
            selected_heads,
            selected_count,
            state_addresses,
            state_strides,
            conv_addresses,
            conv_strides,
            group_indices,
            read_pages.stride(0),
            write_pages.stride(0),
            records.stride(1),
            records.stride(0),
            ring.stride(1),
            ring.stride(0),
            LAYERS=layers,
            WIDTH=verify_width,
            CHANNELS=ring.shape[-1],
            TAPS=taps,
            CONV_BLOCK=256,
            ACCEPT=accepted is not None,
            STATE_DTYPE=state_tl_dtype,
            ENABLE_PDL=enable_pdl,
            **config,
            **pdl_kw,
        )

    if use_async_stream:
        with torch.cuda.stream(fold_stream):
            _launch_fold()
            fold_done_event.record(fold_stream)
    else:
        _launch_fold()


@register_kernel(
    "attention",
    "gdn_retained_prefill",
    name="triton_gdn_retained_prefill",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures(("q", "k", "v"), "dense", {torch.float32}),
    priority=Priority.PORTABLE,
)
def triton_gdn_retained_prefill(
    records,
    ring,
    *,
    slot_state,
    slots,
    initial,
    has_history,
    conv,
    live_pages,
    geometry,
):
    from tokenspeed_kernel.ops.attention.gdn._triton.retained import (
        gdn_retained_prefill_kernel,
    )

    batch = slots.numel()
    if batch == 0:
        return
    slot_count, capacity, _ = records.shape
    tiles, budget, config = _retained_fold_tiles(
        geometry, initial.dtype, capacity, fp32_tile_limit=32
    )
    splits = min(tiles, triton.cdiv(budget, batch))
    gdn_retained_prefill_kernel[(batch, splits)](
        records,
        ring,
        slot_state,
        slots,
        initial,
        has_history,
        conv,
        live_pages,
        slot_count,
        records.stride(0),
        ring.stride(0),
        initial.stride(0),
        *conv.stride(),
        CHANNELS=conv.shape[1],
        TAPS=conv.shape[2],
        RING_ROWS=ring.shape[1],
        BLOCK=256,
        **config,
    )


@register_kernel(
    "attention",
    "gdn_retained_conv_writeback",
    name="triton_gdn_retained_conv_writeback",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=format_signatures(
        ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16, torch.float32}
    ),
    priority=Priority.PORTABLE,
)
def triton_gdn_retained_conv_writeback(
    ring,
    *,
    slots,
    heads,
    pages,
    selected,
    conv_addresses,
    conv_strides,
    group_indices,
    taps,
):
    from tokenspeed_kernel.ops.attention.gdn._triton.retained import (
        gdn_retained_conv_writeback_kernel,
    )

    layers, slot_count, rows, channels = ring.shape
    batch = slots.numel()
    if batch == 0 or taps == 0:
        return
    block = 256
    ctas_per_layer = min(
        batch * triton.cdiv(channels, block), triton.cdiv(1024, layers)
    )
    gdn_retained_conv_writeback_kernel[(ctas_per_layer, layers)](
        ring,
        slots,
        heads,
        pages,
        selected,
        conv_addresses,
        conv_strides,
        group_indices,
        batch,
        slot_count,
        ring.stride(1),
        ring.stride(0),
        pages.stride(0),
        CHANNELS=channels,
        TAPS=taps,
        RING_ROWS=rows,
        CONV_DTYPE={
            torch.float16: tl.float16,
            torch.bfloat16: tl.bfloat16,
            torch.float32: tl.float32,
        }[ring.dtype],
        BLOCK=block,
    )


@gluon.jit(
    do_not_specialize=[
        "B",
        "T",
        "PAYLOAD_LAYER_STRIDE",
        "L",
        "decay_lower_bound",
    ]
)
def _gdn_replay_commit_kernel(
    payload,
    parameters,
    state_addresses,
    state_row_strides,
    read_indices,
    write_indices,
    accepted_length,
    selected_requests,
    decay_lower_bound,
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
    STATE_DTYPE_CODE: gl.constexpr,
    ENABLE_PDL: gl.constexpr,
    WARP_SIZE: gl.constexpr,
    THREADS_V: gl.constexpr,
    SPT_K: gl.constexpr,
    TOKENS_PER_CHUNK: gl.constexpr,
    NUM_HOUSEHOLDER: gl.constexpr,
    N_POW2: gl.constexpr,
    HAS_DECAY_LOWER_BOUND: gl.constexpr,
):
    """Recompute accepted GDN states with one Triton program per state tile."""
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        # Release successor setup; its wait still guards all dependent reads.
        tl.extra.cuda.gdc_launch_dependents()
    units: gl.constexpr = HV * gl.cdiv(V, BV)
    work_begin, work_end, work_stride = 0, 1, 1
    if selected_requests is not None:
        work_begin = gl.program_id(0).to(gl.int64)
        work_end = gl.load(selected_requests + B).to(gl.int64) * L * units
        work_stride = gl.num_programs(0)
    for item in range(work_begin, work_end, work_stride):
        work = gl.program_id(0)
        if selected_requests is not None:
            work = item
        i_n = work // units
        i_l = gl.program_id(1)
        if selected_requests is not None:
            i_l = i_n % L
            i_n = gl.load(selected_requests + i_n // L).to(gl.int64)
        i_hv = ((work // gl.cdiv(V, BV)) % HV).to(gl.int32)
        i_v = (work % gl.cdiv(V, BV)).to(gl.int32)
        i_k = 0
        i_h = i_hv // (HV // H)
        # Adjacent CTAs cover contiguous V tiles; lanes own contiguous K.
        # Warps own independent V columns.
        layout: gl.constexpr = gl.BlockedLayout(
            [SPT_K, 1], [WARP_SIZE // THREADS_V, THREADS_V], [1, gl.num_warps()], [0, 1]
        )
        o_k = i_k * BK + gl.arange(0, BK, layout=gl.SliceLayout(1, layout))
        o_v = i_v * BV + gl.arange(0, BV, layout=gl.SliceLayout(0, layout))
        mask_k = o_k < K
        mask_v = o_v < V
        mask_h = mask_k[:, None] & mask_v[None, :]

        key_width: gl.constexpr = H * NUM_HOUSEHOLDER * K
        value_width: gl.constexpr = HV * NUM_HOUSEHOLDER * V
        payload_width: gl.constexpr = (
            key_width + value_width + HV * (1 + NUM_HOUSEHOLDER)
        )
        layer_base = i_l.to(gl.int64) * PAYLOAD_LAYER_STRIDE
        request_base = layer_base + i_n.to(gl.int64) * T * payload_width

        layer_request = i_l.to(gl.int64) * B + i_n
        read_idx = gl.load(read_indices + layer_request).to(gl.int64)
        steps = gl.load(accepted_length + i_n).to(gl.int32)
        steps = gl.minimum(gl.maximum(steps, 0), T)
        state_address = gl.load(state_addresses + i_l)
        if STATE_DTYPE_CODE == 0:
            state_pool = state_address.to(gl.pointer_type(gl.bfloat16))
        elif STATE_DTYPE_CODE == 1:
            state_pool = state_address.to(gl.pointer_type(gl.float16))
        else:
            state_pool = state_address.to(gl.pointer_type(gl.float32))
        state_row_stride = gl.load(state_row_strides + i_l).to(gl.int64)
        parameter_base = i_l * 2 * HV + i_hv
        raw_A = gl.load(parameters + parameter_base).to(gl.float32)
        b_dt_bias = gl.load(parameters + parameter_base + HV).to(gl.float32)
        write_idx = gl.load(write_indices + layer_request).to(gl.int64)
        # Pool row strides can break alignment; check each actual row address.
        STATE_BITS: gl.constexpr = 32 if STATE_DTYPE_CODE == 2 else 16
        PACK: gl.constexpr = 64 // STATE_BITS
        PACK_WORDS: gl.constexpr = SPT_K // PACK
        STATE_ALIGNMENT: gl.constexpr = 8 * PACK_WORDS
        if STATE_DTYPE_CODE == 2 and K % PACK == 0:
            # Each 64-bit word holds two FP32 elements.
            packed_3d: gl.constexpr = gl.BlockedLayout(
                [PACK_WORDS, PACK, 1],
                [WARP_SIZE // THREADS_V, 1, THREADS_V],
                [1, 1, gl.num_warps()],
                [1, 0, 2],
            )
            packed_layout: gl.constexpr = gl.SliceLayout(1, packed_3d)
            packed_k = i_k * (BK // PACK) + gl.arange(
                0, BK // PACK, layout=gl.SliceLayout(1, packed_layout)
            )
            packed_v = i_v * BV + gl.arange(
                0, BV, layout=gl.SliceLayout(0, packed_layout)
            )
            pack_shift = (
                gl.arange(
                    0, PACK, layout=gl.SliceLayout(0, gl.SliceLayout(2, packed_3d))
                )
                * STATE_BITS
            )
            packed_mask = (packed_k < K // PACK)[:, None] & (packed_v < V)[None, :]
        b_h = gl.zeros([BK, BV], dtype=gl.float32, layout=layout)
        if read_idx >= 0:
            base = state_pool + read_idx * state_row_stride + i_hv * V * K
            if K % PACK == 0:
                if (base.to(gl.uint64) & (STATE_ALIGNMENT - 1)) == 0:
                    # Unsigned pointers isolate alignment hints from the fallback.
                    if STATE_DTYPE_CODE == 2:
                        packed_ptr = base.to(gl.pointer_type(gl.uint64))
                        packed_ptr = gl.multiple_of(packed_ptr, STATE_ALIGNMENT)
                        raw = gl.load(
                            packed_ptr
                            + packed_v[None, :] * (K // PACK)
                            + packed_k[:, None],
                            mask=packed_mask,
                            other=0,
                        )
                        bits = raw[:, None, :] >> pack_shift[None, :, None]
                        values = bits.to(gl.uint32).to(gl.float32, bitcast=True)
                        b_h = gl.convert_layout(gl.reshape(values, [BK, BV]), layout)
                    else:
                        aligned_ptr = base.to(gl.pointer_type(gl.uint16))
                        aligned_ptr = gl.multiple_of(aligned_ptr, STATE_ALIGNMENT)
                        raw = gl.load(
                            aligned_ptr + o_v[None, :] * K + o_k[:, None],
                            mask=mask_h,
                            other=0,
                        )
                        if STATE_DTYPE_CODE == 0:
                            b_h = raw.to(gl.bfloat16, bitcast=True).to(gl.float32)
                        else:
                            b_h = raw.to(gl.float16, bitcast=True).to(gl.float32)
                else:
                    p_h0 = base + o_v[None, :] * K + o_k[:, None]
                    b_h = gl.load(p_h0, mask=mask_h, other=0).to(gl.float32)
            else:
                p_h0 = base + o_v[None, :] * K + o_k[:, None]
                b_h = gl.load(p_h0, mask=mask_h, other=0).to(gl.float32)

        b_A = -gl.exp(raw_A)
        # Preserve normalization order while matching shared reads to state packing.
        key_layout: gl.constexpr = gl.BlockedLayout(
            [1, 2 if STATE_DTYPE_CODE == 2 else 4],
            [THREADS_V, WARP_SIZE // THREADS_V],
            [gl.num_warps(), 1],
            [1, 0],
        )
        key_read_layout: gl.constexpr = gl.BlockedLayout(
            [1, SPT_K], [THREADS_V, WARP_SIZE // THREADS_V], [gl.num_warps(), 1], [1, 0]
        )
        value_layout: gl.constexpr = gl.BlockedLayout(
            [1, 2], [4, WARP_SIZE // 4], [1, gl.num_warps()], [1, 0]
        )
        shared_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
        if NUM_HOUSEHOLDER == 1:
            shared_k = gl.allocate_shared_memory(
                gl.float32, [TOKENS_PER_CHUNK, BK], shared_layout
            )
            shared_v = gl.allocate_shared_memory(
                gl.float32, [TOKENS_PER_CHUNK, BV], shared_layout
            )
        else:
            shared_k = gl.allocate_shared_memory(
                gl.float32, [N_POW2, TOKENS_PER_CHUNK, BK], shared_layout
            )
            shared_v = gl.allocate_shared_memory(
                gl.float32, [N_POW2, TOKENS_PER_CHUNK, BV], shared_layout
            )
        key_nodes = gl.arange(0, TOKENS_PER_CHUNK, layout=gl.SliceLayout(1, key_layout))
        keys = gl.arange(0, BK, layout=gl.SliceLayout(0, key_layout))
        value_nodes = gl.arange(
            0, TOKENS_PER_CHUNK, layout=gl.SliceLayout(1, value_layout)
        )
        values = i_v * BV + gl.arange(0, BV, layout=gl.SliceLayout(0, value_layout))
        gate_layout: gl.constexpr = gl.BlockedLayout(
            [1], [WARP_SIZE], [gl.num_warps()], [0]
        )
        for start in range(0, steps, TOKENS_PER_CHUNK):
            key_tokens = start + key_nodes
            key_rows = payload + request_base + key_tokens.to(gl.int64) * payload_width
            value_tokens = start + value_nodes
            value_rows = (
                payload + request_base + value_tokens.to(gl.int64) * payload_width
            )
            raw_a = gl.load(
                key_rows + key_width + value_width + i_hv,
                mask=key_tokens < steps,
                other=0,
            ).to(gl.float32)
            x = raw_a + b_dt_bias
            softplus = gl.where(x <= 20.0, gl.log(1.0 + gl.exp(x)), x)
            log_decay = b_A * softplus
            if HAS_DECAY_LOWER_BOUND:
                log_decay = gl.maximum(log_decay, decay_lower_bound)
            decay = gl.convert_layout(gl.exp(log_decay), gate_layout)
            if NUM_HOUSEHOLDER == 1:
                keys_raw = gl.load(
                    key_rows[:, None] + i_h * K + keys[None, :],
                    mask=(key_tokens < steps)[:, None] & (keys < K)[None, :],
                    other=0,
                ).to(gl.float32)
                keys_normalized = (
                    keys_raw / gl.sqrt(gl.sum(keys_raw * keys_raw, 1) + 1e-6)[:, None]
                )
                shared_k.store(keys_normalized)
                values_raw = gl.load(
                    value_rows[:, None] + key_width + i_hv * V + values[None, :],
                    mask=(value_tokens < steps)[:, None] & (values < V)[None, :],
                    other=0,
                ).to(gl.float32)
                shared_v.store(values_raw)
                raw_b = gl.load(
                    key_rows + key_width + value_width + HV + i_hv,
                    mask=key_tokens < steps,
                    other=0,
                ).to(gl.float32)
                beta = gl.convert_layout(1.0 / (1.0 + gl.exp(-raw_b)), gate_layout)
                gl.barrier()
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
                            gl.reshape(shared_v.slice(step, 1).load(layout), [BV]),
                            gl.SliceLayout(0, layout),
                        )
                        next_h = b_h * b_decay
                        delta = b_v - gl.sum(next_h * b_k[:, None], 0)
                        next_h += b_k[:, None] * (delta * b_beta)[None, :]
                        b_h = next_h
            else:
                betas = ()
                for j in gl.static_range(NUM_HOUSEHOLDER):
                    keys_raw = gl.load(
                        key_rows[:, None]
                        + (i_h * NUM_HOUSEHOLDER + j) * K
                        + keys[None, :],
                        mask=(key_tokens < steps)[:, None] & (keys < K)[None, :],
                        other=0,
                    ).to(gl.float32)
                    keys_normalized = (
                        keys_raw
                        / gl.sqrt(gl.sum(keys_raw * keys_raw, 1) + 1e-6)[:, None]
                    )
                    shared_k.index(j).store(keys_normalized)
                    values_raw = gl.load(
                        value_rows[:, None]
                        + key_width
                        + (i_hv * NUM_HOUSEHOLDER + j) * V
                        + values[None, :],
                        mask=(value_tokens < steps)[:, None] & (values < V)[None, :],
                        other=0,
                    ).to(gl.float32)
                    shared_v.index(j).store(values_raw)
                    raw_b = gl.load(
                        key_rows
                        + key_width
                        + value_width
                        + HV
                        + i_hv * NUM_HOUSEHOLDER
                        + j,
                        mask=key_tokens < steps,
                        other=0,
                    ).to(gl.float32)
                    beta_j = gl.convert_layout(
                        1.0 / (1.0 + gl.exp(-raw_b)), gate_layout
                    )
                    betas = betas + (beta_j,)
                gl.barrier()
                for step in gl.static_range(0, TOKENS_PER_CHUNK):
                    if start + step < steps:
                        index = gl.full([1], step, gl.int32, layout=gate_layout)
                        b_decay = gl.sum(gl.gather(decay, index, 0), 0)
                        next_h = b_h * b_decay
                        for j in gl.static_range(NUM_HOUSEHOLDER):
                            b_beta = gl.sum(gl.gather(betas[j], index, 0), 0)
                            b_k = gl.convert_layout(
                                gl.reshape(
                                    shared_k.index(j)
                                    .slice(step, 1)
                                    .load(key_read_layout),
                                    [BK],
                                ),
                                gl.SliceLayout(1, layout),
                            )
                            b_v = gl.convert_layout(
                                gl.reshape(
                                    shared_v.index(j).slice(step, 1).load(layout), [BV]
                                ),
                                gl.SliceLayout(0, layout),
                            )
                            delta = b_v - gl.sum(next_h * b_k[:, None], 0)
                            next_h += b_k[:, None] * (delta * b_beta)[None, :]
                        b_h = next_h
            # Finish every consumer before overwriting the next shared chunk.
            gl.barrier()

        if write_idx >= 0:
            base = state_pool + write_idx * state_row_stride + i_hv * V * K
            if K % PACK == 0:
                if (base.to(gl.uint64) & (STATE_ALIGNMENT - 1)) == 0:
                    # Unsigned pointers isolate alignment hints from the fallback.
                    if STATE_DTYPE_CODE == 2:
                        packed_ptr = base.to(gl.pointer_type(gl.uint64))
                        packed_ptr = gl.multiple_of(packed_ptr, STATE_ALIGNMENT)
                        packed_values = gl.convert_layout(
                            gl.reshape(b_h, [BK // PACK, PACK, BV]), packed_3d
                        )
                        bits = packed_values.to(gl.uint32, bitcast=True).to(gl.uint64)
                        raw = gl.sum(bits << pack_shift[None, :, None], 1)
                        gl.store(
                            packed_ptr
                            + packed_v[None, :] * (K // PACK)
                            + packed_k[:, None],
                            raw,
                            mask=packed_mask,
                        )
                    else:
                        aligned_ptr = base.to(gl.pointer_type(gl.uint16))
                        if STATE_DTYPE_CODE == 0:
                            bits = b_h.to(gl.bfloat16).to(gl.uint16, bitcast=True)
                        else:
                            bits = b_h.to(gl.float16).to(gl.uint16, bitcast=True)
                        aligned_ptr = gl.multiple_of(aligned_ptr, STATE_ALIGNMENT)
                        gl.store(
                            aligned_ptr + o_v[None, :] * K + o_k[:, None],
                            bits,
                            mask=mask_h,
                        )
                else:
                    p_out = base + o_v[None, :] * K + o_k[:, None]
                    gl.store(p_out, b_h.to(p_out.dtype.element_ty), mask=mask_h)
            else:
                p_out = base + o_v[None, :] * K + o_k[:, None]
                gl.store(p_out, b_h.to(p_out.dtype.element_ty), mask=mask_h)

    # Pipelined variant for BF16 states and payloads with 128-wide keys: one CTA per
    # (layer, request, key head) walks its value heads' V tiles through a two-stage
    # cp.async shared-memory ring, so the next tile's state streams in while the
    # current tile replays (the per-tile kernel above has nothing in flight while its
    # CTAs compute). The per-tile gate math, the chunk loop around the token steps and
    # all register layouts are the kernel above's, so results are bitwise equal:
    # the compiler pairs and contracts the fp32 step math per block, and moving the
    # step loop out of the chunk loop or normalizing keys from a vector shared-memory
    # load flips about 1e-7 of the outputs by one bf16 ulp. Needs 16-byte aligned
    # pool rows (checked by the caller from the host-side pool tables).


@gluon.constexpr_function
def _prefetch_l1_asm(outputs, inputs):
    (ptrs,) = inputs
    return "\n".join(f"prefetch.global.L1 [{p}];" for p in ptrs)


@gluon.constexpr_function
def _has_async_load():
    return hasattr(gl.nvidia.ampere.async_copy, "async_load")


@gluon.jit
def _gdn_stage_async(dst, src, mask, IS_PPU: gl.constexpr):
    # Older PPU SDKs expose only the original name. Newer Gluon retains
    # that name as a stub that raises at compile time.
    if IS_PPU and not _has_async_load():
        gl.nvidia.ampere.async_copy.async_copy_global_to_shared(dst, src, mask=mask)
    else:
        gl.nvidia.ampere.async_copy.async_load(dst, src, mask=mask)


@gluon.jit(do_not_specialize=["B", "T", "PAYLOAD_LAYER_STRIDE", "L"])
def _gdn_replay_commit_ring_kernel(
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
    IS_PPU: gl.constexpr,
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
            _gdn_stage_async(
                values_smem.index(jt),
                src,
                mask=(t_v < steps)[:, None] & (c_vv < BV)[None, :],
                IS_PPU=IS_PPU,
            )
        for s in gl.static_range(STAGES - 1):
            if s < TILES:
                _gdn_stage_async(
                    ring.index(s),
                    read_base
                    + (first_hv + s // NV) * (V * K)
                    + (s % NV) * (BV * K)
                    + tile_offsets,
                    mask=state_mask,
                    IS_PPU=IS_PPU,
                )
            gl.nvidia.ampere.async_copy.commit_group()

        if not IS_PPU:
            # Warm L1 with the gate rows the per-tile loads below read.
            pf_layout: gl.constexpr = gl.BlockedLayout(
                [1], [WARP_SIZE], [gl.num_warps()], [0]
            )
            lane = gl.arange(0, 64, layout=pf_layout)
            tok = gl.minimum(lane // 16, T - 1)
            li = lane % 16
            line_off = gl.where(
                li < 2,
                i_h * K + li * 64,
                gl.where(
                    li < 8,
                    key_width + first_hv * V + (li - 2) * 64,
                    gl.where(li < 11, key_width + value_width + (li - 8) * 64, 0),
                ),
            )
            pf_ptrs = (
                payload + request_base + tok.to(gl.int64) * payload_width + line_off
            )
            gl.inline_asm(_prefetch_l1_asm, ("l",), [pf_ptrs], (), is_pure=False)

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
                _gdn_stage_async(
                    ring.index(jn % STAGES),
                    read_base
                    + (first_hv + jn // NV) * (V * K)
                    + (jn % NV) * (BV * K)
                    + tile_offsets,
                    mask=state_mask,
                    IS_PPU=IS_PPU,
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


def _ring_replay_supported(
    payload: torch.Tensor,
    draft_token_num: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    state_dtype: torch.dtype,
) -> bool:
    """Shapes the pipelined replay covers; pool-row alignment is the caller's.

    Its cp.async copies move payload value rows and state tiles byte for byte
    into BF16 shared memory, so the payload must be BF16 like the state.
    """
    platform = current_platform()
    # A PPU copy group needs a second value tile to pipeline. With just one,
    # the PPU backend lowers the BF16 async copy to an unsupported 2-byte access.
    if platform.is_ppu and num_k_heads == num_v_heads and head_v_dim == 64:
        return False
    return (
        (platform.is_nvidia or platform.is_ppu)
        and payload.dtype == torch.bfloat16
        and state_dtype == torch.bfloat16
        and head_k_dim == 128
        and head_v_dim % 64 == 0
        and num_v_heads % num_k_heads == 0
        and draft_token_num <= 8
        and payload.data_ptr() % 16 == 0
        and (payload.shape[-1] * payload.element_size()) % 16 == 0
        and (payload.stride(0) * payload.element_size()) % 16 == 0
    )


@register_kernel(
    "attention",
    "gdn_replay_commit",
    name="triton_gdn_replay_commit",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd", "thead"})),
    signatures=format_signatures(
        ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16}
    ),
    priority=Priority.PORTABLE,
    traits={
        "flat_state": frozenset({True}),
        "decay_lower_bound": frozenset({False, True}),
    },
)
def triton_gdn_replay_commit(
    payload: torch.Tensor,
    parameters: torch.Tensor,
    *,
    state_addresses: torch.Tensor,
    state_row_strides: torch.Tensor,
    read_indices: torch.Tensor,
    write_indices: torch.Tensor,
    accepted_length: torch.Tensor,
    request_mask: torch.Tensor | None,
    request_workspace: torch.Tensor | None,
    selected_requests: torch.Tensor | None,
    draft_token_num: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    state_dtype: torch.dtype,
    rows_aligned: bool,
    num_householder: int,
    decay_lower_bound: float | None,
) -> None:
    """Replay all GDN layers and write their final accepted states.

    This portable Triton implementation is shared by every registered GPU
    vendor.

    Args:
        payload: Packed K/V/a/b storage shaped ``[L, rows, width]``.
        parameters: Layer-major A_log/dt_bias table shaped ``[L, 2, HV]``.
        state_addresses: Recurrent-state pool base addresses shaped ``[L]``.
        state_row_strides: Pool row strides in elements, shaped ``[L]``.
        read_indices: Committed-state pages shaped ``[L, B]``.
        write_indices: Accepted-state destination pages shaped ``[L, B]``.
        accepted_length: Number of verified tokens to replay per request,
            shaped ``[B]`` and bounded by ``T``.
        request_mask: Device bool [B] selection, or None for every request.
        request_workspace: Optional device int32 [B+1] compaction scratch.
        selected_requests: Optional precompacted row indices, followed by
            the count at offset B, for a replay without a request mask.
        draft_token_num: Verify-window length ``T``.
        num_k_heads: Key-head count ``H``.
        num_v_heads: Value/state-head count ``HV``.
        head_k_dim: Key/state dimension ``K``.
        head_v_dim: Value/state dimension ``V``.
        state_dtype: Common recurrent-state element dtype.
        rows_aligned: Whether every pool base address and row stride is a
            multiple of 16 bytes (known from the host-side pool tables);
            ``True`` enables the pipelined kernel where its shapes and dtypes
            apply.

    Returns:
        ``None``. Every layer's accepted state is written through its pool
        address in one commit launch (plus mask compaction when selected).
    """
    enable_pdl = pdl_enabled()
    if request_mask is not None:
        selected_requests = request_workspace
        if selected_requests is None:
            selected_requests = torch.empty(
                accepted_length.numel() + 1, device=payload.device, dtype=torch.int32
            )
        _gdn_selected_requests[(1,)](
            request_mask,
            selected_requests,
            accepted_length.numel(),
            BLOCK=128,
            num_warps=4,
        )
    if (
        num_householder == 1
        and decay_lower_bound is None
        and rows_aligned
        and _ring_replay_supported(
            payload,
            draft_token_num,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            state_dtype,
        )
    ):
        is_ppu = current_platform().is_ppu
        group_tiles = (num_v_heads // num_k_heads) * (head_v_dim // 64)
        _gdn_replay_commit_ring_kernel[
            (
                (
                    accepted_length.numel() * num_k_heads
                    if selected_requests is None
                    else min(
                        1024, accepted_length.numel() * num_k_heads * payload.shape[0]
                    )
                ),
                payload.shape[0] if selected_requests is None else 1,
            )
        ](
            payload,
            parameters,
            state_addresses,
            state_row_strides,
            read_indices,
            write_indices,
            accepted_length,
            selected_requests,
            accepted_length.numel(),
            draft_token_num,
            payload.stride(0),
            payload.shape[0],
            H=num_k_heads,
            HV=num_v_heads,
            K=head_k_dim,
            V=head_v_dim,
            BK=head_k_dim,
            BV=64,
            ENABLE_PDL=enable_pdl,
            WARP_SIZE=32,
            THREADS_V=4,
            # Match the per-tile recurrence reduction order on each platform.
            SPT_K=4 if is_ppu else 8,
            TOKENS_PER_CHUNK=8,
            STAGES=2,
            TILES_ALLOC=triton.next_power_of_2(group_tiles),
            num_warps=4,
            IS_PPU=is_ppu,
            **({} if is_ppu else {"maxnreg": 128, "sched4reg": True}),
            **({"launch_pdl": True} if enable_pdl else {}),
        )
        return
    wide_state = (
        current_platform().is_nvidia
        and state_dtype != torch.float32
        and head_k_dim == 128
    )
    num_layers = payload.shape[0]
    batch_size = accepted_length.numel()
    state_dtype_codes = {
        torch.bfloat16: 0,
        torch.float16: 1,
        torch.float32: 2,
    }
    if state_dtype not in state_dtype_codes:
        raise ValueError(f"unsupported GDN replay state dtype: {state_dtype}")

    BK = triton.next_power_of_2(head_k_dim)
    BV = min(triton.next_power_of_2(head_v_dim), 64)
    NK, NV = triton.cdiv(head_k_dim, BK), triton.cdiv(head_v_dim, BV)
    if NK != 1:
        raise ValueError("GDN replay does not support head dimensions above one tile")
    _gdn_replay_commit_kernel[
        (
            (
                batch_size * num_v_heads * NV
                if selected_requests is None
                else min(1024, batch_size * num_v_heads * NV * num_layers)
            ),
            num_layers if selected_requests is None else 1,
        )
    ](
        payload=payload,
        parameters=parameters,
        state_addresses=state_addresses,
        state_row_strides=state_row_strides,
        read_indices=read_indices,
        write_indices=write_indices,
        accepted_length=accepted_length,
        selected_requests=selected_requests,
        decay_lower_bound=(
            0.0 if decay_lower_bound is None else float(decay_lower_bound)
        ),
        B=batch_size,
        T=draft_token_num,
        PAYLOAD_LAYER_STRIDE=payload.stride(0),
        L=num_layers,
        H=num_k_heads,
        HV=num_v_heads,
        K=head_k_dim,
        V=head_v_dim,
        BK=BK,
        BV=BV,
        STATE_DTYPE_CODE=state_dtype_codes[state_dtype],
        num_warps=4,
        num_stages=3,
        ENABLE_PDL=enable_pdl,
        TOKENS_PER_CHUNK=8 if num_householder == 1 else 4,
        NUM_HOUSEHOLDER=num_householder,
        N_POW2=triton.next_power_of_2(num_householder),
        HAS_DECAY_LOWER_BOUND=decay_lower_bound is not None,
        WARP_SIZE=triton.runtime.driver.active.get_current_target().warp_size,
        THREADS_V=4,
        SPT_K=(
            (4 if current_platform().is_nvidia and head_k_dim == 128 else 2)
            if state_dtype == torch.float32
            else (8 if wide_state else 4)
        ),
        **({"launch_pdl": True} if enable_pdl else {}),
        **({"maxnreg": 128, "sched4reg": True} if wide_state else {}),
    )


@register_kernel(
    "attention",
    "gdn_pending_metadata",
    name="triton_gdn_pending_metadata",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd", "thead"})),
    signatures=format_signatures(
        ("q", "k", "v"), "dense", {torch.bfloat16, torch.float16}
    ),
    priority=Priority.PORTABLE,
)
def triton_gdn_pending_metadata(
    *,
    operation,
    buffers,
    input_slots,
    input_frontier,
    input_stopped,
    input_accepted,
    input_reads,
    input_writes,
    batch,
    requested,
    verify_width,
):
    """Refresh/complete GDN ownership using stable buffers; no state data is read."""
    from tokenspeed_kernel.ops.attention.gdn._triton.pending import pending_metadata

    capacity = buffers["slots"].numel()
    layers = buffers["pages"].shape[1]
    slot_count = buffers["records"].shape[0]
    operations = {
        "begin": 0,
        "snapshot": 1,
        "dropouts": 2,
        "retire": 3,
        "accept_facts": 4,
        "accept": 5,
        "materialize": 6,
        "select_slots": 7,
        "discard_slots": 8,
    }
    op = operations[operation]
    size = slot_count if op == 0 else 2 * capacity if op in (2, 3, 6) else capacity
    if op == 7:
        grid = (2,)
    elif op == 8:
        grid = (triton.cdiv(requested, 128),)
    else:
        grid = (size if op in (1, 5) else triton.cdiv(size, 128),)
    pending_metadata[grid](
        buffers["records"],
        buffers["row_slots"],
        buffers["generations"],
        buffers["steps"],
        buffers["pages"],
        buffers["valid"],
        buffers["bank"],
        buffers["rows"],
        buffers["slots"],
        buffers["immediate"],
        buffers["current_steps"],
        buffers["current_stopped"],
        buffers["current_frontier"],
        buffers["consumed"],
        buffers["flush"],
        buffers["group_indices"],
        buffers["request_workspaces"],
        input_slots,
        input_frontier,
        input_stopped,
        input_accepted,
        input_reads,
        input_writes,
        capacity,
        batch,
        slot_count,
        requested,
        verify_width,
        L=layers,
        LB=triton.next_power_of_2(layers),
        OP=op,
        BLOCK=128,
        num_warps=4,
    )
