# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""FlashInfer gated delta net (GDN) prefill + decode/MTP kernels.

Prefill: fast-path for GDN chunked prefill on Hopper/Blackwell + CUDA 13
+ bf16 + head_dim==128. The caller gates on ``is_supported`` and must fail fast
when the fast-path is unavailable; this module has no Triton fallback for it.

Decode / MTP: single-token decode (``gdn_decode_step``) and multi-token
speculative-verify decode (``gdn_decode_mtp``) on Hopper+ (SM90+).

State layout convention (all three kernels): the recurrent state is K-last
(``[N, H, V, K]``, v-major), matching flashinfer's native GDN decode/MTP
layout -- this is also the layout the runtime's SSM state pool allocates, so
no transpose is needed at any of these kernels' boundaries. This differs from
the Triton FLA convention (``[N, H, K, V]``); the Triton ``gdn_chunk_prefill``
wrapper is the one that adapts (transposes) to/from FLA internally.

Other prefill conventions (verified equal to bf16 on B200):
- q, k must be L2-normalized by the caller (the sm100 kernel ignores its own
  use_qk_l2norm flag).
- g is the FLA log-space forget gate; the sm100 kernel takes log internally, so
  we pass alpha = exp(g).
- beta is cast to float32 (flashinfer passes it through without casting).
- scale defaults to head_dim**-0.5 (FLA default).
"""

from __future__ import annotations

import functools
import logging

import torch
from tokenspeed_kernel.ops.attention.gdn import (
    GdnCheckpointLayout,
    GdnChunkPrefillResult,
    GdnPrefillStatePages,
    GdnStateCheckpoints,
)
from tokenspeed_kernel.ops.attention.gdn._triton.l2norm import l2norm_fwd
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, error_fn, register_kernel
from tokenspeed_kernel.signature import format_signatures

logger = logging.getLogger(__name__)

platform = current_platform()
SUPPORTED_HEAD_DIM = 128

_chunk_gated_delta_rule = error_fn
_gated_delta_rule_decode_pretranspose = error_fn
_gated_delta_rule_mtp = error_fn
_gated_delta_rule_bf16_mtp = None

if platform.is_hopper_plus:
    from tokenspeed_kernel.ops.attention.gdn._flashinfer import (
        adapter as _flashinfer_gdn,
    )

    _chunk_gated_delta_rule = _flashinfer_gdn.chunk_gated_delta_rule
    _gated_delta_rule_decode_pretranspose = (
        _flashinfer_gdn.gated_delta_rule_decode_pretranspose
    )
    _gated_delta_rule_mtp = _flashinfer_gdn.gated_delta_rule_mtp
    _gated_delta_rule_bf16_mtp = _flashinfer_gdn.gated_delta_rule_bf16_mtp


@functools.cache
def _warn_rubin_unavailable(operation: str) -> None:
    """Log once why SM107 runs the portable GDN kernels instead of FlashInfer's Rubin ones."""
    from tokenspeed_kernel.thirdparty.flashinfer import gdn_compat

    logger.warning(
        f"FlashInfer Rubin GDN {operation} is unavailable, the portable kernels "
        f"run: {gdn_compat.compatibility_error(operation)}"
    )


def is_available() -> bool:
    """Whether the flashinfer GDN chunk-prefill kernel can run on this platform."""
    cuda_major = int(torch.version.cuda.split(".")[0]) if torch.version.cuda else 0
    # Older FlashInfer wheels lack the separate Rubin implementation.
    supported_arch = platform.is_hopper or platform.is_blackwell
    if platform.arch_version == ArchVersion(10, 7):
        supported_arch = _flashinfer_gdn.is_rubin_prefill_available()
        if not supported_arch:
            _warn_rubin_unavailable("prefill")
    return supported_arch and cuda_major >= 13


def is_supported(
    head_dim: int, dtype: torch.dtype, num_q_heads: int, num_v_heads: int
) -> bool:
    # bf16 is the verified path; fp16 is rejected (caller fails fast).
    # flashinfer reads g/beta/state with max(num_q, num_v) heads; the runtime
    # supplies them with num_v heads, so num_v < num_q (e.g. Hk=32, Hv=16) reads
    # out of bounds. Only num_v >= num_q is safe (GVA or equal heads).
    return (
        is_available()
        and head_dim == SUPPORTED_HEAD_DIM
        and dtype == torch.bfloat16
        and num_v_heads >= num_q_heads
    )


def is_decode_available() -> bool:
    """Whether the SM90+ GDN decode/MTP kernels can run on this platform."""
    return platform.is_hopper_plus


def _use_indexed_checkpoints(
    initial_state: torch.Tensor | GdnPrefillStatePages,
    cu_seqlens: torch.Tensor,
    *,
    value_bytes: int,
    output_final_state: bool,
) -> bool:
    if platform.arch_version != ArchVersion(10, 7):
        return False
    if not output_final_state or not isinstance(initial_state, torch.Tensor):
        return False

    # Include graph padding. Bound the state copy to one eighth of the
    # traffic to read V and write the output.
    return (
        initial_state.dtype == torch.float32
        and initial_state.shape[0] == cu_seqlens.shape[0] - 1
        and 8 * initial_state.nbytes <= value_bytes
    )


CHUNK_SIZE = 64


def warmup_prefill_checkpoints(
    device: str | torch.device, num_q_heads: int, num_v_heads: int, *, max_tokens: int
) -> None:
    """Warm the reachable FP32 checkpoint cursors with one scratch chunk each."""
    if platform.arch_version != ArchVersion(10, 7):
        return

    # FlashInfer specializes on the index tensors and boundary dtypes,
    # but neither the token count nor the checkpoint interval.
    dim = SUPPORTED_HEAD_DIM
    q = torch.zeros(CHUNK_SIZE, num_q_heads, dim, dtype=torch.bfloat16, device=device)
    v = q.new_zeros(CHUNK_SIZE, num_v_heads, dim)
    gate = torch.zeros(CHUNK_SIZE, num_v_heads, dtype=torch.float32, device=device)
    state = gate.new_zeros(1, num_v_heads, dim, dim)
    starts = torch.arange(2, device=device, dtype=torch.int32)
    bounds = starts * CHUNK_SIZE
    checkpoints = GdnStateCheckpoints(CHUNK_SIZE, torch.empty_like(state), starts)
    # An indexed scratch page selects the same kernel as identity indices
    # on a long scan, without allocating a long prompt at startup.
    inputs: list[torch.Tensor | GdnPrefillStatePages] = [state]
    if _use_indexed_checkpoints(
        state,
        bounds,
        value_bytes=max_tokens * v[0].nbytes,
        output_final_state=True,
    ):
        page = starts[:1]
        inputs.append(GdnPrefillStatePages(state, page, page))
    for initial in inputs:
        flashinfer_gdn_chunk_prefill(
            q,
            q,
            v,
            gate,
            gate,
            scale=None,
            initial_state=initial,
            cu_seqlens=bounds,
            num_householder=1,
            decay_lower_bound=None,
            qk_l2norm=False,
            output_final_state=True,
            output_h=False,
            state_checkpoints=checkpoints,
        )


flashinfer_gdn_chunk_prefill = error_fn

if is_available():

    @register_kernel(
        "attention",
        "gdn_chunk_prefill",
        name="flashinfer_gdn_chunk_prefill",
        solution="flashinfer",
        features=(
            frozenset({"state_pages"})
            if _flashinfer_gdn.prefill_supports_state_pages()
            else frozenset()
        ),
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 0),
            max_arch_version=ArchVersion(10, 7),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({SUPPORTED_HEAD_DIM}),
            "value_head_dim": frozenset({SUPPORTED_HEAD_DIM}),
            "num_v_gte_num_q": frozenset({True}),
            "output_h": frozenset({False, True}),
            "qk_l2norm": frozenset({False, True}),
            "state_checkpoints": frozenset({False, True}),
            "state_dtype": frozenset({torch.bfloat16, torch.float32}),
            "num_householder": frozenset({1}),
            "decay_lower_bound": frozenset({False, True}),
        },
    )
    def flashinfer_gdn_chunk_prefill(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        scale: float | None,
        initial_state: torch.Tensor | GdnPrefillStatePages,
        cu_seqlens: torch.Tensor,
        num_householder: int,
        decay_lower_bound: float | None,
        qk_l2norm: bool = False,
        output_final_state: bool = True,
        output_h: bool = False,
        state_checkpoints: GdnStateCheckpoints | None = None,
    ):
        """Run one chunked GDN prefill on Hopper, Blackwell or Rubin.

        q, k, v are [B, T, H, D] (B==1) or [T, H, D]; q/k already L2-normalized.
        g, beta are [B, T, H] or [T, H]; g in log space. initial_state contains
        K-last [N, H, V, K] states, optionally indexed by read and write pages.

        Default returns ``(out, final_state)``: out [B, T, Hv, D] in q.dtype,
        final_state [N, H, V, K] (K-last), or the updated indexed state pool.

        When ``output_h=True`` returns
        ``(out, final_state, fi_checkpoints, checkpoint_cu_starts)`` where:
        - ``fi_checkpoints``: raw flashinfer checkpoint buffer, K-last
          ``[total_fi_ckpts, H, V, K]`` (float32). Checkpoint ``k`` within a
          sequence is the state *after* processing chunk ``k`` (= FLA ``h[k+1]``).
          Per-sequence count is ``L_i // CHUNK_SIZE``.
        - ``checkpoint_cu_starts``: int64 tensor of length ``N+1`` giving the
          cumulative start offset of each sequence's checkpoints in
          ``fi_checkpoints``.

        The caller indexes directly with flashinfer-native offsets rather than
        rebuilding the FLA h tensor.

        ``state_checkpoints`` supplies a caller-owned buffer in the scan's
        state dtype and its cumulative counts, at any interval that is a
        multiple of 64.
        """
        if num_householder != 1:
            raise ValueError(
                "FlashInfer GDN chunk prefill supports only num_householder=1, "
                f"got {num_householder}"
            )
        batched = q.dim() == 4
        q3 = q.squeeze(0) if batched else q
        k3 = k.squeeze(0) if batched else k
        v3 = v.squeeze(0) if batched else v
        if k3.ndim == 4:
            k3 = k3.squeeze(2)
        if v3.ndim == 4:
            v3 = v3.squeeze(2)
        g2 = g.squeeze(0) if g.dim() == 3 else g
        if decay_lower_bound is not None:
            g2 = g2.clamp_min(decay_lower_bound)
        beta2 = beta.squeeze(0) if beta.dim() >= 3 else beta
        if beta2.ndim == 3:
            beta2 = beta2.squeeze(2)

        if qk_l2norm:
            q3 = l2norm_fwd(q3)
            k3 = l2norm_fwd(k3)

        head_dim = q3.shape[-1]
        if scale is None:
            scale = head_dim**-0.5

        state_page_args = {}
        if isinstance(initial_state, GdnPrefillStatePages):
            fi_initial_state = initial_state.pool
            state_page_args = {
                "state_indices": initial_state.read_indices,
                "output_state": initial_state.pool,
                "output_state_indices": initial_state.write_indices,
            }
        else:
            fi_initial_state = initial_state.float().contiguous()

        checkpoint_every_n_tokens = CHUNK_SIZE if output_h else 0
        checkpoint_states = None
        checkpoint_cu_starts = None
        if state_checkpoints is not None:
            if output_h:
                raise ValueError("output_h and state_checkpoints are exclusive")
            if (
                state_checkpoints.every_n_tokens <= 0
                or state_checkpoints.every_n_tokens % CHUNK_SIZE
            ):
                raise ValueError(
                    "state checkpoint interval must be a positive multiple of "
                    f"{CHUNK_SIZE}, got {state_checkpoints.every_n_tokens}"
                )
            if state_checkpoints.states.dtype != fi_initial_state.dtype:
                raise ValueError(
                    f"state checkpoints must use the scan state dtype {fi_initial_state.dtype}"
                )
            checkpoint_every_n_tokens = state_checkpoints.every_n_tokens
            checkpoint_states = state_checkpoints.states
            checkpoint_cu_starts = state_checkpoints.cu_starts
            if _use_indexed_checkpoints(
                initial_state,
                cu_seqlens,
                value_bytes=v3.nbytes,
                output_final_state=output_final_state,
            ):
                # Explicit write indices select FlashInfer's checkpoint cursor.
                # Indexed writes skip empty rows, so seed them with their input.
                rows = torch.arange(
                    fi_initial_state.shape[0], dtype=torch.int32, device=q.device
                )
                state_page_args = {
                    "state_indices": rows,
                    "output_state": fi_initial_state.clone(),
                    "output_state_indices": rows,
                }
        if output_h:
            per_seq_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int64)
            # flashinfer-native checkpoint count: only full chunks emit a checkpoint.
            per_seq_h_ckpts = per_seq_lens // CHUNK_SIZE
            total_h_ckpts = int(per_seq_h_ckpts.sum().item())
            H_state = fi_initial_state.shape[1]
            V_state = fi_initial_state.shape[-2]
            K_state = fi_initial_state.shape[-1]
            checkpoint_states = torch.empty(
                total_h_ckpts,
                H_state,
                V_state,
                K_state,
                device=fi_initial_state.device,
                dtype=torch.float32,
            )
            checkpoint_cu_starts = torch.zeros(
                per_seq_h_ckpts.numel() + 1,
                device=fi_initial_state.device,
                dtype=torch.int64,
            )
            checkpoint_cu_starts[1:] = torch.cumsum(per_seq_h_ckpts, dim=0)

        out, final_state = _chunk_gated_delta_rule(
            q3.contiguous(),
            k3.contiguous(),
            v3.contiguous(),
            g=torch.exp(g2).float().contiguous(),
            beta=beta2.float().contiguous(),
            scale=scale,
            initial_state=fi_initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            state_checkpoints=checkpoint_states,
            checkpoint_cu_starts=checkpoint_cu_starts,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            # WORKAROUND: FlashInfer 0.6.18's CP cache uses the stale
            # cute.compile[...] syntax, which CUTLASS DSL 4.7.1 no longer
            # supports. Remove this when custom_compile_cache is fixed
            # upstream. Disabling CP can slow long-context GDN prefill but
            # does not change correctness.
            use_cp=False,
            # Keep the CuTe implementation wrapped by our PDL adapter; 0.7.0's
            # default auto backend may otherwise bypass it through Cake GDN.
            backend="flashinfer",
            enable_pdl=pdl_enabled(),
            **state_page_args,
        )

        out = out.to(q.dtype)
        if batched:
            out = out.unsqueeze(0)
        # final_state is already K-last [N, H, V, K]; no transpose needed.

        if not output_h:
            return GdnChunkPrefillResult(out=out, final_state=final_state)

        # Return raw flashinfer checkpoints, K-last [total_fi, H, V, K]. The
        # caller indexes directly using flashinfer-native offsets.
        return GdnChunkPrefillResult(
            out=out,
            final_state=final_state,
            h=checkpoint_states,
            h_cu_starts=checkpoint_cu_starts,
            h_layout=GdnCheckpointLayout.FLASHINFER,
        )


# ===-----------------------------------------------------------------------===#
# GDN decode / MTP (K-last, SM90+)
# ===-----------------------------------------------------------------------===#

flashinfer_gdn_decode_step = error_fn
flashinfer_gdn_decode_mtp = error_fn

if is_decode_available():

    @register_kernel(
        "attention",
        "gdn_decode_step",
        name="flashinfer_gdn_decode_step",
        solution="flashinfer",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 0),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=format_signatures(
            ("q", "k", "v"), "dense", {torch.bfloat16, torch.float16}
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({SUPPORTED_HEAD_DIM}),
            # Automatic selection must preserve the arena's null state. The
            # legacy BF16 implementation redirects negative indices to row 0.
            "state_dtype": frozenset({torch.float32}),
            "padding_safe": frozenset({False}),
            "strided_qkv": frozenset({False}),
            "strided_state": frozenset({False, True}),
            "num_householder": frozenset({1}),
            "decay_lower_bound": frozenset({False}),
        },
    )
    def flashinfer_gdn_decode_step(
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
        """Run one single-token (T=1) GDN decode step, K-last pool+indices.

        q, k are [B, 1, H, K]; v is [B, 1, HV, V]; a, b are [B, 1, HV].
        initial_state is the K-last [pool_size, HV, V, K] SSM state pool (same
        layout as gdn_chunk_prefill/gdn_decode_mtp -- no transpose needed at
        this boundary); initial_state_indices ([B]) selects each batch entry's
        read row. ``-1`` marks CUDA-graph padding rows and is handled
        internally by flashinfer (skipped on the float32 path, redirected to a
        sacrificial pool row 0 on the bf16 fast path) -- no caller-side clamp
        needed. Page-strided pools use the upstream 4D pool-indexing path.
        The post-step state is written to output_state_indices
        (defaults to initial_state_indices when None; pass distinct output-page
        ids when the grouped cache writes the next state to another page).

        Returns the [B, 1, HV, V] decode output (q.dtype).
        """
        if num_householder != 1 or decay_lower_bound is not None:
            raise ValueError(
                "FlashInfer GDN decode supports only num_householder=1 and "
                f"decay_lower_bound=None, got {num_householder=}, {decay_lower_bound=}"
            )
        if k.ndim == 5:
            k = k.squeeze(3)
        if v.ndim == 5:
            v = v.squeeze(3)
        if b.ndim == 4:
            b = b.squeeze(3)
        # Normalize decay inputs for FlashInfer's FP32 CuteDSL/DLPack boundary.
        A_log = A_log.detach().float()
        dt_bias = dt_bias.detach().float()
        out, _ = _gated_delta_rule_decode_pretranspose(
            enable_pdl=pdl_enabled(),
            backend="flashinfer",
            q=q,
            k=k,
            v=v,
            state=None,
            A_log=A_log,
            a=a.to(q.dtype),
            dt_bias=dt_bias,
            b=b.to(q.dtype),
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            output_state_indices=output_state_indices,
        )
        return out

    @register_kernel(
        "attention",
        "gdn_decode_mtp",
        name="flashinfer_gdn_decode_mtp",
        solution="flashinfer",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 0),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=format_signatures(
            ("q", "k", "v"), "dense", {torch.bfloat16, torch.float16}
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({SUPPORTED_HEAD_DIM}),
            "padding_safe": frozenset({False}),
            "value_head_dim": frozenset({SUPPORTED_HEAD_DIM}),
            "tree": frozenset({False}),
            "state_dtype": frozenset({torch.float32}),
            "separate_output_state": frozenset({False}),
            "strided_qkv": frozenset({False}),
            "strided_state": frozenset({False, True}),
            "num_householder": frozenset({1}),
            "decay_lower_bound": frozenset({False}),
        },
    )
    def flashinfer_gdn_decode_mtp(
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
        """Run one multi-token (T>1) GDN MTP verify step, K-last pool+indices.

        q, k are [B, T, H, K]; v is [B, T, HV, V]; a, b are [B, T, HV].
        initial_state is the K-last [pool_size, HV, V, K] SSM state pool (same
        layout as gdn_chunk_prefill/gdn_decode_step); initial_state_indices
        ([B]) selects each batch entry's read row. When
        ``output_state_indices`` is None and ``disable_state_update=False``,
        the final state is written back to that same row.

        Padding behavior depends on the state dtype. The standalone FP32 MTP
        kernel skips a batch row when ``initial_state_indices`` is negative;
        its output is undefined and its per-token state indices may remain
        negative for that skipped row, matching the portable Triton contract.
        The BF16 fast path redirects negative read indices to row 0 and does
        not mask negative per-token scatter indices, so callers must provide
        non-negative destinations (typically by clamping padding to a reserved
        sacrificial row 0).

        intermediate_states_buffer: Optional batch-scoped ``[B, T, HV, V, K]``
        (K-last, same dtype as ``initial_state``) buffer that receives every
        step's post-update state at ``buffer[i_n, step]``.

        output_state_indices: Optional int32 ``[B, T]`` table. Each step's
        post-update state is scattered directly to the corresponding pool row.
        FlashInfer names this argument ``ssm_state_indices``. It is mutually
        exclusive with ``intermediate_states_buffer`` and requires
        ``disable_state_update=False``.

        The registered geometry is K == V == 128 for both state dtypes.
        BF16 state uses the BF16 MTP kernel; FP32 state uses the standalone
        entry point. Direct BF16 calls outside this geometry are rejected.

        Returns the [B, T, HV, V] decode output (q.dtype).
        """
        if num_householder != 1 or decay_lower_bound is not None:
            raise ValueError(
                "FlashInfer GDN MTP supports only num_householder=1 and "
                f"decay_lower_bound=None, got {num_householder=}, {decay_lower_bound=}"
            )
        if k.ndim == 5:
            k = k.squeeze(3)
        if v.ndim == 5:
            v = v.squeeze(3)
        if b.ndim == 4:
            b = b.squeeze(3)
        if tree_ancestors is not None or replay_payload is not None:
            raise NotImplementedError(
                "FlashInfer GDN MTP kernels do not support trees or replay payloads"
            )
        if output_state is not None:
            raise NotImplementedError(
                "FlashInfer GDN MTP kernels write states into initial_state only"
            )
        K_dim = q.shape[-1]
        V_dim = v.shape[-1]
        use_bf16_state = initial_state.dtype == torch.bfloat16
        if use_bf16_state and (
            K_dim != SUPPORTED_HEAD_DIM or V_dim != SUPPORTED_HEAD_DIM
        ):
            raise NotImplementedError("FlashInfer BF16 GDN MTP requires K=V=128")
        # Normalize decay inputs for FlashInfer's FP32 CuteDSL/DLPack boundary.
        A_log = A_log.detach().float()
        dt_bias = dt_bias.detach().float()
        if use_bf16_state:
            out = _gated_delta_rule_bf16_mtp(
                enable_pdl=pdl_enabled(),
                A_log=A_log,
                a=a.to(q.dtype),
                dt_bias=dt_bias,
                q=q,
                k=k,
                v=v,
                b=b.to(q.dtype),
                initial_state_source=initial_state,
                initial_state_indices=initial_state_indices,
                intermediate_states_buffer=intermediate_states_buffer,
                ssm_state_indices=output_state_indices,
                disable_state_update=disable_state_update,
                use_qk_l2norm_in_kernel=use_qk_l2norm,
                scale=scale,
            )
            return out
        # The kernel overwrites every live output. Its disabled intermediate
        # cache needs only a typed pointer, so bypass the public wrapper's two
        # zero fills through the third-party adapter.
        out = torch.empty(
            (*q.shape[:2], v.shape[2], V_dim),
            dtype=torch.bfloat16,
            device=q.device,
        )
        _gated_delta_rule_mtp(
            enable_pdl=pdl_enabled(),
            q=q,
            k=k,
            v=v,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            output=out,
            A_log=A_log,
            a=a.to(q.dtype),
            dt_bias=dt_bias,
            b=b.to(q.dtype),
            scale=scale,
            intermediate_states_buffer=intermediate_states_buffer,
            ssm_state_indices=output_state_indices,
            disable_state_update=disable_state_update,
            use_qk_l2norm=use_qk_l2norm,
        )
        return out.to(q.dtype)


_rubin = None
if current_platform().arch_version == ArchVersion(10, 7):
    from tokenspeed_kernel.thirdparty.flashinfer import gdn_rubin as _rubin


def is_rubin_decode_available() -> bool:
    """Whether PR6604 is installed on an SM107 GPU."""
    if _rubin is not None and not _rubin.is_available():
        _warn_rubin_unavailable("decode")
        return False
    return _rubin is not None


flashinfer_rubin_gdn_decode_step = error_fn

if is_rubin_decode_available():

    @register_kernel(
        "attention",
        "gdn_decode_step",
        name="flashinfer_rubin_gdn_decode_step",
        solution="flashinfer_rubin",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 7),
            max_arch_version=ArchVersion(10, 7),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({128}),
            "value_head_dim": frozenset({128}),
            "state_dtype": frozenset({torch.bfloat16}),
            "strided_qkv": frozenset({False, True}),
            "strided_state": frozenset({False, True}),
            "num_householder": frozenset({1}),
            "decay_lower_bound": frozenset({False}),
        },
    )
    def flashinfer_rubin_gdn_decode_step(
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
        output_state_indices: torch.Tensor | None,
        use_qk_l2norm: bool,
    ) -> torch.Tensor:
        """Update a K-last BF16 state pool and return ``[B, 1, HV, 128]``.

        Q/K are ``[B, 1, H, 128]``; V is ``[B, 1, HV, 128]``. Gates a/b are
        ``[B, 1, HV]`` and A_log/dt_bias are ``[HV]``. Strided projection rows
        and page-strided pools are supported. Negative read or write indices
        skip the row entirely, preserving the cache arena's null page.
        ``output_state_indices=None`` writes to the read rows. ``scale=None``
        means ``128**-0.5``; ``use_qk_l2norm`` selects normalization in kernel.
        """
        if num_householder != 1 or decay_lower_bound is not None:
            raise ValueError(
                "FlashInfer Rubin GDN supports only num_householder=1 and "
                f"decay_lower_bound=None, got {num_householder=}, {decay_lower_bound=}"
            )
        if k.ndim == 5:
            k = k.squeeze(3)
        if v.ndim == 5:
            v = v.squeeze(3)
        if b.ndim == 4:
            b = b.squeeze(3)
        if q.shape[1] != 1 or q.shape[-1] != 128 or v.shape[-1] != 128:
            raise ValueError("FlashInfer Rubin GDN requires T=1 and K=V=128")
        if initial_state.dtype != torch.bfloat16 or q.dtype != torch.bfloat16:
            raise ValueError("FlashInfer Rubin GDN requires BF16 inputs and state")
        if v.shape[2] < q.shape[2] or v.shape[2] % q.shape[2]:
            raise ValueError("FlashInfer Rubin GDN requires HV to be a multiple of H")
        A_log, dt_bias = A_log.detach().float(), dt_bias.detach().float()
        # Upstream's DLPack boundary requires 32-byte base alignment, including
        # scalar gates. TP shards with 12 value heads can start a/b at +24 bytes.
        # Keep aligned strided views; contiguous() alone cannot fix an unaligned
        # view that PyTorch already considers contiguous (notably B=1).
        q, k, v, a, b, A_log, dt_bias = (
            (
                tensor
                if tensor.data_ptr() % 32 == 0
                else tensor.clone(memory_format=torch.contiguous_format)
            )
            for tensor in (q, k, v, a, b, A_log, dt_bias)
        )
        return _rubin.gated_delta_rule_t1_rubin(
            enable_pdl=pdl_enabled(),
            q=q,
            k=k,
            v=v,
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            initial_state_source=initial_state,
            initial_state_indices=initial_state_indices,
            output_state_indices=output_state_indices,
            use_qk_l2norm_in_kernel=use_qk_l2norm,
            scale=scale,
        )
