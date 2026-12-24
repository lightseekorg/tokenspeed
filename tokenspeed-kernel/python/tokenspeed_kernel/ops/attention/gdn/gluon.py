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

"""Registration shims for the AMD Gluon GDN decode, verify and prefill kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.attention.kda import KdaOutputNorm

if current_platform().is_amd:
    from tokenspeed_kernel.ops.attention.gdn import (
        GdnChunkPrefillResult,
        GdnRetainedReplay,
        GdnStateCheckpoints,
        _chain_rows_dense,
    )
    from tokenspeed_kernel.ops.attention.gdn._triton.index import (
        prepare_chunk_indices,
    )
    from tokenspeed_kernel.ops.tuning import is_warming_up
    from tokenspeed_kernel_amd.ops.gfx950.attention.gdn.decode_mtp import (
        GDN_DECODE_MTP_KEY_DIM,
        GDN_DECODE_MTP_MAX_TOKENS,
        GDN_DECODE_MTP_STATE_DTYPES,
        GDN_DECODE_MTP_VALUE_DIMS,
        launch_gluon_gdn_decode_mtp_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.gdn.decode_step import (
        GDN_DECODE_STEP_KEY_DIM,
        GDN_DECODE_STEP_STATE_DTYPES,
        GDN_DECODE_STEP_VALUE_DIMS,
        launch_gluon_gdn_decode_step_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.gdn.prefill import (
        GDN_CHUNK_PREFILL_CHUNK_SIZE,
        GDN_CHUNK_PREFILL_KEY_DIM,
        GDN_CHUNK_PREFILL_VALUE_DIM,
        launch_gluon_gdn_chunk_prefill_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.gdn.retained import (
        launch_gluon_gdn_decode_mtp_retained_gfx950,
    )

    _GFX950 = CapabilityRequirement(
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
        vendors=frozenset({"amd"}),
    )

    @register_kernel(
        "attention",
        "gdn_decode_step",
        name="gluon_gdn_decode_step_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=format_signatures(
            ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16}
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({GDN_DECODE_STEP_KEY_DIM}),
            "value_head_dim": GDN_DECODE_STEP_VALUE_DIMS,
            "state_dtype": GDN_DECODE_STEP_STATE_DTYPES,
            "padding_safe": frozenset({False, True}),
            "strided_qkv": frozenset({False, True}),
            "strided_state": frozenset({False, True}),
            "num_householder": frozenset({1}),
            "decay_lower_bound": frozenset({False}),
        },
    )
    def gluon_gdn_decode_step_gfx950(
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
        """gfx950 ``gdn_decode_step``: the state goes to ``output_state_indices``
        when given, else back to ``initial_state_indices``.

        One token needs no chunk algebra, so the step keeps its own per-token
        kernel rather than the verify's chunk form."""
        if num_householder != 1 or decay_lower_bound is not None:
            raise ValueError(
                "gfx950 Gluon GDN decode supports only num_householder=1 and "
                f"decay_lower_bound=None, got {num_householder=}, {decay_lower_bound=}"
            )
        if k.ndim == 5:
            k = k.squeeze(3)
        if v.ndim == 5:
            v = v.squeeze(3)
        if b.ndim == 4:
            b = b.squeeze(3)
        return launch_gluon_gdn_decode_step_gfx950(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            state=initial_state,
            read_indices=initial_state_indices,
            write_indices=(
                initial_state_indices
                if output_state_indices is None
                else output_state_indices
            ),
            scale=q.shape[-1] ** -0.5 if scale is None else scale,
            use_qk_l2norm=use_qk_l2norm,
        )

    @register_kernel(
        "attention",
        "gdn_decode_mtp",
        name="gluon_gdn_decode_mtp_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=format_signatures(
            ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16}
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({GDN_DECODE_MTP_KEY_DIM}),
            "value_head_dim": GDN_DECODE_MTP_VALUE_DIMS,
            "state_dtype": GDN_DECODE_MTP_STATE_DTYPES,
            "padding_safe": frozenset({False, True}),
            "tree": frozenset({False}),
            # The chunk (WY) form solves all tokens of a request at once.
            "verify_tokens": frozenset(range(1, GDN_DECODE_MTP_MAX_TOKENS + 1)),
            "output_norm": frozenset({False, True}),
            "separate_output_state": frozenset({False, True}),
            "strided_qkv": frozenset({False, True}),
            "strided_state": frozenset({False, True}),
            "num_householder": frozenset({1}),
            "decay_lower_bound": frozenset({False}),
        },
    )
    def gluon_gdn_decode_mtp_gfx950(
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
        output_norm: KdaOutputNorm | None = None,
    ) -> torch.Tensor:
        """gfx950 chain ``gdn_decode_mtp`` (draft trees run the Triton kernel).

        ``gdn_decode_mtp`` passes ``output_norm`` only when it is set; the
        kernel then applies the gated RMSNorm to each head's output.
        """
        if num_householder != 1 or decay_lower_bound is not None:
            raise ValueError(
                "gfx950 Gluon GDN verify supports only num_householder=1 and "
                f"decay_lower_bound=None, got {num_householder=}, {decay_lower_bound=}"
            )
        if k.ndim == 5:
            k = k.squeeze(3)
        if v.ndim == 5:
            v = v.squeeze(3)
        if b.ndim == 4:
            b = b.squeeze(3)
        if tree_ancestors is not None or replay_payload is not None:
            raise NotImplementedError("the gfx950 GDN verify kernel follows a chain")
        # Per-token rows (in output_state, default the pool itself) or the
        # dense intermediate buffer; the read row takes the final state only
        # when neither applies and the update is enabled.
        step_states = None
        if output_state_indices is not None:
            step_states = initial_state if output_state is None else output_state
        elif intermediate_states_buffer is not None:
            step_states = intermediate_states_buffer.view(-1, *initial_state.shape[1:])
        write_back = not disable_state_update and output_state_indices is None
        return launch_gluon_gdn_decode_mtp_gfx950(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            state=initial_state,
            read_indices=initial_state_indices,
            final_indices=initial_state_indices if write_back else None,
            step_states=step_states,
            step_indices=output_state_indices,
            scale=q.shape[-1] ** -0.5 if scale is None else scale,
            use_qk_l2norm=use_qk_l2norm,
            norm_gate=None if output_norm is None else output_norm.gate,
            norm_weight=None if output_norm is None else output_norm.weight,
            norm_eps=None if output_norm is None else output_norm.eps,
        )

    @register_kernel(
        "attention",
        "gdn_decode_mtp_retained",
        name="gluon_gdn_decode_mtp_retained_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=format_signatures(
            ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16}
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({128}),
            "state_dtype": GDN_DECODE_MTP_STATE_DTYPES,
            "verify_tokens": frozenset(range(1, 5)),
            "dense_chain_rows": frozenset({True}),
            "supported_gate_params": frozenset({True}),
        },
    )
    def gluon_gdn_decode_mtp_retained_gfx950(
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
        """Verify a short chain and append its candidates without writing the checkpoint."""
        # Explicit overrides bypass the registry's signature and trait checks.
        if (
            q.dtype not in (torch.float16, torch.bfloat16)
            or q.dtype != k.dtype
            or q.dtype != v.dtype
            or initial_state.dtype not in GDN_DECODE_MTP_STATE_DTYPES
        ):
            raise ValueError("unsupported input or state dtype for retained GDN")
        if (
            not 1 <= q.shape[1] <= 4
            or q.shape[-1] != 128
            or not _chain_rows_dense(q, k, v, a, b)
        ):
            raise ValueError(
                "retained GDN requires 1 to 4 tokens, K=128 and dense chain rows"
            )
        return launch_gluon_gdn_decode_mtp_retained_gfx950(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            records=pending_replay.records,
            slots=pending_replay.slots,
            previous_rows=pending_replay.previous_rows,
            previous_lengths=pending_replay.previous_lengths,
            scale=q.shape[-1] ** -0.5 if scale is None else scale,
            use_qk_l2norm=use_qk_l2norm,
            warm_variants=is_warming_up(),
        )

    @register_kernel(
        "attention",
        "gdn_chunk_prefill",
        name="gluon_gdn_chunk_prefill_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({GDN_CHUNK_PREFILL_KEY_DIM}),
            "value_head_dim": frozenset({GDN_CHUNK_PREFILL_VALUE_DIM}),
            "num_v_gte_num_q": frozenset({True}),
            "output_h": frozenset({False}),
            "qk_l2norm": frozenset({False, True}),
            "state_checkpoints": frozenset({False, True}),
            "num_householder": frozenset({1}),
            "decay_lower_bound": frozenset({False, True}),
        },
    )
    def gluon_gdn_chunk_prefill_gfx950(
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
        """gfx950 ``gdn_chunk_prefill``: a fused prepare kernel and a fused
        state/output walk (see the kernel module).

        The final state is FP32 K-last ``[N, HV, V, K]``, as the Triton
        backend returns it. The chunk plan reuses the Triton backend's
        ``prepare_chunk_indices``, which reads the host chunk-count hint the
        runtime binds to ``cu_seqlens`` instead of synchronizing.
        """
        if num_householder != 1:
            raise ValueError(
                "gfx950 Gluon GDN prefill supports only num_householder=1, "
                f"got {num_householder}"
            )
        if k.ndim == 5:
            k = k.squeeze(3)
        if v.ndim == 5:
            v = v.squeeze(3)
        if beta.ndim == 4:
            beta = beta.squeeze(3)
        if decay_lower_bound is not None:
            g = g.clamp_min(decay_lower_bound)
        if output_h:
            raise NotImplementedError("gfx950 GDN prefill returns no checkpoints h")
        chunk_size = GDN_CHUNK_PREFILL_CHUNK_SIZE
        checkpoint_kwargs = {}
        if state_checkpoints is not None:
            states = state_checkpoints.states
            if (
                state_checkpoints.every_n_tokens <= 0
                or state_checkpoints.every_n_tokens % chunk_size
                or states.dtype != torch.float32
                or not states.is_contiguous()
                or states.shape[1:] != (v.shape[-2], v.shape[-1], k.shape[-1])
            ):
                raise ValueError(
                    f"state checkpoints need a positive multiple of {chunk_size} "
                    "tokens and a contiguous FP32 K-last [rows, H, V, K] buffer"
                )
            checkpoint_kwargs = dict(
                checkpoint_every_n_tokens=state_checkpoints.every_n_tokens,
                checkpoint_states=states,
                checkpoint_cu_starts=state_checkpoints.cu_starts,
            )
        out, final_state = launch_gluon_gdn_chunk_prefill_gfx950(
            q,
            k,
            v,
            g,
            beta,
            scale=k.shape[-1] ** -0.5 if scale is None else scale,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=prepare_chunk_indices(cu_seqlens, chunk_size),
            qk_l2norm=qk_l2norm,
            warm_variants=is_warming_up(),
            **checkpoint_kwargs,
        )
        return GdnChunkPrefillResult(
            out=out, final_state=final_state if output_final_state else None
        )

    _GFX1151 = CapabilityRequirement(
        min_arch_version=ArchVersion(11, 5),
        max_arch_version=ArchVersion(11, 5),
        vendors=frozenset({"amd"}),
    )

    @register_kernel(
        "attention",
        "gdn_chunk_prefill",
        name="gluon_gdn_chunk_prefill_gfx1151",
        solution="gluon",
        capability=_GFX1151,
        signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({128}),
            "value_head_dim": frozenset({128}),
            "num_v_gte_num_q": frozenset({True}),
            "output_h": frozenset({False}),
            "qk_l2norm": frozenset({False, True}),
            "state_checkpoints": frozenset({False}),
            "num_householder": frozenset({1}),
            "decay_lower_bound": frozenset({False}),
        },
    )
    def gluon_gdn_chunk_prefill_gfx1151(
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
        qk_l2norm: bool,
        output_final_state: bool,
        output_h: bool,
        state_checkpoints: GdnStateCheckpoints | None,
    ) -> GdnChunkPrefillResult:
        """BF16 GDN prefill with a K-last state and 64-token chunks."""
        from tokenspeed_kernel.ops.attention.gdn._triton.index import (
            prepare_chunk_offsets,
        )
        from tokenspeed_kernel_amd.ops.gfx1151.gdn import (
            launch_gluon_gdn_chunk_prefill_gfx1151,
            validate_prefill_inputs,
        )

        if not _GFX1151.satisfied_by(current_platform()):
            raise ValueError("Gluon GDN prefill requires AMD gfx1151")
        if (
            num_householder != 1
            or decay_lower_bound is not None
            or output_h
            or state_checkpoints is not None
        ):
            raise ValueError(
                "gfx1151 GDN prefill requires classic GDN without checkpoints"
            )
        if k.shape[1] == 0:
            validate_prefill_inputs(q, k, v, g, beta, initial_state, cu_seqlens)
            return GdnChunkPrefillResult(
                out=torch.empty_like(v),
                final_state=(
                    initial_state.to(torch.float32, copy=True)
                    if output_final_state
                    else None
                ),
            )
        out, final = launch_gluon_gdn_chunk_prefill_gfx1151(
            q,
            k,
            v,
            g,
            beta,
            scale=128**-0.5 if scale is None else scale,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens.contiguous(),
            chunks=prepare_chunk_indices(cu_seqlens, 64),
            subchunks=prepare_chunk_indices(cu_seqlens, 16),
            offsets=prepare_chunk_offsets(cu_seqlens, 64),
            qk_l2norm=qk_l2norm,
        )
        return GdnChunkPrefillResult(
            out=out, final_state=final if output_final_state else None
        )

    @register_kernel(
        "attention",
        "gdn_decode_mtp_retained",
        name="gluon_gdn_decode_mtp_retained_gfx1151",
        solution="gluon",
        capability=_GFX1151,
        signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
        traits={
            "state_dtype": frozenset({torch.float32}),
            "verify_tokens": frozenset(range(1, 5)),
            "head_dim": frozenset({128}),
            "value_head_dim": frozenset({128}),
            "dense_chain_rows": frozenset({True}),
            "aligned_qk": frozenset({True}),
            "supported_gate_params": frozenset({True}),
        },
    )
    def gluon_gdn_decode_mtp_retained_gfx1151(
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
        """Verify up to four BF16 tokens against read-only FP32 GDN pages."""
        from tokenspeed_kernel_amd.ops.gfx1151.retained import (
            launch_gluon_gdn_decode_mtp_retained_gfx1151,
        )

        # An explicit override bypasses the registry's trait checks.
        if not _GFX1151.satisfied_by(current_platform()):
            raise ValueError("Gluon retained GDN verify requires AMD gfx1151")
        return launch_gluon_gdn_decode_mtp_retained_gfx1151(
            q,
            k,
            v,
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            records=pending_replay.records,
            slots=pending_replay.slots,
            previous_rows=pending_replay.previous_rows,
            previous_lengths=pending_replay.previous_lengths,
            scale=128**-0.5 if scale is None else scale,
            use_qk_l2norm=use_qk_l2norm,
        )
