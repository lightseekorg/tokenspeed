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

"""Registration shims for the AMD Gluon GDN decode, verify (committed and
deferred accepted state), prefill and ReplaySSM commit kernels."""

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
        GdnPendingReplay,
        GdnStateCheckpoints,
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
    from tokenspeed_kernel_amd.ops.gfx950.attention.gdn.deferred_mtp import (
        GDN_DEFERRED_MTP_KEY_DIM,
        GDN_DEFERRED_MTP_STATE_DTYPES,
        GDN_DEFERRED_MTP_TOKENS,
        GDN_DEFERRED_MTP_VALUE_DIM,
        launch_gluon_gdn_deferred_mtp_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.gdn.prefill import (
        GDN_CHUNK_PREFILL_CHUNK_SIZE,
        GDN_CHUNK_PREFILL_KEY_DIM,
        GDN_CHUNK_PREFILL_VALUE_DIM,
        launch_gluon_gdn_chunk_prefill_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.gdn.replay_commit import (
        GDN_REPLAY_COMMIT_KEY_DIM,
        GDN_REPLAY_COMMIT_MAX_TOKENS,
        GDN_REPLAY_COMMIT_STATE_DTYPES,
        GDN_REPLAY_COMMIT_VALUE_DIMS,
        launch_gluon_gdn_replay_commit_gfx950,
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
        scale: float | None,
        output_state_indices: torch.Tensor | None,
        use_qk_l2norm: bool,
    ) -> torch.Tensor:
        """gfx950 ``gdn_decode_step``: the state goes to ``output_state_indices``
        when given, else back to ``initial_state_indices``.

        One token needs no chunk algebra, so the step keeps its own per-token
        kernel rather than the verify's chunk form."""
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
        "gdn_decode_mtp",
        name="gluon_gdn_deferred_mtp_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
        # Above the committed-state verify; only pending-replay calls match.
        priority=Priority.SPECIALIZED + 1,
        traits={
            "head_dim": frozenset({GDN_DEFERRED_MTP_KEY_DIM}),
            "value_head_dim": frozenset({GDN_DEFERRED_MTP_VALUE_DIM}),
            "state_dtype": GDN_DEFERRED_MTP_STATE_DTYPES,
            "padding_safe": frozenset({False, True}),
            "verify_tokens": frozenset({GDN_DEFERRED_MTP_TOKENS}),
            "output_only": frozenset({True}),
            "tree": frozenset({False}),
            "varlen": frozenset({False}),
            "pending_replay": frozenset({True}),
            "output_norm": frozenset({False, True}),
            "strided_qkv": frozenset({False, True}),
            "strided_state": frozenset({False, True}),
        },
    )
    def gluon_gdn_deferred_mtp_gfx950(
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
        pending_replay: GdnPendingReplay,
        output_norm: KdaOutputNorm | None = None,
    ) -> torch.Tensor:
        """gfx950 deferred-state chain ``gdn_decode_mtp``: commit each
        request's pending accepted tokens in place, then verify (see
        ``cute_dsl_gdn_deferred_mtp`` for the contract).

        Arguments follow ``gdn_decode_mtp``; ``pending_replay`` is required.
        The stored states equal ``gluon_gdn_replay_commit_gfx950``'s and the
        outputs equal a commit followed by ``gluon_gdn_decode_mtp_gfx950``,
        bit for bit. ``gdn_decode_mtp`` passes ``output_norm`` only when set.
        Startup warmup also compiles the waves-per-head variants other batch
        sizes select.
        """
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
            raise ValueError(
                "the deferred GDN verify is an output-only chain over payload "
                "banks written by convolution"
            )
        return launch_gluon_gdn_deferred_mtp_gfx950(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            state=initial_state,
            read_indices=initial_state_indices,
            payload=pending_replay.payload,
            layer=pending_replay.layer,
            pending_rows=pending_replay.rows,
            pending_steps=pending_replay.steps,
            pending_pages=pending_replay.pages,
            scale=q.shape[-1] ** -0.5 if scale is None else scale,
            use_qk_l2norm=use_qk_l2norm,
            norm_gate=None if output_norm is None else output_norm.gate,
            norm_weight=None if output_norm is None else output_norm.weight,
            norm_eps=None if output_norm is None else output_norm.eps,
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
        qk_l2norm: bool = False,
        output_final_state: bool = True,
        output_h: bool = False,
        state_checkpoints: GdnStateCheckpoints | None = None,
    ) -> GdnChunkPrefillResult:
        """gfx950 ``gdn_chunk_prefill``: a fused prepare kernel and a fused
        state/output walk (see the kernel module).

        The final state is FP32 K-last ``[N, HV, V, K]``, as the Triton
        backend returns it. The launches are sized from the token extent and
        the sequence count, and the kernels find their chunks in
        ``cu_seqlens`` on device, so a CUDA graph captured at one shape
        replays any bounds of that shape (``gdn_chunk_prefill_capturable``).
        """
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
            qk_l2norm=qk_l2norm,
            warm_variants=is_warming_up(),
            **checkpoint_kwargs,
        )
        return GdnChunkPrefillResult(
            out=out, final_state=final_state if output_final_state else None
        )

    @register_kernel(
        "attention",
        "gdn_replay_commit",
        name="gluon_gdn_replay_commit_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=format_signatures(
            ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16}
        ),
        priority=Priority.SPECIALIZED,
        traits={
            "flat_state": frozenset({True}),
            "head_dim": frozenset({GDN_REPLAY_COMMIT_KEY_DIM}),
            "value_head_dim": GDN_REPLAY_COMMIT_VALUE_DIMS,
            "state_dtype": GDN_REPLAY_COMMIT_STATE_DTYPES,
            "verify_tokens": frozenset(range(1, GDN_REPLAY_COMMIT_MAX_TOKENS + 1)),
        },
    )
    def gluon_gdn_replay_commit_gfx950(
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
    ) -> None:
        """gfx950 ``gdn_replay_commit`` (see ``triton_gdn_replay_commit``).

        The kernel reads ``request_mask`` directly, skipping unselected
        requests in place, so it needs no compaction and leaves
        ``request_workspace`` (compaction scratch) unused.
        """
        launch_gluon_gdn_replay_commit_gfx950(
            payload,
            parameters,
            state_addresses=state_addresses,
            state_row_strides=state_row_strides,
            read_indices=read_indices,
            write_indices=write_indices,
            accepted_length=accepted_length,
            request_mask=request_mask,
            selected_requests=selected_requests,
            draft_token_num=draft_token_num,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            state_dtype=state_dtype,
            rows_aligned=rows_aligned,
        )
