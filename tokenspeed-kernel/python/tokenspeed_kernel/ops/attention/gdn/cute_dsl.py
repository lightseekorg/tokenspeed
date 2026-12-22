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

"""CuTe DSL output-only GDN WY verification for ReplaySSM."""

from __future__ import annotations

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

_AVAILABLE = current_platform().is_hopper_plus and has_optional_package("cutlass")


if _AVAILABLE:

    @register_kernel(
        "attention",
        "gdn_decode_mtp",
        name="cute_dsl_gdn_decode_mtp",
        solution="cute_dsl",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 0),
            max_arch_version=ArchVersion(10, 7),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=format_signatures(
            ("q", "k", "v"), "dense", {torch.float16, torch.bfloat16}
        ),
        priority=Priority.SPECIALIZED + 2,
        traits={
            "head_dim": frozenset({128}),
            "value_head_dim": frozenset({128}),
            "verify_tokens": frozenset(range(1, 17)),
            "output_only": frozenset({True}),
            "tree": frozenset({False, True}),
            "separate_output_state": frozenset({False}),
            "strided_qkv": frozenset({False, True}),
            "strided_state": frozenset({False, True}),
        },
    )
    def cute_dsl_gdn_decode_mtp(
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
    ) -> torch.Tensor:
        """Verify a GDN chain or tree in WY form without writing recurrent states.

        Args:
            q: BF16/FP16 queries shaped ``[B, T, H, 128]``; strides may vary.
            k: Keys with the same shape and dtype as ``q``.
            v: Values shaped ``[B, T, HV, 128]`` with ``q.dtype``; ``HV % H == 0``.
            A_log: Contiguous floating-point log decay parameters shaped ``[HV]``.
            a: Floating-point decay inputs shaped ``[B, T, HV]``.
            dt_bias: Contiguous floating-point decay biases shaped ``[HV]``.
            b: Floating-point beta logits shaped ``[B, T, HV]``.
            initial_state: Read-only BF16/FP16/FP32 K-last pool shaped
                ``[rows, HV, 128, 128]``. Physical pool rows may have padding.
            initial_state_indices: Contiguous int32/int64 pool rows shaped ``[B]``.
                Negative rows start from zero; their outputs may be ignored.
            scale: Query scale; ``None`` means ``128**-0.5``.
            disable_state_update: Must be ``True``.
            use_qk_l2norm: Whether to normalize Q/K in FP32 with epsilon ``1e-6``.
            intermediate_states_buffer: Must be ``None``; no node states are saved.
            output_state_indices: Must be ``None``.
            output_state: Must be ``None``.
            tree_ancestors: Optional contiguous int64 ``[B, T]`` ancestor-or-self
                masks; ``None`` describes a chain. Ancestors precede descendants.
            replay_payload: Optional contiguous ``[B*T, H*128 + HV*128 + 2*HV]``
                destination for exact raw ``[k | v | a | b]`` rows. Its dtype and
                those of ``a``/``b`` must equal ``q.dtype``.

        Returns:
            Output shaped ``[B, T, HV, 128]`` with ``q.dtype``, for ``1 <= T <= 16``.
            Products use native TF32 MMA and FP32 accumulation. WY coefficients use
            FP32 triangular solves, or backward query propagation for four tokens.
            Warm the selected dtype/geometry/4/8/16-token bucket before capture.
        """
        if q.ndim != 4 or k.shape != q.shape or v.ndim != 4:
            raise ValueError(
                "q/k must have equal [B,T,H,128] shapes; v must be [B,T,HV,128]"
            )
        B, T, H, K = q.shape
        HV, V = v.shape[2:]
        if (
            K != 128
            or V != 128
            or not 1 <= T <= 16
            or H <= 0
            or HV % H
            or HV <= 0
            or v.shape[:2] != (B, T)
        ):
            raise ValueError("GDN WY requires K=V=128 and 1 <= T <= 16")
        if not disable_state_update or any(
            x is not None
            for x in (intermediate_states_buffer, output_state_indices, output_state)
        ):
            raise ValueError("GDN WY is output-only")
        if (
            q.dtype not in (torch.bfloat16, torch.float16)
            or k.dtype != q.dtype
            or v.dtype != q.dtype
        ):
            raise ValueError("q/k/v must share BF16 or FP16 dtype")
        floating = (torch.bfloat16, torch.float16, torch.float32)
        if (
            a.shape != (B, T, HV)
            or b.shape != (B, T, HV)
            or a.dtype not in floating
            or b.dtype not in floating
        ):
            raise ValueError("a/b must be floating [B,T,HV] tensors")
        for parameter in (A_log, dt_bias):
            if (
                parameter.shape != (HV,)
                or not parameter.is_contiguous()
                or parameter.dtype not in floating
            ):
                raise ValueError(
                    "A_log/dt_bias must be contiguous floating [HV] tensors"
                )
        if (
            initial_state.ndim != 4
            or initial_state.shape[1:] != (HV, 128, 128)
            or initial_state.stride()[1:] != (16384, 128, 1)
            or initial_state.stride(0) < HV * 16384
            or initial_state.dtype not in floating
        ):
            raise ValueError("initial_state must use K-last [pool,HV,128,128] storage")
        if (
            initial_state_indices.shape != (B,)
            or initial_state_indices.dtype not in (torch.int32, torch.int64)
            or not initial_state_indices.is_contiguous()
        ):
            raise ValueError("initial_state_indices must be contiguous int32/int64 [B]")
        if tree_ancestors is not None and (
            tree_ancestors.shape != (B, T)
            or tree_ancestors.dtype != torch.int64
            or not tree_ancestors.is_contiguous()
        ):
            raise ValueError("tree_ancestors must be contiguous int64 [B,T]")
        if replay_payload is not None:
            if (
                replay_payload.shape != (B * T, H * K + HV * V + 2 * HV)
                or not replay_payload.is_contiguous()
                or {replay_payload.dtype, a.dtype, b.dtype} != {q.dtype}
            ):
                raise ValueError(
                    "replay_payload must be contiguous [B*T,H*K+HV*V+2*HV], with the dtype of q/k/v/a/b"
                )
        inputs = (q, k, v, a, b, A_log, dt_bias, initial_state, initial_state_indices)
        if tree_ancestors is not None:
            inputs = inputs + (tree_ancestors,)
        if replay_payload is not None:
            inputs = inputs + (replay_payload,)
        if q.device.type != "cuda" or any(x.device != q.device for x in inputs):
            raise ValueError("all GDN WY inputs must be on the same CUDA device")

        from tokenspeed_kernel.ops.attention.gdn._cute_dsl.wy import launch_gdn_wy

        return launch_gdn_wy(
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
            tree_ancestors=tree_ancestors,
            replay_payload=replay_payload,
        )


if _AVAILABLE:

    @register_kernel(
        "attention",
        "gdn_decode_mtp",
        name="cute_dsl_gdn_deferred_mtp",
        solution="cute_dsl",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 0),
            max_arch_version=ArchVersion(10, 7),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED + 3,
        traits={
            "head_dim": frozenset({128}),
            "value_head_dim": frozenset({128}),
            "verify_tokens": frozenset({4}),
            "output_only": frozenset({True}),
            "tree": frozenset({False}),
            "varlen": frozenset({False}),
            "pending_replay": frozenset({True}),
            "strided_qkv": frozenset({False, True}),
            "strided_state": frozenset({False, True}),
        },
    )
    def cute_dsl_gdn_deferred_mtp(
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
        scale,
        disable_state_update,
        use_qk_l2norm,
        intermediate_states_buffer,
        output_state_indices,
        output_state,
        tree_ancestors,
        replay_payload,
        pending_replay,
    ):
        """Materialize previous accepted state and verify a T4 chain in one read.

        Arguments follow gdn_decode_mtp. ``pending_replay`` is required and
        owns both payload banks. Convolution writes this round's bank.
        Current output uses continuous accepted-state algebra; persistent
        state is rounded once to BF16. There are no speculative state writes.
        """
        if not disable_state_update or any(
            x is not None
            for x in (
                intermediate_states_buffer,
                output_state_indices,
                output_state,
                tree_ancestors,
            )
        ):
            raise ValueError("deferred WY requires output-only chain verification")
        if replay_payload is not None:
            raise ValueError(
                "deferred WY consumes payload banks written by convolution"
            )
        from tokenspeed_kernel.ops.attention.gdn._cute_dsl.deferred_wy import (
            launch_gdn_deferred_wy,
        )

        return launch_gdn_deferred_wy(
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
            pending=pending_replay,
        )


if _AVAILABLE:

    @register_kernel(
        "attention",
        "gdn_decode_mtp_retained",
        name="cute_dsl_gdn_decode_mtp_retained",
        solution="cute_dsl",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(10, 0),
            max_arch_version=ArchVersion(10, 7),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED + 2,
        traits={
            "state_dtype": frozenset({torch.bfloat16, torch.float32}),
            "verify_tokens": frozenset(range(2, 9)),
            "head_dim": frozenset({128}),
            "value_head_dim": frozenset({128}),
            "history_capacity_32": frozenset({True}),
            "dense_chain_rows": frozenset({True}),
            "aligned_tma_state": frozenset({True}),
            "aligned_qk": frozenset({True}),
            "supported_gate_params": frozenset({True}),
        },
    )
    def cute_dsl_gdn_decode_mtp_retained(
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
        pending_replay,
    ) -> torch.Tensor:
        """Read retained BF16/FP32 GDN history and record this chain's candidates on Blackwell.

        Args:
            q: BF16 queries shaped ``[B, T, H, 128]`` with ``2 <= T <= 8``,
                dense heads, request-major rows, and 8-byte aligned base/stride.
            k: BF16 keys with the same shape and alignment contract as ``q``.
            v: BF16 values shaped ``[B, T, HV, 128]`` with dense heads and
                request-major rows; ``HV % H == 0``.
            A_log: Contiguous floating-point log decay parameters shaped ``[HV]``.
            a: Floating-point decay inputs shaped ``[B, T, HV]`` with dense rows.
            dt_bias: Contiguous floating-point decay biases shaped ``[HV]``.
            b: Floating-point beta logits shaped ``[B, T, HV]`` with dense rows.
            initial_state: Read-only 16-byte-aligned BF16 or FP32 K-last
                checkpoint pool shaped ``[rows, HV, 128, 128]`` with
                16-byte-aligned row stride.
            initial_state_indices: Contiguous int32/int64 pool rows shaped ``[B]``.
            scale: Query scale; ``None`` means ``128**-0.5``.
            use_qk_l2norm: Whether to normalize Q/K in FP32 with epsilon ``1e-6``.
            pending_replay: ``GdnRetainedReplay`` with ``capacity <= 32``.

        Returns:
            BF16 verify output shaped ``[B, T, HV, 128]``.
        """
        if q.ndim != 4 or k.shape != q.shape or v.ndim != 4:
            raise ValueError(
                "q/k must have equal [B,T,H,128] shapes; v must be [B,T,HV,128]"
            )
        B, T, H, K = q.shape
        HV, V = v.shape[2:]
        if (
            K != 128
            or V != 128
            or not 2 <= T <= 8
            or H <= 0
            or HV <= 0
            or HV % H != 0
            or v.shape[:2] != (B, T)
        ):
            raise ValueError(
                "CuTe DSL retained GDN verify requires K=V=128, 2 <= T <= 8, and HV % H == 0"
            )
        if (
            q.dtype != torch.bfloat16
            or k.dtype != torch.bfloat16
            or v.dtype != torch.bfloat16
            or initial_state.dtype not in (torch.bfloat16, torch.float32)
        ):
            raise ValueError(
                "CuTe DSL retained GDN verify requires BF16 q/k/v and BF16 or FP32 initial_state"
            )
        floating = (torch.bfloat16, torch.float16, torch.float32)
        if (
            a.shape != (B, T, HV)
            or b.shape != (B, T, HV)
            or a.dtype not in floating
            or b.dtype not in floating
        ):
            raise ValueError("a/b must be floating [B,T,HV] tensors")
        for parameter in (A_log, dt_bias):
            if (
                parameter.shape != (HV,)
                or not parameter.is_contiguous()
                or parameter.dtype not in floating
            ):
                raise ValueError(
                    "A_log/dt_bias must be contiguous floating [HV] tensors"
                )
        if not all(
            t.stride(-1) == 1
            and (t.ndim != 4 or t.stride(2) == t.shape[3])
            and (t.shape[0] <= 1 or t.stride(0) == t.shape[1] * t.stride(1))
            for t in (q, k, v, a, b)
        ):
            raise ValueError("CuTe DSL retained GDN verify requires dense chain rows")
        if (
            q.data_ptr() % 8 != 0
            or k.data_ptr() % 8 != 0
            or q.stride(1) * q.element_size() % 8 != 0
            or k.stride(1) * k.element_size() % 8 != 0
        ):
            raise ValueError(
                "CuTe DSL retained GDN verify requires 8-byte aligned q/k rows"
            )
        if (
            initial_state.ndim != 4
            or initial_state.shape[1:] != (HV, 128, 128)
            or initial_state.stride()[1:] != (16384, 128, 1)
            or initial_state.stride(0) < HV * 16384
            or initial_state.data_ptr() % 16 != 0
            or initial_state.stride(0) * initial_state.element_size() % 16 != 0
        ):
            raise ValueError(
                "CuTe DSL retained GDN verify requires 16-byte aligned K-last BF16/FP32 state"
            )
        if (
            initial_state_indices.shape != (B,)
            or initial_state_indices.dtype not in (torch.int32, torch.int64)
            or not initial_state_indices.is_contiguous()
        ):
            raise ValueError("initial_state_indices must be contiguous int32/int64 [B]")
        record_width = H * K + HV * (V + 1)
        if (
            pending_replay.records.ndim != 3
            or pending_replay.records.dtype != torch.float32
            or not pending_replay.records.is_contiguous()
            or pending_replay.records.shape[1] < T
            or pending_replay.records.shape[1] > 32
            or pending_replay.records.shape[2] != record_width
        ):
            raise ValueError(
                "CuTe DSL retained GDN verify requires contiguous FP32 records with "
                "T <= capacity <= 32 and width H*K + HV*(V+1)"
            )
        if (
            pending_replay.slots.shape != (B,)
            or pending_replay.slots.dtype != torch.int64
            or not pending_replay.slots.is_contiguous()
            or pending_replay.previous_rows.shape != (B,)
            or pending_replay.previous_rows.dtype != torch.int32
            or not pending_replay.previous_rows.is_contiguous()
            or pending_replay.previous_lengths.ndim != 2
            or pending_replay.previous_lengths.shape[0] != 2
            or pending_replay.previous_lengths.shape[1] < B
            or pending_replay.previous_lengths.dtype != torch.int32
            or not pending_replay.previous_lengths.is_contiguous()
        ):
            raise ValueError(
                "CuTe DSL retained GDN verify requires contiguous int64 slots, "
                "int32 previous_rows, and int32 [2, >=B] previous_lengths"
            )
        inputs = (
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            initial_state,
            initial_state_indices,
            pending_replay.records,
            pending_replay.slots,
            pending_replay.previous_rows,
            pending_replay.previous_lengths,
        )
        if q.device.type != "cuda" or any(x.device != q.device for x in inputs):
            raise ValueError(
                "all CuTe DSL retained GDN verify inputs must be on the same CUDA device"
            )

        from tokenspeed_kernel.ops.attention.gdn._cute_dsl.retained_chain import (
            launch_gdn_retained,
        )

        return launch_gdn_retained(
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
            pending_replay=pending_replay,
        )
