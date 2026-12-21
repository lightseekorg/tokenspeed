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
            "value_head_dim": frozenset({64, 128}),
            "verify_tokens": frozenset(range(1, 17)),
            "num_householder": frozenset({1, 3}),
            "decay_lower_bound": frozenset({False, True}),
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
        """Verify chains or draft trees in one read-only WY pass.

        Parameters follow ``gdn_decode_mtp``. Requires ``K == 128``,
        ``V in {64, 128}``, ``num_householder in {1, 3}``, ``1 <= T <= 16``,
        ``HV % H == 0``, 16-bit Q/K/V/a/b, FP32 A_log/dt_bias, a K-last
        BF16/FP16/FP32 state pool with dense rows, and output-only execution
        (``disable_state_update=True`` with no state destinations). Returns
        ``[B, T, HV, V]`` in ``q.dtype``.
        """
        if not disable_state_update or any(
            x is not None
            for x in (intermediate_states_buffer, output_state_indices, output_state)
        ):
            raise ValueError("CuTe DSL GDN WY is output-only")
        if num_householder not in (1, 3):
            raise ValueError(
                "CuTe DSL GDN WY supports num_householder in {1, 3}, got "
                f"{num_householder}"
            )
        k5 = k.unsqueeze(3) if num_householder == 1 and k.ndim == 4 else k
        v5 = v.unsqueeze(3) if num_householder == 1 and v.ndim == 4 else v
        b4 = b.unsqueeze(3) if num_householder == 1 and b.ndim == 3 else b
        if (
            q.ndim != 4
            or k5.ndim != 5
            or v5.ndim != 5
            or b4.ndim != 4
            or k5.shape != (*q.shape[:3], num_householder, q.shape[3])
        ):
            raise ValueError("CuTe DSL GDN WY expects [B, T, H, (n,) K] inputs")
        B, T, H, K = q.shape
        HV, V = v5.shape[2], v5.shape[4]
        if (
            v5.shape != (B, T, HV, num_householder, V)
            or a.shape != (B, T, HV)
            or b4.shape != (B, T, HV, num_householder)
        ):
            raise ValueError("CuTe DSL GDN WY shape mismatch across q, v, a, b")
        if K != 128 or V not in (64, 128) or not 1 <= T <= 16 or HV % H != 0:
            raise ValueError(
                f"CuTe DSL GDN WY requires K=128, V in {{64, 128}}, 1<=T<=16, "
                f"HV%H==0; got K={K}, V={V}, T={T}, H={H}, HV={HV}"
            )
        floating = {torch.bfloat16, torch.float16, torch.float32}
        if q.dtype not in (torch.bfloat16, torch.float16) or any(
            x.dtype != q.dtype for x in (k5, v5)
        ):
            raise ValueError("CuTe DSL GDN WY requires matching 16-bit q/k/v")
        if any(x.dtype not in floating for x in (a, b4, A_log, dt_bias)):
            raise ValueError(
                "CuTe DSL GDN WY requires floating-point a/b/A_log/dt_bias"
            )
        if (
            A_log.shape != (HV,)
            or dt_bias.shape != (HV,)
            or not A_log.is_contiguous()
            or not dt_bias.is_contiguous()
        ):
            raise ValueError("CuTe DSL GDN WY requires contiguous [HV] A_log/dt_bias")
        if (
            initial_state.ndim != 4
            or initial_state.shape[1:] != (HV, V, 128)
            or initial_state.stride()[1:] != (V * 128, 128, 1)
            or initial_state.stride(0) < HV * V * 128
            or initial_state.dtype not in floating
        ):
            raise ValueError("CuTe DSL GDN WY requires dense K-last state rows")
        if (
            initial_state_indices.shape != (B,)
            or initial_state_indices.dtype not in (torch.int32, torch.int64)
            or not initial_state_indices.is_contiguous()
        ):
            raise ValueError("CuTe DSL GDN WY requires contiguous int [B] indices")
        if tree_ancestors is not None and (
            tree_ancestors.shape != (B, T)
            or tree_ancestors.dtype != torch.int64
            or not tree_ancestors.is_contiguous()
        ):
            raise ValueError("tree_ancestors must be contiguous int64 [B,T]")
        if replay_payload is not None:
            width = (
                H * num_householder * 128
                + HV * num_householder * V
                + HV * (1 + num_householder)
            )
            if (
                replay_payload.shape != (B * T, width)
                or not replay_payload.is_contiguous()
                or {replay_payload.dtype, a.dtype, b4.dtype} != {q.dtype}
            ):
                raise ValueError(
                    f"CuTe DSL GDN WY replay_payload must be contiguous "
                    f"[{B * T}, {width}] with the dtype of q/k/v/a/b"
                )
        inputs = (
            q,
            k5,
            v5,
            a,
            b4,
            A_log,
            dt_bias,
            initial_state,
            initial_state_indices,
        )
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
            num_householder=num_householder,
            decay_lower_bound=decay_lower_bound,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
            tree_ancestors=tree_ancestors,
            replay_payload=replay_payload,
            query_start_loc=None,
            verify_width=T,
        )

    @register_kernel(
        "attention",
        "gdn_decode_packed",
        name="cute_dsl_gdn_decode_packed",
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
            "wy_compatible": frozenset({True}),
        },
    )
    def cute_dsl_gdn_decode_packed(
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
        """Apply the output-only WY scan directly to CSR token rows."""
        if output_state is not None or output_state_indices is not None:
            raise ValueError("packed WY is output-only")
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
            num_householder=1,
            decay_lower_bound=None,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm,
            tree_ancestors=None,
            replay_payload=None,
            query_start_loc=query_start_loc,
            verify_width=verify_width,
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
            "num_householder": frozenset({1}),
            "decay_lower_bound": frozenset({False}),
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
        num_householder,
        decay_lower_bound,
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
        if num_householder != 1 or decay_lower_bound is not None:
            raise ValueError(
                "deferred WY requires num_householder=1 and decay_lower_bound=None"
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
