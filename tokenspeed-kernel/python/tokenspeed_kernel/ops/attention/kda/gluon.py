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

"""Registration shims for AMD Gluon KDA attention kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.attention.kda import (
    KdaOutputNorm,
    KdaPrefillConv,
    KdaPrefillGateProjection,
    KdaPrefillResult,
    KdaQkvRing,
    KdaRetainedHistory,
    KdaRetainedRecords,
    apply_kda_output_norm,
    check_kda_output_norm,
)
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.attention.gdn import GdnStateCheckpoints
    from tokenspeed_kernel.ops.attention.kda import KdaPrefillCapacity

if current_platform().is_amd:
    from tokenspeed_kernel_amd.ops.gfx950.attention.kda.decode import (
        kda_retained_verify_fuses_output_norm_gfx950 as _verify_fuses_norm_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.kda.decode import (
        launch_gluon_kda_retained_verify_gfx950 as _retained_verify_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.kda.prefill import (
        PrefillCapacity as _PrefillCapacity,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.kda.prefill import (
        PrefillCheckpoints as _PrefillCheckpoints,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.kda.prefill import (
        PrefillConv as _PrefillConv,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.kda.prefill import (
        PrefillGateProjection as _PrefillGateProjection,
    )
    from tokenspeed_kernel_amd.ops.gfx950.attention.kda.prefill import (
        launch_gluon_kda_paged_prefill_gfx950 as _kda_prefill_impl,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.kda.decode import (
        launch_gluon_kda_retained_verify_gfx1250 as _retained_verify_gfx1250,
    )
    from tokenspeed_kernel_amd.ops.gfx1250.attention.kda.prefill import (
        launch_gluon_kda_paged_prefill_gfx1250 as _kda_prefill_gfx1250_impl,
    )

    @register_kernel(
        "attention",
        "kda_paged_prefill",
        name="gluon_kda_paged_prefill_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "k", "v"),
            "dense",
            {torch.float16, torch.bfloat16},
        ),
        traits={
            "prefill_conv": frozenset({True}),
            # Every kernel reads the live bounds on device.
            "prefill_capacity": frozenset({True}),
            "state_checkpoints": frozenset({True}),
            "prefill_gate_projection": frozenset({True}),
        },
        priority=Priority.SPECIALIZED,
    )
    def gluon_kda_paged_prefill_gfx950(
        *,
        capacity: KdaPrefillCapacity | None,
        state_checkpoints: GdnStateCheckpoints | None,
        conv: KdaPrefillConv | None = None,
        gate_projection: KdaPrefillGateProjection | None = None,
        **kwargs,
    ) -> KdaPrefillResult:
        """Run specialized gfx950 KDA prefill with V-major state."""
        if conv is not None:
            conv = _PrefillConv(conv.weight, conv.states, conv.blocks, conv.has_history)
        if gate_projection is not None:
            gate_projection = _PrefillGateProjection(
                gate_projection.f_a, gate_projection.f_b
            )
        if capacity is not None:
            capacity = _PrefillCapacity(capacity.token_capacity, capacity.num_sequences)
            # The launch is sized by the capacity alone.
            kwargs["cu_seqlens_cpu"] = None
        checkpoints = (
            None
            if state_checkpoints is None
            else _PrefillCheckpoints(
                state_checkpoints.every_n_tokens,
                state_checkpoints.states,
                state_checkpoints.cu_starts,
            )
        )
        output, final_state = _kda_prefill_impl(
            **kwargs,
            capacity=capacity,
            checkpoints=checkpoints,
            conv=conv,
            gate_projection=gate_projection,
            warm_variants=is_warming_up(),
        )
        return KdaPrefillResult(out=output, final_state=final_state)

    @register_kernel(
        "attention",
        "kda_paged_prefill",
        name="gluon_kda_paged_prefill_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(
            ("q", "k", "v"),
            "dense",
            {torch.float16, torch.bfloat16},
        ),
        priority=Priority.SPECIALIZED,
    )
    def gluon_kda_paged_prefill_gfx1250(**kwargs) -> KdaPrefillResult:
        """Run specialized gfx1250 KDA prefill with V-major state."""
        output, final_state = _kda_prefill_gfx1250_impl(**kwargs)
        return KdaPrefillResult(out=output, final_state=final_state)

    @register_kernel(
        "attention",
        "kda_fused_paged_verify",
        name="gluon_kda_fused_paged_verify_nostore_vmajor_gfx950",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 5),
            max_arch_version=ArchVersion(9, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({128}),
            "paged_state": frozenset({True}),
            "recurrent_layout": frozenset({"v_major"}),
            "retained_history": frozenset({True}),
            "split_producers": frozenset({False}),
        },
    )
    def gluon_kda_fused_paged_verify_nostore_vmajor_gfx950(*args, **kwargs):
        return _gluon_kda_fused_paged_verify_vmajor_gfx950(*args, **kwargs)

    @register_kernel(
        "attention",
        "kda_fused_paged_verify",
        name="gluon_kda_fused_paged_verify_nostore_vmajor_gfx1250",
        solution="gluon",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(12, 5),
            max_arch_version=ArchVersion(12, 5),
            vendors=frozenset({"amd"}),
        ),
        signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
        traits={
            "head_dim": frozenset({128}),
            "paged_state": frozenset({True}),
            "recurrent_layout": frozenset({"v_major"}),
            "retained_history": frozenset({True}),
            "split_producers": frozenset({False}),
        },
    )
    def gluon_kda_fused_paged_verify_nostore_vmajor_gfx1250(*args, **kwargs):
        return _gluon_kda_fused_paged_verify_vmajor_gfx1250(*args, **kwargs)


def _validate_retained_request(
    history, qkv_ring, reads, starts, *, heads, dim, window, device
):
    """Check current request geometry; immutable storage was checked at construction."""
    batch = reads.numel()
    if (
        qkv_ring.window != window
        or qkv_ring.rows.shape[0] != history.correction.shape[0]
        or qkv_ring.rows.shape[2] != 3 * heads * dim
        or qkv_ring.heads.shape != (batch,)
        or qkv_ring.rows.device != device
    ):
        raise ValueError(
            "the pre-convolution ring must keep window + 3 rows of every "
            "channel per record slot and one head per request"
        )
    if (
        history.correction.shape[1] != heads
        or history.correction.shape[-1] != dim
        or history.key.shape[-1] != dim
    ):
        raise ValueError("retained history must match checkpoint head geometry")
    if (
        history.live_state_indices.shape != (batch,)
        or reads.shape != (batch,)
        or starts.shape != (batch + 1,)
    ):
        raise ValueError("retained history indices must match request/query boundaries")
    if any(x.dtype not in (torch.int32, torch.int64) for x in (reads, starts)):
        raise ValueError("retained KDA request indices must be integer tensors")
    if window <= 0 or window > history.correction.shape[2]:
        raise ValueError("retained KDA candidate window exceeds history capacity")
    if any(x.device != device for x in (history.correction, reads, starts)):
        raise ValueError("retained history and requests must use the checkpoint device")


def gluon_kda_retained_verify_gfx950(
    *,
    mixed_qkv: torch.Tensor,
    qkv_ring: KdaQkvRing,
    conv_weights: torch.Tensor,
    raw_g: torch.Tensor | None,
    f_a_out: torch.Tensor | None,
    f_b_weight: torch.Tensor | None,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_pool: torch.Tensor,
    read_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    retained_history: KdaRetainedHistory,
    num_heads: int,
    head_dim: int,
    draft_token_num: int,
    lower_bound: float | None,
    output_norm: KdaOutputNorm | None = None,
) -> torch.Tensor:
    """Launch AMD gfx950 Gluon retained verify kernel over pre-convolution ring and records."""
    if (
        state_pool.ndim != 4
        or state_pool.shape[1:] != (num_heads, head_dim, head_dim)
        or state_pool.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError(
            "retained KDA checkpoint must be FP32 or BF16 [page, head, V, K]"
        )
    _validate_retained_request(
        retained_history,
        qkv_ring,
        read_indices,
        query_start_loc,
        heads=num_heads,
        dim=head_dim,
        window=draft_token_num,
        device=state_pool.device,
    )
    if output_norm is not None:
        check_kda_output_norm(
            output_norm,
            mixed_qkv.shape[0],
            num_heads,
            head_dim,
            device=mixed_qkv.device,
        )
    fuse_norm = output_norm is not None and _verify_fuses_norm_gfx950(
        read_indices.numel(), mixed_qkv.shape[0], draft_token_num, raw_g is not None
    )
    norm_operands = (
        None
        if output_norm is None
        else (output_norm.gate, output_norm.weight, output_norm.eps)
    )
    result = _retained_verify_gfx950(
        mixed_qkv=mixed_qkv,
        qkv_ring=qkv_ring.rows,
        qkv_ring_heads=qkv_ring.heads,
        conv_weights=conv_weights,
        raw_g=raw_g,
        f_a_out=f_a_out,
        f_b_weight=f_b_weight,
        beta_logits=beta_logits,
        A_log=A_log,
        dt_bias=dt_bias,
        state_pool=state_pool,
        read_indices=read_indices,
        query_start_loc=query_start_loc,
        correction=retained_history.correction,
        retained_key=retained_history.key,
        retained_decay=retained_history.decay,
        retained_length=retained_history.length,
        live_indices=retained_history.live_state_indices,
        record_slots=retained_history.record_slots,
        num_heads=num_heads,
        head_dim=head_dim,
        draft_token_num=draft_token_num,
        lower_bound=lower_bound,
        output_norm=norm_operands if fuse_norm else None,
        warm_variants=is_warming_up(),
        warm_output_norm=norm_operands,
    )
    if fuse_norm:
        return result.view(result.shape[1], -1)
    return apply_kda_output_norm(result, output_norm)


def gluon_kda_retained_verify_gfx1250(
    *,
    mixed_qkv: torch.Tensor,
    qkv_ring: KdaQkvRing,
    conv_weights: torch.Tensor,
    raw_g: torch.Tensor | None,
    f_a_out: torch.Tensor | None,
    f_b_weight: torch.Tensor | None,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_pool: torch.Tensor,
    read_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    retained_history: KdaRetainedHistory,
    num_heads: int,
    head_dim: int,
    draft_token_num: int,
    lower_bound: float | None,
) -> torch.Tensor:
    """Launch AMD gfx1250 Gluon retained verify kernel over pre-convolution ring and records."""
    if (
        state_pool.ndim != 4
        or state_pool.shape[1:] != (num_heads, head_dim, head_dim)
        or state_pool.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError(
            "retained KDA checkpoint must be FP32 or BF16 [page, head, V, K]"
        )
    _validate_retained_request(
        retained_history,
        qkv_ring,
        read_indices,
        query_start_loc,
        heads=num_heads,
        dim=head_dim,
        window=draft_token_num,
        device=state_pool.device,
    )
    return _retained_verify_gfx1250(
        mixed_qkv=mixed_qkv,
        qkv_ring=qkv_ring.rows,
        qkv_ring_heads=qkv_ring.heads,
        conv_weights=conv_weights,
        raw_g=raw_g,
        f_a_out=f_a_out,
        f_b_weight=f_b_weight,
        beta_logits=beta_logits,
        A_log=A_log,
        dt_bias=dt_bias,
        state_pool=state_pool,
        read_indices=read_indices,
        query_start_loc=query_start_loc,
        correction=retained_history.correction,
        retained_key=retained_history.key,
        retained_decay=retained_history.decay,
        retained_length=retained_history.length,
        live_indices=retained_history.live_state_indices,
        record_slots=retained_history.record_slots,
        num_heads=num_heads,
        head_dim=head_dim,
        draft_token_num=draft_token_num,
        lower_bound=lower_bound,
    )


def _gluon_kda_fused_paged_verify(
    verify,
    mixed_qkv: torch.Tensor,
    conv_weights: torch.Tensor,
    f_a_out: torch.Tensor,
    f_b_weight: torch.Tensor,
    beta_logits: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    state_pool: torch.Tensor,
    read_indices: torch.Tensor,
    num_heads: int,
    head_dim: int,
    draft_token_num: int,
    lower_bound: float | None,
    retained_records: KdaRetainedRecords,
    output_norm: KdaOutputNorm | None,
    g_raw: torch.Tensor | None = None,
    fuses_norm: bool = False,
) -> torch.Tensor:
    """Shared AMD Gluon verify wrapper validating output norm before device launch."""
    if retained_records.qkv_ring is None:
        raise ValueError("fused KDA verify requires a pre-convolution ring")
    if output_norm is not None:
        check_kda_output_norm(
            output_norm,
            mixed_qkv.shape[0],
            num_heads,
            head_dim,
            device=mixed_qkv.device,
        )
    extra = {"output_norm": output_norm} if fuses_norm else {}
    result = verify(
        mixed_qkv=mixed_qkv,
        qkv_ring=retained_records.qkv_ring,
        conv_weights=conv_weights,
        raw_g=g_raw,
        f_a_out=f_a_out if g_raw is None else None,
        f_b_weight=f_b_weight if g_raw is None else None,
        beta_logits=beta_logits,
        A_log=A_log,
        dt_bias=dt_bias,
        state_pool=state_pool[:, :num_heads],
        read_indices=read_indices,
        query_start_loc=retained_records.query_start_loc,
        retained_history=retained_records.history,
        num_heads=num_heads,
        head_dim=head_dim,
        draft_token_num=draft_token_num,
        lower_bound=lower_bound,
        **extra,
    )
    return result if fuses_norm else apply_kda_output_norm(result, output_norm)


def _gluon_kda_fused_paged_verify_vmajor_gfx950(*args, **kwargs) -> torch.Tensor:
    """The gfx950 registered fused verify (``_gluon_kda_fused_paged_verify``)."""
    return _gluon_kda_fused_paged_verify(
        gluon_kda_retained_verify_gfx950, *args, fuses_norm=True, **kwargs
    )


def _gluon_kda_fused_paged_verify_vmajor_gfx1250(*args, **kwargs) -> torch.Tensor:
    """The gfx1250 registered fused verify (``_gluon_kda_fused_paged_verify``)."""
    return _gluon_kda_fused_paged_verify(
        gluon_kda_retained_verify_gfx1250, *args, **kwargs
    )


if current_platform().is_amd:

    @register_kernel(
        "attention",
        "kda_retained_commit",
        name="gluon_kda_batched_retained_commit",
        solution="gluon",
        capability=CapabilityRequirement(
            vendors=frozenset({"amd"}), min_arch_version=ArchVersion(9, 5)
        ),
        signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
        traits={
            "batched_layers": frozenset({True}),
            "retained_history": frozenset({True}),
            "head_dim": frozenset({128}),
            "recurrent_layout": frozenset({"v_major"}),
        },
    )
    def gluon_kda_batched_retained_commit(**kwargs) -> None:
        """Commit all AMD retained convolution windows, then publish counts."""
        from tokenspeed_kernel.ops.attention.kda._retained import batched_commit

        batched_commit(**kwargs)

    @register_kernel(
        "attention",
        "kda_retained_prepare",
        name="gluon_kda_batched_retained_prepare",
        solution="gluon",
        capability=CapabilityRequirement(
            vendors=frozenset({"amd"}), min_arch_version=ArchVersion(9, 5)
        ),
        signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
        traits={
            "batched_layers": frozenset({True}),
            "retained_history": frozenset({True}),
            "head_dim": frozenset({128}),
            "recurrent_layout": frozenset({"v_major"}),
        },
    )
    def gluon_kda_batched_retained_prepare(**kwargs) -> None:
        """Ready every AMD layer's live pages for verify; the counts stay as they are."""
        from tokenspeed_kernel.ops.attention.kda._retained import batched_prepare

        batched_prepare(**kwargs)

    @register_kernel(
        "attention",
        "kda_retained_materialize",
        name="gluon_kda_batched_retained_materialize",
        solution="gluon",
        capability=CapabilityRequirement(
            vendors=frozenset({"amd"}), min_arch_version=ArchVersion(9, 5)
        ),
        signatures=format_signatures(("q", "k", "v"), "dense", {torch.bfloat16}),
        priority=Priority.SPECIALIZED,
        traits={
            "batched_layers": frozenset({True}),
            "retained_history": frozenset({True}),
            "head_dim": frozenset({128}),
            "recurrent_layout": frozenset({"v_major"}),
        },
    )
    def gluon_kda_batched_retained_materialize(**kwargs) -> None:
        """Fold every AMD layer's retracted victim records in one launch."""
        from tokenspeed_kernel.ops.attention.kda._retained import batched_materialize

        batched_materialize(**kwargs)
