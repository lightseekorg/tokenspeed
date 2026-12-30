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

"""Per-request NaN containment for the model executor.

Models and kernels cannot be assumed 100% NaN-free. This guard records
*which* requests produced NaN logits (or an out-of-vocab token id),
sanitizes the logits in place, and ships a per-request flag tensor to the
CPU where the output processor terminates the flagged requests with
``ABORT_CODE.NumericalError``.

Design constraints (all hold by construction):

- **Graph-safe / no sync.** Fixed-shape device ops on a persistent flag
  buffer (aliased into the sampler's packed output slab when owned by the
  executor); flags are cleared in-graph right before ``audit_logits`` on
  ordinary forwards (or outside the graph before
  ``audit_input_logprob_targets`` on prompt-logprob prefills) and ORed by
  each audit site.
- **Near-zero cost.** Detection is one fused ``amax`` reduction over the
  logits (NaN propagates through ``amax``; no ``[rows, vocab]`` mask) plus
  ops on ``[bs]``-sized vectors; sanitize is one ``nan_to_num_``.
- **Rank-consistent.** OOV flags derive from already-broadcast token ids;
  logits flags rely on the bit-identical-logits-per-rank assumption the
  conditional sampling broadcast already depends on.
- **Zero branching at call sites.** ``NanGuard.create`` returns a no-op
  singleton when disabled.

Limitation: with Batch-DP spec-verify sampling the logits arrive sharded
(``logits_layout_plan is not None``), so logits attribution is skipped for
those steps; sanitize still applies and the OOV backstop still covers the
gathered full-batch ids.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from tokenspeed.runtime.layers.logits_processor_output import DeferredLogitsOutput

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.forward_context import ForwardContext
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput

# Replacement for NaN / +-inf logits (fp32). +-1e30 leaves headroom so a
# later temperature division cannot overflow back to inf; matches SGLang.
_NEG_SANITIZED = -1e30
_POS_SANITIZED = 1e30


class NanGuard:
    """Tracks per-request numerical corruption across one executor step.

    Lifecycle per ``execute_forward_op``::

        guard.set_batch_size(bs)                       # host-only pin
        # On prompt-logprob prefills, clear before target audit:
        guard.clear_flags()
        guard.audit_input_logprob_targets(...)
        ... inside _forward_step (in-graph on decode):
            guard.clear_flags()                        # when no prompt logprobs
            guard.audit_logits(logits_output, ctx)     # pre-sampling
            guard.audit_input_logprobs(...)            # prefill with prompt logprobs
            guard.merge_oov(tokens, ctx, vocab_size)   # OOV backstop
        flags = guard.flags_device_view(bs)            # packed D2H with outputs
    """

    def __init__(
        self,
        max_bs: int,
        device: torch.device | str,
        *,
        flags: torch.Tensor | None = None,
    ) -> None:
        if flags is None:
            self.flags: torch.Tensor | None = torch.zeros(
                (max_bs,), dtype=torch.int32, device=device
            )
        else:
            expected_device = torch.device(device)
            if (
                flags.shape != (max_bs,)
                or flags.dtype != torch.int32
                or not flags.is_contiguous()
                or flags.device.type != expected_device.type
                or (
                    expected_device.index is not None
                    and flags.device.index != expected_device.index
                )
            ):
                raise ValueError(
                    f"NanGuard flags view must be contiguous int32[{max_bs}] on "
                    f"{expected_device}, got {flags.dtype}{tuple(flags.shape)} on "
                    f"{flags.device}"
                )
            self.flags = flags
        self._bs: int = 0
        self._supports_deferred_logits_audit: bool = False

    @classmethod
    def create(
        cls,
        enabled: bool,
        max_bs: int,
        device,
        *,
        flags: torch.Tensor | None = None,
    ) -> NanGuard:
        return cls(max_bs, device, flags=flags) if enabled else _DISABLED

    def enable_deferred_logits_audit(self, enabled: bool = True) -> None:
        """Allow eligible decode logits audits to defer into the sampling kernel."""
        self._supports_deferred_logits_audit = bool(enabled)

    @staticmethod
    def consume_deferred_logits_audit(
        logits_output: LogitsProcessorOutput,
    ) -> tuple[NanGuard, ForwardContext] | None:
        """Claim and clear a deferred logits audit attached to ``logits_output``."""
        pending = logits_output._deferred_nan_audit
        if pending is not None:
            logits_output._deferred_nan_audit = None
        return pending

    def set_batch_size(self, bs: int) -> None:
        """Pin this step's live batch size on the host without launching device work."""
        self._bs = bs

    def clear_flags(self) -> None:
        """Zero the persistent flag buffer on the active stream (graph-safe)."""
        self.flags.zero_()

    def reset(self, bs: int) -> None:
        """Zero the flags and pin this step's batch size."""
        self._bs = bs
        self.flags.zero_()

    def audit_logits(
        self, logits_output: LogitsProcessorOutput, ctx: ForwardContext
    ) -> None:
        """Flag requests with NaN logits, then sanitize the logits.

        Must run before sampling and before grammar vocab masks / logit_bias,
        so their legitimate ``-inf`` entries survive sanitize.

        When deferred-audit mode is enabled for an eligible pure-decode batch,
        auditing and sanitization are handed off to the fused verify-sampling
        kernel; when output logprobs are disabled, that kernel sanitizes its
        internal score buffer without writing back ``next_token_logits`` because
        no downstream consumer reads raw logits after verify.
        """
        logits_output._deferred_nan_audit = None
        logits = logits_output.next_token_logits
        if logits is None:
            if isinstance(logits_output, DeferredLogitsOutput):
                if (
                    self._supports_deferred_logits_audit
                    and ctx.num_extends == 0
                    and ctx.bs > 0
                    and logits_output.input_token_logprobs is None
                    and logits_output.next_token_ids is None
                    and logits_output.vocab_shard is None
                    and logits_output.can_defer_nan_audit(ctx)
                ):
                    logits_output._deferred_nan_audit = (self, ctx)
                    return
                logits_output.materialize()
                logits = logits_output.next_token_logits
            if logits is None or logits.shape[0] == 0:
                return
        elif logits.shape[0] == 0:
            return
        if (
            self._supports_deferred_logits_audit
            and logits.device.type == "npu"
            and logits.dtype in (torch.float32, torch.bfloat16)
            and (
                (logits.ndim == 2 and logits.shape[1] > 0)
                or (logits.ndim == 3 and logits.shape[1] > 0 and logits.shape[2] > 0)
            )
            and logits.stride(-1) == 1
            and ctx.decode_query_indptr is None
            and ctx.num_extends == 0
            and ctx.bs > 0
            and logits_output.input_token_logprobs is None
            and logits_output.next_token_ids is None
            and logits_output.vocab_shard is None
        ):
            plan = logits_output.logits_layout_plan
            width = (
                plan.num_tokens_per_req
                if plan is not None
                else ctx.output_layout.decode_width
            )
            audit_bs = ctx.bs if plan is None else (logits.shape[0] // width)
            if width > 0 and logits.shape[0] == audit_bs * width:
                logits_output._deferred_nan_audit = (self, ctx)
                return
        self._audit_logits_eager(logits_output, ctx)

    def _audit_logits_eager(
        self, logits_output: LogitsProcessorOutput, ctx: ForwardContext
    ) -> None:
        logits = logits_output.next_token_logits
        if logits is None or logits.shape[0] == 0:
            return
        if logits.ndim == 3:
            vocab = logits_output.untransposed_vocab_size
            logits = logits.reshape(logits.shape[0], -1)
            if vocab is not None and vocab < logits.shape[1]:
                logits = logits[:, :vocab].contiguous()
            logits_output.next_token_logits = logits
            logits_output.untransposed_vocab_size = None
        if logits_output.logits_layout_plan is None:
            rows = torch.isnan(logits.amax(dim=-1))
            if ctx.decode_query_indptr is None:
                self._or_per_request(rows, ctx)
            else:
                if ctx.num_extends or ctx.bs == 0:
                    raise ValueError("packed NaN audit requires pure decode requests")
                requests = torch.searchsorted(
                    ctx.decode_query_indptr[1:],
                    torch.arange(rows.numel(), device=rows.device),
                    right=True,
                )
                hits = torch.zeros(ctx.bs, dtype=torch.int32, device=rows.device)
                hits.scatter_add_(
                    0,
                    requests.clamp_max(ctx.bs - 1),
                    (rows & (requests < ctx.bs)).to(torch.int32),
                )
                self.flags[: ctx.bs] |= (hits > 0).to(torch.int32)
        torch.nan_to_num_(
            logits, nan=_NEG_SANITIZED, posinf=_POS_SANITIZED, neginf=_NEG_SANITIZED
        )

    def merge_oov(
        self, output_tokens: torch.Tensor, ctx: ForwardContext, vocab_size: int
    ) -> None:
        """Backstop: flag requests whose sampled ids fall outside [0, vocab).

        Catches corruption past the logits (sampler/verify kernel output) and
        covers DP-sharded steps. Token ids are already rank-synced here.
        """
        self._or_per_request((output_tokens < 0) | (output_tokens >= vocab_size), ctx)

    def audit_input_logprob_targets(
        self,
        targets: torch.Tensor,
        slots: torch.Tensor,
        num_extends: int,
        vocab_size: int,
        value_rows: torch.Tensor | None = None,
    ) -> None:
        """Flag extend requests whose prompt-logprob targets fall outside [0, vocab).

        The targets are prompt token ids read from the device input buffer; the
        ingress already refused prompts that could carry one, so a hit here is
        corruption and terminates the request like a NaN. The caller clamps the
        ids afterwards so the gather cannot fault; the clamped column is never
        returned as a value, the request is aborted. The requests' own token
        ids (``token_ids_logprob_rows``), which the ingress checked the same
        way, are audited here too.
        """
        self._or_per_extend_slot(
            (targets < 0) | (targets >= vocab_size), slots, num_extends, value_rows
        )

    def audit_input_logprobs(
        self,
        logprobs: torch.Tensor,
        slots: torch.Tensor,
        num_extends: int,
        value_rows: torch.Tensor | None = None,
    ) -> None:
        """Flag extend requests with a NaN/Inf prompt logprob, then sanitize in place.

        Sampled rows are audited on their logits (``audit_logits``). For prompt
        rows, audit the gathered logprobs of both the actual next tokens and
        the requested token ids. ``slots`` names the extend request of each
        result row; ``value_rows`` names the result row of each value when
        a row has several (the requested token ids).
        """
        self._or_per_extend_slot(
            ~torch.isfinite(logprobs), slots, num_extends, value_rows
        )
        torch.nan_to_num_(
            logprobs, nan=_NEG_SANITIZED, posinf=_POS_SANITIZED, neginf=_NEG_SANITIZED
        )

    def _or_per_extend_slot(
        self,
        rows: torch.Tensor,
        slots: torch.Tensor,
        num_extends: int,
        value_rows: torch.Tensor | None = None,
    ) -> None:
        """OR a per-row bool vector into the flags of the extend slots it names.

        Extend slots are the leading ``num_extends`` request rows of the batch.
        """
        if value_rows is not None:
            slots = slots[value_rows]
        hits = torch.zeros(num_extends, dtype=torch.int32, device=self.flags.device)
        hits.index_add_(0, slots, rows.to(torch.int32))
        self.flags[:num_extends] |= (hits > 0).to(torch.int32)

    def flags_device_view(self, bs: int) -> torch.Tensor | None:
        """Device slice of this step's flags for packed D2H, or None if disabled."""
        return self.flags[:bs]

    def merge_invalid_drafts(self, invalid: torch.Tensor, num_extends: int) -> None:
        """OR bit-1 invalid-proposal markers into the device flag slice in place."""
        flags = self.flags[: self._bs]
        flags[num_extends:] |= invalid.to(torch.int32) << 1

    @property
    def flags_cpu(self) -> torch.Tensor | None:
        """Async D2H of this step's flags (order with the copy event)."""
        return self.flags[: self._bs].to("cpu", non_blocking=True)

    def flags_with_invalid_drafts(
        self, invalid: torch.Tensor, num_extends: int
    ) -> torch.Tensor:
        """Bit one marks invalid proposals in the existing result flag vector."""
        self.merge_invalid_drafts(invalid, num_extends)
        return self.flags[: self._bs].to("cpu", non_blocking=True)

    def _or_per_request(self, rows: torch.Tensor, ctx: ForwardContext) -> None:
        """OR a per-row bool vector into per-request flags.

        Prefill rows may be omitted; flags always use original request rows.
        """
        ne = ctx.num_extends
        nd = ctx.bs - ne
        layout = ctx.output_layout
        prefill = layout.prefill_slice
        decode_requests = layout.decode_request_slice
        decode_outputs = layout.decode_output_slice
        if layout.num_prefill_outputs:
            self.flags[prefill] |= rows[prefill].to(torch.int32)
        if nd > 0:
            self.flags[decode_requests] |= (
                rows[decode_outputs].view(nd, -1).any(dim=-1).to(torch.int32)
            )


class _DisabledNanGuard(NanGuard):
    """No-op stand-in so call sites need no enabled-checks."""

    def flags_with_invalid_drafts(
        self, invalid: torch.Tensor, num_extends: int
    ) -> torch.Tensor:
        flags = torch.nn.functional.pad(invalid.to(torch.int32) << 1, (num_extends, 0))
        return flags.to("cpu", non_blocking=True)

    def __init__(self) -> None:  # no buffer
        self.flags: torch.Tensor | None = None
        self._bs: int = 0
        self._supports_deferred_logits_audit: bool = False

    def enable_deferred_logits_audit(self, enabled: bool = True) -> None:
        pass

    def set_batch_size(self, bs: int) -> None:
        pass

    def clear_flags(self) -> None:
        pass

    def reset(self, bs: int) -> None:
        pass

    def merge_invalid_drafts(self, invalid: torch.Tensor, num_extends: int) -> None:
        pass

    def flags_device_view(self, bs: int) -> None:
        return None

    def audit_logits(self, logits_output, ctx) -> None:
        pass

    def merge_oov(self, output_tokens, ctx, vocab_size) -> None:
        pass

    def audit_input_logprob_targets(
        self, targets, slots, num_extends, vocab_size, value_rows=None
    ) -> None:
        pass

    def audit_input_logprobs(
        self, logprobs, slots, num_extends, value_rows=None
    ) -> None:
        pass

    @property
    def flags_cpu(self) -> None:
        return None


_DISABLED = _DisabledNanGuard()
