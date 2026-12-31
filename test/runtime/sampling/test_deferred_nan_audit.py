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

"""Contract tests for the deferred NaN logits audit hook."""

from __future__ import annotations

import os
import sys

import pytest
import torch

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed.runtime.execution.context import ForwardContext  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.nan_guard import NanGuard  # noqa: E402
from tokenspeed.runtime.execution.output_layout import (  # noqa: E402
    ForwardOutputLayout,
)
from tokenspeed.runtime.layers.logits_processor import (  # noqa: E402
    LogitsProcessorOutput,
)
from tokenspeed.runtime.layers.logits_processor_output import (  # noqa: E402
    DeferredLogitsOutput,
)


def _decode_ctx(bs: int, width: int) -> ForwardContext:
    return ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        input_num_tokens=bs * width,
        forward_mode=ForwardMode.DECODE,
        bs=bs,
        num_extends=0,
        output_layout=ForwardOutputLayout(0, 0, bs, width),
    )


class _DeferrableLogitsOutput(DeferredLogitsOutput):
    """Minimal deferred output whose materialization can be observed."""

    def __init__(self, source: torch.Tensor) -> None:
        super().__init__(next_token_logits=None)
        self._source = source
        self.materialized = False

    def can_defer_nan_audit(self, ctx: ForwardContext) -> bool:
        return True

    def materialize(self) -> None:
        self.materialized = True
        self.next_token_logits = self._source


def test_nan_guard_deferred_hook_and_disabled_semantics_cpu():
    guard = NanGuard.create(True, max_bs=4, device="cpu")
    logits = torch.zeros((4, 16), dtype=torch.bfloat16)
    logits[2, 5] = float("nan")
    logits[3, 7] = float("-inf")
    out = LogitsProcessorOutput(next_token_logits=logits)
    guard.audit_logits(out, _decode_ctx(bs=2, width=2))
    assert NanGuard.consume_deferred_logits_audit(out) is None
    assert guard.flags.tolist() == [0, 1, 0, 0]
    assert torch.isfinite(logits).all()

    # Enabling deferred audit defers eligible DeferredLogitsOutput without
    # materializing it, and consume_deferred_logits_audit returns it once.
    guard.enable_deferred_logits_audit(True)
    ctx = _decode_ctx(bs=2, width=2)
    deferred_src = torch.zeros((4, 16), dtype=torch.bfloat16)
    deferred_src[1, 3] = float("nan")
    deferred = _DeferrableLogitsOutput(deferred_src)
    guard.audit_logits(deferred, ctx)
    assert not deferred.materialized
    assert deferred.next_token_logits is None
    assert NanGuard.consume_deferred_logits_audit(deferred) == (guard, ctx)
    assert NanGuard.consume_deferred_logits_audit(deferred) is None

    # Disabling deferred audit restores eager materialization and auditing.
    guard.enable_deferred_logits_audit(False)
    eager_src = torch.zeros((4, 16), dtype=torch.bfloat16)
    eager_src[0, 1] = float("nan")
    eager = _DeferrableLogitsOutput(eager_src)
    guard.audit_logits(eager, ctx)
    assert eager.materialized
    assert NanGuard.consume_deferred_logits_audit(eager) is None
    assert guard.flags.tolist() == [1, 1, 0, 0]
    assert torch.isfinite(eager_src).all()

    disabled = NanGuard.create(False, max_bs=4, device="cpu")
    disabled.enable_deferred_logits_audit(True)
    bad = torch.full((2, 8), float("nan"), dtype=torch.bfloat16)
    out_dis = LogitsProcessorOutput(next_token_logits=bad)
    disabled.audit_logits(out_dis, _decode_ctx(bs=1, width=2))
    assert NanGuard.consume_deferred_logits_audit(out_dis) is None
    assert disabled.flags_cpu is None and torch.isnan(bad).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
