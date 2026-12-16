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

"""Pure startup facts for the numerical operations a decode can execute."""

from __future__ import annotations

from tokenspeed_kernel.selection import resolve_kernel_override


class ModelDecodeNumerics:
    """A model-owned decode operation outside the attention backend tree."""

    def ready_decode_numerical_facts(self) -> tuple[tuple[str, object], ...]:
        raise NotImplementedError


def kernel_choice(
    family: str, operation: str, solution: str | None
) -> tuple[str, str | None]:
    """Snapshot dispatch precedence without selecting or launching a kernel."""
    override = resolve_kernel_override(family, operation, None)
    key = operation if family == "attention" else f"{family}/{operation}"
    return key, f"override:{override}" if override is not None else solution


def collect_model_decode_numerics(
    model, *, dtype, cache_target, max_bs
) -> tuple[tuple[str, object], ...]:
    """Collect actual modules; no weights or request tensors are read."""
    from tokenspeed.runtime.layers.paged_attention import PagedAttention

    facts = []
    for name, module in model.named_modules():
        if isinstance(module, PagedAttention):
            facts.append(
                (
                    name,
                    module.ready_decode_prologue_choices(
                        dtype=dtype, target=cache_target(module.layer_id), max_bs=max_bs
                    ),
                )
            )
        elif isinstance(module, ModelDecodeNumerics):
            facts.append((name, module.ready_decode_numerical_facts()))
    return tuple(facts)
