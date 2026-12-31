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

"""PPU routing for grouped scores and streaming block selection."""

from __future__ import annotations

from tokenspeed_kernel_ppu.ops.attention.qsa import topk


def can_group_scores(
    inputs,
    page_size,
    queries_per_request,
    solution,
    override,
    *,
    supports_native,
    resolve_override,
):
    return (
        supports_native()
        and solution in (None, "ppu")
        and resolve_override("attention", "qsa_block_scores", override)
        in (None, "ppu", "ppu_qsa_block_scores")
        and topk.can_use_grouped_scores(
            *inputs, page_size=page_size, queries_per_request=queries_per_request
        )
    )


def _auto_allows_native(solution, override, resolve_override):
    stream = resolve_override("attention", "qsa_block_topk_stream", override)
    if stream is None:
        if solution not in (None, "ppu"):
            return False
    elif stream not in ("ppu", "ppu_qsa_block_topk_stream"):
        return False
    # Explicit scorers and selectors still see logits whenever they fit.
    return all(
        resolve_override("attention", mode, None) is None
        for mode in ("qsa_block_scores", "qsa_block_topk_select")
    )


def stream_blocks(
    inputs,
    *,
    layout,
    block_topk,
    max_partial_bytes,
    enable_pdl,
    solution,
    override,
    select_kernel,
    resolve_override,
    supports_native,
    is_warming_up,
    plan,
    path,
):
    """Return None when the automatic plan should keep the logits path."""
    page_size, queries_per_request, supported_layout = layout
    native = (
        supports_native()
        and (plan is None or _auto_allows_native(solution, override, resolve_override))
        and topk.use_native_topk(
            inputs,
            page_size=page_size,
            block_topk=block_topk,
            max_partial_bytes=max_partial_bytes,
            plan=plan,
            warming=is_warming_up(),
        )
    )
    if not native and path == "logits":
        return None
    query, _, page_table, _, _ = inputs
    row_bytes = page_table.shape[1] * page_size * 4
    fits = native or 0 < row_bytes <= max_partial_bytes
    kernel = select_kernel(
        inputs,
        traits={
            "num_q_heads": query.shape[1],
            "head_dim": query.shape[2],
            "page_size": page_size,
            "block_topk": block_topk,
            "supported_layout": supported_layout,
            "ppu_stream_fits": fits,
        },
        solution=solution,
        override=override,
        features=frozenset({"stream"}),
    )
    kwargs = {}
    if kernel.name == "ppu_qsa_block_topk_stream":
        if not fits or block_topk != 512:
            raise ValueError(
                "PPU QSA streaming requires top-512 and workspace for at least one row"
            )
        kwargs["use_native_prefill"] = native
    return kernel(
        *inputs,
        page_size=page_size,
        block_topk=block_topk,
        queries_per_request=queries_per_request,
        max_partial_bytes=max_partial_bytes,
        enable_pdl=enable_pdl,
        **kwargs,
    )
