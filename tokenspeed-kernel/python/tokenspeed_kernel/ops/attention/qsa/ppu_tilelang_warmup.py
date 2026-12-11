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

"""Select the PPU TileLang decode variants to warm up before serving."""

from tokenspeed_kernel.workspace import zeroed_state
from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.heuristics import decode_variants
from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.op import (
    TileLangCompileError,
    warmup_variant,
)


def warmup_decode(
    q,
    k,
    v,
    slots,
    *,
    max_batch,
    query_width,
    scale,
    k_scale,
    v_scale,
    sparse_metadata,
    solution,
    override,
):
    from tokenspeed_kernel.ops.attention.qsa import select_qsa_sparse_attention_kernel
    from tokenspeed_kernel.selection import resolve_kernel_override

    forced = resolve_kernel_override("attention", "qsa_sparse_attention", override)
    if forced not in (None, "ppu", "ppu_tilelang_sparse_qsa"):
        return

    for batch, cfg in decode_variants(
        q,
        k,
        slots,
        max_batch=max_batch,
        query_width=query_width,
    ):
        rows = batch * query_width
        probe = q[:rows]
        selected = slots[:rows]
        kernel = select_qsa_sparse_attention_kernel(
            probe,
            k,
            v,
            selected,
            max_seqlen_q=query_width,
            k_scale=k_scale,
            v_scale=v_scale,
            sparse_metadata=sparse_metadata,
            override=override,
            solution=solution,
            scale=scale,
        )
        if kernel.name != "ppu_tilelang_sparse_qsa":
            continue
        try:
            warmup_variant(
                probe,
                k,
                v,
                selected,
                config=cfg,
                scale=scale,
                queries_per_req=query_width,
                batches=batch,
                prefill_metadata=sparse_metadata,
                zeroed_state=zeroed_state,
            )
        except TileLangCompileError:
            if forced is not None:
                raise
