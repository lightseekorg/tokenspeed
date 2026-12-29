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

"""Fuse proposal bookkeeping without changing the numerical sampling leaves."""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.sampling.draft import CANONICAL_DRAFT_BLOCK as BLOCK
from tokenspeed_kernel.ops.sampling.draft import (
    DraftSampleWorkspace,
)
from tokenspeed_kernel.ops.sampling.triton.gumbel import gumbel_sample_from_pools
from tokenspeed_kernel.ops.sampling.triton.rejection import DRAFT_SAMPLE_OFFSET_SALT
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature


@triton.jit(do_not_specialize=["bs", "pool_rows", "width", "salt", "step"])
def _prepare(
    indices,
    write_indices,
    temperature_pool,
    seed_pool,
    cache_lengths,
    round_offsets,
    indices_i32,
    temperatures,
    offsets,
    seeds,
    bs,
    pool_rows,
    width,
    salt,
    step,
    per_request: tl.constexpr,
    STEPS: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    live = i < bs * STEPS
    request = i % bs
    slot = tl.load(indices + request, live, 0)
    temperature = tl.load(temperature_pool + slot, live, 1.0)
    tl.store(indices_i32 + i, (slot if STEPS == 1 else i).to(tl.int32), live)
    tl.store(temperatures + i, temperature, live)
    if STEPS > 1:
        tl.store(seeds + i, tl.load(seed_pool + slot, live, 0), live)
        if per_request:
            value = (
                tl.load(round_offsets + request, live, 0).to(tl.int64) + step + i // bs
            )
            value = tl.where(slot == 0, 0, value)
        else:
            position = tl.load(cache_lengths + slot, live, 0).to(tl.int64)
            value = position * width + salt + step + i // bs
        tl.store(offsets + i, value, live)
    elif per_request:
        tl.store(offsets + i, 0, i == 0)
        dst = tl.load(write_indices + i, live, 0)
        value = tl.load(round_offsets + i, live, 0).to(tl.int64) + step
        tl.store(offsets + dst, value, live)
    else:
        mask = i < pool_rows
        position = tl.load(cache_lengths + i, mask, 0).to(tl.int64)
        tl.store(offsets + i, position * width + salt + step, mask)


@triton.jit
def _finite_partials(q, partials, V: tl.constexpr, P: tl.constexpr, B: tl.constexpr):
    row, block = tl.program_id(0).to(tl.int64), tl.program_id(1)
    col = block * B + tl.arange(0, B)
    value = tl.load(q + row * V + col, col < V, 0.0)
    invalid = (value != value) | (tl.abs(value) == float("inf"))
    bad = tl.sum(invalid.to(tl.int32), axis=0) > 0
    tl.store(partials + row * P + block, bad.to(tl.int32))


@triton.jit(do_not_specialize=["pool_stride", "step_stride", "step", "bs"])
def _record_q(
    q,
    partials,
    canonical,
    indices,
    write_indices,
    top_k,
    inverse_map,
    output,
    bs,
    V: tl.constexpr,
    V_RECORD: tl.constexpr,
    P: tl.constexpr,
    PP: tl.constexpr,
    pool_stride,
    step_stride,
    step,
    sentinel: tl.constexpr,
    B: tl.constexpr,
):
    row, block = tl.program_id(0).to(tl.int64), tl.program_id(1)
    col = block * B + tl.arange(0, B)
    mask = col < V_RECORD
    if inverse_map is None:
        draft_col = col
        mapped = mask
    else:
        draft_col = tl.load(inverse_map + col, mask, -1)
        mapped = mask & (draft_col >= 0)
    flags = tl.arange(0, PP)
    invalid = tl.sum(tl.load(partials + row * P + flags, flags < P, 0), axis=0) > 0
    request = row % bs
    slot = tl.load(indices + request)
    greedy = tl.load(top_k + slot) == 1
    best = tl.maximum(tl.load(canonical + row).to(tl.int64), 0)
    value = tl.load(q + row * V + draft_col, mapped, 0.0)
    value = tl.where(greedy, (draft_col == best).to(tl.float32), value)
    value = tl.where(mapped, tl.where(invalid, sentinel, value), 0.0)
    dst = tl.load(write_indices + request).to(tl.int64)
    tl.store(
        output
        + dst * pool_stride
        + (step + row // bs).to(tl.int64) * step_stride
        + col,
        value,
        mask,
    )


@triton.jit(do_not_specialize=["bs", "rows", "out_stride", "out_step_stride"])
def _finish_tokens(
    sampled,
    canonical,
    indices,
    top_k,
    output,
    bs,
    rows,
    out_stride,
    out_step_stride,
    V: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0) * B + tl.arange(0, B)
    mask = row < rows
    request = row % bs
    slot = tl.load(indices + request, mask, 0)
    greedy = tl.load(top_k + slot, mask, 0) == 1
    best = tl.maximum(tl.load(canonical + row, mask, 0).to(tl.int64), 0)
    drawn = tl.load(sampled + row, mask, 0)
    drawn = tl.minimum(tl.maximum(drawn, 0), V - 1)
    tl.store(
        output
        + request.to(tl.int64) * out_stride
        + (row // bs).to(tl.int64) * out_step_stride,
        tl.where(greedy, best, drawn),
        mask,
    )


@register_kernel(
    "sampling",
    "draft_sample_and_record",
    name="triton_canonical_draft_sample_and_record",
    solution="triton",
    priority=Priority.PORTABLE,
    features={"canonical_probability"},
    traits={"probability_order": frozenset({"canonical"})},
    signatures=frozenset(
        format_signature(
            logits=dense_tensor_format(dtype), q=dense_tensor_format(torch.float32)
        )
        for dtype in (torch.float16, torch.bfloat16, torch.float32)
    ),
)
def triton_canonical_draft_sample_and_record(
    logits,
    slots,
    write_slots,
    temperature,
    top_k,
    seed,
    valid_cache_lengths,
    round_offsets,
    q,
    workspace: DraftSampleWorkspace,
    *,
    step,
    offset_scale,
    sentinel,
    inverse_vocab_map,
    bias,
    out,
    next_embedding,
):
    # Preserve the exact softmax/Gumbel/argmax leaves and RNG stream. Only
    # parameter preparation, invalid-row detection and the pool write fuse.
    from tokenspeed_kernel.ops.sampling import argmax

    if current_platform().is_amd and logits.ndim == 3:
        # ROCm softmax can change rounding with the flattened row count.
        # Keep every leaf's original per-position shape and RNG offsets.
        for position in range(logits.shape[0]):
            triton_canonical_draft_sample_and_record(
                logits[position],
                slots,
                write_slots,
                temperature,
                top_k,
                seed,
                valid_cache_lengths,
                round_offsets,
                q,
                workspace,
                step=step + position,
                offset_scale=offset_scale,
                sentinel=sentinel,
                inverse_vocab_map=inverse_vocab_map,
                bias=None if bias is None else bias[position],
                out=out[:, position],
                next_embedding=None,
            )
        return out

    scratch = workspace.canonical
    assert scratch is not None
    if bias is not None:
        logits = logits + bias.to(logits.dtype)
    bs = logits.shape[-2]
    steps = 1 if logits.ndim == 2 else logits.shape[0]
    logits = logits.reshape(-1, logits.shape[-1]).contiguous()
    rows, vocab = logits.shape
    tiles = scratch.finite_partials.shape[1]
    pool_rows = valid_cache_lengths.numel()
    _prepare[(triton.cdiv(max(rows, pool_rows), 128),)](
        slots,
        write_slots,
        temperature,
        seed,
        valid_cache_lengths,
        round_offsets if round_offsets is not None else valid_cache_lengths,
        scratch.slots_i32,
        scratch.temperatures,
        scratch.offsets,
        scratch.seeds,
        bs,
        pool_rows,
        offset_scale,
        DRAFT_SAMPLE_OFFSET_SALT,
        step,
        round_offsets is not None,
        steps,
        128,
    )
    if current_platform().is_nvidia:
        from tokenspeed_kernel.ops.sampling.flashinfer import softmax_batch_invariant

        probabilities = softmax_batch_invariant(
            logits, temperature=scratch.temperatures[:rows, None]
        )
    else:
        # Center and scale in place on one private FP32 copy so non-NVIDIA
        # (ROCm) paths do not hold multiple full [rows, vocab] temporaries.
        work = logits.to(dtype=torch.float32, copy=True)
        row_max_f = work.amax(dim=-1, keepdim=True)
        row_max_f.masked_fill_(~torch.isfinite(row_max_f), 0.0)
        work.sub_(row_max_f)
        work.div_(scratch.temperatures[:rows, None])
        probabilities = torch.softmax(work, -1)
    canonical = argmax(logits)
    row_max = (
        logits.gather(1, canonical.long().clamp_min(0)[:, None])
        .squeeze(1)
        .to(torch.float32)
        .contiguous()
    )
    _finite_partials[(rows, tiles)](
        probabilities, scratch.finite_partials, vocab, tiles, BLOCK, num_warps=4
    )
    _record_q[(rows, triton.cdiv(q.shape[2], BLOCK))](
        probabilities,
        scratch.finite_partials,
        canonical,
        slots,
        write_slots,
        top_k,
        inverse_vocab_map,
        q,
        bs,
        vocab,
        q.shape[2],
        tiles,
        triton.next_power_of_2(tiles),
        q.stride(0),
        q.stride(1),
        step,
        sentinel,
        BLOCK,
        num_warps=4,
    )
    sampled = gumbel_sample_from_pools(
        logits,
        scratch.slots_i32[:rows],
        temperature if steps == 1 else scratch.temperatures,
        seed if steps == 1 else scratch.seeds,
        scratch.offsets,
        scratch.local_ids[:rows],
        scratch.local_scores[:rows],
        scratch.tokens[:rows],
        row_max=row_max,
    )
    _finish_tokens[(triton.cdiv(rows, 128),)](
        sampled,
        canonical,
        slots,
        top_k,
        out,
        bs,
        rows,
        out.stride(0),
        0 if out.ndim == 1 else out.stride(1),
        vocab,
        128,
    )
    if next_embedding is not None:
        from tokenspeed_kernel.ops.sampling.triton.draft import gather_draft_embedding

        table, latent = next_embedding
        gather_draft_embedding(table, out, latent)
    return out
