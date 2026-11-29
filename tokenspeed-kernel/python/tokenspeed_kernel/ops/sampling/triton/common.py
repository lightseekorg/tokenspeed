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

"""Triton sampling helper kernels."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import pdl_enabled

# Top-k value meaning "no top-k cutoff", as the sampling pools store it. The
# runtime's sampling parameters rewrite top_k = -1 to this value.
TOP_K_DISABLED = 1 << 30


@triton.jit
def _rejection_uniform(seed, position, attempt, vocab_ids):
    """Keep the first draw; give each rejection retry a separate Philox counter."""
    attempt = (tl.full((), 0, tl.uint32) + attempt).to(tl.uint32)
    if attempt == 0:
        # Preserve the unfiltered sampler's stream and existing first draws.
        uniform = tl.rand(tl.randint(seed, position), vocab_ids)
    else:
        # Reserve nonzero counter[3] for target rejection retries. The ordinary,
        # draft and verify tl.rand/tl.randint streams leave counter[2:4] zero.
        # Separate position, vocabulary ID and attempt instead of adding them;
        # use the original 64-bit seed rather than a compressed position seed.
        position_bits = position.to(tl.uint64)
        bits, _, _, _ = tl.philox(
            seed,
            position_bits.to(tl.uint32),
            (position_bits >> 32).to(tl.uint32),
            vocab_ids.to(tl.uint32),
            attempt,
        )
        uniform = tl.uint_to_uniform_float(bits)
    return tl.maximum(uniform, 1.0e-7)


@triton.jit(do_not_specialize_on_alignment=["index_ptr"])
def _gather_and_expand_scalars_kernel(
    index_ptr,
    temperature_ptr,
    top_k_ptr,
    top_p_ptr,
    min_p_ptr,
    seed_ptr,
    offsets_ptr,
    out_temperature_ptr,
    out_top_k_ptr,
    out_top_p_ptr,
    out_min_p_ptr,
    out_seed_ptr,
    out_offsets_ptr,
    n: tl.constexpr,
    N_BLOCK: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    # PDL: wait for producer (e.g., penalty kernel writing into pools) to drain.
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    bi = tl.program_id(0)
    idx = tl.load(index_ptr + bi)

    t = tl.load(temperature_ptr + idx)
    k = tl.load(top_k_ptr + idx)
    p = tl.load(top_p_ptr + idx)
    if min_p_ptr is not None:
        mp = tl.load(min_p_ptr + idx)
    if seed_ptr is not None:
        s = tl.load(seed_ptr + idx)
    if offsets_ptr is not None:
        # Cast int32 valid_cache_lengths to int64 for flashinfer's offset arg.
        o = tl.load(offsets_ptr + idx).to(tl.int64)

    n_off = tl.arange(0, N_BLOCK)
    mask = n_off < n
    base = bi * n

    tl.store(out_temperature_ptr + base + n_off, t, mask=mask)
    tl.store(out_top_k_ptr + base + n_off, k, mask=mask)
    tl.store(out_top_p_ptr + base + n_off, p, mask=mask)
    if out_min_p_ptr is not None:
        tl.store(out_min_p_ptr + base + n_off, mp, mask=mask)
    if out_seed_ptr is not None:
        tl.store(out_seed_ptr + base + n_off, s, mask=mask)
    if out_offsets_ptr is not None:
        tl.store(out_offsets_ptr + base + n_off, o, mask=mask)

    # PDL: signal that dependents (e.g., flashinfer softmax) can begin preamble.
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def gather_and_expand_scalars(
    index: torch.Tensor,
    *,
    temperature: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    min_p: torch.Tensor | None = None,
    seed: torch.Tensor | None = None,
    offsets: torch.Tensor | None = None,
    n: int = 1,
    enable_pdl: bool | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Fused gather-and-broadcast for per-request sampling scalars.

    Replaces the pattern ``index_select(pool, index)`` followed by
    ``repeat_interleave(..., n)`` across up to six streams with one Triton
    launch. ``offsets`` (int32) is cast to int64 inside the kernel.

    Optional streams (min_p, seed, offsets) pass through as ``None`` — Triton
    specializes the kernel on pointer-None-ness at JIT time and the gated
    load/store paths are dead-code-eliminated.

    Args:
        ...
        enable_pdl: whether to use Programmatic Dependent Launch. ``None`` uses
            the global platform default. Lets downstream flashinfer
            softmax/renorm kernels start their preamble while our writes drain.

    Returns ``(temperatures, top_ks, top_ps, min_ps_or_None, seeds_or_None,
    offsets_or_None)``, each shape ``[bs * n]`` (or ``None`` when the
    corresponding pool was omitted).
    """
    enable_pdl = pdl_enabled() if enable_pdl is None else enable_pdl
    bs = index.size(0)
    total = bs * n
    device = index.device

    out_temperature = torch.empty(total, dtype=temperature.dtype, device=device)
    out_top_k = torch.empty(total, dtype=top_k.dtype, device=device)
    out_top_p = torch.empty(total, dtype=top_p.dtype, device=device)
    out_min_p = (
        torch.empty(total, dtype=min_p.dtype, device=device)
        if min_p is not None
        else None
    )
    out_seed = (
        torch.empty(total, dtype=seed.dtype, device=device)
        if seed is not None
        else None
    )
    out_offsets = (
        torch.empty(total, dtype=torch.int64, device=device)
        if offsets is not None
        else None
    )

    if bs == 0:
        return (
            out_temperature,
            out_top_k,
            out_top_p,
            out_min_p,
            out_seed,
            out_offsets,
        )

    extra_kwargs = {"launch_pdl": True} if enable_pdl else {}
    _gather_and_expand_scalars_kernel[(bs,)](
        index,
        temperature,
        top_k,
        top_p,
        min_p,
        seed,
        offsets,
        out_temperature,
        out_top_k,
        out_top_p,
        out_min_p,
        out_seed,
        out_offsets,
        n=n,
        N_BLOCK=triton.next_power_of_2(max(n, 1)),
        ENABLE_PDL=enable_pdl,
        num_warps=1,
        **extra_kwargs,
    )

    return out_temperature, out_top_k, out_top_p, out_min_p, out_seed, out_offsets


def check_draft_q_inputs(
    *,
    fn_name: str,
    rows: int,
    num_tokens_per_req: int,
    req_pool_indices: torch.Tensor,
    candidates: torch.Tensor,
    q: torch.Tensor,
    q_ids: torch.Tensor,
    slot: torch.Tensor,
    pos: torch.Tensor,
    row_accept: torch.Tensor,
    row_token: torch.Tensor,
) -> int:
    """Validate the draft-q and per-row output arguments of a verify kernel.

    Args:
        fn_name: The calling kernel's name, for error messages.
        rows: Verify rows of the call (requests times window width).
        num_tokens_per_req: Verify window width ``N``.
        req_pool_indices: ``[bs]`` int32 pool slot of each request.
        candidates: ``[bs, N]`` int32 verify window.
        q: ``[pool, S, K]`` fp32 recorded draft probabilities.
        q_ids: ``[pool, S, K]`` int32 their token ids.
        slot: ``[pool, >= N]`` int32 q row of each window node.
        pos: ``[pool, >= N]`` int32 lane of each window node in that row.
        row_accept: ``[rows]`` int32 output.
        row_token: ``[rows]`` int32 output.

    Returns:
        The number of candidates per recorded q row.

    Raises:
        ValueError: An argument has the wrong shape, dtype, layout or device.
    """
    if candidates.ndim != 2:
        raise ValueError(f"{fn_name}: candidates must be 2D, got {candidates.ndim}D")
    bs = candidates.shape[0]
    if num_tokens_per_req < 1 or candidates.shape[1] != num_tokens_per_req:
        raise ValueError(
            f"{fn_name}: candidates width {candidates.shape[1]} must equal "
            f"num_tokens_per_req {num_tokens_per_req} >= 1"
        )
    if rows != bs * num_tokens_per_req:
        raise ValueError(
            f"{fn_name}: logits rows {rows} must be {bs} requests x "
            f"{num_tokens_per_req} tokens"
        )
    if req_pool_indices.shape != (bs,):
        raise ValueError(
            f"{fn_name}: req_pool_indices shape {tuple(req_pool_indices.shape)} "
            f"must be {(bs,)}"
        )
    if q.ndim != 3 or q_ids.shape != q.shape:
        raise ValueError(
            f"{fn_name}: q and q_ids must be matching [pool, S, K] tensors, got "
            f"{tuple(q.shape)} and {tuple(q_ids.shape)}"
        )
    if q.stride() != q_ids.stride() or q.stride(2) != 1:
        raise ValueError(
            f"{fn_name}: q and q_ids need equal strides and a contiguous "
            "candidate dimension"
        )
    if (
        slot.ndim != 2
        or slot.shape[1] < num_tokens_per_req
        or pos.shape != slot.shape
        or pos.stride() != slot.stride()
        or slot.stride(1) != 1
    ):
        raise ValueError(
            f"{fn_name}: slot and pos must be matching [pool, >= "
            f"{num_tokens_per_req}] tensors with contiguous rows, got "
            f"{tuple(slot.shape)} and {tuple(pos.shape)}"
        )
    if row_accept.shape != (rows,) or row_token.shape != (rows,):
        raise ValueError(
            f"{fn_name}: row_accept and row_token must be [{rows}], got "
            f"{tuple(row_accept.shape)} and {tuple(row_token.shape)}"
        )
    for name, tensor, dtype in (
        ("req_pool_indices", req_pool_indices, torch.int32),
        ("candidates", candidates, torch.int32),
        ("q", q, torch.float32),
        ("q_ids", q_ids, torch.int32),
        ("slot", slot, torch.int32),
        ("pos", pos, torch.int32),
        ("row_accept", row_accept, torch.int32),
        ("row_token", row_token, torch.int32),
    ):
        if tensor.dtype != dtype:
            raise ValueError(f"{fn_name}: {name} must be {dtype}, got {tensor.dtype}")
        if tensor.device.type != "cuda":
            raise ValueError(f"{fn_name}: {name} must be CUDA")
    return q.shape[2]
