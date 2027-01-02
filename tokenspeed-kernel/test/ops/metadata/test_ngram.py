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

import pytest
import torch
from tokenspeed_kernel.ops.metadata.ngram import NGramHashParams, prepare_ngram_inputs


def hash_params(device):
    from tokenspeed_kernel.ops.metadata.ngram import engram_hash_reciprocals

    primes = torch.tensor([101, 103, 107, 109, 113, 127] * 2, device=device).reshape(
        2, 3, 2
    )
    return NGramHashParams(
        torch.arange(128, device=device).flip(0),
        primes,
        engram_hash_reciprocals(primes),
        primes.flatten(1).cumsum(-1) - primes.flatten(1),
        # The second layer exercises 64-bit products beyond exact FP64 integers.
        torch.tensor(
            [[13, 17, 23, 29], [2**53 + 1, 2**54 - 1, 2**55 - 3, 43]], device=device
        ),
        2,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda", "npu"])
@pytest.mark.parametrize(
    "bs,max_length",
    [(1, 1), (16, 1), (16, 4), (16, 256), (128, 3), (3, 2731), (5000, 3)],
)
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("uniform", [False, True])
def test_ngram_preparation(bs, max_length, graph, device, uniform):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if device == "npu":
        pytest.importorskip("torch_npu")
        if not torch.npu.is_available():
            pytest.skip("requires an NPU")
    if graph and device == "cpu":
        pytest.skip("requires a device graph")
    generator = torch.Generator().manual_seed(1043317292)
    width, vocab, pool = 3, 128, bs + 3
    slots = torch.randperm(pool, generator=generator)[:bs]
    lengths = torch.randint(
        0, max_length + 1, (bs,), generator=generator, dtype=torch.int32
    )
    lengths[0] = max_length
    if uniform:
        lengths.fill_(max_length)
    total = int(lengths.sum())
    capacity = total + 137
    snapshots = torch.randint(-3, vocab + 3, (bs, width + 1), generator=generator)
    positions = torch.full((bs,), 100, dtype=torch.int64)
    reset = torch.arange(bs) % 3 == 0
    needs_seed = torch.arange(pool) % 2 == 0
    cache = torch.full((pool,), 200, dtype=torch.int32)
    for row, slot in enumerate(slots):
        if reset[row] or needs_seed[slot]:
            cache[slot] = 100 + row % 2
    tail = torch.randint(-3, vocab + 3, (pool, width), generator=generator)
    ids = torch.randint(
        -3, vocab + 3, (capacity,), generator=generator, dtype=torch.int32
    )
    previous = torch.full((capacity, width), 777, dtype=torch.int64)
    mask = torch.ones(capacity, dtype=torch.bool)
    inputs = [
        snapshots,
        positions,
        reset,
        slots,
        cache,
        lengths.cumsum(0),
        tail,
        needs_seed,
        ids[:total] if uniform else ids,
        previous,
        mask,
    ]
    gpu = [t.to(device).clone() for t in inputs]
    prefix = torch.empty((bs, 3), dtype=torch.int64, device=device)
    hashes = torch.empty((capacity, 2, 6), dtype=torch.int64, device=device)
    expected_prefix = torch.empty((bs, 3), dtype=torch.int64)
    params = hash_params(device)
    expected_previous = torch.full_like(previous, -1)
    expected_mask = torch.zeros_like(mask)
    start = 0
    for row, slot in enumerate(slots.tolist()):
        seed = bool(reset[row] or needs_seed[slot])
        delta = int(cache[slot] - positions[row])
        initial = [
            (
                int(snapshots[row, min(max(d - delta, 0), width)])
                if seed
                else int(tail[slot, d - 1])
            )
            for d in range(1, width + 1)
        ]
        initial = [v if 0 <= v < vocab else -1 for v in initial]
        expected_prefix[row] = torch.tensor(initial)
        for local in range(int(lengths[row])):
            values = [
                int(ids[start + local - d]) if local >= d else initial[d - local - 1]
                for d in range(1, width + 1)
            ]
            expected_previous[start + local] = torch.tensor(
                [v if 0 <= v < vocab else -1 for v in values]
            )
            expected_mask[start + local] = 0 <= ids[start + local] < vocab
        start += int(lengths[row])
    uniform_length = max_length if uniform else 0
    bounded = torch.empty_like(gpu[8][:total])
    prepare_ngram_inputs(
        *gpu, prefix, hashes, total, vocab, uniform_length, params, bounded_ids=bounded
    )
    if graph:
        # Capture different token IDs so replay must read the refreshed inputs.
        gpu[8].fill_(-1)
        backend = torch.npu if device == "npu" else torch.cuda
        capture = backend.NPUGraph() if device == "npu" else backend.CUDAGraph()
        with backend.graph(capture):
            prepare_ngram_inputs(
                *gpu,
                prefix,
                hashes,
                total,
                vocab,
                uniform_length,
                params,
                bounded_ids=bounded,
            )
        for target, source in zip(gpu, inputs):
            target.copy_(source)
        hashes.fill_(-1)
        prefix.fill_(-2)
        bounded.fill_(-3)
        capture.replay()
    for actual, expected in [
        (bounded, ids[:total].clamp(0, vocab - 1)),
        (gpu[8], inputs[8]),
        (gpu[6], tail),
        (gpu[7], needs_seed),
        (prefix, expected_prefix),
        (hashes, hash_params("cpu").hash(ids, expected_previous, expected_mask)),
        (gpu[9], expected_previous),
        (gpu[10], expected_mask),
    ]:
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("num_extends", [0, 2, 4])
@pytest.mark.parametrize("repeat", [1, 1250])
def test_commit_ngram_independent_reference(graph, num_extends, device, repeat):
    from tokenspeed_kernel.ops.metadata.ngram import commit_ngram_inputs

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    if graph and device == "cpu":
        pytest.skip("CUDA graph")
    bs, capacity, pool = 4 * repeat, 10 * repeat, 5 * repeat
    num_extends *= repeat
    lengths = torch.tensor([3, 2, 4, 1] * repeat, dtype=torch.int32, device=device)
    slots = (
        torch.arange(repeat, device=device)[:, None] * 5
        + torch.tensor([3, 0, 1, 4], device=device)
    ).flatten()
    slots[3::4] = pool - 1
    accepted = torch.tensor([0, 1, 2, 0] * repeat, dtype=torch.int32, device=device)
    ids = torch.arange(capacity, dtype=torch.int32, device=device)
    previous = torch.arange(capacity * 3, dtype=torch.int64, device=device).reshape(
        capacity, 3
    )
    mask = ids % 2 == 0
    tail = torch.full((pool, 3), 91, device=device, dtype=torch.int64)
    prefix = torch.arange(bs * 3, dtype=torch.int64, device=device).reshape(bs, 3)
    needs_seed = torch.ones(pool, dtype=torch.bool, device=device)
    cache = torch.arange(pool, dtype=torch.int32, device=device)

    def invoke():
        commit_ngram_inputs(
            slots,
            lengths,
            accepted,
            ids,
            previous,
            mask,
            prefix,
            tail,
            needs_seed,
            cache,
            num_extends,
            pool - 1,
        )

    invoke()
    if graph:
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture):
            invoke()
    for shift in [0, 100]:
        ids.copy_(torch.arange(capacity, device=device) + shift)
        tail.fill_(91)
        cache.copy_(torch.arange(pool, dtype=torch.int32, device=device))
        ref_tail, ref_cache = tail.cpu().clone(), cache.cpu().clone()
        ref_ids, ref_mask, ref_previous, ref_prefix = (
            t.cpu() for t in (ids, mask, previous, prefix)
        )
        pos = 0
        for i, (slot, length, count) in enumerate(
            zip(slots.tolist(), lengths.tolist(), accepted.tolist())
        ):
            delta = length if i < num_extends else count
            if slot != pool - 1:
                if delta:
                    last = pos + delta - 1
                    ref_tail[slot, 0] = (
                        int(ref_ids[last]) if bool(ref_mask[last]) else -1
                    )
                    ref_tail[slot, 1:] = ref_previous[last, :2]
                else:
                    ref_tail[slot] = ref_prefix[i]
                ref_cache[slot] += delta
            pos += length
        capture.replay() if graph else invoke()
        torch.testing.assert_close(tail.cpu(), ref_tail, rtol=0, atol=0)
        torch.testing.assert_close(cache.cpu(), ref_cache, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("bs", [0, 2])
def test_empty_input_seeds_only_on_commit(device, bs):
    from tokenspeed_kernel.ops.metadata.ngram import commit_ngram_inputs

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    slots = torch.arange(bs, device=device)
    lengths = torch.zeros(bs, dtype=torch.int32, device=device)
    snapshots = torch.arange(bs * 4, device=device).reshape(bs, 4)
    positions = torch.zeros(bs, dtype=torch.int64, device=device)
    reset = torch.zeros_like(positions)
    cache = torch.zeros(bs + 1, dtype=torch.int32, device=device)
    tail = torch.full((bs + 1, 3), 91, dtype=torch.int64, device=device)
    needs_seed = torch.ones(bs + 1, dtype=torch.bool, device=device)
    ids = torch.empty(0, dtype=torch.int32, device=device)
    previous = torch.empty((0, 3), dtype=torch.int64, device=device)
    mask = torch.empty(0, dtype=torch.bool, device=device)
    prefix = torch.empty((bs, 3), dtype=torch.int64, device=device)
    hashes = torch.empty((0, 2, 6), dtype=torch.int64, device=device)
    prepare_ngram_inputs(
        snapshots,
        positions,
        reset,
        slots,
        cache,
        lengths.cumsum(0),
        tail,
        needs_seed,
        ids,
        previous,
        mask,
        prefix,
        hashes,
        0,
        128,
        0,
        hash_params(device),
    )
    assert (tail == 91).all() and needs_seed.all()
    commit_ngram_inputs(
        slots,
        lengths,
        lengths,
        ids,
        previous,
        mask,
        prefix,
        tail,
        needs_seed,
        cache,
        0,
        bs,
    )
    torch.testing.assert_close(tail[:bs], snapshots[:, 1:])
    assert not needs_seed[:bs].any()
    assert needs_seed[bs] and (tail[bs] == 91).all()
    assert (cache == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_exact_remainder_at_uint64_boundaries():
    import random

    from tokenspeed_kernel._triton import tl, triton
    from tokenspeed_kernel.ops.metadata.ngram import (
        _engram_remainder,
        engram_hash_reciprocals,
    )

    @triton.jit
    def run(values, primes, reciprocals, out, size: tl.constexpr):
        row = tl.program_id(0) * 128 + tl.arange(0, 128)
        value = tl.load(values + row, row < size, other=0).to(tl.uint64)
        prime = tl.load(primes + row, row < size, other=2).to(tl.uint64)
        reciprocal = tl.load(reciprocals + row, row < size, other=0).to(tl.uint64)
        tl.store(out + row, _engram_remainder(value, prime, reciprocal), row < size)

    rng = random.Random(1043317292)
    values, moduli = [], []
    for prime in [2, 3, 5, 101, 16000057, 2147483647, 9223372036854775783]:
        largest_multiple = ((1 << 64) - 1) // prime * prime
        points = [
            0,
            1,
            prime - 1,
            prime,
            prime + 1,
            (1 << 63) - 1,
            1 << 63,
            (1 << 64) - 1,
            largest_multiple - 1,
            largest_multiple,
        ]
        points += [rng.getrandbits(64) for _ in range(2048)]
        values.extend(points)
        moduli.extend([prime] * len(points))
    # Signed storage preserves every uint64 bit pattern on the host and GPU.
    inputs = torch.tensor(
        [v if v < (1 << 63) else v - (1 << 64) for v in values],
        dtype=torch.int64,
        device="cuda",
    )
    primes = torch.tensor(moduli, dtype=torch.int64, device="cuda")
    reciprocals = engram_hash_reciprocals(primes)
    output = torch.empty_like(inputs)
    run[(triton.cdiv(len(values), 128),)](
        inputs, primes, reciprocals, output, len(values)
    )
    assert output.cpu().tolist() == [v % p for v, p in zip(values, moduli)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm")
@pytest.mark.parametrize("capacity", [512, 1024, 4096])
def test_ngram_batch_shapes_reuse_compilation(capacity):
    from tokenspeed_kernel.ops.metadata import ngram
    from utils import assert_no_triton_compile

    params = hash_params("cuda")
    pool = 33
    seed = torch.zeros(32 * 7, dtype=torch.int64, device="cuda")
    slots = torch.arange(32, device="cuda")
    cache = torch.zeros(pool, dtype=torch.int32, device="cuda")
    tail = torch.full((pool, 3), -1, dtype=torch.int64, device="cuda")
    needs_seed = torch.ones(pool, dtype=torch.bool, device="cuda")
    ids = torch.ones(capacity, dtype=torch.int32, device="cuda")
    previous = torch.empty((capacity, 3), dtype=torch.int64, device="cuda")
    mask = torch.empty(capacity, dtype=torch.bool, device="cuda")
    prefix = torch.empty((32, 3), dtype=torch.int64, device="cuda")
    hashes = torch.empty((capacity, 2, 6), dtype=torch.int64, device="cuda")

    def run(bs, width, num_extends, extent, uniform):
        cache.zero_()
        lengths = torch.full((bs,), width, dtype=torch.int32, device="cuda")
        if not uniform:
            lengths[0] = 0
        total = (bs if uniform else bs - 1) * width
        # Like the runtime, pack the seed views into one buffer: their offsets,
        # and so their alignment, change with the batch size.
        seed.zero_()
        seed[bs * 5 : bs * 6] = 1
        seed[bs * 6 : bs * 7] = lengths.cumsum(0)
        prepare_ngram_inputs(
            seed[: bs * 4].view(bs, 4),
            seed[bs * 4 : bs * 5],
            seed[bs * 5 : bs * 6],
            slots[:bs],
            cache,
            seed[bs * 6 : bs * 7],
            tail,
            needs_seed,
            ids,
            previous[:extent],
            mask[:extent],
            prefix[:bs],
            hashes[:extent],
            total,
            128,
            width if uniform else 0,
            params,
        )
        ngram.commit_ngram_inputs(
            slots[:bs],
            lengths,
            lengths,
            ids,
            previous[:extent],
            mask[:extent],
            prefix[:bs],
            tail,
            needs_seed,
            cache,
            num_extends,
            pool - 1,
        )
        torch.testing.assert_close(cache[:bs], lengths, rtol=0, atol=0)

    # Each capacity stays in one preparation tile bucket and the commit uses a
    # fixed tile. Request counts, uniform or ragged lengths and seed offsets
    # must not specialize.
    run(17, 1, 0, capacity, True)
    with assert_no_triton_compile(ngram._prepare_ngram_hash):
        with assert_no_triton_compile(ngram._commit_ngram):
            for bs, width, num_extends, trim in (
                (18, 3, 1, 1),
                (24, 4, 16, 3),
                (31, 5, 31, 5),
                (32, 16, 0, 0),
            ):
                for uniform in (False, True):
                    run(bs, width, num_extends, capacity - trim, uniform)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm")
@pytest.mark.parametrize("ids_dtype", (torch.int32, torch.int64))
@pytest.mark.parametrize("lengths_dtype", (torch.int32, torch.int64))
def test_ngram_kernels_fit_the_default_stack(ids_dtype, lengths_dtype):
    """Spilling past the stack reserves extra memory on every SM at first use."""
    from tokenspeed_kernel.ops.metadata import ngram
    from utils import compiled_kernels

    small = hash_params("cuda")
    primes = small.primes.repeat_interleave(4, dim=-1)
    params = NGramHashParams(
        small.token_map,
        primes,
        small.reciprocals.repeat_interleave(4, dim=-1),
        primes.flatten(1).cumsum(-1) - primes.flatten(1),
        small.multipliers,
        small.pad_id,
    )
    # Cover each commit request bucket, multi-program commits, and every
    # preparation tile size, including empty requests and padded token rows.
    batches = [1 << i for i in range(11)] + [1025, 3000]
    for bs in batches:
        for capacity in (max(bs, 512), max(bs, 1024), max(bs, 4096)):
            for uniform in (False, True):
                slots = torch.arange(bs, device="cuda")
                lengths = torch.ones(bs, dtype=lengths_dtype, device="cuda")
                if not uniform:
                    lengths[0] = 0
                total = bs if uniform else bs - 1
                snapshots = torch.zeros((bs, 4), dtype=torch.int64, device="cuda")
                positions = torch.zeros(bs, dtype=torch.int64, device="cuda")
                reset = torch.ones_like(positions)
                cache = torch.zeros(bs + 1, dtype=torch.int32, device="cuda")
                tail = torch.full((bs + 1, 3), -1, dtype=torch.int64, device="cuda")
                needs_seed = torch.ones(bs + 1, dtype=torch.bool, device="cuda")
                ids = torch.ones(capacity, dtype=ids_dtype, device="cuda")
                previous = torch.empty((capacity, 3), dtype=torch.int64, device="cuda")
                mask = torch.empty(capacity, dtype=torch.bool, device="cuda")
                prefix = torch.empty((bs, 3), dtype=torch.int64, device="cuda")
                hashes = torch.empty(
                    (capacity, 2, 24), dtype=torch.int64, device="cuda"
                )
                prepare_ngram_inputs(
                    snapshots,
                    positions,
                    reset,
                    slots,
                    cache,
                    lengths.cumsum(0),
                    tail,
                    needs_seed,
                    ids,
                    previous,
                    mask,
                    prefix,
                    hashes,
                    total,
                    128,
                    int(uniform),
                    params,
                )
                ngram.commit_ngram_inputs(
                    slots,
                    lengths,
                    lengths,
                    ids,
                    previous,
                    mask,
                    prefix,
                    tail,
                    needs_seed,
                    cache,
                    0,
                    bs,
                )
    torch.cuda.synchronize()
    compiled = compiled_kernels(ngram._prepare_ngram_hash) + compiled_kernels(
        ngram._commit_ngram
    )
    # CUDA starts with 1 KiB per thread; HIP allocates scratch for any spill.
    limit = 0 if torch.version.hip else 1024
    over_limit = [
        (kernel.src.constants, 4 * kernel.n_spills)
        for kernel in compiled
        if 4 * kernel.n_spills > limit
    ]
    assert compiled and not over_limit, over_limit


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm")
def test_ngram_hash_matches_reference_at_production_scale():
    """Production constants use most of int64; small fixtures would hide high-bit bugs."""
    from tokenspeed_kernel.ops.metadata.ngram import engram_hash_reciprocals

    generator = torch.Generator().manual_seed(20261018)
    vocab, compressed, layers, heads = 129280, 99092, 2, 8
    token_map = torch.randint(0, compressed, (vocab,), generator=generator)
    # Like the model's multipliers: odd values whose product with any token fits int64.
    bound = (2**63 - 1) // compressed // 2
    multipliers = torch.randint(0, bound, (layers, 4), generator=generator) * 2 + 1
    primes, candidate = [], 16_000_000
    while len(primes) < layers * 3 * heads:
        candidate += 1
        if _is_prime(candidate):
            primes.append(candidate)
    primes = torch.tensor(primes).reshape(layers, 3, heads)
    flat = primes.flatten(1)
    params = NGramHashParams(
        token_map,
        primes,
        engram_hash_reciprocals(primes),
        flat.cumsum(-1) - flat,
        multipliers,
        int(token_map[2]),
    )
    gpu_params = NGramHashParams(
        *(t.cuda() for t in (token_map, primes, params.reciprocals)),
        params.offsets.cuda(),
        multipliers.cuda(),
        params.pad_id,
    )
    tokens = 4096
    ids = torch.randint(0, vocab, (tokens,), generator=generator, dtype=torch.int32)
    snapshots = torch.randint(0, vocab, (1, 4), generator=generator)
    previous = torch.empty((tokens, 3), dtype=torch.int64)
    mask = torch.empty(tokens, dtype=torch.bool)
    gpu = [
        t.cuda()
        for t in (
            snapshots,
            torch.zeros(1, dtype=torch.int64),
            torch.ones(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int32),
            torch.tensor([tokens]),
            torch.full((2, 3), -1, dtype=torch.int64),
            torch.ones(2, dtype=torch.bool),
            ids,
            previous,
            mask,
        )
    ]
    prefix = torch.empty((1, 3), dtype=torch.int64, device="cuda")
    hashes = torch.empty((tokens, layers, 3 * heads), dtype=torch.int64, device="cuda")
    prepare_ngram_inputs(*gpu, prefix, hashes, tokens, vocab, tokens, gpu_params)
    expected = params.hash(ids, gpu[9].cpu(), gpu[10].cpu())
    torch.testing.assert_close(hashes.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm")
@pytest.mark.parametrize(
    ("bs", "num_extends", "prefill_outputs", "decode_width", "padding_rows"),
    (
        (6, 0, 0, 1, 2),
        (8, 0, 0, 4, 2),
        (7, 3, 2, 3, 1),
    ),
)
def test_commit_ngram_next_inputs_matches_cpu_on_cuda(
    bs, num_extends, prefill_outputs, decode_width, padding_rows
):
    from tokenspeed_kernel.ops.metadata.ngram import (
        NGramNextInputs,
        commit_ngram_inputs,
    )

    pool = bs + 4
    pad_slot = pool - 1
    torch.manual_seed(bs + decode_width)
    slots_cpu = torch.randperm(pool - 1, dtype=torch.int64)[:bs]
    slots_cpu[bs - padding_rows :] = pad_slot
    lengths_cpu = torch.randint(1, 5, (bs,), dtype=torch.int32)
    lengths_cpu[num_extends:] = decode_width
    accepted_cpu = torch.randint(0, decode_width + 1, (bs,), dtype=torch.int32)
    accepted_cpu[:num_extends] = 0
    total = int(lengths_cpu.sum())
    ids_cpu = torch.randint(0, 128, (total,), dtype=torch.int32)
    previous_cpu = torch.randint(-1, 128, (total, 3), dtype=torch.int64)
    mask_cpu = torch.ones(total, dtype=torch.bool)
    prefix_cpu = torch.randint(-1, 128, (bs, 3), dtype=torch.int64)
    tail_cpu = torch.full((pool, 3), -1, dtype=torch.int64)
    needs_seed_cpu = torch.ones(pool, dtype=torch.bool)
    cache_cpu = torch.randint(0, 50, (pool,), dtype=torch.int32)
    decode_requests = bs - num_extends
    emitted_cpu = torch.randint(
        0,
        1000,
        (prefill_outputs + decode_requests * decode_width,),
        dtype=torch.int32,
    )
    future_cpu = torch.full((pool, max(decode_width, 4)), -7, dtype=torch.int32)

    gpu = [
        t.cuda()
        for t in (
            slots_cpu,
            lengths_cpu,
            accepted_cpu,
            ids_cpu,
            previous_cpu,
            mask_cpu,
            prefix_cpu,
            tail_cpu,
            needs_seed_cpu,
            cache_cpu,
            emitted_cpu,
            future_cpu,
        )
    ]
    commit_ngram_inputs(
        slots_cpu,
        lengths_cpu,
        accepted_cpu,
        ids_cpu,
        previous_cpu,
        mask_cpu,
        prefix_cpu,
        tail_cpu,
        needs_seed_cpu,
        cache_cpu,
        num_extends,
        pad_slot,
        next_inputs=NGramNextInputs(
            emitted_cpu, future_cpu, prefill_outputs, decode_requests, decode_width
        ),
    )
    commit_ngram_inputs(
        *gpu[:10],
        num_extends,
        pad_slot,
        next_inputs=NGramNextInputs(
            gpu[10], gpu[11], prefill_outputs, decode_requests, decode_width
        ),
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(gpu[7].cpu(), tail_cpu, rtol=0, atol=0)
    torch.testing.assert_close(gpu[8].cpu(), needs_seed_cpu, rtol=0, atol=0)
    torch.testing.assert_close(gpu[9].cpu(), cache_cpu, rtol=0, atol=0)
    torch.testing.assert_close(gpu[11].cpu(), future_cpu, rtol=0, atol=0)
    assert (gpu[11][pad_slot] == -7).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm")
def test_commit_ngram_next_inputs_unaligned_slices_compile_once():
    """Unaligned accepted/emitted/lengths slices must not recompile _commit_ngram."""
    from tokenspeed_kernel.ops.metadata import ngram
    from utils import assert_no_triton_compile

    pool = 33
    pad_slot = pool - 1
    slots = torch.arange(16, dtype=torch.int64, device="cuda")
    ids = torch.ones(128, dtype=torch.int32, device="cuda")
    previous = torch.full((128, 3), -1, dtype=torch.int64, device="cuda")
    mask = torch.ones(128, dtype=torch.bool, device="cuda")
    prefix = torch.full((16, 3), -1, dtype=torch.int64, device="cuda")
    tail = torch.full((pool, 3), -1, dtype=torch.int64, device="cuda")
    needs_seed = torch.ones(pool, dtype=torch.bool, device="cuda")
    cache = torch.zeros(pool, dtype=torch.int32, device="cuda")
    packed = torch.arange(256, dtype=torch.int32, device="cuda")
    future_buf = torch.zeros((pool + 4, 8), dtype=torch.int32, device="cuda")

    def run(bs, width, offset):
        lengths = packed[offset : offset + bs]
        accepted = packed[offset + 1 : offset + 1 + bs]
        emitted = packed[offset + 2 : offset + 2 + bs * width]
        future = future_buf[offset : offset + pool, :width]
        ngram.commit_ngram_inputs(
            slots[:bs],
            lengths,
            accepted,
            ids,
            previous,
            mask,
            prefix[:bs],
            tail,
            needs_seed,
            cache,
            0,
            pad_slot,
            next_inputs=ngram.NGramNextInputs(emitted, future, 0, bs, width),
        )

    run(4, 1, 0)
    with assert_no_triton_compile(ngram._commit_ngram):
        for bs, width, offset in (
            (1, 1, 1),
            (3, 2, 2),
            (5, 3, 3),
            (8, 4, 1),
            (11, 1, 3),
        ):
            run(bs, width, offset)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("width", [1, 4])
def test_prepare_ngram_fused_future_inputs_matches_separate_gather(device, width):
    """Fused future_inputs gather and clamp matches separate index_select."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    generator = torch.Generator().manual_seed(20261231)
    bs, vocab, pool = 7, 128, 13
    total = bs * width
    capacity = total + 11
    slots = torch.randperm(pool, generator=generator)[:bs].to(device)
    lengths = torch.full((bs,), width, dtype=torch.int32, device=device)
    snapshots = torch.randint(
        -3, vocab + 3, (bs, 4), generator=generator, dtype=torch.int64
    ).to(device)
    positions = torch.full((bs,), 50, dtype=torch.int64, device=device)
    reset = (torch.arange(bs) % 2 == 0).to(device)
    needs_seed = (torch.arange(pool) % 3 == 0).to(device)
    cache = torch.full((pool,), 50, dtype=torch.int32, device=device)
    tail = torch.randint(
        -3, vocab + 3, (pool, 3), generator=generator, dtype=torch.int64
    ).to(device)
    future_inputs = torch.randint(
        -4, vocab + 4, (pool, width + 2), generator=generator, dtype=torch.int32
    ).to(device)
    gathered_ids = future_inputs.index_select(0, slots)[:, :width].reshape(-1).clone()
    params = hash_params(device)

    ref_prev = torch.full((capacity, 3), 99, dtype=torch.int64, device=device)
    ref_mask = torch.ones(capacity, dtype=torch.bool, device=device)
    ref_prefix = torch.empty((bs, 3), dtype=torch.int64, device=device)
    ref_hashes = torch.empty((capacity, 2, 6), dtype=torch.int64, device=device)
    ref_bounded = torch.empty(total, dtype=torch.int32, device=device)
    prepare_ngram_inputs(
        snapshots,
        positions,
        reset,
        slots,
        cache,
        lengths.cumsum(0),
        tail,
        needs_seed,
        gathered_ids,
        ref_prev,
        ref_mask,
        ref_prefix,
        ref_hashes,
        total,
        vocab,
        width,
        params,
        bounded_ids=ref_bounded,
    )

    fused_prev = torch.full((capacity, 3), 99, dtype=torch.int64, device=device)
    fused_mask = torch.ones(capacity, dtype=torch.bool, device=device)
    fused_prefix = torch.empty((bs, 3), dtype=torch.int64, device=device)
    fused_hashes = torch.empty((capacity, 2, 6), dtype=torch.int64, device=device)
    fused_bounded = torch.empty(total, dtype=torch.int32, device=device)
    prepare_ngram_inputs(
        snapshots,
        positions,
        reset,
        slots,
        cache,
        lengths.cumsum(0),
        tail,
        needs_seed,
        torch.empty(0, dtype=torch.int32, device=device),
        fused_prev,
        fused_mask,
        fused_prefix,
        fused_hashes,
        total,
        vocab,
        width,
        params,
        bounded_ids=fused_bounded,
        future_inputs=future_inputs,
    )

    torch.testing.assert_close(fused_bounded, ref_bounded, rtol=0, atol=0)
    torch.testing.assert_close(fused_prev, ref_prev, rtol=0, atol=0)
    torch.testing.assert_close(fused_mask, ref_mask, rtol=0, atol=0)
    torch.testing.assert_close(fused_prefix, ref_prefix, rtol=0, atol=0)
    torch.testing.assert_close(fused_hashes, ref_hashes, rtol=0, atol=0)

    with pytest.raises(ValueError, match="bounded_ids"):
        prepare_ngram_inputs(
            snapshots,
            positions,
            reset,
            slots,
            cache,
            lengths.cumsum(0),
            tail,
            needs_seed,
            torch.empty(0, dtype=torch.int32, device=device),
            fused_prev,
            fused_mask,
            fused_prefix,
            fused_hashes,
            total,
            vocab,
            width,
            params,
            future_inputs=future_inputs,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm")
def test_ngram_fused_future_inputs_reuses_compilation():
    """Fused future_inputs prepare avoids recompiles across batch shapes."""
    from tokenspeed_kernel.ops.metadata import ngram
    from utils import assert_no_triton_compile

    params = hash_params("cuda")
    pool = 35
    capacity = 256
    seed = torch.zeros(32 * 7, dtype=torch.int64, device="cuda")
    slots = torch.arange(32, dtype=torch.int64, device="cuda")
    cache = torch.zeros(pool, dtype=torch.int32, device="cuda")
    tail = torch.full((pool, 3), -1, dtype=torch.int64, device="cuda")
    needs_seed = torch.ones(pool, dtype=torch.bool, device="cuda")
    ids = torch.ones(capacity, dtype=torch.int32, device="cuda")
    previous = torch.empty((capacity, 3), dtype=torch.int64, device="cuda")
    mask = torch.empty(capacity, dtype=torch.bool, device="cuda")
    prefix = torch.empty((32, 3), dtype=torch.int64, device="cuda")
    hashes = torch.empty((capacity, 2, 6), dtype=torch.int64, device="cuda")
    bounded_backing = torch.empty(capacity + 3, dtype=torch.int32, device="cuda")

    def run(bs, width, stride, offset):
        total = bs * width
        future = torch.ones((pool, stride), dtype=torch.int32, device="cuda")
        lengths = torch.full((bs,), width, dtype=torch.int32, device="cuda")
        seed.zero_()
        seed[bs * 5 : bs * 6] = 1
        seed[bs * 6 : bs * 7] = lengths.cumsum(0)
        cache.zero_()
        bounded = bounded_backing[offset : offset + total]
        prepare_ngram_inputs(
            seed[: bs * 4].view(bs, 4),
            seed[bs * 4 : bs * 5],
            seed[bs * 5 : bs * 6],
            slots[:bs],
            cache,
            seed[bs * 6 : bs * 7],
            tail,
            needs_seed,
            ids,
            previous[:capacity],
            mask[:capacity],
            prefix[:bs],
            hashes[:capacity],
            total,
            128,
            width,
            params,
            bounded_ids=bounded,
            future_inputs=future,
        )

    run(16, 4, 4, 0)
    with assert_no_triton_compile(ngram._prepare_ngram_hash):
        run(17, 3, 5, 1)
        run(23, 5, 7, 3)
        run(31, 2, 6, 2)
