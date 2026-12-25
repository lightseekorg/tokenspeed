# Full-vocabulary binary output

An opt-in request can retain head and tail scores from the target model's
original full-vocabulary logits. The launch configuration fixes the head width
with `--full-vocab-top-k K`. The kernel registry selects a batch-invariant
block-sum-exp provider by capability and priority, honoring the standard
`TOKENSPEED_KERNEL_OVERRIDE_SAMPLING_BLOCK_SUMEXP` override. The former
`--full-vocab-top-k-solution` launch argument has been removed; remove it from
existing launch commands. Output logprobs and a blockwise logprob order are
required. Pipeline parallelism, sharded sampling, synthetic acceptance,
and synthetic harness output tokens are rejected. Adaptive DSPARK is also rejected
at startup: its packed target-query rows do not preserve the fixed-width mapping
used to align binary scores with accepted tokens. Non-adaptive DSPARK and adaptive
DSPARK with full-vocabulary output disabled retain their existing behavior.

The request sets `return_full_vocab_topk=true`, `return_logprob=true`, and
`top_logprobs_num=K`. Binary rows follow the selected token streaming cadence,
including a non-streaming request's forced refresh. The launch width must match the request. The
ordinary top-logprob path keeps its existing limits and semantics.

## Choosing the distribution

The default `SamplingParams.logprob_mode="full_vocab"` exports the original
temperature-one distribution. This requires disabled sampling filters.
To sample and export a bounded distribution, set `--enable-truncated-logprobs`
on the engine in addition to the existing output flags. Set
`logprob_mode="truncated"` in the request's sampling parameters. Binary requests
must match the engine mode on both P/D roles. A cutoff alone never switches
modes. Ordinary requests without binary output can share either deployment.

For example, start both roles with `--enable-output-logprobs --logprob-order
blockwise-direct --full-vocab-top-k 128 --enable-truncated-logprobs`.
Use the following fields in the native request.

```python
sampling_params = SamplingParams(
    temperature=1.0, top_k=127, top_p=0.97, logprob_mode="truncated"
)
# TokenizedGenerateReqInput fields
return_logprob = True
return_full_vocab_topk = True
top_logprobs_num = 128
```

The bounded path requires `1 <= top_k <= K <= 128`, `0 < top_p <= 1`, and
`temperature=1`. It rejects extra distribution processors, including penalties,
grammar constraints, bias and min-p. It supports a single target draw or
fixed-width DFlash with standard rejection sampling. Both FlashInfer and Triton
samplers, including their full variants, can draw single tokens.
On this branch DFlash requires `--enable-speculative-sampling` and
`flashinfer` or `flashinfer_full` to record and consume dense draft probabilities.

Select exactly the best `K` logits, breaking ties by ascending token ID. Keep
the first `top_k`, normalize in FP32 over those candidates, then keep through
the first cumulative probability greater than or equal to `top_p`. A threshold
of 1 keeps all finite candidates in the first `top_k`, even if a prefix rounds
to 1. Renormalize once over this prefix. The draw, the rejection sampler's
target probabilities, the binary scores and the sampled scalar share these
log weights. The draft proposal probabilities retain their original meaning.

The bounded path skips the vocabulary tail reduction. It writes negative
infinity for the tail and the unused suffix of the logprobs, and -1 for
the corresponding IDs. At least one candidate must survive. Each sampled
ID occurs once in the valid prefix and its scalar must have the exact FP32
bits of the corresponding head entry. The request mode selects these checks.
An empty tail by itself is also possible in the original mode.

Cutoffs are request-slot state, restored with the sampler on retraction.
Ordinary rows have zero cutoffs. Per-request FlashInfer deployments capture
an additional graph for all-truncated batches, avoiding dense single-token
draws and redundant target normalization. The general graph preserves
ordinary rows in mixed batches. Both read cutoffs at replay time and use
the same static output width. Stop trimming and P/D use the existing row
layout, including 1,032 bytes per token for `K=128`.

## Full-vocabulary execution

### Numerical contract

The target forward captures original logits before the sampler can modify them.
One fixed reduction plan computes the maximum and blockwise denominator used by
both sampled and head logprobs. The tail is a masked logsumexp; it is never
computed by subtracting the head's probability sum from one. Tail reduction
uses the original logits and subtracts `(row_max + log_z)`, matching the
reference expression's FP32 addition and subtraction order. Adding the common
maximum back can lose precision for large offsets; that rounding is part of
this expression and is not replaced by shifted-space tail scoring.
Head and sampled scores preserve the configured direct or negative-cross-entropy
subtraction order, including the sign of zero; equal numeric values are not
sufficient evidence of bitwise agreement.
Head gathering and its explicit subtraction form are computed directly during
packing. Inspecting the scores materializes head values on demand, without
retaining another buffer on the serving path. Negative cross-entropy still
flips the rounded difference's sign bit, except for NaN, whose arithmetic
representation is preserved to match Torch. NVIDIA uses fused head/pack
helpers; AMD retains the original Torch leaves because the fused subtraction
does not preserve its exceptional NaN payload/sign bits.

### Verification and mixed batches

This work runs on the same eager/graph path and uses a fixed K for the deployment.
The graph's padded outputs are sliced to the live batch. Verification maps the
accepted tree path to target prediction rows; chain verification uses its
existing prediction order. Sampled scoring can reuse the original normalizer only
when its block width, subtraction form, and selected provider match, and no
grammar mask changed the rows.

Tree scalar gathers index the original logits directly instead of copying
whole vocabulary rows. The CPU commit selects accepted tokens, applies stop
trimming, validates each retained row, and overrides sampled logprobs only for
requests asking for full-vocabulary output. Ordinary co-batched requests retain
their existing sampled-logprob values. Enabling the launch option still normalizes
every forward row, including ordinary rows in a mixed batch, so their sampled
logprobs retain the same provider and order. A selected-row kernel can defer
head/tail work until verification and stop trimming; only accepted source rows
then need a head and tail.

### Tail reduction

The block partials are folded left to right in FP32 by one kernel; neither
parallel reassociation nor a replacement logarithm is allowed. The selected
block-sum-exp provider and Torch logarithm stay unchanged. The portable tail
temporarily masks the original-logit buffer in place, runs the original Torch
logsumexp, and restores the exact gathered head values. The optional CUDA tail
marks head IDs in a bitset and masks during loads. It reuses the installed ATen
reduction configuration, accumulator order, warp/block, and cross-CTA tree.
Exponentiation happens in the sum reducer's input transform, with the original
FP32 subtraction and exp implementation. The final reduction write applies the
same CUDA `logf`, separately rounded addition, and subtraction as Torch's
`log().add_().sub_()`, including the separate `(row_max + log_z)` addition for
the full normalizer, without intermediate elementwise launches. Each active row
clears its head bitset in the same CTA that marks the head IDs. It neither
subtracts head mass from one nor changes the reduction geometry to compact rows.

## Accepted source rows

The normalizer is computed before sampling. Verification windows wider than one
explicitly defer head/tail scoring. Single-position outputs finish directly,
reuse Top-K's maximum, and avoid an unnecessary original-logit copy. A selected-row
leaf owns a copy of the original FP32 logits because the sampler may modify its
input. One elementwise load writes both the original copy and the shifted value;
the maximum reduction and every subtraction keep their original arithmetic. After
verify, draft-output rewriting, and stop trimming, a fixed-size device mask maps
valid output positions to original prediction rows. Completing prefills form the
request prefix; decode uses its fixed width and optional accepted tree path.
Padding request slots select no rows. Invalid tree positions never clear a valid
source row when the identity tail aliases the accepted path.

Kernel grids and output tensor shapes remain fixed. CUDA selection and tail
blocks inspect the mask on the device and skip inactive source rows. There is no
accepted-count download, `nonzero`, boolean-index compaction, or new host wait.
GPU work does depend on verification before head/tail computation can begin.
The sampler's scalar logprob computation can still reuse the pre-verify normalizer.

### CUDA selection

Full-row scoring can reuse the maximum already selected by Top-K. Zero and
non-finite maxima use a GPU fallback preserving `torch.max`'s first-index
semantics, including signed zero and NaN payloads. Deferred scoring retains its
pre-verify maximum; it does not run another normalization merely to reuse Top-K.

The current exact CUDA selection is adapted from Torch 2.9.0. It preserves that
version's radix selection, gather order, and small-result sort, including ties.
The gather initializes skipped rows, avoiding separate output-fill launches.
Later radix passes also skip a block whose previous histogram contains no
entries in the selected prefix, writing the same zero histogram instead of
reading the vocabulary again. The digit counts, threshold, gather order, and
tie handling are unchanged; this decision stays on the device. Radix histogram
loads read four FP32 elements together when the row is aligned and a complete
chunk is present. Unaligned rows and partial chunks retain scalar indexing.
Only integer histogram update order changes; thresholds, gather order, small
sorts, and floating-point reductions retain their existing operations.
It is limited to SM90, contiguous FP32 large-vocabulary rows, and tensors whose
byte offsets fit below 2^31; other inputs retain the Torch implementation.
The wheel includes the CUDA source, header, and license. Selecting the CUDA leaf
activates its implementation through the registry during eager startup warmup,
before CUDA graph capture. Extend warmup scores the target forward's logits too:
prefill-only workers otherwise never sample during startup. Scoring temporaries
are discarded before warming the draft model. Torch's extension loader compiles
into its writable per-user cache (or `TORCH_EXTENSIONS_DIR`) and serializes concurrent builders.
The library name includes Torch/CUDA versions and source hashes; subsequent
processes reuse the matching build. Neither package files nor `site-packages`
need to be writable. The build requires a CUDA toolkit, a C++ compiler, and Ninja.
A cold load during graph capture is rejected; compilation failures propagate.
Unsupported Torch versions retain the portable leaves. With full-vocabulary
output disabled, its leaves are not selected and no scoring build is triggered.

An optional image-build prewarm uses the same loader:

```bash
python -m tokenspeed_kernel.thirdparty.cuda.full_vocab_scoring
```

To reuse this cache at runtime, make the same extension cache accessible to the
serving user. Provider selection remains inside the kernel registry; eager and
graph execution use the same scoring and row-mask contract.

### Memory footprint

Scoring retains a full `[rows, vocab]` FP32 shifted-logit buffer until packing,
plus the selected provider's and tail reduction's temporaries. Deferred scoring
also retains a full original-logit copy until selection finishes. The CUDA tail
uses a compact head bitset instead of a full-vocabulary exp temporary. A full-sized
buffer occupies `4 * rows * vocab` bytes (128 MiB at 256 rows and a 131072-token
vocabulary). Block partials are released before the tail reduction. Captured
graph pools retain the live allocations; size the capture ladder and maximum
live rows with this cost in mind.

## Wire and ownership

With the launch width set to zero, sampling and logprob collection keep their
ordinary path. Ordinary logprob tensors retain their original host-copy policy;
only binary rows use the shared pinned allocation. Ordinary-only transport
batches allocate no binary-output column, and prefill/decode (P/D) status messages
omit the optional binary frame when it is absent.

### Startup vocabulary metadata

The engine's map-encoded startup registration reports `output_vocab_size` from
the resolved target `ModelConfig`, after revision and configuration overrides.
Adapters use that effective size for output ID and sampling validation instead
of reloading default checkpoint metadata. Encoders and older registrations may
omit it; Python's `Frontend.engines()` exposes the optional field as an integer
or `None`. Consumers requiring the value must reject missing metadata explicitly.

### Binary row layout

Each retained row contains `2 + 2*K` little-endian `int32` slots in the following
order:

1. The sampled token ID.
2. The tail `float32` bits.
3. The `K` head IDs.
4. The `K` head `float32` logprob bits.

The output wire field `output_full_vocab_topk` contains contiguous bytes per
request. It is independent of JSON top-logprob lists. The client receives owned
bytes alongside the same emitted tokens and sampled logprobs. Python's `WireDriver`
accumulates chunks and joins them once at completion. Before returning an opted-in
request, it checks for exactly `4 * (2 + 2*K)` bytes per delivered token,
including partial aborts; an older engine silently omitting the column is rejected.

### Packing and host ownership

In full-vocabulary mode a packing kernel gathers the tree prediction row, reads its sampled
score, converts IDs, and writes the binary columns. It performs the configured
subtraction followed by an explicit sign-bit flip for non-NaN negative
cross-entropy scores; head and tail values are copied as bits, without another
reduction. The same packing kernel computes head scores from shifted logits when
no materialized head is supplied. Explicitly supplied head values are copied as
bits.

Each row has one private extra word holding the sampled score's FP32 bits. The
binary columns and sampled scores share one pinned, asynchronous device-to-host
(D2H) copy. The result owns that host allocation until its completion query copies
it; no reusable host slot can be overwritten while a result is in flight. The
existing copy event covers this transfer, with no extra host wait.

Python exports buffer views and Rust owns one flat byte vector. Commit copies only
retained rows to request storage and validates in place, rolling back a bad row.
Each emitted chunk takes ownership of those unsent bytes; the request does not
retain or copy already delivered binary history. ID uniqueness uses a fixed stack
array and sorting rather than pairwise comparisons.

### P/D first-token ownership

P/D status metadata carries an owned first-token row together with its sampled
logprob. The commit loop borrows the unsent bytes; only the prefill peer copies
them when storing bootstrap metadata. Decode includes the bootstrap row before
its own rows. The engine does not publish to external stores: adapters own that
lifecycle, including partial aborts, and must check that the final byte count
matches the emitted token count before returning their response. Wire producers
and consumers using this feature must be updated together, including the P/D
workers.

Selecting a batch-invariant provider does not prove trainer alignment or
cross-topology invariance; those require separate numerical acceptance checks.
