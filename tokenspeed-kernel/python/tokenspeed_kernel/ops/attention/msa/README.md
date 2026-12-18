# MiniMax sparse attention

The MSA indexer scores 128-token blocks and selects 16 before main attention.
The key-only index cache is separate from the main attention K/V cache.

`--msa-index-cache-dtype nvfp4` selects packed index rows. Each 128-channel
row stores 64 E2M1 bytes followed by eight E4M3 scale bytes, one scale per
16 channels. Even channels use the low nibble. This is 72 bytes per token,
compared with 256 for BF16 and 128 for unscaled FP8.

The store fuses conversion and scattering into one launch. It accepts BF16
or FP8 E4M3 source keys directly, without a materialized BF16 intermediate.
Scales round to E4M3 after clamping `amax / 6` to `[2^-9, 448]`; values round
to nearest E2M1 with ties to even. The shared KV codec defines exceptional
values and signed zero. The prefill and decode scorers unpack each tile in
registers and multiply against BF16 queries. They never expand the entire
cache in GPU memory. This reduces stored bytes; performance must be measured
because unpacking adds instructions. It is not an FP4 matrix-multiply path.

Packed-cache prefill divides key blocks among 64 independent programs per
query tile and head. Each program writes distinct block scores, so no partial
score reduction or extra scratch is needed. The causal and forced-block masks
stay local to each block. This avoids serial unpacking of a long cached prefix
when only a few new queries arrive.

The runtime recipe owns the packed rows, so prefix reuse, page movement and
memory release use the existing cache machinery. The option does not change
main K/V storage, expert weights, or draft-cache precision. It is experimental
until full-model accuracy and cache-lifecycle checks pass. The BF16 default
and the existing NVIDIA leaves remain available.

Kernel tests cover byte-exact BF16/FP8 conversion, offsets beyond 2 GiB,
prefill selection, decode widths one and four, multiple index heads, graph
replay, and changing batch sizes without compilation.

## AMD decode scoring

The packed-cache decode path selects `msa_decode_scores` through the kernel
registry. On gfx950 the Gluon provider loads packed E2M1 pairs and inline
E4M3 scales, converts pairs with the native FP4 conversion instruction, and
rounds the scaled keys once to BF16 before MFMA. It preserves the portable
scorer's FP32 scores, causal masking, and forced leading/recent blocks.
Forced blocks must be visible to the individual query, including speculative
steps spanning a page boundary. Both providers require contiguous packed
bytes, unit-stride page-table columns, and a contiguous sequence-length vector;
page strides and table-row strides may include padding.
The portable scorer also supports strided score columns. The Gluon scorer
requires unit-stride score columns and checks that requirement in its launcher.
This uses BF16 matrix arithmetic; packed index storage does not imply FP4
expert computation or FP4 matrix multiplication.

The fixed grid partitions each request's visible blocks across 256 programs.
Live sequence lengths stay on the GPU, and all scratch/output storage remains
caller-owned. Prefill retains the portable scorer. The kernel registry also
provides the portable decode scorer for explicit comparisons.

Score providers validate output dimensions against the active query rows and
page-table width before dispatch. Kernels clip work to that width and skip
empty partitions before loading queries; padded table rows are sliced to the
active request count by the indexer.

## Experimental MXFP4 index cache

`--msa-index-cache-dtype mxfp4` allocates 68-byte rows: 64 E2M1 payload
bytes and four E8M0 scales, one scale per 32 channels. The cache recipe owns
these rows, including prefix reuse and release/resume; no private page pool or
persistent workspace is added. Configuration checks registered store/scoring
providers before allocating the cache, and compound MXFP4 attention registration
is restricted to gfx950. The 128-channel format is explicit and differs
from NVFP4's per-16 E4M3 scaling. Bitwise numerics reject both packed formats.

On gfx950, a registered Gluon slot-scatter kernel quantizes the normalized,
rotated BF16 index keys. Each per-32 maximum chooses a power-of-two scale
using the rounded exponent of that maximum; E2M1 conversion uses round to
nearest with ties to even. The registered decoder converts each query to
per-32 MXFP8 in registers, then uses native FP4-key/FP8-query scaled MFMA
with FP32 accumulation. The portable prefill scorer reads the same E8M0
cache rows and retains BF16 query/key arithmetic. Page/block ownership,
causality, forced blocks and Top-K stay in the existing indexer path.

Kernel experiments show a speed benefit, but this format is experimental:
full-model accuracy and serving throughput must be qualified before making
model-level performance claims. Serving selects FP8 queries; FP4-query
experiments are outside this implementation.
