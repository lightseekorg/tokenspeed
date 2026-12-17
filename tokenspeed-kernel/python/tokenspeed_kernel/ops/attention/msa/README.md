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

The runtime recipe owns the packed rows, so prefix reuse, page movement and
memory release use the existing cache machinery. The option does not change
main K/V storage, expert weights, or draft-cache precision. It is experimental
until full-model accuracy and cache-lifecycle checks pass. The BF16 default
and the existing NVIDIA leaves remain available.

Kernel tests cover byte-exact BF16/FP8 conversion, offsets beyond 2 GiB,
prefill selection, decode widths one and four, multiple index heads, graph
replay, and changing batch sizes without compilation.
