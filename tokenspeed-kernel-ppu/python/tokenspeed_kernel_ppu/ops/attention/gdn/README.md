# GDN on T-HEAD PPU

## Chain verification

Value tiles sharing one query head can reuse its Q/K Gram products. These
products live only for the current verification step.

For deferred replay, convolution commits full windows at acceptance. The
next verification applies the accepted prefix while reading recurrent state.
Both implementations require BF16 and equal key and value widths of 64 or 128.

- `triton_gdn_deferred_mtp` handles 2–8 tokens. A CTA reuses one triangular
  solve across value tiles. For up to five tokens the old keys, new keys and
  queries share one product. Longer chains project queries separately on the
  same state tile. Small grids split each head across multiple CTAs. Startup
  warms all reachable layouts.
- `ppu_hgcc_gdn_deferred_mtp` handles normalized four-token chains. Automatic
  selection checks actual storage alignment and estimated resident waves
  before choosing the native kernel.

## Pipelined replay

Aligned BF16 payloads and states can use a two-stage shared-memory ring when
keys are 128-wide, values are a multiple of 64 and the window has at most
eight tokens. Each key head needs at least two value tiles. A single tile
would lower to an unsupported two-byte async copy, so it uses per-tile replay.

The SDK kernel stages value and state copies without inline L1 prefetch
assembly. Its reduction order matches per-tile replay on PPU.
