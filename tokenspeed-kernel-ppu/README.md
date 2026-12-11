# TokenSpeed kernels for T-HEAD PPU

This package supplies the T-HEAD SDK Triton adapter and native implementations
for attention, MoE, projections and sampling. `tokenspeed-kernel` owns dispatch
and loads these implementations on PPU.
Follow the [PPU installation instructions](../tokenspeed-kernel/README.md#t-head-ppu-source-installation)
to install both packages in the SDK image.
