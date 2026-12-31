# TokenSpeed kernels for T-HEAD PPU

This package supplies the T-HEAD SDK Triton adapter and native implementations
for attention, MoE, projections and sampling. `tokenspeed-kernel` registers
the kernels and supplies shared selection and workspace services. This package
owns device dispatch policies, SDK calls, layout checks and launch geometry.
It does not import the shared registry.

## Implementation guides

- [Sparse attention and block selection](python/tokenspeed_kernel_ppu/ops/attention/qsa/README.md)
- [GDN verification and replay](python/tokenspeed_kernel_ppu/ops/attention/gdn/README.md)
- [Experts, routing and FP8 projections](python/tokenspeed_kernel_ppu/ops/moe/README.md)
- [Gated residual mixing](python/tokenspeed_kernel_ppu/ops/residual/README.md)

Follow the [PPU installation instructions](../tokenspeed-kernel/README.md#t-head-ppu-source-installation)
to install both packages in the SDK image.
