# Gated residual mix on PPU

The native BF16 kernel fuses the up projection and four-way residual mix
for multirow inputs with (hidden width, projection rank) of (2048, 256) or
(2560, 320). It rounds gates to BF16 before mixing. Other layouts and
single rows use the vendor projection to preserve its reduction order.
The SDK compiler `hgcc` builds the native kernels on first use.

When the entire grid can reside on the device, a cooperative kernel
fuses both projections and residual mixing for small batches. The down
projection sums K stripes in the vendor GEMM's order and rounds once
to BF16 before applying the scaled SiLU and injection epilogue.
For the packed 264 × 8192 projection, 28–64 rows use 256-column stripes.
Rows 25–27 use the vendor projection because its reduction order differs.
Packed prefill projections with at least 4096 rows use SAIL DeepGEMM when
the layout preserves the reference reduction order.

For projections without injection, 32 and 64 rows also use ordered
split-K. For four injection columns at rank 256, the
BF16 activation epilogue changes from four warps to one at 1024 rows.
Warmup prepares both launch widths and the applicable split schedules
before graph capture.

For large four-stream batches, the fused residual combine and norm
schedules groups of the same row together to reuse the sublayer output.
