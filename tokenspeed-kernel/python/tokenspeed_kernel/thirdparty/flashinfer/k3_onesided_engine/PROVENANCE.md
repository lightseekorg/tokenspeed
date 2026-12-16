# One-sided MXFP4/MXFP8 GenPhase engine provenance

Vendored from NVIDIA FlashInfer (`flashinfer/moe_ep/cute_dsl/megamoe/mxfp8_mxfp4_nvlink_one_sided/`), with the upstream `LICENSE` and file headers preserved.
Files marked `SPDX-License-Identifier: BSD-3-Clause` use the BSD 3-Clause
license reproduced in the package's `THIRDPARTYNOTICES`. The upstream
`LICENSE` contains the FlashInfer project license and third-party notices.

The directory holds the self-contained relative-import closure of `frontend.genphase` adapted for Kimi-K3 16-rank expert parallelism (`E=896`, `K=16`, `D=3584`, `I=3072`, `SiTU` activation with hardware `tanh.approx.f32`, 32/64-thread small Sentinel reduction, and paired-window delayed-admission Counter reduction with L2 slot discard). Compilation passes the active GPU's native SM100a/SM103a target directly to `cute.compile`.

This revision also supports deferring the dependent combine launch to the
final tile claim. The option participates in the kernel variant name.
