# Layer-1 White-Box PTX Proofs

This directory houses the compiled-PTX white-box verification suites built on Lean 4.37.0, [Lachesis `b8e726c`](https://github.com/builtin-pb/Lachesis/tree/b8e726c91b202bf1ec0018fac19bfa127c65c0a2), and the Layer-2 mathematical truth library in [../theory](../theory):

- [deepinfer-cute-dsl/](deepinfer-cute-dsl/README.md) — NVIDIA Blackwell (`sm_103a`) DeepInfer CuTe DSL single-CTA fused sampling & speculative-verification PTX proofs (73 modules, `sample.rn.ptx` + `verify.rn.ptx`).
- [deepinfer-cute-dsl-splitv/](deepinfer-cute-dsl-splitv/README.md) — NVIDIA Blackwell (`sm_103a`) DeepInfer CuTe DSL deterministic multi-CTA Split-V PTX proofs covering all 12 distinct kernels / 20 launches (`10 sample + 10 verify`, `CHUNK_V = 16,384`, `S = 10`, 2-way digit-0 smem privatization; 21 modules, 6,998 LOC, linked directly to `../../theory` `Sampling.SplitV`).
- [deepinfer-triton/](deepinfer-triton/README.md) — NVIDIA Blackwell (`sm_103a`, `enable_fp_fusion=False`) DeepInfer Triton PTX proofs covering all 11 kernel instantiations (9 modules, 10,036 LOC, linked directly to `../../theory`).
