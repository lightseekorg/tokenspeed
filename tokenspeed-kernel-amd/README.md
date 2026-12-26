# TokenSpeed-Kernel-AMD

TokenSpeed-Kernel-AMD is a standalone collection of performance-optimized AMD
GPU kernels for LLM inference. Its performance kernels use
[Gluon](https://www.youtube.com/watch?v=KqeI23SpJx8). The package includes
architecture-specific implementations for:

- Attention: MHA, MLA, DSA, and KDA
- MoE: BF16 and MXFP4 weights
- GEMM and sampling

For per-kernel contracts and algorithm details, see the
[ops documentation](python/tokenspeed_kernel_amd/ops/README.md).

## Performance numbers

These measurements use GPT-OSS 120B workloads on one AMD Instinct MI355X GPU.
They come from TokenSpeed commit
[`1492030`](https://github.com/lightseekorg/tokenspeed/commit/1492030a2a02d32bc7011645a74d2d691e99c2e6),
with AITER 0.1.13 and ROCm 7.2.1. For the complete methodology and analysis,
see the [TokenSpeed-Kernel PyTorch blog](https://pytorch.org/blog/lightseek-tokenspeed-kernel/).

### Attention

![GPT-OSS BF16 GQA causal prefill throughput on MI355X](assets/attention-performance.png)

The benchmark uses BF16 Q/K/V, head dimension 64, 64 query heads, 8 KV heads,
full causal attention, and attention sinks. It covers sequence lengths 1K, 4K,
and 8K with batch sizes from 1 to 16. Bars report throughput in TFLOP/s;
higher is better. The Gluon kernel is the fastest evaluated backend at every
point except 1K sequence length with batch size 1, where AITER leads:
1.4–2.3x faster than the Triton baseline and 1.1–1.3x faster than AITER
elsewhere.

### MoE

![GPT-OSS 120B MoE latency on MI355X](assets/moe-performance.png)

This benchmark measures full-MoE latency, including routing, both GEMMs,
clamped SwiGLU, and combine, for GPT-OSS 120B with 128 experts, top-4 routing,
MXFP4 weights, FP8 activations, and `D = I = 2880`. For small decode batches
(`M = 1–4`), Gluon is 1.7–2.1x faster than Triton and 1.1–1.6x faster than
AITER. At `M = 8–16`, Gluon remains 1.3–1.4x faster than Triton. The prefill
results show Gluon substantially ahead of Triton and competitive with AITER
across `M = 512–8192`.

## Package organization

The package organizes kernels by AMD architecture and operator family. This
keeps architecture-specific tuning local and gives each operator family a
consistent location for implementations and supporting utilities.

```text
tokenspeed-kernel-amd/
└── python/
    └── tokenspeed_kernel_amd/
        └── ops/
            ├── gfx950/
            │   ├── attention/
            │   │   ├── mha/   # Multi-head attention
            │   │   ├── rmha/  # Relative-bias multi-head attention
            │   │   ├── mla/   # Multi-head latent attention
            │   │   ├── dsa/   # DeepSeek sparse attention
            │   │   └── kda/   # Kimi delta attention
            │   ├── gemm/      # GEMM implementations
            │   ├── moe/       # MoE implementations
            │   └── sampling/  # Sampling implementations
            ├── gfx1250/
            │   ├── attention/
            │   │   ├── mha/
            │   │   ├── mla/
            │   │   └── kda/
            │   └── moe/
            └── gfx120x/       # Portable RDNA4 implementations (GEMMs also serve RDNA3)
```

Public entry points are architecture-specific. Import the implementation that
matches the target GPU, or use TokenSpeed-Kernel to select a compatible
implementation through its registry. TokenSpeed-Kernel-AMD itself does not
depend on TokenSpeed-Kernel.

## Installation

Install a ROCm-compatible PyTorch build first, then install the package from
PyPI:

```bash
pip install tokenspeed-kernel-amd
```

For development from this repository:

```bash
pip install -e ./tokenspeed-kernel-amd
```

AMD Gluon kernel tests live in `tokenspeed-kernel/test/amd/` alongside the
shared platform utilities and reference computations.
