# FP8 quantization

The TRT-LLM FP8 providers (the 1x128 token-group and per-token quantizers)
are built into tokenspeed-kernel's CUDA extension, adapted from TensorRT-LLM.

`quantize_fp8` returns `(values, scales)`. A plain cast has no scales;
static scaling returns the supplied scale. Dynamic `token` quantization
uses one FP32 scale per row, and `token_group` uses canonical token-major
scales. Backend adapters normalize their results at this boundary.

For a 2-D input, the row count is a selection trait (`m`), so a kernel can
bound the rows it takes (`m_max`). On NVIDIA SM100 and newer, `token`
quantization of up to 64 rows runs the one-launch Triton per-token quantizer.

Compressed-tensors W8A8 checkpoints require per-token quantization that
preserves their minimum positive scale and rounding behavior. Token-group
quantization is not an interchangeable substitute.

Two functions write that quantizer's codes and scales from the kernel that
produces the activation, so no separate quantize launch follows:
`rmsnorm_quantize_fp8`, an RMSNorm that also quantizes its output, and
`silu_and_mul_quantize_fp8`, the SwiGLU of an FP8 GEMM output run with unit
scales, which applies the GEMM's per-token and per-channel scales first. Each
has a single Triton kernel, so they call it directly instead of selecting a
registered kernel. The SwiGLU takes a half of at most 16,384 columns and
raises `ValueError` above that.

On NVIDIA SM10x, BF16 token-group-128 quantization writes canonical FP32
scales directly in the quantization kernel, without a subsequent transpose
copy. It retains reciprocal scaling and clamps each group's maximum magnitude
to the BF16-rounded `1e-10` epsilon. Explicit backend overrides,
other input dtypes and other scale encodings retain their routes.

`granularity="block"` accepts positive two-dimensional block sizes and
BF16, FP16, or FP32 inputs. The quantizer masks partial edge blocks, and the
returned FP32 scale shape is `[ceil(M / block_m), ceil(K / block_k)]`. GEMM
backends can impose narrower block-size constraints than the quantizer.

`dequantize=True` performs an FP8 round trip with UE8M0 token-group scales
and returns the reconstructed input dtype with `scales=None`. Round trips
and block quantization reject `enable_pdl=True`, which their kernels do not
support. The common GEMM API predicts online activation scale storage from
the weight scale encoding: uint8 UE8M0 weights use uint8 activation scales;
FP32 weights use FP32 activation scales.

`quantize_fp8_with_gate` combines an optional per-head RMSNorm, sigmoid
output gate, and 128-element FP8 quantization. It rounds the gated result to
BF16 before computing FP8 values and FP32 scales, matching the separate
operations. KDA returns raw BF16 output for both single-token decode and
verification; its output norm belongs to this stage. MLA uses the same
stage without RMSNorm. Prequantized values and scales feed the output
projection directly. The same Triton implementation serves NVIDIA and AMD;
PDL is enabled only where supported.

`rmsnorm_quantize_fp8_group32` preserves the BF16 normalization boundary and
writes group-32 UE8M0 scales in the explicitly selected canonical, swizzled,
or packed layout. Packed scales use MN-major int32 words with the row count
padded to four; their column offsets use 64-bit arithmetic as that stride
grows with the batch. Only canonical scales support arbitrary row selection.
With `return_normalized=False`, the function omits allocating and writing
the BF16 normalized tensor and returns `None` in its slot when callers read
only FP8 outputs.

`MXFP8Rows` carries activation codes, scales and their layout across a
graph break. Use `leading(rows)` to take matching prefixes of codes and
row-addressable scales. An F8_128x4 tile interleaves four bands of 32 rows.
Its swizzled scale buffer must travel intact with the exact decode bucket.

## MN-major FP32 token-group scales

Explicitly selecting `override="trtllm_quantize_fp8_mn_major"` with
`granularity="token_group"`, `group_size=128` and `scale_encoding="float32"`
returns FP8 values and `[M, K / 128]` scales stored MN-major: the transpose of
a contiguous `[K / 128, M]` tensor. This kernel accepts BF16 matrix inputs and
does not support PDL. Values and scales match the canonical TRT-LLM quantizer
exactly. Only the scale storage changes; the FP8 activation data layout is
unchanged.

Here MN-major refers to scale storage: for activation scales, the M (token)
dimension is contiguous. It does not prescribe the weight matrix layout.
Rows are not padded, so MN-major storage alone does not guarantee TMA
alignment.

The TRT-LLM kernel writes either layout directly, so neither entry copies its
scales. The TRT-LLM CuTe DSL block-FP8 GEMM reads MN-major scales in place,
and the FlashInfer TRT-LLM FP8 MoE reads their contiguous `[K / 128, M]`
transpose.

Ordinary quantization requests token-major storage and excludes this entry
from ranked selection. Explicit `override` selects it; its implementation
validates the supported quantization parameters. Block-FP8 linear layers
select it when `mm_activation_scale_layout` reports that their GEMM reads
MN-major scales, and the FP8 MoE always does.

## DeepGEMM packed UE8M0

On SM100/SM103/SM107, `quantize_fp8(..., granularity="token_group", group_size=128,
scale_encoding="packed_ue8m0")` produces E4M3 codes and int32 scales with
shape `[M, ceil(K/512)]` and strides `[1, round_up(M,4)]`. Four exponent
bytes share each word. Quantization uses bit-level upward rounding of the
FP32 scale exponent, matching vLLM, and initializes all row/K padding in
the same launch. There is no separate transpose, pack or memset kernel.
PDL and CUDA Graph replay use the same implementation.

For 32-element groups (`group_size=32`, `scale_encoding="packed_ue8m0"`),
`triton_quantize_fp8_group32_packed_ue8m0` emits bit-exact V4.1 group-32 UE8M0
E4M3 codes `[M, K]` and MN-major int32 scales `[M, K / 128]` with strides
`(1, round_up(M, 4))` consumed directly by Blackwell `fp8_projection`
(DeepGEMM). `quantize_fp8_group32_packed_concat` quantizes a sequence of
`[M, K_i]` tensors directly into disjoint column slices of one contiguous code
matrix and one MN-major scale matrix without an intermediate `torch.cat`.

### CuTe DSL implementation

The BF16/group128/packed-UE8M0 path selects CuTe DSL by default on
SM100/SM103/SM107. Ordinary FP32-scale quantization uses the registered quantizers.
Eight lanes quantize each group of 128, using packed BF16 arithmetic and
FP8x2 conversion. The scale recipe floors absmax at FP32 `1e-10`, multiplies
by FP32 `1/448`, and rounds the exponent upward, matching SGLang's BF16
UE8M0 path. FP8 values and packed scales, including padding, are written in
one launch. This path does not support FP16 or ordinary FP32 scales.

The launcher uses 32 threads for a single row, 128 threads for 2–512 rows,
and 256 threads above that. Positive FP32 scale bits are rounded upward by
adding the mantissa mask before extracting the exponent. Saturating FP8x2
conversion supplies the output clamp and retains NaNs, avoiding a separate
BF16 clamp for each pair. Group absmax and the scale recipe are unchanged.
M and scale stride are runtime values; only K, thread count, PDL setting and
device identify a compiled executor. Warm each required executor before
CUDA Graph capture. PDL waits for the producer and signals after output
stores. The low-level `launch` accepts preallocated outputs for benchmarks
or graph owners; the registry wrapper allocates outputs like the other
quantizers and copies unaligned inputs when needed.

## Output gate and packed UE8M0

The CuTe DSL `output_fp8_quant_pack` implementation fuses a BF16 sigmoid gate or per-head RMSNorm with a
SiLU/sigmoid gate into group128 quantization on SM100/SM103/SM107. The
kernel rounds the gated result to BF16 before quantizing and writes packed
UE8M0 scales with zero padding. Each warp owns one head-row and uses a
hardware warp-max reduction for group absmax; inverse scales are built from
exponent bits. Static norm weights load before the PDL wait, while activation
and gate loads follow it. Rows and tensor strides remain runtime arguments.

`try_output_fp8_quant_pack` checks the input requirements and launches the
fusion when they hold. It returns `None` when callers need to run the separate
gate or norm and quantization operations.

The shared Triton MXFP4 index-row codec lives in `_triton_mxfp4.py`.
KV-cache writers and attention implementations use the same arithmetic without
importing attention backend registration from a cache helper.

On Ascend 950, V4.1 prefill can use the optional TileKernels RMSNorm and
per-token cast for the Q slice of the joint projection. It rounds normalized
rows to BF16 before group-32 E4M3 quantization. The dense projection can read
MN-major int16 exponent pairs directly. A row selection requests canonical
scale bytes instead. Different FP32 reduction orders can round a normalized
element to adjacent BF16 values.

## NVFP4 expert conversion during weight loading

`nvfp4_to_mxfp8` consumes canonical, low-nibble-first E2M1 expert weights,
linear E4M3 scales per 16 columns, and FP32 decode multipliers per row shard.
Separate gate/up multipliers remain separate. It multiplies block and global
scales in FP32, dequantizes, rounds to BF16, then quantizes groups of 32 to
E4M3 with UE8M0 ceiling scales. It does not use checkpoint input calibration
scales because execution dynamically quantizes activations.

The Triton conversion writes the new weights and scales directly, without a
full BF16 staging tensor. Its row-major outputs feed the registered `gluon`
MXFP8 MoE provider directly, without shuffling. The provider calls this
conversion from its weight-preparation hook for gfx950 execution.
For more information about the provider's supported activation, routing, and
parallelism contract, see
[MoE operations](../moe/README.md#amd-nvfp4-checkpoint-experts).
