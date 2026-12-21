# FP8 block storage with BF16 computation

Use FP8 block storage to keep E4M3 checkpoint weights and FP32 block scales
while computing with BF16 activations and general matrix multiplication (GEMM)
operations.

## Select the quantization mode

To use this format, select
`--quantization w8a16_fp8_block --dtype bfloat16` explicitly for an E4M3
checkpoint with FP32 128 × 128 block scales. Checkpoint metadata can use
`quant_method: fp8` or `quant_method: w8a16_fp8_block`; ordinary `fp8` execution
continues to use its existing activation policy.

Without an explicit quantization request, absent or `null` quantization metadata
leaves the model unquantized. For an explicit `w8a16_fp8_block` request on such
a checkpoint, the model must register `ModelProfile.create_online_w8a16_config`.
The factory returns a `W8A16Fp8BlockConfig` subclass with `serialized_source = False`.
The model owns source precision validation, layer selection, encoding and updates.
Only the model-provided `ignored_layers` apply. Online FP8 exclusions do not carry over.
The built-in linear method only consumes serialized weights. Existing checkpoint
metadata always takes precedence and must pass the serialized format checks.

## Checkpoint tensor layout

For a weight with shape `[N, K]`, each quantized matrix has the following
tensors:

| Tensor | Data type | Shape |
| --- | --- | --- |
| `.weight` | `float8_e4m3fn` | `[N, K]` |
| `.weight_scale_inv` | `float32` | `[ceil(N / 128), ceil(K / 128)]` |

Expert storage adds the expert dimension. The `modules_to_not_convert` and
`ignored_layers` fields retain mixed BF16 layers.

## Weight decoding and GEMM behavior

The loader preserves codes and scales. Immediately before GEMM, the decoder
multiplies the codes and scales in FP32 and rounds once to BF16. Activations and
the selected GEMM remain BF16. TokenSpeed keeps neither a persistent decoded
weight nor a regenerated encoding.

The linear method stores quantized weights, so fast paths that require an
ordinary unquantized BF16 weight reject the linear method.

## Execution constraints

The following constraints apply to kernel planning and selection:

- Merged projections and tensor-parallel shards require block-aligned
  boundaries.
- The numerical GEMM policy remains explicit through the existing kernel
  planner.
- The `rl-bitwise` envelope requires a batch-invariant BF16 GEMM implementation.
  When none is registered for the device and shape, layer construction fails.
- Mixture-of-experts (MoE) execution requires a registered kernel advertising
  `w8a16_fp8_block`. Unsupported backends fail selection.

## Dummy startup

`--load-format dummy` uses the checkpoint configuration without reading its
weight tensors. Dense and expert weights receive finite random E4M3 codes in
`[-1, 1]` and FP32 block scales of `0.001`, keeping decoded weights small.
Initialization uses bounded CPU scratch and writes into the existing owners;
the loader's later generic fill preserves both tensors. Real checkpoint loads
and online updates replace these values normally and retain scale validation.
Expert checkpoint loaders restore zero codes and unit scales in padding left
unwritten by the checkpoint, including TP tail and entirely empty shards, so
dummy values cannot contribute to inference after a real-weight update.
The same padding restoration applies to ordinary FP8 experts with FP32 block
scales, both for serialized FP8 checkpoints and for BF16 checkpoints quantized
during loading. Online quantization restores unit scales in whole padding
blocks without changing the scales of blocks containing real weights.

## Online updates and validation

Complete online updates must include both codes and scales. If you maintain a
model that uses this format, validate loaded operands after a complete update
and preserve canonical storage through memory release and resume.

The runtime tests cover dense reloads and numerical-policy admission. The shared
kernel tests cover irregular shapes, expert batches beyond `int32` element
offsets, and graph replay with changed codes and scales on supported GPU
vendors. Model providers own their numerical and lifecycle acceptance tests.
