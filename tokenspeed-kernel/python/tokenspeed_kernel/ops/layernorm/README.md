# Beam layernorm kernels

Beam calls two of its norm kernels directly (`tokenspeed/runtime/models/beam.py`):

- the residual boundary: `triton.rmsnorm(x, weight, eps, residual=residual,
  round_residual_sum_bf16=True, x_scale=..., residual_scale=...)`, one launch of
  the shared kernel's residual arm with the sum (and, with the depth-scale pair,
  both products) rounded to BF16 as Torch's BF16 statements round them, on NVIDIA
  SM90 and newer where its guard admits the call (the Torch statements elsewhere);
- the sliding layers' Q/K norm: `triton.fused_qk_rmsnorm_rope(...)`, the per-head
  RMSNorm rounded to the input dtype, then full NeoX RoPE in FP32, on every GPU,
  with `dequant` for an unscaled FP8 GEMM's output.

The NoPE layers' Q/K norm is a registered operator because its selection
chooses by shape.

## QK RMSNorm SSMax operator

`qk_rmsnorm_ssmax.qk_rmsnorm_ssmax(q, k, q_weight, k_weight, eps, positions, *,
solution, override) -> (q_out, k_out)` is the NoPE branch of Beam's
`BeamAttention.prepare_qkv`: `BeamRMSNorm` on the query heads and on the key
heads—the shared kernel `triton.rmsnorm(x, weight, eps,
residual=None, out=None, enable_pdl=None)` on `[tokens, heads,
128]` views—followed by `apply_ssmax_root10(q, positions, 1, 2048.0)`, the
FP32 scale `exp(0.1 * log1p((p + 1) / 2048))` per token applied to the widened
BF16 query and rounded once. `solution` and `override` are keyword-only without
defaults. The facade validates only what the statements already required (a
head dimension, one `[head_dim]` weight per norm, widths that are multiples of
it, one token count, `[tokens]` positions, one device), selects
(`select_qk_rmsnorm_ssmax_kernel`) with the dtype signature, the feature `dequant`
when the call passes it and the traits of `qk_rmsnorm_ssmax_traits`, refuses a
kernel of another operator, records the shape capture and the kernel scope,
and returns the kernel's `(q_out, k_out)` pair: fresh contiguous BF16
`[tokens, heads * 128]` tensors. `positions >= 0` is the caller's contract on both kernels, as it is for
`apply_ssmax_root10`; it is never read on the host (the product path runs under
CUDA-graph capture).

| kernel | solution / band | admits | body |
| --- | --- | --- | --- |
| `torch_qk_rmsnorm_ssmax` | `torch`, PORTABLE | every shape of the BF16 q/k/weights x int32/int64 positions signatures, any device the shared kernel runs on | `BeamRMSNorm.forward` for `residual=None, out=None` on the q heads and on the k heads (the same `rmsnorm(...)` call with the module's weight and eps), then the three statements of `apply_ssmax_root10` with Beam's constants—the NoPE branch transcribed; 2-D views of the fresh 3-D tensors |
| `triton_fused_qk_rmsnorm_ssmax` | `triton`, SPECIALIZED, NVIDIA SM90 and newer | traits `tokens_min {1}`, `head_dim {128}`, `heads {(48, 8), (24, 4), (12, 2), (6, 1)}`, `ndim {2}`, `unit_stride`, `rows_disjoint`, `weights_contiguous`, `positions_contiguous`, `eps_ok`, `is_cuda`: BF16 rank-2 `q`/`k` with a contiguous last axis and token strides covering the row (Beam's `qkv.split` column views or contiguous), the pair `(48, 8)`, `(24, 4)`, `(12, 2)`, or `(6, 1)`, contiguous BF16 `[128]` weights, contiguous int32/int64 `[tokens]` positions, a finite positive `eps`, `tokens > 0`, every tensor on one CUDA device; a by-name call outside them raises (`qk_rmsnorm_ssmax_rejection`) | `qk_rmsnorm(q, k, q_weight, k_weight, eps, weight_offset=0.0, ssmax_positions=positions)`: one launch of `_fused_qk_rmsnorm_kernel` with `ROUND_AFTER_AFFINE=True, SSMAX_INKERNEL=True` |

The keyword `ssmax_positions` of `triton.qk_rmsnorm` (default `None`) maps to
the two kernel constexprs `ROUND_AFTER_AFFINE` and `SSMAX_INKERNEL` (last,
defaulted `False`): the affine output `x * inv_rms * w` is rounded once to BF16
(the value the eager norm stores), the Q rows are multiplied in FP32 by the
scale computed in the kernel from the token's position with the CUDA math
library (`libdevice.log1p` / `libdevice.exp`, the multiply by `2^-11` as the
exact form of the division by 2048) through one inline `mul.rn.f32` (IEEE round
to nearest, no FTZ, no contraction) and stored once as BF16; the K rows are
stored unchanged. The constants (offset 1, denominator 2048, exponent 0.1) are
Beam's and fixed in the kernel. A `False` constexpr emits no code for its
block, so the default specialization of every launch—the
`qk_rmsnorm` callers of the other models—is unchanged (only the Triton cache
key gains the two constexprs). The host
checks the positions vector's shape, layout, dtype, and device (the memory
safety of the in-kernel load); the operator guard states the full admission.

The admission of the Triton kernel is declared twice on purpose: as spec traits
and a capability for ranked selection, and as the host guard for a by-name
override. The selection is a real choice on SM90 and newer: the fused kernel
serves the per-rank head pairs `(48, 8)` (TP1), `(24, 4)` (TP2), `(12, 2)`
(TP4), and `(6, 1)` (TP8); TP16 keeps the torch kernel.

The fused kernel's scale equals Torch's CUDA result bit for bit on every position
of `[0, 2^20]` for int32 and int64 positions (measured, zero mismatches), and the
two kernels agree byte for byte on `q_out` and `k_out`. Tests:
`test/ops/layernorm/test_beam_norms.py` (CPU: the selection) and
`test/nvidia/ops/layernorm/test_beam_norms_cuda.py` (NVIDIA SM90 and newer: the
bytes).

## Explicit output precision and L2 clipping

`precision.rmsnorm_precision` normalizes in FP32 and stores an explicit output
dtype, such as BF16 from FP32 depth mixtures or weightless per-head value norms.
CUDA inputs select its registered Triton implementation; other devices run the
Torch equation. The Triton kernels round `rsqrt` as `torch.rsqrt` does on the
same GPU: the approximate instruction on CUDA, correctly rounded on ROCm.

`precision.l2_clip` keeps vectors below the threshold and rounds the clipped
result to the input dtype before the optional FP32 token multiplier, which
rounds again. A fused expression that rounds only once produces different
results. This is a Torch equation; on GPUs,
`attention.rmha.rel_mha_head_norms` clips the attention heads in its fused
kernel.

## RMSNorm backend opt-in (NVIDIA)

`rmsnorm(x, weight, eps, residual=None, out=None)` keeps one contract on every
platform: the normalized tensor (`out` itself when given), or with `residual`
the in-place fused add returning `(x, residual)`; `residual` and `out` together
raise. Its NVIDIA backend is FlashInfer by default, and that default is
unchanged. Starting the process with
`TOKENSPEED_KERNEL_RMSNORM_BACKEND=cute_dsl` is an experimental opt-in that
selects the CuTe DSL kernels of `cute_dsl.py` instead. The variable is read
once, when this package is imported on NVIDIA, and rebinds the facade's two
backends, so the default path gains no check or import; AMD and Ascend do not
read it. Any other non-empty value, or `cute_dsl` on an architecture other than
SM100 and SM103, raises at import.
Only calls through this facade are routed: `gemma_rmsnorm` and call sites that
import a solution module keep their kernels.

With the opt-in, a call launches `cute_dsl.rmsnorm(x, weight, eps, out=out)` or
`cute_dsl.fused_add_rmsnorm(x, residual, weight, eps)` when all of these hold,
and the existing FlashInfer backend otherwise:

- `x` is a contiguous rank-2 BF16 CUDA tensor `[rows, hidden]`, `hidden` a
  multiple of 128 in `[128, 8192]`, its data 16-byte aligned; `rows` may be 0;
- `weight` is a contiguous BF16 `[hidden]` tensor on `x`'s device, 16-byte
  aligned;
- `eps` is a positive Python float;
- `out`, when given, is `x` or has `x`'s shape, device and layout, its memory
  either exactly `x`'s or disjoint from it;
- `residual`, when given, has `x`'s shape, device and layout and shares no
  byte with `x`.

An admitted call never falls back: an error of the CuTe DSL kernels propagates.
They follow `pdl_enabled()`; capture a CUDA graph only after a warmup call has
launched them. The conditions restate the contract of `cute_dsl.py`; change the
two together.

One requirement of that contract is not a routing condition: `weight` must
share no byte with a tensor the call writes. That is `out`, which is `x` itself
for the in-place call, or both `x` and `residual` with the fused add. Rows are
normalized concurrently, so a weight such as `x[0]` or `residual[0]` would be
overwritten by its own row while other rows still read it. The kernels raise
`ValueError` for such a call, and because it is admitted, the facade raises it
too instead of running the call on FlashInfer.

## Gemma RMSNorm operator

`gemma_rmsnorm(x, weight, eps, residual=None)` is `GemmaRMSNorm.forward`: the
norm scaled by `1 + weight` in FP32, and with `residual` the fused add that
normalizes the FP32 sum, writes the norm into `x` and the rounded sum into
`residual`, and returns both. The facade selects by the dtype of `x` and calls
the kernel with `(x, weight, eps, residual)`.

| kernel | solution / band | admits | body |
| --- | --- | --- | --- |
| `flashinfer_gemma_rmsnorm` | `flashinfer`, PERFORMANT, NVIDIA | BF16, FP16 | FlashInfer's `gemma_rmsnorm` / `gemma_fused_add_rmsnorm` |
| `triton_gemma_rmsnorm` | `triton`, PORTABLE | BF16, FP16, FP32 | `grouped_gemma_rmsnorm` with one group per row / `add_rmsnorm(gemma=True)` on `[rows, N]` views (strided column slices stay views) |

Tests: `test/ops/test_layernorm.py` (both kernels, and no recompilation of the
Triton kernels across batch sizes).

## NextN input RMSNorm

`nextn_input_rmsnorm(embed_weight, input_ids, positions, hidden_states,
enorm_weight, hnorm_weight, eps, *, column_start, width)` builds a column
window of a NextN (MTP) layer's `eh_proj` input, `[enorm(e) | hnorm(hidden)]`
with `e = embed_weight[input_ids]`, zeroed where `positions == 0` when
`positions` is given (GLM-MoE-DSA's draft; DeepSeek's passes None). One launch
per row gathers the embedding from the whole table, normalizes only the halves
the window touches, and stores the window: the row-parallel `eh_proj` of
`DeepseekModelNextN` takes one window per attention-TP rank, so a rank of
TP4/TP8 normalizes one of the two inputs. Each norm uses `_rmsnorm_kernel`'s
arithmetic and layout (FP32 mean of squares over `BLOCK = next_pow2(hidden)`
lanes with the default four warps, `rsqrt(mean + eps)`, the weight multiply in
FP32, one rounding), so the window is bit-identical to `rmsnorm` of the
gathered rows and their concatenation. Ids outside the table are clamped, as
the unsharded embedding lookup clamps graph-capture warmup ids. Hidden size,
`eps` and the mask are compile-time; rows, the window start and width are
runtime.

Without `input_ids` (None), `embed_weight` holds the rows' embeddings already,
`[rows, hidden]` with any row stride (a vocab-parallel lookup's reduced rows),
and row `t` reads `embed_weight[t]`; the same kernel, `HAS_IDS` off.

Tests: `test/ops/test_nextn_input_rmsnorm.py` (every TP1-TP8 window bitwise
against the eager statements, strided hidden rows, clamped ids, no
recompilation across row counts).
