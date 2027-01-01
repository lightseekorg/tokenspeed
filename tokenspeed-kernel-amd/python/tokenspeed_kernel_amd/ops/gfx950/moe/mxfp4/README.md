# CDNA4 MXFP4 MoE kernels

This package provides Gluon MoE kernels with MXFP4 weights for AMD
CDNA4/gfx950. It supports BF16, FP8, and dynamically quantized MXFP4
activation paths through two kernel families:

- **Staged package pipeline**: files directly in this directory. Separate
  kernel launches implement each stage, with precomputed top-k
  (`topk_ids` and `topk_weights`) as the interface between stages.
- **Fused single-launch family**: the `fused/` subpackage. Routing, GEMM,
  activation, and quantization are combined into as few launches as possible,
  using `RaggedTensorMetadata` and gather/scatter index tensors for
  communication.

The squared-ReLU expert routes of `relu2_moe_routes` (`relu2_routes.py`,
grouped by `relu2_routes_plan.py`) stand apart from both families; their
contract is in `tokenspeed_kernel_amd/ops/README.md`.

The fused dispatch policy in `fused/moe.py` is the entry point. It calls the
staged package for shapes where that implementation performs better, including
package prefill for `M >= 9` and staged MFMA decode. Dependencies therefore
point from `fused/` to the staged files, never in the reverse direction.

Both direct decode and E2M1 package prefill accept token-ordered, prequantized
activations. Package prefill reuses their packed data and gathers the existing
CDNA4 scales into route order instead of quantizing the BF16 input again.

Route-tiled GEMMs read an expert's weights once per route tile and preserve
token/slot order for intermediates and outputs. Each token has distinct top-k
expert IDs, so an expert gets at most one route per token. A power-of-two
route capacity bounds the token count. Up to capacity 128 each stage 1
program groups the routes itself from the top-k IDs. For larger capacities,
one grouping launch (`gluon_mxfp4_moe_route_groups_gfx950`) builds the
groups and stage 1 reads them (`PREGROUPED`). The grouping step writes
the route map and `(start, count, expert)` descriptors for stage 2.

The tile height (`block_m`) is 16 routes, except on EP4 from 56 rows,
where popular experts benefit from 32-route tiles. At capacity 64, EP4
uses separate specializations for 17-55 and 56-64 rows. Stage 1 also
specializes on capacity, while stage 2 shares one specialization across
56-128 rows. Most schedules stride over the device-side group count
with a fixed grid.

At 56-128 rows the EP4 gate/up projection uses `single_job` with
word-aligned scales. Each of 64 local experts can leave at most 31
unused slots at the end of a 32-route group. The host therefore launches
`floor((rows * 8 + 64 * 31) / 32) * 32` workgroups for 32 column tiles
per group. Each workgroup handles one tile or exits if its group is past
the actual count. No count needs to be copied back to the host.

For EP4 route tiles at 129-256 rows, stage 1 uses ordinary gate and up
weight loads for experts spanning multiple groups and streams the rest.

`fused/tuning.py:_ROUTE_TILE_CONFIGS` sets which shapes and rows take this path
and each GEMM's tile widths, waves, and how many K tiles' loads it keeps in
flight ahead of the MFMA (`PREFETCH_TILES`); the direct decode stage 1 takes
its depth per shape from `_DIRECT_STAGE1_PREFETCH_TILES`. Neither changes the
K accumulation order, so every schedule, and the direct decode and staged
package paths that serve the other rows, produce bitwise-identical results.

With 256 experts and intermediate width 512 per rank, both route-tiled
GEMMs load two weight scales per lane from one aligned word at 17-128
rows. With 64 local experts and intermediate width 4096, the gate/up
projection does this at 129-256 rows and the down projection at 56-128
rows. At 56-128 rows the gate/up projection reads four scales per word,
covering two N fragments 16 columns apart and two 128-element K steps.
Misaligned weight scales keep individual byte loads and a fixed grid.
Activation scales and the order of the scaled matrix products are unchanged.

The package prefill also runs as two calls split at the intermediate:
`gluon_mxfp4_sorted_gate_up_gfx950` writes sorted E2M1 rows into a caller
buffer and returns the sorted-route metadata, and
`gluon_mxfp4_sorted_down_gfx950` projects sorted rows through any down weight
laid out by `preprocess_sorted_down_weight`. The split sort is
deterministic (each expert's routes in top-k order), so expert TP ranks holding
different intermediate slices produce row-aligned outputs whose bytes and scale
panels concatenate along K into the full intermediate; a down weight split by
output columns then yields complete route values without a cross-rank sum.

At 192–256 rows, Muse Spark's TP4/EP4 plan uses the wide tiles for
prequantized E2M1 input, 4096 hidden and intermediate columns, and eight
routes per token across 256 experts. Both projections use the existing
weight cache policy. The scatter writes the local route map. Both
GDOT128 aliases must match the current weights and scales. If an activation
scale panel starts at a byte offset that is not divisible by four, the
plan keeps route tiles. Generic plans retain route tiles because more
uniform routing can favor smaller tiles.

At 257–288 rows, the deferred EP4 path for prequantized E2M1 input
(4096 hidden and intermediate columns, 64 of 256 experts per rank, top-8)
uses one histogram and prefix scan before scattering the routes. The
scatter also writes each local route's original slot and −1 for nonlocal
routes. The two wide GEMMs keep their existing tiles and reduction order.

For full 16,384- or 24,576-row prefill chunks, the deferred EP4 path can
return half of each owner's rows while the second down projection pass
runs. Each half holds 16 or 24 chunks of 1,024 routes. The sort visits
those chunks first for every expert and keeps the original token and
slot IDs. The first pass completes any 64-row tile that crosses the
boundary. Both passes share one route buffer and one local route map.
A second stream writes late tiles while the caller reduces the early
rows. The caller joins it before consuming late rows or reusing storage.

For the staged package's second GEMM, TP uses direct BF16 atomic accumulation
through 2048 tokens with E2M1 activations (64 with E4M3), and scratch-plus-FP32
reduction at larger sizes. E2M1 atomics use adjacent column pairs per lane and
column-first workgroup order. They remove the partials buffer and separate
reduction, but retain an output-clear launch on every invocation, including
graph replay. BF16 atomic summation is order-dependent and rounds after each
route, unlike FP32 reduction. EP uses atomic accumulation because each rank
owns only a sparse subset of the routed experts.

## Staged package files

| File | Role |
| --- | --- |
| `__init__.py` | Package exports: the stage invokers, the top-k route entries, the prefill weight aliases, and the scale gather. |
| `prefill_stage1.py` / `prefill_stage2.py` | Block-ragged MXFP4/MXFP8-activation, MXFP4-weight prefill GEMMs (gdot128-preshuffled weights). |
| `decode_stage1.py` / `decode_stage2.py` | A4W4 direct and route-tiled MFMA GEMMs. Stage 1 fuses SwiGLU and optional quantization; deferred execution preserves individual stage-2 route outputs. |
| `decode_common.py` | Direct CDNA4 MFMA primitives shared by both decode stages: tile addressing, MXFP4 operand loads, `mfma_scaled`, the K loop (optionally pipelined), and the compact scaled-upcast scale tile `situ_decode.py` reuses. |
| `routing.py` | Fused dense top-k route kernels (softmax, sigmoid-bias, and a prefill variant); output is top-k only, **not** ragged metadata (contrast `fused/routing.py`). |
| `moe_sorting.py` | Block-aligned expert sort for grouped GEMMs. |
| `situ_decode.py` / `situ_grouped.py` | A16W4 in-situ expert-parallel paths: route-direct warp decode reads linear or gdot128 weights, while the contiguous-EP grouped GEMM reads linear weights. |
| `latent_shared_decode.py` | Latent shared-expert decode entry. |
| `n16_weights.py` | N16 expert bank shared by the N16 pipelines (`mxfp4_gemm.py`, `prefill_mxfp8.py` / `mxfp8_gemm.py`, N16 `situ_decode.py`): lane-ordered 1 KiB blocks of 64-byte K chunks per 16-row group, word-packed scales, checkpoint-update loaders. |
| `mxfp4_gemm.py` | Dynamic-MXFP4-activation (A4W4) SiLU experts on N16 weights, the E2M1 counterpart of `mxfp8_gemm.py`: quantization with a fused route grouping (one program up to 8192 routes; above, per-chunk expert counts in the quantization launch and one sort launch), gate/up GEMM with fused SiLU-and-mul and MXFP4 requantization, down GEMM, slot-order combine (into a caller's destination, such as producer-direct all-reduce memory, when given) or deferred per-route outputs; decode stages read each expert's weights once into registers, block stages serve prefill (all batch sizes); optionally runs the layer's shared expert as one more expert, read in place from the dense MXFP4 weights. The decode or block schedule, and whether decode stage 1 keeps weights in registers or streams them, is picked per route set from the expert shapes, the route count and the GPU's compute units. |
| `quantize_gluon.py` | Leaf Gluon helpers for MXFP4/MXFP8 tile quantization and CDNA4 scale stores shared by staged and fused kernels. |
| `scale_layout.py` | Single source of truth for the CDNA4 MXFP4 scale swizzle (constants, swizzle/predicate/allocator helpers). Leaf module: torch only. |
| `scale.py` | Activation-scale gather into sorted-route order for the package stages. |
| `preprocess.py` / `weight_preprocess.py` | Offline weight interleave, scale swizzle, gdot128 preshuffle, package-prefill aliases. |

## `fused/` subpackage

Organized by approach; every module states which regime owns it:

| Module | Role |
| --- | --- |
| `moe.py` | Model-facing fused entries + dispatch policy (which kernel runs at which batch size). Start reading here. |
| `gemm_api.py` | Per-GEMM entries: dispatch GEMM + fused SwiGLU, combine GEMM, ragged-matmul router. |
| `pipelined_program.py` | Pipelined ragged GEMM program aggregates: `MoEConfig`, async-copy descriptors, pipelined / slice-MN / slice-N shapes. |
| `pipelined_kernel.py` | Pipelined ragged GEMM tile runners, tile compute body, kernel entry. |
| `medium_decode.py` | M=8/16 single-buffer direct-load body (runs under the pipelined kernel's `IS_MEDIUM_DECODE` constexpr switch). |
| `warp_decode.py` | `M <= 4` FP8 × MXFP4 two-stage warp decode (in-kernel top-k, split-K stage 2). |
| `routing.py` | Single-launch route kernels emitting full ragged metadata + gather/scatter + gate scales; torch references; capability predicates. |
| `quantize.py` | FP8 and dynamic-MXFP4 activation quantization (optionally fused with routed gather). |
| `launch.py` | Host launch marshaling for the pipelined kernel; AMDGCN static-profile / spill checks. |
| `tuning.py` | Shape-based grouped MoE configurations, block autotuning and launch heuristics. |
| `_common.py` / `_layouts.py` | Shared host floor (constants, ragged helpers, wrapped-tensor extraction) and shared constexpr layout factories / device helpers. |

Files with the same name at both levels intentionally serve the same role for
their respective kernel family. Use the import path to distinguish the staged
and fused implementations.
