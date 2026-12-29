# TokenSpeed-Kernel-NPU

TokenSpeed-Kernel-NPU contains Ascend-specific implementations used by
TokenSpeed. Applications import operators from `tokenspeed-kernel`, which owns
registration and dispatch to this package.

Implementations include paged MHA, dense and sparse MLA, DSA, normalization,
RoPE, activation and GEMM operations, MoE, W4A4, sampling, and context-parallel
cache transport. For more information, see the
[operator sources](python/tokenspeed_kernel_npu/ops). Some paths require
additional `flash_ops` or OPP operators. An implementation in this package
doesn't imply CI coverage for every model or configuration.

## Development environment

Use the prepared model CI stack and source checkout paths below to develop and
run Ascend NPU workloads.

### Prepared model CI stack

The ARM64/Python 3.12 model CI path uses a prepared Ascend runner environment.
The published
[NPU runner image](https://hub.docker.com/r/lightseekorg/tokenspeed-runner-npu)
provides the following stack:

| Component | Version |
| --- | --- |
| CANN | 9.2.0 |
| PyTorch / TorchNPU | 2.13.0+cpu / 2.13.0 |
| Triton / Triton-Ascend | 3.6.0 / 3.6.0 |
| Transformers | 5.12.0 |
| Apache TVM FFI | 0.1.13.post3 |
| protobuf | 6.33.5 |
| pytest | `>=8.3.2,<9` |

Use a compatible Ascend host driver and expose the allocated NPU devices to the
environment. PyTorch's `+cpu` build is intentional: TorchNPU supplies the NPU
backend.

### Set up the source environment

From the repository root of a prepared environment, run:

```bash
# Source the matching CANN environment if your container has not done so.
source "${ASCEND_HOME_PATH:?Set ASCEND_HOME_PATH to your CANN installation}/set_env.sh"
bash test/ci_system/install_deps_npu.sh
export PYTHONPATH="$PWD/python:$PWD/tokenspeed-kernel/python:$PWD/tokenspeed-kernel-npu/python:$PWD/tokenspeed-scheduler/python${PYTHONPATH:+:$PYTHONPATH}"
python3 -m tokenspeed.cli serve --help
```

The [model installer](../test/ci_system/install_deps_npu.sh) preserves the
image's accelerator packages, protobuf, and pytest. It installs runtime
dependencies from `python/pyproject.toml` and builds the native engine from the
same checkout. It selects CPU torchvision to match CPU torch and checks
`PreTrainedModel` imports before serving. A CUDA-linked torchvision wheel can
otherwise fail with `operator torchvision::nms does not exist` on this stack.

The runtime and kernel modules are loaded from the checkout through
`PYTHONPATH`; the installer doesn't install them in editable mode. It expects
compatible image packages and doesn't install CANN or the host driver. Keep the
image's pytest 8 requirement for Triton-Ascend instead of replacing it with the
runtime project's development-test pin.

### Package compatibility and optional dependencies

The standalone [package metadata](pyproject.toml) pins Triton-Ascend 3.2.1 for
compatibility with the earlier runtime stack. Don't run an unconstrained
package installation over the model CI environment described earlier; use the
source paths instead.

For the optional Ascend Memory Saver package, PTA requirements, and startup
instructions, see the [serving guide](../docs/serving/ascend-memory-saver.md).

## Operator behavior and optional dependencies

The following sections summarize Ascend-specific operator behavior, precision
contracts, and optional runtime packages.

### Attention and normalization

Per-head Q/K normalization uses native RMSNorm. RoPE supports K-only updates
and casts only the cache rows selected by the current positions. Block-draft
MHA dispatch exposes a `block_draft` trait so providers can register noncausal
block implementations. Decode and schedule calls require an explicit
`block_draft` value: `False` for ordinary decode and `True` for draft blocks.

Index-K RMS normalization uses the checkpoint's `rms_norm_eps` in both the
composed path and the fused decode prologue.

RMSNorm accepts FP32 checkpoint scales with BF16 activations. It promotes mixed
inputs for the CANN operation and returns the activation dtype, preserving the
caller's output buffer and residual storage.

### Over-embedding

LongCat OE host-table registration and packed lookup use the `custom` Torch
namespace supplied by the unified `flash_ops` `.run` installation. Source that
installation's environment script before starting the engine. Missing current
operators fail during model preparation; retired namespace aliases aren't used.

### MoE and activation

The BF16 local-expert chain keeps FP32 router coefficients through
`FinalizeRouting`. Expert GEMM inputs, weights, and outputs remain BF16;
routing coefficients aren't rounded to BF16 before the weighted sum.

The runtime's unclamped `SiluAndMul` uses the fused NPU SwiGLU operator through
`tokenspeed-kernel`, including shared-expert FFNs. Clamped activations keep the
native FP32 calculation; FP8 output is unsupported on NPU.

The Ascend plugin prepares a `W4A4GroupedPlan` for prefill. Fused decode and
prefill share weights for NN checkpoints. For an NT checkpoint, the loader
keeps decode's NZ layout and packs output channels into INT4 words for prefill
GMM. Prefill encodes official GMM scales once, then executes Cube FlatQuant,
official InitRouting, GMM13, SwiGLU, Cube FlatQuant, GMM2, and FinalizeRouting.
The caller supplies token-major expert IDs, route weights, and its local expert
interval. InitRouting copies packed INT4 bytes and FP32 scales with one
permutation; group-aware consumers skip unused capacity rows. The
implementation doesn't pad tokens and supports both NZ orientations.

This composed implementation isn't a fallback when the fused decode kernel
rejects a shape. Official GMM's BF16 epilogue rounds intermediates differently
from fused vector dequantization.

### DSA and MLA

Ascend BF16 DSA prefill uses `mlp_lightning_indexer` with FP32 score weights
and `sparse_mla_attention_prefill`. Build both OPP operators alongside the
decode operators. Prefill keeps token-local queries and all heads; there's no
query/output AllToAll or TopK/LSE exchange. Persistent KV remains
owner-sharded.

The CANN 9.0/A2 CP runtime uses an isolated official HCCL process group. The
packaged `custom::npu_dsa_cp_metadata.out` operator prepares compact page
tables, cumulative lengths, causal scans, and current-page aliases once per
batch. Triton kernels gather cache rows and commit current rows without
changing bits. For ownership and sizing, see
[DSA and MLA prefill transport](#dsa-and-mla-prefill-transport).

Ascend dense MLA prefill reuses this ABI with only the 576-wide KV plane. It
allocates no Index-K plane and retains the original head-sharded weights.
Historical KV gathers can start in preceding KDA layers. After the local QKV-A
projection and norms, the runtime gathers current KV, then gathers normalized Q
latent over TP and runs QB projection for this rank's heads. The receive table
aliases aligned current pages and stitches boundary pages in the fused
current-row store.

Each rank expands all visible KV with its own KV-B weight, calls the dense MLA
attention once per request, and projects its local-head output with the
original O shard. CommManager retains the output ReduceScatter. No
additional LSE merge or complete-weight copy is needed. Causal attention with a
cached prefix uses bottom-right alignment. CPU scheduler lengths pass directly
without a device length readback.

MLA decode partial packing reuses its compiled kernel across changing batch
sizes and preserves empty-shard masks during graph replay.

## Tests and model serving

Validate operator behavior with pytest and check end-to-end serving through the
model evaluation workflow.

### Run operator tests

Run tests inside an allocated NPU environment with the CANN environment and
source paths configured as described earlier. The full operator directory
includes paths that need additional custom operators, so install their matching
`flash_ops` or OPP packages before running the complete suite:

```bash
python3 -m pytest -q tokenspeed-kernel-npu/test
```

The automated [operator CI](../docs/operations/npu-operator-ci.md) selects
`scatter` and `virtual_slots_to_local` through its
[manifest](../test/ci/npu/manifest.json). It runs accuracy before performance
and records performance without a latency threshold. This CI job doesn't run
the full pytest suite shown earlier.

### Evaluate model serving

The `model-test` job of the
[Ascend NPU Tests workflow](../.github/workflows/ascend-npu-tests.yml) runs
[Qwen3-0.6B GSM8K](../test/ci/eval/qwen3-0.6b-evalscope-gsm8k-npu.yaml) with the
following configuration:

- One NPU with BF16, eager prefill and decode, and greedy sampling
- A pre-staged local checkpoint with thinking disabled
- 100 examples, four concurrent requests, and a 1,024-token generation limit
- An accuracy floor of 0.60

For the matching launch and request commands, see
[Launch on Ascend NPU](../docs/guides/getting-started.md#ascend-npu). This task
doesn't establish coverage for ACL Graphs, multi-NPU serving, or optional
custom-operator paths.

## Implementation notes

These notes document internal buffer management, hardware-specific execution
paths, and runtime adapters.

### DSA and MLA prefill transport

Context-parallel prefill transport shares a persistent workspace across layers
to gather historical KV pages and commit current rows.

#### Workspace and communication

The transport borrows an isolated HCCL group for cache owners and allocates one
persistent Torch tensor. Startup checks its bytes against the cache recipe's
reservation. All layers of one backend reuse it; history length changes only
views, with no allocation on the forward path. PyTorch owns allocation and page
policy, and the workspace appears in its memory statistics.

Synchronous HCCL submissions order their internal stream before subsequent work
on the executor stream. The transport adds no user-managed communication
stream, per-layer synchronization, or permanent stream identity restriction.

Each attention layer gathers history at entry, then gathers current rows and
commits them to the cache. Execution-stream order protects the shared Torch
buffers across successive layers. The executor synchronizes before workspace
handoff or teardown. The process-group manager owns the communicator.

#### History and current-row packing

History includes only referenced pages, deduplicated by owner. The transport
accepts two physical KV row widths declared by
`AscendQCPPrefillWorkspaceLayout.kv_row_bytes`: 1,152-byte native BF16 rows
(`bfloat16[..., 576]`, 576 16-bit words) and 672-byte DAV_2201 C8 packed INT8
rows (`int8[..., 672]`, 336 16-bit words). One gather kernel copies cache rows
into separate KV and optional Indexer-K128 send planes. HCCL receives each
plane directly at its final attention address (reinterpreting packed INT8 rows
as 336-word BF16 views for uneven all-gathers), so there's no whole-history
packet to unpack. For degree one, the gather kernel writes the attention planes
directly. Cold prefill skips history work.

The kernel checks each 32-row tile for contiguous source slots and copies a
matching run as one span. Arbitrary slot order keeps scalar row addresses; page
order and tail lengths don't change the copied values.

With an index plane, current rows pack Indexer-K128 and KV into 704 16-bit
words per row for BF16 KV or 464 16-bit words per row for C8 INT8 KV. Without
an index plane (split DSA or MLA), single-plane KV carries 576 words (BF16) or
336 words (C8 INT8) directly without launching the packing copy. One uneven
collective carries actual rows, then one kernel writes the padded current
attention region, compact partial pages, and persistent owner caches. Complete
current pages alias their attention region. Integer (`int16`) views preserve
every bit of the physical row during copies—including BF16 NaN payloads as well
as packed INT8 codes, scales, RoPE, and alignment padding. Cache inputs accept
contiguous `[rows,width]` and `[rows,1,width]`.

Packing and current writes also use 32-row tiles. Direct rows that share one
contiguous ownership block reuse unpacked values for a bulk cache write.
Partial pages and irregular slots retain per-row writes, including valid rows
in a tile that crosses the cache extent. Both planes stay in the same kernel.

#### Capacity sizing

For history capacity `H`, current capacity `C`, group degree `D > 1`, and null
rows `N`, define `A = ceil(C / (128 D)) * 128 D` and `S = max(H, ceil(C / D))`.
The allocation is `2 * width * (N + H + A + S + C)` bytes. `S` covers an entire
batch's pages on one owner; page placement doesn't need to balance one batch.
Degree one needs only `C` send rows and no receive space.

The cache recipe page-rounds `chunk_prefill_kv_size`, or the model context
length if omitted, to obtain `H`. The scheduler enforces this summed KV-page
bound, including cached prefixes. Decode history distribution is unchanged.

#### Transport testing

Run `test/test_mla_cp_transport.py` with `torchrun` and an explicit
`TEST_OUTPUT` directory. It checks shared history, empty and uneven owners,
both planes, singleton-head shapes, partial pages, and repeated layer reuse.
CPU buffer tests use real Torch storage and substitute unavailable kernels and
collectives; they don't establish hardware correctness or full-model serving
capacity.

#### Fused decode communication

Prepared fused decode retains the `npu_dcp_merge_topk` and
`npu_dsa_merge_lse_direct` communication operators. Errors propagate without
retrying through another implementation.

#### Empty-history LSE handling

Variable-length MLA converts FIA's empty-KV LSE sentinel to the partial-state
identity before returning it through the registry. The request's query rows
have zero output and natural-log LSE `-inf`. Cumulative Q/KV endpoints determine
those rows, including mixed batches and history loops where only one request
has keys. Nonempty rows keep their original output and LSE. Repeated prefix
merges therefore preserve a zero-history request's current causal result.

### DeepSeek V4.1 on Ascend 950

Running DeepSeek V4.1 on Ascend 950 requires pinned native decode wheels and
model-specific MoE, attention, and indexing paths.

#### Build native wheels

Build the decode wheels with the worker's ARM64 Python 3.12, CANN 9.3, PyTorch
2.13.0, and TorchNPU 2.13.0 environment. Ascend DeepGEMM also needs matching
DeepJIT, DeepEP-Ascend, and SHMEM runtime libraries. The
[pinned build script](third_party/dsv41/build-wheels.sh) checks out DeepSelect
`e90f113`, DeepGEMM-Ascend `fd5d22d`, and FlashMLA `bfba1fd`, then initializes
their pinned submodules. Supply the `aclnnGemmSyrkGetWorkspaceSize` signature
from your CANN headers:

- Choose `syrk-with-output-dtype` if the output data type argument precedes
  workspace size.
- Choose `syrk-without-output-dtype` for the original signature.

```bash
bash tokenspeed-kernel-npu/third_party/dsv41/build-wheels.sh "$PWD/ascend-wheels" syrk-with-output-dtype
python -m pip install --no-index --no-deps --force-reinstall "$PWD"/ascend-wheels/*.whl
```

The script applies the
[FlashMLA page-planar reader](third_party/dsv41/flashmla-page-planar.patch)
and, when selected, the
[DeepGEMM CANN signature change](third_party/dsv41/deepgemm-syrk-output-dtype.patch).
A stock FlashMLA wheel with the same version lacks `decode_page_planar`. Paged
full decode requires DeepSelect's per-row `end` and `return_value` API and
supports fewer than 2,097,152 score columns per row.

#### MoE and mHC execution

For MXFP4 routed experts, use `--moe-backend mega_moe` with MoE TP 1 and an EP
process group. The expert intermediate size must be at least 512 and a multiple
of 256. The kernel takes precomputed top-k IDs and weights. It packs routed
weights and compatible FP8 shared experts into their checkpoint parameter
storage and shares one symmetric communication buffer across sequential layers
of the same geometry.

V4.1 routes text tokens from BF16 hidden states using DeepGEMM-Ascend MegaGate.
The expert correction bias affects selection. Expert outputs use the six
selected unbiased scores after normalization and routing scale. Prefill
benchmarks can also request native random routing from MegaGate. The
[MoE operator documentation](../tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/README.md#ascend-950-megamoe-inputs)
describes its mask, output buffers, and how to enable native random routing.

The native shifted mHC operator combines the previous sublayer output with its
residual and computes the next layer's mixture coefficients. The attention
handoff can also return group-32 FP8 activations and packed scales for the Q/KV
projection. During prefill, the FFN handoff can write BF16 for the router and
group-32 FP8 activations and scales into MegaMoE's input buffers.

#### Sparse attention

Sparse attention passes the compact BF16 prefill workspace to Ascend FlashMLA.
Fused decode reads selected SWA and global KV records directly from
TokenSpeed's page-planar caches. It uses separate data and scale planes at the
page stride.

#### Indexer and compression

On ratio-2 KV source layers, the compressor and index head weights share a BF16
GEMM when both consume the same rows. The two compressor outputs retain FP32
precision for pooling. The index head weights round to BF16.

The ratio-2 KV compressor pools all query rows in one Triton launch. Each row
reads its predecessor from this batch or the strided LCM tail. Inactive rows
produce zero. The kernel rounds pooled values to BF16 before the optional
RMSNorm. A separate scatter publishes retained tail rows after all reads,
including when the scheduler reuses a page.

The V4.1 indexer uses DeepGEMM-Ascend to score MXFP4 index keys. Full prefill
with declared shared histories gathers each history once for dense MQA. Full
decode and verify can pass the page table and index field directly to paged
MQA. Both Ascend paged readers accept 64 rows of key codes followed by 64 rows
of scales in each page, with an independent byte stride between pages.

Long Reindex uses paged sparse MQA for up to 32 heads on ABI-compatible pages.
It maps each query's candidate blocks to physical pages and prepares fresh
native metadata because the metadata holds a snapshot of those keys. Eight-row
blocks in native padding alias a candidate. The final selection excludes
padding, duplicate blocks, holes, and future rows. Short candidate pools that
fit Top-K are selected whole. For other supported head counts or strided bytes
within a page, Reindex packs only nominated blocks for dense MQA.

### Sampling dispatcher

The Ascend sampler calls `torch.ops.custom` for filtering, categorical
sampling, greedy and speculative verification, and scratch allocation. Install
the matching `flash_ops` package; the adapter uses its registered operators
directly. Scratch tensors remain caller-owned across NPU graph replay.
Caller-supplied coins and the sampling arithmetic are preserved.
