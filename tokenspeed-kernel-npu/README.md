# TokenSpeed-Kernel-NPU

TokenSpeed-Kernel-NPU contains the Ascend-specific implementations used by
TokenSpeed. Applications import operators from `tokenspeed-kernel`, which owns
registration and dispatch to this package.

Implementations include paged MHA, dense and sparse MLA, DSA, normalization,
RoPE, activation and GEMM operations, MoE, W4A4, sampling, and context-parallel
cache transport. See the [operator sources](python/tokenspeed_kernel_npu/ops).
Some paths require additional `flash_ops`/OPP operators; having an implementation
in this package does not mean every model or configuration is covered by CI.

## Development environment

The ARM64/Python 3.12 model-CI path uses a prepared Ascend runner environment.
The published [NPU runner image](https://hub.docker.com/r/lightseekorg/tokenspeed-runner-npu)
provides this stack:

| Component | Version |
| --- | --- |
| CANN | 9.2.0 |
| PyTorch / TorchNPU | 2.13.0+cpu / 2.13.0 |
| Triton / Triton-Ascend | 3.6.0 / 3.6.0 |
| Transformers | 5.12.0 |
| Apache TVM FFI | 0.1.13.post3 |
| protobuf | 6.33.5 |
| pytest | >=8.3.2,<9 |

Use a compatible Ascend host driver and expose the allocated NPU devices to the
environment. PyTorch's `+cpu` build is intentional: TorchNPU supplies the NPU
backend. For an existing prepared environment, run from the repository root:

```bash
# Source the matching CANN environment if your container has not done so.
source "${ASCEND_HOME_PATH:?Set ASCEND_HOME_PATH to your CANN installation}/set_env.sh"
bash test/ci_system/install_deps_npu.sh
export PYTHONPATH="$PWD/python:$PWD/tokenspeed-kernel/python:$PWD/tokenspeed-kernel-npu/python:$PWD/tokenspeed-scheduler/python${PYTHONPATH:+:$PYTHONPATH}"
python3 -m tokenspeed.cli serve --help
```

[The model installer](../test/ci_system/install_deps_npu.sh) preserves the image's
accelerator packages, protobuf and pytest, installs runtime dependencies from
`python/pyproject.toml`, and builds the native engine from the same checkout.
It selects CPU torchvision to match CPU torch and checks `PreTrainedModel`
imports before serving. A CUDA-linked torchvision wheel can otherwise fail
with `operator torchvision::nms does not exist` on this stack.
The runtime and kernel modules are loaded through `PYTHONPATH`; the installer
does not install the runtime or NPU kernel package in editable mode. It assumes
the compatible image packages are already present and does not install CANN or
the host driver. Keep the image's pytest 8 requirement for Triton-Ascend instead
of replacing it with the runtime project's development-test pin.

The standalone [package metadata](pyproject.toml) still pins Triton-Ascend
3.2.1 for the older stack. Do not run an unconstrained package install over the
model-CI environment above; use the source paths instead.

For the optional Ascend Memory Saver package, PTA requirements and startup
instructions, see the [serving guide](../docs/serving/ascend-memory-saver.md).

## Operator behavior and optional dependencies

Per-head Q/K normalization uses native RMSNorm. RoPE supports K-only updates
and casts only the cache rows selected by the current positions. Block-draft
MHA dispatch exposes a `block_draft` trait so providers can register noncausal
block implementations. Decode and schedule calls require an explicit
`block_draft` value: `False` for ordinary decode and `True` for draft blocks.

LongCat OE host-table registration and packed lookup use the `custom` Torch
namespace supplied by the unified `flash_ops` `.run` installation. Source that
installation's environment script before starting the engine. Missing current
operators fail during model preparation; retired namespace aliases are not used.

The BF16 local-expert chain keeps FP32 router coefficients through
FinalizeRouting. Expert GEMM inputs, weights and outputs remain BF16; routing
coefficients are not rounded to BF16 before the weighted sum.

The runtime's unclamped `SiluAndMul` uses the fused NPU SwiGLU operator through
`tokenspeed-kernel`, including shared-expert FFNs. Clamped activations keep
the native FP32 calculation; FP8 output is unsupported on NPU.

RMSNorm accepts FP32 checkpoint scales with BF16 activations. It promotes mixed
inputs for the CANN operation and returns the activation dtype, preserving the
caller's output buffer and residual storage.

The Ascend plugin prepares a `W4A4GroupedPlan` for Prefill. Fused Decode and
Prefill share the weights for NN checkpoints. For an NT checkpoint the loader
keeps Decode's NZ layout and also packs the output channels into INT4 words
for Prefill GMM.
Prefill encodes official GMM scales once and executes Cube FlatQuant before
official InitRouting, GMM13, SwiGLU, Cube FlatQuant, GMM2, and FinalizeRouting.
The caller supplies token-major expert IDs, route weights, and its local
expert interval. InitRouting copies packed INT4 bytes and FP32 scales with
one permutation; group-aware consumers skip unused capacity rows. No token
padding is added. Both NZ orientations are supported. This is an explicit
composed implementation, not
a fallback when the fused decode kernel rejects a shape. Official GMM's BF16
epilogue has different intermediate rounding from fused vector dequantization.

Ascend BF16 DSA Prefill uses `mlp_lightning_indexer` (FP32 score weights)
and `sparse_mla_attention_prefill`. Build both OPP operators alongside the
existing Decode operators. Prefill keeps token-local queries and all heads;
there is no query/output AllToAll or TopK/LSE exchange. Persistent KV remains
owner-sharded.

Index-K RMS normalization uses the checkpoint's `rms_norm_eps` in both the
composed path and the fused Decode prologue.

The CANN 9.0/A2 CP runtime uses an isolated official HCCL process group.
The packaged `custom::npu_dsa_cp_metadata.out` operator prepares compact page
tables, cumulative lengths, causal scans and current-page aliases once per batch.
Triton kernels gather cache rows and commit current rows without changing bits;
see [DSA/MLA Prefill transport](#dsamla-prefill-transport) for ownership and sizing.

Ascend dense MLA Prefill reuses this ABI with only the 576-wide KV plane;
it allocates no Index-K plane and retains the original head-sharded weights.
Historical KV gathers can start in preceding KDA layers. After the local
QKV-A projection and norms, current KV is gathered, followed by the normalized
Q latent gather over TP and QB projection for this rank's heads.
The receive table aliases aligned current pages and stitches boundary pages
in the fused current-row store. Each rank expands all visible KV with its own
KV-B weight, calls the existing dense MLA attention once per request, and
projects its local-head output with the original O shard. CommManager retains
the output ReduceScatter. No additional LSE merge or complete-weight copy is
needed. Causal attention with a cached prefix uses bottom-right alignment;
CPU scheduler lengths are passed directly, without a device length readback.

MLA decode partial packing reuses its compiled kernel across changing batch
sizes and preserves empty-shard masks during Graph replay.

## Tests and model serving

Run tests inside an allocated NPU environment with the CANN environment and
source paths configured as above. The full operator directory includes paths
that need additional custom operators, so install their matching `flash_ops`/OPP
packages before running the complete suite:

```bash
python3 -m pytest -q tokenspeed-kernel-npu/test
```

The automated [operator CI](../docs/npu-operator-ci.md) currently selects
`scatter` and `virtual_slots_to_local` through its
[manifest](../test/ci/npu/manifest.json). It runs accuracy before performance;
performance is recorded without a latency threshold. It is not the full pytest
suite above.

The `model-test` job of the [Ascend NPU Tests workflow](../.github/workflows/ascend-npu-tests.yml)
runs [Qwen3-0.6B GSM8K](../test/ci/eval/qwen3-0.6b-evalscope-gsm8k-npu.yaml):
one NPU, BF16, eager prefill and decode, greedy sampling, and a pre-staged local
checkpoint. It evaluates 100 examples with thinking disabled, four concurrent
requests and a 1,024-token generation limit, with an accuracy floor of 0.60.
See the [Qwen3 Ascend recipe](../docs/recipes/qwen3.md#qwen3-06b-on-ascend-npu)
for the matching launch and request commands. This task does not establish
coverage for ACL Graphs, multi-NPU serving or the optional custom-operator paths.

## Implementation notes

### DSA/MLA Prefill transport

The transport borrows an isolated HCCL group for cache owners and allocates one
persistent Torch tensor. Startup checks its bytes against the cache recipe's
reservation. All layers of one backend reuse it; history length changes only
views, with no allocation on the forward path. PyTorch owns allocation and page
policy, and the workspace appears in its memory statistics.
Synchronous HCCL submissions order their internal stream before subsequent work
on the executor stream. The transport adds no user-managed communication stream,
per-layer synchronization or permanent stream identity restriction.

History includes only referenced pages, deduplicated by owner. One gather kernel
copies cache rows into separate KV576 and optional Indexer-K128 send planes.
HCCL receives each plane directly at its final attention address, so there is
no whole-history packet to unpack. For degree one, the gather kernel writes the
attention planes directly. Cold Prefill skips history work.
The kernel checks each 32-row tile for contiguous source slots and copies a
matching run as one span. Arbitrary slot order keeps scalar row addresses;
page order and tail lengths do not change the copied values.

Current DSA projections pack Indexer-K128 and KV576 into 704 BF16 values per row;
MLA carries only KV576. One uneven collective carries actual rows, then one
kernel writes the padded current attention region, compact partial pages and
persistent owner caches. Complete current pages alias their attention region.
The byte copies use integer views to preserve arbitrary BF16 bit patterns.
Cache inputs accept contiguous `[rows,width]` and `[rows,1,width]`.
Packing and current writes also use 32-row tiles. Direct rows that share one
contiguous ownership block reuse the unpacked values for a bulk cache write.
Partial pages and irregular slots retain per-row writes, including valid rows
in a tile that crosses the cache extent. Both planes stay in the same kernel.

For history capacity H, current capacity C, group degree D > 1 and null rows N,
let A = ceil(C / (128 D)) * 128 D and S = max(H, ceil(C / D)). The allocation is
`2 * width * (N + H + A + S + C)` bytes. S covers an entire batch's pages on one
owner; page placement need not balance one batch. Degree one only needs C send
rows and no receive space. The cache recipe page-rounds
`chunk_prefill_kv_size`, or the model context length if omitted, to obtain H.
The scheduler enforces this summed KV-page bound, including cached prefixes.
There is no change to Decode history distribution.

Each attention layer gathers history at entry, then gathers current rows and
commits them to the cache. Execution-stream order protects the shared Torch
buffers across successive layers. The executor synchronizes before workspace
handoff or teardown. The process-group manager owns the communicator.

Run `test/test_mla_cp_transport.py` with `torchrun` and an explicit `TEST_OUTPUT`
directory. It checks shared history, empty/uneven owners, both planes, natural
singleton-head shapes, partial pages and repeated layer reuse. CPU buffer tests
use real Torch storage and substitute unavailable kernels and collectives; they do
not establish hardware correctness or full-model serving capacity.

Prepared fused Decode retains the current `npu_dcp_merge_topk` and
`npu_dsa_merge_lse_direct` communication operators. Errors propagate without
retrying through another implementation.

Variable-length MLA converts FIA's empty-KV LSE sentinel to the partial-state
identity before returning it through the registry: the request's query rows
have zero output and natural-log LSE `-inf`. Cumulative Q/KV endpoints determine
those rows, including mixed batches and history loops where only one request
has keys. Nonempty rows keep their original output and LSE. Repeated prefix
merges therefore preserve a zero-history request's current causal result.

### DeepSeek V4.1 on Ascend 950

Build the decode wheels with the worker's ARM64 Python 3.12, CANN 9.3,
PyTorch 2.13.0 and TorchNPU 2.13.0 environment. Ascend DeepGEMM also needs
its matching DeepJIT, DeepEP-Ascend and SHMEM runtime libraries. The
[pinned build script](third_party/dsv41/build-wheels.sh) checks out
DeepSelect `e90f113`, DeepGEMM-Ascend `fd5d22d` and FlashMLA `bfba1fd`
and initializes their pinned submodules. Supply the `aclnnGemmSyrkGetWorkspaceSize`
signature from your CANN headers: choose `syrk-with-output-dtype` if it has
the output data type argument before workspace size, or
`syrk-without-output-dtype` for the original signature.

```bash
bash tokenspeed-kernel-npu/third_party/dsv41/build-wheels.sh "$PWD/ascend-wheels" syrk-with-output-dtype
python -m pip install --no-index --no-deps --force-reinstall "$PWD"/ascend-wheels/*.whl
```

The script applies the [FlashMLA page-planar reader](third_party/dsv41/flashmla-page-planar.patch)
and, when selected, the [DeepGEMM CANN signature change](third_party/dsv41/deepgemm-syrk-output-dtype.patch).
A stock FlashMLA wheel with the same version lacks `decode_page_planar`. Paged
Full decode requires DeepSelect's per-row `end` and `return_value` API and
supports fewer than 2,097,152 score columns per row.

The script also builds the [EP64 URMA extension](third_party/dsv41/deepgemm-urma.patch)
against the pinned DeepGEMM source. It registers the queues once per target
communication buffer. The original entry point is still used by default.
Set `TOKENSPEED_DSV41_ASCEND_DECODE_URMA=1` on all ranks for the Ascend 950
eight-node layout with contiguous groups of eight local ranks. The target
uses 448 experts, top-6 routing, 5120 hidden channels, 2304 intermediate
channels, a single shared expert and a 32768-row symmetric buffer.
A missing extension or incompatible target buffer fails at setup.

The device schedules use MTE for local traffic. Up to 128 rows, dispatch
uses MTE and remote combine uses URMA. Through 256 rows the first M block
still uses MTE. Larger verify batches use URMA for both remote directions.
The schedules are bounded at 128, 256, 512 and 1024 rows. Larger inputs
use the original kernel. To test the wheel, run this on all eight nodes
with the same rendezvous address and a distinct node rank from 0 to 7.

```bash
torchrun --nnodes=8 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  tokenspeed-kernel-npu/test/ep64_urma.py
```

The check compares BF16 results and expert counts against the original
kernel for identical weights, input rows and routes, including masked and
concentrated traffic. It also checks reuse after changing the batch size.

For MXFP4 routed experts use `--moe-backend mega_moe` with MoE TP 1 and
an EP process group. The expert intermediate size must be at least 512 and a
multiple of 256. The kernel takes precomputed top-k IDs and weights.
It packs the routed weights and compatible FP8 shared expert into their
checkpoint parameter storage and shares one symmetric communication buffer
across sequential layers of the same geometry. Sparse attention passes the
compact BF16 prefill workspace to Ascend FlashMLA. Fused decode reads selected SWA
and global KV records directly from TokenSpeed's page-planar caches. It uses
separate data and scale planes at the existing page stride.

V4.1 routes text tokens from BF16 hidden states using DeepGEMM-Ascend
MegaGate. The expert correction bias affects selection. Expert outputs use
the six selected unbiased scores after normalization and routing scale.
Prefill benchmarks can also request native random routing from MegaGate.
The [MoE operator documentation](../tokenspeed-kernel/python/tokenspeed_kernel/ops/moe/README.md#ascend-950-megamoe-inputs)
describes its mask, output buffers and how to select it.

The native shifted mHC operator combines the previous sublayer output with
its residual and computes the next layer's mixture coefficients. The attention
handoff can also return group-32 FP8 activations and packed scales for the
Q/KV projection. During prefill the FFN handoff can write BF16 for the
router and group-32 FP8 activations and scales into MegaMoE's input buffers.

On ratio-2 KV source layers, the compressor and index head weights share a
BF16 GEMM when both consume all the same rows. The two compressor outputs
retain FP32 precision for pooling. The index head weights round to BF16.

The ratio-2 KV compressor pools all query rows in one Triton launch. Each
row reads its predecessor from this batch or the strided LCM tail. Inactive
rows produce zero. The kernel rounds the pooled values to BF16 before the
optional RMSNorm. A separate scatter publishes the retained tail rows after
all reads, including when the scheduler reuses a page.

The V4.1 indexer uses DeepGEMM-Ascend to score MXFP4 index keys. Full prefill
with declared shared histories gathers each history once for dense MQA. Full
decode and verify can pass the page table and index field directly to paged
MQA. Both Ascend paged readers accept 64 rows of key codes followed by 64
rows of scales in each page, with an independent byte stride between pages.

Long Reindex uses paged sparse MQA for up to 32 heads on ABI-compatible
pages. It maps each query's candidate blocks to physical pages and prepares
fresh native metadata because the metadata holds a snapshot of those keys.
Eight-row blocks in native padding alias a candidate. The final selection
excludes padding, duplicate blocks, holes and future rows. Short candidate
pools that fit Top-K are selected whole. For other supported head counts or
strided bytes within a page, Reindex packs only the nominated blocks for
dense MQA.

### Sampling dispatcher

The Ascend sampler calls `torch.ops.custom` for filtering, categorical sampling,
greedy/speculative verification and scratch allocation. Install the matching
`flash_ops` package; the adapter uses its registered operators directly.
Scratch tensors remain caller-owned across NPU Graph replay. Caller-supplied
coins and the existing sampling arithmetic are preserved.
