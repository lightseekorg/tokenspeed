# Weight memory policies

For Ascend-specific policies, dependencies, and disk replacement, see the
[Ascend ACL Graph Memory Saver user guide](ascend-memory-saver.md). This
document covers the CUDA and ROCm contract.

<a id="policy-and-model-contract"></a>
## Choose a weight memory policy

Enable memory saving with an explicit `--weight-memory-policy cpu_backup` or
`--weight-memory-policy discard`. Both policies use the existing memory tags
and control routes. The following table compares each policy's release, wake,
and weight update behavior:

| Policy | Release and wake behavior | Weight update contract |
| --- | --- | --- |
| `cpu_backup` | Copies weight-region allocations to host memory and restores their contents on wake. | Restored parameters are usable after wake. |
| `discard` | Releases target weight pages without copying old parameters to CPU. Remapping their original addresses does not make the model usable. | A complete new version must arrive through the configured Model Updater SDK (`update_weights_from_mooncake`). |

Disk, tensor, and distributed updates are not supported under `discard`.

### Check the discard model contract

`discard` requires an explicitly opted-in model that provides:

- every canonical checkpoint source name required on this rank;
- an explicit inventory of immutable tensors that must survive lost pages; and
- in-place reconstruction of all state derived from the new weights.

Only immutable tensors, such as rotary caches, receive small CPU snapshots.
The inventory cannot alias parameter storage. Parameter addresses, shapes,
strides, and dtypes must remain unchanged by the update. TokenSpeed rejects
models without this contract, quantized weights, and online expert rebalancing.
An opting-in model must also reject padded or transformed expert layouts unless
it can reconstruct all padding and transformations after an update.

### Select the draft weight update policy

- **`retain`**: `--model-update-draft-weights retain` preserves frozen draft
  allocations using CPU backup. Target/draft shared embeddings or output
  weights keep the target's `discard` policy and receive the new target version.
- **`refresh`**: `--model-update-draft-weights refresh` requires complete target
  **and** draft streams before either model derives new state.

A trainer that does not publish draft weights must use `retain`.

### Account for resident communication and expert state

DeepEP and attention head-TP exchange allocations are deferred until the
weight allocation region has exited. Head-TP peer address tables and Lamport
counters share the communication lifetime; preserving only model tensors does
not preserve this backend-owned state. This avoids nested CUDA memory pools and
keeps communication storage outside the weight region. These allocations remain
resident, including across `discard`; include their memory in the training
headroom. NCCL release is independent and optional. No NCCL suspend feature is
required when its tag is omitted.

Expert placement state (load counters and, for all-to-all EP under a static
dispatch algorithm, the per-rank dispatch map) is allocated with the placement
before the model is built, so this state also stays resident across `discard`.

## Persistent attention and runtime buffers

With memory saving enabled, attention-backend initialization, fixed workspaces,
runtime inputs and history, and prefill/decode graph metadata use a separate
CPU-backed allocation pool. Shared workspace growth uses the same pool.
The following table maps each `named_region(name)` owner to its allocations and
underlying pool:

| Region name | Allocations | Underlying pool |
| --- | --- | --- |
| `executor_inputs` | executor inputs and ngram input buffers | `persistent_buffers` |
| `runtime_states` | request history and runtime state | `persistent_buffers` |
| `attention_state` | attention backend and graph metadata | `persistent_buffers` |
| `workspace` | shared scratch and kernel-cached workspaces, including growth | `persistent_buffers` |

The adapter resolves these aliases centrally. The executor owns its adapter
and passes it to the prefill graph; their buffers do not depend on the KV
arena's adapter.
These allocations share the `weights` tag, so they are restored before a weight
update even while KV remains released. They retain their contents and virtual
addresses under either weight policy; discarding parameters must not discard
constant tables, pointer tables, or kernel semaphores. Existing Tensor views and
captured graphs remain bound to the same addresses.

The persistent-buffer pool is separate from the parameter and KV pools because
their backup policies differ. Nested aliases reuse the active underlying pool,
including when different adapter instances enter them. Region names do not add
sleep/wake tags or change the KV discard policy.
Communication storage initialized outside managed weight allocations
keeps its existing lifetime.

When the `nccl` tag is released, the forward thread drains device work,
suspends existing communicators and clears allocator caches. On NVIDIA CUDA,
it also lowers the current context's thread-stack limit and restores the limit
before NCCL resumes; ROCm skips this NVIDIA driver operation. A release or
resume containing NCCL waits for the corresponding request on every
attention-DP engine before entering device collectives. Explicit
`NCCL_CUMEM_ENABLE` and `CUDA_MODULE_LOADING` settings are
preserved by the launcher. This does not destroy workers, contexts, or process
groups. CUDA eager execution also clears PyTorch's cuBLAS workspaces; graph
execution retains those workspaces because captured kernels may refer to them.

## Allocator runtime requirements

The published `torch_memory_saver==0.0.10` Linux x86 wheel links CUDA, so a
version pin alone does not enable HIP. The `tokenspeed-kernel-amd` package
provides `rocm_setup` without importing Torch, Triton, or profiling hooks before
the runtime search path is configured. The helper rebuilds
it for HIP, replacing any installed wheel or cached build. It uses the selected
`ROCM_HOME` or `ROCM_PATH`, otherwise the TheRock SDK reported by `rocm-sdk`, or
the SDK containing `hipcc`. An executable `hipcc` is required.

For an installed TokenSpeed kernel package, use the same helper as AMD Docker
and CI (no CI environment is needed):

```bash
python -m tokenspeed_kernel_amd.rocm_setup install --version 0.0.10
runtime_path=$(python -m tokenspeed_kernel_amd.rocm_setup runtime "$VIRTUAL_ENV/tokenspeed-rocm-runtime")
export LD_LIBRARY_PATH="${runtime_path}${runtime_path:+${LD_LIBRARY_PATH:+:}}${LD_LIBRARY_PATH:-}"
```

Run this in the activated virtual environment before starting TokenSpeed. From
a source checkout, the helper can also run before the kernel package is
installed:

```bash
python tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/rocm_setup.py install \
  --requirements tokenspeed-kernel/python/requirements/rocm-thirdparty.txt
```

The `runtime` command resolves versioned HIP/HSA names to Torch's bundled
libraries using their actual ABI majors. It prints only the library search
path; warnings remain on stderr. Repeating it refreshes changed aliases.
Unified SDK installations without bundled HIP/HSA libraries need no override.
NVIDIA setup is unchanged.

The allocator must recognize managed pointers when they are freed outside their
allocation region, and must separate pools by both tag and CPU-backup policy.
Some `0.0.9.post1` binaries lack the former fix. Validate clean process shutdown
as well as sleep/wake; a successful graph replay alone does not establish this.
The upstream implementation in
[`torch_memory_saver` commit `7078bc36`](https://github.com/fzyzcjy/torch_memory_saver/commit/7078bc36ebc926ced1cd6d314b869c0a0d3d1f18)
contains both behaviors and can be built against the deployment's CUDA toolkit.
Record the exact source and wheel hashes when using a local build.

With the native CUDA or ROCm allocator, TokenSpeed temporarily disables expandable
segments in memory-saver allocation, graph capture, pause, and resume scopes.
KV cache arenas also need non-expandable device storage for RDMA
registration, whether the memory saver is enabled or disabled. If expandable
segments are active, TokenSpeed disables them and calls `torch.cuda.empty_cache()`
before allocating the arena. It restores the previous allocator settings on
scope exit, including when allocation fails. PyTorch's setting is process-wide,
so other GPU allocation threads must be idle during these scopes.

When CUDA graphs operate on remapped storage, set `NCCL_GRAPH_REGISTER=0` before
launch so NCCL does not retain graph registrations across remapping. This does
not suspend NCCL or release its communication buffers.

<a id="one-update-cycle"></a>
## Complete an update cycle

### Update prerequisites

Before you update weights:

- Rebuild the Python runtime, native host, and kernel package together. The
  memory-saving startup handshake rejects native hosts without the replica-wide
  update-commit protocol (version 2: load admission and commit).
- [Choose a weight memory policy](#choose-a-weight-memory-policy). For
  `discard`, configure the Model Updater SDK, use an eligible model, and select
  the draft weight update policy.
- Review the [allocator runtime requirements](#allocator-runtime-requirements).
- Include resident communication allocations and expert placement state in the
  training headroom.

Coordinate the following steps across every serving replica:

1. Stop admissions and drain running work on every serving replica.
2. Release `kv_cache`, then `weights` and optionally `cuda_graph`. Keep NCCL
   resident unless the deployment explicitly supports suspending it.
3. Train and publish the next complete checkpoint version.
4. Resume the weight and graph tags, leaving `kv_cache` released. This restores
   storage and immutable constants; under `discard`, target parameters remain
   invalid. A request to resume all regions immediately after `discard` fails
   because the new weights have not been committed yet.
5. Apply the complete SDK update to every prefill/decode engine. Each model
   checks for missing, duplicate, unexpected, and unconsumed checkpoint inputs.
   All models validate coverage, and all ranks agree on receiving success before
   any derived state is rebuilt.

   Before the update's cache flush and before any rank loads, all ranks agree
   that the update can start. If any rank refuses because weights are still
   released, KV is still resident under `discard`, or the update is a non-SDK
   update under `discard`, no rank flushes or loads. If the flush is refused,
   no rank loads. In either case, the weights stay untouched, and you can retry
   the update.

   A stream or coverage failure aborts the session on every rank, preventing
   peers from entering post-load collectives without the failed rank.
6. Wait for every rank to confirm the final result, including namespace
   publication. Only this commit makes locally loaded weights usable. A failed
   load poisons every rank under either policy, including ranks whose own load
   succeeded. Restart the deployment rather than attempting a partial wake.
7. Resume `kv_cache`, and then allow new rollouts. Remapped KV pages are cleared
   and re-registered for transfer; old request history is not CPU-backed up.

Keep the orchestrator paused on any failed response, including a failure in a
different serving replica.

<a id="validation-before-enabling-in-a-training-job"></a>
## Validate memory saving before a training job

CPU tests cover state transitions, failure handling, exact checkpoint coverage,
constant restoration, and communication-allocation scoping. They do not measure
GPU memory reclamation, graph replay correctness, or cross-node transport.

### Validation prerequisites

Prepare the following resources:

- A small, complete update that you can apply under both `cpu_backup` and
  `discard`.
- GPU and host-memory measurements for the deployment.
- A full colocated training and rollout job that uses the intended parallelism
  and context length.

Complete the following validation before enabling memory saving in a training
job:

1. Apply the same small, complete update under `cpu_backup` and `discard`.
2. Measure GPU usage before release, after release, and after resume, and
   host-memory usage during release. Account for frozen draft backup and
   resident communication buffers separately.
3. Confirm changed target weights, preserved frozen drafts, finite aligned log
   probabilities, stable graph addresses, and no growth across at least two
   update cycles.
4. Inject a missing chunk and a failed rank. Verify that neither KV wake nor
   dispatch succeeds.
5. Run the full colocated training and rollout job at its intended parallelism
   and context length.
