# Model loading

Use this reference to choose model and tokenizer sources, control checkpoint loading, and configure remote code. It also describes checkpoint prefetch and rank-sharded loading behavior.

The Python package `tokenspeed.runtime.configs` loads each model configuration
on first access. Importing shared checkpoint or numerics settings leaves unrelated
model families unloaded. Import a configuration class directly from the package
when you need it. A wildcard import requests every exported class.

## Command-line parameters

The following table lists the parameters for selecting model and tokenizer sources and controlling checkpoint loading:

| Parameter | Purpose |
| --- | --- |
| positional `model` | Model path or Hugging Face repo ID. |
| `--model` | Equivalent to positional `model`. |
| `--tokenizer` | Tokenizer path when it differs from the model path. |
| `--tokenizer-mode` | Accepted for compatibility and ignored: the engine always reads the gateway's tokenizer. |
| `--load-format` | Weight loading format: `auto`, `pt`, `safetensors`, `futuretensor`, `mooncake`, `runai_streamer`, `npcache`, `dummy`, or `extensible`. `futuretensor` and `mooncake` require CUDA (or ROCm/HIP) or Ascend NPU (`torch_npu`); multi-rank collective loading requires NCCL/RCCL 2.29 or newer on GPUs and CANN SHMEM (`cann-shmem`) on Ascend NPUs. `runai_streamer` requires `runai-model-streamer>=0.16.1` and streams safetensors from local paths or object-store URIs (`gs://`, `s3://`). |
| `--model-loader-extra-config` | Optional JSON object of loader-specific options. For `runai_streamer` options, see [Run:ai model streamer options](#run-ai-model-streamer-options) on this page. |
| `--trust-remote-code` | Allow custom model code from the model repository. `ts serve` forwards this flag to SMG when enabled, allowing its Python chat renderer fallback. Disabled by default on the CLI. |
| `--revision` | Model branch, tag, or commit. |
| `--download-dir` | Hugging Face download/cache directory. |
| `--hf-overrides` | JSON overrides for model configuration values. |

`quantization_config` in `--hf-overrides` applies to the target and a draft
that shares the target checkpoint. A draft in a separate checkpoint keeps its
own quantization metadata; the target's override, including an explicit
`null`, does not replace it. Select an independent draft's quantization with
`--speculative-draft-model-quantization`. Other HF overrides still apply to
both models. For a BF16 draft with a quantized target, use a BF16 draft
checkpoint and `--dtype bfloat16` without selecting draft quantization.

### FutureTensor

Both `futuretensor` and `mooncake` require CUDA (or ROCm/HIP) or Ascend NPU
(`torch_npu`, Ascend 910B/A2) and load safetensors directly to device memory.
The model can be a local directory or a
Hugging Face repo ID. Models with host-resident parameters (such as offloaded
PLE n-gram tables) must use a CPU-staged format such as `safetensors`.

```bash
ts serve ./model --load-format futuretensor
```

For DeepSeek V4.1 Engram tables on GPU, both formats stream each rank's rows
of the embedding weights and scales into its local shard. Host tables continue
to load through CPU safetensors slices.

To reuse weights across server restarts with `mooncake`, install
`tokenspeed-mooncake` (or `mooncake-transfer-engine`), keep a Mooncake master
and one Store provider per host running (see the
[FutureTensor README](https://github.com/lightseekorg/tokenspeed/blob/main/tokenspeed-futuretensor/README.md#preload-weights-into-mooncake-store)),
and preload the checkpoint once before starting the server. Replace `MASTER_IP`
with the address of the Mooncake master. Keep the Store running and the
original files accessible; each reader needs the same resolved checkpoint
directory and access to the preloader's manifest cache. For a Hugging Face repo
ID, preload the corresponding local snapshot directory.

```bash
python -m futuretensor.mooncake ./model --master MASTER_IP:50051
```

```bash
ts serve ./model --load-format mooncake
```

For both formats, ranks loading the same full primary checkpoint at startup
share one read plan (requires identical checkpoint files on every rank): each
rank reads its assigned ranges into host staging and forwards weights to the
other ranks. On GPUs the transfers use NCCL or RCCL 2.29 or newer. On Ascend
NPUs they use the host RMA of the CANN SHMEM library (ACLSHMEM) rather than
HCCL symmetric windows: install the `cann-shmem` package from the Huawei CANN
PyPI index into the same Python environment as `torch_npu`. The transfer buffer
comes from the ACLSHMEM heap; see the
[FutureTensor README](https://github.com/lightseekorg/tokenspeed/blob/main/tokenspeed-futuretensor/README.md#ascend-npu)
for its sizing and `FUTURETENSOR_SHMEM_HEAP_BYTES`. Filtered, stage-specific, and secondary sources, as well as in-place disk
reloads (`update_weights_from_disk`), load independently per rank. Plain
`futuretensor` loading does not require Mooncake and lets FutureTensor select
`URING` (direct I/O) or `MMAP` (for files in memory, mostly in the OS page
cache, or when `io_uring` is unavailable).

<a id="run-ai-model-streamer-options"></a>
### Run:ai model streamer options

To install the dependency required by `runai_streamer` with TokenSpeed, run `pip install "tokenspeed[runai]"`. Pass the following options in `--model-loader-extra-config`:

- `concurrency`: A positive integer.
- `memory_limit`: A non-negative integer number of bytes.
- `distributed`: A Boolean value.
- `distributed_scope`: `"local"` or `"global"`. This option is required when `distributed` is `true` and rejected when `distributed` is `false`:
  - `"local"` sets `RUNAI_STREAMER_DIST_GLOBAL=0` to broadcast within each node.
  - `"global"` sets `RUNAI_STREAMER_DIST_GLOBAL=1` to shard reads and broadcast across all hosts in the default NCCL process group.

Distributed streaming requires CUDA and a multi-rank process group with NCCL serving CUDA. It pins `RUNAI_STREAMER_DIST=1` and streams through `cuda:<rank>`, subject to `runai-model-streamer`'s internal `2 * max_chunk` free-VRAM check.

The loader copies yielded tensors out of streamer staging buffers to standalone CPU storage in both distributed and non-distributed modes.

## Remote code

When you construct `ServerArgs` or `ModelConfig` in Python, remote code is
disabled by default. Pass `trust_remote_code=True` to allow custom code from
the model repository.

## Checkpoint file permissions

Safetensors checkpoints only need read permission. The loader does not create
shared writable mappings of source shards. Models that need shared writable
host storage must own separate working storage.

## Checkpoint prefetch and TP shards

Safetensors loading prefetches checkpoints into the OS page cache. Ranks on
the same node divide background reads in sorted shard order. Every node
prefetches its own copy. Each reader keeps the full consumption order within
the existing window of min(40 GiB, 25% of available host memory), including
shards assigned to peers. Reads remain asynchronous: a consumer does not
wait for another rank and can demand-page an unfinished peer shard. Models
with rank-dependent weight-name filters prefetch independently. Use
`--disable-weight-loader-prefetch-checkpoints` to disable prefetch or
`--weight-loader-prefetch-num-threads` to set reader concurrency per rank.

On Linux 5.14 and newer, the unfiltered safetensors loader also asks the
kernel to populate the mapping's page tables before copying weights to the
device. This avoids handling page faults during large transfers even when
the file is already in the page cache. Only shards fully prefetched by this
process and within the prefetch window qualify. Peer-owned and oversized
shards, incomplete reads, and systems that reject `MADV_POPULATE_READ`
continue to use demand paging. Unexpected population failures produce a
warning. The pages stay reclaimable. Populating the mapping has an up-front
cost and may slow loading if only a small part of a shard is used.

When several engines on the same host load the same immutable checkpoint,
set `TOKENSPEED_PREFETCH_RUN_DIR` to a fresh, private local directory shared
by those engines. Create it before launching the processes. Leave it unset
to keep independent prefetch across engines. Both the server and direct
`get_model` callers read the directory when constructing `LoadConfig`.
Pass `weight_loader_prefetch_run_dir` explicitly to override the directory
or set it to `None` to opt out.

Each eligible local rank tries to claim a canonical shard path by exclusive
file creation when its own window admits the shard. For example, with a
one-shard window, engines reading `[x, y]` and `[y, x]` can prefetch their
first shards concurrently. Each engine charges even a peer's shard to its
window, opens its own weights and can demand-page them if a reader exits.

Use a separate directory per host and launch. Remove it after all engines
finish startup. If it becomes unavailable earlier, the affected reader
warns and continues with ordinary local rank assignment. In-process disk
reloads always use ordinary prefetch, even for identical paths and even
if the startup directory still exists.

## Rank-sharded state loading

The programmatic `LoadConfig(load_format="sharded_state")` loader reads only
the current global rank's files,
named `model-rank-{rank}-part-{part}.safetensors` by default. These are
post-processed runtime state dictionaries, not ordinary Hugging Face shards.
Reload with the same model configuration, parallel mapping, quantization,
and runtime weight layout. The loader constructs and post-processes the
model before copying the saved state into it. Check compatibility for the
model and quantization in use. Keep model configuration/tokenizer
files with the checkpoint. Pass a custom filename pattern through
`LoadConfig.model_loader_extra_config`, for example
`{"pattern": "model-rank-{rank}-part-{part}.safetensors"}`. The serving CLI does
not expose this loader or its extra configuration.
