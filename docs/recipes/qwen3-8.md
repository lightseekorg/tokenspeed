# Qwen3.8

This recipe serves Qwen3.8-2.4T-A95B on two nodes or Qwen3.8-27B on one GPU.
Qwen3.8 shares the hybrid linear-attention (GDN) and full-attention layer
pattern with Qwen3.5.

## Before you begin

- Install TokenSpeed. For instructions, see
  [Get started with TokenSpeed](../guides/getting-started.md).
- For Qwen3.8-2.4T-A95B, use two eight-GPU nodes and make
  `Qwen/Qwen3.8-2.4T-A95B` available on both. Make TCP port `25000` on node 0
  reachable from node 1, and TCP port `8000` on node 0 reachable from the
  client.
- For Qwen3.8-27B, use one GPU and get access to `Qwen/Qwen3.8-27B-FP8`.

## Launch the server

Select the model, your hardware, and a layout.

<RecipeBuilder :models="['qwen3-8', 'qwen3-8-27b']" />

This family has no parser auto-selection, so the Qwen3.8-2.4T-A95B commands
set `--reasoning-parser qwen3_thinking` and `--tool-call-parser qwen_coder`.
The Qwen3.8-27B command sets no parsers. Every command sets
`--speculative-algorithm MTP` and drafts from the target checkpoint.

## Serve Qwen3.8-2.4T-A95B

The command is a [multi-node deployment](models.md#multi-node-deployments)
that uses port `25000` for distributed initialization. Choose a layout:

- **TP16**: Lower TTFT and TPOT at batch sizes 1 and 2. One replica runs
  across both nodes and owns the whole batch. `--ep-size` defaults to 1, so
  the experts stay tensor-parallel over all GPUs with no all-to-all. Leave
  `--moe-backend` at its default, `auto`: the block-scale FP8 `deep_gemm`
  experts need `--all2all-backend deepep`.
- **TP8 DP2 EP16 (DeepEP)**: Higher throughput from mid-sized batches upward.
  Two TP8 attention replicas run, experts are sharded across all 16 ranks,
  and DeepEP dispatch and combine route the experts instead of all-gather.

### Size DeepEP and its network

Before you start the DeepEP layout, review these requirements:

- `--low-latency-max-num-tokens-per-gpu` sizes DeepEP's NVSHMEM heap, about
  2.0 GB at 64 and 8.1 GB at 256. Startup claims the heap after profiling the
  KV pool, so an oversized value fails late, when the first dispatch runs out
  of fabric memory. Set it to the real per-rank decode token bound and no
  lower: the runtime rejects a batch above the capacity rather than
  truncating it.
- Internode DeepEP uses NVSHMEM IBGDA. On a RoCE fabric, copy the NCCL values
  into `NVSHMEM_IB_GID_INDEX`, `NVSHMEM_IB_TRAFFIC_CLASS`, and
  `NVSHMEM_IB_SL`, and point `NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME` at the same
  interface as `NCCL_SOCKET_IFNAME`.

## Serve Qwen3.8-27B

The command serves the dense FP8 checkpoint on one GPU with self-speculative
MTP. The draft model path points at the same checkpoint.
