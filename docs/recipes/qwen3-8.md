# Qwen3.8

Serve Qwen3.8-2.4T-A95B on two nodes or Qwen3.8-27B on one GPU with
TokenSpeed. Qwen3.8 shares the hybrid linear-attention (GDN) / full-attention
layer pattern with Qwen3.5.

## Prerequisites

- Complete the [TokenSpeed environment setup](../guides/getting-started.md),
  make the `tokenspeed` command available, and install `curl` for the
  verification steps.
- For Qwen3.8-2.4T-A95B, use two 8-GPU nodes and make the
  `Qwen/Qwen3.8-2.4T-A95B` checkpoint available on both nodes. Qwen3.8-max
  needs 16 GPUs.
- For Qwen3.8-27B, use one GPU and make the `Qwen/Qwen3.8-27B-FP8` checkpoint
  available.
- For the multi-node recipe, obtain node 0's hostname or IP address. Make TCP
  port `25000` on node 0 reachable from node 1, and make TCP port `8000` on
  node 0 reachable from the client that runs the verification request.

## Launch the server

Select the model, your hardware, and a layout. For a multi-node layout, also
select the node: only `--node-rank` differs between the nodes. The builder
prints the launch command and the request that verifies the server. Hardware
without a command for the selected model is unavailable.

<RecipeBuilder :models="['qwen3-8', 'qwen3-8-27b']" />

The readiness request returns HTTP `200 OK` when the server is ready. In a
multi-node layout, only node 0 exposes an HTTP endpoint.

## Qwen3.8-2.4T-A95B

Launch `tokenspeed serve` on every node with the same command, changing only
`--node-rank`. Every node points `--dist-init-addr` at node 0, which is the
only rank that serves the HTTP API. For more information, see the
[multi-node parallelism rules](../serving/parallelism.md#multi-node).

In the launch command and the verification request, replace `<node0-host>`
with node 0's own hostname or IP address, and use the same value on both
nodes. The commands use port `25000` for distributed initialization.

This family has no parser auto-selection, so both configurations set
`--reasoning-parser qwen3_thinking` and `--tool-call-parser qwen_coder`
explicitly. Both configurations also set `--speculative-algorithm MTP` without
`--speculative-draft-model-path`, which drafts from the base checkpoint.

### Choose a layout {#choosing-a-layout}

- **TP16:** Choose this layout for lower TTFT and TPOT at batch sizes 1-2.
  There is no dispatch/combine hop, and the single replica owns the whole
  batch.
- **TP8 DP2 EP16 (DeepEP):** This layout pulls ahead from mid-sized batches
  upward, where its expert kernels and the second attention replica both pay
  off.

### TP16

This layout runs one replica across both nodes. `--ep-size` defaults to 1, so
the experts stay tensor-parallel over the full world and all-to-all stays out
of the path. Keep `--moe-backend auto`: the block-scale FP8 `deep_gemm`
experts implement only the DeepEP legs and are unavailable without
`--all2all-backend deepep`.

### TP8 DP2 EP16 (DeepEP)

This layout runs two TP8 attention replicas, shards experts across all 16
ranks, and routes experts on DeepEP dispatch/combine instead of all-gather.

#### DeepEP sizing and networking

Review these requirements before starting the server:

- `--low-latency-max-num-tokens-per-gpu` sizes DeepEP's NVSHMEM heap (roughly
  2.0 GB at 64, 8.1 GB at 256), and startup claims that heap after profiling
  the KV pool. An oversized value therefore fails late, when the first
  dispatch runs out of fabric memory. Size it to the real per-rank decode
  token bound and no lower: the runtime rejects a batch above the capacity
  rather than truncating it.
- Internode DeepEP rides NVSHMEM IBGDA. On a RoCE fabric, mirror the NCCL
  values into `NVSHMEM_IB_GID_INDEX`, `NVSHMEM_IB_TRAFFIC_CLASS`, and
  `NVSHMEM_IB_SL`, and point `NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME` at the same
  interface as `NCCL_SOCKET_IFNAME`.

## Qwen3.8-27B

This recipe serves a dense 27B-class Qwen3.8 FP8 checkpoint on a single GPU,
with self-speculative MTP. The draft model path points at the same checkpoint.

The command uses the published checkpoint ID as the model path and the served
model name, so it requires no placeholder substitutions.
