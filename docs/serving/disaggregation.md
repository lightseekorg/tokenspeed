# Disaggregated serving

Use this document to deploy prefill/decode (PD) or encode/prefill/decode (EPD)
disaggregation behind one SMG gateway. Each role is a headless engine
(`ts serve --headless`), and the gateway (`smg launch`) provides the client
endpoint. A regular `ts serve` command fronts one engine and refuses a
disaggregated role.

The gateway connects to every role over its direct ZMQ lane. It binds each
worker's sockets, and the role's ranks dial its handshake.

## Prerequisites

Before you start, prepare the following resources:

- Install TokenSpeed and SMG, and make `ts` and `smg` available in the
  environments where you run their commands. For TokenSpeed installation
  instructions, see [Get started with TokenSpeed](../guides/getting-started.md).
- Install a Mooncake build that supports your platform's transport and the
  TokenSpeed transfer entry points on every engine host. For the transfer
  requirements, see [PD transport](../configuration/pd-transport.md).
- Make the model available at `<model>` to the gateway and every engine.
- Choose worker addresses that the engines can reach, and reserve ports for
  the gateway, worker handshakes, and prefill or encode bootstrap servers.
- For EPD, use a model with a vision tower.

<a id="workers-and-handshakes"></a>

## Configure workers and handshakes

A worker URL specifies where the gateway binds a role's sockets:

- `tcp://<host>:<port>`: The handshake listens at this address, and the data
  plane uses ephemeral ports on the same host. The role's engine dials
  `--data-parallel-address <host> --data-parallel-rpc-port <port>`. Use a host
  that the engines can reach, not a wildcard. Use TCP for roles on other hosts
  or when you want to choose the port.
- `ipc://<path>`: The gateway creates same-host sockets under `<path>`. It
  derives a loopback handshake port from the path, and the engine dials
  `--data-parallel-address 127.0.0.1` at that port.

To determine the handshake port for an IPC worker, replace `<path>` with the
socket path and run:

```bash
python3 -c 'from tokenspeed.cli._proc import zmq_handshake_port; print(zmq_handshake_port("ipc://<path>"))'
```

The command prints the port to pass to `--data-parallel-rpc-port`.

Pass `--zmq-engine-index 0` to every engine. An attention-DP engine dials with
one identity per rank. The gateway waits for the number of ranks that the
first identity declares, so roles can use different DP sizes. The gateway gets
the prefill and encode engines' bootstrap addresses from their handshakes.

These sockets provide no authentication. Keep them on a trusted network.

<a id="prefilldecode"></a>
<a id="prefill-decode"></a>

## Deploy prefill/decode disaggregation

This example uses one prefill host and one decode host, each with two GPUs,
and a gateway at `10.0.0.5`. Replace `<model>` with your model path or
repository ID, replace the addresses and ports with your deployment values,
and adjust `CUDA_VISIBLE_DEVICES` and `--tp` for each host.

1. On the gateway host, start the gateway and register the prefill and decode
   worker addresses:

   ```bash
   smg launch --pd-disaggregation --backend tokenspeed \
     --prefill tcp://10.0.0.5:31000 \
     --decode tcp://10.0.0.5:31001 \
     --model-path <model> --tokenizer-path <model> \
     --host 0.0.0.0 --port 8000
   ```

   The gateway listens for client requests on port `8000` and for role
   handshakes on ports `31000` and `31001`.

2. On the prefill host, start the prefill engine on GPUs `0` and `1`:

   ```bash
   CUDA_VISIBLE_DEVICES=0,1 ts serve --headless --model <model> --tp 2 \
     --disaggregation-mode prefill --disaggregation-bootstrap-port 8998 \
     --disaggregation-transfer-backend mooncake \
     --dist-init-addr 127.0.0.1:12579 \
     --data-parallel-address 10.0.0.5 --data-parallel-rpc-port 31000 \
     --zmq-engine-index 0
   ```

   The engine loads the model and registers its bootstrap address with the
   gateway.

3. On the decode host, start the decode engine on GPUs `0` and `1`:

   ```bash
   CUDA_VISIBLE_DEVICES=0,1 ts serve --headless --model <model> --tp 2 \
     --disaggregation-mode decode \
     --disaggregation-transfer-backend mooncake \
     --dist-init-addr 127.0.0.1:13580 \
     --data-parallel-address 10.0.0.5 --data-parallel-rpc-port 31001 \
     --zmq-engine-index 0
   ```

   The engine loads the model and registers with the gateway. If multiple
   engines share a host, give each engine its own `--dist-init-addr` because
   every engine derives a small port cluster from this address.

4. [Check worker registration](#check-worker-registration), and then
   [verify the PD request path](#verify-prefill-and-decode).

Prompt logprobs come from the prefill node, and the gateway joins them with
the decode node's output. For the response fields and limitations, see
[Logprobs](../configuration/api.md#logprobs).

<a id="gateway-settings-for-long-prompts"></a>

### Gateway settings for long prompts and busy engines

A TokenSpeed prefill engine answers a request's prefill side once the
request's KV reached its decode engine: after the prompt's queue and
computation, the decode allocation, and the transfer. The engines bound these
waits themselves with `TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT` and
`TOKENSPEED_DISAGGREGATION_WAITING_TIMEOUT` (see
[Admission timeouts](../configuration/pd-transport.md#admission-timeouts));
raise both for long prompts behind deep queues. Two SMG defaults fail requests
that the engines are still serving:

- **Prefill silence bound.** SMG gives up on a prefill side that has not
  answered within `--worker-wedge-secs` (3 s by default), or within twice the
  prefill time it estimates for the prompt, capped at 120 s, unless the same
  worker answered another request meanwhile. A burst on an idle engine, a
  prompt queued behind a long one, and a prompt whose prefill takes longer
  than two minutes then end with HTTP 504 `prefill_worker_silent`. An
  attention-DP prefill engine meets this first: each rank is a separate
  worker, and a long prompt keeps its rank silent. Pass
  `--worker-wedge-secs 0` to turn the bound off.
- **PD admission.** SMG holds a request while its decode engine's running
  window (`--max-num-seqs` plus the extra decode slots) is full, and answers
  HTTP 503 `worker_overload_protection_shed` after `--pd-admission-wait-secs`
  (30 s by default). A TokenSpeed decode engine queues PD requests itself,
  and under `deferred` allocation a queued request holds no decode pages.
  Pass `--disable-pd-admission` to let the engine admit them.

With an attention-DP prefill engine, SMG routes each request to one rank.
`--prefill-policy cache_aware` keeps a conversation on the rank that holds
its prefix, and leaves it only when that rank's in-flight requests exceed the
fleet mean by `--balance-abs-threshold` (64 by default) and by
`--balance-rel-threshold`. Lower the absolute threshold to the rank count's
scale, price deep prefixes with `--balance-prefix-margin-tokens`, and let
`--overlap-decay` weigh each rank's reported prefill backlog, so a long
conversation stays on its rank while new conversations spread.

<a id="encodeprefilldecode"></a>
<a id="encode-prefill-decode"></a>

## Deploy encode/prefill/decode disaggregation

This example adds an encode engine to the PD deployment and switches the
gateway to EPD mode. Use the same model, addresses, and prefill and decode
configuration as in the PD example.

1. On the gateway host, start the gateway with an encode worker and the
   `consistent_hashing` encode policy:

   ```bash
   smg launch --epd-disaggregation --backend tokenspeed \
     --encode tcp://10.0.0.5:31002 \
     --prefill tcp://10.0.0.5:31000 \
     --decode tcp://10.0.0.5:31001 \
     --model-path <model> --tokenizer-path <model> \
     --encode-policy consistent_hashing --host 0.0.0.0 --port 8000
   ```

   The gateway listens for encode handshakes on port `31002` in addition to
   the PD handshake and client ports.

2. On the encode host, start the encode engine on GPU `2`. Adjust
   `CUDA_VISIBLE_DEVICES` for your host:

   ```bash
   CUDA_VISIBLE_DEVICES=2 ts serve --headless --model <model> \
     --disaggregation-mode encode --disaggregation-bootstrap-port 18995 \
     --disaggregation-transfer-backend mooncake \
     --dist-init-addr 127.0.0.1:25000 \
     --data-parallel-address 10.0.0.5 --data-parallel-rpc-port 31002 \
     --zmq-engine-index 0
   ```

   The encode engine runs only the vision tower. Its first rank dials the
   gateway, which sends each image as an encode request. The embeddings then
   travel to the prefill engine over Mooncake.

   If the gateway sends pixels through shared memory, size `/dev/shm` for
   the [pending input limit](#encoder-input-limits) plus inputs being
   published. Queued pixels occupy space until dispatch or cancellation,
   even after the encoder unlinks the segment names. A publisher that
   writes through `mmap` can receive `SIGBUS` when the mount fills up.

3. On the prefill and decode hosts, start the engines from steps 2 and 3 in
   [Deploy prefill/decode disaggregation](#prefilldecode).

4. [Check worker registration](#check-worker-registration), and then
   [verify the EPD request path](#verify-encode-prefill-and-decode).

### Encoder input limits

The encode worker holds each media item until prefill supplies a destination
and the encoder finishes reading its input. Set these limits on the encode
worker, with the same values on every attention-TP rank.

| Environment variable | Default | Limit |
| --- | ---: | --- |
| `TOKENSPEED_EPD_ENCODE_MAX_PENDING_ITEMS` | 1024 | Pending media items |
| `TOKENSPEED_EPD_ENCODE_MAX_PENDING_MB` | 16384 | Input frames and shared tensor data in MiB |

Both settings take positive integers. A prompt with several images uses one
entry per image. If an item exceeds either remaining limit, the encoder
fails its transfer to prefill. The gateway can already have sent the input
by then. An overload does not produce a direct HTTP response from the encoder.
If one image fails, prefill cancels the other pending images in the request,
including those still waiting for a receive slot. With older peers these
inputs can wait until `TOKENSPEED_DISAGGREGATION_BOOTSTRAP_TIMEOUT`.
Use a fresh room for each item on every attempt.

Publish each SHM input once. The producer can reuse a name after the
encoder unlinks it. On refusal the encoder removes single-link tensor
segments with owner read/write access and optional group or public read
access, including custom names. The prefixes `tsimg_v1_`, `tsimg_attached_`
and `sem.` are reserved. The SDK uses `tsenc_` for its own publications.
For a retry, publish fresh pixels.

Queued shared-memory inputs stay in `/dev/shm`. Each rank copies them into
pinned memory only when it dispatches a cache miss. Inline inputs need
memory for a copy on each rank while queued. Also allow for transport
buffers and allocator rounding. For example, 170 video inputs of 96 MiB fit
in the default budget and occupy 15.9 GiB of `/dev/shm` when shared.

### Reserve encoder inputs at the frontend

For one encoder worker, bind a `tokenspeed_engine.FrontendListener` with
`num_engines=1` and call `listener.accept_encoder(release_timeout_s=300)`.
Start the encoder and call `wait()` on the pending frontend. Registration
requires an encoder advertising the [input limits](#encoder-input-limits).
Existing frontends using `accept()` keep their one-way protocol.

Pass one `EncodeRequest` per room with a prepared CPU tensor and token
`offsets` covering the expected embedding rows. The frontend
reserves the whole prompt before copying tensors, then charges the exact
size of all frames and shared tensors before sending the first item. It can
refuse at either step. Return HTTP 429 or another retryable error for
`EncoderOverloaded`.
`EncoderInputTooLarge` means the prompt exceeds the worker's total limit
or the capacity of an empty SHM mount.
Budget separately for preprocessing and transport buffers.

```python
import asyncio

from tokenspeed.runtime.epd.encode_worker import submit_encode_inputs

rooms = [request.bootstrap_room for request in requests]
submission = await submit_encode_inputs(frontend, requests)
async def send_inputs():
    await submission.wait_sent()

try:
    async with asyncio.TaskGroup() as group:
        group.create_task(send_inputs())
        await prefill(rooms)
except BaseException:
    submission.withdraw()
    raise
```

When the frontend and all encoder ranks share a Linux `/dev/shm` mount
and run as the same user, use `submit_shm_encode_inputs` from the same
module in place of `submit_encode_inputs`. Only the pixel tensor goes
into shared memory. The socket carries its descriptor and any auxiliary
tensors. The SDK prepares the segments and checks the final size in a
worker thread. Keep the input tensors unchanged until submission returns.

Size the mount for queued pixels across all workers sharing it. Each
pixel tensor uses one inode and rounds up to whole filesystem blocks.
If space runs out during preparation, the SDK removes the prompt's
segments and raises `EncoderOverloaded` before sending any of its items.

Start prefill alongside the writes so it can publish destinations as items
arrive. `wait_sent()` waits only for the writes. Set `send_timeout_s` long
enough for the largest input. A failed or timed-out write closes the
connection. An interrupted write may have reached the encoder. After a
crash or transport failure, clean up leftover `tsenc_` files only once
the affected frontend and encoder ranks have stopped.

The frontend recovers space per item once all ranks have released its
pixels. Choose `release_timeout_s` to cover the upload, prefill rendezvous
and forward queue. If an input exceeds that timeout, the frontend queues
a withdrawal. Once the withdrawal is sent, the frontend waits another
`release_timeout_s` for a receipt before closing the connection.
`frontend.wait_closed()` reports the reason.

### Encoder embedding cache

Each encode TP rank caches vision embeddings, including deepstack rows.
The vision tower skips an item only when every TP rank has its embedding
locally or every rank restores it from shared storage. Encode ranks require
a `tokenspeed-engine` build with native embedding cache support, even when
caching is disabled.

- `TOKENSPEED_EPD_ENCODE_EMBED_CACHE_MB` sets the device budget per rank
  (default 4096 MiB). Zero disables both tiers.
- `TOKENSPEED_EPD_ENCODE_EMBED_CACHE_DRAM_MB` sets the pinned host budget
  per rank for entries evicted from the device (default 0, disabled).
  Each entry occupies whole 2 MiB pages. Positive budgets round down to
  whole pages with a minimum of one page.

Each rank allocates and pins its entire host buffer at startup. On NVIDIA,
the encoder binds the buffer to the GPU's local NUMA node when the GPU
reports one. On other accelerators, pinned allocator rounding can reduce
the number of pages that fit in the budget.

#### Shared embeddings with Mooncake

Independent encode workers can reuse the same images and videos. Set the
per-rank L2 budget to at least twice the L1 budget in whole 2 MiB pages.
This leaves room for local evictions while L3 transfers hold up to half
the pages by default. Set `TOKENSPEED_EPD_ENCODE_EMBED_CACHE_MB=4096` and
`TOKENSPEED_EPD_ENCODE_EMBED_CACHE_DRAM_MB=8192`, then add these arguments
to each encode worker.

```bash
--encoder-storage-backend mooncake \
--encoder-storage-backend-extra-config '{
  "processor_id": "vision-preprocess-v1",
  "master_server_address": "master:50051",
  "local_hostname": "10.0.0.2",
  "protocol": "tcp"
}'
```

Set `local_hostname` to this node's reachable address.
Set `processor_id` to a stable identifier and change it when preprocessing
changes. Replicas must agree on checkpoint, weight version, output layout,
parallelism and processor. The frontend must supply stable content hashes.
Only share embeddings that are interchangeable across batches and replicas.
If automatic backend selection yields incompatible outputs on different
hardware, use separate Mooncake tenants.
Mooncake stores each page independently, so different producers can supply
pages of the same embedding. The last page stores only the remaining
embedding bytes. For example, a 512 KiB embedding occupies one 2 MiB page
in L2 and transfers 512 KiB per reading rank.
The `memory` backend shares objects only within a process and is for tests.

The store uses the [KV L3 connection and worker settings](../configuration/cache-tiers.md#host-l2-and-mooncake-store-l3).
Under `async`, the encoder counts whole embeddings and Host pages. It
rejects the KV-only options `min_prefetch_tokens`, `max_prefetch_tokens`,
`metadata_entries` and `clear_cache_drain_timeout_ms`.
Within each TP group, startup checks that ranks agree on L1 capacity,
L2 page count, operation and page limits, timeouts and both pressure
thresholds for queue length, queued bytes and oldest operation age.
`wait_timeout_ms` limits the lookup (default 50 ms).
`ready_timeout_ms` limits how long a complete read waits for a send slot
(default 20 ms). Lookups begin once the prefill destinations are ready.
Each embedding, including deepstack, must fit in L1 and in a single storage
operation. Missing pages, pressure and timeouts fall back to the vision
tower. TP0 publishes completed outputs asynchronously. If the store cannot
confirm that an I/O has stopped accessing Host memory, the affected rank
disables L3 until restart. All ranks then skip shared lookups and serve
local misses through the vision tower. Local caching continues on the
remaining pages.

To verify reuse, start two compatible encode workers with `--enable-metrics`
and no other traffic. Use a new image whose embedding fits in one 2 MiB page.

1. On the first worker's `/metrics` endpoint, note the value of
   `tokenspeed:l3_io_keys_total{engine_role="encode",tp_rank="0",kind="put",result="success"}`.
   Treat an absent series as zero.
2. Send the image to the first worker. Wait for the counter to increase by
   one before sending the next request. The encoder samples storage I/O
   once a second. For larger embeddings, expect one successful key per page.
3. Send the same image and prompt to the second worker with cold local
   caches. Check that `tokenspeed:encoder_l3_hits_total` increases by one
   and that greedy decoding gives the same answer.

If the tower runs again, check the [encoder cache metrics](../design/encoder-metrics.md#embedding-cache)
for the fallback reason and the store's health on each rank.

### Optional: Send RVQ embeddings over HTTP

RVQ-based VLMs can enable `TOKENSPEED_EPD_RVQ_TRANSPORT=http` on the native Encoder
and Prefill ranks in an isolated routing group. An unset setting preserves
the previous Mooncake path. Both native hosts and their Python packages
must support the same RVQ HTTP wire version. Keep old and new Encoder/Prefill
ranks in separate routing groups when switching transports.
The original Python bootstrap settings remain valid with a new native host
in the Mooncake mode, including during a rollback.
Decode and the P→D KV handoff keep their existing transport.

The Encoder still prepares, batches, caches and quantizes the inputs as
before. The Prefill scheduler still waits for every image and every
attention-TP rank, including empty shards, before admitting the request.
The same per-image room and row ranges identify results across Encoders.
Prefill reconstructs row-sharded items with the existing intra-TP collectives
and invokes the language-side Bridge.

The HTTP data plane sends a bounded binary body per nonempty rank shard over
a re-used connection. The Prefill rank accepts a body only for a published
lease of that room and incarnation with exactly the expected byte count.
The body has no remote memory address. A timed-out or cancelled receive
revokes the lease before returning its local credit. A body in flight when
the lease is revoked can therefore never overwrite a later slot occupant.
The existing control messages carry success, failure and cancellation.
Clients address only the advertised rank IP and verify a successful HTTP reply.

HTTP mode supports native int32 RVQ without deepstack. Each rank's body and
each Encoder send slot are capped at 1 MiB. The configured slot counts
still bound the in-flight items; an item uses a slot until its copy completes.
Host staging uses pinned memory on accelerators. This replaces the EPD
receive-pool reservation in device memory. An A/B run that compares latency
should pin the same logical KV cache capacity in both modes.

During HTTP-mode Prefill startup, all ranks initialize their KV peers before
starting the EPD listeners. This allows the transfer library to finish
selecting and binding its ports before the listeners request their ports.

The sender's `tokenspeed:encoder_transfer_seconds` measurement covers the physical fanout after the
send worker dequeues a job. It remains distinct from image preparation,
Encoder queuing, device output copy, and Prefill scheduling. Setting
`TS_HOST_LOG=info,ts_pd::epd::sender=trace` on a candidate Encoder also logs
each completed fanout with room, shard count, payload size and elapsed
milliseconds.

## Verify the deployment

Run the verification commands on the gateway host. If you changed the
gateway's HTTP address or port, replace `127.0.0.1:8000` with that address and
port.

### Check worker registration

1. Query the gateway's readiness endpoint and model list:

   ```bash
   curl --fail http://127.0.0.1:8000/readiness
   curl --fail http://127.0.0.1:8000/v1/models
   ```

   The readiness request returns HTTP `200 OK` after every engine registers.
   Both requests succeed in a ready deployment, and the model list response
   contains a `data` array.

### Verify prefill and decode

1. After the readiness check succeeds, send a text-only chat request. Replace
   `<model>` with the model name in the gateway's model list:

   ```bash
   curl --fail http://127.0.0.1:8000/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{
       "model": "<model>",
       "messages": [
         {"role": "user", "content": "What is 2 + 2?"}
       ],
       "temperature": 0,
       "max_tokens": 64
     }'
   ```

   Confirm that the response answers the prompt and contains generated text in
   `choices[0].message.content`. This request exercises the gateway, prefill,
   KV transfer, and decode path.

### Verify encode, prefill, and decode

1. For EPD, send a multimodal chat request after the readiness check succeeds.
   Replace `<model>` with the model name in the gateway's model list, and
   replace `<image-url>` with an image URL that the gateway can retrieve:

   ```bash
   curl --fail http://127.0.0.1:8000/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{
       "model": "<model>",
       "messages": [
         {
           "role": "user",
           "content": [
             {"type": "image_url", "image_url": {"url": "<image-url>"}},
             {"type": "text", "text": "Describe this image briefly."}
           ]
         }
       ],
       "temperature": 0,
       "max_tokens": 64
     }'
   ```

   Confirm that the response describes the image. This request exercises the
   encode engine, embedding transfer to prefill, KV transfer to decode, and
   generated response.

<a id="transfer"></a>

## Configure Mooncake transfers

Mooncake moves the KV cache and embeddings. Let Mooncake select its transport,
including RDMA where present. On containerized hosts, the forced intra-node
NVLink transport (`MC_INTRANODE_NVLINK`) has reported success without writing
the destination pages. Leave this variable unset unless you know that the
platform supports it. Use `--disaggregation-ib-device` to select RDMA devices
explicitly.

### AMD GPU transfers

On AMD GPUs, Mooncake transfers between hosts over RDMA and registers device
memory with the NICs through dma-buf. This requires a kernel with
`CONFIG_PCI_P2PDMA` and `CONFIG_DMABUF_MOVE_NOTIFY`. Between engines on one
host, Mooncake uses its HIP IPC transport. Set `MC_DISABLE_HIP=1` on both
engines to force RDMA for same-host transfers. On a host with RDMA NICs this
is much faster for TokenSpeed's page-by-page KV writes: on MI355X with eight
RDMA NICs, a 300K-token GLM-5.3 prompt reached a TP4 decode engine on the same
host in about 2 s over RDMA and 15 s over HIP IPC, and HIP IPC slowed further
while the prefill engine computed.

Some amdgpu drivers charge a pinned dma-buf registration against the GPU's free
memory a second time. On such GPUs each rank allocates its cache arena from
buffers the driver charges once, so `--gpu-memory-utilization` keeps its usual
value; see [Device memory the NICs register](../configuration/pd-transport.md#registration-charge).

## Complete deployment examples

The CI launchers provide complete single-node and two-node configurations:

- [Qwen3.5 397B NVFP4 PD launcher](https://github.com/lightseekorg/tokenspeed/blob/main/test/ci_system/serve_qwen35_397b_nvfp4_pd_1p1d.sh)
- [Qwen3.5 122B NVFP4 EPD launcher](https://github.com/lightseekorg/tokenspeed/blob/main/test/ci_system/serve_qwen35_122b_nvfp4_epd_1e1p2d.sh)
- [DeepSeek V4.1 Flash PD launcher](https://github.com/lightseekorg/tokenspeed/blob/main/test/ci_system/serve_deepseek_v41_flash_pd_1p1d.sh)

## Ascend device handling

On supported Ascend NPUs, encode and prefill use the selected NPU device for
copy-completion events and the device process group for embedding
reconstruction. The prefill producer-step counter also resides on that device.
Use an Ascend-compatible Mooncake build for embedding and KV transfers.
