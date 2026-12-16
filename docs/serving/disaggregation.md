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
  instructions, see [Getting started](../guides/getting-started.md).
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

3. On the prefill and decode hosts, start the engines from steps 2 and 3 in
   [Deploy prefill/decode disaggregation](#prefilldecode).

4. [Check worker registration](#check-worker-registration), and then
   [verify the EPD request path](#verify-encode-prefill-and-decode).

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

An explicit MHA decode kernel override is part of the P/D cache contract.
Set TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_MHA_DECODE_WITH_KVCACHE to the same
kernel name on every P and D process, before startup. The effective resolver
honors environment precedence over a scoped kernel override. Its selected
name is carried as mha_decode_kernel_override in both the endpoint and
logical bootstrap contracts, and also enters the cache deployment identity
and Decode Ready fingerprint. P prefill computation is unchanged by this
decode-only selection. A missing choice versus a selected choice, or two
different names, is rejected before P/D route or Ready copy planning; equal
names are compatible. Bootstrap also refuses source ranks with different
selections. Missing and null both mean no override; an explicit name must be
nonempty.
Without an override, the existing unpinned semantics and cache identity remain.

This check requires matching runtime versions on all P/D nodes. Older native
parsers can ignore the additive field, so a one-sided upgrade does not enforce
this contract. The selection is deployment configuration, not a per-request
switch. Equal names do not by themselves establish batch-invariant numerics;
validate the complete model and request path separately.

### Decode Ready pooling (experimental)

By default, each decode replica consumes only its own requests. In peer mode,
another compatible replica with spare capacity can take a request **before
the first decode**. Both paths use the same scheduler and decode loop.
See [Starting a pool](../design/scheduler.md#starting-a-pool) for the required
flags, pool membership and supported request types. Use matched frontend and
engine builds. Earlier Ready drafts use a different wire format and cannot
join a rolling upgrade.

![The frontend selects P and landing D1. D1 can reuse its KV or transfer it to D2. One executor streams tokens directly to the frontend.](../design/assets/decode-ready-architecture.png)

The frontend picks the prefill worker P and the landing replica D1. P can
release its source KV once the transfer and source accesses retire. D1 marks
the request Ready when both KV and resume state are complete.

Each replica considers local work first. D2 can use spare capacity to reserve
a slot and cache budget, request an exclusive claim from D1, then import
the state. A sibling attention-DP replica may get the first chance to pull,
but it still needs its own reservation and KV transfer. While an import is
pending, local requests can use free execution slots. Accepted imports join
the ordinary decode queue in submission order.

<details>
<summary>How the frontend binds a remote executor</summary>

![D1 confirms the claim and D2 reports readiness after its device fences. The frontend waits for both notices before accepting D2.](../design/assets/decode-ready-executor-binding.png)

ClaimConfirmed and ExecutorHello can arrive in either order. The frontend
checks the request generation, claim, executor and prefill boundary. It
registers the output stream and cancellation target before sending
ExecutorAccepted. D2 then returns tokens directly to the frontend.

The [300 ms query window](../design/ready-preparation-retirement.md#query-progress-and-round-timing)
controls discovery retries. A matching reply can still arrive during backoff
until a new probe replaces the query. This never extends the request or
retirement deadline. After output or cancellation, a requested
[retirement receipt](../design/event-loop.md#native-retirement-receipts)
still requires release evidence from all participating ranks.

</details>

#### Transfer and admission

In an explicitly configured Decode Ready pool, the target reserves a private
native block table. After the forward thread finishes sanitizing its pages, the
target publishes the table and its allocation identity on the configured
per-rank PD control port. The source transfers full prompt blocks into the
corresponding TP shard, including a partial final page. This transport supports
full-history, sliding-window and snapshot cache groups when their retained
logical block ranges and shard geometry agree. Scheduler-owned state and
request-token history travel with the KV state; unsupported cache layouts are
rejected before a claim or transfer.

Ready decode ranks advertise the TryAdd wire capability. Acceptance reserves
the actual request slot and the full prompt/output cache budget before grammar
preparation or bootstrap begins. Every frontend and peer import competes for
the same native resources. Frontend capacity reports guide placement; separate
frontend prediction ledgers do not provide mutual exclusion.

Busy means no request was submitted and may be retried until the original
request deadline. A missing acknowledgement is uncertain and must not trigger
replay on another worker. Cancellation retires the reservation through the
ordinary request lifecycle; outstanding DMA still requires its retirement
evidence. This contract applies to Ready D with retraction disabled. Ordinary
prefill and local-consumption queues retain their existing admission behavior.

All pool members need the same 32-byte control key. The peer verifies an
HMAC-SHA256 tag on the control message and on the native shard descriptor,
which includes the request, role, claim and destination reservation. Before
writing any KV, the source uses the same Mooncake segment handle to read the
target allocation's 32-byte nonce. A reused endpoint or allocation therefore
cannot authorize a stale descriptor. The Mooncake build must provide native
READ support as well as WRITE.

The source reports completion after its synchronous native transfer returns.
The coordinator needs every shard's retirement evidence to release the source
and destination grants. A nonzero native I/O status without a retirement fence
keeps both grants and their quota reserved. P can release its own pages as soon
as its original P→D transfer retires.

The client tracks the landing stage and the executor result separately, even
when both replicas share a frontend connection. It registers the result stream
before acknowledging the executor, so the first decode output can arrive
immediately. The landing retains its own in-flight count until its terminal
notice. Cancellation reaches each active stage through its owning client.

Python Frontend.fresh_snapshots() exposes instance_id, report_version,
observed_at_unix_ms, ready_landing_cleanup, ready_import_preparing and
ready_executor_owned on each LoadSnapshot. These fields are absent (None)
on a legacy connection. A delayed Ready heartbeat can expire in transit.

Frontend.migration_record(encoded_claim, peer=None) returns a msgpack
ReadyNotice with the full claim and a phase-ordered ReadyMigration history.
For separate source and executor services, pass the other Frontend as peer.
The query merges the two observed histories on their exact claim and reply
route. A repeat observation leaves the original timestamp intact. The executor
terminal at version 6 is authoritative if the source also reports a handoff
failure at version 5. Reading a record emits no tokens and adds no usage.
Each connection retains recent records for up to 1,024 claims and an 8 MiB
budget for identity strings and reply routes. A query returns None when
neither connection retains a matching observation. Consumers that need durable
history can persist migration observations from next_ready_notice.

The source replica leader exports tokenspeed:decode_ready_claims_total with
executor values local and remote. tokenspeed:decode_ready_requests reports
unclaimed supply, preparation, accepted requests waiting for execution,
imports, and requests waiting for native admission. The imports count overlaps
the preparation and execution populations. The awaiting_retirement state
counts cancelled or expired reservations that still lack proof of write
retirement. Each replica counts the resources it holds. A transfer stalled
past the request deadline can appear on both its source and its destination.

tokenspeed:decode_ready_shard_writes_total and
tokenspeed:decode_ready_shard_write_seconds count physical jobs on every
source TP rank. Their outcomes are success, failed (retired), and quarantined
(retirement unknown). tokenspeed:decode_ready_written_bytes_total counts KV
bytes from completed jobs. tokenspeed:decode_ready_quarantined_bytes_total
counts the planned bytes held at quarantine. The 32-byte nonce check is
control overhead. A retried claim or receipt adds no KV bytes.

The GPU regression in test/runtime/distributed/test_pd_wire_1p2d_ready.py
compares a local continuation with a migrated continuation and checks the
versioned load snapshots and complete migration history. MODEL selects the
checkpoint and READY_TEST_GPUS lists the devices. The same-deployment test
uses three devices, one for prefill and two for attention DP. It gives each
decode replica two execution slots so a remote import can be admitted.

For a small, reproducible MoE checkpoint, run
test/runtime/distributed/make_ready_moe_fixture.py with a new output directory
and set MODEL to it. Set READY_TEST_EP=2 and explicitly choose
READY_TEST_MOE_BACKEND and READY_TEST_ALL2ALL for the platform. This test
uses real BF16 weights, expert sharding and collective communication, with
eager execution and kernel autotuning disabled. It tests migration correctness,
not model quality or production throughput. Validate the production model,
communication backend and graph configuration separately.
For the Qwen3 MoE fixture on sm90, flashinfer_cutlass with all2all selection
none uses the model's ordinary EP all-gather/reduce-scatter path. The two
attention-DP replicas still share one EP2 group, including idle forwards.

## Ascend device handling

On supported Ascend NPUs, encode and prefill use the selected NPU device for
copy-completion events and the device process group for embedding
reconstruction. The prefill producer-step counter also resides on that device.
Use an Ascend-compatible Mooncake build for embedding and KV transfers.
