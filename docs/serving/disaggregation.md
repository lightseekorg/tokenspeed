# Disaggregated Serving

TokenSpeed serves prefill/decode (PD) and encode/prefill/decode (EPD)
disaggregation behind SMG's gateway. Each role is a headless engine
(`ts serve --headless`) and SMG's gateway (`smg launch`) fronts them. `ts
serve` fronts one regular engine and refuses a disaggregated role. The
gateway reaches every role over its direct ZMQ lane: it binds each worker's
sockets, and the role's ranks dial its handshake.

## Workers and handshakes

A worker URL names where the gateway binds a role's sockets:

- `tcp://<host>:<port>`: the handshake listens at that address, and the
  data plane on ephemeral ports of the same host. The role's engine dials
  `--data-parallel-address <host> --data-parallel-rpc-port <port>`. The host
  must be one the engines reach, not a wildcard. Use it for roles on other
  hosts, or anywhere you want to choose the port yourself.
- `ipc://<path>`: same-host sockets under `<path>`, with the handshake on a
  loopback port the gateway derives from the path
  (`python3 -c 'from tokenspeed.cli._proc import zmq_handshake_port; print(zmq_handshake_port("ipc://<path>"))'`).
  The engine dials `--data-parallel-address 127.0.0.1` at that port.

Every engine also passes `--zmq-engine-index 0`. An attention-DP engine
dials with one identity per rank, and the gateway awaits as many ranks as the
first one declares, so the roles may run different DP sizes. The gateway
takes the prefill and encode engines' bootstrap addresses from their
handshakes. These sockets carry no authentication: keep them on a trusted
network.

## Prefill/decode

```bash
smg launch --pd-disaggregation --backend tokenspeed \
  --prefill tcp://10.0.0.5:31000 \
  --decode tcp://10.0.0.5:31001 \
  --model-path <model> --tokenizer-path <model> \
  --host 0.0.0.0 --port 8000

# On the prefill host (GPUs 0-1):
CUDA_VISIBLE_DEVICES=0,1 ts serve --headless --model <model> --tp 2 \
  --disaggregation-mode prefill --disaggregation-bootstrap-port 8998 \
  --disaggregation-transfer-backend mooncake \
  --dist-init-addr 127.0.0.1:12579 \
  --data-parallel-address 10.0.0.5 --data-parallel-rpc-port 31000 \
  --zmq-engine-index 0

# On the decode host (GPUs 0-1):
CUDA_VISIBLE_DEVICES=0,1 ts serve --headless --model <model> --tp 2 \
  --disaggregation-mode decode \
  --disaggregation-transfer-backend mooncake \
  --dist-init-addr 127.0.0.1:13580 \
  --data-parallel-address 10.0.0.5 --data-parallel-rpc-port 31001 \
  --zmq-engine-index 0
```

Give each engine its own `--dist-init-addr` when roles share a host: every
engine derives a small port cluster from it. Prompt logprobs come from the
prefill node and the gateway joins them with the decode node's output (see
[Server Parameters](../configuration/server.md)).

## Encode/prefill/decode

Add an encode server and switch the gateway to `--epd-disaggregation`:

```bash
smg launch --epd-disaggregation --backend tokenspeed \
  --encode tcp://10.0.0.5:31002 \
  --prefill tcp://10.0.0.5:31000 \
  --decode tcp://10.0.0.5:31001 \
  --model-path <model> --tokenizer-path <model> \
  --encode-policy consistent_hashing --host 0.0.0.0 --port 8000

CUDA_VISIBLE_DEVICES=2 ts serve --headless --model <model> \
  --disaggregation-mode encode --disaggregation-bootstrap-port 18995 \
  --disaggregation-transfer-backend mooncake \
  --dist-init-addr 127.0.0.1:25000 \
  --data-parallel-address 10.0.0.5 --data-parallel-rpc-port 31002 \
  --zmq-engine-index 0
```

The encode server runs only the vision tower. Its first rank dials the
gateway, which sends it each image as an encode request; the embeddings
travel to the prefill engine over Mooncake.

## Transfer

The KV cache and the embeddings move over Mooncake. Let it pick its
transport (RDMA where present); on containerized hosts the forced intra-node
NVLink transport (`MC_INTRANODE_NVLINK`) has reported success without
writing the destination pages, so leave it unset unless the platform is
known to support it. `--disaggregation-ib-device` selects RDMA devices
explicitly.

The CI launchers in `test/ci_system/` (`serve_qwen35_397b_nvfp4_pd_1p1d.sh`,
`serve_qwen35_122b_nvfp4_epd_1e1p2d.sh`,
`serve_deepseek_v41_flash_pd_1p1d.sh`) are complete single- and two-node
examples.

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

Decode Ready separates KV landing from decode execution. Compatible decode
replicas use their native request slots and KV storage as bounded buffering
between prefill production and decode consumption. Development and testing
are ongoing; the protocol and supported configurations are not yet final.

![Decode Ready architecture](../design/assets/decode-ready-architecture.png)

The frontend chooses P and the landing D. After KV and resume state are ready,
each D consumes local work first and can pull compatible peers when it needs
more work. Both local and remote consumers obtain an exclusive native claim.
The landing reports the claim independently of the consumer's executor
connection; the frontend matches both before accepting one executor and its
result stream. P can release its source KV protection once its transfer and
source accesses retire, without waiting for a consumer or decode completion.

<details>
<summary>Claim and executor binding</summary>

![Claim and executor binding](../design/assets/decode-ready-executor-binding.png)

The landing's confirmation and the executor's connection may arrive in either
order. The frontend registers the output stream and cancellation target before
sending ExecutorAccepted. Results return directly from that executor; neither
an output nor a control acknowledgement is resource-retirement evidence.

</details>

#### Transfer and admission

In an explicitly configured Decode Ready pool, the target reserves a private
native block table. After the forward thread finishes sanitizing its pages, the
target publishes the table and its allocation identity on the configured
per-rank PD control port. The source transfers full prompt blocks into the
corresponding TP shard, including a partial final page. This transport supports
dense full-history cache groups with identical shard geometry.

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

On supported Ascend NPUs, encode and prefill use the selected NPU device
for copy-completion events and the device process group for embedding
reconstruction. The prefill producer-step counter also resides on that device.
Use an Ascend-compatible Mooncake build for embedding and KV transfers.
