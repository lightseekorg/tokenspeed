# tokenspeed-engine

TokenSpeed Engine implements the control plane in Rust, as described in
[RFC 0002](../docs/rfcs/0002-rust-control-plane.md). Every engine rank is a
CPython process. The launcher starts `ts-host`, which execs
`python -m tokenspeed_engine.host`. The main thread enters the native host
extension and runs the scheduling loop in Rust; the forward thread runs the
Python data plane.

Frontends such as SMG and Dynamo are separate processes that communicate with
engine ranks over the msgpack ZMQ wire, so no Python sits on the request path.
For the scheduling loop's design rules, see
[`docs/design/event-loop.md`](../docs/design/event-loop.md).

| Source crate | Published package | Role |
| --- | --- | --- |
| `ts-wire` | `tokenspeed-wire` | The engine IPC schema and its msgpack codec, byte-compatible with the Python structs in `python/tokenspeed/runtime/engine/io_struct.py` and `zmq_wire.py`. |
| `ts-client` | `tokenspeed-client` | A frontend's connection to the engines: the startup handshake, request routing across attention-DP ranks, output streams, aborts, control operations and an EPD encode server's encode requests. |
| `ts-py` | `tokenspeed-py` | `tokenspeed_engine._native`: `ts-client` for Python tests and tools (`entrypoints/wire_driver.py`), `ts-l3`'s executor for Python tests over a data plane's Host pool, and `ts-pd`'s bootstrap server, which the launcher hosts. |
| `ts-collective` | `tokenspeed-collective` | CPU collectives among an engine's ranks over a TCP mesh: broadcast, all-gather and all-reduce, each frame checked against the collective the receiver is in. |
| `ts-scheduler` | `tokenspeed-scheduler` | The C++ scheduler and its nanobind module compiled into `_host`, with a `cxx` facade for the control thread. The module is imported from the host extension, so the plans Python reads are the same C++ objects the control thread produced. The crate also holds the host's profile span recorder, which the C++ scheduler's spans reach through the facade. |
| `ts-control` | `tokenspeed-control` | One rank's control plane: ingress checks, request state and output processing, the scheduling loop and its in-flight queue, cache-op acknowledgment, control operations, grammars, the expert rebalance, KV events, OTLP trace export, the engine side of the msgpack wire, and the per-round agreements among ranks, including those on the L3 and Disk tiers' and peer prefix sharing's results. An EPD encode rank runs its encode loop instead of the scheduling loop. |
| `ts-grammar` | `tokenspeed-grammar` | Grammar-constrained decoding on xgrammar's C++ library: compilation and the matchers, which the data plane drives through C entry points. |
| `ts-metrics` | `tokenspeed-metrics` | The engine's metrics: Prometheus' multiprocess files, written directly, and the events the node's plugin relay runs output plugins on. |
| `ts-mooncake` | `tokenspeed-mooncake` | The Mooncake transfer engine and store client through their C APIs, loaded at runtime from the `tokenspeed-mooncake` wheel. |
| `ts-disk` | `tokenspeed-disk` | Block I/O between registered memory (the Host pool and a peer push ring) and a local file for the Disk tier ([RFC 0006](../docs/rfcs/0006-disk-tier.md)): `O_DIRECT` reads and writes on io_uring or a `pread`/`pwrite` thread pool, chosen explicitly, with reads ahead of background writes paced to a byte budget. |
| `ts-l3` | `tokenspeed-l3` | The L3 storage tier's Host-only executor ([asynchronous L3](../docs/design/async-l3-cache.md)): object naming, the Host pool's layout and ownership, bounded queues and workers, backend health, and the stores (the Mooncake store client, and an in-memory one for tests). |
| `ts-pd` | `tokenspeed-pd` | The PD transfer peer: the P/D handshake, room states, transfer workers and the per-round agreement on transfer progress; the routes, block manifests and copies between unequal Prefill and Decode rank sets; the bootstrap server the nodes rendezvous through; and EPD's embedding transfers from an encode node to the prefill ranks. |
| `ts-host` | `tokenspeed-host` | The rank extension: the launching interpreter imports it, has `engine/rust_host.py` build the data plane and the scheduler, and runs the loop on its main thread and the data plane on its forward thread. An EPD encode rank runs the host's encode mode (`epd/encode_host.py`). |

Crates.io package names use the `tokenspeed-` prefix, while Rust library names
use `ts_`, such as `ts_wire` and `ts_client`. The Python module remains
`_native`, and the host launcher remains `ts-host`, backed by the `_host`
extension. For example:

```toml
[dependencies]
ts-client = { package = "tokenspeed-client", version = "0.2.0" }
```

The [GDS cost calibration tools](../test/cache_gds_calibration/README.md) sample
aligned block reads through the serving Disk executor for offline cost fitting.

## Wire conformance

`EngineClient::generate_observed` reports the serialization time, socket send
time and total Add frame bytes for each attempted send. The byte count excludes
the ROUTER identity, protocol headers and image data passed in shared memory.
Only `AddOutcome::Sent` confirms that the socket accepted all frames. See
[local image payloads](../docs/design/event-loop.md#local-image-payloads)
for receiver ownership and cancellation.

PD/EPD control sockets use the project-owned
[`net/zmtp.rs`](crates/ts-pd/src/net/zmtp.rs) transport: ZMTP 3.0 NULL over TCP
with PUSH/PULL multipart framing, compatible with ZeroMQ peers. It validates
frame headers and message budgets before reading bodies, and buffers only
received bytes. The [event-loop design](../docs/design/event-loop.md) defines
its failure isolation. Other engine sockets use the unmodified `omq-tokio`
dependency; no third-party source fork is required.

The native frontend's `abort(rid)` sends the engine's abort and ends the
local stream with a terminal chunk whose `finish_reason` is `"abort"`.
`cancel(rid)` delivers `StreamError::Cancelled` in Rust and
`(rid, RequestCancelled)` in Python's `next_outputs()`. Both deliver the
terminal result after queued chunks and preserve a concurrent result that
closed the stream first. Use fresh request ids for subsequent submissions.
`abort_engine(rid)` sends the same wire abort while retaining the local stream
and its in-flight count to drain output already in transit. The native engine
normally retires a client abort silently, so a terminal frame and final usage
may never arrive. The caller must enforce a drain deadline and drop the stream
at that deadline; an arriving terminal or connection failure can end it earlier.
Stream drop releases admission immediately. Its cleanup waits for an
in-progress abort and skips an already successful send; failed or interrupted
sends retain the drop-time abort.
See the
[request lifecycle contract](../docs/design/event-loop.md#request-identity-and-submission-failures).

`tokenspeed-client` 0.2 makes `StreamError` non-exhaustive and adds `Cancelled`.
Rust callers updating from 0.1 must include a fallback match arm. The minor
version change keeps this source incompatibility out of ordinary 0.1 updates;
the engine wire schema and Python wheel versioning are unchanged.

Malformed engine output closes the client with `StreamError::Protocol`. It
ends active streams and pending/queued controls, and is retained for
`wait_closed()` subscribers. Dropping an undecodable reply could otherwise
leave a control operation owning its turn indefinitely. Rebuild the failed
engine group before attaching a new client.

`crates/ts-wire/tests/fixtures/` holds messages written by the Python encoder.
`cargo test` decodes each one, compares it field by field with the values the
generator used, and re-encodes it byte for byte;
`test/runtime/test_ts_wire_fixtures.py` checks that the files still match the
Python encoding. After an intentional schema change on the Python side, run

```bash
python tokenspeed-engine/crates/ts-wire/tests/fixtures/generate.py
```

and update the `ts-wire` structs to match. Give every new field a distinct,
non-default value in the generator: a field decoded into the wrong slot still
re-encodes to the same bytes, so only the value checks catch it.

The optional `output_token_cumulative_probs_val` tail carries each selected
token's cumulative probability diagnostic alongside its logprob. The control
plane retains the same token ordering, stop truncation and streaming slices
for both columns, and emits diagnostics only for requests returning logprobs.
Once a request has any value, each of its outputs carries one per token, NaN
for a token that came without one, so the column never misaligns with the
tokens. An older producer defaults this column to empty; older readers skip
it.

The appended `reasoning_tokens` column is cumulative per request, like
`completion_tokens`, and excludes reasoning-block delimiters. The control plane
counts committed token ids before detokenization, including a PD prefill's
bootstrap token. An older producer defaults the column to empty and its output
rows report zero; older readers skip the appended column. `ts-client` output
chunks, the Python chunk dictionaries, and `WireDriver.Completion` expose the
same cumulative count.

Completed prompt logprobs move from request state into the first output that
ships them. The state retains the fact that they are final after transferring
the buffers, so a retraction's replay neither gathers nor sends them again.
The frontend likewise consumes a decoded batch into independently owned
per-request chunks. A queued chunk owns its arrays until consumption or
cancellation; one slow request need not retain another request's payload.

Snapshot SDK updates carry a complete publication directory in the optional
`UpdateWeightsFromMooncakeReqInput.snapshot` map. The native host and Python
runtime must be built together to transport this field. The global commit and
memory-saver rules apply as they do to any weight update. The configured SDK
updater receives `update_weights(models, version=..., snapshot=...)`. Tensor
data remains in the SDK's store. Requests without a snapshot use the SDK
protocol without one.

## Control cancellation

Control replies carry an operation kind but no request identifier. The client
serializes each kind and retains its turn after caller cancellation until all
engine replies arrive or the connection closes. Cancelling a caller does not
cancel a dispatched operation. The operation runs on the client's runtime, so
shutting down a caller's separate runtime does not release its turn. Any send
failure closes the connection, including failure at the first engine: a
timed-out send may still deliver frames, and late replies cannot safely be
assigned to a subsequent operation.

Use `EngineClient::control_with_timeout(request, duration)` when an operation
must have its own final deadline. The budget includes queueing, sends and all
engine replies, and survives caller cancellation. Expiry while still queued
returns `ControlQueueTimeout` without sending or closing the client. Expiry
once dispatched closes it with `StreamError::ControlTimeout` before releasing
the operation turn, so a late reply cannot complete a retry. Rebuild the failed
engine group before attaching a new client. The original `control` method
retains its unbounded, cancellation-safe behavior.

Python frontends and `WireDriver.control` expose the same optional `timeout_s`
keyword. Select a budget that includes normal weight transfer and memory work;
an `asyncio.wait_for` around an unbounded call only cancels that caller.

`--cpu-collective-timeout-seconds` also bounds every encode exchange.
Its ingress waits at most 50 ms even without requests, so idle encode ranks
still rendezvous; this differs from the language-model loop's indefinite
wait for external input. Configure the budget above that polling interval
and the longest expected encode step.

## Building

The native crates target Linux and require a C++ compiler, CMake, OpenSSL
development headers, and Python development headers. Set `PYO3_PYTHON` to an
interpreter with `nanobind>=3.1.0` and `tokenspeed-spdlog==1.17.0` installed.
For `cargo test --locked`, also install `numpy` and `prometheus-client`; the
metrics tests read real Prometheus multiprocess files.

The scheduler source is bundled in its crate. The grammar build downloads the
pinned, SHA256-checked `tokenspeed-xgrammar` source release and requires network
access, unless `FETCHCONTENT_SOURCE_DIR_XGRAMMAR` points to a local copy. Keep
this source pin aligned with the Python dependency, which still imports as
`xgrammar`. When upgrading, regenerate the tokenizer fixtures:

```bash
python tokenspeed-engine/crates/ts-grammar/tests/fixtures/generate.py
```

Rebuild the engine alongside the Python dependency so their tokenizer
serialization formats agree. In an existing environment, uninstall the upstream
`xgrammar` distribution before installing `tokenspeed-xgrammar`; both provide
the `xgrammar` module.

From the repository root, install a development build with
`pip install -e tokenspeed-engine`. This builds both native extensions and the
scheduler together. `tokenspeed_engine.host_binary()` returns the `ts-host`
launcher path. The launcher execs the `--python` interpreter it receives to
enter `tokenspeed_engine.host`, preserving the PID and inherited descriptors.

`tokenspeed_engine.scheduler` exposes the scheduler linked into `_host` and
provides the same Python API as `tokenspeed_scheduler`. TokenSpeed imports this
module, so no separate `tokenspeed-scheduler` installation is needed. A rank's
plans and Python types come from the same build.

A Python launcher that gives up before registration can call
`PendingFrontend.cancel()` even if another thread is inside `wait()`.
Join that thread to let the handshake release its sockets. Cancellation leaves
an already connected frontend intact. `WireDriver` releases its listener if
the launcher cannot start and cleans up registration before stopping a failed
launcher, even when the caller keeps the startup exception.

`TS_HOST_LOG` sets the Rust log
filter (`info` by default; `ts_control=debug` logs admissions and cache-op
acknowledgments). `TS_HOST_LOG_USE_LOCAL_TZ` switches the Rust log
timestamps from the default UTC (`...Z`) to the machine's local time with
an explicit UTC offset (`...+08:00`); truthy values are `1`, `true`, `on`
and `yes`, case-insensitive, matching dynamo's `DYN_LOG_USE_LOCAL_TZ`.

### Scheduler link report

The Rust test workflow compares scheduler core and generated CXX definitions
with the final release host. Its job summary lists newly absent symbols and
hints about Rust wrappers and test calls. An archive member can be omitted
entirely or discarded by linker garbage collection. Check other consumers,
including the standalone Python module, before removing an API.

Only main publishes a reference snapshot. Pull requests compare against the
same reporter, build environment, and base engine and scheduler trees. On a
cache miss, the report only flags names absent from the base sources, so it
can miss a removed last caller or a new overload. The report is advisory.

New candidates trigger a single PR comment with a link to the full summary.
Later reports update that comment and mark it cleared when the candidates
are gone. An empty first report stays silent. Failed scans leave the comment
alone. On a cache miss, previously reported definitions still absent from
the host remain listed. A separate workflow publishes from the default
branch after the engine job succeeds. It tests the trusted publisher before
writing and reads only a JSON report from the PR build. Publishing failures
are visible in that workflow without blocking the PR.

## Migrating the legacy peer holder

The holder APIs added on Git main after the `tokenspeed-scheduler` 0.1.0
crate release have moved to the registered offer protocol. Rebuild the Rust
crates and bundled scheduler together. The wire format is unchanged.

* Upgrade the Python runtime and native engine together. Mixing versions
  across this change in either direction raises `TypeError` when peer
  sharing starts. For a source install, run `pip install -e tokenspeed-engine`
  from the same checkout as the Python runtime.
* For both `tokenspeed_engine.scheduler` and `tokenspeed_scheduler`, remove the
  `soft_pin_us` and `hard_pin_us` arguments and attribute reads from
  `PeerConfig` callers. The offer protocol controls pin lifetime.
  The reader's `lookup_timeout_us` and `host_ready_timeout_us` still apply.

* Use `answer_peer_lookup_bounded` or `answer_peer_lookup_without_disk` with
  `PeerEventKind::Lookup`. A `PeerAnswerView` contains the lease, token
  boundary and pages. A lookup holds no pages.
* Replace `apply_peer_export`, `peer_pages_match`, `peer_lease_can_pin`,
  `peer_lease_held` and `plan_calls` checks with `pin_peer_offer` on the exact
  offered checkpoint. Grant the read only after every member pins it.
* Replace `PeerReleaseHandle` and `peer_release_handle` with
  `close_peer_offer` under exclusive scheduler access after the protocol's
  retirement and close agreement. A repeated close succeeds. The holder
  keeps the source's normal cache priority.
* Send only reader feedback through `advance_peer`. Remove the old `Pin`
  and `Release` events, the `demote` field and the `PeerAnswerKind` and
  `held` checks. [The offer driver](crates/ts-control/src/peer/offers.rs)
  owns deadlines, votes and retries.
* Remove calls to `take_peer_pin_samples` and uses of `PinSampleView`.
  This drain read only the old holder ledger. Registered offers never
  populated it. The existing `peer_stats` gauges still count live tickets.

## CPU benchmark

The [Rust engine CPU benchmark](crates/ts-control/benches/README.md) measures
long-request ingress, prompt logprobs and high-frequency output streaming with
the real wire, control and client classes, without a GPU or model weights.

## Releasing Python wheels

Engine wheels are released in three ways:

* With a TokenSpeed nightly. **Publish nightly**
  ([nightly wheels](../docs/guides/getting-started.md#nightly-wheels)) runs
  **Build and Release TokenSpeed**, which first calls
  **Release TokenSpeed Engine** with the `nightly` release type on the run's
  source commit and date, then pins TokenSpeed to the exact engine version it
  returns. A nightly is `<base>.postYYYYMMDD`, or `<base>rcN.postYYYYMMDD`
  for release candidate `N`; its date never advances. It goes to
  `lightseekorg/whl` only. A version already published from another commit
  fails the run unless `replace_nightly` replaces its wheels and refreshes
  their index hashes.
* With a stable release. The **Biweekly release**
  ([biweekly releases](../docs/operations/weekly-release.md)) bumps the engine's
  base version through a version PR and publishes the engine wheels from
  `release/engine-<version>` to `lightseekorg/whl` and PyPI. TokenSpeed then
  pins `tokenspeed-engine==<version>`. A stable TokenSpeed release builds no
  engine: it requires that pin and a `tokenspeed-engine/` tree unchanged
  since the commit that engine was published from.
* With a manual run of **Release TokenSpeed Engine**, described below.

Use **Release TokenSpeed Engine** in GitHub Actions. Select `dry-run` to
build and test wheels, or `publish` on `main` to upload them. Choose a
`release_type` (`post` by default):

| Type | Example with base version `0.1.0` | Destination |
| --- | --- | --- |
| `release` | `0.1.0` | `lightseekorg/whl`, then PyPI |
| `post` | `0.1.0.post20261111` | `lightseekorg/whl` by default |
| `rc` | `0.1.0rc20261112` | `lightseekorg/whl` only |

For a `post` release, explicitly enable `publish_post_to_pypi` to upload the
tested wheels to PyPI after publication to the wheel repository succeeds. This
option defaults to false and is accepted only for `post`. Post versions on PyPI
sort above their base version and participate in normal pip upgrades.

For `post` and `rc`, `version_date` defaults to the current UTC date in
`YYYYMMDD` form. A `post` run checks existing engine releases in
`lightseekorg/whl` and advances by calendar days until it finds an unused post
version. If `0.1.0.post20261111` exists, another run can publish
`0.1.0.post20261112` on the same day. The date is a version identifier and can
be ahead of the actual build date. Only an explicit `rc` selection produces an
rc; it uses the requested date without automatic advancement.

Leave `version_date` empty for a stable `release`. The workflow resolves the
version once and changes the Python package version only in the build checkout.
The committed base version and Rust crate versions remain unchanged. A manual
stable release publishes the committed base version, so merge its version bump
first.

Wheels are attached to
[`lightseekorg/whl` releases](https://github.com/lightseekorg/whl/releases)
under `tokenspeed-engine-v<VERSION>`. `rc` and nightly releases are marked as
GitHub prereleases; `post` and `release` use normal GitHub releases. The
workflow also creates or updates the pip indexes in the wheel repository's
`gh-pages` branch, retaining historical links and adding SHA256 hashes. No
manual directory preparation is needed. GitHub Pages serves each index update
after its deployment finishes.

```bash
# Stable wheels mirrored from a release.
pip install --index-url https://lightseek.org/whl/ tokenspeed-engine
# Nightlies, post releases and explicitly selected release candidates.
pip install --index-url https://lightseek.org/whl/nightly/ tokenspeed-engine
pip install --pre --index-url https://lightseek.org/whl/nightly/ 'tokenspeed-engine==0.1.0rc20261112'
```

The `https://lightseek.org/whl/nightly/rocm7.2/` index receives the same
engine nightly, post and rc wheels. An rc sorts below the same base version's
final and post releases, so pin the exact version when testing it.

Use **Re-run failed jobs** to upload missing files from the same source
commit. In a manual run, **Re-run all jobs** resolves the version again and
may allocate a new post date; use **Re-run failed jobs** to retain the
original version. Only a nightly with `replace_nightly` overwrites existing
assets. A different commit requires a new post run, an unused rc date, or a
new base version for a stable release.

Wheels support Linux with glibc 2.28 or newer on x86_64 and aarch64. Each
architecture has two wheels: `cp311-cp311` for CPython 3.11 and `cp312-abi3`
for standard, GIL-enabled CPython 3.12 and later. Python 3.10 is no longer
supported. Both native extensions and the scheduler binding use the same ABI
contract, and neither bundles a CPython shared library.

The release workflow tests the same abi3 wheel on Python 3.12–3.15 in separate
containers and virtual environments. Coverage includes scheduler import,
process naming, and failure exit with a lingering Python thread. Installing a
wheel requires no Rust toolchain.

The build uses a full checkout because the engine also compiles the sibling
scheduler source. No source distribution is published; source builds must use
the repository checkout and the dependencies described above.

Configure the `tokenspeed-engine` project's PyPI Trusted Publisher with owner
`lightseekorg`, repository `tokenspeed`, workflow filename
`release-tokenspeed-engine.yml`, and GitHub environment `pypi`. Publication
uses GitHub OIDC and does not require a stored PyPI token. The workflow also
needs `LIGHTSEEK_BOT_TOKEN` with release and contents write access to
`lightseekorg/whl`, authenticated as `lightseek-bot`.

## Releasing Rust crates

Use **Release TokenSpeed Engine Crates** in GitHub Actions. Select `dry-run`
to build and verify the workspace's package archives without uploading.
Select `publish` on `main` to publish missing versions in dependency order;
versions already on crates.io are skipped, so a partial release can be rerun.
The run summary lists each package's version and the source commit.

Before a release, update `[workspace.package].version` in `Cargo.toml` and
the internal dependency versions in `crates/*/Cargo.toml`, run
`cargo update --workspace` to refresh `Cargo.lock`, and merge the version
change. The workflow publishes the committed versions; it does not bump them.

Publishing uses crates.io Trusted Publishing rather than a stored API token.
Configure it once:

1. Create the GitHub environment `crates-io` and restrict its deployment
   branches to `main`.
2. In each published crate's **Settings → Trusted Publishing**, add a GitHub
   publisher with repository owner `lightseekorg`, repository `tokenspeed`,
   workflow filename `release-tokenspeed-engine-crates.yml`, and environment
   `crates-io`.

New crates need their initial token-based publication before Trusted
Publishing can be configured. Registry rate limits still apply.

## Running against an engine

Start a headless engine. TokenSpeed launches one rank process per GPU and dials
the handshake address that the client binds:

```bash
ts serve --headless --model <model> \
  --data-parallel-rpc-port 30500 [--data-parallel-size N --dist-init-addr <host:port>]
cargo run --release --example generate -- tcp://127.0.0.1:30500 <N> <max-new-tokens> <prompts-file>
```

Each line of the prompts file is a comma-separated list of prompt token ids.

Python control callers can distinguish `ControlQueueTimeout` (the operation
was not sent and the client remains usable) from `ControlTimeout` (a dispatched
operation expired and closed the client). Both inherit from `EngineError`, so
existing error handlers remain compatible. A fatal timeout requires engine
recovery; retrying that client cannot revive it.
