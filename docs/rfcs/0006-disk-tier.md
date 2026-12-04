# RFC 0006: A local SSD tier below the Host cache

Status: In progress. Builds on RFC 0004 (peer prefix sharing) and RFC 0005
(runtime P/D roles).

## Summary

Add the node's local NVMe as a third prefix-cache tier, `kDisk`, below the
Device and Host tiers. The tier lives in the same coordinator, the same
`BoundaryTree` and the same prefix indexes as the other two, so a page still
has exactly one owner and hybrid models (sliding windows, State checkpoints)
need no special case. The Host tier writes back to the Disk tier in the
background; a request whose prefix sits on Disk has it read into Host before
admission and then admits as an ordinary Host hit. Peer prefix sharing
extends to Disk: a holder pushes Disk pages straight into the reader's memory,
reading them with io_uring into a staging ring and writing each chunk over
RDMA as soon as it is read. Staging and Host pool pieces are probed
individually for fixed-buffer registration when needed.

The Disk tier never outlives its process: a restart reuses the file and
ignores its contents.

## Motivation

Agent workloads keep long sessions alive for minutes to hours. Host memory
holds a few hundred GB per node; the node's NVMe holds several TB and reads
at device speed (one data-center NVMe drive reads 7 GB/s at 256 KiB blocks
and 32 requests in flight, measured with this RFC's executor). Recomputing a
100K-token prefix of an 8B model takes seconds of prefill; reading its KV
from one drive takes about two.

Two properties make an external store a poor fit:

- **Dependencies.** A hybrid model resumes at a boundary only with the KV
  pages, the sliding window behind the boundary and every State checkpoint
  at it. Only the owner's `BoundaryTree` knows these dependencies; a flat
  key-value store evicts them independently (`cache-concepts.md`).
- **Write-back.** The Host tier already runs write-back; the coordinator's
  write-back and peer sharing are both incompatible with L3 storage
  (`SchedulerConfig::Validate`).

### Prior art

- **3FS USRBIO** submits I/O through a shared ring to the 3FS client process
  and reads into a registered shared buffer. It requires 3FS.
- **Mooncake's SSD offload** writes memory replicas to a local file and serves
  remote reads through the owner: the owner reads a batch into a buffer it
  leases to the requester, which then pulls it over RDMA and releases it.
  The SSD read and the network transfer are serial, and the lease adds two
  round trips. Pushing chunks to the requester's final buffer as they are
  read removes both; this RFC does that for peer reads.
- **SGLang HiCache** and **vLLM's offloading connector** treat SSD as one more
  key-value store under the Host tier.

## Design

### Terms

- **Clean / dirty**: a Host entry whose key is also published on Disk is
  clean; dropping it loses nothing. Any other Host entry is dirty.
- **Cleaning**: writing dirty Host entries to Disk ahead of need.
- **Prefetch**: reading a request's Disk-only prefix into Host before its
  admission.
- **Push**: a holder reading its Disk pages and writing them into a reader's
  memory.

### Invariants

1. **One owner, one tree.** Disk entries are registered in the owner's prefix
   indexes and hold `BoundaryTree` nodes like Device and Host entries. Gaps,
   dead entries and checkpoint dependencies are judged across all three
   tiers.
2. **The forward never waits for the SSD.** Disk feeds only Host. A request
   waits for its prefetch before admission, holding no Device pages and no
   request slot.
3. **Device write-back never waits for the SSD.** The Host tier keeps clean
   capacity by cleaning in the background; a Host placement drops clean
   entries before dirty ones.
4. **Nothing is published before it retired.** A Disk entry is published after
   every rank's write completed; a prefetched Host entry after every rank's
   read completed. Until then the operation holds its source and destination
   blocks.
5. **One path.** A prefetched prefix is an ordinary Host hit; a pushed peer
   page lands like any peer page.

### Tier model

```
 Device ──stream-ordered write-back──▶ Host ──cleaning (io_uring writes)──▶ Disk
   ▲                                     │  ▲                                │
   └──────layerwise H2D (Host hit)───────┘  └───prefetch (io_uring reads)────┘
```

The Disk tier requires Host write-back (`host_write_policy = kWriteBack`) and
excludes L3. Its `BlockPool` uses the Host packing. Each logical block maps to
a contiguous file range starting at `parent * parent_bytes + child * block_bytes`,
the same offset it occupies in the Host pool.

### Storage and I/O

Each cache-owning rank owns one preallocated file on local NVMe, opened with
`O_DIRECT`. There is no metadata file: the scheduler's index is the only
record, and a restart starts from an empty index. With the Disk tier on, the
Host layout rounds every group's block and the parent up to 4 KiB, the
direct-I/O alignment.

The engine host's Rust executor (`ts-disk`) moves aligned ranges between the
file and registered memory. With either backend, it can split a range at
memory piece boundaries or at the configured `max_io_bytes` limit. Both
backends reject an empty piece table, more than 16,384 pieces, or any piece
with an unmapped address or a hole in its mapping. The backend is chosen
explicitly.

- **io_uring** uses one thread and registers the Host pool and peer push ring
  as fixed buffers in pieces of at most 1 GiB. Each request stays within one
  piece. If bulk registration returns `EFAULT`, `ENOMEM`, `EINVAL`, `E2BIG`,
  `EPERM`, or `EOPNOTSUPP`, the executor probes the first 4 KiB of each piece. A
  piece that returns `EFAULT` uses a shared `memfd`-backed bounce pool. The
  bounce pool is probed independently so kernels that reject file-backed
  `MAP_SHARED` fixed-buffer registration (such as Linux 5.10) route bounce I/O
  through non-fixed requests without excluding direct pieces from fixed
  registration. If combined registration fails with a mapping-eligibility error
  (`EFAULT`, `EOPNOTSUPP`, `EINVAL`, or `EPERM`) while partially checked
  pieces remain, the executor probes those pieces in full to detect mapping
  boundaries or unsupported VMAs beyond the first page and excludes individually
  ineligible pieces before searching the remaining set. A probe that returns
  `ENOMEM`, `EINVAL`, `E2BIG`, `EPERM`, or `EOPNOTSUPP` leaves its piece out of
  fixed registration. If combined registration still hits a registration limit
  or policy fallback (`ENOMEM`, `EINVAL`, `E2BIG`, `EPERM`, or `EOPNOTSUPP`),
  the executor searches for the largest prefix the kernel accepts, ordered by
  ascending buffer size. The shared bounce pool wins size ties, and direct
  pieces of equal size are ordered by piece index. Fixed indices follow piece
  order with the bounce pool last if selected. Other direct pieces use
  non-fixed `O_DIRECT`. Bounce I/O also uses non-fixed requests when its pool is
  ineligible, unselected, or exceeds 1 GiB. Transient `EINTR` on buffer
  registration or unregistration is retried up to a bounded limit; other
  registration errors stop startup. `Executor::start` waits for the worker to
  activate an `R_DISABLED` ring before returning; if `IORING_REGISTER_ENABLE_RINGS`
  is rejected by policy (`EPERM`, `ENOSYS`, or `EINVAL`), startup falls back to
  an already-enabled ring and reestablishes its routes, and otherwise rolls back
  with `StartError::Ring`. The ring uses an ordinary file descriptor and a
  dedicated submission thread without SQPOLL.
- **psync** uses a pool of threads calling `pread`/`pwrite` for hosts whose
  policy refuses io_uring.

All routes rely on the caller's mapping-stability contract: registered pieces
must stay mapped with stable permissions until `close` confirms retirement.
Fixed-buffer `io_uring` transfers operate on pages pinned at registration. For
non-fixed direct I/O on either backend, if `O_DIRECT` returns `EFAULT` on a
CPU-accessible range (for example, device-pinned memory or a mid-piece VMA
boundary), the backend checks VMA coverage and direction permissions (`w` for
reads, `r` for writes) via a point-in-time `/proc/self/maps` snapshot (falling
back to coverage-only `msync` if `/proc/self/maps` cannot be read), allocates a
`memfd`-backed bounce pool on demand if needed, switches the piece to bounce
I/O, and retries from the completed offset. Bounce transfers copy to and from
caller addresses through kernel `pread`/`pwrite` on the shared `memfd` backing
the bounce pool so invalid, insufficient-permission, `PROT_NONE`, or
concurrently unmapped caller ranges propagate `IoError::Os(EFAULT)` without
`SIGSEGV`; those syscalls contain access faults against whichever mapping is
present at syscall time without checking VMA identity across the snapshot.

Reads go ahead of writes; on `io_uring`, read SQEs are tagged best-effort
priority 0 (`IOPRIO_CLASS_BE`, level 0) and write SQEs best-effort priority 7
(lowest best-effort level, avoiding idle-class starvation under BFQ or
mq-deadline). Writes pass a token bucket set to the configured byte budget,
which protects the drive's endurance, and take at most a bounded share of the
requests in flight. A job reports once, after every request it issued retired;
neither backend can stop a request the kernel already has, so a job's blocks
stay held until it reports. Cancellation drops queued chunks, and io_uring
skips further attempts once an issued request completes. If `cancel` retires
the job immediately, it runs the completion callback synchronously on the
calling thread; if that callback panics, `cancel` records
`CloseError::CallbackPanic` and propagates the panic to a non-unwinding caller
(or logs and forgets an opaque payload if the thread is already unwinding).

`Executor::close(timeout)` immediately closes queue admission and cancels
queued work. The first closer delivers callbacks for jobs it cancels
synchronously; `timeout` starts on entry and bounds any remaining wait after
synchronous callback delivery (an already-completed terminal result is returned
immediately once callbacks finish). Worker joins run in the background without
running arbitrary user panic-payload destructors on the reaper thread. Active
cancellation callbacks from both `cancel()` and `close()` are tracked and must
finish before `close` returns `Ok(())` or any drained fault. A close from an
executor worker returns `CloseError::CalledFromWorker`, and a close from an
active cancellation callback returns `CloseError::CalledFromCallback`, unless a
permanent unsafe failure (`ReaperFailed` or `Unretired`) is already known. A
wait deadline that expires before shutdown completes returns
`CloseError::TimedOut` to that caller; a subsequent close can still succeed
after clean shutdown. Once all workers exit, all active cancellation callbacks
finish, and all kernel I/O retires, any recorded breakdown or panic returns a
drained fault (`BackendBreakdown`, `WorkerPanic`, or `CallbackPanic`) for which
`CloseError::is_memory_safe_to_unmap()` is true, and memory ownership leases
attached via `Executor::retain_until_retired` (such as the peer staging ring and
Host pool reference) are released. Caught worker and callback panics are logged
in unwind-contained guards, and opaque caught, secondary, or already-unwinding
panic payloads are forgotten rather than running arbitrary user destructors on
worker or shutdown paths. On `io_uring`, SQEs consumed by the kernel are
tracked separately from SQEs staged in the submission queue: on wake failure
or callback panic, any unconsumed SQEs are reclaimed and cancelled without
reaching the kernel, and subsequent draining and wake-poll retirement use
completion-only waits (`to_submit = 0`). A completion callback panic on the
`io_uring` worker closes admission, cancels queued and unconsumed work, and
drains any already-consumed in-flight data SQEs (delivering their completions)
before retiring the wake poll, unregistering fixed buffers, and reporting
`CloseError::WorkerPanic` if all I/O and teardown steps retire cleanly, or
`CloseError::Unretired` if sibling draining, wake-poll retirement, or buffer
unregistration fails. Producer-side `eventfd` signalling failure immediately
publishes breakdown and closes admission, while the worker bounds armed
wake-poll waits so it observes the fault without stalling. After a wake
failure, the io_uring worker cancels queued/unconsumed work and reaps
already-consumed data completions without issuing new work or retries. Once
closing is observed, the io_uring worker stops arming new wake polls and
retires any already-consumed armed wake poll before unregistering fixed
buffers (preventing Linux 5.10 `IORING_UNREGISTER_BUFFERS` stalls); if
signaling or reaping an armed wake poll fails and the poll cannot be proven
retired, ring teardown skips unregistration and marks `CloseError::Unretired`.
Ring teardown unregisters fixed buffers when registration succeeded (retrying
`EINTR` up to a bounded limit and treating `ENXIO` as already unregistered).
If unregistering fails or data requests remain unretired, the ring, its bounce
pool, and the backing file descriptor stay alive for the life of the process
and `close` returns `CloseError::Unretired` (or `CloseError::ReaperFailed` if
the reaper thread could not start), retaining attached memory leases for the
life of the process. Attached memory leases released on clean or drained-fault
shutdown are dropped individually under unwind containment so a panicking
lease destructor cannot abort an unwinding `Executor::drop`; if
`Executor::drop` encounters a retryable shutdown outcome (`TimedOut`,
`CalledFromWorker`, or `CalledFromCallback`), leases stay in shared lifecycle
state so the reaper or final callback guard releases them once safe retirement
completes (or retains them permanently if retirement ends in `Unretired`). The
reaper publishes terminal shutdown before emitting worker-panic diagnostics so
a reentrant tracing subscriber calling `close` never stalls on the reaper. If
`Executor::start` fails after spawning earlier threads, it joins those threads
directly on the calling thread without spawning a reaper; on a never-submitted
startup ring (zero SQEs submitted), explicit `unregister_buffers` is the
synchronous unpin point, and closing the ring precedes releasing its bounce
pool VMA and file so any kernel page pins survive until deferred teardown. Active psync workers hold
their bounce buffers until their transfers return. Callers pass buffer addresses
as integers and keep the registered regions mapped until `close` returns
`Ok(())` or an error with `is_memory_safe_to_unmap() == true`, or for the life
of the process otherwise. From submission until the job's completion callback
runs or shutdown confirms retirement, a disk read requires a writable buffer
with exclusive access for the executor. A disk write requires readable memory
whose contents stay unchanged and can be shared with other readers.

### Cleaning

Every plan, if the Host tier's free plus clean capacity is below a watermark,
the scheduler picks the oldest dirty Host-only entries, in Host eviction
order, within the operation credits (at most `max(1, max_operations / 4)`
concurrent write operations, leaving one operation reserved for reads whenever
`max_operations > 1`), and writes them to Disk blocks it allocates (evicting
Disk entries if needed). Cleaning admission can further gate writes via the
`--disk-tier-config` JSON keys `require_reuse_for_cleaning` (boolean; requires
a Host entry to have been reused before cleaning) and `min_clean_tokens`
(minimum branch prefix length in tokens) to curb write amplification on
one-shot or short prefixes. The write holds its Host sources
and Disk destinations; when every rank retired it, the Disk entries are
published with the Host entries' metadata (access epoch, logical position,
boundary kind) and the Host entries become clean. Entries already on Disk, a
peer's demoted chain and superseded checkpoint inputs are not written.

Cleaning copies; it never removes anything from Host, so a partly cleaned
segment opens no gap. A Host placement takes, in order: dead entries, entries
the Device holds, clean entries, then dirty entries by recency. The
write-back segment plan, which places what Device evictions write back,
applies this order to whole victims, checking that their expanded dependencies
are also clean. Block-by-block placement for prefetch and peer landings follows
the same class order. Device KV duplicates must preserve the contiguous Device
prefix and required Host windows; a State victim includes its unpinned siblings.
Disk-only ancestors keep Host descendants live in both placement and collection.

### Prefetch

A request with no Device or Host hit covering its cacheable prefix probes
Disk next: the keys the Disk index holds stand in as Host hits for the
Host-suffix probe (`ProbeHostSuffix`), the same hook L3 uses, so one matcher
picks the longest resumable boundary under every group's rule. The scheduler
allocates Host destinations for the keys Host lacks, holds the Disk sources,
and the request waits in `Prefetching` (holding no Device pages) until every
rank read them. The Host entries are then published, held for the request by
a Ready hold, and the request admits as an ordinary Host hit. A soft deadline
lets the request admit from its local hit while the read keeps its blocks. A
failed read removes the Disk entries it named.

### Hybrid attention

No hybrid-specific code: Disk follows the Host tier's rules.

- A State checkpoint is valid only at its exact boundary and only together
  with its history. With no history on any tier it is dead.
- A sliding group prefetches only the window behind the boundary.
- A tail is read and written whole. The tail table keeps a hint while any tier,
  or a write in flight, holds an entry for it.
- Replayable groups never reach Host, hence never Disk.
- `CheckpointTree` ranks checkpoints across the three tiers.

### Disk eviction

Free capacity first, then dead entries, then least recently used entries
(checkpoint retention rank included). Equal-age pages leave from the suffix,
so a parent page leaves after its children; a State checkpoint takes its
State siblings at the same boundary along. Entries a prefetch or a peer lease
holds are not evicted. Eviction does no I/O: it drops the index entry and the
slot is overwritten later.

### Peer sharing

**Holder.** A lookup probes Device, Host and Disk, and lists each page from
the fastest tier that holds it; `PeerPage::tier` may now be `kDisk`. A hard pin
holds Disk entries like the others. RFC 0004's argument that answers hold
until the next head applies unchanged: Disk entries are placed, evicted and
published only in plans.

Every rank runs a push endpoint (`peer::push`), named in its layout beside its
transfer engine session; the layout's Host group layout is also the Disk's.
A reader member asks the holder member of its own index to PUSH the Disk
pages of its shard: the Disk block ids, and for each block its fields' offsets
in the block and their destinations in the reader's memory, within a budget.
The holder rank reads each block with its Disk executor into a slot of a
staging ring registered with that executor and with the transfer engine
(FREE → SSD_READING → RDMA_WRITING → FREE) and writes the block's fields to
the reader with the transfer engine as soon as the read completes, so reads
and network transfers overlap. A slot holds the largest block; a full ring
applies backpressure. The member reports its part of the landing once its
reads and the push both ended. Neither the holder's scheduler nor its forward
thread takes part.

**Reader and landing tier.** `--peer-prefix-landing-tier` selects where a peer
prefix lands, with no default:

- `device`: RFC 0004's landing. Pages from the holder's Device or Host are
  read with one-sided reads; Disk pages are pushed into the same Device
  pages. The PUSH leaves at the point the reads start (after the plan's
  device work). The Device pages wait an SSD read longer.
- `host`: the whole peer span lands in Host blocks the plan allocates, as an
  L3 GET's destinations: Device and Host pages by one-sided reads, Disk pages
  by push. After the release vouches for them, they are published as Host
  entries under a Ready hold and the request admits as an ordinary Host hit.
  No Device pages wait for the transfer; the cost is Host capacity and one
  H2D copy.

Both share RFC 0004's lookup, pin and release, the whole-or-nothing landing
and the holder's vouching at release.

**Write fence.** A push makes the holder a remote writer into the reader's
memory, so a landing the reader gave up must not take late writes into pages
it reuses. The holder posts no write past the push's budget. A reader that
stops waiting at the budget sends CANCEL on the PUSH's channel, and the holder
acknowledges once every write of the job retired, or at once when none runs;
only then, or after a bounded wait for that, does the member report its part
failed, and the landing's pages are then held for the read quarantine, which
outlasts the transfer engine's own timeout, as for a failed read (RFC 0004,
Faults). The transfer engine's registration is not revoked: late writes are
bounded by the holder's budget and the engine's timeout, as late reads
already are.

**Capability.** A holder with a Disk tier serves pushes from its endpoint and
lists Disk pages; one without lists only its Device and Host. Every reader of
a build that lists Disk pages accepts them.

### Roles

Fused and P roles hold and read. The D role holds: it cleans the histories it
decoded to Disk for the next turn's P to read, and its remote admission keeps
the Device-plus-Host contract.

### Faults

- **A write fails**: nothing is published; the Host entry stays dirty.
- **A read fails**: the request admits from its local hit; the Disk entries
  read are removed.
- **A request never retires**: its blocks stay held for the process, and the
  executor stops admitting work once its queue cannot drain.
- **The holder's read fails during a push**: the landing gives up whole; the
  reader admits from its local hit.
- **A weight update or flush** clears the Disk index after every Disk
  operation retired; the file is not touched. A Disk operation is never
  retained across a clear, since a write finishing after it would publish old
  contents: one still in flight past the drain timeout fails the clear.

### Configuration

- `--disk-tier-paths`: one directory per drive; ranks' files are spread over
  them.
- `--disk-tier-size-gb`: Disk capacity per rank.
- `--disk-tier-io io_uring|psync`: the backend; required.
- `--disk-tier-write-mbps`: the write budget per rank; required.
- `--peer-prefix-landing-tier device|host`: required with peer sharing.

### Observability

Disk hit tokens, prefetch latency and failures, cleaning bytes and dropped
dirty entries, clean and dirty Host blocks, Disk occupancy and evictions,
executor queue depth and latency, write-budget waits; peer tokens by source
tier, push SSD time, ring waits, RDMA time and overlap, CANCEL and revocation
counts.

## Phases

1. `ts-disk` and a cold-read baseline.
2. The local Disk tier: three-tier index, cleaning, prefetch, the control
   plane's disk module, configuration.
3. Peer push: push endpoints and the staging ring, reader PUSH and CANCEL,
   the write fence, the Host landing tier, router credit for Disk sources.
4. Later: the D role's remote admission probing Disk, retraction images
   spilling to Disk, writing replicated payloads once per node.

## Testing

- Scheduler (C++): three-tier counts in `BoundaryTree`; cleaning on
  full-history, sliding and State group sets; clean-before-dirty Host
  placement; Disk eviction opens no gap; prefetch reads only what Host lacks;
  held Disk entries are not evicted; Disk pages exported and pinned for peers.
- Executor (Rust): byte round trips through both backends, alignment and
  bounds checks, write pacing, cancellation, close with queued and running
  work; push pipelining, backpressure, deadlines and CANCEL acknowledgments.
- GPU: outputs identical to recomputation with Disk hits, and with peer reads
  from Disk in both landing tiers; holder or reader killed mid-push.

## Open questions

1. The write budget, and whether only entries hit at least twice are worth
   writing.
2. Scheduler memory and planning cost with millions of Disk entries per rank.
3. Replicated payloads (MLA under attention TP) are written once per rank.
