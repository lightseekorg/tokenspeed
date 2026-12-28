# RFC 0006: A local SSD tier below the Host cache

Status: Phases 1 through 3 implemented; phase 4 is open. Builds on
[RFC 0004 (peer prefix sharing)](0004-peer-prefix-sharing.md) and
[RFC 0005 (runtime P/D roles)](0005-runtime-pd-roles.md).

## Summary

Add the node's local NVMe as a third prefix-cache tier, `kDisk`, below the
Device and Host tiers. The tier lives in the same coordinator, the same
`BoundaryTree`, and the same prefix indexes as the other two, so a page still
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
  pages, the sliding window behind the boundary, and every State checkpoint
  at it. Only the owner's `BoundaryTree` knows these dependencies; a flat
  key-value store evicts them independently (see
  [Cache concepts](../design/cache-concepts.md)).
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
   dead entries, and checkpoint dependencies are judged across all three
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

The following diagram shows how data moves among the three tiers.

```text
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
`O_DIRECT | O_NOFOLLOW` under a non-blocking exclusive `flock` (preventing
concurrent ranks or stale processes from sharing a backing file) after an
upper-bound free-block precheck on the locked descriptor via `fstatvfs`
(`f_bfree`, leaving reserved-block permission enforcement to `fallocate`). There
is no metadata file: the scheduler's index is the only record, and a restart
reuses the file (preserving any larger pre-existing allocation) and ignores what
is in it. With the Disk tier on, the Host layout rounds every group's block and
the parent up to 4 KiB, the direct-I/O alignment.

The engine host's Rust executor (`ts-disk`) moves aligned ranges between the
file and registered memory. With either backend, it coalesces contiguous
`(file_offset, address)` spans across consecutive whole `Io`s within a
registered piece (splitting any failed coalesced read back into per-row
requests so exact per-row fault attribution is preserved) and splits oversized
requests at memory piece boundaries or at the direction's request cap
(`max_io_bytes` for writes, and `min(max_io_bytes, 1 MiB)` by default or
`TOKENSPEED_DISK_READ_MAX_IO_BYTES` for reads so single-stream reads keep
multiple NVMe flash dies active). Both
backends reject an empty piece table, more than 16,384 pieces, or any piece
with an unmapped address or a hole in its mapping. The backend is chosen
explicitly.

- **io_uring** uses one thread and registers ordinary Host pool and peer push
  ring regions as fixed buffers in pieces of at most 1 GiB. Pieces backed by
  explicit Linux HugeTLB mappings (`VmFlags: ht`, 2 MiB or 1 GiB pages) bypass
  `IORING_REGISTER_BUFFERS` and start on the unregistered direct `O_DIRECT`
  path — avoiding Linux 5.10's quadratic kernel CPU stall across HugeTLB iovecs
  at startup while retaining the bounce fallback if `O_DIRECT` later returns
  `EFAULT`. This routing applies unconditionally across Linux kernels to keep a
  single execution path without kernel-version gating, and `/proc/self/smaps` is
  consulted only after `/proc/self/maps` shows a non-anonymous VMA
  (`dev != 00:00` or `inode != 0`) overlapping the queried ranges so ordinary
  anonymous Host pools skip page-table walks at startup. If `/proc/self/smaps` cannot be opened or read,
  unverified pieces also route to unregistered `O_DIRECT` with a warning rather
  than risking a fixed-buffer registration stall, while the staging ring stays
  on ordinary pages. When the Host pool is HugeTLB-backed, the peer
  push staging ring also allocates 2 MiB HugeTLB pages when available (falling
  back to standard anonymous pages with a warning if the HugeTLB pool is
  exhausted). Each
  request stays within one piece. If bulk registration of non-HugeTLB pieces
  fails with a policy or mapping error (`EFAULT`, `ENOMEM`, `EINVAL`, `E2BIG`, `EPERM`, or
  `EOPNOTSUPP`), the executor probes
  the first 4 KiB of each piece, routes `EFAULT` pieces through a shared
  `memfd`-backed bounce pool (`queue_depth × max_io_bytes`), probes the bounce
  pool independently (so kernels rejecting `MAP_SHARED` fixed registration keep
  direct pieces fixed), re-probes partially checked pieces on combined mapping
  errors, and falls back to the largest size-ordered prefix the kernel accepts
  (with remaining direct pieces using non-fixed `O_DIRECT`). Transient `EINTR`
  on register/unregister is retried up to a bounded limit. The ring uses an
  ordinary file descriptor and a dedicated submission thread without SQPOLL.
- **psync** uses a pool of threads calling `pread`/`pwrite` for hosts whose
  policy refuses io_uring, allocating a per-worker `memfd` bounce buffer on
  demand when needed.

Registered pieces must stay mapped with stable permissions until `close`
confirms retirement. For non-fixed direct I/O on either backend, if `O_DIRECT`
returns `EFAULT` on a CPU-accessible range (for example, device-pinned memory
or a mid-piece VMA boundary), the backend checks VMA coverage and permissions
via `/proc/self/maps` (with `msync` fallback), switches the piece to bounce
I/O, and retries from the completed offset. Bounce transfers copy through
kernel `pread`/`pwrite` on the backing `memfd` (offloaded on `io_uring` to a
bounded NUMA-local worker pool, configurable via
`TOKENSPEED_DISK_BOUNCE_WORKERS`), so inaccessible caller ranges propagate
`IoError::Os(EFAULT)` without `SIGSEGV`.

Reads go ahead of writes; while reads are queued or in flight, dispatch favors
reads 16:1 by bytes and admits at most one 1 MiB write slice in flight to the
kernel at a time (including retried writes and bounce-prepared writes waiting
for SQE submission, with async bounce-write preparing slots capped to half the
ring), resuming full `max_io_bytes` chunks up to `write_queue_depth` once reads
drain. On `io_uring`, read SQEs are tagged best-effort priority 0
(`IOPRIO_CLASS_BE`, level 0) and write SQEs best-effort priority 7 (lowest
best-effort level, avoiding idle-class starvation under BFQ or mq-deadline),
falling back transparently if the kernel rejects `ioprio` (disabling `ioprio`
only after an untagged retry moves past `EINVAL`/`EOPNOTSUPP`). Writes pass a
token bucket set to the configured byte budget,
which protects the drive's endurance, and take at most a bounded share of the
requests in flight. A job reports once, after every request it issued retired;
neither backend can stop a request the kernel already has, so a job's blocks
stay held until it reports. Cancellation drops queued chunks, and io_uring
skips further attempts once an issued request completes.

`Executor::close(timeout)` immediately closes queue admission, cancels queued
work, delivers cancellation callbacks synchronously on the first close caller,
and waits up to `timeout` for worker threads and active callbacks to retire
(worker joins run on a background reaper thread). A close from a worker or active
cancellation callback returns `CalledFromWorker` / `CalledFromCallback` (unless
`Unretired` or `ReaperFailed` is already known); an expired deadline returns
retryable `TimedOut`. Once all workers and callbacks finish and kernel I/O
retires, any recorded fault returns a drained error (`BackendBreakdown`,
`WorkerPanic`, or `CallbackPanic`, for which `is_memory_safe_to_unmap()` is true)
and attached memory leases (`Executor::retain_until_retired`, such as the peer
staging ring and Host pool reference) are released.

On `io_uring`, teardown retires any armed wake `PollAdd` before
`IORING_UNREGISTER_BUFFERS` (preventing Linux 5.10 stalls) and retries
transient `EINTR` (treating `ENXIO` as already unregistered). If a ring breaks
down or a callback panics while data SQEs remain in flight, or if wake-poll
retirement, buffer unregistration, or reaper startup fails, the ring, bounce
pool, file descriptor, and attached memory leases are retained for the life of
the process and `close` returns `Unretired` or `ReaperFailed`. On retryable
`Executor::drop` outcomes, attached leases remain held until retirement
completes (or permanently on `Unretired`). If `Executor::start` fails after
spawning earlier threads, it joins them directly without spawning a reaper.
Active psync workers hold their bounce buffers until their transfers return.
Callers pass buffer addresses as integers and keep the registered regions
mapped until `close` returns `Ok(())` or an error with
`is_memory_safe_to_unmap() == true`, or for the life of the process otherwise.
From submission until the job's completion callback runs or shutdown confirms
retirement, a disk read requires a writable buffer with exclusive access for
the executor. A disk write requires readable memory whose contents stay
unchanged and can be shared with other readers.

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
failed read invalidates only the confirmed `failed_rows` that still match
the read's Disk snapshot. An empty `failed_rows` list evicts no Disk rows.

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

**Holder.** A lookup probes Device, Host, and Disk, and lists each page from
the fastest tier that holds it; `PeerPage::tier` may now be `kDisk`. A hard pin
holds Disk entries like the others. RFC 0004's argument that answers hold
until the next head applies unchanged: Disk entries are placed, evicted, and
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

**Reader and landing tier.** Readers select `--peer-prefix-landing-tier host`.
The reader reserves Host blocks for the missing prefix. It fetches Device and
Host pages by one-sided reads and accepts a push for Disk pages. Once release
confirms the entire transfer, the reader publishes the Host entries under a
Ready hold. Ordinary prefill admission can then load the prefix onto Device.
A decode-only holder can export with or without Host L2 and can omit the
landing tier.

**Write fence.** A push makes the holder a remote writer into the reader's
memory, so a landing the reader gave up must not take late writes into pages
it reuses. The holder posts no write past the push's budget. A reader that
stops waiting at the budget sends CANCEL on the PUSH's channel, and the holder
acknowledges once every write of the job retired, or at once when none runs;
only then, or after a bounded wait for that, does the member report its part
failed, and the landing's pages are then held for the read quarantine, which
outlasts the transfer engine's own timeout, as for a failed read (see
[RFC 0004 fault handling](0004-peer-prefix-sharing.md#faults)). The transfer
engine's registration is not revoked: late writes are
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
- **A read fails**. Host publication is atomic across all rows and owners,
  including Full, SWA, State, and the tail hint. The request admits from its
  local hit. The replica invalidates only Disk rows with a confirmed I/O
  failure from an owner.
- **A Disk degrades**. Four consecutive hard-fault jobs in either direction,
  or an executor breakdown, disable Disk across the replica. Each direction
  tracks its own consecutive hard-fault streak: a successful job in that
  direction resets its streak, while soft/cancelled failures preserve it;
  confirmed EOF marks the affected Disk row unreadable without incrementing the
  breaker streak, and caller memory faults (`EFAULT`) fail the job without
  implicating the Disk row or breaker. When Disk degrades, reads and
  cleaning stop, indexed Disk entries emit their normal removal events, and
  peer offers use Device and Host. Queued I/O is cancelled. In-flight
  operations still drain after ordinary degradation. Completions release
  their references without publishing Host or Disk entries. After an executor
  breakdown, replica agreement quarantines each ticket whose kernel I/O
  cannot be reaped. Those tickets hold their buffers for the process and
  do not count as pending progress.
  The 13 hard device, media, and filesystem errors are `EIO`, `ENXIO`,
  `ENODEV`, `ESTALE`, `EROFS`, `ENOSPC`, `EDQUOT`, `EUCLEAN`,
  `EBADMSG`, `ENOTCONN`, `EREMOTEIO`, `ENOMEDIUM`, and `ENODATA`
  (which can report an unrecovered media read).
  The Disk tier retains the Host tensor's backing storage and its peer staging
  ring. If a cancellation callback panics, close still waits for issued I/O
  within its retirement budget and reports a sticky failure. Each
  `Executor::close(timeout)` caller has its own wait budget. A timed-out waiter
  returns while shutdown continues, and another caller can still observe
  successful retirement. Executor breakdown and unretired I/O remain sticky
  failures. If the Disk tier cannot confirm retirement, it retains both
  allocations. The peer holder checks active jobs and unknown
  retirement fences before rejecting new work on a degraded executor.
  On holder shutdown or job unwind, a read without confirmed retirement keeps
  its staging slot quarantined and the ring mapped until the executor callback
  confirms retirement (reclaiming both on retirement, or retaining the ring
  permanently if the callback is dropped unretired). For a transport fence
  within the shutdown budget, the holder waits until it expires and releases the
  ring. A fence beyond the deadline causes immediate retention of the mapped
  ring.
- **A transient io_uring submit error**. The executor reaps completions and
  retries through `SubmitRetry`. A signal interrupt (`EINTR`) retries
  immediately, including when no submissions are pending. Resource errors
  with pending submissions use bounded backoff. Consumed submissions and
  reaped completions reset the one-second stall limit.
- **The holder's read fails during a push**: the landing gives up whole; the
  reader admits from its local hit.
- **A weight update or flush** clears the Disk index after every Disk
  operation retires. The file stays allocated. The flush preflight discounts
  the Disk transfers' own indexed read sources and cleaning dependencies,
  along with their Host references. Healthy issued operations can detach and
  drain within the clear budget. Other pins, such as a peer export, still
  prevent a clear. A quarantined ticket makes `CanPrepareStorageClear()`
  refuse immediately and warm-up reports a terminal failure.
  `StorageNonStorageClearable()` allows the reload drain to finish with a
  quarantined Disk ticket so the flush can report that refusal and reopen
  admission.

Boundary routes cache per-group residency summaries on each page. A newly
published page extends its parent's summaries in constant work for fixed
cache geometry. Existing residency changes refresh affected descendants and
propagate aggregate route changes to parents until the aggregate stabilizes.
KV events start at mutated boundaries and visit unchanged descendants only
when parent visibility affects them. A decode that appends one page at a time
uses constant work per page for these updates.

### Configuration

- `--disk-tier-paths`: one directory per drive; ranks' files are spread over
  them.
- `--disk-tier-size-gb`: Disk capacity per rank.
- `--disk-tier-io io_uring|psync`: the backend; required.
- `--disk-tier-write-mbps`: the write budget per rank; required.
- `--peer-prefix-landing-tier host` selects Host landing for readers. Decode-only exporters can omit this flag with or without L2.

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
  from Disk into Host; holder or reader killed mid-push.

## Open questions

1. The write budget, and whether only entries hit at least twice are worth
   writing.
2. Scheduler memory and planning cost with millions of Disk entries per rank.
3. Replicated payloads (MLA under attention TP) are written once per rank.
