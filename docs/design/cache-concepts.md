# Cache concepts: prefix matching vs. storage

This document defines the conceptual layering of the cache subsystem: which
concepts are *logical* (token-based, storage-agnostic) and which are *physical*
(storage-based), and which components are allowed to see which. It is the
reference for naming, code placement, and layering decisions in both the C++
scheduler (`tokenspeed-scheduler`) and the Python runtime.

## Registered peer prefix reads

A coordinated peer reader matches a digest of the serving model namespace,
immutable weight generation, and the active recipe's state encoding. An explicit
shared serving name lets replicas mount the same weights at different paths.
Compute precision, fusion, and parallelism are local choices. The transfer planner
checks both descriptors before constructing member reads. Persistent storage has
its own identity.

Peer readers validate the offered pages against each group's transfer policy.
Aggregated engines publish missing policies in the peer descriptor even when
memory saving is disabled. Full-history and sliding-window groups transfer
their retained pages (`full_suffix`), and state groups transfer one checkpoint
(`latest_snapshot`). The local cache recipe stays unchanged.

The registered descriptor declares whether the replica reads as well as holds.
A single-member reader uses the same offer, grant and close as a sharded one.
Reader and holder count their own members. A one-member vote is local.
Equal-layout whole-page routes resolve individual fields against each tier's
registered addresses, just like a sliced route. The original same-layout
namespace scopes replicas without a cross-layout recipe identity. All members
must register a common contract before enabling peer sharing. An older peer
that cannot answer revision 5 discovery yields a local prefill after the lookup
deadline. Disk workers accept only offer-bound push frames.

All source members must pin the proposed checkpoint before the holder grants a
read. A matching Complete requires a successful DONE from every reader member.
Only the original holder's matching CLOSED/COMPLETE reply can publish a hit.
Unknown retirement freezes the landing. A restarted holder or a conflicting
close ends the business attempt with zero reused tokens.

The Rust offer protocol owns lookup deadlines, votes and retirement. A lookup
holds no source pages. Under the scheduler lock, `PinPeerOffer` rechecks
Device readiness and the entire page mapping before storing one ticket per
lease. A failed or duplicate PIN leaves existing tickets intact. After the
members agree on closure, `ClosePeerOffer` drops the ticket's block references
once, with no change to the source's eviction priority. A reader clock tick
can expire a wait or a Host ready hold, but cannot release a holder ticket.

The registered protocol reports current lease and pinned block counts.
The legacy hard-pin timing samples were never populated by registered offers.

Wire revision 5 retains cross-layout peer reads to holder Disk-tier pages while
preserving revision 2's bounded submission window. When every member of a holder
replica serves Disk pushes, its versioned descriptor (format version 3) advertises
per-group exclusive Disk virtual block bounds alongside each member's push
endpoint. A holder that cannot push Disk—or whose push endpoint has been
quarantined on any replica member (propagated via the replica collective and
exposed through `peer_scheduler_state{state="disk_push_quarantined"}`)—truncates
lookups to its Device/Host prefix instead of returning a full miss; a holder
that can push Disk answers lookups with any mix of Device, Host, and Disk pages,
pinning every listed block across all tiers under its offer ticket. Each reader
member plans one-sided READs for Device/Host pages and holder-pushed spans
(tagged with the holder's `(incarnation, offer_id)` via wire frame `P`) for Disk
pages through `PeerReadPlan::plan`, running both concurrently without occupying
local read-worker threads while waiting on Disk pushes. Each holder member
authorizes an offer's id on its push endpoint once pinned—recording the holder's
local monotonic activation time—and rejects pushes for inactive,
mismatched-incarnation, or expired-window offers before touching NVMe.
A queued Disk offer can be restored only with a matching generation and a
registered Disk-capable holder layout. After any holder member loses Disk
capability, new lookups can still use its hot prefix. A duplicate lookup for
an outstanding Disk offer receives a miss. A refreshed offer must bind the
same prefix and page manifest before the reader can retry its PIN.
Every member uses the same agreed Disk capability when pinning an offer, so
a local failure between the capability report and PIN cannot split the
schedulers' cache access order.

Offer-bound Disk pushes have a 35-second acceptance window and a job deadline
of at most 45 seconds past activation. Each reader opens a local 30-second
submission window before voting READY. A delayed GRANT cannot extend it.
Revision 5 readers and holders require matching wire versions.

On a collective FREEZE the reader seals work, publishes fallback once and may
send Release(Abort) immediately. The holder can reuse source KV slots in its
still-registered arena. Bytes read after reuse may reach the old landing;
that lease can no longer publish a hit. The reader retains its own target
references independently of the holder's ACK.

Each member checks its local monotonic clock. For an uncertain outcome or a
native call that never returns, the last possible batch claim is bounded by
the earlier of the submit-window cutoff and sealing the submission gate.
Only after that point plus the retirement bound may the member vote DONE=2.
A late completion from a detached job is ignored. After all DONE votes, an
uncertain landing also waits the configured target quarantine before
TargetRetired. A confirmed clean completion can close earlier. Loss of the
replica's control collective requires external recovery.

The host uses `TOKENSPEED_PEER_READ_RETIREMENT_BOUND_MS` for this bound, for
orphaned holder grants after the 30-second window, and for Disk staging.
The default is 300000 ms; explicit values must be positive. A deployment must
bound the time from its final submission check through any last physical
access, including descheduling, retries, reconnects, accepted remote pushes
and device queues. A socket timeout alone supplies no such guarantee.
When revoking a Disk offer the holder cancels queued and active work; after
the bound it may return the file pin even if a native caller has not returned.
A staging slot has an owner serial and remains exclusive during CPU packing.
A transport write arms a reuse deadline, and a failed call fences the slot.
After expiry the allocator can hand it to a new owner, and stale callbacks or
destructors cannot release that owner's slot. A Disk read holds its staging
slot until the executor confirms retirement. If the holder stops waiting
before that confirmation, it quarantines the slot and retains the ring until
the callback confirms retirement (reclaiming both on retirement, or retaining
the ring permanently if the callback is dropped unretired). At shutdown the
holder waits for transport fences that expire within its budget and retains
the mapped ring immediately if the latest fence exceeds the deadline or a
worker misses the join deadline.
Underlying registrations and backing allocations must remain valid until the
last access. Process death and address reuse across runtime instances require
a device/registration isolation guarantee.

For Disk-tier peer pushes, the holder reads Disk pages in 4 MiB sub-chunks
(`PUSH_SUBCHUNK_BYTES` in `peer/push_stream.rs`) through a shared `ChunkCache`
rather than issuing a separate Disk read per reader or per push job. Each cached
sub-chunk is keyed by `(incarnation, epoch, shard, slot_id, slot_gen,
subchunk_index)` and stays immutable for the entire lifetime of any active
`ChunkLease`: concurrent pushes and peer ranks pulling overlapping prefix pages
attach to the same in-flight or ready sub-chunk lease, and **cached sub-chunk
bytes are never mutated while leased**. A bounded write worker pool (`Writes` in
`peer/push_stream.rs`, capped at `MAX_PUSH_WORKERS = 16`) decouples Disk reads
from RDMA/AscendDirect writes so completed sub-chunks stream out over the
network without blocking read admission.

Within each destination memory region, the holder first merges spans adjacent in
both source and destination into a single RDMA WRITE (`write_spans` in
`peer/push.rs`); these zero-copy merges survive even when packing space is
exhausted. When a write batch contains fragmented runs targeting contiguous
remote addresses inside the same reader memory region (for example, head-sharded
sliding-window draft slices pushed from TP1 to TP8), `gather_write_spans`
(`peer/push.rs`) copies only those fragmented runs into a separate reserved pack
slot carved out of the staging ring budget (`staging_plan` in `disk.rs`), rather
than compacting the shared read slot in place. Reader planning partitions push
items by destination memory region so a coalesced WRITE stays inside one
registration. Set `TOKENSPEED_PEER_PUSH_COALESCE` to `0` or `false`
(case-insensitive) to disable pack-slot reservation and emit uncoalesced spans;
coalescing is enabled by default, and changes take effect on process restart.

Disk-backed peer pushes uphold a cross-component `slot_gen` ABA contract across
the scheduler, wire protocol, and engine: `BlockPool` (`block_pool.h`) assigns a
strictly monotonic 64-bit generation (`CacheBlock::Generation()`) on every block
allocation; `PeerPage` carries `slot_gen` across the wire (`PUSH_V3`) and
`PeerExports::Pin` (`peer_exports.cpp`) gates hard pinning on exact `PeerPage`
equality so a Disk block evicted and reallocated at the same `block_id` between
lookup and pin cannot silently pass validation; and the Rust holder's
`ChunkCache` (`ChunkKey` in `peer/push_stream.rs`) keys physical sub-chunk
deduplication by `(block_id, slot_gen)` (alongside incarnation, epoch, shard,
and sub-chunk index) so a recycled Disk block ID never aliases cached bytes from
an earlier allocation.

Each sub-chunk read checks cancellation, deadline, and executor health before
acquiring a staging slot and submitting its read to `ts_disk::Executor`. A
callback guard (`CallbackEntryGuard`) retains the staging slot and ring lease
until the Disk executor confirms callback retirement, including across
cancellation or shutdown. Before each RDMA WRITE, the write worker checks the
job's cancellation flag and deadline, and fences both the sub-chunk lease and
any reserved pack slot if a write returns `Unknown` retirement. A failed read,
write error, cancellation, executor fault, or deadline expiry stops admitting
new sub-chunks, discards completed reads waiting on write depth, waits for
in-flight writes to retire before sending the terminal reply (`Done { ok: false }`
or `Unknown`) and acknowledging `Cancel` (`Cancelled` or `Unknown`), keeps
in-flight Disk reads draining so source Disk pins remain held until their
executor callbacks retire (abandoning them only when the executor breaks
permanently or during holder shutdown), and evicts uncertain entries before
dropping the job. A final WRITE started before the deadline can finish after it
and still land the push if all sub-chunks land and the job is still live.

After all reader members have retired their reads (or finished quarantining an
unknown retirement), a missing RELEASE reply
can still force the request to recompute. Once its closing deadline passes,
the reader drops the finished request and keeps the exact release message.
New lookups to that holder pause until its pending closes receive terminal
replies. Cleanup retries rotate among those leases and do not occupy active
attempt slots. Healthy holders can continue serving requests. An unknown DMA
retirement stays frozen through its quarantine interval and cannot enter this
retry path until `TargetRetired` and `RELEASE(Abort)` are emitted.

A reader with frozen versioned Device targets pauses new peer reads across
holders. The scheduler suppresses new lookups and discards answered but
unreserved peer hits before admission, recording `local_blocked` (which
consolidates reader-side capacity and retirement blocks).
Requests continue through local cache matching and prefill with the remaining
capacity. In-flight reads and holder serving keep their existing lifetimes.
Only retirement of the last frozen target enables peer reads for new requests
again; cancelling a request or waiting longer does not release its DMA pages.
This prevents further landings from consuming the cache while a failed reader
transport drains. It cannot restore capacity already held by a transfer that
never retires or recover a failed device.

## Two worlds: logical tokens vs. physical storage

### Logical world (token units, storage-agnostic)

**Naming convention: every `*_granularity` quantity (`prefix_granularity`,
`block_granularity`) and `page_size` is measured in logical tokens.** A name
in this family never counts rows, blocks, or bytes; conversely, a quantity
counting storage must not borrow one of these names.

Two quantities anchor the vocabulary:

* **`prefix_granularity`** — the granularity at which prefixes are hashed:
  one chain hash per page of this many tokens. A reuse boundary `T` is any
  token count at which some request published its state: every multiple of
  `prefix_granularity` a request completed, plus the **tails** it published
  wherever it stopped writing — its prompt end, a junction cut, its finish or
  retraction (`hash@T`, the same chained hash over the page's first `T mod P`
  tokens). Two requests share cache below the longest published boundary that
  is a prefix of both.
* **`block_granularity`** — the number of tokens covered by one block-table
  slot (one `CacheBlock`) of a history group. This is the unit in which
  kind-agnostic code (admission, capacity planning, PD slot selection)
  addresses the cache.

A group's **attention kind** (Python `CacheGroupSpec.attn_kind`, the C++
`AttnKind`) is its one classification: what its blocks hold and how long they
stay. There are exactly three, and every scheduler decision that depends on
the group's nature switches on this value and nothing else:

* **`full_history`** (`kFull`) — rows of token history that stay resident for
  the request's whole life; prefix-closed and shared.
* **`sliding_window`** (`kSlidingWindow`) — rows of token history of which
  the trailing `sliding_window_tokens` and optional leading `sink_tokens`
  stay resident; the middle slides out
  (`ExpiredBlockEndAt`). A trailing window of token rows (DeepSeek V4.1's SWA
  kv and compressor tails) is this kind whatever a kernel calls its buffer.
* **`state`** (`kState`) — recurrent/conv state whose block holds the state
  after some token count, whichever count a forward happened to end at. A
  state summarizes everything before it, so nothing in it ever slides out and
  it carries no window. A request holds exactly two blocks of every state
  group (see "Recurrent state: two slots, natural checkpoints").

The first two are the **history** groups: their declaration is **row
geometry** (`rows_per_page` × `entry_stride_tokens`, exposed as
**`page_size`**, the group's `block_granularity`), and they are the paged
KV-cache consumers whose blocks physically hold rows of entries (per-token KV,
sliding windows, compressed entries, compressor input tails). "Page"
vocabulary is *only* legal here. A `state` group declares **no span**: no
rows, no pages, no token span per block; declaring row geometry for it is a
bug, not a convention, and its `block_granularity` is a `TypeError`.
`CacheGroupSpec.__post_init__` holds each kind to its shape (a window only on
a sliding group, rows only on a history group, replay only on a sliding
group). `state` is not a routing label for "some backend owns this table".

None of these say anything about storage. A slot of `block_granularity = 64`
tokens may be backed by only 16 units of physical storage under compression —
the logical world neither knows nor cares.

A fourth quantity lives outside the logical world entirely:

* **`kernel_page_size`** — the token span of one attention-kernel page, a
  property of the *kernel implementation*, not of the scheduler. All kernel
  page geometry is registered in one file
  (`runtime/layers/attention/kernel_page_sizes.py`): fixed-page kernels pin a
  constant (FlashMLA = 64), constrained kernels choose within a supported
  set (trtllm-mla ∈ {32, 64}), and flexible kernels carry a chosen default.
  `config.kernel_page_size` overrides any default; deriving `kernel_page_size`
  from `prefix_granularity` is a category error and a bug.

### Physical world (storage units)

* **`CacheBlock`** (and its aggregation, the **LCM block**) is the unit of
  physical storage. Allocation, refcounting, eviction, and tiering operate on
  physical blocks.
* A `CacheBlock` is attention-agnostic storage: it can be *viewed* by
  KV-cache-based attention (as paged KV entries) and by state-based attention
  (as a state slot). The view is defined by the consumer, not by the block.

`BlockPool` owns the physical placement indexes: the FIFO of empty LCM blocks,
the free child-slot count **per bucket** for each cache group, and per-bucket
ordered sets of partially filled LCM blocks. C++ group ids are dense scheduler
indices, so the scheduler supplies the complete packing vector when it
constructs each pool. The per-group placement records form a vector indexed by
group id, and each `GroupAvailability` stores immutable slots-per-parent
geometry. The coordinator registers each group's shard count in every pool it
owns — Device, Host L2, and the snapshot pool alike — before allocation, so a
block's bucket means the same owner on every tier; an ordinary standalone pool
fixes a single bucket on first use. Registration cannot change the geometry
after it is fixed, including after all blocks are freed. The pool updates its
per-bucket free-slot counts and bucket indexes together on every occupancy
transition. A parent with zero occupants is unbound, so its capacity belongs
to the global empty-parent FIFO rather than any group. An allocated block
never moves, with one exception: a lone request's compaction
(`LoneRequestAdmission::Compact`, `scheduler.md` §1.4) gathers the
request's own blocks of a packed group into fewer of its parents, naming
the free slot each one takes (`AcquireBlockAt`, the one placement that
names its slot), so that the parents they leave empty return to the FIFO.
A parent it keeps never empties between one block leaving it and another
arriving: it would be unbound at once.

Packing is a property of each pool. Device packing satisfies attention-kernel
strides; compact Host storage uses a parent large enough for the largest single
group payload, then fits as many complete children of each group as that parent
holds. When the largest payload is a State checkpoint, or a replayable window
block that Host L2 never stores, the parent rounds up to whole blocks of the
cached history group with the most Host bytes per token if that lowers the Host
bytes per cached token at an assumed State checkpoint density
(`runtime/cache/host_storage.py`), so those KV pages pack without a gap. Host L2 and the request-private snapshot pool use this compact geometry.
The scheduler receives their virtual packing explicitly, including each group's
shard count. Enabling either Host pool requires `host_group_packing` with one
value per group, in `cache_groups` order; Device packing is never a fallback.
When prefix blocks use a different representation, supply the raw
`snapshot_group_packing` separately. An empty vector means both pools
share the same packing. Validate each tier's block IDs against its own
parent count and packing before constructing the pools.
A block reference's owner pool determines its exported block ID;
the same location can encode different IDs on Device and Host. Placement,
eviction's shadow fit and snapshot sizing all use the destination pool's
packing. Cyclic owner counts stay the same across tiers, so transfers still
keep the Device block's owner bucket. Every empty parent returns to the shared
pool; no capacity is reserved for State or history. Peer Host landing admission
charges each block's aligned local bytes to its owning ranks. Replicated
blocks count on every rank. The entire boundary must fit on each rank before
eviction or transfer. Each peer reservation charges both its destinations
and the warm Host entries it depends on. Concurrent reservations share the
charge for the same physical block. Separate destinations for the same key
still count separately. The reader holds these existing entries through I/O
and the Ready interval so eviction cannot open a hole in the fetched prefix.
Cancellation drops warm references immediately. In-flight destinations remain
charged until they retire.

Device pages remain evictable while the reader fetches a Host suffix.
Admission probes both tiers again. A missing full page can invalidate a
later State checkpoint and force the reader to recompute the entire prompt.
If a live landing has such a gap and enough tokens remain for a peer read,
the reader releases the landing and asks the holder once more under a fresh
lease. The usual matcher skips usable Host pages. A second gap, a missed
lookup, an expired hold, a cleared cache or a displaced partial tail takes
the ordinary local path. The repair can read several blocks if one missing
page breaks contiguous Device coverage.

Mirrored ranks must agree on Host packing as well as parent counts. Startup
compares both before allocating pinned memory and refuses incompatible local
payload geometry rather than giving the same block ID different meanings.

A shared L2 pool (`--shared-l2-config`) uses the compact Host geometry too. A
pool page holds one block exactly as a Host block does, and a rank reports the
pool's `host_group_packing` for its Host tier, which is then a proxy: its
blocks hold no bytes and stand for pinned pool pages. Only the parents are
spread over the provider processes' memory, in the order the providers
joined: a page lies in its parent as a Host block does, on the provider that
holds the parent (`shared_l2/geometry.rs` of `ts-control`, from the sizes
`runtime/cache/shared_l2/layout.py` reads off the Host layout); the bytes
move between a rank's Device blocks and pool pages by RDMA and never pass
through the rank's host memory. The pool's capacity follows from the same
geometry: a State checkpoint costs one parent for each State group, and KV
pages share parents by their group's packing.

By default, Host allocations follow PyTorch's existing allocator configuration, including
`PYTORCH_ALLOC_CONF` and its legacy `PYTORCH_CUDA_ALLOC_CONF` name. TokenSpeed
never overrides an explicit registration method or thread count. Without one,
NVIDIA keeps the original serial allocation policy, and ROCm defaults to
parallel registration because it page-locks a large Host L2 faster than serial
`hipHostMalloc`, most of all on hosts behind a virtualizing IOMMU. Every
migration of a registered page suspends the process's GPU queues while the
driver revalidates the registration, so the registered buffers get transparent
huge pages, which compaction does not move, and ROCm keeps `hipHostMalloc`
where they cannot, where kernel NUMA balancing migrates them anyway, and where
`HSA_USERPTR_FOR_PAGED_MEM=0` gives it GTT memory that never moves (see the
server configuration's "Scheduler and memory" section).

With the PyTorch allocator, L2 retains a 4 KiB-aligned tensor view when
the Disk tier requires direct I/O alignment or when NVIDIA CUDA uses the
native allocator with `pinned_use_cuda_host_register:True`. The allocation
and its pinned reservation use the same alignment padding. The retraction
snapshot needs no such padding. Block alignment must divide 4 KiB for
aligned buffers. PyTorch owns the tensors and tracks asynchronous copies.

Both ratio and explicit L2 sizes may lose whole LCM blocks to fit alignment
padding in the original pinned reservation if at least one block remains.
Ratio sizing also caps L2 to each rank's Host memory share. An explicit
size that exceeds the Host memory budget is rejected. Ranks agree on the
resulting block count before allocation.

Device plugins may register a local L2 allocator through
`register_host_l2_allocator(device, factory)`. The factory receives the
launch arguments and returns `None` for built-in allocation or a
`HostL2Allocator` backed by a separate pool. Select the same allocator type
on every rank from launch arguments alone. The NPU startup handshake rejects
mixed selections. If a local pool is absent or unreadable, raise `OSError`
from `available_bytes` so all ranks finish the capacity check. The allocator
reports the payload capacity per rank sharing the external pool, including
any page rounding. Both `--kvstore-ratio` and `--kvstore-size` cap L2 to the
smallest requested or available whole-LCM block count across ranks and log
the reduced size. Once capacities are agreed, an unreadable pool or capacity
for no block on any rank stops startup before further checks or allocation.
All ranks agree on the resulting block count before allocation.
Snapshots and slot-state rows still count against ordinary Host memory.
An external L2 with neither reservation needs no ordinary Host memory budget,
even when the available share falls below the per-rank headroom.

The allocator returns a pinned CPU byte vector of exactly the requested
length, aligned to 4 KiB when required. Its storage owns the registration
through the last view and any peer references. The tensor and its views
must report the registration through `is_pinned()`, keyed to the actual
registered storage. Copies into pageable storage must report `False`, even
when they inherit the tensor subclass.

On NVIDIA, a positive registration chunk size applies to both Host L2 and
the retraction snapshot page pool. Each pool has a separate contiguous,
OS-page-aligned mapping. The pinned budget rounds each payload up to whole
OS pages independently. The separate slot-state arena still uses PyTorch.
For NUMA-bound mappings or when either Host sleep option is enabled, ranks
account for prefault reserves before agreeing on the L2 block count. The
reserves apply to the bound NUMA node (or the whole host without a binding)
and any hard memory cgroup limit. Prefaulted mappings recheck available
memory under the prefault lock at allocation and on wake.

Chunks change registration calls only, never cache geometry or pointers.
Each worker registers chunks sequentially. Workers register concurrently
unless node-local serialization is requested, in which case both pools
use the same registration lock. Tensor storage retains the mapping through
all views. Its owner waits for the allocating worker's CUDA device before
unregistering and unmapping. A failed registration rolls back completed
chunks. If CUDA refuses cleanup, the mapping is retained
to avoid unmapping memory still in use. Only the allocating worker's CUDA
device may use these buffers.

Registration chunks are rounded down to multiples of both the Host LCM block
and the OS page size; the requested limit must fit at least one such unit on every rank. Ranks
collectively reject an insufficient limit before allocating Host storage,
including when pipeline stages have different Host LCM block sizes.
CUDA DMA may not span separate registrations. Keeping each LCM block within
one registration preserves the existing per-field DMA and mapped-host kernel
transfer paths without splitting their cache geometry.

The pool knows which child slots are occupied, never who holds them. Whether a
child is pinned by a request table, published by a prefix-cache entry, or held
by an in-flight transfer is a `CacheBlockRef` ownership fact that lives with
the holders; the pool does not track it, and `CacheBlockRef` does not report
it to the pool. Anything that needs "held only by the cache" asks `PrefixCacheIndex`
(`ParentIsFullyEvictable`), which is a scan and is therefore reserved for
eviction policy and leak checks, not for per-step accounting.

The `CacheBlockRef` count is non-atomic. All handles to one block share
the cache owner's exclusive access requirement, including count reads,
copies and destruction. The control loop and peer worker hand off access
under the same scheduler lock. Shared L2 keeps its pins in the pool owner's
serial request loop. Transfer workers receive page IDs and report completion
to the owner, which releases the references. During teardown the owners
drop their references before the corresponding block pools are destroyed.

Admission first checks the indexed free-slot and empty-parent counts. If the
request fits, it does not enumerate eviction candidates. Under memory pressure,
it enumerates candidates and keeps shadow occupancy only for the parents whose
children it tentatively evicts. This makes the common zero-eviction path scale
with cache groups and request demand rather than total cache capacity.
A shadow's occupancy state grows only with the parents it touches
(`ParentOccupancy`), never with pool capacity. A planner's lookup tables live
for its plan alone, and no plan iterates them, so no decision depends on their
slot or bucket order, whether a table is open-addressed (`FlatHashMap`) or
node-based. Each shadow and each planner allocates its tables from a monotonic
arena it owns (`std::pmr::monotonic_buffer_resource`): nothing is freed during
the plan, everything returns when the planner dies, and nothing is kept between
plans, so every plan starts with fresh tables and occupancy state. No array
proportional to a sparse Host pool's theoretical slot count is initialized for
planning.

Emptying parents is where eviction gets expensive. A demand that needs empty
parents (an uncached replayable window, a State group, or cross-group
reallocation on Host) cannot finish until some parent loses its last occupant,
and a parent of a cached group empties only once the walk reaches its newest
entry: when placement has mixed access epochs inside parents, that is most of
the cache, and `Minimize` hands nearly all of it back. Each non-State cached
group's Device and Host indexes therefore keep, per LCM parent, its entry count
and newest access epoch (`PrefixCacheIndex::ParentEntries`), and both Device
(`DeviceEvictionPlanner::candidatesThroughParentFit`) and single-shot Host placement
(`TierEvictionPlanner::FitWhole`) build the walk's selection through the
demand's first fit via `PlanParentFitEviction`: merging non-State
`EmptiableParents`, a State-only checkpoint-aging traversal (preserving
`StaysAged` and Host boundary sibling expansion) with request reclaims, and
lazy per-group hole cursors only for non-State groups that still need holes,
leaving out non-emptying entries of groups whose holes already suffice. This is
not a second policy: it selects and keeps exactly what the walk would, in the
same order, and falls back to the walk where its prerequisites do not hold
(segment eviction, a reclaim in a cached non-State group, or seeded/Disk-copy
Host plans). `test_parent_fit_eviction.cpp` holds the shortcut and the walk to
the same plans on both Device and Host.

For write-back with only prefix-closed cached groups and up to 32 cached
blocks per page, evicting any Device block at a boundary removes the same
subtree. `selectClosedSegments` ranks each boundary by its earliest block
in LRU order. Request reclaims and lone-request recovery use the block walk.
Only ranked trees pool segment storage and retain it until teardown.
Protected hits block ancestors for one admission. A live pin blocks every
Device ancestor. When the scan finds a pin it can reuse, it skips ancestors
that come next in rank order without recording a visit. It marks all other
Device ancestors as blocked.
`BoundaryTree` can remember one borrowed pin per blocked Device subtree.
It rechecks the reference count on reuse and clears the path on removal.
A peer CLOSE releases the offer under the scheduler lock. The next scan
can evict the subtree once no other owner holds its blocks.

For Host L2 write-back placement on hybrid models under LRU or SLRU eviction
(disabled under GDS), `BoundaryTree` indexes Host State checkpoints by victim
bucket and State SLRU/LRU/aged rank alongside bounded lists for checkpointless
Host leaves and the higher-priority dead and Device-covered classes.
`HostCache::planHostSegments` seeds those priority classes and lazily pulls
only the lowest-ranked remaining checkpoints it needs instead of scanning every
Host State entry, keeping the same victim order as a full scan.
`acquireHostPlacement` lazily suspends pinned Host State boundaries until their
last external holder drops.

Set both parameters to enable proactive eviction or omit both to keep it
disabled. For example,
`--kv-cache-proactive-eviction-watermark 0.95` targets 5% free Device KV
capacity for the expected mix of cache groups. With
`--kv-cache-proactive-eviction-fraction 0.5`, the scheduler
tries to recover half the shortfall after admission. If 1% is free, that
round targets 3%. The existing eviction policy selects victims and any
write-backs join the same plan. Admission can still use the reserve and
evict on demand.

Watermark maintenance plans separately for the shared Device parents and
the independent L1-mapped Host slots. If placement fails, only that pool
backs off for 1, 3, 7, up to 63 maintenance rounds. Clearing Device cache
resets both delays. Once a pool meets its target, the scheduler resets
that pool's failure count and skips victim selection.
Write-through and shared L2 writes pin the sources they can send before
maintenance runs. Under write-back, maintenance runs before the plan drains
eviction stores. A round that performed lone-request recovery skips
maintenance because a relocated page may still be waiting for its copy.

Replicated groups have one ownership bucket: every Host hit needs a Device
destination in that bucket, without looking up or temporarily owning the Host
block to count it. Sharded groups count destinations by their Host sources'
ownership buckets.

The prefix index orders the entries eviction may take by access epoch, then
location (the available-entry order). Each entry owns its registration there,
and in the common order below, and removes it when destroyed; the orders
outlive their registrations, and an entry cancels its ownership notification
before its registrations or its block go. The index remembers which entries
an eviction traversal found pinned, by whatever owner -- an admission's
acquired hit, a `Find()` reference, a transfer: the traversal sets such an
entry's order node aside, and later admission attempts skip it until the last
external block owner releases it. Acquiring a hit does not itself set
anything aside. A one-shot ownership notification then restores the same
node, without allocating, under the entry's current access epoch and
location, either of which may have changed while it was pinned. This keeps
the same LRU victim order without repeatedly scanning active requests'
blocks. Admission cursors read this available-entry index directly, so a
later plan also skips epochs whose entries are all known to be pinned.
Temporary lookups do not update this secondary index. The notification
belongs to block-reference ownership; the pool still tracks placement alone.

Host duplicate reclamation needs a complete Device prefix with no pending
store at or above the candidate. A page is complete on the Device when its tree
node counts every prefix-closed block of it there, so the scan checks a
candidate's ancestor chain once and reuses the answer for other candidates
sharing it; the memo belongs to the scan, and the next scan rechecks.
Before opening the ordered duplicate scan, placement walks from the tree's
roots and prunes whole subtrees covered by a pending store or an incomplete
Device prefix. It stops at the first possible duplicate. When none is reachable,
placement skips the ordered scan. A reachable duplicate still needs the
ordinary ownership and checkpoint-window checks before reclamation.
Closed-group indexes maintain a non-owning Device access order for keys
present in both Device and Host pools. Publishing or evicting either copy
updates membership; a Device access updates the order. Host duplicate selection
traverses this intersection directly to read both copies' current metadata and
ownership, without scanning Device-only keys or doing another Host-key lookup.
This index records membership, not whether a copy is safe to reclaim; each plan
still checks prefix coverage, windows, pending stores and pins. Together with
the available-entry order used for eviction, it supplies the ordered scans;
no additional recency index over all entries is maintained.
Duplicate scans expand only prefix-closed groups and reuse key storage across
boundaries. Victim inspection reads non-owning snapshots, so merely ranking
entries does not create temporary block owners.
The ordered scan skips pinned Host copies and visits held Device copies
first. For each deferred copy it keeps only a borrowed key, the Device access
epoch, and the Host location. If placement needs those copies, it consumes
them in order without traversing the index again. Both passes observe the
same ownership state within one plan.
Host placement reserves snapshot space from each boundary's Host entry
count. Flat tables track selected pages and locations within the plan.
The victim list determines eviction order and the reverse restoration order.
The returned plan owns its victim list and the arena holding the victims'
members until the admission commits; no snapshot, lookup table or planner
arena survives the call. Every later plan observes fresh ownership, access
epochs, and tree links.
The lookup tables retain computed key hashes: walking a cluster or erasing an
entry does not repeatedly hash its full content digest. Key equality and
eviction order remain unchanged.

The per-step page gauge composes two O(1) quantities the same way: empty
parents come from the pool, active parents from the live requests' block
tables, and cache-only residency is the remainder `total - empty - active`.
The tables keep the active count themselves: each slot holding a block owns a
`ParentRef` (`cache/core/active_parents.h`) that counts the block's parent in
the coordinator's `ActiveParents` for as long as the slot holds it, so reading
the gauge walks nothing. The count is a holder fact kept by the holders; the
pool never sees it. Debug builds check it against a walk of the tables.

## Who is allowed to see what

### C++ scheduler: schedules in logical units

The scheduler makes its decisions — admission, prefix matching, chunk
alignment, capacity — in **exactly two token-based quantities**:
`prefix_granularity` and the per-group `block_granularity`
(`CacheGroupSpec.block_granularity`, wrapped by the coordinator's
`GroupGeometry`; both declaration shapes fold to it at the bridge — see
below). Physical geometry (LCM packing, storage counts, bytes) is confined
to the scheduler's cache/allocator layer; scheduling, FSM, and
config-consuming code must not reason about it.

**The identifier `page_size` must not appear anywhere in
`tokenspeed-scheduler`.** The scheduler has no kernel pages and no row
geometry — its only slot-span word is `block_granularity`. A `page_size`
showing up there means a paged-KV concept is leaking across the boundary;
name it `block_granularity` (generic span), `prefix_granularity` (identity
span), or keep it on the Python side where the page actually exists.

**Nor does the word "paged" belong in cache-group type names, on either
side of the bridge.** A cache group is not necessarily paged: a snapshot
state group has no rows and no pages (see the two declaration shapes
above), so a `Paged`-prefixed group type is a claim its own contents
contradict. Three types carry one group across the boundary, and none of
them says "paged":

```
Python  CacheGroupSpec     kind + declaration shape (rows | no span)
  ↓     pool_to_cache_groups                      the single folding point
C++     CacheGroupConfig   boundary config, nanobind-exposed (SchedulerConfig.cache_groups)
  ↓     MakeSpecsFromConfig
C++     CacheGroupSpec     scheduling form (block_granularity + kind)
```

The first and third share a name and differ in fields, so always qualify
which side you mean; `CacheGroupConfig` in between is the only one visible
from both.

Declaration-shape vocabulary stops at the bridge; only the kind and the
generic span cross it. Neither `rows_per_page` nor `entry_stride_tokens`
enters `tokenspeed-scheduler` at all: they are the Python-side *declaration
shape* of a history `CacheGroupSpec`, and the bridge
(`scheduler_utils.pool_to_cache_groups`) folds them to
`CacheGroupSpec.block_granularity = rows_per_page × entry_stride_tokens`
before constructing the C++ `CacheGroupConfig`, whose only span field is
`block_granularity`. The scheduler has no "row" or "stride" word — only
"how many tokens one block-table slot covers". A `state` group crosses the
bridge with `block_granularity = 0`: its blocks cover no tokens, and
carrying a fictional span for it would be a claim its contents contradict,
the same way a `Paged` type name would.

A history group's `block_granularity` is **required and explicit**: a
positive divisor of `prefix_granularity`, rejected by
`SchedulerConfig::Validate()` before construction and asserted again at
coordinator construction. There is no zero-means-default fallback — every
paged group states its span, and `0` is the `state` kind's declaration that
it has none.

One flag crosses the bridge beside the kind and the token quantities:
`replayable`, set only on a `sliding_window` group that is **regenerated by
bounded replay**
instead of being prefix-cached (DeepSeek V4.1's SWA rows and compressor
tails). Before a prefix hit the model re-feeds the group's whole
`sliding_window_tokens`: retention keeps exactly what the queries after the
boundary read, and every retained page must be regenerated, so the window
the scheduler re-feeds is the retention window itself rather than a second
declared number. False means an ordinary cached window; the flag changes
nothing else about the group's geometry.

A cached sliding group can declare nonnegative `sink_tokens`. Prefix reuse
requires both the leading sink blocks and the trailing window; overlapping
ranges count once. Sink retention is incompatible with bounded replay, which
cannot regenerate the leading rows. A sink group's retention window must
cover at least one prefix page, so a partial-page publication and its copy-in
remain one contiguous tail. PD allocates and transfers the unmatched sink
blocks beside the retained suffix, preserving any already-matched sink pages.

Publishing and acquiring a boundary refresh its sink blocks with the window.
Within an access epoch, eviction keeps the sink after the window and the
window's later blocks after its middle blocks. Other prefix chains still
compete by LRU. Host L2 uses the same retained ranges and suffix rule: a
missing Device sink lowers the common split to its prefix page, and the Host
must supply every required group's data from that split. Host duplicate
reclamation also requires Device coverage of sink blocks.

#### Block tables and exported page IDs

The block tables the scheduler emits are logically *indexed*: row *i* of a
request's table covers tokens
`[i * block_granularity, (i + 1) * block_granularity)`. The
entry *values*, however, are **`CacheBlock` ids** — handles to the physical
storage the cache layer allocated. The scheduler owns allocation, so its output names that storage directly.
Consumers outside the cache layer treat the ids as opaque.
Export preserves every logical slot, including holes in a released prefix.
For a sliding group with `H = ceil(sink_tokens / block_granularity)`,
retention releases `[H, F)` instead of `[0, F)`, where `F` is the table's
reclaim frontier. The allocator owns this interpretation: sink slots keep
their ordinary `CacheBlockRef` ownership, participate in active-parent
accounting and compaction, and survive retraction snapshots. Export skips
only null slots in that interval. A sink group exports its full absolute row
so the head and trailing window both reach the runtime; zero-sink groups
keep the compact trailing-row export.
On PD decode admission, a partial leading history block is a landing slot
for the prefill peer. Installing its private writable block also rewinds
the released-prefix frontier to include that slot: the outgoing destination
table must carry the real block ID, even at logical slot zero.

A table resolves a block's id once, when the block enters a slot, and keeps
it beside the reference (`BlockTable::PageIds`): a forward batch exports
every scheduled row each round, and resolving every block of a long context
again each round was most of a control-thread round. The id cannot go stale on
its own: a parent's group binding, and with it the packing the id follows,
holds while any reference keeps the parent occupied, and the block's own pool
resolves it, so Host and Device packing may differ. Every write to a table
goes through `GroupAllocator`, which keeps the ids in step. The one write
from outside, a prefix index replacing a published block with the key's
canonical block, goes through the allocator's publish window, which resolves
its slots again when it closes. Debug builds (no `NDEBUG`) check each
exported row against a fresh resolution.

Operations borrow their scheduled request's tables only until their batch is
built. A request selected for that build cannot be retracted or scheduled
again in it. Batch construction copies one owned window per row. A group's
window width is the largest `pages - released` of its rows; each row starts
at `max(pages - window_width, 0)`. Its `(released, pages)` span and absolute
column count preserve logical indexing without writing long zero prefixes.
No borrowed table escapes into an execution plan. When the windows for all
groups requiring absolute rows already cover their full widths, the runtime
uploads those rows directly. Otherwise it reconstructs the missing zero holes
and `-1` padding. The upload policy determines whether expansion runs on the
host or the device. A host mirror is kept only when requested.
The legacy absolute-table accessors materialize a stable, thread-safe cached
buffer on demand. Copies share the immutable snapshot,
and NumPy views keep their owning batch alive. Pinned staging remains
runtime-owned; the scheduler neither allocates nor borrows a Torch buffer.

`CacheBatchMetadata` checks the exported groups, dtype and shape on every
forward. `TOKENSPEED_VALIDATE_PAGE_IDS=1` additionally scans the IDs against
each group's **virtual** block count; this diagnostic scan is off by default.
The physical page count bounds local arena storage only; applying it to the
scheduler table would reject valid remote-owner IDs before the runtime can
translate them.

#### Recurrent state: two slots, natural checkpoints

A `state` group's block table has **two slots per request** with fixed roles,
not a position-indexed row:

```
slot 0  input checkpoint   a claimed prefix hit (shared, immutable) |
                           a published checkpoint rotated out of slot 1 |
                           null: start from zero (no history) or read slot 1
slot 1  live               the block this request's forwards write
```

A forward reads slot 0 when it holds a block and slot 1 otherwise (or the zero
state when the request has no history), and always writes slot 1; the rule is
the same for prefill, decode, and verify, so the runtime needs no "first chunk"
or "first decode" signal
(`layers/attention/backends/state/checkpoint.py`, `compute_state_block_indices`;
the decode prep tape and `verify_state_blocks` spell the same `where`). A
cold-start prompt leaves slot 0 null and acquires only slot 1; non-publishing
intermediate prefill chunks release slot 0 and evolve slot 1 in place
(`kRelease`). When a chunk end (junction or checkpoint boundary) or a fused
prompt end publishes its state (prefix caching on), the scheduler **rotates**
(`kRotate`): slot 0 leaves the table (the prefix index keeps it alive if it was
published), slot 1 moves to slot 0, and a fresh block becomes slot 1; if the
pool has no spare State block, the rotation degrades to `kRelease` and skips
State publication at that boundary so a pool sized at one State block per live
request never wedges. From the second decode step on -- from the first, with
nothing to publish or after a tight-pool fallback -- slot 0 is null and decode
evolves slot 1 in place. A null slot 0 also means "read slot 1" for the rows
the runtime fabricates (capture dummies) and for the decode role's landing row.
Slot 1 owns the accepted state. A retained GDN verify can defer materializing
it until stop, retraction, or prefill reentry. With `flashinfer_paged` the
unpublished, exclusive SSM field temporarily holds the FP16 base and the
execution slot holds the accepted updates and convolution history. Only the
owner may interpret these bits. A move copies the base without rounding.
Before exposing a checkpoint to another reader, fold the accepted entries,
restore BF16 and write back convolution taps. A shared slot 0 stays immutable.

A slot's state block is a whole snapshot, so the token count that keys it
must be exactly the tokens it consumed. The device therefore ends a request
where the control plane does: the sampling epilogue cuts every round's
accepted width at the request's first stop token and its token limit
(`RuntimeStates.apply_stop_conditions`, the stop set the finish check reads),
before the commit, the frontier or the drafter reads it, and marks the slot
stopped. A decode the overlap schedule already dispatched behind that round
runs the request as a padding row—both slots `-1`
(`RuntimeStates.masked_state_tables`): it reads the zero state, writes
nothing, and keeps no token. (Pipeline parallelism serves only the prefill
role, which neither decodes nor overlaps, so its stages, which do not sample,
never run a forward behind a stopped request.) The finish checkpoint is thus the state before
the stop token under every schedule ([Scheduler
§1.2](scheduler.md#12-state-groups-two-slots-natural-checkpoints)). A finish
behind a rotating first decode that ran as a padding row publishes at the
prompt end from slot 0: slot 1 is the fresh block the padding row never wrote
(`CompletedPages::state_slot`). Publication may have deduplicated the
prompt-end state onto another request's canonical checkpoint before the
rotation; slot 0 then pins that equivalent checkpoint through the finish.

KDA keeps its FP32 decode records and their accepted count, one for all its
layers, in the request's execution slot, outside the LCM arena, beside a ring
of each layer's last raw pre-convolution inputs (below). The live State block
holds only the dense base and the convolution state, exactly as without
retained history, once the slot is materialized into it; the scheduler and the
cache see nothing else. Prefill writes complete
checkpoints. The decode commit of the forward that ends a request (the
sampling epilogue has set `RuntimeStates.stopped` for its slot) folds the
slot's accepted records into the live block, writes the ring's last three
accepted inputs as its convolution state and clears the count and ring
state. The block
a finish publishes is thus a self-contained dense checkpoint before the host
learns that the request ended. BF16 dense storage rounds at this boundary.
A finish the device's stop criteria do not explain -- a grammar that ends
while the request ignores EOS, a client abort -- leaves the records
unfolded. With a group deferring its decode state
(`Scheduler::DefersDecodeState`), the control plane publishes on the device's
word alone: every forward reports per row whether the device ended the
request (`request_ends`, written by the sampling epilogue's stop conditions).
A request the device did not end gets `forward::Abort` rather than
`forward::Finish`, so it publishes nothing, as for a numerically corrupted
forward, and the slot's next admission clears the count
(`reset_request_workspace`). KDA's commit reads the stop flags, folds ending
requests in the same launch, and ignores rows no KDA layer carries (graph
padding or masked overlap rows).

A retraction publishes and images the victim's computed frontier. The
backend declares its State groups as deferring their decode state
(`deferred_decode_state_groups`, set on the scheduler's `CacheGroupConfig`),
and the scheduler lists a decoded victim's live block in each of them, the
one its decode steps write in place, in the plan's `state_folds`, by execution
slot. Before the plan's stores, copies, zeroing and forward, the data plane
folds all listed slots' records into their blocks and writes any seeded ring's
last three inputs as its convolution state across all layers in one
asynchronous launch, then clears their counts and ring states once
(`DeviceHandle.execute`, `fold_deferred_state`). The list does not depend on
the image: a retraction whose image the split refuses after the publication
aborts the victim, but its publication stands, and the fold completes it before
any reader. A
block the publication swapped for another request's equal entry is not
listed; that entry already holds the complete state. The FP32 records stay in
the GPU workspace. Restore copies the complete dense and convolution states
and starts the restored slot with an accepted count of zero and an unseeded
ring, so its first verify reads the restored block. A remote peer
does not observe stream order: with peers, a plan whose retractions publish
such an endpoint (or whose lone-request compaction relocates Device pages via
`pages_to_copy`) carries a `state_commit_fence`; the data plane acknowledges
it on the execution stream behind the folds and device copies, and
the scheduler refuses peer pins of those blocks until the ACK (RFC 0004,
"Pin").

State groups may additionally restrict reusable checkpoints with
`checkpoint_granularity`: intermediate prefill forwards end on its multiples,
and only prefill-produced states at these positions are published or matched.
The existing admission publishes retained checkpoints in stream order. A first
decode admission can deliver the preceding prefill's checkpoint; decode-produced
live states remain private, including at finish and retraction. Retraction
still preserves the private state for the same request's restore. A forward may
span several segments; the existing in-forward checkpoint mechanism saves the
last segment entrance independently of the live endpoint.
This is a numerical continuation constraint, not a block's token span. The
grain is also part of the persistent cache identity and the P/D semantic
contract, so a scan-final state cannot be loaded as an aligned entrance H.
Unrestricted persistent namespaces remain unchanged. Live State
blocks retain the same two-slot ownership; an interior checkpoint uses the
existing separately allocated output block. Checkpoint keys always name the
actual computed frontier; an unfinished tail is never relabeled as an earlier
aligned H. Unrestricted State groups preserve the natural-checkpoint policy
below.

A **natural checkpoint** is a state block that exists because a forward ended
there -- the prompt end (the block rotated out of slot 1 as the first decode
runs), the finish (slot 1 in place), the chunk the junction cut ended, or the
retraction image -- published under the hash of that token count, page
boundary or not. The one interior checkpoint is opt-in
(`--enable-state-checkpoint-in-forward`): the forward that spans a long
prompt's last page boundary before its replay tail also stores the state at
that boundary into a third block of its rows (`STATE_CHECKPOINT_SLOT`,
`InForwardStateCheckpoints`) -- the GDN scan emits it from inside the kernel,
KDA scans the row's tokens before it a second time, the conv and PLE windows
are the inputs before it -- which is then published
like a natural checkpoint
([Scheduler §1.2](scheduler.md#12-state-groups-two-slots-natural-checkpoints)).
Publication also registers every non-replayable sliding window at that
checkpoint's boundary before the request reclaims expired table blocks. The
forward's final window may start later and cannot replace this earlier window,
even when the forward ends on a full page.
Conversely, `--enable-state-checkpoint-in-forward` also skips the natural
checkpoints that a next turn re-rendering the end of the previous prompt
cannot resume at, with their KV tails: a prompt end inside the page whose start
holds the pre-tail checkpoint, a fused finish past the prompt end, and on a
prefill server the end of a prompt too short for a pre-tail checkpoint when it
lies inside a page (same section).
No scan is split into body and tail, and no state group declares a token
span: a hit resumes
at the published token count `T` exactly, with its state in slot 0 and the KV
tail of the same instant in the history groups
([Scheduler §1.2](scheduler.md#12-state-groups-two-slots-natural-checkpoints)
for the rotation, publication, and eviction mechanics; the state block and
its KV tail are evicted together, so a stale state is never matched). Resuming a chunked recurrent kernel at a `T` that is not a multiple
of its kernel chunk regroups a floating-point reduction; `numerics.md`
("Prefix hits resume at any token") states the tolerance and the oracle.

`ServerArgs.checkpoint_config` derives production, publication and retention
rules from the explicit checkpoint flag, engine role and eviction policy.
Cache validation and staged argument resolution use the same rules without
requiring full server initialization. Decode treats in-forward production as
a no-op; GDS retains the publication filters but does not use LRU demotion hints.

Capacity prefill graphs (`backends/state/prefill_capacity.py`) keep this
contract at a captured request capacity. An indexed GDN scan skips unused
request slots with zero tokens. Scans that require positive lengths process
one padding row per unused slot. Negative state-write indices suppress
cache stores for padding, and a device-side bound zeroes padded output rows.
Live tokens keep the packing of the unpadded forward, so each capture
matches eager bit for bit. On a server that writes in-forward State checkpoints
(`ServerArgs.writes_state_checkpoints_in_forward`, which `GdnAttnBackend`
takes at construction), the GDN layers of a forward that writes one stay
captured too. Their capacity metadata keeps one fixed checkpoint slot per
request slot, and the captured scan stores a state at every multiple of the
bound pool's prefix granularity, which divides every checkpoint offset, into
a scratch buffer in the scan's state dtype that all captured shapes share
(`CapacityCheckpointLayout`).
Before each use the refresh rewrites in place each sequence's state count and
each live checkpoint's scratch row, token index and block; an unused slot
keeps an in-range token index and block `-1`, which the masked writers of the
conv window and the recurrent state skip. The checkpoint block thus receives
the state the scan computes at its boundary, as in an eager forward. A
capacity layout without these slots keeps such a forward on its live metadata
(`prepare_prefill_metadata` returns False), so the layer runs at its eager
break of the ordinary prefill graph. Qwen4-Exp's PLE layer writes its own
checkpoint windows at its eager break, over live metadata.

Checkpoint positions and scan indices are planned on the host. Each metadata
preparation packs its related tensors into one pinned upload without
synchronizing the model stream. Checkpoint writers reuse the uploaded row
and offset views. These mirrors stay live-sized; only the token and block
slots consumed by captured
state writers keep the fixed capacity shape. Retained device views belong to
the existing `attention_state` region and follow its `weights` release/resume
lifecycle. Each upload has fresh host staging storage so overlapping forwards
cannot overwrite metadata whose transfer is still in flight.

For PD landing into a partial history block, follow the preceding
[block-table export contract](#block-tables-and-exported-page-ids) in this document.

PD moves exactly one block per state group: `latest_snapshot` is slot 1 of
the prefill's final state, landing in the decode's slot 1 (its slot 0 stays
null, so the first decode reads the landed state). When the decode role's
own prefix cache holds the state for the prompt end -- a state hit counts
only at the prompt end exactly, since the prefill's final state supersedes
any shorter one -- `Forward.Batch.state_prefix_cached` is set for that row
and both sides omit the group from the manifest (`ts-pd`'s `layout::manifest`).
The decode admission copies this immutable input checkpoint into its private
live block before consuming the bootstrap result, since that result can finish
the request without another forward. KDA convolution history may use either
channel-major or channels-last storage; the PD schema partitions the channel
axis in each layout, preserving its separate Q/K/V channel segments.

KDA uses retained history for ordinary decode and speculative verification.
Each KDA State page holds the convolution window and a dense recurrent base,
and nothing else. Each executing request has a stable execution slot outside
the LCM arena (`ForwardBatch.execution_slots`; see
[Scheduler: execution slots](scheduler.md#execution-slots)). For each KDA
layer, the slot holds FP32 corrections (U), normalized keys (K) and per-token
decays; one INT32 count shared across layers tracks updates accepted since the
dense base. Batch reordering changes the mapping from batch rows to execution
slots, while decode commit still reads `RuntimeStates.stopped` by request row.

Each execution slot also keeps a per-layer pre-convolution ring of `R = T + 3`
raw QKV rows (`T = draft_token_num`) in `conv_state.dtype`, paired with a shared
INT32 ring state (`0` when unseeded, else `head + 1`) alongside the accepted
count in `[slots, 2]` `retained_slot_state`. Verify reads the 3 rows before `head`
and writes candidate `t` to `(head + t) mod R` without overlap; no ongoing
decode round writes a block's `conv_state`.

Verify replays accepted updates and appends candidates after that prefix. Commit
runs as a single launch per round: for continuing requests it only updates
`(count, qkv_ring_state)` without touching cache blocks; for requests ending in the
forward it folds accepted records, writes the ring's last 3 accepted rows into
the live block, and clears both fields. Eager execution and CUDA graphs share
the refreshed page bank and execution-slot routing (`bind_execution_slots`),
with null slot `0` and padding slot `max_bs + 1` kept at `(0, 0)`.

Each layer has room for `--linear-attn-history-capacity` records per slot, 16 by
default; it must be at least the effective verify width, so a window wider
than 16 requires setting it. A verify reads at most the capacity minus its
width in accepted records. A smaller capacity shrinks the execution-slot
workspace but folds more often. Only execution slots hold them: a decode
role's extra resident slots wait for KV or for a decode permit without one
and keep no records. When a whole
candidate window will no longer fit, the accepted updates are folded into the
dense base before the slot is reused, even for a request whose own window is
shorter. A change of live page likewise starts from a copy of the dense base.
Both run before the verify forward, in one launch for every layer, once the
metadata refresh has resolved the round's pages
(`KdaAttnBackend._prepare_retained_history`), and the launch reads
`(H, qkv_ring_state)` without modifying `retained_slot_state`. With verify window T and capacity C, every layer acts alike: when H
fits (`0 <= H <= C - T`), `eff = H` and a distinct live block gets a copy of
the source dense base; when H overflows (`C - T < H <= C`), every layer folds
records `[0, H)` into its live block and uses `eff = 0`; an invalid H (`< 0` or
`> C`) writes the source dense base with no record applied (`eff = 0`). Both the
overflow fold and the page move write the recurrent state only: the ring
belongs to the execution slot, so it keeps its window across them. The same
launch seeds an unseeded ring's rows 0..2 from the input block's three
convolution taps (the first verify after a seed writes from row 3) and
snapshots each row's `eff` and ring head. Verify reads only the snapshotted
ring head and live blocks (deriving `eff` from H), and writes neither a block
nor a count; the commit reads both snapshotted fields and derives the new count
from `eff`. The base uses `--mamba-ssm-dtype` (FP32 or BF16). Replay
accumulates in FP32 and rounds when it writes the dense base.

The ring window is materialized into a block's `conv_state` only at three
boundaries (all clearing `(count, qkv_ring_state)` to `(0, 0)` afterward):

- **Request end**: commit folds records and writes the last 3 accepted ring rows into the live block.
- **Retraction**: `fold_deferred_state` folds records and writes seeded ring rows across all layers before imaging; restore starts unseeded.
- **Prefill continuation**: each layer's gather writes seeded ring rows over copied taps before prefill convolution, and a single reset clears `(count, qkv_ring_state)` after the last KDA layer.

Overflow folds, page moves, and `weights` memory-saver release/resume do not
materialize or clear the ring (the ring and `retained_slot_state` live in the restorable
region). Published or imaged blocks are self-contained dense checkpoints.

Execution-slot lifecycle follows [Scheduler: execution slots](scheduler.md#execution-slots):
the executor clears fresh slots' counts and ring states before forward
(`reset_execution_workspace`), retraction folds and clears each victim's
execution slot ahead of fresh resets (`fold_deferred_state`; every listed fold
carries a valid slot), and an in-forward finish folds and clears in commit.
Records and rings never enter a retraction image and are untouched by PD
landings, request-row rebinds, or restores.

Cache recipes size per-slot records, pre-convolution rings (`T + 3` rows of
`3 * heads * head_dim` elements, independent of the history capacity), and
`retained_slot_state` to `RequestSlotLayout(max_bs).capacity` rows via
`kda_execution_slot_bytes`, independent of `max_resident_requests`. Routing and
`prepared_round_state` are budgeted by verify batch size; prefill-only engines
allocate no decode records. Every decode round runs the retained verify and
commit, ordinary decode with a window of one, so a decode role allocates this
workspace when its pool binds (the recipe's `uses_paged_state_verify`), in the
restorable attention-state region, and no commit or startup warmup depends on
an earlier forward having allocated it. GLM-5.3-Flash's planned workspace also
holds its request-local KPool tails, which the cache pool allocates itself
(`pool_workspace_bytes`). On Kimi-K3 TP8 (`T = 4`, `C = 16`, 69 layers,
4,608 BF16 channels): 4.245 MiB ring + 19.41 MiB FP32 records + 8 B state =
23.65 MiB/slot. Adding LCM pages grows dense checkpoint capacity without
growing the record budget.

### Python runtime: maps logical to physical, perceives as little as possible

The Python side owns the translation from the scheduler's cache-block tables
to the kernel page tables that attention kernels consume (the
`block_granularity → kernel_page_size` subdivision). This mapping should
happen at **one designated point**; beyond that point, kernels see physical
page tables and nothing upstream sees them at all.

Outside the mapping point, Python code should perceive `prefix_granularity`
and `page_size` as little as possible. If a Python component needs either
value, that is a design smell to justify, not a default to reach for.

Provenance discipline: each quantity is sourced from its own domain and never
laundered through another's name. The contract's `prefix_granularity` comes
from the memory plan, not read back out of pool state, and the plan takes it
from the model's cache recipe (`CacheRecipe.prefix_granularity`, abstract on
the base): no launch option sets it. The arena carries
**two** scalars with distinct roles: `CacheArena.prefix_granularity` is the
identity grain, used for contract publication and plan-consistency checks.
Other runtime arithmetic must not reach for it.
`CacheArena.kv_page_size` is the KV arena
page span that paged-KV geometry math (row views, slot↔page arithmetic,
scale-tile branching) reads. Both derive from the one plan, which is the
single point of the prefix-page ↔ KV-page convention.
Neither is a statement about per-group CacheBlock geometry: group spans live
in the specs as `block_granularity`, and blocks narrower than P (V4.1's SWA
window) or spanning no tokens at all (recurrent state) are the norm, not the
exception. A backend's
`kernel_page_size` comes from the kernel registry or an explicit config
override, never from `prefix_granularity` as a fallback. The dependency runs
the other way only: a recipe sizes P to hold whole pages of the kernels that
read its blocks. The ordinary recipe makes one block span P, so its P is the
lcm of 64, a fixed-page leaf's page (the registry pins it on the side's
config before planning), the MSA sparse page, and the MXFP8 scale tile; the
other recipes state a constant that is a multiple of their group spans.

Layerwise L2 load fences guard the first access to every field owned by a
layer, not just the conventional paged-KV buffers. Model-owned side caches
(for example QSA raw/compressed keys and positions, or PLE state) must wait on
the pool's layerwise load tracker before their first read or write. A wait in a
later attention-buffer accessor is too late: the side-cache kernels would
already be racing the asynchronous H2D restore. Place the fence immediately
before the first cache-field access so independent projections can still
overlap the load.

A write needs the fence as much as a read: a Host tail hit
loads its partially filled last block whole, and the forward appends its new
tokens to the rest of that block, so a row written before the copy lands is
overwritten by it. A pool's setters must therefore wait as its getters do. A
draft view has its own tracker, and its layers land after all of the target's
on either copy path, so no per-layer wait of the target forward covers a draft
layer: the context rows a draft writes before its forward must wait themselves.

A captured prefill graph segment cannot hold a fence: the latent rows an
attention prologue writes there (into a page a tail hit loads) and the State
checkpoint an inline KDA layer reads there would race the load. The fence call
made during the capture instead notes its layer on the capture, and every
replay waits, before each segment, for the highest layer that segment noted
(the layers of a load land in order). The Host cache executor, which registers
the load trackers the fences call, is therefore built before the graphs are
captured. An access that no fence covers notes nothing: in a segment it would
race the load, and in an eager break it would no longer run after the whole
load. So a replay relies on the noted waits only on a pool whose class declares
`layer_accesses_wait_for_load` (a subclass does not inherit it), set after
auditing its accessors and the code that reaches them in a replay (the Kimi-K3
and DeepSeek V4.1 pools). A replay on any other pool, or of a graph captured
against another tracker than the pool's current one, or none, waits for the
pool's whole Host load (its tracker's last layer) before the first segment
instead, and skips the noted waits. A replay that relies on the noted waits
has, like an eager forward, waited only for the layers it touched, not for a
draft view's, which the whole-load wait covers on the Triton copy path (one
kernel copies both): what touches a draft layer after the forward waits on the
draft's tracker, as the context writes do.

A batched post-verification commit is the one side-cache writer that issues no
fence of its own. It moves every bound layer's fields in a single launch, so it
cannot fence per layer, and it relies on two invariants instead: it runs after
the whole model forward, by which point every bound layer has already fenced
this step in its own forward, and under pipeline parallelism only the layers
this rank forwards are bound to it. Moving such a commit earlier than the end of
the forward, or binding layers the rank does not forward, breaks the fence
guarantee without any call site visibly dropping a wait.

The Host-transfer workspace resolves transport capability for its buffer
binding before publishing consumer waits. NVIDIA mapped-Host transfers can
use a single full-geometry H2D launch with per-layer ready flags; other paths
publish per-layer events. Device-resident geometry is metadata, not evidence
that a particular completion protocol is supported. Automatic DMA fallback
is limited to unavailable Host-pointer mapping, scoped to that workspace and
buffer binding; validation, allocation, and kernel-launch failures propagate.
Transfer callers explicitly select the backend, staging synchronization,
grid cap, and optional layer flags. For an unflagged layer with no matching
blocks, the transfer boundary validates the loaded block count and returns
before mapping Host pointers or touching the accelerator runtime. Flagged
loads still publish readiness for empty consumers.

With kernel IO and snapshots enabled, startup warms each Host tier's unflagged
H2D restore variant while preserving Device bytes. Layerwise L2 loads do not
warm this variant.

Mapped Host field copies use word accesses when both byte addresses and the
payload size are 16-byte aligned. Other fields retain byte accesses, including
packed children whose offsets lose that alignment. Masked copies preserve
field padding, and per-layer readiness is published only after either copy
has completed. The same geometry and completion protocol serve both cases.

Every L2 copy is ordered after the prerequisite stream the caller names per
submission: the stream whose completed work the copy must observe. Writeback
runs on the executor's write stream, ordered after the model executor's
execution stream, where the forwards wrote the source pages. (Page zeroing
likewise orders itself behind that stream inside `zero_cache_pages`; there is
no caller-side fence to remember. A plan with no block copy, cache operation
or remote prefill zeroes on the execution stream itself, behind whatever is
still pending on the default stream.)
Each op says how the scheduler guards its Device sources
(`source_pinned`, see `scheduler.md` §2). A pinned op's sources stay cached
and unevictable until the ACK, so its copy overlaps page zeroing and ordinary
forwards without fencing them (cooperative all-SM forwards fence pending
kernel-IO writes before launch below). An unpinned op's sources (a retraction image's
pages, or what an admission or a restore evicted under the write-back policy)
may be re-granted in the same plan, so it is launched first and the fence
stream the caller names --
the default stream, where the plan's page zeroing runs -- waits on its
completion event before the zeroing is enqueued — the zeroing, load-backs,
forwards and RDMA triggers behind it inherit the fence (the forward by
waiting on the default stream in its prologue, a wait it skips when nothing
is pending there, except on Ascend; that wait is one-way, the
zeroing's and the writeback's own waits are what order the default and write
streams behind the forwards). A load-back's prerequisite stream is the
default stream, where its start event is recorded rather than on whatever
stream is current. Load-back destinations are never zeroed, and an abort
frees its request's blocks while that request's forward may still be in
flight, so the device handle orders the default stream behind the
execution stream before every plan's loads and restores: the zeroing and
the block copies, which wait there too, are absent from many plans. Every
stream the Host cache executor orders against is an argument, never ambient
thread state. Before a forward that can launch cooperative all-SM kernels,
`DeviceHandle` fences any unretired kernel-IO write, load, or
restore events onto the default stream via
`HostCacheExecutor.fence_pending_transfers` to preserve grid residency.
With MegaMoE or Gluon Petit that is every forward, idle DP forwards
included. With decode monokernels it is every decode and idle forward, and
a forward with prompt rows only when the draft takes monokernels, since the
drafter can run decode steps there; transfers an unfenced forward leaves
pending wait for the next fence.
Under kernel IO this serializes that round's
pending pinned writes and full L2 load ahead of the forward, forfeiting
layerwise load overlap; pure DMA transfers (`--kvstore-io-backend direct` or
automatic DMA fallback) use copy engines rather than SMs and stay unfenced
(except snapshot restores carrying slot-state imports), as do Shared L2 RDMA
reads.
Each submission kind uses its own staging lane (`cache/transfer/lanes.py`:
the stream-ordered and pinned write-backs, the snapshot store, and the
restore's two tiers): a lane uploads block metadata asynchronously and
records an event after both metadata copies to protect its pinned CPU
staging tables — before refilling them, the next submission on that lane
waits only if that event is incomplete. This does not wait for the payload
transfer or publish an ACK. Device metadata reuse stays ordered after the
previous payload by stream FIFO. Even a partially submitted metadata upload
records its retirement event before propagating a staging failure.

Ready flags are valid only for a full-geometry H2D transfer. Consumers first
wait for the current generation's flag initialization event, then its layer
flag. Workspace reuse also waits for the previous transfer's completion;
layer readiness alone does not retire metadata still read by the transfer.
On submission failure, retirement fences protect reuse without publishing a
successful load ACK. If neither event publication nor stream synchronization
can establish retirement, the executor must reject further loads.

Only an op's copy completion event acknowledges it, so every op on the
wire carries at least one transfer, and no (group, source, destination)
repeats within one plan: a store skips keys already in flight, a load targets
freshly acquired pages. The scheduler asserts both when batching a plan's ops
and the runtime refuses an op with nothing to copy; neither side dedups or
invents an acknowledgment, because an op that never completes a copy would
hold its tickets forever.
A load-back's source is a published Host entry. L3 may return partial or
missing objects before admission; publication requires complete rows and proven
native retirement. The existing group matcher chooses the reusable boundary.

### Lossless Host KV compression

`HostCachePlan` derives raw packing and field offsets from the merged target
and draft layout. The executor selects a `PrefixTransfer` once at startup.
The executor takes an explicit compression configuration or `None` for raw
prefixes. Both formats share the same streams, consumer tracking and ACK
queue. Ordinary fields in a mixed batch use the same transfer backend policy
as raw prefixes. The codec itself requires mapped Host access.

`HuffmanPrefix` exposes two views of the same Host allocation. The scheduler
binds each LCM parent to one group at a time, including a Host-only group
for overflow slots. This group has no prefix keys and no Device counterpart.
Allocation and eviction use the same calculation of required parents, with
live or simulated holes respectively. Removing one KV block can free its
primary parent and up to one parent per retained spill. The eviction planner
uses this upper bound to decide when to recheck capacity.
Placement updates the indexes for the primary blocks before placing the
reserved slots in the same pool. Only the transfer layer interprets codec
headers. The allocator sees slot references and the subset retained by each
block.
Flat overflow rows that straddle a parent boundary are left unused.
The selected full-history group uses denser slots. Other groups and
retraction snapshots keep raw packing. The [scheduler](scheduler.md)
owns the spill slots through the references to each KV block.
The executor reports actual spills after the write fence and before the
first ACK in that batch. The rank keeps cache acknowledgments on the Python
completion queue so the report runs before the scheduler receives the ACK.
The forward stall check uses its own signal lane when async completion is enabled.
A failed submission drains without acknowledging
a partial copy.

`HuffmanPool` orders K/V pairs by consumer. Reads use bounded scratch in the
memory saver's `cache_transfer` region. Only online calibration and staged
writes require separate write scratch in that region. Each load copies ordinary
fields first, using the transfer lane for its tracker index. This keeps
in-flight block IDs separate while the codec reuses scratch in stream order.
The load publishes each consumer after its last scatter, including consumers
without KV fields. Image restores use separate lanes and wait for both tiers
without publishing layer events.

The pool loads a saved codebook or samples the first configured number of
pages, excluding warmup. A worker waits for the histogram copy and builds
the table while writes continue in raw format. A later write uploads the
table on the writer stream before encoding. Its fence orders subsequent
reads. Raw pages remain readable without a table.

See [configuration and calibration](../configuration/cache-tiers.md#lossless-host-kv-compression)
for setup. The
[kernel README](https://github.com/lightseekorg/tokenspeed/blob/main/tokenspeed-kernel/python/tokenspeed_kernel/ops/kvcache/README.md#huffman-coding-for-byte-pages)
describes the page format.

### Retraction image: two Host tiers, one executor, one ownership translation

Retraction suspends a resident request instead of recomputing it: the
request's cache-group pages and its per-slot Device state are imaged to
pinned Host memory, and readmission allocates Device pages again and copies
the image back, so the request continues exactly where it stopped. The image
is **split by publishability** (the C++ coordinator's `TakeImage` decides per
slot; `scheduler.md` §2 and §4 describe the FSM side):

* the **bulk** — every block the group publishes: those under a
  hash-complete prefix page, plus the partial last page and the live state
  block the retraction publishes as a tail, like a finish does — goes to Host
  L2 as today's stream-ordered retraction store (`WriteBackOp`,
  `source_pinned=false`), and the `Retracted` request pins those Host
  entries until it is restored. The entries stay published, so other
  requests may hit them; they are merely unevictable for that span, so L2's
  evictable capacity shrinks only by the retracted set, never by a separate
  copy of it. A published block is never written again, so the restore
  copies the victim's tail blocks into fresh blocks instead of claiming them;
* the **tail** — every block of a group L2 never holds (a drafter-private
  group, a replayable group's private pages, a state group's unpublished
  slot 0, a partial page the index did not take) and the request's slot-state
  blob — goes to the **retraction snapshot pool**: a small, request-private, pinned pool
  sized like the Host L2 tier (an explicit `--retraction-snapshot-host-gb`,
  else `--retraction-snapshot-ratio` of the Device KV, else derived: by
  default one tail per configured snapshot request row, cache/l2/sizing.py), never
  evicted, never prefix-indexed, allocated by the scheduler like the Host L2
  pool and addressed by scheduler (virtual) block id. Without the L2 tier
  (`--disable-kvstore`) the whole image goes there, and the derived default
  is a tenth of the Device KV -- an on-by-default pool stays cheap to pin;
  retraction-snapshot-ratio=1 uses Device KV's usable LCM-block count for
  snapshot KV. Image rows are limited separately and default to rank-local
  resident capacity, including extra decode slots; an explicit positive cap
  takes precedence. Both rows and Host space must fit, so the default does
  not guarantee that every resident can be suspended.

The runtime side is **one** `HostCacheExecutor` (`cache/l2/executor.py`)
owning two `HostCacheStorage` buffers over the same field geometry, each with
its own `build_transfer_geometry`; the executor only chooses a buffer per row.
Wire ops (`cache/transfer/ops.py`, the runtime image of the scheduler's
`SnapshotStoreOperation`/`SnapshotRestoreOperation`): a `SnapshotOp`
(`op_id, request_id, request_pool_index, snapshot_slot, transfers`) stores
the tail rows and the victim's slot state; a `RestoreOp` adds a `source_tier`
per row (`HostTier.L2` or `HostTier.SNAPSHOT_POOL`) and carries the prefix
key on its L2 rows so the scheduler can publish the restored Device blocks.
The two legs of a store are two ops under **one fence**: the ordered L2 rows,
then the tail rows, then the slot-state export ride the write stream
consecutively behind the execution stream the forwards wrote on, and the
forward thread's default stream waits on the event recorded after all of
them before the plan's zeroing (the victim's Device pages are re-granted in
the same plan). The restore is one op: on the load stream behind the
zeroing, the L2-tier rows, the pool-tier rows, the slot-state import, one
event — no layerwise tracker, because the request is `Restoring` and
unschedulable until the ACK. Three ACK kinds ride the one cache poll
(`WriteBackDone`, `SnapshotDone`, `RestoreDone`) and the control plane
(`ts-control`'s `cache_ops`) replica-intersects them alike; a readmission
needs both store ACKs.

`test/runtime/test_retraction_image_executor.py` drives native snapshot/restore
plans through the Python adapter with observations enabled and disabled. It
checks image-row provenance, frozen restore frontiers and slot identity, and
that the adapted restore ACK resumes the request on its restored block tables.

**Slot-state image.** Device state keyed by `req_pool_index` that lives in no
cache group must travel with the pages or the continuation is not exact: the
next step's inputs and the verifier's recorded draft distributions
(`RuntimeStates`), the MTP stash, DSpark's context windows, Eagle's draft
history frontier, the Inkling conv ring and its pending-hydration bit, the
DSA KPool tail, and the sampling backend's per-request state (the sampling
scalars, the per-request seed, penalty token counts and logit bias) — everything its rid-flip
reset would otherwise reinitialize, so the import claims the new slot for
the request and penalties and seeded sampling continue exactly. Each owner
implements `SlotStateExporter` (`execution/slot_state.py`) by listing its
per-slot rows once (`slot_state_rows`); the export, the import, and the size
derive from that list. Every node of an attention tree is its own exporter
(`slot_state_exporters` flattens the tree), and `ModelExecutor` lists
`RuntimeStates`, the attention nodes, the drafter, and the sampling backend
in blob order. The Host
cache executor measures them **once**, at construction (`SlotStateLayout`:
sizes are fixed for its lifetime), so a store or restore only slices the
arena row at the recorded offsets and never re-measures an owner on the
forward thread. The executor keeps a pinned arena of
`--retraction-snapshot-max-requests` × `blob_bytes`, indexed by the op's
`snapshot_slot`; the store exports the victim's slot on the write stream
(the slot is reused only behind the fence), the restore imports into the
new slot and lets a request-keyed owner claim it. A request-keyed owner —
the sampling backends, DSpark — prepares a slot at the request's first
forward, so it images a **prepared marker** ahead of its rows: a victim
retracted before any forward on this engine (a PD decode role's request
between its landing and its first decode) still holds the previous
occupant's rows, which are not imaged; the restore then leaves the new slot
unclaimed and the first forward prepares it from the request's own
parameters, as the unretracted request's would have. Token-derived rows —
the committed-token history and the n-gram tail — are not imaged; they are
reseeded from the control plane's token list as on any slot handoff.
`test/runtime/test_slot_state.py` constructs these owners (and a
`ModelExecutor` over them) and enumerates every tensor they or their runtime
components allocate with a slot-sized dimension, failing when one is neither
exported nor declared in the exporter's `token_derived_slot_state` /
`constant_slot_state` (required class attributes, empty or not): backend-
private per-slot state is the exception (`AGENTS.md`), and when it exists it
must have an exporter -- and a builder in that test to be guarded.

**One ownership translation for every leg.** The scheduler places every Host
block — L2 or pool, store or load or restore — in the same residue class as
the Device block it mirrors, so under KVP one rank owns both ends of every
copy it performs. `BlockOwnerTranslation` (`cache/transfer/ownership.py`)
applies the same `owned_local_pages` placement the zeroing and PD paths use
to both ends of every row at the one place rows are formed
(`HostCacheExecutor._append_transfers`): a sharded group's row is kept by the
owning rank alone and translated to local ids on both sides, a mismatch of
owners is an error, and a replicated group translates to the identity. Each
Host tier holds one translation (same Device bound, its own Host bound,
`1 + host_lcm_blocks × packing × shard_count`). An op whose every row belongs
to other ranks is still acknowledged by this rank from an empty copy; the
control plane's replica intersection completes the op only once every owner
has. The
scheduler side (residue-class allocation for every tier transfer, the Host
pools registered with each group's `shard_count`) is what makes the
translation exact, so both Host tiers serve a KV-page-sharded engine. L3
uses the same Host owner translation before Device admission. A sharded
object key names the replica (`attention_tp_rank // shard_count`) rather than
the writer's cyclic owner. Its bytes must be replicated within that owner
subgroup; startup rejects head-partitioned fields in a page-sharded group.
Replicated state groups keep the full rank in their keys.

## `block` vs. `page`

**`block` is the general concept; `page` is its specialization under
KV-cache-based attention.** A block is one addressable cache unit of a
group — one block-table slot, one `CacheBlock`, spanning `block_granularity`
tokens when the group has a span — regardless of what it holds. A page is a
block whose contents are rows of KV entries consumed by paged attention
kernels. Every page is a block; a recurrent-state block is not a page.

Every pairing in this document is a corollary of that relation:

* `block_granularity` (generic slot span) vs. `page_size` (the row-geometry
  reading of it);
* `block_table` (generic container) vs. `page_table` (the paged-KV kernel
  table);
* `CacheBlock` (storage unit) vs. "cache page" (that unit viewed as paged
  KV).

Naming rule: reach for a `block` word by default; a `page` word asserts that
the consumer is paged KV-cache attention, and is wrong anywhere that
assertion doesn't hold.

## `page_table` vs. `block_table`

The two names are distinct concepts, not synonyms:

* **`page_table`** — exists *only* for KV-cache-based (paged) attention. It
  maps logical token pages to cache pages. State-based attention has no pages
  and therefore no page table.
* **`block_table`** — the table used by state-based attention (such as
  Mamba / linear attention state slots), and the generic name for the
  container that carries per-group tables between scheduler and runtime.

Use `page_table` when **(and only when)** the consumer is paged KV-cache
attention; use `block_table` otherwise.

## The prefix layer and the cache group (`csrc/cache/prefix/`, `csrc/cache/allocator/`)

One attention structure (full attention, SWA, Mamba state, …) is one **cache
group**, and a group is built from three single-purpose pieces plus its spec:

```
CacheGroup = CacheGroupSpec          what the group is (kind, slot geometry)
           + GroupAllocator     physical placement  (cache/allocator/)
           + PrefixMatcher        match policy        (cache/prefix/)
           + PrefixCacheIndex     reuse index         (cache/prefix/)
```

`CacheGroup` is the **only place the allocation and prefix-matching concerns
meet**; neither side holds the other's data structures. The group's token
arithmetic (`GroupGeometry`) lives one level up, in the coordinator.

Perception rules per directory:

* **`cache/prefix/` may perceive `prefix_granularity` and the group's slot
  span** — prefix matching is defined in token space, so its hashing,
  key expansion, and window-resume arithmetic legitimately speak tokens.
* **`cache/allocator/` perceives no logical token quantity at all** — no
  `prefix_granularity`, no `block_granularity`, no windows. Its vocabulary
  is blocks: `CacheBlock`, packing (`cache_blocks_per_lcm_block`), pool
  slots, block counts.
* The conversion between the two lives in the **coordinator's
  `GroupGeometry`** (`cache/coordinator/group_geometry.h`).

### `cache/prefix/` — what is reusable

* **`PrefixCacheIndex`** (`prefix_index.h`) — the CacheKey → canonical
  `CacheBlock` index, extracted from the old `GroupAllocator`. It owns
  register/lookup/evict/pin (`Register`, `RegisterFullBlocks`, `Contains`,
  `Find`, `Evict`, `AcquireMatched`, eviction metadata). Indices are
  pool-scoped: one index serves both the Device and Host tiers of its group. A
  cache entry is metadata plus an owning `CacheBlockRef` that publishes an
  existing block for reuse; registration neither allocates nor copies physical
  storage. An entry moves only in lone-request compaction (`Relocate`,
  `scheduler.md` §1.4): onto the copy of its block, keeping everything else
  -- its key, epochs, session, pairing and boundary-tree hold included.
* **`PrefixMatcher`** (`prefix_matcher.h`) — the per-attention-kind match
  policy. `FullAttnMatcher` walks left-to-right until the first miss
  (prefix-closed); `SwaMatcher` scans right-to-left for a run backing a
  resumable boundary (non-closed); `StateMatcher` answers one key per
  boundary — a state checkpoint is a single block under the key of its token
  count, with no run behind it. `Probe` takes the L3 hit set as a required
  argument (`nullptr` when storage is unset) so Host-only matching cannot be
  selected by omitting it. A matcher only *reads* the group's index; it never
  touches allocation or physical placement.
* **`TailTable`** (`tail_table.h`) — the boundary tree's index of published
  tails: under the chain hash of the last full page (the *prior*), the
  `(T mod P, hash@T)` pairs published so far in least-recently-used order
  — a publication or a hit moves a tail to the back — capped at
  `kMaxTailsPerPrior` (8) with a counter of the drops
  (`Scheduler.tail_cap_evictions`). The probe enumerates it to find the
  candidate boundaries inside a page; a tail's entry leaves with the tail's
  tree node.
* **`BoundaryTree`** (`boundary_tree.h`) — the coordinator's tree of the
  boundaries it indexes, shared by both tiers: one node per content
  hash either tier holds, linked to the chain hash of the page before it (a
  tail to its prior), counting per tier the *checkpoint boundaries* —
  boundaries where some State group holds a checkpoint on that tier — in its
  subtree, and listing the Host pages no Host page continues (the Host
  leaves). A publication links its new pages and tail — and any node of its
  pages that an entry started without a parent (below) — before any group
  registers under them, so a checkpoint counts in every ancestor as it is
  published; a node lives while either tier holds its hash, an eviction
  write-back is bringing it to the Host, or a child hangs under it, and goes
  with its tail hint once none of these holds. An entry registered with no
  node yet (an L3 GET, a store whose Device entry left before its ACK, a
  restore's republication) starts one without a parent. Its holders keep it
  in step with the indexes: every entry of either tier, every eviction
  write-back on its way to the Host (`PendingHostStore`) and every
  publication in progress holds the node of its hash (`BoundaryTree::Hold`),
  the node counts them and derives its presence and checkpoint marks from the
  counts, and the last holder to leave takes the node away, with its tail
  hint, and queues the node the removal stops at for the dead-entry
  collection. Each change of a State checkpoint's residency reaches
  `CheckpointTree` the same way. No match reads it, evicting by segments selects along it
  (`DeviceEvictionPlanner`, and the Host's segment plan, `AcquireHostSegments`),
  the collection of dead prefix entries finds them through it, and its walks
  follow parent pointers and insertion-ordered lists, never the map, so
  mirrored ranks agree.
* **`prefix_hasher.h`** — SHA-256 prefix-page hashing (moved from
  `scheduler/`).

#### Prefix identities and index storage

* **Hash bytes.** A page identity is SHA-256 over one self-delimiting byte
  stream: the prior's bytes, the page's token IDs as little-endian 32-bit
  values, then any extra keys. However hashing is implemented, it feeds
  exactly that stream: cache identity, storage and KV-event formats never
  depend on it. Each page chains the previous page's raw digest. A request
  hashes its prompt pages once and keeps the chain
  (`Request::PromptPrefixHashes`): admission retries reuse it, a bounded
  storage query hashes no further than it asks, and publication hashes only
  the pages the chain does not cover yet. A tail is hashed at the actual
  publication frontier, under the chain hash of the page before it.
* **Identity.** `ContentHash` holds a canonical lowercase SHA-256 identity as
  its 32 bytes and any other key as its exact text, so an empty prior and a
  zero digest stay distinct, as do uppercase and lowercase text. Equality
  compares the complete identity, and a `CacheKey` every other field too; a
  table may hash a digest prefix but never takes it for identity. Converting
  between identity and text is always explicit, and external storage,
  transfer and binding interfaces keep text.
* **Ownership.** Each tier's entry list owns its entries, and the boundary
  tree's node list owns its nodes and their keys, in stable pooled storage.
  The key and location lookups are non-owning indices of handles into those
  lists: rehashing or erasing moves handles, never entries; an entry or node
  leaves its lookup, by identity, before it is destroyed; and no walk follows
  slot order -- roots, children, siblings, Host leaves and eviction order come
  from explicit links and ordered indices, so mirrored ranks agree. Pooled
  storage and lookup tables keep their high-water capacity until their owner
  is destroyed; the location index releases each segment once its last entry
  leaves.
  The retained-memory bounds are in the class comments (`FixedSlotResource`,
  `FlatPointerIndex`, `SegmentedLocationIndex`). Block control objects live
  in their `BlockPool`'s pooled storage: the last owner's release cancels
  observers, frees the physical child exactly once, then recycles the control
  slot, and a reused control address carries no ownership of its previous
  block.
* **Probe hints.** A probe may record where it found each hit, never an entry
  pointer or a block owner. Acquisition and protection use such a location
  only after checking its pool and the complete key at the live location, and
  otherwise look the key up, so a probe pins nothing and a relocated or reused
  location can never make it acquire another identity.
* **Eviction prefetch.** Evicting a plan's victims may prefetch for the
  victims a few places ahead through the live location index; it is only a
  hint: it takes no ownership, keeps no entry between steps, and reads only
  entries indexed at that moment and what they hold.

### `cache/allocator/` — where things live (token-free)

`GroupAllocator` is **physical placement only**, and there is exactly one of
it — no subclasses. It moves `CacheBlock`s between the `BlockPool` and
`BlockTable`s (`Acquire`, `AppendHostExtension`, `Free`), resolves kernel
page ids, and executes retention (`ReclaimExpired` releases unkept slots below
an exclusive expiration boundary). Its configuration is immutable; placement
methods are `const` and modify only the pool and table supplied by the caller.
It is deliberately token-free: every token quantity is converted to block
counts or indices before it reaches the manager.

Dense `Acquire` appends insert the new references as one range, letting the
vector amortize host storage growth. Spare capacity does not add logical
slots or acquire cache blocks. With nonthrowing reference moves, a
host-allocation failure leaves the table unchanged for the whole batch.

The conversion is `GroupGeometry` in the coordinator layer:

* `PlanAcquire(table, demand)` turns a token demand into a token-free
  **`AcquirePlan`** (`cache/core/acquire_plan.h`) — block counts plus the
  bookkeeping values the manager stores verbatim; the manager executes the
  plan without deriving anything.
* `ExpiredBlockEndAt(spec, num_computed_tokens)` returns the exclusive expired
  block boundary, including any kept sink positions; it is not the count of
  blocks an admission can reclaim. It is the retention *policy*
  (full attention never expires; SWA slides whole pages out; a State group
  has no token span and never expires — its two slots turn over by
  `StateStep`); the manager only *executes* the resulting block count.

Where reclaim needs to know whether a block is still cached, it takes the
group's `PrefixCacheIndex` as an explicit read-only parameter — the
dependency is visible in the signature, not hidden in shared state. The
reverse direction is symmetric: publishing a table's completed blocks may
replace one with the key's existing canonical block, and that write goes
through a mutable window the allocator hands out
(`GroupAllocator::BlocksToPublish`) to `PrefixCacheIndex::RegisterFullBlocks`;
the window keeps the table's page ids current when it closes.
The index never sees a `BlockTable`; the allocator remains its only mutator.
While P holds transfer sources, `CompletedPages::preserve_source_blocks`
publishes copied references instead: the request keeps the physical pages
already exported to its transfers. Ordinary fused/D publication deduplicates;
an owner that will write past a published tail follows the reserved copy-in
contract below.

<a id="the-coordinator-layer-csrccachecoordinator"></a>
## The coordinator layer (`csrc/cache/coordinator/`)

The coordinator is the scheduler's *sole* entry point into the cache
subsystem — the facade that hides "multiple attention structures, one shared
physical pool, two storage tiers" behind a token-unit request lifecycle:
probe → admit → publish → free.

### `CacheCoordinator` (`cache_coordinator.h`)

A model may mix attention kinds (full attention, SWA, Mamba state, …); each
becomes one `CacheGroup` (manager + prefix index + matcher). The coordinator
fans every request-level operation out across all groups, which share a
single `BlockPool` of LCM blocks, and folds the results back into one answer.
It holds no per-request state; it only advances the global access-epoch
clock, with each request carrying its issued epoch.

Its state lives in components it composes, each behind its own interface:
`CacheStore` (`cache_store.h`) owns the cache's structure -- the groups, their
geometry and match order, the boundary and checkpoint trees, the facts the
group specs fix -- with the group geometry queries over them; `CacheEvictor`
(`cache_evictor.h`) is how an entry leaves any tier's index, with the
write-back records Device evictions leave, the eviction counters, and the GDS
rank worker lifecycle (configuration, planning-round synchronization,
statistics, and shutdown);
`HostCache` (`host_cache.h`) is Host L2 -- its allocation and the placement
plans that choose Host victims, Host publication and queries, the settlement
of eviction write-backs, the stores queued for the Host;
`DiskCache` (`disk_cache.h`) is the local SSD tier below Host and owns the
synchronous Disk GDS eviction index;
`PrefixProber` (`prefix_prober.h`) is read-only prefix matching over both
tiers (`ProbePromptPrefix` and the probes below); `StorageQueries`
(`storage_queries.h`) is the L3 storage side of matching -- the keys to ask
storage for and the Host blocks a storage read lands in;
`AdmissionHistory` (`admission_history.h`) is the access epoch clock and the
admissions checkpoint retention ranks by; `SessionRegistry`
(`session_registry.h`) keeps each access epoch's cache owner. Callers reach
the components through the coordinator's accessors (`Store()`,
`Evictor()`, `Prober()`, `Storage()`, `History()`, `Host()`, `Disk()`).
`CacheCoordinator::ConfigureEviction` is the single entry that configures the
store, evictor, and disk tier together. The coordinator orchestrates
the request-level operations that change the cache -- admit, publish,
restore, free -- over them, and choosing Device victims stays with the
planners (`DeviceEvictionPlanner` and the GDS planners). The admission vocabulary (`PrefixProbe`,
`AdmissionResult`, `AdmissionShortfall`, `AdmissionOutcome`, …) is in `admission_types.h`. A rare path works through the same interfaces:
`LoneRequestAdmission` (`lone_request_admission.h`, `scheduler.md` §1.4)
supplies its eviction planner through `CacheCoordinator::AdmitWith` and moves
blocks through the store and the evictor, without reaching the
coordinator's internals.

`CacheStore` derives geometry, match order and checkpoint/replay limits as one
value before binding the groups to live pools and indexes; those derived facts
remain immutable. Its const views expose const pools. Prefix probes return
their decisions and hit arrays together, including the Device/Host split of a
Host suffix. Successive boundary probes consume and return their scratch arrays
to reuse capacity without output parameters. Acquiring a session owner is an
explicit command (`AcquireSessionOwner` / `AcquireCacheGroupOwner`): it may
create or promote a tag, whereas owner lookup by access epoch is read-only.

Its responsibilities:

* **Prefix probe and admission.** `ProbePromptPrefix` is a read-only lookup
  of prefix hits per group on both tiers, converged to the common boundary
  across the *matched* groups, in two phases per tier: the chain walk over
  the prompt's full pages (`FullAttnMatcher`, prefix-closed groups first,
  then the window groups within that bound), then the **tail phase** -- for
  each offset the `TailTable` lists under the last matched page's hash,
  longest first, the probe hashes the prompt's own tokens up to it, skips a
  candidate whose hash differs (the publisher diverged inside the page), and
  takes the first `hash@T` every matched group holds (a closed group all of
  its blocks below `T`; a sliding group the blocks holding the window
  `[T − W + 1, T)` the first query after `T` attends --
  `CacheStore::SlidingWindowBlocks`, one block more than behind a
  page-aligned boundary when the window's first row falls inside a block;
  the tail's blocks below that window stay holes). The Host tier extends
  the Device under the **Host-suffix rule**
  (`PrefixProber::ProbeHostSuffix`): a hit at `T = p + t` takes the
  Device's KV pages below a split `F` -- the Device's prefix-closed KV coverage `L` in
  full pages, or `p` when lower, lowered further to the page of the first
  block a sliding group's window behind `T` needs and the Device lacks,
  even when no Device window can resume on its own --
  the Host's KV pages `[F, p)`, the KV tail whole from one tier (the
  Device's only when `F == p`), and each State group's checkpoint at `T`
  from the Device when it holds it, else from the Host. So Device KV plus a
  Host checkpoint resumes -- a checkpoint on the Device's last full page, or
  a shorter one under longer Device KV -- and a Host hit never reloads KV
  the Device holds below the split. (A sliding window that lowers the split
  does load the pages `[F, min(L, p))` from the Host though the Device holds
  them: the split is one page for every KV group.) Boundaries are tried
  longest first above the Device-only hit, longer tails in its page
  included; a gap stops a tier's run, so a hit is always one
  contiguous Device prefix plus one Host suffix (KV interleaved
  Device/Host/Device is not stitched together). `PrefixProbe::device` then
  holds the Device part (`full_page_tokens == F`, a Device KV tail and the
  Device's checkpoints), `PrefixProbe::host` the Host part from `F` on (a
  State group's hits count from page 0 on both tiers, since a Host
  checkpoint may sit on the Device's last page); when the Device alone
  resumes furthest the Host tier mirrors its boundary and claims nothing.
  Without KV groups the Host-suffix split is zero: State-only hits claim
  the actual checkpoints, never an implicit Device prefix. This also lets
  an empty-Device shared L2 pool pin Host checkpoints through the same probe.
  The probe records the longest usable KV boundary even when its State is
  missing, since admission uses that reach for the junction cut; with a
  State group the reach is at least the prefix-closed groups' coverage (on
  the Host, their run past the Device's), rounded down to the checkpoint
  grid, even where a sliding window is missing, because the chunk cut there
  writes and publishes its own window. A sliding-only model and the D role's
  probe (no State group in its order) keep the boundary every token-spanned
  group accepts. Once it is
  known, shorter candidates missing a required State group are rejected
  before constructing their history hit arrays. This uses the same State
  predicate, including checkpoint granularity and mixed Device/Host hits;
  storage hints count only on the Host side of a storage query.
  The initial Device walk also records its prefix-closed coverage before
  windows or State shorten the hit. The Host phase and storage queries reuse
  that bound, capped to their prompt length, instead of rescanning the same
  Device pages. A new probe always reads the indexes again.
  `AdmissionResult::host_prefix_tokens` is a boundary, not a token count:
  the Host's when a Host suffix carries the hit, the Device's otherwise (0
  without a Host pool). Such a hit loads the KV beyond the
  Device's prefix (none when only checkpoints come from Host) and adds, over a
  Device-only hit, that boundary less the Device-only one (the scheduler's
  `PrefixHitStats` counts both).
  Storage (L3) queries and reserves under the same rule, with temporary object
  hints standing in for Host entries only, so it never asks for KV
  or a checkpoint the Device's prefix supplies: candidates are full pages,
  matching local `TailTable` entries and the exact reusable request bound.
  It has no shared index for discovering other nonaligned remote
  checkpoints. The probe is bounded
  in tokens, not pages, so a hit may end exactly at the bound. `Admit` then
  allocates, pins the hit prefix, and produces host→device `load_pairs`
  plus each group's fresh pages and `pages_to_copy`. **A table never keeps a
  tail entry's block**: the block holds rows of a page the request later
  publishes under the page's own chain hash, and one block carries one key.
  So every tail block a hit claims becomes the hitter's own -- a
  Device→Device copy of the shared block (`AdmissionResult::pages_to_copy`,
  `(source, destination)` virtual ids in one bucket, the destination in the
  hitter's table and never zeroed; the source is where the block was
  before a lone-request compaction of the same plan moved it, as
  `RecordAdmittedPages` composes the two copies) or a
  fresh block where the probe left a hole -- and a Host tail is
  loaded into fresh private pages like any Host hit and never
  republished on the Device. The owner's side of the same
  rule is **copy-in**: the fused role's first decode, which publishes the
  prompt end and keeps writing past it (`OwnerTail::kCopiedIn`), registers
  the owner's tail blocks under `hash@T` and swaps into the table, for each
  block it registered, a copy in the copy-in block the request holds for
  that slot, so the published bytes are exactly what the prefill forward
  wrote and nothing writes them again. The owner never takes another
  request's canonical block into its table: where the key is published
  already it keeps writing its own block, unregistered, and needs no copy.
  There is one copy-in block per slot the prompt end publishes under the
  tail's hash (`CacheStore::CopyInSlots`), and each is reserved with
  the block it serves: every admission of the prompt -- each chunk, and a
  restore before the first decode -- passes the prompt end as its
  `copy_in_point` and reserves the copy-in blocks of the slots whose blocks
  it allocates, fills from the prefix or rebuilds, each in that block's
  bucket. A prompt end the in-forward State checkpoint makes dead
  ([Scheduler §1.2](scheduler.md#12-state-groups-two-slots-natural-checkpoints))
  has no copy-in point: its first decode publishes no tail, and its
  admissions decide that as the first decode does, from the prompt and where
  the request resumed.
  A slot the prefix fills (the hitter's copy, a Host load) or a
  restore rebuilds has a known bucket; a slot the admission's growth fills
  takes its block and its copy-in block together, in the one bucket the fit
  chooses for the pair (below). The request holds them beside its tables
  (`fsm::ForwardResources::copy_in_blocks`), so a retraction releases them
  and the restore reserves them again, and the first decode spends them.
  The first admission prepays the whole prompt in full-history groups, so
  it holds their copy-in blocks from then on: neither the prompt's later
  chunks nor its first decode need a block that admission did not reserve
  there (a sliding-window group allocates the tail's blocks with the chunk
  that reaches them, like the rest of its window growth), and every prompt
  end that is not dead is published whatever the pool's pressure. A chunk
  end cut at a junction keeps writing past its point too, but needs no
  copy: the junction's KV is cached already, so it publishes the state
  there, under the tail's hash, and its KV blocks stay its own, unpublished
  (`OwnerTail::kKept`). On the Device the owner would keep its own block
  anyway; a Host tail pairs with the Device checkpoint in the probe's Host
  suffix. Should that tail leave both tiers before the publication, the
  checkpoint has no KV to resume with: no probe matches it, and it occupies
  its blocks until it is evicted like any cache. Copies are
  fire-and-forget: the runtime orders them on the forward thread's default
  stream after the execution stream's in-flight forwards and before the
  plan's zeroing, so a source another admission of the same round evicts
  and re-grants is read before it is zeroed -- the argument the retraction
  image's stream-ordered legs already rest on. A
  **replayable** group (`CacheGroupSpec::replayable`) is not matched
  at all: it never constrains the boundary and never claims a hit, so its
  table is empty at first admission and the scheduler materializes it as a
  sparse private suffix from the replay window's first token
  ([Scheduler §1.3](scheduler.md#13-bounded-replay)). No probe reads its
  keys, so the per-group keys expanded from the prompt's page hashes
  (`PreparePrefixKeys`) leave it out; with prefix caching, the request
  computes those hashes when it is submitted (`Scheduler::SubmitRequests`),
  not in the round that admits it. Probe and admit are
  deliberately split so the probe can be taken once and the admission retried
  against it — the scheduler's same-round retract-and-grant re-runs a failed
  admission after freeing a victim (see `scheduler.md`) without re-probing.
  `Admit` claims exactly the published Device and Host entries the probe
  found. Temporary remote hints are used only while planning and reserving
  a storage read. `ReserveStoragePrefix` matches the hinted boundary and pins
  its Host dependencies; ordinary local probes never expose remote hints as
  resident data. See [asynchronous L3](async-l3-cache.md).
  `ProbeDecodePrefix` is the PD-decode variant: local history pages
  are reused, on the Device and then, in whole pages, on the Host, and of a
  State group's checkpoints only the one at exactly the prompt end on the
  Device counts (`PrefixProbe::state_at_prompt_end`, claimed as slot 0
  so the peer omits the state transfer; any shorter checkpoint is ignored,
  since this node runs no prefill that could continue from it). Its tail
  phase leaves the partial block a hole: the peer's transfer starts at the
  block containing `hit_tokens` and fills a fresh page whole, so the D role
  never copies it; a tail's full blocks below that page are copied like on
  every role ([Scheduler §3.2](scheduler.md#32-d--decode-worker)). Like any
  copy destination, a block the transfer fills whole is not zeroed
  (`GroupDemand::landed_tokens`, `StateStep::kLand`): the landing zeroes
  only the block holding an unaligned prompt end and the reserve pages
  beyond it.

  `Admit` takes two inputs of different scope and tense. One `GroupDemand`
  per group says what that group needs for the round ahead: an extent and a
  reserve beyond it. The extent is one of three shapes — `DenseGrowth`
  appends tokens relative to the table's current fill, `SparseSuffix` names an
  absolute token extent and the first slot to materialize, leaving the slots
  below as null holes, and `StateStep` names what a State group's two slots
  do (rotate, release, keep, land) — so the bounded-replay rewrite in `Admit`
  is a visible conversion from the first to the second (hit plus growth
  becomes the absolute extent), not an arithmetic side effect. One
  `RequestProgress` per
  request says what the request has done since the coordinator's previous
  transaction for it: what it completed (`CompletedPages`, present only when
  there is something to publish -- newly hashed pages, a tail, or at a final
  point the frontier's state -- so "new hashes without a boundary kind"
  cannot be expressed) and its computed-token count for retention.
  Publication fields are request-scoped and therefore live on the progress,
  not replicated onto every group's demand.

  Publication rides inside `Admit` on purpose. "Completed" means scheduled
  stream order for prefill (`NumComputedTokens` is the scheduled window end;
  the FIFO data plane orders any hitter's forward after the writer) and
  landed order for decode (token ids, hence hashes, exist only after
  landing); the next admission is the first point after both, and one rule
  covers both. Inside the transaction it is side-effect free when the
  admission fails and is retried in the same round, it is ordered before
  retention reclaims the slots it publishes, and victim planning sees the
  pre-publication state so a request's own expired, still-unpublished tail
  can fund the same admission. `CacheCompletedBlocks` takes the same
  `RequestProgress` for finish, retraction, and remote completion, which
  publish without admitting.
* **Prefix publication.** `CacheFullBlocks` / `CacheCompletedBlocks` register
  computed blocks into the prefix indexes for later requests — only when
  something can reuse them (`SchedulerConfig::PublishesCompletedPages`,
  [scheduler §1](scheduler.md#1-admission-is-per-chunk)). Prefix-closed
  groups match first; non-closed groups (SWA, State) match only within the
  boundary the closed groups settled (`match_order` enforces this).
  A publication point is the request's computed frontier `T`
  (`Request::NumComputedTokens()`); when `T` is not a multiple of
  `prefix_granularity` the partial page holding rows `[kP, T)` is published
  too, as a **tail**: every History group registers its blocks below `T`
  (`ceil((T mod P) / block_granularity)` of them, the last one partial) under
  `hash@T = HashPrefixPage(tokens[kP, T), H_{k-1})` -- the same chained page
  hash over fewer tokens; its `token_count` frame keeps it distinct from the
  page's chain hash and from every other offset. Finish and retraction publish
  the tail in place (`CompletedPages::tail`, `PublicationPoint::kFinal`): the
  block is final for its owner, so it passes to the index like a completed
  page. The coordinator keeps a `TailTable` (`cache/prefix/tail_table.h`)
  of the offsets published under each last-full-page hash, capped at eight
  per prior in least-recently-used order — a hit or a republication keeps a
  tail young, so a hot shared tail outlives any number of one-off prompts
  ending in the same page (the dropped tail's blocks are evicted from the
  Device and the Host tier alike, except those still pinned;
  `Scheduler::TailCapEvictions` counts them) — so a probe can enumerate the
  candidate `T`s without knowing them. A tail's blocks are usable only
  together: evicting one Device block of a tail hash evicts every group's
  entries under it (`CacheEvictor::EvictCachedBlock`), and the table forgets a hash once no
  tier holds an entry for it and no eviction write-back is bringing one to
  the Host: a hint stays while such a store is out, and when the cap drops
  it meanwhile, the store's settlement cancels the tail instead of
  publishing it (the ACK never records a tail). A published partial page is never written
  again: a restore copies a victim's partial page into a fresh block (an
  unkeyed L2 row, not republished) instead of claiming the published one.
  Host-warm first-chunk extensions call `CacheFullBlocks` at admit (the
  layer-wise load makes the bytes available before any forward reads them);
  a load-back's `BlockTransfer.key` is therefore empty and `CompleteLoadBack`
  only drops the op's pins. Peer PIN checks additionally exclude the Device
  destinations still owned by an unacknowledged prefix load: remote reads do
  not share the local layerwise fence. The replica-wide load ACK makes those
  pages exportable without changing their local prefix visibility.
  For L3, `StorageTransferManager::Complete`
  publishes successful rows through `CacheHostBlock` after all-owner native
  retirement, before admission can see them. There is no mixed Host/L3 hash
  to special-case.
  A State group publishes the state after exactly `T` tokens (normally slot 1;
  slot 0 behind a padded first decode, as described above)
  under the same key as the KV at `T` (the chain hash of the last page, or
  `hash@T` for a tail), and only at a point where the owner stops writing it
  (`CompletedPages::publish_state`: a prompt end, a junction cut, finish,
  retraction); a chunk end or decode step publishes no state (see
  [Scheduler §1.2](scheduler.md#12-state-groups-two-slots-natural-checkpoints)).
  On Device, evicting a History block under a chain hash also evicts the
  State checkpoints under that hash, so Device state does not outlive the
  KV it continues; a Host checkpoint can resume on the Device's KV of its
  page, so evicting a Host KV block takes no checkpoint along. Evicting one
  State group's checkpoint evicts every other State group's checkpoint at
  the same hash, on the Device and on the Host tier alike, since a resume
  needs all of them; it takes no KV along, which still serves the
  boundaries past it.
  A finish that publishes the end state of a request which resumed at a
  Device tail checkpoint marks that input superseded
  (`MarkSupersededStateInput`): its Device entries are registered again at
  access epoch 0, still matchable but first in the eviction order, and an
  admission or a restore that evicts them counts them as request reclaim
  ([Scheduler §1.2](scheduler.md#12-state-groups-two-slots-natural-checkpoints)
  gives why and when a later request unmarks it).
  Replayable groups are outside `match_order` and skip publication on both
  tiers — never registered, never streamed to Host, never counted by
  `DeviceBoundaryResidency` — because their rows are approximations the
  model regenerates from re-fed tokens, not a function of the prefix alone.
  Retention (`ExpiredBlockEndAt`/`ReclaimExpired`) still slides their
  request-private pages out.
* **Checkpoint retention.** A request resumes from the newest checkpoint on
  its path, so a State checkpoint a later request's checkpoint extends
  serves only a retry or a new fork. `CheckpointTree` orders the checkpoints
  every State group holds on either tier by token prefix, including
  checkpoints inside a page, and keeps each one's distance to the nearest
  leaf below it. Distance counts the later requests whose checkpoints lie
  on the way, capped at 5: the checkpoints one request publishes (its
  in-forward checkpoint, prompt end and end state) are no step apart, so
  they rank level until a later turn extends them. A checkpoint more than
  K = `SchedulerConfig::checkpoint_retention_leaf_distance` (default 0; 1
  also keeps the previous turn's checkpoints) from that leaf is aged. With N =
  `SchedulerConfig::checkpoint_retention_requests` (default 16 ×
  `--max-num-seqs` per attention-DP rank, the scheduler's `max_batch_size`; 0
  is plain LRU), an aged checkpoint used within the last N
  new-request admissions ranks as if last used at the oldest of them, the
  larger distance first: it leaves before every entry used since, while
  entries unused for longer, such as an abandoned session, leave first. N
  counts admissions, not epochs, because Host publication advances the access
  epoch too. A junction, with checkpoints on two or more branches below it,
  has been resumed from more than once (a shared prompt) and keeps its own
  rank, as does a checkpoint the plan's own victims bring within K of a leaf.
  Ranks change no checkpoint's
  validity and reserve no capacity. `CheckpointResumeGaps` counts the
  admissions between a resumed checkpoint's last use and its resume, from
  which N is chosen.
* **Two tiers (Device/Host).** What feeds the Host tier from ordinary
  Device prefix entries is an explicit cache policy,
  `SchedulerConfig::host_write_policy`: `Validate` requires it with a Host
  tier and has no default to fall back on. Under `kWriteThrough`, Device
  prefix publication streams to the Host tier
  (`stream_device_cache_to_host_`) on the fused and P roles; the D role's
  Host tier then holds retraction images only. Under `kWriteBack` (every
  role, at most 64 groups, no L3: `Validate`)
  nothing streams at publication; what an admission or a restore evicts is
  written back instead (below), and on the D role a remote admission loads
  its Host hit (`ProbeDecodePrefix`).
  Under `kWriteThrough` a `pending_stores_` queue drives D2H transfers,
  alongside Host-side acquire/contains/pin queries. Host L2 uses free
  capacity first, then the same `CacheEvictionPlan` as Device admission:
  access epoch first (an aged checkpoint at its retention rank, above),
  then boundary tier and logical position, followed by
  group and physical location. Equal-age prefix pages leave from the suffix;
  unproven chunk boundaries leave before established boundaries and prefix
  pages. The plan tries victims against shadow occupancy until the accepted
  rows fit, then restores every unnecessary victim, newest first. Failed
  rows therefore evict nothing they alone needed. Ordinary stores can place
  later rows after a shortfall; retraction boundaries must fit whole and
  stop at the first shortfall.
  A different group can reuse a parent only after its last occupant leaves.
  A cold sibling cannot force a hot one out: the hot entry participates at
  its own rank, and tentative holes that cannot fund the allocation are
  restored. This needs no separate whole-parent ranking or pool-sized scratch
  array. Candidate traversal stops when demand fits, reading complete equal
  epochs for the shared tie-breaks. Cursors are destroyed before eviction.
  Pinned entries and destinations allocated in the initial free-capacity pass
  remain protected. Host State at one boundary leaves as a set across its
  unpinned State groups; Host KV eviction does not take Device checkpoints
  along. The plan accounts for the full State cascade before picking another
  victim. Every placed block retains its requested owner bucket.
  Device prefix hits and publications refresh existing Host copies of the
  same entries without allocating, pinning, or transferring blocks. A refresh
  preserves a newer Host access epoch unless its exclusive session is demoted.
  Touching history alone does not refresh an unused State checkpoint at the
  same boundary.
  No group has a fixed share of the pool; capacity follows the access pattern,
  without guaranteeing that KV and every required state checkpoint
  remain resident together. During prefill, each chunk end queues the
  full-attention pages it published; the prompt end (the first decode's
  admission) queues the tail and state it publishes too, a junction cut its
  state checkpoint;
  the candidates are merged into a batched writeback. Ordinary decode
  publishes history-cache Device entries but streams none of them and
  publishes no state. At finish — and at the PD transfer ACK — every entry the
  request published (pages, tail, state slot 1) is queued before request
  ownership is released. Under write-through, ordinary sliding-window
  entries stream whenever published. The queue is drained by
  `TierTransferManager::StartPendingStores(guard, cause)` in every plan, and
  every store it issues pins its Device sources until the ACK; the scheduler
  may emit such a pinned store some plans later (the Host store hold,
  `scheduler.md` §2), but its ticket and pins start at the drain. A
  retraction does not use the
  queue: the scheduler publishes the victim's computed prefix the same way,
  `CacheCoordinator::PublishedDataSlots` names the data slots that are
  published entries (with the key, logical index, and boundary kind each was
  published under), `TierTransferManager::SplitRetractionImage` plans their
  Host blocks before anything is acquired or evicted for them — keys already
  Host-cached, or carried by a store in flight that publishes them at its
  ACK, are pinned; of the rest, the Host takes the leading boundaries that
  fit whole
  (`HostCache::NumHostBoundariesThatFit`) — and
  `StartRetractionStores` carries out that plan: the taken rows become one
  stream-ordered write-back whose Host entries the image pins, and
  `CacheCoordinator::TakeImage` places only the remainder (unpublished slots,
  and the published rows the Host does not take, as planned) in the
  request-private **snapshot pool** on the same stream-ordered footing —
  because the victim's sources are re-granted in the same round
  (`scheduler.md` §2).
  The snapshot pool is a third `BlockPool` the coordinator owns beside Device
  and Host L2: never prefix-indexed, never evicted, its blocks held only by
  the `Retracted`/`Restoring` state that imaged them, and `Validate` requires
  it to be stated on every role (the null page alone means no image ever
  fits, so every capacity block aborts its victim — `scheduler.md` §2).
  The way back is one `SnapshotRestoreOperation` whose rows name their Host
  tier; its L2-tier destinations are republished at the ACK
  (`CompleteSnapshotRestore`) exactly as a prefix load-back's are.
  Under write-back (`write_back_evictions`), each victim set an admission or
  a restore evicts for the cache is recorded as one *segment* as it leaves
  the index (`CacheEvictor::EvictCachedBlockAlone`), including a published input released
  by the request itself. Releasing an input does not invalidate its checkpoint
  for other requests; a deeper checkpoint cannot restore an earlier boundary.
  Unpublished slots are dropped, and so is a block no probe could resume from on the Host
  (`DeadEntriesNotWrittenBack`). A record's `PendingHostStore` holds its
  tree node, tail hint and Host presence until its segment settles, or until
  a segment dropped unsettled goes, and a block the Host holds already
  rides as that entry, never copied again. The invariants: eviction keeps the
  Device's coverage closed from the root (a restore can open it, below) and a
  segment is never split; the plan that evicts drains its segments right
  after the build (`TierTransferManager::StartEvictionStores`), as one
  stream-ordered copy the runtime orders ahead of the plan's reuse of those
  pages, and no record outlives its plan; segments that depend on each other
  are placed together; and a segment publishes whole, at the last ACK it
  waits for, with its Device metadata, or not at all (`SettleEvictedSegment`,
  which also drops what a cap or the loss of every checkpoint boundary under
  it made dead meanwhile).
  For one drain the pending records keep each boundary and interned key
  alive. Merging and row deduplication can use these identities, including
  the group and page offset. Transfer batches check for duplicate rows
  before moving content hashes into columns. Only snapshot operations may
  have no page rows because they also transfer a slot-state blob.
  Settlement takes the segment by value and clears its members before
  returning, releasing every member's Host and preservation references
  before the call returns (and before the next segment settles), including
  when placement fails or every block is already on the Host. At each ACK
  the transfer manager settles ready segments in drain order and compacts
  pending waits once.
  A superseded input (above) an admission or a restore evicts is dropped, as
  the reclaim of the request that superseded it.
  Write-through's publication and finish stores and L3 prefetches take Host
  blocks one by one (`AcquireHostBlocks`), a retraction image's leg by the
  plan `SplitRetractionImage` made (`AcquireHostBoundaries`; under the
  write-back policy whole segments first, `scheduler.md` §2), and what the
  write-back policy writes back per segment (`AcquireHostSegments`), and a
  segment arrives whole: every segment's blocks are fitted jointly before
  anything is evicted, a segment is placed whole or not at all, and nothing is
  evicted for a dropped one. Within that plan, ranking and victim expansion
  share non-owning Host-entry snapshots, including access epochs. Only shadow
  occupancy changes during planning; the next plan reads fresh snapshots so
  intervening accesses, pins and releases are visible. Host-only checkpoint
  ranking reads State first; history is inspected when the victim class or
  expansion needs it. Each row's Host block is fitted and placed in its
  Device block's bucket, so under KV parallelism every rank copies only the
  rows it owns; a segment one bucket cannot fill is dropped whole, even when
  another bucket has room. After dead and Device-covered segments, before
  taking Host-only cache, placement reclaims
  unpinned prefix-closed KV copies within a contiguous Device KV prefix,
  independently of Host checkpoints. A Host-only checkpoint can still resume
  on that Device prefix. Nonaligned KV tails stay whole. Sliding-window
  protection follows the actual missing Device blocks behind each checkpoint:
  they lower the common tier split, so closed-group Host pages in that suffix
  stay. A window already available on the Device does not protect redundant
  Host KV. A scan reuses each checkpoint's window split; the next scan checks
  residency again. Safe KV duplicates leave before Host-only checkpoints,
  including when the Device KV is no longer held by a request. Held Device
  copies go first, then unheld copies; within each class newer Device copies
  go first to reduce repeated write-back. Host-only State retains its own LRU
  order, with the retention rank, once the usable duplicate capacity is
  exhausted. With superseded checkpoint demotion (`scheduler.md` §1.2), a
  Host-only checkpoint boundary whose checkpoints are all demoted goes after
  the held copies and before the unheld ones. With a Disk tier, clean
  Host-only cache (the Disk holds every entry the victim takes) goes after
  every Device-covered copy and before any dirty entry, whatever its age:
  dropping it loses nothing a prefetch cannot read back. A checkpoint ranks
  clean by its State; one whose victim would also take a dirty page (above it
  or under it) ranks with the dirty Host-only cache instead. Evictions in the
  clean class count as `HostEvictionStats::clean`. With
  `--kvstore-evict-tail-checkpoints-first`, the local write-back LRU segment
  planner ranks dirty Host-only partial-page checkpoints before other dirty
  Host-only entries. Both classes keep their existing retention and access
  order. A tail can resume only a prompt that shares its partial page.
  With `--prefix-cache-evict-policy slru`, a local Host L2 uses
  scan-resistant 2-tier Segmented LRU across write-through and write-back
  while Device L1 and Disk keep pure LRU. A shared L2 pool evicts by LRU only,
  and a rank joined to one refuses `slru`. Newly written Host L2 entries enter
  the Probationary tier (`slru_tier = 0`). A subsequent cache hit
  (`AcquireMatched`, or a Device hit refreshing its Host copy) promotes the
  entry to Protected (`slru_tier = 1`); republishing a key refreshes its Host
  copy at its existing tier. The tier bit lives inside existing `CacheEntry`
  and `EvictionMetadata` padding (keeping both structs' sizes unchanged), and
  SLRU's secondary maps live in an optional per-tier `SlruState` that is null
  under LRU so the LRU hot path stays unchanged (aside from one extra
  `slru_tier` pointer on ranked `HostStateMember` entries). Under SLRU, cached
  Host entries allocate additional map nodes in `SlruState` as needed:
  `host_leaf_order` for closed Host leaves, `disk_clean_host_leaf_order` for
  Disk-backed leaves and streamed non-closed groups (sliding-window or lone
  State groups), `tie_order` when a Disk tier is attached or the group is
  non-closed, and `protected_demotion_order` while an entry is Protected.

  Protected occupancy is capped at 75% of Host L2 capacity (normalized by
  LCM-parent fraction across cached groups sharing the pool). When a promotion
  would exceed the cap, the oldest Protected entry (deepest logical block first
  in O(log N)) demotes back to Probationary at the tier's newest epoch (or
  epoch 0 if its session has already been demoted) so active prefixes age out
  smoothly without delaying ended sessions' eviction.

  Eviction (on segment placement, block placement, Disk-clean Host copies, and
  Disk cleaning and repair scans) sweeps Probationary entries in LRU order
  first—breaking equal-epoch ties by deepest logical block first so 1-shot
  tails leave before prefix roots—before touching Protected entries. Closed
  Host leaf indices store leaves in eviction tie order so strict prefix-tree
  leaf closure streams lazily in O(log N) per evicted leaf even across
  bulk-demoted ranks. Strict Host prefix closure is enforced centrally at
  `HostCache::CacheHostBlock` (refusing to publish any closed or non-closed
  block without complete closed-prefix coverage on its own boundary and every
  ancestor, on Host under write-through or Host/Device under write-back) and
  `CacheEvictor::evictHostEntry` (refusing to evict a closed block while
  non-closed siblings or Host children remain unless Device covers the prefix
  under write-back, or to strip a node's last Host entry while Host children
  remain). L3 reads, Disk reads, and write-back ACKs link their boundaries and
  pin warm resident closed prefixes before publishing in parent-before-child,
  closed-before-non-closed order; out-of-order write-back ACKs whose closed
  prefix waiters have not resolved yet defer Host publication until those
  ancestor stores land. Local write-through stores check the mandatory
  closed-prefix requirement across all rows (closed and non-closed alike),
  plan each boundary's closed blocks together ahead of its non-closed blocks
  in prefix order (rolling back tentative victims and releasing dependency
  pins exclusive to rejected subtrees so independent placements can retry),
  and reuse verified Host closed-prefix coverage across drains by pinning the
  deepest complete resident boundary through acknowledgement. Retraction
  splits under Host SLRU keep post-gap pages in the snapshot pool, and
  retraction write-backs attach closed-prefix pins and in-flight waiters to
  their `InFlightWriteBack` even when only non-closed tickets are copied so
  aborting or finishing a retracted request before its write-back acknowledges
  cannot leave a closed-prefix gap. Disk cleaning under Host SLRU also avoids
  evicting Host-resident Disk copies whose Host SLRU rank is at least as
  urgent as the branch being cleaned so Disk LRU cannot ping-pong against Host
  SLRU.
  No group has a reserved capacity; every freed parent returns to the shared
  pool and can serve either State or history demand.
  Host segment planning uses the same lower bound on removals as Device
  admission. It rechecks capacity after enough removals to close the parent
  shortfall, then checks each restoration. The eviction commit prefetches
  location slots, entries, and removal data in stages. For pools that track
  common entries, it reads paired copies directly from the index.
  Acquiring a paired Host copy for write-back pins its boundary until the
  last external reference is released, just like a Host lookup by key.
  When a mutation callback can change the other tier, eviction counters
  recheck peer residency after removal.
  The boundary tree counts each node's closed-group duplicates as entries
  arrive and leave; whether a page completes the Device prefix is read off
  the counts along its ancestors when a scan needs it, including gaps opened
  or filled by restores.
  Placement follows the indexes' Device access order, merging one epoch
  across closed groups and sorting equal-epoch boundary/location ties.
  It checks duplicate membership, prefix coverage and the bounded sliding
  lookback neighborhood without rebuilding prefixes from their roots, and
  stops once the remaining demand fits. Older duplicates need not be
  enumerated or sorted. Traversal holds no cache blocks and lasts only for
  this plan, so the next placement sees changed ownership and recency.
  These candidates share the segment plan's shadow and restore pass, so an
  unplaced segment or an unneeded duplicate evicts nothing. Their evictions
  count as `HostEvictionStats::duplicate_kv`. Remaining Host victims are whole,
  never in use, and never take or sit right under a page an eviction write-back is still
  bringing, which would otherwise arrive with nothing under it; dead entries
  go first, Host-only cache last. A Device checkpoint can depend on Host
  history, such as a window missing on the Device: no Host checkpoint at that
  boundary does not make those entries dead. Checkpoints on both tiers count
  when deciding whether Host history is still needed. State groups at one
  boundary may also be split across tiers; an incomplete Host portion is
  still useful when the Device holds the other groups. These entries keep
  their ordinary eviction rank. Removing Host State leaves Device checkpoints
  in place, so segment expansion counts checkpoint dependencies on both tiers.
  A same-boundary or deeper Device checkpoint keeps its Host history out of
  that State victim; the ancestor climb also stops before another Device
  checkpoint, including one on a sibling branch. The planner uses the tree's
  existing per-tier counts, subtracting only the Host checkpoints its victims
  take. Host history remains eligible as a separate candidate at its own rank
  when State reclamation alone cannot fund placement. State checkpoints at
  different boundaries do not depend on one another.
  `AcquireHostSegments` documents the victim shapes, ranking and restore pass.
  Host-only checkpoint recency follows its State entries, independently of
  the KV entries at that boundary. A longer prefix hit can traverse those KV
  entries while using only a deeper checkpoint; that traversal must not keep
  the shallower, unused State young. KV-only victims retain KV access recency.
  A history-block pin protects that block, independently of the State at the
  same boundary. If it prevents a whole Host segment from leaving, the planner
  may instead reclaim that boundary's unpinned State groups together. It leaves
  every history block in place, still respects pending write-backs, and restores
  the checkpoint when no placed segment needs its space. An actual State pin
  still protects the whole checkpoint. This changes reclaim eligibility, not
  allocation: State and history continue to share the same LCM pools.
  A deeper Device checkpoint cannot restore State at a shorter boundary.
  Aligned Host checkpoints therefore retain their State LRU rank even when
  a deeper Device checkpoint shares their State access epoch. These page
  boundaries remain useful when a later prompt diverges before the deeper
  frontier. An exact Device copy of the same boundary remains a duplicate.
  For a nonaligned input checkpoint, a deeper Device checkpoint with the
  same State access epoch retains the existing continuation priority: old
  input tails must not crowd out other sessions after the request advances.
  This is a retention choice, not a claim that deeper State restores the
  shorter boundary; it does not reserve capacity for State.
  The continuation check groups Device checkpoints by State access epoch
  once per Host placement, including pinned and partial checkpoints. It
  checks ancestry only for checkpoints sharing the tail's epoch, avoiding
  a scan of unrelated descendant pages for each old tail. The index lasts
  only for that plan; it changes neither eligibility nor victim priority.
  Host State snapshots are collected directly from the indexes before any
  checkpoint is ranked, including its pinned groups. Each State index is
  visited once without sorting or filtering ownership. Ranking reuses their
  location, pin status and access epoch without copying keys or looking up
  the same State again. History entries are inspected only when needed.
  All snapshots expire with the plan; the next placement observes new pins,
  releases and accesses.
  Duplicate-KV planning reads both copies' locations, metadata and pin status
  from the ordered intersection cursor. These snapshots hold no
  block reference and do not update recency, so collecting candidates neither
  changes eviction eligibility nor needs a second lookup for Device metadata.
  Its pin status is valid only until ownership changes; a later plan inspects
  the entries again.
* **The Disk tier (local SSD, `docs/rfcs/0006-disk-tier.md`).** A third
  tier below Host, `CacheTier::kDisk`, with its own `BlockPool` packed like
  the Host (a Disk block id maps to a file offset as a Host id maps to a Host
  pool offset). It requires the write-back policy and excludes L3. Its
  entries hold boundary-tree nodes like the other tiers', so gaps, dead
  entries and checkpoint dependencies are judged across all three: a page
  only the Disk holds is no gap, and a checkpoint is dead only when no tier
  holds the history it needs. Disk feeds only Host -- no admission probe
  reads it. Two transfers run through `DiskTransferManager`:
  * *Cleaning* copies dirty Host entries (those the Disk lacks) to Disk ahead
    of need whenever Host's empty plus legally reclaimable Disk-clean whole
    parents fall below the reserve target (derived from `max_write_host_blocks`
    converted to whole LCM parents). Candidate selection runs through
    `CacheCoordinator::VisitHostCleaningBranches` (`cleaning_planner.h` /
    `cleaning_planner.cpp`), which discovers dirty candidates under both GDS
    and LRU from current residency in their active Host eviction order rather
    than queuing write-back ACKs; `CleaningTicketBuilder`
    (`cleaning_ticket_builder.h` / `cleaning_ticket_builder.cpp`) then turns
    the yielded branches into one transaction, writing each candidate's dirty
    history before State into Disk blocks `DiskCache` places (free capacity,
    then the Disk's LRU through the shared `TierEvictionPlanner`, stopping at
    the first infeasible row so discarded rows never trigger Disk evictions).
    The write holds its Host sources, required Disk prerequisites, and Disk
    destinations until every owner finishes it, then revalidates its
    dependencies and publishes the Disk entries with the Host entries'
    metadata; a Host placement can then drop the Host copy without loss. The
    write-back segment plan (`AcquireHostSegments`) ranks a victim as clean
    only when Disk holds every entry its expansion takes, and counts these
    evictions separately. Block-by-block Host placement also reclaims safe
    Disk-backed copies before ordinary dirty candidates. Cleaning never removes
    a Host entry.
  * *Prefetch* reads a waiting prompt's Disk-only prefix into Host before
    admission: the Disk's keys of the prompt stand in as Host hits for
    `ReserveDiskPrefix` (the Host-suffix rule picks the boundary and the
    keys Host lacks), the request waits in `Prefetching` holding no Device
    pages, and the read publishes all Host entries and the tail hint
    together after every owner succeeds. The request keeps them in its
    Ready hold. A failed read revokes only Disk entries whose rows an owner
    confirmed failed. Replica-wide Disk degradation revokes the Disk index
    while issued tickets retain their blocks until retirement.
  A Disk entry leaves through `CacheEvictor::EvictDiskCachedBlock` (with its
  State siblings), dead-entry collection, the tail cap, a cache clear,
  confirmed per-row read failure, or replica-wide Disk revocation.

  At Disk startup, `disk_settings` checks that the Host tensor is CPU, strided
  and contiguous, has neither the negative nor conjugate bit set, and
  matches the registered address and byte count within its backing storage.
  Mismatched tensor or storage metadata raises `ValueError`. Python exceptions
  raised during inspection propagate to `run_host`, which formats them via
  `HostError::Python` during rank startup. The engine retains the original
  storage through retirement.
* **L3 under flat KV.** Host L2 is one compact pinned byte buffer indexed by
  CacheBlock IDs. D2H ACKs are replica-agreed and publish Host entries without
  waiting for L3. Independent PUT tickets pin resident Host sources at
  dispatch; failure never invalidates a usable L2 entry. A separate GET
  transaction fills Host before Device admission. Runtime workers receive
  immutable CPU byte geometry and no Device buffers or transfer layouts.

  Object keys are
  `{tsl3-<sha256>}_{content_hash}|g{group}|o{page_offset}|r{object_rank}|c0`.
  `object_rank` is the attention-TP rank for replicated groups and the payload
  replica rank (`tp_rank // shard_count`) for cyclic page groups. The literal
  `c0` suffix and `cp_size: 1` namespace field are reserved format fields;
  compatibility is determined by the complete namespace, not these literals.
  Changing its compatibility epoch starts a cold cache.

  The static deployment identity (`storage_deployment_id`) covers the loaded
  target and optional draft checkpoints, packed Host layout, effective HF
  text-config overrides, cache quantization and scale-file bytes, pipeline
  stage, resolved attention backends and KV-producing numerical/parallel
  choices. These include attention-TP, KVP, QCP and linear-attention geometry,
  target/draft compute choices, softmax-skip settings and resolved EAGLE3
  capture layers. The packed-cache signature records target compute dtype and
  field payload geometry; Device arena offsets that depend on GPU capacity
  are excluded. Backend identity includes hybrid full-attention choices and
  MSA's dense sub-backend. Matching layout alone does not prove that two
  producers compute compatible KV.

  Checkpoint identity follows the bytes the loader selects. An immutable
  revision or a validated Hugging Face hub snapshot identifies a checkpoint;
  an unpinned/local checkpoint is fingerprinted from selected weights,
  metadata and local Python modules. An inherited config `_commit_hash` or a
  directory merely named `snapshots/<hex>` is not sufficient. Fingerprinting
  follows imported package directories and symlinks with cycle detection.
  It respects `--load-format`: rank-local `sharded_state` digests are agreed
  across the explicit replica CPU group, `npcache` includes the NumPy files
  actually loaded, and Mistral includes its shard index. `extensible` includes
  the YAML definition, its imported definition module and transitive local
  helpers, even when the weights reside in an immutable hub snapshot. The
  definition path uses the loader's process-working-directory resolution.

  `L3_RUNTIME_COMPAT` is the explicit compatibility epoch for built-in model,
  positional-encoding or kernel changes that alter KV without changing the
  checkpoint, layout or recorded producer choices. A git SHA would split
  caches on unrelated changes; a package version may stay unchanged across
  KV-affecting edits. Static facts are captured once. The namespace
  (`ts-l3`'s `key_prefix`) combines their digest with explicit target/draft
  weight versions, without re-reading mutable launch options or checkpoint
  files on version updates.
  Use resolved `mapping.attn.tp_size`, not `--attn-tp-size` alone: different TP
  widths can have identical per-rank packed geometry while assigning different
  heads to a rank.

  Host eviction leaves remote objects intact. Cross-instance reuse uses
  asynchronous query/GET/PUT tickets. The scheduler applies temporary query
  hints through the group matchers, including sparse State checkpoints, and
  reserves Host destinations before Device admission. After a GET retires on
  every owner, only rows with all-owner full-length success are published.
  Ordinary matching chooses the usable boundary after partial results. A
  query hit is not a lease; the object can disappear before GET. Local Host
  publication likewise does not prove remote existence. C++ owns waiting and
  Ready holds, soft deadlines and pressure admission.

  A full clear or weight update first agrees flush intent across attention DP,
  then probes non-storage ownership across cache-owning ranks and DP. Protected
  Device/PD/tier transfers, suspended images and unrelated pins still refuse
  clear. Without storage, the ordinary indexed-cache clear rules remain intact.
  Healthy storage preparation checks indexed owners while discounting known
  Host and Disk transfer references. `HeldDiskBlockRefs` identifies the
  indexed Disk sources and cleaning dependencies that
  `CacheIsClearableAfterStorageDrain` can allow to drain. An unrelated pin
  still refuses the flush. Exact physical reference-count and occupied-slot
  coverage checks also apply when retaining recovery or old retained
  references require local invalidation.
  Healthy outstanding L3 work gets the configured
  `async.clear_cache_drain_timeout_ms` budget (default 500 ms) to retire through
  normal control rounds. A healthy drained active namespace takes the strict
  path: synchronous remote purge succeeds on every rank before local indexes
  are cleared. A failed preflight or purge prevents local clearing on that path.
  The administrative purge is not bounded by the preparation or drain budgets.

  An unsafe active namespace or exhausted healthy-drain budget takes retaining
  clear instead. It detaches old storage tickets, invalidates the local indexes
  and switches subsequent L3 work to a fresh agreed generation without remote
  purge. The final clear still refuses pinned Disk entries. Retaining clear
  also requires every occupied Disk slot to be indexed, then invalidates those
  entries along with the other tiers. Old Host references and registration
  remain held until actual native retirement. Retained tickets consume Host and global
  operation credits, while remaining capacity supports L2, L3 and recomputation.
  Even a merely slow healthy operation can cause this conservative private
  generation when its budget expires; the timeout does not prove native failure.

  `CanPrepareStorageClear` refuses a flush with quarantined Disk work.
  The forward reload drain checks `StorageNonStorageClearable` so it can
  finish draining other transfers, report the flush refusal, and reopen
  admission while the quarantined ticket keeps its buffers.

  The frontend combines every DP worker's reply. Independent Prefill services
  sharing an original namespace are outside that agreement: recovery generations
  can split cross-instance sharing until a genuinely different immutable weight
  version restores its shared prefix. A fleet-wide clear or common recovery
  generation needs coordination beyond the engine's rank agreement. Historical
  `l3_io_quarantined` tracks memory still unsafe to deregister; current
  `l3_io_blocked` tracks the active namespace needing isolation, not that history
  or backend cooldown. See the asynchronous L3 observability contract for alert
  interpretation.

  With L3 enabled, a weight update requires an explicit `weight_version` and
  successful flush before the GPU load. Automatic per-process version labels
  could collide across independent checkpoints. The new prefix is published
  only after a successful load, and the Engine facade records that version in
  `server_args`. The metadata-only `/update_weight_version` endpoint rejects
  updates because it cannot coordinate worker namespaces or cache clearing.
  See [asynchronous L3](async-l3-cache.md) for ownership and retirement, and
  [server configuration](../configuration/cache-tiers.md#host-l2-and-mooncake-store-l3)
  for deployment settings.
* **Reclamation and lifecycle.** `ReclaimExpired`, `Free`,
  `ClearDeviceCache`/`ClearCache`, and `EstimateReleasableCapacity` for
  ranking retraction (preemption) victims. Device and Host evictions are
  counted by reason (`DeviceEvictionStats`, `HostEvictionStats` in
  `cache_evictor.h`); the counts are accounting only and never change
  what is evicted. Under the write-back policy (`write_back_evictions`) the
  coordinator also collects *dead prefix entries* on both tiers, entries no
  probe can resume from any more: everything under a page no checkpoint
  boundary is left under on either tier (with State groups), a tail whose
  hint the per-prior cap dropped, and everything at and under a *gap* — a
  page no prefix-closed group holds on either tier, whatever State entries
  or successors it keeps: a prefix-closed group cannot cross it, so not
  even the page's own checkpoints resume. Nothing is dead while an eviction
  write-back is bringing it to the Host. Eviction queues candidates as it goes
  (and a write-back's settlement every boundary it did not publish), and
  `CollectDeadEntries`, once per plan after the build and the write-back drain,
  judges each again by the state it finds (a live request may have published a
  checkpoint under it since), then evicts the dead subtree on both tiers,
  deepest boundary first (`DeviceEvictionStats::dead_entry_collection`); nothing
  a live request's table holds is taken, and what is in use, or has a store
  still on its way into it, waits for a later plan. `ClearDeviceCache` writes
  nothing back and empties the queue: a Device-only clear loses what only the
  Device holds and never collects Host L2. Host placement's dead class
  (`AcquireHostSegments`, above) also considers checkpoint boundaries on both
  tiers: history needed by a Device checkpoint retains its ordinary eviction
  rank even when no Host checkpoint remains below it.
* **Mutation reporting.** `SetCacheMutationSink` reports per-group Device
  insertions and removals. The boundary tree reports Host and Disk changes
  through `CacheMutation::kLowerTierResidency` and tracks auxiliary Device
  rows needed by hybrid routes. The
  scheduler folds these notifications into one prefix event per medium and
  keeps the token descriptor and publication state for each boundary.

  `RefreshBoundaryRoutes` caches each page's local residency, cumulative
  Device prefix, and last missing blocks for recovery suffixes and sinks.
  Each new page extends its parent's coverage without walking the prefix.
  A Device gap inside a sliding window can require scanning the overlapping
  window pages. The coordinator refreshes affected subtrees and maintains
  the count of children with RAM and Disk routes. During subtree traversal,
  each refreshed full-page boundary compares its propagated downward summary
  (`full_chain`, `boundary_tokens`, `dev_prefix`, `last_missing`, and
  `sink_last_missing_{host,disk}`) and effective three-tier
  `CoverageBits(local_mask)` in place against its previous summary; traversal
  prunes untouched children and descends only while the downward summary
  changed (or on a full rebuild, tail, or first refresh) or an SWA group's
  effective tier coverage changed such that its lookback bound
  (`boundary_tokens + max(0, sliding_window - 1)`) reaches past the node
  (descending only into children with `boundary_tokens` below that bound).
  Per-coordinator refresh scratch buffers are reused across rounds.
  A State-only residency change refreshes its endpoint with the
  cached history coverage. Aggregate route changes propagate to parents
  only while the aggregate changes. With fixed group geometry and window
  sizes, sequential decode appends take constant route work per page.
  A change to Disk availability rebuilds the forest. Bulk Disk invalidation
  also clears aggregate Disk checkpoint counts in one pass.

  A route uses a shared Device prefix across the required KV groups. Its RAM
  suffix requires Host rows. Disk prefetch can fill that suffix from the
  union of Host and Disk, including a history page with blocks spread across
  both tiers. At the endpoint each State group can use its aligned checkpoint
  on Device or Host for a RAM route, and on Device, Host, or Disk for a Disk
  route. Interior history can support a longer recoverable endpoint.
  `KvEventPrefixView::ApplyMutations` applies final residency for the whole
  batch, then starts at the mutated boundaries. It visits unchanged
  descendants when their parent's visibility or visible depth changes.
  A decode append takes constant projection work per page. Device publication
  requires a Device parent.
  Host and Disk publication accept a parent visible on any tier, so an
  ancestor can lead to a suffix on another tier. The projection withdraws
  descendants that lose their parent chain and republishes them when it
  returns. Actual prefix admission checks every required group.
  KV events require a Full/history group: State-only, SWA-only and State + SWA
  layouts must disable events. No structural ancestors are synthesized.
  Descriptors survive while any Device, Host, or Disk entry or pending Host
  store remains, including auxiliary entries excluded from routing; a Host block
  for a boundary with no descriptor (an L3 read) publishes nothing. Host
  eviction retains all-group residency checks. Nothing is decided
  mid-`Admit`, so one admission may evict a boundary's last cached copy and
  then store the request's own copy without any ordering hazard.
  The scheduler and routing view share immutable boundary descriptors. A drain
  reads current residency once, then the routing view computes net visibility
  changes and orders them once: removals child-first, stores parent-first.
  Its output is an owned `KvEventBatch` with contiguous scalar/token/hash
  columns and offsets. It holds no request, cache block, or descriptor reference,
  so the cache can change or be cleared while an earlier batch is being encoded.
  The Rust engine moves this snapshot across the bridge; Python's existing list
  API materializes event objects from the same snapshot at its boundary.
  Admission may pre-hash prompt pages beyond the computed prefix. An early
  junction or retraction tail uses the parent hash at its published frontier,
  even when the request's hash memo already contains later pages.
Replica-agreed D2H ACKs publish Host entries and release Device sources
without waiting for L3. Backup candidates are nonowning; PUT dispatch pins
resident Host sources until all cache owners report native retirement.

`MakeCoordinator` is the factory: one `CacheGroup` per `CacheGroupSpec`
(group_id = index), all sharing one scheduler-level `prefix_granularity`
while each manager may use a smaller cache-page token count.
`enable_l3_storage` is explicit; ordinary Device/Host matching does not
claim remote objects as resident data.

### `AdmissionPlanner` (`admission_planner.h`, internal to the coordinator)

`AdmissionPlanner` computes block demands and copy-in reservations from
an immutable request view. If the demand already fits, admission skips
victim selection. Otherwise it checks a capacity bound, then passes the
demand, protected hits and request releases to `DeviceEvictionPlanner`
(`device_eviction_planner.h`). Watermark maintenance calls the same
eviction planner directly with a reserve demand and no request releases.
Each attempt has its own `DeviceEvictionSelection` for shadow occupancy,
selected sets and traversal state. Planning leaves the pool unchanged.
Both callers record the pins discovered during the scan after planning
and before committing any victims, including when the search failed.

The algorithm: first check whether existing local holes plus
empty parents fit with zero eviction. Before selecting victims, a relaxed
capacity bound may reject an impossible admission. It overestimates removable
cache entries and credits this step's releasable State input and newly expired
window slots, never the live history or State output. Expired slots may still
be shared or null. The bound ignores bucket and segment constraints.
Ranked Device eviction counts unpinned entries for this bound only when
peer sharing is off. Peer-enabled schedulers keep the available-order
bound. During a ranked scan they use the unpinned count only to decide
whether to reuse subtree pins. If even evicting every unpinned entry
would leave too little space, the usual scan runs while the request waits
for a release. This matters because the fused no-progress limit counts
empty plans.
The bound counts the allocator's unreclaimed expired-slot range; the full
pass filters that same range by ownership. State inputs use the same
release-eligibility check in both passes, so the bound cannot fall below the
actual request-reclaim candidates through a separate retention calculation.
Existing holes in bound parents do not supply another group with parents:
the bound caps each group's returned parents by its removable slots divided
by its smallest occupied parent. The pool's existing occupancy order supplies
that minimum; holes are still optimistically allowed to line up.
Only failure under that optimistic capacity
rejects early; otherwise the ordinary planner selects eviction candidates
until the plan fits. Before inspecting segment trees, a second relaxed check
releases the actual request-reclaimable slots and available cache entries into
temporary occupancy, preserving parent and bucket placement while ignoring
segment restrictions. It stops as soon as placement fits; when even all such
releases fail, no victim order can make space. It reads the same ordered
available-entry index as selection, not the live cache, and never commits
these tentative releases. Selection may replay a bounded prefix of the epochs
this pre-scan read instead of reading them again. A replayed epoch owns only
the policy metadata selection ranks by, never blocks or session owners, dies
with the planner, and is filtered, aged and sorted like an epoch read live.
After a replay, selection resumes the index by key past the last replayed
epoch. A demand short by n parents cannot fit before n more blocks leave, as
one release closes at most one parent of the shortfall
(`ShadowOccupancy::ParentShortfall`), so the pre-scan and selection ask the
fit again only after that many releases.
The bounds read current ownership on every attempt, so a
released pin can fund the next retry. Request-reclaimable candidates are collected and sorted
once; each cache group loads and sorts one epoch of eligible candidates at a
time, skipping epochs whose entries are all protected or already listed for
request reclaim. The groups' unread epochs are merged by access time before
inspecting block owners: a newer epoch, even if every entry is pinned, is not
scanned to select an older candidate from another group. Complete equal epochs
still participate in every policy tie-break. Selection compares the next candidate from each group with
the next request-reclaimable candidate using one policy: LRU access epoch (a
aged State checkpoint at its retention rank), then tier (uncached request-only block → probationary boundary → established
boundary → suffix of a closed prefix). Each candidate expands into a
*victim set* that is selected, restored and evicted whole. Finally, walk the
selected sets in reverse and restore every set that is not strictly required,
yielding a minimal eviction plan in `victims`. `Admit` and `Restore` evict set
by set, oldest first. The admitted request's own released slots (Admit only; a
restore rebuilds empty tables) and a superseded input, which ranks at epoch 0
with the uncached blocks, count as `DeviceEvictionStats::request_reclaim`;
under the write-back policy cached members are recorded as one segment for the
plan's write-back drain, including reusable released inputs. Superseded inputs
remain excluded. `request_reclaim_for_write_back` counts the reclaimed entries
considered by that drain, so its outcomes reconcile with eviction counts.
Proactive evictions count separately under `device_evictions.watermark`
and contribute to the same write-back outcomes.
The shadow occupancy is a class of its own
(`ShadowOccupancy`, `shadow_occupancy.h`) over one pool — holes per bucket,
empty parents, the occupants left in each parent a victim leaves — with the
pool's own fit formula, so a planner on any pool the coordinator registered
its groups in tries victims the same way. Both Host plans fit on it over Host
L2: the segment plan (`AcquireHostSegments`) and the boundary plan
(`NumHostBoundariesThatFit`, `AcquireHostBoundaries`).

`CacheEvictionPlan` (`eviction_plan.h`) shares shadow capacity, selection until
demand fits and reverse minimization between Device admission and both Host
block-placement entry points. Its `Remove` and `Restore` operations change
only capacity state; minimization consumes and returns the victim list.
Callers construct and own the `CacheEvictionCandidates` traversal directly;
the plan has no separate candidate-initialization phase. Each `Next` call
receives the sorted request releases, protected and request-reclaim locations,
and a predicate over the currently selected blocks. A checkpoint becomes
incomplete when any of its State entries on that tier is selected; the cursor
derives that from the index and the predicate when it rechecks an aged rank.
There is no separate checkpoint-removal counter to update or undo. The
traversal retains its cursor positions, but no references to these inputs.
Group-scan statistics count cursors that have loaded an epoch for selection;
pre-scan snapshots alone do not increase that count.
Device admission passes the same traversal through the feasibility pre-scan
and victim selection so the retained epochs are reused. The cursor merges
request releases with cache candidates and reads only the access epochs needed, with
the same boundary-tier/position ordering on both tiers; the aged
checkpoints at the retention cutoff come from `CheckpointTree`, one distance
at a time. The caller defines
which blocks leave together: Device segments and request releases, or Host
State cascades. Host segment write-back retains its copy-aware ordering and
cross-tier checkpoint dependencies; its fallback boundary placement uses the
shared planner.

A victim set is the candidate block alone unless the coordinator evicts by
*segments* (`write_back_evictions`, the Host write-back policy). Then the set
follows the `BoundaryTree`, so eviction keeps the Device's coverage closed
from the root — no Device page outlives its parent — and what leaves is a
checkpoint boundary with the pages only it depends on, which can be written
back. A restore can open that coverage: it republishes the slots it copies
back from Host L2 entries, but a slot the image kept in the snapshot pool
carries no key and stays the resumed request's own, so a page the image found
on the Host already can return to the index below ancestors the pool kept.
The walk skips what the Device does not hold, so such a page does not leave
with the pages above it; it leaves later as a segment of its own, costing
Device room and hits, never correctness. The victim sets:

* a request's released slots take the other released slots at their hash
  (and, at a tail, the tail's other unpinned blocks); a sliding window's block,
  or a block with no tree node, leaves alone;
* a page or checkpoint more than one Device checkpoint boundary depends on is a
  shared page: its checkpoint (a *nested* checkpoint) leaves alone with every
  State group's at its hash, its other blocks wait for the last checkpoint
  boundary under them (below);
* otherwise the set is a *segment*: from the candidate's boundary, climb while
  the Device holds the parent, it serves no other Device checkpoint boundary and
  none of its blocks is in use, a prefix hit this admission keeps, or a released
  slot; then take every Device block of that subtree, deepest boundary first and
  a boundary's checkpoints before its other blocks. A block under the
  candidate's own boundary counts as a stranded suffix
  (`DeviceEvictionStats::stranded_suffix`). One block in use anywhere in the
  subtree passes the whole set over, never a part of it; a branch of the
  subtree without such a block may still leave as a set of its own, and only
  the block-by-block pass below takes part of it.
  Inspection stops at the first unavailable member. Only candidates at the
  chosen boundary and the pages climbed above it are marked as that failed
  set; unread descendants and sibling branches remain eligible. These marks
  last for the plan alone, so a later owner release permits a new attempt.
  The walk and failure marking reuse the candidate's and climbed ancestors'
  entry snapshots; these remain valid throughout the read-only plan.

The climb reads the real checkpoint-boundary counts, not the shadow's, so two
sibling segments chosen in one plan leave their shared pages on the Device for
later. Only when the candidates run out before the demand fits are the shared
pages tried again, oldest first, counting just the checkpoint boundaries no
selected set takes whole: a page only leaving checkpoint boundaries depend on
then leaves with everything under it, so shared pages never stall an admission
that the segments under them, taken whole, would fund. A set that contains an
earlier one takes it in whole, each block keeping the reason it was chosen for;
sets of one plan are therefore disjoint, and the restore pass returns or keeps
each one whole.

When the shared pages leave the demand unmet as well, an admission whose
request no other one holds pages beside (`LoneRequestAdmission::Admit`, which the
scheduler calls once such a request's `Admit` failed) takes the candidates
the segment rules passed over again, block by block. The ordinary admission
planner uses `LoneRequestEvictionPlanner` for this retry. Compaction uses
the same block expansion and checks its dense layout with `LoneRequestPlanner`
(`coordinator/lone_request_admission.cpp`). Block by block, a checkpoint leaves
alone with every State group's at its hash, as a nested one does — at a tail
its eviction also takes the tail's other unpinned blocks, the KV block
included, which the plan does not count; a page leaves with the blocks of its
boundary that can leave (none in use, a prefix hit this admission keeps or a
released slot of the request) and everything the Device holds under it,
climbing nowhere, so the coverage stays closed (a boundary that keeps a block
that cannot leave stays on the Device). Each such set is recorded and written
back like a segment, a block no probe could resume from dropped. Only the
last variant of an admission evicts so: what it may drop — an in-forward
State checkpoint's block (`scheduler.md` §1.2) — is dropped first and never
pays for such an eviction. Waiting would never
fund such an admission: the blocks in use are its own, as when it resumed
from a checkpoint whose segment holds the pages under it (`scheduler.md`
§1.4). Beside another page holder it
waits for that holder's release instead, even where write-through, which
evicts block by block, could fund it at once; and a restore, which falls back
to claiming nothing (below), never takes blocks this way.

Nor does the pass always fund it: eviction frees a parent only when the
request holds nothing in it, and hole-first placement ("Virtual block
placement" below) can have put the request's blocks of a packed group one
per parent beside cached pages, or spread the prefix hit its first
admission takes so. The last means is then to move the
request's own blocks into fewer parents,
`LoneRequestAdmission::Compact`, and the caller retries the
admission once in the plan build; which blocks move, how (a re-placement,
a same-bucket copy, an index entry following its copy by
`PrefixCacheIndex::Relocate`) and which stay are `scheduler.md` §1.4's
rules. The lone planner lends the compaction two views: `DenseLayoutParents`,
the parents a dense layout of the request's blocks plus the demand (its
copy-in pairs counted) needs,
counted on the planner's own capacity view, which gates the whole step (a
dense layout that does not fit is the bound's own shortfall, not
fragmentation), and `PlanBlockAlone`, the block-by-block expansion of the
one cache entry at a slot a block moves into, evicted as this pass would
evict it (`DeviceEvictionStats::compaction`; recorded as a segment under
write-back) -- never an entry the admission keeps, which the pass's
candidate filter excludes too: a page, tail block or State checkpoint the
probe hit (in a packed group a page or tail block nothing else pins
may be relocated instead, with its entry), a restore's claim, or a
slot the retry reclaims as the request's own. An entry evicted so takes
along what it always does (a tail's companions in the other groups, a
page's State checkpoints), and that cascade does not consult the
planner, so the compaction holds every Device block the probe hit -- in
every group, and on the D role each State group's checkpoint at the
prompt end -- until it returns: a slot the probe leaves a hole (the D
role's partial tail block, the prompt's last page past its bound) may be
cleared, and the held hits stay for the retry. The same expansion
judges a parent before its blocks leave: each occupant beside them
must be one it takes or a slot the retry reclaims, else the parent
stays bound whatever leaves it and is not vacated. Nothing else is
evicted by the compaction: the cache left in the vacated parents is the
retry's to take, now by whole parents.

A restore of a retracted request (`scheduler.md` §4) protects the blocks it
claims like prefix hits. Under segment eviction a set holding one never
leaves, so the claims can pin the only cache there is to evict: the
request's own pages above a page it claims, or its own checkpoint beside
one. Alone, the claims can also bind more parents than a dense layout of
the image -- claimed pages one per parent beside cached ones -- with no
release to wait for. When they leave no plan in either case, the restore
plans again claiming nothing (`Restore` under write-back, `LoneRequestAdmission::Restore`
alone); every imaged slot is a fresh copy, and the
request's own cache leaves like any other.

Each cache group uses a non-owning cursor over its tier's eviction index.
It advances continuously, skips fully pinned epochs, and returns complete
epochs for policy ordering. Cursors exist only during one read-only planning
pass: their index and pool must remain alive, and entries must not be inserted,
erased, or re-keyed during traversal. Commit-time index mutations happen after
the planner is destroyed. A full traversal costs O(N), including pinned entries,
without a separate tree lookup per epoch.

## The cache pipeline: layers → group → pack → bind

Every model family's cache is built by the same four-stage pipeline, and the
stage names are the vocabulary:

```
layers ──group──▶ groups ──pack──▶ CacheLayout ──bind──▶ CacheMemoryPlan
```

* **layers** — the family's layer vocabulary: a `layer_types` label and a
  `group_ids` assignment per layer, target layers then draft layers. The
  labels are the *storage* vocabulary (`AttnConfig`'s `cache_layer_types`,
  resolved once by `configs/base.py:resolve_cache_layer_types`), never the
  checkpoint's compute labels: a label names what the scheduler retains, and
  a layer's compute mask is a separate contract (see *Storage vs.
  visibility* below).
* **`group`** (`recipes/spec.py`) walks those layers **once** and returns
  `(CacheGroupSpec, fields)` pairs — one per distinct group. The pairing is
  the point: a group id is spelled exactly once, in its spec, next to the
  fields that deposit bytes in it.
* **`pack`** (`recipes/plan.py`) decides how one physical parent is laid out:
  plane sizes, per-field offsets and page strides, and how many of each
  group's CacheBlocks share a parent (`cache_blocks_per_lcm_block`). The
  result, `CacheLayout`, is **capacity-independent** — it describes one
  parent, not an allocation. A parent's bytes are exactly its planes': each
  plane is already a multiple of every tenant's packing, so the parent is not
  rounded up again to the LCM of all the packings, which only added bytes no
  field addresses.
* **`bind`** (`CacheLayout.bind(num_lcm_blocks)`) multiplies that parent out
  by a count and yields the `CacheMemoryPlan` the arena allocates from and
  the PD wire carries.

Cache-layer counts come from the recipe's `layer_types` and `num_draft_layers`,
before capacity is bound, and are published by `CacheSetup`: target cache layers
first, then independent draft cache layers. PP construction gives these values explicit `*_cache_layers` local
names; a drafter that shares target cache contributes no independent cache
layers. Neither count means captured target taps or draft execution depth.

`distributed/pp_stage.py::pp_stage_windows` owns the target execution-window
calculation, shared by pipeline stages, model construction, and PD topology.
The model/cache construction boundary maps those execution windows to explicit
`target_cache_windows` with `pp_stage_cache_windows`: both ends of every
window scale by the model's attention instances per decoder layer
(`ModelProfile.attention_instances_per_layer`; one for K3 and V4.1, which
declare no profile, two for LongCat's paired layer), so a block's cache layers
stay with the stage that executes it. `CacheLayerOwnership` then adds the
final stage's draft cache window. Cache ownership consumes cache-ID windows;
execution partitioning belongs to the distributed layer, and non-PP ownership
covers the complete cache namespace without any per-block arithmetic. Resident
windows, transfer filtering, and producer-field groups all use cache-layer IDs;
PD consumes the resulting `cache_fields_by_stage` and never recomputes windows
from layer counts.
Cache construction resolves ownership into explicit field IDs once:
`cache_fields_by_stage` describes residency, and `producer_fields_by_step`
describes the local readiness barriers. These sets cover resident fields
exactly once. A readiness barrier must follow the final write to every field
it names. Hybrid backends propagate the producer counter to both attention
children: state implementations may use it to publish staged prefill state
before the wrapper records the step. Children dispatched through the wrapper's
`forward` must not increment the same counter again, including decode dispatch
with `record_kv_cache=True`. PD never derives placement from target/draft
identities, execution-layer counts or contiguous layer windows. Noncontiguous
field sets are valid. The bootstrap wire carries `cache_fields_by_stage`; all prefill
ranks must register the same complete placement and logical field plan.
Old bootstrap peers without explicit placement must be upgraded together.

`create_attn_components` returns a frozen `AttentionBuild` naming target and
draft backends/pools, cache storage, field placement, readiness, and optional
`logical_plan`. The complete logical plan is retained when PP narrows the
physical arena. The builder passes these values explicitly to PD; none are
attached to the event loop or added to the allocation owner after construction.

MSA's dense and sparse routers bind the same cache pool. The model's MSA
component owns that cache description; the dense router receives an MHA
compute configuration with the shared head geometry and its dense options.
Changing that compute view never allocates a second cache or changes the
model's storage family.

`CacheRecipe` (`recipes/base.py`) is a template method: `setup_for_layers()` is
the one place the four stages appear in order. `setup()` delegates to it with
the complete layer window and a standalone capacity validator. A family fills in uniformly named
seams — `layer_types`, `group_ids`, `fields_for_layer`, `prefix_granularity`,
`alignment`, `max_padding_fraction`, `packing`, `check_layout`,
`select_num_lcm_blocks`, `token_capacity`, `parents_needed`, `workspace_bytes`,
`pool_options`, `verify_scratch_in_pool`.
The last answers whether speculative verify stages its scratch in the bound
pool; a CUDA-graph memory probe arena then keeps the serving concurrency.
`groups()` itself is a seam for the two families whose groups are not
per-layer (Inkling appends conv columns; V4.1 declares each group
whole). No family restates the order of the stages, and `_RECIPES`
(`recipes/setup.py`) is the single family → recipe map.

Automatic packing uses powers of two to avoid excessive LCM padding;
exact page-stride constraints and explicit recipe packing take precedence.

**Startup layout log.** After capacity agreement and PP narrowing, the runtime
logs the bound `CacheRecipe` layout at INFO (probe builds use DEBUG). The ASCII
matrix uses group names as columns and resident planes as rows. Column headers
show physical blocks per parent (`packing`) and usable physical block counts;
cells show field IDs, shapes, dtypes and byte ranges within one child stride.
Packing repeats that stride within a plane. Plane rows also give bytes per
parent and the plane's offset in the logical arena. Offloaded storage can map
that arena onto both Device and Host regions; `layout_arena` is not a device
allocation measurement.

Padding includes alignment gaps between fields and trailing stride space,
counted once per occupied plane. A hole is an entire plane unused by that
group. Per-parent totals report payload, padding, holes, their sum (`unused`),
and payload utilization. Each column describes a fully packed parent bound to
that group, so columns must not be added together and unused bytes do not
measure live allocator fragmentation. Arena bytes include the reserved null
parent; usable parent and block counts exclude it. PP retains full shared
planes, so space used only by a different stage appears as padding or holes
in the local report.

**Resident capacity before bind.** A PP owner projects the complete layout to
the planes required by its fields. Whole retained planes, including padding
and shared fields, determine the local bytes per parent. The runtime subtracts
the recipe's fixed workspace, reserves the null parent, and agrees on the
smallest parent limit across the existing world group. Only then does
`select_num_lcm_blocks(layout, max_lcm_blocks=...)` apply model/token limits.
Families do not recalculate memory budgets in that seam. Existing plugins
overriding `num_lcm_blocks` must migrate; the builder rejects that override
instead of silently ignoring it.

The full layout is bound once at the final capacity, so packing, group IDs,
global field IDs and the PD contract remain common. PP subsequently narrows
physical allocation as before, without changing that capacity. A stage with
fewer planes can leave memory unused because another stage limits the shared
capacity. Fixed workspaces are charged once; they do not shrink automatically
with the number of local layers. Offload retains its host-history and fixed
hot-pool constraints and requires a complete field policy. PP budgets offload
hash workspace using the device on which the stage allocates its arena.

The agreement callback is supplied by the runtime, keeping recipe tests free
of process-group dependencies. A local budget error is collected before any
rank raises, so peers do not hang in a capacity collective. Probe pools agree
on the largest required working set, not the smallest memory-derived limit;
zero-budget geometry probes keep their existing demand-sized behavior. Final
rebind repeats resident sizing under the graph-adjusted budget.

The startup allocator uses the resolved target verify width to reserve
verification workspace. Ordinary decode has width one even when the launch
arguments include a draft width.

Backends report recipe-reserved workspace through `fixed_workspace_bytes()`.
Stateless leaves report zero. Composites sum their children and any owned allocations.

Ordinary recipes pin one CacheBlock per group in each parent, so a group's
stride does not shrink with its layer count or cache dtype. For example,
equal-sized layers split into groups of one and four need a padding fraction
of `3.0` for the smaller group. The recipe therefore opts out of the padding
ratio limit through `max_padding_fraction`; the common packer still validates
field geometry, strides and block-size limits, and the profiled byte budget
still bounds capacity. Grouping, packing, and allocation are unchanged.

Qwen3.5 and Qwen3.8 keep one full-history group for target and draft K/V.
They distribute state layers round-robin across checkpoint groups. In the
plane-based layout, each group holds as many SSM states as there are K/V
fields in the target and byte-matching draft layers (`recipes/qwen35.py`).
Nemotron-H's Mamba2 runs are four or five layers long, so its recipe splits
the attention layers into two KV groups and balances their segment-based
planes against the SSM states (`recipes/mamba2.py`). The convolution planes
account for about 1.5% padding in Nemotron-3 Super's KV pages.

The Qwen4-Exp plane-based recipe also reuses attention planes for PLE and QSA groups. A parent
belongs to one cache group at a time, so these groups do not need separate
planes reserved in every attention or recurrent-state parent. Compressed QSA
keeps its exact page stride; PLE and recent QSA state consume the explicit
strides chosen by the common packer. PLE layers on planes of different widths
get different strides, so PLE copies each layer's state at its own stride.
Groups whose fields do not fit the widest decoder field of each plane, or whose
exact strides require inconsistent packing ratios, retain separate planes. A
group wider than one K page also retains separate planes when sharing would
make one of the engine's pipeline stages hold more bytes: a stage allocates
every plane its layers' fields touch, so a field on a plane that no other layer
of its stage uses costs that stage the whole plane.

Qwen decoders use FlatKV by default and require uniform K/V head geometry
within each compute view. The ordinary MHA recipe derives the target and
draft layout from the target model. Each stage packs its own fields, including
the independent draft fields on the last stage. All stages use the same group
packing, block IDs, and agreed parent count. Capacity accounts for the local
plane bytes and the int32 address limits of all stages. Qwen3 keeps the
ordinary one-block packing for full-history and sliding-window groups.
Qwen3.5 derives its GDN checkpoint groups from the target and draft layer
counts so P/D peers with different attention TP sizes share the same groups.
Qwen4-Exp combines all GDN layers in one state group with each layer's SSM
and convolution fields together.
Qwen3.8-Flash-Next has five groups: full attention, GDN state, PLE, compressed
QSA and recent QSA. Qwen4-Exp's plane-based layout uses the original GDN
grouping.
Each FP4 FlatKV head row packs its E2M1 payload followed by its E4M3 scales.
The row has a single atom-page ID for the payload and scales. The plane-based
layout uses token-major K scales and a `v_scale_interleaved` field with four
consecutive V scale rows per group. The physical field layout determines the
Host and L3 cache identity. The K/V byte totals include the FP4 scales in
either layout, and the arena accounts for GDN state storage.

Dense MXFP8 attention with 128-wide heads stores K/V on the shared plane and
the interleaved scales on a separate scale plane on the same stage. The
scale plane's per-block stride is smaller by the ratio of the K/V payload to
its scales. The dense scale view and the K/V view therefore use the same atom
page IDs. QSA sparse attention requires a K/V format its sparse reader supports.

The recipe derives packing from the fields on each plane. On each stage
with K/V, the largest local block rounded to a whole aligned K/V block
bounds the K/V count. These stages use the smallest of those counts.
The packer sizes each plane for that count and a block of each other
resident group. Each side group then packs as many blocks as fit on all
of its owning stages at those plane sizes. A group confined to one stage,
such as PLE in Qwen3.8-Flash-Next PP2, takes its count from that plane
alone. A parent still belongs to one group at a time.

The `flatkv_atoms` plane ID (with a stage suffix under PP) selects
contiguous atom views for full-history K/V, paged MHA windows, and compressed
QSA. State, PLE and recent QSA retain scheduler IDs and explicit strides.
Native byte-page layouts such as DeepSeek V4.1 keep their `flatkv` plane and
explicit page strides. Padded K/V on ordinary planes retains page-indexed views
and ordinary kernel-subpage translation.

For a full-history field page stride `S`, kernel page payload `B`, and
scheduler block `b` containing kernel subpage `j`, the router emits atom page
`b * (S / B) + j`, while each field's contiguous view starts at its block-0
address. The address is therefore `base + b * S + j * B`, exactly the original
strided address. `S` must be divisible by the native field-page payload;
tightly packed fields reduce to the ordinary `b * r + j` mapping. Compressed
QSA uses its native compressed rows when building its atom view, while its
locations retain their raw-token units. The same atom tables drive reads
and write locations. The fused decode refresh uses the physical multiplier
for both outputs, separately from the logical subpage count. GDN kernels
selected for padded state pages must declare
`strided_state` support and address input and output pools with their own
runtime page strides.

Before building a group's kernel tables, the memory plan checks that the
largest translated atom-page ID fits signed int32 and the largest token
write slot fits signed int64. The bounds include the null page, physical
field stride, kernel subpages and virtual owners. The router publishes int64
token write slots for every group; cache recipes and PD peers share the same
page geometry regardless of local write buffers. DSA selection and the
paged MLA prefill planners also flatten the virtual table into int32
read indices; binding checks that limit for the group served by each leaf.
V4.1 separately checks the 64-row SWA and global pages its readers use.

Qwen4-Exp FlatKV also bounds parent capacity by the atom-page IDs each target
and draft view can address. The sparse QSA reader has a separate signed int32
limit on its selected full-KV rows. The binder checks that read limit for
the QSA view.

L3 compatibility follows the cache layout signature, including field strides,
payloads and group packing.

A single plane removes plane-specific holes when a parent belongs to a
smaller group. It does not compress useful KV data: when the ordinary layout
already fills a full-attention parent, its KV payload per token is unchanged.
Parent rounding, the reserved null parent and the live mix of groups determine
the resulting allocation and request capacity.

For Qwen3.8-Flash-Next at TP1 with BF16 KV and FP32 GDN state, one complete
36-layer GDN checkpoint has 110.109375 MiB of payload and occupies one
110.5 MiB parent, with 0.3535% payload padding. The ordinary layout uses two
78 MiB parents for that checkpoint. The larger FlatKV parent also increases
the null-parent cost, the allocation unit for small groups, and the snapshot
reservation for each request's group tails. In the recorded TP1 benchmark
with 64 request slots, one GDN group reserved 37.08 GB for snapshots;
experimental six- and eighteen-group layouts reserved 13.09 GB and 9.60 GB.
Eighteen groups achieved about 3.6% higher output throughput, while one group
had the highest hit rate and lower mean ITL and P90/P99 TTFT. The selected
grouping trades snapshot capacity and throughput for tighter checkpoint
packing and the measured tail-latency benefit; revisiting it must account for
the snapshot budget and workload, as well as payload padding.

During CUDA PLE verify, the convolution writes the carried state and one
normalized input per candidate to scratch. `copy_state_rows_compact`
reconstructs the accepted window in its cache page using the destination
stride for either layout. Regular GPU convolution and monokernels write the
same verify layout, including during graph replay.

Inkling's ShortConv checkpoints share the attention planes the same way: a
kvconv group and one hiddenconv group per attention group put each layer's
rows on that layer's K and V planes, so a parent is exactly its KV pages. A
row wider than its plane takes a plane of its own. Which group holds a row
never depends on TP: P/D peers of different TP widths must declare the same
groups with the same fields.

**No round-trip reconciliation.** The pipeline is arranged so that pairs which
would otherwise need cross-checking cannot differ:

* `setup()` obtains `(spec, fields)` pairs from `groups()` and uses the same
  local tuple for `pack` and spec publication, so both name the same group
  set without a separate cache of declarations;
* a field cannot name a group the plan does not have, because it never names
  one — `pack` carries the declaring group id alongside each field;
* per-group packing is read from the layout, not recomputed, everywhere
  downstream (the C++ bridge, the runtime contract, capacity math).

If you find yourself writing a check that two derived views agree, the
design is wrong: make one of them the source.

**Recipes do not inspect the hardware.** A row encoding can be a property of
the target — DeepSeek V4.1's packed rows are read natively by FlashMLA above
sm100, while sm90 reads only the wider V4 layout — but the recipe never asks
which machine it is on. The choice is made once where the model's attention
config is generated (`configs/deepseek_v41.py`), recorded on the spec, and
read back by everyone who needs it: the recipe sizes fields and looks up the
packing from it, the backend names its kernel cache formats from it. Row
width forces the packing and the plane, so each format owns its own frozen
`group_packing` / `lcm_block_bytes` tables (`deepseek_v41_geometry.py`); the
geometry module is a table keyed by format name and knows nothing about
architectures. Adding a platform probe below the config layer would give one
parent two possible sizes with no single place that decided which.

### Storage vs. visibility

An attention layer has two contracts that a single `layer_types` string used
to carry at once, and they are kept apart on purpose:

* **Storage** — which cache group the layer's KV rides, hence how long the
  scheduler retains it (`CacheGroupSpec.attn_kind`, `sliding_window_tokens`).
  Owned by the cache plan: the recipe assigns `group_ids` per layer, `pack`
  places the fields, and the model never spells a group id. At executor
  startup `bind_cache_groups` (`layers/paged_attention.py`) reads
  layer → group back from the planned KV fields
  (`CachePool.history_group_by_layer`) and stamps it onto each
  `PagedAttention`; before that the layer's `group_id` is unbound and any read
  raises.
* **Visibility** — how far back the kernel may look. Owned by the layer
  (`PagedAttention.sliding_window_size`, a `window_left` mask the model derives
  from its own config) and read by the backends only as a kernel argument;
  it never influences tables or write locations.

The one relation between them is an inequality, not an equality: **a group
must retain every token its layers can see.** `bind_cache_groups` enforces it —
a full-visibility layer cannot ride a sliding group, and a sliding mask must
fit inside the group's retention window (`window_left + 1 <=
sliding_window_tokens`, matching `GroupGeometry::ExpiredBlockEndAt`). Everything
off the diagonal is therefore legal by construction rather than by special
case: a sliding-masked layer on a full-history group (a block drafter, DSA's
sparse compute over a fully retained cache) retains more than it reads.

A third contract appears when a group leaves prefix caching. DeepSeek V4.1
declares its SWA rows and compressor tails **replayable**
(`CacheGroupSpec.replayable`, `recipes/deepseek_v41.py`): a prefix
hit never shares them, so the scheduler re-feeds the cached prefix's last
window and the backend regenerates them into the request's private pages.
The rows it re-feeds carry `extend_replay_lens_cpu` down the extend bundle
(`unified_path.md`), and the backend derives two things from it:

* **Visibility for replayed rows** starts at the replay window's first
  token (`V41PrefillSpan.swa_prefix_begin`): a re-fed row may not look back
  into rows that were never regenerated, and the new rows after a full
  window need nothing older than the window, so their view is unchanged.
* **A write floor for the shared groups** (`V41Metadata.global_write_floor`
  = prefix + replay per request): the replayed rows recompute the global KV
  and index rows the hit already holds in shared pages, and `write_global`
  masks every compression group whose last position lies below the floor
  (ratio-aware: a ratio-2 pair straddling the floor is written). The
  shared rows therefore stay exactly what the first computation produced;
  only the private groups are rewritten.

DeepSeek V4.1 engines that serve prefill reserve one BF16 KV gather buffer
when binding the cache pool and reuse it across layers. The standalone decode
role uses paged KV. Its recipe and pool binding both use zero prefill KV rows.

The same backend narrows the CED decoder to each request's prompt tail
(`decoder_view()`); the decoder's SWA rows are decode-only state and, being
in the replayable group, are never expected from a hit either. Decoder SWA
visibility starts at that retained tail, even when the final chunk already
contains exactly one window and no rows are dropped. Encoder metadata may be
reused only when its visible history also starts there; equal row counts alone
do not make the two windows interchangeable.

Block drafters with their own attention layers derive context-KV write
locations from their own cache router. A recipe may store their fields in a
target-owned full-history group or a separate cached sliding group whose
window and sink cover the draft's visibility. `check_block_drafter_storage`
validates that binding; a private sliding group is allocated, matched,
transferred and reclaimed through the ordinary scheduler path. Its fields
may share physical planes with other groups, with K and V as consecutive
fields within each page or in separate planes at one page stride. Such
noncontiguous history views retain their page axis, and the pool and attention
kernels address each page using its stride.

DeepSeek
V4.1's same-checkpoint DSpark has no draft attention layers of its own; its
per-stage context rows are extra fields of the target's SWA group on the last
target layer, addressed by the target's SWA slots, so they are transferred
and evicted together with the SWA rows and the draft's 128-row window fits
inside that group's retention. The SWA group is replayable, so a prefix hit
regenerates them with it: the drafter writes one row per row of the target's
`decoder_view()` — each prompt's kept tail, then the decode rows — which is
also the layout of the taps it reads, and the kept tail is exactly the
window the first decode consumes. Under PD the retained tail of the SWA group
ships to the decode node like any sliding window, draft rows included, and
the decode node re-feeds nothing.

K3 DSpark context injection uses the draft backend's cache placement to
resolve virtual slots and mask nonowner writes before storing MLA KV. It
therefore follows the same KVP ownership contract as attention writes; the
architecture alone must not reject KVP. Backend capability and shared-group
storage checks still apply.

The `kimi_k3` recipe also hosts a GQA block draft, such as Kimi-K3.1's
released DSpark draft, as an MHA view over the one arena: each draft layer
adds a K and a V plane at P=128, chosen from the draft config's type, and the
KDA packing stays sized off the MLA plane. The planes join the MLA history
group, unless every draft layer slides: such a draft owns a sliding-window
group that retains its window plus one token and adds no planes. Each layer's
K and V pages ride in two of the target's MLA planes, and the group packs as
many pages as fit one such plane at a 16-byte-aligned stride, so a parent is
the draft-less target's. KVP leaves that group unsharded, since PD cannot
transfer K/V head rows out of a page-sharded group, and the draft's MHA config
is built without KVP. An MLA block draft whose every layer slides, such as
Kimi-K3.1's DFlash2 drafts, owns the same group, with each layer's latent
pages riding in one of the target's MLA planes. KVP leaves it unsharded too,
since MLA DCP decode reads no sliding window, and the draft's MLA config is
built without KVP.

Capacity has three shapes, all on the base class. The default is the flat
product (`parents × tightest packing × P`). A probe arena is the third and
narrowest: `probe_batch_rows` says how many requests the CUDA-graph probe
fabricates, and the pool takes one parent block per fabricated row, floored at
what a single request needs — it binds before the memory profile has run, so
it cannot size from a budget at all. Families whose per-group demand decides
the pool — K3's state groups riding inside MLA planes, V4.1's
SWA and global KV groups, GLM-5.3-Flash — size from `parents_needed` and get
the inverse for free from `_capacity_from_parents`, one monotonic binary
search shared by all. `parents_needed` itself is not a Python formula: it
hands the group specs, the layout's virtual packing and `scheduler_limits`
to the scheduler's own `CapacityModel` (`recipes/scheduler_bridge.py` →
`csrc/scheduler/capacity_model.h`), whose `ConcurrentGroupPages` reports each
group's demand at the configured concurrency and whose `LcmBlocksNeededFor`
folds it by packing. The per-request working set — decode reservation,
overlap-protected step, the blocks a tail handover holds for one admission, a
State group's live slot, a sliding group's lookback and resident window — is
therefore defined once, in
C++, and the `Scheduler` bounds single requests against the pool with the
same model (`docs/design/scheduler.md` §1.4). No recipe restates any of it.
`scheduler_limits` is the single place a recipe reads the scheduler's
concurrency, role, and reserve widths, so demand and capacity cannot size
against different numbers. Under a probe it reports the probe's fabricated
batch instead: that arena holds a capture, not requests. `probe_batch_rows`
sets both sides: the arena holds at least that many parent blocks (more when
admitting one token per group needs more), and the concurrency is that many
rows, capped at the scheduler's `max_bs`.

The runtime divides its global max_num_seqs across attention DP ranks to
produce each scheduler's rank-local max_batch_size, the execution capacity.
The separate max_resident_requests sizes its request pool. A D role adds
disaggregation-decode-extra-slots per attention DP rank to that pool so
requests can receive KV while the model executes a full batch. Concurrent
group sizing prices resident states, tails and protected windows against
the resident capacity; execution scratch, checkpoint retention and KDA
retained history keep the execution bound. Neither value reserves enough
history cache for that many maximum-length requests. Aggregate prompt and
decode growth must still fit the recipe's reported token capacity. When that
dynamic pool is overcommitted, admission can fail even though the batch still
has a free sequence slot.

When admission fails for capacity and no prefill can progress, the scheduler
retracts a resident victim and grants the freed pages to the blocked request
within the same plan build; the victim is suspended with an image of its
tables and restored into fresh pages later, losing no work. What stops an
overcommitted workload from repeatedly suspending and restoring the same
request is the escalating admission headroom each retraction adds to the
victim's next admission. The protocol — victim choice, the image's two legs,
readmission order, why the release is safe before the image copies — is
`scheduler.md` §2 and §4. The snapshot pool's size is a configuration input
like the Host cache's (`num_snapshot_pages`, `max_retracted_requests`),
resolved by the runtime at device build (`cache/l2/sizing.py`; the
derivation table is in `docs/configuration/server.md`): it bounds how many
pages of suspended requests may be held at once; when a victim's image does
not fit, the victim is aborted instead of imaged (`scheduler.md` §2), so a
capacity block never waits on the Host. `--retraction-snapshot-ratio 0`
is the pool-less engine, where every capacity block aborts.

## Virtual block placement within a shared physical plan

KV parallelism (KVP, `--kv-parallel-size`) is a storage
layout: a sharded group's pages are dealt page-cyclically to the ranks of the
KVP subgroup by virtual block id, so each rank stores `1/N` of them. Decode
context parallelism (DCP, `--decode-context-parallel-size`) is the decode
compute over those pages -- every rank attends the pages it owns and the
partials are merged by LSE -- and belongs to the attention backends.
Aggregated engines reuse the sharded-cache prefill and DCP decode paths in
separate rounds. This section is about the storage side.

A recipe declares each group as a `(CacheGroupSpec, fields)` tuple.
`CacheGroupSpec.shard_count` defaults to 1 (replicated); a larger value assigns
virtual blocks cyclically across that many owners (the KVP size). The memory plan continues
to own local shapes, strides, packing, and byte counts. `CacheArena` is the sole
publisher of `CacheRuntimeContract`, whose virtual counts and packing derive
from these physical facts and each spec's `shard_count`. No separate placement
or per-group address-space object is needed.

A recipe's group set never depends on the KVP size. Only groups whose every
reader can attend to a shard may be sharded; a group some consumer must read
whole stays replicated and is declared as its own group at every KVP size, so
prefix matching, transfer, and zeroing -- all keyed by group -- see one
topology. DeepSeek V4.1 shards its global KV groups, whose pages carry both
the compressed KV and the index-K rows, and keeps the SWA rows and compressor
tails replicated.

Ordinary GPU MLA and DSA use the same ownership geometry for history storage.
MLA/KDA hybrids shard the MLA history group and keep KDA state replicated.
Before allocating the arena, the hybrid KVP check validates these declared group shard
counts rather than the recipe name or its inheritance. Plugin recipes follow
the same storage contract as built-in recipes. Both pure MLA and MLA/KDA hybrids
require the full-attention backend to declare `supports_mla_dcp`; FlashMLA,
TokenSpeed MLA (CuTe MLA) and DSA declare this capability.
Decode (DCP) gathers query heads, computes attention over owned history, and
merges partials using FP32 natural-log LSE before restoring TP-local heads. MLA
prefill reads its bounded prefix chunks through the backend
(`read_prefix_history`), so the model never sees the sharding. The paged
backend base reads a local cache in place and rebuilds one dealt over owners
by all-gathering each owner's rows as raw cache-dtype bytes, bitwise the
unsharded read; a leaf declaring `supports_mla_dcp` only hands it each
prefill's prefix loops and host page table (`_prepare_prefix_history`), so
planning the gathers never waits on the device. Chunk planning shares the fixed
history-expansion capacity among requests with remaining prefix rows. Finished
requests release their share to the others; the total expansion never exceeds
the existing buffer capacity. Both local slot reads and owner-count planning
consume the same host per-request boundaries, including partial pages. Small
partitions (an initial share below 1024 rows) retain equal-width chunks to avoid
amplifying FP8 attention rounding when changing the softmax partitioning.
The gathers run on a named
copy of the KVP group, whose communicators are apart from the attention TP
collectives, one window of loops ahead, so each transfer runs under the compute
before its layer instead of queueing with those collectives. On SM100 and SM103
a KVP group may gather the same raw rows with a fused paged-row all-gather on a
stream of its own instead (`ops/communication/README.md` in
`tokenspeed-kernel`), still one window ahead: each owner reads its rows in
place and stores them into every rank's receive slot. A receive slot holds the
history-expansion capacity from every owner, so any one loop fits however its
pages are owned, and a window packs loops while each owner's rows still fit.
GPU DSA sparse prefill instead combines local sparse-attention partials.
Ascend's generic MLA prefill gathers each layer's complete cache plane into
an owner-major temporary view. That view is not published as persistent cache;
its allocation and communication scale with layer capacity, including unused
rows, rather than the batch's live prefix length. Native token-local prefill
requires an explicit model opt-in and a cache reservation; DSA uses that same
opt-in to prepare full-head projection weights before execution.
Dense MLA uses FlashMLA or CuTe MLA within each backend's device/dtype support;
KVP does not make unsupported kernels portable. Speculative decoding runs
on sharded caches: `OrdinaryRecipe.groups()` shards a draft group like the
target's, and the Kimi K3 recipe shards with its draft layers in the MLA
history group, subject to its backend's `AttnConfig` gate. A verify window's queries
end at different global positions, and the kernel's multi-query causal mask
would subtract a query's global offset from a *local* length, so FlashMLA
and CuTe MLA feed every query's global endpoint through the compact layout
(`CompactDCPLayout.visible_lens` -> `local_visible_lens`, one owned-page
prefix lookup per query, refreshed in place with the table and by the
drafter's seq_lens hooks) and FlashMLA runs one kernel row per query against
its local length. Known cost: a width-`w` FlashMLA verify under KVP issues
`bs * w` single-query rows and reads each request's owned pages `w` times
instead of once. GPU DSA selects causal Top-K before mapping cache slots.
Its KVP decode scores a tile of rows into FP32 logits as wide as the page
table, the physical context length: a decode round scores every row in one
tile, which its graph's memory pool holds, while a mixed round runs eagerly
and tiles its decode rows by the extend rows' logits budget
(`--deepseek-v4-indexer-prefill-max-logits-mb`).
Non-causal DSA block drafts remain unsupported (`AttnConfig` rejects
`draft_block_decode` under GPU DSA KVP).

**Tier transfers under sharding pair blocks of equal residue.** The Host L2
pool and the snapshot pool are registered with the same `shard_count` as the
Device pool, and every transfer the scheduler emits — L2 store, L2 prefix
load, both legs of a retraction image, the restore — acquires its destination
in its source's bucket (`AcquireHostBlocks(group_ids, buckets)`,
`AcquireHostSegments`, `AcquireBlocksInBuckets`, `TakeImage`, `Restore`),
so `(src - 1) % D == (dst - 1) % D` for every row; `TierTransferManager`
asserts it when it builds a batch. A Host block's residue is therefore its
owner exactly as a Device block's is, and one `owned_local_pages`
translation serves both ends of every row: a rank keeps the rows it owns
and translates both ids to local pages, a
replicated group (`D = 1`) owns every row. L3 probes replica-stable keys on
all owners, then reads or writes only the Host blocks this rank owns. A rank
with no local bytes reports neutral success and proven retirement, performs
no native I/O and cannot act as a health recovery probe. The all-owner
intersection still requires the actual owner's success before publication.
L3 reservations distribute successive logical pages across cyclic owners;
Device admission later preserves each restored Host block's residue.
A residue-constrained acquisition can fail while
other buckets have room; a restore then waits like any readmission. The
balanced allocator spreads an admission's blocks over the buckets only
among the holes it finds and the parents it opens, so when every hole sits
in one bucket an admission lands that many blocks there (bucket balance
reserves no parent, below); a lone request's compaction re-places its
unwritten blocks across buckets, a written block keeps its bucket
(`scheduler.md` §1.4). The imbalance a restore sees is therefore its own
victim table's, plus whatever such a skew left in it.

**No rank reads or writes another rank's Device KV.** A page an eviction
write-back copies may be granted again in the same plan -- zeroed, loaded
into, written by the forward -- and each rank orders its own copies ahead of
all of that with one store fence on its default stream
(`HostCacheExecutor.submit_write_backs`); a rank holding no row of an op
still records the fence and acknowledges the op. One fence per rank is enough
because every path keeps three invariants:

1. Every KV write is the owner's: the attention prologue's owner-masked
   store, page copies and zeroing within one owner's pages, Host rows through
   the owner translation. What KVP, DCP and QCP exchange across ranks is
   copies -- gathered history rows, query heads, attention partials -- never
   a peer's cache.
2. Off the execution stream, a read of a page the plan grants again forks
   from it after the forward's prologue, which waits on the default stream
   and with it on the plan's store fence and zeroing. The history gather's
   NCCL all-gather, for one, reads rows the execution stream copied out; its
   fused all-gather reads the owner's pages in place, from a kernel forked
   through an event the execution stream records after the prologue and the
   layer's Host-load wait, and writes only the ranks' receive slots. Only the
   eviction copies, which the fence orders, read such a page earlier: on the
   write stream, behind the forward that wrote it.
3. A kernel that would read a peer's KV in place (one-sided or
   symmetric-memory access) must also order behind that owner's store fence,
   a cross-rank edge nothing provides today.

PD transfer supports independently sharded prefill and decode roles. Manifests carry scheduler (virtual) IDs on both sides and are bounded
by each side's virtual count, `1 + (page_count - 1) * shard_count`, never by
the physical page count. The route planner (`ts-pd`'s `layout::route`) reads
`shard_count` from the wire `group_specs`: for a sharded group it fans a
decode rank's replica out to the whole KVP subgroup (consecutive attention-TP
ranks), tagging every member with an owner filter `(owner_rank, owner_count)`;
the sender keeps the manifest blocks with `(v - 1) % owner_count ==
owner_rank`, translates them to local pages with the placement zeroing uses
(`owned_local_pages`), and matches them to destination blocks at the same manifest positions.
Only pairs owned by the destination rank are copied, after translating both
virtual IDs to local pages. Every rank of the subgroup therefore
serves every decode rank and none is a control-only dummy; the decode receiver
already counts completions from a rank set. Replicated groups keep the
single-source route. A field that is both head-partitioned and page-sharded is rejected by the planner.

The plan records one decision per (source rank, sharded group), never by
omission: the owner filter when the rank's fragments name the group, an
explicit `None` when they do not -- a rank routed only for another group's
head partition (Kimi K3's KDA state against its MLA subgroup), or a pipeline
stage whose fields miss the group -- so that rank sends nothing for it. The
prefill checks those decisions against its cache groups once, when the decode
registers (`validate_rank_owner_filters`); the sender applies them as given.
A sharded source leaves the equal-TP empty-fragment route (one predicate,
`uses_whole_copy_route`, decides it for routing and served-rank sets alike),
but the sender folds every fragment with one contiguous span per page -- a
whole field, or a head slice whose rows collapsed into one -- into its group's
pages x fields grid, so KVP, pipeline stages, and replicated fields across
unequal TP all go through the page-gathered WRITE; only a fragment with
several strided rows per page is emitted per page.

The runtime derives compact DCP page tables and local visible lengths from
the scheduler's virtual block tables, without introducing new scheduler-owned
request state. To support draft length changes, the read table retains
allocated reserve pages while per-query visibility bounds limit actual reads.
When drafting advances or reanchors to an accepted prefix, the runtime
translates the global visibility bounds according to page ownership; a change
in the global token count is not the same change in the local token count.

Splitting or regrouping fields can change physical packing and parent plane
sizes. Capacity planning therefore uses the resulting physical parent byte
size and each group's declared demand: a replicated full-history group holds
one physical child per token span where a sharded one holds one per
`shard_count` spans, so the replicated groups bound the token capacity.
Virtual placement alone does not impose a fixed parent size across different
group declarations; field alignment and bounds remain the physical planner's
responsibility, and the padding bound applies unchanged.

Translation from virtual to local IDs is one operation with `shard_count` as
a parameter, never a mode: a replicated group translates to itself minus the
null block, so batch metadata refreshes its local read tables, writers mask
unowned rows, and zeroing filters foreign blocks through the same path at
every KVP size. Virtual block 0 is the null block; no path writes to it, at
any KVP size.

Query context parallelism (`--query-context-parallel-size`,
`docs/design/unified_path.md`) is orthogonal to placement: KVP decides who
stores a page, QCP decides who computes a row. Allocation, prefix matching,
zeroing, publication, and the P->D route never see the query shard. The
sharded extend arm reads the placement through the same cyclic rule — the
history gather of a request group splits by page owner
(`dcp/placement.py: cyclic_slot_owner`, `owned_history_rows` on the host from
the kernel page table's mirror) and the KV write gathers the rotated rows to
the whole span before the owner-masked store — so a replicated group
(`shard_count` 1) is a local gather and one owner, the same path with the
degree as a parameter. A history gather workspace of one whole history is
reserved from the cache budget by the recipe (`workspace_bytes`) like a
verify workspace; its index-K rows are packed in the plane's own format
(`DSAConfig.index_k_format`: FP8 bytes with scales, or bf16 keys), so the
recipe's bytes and the leaf's allocation follow one row width and the
gather hands the indexer the plane's form, sharded pages or not.

Ordinary DSA stores index keys on every layer unless the model specifies
`DSAConfig.index_layer_ids`. These local layer IDs identify the layers that
compute a selection. Layers that reuse it keep their latent KV alone.
The draft has its own configuration and layer numbering.

Consumers bind a pool's compute view and read its arena's runtime contract.
Views sharing an arena share that contract, rather than accepting separately
injected copies of its geometry. Batch metadata retains the same contract for
address translation.

For physical packing K, N usable parents, and D shards, a sharded
group has `1 + N*K` local pages and `1 + N*D*K` virtual blocks. A replicated
group uses one bucket. Existing `group_page_counts` and `group_packing` name
physical quantities; the scheduler bridge explicitly consumes
`virtual_block_counts` and `virtual_packing`. Virtual capacity must never be
used to shape an arena field. Virtual null ID 0 has no owner and is filtered
during translation.

Before zeroing or copying scheduler blocks, the runtime checks IDs against
the virtual bound and translates each group's batch to owned local IDs on the
host (`local_pages` and `local_page_pairs_by_group`, plain integer arithmetic
over the same cyclic placement the device translation kernels implement). A
copy pair's source and destination must share an owner -- the scheduler
allocates them in one bucket -- so a rank either copies the whole pair or
nothing; a pair whose two ids resolve to different owners is a contract
violation, not a partial copy. Translation precedes dispatch to pool views;
pools and the arena receive physical IDs and hold no context rank. The
arena's `zero_blocks()` and `copy_blocks()` validate every ID against its
group's local page count before touching any bytes, and `copy_blocks()`
refuses a destination that is another pair's source, since the pairs of one
plan are launched as one unordered kernel. Physical page 0 is within that
range and is handled like any other page when explicitly requested. Host work
on these paths is O(pages): the arena ships the page ids through one pinned
copy and the kernel expands page x field byte ranges from the group's fixed
field table, because a long prompt's admission hands out thousands of pages
and per-range Python here stalls the forward thread while the device sits
idle.

The allocator receives only an integer `shard_count`, fixed when the
coordinator registers the group in its pools. It counts
all nonnull refs in the request table, including shared prefixes and reserved
headroom. Among available holes in already bound parents, it selects the
least-loaded request bucket (ties by bucket ID), then the most occupied
parent (ties by parent ID), then the lowest child ID. Allocation updates these
occupancies before selecting the next child. Only when all bound-parent holes
are exhausted may it open the next FIFO empty parent. Bucket balance cannot
reserve an extra parent or cause admission failure while another bucket is
available. A failed acquire leaves both placement and request tables unchanged.
Filling holes first can leave a request admitted alone with one block per
parent beside cached pages in a packed group; the request's own compaction,
never the allocator, gathers them again (`scheduler.md` §1.4).

Beside that balanced path, `BlockPool::AcquireBlocksInBuckets(group, buckets)`
acquires blocks in **given** buckets — one per requested block — for the
transfers above, for tail copies (a hitter's copy of a claimed tail block in
its source's bucket; an owner's copy-in block, in its slot's bucket) and for
`GroupAllocator::AcquireShape`, which rebuilds a retracted request's table
from its recorded shape (claimed blocks in place, fresh ones in the imaged
buckets); `AcquireBlockAt(group, location)` takes one named free slot of a
parent bound to the group, for that compaction alone. The exact check of a
bucket acquisition is per bucket with one shared empty-parent budget:
an opened parent gives every bucket `packing / shard_count` slots at once, so
the parents needed are
`max_b ceil((need_b - holes_b)+ / (packing / shard_count))`
(`ParentsNeededForBuckets`, the formula the pool, the coordinator's image
probe and the admission planner's shadow occupancy share). A
`BlockPlacementDemand` keeps each group's three placement counts together from
the admission planner through the eviction plan, shadow occupancy and pool
capacity check: `blocks_by_bucket` counts blocks in each specified bucket,
`any_bucket_blocks` counts blocks that may each take any bucket, and
`same_bucket_pairs` counts pairs whose two blocks must share a bucket
chosen by the fit. The counts are disjoint: `TotalBlocks()` sums the bucket
counts, the any-bucket count, and twice the pair count. The planner counts
every block an admission places in a given bucket — a Host hit's destination,
a tail copy, a copy-in block whose slot's block is known — as that bucket's
demand, and only growth and a hole's fresh block as dense demand. A copy-in
slot the admission's growth fills is a pair whose bucket is free: each pair
takes the bucket with the most holes the demand leaves, one pair at a time
(`AssignPairBuckets`), which needs no more parents than any other choice --
the pairs add the same blocks whatever their buckets, and filling the least
short bucket first keeps the largest shortfall smallest. The fit chooses the
buckets again against every shadow it tries, and the plan keeps the choice
the shadow of its victims gives. A group's bucket-exact acquisitions -- the
pairs' blocks before the copy-in blocks -- precede its dense ones. `D = 1`
passes bucket 0 everywhere and is the same path. No mutation on
a failed check, and the choice is deterministic on every mirrored rank.

`BlockPool` maintains the free-slot count of each group per bucket and an
ordered parent index per bucket. Each parent records only its lowest free slot per bucket;
it does not materialize a list of every hole. Physical `occupy` and `Release`
update these indices, including full-to-partial transitions and final-child
release. Shared request/prefix references therefore keep both the parent
binding and its index state alive until the last reference releases the block.
These indices describe physical availability, not request-local owner loads.
A parent's occupied-slot bits are clear whenever it is empty, so binding sets
no initial state (`BlockPool::LcmBlock` says where they live).

An exact acquire first checks `group holes + empty parents * group packing`.
Capacity-first selection can consume all of these slots, so it then allocates
directly without a second, pool-sized shadow planner. Insufficient capacity
returns before changing the indices, occupancy, or FIFO. Ordinary, balanced,
and Host allocation entry points use the same availability updates.

Choosing a block examines the bucket-index heads, not every parent. Updating
the chosen parent's ordering costs one logarithmic-time index update per
bucket the parent has a hole in. Advancing its free-slot cursor only searches
that bucket within that parent. Ordinary and balanced calls share the registered geometry;
changing the shard count or packing is rejected even after every block is
released. No allocation call rebuilds the group's indices for new geometry.
The additional metadata is per-parent bucket minima and at most one tree
entry per available bucket of a partial parent. Request loads remain derived
from `BlockTable` on each actual acquire; this optimization introduces no
request counter that retract, prefix replacement, or table clearing must reset.

## Sparse indexers: model weights, backend dispatch, and verification

* The **model** owns indexer weights and top-k selection, passing
  `topk_indices` through `PagedAttention.forward` to the backend.
* The **full-attention backend** owns attention dispatch and full-KV cache
  addressing. `CacheGroupRouter` expands only the groups served by attention
  leaves; QSA's compressed/recent history groups are separate consumers.
* **`QSAIndexerBackend`** owns those two groups' raw block tables, query
  lengths and transient verification workspace. It uses the shared table
  fill at expansion ratio one, preserving block ids and clearing padding,
  and borrows the full-KV address view from the router. Its private
  `QSAVerifyState` exists only for a speculative target with local QSA fields.
* **`Qwen4ExpBackend`** composes an attention backend with optional PLE and
  indexer consumers. Its attention child uses the ordinary hybrid only for
  views with GDN layers; draft views have neither GDN nor PLE.
  The runner's existing post-verify calls dispatch once
  to their respective children; the root neither allocates verify tensors
  nor registers or looks up QSA state. PLE owns its state-table metadata
  independently of Mamba and shares only the two-slot block resolve. See the
  [execution lifecycle](unified_path.md#backend-package-layout).

LCM owns persistent allocation, prefix matching, transfer, and retention,
including QSA's full-KV, compressed, and recent cache groups. Verify-state layer
ownership and cache addresses come from the bound plan's layer window,
including under PP and target/draft sharing. Cache recipes reserve verify
workspace before sizing the arena.
Side-stream allocations retain their own workspace owner through execution,
separate from scratch that main-stream operations can overwrite.
Ascend DSA/MLA Prefill gathers the batch's referenced pages into a bounded
workspace shared by its layers. The recipe reserves the workspace tensor's bytes
before sizing the cache arena; startup checks planned and allocated bytes.
Historical KV and Indexer-K receive directly into separate attention planes;
current rows share a packed transfer and a fused owner-cache/boundary-page write.
The batch page table defines compact receive addresses and owner writeback.

The model plugin supplies the historical-row capacity in its cache recipe.
It can use the page-rounded `chunk_prefill_kv_size` or the model context length. The bound covers the **sum** of request
KV pages, including cached prefixes, rather than one request's length. The
backend publishes it to scheduler startup, which applies the smaller of this
capacity and an explicit admission bound. Decode remains limited by its cache
arena. This option changes capacity, not the Prefill implementation.

`AscendQCPPrefill.prepare_batch_metadata` prepares page mappings and query bounds
once per batch. Each attention layer calls `prepare_layer_kv` at its own entry
with its cache tensors; history gather, current gather, owner writes and attention
run in order on the model stream. The next layer reuses the workspace after those
consumers. There is no earlier KDA-layer submission or per-layer finish/close
protocol. A single persistent Torch allocation holds the attention planes, shared
gather send buffer and current-only receive buffer. PyTorch controls its lifetime
and page policy. The layout budgets the null page, current-row alignment and a
send buffer large enough for unequal page ownership.
A Qwen4 PD prefill role retains the target/draft cache layout for transfer,
but reserves no speculative verify workspace: only the decode role verifies.

Kimi-K3.1 keeps the `kimi_k3` family: a DSA target config adds one index-K
field per MLA layer to the full-attention group, in a plane of its own (the
latent plane's page stride must stay its payload) that KDA state never
shares, so the K3 packing is unchanged. Its pool
(`HybridKDADSATokenToKVPool`) writes, gathers and scores those planes in the
DSA leaf's kernel pages (`index_k_page_size`), which subdivide the 128-token
cache blocks exactly as the router's page tables do; the ordinary DSA family
runs its kernel page at the arena page.

Qwen4-Exp selects its cache recipe by model family, including targets with
only full-attention layers. PLE and QSA fields and their verify budget do
not require a GDN component. Recurrent shapes and replay settings are read
only when that component exists; a recurrent layer label without matching
linear-attention geometry still fails during recipe construction.

### KPool selection split over attention-TP ranks

Attention TP shards the attention heads, not the indexer: every rank of the
attention-TP group projects the same index queries over the whole index
cache, so a replicated selection repeats the same work on every rank.
`KPoolRuntime` (GLM-5.3-Flash) splits it instead, with the group as its one
parameter; a group of one rank selects every row whole.

* **Prefill splits rows.** Rank `r` of `P` selects plan rows `r, r + P, ...`
  (`KPoolRowShare`, built once per forward with the plan): a row's cost
  follows its visible pools, and striding gives every rank the same mix of
  each request's rows, whatever the batch's prefixes. It selects them as
  request-local pool ids (`kpool_prefill_select_pools`); one all-gather of
  the ids (2 KiB a row, a quarter of the expanded slots) puts every row on
  every rank, and each rank expands them to FlatKV slots
  (`kpool_expand_pools`). The selection treats rows independently under the
  batch's `max_num_pools`, so a row selects what the whole batch selects
  for it. The split saves each rank the other ranks' rows and adds a fixed
  cost (the all-gather, the re-ordering and extra launches), so its
  gate weighs the selection's work, the rows times the batch's
  `max_num_pools` (the window every row's selection spans), rather than
  either alone: a short chunk over a long prefix splits, as does a long
  chunk with no prefix (`_PREFILL_SPLIT_MIN_ROW_POOLS`). The plan's host
  lengths decide it, equal on every rank.
* **Decode splits each row's pages.** A decode round has too few rows
  (requests times the verify width) to share, over long histories. Rank `r`
  scores every row's index pages `r, r + P, ...` and keeps their best
  `topk_pools` with scores (`kpool_decode_select_candidates`); one
  all-gather of the `(pool, score)` records and a merge on every rank
  (`dsa_merge_candidates`) select each row's best `topk_pools`, which each
  rank expands (`kpool_decode_expand_pools`). A rank scores a pool as the
  whole-row scorer does, so the merge selects the whole row's pools. The row count is static per captured graph, so whether a round
  splits, and its collective, are fixed per graph and equal on every rank.
  The split adds a fixed cost (the candidate selection, all-gather and
  merge) that only the saved page reads of long enough histories repay; a
  graph cannot see the histories, so the row gate is a compromise over the
  history lengths served (`_DECODE_SPLIT_MIN_ROWS`).
* **Exactness.** Either split selects the set of pools the replicated
  selection does, except pools whose FP32 scores tie a row's
  `topk_pools`-th within rounding. The gfx950 scorers round a row's scores
  with its place in a tile, and the radix selectors break exact ties in
  arrival order, so the replicated selection already swaps such pools
  between ranks and runs (about one pool in one row of a thousand on random
  keys); a split hands every rank the same selection instead. Neither
  fixes the order of a row's pools, which the radix selectors emit in a
  run-dependent order.

## Code placement

* Prefix-matching code (prefix hashing, match/lookup, reuse boundaries) lives
  in its **own directory**, isolated from allocator/storage code. Prefix
  matching decides *what* is reusable; the allocator decides *where* things
  live. Neither should be entangled with the other's data structures.
* Allocator/storage code (`CacheBlock`, pools, LCM planning, eviction) is the
  only place physical concepts appear.

## Rules of thumb

1. If a value is in tokens, it belongs to the logical world; if it is in
   blocks-of-storage or bytes, it belongs to the physical world. Never mix the
   two in one interface without an explicit mapping.
2. The C++ scheduler schedules in tokens; physical geometry stays inside its
   cache/allocator layer. Emitted table entries are `CacheBlock` ids, opaque
   to everything outside that layer.
3. There is exactly one logical→physical mapping point in Python. Adding a
   second one is a bug.
4. New attention backends declare which view of `CacheBlock` they need
   (paged KV view or state view); they do not invent new table concepts.

## Current state vs. principles (audit 2026-08-16)

Where the code stands relative to each principle. Every claim below was
re-checked against the code at this date; a ✓ means the principle holds with
no known exception, and the exceptions that remain say so explicitly.

### Principle 1 — prefix matching isolated from the allocator: fixed

`csrc/cache/prefix/` owns the concern: `prefix_index.h`
(`PrefixCacheIndex`, the CacheKey → canonical CacheBlock index),
`prefix_matcher.h` (`FullAttnMatcher`/`SwaMatcher`/`StateMatcher` policy
hierarchy), `tail_table.h` (the published tails under each last full page)
and `prefix_hasher.h` (moved from `scheduler/`).
`GroupAllocator` (`csrc/cache/allocator/`) is token-free physical placement
only — `GroupGeometry` in the coordinator owns the token arithmetic — and
`CacheGroup` pairs spec + allocator + matcher + index, the only place the
two concerns meet. Remaining known item: `csrc/scheduler/kv_cache_events.cpp`
still hosts a second, independent block-hash implementation for external KV
events (wire-format constrained; unify deliberately if ever).

### Principle 2 — scheduler perceives only logical quantities: fixed, now with hard vocabulary rules

Scheduling and FSM code do no geometry arithmetic. The coordinator exposes
capacity views — `NumActiveLcmBlocks()`,
`NumAvailableLcmBlocks`, `TotalLcmBlocks`, `GroupAvailablePages(group)` — and
the config-only `CapacityModel` (`csrc/scheduler/capacity_model.h`) folds
page demand into LCM blocks (`LcmBlocksNeededFor(group_pages)`); the
scheduler treats the counts as opaque capacity units. The null-page
reservation lives in `SchedulerConfig::AllocatorConfig::NumUsableBlocks()`,
and nothing outside the cache layer enumerates LCM block ids.

Enforced:

* the identifiers `page_size`, `rows_per_page`, and `entry_stride_tokens`
  are grep-zero across `tokenspeed-scheduler` (csrc, tests, python bindings)
  — the slot span is spelled `block_granularity` everywhere, and
  `CacheGroupConfig` carries it as its only span field;
* a history group's `block_granularity` is required and explicit: every
  paged group states its span, with no zero-means-default fallback, and the
  coordinator asserts a positive divisor of P at construction; a `state`
  group crosses the bridge as `0`, the declaration that its blocks span no
  tokens;
* `SchedulerConfig::Validate()` is the **single** configuration gate: every
  scheduler scalar, every `CacheGroupConfig::Validate()`, and the cross-checks
  between them (P divisibility, PD transfer policy, one-cache-block chunks for
  a recurrent-state group). Its sizing half, `ValidateCapacityInputs()`, is
  the same checks minus the page counts that describe a sized pool; the
  `CapacityModel` runs that half so a pool can be sized before it exists, and
  `Validate()` runs it too, so no rule is stated twice. The `Scheduler` runs
  `Validate()` before constructing any member, because the pools and the
  coordinator assert on the same fields and would otherwise preempt the
  diagnostic. Python callers must also pass `Scheduler(config)` explicitly;
  the binding retains no module-lifetime default configuration. Consequently
  `MakeSpecsFromConfig` is pure translation — it validates nothing;
* the scheduler layer **transports** `cache_blocks_per_lcm_block` rather than
  reasoning with it. It appears in `csrc/scheduler/` only as a config field
  copied into the spec; capacity math stays in tokens and pages and folds to
  LCM blocks inside `CapacityModel::LcmBlocksNeededFor`.

Note on naming: the capacity counts intentionally keep *LCM block* names. An
LCM parent is a byte-uniform storage unit whose token span differs per group
(packing is solved from field byte ratios), so no token-unit name would be
truthful. What Principle 2 requires is that the scheduler not *reason* about
the geometry — opaque physical counts crossing the boundary is the same
carve-out Principle 3 makes for CacheBlock ids.

### Principle 3 — emitted table entries: settled by decision, compliant

Decision (2026-08-13): emitted table entries are **`CacheBlock` ids**, and
that is the accepted contract. The code works this way: rows are logical
(row *i* covers `[i*block_granularity, (i+1)*block_granularity)`), entries
come from `ResolveCacheBlockId` (`csrc/cache/core/block_pool.h`), applied
when a block enters a table (`csrc/cache/core/block_table.h`), and the
packing fold lives on the Python side of the contract
(`recipes/cache_runtime.py` validates
`group page counts == num_lcm_blocks * packing + 1`; the bridge in
`engine/scheduler_utils.py` ships the folded counts), so Python's
per-forward mapping only subdivides `block_granularity → kernel_page_size`
and never touches packing. No refactor is needed here.

### Principle 4 — `page_table` vs. `block_table`: fixed in Python's own naming

* C++ keeps its single generic `BlockTable` container — per this doc's
  vocabulary that is the correct name for the scheduler-side container; the
  `page_table` concept exists only where paged-KV kernel tables exist — that
  is, in Python.
* The Python residues are cleaned: `FlashMLADecodeMetadata.page_table`, the
  TRT-LLM MLA chunked-prefill metadata's `page_table`, Inkling's
  `col_block_table` (conv state), and the base-class group routing
  docstrings. Third-party kernel keyword names
  (`flash_mla`'s `block_table=`, TRT-LLM's `block_tables=`) are an external
  boundary and stay as the kernels spell them.
* The state backend's replay hook names no `page_table` parameter — state
  attention has no page table, so the shared call's keyword is absorbed
  unused through `**kwargs`. `input_buffer.py` carries no table at all
  anymore: KV write locations are backend-owned (`write_locations`), so the
  runner's input prep writes positions and seq_lens only.

### Principle 5 — Python perceives the logical quantities minimally: fixed; one conversion point, one slot invariant

Compliant: the recipes/planner layer *owns* the vocabulary rather than
leaking it; the router's `GroupTableStacks` fill (`backends/paged/group_tables.py`)
is the single expansion primitive; state attention and KV share one
plan/arena/`CacheBlock` view, mirrored by the host tier. Specifically:

* No magic `prefix_granularity == 128` branches: the constraint is named
  `MXFP8_KV_SCALE_TILE_TOKENS`, defined in `recipes/plan.py` beside the scale
  field geometry it fixes and re-exported from `recipes/spec.py` for callers
  that read it as a token span.
* glm5's page→slot arithmetic lives in the mapping layer
  (`attention/page_table.py::build_prefill_kv_workspace_slots`), not in the
  model.
* The state backends read a state group's two table slots and nothing about
  a span — asking such a group for `page_size` or `block_granularity` is a
  `TypeError`, since it has no rows.
* `CacheGroupSpec.__post_init__` shape-checks spec geometry at construction:
  `history` declares positive row geometry, `state` declares none and
  `full_history`, and each family is held to its shape and retention. The
  C++ `CacheGroupConfig::Validate` refuses a sliding `State` group at the
  bridge.
* Group consumption is claimed positively, from one declaration: each
  consumer takes exactly the delivered `block_tables` entries for the
  groups it serves. The router builds a leaf for each claimed attention
  group and fails a live batch missing any of them. QSA's indexer claims
  its compressed/recent history groups separately; it does not instantiate
  attention leaves for them. State consumers (Mamba/KDA, PLE, Inkling conv)
  index the dict by their own group ids, as does the V4.1 backend for the
  several groups one V4.1 layer reads at once (its pool view reports
  no `PagedAttention` binding and no router leaf). Mamba's group set comes from
  its recurrent fields, so a PLE state group cannot arm its verify
  state. `cache_consumer_attn_kinds` remains the boot-time coverage
  declaration (`validate_scheduler_config`). Extra delivered groups ride
  through untouched; a table for a group the bound pool never published
  fails loudly.
* The logical→physical conversion has ONE home per pool view:
  `CacheGroupRouter` (`backends/paged/router.py`) learns each group's
  `block_granularity` and each leaf's `kernel_page_size` into one
  `CacheGroupGeometry`, expands the bridge's raw block tables into
  kernel-page stacks, and derives every KV write location — extend spans,
  the decode/verify window, and the drafters' published step windows — from
  those same tables (`backends/paged/write_locations.py`, pure functions). Paged
  leaves see kernel vocabulary only. The bridge's per-group table views
  (`CacheBatchMetadata`) are the router's input — block vocabulary in,
  kernel pages out, one expand launch per group. Models and the runner never
  compute locations — `write_locations(layer, mode)` addresses authoritative
  history, and `forward_write_locations` supplies the attention prologue's
  writes (`unified_path.md`, "Write locations have one owner"). Sparse
  offloading prepares separate compute writes with `prepare_sparse_kv_access`;
  the router uses those slots for both prologue and leaf dispatch (see
  "Sparse KV offloading and physical storage").
  QSA's indexer reuses `GroupTableStacks` with `kernel_page_size` equal to
  each group's `block_granularity`. This ratio-one fill copies stable raw
  table views and clears holes/padding; it does not add another subdivision
  convention or derive its addresses through a dummy attention leaf.
* The slot *arithmetic* itself lives in the mapping layer as one invariant
  (`table[req, pos // P] * P + pos % P`, which is page-size invariant): the
  router's stacked window/span math (`backends/paged/write_locations.py`,
  failing to slot 0 — the reserved dummy page).

### Principle 6 — provenance discipline: fixed

* The contract's `prefix_granularity` comes from the memory plan
  (`kv_cache/arena.py` builds the runtime contract from
  `plan.prefix_granularity`, never from pool geometry). ✓
* Field dtypes come from the memory plan. `CacheFieldSpec`/`CacheFieldLayout`
  carry `dtype` (a name; `plan.py` stays torch-free because the plan travels
  the PD wire) and `element_size` derives from it, so byte geometry and dtype
  cannot disagree. Recipes name each field's dtype where they already know it,
  through `cache_dtype_name` or `scatter_stored_dtype_name`; the latter
  holds the one substitution rule — fp8 collapses to `uint8` for fields
  written by elementwise scatter, because `index_put` has no fp8 kernel,
  while fields written through dtype-aware kernels (MXFP8) keep their fp8
  view. The contract carries no parallel `field_dtypes` tuple. ✓
* The arena owns the allocation and materializes every planned field view in
  its constructor, so `field(field_id)` is a lookup with no dtype argument and
  no lazy-bind state. Ordinary history fields fold their page axis only when
  their leading extent matches the prefix grain; compressor state keeps its
  page axis even though its leading extent matches the group's row count.
  Offloaded history fields fold by their own physical row grain, preserving
  flat row addressing when that grain differs from the prefix grain.
  These are views of the allocation, never reshaped copies.
  `CachePool.store_dtype` means one thing: how a pool
  reinterprets *input* tensors before a write. A pool allocates nothing —
  `_bind_layer_planes` walks `plan.fields` once and arranges this view's layer
  window into the per-layer buffers its kernels read, with each subclass
  declaring only its `layer_plane_bindings`. Which planes a layer has is a
  fact of the plan (a state layer plans no `k`/`v`), and page contiguity is a
  plan invariant (`exact_page_stride`). ✓
* Every backend's `kernel_page_size` is registry- or config-sourced
  (`kernel_page_sizes.py`); the registry LCM validator checks explicitly
  configured values, and a backend that resolves its own registry default
  owns the divisibility check for it. ✓
* Two arena scalars, two roles, both derived from the plan:
  `CacheArena.prefix_granularity` (identity grain; contract publication and
  plan checks) and `CacheArena.kv_page_size` (KV arena geometry, read by
  row/slot/tile math in the paged pools and their consumers). ✓
* Cache geometry has one owner and no mirrors. `CacheArena` holds the
  allocation, the field views, the plan, the contract, and the geometry
  scalars; `CachePool` is a typed layer window that forwards nothing, so
  consumers write `pool.arena.plan` and cannot read a stale copy off a view.
  What stays per-view is what genuinely differs per view: the dtype these
  bytes are read as (a bf16 draft head over an fp8 target is two views of
  one arena), the layer-window offset, and the per-layer kernel buffers. ✓

### Principle 7 — one pipeline, declared once: fixed

* Every family's cache is built by `CacheRecipe.setup()`, the single place the
  four stages appear in order (see *The cache pipeline* above). A family fills
  in uniformly named seams and marks each with `@override`, so a renamed seam
  fails type checking rather than silently taking the base default. ✓
* The stage names and the function names are the same words: `group`, `pack`,
  `bind`. `pack` is capacity-independent — it describes one physical parent —
  and `bind` is the only place a parent count enters. ✓
* A group id is written once, in its spec, next to the fields that deposit
  bytes in it. `CacheFieldSpec` carries no `group_id` and `CacheGroupSpec` no
  packing: the declaring group is positional, and packing is the layout's
  answer, so neither can be stated twice and disagree. ✓
* The model side names no ids: a `PagedAttention` layer declares only its
  compute mask, and `bind_cache_groups` stamps its group from the pool's plan
  at startup, checking that the group's retention covers the mask (see
  *Storage vs. visibility*). Backends index their learned geometry by the
  bound id with no fallback (`CacheGroupGeometry.granularity_of` raises on
  unknown ids). Block drafters with attention layers use either target-owned full history
  or a draft-owned sliding group checked by `check_block_drafter_storage`.
  The ordinary and Kimi-K3 recipes give a block draft whose every layer
  slides its own window group through `CacheRecipe.draft_window_tokens`.
  V4.1's same-checkpoint DSpark uses the target SWA group's extra fields. ✓
* Capacity has three shapes and no more, and one place to read the scheduler's
  concurrency (see *The cache pipeline* above). ✓
* Kernel geometry does not live under the recipes package. DeepSeek V4.1's byte
  formulas, cache layout, and group-id vocabulary sit in
  `attention/deepseek_v41_geometry.py`, which the backend, model, and pool read
  directly; the recipe depends on it, not the reverse. ✓
* One kernel layout has one definition. The interleaved mxfp8 KV-scale planes
  come from `plan.mxfp8_kv_scale_fields`, which also owns the page-span and
  head-dim constraints that layout imposes, so no recipe restates the shape or
  re-checks the constraint. Target and draft attention layers in the Qwen GDN
  recipe use the same field builder with their own cache formats and head
  shapes. The FP4 format packs two E2M1 channels per uint8 payload byte and
  stores one E4M3 scale byte per 16 channels, inline in FlatKV and in separate
  scale fields in the plane-based layout. ✓

Verified end to end for this round: DeepSeek V3.2, R1, and V4-Flash, each
× {CUDA graph, eager} × {spec, no spec}, against pre-refactor baselines
(accuracy equal or better; speculative accept length within noise).

### Sparse KV offloading and physical storage

**Configuration and placement.** `ServerArgs.resolve_kv_offload()` normalizes
`--kv-offload-config`: target attention layer IDs, per-request hot capacity,
Host GiB budget and prefetch overlap. The plugin recipe interprets model
options, including `kv_offload_window_ring` from the flat `extra_server_args`, and
declares a `KVOffloadPolicy` with field IDs, verify width, reserved/ring rows
and selection dependencies. The common `CacheRecipe.setup()` binds request
slots and the extend chunk bound. Recipes without offloading support reject
an enabled configuration.

`CacheStoragePlan` binds the logical `CacheMemoryPlan` to physical regions,
field offsets and offload workspaces. Selected fields have authoritative
history in pinned Host regions; other fields retain their device placement.
`CacheArena` owns these regions and its `SparseKVOffload` engine, which owns
each selected field's hot buffer, GPU tags, LRU metadata, and transfer streams.
Allocation bytes are checked against the storage plan.

`arena.field(field_id)` returns authoritative history;
`arena.compute_field(field_id)` returns the hot buffer for an offloaded field
and the history view for other fields. PD registers the regions and publishes
each field's actual landing address. Transfer contracts validate plan/group
IDs and transfer policies; bootstrap schema identity excludes rank-local
addresses. Block clearing splits logical byte ranges through the physical
bindings. CuTeDSL clears mapped pinned Host ranges on the execution stream,
respecting outstanding GPU work. This Host history belongs to the arena;
the coordinator's L2 prefix cache has a separate ownership contract.

**Fixed hot capacity and admission.** For each offloaded field, let `S` be
the configured request-slot capacity (including null and graph padding), `H`
the ordinary hot rows per request and `R` the reserved/ring rows per request.
`compute_offload_capacity()` fixes the device row count to `S * (H + R)`,
rounded to the storage-page alignment.
Reserved capacity is measured in token rows; page rounding applies to the
complete allocation.

The device cache budget reserves this payload, persistent metadata, and a
conservative temporary-workspace peak before sizing device history. Remaining
device bytes and the Host budget bound the logical LCM capacity, including the
null parent. Probe and serving arenas cover every configured hot partition;
insufficient memory is a startup error. Each C++ request slot owns its fixed
hot partition throughout PD landing and execution, so request-slot allocation
and history-page admission provide the admission checks. Null and padding
requests are masked before installing tags or writing KV.

**Independent Host history.** With `independent_host_groups: true` in the
Lite offload config, a completely offloaded `full_attention` group has a
contiguous Host-only page ID space (tracked in the C++ scheduler as an
`l1_mapped_host_pool` separate from shared GPU LCM parents). Its budget covers
page zero and OS-page rounding of each field's mapping; startup CUDA-graph
probes validate the full budget and bind only the probe's working pages. C++
admission, eviction, prefill watermarking, and victim selection track each
L1 mapped host pool alongside the GPU LCM pool without cross-pool candidate
scanning, and reject unsupported GDS or Host L2 combinations explicitly.
The group's prefix location index starts at its own parent, not at the first
shared parent. Across every tier (Device L1, L1-mapped Host, Host L2, and Disk
L3), `PrefixCacheIndex::NumPinnedEntries` maintains its pinned-entry count in
O(1) directly on `CacheBlockControl`'s `1 <-> 2` ownership transitions via an
RAII binding (`CacheBlockPinnedCounterBinding`), so admission, metrics, and
clearability checks read pinned counts without walking the index; Host L2
entries also bind their `BoundaryTree::Node` pinned counter as the secondary
counter on `CacheBlockControl` for eviction. Each physical `CacheBlock` can
bind to at most one `PrefixCacheIndex` entry at a time. Closing a peer offer
updates these counters and runs unique-owner callbacks under the same
exclusive scheduler access as ordinary block release.
The normal scheduler tables and PD transfer manifests carry the pages of
each group, so the prefill and decode ranks may use different placements.
Device history, hot rows and metadata fit the ordinary device budget.

The arena uses explicit registration for independent groups on NVIDIA CUDA.
Non-NVIDIA platforms use the PyTorch pinned allocator. Coupled
capacity uses logical Host bytes, including the null parent. Coupled arenas
use explicit registration when the power-of-two allocations exceed the
budget and the OS-page-rounded mappings fit. Otherwise they keep the cached
pinned allocator and its allocation rounding. Workers prefault
pages under the GPU's NUMA policy, with one worker faulting pages per node.
Workers release the per-node lock before waiting for serialized CUDA
registration, while keeping the NUMA policy active. Every interior
registration boundary, including after a retry, aligns to both an OS page
and a KV page so a DMA operation never spans two registrations.

**Router access.** `KVOffloadAdapter` in `paged/offload_adapter.py` binds
router layers to offloaded fields and groups. It selects the group's kernel
page table and uses `seed_locations` to produce physical history/hot row
pairs. It retains the step's compute read/write mappings; the arena-owned
engine manages payloads and replacement state.

`write_locations(layer, mode)` returns authoritative history destinations,
including those used by Index-K. The model passes its canonical Top-K and
positions to `prepare_sparse_kv_access`, which returns projection destinations:
hot rows for decode, or ordinary history rows
for a field on device. The router substitutes the prepared hot read indices
and write locations at leaf dispatch; custom sparse attention paths that invoke
their own kernel directly can query `offloads_sparse_kv(layer)` and
`sparse_kv_read_indices(layer, selection)` to obtain the same prepared hot-row
mapping without reaching into private adapter state. An offloaded compute access
requires a prepare for the same step and forward family. Index-K and
shared-selection consumers keep canonical history IDs; models use the returned
destinations without accessing the engine's tags or constructing physical field
IDs.

**Lookup and replacement.** Each field has a request-private LRU permutation
over ordinary hot slots. A resolve processes the multi-query selection union
once: protect selected resident rows and ordinary current rows, allocate
unique misses from the oldest unprotected slots, then publish remaining old
slots, newly loaded slots, and protected slots in that order. Hits retain their
relative order. Reserved/ring slots have their own write placement and are
excluded from LRU replacement.

CuTeDSL hash lookup coalesces duplicate history IDs for physical loads. Unique
misses receive destinations in first-occurrence input order, while the mapped
attention inputs preserve order, duplicates, and masks. Hash tables use shared
memory where the kernel geometry permits it; larger tables and destination
scratch use the planned persistent GPU workspace. Slot reuse resets
LRU; accepted-prefix writeback leaves the selection-access replacement state
intact.

**Prefetch and writeback.** The recipe declares selection producer/consumer
pairs. `prefetch_sparse_kv` seeds a selected consumer and installs current-token
write slots on the execution stream, then schedules lookup and Host-to-hot
copies on the prefetch stream. The field's `ready` event covers payload,
mapped indices, tags, and LRU. The consumer still calls
`prepare_sparse_kv_access`, which joins that event before consuming the hot
buffer. Fields without a scheduled prefetch resolve on the execution stream.
LongCat2 shares selection from each even attention layer with the following
odd layer; prefetch applies when that consumer is offloaded and overlap is
enabled. The available overlap depends on intervening compute and stream
dependencies.

The executor calls `prepare_cache_batch` before the target forward and
`writeback_accepted_kv` after verification. Decode writes only accepted target
input rows to authoritative Host history. The write stream waits for forward
work, and the execution stream joins `write_done` before completion or request
slot reuse. Batch lifecycle hooks broadcast to child backends.
`invalidate_cache_residency` fences transfer streams and resets hot tags,
seed flags and LRU for reused slots, preserving authoritative history and
scheduler-owned blocks. PD transfer completion gates the first seed.

**Capacity abort.** Offloading disables the retraction snapshot pool. It
uses the scheduler's existing no-pool path: a quiescent capacity victim is
aborted, its cache blocks and request slot return to their allocators, and
the blocked grant can proceed in the same plan. The runtime reports a
`CapacityAbort` finish to the client. It never suspends or resumes that request.
Explicit snapshot capacity and forced-retraction options are rejected.

Authoritative Host history follows the logical blocks' lifetime. The hot
payload is a fixed allocation; releasing a request slot makes that slot's
partition available rather than freeing the serving arena. Before a new PD
owner uses it, `invalidate_cache_residency` fences transfer streams and
clears tags, seed flags, and LRU. Accepted writeback is joined to execution
before completion, so page and slot reuse cannot race its writes. Offloaded
arenas support neither L2/snapshot copies nor local recovery prefill.

The LongCat2 plugin supports PD decode with PP=1, unsplit KV rows and
KVStore disabled, using the target router directly. Local offloaded prefill
and mixed-arena sleep/wake are unsupported. Eager and CUDA-graph decode
use the same batch, access, and accepted-writeback hooks; execution details are
in `unified_path.md`, "Sparse KV offloading".

<a id="diagnosing-prefix-cache-misses"></a>
## Prefix cache miss diagnostics

For a diagnostic replay, setting `TOKENSPEED_PREFIX_CACHE_DIAGNOSTICS` emits
one `PrefixCacheDiagnostic` line per successful first admission. The snapshot
is taken before admission can evict blocks and includes the request ID, actual
resume boundary, KV-only boundary, group names, prompt chain hashes, and candidate boundary rows
`[tokens, device_missing, host_missing, union_missing]`. Each mask uses bit `i`
for cache group `i`; replayable groups are excluded. Full KV requires the whole
prefix, sliding groups their lookback, and State groups their checkpoint at
that exact boundary. Union availability permits arbitrary Device/Host mixing,
so a zero union mask is an optimistic physical availability bound, not a claim
that the tier-suffix matching rule can resume there. Missing entries do not
by themselves distinguish never-published data from evicted data. The hashes
let an offline analysis confirm shared full pages against completed earlier
turns, independently of trace estimates. The extra walk and logging are for
attribution, not performance measurement; leaving
the environment variable unset omits both and changes no cache policy.

## Session cache hints and native capacity reports

A request may carry `cache_session_id` as cache ownership metadata. It does not
change tokens or introduce implicit append semantics. The native scheduler tags
published Device/Host prefixes with a shared session owner. Reuse by a different
session, or by an untagged request, removes exclusive ownership permanently for
that entry so a session hint cannot penalize shared prefixes. Device hits and
publications apply the same ownership rule to existing Host copies before
refreshing their recency, so shared copies no longer inherit the old session's
demotion. Refreshing retained checkpoints at request finish preserves their
session ownership; it does not count as reuse by an untagged request. Prefix-index
mutations require an explicit owner, including `nullptr` for untagged reuse, so
callers cannot accidentally clear ownership by omitting an argument. Both request ingress and the
`demote_sessions` RL call reject session IDs longer than 4096 UTF-8 bytes.

`DemoteSessions` takes explicit session IDs and an `ended` boolean. It lowers the
LRU epoch only for exclusively owned, currently unreferenced cached blocks. It
never invalidates KV or releases blocks held by active requests or transfers.
Demoted data remains matchable and is promoted on reuse. Ending a session also
suppresses its exclusive pending/new Host stores; transfers already submitted
complete normally. Reusing an ended ID creates a new owner generation. The
returned demotion count includes only blocks whose LRU epoch actually changed.
Already-demoted blocks are not counted again unless later access promotes them.

An independent set of requests may additionally carry `cache_group_id`. When
nonempty, it owns the request's cached prefixes instead of `cache_session_id`;
the session still identifies only its own request lifecycle. Cache group and
session IDs are separate namespaces, so ending a cut or a session whose ID
happens to equal the group ID cannot age that group's cache. Prefix matching
continues to use token content and the normal model/cache namespace: the group
ID never proves a hit, changes request tokens, or enables implicit appends.
Every first-admission attempt, including the retry after lone-request
compaction, carries the same session and group IDs so relocating hit blocks
cannot change the cache owner selected by the request.

`demote_cache_groups([{cache_group_ids, ended}])` applies the same bounded LRU
hint to explicit group owners. Callers must not translate each member's
completion into group completion. With no reliable group-end notification,
omitting the hint is safe: group caches remain subject to ordinary eviction,
without a group-wide pin or retention promise. Reuse across different groups
or by an ungrouped request removes exclusive group ownership, as for sessions.
The existing state-checkpoint and replay constraints are unchanged. Restricted
State models still require the P/fused role's in-forward checkpoint flag and
legal model-defined grain; the D role does not publish those checkpoints.
A group tag does not synthesize missing intermediate states, pin every cut's
prefix, or guarantee a hit. See `scheduler.md` for the input-checkpoint boundary
and retention rules.

Owner registries hold weak references. Request access handles and live cache
entries own the tags; reclamation releases them. Periodic sweeping bounds
expired registry keys, including workloads that create a new group per batch.
Both group ingress and the group demotion API enforce the existing 4096-byte
ID bound, and control batches contain at most 4096 nonempty IDs. Group identity
must include the caller's model/weight epoch when IDs can repeat across weight
updates; normal cache flushing and storage-version isolation still apply.

`GetAdmission.cache_group_contract` advertises this ownership contract as `1`.
The appended field defaults to `0` when an older native engine omits it; callers
requiring group ownership must verify support on every participating rank before
sending grouped requests. A newer wire crate alone does not prove engine support.

`GetAdmission` reports live request slots, available/total physical LCM blocks,
Host capacity, waiting/retracted counts, and a contract-versioned capacity curve.
Contract version 1 rounds token lengths up to 1024-token buckets and uses the
native capacity model across full-history, sliding-window and state groups.
Changes to the bucketing contract require a corresponding version bump. Consumers
must not derive physical demand by dividing token counts by a page size. Snapshot
collection is an explicit control operation; the allocator scan is not added to
each forward.
The transport identifies each reply's DP rank, independent of reply arrival order.

### Shared-store publication receipts

`get_shared_prefix_publication` is a bounded, read-only control query. Its body
contains a nonempty `query_id` (at most 256 UTF-8 bytes), actual `input_ids` (at
most 1,048,576 i32 tokens), and an exact positive `max_prefix_tokens` no larger
than that input. Each attention-DP reply echoes the nonce and identifies
`dp_rank`; a router must select the DP that actually processed the producer and
reject a late reply with a different nonce. Capability is advertised separately
as `GetAdmissionReqOutput.shared_prefix_publication_contract == 1` and
`shared_prefix_storage_enabled == true`; absent fields on an older engine mean
unsupported, not successful publication.

Contract version 1 requires exact prompt-end publication. With State groups,
`--enable-state-checkpoint-in-forward` can omit the prompt-end checkpoint in
favor of an earlier checkpoint (for example, 20 instead of 22 with a page of
4 and a prefill budget of 8). This combination advertises
`shared_prefix_storage_enabled == false` and publication queries return
`unsupported` immediately, even for aligned boundaries or under pressure.
Routers must reject grouped publication waiting during their capability check;
turn the flag off to use this contract with unrestricted State groups. Ordinary
local caching and shared-store QUERY/GET/PUT remain available. A future protocol
that waits for an earlier checkpoint must report the actual published boundary
and verify every State and KV dependency there; it cannot relabel that receipt
as publication of the full prompt. Models without State groups are unaffected.

A `published` result requires successful **retired PUT or accepted GET** receipts, agreed across
the producer's cache-owning replica ranks, for every immutable object needed at
that exact prefix: full KV history, each non-replayable window, and every State
checkpoint. Device hits, Host hits, prefill completion, pending D2H and queued
PUTs are not publication evidence. A GET counts only after replica agreement,
native retirement, and acceptance into Host cache; detached or cancelled reads
do not count. This lets a later producer reuse confirmed historical objects
without writing them back merely to manufacture a receipt. The query uses the normal chained token
hashes and checkpoint geometry; a group identifier cannot establish a hit.
`confirmed_prefix_tokens` equals the requested boundary only for `published`,
and is zero otherwise. A boundary that violates restricted State checkpoint
geometry is `unsupported`, not `pending`: retrying cannot make it publishable.
This query neither creates intermediate checkpoints nor changes model numerics.

Receipts have the storage metadata budget, hold no block references, and are
forgotten on all-tier cache flush, which increments `cache_epoch`. The reply
also includes the executor's actual `storage_namespace`, including weight
versions. Known object failures invalidate matching receipts. `pressure` reports
blocked storage progress, `too_large` reports a complete dependency larger than
the metadata budget, and `unsupported` reports a missing publication path or an
unsupported checkpoint boundary. A router must not retry `unsupported` or
`too_large`; it must bound its polling deadline for `pending` and fall back to
ordinary execution on unavailable storage or cancellation. Queries keep no
per-request wait state.

A receipt proves past publication, not permanent residency: shared-store
eviction can occur after the reply, and bounded receipt eviction can produce
conservative misses. Consumers still perform the ordinary storage query/GET and
validate complete dependencies before using any cache. This protocol requires
a real shared KV Store with compatible key namespaces and cache layouts;
Mooncake PD transport or weight transport alone is insufficient.

Cross-instance discovery of a non-page-aligned checkpoint also needs its token
boundary: an empty consumer cannot infer another instance's tail index from a
content-addressed store. `shared_prefix_tokens` supplies at most 64 positive
candidate boundaries shorter than this request. The native matcher hashes each
candidate from this request's actual input and considers it only within the
ordinary replay/logprob cacheable bound. Hints are request-local, do not insert
global tail metadata, do not limit an existing longer local hit, and confer no
ownership or residency. Candidate enumeration skips boundaries that violate
any State group's checkpoint granularity, including hinted tails and page
boundaries inside a restricted segment. A hint cannot make an otherwise
unusable State checkpoint eligible for an optimistic storage query.
Query/GET still requires all Full, State and window
objects; diverging prompts therefore cannot reuse a checkpoint solely because
they share a group or boundary length.

## Deferred recurrent state workspace

Deferred GDN payloads are execution workspace, rather than a cache group:
they never enter prefix matching, tier storage, retraction images or PD
transfers. Two batch-sized banks retain replay inputs until the next forward
consumes them or materializes dropouts. Only the small slot/generation records
are slot state, owned by `GdnPendingState` through `SlotStateExporter`.
Export and import reject records that still name a pending payload.

The runtime retires replay before reading or reusing its old State block or
request slot. It materializes the state at a request exit to cover published
checkpoints and snapshots. Until then the bank and live block together
describe the logical frontier. This adds no State slot or cache span.

Retained GDN history uses `RequestSlotLayout(max_bs).capacity` rows, the
same execution-slot layout as KDA. Each row owns its accepted count,
pre-convolution ring and head. The default Triton verifier also stores FP32
records for normalized keys, corrections and log decays per row.
The workspace keeps its addresses and
contents in the restorable `attention_state` region across `weights`
release and resume. A prefill continuation restores recurrent history into
its gathered input before the scan writes the next dense checkpoint.
A retraction plan names live pages by group and execution slot. The runtime
writes accepted state into those pages before snapshot, then clears the
slot. The snapshot carries the dense pages, and the recovered request
starts with an empty history slot.

## Hybrid recovery eviction

Under pressure, `PublicationPreview` describes the completed components that
the admission will publish. It reuses `CompletedBlockRanges` and the recovery
resolver. It keeps the hashes of recoverable checkpoints and the locations
their routes need, without copying the completed token span. A new intermediate
State can shorten a descendant's fallback and reduce its exclusive suffix
before the next victim is chosen. The preview changes no live registration,
stamp, watermark or reference count.

Producer-owned preview points cannot fund capacity. Their exact component
locations, canonical duplicates and required route dependencies are excluded
before building request-reclaim candidates. Admission and compaction share
that exclusion; a failed plan discards the preview. Publication commit remains
the only operation that creates readable cache identities.

Typed residency, reserved-promise and checkpoint-use events connect existing
RAII owners to dependency metadata. Peer use and last-use release retain
distinct causes without a second event queue or allocator.

Recovery availability counters update with the index and are sampled in O(1).
Metrics distinguish Host-loaded KV suffix tokens from the additional resume
tokens supplied by Host State. Neither is a historical-compute missed-token
oracle. Selection time counts committed plans; failed attempts leave retention
statistics unchanged.

Physical release counters belong to the pools: dropping a cache reference
does not increment them while a request or transfer still owns the slot.
The last child owner increments its group's slot count; emptying the parent
also increments that group's parent count, before the parent can bind to a
different group. These counters include all release paths, not only GDS, and
are exposed by group and tier without scanning the cache.

At native debug log level, pressure plans keep transient GDS score
observations (stamp, fallback, relief and cause) and emit them only on commit.
Rolled-back trials discard their observations. This trace and the existing
peer estimation-error histogram support attribution without introducing
per-prefix Prometheus labels or a permanent decision journal.

Physical victim sets carry only their members and removal semantics.
`PlannedEviction` owns GDS commit metadata once per plan; LRU selections
allocate none. Moving or abandoning a selection has no cache side effects.
Commit prepares required Host reservations and records fresh rejection before
Device removal, then applies the plan's watermarks, statistics and trace once.
Host-only plans still commit even when they remove no Device blocks.
Admission skips the eviction call only when both physical victims and GDS
commit metadata are absent; publication and allocation still run normally.
The member arena outlives the selected sets, and each compaction retains its
own plan through placement. Selection order, cascades and write-back segment
boundaries remain the planners' decisions.

`--prefix-cache-evict-policy lru` retains legacy Device and Host retention and
segment policies. `gds` requires State groups and explicit finite prefill
cost coefficients D > 0, E >= 0. It shares logical retention across Device
and Host. Published Disk data participates in recovery, but future Disk
capacity and unfinished cleaning do not guarantee retention. Retention rejection never
rejects the producing request.

`CheckpointTree` owns lineage, freshness and reuse stamps. `BoundaryTree` owns
the shared prefix topology, tier residency counts and checkpoint dependencies.
Recovery routes are resolved from these trees when a plan needs them, so there
is no second registration index to destroy with the cache groups. LRU does not
register ranges. Matching and planning share the exact-boundary resolver: one
Device-prefix/Host-suffix split, whole tails on one tier, independent State
groups and required windows. Arbitrary per-key tier unions are invalid.

With Host, a pressure plan overlays hypothetical residency changes without
mutating the index. Overlay mutations refresh only routes watching changed
ranges; untouched ordinary routes read the resident result. Copy alternatives
are resolved separately. A plan reuses its coverage until residency or logical
survivors change, and rollback restores coverage with the route overlay.
Placement may remove a duplicate or reserve a migration;
only the joint logical choice may lose a recovery identity. Every originally
ready, Disk-recoverable or guaranteed-pending survivor must have a legal final route. Physical
eligibility, heavy-path coordinates, coverage and selection remain plan-local.
The no-Host planner retains its versioned heap and explicit block fallback.
There is no persistent selection heap or constant-time pressure guarantee.

Host placement builds coverage before a pressure trial's snapshot, so a
rejected trial restores the same coverage rather than rebuilding it for the
next demand. Demand alone does not change coverage; residency and survivor
changes still invalidate it, except that removing a Host copy unused by every
selected surviving route preserves that coverage. The route overlay still
records the removal; subsequent rows reuse the unchanged selected paths.
Device removal, logical loss and Disk-backed replacement retain their normal
coverage invalidation. Free capacity needs no snapshot. Without a Disk
pool, placement skips the clean-copy scan entirely. Within one Host plan, a
failed single-block demand can be reused for the same group and ownership
bucket until any segment succeeds. Other groups and buckets are still tried;
multi-block failures are not reused as single-block failures. No refusal is
remembered across plans, and rejection counters still count every refused row.

Optional Host placement keeps the complete cross-tier recovery view but builds
only Host physical candidates. It cannot remove Device copies or choose a
logical victim, so it needs neither the Device candidate census nor the Device
held-State scan. Plans that permit logical loss, Device admission, compaction
and cleaning retain both tiers' candidates and held checks. This changes the
metadata prepared by the same planner, not its placement or retention rules.

Device pressure first tries eligible copy-only releases across the candidate
census before migration or logical loss. Each release must preserve complete
routes, including the single Device-prefix/Host-suffix split; a same-key Host
copy does not prove safety. This pass creates no Host demand and advances no
watermark. It checks only routes watching the candidate's leaf, stops at the
first broken route, and changes the shadow only after every affected route
passes. Required keys without backups fail before route resolution. One
physical capacity shadow tracks relief incrementally; trials neither clone
the growing plan nor scan unrelated checkpoints. LRU and no-pressure admission
are unchanged.

Remaining preservation trials may reserve Host capacity. Failure to preserve
cache content is not itself an admission failure or fresh rejection: the
latter requires a separate logical score comparison. If the joint heuristic
stalls, retain the initial safe Device releases, discard its later tentative
Host victims and reservations, then retry without migration. Ordinary Device
losses use Device scores. If held State or shared dependencies leave no eligible
whole unit, reclaim the complete eligible Device census through the same
physical ownership and protected-input constraints. Record every route actually lost by that fallback;
a held State does not pin otherwise unowned history. Only actual insufficient
group/bucket capacity may fail this retry. Exceptional block fallback has no
finite single-unit exclusive score and does not advance either watermark.
Failed attempts leave both tiers and committed statistics unchanged.

For pressure in tier t, rank an eligible point by
`stamp_t + C(fallback, position) / relief_t`, where
`C(a,b) = D*(b-a) + E*(b-a)*(b+a)/200000`. The joint fallback is the nearest
surviving usable ancestor without Disk. With Disk, subtract the point's read
cost from the cheapest surviving ancestor's read-plus-prefill cost, including
cold recomputation, and clamp the benefit at zero. Relief counts exclusive eligible slots in tier t,
weighted by `1 / packing(group)`; cancelling proposed Host copies also
relieves Host demand. Group/bucket `Fits` remains authoritative. State copies
identify a logical point, but its KV stays when another survivor needs it.

Device and Host have independent watermarks. Only committed normal logical
choices advance the pressure domain's watermark. Strictly cheaper fresh
points may be rejected without advancing it. Pure migration, duplicate
removal, copy ACK and optional-copy rejection do not age logical retention.
Committed use and last State-owner release refresh both domain stamps;
read-only probes do not. A failed preview changes neither residency nor stats.

Write-back first reserves all required Host destinations and holds existing
Host dependencies, then removes Device copies in dependency order. Required
pending registrations are owned by `PendingHostStore`; an unreserved optional
record is not a promise. The drain consumes reservations and publishes after
ACK. Sources keep the existing unpinned, stream-ordered eviction contract.
Extra dependencies may be copied while their Device copies remain. Physical
releases, reserved copies and logical losses therefore have separate counts.

Write-through publication uses optional Host admission: free or safely
reclaimable copies only. Skipping a replica preserves Device publication.
Sources stay pinned until ACK; pending copies cannot supply Device capacity.
After ACK, Device duplicate removal can use the legal Host route. This mode
does not implicitly enable eviction write-back. Host-only allocation also
uses the joint policy. Fixed-slot compaction clears only a safe duplicate or
orphan rather than bypassing logical selection. Explicit lifecycle cleanup
remains separate from pressure ranking.

Superseded-checkpoint hints do not override GDS on either tier or in-flight
stores. Imports hold metadata through their owning transfer. Metadata alone
makes no recovery point readable.

Disk is a third physical cache tier below Host. The BoundaryTree and GDS ranker
track published Disk residency and distinguish a ready memory route from one
requiring prefetch. Read cost is the explicit per-block fixed cost plus the
aligned Host block bytes times the byte coefficient; unique logical blocks
across groups are summed consistently by every scheduler. Ordinary admission
still requires Device or Host data. Losing a Disk-only dependency invalidates
affected routes and updates Disk recovery statistics without advancing the
Device or Host watermark.

Host placement reclaims dead entries and usable Device duplicates before
safe same-key Disk copies, then considers dirty logical losses.
GDS trials these removals through the resolver and ranks clean copies by added
read cost per Host relief. Legacy block placement shares the segment planner's
Device KV duplicate checks, including the contiguous prefix and sliding-window
constraints, and includes every unpinned State sibling in copy classification.
A Disk prefetch checks credits before planning, pins exact Disk sources,
and reserves a complete Host boundary transactionally. A failed boundary evicts
nothing. Existing warm Host dependencies are protected during allocation;
admission probes again after I/O. Arrival alone is not checkpoint reuse.

Both GDS and LRU cleaning derive useful dirty closures from the current Host
residency in their active Host eviction order, then write their history before
State. Both maintain a free-plus-clean reserve of whole LCM parents bounded by
Host capacity and the configured write credits (`max_write_host_blocks`
converted to whole parents via ceiling division by the densest Host packing).
Candidate selection is plan-local; each cleaning pass rediscovers copies made
dirty by Disk loss. Both policies respect the write-operation limit and reserve
foreground read capacity. Cleaning length and reuse gates apply to the
candidate tip, never to its required ancestors, and gated candidates are
rediscovered from residency on a later pass once they qualify. A published Disk
tip remains eligible when its lost ancestor copies need cleaning again: new
Disk entries do not inherit Host's tier-local reuse bit. Neither policy queues
write-back ACK notifications (`QueueCleaning` is a compatibility no-op and
`max_queued_cleanings` / the queued-cleanings gauge remain for config/metric
compatibility and report zero), so unused notifications consume neither queue
space nor the dropped cleaning counter. Rank compressed paths / checkpoints
before expanding candidate keys, and place candidate branches incrementally
until write credits are filled so later branches never pin Disk parents away
from higher-priority branches. Published Disk prerequisites remain held during placement and I/O; under LRU,
history Device prerequisites strictly remain on Device and tail lifetimes stay
valid across both issue and ACK, while State prerequisites may independently
fall back to Disk. Cleaning skips Disk eviction of counted Disk-clean Host
parents (and stops when Disk is saturated by clean reserve), preventing
clean-reserve thrashing. Under LRU, `CleanReserveStatus` scans lowest-packing
groups first and also counts whole Host State parents whose checkpoints are
unpinned and demoted (`VictimClass::kDemoted`, which `planHostSegments` evicts
ahead of `VictimClass::kClean` without Disk copies) toward the clean-reserve
target, while excluding non-Disk demoted parents from
`counted_disk_clean_parents`. Pending writes do not count as prerequisites, and
failed placement stops at the first infeasible row so only the
dependency-ordered prefix commits Disk evictions. Repeated Disk write errors
enter an exponential tick cooldown that probes periodically and resets on any
successful Disk write. Separately, empty cleaning scans (no branch placed while
below the clean-reserve target) enter an exponential tick backoff (`8` to `256`
ticks) so sustained short, un-reused, demoted, or pinned Host traffic does not
rescan the Host pool every tick. Backoff wakes immediately on Disk membership
mutations, qualifying Host inserts (State-only under LRU hybrid), dirty repair
ancestor inserts beneath existing Disk entries, qualifying Host first
acquisitions (`require_reuse_for_cleaning`), qualifying undemotions, monotonic
`pending_host_key_settlements` changes when pending Host stores were observed,
and Disk operation completion/detach; after `3` consecutive signal-triggered
wakeups that still place zero blocks, the wakeup-storm breaker enforces the
exponential cooldown unconditionally until expiry or placement/completion.
Fallback LRU repair scans bound both raw RB-tree steps and surviving dirty
repair candidates per tick and rotate a resume-epoch cursor across ticks so
newer repairable ancestors behind thousands of older clean entries are reached
without starving or stalling a single scheduling step. Superseding a checkpoint
can cancel queued LRU cleaning or suppress publication of an issued write.
Issued buffers retire at ACK.
A newer real use cancels an older demotion. Failed reads invalidate only their
exact source incarnation, even if another I/O owner still holds its bytes.

`host_cache_stats().gds_evictions` and serving metrics distinguish logical
loss, fresh rejection, Device releases, Host reservations and optional-copy
rejection. `tokenspeed:gds_watermark` and `tokenspeed:gds_host_watermark` report
the pressure-domain watermarks. These diagnostics do not drive scheduling.


An in-forward checkpoint may carry one CPU production receipt with its extra
State block count. It owns no cache blocks. Committing fresh logical rejection
charges that receipt once, before removing the checkpoint. Preview failure,
replica rejection and migration do not charge it; natural checkpoints never
inherit whole-forward cost. Runtime producer bytes and GPU cost are currently
unmeasured and reported explicitly, rather than assumed to be zero.

Optional prefix-load telemetry records one copy-stream event interval per local
batch after prerequisites and transfer-table preparation. Normal completion
polling retires it without a new synchronization. Request records share a batch
ID and carry its duration only once, together with resolved transport, group
row counts and payload bytes. Unsupported timing devices report no duration.
These observations do not alter admission or retention. Full planning-attempt,
cleaning and dependency-mutation profile spans include failed attempts; the
committed-plan time counter alone is not total cache or scheduler CPU time.

### V4.1 prefill Indexer packed-history scratch

KVP Indexer history materialization may retain its packed result within one
model forward. This is disposable execution scratch, not a prefix-cache entry
or request state: LCM pages remain authoritative and no scratch survives a
forward boundary or retraction. The backend clears it on pool publication,
metadata replacement, global writes, and forward begin/end. Standalone stages
clear it before use as well.

Reuse keys are canonical owner, request index and history row count. Query
counts and scoring-window counts are deliberately absent: ranks with no local
queries still visit the request and participate in its first gather. Repeated
local scoring windows reuse the same packed bytes, including page-local scales
and the zero null page. Reindex can reuse K but still computes its own scores.
Decode keeps its existing fixed-shape materialization and local-index paths.

Retention is bounded by the packed size of one maximum-context ratio-1 history,
charged separately to prefill KVP workspace. Eviction uses the common sequence
of canonical request keys, with consecutive duplicate visits permitted across
ranks. Requests larger than the reservation fail rather than silently taking
rank-dependent fallback collectives. This requires identical owner/request
traversal and cache invalidation on all members of the KVP group.
