# Embedding kernels

Callers use `apply_rope` or `apply_qk_norm_rope`; both dispatch through the
`embedding.rope` registry. Backend implementations advertise the layouts and
fusions they support, so model code does not select vendor kernels directly.

Portable Triton implements QK normalization together with RoPE for complete
cross-vendor coverage. More specialized solutions may replace that kernel when
their shape and backend traits match.

## Vocabulary-shard gather (`vocab_shard_embedding`)

One gather resolves a vocabulary shard's mask, local index and the zero rows
of other shards' ids; the caller owns the collective that sums the shards.
With `out` (a contiguous `[*ids.shape, D]` tensor of the weight's dtype) the
rows land in caller memory, such as an all-reduce's producer-direct buffer
(`VocabParallelEmbedding`), so the reduction reads them in place.

## Host-table row gathers (`host_gather.py`)

`uint8_row_gather` and `mxfp8_row_gather` read rows of a table kept in pinned,
`cudaHostRegister`ed or `tokenspeed_kernel.host_memory` host memory through a
device-visible pointer. Random rows are bound by address translation, one host
page per row, rather than by PCIe bytes, so a table that needs several fields
per row should keep them in one packed row and gather it whole: a gather per
column view translates every row again. The GPU translates host memory with
the pages that back it: a registered tmpfs file's base pages (64 KiB on 64
KiB-page aarch64 kernels, where a 100 GB table spans 1.5 M GPU pages), against
2 MiB for `host_memory`'s host-NUMA cuMem memory, which the processes of a host
can also share.

`mxfp8_row_gather` reads `[D E4M3 codes | D/32 UE8M0 scales]` rows and writes
them as a GEMM's group-32 MXFP8 activation: the codes and UE8M0 scales that
quantizing the dequantized BF16 rows (1e-4 amax floor) would produce, without
materializing BF16. When a host table is consumed exclusively through MXFP8
gathers, `canonicalize_mxfp8_table` rewrites its rows in place once after load
(zero extra persistent host memory) so `canonical_mxfp8_row_gather` can copy
the pre-canonicalized bytes and scales directly on every forward without
repeating the FP8->FP32->amax->FP8 round trip. When `D` is a power of two divisible by 128 and the table base pointer, row
stride (`table.stride(0)`), and output buffers are 8-byte aligned (4-byte
aligned for canonical scales), `canonical_mxfp8_row_gather` and
`group_mxfp8_row_gather` transfer codes as 64-bit words and four-group
exponents as 32-bit words, packing `_ROWS_PER_PROGRAM` rows per program with
streaming `evict_first` loads for host reads. When the same inputs are 4-byte
aligned rather than 8-byte aligned—such as contiguous `D = 128` tables whose
packed row width is 132 bytes—both gathers transfer codes as 32-bit words with
the same 32-bit exponent loads and `_ROWS_PER_PROGRAM` packing instead of
falling back to bytewise loads.

Both gathers write the scales in the layout their GEMM reads, which the caller
names explicitly (`scale_layout`): `"canonical"` is contiguous uint8
`[tokens, columns * D / 32]`, which every MXFP8 GEMM path takes. `"packed"` is
int32 `[tokens, columns * D / 128]` words, four group exponents per
little-endian word, MN-major with strides `(1, pad4(tokens))`: the layout the
group-32 quantizers write for `fp8_projection`, which reads it without a
scale-repack pass. Packed scales need `columns * D` divisible by 128; a word
may hold the exponents of several lookups, so the gather writes them bytewise.

Large `mxfp8_row_gather` lookups (at least `_SORT_MIN_ROWS` rows) sort the ids
first, so neighbouring rows share GPU page walks, and read each distinct row
once: the first entry of a run of equal ids reads the host and a device-side
copy fills the rest of the run. Sorting stays on the device, so the launch
grids do not depend on the ids. Each program of the sorted path reads several
rows at once to keep more host reads in flight. Smaller lookups keep one
unsorted row per program, where sorting would cost more than it saves.

### CUDA Engram groups

`group_mxfp8_row_gather` reads canonical rows from a group of CUDA FABRIC
shards. Sorting by row would concentrate simultaneous reads on the same
owner. Aligned vector lookups keep token order and issue the code and scale
loads together. Narrow or unaligned rows use the ordinary canonical gather.

Small lookups read every entry directly. Larger lookups share repeated reads
using a temporary hash table. The threshold counts tokens times hash columns.
It is lower for host NUMA shards than for HBM because each remote host read
costs more. Each bucket holds the first input position that claimed it.
Only entries whose full row ID matches that position reuse its output.
Collisions therefore cost extra reads without changing the result.
The bucket array is capped at 8 MiB, with one additional int32 position per
lookup entry. Both buffers are local to the call.

## Ascend peer Engram tables

On Ascend 950, `--engram-group-size` selects HBM row sharding with
DeepEP-Ascend across one engine in a single scale-up domain. Each worker
loads only its local E4M3 and UE8M0 checkpoint rows. Once all workers publish
the immutable tables, TokenSpeed releases their CPU staging storage. Each
Engram layer fetches its global hash IDs from the owning NPUs. The native
FP8 projection consumes the retrieved E4M3 codes and packed UE8M0 scales.
Invalid IDs yield zero codes and unit scales. BF16 consumers expand the
same retrieved rows. Each chunk owns its result before the next fetch
reuses the receive buffer, whose capacity is bounded at startup.

For host offload on Ascend 950, the writer fills a shared packed table and
each worker registers its mapping with CANN before the first gather.
`host_uint8_row_gather` reads the registered address directly. Small batches
read one host row per ID. At 32,768 IDs the Ascend implementation switches
to sorting on the NPU and reads each distinct valid row once. A second
kernel fills duplicates from device memory in their original positions.
Negative and out-of-range IDs return zero rows.
