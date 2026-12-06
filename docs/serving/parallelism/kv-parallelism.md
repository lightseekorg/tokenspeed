# Configure KV parallelism

KV parallelism (KVP) shards full-history KV pages to increase KV capacity per
GPU. Choose the related compute layout separately for decode and prefill.

## Distinguish the context-parallel layouts

Three context-parallel terms appear in this project, and they name different
things:

- **KVP** (KV parallelism) is a *storage* layout: the full-history KV cache
  pages are sharded page-cyclically over a consecutive subgroup of attention
  TP by virtual block id, so each rank stores `1/N` of every request's pages
  and the KV capacity per GPU grows by `N`. `--kv-parallel-size N` selects it;
  `mapping.attn.kvp_size / kvp_rank / kvp_group` describe it; the cache,
  scheduler feedback, Host tiers and PD transfer reason about it (page
  ownership, residue classes, owner translation, sharded page tables).
- **DCP** (decode context parallelism) is the *decode-side compute* over KVP
  pages: every rank keeps all of its query heads, attends only the pages it
  owns, and the partial outputs are merged across the KVP group by their
  log-sum-exp (LSE). `--decode-context-parallel-size N` names it in aggregated
  or PD decode engines, where it is the only way to decode over a sharded cache
  (so both require it with `--kv-parallel-size N`, equal); the attention
  backends' decode algorithms, their kernels and the LSE-merge code carry the
  DCP name and key on `kvp_size`, which the drafter's steps on a sharded
  prefill engine take as well.
- **QCP** (query context parallelism) is the *prefill-side* sharding of the
  query rows over the attention TP group against the full, gathered KV
  history; there is no LSE merge. `--query-context-parallel-size` selects it
  on the [PD prefill role](query-context-parallelism.md).

## Check cache and storage requirements

`--kv-parallel-size N` must divide `--attn-tp-size`; the KVP subgroups are
aligned runs of `N` consecutive attention-TP ranks. It applies to the
full-history groups of MLA/DSA models (latent KV and index-K) and to DeepSeek
V4.1's global KV; groups that every rank reads whole (sliding windows,
compressor state) stay replicated. The attention backend decides how it
attends the sharded pages (DCP decode, chunked or gathered prefill history);
the scheduler plans the same virtual blocks on every rank and the runtime
translates ownership where it reads, writes or copies them
([cache concepts](../../design/cache-concepts.md)). An aggregated engine
combines the existing sharded-history prefill with DCP decode, without a PD
transfer or QCP. On PD, a prefill engine (with or without a query shard) and a
decode engine (with `--decode-context-parallel-size`) each shard their cache
independently; a transfer edge copies the pages its prefill rank and decode
rank both own. KVP works with the Host KVStore, the retraction snapshot pool
and L3 storage. The Host KVStore takes either `--kvstore-write-policy`;
`write_back` only on an aggregated or prefill engine, without a query shard or
L3 storage. L3 reuse requires the same CP layout; see [Host L2 and Mooncake
Store L3](../../configuration/server.md#host-l2-and-mooncake-store-l3), which
also lists every `write_back` requirement.

## Start non-PD MLA serving with KVP

For non-PD MLA serving, use a DCP-capable backend. Keep
`--disaggregation-mode` at `null` and QCP at 1.

1. Replace `MODEL` with your model ID or local path. This example uses
   `flashmla` with eight attention TP ranks and matching KVP and DCP sizes:

   ```bash
   ts serve --model MODEL --attention-backend flashmla \
     --attn-tp-size 8 --kv-parallel-size 8 --decode-context-parallel-size 8
   ```

2. [Validate the parallel deployment](validation.md), including rank startup,
   API readiness, and output correctness, before benchmarking.

With `--enable-mixed-batch`, a mixed round runs its KVP extend rows and DCP
decode rows in one forward. MLA decode remains absorbed; MLA/KDA hybrids shard
only MLA history. Ordinary TP with KVP = DCP = 1 is unaffected.

Speculative decoding runs on a sharded cache with the backends whose DCP decode
takes a verify window (FlashMLA, CuTe MLA, GPU DSA); the draft group shards like
the target's. A FlashMLA verify under KVP runs one kernel row per query against
that query's local causal length, so a width-`w` window reads each request's
owned pages `w` times instead of once. The full rule set is in the [server
parameter reference](../../configuration/server.md).

## Gather chunked-prefill history

The chunked prefill of an MLA model reads each prefix chunk's history from its
page owners, a window of chunks per all-gather. On SM100 and SM103 GPUs (GB200,
GB300) a KVP group of 2, 4, or 8 ranks (on one host, or across hosts over an
NVLink fabric) gathers these windows with a fused all-gather kernel instead of
a pack copy plus an NCCL all-gather: each owner stores its rows straight from
its cache into every rank's receive slot, over NVLink multicast where the group
has it, else with one store per peer. There is no flag; startup picks it for
the whole group and reserves two receive slots per GPU before the KV cache is
sized, each holding one chunk's history capacity (`--chunked-prefill-size` x
`--mla-chunk-multiplier` rows) from every rank: `2 x kvp_size x capacity x row
bytes`, 288 MiB at KVP 8 with the defaults (8192 x 4) and an FP8 MLA cache
(576-byte rows). The group keeps NCCL on other GPUs and group sizes, for
DeepSeek V4.1 (which gathers its own history), on a PD decode engine, without
chunked prefill, when one receive slot would take 2 GiB or more (such as at
KVP 8 with an FP8 cache and `--chunked-prefill-size 131072`), with
`--kv-cache-quant-method per_token_head` (an FP8 `--kv-cache-dtype` cache is
gathered fused), and when a configured kernel waits on other ranks inside a
kernel that needs the whole GPU (MegaMoE, DeepEP or any other all-to-all
backend, fused DP projections, or any MoE backend or solution the runtime does
not list as safe). A reader whose cache rows differ from the target's (another
row width or dtype) uses NCCL. The fused kernel's waits end 30 s before
`--distributed-timeout-seconds` (at half of it when it is under 90 s).

The group's first rank logs the selected path. Verify that the log contains
`KVP history group ... gathers through the fused all-gather`, or `... keeps its
NCCL all-gather:` with the reason.
