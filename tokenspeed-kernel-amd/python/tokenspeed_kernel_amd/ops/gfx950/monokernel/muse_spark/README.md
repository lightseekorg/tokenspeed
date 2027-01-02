# Muse Spark decode monokernels

These kernels run one Muse Spark Open (`muse_spark`) decoder layer as one
persistent launch per rank of a TP8 group, with attention TP8 and MoE TP8/EP1.
A launch processes either one decode row or 2 to 8 consecutive tokens of a
speculative verify (`Plan.chain`). It can serve up to two requests, or 16 rows,
with request-major rows. The row count is a compile-time parameter.

The kernels use the building blocks in [`../README.md`](../README.md). That
document also describes the launch contract and the rules for writing a stage.

The draft layer accepts contiguous int32 or int64 positions. It widens
each rotary-table index before multiplying by the row stride. The MHA
leaf supplies one clamped block end per request, shared by every layer
of the block.

## Kernels

| Kernel | Layer |
| --- | --- |
| `gluon_muse_spark_layer_gfx950` | A decoder layer with MXFP4 routed experts: sliding-window (RoPE) or full (NoPE) attention, by the `full` flag. |
| `gluon_muse_spark_front_gfx950` | The part before the experts of a boundary layer with BF16 experts: attention, routing and the pooler in one launch. The regular expert kernels run after it. It serves steps of one request (1 to 8 rows). |

`layer.py` holds the kernel, its plans (`layer_plan`) and its launcher
`launch_gluon_muse_spark_layer_gfx950`. `tokenspeed_kernel/ops/model/muse_spark/monokernel/`
registers them as `prepare_muse_spark_layer` and `muse_spark_layer_decode`.

### Contract

- Rank `r` owns hidden columns `1024 r ..`. The launch reads each row's
  FP32 residual of the owned columns (`[rows, 1024]`) and whole BF16
  attention input of the layer (`[rows, 8192]`). It writes each row's owned
  FP32 residual after the layer and whole BF16 attention input of the next
  layer, normed with that layer's input gain.
- Row `t` of request `b` is the token at position `seq_len[b chain] - 1 +
  t` (`seq_len` holds each row's length).
  `layer_plan` builds the plan of a row count and chain; each compiles once.
- The regular path hands over the whole residual row. Thus the first launch
  of a run of fused layers reads its slice of that row, and after the last
  one the caller gathers the 8 slices back into a row (32 KiB).
- The launch reads and writes the regular path's paged KV cache in place:
  BF16 `[slots, 2, 64]` per rank, 64 tokens a page, the page table indexed
  by absolute position on sliding layers too. A sliding layer attends over
  the last 2048 positions. Each row writes its token's slot; the rows read
  the launch's own keys from the projection, not from the cache.
- The step counter, the sequence lengths, the write slots and the page
  table are device tensors. The layer index is a runtime argument. Thus one binary
  serves every layer of a kind, and the decode graph captures the launches.
- The mailbox tag is `step * 64 + layer + 1`. The peer regions' copy is
  `layer & 1`: it alternates from one launch to the next, across steps too,
  since layers 1 to 60 are an even count. A rank one launch ahead thus puts
  only into the copy no slower rank still reads. That needs one region
  layout for every launch in the scratch: the sliding and full plans size
  the attention regions for the full layer's splits, so they lay the scratch
  out alike (a layout per kind let a sliding and a full launch overlap, and
  the group deadlocked under serving). Every plan also carries the fixed
  regions (`layer.FIXED`: the attention's zero-sentinel words, `part_zs`,
  4 MiB, and the MoE tail's fixed peer regions `ffz`, `ffzs`, `rz` and
  `cmbz`) at `layer.FIXED_BASE`, past the rows of every plan, so every row
  count finds them at the same pairs. `layer.WORDS` names the regions
  that hold plain words in every launch, so a stage that puts tagged pairs
  into one does not compile (`Plan.words`).
- The launcher's docstring lists every operand.

### Serving

`python/tokenspeed/runtime/models/muse_spark_monokernel.py` is the runtime
seam. The switch `--decode-monokernel` enables it.

- Layers 1 to 60 are eligible. Layers 0 and 61 hand over to the embedding
  and the LM head, and keep the regular path.
- A model is eligible at attention TP8 and MoE TP8 / EP1, with Muse Spark
  Open's dimensions and the constants the kernel bakes in (`KERNEL_CONSTANTS`),
  BF16 dense projections and norms, and routed experts on a Gluon MXFP4 MoE
  kernel. The seam decides this once, at load, and logs every other layer
  with its reasons. Startup fails when no layer is eligible.
- The seam allocates the mailbox scratch on the Iris symmetric heap before
  graph capture.
- A launch traps when its peers' values do not come within about a minute,
  and a cold compile can take longer on one rank than on the others. Thus
  the first launch of each layer and row count only compiles
  (`compile_only`), the ranks meet at a CPU barrier, and then they launch.
- A forward uses the kernels when it is a decode step of one or two requests
  of equal rows: one token each, or a speculative verify of up to 8 tokens
  each (a request's row `t` has length `seq - chain + t + 1` for its
  `seq_lens`). Other forwards use the regular path.
- A draft model that taps the residual entering a layer (DFlash2's
  `target_layer_ids`) gets whole rows there: the fused run before that layer
  gathers the 8 owned slices, as before a regular layer.

## Stages

One launch has 256 CTAs of 8 warps. The stages, in plan order (each module's
docstring gives its math and task split):

| Module | Stages | Work |
| --- | --- | --- |
| `code_warm.py` (shared) | code | CTAs 0 to 63 first read the launch's own code into every XCD's L2. Past 8 rows a full launch that reads a handed-on projection reads it on CTAs 192 to 255 instead, which run no gate and no head task, so the gate's weight stream starts at once. |
| `qkvg.py` | qkvg, gate, qnext | The fused q / k / v / output-gate projection, in two K halves. Between two fused layers (past one row) the q / k / v part moves to the end of the launch before: qnext tasks project the out tasks' rows with the next layer's weights into a global buffer, which the next launch's head and attn tasks read with plain loads, so that launch's attention starts at once. With one request of up to 7 rows a full layer's attention has a task on every CTA, so each gate block splits into two 8-row tasks over all CTAs (half the bytes a task): no attention task waits on a whole gate task. At 8 rows that attention runs in one round off the gate's CTAs, and gate keeps a task a block. Past 8 rows the CTAs that run both out and qnext issue their qnext weights before their out task, so the weights land while out waits for its inputs. |
| `attention.py` | head, attn, attn_wide (one request of 8 rows on a full layer), merge | k norm, RoPE and the KV write; split attention with an online softmax, its K and V copied to an LDS ring two chunks ahead (on a full layer at long context, each warp group over its own keys of a chunk, combined once a split; a BF16 cache copied a page at a time; an FP8 cache scores the cached keys with FP8 MFMAs and q rounded once to FP8, as the regular path does); the LSE merge and the gated head norm (16 tasks a row, one per q head; past 8 rows 8, each 2 q heads of one KV head, so the merge stays off the output projection's CTAs). On a sliding layer, from 3 to 8 rows of requests of 3 tokens or more (a verify), an attention task stores its outputs as zero-sentinel words in the fixed region `part_zs` and puts its LSE as tagged pairs, with no wait for its stores, no barrier and no flag; a merge task waits once, for its gate pairs, its splits' LSE pairs and their words (a merge CTA that ran no attention task first waits for its gate pairs alone), and after its `z` put stores 0 to the words it read. `part_zs` holds 8 rows. A full layer's launch of requests of 8 rows runs two of a request's 128 splits an attention task (one a key group, each over its half of every chunk), so its tasks run in one round: one request's 128 on CTAs 128 to 255, which run no gate task, two requests' 256 on every CTA; its head tasks (16 a request) run after gate from CTA 64 and its code tasks on CTAs 0 to 63. A request's sums there differ in order from those of a launch of fewer rows (one split a task), but do not depend on the other request when two share one. From `WIDE_KEYS` (163,840) cached keys a request of such a launch is wide: it has 128 contiguous splits a KV head instead, two key groups a split. One wide request runs one split a CTA on the whole grid: the attn_wide tasks take the CTAs without an attention task, and do nothing below `WIDE_KEYS`. With an FP8 cache one request has 128 contiguous splits already from `LONG_SPLIT_KEYS` (81,920) cached keys, attn_wide tasks included, and no key groups (`kv_waves.py`). Each warp copies and scores its own 32 keys of a 256-key chunk for all 64 MFMA rows, so a CTA loads a key once. The scores of normalized q and k are small enough to add up `exp2(score)` with no running maximum, and the warps' sums meet once a split. Each weight rounds to BF16 for the product with V, the largest one too, which a maximum would make exactly 1. The attn_wide tasks start later, so their splits are `LATE_CHUNKS` chunks shorter. A long request's sums in this launch differ in order from those in a launch of two requests. Two requests have no free CTA, so a task runs two splits one after the other. The lengths decide whose. By default both are of its own request, and the shorter request is on CTAs 0 to 127, which start later because they run the gate and head tasks. The requests share when the longer one is wide and half its keys exceed the shorter one's first round (half its keys if it is wide, else all) by at least `SHARE_MARGIN` (20,480): each task then runs its first round and after it an odd split of the other request, if that one is wide, and the longer request is on CTAs 0 to 127. The kernel reads the lengths on the device, so a replayed graph follows them. There a split's keys and the order of its sums depend only on its own request. Past 8 rows a sliding launch that reads a handed-on projection runs its head tasks after its attention tasks, on CTAs 128 and up (nothing in the launch reads their KV writes). A launch that reads a handed-on projection loads that projection and the RoPE rows in its attention tasks before the K and V copies, so the q and k prep does not wait for the copies. |
| `attn_tail.py` | oproj, tail1, tail2 | `o_proj` reduce-scattered to the owners; the post-attention norm, residual gate and pre-FFN norm. tail2 also puts the FFN residual gate's `alpha h'` into every rank's `ffz` for the out tasks, as zero-sentinel words, in the middle of the layer, which leaves unpool only `p` and the sums to send at its end. |
| `moe_route.py` | router, topk | Partial router logits of the owned columns; the sum, sigmoid scores and top 8. |
| `moe_pool.py` | pool | The pre-expert projection, gathered on every rank. Its input, the whole MoE input every rank's attention tail publishes, arrives as plain words and one flag per tail task (`Mailbox.store_words_peer`, `bf16.load_word_rows`): half the bytes of tagged pairs. |
| `moe_experts.py` | slt, xq, ex1, exr (1 and 2 rows), ex2 | The MXFP4 experts, each rank's 512 of 4096 intermediate values. The rows' distinct experts are slots: each streams once for every row that picked it. slt builds the slot table once after the routing (1 and 2 rows, and past 8; from 3 to 8 rows each CTA builds it from the routes itself). At 16 rows the eight waves of a CTA share the read of the 128 × 16 table, four consecutive words per thread. The CTA gathers its slots from LDS. xq norms and quantizes the expert input once; ex1 streams its first weights as soon as the table is in, then loads its K from xq. From 3 rows an ex1 task sums the whole K of its items (64 columns of one slot: one MXFP4 group), adding the K quarters in K order, and requantizes into `h1` (80 words a pick: a scale word an item) itself; at 1 and 2 rows it takes a K quarter of each slot and exr sums the quarters into `h1` (72 words a pick: a scale word a 128-column block, one put a block for exr and 8 scale words a row for ex2 to poll). The values and scales are bit-identical either way. An ex2 task loads each word of w2 scales once: it covers two columns 16 apart in two adjacent K tiles, whose bytes are taken from it at the product. ex2 polls its lane's first slots' intermediates at once (from 3 rows it waits only for its slots' ex1 tasks, and at 8 rows also for those of row 0's first pick), then streams the slots' weights ahead with no poll between them. In the 8-row whole-K gather each wave owns one slot and skips its intermediate reads when that slot has no product. Past 8 rows a lane's slots past its eighth run in a second ex2 batch; from 65 to `PAST64_MAX` (76) slots those past 64 go by role instead: their ex1 to three tail lanes, at most four each, whose CTAs run them as one more ex1 tile, and their ex2 to four other lanes, at most three each, in the second batch, so no lane runs both a tail tile and a second batch. The module docstring gives the placement and batching rules. |
| `warm.py` (shared) | warm | For one row, when the next layer is fused too, CTAs 0 to 63 read its packed QKVG weights into the memory-side cache after their expert tasks, so the next launch's projections read the MALL (earlier, the expert weights would evict them). |
| `moe_tail.py` | comb1, comb2, unpool, out | Combine the routes, the post-expert projection, the post-FFN norm, residual gate and the next layer's input norm. Each out task sums its row's partial sums of squares from every rank into the two norm scales itself. The out tasks of the rank's owned columns also store the FP32 residual. Before a layer a draft taps, every out task also stores its columns of the BF16 residual to its own rank's tap buffer, so each rank's tap holds the whole row. Unpool puts `p` into every rank's `ffz` and its four sums into every rank's `ffzs`: zero-sentinel words in fixed peer regions (one copy on each rank), with no wait and no flag. From 2 to 8 rows ex2's partials reach comb1 as zero-sentinel words in `rz`, and at 8 or 16 rows comb2's combined rows reach unpool as such words in `cmbz`, which the out tasks zero. An out task spins once on its `p` and `alpha h'` words, then reads its row's sums, and zeroes its `ffz` words after its publish and a barrier. At 2 to 8 and at 16 rows, comb2 collects each column's eight routes in one thread before waiting for the partial sums of squares. It then combines the weighted routes in registers with the same reduction tree and separately rounded products. At 8 and 16 rows comb1 distributes the destinations across lanes to send its partial sums of squares (`ss3`) with one store per wave. Every out task of the row reads the sums, so the row's comb1 tasks of the next launch zero them, each its rank's share, before their `ss3` puts. The order for rank R's copy: on the writer side, R's comb1 zeroes the sums, waits for the stores (`vmcnt(0)`), then puts `ss3`; R's comb2 puts `cmb` after every comb1 task's `ss3`; rank P's unpool sees R's `cmb`, then puts into R's `ffz` and `ffzs`. On the reader side, an out task reads the sums only after its spin has seen at least one `p` word written in this launch: every lane of the spin holds a `p` word, and a `p` word comes after R's comb1 zeroed the sums. `alpha h'` proves nothing there: tail2 puts it before comb1. A test or bench on fewer GPUs names the absent ranks (`Plan.standins`): comb1 leaves their sums as the host wrote them, and every out task also polls the `ss3` pairs of R's own comb1 tasks of the row before the sums, as the host wrote the absent ranks' `p` words and each comb1 task puts `ss3` after its zeros landed. |
| `front.py` | xnorm (with the layer launch's stages up to topk and pool around it) | The pre-expert norm of the pooled rows, stored as BF16 for the regular expert kernels, and every rank's whole residual rows. topk stores the expert ids and route weights. |
| `draft_layer.py` | both halves in one plan | A whole DFlash2 draft layer as one launch: the attention half hands its partial to the MLP half's owners through the mailbox (afin in place of scat) and the residual between the two sums stays in registers. At 8 and 16 rows the two sums end at CTA 191. This leaves both coefficient projections on separate CTAs so acoef can load at launch and coef can load before afin. Both convolutions fetch the two taps' four partials in one mailbox poll. Rotating the first down-projection round by four tasks lets both rounds use the same activation tile. In a consecutive five-layer forward, fin also puts the partial into the next layer's ared. Only layer 0 scatters its input. Only the last attention split reads the current block's keys and values from the mailbox and includes them in the softmax. A gate/up task publishes its partials as FP32 words and one tagged flag for the entire tile. The two input convolutions read each channel once and gather the previous row for the second tap within the CTA. For gate/up, each CTA polls its 512 input channels into LDS once and reuses them across output tiles. The last layer's launch also runs the draft's final norm (fin puts its partial to the owners; fsum, fnorm and fout store the normed rows on every rank). Served with `--decode-monokernel` for one or two requests' draft blocks (`python/tokenspeed/runtime/models/muse_spark_dflash2_monokernel.py`). |
| `draft_context.py` | fc, fsum, fnorm, kv, kvout | The DFlash2 context write after a verify as one launch: the rank's eighth of `fc` over the target's 5 taps (K split over all CTAs), `hidden_norm` with the sum of squares exchanged, then every draft layer's K and V of the rank's KV head (k RMSNorm and RoPE) into the draft cache. Served with the draft layers. |
| `draft_head.py` | lmh, hproj, merge1, merge2, score | The DFlash2 draft head as one launch: the logits of the rank's 25256-row LM-head shard with each draft step's best 16 a task, the rank's best 16 put to every rank, the sorted best 16 of the 8 ranks (softcapped), and the candidate selector's 16 x 16 edge scores. The best-16 passes are runtime loops: unrolled, they run cold in the instruction cache once a step. Served with the draft layers. |
| `target_head.py` | lmh, merge1, merge2 | The greedy target head at 8 or 16 rows as one launch: the logits of the draft head's packed LM-head shard, with the target's own scale and softcap, then the best token of the task, the rank and the 8 ranks. Projection, scale and softcap each round to BF16, and the lower global token id wins a tie, also between projections that only become equal in the scale or softcap. An optional grammar bitmask turns banned tokens into negative infinity. |
| `draft_attn.py` | head, attn, merge (with draft_mlp's sum, norm, coefficient, convolution and projection stages around them) | The attention half of a DFlash2 draft layer: the input norm of the ranks' sum, the attention convolution, qkv, the per-head q / k RMSNorm and RoPE with the KV write, non-causal block attention over the window from the paged cache (its partials published as plain words and one flag a task), `o_proj` and the convolution after it, ending in this rank's partial. Served as part of `draft_layer.py`. |
| `draft_mlp.py` | scat, sum1, norm, coef, conv0, gu, act, down, fin | The MLP half of a DFlash2 draft layer (Muse Spark's draft, TP8): the ranks' sum of the attention partials, the residual add and post-attention norm, the convolution coefficients (each rank computes its eighth and puts it to every rank), the convolutions around the MLP, gate/up, `silu(g) u` and down, ending in this rank's partial. In a layer's launch, a CTA's first gate/up tile streams during the attention half and the next two while the convolution runs. Served as part of `draft_layer.py`. |

## Weights

`weights.py` packs each layer once, after the weights load
(`pack_layer` -> `LayerWeights`).

- The BF16 QKVG, `o_proj`, pooler and post-expert weights are copied once
  into the GEMV's tile order (`bf16_tiles`). The pooler and post-expert
  weights are replicated on every rank; a rank copies only the rows it
  computes. The copies add about 4.3 GB per GPU for 60 layers. The regular
  path keeps its weights for prefill.
- The routed MXFP4 experts are read in place, in the layout of the regular
  path's Gluon MoE (`preprocess_gluon_mxfp4_gfx950_moe_weights`).
- The router takes the owned columns of the FP32 router weight. The norm
  gains are the FP32 `bf16(w + offset)`. The residual gate coefficients stay
  views of the regular path's tensors.
- `pack_layer` checks every tensor's shape and dtype and reports all
  mismatches in one error. `LayerWeights.kernel_args()` gives the launch's
  `(attn_ops, table_stride, moe_ops)` in order. The page-table row stride
  stays outside the operand tuples so request lengths cannot specialize it.

## Files

| File | Contents |
| --- | --- |
| `layer.py` | The plans, the layer kernel and its launcher. |
| `dims.py` | The dimensions that several modules use. |
| `qkvg.py`, `attention.py`, `kv_waves.py`, `attn_tail.py` | The attention stages. |
| `moe_route.py`, `moe_pool.py`, `moe_experts.py`, `moe_tail.py` | The MoE stages and the layer boundary. |
| `front.py` | The plan, kernel and launcher of the BF16 boundary layers' front. |
| `draft_mlp.py`, `draft_attn.py`, `draft_layer.py`, `draft_head.py`, `target_head.py`, `draft_context.py` | The DFlash2 draft layer's MLP and attention halves, the whole layer in one plan, the draft head, the greedy target head and the context write. |
| `weights.py` | Host packing of the layer weights. |
| `stuck_report.py` | Decodes a file-backed stuck-poll record of layer launches under the plans they ran, from the sidecar next to it (usage in its docstring). |

## Tests

Tests are in `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/`. All but the
QKVG and attention tests need 8 GPUs.

| Test | Covers |
| --- | --- |
| `test_muse_spark_qkvg_gfx950.py` | The QKVG and gate stages. |
| `test_muse_spark_attention_gfx950.py` | The attention stages, sliding and full. |
| `test_muse_spark_attn_tail_gfx950.py` | The output projection and attention tail. |
| `test_muse_spark_route_gfx950.py` | The router and top 8. |
| `test_muse_spark_pool_gfx950.py` | The pooler. |
| `test_muse_spark_experts_gfx950.py` | The experts on the regular path's preprocessed weights, including ex2's per-row partials for sparse picks and both gather sizes. At 8 rows an unrouted row can read row 0's first intermediate because its pick stays masked at the store. |
| `test_muse_spark_moe_tail_gfx950.py` | The combine, post-expert projection and boundary, and the words of `ffz` and `ffzs` after each launch. |
| `test_muse_spark_draft_layer_gfx950.py` | The whole DFlash2 draft layer in one launch across the 8 ranks: the attention half's output, the handoff to the MLP half (its input is the ranks' sum of every rank's attention partial) and the MLP half's stages; the last layer's final norm. |
| `test_muse_spark_draft_context_gfx950.py` | The context write in one launch across the 8 ranks: every layer's K and V at the rows' slots against fc, hidden_norm and the K/V projection with k RMSNorm and RoPE. |
| `test_muse_spark_draft_head_gfx950.py` | The draft head in one launch across the 8 ranks: a valid top 16 of every step (BF16 ties may pick other tokens of the same value), the same on every rank, sorted with ties by token id, and the selector's scores of those candidates. |
| `test_muse_spark_target_head_gfx950.py` | The greedy target head in one launch across the 8 ranks: the regular path's token at 8 and 16 rows, a tie across ranks that the softcap creates, and grammar masks (one allowed token, none, NaN rows, a wider row stride). |
| `test_muse_spark_draft_attn_gfx950.py` | The draft's head stage and block attention on one GPU (window cut, short and empty prefixes), and the whole attention half in one launch across the 8 ranks, each stage on the kernel's own input. |
| `test_muse_spark_draft_mlp_gfx950.py` | The DFlash2 draft's MLP half in one launch across the 8 ranks, each stage on the kernel's own input against `dflash2_draft_reference.py` (the regular path's rounding points). |
| `test_muse_spark_layer_gfx950.py` | The whole layer through the packer and the launcher, a compile-only call that runs nothing, no recompiles across layers, steps and lengths, CUDA graph replays against eager launches, runs of launches that hand the next layer's projection on (qnext) against launches that project their own (the same bits), launches of 16, 8, 16, 1 and 16 rows back to back on one scratch against each launch on a zeroed scratch (the same bits), out tasks that find the last launch's sums but no `p` word (they must wait and trap), and the packer's errors. Its front test compares the front launch with the regular path's math, and its residual and KV writes with the layer launch bit for bit. |

Each stage test runs a slice of the real plan, at 1 row and at 8 chained
rows, and compares it with a torch reference of TokenSpeed's math
(`muse_spark_reference.py`).
`test/runtime/test_muse_spark_monokernel_seam.py` covers which forwards and
models the seam serves.
