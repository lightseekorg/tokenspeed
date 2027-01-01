# gfx950 decode monokernels

A decode monokernel runs one decoder layer's decode step as one persistent
launch. This directory holds the gfx950 parts that every model's monokernel
uses. Each model has its stages and layer kernels in its own subdirectory.

See also:

- [Monokernel design](../../../../../../docs/design/monokernel.md): the
  invariants that apply to every implementation.
- [Qwen4-Exp kernel-boundary guide](../../../../../../tokenspeed-kernel/python/tokenspeed_kernel/ops/model/qwen4_exp/monokernel/README.md):
  the ops API, the runtime seam, the steps to add a model, and the tests.
- `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/test_monokernel_example_gfx950.py`:
  the smallest complete monokernel, consisting of two stages. Use it as the
  starting point for a new model.

## Files

| File | Contents |
| --- | --- |
| `plan.py` | Host-side types: `Stage`, `Plan`, `PlanKey`, `placement`, and `launch_tag`. A plan describes one launch. |
| `schedule.py` | Device-side plan dimensions and the tasks that each stage runs on the current CTA. |
| `mailbox.py` | The tagged-pair protocol: `Mailbox`, `put`, polling, and `pre_poll`. |
| `mx.py` | The MXFP4-weight, MXFP4-activation GEMV, the MXFP4 quantizer, and publication of MXFP4 and BF16 values. |
| `bf16.py` | The BF16-weight, BF16-activation GEMV and BF16 row loads. |
| `weights.py` | Host-side weight and scale layouts read by `mx.py` and `bf16.py`. |
| `trace.py` | Timestamps for each wave and stage inside a launch. |
| `warm.py` | A warm task: reads weights of the next launch into the memory-side cache, through LDS, with no registers. |
| `code_warm.py` | A code task: reads the launch's own code into every XCD's L2 at its start, so later stages do not wait on instruction fetch. |

| Model directory | Model |
| --- | --- |
| [`deepseek_v41/`](deepseek_v41/README.md) | DeepSeek V4.1 Flash: the FFN half of every decoder layer, TP2 or TP4 with MXFP4 routed experts. |
| [`glm5/`](glm5/README.md) | GLM-5.3: a MoE layer in one launch (whole, or from the attention's core on after the layer's own token selection), or either half of it, TP8 or TP4 with MXFP4 routed and shared experts (A4W4), 1 to 12 rows. |
| [`glm53_flash/`](glm53_flash/README.md) | GLM-5.3-Flash: the FFN half of every MoE layer, TP2 or TP4 with MXFP4 routed and shared experts (A4W4). |
| [`glm_loop/`](glm_loop/README.md) | GLM-5.4: TP8 decode plans and MXFP8 FFN stages. |
| [`inkling2/`](inkling2/README.md) | Inkling2: TP4 decoder layers with expert EP4 and NVFP4 or MXFP8 experts. |
| [`muse_spark/`](muse_spark/README.md) | Muse Spark Open: TP8 decoder layers with MXFP4 routed experts. |
| [`qwen4_exp/`](qwen4_exp/README.md) | Qwen4-Exp (Qwen3.8-Flash-Next, Qwen4-35B-A3B): Gated DeltaNet and QSA attention layers, their dimensions a plan parameter. |

## Adding a model's kernels

These steps extend the kernel boundary's model-addition guide with the
gfx950-specific work. The [Qwen4-Exp kernels](qwen4_exp/README.md) provide a
complete example, including one stage source that serves several checkpoint
geometries through `Plan.dims`. Their README describes the stages, placement,
row handling, and verify design; their module docstrings describe each stage's
math and task split.

1. **Write one stage module per block** in `<model>/`. A module has:
   - Its mailbox `REGIONS`, as `(name, pairs per row)`.
   - Its `@aggregate` operand bundles, with a `row(r)` view for per-row
     operands.
   - `stages(bases, rows, ...)`, which declares each stage's tasks and the
     regions it reads and writes. The layer gives the placement.
   - One `@gluon.jit` function per stage, `(mailbox, task, bundles...,
     region names, STAGE)`.

   Put model dimensions that several modules use in `dims.py`. A handoff
   costs about 0.7 us when the GPU is idle, and 2 to 3 us while weights
   stream.
2. **Compose the layer** in `<model>/layer.py`:
   - A `functools.cache` plan function per layer kind, which concatenates
     the modules' `stages()` with all stage bases in that one function.
   - The `@gluon.jit` kernel, which builds the bundles from tuple arguments
     and runs each stage's tasks in plan order.
   - `launch_<kernel name>`, which checks shapes, strides, and row counts.
3. **Pack the weights** in `<model>/weights.py`. Where the regular path's
   weights have the GEMV's tile order, read them in place. The MFMA dense
   layout and the N16 MoE banks have that order. Copy only the scales. Give
   each host dataclass a `kernel_args()` that returns its bundle's fields in
   order.
4. **Document the model** in `<model>/README.md`, with the sections of
   `qwen4_exp/README.md`: the kernels and their contract, the stage table,
   the placement, rows and verify, the weights, and the tests. Add the
   directory to the model table above.

To test one stage, run a slice of the real plan,
`layer_plan(...).only(("b1", "b3"))`. The regions that the slice reads before
it writes become `external`. Fill them with `monokernel_testing.fill` and
read the outputs with `payloads`.

## Launch contract

- Kernels that call `Mailbox.raise_flag` or `raise_flag_peers`, including
  through a stage, must pass `**extern_compile_options()` from
  `tokenspeed_kernel_amd._extern` to both warmup and launch. It links the
  `release_wait_vmem` wait for stores before the CTA publishes its flag.
- The host builds a `plan.Plan` and passes `Plan.key` as the compile-time
  `PLAN`. A kernel compiles once for each plan, thus once for each row count
  and chain length.
- The launch has `Plan.grid` CTAs, and all of them must be resident at the
  same time. Thus the kernel has no spills, and no other kernel runs on the
  GPU during the launch. Use one CTA per CU, unless the waves, LDS and
  registers of the compiled kernel let more CTAs share a CU. The GLM-5.4
  launches put two CTAs of four waves on each CU:
  `test_glm_loop_residency_gfx950.py` checks the compiled occupancy for every
  row count and launch kind.
- `scratch` is int64, at least `Plan.scratch_pairs` pairs, zero when it is
  made. Every launch uses the same buffer, and nothing clears it but the
  stages that zero their zero-sentinel words (below). Launches that share a
  buffer must share one region layout, and a region holds either tagged
  pairs or plain words in all of them. Otherwise an old plain word can pass
  as a pair of this launch, and the two copies of a peer region no longer
  keep a rank that is a launch ahead off the copy that a slower rank reads.
- `step` is an int32 `[1]` device counter. The caller changes it before each
  step, inside the CUDA graph. The launch tag is
  `step * LAYER_SLOTS + layer + 1`, so `layer < LAYER_SLOTS` (64). The
  GLM-5.4 launches take one counter per CTA instead (`steps`, int32 `[grid]`)
  and use layer slot 0: each CTA advances its own counter in every launch.
- `trace_buf` is `None`, or int64 `[grid, trace.EVENTS, num_warps]`. When it
  is `None`, the trace points compile to nothing.
- Values that change per step are runtime arguments: positions, sequence
  lengths, page tables, table widths, and slots. The row count and the chain
  length are part of the plan.

## Plans

A `Plan` lists the stages in execution order and the mailbox regions.

- **Stages.** `Stage(name, tasks, base, reads, writes, rearms, clears)`. Task `t`
  runs on CTA `(base + t) % grid`. A stage with more tasks than CTAs runs in
  rounds: task `t + grid` runs on the CTA of task `t`, after it. Each CTA
  runs its tasks of each stage in plan order. `rearms` and `clears` name the
  fixed regions whose zero-sentinel words the stage zeroes, before this
  launch's writers or after its readers (below).
- **The deadlock rule.** A stage reads only regions that an earlier stage
  writes. `Plan` checks this rule when you construct it. The rule needs every
  CTA to be resident.
- **Regions.** `(name, pairs)` gives the pairs of one row. Each row has its
  own copy of every region, `Plan.row_pairs` pairs after the previous row.
  Each region starts at a multiple of 32 pairs (`REGION_ALIGN_PAIRS`).
- **Fixed regions.** `Plan(fixed=((name, pairs), ...), fixed_base=...)`
  places regions that do not move with the rows: one copy each from
  `fixed_base` on, past the rows' regions of every plan that shares the
  buffer, so every row count finds them at the same offset. A fixed region
  in `peers` has one copy on each rank. Fixed regions hold zero-sentinel
  words, and `Plan` checks the rules of those (below).
- **Stand-ins.** `Plan(standins=(...))` names the ranks that do not run, in
  a test or bench on fewer GPUs: the host writes their part of every peer
  region before each launch. A stage that re-arms a fixed peer region
  leaves their words as the host wrote them. Serving leaves it empty, and
  only a plan that sets it has it in its key.
- **Rows and chain.** `rows` is the number of token rows in the launch.
  `chain` is the number of consecutive rows that are one request's tokens: 1
  for decode, `k + 1` for a speculative verify of `k` draft tokens. Row `r`
  is token `r % chain` of request `r // chain`.
- **Slices for tests.** `Plan.only(names)` keeps the named stages. The
  regions that they read before they write become `external`, and the test
  fills them.
- **The key.** `Plan.key` is the plan's canonical JSON. It is a `str`, so
  Triton can hash and serialize it as a compile-time argument. It also
  carries the `Plan` object for the compile-time helpers.
- **Model dimensions.** `Plan.dims` (optional) holds a model's dimensions
  as a frozen dataclass, part of the key. Stages read them at compile time
  (`schedule.dims(plan)`), so one stage source serves every geometry of a
  model and each geometry compiles its own launches.
- **Placement.** A stage module's `stages(bases, ...)` takes the base of each
  stage from a table that the layer gives. `placement(bases, names)` checks
  that the table names exactly those stages, in that order.

## Device schedule

`schedule.py` reads the plan at compile time. Only the task indices depend on
the CTA's program id.

| Function | Result |
| --- | --- |
| `stage_task(PLAN, name)` | `(task, active)` of a stage with at most `grid` tasks. |
| `stage_rounds(PLAN, name)` | `(task, rounds)`: this CTA runs tasks `task + i * grid` for `i < rounds`. |
| `row_task(PLAN, task, PER_ROW)` | `(row, task, tok)` of a stage with `PER_ROW` tasks per row. `tok` is the row's token index in its request. |
| `rows`, `chain`, `grid`, `row_pairs`, `region`, `has_stage` | The plan's sizes and region offsets. |
| `stage_event(PLAN, name, point)` | The trace slot of a stage's trace point. |
| `head_sleep(PLAN, first, second, units)` | Delays the CTAs that have no task in the first two stages. |

## Mailboxes

A stage gives a 32-bit value to another CTA as an aligned 8-byte pair
`(tag << 32) | payload`. One 64-bit store writes the pair. The consumer loads
the pair again until the tag is the launch's tag. Thus the pair is its own
ready flag. The protocol needs no flag, no fence, and no clear.

This is safe because an old value at the pair's address never carries this
launch's tag. That holds under two conditions:

- Every launch that shares the buffer uses one region layout. No code checks
  this; a model's plan tests should.
- A region holds tagged pairs in all of those launches, or plain words in all
  of them. Two neighbouring plain words can have the bits of a tagged pair, so
  a word that is stored in both formats needs two regions.

`Plan(words=(...))` declares the second condition: the named regions hold
plain words, a fixed region holds zero-sentinel words, and every other region
holds tagged pairs. A `Mailbox` method that uses a region in another format
then does not compile. A plan that mixes plain words and tagged pairs in a
buffer that several launches share should set it, to the same names in every
one of those launches; a plan test can compare them (`Plan.word_format`). An
empty tuple says that no region holds plain words. None, the default, means
"not checked": nothing refuses a mix then. The key holds `words` only when it
is set.

A tag comes back only after 2^26 steps. A kernel that counts its own launches
(`mailbox.count_tag`) has no layer in its tag, which comes back only after
2^32 - 1 launches.

The launch's tag is `launch_tag(step, layer) = step * 64 + layer + 1`, modulo 2^32
(`plan.py`), from a device step counter. The counter moves on once per
forward, inside the CUDA graph: the forward's last launch moves it as its
last CTA ends, and otherwise the runtime seam moves it after the layers.

Memory rules on gfx950 (coarse-grained VRAM):

- Every put and every poll load of a local region is at least agent scope
  (`sc1`); a peer region's are system scope (below). The vL1D serves a
  plain or `sc0` load, which can then spin on a stale line forever.
- The 64-bit store and load are single-copy atomic. Thus a pair never holds
  an old payload with a new tag.
- A poll traps (`s_trap 2`) after about a minute of waiting, timed with the
  realtime clock (read every `Plan.poll_check` retries only). A deadlock then
  stops the process with a GPU error, not a hang, while a rank whose host
  submits a launch seconds late only stalls its peers. Given a stuck-poll
  record buffer, the poll first writes what it waited for (tag, address,
  observed pair, clocks) for the host to decode, one record slot per wave
  (`cta * num_warps + wave`), so a wave's record never replaces another's.
  Nothing orders the waves: one wave's trap can stop the others before they
  record. `Plan.poll_timeout_shift` sets the bound to
  `POLL_TIMEOUT_MANTISSA << shift` (11 << shift) ticks at 100 MHz. Both
  fields are part of the compile-time plan key; tests can shorten the
  production defaults (4096 retries, shift 29) without reusing binaries
  with a different bound.
- A CTA reads another CTA's plain global store from the same launch only
  behind a flag: the producer stores plain words past the caches, waits
  until they land, then raises one tagged flag (`store_words`,
  `raise_flag`), and the consumer polls the flag before it loads the words
  past the caches. Other plain stores of a launch are never read in it: the
  current token's K and V come from mailboxes, not from the KV cache that
  another CTA writes in the same launch.
- A zero-sentinel word is its own flag, at half a pair's bytes. It has its
  own rules (next section).
- Data that a later launch reads from another GPU follows the same rule
  without a flag: the writer stores write-through (`.wt`) and the reader
  loads past the caches (`.cv`), since a peer's store does not update the
  reader's L2. A draft's taps cross launches this way too: each GPU's
  launches store its own copy, but the draft's CTAs on other XCDs would
  otherwise read an earlier step's line from their L2.
- Many waves that spin on `sc1` loads can starve the producers' stores, and
  the grid can then livelock. Before a poll that all waves of many CTAs make,
  `pre_poll` (or `pre_poll_spread`) lets wave 0 spin on one hint pair for each
  producer. The full poll then usually succeeds on its first load.

Across ranks (`Plan(world=..., peers=...)`), the buffer comes from Iris's
symmetric heap (`ctx.zeros`), and `Mailbox(..., peers=load_peers(bases,
rank, parity, world))` adds the other ranks: `bases` is `IrisGroup.bases`,
read once a launch, and `parity` alternates from launch to launch.

- `put_peer(region, peer, index, payload, mask)` stores into rank `peer`'s
  copy of a peer region (system scope). A one-shot all-reduce puts each
  rank's partial into a slot per source rank on every rank, then polls the
  slots and adds them in rank order, so every rank gets the same bits.
- Polls of a peer region load with `sc0 sc1`. `poll_pairs` serves local
  regions only; poll peer regions by name.

### Zero-sentinel words

A zero-sentinel word is a 32-bit word that is its own ready flag: 0 means "not
here yet". The producer stores the value complemented and moves on. It does not
wait for its stores and raises no flag. The consumer polls the word until it is
not 0 (`poll_mixed`), in the same spin as its tagged pairs, so the data comes
back with the poll. No tag guards the word, so somebody must zero it between
two launches. These are all the rules; the other places in the code and the
docs point here, but for GLM-5.3's 64-bit words in two copies, which follow the
rules in [`glm5/words.py`](glm5/words.py). "(Plan)" marks what `Plan` checks
when you construct it, "(compile)" what a kernel checks when it compiles, and
"(author)" what only the stage's author can make sure of.

1. **Values.** The words carry FP data, or integers that are never -1. A
   stored word is never 0: all ones, an FP32 NaN, reads back as the NaN
   `SENT_NAN`, and so does an int32 -1. (author)
2. **Place.** The words live in a fixed region, whose offset is the same for
   every row count. At an offset that moves with the rows, a word that
   another launch left would read as ready. (compile) Use `Mailbox` itself,
   not a `row(r)` view, which would move the offset. (compile)
3. **One stage zeroes them,** and names the region. (Plan) It zeroes them with
   `rearm_zs`, or a slice of the plan leaves that to the host (`external`).
   - `Stage.clears`: after the last use in the same launch. The stage is the
     region's one reader, or it waits for every other stage that reads it, and
     no later stage reads or writes it. (Plan) `Plan` compares stages, not
     tasks: a word is zeroed only after every task that reads it has finished
     its poll of it. So a stage clears words that it reads itself only if one
     task reads each word. A task that clears words that other tasks read
     first waits for a put that each of those tasks makes after its poll.
     (author)
   - `Stage.rearms`: at the start of the next launch, before its writers.
     This is for fixed peer regions only, where a stage that waits for every
     reader may cost a wait at the end of the launch. (Plan)
4. **Writers of a peer copy wait for its rank.** A rank's next launch may start
   before this rank's launch ends. So a writer stores into a rank's copy
   (`store_zs_peer`) only after it waited, through a peer region, for that
   rank's part of this launch, which starts after that rank's last launch
   ended. `Plan` checks that each writer waits through a peer region, and for
   the re-arm if there is one. (Plan) That it waits for every rank that it
   stores into is the stage's code. (author)
5. **A re-arm lands before the stage's first put.** After its `rearm_zs`
   calls, and before its first put of any kind, the stage waits until the
   zeros have landed (`_extern.release_wait_vmem()`, then `gl.barrier()`).
   Writers and readers both take such a put as the proof that the words are
   zeroed. A zero that lands after a writer's value erases it, and the reader
   spins until its poll traps. A reader that polls before the zero lands takes
   the last launch's value. (author)
6. **Readers of a re-armed word wait for the re-arm first.** Until the re-arm,
   the word holds the last launch's value, so a poll of it can pass at once.
   A re-armed region is thus no proof of anything. Each reader waits for the
   re-arming stage through regions that are not re-armed. (Plan) It polls
   those first, and the re-armed words after them in a poll of their own:
   `poll_mixed` reloads only the late words, so in one poll it would keep the
   old value that it saw first. The plan refuses a `poll_mixed` that has both.
   (compile) Words that `Stage.clears` zeroes need no such wait, so keep them
   in another region.
7. **No cache holds a word.** The stores, the zeros and the polls all bypass
   the caches (`sc0 sc1`). (the `Mailbox` methods do it)

```
clears (one reader, or a stage after all readers):
  launch n     writer: store v ----> reader: poll, use, zero
  launch n+1   writer: store v' ---> reader: poll, use, zero

rearms (several readers of a fixed peer region):
  launch n     re-arm: zero, wait, put go --> writer: poll go, store v ---> readers: poll go', then v
  launch n+1   re-arm: zero, wait, put go --> writer: poll go, store v' --> readers: poll go', then v'
               (go' is any tagged pair or cleared word that depends on go)
```

### The mailbox view

`Mailbox(scratch, tag, plan, trace_table, peers, stuck)` is the view that a
stage gets (`peers` for a plan of `world` > 1, `stuck` for a stuck-poll
record buffer; both default to none):

| Method | Use |
| --- | --- |
| `put(region, index, payload, mask)` | Publishes 32-bit payloads at pairs `index` of a region. |
| `poll(region, index)` | Waits for the pairs and returns the payloads. |
| `poll_many(regions, indices)`, `poll_pairs(offsets)` | Polls several index tensors, four in one round trip. `pairs(region, index)` gives the offsets for `poll_pairs`, so one tensor can mix regions. |
| `poll_waves(region, index, spin)`, `poll_many_waves(regions, indices, spin)` | Polls by the waves whose `spin` is non-zero only. Use them when whole waves hold pairs that the stage does not need. |
| `row(r)`, `row_offset(row)` | Address the copies of another row. |
| `pre_poll(region, hints)`, `pre_poll_spread(region, N)` | Let wave 0 spin on hint pairs before a wide poll. |
| `stamp(stage, point)` | Records a trace point. |
| `put_peer(region, peer, index, payload, mask)` | Publishes into another rank's copy of a peer region. |
| `store_words(region, index, values, mask)` | Stores untagged 32-bit words write-through, for `raise_flag` to publish. |
| `raise_flag(region, index)` | Waits for the CTA's `store_words`, then puts one flag pair. |
| `raise_flags(region, indices, mask)`, `raise_flags_at(region, indices, mask)` | `raise_flag` for several flags: a tuple of scalars, or a tensor with one flag a thread (one put for all of them). |
| `store_words_peer(region, peer, index, values, mask)` | `store_words` into another rank's copy of a peer region. |
| `raise_flag_peers(region, index)` | Waits for the CTA's `store_words_peer`, then puts the flag on every rank. |
| `poll_flags(region, indices)` | Waits for flag pairs; traps on timeout. It waits in one atomic poll instruction, or in the tagged polls' loop with `Plan(flag_poll_loop=True)`. |
| `load_words(region, index)` | Loads flag-published words past the caches. |
| `store_zs(region, index, values, mask)` | Stores zero-sentinel words of a fixed region write-through, with no flag. |
| `store_zs_peer(region, peer, index, values, mask)` | `store_zs` into another rank's copy of a fixed peer region. |
| `zs_peer_words(region, peer)`, `store_zs_words(base, index, values, mask)` | `store_zs_peer` in two steps, for a caller that stores to one peer many times: the base once, then the stores. |
| `poll_mixed(regions, indices)` | Waits in one spin for local tagged pairs, if any, and then fixed-region zero-sentinel words (four index tensors at most); returns the payloads and decoded words. |
| `rearm_zs(region, index, mask)` | Zeroes zero-sentinel words, in the stage that names the region in `Stage.clears` or `Stage.rearms`. |
| `check_parity(parity)` | Traps unless the peer copy alternates from the last launch (tests, benches). |

`mx.load_mxfp4_rows` polls the MXFP4 rows of a GEMV input in one round trip.

**Branch-free puts.** `mailbox.py` also has `put_branch_free`,
`put_peer_branch_free`, `raise_flag_branch_free` and
`raise_flags_branch_free`. They take the mailbox as their first argument and
store the same pairs as the methods of the same name, but with no branch around
the store. Use them only in a kernel whose code is near 128 KB, the reach of a
short branch: LLVM may place the block of a masked store after the kernel's end,
and the branches to it and back then become long jumps. A region must end,
over all of its rows, within 2 GB of its start (`Plan.put_reach_fits`), or the
kernel does not compile. Each put is chosen where it is called; there is no
plan setting.

## The GEMV

A decode GEMV `y[n] = sum_k x[k] W[n, k]` reads much more weight than it
computes. Thus a stage spreads a weight over many CTAs, a few 16-row blocks
on each CTA. It splits K over waves, so that each CTA keeps enough loads in
flight.

- **The MFMA.** One `v_mfma_scale_f32_16x16x128_f8f6f4` multiplies a 16x128
  MXFP4 A tile by a 128x16 MXFP4 B tile of 16 weight rows. MFMA row `m` holds
  activation row `m % RP`. Thus a launch of several rows reads each weight
  once. Each row's result depends only on its own A row, so it is bit for bit
  the one-row result.
- **The K split.** The waves own the batch dimension of a rank-3 MFMA layout.
  Wave `s` runs k-iterations `s, s + S, s + 2 S, ...`, so the waves stream
  adjacent 1 KiB blocks at each moment. A fixed-order sum over the batch
  dimension adds the waves' results.
- **Issue, then compute.** `load_weight_tiles` issues every weight and scale
  load of a task and does not wait. `gemv` multiplies the activation rows by
  the loaded tiles and returns `[rows, N]`. `gemv_zero`, `gemv_row`, and
  `gemv_result` serve a stage that reads other weights for each row (the
  routed experts).
- **Activations.** The A operand is in LDS as `[KP, 64]` packed E2M1 bytes
  and `[KP, 4]` UE8M0 scales, k-iteration major. `KP` is a power of two, at least
  the iteration count.
  Several rows end each row in padding (`PaddedSharedLayout`): the MFMA
  lanes of a multi-row GEMV read several rows at once, and rows whose
  starts share an LDS bank conflict (2.7 times slower at 4 rows).
- **Quantization.** `quantize_mxfp4` follows TokenSpeed's activation
  quantizer (Quark's "even" scale rule) on values rounded to BF16.
- **Puts.** `put_mxfp4_rows`, `put_bf16_rows`, and `put_bf16` publish
  values. The row versions do not publish the padding rows past the
  launch's rows. `pack_bf16_pairs` and `bf16_half` pack and unpack BF16
  pairs.

Weight layouts (`weights.py` builds them on the host):

- **Tiles: N16 order.** In each 16-row block, each 64-byte K chunk (one
  k-iteration) is a 1 KiB block in MFMA lane order. Lane `g * 16 + n` reads
  row `n`, K bytes `16 g .. 16 g + 15`, as one `dwordx4`. These are the bytes
  of TokenSpeed's dense `preshuffle_mxfp4_weight` and of its N16 MoE banks.
  Thus a monokernel reads these weights in place.
- **`"k4"` scales.** `[N/16][ceil(KI/4)][64][4]` UE8M0. Dword `j` of lane
  `g * 16 + n` holds the scales of k-iterations `4 j .. 4 j + 3`. One dword
  load serves four MFMAs.
- **`"n32"` scales.** The 256-byte cells of TokenSpeed's N16 MoE banks, each
  cell for two k-iterations (`n32_scales`).
  With `"n32h"`, the two K-split waves of a block take contiguous halves of
  K, so one dword load serves two k-iterations (`load_mxfp4_rows` with
  `HALVES` puts the activation rows in that order).

## Trace

A kernel profiler sees one launch. The trace shows the time inside the
launch: when each wave of each CTA starts a stage (`START`), has its inputs
(`READY`), finishes the computation (`COMPUTED`), and ends the stage (`END`).

- Stamps are `s_memrealtime` values, a 100 MHz clock (`TICK_NS` = 10) that
  all CUs share. Thus CTAs on different XCDs align on one timeline.
- Stamps go to an LDS table (`ds_write_b64`, which `lgkmcnt` counts).
  `vmcnt` counts stores as well as loads. A global store per stamp would thus
  make later load waits also wait for the stamp.
- `trace.allocate` makes the table, and `trace.flush` copies it to
  `trace_buf` once, at the end of the kernel. A 0 means that the wave did not
  reach the point.

## Writing a stage

A stage function takes `(mailbox, task, bundles..., region names, STAGE)`.
Its body has this order:

1. Poll the inputs that are already published.
2. Issue the weight loads.
3. Poll the other inputs.
4. Compute.
5. Put the outputs.

Rules:

- **A poll waits for every load before it.** `vmcnt` completes in order, so
  a poll also waits for the weight loads that its CTA issued before the
  poll. Poll an input that is already published before the weight loads.
  Issue the weight loads before a poll that waits.
- **Tiled weights skip L1.** A launch reads each weight once. The tiled
  loads (`bf16.load_weight_tiles`, `mx.load_weight_tiles`) use `.cg`, which
  streams faster. Row-major loads that read part of a cache line per row
  keep L1.
- **Few pairs per thread.** A polled pair holds two VGPRs for its address
  and two for its value until the poll returns. Poll about 12 to 30 pairs
  per thread. Poll wide inputs of many rows in groups of rows.
- **Throttle wide polls.** Use `pre_poll` before a poll that all waves of
  many CTAs make.
- **Issue loads without waits.** The issue sequence is the stream: a wait in
  it holds back every later load. Three things add such waits:
  - A loaded value that the code uses at once. A `"k4"` scale dword stays
    whole until the MFMA takes its byte (`mx._scale_operand`).
  - A base for each lane. A base that a reduction computes (an expert from
    the routing) is not known to be wave-uniform. Every buffer load then
    becomes a loop over the lanes' bases. Mark the base with
    `_extern.wave_uniform_i32`.
  - A branch around loads. Two load sequences that join need copies at the
    join, and the copies wait for the loads. Select the base with a scalar
    `gl.where` and keep one sequence.
- **Issue early on shared CTAs.** If a CTA runs two stages, split the first
  stage into `<x>_issue` (the loads that need no mailbox input) and
  `<x>_finish` (the rest). A combined helper then issues the loads of both
  stages first. The early loads must not poll a region whose producer runs
  later on the same CTA.
- **Two kinds of stage.**
  - A stage that streams weights serves every row in each task, so it reads
    each weight once. Keep the rows as the leading tensor dimension (indices
    from `Mailbox.row_offset`). One poll, one reduction, and one put then
    serve all rows.
  - A stage whose work is one request's state (a recurrence, attention, a
    conv) runs one task per row and task: `row, task, tok =
    schedule.row_task(PLAN, task, PER_ROW)`, then the one-row code on
    `mb.row(row)` and `bundle.row(row)`. In a verify, it carries the state
    from token `tok` to `tok + 1`. It reads the values of the launch's earlier
    tokens from their mailbox rows, not from the cache.
- **Operands go in bundles.** Each stage module has an `@aggregate` bundle
  for each operand group. The kernel takes one tuple for each bundle and
  builds the bundle at its top with `Bundle(*tuple)`.
- **Stamp the trace points** `START`, `READY` (after the polls), `COMPUTED`,
  and `END`.

## Gluon notes

- `@aggregate` makes `__init__` from the annotations. A field that is `None`
  or a `str` becomes a constexpr. A tuple kernel argument can hold `None`
  members.
- JIT tuples cannot hold types. A JIT function's constexpr return value
  becomes a tensor when you assign or concatenate it. A
  `constexpr_function` does not receive the semantic object, and the JIT
  dependency scanner rejects plain Python helpers. Compute types and
  layouts in a `constexpr_function` from plain values, for example
  `offsets.type` (see `mailbox._poll_types`).
- `gl.inline_asm` takes tuples of arguments and result types. It expands a
  constraint group for each element of a tuple. Clobbers can go on the
  constraint of the last group of one element. Thus one `poll` serves any
  number of index tensors.
- A module-level int that JIT code uses must be a `gl.constexpr`. A name that
  is a constexpr in one place and a runtime value in another place of the
  same function does not compile.
- The backend schedule depends on the order of address arithmetic. A change
  of that order alone moved a layer by 0.2 to 0.4 us. Compare the timing of
  each change, also of a refactor.
- The compiler loads a kernel argument where it is first used, so a stage
  after a poll can wait out a scalar cache miss for each argument. To load
  arguments while a poll waits, read them before it in an asm that returns
  none of them (`glm53_flash/experts.py`'s `_touch`). An asm that returns a
  pointer (through an integer) drops the argument's known alignment, and
  the loads through it scalarize.

## ISA checklist

Read the kernel's AMDGCN from the Triton cache. Look for these items:

- `sc1` on every poll load and every put.
- No spills: no `scratch_store` or `scratch_load`, and a private segment size
  of 0.
- No `s_load_dwordx16` whose values stay live across stages.
- No `s_load` of kernel arguments waited on between a poll and the loads it
  gates (see [Gluon notes](#gluon-notes)).
- The expected count of `v_mfma_scale_f32_16x16x128_f8f6f4`.
- The weight loads before the first poll of the stage.
- No `v_readfirstlane` loops around buffer loads (a base for each lane).

## Performance workflow

Placement (each stage's `base`) is the main tuning knob. Make each decision
from a measurement:

1. Record the timeline (see [Trace](#trace)). Find the critical path.
2. Change the placement:
   - Put a stage that streams weights on CTAs that are idle while other
     stages produce its inputs, so that its loads overlap the wait.
   - CTAs without a task in the first two stages sleep for a short time
     first (`schedule.head_sleep`). Without this, their weight streams
     compete with the critical path.
   - Issue a task's loads that need no mailbox input at the beginning of
     the first task that its CTA runs (see "Issue early on shared CTAs" in
     [Writing a stage](#writing-a-stage)).
   - Give a long serial task its own CTA.
   - For a selection over many items, poll the inputs once into LDS in
     chunk tasks, and let the chunks exchange only the counts of each radix
     pass. Do not poll the items again for each pass, and do not pass
     candidates through levels of tasks: each level costs a poll, a select
     and a compaction.
3. Time layer kernels cold, with several copies of the weights in
   rotation. Warm replays hit the Infinity Cache and hide 2 to 4 us.
4. Compare the old and new kernels in interleaved runs in one process, also
   for refactors (see the last item of [Gluon notes](#gluon-notes)).
5. Time the server with CUDA-graph events over several fresh servers, run
   alternately. End-to-end TPOT changes by 10 to 25 us between server
   instances.
6. Read the ISA (see the [ISA checklist](#isa-checklist)) and use
   `rocprofv3 --kernel-trace` for the gaps between launches.

## Tests

Tests are in `tokenspeed-kernel/test/amd/gfx950/ops/monokernel/`:

| Test | Covers |
| --- | --- |
| `test_plan.py` | The plan checks, the region offsets of each row, `Plan.only`, `Plan.key`, and `placement`. |
| `test_mailbox_gfx950.py` | Stage rounds, and polls that read only the current launch's pairs. |
| `test_mx_gfx950.py` | The MXFP4 quantizer, the GEMV against a dequantized reference, rows against one-row launches, and the GEMV on TokenSpeed's MoE banks. |
| `test_monokernel_example_gfx950.py` | The two-stage example kernel. |

`monokernel_testing.py` holds the shared helpers: the MXFP references, and
`fill` and `payloads` to write and read the mailbox regions.
