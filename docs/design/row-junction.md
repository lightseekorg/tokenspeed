# Row junctions

In a tensor-parallel prefill past the decode widths each attention and MoE layer ends in a row
junction (`AttnResRowJunction`, used through `K3AttnComm.mix_rows`): one launch
on each rank sums the rank's own rows of the staged partial in the NVLink
switch, mixes them into the next AttnRes input, keeps the residual rows and
multicasts the mixed rows to every rank. Rank `r` owns rows
`[r * share, (r + 1) * share)` with `share = ceil(rows / 8)`.

## Decode widths

Through the decode rows it is prepared for, the AttnRes junction can be the
mailbox one (`AttnResJunction`): each rank pushes its partial rows to their
owners, which sum them in rank order as the BT all-reduce does, over four or
eight ranks. From 64 rows a rank (`_OWNED_JUNCTION_MIN_TOKENS` over eight
ranks: 512 rows on eight, 256 on four; `K3AttnComm.owns_rows`) its owned-row
launch (`mix_owned`, used through `K3AttnComm.mix_owned_rows`) serves instead
of the row junction and keeps the residual row-owned. Its shares are the
runtime's `scatter_count` split (`owned_row_share`): consecutive rows, the first
`rows % ranks` ranks owning one row more. The owner of a share sums its rows,
mixes only them, keeps their residual and multicasts the mixed rows, which
every rank collects into the junction's `mixed` rows, as the row
junction's into its `hidden` ones; a residual that starts from the sum lands in
its `residual` rows. The sums and the mix keep the mailbox junction's bits, but
for the sign of zero: the Lamport rows carry -0.0 as +0.0. It takes the
complete partial, never windows, so decode graphs capture it.

- **The MoE's residual.** A TP MoE on the eight attention ranks
  (`moe_takes_owned_rows`) sums the residual into its output by adding
  column block `r` of every row on rank `r` before its reduce. The attention's
  owned-row launch therefore also stores each residual row's column blocks into
  Lamport rows of the ranks that inject them, which each rank collects before
  the launch ends (`residual_columns`).
- **Attention DP.** An expert-parallel MoE under attention DP
  (`attention_dp_moe_takes_owned_rows`) routes each rank's own share and sums
  it there, so its tail takes `mix_owned_sum` (through
  `K3AttnComm.mix_summed_rows`), which has no reduce stage: the owner adds the
  prefix, routed and shared rows in `add3`'s order, mixes them and multicasts
  the mixed rows. Every rank thus gathers the next layer's input, not the
  residual.
- **Taps.** A layer whose output a DSpark tap reads gathers the residual rows
  with `gather_owned`, on two parities of their own that consecutive gathers
  alternate.
- **Threshold.** The owner mixes its share of the rows, which saves bandwidth
  growing with rows times sources, but its mix sits between the sum and the
  multicast, a fixed extra hop. Below 64 rows a rank, every rank mixes every
  row: there a step of K3.1 (sources 2 to 9) saves less than the hop and its
  taps cost.

## Windows

The GEMM that stores the partial (the o-projection, the MoE latent up) can store
it in windows instead (`RowWindows`): window `w` is rows
`[w * window_rows, (w + 1) * window_rows)` of every rank's share, and the
junction takes each window's rows once every rank has signalled it. The GEMM
then runs beside the junction instead of before it. A window is one strided
batched GEMM over the rows every share holds, plus a second one over the other
seven shares where the window passes the shorter last share's end.

`AttnResRowJunction.window_rows` sets the window: three rows for each CTA of
the waiting launch, from three windows on (fewer cost more than the overlap
saves), and larger windows where a share would hold more than the sixteen
windows the signal slots cover. `K3AttnComm.row_windows` hands out windows only
for a partial that `mix_rows` will take.

**Bit-identical projection.** A windowed partial is bit-identical to the
unwindowed one: each row's sum, mix and stores run on the same owner rank in the
same order, and each row's GEMM output is one dot product per column over the
whole `K`. That rests on the window GEMMs and the unwindowed projection (the
registry's `mm` for the o-projection, `addmm_` for the latent up) reducing `K`
in the same order, which cuBLAS does where neither splits `K`. Tests check it on
the GPU they run on, at the GPU's own window, with a window across the shorter
last share and with the most windows.

**A launch accepts only its own round.** On each rank the producer stream opens
a round (`window_open`: a one-thread kernel that advances the rank's 64-bit
round, then the event that the launch waits for) and signals each window after
its GEMM with the round it reads (`window_ready`). `RowWindows.project` returns
the round's handle, which `mix_rows` hands to the launch; the junction accepts
only the round it opened last, once, so a launch cannot run on a round it did
not open. The launch reads the round once at its start and waits for slots
equal to it. A round is opened once per launch on every rank, so the ranks'
rounds agree, and the signals of a round whose launch never ran (a forward that
stopped between its windows and its junction) carry an older round that no
later launch accepts. Rounds do not wrap in practice, and a wrap skips round 0,
the slots' initial value. Nothing clears the slots, and a captured graph
replays the rounds with no host state.

## Deadlock freedom

A waiting launch spins on signals that kernels launched beside it produce, so
it must never keep them from running:

- **Residency.** The launch has `window_ctas_for(SMs)` CTAs, at most half the
  SMs, launched as 2-CTA clusters; the binding refuses more. It therefore
  occupies whole TPCs, and the window GEMMs, whose tiles also run as CTA pairs,
  always find whole TPCs it leaves free. Without the clusters a launch spread
  over one SM of every TPC left no TPC for a 2-CTA GEMM tile, and the rank hung.
  Where half the SM count is odd, the CTA count is the even one below it, one
  fewer than the launch on a complete partial; a CTA then takes a few more
  rows, and the window rule counts the CTAs the waiting launch has. The
  argument assumes that the TPCs the launch leaves free are not all held by
  another kernel that spins too, such as one of another process sharing the
  GPU through Multi-Process Service (MPS); then the producers cannot run, and
  the launch traps at its deadline instead of hanging.
- **Enqueue order.** The producer stream enqueues every window's GEMM and signal
  before the junction enqueues the launch on its own stream, which waits only
  for the round's start; the producer stream then joins the launch. The stream
  is created outside Torch's stream pool, whose streams wrap around and are
  shared with other components: no other work runs behind the spinning launch,
  and the pool hands every other component the streams it would have without
  the junction. Nothing that the launch waits for is enqueued behind it, and no
  kernel ordered after the launch can take the producers' SMs first. Under
  graph capture the next kernel's programmatic edge reaches the launch, but it
  is also ordered after the last signal, so it can start early only once every
  producer is done.
- **Lazy loading.** Loading a module waits for the running kernels. The
  junction, open and signal kernels are loaded when the junction is built
  (`attn_res_rows_load`), and a window GEMM loads at its own launch, which comes
  before the launch it feeds; a captured graph loads everything at capture. So
  no load waits on a spinning launch.

**A stuck wait stops the process.** One deadline, from the process groups'
timeout minus a margin (`in_kernel_wait_timeout_ns`, which the sampler
broadcast's waits use too), bounds every wait of a windowed launch together:
the barriers with the other ranks' launches at its start and end, and its
window waits. Past it the launch traps, so a missing producer or a peer that
never launches gives a GPU error instead of a hang. A launch on a complete
partial waits for no producer; its barriers, like the row gather's, keep no
bound.

## Memory

The signal slots and the round live past the barrier flags, in the same
symmetric allocation: one more symmetric allocation at startup, even unused,
slowed decode at one request by about 0.2% (measured). Like the junction's
other symmetric buffers they keep the communication lifecycle: a memory
release keeps them, so the ranks' rounds stay equal across release and resume.
The junction's peer-pointer tables are ordinary tensors and live in the memory
saver's `runtime_states` region, so a release leaves no ordinary allocator
segment. The AttnRes junction does the same with its peer tables and its
`reduced`, `columns`, `mixed` and `residual` rows: on resume they come back
with their contents and addresses, so the -0.0 Lamport markers `mix_owned`
waits on and the addresses decode graphs captured stay valid. Those rows and
`gather_owned`'s parities exist only where the residual stays row-owned
(`residual_rows_stay_owned`, the junction's `keeps_rows`), and the column
blocks only on eight ranks. Its mailboxes and gather buffers are symmetric and
keep the communication lifecycle. The peer table of `gathered` (below) is an
ordinary tensor in the same `runtime_states` region.

## Lending the gather buffer

Kimi-K3 lends the row junction's gather buffer (`gathered`) to the DSA
prefill's inverse row exchange (`lend_head_row_workspace` in
`prefill_head_exchange.py`), with the junction's peer table and symmetric
handle for it. After the sparse core of a row-sharded prefill, every rank
stores its rows of each peer's attention heads straight into that peer's copy,
between two barriers of the handle: the first waits until every rank is past
its previous use of the buffer, the second until every store landed. The rows
the exchange returns are a view of the buffer that the value projection reads
(`project_values`, or `mla_project_value` after the backend returns them) into
its own output, which the o-projection then reads.

The buffer is idle from the core's output to that value projection. Its only
writer is the junction's `gather`, which starts with a barrier of every rank's
launch, and each rank launches it after its earlier value projection on the
same stream, so no gather overlaps the exchange or the rows' reader;
`K3AttnComm.gather_rows` clones the gathered rows. Forwards with more rows than the junction stages
keep the NCCL exchange. The loan is module state that a forward reload keeps.
