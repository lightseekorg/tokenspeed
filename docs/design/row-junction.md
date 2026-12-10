# Prefill row junctions

In a tensor-parallel prefill each attention and MoE layer ends in a row
junction (`AttnResRowJunction`, used through `K3AttnComm.mix_rows`): one launch
on each rank sums the rank's own rows of the staged partial in the NVLink
switch, mixes them into the next AttnRes input, keeps the residual rows and
multicasts the mixed rows to every rank. Rank `r` owns rows
`[r * share, (r + 1) * share)` with `share = ceil(rows / 8)`.

## Windows

The GEMM that stores the partial (the o-projection, the MoE latent up) can store
it in windows instead (`RowWindows`): window `w` is rows
`[w * window_rows, (w + 1) * window_rows)` of every rank's share, one strided
batched GEMM each, and the junction takes each window's rows once every rank
has signalled it. The GEMM then runs beside the junction instead of before it.
`AttnResRowJunction.window_rows` sets the window from the SM count and the
row count, and `K3AttnComm.row_windows` hands out windows only for a partial
that `mix_rows` will take.

**A launch accepts only its own round.** On each rank the producer stream opens
a round (`window_open`: a one-thread kernel that advances the rank's round, then
the event that the launch waits for), and signals each window after its GEMM
with the round it read (`window_ready`). The launch reads the round once
at its start and waits for slots equal to it. A round is opened once per
launch on every rank, so the ranks' rounds agree, and the signals of a round
whose launch never ran (a forward that stopped between its windows and its
junction) carry an older round that no later launch accepts. Nothing clears
the slots, and a captured graph replays the rounds with no host state.

## Deadlock freedom

A waiting launch spins on signals that kernels launched beside it produce, so
it must never keep them from running:

- **Residency.** The launch has at most half the SMs' worth of CTAs, launched as
  2-CTA clusters. It therefore occupies whole TPCs, and the window GEMMs, whose
  tiles also run as CTA pairs, always find whole TPCs it leaves free. Without
  the clusters a launch spread over one SM of every TPC left no TPC for a
  2-CTA GEMM tile, and the rank hung.
- **Enqueue order.** The producer stream enqueues every window's GEMM and signal
  before the launch is enqueued on the junction's own stream, which waits only
  for the round's start. The stream is created outside Torch's stream pool,
  whose streams wrap around and are shared with other components: no other
  work runs behind the spinning launch, and the pool hands every other
  component the streams it would have without the junction. Nothing that the
  launch waits for is enqueued behind it, and the stream that continues the
  forward joins the launch, so no kernel ordered after the launch can take the
  producers' SMs first. Under graph capture the
  next kernel's programmatic edge reaches the launch, but it is also ordered
  after the last signal, so it can start early only once every producer is
  done.
- **Lazy loading.** Loading a module waits for the running kernels. The
  junction, open and signal kernels are loaded when the junction is built
  (`attn_res_rows_load`), and a window GEMM loads at its own launch, which comes
  before the launch it feeds; a captured graph loads everything at capture. So
  no load waits on a spinning launch.

**A stuck wait stops the process.** Each window wait is bounded by time
(`%globaltimer`), from the process group's timeout minus a margin, and traps
past it. A missing producer or a peer that never reaches the round then gives a
GPU error instead of a hang.

## Memory

The signal slots and the round live past the barrier flags, in the same
symmetric allocation: one more symmetric allocation at startup, even unused,
slowed decode at one request by about 0.2% (measured). Like the junction's
other symmetric buffers they keep the communication lifecycle: a memory
release keeps them, so the ranks' rounds stay equal across release and resume.
The junction's peer-pointer tables are ordinary tensors and live in the memory
saver's `runtime_states` region, so a release leaves no ordinary allocator
segment.
