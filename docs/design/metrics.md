# Multiprocess metric ownership

Python and Rust metrics share one Prometheus multiprocess root and one scrape.
They do not share a writable file. Both implementations cache file lengths and
sample offsets, so a process-wide filename alone is not a writer identity.
Opening or truncating another writer's file can invalidate those caches.

Python keeps its standard files directly in the configured root. Each Rust
Exporter owns a newly created `rust/<pid>-<sequence>/` directory. Its leaf
filenames remain standard: `counter_<pid>.db`, `histogram_<pid>.db`, and
`gauge_livemax_<pid>.db`, with the real process PID. The exporter never reuses or
truncates an existing writer's file. Shared metric owners retain the same
exporter through `Arc`; independently constructed exporters have separate leaves.

The engine registers one `runtime.metrics.multiprocess.MultiProcessCollector`.
Every scrape discovers root `*.db` and the single level of Rust writer leaves,
then calls the standard `prometheus_client` `MultiProcessCollector.merge` once.
This retains the normal counter sums, histogram accumulation, gauge modes and
PID labels. Lazy files appear on subsequent scrapes. Temporary unpublished files
and directories outside this layout are not metric sources. Malformed published
files remain errors rather than being skipped or treated as zero.

## Serving snapshots

Each serving exporter with a Prometheus root owns one writer thread. Updates
replace the pending absolute value of each sample. A histogram observation
updates its sum and bucket in the same batch. Every 100 ms the writer swaps
out the pending batch, releases the producer lock and writes the files. A
failed sample is retried unless a newer value has superseded it. Pending
memory scales with distinct samples, independent of the update rate.

Scrapes see the most recently published values. A slow filesystem can extend
the delay beyond one interval. Plugin events retain their own delivery
semantics. Direct users of `Exporter::new` get immediate writes.

## Retirement

The final owner wakes and joins the serving writer for a last flush before
file retirement. A hard kill can lose updates pending since the last flush.

A Rust exporter dropping its final owner removes only its own live-gauge files.
Its counter and histogram files remain: deleting those would lose cumulative
history. The standard collector tolerates live gauges disappearing between file
discovery and reading.

The launcher records each native host's multiprocess root at spawn. After
`HostProcess.join` or `exitcode` confirms that child exited, it invokes standard
`mark_process_dead` for the root and that PID's Rust leaves. This covers hard
child failures that cannot run Rust destructors, while preserving other processes'
files and all cumulative history. A failed bootstrap send also kills, reaps and
retires its child. The final process-tree hard kill is followed by bounded reaping.
Merely sending a signal, or seeing a forward thread fail, does not establish
process death and must not delete a live writer's files.

`is_alive` remains a pure process-state check because the launcher's signal
handler calls it. Metric cleanup performs no file I/O from that signal path.
An I/O failure during confirmed-exit cleanup is logged and can be retried by a
later join or exit-code observation; it does not interrupt cleanup of other ranks.

The collector never guesses process death on a scrape. Deployments own the root's
lifetime and should use a directory private to the launch. If a supervisor itself
is killed, an external owner must retire its directory after confirming the whole
process tree exited. A shared persistent directory needs explicit lifecycle
ownership; PID existence alone does not establish identity across PID reuse or
PID namespaces. This layout prevents future writer collisions; it does not repair
files already corrupted by a previous writer.
