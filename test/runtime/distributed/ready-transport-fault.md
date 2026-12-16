# Ready transport fault validation

The fault harness consists of ready_transport_fault.c,
test_ready_transport_fault.py, test_ready_transport_fault_proxy.py and
test_ready_fault_cleanup.py. These are isolated test artifacts; the production
transport has no fault switch.

The proxy delegates all data movement to the real Mooncake library. Only the
first write on a thread named ts-ready-write in a D1 rank is intercepted.
The hold and error-after-success modes intercept its completed return; the
partial-write-error mode submits a strict subset before returning an error. P→D writes, nonce reads, native
registration and all other calls are forwarded unchanged. A transfer may contain
several native calls: this boundary proves one actual call completed, not that
the whole KV handoff completed. The proxy never copies KV itself.

Use a fresh three-actor deployment for each mode:

- hold-success retains the successful native return until the controller creates
  the owned release file. With max_write_tasks set to 1, another D2 import cannot
  receive an exclusive source claim. Releasing the return allows both original
  requests to complete, with exact output IDs and migration stages 1,2,3,4,6.
- error-after-success changes that successful return to -EIO. This exercises the
  unknown-retirement contract, not a physical NIC failure. The controller
  requires Transfer failure stages 1,5, rejection of new Bootstraps on source and
  target, retained active pages and transfer grants, and drain deadlines without
  success ACKs after ordinary held work is aborted. Fresh later load versions
  prove the engines keep running. There is no native retirement fence after this
  error, so it must remain closed until the owned deployment is replaced.

- partial-write-error submits only the first span, or first field of the first
  page, with its byte length halved (at least one byte). It requires a nonempty
  strict subset of the requested native call, preserves the original addresses
  and strides, waits for the real native return to be zero, then returns -EIO
  without submitting the remainder. No CPU KV copy or NIC change is involved.
  Checked 64-bit arithmetic rejects an empty, indivisible one-byte, or
  overflowing request before invoking the real writer. The log records
  requested, submitted, copied and unsubmitted bytes; these are for that native
  call, not an inferred total for every call in the handoff. A genuine native
  failure is propagated and cannot satisfy the partial-success precondition.

All D1 and D2 DP ranks execute a normal local reference first. The original
cross-host harness profiles every rank and checks real CUDA graph/DeepEP kernels
when selected. All actors load the same proxy bytes and record the underlying
real Mooncake SHA256. Analysis still checks matching model/native files, real
RDMA startup, actual per-rank GPU execution and cleanup of owned sessions.

Build on Linux without modifying any installed package:

```sh
cc -shared -fPIC -O2 -std=c11 -Wall -Wextra -Werror \
  test/runtime/distributed/ready_transport_fault.c \
  -o /ABS/OWNED/ready_transport_fault.so -ldl -pthread
```

Start from a valid native cross-host plan. D2 must have at least two attention-DP
replicas, each retaining B=2, so two imports can compete for one source writer.
Use one finite ignore_eos case; supply an explicit seed if it is sampled. Give
each run fresh ports, actor work directories and controller artifacts. Add:

```json
{
  "fault": {
    "mode": "hold-success",
    "proxy_library": "/ABS/OWNED/ready_transport_fault.so",
    "real_library": "/ABS/INSTALLED/libtokenspeed_transfer_engine.so",
    "max_wait_s": 120
  }
}
```

Use separate fresh plans for error-after-success and partial-write-error. The actor wrapper
writes max_write_tasks=1 to its owned pool config; other execution parameters
remain those of the plan. Copy both source files and the matching proxy to both
hosts. The real library must resolve to matching installed bytes on both hosts.
Never replace the original library file.

Run from the repository root and include it on the Python import path. Start
the controller first, then the three actors on their planned hosts:

```sh
export PYTHONPATH="$PWD:$PWD/python:$PWD/tokenspeed-kernel/python${PYTHONPATH:+:$PYTHONPATH}"
python test/runtime/distributed/test_ready_transport_fault.py --plan PLAN.json validate-plan
python test/runtime/distributed/test_ready_transport_fault.py --plan PLAN.json controller --artifact-dir /ABS/CONTROLLER
python test/runtime/distributed/test_ready_transport_fault.py --plan PLAN.json actor --role p
python test/runtime/distributed/test_ready_transport_fault.py --plan PLAN.json actor --role d1
python test/runtime/distributed/test_ready_transport_fault.py --plan PLAN.json actor --role d2
```

After the controller finishes, stop only those actor wrappers, collect their
work directories under /ABS/CONTROLLER/actors/p, d1, d2, then run:

```sh
python test/runtime/distributed/test_ready_transport_fault.py --plan PLAN.json analyze --artifact-dir /ABS/CONTROLLER
```

The injected error intentionally prevents native drain. The actor wrapper
therefore uses its bounded TERM→KILL cleanup for that owned session. Signal the
actual Python actor wrapper, not a runuser/su parent whose short teardown grace
can kill the wrapper before it writes after.json. Never synthesize that record.
The wrapper records the actual engine returncode and the owned PID/start-time
pairs successfully signalled with SIGKILL, separately from remaining processes.

Ordinary runs and hold-success require returncode 0 or -15 and reject forced
cleanup. Only the two error modes may accept D1/D2 returncode -9, after analysis
revalidates the successful real write and injected-error events, passed fault
case, both no-ACK drain deadlines, fresh rank reports and unchanged isolated
GetAdmission ownership. SIGKILL additionally requires the wrapper's actual
forced cleanup record. P must still exit normally; every actor must have a real
after.json and no remaining owned processes. Report cleanup records preserve
the actual returncode and label forced replacement as non-graceful. Neither
replacement nor an empty process list proves DMA retirement or memory release.

For both error modes, page retention is measured only after all unrelated
owned requests have cancelled. GetAdmission must show exactly one occupied
resident slot on the source and target ranks named by the failed claim, and
none on their healthy peers. The Ready ownership counts must identify only
that quarantined landing/import. The native allocator census must report
non-reclaimable blocks on both affected ranks; after Drain times out, their
exact counts must remain unchanged and healthy ranks must remain fully
reclaimable. This excludes evictable prefix entries and avoids attributing
other requests' cancellation or a stale active-page gauge to the failed DMA.
The raw load gauges, admission replies, cancelled request IDs and claim are
all retained in fault-result.json. A missing slot or zero retained blocks is
an immediate failure, not a condition to wait out.

Evidence version 2 additionally requires actual failed-request output and
notice observations before Drain and after each source/target Drain deadline.
Both continuously running output/notice readers must remain healthy. D2 must
have no chunks or ExecutorHello for the failed request; neither side may report
Imported, Accepted, Executing or Completed stages. The stored migration must
contain exactly ClaimConfirmed and a Transfer failure, and both admission
refusals must identify unconfirmed retirement. These checks observe the real
readers and migration records; they are not inferred from an empty load gauge.
The observation window ends after both fresh post-Drain allocator censuses.
It proves retained non-reclaimable counts and admission isolation within that
window, not physical page-ID equality or retirement of an actually broken NIC.

Older error artifacts lack the output/notice observation field. The new analyzer
rejects them explicitly instead of inventing empty observations. Their original
version's conclusions remain valid only for its recorded checks; rerun an error
case for the stronger evidence. Hold semantics and cleanup checks are unchanged.

Inspect fault-result.json, report.json, D1 fault/events-PID.jsonl, all actor
before/after records and real GPU traces. In hold mode, no ClaimConfirmed for the
second request before release is checked only after two real target reservations
are observed; afterward the same requests must complete. Any missing evidence
fails the run. The JSON fault result retains the primary exception if later
profile cleanup also fails.

CPU proxy checks compile an owned native memory-copy fixture. They verify the
proxy delegates before delay/error, preserves
the copied bytes and does not intercept P→D thread names. Partial-mode tests
exercise both span and page-grid ABIs against real owned CPU buffers, verify
that every unsubmitted byte retains its sentinel, and reject byte-count
overflow before native submission. They are not GPU proof:

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -c /dev/null \
  test/runtime/distributed/test_ready_transport_fault_proxy.py
```
