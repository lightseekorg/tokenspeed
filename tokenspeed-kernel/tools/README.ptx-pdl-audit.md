# Offline PTX ordering audit helper

`ptx_pdl_audit.py` is an optional, zero-dependency (Python standard library
only) advisory tool aligned with the narrow offline helper discussed in
[RFC #5117](https://github.com/lightseekorg/tokenspeed/issues/5117) (open
question 3). It runs directly with no package install, CUDA toolkit, GPU, or
CI integration.

## Non-universality of wait-before-dependent-release

Wait-before-dependent-release is **not** a universal PDL correctness
requirement. For example,
`tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/cute_dsl/k3_decode/oproj/consumer.py`
intentionally invokes `griddepcontrol_launch_dependents()` before
`griddepcontrol_wait()`. By contrast, kernels such as RMHA
`FlashAttentionDecodeSm100Bias` ([PR #5088](https://github.com/lightseekorg/tokenspeed/pull/5088))
enforce a caller-specific contract requiring every CTA to execute
`griddepcontrol.wait` before releasing `reduction_kernel` because
`reduction_kernel` prefetches `gate`/`sink` before its own wait.

Accordingly, the CLI never assumes a default PDL rule; you must select an
explicit contract via `--contract` or provide both `--wait-op` and
`--release-op`.

## Built-in contracts

List built-in contracts with:

```bash
python3 tokenspeed-kernel/tools/ptx_pdl_audit.py --list-contracts
```

1. **`pdl-wait-before-release`** (opt-in, motivated by PR #5088):
   checks that every reachable `griddepcontrol.launch_dependents` is preceded
   by an unpredicated `griddepcontrol.wait` on every control-flow path.
2. **`tcgen05-alloc-after-gdc-wait`** (RFC #5117 explicit `tcgen05` contract):
   checks that every reachable `tcgen05.alloc` (including dot-qualified forms
   such as `tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32`) is
   preceded by an unpredicated `griddepcontrol.wait` on every control-flow
   path.

Custom narrow contracts can also be checked:

```bash
python3 tokenspeed-kernel/tools/ptx_pdl_audit.py kernel.ptx \
  --function KERNEL_ENTRY \
  --wait-op griddepcontrol.wait \
  --release-op tcgen05.alloc
```

For PTX files with multiple functions, select the audited body with
`--function KERNEL_ENTRY`.

## Verdicts and exit codes

The helper distinguishes three advisory outcomes (plus input/parse errors):

| Status | Exit code | Meaning |
| --- | --- | --- |
| `NO_FINDING` | `0` | No reachable path to the target opcode bypasses an unpredicated prerequisite wait under the selected contract, and no reachable unsupported control flow was found. |
| `WARNING` | `1` | At least one reachable target opcode has a candidate bypassing witness path (with PTX line numbers and basic-block transitions) that does not contradict an unchanged single predicate. |
| `INCONCLUSIVE` | `3` | No feasible `WARNING` witness was established, **and** the audit found reachable unsupported control flow (`call*`, `brx*`, indirect/undefined `bra*`, unknown `ret*`, `trap`, unparsed statement), a syntactic bypass that contradicts an unchanged predicate, or a state-budget cutoff. |
| error | `2` | CLI usage error, unreadable file, missing/ambiguous function, or unterminated block comment. |

Unreachable unsupported control flow (for example after an unpredicated
`ret.uni`, `ret`, `exit`, or `bra`) is ignored and noted separately instead of
failing or forcing `INCONCLUSIVE`.

## Scope and limitations

- Models PTX labels, `;`-separated and multi-line statements, `//` and
  `/* ... */` comments (preserving line numbers), opcode modifiers containing
  `::`, direct `bra`/`bra.uni`, and `ret`/`ret.uni`/`exit` (with predicated
  branches and predicated terminators retaining fallthrough edges).
- Matches opcodes by exact name or dot-boundary prefix (so `tcgen05.alloc`
  matches `tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32` without
  matching `tcgen05.dealloc`).
- Tracks single-predicate assumptions conservatively for unchanged predicates
  within a function (dropping a predicate whenever it appears in the first
  operand or across any `call*`); it does **not** perform full SMT,
  value-range, inter-procedural, or multi-thread/warp-divergence analysis.
- Other RFC #5117 mechanical red flags (loop `mbarrier.init` without `inval`,
  generic SMEM <-> TMA without `fence.proxy.async.shared::cta`, relaxed
  last-block handoffs) are **not** yet implemented in this helper.
- Does not validate PTX syntax, inspect SASS, model PTX-MCM memory ordering,
  or prove kernel correctness. Combine with source review, target-architecture
  SASS inspection, and executable GPU tests (e.g.
  `tokenspeed-kernel/test/nvidia/ops/test_pdl_dependent_reads.py`).

## Running the CPU-only tests

```bash
python3 -m unittest discover -v -s tokenspeed-kernel/tools -p 'test_*.py'
```

## Fixture compilation validation (`sm_100a`)

The three `tcgen05` fixtures (`tcgen05_alloc_after_gdc_wait.ptx`,
`tcgen05_alloc_unconditional_before_gdc_wait.ptx`, and
`tcgen05_alloc_before_gdc_wait.ptx`) assemble cleanly with zero warnings under
CUDA 13.2 `ptxas -arch=sm_100a -v -Werror` (no GPU execution required):

```bash
for f in tokenspeed-kernel/tools/fixtures/tcgen05_*.ptx; do
  /usr/local/cuda-13.2/bin/ptxas -arch=sm_100a -v -Werror -o /tmp/check.cubin "$f"
done
```

The earlier PDL control-flow fixtures (`pdl_wait_*.ptx`,
`pdl_correlated_join_inconclusive.ptx`, `pdl_predicated_exit_and_ret_uni.ptx`,
and `pdl_reachable_call_inconclusive.ptx`) are intentionally schematic (for
example, omitting `.param` loads or containing unreachable unresolved
`call.uni`/`brx.idx`/`bra` targets to exercise control-flow edge cases).
