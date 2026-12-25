# General agent guidelines

> If an `AGENTS.local.md` file exists alongside this file, read and respect it;
> it contains developer-specific overrides that supplement this shared guidance.

## Collaboration principle

The TokenSpeed core team designs and implements core features.
This isn't a matter of distrust in external contributions — writing code has
gotten cheaper, but reviewing it, validating it, and deploying it safely at
production scale hasn't. If anything, that cost has gone up. As Steve Jobs
put it, A players want to work with A players. The gap between the best
people and average people is more than tenfold.

## Development environment

* Before any work, check for a local Python venv and, if one exists, activate
  it.
* If a local Python venv exists, don't install pip packages outside it.
* For kernel or forward-path iteration, serve with `--allow-reload-forward` and
  run `ts reload-forward` after each edit instead of restarting; validate the
  final change on a freshly started server before opening a PR.

## Code changes

* Avoid breaking changes. Public APIs, command-line options, configuration
  schemas, kernel signatures, and runtime contracts must remain backward
  compatible. Do not remove or rename parameters, remove accepted values,
  change defaults, or narrow supported inputs in a way that breaks startup or
  existing workloads. Reject such changes unless a concrete, documented need
  makes the break unavoidable and the PR explicitly justifies it and includes
  a migration plan.
* Add tests for the changed code. A unit test must fail only when the code
  under test is wrong: test behavior through real classes, not structure
  (symbol existence, hierarchies, signatures, source text), mock call
  choreography, or third-party packages. Avoid mocks and `SimpleNamespace`
  unless definitely required; mock only what the test environment genuinely
  lacks: GPUs, process groups, network, model weights.
* Update docs for the changed code. Use concise comments to explain code
  where it might be tricky for humans to understand. Keep project- and
  component-level (design) docs focused on the high-level picture. Put docs in
  the right place and avoid duplicating the same content across many places.
* Make data flow explicit and prefer a functional style. Return computed results
  instead of using preparation functions with no return value to silently
  populate object state. Pass inputs and per-operation working state explicitly;
  keep necessary mutations localized behind clearly named operations.
* Apply `const` to read-only methods, views, and immutable configuration where
  appropriate. Do not use `mutable` merely to hide side effects in a query.
* Keep names consistent when the same data passes through functions and layers.
  Rename a value when its meaning or unit changes, and distinguish counts,
  indices, exclusive bounds, and token/block/page units explicitly.
* For code comments, use common/existing terms for easy human understanding;
  avoid obscure terms or coining unnecessary new concepts.
* Parameters that select execution paths, algorithms, or correctness-critical
  behavior must be explicit and have no defaults. This includes execution modes,
  backend selection, and flags that switch between implementations.
* Genuinely optional inputs may have defaults when omission has a clear meaning
  within the selected path. Review each default individually. Convenience alone
  does not justify defaulting a behavioral choice.
* Wrappers must preserve explicitly supplied arguments and must not silently
  discard unsupported arguments.
* Avoid defensive fallback. Propagate errors and fail explicitly by default.
  Introduce fallback or automatic recovery only when justified by a concrete,
  documented need.
* Preserve zero occupancy after memory release (see
  `docs/design/event-loop.md`). Review every new or changed runtime GPU
  allocation, including lazy initialization, workspace growth and storage
  retained by views. Persistent runtime tensors must use the memory saver's
  CPU-backed named regions so `weights` release/resume unmaps/restores their
  storage while preserving addresses and contents; keep the existing
  discard/rebuild and communication lifecycles separate. Even a small tensor
  must not pin an ordinary allocator segment. Changes that add or move
  allocations must extend GPU release/resume regression coverage through the
  affected path, including repeated cycles and any lazy allocation or growth:
  after draining and release, ordinary Torch CUDA allocator segments
  (`segment_pool_id=(0, 0)`) must occupy 0 bytes, and resumed execution must
  remain correct with restored persistent data and addresses.
* Kernels must generalize beyond example configurations. Restrictions on
  tensor shape/layout/contiguity, communication topology, SM versions/counts,
  model names must reflect correctness requirements or measured performance
  tradeoffs, not just tested configurations. Derive launch parameters from
  inputs and hardware properties where possible. Verify the intended kernel
  is selected; passing through a fallback can hide performance regressions.
* Use absolute imports instead of relative imports.
* Use f-strings for Python string interpolation, including logging messages.
  Keep format templates required by APIs such as `strftime` and logging
  formatters in their required syntax.
* Declare and initialize instance fields explicitly in `__init__` or as
  dataclass fields. Do not attach undeclared attributes after construction.
  Represent optional state with an initialized field, such as
  `self.x: int | None = None`, rather than a sometimes-missing attribute.
  Access fields directly; avoid `hasattr`, `getattr`, and `setattr` for class
  state, including fallback values that hide missing declarations.
* Use the repository's full MIT license header for copyright notices; do not use
  an abbreviated copyright-only header.
* Before creating commits, run exactly `pre-commit run --all-files` and
  include any formatter changes. Do not substitute a narrower lint command.
* When creating commits, sign off on behalf of the author. Do not list AI agents
  as co-authors.

## Design principles

TokenSpeed values one scheduling path and one execution path. Prefill/decode
disaggregation or not, speculation or not, CUDA graph or not, overlap or not:
these are parameters of the same path, never a second path. Make the general
path cover the case instead of adding a mode-specific branch.

Performance work follows the same rule. A fused or faster kernel for one
model, platform, or shape is another solution of the operation it speeds up,
selected by that operation's dispatch, not a branch in model code that skips
the shared entry. When one launch can also do another operation's work, get
that work from the other operation's shared entry rather than rebuilding it.
Do not copy the shared entry's decisions into a fast path (which kernel it
selects, how it projects or quantizes a tensor, another kernel's launch
arguments): a copy misses every later change to the entry, and nothing fails
when it falls behind.

Rare recovery paths, the code that runs only when the ordinary path fails or
meets a corner case, matter as much as the ordinary path, but keep them
isolated from it. The ordinary path should read as if they did not exist: it
hands over at the point where it fails, through one entry, instead of
threading flags, parameters or mode checks for the rare case through its
functions. Put recovery logic in its own functions or files, and give an API
a separate entry for the recovery behavior rather than a boolean on the
ordinary one. Every switch a rare case adds to the main logic costs each
reader of it. Where one cannot be avoided, keep it to a single named
predicate whose comment points to the recovery code.

When attention needs new per-request state, first ask whether the LCM cache
subsystem and the C++ scheduler can own it — as a cache group with its own
block granularity, allocated, prefix-matched, transferred, and freed with the
request's other blocks — before adding state maintenance inside a particular
model or attention backend. Backend-private state is the exception, not the
default; when it exists and is keyed by the request slot, it must implement
`SlotStateExporter` (`python/tokenspeed/runtime/execution/slot_state.py`) so a
retraction snapshot carries it with the pages. `test/runtime/test_slot_state.py`
guards this for the owner classes it constructs (`RuntimeStates`, the
drafters, the Inkling and DSA backends, the sampling backends, and the owners a
`ModelExecutor` built from them lists): every tensor with a slot-sized
dimension on such an owner, or on a runtime component it holds, must be
exported or declared in the exporter's `token_derived_slot_state` /
`constant_slot_state`. A new owner class is covered only once that test
constructs it; add a builder for it there in the same change.

`docs/design/` records the deliberate invariants of each subsystem — what
belongs where, and why. Read the document covering the code you are touching
before changing it, and review against it: the rules there were established on
purpose, so a deviation is a bug unless the document is updated in the same
change.

* `docs/design/event-loop.md` — the scheduler event loop: the control
  plane / data plane split and what the loop is allowed to hold, centralized
  scheduler feedback, in-flight depth, the hooks pattern.
* `docs/design/cache-concepts.md` — KV cache vocabulary and the layering
  between prefix matching, allocation, and page geometry.
* `docs/design/scheduler.md` — the C++ scheduler's admission granularity,
  what triggers retraction in each engine role, and the recovery protocol.
* `docs/design/prefill-delay.md` — the fused prefill gate: attention-DP
  agreement, ALL/ANY windows, live admission watermarks, and resident progress.
* `docs/design/adaptive-verify.md` — adaptive target query geometry, policy
  feedback, and accepted-prefix semantics.
* `docs/design/unified_path.md` — the unified decode path: one
  refresh-in-place metadata contract for eager and CUDA-graph decode, the
  padding contract, buffer sizing, and what stays graph-only.
* `docs/design/full-vocabulary-output.md` — opt-in binary head/tail rows,
  accepted-token alignment, decode graph slices, and P/D first-token ownership.
* `docs/design/attention-prologue.md` — the one entry between projections
  and core attention: QK norm, RoPE, quantization, and the KV write, the
  numerics contract every solution meets, and who writes the cache.
* `docs/design/tracing.md` — OTLP trace export: the retrospective span
  built at a request's release, its GenAI attributes and session
  grouping, the never-blocking export thread, and what stays out.
* `docs/design/tree-speculation.md` — draft-tree speculation: the tree as a
  parameter of the chain path (compaction), position vs slot, one tree
  attention path (trtllm-gen prefix plus window cascade), and position-keyed
  sampled verify.
* `docs/design/monokernel.md` — decode monokernels: one persistent launch
  per decoder layer, stages handing off through tagged mailboxes, every
  layer of a forward launching or none, the per-step state, shared cache
  layouts, and the deadlock rule.
* `docs/design/row-junction.md` — prefill row junctions: the row-owned
  all-reduce and AttnRes mix, windows taken as their GEMM lands, the rounds
  that make stale signals harmless, and why a waiting launch cannot deadlock.

## Public pull requests

* Keep PR titles, descriptions, commit messages, diffs, comments, logs, and
  artifacts limited to public information. Never include private repository
  names or links, private dates, or any other private or internal information.
* When opening a pull request, if you have write access to this repository,
  push the head branch to this repository rather than to a fork. Only
  same-repository branches receive repository secrets such as `HF_TOKEN`
  (higher Hugging Face rate limits), get the automated Claude code review, and
  run CI jobs that skip fork pull requests.
* Open pull requests as drafts (`gh pr create --draft`) unless the change is
  ready to merge: complete, self-reviewed, and passing the relevant tests you
  can run locally. Per-commit GPU tests skip drafts, but every push to a ready
  pull request starts them again.
* Mark a draft ready (`gh pr ready`) only when no more changes are planned. If
  it then needs more than a small fix, convert it back to a draft
  (`gh pr ready --undo`) before pushing further iterations.

## Dependency boundaries

* `tokenspeed` runtime dependencies should stay vendor-neutral.
* Runtime code should use `tokenspeed-kernel` as its only kernel package
  boundary.
* For multi-silicon support (CUDA, ROCm, and NPU), keep
  `python/tokenspeed/runtime/` hardware-agnostic and portable. Avoid `if`/`else`
  branches based on device type wherever possible. Put device-specific
  branching and implementations in `tokenspeed-kernel`,
  `tokenspeed-kernel-amd`, and `tokenspeed-kernel-npu`, behind the common
  kernel interface.
* Third-party kernel libraries belong under `tokenspeed-kernel`; avoid direct
  runtime dependencies or imports that bypass it.
* Model Hub access belongs behind `tokenspeed.runtime.model_hub`; avoid direct
  `huggingface_hub` imports elsewhere under `python/tokenspeed/`.
* Runtime code (`python/tokenspeed/`) should dispatch kernels across hardware
  platforms through the `tokenspeed-kernel` registry (`select_kernel`,
  `KernelPlan.select()`, or the family-level ops built on them) rather than
  importing a specific solution or branching on the platform at the call site.
  When a call site must bypass the registry, add a comment there explaining
  why.
* If a dependency repeatedly breaks during version upgrades or slows project
  progress, consider removing it entirely or at least making it optional.

## Hardware and model support scope

* NVIDIA GPU support is currently limited to `sm90`, `sm100`, `sm103`, and
  `sm107`.
* AMD GPU support is currently limited to `gfx950`, `gfx1250`, and portable
  kernels on `gfx1201`.
* NPU support targets only one or two specific models. There are currently no
  plans to expand NPU model coverage.

## tokenspeed-scheduler

Inside the root `tokenspeed-scheduler/` directory:

* Prefer RAII to manual bookkeeping in the C++ scheduler. Tie each resource
  or registration that a request or an in-flight operation holds (cache
  blocks, pool slots, transfer or storage tickets, side-table entries keyed
  by an id) to an owning handle whose destructor releases it, and keep that
  handle in the object whose lifetime it shares, usually an FSM state or the
  request itself. Avoid paired acquire/release calls, hand-kept counters and
  erase-on-teardown code spread across call sites. `CacheBlockRef`,
  `ReqPoolIndex` and `StorageLease` are the models to follow.
* Check integer overflow in the C++ scheduler. Token counts, positions,
  page/block/slot indices and LCM block ids are 32-bit and grow with request
  length and pool size (million-token requests, 10^8-page Host pools).
  Compiler warnings (`-Wsign-compare` under `-Wall -Wextra -Werror`) and the
  `tokenspeed-*` clang-tidy checks (`tokenspeed-scheduler/tests/cpp/README.md`)
  cover the mechanical cases; reviews still need to catch what they do not.
  Widen a factor to `std::int64_t` whenever a 32-bit product can exceed
  `INT32_MAX`, even when the expression stays in `std::int32_t`. Write bound
  checks so they cannot overflow themselves. Validate range before explicit
  narrowing casts (or use `CheckedInt32` for `std::int64_t`-representable
  values; range-check arbitrary `std::uint64_t`/`std::size_t` inputs
  explicitly), including values handed to Python or Rust — do not bypass
  `tokenspeed-implicit-narrowing` with an unchecked `static_cast`. Validate config and request limits with headroom
  for later rounding and offsets. Watch unsigned subtraction underflow and
  `std::abs` or negation of `INT32_MIN`. When a value can reach 2^31 in a
  supported configuration, add a test at that bound.

## tokenspeed-scheduler releases

Prefer separate PRs for scheduler code changes and version bumps. A scheduler
code change does not require a version bump or an immediate release. Multiple
code changes may accumulate until a release is needed.

Follow this sequence:

1. Make and merge code changes under `tokenspeed-scheduler/`.
2. When ready to release, update `[project].version` in
   `tokenspeed-scheduler/pyproject.toml` and merge the version bump into `main`.
3. Trigger the
   [release-tokenspeed-scheduler workflow](https://github.com/lightseekorg/tokenspeed/actions/workflows/release-tokenspeed-scheduler.yml)
   from `main`. Wait for the GitHub release and PyPI publication to succeed.
4. Once the new version is available on PyPI, update the main TokenSpeed
   project's `tokenspeed-scheduler` dependency requirement in
   `python/pyproject.toml` through a follow-up PR targeting `main`.

## tokenspeed-engine

Inside the root `tokenspeed-engine/` directory:

* Prefer RAII to manual bookkeeping in Rust code too. Tie each resource,
  registration or in-flight count that a request, a queued job or a thread
  holds to a guard whose `Drop` releases it, and move that guard with the
  work it covers, such as inside the job a channel carries, so a panic, an
  early return or a dropped channel releases it as well. Avoid paired
  increment/decrement or insert/remove calls and cleanup code spread across
  call sites. A `Drop` that may run while a thread unwinds must not panic,
  since a second panic aborts the process: take the locks it needs even if
  poisoned. `ExitNotice` (`ts-host`) and `RequestStream` (`ts-client`) are
  the models to follow.

## tokenspeed-kernel

Inside the root `tokenspeed-kernel/` directory:

* All direct tokenspeed-triton imports should happen in `_triton.py` and then
  be re-imported elsewhere.
* Avoid using `triton` directly; use `tokenspeed_triton` instead.
* Avoid using `torch.compile`; prefer writing the fused kernel directly in
  Triton.
* Place all direct third-party code in `thirdparty/` and import it into
  `ops/`, then register it through `register_kernel`.
* Prefer CuteDSL for NVIDIA GPU kernels and Triton Gluon for AMD GPU kernels.
  Use Triton for portable solutions across vendors. Vendor libraries should
  stay optional. Other solutions may be used as temporary transitions, but
  new work should consolidate toward these backend choices.
* Files under `ops/` should follow the `<family>/<solution>` structure, such as
  `gemm/trtllm.py`. Attention adds its variant before the solution, for example
  `attention/mha/triton.py`; multi-file implementations keep helpers under a
  private directory such as `attention/mha/_triton/`.
* For op traits, use existing ones if any exist. If you need to create new ones,
  name them consistently with existing ones.
* The top-level `README.md` should only contain high-level kernel system designs
  geared for human understanding. For per-op details, use `README.md` files
  under the corresponding `ops/` directory.
* Prefer to `@register_kernel` with the name of the Python `def` function it
  is attached to, prefixed with its solution (such as `triton_mha_prefill`).
* When defining new public APIs, explain arguments and returns in the docstring.
* Keep vendor-only code in files or private directories named after its
  vendor-specific solution (`cute_dsl`, `gluon`, ...). CI skips the other
  vendor's GPU jobs based on these names. Code that serves both vendors belongs
  in a shared solution (`triton`).
* Place vendor-specific tests under a `test/<vendor>/` subdirectory.
  Tests for common infrastructure and tests covering multiple vendors reside
  directly under `test/`.
* Use tight atol/rtol in correctness comparison tests.
* Compile-time kernel parameters (`tl.constexpr`, `gl.constexpr`,
  `cutlass.Constexpr`) are part of the JIT cache key: a new value triggers a
  recompilation on the forward thread and stalls serving for 100+ ms. Use it
  for fixed static values once the server starts (such as model dimensions,
  feature flags) or scalar knob specialization that matters greatly for kernel
  performance (such as block size, alignment). Values that vary per batch or
  request (such as token, request, row counts, sequence lengths, block-table
  widths), and values derived from them (such as the strides that follow those
  widths, split counts computed from the batch size), must be runtime
  arguments, or be bucketed first (such as `next_power_of_2`) when the kernel
  needs a compile-time bound. The same holds for template arguments of other
  JITs such as DeepGEMM, for static CuTe DSL tensor dimensions, and for the
  key under which a caller caches a `cute.compile` result, which must hold
  only what the kernel specializes on. Call CuTe DSL kernels through their
  compiled functions; a direct `@cute.jit` call traces on every call. Reviews
  should check every new or changed kernel signature and launch site for this.
  Kernels should have tests to guard against excessive scalar parameter
  specialization with `assert_no_triton_compile` or `assert_no_cute_compile`
  from `test/utils.py`. Triton tensor parameters need no such test. At runtime,
  `tokenspeed_kernel.compile_monitor` logs every Triton and CuTe DSL
  compilation after startup and names a parameter that keeps taking new
  values, a call site that keeps recompiling known specializations, and a
  direct `@cute.jit` call. CI serves with
  `TOKENSPEED_JIT_COMPILE_CHECK=error`, so any of these fails the model tests.
* Integer offsets into global memory must not overflow int32. Compute in
  int64 every offset whose bound grows with a runtime count: a token,
  request, page, slot, or expert index times a stride, or a product of sizes
  such as `num_tokens * vocab_size`. Cast a factor before multiplying
  (`pid.to(tl.int64) * stride`, `Int64(page) * stride`); casting the product
  is too late. Byte and bit counts reach 2^31 sooner than element counts.
  Do not rely on argument types: Triton passes an integer argument as i32
  while its value fits, so the product of two fitting values still wraps;
  `tl.program_id`, `tl.arange`, CuTe DSL `Int32` values, and layout sizes
  such as `cute.cosize` are 32-bit as well. Offsets bounded by model
  dimensions, such as those inside a tile or row, stay int32: advance the
  base pointer once per program in int64, then add int32 tile offsets. This
  keeps 64-bit integer math out of inner loops and matches AMD buffer loads,
  which take 32-bit offsets from a 64-bit base. A kernel that keeps a
  runtime-scaled offset in int32 for speed must assert the bound on the host
  where the tensor is sized, with a comment saying why. Kernels indexed by
  runtime counts should have a test whose largest offset exceeds 2^31 in the
  unit the kernel computes, touching only the far end (such as the last
  pages of a large pool) to stay cheap. Reviews should check every new or
  changed offset computation for this. To debug an illegal memory access in
  a Triton or Gluon kernel, rerun it with `TRITON_DEBUG=1`, which asserts on
  int32 overflow in `+`, `-`, and `*`. This rule applies to every kernel
  package in the repository, including `tokenspeed-mla/`.

## tokenspeed-kernel-amd

Inside the root `tokenspeed-kernel-amd/` directory:

* There should be no dependency on `tokenspeed-kernel`.
* Add JIT `launch_metadata` for Proton use alongside the Triton/Gluon kernels.
* AMD Gluon kernel tests should live in `tokenspeed-kernel/test/amd/` to reuse
  common platform utilities and reference computations.
* The compile-time parameter rule and the int32 offset overflow rule in the
  `tokenspeed-kernel` section apply to these kernels too.
* Put per-kernel contract and algorithm details in
  `python/tokenspeed_kernel_amd/ops/README.md`.
* For Triton/Gluon kernels, one name should thread the whole stack: the
  `register_kernel(name=...)` value, the registered Python `def` it decorates,
  and the `@gluon.jit` (or `@triton.jit`) kernel that does the op's work all
  share it. The AMD Python launcher should be named `launch_<name>`.
  Extra kernels launched only by that op insert a role before the arch suffix
  (`gluon_mha_decode_reduce_gfx950`). Kernels shared by several registered ops
  keep descriptive names. A `repr=` on the jit decorator replaces the compiled
  symbol, so its base string must be the kernel's `def` name as well.
