# Agent guidelines

If `AGENTS.local.md` exists alongside this file, read and respect it; it holds
developer-specific overrides.

`pre-commit run --all-files` (also run in CI) enforces formatting, import
boundaries between packages, absolute imports, f-strings, and license headers.
CI also enforces DCO sign-off, commit attribution, and the PR source policy.
This file holds only what those checks cannot catch.

## Workflow

* Activate the local Python venv if one exists, and install pip packages only
  into it.
* Run `pre-commit run --all-files` before committing and sign off commits
  (`git commit -s`).
* For kernel or forward-path iteration, serve with `--allow-reload-forward` and
  run `ts reload-forward` after each edit; validate the final change on a
  freshly started server.
* Keep PR text, commits, comments, and logs limited to public information.
* Before changing a subsystem, read its document under `docs/design/`. Those
  invariants are deliberate: a deviation is a bug unless the document changes
  in the same PR.

## Code changes

* Add tests that fail only when the code under test is wrong: test behavior
  through real classes, not structure (symbol existence, signatures, source
  text) or mock choreography. Mock only what the environment lacks: GPUs,
  process groups, network, model weights.
* Update docs for changed behavior in one place; keep design docs high level.
  Comment code that is tricky for humans, in common terms.
* Make data flow explicit: return computed results instead of populating
  object state from functions with no return value, pass per-operation state
  explicitly, and keep mutations behind clearly named operations. Apply
  `const` to read-only methods and views; don't use `mutable` to hide side
  effects.
* Keep a value's name across functions and layers; rename it when its meaning
  or unit changes, and keep counts, indices, exclusive bounds, and
  token/block/page units distinct.
* Parameters that select an execution path, backend, or correctness-critical
  behavior have no defaults. Default a genuinely optional input only when
  omission has a clear meaning. Wrappers preserve explicit arguments and reject
  unsupported ones.
* Fail explicitly instead of adding defensive fallback, unless a concrete,
  documented need justifies recovery.
* Declare instance fields in `__init__` or as dataclass fields (`x: int | None
  = None` for optional state) and access them directly, not through
  `hasattr`/`getattr`/`setattr`.

## Design principles

* One scheduling path and one execution path: disaggregation, speculation, CUDA
  graphs, and overlap are parameters of that path, never a second one.
* Isolate rare recovery paths from the ordinary path. The ordinary path hands
  over through one entry where it fails; put recovery in its own functions with
  its own API entry, not flags threaded through the ordinary code. If a switch
  is unavoidable, make it one named predicate whose comment points to the
  recovery code.
* New per-request attention state belongs to the LCM cache and the C++
  scheduler as a cache group where possible, not to a model or backend.
  Backend-private state keyed by the request slot implements
  `SlotStateExporter`; give a new owner class a builder in
  `test/runtime/test_slot_state.py`, which checks its slot-sized tensors.
* Preserve zero occupancy after memory release (`docs/design/event-loop.md`).
  Persistent runtime tensors, including lazily allocated or growing ones, use
  the memory saver's CPU-backed named regions; even a small tensor must not pin
  an ordinary allocator segment. Changes that add or move allocations extend
  the GPU release/resume tests through the affected path.
* Keep `python/tokenspeed/runtime/` hardware-agnostic: dispatch kernels through
  the `tokenspeed-kernel` registry (`select_kernel`, `KernelPlan.select()`, or
  family ops) instead of branching on the device; comment any call site that
  must bypass it. Keep runtime dependencies vendor-neutral, and remove or make
  optional a dependency that repeatedly breaks on upgrades.
* Supported targets: NVIDIA `sm90`, `sm100`, `sm103`, `sm107`; AMD `gfx950`,
  `gfx1250`, and portable kernels on `gfx1201`; NPU for one or two specific
  models only.

## tokenspeed-scheduler and tokenspeed-engine

* Prefer RAII to manual bookkeeping. Tie each resource a request or in-flight
  operation holds (cache blocks, pool slots, tickets, side-table entries) to an
  owning handle stored with the object whose lifetime it shares. Models:
  `CacheBlockRef`, `ReqPoolIndex`, `StorageLease` (C++); `ExitNotice`,
  `RequestStream` (Rust). A Rust `Drop` that may run during unwinding must not
  panic: take locks even if poisoned.
* Scheduler token counts, positions, and page/block/slot indices are 32-bit and
  grow with request length and pool size. Widen a factor to `std::int64_t`
  before multiplying (casting the product is too late), write rounded-up
  divisions as `n / d + (n % d != 0)`, check the range before narrowing to
  `std::int32_t`, and validate config limits with room for later rounding. When
  a value can reach 2^31 in a supported configuration, test at that bound.

## tokenspeed-kernel and other kernel packages

* Kernels must generalize beyond example configurations: restrictions on
  shape, layout, topology, or SM must reflect correctness or measured
  performance. Derive launch parameters from inputs and hardware, and verify
  the intended kernel is selected rather than a fallback.
* Compile-time parameters (`tl.constexpr`, `gl.constexpr`,
  `cutlass.Constexpr`, JIT template arguments, static CuTe DSL dimensions,
  `cute.compile` cache keys) are JIT cache keys; a new value recompiles on the
  forward thread. Use them for values fixed once the server starts and for
  performance-critical knobs. Per-batch values (token, request, or row counts,
  sequence lengths, table widths, and strides or splits derived from them)
  are runtime arguments, or bucketed first. Call CuTe DSL kernels through
  their compiled functions. Guard with `assert_no_triton_compile` or
  `assert_no_cute_compile` from `test/utils.py`; CI serves with
  `TOKENSPEED_JIT_COMPILE_CHECK=error`.
* Global-memory offsets that grow with a runtime count (token, request, page,
  slot, or expert index times a stride) are computed in int64: cast a factor
  before multiplying. Triton integer arguments, `tl.program_id`, `tl.arange`,
  CuTe `Int32`, and `cute.cosize` are 32-bit. Advance the base pointer once
  per program in int64 and keep tile offsets int32. A kernel that keeps such an
  offset in int32 asserts the bound on the host with a comment. Test past 2^31
  in the kernel's unit by touching only the far end of a large buffer.
  `TRITON_DEBUG=1` asserts on int32 overflow.
* Put third-party code in `thirdparty/` and register it through
  `register_kernel` from `ops/`. Prefer CuteDSL for NVIDIA, Gluon for AMD, and
  Triton for portable kernels; vendor libraries stay optional.
* Lay out `ops/` as `<family>/<solution>` (`gemm/trtllm.py`; attention adds a
  variant, `attention/mha/triton.py`; helpers in private directories such as
  `attention/mha/_triton/`). Reuse existing op traits and naming. Register a
  kernel under its `def` name prefixed with its solution
  (`triton_mha_prefill`). Document arguments and returns of public APIs.
* Name vendor-only files and directories after their solution (`cute_dsl`,
  `gluon`); CI skips the other vendor's jobs by these names. Put
  vendor-specific tests under `test/<vendor>/`, including AMD Gluon kernel
  tests (`tokenspeed-kernel/test/amd/`). Compare results with tight tolerances.
* Keep the top-level kernel `README.md` to high-level design; per-op details
  go in the op's `README.md` (AMD: `tokenspeed_kernel_amd/ops/README.md`).
* AMD Triton/Gluon kernels add JIT `launch_metadata` for Proton. One name
  threads the stack: `register_kernel(name=...)`, the registered `def`, and the
  jit kernel; the launcher is `launch_<name>`, extra kernels insert a role
  before the arch suffix (`gluon_mha_decode_reduce_gfx950`), and a jit `repr=`
  starts with the kernel's `def` name.
