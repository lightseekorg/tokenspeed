# Gluon Petit MegaMoE

This directory contains the vendored runtime closure of the Gluon MegaMoE
implementation derived from
[causalflow-ai/petit-kernel](https://github.com/causalflow-ai/petit-kernel),
whose package metadata identifies version 0.0.5. The upstream BSD 3-Clause
license is reproduced in `LICENSE.txt`.

TokenSpeed's package boundary adds the vendor root to Python's module search
path so the upstream `lib` and `petit_kernel` imports resolve unchanged. The
vendored runtime retains only the supported MegaMoE execution path.
The vendored sources import Triton through `tokenspeed_kernel._triton`, so they
use `tokenspeed-triton` and no separate Triton package is installed.

The retained runtime supports the registered GFX950 MegaMoE configurations,
including GPT-OSS 120B (EP8, 128 experts, top-4, 2880x3072, biased OpenAI
SwiGLU), DeepSeek V4 (EP8, 384 experts, top-6, 7168x3072, bias-free SiLU), and
Muse Spark (EP8, 256 experts, top-8, 4096x4096, bias-free SiLU).
The HIP VMM binding is compiled on first use through
`torch.utils.cpp_extension`, so a ROCm development environment is required.

The TokenSpeed adapter lives in `tokenspeed_kernel.ops.moe.gluon` and
registers this runtime as the `gluon` solution with `gluon_petit_*` function
and kernel registration names. The serving options are `--moe-backend gluon_petit`
and `--all2all-backend gluon_petit`; the runtime maps the MoE backend to `gluon`
when selecting a kernel plan.

## Runtime contract

Select the backend with both `--moe-backend gluon_petit` and
`--all2all-backend gluon_petit`. It requires one GFX950 node, EP8/TP1 (EP4/TP1
is also accepted for the DeepSeek V4.1 Flash and DSpark geometries), BF16 model
activations, serialized MXFP4 expert weights, and trivial expert placement. Its
workspace is sized for the most tokens one rank sends per call (the
`persistent_max_num_tokens_per_gpu` plan field), up to the largest capacity the
workspace layout allows for the profile and EP size. The registered profiles
are GPT-OSS 120B, Kimi K3, Muse Spark, the DeepSeek V4 expert geometry with
unclamped SiLU, and DeepSeek V4.1 Flash (with its DSpark draft) with SiLU
clamped at 10. Muse Spark and DeepSeek V4 checkpoints that declare a SiLU
activation clamp are rejected, because Petit registers only unclamped SiLU for
those geometries. Explicit FP8 activation requests are also rejected; this
backend quantizes activations to MXFP4.

EP4 reuses the EP8 tiles. Measured on MI350X for DeepSeek V4.1 Flash with DSpark
at about 50K tokens of context, EP4 decodes faster than TP4 at batch 32 and
above and slower at batch 16 and below (0.62-0.85x). With prompts of 32K tokens
or more it prefills slightly faster than TP4 once every GPU has a prompt, and at
0.3x with a single prompt.

## Stage 1 dispatch progress

CTA 0 publishes the dispatch plan and opens the local epoch gate. Before
opening the gate it resets both sets of work heads in the rank's private
area. The first set schedules compute tiles. The first counter of the second
set assigns payload copies to resident CTAs, including CTA 0. After the gate
opens, the counter only increases. A CTA that sees an exhausted queue skips
the atomic add. Otherwise it checks the slot returned by the atomic add
because another CTA may have taken the last slot in the meantime.

Each producer slot serves one destination. A CTA can process several slots
before it starts compute, so a tile waiting on a payload no longer depends on
a specific producer CTA getting scheduled.

The planner and peer ranks still need to make progress. Keep launches that
share a workspace ordered. Combine still requires its grid to be resident
for synchronization.

## Workspace addressing

The symmetric heap holds every rank's control record, every rank's receive slot
(mapped in each process at the same offsets) and this rank's private area. No
buffer resource spans it, so it has no 4 GiB limit. A rank slot's base is a
64-bit address computed in scalar registers
(`MegaMoEWorkspace.RankSlotResource`), and the receive areas that grow past
4 GiB first take a buffer resource per row: the dispatch builds one for each L1
token row it writes, stage one for each tile of rows it reads, stage two for
each route-output row it writes, and the combine for each token's route rows.
Lanes keep 32-bit offsets inside the row. The receive counters, arrival masks,
token metadata and route weights take one resource per destination slot, the
control records one at the heap base, and the private area one at its base.
Every resource's destination is wave-uniform: the dispatch copies one row per
wave (or per CTA), each producer slot serves one destination, and the stage-two
write-back reads each row's source rank with `readfirstlane`. Only the
dispatch's receive-count publication, whose lanes hold experts of up to several
destination ranks, is split: it stores once per destination rank among a wave's
64 experts.

Each area addressed through one resource must stay below 2^32 bytes, and the
solution id carries the capacity as an 11-bit count of 32-row blocks (at most
65,504 tokens per rank). `MegaMoEWorkspaceTooLarge` names the area that binds,
and `gluon_petit_capacity` reports the largest capacity: 65,504 tokens per rank
for DeepSeek V4.1 Flash at EP4, its DSpark draft at EP4 and EP8, and GPT-OSS
120B; at EP8 the private (local) area binds for DeepSeek V4.1 Flash (61,664),
DeepSeek V4 (51,232), Muse Spark (30,112) and Kimi K3 (19,968). The rank's
own slot and private area are backed by device memory: for DeepSeek V4.1 Flash
at 32,768 tokens per rank, 5.4 GB per GPU at EP4 and 8.6 GB at EP8. Each
expert's receive count is a 32-bit word beside its first pool block, bounded
by the receive pool the capacity sizes: every token of every rank may route to
one expert.

## Route outputs

Dispatch groups rows by source rank within each expert. To spread return
writes across peers, stage two interleaves row blocks across column tiles.
For column tile `t`, expert-local block `b` swaps with `b ^ t` if that block
exists. Otherwise it stays in place. The swap is its own inverse, so each
tile runs once, including the final partial block. Each result goes to its
original destination and the reduction order stays the same.

By default, the combine sums each token's routes on its source rank.
`MegaMoeConfig.run_routes` copies them instead. After the combine handshake,
`SourceRouteReducer` reads each local token's routes with system-coherent
loads. It writes them unsummed, each scaled by its expert weight, into a
`[tokens, topk, model_dim]` BF16 output. Later ordinary kernels therefore
never read peer-written workspace memory.

## Retained API

The vendored runtime exposes only MegaMoE and the registered Gluon Petit
backend. It doesn't export `Moe2StageConfig` or `fmoe_matmul_2stage_*`.

## JIT specializations

Triton's compile hooks serialize each launch specialization as JSON. Each
kernel takes the solution ID and a digest of the vendored device helpers as
named compile-time arguments. Both projection stages take the external input
flag. Only Stage 1 takes the tile flags, and only Combine takes the route
reduction flag. The launcher and Gluon compiler use the same builders to
construct the device helpers from these values. Changing the Stage 1 tile
leaves Stage 2 and Combine specializations unchanged for the same solution.

## Tensor execution

Dispatch, scheduling, both matrix stages, and combine use distributed Gluon
values with explicit masks for memory side effects. Wave-local polling does
not require other waves to participate in a reduction. Matrix tiles use
`amd.cdna4.mfma_scaled` with explicit operand and scale layouts. The per-wave
register contract and K accumulation order are preserved. The implementation
uses no separate thread compiler or scalar stage ABI.

Prefix sums, subgroup gathers, quantization maxima, and packed scale-byte
transposes use Gluon tensor operations. Their group axes fit within a wave,
so they do not introduce shared-memory communication or cross-wave barriers.
Ballot and read-first-lane remain explicit in polling and scheduling; instruction
scheduling, memory completion, and low-precision conversion retain their native
contracts.

Partial scale loads suppress inactive lanes at the instruction: an out-of-range
buffer address alone still writes zeros to LDS and can overwrite valid scales.
The barrier utilities document publication scope and payload acquire semantics.

Buffer resource methods call the LLVM adapter directly. The four-word load
helper is shared with callers that need a tuple of register values rather than
the array layout returned by `BufferResource.Load`. Buffer loads retain their
instruction-level predication for LDS writes. Tensor refactors may change
assembly; validate numerical behavior and use repeated full-path benchmark
comparisons to guard performance.

## Validation

Run the GFX950 helper tests and the EP8 sparse-weight numerical reference:

```bash
python -m pytest tokenspeed-kernel/test/amd/ops/moe/test_gluon_petit_scheduler.py \
  tokenspeed-kernel/test/amd/ops/moe/test_gluon_petit_tensor.py \
  tokenspeed-kernel/test/amd/ops/moe/test_gluon_petit_mfma.py
torchrun --standalone --nproc-per-node=8 -m pytest --import-mode=importlib \
  tokenspeed-kernel/test/amd/gfx950/ops/moe/test_gluon_petit_distributed.py
```

The MFMA test compares all supported tile shapes and wave counts bit for bit
against the original native instruction sequence.
The distributed test covers balanced and uneven input counts, empty ranks,
partial scale tiles, capacity, skewed destinations, refreshed CUDA graphs, and
a 32,768-token prefill step on every rank with one expert receiving all of them.
Set `PETIT_OUTPUT_DIR` to save outputs for exact cross-version comparisons.
`check_gluon_petit_ep8.py` in the same directory additionally compares dense
nonzero weights and records compiled kernel resources; its `--action write`
and `--action check` runs must use the same arguments and reference directory.
Select each checkout through `PYTHONPATH=<checkout>/tokenspeed-kernel/python`.
For cross-checkout pytest comparisons, also set
`PETIT_EXPECTED_RUNTIME_ROOT=<checkout>` and use
`--confcutdir=tokenspeed-kernel/test/amd/ops/moe` to prevent the repository's
parent `conftest.py` from overriding that import path. Include the test directory
in `PYTHONPATH` for its shared utilities.

Use the full-path benchmark for both `gpt_oss_120b` and `dsv4`:

```bash
torchrun --standalone --nproc-per-node=8 \
  benchmarks/amd/gfx950/ops/bench_gluon_petit_megamoe.py \
  --profile gpt_oss_120b --tokens 8 16 32 64 128 256 512 1024 \
  --mode graph --warmup 20 --repeat 100 --graph-iters 16 --seed 42
```

Compare repeated paired runs with the same environment and report `total_ms`.
When evaluating the tensor conversion, keep the original baseline results and
also compare against a baseline with only the partial scale-load predicate fix;
that separates the correctness repair from execution-path differences.
