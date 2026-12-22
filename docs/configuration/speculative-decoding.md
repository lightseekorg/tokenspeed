# Speculative decoding

Use this reference to configure draft models, draft trees, rejection sampling, and benchmark-only synthetic acceptance. The following table summarizes the command-line parameters and their requirements. For the experimental support scope, see [Block verification (experimental)](#block-verification-experimental).

| Parameter | Purpose |
| --- | --- |
| `--speculative-config` | JSON speculative decoding configuration. |
| `--speculative-algorithm` | Speculative algorithm, such as `EAGLE3`, `EAGLE4`, `MTP`, `DFLASH`, `DSPARK`, or `DUMMY`. `DUMMY` generates deterministic candidates without a draft checkpoint; it tests target multi-token verification, not draft-model quality. Set `--speculative-num-draft-tokens` above 1 and do not pass a draft model path. |
| `--enable-adaptive-verify` | Off by default. [Adaptive verification](../design/adaptive-verify.md) uses completed feedback and measured graph costs to choose how many target rows to verify. Requires chain decoding with graphs and no DP sampling. `DFLASH` supports Triton or FlashInfer (no bitwise mode with FlashInfer), with packed MHA limited to Hopper on CUDA. [Ascend DFlash](../design/npu-adaptive-verify.md) requires ACLGraph, `ascend_full` with dense proposals, and a packed-capable target model and attention backend. On Ascend, `--enable-output-logprobs` disables adaptive verification and falls back to full-width verification. DeepSeek-V4.1 `DSPARK` supports greedy, FlashInfer or Sonic on CUDA with `--disable-prefill-graph`. |
| `--speculative-draft-model-path` | Draft model path or repo ID. |
| `--speculative-draft-model-revision` | Branch, tag, or commit of a draft in its own repo. Defaults to the repo's default branch. A draft inside the target checkpoint uses `--revision`. |
| `--speculative-draft-model-quantization` | Draft model quantization. Defaults to `unquant`. |
| `--speculative-draft-lm-head-quantization {none,fp8_weight_only}` | Qwen3.8, Qwen4 MoE and GLM-5.3-Flash MTP: `fp8_weight_only` makes a copy of the target's 16-bit LM head with E4M3 rows and one FP32 scale per vocabulary row at startup (allocated with the draft's weights, counted before the KV-cache budget; releasing `weights` releases it), and the draft steps project through it (`gemm.mv_fp8_weight`, half the bytes of the BF16 head); the target's verify keeps the BF16 head, so target outputs are unchanged. A draft numerics change: it can change acceptance, refused under `--numerics rl-bitwise` and `--model-update-config`. `none` (default) shares the target's head. |
| `--speculative-draft-moe-quantization {none,mxfp4}` | Qwen3.8 and Qwen4 MoE MTP: `mxfp4` quantizes the draft layer's BF16 routed experts to MXFP4 while they load, with the target's AMD Quark scheme (E8M0 scales from the group amax rounded to E2M1's mantissa, round-half-even codes; a serialized Quark expert re-quantizes to the same bits), so the draft runs the target's MXFP4 MoE kernels; the draft's other modules stay BF16. A draft numerics change, refused under `--numerics rl-bitwise`, `--model-update-config`, and `--decode-monokernel`. `none` (default) keeps them BF16. |
| `--speculative-num-steps` | Number of draft model steps. Defaults to `3`. |
| `--speculative-num-draft-tokens` | Number of draft tokens. Defaults to `--speculative-num-steps + 1`; required for draft trees. |
| `--synthetic-acceptance-length` | Benchmark-only mean emitted tokens per speculative verification, including the guaranteed target token. Unset disables it. |
| `--speculative-eagle-topk` | Children each draft node expands to per step. Defaults to `1` (a chain); above 1 the draft is a tree. |
| `--numerics` | With `DFLASH`, `rl-bitwise` automatically selects [batch-invariant draft attention and KV projection](../design/numerics.md#draft-forward-batch-invariance). The default `auto` keeps adaptive attention. Both modes use recorded proposals. |
| `--speculative-rejection-sample-method` | Verify rule, named as vLLM's `rejection_sample_method`: `standard` (default, token-wise), `block` (block verification; see [Block verification](#block-verification-experimental)), or `synthetic` (set by `--synthetic-acceptance-length`). |
| `--eagle3-layers-to-capture` | Target layers whose hidden states feed an `EAGLE3` or `EAGLE4` draft. A target whose forward returns no layer taps (for example Qwen3 or DeepSeek V4.1) refuses these drafts and `DFLASH` at startup. |
| `--speculative-exec-mode` | `EAGLE4` drafting (see [EAGLE-4](#eagle-4)): `-1` (default) static trees, `0` EAGLE-Harness dynamic chains and trees, `1` the same for evaluation runs, `2` measures the EAGLE-Harness cost data. |
| `--speculative-data-path` | EAGLE-Harness run directory: the cost data exec modes 0 and 1 read, which exec mode 2 writes. |
| `--speculative-compute-intensity` | EAGLE-Harness policy tier: `high_intensity` (default) or `low_intensity` for trees, `chain_intensity` for chains (`--speculative-eagle-topk 1`). |
| `--speculative-chain-width-table` | EAGLE-Harness chains in exec modes 0 and 1: `MIN_BS:WIDTH,...` fixes the verify width of rounds with at least `MIN_BS` live requests. `off` (default) lets the confidence rule decide every round. |
| `--disable-replay-ssm` | Stage every verify position's recurrent state instead of replaying the accepted tokens. ReplaySSM is on by default for supported Qwen GDN and Nemotron-H Mamba2 targets; `--enable-replay-ssm` is accepted as a deprecated no-op. |

Prefer `--speculative-config` for recipe-style launches because it keeps method,
draft model, and token count together.

## Draft graph overlap

Overlap requires the `greedy` backend, an MTP chain of at least two draft steps,
NVIDIA decode graphs, DP1/PP1 and a draft model that declares support
(currently the Qwen4-Exp MTP head). A zero-temperature request on a sampling
backend still uses that backend's proposal sampler. When overlap is enabled,
the decode graph releases the execution stream
after its first draft step, so the verified-state commit, output copies and the
next round's metadata refresh run beside the rest of the draft chain. Rank 0
logs whether it is on. `TOKENSPEED_DRAFT_GRAPH_OVERLAP=0` turns it off; `=1`
requires it and fails at startup when the configuration does not support it.
For more information, see [Whole-graph draft overlap](../design/unified_path.md#whole-graph-draft-overlap).

## Synthetic acceptance length

The `greedy` and `sonic` backends support synthetic acceptance. FlashInfer
supports it for the chains listed under [block verification](#block-verification-experimental).
Speculative decoding must be enabled, and `--enable-output-logprobs` and draft trees are
rejected at startup, as are the other sampling backends. Prefill-only workers
skip synthetic verification. A sampled first window still needs its proposal rows.
On the greedy backend, token selection is always argmax, so stochastic sampling
and penalties do not apply there; use unconstrained greedy requests
(`temperature: 0`) with it.

Use `--synthetic-acceptance-length L` to benchmark speculative execution at a
fixed mean acceptance length (AL). AL includes the guaranteed target token,
so `1 <= L <= --speculative-num-draft-tokens` (the verify width). AL `1`
rejects every draft; AL equal to the verify width accepts every draft. A
fractional AL emits either `floor(L)` or `ceil(L)` tokens per verification,
with probability `L - floor(L)` of the larger length. For example, AL `2.6`
accepts one draft token on 40% of steps and two on 60%, plus a target token.

The draft and target models and the normal verification kernel still execute.
The verification result is then overridden with synthetic acceptance before
committing tokens and updating request state, preserving verification overhead.
The override copies the forced draft prefix and selects the existing target
argmax at the cutoff, in one launch. It adds no second verification or
target-resampling pass.
**Do not use generated text for correctness or accuracy evaluation.** Request
termination can truncate the last verification's output.

Either of the following argument forms configures three draft slots (verify
width four) and AL `2.6`:

```bash
--sampling-backend greedy --speculative-algorithm MTP --speculative-num-steps 3 --synthetic-acceptance-length 2.6
--sampling-backend greedy --speculative-config '{"method":"mtp","num_speculative_tokens":3,"synthetic_acceptance_length":2.6}'
```

Conflicting values between the flag and JSON configuration are rejected.
The value must be finite and speculative decoding must be enabled.
It selects the `synthetic` rejection method. On Sonic the cutoff token
comes from the target distribution at the forced position. Greedy rows take
the argmax, filtered rows draw from the selected candidates and unfiltered
rows draw from the full vocabulary.
For block drafters with implicit widths, the upper bound is checked against
the checkpoint's resolved verify width when the sampler is initialized.

## Draft chains and trees

`EAGLE3` and `MTP` drafts are chains by default: `--speculative-num-draft-tokens`
must equal `--speculative-num-steps + 1`. With `--speculative-eagle-topk` above 1
they draft a tree instead, and `--speculative-num-draft-tokens` is its node
budget (root included). Set it explicitly: topk 1..16, steps 1..10,
`(steps - 1) * topk` lane slots within the node budget, and at most 64 nodes. Trees need the `trtllm`
attention backends (`trtllm_mla` or `tokenspeed_mla` for MLA models) and the `greedy`, `triton` or `flashinfer` sampling backend; see
[draft-tree speculation](../design/tree-speculation.md) for the full scope.

### MTP head shapes

`MTP` serves two head shapes under one flag. An Eagle-like head (one MTP
layer chained on its own hidden, such as DeepSeek NextN) runs the Eagle chain.
A multi-depth head (one distinct depth layer per draft step over the same
window, such as Inkling, or an out-of-tree draft registered for the multi-depth
drafter) runs every depth `0..--speculative-num-steps-1` each round, so the
draft checkpoint needs at least that many depths. Both shapes run under
attention data parallelism (idle ranks mirror the depth loop with empty
forwards) and with PD layerwise transfer
(`--disaggregation-layerwise-interval`), where the draft's per-depth cache
planes become ready together after the drafter runs. Multi-depth MTP uses
only locally available token and hidden-state pairs to update draft KV after
landing. The first proposals travel with their full distributions. Later
proposals can differ between fused and PD deployments.

## EAGLE-4

`EAGLE4` serves an EAGLE-4 draft, whose candidate head scores a short list of
candidate tokens per draft row instead of the whole vocabulary. Static mode (`--speculative-exec-mode -1`) supports trees. For a chain,
use EAGLE-Harness mode 0 or 1. The static chain head does not expose the
proposal logits needed to record its distribution.

The draft config selects its layer's structure: `attn_norm` merges the
embedding and hidden inputs through `eh_proj`, `use_rope: false` attends
without rotary embeddings, and `enable_moe` with `moe_architecture:
nemotron_latent_relu2` routes Nemotron-H's latent MoE (without expert
parallelism). Loading refuses a draft config key or checkpoint tensor the
model does not build.

With exec mode `0`, EAGLE-Harness sizes each round on the device from
measured cost data (or, for chains, from the width table where it applies):
how deep the draft grows and how many nodes the target verifies. Measure the cost data with the exec mode `2` driver
(`python -m tokenspeed.runtime.execution.drafter.eagle_harness.measure_run --help`),
then serve with `--speculative-data-path` set to its run directory and the
same draft shape, TP size, attention backends, KV-cache dtype
(`--kv-cache-dtype`), and state dtype. Exec mode
`1` serves evaluation clients that write their batch size to
`<data path>/config/benchmark_config.json`: it runs like exec mode `0`,
except that a tree round far smaller than that batch drafts only the root's
children and verifies narrowly. Harness rounds, chains included,
run on the draft-tree path and share its requirements, with these limits:

- Trees: `--speculative-eagle-topk` 2, 4 or 8 with `high_intensity` or
  `low_intensity`, at most 256 requests per rank on AMD CDNA GPUs (32 on
  others), and within the serving modes' row limit below. The cost data
  should cover the served batch sizes
  (`measure_run --max-bs`): a larger batch uses the largest measured one's
  costs. `measure_run` records, with each batch size's costs, whether its
  engine verified that batch at the full window.
- Chains: `--speculative-eagle-topk 1` with `chain_intensity`, at most 15
  steps and 16 draft tokens, and at most 512 requests per rank (256 when
  measuring). The
  confidence rule decides rounds of up to 256 requests (the cost data's
  range); `--speculative-chain-width-table` must cover larger rounds. To
  calibrate a table, `TOKENSPEED_EAGLE_HARNESS_ROUND_STATS=N` logs rank 0's
  round counts per batch size every `N` rounds.
- `--speculative-num-steps` 2 to 32 (64 when measuring), with
  `(steps - 1) * topk` at most 128 and `1 + topk + (steps - 1) * topk^2` at
  most 1024.
- Serving modes 0 and 1 need `--sampling-backend flashinfer` or `triton`
  (on ROCm `triton`: they refuse its default `greedy`), with at most 1024
  `--max-num-seqs * --speculative-eagle-topk` rows (128 requests at top-k 8).
  The harness samples siblings without replacement from the parent's
  conditional distribution and records the probabilities for recursive tree
  rejection sampling. Mode 2 measures execution costs; under `triton` or
  `flashinfer` its rounds sample and verify as serving's do (`measure_run`
  runs `--sampling-backend triton` by default, within the same row limit;
  `greedy` times argmax rounds). Its engine takes
  `--gpu-memory-utilization` 0.80 of the GPU by default: `triton`'s engine
  holds more than `greedy`'s, and at 0.85 a 27B target's 256-request
  attention microbenchmark (8k context) runs out of memory on MI355X; lower
  it if the microbenchmark does at a longer `--context-stop`.

### Verify width table (Verify CAP matrix)

On ROCm a tree round verifies its requests at the narrowest captured verify
width holding the round's `verify_num` nodes: 8, 16, 32, ... below the full
window (a batch's start at 4), then the full window. A batch past
`--max-cudagraph-capture-size` (80 by default; 8 on GPUs under 25 GB with
fewer than 4 ranks) runs eagerly at the same width.
A narrower verify runs faster but accepts fewer tokens, and which width wins
depends on the target, the draft, the GPU, the batch size and the context.
EAGLE-Harness caps each round's verify width with a verify width table (the
Verify CAP matrix): caps per (live batch size, mean cached length bucket),
`{"step": 1024, "caps": {"BS": [W_0, W_1, ...]}}`. A batch reads the row of
the largest `BS` not above it (no cap below the first row) and the entry of
its mean cached length `// step` (the last one for longer contexts); the
round's verify floor is no wider than that entry either. The table is
built offline; there is no online tuning.

An entry of 0 is W=0: rounds of that batch size and context draft nothing
and each request verifies its root alone (plain decode, one token per
request; on a one-row graph, or eagerly for a batch past
`--max-cudagraph-capture-size`), and the draft step of that forward writes
only the draft's K/V (`[0]`: W=0 at every context). For example,
`{"24": [8], "96": [0, 0, 0, 8]}` is width 8 from 24 requests, and W=0 from
96 below 3072 tokens of context. The host reads each round's entry, its cap
or W=0, from the batch size and the batch's mean context length, which it
estimates before the round from the KV-cache pages its requests hold (whole
pages, with the slot reserved for the next decode). Large batches of short contexts gain from it when the target's
verify, not acceptance, bounds the throughput; the root verify's attention
grows with the context, so at long contexts drafting wins again.

Build it before serving, once per (target, draft, GPU, draft shape), into the
run directory that serving reads (`--speculative-data-path RUN`):

1. Measure the cost data (the verify and draft costs per batch size, width
   and context), as above:

   ```bash
   python -m tokenspeed.runtime.execution.drafter.eagle_harness.measure_run \
       --model TARGET --draft-model DRAFT --run-dir RUN --tp-size 1 \
       --attention-backend mha --kv-cache-dtype auto \
       --compute-intensity high_intensity --topk 4 --num-steps 12 \
       --num-draft-tokens 16 --max-bs 128 --context-stop 16384 \
       --mamba-ssm-dtype float32
   ```

   `--num-draft-tokens` is the widest verify the cost data serves: measure
   16 to serve `--speculative-num-draft-tokens 16`, 32 to serve 32.
   `--max-cudagraph-capture-size` is
   the capture size you serve (default: the server's); batches past it
   measure eager rounds. On MI355X, 192 and 256 requests run
   out of memory at 16k context: measure them into the same `RUN` in a second
   run with `--start-bs 192 --max-bs 256 --context-stop 8192`, adding
   `--gpu-memory-utilization 0.75` at capture size 80 (at 256, 0.75 leaves
   too few KV-cache pages for 192 requests to run together).
   At window 32, 128 requests do too: stop the first run at `--max-bs 96` and
   measure 128 with `--start-bs 128 --max-bs 128 --gpu-memory-utilization 0.75`.

2. Calibrate the acceptance: serve on `RUN` with the acceptance curves
   logged (`TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS=1`, which needs the round
   stats on), and run a representative benchmark at the concurrencies you
   serve; one log per run. Add the other flags you serve with, such as
   `--max-num-seqs` and `--max-cudagraph-capture-size`. While it logs, the
   server runs no table, so every round verifies uncapped (it logs so at
   startup):

   ```bash
   TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS=1 TOKENSPEED_EAGLE_HARNESS_ROUND_STATS=200 \
       tokenspeed serve TARGET --speculative-algorithm EAGLE4 \
       --speculative-draft-model-path DRAFT --speculative-exec-mode 0 \
       --speculative-compute-intensity high_intensity \
       --speculative-eagle-topk 4 --speculative-num-steps 12 \
       --speculative-data-path RUN --sampling-backend triton > acc_c64.log 2>&1
   ```

   It books the host time of settled rounds only: the batch size held, with
   no prefill, from the round before to the round after, at one verify width
   (the host runs a forward ahead of the device, so a round's time also holds
   the verify before it).

   For W=0, also log W=0 rounds' time: the same runs with every round W=0
   (`TOKENSPEED_EAGLE_HARNESS_W_TABLE='{"step": 1024, "caps": {"1": [0]}}'`),
   at the same concurrencies (`acc_w0_c128.log`, ...) and capture size: a
   batch within `--max-cudagraph-capture-size` times its one-row decode
   graph, a batch past it its eager one-row decode, as serving runs them.
   Without these logs no entry is W=0.

3. Build the table into `RUN/w_table_h16.json` (`h<W>` is the verify window,
   `--speculative-num-draft-tokens`). It scores each width by the
   accepted tokens per round millisecond and prints the table: the
   acceptance curves and the settled round times come from the logs, and
   measure_run's costs only add the verify cost differences between widths
   and contexts (W=0 accepts the root alone in its logged round time; its
   context cost is the one-row root decode that measure_run times under
   `--attention-backend mha`). Each context bucket is W=0 from the smallest
   batch size from which W=0 wins it in every row whose cost data times a
   root verify, graphed or eager; no other batch size bounds it. Batch
   sizes the cost data records as verifying the full window cap nothing
   and are never W=0 (in cost data from before the record: those past 80,
   which its engine ran eagerly):

   ```bash
   python -m tokenspeed.runtime.execution.drafter.eagle_harness.offline_w \
       build --run-dir RUN --accept-log acc_*.log --capture-size 80
   ```

   The build warns where a well-measured round time exceeds a larger batch
   size's at the same width by more than 10% (`"nonmonotone_round_times"` in
   the table's meta). Other work inside its rounds can cause it, and so can
   a longer mean context in its logs (such as 8k-prefix runs at only some
   concurrencies): recalibrate those batch sizes, for example at a
   concurrency of the batch size, or check the logs, before serving the
   table.

   `--capture-size` records the `--max-cudagraph-capture-size` the logs were
   served at (`"capture_size"`): a server that captures fewer batches warns
   at startup when larger ones read its W=0 entries, which it runs eagerly.
   `--max-context` limits the table's contexts to those up to it (default:
   as far as the cost data measured). The shipped Qwen3.8-27B tables are
   such builds from chat (c1-c256) and 8k-prefix (c32, c64) curves (192 and
   256 requests measured to 8k). H16 is built with the capture size equal
   to `--max-num-seqs` (`--max-num-seqs 256 --max-cudagraph-capture-size
   256`, every batch on decode graphs): width 16 below 12 requests, 8 from
   12, and W=0 from 192 requests below 2k tokens of context (+7% with no
   context; at 128 it loses 5%). Serve it at that capture size: at a
   capture size below 192, its W=0 rounds of 192 requests or more run
   eagerly, which the build did not time, and the server warns at startup.
   H32 is built at the default capture size of 80
   (window 32 runs out of memory capturing at 256) from logs that also
   booked rounds that had not settled: W=0 from 192 requests below 7k; at
   96 and 128 it loses 7-28%. Batches that large need `--max-num-seqs`
   above its default of 80.

Serving then reads, the first that applies:

- `TOKENSPEED_EAGLE_HARNESS_W_TABLE`, when set: inline JSON or a JSON file's
  path (empty: no table);
- no table while `TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS` calibrates;
- `RUN/w_table_h<W>.json` for the server's verify window `W`, else
  `RUN/w_table.json` (a table from before per-window files);
- the table shipped for the (target, verify window, GPU) in
  `eagle_harness/verify_caps.py` (`MEASURED_W_TABLES`; Qwen3.8-27B +
  EAGLE-4 on MI355X, at window 16 and 32:

  ```json
  {"step": 1024, "caps": {"5": [16, 16, 16, 16, 16, 16, 16, 16, 8, 16, 16, 8],
   "6": [16, 16, 8], "7": [16, 16, 16, 16, 16, 16, 16, 8], "8": [16], "12": [8],
   "192": [0, 0, 8]}, "window": 16, "capture_size": 256}
  {"step": 1024, "caps": {"3": [32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 8],
   "4": [16], "5": [32], "6": [16], "12": [16, 8], "16": [16],
   "24": [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 8], "32": [8],
   "192": [0, 0, 0, 0, 0, 0, 0, 8]}, "window": 32, "capture_size": 80}
  ```

- `RUN/w_table_h<W'>.json` of another window `W'` (the nearest wider one,
  else the widest narrower one);
- none: tree rounds verify uncapped, and the server warns that the run
  directory has no table.

A table that names another window (`"window"`) than the server's runs with
its caps limited to the narrower window, and the server logs it: a server
limited to `--speculative-num-draft-tokens 16` runs a window-32 table with
its width-32 caps clamped to 16; a window-16 table on a window-32 server
verifies at most 16.

The verify window (`--speculative-num-draft-tokens`): the table caps eager
batches (past `--max-cudagraph-capture-size`) too, so a wider window costs
little at high concurrency: on MI355X at the default capture size, window 32
runs 256 requests 6% slower than window 16, and a capture size of 128 runs
128 concurrent requests at window 16 within 1% of the default. On MI355X,
window 32 runs out of memory capturing its decode graphs at capture size 256
(default `--gpu-memory-utilization`).

The server logs the table it runs (`EAGLE-Harness verify width table`).
Chains and platforms whose rounds chain on the device (CUDA) always verify
the full window, and no table caps their trees. `--enforce-eager` (or a
backend without decode graphs) runs the table as a graphed server does, W=0
included; its W=0 rounds verify eagerly, which costs more than the one-row
decode graphs the table priced them on. Attention DP and vocabulary-sharded or DP-sampled logits
verify the full window too, but an explicit
`TOKENSPEED_EAGLE_HARNESS_W_TABLE` still caps their trees. W=0 rounds also
need a target attention backend that decodes a root over the committed
prefix alone (`--attention-backend mha`); with another the server warns and
drafts every round. Wherever W=0 rounds do not run, a round at a W=0 entry
drafts, and the entry reads as the nearest lower row's entry. Sampled trees take
W=0 rounds as greedy ones do: a root alone has no draft token to accept, so
its verify samples the root's token from the target's distribution, as a
plain decode does.

## Draft-prob rejection sampling

A real chain records the distribution `q` used to draw each candidate `x`.
The standard verifier accepts when `u × q(x) < p(x)`, where `p` includes the
supported target filters, grammar and logit processors. At the first rejection
it draws from normalized `max(p − q, 0)`. After full acceptance it draws a
bonus from the final target row. The anchor has already been emitted. Accept
length includes the replacement or bonus, so accepting `m` candidates returns
`m + 1` tokens before stop conditions. A window of width one uses ordinary
target sampling.

For a dense draft head, `q = softmax(draft_logits / temperature)`. A greedy
request records a point mass. When both the target and the draft are point
masses, rejection sampling reduces to matching their deterministic picks.
The greedy backend uses this specialization after proposal validation.

For Eagle, MTP, and DeepSeek V4.1 DSpark chains on the `greedy` backend,
each request slot stores one int32 token ID per proposal step. This
identifies the entire point mass and lets the draft head keep its fused
argmax where available. When Prefill sends proposals across PD, it still
exports full FP32 one-hot rows. Decode checks that each row has unit mass
only at the transmitted candidate before publishing its window.
Greedy requests on a mixed sampling backend retain that backend's q storage.

| Backend | Verification scope |
| --- | --- |
| `flashinfer` and `flashinfer_full` | Pool-indexed FP32 chains. Full also applies penalties, bias and min-p. FlashInfer supports recursive trees. |
| `triton` and `triton_full` | Dense chain rejection sampling, including top-p-only and mixed batches. Full applies the supported logit processors. Triton also supports sparse selector chains and recursive trees. |
| `sonic` | Chain rejection against the full target softmax for unfiltered requests. Filtered draws use the top 128 candidates. Recursive tree rejection is unsupported. |
| `ascend_full` | Single-step sampling and standard chain rejection sampling for stepwise and block proposals with full-vocabulary FP32 proposal rows and matching sampled IDs for PD handoff. The target-only fused operator runs only for single-step sampling. |

On Ascend, disaggregated Decode uses a separate CPU random stream so its
first acceptance test cannot reuse Prefill's first token draw. Before its
first verification, Decode counts the token emitted by Prefill once for
frequency, presence and repetition penalties. A retraction preserves that
accounting and the random stream.
Only sampled draft writers draw proposal noise. Deterministic point proposals
leave the target stream unchanged.

Sonic captures a separate decode graph for batches containing unfiltered
stochastic requests. It computes full target probabilities for the batch
and gathers sharded logits and proposal rows when needed. Greedy and filtered
requests in the same batch keep their fused results. Batches containing only
greedy or filtered requests skip the full-vocabulary calculation. With a
vocabulary-sharded head, Sonic warms the full-vocabulary gather at startup
even when CUDA graphs are disabled.

Each chain step records its sampled target-vocabulary ID alongside the
proposal distribution. After a remote prefill or snapshot restore, the
scheduler supplies an explicit anchor. Before verification, Decode checks
that anchor, the slot's readiness, the candidate IDs and their selected
probabilities in `(0, 1]`. Each vocabulary shard checks its own columns.
A failure on any rank terminates the affected request.

Ordinary local steps use the window and distribution the drafter published
together. They skip the separate handoff check and its error reporting. In
a mixed batch, only rows with explicit anchors need that check. Context-only
prefill is an exception. Its first local draw can start without an explicit
anchor, so the executor checks those chains on every round.

### Migrating existing launches

| Old setting | Migration |
| --- | --- |
| `--enable-speculative-sampling` or `enable_speculative_sampling` | Remove it on every role. Select the algorithm, checkpoint and width as before. |
| `--enable-draft-forward-batch-invariant` or `enable_draft_forward_batch_invariant` | Remove it from CLI, YAML and Python settings. Use `--numerics rl-bitwise` on every DFLASH worker for batch-invariant drafting. |
| `draft_sample_method` in `--speculative-config` | Remove both `greedy` and `probabilistic` settings. Use request-level `temperature=0` or `top_k=1` for deterministic output. |
| `--spec-reject-draft-prob-threshold` or `spec_reject_draft_prob_threshold` | Remove it. The runtime owns the unwritten-row sentinel. |
| `rejection_sample_method` | Keep `standard` for token-wise verification. The experimental `block` rule and benchmark-only `synthetic` mode have separate requirements. |

Upgrade Prefill and Decode together and use the same numerical mode on both.
For `DFLASH`, `rl-bitwise` requires an unquantized GQA draft with sliding
windows in every layer, a compatible `mha` or `triton` drafter backend and a
batch-invariant BF16 GEMM provider. Unsupported combinations fail at startup.
If a previous `rl-bitwise` deployment used adaptive DFlash attention, recheck
fixed-seed outputs after upgrading. Other draft algorithms keep their own
numerical requirements.

For rank-local resident capacity `C`, the dense proposal pool occupies
`(C + 2) × num_draft_tokens × V × 4` bytes. `V` counts output columns stored
on the rank. Prefill exports the full vocabulary. A sharded Decode worker
can keep its own columns. FlashInfer reads the pool directly without a
second batch-ordered copy.

### DFLASH with a base draft

The base draft computes the whole block in one forward. Its rows are
conditionally independent given the committed context. A single projection
produces all draft logits, and each step uses its own noise offset. The
verifier reads the recorded dense distribution for every position.

- The persistent proposal pool has the same layout as for step drafters.
  The block projection also materializes logits for all proposal positions.
  For a 16-bit head these take `(num_draft_tokens - 1) × batch × vocab_size × 2`
  bytes during drafting.
- Base DFlash uses the target's LM head. When `--lm-head-tp-size` spans
  attention DP ranks, the ranks exchange proposal rows and return full
  vocabulary logits to the request owners. Idle ranks participate in the
  exchange whenever another rank in the group has rows.

### DeepSeek V4.1 DSpark with a sharded LM head

For small decode batches on GB200 or GB300, try `--lm-head-tp-size 4` with
attention DP and TP1 for attention and dense layers. The size sets how many
consecutive ranks share one LM head. Decode can overlap projection with
communication within a host or across hosts with NVLink fabric memory
available on every rank in the group. The default replicated head can be
faster at high concurrency because it avoids exchanging logits.

Sharding a BF16 head across DP ranks changes draft base logits from FP32
to BF16, which can affect acceptance length. Markov correction and recorded
proposal probabilities remain FP32.

### Dense proposals across PD

Match the model, draft, output vocabulary, numerical mode, sampling parameters
and backend on both roles. Dense chains include base DFlash, Eagle, multi-depth MTP and
Markov DSpark. DFlash2 expands its sparse representation at the wire boundary.
DeepSeek V4.1 DSpark sends its first block with the final prompt chunk.
Decode verifies it immediately using the transferred SWA context and
proposal distributions. Trees require topology and remain outside this protocol.

Prefill samples one target token, the anchor. Each autoregressive draft step
feeds its sampled token into the next step. The final prompt chunk sends the
anchor and candidate IDs together with the complete FP32 distribution `q`
used for each draw. With `S = speculative_num_draft_tokens - 1` proposals and
output vocabulary size `V`, the tagged probability payload is `1 + 4 × S × V`
bytes, excluding IDs. Both roles check the 64 MiB control message limit at
startup, including candidate IDs, status fields and optional scores. Reduce
`--speculative-num-draft-tokens` if the complete message would exceed it.
Decode installs its columns of each row before publishing
the window. The anchor is already accepted. Multi-depth MTP has a separate
[cross-round state limitation](../design/unified_path.md#pd-decode-nodes).

If the first target token finishes the request, Decode needs no proposals.
Otherwise, Decode checks the anchor, candidate count and range, payload
format and size, and that each proposed token has probability in `(0, 1]`.
A missing or invalid proposal on any rank aborts that request across the
replica. Deploy matching versions on both roles. Hidden-state payloads
are unsupported.

### DFLASH with a DFlash2 draft

DFlash2 and DFlash2 Domino use the `DFLASH` algorithm name. Both support
recorded proposals under `auto`. Model construction rejects them under
`rl-bitwise` because their decoder layers do not meet the
[batch-invariant draft contract](../design/numerics.md#draft-forward-batch-invariance).

Each step samples one of the selector's distinct `K` global token IDs.
The distribution is the softmax of the outgoing edge scores at the request's
temperature, conditional on the previous pick. A greedy row records one-hot
mass. A top-p-only request still samples the proposal.

For the DFlash2 selector with standard rejection, Triton stores `K` FP32
probabilities and `K` token IDs per step. It expands only the active batch
for filters requiring a dense target. Dense verifiers
and block verification use the shared proposal sampler with scores of
negative infinity outside the candidate set. Across PD, omitted vocabulary
columns are zero. Decode reconstructs all nonzero entries or invalidates a
row whose support exceeds the selector width.

Triton block rejection uses dense proposals on Prefill, Decode and fused
workers, even though Prefill only needs a single target sampling row.
With `--sampling-stream per-request`, both proposal paths key their draws by
the end of the prompt chunk or the previous cache length plus the accepted
length on Decode. Changing the final chunk's starting offset preserves that
position. The batch stream keeps its pre-round offset.

## Block drafters

Base DFlash, static Markov DSpark, Inkling2 and DFlash2 Domino use the
shared proposal sampler for both greedy and stochastic requests. A greedy
draw records unit mass at the selected token. Each drafter requires a bound
sampler before it can write a candidate block. The sparse DFlash2 selector
records its own conditional probabilities and token IDs.

`DFLASH` and `DSPARK` are block drafters: one draft forward proposes a whole
block instead of one token per step, so their two token counts are coupled.
`--speculative-num-draft-tokens` is the verify width -- one anchor row plus one
row per drafted token -- and `--speculative-num-steps` must be one less. Left
at their defaults, both come from the draft checkpoint's `block_size`. An
explicit launch may draft fewer tokens than the checkpoint block size,
including on DeepSeek V4.1 DSpark. Only `DFLASH` may draft more. The two
families use different conventions for the default widths.

- DSpark checkpoints store the drafted token count, so `block_size`
  (`dspark_block_size` on same-checkpoint DSpark) equals
  `--speculative-num-steps`. `block_size: 8` wants `--speculative-num-steps 8
  --speculative-num-draft-tokens 9`.
- DFlash and DFlash2 checkpoints store the verify width, so `block_size` equals
  `--speculative-num-steps + 1`. `block_size: 8` wants
  `--speculative-num-steps 7 --speculative-num-draft-tokens 8`.

A checkpoint that declares no `block_size` leaves both flags as given.

For a native `DSparkDraftModel`, set `is_causal` or `dflash_config.causal`
to `true` to mask later proposal rows, or `false` for bidirectional block
attention. `is_causal` takes precedence. TokenSpeed supplies the published
Ergo draft's causal declaration when it loads the matching target and draft together.
Legacy DSpark exports without these fields retain bidirectional blocks.

### DFlash2 architectures

A checkpoint whose architecture is `DFlash2DraftModel` uses the same `DFLASH`
launch method. TokenSpeed selects its grouped-convolution and candidate-selector
runtime from the checkpoint architecture, so you need no separate algorithm
flag. See [selector sampling](#dflash-with-a-dflash2-draft).
`DFlash2BeamDraftModel`, Beam's drafter, is a DFlash2 drafter as well.
`DFlash2DominoDraftModel`, the v2 drafts' Domino corrector, is one too: a small
transformer replaces the candidate selector and picks the block's tokens one
at a time from a shared candidate pool. Domino records a dense `q` with zero
mass outside the pool. For greedy requests the row is one-hot at the best
corrected candidate.

### Pipeline-parallel prefill

On a prefill server with `--pipeline-parallel-size > 1`, TokenSpeed accepts
speculation for `MTP` and `DSPARK` only. The drafter runs on the last stage,
the only stage that samples. It writes the candidate block the remote decode
carries to the decode server, which verifies it as usual. `DSPARK` also
produces its draft context across stages and keeps requiring attention CP = 1
and matching dense/attention TP groups. An `MTP` (NextN) draft reads only the
last stage's final hidden states: the other stages build and load no draft
model at all, and the NextN checkpoint must ship its `embed_tokens` weight
because the target embedding lives on the first stage. `DFLASH` and `EAGLE3`
read target taps from several stages, and TokenSpeed rejects them on a
pipeline. The runtime decides layerwise transfer
(`--disaggregation-layerwise-interval`) per stage: stages before the last own
no draft cache and always allow it. The last stage allows it exactly when the
same drafter would on a single-stage server (the `Mtp` and EAGLE-style
drafters enqueue every depth's KV write inside their run, so they finalize
layerwise; startup still rejects a drafter class without that guarantee
there).

### Draft attention backends

A block drafter writes its KV at the target's cache locations, so it shares the
target's page table: the prefix granularity is the target cache recipe's and
the draft follows it. Any sliding window the draft checkpoint declares is an
attention mask that the draft's own layers apply, never a cache-retention policy
of its own. Only the backends that forward that mask to their kernels can serve such a
draft: `mla` and `tokenspeed_mla` (`gluon` on AMD) for MLA drafts, and
`mha`/`fa3`/`fa4`/`triton`/`flashinfer`/`trtllm_mha` for GQA drafts. Startup
rejects any other `--drafter-attention-backend` rather than quietly widening
the draft's attention to the full history.

Use `--attention-backend mha` and `--drafter-attention-backend mha` for
standard or grouped-query attention in the target and draft, respectively.


## Block verification (experimental)

`--speculative-rejection-sample-method block --sampling-backend flashinfer`
verifies a sampled draft chain by block verification instead of token-wise
rejection. `--sampling-backend triton` (the ROCm path) runs it too. Because
block verification needs whole target rows, the Triton backend skips its
vocabulary-shard candidate selection and, unless the batch's top-k bounds the
candidates, sorts whole rows. The JSON key is `rejection_sample_method`.
Block verification supports `DSPARK`, `EAGLE3` with `--speculative-eagle-topk 1`
and `DFLASH` chains. EAGLE3 records its hot-token distribution
over the full vocabulary with zeros outside the draft vocabulary. Every
`DFLASH` draft records a dense, whole-vocabulary `q` here; a DFlash2 walk's is
zero outside each step's `K` edges and a Domino corrector's outside its
candidate pool. The
verifier supports attention DP and PD decode; the FlashInfer backend also
supports DP sampling. Prefill-only workers perform no verification.
[Dense proposals across PD](#dense-proposals-across-pd) describes when Prefill
allocates draft probabilities for handoff. Pipeline parallelism is not
supported.

For native DeepSeek V4.1 `DSPARK`, block verification requires fixed-width
drafts and `--sampling-backend flashinfer`. It supports shared and DP-local
CUDA graphs. Adaptive DSpark uses token-wise verification. This drafter
does not support `triton` or `triton_full`.

Compare throughput at the same filter settings. Unfiltered block verification
on both FlashInfer and Triton normalizes full target rows. For dense
FlashInfer verification with at least 65,536 tokens in the vocabulary and
fused filtering, unfiltered requests can use the softmax output directly.
Other requests in the batch still apply their own Top-K and Top-P limits.

Sampled drafts follow the request temperature. Greedy drafts record one-hot
proposals. Target filtering and grammar masks still apply before
verification. The verifier uses clipped prefix likelihood ratios, selects the
longest accepted prefix, and samples a prefix-scaled positive residual (or a
target bonus token). It is not a single whole-block likelihood-ratio test.
The output uses the existing accepted-length and state rollback contract.

The existing per-request proposal RNG is reused. The accepted length depends
on every prefix coin, so no two verify steps of a request share a coin: the
FlashInfer backend draws fresh coins each step, and the Triton backend keys one step's
coins by the request's seed and the step's first verify position.
A stochastic output difference from greedy decoding is expected; validate the
output distribution and accuracy, rather than requiring identical token IDs.

On FlashInfer, `--synthetic-acceptance-length L` runs the standard chain
verifier for its cost and then replaces the result with a forced length.
The token at the cutoff is drawn from the target
probabilities at that position (the argmax for greedy requests); this costs one
full-vocabulary pass per request. Do not use generated text for correctness or
accuracy evaluation; validate the algorithm and its natural acceptance length
without this flag. Full-vocabulary draft gathering, probability storage, and
verification reductions all add work; measure their cost and natural acceptance
length before drawing performance conclusions.
