# DCP4 score exchange and owned selection experiment

This is an opt-in benchmark, not a change to the default attention path.
It specializes the staged GVR and owned-selection implementations from
`75c0500c3421ce87b2701d2293959e8b6ef681a0` in a temporary source tree.
Source hashes guard the transformations. Use the matching TokenSpeed environment
with CuTe DSL, DeepGEMM, PDL, and four SM103 GPUs with symmetric-memory multicast.
Run from the repository root, without Python optimization flags.

```bash
bench=tokenspeed-kernel/benchmarks/nvidia/dsa_m96/run.py
python "$bench" --check cd   # source generation only, no GPU required
python "$bench" ab
python "$bench" cd
```

Each suite launches four ranks. The measured shape is 16 requests per DCP
group, six query rows per request, 160 Ki tokens of context, 64-token pages,
and 2,048 BF16 candidates per rank per row. The baseline uses staged GVR,
an early query exchange, a separate score exchange and a 10+6 bit selector.

| Variant | Producer and receiver |
| --- | --- |
| A | One block claims a row, multicasts scores, then polls and selects. |
| B | A, accumulating the high digit histogram as each sender arrives. |
| C | GVR directly multicasts score pairs; the receiver only polls and selects. |
| D | C with PDL at receiver entry. |

`Aoff` and `Boff` disable receiver PDL. `lean` measures the unfused 9+7 bit
selector. C/D use a dedicated double buffer so the early query can run
concurrently. The sentinel is a pair of NaNs; the sender remaps a colliding
word to another pair of NaNs. The receiver re-arms each word after reading it.
PDL does not replace remote polling or release sparse MLA before lengths are ready.

The benchmark checks padding, non-finite scores, ties, and empty and short
rows. After replay it compares slots and counts against the reference using
the same invocation's candidates, outside the timing window. Different GVR
invocations can emit different orders among ties.

In `RESULT`, `samples_us` covers MQA through MLA readiness, including query
overlap. `isolated_us` covers exchange and selection with fixed inputs and
excludes C/D because their sends are inside GVR. Compare each trial with the
median of `base`, `base2`, and `base3`; times use the slowest rank.

For a service experiment, wrap the same foreground server command on every
node with `python "$bench" base -- ...` or `python "$bench" D -- ...`.
Use a single worker per GPU, DCP4, BF16 index logits, MXFP4 index keys, and
capture the 16-request graph with six query rows per request. The wrapper
only prepares the attention experiment; it does not configure the model,
parallelism, or workload. Check for `FUSED96_CAPTURE` on every rank and
verify the graph contains `GvrPush96` and `FusedScore96` for D. The remaining
`LLExchange` is the query exchange. Compare the entire MQA-to-MLA interval,
not just the shorter receiver interval.
