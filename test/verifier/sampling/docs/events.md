# Learn a discrepancy on one capture and test it on another

[Sampling Verifier](../README.md)

A sampler can pass tests for a particular token or for repeated IDs while violating a different event. The [workflow diagram](../README.md#how-black-box-event-discovery-works) shows how the verifier uses one capture to choose an event for each position and each pair of positions, then checks those events on a second capture.

## Where the reference comes from

Choose the intended distribution from the operator contract before collecting data. For categorical probabilities, use the actual normalized FP32 input. For a logit interface, use the mathematical softmax of the actual typed logits. A composed sampler also needs an explicit temperature, mask, filter order, tie rule and renormalization policy. Resolve those choices in an independent reference implementation. Using the measured sampler's output histogram as its own target can hide bias.

If the intended law is q, each set A has probability ∑ qᵢ over i in A. The first test searches for an A on which the measured law exceeds q. The second test concerns independence. It searches for cell sets where empirical joint frequencies exceed the product of the observed marginals. A comparison to cross-request pairs then tests the dependence separately from any marginal bias. Run this only where the contract requires fresh independent draws. Sampling without replacement, changing logits and history-dependent penalties need different contracts.

## Freeze the experiment

Declare the targets, input rows, number of trials, coordinate choices, generator policy and two disjoint seed schedules. Keep trial rows independent. Do not replicate one observation and count the copies as fresh trials. Finish discovery before generating or inspecting the confirmation data. Run these commands in a checkout with Lean and Python 3.11+.

```sh
lake build samplecheck
python3 -m tools.events learn discovery.jsonl out/events
```

Store the printed lock digest outside the run directory. It binds the input, histograms and selected sets. Check it against the saved value before continuing. A local digest can detect changes relative to the saved copy. It cannot attest hardware provenance, independence or collection time.

```sh
python3 -m tools.events check out/events confirmation.jsonl
python3 -m tools.events verify out/events
```

`check` writes `report.md`, `report.json` and the recorded counts. Exit 2 indicates an out-of-support token or a statistical alert. Exit 0 indicates neither was detected. A clean `verify` returns 0 even for confirmed alerts. It reconstructs the discovery tables and selections, rechecks the observations and regenerates the certificates without importing the adapter.

## Supply measurements

Use JSON Lines with one record per case. The tiny example illustrates the format only. Its probability weights are 1/4 and 3/4 at token IDs 1 and 3.

```text
{"name":"row-a","identity":{"operator":"categorical","build":"example"},"seed":11,"vocab":4,"ids":[1,3],"kind":"probs","units":[274877906944,824633720832],"tokens":[[3,1,3],[3,3,1]]}
```

- Keep unique case names and identical `identity`, `vocab`, `ids`, `kind`, `units` and coordinate counts across stages. Record the resolved operator, versions, device, input and sampling configuration in the identity. Change the seed. Confirmation rejects every discovery seed label.
- `ids` lists distinct live tokens. All other IDs are forbidden. An out-of-support observation is recorded even when the learned set is empty. That case skips numerical scoring.
- `probs` uses positive FP32 weights in units of 2⁻⁴⁰ summing to 2⁴⁰. `logits` uses nonnegative FP32 drops in units of 2⁻¹⁴⁹. A drop of d means a centered logit of −d/2¹⁴⁹. Require at least one zero drop and a maximum drop of 64 in real units.
- `tokens` is a rectangular array of integer IDs. Each row is one trial sampled at the same fixed law for all positions. Supply a positive even number of rows so adjacent trial rows can be paired disjointly for the swap test.

The [stream probe](streams.md) can supply both captures. For each stage, run the stream protocol with the appropriate independent seed, then export its completed archive. The exporter verifies the archive and uses the declared filtering rule to derive the retained logit law.

```sh
python3 -m tools.events export-streams out/streams discovery.jsonl
```

## What is proved

[Lean selects](../Events.lean) cells with strictly positive signed residuals. For balanced residuals, [the maximum theorem](../theory/Sampling/Events.lean) proves this maximizes absolute event discrepancy. The logit search uses midpoint weights from exponential enclosures. The reference interval at confirmation rounds outwards. Joint tables store only observed cells and pool the missing cells into one nonpositive residual.

The single-position check uses one indicator per trial. The pair check contrasts genuine hits with hits obtained by swapping the second coordinate within disjoint pairs of trials. Its independent unit is a two-row block, whose average difference lies in [−1,1]. The fixed two-sided Hoeffding thresholds allocate 1% family error across all selected projections. The Lean certificate rechecks integer threshold decisions for supplied counts. Python constructs the histograms and counts. The statistical bound depends on assumptions about the trial design and has no formal probability proof here.

These checks can miss weak effects, dependence involving three or more coordinates, or an effect absent during discovery. Trying new plans after viewing confirmation results requires fresh data and a new error allocation.
