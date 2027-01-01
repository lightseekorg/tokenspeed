# Check sampling frequencies across positions

[Sampling Verifier](../README.md)

A sampler can emit only legal tokens and still return the most likely token too often or use correlated draws. This audit checks the first token's frequency and two collision rates while holding logits fixed. It calls the registered TokenSpeed `sample` method without launching a service or loading model weights.

## Run a planned experiment

Run the first command on an NVIDIA host with TokenSpeed and its sampling dependencies. Use a dedicated Python process and one visible device. The adapter uses automatic numerics and standard rejection settings. It records the resolved class, a warmed Python dispatch, module hashes, device type and package versions. Keep the tested source revision and build artifacts separately.

```sh
python3 -m tools.streams execute plans/streams.json out/streams
```

Copy the entire output directory to a host with Lean. Run the following commands in `test/verifier/sampling/`.

```sh
lake build samplecheck
python3 -m tools.streams finish out/streams
python3 -m tools.streams verify out/streams
```

`finish` returns 2 for a support mismatch or a statistical alert under the declared order. A clean replay returns 0 even for archived alerts. The input plan and `tokens.jsonl` are bound by a receipt. Verification recomputes the counts and regenerates the Lean certificates without running the device code.

## Read the plan

[The sample plan](../plans/streams.json) uses 128 distinct finite logits in a 1,024-token vocabulary. Token `start + stride × i` has logit `−i / 2^bits`. Other tokens are masked. Set `start = 0`, `stride = 1` and `active = vocab` for a dense row. Temperature is one. The plan keeps logits exactly representable in FP32.

Each target declares a backend, a stream and a filtering rule. Use `batch` for every backend: TokenSpeed ignores the stream switch, FlashInfer draws from its batch stream and DeepInfer from per-request (seed, position) streams. Each filter is a triple of Top-K, Top-P and Min-P. Use −1 to disable Top-K. The FP32 thresholds must lie on the 24-bit grid. For a filtered Sonic request with no Top-K cap, keep at most 128 live candidates. The adapter rejects unsupported combinations.

| Rule | Nucleus denominator |
|---|---|
| `sequential` | Mass of the Top-K set |
| `joint` | Mass of all active tokens, then intersect the nucleus with Top-K |

The `flashinfer` and `deepinfer` targets use joint filtering: the first follows [TokenSpeed's FlashInfer batch call](https://github.com/lightseekorg/tokenspeed/blob/afcaac935406d2e934d809121ce85a2dbb3cfe81/python/tokenspeed/runtime/sampling/backends/flashinfer.py#L692-L701), and DeepInfer caps the full-row nucleus at Top-K in the same way. The `triton` and `sonic` targets use sequential filtering. When both filters are active, the report includes an `alternative` computed from the same tokens. Only the declared rule determines alerts. `order_sensitive` means the two reference supports differ.

## Interpret the evidence

For each distinct request seed the worker holds the slot and logits fixed and reads positions `position`, `position + 1` and `position + lag`. The observations are triples. The execution order does not feed sampled tokens into a language model.

Write r = exp(−1 / 2^bits) and h for the number of retained ranks. Their normalized masses are proportional to 1, r, …, r^(h−1). The most probable token has probability (1−r)/(1−r^h). Independent draws agree with probability (1−r)(1+r^h)/((1+r)(1−r^h)). [StreamCheck.lean](../StreamCheck.lean) checks the two cutoff neighbours using exponential intervals, encloses both probabilities in ppm and evaluates the deviations of the supplied counts.

- `first` counts rank zero at the first position. `adjacent` and `separated` count equal pairs at distances 1 and `lag`.
- `outside` counts tokens outside the declared reference support across all three positions. Check the filtering policy and the distance to the cutoff when interpreting a mismatch.
- `alerts` uses a two-sided Hoeffding bound with a 1% family error allocation per plan. The correction covers the three events and every planned order comparison. Each seed contributes one observation to each event. Interpretation assumes independent trials across seeds. The two positions within a pair are precisely what we are testing.

For example, the sample plan with Top-P = 0.5 and Top-K disabled retains 49 ranks. The independent collision probability lies between 20,656 and 20,657 ppm. Compare the adjacent and distant collision rates with this same interval. A support-only test would miss any excess repetition between legal tokens.

The certificate checks the reference arithmetic and the decision for the recorded counts. Python binds those counts to the captured tokens. An alert warrants investigation. An absence of alerts does not establish general independence, exact sampling, or binary equivalence.
