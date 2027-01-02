# Test decisions near a numerical boundary

[Sampling Verifier](../README.md)

A tiny rounding error can change which tokens survive a filter. This guide asks **which numerical choice changed the decision**. The [audit workflow](workflow.md) separately tests whether the observed decision violates the kernel's declared contract.

## Run the five searches

Run from `test/verifier/sampling/` with Lean, Lake and Z3. Each command needs a fresh output directory. You may append `TIMEOUT_MS` and then `SEED` after the output directory. The defaults are 20,000 ms and 0.

```sh
lake exe samplecheck topk 4 2 out/k
lake exe samplecheck topp 4 out/p
lake exe samplecheck minp 3 12582912 out/m
lake exe samplecheck gumbel 2 10000000 out/g
lake exe samplecheck reject out/r
```

A `CERTIFIED_SENSITIVITY` result means Lean checked that the two specified calculations produce different masks for the same input. It does not tell you which calculation an API promises. Check the contract before calling the difference a bug. The result directory contains the query and outcome. A certified example also contains `Witness.lean` and `proof.log`.

The examples below use archived inputs. Fresh searches may return different witnesses. All token IDs start at zero.

## How rounding creates Top-K ties

For `topk N K`, the solver chooses N unsorted nonnegative scores on a 2⁻²⁴ grid with sum one. The search requires `0 < K < N`. Higher scores rank first and smaller IDs break ties.

In the [archived case](../examples/topk/result.json), the FP32 top two are tokens 2 and 3. Converting to BF16 before ranking makes tokens 1 and 3 tie at 0.25, so token 1 replaces 3. If the API accepts BF16, compute the reference from those BF16 inputs. An API that promises FP32 ranking requires a different check.

## How half a grid step changes Top-P by 25%

`topp N` searches sorted, nonincreasing probabilities with denominator 2²⁵ and a cutoff with denominator 2²⁴. Every probability must be exactly representable in binary32. A positive item is retained if the cumulative mass **before** it is strictly below the cutoff.

In the [archived case](../examples/topp/result.json), the first three items sum to 25,165,827 / 2²⁵. The cutoff is 25,165,828 / 2²⁵. The exact prefix is short by 2⁻²⁵, so the fourth item must be retained. Sequential FP32 addition rounds the prefix up to the cutoff and discards that item. After renormalization, the total variation distance equals the discarded mass, about 25%.

The audit also supports `ties = all` for implementations that keep the whole boundary tie group. The solver example uses the shortest crossing prefix. When the device starts from logits, use the actual rounded logits to recompute the reference distribution.

## How a rounded Min-P threshold retains another token

`minp N M_NUM` takes a multiplier `M_NUM / 2²⁴` with `1 ≤ M_NUM ≤ 2²⁴`. The solver chooses descending weights with sum 2²⁴. A token with positive mass survives if its probability is greater than or equal to the multiplier times the maximum probability.

In the [archived case](../examples/minp/result.json), the multiplier is 0.75. In units of 2⁻²⁴, the exact cutoff is 5,033,162.25 and the FP32 cutoff is 5,033,162. The last token equals the rounded cutoff. Retaining it agrees with a contract that specifies FP32 multiplication.

## How clamping changes a Gumbel-Max winner

`gumbel RATIO FLOOR_DEN` compares two weights in the ratio $r:1$, with integer $2\le r\le8$. It searches two positive 24-bit draws $u,v$ below one. The variant clamps each draw from below at `1 / FLOOR_DEN`. Ties go to token zero.

The [real-valued theorem](../theory/Sampling/GumbelRace.lean) shows that the second token wins exactly when $u<v^r$. The solver can compare integer powers without approximating logarithms.

The [archived pair](../examples/gumbel/result.json) has $r=2$, $u=1/2^{24}$ and $v=5305/2^{24}$. Clamping at 10⁻⁷ changes the winner from 1 to 0. Reachability of that pair under a device's random stream and the overall distribution error need separate tests.

## When a strict rejection decision flips

`reject` searches a target probability $p$, a draft probability $q$ and an acceptance draw $u$ on the 24-bit grid. With the strict rule $u q < p$, rounding can change acceptance when the exact product is below $p$ but rounds up to $p$. The solver uses the spacing immediately below $p$ and handles ties-to-even. Lean replays the multiplication and rounding.

In the [archived case](../examples/reject/Witness.lean), the numerators of $p,q,u$ are 902113, 14433340 and 1048610. The exact product falls short by just 8 units of 2⁻⁴⁸. Exact comparison accepts and FP32 comparison rejects. The full chain audit also checks the accepted prefix and the final draw.

## Replay the masks

The following example needs Python 3.11+ and PyTorch. Use only result files that contain certified witnesses. You can also substitute `out/k/result.json` and the other files produced above.

```sh
python3 tools/selection_replay.py examples/topk/result.json examples/topp/result.json examples/minp/result.json examples/gumbel/result.json examples/reject/result.json --device cpu --adapter torch
lake env lean examples/topp/Witness.lean
```

A custom `--adapter module:function` implements `select(profile, values, parameter)`. It returns a Boolean tensor with the same shape and device as `values`. The script compares it with both archived masks.

| `profile` | `values` | `parameter` | Mask |
|---|---|---|---|
| `topK` | Scores | K | Selected tokens |
| `topP` | Sorted probabilities | Probability cutoff | Retained tokens |
| `minP` | Sorted probabilities | Multiplier | Retained tokens |
| `gumbel` | Two uniform draws | `(ratio, floor_den)` | Winner |
| `reject` | `[p, q]` | Acceptance draw | `[accept, reject]` |

For a device with an internal random stream, use the [frequency contract](validation.md). A fixed-draw comparison assumes that the adapter can inject those draws.
