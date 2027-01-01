# Find counterexamples in a two-level inverse CDF

[Sampling Verifier](../README.md)

Use `solve` when the sampler computes the residual inside a winning tile by subtracting the mass of earlier tiles. Use a [schedule](schedule.md) for a sampler that adds the earlier mass to each local prefix. Rounding can make these two algorithms choose different tokens.

## Run a bounded search

From `test/verifier/sampling/`, install Lean and Lake and make `z3` available on `PATH`. Give each search a new output directory.

```sh
lake build
lake exe samplecheck solve 8 4 25 1 out/demo
```

This asks for eight weights in tiles of four, with denominator 2²⁵ and a budget of one grid step. **The solver chooses every weight and the draw.** It receives no preferred peak, token, failure location or distribution family.

| Status in `result.json` | What it establishes |
|---|---|
| `CERTIFIED` | Lean checked a concrete model violation, including the reference and observed indices, gap and path flags. |
| `CERTIFIED_NO_SUPPORT` | Lean checked that the row-end fallback returned an index with exactly zero weight. |
| `UNSAT` | Z3 reported that the encoded domain has no solution. A proof that the encoding covers every behavior would be needed to extend this claim to the model. |
| `UNKNOWN` | The search did not reach a decision, for example because it timed out. |

Inspect `query.smt2` to see the actual query. A certified search also saves `Witness.lean`, `proof.log` and `input.tsv`. Recheck the certificate with `lake env lean out/demo/Witness.lean`. Results may vary across Z3 versions and seeds. For a reproducible example without a solver, replay the archived row below.

```sh
lake env lean examples/fallback/Witness.lean
lake exe samplecheck replay 4 25 1 16777214 0 0 16759668 17525 16777215 2 21 1
```

| Archived example | Size / tile | Reference → model | Minimum budget | What happened |
|---|---|---|---|---|
| [Lost increment](../examples/fallback/Witness.lean) | 8 / 4 | 6 → 7 | 2 | A positive increment rounded away. The scan fell back to the last positive item. |
| [Zero residual](../examples/zero-residual/Witness.lean) | 16 / 2 | 13 → 12 | 2 | The preceding tile prefix left a zero local target. |
| [Three steps](../examples/three-steps/Witness.lean) | 16 / 2 | 11 → 10 | 3 | The result exceeded a two-step budget. |

All indices start at zero. Path flags help explain a result. The support and displacement checks determine whether it fails.

## Commands and domain

```text
samplecheck solve   SIZE TILE BITS BUDGET OUT [TIMEOUT_MS [SEED]]
samplecheck control SIZE TILE BITS BUDGET OUT [TIMEOUT_MS [SEED]]
samplecheck support SIZE TILE BITS OUT
samplecheck replay  TILE BITS BUDGET K W0 W1 ...
```

- `SIZE` is the logical vocabulary size. `TILE` must be a power of two dividing `SIZE`. Start with 4, 8 or 16 variables. You can [expand a small witness](validation.md) for a larger device vocabulary.
- `BITS` is the denominator exponent B, from 24 to 40. Binary32 still has 24 significant bits.
- `BUDGET` is a nonnegative integer count of steps on the probability axis. `K` is the draw numerator. The remaining arguments to `replay` are weight numerators.
- `control` keeps the input constraints and substitutes the exact reference for the modeled selection. This negative control should return `UNSAT`. Both `solve` and `control` default to a 10,000 ms Z3 timeout and seed 0.

Let $M=2^{24}$, $D=2^B$ and $Q=D/M$. The solver chooses nonnegative integer weights and a draw $u=k/M$ satisfying

$$
\sum_i w_i=D,\qquad \operatorname{RN}_{32}(w_i/D)=w_i/D,\qquad 1\le k<M.
$$

Each weight is zero or a normal binary32 value. The sum computed by the tiled model must also equal one. This isolates errors in selection from errors in the total.

## How the sampler chooses a token

1. Reduce adjacent pairs within each tile, rounding every addition to binary32.
2. Accumulate tile masses from left to right, starting at zero. Choose the first tile whose cumulative mass strictly exceeds $u$.
3. Let $a$ be the accumulated mass before that tile. Round $u-a$ to binary32 to obtain the local target.
4. Scan the tile from left to right. Return the first token whose prefix strictly exceeds the local target. If no prefix crosses, use the last positive weight in the tile.

Nonnegative increments make a sequential prefix nondecreasing. The previous and current prefix therefore suffice to identify a crossing. A trailing run of zeros starts once the exact prefix equals the tile's exact total, measured from the same origin.

## How much error does an observation require?

Define $C_i=\sum_{j<i}w_j/D$ and $c_i=\lceil M C_i\rceil$. Token $i$ owns the half-open grid interval $[c_i,c_{i+1})$. The minimum integer budget for a draw $k$ and observed token $i$ is

$$
d(k,i)=\max(0,c_i-k,k+1-c_{i+1}).
$$

The [gap equivalence theorem](../Check.lean) shows that $d(k,i)>e$ precisely when

$$
\sum_{j<i}w_j>(k+e)Q
\quad\lor\quad
\sum_{j\le i}w_j+eQ\le kQ.
$$

The equality in the second condition follows from the strict crossing rule. The solver encodes a disjunction over all candidate indices. Lean recomputes the reference, output and displacement and proves the existence of the counterexample.

### Search for impossible outputs

```sh
lake exe samplecheck support 8 8 25 out/support
```

This variant models an implementation that leaves the output at the final vocabulary index if the local scan misses. A normal crossing requires positive weight. A zero-weight output therefore requires both a miss and zero weight at the final index. The solver derives the input and draw under these constraints, with a 20-second timeout.

In the [archived case](../examples/row-end/Witness.lean), the variant returns 7 and the last-positive policy returns 6. Lean checks the actual zero weight as well as the empty reference interval. A small positive weight can own no discrete draws, so an empty interval alone cannot establish a support violation.

## Encoding and proof scope

[Encode.lean](../Encode.lean) uses quantifier-free linear integer arithmetic, with intermediate values in units of $1/D$. For spacing $d=2^j$ with $j>0$, it computes $\lfloor(x+d/2)/d\rfloor$, subtracts one when $x\bmod(2d)=d/2$, then multiplies by $d$. This implements ties-to-even. Spacing is one for integers below $2^{24}$ and $2^j$ on $[2^{23+j},2^{24+j})$.

For a representable prefix $a$ and increment $v\ge0$, the rounded sum is at most $a+2v$ because $a$ itself is a candidate within distance $v$. Thus the local prefix is at most 2. Nonnegative reduction nodes and tile totals are bounded by the required final total. These observations motivate the intermediate limit of $2D$ in the encoding.

[Model.lean](../Model.lean) independently recomputes rounding in units of $2^{-80}$ from quotient, remainder and parity. [The Python reference](../tests/reference.py) uses binary32 packing after each operation. The following proofs have different scopes.

| Source | Scope |
|---|---|
| [ReusableCDF](../ReusableCDF.lean) | Boundary checks characterize the full grid for an ordered, in-range implementation. Pointwise bounds also imply bounds on cumulative probability. |
| [Limits](../Limits.lean) and [Specialize](../Specialize.lean) | Per-token and total variation bounds under explicit assumptions, with those assumptions discharged for a reference that rounds each boundary once. |
| [Floor](../Floor.lean) | A quantization lower bound for samplers driven by one uniform 24-bit draw. |
| [Mathlib theory](../theory/Sampling.lean) | Real-valued laws for filtering, rejection sampling and Gumbel races, plus the exponential enclosure for logits. |

The project checks individual witnesses without trusting Z3's intermediate values. Completeness of the SMT encoding and equivalence to a device binary remain separate proof obligations.
