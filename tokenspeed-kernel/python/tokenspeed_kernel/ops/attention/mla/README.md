# MLA kernels

## Absorbing prologue (`mla_absorb_prologue`)

`mla_absorb_prologue` writes the query absorption (`q_nope @ w_kc`) straight
into the attention query alongside the MLA prologue's write, whose RoPE part
and latent rows stay the `triton` `mla_prologue` solution's bytes
(`docs/design/attention-prologue.md`). `mla_absorb_prologue_folds` tells the
caller whether a kernel takes the rows. On gfx950:

- `triton_mla_absorb_prologue` runs the absorption tiles and the write's
  per-token programs in one launch, for up to 1024 rows.
- `gluon_mla_absorb_prologue_gfx950` absorbs in the per-head GEMM
  (`gluon_bmm_a16w16_heads_gfx950`) past 8192 token-heads, where the two tie,
  for GLM-5.3's K-major `w_kc`. Its epilogue also makes a NoPE layer's write;
  a rotary layer's write stays the `triton` solution's own launch, whose FMA
  rounding the GEMM does not reproduce.

## Value projection (`mla_project_value`)

After absorbed MLA attention, each head's `[512]` latent output is projected
through `w_vc` (`[heads, 512, 128]`) and, for gated layers such as the Kimi-K3.1
DSA layers, multiplied by `sigmoid(gate)`. The unfused path is a batched GEMM
followed by `sigmoid_mul`: the projection rounds to BF16, then the gate
multiplies in FP32 and rounds again.

Kimi-K3.1 uses the gated projection for prefill and decode. FP8 output
projections keep gating in their input quantization.

`cute_dsl_mla_project_value` (NVIDIA SM100 to SM103) does both in one launch
for the latent-contiguous `w_vc` that absorbed decode weights use outside
bitwise numerics. While its grid fits four SM waves, one 128-thread CTA covers
32 outputs of one head for 16 rows: each warp keeps its 8 outputs' `w_vc` fragments in
registers (loaded before the programmatic dependency wait), stages the rows' latents in shared
memory, and multiplies with BF16 `mma.sync` into two FP32 accumulator chains.
It keeps the unfused rounding points and the Triton sigmoid, so only the
projection's summation order differs: the projection may move by one BF16
step, and the gate scales that step before rounding again.
Row counts and row strides are runtime values; the gate may be a column view
of a wider projection row.

Larger workloads use CUTLASS's persistent head-batched GEMM structure.
Both implementations share the registered `cute_dsl_mla_project_value` leaf;
the `mla_project_value` operation selects it automatically for this weight layout.
Weights occupy M and 64-token tiles occupy N; ungated projections use 128-token
tiles once there is enough work for two tiles per SM. Separate operand, MMA,
gate-load and epilogue warps overlap successive tiles through double-buffered
accumulators. The epilogue rounds each register
fragment to BF16, applies the FP32 sigmoid gate, then stages the final output
for TMA stores. The same GEMM uses direct register I/O for four-byte-aligned
views. No global workspace or layout-copy launch is needed. Fixed tile and
alignment variants compile on first use; rows and strides stay dynamic.
The DCP tail retains its warp-MMA projection order.

Shapes no registered kernel serves (such as GLM-5.3's 256-wide value heads)
take the unfused path. On AMD its batched GEMM is the `gemm.bmm`
operator over strided views: it reads the token-major `[tokens, heads, 512]`
latents and writes the token-major output in place, where Torch's `bmm` would
copy both.

`mla_project_value_fp8` (ungated) writes the projection as the block-FP8
output projection's input instead: E4M3 codes and FP32 scales per 128
columns, in the reciprocal form `o_proj`'s own quantization of a prefill
chunk uses. On gfx950 `gluon_mla_project_value_fp8_gfx950` quantizes in the
per-head GEMM's epilogue (GLM-5.3's K-major 512 -> 256 `w_vc`); other shapes
project, then quantize (AMD only).

`gluon_mla_project_value_gfx1250` runs one program per row, head and 32
outputs, each lane reducing 16 consecutive latents. Its K-major registration
reads the `[heads, 128, 512]` storage behind the K-major `w_vc` that Kimi-K3.1's
absorbed decode keeps, two 128-bit loads per output row, and a gate that is a
column view of a wider row, with no per-call copy. Both layouts reduce in the
same lanes and order, so they give the same bits. It registers rows 1 to 128.

## KVP decode value tail (`DcpValueTail`)

Under decode context parallelism a rank attends every gathered head over its
own keys, and each head's owner merges the ranks' partials before projecting
them: records dispatch, an all-to-all, `combine_dcp_attention_partials` and
`mla_project_value`, four launches with the exchange between them.

`create_dcp_value_tail` (NVIDIA SM100, SM103 and SM107, KVP groups of 2, 4 or 8)
builds a group's Lamport mailboxes in symmetric memory. On SM100 and SM103 a
`DcpValueTail` call does all four in one launch (the vendored `DcpValue` of
`thirdparty/cute_dsl/k3_decode/mla/dcp.py`); on SM107 it does only the first
three, the merge, as described below:

- Every CTA first stores its share of the LSEs, then of the BF16 partial rows,
  into slot `[parity][rank]` of the owners' mailboxes with peer stores. An
  armed slot holds a sentinel no sender stores (a negative-zero BF16 half goes
  as +0, a NaN LSE as the canonical NaN), so the data marks its own arrival.
- CTA `(head, tile)` polls the sources of 16 rows, re-arms what it read, and
  merges them as `combine_dcp_attention_partials` does: natural-log LSEs,
  `+inf` as `-inf`, the eight-lane max and sum of the Triton reduction,
  `ex2.approx` and `div.full` weights, and the sources added in rank order with
  unfused products. The BF16 merge then goes through the projection and gate
  in the warp-MMA order of `cute_dsl_mla_project_value`, so a call is the bits
  of the four launches while `mla_project_value` keeps that kernel
  (`ceil(rows / 16) * heads <= SM count`); past that, its persistent GEMM sums
  in another order.
- Successive calls alternate the two parities by a call count in device
  memory, so a rank stores into a parity only after every peer finished
  reading the call before. The grid holds at most one CTA per SM, so every
  CTA's stores land while the merging CTAs poll.
- Every poll is bounded by the group's timeout: a peer that never reaches the
  call traps the kernel, as a hung NCCL kernel would end the group. Groups
  whose mailbox would hold 2^31 or more elements get no tail, since the merge
  addresses it with int32 offsets.

On SM107 the tail only merges (`DcpValueTail.serves` refuses every
projection): a fused projection would use `cute_dsl_mla_project_value`, which
SM107's `mla_project_value` does not select, so it would change the projected
bits there.

`DcpValueTail.merge` stops at the merged BF16 latent, the bits of the records
all-to-all and `combine_dcp_attention_partials`: the runtime's head-sharded
`combine_attention_partials` takes it for BF16 partials without a sink where
the group prepared a tail, so a decode whose model projects after the merge
still exchanges and merges in one launch. Merges and projecting calls share
the mailbox and its call count. A merge of more rows than the mailbox holds,
such as a prefill's, runs them in rounds of its capacity in the same launch,
so a prefill takes the same path without a larger mailbox:

- Each round is a use of the next parity. Half the SMs merge round after
  round; the other CTAs push the next round while the current one merges.
- A round refills the parity used two rounds earlier, so a rank sends that
  round to an owner only after that owner's credit reaches the earlier round.
  The credit records the last round that the owner merged and re-armed, and
  the owner raises it in every peer's symmetric memory.
- Such a call raises its credit when it starts. It ends only after every peer
  has merged all of the call's rounds but the last, so the next call's first
  round, like every single-round call, waits for no credit.

Table 1 compares the merge with dispatch, all-to-all and combine,
in microseconds per call, on a 212-SM GPU with eight ranks over two nodes, 12
heads per rank, the decode-sized 512-row mailbox, and CUDA graphs of
back-to-back calls.

**Table 1.** Streamed merge, 212-SM GPU

| rows | merge | dispatch, all-to-all, combine |
|-----:|-----:|-----:|
| 2,048 | 189 | 408 |
| 4,096 | 363 | 780 |
| 8,192 | 716 | 1,463 |
| 16,384 | 1,420 | 2,823 |

Table 2 gives decode-sized calls on GB300, eight ranks over two nodes, 12 heads
per rank, CUDA graphs of back-to-back calls, in microseconds per call.

**Table 2.** Decode-sized tail, GB300

| rows | tail | dispatch, LL all-to-all, combine, projection | with NCCL |
|-----:|-----:|-----:|-----:|
| 8 | 10.5 | 12.2 | 23.8 |
| 32 | 14.5 | 20.9 | 28.9 |
| 64 | 18.6 | 33.2 | 39.7 |
| 128 | 28.3 | Not applicable | 57.3 |
| 512 | 100.3 | Not applicable | 163.5 |

The LL all-to-all takes up to 64 rows (its 1 MiB per-rank cap); larger
batches take NCCL.

### Projection first (`DcpValueTail.project_partials`)

Given every rank's `w_vc` heads (`ValueProjection.group_weight`, gathered
before capture), `project_partials` projects each gathered head's partial
through its head's `W_UV` first: one batched GEMM over every gathered head,
FP32 accumulation, BF16 out. The mailbox then carries 128-wide values in the
first 128 columns of each slot instead of 512-wide latents, a quarter of the
bytes, and `dcp_value_merge` merges them with the same weights, sentinels,
parities, and rounds as the latent merge, rounds once to BF16 and applies the
sigmoid gate. Every call kind shares the one mailbox and its call count.

The result is not bit-identical to merging first: each source's values are
rounded to BF16 before the merge instead of the merged latent. Against an
FP64 merge and projection of the same BF16 partials (eight ranks, from 8 to
2,048 rows), the cosine is 0.999996 for both orders. The maximum error is
0.57% to 0.76% of the output's maximum when projecting first and 0.47% to
0.66% when merging first, within the 2<sup>&minus;7</sup> bound of the gfx950
tail below.

### gfx950: projection first (`create_gluon_dcp_value_tail`)

On gfx950 the KVP8 tail (`GluonDcpValueTail`) projects every rank's partials
through their heads' `W_UV` before it merges, so the exchange carries 128-wide
values instead of 512-wide latents. It therefore needs every rank's `w_vc`
heads (`ValueProjection.group_weight`, gathered before capture), and its
outputs are not bit-identical to the merge-then-project path: they agree to
cosine above 0.9999 and a maximum error within 2^-7 of the output's maximum.
The kernel's contract and protocol are in the `tokenspeed_kernel_amd` ops
README.
