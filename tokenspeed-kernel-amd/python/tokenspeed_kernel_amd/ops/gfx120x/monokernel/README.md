# gfx120x decode monokernels

A decode monokernel runs one decoder layer's decode step as persistent
launches. This directory holds the RDNA4 (gfx120x) building blocks and, in
`qwen3_5/`, the layer kernels of Qwen3.8-27B. Read it with:

- [`docs/design/monokernel.md`](../../../../../../docs/design/monokernel.md):
  the invariants.
- [`tokenspeed_kernel/ops/model/qwen3_5/monokernel/README.md`](../../../../../../tokenspeed-kernel/python/tokenspeed_kernel/ops/model/qwen3_5/monokernel/README.md):
  the ops and the runtime seam.
- [`gfx950/monokernel/README.md`](../../gfx950/monokernel/README.md): plans,
  the device schedule and the rules for writing a stage, which gfx120x shares
  (`plan.py` and `schedule.py` hold no ISA and are imported from gfx950).
- `tokenspeed-kernel/test/amd/gfx120x/ops/monokernel/test_monokernel_example_gfx120x.py`:
  the smallest complete monokernel on RDNA4.

## Files

| File | Contents |
|---|---|
| `mailbox.py` | The tagged-pair protocol on wave32: `Mailbox`, `put`, `poll`, and which CTAs of a launch are readers. |
| `mx.py` | The MXFP4-weight, MXFP4-activation GEMV over an activation that each CTA expands to int8 in LDS once; its epilogues; the readers' `read_tasks`. |
| `norm.py` | The Gemma RMS norm of a hidden row into the CTA's activation. |
| `qwen3_5/` | Qwen3.8-27B: `gdn.py` (conv epilogue, recurrence), `attention.py` (split-KV attention, merge), `layer.py` (plans, kernels, launchers). |

## What differs from gfx950

- A launch has 64 CTAs of 16 warps with `waves_per_eu=8`: two CTAs per WGP,
  and CTAs `i` and `i + 32` share one. A WGP's ALUs serve its older waves
  first.
- Mailbox pairs are relaxed device-scope atomic stores and loads. A poll
  sleeps between retries and traps after `MAX_RETRIES`, so a deadlock stops
  the process.
- A GEMV task is 32 output rows (one MXFP4 group of the next stage's input);
  each lane reduces one group's four words per K chunk with `v_dot4_i32_iu8`.

## Qwen3.8-27B layer kernels

The kernels are compiled for Qwen3.8-27B's sizes (hidden 5120, MLP 17408,
`in_proj_qkvzba` 16480 rows, `qkv_proj` 14336 rows). The prepare ops refuse
other projection shapes.

**Boundary.** A launch takes the regular layer's BF16 `[rows, 5120]` input and
residual and returns its output and new residual. State goes to the regular
path's conv and SSM state pages and KV cache slots.

**Stages**, in plan order:

| Layer | Stages |
|---|---|
| Gated DeltaNet | input norm; `b1` `in_proj_qkvzba` with the causal conv; `b3` the recurrence and gated norm per value head |
| Full attention | input norm; `a1` `qkv_proj`; `a2` attention over 16 KV splits per KV head; `a3` the merge with the output gate |
| Both | `c1` `out_proj` / `o_proj`; post-attention norm; `m1` `gate_up_proj` with SwiGLU; `m2` `down_proj` |

**Launches.** Two or more rows run as two launches of one kernel (`PART` 1:
through `b3` / `a3`; `PART` 2: the rest), so the compiler sizes each part's
registers on its own. One row is memory-bound and runs as one launch
(`PART` 0): `COMPUTE_CTAS` CTAs, one per WGP, compute, and the CTAs of the
other WGPs only read. These readers follow the compute CTAs' progress word
and bring the next weights into the memory-side cache within `LEAD_BYTES`, so
the memory bus stays busy while a stage hands its output on. They continue
into the next layer's first weight and leave their position for that layer's
launch. The attention layer's readers also read the request's KV cache after
`qkv_proj`, up to `SPREAD_TOKENS` of context; beyond that, every CTA of the
launch takes an attention task.

**Numerics.** The kernels follow the regular path's math and rounding points
but sum in another order (norms, attention splits, the recurrence). The new
residual, the V rows and the conv state match the regular kernels exactly;
the layer outputs, the K rows and the recurrent state match within the tests'
tolerances.

## Tests

`tokenspeed-kernel/test/amd/gfx120x/ops/monokernel/`: the GEMV and its
epilogues, the norm, each stage, and both layer kernels at one and two rows
against the regular path's ops, including pages past 2^31 elements and
relaunches that must not recompile.
