# Adaptive DFlash verification on Ascend

Opt in with `--enable-adaptive-verify` on a DFLASH decode worker using
`ascend_full`, chain candidates, owner-local sampling and ACLGraph. For
the eight-token candidate window, the target may execute fewer physical
rows. The draft, accepted outputs and recurrent state keep their original
coordinates. Every DP participant must use the same graph ladder.

Enabling `--enable-adaptive-verify` on Ascend also requires a target model
and target attention backend (in-tree or registered through
`tokenspeed.runtime.plugins`) that declare `supports_packed_verify = True`.
Current in-tree Ascend attention backends keep `supports_packed_verify = False`
and fail fast in `DFlash.bind_sampling_backend` until a packed-capable target
attention backend is selected.

| Global graph batch per rank | Physical target capacities |
| --- | --- |
| 1 | 8 |
| 2 | 8, 16 |
| 4 | 16, 24, 32 |
| 8 | 24, 32, 64 |

BS1 bypasses agreement only after the global graph shape has been proven.
`TOKENSPEED_VERIFY_DIAG_T4=1` restores the BS1 T4 candidate for diagnosis.
`TOKENSPEED_VERIFY_DIAG_T12_T20=1` adds diagnostic capacities at BS4/8.
`TOKENSPEED_VERIFY_DIAG_PACKED_FULL=1` adds the full-width `packed_full` diagnostic capture variant.
`TOKENSPEED_VERIFY_DENSE_BUCKETS=1` enables the dense step-`bs` capacity ladder at BS4/8.
`TOKENSPEED_VERIFY_FEEDBACK_GRAPH=1` captures the NPU online calibration feedback step in an ACLGraph.
Set these before capture, identically across ranks. `AdaptiveVerifyLayout.scatter_rows`
publishes the inverse packed-to-fixed-width row map once inside the graph so
downstream Ascend operators can share it without recomputation. Tail entries may
alias row zero in the input map; cache writers must always mask those entries
before committing.

The NPU policy uses completed feedback, reserves eight positions for each
unknown request and selects a common capacity with measured replay costs.
Use `TOKENSPEED_VERIFY_PARTIAL_FEEDBACK=1` for that reservation on DP32/TP1.
The opt-in two-node transport requires contiguous local ranks, matching
session, addresses, port and a single Gloo interface on each node.
The existing DSpark controller and native sampling graph remain separate.
