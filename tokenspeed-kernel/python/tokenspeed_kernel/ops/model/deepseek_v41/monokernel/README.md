# DeepSeek V4.1 decode monokernels

This directory holds the DeepSeek V4.1 ops. The design and its invariants are
in [`docs/design/monokernel.md`](../../../../../../../docs/design/monokernel.md).
The general API, how a runtime seam calls the ops, and the steps to add a
model are in the [Qwen4-Exp ops' README](../../qwen4_exp/monokernel/README.md).
The gfx950 kernel, its stages and its placement are in
[`gfx950/monokernel/deepseek_v41/README.md`](../../../../../../../tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/deepseek_v41/README.md).

## The ops

Every launch runs on all ranks of the TP group at once, and the ranks
exchange the attention output's and the MoE output's partials through the
Iris symmetric heap (`bases`).

| Op | Packs or runs |
|---|---|
| `prepare_deepseek_v41_ffn(max_rows=, tensors=, world=)`, `deepseek_v41_ffn_decode(layer, *, attn_part, residual, ...)` | A decoder layer's FFN half for the token rows of a decode step: the attention all-reduce, the attention sublayer's mHC post, the FFN sublayer's mixes and norm, the router, the shared and routed experts and the MoE all-reduce. |
| `deepseek_v41_ffn_compile(layer, rows, device, rank)` | Compiles a row count's launch without running it, so every rank holds its binaries before the first launch that waits on the others. |

The caller owns the mailbox scratch (at least each packed layer's
`scratch_pairs` int64 pairs, on the symmetric heap) and the device step
counter, which changes once per forward inside the CUDA graph.
