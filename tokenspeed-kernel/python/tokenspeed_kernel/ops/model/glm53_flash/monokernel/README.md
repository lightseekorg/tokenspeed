# GLM-5.3-Flash decode monokernel

This directory holds the GLM-5.3-Flash ops. The design and its invariants are
in [`docs/design/monokernel.md`](../../../../../../../docs/design/monokernel.md).
The general API, how a runtime seam calls the ops, and the steps to add a
model are in the [Qwen4-Exp ops' README](../../qwen4_exp/monokernel/README.md).
The gfx950 kernel, its stages and its exchanges are in
[`gfx950/monokernel/glm53_flash/README.md`](../../../../../../../tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/monokernel/glm53_flash/README.md).

## Operations

Every launch runs on all ranks of the TP group at once, and the ranks
exchange their attention and FFN (MoE or dense MLP) partials through the
Iris symmetric heap (`bases`).

| Op | Packs or runs |
|---|---|
| `prepare_glm53_flash_ffn(max_rows, tensors, world)` | Packs a MoE layer's FFN half (its mixes, norm, router and the MoE layer's A4W4 N16 banks with the shared expert it runs), or with `dense` a dense layer's (its mixes, norm and block-FP8 MLP), with `tail` the next layer's attention mixes and norm, and with `dsa` the next DSA layer's attention front (its projections, norms, indexer and absorbed `w_kc`). Its `refusals` name the row counts below `max_rows` the launch refuses (a DSA front on one row, where the regular indexer query's GEMV runs another tile): those steps keep the regular path. |
| `glm53_flash_ffn_outputs(layer, device)` | Allocates a launch's outputs and workspaces for the layer's `max_rows` (the expert tasks' ticket counter among them, 0 between launches), and a packed DSA front's outputs (`Glm53FlashDsaFront`). |
| `glm53_flash_ffn_decode(layer, attn_part=, residual=, post=, comb=, outputs=, tail=, dsa=, ...)` | The attention all-reduce and post, the FFN mixes and norm, the router and the routed and shared experts (a dense layer's MLP), the FFN all-reduce and the FFN post; with `tail` the next layer's attention mixes, BF16 input and its group-128 E4M3 codes; with `dsa` (`Glm53FlashDsaCaches`) the next layer's attention front: the sparse core's E4M3 query, the indexer's rotated query, head weights and key, and the layer's MLA cache rows and KPool appends. |
| `glm53_flash_ffn_compile(layer, rows, device, rank, tail)` | Compiles a row count's launch without running it, so every rank holds its binary before the first launch that waits on the others. |

The caller owns the mailbox scratch (at least each packed layer's
`scratch_pairs` int64 pairs, on the symmetric heap) and the device step
counter, which changes once per forward inside the CUDA graph.
