# Kimi-K3 model ops

`tokenspeed_kernel.ops.model.kimi_k3` holds ops specific to Kimi-K3 and
Kimi-K3.1. They are registered in the `kimi_k3` family.

## MoE layer tail

The MoE layer tail runs a decoder layer's work after its attention core, from
the o-projection to the layer output, as one persistent launch per rank. It
serves the rows of one request's decode or speculative verify step, or of
several requests' steps in one launch (`kimi_k3_moe_tail_rows` lists the row
counts a packed layer takes), with one tensor-parallel group for attention and
MoE. To use the tail, the model follows these steps:

1. Query the routed-expert bank layout while building the layers
   (`kimi_k3_moe_tail_expert_layout`). If no registration serves the model's
   shapes on this platform, the answer is `None` and the model keeps the
   regular path. Otherwise, the MoE layers store their banks in that layout
   (`moe_plan(expert_layout=...)`), and all other forwards read the same banks
   through the regular MoE kernels.
2. Prepare this rank's buffers before graph capture
   (`prepare_kimi_k3_moe_tail`). This step is collective over the group's CPU
   process group.
3. Pack each MoE layer's weights (`pack_kimi_k3_moe_tail_layer`).
4. Run each layer's tail during every decode step (`kimi_k3_moe_tail`).

The ranks exchange values inside the launch, so every rank must run the same
layers' tails in the same order: the model decides from the forward mode and the
row count alone. A layer's first launch compiles on every rank, and the ranks
meet before any of them launches.

The ops are `moe_tail_prepare`, `moe_tail_pack` and `moe_tail`. To keep the
regular path without changing other settings, set
`TOKENSPEED_KERNEL_OVERRIDE_KIMI_K3_MOE_TAIL=none`: the layout query then
returns `None`.

For the registration contract and the gfx950 kernel's sizes, numerics, and
failure behavior, see the
[AMD operations documentation](../../../../../../tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/README.md).

## KDA front

Between two MoE layer tails, a KDA layer's speculative verify reads its
merged input projection, which also writes the next layer's AttnRes block
partials. The KDA front runs both as one launch with the same results, bit for
bit. The runtime uses it in these steps:

1. Prepare this rank's buffers before graph capture
   (`prepare_kimi_k3_kda_front`). If no registration serves the model's sizes
   on this platform, the answer is `None` and the model keeps the regular
   path. The buffers persist across launches in the persistent workspace
   region, and every KDA layer's launch shares them.
2. On the tail path, where the tail applies the layer's gated output norm
   (`kimi_k3_moe_tail_applies_attn_norm`), the model hands the layer's verify
   the projection unlaunched (`KimiK3KdaInputProjection`) instead of running
   it: its output buffer, whose column views are the verify's inputs and the
   tail's gate.
3. The KDA backend asks whether one launch serves the step
   (`kimi_k3_kda_front_serves`: the rows, the verify window, the heads and
   the records' capacity). If so, it runs the front (`kimi_k3_kda_front`);
   otherwise it runs the projection on its own (`kimi_k3_kda_project`) and then
   its regular verify.

The ops are `kda_front_prepare`, `kda_front_serves` and `kda_front`. To keep
the regular path, set `TOKENSPEED_KERNEL_OVERRIDE_KIMI_K3_KDA_FRONT=none`:
`prepare_kimi_k3_kda_front` then returns `None`.
