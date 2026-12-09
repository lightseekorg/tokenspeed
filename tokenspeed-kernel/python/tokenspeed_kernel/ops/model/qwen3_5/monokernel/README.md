# Qwen3.8-27B decode monokernels

The ops of the decode monokernels for Qwen3.8-27B, a dense model of the
Qwen3.5 architecture. The design is in
[`docs/design/monokernel.md`](../../../../../../../docs/design/monokernel.md);
the op pattern, the runtime seam and the steps to add a model are in the
[Qwen4-Exp README](../../qwen4_exp/monokernel/README.md). The kernels are in
[`tokenspeed_kernel_amd/ops/gfx120x/monokernel/`](../../../../../../../tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx120x/monokernel/README.md).

| Op | Layer |
|---|---|
| `prepare_qwen3_5_delta_layer`, `qwen3_5_delta_layer_decode` | Gated DeltaNet |
| `prepare_qwen3_5_attention_layer`, `qwen3_5_attention_layer_decode` | Full attention |

- `prepare_*` returns `None` when the platform has no kernel for the layer's
  projection shapes; the kernels are compiled for Qwen3.8-27B's.
- A step serves 1 to `MAX_ROWS` requests of one token each, without
  speculation (`chain` is always 1).
- Besides the scratch buffer and the step counter, every layer of a step
  shares a zeroed uint8 workspace (`FusedDecodeLayer.workspace_bytes`), and a
  launch takes the next launch's first weight to read ahead (`warm`).

The runtime seam is `python/tokenspeed/runtime/models/qwen3_5_monokernel.py`.
