# Kimi K3

This recipe serves `moonshotai/Kimi-K3` on NVIDIA or AMD GPUs. Kimi K3
combines a MoonViT vision encoder with a hybrid KDA (linear-attention) and
NoPE-MLA (full-attention) decoder and a DeepSeek-V3-style latent MoE.

For other deployments, see the following pages:

- Hopper MXFP4 serving with pipeline prefill, attention-DP decode, DeepEP,
  and DSpark: [Kimi K3 on Hopper](../guides/kimi-k3-hopper-pd.md).
- Attention-DP serving with independently sharded QKV, output projections,
  and shared experts:
  [Kimi K3 DP with TP subgroups](../serving/parallelism.md#tensor-parallel-subgroups-within-dp).

## Before you begin

- Install TokenSpeed. For instructions, see
  [Getting started](../guides/getting-started.md).
- Get access to `moonshotai/Kimi-K3`. The SMG packages pinned by TokenSpeed
  resolve this checkpoint directly.
- Use eight B300 GPUs on NVIDIA, or one node with eight MI350X or MI355X
  (gfx950) GPUs on AMD.
- On NVIDIA, install `flash-linear-attention` for the KDA layers in the same
  Python environment as TokenSpeed. The builder prints the installation
  command.

## Launch the server

Select your hardware, a configuration, and the features you need.

<RecipeBuilder :models="['kimi-k3']" />

`ts serve` selects the `kimi_k3` reasoning and tool-call parsers. Explicit
parser flags override them.

## Serve on NVIDIA GPUs

The NVIDIA command uses expert parallelism (recommended) and serves the model
as `kimi-k3`. For plain TP8, turn off **Expert parallelism**, which drops
`--ep-size 8`.

- **MoE**: The fused MoE path needs Blackwell. On other NVIDIA GPUs, use
  `--moe-backend triton`.
- **Attention**: The default `tokenspeed_mla` backend uses an FP8 KV cache and
  supports Blackwell. On Hopper, select `--attention-backend flashmla` or
  `mla` with `--kv-cache-dtype bfloat16`.

### Use the CuTe-DSL dense GEMM backend

On Blackwell, **CuTe-DSL dense GEMM** adds
`--dense-gemm-backend trtllm_cutedsl`. It runs the block-FP8 attention
projections on TRT-LLM CuTe-DSL: the KDA fused QKV, gates, and output, and the
MLA fused QKV-a and gate, Q-b, and output.

- With `auto`, compatible GEMMs prefer CuTe-DSL above 16 rows and FlashInfer
  at 16 rows or fewer. The row count is the GEMM's, not the request
  concurrency. Explicit `trtllm_cutedsl` also selects CuTe-DSL for fewer rows.
- The option applies to standard 128x128 block-FP8 dense linears in any
  model. BF16 and NVFP4 linears, MXFP8, per-tensor FP8, specialized grouped
  projections, and routed experts are unchanged.
- The backend keeps the checkpoint's FP8 values and FP32 block scales, but
  doesn't guarantee bitwise equality with other GEMMs. Validate model accuracy
  on your workload.
- The backend requires CuTe-DSL with TVM-FFI support, BF16 outputs, and
  aligned local weight dimensions. Unsupported selected linears fail instead
  of falling back.

## Serve on AMD GPUs

All AMD commands run on eight MI350X or MI355X (gfx950) GPUs. Select the
configuration that fits your workload:

- **EAGLE3 draft**: TP8 with expert parallelism disabled, the configuration of
  the per-commit MI35x 50K-input/500-output performance job. Compared with the
  TP8/EP8 command, it cuts prefill latency enough to improve end-to-end latency
  at a concurrency of 16, despite a higher per-token decode latency.
  - `--attention-backend gluon --drafter-attention-backend gluon` requires
    Gluon MLA kernels for both the target and its MLA drafter, and fails at
    startup if the GPU, dtype, or attention shape has none. `--attention-backend mla --drafter-attention-backend mla` lets
    TokenSpeed select the MLA kernels.
  - `--disable-prefill-graph` skips prefill CUDA graphs, which would run out
    of memory at this memory fraction. Speculative decoding runs on the decode
    graphs.
- **No draft (TP8/EP8)**: Automatic MoE selection uses the Gluon SiTU
  kernels.
- **Gluon Petit MegaMoE**: Attention DP8 and EP8 with MXFP4 expert weights.

## Configure speculative decoding

Review the following constraints when you add a DSpark or DFlash2 draft:

- **Cache dtype**: The target and draft MLA caches follow `--kv-cache-dtype`:
  `fp8` selects FP8, and `auto` and `bfloat16` select BF16.
- **DSpark attention**: DSpark proposal blocks use non-causal MLA draft
  attention on the `mla` or `trtllm_mla` draft backend. Under KV parallelism
  (`--kv-parallel-size` above 1), the draft backend must support DCP decode
  and non-causal block attention on your device and cache dtype.
- **DFlash2 attention**: A DFlash2 draft declares `sliding_attention` layers,
  so it needs `--drafter-attention-backend mla`, which applies per-layer
  sliding windows.
- **Verify window**: An eight-token verify window uses seven DSpark draft
  queries. The anchor query predicts the first draft through the Markov head,
  so don't pad the window with an unused mask row.
- **Target features**: The target passes the draft its completed-layer prefix
  stream before the AttnRes mix and final norm, matching the DSpark
  checkpoint's training. A draft trained on the pre-norm AttnRes mixture must
  declare `"aux_hidden_stream": "attn_res"` in its configuration. A draft fed
  the wrong stream raises no error and shows only a lower acceptance rate, so
  the server logs the choice at startup.
- **Feature normalization**: A draft whose configuration sets
  `"fc_norm": true` must ship one `fc_norm.N.weight` per target tap. A
  mismatch between the flag and the weights fails the load.

## Configure multimodal serving

- The vision encoder has 12 attention heads. For eight-way text TP, use
  `--mm-encoder-tp-mode data` so each rank runs the vision encoder at TP1 on a
  different whole image.
- Preserve the checkpoint's `media_proc_cfg.in_patch_limit=65536`. Falling
  back to K2.5's 16,384-patch default reduces OCR resolution.

## Tune prefix-cache reuse

KDA recurrent-state pages register for prefix-cache reuse only when a prefill
chunk ends exactly on a cache-page boundary. The engine floors
`--chunked-prefill-size` to the page grain automatically and logs a warning
when it does. The page grain depends on the memory budget, such as 1,472
tokens at a 32K context and 1,536 at 1M, so don't tune the chunk size against
a fixed page size. Prefix hits are page-granular.
