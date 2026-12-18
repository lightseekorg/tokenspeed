# GLM 5.3

Serve GLM-5.3 with multi-token prediction (MTP) on NVIDIA or AMD GPUs.
GLM-5.3 follows the GLM-5.2 DeepSeek Sparse Attention serving path. Its base
checkpoint includes the NextN draft layer, so MTP does not require a separate
draft checkpoint.

## Prerequisites

- Complete the [TokenSpeed environment setup](../guides/getting-started.md) and
  make the `ts` command available.
- Make the `curl` command available to verify server readiness.
- Provide eight GPUs of one supported NVIDIA platform, or four or eight
  MI355X GPUs.
- Make sure that you can access the checkpoint for your platform:
  `zai-org/GLM-5.3` on NVIDIA, or the
  [AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/GLM-5.3-Quark-MXFP4-AttnFP8)
  on AMD.

## Launch the server

Select your hardware. On MI355X, also select the GPU count and the concurrency
of your agentic workload. The builder prints the launch command and the request
that verifies the server. Hardware without a command for this model is
unavailable.

<RecipeBuilder :models="['glm-5-3']" />

Every command serves the model as `glm-5.3` and uses the base checkpoint's NextN
draft layer for MTP. The readiness request returns HTTP `200 OK` after the
engine registers with the gateway. If you changed the server's port, replace
`8000` with that port.

## AMD checkpoint and sampling

On MI355X, the AMD Quark MXFP4 checkpoint stores the MLPs and experts in MXFP4
and the attention projections in block FP8. TokenSpeed serves the checkpoint as
it ships, and the command disables expert parallelism with `--ep-size 1`.

The MI355X commands follow the
[InferenceX GLM-5.3 MI355X recipe](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/glm5.3/tokenspeed/mi355x-fp4/agentx)
for multi-turn agentic traffic. They serve the full 1,048,576-token context
with 8192-token prefill chunks, an FP8 KV cache, and no host KV tier
(`--disable-kvstore`). The **Agentic concurrency** option applies the rows of
the following table:

| GPUs | Concurrency | `--max-num-seqs` | MTP drafts per step | Prefill graphs up to | Prefill all-reduce |
| ---: | ---: | ---: | ---: | ---: | --- |
| 4 | 4 | 8 | 3 | 2048 tokens | INT8 |
| 4 | 8 | 16 | 3 | 2048 tokens | INT8 |
| 4 | 10 | 20 | 3 | 2048 tokens | INT8 |
| 4 | 12 | 24 | 3 | 2048 tokens | INT8 |
| 4 | 16 | 32 | 3 | 2048 tokens | INT8 |
| 8 | 1 | 2 | 5 | 8192 tokens | exact |
| 8 | 2 | 4 | 5 | 8192 tokens | exact |
| 8 | 4 | 8 | 5 | 8192 tokens | exact |

- `--max-num-seqs` is twice the concurrency, because sub-agent branches put
  more requests in flight than the session count. Decode graphs are captured
  up to it.
- On four GPUs, `--prefill-graph-max-tokens 2048` replays captured graphs for
  prefill chunks of up to 2048 tokens. With `--allreduce-quantization int8`
  and `--comm-fusion-max-num-tokens 256`, fused all-reduces of more than 256
  rows, which are prefill chunks, send INT8 codes with an FP32 scale per 32
  elements. Forwards of up to 256 rows, every decode step among them, keep the
  exact fused all-reduce.
- On eight GPUs, the defaults hold: prefill graphs up to the 8192-token chunk
  and exact all-reduces.
- `GPU_MAX_HW_QUEUES=2` gives each stream priority one hardware queue per
  compute pipe, and `HSA_USERPTR_FOR_PAGED_MEM=0` takes pinned host buffers
  from the amdgpu GTT pool instead of registering pageable memory page by
  page.

Keep `--sampling-backend triton`. Without it, AMD defaults to greedy sampling,
which ignores per-request `temperature`, `top_p`, and `top_k`.
