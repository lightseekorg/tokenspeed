# GLM-5.3

Serve GLM-5.3 with multi-token prediction (MTP) on NVIDIA or AMD GPUs.
GLM-5.3 follows the GLM-5.2 DeepSeek Sparse Attention serving path. Its base
checkpoint includes the NextN draft layer, so MTP does not require a separate
draft checkpoint.

## Prerequisites

- Complete the [TokenSpeed environment setup](../guides/getting-started.md) and
  make the `ts` command available.
- Provide eight GPUs of one supported NVIDIA platform, or four or eight
  MI355X GPUs.
- Make sure that you can access the checkpoint for your platform:
  `zai-org/GLM-5.3` on NVIDIA, or the
  [AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/GLM-5.3-Quark-MXFP4-AttnFP8)
  on AMD.

## Launch the server

Select your hardware. On MI355X, also select the GPU count and the concurrency
of your agentic workload.

<RecipeBuilder :models="['glm-5-3']" />

## AMD checkpoint and concurrency

On MI355X, the AMD Quark MXFP4 checkpoint stores the MLPs and experts in MXFP4
and the attention projections in block FP8. TokenSpeed serves it as it ships,
with expert parallelism disabled (`--ep-size 1`), the full 1,048,576-token
context, and no host KV tier.

The commands are [MI355X agentic configurations](models.md#mi355x-agentic-configurations) from the
[InferenceX GLM-5.3 recipe](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/glm5.3/tokenspeed/mi355x-fp4/agentx).
`--max-num-seqs` is twice the selected concurrency, because sub-agent branches
put more requests in flight than the session count. The GPU count sets the
rest:

- **Four GPUs**, for a concurrency of 4 to 16: three MTP drafts per step.
  `--prefill-graph-max-tokens 2048` replays captured graphs for prefill chunks
  of up to 2048 tokens. With `--allreduce-quantization int8` and
  `--comm-fusion-max-num-tokens 256`, fused all-reduces of more than 256 rows,
  which are prefill chunks, send INT8 codes with an FP32 scale per 32
  elements. Forwards of up to 256 rows, every decode step among them, keep the
  exact fused all-reduce.
- **Eight GPUs**, for a concurrency of 1 to 4: five MTP drafts per step, with
  the default prefill graphs up to the 8192-token chunk and exact all-reduces.
