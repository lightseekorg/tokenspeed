# GLM 5.3 Flash

Serve GLM-5.3-Flash on NVIDIA or AMD GPUs. TokenSpeed automatically configures
the GLM-5.3-Flash Kimi Delta Attention (KDA) and DeepSeek Sparse Attention
(DSA) backends and supports multi-token prediction (MTP) from the base
checkpoint. On platforms without DeepGEMM, the four-stream manifold
hyper-connections (mHC) use a portable Triton path and switch to a tiled
prefill projection above 256 tokens.

## Prerequisites

- A TokenSpeed installation with the `ts` command. For installation
  instructions, see [Getting started](../guides/getting-started.md).
- One of the following hardware and checkpoint configurations:
  - **NVIDIA**: eight GPUs and access to the `zai-org/GLM-5.3-Flash`
    checkpoint.
  - **AMD**: four MI355X GPUs and access to the
    [AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/GLM-5.3-Flash-Quark-MXFP4)
    or the `zai-org/GLM-5.3-Flash` checkpoint.
- If you plan to serve multimodal requests, `ffmpeg`. To check for it, run
  `ffmpeg -version`, which prints the installed version.

<a id="install-ffmpeg-for-multimodal-requests"></a>
## Launch the server

Select your hardware, and turn on **Multimodal requests** if you serve images,
audio, or video. On MI355X, also select the checkpoint and the concurrency of
your agentic workload. The builder prints the commands to prepare, launch, and
verify the server. Hardware without a command for this model is unavailable.

<RecipeBuilder :models="['glm-5-3-flash']" />

The NVIDIA command serves the base checkpoint with eight-way tensor
parallelism, expert parallelism, an FP8 KV cache, and MTP. The AMD commands
serve the Quark MXFP4 checkpoint or the base FP8 checkpoint with tensor
parallel size 4 and expert parallelism disabled.

## AMD checkpoint, sampling, and concurrency

The AMD Quark checkpoint mixes MXFP4 and block-FP8 layers. Its MXFP4 routed
experts run the clamped SwiGLU on the gfx950 Gluon kernel. The base
`zai-org/GLM-5.3-Flash` checkpoint serves its FP8 block-scale weights as they
ship.

Keep `--sampling-backend triton`. Without it, AMD defaults to greedy sampling,
which ignores per-request `temperature`, `top_p`, and `top_k`.

The MI355X commands follow the InferenceX GLM-5.3-Flash MI355X recipes for
multi-turn agentic traffic
([MXFP4](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/glm5.3flash/tokenspeed/mi355x-fp4/agentx),
[FP8](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/glm5.3flash/tokenspeed/mi355x-fp8/agentx)).
They serve the full 1,048,576-token context with 8192-token prefill chunks, an
FP8 KV cache, and `--gpu-memory-utilization 0.92`. The **Agentic concurrency**
option applies the rows of the following table:

| Concurrency | `--max-num-seqs` | MTP drafts per step | Mixed batches | Host KV tier (FP8 checkpoint) |
| ---: | ---: | ---: | --- | --- |
| 1 | 2 | 5 | no | none |
| 2 | 4 | 5 | no | none |
| 8 | 16 | 5 | yes | none |
| 16 | 32 | 4 | yes | none |
| 24 | 48 | 3 | yes | none |
| 32 | 64 | 3 | yes | none |
| 40 | 80 | 3 | yes | 160 GB per GPU |
| 48 | 96 | 3 | yes | 160 GB per GPU |

- `--max-num-seqs` is twice the concurrency, because sub-agent branches put
  more requests in flight than the session count. Decode graphs are captured
  up to it.
- Deeper drafting pays off while decode batches are small. As concurrency
  grows, each draft adds a verify row per request to every decode step, so the
  draft count falls from five to three.
- From a concurrency of 8, `--enable-mixed-batch` runs a prefill chunk in the
  same forward as the running requests' decode step instead of in a separate
  round that stalls them. This trades some time to first token for steadier
  decode.
- With `--enable-state-checkpoint-in-forward`, the prefill forward that
  crosses a prompt's last prefix-page boundary also writes the KDA recurrent
  state there, so a later turn that resends or extends the prompt resumes from
  it without an extra prefill round.
- The MXFP4 commands run without a host KV tier (`--disable-kvstore`). With
  the FP8 checkpoint at a concurrency of 40 or 48, `--kvstore-size 160` keeps
  evicted prefixes in 160 GB of pinned host memory per GPU, which
  `HSA_USERPTR_FOR_PAGED_MEM=0` takes from the amdgpu GTT pool.
- With **Multimodal requests** off, `--language-model-only` skips loading the
  vision encoder.

## Verify the server

The readiness request in the builder exits with status `0` when the server is
ready. To confirm that the model generates a response, send a chat completion
request. Replace `<model>` with the checkpoint ID from your launch command,
`zai-org/GLM-5.3-Flash` or `amd/GLM-5.3-Flash-Quark-MXFP4`. If you changed
`--host` or `--port`, replace the request URL:

```bash
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "<model>",
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "max_tokens": 8
  }'
```

A successful request returns a JSON response with a `choices` array that
contains the generated message.
