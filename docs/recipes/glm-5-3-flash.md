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
    [AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/GLM-5.3-Flash-Quark-MXFP4).
- If you plan to serve multimodal requests, `ffmpeg`. To check for it, run
  `ffmpeg -version`, which prints the installed version.

<a id="optional-install-ffmpeg-for-multimodal-requests"></a>
<a id="install-ffmpeg-for-multimodal-requests"></a>
<a id="serve-on-nvidia"></a>
<a id="serve-on-amd-mi350x-or-mi355x"></a>
## Launch the server

Select your hardware, and turn on **Multimodal requests** if you serve images,
audio, or video. The builder prints the commands to prepare, launch, and
verify the server. Hardware without a command for this model is unavailable.

<RecipeBuilder :models="['glm-5-3-flash']" />

The NVIDIA command serves the base checkpoint with eight-way tensor
parallelism, expert parallelism, an FP8 KV cache, and MTP. The AMD command
serves the Quark MXFP4 checkpoint with tensor parallel size 4 and expert
parallelism disabled.

## AMD checkpoint, sampling, and cache budget

The AMD checkpoint mixes MXFP4 and block-FP8 layers. Its MXFP4 routed experts
run the clamped SwiGLU on the gfx950 Gluon kernel.

Keep `--sampling-backend triton`. Without it, AMD defaults to greedy sampling,
which ignores per-request `temperature`, `top_p`, and `top_k`.

`--max-total-tokens 1048576` holds sixteen concurrent 50K-token requests in the
KV cache on four GPUs. A 524288-token budget queues some of them.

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
