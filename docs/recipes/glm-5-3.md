# GLM 5.3

Serve GLM-5.3 with multi-token prediction (MTP) on NVIDIA or AMD GPUs.
GLM-5.3 follows the GLM-5.2 DeepSeek Sparse Attention serving path. Its base
checkpoint includes the NextN draft layer, so MTP does not require a separate
draft checkpoint.

## Prerequisites

- Complete the [TokenSpeed environment setup](../guides/getting-started.md) and
  make the `ts` command available.
- Make the `curl` command available to verify server readiness.
- Provide eight GPUs of one supported platform.
- Make sure that you can access the checkpoint for your platform:
  `zai-org/GLM-5.3` on NVIDIA, or the
  [AMD Quark MXFP4 checkpoint](https://huggingface.co/amd/GLM-5.3-Quark-MXFP4-AttnFP8)
  on AMD.

<a id="serve-on-nvidia"></a>
<a id="serve-on-amd"></a>
## Launch the server

Select your hardware. The builder prints the launch command and the request
that verifies the server. Hardware without a command for this model is
unavailable.

<RecipeBuilder :models="['glm-5-3']" />

Both commands serve the model as `glm-5.3` and use the base checkpoint's NextN
draft layer for MTP. The readiness request returns HTTP `200 OK` after the
engine registers with the gateway. If you changed the server's port, replace
`8000` with that port.

## AMD checkpoint and sampling

On MI355X, the AMD Quark MXFP4 checkpoint stores the MLPs and experts in MXFP4
and the attention projections in block FP8. The command therefore passes
`--quantization mxfp4` and disables expert parallelism with `--ep-size 1`.

Keep `--sampling-backend triton`. Without it, AMD defaults to greedy sampling,
which ignores per-request `temperature`, `top_p`, and `top_k`.
