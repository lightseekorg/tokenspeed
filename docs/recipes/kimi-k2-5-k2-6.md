# Kimi K2.5 / K2.6

Use this recipe to serve Kimi K2.5 or K2.6 with remote code, long context,
reasoning and tool parsers, and explicit MLA and MoE backends. You can also add
a compatible DFlash draft to Kimi K2.6.

## Prerequisites

- A working TokenSpeed installation that supports your checkpoint, quantization,
  and backend choices. For installation and setup instructions, see
  [Getting started](../guides/getting-started.md).
- Four NVIDIA GPUs of one supported platform for `--tensor-parallel-size 4`.
- Access to `nvidia/Kimi-K2.5-NVFP4` or `nvidia/Kimi-K2.6-NVFP4`, and permission
  to run the checkpoint's remote code. The commands pass `--trust-remote-code`.
- `curl` for the verification requests.

Validate exact model IDs, checkpoint formats, and backend choices against the
build you deploy.

<a id="start-the-target-model"></a>
## Launch the server

Select the model and your hardware. The builder prints the launch command and the request that verifies the
server. Hardware without a command for the selected model is unavailable.

<RecipeBuilder :models="['kimi-k2-5', 'kimi-k2-6']" />

Both commands use a 262144-token context, an FP8 KV cache, NVFP4 quantization,
expert parallelism, and the `kimi_k25` reasoning and `kimik2` tool-call
parsers. They serve the model as `kimi-k2.5` or `kimi-k2.6` on all interfaces
at TCP port `8000`.

<a id="optional-add-a-dflash-draft-to-kimi-k2-6"></a>
## Optional: Add a DFlash draft to Kimi K2.6

To enable a compatible DFlash draft model, select Kimi K2.6 and turn on
**DFlash draft** in the builder. The option keeps the target launch shape,
selects `tokenspeed_mla` for target attention and `fa4` for drafter attention,
and adds the DFlash speculative decoding options. Replace
`/path/to/kimi-k2.6-dflash` with the path to your compatible DFlash draft
model.

## DFlash2 execution and sampling behavior

Official DFlash2 checkpoints that declare `DFlash2DraftModel` use the same
`--speculative-algorithm DFLASH` launch. TokenSpeed enables their grouped
dynamic convolutions and candidate selector automatically from the draft
architecture. On GPU each convolution runs as a single fused Triton kernel.
The torch node graph stays as the CPU reference. An MLA DFlash2 draft also
writes its context KV through one stacked projection plus one fused
norm/RoPE/scatter launch, which lets that write overlap the draft forward and
accumulate as the target produces each captured layer.

Inspect the server's `INFO` logs to confirm which of those paths it selected.
The logs also explain why the server declined a path.

Draft proposals greedily follow the selector's transition-conditioned path.
Candidate selection takes each vocabulary shard's local top-k and gathers only
those, instead of gathering whole logits rows, whenever the head's shards carry
no padding or added tokens.

The target's verification step applies a request's `temperature`, `top_k`, and
`top_p`, never the proposal, so the served distribution is the target's
whatever the drafter proposed.

## Verify the server

The verification requests use `127.0.0.1` to reach the server that listens on
`0.0.0.0` at port `8000`.

1. Run the builder's readiness request. A successful request returns an HTTP
   `200 OK` status.

2. Send a chat completion request to confirm that the model generates a
   response. Replace `<served-model-name>` with `kimi-k2.5` or `kimi-k2.6`,
   matching your launch command:

   ```bash
   curl --fail http://127.0.0.1:8000/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{
       "model": "<served-model-name>",
       "messages": [
         {
           "role": "user",
           "content": "Write a concise deployment checklist."
         }
       ],
       "max_tokens": 256
     }'
   ```

   A successful request returns an HTTP `200 OK` status and a `choices` array
   containing an assistant message.
