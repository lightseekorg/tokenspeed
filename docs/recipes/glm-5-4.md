# GLM-5.4

This recipe serves the native MXFP8 checkpoint with BF16 KV on four B300 GPUs,
or on eight MI355X or MI350X GPUs. It covers text input only. Pass
`--language-model-only` to skip loading the vision tower.

The two loop visits share weights but keep separate KV. The second visit
attends to its own causal window and the first visit's sparse selection.
The second visit uses sparse decode for the saved history of decode and verify
rows. It uses sparse prefill for the saved history of extend rows and for the window.

## Launch the server

<RecipeBuilder :models="['glm-5-4']" />

Requests name the model by the path or ID that the server was started with.

The model always reasons. `reasoning_effort` accepts `low` and `high`. The other
values that the gateway accepts, or no value, select the maximum effort.

The B300 recipe runs one attention replica per GPU and shards the routed
experts across all four GPUs (DP4, EP4, TP1). DeepGEMM MegaMoE runs the
routed experts for both the target and the native MTP draft. FlashInfer
uses pre-packed MXFP8 linear weight scales and runs the target's shared
expert locally on each GPU. For FP8 KV, use `--kv-cache-dtype fp8_e4m3`.

The KV cache keeps the full history of the physical layers and, separately, a
128-token sliding window for the repeat visit. Prefix reuse requires both the
full history and the repeat visit's retained window at the match boundary.
MTP loads the single native draft layer from the same checkpoint and gives
it a separate full-history KV layer. This recipe drafts three tokens in a
chain and verifies them with the target in one pass. Each verification row
uses its own causal 128-token repeat window. Omit the speculative flags to
serve without MTP.

## Serve on AMD GPUs

The command uses all eight GPUs of one host, with attention and MoE tensor
parallelism over them. `--decode-monokernel` runs the attention front and the
MoE FFN of small decode steps as fused launches. It needs BF16 KV, attention
and MoE tensor parallelism over eight GPUs, and no expert parallelism. A launch
serves up to 16 token rows. With three draft tokens, that is four requests that
decode at the same time. Larger decode steps use the regular kernels.

Do not set `--kv-parallel-size`. The server refuses to start with sharded KV,
because the second visit reads the whole history.

Keep `--sampling-backend triton`. Without it, AMD uses greedy sampling and
ignores `temperature` and `top_p`. The first start compiles the kernels and
takes longer than later starts.
