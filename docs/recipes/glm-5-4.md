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

GLM-5.4 doesn't support layerwise PD cache transfer. A PD prefill server must
pass `--disaggregation-layerwise-interval 0`.

MTP loads the single native draft layer from the same checkpoint and gives
it a separate full-history KV layer. This recipe drafts three tokens in a
chain and verifies them with the target in one pass. Each verification row
uses its own causal 128-token repeat window. Omit the speculative flags to
serve without MTP.

## Serve on AMD GPUs

The standard command uses all eight GPUs of one host, with attention and MoE
tensor parallelism over them. `--decode-monokernel` runs the attention front and the
MoE FFN of small decode steps as fused launches. It needs BF16 KV, attention
and MoE tensor parallelism over eight GPUs, and no expert parallelism. A launch
serves up to 16 token rows. With three draft tokens, that is four requests that
decode at the same time. Larger decode steps use the regular kernels.

The recipe has two KV cache options. Use the standard option for fewer than 16
clients that send requests at the same time. For 16 or more clients with long
shared histories, select the sharded KV option. It splits the history over the GPUs
(`--kv-parallel-size 8 --decode-context-parallel-size 8`), so that more history
fits in memory, and it keeps shared prefixes in the KV cache. Each GPU keeps the
whole window of the repeat visit. This option runs on AMD GPUs only. It does
not use `--decode-monokernel`. The server refuses to start with both, because
the fused launches read the whole history on each GPU.

With both options, a greedy answer can change with the number and the order of
the other requests, because they change the rounding. With the sharded option it
can also change with what the KV cache holds: the same request can get another
answer when it is sent again.

The sharded option runs at most 32 of the clients' requests at the same time
(`--max-num-seqs 32`). The other requests wait in the queue. The two
`--prefill-decode` flags keep decode steps between the prefill chunks, so that
a long prompt does not stop the running answers. While answers run, at most 12
decode rounds pass before the next chunk. For faster single answers, decrease
`--max-num-seqs`; new requests then wait longer when the server is full. For
more requests at the same time, increase it and add the new batch sizes to
`--cudagraph-capture-sizes`.

Keep `--sampling-backend triton` to use this recipe's selected sampler.
Omitting it selects DeepInfer on NVIDIA, and `greedy` on AMD (which ignores
per-request sampling parameters; pass `--sampling-backend triton` or
`--sampling-backend deepinfer` explicitly for sampling on AMD). The first start
compiles the kernels and takes longer than later starts. The gateway ends a
request after 1,800 seconds. For longer answers, set a higher limit with
`--request-timeout-secs`.
