<a id="launching-a-server"></a>
# Launch a server

`tokenspeed serve` starts an OpenAI-compatible HTTP server. Use this guide to
start a server, confirm that it is ready, and send an inference request.

## Prerequisites

- Complete the [installation and runtime verification](getting-started.md#verify).
- Obtain access to a local model checkpoint or a Hugging Face model ID, and
  prepare the GPU resources required by that model.
- Install `curl` for the command-line verification examples.
- Make TCP port `8000` available, or replace the port throughout the examples.

<a id="minimal-launch"></a>
## Start a minimal server

This example serves `openai/gpt-oss-20b` on port `8000` with tensor parallelism
set to `1`. If you use another checkpoint, replace the model ID in both the
launch command and the API request. If you set `--served-model-name`, use that
name in the API request instead.

1. Start the server:

   ```bash
   tokenspeed serve openai/gpt-oss-20b \
     --host 0.0.0.0 \
     --port 8000 \
     --tensor-parallel-size 1
   ```

   Keep the server process running in this terminal.

2. In a second terminal, check readiness after the model loads:

   ```bash
   curl --silent --show-error --fail http://127.0.0.1:8000/readiness
   ```

   A ready server returns an HTTP `200` status code, and `curl` exits with
   status `0`. If the request fails, wait for startup to finish and inspect the
   server logs.

3. Send a chat completion request to verify inference:

   ```bash
   curl --silent --show-error --fail \
     http://127.0.0.1:8000/v1/chat/completions \
     -H 'Content-Type: application/json' \
     -d '{
       "model": "openai/gpt-oss-20b",
       "messages": [
         {"role": "user", "content": "What is 2 + 2? Reply with just the number."}
       ],
       "temperature": 0,
       "max_tokens": 32
     }'
   ```

   A successful request returns an HTTP `200` status code and a JSON response
   containing `choices[0].message.content`. The generated content confirms that
   the server loaded the model and completed an inference request.

If you changed `--host` or `--port`, replace the loopback address or port in the
verification requests. To verify from another host, replace `127.0.0.1` with the
server's reachable address.

<a id="production-launch-skeleton"></a>
## Create a production launch command

Use explicit parameters in scripts so a deployment is reproducible. This
example serves `nvidia/Kimi-K2.5-NVFP4` as `kimi-k2.5` with explicit parallelism,
quantization, parser, and backend settings. Review the
[Kimi K2.5 / K2.6 / K2.7 Code model recipe](../recipes/kimi-k2-5-k2-6.md) before adapting
these values to another checkpoint or hardware topology.

```bash
tokenspeed serve nvidia/Kimi-K2.5-NVFP4 \
  --served-model-name kimi-k2.5 \
  --host 0.0.0.0 \
  --port 8000 \
  --trust-remote-code \
  --max-model-len 262144 \
  --kv-cache-dtype fp8 \
  --quantization nvfp4 \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --chunked-prefill-size 8192 \
  --max-num-seqs 256 \
  --attention-backend trtllm_mla \
  --moe-backend flashinfer_trtllm \
  --reasoning-parser kimi_k25 \
  --tool-call-parser kimik2
```

After the server reports readiness, use `kimi-k2.5` as the `model` value in API
requests to this deployment.

<a id="cuda-work-queues"></a>
## Configure CUDA work queues

Set `CUDA_DEVICE_MAX_CONNECTIONS` in the environment before starting the server
to select the CUDA device work-queue limit. The launcher preserves explicit
values and defaults to `4` only when the variable is unset. This example starts
a server with a limit of `8`:

```bash
CUDA_DEVICE_MAX_CONNECTIONS=8 tokenspeed serve /path/to/model
```

Replace `/path/to/model` with your checkpoint path or model ID. The launcher
uses `8` for this process instead of the default value.

## Launch checklist

Review the following settings before a production launch:

- Put the model path directly after `tokenspeed serve`.
- Set `--host`, `--port`, and `--served-model-name` for the API surface.
- Pass IPv6 host arguments as bare addresses, for example `--host ::1`. The
  launcher brackets IPv6 literals in HTTP URLs (`http://[::1]:8000`), including
  URLs printed for `--metrics-host`.
- Set `--max-model-len`, `--kv-cache-dtype`, and `--gpu-memory-utilization`
  before tuning concurrency.
- Set `--tensor-parallel-size`, `--data-parallel-size`, and
  `--enable-expert-parallel` to match the hardware topology.
- Set model-family parsers such as `--reasoning-parser` and
  `--tool-call-parser` when the chat format needs them.
- Set backend choices explicitly for benchmark or production runs.

<a id="openai-compatible-client"></a>
## Send a request with the OpenAI client

This Python example sends a chat completion request to the production example's
server and prints the generated message. It uses the served model name
`kimi-k2.5`; replace that value and `base_url` if your deployment uses different
values.

```python
from openai import OpenAI

client = OpenAI(api_key="EMPTY", base_url="http://localhost:8000/v1")
response = client.chat.completions.create(
    model="kimi-k2.5",
    messages=[
        {"role": "user", "content": "Write a concise deployment checklist."}
    ],
    max_tokens=256,
)
print(response.choices[0].message.content)
```

A successful request prints the model's response. The `openai` package is
included in TokenSpeed's Python runtime dependencies.

<a id="next"></a>
## Next steps

- [Model recipes](../recipes/models.md)
- [Server parameters](../configuration/server.md)
- [Parallelism](../serving/parallelism.md)
- [Disaggregated serving](../serving/disaggregation.md)
