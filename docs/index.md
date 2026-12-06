---
layout: home

hero:
  name: TokenSpeed
  text: LLM inference for agentic workloads
  tagline: Install, launch, configure, and operate OpenAI-compatible model serving.
  actions:
    - theme: brand
      text: Get started
      link: /guides/getting-started
    - theme: alt
      text: Choose a model recipe
      link: /recipes/models
    - theme: alt
      text: Configure the server
      link: /configuration/server

features:
  - title: Install and launch
    details: Install the runtime, verify the environment, and start an OpenAI-compatible server.
    link: /guides/getting-started
    linkText: Follow the getting started guide
  - title: Choose a model recipe
    details: Start with a launch configuration for your model family and hardware topology.
    link: /recipes/models
    linkText: Browse model recipes
  - title: Configure and scale
    details: Tune model loading, memory, backends, and parallelism for your hardware and workload.
    link: /serving/parallelism
    linkText: Plan a parallel deployment
  - title: Operate and validate
    details: Check readiness and inference, validate distributed deployments, and follow release runbooks.
    link: /serving/parallelism/validation
    linkText: Validate a deployment
---

## Launch and verify a server

Complete the [installation and runtime verification](./guides/getting-started.md#verify),
obtain access to the model checkpoint, and install `curl`. This example serves
`openai/gpt-oss-20b` on one GPU. If you use another checkpoint, replace the model
ID and choose the resources required by that model.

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
   curl --fail --silent --show-error \
     --output /dev/null \
     --write-out '%{http_code}\n' \
     http://127.0.0.1:8000/readiness
   ```

   The command prints `200` when the server is ready.

To verify inference with a chat completion request, continue with the
[server launch verification](./guides/launching.md#minimal-launch).
