<p align="center">
  <img src="https://raw.githubusercontent.com/lightseekorg/tokenspeed/main/assets/banner/tokenspeed-banner.png" alt="TokenSpeed: Tokens at the speed of light" width="100%" />
</p>

[![Publish nightly](https://github.com/lightseekorg/tokenspeed/actions/workflows/nightly-release.yml/badge.svg)](https://github.com/lightseekorg/tokenspeed/actions/workflows/nightly-release.yml)
[![TokenSpeed Documentation](https://img.shields.io/badge/TokenSpeed-Documentation-0357F5?labelColor=021039)](https://lightseek.org/tokenspeed)
[![LightSeek Blog](https://img.shields.io/badge/LightSeek-Blog-0357F5?labelColor=021039)](https://lightseek.org/blog/lightseek-tokenspeed.html)

TokenSpeed is a speed-of-light LLM inference engine designed for **agentic workloads**, with TensorRT-LLM-level performance and vLLM-level usability. The goal is to be the most performant inference engine for production agentic workloads.

Core components:

- **Scheduler**: C++ control plane and Python execution plane. Request
  lifecycle, KV cache ownership, and overlap timing are encoded as a
  finite-state machine, with safe KV resource reuse enforced by the type system at compile time.
- **Kernels**: pluggable, layered kernel system with a portable public API and
  a centralized registry including one of the fastest **MLA**
  (Multi-head Latent Attention) implementations on Blackwell for agentic workloads.
- **Entrypoint**: SMG and Dynamo drive the engine from Rust over its msgpack
  wire, with no Python on the request path.

## Differentiation

TokenSpeed takes a fundamentally different architectural approach from existing LLM inference engines. The **PyTorch Foundation highlighted these architectural differentiators** when [welcoming TokenSpeed](https://pytorch.org/blog/pytorch-ecosystem-landscape-q3-update/) to the PyTorch Ecosystem Landscape:

> TokenSpeed is an open source LLM inference engine and the first to separate the control plane from the execution plane. The control plane is implemented in C++ as a finite-state machine, using the type system to enforce safe resource management, including request lifecycles and KV cache state, at compile time rather than runtime. The execution plane is implemented in Python, enabling fast iteration and lowering the cognitive load for researchers and engineers. This architecture combines strong correctness guarantees in the core scheduling system with the development velocity of a high-level execution layer.
>
> TokenSpeed also treats kernels as a first-class, modular subsystem, separating them from the core engine through a portable public API, centralized registry and selection model, and an extensible plugin mechanism for heterogeneous accelerators.

More importantly, TokenSpeed is the **Switzerland** of open-source LLM inference engines: neutral because it's backed by the non-profit [LightSeek Foundation](https://lightseek.org/) rather than a commercial company, with **serious hardware and engineering support** from vendors such as NVIDIA and AMD.

## News

- [2026/12] [FutureTensor](https://github.com/lightseekorg/tokenspeed/tree/main/tokenspeed-futuretensor): A successor to Safetensors that loads Kimi K3.1 Pro weights up to 25× faster [[blog](https://lightseek.org/blog/lightseek-futuretensor.html)]
- [2026/12] OpenAI shares GPT-Ada Voyager kernel-optimization results for Kimi K3.1-Pro on NVIDIA GB300 NVL72 and AMD Instinct MI355X, with TokenSpeed as the MI355X baseline. [[OpenAI blog](https://openai.com/index/voyager/#kernel-optimization)]
- [2026/12] TokenSpeed sets the SOTA for GLM-5.3-Flash on AMD Instinct MI355X in InferenceX AgentX, driven by Gluon kernels [[AMD blog](https://www.amd.com/en/developer/resources/technical-articles/2026/tokenspeed-sets-the-state-of-the-art-for-glm-5-3-flash.html)]
- [2026/11] Advancing Muse Spark Open Agentic Inference on AMD Instinct MI355X GPUs with TokenSpeed [[AMD blog](https://www.amd.com/en/developer/resources/technical-articles/2026/advancing-muse-spark-open-agentic-inference-on-amd-gpus-with-tok.html)]
- [2026/11] 331 output tokens/s per GPU on AgentX: Serving Kimi K3 on GB300 with TokenSpeed (Kimi K3 Optimization on GB300 — Part II) [[blog](https://lightseek.org/blog/tokenspeed-kimi-k3-agentx.html)]
- [2026/10] [TokenSpeed MLA 2](https://github.com/lightseekorg/tokenspeed/tree/main/tokenspeed-mla#mla-2-decode-benchmarks) for [NVIDIA Vera Rubin](https://www.nvidia.com/en-us/data-center/technologies/rubin/). [[blog](https://lightseek.org/blog/tokenspeed-mla-2.html)]
- [2026/10] Advancing Kimi K3 inference on AMD Instinct MI355X GPUs with TokenSpeed. [[AMD blog](https://www.amd.com/en/developer/resources/technical-articles/2026/kimi-k3-on-amd-instinct-gpus-with-tokenspeed.html)]
- [2026/09] Kimi K3 Optimization on GB300 — Part I. [[blog](https://lightseek.org/blog/kimi-k3-optimization-gb300-part-i.html)]
- [2026/08] TokenSpeed joins the [PyTorch Ecosystem](https://pytorch.org/blog/pytorch-ecosystem-landscape-q3-update/).
- [2026/06] Deep dive into the design and optimization of TokenSpeed-Kernel. [[PyTorch blog](https://pytorch.org/blog/lightseek-tokenspeed-kernel/)]
- [2026/05] TokenSpeed hits 580 TPS on Qwen3.5-397B-A17B for agentic workloads. [[PyTorch blog](https://pytorch.org/blog/up-to-580tps-new-speed-record-of-qwen3-5-397b-a17b-on-gpu-for-agentic-workloads-with-tokenspeed/)]
- [2026/05] TokenSpeed is a **brand new** inference engine purpose-built for speed-of-light agentic workloads. [[NVIDIA AI X](https://x.com/NVIDIAAI/status/2052061195381911806)]
- [2026/05] TokenSpeed announced — a speed-of-light LLM inference engine for **agentic workloads**. [[blog](https://lightseek.org/blog/lightseek-tokenspeed.html)]

<details>
<summary>More news</summary>

- [2026/11] TokenSpeed sets the state of the art for Kimi K3.1 Pro on AMD Instinct MI355X [[blog](https://lightseek.org/blog/tokenspeed-kimi-k3-1-pro-mi355x.html)]
- [2026/11] TML Inkling 2 Small at Day 0: Serve TML Inkling with TokenSpeed [[blog](https://lightseek.org/blog/tokenspeed-inkling-2.html)]
- [2026/11] [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro#4-deployment-and-availability) at Day 0: Sparse attention on the Kimi K3 stack with TokenSpeed. [[blog](https://lightseek.org/blog/tokenspeed-kimi-k3-1.html)]
- [2026/10] [EAGLE-4](https://blog.eagle.ai/blog/introducing-eagle-4) training and serving with TorchSpec and TokenSpeed. [[blog](https://lightseek.org/blog/eagle-4.html)]
- [2026/10] Reflection's [Beam](https://developers.reflection.ai/deployment-overview) at day 0: 501B MoE serving in NVFP4 on NVIDIA GB200 with TokenSpeed. [[blog](https://lightseek.org/blog/tokenspeed-reflection-beam.html)]
- [2026/10] 685 tokens/s per user: serving Qwen3.8-Flash-Next on NVIDIA GB300 with TokenSpeed. [[blog](https://lightseek.org/blog/tokenspeed-qwen3-8-flash-next.html)]
- [2026/08] [Qwen3.8 Flash Next](https://developer.nvidia.com/blog/experiment-with-qwen3-8-flash-next-176b-model-on-nvidia-gb300-nvl72-for-agentic-coding/) at Day 0 and [GLM 5.3 Flash](https://huggingface.co/zai-org/GLM-5.3-Flash#serve-glm-53-flash-locally) at Day 0.
- [2026/08] [Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B#serving-qwen38) at Day 0: 2.4T-Scale Inference with TokenSpeed. [[blog](https://lightseek.org/blog/tokenspeed-qwen3-8.html)]
- [2026/07] [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3#5-deployment) at Day 0: Frontier Model Enablement on Leading Platforms with TokenSpeed. [[blog](https://lightseek.org/blog/tokenspeed-kimi-k3.html)]
- [2026/07] [TML Inkling](https://thinkingmachines.ai/news/introducing-inkling/) at Day 0: FP4 Inference on NVIDIA and [AMD](https://huggingface.co/lightseekorg/Inkling-MXFP4) with [TokenSpeed](https://thinkingmachines.ai/news/introducing-inkling/#inkling-availability). [[blog](https://lightseek.org/blog/tokenspeed-inkling.html)]

</details>

## Blogs and talks

For technical blogs, conference talks, and engineering articles from the LightSeek Foundation, visit the [LightSeek Blog](https://lightseek.org/blog/).

## Sponsors and partners

LightSeek's work is advanced by the support of [sponsors and partners](https://lightseek.org/sponsors) across the AI ecosystem.

## Installation

For hardware prerequisites, nightly wheels, source installation, and runtime
verification, follow the [getting started guide](https://lightseek.org/tokenspeed/guides/getting-started).

## Open research

Everyone can use, study, modify, and share TokenSpeed under the same
[MIT License](https://github.com/lightseekorg/tokenspeed/blob/main/LICENSE), regardless of affiliation.

## Citation

```bibtex
@misc{tokenspeed2026,
  author       = {{TokenSpeed Team}},
  title        = {{TokenSpeed}: A Speed-of-Light {LLM} Inference Engine},
  year         = {2026},
  howpublished = {\url{https://github.com/lightseekorg/tokenspeed}}
}
```
