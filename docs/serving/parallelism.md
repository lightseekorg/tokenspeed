# Parallelism

Choose a parallel layout, configure model-specific deployments, and validate
the resulting server with the following pages.

## Quick start

- [Start with tensor parallelism](parallelism/quick-start.md)

## Split parallelism

- [Configure split parallelism](parallelism/split-parallelism.md)

<a id="decode-side-tp-layouts-under-attention-dp"></a>
- [Decode-side TP layouts under attention DP](parallelism/split-parallelism.md#decode-side-tp-layouts-under-attention-dp)

<a id="pinning-a-request-to-an-attention-dp-rank"></a>
- [Pin a request to an attention-DP rank](parallelism/split-parallelism.md#pin-a-request-to-an-attention-dp-rank)

<a id="full-replicas-under-attention-dp"></a>
- [Full replicas under attention DP](parallelism/split-parallelism.md#full-replicas-under-attention-dp)

## MoE deployments

- [Configure MoE deployments](parallelism/moe.md)

<a id="mixed-moe-tp-and-ep"></a>
- [Mixed MoE TP and EP](parallelism/moe.md#mixed-moe-tp-and-ep)

<a id="kimi-k3-attention-dp-with-moe-ep"></a>
- [Kimi-K3 attention DP with MoE EP](parallelism/moe.md#kimi-k3-attention-dp-with-moe-ep)

<a id="tensor-parallel-subgroups-within-dp"></a>
- [Tensor-parallel subgroups within DP](parallelism/moe.md#tensor-parallel-subgroups-within-dp)

<a id="dep16-example-with-tp4-subgroups"></a>
- [DEP16 example with TP4 subgroups](parallelism/moe.md#dep16-example-with-tp4-subgroups)

<a id="deepep-all-to-all"></a>
- [DeepEP all-to-all](parallelism/moe.md#deepep-all-to-all)

<a id="expert-placement"></a>
<a id="static-expert-placement-with-redundant-experts"></a>
- [Static expert placement with redundant experts](parallelism/expert-placement.md#static-expert-placement-with-redundant-experts)

<a id="deepseek-v41-with-dspark"></a>
<a id="deepseek-v4-1-with-dspark"></a>
- [DeepSeek V4.1 with DSpark](parallelism/expert-placement.md#deepseek-v41-with-dspark)

<a id="dynamic-expert-rebalancing"></a>
- [Dynamic expert rebalancing](parallelism/expert-placement.md#dynamic-expert-rebalancing)

<a id="distributed-expert-weight-storage"></a>
- [Store expert weights across prefill workers](parallelism/expert-weight-sharing.md)

## KV parallelism

- [Configure KV parallelism](parallelism/kv-parallelism.md)

## Query context parallelism on the prefill role

- [Configure query context parallelism on the prefill role](parallelism/query-context-parallelism.md)

## Multi-node

- [Deploy parallelism across multiple nodes](parallelism/multi-node.md)

<a id="under-a-launcher"></a>
- [Launch under Slurm](parallelism/multi-node.md#launch-under-slurm)

<a id="stopping"></a>
- [Stop every node](parallelism/multi-node.md#stop-every-node)

## Emulating rank 0 on one GPU

- [Emulate rank 0 on one GPU](parallelism/emulation.md)

## Plugin registration at startup

- [Plugin registration at startup](parallelism/startup-plugins.md)

## Runtime notes

- [Parallelism runtime notes](parallelism/runtime-notes.md)

## Validation

- [Validate a parallel deployment](parallelism/validation.md)
