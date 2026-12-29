# Weight loading benchmark

Run one driver per node from the repository root. Each driver starts a fresh
`ts serve` process for each format, reads the existing `weights.target` spans and
stops its server after all ranks finish loading. The driver reports the slowest
rank per launch, including model construction and weight postprocessing. It
does not measure time to first request or check model outputs.

Use a TokenSpeed build supporting the requested formats. For Mooncake, preload
the checkpoint once into a running Store and keep the Store alive across runs.
All nodes need the same checkpoint and access to the manifest. Measure preload
separately. For example, with `MODEL` set to the checkpoint directory and
`STORE` to the master address, run `python3 -m futuretensor.mooncake "$MODEL"
--master "$STORE"` before the benchmark.

## Slurm example

Set `HEAD` to the first node's address, `RESULTS` to a new output directory
and `MODEL` to the same checkpoint on every node. The two ports must be free.
Pass model-specific server options after `--`. The driver supplies the topology
and load format. Use a single application per allocation to avoid interference.

```bash
export HEAD MODEL RESULTS
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --kill-on-bad-exit=1 \
  bash -c 'python3 -m test.weight_loading_benchmark.benchmark \
    --model "$MODEL" --output "$RESULTS" --rounds 3 \
    --nnodes 2 --node-rank "$SLURM_PROCID" --nprocs-per-node 4 \
    --rendezvous "$HEAD:29500" --formats safetensors futuretensor mooncake \
    -- --dist-init-addr "$HEAD:29501" --attn-tp-size 8 \
    --enforce-eager --disable-prefill-graph --disable-autotune'
```

The first format rotates each round. Node zero writes `results.json` with
per-rank seconds in global rank order and the mean, median, minimum and maximum
of the launch times per format. Every rank must report the expected backend in
`FUTURETENSOR_LOAD`, `URING` for `futuretensor` and `MOONCAKE` for `mooncake`.
Cache state can change across launches. The benchmark does not flush caches
or restart the Store.

## Kimi K3.1 Pro

`kimi_k31.sh` uses the decode layouts from the
[InferenceX AgentX recipes](https://github.com/SemiAnalysisAI/InferenceX/tree/main/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/kimik3.1/tokenspeed/gb300-fp4/agentx).
It runs the target model alone, without a draft model or prefill service.
Use four GPUs per node and a preloaded checkpoint. Keep the same head node
for every step. Run the following inside an allocation of at least 12 nodes.

```bash
export HEAD MODEL RESULTS
for nodes in 2 4 6 8 12; do
  srun --nodes="$nodes" --ntasks="$nodes" --ntasks-per-node=1 --gres=gpu:4 \
    --kill-on-bad-exit=1 test/weight_loading_benchmark/kimi_k31.sh || exit 1
done
```

For slower storage, set `TIMEOUT_SECONDS` on all nodes to override the
default 1,200-second benchmark timeout. This sets the local weight loading
deadline and the timeout for each Gloo collective. The server has its own
startup timeout.
