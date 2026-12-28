# Building Foundry for oversized shared memory

Some kernels on SM107 request more shared memory than the ordinary opt-in
limit. CUDA requires a separate [shared memory mode](https://docs.nvidia.com/cuda/archive/13.4.3/cuda-programming-guide/05-appendices/compute-capabilities.html).
Foundry 0.1.0 restores only the ordinary limit. For these workloads, build
with CUDA 13.4 or newer and the patch below. The patch checks the device
limits, enables oversized mode on the affected handles and preserves the
node's requested byte count. Requests beyond the device limit fail.

From the TokenSpeed checkout, set `FOUNDRY_SRC` to a fresh unpacked
foundry-core 0.1.0 source distribution. Use a dedicated worker environment
with the Foundry build prerequisites.

```bash
patch -d "$FOUNDRY_SRC" -p1 < tokenspeed-kernel/python/tokenspeed_kernel/thirdparty/foundry/oversized_smem.patch
python -m pip install --force-reinstall --no-build-isolation --no-deps "$FOUNDRY_SRC"
```

## Verify the worker build

Run the archive round trips in the worker environment from the TokenSpeed
checkout. The tests start fresh processes with the hook preloaded.

```bash
python -m pytest -q -rs test/runtime/execution/test_prefill_graph_archive.py \
    test/runtime/execution/test_prefill_archive_ranks.py \
    tokenspeed-kernel/test/nvidia/test_graph_archive.py
```

Check the skip reasons. The TP tests require two visible GPUs. The MNNVL
test also requires a compatible interconnect. To verify the patch itself,
run the oversized shared memory test where FlashInfer selects such a tile.
