# DCP4: multicast GVR scores directly to owned selection

Run from the repository root with TokenSpeed installed from this checkout,
PDL enabled, and four Blackwell GPUs with symmetric-memory multicast:

```sh
torchrun --standalone --nproc-per-node=4 tokenspeed-kernel/benchmarks/nvidia/dsa_m96/bench.py
```

Both paths start with 96 rows of BF16 logits (40,960 keys per rank) and end
with local slots and counts for the global top 2,048. The baseline uses the
existing DCP selector, float all-gather and owned selection. The experiment
multicasts pairs of scores from GVR's staged output and builds the first
radix histogram while receiving them. PDL orders local reads; remote words
use the float exchange's double buffer and all-ones sentinel.

The benchmark checks the emitted candidates against PyTorch top-k, then
compares slots and counts with the reference using those same candidates
so ties are resolved in the same order. Timings are medians over 12 alternating
rounds, using the slowest rank. They exclude MQA, query exchange and MLA.
The benchmark does not enable a new serving path.
