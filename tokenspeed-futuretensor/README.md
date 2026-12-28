# FutureTensor

FutureTensor is a fast safetensors loader.

## Design acknowledgements

FutureTensor's design draws in part on:

- **[InstantTensor](https://github.com/scitix/InstantTensor)** — distributed read-once loading over NCCL, rank-0 claim scheduling, and the host-staging to device-buffer pipeline with one-sided symmetric-window transfers.
- **[Seastar](https://github.com/scylladb/seastar)** — the reactor and future/promise programming model.
