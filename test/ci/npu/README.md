# NPU operator CI

`ascend-npu-tests.yml` selects the `npu-operators` task and dispatches it to
`tokenspeed-npu-arm64`. The runner must be an ephemeral, non-root Linux ARM64
container with an exclusive NPU allocation. Its image supplies Python, PyYAML,
PyTorch, TorchNPU, Triton Ascend, and the matching CANN environment on `PATH`.
The workflow checks NPU availability before checking out the test source.

Runner names are assigned dynamically. No fixed runner name, host Python path,
or host-wide lock is required. Device allocation belongs to the scheduler;
do not run this entry against unreserved host devices. Tests use the kernel
packages from the checked-out commit and keep caches and reports under the
per-run work directory. Existing accuracy checks and performance reporting
remain unchanged.
