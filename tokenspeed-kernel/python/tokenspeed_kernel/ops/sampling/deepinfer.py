# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


"""Bind the DeepInfer sampler before graph capture, through the kernel registry."""

from dataclasses import replace
from functools import partial

import torch
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.selection import KernelPlan, SelectedKernel
from tokenspeed_kernel.signature import (
    dense_tensor_format,
    format_signature,
    format_signatures,
)

for _solution, _module, _capability in (
    (
        "cute_dsl",
        "tokenspeed_kernel.thirdparty.cute_dsl.deepinfer.sampling",
        CapabilityRequirement(
            vendors=frozenset({"nvidia"}),
            min_arch_version=ArchVersion(9, 0),
            max_arch_version=ArchVersion(10, 7),
        ),
    ),
    (
        "triton",
        "tokenspeed_kernel.thirdparty.deepinfer.triton.sampling",
        CapabilityRequirement(vendors=frozenset({"amd", "ascend"})),
    ),
):
    register_kernel(
        "sampling",
        "deepinfer_sample",
        name=f"{_solution}_deepinfer_sample",
        solution=_solution,
        capability=_capability,
        signatures=format_signatures("logits", "dense", {torch.float32}),
        features={"batch_invariant", "cuda_graph"},
        priority=Priority.PERFORMANT,
    )(ImportRef(_module, f"{_solution}_deepinfer_sample"))


def plan_deepinfer(
    device: torch.device,
    vocab: int,
    width: int,
    *,
    max_rows: int | None = None,
) -> KernelPlan:
    """Select and prepare DeepInfer's ordinary and speculative samplers.

    Args:
        device: Device holding all sampling inputs and the immutable math table.
        vocab: Positive, static full vocabulary width.
        width: Positive, static verification width, including the bonus row.
        max_rows: Optional upper bound on rows per launch (for example
            ``max_bs * width``), validated against backend launch limits at
            construction time when supplied.

    Returns:
        A plan whose kernel returns int32 token IDs, FP32 filtered probabilities,
        and optional bool acceptance. Its inputs are contiguous FP32 logits,
        temperatures and TopP, int32 TopK, int64 seeds and logical positions;
        optional keyword-only draft_probs, draft_ids and verify are supplied
        together. eos_token_id is required; max_gaps optionally supplies Min-P
        bounds. The full tensor and numerical contract is in sampling/README.md.

    Construct the plan inside the memory saver's CPU-backed runtime_states
    region: it owns the immutable 768-byte Triton exponential table. No device
    table is cached globally. CuTe compilation stores code and fake tensors only.
    """
    if vocab <= 0 or width <= 0:
        raise ValueError("DeepInfer vocabulary and verification width must be positive")
    if max_rows is not None and max_rows <= 0:
        raise ValueError("DeepInfer max_rows must be positive")
    if device.type not in ("cuda", "npu"):
        raise ValueError("DeepInfer requires a supported NVIDIA, AMD or Ascend device")
    plan = KernelPlan.select(
        "sampling",
        "deepinfer_sample",
        format_signature(logits=dense_tensor_format(torch.float32)),
        features=frozenset({"batch_invariant", "cuda_graph"}),
        static_traits={},
        variable_traits=frozenset(),
        declared_traits=frozenset(),
        solution=None,
        ignore_layout=False,
    )
    if plan.spec.solution == "cute_dsl":
        from tokenspeed_kernel.thirdparty.cute_dsl.deepinfer.sampling import (
            compile_sampling,
        )

        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        compile_sampling(index, vocab, False)
        if width > 1:
            compile_sampling(index, vocab, True)
    else:
        from tokenspeed_kernel.thirdparty.deepinfer.triton._math import (
            EXP2_COEFFICIENTS,
        )
        from tokenspeed_kernel.thirdparty.deepinfer.triton.sampling import (
            _MAX_CORE_DIM,
        )

        if device.type == "npu" and max_rows is not None and max_rows > _MAX_CORE_DIM:
            raise ValueError(
                f"Ascend DeepInfer supports at most {_MAX_CORE_DIM} rows per launch; "
                f"got max_rows={max_rows}"
            )
        table = torch.tensor(EXP2_COEFFICIENTS, device=device, dtype=torch.int32)
        run = partial(plan.kernel.impl, table=table)
        plan = replace(plan, kernel=SelectedKernel(plan.kernel.name, run))
    return plan
