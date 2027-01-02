# Copyright (c) 2026 by FlashInfer team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified for TokenSpeed Kimi prefill. See the adjacent NOTICE.

"""Build dynamic CuTe signatures and reuse compiled prefill stages."""

from __future__ import annotations

import dataclasses
import json
import os
from copy import copy
from typing import Any, Callable


@dataclasses.dataclass(frozen=True)
class RuntimeDimension:
    """One runtime tensor extent or stride, with a validated divisor."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Every runtime value must divide by this; it becomes the CuTe symbol's divisibility.
    divisor: int = 1

    def check(self, value):
        if value % self.divisor:
            raise ValueError(f"tensor layout must be divisible by {self.divisor}")


@dataclasses.dataclass(frozen=True)
class TensorSignature:
    """Disk identity and CuTe ABI of a tensor with runtime dimensions."""

    # NOTE: must sort field names alphabetically; each must write comment under 2 lines x 100 chars.

    # Assumed byte alignment of the tensor's base address.
    alignment: int
    # torch dtype name without the "torch." prefix; selects the CuTe element type.
    dtype: str
    # Extents; a RuntimeDimension is a runtime int32 symbol, an int is compiled in.
    shape: tuple
    # Strides; a RuntimeDimension is a runtime int64 symbol with a checked divisor.
    stride: tuple

    @classmethod
    def bind(cls, tensor, *, axes=(), strides=(), alignment=16):
        shape = list(tensor.shape)
        stride = list(tensor.stride())
        for axis in axes:
            shape[axis] = RuntimeDimension()
        for axis, divisor in strides:
            dimension = RuntimeDimension(divisor)
            dimension.check(stride[axis])
            stride[axis] = dimension
        return cls(
            dtype=str(tensor.dtype).removeprefix("torch."),
            shape=tuple(shape),
            stride=tuple(stride),
            alignment=alignment,
        )

    def argument(self):
        import cutlass
        import cutlass.cute as cute

        dtype = {
            "bfloat16": cutlass.BFloat16,
            "float16": cutlass.Float16,
            "float32": cutlass.Float32,
            "float8_e4m3fn": cutlass.Float8E4M3FN,
            "int8": cutlass.Int8,
            "int32": cutlass.Int32,
            "int64": cutlass.Int64,
            "uint8": cutlass.Uint8,
        }[self.dtype]

        def symbolic(layout, make_dim):
            return tuple(
                (
                    make_dim(divisibility=dim.divisor)
                    if isinstance(dim, RuntimeDimension)
                    else dim
                )
                for dim in layout
            )

        return cute.runtime.make_fake_tensor(
            dtype,
            symbolic(self.shape, cute.sym_int32),
            symbolic(self.stride, cute.sym_int64),
            assumed_align=self.alignment,
        )


def signature_arguments(signature):
    """Lower the same declaration used by the persistent cache into CuTe."""
    import cutlass

    def argument(spec):
        if isinstance(spec, TensorSignature):
            return spec.argument()
        if isinstance(spec, tuple):
            return tuple(argument(item) for item in spec)
        return None if spec is None else cutlass.Int32(spec)

    return tuple(argument(spec) for spec in signature)


def candidate_signature(kernel, arguments):
    """Bind the scorer's runtime tensor extents and static layout contracts."""
    kernel = copy(kernel)
    kernel.symbolic_layouts = True
    cfg = kernel.cfg
    values, table, counts, lengths, schedule, _, thresholds, scales = arguments[3:11]
    inline_decode = cfg.inline_balanced and cfg.next_n is not None
    if inline_decode:
        min_unit = cfg.stage_unroll * cfg.tile_kv
        max_keys = min(table.shape[1] * cfg.page_size, (1 << 31) - 1)
        max_units = (max_keys + min_unit - 1) // min_unit
        if arguments[12] * max_units > (1 << 31) - 1:
            raise ValueError("inline BALANCE prefix exceeds the Int32 range")
    kernel.single_request_schedule = (
        inline_decode
        and schedule is not None
        and (schedule.ndim == 1 or schedule.ndim == 2 and schedule.shape[1] == 1)
        and schedule.shape[0] == 1
    )
    if cfg.global_pooled and (
        len(values.shape) != 2
        or values.shape[1] < 8
        or counts.shape != (values.shape[0], 2)
        or values.stride(0) % 2
    ):
        raise ValueError("global pooled publication requires headers and paired counts")

    def rows(tensor):
        return TensorSignature.bind(tensor, axes=(0,))

    def workspace(tensor):
        # Contiguous prefill stages into max_chunk_size buffers. The live
        # query and KV bounds arrive separately from these physical extents.
        return (
            TensorSignature.bind(tensor)
            if cfg.contiguous_kv and getattr(kernel, "capacity_staged", True)
            else rows(tensor)
        )

    def metadata(tensor):
        if tensor is None:
            return None
        if isinstance(tensor, tuple):
            return tuple(metadata(item) for item in tensor)
        return workspace(tensor)

    written_schedule = (
        schedule is not None and cfg.schedule_has_sentinel and not cfg.inline_balanced
    )
    scale_layout = (
        None
        if scales is None
        else TensorSignature.bind(
            scales,
            axes=(scales.ndim - 1,),
            strides=((0, 1),) if scales.ndim == 2 else (),
        )
    )
    signature = (
        rows(arguments[0]),
        workspace(arguments[1]),
        workspace(arguments[2]),
        # Arena and page-table row strides are fixed for the deployment.
        workspace(values),
        workspace(table),
        workspace(counts),
        workspace(lengths),
        TensorSignature.bind(schedule) if written_schedule else metadata(schedule),
        metadata(arguments[8]),
        metadata(thresholds),
        scale_layout,
        *arguments[11:],
    )
    return kernel, signature


def metadata_signature(kernel, arguments):
    """Declare runtime METADATA layouts and launch scalars."""
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_decode import (
        BalancedCandidateSchedule,
        DecodeMetadata,
        DecodeMetadataSchedule,
    )

    if not isinstance(
        kernel,
        (DecodeMetadata, BalancedCandidateSchedule, DecodeMetadataSchedule),
    ):
        return kernel, None

    def bind(operand):
        import torch

        if isinstance(operand, tuple):
            return tuple(bind(item) for item in operand)
        return (
            TensorSignature.bind(operand, axes=(0,))
            if isinstance(operand, torch.Tensor)
            else operand
        )

    return kernel, tuple(bind(operand) for operand in arguments)


def ptxas_register_flags(kernel):
    cap = getattr(kernel, "ptxas_max_registers", None)
    if getattr(kernel, "ptxas_override_directives", False):
        # PTX launch bounds otherwise take precedence over maxrregcount.
        return f' --ptxas-options="--maxrregcount={cap} --override-directive-values"'
    return f" --ptxas-options=--maxrregcount={cap}" if cap is not None else ""


def _compile_spec(kernel: Any, arguments: tuple) -> tuple:
    """Static entry, configuration and tensor layouts without device addresses.

    Scalar arguments are runtime parameters, never compile-time constants.
    Store the scorer configuration and its chosen schedule tactic separately
    from the runtime operand descriptors.
    """
    import torch

    owner = getattr(kernel, "__self__", kernel)
    entry = getattr(getattr(kernel, "__func__", None), "__name__", "__call__")
    if hasattr(owner, "compile_spec"):
        config = (owner.compile_spec, owner.num_sms)
    elif getattr(owner, "single_request_schedule", False):
        config = (owner.cfg, owner.num_sms, "single_request_schedule")
    elif hasattr(owner, "cfg"):
        config = (
            (owner.cfg.cache_fields(), owner.num_sms)
            if hasattr(owner.cfg, "cache_fields")
            else (owner.cfg, owner.num_sms)
        )
    else:
        config = tuple(sorted(vars(owner).items()))

    def layout(argument):
        if isinstance(argument, TensorSignature):
            return argument
        if isinstance(argument, torch.Tensor):
            return (
                str(argument.dtype),
                tuple(argument.shape),
                tuple(argument.stride()),
                16,
            )
        if isinstance(argument, tuple):
            return tuple(layout(item) for item in argument)
        return type(argument)

    return (
        (type(owner).__module__, type(owner).__qualname__, entry),
        config,
        tuple(layout(argument) for argument in arguments),
    )


_live_kernels = {}


def compile_or_load(
    kernel: Any,
    arguments: tuple,
    options: str,
    arch: str,
    compile_fn: Callable[[], Any],
) -> Any:
    """Reuse compiled stages without retaining input tensors or streams."""
    from tokenspeed_kernel.thirdparty.flashinfer.throwaway_topk._vendor.prims_ts.attn_score_utils import (
        iket_compiler_opt,
    )

    def encode(value):
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return (
                type(value).__module__,
                type(value).__qualname__,
                {
                    field.name: getattr(value, field.name)
                    for field in dataclasses.fields(value)
                    if field.repr
                },
            )
        return str(value)

    spec = json.dumps(_compile_spec(kernel, arguments), default=encode, sort_keys=True)
    key = (
        arch,
        options,
        iket_compiler_opt(),
        os.environ.get("TOKENSPEED_PRIMS_TS_DEBUG_CHECKS"),
        spec,
    )
    if key not in _live_kernels:
        _live_kernels[key] = compile_fn()
    return _live_kernels[key]
