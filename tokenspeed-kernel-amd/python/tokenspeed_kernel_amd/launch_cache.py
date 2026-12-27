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

"""Launch a compiled kernel again without re-running Triton's argument binder.

``kernel[grid](...)`` binds every argument and re-derives its specialization
on each launch. On ROCm each tensor argument costs a Python callback
(alignment and the buffer-op 2 GB range), about 0.8 us, so a launch with six
tensors spends ~5 us of its ~13 us before the HIP launch. Eager prefill issues
thousands of launches per forward, so this is host time the GPU can wait on.

``cached_launch`` keeps, per kernel and device, a map from a launch key to the
compiled kernel that Triton's own ``run`` returned for it. The key holds
everything the specialization reads, computed without the callback: each
tensor's dtype, 16-byte alignment and whether its storage fits the 2 GB buffer
range; for every other argument, the result of Triton's own native
specializer; the constexpr values; the launch options; the compile-affecting
knobs; and the hash of a stages inspection hook, when one is installed. Equal
keys therefore imply equal Triton specializations, so a hit
launches exactly the kernel ``run`` would. A miss is the ordinary path: it
goes through ``run``, which compiles if needed and launches, and its kernel is
remembered under the key.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import torch
from tokenspeed_kernel_amd._triton import gluon, triton

knobs = triton.knobs
driver = triton.runtime.driver
JITFunction = triton.runtime.JITFunction
GluonJITFunction = gluon.GluonJITFunction
native_specialize_impl = triton._C.libtriton.native_specialize_impl

# Tensor types whose specialization the key computes inline. Triton treats any
# object with torch.Tensor in its MRO the same way; other types (such as
# TensorWrapper from triton.reinterpret) take Triton's native specializer.
_TENSOR_TYPES = frozenset({torch.Tensor, torch.nn.Parameter})
# HIPBackend.is_within_2gb compares the storage size with this bound.
_BUFFER_RANGE_BYTES = triton._C.libtriton.amd.DEFAULT_BUFFER_SIZE_BYTES
# Launch keys kept per kernel. Runtime integers enter the key only through
# their specialization class, so a kernel needs few keys; the bound guards
# against a caller passing ever-new constexpr values.
_MAX_KEYS_PER_KERNEL = 4096
# What HIPDriver.get_current_device/get_current_stream return, minus the lazy
# CUDA initialization check that torch.cuda.current_device repeats per call.
_current_device = torch._C._cuda_getDevice
_current_stream = torch._C._cuda_getCurrentRawStream


def _make_binder(fn: JITFunction) -> Callable[..., tuple[tuple, tuple]]:
    """Generate ``bind(*args, **kwargs) -> (key, values)`` for ``fn``.

    ``values`` are the bound arguments in signature order (what
    ``CompiledKernel.run`` takes); ``key`` covers what Triton's binder derives
    from them, plus the remaining keyword arguments (the launch options).
    """
    params = list(fn.signature.parameters.values())
    if any(
        p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for p in params
    ):
        raise TypeError(f"cached_launch does not support *args in {fn.fn.__name__}")
    arg_list = []
    seen_keyword_only = False
    for p in params:
        if p.kind == inspect.Parameter.KEYWORD_ONLY and not seen_keyword_only:
            arg_list.append("*")
            seen_keyword_only = True
        arg_list.append(
            p.name if p.default is inspect.Parameter.empty else f"{p.name}=_d_{p.name}"
        )
    key_parts = []
    for name, kp in zip((p.name for p in params), fn.params, strict=True):
        if kp.is_constexpr:
            key_parts.append(name)
            continue
        # A tensor's specialization is its pointer type (dtype; is_const is
        # fixed per parameter), "D" for 16-byte alignment and "S" when its
        # storage fits the buffer range. Keying on all three refines Triton's
        # key whatever the parameter's do_not_specialize flags say.
        tensor_key = (
            f"({name}.dtype, {name}.data_ptr() & 15 == 0, "
            f"{name}.untyped_storage().nbytes() <= _range)"
        )
        native_key = (
            f"_spec(_backend, {name}, {kp.is_const}, {not kp.do_not_specialize}, "
            f"{not kp.do_not_specialize_on_alignment})"
        )
        key_parts.append(
            f"({native_key} if type({name}) is int else "
            f"{tensor_key} if type({name}) in _tensor_types else {native_key})"
        )
    names = [p.name for p in params]
    source = (
        f"def bind({', '.join(arg_list + ['**options'])}):\n"
        f"    return ({', '.join(key_parts)}, tuple(options.items())), "
        f"({', '.join(names)},)\n"
    )
    namespace: dict[str, Any] = {
        f"_d_{p.name}": p.default
        for p in params
        if p.default is not inspect.Parameter.empty
    }
    namespace.update(
        _tensor_types=_TENSOR_TYPES,
        _range=_BUFFER_RANGE_BYTES,
        _spec=native_specialize_impl,
        # Specializes the arguments the key does not compute inline, as
        # Triton's binder does. Every device's HIP backend specializes alike.
        _backend=fn.device_caches[driver.active.get_current_device()][3],
    )
    exec(source, namespace)  # noqa: S102 - generated from the kernel signature
    return namespace["bind"]


def _direct_launch(kernel: Any) -> tuple | None:
    """Return the HIP launcher's constant arguments for ``kernel``, or None.

    ``HIPLauncher.__call__`` only allocates per-launch scratch before calling
    its C ``launch``; a kernel that needs no global or profile scratch can call
    ``launch`` directly. A kernel that needs scratch keeps ``kernel.run``.
    """
    launcher = kernel.run
    if (
        type(launcher) is not driver.active.launcher_cls
        or launcher.global_scratch_size
        or launcher.profile_scratch_size
    ):
        return None
    return (
        launcher.launch,
        launcher.launch_cooperative_grid,
        kernel.function,
        kernel.packed_metadata,
        launcher.warp_size,
        launcher.arg_annotations,
        launcher.kernel_signature,
    )


class _CachedLaunch:
    """Mixin over Triton's ``JITFunction.run`` keeping a launch-key cache."""

    def __init__(self, fn, **options):
        super().__init__(fn, **options)
        # Device -> (the Triton kernel cache its launch keys were filled from,
        # launch key -> (compiled kernel, _direct_launch of it)). Clearing
        # device_caches, as tests do to force compiles, gives the device a new
        # kernel cache; its next launch starts a new map, which releases the
        # kernels of the old one.
        self._launch_maps: dict[
            int, tuple[dict, dict[tuple, tuple[Any, tuple | None]]]
        ] = {}
        # Generated on the first launch, once a device is current.
        self._bind: Callable[..., tuple[tuple, tuple]] | None = None

    def __getitem__(self, grid):
        # Same as KernelInterface.__getitem__ without the hop through run().
        return lambda *args, **kwargs: self._launch(grid, args, kwargs)

    def run(self, *args, grid, warmup, **kwargs):
        if warmup:
            return super().run(*args, grid=grid, warmup=True, **kwargs)
        return self._launch(grid, args, kwargs)

    def _launch(self, grid, args, kwargs):
        # Pre-run hooks take every launch's arguments, so they stay on
        # Triton's path.
        if self.pre_run_hooks:
            return super().run(*args, grid=grid, warmup=False, **kwargs)
        bind = self._bind
        if bind is None:
            # Triton's path has initialized the device by any later launch, so
            # the hit path reads the current device without torch's lazy init.
            bind = self._bind = _make_binder(self)
        arg_key, values = bind(*args, **kwargs)
        stages_hook = knobs.runtime.add_stages_inspection_hook
        key = (
            # What JITFunction.run adds to the compile options per launch.
            kwargs.get("debug", self.debug) or knobs.runtime.debug,
            knobs.compilation.instrumentation_mode,
            knobs.compilation.fpsan_homomorphic_casts,
            # The hash JITFunction.run adds to the specialization for a stages
            # inspection hook. The hook changes the stages only inside a
            # compile, which a miss reaches through Triton's run.
            None if stages_hook is None else stages_hook()[1],
            arg_key,
        )
        device = _current_device()
        kernel_cache = self.device_caches[device][0]
        launch_map = self._launch_maps.get(device)
        if launch_map is None or launch_map[0] is not kernel_cache:
            launch_map = self._launch_maps[device] = (kernel_cache, {})
        launch_keys = launch_map[1]
        try:
            entry = launch_keys.get(key)
        except TypeError:
            # A launch option is a dict or list, such as extern_libs.
            key = _hashable(key)
            entry = launch_keys.get(key)
        if entry is None:
            kernel = super().run(*args, grid=grid, warmup=False, **kwargs)
            if kernel is not None:
                if len(launch_keys) >= _MAX_KEYS_PER_KERNEL:
                    del launch_keys[next(iter(launch_keys))]
                launch_keys[key] = (kernel, _direct_launch(kernel))
            return kernel
        kernel, direct = entry
        # JITFunction.run's check that the globals the kernel read are unchanged.
        for (name, _), (value, globals_dict) in self.used_global_vals.items():
            if globals_dict.get(name, _MISSING) != value:
                raise RuntimeError(
                    f"Global variable {name} has changed since we compiled this "
                    f"kernel, from {value} to {globals_dict.get(name)}"
                )
        if callable(grid):
            grid = grid(dict(zip(self.arg_names, values, strict=True)))
        grid_size = len(grid)
        grid_x = grid[0]
        grid_y = grid[1] if grid_size > 1 else 1
        grid_z = grid[2] if grid_size > 2 else 1
        stream = _current_stream(device)
        enter_hook = knobs.runtime.launch_enter_hook
        exit_hook = knobs.runtime.launch_exit_hook
        if enter_hook.calls or exit_hook.calls:
            metadata = kernel.launch_metadata(grid, stream, *values)
        else:
            # The C launcher skips a None hook; an empty chain is a call each.
            metadata = enter_hook = exit_hook = None
        if direct is None:
            kernel.run(
                grid_x,
                grid_y,
                grid_z,
                stream,
                kernel.function,
                kernel.packed_metadata,
                metadata,
                enter_hook,
                exit_hook,
                *values,
            )
        else:
            launch, cooperative, function, packed, warp_size, annotations, signature = (
                direct
            )
            launch(
                cooperative,
                grid_x,
                grid_y,
                grid_z,
                stream,
                function,
                None,
                None,
                packed,
                metadata,
                enter_hook,
                exit_hook,
                warp_size,
                annotations,
                signature,
                values,
            )
        return kernel


_MISSING = object()


def _hashable(value: Any) -> Any:
    """Turn the dicts and lists inside a launch key into tagged tuples."""
    if type(value) is tuple:
        return tuple(_hashable(item) for item in value)
    if type(value) is dict:
        return (dict, tuple((name, _hashable(item)) for name, item in value.items()))
    if type(value) is list:
        return (list, tuple(_hashable(item) for item in value))
    return value


class CachedLaunchJITFunction(_CachedLaunch, JITFunction):
    """A ``triton.jit`` kernel whose repeat launches skip the binder."""


class CachedLaunchGluonJITFunction(_CachedLaunch, GluonJITFunction):
    """A ``gluon.jit`` kernel whose repeat launches skip the binder."""


def cached_launch(kernel: JITFunction) -> JITFunction:
    """Rebuild a ``triton.jit`` or ``gluon.jit`` kernel with a launch-key cache.

    Use it on kernels launched eagerly on a hot path, above their jit
    decorator::

        @cached_launch
        @gluon.jit
        def my_kernel(...): ...

    The kernel keeps its name, options and Triton cache. Arguments may be
    tensors, integers, floats, booleans, None or anything else Triton's
    native specializer accepts; launch options may also be dicts or lists of
    hashable values. Under
    ``TRITON_INTERPRET`` the kernel is returned unchanged.

    Args:
        kernel: The kernel a jit decorator returned.

    Returns:
        The equivalent kernel whose launches skip the binder on a key hit.
    """
    if knobs.runtime.interpret:
        return kernel
    if type(kernel) is GluonJITFunction:
        cls = CachedLaunchGluonJITFunction
    elif type(kernel) is JITFunction:
        cls = CachedLaunchJITFunction
    else:
        raise TypeError(
            f"cached_launch expects a triton.jit or gluon.jit kernel, got {type(kernel)}"
        )
    return cls(
        kernel.fn,
        version=kernel.version,
        do_not_specialize=kernel.do_not_specialize,
        do_not_specialize_on_alignment=kernel.do_not_specialize_on_alignment,
        debug=kernel.debug,
        noinline=kernel.noinline,
        repr=kernel._repr,
        launch_metadata=kernel.launch_metadata,
    )
