# TokenSpeed-kernel plugin system

> **Status: experimental.** The plugin contract — entry-point group name,
> `register()` signature, `KernelSpec` fields, selection priority semantics,
> and the `tokenspeed_kernel.plugins` Python API — may change without
> backwards-compatibility guarantees while the design settles. Pin to
> an exact `tokenspeed-kernel` version in your plugin's dependencies.

This subpackage lets third-party packages register kernel implementations
into the global `KernelRegistry` without modifying `tokenspeed-kernel`
itself.

## How it works

1. Your plugin package exposes a `register()` function that calls
   `tokenspeed_kernel.registry.register_kernel(...)` (or
   `KernelRegistry.get().register(...)`) for each kernel it provides.
2. Your `pyproject.toml` advertises that function under the
   `tokenspeed_kernel.plugins` entry-point group.
3. The host application (such as an engine, benchmark, or notebook) calls
   `tokenspeed_kernel.plugins.discover_plugins()` once at startup, after
   importing the built-in kernels. Discovery walks the entry-point
   group and invokes each `register()`.

Loading is **fully explicit** — importing `tokenspeed_kernel` or
`tokenspeed_kernel.plugins` does **not** trigger discovery on its own.

## Example plugin

A minimal out-of-tree package that contributes a custom decode-attention
kernel for NVIDIA Hopper.

```
my-kernels-plugin/
├── pyproject.toml
└── my_kernels_plugin/
    └── __init__.py
```

`my_kernels_plugin/__init__.py`:

```python
import torch

from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.registry import register_kernel


def register() -> None:
    """Entry point invoked by tokenspeed_kernel.plugins.discover_plugins()."""

    @register_kernel(
        "attention",
        "decode",
        solution="my_custom",
        signatures=format_signatures(
            ("q", "k_cache", "v_cache"), "dense", {torch.bfloat16}
        ),
        capability=CapabilityRequirement(
            vendors=frozenset({"nvidia"}),
            min_arch_version=ArchVersion(9, 0),
        ),
        # Built-in FlashInfer decode is priority 12 (SPECIALIZED); pick 19
        # (PLUGIN band) to win selection.
        priority=19,
    )
    def my_custom_attn_decode(q, kv_cache, page_table, seq_lens, **kwargs):
        # Kernel implementation omitted.
        raise NotImplementedError
```

`pyproject.toml`:

```toml
[project]
name = "my-kernels-plugin"
version = "0.1.0"
# Pin tightly while the plugin contract is experimental.
dependencies = ["tokenspeed-kernel==EXACT_VERSION"]

[project.entry-points."tokenspeed_kernel.plugins"]
my_plugin = "my_kernels_plugin:register"
```

Replace `EXACT_VERSION` with the TokenSpeed-kernel version that the plugin uses.

Install and load:

```bash
pip install -e ./my-kernels-plugin
```

```python
import tokenspeed_kernel
from tokenspeed_kernel.plugins import discover_plugins, list_plugins

discover_plugins()
print(list_plugins())  # -> [PluginInfo(name='my_plugin', ...)]
```

For optional or expensive implementations, publish an import reference instead
of importing the function during registration:

```python
import torch
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import register_kernel
from tokenspeed_kernel.signature import format_signatures

register_kernel(
    "attention", "decode",
    name="my_custom_attn_decode",
    solution="my_custom",
    signatures=format_signatures(
        ("q", "k_cache", "v_cache"), "dense", {torch.bfloat16}
    ),
    capability=CapabilityRequirement(
        vendors=frozenset({"nvidia"}), min_arch_version=ArchVersion(9, 0)
    ),
    priority=19,
)(ImportRef("my_kernels_plugin.attention", "my_custom_attn_decode"))
```

Use `ImportRef(...).construct(...)` for a stateful callable. The registry owns
its resolved instance, and `KernelMethod(kernel_name, "process_weights")` can
bind weight preparation to that same instance. Declaration-only diagnostics
remain available before optional execution SDKs are imported. See the
[registration lifecycle](../../../../docs/design/plugin-registration.md).

## Host-application integration

Engines and other long-running hosts call `discover_plugins()` once at startup.
Plugins can declare implementations through `ImportRef` without importing their
execution modules. Public operator facades load their built-in providers before
selection; a later built-in import preserves an external declaration overriding
the same name. Different names continue to compete by capabilities and priority.
A failed entry point restores its registry snapshot while retaining successful
import-time declarations from dependencies outside that plugin's distribution.
Owned import-time declarations become available on successful activation,
including a retry in the same interpreter.
Explicit registration calls after an import remain part of the plugin transaction.

```python
import tokenspeed_kernel  # noqa: F401
from tokenspeed_kernel.plugins import discover_plugins

discover_plugins()
```

For ad hoc use (notebooks, scripts, tests), you don't need entry
points at all — call `register_kernel(...)` directly:

```python
import torch
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.registry import register_kernel


@register_kernel(
    "gemm",
    "mm",
    solution="experiment",
    signatures=format_signatures(("a", "b"), "dense", {torch.bfloat16}),
    priority=15,
)
def my_experimental_gemm(a, b, **kwargs):
    # Kernel implementation omitted.
    raise NotImplementedError
```

## Disable plugins

You can skip plugins without uninstalling them:

```bash
TOKENSPEED_KERNEL_DISABLE_PLUGINS="my_plugin,other_plugin" python ...
```

```python
from tokenspeed_kernel.plugins import disable_plugin, discover_plugins

disable_plugin("my_plugin")
discover_plugins()
```

The names refer to entry-point names (the left-hand side of the
`[project.entry-points."tokenspeed_kernel.plugins"]` table), not
distribution names.

## Inspect plugins

```bash
python -m tokenspeed_kernel.plugins list
python -m tokenspeed_kernel.plugins info my_plugin
```

```python
from tokenspeed_kernel.plugins import list_plugins

for info in list_plugins():
    print(info.name, info.version, info.kernel_names)
```

## Selection contract

- Priority is an integer in `[0, 20)`. Higher wins. The reference
  implementation lives at `0`. Built-in optimized kernels typically sit at
  `8`–`15`; `16`–`19` is the PLUGIN band, reserved for out-of-tree plugins.
  Plugin authors who want to override a built-in should choose
  a value strictly higher than the built-in they replace.
- `discover_plugins()` walks entry points in alphabetical order by
  entry-point name. Plugin ownership follows the registration's declaring
  module; lazy host imports are excluded from `PluginInfo` counts.
- On a heuristic cache miss, `select_kernel()` warns when the top applicable
  candidates tie on `(oracle, priority)` and include a discovered plugin kernel.
  The warning reports the request, candidate sources and registration-order
  winner. When binding imports new declarations, the diagnostic uses the
  final ranking. Cache hits stay silent.
- `explain_selection()` shows each match's declaring module and the first
  failed trait check for candidates rejected at that stage, such as
  `k=7 (k_align: {4})`. A non-integer dimension reports `k=4.0 (expected
  integer)` before checking alignment. A failed joint predicate identifies
  the filter as a whole.
  `missing features` refers to the platform. `missing operator features`
  lists requested features the kernel must declare even under an override.
- A plugin whose `register()` raises does not crash discovery; discovery
  emits a `UserWarning` and other plugins continue loading.

## Failure modes

- **No discovery call → no plugin kernels.** Forgetting to call
  `discover_plugins()` is silent.
- **Stale registry.** Calling `KernelRegistry.reset()` clears registered
  kernels but leaves `_loaded_plugins` populated; re-discovery skips
  already-loaded plugins. Use `discover_plugins(force=True)` after a
  reset.
