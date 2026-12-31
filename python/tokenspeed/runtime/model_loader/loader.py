# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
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


# ruff: noqa: SIM117
import collections
import dataclasses
import glob
import importlib.util
import json
import os
import struct
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

import psutil
import torch
import yaml
from tokenspeed_kernel.platform import current_platform
from torch import nn

from tokenspeed.runtime import model_hub
from tokenspeed.runtime.configs.device_config import DeviceConfig
from tokenspeed.runtime.configs.load_config import LoadConfig, LoadFormat
from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.distributed.process_group_manager import process_group_manager
from tokenspeed.runtime.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from tokenspeed.runtime.model_loader.utils import (
    get_model_architecture,
    set_default_torch_dtype,
)
from tokenspeed.runtime.model_loader.weight_utils import (
    SAFE_WEIGHTS_INDEX_NAME,
    CheckpointRowShard,
    download_safetensors_index_file_from_hf,
    download_weights_from_hf,
    filter_duplicate_safetensors_files,
    filter_files_not_needed_for_inference,
    filter_safetensors_files_by_weight_names,
    get_quant_config,
    initialize_dummy_integer_weights,
    initialize_dummy_weights,
    non_unit_kv_scale_message,
    np_cache_weights_iterator,
    pt_weights_iterator,
    runai_streamer_weights_iterator,
    safetensors_filtered_weights_iterator,
    safetensors_tensor_shapes,
    safetensors_weights_iterator,
    split_kv_cache_scales,
)
from tokenspeed.runtime.models.extensible import ExtensibleLM
from tokenspeed.runtime.utils import get_colorful_logger, is_pin_memory_available


@contextmanager
def device_loading_context(
    module: torch.nn.Module, target_device: torch.device
) -> Generator[torch.nn.Module]:
    if target_device.type == "cpu":
        # If target is CPU, no need to move anything
        yield module
        return

    original_device_states: dict[str, torch.device] = {}

    # Store original device states and move parameters to GPU if they're on CPU.
    # A ``host_resident`` parameter lives in host memory by design (an
    # offloaded or mapped PLE table that kernels read in place); staging it
    # through the device would copy it twice and strand a device segment.
    for name, p in module.named_parameters():
        if p.device.type == "cpu" and not getattr(p, "host_resident", False):
            original_device_states[name] = p.device
            p.data = p.data.to(target_device)
        # Parameters already on target device are not touched

    try:
        yield module

    finally:
        # Restore parameters to their original devices, ignoring new parameters
        pin_memory = is_pin_memory_available()
        for name, p in module.named_parameters():
            if name in original_device_states:
                original_device: torch.device = original_device_states[name]
                if original_device.type == "cpu":
                    # `torch.empty_like` does not support `pin_memory` argument
                    cpu_data = torch.empty_strided(
                        size=p.data.size(),
                        stride=p.data.stride(),
                        dtype=p.data.dtype,
                        layout=p.data.layout,
                        device="cpu",
                        pin_memory=pin_memory,
                    )
                    cpu_data.copy_(p.data)
                    p.data = cpu_data
                else:
                    p.data = p.data.to(original_device)
        # New parameters or parameters already on target device are untouched


def run_post_load_hooks(model: nn.Module, target_device: torch.device) -> None:
    """Run each module's post-load hooks once: its quant method's
    ``process_weights_after_loading``, then its own.

    Hooks repack, quantize or shuffle the loaded weights for the selected
    kernels; ``post_load_transformed_modules`` must recognise every hook run
    here. Modules are visited in ``named_modules`` order, and a module's
    children are read only after its hooks return, so a hook that takes over
    a submodule's weights detaches the submodule and its hooks never run
    (``MoEBlock`` fusing its shared expert into the routed launch). Parameters
    are moved to ``target_device`` for the hooks (``device_loading_context``).
    """
    for _, module in model.named_modules():
        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None:
            with device_loading_context(module, target_device):
                quant_method.process_weights_after_loading(module)
        process_method = getattr(module, "process_weights_after_loading", None)
        if process_method is not None:
            with device_loading_context(module, target_device):
                module.process_weights_after_loading(module)


from tokenspeed.runtime.utils.startup_timing import startup_phase

logger = get_colorful_logger(__name__)


def _get_quantization_config(
    model_config: ModelConfig, load_config: LoadConfig
) -> QuantizationConfig | None:
    """Get the quantization config."""
    if model_config.quantization is not None:
        quant_config = get_quant_config(model_config, load_config)
        platform = current_platform()
        capability = platform.arch_version.major * 10 + platform.arch_version.minor
        if capability < quant_config.get_min_capability():
            raise ValueError(
                f"The quantization method {model_config.quantization} "
                "is not supported for the current GPU. "
                f"Minimum capability: {quant_config.get_min_capability()}. "
                f"Current capability: {capability}."
            )
        supported_dtypes = quant_config.get_supported_act_dtypes()
        if model_config.dtype not in supported_dtypes:
            raise ValueError(
                f"{model_config.dtype} is not supported for quantization "
                f"method {model_config.quantization}. Supported dtypes: "
                f"{supported_dtypes}"
            )
        return quant_config
    return None


def _initialize_model(
    model_config: ModelConfig,
    load_config: LoadConfig,
) -> nn.Module:
    """Initialize a model with the given configurations."""
    model_class, _ = get_model_architecture(model_config)
    quant_config = _get_quantization_config(model_config, load_config)
    if quant_config is not None:
        replacements = getattr(model_class, "quant_module_name_replacements", None)
        if replacements:
            quant_config.apply_checkpoint_name_replacements(replacements)
    mapping = model_config.mapping
    if mapping.moe_weight_sharing_size is not None and not model_config.is_draft_worker:
        from tokenspeed.runtime.layers.moe.peer_weights import PeerWeightOwner

        if not issubclass(model_class, PeerWeightOwner):
            raise ValueError(
                "This model does not implement peer expert-weight ownership"
            )
        # PeerWeightOwner is a method-only protocol used with issubclass.
        # Its optional class flag must be a literal opt-in, not a descriptor.
        if mapping.uses_shared_expert_decode_ep and (
            getattr(model_class, "supports_owner_aligned_ep_decode", False) is not True
        ):
            raise ValueError(
                "DWDP prefill with EP decode requires a model that reads resident "
                "expert shards during decode"
            )
    if (
        mapping.dense_weight_sharing_size is not None
        and not model_config.is_draft_worker
    ):
        from tokenspeed.runtime.layers.dense.peer_weights import DensePeerWeightOwner

        if not issubclass(model_class, DensePeerWeightOwner):
            raise ValueError("This model does not declare dense peer-weight bindings")
    # Profiles opt into runtime policy; VLM wrappers also receive encoder settings.
    extra_kwargs: dict = {}
    if model_config.runtime_config is not None:
        extra_kwargs["runtime_config"] = model_config.runtime_config
    if model_config.is_multimodal:
        extra_kwargs["is_multimodal_active"] = model_config.is_multimodal_active
        extra_kwargs["mm_attention_backend"] = model_config.mm_attention_backend
    profile = model_config.model_profile
    if profile is not None and profile.create_model_kwargs is not None:
        model_kwargs = profile.create_model_kwargs(model_config, load_config)
        conflicts = extra_kwargs.keys() & model_kwargs.keys()
        if conflicts:
            raise ValueError(
                f"Model constructor arguments already supplied: {sorted(conflicts)}"
            )
        extra_kwargs.update(model_kwargs)
    return model_class(
        config=model_config.hf_config,
        mapping=mapping,
        quant_config=quant_config,
        **extra_kwargs,
    )


@runtime_checkable
class CheckpointFileSelection(Protocol):
    """A model whose safetensors files are independent of the target index.

    ``checkpoint_weight_files`` lists exact basenames, without glob patterns.
    Missing files are errors, not permission to load a different checkpoint.
    """

    checkpoint_weight_files: tuple[str, ...]


@runtime_checkable
class CheckpointRowSelection(Protocol):
    """A model that loads selected checkpoint matrices as row shards.

    Keys are on-disk checkpoint tensor names, including any prefix aliases
    (such as ``model.``) that a checkpoint may use. Under FutureTensor formats,
    the loader streams rows in ``[shard.start, shard.end)``, passes each part
    to ``shard.copy_rows(part, local_start)`` with ``local_start`` relative to
    ``shard.start``, and yields ``(name, shard.parameter)`` once every row has
    been written. The model's ``load_weights`` must recognize that parameter by
    identity and must also define ``checkpoint_weight_name_filter`` excluding
    these tables so non-row loaders skip them.
    """

    def checkpoint_row_shards(self) -> dict[str, CheckpointRowShard]: ...


@runtime_checkable
class CheckpointShapeProvider(Protocol):
    """A loader retaining canonical shapes from its selected checkpoint files."""

    @property
    def checkpoint_shapes(self) -> dict[str, tuple[int, ...]]:
        """Source shapes, including an empty snapshot when no headers exist."""
        ...


@runtime_checkable
class KVCacheScaleLoader(Protocol):
    """A model that puts its checkpoint's KV-cache scales on its attention layers."""

    def load_kv_cache_scales(self, scales: dict[str, torch.Tensor]) -> None:
        """Hand each scale (keyed by checkpoint name) to its layer, skipping
        only names that belong to another model; raise on any other name."""


def _load_kv_cache_scales(model: nn.Module, scales: dict[str, torch.Tensor]) -> None:
    """Startup is the only time a model takes KV-cache scales other than one;
    weight updates drop them (``record_non_unit_kv_scales``)."""
    if not isinstance(model, KVCacheScaleLoader):
        raise ValueError(
            f"{type(model).__name__}: "
            + non_unit_kv_scale_message(
                [f"{name}={t.flatten()[:4].tolist()}" for name, t in scales.items()]
            )
        )
    model.load_kv_cache_scales(scales)


@dataclasses.dataclass(frozen=True)
class LoadedCheckpointSource:
    """One resolved checkpoint and its explicitly selected shards, if any."""

    path: str
    weight_names: tuple[str, ...] | None = None


class BaseModelLoader(ABC):
    """Base class for model loaders."""

    def __init__(self, load_config: LoadConfig) -> None:
        self.load_config = load_config
        self.checkpoint_sources: list[LoadedCheckpointSource] = []

    @abstractmethod
    def download_model(self, model_config: ModelConfig) -> None:
        """Download a model so that it can be immediately loaded."""
        raise NotImplementedError

    @abstractmethod
    def load_model(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:
        """Load a model with the given configurations."""
        raise NotImplementedError


@dataclasses.dataclass(frozen=True, kw_only=True)
class _PreparedWeights:
    """A weight stream and the selected local files supplying its metadata."""

    weights: Generator[tuple[str, torch.Tensor], None, None]
    safetensors_files: tuple[str, ...]
    prefix: str
    shapes_reader: Callable[[], dict[str, tuple[int, ...]]] | None = None

    def read_shapes(self) -> dict[str, tuple[int, ...]]:
        """Read canonical shapes only when the caller needs a snapshot."""
        shapes = (
            self.shapes_reader()
            if self.shapes_reader is not None
            else safetensors_tensor_shapes(list(self.safetensors_files))
        )
        return {self.prefix + name: shape for name, shape in shapes.items()}


_FUTURETENSOR_FORMATS = (LoadFormat.FUTURETENSOR, LoadFormat.MOONCAKE)
_FUTURETENSOR_DEVICE_TYPES = ("cuda", "npu")
_MIN_FUTURETENSOR_NCCL_VERSION = (2, 29, 0)
_FUTURETENSOR_MAX_HOST_STAGING_BYTES = 40 << 30
_MAX_SAFETENSORS_HEADER_BYTES = 128 * 1024 * 1024


def validate_futuretensor_environment(
    load_format: LoadFormat,
    *,
    device: torch.device | None,
    collective: bool,
) -> None:
    """Fail fast on unsupported device, missing FutureTensor, or old NCCL/RCCL.

    Multi-rank loading on an Ascend NPU shares reads through ACLSHMEM instead
    of NCCL/RCCL host RMA, so it requires the cann-shmem package.
    """
    if device is not None and device.type not in _FUTURETENSOR_DEVICE_TYPES:
        raise ValueError(
            f"--load-format {load_format.value} requires CUDA (or ROCm/HIP) or an "
            f"Ascend NPU, got device {str(device)!r}"
        )
    try:
        import futuretensor  # noqa: F401

        if load_format == LoadFormat.MOONCAKE:
            from futuretensor import MooncakeBackend  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            f"--load-format {load_format.value} requires the futuretensor>=1.0.1 "
            "package (install with `pip install 'futuretensor>=1.0.1'`)."
        ) from exc
    if collective and device is not None and device.type == "npu":
        if importlib.util.find_spec("shmem") is None:
            raise ImportError(
                f"--load-format {load_format.value} multi-rank loading on an Ascend "
                "NPU requires the cann-shmem package (install with "
                "`pip install cann-shmem`)."
            )
    elif (
        collective
        and torch.cuda.is_available()
        and torch.distributed.is_nccl_available()
    ):
        nccl_version = tuple(torch.cuda.nccl.version())
        if nccl_version < _MIN_FUTURETENSOR_NCCL_VERSION:
            found = ".".join(map(str, nccl_version))
            raise ValueError(
                f"--load-format {load_format.value} multi-rank loading requires "
                f"NCCL or RCCL 2.29 or newer (host RMA API), found {found}"
            )


def _futuretensor_device_type() -> str:
    """Return the type of the accelerator FutureTensor loads onto.

    torch_npu pairs a PyTorch built without CUDA or ROCm with ``torch.npu``.
    Platform detection is not used here: it needs a visible device, and this
    also runs where the load itself is replaced, as in unit tests.
    """
    if hasattr(torch, "npu") and not (torch.version.cuda or torch.version.hip):
        return "npu"
    return "cuda"


def _cgroup_v2_available_memory() -> int | None:
    """Return remaining cgroup v2 memory headroom in bytes, or None if unlimited."""
    try:
        cgroup_path = None
        for line in Path("/proc/self/cgroup").read_text(encoding="ascii").splitlines():
            if line.startswith("0::"):
                cgroup_path = line[3:].lstrip("/")
                break
        if cgroup_path is None:
            return None
        root = Path("/sys/fs/cgroup")
        current = root / cgroup_path if cgroup_path else root
        available: int | None = None
        while True:
            max_file = current / "memory.max"
            cur_file = current / "memory.current"
            if max_file.is_file() and cur_file.is_file():
                raw_max = max_file.read_text(encoding="ascii").strip()
                if raw_max != "max":
                    limit = int(raw_max)
                    usage = int(cur_file.read_text(encoding="ascii").strip())
                    headroom = max(limit - usage, 0)
                    available = (
                        headroom if available is None else min(available, headroom)
                    )
            if current == root:
                break
            current = current.parent
        return available
    except (OSError, ValueError):
        return None


def _futuretensor_local_limits(
    files: list[str],
    *,
    load_format: LoadFormat,
    selected_names: set[str] | None,
    row_ranges: dict[str, tuple[int, int]],
    local_ranks: int,
) -> tuple[Any, int, int]:
    """Choose backend, host staging, and I/O depth when local ranks load without a group."""
    page_size = os.sysconf("SC_PAGE_SIZE")
    largest_span = page_size
    total_staging = 0
    for path in files:
        try:
            with open(path, "rb") as handle:
                (header_len,) = struct.unpack("<Q", handle.read(8))
                if header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                    raise ValueError(f"header claims {header_len} bytes")
                header = json.loads(handle.read(header_len))
            if not isinstance(header, dict):
                raise ValueError("header is not a JSON object")
            data_start = 8 + header_len
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                if selected_names is not None and name not in selected_names:
                    continue
                begin, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                size = end - begin
                if size <= 0:
                    continue
                span = (data_start + begin) % page_size + size
                if name in row_ranges:
                    # FutureTensor splits tables at whole rows before staging.
                    from futuretensor._runtime.loading import ROW_RANGE_PART_SIZE

                    row_bytes = size // meta["shape"][0]
                    span = min(
                        span, max(ROW_RANGE_PART_SIZE, row_bytes) + page_size - 1
                    )
                largest_span = max(largest_span, span)
                total_staging += -(-span // page_size) * page_size
        except (OSError, ValueError, LookupError, TypeError, struct.error):
            safetensors_tensor_shapes(files)
            raise

    smallest_staging = -(-largest_span // page_size) * page_size
    avail_host = int(psutil.virtual_memory().available)
    cgroup_avail = _cgroup_v2_available_memory()
    if cgroup_avail is not None:
        avail_host = min(avail_host, cgroup_avail)
    per_rank_cap = (
        min(_FUTURETENSOR_MAX_HOST_STAGING_BYTES, avail_host // 2)
        // local_ranks
        // page_size
        * page_size
    )
    desired_staging = min(per_rank_cap, max(total_staging, page_size))
    staging_buffer_size = max(smallest_staging, desired_staging)

    selected_backend: Any = None
    uses_mmap = False
    cached_or_in_memory = False
    if load_format == LoadFormat.FUTURETENSOR:
        import futuretensor._C as ft_c
        from futuretensor import Backend

        in_memory = all(ft_c.is_file_in_memory(path) for path in files)
        cached_bytes, total_bytes, on_block = ft_c.page_cache_bytes(files)
        in_page_cache = (
            total_bytes > 0 and cached_bytes >= (0.5 if on_block else 1.0) * total_bytes
        )
        cached_or_in_memory = in_memory or in_page_cache
        uses_mmap = cached_or_in_memory or bool(ft_c.uring_unavailable_reason())
        selected_backend = Backend.MMAP if uses_mmap else Backend.URING

    if uses_mmap:
        affinity_cpus = len(os.sched_getaffinity(0))
        if os.environ.get("TOKENSPEED_WORKER_DEDICATED_CPUS") == "1":
            allow_cpus = max(affinity_cpus, 1)
        else:
            allow_cpus = max(affinity_cpus // local_ranks, 1)
        reader_cpus = allow_cpus * 2 // 3 if cached_or_in_memory else allow_cpus
        io_depth = max(min(32, allow_cpus - 4, reader_cpus), 1)
    else:
        io_depth = max(512 // local_ranks, 3)
    return selected_backend, staging_buffer_size, io_depth


def _prepend_weight_prefix(
    prefix: str,
    weights_iterator: Generator[tuple[str, torch.Tensor], None, None],
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Yield ``(prefix + name, tensor)`` and close the underlying stream on exit."""
    try:
        for name, tensor in weights_iterator:
            yield prefix + name, tensor
    finally:
        close = getattr(weights_iterator, "close", None)
        if callable(close):
            close()


def futuretensor_weights_iterator(
    directory: str,
    files: list[str],
    *,
    load_format: LoadFormat,
    weight_name_filter: Callable[[str], bool] | None,
    process_group: torch.distributed.ProcessGroup | None,
    local_world_size: int,
    on_shapes: Callable[[dict[str, tuple[int, ...]]], None] | None,
    row_shards: dict[str, CheckpointRowShard],
    on_row_write: Callable[[str], None] | None = None,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    if row_shards and weight_name_filter is None:
        raise ValueError("futuretensor row_shards requires a weight_name_filter")
    if not files:
        if on_shapes is not None:
            on_shapes({})
        return

    device_type = _futuretensor_device_type()
    # torch.npu mirrors the torch.cuda calls made below.
    accelerator = torch.npu if device_type == "npu" else torch.cuda
    validate_futuretensor_environment(
        load_format,
        device=torch.device(device_type),
        collective=process_group is not None,
    )
    from futuretensor import safe_open

    row_ranges = {}
    tensor_filter: list[str] | None = None
    selected_names: set[str] | None = None
    if weight_name_filter is not None:
        all_shapes: dict[str, tuple[int, ...]] = {}
        matched_files: list[str] = []
        tensor_filter = []
        selected_names = set()
        # FutureTensor treats each filter as a glob, even for exact names.
        for path in files:
            file_shapes = safetensors_tensor_shapes([path])
            all_shapes.update(file_shapes)
            matched = [name for name in file_shapes if weight_name_filter(name)]
            for name in file_shapes.keys() & row_shards.keys():
                shard = row_shards[name]
                if file_shapes[name] != (shard.global_rows, shard.parameter.shape[1]):
                    raise ValueError(
                        f"Unexpected checkpoint shape for {name}: {file_shapes[name]}"
                    )
                row_ranges[name] = (shard.start, shard.end)
                matched.append(name)
            if matched:
                matched_files.append(path)
                selected_names.update(matched)
                tensor_filter.extend(glob.escape(name) for name in matched)
        if on_shapes is not None:
            on_shapes(all_shapes)
        if not matched_files:
            return
        files = matched_files

    selected_backend: Any = None
    staging_buffer_size: int | None = None
    io_depth: int | None = None
    if process_group is None and local_world_size > 1:
        selected_backend, staging_buffer_size, io_depth = _futuretensor_local_limits(
            files,
            load_format=load_format,
            selected_names=selected_names,
            row_ranges=row_ranges,
            local_ranks=local_world_size,
        )

    backend = nullcontext()
    if load_format == LoadFormat.MOONCAKE:
        from futuretensor import MooncakeBackend

        backend = MooncakeBackend.for_checkpoint(directory)

    part: torch.Tensor | None = None
    try:
        with backend as reader:
            try:
                stream = safe_open(
                    files,
                    device=torch.device(device_type, accelerator.current_device()),
                    process_group=process_group,
                    backend=selected_backend if reader is None else reader,
                    tensor_filter=tensor_filter,
                    row_ranges=row_ranges,
                    staging_buffer_size=staging_buffer_size,
                    io_depth=io_depth,
                )
            except (ValueError, OSError, RuntimeError):
                # Preserve the loader's diagnostic for malformed or truncated shards.
                safetensors_tensor_shapes(files)
                raise
            with stream as weights:
                if on_shapes is not None and weight_name_filter is None:
                    on_shapes(weights.checkpoint_shapes())
                if not row_ranges:
                    yield from weights.tensors()
                    return
                received = {name: [] for name in row_ranges}
                for name, first, part in weights.parts():
                    if name not in row_ranges:
                        yield name, part
                        part = None
                        continue
                    shard = row_shards[name]
                    stop = first + part.shape[0]
                    if not shard.start <= first < stop <= shard.end:
                        raise ValueError(
                            f"Invalid checkpoint rows for {name}: [{first}, {stop})"
                        )
                    shard.copy_rows(part, first - shard.start)
                    part = None
                    if on_row_write is not None:
                        on_row_write(name)
                    received[name].append((first, stop))

                # Parts can arrive out of order. Report each completed parameter
                # once, including shards with no rows on this rank.
                for name, spans in received.items():
                    shard = row_shards[name]
                    cursor = shard.start
                    for first, stop in sorted(spans):
                        if first != cursor:
                            raise ValueError(
                                f"Missing or overlapping checkpoint rows for {name}"
                            )
                        cursor = stop
                    if cursor != shard.end:
                        raise ValueError(f"Incomplete checkpoint rows for {name}")
                    yield name, shard.parameter
    finally:
        part = None
        if accelerator.is_available():
            accelerator.empty_cache()


class DefaultModelLoader(BaseModelLoader):
    """Model loader that can load different file types from disk."""

    @dataclasses.dataclass
    class Source:
        """A source for weights."""

        model_or_path: str
        """The model ID or path."""

        revision: str | None
        """The optional model revision."""

        weight_files: tuple[str, ...] | None
        """Exact safetensors basenames, or normal format/index discovery."""

        prefix: str = ""
        """A prefix to prepend to all weights."""

        fall_back_to_pt: bool = True
        """Whether .pt weights can be used."""

        primary: bool = False
        """Whether this source is the model's primary checkpoint."""

        row_shards: dict[str, CheckpointRowShard] = dataclasses.field(
            default_factory=dict
        )
        """Per-tensor row shards streamed into local parameters by FutureTensor."""

    def __init__(self, load_config: LoadConfig) -> None:
        super().__init__(load_config)
        self.checkpoint_shapes: dict[str, tuple[int, ...]] = {}
        self.rank_local_reload: bool = False
        if load_config.model_loader_extra_config:
            raise ValueError(
                f"Model loader extra config is not supported for "
                f"load format {load_config.load_format}"
            )

    def _maybe_download_from_modelscope(
        self, model: str, revision: str | None
    ) -> str | None:
        """Download model from ModelScope hub if TOKENSPEED_USE_MODELSCOPE is True.

        Returns the path to the downloaded model, or None if the model is not
        downloaded from ModelScope."""
        from tokenspeed.runtime.utils.env import envs

        if envs.TOKENSPEED_USE_MODELSCOPE.is_set():
            # download model from ModelScope hub,
            # lazy import so that modelscope is not required for normal use.
            from modelscope.hub.snapshot_download import snapshot_download

            if not os.path.exists(model):
                model_path = snapshot_download(
                    model_id=model,
                    cache_dir=self.load_config.download_dir,
                    local_files_only=model_hub.is_offline(),
                    revision=revision,
                    ignore_file_pattern=self.load_config.ignore_patterns,
                )
            else:
                model_path = model
            return model_path
        return None

    # Inside weights.read_copy: separates locating or downloading the
    # checkpoint from reading it.
    @startup_phase("weights.prepare")
    def _prepare_weights(
        self,
        model_name_or_path: str,
        revision: str | None,
        fall_back_to_pt: bool,
        weight_files: tuple[str, ...] | None,
    ) -> tuple[str, list[str], bool]:
        """Prepare weights for the model.

        If the model is not local, it will be downloaded."""
        from tokenspeed.runtime.model_loader.object_store import is_object_store_uri

        if is_object_store_uri(model_name_or_path):
            raise ValueError(
                f"Object-store URI {model_name_or_path!r} requires "
                f"--load-format runai_streamer, not {self.load_config.load_format!r}"
            )
        model_name_or_path = (
            self._maybe_download_from_modelscope(model_name_or_path, revision)
            or model_name_or_path
        )

        is_local = os.path.isdir(model_name_or_path)
        load_format = self.load_config.load_format
        if weight_files is not None:
            if load_format not in (
                LoadFormat.AUTO,
                LoadFormat.SAFETENSORS,
                *_FUTURETENSOR_FORMATS,
                LoadFormat.RUNAI_STREAMER,
            ):
                raise ValueError(
                    "Explicit checkpoint files require safetensors loading"
                )
            hf_folder = (
                model_name_or_path
                if is_local
                else download_weights_from_hf(
                    model_name_or_path,
                    self.load_config.download_dir,
                    list(weight_files),
                    revision,
                    ignore_patterns=self.load_config.ignore_patterns,
                )
            )
            files = [os.path.join(hf_folder, name) for name in weight_files]
            for path in files:
                if not os.path.isfile(path):
                    raise FileNotFoundError(
                        f"Required checkpoint file is missing: {path}"
                    )
            # These files can intentionally be absent from the target's index.
            return hf_folder, files, True

        use_safetensors = False
        index_file = SAFE_WEIGHTS_INDEX_NAME
        # Some quantized models use .pt files for storing the weights.
        if load_format == LoadFormat.AUTO:
            allow_patterns = ["*.safetensors", "*.bin"]
        elif load_format in (
            LoadFormat.SAFETENSORS,
            *_FUTURETENSOR_FORMATS,
            LoadFormat.RUNAI_STREAMER,
        ):
            use_safetensors = True
            allow_patterns = ["*.safetensors"]
        elif load_format == LoadFormat.MISTRAL:
            use_safetensors = True
            allow_patterns = ["consolidated*.safetensors"]
            index_file = "consolidated.safetensors.index.json"
        elif load_format == LoadFormat.PT:
            allow_patterns = ["*.pt"]
        elif load_format == LoadFormat.NPCACHE:
            allow_patterns = ["*.bin"]
        else:
            raise ValueError(f"Unknown load_format: {load_format}")

        if fall_back_to_pt and load_format not in _FUTURETENSOR_FORMATS:
            allow_patterns += ["*.pt"]

        if not is_local:
            hf_folder = download_weights_from_hf(
                model_name_or_path,
                self.load_config.download_dir,
                allow_patterns,
                revision,
                ignore_patterns=self.load_config.ignore_patterns,
            )
        else:
            hf_folder = model_name_or_path

        hf_weights_files: list[str] = []
        for pattern in allow_patterns:
            hf_weights_files += glob.glob(os.path.join(hf_folder, pattern))
            if len(hf_weights_files) > 0:
                if pattern == "*.safetensors":
                    use_safetensors = True
                break

        if use_safetensors:
            # For models like Mistral-7B-Instruct-v0.3
            # there are both sharded safetensors files and a consolidated
            # safetensors file. Using both breaks.
            # Here, we download the `model.safetensors.index.json` and filter
            # any files not found in the index.
            if not is_local:
                download_safetensors_index_file_from_hf(
                    model_name_or_path,
                    index_file,
                    self.load_config.download_dir,
                    revision,
                )
            hf_weights_files = filter_duplicate_safetensors_files(
                hf_weights_files, hf_folder, index_file
            )
        else:
            hf_weights_files = filter_files_not_needed_for_inference(hf_weights_files)

        if len(hf_weights_files) == 0:
            raise RuntimeError(
                f"Cannot find any model weights with `{model_name_or_path}`"
            )

        return hf_folder, hf_weights_files, use_safetensors

    def _get_weights_iterator(
        self,
        source: "Source",
        weight_name_filter: Callable[[str], bool] | None,
        checkpoint_load_group: tuple[int, ...] | None,
        mapping: Mapping,
        *,
        prefetch_run_dir: str | None = None,
        capture_shapes: bool = False,
        on_row_write: Callable[[str], None] | None = None,
    ) -> _PreparedWeights:
        """Prepare the weight stream and its selected metadata files based on the load format.

        When ``weight_name_filter`` is given, safetensors shards whose index
        entries contain no accepted weight name are skipped entirely (not
        read or prefetched). The predicate sees names as yielded to the
        consumer, i.e. with ``source.prefix`` applied. Prefetch shares reads
        only among local ranks in ``checkpoint_load_group`` when one is
        declared: pipeline stages can consume different checkpoint subsets.
        """
        hf_folder, hf_weights_files, use_safetensors = self._prepare_weights(
            source.model_or_path,
            source.revision,
            source.fall_back_to_pt,
            source.weight_files,
        )
        self.checkpoint_sources.append(LoadedCheckpointSource(hf_folder))
        hf_weights_files.sort()
        # Filtered models can consume different shard lists on different ranks.
        # Keep their independent prefetch rather than assign reads to absent peers.
        node_start = mapping.node_rank * mapping.nprocs_per_node
        node_local_ranks = tuple(
            rank
            for rank in range(node_start, node_start + mapping.nprocs_per_node)
            if checkpoint_load_group is None or rank in checkpoint_load_group
        )
        local_rank, local_world_size = 0, 1
        if use_safetensors and weight_name_filter is None:
            local_rank = node_local_ranks.index(mapping.rank)
            local_world_size = len(node_local_ranks)
        if use_safetensors and weight_name_filter is not None:
            index_file = (
                "consolidated.safetensors.index.json"
                if self.load_config.load_format == LoadFormat.MISTRAL
                else SAFE_WEIGHTS_INDEX_NAME
            )
            hf_weights_files = filter_safetensors_files_by_weight_names(
                hf_weights_files,
                hf_folder,
                index_file,
                lambda name: name in source.row_shards
                or weight_name_filter(source.prefix + name),
            )
        shapes_reader: Callable[[], dict[str, tuple[int, ...]]] | None = None
        if self.load_config.load_format in _FUTURETENSOR_FORMATS:
            # Only a shared checkpoint at startup may enter a collective read plan.
            group = None
            if (
                source.primary
                and not self.rank_local_reload
                and mapping.world_size > 1
                and weight_name_filter is None
                and source.weight_files is None
                and checkpoint_load_group in (None, mapping.world_group)
            ):
                group = process_group_manager.get_device_process_group(
                    mapping.world_group
                )
            captured_shapes: dict[str, tuple[int, ...]] | None = None
            on_shapes: Callable[[dict[str, tuple[int, ...]]], None] | None = None
            if capture_shapes:

                def record_shapes(shapes: dict[str, tuple[int, ...]]) -> None:
                    nonlocal captured_shapes
                    captured_shapes = shapes

                def read_futuretensor_shapes() -> dict[str, tuple[int, ...]]:
                    if captured_shapes is None:
                        raise RuntimeError(
                            "FutureTensor checkpoint shapes are only available "
                            "after the weight stream opens"
                        )
                    return captured_shapes

                on_shapes = record_shapes
                shapes_reader = read_futuretensor_shapes
            weights_iterator = futuretensor_weights_iterator(
                hf_folder,
                hf_weights_files,
                load_format=self.load_config.load_format,
                weight_name_filter=(
                    (lambda name: weight_name_filter(source.prefix + name))
                    if weight_name_filter is not None
                    else None
                ),
                process_group=group,
                local_world_size=max(len(node_local_ranks), 1),
                on_shapes=on_shapes,
                row_shards=source.row_shards,
                on_row_write=(
                    (lambda name: on_row_write(source.prefix + name))
                    if on_row_write is not None
                    else None
                ),
            )
        elif self.load_config.load_format == LoadFormat.NPCACHE:
            # Currently np_cache only support *.bin checkpoints
            if use_safetensors:
                raise ValueError("np_cache only supports PyTorch checkpoint shards.")
            weights_iterator = np_cache_weights_iterator(
                source.model_or_path,
                self.load_config.download_dir,
                hf_folder,
                hf_weights_files,
            )
        elif use_safetensors and weight_name_filter is not None:
            weights_iterator = safetensors_filtered_weights_iterator(
                hf_weights_files,
                lambda name: weight_name_filter(source.prefix + name),
                prefetch=self.load_config.weight_loader_prefetch_checkpoints,
                prefetch_num_threads=self.load_config.weight_loader_prefetch_num_threads,
                prefetch_run_dir=prefetch_run_dir,
                local_rank=local_rank,
                local_world_size=local_world_size,
            )
        elif use_safetensors:
            weights_iterator = safetensors_weights_iterator(
                hf_weights_files,
                prefetch=self.load_config.weight_loader_prefetch_checkpoints,
                prefetch_num_threads=self.load_config.weight_loader_prefetch_num_threads,
                prefetch_run_dir=prefetch_run_dir,
                local_rank=local_rank,
                local_world_size=local_world_size,
            )
        else:
            weights_iterator = pt_weights_iterator(hf_weights_files)

        return _PreparedWeights(
            weights=_prepend_weight_prefix(source.prefix, weights_iterator),
            safetensors_files=tuple(hf_weights_files) if use_safetensors else (),
            prefix=source.prefix,
            shapes_reader=shapes_reader,
        )

    def get_checkpoint_weights(
        self,
        model_path: str,
        revision: str | None,
        model: nn.Module,
        mapping: Mapping,
        *,
        on_row_write: Callable[[str], None] | None = None,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Stream the checkpoint at ``model_path`` the way ``load_model`` does.

        The in-place reload (``ModelRunner.update_weights_from_disk``) reads
        through here too, so a reloaded model binds the new checkpoint
        directory and picks its load group exactly as at startup. Reloads
        always prefetch without consulting the startup claim directory.
        When ``on_row_write`` is provided, it is called with each tensor name
        as row parts are copied into ``CheckpointRowSelection`` shards before
        the completed parameter is yielded.
        """
        for prepared in self._get_checkpoint_sources(
            model_path,
            revision,
            model,
            mapping,
            capture_shapes=False,
            on_row_write=on_row_write,
        ):
            try:
                yield from prepared.weights
            finally:
                prepared.weights.close()

    def _get_checkpoint_sources(
        self,
        model_path: str,
        revision: str | None,
        model: nn.Module,
        mapping: Mapping,
        *,
        prefetch_run_dir: str | None = None,
        capture_shapes: bool = False,
        on_row_write: Callable[[str], None] | None = None,
    ) -> Generator[_PreparedWeights, None, None]:
        self.checkpoint_sources.clear()
        if (
            self.load_config.load_format in _FUTURETENSOR_FORMATS
            and isinstance(model, nn.Module)
            and any(getattr(p, "host_resident", False) for p in model.parameters())
        ):
            raise ValueError(
                f"--load-format {self.load_config.load_format.value} loads weights "
                "through device memory and is not supported for models with "
                "host-resident parameters; use --load-format safetensors instead"
            )
        # Draft (NextN/MTP) models embedded in the target checkpoint expose
        # ``checkpoint_weight_name_filter`` so only the shards holding their
        # weights are read instead of the whole checkpoint.
        weight_name_filter = getattr(model, "checkpoint_weight_name_filter", None)
        weight_files = (
            model.checkpoint_weight_files
            if isinstance(model, CheckpointFileSelection)
            else None
        )
        bind_checkpoint_dir = getattr(model, "bind_checkpoint_dir", None)
        if callable(bind_checkpoint_dir):
            hf_folder, _, _ = self._prepare_weights(
                model_path,
                revision,
                getattr(model, "fall_back_to_pt_during_load", False),
                weight_files,
            )
            bind_checkpoint_dir(hf_folder)
            # File-based side tables and the primary stream must come from the
            # same Hub snapshot. A streamer's remote objects keep their URI.
            from tokenspeed.runtime.model_loader.object_store import is_object_store_uri

            if not is_object_store_uri(model_path):
                model_path = hf_folder
        # A model that reads a stage-specific checkpoint subset names its own
        # group; otherwise the caller says which ranks load this model at all.
        checkpoint_load_group = getattr(model, "checkpoint_load_group", None)
        if checkpoint_load_group is None:
            checkpoint_load_group = self.load_config.checkpoint_load_group

        row_shards: dict[str, CheckpointRowShard] = {}
        if self.load_config.load_format in _FUTURETENSOR_FORMATS and isinstance(
            model, CheckpointRowSelection
        ):
            row_shards = model.checkpoint_row_shards()
            if row_shards and weight_name_filter is None:
                raise ValueError(
                    f"{type(model).__name__} declares checkpoint_row_shards() "
                    "without checkpoint_weight_name_filter"
                )

        primary_weights = DefaultModelLoader.Source(
            model_path,
            revision,
            weight_files=weight_files,
            primary=True,
            prefix="",
            row_shards=row_shards,
            fall_back_to_pt=getattr(model, "fall_back_to_pt_during_load", False),
        )
        yield self._get_weights_iterator(
            primary_weights,
            weight_name_filter,
            checkpoint_load_group,
            mapping,
            prefetch_run_dir=prefetch_run_dir,
            capture_shapes=capture_shapes,
            on_row_write=on_row_write,
        )
        secondary_weights = cast(
            Iterable[DefaultModelLoader.Source], getattr(model, "secondary_weights", ())
        )
        for source in secondary_weights:
            yield self._get_weights_iterator(
                source,
                weight_name_filter,
                checkpoint_load_group,
                mapping,
                prefetch_run_dir=prefetch_run_dir,
                capture_shapes=capture_shapes,
                on_row_write=on_row_write,
            )

    def download_model(self, model_config: ModelConfig) -> None:
        self._prepare_weights(
            model_config.model_path,
            model_config.revision,
            fall_back_to_pt=True,
            weight_files=None,
        )

    def load_model(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:
        self.checkpoint_shapes.clear()
        target_device = torch.device(device_config.device)
        if self.load_config.load_format in _FUTURETENSOR_FORMATS:
            validate_futuretensor_environment(
                self.load_config.load_format,
                device=target_device,
                collective=False,
            )
        with set_default_torch_dtype(model_config.dtype):
            with startup_phase("weights.allocate"):
                with target_device:
                    model = _initialize_model(
                        model_config,
                        self.load_config,
                    )

            with startup_phase("weights.read_copy"):
                kv_cache_scales: dict[str, torch.Tensor] = {}
                checkpoint_shapes: dict[str, tuple[int, ...]] = {}

                def startup_weights():
                    for prepared in self._get_checkpoint_sources(
                        model_config.model_path,
                        model_config.revision,
                        model,
                        model_config.mapping,
                        prefetch_run_dir=self.load_config.weight_loader_prefetch_run_dir,
                        capture_shapes=True,
                    ):
                        if prepared.shapes_reader is None:
                            checkpoint_shapes.update(prepared.read_shapes())
                        try:
                            yield from prepared.weights
                        finally:
                            prepared.weights.close()
                        if prepared.shapes_reader is not None:
                            checkpoint_shapes.update(prepared.read_shapes())

                model.load_weights(
                    split_kv_cache_scales(startup_weights(), kv_cache_scales)
                )
                self.checkpoint_shapes = checkpoint_shapes
                if kv_cache_scales:
                    _load_kv_cache_scales(model, kv_cache_scales)

            with startup_phase("weights.postprocess"):
                run_post_load_hooks(model, target_device)

            with startup_phase("weights.post_quant_warmup"):
                post_quant_warmup = getattr(model, "post_quant_warmup", None)
                if callable(post_quant_warmup):
                    post_quant_warmup()

        return model.eval()


def no_op_post_load_hooks() -> frozenset[Callable]:
    """The ``process_weights_after_loading`` hooks that leave weights as loaded."""
    from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod
    from tokenspeed.runtime.layers.linear import (
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    )

    return frozenset(
        {
            QuantizeMethodBase.process_weights_after_loading,
            UnquantizedLinearMethod.process_weights_after_loading,
            MergedColumnParallelLinear.process_weights_after_loading,
            QKVParallelLinear.process_weights_after_loading,
            RowParallelLinear.process_weights_after_loading,
        }
    )


def post_load_transformed_modules(model: nn.Module) -> list[str]:
    """Name the modules whose weights the startup post-load step rewrote.

    After ``load_weights``, ``DefaultModelLoader.load_model`` runs each module's
    quant-method hook and the module's own ``process_weights_after_loading``
    once (``run_post_load_hooks``). Those hooks repack, quantize, shuffle or
    derive copies of what was loaded and cannot run a second time, so
    checkpoint tensors streamed into such a module later land in the
    processed layout. A hook counts as a
    transform unless it is in ``no_op_post_load_hooks``; an MoE layer's hook
    transforms exactly when its planned kernel has a weight preprocessor, and a
    DeepSeek V4 MoE block's or an ``MoEBlock``'s exactly when it fused its
    shared expert.

    Returns:
        ``"<module name> (<hook owner>)"`` for each such module, in
        ``named_modules`` order; empty when every hook is a no-op.
    """
    from tokenspeed.runtime.layers.moe.block import MoEBlock
    from tokenspeed.runtime.layers.moe.expert import MoELayer
    from tokenspeed.runtime.models.base.causal_lm import BaseCausalLM
    from tokenspeed.runtime.models.deepseek_v41_moe import DeepseekV4MoE

    no_op_hooks: frozenset[Any] = no_op_post_load_hooks()
    if isinstance(model, BaseCausalLM):
        no_op_hooks = no_op_hooks | model.reloadable_post_load_hooks()
    transformed: list[str] = []
    for name, module in model.named_modules():
        owners = [type(module)]
        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None:
            owners.insert(0, type(quant_method))
        for owner in owners:
            hook = getattr(owner, "process_weights_after_loading", None)
            if hook is None or hook in no_op_hooks:
                continue
            if hook is MoELayer.process_weights_after_loading:
                preprocessor = (getattr(module, "plan", None) or {}).get(
                    "weight_preprocessor"
                )
                if preprocessor is None or preprocessor in no_op_hooks:
                    continue
                owner_name = getattr(preprocessor, "__name__", repr(preprocessor))
            elif hook in (
                DeepseekV4MoE.process_weights_after_loading,
                MoEBlock.process_weights_after_loading,
            ):
                # Only fusing rewrites the shared expert's weights in place.
                if not module.shared_expert_fused:
                    continue
                owner_name = owner.__name__
            else:
                owner_name = owner.__name__
            transformed.append(f"{name or type(module).__name__} ({owner_name})")
            break
    return transformed


class ExtensibleModelLoader:
    def __init__(self, load_config: LoadConfig) -> None:
        load_config.load_format = LoadFormat.AUTO
        self.base_lm_loader = DefaultModelLoader(load_config)
        self.ext_yaml = load_config.ext_yaml

    @property
    def checkpoint_sources(self) -> list[LoadedCheckpointSource]:
        return self.base_lm_loader.checkpoint_sources

    @property
    def checkpoint_shapes(self) -> dict[str, tuple[int, ...]]:
        return self.base_lm_loader.checkpoint_shapes

    def load_model(
        self,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:
        with open(self.ext_yaml) as f:
            ext_config = yaml.safe_load(f)
        base_lm = self.base_lm_loader.load_model(
            model_config=model_config, device_config=device_config
        )
        ext_lm = ExtensibleLM(base_lm=base_lm, ext_config=ext_config)
        return ext_lm


class DummyModelLoader(BaseModelLoader):
    """Model loader that will set model weights to random values."""

    def __init__(self, load_config: LoadConfig) -> None:
        super().__init__(load_config)
        if load_config.model_loader_extra_config:
            raise ValueError(
                f"Model loader extra config is not supported for "
                f"load format {load_config.load_format}"
            )

    def download_model(self, model_config: ModelConfig) -> None:
        pass  # Nothing to download

    def load_model(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:
        with set_default_torch_dtype(model_config.dtype):
            with torch.device(device_config.device):
                model = _initialize_model(
                    model_config,
                    self.load_config,
                )
            # Post-processing reads the parameters it derives copies from (such
            # as a prepared GEMV weight) and checks integer weights and scales
            # that start as NaN, so every parameter needs a value before it
            # runs. A parameter that post-processing leaves as it is gets the
            # same values again from the call after it, since its values depend
            # only on the seed, its size and its dtype. A parameter with a
            # dummy initializer takes the initializer's values for
            # post-processing.
            initialize_dummy_weights(model)
            initialize_dummy_integer_weights(model)
            # An EAGLE3 draft cannot share a vocab-sharded target embedding,
            # and its own dummy embedding is as valid as a loaded one.
            mark_initialized = getattr(model, "mark_embedding_initialized", None)
            if callable(mark_initialized):
                mark_initialized()
            if getattr(model, "post_load_weights", None):
                model.post_load_weights()

            run_post_load_hooks(model, torch.device(device_config.device))

            post_quant_warmup = getattr(model, "post_quant_warmup", None)
            if callable(post_quant_warmup):
                post_quant_warmup()

            # Post-processing can replace parameters (new layouts or dtypes);
            # give those random values as well. Parameters with custom dummy
            # initializers keep their values, so post-processing copies and
            # coupled quantized operands remain consistent. Skip composite
            # peer-weight views: finalize already copied and distributed the
            # initialized owned shards and shared staging pools must not be
            # overwritten across layers.
            from tokenspeed.runtime.layers.moe.peer_weights import (
                peer_weights_controller_for,
            )

            exclude_data_ptrs: set[int] | None = None
            controller = peer_weights_controller_for(model)
            if controller is not None and controller.finalized:
                exclude_data_ptrs = {
                    p.data_ptr() for p in controller.managed_parameters() if p.numel()
                }
            initialize_dummy_weights(model, exclude_data_ptrs=exclude_data_ptrs)
        return model.eval()


class ShardedStateLoader(BaseModelLoader):
    """
    Model loader that directly loads each worker's model state dict, which
    enables a fast load path for large tensor-parallel models where each worker
    only needs to read its own shard rather than the entire checkpoint.
    Checkpoints contain post-processed state and require the same model,
    parallel mapping, quantization and runtime weight layout when reloaded.
    """

    DEFAULT_PATTERN = "model-rank-{rank}-part-{part}.safetensors"

    def __init__(self, load_config: LoadConfig):
        super().__init__(load_config)
        extra_config = (
            {}
            if load_config.model_loader_extra_config is None
            else load_config.model_loader_extra_config.copy()
        )
        self.pattern = extra_config.pop("pattern", self.DEFAULT_PATTERN)
        if extra_config:
            raise ValueError(
                f"Unexpected extra config keys for load format "
                f"{load_config.load_format}: "
                f"{load_config.model_loader_extra_config.keys()}"
            )

    @staticmethod
    def _filter_subtensors(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Filter out all tensors that share the same memory or a subset of the
        memory of another tensor.
        """
        same_storage_groups: dict[Any, list[tuple[str, torch.Tensor]]] = (
            collections.defaultdict(list)
        )
        for key, tensor in tensors.items():
            if tensor.numel():
                ptr = tensor.untyped_storage().data_ptr()
                same_storage_groups[tensor.device, ptr].append((key, tensor))

        def get_end_ptr(tensor: torch.Tensor) -> int:
            return tensor.view(-1)[-1].data_ptr() + tensor.element_size()

        result: dict[str, torch.Tensor] = {}
        for group in same_storage_groups.values():
            for k, t in group:
                a, b = t.data_ptr(), get_end_ptr(t)
                for k2, t2 in group:
                    if not t2.is_contiguous():
                        continue
                    a2, b2 = t2.data_ptr(), get_end_ptr(t2)
                    if a < a2 or b2 < b:
                        continue
                    if a2 < a or b < b2 or not t.is_contiguous():
                        break  # t2 covers strictly more memory than t.
                    if k2 < k:
                        # Same tensors, keep the one with the smaller key.
                        break
                else:
                    result[k] = t
        return result

    def _prepare_weights(self, model_name_or_path: str, revision: str | None):
        if os.path.isdir(model_name_or_path):
            return model_name_or_path
        from tokenspeed.runtime.model_loader.object_store import is_object_store_uri

        if is_object_store_uri(model_name_or_path):
            raise ValueError(
                f"Object-store URI {model_name_or_path!r} requires "
                f"--load-format runai_streamer, not {self.load_config.load_format!r}"
            )

        allow_patterns = ["*.safetensors"]
        return download_weights_from_hf(
            model_name_or_path,
            self.load_config.download_dir,
            allow_patterns,
            revision,
            ignore_patterns=self.load_config.ignore_patterns,
        )

    def download_model(self, model_config: ModelConfig) -> None:
        self._prepare_weights(model_config.model_path, model_config.revision)

    def load_model(
        self,
        *,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ) -> nn.Module:
        from safetensors.torch import safe_open

        local_model_path = self._prepare_weights(
            model_config.model_path, model_config.revision
        )

        with set_default_torch_dtype(model_config.dtype):
            with torch.device(device_config.device):
                model = _initialize_model(model_config, self.load_config)
                run_post_load_hooks(model, torch.device(device_config.device))
            rank = model_config.mapping.rank
            pattern = os.path.join(
                local_model_path,
                self.pattern.format(rank=rank, part="*"),
            )
            filepaths = sorted(glob.glob(pattern))
            if not filepaths:
                raise ValueError(
                    f"Could not find checkpoint files '{pattern}', only "
                    f"pre-sharded checkpoints are currently supported!"
                )
            self.checkpoint_sources = [
                LoadedCheckpointSource(
                    local_model_path,
                    tuple(
                        os.path.relpath(path, local_model_path) for path in filepaths
                    ),
                )
            ]
            state_dict = self._filter_subtensors(model.state_dict())
            for path in filepaths:
                with safe_open(path, framework="pt") as f:
                    for key in f.keys():  # noqa: SIM118
                        tensor = f.get_tensor(key)
                        # If loading with LoRA enabled, additional padding may
                        # be added to certain parameters. We only load into a
                        # narrowed view of the parameter data.
                        param_data = state_dict[key].data
                        param_shape = state_dict[key].shape
                        for dim, size in enumerate(tensor.shape):
                            if size < param_shape[dim]:
                                param_data = param_data.narrow(dim, 0, size)
                        if tensor.shape != param_shape:
                            logger.warning(
                                f"loading tensor of shape {tensor.shape!s} into "
                                f"parameter '{key!s}' of shape {param_shape!s}",
                            )
                        param_data.copy_(tensor)
                        state_dict.pop(key)
            if state_dict:
                raise ValueError(f"Missing keys {tuple(state_dict)} in loaded state!")

        post_quant_warmup = getattr(model, "post_quant_warmup", None)
        if callable(post_quant_warmup):
            post_quant_warmup()

        return model.eval()


class RunaiModelStreamerLoader(DefaultModelLoader):
    """Model loader that streams safetensors weights with Run:ai Model Streamer.

    Supports both local directories and cloud object-store URIs (``gs://``,
    ``s3://``). Remote checkpoints sync only their non-weight metadata files to
    a local cache directory and stream ``*.safetensors`` shards directly.
    """

    def __init__(self, load_config: LoadConfig) -> None:
        BaseModelLoader.__init__(self, load_config)
        self.checkpoint_shapes: dict[str, tuple[int, ...]] = {}
        extra_config = (
            {}
            if load_config.model_loader_extra_config is None
            else dict(load_config.model_loader_extra_config)
        )
        concurrency = extra_config.pop("concurrency", None)
        memory_limit = extra_config.pop("memory_limit", None)
        distributed = extra_config.pop("distributed", False)
        distributed_scope = extra_config.pop("distributed_scope", None)
        if extra_config:
            raise ValueError(
                f"Unexpected extra config keys for load format "
                f"{load_config.load_format}: {sorted(extra_config)}"
            )
        if concurrency is not None and (
            isinstance(concurrency, bool)
            or not isinstance(concurrency, int)
            or concurrency < 1
        ):
            raise ValueError(
                f"runai_streamer concurrency must be a positive int, got {concurrency!r}"
            )
        if memory_limit is not None and (
            isinstance(memory_limit, bool)
            or not isinstance(memory_limit, int)
            or memory_limit < 0
        ):
            raise ValueError(
                f"runai_streamer memory_limit must be a non-negative int, got {memory_limit!r}"
            )
        if not isinstance(distributed, bool):
            raise ValueError(
                f"runai_streamer distributed must be a bool, got {distributed!r}"
            )
        if distributed:
            if distributed_scope not in ("local", "global"):
                raise ValueError(
                    "runai_streamer distributed=True requires explicit "
                    "distributed_scope ('local' or 'global'), "
                    f"got {distributed_scope!r}"
                )
        elif distributed_scope is not None:
            raise ValueError(
                "runai_streamer distributed_scope requires distributed=True, "
                f"got {distributed_scope!r}"
            )
        self.concurrency: int | None = concurrency
        self.memory_limit: int | None = memory_limit
        self.rank_local_reload = False
        self.distributed: bool = distributed
        self.distributed_scope: str | None = distributed_scope

    def _prepare_weights(
        self,
        model_name_or_path: str,
        revision: str | None,
        fall_back_to_pt: bool,
        weight_files: tuple[str, ...] | None,
    ) -> tuple[str, list[str], bool]:
        from tokenspeed.runtime.model_loader.object_store import (
            is_object_store_uri,
            join_object_store_uri,
            list_object_store_safetensors,
            sync_object_store_metadata,
        )

        if not is_object_store_uri(model_name_or_path):
            return super()._prepare_weights(
                model_name_or_path, revision, fall_back_to_pt, weight_files
            )
        if revision is not None:
            raise ValueError(
                f"revision={revision!r} is not supported for object-store URI "
                f"{model_name_or_path!r}; object-store checkpoints always stream "
                "live bucket state"
            )

        hf_folder = sync_object_store_metadata(
            model_name_or_path, cache_dir=self.load_config.download_dir
        )
        if weight_files is not None:
            uris = [
                join_object_store_uri(model_name_or_path, name) for name in weight_files
            ]
            return hf_folder, uris, True

        index_path = os.path.join(hf_folder, SAFE_WEIGHTS_INDEX_NAME)
        if os.path.isfile(index_path):
            with open(index_path, encoding="utf-8") as f:
                weight_map = json.load(f)["weight_map"]
            shard_names = sorted(set(weight_map.values()))
            uris = [
                join_object_store_uri(model_name_or_path, name) for name in shard_names
            ]
        else:
            uris = list_object_store_safetensors(model_name_or_path)

        if not uris:
            raise RuntimeError(
                f"Cannot find any safetensors weights under `{model_name_or_path}`"
            )
        return hf_folder, uris, True

    def _get_weights_iterator(
        self,
        source: "DefaultModelLoader.Source",
        weight_name_filter: Callable[[str], bool] | None,
        checkpoint_load_group: tuple[int, ...] | None,
        mapping: Mapping,
        *,
        prefetch_run_dir: str | None = None,
        capture_shapes: bool = False,
        on_row_write: Callable[[str], None] | None = None,
    ) -> _PreparedWeights:
        del mapping, prefetch_run_dir, capture_shapes, on_row_write
        hf_folder, hf_weights_files, use_safetensors = self._prepare_weights(
            source.model_or_path,
            source.revision,
            source.fall_back_to_pt,
            source.weight_files,
        )
        if not use_safetensors:
            raise ValueError("runai_streamer only supports safetensors checkpoints.")
        hf_weights_files.sort()

        index_weight_map: dict[str, str] | None = None
        index_path = os.path.join(hf_folder, SAFE_WEIGHTS_INDEX_NAME)
        if os.path.isfile(index_path):
            with open(index_path, encoding="utf-8") as f:
                index_weight_map = json.load(f).get("weight_map")

        prefixed_filter = (
            (lambda name: weight_name_filter(source.prefix + name))
            if weight_name_filter is not None
            else None
        )
        if prefixed_filter is not None:
            hf_weights_files = filter_safetensors_files_by_weight_names(
                hf_weights_files,
                hf_folder,
                SAFE_WEIGHTS_INDEX_NAME,
                prefixed_filter,
            )

        from tokenspeed.runtime.model_loader.object_store import is_object_store_uri

        if self.rank_local_reload:
            # Run:ai 0.16.1 discovers peers before checking is_distributed=False.
            weights_iterator = safetensors_filtered_weights_iterator(
                hf_weights_files, prefixed_filter, local_rank=0, local_world_size=1
            )
        else:
            if self.distributed and checkpoint_load_group is not None:
                raise ValueError(
                    "runai_streamer distributed=True is incompatible with "
                    f"checkpoint_load_group={checkpoint_load_group!r}: Run:ai "
                    "distributed streaming broadcasts across the full default "
                    "process group rather than a rank subset."
                )
            weights_iterator = runai_streamer_weights_iterator(
                hf_weights_files,
                distributed=self.distributed,
                distributed_scope=self.distributed_scope,
                weight_name_filter=prefixed_filter,
                index_weight_map=index_weight_map,
                concurrency=self.concurrency,
                memory_limit=self.memory_limit,
            )
        if is_object_store_uri(source.model_or_path):
            root = source.model_or_path.rstrip("/")
            names = tuple(uri.removeprefix(root + "/") for uri in hf_weights_files)
            loaded_source = LoadedCheckpointSource(root, names)
            local_files = ()
        else:
            loaded_source = LoadedCheckpointSource(hf_folder)
            local_files = tuple(hf_weights_files)
        self.checkpoint_sources.append(loaded_source)
        return _PreparedWeights(
            weights=_prepend_weight_prefix(source.prefix, weights_iterator),
            safetensors_files=local_files,
            prefix=source.prefix,
        )


def get_model_loader(load_config: LoadConfig) -> BaseModelLoader:
    """Get a model loader based on the load format."""

    if isinstance(load_config.load_format, type):
        return load_config.load_format(load_config)

    if load_config.load_format == LoadFormat.DUMMY:
        return DummyModelLoader(load_config)

    if load_config.load_format == LoadFormat.SHARDED_STATE:
        return ShardedStateLoader(load_config)

    if load_config.load_format == LoadFormat.EXTENSIBLE:
        return ExtensibleModelLoader(load_config)

    if load_config.load_format == LoadFormat.RUNAI_STREAMER:
        return RunaiModelStreamerLoader(load_config)

    return DefaultModelLoader(load_config)
