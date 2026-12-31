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


"""Utilities for downloading and initializing model weights."""

import ctypes
import errno
import fnmatch
import glob
import hashlib
import importlib.metadata
import json
import mmap
import os
import struct
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Iterable
from contextlib import ExitStack, contextmanager, nullcontext
from typing import Any, NamedTuple

import filelock
import numpy as np
import psutil
import safetensors.torch
import torch
from packaging.version import InvalidVersion, Version
from safetensors import safe_open
from tqdm.auto import tqdm

from tokenspeed.runtime import model_hub
from tokenspeed.runtime.configs.load_config import LoadConfig
from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.hf_hub_retry import call_with_hf_rate_limit_retry
from tokenspeed.runtime.layers.quantization import (
    QuantizationConfig,
    get_quantization_config,
)
from tokenspeed.runtime.layers.quantization.inkling2 import (
    is_inkling2_manifest_stub,
    read_inkling2_manifest,
)
from tokenspeed.runtime.layers.quantization.modelopt_mixed import normalize_quant_algo
from tokenspeed.runtime.layers.quantization.w8a16_fp8_block import W8A16Fp8BlockConfig
from tokenspeed.runtime.model_hub import (
    EntryNotFoundError,
    LocalEntryNotFoundError,
    hf_hub_download,
    snapshot_download,
)
from tokenspeed.runtime.utils import get_colorful_logger

logger = get_colorful_logger(__name__)

# Checkpoint tensors holding a layer's key, value, or shared KV-cache scale.
K_CACHE_SCALE_SUFFIXES = (".k_scale", "_k_scale", ".k_proj.output_scale")
V_CACHE_SCALE_SUFFIXES = (".v_scale", "_v_scale", ".v_proj.output_scale")
KV_CACHE_SCALE_SUFFIXES = (
    *K_CACHE_SCALE_SUFFIXES,
    *V_CACHE_SCALE_SUFFIXES,
    ".kv_scale",
)

_AUXILIARY_SAFETENSORS_FILES = {"input_scales.safetensors"}
SAFE_WEIGHTS_INDEX_NAME = "model.safetensors.index.json"

# use system-level temp directory for file locks, so that multiple users
# can share the same lock without error.
# lock files in the temp directory will be automatically deleted when the
# system reboots, so users will not complain about annoying lock files
temp_dir = tempfile.gettempdir()


def enable_hf_transfer():
    """automatically activates hf_transfer"""
    model_hub.enable_hf_transfer()


enable_hf_transfer()


class DisabledTqdm(tqdm):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["disable"] = True
        super().__init__(*args, **kwargs)


def get_lock(
    model_name_or_path: str, cache_dir: str | None = None
) -> filelock.FileLock:
    lock_dir = cache_dir or temp_dir
    os.makedirs(os.path.dirname(lock_dir), exist_ok=True)
    model_name = model_name_or_path.replace("/", "-")
    hash_name = hashlib.sha256(model_name.encode()).hexdigest()
    # add hash to avoid conflict with old users' lock files
    lock_file_name = hash_name + model_name + ".lock"
    # mode 0o666 is required for the filelock to be shared across users
    return filelock.FileLock(os.path.join(lock_dir, lock_file_name), mode=0o666)


def _json_folder(model_config: ModelConfig, load_config: LoadConfig) -> str:
    """Return the checkpoint folder holding its JSON files, fetched if remote."""
    from tokenspeed.runtime.model_loader.object_store import (
        is_object_store_uri,
        sync_object_store_metadata,
    )

    model_name_or_path = model_config.model_path
    if os.path.isdir(model_name_or_path):
        return model_name_or_path
    if is_object_store_uri(model_name_or_path):
        return sync_object_store_metadata(
            model_name_or_path, cache_dir=load_config.download_dir
        )

    def download_config_files() -> str:
        return snapshot_download(
            model_name_or_path,
            revision=model_config.revision,
            allow_patterns="*.json",
            cache_dir=load_config.download_dir,
            local_files_only=model_hub.is_offline(),
            tqdm_class=DisabledTqdm,
        )

    # Download the config files.
    with get_lock(model_name_or_path, load_config.download_dir):
        return call_with_hf_rate_limit_retry(
            f"downloading config files of {model_name_or_path}",
            download_config_files,
        )


def with_hf_quant_layers(quant_cfg: dict, hf_quant: dict) -> dict:
    """Complete a per-layer ``quantization_config`` from ``hf_quant_config.json``.

    ModelOpt writes both; a config.json copy can lack entries the export file
    has (Nemotron 3.5 Super VL's leaves out its MTP experts), which would load
    those modules as unquantized. Algorithms must agree after alias normalization.
    """
    layers = dict(quant_cfg["quantized_layers"])
    missing = {}
    for name, entry in hf_quant.get("quantized_layers", {}).items():
        if name not in layers:
            missing[name] = entry
        elif normalize_quant_algo(
            str(layers[name].get("quant_algo")).upper()
        ) != normalize_quant_algo(str(entry.get("quant_algo")).upper()):
            raise ValueError(
                f"config.json quantizes {name} as {layers[name]}, "
                f"hf_quant_config.json as {entry}"
            )
    if not missing:
        return quant_cfg
    logger.warning(
        f"config.json's quantization_config lacks {len(missing)} quantized "
        f"layers that hf_quant_config.json lists (e.g. {next(iter(missing))}); "
        "taking them from hf_quant_config.json"
    )
    layers.update(missing)
    return {**quant_cfg, "quantized_layers": layers}


def get_quant_config(
    model_config: ModelConfig, load_config: LoadConfig
) -> QuantizationConfig:
    quant_cls = get_quantization_config(model_config.quantization)

    # Read the quantization config from the HF model config, if available.
    hf_quant_config = getattr(model_config.hf_config, "quantization_config", None)
    # some vision model may keep quantization_config in their text_config
    hf_text_config = getattr(model_config.hf_config, "text_config", None)
    if hf_quant_config is None and hf_text_config is not None:
        hf_quant_config = getattr(hf_text_config, "quantization_config", None)
    if hf_quant_config is None:
        # compressed-tensors uses a compressions_config
        hf_quant_config = getattr(model_config.hf_config, "compression_config", None)
    if hf_quant_config is not None:
        # A released Inkling2 config.json carries a generic modelopt summary
        # next to the manifest the inkling2 method reads.
        if is_inkling2_manifest_stub(hf_quant_config) or (
            model_config.quantization == "inkling2"
            and hf_quant_config.get("quant_method") != "inkling2"
        ):
            hf_quant_config = read_inkling2_manifest(
                _json_folder(model_config, load_config)
            )
        if "quantized_layers" in hf_quant_config:
            hf_quant_path = os.path.join(
                _json_folder(model_config, load_config), "hf_quant_config.json"
            )
            if os.path.isfile(hf_quant_path):
                with open(hf_quant_path, encoding="utf-8") as f:
                    hf_quant = json.load(f).get("quantization", {})
                hf_quant_config = with_hf_quant_layers(hf_quant_config, hf_quant)
        return quant_cls.from_config(hf_quant_config)
    if quant_cls is W8A16Fp8BlockConfig:
        profile = model_config.model_profile
        if profile is None or profile.create_online_w8a16_config is None:
            raise ValueError(
                "W8A16 requires serialized weights or a model that supports online W8A16"
            )
        config = profile.create_online_w8a16_config()
        if (
            not isinstance(config, W8A16Fp8BlockConfig)
            or config.is_checkpoint_fp8_serialized
        ):
            raise ValueError("Expected an online W8A16 configuration from the model")
        return config
    hf_folder = _json_folder(model_config, load_config)

    possible_config_filenames = quant_cls.get_config_filenames()

    # If the quantization config is not found, use the default config.
    if not possible_config_filenames:
        return quant_cls()

    config_files = glob.glob(os.path.join(hf_folder, "*.json"))

    quant_config_files = [
        f for f in config_files if any(f.endswith(x) for x in possible_config_filenames)
    ]
    if len(quant_config_files) == 0:
        raise ValueError(f"Cannot find the config file for {model_config.quantization}")
    if len(quant_config_files) > 1:
        raise ValueError(
            f"Found multiple config files for {model_config.quantization}: "
            f"{quant_config_files}"
        )

    quant_config_file = quant_config_files[0]
    with open(quant_config_file) as f:
        config = json.load(f)

        if model_config.quantization == "nvfp4":
            # The nested-"quantization" schema is ModelOpt's; some exports (e.g. Inkling) omit producer.
            producer = config.get("producer", {}).get("name", "modelopt")
            if producer == "modelopt":
                return quant_cls.from_config(config)
            else:
                raise ValueError(
                    f"Unsupported quantization config"
                    f" found for {model_config.quantization} in {f}."
                )

    return quant_cls.from_config(config)


def download_weights_from_hf(
    model_name_or_path: str,
    cache_dir: str | None,
    allow_patterns: list[str],
    revision: str | None = None,
    ignore_patterns: str | list[str] | None = None,
) -> str:
    """Download model weights from Hugging Face Hub.

    Args:
        model_name_or_path (str): The model name or path.
        cache_dir (Optional[str]): The cache directory to store the model
            weights. If None, will use HF defaults.
        allow_patterns (List[str]): The allowed patterns for the
            weight files. Files matched by any of the patterns will be
            downloaded.
        revision (Optional[str]): The revision of the model.
        ignore_patterns (Optional[Union[str, List[str]]]): The patterns to
            filter out the weight files. Files matched by any of the patterns
            will be ignored.

    Returns:
        str: The path to the downloaded model weights.
    """
    if not model_hub.is_offline():
        # Before we download we look at that is available:
        file_list = call_with_hf_rate_limit_retry(
            f"listing weight files of {model_name_or_path}",
            lambda: model_hub.list_repo_root_entries(
                model_name_or_path, revision=revision
            ),
        )

        # depending on what is available we download different things
        for pattern in allow_patterns:
            matching = fnmatch.filter(file_list, pattern)
            if len(matching) > 0:
                allow_patterns = [pattern]
                break

    logger.info(f"Using model weights format {allow_patterns!s}")

    def download_weights() -> str:
        return snapshot_download(
            model_name_or_path,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            cache_dir=cache_dir,
            tqdm_class=DisabledTqdm,
            revision=revision,
            local_files_only=model_hub.is_offline(),
        )

    # Use file lock to prevent multiple processes from
    # downloading the same model weights at the same time.
    with get_lock(model_name_or_path, cache_dir):
        hf_folder = call_with_hf_rate_limit_retry(
            f"downloading weights of {model_name_or_path}",
            download_weights,
        )
    return hf_folder


def download_safetensors_index_file_from_hf(
    model_name_or_path: str,
    index_file: str,
    cache_dir: str | None,
    revision: str | None = None,
) -> None:
    """Download hf safetensors index file from Hugging Face Hub.

    Args:
        model_name_or_path (str): The model name or path.
        cache_dir (Optional[str]): The cache directory to store the model
            weights. If None, will use HF defaults.
        revision (Optional[str]): The revision of the model.
    """

    def download_index_file() -> str:
        return hf_hub_download(
            repo_id=model_name_or_path,
            filename=index_file,
            cache_dir=cache_dir,
            revision=revision,
            local_files_only=model_hub.is_offline(),
        )

    # Use file lock to prevent multiple processes from
    # downloading the same model weights at the same time.
    with get_lock(model_name_or_path, cache_dir):
        try:
            # Download the safetensors index file.
            call_with_hf_rate_limit_retry(
                f"downloading {index_file} of {model_name_or_path}",
                download_index_file,
            )
        # If file not found on remote or locally, we should not fail since
        # only some models will have index_file.
        except EntryNotFoundError:
            logger.info(f"No {index_file!s} found in remote.")
        except LocalEntryNotFoundError:
            logger.info(f"No {index_file!s} found in local cache.")


# For models like Mistral-7B-v0.3, there are both sharded
# safetensors files and a consolidated safetensors file.
# Passing both of these to the weight loader functionality breaks.
# So, we use the index_file to
# look up which safetensors files should be used.
def filter_duplicate_safetensors_files(
    hf_weights_files: list[str], hf_folder: str, index_file: str
) -> list[str]:
    # model.safetensors.index.json is a mapping from keys in the
    # torch state_dict to safetensors file holding that weight.
    index_file_name = os.path.join(hf_folder, index_file)
    if not os.path.isfile(index_file_name):
        return hf_weights_files

    # Iterate through the weight_map (weight_name: safetensors files)
    # to identify weights that we should use.
    with open(index_file_name) as f:
        weight_map = json.load(f)["weight_map"]
    weight_files_in_index = set()
    for weight_name in weight_map:
        weight_files_in_index.add(os.path.join(hf_folder, weight_map[weight_name]))
    # ModelOpt may store activation scales in a standalone safetensors file
    # that is intentionally absent from the model weight index. It is not a
    # duplicate checkpoint, and dropping it leaves NVFP4 input scales
    # uninitialized. Preserve known auxiliary files alongside indexed shards.
    hf_weights_files = [
        file_path
        for file_path in hf_weights_files
        if file_path in weight_files_in_index
        or os.path.basename(file_path) in _AUXILIARY_SAFETENSORS_FILES
    ]
    return hf_weights_files


def filter_safetensors_files_by_weight_names(
    hf_weights_files: list[str],
    hf_folder: str,
    index_file: str,
    weight_name_filter: Callable[[str], bool],
) -> list[str]:
    """Keep only the safetensors shards holding weights the consumer wants.

    Used for draft (NextN/MTP) models whose weights are embedded in the
    target checkpoint: their loaders consume a small name subset, so most
    shards need not be read (or prefetched) at all.

    Args:
        hf_weights_files: Candidate shard paths.
        hf_folder: Checkpoint directory containing ``index_file``.
        index_file: Safetensors index file name mapping weight names to
            shard file names.
        weight_name_filter: Predicate on checkpoint weight names; a shard is
            kept if it holds at least one accepted name.

    Returns:
        The filtered shard list, input order preserved. Shards absent from
        the index are kept, and the full list is returned when the index is
        missing or nothing matches, so a wrong predicate degrades to reading
        extra shards instead of breaking the load.
    """
    index_file_name = os.path.join(hf_folder, index_file)
    if not os.path.isfile(index_file_name):
        return hf_weights_files

    with open(index_file_name) as f:
        weight_map = json.load(f)["weight_map"]
    needed_files = set()
    needed_basenames = set()
    for weight_name, shard_name in weight_map.items():
        if weight_name_filter(weight_name):
            needed_files.add(os.path.join(hf_folder, shard_name))
            needed_basenames.add(shard_name)
    indexed_files = {
        os.path.join(hf_folder, shard_name) for shard_name in weight_map.values()
    }
    indexed_basenames = set(weight_map.values())
    from tokenspeed.runtime.model_loader.object_store import is_object_store_uri

    filtered = []
    for f in hf_weights_files:
        if is_object_store_uri(f):
            base = f.rsplit("/", 1)[-1]
            if base in needed_basenames or base not in indexed_basenames:
                filtered.append(f)
        elif f in needed_files or f not in indexed_files:
            filtered.append(f)
    if not filtered:
        logger.warning(
            f"Weight-name shard filter matched nothing in {index_file_name}; "
            f"falling back to loading all {len(hf_weights_files)} shards."
        )
        return hf_weights_files
    if len(filtered) < len(hf_weights_files):
        logger.info(
            f"Loading {len(filtered)} of {len(hf_weights_files)} checkpoint "
            "shards; the others hold no weights needed by this model."
        )
    return filtered


def filter_files_not_needed_for_inference(hf_weights_files: list[str]) -> list[str]:
    """
    Exclude files that are not needed for inference.

    See https://github.com/huggingface/transformers/blob/v4.34.0/src/transformers/trainer.py#L227-L233
    """
    blacklist = [
        "training_args.bin",
        "optimizer.bin",
        "optimizer.pt",
        "scheduler.pt",
        "scaler.pt",
    ]
    hf_weights_files = [
        f for f in hf_weights_files if not any(f.endswith(x) for x in blacklist)
    ]
    return hf_weights_files


# explicitly use pure text format, with a newline at the end
# this makes it impossible to see the animation in the progress bar
# but will avoid messing up with ray or multiprocessing, which wraps
# each line of output with some prefix.
_BAR_FORMAT = "{desc}: {percentage:3.0f}% Completed | {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]\n"  # noqa: E501


def np_cache_weights_iterator(
    model_name_or_path: str,
    cache_dir: str | None,
    hf_folder: str,
    hf_weights_files: list[str],
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Iterate over the weights in the model np files.

    Will dump the model weights to numpy files if they are not already dumped.
    """
    enable_tqdm = (
        not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    )
    # Convert the model weights from torch tensors to numpy arrays for
    # faster loading.
    np_folder = os.path.join(hf_folder, "np")
    os.makedirs(np_folder, exist_ok=True)
    weight_names_file = os.path.join(np_folder, "weight_names.json")
    # Use file lock to prevent multiple processes from
    # dumping the same model weights to numpy at the same time.
    with get_lock(model_name_or_path, cache_dir):
        if not os.path.exists(weight_names_file):
            weight_names: list[str] = []
            for bin_file in tqdm(
                hf_weights_files,
                desc="Loading np_cache checkpoint shards",
                disable=not enable_tqdm,
                bar_format=_BAR_FORMAT,
            ):
                state = torch.load(bin_file, map_location="cpu")
                for name, param in state.items():
                    param_path = os.path.join(np_folder, name)
                    with open(param_path, "wb") as f:
                        np.save(f, param.cpu().detach().numpy())
                    weight_names.append(name)
            with open(weight_names_file, "w") as f:
                json.dump(weight_names, f)

    with open(weight_names_file) as f:
        weight_names = json.load(f)

    for name in weight_names:
        param_path = os.path.join(np_folder, name)
        with open(param_path, "rb") as f:
            param = np.load(f)
        yield name, torch.from_numpy(param)


def safetensors_encrypted_weights_iterator(
    hf_weights_files: list[str],
    is_all_weights_sharded: bool = False,
    decryption_key: str | None = None,
):
    raise NotImplementedError()


class CheckpointPrefetcher:
    """Read bounded checkpoint shards ahead using parallel contiguous ranges.

    A fixed set of reader threads claims contiguous ranges in shard order.
    Readers are reused across shards, and a shard becomes ready only after
    all its ranges finish. Completed shards remain in the window until the
    consumer advances.

    The window is min(40 GiB, 25% of available host memory). It bounds ahead
    bytes, not total page-cache occupancy. Local ranks share cached file pages
    and divide background reads by shard index. Every shard still occupies
    the window, including shards another local rank reads. With a shared run
    directory, an eligible rank claims a shard only when its window admits
    it. Another engine can win an overlapping shard in a different order.
    Consumers never wait for a peer's read and can use demand paging.

    Args:
        files: Shard paths in the exact order the consumer will load them.
        num_threads: Maximum concurrent range readers per rank.
        local_rank: Reader index among local ranks loading the same files.
        local_world_size: Number of those local readers, never global TP size.
        prefetch_run_dir: Optional node-local claim directory for this startup.
    """

    _BLOCK_SIZE = 4 * 1024**2
    _MIN_RANGE_SIZE = 64 * 1024**2
    _WINDOW_MAX_BYTES = 40 * 1024**3
    _WINDOW_MEM_FRACTION = 0.25

    def _claim_shard(self, idx: int) -> bool:
        if idx not in self._local_indices:
            return False
        if not self._prefetch_run_dir:
            return True
        try:
            path = os.path.realpath(self._files[idx])
            key = hashlib.sha256(os.fsencode(path)).hexdigest()
            with open(os.path.join(self._prefetch_run_dir, key), "xb"):
                return True
        except FileExistsError:
            return False
        except OSError as exc:
            # A lost claim directory must not strand a consumer in wait_file.
            logger.warning(
                f"Cannot share checkpoint prefetch in {self._prefetch_run_dir}: "
                f"{exc}. Continuing with local rank assignment."
            )
            self._prefetch_run_dir = None
            return True

    @classmethod
    def _read_range(cls, file_path: str, start: int, end: int) -> int:
        remaining = end - start
        buffer = bytearray(min(cls._BLOCK_SIZE, remaining))
        with open(file_path, "rb", buffering=0) as f, memoryview(buffer) as view:
            f.seek(start)
            while remaining:
                count = f.readinto(view[: min(len(buffer), remaining)])
                if not count:
                    raise EOFError(
                        f"Checkpoint shard ended before byte {end}: {file_path}"
                    )
                remaining -= count
        return end - start

    def __init__(
        self,
        files: list[str],
        num_threads: int = 8,
        *,
        local_rank: int,
        local_world_size: int,
        prefetch_run_dir: str | None = None,
    ) -> None:
        if not 0 <= local_rank < local_world_size:
            raise ValueError("local_rank must be in [0, local_world_size)")
        self._files = list(files)
        self._local_rank = local_rank
        self._local_world_size = local_world_size
        self._sizes = [os.path.getsize(path) for path in self._files]
        self._local_indices = range(local_rank, len(self._files), local_world_size)
        self._prefetch_run_dir = prefetch_run_dir
        self._num_threads = max(1, num_threads)
        self._range_sizes = []
        self._ranges_remaining = []
        self._prefetched_bytes = [0] * len(self._files)
        for size in self._sizes:
            readers = min(
                self._num_threads,
                max(1, (size + self._MIN_RANGE_SIZE - 1) // self._MIN_RANGE_SIZE),
            )
            range_size = max(
                self._BLOCK_SIZE,
                (size + readers * self._BLOCK_SIZE - 1)
                // (readers * self._BLOCK_SIZE)
                * self._BLOCK_SIZE,
            )
            self._range_sizes.append(range_size)
            self._ranges_remaining.append(max(1, (size + range_size - 1) // range_size))
        self._window_bytes = min(
            self._WINDOW_MAX_BYTES,
            int(psutil.virtual_memory().available * self._WINDOW_MEM_FRACTION),
        )
        self._cond = threading.Condition()
        self._next_to_read = 0
        self._next_offset = 0
        self._stopped = False
        self._threads: list[threading.Thread] = []
        self._files_read = 0
        self._files_pending = len(self._files)
        self._inflight_bytes = 0  # claimed by a reader, not yet consumed
        self._ready = [threading.Event() for _ in self._files]
        self._start_time = 0.0

    def start(self) -> None:
        logger.info(
            f"Prefetching up to {len(self._local_indices)}/{len(self._files)} checkpoint shards "
            f"as local reader {self._local_rank}/{self._local_world_size} into the OS page "
            f"cache (window {self._window_bytes / 1024**3:.1f} GiB, "
            f"up to {self._num_threads} range-reader threads)."
        )
        self._start_time = time.perf_counter()
        for _ in range(min(self._num_threads, sum(self._ranges_remaining))):
            thread = threading.Thread(target=self._reader, daemon=True)
            self._threads.append(thread)
            thread.start()

    def _mark_ready(self, idx: int) -> None:
        self._ready[idx].set()
        self._files_pending -= 1
        if not self._files_pending:
            logger.info(
                f"Checkpoint prefetch finished after {time.perf_counter() - self._start_time:.2f}s "
                f"({self._files_read}/{len(self._files)} shards assigned to this reader)."
            )

    def _reader(self) -> None:
        while True:
            with self._cond:
                while True:
                    if self._stopped or self._next_to_read >= len(self._files):
                        return
                    idx = self._next_to_read
                    size = self._sizes[idx]
                    if self._next_offset == 0:
                        # An oversized shard is admitted alone; charge each shard once.
                        if (
                            self._inflight_bytes
                            and self._inflight_bytes + size > self._window_bytes
                        ):
                            self._cond.wait()
                            continue
                        self._inflight_bytes += size
                        if not self._claim_shard(idx):
                            # Keep the full consumer-order window even when a
                            # peer owns the read; shortening it multiplies read-ahead.
                            self._next_to_read += 1
                            self._mark_ready(idx)
                            continue
                    start = self._next_offset
                    end = min(size, start + self._range_sizes[idx])
                    self._next_offset = end
                    if end == size:
                        self._next_to_read += 1
                        self._next_offset = 0
                    break
            try:
                read_bytes = self._read_range(self._files[idx], start, end)
            except Exception:
                read_bytes = 0
                logger.warning(
                    f"Failed to prefetch checkpoint shard {self._files[idx]}; "
                    f"the consumer will fall back to demand paging for it.",
                    exc_info=True,
                )
            with self._cond:
                self._prefetched_bytes[idx] += read_bytes
                self._ranges_remaining[idx] -= 1
                if self._ranges_remaining[idx]:
                    continue
                # Failed ranges also release the consumer to use demand paging.
                self._files_read += 1
                self._mark_ready(idx)

    def close(self) -> None:
        """Stop admitting work and wait for active range reads to finish."""
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        for thread in self._threads:
            thread.join()

    def wait_file(self, idx: int) -> None:
        """Wait for window admission and this rank's read, if it owns the shard."""
        self._ready[idx].wait()

    def can_populate_mapping(self, idx: int) -> bool:
        """After wait_file, only prefault a complete local read within the window."""
        size = self._sizes[idx]
        return 0 < size <= self._window_bytes and self._prefetched_bytes[idx] == size

    def advance(self, idx: int) -> None:
        """Tell the prefetcher shard ``idx`` has been consumed, freeing window budget."""
        with self._cond:
            self._inflight_bytes -= self._sizes[idx]
            self._cond.notify_all()


# Linux 5.14+. Python's mmap does not always expose this advice.
_MADV_POPULATE_READ = 22


def _advise_checkpoint_mapping(
    tensors: Iterable[torch.Tensor], *, populate: bool
) -> None:
    """Mark mappings for sequential use and optionally populate their page tables."""
    if sys.platform != "linux":
        return
    ranges = []
    for tensor in tensors:
        storage = tensor.untyped_storage()
        size = storage.nbytes()
        if not size:
            continue
        address = storage.data_ptr()
        start = address // mmap.PAGESIZE * mmap.PAGESIZE
        end = (address + size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
        ranges.append((start, end))
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    libc = ctypes.CDLL(None, use_errno=True)
    madvise = libc.madvise
    madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    madvise.restype = ctypes.c_int
    # Range reads warm the file cache, but the consumer has a new mapping.
    # Faulting its pages during a large host-to-device copy can stall the transfer.
    advice = (
        (mmap.MADV_SEQUENTIAL, _MADV_POPULATE_READ)
        if populate
        else (mmap.MADV_SEQUENTIAL,)
    )
    for start, end in merged:
        for hint in advice:
            if madvise(start, end - start, hint) == 0:
                continue
            error = ctypes.get_errno()
            # Older kernels reject POPULATE_READ with EINVAL. Keep demand paging
            # available, but surface unexpected failures such as memory pressure.
            if hint == _MADV_POPULATE_READ and error not in (
                errno.EINVAL,
                errno.ENOSYS,
                errno.EOPNOTSUPP,
            ):
                logger.warning(
                    f"MADV_POPULATE_READ failed for {end - start} checkpoint bytes "
                    f"({os.strerror(error)}). Continuing with demand paging."
                )
            else:
                logger.debug(f"Checkpoint madvise({hint}) failed: {os.strerror(error)}")


def safetensors_weights_iterator(
    hf_weights_files: list[str],
    is_all_weights_sharded: bool = False,
    decryption_key: str | None = None,
    prefetch: bool = False,
    prefetch_num_threads: int = 8,
    *,
    local_rank: int,
    local_world_size: int,
    prefetch_run_dir: str | None = None,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Iterate over the weights in the model safetensor files.

    If is_all_weights_sharded is True, it uses more optimize read by reading an
    entire file instead of reading each tensor one by one.

    If prefetch is True, shards are sequentially read into the OS page cache a
    bounded window ahead of this iterator (see CheckpointPrefetcher),
    paced by how fast the caller actually consumes the yielded tensors. The
    pacing only works if the caller loads weights while iterating instead of
    draining the iterator into a list first.
    """
    if decryption_key:
        yield from safetensors_encrypted_weights_iterator(
            hf_weights_files, is_all_weights_sharded, decryption_key
        )
        return

    enable_tqdm = (
        not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    )
    prefetcher = None
    if prefetch:
        prefetcher = CheckpointPrefetcher(
            hf_weights_files,
            num_threads=prefetch_num_threads,
            local_rank=local_rank,
            local_world_size=local_world_size,
            prefetch_run_dir=prefetch_run_dir,
        )
        prefetcher.start()

    try:
        for file_idx, st_file in enumerate(
            tqdm(
                hf_weights_files,
                desc="Loading safetensors checkpoint shards",
                disable=not enable_tqdm,
                bar_format=_BAR_FORMAT,
            )
        ):
            if prefetcher is not None:
                prefetcher.wait_file(file_idx)
            result = safetensors.torch.load_file(st_file, device="cpu")
            if prefetcher is not None:
                _advise_checkpoint_mapping(
                    result.values(), populate=prefetcher.can_populate_mapping(file_idx)
                )
            yield from result.items()
            if prefetcher is not None:
                prefetcher.advance(file_idx)
    finally:
        if prefetcher is not None:
            prefetcher.close()


def safetensors_filtered_weights_iterator(
    hf_weights_files: list[str],
    accept: Callable[[str], bool] | None,
    prefetch: bool = False,
    prefetch_num_threads: int = 8,
    *,
    local_rank: int,
    local_world_size: int,
    prefetch_run_dir: str | None = None,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Yield accepted tensors one at a time via ``get_tensor``, never load_file.

    Used when a model must skip huge tables (Engram embed) that share a shard
    with ordinary weights. Rejected keys are not materialized.
    """
    from tokenspeed.runtime.model_loader.object_store import (
        RemoteSafetensorsFile,
        is_object_store_uri,
    )

    enable_tqdm = (
        not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    )
    prefetcher = None
    if prefetch:
        prefetcher = CheckpointPrefetcher(
            hf_weights_files,
            num_threads=prefetch_num_threads,
            local_rank=local_rank,
            local_world_size=local_world_size,
            prefetch_run_dir=prefetch_run_dir,
        )
        prefetcher.start()
    try:
        for file_idx, st_file in enumerate(
            tqdm(
                hf_weights_files,
                desc="Loading safetensors checkpoint shards",
                disable=not enable_tqdm,
                bar_format=_BAR_FORMAT,
            )
        ):
            if prefetcher is not None:
                prefetcher.wait_file(file_idx)
            with (
                nullcontext(RemoteSafetensorsFile(st_file))
                if is_object_store_uri(st_file)
                else safe_open(st_file, framework="pt", device="cpu")
            ) as handle:
                for key in handle.keys():
                    if accept is not None and not accept(key):
                        continue
                    yield key, handle.get_tensor(key)
            if prefetcher is not None:
                prefetcher.advance(file_idx)
    finally:
        if prefetcher is not None:
            prefetcher.close()


# Bounds a corrupt length prefix; real headers are a few hundred KB.
_MAX_SAFETENSORS_HEADER_BYTES = 128 * 1024 * 1024


class CheckpointRowShard(NamedTuple):
    """A local destination for rows ``[start, end)`` of a checkpoint matrix.

    ``copy_rows(part, local_start)`` writes a row slice into ``parameter`` at
    ``local_start`` rows past ``start``.
    """

    parameter: torch.nn.Parameter
    global_rows: int
    start: int
    end: int
    copy_rows: Callable[[torch.Tensor, int], None]


def safetensors_tensor_shapes(
    hf_weights_files: list[str],
) -> dict[str, tuple[int, ...]]:
    """Return each tensor's shape as the shards' headers declare it.

    Reads each shard's JSON header and checks the declared data extent,
    so a caller can refuse a checkpoint before loading any of it. A shard
    whose header will not parse, or whose file is shorter than the data its
    header declares (truncated, or still being written), raises ``ValueError``.
    """
    from tokenspeed.runtime.model_loader.object_store import (
        RemoteSafetensorsFile,
        is_object_store_uri,
    )

    shapes: dict[str, tuple[int, ...]] = {}
    for path in hf_weights_files:
        try:
            if is_object_store_uri(os.fspath(path)):
                shapes.update(RemoteSafetensorsFile(path).tensor_shapes())
                continue
            with open(path, "rb") as f:
                (header_len,) = struct.unpack("<Q", f.read(8))
                if header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                    raise ValueError(f"header claims {header_len} bytes")
                header = json.loads(f.read(header_len))
            if not isinstance(header, dict):
                raise ValueError("header is not a JSON object")
            data_end = 0
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                shapes[name] = tuple(int(dim) for dim in meta["shape"])
                data_end = max(data_end, int(meta["data_offsets"][1]))
            declared = 8 + header_len + data_end
            on_disk = os.path.getsize(path)
            if on_disk < declared:
                raise ValueError(f"{on_disk} bytes on disk, header declares {declared}")
        except (OSError, ValueError, LookupError, TypeError, struct.error) as e:
            raise ValueError(f"{path}: unreadable safetensors shard ({e})") from e
    return shapes


_MIN_RUNAI_STREAMER_VERSION = "0.16.1"


def _cuda_distributed_backend(backend: str) -> str:
    """Return the backend serving CUDA from a torch.distributed backend string.

    Handles both single-backend strings (``"nccl"``) and composite strings
    such as ``"cpu:gloo,cuda:nccl"``.
    """
    if ":" not in backend:
        return backend.strip().lower()
    for entry in backend.split(","):
        device, sep, name = entry.partition(":")
        if sep and device.strip().lower() == "cuda":
            return name.strip().lower()
    return ""


def _require_runai_streamer_version(runai_mod: Any) -> None:
    """Verify the installed ``runai-model-streamer`` meets the minimum version."""
    version_str = getattr(runai_mod, "__version__", None)
    if version_str is None:
        try:
            version_str = importlib.metadata.version("runai-model-streamer")
        except importlib.metadata.PackageNotFoundError as e:
            raise ImportError(
                f"runai_streamer requires runai-model-streamer>="
                f"{_MIN_RUNAI_STREAMER_VERSION} with package version metadata."
            ) from e
    try:
        parsed = Version(str(version_str))
    except InvalidVersion as e:
        raise ImportError(
            f"runai_streamer requires runai-model-streamer>="
            f"{_MIN_RUNAI_STREAMER_VERSION}; unable to parse installed version "
            f"{version_str!r}."
        ) from e
    if parsed < Version(_MIN_RUNAI_STREAMER_VERSION):
        raise ImportError(
            f"runai_streamer requires runai-model-streamer>="
            f"{_MIN_RUNAI_STREAMER_VERSION}, found {version_str!r}."
        )


def runai_streamer_weights_iterator(
    hf_weights_files: list[str],
    *,
    distributed: bool,
    distributed_scope: str | None,
    weight_name_filter: Callable[[str], bool] | None,
    index_weight_map: dict[str, str] | None,
    concurrency: int | None = None,
    memory_limit: int | None = None,
    remote_file_factory: Callable[[str], Any] | None = None,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Stream safetensors weights via ``runai_model_streamer.SafetensorsStreamer``.

    Requires ``runai-model-streamer>=0.16.1`` (for explicit ``device`` and
    ``is_distributed`` support on ``stream_files``). Supports local file paths
    as well as ``gs://`` and ``s3://`` object-store URIs. When
    ``weight_name_filter`` rejects some tensors in a remote shard (for example,
    a large host-resident embedding table sharing a shard with small projection
    weights), accepted tensors from that mixed shard are fetched directly via
    byte-range reads so rejected tables are never streamed into memory.

    When ``distributed`` is True, ``distributed_scope`` must be ``"local"``
    (``RUNAI_STREAMER_DIST_GLOBAL=0``, intra-node broadcast) or ``"global"``
    (``RUNAI_STREAMER_DIST_GLOBAL=1``, cross-host broadcast across the default
    NCCL process group). Distributed streaming requires CUDA and a multi-rank
    process group with NCCL serving CUDA, and sets ``RUNAI_STREAMER_DIST=1``
    alongside ``device="cuda:<current_device>"`` so Run:ai does not fall back to
    non-distributed streaming on composite ``torch.distributed`` backends (note
    ``runai-model-streamer`` 0.16.1 still retains an internal free-VRAM fallback
    when available CUDA memory is below ``2 * max_chunk``). In both distributed
    and non-distributed modes, every yielded tensor is copied out of Run:ai's
    reusable staging buffers to standalone CPU storage so callers that stash
    tensors across iterations never alias overwritten memory or pin streamer
    buffers.
    """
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

    try:
        import runai_model_streamer
        from runai_model_streamer import SafetensorsStreamer
    except ImportError as e:
        raise ImportError(
            f"runai_streamer load format requires runai-model-streamer>="
            f"{_MIN_RUNAI_STREAMER_VERSION}; install runai-model-streamer "
            "(and runai-model-streamer-gcs or runai-model-streamer-s3 for "
            "object-store URIs)."
        ) from e
    _require_runai_streamer_version(runai_model_streamer)

    from tokenspeed.runtime.model_loader.object_store import (
        RemoteSafetensorsFile,
        is_object_store_uri,
    )

    stream_files: list[str] = []
    range_read_shards: list[str] = []

    if weight_name_filter is not None and index_weight_map is not None:
        by_shard: dict[str, list[str]] = {}
        for weight_name, shard_name in index_weight_map.items():
            by_shard.setdefault(shard_name, []).append(weight_name)
        for path in hf_weights_files:
            if is_object_store_uri(path):
                shard_name = path.rsplit("/", 1)[-1]
                shard_weights = by_shard.get(shard_name)
                if shard_weights:
                    accepted = [w for w in shard_weights if weight_name_filter(w)]
                    if len(accepted) < len(shard_weights):
                        if accepted:
                            range_read_shards.append(path)
                        continue
            stream_files.append(path)
    else:
        stream_files = list(hf_weights_files)

    env_overrides: dict[str, str] = {}
    if concurrency is not None:
        env_overrides["RUNAI_STREAMER_CONCURRENCY"] = str(concurrency)
    if memory_limit is not None:
        env_overrides["RUNAI_STREAMER_MEMORY_LIMIT"] = str(memory_limit)

    stream_device = "cpu"
    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "runai_streamer distributed=True requires CUDA; refusing to "
                "silently downgrade to non-distributed streaming."
            )
        if (
            not torch.distributed.is_initialized()
            or torch.distributed.get_world_size() <= 1
        ):
            raise RuntimeError(
                "runai_streamer distributed=True requires an initialized "
                "multi-rank torch.distributed process group; refusing to "
                "silently downgrade to non-distributed streaming."
            )
        backend = torch.distributed.get_backend()
        if _cuda_distributed_backend(backend) != "nccl":
            raise RuntimeError(
                "runai_streamer distributed=True requires an NCCL CUDA backend "
                f"in torch.distributed, got {backend!r}."
            )
        stream_device = f"cuda:{torch.cuda.current_device()}"
        env_overrides["RUNAI_STREAMER_DIST"] = "1"
        env_overrides["RUNAI_STREAMER_DIST_GLOBAL"] = (
            "1" if distributed_scope == "global" else "0"
        )

    if stream_files:
        try:
            with ExitStack() as stack:
                # Run:ai reads these env vars when opening the streamer and
                # scheduling files; restore process-wide os.environ before the
                # first yield so concurrent threads do not observe mutations.
                saved_env: dict[str, str | None] = {
                    k: os.environ.get(k) for k in env_overrides
                }
                try:
                    os.environ.update(env_overrides)
                    streamer = stack.enter_context(SafetensorsStreamer())
                    streamer.stream_files(
                        stream_files,
                        device=stream_device,
                        is_distributed=distributed,
                    )
                finally:
                    for k, prev in saved_env.items():
                        if prev is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = prev
                for name, tensor in streamer.get_tensors():
                    if weight_name_filter is not None and not weight_name_filter(name):
                        continue
                    # Run:ai yields views into reusable staging buffers (bounded
                    # CPU chunks under memory_limit, or CUDA receive buffers
                    # under distributed broadcast) that are overwritten as
                    # iteration advances. Copy out to standalone CPU storage so
                    # callers that stash tensors across iterations never alias
                    # overwritten memory and no CUDA staging buffer stays pinned.
                    tensor = (
                        tensor.detach().cpu()
                        if tensor.is_cuda
                        else tensor.detach().clone()
                    )
                    yield name, tensor
        finally:
            if distributed and torch.cuda.is_available():
                torch.cuda.empty_cache()

    open_remote_file = (
        RemoteSafetensorsFile if remote_file_factory is None else remote_file_factory
    )
    for path in range_read_shards:
        remote_file = open_remote_file(path)
        # Derive accepted tensor names from the shard header rather than the
        # index alone so tensors omitted from model.safetensors.index.json are
        # never dropped relative to full-shard streaming or local loading.
        accepted_names = [
            name
            for name in remote_file.keys()
            if weight_name_filter is None or weight_name_filter(name)
        ]
        logger.info(
            f"Reading {len(accepted_names)} filtered tensor(s) from {path} "
            "via byte-range requests instead of full-shard streaming."
        )
        for name in accepted_names:
            yield name, remote_file.get_tensor(name)


@contextmanager
def open_safetensors_slice(
    checkpoint_dir: str,
    shard_name: str,
    tensor_name: str,
    *,
    remote_file_cache: dict[str, Any] | None = None,
):
    """Yield a lazy CPU slice handle for ``tensor_name`` in ``shard_name``.

    Uses local ``safetensors.safe_open`` when the shard exists on disk; falls back
    to byte-range object-store reads when ``checkpoint_dir`` is an object-store
    URI or a synced metadata directory carrying its source URI. When
    ``remote_file_cache`` is supplied, open ``RemoteSafetensorsFile`` handles are
    reused by shard URI so repeated slice reads from the same shard download its
    header only once.
    """
    from tokenspeed.runtime.model_loader.object_store import (
        RemoteSafetensorsFile,
        is_object_store_uri,
        join_object_store_uri,
        read_source_uri,
    )

    def _get_remote_file(remote_uri: str) -> RemoteSafetensorsFile:
        if remote_file_cache is not None:
            cached = remote_file_cache.get(remote_uri)
            if cached is None:
                cached = RemoteSafetensorsFile(remote_uri)
                remote_file_cache[remote_uri] = cached
            return cached
        return RemoteSafetensorsFile(remote_uri)

    if is_object_store_uri(checkpoint_dir):
        remote_uri = join_object_store_uri(checkpoint_dir, shard_name)
        yield _get_remote_file(remote_uri).get_slice(tensor_name)
        return

    local_shard = os.path.join(checkpoint_dir, shard_name)
    if os.path.isfile(local_shard):
        with safe_open(local_shard, framework="pt", device="cpu") as handle:
            yield handle.get_slice(tensor_name)
        return

    source_uri = read_source_uri(checkpoint_dir)
    if source_uri is not None:
        remote_uri = join_object_store_uri(source_uri, shard_name)
        yield _get_remote_file(remote_uri).get_slice(tensor_name)
        return

    raise FileNotFoundError(
        f"Safetensors shard {shard_name!r} not found under {checkpoint_dir!r}"
    )


def pt_weights_iterator(
    hf_weights_files: list[str],
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Iterate over the weights in the model bin/pt files."""
    enable_tqdm = (
        not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    )
    for bin_file in tqdm(
        hf_weights_files,
        desc="Loading pt checkpoint shards",
        disable=not enable_tqdm,
        bar_format=_BAR_FORMAT,
    ):
        state = torch.load(bin_file, map_location="cpu")
        yield from state.items()
        del state
        torch.cuda.empty_cache()


def bind_checkpoint_dir(model: torch.nn.Module, checkpoint_dir: str) -> None:
    """Record the checkpoint directory on the model for the weight-loading pass."""
    model._checkpoint_dir = checkpoint_dir


def default_weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    """Default weight loader."""
    if param.numel() == 1 and loaded_weight.numel() == 1:
        # Sometimes scalar values aren't considered tensors with shapes
        # so if both param and loaded_weight are a scalar,
        # "broadcast" instead of copy
        param.data.fill_(loaded_weight.item())
    else:
        if param.size() != loaded_weight.size():
            raise ValueError(
                f"Attempted to load weight ({loaded_weight.size()}) "
                f"into parameter ({param.size()})"
            )

        param.data.copy_(loaded_weight)


def bind_or_copy(existing: torch.Tensor | None, derived: torch.Tensor) -> torch.Tensor:
    """Keep a derived weight's storage across live weight updates.

    Derived weights such as the absorbed MLA ``w_kc``/``w_vc`` are rebuilt
    from the loaded parameters after every load. Captured CUDA graphs hold the
    address of the tensor the model used at capture time, so a live update
    must write the new values into that tensor rather than rebind the
    attribute. Returns ``derived`` on the first build (``existing`` is None),
    otherwise copies it into ``existing`` and returns ``existing``.

    Raises:
        ValueError: ``existing`` and ``derived`` differ in shape, dtype or
            device. A live update rewrites values, never geometry; silently
            rebinding would leave captured graphs on the old tensor.
    """
    if existing is None:
        return derived
    if (
        existing.shape != derived.shape
        or existing.dtype != derived.dtype
        or existing.device != derived.device
    ):
        raise ValueError(
            "derived weight changed geometry across a live update: existing "
            f"{tuple(existing.shape)!s}/{existing.dtype!s}/{existing.device!s}, "
            f"derived {tuple(derived.shape)!s}/{derived.dtype!s}/{derived.device!s}"
        )
    existing.copy_(derived)
    return existing


LoaderFunction = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def sharded_weight_loader(shard_axis: int, tp_rank: int) -> LoaderFunction:
    """Create a weight loader that shards the weights along the given axis"""

    def loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        shard_size = param.data.shape[shard_axis]
        start_idx = tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(shard_axis, start_idx, shard_size)

        return default_weight_loader(param, loaded_weight)

    return loader


@torch.no_grad()
def initialize_dummy_weights(
    model: torch.nn.Module,
    low: float = -1e-3,
    high: float = 1e-3,
    seed: int = 1234,
    *,
    exclude_data_ptrs: set[int] | None = None,
) -> None:
    """Initialize model weights with random values.

    The model weights must be randomly initialized for accurate performance
    measurements. Additionally, the model weights should not cause NaNs in the
    forward pass. We empirically found that initializing the weights with
    values between -1e-3 and 1e-3 works well for most models.

    We use per-parameter random seed, so that dummy weights are consistent,
    even if the model is partitioned across multiple devices. When the seed
    is fixed, the random values generated by this function only depends on
    the parameter's number of elements and its data type.

    Non-empty parameters whose ``data_ptr()`` values appear in
    ``exclude_data_ptrs`` are skipped without modification (matching by storage
    pointer rather than ``Parameter`` object identity, since managed parameters
    and their ``.data`` views share storage); ``None`` disables exclusions. The
    state dict is walked with ``keep_vars=True`` so the live ``Parameter``
    objects, and their ``dummy_initializer`` attributes, stay visible.
    Parameters with a ``dummy_initializer`` are left to
    initialize_dummy_integer_weights, which runs their custom initialization
    before post-processing.
    """
    # Custom initializers run once, before post-processing, in
    # initialize_dummy_integer_weights, which walks parameters only. Preserve
    # their values and derived copies on both generic fills, including coupled
    # quantized weights and scales; tagged buffers stay on the generic path.
    for param in model.state_dict(keep_vars=True).values():
        if (
            isinstance(param, torch.nn.Parameter)
            and getattr(param, "dummy_initializer", None) is not None
        ):
            continue
        if (
            exclude_data_ptrs is not None
            and param.numel()
            and param.data_ptr() in exclude_data_ptrs
        ):
            continue
        if torch.is_floating_point(param):
            generator = torch.Generator(device=param.data.device)
            generator.manual_seed(seed)
            if torch.finfo(param.data.dtype).bits < 16:
                # uniform_ doesn't support < 16-bit datatypes (FP8)
                dtype = param.data.dtype
                tmp_param = param.data.to(torch.float16)
                tmp_param = tmp_param.uniform_(low, high, generator=generator).to(dtype)
                param.data.copy_(tmp_param)
            else:
                param.uniform_(low, high, generator=generator)


def initialize_dummy_integer_weights(model: torch.nn.Module, seed: int = 1234) -> None:
    """Give integer parameters valid values in place of checkpoint data.

    Integer parameters hold packed weights, E8M0 scale bytes and index tables,
    where uninitialized memory can decode to inf or NaN or index out of range.
    They are zeroed, which is valid for all three. A parameter can set
    ``dummy_initializer(param, generator)`` when zero is valid but
    unrepresentative, such as an expert-id table that would send every token
    to one expert. A floating-point parameter that post-processing checks,
    such as a scale that starts as NaN until the checkpoint fills it, can set
    one too; other floating-point parameters are left as they are.
    """
    for param in model.parameters():
        initializer = getattr(param, "dummy_initializer", None)
        if initializer is None:
            if not torch.is_floating_point(param):
                param.data.zero_()
            continue
        generator = torch.Generator(device=param.data.device)
        generator.manual_seed(seed)
        initializer(param, generator)


def record_non_unit_kv_scales(
    weights: Iterable[tuple[str, torch.Tensor]], rejected: list[str]
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Pass weights through without their KV-cache scales, appending each one
    other than one to ``rejected``: a weight update never changes the scales
    an FP8 KV cache was loaded with."""
    for name, tensor in weights:
        if name.endswith(KV_CACHE_SCALE_SUFFIXES):
            if not bool(torch.all(tensor == 1)):
                rejected.append(f"{name}={tensor.flatten()[:4].tolist()}")
            continue
        yield name, tensor


def split_kv_cache_scales(
    weights: Iterable[tuple[str, torch.Tensor]], scales: dict[str, torch.Tensor]
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Pass checkpoint weights through without their KV-cache scales,
    collecting each one other than one into ``scales`` by checkpoint name."""
    for name, tensor in weights:
        if name.endswith(KV_CACHE_SCALE_SUFFIXES):
            if not bool(torch.all(tensor == 1)):
                # Read after the stream ends, which owns ``tensor`` only until
                # the next one is requested.
                scales[name] = tensor.clone()
            continue
        yield name, tensor


def non_unit_kv_scale_message(rejected: list[str]) -> str:
    return (
        f"checkpoint KV-cache scales {', '.join(rejected)}; "
        "only unit KV-cache scales are supported"
    )


def require_unit_kv_scale_file(path: str) -> None:
    """Reject a ``--quantization-param-path`` file with a KV scale other than one."""
    try:
        with open(path) as f:
            scaling_factor = json.load(f)["kv_cache"]["scaling_factor"]
        scales = [
            (tp_rank, layer, float(scale))
            for tp_rank, layer_scales in scaling_factor.items()
            for layer, scale in layer_scales.items()
        ]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise ValueError(
            f"{path}: expected a JSON file with kv_cache.scaling_factor "
            f"{{tp_rank: {{layer: scale}}}} ({e!r})"
        ) from e
    for tp_rank, layer, scale in scales:
        if scale != 1.0:
            raise ValueError(
                f"{path}: KV-cache scale {scale} for TP rank {tp_rank} layer "
                f"{layer}; only unit KV-cache scales are supported"
            )


def mamba_v2_sharded_weight_loader(
    shard_spec: list[tuple[int, int, float]],
    tp_size: int,
    tp_rank: int,
) -> LoaderFunction:
    """Create a weight loader for mamba v2. This ensures that the projections
    are correctly sharded so that they can be split into x, B, C. It also
    ensures the the all the groups corresponding to a head shard is placed
    together with it.
    """

    def loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:

        # - track boundary of (sharded) param, and loaded_weight, respectively
        boundary, loaded_boundary = 0, 0

        # - iterate over the shard specs
        for full_dim, extra, duplicate_groups in shard_spec:
            # - full dim is the model dim (before TP).
            # - extra > 0, means there is expected overall increase
            #   of dimensions. This is so because of replication.
            # - ratio is used map the tp_rank to the actual shard
            #   rank. This is useful when there is replication of
            #   groups to accompany head shards.

            # - size of the loaded shard
            shard_size = full_dim // tp_size

            # - compute the rank into the loaded shard.
            # - if there is replication, different TP shards will
            #   take from the same rank.
            #  currently we only support duplication
            # in the case where num_groups == 1
            rank = 0 if duplicate_groups else tp_rank

            # - leftmost boundary index into loaded weight.
            loaded_skip = rank * shard_size
            loaded_start_idx = loaded_boundary + loaded_skip

            # - take these many dims from the loaded weight.
            take = min(shard_size, full_dim - extra - loaded_skip)

            # - always shard on dim 0
            # - the ignore is for a mundane mypy error as it does not
            #   seem to handle slices well.
            # https://github.com/python/mypy/issues/2410
            param.data[
                boundary : (boundary + take), ...  # type: ignore[misc]
            ] = loaded_weight[
                loaded_start_idx : (loaded_start_idx + take)  # type: ignore[misc]
            ]  # type: ignore[misc]

            # move indexing boundaries
            boundary += shard_size
            loaded_boundary += full_dim - extra

    return loader
