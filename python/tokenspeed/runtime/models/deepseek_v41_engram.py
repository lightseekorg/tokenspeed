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

"""DeepSeek V4.1 Engram, with caller-owned history and FP8-resident tables.

Integration contract:
* Construct one EngramHashState from the text config and the actual tokenizer.
  Its immutable input_parameters are borrowed by runtime preparation, which
  resolves raw previous-three IDs and computes hashes before model execution.
  -1 denotes a sequence boundary or a nonparticipating (e.g. image) token.
* Input preparation owns these small windows, including pending overlap tokens
  and the current speculative branch. Refresh pointer-stable input buffers for
  eager and graph forwards alike. Models receive prepared hashes and masks;
  never put request tensors in ForwardContext.
* Hidden states, hashes and masks share the query row layout. Without QCP they
  are replicated within mapping.attn.tp_group; QCP lookup gathers hash IDs and
  reduce-scatters the table contributions back to local query rows.
  GPU-resident tables are row-sharded across attention TP and all-reduced,
  shared through an Engram group (``EngramGroup``), or peer-sharded across
  peer GPUs' HBM over CUDA VMM (``EngramPeerGpuAlloc`` / ``EngramPeerGpuBinding``).
  In both full-table VMM modes every process maps all packed row shards at one
  virtual address, loads only its owned rows from the checkpoint, and gathers
  MXFP8 rows directly with no collective.
  Host tables keep one packed [codes | scales] row per entry in host memory
  and gather through UVA. ``shared`` tables live in host-NUMA cuMem memory,
  which GPUs map with 2 MiB pages rather than a tmpfs file's 4-64 KiB base
  pages, and the ranks of a host map one copy (EngramHostAlloc). Otherwise
  they stay in a registered shared file or anonymous memory, whose GPU
  registrations are released before the memory is freed. When a rank holds
  every row it looks up, the gather emits wkv's MXFP8 input directly.
  ``shared`` keeps one full copy per node and skips the lookup all-reduce.
  ``sharded`` keeps a host shard per attention-TP rank and retains the all-reduce.
  ``auto`` selects sharded when attention TP > 1. Output matches the GPU path.
* Intercept embed.weight/scale BEFORE a generic GPU weight iterator. Open the
  safetensors file on CPU, pass get_slice(name) to embed.load_sharded(), and mark
  the corresponding runtime parameter name loaded. GPU and host-sharded tables
  copy local rows; shared host tables copy every row on the writer rank.
  Do not cast the model wholesale to BF16: table codes/scales must stay bytes.
* wkv uses the caller-selected V4.1 Linear method for checkpoint scale
  expansion, hardware storage and post-load preparation. Engram owns the
  embedding loader and projection aliases, not a second projection loader.
  checkpoint_weight_aliases() maps raw checkpoint names, including
  wkv.scale, without renaming the embedding's per-row embed.scale.
"""

from __future__ import annotations

import atexit
import ctypes
import ctypes.util
import json
import math
import os
import shutil
import sys
import tempfile
import time
import weakref
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import TypeAlias

import numpy as np
import torch
from sympy import isprime
from tokenizers import Regex, normalizers
from tokenspeed_kernel import host_memory, peer_memory
from tokenspeed_kernel.ops.communication.fabric import (
    FabricRowAllocator,
    fabric_allocation_supported,
    host_identity,
)
from tokenspeed_kernel.ops.embedding import host_gather
from tokenspeed_kernel.ops.metadata.ngram import (
    NGramHashParams,
    engram_hash_reciprocals,
)
from tokenspeed_kernel.platform import current_platform
from torch import nn

from tokenspeed.runtime.distributed import Mapping
from tokenspeed.runtime.distributed.comm_ops import (
    all_reduce,
    prepare_all_reduce_lane,
    token_all_gather_rows,
    token_reduce_scatter,
)
from tokenspeed.runtime.execution.query_shard import QueryShardPlan
from tokenspeed.runtime.layers.dense.fp8 import (
    Fp8LinearMethod,
    fp8_activation_scale_layouts,
)
from tokenspeed.runtime.layers.linear import ReplicatedLinear
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.quantization.fp8 import Mxfp8Config
from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
from tokenspeed.runtime.utils import get_colorful_logger
from tokenspeed.runtime.utils.env import global_server_args_dict

logger = get_colorful_logger(__name__)

_ENGRAM_EMBED_SUFFIXES = (".engram.embed.weight", ".engram.embed.scale")


def is_engram_embed_checkpoint_name(name: str) -> bool:
    """True for the two huge FP8 table tensors that must not be load_file'd."""
    return name.endswith(_ENGRAM_EMBED_SUFFIXES)


def build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """Return raw-ID to normalized-ID lookup and its multiplier-defining size.

    ``tokenizer`` must expose the fast ``backend_tokenizer``; decoding deliberately
    includes special tokens and does not use HF whitespace cleanup.
    """
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = tokenizer.backend_tokenizer
    key_to_id: dict[str, int] = {}
    lookup = []
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        key = (
            backend.id_to_token(token_id)
            if "\ufffd" in text
            else normalizer.normalize_str(text) or text
        )
        lookup.append(key_to_id.setdefault(key, len(key_to_id)))
    return lookup, len(key_to_id)


def compute_hash_multipliers(
    layer_ids: tuple[int, ...], max_ngram_size: int, tokenizer_vocab_size: int
) -> torch.Tensor:
    """Return CPU int64 [layers, lookbacks] odd multipliers, using reference RNG."""
    if not layer_ids or max_ngram_size < 2 or tokenizer_vocab_size < 1:
        raise ValueError(
            "Engram requires layers, at least two lookbacks and a vocabulary"
        )
    bound = max(1, (np.iinfo(np.int64).max // tokenizer_vocab_size) // 2)
    return torch.from_numpy(
        np.stack(
            [
                np.random.default_rng(10007 * layer_id).integers(
                    low=0, high=bound, size=(max_ngram_size,), dtype=np.int64
                )
                * 2
                + 1
                for layer_id in layer_ids
            ]
        )
    )


@dataclass(frozen=True)
class EngramLayout:
    """Prime bucket geometry in checkpoint layer/ngram/head order."""

    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    max_ngram_size: int
    n_heads: int
    head_dim: int
    primes: tuple[tuple[tuple[int, ...], ...], ...]

    @classmethod
    def from_config(cls, config) -> EngramLayout:
        """Build and validate geometry from a V4.1 text config, not its wrapper."""
        layer_ids = tuple(config.engram_layer_ids)
        rows = tuple(config.engram_num_embeddings)
        if (
            not layer_ids
            or len(set(layer_ids)) != len(layer_ids)
            or len(rows) != len(layer_ids)
            or config.engram_max_ngram_size != 4
            or config.engram_n_heads < 1
            or config.engram_vocab_size < 2
            or config.engram_head_dim < 32
            or config.engram_head_dim % 32
        ):
            raise ValueError(
                "Invalid V4.1 Engram geometry (requires max ngram=4 and 32-wide blocks)"
            )
        primes, seen = [], set()
        for _ in layer_ids:
            per_ngram = []
            for _ in range(config.engram_max_ngram_size - 1):
                current, sizes = config.engram_vocab_size - 1, []
                for _ in range(config.engram_n_heads):
                    current += 1
                    while current in seen or not isprime(current):
                        current += 1
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        expected_rows = tuple(sum(sum(heads) for heads in layer) for layer in primes)
        if rows != expected_rows:
            raise ValueError(
                f"Engram table rows {rows} do not match prime buckets {expected_rows}"
            )
        return cls(
            layer_ids=layer_ids,
            num_embeddings=rows,
            max_ngram_size=config.engram_max_ngram_size,
            n_heads=config.engram_n_heads,
            head_dim=config.engram_head_dim,
            primes=tuple(primes),
        )


class EngramHashState(nn.Module):
    """Immutable tokenizer/hash constants only; no per-request token cache."""

    def __init__(self, config, tokenizer, device: torch.device | str):
        super().__init__()
        self.layout = EngramLayout.from_config(config)
        token_map, vocab_size = build_compressed_token_map(tokenizer)
        if vocab_size != config.engram_compressed_vocab_size:
            raise ValueError(
                f"Engram compressed vocabulary: got {vocab_size}, expected {config.engram_compressed_vocab_size}"
            )
        if not 0 <= config.engram_pad_token_id < len(token_map):
            raise ValueError("Engram pad token is outside the tokenizer vocabulary")
        self.pad_id = token_map[config.engram_pad_token_id]
        host_primes = torch.tensor(self.layout.primes, dtype=torch.int64, device="cpu")
        primes = host_primes.to(device=device)
        flat = primes.flatten(1)
        self.register_buffer("primes", primes, persistent=False)
        self.register_buffer(
            "reciprocals",
            engram_hash_reciprocals(host_primes).to(device=device),
            persistent=False,
        )
        self.register_buffer("offsets", flat.cumsum(-1) - flat, persistent=False)
        self.register_buffer(
            "token_map",
            torch.tensor(token_map, dtype=torch.int64, device=device),
            persistent=False,
        )
        self.register_buffer(
            "multipliers",
            compute_hash_multipliers(self.layout.layer_ids, 4, vocab_size).to(
                device=device
            ),
            persistent=False,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        previous_token_ids: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Hash raw IDs [...] and lookbacks [..., 3] to [..., layers, hash columns].

        ``token_mask`` is bool [...] (False for padding/images). Past barriers and
        sequence starts are -1 in ``previous_token_ids``. Real IDs must be in the
        tokenizer vocabulary; callers must not pass clamped image placeholder IDs
        without their mask. All tensors live on the constants' device.
        """
        if (
            previous_token_ids.shape != (*input_ids.shape, 3)
            or token_mask.shape != input_ids.shape
        ):
            raise ValueError(
                "Engram IDs, previous-three window and mask shapes disagree"
            )
        if (
            token_mask.dtype != torch.bool
            or input_ids.dtype not in (torch.int32, torch.int64)
            or previous_token_ids.dtype not in (torch.int32, torch.int64)
        ):
            raise TypeError("Engram expects int32/int64 IDs and a bool token mask")
        return self.input_parameters.hash(input_ids, previous_token_ids, token_mask)

    @property
    def input_parameters(self) -> NGramHashParams:
        """Expose the current immutable buffers to executor-owned input preparation."""
        return NGramHashParams(
            self.token_map,
            self.primes,
            self.reciprocals,
            self.offsets,
            self.multipliers,
            self.pad_id,
        )


def _host_table_dir(nbytes: int) -> str:
    """Pick a writable directory with room for one Engram host-table file.

    ``/dev/shm`` is preferred when it is large enough. Docker often caps it
    at 32–64 GiB, which cannot hold a V4.1 table, so fall back to scratch.
    """
    explicit = global_server_args_dict.get("engram_host_table_dir")
    if explicit:
        return explicit
    margin = 1 << 30
    candidates = []
    if os.path.isdir("/dev/shm"):
        candidates.append("/dev/shm")
    for path in ("/scratch", "/tmp", tempfile.gettempdir()):
        if path not in candidates:
            candidates.append(path)
    for directory in candidates:
        if not os.path.isdir(directory) or not os.access(directory, os.W_OK):
            continue
        if shutil.disk_usage(directory).free >= nbytes + margin:
            return directory
    raise OSError(
        f"No filesystem with {nbytes + margin} free bytes for an Engram host table; "
        "pass --engram-host-table-dir"
    )


_HOST_TABLE_JOB_ID: str | None = None
_CREATED_HOST_FILES: list[str] = []


def _host_table_job_id() -> str:
    """Return a per-job id shared by every rank, unique across concurrent jobs."""
    global _HOST_TABLE_JOB_ID
    if _HOST_TABLE_JOB_ID is not None:
        return _HOST_TABLE_JOB_ID
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        payload = [str(os.getpid())]
        torch.distributed.broadcast_object_list(payload, src=0)
        _HOST_TABLE_JOB_ID = payload[0]
    else:
        _HOST_TABLE_JOB_ID = str(os.getpid())
    return _HOST_TABLE_JOB_ID


def _engram_host_table_path(layer_id: int, field: str, nbytes: int) -> str:
    return os.path.join(
        _host_table_dir(nbytes),
        f"ts-engram-{_host_table_job_id()}-L{layer_id}-{field}",
    )


def _is_host_table_writer(mapping: Mapping) -> bool:
    local = os.environ.get("LOCAL_RANK")
    if local is not None:
        return int(local) == 0
    return mapping.rank % max(mapping.nprocs_per_node, 1) == 0


@dataclass(frozen=True)
class EngramHostAlloc:
    """Layout and allocation of an Engram table in host memory.

    layout: ``shared`` keeps all rows on the node; ``sharded`` keeps the
        attention-TP rank's rows.
    mode: ``cumem`` puts ``shared`` tables in pinned host-NUMA memory from CUDA
        virtual memory management, which GPUs map with 2 MiB pages, and fails
        if that is unavailable; ``mmap`` keeps the registered shared file of
        several ranks or a single rank's anonymous memory; ``auto`` uses cumem
        when every rank can and mmap on every rank otherwise, and off NVIDIA
        keeps mmap without asking. ``sharded`` tables always use anonymous
        memory.
    numa: cumem placement: ``interleave`` alternates 2 GiB chunks over the
        host NUMA nodes of the GPUs the job's ranks use on that host;
        ``writer`` keeps them on the node of the writer rank's GPU. A single
        rank's table stays on its own GPU's node either way.
    """

    layout: str
    mode: str
    numa: str

    def __post_init__(self) -> None:
        if self.layout not in ("shared", "sharded"):
            raise ValueError(
                f"Engram host layout must be shared or sharded; got {self.layout!r}"
            )
        if self.layout == "sharded" and self.mode == "cumem":
            raise ValueError(
                "cuMem Engram host tables require the shared layout; sharded tables use anonymous memory"
            )
        if self.mode not in ("auto", "cumem", "mmap"):
            raise ValueError(
                f"Engram host table alloc must be auto, cumem or mmap; got {self.mode!r}"
            )
        if self.numa not in ("interleave", "writer"):
            raise ValueError(
                "Engram host table NUMA placement must be interleave or writer; "
                f"got {self.numa!r}"
            )


@dataclass(frozen=True)
class EngramPeerGpuAlloc:
    """Allocation and rendezvous configuration for peer-sharded GPU Engram tables.

    handle_type: Explicit CUDA VMM handle type: ``"fabric"`` (MNNVL/IMEX) or
        ``"posix_fd"`` (single-node Unix socket FD passing).
    rendezvous: Optional ``host:port`` or ``[ipv6]:port`` address of an
        externally hosted standalone ``TCPStore`` for cross-process peer
        sharding across independent workers. When set, ``rendezvous_id``,
        ``peer_world_size``, and ``peer_rank_offset`` must all be specified;
        when None, peers are the ranks of ``torch.distributed.group.WORLD``.
    """

    handle_type: str
    rendezvous: str | None
    rendezvous_id: str | None
    peer_world_size: int | None
    peer_rank_offset: int | None

    def __post_init__(self) -> None:
        if self.handle_type not in ("fabric", "posix_fd"):
            raise ValueError(
                "Engram peer GPU handle type must be fabric or posix_fd; "
                f"got {self.handle_type!r}"
            )
        cross = (
            self.rendezvous,
            self.rendezvous_id,
            self.peer_world_size,
            self.peer_rank_offset,
        )
        if any(field is not None for field in cross):
            if any(field is None for field in cross):
                raise ValueError(
                    "Engram cross-process peer sharding requires rendezvous, "
                    "rendezvous_id, peer_world_size, and peer_rank_offset together"
                )
            assert self.rendezvous is not None
            assert self.rendezvous_id is not None
            assert self.peer_world_size is not None
            assert self.peer_rank_offset is not None
            peer_memory.parse_host_port(self.rendezvous)
            if not self.rendezvous_id or "/" in self.rendezvous_id:
                raise ValueError(
                    "Engram rendezvous_id must be a non-empty string without '/'"
                )
            if self.peer_world_size < 1:
                raise ValueError("Engram peer_world_size must be positive")
            if self.peer_rank_offset < 0:
                raise ValueError("Engram peer_rank_offset must be non-negative")


@dataclass(frozen=True)
class EngramPeerGpuBinding:
    """Validated peer GPU allocation bound once to a live ``PeerMemoryExchange``."""

    alloc: EngramPeerGpuAlloc
    exchange: peer_memory.PeerMemoryExchange


def resolve_engram_host_alloc(tp_size: int) -> EngramHostAlloc:
    """Resolve the ordinary host table's layout and backing for this attention TP size."""
    if tp_size < 1:
        raise ValueError("Engram host layout requires a positive attention TP size")
    layout = global_server_args_dict["engram_host_table_layout"]
    if layout == "auto":
        layout = "sharded" if tp_size > 1 else "shared"
    return EngramHostAlloc(
        layout,
        global_server_args_dict["engram_host_table_alloc"],
        global_server_args_dict["engram_host_table_numa"],
    )


def resolve_engram_peer_gpu_alloc() -> EngramPeerGpuAlloc:
    """Resolve peer-sharded GPU HBM Engram allocation settings from CLI flags."""
    handle_type = global_server_args_dict["engram_gpu_peer_handle_type"]
    if handle_type is None:
        raise ValueError(
            "Peer-sharded GPU Engram tables require explicit "
            "--engram-gpu-peer-handle-type (fabric or posix_fd)"
        )
    return EngramPeerGpuAlloc(
        handle_type=handle_type,
        rendezvous=global_server_args_dict["engram_peer_rendezvous"],
        rendezvous_id=global_server_args_dict["engram_peer_rendezvous_id"],
        peer_world_size=global_server_args_dict["engram_peer_world_size"],
        peer_rank_offset=global_server_args_dict["engram_peer_rank_offset"],
    )


def bind_engram_peer_gpu(
    alloc: EngramPeerGpuAlloc,
    mapping: Mapping,
    device: torch.device | str,
) -> EngramPeerGpuBinding:
    """Connect the shared peer exchange and validate handle support across all peers."""
    if alloc.rendezvous is not None:
        assert alloc.rendezvous_id is not None
        assert alloc.peer_world_size is not None
        assert alloc.peer_rank_offset is not None
        peer_rank = alloc.peer_rank_offset + mapping.rank
        if peer_rank >= alloc.peer_world_size:
            raise ValueError(
                f"Engram peer rank {peer_rank} (offset {alloc.peer_rank_offset} + "
                f"rank {mapping.rank}) exceeds peer_world_size {alloc.peer_world_size}"
            )
        exchange: peer_memory.PeerMemoryExchange = (
            peer_memory.TCPStorePeerExchange.connect(
                alloc.rendezvous,
                rank=peer_rank,
                world_size=alloc.peer_world_size,
                rendezvous_id=alloc.rendezvous_id,
                namespace="ts-engram-peer",
            )
        )
    else:
        exchange = peer_memory.DistributedPeerExchange(
            torch.distributed.group.WORLD, namespace="ts-engram-peer"
        )
    device_index = _host_table_device_index(torch.device(device))
    local_probe = peer_memory.probe_peer_device_memory(device_index, alloc.handle_type)
    local_fabric_domain = (
        peer_memory.query_peer_fabric_domain(device_index)
        if alloc.handle_type == "fabric" and local_probe is None
        else None
    )
    gathered = exchange.all_gather_object(
        "probe", (host_identity(), local_probe, local_fabric_domain)
    )
    hosts = [int(entry[0]) for entry in gathered]
    probes = [entry[1] for entry in gathered]
    fabric_domains = (
        [entry[2] for entry in gathered] if alloc.handle_type == "fabric" else None
    )
    peer_memory.validate_peer_handle_type(
        alloc.handle_type, hosts, probes, fabric_domains
    )
    return EngramPeerGpuBinding(alloc=alloc, exchange=exchange)


def _cleanup_host_files() -> None:
    while _CREATED_HOST_FILES:
        path = _CREATED_HOST_FILES.pop()
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


atexit.register(_cleanup_host_files)


def _advise_hugepages(buffer, nbytes: int) -> None:
    """Best-effort Linux THP hint. Shared file maps often ignore it."""
    if sys.platform != "linux" or nbytes <= 0:
        return
    libc_name = ctypes.util.find_library("c")
    if libc_name is None:
        return
    libc = ctypes.CDLL(libc_name)
    madvise = getattr(libc, "madvise", None)
    if madvise is None:
        return
    madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    madvise.restype = ctypes.c_int
    # Linux MADV_HUGEPAGE=14. Failure is ignored: THP may be disabled.
    madvise(ctypes.c_void_p(int(buffer.ctypes.data)), ctypes.c_size_t(nbytes), 14)


def _create_host_file(path: str, nbytes: int) -> None:
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        os.ftruncate(fd, nbytes)
    finally:
        os.close(fd)
    _CREATED_HOST_FILES.append(path)


def _unlink_host_file(path: str) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    try:
        _CREATED_HOST_FILES.remove(path)
    except ValueError:
        pass


def _host_table_nbytes(shape: tuple[int, int], dtype: torch.dtype) -> int:
    return int(shape[0] * shape[1] * torch.empty((), dtype=dtype).element_size())


def _tensor_from_host_bytes(
    buffer, shape: tuple[int, int], dtype: torch.dtype
) -> torch.Tensor:
    tensor = torch.frombuffer(buffer, dtype=torch.uint8)
    if dtype != torch.uint8:
        tensor = tensor.view(dtype)
    return tensor.view(shape)


def _allocate_host_bytes(
    shape: tuple[int, int],
    dtype: torch.dtype,
    device: torch.device | str,
    shared_file: bool,
    path: str,
) -> tuple[torch.Tensor, object | None]:
    """Return a host uint8/fp8 table and a keep-alive for the backing store.

    Shared multi-rank tables map a job-scoped file. Rank-local host shards use
    an anonymous buffer so Linux transparent huge pages can apply.
    """
    device = torch.device(device)
    if device.type == "meta":
        return torch.empty(shape, dtype=dtype, device="meta"), None
    nbytes = _host_table_nbytes(shape, dtype)
    if shared_file:
        mmap = np.memmap(path, dtype=np.uint8, mode="r+", shape=(nbytes,))
        _advise_hugepages(mmap, nbytes)
        return _tensor_from_host_bytes(mmap, shape, dtype), mmap
    buffer = np.empty(nbytes, dtype=np.uint8)
    _advise_hugepages(buffer, nbytes)
    return _tensor_from_host_bytes(buffer, shape, dtype), buffer


# Shared cuMem tables are adapted from vLLM's Engram host tables
# (vllm/models/deepseek_v41/nvidia/ops/engram_host_table.py, Apache-2.0): one
# rank per host creates the memory, the others import it, and no rank uses it
# unless every rank succeeds. Changed here: the world group decides together,
# grouping ranks by host identity and requiring one writer per host, and a
# single rank allocates without export.

# cuMem tables are created in 2 GiB chunks, so the creator can stop before it
# drains a NUMA node, and interleaved tables alternate nodes per chunk.
_CUMEM_CHUNK_BYTES = 2 << 30
# Fraction of each NUMA node left to other allocations.
_CUMEM_NUMA_RESERVE = 0.05


def _describe_error(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _host_table_device_index(device: torch.device) -> int:
    """The CUDA device whose kernels read a host table placed for ``device``."""
    if device.type == "cuda" and device.index is not None:
        return device.index
    return torch.cuda.current_device() if torch.cuda.is_available() else 0


def _cumem_fallback(
    host_alloc: EngramHostAlloc, layer_id: int, reason: str
) -> host_memory.HostMemory | None:
    if host_alloc.mode == "cumem":
        raise RuntimeError(
            f"Engram layer {layer_id}: no host-NUMA cuMem table: {reason}"
        )
    # Ranks that share a table reach this verdict, and its reason, together,
    # so world rank 0 warns for all of them.
    first_rank = (
        not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
    )
    log = logger.warning if first_rank else logger.info
    log(
        f"Engram layer {layer_id}: host table falls back from host-NUMA cuMem to "
        "a registered mmap (--engram-host-table-alloc mmap selects it without "
        f"this warning): {reason}"
    )
    return None


def _log_cumem_table(
    layer_id: int, memory: host_memory.HostMemory, origin: str, ranks: int
) -> None:
    logger.info(
        f"Engram layer {layer_id}: host table in host-NUMA cuMem (2 MiB GPU "
        f"pages), {memory.tensor.numel() / 2**30:.2f} GiB on NUMA nodes "
        f"{list(memory.numa_nodes)!s}, {origin}, shared by {ranks} rank(s)"
    )


def _cumem_sharing_error(
    ranks: list[tuple[int, bool, int | None, str | None]],
) -> str | None:
    """Why gathered (host, writer, NUMA node, probe error) ranks cannot share."""
    errors = [f"rank {rank}: {info[3]}" for rank, info in enumerate(ranks) if info[3]]
    writers: dict[int, int] = {}
    for host, writer, _, _ in ranks:
        writers[host] = writers.get(host, 0) + int(writer)
    errors += [
        f"a host has {count} writer ranks instead of one"
        for count in writers.values()
        if count != 1
    ]
    return "; ".join(errors) or None


def _cumem_host_table(
    nbytes: int,
    host_alloc: EngramHostAlloc,
    device: torch.device,
    multi_rank: bool,
    writer: bool,
    layer_id: int,
) -> host_memory.HostMemory | None:
    """Back a shared table with host-NUMA cuMem memory, or return None for mmap.

    A single rank allocates privately on its GPU's NUMA node. Ranks sharing
    tables run three object all-gathers over the world group, in the same
    order on every rank: (host, writer, NUMA node, probe error) of each rank,
    each writer's exported memory, and each rank's failure. Each host's writer
    creates the memory and the other ranks of that host import it. Unless
    every rank succeeds, every rank closes what it mapped and falls back to
    mmap together (``auto``) or raises (``cumem``). No collective runs in mmap
    mode or, off NVIDIA, in auto mode: every rank of a job takes that branch.
    """
    if host_alloc.mode == "mmap":
        return None
    if host_alloc.mode == "auto" and not host_memory.platform_supported():
        # No rank can have cuMem host memory here; nothing to probe or report.
        return None
    device_index = _host_table_device_index(device)
    if not multi_rank:
        error = host_memory.probe_host_memory(device_index, False)
        if error is None:
            try:
                memory = host_memory.create_host_memory(
                    nbytes,
                    (host_memory.host_numa_node(device_index),),
                    device_index,
                    False,
                    _CUMEM_CHUNK_BYTES,
                    _CUMEM_NUMA_RESERVE,
                )
            except Exception as exc:
                error = _describe_error(exc)
            else:
                _log_cumem_table(layer_id, memory, "private", 1)
                return memory
        return _cumem_fallback(host_alloc, layer_id, error)
    world_size = torch.distributed.get_world_size()
    rank = torch.distributed.get_rank()
    probe = host_memory.probe_host_memory(device_index, True)
    node = host_memory.host_numa_node(device_index) if probe is None else None
    ranks = [None] * world_size
    torch.distributed.all_gather_object(ranks, (host_identity(), writer, node, probe))
    error = _cumem_sharing_error(ranks)
    if error is not None:
        return _cumem_fallback(host_alloc, layer_id, error)
    peers = [peer for peer, info in enumerate(ranks) if info[0] == ranks[rank][0]]
    creator = next(peer for peer in peers if ranks[peer][1])
    memory = exported = failure = None
    if writer:
        nodes = (
            (node,)
            if host_alloc.numa == "writer"
            else tuple(sorted({ranks[peer][2] for peer in peers}))
        )
        try:
            memory = host_memory.create_host_memory(
                nbytes,
                nodes,
                device_index,
                True,
                _CUMEM_CHUNK_BYTES,
                _CUMEM_NUMA_RESERVE,
            )
            exported = memory.export()
        except Exception as exc:
            failure = _describe_error(exc)
    shared = [None] * world_size
    torch.distributed.all_gather_object(shared, exported)
    if not writer and shared[creator] is not None:
        try:
            memory = host_memory.import_host_memory(shared[creator], device_index)
        except Exception as exc:
            failure = _describe_error(exc)
    failures = [None] * world_size
    torch.distributed.all_gather_object(failures, failure)
    errors = "; ".join(
        f"rank {peer}: {message}" for peer, message in enumerate(failures) if message
    )
    if errors:
        if memory is not None:
            memory.close()
        return _cumem_fallback(host_alloc, layer_id, errors)
    origin = "created" if writer else f"imported from rank {creator}"
    _log_cumem_table(layer_id, memory, origin, len(peers))
    return memory


def aligned_row_boundaries(
    rows: int, row_bytes: int, *, size: int, granularity: int
) -> tuple[int, ...]:
    """Return the size + 1 row boundaries of a [rows, row_bytes] packed table.

    Interior byte offsets are multiples of granularity. The final block may be partial.
    """
    if min(rows, row_bytes, size, granularity) <= 0:
        raise ValueError(
            "Engram table dimensions, group size and granularity must be positive"
        )
    block_rows = granularity // math.gcd(granularity, row_bytes)
    blocks = (rows + block_rows - 1) // block_rows
    return tuple(
        min(rows, (rank * blocks // size) * block_rows) for rank in range(size + 1)
    )


class EngramGroup:
    """Rendezvous once for GPUs serving the same immutable Engram checkpoint.

    Args:
        size: Total GPU processes in all participating engines.
        store_path: A fresh directory visible to every process in this deployment.
        device: Local CUDA device that reads the mapped rows.
        host: Allocate each shard in its local host NUMA node when true, HBM otherwise.
        timeout: Maximum wait for peers at one startup stage.
    """

    def __init__(
        self,
        size: int,
        store_path: str,
        device: torch.device,
        *,
        host: bool,
        timeout: timedelta = timedelta(minutes=30),
    ):
        if device.type != "cuda" or torch.version.cuda is None:
            raise ValueError("Engram group shards require NVIDIA CUDA devices")
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if device.index is None
            else device
        )
        self.size = size
        self.host = host
        self.ready = False
        self.timeout = timeout
        # Retain the exporting tables until every peer has finished mapping and loading.
        self._loading_tables: list[torch.Tensor] = []
        directory = Path(store_path)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        store_file = directory / "store"
        if any(entry != store_file for entry in directory.iterdir()):
            raise ValueError("Use a fresh, empty directory for each Engram group")
        self.store = torch.distributed.FileStore(str(store_file), -1)
        spec = json.dumps([size, host]).encode()
        registered = self.store.compare_set("spec", b"", spec)
        if registered != spec:
            message = "Engram settings differ between peers (size or placement)"
            # Wake members still waiting for a slot. An extra caller arriving
            # after the group filled must not abort that group's weight load.
            if self.store.add("next_rank", 0) < json.loads(registered)[0]:
                self.store.compare_set("failure", b"", message.encode())
            raise ValueError(message)
        self.rank = self.store.add("next_rank", 1) - 1
        if self.rank >= size:
            raise RuntimeError(
                "Engram group is full or stale. Use a fresh store path for each launch"
            )
        try:
            if not fabric_allocation_supported(self.device.index):
                raise RuntimeError(
                    f"Engram group rank {self.rank} cannot allocate CUDA FABRIC memory "
                    f"on {self.device}. All participants need access to the same IMEX channel."
                )
            self._allocator = FabricRowAllocator(self.device, host=host)
            gpu_uuid = str(torch.cuda.get_device_properties(self.device).uuid)
            member = json.dumps([gpu_uuid, self._allocator.granularity]).encode()
            members = [json.loads(peer) for peer in self.exchange("members", member)]
            if len({uuid for uuid, _ in members}) != size:
                raise ValueError("Engram group participants must own distinct GPUs")
            self.granularity = math.lcm(*(granularity for _, granularity in members))
        except Exception as exc:
            self._fail(exc)
            raise

    def _fail(self, exc: Exception) -> None:
        try:
            self.store.compare_set(
                "failure", b"", f"Engram group rank {self.rank}: {exc}".encode()
            )
        finally:
            self._loading_tables.clear()

    def exchange(self, stage: str, payload: bytes) -> list[bytes]:
        """Exchange payloads in rank order, reporting failed or missing owners."""
        keys = [f"{stage}/{rank}" for rank in range(self.size)]
        self.store.set(keys[self.rank], payload)
        deadline = time.monotonic() + self.timeout.total_seconds()
        while not self.store.check(keys):
            if self.store.check(["failure"]):
                raise RuntimeError(self.store.get("failure").decode())
            if time.monotonic() >= deadline:
                missing = [
                    rank for rank, key in enumerate(keys) if not self.store.check([key])
                ]
                raise TimeoutError(
                    f"Engram group timed out at {stage}, missing ranks {missing}"
                )
            time.sleep(0.05)
        if self.store.check(["failure"]):
            raise RuntimeError(self.store.get("failure").decode())
        return self.store.multi_get(keys)

    def allocate(
        self, layer: int, rows: int, width: int
    ) -> tuple[torch.Tensor, int, int, int]:
        """Return the dense view, local checkpoint row bounds, and local allocation bytes."""
        try:
            bounds = aligned_row_boundaries(
                rows, width, size=self.size, granularity=self.granularity
            )

            table, local_bytes = self._allocator.map_rows(
                bounds,
                width,
                rank=self.rank,
                granularity=self.granularity,
                exchange_handles=lambda handle: self.exchange(f"layer-{layer}", handle),
            )
            self._loading_tables.append(table)
            placement = "host NUMA" if self.host else "HBM"
            logger.info(
                f"Engram layer {layer}: {local_bytes / 2**30:.2f} GiB of {placement} on group rank {self.rank}/{self.size}"
            )
            return table, bounds[self.rank], bounds[self.rank + 1], local_bytes
        except Exception as exc:
            self._fail(exc)
            raise

    def publish_loaded(self) -> None:
        """Make completed checkpoint writes visible before any engine can serve."""
        if not self.ready:
            try:
                torch.cuda.synchronize(self.device)
                self.exchange("loaded", b"")
            except Exception as exc:
                self._fail(exc)
                raise
            self.ready = True
            self._loading_tables.clear()


def _dequant_fp8_e8m0(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    values = codes.view(torch.uint8).view(torch.float8_e4m3fn).float()
    scale = scales.view(torch.uint8).view(torch.float8_e8m0fnu).float()
    return (
        (values.unflatten(-1, (-1, 32)) * scale.unsqueeze(-1))
        .flatten(-2)
        .to(torch.bfloat16)
    )


# None selects ordinary GPU storage sharded across attention TP.
EngramStorage: TypeAlias = (
    EngramGroup | EngramHostAlloc | EngramPeerGpuAlloc | EngramPeerGpuBinding | None
)


class RowShardedEngramEmbedding(nn.Module):
    """FP8 codes and raw E8M0 scale bytes, GPU-sharded, peer-sharded, or host-resident."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        mapping: Mapping,
        device: torch.device | str,
        storage: EngramStorage,
        layer_id: int,
    ):
        super().__init__()
        if (
            num_embeddings < mapping.attn.tp_size
            or embedding_dim < 32
            or embedding_dim % 32
        ):
            raise ValueError(
                "Engram embedding requires rows per TP rank and 32-wide scale blocks"
            )
        self.group: EngramGroup | None = None
        host_alloc: EngramHostAlloc | None = None
        peer_storage: EngramPeerGpuAlloc | EngramPeerGpuBinding | None = None
        if isinstance(storage, EngramGroup):
            self.group = storage
        elif isinstance(storage, (EngramPeerGpuAlloc, EngramPeerGpuBinding)):
            peer_storage = storage
        elif isinstance(storage, EngramHostAlloc):
            host_alloc = storage
        elif storage is not None:
            raise TypeError(
                "EngramStorage must be EngramGroup, EngramHostAlloc, "
                "EngramPeerGpuAlloc, EngramPeerGpuBinding, or None; "
                f"got {type(storage).__name__}"
            )
        shared_host = host_alloc is not None and host_alloc.layout == "shared"
        peer_gpu = peer_storage is not None
        self._is_peer_gpu = peer_gpu
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.tp_group = mapping.attn.tp_group
        self.needs_tp_reduce = (
            len(self.tp_group) > 1
            and self.group is None
            and not shared_host
            and not peer_gpu
        )
        self.layer_id = layer_id
        self._mmap_keep: list[object] = []
        self._host_gpu_registered = False
        self.packed: torch.Tensor | None = None
        # The host-NUMA cuMem memory of a shared table, if it got one. The
        # packed rows' storage owns the mapping, so any view of them keeps it
        # alive after this module is gone.
        self.cumem: host_memory.HostMemory | None = None
        # Peer-sharded GPU HBM VMM mapping when storage is EngramPeerGpuBinding.
        self.peer_memory: peer_memory.PeerDeviceMemory | None = None
        resolved_device = torch.device(device)
        local_bytes = 0
        if self.group is not None:
            self.packed, self.row_start, self.row_end, local_bytes = (
                self.group.allocate(
                    layer_id, num_embeddings, embedding_dim + embedding_dim // 32
                )
            )
            self.part_num_embeddings = self.row_end - self.row_start
        elif not shared_host and not peer_gpu:
            self.part_num_embeddings = (
                num_embeddings + mapping.attn.tp_size - 1
            ) // mapping.attn.tp_size
            self.row_start = min(
                mapping.attn.tp_rank * self.part_num_embeddings, num_embeddings
            )
            self.row_end = min(
                self.row_start + self.part_num_embeddings, num_embeddings
            )
        else:
            self.part_num_embeddings = num_embeddings
            self.row_start = 0
            self.row_end = num_embeddings
        self.load_row_start = self.row_start
        self.load_row_end = self.row_end
        self._shared_writer = True
        # Host and peer-GPU tables keep each row's codes and scales side by
        # side: random-row gathers read one packed row instead of two separate
        # addresses. weight and scale are column views of it.
        if host_alloc is not None:
            shared_file = (
                shared_host
                and torch.distributed.is_initialized()
                and torch.distributed.get_world_size() > 1
            )
            self._shared_writer = not shared_file or _is_host_table_writer(mapping)
            packed_shape = (
                self.part_num_embeddings,
                embedding_dim + embedding_dim // 32,
            )
            packed_bytes = _host_table_nbytes(packed_shape, torch.uint8)
            if shared_host and resolved_device.type != "meta":
                self.cumem = _cumem_host_table(
                    packed_bytes,
                    host_alloc,
                    resolved_device,
                    shared_file,
                    self._shared_writer,
                    layer_id,
                )
            if self.cumem is not None:
                self.packed = self.cumem.tensor.view(packed_shape)
            else:
                self.packed = self._allocate_mmap_rows(
                    packed_shape, packed_bytes, device, shared_file, layer_id
                )
        elif peer_storage is not None:
            packed_shape = (
                self.part_num_embeddings,
                embedding_dim + embedding_dim // 32,
            )
            packed_bytes = _host_table_nbytes(packed_shape, torch.uint8)
            if resolved_device.type == "meta":
                self.packed = torch.empty(
                    packed_shape, dtype=torch.uint8, device="meta"
                )
            else:
                if resolved_device.type != "cuda":
                    raise ValueError(
                        "Peer-sharded GPU Engram tables require a CUDA device"
                    )
                if not isinstance(peer_storage, EngramPeerGpuBinding):
                    raise TypeError(
                        "Peer-sharded GPU Engram tables on CUDA require an "
                        "EngramPeerGpuBinding from bind_engram_peer_gpu()"
                    )
                scoped_exchange = peer_storage.exchange.scoped(f"L{layer_id}")
                device_index = _host_table_device_index(resolved_device)
                self.peer_memory = peer_memory.create_peer_device_memory(
                    packed_bytes,
                    device_index=device_index,
                    handle_type=peer_storage.alloc.handle_type,
                    exchange=scoped_exchange,
                )
                self.packed = self.peer_memory.tensor.view(packed_shape)
                local_bytes = self.peer_memory.layout.local_length
                self.load_row_start, self.load_row_end = (
                    peer_memory.plan_peer_row_range(
                        num_embeddings,
                        packed_shape[1],
                        self.peer_memory.layout,
                    )
                )
                logger.info(
                    f"Engram layer {layer_id}: peer-sharded GPU HBM table "
                    f"({peer_storage.alloc.handle_type}), "
                    f"{packed_bytes / 2**30:.2f} GiB total, "
                    f"{self.peer_memory.layout.local_length / 2**30:.2f} GiB local "
                    f"on peer {self.peer_memory.layout.peer_rank}/"
                    f"{self.peer_memory.layout.peer_world_size} "
                    f"(rows [{self.load_row_start}, {self.load_row_end}))"
                )
        if self.packed is not None:
            local_packed = (
                self.packed[self.row_start : self.row_end]
                if self.group is not None
                else self.packed
            )
            self.weight = nn.Parameter(
                local_packed[:, :embedding_dim].view(torch.float8_e4m3fn),
                requires_grad=False,
            )
            self.scale = nn.Parameter(
                local_packed[:, embedding_dim:], requires_grad=False
            )
            if peer_gpu:
                self.weight.dummy_initializer = self._init_dummy_peer_weight
                self.scale.dummy_initializer = self._init_dummy_peer_scale
        else:
            self.weight = nn.Parameter(
                torch.empty(
                    self.part_num_embeddings,
                    embedding_dim,
                    dtype=torch.float8_e4m3fn,
                    device=device,
                ),
                requires_grad=False,
            )
            self.scale = nn.Parameter(
                torch.empty(
                    self.part_num_embeddings,
                    embedding_dim // 32,
                    dtype=torch.uint8,
                    device=device,
                ),
                requires_grad=False,
            )
        self.has_full_packed_table = (
            self.packed is not None and not self.needs_tp_reduce
        )
        self.host_backed = (
            self.group.host if self.group is not None else host_alloc is not None
        )
        if (self.group is not None and not self.host_backed) or (
            self.peer_memory is not None
        ):
            # Both views share one VMM allocation, including its alignment padding.
            self.weight.engram_vmm_bytes = local_bytes
            self.scale.engram_vmm_bytes = 0
        for param in (self.weight, self.scale):
            param.weight_loader = self.weight_loader
            param.engram_row_sharded = not shared_host and not peer_gpu
            param.engram_row_start = self.load_row_start
            param.engram_row_end = self.load_row_end
        local_rows = self.row_end - self.row_start
        if self.group is None and not peer_gpu and resolved_device.type != "meta":
            self.weight.data[local_rows:].zero_()
            self.scale.data[local_rows:].fill_(127)
            if host_alloc is not None:
                self._register_host_for_gpu()

    def _init_dummy_peer_weight(
        self, param: nn.Parameter, generator: torch.Generator
    ) -> None:
        """Initialize only this peer's owned weight rows in bounded GPU chunks."""
        chunk_rows = 65536
        for start in range(self.load_row_start, self.load_row_end, chunk_rows):
            end = min(start + chunk_rows, self.load_row_end)
            chunk = (
                torch.empty(
                    (end - start, self.embedding_dim),
                    dtype=torch.float16,
                    device=param.device,
                )
                .uniform_(-1e-3, 1e-3, generator=generator)
                .to(torch.float8_e4m3fn)
            )
            param.data[start:end].copy_(chunk)

    def _init_dummy_peer_scale(
        self, param: nn.Parameter, generator: torch.Generator
    ) -> None:
        """Initialize this peer's owned scale rows to unit E8M0 (127) and barrier."""
        del generator
        chunk_rows = 65536
        for start in range(self.load_row_start, self.load_row_end, chunk_rows):
            end = min(start + chunk_rows, self.load_row_end)
            param.data[start:end].fill_(127)
        if self.peer_memory is not None:
            torch.cuda.synchronize(self.peer_memory.device_index)
            self.peer_memory.barrier("dummy-init")

    def release_peer_storage(self, *, backup: bool) -> None:
        """Release physical GPU VMM handles while keeping the VA reserved."""
        if self.peer_memory is not None:
            self.peer_memory.release_storage(backup=backup)

    def resume_peer_storage(self, *, backup: bool) -> None:
        """Reallocate and remap peer VMM handles at the same virtual address."""
        if self.peer_memory is not None:
            self.peer_memory.resume_storage(backup=backup)

    def close_peer_storage(self) -> None:
        """Permanently free peer VMM handles and virtual address at shutdown."""
        if self.peer_memory is not None:
            self.peer_memory.close()

    def _allocate_mmap_rows(
        self,
        packed_shape: tuple[int, int],
        packed_bytes: int,
        device: torch.device | str,
        shared_file: bool,
        layer_id: int,
    ) -> torch.Tensor:
        """Map the packed rows from a shared job file, or an anonymous buffer.

        Every rank sharing the table maps the writer's file before the writer
        unlinks it; the mappings keep the memory.
        """
        packed_path = ""
        if shared_file:
            packed_path = _engram_host_table_path(layer_id, "packed", packed_bytes)
            if self._shared_writer:
                _create_host_file(packed_path, packed_bytes)
            torch.distributed.barrier()
        packed, packed_mmap = _allocate_host_bytes(
            packed_shape,
            torch.uint8,
            device,
            shared_file,
            packed_path,
        )
        if packed_mmap is not None:
            self._mmap_keep.append(packed_mmap)
        if shared_file:
            torch.distributed.barrier()
            if self._shared_writer:
                _unlink_host_file(packed_path)
        return packed

    def _register_host_for_gpu(self) -> None:
        """cudaHostRegister once. Gather kernels must not register."""
        if self._host_gpu_registered:
            return
        if self.cumem is not None:
            # cuMem memory is mapped for the GPU when it is created.
            self._host_gpu_registered = True
            return
        if (
            torch.device(self.weight.device).type != "cpu"
            or not torch.cuda.is_available()
        ):
            self._host_gpu_registered = True
            return
        platform = current_platform()
        # weight and scale are views of the packed rows: register those once.
        packed = self.packed
        if not packed.is_pinned():
            platform.register_host_tensor_for_gpu_access(packed)
            weakref.finalize(
                self, platform.unregister_host_tensor_for_gpu_access, packed
            )
        self._host_gpu_registered = True

    def _apply(self, fn, recurse=True):
        if self.packed is not None:
            return self
        return super()._apply(fn, recurse)

    def _copy_rows(
        self, param: nn.Parameter, rows: torch.Tensor, local_start: int
    ) -> None:
        if self.group is not None and self.group.ready:
            raise RuntimeError("Published Engram group shards are immutable")
        if param is self.scale:
            if rows.dtype not in (torch.uint8, torch.float8_e8m0fnu):
                raise TypeError(
                    "Engram scales must be E8M0 or raw uint8 exponent bytes"
                )
            rows = rows.view(torch.uint8)
        elif rows.dtype != torch.float8_e4m3fn:
            raise TypeError("Engram table weights must stay FP8 E4M3")
        param.data[local_start : local_start + rows.shape[0]].copy_(rows)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        """Load CPU full-table views or already-local tensors without dequantization.

        The streaming loader should prefer load_sharded(): this callback cannot
        undo a full-table allocation already made by a generic weight iterator.
        """
        if param is not self.weight and param is not self.scale:
            raise ValueError("Parameter does not belong to this Engram table")
        if loaded_weight.ndim != 2 or loaded_weight.shape[1] != param.shape[1]:
            raise ValueError("Engram table weight has the wrong row width")
        rows = loaded_weight.shape[0]
        local_rows = self.load_row_end - self.load_row_start
        dest_start = self.load_row_start - self.row_start
        if rows == self.num_embeddings:
            if loaded_weight.device.type != "cpu" and (
                self.group is not None or self._is_peer_gpu or len(self.tp_group) > 1
            ):
                raise ValueError(
                    "Do not materialize a full Engram table on GPU; use load_sharded"
                )
            loaded_weight = loaded_weight[self.load_row_start : self.load_row_end]
        elif rows in (local_rows, self.part_num_embeddings):
            loaded_weight = loaded_weight[:local_rows]
        else:
            raise ValueError(
                "Engram weight is neither a full table nor this rank's row shard"
            )
        if local_rows > 0:
            self._copy_rows(param, loaded_weight, dest_start)

    def load_sharded(self, parameter_name: str, tensor_slice, chunk_rows: int) -> None:
        """Copy table rows from a CPU safetensors get_slice() in bounded chunks.

        GPU, host-sharded, and peer-sharded GPU tables copy only this rank's
        owned rows. Shared host tables copy every row on the writer rank;
        followers map the same memory.
        Args: parameter_name is 'weight' or 'scale'; tensor_slice is the global
        checkpoint tensor's lazy CPU slice; chunk_rows bounds transient host
        storage. No full tensor, remote shard, or BF16 table is allocated.
        Returns: None; the caller records the corresponding parameter as loaded.
        """
        if parameter_name not in ("weight", "scale") or chunk_rows < 1:
            raise ValueError("Expected weight/scale and a positive row chunk size")
        if not self._shared_writer:
            return
        param = self.weight if parameter_name == "weight" else self.scale
        if tuple(tensor_slice.get_shape()) != (self.num_embeddings, param.shape[1]):
            raise ValueError("Checkpoint Engram shape does not match the global table")
        for start in range(self.load_row_start, self.load_row_end, chunk_rows):
            end = min(start + chunk_rows, self.load_row_end)
            rows = tensor_slice[start:end, :]
            if rows.device.type != "cpu":
                raise ValueError("Open Engram safetensors on CPU before slicing")
            self._copy_rows(param, rows, start - self.row_start)

    def mxfp8_rows(
        self, indices: torch.Tensor, *, scale_layout: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather CUDA [T, hash columns] IDs as the MXFP8 input of wkv.

        Returns E4M3 codes [T, columns * head_dim] and UE8M0 scales in
        ``scale_layout`` (``"canonical"`` uint8 or ``"packed"`` MN-major int32):
        forward()'s BF16 rows quantized with the reference 1x32 rule, without
        materializing them. Only tables with ``has_full_packed_table`` can read
        every global row directly.
        """
        if not self.has_full_packed_table:
            raise RuntimeError(
                "Direct MXFP8 lookup requires a full packed Engram table"
            )
        if self.group is not None and not self.group.ready:
            raise RuntimeError("Engram group weights are not ready")
        assert self.packed is not None
        return host_gather.mxfp8_row_gather(
            self.packed, indices, None, None, scale_layout=scale_layout
        )

    def _gather_bf16_rows(self, indices: torch.Tensor) -> torch.Tensor:
        """Read codes and scales together so each packed row needs one gather."""
        # The gather kernel reads flattened IDs at unit stride.
        rows = host_gather.uint8_row_gather(self.packed, indices.contiguous(), None)
        return _dequant_fp8_e8m0(
            rows[..., : self.embedding_dim], rows[..., self.embedding_dim :]
        )

    def forward(
        self, indices: torch.Tensor, *, query_shard: QueryShardPlan | None
    ) -> torch.Tensor:
        """Gather [..., hash columns] IDs into BF16 [..., hash columns, head dim].

        Group-mapped, peer-sharded GPU, and shared host tables read the
        caller's indices directly. TP-sharded tables reduce local contributions
        across ranks. With a query shard they first gather IDs and then
        reduce-scatter the result.
        """
        sharded = query_shard is not None and query_shard.size > 1
        if sharded:
            if indices.ndim != 2 or indices.shape[0] != query_shard.local_rows:
                raise ValueError("Engram hashes must match the query shard rows")
            if len(self.tp_group) != query_shard.size:
                raise ValueError(
                    "Engram TP and query shard groups must have equal size"
                )
            if self.needs_tp_reduce:
                indices = token_all_gather_rows(
                    indices, self.tp_group, list(query_shard.row_counts)
                )
        if self.has_full_packed_table:
            if self.group is not None and not self.group.ready:
                raise RuntimeError("Engram group weights are not ready")
            return self._gather_bf16_rows(indices)
        if indices.is_cuda and self.packed is None:
            from tokenspeed_kernel.ops.embedding import mxfp8_embedding

            # Each layer's 2D hash slice can be gathered directly; retain the
            # contiguous fallback for arbitrary leading dimensions.
            if indices.ndim != 2:
                indices = indices.contiguous()
            values = mxfp8_embedding(
                self.weight,
                self.scale,
                indices,
                self.row_start,
                self.row_end,
            )
        else:
            local = (indices >= self.row_start) & (indices < self.row_end)
            local_ids = (indices - self.row_start).masked_fill(~local, 0)
            if self.packed is not None:
                values = self._gather_bf16_rows(local_ids)
            else:
                local_ids = local_ids.long()
                # Byte gathers work on CPU and CUDA, including dtypes without index kernels.
                values = _dequant_fp8_e8m0(
                    self.weight.view(torch.uint8)[local_ids], self.scale[local_ids]
                )
            values = values.masked_fill(~local.unsqueeze(-1), 0)
        if self.needs_tp_reduce:
            # The workspace all-reduce sizes itself on rows x trailing width.
            # Reduce one row per token, [rows, columns * head_dim]: the lane is
            # widened for that at construction (DeepseekV41Engram), so a
            # decode batch stays inside the one-shot window. As
            # [rows * columns, head_dim] the same bytes exceed the window's
            # row capacity and drop to NCCL, which costs a ring latency plus a
            # launch stall on every step.
            flat = values.reshape(-1, values.shape[-2] * values.shape[-1])
            if sharded:
                return token_reduce_scatter(
                    flat, self.tp_group, list(query_shard.row_counts)
                ).reshape(query_shard.local_rows, values.shape[-2], values.shape[-1])
            values = all_reduce(
                flat,
                group=self.tp_group,
                backend=None,
                op=torch.distributed.ReduceOp.SUM,
            ).view(values.shape)
        return values


class EngramPeerWeightsController:
    """Peer-storage controller managing peer-sharded GPU VMM Engram tables.

    Implements the ``PeerStorageController`` lifecycle used by ``DeviceHandle``,
    ``DummyModelLoader``, ``ModelExecutor``, and ``weight_update_session``.
    """

    def __init__(
        self,
        embeds: tuple[RowShardedEngramEmbedding, ...],
        exchange: peer_memory.PeerMemoryExchange,
    ) -> None:
        self._embeds = embeds
        self._exchange = exchange

    @property
    def finalized(self) -> bool:
        return bool(self._embeds)

    @property
    def released(self) -> bool:
        return any(
            embed.peer_memory is not None and embed.peer_memory.released
            for embed in self._embeds
        )

    @property
    def owned_updates_enabled(self) -> bool:
        return not self._exchange.is_cross_process

    def managed_parameters(self) -> tuple[nn.Parameter, ...]:
        params: list[nn.Parameter] = []
        for embed in self._embeds:
            params.append(embed.weight)
            params.append(embed.scale)
        return tuple(params)

    def vmm_managed_storages(self) -> frozenset[tuple[int, int]]:
        storages: set[tuple[int, int]] = set()
        for embed in self._embeds:
            if embed.peer_memory is not None and embed.peer_memory.tensor.numel():
                storage = embed.peer_memory.tensor.untyped_storage()
                storages.add((storage.data_ptr(), storage.nbytes()))
        return frozenset(storages)

    def prepare_weight_update(self) -> None:
        if self._exchange.is_cross_process:
            raise RuntimeError(
                "Cross-process peer-sharded Engram tables are immutable; "
                "restart the peer group with a new --engram-peer-rendezvous-id "
                "to update weights"
            )
        for embed in self._embeds:
            if embed.peer_memory is not None:
                torch.cuda.synchronize(embed.peer_memory.device_index)
                break
        self._exchange.barrier("weight-update-prepare")

    def refresh_weights(self) -> None:
        for embed in self._embeds:
            if embed.peer_memory is not None:
                torch.cuda.synchronize(embed.peer_memory.device_index)
                break
        self._exchange.barrier("weight-update-refresh")

    def release_storage(self, *, backup: bool) -> None:
        for embed in self._embeds:
            embed.release_peer_storage(backup=backup)

    def resume_storage(self, *, backup: bool) -> None:
        for embed in self._embeds:
            embed.resume_peer_storage(backup=backup)

    def close(self) -> None:
        for embed in self._embeds:
            embed.close_peer_storage()


@dataclass(frozen=True)
class EngramPrefetchTask:
    """Explicit next-layer Engram MXFP8 gather launched on a dedicated stream."""

    engram: DeepseekV41Engram
    hash_ids: torch.Tensor
    stream: torch.cuda.Stream
    fork_event: torch.cuda.Event
    join_event: torch.cuda.Event


@dataclass(frozen=True)
class EngramPrefetchedRows:
    """Prefetched MXFP8 codes and scales awaiting a main-stream event join."""

    codes: torch.Tensor
    scales: torch.Tensor
    join_event: torch.cuda.Event


def engram_reduce_lane_width(layout: EngramLayout) -> int:
    """Trailing width of the embedding all-reduce: one row per token.

    The gathered values are ``[tokens, n_hash_cols, head_dim]``; they are
    reduced as ``[tokens, n_hash_cols * head_dim]`` so the workspace
    all-reduce sees one row per token and a decode batch stays inside its
    one-shot row window. This is the lane width to arm for it.
    """
    return (layout.max_ngram_size - 1) * layout.n_heads * layout.head_dim


class DeepseekV41Engram(nn.Module):
    """Reference normalized-dot, signed-sqrt gate over four hyperconnection copies."""

    def __init__(
        self,
        config,
        layer_id: int,
        mapping: Mapping,
        quant_config: QuantizationConfig | None,
        prefix: str,
        device: torch.device | str,
        storage: EngramStorage,
    ):
        """Construct with the V4.1 runtime quant config selected by the caller.

        prefix is the runtime module path (e.g. model.layers.1.engram). The
        checkpoint's wkv is [hidden_size * (hc_mult + 1), n_hash_cols * head_dim],
        replicated and quantized through the existing linear implementation.
        """
        super().__init__()
        layout = EngramLayout.from_config(config)
        if config.hc_mult != 4:
            raise ValueError("V4.1 Engram requires four hyperconnection copies")
        self.layer_id = layer_id
        self.layer_hash_index = layout.layer_ids.index(layer_id)
        self.dim = config.hidden_size
        self.hc_mult = config.hc_mult
        self.eps = config.rms_norm_eps
        self.prefix = prefix
        self.n_hash_cols = (layout.max_ngram_size - 1) * layout.n_heads
        if quant_config is not None:
            if (
                not isinstance(quant_config, Mxfp8Config)
                or not quant_config.is_checkpoint_fp8_serialized
                or quant_config.weight_block_size != [1, 32]
                or quant_config.scale_fmt != "ue8m0"
            ):
                raise ValueError(
                    "Engram wkv requires the V4.1 runtime 1x32 MXFP8 config"
                )
        with torch.device(device):
            self.wkv = ReplicatedLinear(
                input_size=self.n_hash_cols * layout.head_dim,
                output_size=self.dim * (self.hc_mult + 1),
                bias=False,
                skip_bias_add=False,
                params_dtype=torch.bfloat16,
                quant_config=quant_config,
                prefix=f"{prefix}.wkv",
            )
            self.q_weight = nn.Parameter(
                torch.ones(self.hc_mult, self.dim, dtype=torch.bfloat16),
                requires_grad=False,
            )
            self.k_weight = nn.Parameter(
                torch.ones(self.hc_mult, self.dim, dtype=torch.bfloat16),
                requires_grad=False,
            )
        if quant_config is not None and not isinstance(
            self.wkv.quant_method, Fp8LinearMethod
        ):
            raise ValueError(
                "Do not exclude Engram wkv from checkpoint FP8 quantization"
            )
        self.embed = RowShardedEngramEmbedding(
            layout.num_embeddings[self.layer_hash_index],
            layout.head_dim,
            mapping,
            device,
            storage,
            layer_id,
        )
        self.q_weight.weight_loader = default_weight_loader
        self.k_weight.weight_loader = default_weight_loader
        # The embedding reduces [tokens, n_hash_cols * head_dim] across attention
        # TP; widen the one-shot lane to that width so decode batches take the
        # workspace kernel. Collective: every rank builds the same layers.
        self.reduce_lane_armed = False
        if self.embed.needs_tp_reduce and torch.distributed.is_initialized():
            width = engram_reduce_lane_width(layout)
            self.reduce_lane_armed = prepare_all_reduce_lane(
                mapping.attn.tp_group, width
            )
            if not self.reduce_lane_armed:
                logger.warning(
                    f"{prefix!s}: one-shot all-reduce lane of width {width:d} not "
                    "armed; the Engram embedding reduce falls back to NCCL"
                )

    def wkv_scale_layout(self) -> str:
        """Return wkv's MXFP8 activation scale layout from the shared FP8 predicate."""
        if (
            "packed" in fp8_activation_scale_layouts(self.wkv)
            and (self.n_hash_cols * self.embed.embedding_dim) % 128 == 0
        ):
            return "packed"
        return "canonical"

    def can_prefetch_mxfp8(self, hash_ids: torch.Tensor) -> bool:
        """Whether ``hash_ids`` can be gathered asynchronously as MXFP8 for wkv."""
        return (
            hash_ids.is_cuda
            and hash_ids.ndim == 2
            and hash_ids.shape[0] > 0
            and hash_ids.shape[1] == self.n_hash_cols
            and self.embed.has_full_packed_table
            and (self.embed.group is None or self.embed.group.ready)
            and isinstance(self.wkv.quant_method, Fp8LinearMethod)
        )

    def prefetch_mxfp8_rows(
        self, hash_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather MXFP8 codes and scales on the caller's current CUDA stream."""
        return self.embed.mxfp8_rows(hash_ids, scale_layout=self.wkv_scale_layout())

    def checkpoint_weight_aliases(self) -> dict[str, str]:
        """Return raw layers.<id>.engram checkpoint names to runtime param paths.

        Use these before the generic '.scale' rename. Embedding params expose
        engram_row_sharded/row_start/row_end attributes for streaming dispatch.
        """
        names = {
            "embed.weight": "embed.weight",
            "embed.scale": "embed.scale",
            "wkv.weight": "wkv.weight",
            "q_weight": "q_weight",
            "k_weight": "k_weight",
        }
        if hasattr(self.wkv, "weight_scale_inv"):
            names["wkv.scale"] = "wkv.weight_scale_inv"
        return {
            f"layers.{self.layer_id}.engram.{source}": f"{self.prefix}.{target}"
            for source, target in names.items()
        }

    def forward(
        self,
        hidden_states: torch.Tensor,
        hash_ids: torch.Tensor,
        token_mask: torch.Tensor,
        *,
        query_shard: QueryShardPlan | None,
        prefetched: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Inject Engram into [..., 4, hidden_size], returning the same shape/dtype.

        hash_ids contains this layer's [..., n_hash_cols] IDs; token_mask is bool
        [...]. False positions pass through unchanged, including image/pad rows.
        Norms and gates accumulate in FP32, independently for each HC copy.
        When ``prefetched`` is provided, uses the pre-gathered MXFP8
        ``(codes, scales)`` pair directly instead of gathering again.
        """
        shape = hidden_states.shape[:-2]
        if (
            hidden_states.shape[-2:] != (self.hc_mult, self.dim)
            or hash_ids.shape != (*shape, self.n_hash_cols)
            or token_mask.shape != shape
        ):
            raise ValueError("Engram hidden states, hashes and mask shapes disagree")
        if token_mask.dtype != torch.bool:
            raise TypeError("Engram token mask must be bool")
        if hidden_states.numel() == 0 and query_shard is None:
            return hidden_states
        if (
            hash_ids.is_cuda
            and hash_ids.ndim == 2
            and self.embed.has_full_packed_table
            and isinstance(self.wkv.quant_method, Fp8LinearMethod)
        ):
            # The table rows are MXFP8 already: hand wkv its quantized input
            # without the BF16 round trip. No collective runs on this path.
            if hidden_states.numel() == 0:
                return hidden_states
            if prefetched is not None:
                codes, scales = prefetched
            else:
                codes, scales = self.embed.mxfp8_rows(
                    hash_ids, scale_layout=self.wkv_scale_layout()
                )
            kv, _ = self.wkv(codes, block_scale=scales, output_dtype=torch.bfloat16)
        else:
            if prefetched is not None:
                raise ValueError(
                    "Prefetched MXFP8 Engram rows require a CUDA 2D MXFP8-serving table"
                )
            embeddings = self.embed(hash_ids, query_shard=query_shard).flatten(-2)
            if hidden_states.numel() == 0:
                return hidden_states
            kv, _ = self.wkv(embeddings, block_scale=None, output_dtype=None)
        if hidden_states.is_cuda:
            from tokenspeed_kernel.ops.residual import normalized_dot_gate

            return normalized_dot_gate(
                hidden_states, kv, self.q_weight, self.k_weight, token_mask, self.eps
            )
        key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
        key = key.float().unflatten(-1, (self.hc_mult, self.dim))
        h = hidden_states.float()
        weight = self.q_weight.float() * self.k_weight.float()
        rstd = torch.rsqrt(h.square().mean(-1) + self.eps) * torch.rsqrt(
            key.square().mean(-1) + self.eps
        )
        dot = (h * weight * key).sum(-1) * rstd * self.dim**-0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
        return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(
            hidden_states.dtype
        )
