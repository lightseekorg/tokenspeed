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
  GPU-resident tables are row-sharded across attention TP and all-reduced.
  With an Engram group, every process maps all packed row shards and reads its
  own query rows directly. Only the local shard is loaded from the checkpoint.
  When every reader uses MXFP8, each owner canonicalizes its rows in place
  before the group publishes the table.
  Host tables keep one packed [codes | scales] row per entry in host memory
  and gather through UVA. ``shared`` tables live in host-NUMA cuMem memory,
  which GPUs map with 2 MiB pages rather than a tmpfs file's 4-64 KiB base
  pages, and the ranks of a host map one copy (EngramHostAlloc). Otherwise
  they stay in a registered shared file or anonymous memory, whose GPU
  registrations are released before the memory is freed. When a rank holds
  every row it looks up, the gather emits wkv's MXFP8 input directly, its
  scales in the layout wkv's GEMM reads (DeepGEMM's packed words when its
  projection serves wkv). Those rows depend only on the hash IDs, so the
  decoder layer before an Engram layer gathers them beside its FFN
  (EngramPrefetch) and hands them over complete.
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
import mmap
import os
import shutil
import sys
import tempfile
import time
import weakref
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import timedelta
from typing import TypeAlias

import numpy as np
import torch
from sympy import isprime
from tokenizers import Regex, normalizers
from tokenspeed_kernel import host_memory
from tokenspeed_kernel.ops.communication.fabric import (
    FabricRowAllocator,
    fabric_allocation_supported,
    host_identity,
)
from tokenspeed_kernel.ops.embedding import (
    PublishedEngramShard,
    host_gather,
    publish_engram_shard,
)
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
from tokenspeed.runtime.models.engram_group_store import join_engram_group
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
        mapped = np.memmap(path, dtype=np.uint8, mode="r+", shape=(nbytes,))
        _advise_hugepages(mapped, nbytes)
        return _tensor_from_host_bytes(mapped, shape, dtype), mapped
    # CANN registers page-aligned host addresses. A private mmap also keeps
    # the anonymous huge-page policy for rank-local tables.
    if device.type == "npu":
        allocation = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        buffer = np.frombuffer(allocation, dtype=np.uint8)
    else:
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
        store: Startup store, fresh for each launch: ``tcp://HOST:PORT`` of a
            server started with ``python -m
            tokenspeed.runtime.models.engram_group_store --serve HOST:PORT``,
            or a directory visible to every process.
        device: Local CUDA device that reads the mapped rows.
        host: Allocate each shard in its local host NUMA node when true, HBM otherwise.
        timeout: Maximum wait for peers at one startup stage.
        namespace: Optional key prefix isolating disjoint subgroups sharing one
            store. ``None`` uses the store's root namespace.
    """

    def __init__(
        self,
        size: int,
        store: str,
        device: torch.device,
        *,
        host: bool,
        timeout: timedelta = timedelta(minutes=30),
        namespace: str | None = None,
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
        self.namespace = namespace
        self.ready = False
        self.timeout = timeout
        # Retain the exporting tables until every peer has finished mapping and loading.
        self._loading_tables: list[torch.Tensor] = []
        self.store, self.rank = join_engram_group(
            store, size, host, timeout, namespace=namespace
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
            group_label = f" ({self.namespace})" if self.namespace is not None else ""
            logger.info(
                f"Engram layer {layer}: {local_bytes / 2**30:.2f} GiB of {placement} "
                f"on group rank {self.rank}/{self.size}{group_label}"
            )
            return table, bounds[self.rank], bounds[self.rank + 1], local_bytes
        except Exception as exc:
            self._fail(exc)
            raise

    def publish_loaded(
        self, *, mxfp8_tables: Iterable[RowShardedEngramEmbedding]
    ) -> None:
        """Publish the final checkpoint rows once all owners have finished writing.

        Args:
            mxfp8_tables: Tables this engine reads exclusively as MXFP8. A table
                keeps its checkpoint bytes if any peer needs BF16 lookups.
        """
        if not self.ready:
            try:
                # The activation amax floor can change checkpoint values. Agree
                # on all eligible layers before any owner rewrites its shard.
                tables = {table.layer_id: table for table in mxfp8_tables}
                common = set(tables)
                for peer in self.exchange("mxfp8", json.dumps(list(tables)).encode()):
                    common.intersection_update(json.loads(peer))
                for layer in common:
                    tables[layer]._canonicalize_group_shard()
                torch.cuda.synchronize(self.device)
                self.exchange("loaded", b"")
            except Exception as exc:
                self._fail(exc)
                raise
            self.ready = True
            self._loading_tables.clear()


def _dequant_fp8_e8m0(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    values = codes.view(torch.uint8).view(torch.float8_e4m3fn).float()
    if scales.device.type == "npu":
        # torch-npu has no E8M0 -> FP32 cast. Preserve the subnormal at byte
        # zero and the NaN at 255 when expanding each exponent to FP32.
        exp = scales.view(torch.uint8).int()
        bits = torch.where(exp == 0, 0x00400000, exp << 23)
        scale = bits.view(torch.float32).masked_fill(exp == 255, float("nan"))
    else:
        scale = scales.view(torch.uint8).view(torch.float8_e8m0fnu).float()
    return (
        (values.unflatten(-1, (-1, 32)) * scale.unsqueeze(-1))
        .flatten(-2)
        .to(torch.bfloat16)
    )


class PeerEngramGroup:
    """Publish checkpoint row shards to one device process group after loading."""

    def __init__(self, group, device, *, columns: int, capacity: int):
        self.group = group
        self.device = device
        self.columns = columns
        self.capacity = capacity
        self.ready = False
        self.tables: list[RowShardedEngramEmbedding] = []

    def bind(self, table: RowShardedEngramEmbedding, rows: int) -> tuple[int, int, int]:
        self.tables.append(table)
        alignment = math.lcm(256, self.group.size())
        shard_rows = (
            ((rows + alignment - 1) // alignment) * alignment // self.group.size()
        )
        start = shard_rows * self.group.rank()
        return min(start, rows), min(start + shard_rows, rows), shard_rows

    def publish_loaded(self) -> None:
        for table in self.tables:
            table.peer_fetch = publish_engram_shard(
                self.group,
                self.device,
                table.weight,
                table.scale,
                rows=table.num_embeddings,
                columns=self.columns,
                capacity=self.capacity,
            )
            # The immutable native buffer owns the bytes after publication.
            table.weight.data = table.weight.new_empty(0)
            table.scale.data = table.scale.new_empty(0)
        self.tables.clear()
        self.ready = True


# None selects ordinary GPU storage sharded across attention TP.
EngramStorage: TypeAlias = EngramGroup | PeerEngramGroup | EngramHostAlloc | None


class RowShardedEngramEmbedding(nn.Module):
    """FP8 codes and raw E8M0 scale bytes, GPU-sharded or host-resident."""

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
        self.peer_group = storage if isinstance(storage, PeerEngramGroup) else None
        self.peer_fetch: PublishedEngramShard | None = None
        if isinstance(storage, EngramGroup):
            self.group: EngramGroup | None = storage
            host_alloc = None
        else:
            self.group = None
            host_alloc = storage if isinstance(storage, EngramHostAlloc) else None
        shared_host = host_alloc is not None and host_alloc.layout == "shared"
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.tp_group = mapping.attn.tp_group
        self.needs_tp_reduce = (
            len(self.tp_group) > 1
            and self.group is None
            and self.peer_group is None
            and not shared_host
        )
        self.layer_id = layer_id
        self._mmap_keep: list[object] = []
        self._host_gpu_registered = False
        self._shared_host = shared_host
        self._mxfp8_canonical = False
        self.packed: torch.Tensor | None = None
        if self.group is not None:
            self.packed, self.row_start, self.row_end, local_bytes = (
                self.group.allocate(
                    layer_id, num_embeddings, embedding_dim + embedding_dim // 32
                )
            )
            self.part_num_embeddings = self.row_end - self.row_start
        elif self.peer_group is not None:
            self.row_start, self.row_end, self.part_num_embeddings = (
                self.peer_group.bind(self, num_embeddings)
            )
            # Stage only local checkpoint rows until the group publishes them.
            device = torch.device("cpu")
        elif not shared_host:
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
        self._shared_writer = True
        # Host rows keep each row's codes and scales side by side: a random-row
        # gather over UVA is bound by address translation, one host page per
        # row, so a packed row costs one lookup instead of two. weight and
        # scale are column views of it.
        # The host-NUMA cuMem memory of a shared table, if it got one. The
        # packed rows' storage owns the mapping, so any view of them keeps it
        # alive after this module is gone.
        self.cumem: host_memory.HostMemory | None = None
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
            if shared_host and torch.device(device).type != "meta":
                self.cumem = _cumem_host_table(
                    packed_bytes,
                    host_alloc,
                    torch.device(device),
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
        if self.group is not None and not self.host_backed:
            # Both views share one VMM allocation, including its alignment padding.
            self.weight.engram_vmm_bytes = local_bytes
            self.scale.engram_vmm_bytes = 0
        for param in (self.weight, self.scale):
            param.weight_loader = self.weight_loader
            param.engram_row_sharded = not shared_host
            param.engram_row_start = self.row_start
            param.engram_row_end = self.row_end
        local_rows = self.row_end - self.row_start
        if self.group is None and torch.device(device).type != "meta":
            self.weight.data[local_rows:].zero_()
            self.scale.data[local_rows:].fill_(127)
            if host_alloc is not None:
                self._register_host_for_gpu(torch.device(device))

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

    def _register_host_for_gpu(self, device: torch.device) -> None:
        """Register the packed allocation once, before running device gathers."""
        if self._host_gpu_registered:
            return
        if self.cumem is not None:
            # cuMem memory is mapped for the GPU when it is created.
            self._host_gpu_registered = True
            return
        if torch.device(self.weight.device).type != "cpu" or (
            device.type != "npu" and not torch.cuda.is_available()
        ):
            self._host_gpu_registered = True
            return
        platform = current_platform()
        # weight and scale are views of the packed rows: register those once.
        packed = self.packed
        if device.type == "npu" or not packed.is_pinned():
            platform.register_host_tensor_for_gpu_access(packed)
            weakref.finalize(
                self, platform.unregister_host_tensor_for_gpu_access, packed
            )
        self._host_gpu_registered = True

    def _apply(self, fn, recurse=True):
        if self.packed is not None or self.peer_group is not None:
            return self
        return super()._apply(fn, recurse)

    def _copy_rows(
        self, param: nn.Parameter, rows: torch.Tensor, local_start: int
    ) -> None:
        if (self.group is not None and self.group.ready) or self.peer_fetch is not None:
            raise RuntimeError("Published Engram group shards are immutable")
        if param is self.scale:
            if rows.dtype not in (torch.uint8, torch.float8_e8m0fnu):
                raise TypeError(
                    "Engram scales must be E8M0 or raw uint8 exponent bytes"
                )
            rows = rows.view(torch.uint8)
        elif rows.dtype != torch.float8_e4m3fn:
            raise TypeError("Engram table weights must stay FP8 E4M3")
        self._mxfp8_canonical = False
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
        local_rows = self.row_end - self.row_start
        if rows == self.num_embeddings:
            if loaded_weight.device.type != "cpu" and (
                self.group is not None or len(self.tp_group) > 1
            ):
                raise ValueError(
                    "Do not materialize a full Engram table on GPU; use load_sharded"
                )
            loaded_weight = loaded_weight[self.row_start : self.row_end]
        elif rows in (local_rows, self.part_num_embeddings):
            loaded_weight = loaded_weight[:local_rows]
        else:
            raise ValueError(
                "Engram weight is neither a full table nor this rank's row shard"
            )
        self._copy_rows(param, loaded_weight, 0)

    def load_sharded(self, parameter_name: str, tensor_slice, chunk_rows: int) -> None:
        """Copy table rows from a CPU safetensors get_slice() in bounded chunks.

        GPU and host-sharded tables copy only this rank's rows. Shared host
        tables copy every row on the writer rank; followers map the same memory.
        Args: parameter_name is 'weight' or 'scale'; tensor_slice is the global
        checkpoint tensor's lazy CPU slice; chunk_rows bounds transient host
        storage. No full tensor, remote shard, or BF16 table is allocated.
        Returns: None; the caller records the corresponding parameter as loaded.
        """
        if parameter_name not in ("weight", "scale") or chunk_rows < 1:
            raise ValueError("Expected weight/scale and a positive row chunk size")
        # Writers invalidate the canonical layout in _copy_rows, after the
        # immutability check. Shared-host followers skip that copy.
        if not self._shared_writer:
            self._mxfp8_canonical = False
            return
        param = getattr(self, parameter_name)
        if tuple(tensor_slice.get_shape()) != (self.num_embeddings, param.shape[1]):
            raise ValueError("Checkpoint Engram shape does not match the global table")
        for start in range(self.row_start, self.row_end, chunk_rows):
            end = min(start + chunk_rows, self.row_end)
            rows = tensor_slice[start:end, :]
            if rows.device.type != "cpu":
                raise ValueError("Open Engram safetensors on CPU before slicing")
            self._copy_rows(param, rows, start - self.row_start)

    def _canonicalize_group_shard(self) -> None:
        """Rewrite only this owner's interval in the global FABRIC mapping."""
        assert self.group is not None and not self.group.ready
        assert self.packed is not None
        host_gather.canonicalize_mxfp8_table(
            self.packed,
            start_row=self.row_start,
            end_row=self.row_end,
            device=self.group.device,
        )
        # Empty owners also read canonical rows from peers after publication.
        self._mxfp8_canonical = True

    def prepare_mxfp8_rows(self, *, device: torch.device, sync: bool) -> bool:
        """Canonicalize packed host rows in place once after loading.

        Rewrites ``self.packed`` in place to the group-32 UE8M0 activation
        contract (1e-4 amax floor) with zero extra persistent host memory, so
        :meth:`mxfp8_rows` can copy bytes directly on every forward instead of
        dequantizing and re-quantizing every looked-up row.

        Args:
            device: Explicit execution device (``cuda`` for GPU-UVA in-place
                canonicalization; ``cpu`` only for explicit CPU callers/tests).
            sync: When True and ``self._shared_host`` (derived from
                ``EngramHostAlloc.layout == "shared"``) is True in a multi-rank
                process group, runs a distributed barrier after the writer
                completes. Callers preparing multiple layers should pass
                ``sync=False`` and synchronize once after all layers so
                layouts with different per-rank Engram sets cannot deadlock.

        Returns:
            True if the table is now considered canonical on this rank (the
            writer rewrote it in place; shared-table followers rely on the
            writer plus caller synchronization), False if skipped.
        """
        if (
            self.group is not None
            or not self.has_full_packed_table
            or self._mxfp8_canonical
            or self.packed is None
            or self.packed.device.type == "meta"
        ):
            return False
        exec_device = torch.device(device)
        if exec_device.type == "cuda" and not self._host_gpu_registered:
            raise RuntimeError(
                f"Engram layer {self.layer_id}: host table is not GPU-registered "
                "for CUDA UVA canonicalization"
            )
        local_rows = self.row_end - self.row_start
        if self._shared_writer and local_rows > 0:
            t0 = time.perf_counter()
            host_gather.canonicalize_mxfp8_table(
                self.packed,
                start_row=0,
                end_row=local_rows,
                device=exec_device,
            )
            if exec_device.type == "cuda":
                # Flush UVA stores to host memory before peers or CPU read them.
                torch.cuda.synchronize(exec_device)
            elapsed = time.perf_counter() - t0
            nbytes = local_rows * self.packed.shape[1]
            bw_gbs = (2.0 * nbytes / elapsed / 1e9) if elapsed > 0 else 0.0
            logger.info(
                f"Engram layer {self.layer_id}: canonicalized "
                f"{nbytes / 2**30:.2f} GiB host table in place on "
                f"{exec_device} in {elapsed:.2f}s ({bw_gbs:.1f} GB/s R+W)"
            )
        if (
            sync
            and self._shared_host
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            torch.distributed.barrier()
        self._mxfp8_canonical = True
        return True

    def mxfp8_rows(
        self, indices: torch.Tensor, *, scale_layout: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather CUDA [T, hash columns] IDs as the MXFP8 input of wkv.

        Quantizes forward()'s BF16 rows with the reference 1x32 rule without
        materializing them. Only tables with ``has_full_packed_table`` can read
        every global row directly.

        Args:
            indices: CUDA int32/int64 ``[T, hash columns]`` row IDs.
            scale_layout: ``"canonical"`` uint8 ``[T, columns * head_dim / 32]``
                or ``"packed"`` MN-major int32 words (see
                ``host_gather.mxfp8_row_gather``).

        Returns:
            ``(codes, scales)`` holding E4M3 codes ``[T, columns * head_dim]``
            and UE8M0 scales in ``scale_layout``.
        """
        if not self.has_full_packed_table:
            raise RuntimeError(
                "Direct MXFP8 lookup requires a full packed Engram table"
            )
        if self.group is not None and not self.group.ready:
            raise RuntimeError("Engram group weights are not ready")
        if self._mxfp8_canonical:
            if self.group is not None:
                return host_gather.group_mxfp8_row_gather(
                    self.packed,
                    indices,
                    host=self.group.host,
                    scale_layout=scale_layout,
                )
            return host_gather.canonical_mxfp8_row_gather(
                self.packed, indices, None, None, scale_layout=scale_layout
            )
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

        Group-mapped and shared host tables read the caller's indices directly.
        TP-sharded tables reduce local contributions across ranks. With a query
        shard they first gather IDs and then reduce-scatter the result.
        """
        if self._mxfp8_canonical:
            raise RuntimeError(
                f"Engram layer {self.layer_id}: packed table was canonicalized "
                "in place for MXFP8 gathers (1e-4 amax floor) and cannot serve "
                "the BF16 dequantization path; call mxfp8_rows() with 2D CUDA "
                "indices instead"
            )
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
        if self.peer_group is not None:
            if self.peer_fetch is None:
                raise RuntimeError("Engram group weights are not ready")
            return self.peer_fetch(indices)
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
        # gfx950 has no lane: prepare_v41_all_reduce_buffers sizes the group's
        # Iris all-reduce for this width instead.
        self.reduce_width = (
            engram_reduce_lane_width(layout) if self.embed.needs_tp_reduce else 0
        )
        self.reduce_lane_armed = False
        if (
            self.reduce_width
            and torch.distributed.is_initialized()
            and not current_platform().is_cdna4
        ):
            width = self.reduce_width
            self.reduce_lane_armed = prepare_all_reduce_lane(
                mapping.attn.tp_group, width
            )
            if not self.reduce_lane_armed:
                logger.warning(
                    f"{prefix!s}: one-shot all-reduce lane of width {width:d} not "
                    "armed; the Engram embedding reduce falls back to NCCL"
                )

    @property
    def uses_mxfp8_rows(self) -> bool:
        """Whether the CUDA WKV path reads the full table as MXFP8."""
        return (
            self.embed.has_full_packed_table
            and isinstance(self.wkv.quant_method, Fp8LinearMethod)
            and self.wkv.weight.dtype == torch.float8_e4m3fn
        )

    def prepare_mxfp8_rows(self, *, sync: bool) -> bool:
        """Canonicalize a GPU-registered host table in place for MXFP8 gathers.

        Skips canonicalization when CUDA is unavailable rather than falling
        back to a slow host-CPU pass over full Engram tables (only the 2D CUDA
        ``mxfp8_rows`` path consumes the canonicalized representation).

        Args:
            sync: Whether to run a distributed barrier after the shared-host
                writer completes. Callers preparing multiple layers should pass
                ``sync=False`` and synchronize once afterward.

        Returns:
            True if the table is now considered canonical on this rank, False
            if skipped.
        """
        if (
            self.embed.group is None
            and self.uses_mxfp8_rows
            and torch.cuda.is_available()
            and self.embed._host_gpu_registered
        ):
            return self.embed.prepare_mxfp8_rows(
                device=self.wkv.weight.device,
                sync=sync,
            )
        return False

    def serves_mxfp8_rows(self, hash_ids: torch.Tensor) -> bool:
        """Whether forward() hands wkv the table's MXFP8 rows for ``hash_ids``.

        Those rows depend only on the IDs and the table, so a caller may
        gather them ahead with mxfp8_rows() and pass them to forward() as
        ``prefetched``. No collective runs on this path.
        """
        return hash_ids.is_cuda and hash_ids.ndim == 2 and self.uses_mxfp8_rows

    def wkv_scale_layout(self) -> str:
        """The group-32 scale layout of the MXFP8 rows wkv reads.

        DeepGEMM's packed words when its projection serves wkv: the gather
        writes them directly, so the GEMM needs no scale repack. Packed words
        cover whole 128-element spans of K.
        """
        if (
            "packed" in fp8_activation_scale_layouts(self.wkv)
            and self.wkv.weight.shape[1] % 128 == 0
        ):
            return "packed"
        return "canonical"

    def mxfp8_rows(self, hash_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather CUDA [T, n_hash_cols] IDs as wkv's MXFP8 input.

        Requires ``serves_mxfp8_rows(hash_ids)``.

        Args:
            hash_ids: CUDA ``[T, n_hash_cols]`` Engram hash IDs.

        Returns:
            ``(codes, scales)`` holding E4M3 codes and UE8M0 scales in
            ``wkv_scale_layout()``, on the current stream.
        """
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
        out: torch.Tensor | None = None,
        mhc_post: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Inject Engram into [..., 4, hidden_size] with the same shape/dtype.

        Args:
            hidden_states: Input HC tensor ``[..., 4, hidden_size]``.
            hash_ids: This layer's ``[..., n_hash_cols]`` hash IDs.
            token_mask: Bool mask ``[...]``; False positions pass through
                unchanged, including image/pad rows.
            query_shard: Optional attention-TP query shard plan.
            prefetched: Pre-gathered ``mxfp8_rows(hash_ids)`` when
                ``serves_mxfp8_rows(hash_ids)`` holds, or None to gather here.
            out: Optional contiguous output buffer matching ``hidden_states``;
                may alias ``hidden_states`` when the caller owns it exclusively.
            mhc_post: Optional ``(x_prev, post_mix, comb_mix)`` tuple of an
                unfinished mHC post-mapping on ``hidden_states``; fused with
                Engram gating on CUDA without materializing the post-mapped
                residual streams. Mutually exclusive with ``out``.

        Returns:
            Updated hidden states with the same shape and dtype as
            ``hidden_states``. Norms and gates accumulate in FP32 per HC copy.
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
        if mhc_post is not None and out is not None:
            raise ValueError("Engram mhc_post cannot be combined with out")
        if mhc_post is not None:
            x_prev, post_mix, comb_mix = mhc_post
            if (
                x_prev.shape != (*shape, self.dim)
                or post_mix.shape
                not in ((*shape, self.hc_mult), (*shape, self.hc_mult, 1))
                or comb_mix.shape != (*shape, self.hc_mult, self.hc_mult)
                or x_prev.dtype != hidden_states.dtype
                or post_mix.dtype != torch.float32
                or comb_mix.dtype != torch.float32
                or any(
                    t.device != hidden_states.device
                    for t in (x_prev, post_mix, comb_mix)
                )
            ):
                raise ValueError("Engram mhc_post operands disagree with hidden_states")
        if out is not None and (
            out.shape != hidden_states.shape
            or out.dtype != hidden_states.dtype
            or out.device != hidden_states.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                "Engram out buffer must be contiguous and match hidden_states"
            )
        if hidden_states.numel() == 0 and query_shard is None:
            return hidden_states if out is None else out
        if self.serves_mxfp8_rows(hash_ids):
            # The table rows are MXFP8 already: hand wkv its quantized input
            # without the BF16 round trip. No collective runs on this path.
            if hidden_states.numel() == 0:
                return hidden_states if out is None else out
            codes, scales = (
                self.mxfp8_rows(hash_ids) if prefetched is None else prefetched
            )
            kv, _ = self.wkv(codes, block_scale=scales, output_dtype=torch.bfloat16)
        elif prefetched is not None:
            raise ValueError("Prefetched Engram rows need the MXFP8 lookup")
        elif (
            self.embed.peer_fetch is not None
            and isinstance(self.wkv.quant_method, Fp8LinearMethod)
            and self.wkv.quant_method.projection_weight_scales is not None
            and self.wkv.quant_method.projection_weight_scales.dtype == torch.int16
            and (query_shard is None or query_shard.size == 1)
        ):
            codes, scales = self.embed.peer_fetch.fp8_rows(hash_ids)
            kv, _ = self.wkv(
                codes.flatten(-2),
                block_scale=scales.flatten(-2),
                output_dtype=torch.bfloat16,
            )
        else:
            embeddings = self.embed(hash_ids, query_shard=query_shard).flatten(-2)
            if hidden_states.numel() == 0:
                return hidden_states if out is None else out
            kv, _ = self.wkv(embeddings, block_scale=None, output_dtype=None)
        if mhc_post is not None:
            x_prev, post_mix, comb_mix = mhc_post
            if (
                hidden_states.device.type == "cuda"
                and self.hc_mult == 4
                and hidden_states.dtype == torch.bfloat16
                and x_prev.is_contiguous()
                and hidden_states.is_contiguous()
                and post_mix.is_contiguous()
                and comb_mix.is_contiguous()
            ):
                from tokenspeed_kernel.ops.residual import (
                    mhc_post_normalized_dot_gate,
                )

                return mhc_post_normalized_dot_gate(
                    x_prev,
                    hidden_states,
                    post_mix,
                    comb_mix,
                    kv,
                    self.q_weight,
                    self.k_weight,
                    token_mask,
                    self.eps,
                )
            if hidden_states.device.type in ("cuda", "npu"):
                from tokenspeed_kernel.ops.residual import mhc_post as mhc_post_op

                hidden_states = mhc_post_op(
                    x_prev.contiguous(),
                    hidden_states.contiguous(),
                    post_mix.contiguous(),
                    comb_mix.contiguous(),
                )
                out = hidden_states
            else:
                hidden_states = (
                    post_mix.reshape(*shape, self.hc_mult, 1).float()
                    * x_prev.float().unsqueeze(-2)
                    + torch.einsum(
                        "...ik,...ih->...kh",
                        comb_mix.float(),
                        hidden_states.float(),
                    )
                ).to(hidden_states.dtype)
        if hidden_states.device.type in ("cuda", "npu"):
            from tokenspeed_kernel.ops.residual import normalized_dot_gate

            return normalized_dot_gate(
                hidden_states,
                kv,
                self.q_weight,
                self.k_weight,
                token_mask,
                self.eps,
                out=out,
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
        updated = (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(
            hidden_states.dtype
        )
        # Preserve masked rows bitwise even if value contains nonfinite entries.
        result = torch.where(
            token_mask.unsqueeze(-1).unsqueeze(-1), updated, hidden_states
        )
        if out is not None:
            out.copy_(result)
            return out
        return result


@dataclass(frozen=True)
class EngramPrefetch:
    """Next layer's Engram lookup gathered beside the current layer's FFN.

    Its MXFP8 rows read only ``hash_ids`` and the table, so the decoder layer
    before ``engram`` gathers them on a side stream beside its FFN and returns
    them complete for ``engram``'s forward (``prefetched``). Built only when
    ``engram.serves_mxfp8_rows(hash_ids)``.

    Attributes:
        engram: Target Engram module whose MXFP8 rows will be gathered.
        hash_ids: CUDA ``[T, n_hash_cols]`` hash IDs for ``engram``.
    """

    engram: DeepseekV41Engram
    hash_ids: torch.Tensor

    def gather(self) -> tuple[torch.Tensor, torch.Tensor]:
        """wkv's MXFP8 input for ``hash_ids``, on the current stream."""
        return self.engram.mxfp8_rows(self.hash_ids)
