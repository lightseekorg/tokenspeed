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

from __future__ import annotations

import logging
import types
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch
from tokenspeed_kernel.ops.communication.peer_weights import (
    ExpertPartition,
    ExpertWeightShard,
    PeerWeightStore,
)
from torch import nn

logger = logging.getLogger(__name__)


@runtime_checkable
class DensePeerWeightOwner(Protocol):
    def dense_weight_layers(
        self,
    ) -> Sequence[tuple[int, nn.Module, tuple[torch.Tensor, ...]]]: ...


@dataclass(frozen=True)
class _TensorBinding:
    container: dict | list
    key: object
    tuple_indices: tuple[int, ...]
    storage: tuple[int, int]
    dtype: torch.dtype
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    offset: int

    def value(self) -> torch.Tensor:
        value = self.container[self.key]
        for index in self.tuple_indices:
            value = value[index]
        return value

    def install(self, tensor: torch.Tensor) -> None:
        value = self.value()
        if isinstance(value, nn.Parameter):
            value.data = tensor
            return

        def replace(value, indices):
            if not indices:
                return tensor
            if type(value) is not tuple:
                raise TypeError("Dense weight aliases support plain tuples")
            items = list(value)
            index, *rest = indices
            items[index] = replace(items[index], rest)
            return tuple(items)

        self.container[self.key] = replace(self.container[self.key], self.tuple_indices)


@dataclass(frozen=True)
class _LayerPlan:
    bindings: tuple[_TensorBinding, ...]
    offsets: dict[tuple[int, int], int]
    row_bytes: int


def _storage_key(tensor: torch.Tensor) -> tuple[int, int]:
    storage = tensor.untyped_storage()
    return storage.data_ptr(), storage.nbytes()


def _bindings(layer: nn.Module) -> tuple[_TensorBinding, ...]:
    modules = set(layer.modules())
    visited = set()
    result = []

    def walk(value, container, key, indices):
        if isinstance(value, torch.Tensor):
            if value.device.type != "cuda" or not value.numel():
                return
            if value.layout != torch.strided:
                raise TypeError("Dense weight storage requires strided tensors")
            result.append(
                _TensorBinding(
                    container,
                    key,
                    indices,
                    _storage_key(value),
                    value.dtype,
                    tuple(value.shape),
                    tuple(value.stride()),
                    value.storage_offset(),
                )
            )
            return
        if isinstance(value, nn.Module) and value not in modules:
            return
        if isinstance(
            value, (type, types.ModuleType, types.FunctionType, types.MethodType)
        ):
            return
        if not isinstance(value, tuple):
            if id(value) in visited:
                return
            visited.add(id(value))
        if isinstance(value, dict):
            for name, item in value.items():
                walk(item, value, name, ())
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, value, index, ())
        elif isinstance(value, tuple):
            for index, item in enumerate(value):
                walk(item, container, key, (*indices, index))
        elif isinstance(value, nn.Module):
            walk(vars(value), None, None, ())
        elif (
            isinstance(value, (str, bytes, int, float, bool, torch.dtype, torch.device))
            or value is None
        ):
            return
        else:
            try:
                fields = vars(value)
            except TypeError:
                return
            walk(fields, None, None, ())

    walk(layer, None, None, ())
    return tuple(result)


def _plan_layers(
    layers: Sequence[tuple[int, nn.Module, Iterable[torch.Tensor]]],
    *,
    size: int,
    minimum_bytes: int,
) -> tuple[dict[int, _LayerPlan], dict[tuple[int, int], torch.Tensor]]:
    all_bindings = {}
    sources = {}
    owners = {}
    for index, layer, extra_weights in layers:
        bindings = _bindings(layer)
        all_bindings[index] = bindings
        for binding in bindings:
            owners.setdefault(binding.storage, set()).add(index)
        candidates = [
            tensor
            for name, tensor in layer.named_parameters()
            if ".experts." not in f".{name}."
        ]
        candidates.extend(extra_weights)
        for tensor in candidates:
            if (
                tensor.device.type == "cuda"
                and tensor.numel() * tensor.element_size() >= minimum_bytes
            ):
                storage = tensor.untyped_storage()
                source = torch.empty(0, device=tensor.device, dtype=torch.uint8)
                sources[_storage_key(tensor)] = source.set_(
                    storage, 0, (storage.nbytes(),), (1,)
                )
    sources = {
        key: value for key, value in sources.items() if len(owners.get(key, ())) == 1
    }
    plans = {}
    for index, bindings in all_bindings.items():
        selected = tuple(binding for binding in bindings if binding.storage in sources)
        if not selected:
            continue
        cursor = 0
        offsets = {}
        for binding in selected:
            if binding.storage in offsets:
                continue
            cursor = ((cursor + 255) // 256) * 256
            offsets[binding.storage] = cursor
            cursor += binding.storage[1]
        row_bytes = ((cursor + size * 256 - 1) // (size * 256)) * 256
        plans[index] = _LayerPlan(selected, offsets, row_bytes)
    return plans, sources


class DensePeerWeights:
    """Dense weight bindings with immutable owners and two stable staging slots.

    Layer declarations include processed non-parameter weights explicitly.
    Large parameters outside routed experts are included automatically; small
    weights and storage shared across layers remain replicated.
    """

    def __init__(
        self,
        *,
        partition: ExpertPartition,
        store: PeerWeightStore,
        plans: dict[int, _LayerPlan],
        source_bytes: int,
    ) -> None:
        self.partition = partition
        self.store = store
        self._plans = plans
        order = list(plans)
        self._first_layer = order[0]
        self._next = {
            index: order[position + 1] if position + 1 < len(order) else None
            for position, index in enumerate(order)
        }
        self.source_bytes = source_bytes
        self._closed = False

    @classmethod
    def from_layers(
        cls,
        layers: Sequence[tuple[int, nn.Module, Iterable[torch.Tensor]]],
        *,
        expert_store: PeerWeightStore,
        partition: ExpertPartition,
        minimum_bytes: int,
        model_identity: str,
    ) -> DensePeerWeights:
        """Pack processed weights and replace their bindings with stable views."""
        dense_partition = ExpertPartition(
            partition.size, partition.rank, partition.size
        )
        plans, sources = _plan_layers(
            layers, size=partition.size, minimum_bytes=minimum_bytes
        )
        if not plans:
            raise ValueError("No eligible dense weights in the declared layers")
        store = expert_store.sibling(
            partition=dense_partition, model_identity=model_identity
        )
        source_bytes = sum(value.numel() for value in sources.values())
        for index, plan in plans.items():
            device = sources[next(iter(plan.offsets))].device
            payload = torch.zeros(
                plan.row_bytes * partition.size, device=device, dtype=torch.uint8
            )
            for key, offset in plan.offsets.items():
                payload[offset : offset + key[1]].copy_(sources[key])
            start = partition.rank * plan.row_bytes
            local = payload[start : start + plan.row_bytes].view(1, plan.row_bytes)
            store.publish_layer(
                index,
                (ExpertWeightShard("dense", local, False),),
                layout="dense-packed-bytes",
            )
            del local, payload
        store.finalize()
        for index, plan in plans.items():
            raw = store.weights(index)["dense"].view(-1)
            for binding in plan.bindings:
                offset = (
                    plan.offsets[binding.storage]
                    + binding.offset * binding.dtype.itemsize
                )
                if offset % binding.dtype.itemsize:
                    raise ValueError("Dense weight offset is not aligned to its dtype")
                binding.install(
                    raw.view(binding.dtype).as_strided(
                        binding.shape, binding.stride, offset // binding.dtype.itemsize
                    )
                )
        sources.clear()
        logger.info(
            f"Dense DWDP weights ready: owners={partition.size}, layers={len(plans)}, "
            f"replicated_bytes={source_bytes}, physical_bytes={store.physical_bytes}, "
            f"staging_bytes={store.staging_bytes}"
        )
        return cls(
            partition=dense_partition,
            store=store,
            plans=plans,
            source_bytes=source_bytes,
        )

    def has_layer(self, layer: int) -> bool:
        return layer in self._plans

    def prefetch_first(self) -> None:
        self.store.prefetch(self._first_layer)
        self.store.wait_prefetch_submitted(self._first_layer)

    def acquire(self, layer: int) -> None:
        self.store.acquire(layer)

    def prefetch_next(self, layer: int) -> None:
        next_layer = self._next[layer]
        if next_layer is not None:
            self.store.prefetch(next_layer)
            self.store.wait_prefetch_submitted(next_layer)

    def release(self, layer: int) -> None:
        self.store.release(layer)

    def managed_parameters(self) -> tuple[nn.Parameter, ...]:
        parameters = {}
        for plan in self._plans.values():
            for binding in plan.bindings:
                value = binding.value()
                if isinstance(value, nn.Parameter):
                    parameters[id(value)] = value
        return tuple(parameters.values())

    def vmm_managed_tensors(self) -> tuple[torch.Tensor, ...]:
        return self.store.vmm_managed_tensors()

    def close(self) -> None:
        if self._closed:
            return
        for plan in self._plans.values():
            for binding in plan.bindings:
                value = binding.value()
                binding.install(torch.empty(0, dtype=value.dtype, device=value.device))
        self.store.close()
        self._plans.clear()
        self._closed = True
