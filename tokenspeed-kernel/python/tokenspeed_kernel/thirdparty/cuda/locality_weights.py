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

"""Contiguous expert-major CUDA storage with one physical mapping per domain."""

import math

import torch
from cuda.bindings import driver as cu
from tokenspeed_kernel.thirdparty.cuda.dwdp import vmm


class LocalizedWeight:
    def __init__(self, source: torch.Tensor) -> None:
        self.base = 0
        if not source.is_contiguous() or source.shape[0] % 2:
            raise ValueError("Locality placement requires two contiguous expert halves")
        self.device = source.device
        self.shape = tuple(source.shape)
        self.dtype = source.dtype
        self.properties = []
        alignments = []
        for ordinal in range(2):
            prop = vmm.allocation_prop(self.device.index, handle_type=None)
            prop.location.type = (
                cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN
            )
            prop.location.localized.deviceId = self.device.index
            prop.location.localized.localityDomainId = ordinal
            self.properties.append(prop)
            alignments.append(
                int(
                    vmm.checked(
                        cu.cuMemGetAllocationGranularity(
                            prop,
                            cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                        )
                    )
                )
            )
        alignment = math.lcm(*alignments)
        half = source.nbytes // 2
        self.span = ((half + alignment - 1) // alignment) * alignment
        self.offset = self.span - half
        self.mapped = []
        self.backup: torch.Tensor | None = None
        self.base = vmm.reserve(2 * self.span, alignment)
        try:
            self._map()
            self.view().copy_(source)
            torch.cuda.current_stream(self.device).synchronize()
        except BaseException:
            self.close()
            raise

    def view(self) -> torch.Tensor:
        return vmm.tensor_view(
            self.base + self.offset, self.shape, self.dtype, self.device, self
        )

    def _map(self) -> None:
        if self.mapped:
            raise RuntimeError("Expert weights already resident")
        try:
            for domain, prop in enumerate(self.properties):
                address = self.base + domain * self.span
                handle = vmm.allocate_device_from_properties(
                    self.span, prop, device=self.device.index
                )
                try:
                    vmm.map_handle(address, self.span, handle)
                    self.mapped.append(address)
                finally:
                    vmm.release_handle(handle)
                vmm.set_access(address, self.span, self.device.index)
        except BaseException:
            self._unmap()
            raise

    def _unmap(self) -> None:
        while self.mapped:
            vmm.unmap(self.mapped[-1], self.span)
            self.mapped.pop()

    def release_storage(self, *, backup: bool) -> None:
        if self.mapped:
            self.backup = self.view().cpu() if backup else None
            self._unmap()

    def resume_storage(self, *, backup: bool) -> None:
        if self.mapped:
            return
        if backup and self.backup is None:
            raise RuntimeError("No CPU backup for released locality-domain weights")
        self._map()
        if backup:
            try:
                self.view().copy_(self.backup)
                torch.cuda.current_stream(self.device).synchronize()
            except BaseException:
                self._unmap()
                raise
            self.backup = None

    def close(self) -> None:
        if self.base:
            self._unmap()
            vmm.free_address(self.base, 2 * self.span)
            self.base = 0

    def __del__(self) -> None:
        if self.base:
            self.close()


class LocalizedExperts:
    def __init__(self, weights: tuple[LocalizedWeight, ...]) -> None:
        self.weights = weights

    def release_storage(self, *, backup: bool) -> None:
        for weight in self.weights:
            weight.release_storage(backup=backup)

    def resume_storage(self, *, backup: bool) -> None:
        for weight in self.weights:
            weight.resume_storage(backup=backup)
