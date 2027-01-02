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

"""FP8 cache rows with a four-bit Host representation."""

from dataclasses import dataclass
from functools import cache, cached_property

import torch

GROUP_SIZE = 16
PACKED_BYTES = GROUP_SIZE // 2 + 1


@dataclass(frozen=True)
class KV4Codebook:
    """Finite E4M3 magnitudes indexed by the largest magnitude in a group."""

    rounded: torch.Tensor
    codes: torch.Tensor
    levels: torch.Tensor

    def write_table(self, device: torch.device) -> torch.Tensor:
        """Return the byte lookup table on the writer's device."""
        _check(self.rounded, (127, 127), torch.uint8, device)
        return self.rounded

    @classmethod
    def build(cls, device: torch.device) -> "KV4Codebook":
        """Round the eight centers to E4M3 before assigning nearest neighbors."""
        dtype = torch.float8_e4m3fn
        magnitudes = (
            torch.arange(127, dtype=torch.uint8, device="cpu").view(dtype).float()
        )
        ratios = magnitudes.new_tensor([0, 0.10, 0.20, 0.31, 0.44, 0.585, 0.765, 1])
        centers = (magnitudes[:, None] * ratios).to(dtype)
        distance = (magnitudes[None, :, None] - centers.float()[:, None, :]).abs()
        # argmin chooses the first center on ties, including duplicate subnormals.
        codes = distance.argmin(-1)
        levels = centers.view(torch.uint8)
        rounded = levels.gather(1, codes)
        return cls(
            rounded.to(device),
            codes.to(device=device, dtype=torch.uint8),
            levels.to(device),
        )


@cache
def _transfer_kernel():
    from tokenspeed_kernel.ops.kvcache._triton import kv4  # noqa: F401
    from tokenspeed_kernel.selection import select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    return select_kernel(
        "kvcache",
        "transfer_kv4_pages",
        format_signature(data=dense_tensor_format(torch.uint8)),
    )


def _check(tensor, shape, dtype, device):
    if (
        tensor.shape != shape
        or tensor.dtype != dtype
        or tensor.device != device
        or not tensor.is_contiguous()
    ):
        raise ValueError(f"expected contiguous {dtype} {shape} on {device}")


def check_kv4_rows(k: torch.Tensor, v: torch.Tensor) -> None:
    """Validate a pair of unit-scale FP8 views before binding or writing slots."""
    if (
        k.ndim != 3
        or not k.numel()
        or k.shape[-1] % GROUP_SIZE
        or k.data_ptr() == v.data_ptr()
    ):
        raise ValueError("KV4 requires distinct K/V rows of whole 16-value groups")
    for t in (k, v):
        _check(t, k.shape, torch.float8_e4m3fn, k.device)


@dataclass(frozen=True)
class KV4Pages:
    """Bound cache views. Fields are (byte offset, block stride) in target then draft order."""

    arena: torch.Tensor
    host: torch.Tensor
    fields: torch.Tensor
    codebook: KV4Codebook
    field_bytes: int
    target_layers: int

    @cached_property
    def page_bytes(self) -> int:
        """Host bytes for both K and V, including the uncompressed draft."""
        packed = self.field_bytes // GROUP_SIZE * PACKED_BYTES
        draft = len(self.fields) - self.target_layers
        return 2 * (self.target_layers * packed + draft * self.field_bytes)

    @cached_property
    def packing(self) -> int:
        return self.host.shape[1] // self.page_bytes

    def __post_init__(self) -> None:
        if not 0 < self.target_layers <= len(self.fields) <= 65535 // 2:
            raise ValueError("invalid KV4 target or total layer count")
        # Only the offsets within a field are int32. Block offsets are int64.
        if not 0 < self.field_bytes <= 2**31 - 1024 or self.field_bytes % GROUP_SIZE:
            raise ValueError("expected whole 16-byte groups within the KV4 field limit")
        device = self.arena.device
        if not self.arena.is_cuda or not self.host.is_pinned():
            raise ValueError("KV4 requires CUDA and pinned Host memory")
        _check(self.arena, (self.arena.numel(),), torch.uint8, device)
        _check(self.fields, (len(self.fields), 2, 2), torch.int64, device)
        _check(self.codebook.codes, (127, 127), torch.uint8, device)
        _check(self.codebook.levels, (127, 8), torch.uint8, device)
        if self.host.ndim != 2 or not self.host.numel() or not self.packing:
            raise ValueError("expected Host parents with space for a KV4 page")
        if (
            self.host.device.type != "cpu"
            or self.host.dtype != torch.uint8
            or not self.host.is_contiguous()
        ):
            raise ValueError("expected contiguous Host byte storage")

    def transfer(
        self, pairs: torch.Tensor, *, first_layer: int, layer_count: int, write: bool
    ) -> None:
        """Transfer validated one-based (Device, Host) block pairs on the current stream."""
        if not 0 <= first_layer < first_layer + layer_count <= len(self.fields):
            raise ValueError("KV4 layer range outside the K/V group")
        _check(pairs, (len(pairs), 2), torch.int64, self.arena.device)
        _transfer_kernel()(
            self, pairs, first_layer=first_layer, layer_count=layer_count, write=write
        )
