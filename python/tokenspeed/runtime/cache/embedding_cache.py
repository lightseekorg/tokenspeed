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

"""Tensor storage for the Rust encode loop's embedding cache."""

from __future__ import annotations

import logging

import torch

from tokenspeed.runtime.cache.l2.embedding import Embedding, HostEmbeddingStorage
from tokenspeed.runtime.utils.env import envs

logger = logging.getLogger(__name__)


def _cache_tensor(tensor: torch.Tensor) -> torch.Tensor:
    # A contiguous row slice can still keep the whole tower batch alive.
    if tensor.untyped_storage().nbytes() > tensor.nbytes:
        return tensor.clone()
    return tensor


def encoder_host_cache_enabled(disaggregation_mode: str) -> bool:
    """Whether a server's encode ranks keep a Host embedding cache, which each
    pins whole at startup (``HostEmbeddingStorage``). ``EmbeddingStorage``
    keeps one only behind a device cache.

    Args:
        disaggregation_mode: ``--disaggregation-mode``.

    Returns:
        True on an encode server whose device and Host embedding cache
        budgets (``TOKENSPEED_EPD_ENCODE_EMBED_CACHE_MB`` and
        ``TOKENSPEED_EPD_ENCODE_EMBED_CACHE_DRAM_MB``) are both positive.
    """
    return (
        disaggregation_mode == "encode"
        and envs.TOKENSPEED_EPD_ENCODE_EMBED_CACHE_MB.get() > 0
        and envs.TOKENSPEED_EPD_ENCODE_EMBED_CACHE_DRAM_MB.get() > 0
    )


class EmbeddingStorage:
    """Keep tensor ownership on the forward thread. Rust plans residency."""

    def __init__(self, device_bytes: int, host_bytes: int, device: torch.device):
        self.device_bytes = device_bytes
        if host_bytes and not device_bytes:
            logger.warning(
                "Ignoring TOKENSPEED_EPD_ENCODE_EMBED_CACHE_DRAM_MB because "
                "the encoder L2 only stores evictions from L1 and L1 is disabled"
            )
            host_bytes = 0
        self.host = HostEmbeddingStorage(host_bytes, device) if host_bytes else None
        self._resident: dict[int, Embedding] = {}
        # Ring completion returns the admission and byte counts to Rust.
        self._outputs: dict[int, Embedding] = {}

    def stage(self, admission: int, value: Embedding) -> None:
        if 0 < sum(t.nbytes for t in value if t is not None) <= self.device_bytes:
            main, deepstack = value
            self._outputs[admission] = (
                _cache_tensor(main),
                _cache_tensor(deepstack) if deepstack is not None else None,
            )

    def require_host(self) -> HostEmbeddingStorage:
        if self.host is None:
            raise RuntimeError(
                "an encoder cache plan requires Host pages with L2 disabled"
            )
        return self.host

    def publish(self, key: int, pages: list[int]) -> None:
        self.require_host().store(key, pages, self._resident[key])

    def apply(
        self,
        loads: list[tuple[int, list[int]]],
        hits: list[tuple[int, int]],
        fill: tuple[int, int] | None,
        evictions: list[tuple[int, list[int]]],
        discard: list[int],
    ) -> list[tuple[int, Embedding]]:
        """Execute one CachePlan, retaining hits before evicting any tensors."""
        for key, pages in loads:
            self._resident[key] = self.require_host().load(key, pages)
        results = [(admission, self._resident[key]) for admission, key in hits]
        if fill is not None:
            admission, key = fill
            self._resident[key] = self._outputs.pop(admission)
        for key, pages in evictions:
            value = self._resident.pop(key)
            if pages:
                self.require_host().store(key, pages, value)
        for key in discard:
            self.require_host().discard(key)
        return results
