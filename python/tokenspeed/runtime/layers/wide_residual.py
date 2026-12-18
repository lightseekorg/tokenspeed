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

"""Wide residual stream layers (e.g. NemoChonk).

Wide residual streams carry ``num_streams`` parallel hidden-size streams packed
along the last dimension as ``[T, num_streams * H]`` (BF16 streams with FP32
internal math in NemoChonk Flash/Nano).

Checkpoint parameter mapping
----------------------------
Instantiating the modules below under the checkpoint attribute names reproduces
the consolidated NemoChonk parameter names 1-to-1 with no
logit-name remapping required:

- On each decoder block (mixer sublayer):
  ``self.attention_connection = WideResidualConnection(num_streams, max_forget)``
  owns:
    * ``attention_connection.reader.read_logit``
    * ``attention_connection.writer.write_logit``
    * ``attention_connection.writer.discount.retention_logit``
- On each decoder block with an FFN / MoE sublayer:
  ``self.ffn_connection = WideResidualConnection(num_streams, max_forget)``
  owns:
    * ``ffn_connection.reader.read_logit``
    * ``ffn_connection.writer.write_logit``
    * ``ffn_connection.writer.discount.retention_logit``
- On each shortcut-MoE block (pre-mixer routed-expert reader):
  ``self.shortcut_moe_reader = WideResidualReader(num_streams)``
  owns:
    * ``shortcut_moe_reader.read_logit``
- On the model trunk (final readout before the LM head):
  ``self.wide_residual_readout = WideResidualReadout(num_streams)``
  owns:
    * ``wide_residual_readout.read_logit``

All logit parameters are allocated as FP32 ``[num_streams]`` tensors so BF16
checkpoint values load losslessly via ``default_weight_loader`` while keeping
gate arithmetic in FP32 (important because ``retention`` initializes near
``0.999``, which rounds to ``1.0`` in BF16).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch
from tokenspeed_kernel.ops.layernorm import rmsnorm as default_rmsnorm
from tokenspeed_kernel.ops.residual import (
    wide_residual_init,
    wide_residual_read,
    wide_residual_readout,
    wide_residual_write,
    wide_residual_write_read,
)
from torch import nn

from tokenspeed.runtime.layers.layernorm import RMSNorm


def _fused_norm_params(norm: RMSNorm) -> tuple[torch.Tensor, float]:
    """Weight and epsilon of a norm the fused reads can apply.

    The fused kernels compute plain RMSNorm scaled by ``weight``, so refuse a
    norm with a selected kernel or a ``weight + weight_offset`` multiplier
    (``GemmaRMSNorm``) instead of silently replacing its math.
    """
    offset = getattr(norm, "weight_offset", 0.0)
    if offset != 0.0:
        raise ValueError(
            f"{type(norm).__name__} scales by weight + {offset}; a fused "
            "wide-residual read takes norms that scale by weight"
        )
    if norm.kernel is not default_rmsnorm:
        raise ValueError(
            "a wide-residual read cannot fuse an RMSNorm with a selected kernel"
        )
    return norm.weight, norm.variance_epsilon


def _validate_num_streams(num_streams: int) -> None:
    if num_streams < 1:
        raise ValueError(f"num_streams must be positive, got {num_streams}")


def _validate_max_forget(max_forget: float) -> None:
    # Above 1 the retention 1 - max_forget * sigmoid(-logit) can go negative.
    if not 0.0 <= max_forget <= 1.0:
        raise ValueError(f"max_forget must be in [0, 1], got {max_forget}")


def _child_prefix(prefix: str, child: str) -> str:
    return f"{prefix}.{child}" if prefix else child


class WideResidualReader(nn.Module):
    """Mixes wide residual streams with learned sigmoid weights.

    Checkpoint tensor mapping:
        ``<prefix>.read_logit`` -> ``self.read_logit`` (shape ``[num_streams]``).
        Covers ``shortcut_moe_reader.read_logit`` and
        ``{attention,ffn}_connection.reader.read_logit``.
    """

    def __init__(self, num_streams: int, *, prefix: str = "") -> None:
        super().__init__()
        _validate_num_streams(num_streams)
        self.num_streams: int = num_streams
        self.prefix: str = prefix
        self.read_logit = nn.Parameter(torch.zeros(num_streams, dtype=torch.float32))

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        """Compute ``sum_s sigmoid(read_logit[s]) * X_s`` without RMSNorm."""
        return wide_residual_read(
            streams,
            self.read_logit,
            norm_weight=None,
            eps=None,
        )

    def read_normed(self, streams: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        """Compute ``sum_s sigmoid(read_logit[s]) * X_s`` followed by ``norm``.

        The mix rounds to ``norm.weight.dtype`` before the norm, and the result
        is in that dtype; it equals ``norm(self.read(streams))`` only when the
        weight dtype matches the stream dtype.
        """
        weight, eps = _fused_norm_params(norm)
        return wide_residual_read(
            streams,
            self.read_logit,
            norm_weight=weight,
            eps=eps,
        )

    def forward(
        self, streams: torch.Tensor, norm: RMSNorm | None = None
    ) -> torch.Tensor:
        if norm is None:
            return self.read(streams)
        return self.read_normed(streams, norm)


class WideResidualReadout(WideResidualReader):
    """Final wide-residual readout mixing all streams before the final RMSNorm.

    Checkpoint tensor mapping:
        ``wide_residual_readout.read_logit`` -> ``self.read_logit`` (shape
        ``[num_streams]``).
    """

    def readout(self, streams: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        """Compute the final sigmoid-weighted stream mix followed by ``norm``."""
        weight, eps = _fused_norm_params(norm)
        return wide_residual_readout(streams, self.read_logit, weight, eps)

    def forward(  # type: ignore[override]
        self, streams: torch.Tensor, norm: RMSNorm
    ) -> torch.Tensor:
        return self.readout(streams, norm)


class WideResidualDiscount(nn.Module):
    """Holds per-stream retention logits for a wide-residual writer.

    Checkpoint tensor mapping:
        ``<prefix>.retention_logit`` -> ``self.retention_logit`` (shape
        ``[num_streams]``), matching
        ``{attention,ffn}_connection.writer.discount.retention_logit``.
    """

    def __init__(
        self, num_streams: int, max_forget: float, *, prefix: str = ""
    ) -> None:
        super().__init__()
        _validate_num_streams(num_streams)
        _validate_max_forget(max_forget)
        self.num_streams: int = num_streams
        self.max_forget: float = float(max_forget)
        self.prefix: str = prefix
        self.retention_logit = nn.Parameter(
            torch.zeros(num_streams, dtype=torch.float32)
        )


class WideResidualWriter(nn.Module):
    """Writes a sublayer update into wide residual streams with retention gates.

    Checkpoint tensor mapping:
        * ``<prefix>.write_logit`` -> ``self.write_logit`` (shape ``[num_streams]``)
        * ``<prefix>.discount.retention_logit`` -> ``self.discount.retention_logit``
          (shape ``[num_streams]``)
    """

    def __init__(
        self, num_streams: int, max_forget: float, *, prefix: str = ""
    ) -> None:
        super().__init__()
        _validate_num_streams(num_streams)
        _validate_max_forget(max_forget)
        self.num_streams: int = num_streams
        self.max_forget: float = float(max_forget)
        self.prefix: str = prefix
        self.write_logit = nn.Parameter(torch.zeros(num_streams, dtype=torch.float32))
        self.discount = WideResidualDiscount(
            num_streams,
            max_forget,
            prefix=_child_prefix(prefix, "discount"),
        )

    @property
    def retention_logit(self) -> nn.Parameter:
        return self.discount.retention_logit

    def write(
        self,
        streams: torch.Tensor,
        update: torch.Tensor,
        *,
        extra_update: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply retention and write gates across all streams."""
        return wide_residual_write(
            streams,
            update,
            self.write_logit,
            self.discount.retention_logit,
            self.max_forget,
            extra_update=extra_update,
        )

    def forward(
        self,
        streams: torch.Tensor,
        update: torch.Tensor,
        *,
        extra_update: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.write(streams, update, extra_update=extra_update)


class WideResidualReadSpec(NamedTuple):
    """One read consumer for :meth:`WideResidualConnection.write_and_read` or :func:`read_wide_residual`.

    Attributes:
        reader: Reader module (``WideResidualReader``, ``WideResidualReadout``,
            or ``WideResidualConnection``) supplying ``read_logit``.
        norm: Consumer ``RMSNorm`` fused into the read, or ``None`` for an
            unnormalized mix.
    """

    reader: WideResidualReader | WideResidualConnection
    norm: RMSNorm | None


class WideResidualConnection(nn.Module):
    """Paired wide-residual reader and writer for one sublayer (mixer or FFN).

    Checkpoint tensor mapping (for ``attention_connection`` or ``ffn_connection``):
        * ``<prefix>.reader.read_logit`` -> ``self.reader.read_logit``
        * ``<prefix>.writer.write_logit`` -> ``self.writer.write_logit``
        * ``<prefix>.writer.discount.retention_logit`` ->
          ``self.writer.discount.retention_logit``
    """

    def __init__(
        self, num_streams: int, max_forget: float, *, prefix: str = ""
    ) -> None:
        super().__init__()
        _validate_num_streams(num_streams)
        _validate_max_forget(max_forget)
        self.num_streams: int = num_streams
        self.max_forget: float = float(max_forget)
        self.prefix: str = prefix
        self.reader = WideResidualReader(
            num_streams,
            prefix=_child_prefix(prefix, "reader"),
        )
        self.writer = WideResidualWriter(
            num_streams,
            max_forget,
            prefix=_child_prefix(prefix, "writer"),
        )

    @property
    def read_logit(self) -> nn.Parameter:
        return self.reader.read_logit

    @property
    def write_logit(self) -> nn.Parameter:
        return self.writer.write_logit

    @property
    def retention_logit(self) -> nn.Parameter:
        return self.writer.discount.retention_logit

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        """Mix streams without RMSNorm using this connection's reader."""
        return self.reader.read(streams)

    def read_normed(self, streams: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        """Mix streams and apply ``norm`` using this connection's reader."""
        return self.reader.read_normed(streams, norm)

    def write(
        self,
        streams: torch.Tensor,
        update: torch.Tensor,
        *,
        extra_update: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Write ``update`` (plus optional ``extra_update``) into all streams."""
        return self.writer.write(streams, update, extra_update=extra_update)

    def write_and_read(
        self,
        streams: torch.Tensor,
        update: torch.Tensor,
        reads: Sequence[WideResidualReadSpec],
        *,
        extra_update: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """Fuse this connection's write with one or two downstream reads.

        Args:
            streams: Current wide residual streams ``[..., num_streams * H]``.
            update: Sublayer output ``[..., H]``.
            reads: Sequence of 1 or 2 :class:`WideResidualReadSpec` entries
                (e.g. ``(ffn_read,)`` after a mixer, ``(next_mixer_read,
                next_shortcut_read)`` entering a shortcut-MoE block, or
                ``(WideResidualReadSpec(readout, final_norm),)`` after the last
                block).
            extra_update: Optional second update ``[..., H]`` summed with
                ``update`` in FP32 before writing (e.g. shortcut-MoE shared
                expert output).

        Returns:
            ``(new_streams, read_outputs)`` where ``read_outputs`` has the same
            length and order as ``reads``.
        """
        if not 1 <= len(reads) <= 2:
            raise ValueError(f"write_and_read expects 1 or 2 reads, got {len(reads)}")
        r1 = reads[0]
        r2 = reads[1] if len(reads) == 2 else None
        weight1, eps1 = (None, None) if r1.norm is None else _fused_norm_params(r1.norm)
        weight2, eps2 = (
            (None, None)
            if r2 is None or r2.norm is None
            else _fused_norm_params(r2.norm)
        )
        new_streams, out1, out2 = wide_residual_write_read(
            streams,
            update,
            self.writer.write_logit,
            self.writer.discount.retention_logit,
            self.max_forget,
            r1.reader.read_logit,
            weight1,
            eps1,
            extra_update=extra_update,
            read_logit2=None if r2 is None else r2.reader.read_logit,
            norm_weight2=weight2,
            eps2=eps2,
        )
        if r2 is None:
            return new_streams, (out1,)
        assert out2 is not None
        return new_streams, (out1, out2)


def init_wide_residual(
    hidden_states: torch.Tensor,
    num_streams: int,
    *,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Initialize wide residual streams by repeating embeddings ``num_streams`` times."""
    return wide_residual_init(
        hidden_states,
        num_streams,
        output_dtype=output_dtype,
    )


def read_wide_residual(
    streams: torch.Tensor,
    reads: Sequence[WideResidualReadSpec],
) -> tuple[torch.Tensor, ...]:
    """Perform one or more standalone reads from ``streams`` without a write.

    Used at block 0 entry (or after a pipeline-stage boundary) before any write
    exists to fuse with.
    """
    if not reads:
        raise ValueError("read_wide_residual expects at least one read")
    outputs: list[torch.Tensor] = []
    for spec in reads:
        if spec.norm is None:
            outputs.append(spec.reader.read(streams))
        else:
            outputs.append(spec.reader.read_normed(streams, spec.norm))
    return tuple(outputs)


__all__ = [
    "WideResidualConnection",
    "WideResidualDiscount",
    "WideResidualReadSpec",
    "WideResidualReader",
    "WideResidualReadout",
    "WideResidualWriter",
    "init_wide_residual",
    "read_wide_residual",
]
