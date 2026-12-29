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

"""The EPD receive pool's size, shared by the device builder and the prefill receive."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tokenspeed.runtime.utils.env import envs

if TYPE_CHECKING:
    from tokenspeed.runtime.utils.server_args import ServerArgs

# Slot starts stay aligned for any element type.
_SLOT_ALIGN = 256
RVQ_HTTP_MAX_SHARD_BYTES = 1 << 20


def use_http_rvq() -> bool:
    """An explicit startup transport for the native E→P RVQ data plane."""
    selected = envs.TOKENSPEED_EPD_RVQ_TRANSPORT.get()
    if selected in (None, "rdma"):
        return False
    if selected != "http":
        raise ValueError("TOKENSPEED_EPD_RVQ_TRANSPORT must be rdma or http")
    from tokenspeed_engine._host import epd_http_rvq_v1

    if not epd_http_rvq_v1:
        raise RuntimeError("The native engine lacks EPD RVQ HTTP support")
    return True


def receives_epd_embeddings(
    disaggregation_mode: str, enable_external_encoder: bool
) -> bool:
    """Whether a server receives encoder embeddings: a prefill server, or an
    aggregated one with an external encoder."""
    return disaggregation_mode == "prefill" or (
        disaggregation_mode == "null" and enable_external_encoder
    )


def is_epd_receive_node(server_args: ServerArgs, is_multimodal_active: bool) -> bool:
    """Only the embedding stage receives encoder payloads and owns their pool."""
    return (
        receives_epd_embeddings(
            server_args.disaggregation_mode, server_args.enable_external_encoder
        )
        and is_multimodal_active
        and server_args.mapping.is_first_pp_rank
    )


def recv_pool_geometry() -> tuple[int, int]:
    """The receive pool's (slot count, slot MB); (0, 0) when the env disables
    it. The slots bound the items in flight, not a request's item count: one
    returns to the pool as soon as its rows were copied out."""
    n_slots = envs.TOKENSPEED_EPD_RECV_POOL_SLOTS.get()
    slot_mb = envs.TOKENSPEED_EPD_RECV_POOL_SLOT_MB.get()
    if n_slots <= 0 or slot_mb <= 0:
        return 0, 0
    return n_slots, slot_mb


def receive_pools_on_host(
    disaggregation_mode: str, enable_external_encoder: bool
) -> bool:
    """Whether a server's ranks may keep their receive pools
    (``ReceivePools``) in pinned Host memory, which each pins whole at
    startup: with the HTTP RVQ transport (``use_http_rvq``), as
    ``TOKENSPEED_EPD_RECV_POOL_SLOTS`` slots of at most
    ``RVQ_HTTP_MAX_SHARD_BYTES``. Otherwise the pools live in device memory or
    are disabled. Only a multimodal model's first pipeline stage builds them
    (``is_epd_receive_node``), which the launcher cannot tell before loading
    the model, so this counts every rank of a receiving server.

    Args:
        disaggregation_mode: ``--disaggregation-mode``.
        enable_external_encoder: ``--enable-external-encoder``.

    Returns:
        True on a server that receives RVQ embeddings over HTTP into enabled
        receive pools.
    """
    return (
        receives_epd_embeddings(disaggregation_mode, enable_external_encoder)
        and recv_pool_geometry()[0] > 0
        and use_http_rvq()
    )


def split_slot(slot_bytes: int, num_deepstack: int) -> tuple[int, int]:
    """One slot's bytes split between an item's rows and its deepstack rows,
    which are ``num_deepstack`` times as wide: ``(rows, deepstack rows)``.
    Together they fit the slot, so the pool stays within its budget."""
    main = slot_bytes // (1 + num_deepstack) // _SLOT_ALIGN * _SLOT_ALIGN
    return main, main * num_deepstack


def recv_pool_bytes(server_args: ServerArgs, is_multimodal_active: bool) -> int:
    """Device bytes the receive pool takes on this node, 0 where none is built.

    The prefill receive allocates the pool after the KV cache is sized, so the
    cache budget leaves these bytes out.
    """
    if not is_epd_receive_node(server_args, is_multimodal_active) or use_http_rvq():
        return 0
    n_slots, slot_mb = recv_pool_geometry()
    return n_slots * (slot_mb << 20)
