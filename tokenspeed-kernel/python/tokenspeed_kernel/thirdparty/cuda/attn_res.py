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
#
# Loader for the packed Blackwell Attention-Residual forward kernels. The
# compiled ``.so`` exports ``attn_res_fwd`` via tvm_ffi.
import functools
from pathlib import Path

import torch
import torch.distributed as dist
from tokenspeed_kernel.platform import pdl_enabled


@functools.cache
def _load_attn_res_module():
    import tvm_ffi

    so_path = Path(__file__).resolve().parent / "objs" / "attn_res" / "attn_res.so"
    if not so_path.exists():
        raise RuntimeError(
            f"tokenspeed_kernel attn_res library not found at {so_path}. "
            "Run: pip install -e tokenspeed_kernel/python/"
        )
    return tvm_ffi.load_module(str(so_path))


def has_attn_res_fwd() -> bool:
    """True when the Blackwell attn_res kernel is built and loadable."""
    try:
        module = _load_attn_res_module()
    except Exception:
        return False
    return hasattr(module, "attn_res_fwd")


def attn_res_fwd_packed(
    layer_residual: torch.Tensor,
    block_residual: torch.Tensor,
    res_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    rms_eps: float = 1e-6,
    out_norm_weight: torch.Tensor | None = None,
    delta: torch.Tensor | None = None,
    num_blocks: int | None = None,
) -> torch.Tensor:
    """Fused Attention-Residual forward (RMSNorm + per-candidate softmax + mix).

    Candidates are ``block_residual[0..num_blocks-1]`` then ``layer_residual``
    (N = num_blocks + 1). All inputs must be contiguous bf16 CUDA tensors;
    supports B = 1, N in [1, 12], T in [1, 299593], H = 7168.

    Args:
        layer_residual: bf16 ``[T, B, H]`` current residual stream; updated in
            place when ``delta`` is given (Kimi K3's pending-residual add).
        block_residual: bf16 ``[K, T, B, H]`` periodic snapshots.
        res_weight: bf16 ``[H]`` scorer projection weight.
        rms_weight: bf16 ``[H]`` RMSNorm weight.
        rms_eps: RMSNorm epsilon.
        out_norm_weight: optional bf16 ``[H]``; when given the following RMSNorm
            (same eps) is fused into the epilogue: ``rmsnorm(mix) * weight``.
        delta: optional bf16 ``[T, B, H]`` added into ``layer_residual`` before
            it is used as the final candidate.
        num_blocks: selects a prefix of the block capacity (default: all).

    Returns:
        bf16 ``[T, B, H]`` mixed residual.
    """
    block_count = block_residual.shape[0] if num_blocks is None else num_blocks
    if not 0 <= block_count <= block_residual.shape[0]:
        raise ValueError(
            f"num_blocks must be in [0, {block_residual.shape[0]}], got "
            f"{block_count}"
        )
    output = torch.empty_like(layer_residual)
    module = _load_attn_res_module()
    args = (layer_residual, delta, block_residual, res_weight, rms_weight)
    if out_norm_weight is not None:
        args += (out_norm_weight,)
    args += (output, int(block_count), float(rms_eps), pdl_enabled())
    entry = "attn_res_fwd" + ("_out_norm" if out_norm_weight is not None else "")
    getattr(module, entry)(*args)
    return output


def attn_res_fwd_packed_on(
    token_cluster: int,
    layer_residual: torch.Tensor,
    block_residual: torch.Tensor,
    res_weight: torch.Tensor,
    rms_weight: torch.Tensor,
    rms_eps: float,
    out_norm_weight: torch.Tensor | None,
    delta: torch.Tensor | None,
    num_blocks: int,
) -> torch.Tensor:
    """:func:`attn_res_fwd_packed` on an explicit kernel, for tests and benchmarks.

    Args:
        token_cluster: 0 runs NVIDIA's online v2; 1, 2 or 4 the token-parallel
            kernel with that many CTAs per token. Both give identical bits.
        Others: as :func:`attn_res_fwd_packed`.

    Returns:
        bf16 ``[T, B, H]`` mixed residual.
    """
    output = torch.empty_like(layer_residual)
    _load_attn_res_module().attn_res_fwd_on(
        layer_residual,
        delta,
        block_residual,
        res_weight,
        rms_weight,
        out_norm_weight,
        output,
        int(num_blocks),
        float(rms_eps),
        pdl_enabled(),
        int(token_cluster),
    )
    return output


def attn_res_fwd_plan(
    tokens: int, num_blocks: int, has_delta: bool, has_out_norm: bool, device: int
) -> int:
    """The kernel :func:`attn_res_fwd_packed` runs: 0 for online v2, else the
    token-parallel kernel's CTAs per token."""
    return int(
        _load_attn_res_module().attn_res_fwd_plan(
            int(tokens),
            int(num_blocks),
            bool(has_delta),
            bool(has_out_norm),
            int(device),
        )
    )


class AttnResJunction:
    """Lamport mailboxes for one launch of a TP8 all-reduce and the AttnRes mix after it.

    The all-reduce is FlashInfer BT's (row ``t``'s owner is rank ``t % 8``; it sums
    the ranks in order 0..7 in FP32 and rounds once) and the mix is the token
    kernel's, so both keep their bits. Each of two parities holds receive slots
    ``[8, ceil(max_rows / 8), H]`` and reduced rows ``[max_rows, H]``; a junction
    and the next one on its parity must be separated by another collective of
    the group. Built collectively before graph capture; calls are sequential.

    Args:
        group: The 8-rank process group; every rank constructs with equal arguments.
        max_rows: Most rows a junction reduces.
        hidden_size: Row width; the kernel is built for 7168.
    """

    RANKS = 8
    # Source counts (snapshots plus the residual) attn_res_junction is instantiated for.
    MAX_SOURCES = 12

    def __init__(self, group: dist.ProcessGroup, max_rows: int, hidden_size: int):
        import torch.distributed._symmetric_memory as symm_mem
        from tokenspeed_kernel.thirdparty.flashinfer.plain_all_reduce import (
            PLAIN_ALL_REDUCE_MIN_BYTES,
        )

        device = torch.device("cuda", torch.cuda.current_device())
        self.max_rows = max_rows
        self.hidden_size = hidden_size
        self.rank = group.rank()
        # From the plain BT all-reduce's threshold on, so the sums keep its bits.
        self.min_rows = -(-PLAIN_ALL_REDUCE_MIN_BYTES // (2 * hidden_size))
        recv_rows = -(-max_rows // self.RANKS)
        bf16 = dict(dtype=torch.bfloat16, device=device)
        self.recv = symm_mem.empty((2, self.RANKS, recv_rows, hidden_size), **bf16)
        self.gather = symm_mem.empty((2, max_rows, hidden_size), **bf16)
        recv_handle = symm_mem.rendezvous(self.recv, group)
        gather_handle = symm_mem.rendezvous(self.gather, group)
        if not gather_handle.multicast_ptr:
            raise RuntimeError("the AttnRes junction needs NVLink multicast memory")
        recv_bytes = self.recv[0].numel() * self.recv.element_size()
        self.recv_peers = torch.tensor(
            [
                [int(b) + p * recv_bytes for b in recv_handle.buffer_ptrs]
                for p in range(2)
            ],
            dtype=torch.int64,
            device=device,
        )
        gather_bytes = self.gather[0].numel() * self.gather.element_size()
        self.gather_multicast = [
            int(gather_handle.multicast_ptr) + p * gather_bytes for p in range(2)
        ]
        for buffer in (self.recv, self.gather):
            buffer.view(torch.int32).fill_(-0x7FFF8000)  # -0.0 in both halves
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def serves(self, partial: torch.Tensor, num_sources: int) -> bool:
        """Whether a junction reduces this partial and mixes this many sources.

        Args:
            partial: A rank's partial rows.
            num_sources: Snapshots mixed plus the residual.

        Returns:
            Whether ``partial`` is contiguous BF16 ``[T, H]`` with ``T`` from
            ``min_rows`` through ``max_rows``, and ``num_sources`` is at most
            ``MAX_SOURCES``.
        """
        return (
            partial.ndim == 2
            and partial.shape[1] == self.hidden_size
            and partial.dtype == torch.bfloat16
            and partial.is_contiguous()
            and self.min_rows <= partial.shape[0] <= self.max_rows
            and num_sources <= self.MAX_SOURCES
        )

    def __call__(
        self,
        partial: torch.Tensor,
        parity: int,
        layer_residual: torch.Tensor,
        has_delta: bool,
        block_residual: torch.Tensor,
        num_blocks: int,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        out_norm_weight: torch.Tensor,
        rms_eps: float,
    ) -> torch.Tensor:
        """All-reduce ``partial`` and mix it as :func:`attn_res_fwd_packed`.

        Args:
            partial: This rank's partial rows that :meth:`serves` accepts with
                ``num_blocks + 1`` sources.
            parity: 0 or 1, alternating between consecutive junctions.
            layer_residual: BF16 ``[T, H]`` residual, updated in place.
            has_delta: Add the sum into ``layer_residual``; else write it there.
            block_residual: BF16 ``[num_blocks, T, H]`` snapshots.
            num_blocks: Number of snapshots mixed before the residual.
            res_weight: BF16 ``[H]`` scorer projection weight.
            rms_weight: BF16 ``[H]`` score RMSNorm weight.
            out_norm_weight: BF16 ``[H]`` output RMSNorm weight.
            rms_eps: Epsilon of both RMS normalizations.

        Returns:
            BF16 ``[T, H]`` normed mix, ``rmsnorm(mix) * out_norm_weight``.
        """
        output = torch.empty_like(partial)
        _load_attn_res_module().attn_res_junction(
            partial,
            self.recv[parity],
            self.recv_peers[parity],
            self.gather[parity],
            self.gather_multicast[parity],
            self.rank,
            layer_residual,
            has_delta,
            block_residual,
            res_weight,
            rms_weight,
            out_norm_weight,
            output,
            int(num_blocks),
            float(rms_eps),
            pdl_enabled(),
        )
        return output
