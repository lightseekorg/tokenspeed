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
from dataclasses import dataclass

import torch
import torch.distributed as dist
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.thirdparty.cuda._prebuilt import load_prebuilt_library


def _load_attn_res_module():
    return load_prebuilt_library("attn_res")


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


def owned_row_share(rows: int, ranks: int, rank: int) -> tuple[int, int]:
    """The first row and the count of the consecutive rows ``rank`` owns of ``rows`` over ``ranks``.

    The runtime's ``scatter_count`` split: the first ``rows % ranks`` ranks
    own one row more.
    """
    base, extra = divmod(rows, ranks)
    return rank * base + min(rank, extra), base + int(rank < extra)


def _kernel_support_error(ranks: int, hidden_size: int, max_rows: int) -> str | None:
    """Why this rank cannot run the four-rank junction kernel, or None."""
    import torch.distributed._symmetric_memory as symm_mem

    if ranks != 4:
        return f"the AttnRes junction reduces over 4 or 8 ranks, not {ranks}"
    if type(max_rows) is not int or max_rows <= 0:
        return "AttnRes junction capacity must be positive"
    if hidden_size != 7168:
        return "the AttnRes junction is built for H7168"
    if not torch.cuda.is_available():
        return "CUDA is unavailable"
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device)[0] != 10:
        return "the AttnRes junction requires SM10x"
    from flashinfer.comm.mnnvl import is_multicast_supported

    if symm_mem.get_backend(device) is None or not is_multicast_supported(device.index):
        return "NVLink multicast symmetric memory is unavailable"
    return None


class AttnResJunction:
    """Lamport mailboxes for one launch of a TP4 or TP8 all-reduce and the AttnRes mix after it.

    The all-reduce is FlashInfer BT's (over ``R`` ranks, row ``t``'s owner is rank
    ``t % R``; it sums the ranks in order 0..R-1 in FP32 and rounds once) and the
    mix is the token kernel's, so both keep their bits. Each of two parities holds
    receive slots ``[R, ceil(max_rows / R), H]`` and reduced rows ``[max_rows, H]``;
    a junction and the next one on its parity must be separated by another
    collective of the group. :meth:`mix_owned` and :meth:`mix_owned_sum` keep
    each rank's residual rows instead, and :meth:`gather_owned` collects such
    rows on two parities of their own; their buffers exist only with
    ``keeps_rows``, and :meth:`mix_owned`'s column blocks only on 8 ranks. Built
    collectively before graph capture; calls are sequential.

    Args:
        group: The 4- or 8-rank process group; every rank constructs with equal arguments.
        max_rows: Most rows a junction reduces.
        hidden_size: Row width; the kernel is built for 7168.
        keeps_rows: Whether the owned-row entry points run on this group.
    """

    # The column blocks' rank count: mix_owned's scatter splits H over 8 ranks.
    RANKS = 8
    # Source counts (snapshots plus the residual) attn_res_junction is instantiated for.
    MAX_SOURCES = 12

    @classmethod
    def support_error(
        cls, group: dist.ProcessGroup, hidden_size: int, max_rows: int
    ) -> str | None:
        """Return why this rank cannot build a junction over ``group``, or None.

        Eight ranks take the plain BT all-reduce's probe, whose bits the
        junction keeps; four ranks, where that all-reduce has no presets, take
        what the kernel itself needs. Both then take the group's multicast
        reach from the fabric map gathered at distributed initialization.
        Callers vote on the answer across the group before constructing.
        """
        from tokenspeed_kernel.ops.communication.fabric import multicast_reachable
        from tokenspeed_kernel.thirdparty.flashinfer.plain_all_reduce import (
            plain_all_reduce_support_error,
        )

        ranks = group.size()
        if ranks == cls.RANKS:
            error = plain_all_reduce_support_error(
                group, hidden_size, max_rows, torch.bfloat16
            )
        else:
            error = _kernel_support_error(ranks, hidden_size, max_rows)
        # Every rank's own multicast check can pass on a group split across hosts with no shared fabric.
        if error is None and not multicast_reachable(group):
            return "NVLink multicast does not reach every rank of the group"
        return error

    def __init__(
        self,
        group: dist.ProcessGroup,
        max_rows: int,
        hidden_size: int,
        *,
        keeps_rows: bool,
    ):
        import torch.distributed._symmetric_memory as symm_mem
        from tokenspeed_kernel.thirdparty.flashinfer.plain_all_reduce import (
            PLAIN_ALL_REDUCE_MIN_BYTES,
        )

        device = torch.device("cuda", torch.cuda.current_device())
        self.max_rows = max_rows
        self.hidden_size = hidden_size
        self.rank = group.rank()
        self.ranks = group.size()
        if self.ranks not in (4, 8):
            raise ValueError(
                f"the AttnRes junction reduces over 4 or 8 ranks, not {self.ranks}"
            )
        # From the plain BT all-reduce's threshold on, so the sums keep its bits.
        self.min_rows = -(-PLAIN_ALL_REDUCE_MIN_BYTES // (2 * hidden_size))
        recv_rows = -(-max_rows // self.ranks)
        width = hidden_size // self.RANKS
        bf16 = dict(dtype=torch.bfloat16, device=device)
        # mix_owned's column blocks split H over 8 ranks, so only there are they allocated.
        columns = keeps_rows and self.ranks == self.RANKS
        # One allocation holds the receive slots and mix_owned's Lamport rows of this rank's residual column block.
        recv_numel = 2 * self.ranks * recv_rows * hidden_size
        column_numel = max_rows * width if columns else 0
        mailboxes = symm_mem.empty((recv_numel + column_numel,), **bf16)
        self.recv = mailboxes[:recv_numel].view(2, self.ranks, recv_rows, hidden_size)
        self.column_rows: torch.Tensor | None = (
            mailboxes[recv_numel:].view(max_rows, width) if columns else None
        )
        # Parities 0 and 1 hold the junctions' rows, 2 and 3 gather_owned's.
        self.gather = symm_mem.empty(
            (4 if keeps_rows else 2, max_rows, hidden_size), **bf16
        )
        # mix_owned's Lamport rows of the owned sums, and where the column block lands.
        self.reduced: torch.Tensor | None = (
            torch.empty((2, recv_rows, hidden_size), **bf16) if keeps_rows else None
        )
        self.columns: torch.Tensor | None = (
            torch.empty((max_rows, width), **bf16) if columns else None
        )
        # mix_owned's output rows, which every call overwrites: callers stream-order each output's readers before the next call.
        self.mixed: torch.Tensor | None = (
            torch.empty((max_rows, hidden_size), **bf16) if keeps_rows else None
        )
        # A share of residual rows for mix_owned's callers to keep.
        self.residual: torch.Tensor | None = (
            torch.empty((recv_rows, hidden_size), **bf16) if keeps_rows else None
        )
        recv_handle = symm_mem.rendezvous(mailboxes, group)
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
        self.column_peers: torch.Tensor | None = (
            torch.tensor(
                [
                    int(b) + recv_numel * mailboxes.element_size()
                    for b in recv_handle.buffer_ptrs
                ],
                dtype=torch.int64,
                device=device,
            )
            if columns
            else None
        )
        gather_bytes = self.gather[0].numel() * self.gather.element_size()
        self.gather_multicast = [
            int(gather_handle.multicast_ptr) + p * gather_bytes
            for p in range(self.gather.shape[0])
        ]
        for buffer in (mailboxes, self.gather, self.reduced):
            if buffer is not None:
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

    def _require_owned_rows(self) -> None:
        if self.mixed is None:
            raise ValueError("this junction was built without keeps_rows")

    def owned_rows(self, rows: int, rank: int) -> tuple[int, int]:
        """The first row and the count of the consecutive rows ``rank`` owns in :meth:`mix_owned`."""
        return owned_row_share(rows, self.ranks, rank)

    def mix_owned(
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
        scatter_columns: bool,
    ) -> torch.Tensor:
        """:meth:`__call__` with row owners: each rank mixes only its :meth:`owned_rows`.

        The sums and the mix keep :meth:`__call__`'s bits; ``layer_residual``
        holds and updates this rank's rows only, and ``block_residual`` is
        read at those rows. ``scatter_columns`` also leaves every rank its
        column block of the residual in ``columns``, for it to inject.

        Returns:
            BF16 ``[T, H]`` normed mix of every row, as :meth:`__call__`
            returns, but with ``-0.0`` as ``+0.0``: a view of ``mixed`` that
            the next call overwrites.
        """
        self._require_owned_rows()
        if scatter_columns and self.ranks != self.RANKS:
            raise ValueError("the column blocks split H over 8 ranks")
        output = self.mixed[: partial.shape[0]]
        _load_attn_res_module().attn_res_junction_owned(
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
            self.reduced[parity],
            self.column_peers,
            self.column_rows,
            self.columns if scatter_columns else None,
            pdl_enabled(),
        )
        return output

    def gather_owned(self, owned: torch.Tensor, rows: int, parity: int) -> torch.Tensor:
        """Every row of a tensor of which each rank holds its :meth:`owned_rows`.

        Args:
            owned: BF16 ``[count, H]`` rows this rank owns of ``rows``.
            rows: Rows of the whole tensor, at most ``max_rows``.
            parity: 0 or 1, alternating between consecutive gathers; a gather
                and the next one on its parity must be separated by another
                collective of the group.

        Returns:
            BF16 ``[rows, H]``, with ``-0.0`` as ``+0.0``.
        """
        self._require_owned_rows()
        output = owned.new_empty(rows, owned.shape[1])
        _load_attn_res_module().attn_res_owned_gather(
            owned.contiguous(),
            self.gather[2 + parity],
            self.gather_multicast[2 + parity],
            self.rank,
            self.ranks,
            int(rows),
            output,
            pdl_enabled(),
        )
        return output

    def mix_owned_sum(
        self,
        prefix: torch.Tensor,
        projected: torch.Tensor,
        shared: torch.Tensor,
        parity: int,
        layer_residual: torch.Tensor,
        rows: int,
        block_residual: torch.Tensor,
        num_blocks: int,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        out_norm_weight: torch.Tensor,
        rms_eps: float,
    ) -> torch.Tensor:
        """:meth:`mix_owned` of rows this rank already holds summed: no reduce stage.

        This rank's residual rows are ``prefix + projected + shared`` (FP32
        left to right, rounded once, as ``add3``), mixed as
        :func:`attn_res_fwd_packed` mixes them without a delta, and every
        rank collects every mixed row.

        Args:
            prefix, projected, shared: BF16 ``[count, H]``, this rank's
                :meth:`owned_rows` of ``rows``.
            parity: 0 or 1, the mailbox parity :meth:`mix_owned` alternates with.
            layer_residual: BF16 ``[count, H]`` that receives the residual
                rows; it may be ``prefix``.
            rows: Rows of the whole tensor, at most ``max_rows``.
            block_residual: Block-major ``[blocks, rows, H]`` snapshots, read
                at this rank's rows.
            num_blocks: Number of leading snapshots to mix.
            res_weight, rms_weight, out_norm_weight: The mix's weights.
            rms_eps: Epsilon of both RMS normalizations.

        Returns:
            BF16 ``[rows, H]`` normed mix of every row, with ``-0.0`` as
            ``+0.0``: a view of ``mixed`` that the next call overwrites.
        """
        self._require_owned_rows()
        output = self.mixed[:rows]
        _load_attn_res_module().attn_res_owned_mix(
            prefix,
            projected,
            shared,
            self.gather[parity],
            self.gather_multicast[parity],
            self.rank,
            self.ranks,
            int(rows),
            layer_residual,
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


@dataclass(frozen=True)
class RowWindowRound:
    """A round of row windows that a producer stream opened for one waiting :class:`AttnResRowJunction` launch.

    Attributes:
        window_rows: Rows of each window of every rank's share.
        started: Recorded on the producer stream once the round is open,
            before the first window is stored; the launch waits for it.
    """

    window_rows: int
    started: torch.cuda.Event


class AttnResRowJunction:
    """Symmetric buffers for one launch of a TP8 multimem all-reduce whose rows their owners mix.

    Rank ``r`` owns rows ``[r * share, (r + 1) * share)`` of a ``T``-row partial, with
    ``share = ceil(T / 8)`` (``owned_rows``). A launch sums each owned row of a
    multimem-staged partial in the switch with the ``ld_reduce`` of
    ``multimem_all_reduce_staged``, mixes it as the CLUSTER = 1 token kernel,
    which keeps ``attn_res_fwd``'s bits, keeps the residual row, and multicasts
    the mixed row into every rank's ``hidden``. The sums equal the all-reduce's
    where the switch's order does not follow the loading rank, or ``T`` is a
    multiple of 8 and both split the same rows. A launch can also store each
    residual row's ``H / 8``-column blocks into the ``columns`` of the rank with
    that block's index, and :meth:`gather` brings every rank's owned rows of a
    tensor together. Built collectively; calls run in order on one stream.

    A launch can also start before the partial is complete: it then takes each
    window of every share once every rank has signalled it with
    :meth:`window_ready`, after storing the window's rows of its partial. Each
    rank's producer stream opens a round (:meth:`window_open`), whose handle the
    launch takes; signals carry the round, and the launch accepts only its own,
    so signals of a round whose launch never ran satisfy no later launch. Such a
    launch runs on its own stream with ``window_ctas`` CTAs, half the SMs at
    most, so the producer of the later windows runs beside it.

    Args:
        group: The 8-rank process group; every rank constructs with equal arguments.
        max_rows: Most rows a junction reduces.
        hidden_size: Row width; the kernel is built for 7168.
        timeout_ns: Bound on a windowed launch's barriers and window waits
            together, past which it traps.
    """

    RANKS = 8
    # Source counts (snapshots plus the residual) attn_res_rows_junction is instantiated for.
    MAX_SOURCES = 12
    # Windows of a share one launch takes as they are signalled.
    MAX_WINDOWS = 16

    def __init__(
        self,
        group: dist.ProcessGroup,
        max_rows: int,
        hidden_size: int,
        *,
        timeout_ns: int,
    ):
        import torch.distributed._symmetric_memory as symm_mem
        from cuda.bindings import runtime as cudart

        device = torch.device("cuda", torch.cuda.current_device())
        properties = torch.cuda.get_device_properties(device)
        self.max_rows = max_rows
        self.hidden_size = hidden_size
        self.rank = group.rank()
        self.window_ctas = self.window_ctas_for(properties.multi_processor_count)
        self.timeout_ns = timeout_ns
        # A lazy module load beside a waiting launch would wait for it to finish.
        _load_attn_res_module().attn_res_rows_load(device.index)
        # Its own stream: torch.cuda.Stream() hands out pool streams that wrap around and other components share.
        with torch.cuda.device(device):
            err, created = cudart.cudaStreamCreateWithFlags(
                cudart.cudaStreamNonBlocking
            )
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"cudaStreamCreateWithFlags: {err}")
        self.stream = torch.cuda.ExternalStream(int(created), device=device)
        # Recorded on the producer stream once a round is open; the launch waits for it.
        self.started = torch.cuda.Event()
        # The round last opened on this junction until a launch takes it.
        self.open_round: RowWindowRound | None = None
        # One flag per rank for each CTA the device can hold (256 threads each).
        self.flag_ctas = (
            properties.max_threads_per_multi_processor // 256
        ) * properties.multi_processor_count
        bf16 = dict(dtype=torch.bfloat16, device=device)
        self.hidden = symm_mem.empty((max_rows, hidden_size), **bf16)
        self.gathered = symm_mem.empty((max_rows, hidden_size), **bf16)
        self.columns = symm_mem.empty((max_rows, hidden_size // self.RANKS), **bf16)
        # Past the flags, each rank's window signals and this rank's round: one more symmetric allocation slowed decode.
        ready_offset = self.flag_ctas * self.RANKS
        flags = symm_mem.empty(
            (ready_offset + 2 * (self.MAX_WINDOWS * self.RANKS + 1),),
            dtype=torch.int32,
            device=device,
        )
        flags.zero_()
        # 64-bit rounds never wrap onto a value a stale signal still holds.
        self.ready = flags[ready_offset:].view(torch.int64)
        hidden_handle = symm_mem.rendezvous(self.hidden, group)
        gathered_handle = symm_mem.rendezvous(self.gathered, group)
        column_handle = symm_mem.rendezvous(self.columns, group)
        flag_handle = symm_mem.rendezvous(flags, group)
        if not hidden_handle.multicast_ptr or not gathered_handle.multicast_ptr:
            raise RuntimeError("the AttnRes row junction needs NVLink multicast memory")
        self.hidden_multicast = int(hidden_handle.multicast_ptr)
        self.gathered_multicast = int(gathered_handle.multicast_ptr)
        self.flags = flags
        self.flag_peers = torch.tensor(
            [int(p) for p in flag_handle.buffer_ptrs], dtype=torch.int64, device=device
        )
        self.column_peers = torch.tensor(
            [int(p) for p in column_handle.buffer_ptrs],
            dtype=torch.int64,
            device=device,
        )
        # Lent to the DSA prefill's inverse row exchange between gathers (prefill_head_exchange).
        self.gathered_handle = gathered_handle
        self.gathered_peers = torch.tensor(
            [int(p) for p in gathered_handle.buffer_ptrs],
            dtype=torch.int64,
            device=device,
        )
        self.ready_peers = self.flag_peers + ready_offset * flags.element_size()
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    @classmethod
    def owned_rows(cls, rows: int, rank: int) -> tuple[int, int]:
        """The first row and the row count rank ``rank`` owns of ``rows``.

        Args:
            rows: Rows of the partial.
            rank: Rank in the junction's group.

        Returns:
            ``(first_row, count)``; the last ranks own fewer rows, or none.
        """
        share = -(-rows // cls.RANKS)
        first_row = min(rank * share, rows)
        return first_row, min(share, rows - first_row)

    @staticmethod
    def window_ctas_for(sms: int) -> int:
        """CTAs of a launch that waits for windows on a GPU of ``sms`` SMs.

        Deadlock freedom needs the bound: the launch holds at most half the SMs,
        in CTA pairs, so the producers of the windows it waits for keep whole TPCs.

        Args:
            sms: Streaming multiprocessors of the GPU.

        Returns:
            An even CTA count at most ``sms / 2``; 0 where no pair fits.
        """
        return sms // 4 * 2

    @classmethod
    def window_rows_for(cls, rows: int, window_ctas: int) -> int | None:
        """Rows of each window of a share that a launch of ``window_ctas`` CTAs over ``rows`` rows takes.

        A window gives each CTA at least three rows: smaller windows pay their
        GEMM launch and signal for too little junction work. A share holds at
        most ``MAX_WINDOWS`` windows, as many as the signal slots, so a larger
        share takes larger windows. With fewer than three windows the first
        window's GEMM, beside the waiting launch, costs more than the overlap
        saves (measured).

        Args:
            rows: Rows of the partial.
            window_ctas: :meth:`window_ctas_for` of the GPU.

        Returns:
            The window's rows, or None where the partial should be complete at launch.
        """
        if window_ctas < 2:
            return None
        share = -(-rows // cls.RANKS)
        window = max(3 * window_ctas, -(-share // cls.MAX_WINDOWS))
        return window if -(-share // window) >= 3 else None

    def window_rows(self, rows: int) -> int | None:
        """:meth:`window_rows_for` this junction's GPU.

        Args:
            rows: Rows of the partial.

        Returns:
            The window's rows, or None where the partial should be complete at launch.
        """
        return self.window_rows_for(rows, self.window_ctas)

    def serves(self, partial: torch.Tensor, num_sources: int) -> bool:
        """Whether a junction reduces this partial and mixes this many sources.

        Args:
            partial: A rank's staged partial rows.
            num_sources: Snapshots mixed plus the residual.

        Returns:
            Whether ``partial`` is BF16 ``[T, H]`` with ``T`` at most
            ``max_rows``, and ``num_sources`` is at most ``MAX_SOURCES``.
        """
        return (
            partial.ndim == 2
            and partial.shape[1] == self.hidden_size
            and partial.dtype == torch.bfloat16
            and 0 < partial.shape[0] <= self.max_rows
            and num_sources <= self.MAX_SOURCES
        )

    def __call__(
        self,
        partial: torch.Tensor,
        partial_multicast: int,
        layer_residual: torch.Tensor,
        has_delta: bool,
        block_residual: torch.Tensor,
        num_blocks: int,
        res_weight: torch.Tensor,
        rms_weight: torch.Tensor,
        out_norm_weight: torch.Tensor,
        rms_eps: float,
        *,
        scatter_columns: bool,
        window_round: RowWindowRound | None,
    ) -> torch.Tensor:
        """All-reduce ``partial`` and mix this rank's rows as :func:`attn_res_fwd_packed`.

        Args:
            partial: This rank's staged partial rows that :meth:`serves` accepts
                with ``num_blocks + 1`` sources.
            partial_multicast: ``multimem_multicast_address`` of ``partial``.
            layer_residual: BF16 ``[count, H]`` residual of this rank's
                ``owned_rows``, updated in place.
            has_delta: Add the sum into ``layer_residual``; else write it there.
            block_residual: BF16 ``[K, T, H]`` snapshots; the owned rows of the
                first ``num_blocks`` are read.
            num_blocks: Number of snapshots mixed before the residual.
            res_weight: BF16 ``[H]`` scorer projection weight.
            rms_weight: BF16 ``[H]`` score RMSNorm weight.
            out_norm_weight: BF16 ``[H]`` output RMSNorm weight.
            rms_eps: Epsilon of both RMS normalizations.
            scatter_columns: Also store the residual rows' column blocks into
                their ranks' ``columns``.
            window_round: The round :meth:`window_open` last opened, whose
                windows every rank stores and signals on the current stream
                before this call; the launch then runs on ``stream`` after the
                round's start and takes each window as it lands, and the
                current stream joins it. None when every rank's partial is
                complete at launch, which then runs on the current stream.

        Returns:
            BF16 ``[T, H]`` normed mix of every row, ``rmsnorm(mix) *
            out_norm_weight``, a view of ``hidden`` that the next junction
            overwrites.

        Raises:
            ValueError: ``window_round`` is not the round last opened, or a
                launch already took it.
        """
        launch = functools.partial(
            _load_attn_res_module().attn_res_rows_junction,
            partial,
            int(partial_multicast),
            self.hidden,
            self.hidden_multicast,
            self.flag_peers,
            self.flag_ctas,
            self.column_peers if scatter_columns else None,
            self.rank,
            layer_residual,
            has_delta,
            block_residual,
            res_weight,
            rms_weight,
            out_norm_weight,
            int(num_blocks),
            float(rms_eps),
        )
        if window_round is None:
            launch(None, 0, 0, int(self.timeout_ns))
            return self.hidden[: partial.shape[0]]
        if window_round is not self.open_round:
            raise ValueError("A launch takes the round last opened, once")
        self.open_round = None
        producer = torch.cuda.current_stream()
        # Enqueued after every window's GEMM and signal: lazy kernel loading must not wait on the spinning launch.
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(window_round.started)
            launch(
                self.ready,
                int(window_round.window_rows),
                int(self.window_ctas),
                int(self.timeout_ns),
            )
        producer.wait_stream(self.stream)
        return self.hidden[: partial.shape[0]]

    def window_open(self, window_rows: int) -> RowWindowRound:
        """Open a round of windows on the current stream for the next launch that takes them.

        Args:
            window_rows: Rows of each window of every rank's share.

        Returns:
            The round, for :meth:`window_ready` and the launch.
        """
        if window_rows < 1:
            raise ValueError(f"window_rows must be positive, got {window_rows}")
        _load_attn_res_module().attn_res_rows_windows_open(self.ready)
        self.started.record(torch.cuda.current_stream())
        self.open_round = RowWindowRound(int(window_rows), self.started)
        return self.open_round

    def window_ready(self, window_round: RowWindowRound, window: int) -> None:
        """Signal ``window`` of this rank's partial, stored by earlier work on this stream, to every rank.

        Args:
            window_round: The round last opened, not yet taken by a launch.
            window: The window, rows ``[window * window_rows, (window + 1) *
                window_rows)`` of every share.
        """
        if window_round is not self.open_round:
            raise ValueError("Windows are signalled in the round last opened")
        _load_attn_res_module().attn_res_rows_window_ready(
            self.ready_peers, self.ready, self.rank, int(window)
        )

    def gather(self, owned: torch.Tensor, rows: int) -> torch.Tensor:
        """Every row of a tensor of which each rank holds its :meth:`owned_rows`.

        Args:
            owned: BF16 ``[count, H]`` rows this rank owns of ``rows``.
            rows: Rows of the whole tensor, at most ``max_rows``.

        Returns:
            BF16 ``[rows, H]``, a view of ``gathered`` that the next gather
            overwrites, as does a DSA prefill's inverse row exchange it is lent to.
        """
        _load_attn_res_module().attn_res_rows_gather(
            owned.contiguous(),
            self.gathered,
            self.gathered_multicast,
            int(rows),
            self.flag_peers,
            self.flag_ctas,
            self.rank,
        )
        return self.gathered[:rows]
