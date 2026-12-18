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

# -*- coding: utf-8 -*-

import torch
from tokenspeed_kernel.ops.attention.gdn import GdnStateCheckpoints
from tokenspeed_kernel.ops.attention.gdn._triton.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h,
)
from tokenspeed_kernel.ops.attention.gdn._triton.chunk_o import chunk_fwd_o
from tokenspeed_kernel.ops.attention.gdn._triton.chunk_scaled_dot_kkt import (
    chunk_scaled_dot_kkt_fwd,
)
from tokenspeed_kernel.ops.attention.gdn._triton.cumsum import chunk_local_cumsum
from tokenspeed_kernel.ops.attention.gdn._triton.index import (
    propagate_total_chunks_hint,
)
from tokenspeed_kernel.ops.attention.gdn._triton.l2norm import l2norm_fwd
from tokenspeed_kernel.ops.attention.gdn._triton.solve_tril import solve_tril
from tokenspeed_kernel.ops.attention.gdn._triton.utils import (
    SUPPRESS_LEVEL,
    autocast_custom_fwd,
    input_guard,
)
from tokenspeed_kernel.ops.attention.gdn._triton.wy_fast import recompute_w_u_fwd


def chunk_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.LongTensor | None = None,
    return_h: bool = False,
    state_checkpoints: GdnStateCheckpoints | None = None,
    num_householder: int = 1,
    decay_lower_bound: float | None = None,
    cu_seqlens_sub: torch.LongTensor | None = None,
):
    sub_bounds = cu_seqlens if num_householder == 1 else cu_seqlens_sub
    g = chunk_local_cumsum(
        g,
        chunk_size=64,
        cu_seqlens=cu_seqlens,
        num_householder=num_householder,
        decay_lower_bound=decay_lower_bound,
        cu_seqlens_sub=sub_bounds,
    )
    # obtain WY representation. u is actually the new v.
    A = chunk_scaled_dot_kkt_fwd(
        k=k, beta=beta, g_cumsum=g, cu_seqlens=sub_bounds, output_dtype=torch.float32
    )
    A = solve_tril(A=A, cu_seqlens=sub_bounds, output_dtype=k.dtype)
    w, u = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        g_cumsum=g,
        cu_seqlens=sub_bounds,
    )
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=sub_bounds,
        state_checkpoints=state_checkpoints,
        num_householder=num_householder,
    )
    o = chunk_fwd_o(
        q=q,
        k=k,
        v=v_new,
        h=h,
        g=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
        num_householder=num_householder,
        cu_seqlens_sub=sub_bounds,
    )
    if SUPPRESS_LEVEL < 3 and not return_h:
        return g, o, A, final_state, None, None, None
    elif SUPPRESS_LEVEL >= 3:
        return g, o, A, final_state, w, h, v_new
    else:
        return g, o, A, final_state, None, h, None


class ChunkGatedDeltaRuleFunction(torch.autograd.Function):

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool,
        cu_seqlens: torch.LongTensor | None = None,
        use_qk_l2norm_in_kernel: bool = False,
        state_checkpoints: GdnStateCheckpoints | None = None,
        num_householder: int = 1,
        decay_lower_bound: float | None = None,
        cu_seqlens_sub: torch.LongTensor | None = None,
    ):
        if use_qk_l2norm_in_kernel:
            q = l2norm_fwd(q)
            k = l2norm_fwd(k)

        g, o, A, final_state, w, h, v_new = chunk_gated_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            state_checkpoints=state_checkpoints,
            num_householder=num_householder,
            decay_lower_bound=decay_lower_bound,
            cu_seqlens_sub=cu_seqlens_sub,
        )
        return o.to(q.dtype), final_state


@torch.compiler.disable
def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    head_first: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    output_h: bool = False,
    state_checkpoints: GdnStateCheckpoints | None = None,
    *,
    num_householder: int = 1,
    decay_lower_bound: float | None = None,
):
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, T, H, K]` if `head_first=False` else `[B, H, T, K]`.
        k (torch.Tensor):
            keys of shape `[B, T, H, K]` if `head_first=False` else `[B, H, T, K]`.
        v (torch.Tensor):
            values of shape `[B, T, H, V]` if `head_first=False` else `[B, H, T, V]`.
        g (torch.Tensor):
            (forget) gating tensor (in log space!) of shape `[B, T, H]` if `head_first=False` else `[B, H, T]`.
        beta (torch.Tensor):
            betas of shape `[B, T, H]` if `head_first=False` else `[B, H, T]`.
        scale (Optional[int]):
            Scale factor for the RetNet attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, H, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, H, K, V]`. Default: `False`.
        cu_seqlens (torch.LongTensor):
            Cumulative sequence lengths of shape `[N+1]` used for variable-length training,
            consistent with the FlashAttention API.
        head_first (Optional[bool]):
            Whether the inputs are in the head-first format, which is not supported for variable-length inputs.
            Default: `False`.
        state_checkpoints (Optional[GdnStateCheckpoints]):
            Receives the FP32 K-last state after every `every_n_tokens` whole
            tokens of each sequence. Default: `None`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, T, H, V]` if `head_first=False` else `[B, H, T, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, H, K, V]` if `output_final_state=True` else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        # inputs with equal lengths
        >>> B, T, H, K, V = 4, 2048, 4, 512, 512
        >>> q = torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda')
        >>> k = F.normalize(torch.randn(B, T, H, K, dtype=torch.bfloat16, device='cuda'), p=2, dim=-1)
        >>> v = torch.randn(B, T, H, V, dtype=torch.bfloat16, device='cuda')
        >>> beta = torch.rand(B, T, H, dtype=torch.bfloat16, device='cuda').sigmoid()
        >>> g = F.logsigmoid(torch.rand(B, T, H, dtype=torch.bfloat16, device='cuda'))
        >>> h0 = torch.randn(B, H, K, V, dtype=torch.bfloat16, device='cuda')
        >>> o, ht = chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True
        )
        # for variable-length inputs, the batch size `B` is expected to be 1 and `cu_seqlens` is required
        >>> q, k, v, beta, g = (x.reshape(1, -1, *x.shape[2:]) for x in (q, k, v, beta, g))
        # for a batch with 4 sequences, `cu_seqlens` with 5 start/end positions are expected
        >>> cu_seqlens = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o_var, ht_var = chunk_gated_delta_rule(
            q, k, v, g, beta,
            initial_state=h0,
            output_final_state=True,
            cu_seqlens=cu_seqlens
        )
    """
    assert q.dtype == k.dtype == v.dtype
    assert (
        q.dtype != torch.float32
    ), "ChunkGatedDeltaRuleFunction does not support float32. Please use bfloat16."

    if head_first:
        raise DeprecationWarning(
            "head_first is deprecated and will be removed in a future version. "
            "Please use head_first=False for now instead."
        )
    if num_householder == 1:
        if k.ndim == 5:
            k = k.squeeze(3)
        if v.ndim == 5:
            v = v.squeeze(3)
        if beta.ndim == 4:
            beta = beta.squeeze(3)
        assert (
            len(beta.shape) == 3
        ), "beta must be of shape [B, T, H] if head_first=False, or [B, H, T] otherwise."
        cu_seqlens_sub = cu_seqlens
    else:
        assert k.ndim == 5 and v.ndim == 5 and beta.ndim == 4, (
            "GDP prefill expects head-major k [B, T, H, n, K], "
            "v [B, T, HV, n, V], beta [B, T, HV, n]"
        )
        B, T_tok = q.shape[0], q.shape[1]
        k = (
            k.transpose(2, 3)
            .contiguous()
            .reshape(B, T_tok * num_householder, k.shape[2], k.shape[4])
        )
        v = (
            v.transpose(2, 3)
            .contiguous()
            .reshape(B, T_tok * num_householder, v.shape[2], v.shape[4])
        )
        beta = (
            beta.transpose(2, 3)
            .contiguous()
            .reshape(B, T_tok * num_householder, beta.shape[2])
        )
        if cu_seqlens is not None:
            cu_seqlens_sub = cu_seqlens.to(torch.int64) * num_householder
            propagate_total_chunks_hint(cu_seqlens, cu_seqlens_sub, num_householder)
        else:
            cu_seqlens_sub = None
    if cu_seqlens is not None:
        if q.shape[0] != 1:
            raise ValueError(
                f"The batch size is expected to be 1 rather than {q.shape[0]} when using `cu_seqlens`."
                f"Please flatten variable-length inputs before processing."
            )
        if initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
            raise ValueError(
                f"The number of initial states is expected to be equal to the number of input sequences, "
                f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}."
            )
    if scale is None:
        scale = k.shape[-1] ** -0.5
    if output_h:
        q, k, v, g, beta = (x.contiguous() for x in (q, k, v, g, beta))
        if initial_state is not None:
            initial_state = initial_state.contiguous()
        if use_qk_l2norm_in_kernel:
            q = l2norm_fwd(q)
            k = l2norm_fwd(k)
        g, o, A, final_state, w, h, v_new = chunk_gated_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            return_h=True,
            state_checkpoints=state_checkpoints,
            num_householder=num_householder,
            decay_lower_bound=decay_lower_bound,
            cu_seqlens_sub=cu_seqlens_sub,
        )
        o = o.to(q.dtype)
        return o, final_state, h
    else:
        o, final_state = ChunkGatedDeltaRuleFunction.apply(
            q,
            k,
            v,
            g,
            beta,
            scale,
            initial_state,
            output_final_state,
            cu_seqlens,
            use_qk_l2norm_in_kernel,
            state_checkpoints,
            num_householder,
            decay_lower_bound,
            cu_seqlens_sub,
        )
        return o, final_state
