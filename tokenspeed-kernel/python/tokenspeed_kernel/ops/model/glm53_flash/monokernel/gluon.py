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

"""Shims that register the AMD Gluon GLM-5.3-Flash FFN monokernel."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any

import torch
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

# Only an absent AMD package skips the registration; an import error inside
# an installed one propagates.
if importlib.util.find_spec("tokenspeed_kernel_amd") is not None:
    # The package defines its dataclasses before it imports this module.
    from tokenspeed_kernel.ops.model.glm53_flash.monokernel import (
        Glm53FlashDsaCaches,
        Glm53FlashDsaFront,
        Glm53FlashFfnOutputs,
    )
    from tokenspeed_kernel_amd._triton import compile_ahead
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.n16_weights import (
        n16_mxfp4_shape,
    )
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm53_flash import dense as _dense
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm53_flash import dims as _dims
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm53_flash import dsa as _dsa
    from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm53_flash import layer as _layer

    _GFX950 = CapabilityRequirement(
        min_arch_version=ArchVersion(9, 5),
        max_arch_version=ArchVersion(9, 5),
        vendors=frozenset({"amd"}),
    )
    _SIGNATURES = format_signatures("h", "dense", {torch.bfloat16})
    _TRAITS = {"rows": frozenset(range(1, _layer.MAX_ROWS + 1))}
    # The model constants the kernel bakes in: a dense layer's, then a MoE
    # layer's too.
    _DENSE_CONSTANTS = {
        "sinkhorn_iters": 20,
        "swiglu_limit": _dims.SWIGLU_LIMIT,
    }
    _CONSTANTS = {
        **_DENSE_CONSTANTS,
        "routed_scale": _dims.ROUTED_SCALE,
        "top_k": _dims.TOP_K,
        # One expert group: the plain top 8 of the biased sigmoid scores.
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": True,
        "scoring_func": "sigmoid",
    }

    def _require(ok: bool, what: str) -> None:
        if not ok:
            raise ValueError(f"GLM-5.3-Flash FFN monokernel: unsupported {what}")

    @dataclass(frozen=True)
    class _Weights:
        dims: Any
        hc: tuple  # FP32 fn [24, 4 H], scale [3], base [24]
        norm: torch.Tensor  # BF16 [H]
        # A MoE layer's router (BF16 gate [E, H], FP32 bias [E]), N16 banks
        # (w13, s13, w2, s2) and shared expert (MFMA-tile weights, N16
        # scales); None for a dense layer's.
        router: tuple | None
        routed: tuple | None
        shared: tuple | None
        # A dense layer's E4M3 gate_up and down weights with their FP32
        # block scales (w13, s13, w2, s2), None for a MoE layer's; and the
        # row counts at which the regular path's producers quantize their
        # inputs (the regular GEMM's tile depends on it).
        dense: tuple | None
        fp8_rows: tuple[int, ...]
        # The mHC RMS, mHC and FFN norm epsilons, and the next layer's
        # attention norm's (the FFN norm's without a tail).
        eps: tuple[float, float, float, float]
        tail: tuple | None  # the next layer's (fn, scale, base, norm)
        # The next layer's DSA front: (DsaDims, its weights in DsaOps'
        # order, the latent norms' epsilon), or None.
        dsa: tuple | None

    # The DSA front's weights in DsaOps' order: the first six, then seven.
    _DSA_HEAD = ("w_qkv", "s_qkv", "w_qn", "w_kvn", "w_qb", "s_qb")
    _DSA_INDEX = ("w_ik", "w_ig", "w_iq", "ln_w", "ln_b", "ape", "w_kc")

    def _pack_dsa(dsa: dict[str, Any], H: int) -> tuple:
        """The next layer's DSA front: ``(DsaDims, weights, norm_eps)``."""
        c = dsa["constants"]
        w_qkv, s_qkv, w_qb, s_qb = (dsa[k] for k in ("w_qkv", "s_qkv", "w_qb", "s_qb"))
        w_kc = dsa["w_kc"]
        heads, kv_lora, nope = w_kc.shape
        q_lora = dsa["w_qn"].shape[0]
        ih_id = dsa["w_iq"].shape[0]
        index_dim = dsa["ln_w"].shape[0]
        try:
            dd = _dsa.DsaDims(
                heads=heads,
                q_lora=q_lora,
                kv_lora=kv_lora,
                nope=nope,
                tokens=int(c["tokens"]),
                page=int(c["page"]),
                index_heads=ih_id // index_dim,
                index_dim=index_dim,
                kpool=dsa["ape"].shape[0],
                index_rows=int(c["index_rows"]),
                index_eps=float(c["index_eps"]),
            )
        except ValueError as error:
            _require(False, f"DSA front ({error})")
        f8, f32, bf16 = torch.float8_e4m3fn, torch.float32, torch.bfloat16
        _require(
            w_qkv.dtype == f8
            and w_qkv.shape[1] == H
            and w_qkv.shape[0] >= dd.qkv_width
            and s_qkv.dtype == f32
            and s_qkv.shape == (-(-w_qkv.shape[0] // 128), H // 128)
            and w_qb.dtype == f8
            and w_qb.shape == (dd.q_width, q_lora)
            and s_qb.dtype == f32
            and s_qb.shape == (dd.q_width // 128, q_lora // 128)
            and dsa["w_kvn"].shape == (kv_lora,)
            and dsa["w_ik"].dtype == bf16
            and dsa["w_ik"].shape == (index_dim + dd.index_heads, H)
            and dsa["w_ig"].dtype == bf16
            and dsa["w_ig"].shape == (index_dim, H)
            and dsa["w_iq"].dtype == bf16
            and dsa["w_iq"].shape == (ih_id, q_lora)
            and dsa["ln_w"].dtype == f32
            and dsa["ln_b"].dtype == f32
            and dsa["ln_b"].shape == (index_dim,)
            and dsa["ape"].dtype == f32
            and dsa["ape"].shape == (dd.kpool, index_dim)
            and w_kc.dtype == bf16,
            "DSA front weights (E4M3 block-128 projections, a BF16 indexer)",
        )
        weights = tuple(dsa[k] for k in _DSA_HEAD + _DSA_INDEX)
        for tensor in weights:
            _require(tensor.is_contiguous(), "a DSA front weight is not contiguous")
        return dd, weights, float(c["norm_eps"])

    def _pack_dense(dense: dict[str, Any], H: int, world: int) -> tuple:
        """A dense layer's MLP: ``(Dims, (w13, s13, w2, s2), fp8_rows)``."""
        w13, s13, w2, s2 = (dense[k] for k in ("w13", "s13", "w2", "s2"))
        inter = w2.shape[1]
        f8, f32 = torch.float8_e4m3fn, torch.float32
        _require(
            w13.dtype == f8
            and w13.shape == (2 * inter, H)
            and s13.dtype == f32
            and s13.shape == (2 * inter // 128, H // 128)
            and w2.dtype == f8
            and w2.shape == (H, inter)
            and s2.dtype == f32
            and s2.shape == (H // 128, inter // 128)
            and inter % 128 == 0,
            "dense MLP weights (E4M3 with FP32 128x128 block scales)",
        )
        for tensor in (w13, s13, w2, s2):
            _require(tensor.is_contiguous(), "a dense MLP weight is not contiguous")
        # The launch's codes, scales and SwiGLU rows reuse a MoE launch's
        # route rows (_dense_workspace).
        _require(
            H + H // 32 + 2 * inter <= 2 * _dims.PICKS * H,
            f"dense MLP width {inter}",
        )
        try:
            dims = _dims.Dims(hidden=H, inter=int(dense["expert_inter"]), world=world)
        except ValueError:
            _require(False, f"dimensions (H {H}, TP {world})")
        return dims, (w13, s13, w2, s2), tuple(sorted(dense["fp8_rows"]))

    def _pack_moe(t: dict[str, Any], H: int, world: int) -> tuple:
        """A MoE layer's FFN: ``(Dims, router, routed, shared)``."""
        gate, bias = t["gate"], t["bias"]
        _require(
            gate.dtype == torch.bfloat16
            and gate.shape == (_dims.EXPERTS, H)
            and bias.dtype == torch.float32
            and bias.shape == (_dims.EXPERTS,),
            "router",
        )
        experts = t["experts"]
        routed = (
            experts.w13_weight,
            experts.w13_weight_scale,
            experts.w2_weight,
            experts.w2_weight_scale,
        )
        try:
            num_experts, hidden, inter = n16_mxfp4_shape(*routed)
        except ValueError:
            _require(False, "routed experts (not the gfx950 A4W4 N16 banks)")
        _require(num_experts == _dims.EXPERTS and hidden == H, "routed expert shapes")
        state = experts._moe_backend_state
        _require(state is not None, "MoE without the shared expert in its launch")
        shared = (state.w13, state.w13_scale, state.w2, state.w2_scale)
        _require(
            shared[0].shape == (2 * inter, H // 2)
            and shared[2].shape == (H, inter // 2),
            "shared expert shapes",
        )
        try:
            dims = _dims.Dims(hidden=H, inter=inter, world=world)
        except ValueError:
            _require(False, f"dimensions (H {H}, inter {inter}, TP {world})")
        for tensor in (gate, bias, *shared):
            _require(tensor.is_contiguous(), "a weight is not contiguous")
        return dims, (gate, bias), routed, shared

    def _pack(tensors: dict[str, Any], world: int) -> _Weights:
        t = tensors
        constants = t["constants"]
        dense = t.get("dense")
        for name, value in (_DENSE_CONSTANTS if dense else _CONSTANTS).items():
            _require(constants[name] == value, f"model constant {name}")
        fn, scale, base, norm = t["hc_fn"], t["hc_scale"], t["hc_base"], t["norm"]
        H = norm.shape[0]
        _require(
            fn.dtype == torch.float32
            and fn.shape == (_dims.MIXES, _dims.HC * H)
            and scale.dtype == torch.float32
            and scale.shape == (3,)
            and base.dtype == torch.float32
            and base.shape == (_dims.MIXES,)
            and norm.dtype == torch.bfloat16,
            "FFN mixes or norm",
        )
        if dense is not None:
            dims, dense, fp8_rows = _pack_dense(dense, H, world)
            router = routed = shared = None
        else:
            dims, router, routed, shared = _pack_moe(t, H, world)
            fp8_rows = ()
        for tensor in (fn, scale, base, norm):
            _require(tensor.is_contiguous(), "a weight is not contiguous")
        tail = t.get("tail")
        tail_eps = constants["norm_eps"]
        if tail is not None:
            tail_eps = tail["norm_eps"]
            tail = (tail["hc_fn"], tail["hc_scale"], tail["hc_base"], tail["norm"])
            for tensor, like in zip(tail, (fn, scale, base, norm)):
                _require(
                    tensor.dtype == like.dtype
                    and tensor.shape == like.shape
                    and tensor.is_contiguous(),
                    "the next layer's attention boundary",
                )
        dsa = t.get("dsa")
        if dsa is not None:
            _require(tail is not None, "a DSA front without the next layer's entry")
            dsa = _pack_dsa(dsa, H)
        return _Weights(
            dims=dims,
            hc=(fn, scale, base),
            norm=norm,
            router=router,
            routed=routed,
            shared=shared,
            dense=dense,
            fp8_rows=fp8_rows,
            eps=(
                float(constants["rms_eps"]),
                float(constants["hc_eps"]),
                float(constants["norm_eps"]),
                float(tail_eps),
            ),
            tail=tail,
            dsa=dsa,
        )

    def _dense_dims(weights: _Weights, rows: int):
        """A dense layer's MLP tiles at ``rows`` rows (the regular GEMMs')."""
        return _dense.dense_dims(
            weights.dims.hidden, weights.dense[2].shape[1], rows, weights.fp8_rows
        )

    def _plan(weights: _Weights, rows: int, tail: bool):
        """The launch's plan: with a tail of a layer packed with a DSA front,
        the front's too; a dense layer's runs its dense MLP."""
        dd = weights.dsa[0] if tail and weights.dsa is not None else None
        nd = _dense_dims(weights, rows) if weights.dense is not None else None
        return _layer.ffn_plan(weights.dims, rows, tail, dd, nd)

    @register_kernel(
        "monokernel",
        "glm53_flash_ffn_prepare",
        name="gluon_glm53_flash_ffn_prepare_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_glm53_flash_ffn_prepare_gfx950(
        tensors: dict[str, Any], max_rows: int, world: int
    ) -> tuple[_Weights, int, dict[int, str]]:
        """The packed weights, the mailbox pairs of the widest launch (every
        plan lays the mailbox out alike) and why the plans of fewer rows
        refuse some row counts, by row count."""
        weights = _pack(tensors, world)
        tail = weights.tail is not None
        # A dense layer's tiles follow the rows: every row count has them.
        if weights.dense is not None:
            for rows in range(1, max_rows):
                _dense_dims(weights, rows)
        plan = _plan(weights, max_rows, tail)
        refusals = {}
        for rows in range(1, max_rows):
            try:
                _plan(weights, rows, tail)
            except ValueError as error:
                refusals[rows] = str(error)
        return weights, plan.scratch_pairs, refusals

    @register_kernel(
        "monokernel",
        "glm53_flash_ffn_outputs",
        name="gluon_glm53_flash_ffn_outputs_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_glm53_flash_ffn_outputs_gfx950(
        weights: _Weights, rows: int, device: torch.device
    ) -> Glm53FlashFfnOutputs:
        """A launch's outputs and its workspaces for ``rows`` rows."""
        return _allocate(weights, rows, device)

    def _allocate(
        weights: _Weights, rows: int, device: torch.device
    ) -> Glm53FlashFfnOutputs:
        H, inter = weights.dims.hidden, weights.dims.inter
        picks = rows * _dims.PICKS
        f32 = {"dtype": torch.float32, "device": device}
        u8 = {"dtype": torch.uint8, "device": device}
        bf16 = {"dtype": torch.bfloat16, "device": device}
        workspace = (
            torch.zeros(rows, _dims.HC, H, **bf16),  # res' (the attention post)
            torch.zeros(rows, _dims.HC, **f32),  # the FFN pre mix
            torch.zeros(rows, _dims.HC, **f32),  # the FFN post mix
            torch.zeros(rows, _dims.HC, _dims.HC, **f32),  # the FFN comb mix
            torch.zeros(rows, H, **bf16),  # the MoE input
            torch.zeros(rows, H // 2, **u8),  # its MXFP4 codes
            torch.zeros(rows, H // 32, **u8),  # and scales
            torch.zeros(picks, inter // 2, **u8),  # the experts' intermediates
            torch.zeros(picks, inter // 32, **u8),  # and their scales
            # The route rows; a dense layer's launch keeps its input codes
            # and SwiGLU rows there (_dense_workspace).
            torch.zeros(picks, H, **bf16),
            # The expert tasks' ticket counter: 0 between launches.
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.zeros(rows, _dims.HC, **f32),  # the next attention pre mix
        )
        front = None
        if weights.dsa is not None:
            dd = weights.dsa[0]
            f8 = {"dtype": torch.float8_e4m3fn, "device": device}
            front = Glm53FlashDsaFront(
                query=torch.zeros(rows, dd.heads, dd.kv_lora, **f8),
                index_query=torch.zeros(rows, dd.index_heads, dd.index_dim, **bf16),
                index_kwg=torch.zeros(rows, dd.ik_width, **bf16),
                workspace=(
                    torch.zeros(rows, dd.qkv_width, **bf16),  # q_a | kv_a
                    torch.zeros(rows, dd.q_lora, **bf16),  # the normed q latent
                    torch.zeros(rows, dd.q_lora, **f8),  # its codes
                    torch.zeros(rows, dd.q_lora // 128, **f32),  # and scales
                    torch.zeros(rows, dd.q_width, **bf16),  # q_b's output
                    # dqa's sums of squares, 32 columns a task
                    torch.zeros(rows, dd.qkv_width // 32, **f32),
                    # the index query before its rotation
                    torch.zeros(rows, dd.index_heads * dd.index_dim, **bf16),
                ),
            )
        return Glm53FlashFfnOutputs(
            residual=torch.zeros(rows, _dims.HC, H, **bf16),
            post=torch.zeros(rows, _dims.HC, **f32),
            comb=torch.zeros(rows, _dims.HC, _dims.HC, **f32),
            x=torch.zeros(rows, H, **bf16),
            codes=torch.zeros(rows, H, dtype=torch.float8_e4m3fn, device=device),
            scales=torch.zeros(rows, H // 128, **f32),
            workspace=workspace,
            dsa=front,
        )

    def _dense_workspace(
        route: torch.Tensor, rows: int, H: int, inter: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """A dense layer's launch's E4M3 input codes ``[rows, H]``, their
        FP32 scales ``[rows, H / 128]`` and its BF16 SwiGLU rows ``[rows,
        inter]``, in the route rows' memory (``_pack_dense`` checks the
        fit), each 16-byte aligned."""
        raw = route.view(torch.uint8).view(-1)
        codes = raw[: rows * H].view(torch.float8_e4m3fn).view(rows, H)
        at = rows * H
        scales = raw[at : at + rows * H // 32].view(torch.float32).view(rows, -1)
        at += rows * H // 32
        act = raw[at : at + 2 * rows * inter].view(torch.bfloat16).view(rows, inter)
        return codes, scales, act

    def _eps(weights: _Weights) -> tuple[float, ...]:
        """The launch's epsilons; a launch without a DSA tail reads no latent
        norms, whose slot repeats the FFN norm's (one binary)."""
        dsa_eps = weights.eps[2] if weights.dsa is None else weights.dsa[2]
        return (*weights.eps, dsa_eps)

    def _dsa_ops(
        weights: _Weights, rows: int, front: Glm53FlashDsaFront, c: Glm53FlashDsaCaches
    ) -> tuple[tuple, tuple]:
        """A DSA front's ``(dsa_ops, dsa_scalars)`` over the leading ``rows``
        rows."""
        head, index = weights.dsa[1][:6], weights.dsa[1][6:]
        dd = weights.dsa[0]
        requests = rows // dd.tokens
        kv_cache = c.kv_cache
        if kv_cache.dim() == 3:
            # [slots, 1, kv_lora] rows: their pages are dd.page rows apart.
            kv_cache = kv_cache.view(-1, dd.page, 1, kv_cache.shape[-1])
        index_dtypes = (torch.int32, torch.int64)
        checks = {
            "MLA cache": kv_cache.dtype == torch.float8_e4m3fn
            and kv_cache.shape[1:] == (dd.page, 1, dd.kv_lora),
            "write locations": c.locs.dtype in index_dtypes and c.locs.shape == (rows,),
            "tail rings": c.tail_k.shape[1] >= dd.min_tail
            and c.tail_k.shape[2] == dd.index_dim
            and c.tail_g.shape == c.tail_k.shape
            and c.tail_g.stride() == c.tail_k.stride(),
            "lengths": c.seq_lens.dtype in index_dtypes
            and c.seq_lens.shape == (requests,),
            "pool slots": c.slots.dtype in index_dtypes
            and c.slots.shape == (requests,),
            "page table": c.table.dtype in index_dtypes
            and c.table.shape[0] == requests
            and c.table.stride(1) == 1,
            "index plane": c.index_k.shape[1:] == (dd.index_rows, dd.index_dim)
            and c.index_s.shape[:2] == c.index_k.shape[:2],
        }
        bad = [name for name, ok in checks.items() if not ok]
        _require(not bad, f"DSA front caches ({', '.join(bad)}; {_describe(c)})")
        ws = front.workspace
        ops = (
            *head,
            *(t[:rows] for t in ws),
            kv_cache,
            c.locs,
            *index,
            front.index_kwg[:rows],
            front.index_query[:rows],
            front.query[:rows],
            c.tail_k,
            c.tail_g,
            c.seq_lens,
            c.slots,
            c.table,
            c.index_k,
            c.index_s,
        )
        return ops, _dsa.cache_scalars(
            kv_cache, c.tail_k, c.table, c.index_k, c.index_s
        )

    def _describe(c: Glm53FlashDsaCaches) -> str:
        """Every cache tensor's dtype and shape, for an error."""
        return ", ".join(
            f"{name} {t.dtype} {tuple(t.shape)}" for name, t in vars(c).items()
        )

    def _dsa_placeholder_caches(dd, rows: int, device: torch.device):
        """Caches of a DSA front's dtypes for a compile ahead (their strides
        and bounds do not specialize the binary)."""
        requests = rows // dd.tokens
        return Glm53FlashDsaCaches(
            kv_cache=torch.empty(
                2, dd.page, 1, dd.kv_lora, dtype=torch.float8_e4m3fn, device=device
            ),
            locs=torch.zeros(rows, dtype=torch.int64, device=device),
            tail_k=torch.empty(
                requests + 1,
                dd.min_tail,
                dd.index_dim,
                dtype=torch.bfloat16,
                device=device,
            ),
            tail_g=torch.empty(
                requests + 1,
                dd.min_tail,
                dd.index_dim,
                dtype=torch.bfloat16,
                device=device,
            ),
            seq_lens=torch.zeros(requests, dtype=torch.int32, device=device),
            slots=torch.zeros(requests, dtype=torch.int64, device=device),
            table=torch.zeros(requests, 1, dtype=torch.int32, device=device),
            index_k=torch.empty(
                2, dd.index_rows, dd.index_dim, dtype=torch.float8_e4m3fn, device=device
            ),
            index_s=torch.empty(
                2, dd.index_rows, 1, dtype=torch.float32, device=device
            ),
        )

    def _ops(
        weights: _Weights,
        rows: int,
        attn_part: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        outputs: Glm53FlashFfnOutputs,
    ) -> tuple[tuple, ...]:
        """The launch's operand bundles over the leading ``rows`` rows: a
        MoE layer's launch reads the router's and the experts' (the dense
        MLP's are placeholders), a dense layer's the dense MLP's (the
        router's and the experts' are placeholders)."""
        o = outputs
        res_mid, pre, ffn_post, ffn_comb, x, xq, xs, iq, is_, route, queue, pre2 = (
            o.workspace
        )
        picks = rows * _dims.PICKS
        fn, scale, base = weights.hc
        seam_ops = (attn_part.view(torch.int32), residual, post, comb, fn, res_mid)
        if weights.dense is not None:
            H = weights.dims.hidden
            inter = weights.dense[2].shape[1]
            codes, scales, act = _dense_workspace(route, rows, H, inter)
            entry_q = (codes, scales)
            router_ops = (x,) * 2
            expert_ops = (x,) * 12
            dense_ops = (*weights.dense, act)
        else:
            entry_q = (xq, xs)
            router_ops = weights.router
            expert_ops = (
                *weights.routed,
                *weights.shared,
                iq[:picks],
                is_[:picks],
                route[:picks],
                queue,
            )
            dense_ops = (x,) * 5
        entry_ops = (
            res_mid,
            scale,
            base,
            weights.norm,
            pre,
            ffn_post,
            ffn_comb,
            x,
            *entry_q,
        )
        tail = (
            weights.tail
            if weights.tail is not None
            else (fn, scale, base, weights.norm)
        )
        join_ops = (o.residual, tail[0])
        tail_ops = (
            o.residual,
            tail[1],
            tail[2],
            tail[3],
            pre2,
            o.post,
            o.comb,
            o.x,
            o.codes,
            o.scales,
        )
        return (
            seam_ops,
            entry_ops,
            router_ops,
            expert_ops,
            dense_ops,
            join_ops,
            tail_ops,
        )

    @register_kernel(
        "monokernel",
        "glm53_flash_ffn_decode",
        name="gluon_glm53_flash_ffn_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_glm53_flash_ffn_gfx950(
        weights: _Weights,
        attn_part: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        outputs: Glm53FlashFfnOutputs,
        tail: bool,
        scratch: torch.Tensor,
        step: torch.Tensor,
        layer_index: int,
        parity: int,
        bases: torch.Tensor,
        rank: int,
        dsa: Glm53FlashDsaCaches | None,
    ) -> None:
        rows = attn_part.shape[0]
        H = weights.dims.hidden
        _require(
            attn_part.dtype == torch.bfloat16
            and attn_part.shape == (rows, H)
            and attn_part.is_contiguous()
            and residual.shape == (rows, _dims.HC, H)
            and residual.is_contiguous()
            and post.shape == (rows, _dims.HC)
            and post.dtype == torch.float32
            and post.is_contiguous()
            and comb.shape == (rows, _dims.HC, _dims.HC)
            and comb.dtype == torch.float32
            and comb.is_contiguous(),
            "launch operands",
        )
        plan = _plan(weights, rows, tail)
        dsa_args = (
            _dsa_ops(weights, rows, outputs.dsa, dsa)
            if dsa is not None
            else _dsa.placeholders(attn_part)
        )
        _layer.launch_gluon_glm53_flash_ffn_gfx950(
            plan,
            scratch,
            step,
            layer_index,
            bases,
            parity,
            rank,
            *_ops(weights, rows, attn_part, residual, post, comb, outputs),
            *dsa_args,
            None,
            _eps(weights),
        )

    @register_kernel(
        "monokernel",
        "glm53_flash_ffn_compile",
        name="gluon_glm53_flash_ffn_compile_gfx950",
        solution="gluon",
        capability=_GFX950,
        signatures=_SIGNATURES,
        priority=Priority.SPECIALIZED,
        traits=_TRAITS,
    )
    def gluon_glm53_flash_ffn_compile_gfx950(
        weights: _Weights, rows: int, device: torch.device, rank: int, tail: bool
    ) -> None:
        """Compile the launch for ``rows`` token rows on ``rank`` without
        running it, from placeholder operands of the launch's dtypes and
        shapes (no device memory the launch uses is touched)."""
        H = weights.dims.hidden
        outputs = _allocate(weights, rows, device)
        plan = _plan(weights, rows, tail)
        dsa_args = (
            _dsa_ops(
                weights,
                rows,
                outputs.dsa,
                _dsa_placeholder_caches(weights.dsa[0], rows, device),
            )
            if tail and weights.dsa is not None
            else _dsa.placeholders(outputs.x)
        )
        compile_ahead(
            _layer.gluon_glm53_flash_ffn_gfx950,
            torch.empty(16, dtype=torch.int64, device=device),
            torch.zeros(2, dtype=torch.int32, device=device),
            0,
            torch.zeros(weights.dims.world, dtype=torch.int64, device=device),
            0,
            *_ops(
                weights,
                rows,
                torch.empty(rows, H, dtype=torch.bfloat16, device=device),
                torch.empty(rows, _dims.HC, H, dtype=torch.bfloat16, device=device),
                torch.empty(rows, _dims.HC, dtype=torch.float32, device=device),
                torch.empty(
                    rows, _dims.HC, _dims.HC, dtype=torch.float32, device=device
                ),
                outputs,
            ),
            *dsa_args,
            None,
            plan.key,
            rank,
            *_eps(weights),
            **_layer.launch_options(),
        )
