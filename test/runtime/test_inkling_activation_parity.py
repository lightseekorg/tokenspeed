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

"""Inkling per-layer ACTIVATION parity: real kernel stack vs torch reference.

Runs the Inkling model in-process through the real backends (FA4 score_mod
attention over the paged KV cache, ops/conv sconv kernels, Triton
silu_and_mul) with hand-built forward metadata, and compares the hidden
states after EVERY decoder layer — prefill and rolling decode steps —
against the independent pure-torch reference on identical dummy weights.

Unlike the end-to-end logprob parity test, this localizes any numerical
divergence to the exact layer and phase where it first appears, and leaves
no room for compensating errors.

Runs on the released config (layer-truncated, experts shrunk; see
``inkling_fixtures``) with dummy weights. Requires Blackwell (FA4).
"""

import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from test.runtime.test_inkling_reference_parity import (
    _build_replica,
    _has_blackwell,
    _ref_sconv,
    _rel_attention,
    _rms_norm,
)

from ci_system.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=90,
    suite="runtime-1gpu",
    disabled_on_runners=["amd-*", "h100-*"],
)

PROMPT_IDS = [11, 25, 3, 999, 42, 7, 128, 55, 1023, 64, 2, 300, 17, 500]
DECODE_TOKENS = [123, 45, 678]
PAGE_SIZE = 64
REQ_SLOT = 1  # 1-based request pool slot (row 0 reserved).
# bf16 kernels vs fp32-accum reference; tiny dummy weights keep activations
# O(1e-3) so absolute tolerance is tight.
TOL = 5e-3


def _reference_layer_states(model, text, input_ids):
    """Yield hidden states after each decoder layer (plus embed and final)."""
    m = model.model
    dev = "cuda"
    ids = torch.tensor(input_ids, device=dev)
    h = m.embed_tokens.weight[ids]
    if m.embed_norm is not None:
        h = _rms_norm(h, m.embed_norm.weight, text.rms_norm_eps)
    h = h.to(torch.bfloat16)
    yield "embed", h

    head_dim = text.head_dim
    num_heads = text.num_attention_heads
    T = len(input_ids)

    for li, layer in enumerate(m.layers):
        attn = layer.attn
        # Per-layer native KV width (hetero serving).
        num_kv = attn.kv_size // head_dim
        x = _rms_norm(h, layer.attn_norm.weight, text.rms_norm_eps).to(h.dtype)
        qkvr = x @ attn.qkvr.weight.t()
        q, k, v, r = qkvr.split(
            [attn.q_size, attn.kv_size, attn.kv_size, attn.r_size], dim=-1
        )
        k = _ref_sconv(k, attn.k_sconv.weight).to(h.dtype)
        v = _ref_sconv(v, attn.v_sconv.weight).to(h.dtype)
        q = _rms_norm(
            q.reshape(-1, head_dim), attn.q_norm.weight, text.rms_norm_eps
        ).view(T, num_heads, head_dim)
        k = _rms_norm(
            k.reshape(-1, head_dim), attn.k_norm.weight, text.rms_norm_eps
        ).view(T, num_kv, head_dim)
        v = v.view(T, num_kv, head_dim)
        rel = torch.einsum(
            "thd,de->the",
            r.view(T, num_heads, text.d_rel).float(),
            attn.rel_logits_proj.proj.float(),
        ).to(h.dtype)
        window_left = (text.sliding_window_size - 1) if attn.is_local else -1
        o = _rel_attention(
            q.to(h.dtype),
            k,
            v,
            rel,
            attn.rel_extent,
            window_left,
            1.0 / head_dim,
            num_kv,
        )
        o = o.to(h.dtype).reshape(T, -1) @ attn.wo_ud.weight.t()
        o = _ref_sconv(o, layer.attn_sconv.weight).to(h.dtype)
        h = h + o

        x = _rms_norm(h, layer.mlp_norm.weight, text.rms_norm_eps).to(h.dtype)
        if not layer.is_moe:
            gu = x @ layer.mlp.gate_up_proj.weight.t()
            gate, up = gu.chunk(2, dim=-1)
            y = (torch.nn.functional.silu(gate.float()) * up.float()).to(h.dtype)
            y = y @ layer.mlp.down_proj.weight.t()
        else:
            blk = layer.mlp
            full_w, ids_k, _ = blk.gate(x)
            k = blk.gate.top_k
            weights, gammas = full_w[:, :k].contiguous(), full_w[:, k:].contiguous()
            y = blk.experts(x, weights, ids_k).float()
            sh = blk.shared_experts
            hh = torch.einsum("th,sih->sti", x, sh.w13_weight.to(x.dtype))
            g, u = hh.chunk(2, dim=-1)
            so = torch.einsum(
                "sti,shi->sth",
                torch.nn.functional.silu(g) * u,
                sh.w2_weight.to(x.dtype),
            )
            y = (y + torch.einsum("sth,ts->th", so, gammas.to(x.dtype))).to(h.dtype)
        y = _ref_sconv(y, layer.mlp_sconv.weight).to(h.dtype)
        h = h + y
        yield f"layer{li}", h

    h = _rms_norm(h, m.norm.weight, text.rms_norm_eps).to(h.dtype)
    yield "final_norm", h


class _ConvCheckpointPool:
    """KV pool view adding the paged sconv checkpoint buffers the backend
    now requires (paged conv is mandatory; there is no rolling fallback)."""

    def __init__(self, kv_pool, *, layer_kv_widths, num_pages, rows, hidden, device):
        self._kv_pool = kv_pool
        # Per-layer widths: kvconv fields track each layer's own K/V conv
        # width (hetero full/SWA head counts), exactly like the real recipe.
        self._kvconv = [
            tuple(
                torch.zeros(num_pages, rows, width, dtype=torch.bfloat16, device=device)
                for _ in range(2)
            )
            for width in layer_kv_widths
        ]
        self._hidden = {
            component: torch.zeros(
                len(layer_kv_widths),
                num_pages,
                rows,
                hidden,
                dtype=torch.bfloat16,
                device=device,
            )
            for component in ("attnconv", "mlpconv")
        }

    def kvconv_checkpoint_buffers(self, layer_id):
        return self._kvconv[layer_id]

    def hiddenconv_checkpoint(self, layer_id, component):
        return "hiddenconv_0", self._hidden[component][layer_id]

    def __getattr__(self, name):
        return getattr(self._kv_pool, name)


class _Harness:
    """Real-backend single-request driver for the in-process model."""

    def __init__(self, model, text, device="cuda"):
        from tokenspeed.runtime.configs.inkling_config import inkling_conv_total_dim
        from tokenspeed.runtime.layers.attention.backends.paged.mha import (
            MHAAttnBackend,
        )
        from tokenspeed.runtime.layers.attention.backends.paged.router import (
            CacheGroupRouter,
        )
        from tokenspeed.runtime.layers.attention.backends.specific.inkling import (
            InklingAttnBackend,
            InklingConvStatePool,
        )
        from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
        from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
        from tokenspeed.runtime.layers.attention.kv_cache.mha import (
            MHATokenToKVPool,
        )
        from tokenspeed.runtime.layers.paged_attention import bind_cache_groups

        self.model = model
        self.text = text
        self.device = device
        spec = MHAConfig(
            backend_name="fa4",
            num_attention_heads=text.num_attention_heads,
            num_kv_heads=text.num_key_value_heads,
            head_dim=text.head_dim,
            attn_tp_size=1,
        )
        config = AttnConfig(
            device=device,
            dtype=torch.bfloat16,
            kv_cache_dtype=torch.bfloat16,
            kernel_page_size=PAGE_SIZE,
            context_len=1024,
            max_bs=4,
            max_resident_requests=4,
            kv_cache_quant_method="none",
            components=(spec,),
        )
        # Production composition: the Inkling wrapper sits over a
        # CacheGroupRouter, one MHA leaf per attention cache group (the
        # layers' group_ids are the cache_layer_types labels; sliding layers
        # split into sub-groups). Write locations are router-owned: the layer
        # call carries none, the router derives them from block_tables.
        layer_types = tuple(text.cache_layer_types)
        self.attn_groups = tuple(dict.fromkeys(layer_types))
        leaves = {
            gid: MHAAttnBackend(config, spec, kernel_page_size=PAGE_SIZE)
            for gid in self.attn_groups
        }
        inner = CacheGroupRouter(
            lambda gid, _grain: leaves[gid],
            is_draft=False,
            spec_num_tokens=1,
            device=device,
            consumed_group_ids=None,
        )
        from test.runtime.cache_pool_test_utils import (
            make_mha_memory_plan,
            make_pool,
            specs_for_layers,
        )

        layer_kv_heads = tuple(
            (
                text.swa_num_key_value_heads
                if i in text.local_layer_ids
                else text.ckpt_num_key_value_heads
            )
            for i in range(text.num_hidden_layers)
        )
        # One arena, one view over it: the pool owns no memory or geometry.
        _arena, self.kv_pool = make_pool(
            MHATokenToKVPool,
            make_mha_memory_plan(
                size=1024,
                prefix_granularity=PAGE_SIZE,
                layer_num=text.num_hidden_layers,
                kv_heads=text.num_key_value_heads,
                head_dim=text.head_dim,
                dtype=torch.bfloat16,
                layer_types=layer_types,
                sliding_window_tokens=text.sliding_window_size,
            ),
            cache_group_specs=specs_for_layers(
                layer_types=layer_types,
                group_ids=layer_types,
                prefix_granularity=PAGE_SIZE,
                sliding_window_tokens=text.sliding_window_size,
            ),
            device=device,
            dtype=torch.bfloat16,
            head_num=text.num_key_value_heads,
            head_dim=text.head_dim,
            layer_num=text.num_hidden_layers,
            rank=0,
            # Full and sliding layers serve their own KV head counts, as the recipe plans them.
            layer_kv_head_counts=layer_kv_heads,
            kv_alloc_head_count=text.num_key_value_heads,
        )
        conv_pool = InklingConvStatePool(
            num_layers=text.num_hidden_layers,
            num_slots=6,
            conv_dim=inkling_conv_total_dim(text, 1),
            # Non-spec ring: (W-1) + K(1) = W.
            ring_size=text.sconv_kernel_size,
            dtype=torch.bfloat16,
            device=device,
        )
        conv_columns = {
            "groups": ("kvconv", "hiddenconv_0"),
            "pd_endpoint_snapshots": False,
        }
        self.backend = InklingAttnBackend(inner, conv_pool)
        # The checkpoint buffers below supply the wrapper's two conv groups.
        self.backend.conv_columns = conv_columns
        self.pool_view = _ConvCheckpointPool(
            self.kv_pool,
            layer_kv_widths=[heads * text.head_dim for heads in layer_kv_heads],
            num_pages=4,
            rows=text.sconv_kernel_size - 1,
            hidden=text.hidden_size,
            device=device,
        )
        # Two-slot conv tables: the request starts cold and writes block 1.
        conv_table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
        self.conv_tables = {"kvconv": conv_table, "hiddenconv_0": conv_table}
        # Groups can share planes, so give each group disjoint parent IDs.
        max_pages = 1024 // PAGE_SIZE
        attn_tables = {}
        for index, gid in enumerate(self.attn_groups):
            table = torch.zeros(1, max_pages, dtype=torch.int32, device=device)
            pages = torch.arange(
                index + 1, max_pages + 1, len(self.attn_groups), device=device
            )
            table[0, : len(pages)] = pages
            attn_tables[gid] = table
        self.block_tables = {
            **self.conv_tables,
            **attn_tables,
        }
        # The runner's host mirror of the tables, as the router's extend
        # metadata contract requires (read only under a query shard).
        self.block_tables_cpu = {
            gid: table.cpu() for gid, table in self.block_tables.items()
        }
        self.seq_len = 0
        # Unified decode path: decode metadata is refreshed into persistent
        # buffers allocated here (production allocates them unconditionally
        # at ForwardStepRunner construction, enforce-eager included). The
        # router and its leaves learn the same geometry from the bound pool.
        inner.set_cache_pool(self.kv_pool)
        bind_cache_groups(self.model, self.kv_pool)
        self.backend.init_cuda_graph_state(max_bs=4)

    def _ctx(self, mode):
        return SimpleNamespace(
            attn_backend=self.backend,
            token_to_kv_pool=self.pool_view,
            forward_mode=mode,
            bs=1,
        )

    def _token_locs(self, group_id, start, n):
        pos = torch.arange(start, start + n, device=self.device)
        pages = (
            pos // PAGE_SIZE * len(self.attn_groups)
            + self.attn_groups.index(group_id)
            + 1
        )
        return pages * PAGE_SIZE + pos % PAGE_SIZE

    def _check_write_locations(self, mode, start, n):
        """Check the router's writes against each group's independently owned pages."""
        for layer in self.model.model.layers:
            paged = layer.attn.attn  # InklingAttention -> its PagedAttention
            expected = self._token_locs(paged.group_id, start, n)
            got = self.backend.write_locations(paged, mode).long()
            assert torch.equal(got, expected), (
                f"layer {paged.layer_id} ({paged.group_id!r}) {mode}: "
                f"write locs {got.tolist()} != {expected.tolist()}"
            )

    def prefill(self, input_ids):
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        T = len(input_ids)
        dev = self.device
        req_pool_indices = torch.tensor([REQ_SLOT], dtype=torch.int32, device=dev)
        seq_lens = torch.tensor([T], dtype=torch.int32, device=dev)
        self.backend.init_forward_metadata(
            bs=1,
            num_extends=1,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens=seq_lens,
            extend_seq_lens_cpu=torch.tensor([T]),
            extend_prefix_lens=torch.zeros(1, dtype=torch.int32, device=dev),
            extend_prefix_lens_cpu=torch.zeros(1, dtype=torch.int32),
            extend_replay_lens_cpu=torch.zeros(1, dtype=torch.int32),
            extend_prompt_lens_cpu=torch.tensor([T], dtype=torch.int32),
            extend_with_prefix=False,
            query_shard=None,
            block_tables=self.block_tables,
            block_tables_cpu=self.block_tables_cpu,
        )
        self.seq_len = T
        self._check_write_locations(ForwardMode.EXTEND, 0, T)
        ids = torch.tensor(input_ids, device=dev)
        positions = torch.arange(T, device=dev)
        return self._layer_states(ids, positions, ForwardMode.EXTEND)

    def decode(self, token_id):
        from tokenspeed.runtime.execution.forward_batch_info import ForwardMode

        dev = self.device
        self.seq_len += 1
        req_pool_indices = torch.tensor([REQ_SLOT], dtype=torch.int32, device=dev)
        seq_lens = torch.tensor([self.seq_len], dtype=torch.int32, device=dev)
        self.backend.refresh_decode_metadata(
            1,
            1,
            req_pool_indices,
            seq_lens,
            forward_mode=ForwardMode.DECODE,
            block_tables=self.block_tables,
        )
        self._check_write_locations(ForwardMode.DECODE, self.seq_len - 1, 1)
        ids = torch.tensor([token_id], device=dev)
        positions = torch.tensor([self.seq_len - 1], device=dev)
        return self._layer_states(ids, positions, ForwardMode.DECODE)

    def _layer_states(self, ids, positions, mode):
        """Run embed + layers through the real stack, yielding per-layer h
        (fused add-norm convention: the comparable value is output+residual).
        """
        m = self.model.model
        ctx = self._ctx(mode)
        states = []
        h = m.embed_tokens(ids)
        if m.embed_norm is not None:
            h = m.embed_norm(h)
        states.append(("embed", h.clone()))
        tau = None  # exactly 1.0 below log_scaling_n_floor; off on both sides
        residual = None
        for li, layer in enumerate(m.layers):
            h, residual = layer(h, residual, ctx, log_scaling_tau=tau)
            states.append((f"layer{li}", (h + residual).clone()))
        h, _ = m.norm(h, residual)
        states.append(("final_norm", h.clone()))
        return states


@pytest.mark.skipif(
    not (_has_blackwell()), reason=("Inkling parity needs a Blackwell GPU (FA4)")
)
class TestInklingActivationParity:
    @classmethod
    def setup_class(cls):
        os.environ["INKLING_TORCH_MOE"] = "1"  # experts as plain parameters
        cls.model, cls.text = _build_replica()

    def _compare(self, phase, got_states, ref_states, positions):
        report = []
        for (name_g, got), (name_r, ref) in zip(got_states, ref_states):
            assert (name_g) == (name_r)
            diff = (got.float() - ref.float()[positions]).abs().max().item()
            scale = ref.float().abs().max().item()
            report.append(f"{phase}/{name_g}: max_diff={diff:.2e} (scale {scale:.2e})")
            _pytest_a_1 = diff
            _pytest_b_2 = TOL
            _pytest_msg_3 = f"{phase}/{name_g} diverged:\n" + "\n".join(report)
            assert _pytest_a_1 < _pytest_b_2, _pytest_msg_3
        return report

    @pytest.mark.parametrize("prompt_length", [len(PROMPT_IDS), PAGE_SIZE - 1])
    def test_layerwise_prefill_and_decode(self, prompt_length):
        harness = _Harness(self.model, self.text)
        report = []
        prompt = [PROMPT_IDS[i % len(PROMPT_IDS)] for i in range(prompt_length)]
        with torch.no_grad():
            # ---- prefill: compare every position, every layer ----
            got = harness.prefill(prompt)
            ref = list(_reference_layer_states(self.model, self.text, prompt))
            report += self._compare("prefill", got, ref, slice(None))
            # ---- rolling decode: compare the new position, every layer ----
            seq = list(prompt)
            for step, tok in enumerate(DECODE_TOKENS):
                seq.append(tok)
                got = harness.decode(tok)
                ref = list(_reference_layer_states(self.model, self.text, seq))
                report += self._compare(f"decode{step}", got, ref, slice(-1, None))
        # Print the full per-layer report on success for eyeballing.
        print("\n".join(report))


class TestInklingRebindTest:
    def test_rebinding_the_pool_forgets_recorded_checkpoint_streams(self):
        """Checkpoint streams are pool views and the ring held the old pool's requests."""
        from tokenspeed.runtime.layers.attention.backends.specific.inkling import (
            InklingAttnBackend,
            InklingConvStatePool,
            conv_columns_for_pool,
        )

        def pool(groups, transfer_policy):
            specs = tuple(
                SimpleNamespace(group_id=group_id, transfer_policy=transfer_policy)
                for group_id in groups
            )
            return SimpleNamespace(arena=SimpleNamespace(cache_group_specs=specs))

        backend = InklingAttnBackend.__new__(InklingAttnBackend)
        backend._init_pool_binding()
        backend._checkpoint_streams = {}
        backend.inner = SimpleNamespace(
            set_cache_pool=lambda pool: None,
            validate_cache_pool=lambda pool: None,
            _bind=lambda pool: None,
        )
        backend.conv_pool = InklingConvStatePool(
            num_layers=2,
            num_slots=4,
            conv_dim=4,
            ring_size=2,
            dtype=torch.float32,
            device="cpu",
        )
        both = ("kvconv", "hiddenconv_0")
        backend.conv_columns = conv_columns_for_pool(pool(both, "latest_snapshot"))
        backend.set_cache_pool(pool(both, "latest_snapshot"))
        stream = dict(layer_id=0, channel_offset=0, dim=4, group_id="kvconv")
        backend.register_shortconv_checkpoint_stream(
            **stream, buffers=(torch.zeros(4),)
        )

        backend.conv_prefill_metadata = backend.conv_decode_metadata = object()
        backend._pfg_col_tables = backend._graph_col_tables = {"kvconv": object()}
        backend._graph_seq_lens = object()
        backend._rel_qsl_cache = {8: object()}
        backend._rel_qsl_retired = [object()]
        backend.conv_pool.conv_state[0, 3].fill_(17)
        backend.mark_remote_cache_ready(3)
        backend.set_cache_pool(pool(both, "latest_snapshot"))
        assert not backend.conv_pool.conv_state.any()
        assert not backend.conv_pool.remote_restore_pending.any()
        assert backend.conv_prefill_metadata is None
        assert backend.conv_decode_metadata is None
        assert backend._pfg_col_tables is None
        assert backend._graph_col_tables is None
        assert backend._graph_seq_lens is None
        assert backend._rel_qsl_cache == {} and backend._rel_qsl_retired == []
        rebound = (torch.zeros(4),)
        backend.register_shortconv_checkpoint_stream(**stream, buffers=rebound)
        assert backend._checkpoint_streams[(0, 0, 4, "kvconv")] is rebound
        assert backend.conv_columns["groups"] == both
        assert backend.conv_columns["pd_endpoint_snapshots"] is True

        # The transfer policy is part of the geometry a rebind keeps, as is
        # the set of conv groups.
        with pytest.raises((RuntimeError), match=("geometry changed on rebind")):
            backend.set_cache_pool(pool(both, transfer_policy="none"))
        with pytest.raises((RuntimeError), match=("geometry changed on rebind")):
            backend.set_cache_pool(pool(("kvconv",), "latest_snapshot"))
        with pytest.raises((RuntimeError), match=("geometry changed on rebind")):
            backend.set_cache_pool(pool((), "latest_snapshot"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
