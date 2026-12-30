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

"""GLM-5.3 on gfx950 gives the same bits whatever earlier requests left behind.

Earlier requests decide which pages of the KV pool a request gets and what those
pages still hold. A kernel that reads a slot its request has not written, or
sums the keys in an order that follows the slot numbers, makes the output depend
on that. Three layers of the served attention (an indexer layer, one that shares
its selection, and another indexer layer) run two requests on the served backend
and cache pool: a prompt in two chunks each, then verify steps that follow
different accept lengths. Every output must have the same bits whether the pool
held zeros, keys that score high or 0xFF (NaN in the latents, the index keys and
their scales) before, and whichever pages the requests get.

The MLPs are dense, since a MoE reads nothing from the pool.

The kernel that serves the prompts may still sum in another order on other pages
where a few neighbouring rows repeat just under 1/16 of their keys (its overlap
sketch, see the ops README). The neighbours here share most of their keys.
"""

import json
import os
import sys

import numpy as np
import pytest
import torch
from tokenspeed_kernel.platform import current_platform

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

from tokenspeed.runtime.configs.model_config import ModelConfig  # noqa: E402
from tokenspeed.runtime.execution.context import ForwardContext  # noqa: E402
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode  # noqa: E402
from tokenspeed.runtime.execution.output_layout import (  # noqa: E402
    ForwardOutputLayout,
)
from tokenspeed.runtime.layers.attention.registry import (  # noqa: E402
    create_attn_components,
)
from tokenspeed.runtime.layers.paged_attention import bind_cache_groups  # noqa: E402
from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config  # noqa: E402
from tokenspeed.runtime.model_loader.loader import run_post_load_hooks  # noqa: E402
from tokenspeed.runtime.model_loader.utils import (  # noqa: E402
    set_default_torch_dtype,
)
from tokenspeed.runtime.models.deepseek_v3 import absorb_mla_kv_b_proj  # noqa: E402
from tokenspeed.runtime.models.glm5 import (  # noqa: E402
    GlmMoeDsaModel,
    pad_fused_qkv_a_proj_weight_for_fp8_blockscale,
)
from tokenspeed.runtime.utils.env import global_server_args_dict_update  # noqa: E402
from tokenspeed.runtime.utils.server_args import ServerArgs  # noqa: E402

register_cuda_ci(est_time=60, suite="runtime-1gpu")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_platform().is_cdna4),
    reason="fills the cache formats that the gfx950 kernels read",
)

HIDDEN, INDEX_TOPK, PAGE, PAGES = 6144, 2048, 64, 512
INDEXER_TYPES = ("full", "shared", "full")
# Rows of a request in a verify step: the bonus token and five drafts.
WIDTH = 6
# The bytes of the fills. 0x40 is 2.0 in the latents and the index keys, and a
# scale of 3.0: a key that outranks the random ones of the requests for about
# half of the queries.
FILLS = {"zeros": 0x00, "high keys": 0x40, "NaN": 0xFF}

# The checkpoint's formats, in AMD Quark's export: MXFP4 (W4A4) MLPs and
# block-FP8 attention projections.
_E8M0_FP4 = {
    "dtype": "fp4",
    "qscheme": "per_group",
    "ch_axis": -1,
    "group_size": 32,
    "scale_format": "e8m0",
    "scale_calculation_mode": "even",
}
_FP8 = {"dtype": "fp8_e4m3", "symmetric": True, "round_method": "half_even"}
_BLOCK_FP8 = {
    "input_tensors": {
        **_FP8,
        "qscheme": "per_group",
        "ch_axis": -1,
        "group_size": 128,
        "is_dynamic": True,
        "observer_cls": "PerGroupMinMaxObserver",
    },
    "weight": {
        **_FP8,
        "qscheme": "per_block",
        "block_size": [128, 128],
        "scale_type": "float32",
        "is_dynamic": False,
        "observer_cls": "PerBlock2DMinMaxObserver",
    },
}
_FP8_PROJECTIONS = (
    *("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"),
    *("indexer.wk", "indexer.wq_b"),
)


def _checkpoint_config() -> dict:
    """GLM-5.3's config with three layers, and with the 8 attention heads that
    one of 8 ranks serves."""
    layers = len(INDEXER_TYPES)
    return {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "attention_bias": False,
        "dtype": "bfloat16",
        "eos_token_id": [1],
        "ep_size": 1,
        "first_k_dense_replace": layers,
        "head_dim": 192,
        "hidden_act": "silu",
        "hidden_size": HIDDEN,
        "index_head_dim": 128,
        "index_n_heads": 32,
        "index_share_for_mtp_iteration": True,
        "index_skip_topk_offset": 3,
        "index_topk": INDEX_TOPK,
        "index_topk_freq": 4,
        "index_topk_pattern": None,
        "indexer_rope_interleave": True,
        "indexer_types": [*INDEXER_TYPES, "full"],
        "intermediate_size": 12288,
        "kv_lora_rank": 512,
        "max_position_embeddings": 1 << 20,
        "moe_intermediate_size": 2048,
        "moe_layer_freq": 1,
        "n_group": 1,
        "n_routed_experts": 256,
        "n_shared_experts": 1,
        "norm_topk_prob": True,
        "num_attention_heads": 8,
        "num_experts_per_tok": 8,
        "num_hidden_layers": layers,
        "num_key_value_heads": 8,
        "num_nextn_predict_layers": 1,
        "q_lora_rank": 2048,
        "qk_head_dim": 256,
        "qk_nope_head_dim": 192,
        "qk_rope_head_dim": 64,
        "rms_norm_eps": 1e-5,
        "rope_interleave": True,
        "rope_parameters": {"rope_theta": 8_000_000, "rope_type": "default"},
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "tie_word_embeddings": False,
        "topk_group": 1,
        "topk_method": "noaux_tc",
        "v_head_dim": 256,
        "vocab_size": 1024,
        "quantization_config": {
            "quant_method": "quark",
            "global_quant_config": {
                "input_tensors": {**_E8M0_FP4, "is_dynamic": True},
                "weight": {**_E8M0_FP4, "is_dynamic": False},
            },
            "layer_quant_config": {
                f"model.layers.{layer}.self_attn.{name}": _BLOCK_FP8
                for layer in range(layers)
                for name in _FP8_PROJECTIONS
            },
            "export": {"pack_method": "reorder", "weight_format": "real_quantized"},
        },
    }


def _build_model(model_config, mapping) -> GlmMoeDsaModel:
    """The served model with random weights that keep a unit scale."""
    quant = Mxfp4Config.from_config(_checkpoint_config()["quantization_config"])
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        model = GlmMoeDsaModel(
            model_config.hf_text_config, mapping, quant, prefix="model"
        )
    generator = torch.Generator(device="cuda").manual_seed(1)
    for name, param in model.named_parameters():
        noise = torch.randn(param.shape, device="cuda", generator=generator)
        if param.dtype == torch.float8_e4m3fn:
            data = (64 * noise).clamp(-448, 448).to(param.dtype)
        elif name.endswith("weight_scale_inv"):
            fan_in = param.shape[1] * 128
            data = (1 + noise / 4) / (64 * fan_in**0.5)
        elif param.dtype == torch.uint8:
            # MXFP4 scales 2^-10 to 2^-7, and any two 4-bit codes.
            low, high = (117, 121) if name.endswith("weight_scale") else (0, 256)
            data = torch.randint(
                low, high, param.shape, device="cuda", generator=generator
            )
        elif param.dim() == 1:
            data = noise / 8 if name.endswith("bias") else 1 + noise / 8
        else:
            data = noise / param.shape[1] ** 0.5
        param.data.copy_(data)
    for layer in model.layers:
        pad_fused_qkv_a_proj_weight_for_fp8_blockscale(layer.self_attn)
        absorb_mla_kv_b_proj(layer.self_attn)
        if layer.self_attn.indexer is not None:
            layer.self_attn.indexer.set_wk_weights_proj_loaded()
    run_post_load_hooks(model, torch.device("cuda"))
    return model.eval()


def _order_selections(served: "_Served") -> None:
    """Sort each row's selected keys by position. Above ``INDEX_TOPK`` keys the
    scorers return the same set in an order that changes from run to run, and
    the order of a sum changes its rounding, which no comparison of bits would
    survive."""

    def ascending(rows: torch.Tensor, positions: torch.Tensor) -> None:
        last = torch.iinfo(positions.dtype).max
        order = torch.where(rows < 0, last, positions).argsort(dim=1, stable=True)
        rows.copy_(rows.gather(1, order))

    def ordered(attn):
        prefill, decode = (
            attn._select_prefill_topk_rows,
            attn._compute_decode_topk_indices,
        )

        def ordered_prefill(**kwargs):
            positions, lens = prefill(**kwargs)
            ascending(positions, positions)
            return positions, lens

        def ordered_decode(*args, **kwargs):
            selection = decode(*args, **kwargs)
            slots = selection.topk_indices
            ascending(slots, served.slot_positions[slots.clamp(min=0)])
            return selection

        attn._select_prefill_topk_rows = ordered_prefill
        attn._compute_decode_topk_indices = ordered_decode

    for layer in served.model.layers:
        if layer.self_attn.indexer is not None:
            ordered(layer.self_attn)


def _random_placement(histories: list[int], seed: int):
    """Random pages for each request, but not page 0, the null page: the block
    table, and the position that each slot of the pool holds of its request."""
    generator = torch.Generator().manual_seed(seed)
    free = 1 + torch.randperm(PAGES - 1, generator=generator)
    needs = [-(-history // PAGE) for history in histories]
    pages = torch.zeros(len(needs), max(needs), dtype=torch.int32)
    slot_positions = torch.zeros(PAGES, PAGE, dtype=torch.int64)
    for request, own in enumerate(free[: sum(needs)].split(needs)):
        pages[request, : len(own)] = own
        slot_positions[own] = torch.arange(len(own) * PAGE).view(-1, PAGE)
    return pages, slot_positions.flatten().cuda()


class _Served:
    """The three layers on the served attention backend and cache pool."""

    def __init__(self, path: str, histories: list[int]) -> None:
        args = ServerArgs(
            model=path,
            device="cuda",
            max_model_len=1 << 14,
            max_num_seqs=len(histories),
            chunked_prefill_size=8192,
            kv_cache_dtype="fp8",
            dsa_slot_order="selection",
            enable_prefix_caching=True,
            enforce_eager=True,
            speculative_algorithm="MTP",
            speculative_draft_model_path=path,
            speculative_num_steps=WIDTH - 1,
            speculative_num_draft_tokens=WIDTH,
        )
        args.mapping.rank = 0
        global_server_args_dict_update(args)
        model_config = ModelConfig(path, model_override_args="{}", server_args=args)
        self.model = _build_model(model_config, args.mapping)
        # Every layer has a plane of latents and one of index keys.
        row_bytes = (576 + 132) * len(INDEXER_TYPES)
        build = create_attn_components(
            args,
            model_config,
            gpu_id=0,
            rank=0,
            gpu_memory=0.0,
            decode_input_tokens=WIDTH,
            graph_reserve_bytes=0,
            post_profile_bytes=0,
            probe_batch_rows=None,
            profiled_cache_bytes=PAGES * PAGE * row_bytes,
            reuse_target_backend=None,
            reuse_draft_backend=None,
        )
        self.backend, self.pool = build.attn_backend, build.token_to_kv_pool
        groups = tuple(self.pool.arena.cache_group_specs)
        counts = self.pool.arena.cache_group_page_counts
        self.backend.configure_runtime(
            request_slot_capacity=len(histories) + 1,
            cache_group_specs=groups,
            cache_group_page_counts=counts,
        )
        self.backend.init_cuda_graph_state(
            len(histories),
            cache_group_specs=groups,
            cache_group_page_counts=counts,
            max_tokens_per_req=WIDTH,
            overlap_schedule_depth=0,
            max_extend_tokens=0,
            incremental_slot_count=0,
        )
        bind_cache_groups(self.model, self.pool)
        for layer in self.model.layers:
            layer.self_attn.reserve_decode_topk_workspace(
                len(histories) * WIDTH, torch.device("cuda")
            )
        (self.group,) = self.backend.group_ids
        self.pages, self.slot_positions = _random_placement(histories, seed=0)

    def fill(self, byte: int) -> None:
        """Set every byte of the pool but the null page, which stays zero as
        the warm-up of a server leaves it."""
        arena = self.pool.arena
        arena.buffer.view(torch.uint8).fill_(byte)
        arena.zero_blocks({self.group: np.zeros(1, dtype=np.int32)})

    def _forward(self, rows: torch.Tensor, positions: torch.Tensor, **batch):
        ctx = ForwardContext(
            attn_backend=self.backend,
            token_to_kv_pool=self.pool,
            input_num_tokens=len(rows),
            **batch,
        )
        with torch.inference_mode():
            hidden, _ = self.model(None, positions, ctx, input_embeds=rows)
        return hidden.clone()

    def prompt(self, rows, prefixes: list[int], lengths: list[int]) -> torch.Tensor:
        """One chunk of each request's prompt, ``lengths`` tokens after
        ``prefixes``."""
        requests = len(lengths)
        prefix, length = torch.tensor(prefixes), torch.tensor(lengths)
        tables = self.pages.cuda()
        self.backend.init_forward_metadata(
            bs=requests,
            num_extends=requests,
            req_pool_indices=torch.arange(requests, device="cuda"),
            seq_lens=(prefix + length).int().cuda(),
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens=length.int().cuda(),
            extend_seq_lens_cpu=length,
            extend_prefix_lens=prefix.int().cuda(),
            extend_prefix_lens_cpu=prefix,
            extend_replay_lens_cpu=torch.zeros(requests, dtype=torch.int64),
            extend_prompt_lens_cpu=prefix + length,
            extend_with_prefix=any(prefixes),
            query_shard=None,
            block_tables={self.group: tables},
            block_tables_cpu={self.group: self.pages},
        )
        return self._forward(
            rows,
            torch.cat(
                [torch.arange(p, p + n) for p, n in zip(prefixes, lengths, strict=True)]
            ).cuda(),
            bs=requests,
            num_extends=requests,
            forward_mode=ForwardMode.EXTEND,
            output_layout=ForwardOutputLayout(requests, requests, 0, 1),
        )

    def verify(self, rows, starts: list[int]) -> torch.Tensor:
        """A verify step that writes ``WIDTH`` rows of each request from
        ``starts`` on."""
        requests, first = len(starts), torch.tensor(starts, device="cuda")
        self.backend.refresh_decode_metadata(
            requests,
            requests,
            torch.arange(requests, device="cuda"),
            (first + WIDTH).int(),
            forward_mode=ForwardMode.DECODE,
            block_tables={self.group: self.pages.cuda()},
        )
        return self._forward(
            rows,
            (first[:, None] + torch.arange(WIDTH, device="cuda")).flatten(),
            bs=requests,
            num_extends=0,
            forward_mode=ForwardMode.DECODE,
            output_layout=ForwardOutputLayout(0, 0, requests, WIDTH),
        )


@pytest.mark.parametrize(
    "second_chunks",
    [
        # Every key is selected, in the order of the positions.
        pytest.param((33, 700), id="all-keys"),
        # The selection scores the keys of the long request.
        pytest.param((33, 1500), id="scored-keys"),
    ],
)
def test_outputs_do_not_depend_on_the_pages_or_their_old_contents(
    tmp_path, second_chunks
):
    (tmp_path / "config.json").write_text(json.dumps(_checkpoint_config()))
    first_chunks = (34, 1000)
    prompts = [a + b for a, b in zip(first_chunks, second_chunks, strict=True)]
    # Three verify steps, behind the accept lengths of the steps before them:
    # the second and the third write over rejected rows.
    accepted = [(0, 0), (1, 4), (4, 10)]
    histories = [length + 10 + WIDTH for length in prompts]
    served = _Served(str(tmp_path), histories)
    _order_selections(served)

    generator = torch.Generator(device="cuda").manual_seed(3)

    def random_rows(count: int) -> torch.Tensor:
        return torch.randn(
            (count, HIDDEN), device="cuda", dtype=torch.bfloat16, generator=generator
        )

    chunks = [random_rows(sum(first_chunks)), random_rows(sum(second_chunks))]
    drafts = [random_rows(len(prompts) * WIDTH) for _ in accepted]

    def outputs(byte: int, placement: int) -> list[torch.Tensor]:
        served.pages, served.slot_positions = _random_placement(histories, placement)
        served.fill(byte)
        steps = [
            served.prompt(chunks[0], [0] * len(prompts), list(first_chunks)),
            served.prompt(chunks[1], list(first_chunks), list(second_chunks)),
        ]
        for rows, counts in zip(drafts, accepted, strict=True):
            starts = [p + c for p, c in zip(prompts, counts, strict=True)]
            steps.append(served.verify(rows, starts))
        return steps

    want = outputs(FILLS["zeros"], placement=0)
    assert all(torch.isfinite(rows).all() for rows in want)
    names = ["first chunk", "second chunk", "verify 1", "verify 2", "verify 3"]
    runs = [(fill, 0) for fill in FILLS] + [("NaN", placement) for placement in (1, 2)]
    for fill, placement in runs:
        got = outputs(FILLS[fill], placement)
        for name, rows, wanted in zip(names, got, want, strict=True):
            changed = (rows != wanted).any(dim=1).nonzero().flatten().tolist()
            assert not changed, f"{name} on {fill}, placement {placement}: {changed}"
