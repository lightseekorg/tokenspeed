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

"""Muse Glimmer against a reference written from the checkpoint's definition."""

from __future__ import annotations

import copy
import json
import math
from test.ci_system.ci_register import register_cuda_ci

import pytest
import torch
import torch.nn.functional as F

register_cuda_ci(est_time=60, suite="runtime-1gpu")

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a GPU"
)

PAGE = 64
WINDOW = 13
MAX_LEN = 3 * PAGE
SLIDING, FULL = "sliding_attention", "full_attention"
IMAGE, VIDEO = 126, 127


def checkpoint_config() -> dict:
    """The ``config.json`` of a tiny checkpoint with the released layer pattern."""
    layer_types = [SLIDING, SLIDING, SLIDING, FULL]
    return {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "dtype": "bfloat16",
        "image_token_id": IMAGE,
        "video_token_id": VIDEO,
        "out_hidden_size": 128,
        "projector_hidden_size": 64,
        "projector_hidden_act": "gelu",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": 128,
            # The query heads are narrower than the hidden rows, as released.
            "hidden_size": 384,
            "intermediate_size": 512,
            "num_hidden_layers": len(layer_types),
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "hidden_activation": "silu",
            "max_position_embeddings": MAX_LEN,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.8,
            "final_logit_softcapping": 20.0,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "layer_rope_theta": [10000.0 if t == SLIDING else 0 for t in layer_types],
            "layer_types": layer_types,
            "sliding_window": WINDOW,
            "attention_bias": False,
            "tie_word_embeddings": False,
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 2,
        },
        "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
            "layer_types": ["window_attention", "full_attention"],
            "layer_norm_eps": 1e-5,
            "hidden_act": "gelu",
            "merge_size": 2,
            "patch_size": 2,
            "patch_temporal": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "max_position_embeddings": 16,
            "use_ij_pos_encoding": True,
            "video_compression_ratio": 4,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        },
    }


def checkpoint_weights(raw: dict) -> dict[str, torch.Tensor]:
    """Random BF16 language-model tensors under their checkpoint names.

    Every norm gets its own weights, so loading one in another's place, or
    centering it wrongly, changes the output.
    """
    t = raw["text_config"]
    rng = torch.Generator().manual_seed(0)
    hidden, wide = t["hidden_size"], t["intermediate_size"]
    q_width = t["num_attention_heads"] * t["head_dim"]
    kv_width = t["num_key_value_heads"] * t["head_dim"]

    def rand(*shape: int, scale: float = 1.0, center: float = 0.0) -> torch.Tensor:
        return (center + scale * torch.randn(shape, generator=rng)).bfloat16()

    def projection(rows: int, columns: int) -> torch.Tensor:
        return rand(rows, columns, scale=1 / math.sqrt(columns))

    prefix = "model.language_model."
    weights = {
        f"{prefix}embed_tokens.weight": rand(t["vocab_size"], hidden),
        f"{prefix}norm.weight": rand(hidden, scale=0.3, center=1.0),
        "lm_head.weight": projection(t["vocab_size"], hidden) * 4,
    }
    for i in range(t["num_hidden_layers"]):
        layer = f"{prefix}layers.{i}."
        for norm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            weights[f"{layer}{norm}.weight"] = rand(hidden, scale=0.3)
        for name, rows, columns in (
            ("self_attn.q_proj", q_width, hidden),
            ("self_attn.k_proj", kv_width, hidden),
            ("self_attn.v_proj", kv_width, hidden),
            ("self_attn.gate_proj", q_width, hidden),
            ("self_attn.o_proj", hidden, q_width),
            ("mlp.gate_proj", wide, hidden),
            ("mlp.up_proj", wide, hidden),
            ("mlp.down_proj", hidden, wide),
        ):
            weights[f"{layer}{name}.weight"] = projection(rows, columns)
    return weights


def vision_weights(raw: dict) -> dict[str, torch.Tensor]:
    """Random BF16 encoder tensors under their checkpoint names."""
    v = raw["vision_config"]
    rng = torch.Generator().manual_seed(2)
    hidden, wide = v["hidden_size"], v["intermediate_size"]
    adapter = raw["projector_hidden_size"]
    patch = 3 * v["patch_temporal"] * v["patch_size"] ** 2

    def rand(*shape: int, scale: float) -> torch.Tensor:
        return (scale * torch.randn(shape, generator=rng)).bfloat16()

    def projection(rows: int, columns: int) -> torch.Tensor:
        return rand(rows, columns, scale=1 / math.sqrt(columns))

    tower = "model.vision_tower."
    embedder = f"{tower}patch_embedder."
    weights = {
        f"{embedder}patch_embedding.weight": projection(hidden, patch),
        f"{embedder}position_embedding_table.weight": rand(
            v["max_position_embeddings"], hidden, scale=1.0
        ),
        "model.vision_adapter.fc1.weight": projection(adapter, raw["out_hidden_size"]),
        "model.vision_adapter.fc2.weight": projection(adapter, adapter),
        "model.vision_projection.weight": projection(
            raw["text_config"]["hidden_size"], adapter
        ),
    }
    norms = [f"{tower}ln_pre", f"{tower}ln_post"]
    for i in range(v["num_hidden_layers"]):
        layer = f"{tower}layers.{i}."
        norms += [f"{layer}norm1", f"{layer}norm2"]
        for name, rows, columns in (
            ("attn.q_proj", hidden, hidden),
            ("attn.k_proj", hidden, hidden),
            ("attn.v_proj", hidden, hidden),
            ("attn.proj", hidden, hidden),
            ("mlp.fc1", wide, hidden),
            ("mlp.fc2", hidden, wide),
        ):
            weights[f"{layer}{name}.weight"] = projection(rows, columns)
            weights[f"{layer}{name}.bias"] = rand(rows, scale=0.1)
    for norm in norms:
        weights[f"{norm}.weight"] = 1 + rand(hidden, scale=0.1)
        weights[f"{norm}.bias"] = rand(hidden, scale=0.1)
    return weights


def reference_logits(
    raw: dict,
    weights: dict[str, torch.Tensor],
    ids: torch.Tensor,
    encoder_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP32 logits of every position, computed on CPU without a cache.

    BF16 rounds the rows where the checkpoint's modules hand them over.
    ``encoder_rows`` take the places of the image and video placeholders.
    """
    t = raw["text_config"]
    heads, kv_heads, dim = (
        t["num_attention_heads"],
        t["num_key_value_heads"],
        t["head_dim"],
    )
    tokens = len(ids)

    def rms(x: torch.Tensor, scale: torch.Tensor | float, eps: float) -> torch.Tensor:
        x = x.float()
        return (
            x * (x.square().mean(-1, keepdim=True) + eps).rsqrt() * scale
        ).bfloat16()

    position = torch.arange(tokens)
    age = position[:, None] - position[None, :]
    frequency = t["rope_parameters"]["rope_theta"] ** (-torch.arange(0, dim, 2) / dim)
    angle = (position[:, None] * frequency).repeat(1, 2)[:, None]

    def rotate(x: torch.Tensor) -> torch.Tensor:
        first, second = x.float().chunk(2, dim=-1)
        turned = torch.cat((-second, first), dim=-1)
        return (x.float() * angle.cos() + turned * angle.sin()).bfloat16()

    x = weights["model.language_model.embed_tokens.weight"][ids]
    if encoder_rows is not None:
        x[(ids == IMAGE) | (ids == VIDEO)] = encoder_rows
    x = rms(x, 1, t["rms_norm_eps"])
    for i, layer_type in enumerate(t["layer_types"]):
        layer = f"model.language_model.layers.{i}."

        def project(rows: torch.Tensor, name: str) -> torch.Tensor:
            return F.linear(rows, weights[f"{layer}{name}.weight"])

        def norm(rows: torch.Tensor, name: str, eps: float) -> torch.Tensor:
            return rms(rows, 1 + weights[f"{layer}{name}.weight"].float(), eps)

        rows = norm(x, "input_layernorm", t["rms_norm_eps"])
        q = project(rows, "self_attn.q_proj").view(tokens, heads, dim)
        k = project(rows, "self_attn.k_proj").view(tokens, kv_heads, dim)
        v = project(rows, "self_attn.v_proj").view(tokens, kv_heads, dim)
        q = rms(q, t["qk_scale_factor"], t["rms_norm_eps"])
        k = rms(k, 1, t["rms_norm_eps"])
        visible = age >= 0
        if layer_type == SLIDING:
            q, k = rotate(q), rotate(k)
            visible &= age < t["sliding_window"]
        k, v = (kv.repeat_interleave(heads // kv_heads, dim=1) for kv in (k, v))
        score = torch.einsum("qhd,khd->hqk", q.float(), k.float()) / math.sqrt(dim)
        share = score.masked_fill(~visible, -torch.inf).softmax(-1)
        attended = torch.einsum("hqk,khd->qhd", share, v.float()).flatten(1)
        gate = project(rows, "self_attn.gate_proj").float().sigmoid()
        attended = project((attended.bfloat16() * gate).bfloat16(), "self_attn.o_proj")
        x = x + norm(attended, "post_attention_layernorm", t["post_norm_eps"])

        rows = norm(x, "pre_feedforward_layernorm", t["rms_norm_eps"])
        wide = F.silu(project(rows, "mlp.gate_proj")) * project(rows, "mlp.up_proj")
        x = x + norm(
            project(wide, "mlp.down_proj"),
            "post_feedforward_layernorm",
            t["post_norm_eps"],
        )
    x = rms(x, weights["model.language_model.norm.weight"].float(), t["rms_norm_eps"])
    logits = x.float() @ weights["lm_head.weight"].float().T * t["output_multiplier"]
    cap = t["final_logit_softcapping"]
    return cap * torch.tanh(logits / cap)


def prompt_ids(raw: dict, tokens: int) -> torch.Tensor:
    vocab = raw["text_config"]["vocab_size"]
    return torch.randint(vocab, (tokens,), generator=torch.Generator().manual_seed(1))


def build_model(raw: dict, device: str, mapping=None, multimodal: bool = False):
    from tokenspeed.runtime.configs.muse_glimmer_config import MuseGlimmerConfig
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
    from tokenspeed.runtime.models.muse_glimmer import (
        MuseGlimmerForConditionalGeneration,
    )

    config = MuseGlimmerConfig(**copy.deepcopy(raw))
    with set_default_torch_dtype(torch.bfloat16), torch.device(device):
        return MuseGlimmerForConditionalGeneration(
            config,
            mapping or Mapping(rank=0, world_size=1),
            quant_config=None,
            is_multimodal_active=multimodal,
            mm_attention_backend=None,
        )


class CachedModel:
    """One rank's model with the attention backend and KV pool it serves with.

    ``layout`` holds the parallelism arguments of the launch.
    """

    def __init__(
        self,
        raw: dict,
        weights: dict[str, torch.Tensor],
        directory,
        rank: int = 0,
        multimodal: bool = False,
        **layout,
    ) -> None:
        from test.runtime.models.conftest import model_config, server_args

        from tokenspeed.runtime.layers.attention.registry import create_attn_components
        from tokenspeed.runtime.layers.paged_attention import bind_cache_groups

        (directory / "config.json").write_text(json.dumps(raw))
        # Each of the four cache groups gets its own pages; page 0 is reserved.
        pages = MAX_LEN // PAGE
        self.args = args = server_args(
            directory,
            rank=rank,
            device="cuda",
            max_model_len=MAX_LEN,
            max_total_tokens=(1 + 4 * pages) * PAGE,
            **layout,
        )
        self.model = build_model(raw, "cuda", args.mapping, multimodal)
        self.model.load_weights(weights.items())
        build = create_attn_components(
            args,
            model_config(args),
            gpu_id=rank,
            rank=rank,
            gpu_memory=1 << 30,
            enable_memory_saver=False,
            graph_reserve_bytes=0,
            post_profile_bytes=0,
            probe_batch_rows=None,
            profiled_cache_bytes=16 << 20,
            reuse_target_backend=None,
            reuse_draft_backend=None,
        )
        self.router, self.pool = build.attn_backend, build.token_to_kv_pool
        self.router.init_cuda_graph_state(1, max_extend_tokens=MAX_LEN)
        bind_cache_groups(self.model, self.pool)
        groups = sorted(set(self.pool.history_group_by_layer().values()))
        self.tables = {
            group: torch.arange(
                1 + i * pages, 1 + (i + 1) * pages, dtype=torch.int32, device="cuda"
            )[None]
            for i, group in enumerate(groups)
        }

    def forward(self, ids: torch.Tensor, start: int, stop: int, **kwargs):
        """Last-token logits of ``ids[start:stop]`` after a cached ``ids[:start]``.

        One token on top of a prefix decodes; anything else is a prefill.
        """
        from tokenspeed.runtime.execution.context import ForwardContext
        from tokenspeed.runtime.execution.forward_batch_info import (
            CaptureHiddenMode,
            ForwardMode,
        )
        from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout

        length = stop - start
        decoding = start > 0 and length == 1
        mode = ForwardMode.DECODE if decoding else ForwardMode.EXTEND
        slot = torch.zeros(1, dtype=torch.int32, device="cuda")
        total = torch.tensor([stop], dtype=torch.int32, device="cuda")
        if decoding:
            self.router.refresh_decode_metadata(
                1, 1, slot, total, forward_mode=mode, block_tables=self.tables
            )
        else:
            new = torch.tensor([length], dtype=torch.int32)
            cached = torch.tensor([start], dtype=torch.int32)
            self.router.init_forward_metadata(
                1,
                1,
                slot,
                total,
                mode,
                block_tables=self.tables,
                extend_seq_lens=new.cuda(),
                extend_seq_lens_cpu=new,
                extend_prefix_lens=cached.cuda(),
                extend_prefix_lens_cpu=cached,
                extend_replay_lens_cpu=torch.zeros_like(new),
                extend_prompt_lens_cpu=new + cached,
                extend_with_prefix=start > 0,
                query_shard=None,
                block_tables_cpu={},
            )
        extends = 0 if decoding else 1
        ctx = ForwardContext(
            self.router,
            self.pool,
            bs=1,
            num_extends=extends,
            input_num_tokens=length,
            forward_mode=mode,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            output_layout=ForwardOutputLayout(extends, extends, 1 - extends, 1),
        )
        if not decoding:
            ctx.gather_ids = torch.tensor([length - 1], device="cuda")
        with torch.inference_mode():
            output = self.model(
                ctx,
                ids[start:stop].cuda(),
                torch.arange(start, stop, device="cuda"),
                **kwargs,
            )
        return output.next_token_logits.float().cpu()[0]


@pytest.fixture(scope="module")
def raw() -> dict:
    return checkpoint_config()


@pytest.fixture(scope="module")
def weights(raw) -> dict[str, torch.Tensor]:
    return checkpoint_weights(raw)


@pytest.fixture(scope="module")
def ids(raw) -> torch.Tensor:
    return prompt_ids(raw, 2 * PAGE + 9)


@pytest.fixture(scope="module")
def expected(raw, weights, ids) -> torch.Tensor:
    return reference_logits(raw, weights, ids)


@pytest.fixture(scope="module")
def cached(raw, weights, tmp_path_factory) -> CachedModel:
    return CachedModel(raw, weights, tmp_path_factory.mktemp("glimmer"))


def assert_logits_match(got: list[torch.Tensor], want: torch.Tensor) -> None:
    """Compare rows of logits by their RMS difference.

    BF16 rounding alone moves these logits by an RMS of about 0.09 (the reference
    against itself in FP32). A window off by one, two norms swapped or RoPE pairs
    in another order move them by 0.8 or more, a missing embedding norm by 0.26.
    """
    error = (torch.stack(got) - want).square().mean().sqrt().item()
    assert error < 0.15, error


@requires_gpu
def test_prefill_matches_the_reference(cached, ids, expected):
    lengths = [5, WINDOW, WINDOW + 1, 40, PAGE + 1, 2 * PAGE + 9]
    got = [cached.forward(ids, 0, length) for length in lengths]
    assert_logits_match(got, expected[[length - 1 for length in lengths]])


@requires_gpu
def test_decode_continues_a_prefill(cached, ids, expected):
    # The steps leave the window behind and cross into a new page.
    prompt, stop = PAGE - 3, PAGE + 6
    cached.forward(ids, 0, prompt)
    got = [cached.forward(ids, n, n + 1) for n in range(prompt, stop)]
    assert_logits_match(got, expected[prompt:stop])


@requires_gpu
def test_supplied_embeddings_pass_the_embedding_norm(cached, weights, ids):
    length = WINDOW + 5
    looked_up = weights["model.language_model.embed_tokens.weight"][ids[:length]]
    got = cached.forward(ids, 0, length, input_embeds=looked_up.cuda())
    assert torch.equal(got, cached.forward(ids, 0, length))


def media_item(raw: dict, modality, grid: list[int], runs, seed: int):
    """An image or a clip of random patches whose rows fill ``runs`` of the prompt."""
    from tokenspeed.runtime.multimodal.inputs import Modality, MultimodalDataItem

    v = raw["vision_config"]
    key = "image_grid_thw" if modality is Modality.IMAGE else "video_grid_thw"
    patch = 3 * v["patch_temporal"] * v["patch_size"] ** 2
    pixels = torch.rand(
        (math.prod(grid), patch), generator=torch.Generator().manual_seed(seed)
    )
    return MultimodalDataItem(
        modality=modality,
        feature=(2 * pixels - 1).bfloat16().cuda(),
        model_specific_data={key: torch.tensor([grid])},
        offsets=runs,
    )


@requires_gpu
def test_images_and_clips_take_their_places_in_the_prompt(
    raw, weights, tmp_path_factory
):
    """Encoder rows replace the placeholders and pass the embedding norm once, in
    one prefill and in chunks that cut an image and a clip."""
    from tokenspeed.runtime.multimodal.inputs import (
        Modality,
        MultimodalForwardContext,
        MultimodalInputs,
    )

    cached = CachedModel(
        raw,
        {**weights, **vision_weights(raw)},
        tmp_path_factory.mktemp("glimmer_media"),
        multimodal=True,
    )
    ids = prompt_ids(raw, 2 * PAGE).clamp(max=IMAGE - 1)
    # An image of 3 x 5 rows, and a clip of two frame pairs of 2 x 3 rows each: a
    # row is 2 x 2 patches of an image and 4 x 4 of a clip.
    ids[10:25], ids[70:76], ids[78:84] = IMAGE, VIDEO, VIDEO

    def media():
        return [
            media_item(raw, Modality.IMAGE, [1, 6, 10], [(10, 24)], seed=3),
            media_item(raw, Modality.VIDEO, [2, 8, 12], [(70, 75), (78, 83)], seed=4),
        ]

    with torch.inference_mode():
        rows = torch.cat([cached.model.encode_vision([item]) for item in media()])
    assert rows.shape == (27, raw["text_config"]["hidden_size"])
    expected = reference_logits(raw, weights, ids, rows.cpu())

    for stops in ([128], [17, 73, 80, 128]):
        inputs = MultimodalInputs(mm_items=media())
        got, start = [], 0
        for stop in stops:
            context = MultimodalForwardContext(
                mm_inputs=[inputs],
                extend_prefix_lens=[start],
                extend_seq_lens=[stop - start],
                max_encoder_tokens=MAX_LEN,
            )
            got.append(cached.forward(ids, start, stop, multimodal_context=context))
            start = stop
        assert_logits_match(got, expected[[stop - 1 for stop in stops]])


def test_loading_requires_every_tensor(raw, weights):
    # The encoder's tensors are skipped with --language-model-only.
    model = build_model(raw, "cpu")
    vision = vision_weights(raw)
    model.load_weights({**weights, **vision}.items())

    whole = build_model(raw, "cpu", multimodal=True)
    whole.load_weights({**weights, **vision}.items())
    attention = whole.vision_tower.layers[1].attn
    source = "model.vision_tower.layers.1.attn.{}_proj.weight"
    assert torch.equal(
        attention.qkv_proj.weight, torch.cat([vision[source.format(p)] for p in "qkv"])
    )
    adapter = whole.vision_tower.adapter.fc2.weight
    assert torch.equal(adapter, vision["model.vision_adapter.fc2.weight"])
    with pytest.raises(ValueError, match=r"Missing .*vision_projection"):
        del vision["model.vision_projection.weight"]
        whole.load_weights({**weights, **vision}.items())

    gate = "model.language_model.layers.2.self_attn.gate_proj.weight"
    partial = {name: tensor for name, tensor in weights.items() if name != gate}
    # The gate fills a slice of a parameter that Q, K and V fill as well.
    with pytest.raises(ValueError, match=rf"Missing .*{gate}"):
        model.load_weights(partial.items())
    unknown = "model.language_model.layers.0.self_attn.q_norm.weight"
    with pytest.raises(ValueError, match=rf"Unexpected .*{unknown}"):
        model.load_weights({**weights, unknown: torch.zeros(128)}.items())


@pytest.mark.parametrize("ranks", [2, 4, 8])
def test_tensor_parallel_ranks_load_the_heads_they_serve(raw, ranks):
    """With more ranks than KV heads, the ranks of one head's queries share it."""
    from tokenspeed.runtime.distributed.mapping import Mapping

    raw = copy.deepcopy(raw)
    raw["text_config"].update(num_attention_heads=8, num_key_value_heads=2)
    weights = checkpoint_weights(raw)
    q, k, v, gate = (
        weights[f"model.language_model.layers.0.self_attn.{name}_proj.weight"]
        for name in ("q", "k", "v", "gate")
    )
    for rank in range(ranks):
        mapping = Mapping(rank, ranks, attn_tp_size=ranks, dense_tp_size=ranks)
        model = build_model(raw, "cpu", mapping)
        model.load_weights(weights.items())
        attention = model.model.layers[0].self_attn
        queries = q.chunk(ranks)[rank], gate.chunk(ranks)[rank]
        # Each KV head serves four consecutive query heads.
        shared = (part.chunk(2)[2 * rank // ranks] for part in (k, v))
        want = torch.cat([queries[0], *shared, queries[1]])
        assert torch.equal(attention.qkv_proj.weight, want)


def test_unsupported_launches_are_refused(raw):
    from tokenspeed.runtime.configs.muse_glimmer_config import MuseGlimmerConfig
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
    from tokenspeed.runtime.model_loader.utils import set_default_torch_dtype
    from tokenspeed.runtime.models.muse_glimmer import (
        MuseGlimmerForConditionalGeneration,
    )

    config = MuseGlimmerConfig(**copy.deepcopy(raw))
    one_gpu = Mapping(rank=0, world_size=1)

    def launch(mapping, quant_config=None):
        MuseGlimmerForConditionalGeneration(config, mapping, quant_config, False, None)

    with set_default_torch_dtype(torch.bfloat16):
        with pytest.raises(ValueError, match="not pipeline"):
            launch(Mapping(0, 2, pp_size=2))
        with pytest.raises(ValueError, match="unquantized"):
            launch(one_gpu, Mxfp4Config())
    with set_default_torch_dtype(torch.float16):
        with pytest.raises(ValueError, match="bfloat16"):
            launch(one_gpu)


def test_config_rejects_rope_that_disagrees_with_the_layer_types(raw):
    from tokenspeed.runtime.configs.muse_glimmer_config import MuseGlimmerConfig

    broken = copy.deepcopy(raw)
    broken["text_config"]["layer_rope_theta"][3] = 10000.0
    with pytest.raises(ValueError, match="layer 3 is full_attention"):
        MuseGlimmerConfig(**broken)


def test_the_gateway_learns_that_positions_are_one_dimensional(raw):
    from tokenspeed.runtime.configs.muse_glimmer_config import MuseGlimmerConfig
    from tokenspeed.runtime.multimodal.mrope_facts import mrope_facts

    # Without this fact it refuses every image and video.
    config = MuseGlimmerConfig(**copy.deepcopy(raw))
    assert mrope_facts(config)["mrope_positions"] is False
