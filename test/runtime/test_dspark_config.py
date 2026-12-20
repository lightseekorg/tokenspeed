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

"""Semantic coverage for the DSpark drafter's config and wiring contract.

These are the cheap guards that catch a mis-specified launch before eight GPUs
are committed to loading a 1T-parameter target: block geometry, Markov-head
resolution, algorithm dispatch, the draft-worker architecture rewrite, and the
target-side capture the draft is fed from.
"""

from __future__ import annotations

import json
from dataclasses import replace
from test.ci_system.ci_register import register_cuda_ci
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn
from transformers import PretrainedConfig, Qwen3Config

from tokenspeed.runtime.configs.model_config import (
    ModelConfig,
    _apply_block_spec_widths,
)
from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.drafter import get_drafter_impl
from tokenspeed.runtime.execution.drafter.dflash import (
    DFlash,
    _resolve_block_geometry,
)
from tokenspeed.runtime.execution.drafter.dflash2 import DFlash2
from tokenspeed.runtime.execution.drafter.dspark import DSpark
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
from tokenspeed.runtime.layers.attention.backends.paged.mha import MHAAttnBackend
from tokenspeed.runtime.layers.attention.configs.base import (
    SoftmaxAttnConfig,
    block_draft_is_causal,
    resolve_speculative_num_tokens,
)
from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import FULL_ATTENTION
from tokenspeed.runtime.models.base.causal_lm import BaseCausalLM
from tokenspeed.runtime.models.base.transformer_model import (
    BaseTransformerModel,
    notify_target_capture,
)
from tokenspeed.runtime.models.dspark import _get_markov_params
from tokenspeed.runtime.utils.hf_transformers_utils import (
    _convert_speculators_dspark_config,
    get_config,
    normalize_ergo_dspark_mask,
)
from tokenspeed.runtime.utils.server_args import ServerArgs
from tokenspeed.runtime.utils.spec_block_geometry import (
    BLOCK_SPEC_RULES,
    read_checkpoint_block_size,
    resolve_block_sample_from_anchor,
    resolve_block_widths,
    resolve_draft_query_width,
    validate_block_widths,
)

register_cuda_ci(est_time=10, suite="runtime-1gpu")


# --------------------------------------------------------------------------
# Draft query width and cache dtype
# --------------------------------------------------------------------------


def test_dspark_queries_one_row_per_draft_token() -> None:
    assert resolve_draft_query_width(verify_width=8, sample_from_anchor=True) == 7


def test_dflash_keeps_the_anchor_plus_draft_query_layout() -> None:
    assert resolve_draft_query_width(verify_width=8, sample_from_anchor=False) == 8


@pytest.mark.parametrize(
    ("algorithm", "is_draft", "expected"),
    (("DSPARK", True, 7), ("DSPARK", False, 8), ("DFLASH", True, 8)),
)
def test_attention_query_width_matches_algorithm(
    algorithm: str, is_draft: bool, expected: int
) -> None:
    args = SimpleNamespace(
        speculative_num_draft_tokens=8,
        speculative_algorithm=algorithm,
    )
    assert (
        resolve_speculative_num_tokens(
            args, is_draft, sample_from_anchor=algorithm == "DSPARK"
        )
        == expected
    )


@pytest.mark.parametrize(
    ("cache_dtype", "expected"),
    [
        ("fp8", torch.float8_e4m3fn),
        ("bfloat16", torch.bfloat16),
        ("auto", torch.bfloat16),
    ],
)
def test_k3_dspark_draft_cache_follows_target(tmp_path, cache_dtype, expected) -> None:
    path = _write_config(tmp_path, model_type="k3_dspark")
    args = ServerArgs(
        model=path,
        device="cpu",
        dtype="bfloat16",
        kv_cache_dtype=cache_dtype,
        attention_backend="mla",
        drafter_attention_backend="mla",
        speculative_algorithm="DSPARK",
        speculative_draft_model_path=path,
        speculative_num_steps=7,
        speculative_num_draft_tokens=8,
    )
    args.mapping.rank = 0
    model = ModelConfig(
        model_path=path,
        trust_remote_code=False,
        model_override_args="{}",
        dtype=args.dtype,
        context_length=4096,
        is_draft_worker=True,
        server_args=args,
    )
    target = MLAConfig.generate(args, model, is_draft=False)
    draft = MLAConfig.generate(args, model, is_draft=True)
    assert target.kv_cache_dtype == draft.kv_cache_dtype == expected


@pytest.mark.parametrize(
    "algorithm,declared,expected",
    [
        ("DSPARK", None, 7),
        ("DSPARK", True, 7),
        ("DSPARK", False, 8),
        ("DFLASH", None, 8),
        ("DFLASH", False, 8),
    ],
)
def test_checkpoint_sampling_policy_controls_attention_width(
    tmp_path, algorithm: str, declared: bool | None, expected: int
) -> None:
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig

    fields = {} if declared is None else {"sample_from_anchor": declared}
    Qwen3Config(
        architectures=[
            "DSparkDraftModel" if algorithm == "DSPARK" else "DFlashDraftModel"
        ],
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
        vocab_size=128,
        dtype="bfloat16",
        block_size=7 if algorithm == "DSPARK" else 8,
        **fields,
    ).save_pretrained(tmp_path)
    args = ServerArgs(
        model=str(tmp_path),
        speculative_draft_model_path=str(tmp_path),
        speculative_algorithm=algorithm,
        speculative_num_steps=7,
        speculative_num_draft_tokens=8,
        max_num_seqs=2,
        device="cpu",
        attention_backend="triton",
        kv_cache_dtype="bfloat16",
    )
    args.mapping.rank = 0
    model = ModelConfig(
        str(tmp_path),
        trust_remote_code=False,
        model_override_args="{}",
        dtype="bfloat16",
        server_args=args,
        is_draft_worker=True,
    )
    attention = MHAConfig.generate(args, model, is_draft=True)
    assert model.draft_sample_from_anchor == (expected == 7)
    assert attention.speculative_num_draft_tokens == expected
    assert (args.speculative_num_steps, args.speculative_num_draft_tokens) == (7, 8)
    assert resolve_draft_query_width(8, model.draft_sample_from_anchor) == expected

    # Real leaf buffers must cover every query, including null padding rows.
    attention = replace(attention, context_len=64)
    leaf = MHAAttnBackend(
        attention, attention.component(SoftmaxAttnConfig), kernel_page_size=8
    )
    leaf.init_cuda_graph_state(max_bs=3)
    pointers = (leaf.page_table_buf.data_ptr(), leaf.seq_lens_buf.data_ptr())
    pages = torch.arange(1, 25, dtype=torch.int32).view(3, 8)
    pages[2].zero_()
    lengths = torch.tensor([9, 17, 1], dtype=torch.int32)
    leaf.refresh_decode_metadata(
        3, 2, lengths, pages, num_extends=0, for_graph_replay=False
    )
    metadata = leaf.forward_decode_metadata
    assert torch.equal(metadata.page_table, pages.repeat_interleave(expected, 0))
    assert (
        metadata.seq_lens.tolist()
        == [9] * expected + [17] * expected + [expected] * expected
    )

    changed_pages = pages[[1, 0, 2]]
    changed_lengths = torch.tensor([25, 8, 1], dtype=torch.int32)
    leaf.refresh_decode_metadata(
        3, 2, changed_lengths, changed_pages, num_extends=0, for_graph_replay=True
    )
    leaf.fill_block_decode_seq_lens(3, changed_lengths)
    assert torch.equal(
        metadata.page_table, changed_pages.repeat_interleave(expected, 0)
    )
    assert (
        metadata.seq_lens.tolist()
        == [25] * expected + [8] * expected + [expected] * expected
    )
    assert pointers == (leaf.page_table_buf.data_ptr(), leaf.seq_lens_buf.data_ptr())
    leaf.refresh_decode_metadata(
        0,
        0,
        changed_lengths[:0],
        changed_pages[:0],
        num_extends=0,
        for_graph_replay=False,
    )
    assert leaf.forward_decode_metadata.page_table.shape[0] == 0
    assert leaf.forward_decode_metadata.seq_lens.numel() == 0


@pytest.mark.parametrize("value", ["false", "true", 0, 1])
def test_anchor_sampling_policy_rejects_non_boolean_metadata(value) -> None:
    config = Qwen3Config(sample_from_anchor=value)
    with pytest.raises(ValueError, match="sample_from_anchor must be a boolean"):
        resolve_block_sample_from_anchor("DSPARK", config)


# --------------------------------------------------------------------------
# The one rule: checkpoint block size -> launch widths
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("algorithm", "block_size", "expected"),
    (
        ("DSPARK", 5, (5, 6)),
        ("DSPARK", 7, (7, 8)),
        ("DFLASH", 8, (7, 8)),
        ("DFLASH", 16, (15, 16)),
    ),
)
def test_block_widths_follow_the_family_convention(
    algorithm: str, block_size: int, expected: tuple[int, int]
) -> None:
    """DSpark stores the draft count; DFlash stores the verify width."""
    assert resolve_block_widths(algorithm, block_size) == expected


def test_block_widths_reject_a_block_that_drafts_nothing() -> None:
    with pytest.raises(ValueError, match=r"drafts nothing"):
        resolve_block_widths("DFLASH", 1)


@pytest.mark.parametrize(
    ("cfg", "expected"),
    (
        (SimpleNamespace(dspark_block_size=5), 5),
        (SimpleNamespace(block_size=5), 5),
        (SimpleNamespace(dflash_config={"block_size": 5}), 5),
        (SimpleNamespace(dspark_config={"block_size": 5}), 5),
        # A nested block size wins over a top-level one.
        (SimpleNamespace(dflash_config={"block_size": 5}, block_size=9), 5),
        # A checkpoint that declares none.
        (SimpleNamespace(), None),
    ),
)
def test_checkpoint_block_size_is_read_from_every_spelling(cfg, expected) -> None:
    assert read_checkpoint_block_size(cfg) == expected


def test_validate_holds_each_family_to_its_own_convention() -> None:
    """The same block_size means different widths per family, and only one."""
    validate_block_widths("DSPARK", 7, num_steps=7, num_draft_tokens=8)
    validate_block_widths("DFLASH", 8, num_steps=7, num_draft_tokens=8)

    with pytest.raises(ValueError) as excinfo:
        validate_block_widths("DSPARK", 8, num_steps=7, num_draft_tokens=8)
    message = str(excinfo.value)
    # The remedy names both flags, their working values, and the rule.
    assert "block_size=8" in message
    assert "--speculative-num-steps 8" in message
    assert "--speculative-num-draft-tokens 9" in message
    assert BLOCK_SPEC_RULES in message


# --------------------------------------------------------------------------
# The drafter resolves its geometry through that rule
# --------------------------------------------------------------------------


def test_geometry_applies_the_family_convention() -> None:
    """spec_num_tokens is the verify width; drafts are one fewer."""
    assert _resolve_block_geometry(
        SimpleNamespace(), spec_num_tokens=8, spec_algorithm="DFLASH"
    ) == (8, 7)
    assert _resolve_block_geometry(
        SimpleNamespace(block_size=7), spec_num_tokens=8, spec_algorithm="DSPARK"
    ) == (8, 7)
    assert _resolve_block_geometry(SimpleNamespace(block_size=8), 8, "DFLASH") == (8, 7)
    assert _resolve_block_geometry(
        SimpleNamespace(dflash_config={"block_size": 8}), 8, "DFLASH"
    ) == (8, 7)
    # A launch may draft a shorter block than the checkpoint's.
    assert _resolve_block_geometry(
        SimpleNamespace(block_size=7), spec_num_tokens=4, spec_algorithm="DSPARK"
    ) == (4, 3)
    assert _resolve_block_geometry(SimpleNamespace(block_size=8), 4, "DFLASH") == (4, 3)
    # A DFlash launch may also draft a wider block than its checkpoint's; a
    # DSpark one may not.
    assert _resolve_block_geometry(SimpleNamespace(block_size=5), 8, "DFLASH") == (8, 7)

    with pytest.raises(ValueError, match=r"--speculative-num-steps 7"):
        _resolve_block_geometry(
            SimpleNamespace(block_size=7), spec_num_tokens=9, spec_algorithm="DSPARK"
        )


def test_validate_shorter_widths_only_when_allowed() -> None:
    validate_block_widths(
        "DSPARK", 7, num_steps=3, num_draft_tokens=4, allow_shorter=True
    )
    validate_block_widths(
        "DFLASH", 8, num_steps=1, num_draft_tokens=2, allow_shorter=True
    )

    with pytest.raises(ValueError, match=r"--speculative-num-steps 7"):
        validate_block_widths("DSPARK", 7, num_steps=3, num_draft_tokens=4)
    with pytest.raises(ValueError, match=r"at most"):
        validate_block_widths(
            "DSPARK", 7, num_steps=3, num_draft_tokens=5, allow_shorter=True
        )
    with pytest.raises(ValueError, match=r"at most"):
        validate_block_widths(
            "DSPARK", 7, num_steps=8, num_draft_tokens=9, allow_shorter=True
        )


def test_validate_wider_dflash_widths_only_when_allowed() -> None:
    validate_block_widths(
        "DFLASH", 5, num_steps=7, num_draft_tokens=8, allow_shorter=True
    )

    with pytest.raises(ValueError, match=r"--speculative-num-steps 4"):
        validate_block_widths("DFLASH", 5, num_steps=7, num_draft_tokens=8)
    with pytest.raises(ValueError, match=r"one more than the steps"):
        validate_block_widths(
            "DFLASH", 5, num_steps=7, num_draft_tokens=7, allow_shorter=True
        )


def test_geometry_rejects_degenerate_verify_width() -> None:
    """A verify window with no room for a draft is not block decoding."""
    with pytest.raises(ValueError, match=r">= 2"):
        _resolve_block_geometry(
            SimpleNamespace(), spec_num_tokens=1, spec_algorithm="DFLASH"
        )


def test_drafters_declare_their_checkpoint_convention() -> None:
    """DFlash2 launches as DFLASH, so it inherits the DFlash convention."""
    assert DFlash.spec_algorithm == "DFLASH"
    assert DFlash2.spec_algorithm == "DFLASH"
    assert DSpark.spec_algorithm == "DSPARK"


# --------------------------------------------------------------------------
# ModelConfig applies that rule to the launch flags
# --------------------------------------------------------------------------


def _spec_args(algorithm: str, *, steps: int, draft_tokens: int, explicit: bool):
    return SimpleNamespace(
        speculative_algorithm=algorithm,
        speculative_num_steps=steps,
        speculative_num_draft_tokens=draft_tokens,
        _speculative_widths_explicit=explicit,
    )


def test_model_config_sets_defaulted_widths_from_the_checkpoint() -> None:
    args = _spec_args("DSPARK", steps=3, draft_tokens=4, explicit=False)
    cfg = SimpleNamespace(block_size=7)

    assert _apply_block_spec_widths(args, cfg, cfg) == 7
    assert (args.speculative_num_steps, args.speculative_num_draft_tokens) == (7, 8)


def test_model_config_checks_explicit_widths_against_the_checkpoint() -> None:
    """A DFlash block_size of 8 is 7 steps; 8 steps is the DSpark reading."""
    cfg = SimpleNamespace(dflash_config={"block_size": 8})

    args = _spec_args("DFLASH", steps=7, draft_tokens=8, explicit=True)
    assert _apply_block_spec_widths(args, cfg, cfg) == 8
    assert (args.speculative_num_steps, args.speculative_num_draft_tokens) == (7, 8)

    args = _spec_args("DFLASH", steps=3, draft_tokens=4, explicit=False)
    assert _apply_block_spec_widths(args, cfg, cfg) == 8
    assert (args.speculative_num_steps, args.speculative_num_draft_tokens) == (7, 8)

    with pytest.raises(ValueError, match=r"--speculative-num-steps 8"):
        _apply_block_spec_widths(
            _spec_args("DSPARK", steps=9, draft_tokens=10, explicit=True), cfg, cfg
        )


def test_model_config_keeps_explicit_dflash_widths_wider_than_the_checkpoint() -> None:
    """A block-5 DFlash2 checkpoint launched at 7 drafts."""
    cfg = SimpleNamespace(dflash_config={"block_size": 5})
    args = _spec_args("DFLASH", steps=7, draft_tokens=8, explicit=True)

    assert _apply_block_spec_widths(args, cfg, cfg) == 5
    assert (args.speculative_num_steps, args.speculative_num_draft_tokens) == (7, 8)


def test_model_config_keeps_explicit_widths_shorter_than_the_checkpoint() -> None:
    """K3.1 DSpark (block 7) launches at 3 drafts, as vLLM runs it."""
    cfg = SimpleNamespace(block_size=7)
    args = _spec_args("DSPARK", steps=3, draft_tokens=4, explicit=True)

    assert _apply_block_spec_widths(args, cfg, cfg) == 7
    assert (args.speculative_num_steps, args.speculative_num_draft_tokens) == (3, 4)

    with pytest.raises(ValueError, match=r"at most --speculative-num-steps 7"):
        _apply_block_spec_widths(
            _spec_args("DSPARK", steps=8, draft_tokens=9, explicit=True), cfg, cfg
        )


def test_model_config_allows_three_deepseek_v41_drafts_from_block_five() -> None:
    cfg = SimpleNamespace(
        dspark_block_size=5, architectures=["DeepseekV41ForCausalLMDSpark"]
    )
    args = _spec_args("DSPARK", steps=3, draft_tokens=4, explicit=True)
    assert _apply_block_spec_widths(args, cfg, cfg) == 5
    assert (args.speculative_num_steps, args.speculative_num_draft_tokens) == (3, 4)


@pytest.mark.parametrize(
    ("algorithm", "cfg"),
    (
        # Nothing to check against.
        ("DSPARK", SimpleNamespace()),
        # Not a block drafter.
        ("EAGLE3", SimpleNamespace(block_size=8)),
    ),
)
def test_model_config_leaves_widths_alone(algorithm: str, cfg) -> None:
    args = _spec_args(algorithm, steps=7, draft_tokens=8, explicit=True)

    assert _apply_block_spec_widths(args, cfg, cfg) is None
    assert (args.speculative_num_steps, args.speculative_num_draft_tokens) == (7, 8)


# --------------------------------------------------------------------------
# Markov head resolution
# --------------------------------------------------------------------------


def test_markov_params_read_top_level_fields() -> None:
    """Inferact/TorchSpec checkpoints declare markov fields at the top level."""
    cfg = SimpleNamespace(markov_rank=256, markov_head_type="vanilla")
    assert _get_markov_params(cfg) == (256, "vanilla")


def test_markov_params_prefer_nested_dspark_config() -> None:
    cfg = SimpleNamespace(
        markov_rank=256,
        dspark_config={"markov_rank": 128, "markov_head_type": "VANILLA"},
    )
    assert _get_markov_params(cfg) == (128, "vanilla")


def test_markov_params_default_to_disabled() -> None:
    assert _get_markov_params(SimpleNamespace()) == (0, "vanilla")


# --------------------------------------------------------------------------
# Algorithm dispatch
# --------------------------------------------------------------------------


def test_dspark_dispatches_to_dspark_drafter() -> None:
    assert get_drafter_impl("DSPARK", SimpleNamespace()) is DSpark


def test_dflash_dispatch_is_unchanged_by_dspark() -> None:
    assert get_drafter_impl("DFLASH", SimpleNamespace()) is DFlash


# --------------------------------------------------------------------------
# Draft-worker architecture rewrite
# --------------------------------------------------------------------------


def _write_config(tmp_path, **fields) -> str:
    payload = {
        "model_type": "qwen3",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 128,
        **fields,
    }
    (tmp_path / "config.json").write_text(json.dumps(payload))
    return str(tmp_path)


def test_qwen3_dspark_arch_is_rewritten_to_the_entry_class(tmp_path) -> None:
    path = _write_config(tmp_path, architectures=["Qwen3DSparkModel"])
    config = get_config(path, trust_remote_code=False, is_draft_worker=True)
    assert config.architectures[0] == "DSparkDraftModel"


def _ergo_target():
    from tokenspeed.runtime.configs.ergo_config import ErgoConfig

    return ErgoConfig(
        num_hidden_layers=64,
        global_attention_every_n_layers=4,
        local_attention_window=512,
        rope_theta=1e6,
    )


def _native_dspark_export(**changes):
    return {
        "architectures": ["DSparkDraftModel"],
        "auto_map": {"AutoModel": "dspark.DSparkDraftModel"},
        "num_target_layers": 64,
        "dflash_config": {"projector_type": "dspark", "attention_mode": "gqa"},
        "layer_types": ["sliding_attention", "sliding_attention"],
        "sliding_window": 32768,
        "use_sliding_window": True,
        **changes,
    }


@pytest.mark.parametrize(
    ("top_level", "nested", "expected"),
    [
        (None, None, True),
        (None, False, False),
        (None, True, True),
        (False, True, False),
        (True, False, True),
    ],
)
def test_published_dspark_export_declares_block_mask(
    tmp_path, top_level, nested, expected
):
    fields = _native_dspark_export()
    if top_level is not None:
        fields["is_causal"] = top_level
    if nested is not None:
        fields["dflash_config"]["causal"] = nested
    path = _write_config(tmp_path, **fields)
    config = get_config(
        path,
        trust_remote_code=False,
        is_draft_worker=True,
    )
    normalize_ergo_dspark_mask(_ergo_target(), config)
    assert block_draft_is_causal(config) is expected
    if top_level is None and nested is None:
        assert config.dflash_config["causal"] is True


@pytest.mark.parametrize(
    "changes",
    [
        {"auto_map": None},
        {"auto_map": {"AutoModel": "custom.OtherDraft"}},
        {"layer_types": ["full_attention", "sliding_attention"]},
        {"layer_types": None},
        {"num_target_layers": 63},
        {"dflash_config": {"projector_type": "dspark"}},
    ],
)
def test_unrecognized_dspark_export_requires_mask(tmp_path, changes):
    path = _write_config(tmp_path, **_native_dspark_export(**changes))
    config = get_config(path, trust_remote_code=False, is_draft_worker=True)
    normalize_ergo_dspark_mask(_ergo_target(), config)
    with pytest.raises(ValueError, match="is_causal or dflash_config.causal"):
        block_draft_is_causal(config)
    config = get_config(
        path,
        trust_remote_code=False,
        is_draft_worker=True,
        model_override_args={"is_causal": False},
    )
    assert block_draft_is_causal(config) is False


@pytest.mark.parametrize("arch", ["Qwen3DSparkModel", "DSparkDraftModel"])
def test_legacy_dspark_keeps_bidirectional_block_mask(tmp_path, arch):
    path = _write_config(
        tmp_path,
        architectures=[arch],
        layer_types=["full_attention", "sliding_attention"],
        use_sliding_window=True,
        sliding_window=1024,
        dflash_config=(
            {"projector_type": "dspark", "use_swa": True}
            if arch == "Qwen3DSparkModel"
            else {}
        ),
    )
    config = get_config(path, trust_remote_code=False, is_draft_worker=True)
    assert block_draft_is_causal(config) is False


def test_dspark_export_leaves_mask_unresolved_without_matching_target(tmp_path):
    path = _write_config(tmp_path, **_native_dspark_export())
    config = get_config(path, trust_remote_code=False, is_draft_worker=True)
    # An AutoModel filename is local to a repository. Standalone metadata
    # remains readable, but another target cannot select this export's mask.
    with pytest.raises(ValueError, match="is_causal or dflash_config.causal"):
        block_draft_is_causal(config)
    normalize_ergo_dspark_mask(Qwen3Config(num_hidden_layers=64), config)
    with pytest.raises(ValueError, match="is_causal or dflash_config.causal"):
        block_draft_is_causal(config)


def test_ergo_pair_uses_causal_draft_attention(tmp_path):
    from tokenspeed.runtime.engine.rank_setup import load_model_config
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig

    target_dir, draft_dir = tmp_path / "target", tmp_path / "draft"
    target_dir.mkdir()
    draft_dir.mkdir()
    _write_config(
        target_dir,
        model_type="ergo",
        architectures=["ErgoForCausalLM"],
        num_hidden_layers=64,
        global_attention_every_n_layers=4,
        local_attention_window=512,
        max_position_embeddings=2048,
        rope_theta=1e6,
    )
    _write_config(draft_dir, **_native_dspark_export(), block_size=8)
    args = ServerArgs(
        model=str(target_dir),
        speculative_algorithm="DSPARK",
        speculative_draft_model_path=str(draft_dir),
        attention_backend="triton",
        kv_cache_dtype="bfloat16",
        device="cpu",
    )
    args.mapping.rank = 0
    target = load_model_config(args, str(target_dir), draft_of=None)
    draft = load_model_config(args, str(draft_dir), draft_of=target)
    attention = MHAConfig.generate(args, draft, is_draft=True)
    assert attention.draft_block_causal
    assert attention.speculative_num_draft_tokens == 8


def test_dspark_explicit_mask_must_be_boolean(tmp_path):
    path = _write_config(tmp_path, **_native_dspark_export(is_causal="false"))
    config = get_config(path, trust_remote_code=False, is_draft_worker=True)
    with pytest.raises(ValueError, match="boolean block mask"):
        block_draft_is_causal(config)


def test_dspark_archs_are_never_suffixed_with_nextn(tmp_path) -> None:
    """The NextN rewrite must not fire for a DSpark draft checkpoint."""
    for arch in ("DSparkDraftModel", "K3DSparkModel"):
        path = _write_config(tmp_path, architectures=[arch])
        config = get_config(path, trust_remote_code=False, is_draft_worker=True)
        assert config.architectures[0] == arch


def test_k3_dspark_config_defaults_to_the_entry_architecture(tmp_path) -> None:
    path = _write_config(tmp_path, model_type="k3_dspark")

    config = get_config(path, trust_remote_code=False, is_draft_worker=True)

    assert config.architectures == ["K3DSparkModel"]


def test_non_spec_archs_still_get_the_nextn_rewrite(tmp_path) -> None:
    path = _write_config(tmp_path, architectures=["Qwen3ForCausalLM"])
    config = get_config(path, trust_remote_code=False, is_draft_worker=True)
    assert config.architectures[0] == "Qwen3ForCausalLMNextN"


# --------------------------------------------------------------------------
# Speculators-format checkpoints
# --------------------------------------------------------------------------


def _speculators_config(**overrides) -> dict:
    """A trimmed Inferact/Kimi-K3.1-Pro-DSpark config.json."""
    config = {
        "architectures": ["DSparkDraftModel"],
        "speculators_model_type": "dspark",
        "aux_hidden_state_layer_ids": [76, 80, 84, 88, 92],
        "block_size": 7,
        "mask_token_id": 163839,
        "markov_rank": 512,
        "markov_head_type": "vanilla",
        "sample_from_anchor": True,
        "sliding_window_non_causal": False,
        "target_hidden_size": None,
        "transformer_layer_config": {
            "model_type": "qwen3",
            "hidden_size": 7168,
            "intermediate_size": 14336,
            "num_hidden_layers": 5,
            "num_attention_heads": 96,
            "num_key_value_heads": 16,
            "head_dim": 64,
            "layer_types": ["sliding_attention"] * 5,
            "sliding_window": 2048,
            "use_sliding_window": True,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "vocab_size": 163840,
        },
    }
    config.update(overrides)
    return config


def test_speculators_dspark_config_maps_onto_dflash(tmp_path) -> None:
    (tmp_path / "config.json").write_text(json.dumps(_speculators_config()))
    config = get_config(str(tmp_path), trust_remote_code=False)
    assert config.architectures == ["DSparkDraftModel"]
    assert config.num_attention_heads == 96 and config.num_key_value_heads == 16
    assert config.sliding_window == 2048
    assert config.block_size == 7 and config.markov_rank == 512
    # Hidden-states indices name the tapped layer plus one.
    assert config.dflash_config == {
        "mask_token_id": 163839,
        "target_layer_ids": [75, 79, 83, 87, 91],
        "causal": True,
    }
    assert block_draft_is_causal(config)


@pytest.mark.parametrize(
    "overrides",
    [
        {"sample_from_anchor": False},
        {
            "transformer_layer_config": {
                **_speculators_config()["transformer_layer_config"],
                "layer_types": ["sliding_attention", "full_attention"] * 2
                + ["full_attention"],
            }
        },
    ],
)
def test_speculators_dspark_config_rejects_what_the_drafter_cannot_serve(
    overrides,
) -> None:
    with pytest.raises(ValueError):
        _convert_speculators_dspark_config(_speculators_config(**overrides))


# --------------------------------------------------------------------------
# Sliding-window geometry of a windowed DSpark draft
# --------------------------------------------------------------------------


def _write_swa_draft_config(tmp_path, **overrides) -> str:
    """A DSpark draft whose layers are all sliding, as MiniMax-M3's ships."""
    return _write_config(
        tmp_path,
        architectures=["Qwen3DSparkModel"],
        layer_types=["sliding_attention", "sliding_attention"],
        dflash_config={
            "mask_token_id": 127,
            "target_layer_ids": [1, 12],
            "use_swa": True,
            "swa_window_size": 1024,
            "markov_rank": 16,
        },
        **overrides,
    )


@pytest.mark.parametrize("declare_top_level", (True, False))
def test_dspark_draft_keeps_the_window_transformers_would_null(
    tmp_path, declare_top_level: bool
) -> None:
    """``Qwen3Config`` drops ``sliding_window`` unless ``use_sliding_window``.

    DSpark checkpoints never write that flag, so without the restore every
    consumer -- draft layer construction, the draft attention config, the cache
    recipe -- sees None on a sliding draft. The window is read from the raw
    config when present, else from ``dflash_config.swa_window_size``.
    """
    extra = {"sliding_window": 1024} if declare_top_level else {}
    path = _write_swa_draft_config(tmp_path, **extra)

    config = get_config(path, trust_remote_code=False, is_draft_worker=True)

    assert config.sliding_window == 1024


# --------------------------------------------------------------------------
# Draft dtype
# --------------------------------------------------------------------------


def _draft_dtype(server_dtype: str, target_dtype: torch.dtype) -> object:
    from tokenspeed.runtime.engine import rank_setup

    server_args = SimpleNamespace(
        dtype=server_dtype,
        quantization=None,
        speculative_algorithm=None,
        speculative_draft_model_quantization=None,
        trust_remote_code=True,
        revision=None,
        draft_model_path_use_base=False,
        speculative_draft_model_revision=None,
        max_model_len=262144,
        hf_overrides="{}",
        decode_monokernel=False,
        speculative_draft_moe_quantization="none",
    )
    target = SimpleNamespace(
        dtype=target_dtype, hf_config=SimpleNamespace(architectures=[])
    )

    with mock.patch.object(rank_setup, "ModelConfig") as model_config:
        rank_setup.load_model_config(server_args, "draft", draft_of=target)

    return model_config.call_args.kwargs["dtype"]


def test_draft_inherits_the_targets_dtype_instead_of_its_own() -> None:
    """A DSpark draft stored as fp32 master weights must not land on fp16.

    It is fed the target's hidden states and borrows its LM head, so "auto"
    has to resolve against the target; the standalone fp32 -> fp16 rule would
    leave the first GEMM mixing bf16 and fp16 with no kernel.
    """
    assert _draft_dtype("auto", torch.bfloat16) is torch.bfloat16


def test_an_explicit_dtype_still_wins_for_the_draft() -> None:
    assert _draft_dtype("bfloat16", torch.bfloat16) == "bfloat16"


# --------------------------------------------------------------------------
# Draft cache grouping
# --------------------------------------------------------------------------


def _draft_attn_config(algorithm: str, layer_types: tuple[str, ...]):
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig

    # attn_tp_size=4 resolves world_size=4 and mapping.attn.tp_size=4.
    server_args = ServerArgs(
        model="x",
        speculative_algorithm=algorithm,
        speculative_num_steps=7,
        speculative_num_draft_tokens=8,
        kv_cache_dtype="fp8_e4m3",
        kv_cache_quant_method="none",
        device="cuda",
        attention_backend="trtllm",
        drafter_attention_backend="trtllm",
        max_num_seqs=16,
        data_parallel_size=None,
        skip_softmax_threshold=0.0,
        disaggregation_mode="null",
        attn_tp_size=4,
    )
    server_args.mapping.rank = 0
    model_config = SimpleNamespace(
        draft_sample_from_anchor=algorithm == "DSPARK",
        hf_config=SimpleNamespace(layer_types=layer_types, sliding_window=1024),
        num_attention_layers=len(layer_types),
        context_len=4096,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        dtype=torch.bfloat16,
    )
    return MHAConfig.generate(server_args, model_config, is_draft=True)


def test_block_draft_shares_the_targets_retention() -> None:
    """A DSpark draft's window is a mask, not a cache-retention policy.

    Its KV rows are written at the target's cache locations, so they live and
    die with the target's pages; a sliding cache group of its own would both
    evict rows the target still owns and collide with the target's planes.
    The storage labels say so explicitly: every draft layer is full-history.
    """
    spec = _draft_attn_config("DSPARK", ("sliding_attention",) * 6).component(
        SoftmaxAttnConfig
    )

    assert spec.cache_layer_types == (FULL_ATTENTION,) * 6
    assert spec.sliding_window_tokens is None


def test_a_non_block_draft_keeps_its_own_labels() -> None:
    spec = _draft_attn_config("EAGLE3", ("sliding_attention",) * 6).component(
        SoftmaxAttnConfig
    )

    assert spec.cache_layer_types == ("sliding_attention",) * 6
    assert spec.sliding_window_tokens == 1024


# --------------------------------------------------------------------------
# Target-side capture on the base stack
# --------------------------------------------------------------------------


class _CaptureModel:
    """Stand-in for the transformer stack: the capture state, no modules."""

    def __init__(self, num_layers: int) -> None:
        self.layers = [object()] * num_layers
        self.layers_to_capture = []
        self._dflash_capture_idx_map = {}

    def notify(self, sink, layer_idx, aux_hidden_states):
        notify_target_capture(
            sink, self._dflash_capture_idx_map, layer_idx, aux_hidden_states
        )


class _RecordingSink:
    """A TargetCaptureSink that keeps what the target handed it."""

    def __init__(self) -> None:
        self.seen: list[tuple[int, torch.Tensor]] = []

    def on_target_capture(self, capture_idx: int, hidden: torch.Tensor) -> None:
        self.seen.append((capture_idx, hidden.clone()))


class _CaptureCausalLM:
    """Stand-in exposing only the setter under test."""

    def __init__(self, num_layers: int) -> None:
        self.model = _CaptureModel(num_layers)
        self.capture_aux_hidden_states = False

    supports_aux_capture = True
    require_aux_capture = BaseCausalLM.require_aux_capture
    set_dflash_layers_to_capture = BaseCausalLM.set_dflash_layers_to_capture
    _capture_indices = BaseCausalLM._capture_indices


def test_taps_shift_by_one_and_sort_for_positional_concat() -> None:
    """MiniMax-M3's DSpark taps, shuffled: they name completed-layer outputs,
    and the draft concatenates the captures in ascending layer order."""
    causal_lm = _CaptureCausalLM(num_layers=60)

    causal_lm.set_dflash_layers_to_capture([57, 1, 35, 12, 46, 23])

    assert causal_lm.model.layers_to_capture == [2, 13, 24, 36, 47, 58]
    assert causal_lm.model._dflash_capture_idx_map == {
        2: 0,
        13: 1,
        24: 2,
        36: 3,
        47: 4,
        58: 5,
    }
    assert causal_lm.capture_aux_hidden_states is True


class _TapLayer(nn.Module):
    """Taps the residual stream entering it, then adds ``layer_id + 1``; its
    CommManager runs the stack's final norm, as every stack layer's does."""

    def __init__(self, config, layer_id, mapping, quant_config, prefix) -> None:
        super().__init__()
        self.increment = float(layer_id + 1)
        self.comm_manager = CommManager(
            mapping=mapping,
            layer_id=layer_id,
            is_moe=False,
            prev_is_moe=False,
            dense_batch_invariant=False,
            query_sharded=False,
        )

    def forward(self, positions, hidden_states, ctx, residual, aux_hidden_states):
        stream = hidden_states if residual is None else hidden_states + residual
        if aux_hidden_states is not None:
            aux_hidden_states.append(stream.clone())
        return torch.full_like(stream, self.increment), stream


class _TapStack(BaseTransformerModel):
    layer_cls = _TapLayer


class _TapCausalLM:
    """Stand-in causal LM around a real transformer stack."""

    def __init__(self, model: BaseTransformerModel) -> None:
        self.model = model
        self.capture_aux_hidden_states = False

    supports_aux_capture = True
    require_aux_capture = BaseCausalLM.require_aux_capture
    set_dflash_layers_to_capture = BaseCausalLM.set_dflash_layers_to_capture
    _capture_indices = BaseCausalLM._capture_indices


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_the_last_layer_tap_is_the_final_norm_residual() -> None:
    """The last layer's output enters no layer, so the stack captures it after
    the final norm, as capture ``num_layers + 1``, and hands it to the sink
    last."""
    config = PretrainedConfig(
        vocab_size=8, hidden_size=128, num_hidden_layers=3, rms_norm_eps=1e-6
    )
    model = _TapStack(config, Mapping(rank=0, world_size=1))
    model.to(device="cuda", dtype=torch.bfloat16)
    _TapCausalLM(model).set_dflash_layers_to_capture([2, 0])
    sink = _RecordingSink()
    ctx = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=2,
        num_extends=0,
        input_num_tokens=2,
        forward_mode=ForwardMode.DECODE,
        output_layout=ForwardOutputLayout(0, 0, 2, 1),
        target_capture_sink=sink,
    )
    embeds = torch.ones(2, 128, device="cuda", dtype=torch.bfloat16)

    _, aux_hidden_states = model(
        torch.zeros(2, dtype=torch.long, device="cuda"),
        torch.zeros(2, dtype=torch.long, device="cuda"),
        ctx,
        input_embeds=embeds,
    )

    assert model.layers_to_capture == [1, 4]
    # Layer 1's input stream is 1 + 1; the final norm's residual adds the last
    # layer's output to its input stream: (2 + 2) + 3.
    expected = [torch.full_like(embeds, 2.0), torch.full_like(embeds, 7.0)]
    assert [idx for idx, _ in sink.seen] == [0, 1]
    for (_, seen), tap, want in zip(sink.seen, aux_hidden_states, expected):
        torch.testing.assert_close(seen, want, atol=0, rtol=0)
        torch.testing.assert_close(tap, want, atol=0, rtol=0)


def test_each_capture_reaches_the_forward_sink_in_concat_order() -> None:
    causal_lm = _CaptureCausalLM(num_layers=8)
    causal_lm.set_dflash_layers_to_capture([1, 5])
    model = causal_lm.model
    sink = _RecordingSink()

    aux_hidden_states: list[torch.Tensor] = []
    aux_hidden_states.append(torch.ones(2, 3))
    model.notify(sink, 2, aux_hidden_states)
    aux_hidden_states.append(torch.full((2, 3), 2.0))
    model.notify(sink, 6, aux_hidden_states)

    assert [idx for idx, _ in sink.seen] == [0, 1]
    assert torch.equal(sink.seen[0][1], torch.ones(2, 3))
    assert torch.equal(sink.seen[1][1], torch.full((2, 3), 2.0))


def test_an_idle_forward_hands_the_sink_nothing() -> None:
    """Idle skips the attention block, so no tap was appended."""
    causal_lm = _CaptureCausalLM(num_layers=8)
    causal_lm.set_dflash_layers_to_capture([1])
    sink = _RecordingSink()

    causal_lm.model.notify(sink, 2, [])

    assert sink.seen == []


# --------------------------------------------------------------------------
# CLI contract
# --------------------------------------------------------------------------


def test_cli_accepts_dspark_algorithm() -> None:
    import argparse

    from tokenspeed.runtime.utils.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args = parser.parse_args(
        ["--speculative-algorithm", "DSPARK", "--speculative-num-draft-tokens", "8"]
    )
    assert args.speculative_algorithm == "DSPARK"
    assert args.speculative_num_draft_tokens == 8
