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

"""The real cache arena's effective MHA choice reaches the PD wire contract."""

import json
from dataclasses import replace
from test.runtime.cache_pool_test_utils import make_mha_pool_for_groups

import pytest
from tokenspeed_kernel.selection import kernel_override
from transformers import Qwen3Config

from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec
from tokenspeed.runtime.pd.factory import get_kv_args
from tokenspeed.runtime.utils.server_args import ServerArgs


@pytest.mark.parametrize("logical_plan", [False, True])
def test_pd_wire_separates_effective_mha_decode_override(
    tmp_path, monkeypatch, logical_plan
):
    model_path = tmp_path / "model"
    Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
    ).save_pretrained(model_path)
    args = ServerArgs(model=str(model_path), attention_backend="triton")
    model = ModelConfig(
        str(model_path), server_args=args, model_override_args="{}", dtype="float16"
    )
    pool = make_mha_pool_for_groups(
        (
            CacheGroupSpec(
                "history",
                "full_history",
                2,
                1,
                replayable=False,
                transfer_policy="full_suffix",
            ),
        ),
        device="cpu",
    )
    fields = tuple(field.field_id for field in pool.arena.plan.fields)
    key = "TOKENSPEED_KERNEL_OVERRIDE_ATTENTION_MHA_DECODE_WITH_KVCACHE"
    fixed = "fa3_mha_decode_with_kvcache_single_split"
    monkeypatch.delenv(key, raising=False)

    def contracts():
        kv_args = get_kv_args(
            0,
            0,
            "",
            pool,
            model_config=model,
            draft_model_config=None,
            cache_fields_by_stage=(fields,),
            producer_fields_by_step=(fields,),
            logical_plan=pool.arena.plan if logical_plan else None,
        )
        local = kv_args.cache_layout
        # Dropping endpoint addresses must preserve the numerical contract.
        return (
            replace(local, field_addresses=None).to_wire_bytes(),
            kv_args.wire_layout.to_wire_bytes(),
        )

    ordinary = contracts()
    with kernel_override("attention", "mha_decode_with_kvcache", fixed):
        selected = contracts()
        assert all(a != b for a, b in zip(ordinary, selected, strict=True))
        for wire in selected:
            assert json.loads(wire)["mha_decode_kernel_override"] == fixed
        monkeypatch.setenv(key, "fa3_mha_decode_with_kvcache")
        overridden = contracts()
        for wire in overridden:
            assert (
                json.loads(wire)["mha_decode_kernel_override"]
                == "fa3_mha_decode_with_kvcache"
            )
        with kernel_override("attention", "mha_decode_with_kvcache", "unused"):
            assert contracts() == overridden
        monkeypatch.delenv(key)
        assert contracts() == selected
    assert contracts() == ordinary


@pytest.mark.parametrize("invalid", ["", True, 7, [], {}])
def test_pd_contract_refuses_invalid_mha_decode_override(invalid):
    from test.runtime.cache_pd_test_utils import group, layout, segment

    from tokenspeed.runtime.pd.cache_protocol import CacheContractError

    original = layout(group("history", segment("layer.0.kv")))
    with pytest.raises(CacheContractError, match="non-empty string"):
        replace(original, mha_decode_kernel_override=invalid).to_wire_bytes()
