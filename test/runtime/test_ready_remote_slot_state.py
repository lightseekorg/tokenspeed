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

"""Ready can rebuild private rows only from a bound PD endpoint snapshot."""

from dataclasses import replace

import pytest
import torch

from tokenspeed.runtime.configs.inkling_config import InklingMMConfig
from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.execution.runtime_states import RuntimeStates
from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
from tokenspeed.runtime.layers.attention.backends.specific.inkling import (
    InklingAttnBackend,
)
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
from tokenspeed.runtime.layers.attention.kv_cache.factory import (
    create_cache_arena,
    create_cache_pool,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.inkling import InklingRecipe
from tokenspeed.runtime.pd.host_peer import validate_ready_slot_state
from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig
from tokenspeed.runtime.sampling.backends.greedy import GreedySamplingBackend
from tokenspeed.runtime.utils.server_args import ServerArgs


class StatelessAttention(AttentionBackend):
    def __init__(self):
        self._init_pool_binding()


@pytest.fixture
def bound_backend(tmp_path):
    path = tmp_path / "checkpoint"
    InklingMMConfig(
        architectures=["InklingForConditionalGeneration"],
        text_config=dict(
            hidden_size=256,
            num_hidden_layers=2,
            vocab_size=256,
            unpadded_vocab_size=256,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=64,
            swa_num_attention_heads=4,
            swa_num_key_value_heads=4,
            swa_head_dim=64,
            local_layer_ids=[0],
            sliding_window_size=128,
            use_sconv=True,
            sconv_kernel_size=4,
            n_routed_experts=0,
            n_shared_experts=0,
            intermediate_size=512,
        ),
        vision_config=None,
        mtp_config=None,
    ).save_pretrained(path)
    args = ServerArgs(
        model=str(path),
        disaggregation_mode="decode",
        max_model_len=1024,
        max_total_tokens=1024,
        max_num_seqs=2,
        chunked_prefill_size=128,
        attention_backend="triton",
        kv_cache_dtype="bfloat16",
        device="cpu",
        disable_kvstore=True,
    )
    args.mapping.rank = 0
    model = ModelConfig(str(path), server_args=args, model_override_args="{}")
    attn = replace(MHAConfig.generate(args, model, is_draft=False), device="cpu")
    recipe = InklingRecipe(
        server_args=args,
        model_config=model,
        attn_config=attn,
        draft_model_config=None,
        draft_attn_config=None,
        cache_budget_bytes=16 << 20,
        probe_batch_rows=None,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
    )
    setup = recipe.setup()
    arena = create_cache_arena(setup.spec, device="cpu", enable_memory_saver=False)
    pool = create_cache_pool(setup.spec, attn, arena, num_layers=2, rank=0)
    backend = InklingAttnBackend.from_config(
        StatelessAttention(),
        model.hf_text_config,
        attn,
        num_layers=2,
        is_draft=False,
        enable_layerwise_cache_ready=False,
    )
    backend.set_cache_pool(pool)
    return backend


def validate(backend):
    states = RuntimeStates(
        req_pool_size=4,
        input_vocab_size=256,
        vocab_size=256,
        output_length=1,
        device="cpu",
    )
    sampler = GreedySamplingBackend(
        SamplingBackendConfig(
            synthetic_acceptance_length=None,
            enable_speculative_sampling=False,
            enable_packed_verify=False,
            sampling_stream="per-request",
            logprob_order="torch",
            max_req_pool_size=4,
            vocab_size=256,
            device="cpu",
        )
    )
    validate_ready_slot_state(
        (states, sampler, *backend.slot_state_exporters()),
        runtime_states=states,
        sampling_backend=sampler,
    )


def test_bound_endpoint_snapshot_allows_first_decode_rebuild(bound_backend):
    validate(bound_backend)
    pool = bound_backend.conv_pool
    # A reused slot cannot retain an old transfer's pending hydration marker.
    pool.remote_restore_pending[2] = True
    bound_backend.prepare_remote_cache_slots([2])
    assert not pool.remote_restore_pending[2]
    bound_backend.mark_remote_cache_ready(2)
    out = torch.empty(1, dtype=torch.bool)
    assert bound_backend._consume_remote_restore_mask(torch.tensor([2]), out=out).item()
    assert not bound_backend._consume_remote_restore_mask(
        torch.tensor([2]), out=out
    ).item()


def test_unbound_private_rows_still_refused(bound_backend):
    unbound = InklingAttnBackend(StatelessAttention(), bound_backend.conv_pool)
    with pytest.raises(ValueError, match="private slot payload"):
        validate(unbound)


def test_speculative_ring_still_requires_its_own_transport(bound_backend):
    speculative = InklingAttnBackend(
        StatelessAttention(),
        bound_backend.conv_pool,
        spec_num_tokens=2,
        enable_layerwise_cache_ready=False,
    )
    speculative.set_cache_pool(bound_backend.cache_pool)
    with pytest.raises(ValueError, match="private slot payload"):
        validate(speculative)


def test_relative_core_override_is_not_an_ordinary_mha_choice(bound_backend):
    from tokenspeed_kernel.selection import kernel_override

    before = bound_backend.ready_decode_numerics()
    with kernel_override("attention", "rel_mha_decode_with_kvcache", "triton"):
        assert bound_backend.ready_decode_numerics() != before
    with kernel_override("attention", "mha_decode_with_kvcache", "unused"):
        assert bound_backend.ready_decode_numerics() == before


def test_bound_shortconv_ignores_nonexistent_registry_selector(bound_backend):
    from tokenspeed_kernel.selection import kernel_override

    before = bound_backend.ready_decode_numerics()
    with kernel_override("conv", "inkling_ring_sconv", "unused"):
        assert bound_backend.ready_decode_numerics() == before
