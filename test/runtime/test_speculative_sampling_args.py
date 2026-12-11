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

"""``--enable-speculative-sampling`` resolution: what it needs, what it refuses."""

import json

import pytest

from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.server_args import (
    SPEC_REJECT_DRAFT_PROB_THRESHOLD_MAX,
    ServerArgs,
)


def _args(**overrides) -> ServerArgs:
    kwargs = dict(
        model="x",
        speculative_algorithm="EAGLE3",
        speculative_draft_model_path="draft",
        sampling_backend="flashinfer",
        enable_speculative_sampling=True,
    )
    kwargs.update(overrides)
    return ServerArgs(**kwargs)


def test_default_is_off_and_the_flags_travel_by_config_not_global_dict():
    args = ServerArgs(model="x")
    assert args.enable_speculative_sampling is False
    assert args.speculative_rejection_sample_method == "standard"
    assert args.spec_reject_draft_prob_threshold == 2.0
    # The executor and sampling-backend configs carry the flags explicitly;
    # nothing reads them from the process-global dict.
    assert "enable_speculative_sampling" not in global_server_args_dict
    assert "spec_reject_draft_prob_threshold" not in global_server_args_dict


@pytest.mark.parametrize("algorithm", ["EAGLE3", "MTP", "DSPARK"])
@pytest.mark.parametrize("backend", ["flashinfer", "flashinfer_full", "triton"])
def test_chain_drafters_with_a_draft_prob_verifier_resolve(algorithm, backend):
    args = _args(
        speculative_algorithm=algorithm,
        sampling_backend=backend,
        spec_reject_draft_prob_threshold=1.5,
    )
    assert args.enable_speculative_sampling
    assert args.spec_reject_draft_prob_threshold == 1.5


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_pd_roles_accept_the_speculative_sampling_flag(role):
    args = _args(disaggregation_mode=role)
    assert args.enable_speculative_sampling


@pytest.fixture
def local_model(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]})
    )
    return str(tmp_path)


def test_rl_bitwise_accepts_the_flag_with_a_flashinfer_verifier(local_model):
    args = _args(model=local_model, numerics="rl-bitwise")
    assert args.enable_speculative_sampling and args.sampling_backend == "flashinfer"


@pytest.mark.parametrize(
    ("role", "disable_prefill_graph", "expected"),
    [
        ("prefill", True, True),
        ("prefill", False, False),
        ("decode", False, True),
        ("null", True, False),
    ],
)
def test_dflash_hidden_handoff_supports_eager_prefill_and_decode(
    local_model, role, disable_prefill_graph, expected
):
    args = _args(
        model=local_model,
        device="cuda",
        numerics="rl-bitwise",
        speculative_algorithm="DFLASH",
        disaggregation_mode=role,
        disable_prefill_graph=disable_prefill_graph,
    )
    assert args.supports_dflash_pd_hidden is expected
    assert args.sampling_stream == "per-request"


def test_refuses_without_speculative_decoding():
    with pytest.raises(ValueError, match="needs speculative decoding"):
        ServerArgs(model="x", enable_speculative_sampling=True)


def test_dflash_resolves_with_the_triton_verifier():
    # DFlash2's walk records a sparse q only the triton verify reads.
    args = _args(speculative_algorithm="DFLASH", sampling_backend="triton")
    assert args.enable_speculative_sampling
    assert args.sampling_backend == "triton"


@pytest.mark.parametrize("backend", ["flashinfer", "flashinfer_full", "sonic"])
def test_dflash_resolves_with_a_draft_prob_verifier(backend):
    # A base DFLASH draft records the dense q the FlashInfer backends and sonic
    # read. ServerArgs cannot tell it from DFlash2, so it admits both pairings
    # and the drafter refuses the wrong one at bind.
    args = _args(speculative_algorithm="DFLASH", sampling_backend=backend)
    assert args.enable_speculative_sampling
    assert args.sampling_backend == backend


@pytest.mark.parametrize("backend", ["flashinfer", "triton"])
def test_dflash_resolves_block_verification(backend):
    # Block verification reads a dense q, which every DFLASH draft records
    # under it.
    args = _args(
        speculative_algorithm="DFLASH",
        sampling_backend=backend,
        speculative_rejection_sample_method="block",
    )
    assert args.speculative_rejection_sample_method == "block"
    assert args.enable_speculative_sampling and args.sampling_backend == backend


@pytest.mark.parametrize("backend", ["triton_full", "greedy"])
def test_dflash_refuses_a_verifier_that_reads_no_recorded_q(backend):
    with pytest.raises(ValueError, match="DFLASH needs --sampling-backend triton"):
        _args(speculative_algorithm="DFLASH", sampling_backend=backend)


@pytest.mark.parametrize("algorithm", ["DSPARK", "EAGLE3"])
def test_block_verification_requires_sampled_drafts(algorithm):
    args = _args(
        speculative_algorithm=algorithm, speculative_rejection_sample_method="block"
    )
    assert args.speculative_rejection_sample_method == "block"
    assert args.enable_speculative_sampling and args.speculative_eagle_topk == 1
    with pytest.raises(ValueError, match="block with sampled drafts requires"):
        _args(
            speculative_algorithm=algorithm,
            speculative_rejection_sample_method="block",
            enable_speculative_sampling=False,
        )


@pytest.mark.parametrize("algorithm", ["DSPARK", "EAGLE3"])
def test_block_verification_resolves_on_the_triton_verifier(algorithm):
    # The triton verifier runs block verification over the dense recorded q.
    args = _args(
        speculative_algorithm=algorithm,
        sampling_backend="triton",
        speculative_rejection_sample_method="block",
    )
    assert args.speculative_rejection_sample_method == "block"
    assert args.enable_speculative_sampling and args.sampling_backend == "triton"


def test_triton_refuses_synthetic_rules_over_sampled_drafts():
    # Standard rejection resolves on triton (the dense chain rule, above);
    # synthetic acceptance does not.
    with pytest.raises(
        ValueError,
        match="synthetic-acceptance-length requires --sampling-backend greedy",
    ):
        _args(
            speculative_algorithm="DSPARK",
            sampling_backend="triton",
            synthetic_acceptance_length=3.0,
        )
    args = _args(
        sampling_backend="triton", speculative_rejection_sample_method="standard"
    )
    assert args.speculative_rejection_sample_method == "standard"


@pytest.mark.parametrize(
    "changes",
    [
        {"speculative_algorithm": "MTP"},
        # Block verification is defined on one chain, not a draft tree.
        {
            "speculative_algorithm": "EAGLE3",
            "speculative_eagle_topk": 2,
            "speculative_num_steps": 3,
            "speculative_num_draft_tokens": 8,
        },
        {"sampling_backend": "flashinfer_full"},
        {"sampling_backend": "triton_full"},
        {"sampling_backend": "greedy"},
        {"world_size": 2, "pipeline_parallel_size": 2},
    ],
)
def test_block_verification_refuses_unvalidated_execution_modes(changes):
    kwargs = {
        "speculative_algorithm": "DSPARK",
        "speculative_rejection_sample_method": "block",
    }
    kwargs.update(changes)
    with pytest.raises(ValueError, match="block with sampled drafts requires"):
        _args(**kwargs)


@pytest.mark.parametrize("algorithm", ["DSPARK", "EAGLE3"])
def test_synthetic_rejection_over_sampled_drafts(algorithm):
    # vLLM's draft_sample_method=probabilistic + rejection_sample_method=synthetic.
    args = _args(speculative_algorithm=algorithm, synthetic_acceptance_length=3.36)
    assert args.speculative_rejection_sample_method == "synthetic"
    assert args.enable_speculative_sampling and args.sampling_backend == "flashinfer"
    assert args.synthetic_acceptance_length == 3.36
    explicit = _args(
        speculative_algorithm=algorithm,
        speculative_rejection_sample_method="synthetic",
        synthetic_acceptance_length=3.36,
    )
    assert explicit.speculative_rejection_sample_method == "synthetic"


@pytest.mark.parametrize("role", ["null", "prefill", "decode"])
@pytest.mark.parametrize("method", ["block", "synthetic"])
@pytest.mark.parametrize(
    "topology",
    [
        {},
        {"world_size": 4, "data_parallel_size": 4, "ep_size": 4},
        {"world_size": 2, "dp_sampling": True},
    ],
)
def test_sampled_verification_supports_dp_and_pd_roles(role, method, topology):
    args = _args(
        speculative_algorithm="DSPARK",
        speculative_rejection_sample_method=method,
        synthetic_acceptance_length=3.363 if method == "synthetic" else None,
        disaggregation_mode=role,
        **topology,
    )
    assert args.enable_speculative_sampling
    assert args.speculative_rejection_sample_method == method
    assert args.disaggregation_mode == role


@pytest.mark.parametrize("role", ["null", "prefill", "decode"])
@pytest.mark.parametrize(
    ("algorithm", "backend", "prefill_handoff"),
    [
        ("EAGLE3", "flashinfer", False),
        ("DFLASH", "flashinfer", True),
        ("DFLASH", "triton", False),
    ],
)
def test_prefill_sampled_draft_state(
    tmp_path, role, algorithm, backend, prefill_handoff
):
    import torch
    from transformers import LlamaConfig

    from tokenspeed.runtime.configs.model_config import ModelConfig
    from tokenspeed.runtime.execution.model_executor import ModelExecutorConfig
    from tokenspeed.runtime.sampling.backends.base import SamplingBackendConfig

    hf_config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
        architectures=["LlamaForCausalLM"],
    )
    hf_config.save_pretrained(tmp_path)
    synthetic_length = 2.6 if backend == "flashinfer" else None
    args = _args(
        model=str(tmp_path),
        device="cpu",
        disaggregation_mode=role,
        speculative_algorithm=algorithm,
        sampling_backend=backend,
        synthetic_acceptance_length=synthetic_length,
    )
    args.mapping.rank = 0
    model_config = ModelConfig(
        str(tmp_path), model_override_args="{}", server_args=args
    )
    executor_config = ModelExecutorConfig.from_server_args(
        args,
        model_config,
        torch.nn.Module(),
        max_req_pool_size=4,
        gpu_id=0,
        global_rank=0,
        prefix_granularity=1,
    )
    sampling_config = SamplingBackendConfig.from_server_args(
        args,
        hf_config=hf_config,
        max_bs=4,
        max_draft_tokens_per_req=4,
        device="cpu",
    )
    assert args.enable_speculative_sampling
    assert args.synthetic_acceptance_length == synthetic_length
    sampled_drafts = role != "prefill" or prefill_handoff
    assert executor_config.enable_speculative_sampling == sampled_drafts
    assert sampling_config.enable_speculative_sampling == sampled_drafts
    assert sampling_config.max_draft_tokens_per_req == (1 if role == "prefill" else 4)
    assert sampling_config.synthetic_acceptance_length == (
        None if role == "prefill" else synthetic_length
    )


def test_synthetic_rejection_needs_a_length_and_excludes_block():
    with pytest.raises(ValueError, match="requires --synthetic-acceptance-length"):
        _args(speculative_rejection_sample_method="synthetic")
    with pytest.raises(ValueError, match="cannot be combined"):
        _args(
            speculative_rejection_sample_method="block",
            synthetic_acceptance_length=3.0,
        )


def test_flashinfer_synthetic_acceptance_requires_sampled_drafts():
    # Without sampled drafts, synthetic acceptance stays on the greedy backend.
    with pytest.raises(
        ValueError, match="flashinfer with --enable-speculative-sampling"
    ):
        _args(enable_speculative_sampling=False, synthetic_acceptance_length=2.0)


def test_greedy_synthetic_acceptance_is_unchanged():
    args = ServerArgs(
        model="x",
        speculative_algorithm="EAGLE3",
        speculative_draft_model_path="draft",
        sampling_backend="greedy",
        synthetic_acceptance_length=2.0,
    )
    assert args.speculative_rejection_sample_method == "synthetic"
    assert not args.enable_speculative_sampling


@pytest.mark.parametrize("sampled_drafts", [False, True])
def test_sonic_synthetic_acceptance_over_either_draft_kind(sampled_drafts):
    args = _args(
        speculative_algorithm="DSPARK",
        sampling_backend="sonic",
        enable_speculative_sampling=sampled_drafts,
        synthetic_acceptance_length=3.0,
    )
    assert args.speculative_rejection_sample_method == "synthetic"


def test_synthetic_rejection_over_sampled_drafts_keeps_its_refusals():
    with pytest.raises(ValueError, match="enable-output-logprobs"):
        _args(
            speculative_algorithm="DSPARK",
            synthetic_acceptance_length=3.36,
            enable_output_logprobs=True,
        )


def test_speculative_config_accepts_the_vllm_method_names():
    config = (
        '{"draft_sample_method": "probabilistic", '
        '"rejection_sample_method": "block"}'
    )
    args = _args(
        speculative_algorithm="DSPARK",
        enable_speculative_sampling=False,
        speculative_config=config,
    )
    assert args.enable_speculative_sampling
    assert args.speculative_rejection_sample_method == "block"
    with pytest.raises(ValueError, match="conflicts with rejection_sample_method"):
        _args(
            speculative_rejection_sample_method="block",
            speculative_config='{"rejection_sample_method": "standard"}',
        )
    with pytest.raises(ValueError, match="draft_sample_method='greedy'"):
        _args(speculative_config='{"draft_sample_method": "greedy"}')
    with pytest.raises(ValueError, match="rejection_sample_method must be one of"):
        _args(speculative_config='{"rejection_sample_method": "tree"}')


def test_refuses_the_greedy_verifier():
    with pytest.raises(ValueError, match="greedy verifies by exact match"):
        _args(sampling_backend="greedy")


def test_refuses_the_triton_full_verifier():
    with pytest.raises(ValueError, match="target-sampled exact match"):
        _args(sampling_backend="triton_full")


def test_threshold_must_lie_in_the_fp32_sentinel_range():
    with pytest.raises(ValueError, match="spec-reject-draft-prob-threshold"):
        _args(spec_reject_draft_prob_threshold=0.9)
    # Exactly 1.0 is the lowest safe value: no probability exceeds it.
    assert (
        _args(spec_reject_draft_prob_threshold=1.0).spec_reject_draft_prob_threshold
        == 1.0
    )
    # The sentinel is threshold + 1.0 in fp32; the cap keeps it distinguishable.
    top = SPEC_REJECT_DRAFT_PROB_THRESHOLD_MAX
    assert (
        _args(spec_reject_draft_prob_threshold=top).spec_reject_draft_prob_threshold
        == top
    )
    with pytest.raises(ValueError, match="spec-reject-draft-prob-threshold"):
        _args(spec_reject_draft_prob_threshold=top * 2)
    with pytest.raises(ValueError, match="spec-reject-draft-prob-threshold"):
        _args(spec_reject_draft_prob_threshold=float("nan"))


def test_cli_flags_parse():
    import argparse

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    ns = parser.parse_args(
        [
            "--model",
            "x",
            "--enable-speculative-sampling",
            "--speculative-rejection-sample-method",
            "block",
            "--spec-reject-draft-prob-threshold",
            "3.5",
        ]
    )
    assert ns.enable_speculative_sampling is True
    assert ns.speculative_rejection_sample_method == "block"
    assert ns.spec_reject_draft_prob_threshold == 3.5
    ns = parser.parse_args(["--model", "x"])
    assert ns.enable_speculative_sampling is False
    assert ns.speculative_rejection_sample_method == "standard"
    assert ns.spec_reject_draft_prob_threshold == 2.0
