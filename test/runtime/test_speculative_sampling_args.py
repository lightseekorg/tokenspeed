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

"""Speculative decoding defaults and rejection-sampling admission."""

import json

import pytest

from tokenspeed.runtime.execution.drafter import needs_pd_draft_probs
from tokenspeed.runtime.utils.server_args import ServerArgs


def _args(**overrides) -> ServerArgs:
    kwargs = dict(
        model="x",
        speculative_algorithm="EAGLE3",
        speculative_draft_model_path="draft",
    )
    kwargs.update(overrides)
    return ServerArgs(**kwargs)


def test_autoregressive_default_has_no_proposal_requirement():
    from tokenspeed.runtime.execution.drafter.eagle import Eagle

    args = ServerArgs(model="x")
    assert args.speculative_algorithm is None
    assert not needs_pd_draft_probs(args, Eagle)


@pytest.mark.parametrize("algorithm", ["EAGLE3", "MTP", "DSPARK", "DFLASH"])
@pytest.mark.parametrize(
    "backend",
    ["flashinfer", "deepinfer", "triton", "sonic", "greedy"],
)
def test_chain_drafters_with_a_draft_prob_verifier_resolve(algorithm, backend):
    args = _args(speculative_algorithm=algorithm, sampling_backend=backend)
    assert args.speculative_rejection_sample_method == "standard"
    assert args.sampling_backend == backend


@pytest.fixture
def local_model(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"]})
    )
    return str(tmp_path)


def test_rl_bitwise_uses_standard_rejection_with_deepinfer(local_model):
    args = _args(model=local_model, numerics="rl-bitwise", sampling_backend="deepinfer")
    assert args.sampling_backend == "deepinfer"
    with pytest.raises(ValueError, match="--sampling-backend flashinfer"):
        _args(model=local_model, numerics="rl-bitwise", sampling_backend="flashinfer")


@pytest.mark.parametrize("disable_prefill_graph", [True, False])
def test_bitwise_dflash_prefill_samples_proposals(local_model, disable_prefill_graph):
    from tokenspeed.runtime.execution.drafter.dflash import DFlash

    args = _args(
        model=local_model,
        device="cuda",
        numerics="rl-bitwise",
        speculative_algorithm="DFLASH",
        disaggregation_mode="prefill",
        disable_prefill_graph=disable_prefill_graph,
    )
    assert needs_pd_draft_probs(args, DFlash)


@pytest.mark.parametrize(
    "algorithm,backend,method",
    [
        ("DFLASH", "flashinfer", "standard"),
        ("DFLASH", "flashinfer", "block"),
        ("DFLASH", "deepinfer", "standard"),
        ("DFLASH", "triton", "standard"),
        ("DFLASH", "triton", "block"),
        ("EAGLE3", "flashinfer", "standard"),
        ("EAGLE3", "deepinfer", "standard"),
        ("MTP", "flashinfer", "standard"),
        ("MTP", "deepinfer", "standard"),
    ],
)
@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_dense_handoff_follows_loaded_drafter(algorithm, backend, method, role):
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.drafter.dflash2 import DFlash2
    from tokenspeed.runtime.execution.drafter.eagle import Eagle

    args = _args(
        disaggregation_mode=role,
        speculative_algorithm=algorithm,
        sampling_backend=backend,
        speculative_rejection_sample_method=method,
    )
    impl = DFlash2 if backend == "triton" else DFlash
    if algorithm != "DFLASH":
        impl = Eagle
    assert needs_pd_draft_probs(args, impl)
    assert not needs_pd_draft_probs(args, None)


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_dspark_variants_require_pd_draft_probs_on_both_roles(role):
    from tokenspeed.runtime.execution.drafter.deepseek_v41_dspark import (
        DeepseekV41DSpark,
    )
    from tokenspeed.runtime.execution.drafter.dspark import DSpark

    args = _args(disaggregation_mode=role, speculative_algorithm="DSPARK")
    assert needs_pd_draft_probs(args, DSpark)
    assert needs_pd_draft_probs(args, DeepseekV41DSpark)


@pytest.mark.parametrize("role,tp", [("prefill", 8), ("decode", 1)])
@pytest.mark.parametrize("steps", [1, 3])
def test_mtp_pd_uses_the_loaded_chain_implementation(role, tp, steps):
    from tokenspeed.runtime.execution.drafter.eagle import Eagle
    from tokenspeed.runtime.execution.drafter.mtp import Mtp

    args = _args(
        device="cuda",
        disaggregation_mode=role,
        world_size=tp,
        nprocs_per_node=tp,
        attn_tp_size=tp,
        speculative_algorithm="MTP",
        speculative_num_steps=steps,
        speculative_num_draft_tokens=steps + 1,
        sampling_stream="per-request",
    )
    args.mapping.rank = 0
    assert needs_pd_draft_probs(args, Eagle)
    assert needs_pd_draft_probs(args, Mtp)


@pytest.mark.parametrize("algorithm", ["MTP", "EAGLE3", "DFLASH", "DSPARK", "DUMMY"])
def test_default_chain_w8(algorithm):
    args = _args(
        sampling_backend="deepinfer",
        speculative_algorithm=algorithm,
        speculative_draft_model_path=None if algorithm == "DUMMY" else "draft",
        speculative_num_steps=7,
        speculative_num_draft_tokens=8,
    )
    assert args.speculative_num_draft_tokens == 8
    assert args.speculative_rejection_sample_method == "standard"


def test_default_cannot_sample_static_eagle4_candidate_heads():
    with pytest.raises(ValueError, match="does not expose full chain proposal logits"):
        _args(sampling_backend="deepinfer", speculative_algorithm="EAGLE4")


@pytest.mark.parametrize("algorithm", ["DSPARK", "EAGLE3", "DFLASH"])
@pytest.mark.parametrize("backend", ["flashinfer", "triton"])
def test_block_verification_resolves_on_supported_verifiers(algorithm, backend):
    args = _args(
        speculative_algorithm=algorithm,
        sampling_backend=backend,
        speculative_rejection_sample_method="block",
    )
    assert args.speculative_rejection_sample_method == "block"
    assert args.sampling_backend == backend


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
        {"sampling_backend": "deepinfer"},
        {"sampling_backend": "sonic"},
        {"sampling_backend": "greedy"},
        {"world_size": 2, "pipeline_parallel_size": 2},
    ],
)
def test_block_verification_refuses_unvalidated_execution_modes(changes):
    kwargs = {
        "speculative_algorithm": "DSPARK",
        "sampling_backend": "triton",
        "speculative_rejection_sample_method": "block",
    }
    kwargs.update(changes)
    with pytest.raises(ValueError, match="with sampled drafts requires"):
        _args(**kwargs)


@pytest.mark.parametrize("algorithm", ["DSPARK", "EAGLE3"])
def test_deepinfer_rejects_synthetic_acceptance(algorithm):
    with pytest.raises(ValueError, match="requires --sampling-backend greedy or sonic"):
        _args(
            speculative_algorithm=algorithm,
            sampling_backend="deepinfer",
            synthetic_acceptance_length=3.36,
        )


@pytest.mark.parametrize("algorithm", ["DSPARK", "EAGLE3", "DFLASH"])
def test_flashinfer_accepts_synthetic_acceptance(algorithm):
    args = _args(
        speculative_algorithm=algorithm,
        sampling_backend="flashinfer",
        synthetic_acceptance_length=3.36,
    )
    assert args.speculative_rejection_sample_method == "synthetic"


@pytest.mark.parametrize("algorithm", ["DSPARK", "EAGLE3"])
def test_amd_default_greedy_accepts_synthetic_acceptance(monkeypatch, algorithm):
    from dataclasses import replace

    from tokenspeed_kernel.platform import current_platform

    from tokenspeed.runtime.sampling import registry

    monkeypatch.setattr(
        registry,
        "current_platform",
        lambda: replace(current_platform(), vendor="amd"),
    )
    args = _args(speculative_algorithm=algorithm, synthetic_acceptance_length=3.36)
    assert args.sampling_backend == "greedy"
    assert args.speculative_rejection_sample_method == "synthetic"


@pytest.mark.parametrize("role", ["null", "prefill", "decode"])
@pytest.mark.parametrize("method", ["block", "synthetic"])
@pytest.mark.parametrize(
    "topology",
    [
        {},
        {"world_size": 4, "data_parallel_size": 4, "ep_size": 4},
    ],
)
def test_sampled_verification_supports_dp_and_pd_roles(role, method, topology):
    args = _args(
        speculative_algorithm="DSPARK",
        sampling_backend="sonic" if method == "synthetic" else "triton",
        speculative_rejection_sample_method=method,
        synthetic_acceptance_length=3.363 if method == "synthetic" else None,
        disaggregation_mode=role,
        **topology,
    )
    assert args.speculative_rejection_sample_method == method
    assert args.disaggregation_mode == role


@pytest.mark.parametrize("role", ["null", "prefill", "decode"])
@pytest.mark.parametrize(
    ("algorithm", "backend", "prefill_handoff"),
    [
        ("EAGLE3", "flashinfer", True),
        ("EAGLE3", "deepinfer", True),
        ("DFLASH", "flashinfer", True),
        ("DFLASH", "deepinfer", True),
        ("DFLASH", "triton", True),
        ("DFLASH", "sonic", True),
    ],
)
def test_prefill_sampled_draft_state(
    tmp_path, role, algorithm, backend, prefill_handoff
):
    import torch
    from transformers import LlamaConfig

    from tokenspeed.runtime.configs.model_config import ModelConfig
    from tokenspeed.runtime.execution.drafter.dflash import DFlash
    from tokenspeed.runtime.execution.drafter.dflash2 import DFlash2
    from tokenspeed.runtime.execution.drafter.eagle import Eagle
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
    synthetic_length = 2.6 if backend == "sonic" else None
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
    impl = DFlash2 if backend == "triton" else DFlash
    if algorithm == "EAGLE3":
        impl = Eagle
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
        max_draft_tokens_per_req=executor_config.output_length,
        device="cpu",
    )
    assert args.synthetic_acceptance_length == synthetic_length
    assert needs_pd_draft_probs(args, impl) == (role != "null" and prefill_handoff)
    assert executor_config.spec_num_tokens == 4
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


def test_greedy_synthetic_acceptance_is_unchanged():
    args = ServerArgs(
        model="x",
        speculative_algorithm="EAGLE3",
        speculative_draft_model_path="draft",
        sampling_backend="greedy",
        synthetic_acceptance_length=2.0,
    )
    assert args.speculative_rejection_sample_method == "synthetic"


def test_sonic_synthetic_acceptance():
    args = _args(
        speculative_algorithm="DSPARK",
        sampling_backend="sonic",
        synthetic_acceptance_length=3.0,
    )
    assert args.speculative_rejection_sample_method == "synthetic"


def test_synthetic_rejection_over_sampled_drafts_keeps_its_refusals():
    with pytest.raises(ValueError, match="enable-output-logprobs"):
        _args(
            speculative_algorithm="DSPARK",
            sampling_backend="sonic",
            synthetic_acceptance_length=3.36,
            enable_output_logprobs=True,
        )


def test_speculative_config_selects_only_rejection_methods():
    args = _args(
        speculative_algorithm="DSPARK",
        sampling_backend="triton",
        speculative_config='{"rejection_sample_method":"block"}',
    )
    assert args.speculative_rejection_sample_method == "block"
    with pytest.raises(ValueError, match="conflicts with rejection_sample_method"):
        _args(
            speculative_rejection_sample_method="block",
            speculative_config='{"rejection_sample_method":"standard"}',
        )
    for method in ("target_only", "tree"):
        with pytest.raises(ValueError, match="rejection_sample_method must be one of"):
            _args(speculative_config=json.dumps({"rejection_sample_method": method}))


@pytest.mark.parametrize(
    "key,value",
    [
        ("draft_sample_method", "greedy"),
        ("draft_sample_method", "probabilistic"),
        ("enable_speculative_sampling", False),
        ("spec_reject_draft_prob_threshold", 0.1),
    ],
)
def test_removed_options_report_json_migration(key, value):
    with pytest.raises(ValueError, match=f"Remove {key}"):
        _args(speculative_config=json.dumps({key: value}))


@pytest.mark.parametrize(
    "options",
    [
        ["--enable-speculative-sampling"],
        ["--spec-reject-draft-prob-threshold", "2.0"],
        ["--enable-draft-forward-batch-invariant"],
    ],
)
def test_removed_cli_options_are_refused(options):
    import argparse

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--model", "x", *options])
    assert exc.value.code == 2
    assert (
        parser.parse_args(["--model", "x"]).speculative_rejection_sample_method
        == "standard"
    )


@pytest.mark.parametrize("backend", ["triton", "sonic", "greedy"])
def test_greedy_drafts_resolve_on_mtp_chains(backend):
    args = _args(speculative_algorithm="MTP", sampling_backend=backend)
    assert args.speculative_greedy_drafts is False
    args = _args(
        speculative_algorithm="MTP",
        sampling_backend=backend,
        speculative_greedy_drafts=True,
    )
    assert args.sampling_backend == backend
    assert args.speculative_rejection_sample_method == "standard"


@pytest.mark.parametrize(
    "overrides",
    [
        dict(speculative_algorithm=None),
        dict(speculative_algorithm="DSPARK"),
        dict(speculative_algorithm="MTP", sampling_backend="deepinfer"),
    ],
)
def test_greedy_drafts_refuse_everything_but_an_mtp_chain(overrides):
    with pytest.raises(ValueError, match="--speculative-greedy-drafts requires"):
        _args(speculative_greedy_drafts=True, **overrides)
