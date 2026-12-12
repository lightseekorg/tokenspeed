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

"""The --numerics envelope folds into the individual determinism switches."""

import sys
from pathlib import Path

import pytest

from tokenspeed.runtime.utils.server_args import ServerArgs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")


class TestNumericsMode:
    @pytest.mark.parametrize(
        "numerics,backend", [("rl-bitwise", "ascend_full"), ("auto", "ascend_full")]
    )
    def test_ascend_default_sampling_backend(self, monkeypatch, numerics, backend):
        from dataclasses import replace

        from tokenspeed_kernel.platform import current_platform

        from tokenspeed.runtime.utils import server_args

        args = ServerArgs(model="x")
        platform = replace(current_platform(), vendor="ascend")
        monkeypatch.setattr(server_args, "current_platform", lambda: platform)
        args.sampling_backend = None
        args.numerics = numerics
        args.resolve_kernel_backends()
        assert args.sampling_backend == backend
        if numerics == "rl-bitwise":
            args.device = "npu"
            stream = args.sampling_stream
            args._resolve_rl_bitwise()
            assert (args.sampling_backend, args.sampling_stream) == (backend, stream)
            args.sampling_backend = "greedy"
            args.resolve_kernel_backends()
            args._resolve_rl_bitwise()
            assert args.sampling_backend == "greedy"

    def test_moe_cutlass_fused_finalize_defaults_on(self):
        from tokenspeed.runtime.utils.server_args import prepare_server_args

        assert ServerArgs(model="x").moe_cutlass_fused_finalize
        assert prepare_server_args(["--model", "x"]).moe_cutlass_fused_finalize
        assert prepare_server_args(
            ["--model", "x", "--moe-cutlass-fused-finalize"]
        ).moe_cutlass_fused_finalize
        assert not prepare_server_args(
            ["--model", "x", "--no-moe-cutlass-fused-finalize"]
        ).moe_cutlass_fused_finalize
        assert ServerArgs(
            model="x", moe_cutlass_fused_finalize=True
        ).moe_cutlass_fused_finalize
        assert not ServerArgs(
            model="x", moe_cutlass_fused_finalize=False
        ).moe_cutlass_fused_finalize

    @pytest.mark.parametrize("fused_finalize", [False, True])
    def test_moe_cutlass_fused_finalize_reaches_global_server_args(
        self, fused_finalize
    ):
        from tokenspeed_kernel.platform import pdl_enabled

        from tokenspeed.runtime.utils.env import (
            global_server_args_dict,
            global_server_args_dict_update,
        )

        original = global_server_args_dict.copy()
        original_pdl = pdl_enabled()
        try:
            args = ServerArgs(model="x", moe_cutlass_fused_finalize=fused_finalize)
            global_server_args_dict_update(args)
            assert (
                global_server_args_dict["moe_cutlass_fused_finalize"] is fused_finalize
            )
        finally:
            pdl_enabled(original_pdl)
            global_server_args_dict.clear()
            global_server_args_dict.update(original)

    @pytest.mark.parametrize("fused_finalize", [False, True])
    def test_rl_bitwise_disables_moe_cutlass_fused_finalize(self, fused_finalize):
        args = ServerArgs(
            model="x",
            numerics="rl-bitwise",
            moe_cutlass_fused_finalize=fused_finalize,
        )
        assert not args.moe_cutlass_fused_finalize

    def test_auto_keeps_performance_defaults(self):
        args = ServerArgs(model="x")
        assert (args.numerics) == ("auto")
        assert not (args.force_deterministic_rsag)
        assert not (args.disable_autotune)
        assert not (args.disable_tf32)

    def test_rl_bitwise_tightens_every_switch(self):
        args = ServerArgs(model="x", numerics="rl-bitwise")
        assert not args.moe_cutlass_fused_finalize
        # The envelope routes reductions itself (batch_invariant_collectives);
        # the NCCL-only knob stays the user's.
        assert not (args.force_deterministic_rsag)
        assert ServerArgs(
            model="x", numerics="rl-bitwise", force_deterministic_rsag=True
        ).force_deterministic_rsag
        assert args.disable_autotune
        assert args.disable_tf32
        assert args.disable_pdl
        assert not (args.enable_allreduce_fusion)
        assert (args.comm_fusion_max_num_tokens) == (-1)
        assert args.moe_backend == "auto"
        assert args.batch_invariant_collectives

    def test_rl_bitwise_leaves_provider_validation_to_expert_planning(self):
        assert (
            ServerArgs(
                model="x", numerics="rl-bitwise", moe_backend="triton"
            ).moe_backend
            == "triton"
        )
        assert (
            ServerArgs(
                model="x", numerics="rl-bitwise", draft_moe_backend="triton"
            ).draft_moe_backend
            == "triton"
        )
        # Auto asks the registry for a provider with the required capabilities.
        args = ServerArgs(model="x", numerics="rl-bitwise", draft_moe_backend="auto")
        assert args.draft_moe_backend == "auto"
        with pytest.raises((ValueError), match=("--sampling-backend triton")):
            ServerArgs(model="x", numerics="rl-bitwise", sampling_backend="triton")
        args = ServerArgs(
            model="x", numerics="rl-bitwise", sampling_backend="flashinfer_full"
        )
        assert (args.sampling_backend) == ("flashinfer_full")

    def test_auto_keeps_the_moe_backend_auto(self):
        args = ServerArgs(model="x")
        assert (args.moe_backend) == ("auto")

    def test_rl_bitwise_overrides_the_fusion_auto_enable(self):
        # resolve_communication auto-enables allreduce fusion on capable
        # topologies; the envelope must win regardless.
        args = ServerArgs(model="x", numerics="rl-bitwise", world_size=1)
        assert not (args.enable_allreduce_fusion)

    def test_batch_invariant_collectives_vetoes_the_fused_all_reduce_norm(self):
        args = ServerArgs(model="x", enable_allreduce_fusion=True)
        assert args.enable_allreduce_fusion and args.comm_fusion_max_num_tokens > 0
        # On its own, under auto, it vetoes both the flag and the token-count gate.
        args = ServerArgs(
            model="x", batch_invariant_collectives=True, enable_allreduce_fusion=True
        )
        assert not (args.enable_allreduce_fusion)
        assert (args.comm_fusion_max_num_tokens) == (-1)

    def test_dense_fp8_small_m_is_refused_under_a_bitwise_envelope(self):
        assert ServerArgs(model="x").dense_fp8_small_m == "none"
        assert ServerArgs(model="x", dense_fp8_small_m="qkv").dense_fp8_small_m == (
            "qkv"
        )
        with pytest.raises(ValueError, match="--dense-fp8-small-m qkv.*rl-bitwise"):
            ServerArgs(model="x", numerics="rl-bitwise", dense_fp8_small_m="qkv")
        with pytest.raises(ValueError, match="--dense-fp8-small-m"):
            ServerArgs(model="x", dense_fp8_small_m="all")
        with pytest.raises(ValueError, match="batch-invariant-collectives"):
            ServerArgs(
                model="x",
                batch_invariant_collectives=True,
                dense_fp8_small_m="qkv",
            )
        # Run-to-run determinism alone keeps the flag.
        assert (
            ServerArgs(
                model="x", force_deterministic_rsag=True, dense_fp8_small_m="qkv"
            ).dense_fp8_small_m
            == "qkv"
        )

    def test_dense_fp8_small_m_refuses_a_checkpoint_without_fp8_projections(
        self, tmp_path
    ):
        import json

        (tmp_path / "config.json").write_text(
            json.dumps({"architectures": ["Qwen3ForCausalLM"]})
        )
        with pytest.raises(
            ValueError, match="no FP8 projections for .*Qwen3ForCausalLM"
        ):
            ServerArgs(model=str(tmp_path), dense_fp8_small_m="qkv")
        (tmp_path / "config.json").write_text(
            json.dumps({"architectures": ["MuseSparkForConditionalGeneration"]})
        )
        ServerArgs(model=str(tmp_path), dense_fp8_small_m="qkv")

    def test_unknown_mode_is_rejected(self):
        with pytest.raises((ValueError), match=("rl-bitwise")):
            ServerArgs(model="x", numerics="bitwise")

    def test_rl_bitwise_folds_the_per_request_sampling_stream(self):
        assert (ServerArgs(model="x").sampling_stream) == ("batch")
        args = ServerArgs(model="x", numerics="rl-bitwise")
        assert (args.sampling_stream) == ("per-request")
        args = ServerArgs(model="x", sampling_stream="per-request")
        assert (args.sampling_stream) == ("per-request")
        with pytest.raises((ValueError), match=("--sampling-stream")):
            ServerArgs(model="x", sampling_stream="philox")

    def test_rl_bitwise_computes_the_yarn_ramp_on_cpu(self):
        assert (ServerArgs(model="x").yarn_ramp_mask_device) == ("cuda")
        assert (ServerArgs(model="x", numerics="rl-bitwise").yarn_ramp_mask_device) == (
            "cpu"
        )
        with pytest.raises((ValueError), match=("--yarn-ramp-mask-device")):
            ServerArgs(model="x", yarn_ramp_mask_device="npu")

    @pytest.mark.parametrize("numerics", ["auto", "rl-bitwise"])
    @pytest.mark.parametrize("ramp_device", [None, "cpu", "cuda"])
    @pytest.mark.parametrize("frequency_device", [None, "cpu", "cuda"])
    def test_yarn_devices_default_independently_and_fold_with_the_envelope(
        self, numerics, ramp_device, frequency_device
    ):
        from tokenspeed.runtime.utils.server_args import prepare_server_args

        argv = [
            "--model",
            "x",
            "--numerics",
            numerics,
        ]
        devices = {}
        if ramp_device is not None:
            argv.extend(["--yarn-ramp-mask-device", ramp_device])
            devices["yarn_ramp_mask_device"] = ramp_device
        if frequency_device is not None:
            argv.extend(["--yarn-frequency-device", frequency_device])
            devices["yarn_frequency_device"] = frequency_device
        cli_args = prepare_server_args(argv)
        direct_args = ServerArgs(
            model="x",
            numerics=numerics,
            **devices,
        )
        expected_ramp = "cpu" if numerics == "rl-bitwise" else ramp_device or "cuda"
        expected_frequency = (
            "cuda" if numerics == "rl-bitwise" else frequency_device or "cuda"
        )
        for args in (cli_args, direct_args):
            assert args.yarn_ramp_mask_device == expected_ramp
            assert args.yarn_frequency_device == expected_frequency

    @pytest.mark.parametrize("numerics", ["auto", "rl-bitwise"])
    @pytest.mark.parametrize("device", [None, "npu"])
    @pytest.mark.parametrize(
        "field", ["yarn_ramp_mask_device", "yarn_frequency_device"]
    )
    def test_yarn_devices_reject_invalid_values(self, numerics, field, device):
        with pytest.raises(ValueError, match="--" + field.replace("_", "-")):
            ServerArgs(model="x", numerics=numerics, **{field: device})

    def test_yarn_devices_reach_rope_launch_state(self):
        from tokenspeed_kernel.platform import pdl_enabled

        from tokenspeed.runtime.utils.env import (
            global_server_args_dict,
            global_server_args_dict_update,
        )
        from tokenspeed.runtime.utils.server_args import prepare_server_args

        args = prepare_server_args(
            [
                "--model",
                "x",
                "--numerics",
                "rl-bitwise",
                "--yarn-ramp-mask-device",
                "cpu",
                "--yarn-frequency-device",
                "cpu",
            ]
        )
        original = global_server_args_dict.copy()
        original_pdl = pdl_enabled()
        try:
            global_server_args_dict_update(args)
            assert global_server_args_dict["yarn_ramp_mask_device"] == "cpu"
            assert global_server_args_dict["yarn_frequency_device"] == "cuda"
        finally:
            pdl_enabled(original_pdl)
            global_server_args_dict.clear()
            global_server_args_dict.update(original)

    def test_rl_bitwise_applies_the_mla_lora_scale_at_runtime(self):
        assert (ServerArgs(model="x").mla_lora_scale) == ("folded")
        assert (ServerArgs(model="x", numerics="rl-bitwise").mla_lora_scale) == (
            "runtime"
        )
        with pytest.raises((ValueError), match=("--mla-lora-scale")):
            ServerArgs(model="x", mla_lora_scale="both")

    def test_rl_bitwise_unfuses_the_layer_boundary_norm(self):
        assert (ServerArgs(model="x").layer_boundary_norm) == ("fused")
        assert (ServerArgs(model="x", numerics="rl-bitwise").layer_boundary_norm) == (
            "unfused"
        )
        # On its own, under auto, it vetoes both the flag and the token-count gate.
        args = ServerArgs(
            model="x", layer_boundary_norm="unfused", enable_allreduce_fusion=True
        )
        assert not (args.enable_allreduce_fusion)
        assert (args.comm_fusion_max_num_tokens) == (-1)
        with pytest.raises((ValueError), match=("--layer-boundary-norm")):
            ServerArgs(model="x", layer_boundary_norm="half")

    def test_rl_bitwise_routes_with_the_torch_router_topk(self):
        assert (ServerArgs(model="x").router_topk) == ("fused")
        assert (ServerArgs(model="x", numerics="rl-bitwise").router_topk) == ("torch")
        with pytest.raises((ValueError), match=("--router-topk")):
            ServerArgs(model="x", router_topk="cuda")

    def test_rl_bitwise_reports_blockwise_order_logprobs(self):
        assert (ServerArgs(model="x").logprob_order) == ("torch")
        assert (ServerArgs(model="x", numerics="rl-bitwise").logprob_order) == (
            "blockwise"
        )
        with pytest.raises((ValueError), match=("--logprob-order")):
            ServerArgs(model="x", logprob_order="apex")

    @pytest.mark.parametrize("numerics", ["auto", "rl-bitwise"])
    @pytest.mark.parametrize("order", [None, "selection", "sorted"])
    def test_dsa_slot_order_resolution(self, numerics, order):
        from tokenspeed.runtime.utils.server_args import prepare_server_args

        kwargs = {} if order is None else {"dsa_slot_order": order}
        argv = ["--model", "x", "--numerics", numerics]
        if order is not None:
            argv.extend(["--dsa-slot-order", order])
        expected = "selection" if numerics == "rl-bitwise" else order or "selection"
        assert (
            ServerArgs(model="x", numerics=numerics, **kwargs).dsa_slot_order
            == expected
        )
        assert prepare_server_args(argv).dsa_slot_order == expected

    @pytest.mark.parametrize("numerics", ["auto", "rl-bitwise"])
    def test_invalid_dsa_slot_order_is_rejected(self, numerics):
        with pytest.raises(ValueError, match="--dsa-slot-order"):
            ServerArgs(model="x", numerics=numerics, dsa_slot_order="shuffled")

    def test_rl_bitwise_combines_moe_slots_in_the_leaf(self):
        assert (ServerArgs(model="x").moe_combine_order) == ("rank")
        assert (ServerArgs(model="x", numerics="rl-bitwise").moe_combine_order) == (
            "slot"
        )
        # The leaf returns complete rows, so a fused all-reduce+norm at the
        # next layer boundary would sum them again: vetoed under auto too.
        args = ServerArgs(
            model="x", moe_combine_order="slot", enable_allreduce_fusion=True
        )
        assert not (args.enable_allreduce_fusion)
        with pytest.raises((ValueError), match=("--moe-combine-order")):
            ServerArgs(model="x", moe_combine_order="tree")

    def test_slot_combine_is_validated_against_the_launch_at_startup(self):
        # The slot fold runs over the EP group inside the leaf: a K-split down
        # projection would need a second fold.
        ServerArgs(model="x", moe_combine_order="slot", world_size=2, ep_size=2)
        # MoE TP defaults to the stage world over EP, so world_size=2 alone
        # is MoE TP 2.
        with pytest.raises((ValueError), match=("needs MoE TP 1")):
            ServerArgs(model="x", moe_combine_order="slot", world_size=2)
        # Under DeepEP the leaf owns the exchange; whether one declares both
        # traits is the MoE plan's question, not the launch's.
        args = ServerArgs(
            model="x",
            moe_combine_order="slot",
            world_size=2,
            ep_size=2,
            all2all_backend="deepep",
            deepep_mode="auto",
        )
        assert not args.enforce_eager
        # The envelope inherits both refusals: rl-bitwise needs MoE TP 1.
        with pytest.raises((ValueError), match=("needs MoE TP 1")):
            ServerArgs(model="x", numerics="rl-bitwise", world_size=2)
        ServerArgs(model="x", numerics="rl-bitwise", world_size=2, ep_size=2)

    def test_deepep_normal_mode_runs_eager(self):
        # The normal dispatch reads its receive counts on the host, so no
        # decode graph can capture it; the low-latency legs keep the graphs.
        normal = ServerArgs(
            model="x",
            world_size=2,
            ep_size=2,
            all2all_backend="deepep",
            deepep_mode="normal",
        )
        assert normal.enforce_eager
        low_latency = ServerArgs(
            model="x",
            world_size=2,
            ep_size=2,
            all2all_backend="deepep",
            deepep_mode="low_latency",
        )
        assert not low_latency.enforce_eager

    def test_rl_bitwise_is_the_one_bitwise_envelope(self):
        from tokenspeed.runtime.configs.numerics import NUMERICS_ENVELOPES

        assert {"auto", "rl-bitwise"} <= set(NUMERICS_ENVELOPES)
        with pytest.raises((ValueError), match=("rl-bitwise")):
            ServerArgs(model="x", numerics="trainer-aligned")

    def test_bitwise_envelopes_cover_every_pinning_envelope(self):
        from tokenspeed.runtime.configs.numerics import (
            BITWISE_ENVELOPES,
            NUMERICS_ENVELOPES,
        )

        assert "rl-bitwise" in BITWISE_ENVELOPES
        assert "auto" not in BITWISE_ENVELOPES
        assert BITWISE_ENVELOPES <= set(NUMERICS_ENVELOPES)

    def test_ordered_fold_matches_the_sum_and_only_depends_on_rank_order(self):
        import torch

        from tokenspeed.runtime.distributed.comm_backend.auto import ordered_fold_sum

        torch.manual_seed(7)
        parts = torch.randn(8, 5, 64, dtype=torch.float32)
        out = torch.empty(5, 64, dtype=torch.bfloat16)
        ordered_fold_sum(parts, out)
        expected = parts[0].clone()
        for rank in range(1, 8):
            expected = expected + parts[rank]
        assert torch.equal(out, expected.to(torch.bfloat16))
        # The same row folds to the same bits inside a larger payload: the
        # batch-invariance claim a ring all-reduce cannot make.
        wide = torch.cat((torch.randn(8, 300, 64), parts.narrow(1, 2, 1)), dim=1)
        wide_out = torch.empty(301, 64, dtype=torch.bfloat16)
        ordered_fold_sum(wide, wide_out)
        assert torch.equal(wide_out[300], out[2])

    def test_token_reduce_scatter_folds_each_slice_in_rank_order(self):
        from unittest import mock

        import torch

        from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend

        group = (0, 1, 2)
        counts = [2, 1, 3]
        width = max(counts)
        torch.manual_seed(3)
        inputs = [torch.randn(sum(counts), 4) for _ in group]
        offsets = [0, 2, 3]
        padded = []
        for full in inputs:
            rows = torch.zeros(len(group) * width, 4)
            for i, (offset, count) in enumerate(zip(offsets, counts)):
                rows[i * width : i * width + count] = full[offset : offset + count]
            padded.append(rows)

        for rank in group:

            def exchange(out, inp, grp, rank=rank):
                out.copy_(
                    torch.cat([p[rank * width : (rank + 1) * width] for p in padded])
                )

            backend = AutoBackend.__new__(AutoBackend)
            backend._nccl = mock.Mock(all_to_all_single=exchange)
            with mock.patch("torch.distributed.get_rank", return_value=rank):
                got = backend._ordered_fold_token_reduce_scatter(
                    inputs[rank], group, counts
                )
            expected = inputs[0][offsets[rank] : offsets[rank] + counts[rank]].clone()
            for other in group[1:]:
                expected = (
                    expected
                    + inputs[other][offsets[rank] : offsets[rank] + counts[rank]]
                )
            assert torch.equal(got, expected)


class TestModelVerificationGate:
    def _profile(self, envelopes):
        from tokenspeed.runtime.configs.model_config import configure_mla_attention
        from tokenspeed.runtime.configs.model_profile import ModelProfile

        return ModelProfile(
            configure_attention=configure_mla_attention,
            create_attention_config=None,
            cache_family="fixture_family",
            linear_attention=None,
            default_attention_backend=None,
            request_token_history=False,
            is_multimodal=False,
            tokenizer_kwargs={},
            attention_instances_per_layer=1,
            numerics_envelopes=frozenset(envelopes),
        )

    def test_auto_serves_every_model(self):
        from tokenspeed.runtime.configs.numerics import require_verified_numerics

        require_verified_numerics(
            "auto",
            model_profile=None,
            architecture="X",
            quantization="fp8",
            vocab_size=1000,
        )

    def test_rl_bitwise_requires_a_verified_unquantized_model(self):
        from tokenspeed.runtime.configs.numerics import (
            BLOCKWISE_VOCAB_BLOCK,
            require_verified_numerics,
        )

        with pytest.raises((ValueError), match=("has not been verified")):
            require_verified_numerics(
                "rl-bitwise",
                model_profile=None,
                architecture="X",
                quantization=None,
                vocab_size=BLOCKWISE_VOCAB_BLOCK,
            )
        with pytest.raises((ValueError), match=("has not been verified")):
            require_verified_numerics(
                "rl-bitwise",
                model_profile=self._profile({"auto"}),
                architecture="X",
                quantization=None,
                vocab_size=BLOCKWISE_VOCAB_BLOCK,
            )
        verified = self._profile({"auto", "rl-bitwise"})
        with pytest.raises((ValueError), match=("fp8-quantized")):
            require_verified_numerics(
                "rl-bitwise",
                model_profile=verified,
                architecture="X",
                quantization="fp8",
                vocab_size=BLOCKWISE_VOCAB_BLOCK,
            )
        require_verified_numerics(
            "rl-bitwise",
            model_profile=verified,
            architecture="X",
            quantization=None,
            vocab_size=4 * BLOCKWISE_VOCAB_BLOCK,
        )

    def test_rl_bitwise_needs_a_whole_number_of_blockwise_vocab_blocks(self):
        # The envelope folds --logprob-order blockwise, whose sum(exp) runs
        # over fixed vocab blocks; a model whose vocabulary cannot be cut into
        # them is refused at startup with that reason.
        from tokenspeed.runtime.configs.numerics import (
            BLOCKWISE_VOCAB_BLOCK,
            require_verified_numerics,
        )

        with pytest.raises((ValueError), match=("vocab_size 32000, not a multiple")):
            require_verified_numerics(
                "rl-bitwise",
                model_profile=self._profile({"auto", "rl-bitwise"}),
                architecture="X",
                quantization=None,
                vocab_size=32000,
            )
        assert (BLOCKWISE_VOCAB_BLOCK) == (32768)

    def test_profile_envelopes_are_validated(self):
        with pytest.raises((ValueError), match=("must include 'auto'")):
            self._profile({"rl-bitwise"})
        with pytest.raises((ValueError), match=("must include 'auto'")):
            self._profile({"auto", "bitwise"})
        with pytest.raises((ValueError), match=("must include 'auto'")):
            self._profile({"auto", "trainer-aligned"})
        assert isinstance((self._profile(["auto"]).numerics_envelopes), (frozenset))


class TestCanonicalGreedyTies:
    def test_sampled_greedy_rows_take_the_lowest_tied_id(self):
        import torch

        from tokenspeed.runtime.sampling.backends.flashinfer import (
            canonical_greedy_tokens,
        )

        logits = torch.zeros(3, 8)
        logits[:, 2] = logits[:, 5] = 4.0
        sampled = torch.tensor([5, 5, 7], dtype=torch.int32)
        top_ks = torch.tensor([1, 20, 1])
        out = canonical_greedy_tokens(logits, top_ks, sampled)
        # Greedy rows resolve the tie to id 2; the sampled row is untouched.
        assert (out.tolist()) == ([2, 5, 2])
        assert (out.dtype) == (torch.int32)

    def test_verified_greedy_rows_follow_the_exact_match_chain(self):
        import torch

        from tokenspeed.runtime.sampling.backends.flashinfer import (
            canonical_greedy_verify,
        )

        bs, n, vocab = 2, 3, 8
        logits = torch.zeros(bs * n, vocab)
        # Every position ties ids 2 and 5; the canonical argmax is 2.
        logits[:, 2] = logits[:, 5] = 1.0
        candidates = torch.tensor([[9, 2, 2], [9, 5, 2]], dtype=torch.int32)
        # Pretend the stochastic kernel accepted differently on both rows.
        predict = torch.full((bs * n,), 5, dtype=torch.int32)
        accept_index = torch.tensor([[0, -1, -1], [3, 4, 5]], dtype=torch.int32)
        accept_length = torch.tensor([0, 2], dtype=torch.int32)
        top_ks = torch.tensor([1, 1, 1, 50, 50, 50])
        canonical_greedy_verify(
            logits=logits,
            top_ks=top_ks,
            candidates=candidates,
            predict=predict,
            accept_index=accept_index,
            accept_length=accept_length,
        )
        # Row 0 (greedy): drafts 2, 2 both match argmax 2 -> two accepted.
        assert (accept_length.tolist()) == ([2, 2])
        assert (accept_index[0].tolist()) == ([0, 1, 2])
        assert (predict[:3].tolist()) == ([2, 2, 2])
        # Row 1 (sampling) keeps the stochastic kernel's outputs.
        assert (accept_index[1].tolist()) == ([3, 4, 5])
        assert (predict[3:].tolist()) == ([5, 5, 5])

    def test_verify_overlay_leaves_every_predict_slot_a_token_id(self):
        import torch

        if not torch.cuda.is_available():
            pytest.skip("the CUDA chain kernel writes a partial predict row")
        from tokenspeed.runtime.sampling.backends.flashinfer import (
            canonical_greedy_verify,
        )

        bs, n, vocab = 4, 4, 64
        logits = torch.randn(bs * n, vocab, device="cuda")
        candidates = torch.randint(0, vocab, (bs, n), dtype=torch.int32, device="cuda")
        # Sentinels where the stochastic kernel left slots it never reads.
        predict = torch.full((bs * n,), 10**6, dtype=torch.int32, device="cuda")
        accept_index = torch.full((bs, n), -1, dtype=torch.int32, device="cuda")
        accept_length = torch.zeros(bs, dtype=torch.int32, device="cuda")
        canonical_greedy_verify(
            logits=logits,
            top_ks=torch.ones(bs * n, dtype=torch.int32, device="cuda"),
            candidates=candidates,
            predict=predict,
            accept_index=accept_index,
            accept_length=accept_length,
        )
        # Every slot is gathered for logprobs, accepted or not.
        assert bool((predict < vocab).all())
        assert torch.equal(predict.view(bs, n), logits.argmax(-1).view(bs, n).int())


@pytest.fixture
def registered_envelope():
    from tokenspeed.runtime.plugins import ensure_loaded
    from tokenspeed.runtime.plugins.registry import (
        recording,
        register_numerics_envelope,
    )

    ensure_loaded()

    def resolve(args):
        args.disable_tf32 = True

    def validate(*, quantization, vocab_size):
        if quantization != "fp8":
            raise ValueError("fixture policy requires FP8")

    class Rollback(Exception):
        pass

    try:
        with recording():
            register_numerics_envelope(
                "fixture-bitwise", bitwise=True, resolve=resolve, validate=validate
            )
            yield "fixture-bitwise"
            raise Rollback
    except Rollback:
        pass


def test_registered_policy_uses_cli_and_its_own_resolver(registered_envelope):
    import argparse

    from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args = ServerArgs.from_cli_args(
        parser.parse_args(["--model", "x", "--numerics", registered_envelope])
    )
    assert args.numerics in BITWISE_ENVELOPES
    assert args.disable_tf32
    assert args.dsa_slot_order == "selection"
    assert args.logprob_order == "torch"
    assert not args.batch_invariant_collectives


def test_registered_policy_keeps_profile_gate_and_owns_storage_checks(
    registered_envelope,
):
    from tokenspeed.runtime.configs.numerics import require_verified_numerics

    arguments = dict(architecture="Fixture", quantization="fp8", vocab_size=32000)
    with pytest.raises(ValueError, match="has not been verified"):
        require_verified_numerics(registered_envelope, model_profile=None, **arguments)
    profile = TestModelVerificationGate()._profile({"auto", registered_envelope})
    require_verified_numerics(registered_envelope, model_profile=profile, **arguments)
    with pytest.raises(ValueError, match="requires FP8"):
        require_verified_numerics(
            registered_envelope,
            model_profile=profile,
            **{**arguments, "quantization": None},
        )


def test_failed_policy_registration_restores_imported_views():
    from tokenspeed.runtime.configs.numerics import (
        BITWISE_ENVELOPES,
        NUMERICS_ENVELOPES,
    )
    from tokenspeed.runtime.plugins import ensure_loaded
    from tokenspeed.runtime.plugins.registry import (
        recording,
        register_numerics_envelope,
    )

    ensure_loaded()
    before_names = list(NUMERICS_ENVELOPES)
    before_bitwise = set(BITWISE_ENVELOPES)

    def resolve(args):
        args.disable_tf32 = True

    def validate(*, quantization, vocab_size):
        if quantization != "fp8":
            raise ValueError("requires FP8")

    with pytest.raises(RuntimeError, match="registration failed"):
        with recording():
            register_numerics_envelope(
                "fixture-rollback", bitwise=True, resolve=resolve, validate=validate
            )
            assert "fixture-rollback" in NUMERICS_ENVELOPES
            assert "fixture-rollback" in BITWISE_ENVELOPES
            with pytest.raises(ValueError, match="already registered"):
                register_numerics_envelope(
                    "fixture-rollback", bitwise=True, resolve=resolve, validate=validate
                )
            raise RuntimeError("registration failed")
    assert NUMERICS_ENVELOPES == before_names
    assert BITWISE_ENVELOPES == before_bitwise
    with pytest.raises(ValueError, match="--numerics"):
        ServerArgs(model="x", numerics="fixture-rollback")


@pytest.mark.parametrize("numerics", ["auto", "rl-bitwise"])
@pytest.mark.parametrize(
    "order",
    ["blockwise", "blockwise-direct", "blockwise-16384", "blockwise-direct-16384"],
)
@pytest.mark.parametrize("entrypoint", ["constructor", "cli"])
def test_explicit_blockwise_order_is_preserved(numerics, order, entrypoint):
    from tokenspeed.runtime.utils.server_args import prepare_server_args

    if entrypoint == "cli":
        args = prepare_server_args(
            ["--model", "x", "--numerics", numerics, "--logprob-order", order]
        )
    else:
        args = ServerArgs(model="x", numerics=numerics, logprob_order=order)
    assert args.logprob_order == order


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))


@pytest.fixture
def model_numerics_policy(tmp_path):
    """Register a quantization-aware model; yield its path, config, and profile.

    Remove both model and policy registrations after each consuming test.
    """
    from torch import nn
    from transformers import LlamaConfig

    from tokenspeed.runtime.configs.model_config import configure_mla_attention
    from tokenspeed.runtime.configs.model_profile import ModelProfile
    from tokenspeed.runtime.configs.numerics import RLNumericsPolicy
    from tokenspeed.runtime.plugins import registry

    class PolicyModel(nn.Module):
        @classmethod
        def model_profile(cls, hf_config):
            return ModelProfile(
                configure_attention=configure_mla_attention,
                create_attention_config=None,
                cache_family="ordinary",
                linear_attention=None,
                default_attention_backend=None,
                request_token_history=False,
                is_multimodal=False,
                tokenizer_kwargs={},
                attention_instances_per_layer=1,
                numerics_envelopes=frozenset({"auto", "rl-bitwise"}),
            )

    def resolve(args):
        if args.kv_cache_dtype != "bfloat16":
            raise ValueError("The model's verified policy requires BF16 KV")
        args.logprob_order = "blockwise-direct"
        args._resolve_rl_bitwise()

    def validate(*, quantization, vocab_size, architecture):
        if quantization not in (None, "fp8") or vocab_size != 65536:
            raise ValueError(f"Unsupported checkpoint for {architecture}")

    def factory(config):
        if config.hidden_size != 128:
            raise ValueError("Unsupported model geometry")
        return RLNumericsPolicy(resolve=resolve, validate=validate)

    config = LlamaConfig(
        architectures=["PolicyModel"],
        hidden_size=128,
        num_attention_heads=4,
        num_hidden_layers=2,
        vocab_size=65536,
    )
    config.save_pretrained(tmp_path)
    with registry.recording() as record:
        registry.register_model(PolicyModel)
        registry.register_model_rl_numerics("PolicyModel", factory)
    try:
        yield tmp_path, config, PolicyModel.model_profile(config)
    finally:
        for undo in reversed(record.undo):
            undo()


class TestModelNumericsPolicy:
    def test_launch_uses_model_policy_before_common_validation(
        self, model_numerics_policy
    ):
        path, _, _ = model_numerics_policy
        args = ServerArgs(
            model=str(path),
            numerics="rl-bitwise",
            quantization="fp8",
            kv_cache_dtype="bfloat16",
            sampling_backend="greedy",
        )
        assert args.logprob_order == "blockwise-direct"
        assert args.disable_tf32 and args.disable_autotune
        assert args.batch_invariant_collectives
        assert args.sampling_stream == "per-request"

    def test_model_policy_rejects_unsupported_launch(self, model_numerics_policy):
        path, _, _ = model_numerics_policy
        with pytest.raises(ValueError, match="requires BF16 KV"):
            ServerArgs(
                model=str(path),
                numerics="rl-bitwise",
                kv_cache_dtype="fp8_e4m3",
                sampling_backend="greedy",
            )

    def test_auto_keeps_its_execution_choices(self, model_numerics_policy):
        path, _, _ = model_numerics_policy
        args = ServerArgs(model=str(path), numerics="auto", sampling_backend="greedy")
        assert args.logprob_order == "torch"
        assert not args.disable_autotune

    def test_checkpoint_overrides_reach_policy_selection(self, model_numerics_policy):
        path, _, _ = model_numerics_policy
        with pytest.raises(ValueError, match="Unsupported model geometry"):
            ServerArgs(
                model=str(path),
                numerics="rl-bitwise",
                sampling_backend="greedy",
                kv_cache_dtype="bfloat16",
                hf_overrides='{"hidden_size":256}',
            )

    @pytest.mark.parametrize("quantization", [None, "fp8"])
    def test_verified_model_can_validate_its_quantization(
        self, model_numerics_policy, quantization
    ):
        from tokenspeed.runtime.configs.numerics import require_verified_numerics

        _, config, profile = model_numerics_policy
        require_verified_numerics(
            "rl-bitwise",
            model_profile=profile,
            architecture="PolicyModel",
            quantization=quantization,
            vocab_size=config.vocab_size,
            hf_config=config,
        )

    def test_model_policy_does_not_bypass_profile_admission(
        self, model_numerics_policy
    ):
        from dataclasses import replace

        from tokenspeed.runtime.configs.numerics import require_verified_numerics

        _, config, profile = model_numerics_policy
        with pytest.raises(ValueError, match="has not been verified"):
            require_verified_numerics(
                "rl-bitwise",
                model_profile=replace(profile, numerics_envelopes=frozenset({"auto"})),
                architecture="PolicyModel",
                quantization="fp8",
                vocab_size=65536,
                hf_config=config,
            )

    @pytest.mark.parametrize(
        "quantization,vocab_size", [("int8", 65536), ("fp8", 32768)]
    )
    def test_target_and_draft_check_actual_checkpoint(
        self, model_numerics_policy, quantization, vocab_size
    ):
        from tokenspeed.runtime.configs.numerics import require_verified_numerics

        _, config, profile = model_numerics_policy
        with pytest.raises(ValueError, match="Unsupported checkpoint"):
            require_verified_numerics(
                "rl-bitwise",
                model_profile=profile,
                architecture="PolicyModel",
                quantization=quantization,
                vocab_size=vocab_size,
                hf_config=config,
            )

    def test_registered_policy_requires_checkpoint_context(self, model_numerics_policy):
        from tokenspeed.runtime.configs.numerics import require_verified_numerics

        _, _, profile = model_numerics_policy
        with pytest.raises(ValueError, match="needs its checkpoint config"):
            require_verified_numerics(
                "rl-bitwise",
                model_profile=profile,
                architecture="PolicyModel",
                quantization="fp8",
                vocab_size=65536,
            )

    def test_policy_follows_the_first_registered_model(self, model_numerics_policy):
        from torch import nn

        from tokenspeed.runtime.plugins import registry

        path, config, profile = model_numerics_policy

        class FirstModel(nn.Module):
            @classmethod
            def model_profile(cls, hf_config):
                return profile

        with registry.recording() as record:
            registry.register_model(FirstModel)
        try:
            config.architectures = ["FirstModel", "PolicyModel"]
            config.save_pretrained(path)
            args = ServerArgs(
                model=str(path),
                numerics="rl-bitwise",
                kv_cache_dtype="bfloat16",
                sampling_backend="greedy",
            )
            assert args.logprob_order == "blockwise"
        finally:
            for undo in reversed(record.undo):
                undo()

    def test_unregistered_checkpoint_uses_standard_policy(self, model_numerics_policy):
        path, config, _ = model_numerics_policy
        config.architectures = ["LlamaForCausalLM"]
        config.save_pretrained(path)
        args = ServerArgs(
            model=str(path),
            numerics="rl-bitwise",
            kv_cache_dtype="bfloat16",
            sampling_backend="greedy",
        )
        assert args.logprob_order == "blockwise"
        assert args.batch_invariant_collectives

    @pytest.mark.parametrize(
        "architecture,error",
        [
            (None, TypeError),
            (42, TypeError),
            ("", ValueError),
            (" ", ValueError),
            (" PolicyModel ", ValueError),
        ],
    )
    def test_registration_errors_describe_invalid_architecture(
        self, architecture, error
    ):
        from tokenspeed.runtime.configs.numerics import STANDARD_RL_NUMERICS
        from tokenspeed.runtime.plugins import registry

        with pytest.raises(error, match="architecture"):
            registry.register_model_rl_numerics(
                architecture, lambda config: STANDARD_RL_NUMERICS
            )

    def test_registration_requires_a_callable_factory(self):
        from tokenspeed.runtime.plugins import registry

        with pytest.raises(TypeError, match="factory must be callable"):
            registry.register_model_rl_numerics("NonCallablePolicyModel", None)

    def test_policy_registration_rolls_back_with_failed_plugin(
        self, model_numerics_policy
    ):
        from tokenspeed.runtime.configs.numerics import (
            STANDARD_RL_NUMERICS,
            RLNumericsPolicy,
            require_verified_numerics,
        )
        from tokenspeed.runtime.plugins import registry

        _, config, profile = model_numerics_policy

        def allow_checkpoint(*, quantization, vocab_size, architecture):
            if quantization != "fp8":
                raise ValueError("This fixture validates FP8")

        def policy(config):
            return RLNumericsPolicy(
                resolve=STANDARD_RL_NUMERICS.resolve, validate=allow_checkpoint
            )

        with pytest.raises(RuntimeError, match="plugin failed"):
            with registry.recording():
                registry.register_model_rl_numerics("FailedPolicyModel", policy)
                raise RuntimeError("plugin failed")
        with pytest.raises(ValueError, match="fp8-quantized"):
            require_verified_numerics(
                "rl-bitwise",
                model_profile=profile,
                architecture="FailedPolicyModel",
                quantization="fp8",
                vocab_size=65536,
                hf_config=config,
            )


class TestDraftForwardBatchInvariantFlag:
    """``--enable-draft-forward-batch-invariant`` is an opt-in for DFLASH."""

    @staticmethod
    def dflash(**overrides):
        """DFLASH drafting with the rejection sampling the flag is for."""
        options = dict(
            model="x",
            speculative_algorithm="DFLASH",
            speculative_draft_model_path="draft",
            sampling_backend="flashinfer",
            enable_speculative_sampling=True,
        )
        options.update(overrides)
        return ServerArgs(**options)

    def test_off_by_default_also_under_the_bitwise_envelope(self):
        import argparse

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        off = parser.parse_args(["--model", "x"])
        on = parser.parse_args(
            ["--model", "x", "--enable-draft-forward-batch-invariant"]
        )
        assert not off.enable_draft_forward_batch_invariant
        assert on.enable_draft_forward_batch_invariant
        # The envelope does not turn it on: the flag is the opt-in.
        envelope = ServerArgs(model="x", numerics="rl-bitwise")
        assert not envelope.enable_draft_forward_batch_invariant

    def test_a_speculative_algorithm_other_than_dflash_is_refused(self):
        with pytest.raises(
            ValueError, match="applies to --speculative-algorithm DFLASH"
        ):
            ServerArgs(model="x", enable_draft_forward_batch_invariant=True)

    def test_without_a_bitwise_envelope_it_is_refused(self):
        """The flag replaces two operators only. The draft's other GEMMs plan
        batch-invariantly under a bitwise envelope alone, so ``auto`` would
        start and still draft tokens that follow the co-batch."""
        with pytest.raises(ValueError, match="needs a bitwise numerics envelope"):
            self.dflash(enable_draft_forward_batch_invariant=True, numerics="auto")

    def test_sampled_proposals_are_required_on_a_drafting_role(self):
        base = dict(
            numerics="rl-bitwise",
            enable_draft_forward_batch_invariant=True,
        )
        with pytest.raises(ValueError, match="covers sampled draft"):
            self.dflash(
                **base, disaggregation_mode="decode", enable_speculative_sampling=False
            )
        self.dflash(
            **base, disaggregation_mode="decode", enable_speculative_sampling=True
        )
        # Prefill proposes candidate ids but never verifies a chain, and encode
        # never runs the draft, so a shared preset may carry the flag for both.
        self.dflash(
            **base, disaggregation_mode="prefill", enable_speculative_sampling=False
        )
        self.dflash(
            **base, disaggregation_mode="encode", enable_speculative_sampling=False
        )

    def test_under_the_bitwise_envelope_it_is_accepted(self):
        args = self.dflash(
            enable_draft_forward_batch_invariant=True, numerics="rl-bitwise"
        )
        assert args.enable_draft_forward_batch_invariant

    def test_the_flag_reaches_the_runtime_dict(self):
        from tokenspeed.runtime.utils.env import (
            global_server_args_dict,
            global_server_args_dict_update,
        )

        key = "enable_draft_forward_batch_invariant"
        previous = global_server_args_dict[key]
        try:
            global_server_args_dict_update(ServerArgs(model="x"))
            assert global_server_args_dict[key] is False
            global_server_args_dict_update(
                self.dflash(
                    enable_draft_forward_batch_invariant=True, numerics="rl-bitwise"
                )
            )
            assert global_server_args_dict[key] is True
        finally:
            global_server_args_dict[key] = previous
