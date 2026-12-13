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

"""Runtime offload configuration stays separate from model-specific options."""

import argparse
import json
import os
import pickle
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

from tokenspeed.runtime.layers.attention.kv_cache.recipes.base import CacheRecipe
from tokenspeed.runtime.utils.server_args import ServerArgs

register_cuda_ci(est_time=10, suite="runtime-1gpu")


class TestKVOffloadArgsTest:
    def setup_method(self):
        self.options = dict(layers=[1, 3], hot_tokens=4096, host_gb=1.5, overlap=True)

    def args(self, options, *, overrides="{}"):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        argv = ["--model", "x", "--hf-overrides", overrides]
        if options is not None:
            argv.extend(["--kv-offload-config", options])
        with patch.object(ServerArgs, "__post_init__", return_value=None):
            args = ServerArgs.from_cli_args(parser.parse_args(argv))
        args.resolve_kv_offload()
        return args

    def test_cli_normalizes_once_and_preserves_worker_configuration(self):
        overrides = (
            '{"kv_offload_window_ring": true, "index_selection_deterministic": true}'
        )
        args = self.args(json.dumps(self.options), overrides=overrides)
        assert (args.kv_offload_config) == (self.options)
        assert (args.hf_overrides) == (overrides)
        assert (pickle.loads(pickle.dumps(args)).kv_offload_config) == (self.options)
        args.resolve_kv_offload()
        assert (args.kv_offload_config) == (self.options)

    def test_independent_host_groups_are_preserved(self):
        options = dict(self.options, independent_host_groups=True)
        assert self.args(json.dumps(options)).kv_offload_config == options

    def test_offloading_disables_snapshot_allocation_without_extra_flags(self):
        args = ServerArgs(
            model="x",
            disaggregation_mode="decode",
            enable_kvstore=False,
            kv_offload_config=self.options,
        )
        assert args.retraction_snapshot_pool_disabled
        assert (args.retraction_snapshot_host_gb) == (0)
        assert (args.retraction_snapshot_max_requests) == (0)

    def test_offloading_rejects_recovery_options_instead_of_ignoring_them(
        self, subtests
    ):
        for independent in (None, False):
            options = (
                self.options
                if independent is None
                else dict(self.options, independent_host_groups=independent)
            )
            for override in (
                dict(retraction_snapshot_host_gb=1),
                dict(retraction_snapshot_ratio=0.5),
                dict(retraction_snapshot_max_requests=2),
                dict(debug_force_retraction_interval=1),
            ):
                with subtests.test(independent=independent, override=override):
                    with pytest.raises((ValueError), match=("KV offloading")):
                        ServerArgs(
                            model="x",
                            disaggregation_mode="decode",
                            enable_kvstore=False,
                            kv_offload_config=options,
                            **override,
                        )

        args = ServerArgs(
            model="x",
            disaggregation_mode="decode",
            enable_kvstore=False,
            kv_offload_config=self.options,
            retraction_snapshot_ratio=0,
        )
        assert args.retraction_snapshot_pool_disabled

    def test_independent_host_groups_supports_gpu_only_snapshot_pool(self, subtests):
        independent = dict(self.options, independent_host_groups=True)

        # Default snapshot pool is enabled on decode and fused roles when Host L2 is disabled.
        for mode in ("decode", "null"):
            with subtests.test(mode=mode):
                args = ServerArgs(
                    model="x",
                    disaggregation_mode=mode,
                    disable_kvstore=True,
                    kv_offload_config=independent,
                )
                assert not args.retraction_snapshot_pool_disabled
                assert args.retraction_snapshot_max_requests > 0

        # Explicit snapshot sizing and forced-retraction overrides are accepted.
        for override in (
            dict(retraction_snapshot_ratio=0.5),
            dict(retraction_snapshot_host_gb=1.0),
            dict(retraction_snapshot_max_requests=4),
            dict(debug_force_retraction_interval=2),
        ):
            with subtests.test(override=override):
                args = ServerArgs(
                    model="x",
                    disaggregation_mode="decode",
                    disable_kvstore=True,
                    kv_offload_config=independent,
                    **override,
                )
                assert not args.retraction_snapshot_pool_disabled

        # Ratio 0 cleanly disables the snapshot pool.
        disabled = ServerArgs(
            model="x",
            disaggregation_mode="decode",
            disable_kvstore=True,
            kv_offload_config=independent,
            retraction_snapshot_ratio=0,
        )
        assert disabled.retraction_snapshot_pool_disabled

        # Prefill role never retracts and disables the snapshot pool cleanly.
        prefill = ServerArgs(
            model="x",
            disaggregation_mode="prefill",
            disable_kvstore=True,
            kv_offload_config=independent,
        )
        assert prefill.retraction_snapshot_pool_disabled
        assert prefill.retraction_snapshot_max_requests == 0

        # Host L2 cache (--disable-kvstore absent) is rejected fail-fast.
        with pytest.raises(ValueError, match="--disable-kvstore"):
            ServerArgs(
                model="x",
                disaggregation_mode="decode",
                kv_offload_config=independent,
            )

    def test_omission_disables_offload(self):
        assert (self.args(None).kv_offload_config) is None

    def test_invalid_deployment_options_are_rejected(self, subtests):
        invalid = [
            "{",
            "[]",
            "null",
            "{}",
            json.dumps(dict(self.options, window_ring=True)),
        ]
        for field, values in {
            "layers": [[], [1, 1], [-1], [True], "1", [[1]]],
            "hot_tokens": [0, 4095, True, "4096"],
            "host_gb": [0, -1, True, "1", float("nan"), float("inf")],
            "overlap": [1, "true", None],
            "independent_host_groups": [1, "true", None],
        }.items():
            invalid.extend(json.dumps(dict(self.options, **{field: v})) for v in values)
        for config in invalid:
            with subtests.test(config=config), pytest.raises((ValueError)):
                self.args(config)

    def test_legacy_source_never_overrides_runtime_configuration(self, subtests):
        legacy = json.dumps({"kv_offload": dict(self.options, window_ring=True)})
        for options in [None, json.dumps(self.options)]:
            with subtests.test(options=options):
                args = self.args(options, overrides=legacy)
                assert (args.kv_offload_config) == (
                    None if options is None else self.options
                )
                assert (args.hf_overrides) == (legacy)

    def test_unsupported_recipe_rejects_enabled_configuration(self):
        recipe = SimpleNamespace(
            server_args=SimpleNamespace(kv_offload_config=self.options)
        )
        with pytest.raises((ValueError), match=("does not support")):
            CacheRecipe.offload_policy(recipe)
        recipe.server_args.kv_offload_config = None
        assert (CacheRecipe.offload_policy(recipe)) is None

    def test_all_independent_host_arena_disables_default_snapshot_and_rejects_explicit(
        self, subtests
    ):
        from tokenspeed.runtime.execution.device import _retraction_pool_request

        independent = dict(self.options, independent_host_groups=True)
        all_host_contract = SimpleNamespace(
            group_specs=(SimpleNamespace(group_id="full_attention"),),
            independent_group_ids=("full_attention",),
        )
        mixed_contract = SimpleNamespace(
            group_specs=(
                SimpleNamespace(group_id="full_attention"),
                SimpleNamespace(group_id="dsa_index_k"),
            ),
            independent_group_ids=("full_attention",),
        )
        req_kwargs = dict(
            host_group_packing={},
            max_batch_size=8,
            max_resident_requests=8,
            max_context_len=1024,
            decode_input_tokens=1,
            overlap_schedule_depth=1,
        )

        # Default snapshot settings disable cleanly on an all-independent Host arena
        # (no device-resident KV groups exist to snapshot), while staying enabled on
        # a mixed arena with device-resident GPU groups.
        for mode in ("decode", "null"):
            with subtests.test(mode=mode):
                args = ServerArgs(
                    model="x",
                    disaggregation_mode=mode,
                    disable_kvstore=True,
                    kv_offload_config=independent,
                )
                assert not args._retraction_snapshot_explicit
                assert not pickle.loads(
                    pickle.dumps(args)
                )._retraction_snapshot_explicit

                disabled_req = _retraction_pool_request(
                    args, all_host_contract, **req_kwargs
                )
                assert disabled_req.disabled
                assert disabled_req.host_gb == 0.0
                assert disabled_req.ratio == 0.0
                assert disabled_req.max_retracted_requests == 0

                mixed_req = _retraction_pool_request(args, mixed_contract, **req_kwargs)
                assert not mixed_req.disabled

        # Explicit ratio=0 stays accepted and disabled on an all-independent Host arena.
        explicit_off = ServerArgs(
            model="x",
            disaggregation_mode="decode",
            disable_kvstore=True,
            kv_offload_config=independent,
            retraction_snapshot_ratio=0,
        )
        assert not explicit_off._retraction_snapshot_explicit
        assert _retraction_pool_request(
            explicit_off, all_host_contract, **req_kwargs
        ).disabled

        # Explicit snapshot overrides fail fast when no device-resident groups exist.
        for override in (
            dict(retraction_snapshot_host_gb=1.0),
            dict(retraction_snapshot_ratio=0.5),
            dict(retraction_snapshot_max_requests=4),
            dict(debug_force_retraction_interval=2),
        ):
            with subtests.test(override=override):
                args = ServerArgs(
                    model="x",
                    disaggregation_mode="decode",
                    disable_kvstore=True,
                    kv_offload_config=independent,
                    **override,
                )
                assert args._retraction_snapshot_explicit
                assert pickle.loads(pickle.dumps(args))._retraction_snapshot_explicit
                with pytest.raises(ValueError, match="independent Host-only"):
                    _retraction_pool_request(args, all_host_contract, **req_kwargs)

        # Prefill role never retracts and ignores snapshot overrides even on an
        # all-independent Host arena.
        prefill = ServerArgs(
            model="x",
            disaggregation_mode="prefill",
            disable_kvstore=True,
            kv_offload_config=independent,
            retraction_snapshot_ratio=0.5,
        )
        assert not prefill._retraction_snapshot_explicit
        assert _retraction_pool_request(
            prefill, all_host_contract, **req_kwargs
        ).disabled


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
