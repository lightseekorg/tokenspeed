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

    def test_offloading_enables_unified_retraction_snapshots_by_default(self):
        args = ServerArgs(
            model="x",
            disaggregation_mode="decode",
            enable_kvstore=False,
            kv_offload_config=self.options,
        )
        assert not args.retraction_snapshot_pool_disabled
        assert args.retraction_snapshot_host_gb == 0
        assert args.retraction_snapshot_max_requests > 0

    def test_offloading_supports_unified_retraction_and_rejects_separate_pool_sizing(
        self, subtests
    ):
        for enable_kvstore in (False, True):
            for independent in (False, True):
                opts = dict(self.options, independent_host_groups=independent)
                for override in (
                    dict(retraction_snapshot_host_gb=1),
                    dict(retraction_snapshot_ratio=0.5),
                ):
                    with subtests.test(
                        enable_kvstore=enable_kvstore,
                        independent=independent,
                        override=override,
                    ):
                        with pytest.raises(ValueError, match="unified Host pool"):
                            ServerArgs(
                                model="x",
                                disaggregation_mode="decode",
                                enable_kvstore=enable_kvstore,
                                disable_kvstore=not enable_kvstore,
                                kv_offload_config=opts,
                                **override,
                            )

        args_forced = ServerArgs(
            model="x",
            disaggregation_mode="decode",
            enable_kvstore=False,
            kv_offload_config=self.options,
            retraction_snapshot_max_requests=4,
            debug_force_retraction_interval=2,
        )
        assert args_forced.retraction_snapshot_max_requests == 4
        assert args_forced.debug_force_retraction_interval == 2

        args_disabled = ServerArgs(
            model="x",
            disaggregation_mode="decode",
            enable_kvstore=False,
            kv_offload_config=self.options,
            retraction_snapshot_ratio=0,
        )
        assert args_disabled.retraction_snapshot_pool_disabled

    def test_conflicting_kvstore_size_and_offload_host_gb_rejected(self):
        with pytest.raises(ValueError, match="Conflicting Host DRAM budgets"):
            ServerArgs(
                model="x",
                disaggregation_mode="decode",
                enable_kvstore=True,
                kvstore_size=8.0,
                kv_offload_config=self.options,
            )

    def test_decode_kvstore_size_without_host_gb_sizes_unified_pool(self):
        options_no_host_gb = {
            "layers": [7, 15, 23, 31],
            "hot_tokens": 4096,
            "overlap": True,
            "independent_host_groups": True,
        }
        args = ServerArgs(
            model="x",
            disaggregation_mode="decode",
            enable_kvstore=True,
            kvstore_size=16.0,
            kv_offload_config=options_no_host_gb,
        )
        expected_gib = 16.0 * 1e9 / float(1 << 30)
        assert args.kv_offload_config["host_gb"] == pytest.approx(expected_gib)
        assert args.enable_kvstore
        assert not args.retraction_snapshot_pool_disabled

        # Omitting both host_gb and --kvstore-size must fail fast.
        with pytest.raises(ValueError, match="requires 'host_gb'"):
            ServerArgs(
                model="x",
                disaggregation_mode="decode",
                enable_kvstore=True,
                kvstore_size=0.0,
                kv_offload_config=options_no_host_gb,
            )

    def test_decode_offload_with_enable_kvstore_and_host_gb_allowed(self):
        options = dict(self.options, independent_host_groups=True)
        args = ServerArgs(
            model="x",
            disaggregation_mode="decode",
            enable_kvstore=True,
            kvstore_size=0.0,
            kv_offload_config=options,
        )
        assert args.enable_kvstore
        assert args.kv_offload_config == options
        assert not args.retraction_snapshot_pool_disabled

    def test_async_retract_headroom_and_host_affinity_threshold_args_and_forwarding(
        self,
    ):
        from tokenspeed.runtime.engine import scheduler_utils
        from tokenspeed.runtime.engine.rank_setup import scheduler_config_from_args
        from tokenspeed.runtime.engine.scheduler_utils import SchedulerCacheGeometry

        # 1) CLI parsing & defaults (including --kvstore-io-backend default "kernel").
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        default_parsed = ServerArgs.from_cli_args(parser.parse_args(["--model", "x"]))
        assert default_parsed.async_retract_device_headroom_parents == 0
        assert default_parsed.host_affinity_threshold_pages == 32
        assert default_parsed.kvstore_io_backend == "kernel"

        cli_parsed = ServerArgs.from_cli_args(
            parser.parse_args(
                [
                    "--model",
                    "x",
                    "--async-retract-device-headroom-parents",
                    "4",
                    "--host-affinity-threshold-pages",
                    "16",
                ]
            )
        )
        assert cli_parsed.async_retract_device_headroom_parents == 4
        assert cli_parsed.host_affinity_threshold_pages == 16

        # 2) Validation rules on invalid values, disabled snapshots, and prefill role.
        with pytest.raises(ValueError, match="async-retract-device-headroom-parents"):
            ServerArgs(model="x", async_retract_device_headroom_parents=-1)
        with pytest.raises(ValueError, match="host-affinity-threshold-pages"):
            ServerArgs(model="x", host_affinity_threshold_pages=0)
        with pytest.raises(ValueError, match="retraction-snapshot-ratio 0"):
            ServerArgs(
                model="x",
                retraction_snapshot_ratio=0.0,
                async_retract_device_headroom_parents=2,
            )
        prefill_args = ServerArgs(
            model="x",
            disaggregation_mode="prefill",
            async_retract_device_headroom_parents=3,
        )
        assert prefill_args.async_retract_device_headroom_parents == 0

        # 3) End-to-end forwarding through rank_setup -> scheduler_utils -> SchedulerConfig.
        specs = SimpleNamespace(
            cache_geometry=SchedulerCacheGeometry(
                prefix_granularity=16,
                num_device_pages=33,
                num_usable_pages=32,
                token_capacity=512,
            ),
            cache_groups=(),
            cache_storage={},
            num_host_pages=65,
            num_snapshot_pages=1,
            host_group_packing=(1,),
            host_cache_block_bytes=(),
            max_retracted_requests=4,
            retraction_parent_reserve=2,
        )
        fwd_args = ServerArgs(
            model="x",
            enable_kvstore=True,
            async_retract_device_headroom_parents=4,
            host_affinity_threshold_pages=16,
        )
        cfg = scheduler_config_from_args(
            fwd_args,
            specs,
            storage_config=None,
            num_disk_pages=0,
            disk_config=None,
            max_scheduled_tokens=128,
            max_batch_size=8,
            max_resident_requests=8,
            decode_input_tokens=1,
            overlap_schedule_depth=0,
            enable_kv_cache_events=False,
            prefix_replay_tokens=0,
            peer_config=None,
            shared_l2_config=None,
        )
        if hasattr(cfg, "async_retract_device_headroom_parents"):
            assert cfg.async_retract_device_headroom_parents == 4
        if hasattr(cfg, "host_affinity_threshold_pages"):
            assert cfg.host_affinity_threshold_pages == 16

        # 4) Wheel-compatibility: an older SchedulerConfig lacking these attributes
        #    accepts defaults cleanly and rejects explicit non-default values.
        class _OldSchedulerConfig:
            __slots__ = (
                "num_device_pages",
                "max_scheduled_tokens",
                "max_kv_page_num",
                "max_batch_size",
                "max_resident_requests",
                "prefix_granularity",
                "num_host_pages",
                "num_snapshot_pages",
                "host_group_packing",
                "max_retracted_requests",
                "debug_force_retraction_interval",
                "debug_force_retraction_max_per_request",
                "storage_config",
                "enable_l3_storage",
                "num_disk_pages",
                "disk_config",
                "enable_kv_cache_events",
                "role",
                "decode_input_tokens",
                "overlap_schedule_depth",
                "disable_prefix_cache",
                "prefix_replay_tokens",
                "disable_l2_cache",
                "host_write_policy",
                "host_store_hold_max_plans",
                "host_store_hold_max_blocks",
                "enable_mixed_prefill_decode",
                "cache_groups",
            )

        common = dict(
            num_device_pages=33,
            max_scheduled_tokens=128,
            max_batch_size=8,
            max_resident_requests=8,
            prefix_granularity=16,
            num_host_pages=0,
            disable_l2_cache=True,
            enable_l3_storage=False,
            role="null",
            prefix_cache_evict_policy="lru",
            evict_host_tail_checkpoints_first=False,
            prefix_cache_gds_prefill_cost=None,
            prefix_cache_gds_disk_block_costs=(),
            num_snapshot_pages=1,
            host_group_packing=(),
            max_retracted_requests=0,
            storage_config=None,
            num_disk_pages=0,
            disk_config=None,
            host_write_policy="write_through",
            host_store_hold_max_plans=0,
            host_store_hold_max_blocks=0,
            prefill_decode_interval=0,
            prefill_decode_min_interval=0,
            max_consecutive_prefill_rounds=0,
            prefill_interval_min_decoding=0,
        )
        with patch.object(scheduler_utils, "SchedulerConfig", _OldSchedulerConfig):
            scheduler_utils.make_config(**common)
            with pytest.raises(
                ValueError, match="async_retract_device_headroom_parents"
            ):
                scheduler_utils.make_config(
                    **common, async_retract_device_headroom_parents=2
                )
            with pytest.raises(ValueError, match="host_affinity_threshold_pages"):
                scheduler_utils.make_config(**common, host_affinity_threshold_pages=16)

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

    def test_unified_host_pool_rejects_shared_l2_peer_prefix_l3_and_disk(
        self, subtests
    ):
        unified_opts = dict(self.options, independent_host_groups=True)
        incompatible = [
            (
                dict(
                    disable_kvstore=True,
                    shared_l2_config='{"endpoints": ["127.0.0.1:9100"]}',
                ),
                "--shared-l2-config",
            ),
            (
                dict(peer_prefix_port=9200, peer_prefix_landing_tier="host"),
                "--peer-prefix-port",
            ),
            (
                dict(kvstore_storage_backend="mooncake", enable_memory_saver=False),
                "--kvstore-storage-backend",
            ),
            (
                dict(
                    disk_tier_paths=["/tmp/ts_disk_cache"],
                    disk_tier_size_gb=10.0,
                    disk_tier_io="psync",
                    disk_tier_write_mbps=500,
                    kvstore_write_policy="write_back",
                ),
                "--disk-tier-paths",
            ),
        ]
        for extra_kwargs, expected_flag in incompatible:
            with subtests.test(flag=expected_flag):
                with pytest.raises(ValueError, match=expected_flag):
                    ServerArgs(
                        model="x",
                        disaggregation_mode="null",
                        kv_offload_config=unified_opts,
                        **extra_kwargs,
                    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
