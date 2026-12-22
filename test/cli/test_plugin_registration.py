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

"""One registration lifecycle exposes policies and reporters before execution."""

import os
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path
from textwrap import dedent

import pytest


@pytest.mark.parametrize("mode", ["model", "metrics", "failed", "disabled"])
def test_registration_is_complete_before_execution(tmp_path, mode):
    (tmp_path / "fixture_plugin.py").write_text(dedent("""        import os
        from dataclasses import dataclass
        from tokenspeed.runtime.configs.model_profile import ModelProfile
        from tokenspeed.runtime.plugins.registry import register_extra_server_args, register_model
        from tokenspeed_kernel.import_ref import ImportRef

        @dataclass(frozen=True)
        class Options:
            fixture_capacity: int = 4

        calls = 0

        def profile(config):
            return ModelProfile(
                configure_attention=lambda model, args: None,
                cache_family="fixture", linear_attention=None,
                default_attention_backend=None, request_token_history=False,
                is_multimodal=False, tokenizer_kwargs={}, attention_instances_per_layer=1,
                numerics_envelopes=frozenset({"auto"}), create_attention_config=None,
            )

        def register():
            global calls
            calls += 1
            register_extra_server_args("fixture", Options, validate=None)
            register_model(ImportRef("missing_execution_dependency_for_test", "Model"),
                           architectures=("FixtureModel",), profile_factory=profile)
            if os.environ["REGISTRATION_MODE"] == "failed":
                raise RuntimeError("failed activation")
    """))
    (tmp_path / "fixture_reporter.py").write_text(
        dedent(
            """        from tokenspeed.runtime.metrics.registry import register_metric_reporter

        class Sink:
            def __init__(self, config):
                self.scale = config["scale"]
                self.value = 0
            def emit(self, event):
                self.value += event.value * self.scale
            def close(self, timeout):
                pass

        def validate(config):
            if config["scale"] <= 0:
                raise ValueError("scale must be positive")
            return dict(config)

        def register():
            register_metric_reporter("fixture_reporter", validate=validate,
                                     create_sink=Sink, start_node=None, override=False)
    """
        )
    )
    distribution = tmp_path / "registration_fixture-1.0.dist-info"
    distribution.mkdir()
    (distribution / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: registration-fixture\nVersion: 1.0\n"
    )
    entries = "[tokenspeed.plugins]\nmodel = fixture_plugin:register\n"
    if mode != "model":
        entries += "metrics = fixture_reporter:register\n"
    (distribution / "entry_points.txt").write_text(entries)
    source = Path(__file__).resolve().parents[2]
    disabled = {entry.name for entry in entry_points(group="tokenspeed.plugins")}
    if mode == "disabled":
        disabled.add("model")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(tmp_path), str(source / "python"))),
        "REGISTRATION_MODE": mode,
        "FIXTURE_KERNEL_SOURCE": str(
            source / "tokenspeed-kernel/python/tokenspeed_kernel"
        ),
        "TOKENSPEED_DISABLE_PLUGINS": ",".join(sorted(disabled)),
    }
    driver = dedent("""        import argparse
        import os
        import sys
        from pathlib import Path
        from types import ModuleType

        import tokenspeed
        # Isolate unavailable device support while using the real reference,
        # registry, profile and argument implementations.
        kernel = ModuleType("tokenspeed_kernel")
        kernel.__path__ = [os.environ["FIXTURE_KERNEL_SOURCE"]]
        platform = ModuleType("tokenspeed_kernel.platform")
        platform.current_platform = object()
        kernel_plugins = ModuleType("tokenspeed_kernel.plugins")
        kernel_plugins.discover_plugins = lambda: None
        sys.modules.update({kernel.__name__: kernel, platform.__name__: platform,
                            kernel_plugins.__name__: kernel_plugins})
        configs = ModuleType("tokenspeed.runtime.configs")
        configs.__path__ = [str(Path(base) / "runtime/configs") for base in tokenspeed.__path__]
        sys.modules[configs.__name__] = configs

        from tokenspeed.runtime import plugins
        from tokenspeed.runtime.plugins.registry import registered_model, resolve_model_profile
        from tokenspeed.runtime.plugins.server_args import add_extra_server_args, collect_extra_server_args
        from tokenspeed.runtime.metrics.events import MetricEvent
        from tokenspeed.runtime.metrics.registry import get_metric_reporter
        from tokenspeed.runtime.metrics.relay import _reporter_entry_points

        plugins.ensure_loaded()
        plugins.ensure_loaded()
        mode = os.environ["REGISTRATION_MODE"]
        parser = argparse.ArgumentParser()
        add_extra_server_args(parser)
        args = parser.parse_args(["--extra-server-args", '{"fixture_capacity":8}'])
        if mode in ("failed", "disabled"):
            try:
                collect_extra_server_args(args)
            except ValueError:
                pass
            else:
                raise AssertionError("inactive plugin retained its argument declaration")
            assert resolve_model_profile(["FixtureModel"], None) is None
        else:
            assert collect_extra_server_args(args) == {"fixture_capacity": 8}
            profile = resolve_model_profile(["FixtureModel"], None)[1]
            assert profile.cache_family == "fixture"
            try:
                registered_model("FixtureModel").cls
            except ModuleNotFoundError as error:
                assert error.name == "missing_execution_dependency_for_test"
            else:
                raise AssertionError("missing execution dependency was accepted")
            import fixture_plugin
            assert fixture_plugin.calls == 1
        if mode != "model":
            reporter = get_metric_reporter("fixture_reporter")
            config = reporter.validate({"scale": 3})
            sink = reporter.create_sink(config)
            sink.emit(MetricEvent(timestamp_ns=1, metric="value", operation="observe", value=4, labels={}))
            assert sink.value == 12
            assert _reporter_entry_points({"fixture_reporter": config}) == ["fixture_reporter:register"]
        print("registration complete")
    """)
    result = subprocess.run(
        [sys.executable, "-c", driver],
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "registration complete"
