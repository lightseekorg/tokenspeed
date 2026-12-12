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

from __future__ import annotations

import importlib
import importlib.metadata
import io
import sys
import warnings
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError

import pytest
import tokenspeed_kernel
import tokenspeed_kernel.plugins as plugins_mod
import torch
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement
from tokenspeed_kernel.plugins import (
    DISABLE_ENV_VAR,
    PluginInfo,
    disable_plugin,
    discover_plugins,
    list_plugins,
    reset_plugins,
)
from tokenspeed_kernel.plugins.cli import main as cli_main
from tokenspeed_kernel.registry import KernelRegistry, KernelSpec, register_kernel
from tokenspeed_kernel.selection import (
    KernelPlan,
    SelectionOracle,
    SelectionPolicy,
    SelectionStrategy,
    explain_selection,
    register_oracle,
    select_kernel,
    set_selection_policy,
)
from tokenspeed_kernel.signature import format_signature, format_signatures

# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def fresh_plugins(monkeypatch: pytest.MonkeyPatch):
    """Reset registry and plugin state before/after each test."""
    # Preserve the process-wide built-in registry for tests collected after
    # this module; monkeypatch restores it after this fixture tears down.
    monkeypatch.setattr(KernelRegistry, "_instance", None)
    reset_plugins()
    yield
    KernelRegistry.reset()
    reset_plugins()


class _FakeMetadata(dict):
    def get(self, key, default=None):
        return super().get(key, default)


class _FakeDist:
    def __init__(self, name: str, version: str) -> None:
        self.name = name
        self.version = version
        self.metadata = _FakeMetadata({"Name": name})


class _FakeEntryPoint:
    """Minimal stand-in for importlib.metadata.EntryPoint."""

    def __init__(
        self,
        name: str,
        register_fn: Callable[[], None],
        *,
        package: str = "fake-plugin",
        version: str = "0.0.1",
    ) -> None:
        self.name = name
        self.group = plugins_mod.ENTRY_POINT_GROUP
        self.value = f"{package}:register"
        self._fn = register_fn
        self.dist = _FakeDist(package, version)

    def load(self) -> Callable[[], None]:
        return self._fn


@pytest.fixture
def patch_entry_points(monkeypatch):
    """Helper to replace the entry-point lookup with a fixed list."""

    def _apply(eps: list[_FakeEntryPoint]) -> None:
        monkeypatch.setattr(plugins_mod, "_entry_points", lambda group: list(eps))

    return _apply


def _make_register(
    name: str,
    *,
    family: str = "gemm",
    mode: str = "mm",
    solution: str | None = None,
    priority: int = 12,
    storage_dtypes=None,
    capability: CapabilityRequirement | None = None,
    traits=None,
    signatures=None,
    features=None,
) -> Callable[[], None]:
    sol = solution or name

    def register():
        @register_kernel(
            family,
            mode,
            name=name,
            solution=sol,
            signatures=(
                signatures
                if signatures is not None
                else format_signatures(
                    ("a", "b"), "dense", storage_dtypes or {torch.bfloat16}
                )
            ),
            priority=priority,
            capability=capability,
            traits=traits,
            features=features,
        )
        def impl(*args, **kwargs):
            return name

        return impl

    return register


# ---------------------------------------------------------------------------
# Public API surface
# ---------------------------------------------------------------------------


class TestPluginInfo:
    def test_frozen(self):
        info = PluginInfo(name="x", package="pkg", version="1.0", num_kernels=0)
        with pytest.raises(FrozenInstanceError):
            info.name = "y"

    def test_default_kernel_names(self):
        info = PluginInfo(name="x", package="pkg", version="1.0", num_kernels=0)
        assert info.kernel_names == ()


class TestExplicitRegistration:
    """The decorator path is what plugins use; test it works standalone."""

    def test_register_kernel_decorator(self, fresh_plugins):
        @register_kernel(
            "gemm",
            "mm",
            solution="manual",
            signatures=format_signatures(("a", "b"), "dense", {torch.bfloat16}),
        )
        def impl(a, b):
            return a @ b

        spec = KernelRegistry.get().get_by_name("manual_gemm_mm")
        assert spec is not None
        assert spec.priority == 10  # default
        assert KernelRegistry.get().get_impl("manual_gemm_mm") is impl


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


class TestDiscovery:
    def test_registration_without_module_metadata(
        self, fresh_plugins, patch_entry_points
    ):
        def register():
            exec(
                "register_kernel('test', 'direct', name='dynamic', "
                "solution='dynamic', signatures=signatures)(impl)",
                {
                    "register_kernel": register_kernel,
                    "signatures": {format_signature()},
                    "impl": lambda: "dynamic",
                },
            )

        patch_entry_points([_FakeEntryPoint("dynamic", register)])
        info = discover_plugins()[0]
        assert info.kernel_names == ("dynamic",)
        assert info.num_kernels == 1
        assert KernelRegistry.get().get_impl("dynamic")() == "dynamic"

    @pytest.mark.parametrize("import_during_load", [True, False])
    def test_lazy_builtins_are_not_owned_by_plugin(
        self,
        fresh_plugins,
        patch_entry_points,
        monkeypatch,
        tmp_path,
        import_during_load,
    ):
        import tokenspeed_kernel

        core_name = "tokenspeed_kernel._test_lazy_core"
        plugin_name = "test_lazy_kernel_plugin"
        (tmp_path / "_test_lazy_core.py").write_text(
            "from tokenspeed_kernel.registry import register_kernel\n"
            "from tokenspeed_kernel.signature import format_signature\n"
            "@register_kernel('test', 'core', name='core_first', solution='core', "
            "signatures={format_signature()}, priority=12)\n"
            "def core_impl(): return 'core'\n"
            "register_kernel('test', 'core', name='core_second', solution='core', "
            "signatures={format_signature()}, priority=12)(core_impl)\n"
        )
        core_import = f"from {core_name} import core_impl\n"
        (tmp_path / f"{plugin_name}.py").write_text(
            "from tokenspeed_kernel.registry import register_kernel\n"
            "from tokenspeed_kernel.signature import format_signature\n"
            + (core_import if import_during_load else "")
            + "def register():\n"
            + ("" if import_during_load else f"    {core_import}")
            + "    register_kernel('test', 'plugin', name='plugin_reuse', "
            "solution='plugin', signatures={format_signature()}, priority=12)(core_impl)\n"
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.setattr(
            tokenspeed_kernel, "__path__", [*tokenspeed_kernel.__path__, str(tmp_path)]
        )
        patch_entry_points(
            [
                importlib.metadata.EntryPoint(
                    name="lazy",
                    value=f"{plugin_name}:register",
                    group=plugins_mod.ENTRY_POINT_GROUP,
                )
            ]
        )
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                loaded = discover_plugins()
            assert not caught
            assert loaded[0].kernel_names == ("plugin_reuse",)
            assert loaded[0].num_kernels == 1
            registry = KernelRegistry.get()
            assert registry.get_impl("core_first")() == "core"
            assert registry.get_impl("core_second")() == "core"
            assert registry.get_impl("plugin_reuse") is registry.get_impl("core_first")
        finally:
            sys.modules.pop(core_name, None)
            sys.modules.pop(plugin_name, None)
            vars(tokenspeed_kernel).pop("_test_lazy_core", None)

    def test_discover_no_plugins(self, fresh_plugins, patch_entry_points):
        patch_entry_points([])
        loaded = discover_plugins()
        assert loaded == []
        assert list_plugins() == []

    def test_discover_loads_kernels(self, fresh_plugins, patch_entry_points):
        patch_entry_points(
            [
                _FakeEntryPoint(
                    "alpha",
                    _make_register("alpha_kernel"),
                    package="alpha-plugin",
                    version="1.2.3",
                ),
            ]
        )
        loaded = discover_plugins()
        assert len(loaded) == 1
        info = loaded[0]
        assert info.name == "alpha"
        assert info.package == "alpha-plugin"
        assert info.version == "1.2.3"
        assert info.num_kernels == 1
        assert info.kernel_names == ("alpha_kernel",)
        assert KernelRegistry.get().get_by_name("alpha_kernel") is not None

    def test_discover_alphabetical_order(self, fresh_plugins, patch_entry_points):
        order: list[str] = []

        def make(name):
            def register():
                order.append(name)

                @register_kernel(
                    "gemm",
                    "mm",
                    name=f"k_{name}",
                    solution=name,
                    signatures=format_signatures(("a", "b"), "dense", {torch.bfloat16}),
                )
                def impl():
                    return name

            return register

        # Provide entry points in non-alphabetical order; discovery should
        # sort them so loading is deterministic.
        patch_entry_points(
            [
                _FakeEntryPoint("zeta", make("zeta")),
                _FakeEntryPoint("alpha", make("alpha")),
                _FakeEntryPoint("mu", make("mu")),
            ]
        )
        discover_plugins()
        assert order == ["alpha", "mu", "zeta"]

    def test_discover_skips_already_loaded(self, fresh_plugins, patch_entry_points):
        calls = {"n": 0}

        def register():
            calls["n"] += 1

            @register_kernel(
                "gemm",
                "mm",
                name="once_kernel",
                solution="once",
                signatures=format_signatures(("a", "b"), "dense", {torch.bfloat16}),
            )
            def impl():
                return None

        patch_entry_points([_FakeEntryPoint("once", register)])
        discover_plugins()
        discover_plugins()
        assert calls["n"] == 1

    def test_discover_force_reloads(self, fresh_plugins, patch_entry_points):
        calls = {"n": 0}

        def register():
            calls["n"] += 1

            @register_kernel(
                "gemm",
                "mm",
                name="force_kernel",
                solution="force",
                signatures=format_signatures(("a", "b"), "dense", {torch.bfloat16}),
            )
            def impl():
                return None

        patch_entry_points([_FakeEntryPoint("force", register)])
        discover_plugins()
        KernelRegistry.reset()  # simulate registry reset
        discover_plugins(force=True)
        assert calls["n"] == 2
        assert KernelRegistry.get().get_by_name("force_kernel") is not None


class TestOverride:
    def test_higher_priority_plugin_wins(self, fresh_plugins, patch_entry_points):
        # Built-in style kernel registered before plugin discovery.
        @register_kernel(
            "gemm",
            "mm",
            name="builtin_gemm",
            solution="builtin",
            signatures=format_signatures(("a", "b"), "dense", {torch.bfloat16}),
            priority=10,
        )
        def builtin(a, b):
            return "builtin"

        patch_entry_points(
            [
                _FakeEntryPoint(
                    "vendor",
                    _make_register("vendor_gemm", priority=19),
                ),
            ]
        )
        discover_plugins()

        specs = KernelRegistry.get().get_for_operator("gemm", "mm")
        # Priority-sorted descending: vendor first.
        assert specs[0].name == "vendor_gemm"
        assert specs[0].priority == 19


# ---------------------------------------------------------------------------
# Isolation, disabling
# ---------------------------------------------------------------------------


class TestIsolation:
    def test_failing_plugin_does_not_break_others(
        self, fresh_plugins, patch_entry_points
    ):
        def boom():
            raise RuntimeError("import failed")

        patch_entry_points(
            [
                _FakeEntryPoint("broken", boom),
                _FakeEntryPoint("good", _make_register("good_kernel")),
            ]
        )

        with pytest.warns(UserWarning, match="Failed to load kernel plugin 'broken'"):
            loaded = discover_plugins()

        assert {info.name for info in loaded} == {"good"}
        assert KernelRegistry.get().get_by_name("good_kernel") is not None
        assert KernelRegistry.get().get_by_name("broken") is None


class TestDisable:
    def test_disable_via_api(self, fresh_plugins, patch_entry_points):
        patch_entry_points(
            [
                _FakeEntryPoint("a", _make_register("a_kernel")),
                _FakeEntryPoint("b", _make_register("b_kernel")),
            ]
        )
        disable_plugin("a")
        loaded = discover_plugins()
        assert {info.name for info in loaded} == {"b"}
        assert KernelRegistry.get().get_by_name("a_kernel") is None
        assert KernelRegistry.get().get_by_name("b_kernel") is not None

    def test_disable_via_env(self, fresh_plugins, patch_entry_points, monkeypatch):
        monkeypatch.setenv(DISABLE_ENV_VAR, "a, c")  # whitespace, multi
        patch_entry_points(
            [
                _FakeEntryPoint("a", _make_register("a_kernel")),
                _FakeEntryPoint("b", _make_register("b_kernel")),
                _FakeEntryPoint("c", _make_register("c_kernel")),
            ]
        )
        loaded = discover_plugins()
        assert {info.name for info in loaded} == {"b"}


# ---------------------------------------------------------------------------
# Priority collision warning
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("fresh_registry", "fresh_plugins")
class TestSelectionTie:
    signature = next(iter(format_signatures(("a", "b"), "dense", {torch.bfloat16})))

    def test_tie_logs_once_and_preserves_both_selection_rules(
        self, patch_entry_points, h100_platform, caplog
    ):
        def register():
            _make_register("z_first")()
            _make_register("a_second")()

        patch_entry_points([_FakeEntryPoint("plugin", register)])
        discover_plugins()
        assert not caplog.records
        assert [
            s.name for s in KernelRegistry.get().get_for_operator("gemm", "mm")
        ] == ["z_first", "a_second"]

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            first = select_kernel("gemm", "mm", self.signature, platform=h100_platform)
        again = select_kernel("gemm", "mm", self.signature, platform=h100_platform)
        assert first is again
        assert first.name == "z_first"
        assert first() == "z_first"
        assert len(caplog.records) == 1
        message = caplog.records[0].getMessage()
        assert "Kernel selection tie for gemm.mm" in message
        assert "z_first" in message and "a_second" in message
        assert "plugin (fake-plugin)" in message
        assert f"module={__name__}" in message
        assert "ora=10 pri=12" in message
        assert "Selected 'z_first' by registration order" in message
        assert h100_platform.device_name in message
        assert f"{h100_platform.vendor} {h100_platform.arch}" in message

        planned = KernelPlan.select(
            "gemm",
            "mm",
            self.signature,
            features=frozenset(),
            static_traits={},
            variable_traits=frozenset(),
            declared_traits=frozenset(),
            solution=None,
            ignore_layout=False,
            platform=h100_platform,
        )
        assert planned.kernel.name == "a_second"
        assert planned.kernel() == "a_second"
        assert len(caplog.records) == 1
        explanation = explain_selection(
            "gemm", "mm", self.signature, platform=h100_platform
        )
        assert "z_first  [SELECTED]" in explanation
        assert f"registration: {__name__}" in explanation
        assert len(caplog.records) == 1

        KernelRegistry.get().clear_cache()
        assert (
            select_kernel("gemm", "mm", self.signature, platform=h100_platform).name
            == "z_first"
        )
        assert len(caplog.records) == 2

    @pytest.mark.parametrize(
        "left,right,traits",
        [
            ({"capability": CapabilityRequirement(vendors=frozenset({"amd"}))}, {}, {}),
            (
                {
                    "capability": CapabilityRequirement(
                        min_arch_version=ArchVersion(10, 0)
                    )
                },
                {},
                {},
            ),
            ({"storage_dtypes": {torch.float16}}, {}, {}),
            (
                {"traits": {"m": frozenset({16})}},
                {"traits": {"m": frozenset({32})}},
                {"m": 32},
            ),
            (
                {"traits": {"tokens_max": frozenset({256})}},
                {"traits": {"tokens_min": frozenset({2560})}},
                {"tokens": 2560},
            ),
            (
                {"traits": {"hidden_alignment": frozenset({128})}},
                {"traits": {"hidden_alignment": frozenset({32})}},
                {"hidden": 96},
            ),
        ],
        ids=["vendor", "arch", "format", "exact-shape", "bounds", "alignment"],
    )
    def test_only_actual_candidates_compete(
        self, patch_entry_points, h100_platform, caplog, left, right, traits
    ):
        _make_register("existing", **left)()
        patch_entry_points(
            [_FakeEntryPoint("plugin", _make_register("plugin_kernel", **right))]
        )
        discover_plugins()
        result = select_kernel(
            "gemm", "mm", self.signature, platform=h100_platform, traits=traits
        )
        assert result() == "plugin_kernel"
        assert not caplog.records

    @pytest.mark.parametrize("winner_is_plugin", [True, False])
    def test_oracle_breaks_priority_tie_without_extra_evaluation(
        self, patch_entry_points, h100_platform, caplog, winner_is_plugin
    ):
        class PreferKernel(SelectionOracle):
            def __init__(self, name):
                self.name = name
                self.evaluated = []

            def adjust(self, spec, platform, traits):
                self.evaluated.append(spec.name)
                return 15 if spec.name == self.name else 10

        _make_register("existing")()
        patch_entry_points([_FakeEntryPoint("plugin", _make_register("plugin_kernel"))])
        discover_plugins()
        preferred = "plugin_kernel" if winner_is_plugin else "existing"
        oracle = PreferKernel(preferred)
        register_oracle("gemm", oracle)
        result = select_kernel("gemm", "mm", self.signature, platform=h100_platform)
        assert result() == preferred
        assert oracle.evaluated == ["existing", "plugin_kernel"]
        assert not caplog.records

    def test_lower_ranked_plugin_tie_is_silent(
        self, patch_entry_points, h100_platform, caplog
    ):
        _make_register("winner", priority=14)()
        _make_register("lower")()
        patch_entry_points([_FakeEntryPoint("plugin", _make_register("plugin_kernel"))])
        discover_plugins()
        assert (
            select_kernel("gemm", "mm", self.signature, platform=h100_platform)()
            == "winner"
        )
        assert not caplog.records

    def test_binding_new_winner_does_not_report_superseded_tie(
        self, patch_entry_points, h100_platform, caplog
    ):
        def register():
            @register_kernel(
                "gemm",
                "mm",
                name="first",
                solution="first",
                signatures={self.signature},
                priority=12,
                prepare_implementation=_make_register("preferred", priority=19),
            )
            def first():
                return "first"

            _make_register("second")()

        patch_entry_points([_FakeEntryPoint("plugin", register)])
        discover_plugins()
        selected = select_kernel("gemm", "mm", self.signature, platform=h100_platform)
        assert selected() == "preferred"
        assert not caplog.records

    def test_required_features_filter_before_tie(
        self, patch_entry_points, h100_platform, caplog
    ):
        _make_register("invariant", features={"batch_invariant"})()
        patch_entry_points([_FakeEntryPoint("plugin", _make_register("plugin_kernel"))])
        discover_plugins()
        selected = select_kernel(
            "gemm",
            "mm",
            self.signature,
            features=frozenset({"batch_invariant"}),
            platform=h100_platform,
        )
        assert selected() == "invariant"
        assert not caplog.records

    def test_explicit_solution_filters_before_tie(
        self, patch_entry_points, h100_platform, caplog
    ):
        _make_register("existing")()
        patch_entry_points([_FakeEntryPoint("plugin", _make_register("plugin_kernel"))])
        discover_plugins()
        selected = select_kernel(
            "gemm",
            "mm",
            self.signature,
            solution="plugin_kernel",
            platform=h100_platform,
        )
        assert selected() == "plugin_kernel"
        assert not caplog.records

    def test_predicate_runs_only_during_existing_filtering(
        self, patch_entry_points, h100_platform, caplog
    ):
        evaluated = []

        def accepts(traits):
            evaluated.append(traits["m"])
            return traits["m"] == 32

        _make_register("existing", traits={"problem_filter": frozenset({accepts})})()
        patch_entry_points([_FakeEntryPoint("plugin", _make_register("plugin_kernel"))])
        discover_plugins()
        assert evaluated == []
        result = select_kernel(
            "gemm", "mm", self.signature, platform=h100_platform, traits={"m": 32}
        )
        assert result() == "existing"
        assert evaluated == [32]
        assert len(caplog.records) == 1

    def test_direct_registration_keeps_unknown_source_and_participates(
        self, patch_entry_points, h100_platform, caplog
    ):
        _make_register("existing")()

        def register():
            KernelRegistry.get().register(
                KernelSpec(
                    name="direct",
                    family="gemm",
                    mode="mm",
                    solution="direct",
                    format_signatures=frozenset({self.signature}),
                    priority=12,
                ),
                lambda: "direct",
            )

        patch_entry_points([_FakeEntryPoint("plugin", register)])
        info = discover_plugins()[0]
        assert info.kernel_names == ("direct",) and info.num_kernels == 1
        assert (
            select_kernel("gemm", "mm", self.signature, platform=h100_platform)()
            == "existing"
        )
        assert len(caplog.records) == 1
        assert "module=unknown" in caplog.text

    def test_host_only_ties_stay_silent(self, h100_platform, caplog):
        _make_register("first")()
        _make_register("second")()
        assert (
            select_kernel("gemm", "mm", self.signature, platform=h100_platform)()
            == "first"
        )
        assert not caplog.records

    def test_explicit_override_is_silent(
        self, patch_entry_points, h100_platform, caplog
    ):
        _make_register("existing")()
        patch_entry_points([_FakeEntryPoint("plugin", _make_register("plugin_kernel"))])
        discover_plugins()
        assert (
            select_kernel(
                "gemm",
                "mm",
                self.signature,
                platform=h100_platform,
                override="plugin_kernel",
            )()
            == "plugin_kernel"
        )
        assert not caplog.records

    def test_plan_tie_is_silent(self, patch_entry_points, h100_platform, caplog):
        _make_register("z_existing")()
        patch_entry_points([_FakeEntryPoint("plugin", _make_register("a_plugin"))])
        discover_plugins()
        plan = KernelPlan.select(
            "gemm",
            "mm",
            self.signature,
            features=frozenset(),
            static_traits={},
            variable_traits=frozenset(),
            declared_traits=frozenset(),
            solution=None,
            ignore_layout=False,
            platform=h100_platform,
        )
        assert plan.kernel() == "a_plugin"
        assert not caplog.records

    def test_autotune_tie_is_silent(self, patch_entry_points, h100_platform, caplog):
        _make_register("existing")()
        patch_entry_points([_FakeEntryPoint("plugin", _make_register("plugin_kernel"))])
        discover_plugins()
        set_selection_policy(
            SelectionPolicy(default_strategy=SelectionStrategy.AUTOTUNE)
        )
        try:
            assert (
                select_kernel("gemm", "mm", self.signature, platform=h100_platform)()
                == "existing"
            )
            assert not caplog.records
        finally:
            set_selection_policy(SelectionPolicy())

    def test_malformed_traits_do_not_break_discovery(self, patch_entry_points):
        _make_register("existing", traits={"m_min": 5})()
        patch_entry_points([_FakeEntryPoint("plugin", _make_register("plugin_kernel"))])
        assert discover_plugins()[0].kernel_names == ("plugin_kernel",)
        assert KernelRegistry.get().get_impl("plugin_kernel")() == "plugin_kernel"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestCli:
    def test_list_empty(self, fresh_plugins, patch_entry_points):
        # Patch with [] so the CLI's discover call ignores any real plugins
        # that happen to be installed in the test environment.
        patch_entry_points([])
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["list"])
        assert rc == 0
        assert "No kernel plugins" in buf.getvalue()

    def test_list_with_plugins(self, fresh_plugins, patch_entry_points):
        patch_entry_points(
            [
                _FakeEntryPoint(
                    "alpha",
                    _make_register("alpha_kernel"),
                    version="1.2.3",
                ),
            ]
        )
        discover_plugins()

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["list"])
        out = buf.getvalue()
        assert rc == 0
        assert "alpha" in out
        assert "1.2.3" in out
        assert "alpha_kernel" in out

    def test_info_unknown(self, fresh_plugins, patch_entry_points):
        patch_entry_points([])
        err = io.StringIO()
        with redirect_stderr(err):
            rc = cli_main(["info", "nope"])
        assert rc == 1
        assert "not loaded" in err.getvalue()

    def test_info_known(self, fresh_plugins, patch_entry_points):
        patch_entry_points(
            [
                _FakeEntryPoint(
                    "alpha",
                    _make_register("alpha_kernel", priority=15),
                    version="2.0",
                ),
            ]
        )
        discover_plugins()

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["info", "alpha"])
        out = buf.getvalue()
        assert rc == 0
        assert "alpha_kernel" in out
        assert "gemm.mm" in out
        assert "priority=15" in out

    def test_cli_discovers_plugins(self, fresh_plugins, patch_entry_points):
        # Loading is explicit, but `python -m tokenspeed_kernel.plugins`
        # should still see installed plugins without the caller invoking
        # discover_plugins() first.
        patch_entry_points([_FakeEntryPoint("auto", _make_register("auto_kernel"))])
        # No discover_plugins() here — the CLI itself must drive discovery.
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["list"])
        out = buf.getvalue()
        assert rc == 0
        assert "auto" in out
        assert "auto_kernel" in out


def test_failed_activation_restores_existing_implementation(
    fresh_plugins, patch_entry_points
):
    registry = KernelRegistry.get()
    original = KernelSpec(name="stable", family="fixture", mode="run")
    registry.register(original, lambda value: value + 3)

    def broken():
        registry.register(original, lambda value: value * 100)
        registry.register(
            KernelSpec(name="partial", family="fixture", mode="run"),
            ImportRef("missing_fixture_execution", "run"),
        )
        raise RuntimeError("registration failed")

    patch_entry_points([_FakeEntryPoint("broken", broken)])
    with pytest.warns(UserWarning, match="Failed to load kernel plugin"):
        assert discover_plugins() == []
    assert registry.get_impl("stable")(4) == 7
    assert registry.get_impl("partial") is None


def test_discovery_does_not_probe_execution_availability(
    fresh_plugins, patch_entry_points
):
    def register():
        registry = KernelRegistry.get()
        registry.register(
            KernelSpec(
                name="optional",
                family="fixture",
                mode="run",
                availability=ImportRef("missing_fixture_device_probe", "available"),
            ),
            ImportRef("missing_fixture_execution", "run"),
        )

    patch_entry_points([_FakeEntryPoint("optional", register)])
    assert len(discover_plugins()) == 1
    with pytest.raises(ModuleNotFoundError, match="missing_fixture_device_probe"):
        KernelRegistry.get().get_for_operator("fixture", "run")


@pytest.mark.parametrize(
    "register_on_import", [False, True], ids=["explicit", "side-effect"]
)
@pytest.mark.parametrize("builtin", [False, True], ids=["shared", "builtin"])
@pytest.mark.parametrize("import_at_load", [False, True], ids=["register", "load"])
def test_failed_plugin_preserves_first_imported_dependency(
    fresh_plugins, tmp_path, monkeypatch, builtin, import_at_load, register_on_import
):
    # Real entry-point metadata and import side effects reproduce the cached-
    # module case: importing the dependency again cannot repeat its registration.
    for entry in importlib.metadata.entry_points(group=plugins_mod.ENTRY_POINT_GROUP):
        disable_plugin(entry.name)
    monkeypatch.syspath_prepend(str(tmp_path))
    if builtin:
        monkeypatch.setattr(
            tokenspeed_kernel, "__path__", [*tokenspeed_kernel.__path__, str(tmp_path)]
        )
    dependency = (
        "tokenspeed_kernel.activation_dependency"
        if builtin
        else "activation_dependency"
    )
    (tmp_path / "activation_dependency.py").write_text(f"""
from tokenspeed_kernel.registry import register_kernel

def register():
    @register_kernel("fixture", "dependency", name="imported_dependency", solution="base", signatures=())
    def implementation(value):
        return value + 7

{"register()" if register_on_import else ""}
""")
    dependency_import = f"import {dependency}"
    (tmp_path / "activation_fixture.py").write_text(f"""
from tokenspeed_kernel.registry import register_kernel
{dependency_import if import_at_load else ""}

def register():
    register_kernel("fixture", "dependency", name="imported_dependency", solution="override", signatures=())(lambda value: value * 100)
    register_kernel("fixture", "partial", name="partial_plugin_kernel", solution="fixture", signatures=())(lambda value: value)
    {dependency_import if not import_at_load else ""}
    {f"{dependency}.register()" if not register_on_import else ""}
    raise RuntimeError("activation fixture failed")
""")
    distribution = tmp_path / "activation_fixture-1.0.dist-info"
    distribution.mkdir()
    (distribution / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: activation-fixture\nVersion: 1.0\n"
    )
    (distribution / "entry_points.txt").write_text(
        "[tokenspeed_kernel.plugins]\nactivation_fixture = activation_fixture:register\n"
    )
    try:
        with pytest.warns(UserWarning, match="activation fixture failed"):
            assert discover_plugins() == []
        module = importlib.import_module(dependency)
        registry = KernelRegistry.get()
        if not register_on_import:
            assert registry.get_impl("imported_dependency") is None
            module.register()
        assert registry.get_impl("imported_dependency")(5) == 12
        assert registry.get_impl("partial_plugin_kernel") is None
    finally:
        sys.modules.pop(dependency, None)
        sys.modules.pop("activation_fixture", None)


@pytest.mark.parametrize("layout", ["wheel", "top_level", "shared_namespace"])
def test_failed_distribution_does_not_publish_its_sibling_package(
    fresh_plugins, tmp_path, monkeypatch, layout
):
    for entry in importlib.metadata.entry_points(group=plugins_mod.ENTRY_POINT_GROUP):
        disable_plugin(entry.name)
    monkeypatch.syspath_prepend(str(tmp_path))
    shared = layout == "shared_namespace"
    entry_module = "rollback_ns.entry" if shared else "rollback_entry"
    owned = "rollback_ns.kernels" if shared else "rollback_kernels"
    external = "rollback_ns.peer" if shared else "rollback_peer"

    def module_file(module, source):
        p = tmp_path.joinpath(*module.split(".")).with_suffix(".py")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(source)
        return p.relative_to(tmp_path).as_posix()

    def declaration(name, value):
        return f"""
from tokenspeed_kernel.registry import register_kernel
@register_kernel("fixture", "run", name={name!r}, solution="fixture", signatures=())
def run():
    return {value!r}
"""

    registry = KernelRegistry.get()
    registry.register(
        KernelSpec(name="stable", family="fixture", mode="run"), lambda: "base"
    )
    flag = tmp_path / "retry"
    entry_file = module_file(
        entry_module,
        f"""
from pathlib import Path
def register():
    import {external}
    import {owned}
    if not Path({str(flag)!r}).exists():
        raise ValueError("activation rejected")
""",
    )
    owned_file = module_file(owned, declaration("stable", "override"))
    module_file(external, declaration("independent", "peer"))
    dist = tmp_path / "rollback_dist-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: rollback-dist\nVersion: 1.0\n"
    )
    (dist / "entry_points.txt").write_text(
        f"[tokenspeed_kernel.plugins]\nrollback_dist = {entry_module}:register\n"
    )
    if layout != "top_level":
        (dist / "RECORD").write_text(f"{entry_file},,\n{owned_file},,\n")
    if layout != "wheel":
        (dist / "top_level.txt").write_text(
            "rollback_ns\n" if shared else f"{entry_module}\n{owned}\n"
        )
    try:
        for _ in range(2):
            with pytest.warns(UserWarning, match="activation rejected"):
                assert discover_plugins() == []
            assert registry.get_impl("stable")() == "base"
            assert registry.get_impl("independent")() == "peer"
        flag.touch()
        assert [info.name for info in discover_plugins()] == ["rollback_dist"]
        assert registry.get_impl("stable")() == "override"
        assert registry.get_impl("independent")() == "peer"
    finally:
        for module in (entry_module, owned, external, "rollback_ns"):
            sys.modules.pop(module, None)
