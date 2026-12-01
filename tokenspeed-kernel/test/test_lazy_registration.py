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

"""Registration remains usable before implementation dependencies are present."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from threading import Barrier, Event, Lock

import pytest
import torch
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.registry import KernelMethod, KernelRegistry, KernelSpec
from tokenspeed_kernel.selection import KernelPlan, NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

pytestmark = pytest.mark.usefixtures("fresh_registry")
SIGNATURE = format_signature(x=dense_tensor_format(torch.float32))


class ScaledKernel:
    def __init__(self, scale: int):
        self.scale = scale

    def prepare(self, scale: int) -> None:
        self.scale = scale

    def __call__(self, value):
        return value * self.scale


class ConstructionGate:
    def __init__(self):
        self.lock = Lock()
        self.started = Event()
        self.duplicate = Event()
        self.release = Event()
        self.count = 0

    def enter(self):
        with self.lock:
            self.count += 1
            (self.started if self.count == 1 else self.duplicate).set()
        if not self.release.wait(5):
            raise TimeoutError("constructor was not released")


class BlockedKernel(ScaledKernel):
    def __init__(self, gate: ConstructionGate):
        gate.enter()
        super().__init__(3)


def scalar_identity(value):
    return value


def apply_callbacks(value, *, callbacks):
    for callback in callbacks["sequence"]:
        value = callback(value)
    return value


def _spec(name: str, **kwargs):
    return KernelSpec(
        name=name,
        family="registration_fixture",
        mode="apply",
        solution=name,
        format_signatures=frozenset({SIGNATURE}),
        **kwargs,
    )


def _plan(platform, *, traits):
    return KernelPlan.select(
        "registration_fixture",
        "apply",
        SIGNATURE,
        features=frozenset(),
        static_traits=traits,
        variable_traits=frozenset(),
        declared_traits=frozenset(),
        solution=None,
        ignore_layout=False,
        platform=platform,
    )


def test_unselected_execution_dependency_is_not_required(h100_platform):
    registry = KernelRegistry.get()
    registry.register(
        _spec("missing", priority=19, traits={"width": frozenset({8})}),
        ImportRef("missing_accelerator_dependency_for_test", "execute"),
    )
    registry.register(
        _spec("available", traits={"width": frozenset({4})}),
        ImportRef(__name__, "ScaledKernel").construct(3),
    )
    plan = _plan(h100_platform, traits={"width": 4})
    x = torch.tensor([1.0, -2.0, 4.0])
    torch.testing.assert_close(plan.kernel(x), x * 3)
    with pytest.raises(
        ModuleNotFoundError, match="missing_accelerator_dependency_for_test"
    ):
        _plan(h100_platform, traits={"width": 8})


def test_weight_preparation_uses_the_selected_instance(h100_platform):
    registry = KernelRegistry.get()
    preparation = KernelMethod("scaled", "prepare")
    registry.register(
        _spec("scaled", weight_preprocessor=preparation),
        ImportRef(__name__, "ScaledKernel").construct(1),
    )
    plan = _plan(h100_platform, traits={})
    preparation(7)
    torch.testing.assert_close(
        plan.kernel(torch.tensor([2.0, 3.0])), torch.tensor([14.0, 21.0])
    )


def test_bound_callbacks_resolve_before_execution(h100_platform):
    registry = KernelRegistry.get()
    registry.register(
        _spec("bound"),
        partial(
            ImportRef(__name__, "apply_callbacks"),
            callbacks={
                "sequence": [
                    ImportRef(__name__, "ScaledKernel").construct(3),
                    partial(ImportRef(__name__, "scalar_identity")),
                ]
            },
        ),
    )
    plan = _plan(h100_platform, traits={})
    # Preparation mutates the resolved owner, so a proxy reconstructing it on
    # every execution would lose this state and return 6 instead of 14.
    plan.kernel.impl.keywords["callbacks"]["sequence"][0].prepare(7)
    assert plan.kernel(2) == 14


def test_concurrent_resolution_constructs_one_shared_instance():
    registry = KernelRegistry.get()
    gate = ConstructionGate()
    registry.register(
        _spec("shared"), ImportRef(__name__, "BlockedKernel").construct(gate)
    )
    barrier = Barrier(2)

    def resolve():
        barrier.wait(timeout=5)
        return registry.get_impl("shared")

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(resolve) for _ in range(2)]
        try:
            assert gate.started.wait(5)
            assert not gate.duplicate.wait(0.05)
        finally:
            gate.release.set()
        first, second = [future.result(timeout=5) for future in futures]
    first.prepare(11)
    assert second(2) == 22
    assert gate.count == 1


def test_replacement_during_resolution_cannot_publish_the_old_instance():
    registry = KernelRegistry.get()
    gate = ConstructionGate()
    registry.register(
        _spec("changing"), ImportRef(__name__, "BlockedKernel").construct(gate)
    )
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(registry.get_impl, "changing")
        try:
            assert gate.started.wait(5)
            registry.register(
                _spec("changing"), ImportRef(__name__, "ScaledKernel").construct(7)
            )
        finally:
            gate.release.set()
        assert future.result(timeout=5)(2) == 14
    assert registry.get_impl("changing")(3) == 21


@pytest.mark.parametrize(
    "entry", ["plan", "select", "name_override", "solution_override"]
)
def test_selection_readmits_features_after_replacement(h100_platform, entry):
    registry = KernelRegistry.get()
    gate = ConstructionGate()
    required = frozenset({"batch_invariant"})
    original = replace(_spec("changing", features=required), solution="vendor")
    registry.register(original, ImportRef(__name__, "BlockedKernel").construct(gate))

    def select():
        if entry == "plan":
            return KernelPlan.select(
                original.family,
                original.mode,
                SIGNATURE,
                platform=h100_platform,
                features=required,
                static_traits={},
                variable_traits=frozenset(),
                declared_traits=frozenset(),
                solution=None,
                ignore_layout=False,
            ).kernel
        override = {
            "select": None,
            "name_override": "changing",
            "solution_override": "vendor",
        }[entry]
        return select_kernel(
            original.family,
            original.mode,
            SIGNATURE,
            platform=h100_platform,
            features=required,
            override=override,
        )

    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(select)
        try:
            assert gate.started.wait(5)
            # Loading this replacement would already violate selection's feature gate.
            registry.register(
                replace(original, features=frozenset()),
                ImportRef("unqualified_replacement_should_not_load", "run"),
            )
        finally:
            gate.release.set()
        with pytest.raises(NoKernelFoundError):
            pending.result(timeout=5)
    with pytest.raises(NoKernelFoundError):
        select()
    registry.register(original, ScaledKernel(7))
    assert select()(2) == 14


def test_snapshot_restore_preserves_a_materialized_owner():
    registry = KernelRegistry.get()
    registry.register(_spec("owner"), ImportRef(__name__, "ScaledKernel").construct(1))
    owner = registry.get_impl("owner")
    owner.prepare(13)
    snapshot = registry.snapshot()
    registry.register(_spec("owner"), ImportRef(__name__, "ScaledKernel").construct(2))
    assert registry.get_impl("owner")(3) == 6
    registry.restore(snapshot)
    assert registry.get_impl("owner")(3) == 39


def test_late_builtin_import_preserves_the_external_override():
    registry = KernelRegistry.get()
    registry.register(
        _spec("overridden", registration_module="fixture_plugin"),
        ImportRef(__name__, "ScaledKernel").construct(5),
    )
    registry.register(
        _spec("overridden", registration_module="tokenspeed_kernel.ops.fixture"),
        scalar_identity,
    )
    assert registry.get_impl("overridden")(2) == 10


def test_runtime_traits_participate_in_admission(h100_platform):
    registry = KernelRegistry.get()
    spec = _spec("bounded", traits_factory=lambda: {"width": frozenset({4})})
    registry.register(spec, scalar_identity)
    assert _plan(h100_platform, traits={"width": 4}).kernel(17) == 17
    with pytest.raises(NoKernelFoundError):
        _plan(h100_platform, traits={"width": 8})
    registry.register(
        replace(spec, traits_factory=lambda: {"width": frozenset({8})}), scalar_identity
    )
    assert _plan(h100_platform, traits={"width": 8}).kernel(23) == 23
    with pytest.raises(NoKernelFoundError):
        _plan(h100_platform, traits={"width": 4})


def test_runtime_traits_cannot_weaken_declared_constraints(h100_platform):
    registry = KernelRegistry.get()
    registry.register(
        _spec(
            "invalid",
            traits={"width": frozenset({4})},
            traits_factory=lambda: {"width": frozenset({8})},
        ),
        scalar_identity,
    )
    with pytest.raises(ValueError, match="repeats declared traits"):
        _plan(h100_platform, traits={"width": 8})


def test_unavailable_provider_is_excluded_before_loading(h100_platform):
    registry = KernelRegistry.get()
    registry.register(
        _spec("unavailable", priority=19, availability=lambda: False),
        ImportRef("missing_optional_sdk_for_test", "run"),
    )
    registry.register(_spec("available"), scalar_identity)
    assert _plan(h100_platform, traits={}).kernel(19) == 19


def create_circular_kernel():
    return KernelRegistry.get().get_impl("circular")


def test_circular_resolution_fails_and_can_be_replaced():
    registry = KernelRegistry.get()
    spec = _spec("circular")
    registry.register(spec, ImportRef(__name__, "create_circular_kernel").construct())
    with pytest.raises(RuntimeError, match="Circular kernel implementation resolution"):
        registry.get_impl("circular")
    registry.register(spec, scalar_identity)
    assert registry.get_impl("circular")(29) == 29
