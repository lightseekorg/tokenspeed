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

"""Archive admission, callback binding and cross-process prefill replay."""

import gc
import importlib.util
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.graph_archive import GraphArchive

from tokenspeed.runtime.engine.rank_setup import configured_archive, initialize_archive
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    EagerBreak,
    active_forward,
    break_point,
    current_forward_ctx,
)
from tokenspeed.runtime.execution.memory_delta import NULL_MEMORY_DELTA_OBSERVER
from tokenspeed.runtime.execution.prefill_graph import PrefillGraph
from tokenspeed.runtime.execution.prefill_graph_archive import PrefillArchive
from tokenspeed.runtime.execution.prefill_graph_callbacks import (
    describe_call,
    restore_call,
)
from tokenspeed.runtime.utils.env import envs
from tokenspeed.runtime.utils.server_args import ServerArgs
from tokenspeed.runtime.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, suite="runtime-1gpu")


def test_archive_is_explicit(tmp_path):
    with (
        envs.TOKENSPEED_PREFILL_GRAPH_SAVE.override(None),
        envs.TOKENSPEED_PREFILL_GRAPH_LOAD.override(None),
    ):
        assert configured_archive() is None
    with (
        envs.TOKENSPEED_PREFILL_GRAPH_SAVE.override(str(tmp_path)),
        envs.TOKENSPEED_PREFILL_GRAPH_LOAD.override(None),
    ):
        assert not configured_archive().loading
        with (
            envs.TOKENSPEED_PREFILL_GRAPH_LOAD.override(str(tmp_path)),
            pytest.raises(ValueError, match="exactly one"),
        ):
            configured_archive()


@pytest.mark.parametrize(
    "options, reason",
    [
        (
            {"enable_memory_saver": True, "weight_memory_policy": "cpu_backup"},
            "memory saver",
        ),
        ({"disable_prefill_graph": True}, "require prefill graphs"),
        ({"data_parallel_size": 2}, "single tensor-parallel group"),
        ({"ep_size": 2}, "single tensor-parallel group"),
    ],
)
def test_incompatible_boot_does_not_create_an_archive(tmp_path, options, reason):
    args = ServerArgs(
        model="x", device="cuda", world_size=2, nprocs_per_node=2, **options
    )
    args.mapping.rank = 0
    root = tmp_path / "graphs"
    with pytest.raises(ValueError, match=reason):
        initialize_archive(GraphArchive(root, rank=0, loading=False), args)
    assert not root.exists()


@dataclass(frozen=True)
class _Projection:
    values: torch.Tensor


@dataclass
class _Batch:
    bias: int
    bs: int = 1


def _add(projection, batch, *, scale):
    return projection.values * scale + batch.bias


@pytest.mark.parametrize(
    "make",
    [
        lambda x: lambda: x,
        lambda x: lambda value=x: value,
        lambda x: lambda *, value=x: value,
        lambda x: lambda value=_Projection(x): value.values,
    ],
    ids=["closure", "default", "keyword-default", "frozen-dataclass"],
)
def test_plain_callback_requires_stable_addresses(make):
    original = torch.tensor([1])
    replacement = original.clone()
    saved = describe_call(make(original))
    assert restore_call(make(original), saved, None)() is original
    with pytest.raises(ValueError, match="eager callback"):
        restore_call(make(replacement), saved, None)


def test_plain_callback_uses_registered_layer_and_live_context():
    def make(layer):
        return lambda: layer(current_forward_ctx().bias)

    original = torch.nn.Identity()
    saved = describe_call(make(original), module_paths={id(original): "layers.0"})
    live = torch.nn.Identity()
    callback = make(live)
    restored = restore_call(callback, saved, None, module_paths={id(live): "layers.0"})
    with active_forward(_Batch(7)):
        assert restored() == 7
    with pytest.raises(ValueError, match="eager callback"):
        restore_call(callback, saved, None, module_paths={id(live): "layers.1"})
    with pytest.raises(ValueError, match="Unsupported prefill graph callback"):
        describe_call(callback, module_paths={})


def test_explicit_break_binds_the_same_registered_layer():
    layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
    paths = {id(layer): name for name, layer in layers.named_modules()}
    values = torch.tensor([5])
    dst = torch.empty_like(values)

    def call(layer):
        return EagerBreak(
            torch.nn.Identity.forward, (layer, values), {}, None, None, dst
        )

    saved = describe_call(call(layers[0]), module_paths=paths)
    restored = torch.nn.Identity()
    assert (
        restore_call(
            call(restored), saved, None, module_paths={id(restored): "0"}
        )().item()
        == 5
    )
    with pytest.raises(ValueError, match="break argument"):
        restore_call(call(layers[1]), saved, None, module_paths=paths)
    # Earlier explicit breaks identified receivers by type only.
    del saved["args"][0]["path"]
    assert restore_call(call(layers[0]), saved, None, module_paths=paths)().item() == 5


def test_plain_callback_rejects_opaque_state():
    @dataclass
    class Mutable:
        tensor: torch.Tensor

        def read(self):
            return self.tensor

    state = Mutable(torch.tensor([1]))
    with pytest.raises(ValueError, match="Unsupported prefill graph callback"):
        describe_call(lambda: state.tensor)
    with pytest.raises(ValueError, match="plain function"):
        describe_call(state.read)


def test_restored_break_reads_live_batch_and_graph_tensor():
    recorded = torch.tensor([2, 4])
    eager = torch.zeros_like(recorded)
    dst = torch.empty_like(recorded)
    batch = _Batch(1)

    def call(values, scale):
        return EagerBreak(
            _add, (_Projection(values), batch), {"scale": scale}, batch, None, dst
        )

    def mapped_view(tensor, address):
        assert address == recorded.data_ptr()
        return recorded

    saved = describe_call(call(recorded, 3))
    restored = restore_call(call(eager, 3), saved, mapped_view)
    with active_forward(_Batch(5)):
        assert restored() is dst
    assert dst.tolist() == [11, 17]
    recorded.add_(2)
    with active_forward(_Batch(2)):
        restored()
    assert dst.tolist() == [14, 20]
    with pytest.raises(ValueError, match="tensor layout"):
        restore_call(call(eager[:1], 3), saved, mapped_view)
    with pytest.raises(ValueError, match="break argument"):
        restore_call(call(eager, 4), saved, mapped_view)
    with pytest.raises(ValueError, match="handoff"):
        restore_call(call(eager, 3), {**saved, "dst": None}, mapped_view)


class _TwoSegments(PrefillGraph):
    def __init__(self):
        self.memory_saver_adapter = TorchMemorySaverAdapter.create(False, device="cuda")
        self._pool = None
        self._handoff_storage = {}
        self._outputs = None
        self._narrowing = None
        self._ctx = _Batch(1)
        self.capture_buckets = [8, 4]
        self.values = torch.arange(8, device="cuda", dtype=torch.float32)

    @break_point
    def _bias(self, values, ctx):
        return values + ctx.bias

    def _run_inner(self, bucket):
        values = self.values[:bucket] * 2
        return self._bias(values, self._ctx) * 3, None


def _capture_buckets(owner, archive):
    plan = [(bucket, None) for bucket in owner.capture_buckets]
    session = PrefillArchive(archive, torch.nn.Identity(), owner.values, plan, 2)

    def capture(bucket, *, num_warmup):
        return owner._capture_bucket(
            bucket,
            None,
            NULL_MEMORY_DELTA_OBSERVER.measure("prefill"),
            num_warmup=num_warmup,
            archive=session,
        )

    with active_forward(owner._ctx):
        captures = {8: capture(8, num_warmup=2)}
        if not archive.loading:
            # A rejected variant must neither publish the plan nor leave a
            # partial record ahead of the next successful capture.
            with pytest.raises(ValueError, match="needs a warmup"):
                capture(4, num_warmup=0)
            with pytest.raises(ValueError, match="completed variant count"):
                session.finish()
            with pytest.raises(FileNotFoundError):
                GraphArchive(archive.root, loading=True).open({"model": "two-segments"})
        captures[4] = capture(4, num_warmup=2)
    session.finish()
    return captures


def _run_worker(root, *, loading):
    torch.cuda.set_device(0)
    archive = GraphArchive(root, loading=loading)
    archive.initialize({"model": "two-segments"})
    owner = _TwoSegments()
    captures = _capture_buckets(owner, archive)
    del archive
    gc.collect()
    for bias, bucket in enumerate((4, 8, 4), start=2):
        owner.values.add_(1)
        cap, output = captures[bucket]
        with active_forward(_Batch(bias)):
            cap.replay()
        expected = (owner.values[:bucket] * 2 + bias) * 3
        torch.testing.assert_close(output.hidden_states, expected, rtol=0, atol=0)


def test_cross_process_prefill_replay(tmp_path):
    spec = importlib.util.find_spec("foundry")
    if spec is None or not torch.cuda.is_available():
        pytest.skip("requires the Foundry extra and CUDA")
    hook = Path(spec.origin).with_name("libcuda_hook.so")
    preload = os.pathsep.join(filter(None, (str(hook), os.environ.get("LD_PRELOAD"))))
    for mode, root in (
        ("save", tmp_path / "graphs"),
        ("load", tmp_path / "graphs"),
        ("load", tmp_path),
    ):
        subprocess.run(
            [sys.executable, __file__, str(root), mode],
            env={**os.environ, "LD_PRELOAD": preload},
            check=True,
            timeout=120,
        )


if __name__ == "__main__":
    _run_worker(Path(sys.argv[1]), loading=sys.argv[2] == "load")
