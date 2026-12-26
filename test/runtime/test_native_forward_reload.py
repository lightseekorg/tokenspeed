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

"""Real native forward reload, including previously captured CUDA graphs."""

from __future__ import annotations

import faulthandler
import hashlib
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from tokenspeed_kernel.native_reload import NativeReload, release_inactive_native_builds
from tokenspeed_kernel.platform import current_platform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(
    est_time=120,
    suite="runtime-2gpu",
    exclusive_group="process-groups",
    disabled_on_runners=["amd-*"],
    disabled_on_runners_reason="native CUDA library reload is NVIDIA-only",
)

pytestmark = pytest.mark.skipif(
    not current_platform().is_nvidia,
    reason="native CUDA library reload is NVIDIA-only",
)

_ENV = "TOKENSPEED_RELOAD_FUSED_TOPK_TOPP"
_MHC_ENV = "TOKENSPEED_RELOAD_MHC_BIG_FUSE"
_DIRECTORY = "TOKENSPEED_RELOAD_DIR"


@pytest.fixture(autouse=True)
def _isolate_builds(monkeypatch):
    for variable in (_ENV, _MHC_ENV, _DIRECTORY):
        monkeypatch.delenv(variable, raising=False)


def test_discover_only_published_groups(tmp_path, monkeypatch):
    monkeypatch.setenv(_DIRECTORY, "relative")
    with pytest.raises(ValueError, match="absolute reload directory"):
        NativeReload.read()
    monkeypatch.setenv(_DIRECTORY, str(tmp_path))
    (tmp_path / ".stage.so").touch()
    (tmp_path / "build").mkdir()
    (tmp_path / "build/partial.so").touch()
    assert NativeReload.read() is None
    path = tmp_path / "fused_topk_topp.so"
    path.touch()
    assert NativeReload.read().builds[0].group == "fused_topk_topp"
    monkeypatch.setenv(_ENV, str(path))
    with pytest.raises(ValueError, match="two reload paths"):
        NativeReload.read()


def test_reject_stateful_group(tmp_path, monkeypatch):
    monkeypatch.setenv(_DIRECTORY, str(tmp_path))
    (tmp_path / "trtllm_comm.so").touch()
    with pytest.raises(ValueError, match="requires a restart"):
        NativeReload.read()


def test_planner_reads_one_immutable_build(tmp_path, monkeypatch):
    assert NativeReload.read() is None
    monkeypatch.setenv(_ENV, "relative.so")
    with pytest.raises(ValueError, match="absolute"):
        NativeReload.read()

    path = tmp_path / "current.so"
    monkeypatch.setenv(_ENV, str(path))
    with pytest.raises(ValueError, match="library file"):
        NativeReload.read()
    path.write_bytes(b"first")
    plan = NativeReload.read()
    path.write_bytes(b"second")
    (build,) = plan.builds
    assert build.image == b"first"
    assert build.sha256 == hashlib.sha256(b"first").hexdigest()
    with pytest.raises(ValueError, match="digest mismatch"):
        replace(plan, builds=(replace(build, image=path.read_bytes()),)).install()


@pytest.mark.parametrize("invalid", [b"x" * 64, b"\x7fELF\x02"])
def test_reject_non_elf_or_truncated_header(tmp_path, monkeypatch, invalid):
    path = tmp_path / "mhc.so"
    path.write_bytes(invalid)
    monkeypatch.setenv(_MHC_ENV, str(path))
    plan = NativeReload.read()
    with pytest.raises(ValueError, match="ELF64.*mhc_big_fuse"):
        plan.install()


def test_missing_native_reload_module_allows_python_only_and_refuses_native(
    tmp_path, monkeypatch
):
    monkeypatch.setitem(sys.modules, "tokenspeed_kernel.native_reload", None)
    monkeypatch.delitem(
        sys.modules, "tokenspeed.runtime.execution.forward_reload", raising=False
    )
    from tokenspeed.runtime.execution.forward_reload import (
        ForwardReloader,
        _read_native_reload,
    )

    assert _read_native_reload() is None

    reloader = ForwardReloader(group=None, planner_rank=0, is_planner=True)
    plan = reloader._safe_plan(None)
    assert plan.refusal is None
    assert plan.native is None

    monkeypatch.setenv(_DIRECTORY, str(tmp_path))
    refused = reloader._safe_plan(None)
    assert refused.refusal is not None
    assert "tokenspeed-kernel" in refused.refusal


_SAMPLER = "fused_topk_topp"
_MIXER = "mhc_big_fuse"


def _build_libraries(directory: Path):
    # Use the developer command twice in a disposable checkout. In B the
    # sampler chooses the runner-up and the mixer doubles its post weights.
    package = Path(__file__).resolve().parents[2] / "tokenspeed-kernel/python"
    sources = Path("tokenspeed_kernel/thirdparty/cuda/csrc")
    for name in ("setup.py", "_build_backend.py"):
        shutil.copyfile(package / name, directory / name)
    for tree in ("requirements", sources):
        shutil.copytree(package / tree, directory / tree)

    def build(label):
        output = directory / label
        output.mkdir()
        major, minor = torch.cuda.get_device_capability()
        env = dict(
            os.environ,
            TOKENSPEED_KERNEL_BACKEND="cuda",
            TOKENSPEED_CUDA_ARCH=f"{major}{minor}",
            TOKENSPEED_RELOAD_DIR=str(output),
        )
        env.pop("FLASHINFER_CUDA_ARCH_LIST", None)
        subprocess.run(
            [
                sys.executable,
                "setup.py",
                "build_reload",
                "--groups",
                f"{_SAMPLER},{_MIXER}",
            ],
            cwd=directory,
            env=env,
            check=True,
            timeout=300,
        )

    build("A")
    sampler = directory / sources / _SAMPLER / f"{_SAMPLER}.cu"
    sampler.write_text(
        sampler.read_text().replace(
            "out_row[idx] = s_vals[i] * inv;",
            "out_row[idx] = float(i == 1 && inv > 0);",
        )
    )
    mixer = directory / sources / f"{_MIXER}.cu"
    mixer.write_text(
        mixer.read_text().replace(
            "post_mix[token * kHc + lane] = 2.0f", "post_mix[token * kHc + lane] = 4.0f"
        )
    )
    build("B")


def _exercise(rank: int, world: int, directory: Path):
    # Bound native stalls even when a CUDA launch holds the GIL.
    faulthandler.dump_traceback_later(180, exit=True)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "gloo",
        init_method=(directory / "rendezvous").as_uri(),
        rank=rank,
        world_size=world,
    )
    try:
        with torch.cuda.stream(torch.cuda.Stream()):
            _reload_on_stream(rank, world, directory)
    finally:
        dist.destroy_process_group()
        faulthandler.cancel_dump_traceback_later()


def _reload_on_stream(rank: int, world: int, directory: Path):
    from tokenspeed_kernel.ops.sampling.cuda import fused_topk_topp_renorm
    from tokenspeed_kernel.thirdparty.cuda.mhc import mhc_big_fuse

    from tokenspeed.runtime.execution.forward_reload import ForwardReloader

    published = directory / "published"
    # Only rank zero can read the build. Its peers must use the broadcast.
    if rank == 0:
        published.mkdir()
    os.environ[_DIRECTORY] = str(published if rank == 0 else directory / "absent")
    reloader = ForwardReloader(
        group=dist.group.WORLD, planner_rank=0, is_planner=rank == 0
    )
    probs = torch.zeros((1, 4096), device="cuda")
    probs[0, :2] = torch.tensor([0.75, 0.25], device="cuda")
    ks = torch.tensor([2], dtype=torch.int32, device="cuda")
    ps = torch.ones(1, device="cuda")
    out = torch.empty_like(probs)

    projection = torch.zeros((1, 1, 24), device="cuda")
    squares = torch.ones((1, 1), device="cuda")
    scale = torch.ones(3, device="cuda")
    bias = torch.zeros(24, device="cuda")
    residual = torch.ones((1, 4, 128), device="cuda", dtype=torch.bfloat16)
    layer = torch.empty((1, 128), device="cuda", dtype=torch.bfloat16)
    post = torch.empty((1, 4), device="cuda")
    comb = torch.empty((1, 16), device="cuda")

    def launch():
        fused_topk_topp_renorm(probs, ks, ps, out=out, in_place_skip=False)
        mhc_big_fuse(
            projection,
            squares,
            scale,
            bias,
            residual,
            layer,
            post,
            comb,
            128,
            1e-6,
            1e-6,
            4,
            1,
            1,
            norm_weight=None,
            norm_eps=1e-6,
            block_size=128,
            enable_pdl=False,
        )

    def check(call, version):
        out.fill_(-1)
        post.fill_(-1)
        call()
        expected = probs
        if version == "B":
            expected = torch.zeros_like(probs)
            expected[0, 1] = 1
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        torch.testing.assert_close(
            post, torch.full_like(post, 1 if version == "A" else 2), atol=0, rtol=0
        )

    graphs = []

    def capture():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            launch()
        graphs.append(graph)

    def publish(version):
        if rank == 0:
            for group in (_SAMPLER, _MIXER):
                name = f"{group}.so"
                shutil.copyfile(directory / version / name, published / name)

    def switch(version, *, failure=None, retain_graphs=False):
        publish(version)
        if rank == 0 and failure == "signature":
            # A valid sampler library cannot replace the other group.
            shutil.copyfile(published / f"{_SAMPLER}.so", published / f"{_MIXER}.so")

        # Fail once on one rank, after the real work. Rollback must succeed.
        def inject(phase):
            nonlocal pending
            if pending == phase:
                pending = None
                raise RuntimeError(f"injected {phase}")

        def warm():
            launch()
            inject("warm")

        def recapture():
            if not retain_graphs:
                graphs.clear()
            capture()
            inject("capture")

        def retire():
            inject("retire")
            release_inactive_native_builds()

        pending = failure if rank == world - 1 else None
        ok, message = reloader.reload(
            None,
            warm=warm,
            recapture=recapture,
            retire_native=None if retain_graphs else retire,
        )
        assert ok == (failure is None), message
        if failure:
            assert failure in message, message
        else:
            for group in (_SAMPLER, _MIXER):
                image = (directory / version / f"{group}.so").read_bytes()
                assert hashlib.sha256(image).hexdigest() in message
        active = "B" if failure else version
        check(launch, active)
        check(graphs[-1].replay, active)

    # Retaining a captured graph pins the original code through A -> B -> A.
    switch("A", retain_graphs=True)
    switch("B", retain_graphs=True)
    check(graphs[0].replay, "A")
    switch("A", retain_graphs=True)
    check(graphs[1].replay, "B")

    def mapped_b():
        image = (directory / "B" / f"{_SAMPLER}.so").read_bytes()
        return hashlib.sha256(image).hexdigest() in Path("/proc/self/maps").read_text()

    assert mapped_b()
    del graphs[:-1]
    release_inactive_native_builds()
    assert not mapped_b()
    check(graphs[-1].replay, "A")

    # Serving replaces all graphs and can retire the old builds. In particular
    # a peer may veto after this rank already retired its previous module.
    switch("B")
    for failure in ("signature", "warm", "capture", "retire"):
        switch("A", failure=failure)
        assert mapped_b()

    # A filtered Python reload must ignore the published A libraries.
    ok, message = reloader.reload(
        [
            "tokenspeed_kernel.native_reload",
            "tokenspeed_kernel.thirdparty.cuda.fused_topk_topp",
        ],
        warm=launch,
        recapture=capture,
    )
    assert ok, message
    check(launch, "B")
    check(graphs[-1].replay, "B")
    switch("A")
    assert not mapped_b()


@pytest.mark.skipif(
    not torch.cuda.is_available() or not shutil.which("nvcc"),
    reason="requires CUDA and nvcc",
)
def test_native_forward_reload(tmp_path):
    _build_libraries(tmp_path)
    world = min(torch.cuda.device_count(), 2)
    torch.multiprocessing.spawn(_exercise, args=(world, tmp_path), nprocs=world)
