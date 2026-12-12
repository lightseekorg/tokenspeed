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

"""Cold scoring builds work with read-only package files and concurrent workers."""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.thirdparty.cuda import full_vocab_scoring as scoring


def test_unsupported_torch_rejects_native_scoring():
    if scoring.available():
        pytest.skip("requires an unsupported Torch ABI")
    with pytest.raises(RuntimeError, match="requires CUDA Torch 2.9.0"):
        scoring.build()


def _exercise_copied_module(source):
    spec = importlib.util.spec_from_file_location("copied_scoring", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    logits = torch.randn((8, 32768), device="cuda")
    active = torch.tensor([True, False] * 4, device="cuda")

    def check(values, ids):
        expected_values, expected_ids = torch.topk(logits, 128, dim=-1)
        assert torch.equal(ids[active], expected_ids[active])
        assert torch.equal(
            values[active].view(torch.int32), expected_values[active].view(torch.int32)
        )
        assert torch.count_nonzero(ids[~active]) == 0

    # A cold graph must fail before entering the compiler or touching its cache.
    graph = torch.cuda.CUDAGraph()
    with (
        torch.cuda.graph(graph),
        pytest.raises(RuntimeError, match="before CUDA graph capture"),
    ):
        module.topk(logits, active, 128)

    # First call, with no explicit prebuild, must load the compiled implementation.
    values, ids = module.topk(logits, active, 128)
    check(values, ids)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        values, ids = module.topk(logits, active, 128)
    for _ in range(2):
        logits.normal_()
        active.logical_not_()
        graph.replay()
        check(values, ids)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (9, 0)
    or not scoring.available(),
    reason="requires SM90 and CUDA Torch 2.9.0",
)
def test_readonly_source_concurrent_build_and_cache_reuse(tmp_path):
    source = Path(scoring.__file__)
    package = tmp_path / "readonly"
    package.mkdir()
    shutil.copyfile(source, package / source.name)
    (package / "csrc").mkdir()
    for name in (
        "full_vocab_scoring.cu",
        "full_vocab_scoring_topk.cuh",
        "full_vocab_scoring_LICENSE",
    ):
        shutil.copyfile(source.parent / "csrc" / name, package / "csrc" / name)
    files = [p for p in package.rglob("*") if p.is_file()]
    original = {p.relative_to(package): p.read_bytes() for p in files}
    directories = [package, *[p for p in package.rglob("*") if p.is_dir()]]
    for path in files:
        path.chmod(0o444)
    for path in directories:
        path.chmod(0o555)
    cache = tmp_path / "extensions"
    env = {
        **os.environ,
        "TORCH_EXTENSIONS_DIR": str(cache),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        str(package / source.name),
    ]
    workers = []
    try:
        for _ in range(2):
            workers.append(
                subprocess.Popen(
                    command,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            )
        for worker in workers:
            output, _ = worker.communicate(timeout=600)
            assert worker.returncode == 0, output
        libraries = list(cache.rglob("*.so"))
        assert len(libraries) == 1
        built_at = libraries[0].stat().st_mtime_ns
        result = subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=120
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert libraries[0].stat().st_mtime_ns == built_at
        assert {
            p.relative_to(package): p.read_bytes()
            for p in package.rglob("*")
            if p.is_file()
        } == original
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
        for path in directories:
            path.chmod(0o755)


if __name__ == "__main__":
    _exercise_copied_module(Path(sys.argv[1]))
