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

"""Loading the CUDA libraries that ``setup.py`` prebuilds."""

import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from tokenspeed_kernel.native_reload import NativeReload, release_inactive_native_builds
from tokenspeed_kernel.platform import Platform, current_platform
from tokenspeed_kernel.thirdparty.cuda import _prebuilt
from tokenspeed_kernel.thirdparty.cuda._prebuilt import load_prebuilt_library


def test_missing_library_names_its_path_and_build_command():
    name = "not_a_kernel_group"
    with pytest.raises(RuntimeError) as error:
        load_prebuilt_library(name)
    message = str(error.value)
    assert f"objs/{name}/{name}.so" in message
    assert "pip install -e tokenspeed-kernel/python/" in message


@pytest.mark.parametrize("vendor", ["amd", "ascend"])
def test_non_cuda_reload_ignores_cuda_paths(monkeypatch, vendor):
    monkeypatch.setenv("TOKENSPEED_RELOAD_DIR", "invalid")
    monkeypatch.setenv("TOKENSPEED_RELOAD_FUSED_TOPK_TOPP", "missing.so")
    platform = current_platform()
    try:
        Platform.override(replace(platform, vendor=vendor))
        assert NativeReload.read() is None
    finally:
        Platform.override(platform)


def _compile(path: Path, value: int, second: str, *, metadata: bool):
    import tvm_ffi

    source = (
        "#include <tvm/ffi/function.h>\n"
        f"int64_t version() {{ return {value}; }}\n"
        "TVM_FFI_DLL_EXPORT_TYPED_FUNC(version, version);\n"
    )
    if second:
        source += (
            f"int64_t compute({second} x) {{ return x + {value}; }}\n"
            "TVM_FFI_DLL_EXPORT_TYPED_FUNC(compute, compute);\n"
        )
    subprocess.run(
        [
            "c++",
            "-shared",
            "-std=c++17",
            "-fPIC",
            f"-I{Path(tvm_ffi.__file__).parent / 'include'}",
            f"-DTVM_FFI_DLL_EXPORT_INCLUDE_METADATA={int(metadata)}",
            "-x",
            "c++",
            "-",
            "-o",
            str(path),
        ],
        input=source,
        text=True,
        check=True,
        timeout=60,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available() or not shutil.which("c++"),
    reason="native retirement synchronizes CUDA and the test builds real TVM libraries",
)
def test_new_groups_need_no_reload_registration(tmp_path, monkeypatch):
    # Redirect only the installation root. Both calls and metadata use real DSOs.
    monkeypatch.setattr(_prebuilt, "__file__", str(tmp_path / "_prebuilt.py"))
    for env in ("TOKENSPEED_RELOAD_FUSED_TOPK_TOPP", "TOKENSPEED_RELOAD_MHC_BIG_FUSE"):
        monkeypatch.delenv(env, raising=False)
    root = tmp_path / "published"
    root.mkdir()
    monkeypatch.setenv("TOKENSPEED_RELOAD_DIR", str(root))
    a, b = tmp_path / "a.so", tmp_path / "b.so"
    _compile(a, 1, "int64_t", metadata=True)
    _compile(b, 2, "int64_t", metadata=True)
    first = root / "new_first.so"
    second = root / "new_second.so"
    for path in (first, second):
        installed = _prebuilt.prebuilt_library_path(path.stem)
        installed.parent.mkdir(parents=True)
        shutil.copyfile(a, installed)

    def results():
        return (
            load_prebuilt_library(first.stem).version(),
            load_prebuilt_library(second.stem).compute(10),
        )

    assert results() == (1, 11)
    shutil.copyfile(b, first)
    for arg, metadata in (("double", True), ("", True), ("int64_t", False)):
        _compile(second, 2, arg, metadata=metadata)
        with pytest.raises(ValueError, match="incompatible TVM FFI signature"):
            NativeReload.read().install()
        assert results() == (1, 11)
    legacy = _prebuilt.prebuilt_library_path("new_legacy")
    legacy.parent.mkdir()
    shutil.copyfile(second, legacy)
    second.rename(root / "new_legacy.so")
    with pytest.raises(ValueError, match="rebuild installed"):
        NativeReload.read().install()
    (root / "new_legacy.so").unlink()
    shutil.copyfile(b, second)
    undo = NativeReload.read().install()
    try:
        assert results() == (2, 12)
        assert NativeReload.read() is None
        first.unlink()
        assert NativeReload.read() is None
        assert results() == (2, 12)
        shutil.copyfile(a, second)
        plan = NativeReload.read()
        assert [build.group for build in plan.builds] == [second.stem]
        restore = plan.install()
        assert results() == (2, 11)
        restore()
        assert results() == (2, 12)
        # A reverted candidate stays discoverable without republishing.
        NativeReload.read().install()
        assert results() == (2, 11)
    finally:
        undo()
        release_inactive_native_builds()
    assert results() == (1, 11)
