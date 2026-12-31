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

import importlib.util
import runpy
import shutil
import subprocess
import tarfile
import tomllib
import zipfile
from collections import Counter
from pathlib import Path

import pytest
import setuptools
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version
from setuptools import build_meta

SETUP_PY = Path(__file__).parents[1] / "python" / "setup.py"
REQUIREMENTS_DIR = SETUP_PY.parent / "requirements"


def _capture_setup_kwargs(monkeypatch, backend: str, setup_py: Path = SETUP_PY) -> dict:
    setup_kwargs = {}
    monkeypatch.setenv("TOKENSPEED_KERNEL_BACKEND", backend)
    monkeypatch.setattr(
        setuptools, "setup", lambda **kwargs: setup_kwargs.update(kwargs)
    )
    runpy.run_path(str(setup_py))
    return setup_kwargs


def _capture_install_requires(monkeypatch, backend: str) -> list[str]:
    return _capture_setup_kwargs(monkeypatch, backend)["install_requires"]


def _direct_requirements(path: Path) -> list[str]:
    requirements = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        requirements.append(line)
    return requirements


def _expected_install_requires(backend: str) -> list[str]:
    requirements = _direct_requirements(REQUIREMENTS_DIR / f"{backend}.txt")
    requirements.extend(
        _direct_requirements(REQUIREMENTS_DIR / f"{backend}-thirdparty.txt")
    )
    return list(dict.fromkeys(requirements))


def _requirements_by_name(requirements: list[str]) -> dict[str, Requirement]:
    assert all(not requirement.startswith("-") for requirement in requirements)
    parsed = [Requirement(requirement) for requirement in requirements]
    names = [canonicalize_name(requirement.name) for requirement in parsed]
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    assert not duplicates, f"duplicate dependency names: {duplicates}"
    return dict(zip(names, parsed, strict=True))


def test_nightly_version_uses_post_date(monkeypatch) -> None:
    monkeypatch.setenv("TOKENSPEED_KERNEL_NIGHTLY", "false")
    monkeypatch.setenv("TOKENSPEED_KERNEL_GIT_BRANCH", "release/test")
    base_version = _capture_setup_kwargs(monkeypatch, "cuda")["version"]

    monkeypatch.setenv("TOKENSPEED_KERNEL_NIGHTLY", "true")
    monkeypatch.setenv("TOKENSPEED_KERNEL_VERSION_DATE", "20260929")
    monkeypatch.setenv("TOKENSPEED_KERNEL_GIT_BRANCH", "main")
    assert _capture_setup_kwargs(monkeypatch, "cuda")["version"] == (
        f"{base_version}.post20260929"
    )

    monkeypatch.setenv("TOKENSPEED_KERNEL_VERSION_DATE", "20260230")
    with pytest.raises(ValueError):
        _capture_setup_kwargs(monkeypatch, "cuda")


def _release_version(monkeypatch) -> str:
    monkeypatch.setenv("TOKENSPEED_KERNEL_NIGHTLY", "false")
    monkeypatch.setenv("TOKENSPEED_KERNEL_GIT_BRANCH", "release/test")
    return _capture_setup_kwargs(monkeypatch, "cuda")["version"]


@pytest.mark.parametrize(
    "candidate,expected",
    [("1", "rc1"), ("rc2", "rc2"), ("RC3", "rc3"), (" 04 ", "rc4")],
)
def test_nightly_release_candidate_sorts_below_every_nightly(
    monkeypatch, candidate, expected
) -> None:
    base_version = _release_version(monkeypatch)
    monkeypatch.setenv("TOKENSPEED_KERNEL_NIGHTLY", "true")
    monkeypatch.setenv("TOKENSPEED_KERNEL_VERSION_DATE", "20261108")
    monkeypatch.setenv("TOKENSPEED_KERNEL_GIT_BRANCH", "main")
    monkeypatch.setenv("TOKENSPEED_KERNEL_RELEASE_CANDIDATE", candidate)
    version = _capture_setup_kwargs(monkeypatch, "cuda")["version"]
    assert version == f"{base_version}{expected}.post20261108"
    assert str(Version(version)) == version
    # Below the previous day's nightly of this release too, so it shadows none
    # of them, and the scheduled nightly's == pin does not match it.
    assert Version(version) < Version(f"{base_version}.post20261107")
    assert not SpecifierSet(f"=={base_version}.post20261108").contains(
        version, prereleases=True
    )


def test_scheduled_nightly_with_an_empty_release_candidate(monkeypatch) -> None:
    base_version = _release_version(monkeypatch)
    monkeypatch.setenv("TOKENSPEED_KERNEL_NIGHTLY", "true")
    monkeypatch.setenv("TOKENSPEED_KERNEL_VERSION_DATE", "20261108")
    monkeypatch.setenv("TOKENSPEED_KERNEL_GIT_BRANCH", "main")
    # Scheduled runs pass the empty release_candidate input through.
    monkeypatch.setenv("TOKENSPEED_KERNEL_RELEASE_CANDIDATE", "")
    version = _capture_setup_kwargs(monkeypatch, "cuda")["version"]
    assert version == f"{base_version}.post20261108"


@pytest.mark.parametrize(
    "candidate", [" ", "rc", "dev1", "fa4-fix", "rc1+fa4", "1.5", "-1", "a1"]
)
def test_nightly_release_candidate_must_be_a_number(monkeypatch, candidate) -> None:
    monkeypatch.setenv("TOKENSPEED_KERNEL_NIGHTLY", "true")
    monkeypatch.setenv("TOKENSPEED_KERNEL_VERSION_DATE", "20261108")
    monkeypatch.setenv("TOKENSPEED_KERNEL_GIT_BRANCH", "main")
    monkeypatch.setenv("TOKENSPEED_KERNEL_RELEASE_CANDIDATE", candidate)
    with pytest.raises(ValueError):
        _capture_setup_kwargs(monkeypatch, "cuda")


@pytest.mark.parametrize("branch", ["main", "release/test"])
def test_release_candidate_is_refused_outside_nightly_builds(
    monkeypatch, branch
) -> None:
    monkeypatch.setenv("TOKENSPEED_KERNEL_NIGHTLY", "false")
    monkeypatch.setenv("TOKENSPEED_KERNEL_GIT_BRANCH", branch)
    # The release workflow passes the (empty) release candidate to every build.
    monkeypatch.setenv("TOKENSPEED_KERNEL_RELEASE_CANDIDATE", "")
    _capture_setup_kwargs(monkeypatch, "cuda")
    monkeypatch.setenv("TOKENSPEED_KERNEL_RELEASE_CANDIDATE", "1")
    with pytest.raises(ValueError):
        _capture_setup_kwargs(monkeypatch, "cuda")


def test_cuda_install_requires_include_runtime_dependencies(monkeypatch) -> None:
    install_requires = _capture_install_requires(monkeypatch, "cuda")

    assert install_requires == _expected_install_requires("cuda")
    requirements = _requirements_by_name(install_requires)
    assert {
        "tokenspeed-proton",
        "tokenspeed-triton",
        "flashinfer-python",
        "nvidia-cudnn-frontend",
        "nvidia-ml-py",
        "nvtx",
        "torch",
        "tokenspeed-deepgemm",
        "tokenspeed-mooncake",
        "tokenspeed-torch-memory-saver",
    } <= requirements.keys()
    # Each backend must install only one provider of each Python package.
    assert {
        "tokenspeed-kernel-amd",
        "tokenspeed-iris",
        "tokenspeed-mooncake-rocm",
        "tokenspeed-torch-memory-saver-rocm",
        "torch-memory-saver",
        "torch-npu-memory-saver",
        "tokenspeed-torch-memory-saver-npu",
    }.isdisjoint(requirements)
    assert "tokenspeed-triton-kernels" not in requirements
    assert requirements["nvidia-cutlass-dsl"].extras == {"cu13"}
    assert str(requirements["nvidia-cudnn-frontend"].specifier) == "==1.34.0"


def test_cu129_install_requires_keep_cuda12_stack(monkeypatch) -> None:
    monkeypatch.setenv("TOKENSPEED_KERNEL_CUDA_VARIANT", "cu129")
    install_requires = _capture_install_requires(monkeypatch, "cuda")

    requirements = _requirements_by_name(install_requires)
    assert str(requirements["torch"].specifier) == "==2.14.0+cu126"
    assert str(requirements["torchvision"].specifier) == "==0.29.0+cu126"
    assert str(requirements["tokenspeed-deepgemm"].specifier) == "==2.9.4.post20261126"
    assert str(requirements["tokenspeed-flashmla"].specifier) == "==1.0.0.post20260924"
    assert (
        str(requirements["tokenspeed-fast-hadamard-transform"].specifier)
        == "==1.1.0.post20260920"
    )
    assert requirements["nvidia-cutlass-dsl"].extras == set()
    assert "nvidia-cutlass-dsl-libs-cu12" in requirements
    assert "nvidia-cutlass-dsl-libs-cu13" not in requirements


def test_cu129_install_requires_reject_missing_override_package(monkeypatch) -> None:
    monkeypatch.setenv("TOKENSPEED_KERNEL_BACKEND", "cuda")
    monkeypatch.setenv("TOKENSPEED_KERNEL_CUDA_VARIANT", "cu129")
    monkeypatch.setattr(setuptools, "setup", lambda **_kwargs: None)
    namespace = runpy.run_path(str(SETUP_PY))
    monkeypatch.setitem(
        namespace["_selected_install_requires"].__globals__,
        "_read_requirements",
        lambda path: ["torch==2.16.0"] if path.name == "cuda.txt" else [],
    )
    with pytest.raises(ValueError, match="missing expected packages"):
        namespace["_selected_install_requires"]()


def test_cuda_thirdparty_requirements_are_exactly_pinned() -> None:
    requirements = _requirements_by_name(
        _direct_requirements(REQUIREMENTS_DIR / "cuda-thirdparty.txt")
    )

    not_exactly_pinned = sorted(
        name
        for name, requirement in requirements.items()
        if {specifier.operator for specifier in requirement.specifier} != {"=="}
    )
    assert (
        not not_exactly_pinned
    ), f"CUDA third-party requirements must use ==: {not_exactly_pinned}"


def test_rocm_install_requires_exclude_cuda_dependencies(monkeypatch) -> None:
    install_requires = _capture_install_requires(monkeypatch, "rocm")

    assert install_requires == _expected_install_requires("rocm")
    requirements = _requirements_by_name(install_requires)
    assert {
        "tokenspeed-proton",
        "tokenspeed-triton",
        "tokenspeed-kernel-amd",
        "tokenspeed-iris",
        "tokenspeed-mooncake-rocm",
        "tokenspeed-torch-memory-saver-rocm",
        "torch",
    } <= requirements.keys()
    assert {
        specifier.operator
        for specifier in requirements["tokenspeed-kernel-amd"].specifier
    } == {">="}
    assert {
        "flashinfer-python",
        # Mooncake's CUDA build, which would overwrite the ROCm build's files.
        "tokenspeed-mooncake",
        "tokenspeed-torch-memory-saver",
        "torch-memory-saver",
        "torch-npu-memory-saver",
        "tokenspeed-torch-memory-saver-npu",
        "nvidia-cutlass-dsl",
        "nvidia-cutlass-dsl-libs-cu13",
        "nvidia-ml-py",
        "nvtx",
        "tokenspeed-deepep",
        "tokenspeed-deepgemm",
        "tokenspeed-fa3",
        "tokenspeed-fa4",
        "tokenspeed-fast-hadamard-transform",
        "tokenspeed-flashmla",
        "tokenspeed-mla",
        "tokenspeed-triton-kernels",
    }.isdisjoint(requirements)


def test_npu_install_requires_use_ascend_provider(monkeypatch) -> None:
    install_requires = _capture_install_requires(monkeypatch, "npu")
    assert install_requires == _expected_install_requires("npu")
    requirements = _requirements_by_name(install_requires)
    assert {"torch", "triton-ascend", "apache-tvm-ffi"} <= requirements.keys()
    assert str(requirements["triton-ascend"].specifier) == "==3.2.1"
    assert "torch-npu-memory-saver" not in requirements
    assert (
        str(requirements["tokenspeed-torch-memory-saver-npu"].specifier)
        == "==0.1.7.post20261203"
    )
    # Ascend PD needs an Ascend build of Mooncake; neither GPU build loads there.
    assert {"tokenspeed-mooncake", "tokenspeed-mooncake-rocm"}.isdisjoint(requirements)
    assert not any(
        name.startswith("nvidia-")
        or name
        in {"tokenspeed-triton", "tokenspeed-proton", "flashinfer-python", "triton"}
        for name in requirements
    )
    kwargs = _capture_setup_kwargs(monkeypatch, "npu")
    from setuptools import Distribution

    command = kwargs["cmdclass"]["build_ext"](Distribution())
    monkeypatch.setattr(
        subprocess,
        "check_call",
        lambda *args, **kwargs: pytest.fail("unexpected build"),
    )
    command.run()


def test_gluon_petit_runtime_assets_are_packaged(monkeypatch) -> None:
    monkeypatch.chdir(SETUP_PY.parent)
    setup_kwargs = _capture_setup_kwargs(monkeypatch, "rocm")

    assert {
        "tokenspeed_kernel.thirdparty.gluon_petit",
        "tokenspeed_kernel.thirdparty.gluon_petit.lib.moe.rocm.mega_moe",
        "tokenspeed_kernel.thirdparty.gluon_petit.lib.pybind",
        "tokenspeed_kernel.thirdparty.gluon_petit.petit_kernel",
    } <= set(setup_kwargs["packages"])
    assert setup_kwargs["package_data"]["tokenspeed_kernel.thirdparty.gluon_petit"] == [
        "LICENSE.txt",
        "README.md",
        "lib/pybind/*.cc",
        "lib/pybind/*.h",
    ]


def test_read_requirements_skips_installer_options_and_cycles(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("TOKENSPEED_KERNEL_BACKEND", "cuda")
    monkeypatch.setattr(setuptools, "setup", lambda **_kwargs: None)
    setup_namespace = runpy.run_path(str(SETUP_PY))

    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text(
        "-rsecond.txt\n--extra-index-url https://example.invalid/simple\n"
        "first-package==1\n",
        encoding="utf-8",
    )
    second.write_text(
        "--requirement=first.txt\n--find-links https://example.invalid/wheels\n"
        "second-package>=2\n",
        encoding="utf-8",
    )

    assert setup_namespace["_read_requirements"](first) == [
        "second-package>=2",
        "first-package==1",
    ]


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_sdist_includes_requirements_and_python_sources(
    tmp_path, monkeypatch, backend
) -> None:
    source = tmp_path / "python"
    dist_dir = tmp_path / "dist"
    shutil.copytree(SETUP_PY.parent, source)
    dist_dir.mkdir()
    monkeypatch.setenv("TOKENSPEED_KERNEL_BACKEND", backend)
    monkeypatch.setenv("TOKENSPEED_KERNEL_GIT_SHA", "test")
    monkeypatch.chdir(source)

    archive_name = build_meta.build_sdist(str(dist_dir))

    with tarfile.open(dist_dir / archive_name) as archive:
        archived_files = {
            name.split("/", maxsplit=1)[1] for name in archive.getnames() if "/" in name
        }
    expected_files = {
        "_build_backend.py",
        *(f"requirements/{path.name}" for path in REQUIREMENTS_DIR.glob("*.txt")),
    }
    expected_files.update(
        path.relative_to(source).as_posix()
        for path in (source / "tokenspeed_kernel").rglob("*.py")
    )
    expected_files.update(
        {
            "tokenspeed_kernel/thirdparty/gluon_petit/LICENSE.txt",
            "tokenspeed_kernel/thirdparty/gluon_petit/README.md",
            "tokenspeed_kernel/thirdparty/gluon_petit/lib/pybind/bindings.cc",
            "tokenspeed_kernel/thirdparty/gluon_petit/lib/pybind/pybind.h",
            "tokenspeed_kernel/thirdparty/gluon_petit/lib/pybind/vmm_symmetric_heap.cc",
            "tokenspeed_kernel/thirdparty/gluon_petit/lib/moe/rocm/mega_moe/"
            "mega_moe_two_stage_kernel.py",
            "tokenspeed_kernel/thirdparty/gluon_petit/petit_kernel/__init__.py",
        }
    )
    expected_files.update(
        f"tokenspeed_kernel/thirdparty/cuda/csrc/{name}"
        for name in (
            "full_vocab_scoring.cu",
            "full_vocab_scoring_topk.cuh",
            "full_vocab_scoring_LICENSE",
        )
    )
    assert expected_files <= archived_files


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_wheel_includes_python_sources(tmp_path, monkeypatch, backend) -> None:
    source = tmp_path / "python"
    shutil.copytree(
        SETUP_PY.parent,
        source,
        ignore=shutil.ignore_patterns(
            "build", "dist", "*.egg-info", "__pycache__", "objs"
        ),
    )
    monkeypatch.chdir(source)
    kwargs = _capture_setup_kwargs(monkeypatch, backend)
    # Exercise wheel assembly without compiling GPU binaries or installing deps.
    monkeypatch.setattr(kwargs["cmdclass"]["build_native"], "run", lambda self: None)
    distribution = setuptools.Distribution(kwargs)
    distribution.script_name = str(source / "setup.py")
    command = distribution.get_command_obj("bdist_wheel")
    command.dist_dir = str(tmp_path / "dist")
    command.ensure_finalized()
    command.run()

    [wheel] = (tmp_path / "dist").glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        archived_files = set(archive.namelist())
    expected_files = {
        path.relative_to(source).as_posix()
        for path in (source / "tokenspeed_kernel").rglob("*.py")
    }
    expected_files.update(
        f"tokenspeed_kernel/thirdparty/cuda/csrc/{name}"
        for name in (
            "full_vocab_scoring.cu",
            "full_vocab_scoring_topk.cuh",
            "full_vocab_scoring_LICENSE",
        )
    )
    assert expected_files <= archived_files


def test_cuda_include_dirs_prefer_complete_toolkit_headers(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("TOKENSPEED_KERNEL_BACKEND", "cuda")
    monkeypatch.setattr(setuptools, "setup", lambda **_kwargs: None)
    setup_namespace = runpy.run_path(str(SETUP_PY))

    cuda_root = tmp_path / "cuda"
    cuda_include = cuda_root / "include"
    cuda_include.mkdir(parents=True)
    (cuda_include / "cuda_runtime.h").touch()
    (cuda_include / "cublas_v2.h").touch()

    site_packages = tmp_path / "site-packages"
    wheel_include = site_packages / "nvidia" / "cu13" / "include"
    wheel_include.mkdir(parents=True)
    (wheel_include / "cuda_runtime.h").touch()
    (wheel_include / "cublas_v2.h").touch()

    builder = setup_namespace["CudaKernelBuilder"]([], verbose=False)
    monkeypatch.setattr(builder, "_cuda_toolkit_roots", lambda: iter([cuda_root]))
    monkeypatch.setattr(builder, "_site_paths", lambda: iter([site_packages]))

    include_dirs = builder._resolve_include_dirs()

    assert str(cuda_include) in include_dirs
    assert str(wheel_include) not in include_dirs


def test_cuda_include_dirs_fall_back_from_partial_toolkit(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("TOKENSPEED_KERNEL_BACKEND", "cuda")
    monkeypatch.setattr(setuptools, "setup", lambda **_kwargs: None)
    setup_namespace = runpy.run_path(str(SETUP_PY))

    cuda_root = tmp_path / "cuda"
    cuda_include = cuda_root / "include"
    cuda_include.mkdir(parents=True)
    (cuda_include / "cuda_runtime.h").touch()

    site_packages = tmp_path / "site-packages"
    wheel_include = site_packages / "nvidia" / "cu13" / "include"
    wheel_include.mkdir(parents=True)
    (wheel_include / "cuda_runtime.h").touch()
    (wheel_include / "cublas_v2.h").touch()

    builder = setup_namespace["CudaKernelBuilder"]([], verbose=False)
    monkeypatch.setattr(builder, "_cuda_toolkit_roots", lambda: iter([cuda_root]))
    monkeypatch.setattr(builder, "_site_paths", lambda: iter([site_packages]))

    include_dirs = builder._resolve_include_dirs()

    assert str(cuda_include) not in include_dirs
    assert str(wheel_include) in include_dirs


@pytest.mark.parametrize(
    ("launcher", "expected_prefix"),
    [
        (None, []),
        ("ccache", ["ccache"]),
        ("ccache --verbose", ["ccache", "--verbose"]),
    ],
)
def test_cuda_compile_command_preserves_optional_launcher(
    launcher, expected_prefix, monkeypatch
) -> None:
    monkeypatch.setenv("TOKENSPEED_KERNEL_BACKEND", "cuda")
    if launcher is None:
        monkeypatch.delenv("TOKENSPEED_KERNEL_NVCC_LAUNCHER", raising=False)
    else:
        monkeypatch.setenv("TOKENSPEED_KERNEL_NVCC_LAUNCHER", launcher)
    monkeypatch.setattr(setuptools, "setup", lambda **_kwargs: None)
    setup_namespace = runpy.run_path(str(SETUP_PY))
    calls = []
    monkeypatch.setattr(subprocess, "check_call", calls.append)

    builder = setup_namespace["CudaKernelBuilder"]([], verbose=False)
    builder._compile_one(
        "source.cu",
        "source.o",
        ["-O3"],
        ["/cuda/include"],
        ["--use_fast_math"],
    )

    assert calls == [
        expected_prefix
        + [
            setup_namespace["NVCC"],
            "-O3",
            "--use_fast_math",
            "-I/cuda/include",
            "-c",
            "source.cu",
            "-o",
            "source.o",
        ]
    ]


def _load_build_backend():
    backend_path = SETUP_PY.parent / "_build_backend.py"
    spec = importlib.util.spec_from_file_location(
        "_test_tokenspeed_kernel_build_backend", backend_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pep517_backend_declares_cuda_build_requires_without_pip(monkeypatch) -> None:
    monkeypatch.chdir(SETUP_PY.parent)
    pyproject = tomllib.loads((SETUP_PY.parent / "pyproject.toml").read_text())
    build_system = pyproject["build-system"]
    assert build_system["build-backend"] == "_build_backend"
    assert build_system["backend-path"] == ["."]
    assert not any(
        canonicalize_name(Requirement(req).name) == "pip"
        for req in build_system["requires"]
    )

    backend = _load_build_backend()
    cuda_reqs = set(_direct_requirements(REQUIREMENTS_DIR / "cuda.txt"))

    monkeypatch.setenv("TOKENSPEED_KERNEL_BACKEND", "cuda")
    monkeypatch.delenv("TOKENSPEED_KERNEL_CUDA_VARIANT", raising=False)
    for hook in (
        backend.get_requires_for_build_wheel,
        backend.get_requires_for_build_editable,
    ):
        assert cuda_reqs <= set(hook())

    monkeypatch.setenv("TOKENSPEED_KERNEL_CUDA_VARIANT", "cu129")
    for hook in (
        backend.get_requires_for_build_wheel,
        backend.get_requires_for_build_editable,
    ):
        names = {canonicalize_name(Requirement(req).name) for req in hook()}
        assert {"torch", "flashinfer-python"}.isdisjoint(names)

    monkeypatch.delenv("TOKENSPEED_KERNEL_CUDA_VARIANT", raising=False)
    for target in ("rocm", "npu"):
        monkeypatch.setenv("TOKENSPEED_KERNEL_BACKEND", target)
        for hook in (
            backend.get_requires_for_build_wheel,
            backend.get_requires_for_build_editable,
        ):
            names = {canonicalize_name(Requirement(req).name) for req in hook()}
            assert {"torch", "flashinfer-python"}.isdisjoint(names)


def test_pep517_wheel_and_editable_builds_skip_nested_pip(
    tmp_path, monkeypatch
) -> None:
    backend = _load_build_backend()
    monkeypatch.setenv("TOKENSPEED_KERNEL_BACKEND", "cuda")
    monkeypatch.delenv("TOKENSPEED_KERNEL_CUDA_VARIANT", raising=False)

    setup_kwargs = _capture_setup_kwargs(monkeypatch, "cuda")
    distribution = setuptools.Distribution(setup_kwargs)
    build_native = setup_kwargs["cmdclass"]["build_native"](distribution)
    built_ext = []
    monkeypatch.setattr(build_native, "run_command", built_ext.append)
    monkeypatch.setattr(
        subprocess,
        "check_call",
        lambda *args, **kwargs: pytest.fail(f"unexpected subprocess call: {args}"),
    )

    def fake_build(wheel_directory, config_settings=None, metadata_directory=None):
        build_native.run()
        return "tokenspeed_kernel.whl"

    monkeypatch.setattr(backend._orig, "build_wheel", fake_build)
    monkeypatch.setattr(backend._orig, "build_editable", fake_build)

    assert backend.build_wheel(str(tmp_path)) == "tokenspeed_kernel.whl"
    assert backend.build_editable(str(tmp_path)) == "tokenspeed_kernel.whl"
    assert built_ext == ["build_ext", "build_ext"]


def test_build_reload_rejects_unknown_groups_or_installed_output(monkeypatch, tmp_path):
    # Exercise the actual output path even on hosts without a CUDA installation.
    for name in ("setup.py", "_build_backend.py"):
        shutil.copyfile(SETUP_PY.parent / name, tmp_path / name)
    shutil.copytree(REQUIREMENTS_DIR, tmp_path / "requirements")
    command = _capture_setup_kwargs(monkeypatch, "cuda", tmp_path / "setup.py")[
        "cmdclass"
    ]["build_reload"]
    build = command(setuptools.Distribution())
    build.groups = "rope,missing"
    with pytest.raises(ValueError, match="missing"):
        build.ensure_finalized()

    build.groups = "rope"
    build.ensure_finalized()
    monkeypatch.setenv("TOKENSPEED_RELOAD_DIR", "relative")
    with pytest.raises(ValueError, match="absolute directory"):
        build.run()

    installed = tmp_path / "tokenspeed_kernel/thirdparty/cuda/objs/rope"
    installed.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(installed, target_is_directory=True)
    monkeypatch.setenv("TOKENSPEED_RELOAD_DIR", str(alias))
    with pytest.raises(ValueError, match="installed CUDA"):
        build.run()
