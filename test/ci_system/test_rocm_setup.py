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

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROCM_SETUP = (
    Path(__file__).resolve().parents[2]
    / "tokenspeed-kernel/python/tokenspeed_kernel/rocm_setup.py"
)
KERNEL_ROCM_REQUIREMENTS = ROCM_SETUP.parents[1] / "requirements/rocm-thirdparty.txt"
sys.path.insert(0, str(ROCM_SETUP.parent))


def build_shared_library(path: Path, soname: str, value: int) -> None:
    subprocess.run(
        [
            "cc",
            "-shared",
            "-fPIC",
            "-x",
            "c",
            "-",
            f"-Wl,-soname,{soname}",
            "-o",
            str(path),
        ],
        input=f"int runtime_version(void) {{ return {value}; }}\n",
        text=True,
        check=True,
        capture_output=True,
    )


@pytest.mark.parametrize("hip_major", [6, 7])
def test_rocm_runtime_aliases_load_the_bundled_objects(tmp_path, hip_major):
    from rocm_setup import configure_rocm_runtime

    torch_lib = tmp_path / "torch-lib"
    torch_lib.mkdir()
    system_lib = tmp_path / "system-lib"
    system_lib.mkdir()
    runtime_dir = tmp_path / "runtime"
    names = [("libamdhip64.so", str(hip_major)), ("libhsa-runtime64.so", "1")]
    for name, major in names:
        build_shared_library(torch_lib / name, f"{name}.{major}", 42)
        build_shared_library(system_lib / f"{name}.{major}", f"{name}.{major}", 99)
    library_path = configure_rocm_runtime(torch_lib, runtime_dir)
    # Repeated setup must preserve the aliases; a versioned load and Torch's
    # absolute load must refer to the same object, not the system's second copy.
    assert configure_rocm_runtime(torch_lib, runtime_dir) == library_path
    for name, major in names:
        script = (
            "import ctypes\n"
            f"versioned = ctypes.CDLL('{name}.{major}')\n"
            f"bundled = ctypes.CDLL({str(torch_lib / name)!r})\n"
            "assert versioned.runtime_version() == 42\n"
            "assert versioned._handle == bundled._handle\n"
        )
        subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "LD_LIBRARY_PATH": f"{library_path}:{system_lib}"},
            check=True,
        )
    other_major = 6 if hip_major == 7 else 7
    assert not (runtime_dir / f"libamdhip64.so.{other_major}").exists()


def test_rocm_runtime_leaves_unified_sdk_environment_unchanged(tmp_path):
    from rocm_setup import configure_rocm_runtime

    runtime_dir = tmp_path / "runtime"
    assert configure_rocm_runtime(tmp_path / "torch-lib", runtime_dir) == ""
    assert not runtime_dir.exists()


def test_rocm_runtime_rejects_incomplete_bundle(tmp_path):
    from rocm_setup import configure_rocm_runtime

    torch_lib = tmp_path / "torch-lib"
    torch_lib.mkdir()
    build_shared_library(torch_lib / "libamdhip64.so", "libamdhip64.so.7", 42)
    with pytest.raises(subprocess.CalledProcessError):
        configure_rocm_runtime(torch_lib, tmp_path / "runtime")


def test_rocm_runtime_rejects_unexpected_soname(tmp_path):
    from rocm_setup import configure_rocm_runtime

    torch_lib = tmp_path / "torch-lib"
    torch_lib.mkdir()
    build_shared_library(torch_lib / "libamdhip64.so", "libwrong.so.7", 42)
    with pytest.raises(ValueError, match="expected a versioned HIP/HSA SONAME"):
        configure_rocm_runtime(torch_lib, tmp_path / "runtime")


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("ut_exit_code", [0, 1])
@pytest.mark.parametrize("runner", ["amd-mi35x-1gpu-test", "b200-1gpu"])
def test_pipeline_configures_runtime_after_install_and_cleans_up(
    tmp_path, ut_exit_code, runner, retry
):
    import json
    import shutil

    import pipeline
    import yaml

    helper = tmp_path / "tokenspeed-kernel/python/tokenspeed_kernel/rocm_setup.py"
    helper.parent.mkdir(parents=True)
    shutil.copyfile(ROCM_SETUP, helper)
    bundle = tmp_path / "bundle"
    prepared = tmp_path / "prepared"
    (prepared / "torch/lib").mkdir(parents=True)
    (prepared / "torch/__init__.py").touch()
    for name, major in [("libamdhip64.so", "7"), ("libhsa-runtime64.so", "1")]:
        build_shared_library(prepared / "torch/lib" / name, f"{name}.{major}", 42)
    # The install stage creates Torch; configuring its runtime before that
    # stage or only exporting from the install subprocess cannot pass this test.
    # Python startup warnings must stay on stderr, never in LD_LIBRARY_PATH.
    (prepared / "sitecustomize.py").write_text(
        "import sys; print('runtime startup warning', file=sys.stderr)\n"
    )
    inherited = str(tmp_path / "inherited")
    load_checks = (
        "assert ctypes.CDLL('libamdhip64.so.7').runtime_version() == 42\n"
        "assert ctypes.CDLL('libhsa-runtime64.so.1').runtime_version() == 42\n"
        if runner.startswith("amd-")
        else f"assert os.environ['LD_LIBRARY_PATH'] == {inherited!r}\n"
    )
    (tmp_path / "check_runtime.py").write_text(
        "import ctypes, os, pathlib, sys\n"
        "pathlib.Path('library-path.txt').write_text(os.environ['LD_LIBRARY_PATH'])\n"
        f"{load_checks}"
        "paths = os.environ['LD_LIBRARY_PATH'].split(':')\n"
        "assert all('runtime startup warning' not in p for p in paths)\n"
        "assert len(paths) == len(set(paths))\n"
        "first = not pathlib.Path('attempted').exists()\n"
        "pathlib.Path('attempted').touch()\n"
        f"sys.exit(1 if {retry!r} and first else {ut_exit_code})\n"
    )
    task = {
        "api_version": "ci.tokenspeed.io/v1",
        "name": "rocm-runtime",
        "type": "eval",
        "workflow_stage": "model-test",
        "triggers": ["manual"],
        "runner": {"labels": [runner]},
        "env": {
            "PYTHONPATH": str(bundle),
            "SLURM_JOB_ID": tmp_path.name,
            "LD_LIBRARY_PATH": inherited,
        },
        "retries": int(retry),
        "install": [
            f"python3 -c \"import os; assert os.environ['LD_LIBRARY_PATH'] == {inherited!r}\"",
            "rm -rf bundle && cp -r prepared bundle",
        ],
        "eval": {"command": "python3 check_runtime.py"},
    }
    (tmp_path / "task.yaml").write_text(yaml.safe_dump(task))
    result_json = tmp_path / "result.json"
    result = pipeline.execute_task(
        config="task.yaml",
        runner=runner,
        work_dir=str(tmp_path),
        dry_run=False,
        print_plan=False,
        result_json=str(result_json),
        setup_mode="slurm",
    )
    assert result == ut_exit_code, result_json.read_text()
    assert json.loads(result_json.read_text())["ok"] == (ut_exit_code == 0)
    library_path = (tmp_path / "library-path.txt").read_text()
    assert not Path(library_path.split(":")[0]).exists()


@pytest.mark.parametrize("selection", ["ROCM_HOME", "ROCM_PATH", "therock", "hipcc"])
def test_memory_saver_build_uses_selected_sdk(tmp_path, selection):
    from rocm_setup import rocm_build_env

    sdk = tmp_path / "sdk"
    (sdk / "bin").mkdir(parents=True)
    compiler = sdk / "bin/hipcc"
    compiler.write_text("#!/bin/sh\nexit 0\n")
    compiler.chmod(0o755)
    tools = tmp_path / "tools"
    tools.mkdir()
    env = {"PATH": str(tools), "KEEP": "unchanged"}
    if selection == "therock":
        discovery = tools / "rocm-sdk"
        discovery.write_text(f"#!/bin/sh\nprintf '%s\\n' '{sdk}'\n")
        discovery.chmod(0o755)
    elif selection == "hipcc":
        env["PATH"] = str(sdk / "bin")
    else:
        env[selection] = str(sdk)
    original = dict(env)
    actual = rocm_build_env(env)
    assert actual["ROCM_HOME"] == actual["ROCM_PATH"] == str(sdk)
    assert actual["PATH"].split(":")[0] == str(sdk / "bin")
    assert actual["TMS_PLATFORM"] == "hip"
    assert actual["KEEP"] == "unchanged"
    assert env == original


def test_memory_saver_build_rejects_missing_compiler(tmp_path):
    from rocm_setup import rocm_build_env

    with pytest.raises(RuntimeError, match="development SDK"):
        rocm_build_env({"PATH": str(tmp_path)})
    with pytest.raises(RuntimeError, match="no executable hipcc"):
        rocm_build_env({"ROCM_HOME": str(tmp_path), "PATH": ""})


@pytest.mark.parametrize("new_major", [7, 8, None])
def test_rocm_runtime_refreshes_changed_bundles(tmp_path, new_major):
    from rocm_setup import configure_rocm_runtime

    runtime = tmp_path / "runtime"
    for version, major in [(1, 7), (2, new_major)]:
        bundle = tmp_path / f"torch-{version}"
        bundle.mkdir()
        if major is not None:
            for name, abi in [("libamdhip64.so", major), ("libhsa-runtime64.so", 1)]:
                build_shared_library(bundle / name, f"{name}.{abi}", version)
        path = configure_rocm_runtime(bundle, runtime)
        if version == 1:
            (runtime / "keep.txt").write_text("keep")
            (runtime / "other.so").symlink_to(bundle / "absent.so")
    assert (runtime / "keep.txt").read_text() == "keep"
    assert (runtime / "other.so").is_symlink()
    if new_major is None:
        assert path == ""
        assert not (runtime / "torch").is_symlink()
        assert not list(runtime.glob("libamdhip64.so*"))
    else:
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import ctypes; "
                f"assert ctypes.CDLL('libamdhip64.so.{new_major}').runtime_version() == 2; "
                "assert ctypes.CDLL('libhsa-runtime64.so.1').runtime_version() == 2",
            ],
            env={**os.environ, "LD_LIBRARY_PATH": path},
            check=True,
        )
        if new_major != 7:
            assert not (runtime / "libamdhip64.so.7").exists()


def test_rocm_runtime_preserves_conflicting_regular_file(tmp_path):
    from rocm_setup import configure_rocm_runtime

    bundle = tmp_path / "torch"
    bundle.mkdir()
    for name, abi in [("libamdhip64.so", 7), ("libhsa-runtime64.so", 1)]:
        build_shared_library(bundle / name, f"{name}.{abi}", 42)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    conflict = runtime / "libamdhip64.so.7"
    conflict.write_text("owned by caller")
    with pytest.raises(FileExistsError, match="non-symlink"):
        configure_rocm_runtime(bundle, runtime)
    assert conflict.read_text() == "owned by caller"


@pytest.mark.parametrize("version_source", ["requirements", "version"])
def test_memory_saver_replaces_installed_cuda_wheel_from_source(
    tmp_path, version_source
):
    """Exercise real offline pip installation; the tiny package stands in for HIP."""
    import json
    import tarfile
    import venv

    venv.EnvBuilder(with_pip=True).create(tmp_path / "venv")
    python = tmp_path / "venv/bin/python"
    source = tmp_path / "source"
    source.mkdir()
    (source / "pyproject.toml").write_text(
        '[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n'
    )
    # No compiler/GPU or package index is needed: the built module records which
    # SDK/platform pip passed to the source builder. A CUDA wheel of the same
    # version is both already installed and available beside the source archive.
    backend = """import json, os, pathlib, zipfile

def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    name = "torch_memory_saver-0.0.10-py3-none-any.whl"
    prefix = "torch_memory_saver-0.0.10.dist-info/"
    values = {key: os.environ.get(key) for key in ("TMS_PLATFORM", "ROCM_HOME", "ROCM_PATH")}
    with zipfile.ZipFile(pathlib.Path(wheel_directory) / name, "w") as wheel:
        wheel.writestr("torch_memory_saver.py", "BUILD = " + repr(values))
        wheel.writestr(prefix + "METADATA", "Metadata-Version: 2.1\\nName: torch_memory_saver\\nVersion: 0.0.10\\n")
        wheel.writestr(prefix + "WHEEL", "Wheel-Version: 1.0\\nGenerator: test\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n")
        wheel.writestr(prefix + "RECORD", "")
    return name
"""
    (source / "backend.py").write_text(backend)
    dist = tmp_path / "dist"
    dist.mkdir()
    with tarfile.open(dist / "torch_memory_saver-0.0.10.tar.gz", "w:gz") as archive:
        archive.add(source, arcname="torch_memory_saver-0.0.10")
    env = {
        **os.environ,
        "PIP_NO_INDEX": "1",
        "PIP_FIND_LINKS": str(dist),
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "TMS_PLATFORM": "cuda",
    }
    subprocess.run(
        [str(python), "-c", f"import backend; backend.build_wheel({str(dist)!r})"],
        cwd=source,
        env=env,
        check=True,
    )
    subprocess.run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--no-deps",
            "torch_memory_saver==0.0.10",
        ],
        env=env,
        check=True,
        capture_output=True,
    )
    inspect = [
        str(python),
        "-c",
        "import json, torch_memory_saver as m; print(json.dumps(m.BUILD))",
    ]
    assert (
        json.loads(subprocess.check_output(inspect, env=env))["TMS_PLATFORM"] == "cuda"
    )
    sdk = tmp_path / "sdk"
    (sdk / "bin").mkdir(parents=True)
    (sdk / "bin/hipcc").write_text("#!/bin/sh\nexit 0\n")
    (sdk / "bin/hipcc").chmod(0o755)
    env["ROCM_HOME"] = str(sdk)
    version_args = (
        ["--requirements", str(KERNEL_ROCM_REQUIREMENTS)]
        if version_source == "requirements"
        else ["--version", "0.0.10"]
    )
    subprocess.run(
        [str(python), str(ROCM_SETUP), "install", *version_args],
        env=env,
        check=True,
        capture_output=True,
    )
    actual = json.loads(subprocess.check_output(inspect, env=env))
    assert actual == {
        "TMS_PLATFORM": "hip",
        "ROCM_HOME": str(sdk),
        "ROCM_PATH": str(sdk),
    }
