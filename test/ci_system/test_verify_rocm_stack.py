import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement

CHECKER = Path(__file__).with_name("verify_rocm_stack.py")


def write_distribution(root: Path, name: str, version: str) -> None:
    normalized = re.sub(r"[-_.]+", "_", name)
    dist_info = root / f"{normalized}-{version}.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    )


def run_checker(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(root)}
    return subprocess.run(
        [sys.executable, "-S", str(CHECKER), *args],
        env=env,
        capture_output=True,
        text=True,
    )


def populate_mi450_stack(root: Path, rocm_version: str) -> None:
    versions = {
        "uv": "0.9.26",
        "pytest": "9.2.0",
        "pytest-reportlog": "1.0.0",
        "pytest-timeout": "2.4.0",
        "pytest-xdist": "3.8.0",
        "rocm": rocm_version,
        "rocm-sdk-core": rocm_version,
        "rocm-sdk-devel": rocm_version,
        "rocm-sdk-libraries": rocm_version,
        "rocm-sdk-device-gfx1250": rocm_version,
    }
    for name, version in versions.items():
        write_distribution(root, name, version)


@pytest.mark.parametrize("rocm_version", ["10.3.0a20261107", "10.3.0a20261108"])
def test_mi450_sdk_requires_the_exact_rocm_nightly(tmp_path, rocm_version):
    populate_mi450_stack(tmp_path, rocm_version)

    result = run_checker(tmp_path, "mi450-sdk", "0.9.26", "10.3.0a20261107")

    assert (result.returncode == 0) == (rocm_version == "10.3.0a20261107")
    if result.returncode:
        assert "expected 10.3.0a20261107" in result.stderr


def populate_torch_stack(
    root: Path, torch_version: str, torchvision_version: str
) -> None:
    (root / "torch.py").write_text(f'__version__ = "{torch_version}"\n')
    (root / "torchvision.py").write_text(f'__version__ = "{torchvision_version}"\n')
    write_distribution(root, "amd-torch-device-gfx1250", torch_version)


@pytest.mark.parametrize("installed_tag", ["rocm7.2", "rocm7.1", "cpu"])
def test_torch_reuses_only_the_pinned_build(tmp_path, installed_tag):
    populate_torch_stack(tmp_path, f"2.14.0+{installed_tag}", f"0.29.0+{installed_tag}")

    result = run_checker(tmp_path, "torch", "2.14.0+rocm7.2", "0.29.0+rocm7.2", "")

    assert (result.returncode == 0) == (installed_tag == "rocm7.2"), result.stderr
    if result.returncode:
        expected = f"torch: expected 2.14.0+rocm7.2, found 2.14.0+{installed_tag}"
        assert expected in result.stderr


def test_torch_rejects_a_public_version_pin(tmp_path):
    populate_torch_stack(tmp_path, "2.14.0+rocm7.2", "0.29.0+rocm7.2")

    result = run_checker(tmp_path, "torch", "2.14.0", "0.29.0", "")

    assert result.returncode == 1
    for pin in ("torch: pin 2.14.0", "torchvision: pin 0.29.0"):
        assert f"{pin} must include the local build tag" in result.stderr


def test_torch_requires_an_exact_local_version_and_device_package(tmp_path):
    populate_torch_stack(
        tmp_path,
        "2.14.0+rocm10.3.0a20261107",
        "0.29.0+rocm10.3.0a20261107",
    )

    result = run_checker(
        tmp_path,
        "torch",
        "2.14.0+rocm10.3.0a20261108",
        "0.29.0+rocm10.3.0a20261108",
        "amd-torch-device-gfx1250==2.14.0+rocm10.3.0a20261108",
    )

    assert result.returncode == 1
    assert "torch: expected 2.14.0+rocm10.3.0a20261108" in result.stderr
    assert "amd-torch-device-gfx1250" in result.stderr


ROCM_MOONCAKE = "0.3.13.post20261119"
KERNEL_ROCM_REQUIREMENTS = (
    CHECKER.parents[2] / "tokenspeed-kernel/python/requirements/rocm-thirdparty.txt"
)


def write_rocm_requirements(root: Path, *lines: str) -> Path:
    path = root / "rocm-thirdparty.txt"
    path.write_text("".join(f"{line}\n" for line in lines))
    return path


@pytest.mark.parametrize(
    "installed",
    # The pinned release; a newer release; nothing installed.
    [ROCM_MOONCAKE, "0.3.13.post20261201", None],
)
def test_mooncake_requires_the_pinned_rocm_distribution(tmp_path, installed):
    requirements = write_rocm_requirements(
        tmp_path,
        "tokenspeed-kernel-amd>=0.1.4",
        "# Mooncake's ROCm build.",
        f"tokenspeed-mooncake-rocm=={ROCM_MOONCAKE}",
    )
    if installed is not None:
        write_distribution(tmp_path, "tokenspeed-mooncake-rocm", installed)

    result = run_checker(tmp_path, "mooncake", str(requirements))

    assert (result.returncode == 0) == (installed == ROCM_MOONCAKE), result.stderr
    if result.returncode:
        expected = (
            f"tokenspeed-mooncake-rocm: expected {ROCM_MOONCAKE}, "
            f"found {installed or 'missing'}"
        )
        assert expected in result.stderr


@pytest.mark.parametrize("rocm_installed", [True, False])
@pytest.mark.parametrize(
    "twin",
    # PyPI's CUDA build, and a former ROCm nightly build under the same name.
    [ROCM_MOONCAKE, "0.3.13.post20261119+rocm7.2"],
)
def test_mooncake_rejects_tokenspeed_mooncake(tmp_path, twin, rocm_installed):
    # Both distributions install the mooncake package, so either version of
    # tokenspeed-mooncake overwrites or replaces the ROCm build's files.
    requirements = write_rocm_requirements(
        tmp_path, f"tokenspeed-mooncake-rocm=={ROCM_MOONCAKE}"
    )
    if rocm_installed:
        write_distribution(tmp_path, "tokenspeed-mooncake-rocm", ROCM_MOONCAKE)
    write_distribution(tmp_path, "tokenspeed-mooncake", twin)

    result = run_checker(tmp_path, "mooncake", str(requirements))

    assert result.returncode == 1
    assert f"tokenspeed-mooncake {twin} must not be installed" in result.stderr
    assert ("tokenspeed-mooncake-rocm: expected" in result.stderr) != rocm_installed


@pytest.mark.parametrize(
    "pin",
    # No ROCm pin, only the CUDA build's; a range instead of an exact pin.
    [
        f"tokenspeed-mooncake=={ROCM_MOONCAKE}",
        f"tokenspeed-mooncake-rocm>={ROCM_MOONCAKE}",
    ],
)
def test_mooncake_requires_an_exact_rocm_pin(tmp_path, pin):
    requirements = write_rocm_requirements(tmp_path, pin)
    write_distribution(tmp_path, "tokenspeed-mooncake-rocm", ROCM_MOONCAKE)

    result = run_checker(tmp_path, "mooncake", str(requirements))

    assert result.returncode == 1
    assert "must pin tokenspeed-mooncake-rocm==<version>" in result.stderr


def test_mooncake_accepts_the_kernel_rocm_pin(tmp_path):
    # The ROCm installs pass the kernel's requirements file itself.
    pins = [
        Requirement(line)
        for line in KERNEL_ROCM_REQUIREMENTS.read_text().splitlines()
        if line.startswith("tokenspeed-mooncake")
    ]
    assert [pin.name for pin in pins] == ["tokenspeed-mooncake-rocm"]
    (specifier,) = pins[0].specifier
    assert specifier.operator == "=="
    write_distribution(tmp_path, "tokenspeed-mooncake-rocm", specifier.version)

    result = run_checker(tmp_path, "mooncake", str(KERNEL_ROCM_REQUIREMENTS))

    assert result.returncode == 0, result.stderr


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
    from verify_rocm_stack import configure_rocm_runtime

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
    from verify_rocm_stack import configure_rocm_runtime

    runtime_dir = tmp_path / "runtime"
    assert configure_rocm_runtime(tmp_path / "torch-lib", runtime_dir) == ""
    assert not runtime_dir.exists()


def test_rocm_runtime_rejects_incomplete_bundle(tmp_path):
    from verify_rocm_stack import configure_rocm_runtime

    torch_lib = tmp_path / "torch-lib"
    torch_lib.mkdir()
    build_shared_library(torch_lib / "libamdhip64.so", "libamdhip64.so.7", 42)
    with pytest.raises(subprocess.CalledProcessError):
        configure_rocm_runtime(torch_lib, tmp_path / "runtime")


def test_rocm_runtime_rejects_unexpected_soname(tmp_path):
    from verify_rocm_stack import configure_rocm_runtime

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

    helper = tmp_path / "test/ci_system/verify_rocm_stack.py"
    helper.parent.mkdir(parents=True)
    shutil.copyfile(CHECKER, helper)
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
    from verify_rocm_stack import rocm_build_env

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
    from verify_rocm_stack import rocm_build_env

    with pytest.raises(RuntimeError, match="development SDK"):
        rocm_build_env({"PATH": str(tmp_path)})
    with pytest.raises(RuntimeError, match="no executable hipcc"):
        rocm_build_env({"ROCM_HOME": str(tmp_path), "PATH": ""})


@pytest.mark.parametrize("new_major", [7, 8, None])
def test_rocm_runtime_refreshes_changed_bundles(tmp_path, new_major):
    from verify_rocm_stack import configure_rocm_runtime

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
    from verify_rocm_stack import configure_rocm_runtime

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


def test_memory_saver_replaces_installed_cuda_wheel_from_source(tmp_path):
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
    subprocess.run(
        [str(python), str(CHECKER), "memory-saver", str(KERNEL_ROCM_REQUIREMENTS)],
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
