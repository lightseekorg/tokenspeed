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


@pytest.mark.parametrize("ut_exit_code", [0, 1])
@pytest.mark.parametrize("runner", ["amd-mi35x-1gpu-test", "b200-1gpu"])
def test_pipeline_configures_runtime_after_install_and_cleans_up(
    tmp_path, ut_exit_code, runner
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
        f"sys.exit({ut_exit_code})\n"
    )
    task = {
        "api_version": "ci.tokenspeed.io/v1",
        "name": "rocm-runtime",
        "type": "ut",
        "workflow_stage": "unit-test",
        "triggers": ["manual"],
        "runner": {"labels": [runner]},
        "env": {
            "PYTHONPATH": str(bundle),
            "SLURM_JOB_ID": tmp_path.name,
            "LD_LIBRARY_PATH": inherited,
        },
        "install": ["cp -r prepared bundle"],
        "ut": {"commands": ["python3 check_runtime.py"]},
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
