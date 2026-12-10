#!/usr/bin/env python3
"""Verify pinned ROCm packages and prepare their build/runtime environment."""

import importlib
import importlib.metadata
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def _installed_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _require_exact(errors: list[str], distribution: str, expected: str) -> None:
    actual = _installed_version(distribution)
    if actual != expected:
        errors.append(
            f"{distribution}: expected {expected}, found {actual or 'missing'}"
        )


def _verify_mi450_sdk(uv_version: str, rocm_version: str) -> list[str]:
    errors: list[str] = []
    _require_exact(errors, "uv", uv_version)
    for distribution in (
        "rocm",
        "rocm-sdk-core",
        "rocm-sdk-devel",
        "rocm-sdk-libraries",
        "rocm-sdk-device-gfx1250",
    ):
        _require_exact(errors, distribution, rocm_version)

    pytest_version = _installed_version("pytest")
    match = re.match(r"(\d+)", pytest_version or "")
    if match is None or int(match.group(1)) < 9:
        errors.append(f"pytest: expected >=9, found {pytest_version or 'missing'}")
    for distribution in ("pytest-reportlog", "pytest-timeout", "pytest-xdist"):
        if _installed_version(distribution) is None:
            errors.append(f"{distribution}: missing")
    return errors


def _verify_torch(
    torch_version: str, torchvision_version: str, device_requirement: str
) -> list[str]:
    errors: list[str] = []
    for module_name, expected in (
        ("torch", torch_version),
        ("torchvision", torchvision_version),
    ):
        # A public version such as 2.14.0 is shared by the ROCm, CUDA, and CPU
        # builds, so only the local tag (+rocm7.2) identifies the stack.
        if "+" not in expected:
            errors.append(
                f"{module_name}: pin {expected} must include the local build "
                "tag, such as +rocm7.2"
            )
            continue
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            errors.append(f"{module_name}: import failed: {exc}")
            continue
        actual = getattr(module, "__version__", "")
        if actual != expected:
            errors.append(f"{module_name}: expected {expected}, found {actual}")

    if device_requirement:
        distribution, separator, expected = device_requirement.partition("==")
        if not separator or not distribution or not expected:
            errors.append(
                f"device package must be an exact requirement: {device_requirement}"
            )
        else:
            _require_exact(errors, distribution, expected)
    return errors


def _pinned_version(requirements_path: Path, distribution: str) -> str | None:
    # The version of a plain `name==version` line. The checker uses only the
    # standard library, so it does not parse other requirement forms.
    for line in requirements_path.read_text(encoding="utf-8").splitlines():
        requirement = line.split("#", 1)[0].strip()
        match = re.fullmatch(r"([A-Za-z0-9._-]+)\s*==\s*(\S+)", requirement)
        if match and re.sub(r"[-_.]+", "-", match[1]).lower() == distribution:
            return match[2]
    return None


def _verify_mooncake(requirements_path: str) -> list[str]:
    # Both Mooncake builds install the same mooncake package, so check
    # distributions: the module cannot tell them apart.
    expected = _pinned_version(Path(requirements_path), "tokenspeed-mooncake-rocm")
    if expected is None:
        return [f"{requirements_path} must pin tokenspeed-mooncake-rocm==<version>"]
    errors: list[str] = []
    _require_exact(errors, "tokenspeed-mooncake-rocm", expected)
    twin_version = _installed_version("tokenspeed-mooncake")
    if twin_version is not None:
        errors.append(
            f"tokenspeed-mooncake {twin_version} must not be installed: it "
            "provides the same mooncake package as tokenspeed-mooncake-rocm; "
            "uninstall both, then reinstall only tokenspeed-mooncake-rocm"
        )
    return errors


def rocm_build_env(env: dict[str, str]) -> dict[str, str]:
    """Use the explicitly selected SDK, TheRock SDK, or the installed hipcc."""
    build_env = dict(env)
    root = env.get("ROCM_HOME") or env.get("ROCM_PATH")
    if not root:
        sdk = shutil.which("rocm-sdk", path=env.get("PATH", ""))
        if sdk:
            root = subprocess.run(
                [sdk, "path", "--root"],
                env=env,
                check=True,
                stdout=subprocess.PIPE,
                text=True,
            ).stdout.strip()
            if not root:
                raise RuntimeError("rocm-sdk returned an empty SDK path")
        else:
            hipcc = shutil.which("hipcc", path=env.get("PATH", ""))
            if not hipcc:
                raise RuntimeError("A ROCm development SDK with hipcc is required")
            root = str(Path(hipcc).parent.parent)
    compiler = Path(root) / "bin" / "hipcc"
    if not compiler.is_file() or not os.access(compiler, os.X_OK):
        raise RuntimeError(f"Selected ROCm SDK has no executable hipcc: {compiler}")
    build_env.update(
        ROCM_HOME=root,
        ROCM_PATH=root,
        PATH=f"{Path(root) / 'bin'}{':' + env['PATH'] if env.get('PATH') else ''}",
        TMS_PLATFORM="hip",
    )
    return build_env


def install_rocm_memory_saver(requirements_path: Path) -> None:
    """Rebuild the pinned allocator even if a CUDA or older HIP build exists."""
    version = _pinned_version(requirements_path, "torch-memory-saver")
    if version is None:
        raise ValueError(f"{requirements_path} must pin torch_memory_saver==<version>")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--force-reinstall",
            "--no-deps",
            "--no-binary=torch_memory_saver",
            "--no-cache-dir",
            "--no-build-isolation",
            f"torch_memory_saver=={version}",
        ],
        env=rocm_build_env(dict(os.environ)),
        check=True,
    )


def _remove_runtime_aliases(runtime_dir: Path, keep: set[str]) -> None:
    """Remove only HIP/HSA aliases owned by this helper, preserving other files."""
    if not runtime_dir.exists():
        return
    for alias in runtime_dir.iterdir():
        if (
            alias.name not in keep
            and alias.is_symlink()
            and re.fullmatch(
                r"(?:libamdhip64\.so|libhsa-runtime64\.so)(?:\.[0-9]+)?|torch",
                alias.name,
            )
        ):
            alias.unlink()


def configure_rocm_runtime(torch_lib: Path, runtime_dir: Path) -> str:
    """Resolve versioned HIP/HSA names to the libraries shipped with Torch.

    Source-built extensions request SONAMEs, while ROCm Torch wheels can ship
    only unversioned filenames. Without aliases the loader can bring in a
    second runtime from the system SDK before Torch is imported. Environments
    using a unified SDK (including TheRock) need no aliases when Torch bundles
    neither library. Return the library search path for a new subprocess.
    """
    libraries = [torch_lib / name for name in ("libamdhip64.so", "libhsa-runtime64.so")]
    if not any(library.is_file() for library in libraries):
        _remove_runtime_aliases(runtime_dir, keep=set())
        return ""
    aliases: dict[str, Path] = {}
    for library in libraries:
        dynamic = subprocess.run(
            ["readelf", "-d", str(library)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        match = re.search(r"\(SONAME\).*\[([^]]+)\]", dynamic)
        if (
            match is None
            or re.fullmatch(rf"{re.escape(library.name)}\.[0-9]+", match[1]) is None
        ):
            raise ValueError(f"{library}: expected a versioned HIP/HSA SONAME")
        # Use the actual ABI major, never an alias to a different HIP version.
        aliases[library.name] = library.resolve()
        aliases[match[1]] = library.resolve()
    aliases["torch"] = torch_lib.resolve()
    runtime_dir.mkdir(parents=True, exist_ok=True)
    # Refuse to overwrite caller-owned regular files before changing any links.
    for name in aliases:
        alias = runtime_dir / name
        if alias.exists() and not alias.is_symlink():
            raise FileExistsError(f"Runtime alias would replace a non-symlink: {alias}")
    _remove_runtime_aliases(runtime_dir, keep=set(aliases))
    for name, target in aliases.items():
        alias = runtime_dir / name
        if alias.is_symlink():
            if alias.resolve() == target:
                continue
            alias.unlink()
        alias.symlink_to(target)
    return f"{runtime_dir}:{runtime_dir / 'torch'}"


def _installed_rocm_runtime(runtime_dir: Path) -> str:
    spec = importlib.util.find_spec("torch")
    if spec is None or spec.origin is None:
        raise RuntimeError(
            "Torch must be installed before configuring the ROCm runtime"
        )
    return configure_rocm_runtime(Path(spec.origin).parent / "lib", runtime_dir)


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[1] == "memory-saver":
        install_rocm_memory_saver(Path(argv[2]))
        return 0
    if len(argv) == 3 and argv[1] == "runtime":
        print(_installed_rocm_runtime(Path(argv[2])))
        return 0
    if len(argv) == 4 and argv[1] == "mi450-sdk":
        errors = _verify_mi450_sdk(argv[2], argv[3])
    elif len(argv) == 5 and argv[1] == "torch":
        errors = _verify_torch(argv[2], argv[3], argv[4])
    elif len(argv) == 3 and argv[1] == "mooncake":
        errors = _verify_mooncake(argv[2])
    else:
        print(
            "usage: verify_rocm_stack.py mi450-sdk <uv-version> <rocm-version>\n"
            "   or: verify_rocm_stack.py torch <torch-version> "
            "<torchvision-version> <device-requirement>\n"
            "   or: verify_rocm_stack.py mooncake <rocm-thirdparty.txt>\n"
            "   or: verify_rocm_stack.py runtime <alias-directory>\n"
            "   or: verify_rocm_stack.py memory-saver <rocm-thirdparty.txt>",
            file=sys.stderr,
        )
        return 2

    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
