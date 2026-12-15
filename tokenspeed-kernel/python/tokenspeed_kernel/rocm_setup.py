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

"""Install the HIP allocator and resolve Torch runtime libraries for ROCm.

Usable from an installed kernel package, or directly from a source checkout
before the kernel package is installed. No CI environment is required.
"""

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def _pinned_version(requirements_path: Path, distribution: str) -> str | None:
    # The version of a plain `name==version` line. The helper uses only the
    # standard library, so it does not parse other requirement forms.
    for line in requirements_path.read_text(encoding="utf-8").splitlines():
        requirement = line.split("#", 1)[0].strip()
        match = re.fullmatch(r"([A-Za-z0-9._-]+)\s*==\s*(\S+)", requirement)
        if match and re.sub(r"[-_.]+", "-", match[1]).lower() == distribution:
            return match[2]
    return None


def rocm_build_env(env: dict[str, str]) -> dict[str, str]:
    """Return a copy of ``env`` configured for a HIP build with an available SDK."""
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


def install_rocm_memory_saver(version: str) -> None:
    """Install ``version`` from source for HIP, replacing any existing allocator."""
    if not re.fullmatch(r"[0-9][A-Za-z0-9.+]*", version):
        raise ValueError(f"Expected an exact memory-saver version, got {version!r}")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    install = actions.add_parser(
        "install", help="Replace the allocator with a HIP source build"
    )
    version = install.add_mutually_exclusive_group(required=True)
    version.add_argument("--version", help="Exact torch_memory_saver version")
    version.add_argument(
        "--requirements", type=Path, help="ROCm third-party requirements file"
    )
    runtime = actions.add_parser(
        "runtime", help="Print the HIP/HSA library search path"
    )
    runtime.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "install":
        version = args.version
        if args.requirements is not None:
            version = _pinned_version(args.requirements, "torch-memory-saver")
            if version is None:
                parser.error("requirements must pin torch_memory_saver==<version>")
        install_rocm_memory_saver(version)
    else:
        print(_installed_rocm_runtime(args.directory))


if __name__ == "__main__":
    main()
