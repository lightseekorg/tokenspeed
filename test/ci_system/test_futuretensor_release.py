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

import base64
import hashlib
import importlib.util
import io
import json
import runpy
import tarfile
import urllib.error
import zipfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[2]
RELEASE = runpy.run_path(str(ROOT / ".github/scripts/futuretensor-release.py"))
TAGS = (
    "cp311-cp311-manylinux_2_28_x86_64",
    "cp312-abi3-manylinux_2_28_x86_64",
)
RELEASE_TAGS = (
    "cp311-cp311-manylinux_2_28_x86_64",
    "cp311-cp311-manylinux_2_28_aarch64",
    "cp312-abi3-manylinux_2_28_x86_64",
    "cp312-abi3-manylinux_2_28_aarch64",
)


def checksum(data):
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return digest.decode("ascii")


def write_package(package_dir, name, version="1.2.3"):
    package_dir.mkdir(parents=True, exist_ok=True)
    (package_dir / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "{version}"\n',
        encoding="utf-8",
    )


def write_wheel(directory, name, version="1.2.3", tags=TAGS[0], payload=b"payload"):
    directory.mkdir(parents=True, exist_ok=True)
    normalized = name.replace("-", "_")
    dist_info = f"{normalized}-{version}.dist-info"
    path = directory / f"{normalized}-{version}-{tags}.whl"
    entries = {
        "futuretensor/__init__.py": payload,
        f"{dist_info}/METADATA": (
            f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n"
        ).encode(),
        f"{dist_info}/WHEEL": (
            "Wheel-Version: 1.0\nGenerator: test\n"
            f"Root-Is-Purelib: false\nTag: {tags}\n"
        ).encode(),
    }
    record = "".join(
        f"{filename},sha256={checksum(data)},{len(data)}\n"
        for filename, data in entries.items()
    )
    entries[f"{dist_info}/RECORD"] = (record + f"{dist_info}/RECORD,,\n").encode()
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("futuretensor/", b"")
        for filename, data in entries.items():
            archive.writestr(filename, data)
    return path


def write_sdist(directory, name, version="1.2.3", payload=b"payload"):
    directory.mkdir(parents=True, exist_ok=True)
    root = f"{name.replace('-', '_')}-{version}"
    path = directory / f"{root}.tar.gz"
    entries = {
        "PKG-INFO": f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n".encode(),
        "pyproject.toml": (
            f'[project]\nname = "{name}"\nversion = "{version}"\n'
        ).encode(),
        "python/futuretensor/__init__.py": payload,
    }
    with tarfile.open(path, "w:gz") as archive:
        for relative, data in entries.items():
            info = tarfile.TarInfo(f"{root}/{relative}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path


def build_distributions(root, name, version="1.2.3"):
    directory = root / name
    for tags in TAGS:
        write_wheel(directory, name, version, tags)
    write_sdist(directory, name, version)
    return directory


@pytest.mark.parametrize("project_name", ["tokenspeed-futuretensor", "futuretensor"])
def test_alias_creates_the_other_distribution_name(tmp_path, project_name):
    package_dir = tmp_path / "package"
    write_package(package_dir, project_name)
    source_dir = build_distributions(tmp_path / "source", project_name)
    target_dir = tmp_path / "target"
    created = RELEASE["alias_artifacts"](package_dir, source_dir, target_dir)
    alias_name = (
        "futuretensor"
        if project_name == "tokenspeed-futuretensor"
        else "tokenspeed-futuretensor"
    )
    assert {path.name for path in created} == {
        f"{alias_name.replace('-', '_')}-1.2.3-{tags}.whl" for tags in TAGS
    } | {f"{alias_name.replace('-', '_')}-1.2.3.tar.gz"}
    dist = tmp_path / "dist"
    dist.mkdir()
    source_dir.rename(dist / project_name)
    target_dir.rename(dist / alias_name)
    target_dir = dist / alias_name
    RELEASE["validate_artifacts"](package_dir, dist)
    wheel = next(path for path in target_dir.glob("*.whl") if TAGS[0] in path.name)
    with zipfile.ZipFile(wheel) as archive:
        dist_info = f"{alias_name.replace('-', '_')}-1.2.3.dist-info"
        metadata = archive.read(f"{dist_info}/METADATA").decode()
        assert "Name: " + alias_name in metadata
        record = archive.read(f"{dist_info}/RECORD").decode()
        record_files = {line.split(",")[0] for line in record.splitlines()}
        assert record_files == set(archive.namelist()) - {"futuretensor/"}
    sdist = next(target_dir.glob("*.tar.gz"))
    with tarfile.open(sdist, "r:gz") as archive:
        members = archive.getmembers()
        root = members[0].name.split("/", 1)[0]
        assert root == f"{alias_name.replace('-', '_')}-1.2.3"
        pkg_info = archive.extractfile(f"{root}/PKG-INFO").read().decode()
        assert "Name: " + alias_name in pkg_info
        pyproject = archive.extractfile(f"{root}/pyproject.toml").read().decode()
        assert f'name = "{alias_name}"' in pyproject


def test_validate_artifacts_rejects_name_or_payload_mismatch(tmp_path):
    package_dir = tmp_path / "package"
    write_package(package_dir, "tokenspeed-futuretensor")
    dist = tmp_path / "dist"
    build_distributions(dist, "tokenspeed-futuretensor")
    build_distributions(dist, "futuretensor")
    RELEASE["validate_artifacts"](package_dir, dist)
    wheel = next((dist / "futuretensor").glob("*cp311*.whl"))
    with zipfile.ZipFile(wheel) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    dist_info = "futuretensor-1.2.3.dist-info"
    contents[f"{dist_info}/METADATA"] = b"Name: wrong\nVersion: 1.2.3\n"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError, match="unexpected metadata"):
        RELEASE["validate_artifacts"](package_dir, dist)


def test_read_project_validates_name_and_version(tmp_path):
    package_dir = tmp_path / "package"
    write_package(package_dir, "other-name")
    with pytest.raises(ValueError, match="unsupported project name"):
        RELEASE["read_project"](package_dir)
    write_package(package_dir, "futuretensor", "1.2.3.dev1")
    with pytest.raises(ValueError, match="invalid release version"):
        RELEASE["read_project"](package_dir)


def test_futuretensor_release_workflows_expose_expected_stages():
    pipeline = yaml.safe_load(
        (ROOT / ".github/workflows/release-futuretensor.yml").read_text()
    )
    events = pipeline.get("on", pipeline.get(True))
    assert set(events) == {"workflow_dispatch"}
    assert pipeline["jobs"]["version"]["with"]["stage"] == "futuretensor-version"
    assert pipeline["jobs"]["publish"]["with"]["stage"] == "futuretensor-publish"
    assert pipeline["jobs"]["publish"]["needs"] == "version"
    publisher = yaml.safe_load(
        (ROOT / ".github/workflows/release-tokenspeed-futuretensor.yml").read_text()
    )
    publish_steps = publisher["jobs"]["publish-pypi"]["steps"]
    packages_dirs = {
        step["with"]["packages-dir"]
        for step in publish_steps
        if "packages-dir" in step.get("with", {})
    }
    assert packages_dirs == {
        "dist/futuretensor",
        "dist/tokenspeed-futuretensor",
    }


def test_futuretensor_build_ci_matches_release_build_config():
    release = yaml.safe_load(
        (ROOT / ".github/workflows/release-tokenspeed-futuretensor.yml").read_text()
    )
    build = yaml.safe_load(
        (ROOT / ".github/workflows/futuretensor-build.yml").read_text()
    )
    events = build.get("on", build.get(True))
    assert {"pull_request", "push", "workflow_dispatch"} <= set(events)
    for name in ("build-wheel", "build-sdist"):
        expected = []
        for step in release["jobs"][name]["steps"]:
            if step.get("uses", "").startswith("actions/upload-artifact@"):
                continue
            expected.append(step)
        actual = []
        for step in build["jobs"][name]["steps"]:
            if step.get("uses", "").startswith("actions/checkout@"):
                step = {
                    **step,
                    "with": {
                        key: value
                        for key, value in step.get("with", {}).items()
                        if key != "ref"
                    },
                }
            actual.append(step)
        assert actual == expected
        assert build["jobs"][name].get("strategy") == release["jobs"][name].get(
            "strategy"
        )


@pytest.fixture
def release_module():
    spec = importlib.util.spec_from_file_location(
        "component_release", ROOT / ".github/scripts/component-release.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def distribution_files(name, version, digest_char):
    normalized = name.replace("-", "_")
    return {
        f"{normalized}-{version}-{tags}.whl": digest_char * 64 for tags in RELEASE_TAGS
    } | {f"{normalized}-{version}.tar.gz": digest_char * 64}


def test_futuretensor_release_files_requires_both_distribution_names(
    release_module, tmp_path, monkeypatch
):
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    controller = release_module.FutureTensorRelease(
        tmp_path / "state.json", "futuretensor-publish"
    )
    controller.state["versions"] = {"futuretensor": "1.2.3"}
    canonical = distribution_files("tokenspeed-futuretensor", "1.2.3", "a")
    alias = distribution_files("futuretensor", "1.2.3", "b")

    def pypi(package, version=None):
        assert version == "1.2.3"
        files = canonical if package == "tokenspeed-futuretensor" else alias
        return {
            "urls": [
                {"filename": name, "digests": {"sha256": digest}, "yanked": False}
                for name, digest in files.items()
            ]
        }

    monkeypatch.setattr(release_module, "pypi", pypi)
    assert controller.files() == canonical | alias
    monkeypatch.setattr(
        release_module,
        "pypi",
        lambda package, version=None: (
            {"urls": []} if package == "futuretensor" else pypi(package, version)
        ),
    )
    with pytest.raises(RuntimeError, match="missing or yanked"):
        controller.files()


def test_futuretensor_release_available_checks_both_names(
    release_module, tmp_path, monkeypatch
):
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    controller = release_module.FutureTensorRelease(
        tmp_path / "state.json", "futuretensor-version"
    )
    monkeypatch.setattr(controller, "release_exists", lambda *args: False)

    def missing(*args, **kwargs):
        raise urllib.error.HTTPError("url", 404, "not found", {}, None)

    monkeypatch.setattr(release_module, "request", missing)
    monkeypatch.setattr(release_module, "pypi", lambda *args: None)
    controller.available("1.2.4")
    monkeypatch.setattr(
        release_module,
        "pypi",
        lambda package, version: object() if package == "futuretensor" else None,
    )
    with pytest.raises(RuntimeError, match="already published"):
        controller.available("1.2.4")
    monkeypatch.setattr(release_module, "pypi", lambda *args: None)
    monkeypatch.setattr(controller, "release_exists", lambda *args: True)
    with pytest.raises(RuntimeError, match="wheelhouse release already exists"):
        controller.available("1.2.4")


def test_futuretensor_release_publish_verifies_both_names(
    release_module, tmp_path, monkeypatch
):
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    controller = release_module.FutureTensorRelease(
        tmp_path / "state.json", "futuretensor-publish"
    )
    sha = "a" * 40
    controller.state["versions"] = {"futuretensor": "1.2.4"}
    controller.state["stages"]["futuretensor-version"] = {
        "complete": True,
        "sha": sha,
    }
    files = distribution_files("tokenspeed-futuretensor", "1.2.4", "a") | (
        distribution_files("futuretensor", "1.2.4", "b")
    )
    dispatched = []
    published = []
    monkeypatch.setattr(controller, "available", lambda version: None)
    monkeypatch.setattr(
        controller,
        "immutable_ref",
        lambda stage, source: "bot/futuretensor-release-1.2.4",
    )

    def api(path, *, data=None):
        if data is not None:
            dispatched.append((path, data))
            return {"workflow_run_id": 456}
        assert path == "actions/runs/456"
        return {
            "head_sha": sha,
            "head_branch": "bot/futuretensor-release-1.2.4",
            "event": "workflow_dispatch",
            "path": ".github/workflows/release-tokenspeed-futuretensor.yml",
            "html_url": path,
            "status": "completed",
            "conclusion": "success",
        }

    def source_sha(package, version, workflow):
        published.append((package, version, workflow))
        return sha

    monkeypatch.setattr(release_module, "api", api)
    monkeypatch.setattr(release_module, "pypi", lambda package, version: {})
    monkeypatch.setattr(release_module, "source_sha", source_sha)
    monkeypatch.setattr(controller, "files", lambda: files)
    indexed = []
    monkeypatch.setattr(controller, "wait_index", lambda value: indexed.append(value))
    release_response = {
        "draft": False,
        "prerelease": False,
        "assets": [
            {"name": name, "digest": f"sha256:{digest}"}
            for name, digest in files.items()
        ],
    }
    monkeypatch.setattr(
        release_module, "request", lambda *args, **kwargs: release_response
    )
    controller.publish()
    assert dispatched == [
        (
            "actions/workflows/release-tokenspeed-futuretensor.yml/dispatches",
            {
                "ref": "bot/futuretensor-release-1.2.4",
                "inputs": {"tag_name": "futuretensor-v1.2.4", "prerelease": False},
            },
        )
    ]
    assert published == [
        ("futuretensor", "1.2.4", "release-tokenspeed-futuretensor.yml"),
        ("tokenspeed-futuretensor", "1.2.4", "release-tokenspeed-futuretensor.yml"),
    ]
    assert indexed == [files]
    assert controller.state["publication_files"] == files


def test_futuretensor_release_wait_index_checks_both_projects(
    release_module, tmp_path, monkeypatch
):
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    controller = release_module.FutureTensorRelease(
        tmp_path / "state.json", "futuretensor-publish"
    )
    files = distribution_files("tokenspeed-futuretensor", "1.2.4", "a") | (
        distribution_files("futuretensor", "1.2.4", "b")
    )
    seen = []

    def request(url, *, github, accept="application/json"):
        assert not github and accept == "application/vnd.pypi.simple.v1+json"
        package = url.split("/simple/", 1)[1].rstrip("/")
        seen.append(package)
        return {
            "files": [
                {
                    "filename": name,
                    "hashes": {"sha256": digest},
                    "yanked": False,
                }
                for name, digest in files.items()
                if name.startswith(package.replace("-", "_") + "-")
            ]
        }

    monkeypatch.setattr(release_module, "request", request)
    controller.wait_index(files)
    assert seen == ["futuretensor", "tokenspeed-futuretensor"]
    bad = dict(files)
    first = next(iter(bad))
    bad[first] = "c" * 64
    with pytest.raises(RuntimeError, match="index files differ"):
        controller.wait_index(bad)
