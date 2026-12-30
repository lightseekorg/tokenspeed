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

"""Prepare and validate FutureTensor artifacts for both distribution names."""

import argparse
import base64
import copy
import hashlib
import io
import re
import shutil
import tarfile
import tomllib
import zipfile
from email.parser import Parser
from pathlib import Path

PROJECT_DIR = Path("tokenspeed-futuretensor")
PACKAGE_NAMES = ("futuretensor", "tokenspeed-futuretensor")


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def read_project(package_dir: Path) -> tuple[str, str]:
    path = package_dir / "pyproject.toml"
    document = tomllib.loads(path.read_text(encoding="utf-8"))
    project = document.get("project")
    if not isinstance(project, dict):
        raise ValueError(f"{path} has no [project] table")
    name = project.get("name")
    version = project.get("version")
    if name not in PACKAGE_NAMES:
        raise ValueError(f"{path} has unsupported project name: {name}")
    if not isinstance(version, str) or not re.fullmatch(
        r"[0-9]+\.[0-9]+\.[0-9]+", version
    ):
        raise ValueError(f"{path} has invalid release version: {version}")
    return name, version


def _metadata_fields(text: str) -> tuple[str | None, str | None]:
    message = Parser().parsestr(text)
    return message.get("Name"), message.get("Version")


def _replace_metadata_name(text: str, name: str) -> str:
    lines = text.splitlines(keepends=True)
    replaced = 0
    for index, line in enumerate(lines):
        if line.startswith("Name: "):
            ending = (
                "\r\n" if line.endswith("\r\n") else "\n" if line.endswith("\n") else ""
            )
            lines[index] = f"Name: {name}{ending}"
            replaced += 1
    if replaced != 1:
        raise ValueError("expected exactly one Name field in metadata")
    return "".join(lines)


def _replace_pyproject_name(text: str, name: str) -> str:
    lines = text.splitlines(keepends=True)
    in_project = False
    replaced = 0
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_project = stripped == "[project]"
            continue
        if in_project and re.fullmatch(r"name\s*=\s*[\"'][^\"']+[\"']", stripped):
            ending = (
                "\r\n" if line.endswith("\r\n") else "\n" if line.endswith("\n") else ""
            )
            lines[index] = f'name = "{name}"{ending}'
            replaced += 1
    if replaced != 1:
        raise ValueError("expected exactly one [project] name field")
    return "".join(lines)


def _wheel_parts(filename: str) -> tuple[str, str, str]:
    parts = filename.split("-")
    if len(parts) < 5 or not filename.endswith(".whl"):
        raise ValueError(f"invalid wheel filename: {filename}")
    return parts[0], parts[1], "-".join(parts[2:])


def _record_entry(filename: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return f"{filename},sha256={digest.decode('ascii')},{len(data)}"


def alias_wheel(
    source: Path,
    target_dir: Path,
    target_name: str,
    project_name: str,
    version: str,
) -> Path:
    source_dist, source_version, tags = _wheel_parts(source.name)
    if source_dist != normalize(project_name) or source_version != version:
        raise ValueError(
            f"unexpected wheel for {project_name} {version}: {source.name}"
        )
    target_dist = normalize(target_name)
    source_info_name = f"{source_dist}-{source_version}.dist-info"
    target_info_name = f"{target_dist}-{source_version}.dist-info"
    entries: list[tuple[zipfile.ZipInfo, str, bytes]] = []
    with zipfile.ZipFile(source) as archive:
        dist_infos = {
            name.split("/", 1)[0]
            for name in archive.namelist()
            if ".dist-info/" in name and name.split("/", 1)[0].endswith(".dist-info")
        }
        if dist_infos != {source_info_name}:
            raise ValueError(
                f"unexpected dist-info directories in {source.name}: {dist_infos}"
            )
        for info in archive.infolist():
            filename = info.filename
            if filename == f"{source_info_name}/RECORD":
                continue
            data = archive.read(filename)
            if filename.startswith(f"{source_info_name}/"):
                filename = target_info_name + filename[len(source_info_name) :]
            if filename == f"{target_info_name}/METADATA":
                text = data.decode("utf-8")
                metadata_name, metadata_version = _metadata_fields(text)
                if (
                    metadata_name is None
                    or normalize(metadata_name) != source_dist
                    or metadata_version != source_version
                ):
                    raise ValueError(f"unexpected metadata in {source.name}")
                data = _replace_metadata_name(text, target_name).encode("utf-8")
            entries.append((info, filename, data))
    target_filename = f"{target_dist}-{source_version}-{tags}"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / target_filename
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        record_lines = []
        for info, filename, data in entries:
            new_info = zipfile.ZipInfo(filename, date_time=info.date_time)
            new_info.compress_type = info.compress_type
            new_info.external_attr = info.external_attr
            new_info.internal_attr = info.internal_attr
            new_info.create_system = info.create_system
            archive.writestr(new_info, data)
            # Wheels can contain explicit ZIP directories, but RECORD lists only files.
            if not info.is_dir():
                record_lines.append(_record_entry(filename, data))
        record_path = f"{target_info_name}/RECORD"
        record_data = ("\n".join([*record_lines, f"{record_path},,"]) + "\n").encode()
        date_time = entries[0][0].date_time if entries else (1980, 1, 1, 0, 0, 0)
        record_info = zipfile.ZipInfo(record_path, date_time=date_time)
        record_info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(record_info, record_data)
    return target


def _tar_root(members: list[tarfile.TarInfo]) -> str:
    roots = {member.name.split("/", 1)[0] for member in members}
    if len(roots) != 1:
        raise ValueError(f"expected one root directory in source distribution: {roots}")
    return roots.pop()


def _tar_bytes(archive: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    extracted = archive.extractfile(member)
    if extracted is None:
        raise ValueError(f"missing content for {member.name}")
    return extracted.read()


def alias_sdist(
    source: Path,
    target_dir: Path,
    target_name: str,
    project_name: str,
    version: str,
) -> Path:
    target_root = f"{normalize(target_name)}-{version}"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{target_root}.tar.gz"
    with tarfile.open(source, "r:gz") as source_tar:
        members = source_tar.getmembers()
        root = _tar_root(members)
        with tarfile.open(target, "w:gz") as target_tar:
            for member in members:
                if member.name == root:
                    relative = ""
                elif member.name.startswith(f"{root}/"):
                    relative = member.name[len(root) :]
                else:
                    raise ValueError(f"unexpected source tree member: {member.name}")
                new_name = target_root + relative
                if member.isfile() and relative == "/PKG-INFO":
                    text = _tar_bytes(source_tar, member).decode("utf-8")
                    metadata_name, metadata_version = _metadata_fields(text)
                    if (
                        metadata_name is None
                        or normalize(metadata_name) != normalize(project_name)
                        or metadata_version != version
                    ):
                        raise ValueError(f"unexpected PKG-INFO in {source.name}")
                    data = _replace_metadata_name(text, target_name).encode("utf-8")
                    info = tarfile.TarInfo(new_name)
                    info.size = len(data)
                    info.mode = member.mode
                    info.mtime = member.mtime
                    info.uid = member.uid
                    info.gid = member.gid
                    info.uname = member.uname
                    info.gname = member.gname
                    target_tar.addfile(info, io.BytesIO(data))
                elif member.isfile() and relative == "/pyproject.toml":
                    text = _tar_bytes(source_tar, member).decode("utf-8")
                    data = _replace_pyproject_name(text, target_name).encode("utf-8")
                    info = tarfile.TarInfo(new_name)
                    info.size = len(data)
                    info.mode = member.mode
                    info.mtime = member.mtime
                    info.uid = member.uid
                    info.gid = member.gid
                    info.uname = member.uname
                    info.gname = member.gname
                    target_tar.addfile(info, io.BytesIO(data))
                elif member.isfile():
                    fileobj = source_tar.extractfile(member)
                    info = copy.copy(member)
                    info.name = new_name
                    target_tar.addfile(info, fileobj)
                else:
                    info = copy.copy(member)
                    info.name = new_name
                    if member.issym() or member.islnk():
                        if member.linkname.startswith(f"{root}/"):
                            info.linkname = target_root + member.linkname[len(root) :]
                    target_tar.addfile(info)
    return target


def alias_artifacts(
    package_dir: Path, source_dir: Path, target_dir: Path
) -> list[Path]:
    project_name, version = read_project(package_dir)
    aliases = [name for name in PACKAGE_NAMES if name != project_name]
    if len(aliases) != 1:
        raise ValueError("expected one compatibility distribution name")
    alias_name = aliases[0]
    if not source_dir.is_dir():
        raise ValueError(f"missing source distribution directory: {source_dir}")
    if target_dir.exists():
        shutil.rmtree(target_dir)
    created = [
        alias_wheel(wheel, target_dir, alias_name, project_name, version)
        for wheel in sorted(source_dir.glob("*.whl"))
    ]
    created += [
        alias_sdist(sdist, target_dir, alias_name, project_name, version)
        for sdist in sorted(source_dir.glob("*.tar.gz"))
    ]
    if not created:
        raise ValueError(f"no artifacts found in {source_dir}")
    return created


def _validate_wheel(path: Path, name: str, version: str) -> str:
    distribution, wheel_version, tags = _wheel_parts(path.name)
    if distribution != normalize(name) or wheel_version != version:
        raise ValueError(f"unexpected wheel filename: {path.name}")
    with zipfile.ZipFile(path) as archive:
        names = {info.filename for info in archive.infolist() if not info.is_dir()}
        info_name = f"{normalize(name)}-{version}.dist-info"
        if f"{info_name}/METADATA" not in names:
            raise ValueError(f"missing METADATA in {path.name}")
        metadata_name, metadata_version = _metadata_fields(
            archive.read(f"{info_name}/METADATA").decode("utf-8")
        )
        if metadata_name != name or metadata_version != version:
            raise ValueError(f"unexpected metadata in {path.name}")
        record_name = f"{info_name}/RECORD"
        if record_name not in names:
            raise ValueError(f"missing RECORD in {path.name}")
        record = archive.read(record_name).decode("utf-8")
        recorded = {line.partition(",")[0] for line in record.splitlines()}
        if recorded != names:
            raise ValueError(
                f"RECORD mismatch in {path.name}: {sorted(recorded ^ names)}"
            )
    return tags


def _validate_sdist(path: Path, name: str, version: str) -> None:
    root = f"{normalize(name)}-{version}"
    if path.name != f"{root}.tar.gz":
        raise ValueError(f"unexpected source distribution filename: {path.name}")
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        if _tar_root(members) != root:
            raise ValueError(f"unexpected source distribution root in {path.name}")
        names = {member.name for member in members}
        if f"{root}/PKG-INFO" not in names or f"{root}/pyproject.toml" not in names:
            raise ValueError(f"missing metadata in {path.name}")
        metadata_name, metadata_version = _metadata_fields(
            _tar_bytes(archive, archive.getmember(f"{root}/PKG-INFO")).decode("utf-8")
        )
        if metadata_name != name or metadata_version != version:
            raise ValueError(f"unexpected PKG-INFO in {path.name}")


def _package_payload_wheel(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as archive:
        return {
            name: archive.read(name)
            for name in archive.namelist()
            if ".dist-info/" not in name
        }


def _package_payload_sdist(path: Path) -> dict[str, bytes]:
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        root = _tar_root(members)
        payload = {}
        for member in members:
            if not member.isfile():
                continue
            relative = member.name[len(root) + 1 :]
            if relative in ("PKG-INFO", "pyproject.toml"):
                continue
            payload[relative] = _tar_bytes(archive, member)
        return payload


def validate_artifacts(package_dir: Path, dist_dir: Path) -> None:
    project_name, version = read_project(package_dir)
    del project_name
    wheel_payloads: dict[str, dict[str, dict[str, bytes]]] = {}
    sdist_payloads: dict[str, dict[str, bytes]] = {}
    for name in PACKAGE_NAMES:
        directory = dist_dir / name
        if not directory.is_dir():
            raise ValueError(f"missing distribution directory: {directory}")
        wheels = sorted(directory.glob("*.whl"))
        sdists = sorted(directory.glob("*.tar.gz"))
        if not wheels:
            raise ValueError(f"missing wheels in {directory}")
        if len(sdists) != 1:
            raise ValueError(f"expected one source distribution in {directory}")
        tags: dict[str, dict[str, bytes]] = {}
        for wheel in wheels:
            tag = _validate_wheel(wheel, name, version)
            if tag in tags:
                raise ValueError(f"duplicate wheel tag {tag} in {directory}")
            tags[tag] = _package_payload_wheel(wheel)
        _validate_sdist(sdists[0], name, version)
        wheel_payloads[name] = tags
        sdist_payloads[name] = _package_payload_sdist(sdists[0])
    first, second = PACKAGE_NAMES
    if set(wheel_payloads[first]) != set(wheel_payloads[second]):
        raise ValueError("distribution names do not contain the same wheel tags")
    for tag, payload in wheel_payloads[first].items():
        if wheel_payloads[second][tag] != payload:
            raise ValueError(f"wheel payloads differ for {tag}")
    if sdist_payloads[first] != sdist_payloads[second]:
        raise ValueError("source distribution payloads differ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    version = commands.add_parser("version")
    version.add_argument("--package-dir", type=Path, default=PROJECT_DIR)
    alias = commands.add_parser("alias")
    alias.add_argument("--package-dir", type=Path, default=PROJECT_DIR)
    alias.add_argument("--source-dir", type=Path, required=True)
    alias.add_argument("--target-dir", type=Path, required=True)
    check = commands.add_parser("check")
    check.add_argument("--package-dir", type=Path, default=PROJECT_DIR)
    check.add_argument("--dist-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "version":
        print(read_project(args.package_dir)[1])
    elif args.command == "alias":
        for path in alias_artifacts(args.package_dir, args.source_dir, args.target_dir):
            print(path)
    else:
        validate_artifacts(args.package_dir, args.dist_dir)
        print("Validated FutureTensor release artifacts")


if __name__ == "__main__":
    main()
