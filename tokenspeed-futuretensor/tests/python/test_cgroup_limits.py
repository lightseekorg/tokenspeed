"""Cgroup v2 mount resolution and inherited CPU and memory limits."""

import os
from pathlib import Path

import pytest

from futuretensor._runtime import cgroup_limits as cgroup


def write_files(directory, **files):
    """Write the cgroup's files: `cpu_max="max 100000"` writes cpu.max, and None removes a file."""
    directory.mkdir(exist_ok=True)
    for name, text in files.items():
        file = directory / name.replace("_", ".", 1)
        if text is None:
            file.unlink()
        else:
            file.write_text(f"{text}\n")


@pytest.fixture(name="hierarchy")
def hierarchy_fixture(tmp_path, monkeypatch):
    """Makes a mount show this process in a cgroup, given the path in /proc/self/cgroup and the visible part of it."""

    def build(membership, visible):
        mount = tmp_path / "cgroup mount"
        directory = mount.joinpath(*visible)
        directory.mkdir(parents=True)
        for cgroup_directory in (directory, *directory.parents):
            if cgroup_directory == tmp_path:
                break
            (cgroup_directory / "cgroup.threads").write_text("")
        (directory / "cgroup.threads").write_text(f"1\n{os.getpid()}\n")
        monkeypatch.setattr(cgroup, "mount_points", lambda: [tmp_path / "other mount", mount])
        monkeypatch.setattr(cgroup, "_membership", lambda: list(membership))
        return mount

    return build


@pytest.mark.parametrize("membership, visible", [
    (("pod", "container"), ("pod", "container")),
    (("pod", "container"), ("container",)),
    (("pod", "container"), ()),
    ((), ()),
],
                         ids=["whole hierarchy", "pod mounted", "own cgroup mounted", "root"])
def test_cgroup_is_found_however_much_of_the_hierarchy_is_mounted(hierarchy, membership, visible):
    mount = hierarchy(membership, visible)
    directory = mount.joinpath(*visible)
    expected = [directory, *directory.parents][:len(visible) + 1]
    assert next(cgroup.visible_hierarchies(cgroup.mount_points())) == expected
    assert expected[-1] == mount


def test_cgroup_without_this_process_is_not_taken_for_its_own(hierarchy):
    mount = hierarchy(("pod",), ("pod",))
    (mount / "pod" / "cgroup.threads").write_text(f"{os.getpid() + 1}\n")
    with pytest.raises(ValueError, match="cgroup v2 directory under 2 cgroup2 mounts"):
        cgroup.query_limits()


def test_denied_thread_list_requires_a_matching_mount_root(hierarchy, tmp_path, monkeypatch):
    mount = hierarchy(("pod", "container"), ("container",))
    write_files(mount, cpu_max="400000 100000", memory_max="4096", memory_current="1024", memory_stat="inactive_file 0")
    other = tmp_path / "other mount"
    write_files(other, cpu_max="100000 100000")
    (other / "container").mkdir()
    wrong, right = (str(path).replace(" ", r"\040") for path in (other, mount))
    read = Path.read_text

    def read_text(path, **kwargs):
        if path.name == "cgroup.threads":
            raise PermissionError
        if path == Path("/proc/self/mountinfo"):
            return f"1 0 0:1 /other {wrong} rw - cgroup2 none rw\n2 0 0:1 /pod {right} rw - cgroup2 none rw\n"
        return read(path, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    inode = mount.stat().st_ino
    assert cgroup.query_limits() == (((4, inode),), ((3072, inode),))


@pytest.mark.usefixtures("host_cgroup")
def test_this_machines_own_cgroup_is_found():
    try:
        directories = next(cgroup.visible_hierarchies(cgroup.mount_points()), None)
        if directories is None:
            pytest.skip("No visible cgroup v2 mount for this process")
        threads = (directories[0] / "cgroup.threads").read_text().split()
    except (ValueError, PermissionError) as error:
        pytest.skip(str(error))
    assert str(os.getpid()) in threads
    assert directories[-1] in cgroup.mount_points()


def test_unreadable_ancestor_retries_the_delegated_mount(hierarchy, tmp_path):
    root = hierarchy(("pod", "container"), ("pod", "container"))
    write_files(root, cpu_max="800000 100000")
    (root / "pod" / "cpu.max").mkdir()
    with pytest.raises(IsADirectoryError):
        cgroup.query_limits()

    pod = tmp_path / "other mount"
    write_files(pod, cpu_max="400000 100000")
    write_files(pod / "container", cgroup_threads=os.getpid())
    assert cgroup.query_limits() == (((4, pod.stat().st_ino),), ())


def test_limits_of_one_cgroup(tmp_path):

    def limits():
        return cgroup.cpu_limit(tmp_path), cgroup.available_memory(tmp_path)

    assert limits() == (None, None)
    write_files(tmp_path,
                cpu_max="150000 100000",
                memory_max="4096",
                memory_current="3072",
                memory_stat="anon 1024\nfile 2048\ninactive_file 1024")
    assert limits() == (2, 2048)
    write_files(tmp_path, memory_current="8192")
    assert limits() == (2, 0)
    write_files(tmp_path, cpu_max="max 100000", memory_max="max")
    assert limits() == (None, None)


def test_limit_that_cannot_be_read_is_not_taken_for_none(tmp_path):
    write_files(tmp_path, memory_max="4096")
    with pytest.raises(FileNotFoundError):
        cgroup.available_memory(tmp_path)
    (tmp_path / "cpu.max").mkdir()
    with pytest.raises(OSError):
        cgroup.cpu_limit(tmp_path)


def test_successively_tighter_limits_from_the_visible_root(hierarchy):
    pod = hierarchy(("pod", "container"), ("container",))
    container = pod / "container"
    write_files(pod, cpu_max="250000 100000", memory_max="4096", memory_current="1024", memory_stat="inactive_file 512")
    write_files(container, cpu_max="400000 100000")
    pod_inode, container_inode = os.stat(pod).st_ino, os.stat(container).st_ino

    pod_cpus = ((3, pod_inode),)
    pod_memory = ((3584, pod_inode),)
    assert cgroup.query_limits() == (pod_cpus, pod_memory)
    write_files(container, cpu_max="200000 100000")
    assert cgroup.query_limits() == (pod_cpus + ((2, container_inode),), pod_memory)
    write_files(container,
                cpu_max="300000 100000",
                memory_max="2048",
                memory_current="512",
                memory_stat="inactive_file 0")
    assert cgroup.query_limits() == (pod_cpus, pod_memory + ((1536, container_inode),))
    write_files(container, cpu_max="max 100000", memory_max="4096")
    write_files(pod, cpu_max=None)
    assert cgroup.query_limits() == ((), pod_memory)
