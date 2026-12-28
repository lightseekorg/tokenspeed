"""Read the CPU and memory limits of this process's visible cgroup v2 ancestry."""

import os
import pathlib
import re

import psutil


def _membership():
    """The directory names of this process's cgroup path, which may begin above the visible mount."""
    for entry in pathlib.Path("/proc/self/cgroup").read_text(encoding="utf-8", errors="surrogateescape").splitlines():
        if entry.startswith("0::"):
            return [name for name in entry[3:].split("/") if name not in ("", ".")]
    raise ValueError("No cgroup v2 entry in /proc/self/cgroup")


def mount_points():
    return [pathlib.Path(mount.mountpoint) for mount in psutil.disk_partitions(all=True) if mount.fstype == "cgroup2"]


def _mount_roots():
    """Map unambiguous cgroup2 mount points to their roots in the cgroup namespace."""
    try:
        lines = pathlib.Path("/proc/self/mountinfo").read_text(encoding="utf-8", errors="surrogateescape").splitlines()
    except OSError:
        return {}
    roots = {}
    for line in lines:
        fields, _, filesystem = line.partition(" - ")
        paths = fields.split(" ", 5)[3:5]
        if len(paths) != 2:
            continue
        root, point = (re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), path) for path in paths)
        roots[point] = root if point not in roots and filesystem.startswith("cgroup2 ") else None
    return roots


def visible_hierarchies(points):
    """Yield each matching mount's cgroup directories, starting with the broadest view.

    A container can mount a subtree of the hierarchy, so an unknown number of leading names is not visible. The kernel
    says which directory is the right one: a process is listed in exactly one cgroup.
    """
    names = _membership()
    roots = None
    if ".." in names:
        # A path outside the namespace can only be verified by PID.
        names = [name for name in names if name != ".."]
        roots = {}
    for hidden in range(len(names) + 1):
        for point in points:
            directory = point.joinpath(*names[hidden:])
            try:
                # Unlike cgroup.procs this file can also be read in a threaded cgroup.
                matches = str(os.getpid()) in (directory / "cgroup.threads").read_text(encoding="ascii").split()
            except PermissionError:
                if roots is None:
                    roots = _mount_roots()
                matches = roots.get(str(point)) == "/" + "/".join(names[:hidden])
            except OSError:
                continue
            if matches:
                yield [directory, *directory.parents][:len(names) - hidden + 1]


def _limit_values(file):
    """The numbers in a limit file; None if its controller is not enabled here or it sets no limit."""
    try:
        words = file.read_text(encoding="ascii").split()
    except FileNotFoundError:
        return None
    return None if words[0] == "max" else [int(word) for word in words]


def cpu_limit(directory):
    """The CPUs one cgroup may use, rounded up, or None."""
    values = _limit_values(directory / "cpu.max")
    if values is None:
        return None
    quota, period = values
    return -(-quota // period)


def available_memory(directory):
    """The bytes one cgroup may still allocate, or None if it has no limit."""
    values = _limit_values(directory / "memory.max")
    if values is None:
        return None
    used = int((directory / "memory.current").read_text(encoding="ascii"))
    for line in (directory / "memory.stat").read_text(encoding="ascii").splitlines():
        name, value = line.split()
        if name == "inactive_file":
            # The kernel gives up inactive file pages before it refuses an allocation.
            used -= int(value)
    return max(values[0] - used, 0)


def _read_limits(directories):
    cpu_quotas, memory_limits = [], []
    for directory in reversed(directories):
        inode = directory.stat().st_ino
        for chain, amount in ((cpu_quotas, cpu_limit(directory)), (memory_limits, available_memory(directory))):
            if amount is not None and (not chain or amount < chain[-1][0]):
                chain.append((amount, inode))
    return tuple(cpu_quotas), tuple(memory_limits)


def query_limits():
    """Return the CPU quotas and available memory from the visible root down to this process's cgroup.

    Each tuple contains (amount, inode) pairs for successively tighter limits. More ranks can share an ancestor's
    budget, so it counts even when a descendant is tighter. An empty tuple means no finite limit.
    """
    points = mount_points()
    first_error = None
    for directories in visible_hierarchies(points):
        try:
            return _read_limits(directories)
        except (OSError, ValueError) as error:
            if first_error is None:
                first_error = error
    if first_error is not None:
        raise first_error
    raise ValueError(f"Fail to find this process's cgroup v2 directory under {len(points)} cgroup2 mounts")
