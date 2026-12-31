"""Safetensors fixtures and process-group helpers for distributed tests."""

import contextlib
from datetime import timedelta
import importlib
import json
import os
import subprocess
import sys
import tempfile

import pytest
import torch
import torch.distributed as dist

from futuretensor import _C


def gpus(count):
    """Mark a test that needs `count` GPUs: conftest.py skips it on a host with fewer."""
    return pytest.mark.gpus(count)


def byte_tensors(sizes, dtype="U8"):
    """The header entries of one-dimensional tensors, `sizes` maps names to byte counts, laid out back to back."""
    entries, end = {}, 0
    for name, size in sizes.items():
        entries[name] = {"dtype": dtype, "shape": [size], "data_offsets": [end, end + size]}
        end += size
    return entries


def write_safetensors(path, header, payload=b"", *, hole=0, header_size=None):
    """Write a file with `header` as its JSON, padded to `header_size`, then `payload`, then `hole` unwritten bytes."""
    text = json.dumps(header).encode().ljust(header_size or 0)
    with open(path, "wb") as stream:
        stream.write(len(text).to_bytes(8, "little") + text + payload)
        stream.truncate(stream.tell() + hole)
    return str(path)


def direct_io_directory():
    """A directory whose files io_uring can read with O_DIRECT, or None: the default one is a tmpfs on some hosts."""
    for candidate in dict.fromkeys((tempfile.gettempdir(), "/var/tmp", os.getcwd(), os.path.expanduser("~"))):
        try:
            with tempfile.NamedTemporaryFile(dir=candidate) as probe:
                os.close(os.open(probe.name, os.O_RDONLY | os.O_DIRECT))
        except OSError:
            continue
        if not _C.is_file_in_memory(candidate):
            return candidate
    return None


def run_ranks(function, *arguments, ranks=2, timeout=90):
    """Call `function(*arguments)`, a function of a test module taking strings, in `ranks` processes.

    Returns what they printed. Several ranks are started the way torchrun starts them; each joins with `rank_of_group`.
    """
    script = [__file__, function.__module__, function.__name__, *map(str, arguments)]
    if ranks > 1:
        launcher = ["-m", f"{dist.__name__}.run", f"--nproc-per-node={ranks}", "--standalone"]
        command = [sys.executable, *launcher, *script]
    else:
        command = [sys.executable, *script]
    finished = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    assert finished.returncode == 0, finished.stdout + finished.stderr
    return finished.stdout


def local_rank():
    return int(os.environ.get("LOCAL_RANK", 0))


@contextlib.contextmanager
def rank_of_group(backend, timeout=timedelta(seconds=20)):
    """Join the launched ranks' process group for the block; yields this rank and its device (GPU `rank` for NCCL)."""
    rank = local_rank()
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(device)
    dist.init_process_group(backend, **({} if timeout is None else {"timeout": timeout}))
    try:
        yield rank, device
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    module, entry_point, *args = sys.argv[1:]
    getattr(importlib.import_module(module), entry_point)(*args)
