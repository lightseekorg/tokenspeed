"""Interrupting a loader blocked on a full device buffer."""

import signal
import subprocess
import sys
import time

from support import gpus

STALLED_LOAD = """
import sys
import torch
from safetensors.torch import save_file
from futuretensor import safe_open, Backend

save_file({f"s{i:02d}": torch.full((196608,), i, dtype=torch.uint8) for i in range(33)}, sys.argv[1])
try:
    with safe_open(sys.argv[1], 0, backend=Backend.MMAP, device_buffer_size=4 << 20, copy=False) as loader:
        print("loading", flush=True)
        while True:
            loader._native_loader.next(loader._plan)
except KeyboardInterrupt:
    print("interrupted", flush=True)
"""


@gpus(1)
def test_ctrl_c_ends_a_stalled_load(tmp_path):
    child = subprocess.Popen(
        [sys.executable, "-c", STALLED_LOAD, str(tmp_path / "data.safetensors")], stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline() == "loading\n"
        time.sleep(1)
        child.send_signal(signal.SIGINT)
        assert child.communicate(timeout=30)[0] == "interrupted\n"
        assert child.returncode == 0
    finally:
        child.kill()
