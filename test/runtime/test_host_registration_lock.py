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

"""Real filesystem validation and process exclusion for Host registration."""

import fcntl
import multiprocessing
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

from tokenspeed.runtime.cache.host_allocation import _host_register_lock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=2, suite="runtime-1gpu")


def _hold_registration_lock(pipe):
    with _host_register_lock():
        pipe.send("locked")
        pipe.recv()
    pipe.close()


class TestHostRegistrationLock(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.runtime = self.root / "runtime"
        self.previous_runtime = os.environ.get("XDG_RUNTIME_DIR")
        os.environ["XDG_RUNTIME_DIR"] = str(self.runtime)
        self.addCleanup(self.restore_environment)
        self.lock = self.runtime / "tokenspeed-host-register.lock"

    def restore_environment(self):
        if self.previous_runtime is None:
            os.environ.pop("XDG_RUNTIME_DIR", None)
        else:
            os.environ["XDG_RUNTIME_DIR"] = self.previous_runtime

    def test_private_modes_and_stable_inode(self):
        with _host_register_lock():
            self.assertEqual(stat.S_IMODE(self.runtime.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(self.lock.stat().st_mode), 0o600)
            inode = self.lock.stat().st_ino
        with _host_register_lock():
            self.assertEqual(self.lock.stat().st_ino, inode)

    def test_owner_mask_reports_directory_permissions(self):
        previous = os.umask(0o277)
        try:
            with self.assertRaisesRegex(
                PermissionError, "umask"
            ), _host_register_lock():
                self.fail("owner-masked directory accepted")
        finally:
            os.umask(previous)
        self.assertEqual(stat.S_IMODE(self.runtime.stat().st_mode), 0o500)

    def test_owner_mask_reports_file_permissions(self):
        self.runtime.mkdir(mode=0o700)
        previous = os.umask(0o277)
        try:
            with self.assertRaisesRegex(
                PermissionError, "umask"
            ), _host_register_lock():
                self.fail("owner-masked file accepted")
        finally:
            os.umask(previous)
        self.assertEqual(stat.S_IMODE(self.lock.stat().st_mode), 0o400)

    def test_rejects_symlink_directory(self):
        target = self.root / "other"
        target.mkdir(mode=0o700)
        self.runtime.symlink_to(target, target_is_directory=True)
        with self.assertRaises(OSError), _host_register_lock():
            self.fail("symlink directory accepted")
        self.assertEqual(list(target.iterdir()), [])

    def test_shared_runtime_dir_uses_private_subdirectory(self):
        self.runtime.mkdir(mode=0o700)
        self.runtime.chmod(0o775)
        subdir = self.runtime / f"tokenspeed-host-register-{os.getuid()}"
        sub_lock = subdir / "tokenspeed-host-register.lock"
        with _host_register_lock():
            self.assertFalse(self.lock.exists())
            self.assertEqual(stat.S_IMODE(subdir.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(sub_lock.stat().st_mode), 0o600)

    def test_rejects_shared_or_symlink_subdirectory(self):
        self.runtime.mkdir(mode=0o700)
        self.runtime.chmod(0o755)
        subdir = self.runtime / f"tokenspeed-host-register-{os.getuid()}"
        subdir.mkdir(mode=0o700)
        subdir.chmod(0o755)
        with self.assertRaises(PermissionError), _host_register_lock():
            self.fail("shared subdirectory accepted")
        self.assertFalse((subdir / "tokenspeed-host-register.lock").exists())

        subdir.rmdir()
        target = self.root / "other"
        target.mkdir(mode=0o700)
        subdir.symlink_to(target, target_is_directory=True)
        with self.assertRaises(OSError), _host_register_lock():
            self.fail("symlink subdirectory accepted")
        self.assertEqual(list(target.iterdir()), [])

    def test_rejects_symlink_lock(self):
        self.runtime.mkdir(mode=0o700)
        target = self.root / "other"
        target.write_text("untouched")
        self.lock.symlink_to(target)
        with self.assertRaises(OSError), _host_register_lock():
            self.fail("symlink lock accepted")
        self.assertEqual(target.read_text(), "untouched")

    def test_rejects_unsafe_lock_files(self):
        self.runtime.mkdir(mode=0o700)
        for kind in ["shared", "hardlink", "fifo"]:
            with self.subTest(kind=kind):
                if kind == "fifo":
                    os.mkfifo(self.lock, 0o600)
                elif kind == "hardlink":
                    target = self.root / "other"
                    target.touch(mode=0o600)
                    os.link(target, self.lock)
                else:
                    self.lock.touch(mode=0o600)
                    self.lock.chmod(0o644)
                try:
                    with self.assertRaises(PermissionError), _host_register_lock():
                        self.fail("unsafe lock file accepted")
                finally:
                    self.lock.unlink()

    def test_other_process_is_excluded_and_exit_releases_lock(self):
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        process = context.Process(target=_hold_registration_lock, args=(child,))
        process.start()
        child.close()
        try:
            self.assertTrue(parent.poll(10), "child did not acquire lock")
            self.assertEqual(parent.recv(), "locked")
            with self.lock.open("r+") as stream:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                parent.send("release")
                process.join(10)
                self.assertEqual(process.exitcode, 0)
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            if process.is_alive():
                process.terminate()
                process.join(10)
            parent.close()

    def test_exception_releases_lock(self):
        with self.assertRaisesRegex(RuntimeError, "registration failed"):
            with _host_register_lock():
                raise RuntimeError("registration failed")
        with self.lock.open("r+") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_falls_back_to_tmp_when_xdg_parent_is_missing(self):
        """Fall back to /tmp when XDG_RUNTIME_DIR has a missing parent."""
        missing_runtime = self.root / "missing_parent" / "run_uid"
        os.environ["XDG_RUNTIME_DIR"] = str(missing_runtime)
        fallback_dir = Path(f"/tmp/tokenspeed-host-register-{os.getuid()}")
        existed_before = fallback_dir.exists()
        lock_name = f"tokenspeed-test-missing-xdg-{self.root.name}.lock"
        fallback_lock = fallback_dir / lock_name

        def cleanup_fallback():
            fallback_lock.unlink(missing_ok=True)
            if not existed_before:
                try:
                    fallback_dir.rmdir()
                except OSError:
                    pass

        self.addCleanup(cleanup_fallback)

        with _host_register_lock(lock_name):
            self.assertFalse(missing_runtime.parent.exists())
            self.assertEqual(stat.S_IMODE(fallback_dir.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(fallback_lock.stat().st_mode), 0o600)
            with fallback_lock.open("r+") as stream:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with fallback_lock.open("r+") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_rejects_dangling_symlink_directory(self):
        """Reject a dangling XDG_RUNTIME_DIR symlink without falling back."""
        self.runtime.symlink_to(self.root / "missing_target", target_is_directory=True)
        with self.assertRaises(OSError), _host_register_lock():
            self.fail("dangling symlink directory accepted")
