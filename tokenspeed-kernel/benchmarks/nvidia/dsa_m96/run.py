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

"""Build the DSA benchmark in a temporary Python tree, never in the checkout."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import dsa96_patch
import fuse96
import fuse_service
import gvr_patch
import lean96
import push96
import q_patch
import radix96

HERE = Path(__file__).resolve().parent
KERNEL = HERE.parents[2]
SUITES = ("ab", "cd")
SERVICE = ("base", "A", "B", "C", "D")


def prepare(root, variant):
    service = variant in SERVICE
    shutil.copytree(KERNEL / "python/tokenspeed_kernel", root / "tokenspeed_kernel")
    gvr_patch.apply(root, serving=service)
    radix96.apply(root, 10)
    owned = root / radix96.OWN
    source = owned.read_text()
    if service:
        shutil.copytree(KERNEL.parent / "python/tokenspeed", root / "tokenspeed")
        q_patch.apply(root)
        dispatch = root / gvr_patch.DISPATCH
        dispatch.write_text(dsa96_patch.mqa(dispatch.read_text()))
        if variant != "base":
            fuse_service.apply(root, {"fusion": variant})
    else:
        push96.apply(root)
        owned.write_text(
            source
            + lean96.lean(source, 109)
            + "\n_classes96[109] = OwnedSelectLean109\n"
            + fuse96.generate(source)
        )
    for rel in (radix96.OWN, fuse96.LL, *gvr_patch.HASHES):
        compile((root / rel).read_text(), rel, "exec")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=SUITES + SERVICE)
    parser.add_argument(
        "--check", action="store_true", help="Only build the temporary sources"
    )
    parser.add_argument("command", nargs="*")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Source and correctness checks require Python assertions")
    if args.command and (args.check or args.variant in SUITES):
        parser.error("Only service variants take a command")
    if args.variant in SERVICE and not args.check and not args.command:
        parser.error("Specify the server command after --")
    with tempfile.TemporaryDirectory(prefix="ts-main.", dir="/tmp") as tmp:
        prepare(Path(tmp), args.variant)
        if args.check:
            return
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (tmp, env.get("PYTHONPATH"))))
        env["DSA_M96_SUITE"] = args.variant
        command = args.command or [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=4",
            str(HERE / "bench.py"),
        ]
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
