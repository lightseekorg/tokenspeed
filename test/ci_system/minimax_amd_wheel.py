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

"""Cache the pinned gateway wheel with bounded, parallel HTTP range downloads.

The runner's single-connection PyPI transfer can take over an hour. Completed
chunks live in the mounted wheel cache and survive a setup container timeout.
"""

import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VERSION = "1.16.0.post20261204"
DIGEST = "62699cca55b81570d6248c6450ab0bc4c7308d4d37efc5bde0dea3e9869b32a6"


def download(root: Path) -> Path:
    with urllib.request.urlopen(
        f"https://pypi.org/pypi/tokenspeed-smg/{VERSION}/json", timeout=30
    ) as response:
        metadata = json.load(response)
    matches = [
        entry for entry in metadata["urls"] if entry["digests"]["sha256"] == DIGEST
    ]
    if len(matches) != 1:
        raise ValueError("Pinned gateway wheel not found in package metadata")
    wheel = matches[0]
    root.mkdir(parents=True, exist_ok=True)
    destination = root / wheel["filename"]
    if (
        destination.is_file()
        and hashlib.sha256(destination.read_bytes()).hexdigest() == DIGEST
    ):
        return destination
    size = wheel["size"]
    chunk_size = (size + 7) // 8

    def fetch(index: int) -> Path:
        start = index * chunk_size
        end = min(size, start + chunk_size) - 1
        part = root / f"{wheel['filename']}.part{index}"
        if part.is_file() and part.stat().st_size == end - start + 1:
            return part
        request = urllib.request.Request(
            wheel["url"], headers={"Range": f"bytes={start}-{end}"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            if (
                response.status != 206
                or response.headers.get("Content-Range")
                != f"bytes {start}-{end}/{size}"
            ):
                raise ValueError("Wheel server did not honor the requested byte range")
            with part.open("wb") as output:
                while block := response.read(256 * 1024):
                    output.write(block)
        if part.stat().st_size != end - start + 1:
            raise ValueError("Incomplete gateway wheel chunk")
        print(f"Gateway wheel chunk {index + 1}/8 complete", flush=True)
        return part

    with ThreadPoolExecutor(max_workers=8) as pool:
        parts = list(pool.map(fetch, range(8)))
    temporary = destination.with_suffix(".assembling")
    with temporary.open("wb") as output:
        for part in parts:
            output.write(part.read_bytes())
    if (
        temporary.stat().st_size != size
        or hashlib.sha256(temporary.read_bytes()).hexdigest() != DIGEST
    ):
        raise ValueError("Gateway wheel SHA256 mismatch")
    temporary.replace(destination)
    for part in parts:
        part.unlink()
    return destination


if __name__ == "__main__":
    print(download(Path("/runner-env/wheelhouse")), flush=True)
