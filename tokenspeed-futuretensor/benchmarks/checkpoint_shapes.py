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
"""Extract a benchmark layout from a public Hugging Face model without downloading weights."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

HUB = "https://huggingface.co"
SHARED_MTP = {"deepseek_v41", "inkling_mm_model"}
MAX_HEADER_BYTES = 100_000_000  # Same limit as the safetensors loader.


def fetch(request):
    for delay in (1, 2, 4, None):
        try:
            return urlopen(request, timeout=60)
        except HTTPError as error:
            if delay is None or (error.code != 429 and error.code < 500):
                raise
            error.close()
        except (URLError, TimeoutError):
            if delay is None:
                raise
        time.sleep(delay)


def read_range(url, start, size):
    end = start + size - 1
    request = Request(url, headers={"Range": f"bytes={start}-{end}"})
    with fetch(request) as response:
        match = re.fullmatch(rf"bytes {start}-{end}/(\d+)", response.headers.get("Content-Range", ""))
        if response.status != 206 or not match:
            raise ValueError(f"Expected bytes {start}-{end} from {url}")
        data = response.read(size)
        if len(data) != size:
            raise ValueError(f"Short read from {url}")
        return data, int(match[1])


def header(url):
    prefix, total = read_range(url, 0, 8)
    size = int.from_bytes(prefix, "little")
    if not 0 < size <= min(MAX_HEADER_BYTES, total - 8):
        raise ValueError(f"Invalid header size={size} in {url}")
    data, length = read_range(url, 8, size)
    if length != total:
        raise ValueError(f"Inconsistent file length for {url}")
    entries = json.loads(data)
    entries.pop("__metadata__", None)
    return entries, total - size - 8


def shards(root, paths, prefix):
    index = prefix + "model.safetensors.index.json"
    if index in paths:
        with fetch(f"{root}/{index}") as response:
            names = {prefix + name for name in json.load(response)["weight_map"].values()}
    else:
        names = {prefix + "model.safetensors"}
    if not names or not names.issubset(paths) or any(not name.endswith(".safetensors") for name in names):
        raise ValueError(f"Missing safetensors shards in {root}/{prefix}")
    return names


def tensor_runs(entries, payload_size, model_type, drafter):
    offset = 0
    for name, entry in sorted(entries.items(), key=lambda item: item[1]["data_offsets"]):
        start, end = entry["data_offsets"]
        if start != offset or end < start:
            raise ValueError(f"Invalid offsets for {name}: expected {offset}, got {start}..{end}")
        offset = end
        size = end - start
        key = name.removeprefix("model.")
        tag = "d" if drafter else "t"
        width = ()
        if not drafter and model_type == "deepseek_v41" and key.endswith(
            (".engram.embed.weight", ".engram.embed.scale")):
            rows = entry["shape"][0]
            if rows <= 0 or size % rows:
                raise ValueError(f"Invalid row layout for {name}")
            tag, width = "r", (size // rows,)
        if not drafter and model_type in SHARED_MTP:
            if key.startswith("mtp.") or (model_type == "inkling_mm_model" and key == "llm.embed_norm.weight"):
                tag += "d"
        yield size, entry["dtype"], tag, *width
    if offset != payload_size:
        raise ValueError(f"Expected {payload_size} payload bytes, found {offset}")


def compact(runs):
    """Fold repeated layer or expert blocks without changing tensor order."""
    pos = 0
    while pos < len(runs):
        best, saved = [], 0
        # Bound the search to short blocks so irregular shards take linear time.
        for width in range(2, min(16, (len(runs) - pos) // 2) + 1):
            block = runs[pos:pos + width]
            stop = pos + width
            while runs[stop:stop + width] == block:
                stop += width
            if stop - pos - width > saved:
                saved = stop - pos - width
                best = block
        if best:
            yield {"repeat": 1 + saved // len(best), "runs": best}
            pos += len(best) + saved
        else:
            yield runs[pos]
            pos += 1


def layout(repo, revision, ranks, attention_tp):
    ref = quote(revision, safe="")
    with fetch(f"{HUB}/api/models/{quote(repo)}/revision/{ref}") as response:
        info = json.load(response)
    commit = info["sha"]
    root = f"{HUB}/{quote(repo)}/resolve/{commit}"
    paths = {item["rfilename"] for item in info["siblings"]}
    model_type = (info.get("config") or {}).get("model_type")
    target = shards(root, paths, "")
    has_draft = paths.intersection({"dspark/model.safetensors.index.json", "dspark/model.safetensors"})
    draft = shards(root, paths, "dspark/") if has_draft else set()
    shared = model_type in SHARED_MTP

    def describe(path):
        entries, payload_size = header(f"{root}/{quote(path)}")
        tensors = tensor_runs(entries, payload_size, model_type, path in draft)
        runs = []
        for (size, dtype, tags, *width), group in groupby(tensors):
            runs.append([size, dtype, sum(1 for _ in group), tags, *width])
        loads = "d" if path in draft else ("td" if shared else "t")
        return {"file": path, "loads": loads, "runs": list(compact(runs))}

    result = {"repo": repo, "revision": commit, "ranks": ranks}
    if attention_tp:
        result["attention_tp"] = attention_tp
    with ThreadPoolExecutor(max_workers=8) as pool:
        result["files"] = list(pool.map(describe, sorted(target | draft)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="Hugging Face model ID")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--ranks", type=int, nargs="+", default=[1], help="World sizes to benchmark")
    parser.add_argument("--attention-tp", type=int, nargs=2, action="append", metavar=("WORLD", "TP"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(n <= 0 for n in args.ranks):
        parser.error("World sizes must be positive")
    for world, tp in args.attention_tp or []:
        if world not in args.ranks or tp <= 0 or world % tp:
            parser.error("Attention TP must divide a listed world size")
    result = layout(args.repo, args.revision, args.ranks, args.attention_tp)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
