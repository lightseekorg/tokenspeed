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

"""Read-only AMD inventory; no model imports, downloads or GPU allocations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path


def command_output(command: list[str]) -> dict:
    if shutil.which(command[0]) is None:
        return {"command": command, "available": False}
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=20, check=False
        )
    except subprocess.TimeoutExpired:
        return {"command": command, "available": True, "timed_out": True}
    return {
        "command": command,
        "available": True,
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def checkpoint_inventory(snapshot: Path) -> dict:
    config_path = snapshot / "config.json"
    result = {"path": str(snapshot), "config_present": config_path.is_file()}
    if not config_path.is_file():
        result["snapshot_entries"] = sorted(p.name for p in snapshot.iterdir())[:40]
        result["config_symlink"] = config_path.is_symlink()
        if config_path.is_symlink():
            result["config_link_target"] = os.readlink(config_path)
            result["config_resolved_path"] = str(config_path.resolve(strict=False))
        return result
    raw = config_path.read_bytes()
    config = json.loads(raw)
    result.update(
        config_sha256=hashlib.sha256(raw).hexdigest(),
        model_type=config.get("model_type"),
        architectures=config.get("architectures"),
        quantization_config=config.get("quantization_config"),
        text_quantization_config=config.get("text_config", {}).get(
            "quantization_config"
        ),
        dspark_config_present=(snapshot / "dspark" / "config.json").is_file(),
    )
    indices = []
    for index in sorted(snapshot.glob("*.safetensors.index.json")):
        shards = set(json.loads(index.read_text())["weight_map"].values())
        missing = sorted(name for name in shards if not (snapshot / name).is_file())
        indices.append(
            {"index": index.name, "shards": len(shards), "missing_shards": missing}
        )
    result["indices"] = indices
    result["unindexed_safetensors"] = (
        len(list(snapshot.glob("*.safetensors"))) if not indices else None
    )
    return result


def container_process_inventory() -> list[dict]:
    containers = command_output(["docker", "ps", "--quiet", "--no-trunc"])
    if containers.get("returncode") != 0:
        return [containers]
    return [
        {
            "container": container,
            "identity": command_output(
                [
                    "docker",
                    "inspect",
                    "--format",
                    "{{.Name}} {{.Config.Image}} {{.State.Pid}}",
                    container,
                ]
            ),
            # Process names and host PIDs suffice for matching GPU ownership;
            # omit command arguments and environment, which may contain tokens.
            "processes": command_output(
                ["docker", "top", container, "-eo", "pid,ppid,user,comm"]
            ),
        }
        for container in containers["stdout"].splitlines()
    ]


def model_inventory(cache: Path) -> list[dict]:
    """Inspect MiniMax HF snapshot metadata, following normal cache symlinks."""
    snapshots = set()
    if not cache.is_dir():
        return []
    for entry in cache.iterdir():
        if (
            entry.name
            not in {
                "models--MiniMaxAI--MiniMax-M3.1-Flash",
                "MiniMax-M3.1-Flash",
            }
            or not entry.is_dir()
        ):
            continue
        if entry.name.startswith("models--"):
            snapshot_root = entry / "snapshots"
            if snapshot_root.is_dir():
                snapshots.update(p for p in snapshot_root.iterdir() if p.is_dir())
        elif (entry / "config.json").is_file():
            snapshots.add(entry)
    return [checkpoint_inventory(p) for p in sorted(snapshots)]


def cache_entry_names(cache: Path) -> list[str]:
    """List mount entries without following unrelated restricted symlinks."""
    return sorted(p.name for p in cache.iterdir()) if cache.is_dir() else []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cache = args.cache_dir
    report = {
        "purpose": "Inventory only; this does not validate MiniMax inference.",
        "expected_hardware": os.environ["MINIMAX_HARDWARE"],
        "runner_name": os.environ.get("RUNNER_NAME"),
        "source_commit": command_output(["git", "rev-parse", "HEAD"]),
        "cache_dir": str(cache),
        "cache_exists": cache.is_dir(),
        "cache_writable": os.access(cache, os.W_OK) if cache.is_dir() else False,
        "cache_entries": [
            name
            for name in cache_entry_names(cache)
            if name in {"models--MiniMaxAI--MiniMax-M3.1-Flash", "MiniMax-M3.1-Flash"}
        ],
        "models": model_inventory(cache),
        "containers": container_process_inventory(),
        "checks": [
            command_output(command)
            for command in (
                ["id"],
                ["stat", "-c", "%U:%G %a %n", str(cache)],
                ["getfacl", "-cp", str(cache)],
                [
                    "rocm-smi",
                    "--showproductname",
                    "--showmeminfo",
                    "vram",
                    "--showuse",
                    "--json",
                ],
                ["amd-smi", "list", "--json"],
                ["amd-smi", "process", "--json"],
                ["rocm-smi", "--showpids", "--json"],
                ["free", "-h"],
                ["df", "-h", str(cache), os.environ.get("RUNNER_TEMP", "/tmp")],
                ["docker", "version", "--format", "{{.Server.Version}}"],
                [
                    "docker",
                    "image",
                    "ls",
                    "--filter",
                    "reference=lightseekorg/*",
                    "--filter",
                    "reference=vllm/*",
                    "--format",
                    "{{.Repository}}:{{.Tag}} {{.ID}}",
                ],
            )
        ],
    }
    serialized = json.dumps(report, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized)
    print(serialized, end="")


if __name__ == "__main__":
    main()
