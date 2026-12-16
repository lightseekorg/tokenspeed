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

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().with_name("check_cpp_architecture.py")


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_cpp_architecture", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


checker = _load_checker()


def _write(root: Path, rel_path: str, content: str) -> None:
    target = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")


def test_allowed_layer_deps_is_strict_dag() -> None:
    # Verify ALLOWED_LAYER_DEPS contains no dependency cycles via DFS.
    deps = checker.ALLOWED_LAYER_DEPS
    state: dict[str, int] = {}  # 0/missing=unvisited, 1=visiting, 2=done

    def visit(node: str) -> None:
        state[node] = 1
        for nxt in deps[node]:
            assert nxt in deps, f"Unknown layer target {nxt} referenced by {node}"
            assert (
                state.get(nxt, 0) != 1
            ), f"Cycle detected in ALLOWED_LAYER_DEPS at {node} -> {nxt}"
            if state.get(nxt, 0) == 0:
                visit(nxt)
        state[node] = 2

    for layer in deps:
        if state.get(layer, 0) == 0:
            visit(layer)

    assert checker.classify_layer("cache/cache_group.h") == "cache/group"
    assert (
        checker.classify_layer("resource/allocator/req_pool_allocator.h") == "resource"
    )
    assert checker.classify_layer("scheduler/operations/forward.cpp") == "scheduler"
    assert (
        checker.classify_layer("scheduler/outside_events/pd.h")
        == "scheduler/outside_events"
    )
    assert checker.classify_layer("cache/stray.h") == "cache"
    assert checker.classify_layer("scheduler/new_sub/foo.h") == "scheduler/new_sub"
    assert checker.classify_layer("fsm/sub/foo.h") == "fsm/sub"


def test_layer_include_rejects_reverse_relative_and_unknown_layer_edges(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "utils.h", "#pragma once\n")
    _write(tmp_path, "cache/core/cache_types.h", '#include "utils.h"\n')
    _write(
        tmp_path,
        "cache/core/bad_relative.h",
        '#include "../tier/peer.h"\n',
    )
    _write(
        tmp_path,
        "cache/tier/peer.h",
        '#include "cache/core/cache_types.h"\n',
    )
    _write(
        tmp_path,
        "cache/coordinator/cache_coordinator.cpp",
        '#include "cache/tier/peer.h"\n',
    )
    _write(
        tmp_path,
        "new_layer/foo.h",
        '#include "utils.h"\n',
    )
    _write(
        tmp_path,
        "cache/stray.h",
        '#include "utils.h"\n',
    )
    _write(
        tmp_path,
        "scheduler/new_sub/bar.h",
        '#include "utils.h"\n',
    )

    findings = checker.scan_csrc(tmp_path)
    keys = {f.baseline_key for f in findings}
    assert keys == {
        "layer-include|cache/core/bad_relative.h|cache/tier/peer.h",
        "layer-include|cache/coordinator/cache_coordinator.cpp|cache/tier/peer.h",
        "unregistered-layer|new_layer/foo.h|new_layer",
        "unregistered-layer|cache/stray.h|cache",
        "unregistered-layer|scheduler/new_sub/bar.h|scheduler/new_sub",
    }


def test_unregistered_layer_cannot_be_baselined(tmp_path: Path, capsys) -> None:
    _write(tmp_path, "cache/tier/peer.h", "#pragma once\n")
    _write(tmp_path, "cache/newdir/foo.h", '#include "cache/tier/peer.h"\n')
    baseline = tmp_path / "baseline.json"
    args = ["--csrc-root", str(tmp_path), "--baseline", str(baseline)]

    assert checker.main([*args, "--update-baseline"]) == 1
    assert not baseline.exists()
    assert "unregistered-layer" in capsys.readouterr().err

    baseline.write_text(
        '{"unregistered-layer|cache/newdir/foo.h|cache/newdir": 1}\n',
        encoding="utf-8",
    )
    assert checker.main(args) == 1
    assert "unregistered-layer" in capsys.readouterr().err


def test_missing_baseline_fails_check_mode(tmp_path: Path, capsys) -> None:
    _write(tmp_path, "utils.h", "#pragma once\n")
    missing = tmp_path / "does_not_exist.json"
    assert checker.main(["--csrc-root", str(tmp_path), "--baseline", str(missing)]) == 1
    assert "Baseline file not found" in capsys.readouterr().err


def test_only_direct_includes_create_dependencies(tmp_path: Path) -> None:
    _write(tmp_path, "cache/tier/peer.h", "#pragma once\n")
    _write(
        tmp_path,
        "cache/core/types.h",
        '// #include "cache/tier/peer.h"\n'
        + '/*\n#include "cache/tier/peer.h"\n*/\n'
        + "double score(double a, double b) { return (a + b - 1) / b; }\n"
        + '# include "cache/tier/peer.h"\n',
    )

    findings = checker.scan_csrc(tmp_path)
    assert [(f.baseline_key, f.line) for f in findings] == [
        ("layer-include|cache/core/types.h|cache/tier/peer.h", 6)
    ]


def test_ratchet_tracks_each_include_edge(tmp_path: Path, capsys) -> None:
    _write(tmp_path, "cache/tier/peer.h", "#pragma once\n")
    _write(tmp_path, "cache/tier/disk.h", "#pragma once\n")
    source = "cache/core/types.h"
    include = '#include "cache/tier/peer.h"\n'
    _write(tmp_path, source, include)
    baseline = tmp_path / "baseline.json"
    args = ["--csrc-root", str(tmp_path), "--baseline", str(baseline)]

    assert checker.main([*args, "--update-baseline"]) == 0
    assert checker.main(args) == 0
    assert capsys.readouterr().err == ""

    _write(tmp_path, source, include * 2)
    assert checker.main(args) == 1
    assert "count 2 > baseline 1" in capsys.readouterr().err

    # Keeping the total count unchanged cannot hide an edge to another header.
    _write(tmp_path, source, '#include "cache/tier/disk.h"\n')
    assert checker.main(args) == 1
    assert "cache/tier/disk.h" in capsys.readouterr().err

    _write(tmp_path, source, "#pragma once\n")
    assert checker.main(args) == 1
    stale_err = capsys.readouterr().err
    assert "stale entries" in stale_err
    assert "--update-baseline" in stale_err

    assert checker.main([*args, "--update-baseline"]) == 0
    assert checker.main(args) == 0


def test_repository_csrc_passes_checked_in_baseline() -> None:
    assert checker.main([]) == 0
