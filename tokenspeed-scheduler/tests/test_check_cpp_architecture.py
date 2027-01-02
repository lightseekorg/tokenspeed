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

import dataclasses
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
    assert checker.classify_layer("cache/store/cache_store.h") == "cache/store"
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

    findings = checker.scan_csrc(tmp_path, forbidden_rules=())
    keys = {f.baseline_key for f in findings}
    assert keys == {
        "layer-include|cache/core/bad_relative.h|cache/tier/peer.h",
        "layer-include|cache/coordinator/cache_coordinator.cpp|cache/tier/peer.h",
        "unregistered-layer|new_layer/foo.h|new_layer",
        "unregistered-layer|cache/stray.h|cache",
        "unregistered-layer|scheduler/new_sub/bar.h|scheduler/new_sub",
    }


def test_cache_store_layer_rejects_upward_and_lower_layer_reverse_edges(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "cache/core/flat_hash_map.h", "#pragma once\n")
    _write(
        tmp_path, "cache/store/cache_store.h", '#include "cache/core/flat_hash_map.h"\n'
    )
    _write(
        tmp_path,
        "cache/coordinator/cache_evictor.h",
        '#include "cache/store/cache_store.h"\n',
    )
    _write(
        tmp_path,
        "cache/tier/transfer_manager.h",
        '#include "cache/store/cache_store.h"\n',
    )
    _write(tmp_path, "scheduler/types.h", '#include "cache/store/cache_store.h"\n')

    # Forbidden upward edges from cache/store and reverse edges from lower layers.
    _write(
        tmp_path,
        "cache/store/bad_coord.h",
        '#include "cache/coordinator/cache_evictor.h"\n',
    )
    _write(
        tmp_path,
        "cache/store/bad_tier.h",
        '#include "cache/tier/transfer_manager.h"\n',
    )
    _write(
        tmp_path,
        "cache/core/bad_store.h",
        '#include "cache/store/cache_store.h"\n',
    )
    _write(
        tmp_path,
        "cache/prefix/bad_store.h",
        '#include "cache/store/cache_store.h"\n',
    )
    _write(
        tmp_path,
        "cache/allocator/bad_store.h",
        '#include "cache/store/cache_store.h"\n',
    )

    findings = checker.scan_csrc(tmp_path, forbidden_rules=())
    keys = {f.baseline_key for f in findings}
    assert keys == {
        "layer-include|cache/store/bad_coord.h|cache/coordinator/cache_evictor.h",
        "layer-include|cache/store/bad_tier.h|cache/tier/transfer_manager.h",
        "layer-include|cache/core/bad_store.h|cache/store/cache_store.h",
        "layer-include|cache/prefix/bad_store.h|cache/store/cache_store.h",
        "layer-include|cache/allocator/bad_store.h|cache/store/cache_store.h",
    }


def test_unregistered_layer_cannot_be_baselined(tmp_path: Path, capsys) -> None:
    _write(tmp_path, "cache/tier/peer.h", "#pragma once\n")
    _write(tmp_path, "cache/newdir/foo.h", '#include "cache/tier/peer.h"\n')
    baseline = tmp_path / "baseline.json"
    args = ["--csrc-root", str(tmp_path), "--baseline", str(baseline)]

    assert checker.main([*args, "--update-baseline"], forbidden_rules=()) == 1
    assert not baseline.exists()
    assert "unregistered-layer" in capsys.readouterr().err

    baseline.write_text(
        '{"unregistered-layer|cache/newdir/foo.h|cache/newdir": 1}\n',
        encoding="utf-8",
    )
    assert checker.main(args, forbidden_rules=()) == 1
    assert "unregistered-layer" in capsys.readouterr().err


def test_missing_baseline_fails_check_mode(tmp_path: Path, capsys) -> None:
    _write(tmp_path, "utils.h", "#pragma once\n")
    missing = tmp_path / "does_not_exist.json"
    assert (
        checker.main(
            ["--csrc-root", str(tmp_path), "--baseline", str(missing)],
            forbidden_rules=(),
        )
        == 1
    )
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

    findings = checker.scan_csrc(tmp_path, forbidden_rules=())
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

    assert checker.main([*args, "--update-baseline"], forbidden_rules=()) == 0
    assert checker.main(args, forbidden_rules=()) == 0
    assert capsys.readouterr().err == ""

    _write(tmp_path, source, include * 2)
    assert checker.main(args, forbidden_rules=()) == 1
    assert "count 2 > baseline 1" in capsys.readouterr().err

    # Keeping the total count unchanged cannot hide an edge to another header.
    _write(tmp_path, source, '#include "cache/tier/disk.h"\n')
    assert checker.main(args, forbidden_rules=()) == 1
    assert "cache/tier/disk.h" in capsys.readouterr().err

    _write(tmp_path, source, "#pragma once\n")
    assert checker.main(args, forbidden_rules=()) == 1
    stale_err = capsys.readouterr().err
    assert "stale entries" in stale_err
    assert "--update-baseline" in stale_err

    assert checker.main([*args, "--update-baseline"], forbidden_rules=()) == 0
    assert checker.main(args, forbidden_rules=()) == 0


def test_matches_glob_segment_and_double_star_semantics() -> None:
    assert checker.matches_glob("cache/tier/disk_manager.h", "cache/tier/*.h")
    assert not checker.matches_glob("cache/tier/disk_manager.cpp", "cache/tier/*.h")
    assert not checker.matches_glob("cache/tier/sub/disk_manager.h", "cache/tier/*.h")

    assert checker.matches_glob("cache/tier/disk_manager.h", "cache/tier/**/*.h")
    assert checker.matches_glob("cache/tier/sub/disk_manager.h", "cache/tier/**/*.h")
    assert not checker.matches_glob(
        "cache/tier/sub/disk_manager.cpp", "cache/tier/**/*.h"
    )

    assert checker.matches_glob("gds_root.h", "**/gds_*")
    assert checker.matches_glob("cache/core/gds_helper.h", "**/gds_*")
    assert checker.matches_glob("cache/coordinator/gds_tiered.h", "**/gds_*")
    assert not checker.matches_glob("cache/coordinator/not_gds.h", "**/gds_*")
    assert not checker.matches_glob("cache/gds_dir/helper.h", "**/gds_*")

    assert checker.matches_glob("cache/prefix/boundary_tree.h", "cache/prefix/**")
    assert checker.matches_glob("cache/prefix/sub/helper.h", "cache/prefix/**")
    assert not checker.matches_glob("cache/prefix_extra/a.h", "cache/prefix/**")


def _production_rule(
    name: str,
    *,
    allowlist: frozenset[tuple[str, str]] = frozenset(),
) -> object:
    matches = [r for r in checker.FORBIDDEN_INCLUDE_RULES if r.name == name]
    assert len(matches) == 1, f"expected one production rule named {name!r}"
    return dataclasses.replace(matches[0], allowlist=allowlist)


def _make_tier_rule(
    allowlist: frozenset[tuple[str, str]] = frozenset(),
) -> object:
    return _production_rule("tier-headers-no-coordinator", allowlist=allowlist)


def test_tier_header_rule_blocks_direct_transitive_nested_and_unallowlisted_targets(
    tmp_path: Path,
) -> None:
    tier_rules = (
        _make_tier_rule(
            allowlist=frozenset(
                {
                    (
                        "cache/tier/shared_l2_pool.h",
                        "cache/coordinator/cache_coordinator.h",
                    ),
                }
            )
        ),
    )
    _write(tmp_path, "cache/coordinator/storage_queries.h", "#pragma once\n")
    _write(
        tmp_path,
        "cache/coordinator/cache_coordinator.h",
        '#include "cache/coordinator/storage_queries.h"\n',
    )
    _write(
        tmp_path,
        "cache/coordinator/lone_request_admission.h",
        '#include "cache/coordinator/cache_coordinator.h"\n',
    )
    _write(tmp_path, "cache/coordinator/cleaning_branch.h", "#pragma once\n")
    _write(tmp_path, "cache/store/warm_host_block.h", "#pragma once\n")

    # Allowlisted pair: shared_l2_pool.h -> cache_coordinator.h. Neither its
    # own transitive storage_queries.h include nor a second path reaching
    # cache_coordinator.h via lone_request_admission.h should be re-flagged.
    _write(
        tmp_path,
        "cache/tier/shared_l2_pool.h",
        '#include "cache/coordinator/lone_request_admission.h"\n'
        '#include "cache/coordinator/cache_coordinator.h"\n',
    )

    # Disallowed direct, relative, .hpp, nested-subdir, and transitive-relay headers.
    _write(
        tmp_path,
        "cache/tier/disk_manager.h",
        '#include "cache/coordinator/cache_coordinator.h"\n',
    )
    _write(
        tmp_path,
        "cache/tier/peer_host_landings.h",
        '#include "../coordinator/storage_queries.h"\n',
    )
    _write(
        tmp_path,
        "cache/tier/custom_tier.hpp",
        '#include "cache/coordinator/cache_coordinator.h"\n',
    )
    _write(
        tmp_path,
        "cache/tier/sub/nested_tier.h",
        '#include "cache/coordinator/cache_coordinator.h"\n',
    )
    _write(
        tmp_path,
        "cache/tier/via_shared_pool.h",
        '#include "cache/tier/shared_l2_pool.h"\n',
    )
    _write(
        tmp_path,
        "cache/tier/via_coordinator_relay.h",
        '#include "cache/coordinator/lone_request_admission.h"\n',
    )

    # Allowed cases: .cpp files, narrow coordinator/store headers, commented-out includes.
    _write(
        tmp_path,
        "cache/tier/disk_manager.cpp",
        '#include "cache/coordinator/cache_coordinator.h"\n'
        '#include "cache/coordinator/storage_queries.h"\n',
    )
    _write(
        tmp_path,
        "cache/tier/clean_tier.h",
        '// #include "cache/coordinator/cache_coordinator.h"\n'
        '/* #include "cache/coordinator/storage_queries.h" */\n'
        '#include "cache/coordinator/cleaning_branch.h"\n'
        '#include "cache/store/warm_host_block.h"\n',
    )

    findings = [
        f
        for f in checker.scan_csrc(tmp_path, forbidden_rules=tier_rules)
        if f.rule.startswith(("forbidden-include:", "stale-allowlist:"))
    ]
    assert [(f.rule, f.rel_path, f.target, f.line) for f in findings] == [
        (
            "forbidden-include:tier-headers-no-coordinator",
            "cache/tier/custom_tier.hpp",
            "cache/coordinator/cache_coordinator.h",
            1,
        ),
        (
            "forbidden-include:tier-headers-no-coordinator",
            "cache/tier/disk_manager.h",
            "cache/coordinator/cache_coordinator.h",
            1,
        ),
        (
            "forbidden-include:tier-headers-no-coordinator",
            "cache/tier/peer_host_landings.h",
            "cache/coordinator/storage_queries.h",
            1,
        ),
        (
            "forbidden-include:tier-headers-no-coordinator",
            "cache/tier/sub/nested_tier.h",
            "cache/coordinator/cache_coordinator.h",
            1,
        ),
        (
            "forbidden-include:tier-headers-no-coordinator",
            "cache/tier/via_coordinator_relay.h",
            "cache/coordinator/cache_coordinator.h",
            1,
        ),
        (
            "forbidden-include:tier-headers-no-coordinator",
            "cache/tier/via_shared_pool.h",
            "cache/coordinator/cache_coordinator.h",
            1,
        ),
    ]
    via_snippets = {f.rel_path: f.snippet for f in findings}
    assert (
        "via cache/tier/via_shared_pool.h -> cache/tier/shared_l2_pool.h -> "
        "cache/coordinator/cache_coordinator.h"
    ) in via_snippets["cache/tier/via_shared_pool.h"]

    # Pair-scoped allowlist still blocks a direct storage_queries.h include on
    # shared_l2_pool.h itself.
    _write(
        tmp_path,
        "cache/tier/shared_l2_pool.h",
        '#include "cache/coordinator/cache_coordinator.h"\n'
        '#include "cache/coordinator/storage_queries.h"\n',
    )
    shared_pool_findings = [
        f
        for f in checker.scan_csrc(tmp_path, forbidden_rules=tier_rules)
        if f.rel_path == "cache/tier/shared_l2_pool.h"
    ]
    assert [(f.rule, f.target, f.line) for f in shared_pool_findings] == [
        (
            "forbidden-include:tier-headers-no-coordinator",
            "cache/coordinator/storage_queries.h",
            2,
        )
    ]


def test_stale_allowlist_entry_fails_and_cannot_be_baselined(
    tmp_path: Path, capsys
) -> None:
    tier_rules = (
        _make_tier_rule(
            allowlist=frozenset(
                {
                    (
                        "cache/tier/shared_l2_pool.h",
                        "cache/coordinator/cache_coordinator.h",
                    ),
                }
            )
        ),
    )
    _write(tmp_path, "cache/coordinator/cache_coordinator.h", "#pragma once\n")
    _write(tmp_path, "cache/tier/shared_l2_pool.h", "#pragma once\n")
    baseline = tmp_path / "baseline.json"
    args = ["--csrc-root", str(tmp_path), "--baseline", str(baseline)]

    assert checker.main([*args, "--update-baseline"], forbidden_rules=tier_rules) == 1
    assert not baseline.exists()
    err = capsys.readouterr().err
    assert "[stale-allowlist:tier-headers-no-coordinator]" in err
    assert "cache/tier/shared_l2_pool.h" in err

    baseline.write_text(
        '{"stale-allowlist:tier-headers-no-coordinator|'
        'cache/tier/shared_l2_pool.h|cache/coordinator/cache_coordinator.h": 1}\n',
        encoding="utf-8",
    )
    assert checker.main(args, forbidden_rules=tier_rules) == 1
    assert "[stale-allowlist:tier-headers-no-coordinator]" in capsys.readouterr().err


def test_prefix_rule_blocks_direct_and_transitive_gds_headers(tmp_path: Path) -> None:
    _write(tmp_path, "gds_root.h", "#pragma once\n")
    _write(tmp_path, "cache/core/cache_types.h", "#pragma once\n")
    _write(tmp_path, "cache/core/gds_helper.h", "#pragma once\n")
    _write(
        tmp_path,
        "cache/core/core_relay.h",
        '#include "cache/core/gds_helper.h"\n',
    )
    _write(tmp_path, "cache/prefix/gds_local.h", "#pragma once\n")
    _write(tmp_path, "cache/prefix/prefix_mutation.h", "#pragma once\n")
    _write(tmp_path, "cache/coordinator/gds_rank_worker.h", "#pragma once\n")

    # Layer-allowed destinations that still violate prefix-no-gds (direct and transitive).
    _write(
        tmp_path,
        "cache/prefix/boundary_tree.h",
        '#include "cache/core/gds_helper.h"\n'
        '#include "gds_local.h"\n'
        '#include "gds_root.h"\n',
    )
    _write(
        tmp_path,
        "cache/prefix/via_core_relay.h",
        '#include "cache/core/core_relay.h"\n',
    )
    # Also violates layer DAG and prefix-no-gds simultaneously.
    _write(
        tmp_path,
        "cache/prefix/prefix_matcher.h",
        '#include "cache/coordinator/gds_rank_worker.h"\n',
    )
    # Clean prefix file.
    _write(
        tmp_path,
        "cache/prefix/checkpoint_tree.h",
        '#include "cache/core/cache_types.h"\n'
        '#include "cache/prefix/prefix_mutation.h"\n',
    )

    prefix_rules = (_production_rule("prefix-no-gds"),)
    findings = checker.scan_csrc(tmp_path, forbidden_rules=prefix_rules)
    assert [(f.rule, f.rel_path, f.target, f.line) for f in findings] == [
        (
            "layer-include",
            "cache/prefix/prefix_matcher.h",
            "cache/coordinator/gds_rank_worker.h",
            1,
        ),
        (
            "forbidden-include:prefix-no-gds",
            "cache/prefix/boundary_tree.h",
            "cache/core/gds_helper.h",
            1,
        ),
        (
            "forbidden-include:prefix-no-gds",
            "cache/prefix/boundary_tree.h",
            "cache/prefix/gds_local.h",
            2,
        ),
        (
            "forbidden-include:prefix-no-gds",
            "cache/prefix/boundary_tree.h",
            "gds_root.h",
            3,
        ),
        (
            "forbidden-include:prefix-no-gds",
            "cache/prefix/prefix_matcher.h",
            "cache/coordinator/gds_rank_worker.h",
            1,
        ),
        (
            "forbidden-include:prefix-no-gds",
            "cache/prefix/via_core_relay.h",
            "cache/core/gds_helper.h",
            1,
        ),
    ]


def test_forbidden_include_cannot_be_baselined_and_reports_diagnostic(
    tmp_path: Path, capsys
) -> None:
    tier_rules = (_make_tier_rule(),)
    _write(tmp_path, "cache/coordinator/cache_coordinator.h", "#pragma once\n")
    _write(
        tmp_path,
        "cache/tier/disk_manager.h",
        '#include "cache/coordinator/cache_coordinator.h"\n',
    )
    baseline = tmp_path / "baseline.json"
    args = ["--csrc-root", str(tmp_path), "--baseline", str(baseline)]

    assert checker.main([*args, "--update-baseline"], forbidden_rules=tier_rules) == 1
    assert not baseline.exists()
    err = capsys.readouterr().err
    assert "[forbidden-include:tier-headers-no-coordinator]" in err
    assert "cache/tier/disk_manager.h:1" in err
    assert 'code: #include "cache/coordinator/cache_coordinator.h"' in err
    assert "fix:" in err

    # Even a manual baseline entry cannot silence a forbidden-include rule.
    baseline.write_text(
        '{"forbidden-include:tier-headers-no-coordinator|'
        'cache/tier/disk_manager.h|cache/coordinator/cache_coordinator.h": 1}\n',
        encoding="utf-8",
    )
    assert checker.main(args, forbidden_rules=tier_rules) == 1
    assert "[forbidden-include:tier-headers-no-coordinator]" in capsys.readouterr().err


def test_custom_forbidden_include_rule_extensibility(tmp_path: Path) -> None:
    _write(tmp_path, "cache/eviction/lru/lru_evictor.h", "#pragma once\n")
    _write(tmp_path, "cache/eviction/gds/gds_tiered.h", "#pragma once\n")
    _write(
        tmp_path,
        "cache/eviction/eviction_facade.h",
        '#include "cache/eviction/lru/lru_evictor.h"\n'
        '#include "cache/eviction/gds/gds_tiered.h"\n',
    )
    _write(
        tmp_path,
        "cache/eviction/eviction_facade.cpp",
        '#include "cache/eviction/lru/lru_evictor.h"\n',
    )
    _write(
        tmp_path,
        "cache/eviction/lru/lru_helper.h",
        '#include "cache/eviction/lru/lru_evictor.h"\n',
    )

    custom_rules = (
        checker.ForbiddenIncludeRule(
            name="eviction-facade-no-policy-headers",
            source_globs=("cache/eviction/*.h", "cache/eviction/*.hpp"),
            forbidden_target_globs=("cache/eviction/lru/**", "cache/eviction/gds/**"),
            guidance="Eviction facade headers must not include lru/ or gds/ headers.",
        ),
    )

    forbidden = [
        f
        for f in checker.scan_csrc(tmp_path, forbidden_rules=custom_rules)
        if f.rule.startswith("forbidden-include:")
    ]
    assert [(f.rule, f.rel_path, f.target, f.line) for f in forbidden] == [
        (
            "forbidden-include:eviction-facade-no-policy-headers",
            "cache/eviction/eviction_facade.h",
            "cache/eviction/lru/lru_evictor.h",
            1,
        ),
        (
            "forbidden-include:eviction-facade-no-policy-headers",
            "cache/eviction/eviction_facade.h",
            "cache/eviction/gds/gds_tiered.h",
            2,
        ),
    ]


def test_repository_csrc_passes_checked_in_baseline() -> None:
    assert checker.main([]) == 0
