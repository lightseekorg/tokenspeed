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

import subprocess
from pathlib import Path

import pytest
from scheduler_link_report import additions, candidates, source_hints


def roots() -> set[str]:
    return {
        "PyInit__host",
        "PyInit_tokenspeed_scheduler_ext",
        "ts_scheduler_plan_into_python",
    }


def test_bridge_prefix_match_does_not_hide_unlinked_entry():
    bridge = "ts_scheduler$cxxbridge1$7$plan_transfer"
    core_symbol = "tokenspeed::Scheduler::plan(int)"
    host = roots() | {bridge, "tokenspeed::Scheduler::plan()"}
    result = candidates(
        {bridge, "ts_scheduler$cxxbridge1$7$plan"},
        {core_symbol, "tokenspeed::Scheduler::plan()"},
        host,
    )
    assert result == {"ffi::plan", core_symbol}


def test_candidates_keep_overloads_and_exclude_compiler_generated_functions():
    host = roots() | {"ts_scheduler$cxxbridge1$1$bound", "tokenspeed::Ready::go(int)"}
    core = {
        "tokenspeed::Ready::go(int)",
        "tokenspeed::Ready::go(long)",
        "tokenspeed::Ready::go() [clone .isra.0]",
        "tokenspeed::Ready::go()::local",
        "tokenspeed::Ready::go() (.cold.1)",
        "std::Ready::go()",
    }
    assert candidates({"ts_scheduler$cxxbridge1$1$bound"}, core, host) == {
        "tokenspeed::Ready::go(long)"
    }


@pytest.mark.parametrize("host", [roots() - {"PyInit__host"}, roots()])
def test_candidates_reject_missing_roots_or_missing_matches(host):
    with pytest.raises(ValueError):
        candidates(
            {"ts_scheduler$cxxbridge1$1$missing"}, {"tokenspeed::X::run()"}, host
        )


def test_abi_tag_is_part_of_the_symbol_but_not_the_test_name(tmp_path: Path):
    bridge = "ts_scheduler$cxxbridge1$7$bound"
    tagged = "tokenspeed::Scheduler::summary[abi:cxx11]() const"
    untagged = "tokenspeed::Scheduler::summary() const"
    absent = candidates({bridge}, {tagged, untagged}, roots() | {bridge, untagged})
    assert absent == {tagged}
    tests = tmp_path / "tokenspeed-scheduler/tests/cpp"
    tests.mkdir(parents=True)
    (tests / "summary.cpp").write_text(
        "TEST(Scheduler, summary_format) { scheduler.summary(); }"
    )
    assert source_hints(tmp_path, absent) == {tagged: ["test name match"]}


@pytest.mark.parametrize("called", ["first", "lookup"])
def test_hints_match_any_wrapper_or_direct_call(tmp_path: Path, called: str):
    crate = tmp_path / "tokenspeed-engine/crates/ts-scheduler"
    (crate / "src").mkdir(parents=True)
    (crate / "tests").mkdir()
    (crate / "src/lib.rs").write_text(
        "pub fn first() { ffi::lookup(); }\n" "pub fn second() { ffi::lookup(); }\n"
    )
    (crate / "tests/lookup.rs").write_text(f"fn run() {{ api::{called}(); }}\n")
    hints = source_hints(tmp_path, {"ffi::lookup"})
    assert hints["ffi::lookup"] == ["pub fn first", "pub fn second", "test name match"]


def test_source_hints_find_public_wrapper_function_pointer_and_test_name(
    tmp_path: Path,
):
    rust = tmp_path / "tokenspeed-engine/crates/ts-scheduler/src"
    tests = tmp_path / "tokenspeed-engine/crates/ts-scheduler/tests"
    cpp = tmp_path / "tokenspeed-scheduler/tests/cpp"
    rust.mkdir(parents=True)
    tests.mkdir(parents=True)
    cpp.mkdir(parents=True)
    (rust / "lib.rs").write_text(
        "pub fn wrapper() { let _ = Option::None.map_or(0, ffi::exposed); }\n"
        "#[cfg(test)]\nmod tests {\n #[test]\n fn check_wrapper() { Self::wrapper(); }\n}\n"
    )
    (tests / "integration.rs").write_text("fn invoked() { ffi::invoked(); }\n")
    (cpp / "scheduler_test.cpp").write_text(
        "TEST(Scheduler, core_run) { core_run(); }\n"
    )
    assert source_hints(
        tmp_path, {"ffi::exposed", "ffi::invoked", "tokenspeed::Core::core_run()"}
    ) == {
        "ffi::exposed": ["pub fn wrapper", "test name match"],
        "ffi::invoked": ["test name match"],
        "tokenspeed::Core::core_run()": ["test name match"],
    }


def test_matching_main_snapshot_ignores_old_and_removed_candidates(tmp_path: Path):
    snapshot = tmp_path / "main.json"
    snapshot.write_text(
        '["ffi::previous_entry", "tokenspeed::Core::overload(int)", "ffi::removed"]'
    )
    current = {
        "ffi::previous_entry",
        "tokenspeed::Core::overload(int)",
        "tokenspeed::Core::overload(long)",
    }
    assert additions(current, "main", snapshot) == {"tokenspeed::Core::overload(long)"}


def test_cold_start_compares_names_against_base_tree(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    source = tmp_path / "tokenspeed-engine/crates/ts-scheduler/src/lib.rs"
    source.parent.mkdir(parents=True)
    source.write_text("fn previous_entry() {}\n")
    subprocess.run(["git", "add", "."], check=True)
    tree = subprocess.check_output(["git", "write-tree"], text=True).strip()
    source.write_text("fn new_entry() {}\n")
    monkeypatch.chdir(tmp_path / "tokenspeed-engine")
    current = {
        "ffi::previous_entry",
        "ffi::new_entry",
        "tokenspeed::Core::new_method()",
    }
    assert additions(current, tree, tmp_path / "missing.json") == {
        "ffi::new_entry",
        "tokenspeed::Core::new_method()",
    }
