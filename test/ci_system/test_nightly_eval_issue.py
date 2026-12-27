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
import json

import nightly_eval_issue
import pytest
from nightly_eval_issue import main, report, tasks_below_limit

REPO = "lightseekorg/tokenspeed"
RUN = f"https://github.com/{REPO}/actions/runs/5/attempts/1"


class FakeGitHub:
    """Keep issues in memory; issues of other tasks fill the first page."""

    def __init__(self, passing_runs):
        self.passing_runs = passing_runs
        self.issues = [{"number": n, "body": None} for n in range(1, 101)]
        self.comments = []

    def get_json(self, path):
        if "/actions/workflows/" in path:
            return {"workflow_runs": self.passing_runs}
        page = int(path.rsplit("page=", 1)[1])
        return self.issues[(page - 1) * 100 : page * 100]

    def post_json(self, path, payload):
        if path == f"/repos/{REPO}/issues":
            self.issues.append({"number": len(self.issues) + 1, **payload})
        else:
            self.comments.append((path, payload["body"]))


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"ok": False, "eval_score_check": {"passed": False}}, ["eval-a"]),
        ({"ok": True, "eval_score_check": {"passed": True}}, []),
        ({"ok": False, "error": "server exited before readiness"}, []),
        ({"ok": False, "executed_stages": ["install"]}, []),
    ],
    ids=["low-score", "passed", "crash", "failed-install"],
)
def test_only_a_score_below_the_limit_is_reported(tmp_path, result, expected):
    path = tmp_path / "pr-test-eval-a" / "result.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"task": "eval-a", **result}))

    assert tasks_below_limit(tmp_path) == expected


def test_results_are_found_with_and_without_artifact_folders(tmp_path):
    low = {"ok": False, "eval_score_check": {"passed": False}}
    for folder, task in (("one", "eval-a"), ("two/pr-test-eval-b", "eval-b")):
        artifact = tmp_path / folder
        (artifact / "published").mkdir(parents=True)
        (artifact / "result.json").write_text(json.dumps({"task": task, **low}))
        (artifact / "published" / "result.json").write_text("{}")

    assert tasks_below_limit(tmp_path / "one") == ["eval-a"]
    assert tasks_below_limit(tmp_path / "two") == ["eval-b"]


def test_a_second_miss_comments_on_the_open_issue_of_the_same_task():
    client = FakeGitHub([{"head_sha": "b" * 40}])

    report(client, REPO, "eval-a", "a" * 40, RUN)
    report(client, REPO, "eval-a", "c" * 40, RUN)
    report(client, REPO, "eval-a-long", "c" * 40, RUN)

    opened = client.issues[100:]
    assert [issue["title"].rsplit(" ", 1)[1] for issue in opened] == [
        "eval-a",
        "eval-a-long",
    ]
    for fact in ("a" * 40, "b" * 40, RUN):
        assert fact in opened[0]["body"]
    ((path, body),) = client.comments
    assert path == f"/repos/{REPO}/issues/101/comments"
    assert "c" * 40 in body


def test_first_miss_without_a_passing_run_says_none():
    client = FakeGitHub([])

    report(client, REPO, "eval-a", "a" * 40, RUN)

    assert "passed: none" in client.issues[-1]["body"]


def test_no_result_file_fails_the_report(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["nightly_eval_issue.py", str(tmp_path)])

    with pytest.raises(SystemExit, match="No task result"):
        main()


def test_issue_links_the_attempt_that_ran_the_eval(tmp_path, monkeypatch):
    low = {"task": "eval-a", "ok": False, "eval_score_check": {"passed": False}}
    (tmp_path / "result.json").write_text(json.dumps(low))
    client = FakeGitHub([])
    monkeypatch.setattr(nightly_eval_issue, "GitHubClient", lambda *args: client)
    monkeypatch.setattr("sys.argv", ["nightly_eval_issue.py", str(tmp_path)])
    for name, value in {
        "GITHUB_REPOSITORY": REPO,
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_API_URL": "https://api.github.com",
        "GITHUB_TOKEN": "unused",
        "GITHUB_SHA": "a" * 40,
        "GITHUB_RUN_ID": "5",
        "GITHUB_RUN_ATTEMPT": "2",  # Only the report job ran again.
        "RESULT_ATTEMPT": "1",
    }.items():
        monkeypatch.setenv(name, value)

    main()

    assert f"- Run: {RUN}\n" in client.issues[-1]["body"]
