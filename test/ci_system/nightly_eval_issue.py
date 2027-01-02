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
"""Open or update one issue for each nightly eval that ended below its limit."""

import json
import os
import sys
from pathlib import Path

from kernel_benchmark_comment import GitHubClient

WORKFLOW = "amd-mi350-nightly-tests.yml"


def tasks_below_limit(results: Path) -> list[str]:
    """Return the tasks whose last attempt gave a score that missed the limit.

    pipeline.py records ``eval_score_check`` only when that attempt gave a
    score, so a crash, a timeout or a failed install is not in the list.
    """
    below = set()
    # download-artifact adds a folder per artifact only when there are several.
    for path in sorted(results.rglob("result.json")):
        if "published" in path.relative_to(results).parts:
            continue  # Files of the eval itself.
        result = json.loads(path.read_text(encoding="utf-8"))
        check = result.get("eval_score_check")
        if check and not check["passed"]:
            below.add(result["task"])
    return sorted(below)


def last_passing_commit(client: GitHubClient, repo: str) -> str | None:
    runs = client.get_json(
        f"/repos/{repo}/actions/workflows/{WORKFLOW}/runs"
        "?branch=main&status=success&per_page=1"
    )["workflow_runs"]
    return runs[0]["head_sha"] if runs else None


def find_open_issue(client: GitHubClient, repo: str, marker: str) -> int | None:
    path = f"/repos/{repo}/issues?state=open&creator=github-actions%5Bbot%5D"
    page = 1
    while issues := client.get_json(f"{path}&per_page=100&page={page}"):
        for issue in issues:
            if (issue["body"] or "").startswith(marker):
                return issue["number"]
        page += 1
    return None


def report(client: GitHubClient, repo: str, task: str, sha: str, run_url: str) -> None:
    marker = f"<!-- tokenspeed-nightly-eval:v1 {task} -->"
    facts = (
        f"- Commit: {sha}\n"
        f"- Last nightly run that passed: {last_passing_commit(client, repo) or 'none'}\n"
        f"- Run: {run_url}\n"
    )
    number = find_open_issue(client, repo, marker)
    if number is not None:
        client.post_json(
            f"/repos/{repo}/issues/{number}/comments",
            {"body": f"Below the limit again.\n\n{facts}"},
        )
        return
    client.post_json(
        f"/repos/{repo}/issues",
        {
            "title": f"Nightly eval below its score limit: {task}",
            "body": (
                f"{marker}\n"
                f"The nightly eval `{task}` ended below its score limit on `main`, "
                "also after its retries.\n\n"
                f"{facts}\n"
                "The score is in the summary of the run. While this issue is open, "
                "later misses are added as comments. Close it when the eval passes "
                "again.\n"
            ),
        },
    )


def main() -> None:
    results = Path(sys.argv[1])
    if not any(results.rglob("result.json")):
        raise SystemExit("No task result to report on")
    repo = os.environ["GITHUB_REPOSITORY"]
    run_url = (
        f"{os.environ['GITHUB_SERVER_URL']}/{repo}/actions/runs/"
        f"{os.environ['GITHUB_RUN_ID']}/attempts/{os.environ['RESULT_ATTEMPT']}"
    )
    client = GitHubClient(os.environ["GITHUB_TOKEN"], os.environ["GITHUB_API_URL"])
    for task in tasks_below_limit(results):
        report(client, repo, task, os.environ["GITHUB_SHA"], run_url)


if __name__ == "__main__":
    main()
