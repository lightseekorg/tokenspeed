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

"""Publish a scheduler link report from the trusted default branch."""

import hashlib
import io
import json
import os
import re
import zipfile
from pathlib import Path

from kernel_benchmark_comment import GitHubClient

LIMIT = 512 * 1024
MARKER = re.compile(
    r"^<!-- tokenspeed-scheduler-link:v1 (\d+) (\d+) ([0-9a-f,]*) -->\n"
)


def read_report(archive: bytes) -> dict:
    # The archive came from a PR. Read only data, never extract or run its files.
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        if z.namelist() != ["scheduler-link-comment.json"]:
            raise ValueError("Expected a single scheduler link report")
        with z.open("scheduler-link-comment.json") as f:
            data = f.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError("Oversized scheduler link report")
    report = json.loads(data)
    current, added = report["current"], report["added"]
    if not (
        type(report["pr"]) is int
        and report["pr"] > 0
        and type(report["snapshot"]) is bool
        and isinstance(current, list)
        and all(isinstance(s, str) for s in current)
        and isinstance(added, dict)
        and added.keys() <= set(current)
        and all(
            isinstance(h, list) and all(isinstance(t, str) for t in h)
            for h in added.values()
        )
    ):
        raise ValueError("Invalid scheduler link report")
    return report


def symbol_id(name: str) -> str:
    # A cold comparison cannot detect a lost caller. Remember which symbols
    # were flagged so that a later cache miss cannot falsely clear them.
    return hashlib.sha256(name.encode()).hexdigest()[:16]


def render(report: dict, run: dict, repo: str, previous: set[str]) -> str:
    added = report["added"].copy()
    if not report["snapshot"]:
        for name in report["current"]:
            if symbol_id(name) in previous:
                added.setdefault(name, ["previously reported, still absent"])
    ids = ",".join(sorted(symbol_id(s) for s in added))
    marker = (
        f"<!-- tokenspeed-scheduler-link:v1 {run['id']} {run['run_attempt']} {ids} -->"
    )
    lines = [marker, "### Scheduler link report (advisory)", ""]
    if added:
        noun = "candidate" if len(added) == 1 else "candidates"
        lines.append(
            f"**{len(added)} {noun}** absent from the release host. Check other consumers before removal."
        )
        for name, hints in sorted(added.items())[:10]:
            text = " — ".join([name, *hints])
            text = " ".join(text.split()).replace("`", "'").replace("@", "(at)")
            lines.append(f"- `{text[:350]}`")
    else:
        lines.append("**Cleared** — no new candidates remain in this check.")
    mode = "Main snapshot" if report["snapshot"] else "Base source names only"
    url = f"https://github.com/{repo}/actions/runs/{run['id']}/attempts/{run['run_attempt']}"
    lines.extend(["", f"{mode} · [Full report for `{run['head_sha'][:9]}`]({url})"])
    body = "\n".join(lines)
    if len(body) > 60000:
        raise ValueError("Oversized scheduler comment")
    return body


def publish(client: GitHubClient, event: dict, report: dict) -> None:
    repo = event["repository"]["full_name"]
    run = event["workflow_run"]
    number = report["pr"]
    if run["pull_requests"] and number not in {
        p["number"] for p in run["pull_requests"]
    }:
        return
    # Fork runs can omit pull_requests. Bind the proposed PR to the actual
    # run's repository, branch and commit, even when the number was supplied.
    pr = client.get_json(f"/repos/{repo}/pulls/{number}")
    head, base = pr["head"], pr["base"]
    if (
        pr["state"] != "open"
        or base["repo"]["full_name"] != repo
        or base["ref"] != event["repository"]["default_branch"]
        or head["sha"] != run["head_sha"]
        or head["ref"] != run["head_branch"]
        or not head["repo"]
        or head["repo"]["full_name"] != run["head_repository"]["full_name"]
    ):
        return

    path = f"/repos/{repo}/issues/{number}/comments"
    for page in range(1, 11):
        comments = client.get_json(f"{path}?per_page=100&page={page}")
        for comment in comments:
            author = comment.get("user") or {}
            if (
                author.get("login") != "github-actions[bot]"
                or author.get("type") != "Bot"
            ):
                continue
            match = MARKER.match(comment["body"])
            if not match:
                continue
            if (int(match[1]), int(match[2])) >= (run["id"], run["run_attempt"]):
                return
            if not report["added"] and not match[3]:
                return  # Already cleared.
            previous = set(match[3].split(","))
            client.patch_json(
                f"/repos/{repo}/issues/comments/{comment['id']}",
                {"body": render(report, run, repo, previous)},
            )
            return
        if len(comments) < 100:
            if report["added"]:
                client.post_json(path, {"body": render(report, run, repo, set())})
            return
    raise ValueError("Too many comments to establish ownership")


def main() -> None:
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    run = event["workflow_run"]
    if run["event"] != "pull_request" or run["conclusion"] != "success":
        return
    client = GitHubClient(
        os.environ["GITHUB_TOKEN"],
        os.environ.get("GITHUB_API_URL", "https://api.github.com"),
    )
    repo = event["repository"]["full_name"]
    name = f"scheduler-link-{run['id']}-{run['run_attempt']}"
    artifacts = client.get_json(
        f"/repos/{repo}/actions/runs/{run['id']}/artifacts?name={name}"
    )["artifacts"]
    if len(artifacts) != 1 or artifacts[0]["name"] != name or artifacts[0]["expired"]:
        return
    archive = client.get_bytes(
        f"/repos/{repo}/actions/artifacts/{artifacts[0]['id']}/zip", LIMIT
    )
    publish(client, event, read_report(archive))


if __name__ == "__main__":
    main()
