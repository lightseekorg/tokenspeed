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

import io
import json
import unittest
import zipfile

from scheduler_link_comment import publish, read_report

REPO = "lightseekorg/tokenspeed"
HEAD = "a" * 40


def event(run=12, sha=HEAD, attempt=1):
    return {
        "repository": {"full_name": REPO, "default_branch": "main"},
        "workflow_run": {
            "id": run,
            "run_attempt": attempt,
            "head_sha": sha,
            "head_branch": "topic",
            "head_repository": {"full_name": "owner/tokenspeed"},
            "pull_requests": [{"number": 7}],
        },
    }


def report(*symbols, snapshot=True, previous=()):
    return {
        "pr": 7,
        "snapshot": snapshot,
        "current": [*symbols, *previous],
        "added": {symbol: ["test name match"] for symbol in symbols},
    }


class FakeGitHub:
    def __init__(self):
        self.pr = {
            "state": "open",
            "head": {
                "sha": HEAD,
                "ref": "topic",
                "repo": {"full_name": "owner/tokenspeed"},
            },
            "base": {"ref": "main", "repo": {"full_name": REPO}},
        }
        self.comments = []
        self.updates = 0

    def get_json(self, path):
        if path == f"/repos/{REPO}/pulls/7":
            return self.pr
        assert path.startswith(f"/repos/{REPO}/issues/7/comments?")
        start = (int(path.split("page=")[-1]) - 1) * 100
        return self.comments[start : start + 100]

    def post_json(self, path, payload):
        assert path == f"/repos/{REPO}/issues/7/comments"
        self.comments.append(
            {
                "id": len(self.comments) + 1,
                "body": payload["body"],
                "user": {"login": "github-actions[bot]", "type": "Bot"},
            }
        )

    def patch_json(self, path, payload):
        assert path.startswith(f"/repos/{REPO}/issues/comments/")
        self.comments[int(path.rsplit("/", 1)[1]) - 1]["body"] = payload["body"]
        self.updates += 1


def archive(data):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        z.writestr("scheduler-link-comment.json", json.dumps(data))
    return stream.getvalue()


class SchedulerLinkCommentTest(unittest.TestCase):
    def test_silent_then_one_comment_across_pushes_and_cleanup(self):
        client = FakeGitHub()
        publish(client, event(11), report())
        assert not client.comments
        publish(client, event(), report("ffi::first"))
        assert "ffi::first" in client.comments[0]["body"]
        client.pr["head"]["sha"] = "b" * 40
        publish(client, event(13, "b" * 40), report("ffi::second"))
        body = client.comments[0]["body"]
        assert "ffi::second" in body and "ffi::first" not in body
        publish(client, event(14, "b" * 40), report())
        publish(client, event(15, "b" * 40), report())
        assert "Cleared" in client.comments[0]["body"]
        assert len(client.comments) == 1 and client.updates == 2

    def test_cold_comparison_keeps_unverified_findings_across_partial_updates(self):
        client = FakeGitHub()
        publish(client, event(), report("ffi::old"))
        publish(
            client, event(13), report("ffi::new", snapshot=False, previous=["ffi::old"])
        )
        assert "ffi::old" in client.comments[0]["body"]
        assert "ffi::new" in client.comments[0]["body"]
        publish(client, event(14), report(snapshot=False, previous=["ffi::old"]))
        assert "Cleared" not in client.comments[0]["body"]
        publish(client, event(15), report(snapshot=False))
        assert "Cleared" in client.comments[0]["body"]

    def test_foreign_comment_is_untouched_and_older_runs_cannot_overwrite(self):
        client = FakeGitHub()
        publish(client, event(), report("ffi::old"))
        original = client.comments[0]["body"]
        client.comments[0]["user"] = {"login": "alice", "type": "User"}
        client.comments.extend([client.comments[0]] * 99)
        publish(client, event(13, attempt=2), report("ffi::next"))
        publish(client, event(13), report())
        publish(client, event(13, attempt=2), report())
        assert client.updates == 0
        publish(client, event(14), report())
        assert len(client.comments) == 101
        assert client.comments[0]["body"] == original
        assert "Cleared" in client.comments[-1]["body"]

    def test_only_the_current_open_pr_for_the_triggering_head_is_eligible(self):
        client = FakeGitHub()
        publish(client, event(12, "c" * 40), report("ffi::wrong_sha"))
        trigger = event()
        trigger["workflow_run"]["pull_requests"] = [{"number": 8}]
        publish(client, trigger, report("ffi::wrong_pr"))
        trigger["workflow_run"]["pull_requests"] = []
        client.pr["head"]["repo"]["full_name"] = "other/tokenspeed"
        publish(client, trigger, report("ffi::wrong_fork"))
        assert not client.comments
        client.pr["head"]["repo"]["full_name"] = "owner/tokenspeed"
        publish(client, trigger, report("ffi::valid_fork"))
        assert "ffi::valid_fork" in client.comments[0]["body"]
        client.pr["state"] = "closed"
        publish(client, event(13), report())
        assert not client.updates

    def test_untrusted_report_is_bounded_and_cannot_add_comment_markup(self):
        client = FakeGitHub()
        names = [f"ffi::name{i}" for i in range(14)]
        names[0] = "ffi::a`\n@someone"
        publish(client, event(), read_report(archive(report(*names))))
        body = client.comments[0]["body"]
        assert "@someone" not in body and body.count("\n- ") == 10
        with self.assertRaises(ValueError):
            read_report(archive({**report("ffi::x"), "current": []}))
        with self.assertRaises(ValueError):
            read_report(archive(report("x" * 600000)))


if __name__ == "__main__":
    unittest.main()
