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

"""Publish a component and update its downstream dependency with resumable stages."""

import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from cryptography import x509
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

REPO = "lightseekorg/tokenspeed"
WHL = "lightseekorg/whl"
IDENTITY = "243258330+lightseek-bot@users.noreply.github.com"
SCHEDULER_STAGES = ("scheduler-version", "scheduler-publish")
MLA_STAGES = ("mla-version", "mla-publish", "mla-dependency")
FUTURETENSOR_STAGES = (
    "futuretensor-version",
    "futuretensor-publish",
    "futuretensor-dependency",
)
FUTURETENSOR_DISTRIBUTIONS = ("futuretensor", "tokenspeed-futuretensor")
PROJECTS = {
    "tokenspeed-engine": "tokenspeed-engine/pyproject.toml",
    "tokenspeed-mla": "tokenspeed-mla/pyproject.toml",
    "tokenspeed-scheduler": "tokenspeed-scheduler/pyproject.toml",
    "futuretensor": "tokenspeed-futuretensor/pyproject.toml",
    "tokenspeed": "python/pyproject.toml",
}


def command(*args, cwd=None, env=None):
    return subprocess.check_output(args, text=True, cwd=cwd, env=env).strip()


def request(url, *, github, data=None, accept="application/json"):
    headers = {"Accept": "application/vnd.github+json" if github else accept}
    if github:
        if not url.startswith("https://api.github.com/"):
            raise ValueError("Unexpected GitHub API destination")
        headers.update(
            {
                "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
                "X-GitHub-Api-Version": "2026-03-10",
            }
        )
    if data is not None:
        headers["Content-Type"] = "application/json"
    body = json.dumps(data).encode() if data is not None else None
    with urllib.request.urlopen(
        urllib.request.Request(url, data=body, headers=headers), timeout=30
    ) as response:
        content = response.read()
        return json.loads(content) if content else None


def api(path, *, data=None):
    return request(
        f"https://api.github.com/repos/{REPO}/{path}", github=True, data=data
    )


def pypi(package, version=None):
    suffix = f"/{version}" if version else ""
    try:
        return request(f"https://pypi.org/pypi/{package}{suffix}/json", github=False)
    except urllib.error.HTTPError as error:
        if error.code == 404 and version:
            return None
        raise


def latest_version(package):
    releases = pypi(package)["releases"]
    versions = [
        Version(v)
        for v, files in releases.items()
        if files
        and any(not f["yanked"] for f in files)
        and not Version(v).is_prerelease
        and not Version(v).is_devrelease
        and not Version(v).is_postrelease
    ]
    return str(max(versions))


def source_sha(package, version, workflow):
    """Read source claims served by PyPI; this is not signature verification."""
    release = pypi(package, version)
    if (
        release is None
        or not release["urls"]
        or any(f["yanked"] for f in release["urls"])
    ):
        raise RuntimeError(f"{package} {version} is missing or has yanked files")
    sources = set()
    for file in release["urls"]:
        filename = urllib.parse.quote(file["filename"], safe="")
        provenance = request(
            f"https://pypi.org/integrity/{package}/{version}/{filename}/provenance",
            github=False,
        )
        claims = set()
        for bundle in provenance["attestation_bundles"]:
            publisher = bundle["publisher"]
            if (
                publisher.get("repository") != REPO
                or publisher.get("workflow") != workflow
            ):
                continue
            for attestation in bundle["attestations"]:
                statement = json.loads(
                    base64.b64decode(attestation["envelope"]["statement"])
                )
                if statement["subject"] != [
                    {
                        "name": file["filename"],
                        "digest": {"sha256": file["digests"]["sha256"]},
                    }
                ]:
                    raise RuntimeError(
                        f"Provenance digest mismatch for {file['filename']}"
                    )
                certificate = x509.load_der_x509_certificate(
                    base64.b64decode(
                        attestation["verification_material"]["certificate"]
                    )
                )

                def claim(number):
                    return certificate.extensions.get_extension_for_oid(
                        x509.ObjectIdentifier(f"1.3.6.1.4.1.57264.1.{number}")
                    ).value.value.decode()

                if (
                    claim(5) != REPO
                    or claim(1) != "https://token.actions.githubusercontent.com"
                ):
                    raise RuntimeError("Unexpected provenance repository or issuer")
                sha = claim(3)
                if not re.fullmatch(r"[0-9a-f]{40}", sha):
                    raise RuntimeError("Invalid provenance source SHA")
                claims.add(sha)
        if len(claims) != 1:
            raise RuntimeError(
                f"Missing or ambiguous source provenance for {file['filename']}"
            )
        sources.update(claims)
    if len(sources) != 1:
        raise RuntimeError(f"{package} {version} contains files from different commits")
    return sources.pop()


def read_version(package):
    return tomllib.loads(Path(PROJECTS[package]).read_text())["project"]["version"]


def requirements(path):
    text = Path(path).read_text()
    lines = (
        tomllib.loads(text)["project"]["dependencies"]
        if path.endswith(".toml")
        else text.splitlines()
    )
    return {
        canonicalize_name(r.name): r
        for line in lines
        if line.strip() and not line.startswith("#")
        for r in [Requirement(line)]
    }


def check_tree(sha, directory):
    command("git", "fetch", "--no-tags", "origin", sha)
    command("git", "merge-base", "--is-ancestor", sha, "HEAD")
    if (
        subprocess.run(
            ["git", "diff", "--quiet", sha, "HEAD", "--", directory]
        ).returncode
        != 0
    ):
        raise RuntimeError(
            f"Unreleased changes under {directory}; manual upstream release required"
        )


def next_version(current, published, requested):
    for value in (current, published, requested):
        if value and not re.fullmatch(r"\d+\.\d+\.\d+", value):
            raise ValueError(f"Expected a stable major.minor.patch version: {value}")
    if requested:
        if Version(requested) <= Version(published) or Version(requested) <= Version(
            current
        ):
            raise ValueError("Requested version would reuse or downgrade a release")
        return requested
    major, minor, patch = max(Version(current), Version(published)).release
    return f"{major}.{minor}.{patch + 1}"


def replace(path, pattern, replacement):
    text, count = re.subn(pattern, replacement, Path(path).read_text(), flags=re.M)
    if count != 1:
        raise RuntimeError(f"Expected one version declaration in {path}")
    Path(path).write_text(text)


def verify_stable_engine():
    """Require a published stable engine matching the runtime's source and pin."""
    version = read_version("tokenspeed-engine")
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise RuntimeError("TokenSpeed requires a stable engine version")
    dependency = requirements(PROJECTS["tokenspeed"])["tokenspeed-engine"]
    if str(dependency.specifier) != f"=={version}":
        raise RuntimeError(f"TokenSpeed must pin tokenspeed-engine=={version}")
    sha = source_sha("tokenspeed-engine", version, "release-tokenspeed-engine.yml")
    check_tree(sha, "tokenspeed-engine")
    return version


def version_pr_ready(pr):
    if pr["isDraft"] or pr["reviewDecision"] == "CHANGES_REQUESTED":
        raise RuntimeError("Version PR requires manual review")
    if pr["mergeable"] == "CONFLICTING":
        raise RuntimeError("Version PR has merge conflicts")
    return pr["mergeable"] == "MERGEABLE"


def merge_policy():
    """Use an existing, explicit bot exemption; never change repository rules."""
    user_id = int(command("gh", "api", "user", "--jq", ".id"))
    rules = api("rules/branches/main")
    verified = set()
    for rule in rules:
        if (
            rule["ruleset_source"] != REPO
            or rule["ruleset_source_type"] != "Repository"
        ):
            return False
        if rule["ruleset_id"] in verified:
            continue
        actors = api(f"rulesets/{rule['ruleset_id']}")["bypass_actors"]
        if not any(
            actor["actor_type"] == "User"
            and actor["actor_id"] == user_id
            and actor["bypass_mode"] == "always"
            for actor in actors
        ):
            return False
        verified.add(rule["ruleset_id"])
    return True


class MainAdvanced(RuntimeError):
    """The release must validate a new main tip before retrying."""


class ComponentRelease:
    """Release one component, then update its downstream requirement if it has one."""

    package: str
    stages: tuple[str, ...]
    pr_files: dict[str, list[str]]
    pr_body: str

    def __init__(self, state_path, stage):
        self.path = state_path
        self.stage = stage
        self.state = (
            json.loads(state_path.read_text())
            if state_path.exists()
            else {
                "run_id": os.environ["GITHUB_RUN_ID"],
                "stages": {},
                "runs": {},
                "versions": {},
            }
        )
        if self.state["run_id"] != os.environ["GITHUB_RUN_ID"]:
            raise RuntimeError(
                "Recovery state belongs to a different component release run"
            )
        self.deadline = time.monotonic() + 340 * 60
        self.phase = self.state["stages"].setdefault(stage, {})

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state, indent=2) + "\n")
        temporary.replace(self.path)

    def pause(self):
        if time.monotonic() >= self.deadline:
            raise RuntimeError(
                "Timed out; inspect recorded child runs and resume after manual intervention"
            )
        time.sleep(30)

    def guard(self):
        if (
            os.environ["GITHUB_REPOSITORY"] != REPO
            or os.environ["GITHUB_REF"] != "refs/heads/main"
        ):
            raise RuntimeError(
                "Component releases must run from the source repository's main branch"
            )
        command("gh", "auth", "status")
        if command("gh", "api", "user", "--jq", ".login") != "lightseek-bot":
            raise RuntimeError("LIGHTSEEK_BOT_TOKEN must authenticate lightseek-bot")
        for repo in (REPO, WHL):
            if (
                command(
                    "gh",
                    "repo",
                    "view",
                    repo,
                    "--json",
                    "visibility",
                    "--jq",
                    ".visibility",
                )
                != "PUBLIC"
            ):
                raise RuntimeError(f"Expected a public release destination: {repo}")
        remote = command("git", "remote", "get-url", "--push", "origin").removesuffix(
            ".git"
        )
        if remote != f"https://github.com/{REPO}":
            raise RuntimeError("Unexpected source push destination")
        command("git", "config", "user.name", "lightseek-bot")
        command("git", "config", "user.email", IDENTITY)
        command("gh", "auth", "setup-git", "--hostname", "github.com")

    def checkout_main(self):
        command(
            "git",
            "fetch",
            "--no-tags",
            "origin",
            "refs/heads/main:refs/remotes/origin/main",
        )
        command("git", "checkout", "--detach", "origin/main")

    def require_main(self, sha):
        remote = command("git", "ls-remote", "origin", "refs/heads/main")
        if not remote:
            raise RuntimeError("Cannot determine the main branch tip")
        if remote.split()[0] != sha:
            raise MainAdvanced("Main changed during release")

    def verify_version_diff(self, stage, base, head):
        parents = command("git", "rev-list", "--parents", "-n", "1", head).split()
        if parents != [head, base]:
            raise RuntimeError(
                "Version PR must be one commit on the validated main chain"
            )
        command("git", "checkout", "--detach", base)
        options = ("--binary", "--full-index", "--no-ext-diff", "--no-renames")
        try:
            self.update_metadata(stage)
            expected = command("git", "diff", *options, base)
        finally:
            command("git", "reset", "--hard", base)
        actual = command("git", "diff", *options, base, head)
        if not expected or actual != expected:
            raise RuntimeError(
                "Version PR contains changes outside the expected metadata update"
            )

    def fast_forward_version(self, stage, pr):
        self.gate()
        phase = self.state["stages"][stage]
        base = self.version_base(stage)
        if phase["base"] != base or pr["headRefOid"] != phase["head"]:
            raise RuntimeError("Version PR source changed outside this release")
        command("git", "fetch", "--no-tags", "origin", phase["head"])
        self.verify_version_diff(stage, base, phase["head"])
        command("git", "fetch", "--no-tags", "origin", "main")
        remote = command("git", "rev-parse", "FETCH_HEAD")
        if remote != base:
            # GitHub can still report OPEN after this commit and a later merge
            # have both landed. Wait for the recorded PR instead of replacing it.
            if command("git", "merge-base", phase["head"], remote) == phase["head"]:
                self.pause()
                return
            raise MainAdvanced("Main changed during release")
        if pr["baseRefOid"] != base:
            raise RuntimeError("Version PR base changed outside this release")
        if not merge_policy():
            raise RuntimeError(
                "Version merging requires an existing explicit bot exemption"
            )
        live = json.loads(
            command(
                "gh",
                "pr",
                "view",
                str(phase["pr"]),
                "--repo",
                REPO,
                "--json",
                "state,headRefOid,baseRefOid,isDraft,reviewDecision,mergeable",
            )
        )
        if live["headRefOid"] != phase["head"]:
            raise RuntimeError("Version PR source changed before merging")
        if live["state"] != "OPEN" or not version_pr_ready(live):
            self.pause()
            return
        if live["baseRefOid"] != base:
            self.require_main(base)
            raise RuntimeError("Version PR base changed before merging")
        # The single commit is a fast-forward; the explicit lease atomically pins main.
        try:
            command(
                "git",
                "push",
                f"--force-with-lease=refs/heads/main:{base}",
                "origin",
                f"{phase['head']}:refs/heads/main",
            )
        except subprocess.CalledProcessError:
            self.require_main(base)
            raise
        # Another merge can land before readback. The release commit must still
        # be on main, and the next poll must confirm this exact PR merged.
        command("git", "fetch", "--no-tags", "origin", "main")
        command("git", "merge-base", "--is-ancestor", phase["head"], "FETCH_HEAD")

    def pr(self, stage):
        phase = self.state["stages"][stage]
        if "sha" in phase:
            command("git", "fetch", "--no-tags", "origin", phase["sha"])
            command("git", "checkout", "--detach", phase["sha"])
            self.gate()
            self.update_metadata(stage)
            if command("git", "diff", "--name-only"):
                raise RuntimeError("Recorded release source has unexpected metadata")
            return phase["sha"]
        self.checkout_main()
        self.gate()
        if "pr" in phase:
            return self.wait_for_pr(stage)
        base = self.version_base(stage)
        main_head = command("git", "rev-parse", "HEAD")
        if main_head not in (base, phase.get("head")):
            raise MainAdvanced("Version source differs from the validated main chain")
        self.require_main(main_head)
        package = self.package
        version = self.state["versions"][package]
        branch = self.pr_branch(stage, version)
        # Ignore closed PRs from earlier attempts so this run can create a fresh one.
        prs = json.loads(
            command(
                "gh",
                "pr",
                "list",
                "--repo",
                REPO,
                "--head",
                branch,
                "--state",
                "open",
                "--json",
                "number",
            )
        )
        if not prs:
            current = read_version(package)
            if current not in (self.state["initial_versions"][package], version):
                raise RuntimeError("Main package version changed outside this release")
            title = self.pr_title(stage, version)
            existing = command("git", "ls-remote", "origin", f"refs/heads/{branch}")
            if existing:
                if existing.split()[0] != phase.get("head"):
                    raise RuntimeError("Version branch was created outside this run")
                command("git", "fetch", "--no-tags", "origin", branch)
                command("git", "checkout", "--detach", "FETCH_HEAD")
            else:
                command("git", "switch", "-c", branch)
                self.update_metadata(stage)
                if not command("git", "diff", "--name-only"):
                    raise RuntimeError(
                        "Reserved metadata already on main without this run's PR; inspect manually"
                    )
                hook_env = dict(os.environ, SKIP="clang-format")
                hook_env.pop("GH_TOKEN", None)
                result = subprocess.run(
                    ["pre-commit", "run", "--all-files"], env=hook_env
                )
                if result.returncode:
                    command("pre-commit", "run", "--all-files", env=hook_env)
                changed = set(command("git", "diff", "--name-only").splitlines())
                if not changed <= set(self.pr_files[stage]):
                    raise RuntimeError(
                        "Pre-commit changed files outside the version update"
                    )
                command("git", "add", "--", *self.pr_files[stage])
                command("git", "diff", "--cached", "--check")
                command("git", "diff", "--cached")
                command("git", "commit", "-s", "-m", title)
                # Pre-commit can take minutes. Avoid posting a stale metadata PR.
                self.require_main(base)
                phase["head"] = command("git", "rev-parse", "HEAD")
                self.save()
                # Only metadata from the confirmed public source repository is outbound.
                command(
                    "git",
                    "push",
                    f"--force-with-lease=refs/heads/{branch}:",
                    "origin",
                    f"HEAD:refs/heads/{branch}",
                )
                if (
                    command(
                        "git", "ls-remote", "origin", f"refs/heads/{branch}"
                    ).split()[0]
                    != phase["head"]
                ):
                    raise RuntimeError("Version branch remote readback mismatch")
            body = self.path.parent / "pr-body.txt"
            body.write_text(self.pr_body)
            command(
                "gh",
                "pr",
                "create",
                "--repo",
                REPO,
                "--head",
                branch,
                "--base",
                "main",
                "--title",
                title,
                "--body-file",
                str(body),
            )
            prs = json.loads(
                command(
                    "gh",
                    "pr",
                    "list",
                    "--repo",
                    REPO,
                    "--head",
                    branch,
                    "--state",
                    "open",
                    "--json",
                    "number",
                )
            )
            live = json.loads(
                command(
                    "gh",
                    "pr",
                    "view",
                    str(prs[0]["number"]),
                    "--repo",
                    REPO,
                    "--json",
                    "body,title",
                )
            )
            if (
                live["body"].strip() != body.read_text().strip()
                or live["title"] != title
            ):
                raise RuntimeError("Version PR readback mismatch")
        if len(prs) != 1:
            raise RuntimeError("Expected exactly one version PR")
        phase["pr"] = prs[0]["number"]
        self.save()
        return self.wait_for_pr(stage)

    def wait_for_pr(self, stage):
        phase = self.state["stages"][stage]
        while True:
            pr = json.loads(
                command(
                    "gh",
                    "pr",
                    "view",
                    str(phase["pr"]),
                    "--repo",
                    REPO,
                    "--json",
                    "state,headRefOid,baseRefOid,mergeCommit,isDraft,reviewDecision,mergeable",
                )
            )
            if pr["state"] == "MERGED":
                if (
                    pr["headRefOid"] != phase.get("head")
                    or pr["mergeCommit"]["oid"] != phase["head"]
                ):
                    raise RuntimeError(
                        "Merged version PR differs from its recorded commit"
                    )
                phase["sha"] = pr["mergeCommit"]["oid"]
                self.save()
                command("git", "fetch", "--no-tags", "origin", phase["sha"])
                command("git", "checkout", "--detach", phase["sha"])
                self.gate()
                # Check the merged metadata against the reserved version.
                self.update_metadata(stage)
                if command("git", "diff", "--name-only"):
                    raise RuntimeError("Merged release PR has unexpected metadata")
                return phase["sha"]
            if pr["state"] != "OPEN":
                raise RuntimeError("Version PR was closed without merging")
            if pr["headRefOid"] != phase.get("head"):
                raise RuntimeError("Version PR head changed outside this run")
            if version_pr_ready(pr):
                self.fast_forward_version(stage, pr)
            else:
                self.pause()

    def immutable_ref(self, stage, sha):
        ref = self.branch(stage, self.state["versions"][self.package])
        command("git", "fetch", "--no-tags", "origin", "main")
        command("git", "merge-base", "--is-ancestor", sha, "origin/main")
        existing = command("git", "ls-remote", "origin", f"refs/heads/{ref}")
        if existing:
            if existing.split()[0] != sha:
                raise RuntimeError("Existing release branch points to another commit")
        else:
            command(
                "git",
                "push",
                f"--force-with-lease=refs/heads/{ref}:",
                "origin",
                f"{sha}:refs/heads/{ref}",
            )
        if command("git", "ls-remote", "origin", f"refs/heads/{ref}").split()[0] != sha:
            raise RuntimeError("Release branch readback mismatch")
        self.state.setdefault("release_refs", {})[stage] = {"ref": ref, "sha": sha}
        self.save()
        return ref

    def find_run(self, workflow, sha, ref):
        event = "workflow_dispatch"
        query = urllib.parse.urlencode(
            {"head_sha": sha, "branch": ref, "event": event, "per_page": 100}
        )
        runs = api(f"actions/workflows/{workflow}/runs?{query}")["workflow_runs"]
        matching = [
            r
            for r in runs
            if r["head_sha"] == sha
            and r["head_branch"] == ref
            and r["event"] == event
            and r["actor"]["login"] == "lightseek-bot"
        ]
        if len(matching) > 1:
            raise RuntimeError(
                "Ambiguous publication runs; choose the correct run manually"
            )
        return matching[0]["id"] if matching else None

    def child(self, workflow, sha, ref, inputs):
        event = "workflow_dispatch"
        record = self.state["runs"].setdefault(
            workflow, {"sha": sha, "ref": ref, "event": event}
        )
        if (record["sha"], record["ref"], record["event"]) != (sha, ref, event):
            raise RuntimeError(
                "Recorded workflow source differs from the reserved source"
            )
        if "id" not in record:
            if not record.get("dispatch_started"):
                record["dispatch_started"] = True
                self.save()  # An ambiguous response must not lead to a second dispatch.
                response = api(
                    f"actions/workflows/{workflow}/dispatches",
                    data={"ref": ref, "inputs": inputs},
                )
                if response:
                    record["id"] = response["workflow_run_id"]
                    self.save()
            while "id" not in record:
                run_id = self.find_run(workflow, sha, ref)
                if run_id:
                    record["id"] = run_id
                    self.save()
                else:
                    self.pause()
        while True:
            run = api(f"actions/runs/{record['id']}")
            if (
                run["head_sha"] != sha
                or run["head_branch"] != ref
                or run["event"] != event
                or run["path"].split("@")[0] != f".github/workflows/{workflow}"
            ):
                raise RuntimeError("Child workflow source mismatch")
            print(f"Waiting for {workflow}: {run['html_url']}", flush=True)
            if run["status"] == "completed":
                if run["conclusion"] != "success":
                    raise RuntimeError(
                        f"Child workflow failed; repair and rerun {run['html_url']} before resuming"
                    )
                record["complete"] = True
                self.save()
                return record["id"]
            self.pause()

    def published(self, package, workflow, sha):
        version = self.state["versions"][self.package]
        while pypi(package, version) is None:
            self.pause()
        if source_sha(package, version, workflow) != sha:
            raise RuntimeError(f"{package} {version} was published from another source")

    @staticmethod
    def release_exists(repo, tag):
        try:
            request(
                f"https://api.github.com/repos/{repo}/releases/tags/{tag}", github=True
            )
            return True
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return False
            raise

    def branch(self, stage, version):
        return f"bot/{self.package.removeprefix('tokenspeed-')}-release-{version}"

    def available(self, version):
        raise NotImplementedError

    def files(self):
        raise NotImplementedError

    def publish(self):
        raise NotImplementedError

    def pr_branch(self, stage, version):
        return f"bot/{stage}-{version}"

    def pr_title(self, stage, version):
        if stage in self.stages[2:]:
            return f"build: require {self.package} {version}"
        return f"build: release {self.package} {version}"

    def version_base(self, stage):
        return self.state["stages"][stage]["base"]

    def update_metadata(self, stage):
        version = self.state["versions"][self.package]
        replace(
            PROJECTS[self.package],
            r'^version = "[^"]+"$',
            f'version = "{version}"',
        )

    def published_version(self):
        return latest_version(self.package)

    def reserve(self, requested):
        if self.state["versions"]:
            return
        self.checkout_main()
        current = read_version(self.package)
        version = next_version(current, self.published_version(), requested)
        self.available(version)
        if command(
            "git",
            "ls-remote",
            "origin",
            f"refs/heads/{self.branch(self.stage, version)}",
        ):
            raise RuntimeError(
                f"{self.package} release branch already exists; inspect manually"
            )
        self.phase["base"] = command("git", "rev-parse", "HEAD")
        self.state["initial_versions"] = {self.package: current}
        self.state["versions"] = {self.package: version}
        if self.stages[2:]:
            self.state["initial_dependency"] = str(
                requirements(self.pr_files[self.stages[2]][0])[self.package].specifier
            )
        self.save()

    def wait_index(self, files):
        while True:
            index = request(
                f"https://pypi.org/simple/{self.package}/",
                github=False,
                accept="application/vnd.pypi.simple.v1+json",
            )
            indexed = {f["filename"]: f for f in index["files"]}
            for name, digest in files.items():
                if name in indexed and (
                    indexed[name]["yanked"]
                    or indexed[name]["hashes"].get("sha256") != digest
                ):
                    raise RuntimeError(
                        f"{self.package} index files differ from the verified publication"
                    )
            if files.keys() <= indexed.keys():
                return
            self.pause()

    def gate(self):
        current = read_version(self.package)
        version = self.state["versions"][self.package]
        if self.stage in self.stages[2:]:
            if (
                not self.state["stages"].get(self.stages[1], {}).get("complete")
                or current != version
            ):
                raise RuntimeError(
                    f"{self.package} dependency requires a completed publication of the current version"
                )
            check_tree(
                self.state["stages"][self.stages[0]]["sha"],
                str(Path(PROJECTS[self.package]).parent),
            )
            if self.files() != self.state["publication_files"]:
                raise RuntimeError(
                    f"{self.package} publication changed before the dependency merge"
                )
            self.wait_index(self.state["publication_files"])
        elif current not in (
            self.state["initial_versions"][self.package],
            version,
        ):
            raise RuntimeError(f"{self.package} version changed outside this release")

    def run(self, requested):
        self.phase.pop("complete", None)
        self.guard()
        index = self.stages.index(self.stage)
        if index and not self.state["stages"].get(self.stages[index - 1], {}).get(
            "complete"
        ):
            raise RuntimeError(
                f"Previous {self.package.removeprefix('tokenspeed-')} stage did not complete"
            )
        if self.stage == self.stages[0]:
            self.reserve(requested)
            self.pr(self.stage)
        elif self.stage == self.stages[1]:
            self.publish()
        else:
            self.checkout_main()
            self.gate()
            self.phase.setdefault("base", command("git", "rev-parse", "HEAD"))
            self.save()
            self.pr(self.stage)
        self.phase["complete"] = True
        self.phase.pop("error", None)
        self.save()


class SchedulerRelease(ComponentRelease):
    package = "tokenspeed-scheduler"
    stages = SCHEDULER_STAGES
    pr_files = {"scheduler-version": [PROJECTS["tokenspeed-scheduler"]]}
    # TokenSpeed uses the scheduler tokenspeed-engine builds in, so the
    # standalone wheel has no downstream requirement to update.
    pr_body = "Set the scheduler version to publish.\n"

    def available(self, version):
        tag = f"tokenspeed-scheduler-v{version}"
        if pypi("tokenspeed-scheduler", version) is not None or self.release_exists(
            WHL, tag
        ):
            raise RuntimeError(
                "Reserved scheduler version already published; inspect manually"
            )
        try:
            request(
                f"https://api.github.com/repos/{WHL}/git/ref/tags/{tag}", github=True
            )
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
        else:
            raise RuntimeError(
                "Reserved scheduler tag already exists; inspect manually"
            )

    def files(self):
        version = self.state["versions"]["tokenspeed-scheduler"]
        release = pypi("tokenspeed-scheduler", version)
        if (
            not release
            or not release["urls"]
            or any(f["yanked"] for f in release["urls"])
        ):
            raise RuntimeError("Scheduler publication is missing or yanked")
        files = {f["filename"]: f["digests"]["sha256"] for f in release["urls"]}
        if (
            len(files) != 5
            or sum(name.endswith(".whl") for name in files) != 4
            or sum(name.endswith(".tar.gz") for name in files) != 1
        ):
            raise RuntimeError(
                "Scheduler publication requires four wheels and one source distribution"
            )
        return files

    def publish(self):
        workflow = "release-tokenspeed-scheduler.yml"
        version = self.state["versions"]["tokenspeed-scheduler"]
        sha = self.state["stages"]["scheduler-version"]["sha"]
        ref = self.immutable_ref("scheduler-version", sha)
        if not self.state["runs"].get(workflow, {}).get("dispatch_started"):
            self.available(version)
        self.child(
            workflow,
            sha,
            ref,
            {"tag_name": f"tokenspeed-scheduler-v{version}", "prerelease": False},
        )
        self.published("tokenspeed-scheduler", workflow, sha)
        files = self.files()
        release = request(
            f"https://api.github.com/repos/{WHL}/releases/tags/tokenspeed-scheduler-v{version}",
            github=True,
        )
        if (
            release["draft"]
            or release["prerelease"]
            or {a["name"]: a["digest"] for a in release["assets"]}
            != {name: f"sha256:{digest}" for name, digest in files.items()}
        ):
            raise RuntimeError(
                "Scheduler wheelhouse files differ from the verified PyPI publication"
            )
        self.wait_index(files)
        self.state["publication_files"] = files
        self.save()


class FutureTensorRelease(ComponentRelease):
    package = "futuretensor"
    distributions = FUTURETENSOR_DISTRIBUTIONS
    refresh_paths = (
        "tokenspeed-futuretensor",
        ".github/scripts/component-release.py",
        ".github/scripts/futuretensor-release.py",
        ".github/workflows/component-release-stage.yml",
        ".github/workflows/release-futuretensor.yml",
        ".github/workflows/release-tokenspeed-futuretensor.yml",
        ".pre-commit-config.yaml",
    )
    stages = FUTURETENSOR_STAGES
    pr_files = {
        "futuretensor-version": [PROJECTS["futuretensor"]],
        "futuretensor-dependency": [PROJECTS["tokenspeed"]],
    }
    pr_body = (
        "Publish both FutureTensor distributions before raising TokenSpeed's "
        "minimum requirement.\n"
    )

    def update_metadata(self, stage):
        if stage == "futuretensor-version":
            return super().update_metadata(stage)
        version = self.state["versions"][self.package]
        path = self.pr_files[stage][0]
        specifier = requirements(path)[self.package].specifier
        if str(specifier) not in (self.state["initial_dependency"], f">={version}"):
            raise RuntimeError("FutureTensor dependency changed outside this release")
        if version not in specifier:
            raise RuntimeError(
                "FutureTensor release does not satisfy the current requirement"
            )
        replace(path, r'"futuretensor>=\d+\.\d+\.\d+"', f'"futuretensor>={version}"')

    def pr_branch(self, stage, version):
        attempt = len(self.phase.get("attempts", [])) + 1
        return f"bot/{stage}-{version}-{self.state['run_id']}-{attempt}"

    def pr(self, stage):
        while True:
            try:
                return super().pr(stage)
            except MainAdvanced:
                if len(self.phase.get("attempts", [])) >= 2:
                    raise
                self.refresh_base()

    def refresh_base(self):
        base = self.phase["base"]
        self.checkout_main()
        tip = command("git", "rev-parse", "HEAD")
        command("git", "merge-base", "--is-ancestor", base, tip)
        if command("git", "diff", "--name-only", base, tip, "--", *self.refresh_paths):
            raise RuntimeError("FutureTensor source or release inputs changed on main")
        dependency = requirements(PROJECTS["tokenspeed"])[self.package]
        if str(dependency.specifier) != self.state["initial_dependency"]:
            raise RuntimeError("FutureTensor dependency changed outside this release")
        # Never rewrite an existing PR. Keep the reservation and rerun checks
        # for the new base on a fresh branch belonging to this workflow run.
        previous = {
            key: self.phase.pop(key)
            for key in ("base", "head", "pr")
            if key in self.phase
        }
        self.phase.setdefault("attempts", []).append(previous)
        self.phase["base"] = tip
        self.save()

    def published_version(self):
        return str(max(Version(latest_version(name)) for name in self.distributions))

    def available(self, version):
        tag = f"futuretensor-v{version}"
        for name in self.distributions:
            if pypi(name, version) is not None:
                raise RuntimeError(
                    f"Reserved FutureTensor version already published for {name}; inspect manually"
                )
        if self.release_exists(WHL, tag):
            raise RuntimeError(
                "Reserved FutureTensor wheelhouse release already exists; inspect manually"
            )
        try:
            request(
                f"https://api.github.com/repos/{WHL}/git/ref/tags/{tag}", github=True
            )
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
        else:
            raise RuntimeError(
                "Reserved FutureTensor tag already exists; inspect manually"
            )

    def _distribution_files(self, name, version):
        release = pypi(name, version)
        if (
            not release
            or not release["urls"]
            or any(f["yanked"] for f in release["urls"])
        ):
            raise RuntimeError(f"{name} publication is missing or yanked")
        files = {f["filename"]: f["digests"]["sha256"] for f in release["urls"]}
        if (
            len(files) != 5
            or sum(filename.endswith(".whl") for filename in files) != 4
            or sum(filename.endswith(".tar.gz") for filename in files) != 1
        ):
            raise RuntimeError(
                f"{name} publication requires four wheels and one source distribution"
            )
        return files

    def files(self):
        version = self.state["versions"][self.package]
        files: dict[str, str] = {}
        for name in self.distributions:
            distribution_files = self._distribution_files(name, version)
            if files.keys() & distribution_files.keys():
                raise RuntimeError(
                    "FutureTensor distributions contain colliding file names"
                )
            files.update(distribution_files)
        return files

    def wait_index(self, files):
        for name in self.distributions:
            prefix = f"{name.replace('-', '_')}-"
            package_files = {
                filename: digest
                for filename, digest in files.items()
                if filename.startswith(prefix)
            }
            if not package_files:
                raise RuntimeError(
                    f"FutureTensor publication for {name} has no artifacts"
                )
            while True:
                index = request(
                    f"https://pypi.org/simple/{name}/",
                    github=False,
                    accept="application/vnd.pypi.simple.v1+json",
                )
                indexed = {f["filename"]: f for f in index["files"]}
                for filename, digest in package_files.items():
                    if filename in indexed and (
                        indexed[filename]["yanked"]
                        or indexed[filename]["hashes"].get("sha256") != digest
                    ):
                        raise RuntimeError(
                            f"{name} index files differ from the verified publication"
                        )
                if package_files.keys() <= indexed.keys():
                    break
                self.pause()

    def publish(self):
        workflow = "release-tokenspeed-futuretensor.yml"
        version = self.state["versions"][self.package]
        sha = self.state["stages"]["futuretensor-version"]["sha"]
        ref = self.immutable_ref("futuretensor-version", sha)
        if not self.state["runs"].get(workflow, {}).get("dispatch_started"):
            self.available(version)
        self.child(
            workflow,
            sha,
            ref,
            {"tag_name": f"futuretensor-v{version}", "prerelease": False},
        )
        for name in self.distributions:
            self.published(name, workflow, sha)
        files = self.files()
        release = request(
            f"https://api.github.com/repos/{WHL}/releases/tags/futuretensor-v{version}",
            github=True,
        )
        if (
            release["draft"]
            or release["prerelease"]
            or {a["name"]: a["digest"] for a in release["assets"]}
            != {name: f"sha256:{digest}" for name, digest in files.items()}
        ):
            raise RuntimeError(
                "FutureTensor wheelhouse files differ from the verified PyPI publication"
            )
        self.wait_index(files)
        self.state["publication_files"] = files
        self.save()


class MLARelease(ComponentRelease):
    package = "tokenspeed-mla"
    stages = MLA_STAGES
    pr_files = {
        "mla-version": [PROJECTS["tokenspeed-mla"]],
        "mla-dependency": ["tokenspeed-kernel/python/requirements/cuda-thirdparty.txt"],
    }
    pr_body = (
        "Publish the MLA version before updating the kernel's exact requirement.\n"
    )

    def update_metadata(self, stage):
        if stage == "mla-version":
            return super().update_metadata(stage)
        version = self.state["versions"][self.package]
        path = self.pr_files[stage][0]
        specifier = str(requirements(path)[self.package].specifier)
        if specifier not in (self.state["initial_dependency"], f"=={version}"):
            raise RuntimeError("MLA dependency changed outside this release")
        replace(path, r"^tokenspeed-mla==[^\n]+$", f"tokenspeed-mla=={version}")

    def available(self, version):
        if pypi(self.package, version) is not None:
            raise RuntimeError(
                "Reserved MLA version already published; inspect manually"
            )

    def files(self):
        version = self.state["versions"][self.package]
        release = pypi(self.package, version)
        if not release or any(f["yanked"] for f in release["urls"]):
            raise RuntimeError("MLA publication is missing or yanked")
        files = {f["filename"]: f["digests"]["sha256"] for f in release["urls"]}
        if set(files) != {f"tokenspeed_mla-{version}-py3-none-any.whl"}:
            raise RuntimeError("MLA publication requires exactly one universal wheel")
        return files

    def publish(self):
        workflow = "release-tokenspeed-mla.yml"
        version = self.state["versions"][self.package]
        sha = self.state["stages"]["mla-version"]["sha"]
        ref = self.immutable_ref("mla-version", sha)
        if not self.state["runs"].get(workflow, {}).get("dispatch_started"):
            self.available(version)
        run_id = self.child(workflow, sha, ref, {})
        self.published(self.package, workflow, sha)
        files = self.files()
        if "publication_files" in self.state:
            if files != self.state["publication_files"]:
                raise RuntimeError(
                    "MLA publication changed after artifact verification"
                )
        else:
            dist = self.path.parent / "tokenspeed-mla-dist"
            command(
                "gh",
                "run",
                "download",
                str(run_id),
                "--repo",
                REPO,
                "--name",
                "tokenspeed-mla-dist",
                "--dir",
                str(dist),
            )
            if {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in dist.iterdir()
            } != files:
                raise RuntimeError("MLA artifact differs from published PyPI files")
            self.state["publication_files"] = files
            self.save()
        self.wait_index(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=(*SCHEDULER_STAGES, *MLA_STAGES, *FUTURETENSOR_STAGES),
        required=True,
    )
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--version", default="")
    args = parser.parse_args()
    controller: type[ComponentRelease]
    if args.stage in SCHEDULER_STAGES:
        controller = SchedulerRelease
    elif args.stage in MLA_STAGES:
        controller = MLARelease
    else:
        controller = FutureTensorRelease
    release = controller(args.state, args.stage)
    try:
        release.run(args.version)
    except Exception as error:
        release.phase["error"] = str(error)
        release.save()
        raise
    finally:
        summary = os.environ.get("GITHUB_STEP_SUMMARY")
        if summary:
            with Path(summary).open("a") as output:
                print(
                    f"{args.stage}: {'success' if release.phase.get('complete') else 'manual intervention required'}",
                    file=output,
                )
                print(
                    f"\n```json\n{json.dumps(release.state, indent=2)}\n```",
                    file=output,
                )


if __name__ == "__main__":
    main()
