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

import base64
import hashlib
import importlib.util
import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

ROOT = Path(__file__).parents[2]


@pytest.fixture
def release_module():
    spec = importlib.util.spec_from_file_location(
        "component_release", ROOT / ".github/scripts/component-release.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def controller(release_module, tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    return release_module.SchedulerRelease(tmp_path / "state.json", "scheduler-version")


def test_dispatch_failure_resumes_exact_child_without_dispatching_again(
    controller, release_module, monkeypatch
):
    calls = []
    run = {
        "head_sha": "a" * 40,
        "head_branch": "bot/scheduler-release-0.1.4",
        "event": "workflow_dispatch",
        "path": ".github/workflows/release-tokenspeed-scheduler.yml",
        "status": "completed",
        "conclusion": "failure",
        "html_url": "https://github.com/lightseekorg/tokenspeed/actions/runs/456",
    }

    def api(path, *, data=None):
        calls.append((path, data))
        return {"workflow_run_id": 456} if data is not None else run

    monkeypatch.setattr(release_module, "api", api)
    workflow = "release-tokenspeed-scheduler.yml"
    with pytest.raises(RuntimeError, match="Child workflow failed"):
        controller.child(workflow, "a" * 40, "bot/scheduler-release-0.1.4", {})
    assert json.loads(controller.path.read_text())["runs"][workflow]["id"] == 456
    monkeypatch.setenv("GITHUB_RUN_ID", "124")
    with pytest.raises(RuntimeError, match="different component release run"):
        release_module.SchedulerRelease(controller.path, controller.stage)
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    resumed = release_module.SchedulerRelease(controller.path, controller.stage)
    run["conclusion"] = "success"
    assert resumed.child(workflow, "a" * 40, "bot/scheduler-release-0.1.4", {}) == 456
    assert sum(data is not None for _, data in calls) == 1


def test_child_success_for_wrong_commit_cannot_advance(
    controller, release_module, monkeypatch
):
    workflow = "release-tokenspeed-scheduler.yml"
    controller.state["runs"][workflow] = {
        "id": 456,
        "sha": "a" * 40,
        "ref": "bot/scheduler-release-0.1.4",
        "event": "workflow_dispatch",
    }
    monkeypatch.setattr(release_module, "api", lambda *a, **kw: {"head_sha": "b" * 40})
    with pytest.raises(RuntimeError, match="source mismatch"):
        controller.child(workflow, "a" * 40, "bot/scheduler-release-0.1.4", {})
    assert not controller.phase.get("complete")


def test_ambiguous_dispatch_response_recovers_by_source_without_reposting(
    controller, release_module, monkeypatch
):
    workflow = "release-tokenspeed-scheduler.yml"
    controller.state["runs"][workflow] = {
        "sha": "a" * 40,
        "ref": "bot/scheduler-release-0.1.4",
        "event": "workflow_dispatch",
        "dispatch_started": True,
    }
    monkeypatch.setattr(controller, "find_run", lambda *a: 456)

    def api(path, *, data=None):
        assert data is None
        return {
            "head_sha": "a" * 40,
            "head_branch": "bot/scheduler-release-0.1.4",
            "event": "workflow_dispatch",
            "path": f".github/workflows/{workflow}",
            "status": "completed",
            "conclusion": "success",
            "html_url": "https://github.com/lightseekorg/tokenspeed/actions/runs/456",
        }

    monkeypatch.setattr(release_module, "api", api)
    assert (
        controller.child(workflow, "a" * 40, "bot/scheduler-release-0.1.4", {}) == 456
    )


def test_dispatch_run_lookup_requires_exact_source_and_actor(
    controller, release_module, monkeypatch
):
    sha = "a" * 40

    def api(path, *, data=None):
        assert "head_sha=" + sha in path and "event=workflow_dispatch" in path
        common = {
            "head_branch": "main",
            "event": "workflow_dispatch",
            "actor": {"login": "lightseek-bot"},
        }
        return {
            "workflow_runs": [
                dict(common, id=1, head_sha="b" * 40),
                dict(common, id=2, head_sha=sha),
            ]
        }

    monkeypatch.setattr(release_module, "api", api)
    assert controller.find_run("release-tokenspeed-scheduler.yml", sha, "main") == 2


def test_version_pr_does_not_wait_for_repeated_ci(release_module):
    pr = {
        "isDraft": False,
        "reviewDecision": "REVIEW_REQUIRED",
        "mergeable": "MERGEABLE",
    }
    assert release_module.version_pr_ready(pr)
    pr["statusCheckRollup"] = [
        {"name": "lint", "conclusion": "SUCCESS"},
        {"name": "build", "status": "IN_PROGRESS"},
    ]
    assert release_module.version_pr_ready(pr)
    pr["statusCheckRollup"][1]["conclusion"] = "FAILURE"
    assert release_module.version_pr_ready(pr)
    pr["mergeable"] = "UNKNOWN"
    assert not release_module.version_pr_ready(pr)


def test_pypi_source_rejects_mixed_artifact_commits(release_module, monkeypatch):
    key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.now(timezone.utc)
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "fixture")])
    files = [
        {
            "filename": f"scheduler-{i}.whl",
            "digests": {"sha256": "c" * 64},
            "yanked": False,
        }
        for i in range(2)
    ]
    monkeypatch.setattr(release_module, "pypi", lambda *a: {"urls": files})

    def request(url, *, github, data=None):
        i = int(url.split("scheduler-")[1][0])
        builder = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(key.public_key())
            .serial_number(1)
            .not_valid_before(now)
            .not_valid_after(now + timedelta(days=1))
        )
        for oid, value in (
            (1, "https://token.actions.githubusercontent.com"),
            (3, "ab"[i] * 40),
            (5, release_module.REPO),
        ):
            builder = builder.add_extension(
                x509.UnrecognizedExtension(
                    x509.ObjectIdentifier(f"1.3.6.1.4.1.57264.1.{oid}"), value.encode()
                ),
                critical=False,
            )
        certificate = builder.sign(key, hashes.SHA256()).public_bytes(
            serialization.Encoding.DER
        )
        statement = {
            "subject": [{"name": files[i]["filename"], "digest": files[i]["digests"]}]
        }
        return {
            "attestation_bundles": [
                {
                    "publisher": {
                        "repository": release_module.REPO,
                        "workflow": "release-tokenspeed-scheduler.yml",
                    },
                    "attestations": [
                        {
                            "envelope": {
                                "statement": base64.b64encode(
                                    json.dumps(statement).encode()
                                ).decode()
                            },
                            "verification_material": {
                                "certificate": base64.b64encode(certificate).decode()
                            },
                        }
                    ],
                }
            ]
        }

    monkeypatch.setattr(release_module, "request", request)
    with pytest.raises(RuntimeError, match="different commits"):
        release_module.source_sha(
            "tokenspeed-scheduler", "0.1.25", "release-tokenspeed-scheduler.yml"
        )


def test_component_release_workflows_share_lock_and_resume_state():
    reusable = yaml.safe_load(
        (ROOT / ".github/workflows/component-release-stage.yml").read_text()
    )
    upload = reusable["jobs"]["stage"]["steps"][-1]
    assert upload["if"] == "always()" and upload["with"]["overwrite"] is True
    assert reusable["jobs"]["stage"]["steps"][0]["with"]["persist-credentials"] is False
    for component in ("scheduler", "mla", "futuretensor"):
        pipeline = yaml.safe_load(
            (ROOT / f".github/workflows/release-{component}.yml").read_text()
        )
        assert set(pipeline.get("on") or pipeline.get(True)) == {"workflow_dispatch"}
        assert pipeline["concurrency"] == {
            "group": "component-release",
            "cancel-in-progress": False,
        }
        jobs = {"version": "", "publish": f"{component}-version"}
        if component in ("mla", "futuretensor"):
            jobs["dependency"] = f"{component}-publish"
        assert pipeline["jobs"].keys() == jobs.keys()
        for job, previous in jobs.items():
            stage = pipeline["jobs"][job]
            assert stage["uses"] == "./.github/workflows/component-release-stage.yml"
            assert stage["with"]["stage"] == f"{component}-{job}"
            assert stage["with"]["previous"] == previous
        assert pipeline["jobs"]["publish"]["needs"] == "version"
        if "dependency" in jobs:
            assert pipeline["jobs"]["dependency"]["needs"] == "publish"


def test_source_tree_check_catches_unreleased_changes(
    release_module, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    git = lambda *args: release_module.command("git", *args)
    git("init", "-q", "-b", "main")
    git("config", "user.name", "lightseek-bot")
    git("config", "user.email", release_module.IDENTITY)
    (tmp_path / "tokenspeed-mla").mkdir()
    source = tmp_path / "tokenspeed-mla/source.py"
    source.write_text("released = True\n")
    git("add", ".")
    git("commit", "-q", "-s", "-m", "fixture release")
    sha = git("rev-parse", "HEAD")
    git("remote", "add", "origin", str(tmp_path))
    (tmp_path / "unrelated.txt").write_text("unrelated change\n")
    git("add", ".")
    git("commit", "-q", "-s", "-m", "fixture unrelated change")
    release_module.check_tree(sha, "tokenspeed-mla")
    source.write_text("released = False\n")
    git("add", ".")
    git("commit", "-q", "-s", "-m", "fixture unreleased change")
    with pytest.raises(RuntimeError, match="Unreleased changes"):
        release_module.check_tree(sha, "tokenspeed-mla")


def test_rocm_release_checks_updated_amd_requirement(tmp_path, monkeypatch):
    import zipfile

    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/release-tokenspeed-kernel-rocm.yml").read_text()
    )
    build = workflow["jobs"]["build-wheel"]["steps"]
    script = next(
        step["run"]
        for step in build
        if "AMD_NIGHTLY_VERSION" in step.get("run", "") and "BytesParser" in step["run"]
    )
    code = script.split("import os\nimport sys\nimport zipfile", 1)[1].split("\nPY", 1)[
        0
    ]
    code = "import os\nimport sys\nimport zipfile" + code
    (tmp_path / "requirements").mkdir()
    (tmp_path / "requirements/rocm-thirdparty.txt").write_text(
        "tokenspeed-kernel-amd>=0.1.4\n"
    )
    wheel = tmp_path / "kernel.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(
            "kernel.dist-info/METADATA",
            "Name: tokenspeed-kernel\nVersion: 0.1.4\nRequires-Dist: tokenspeed-kernel-amd>=0.1.4\n\n",
        )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AMD_NIGHTLY_VERSION", "")
    monkeypatch.setattr("sys.argv", ["check", str(wheel)])
    exec(compile(code, "rocm-release-metadata", "exec"), {})


def test_version_pr_refuses_requested_changes_and_conflicts(release_module):
    pr = {
        "isDraft": False,
        "reviewDecision": "CHANGES_REQUESTED",
        "mergeable": "MERGEABLE",
    }
    with pytest.raises(RuntimeError, match="manual review"):
        release_module.version_pr_ready(pr)
    pr["reviewDecision"] = ""
    pr["mergeable"] = "CONFLICTING"
    with pytest.raises(RuntimeError, match="merge conflicts"):
        release_module.version_pr_ready(pr)


def test_merge_policy_requires_explicit_existing_bot_exemption(
    release_module, monkeypatch
):
    monkeypatch.setattr(release_module, "command", lambda *a: "123")
    actors = [{"actor_type": "User", "actor_id": 123, "bypass_mode": "always"}]

    def api(path, *, data=None):
        assert data is None
        if path == "rules/branches/main":
            return [
                {
                    "type": "required_status_checks",
                    "parameters": {"required_status_checks": [{"context": "finish"}]},
                    "ruleset_source": release_module.REPO,
                    "ruleset_source_type": "Repository",
                    "ruleset_id": 2,
                },
                {
                    "type": "pull_request",
                    "ruleset_source": release_module.REPO,
                    "ruleset_source_type": "Repository",
                    "ruleset_id": 1,
                },
            ]
        return {"bypass_actors": actors if path == "rulesets/1" else ci_actors}

    ci_actors = list(actors)
    monkeypatch.setattr(release_module, "api", api)
    assert release_module.merge_policy()
    ci_actors = []
    assert not release_module.merge_policy()
    ci_actors = list(actors)
    actors[0]["bypass_mode"] = "pull_request"
    assert not release_module.merge_policy()


@pytest.fixture
def version_repository(release_module, tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    for name in {
        *release_module.PROJECTS.values(),
        "tokenspeed-kernel/python/setup.py",
        "tokenspeed-kernel/python/requirements/cuda-thirdparty.txt",
    }:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, path)
    monkeypatch.chdir(source)
    command = release_module.command
    command("git", "init", "-b", "main")
    command("git", "config", "user.name", "lightseek-bot")
    command("git", "config", "user.email", release_module.IDENTITY)
    command("git", "add", ".")
    command("git", "commit", "-s", "-m", "initial metadata")
    return source


def test_version_diff_rejects_non_version_changes_in_metadata_file(
    controller, release_module, version_repository
):
    command = release_module.command
    base = command("git", "rev-parse", "HEAD")
    current = release_module.read_version(controller.package)
    controller.state.update(
        versions={
            controller.package: release_module.next_version(current, current, "")
        },
        initial_versions={controller.package: current},
    )
    controller.update_metadata(controller.stage)
    command("git", "add", ".")
    command("git", "commit", "-s", "-m", "version metadata")
    head = command("git", "rev-parse", "HEAD")
    controller.verify_version_diff(controller.stage, base, head)
    command("git", "checkout", "--detach", head)
    metadata = Path(controller.pr_files[controller.stage][0])
    metadata.write_text(metadata.read_text() + "\n# extra non-version change\n")
    command("git", "add", ".")
    command("git", "commit", "-s", "--amend", "--no-edit")
    with pytest.raises(RuntimeError, match="outside the expected metadata"):
        controller.verify_version_diff(
            controller.stage, base, command("git", "rev-parse", "HEAD")
        )


def test_version_fast_forward_refuses_main_race(
    controller, release_module, version_repository, tmp_path, monkeypatch
):
    command = release_module.command
    base = command("git", "rev-parse", "HEAD")
    current = release_module.read_version(controller.package)
    controller.state.update(
        versions={
            controller.package: release_module.next_version(current, current, "")
        },
        initial_versions={controller.package: current},
    )
    bare = tmp_path / "origin.git"
    command("git", "clone", "--bare", str(version_repository), str(bare))
    command("git", "remote", "add", "origin", str(bare))
    controller.update_metadata(controller.stage)
    command("git", "add", ".")
    command("git", "commit", "-s", "-m", "version metadata")
    head = command("git", "rev-parse", "HEAD")
    command("git", "push", "origin", f"{head}:refs/heads/bot/version")
    command("git", "checkout", "--detach", base)
    Path("README.md").write_text("Concurrent source change\n")
    command("git", "add", ".")
    command("git", "commit", "-s", "-m", "source update")
    other = command("git", "rev-parse", "HEAD")
    controller.phase.update(base=base, head=head, pr=1)
    pr = {
        "state": "OPEN",
        "headRefOid": head,
        "baseRefOid": base,
        "isDraft": False,
        "reviewDecision": "REVIEW_REQUIRED",
        "mergeable": "MERGEABLE",
    }

    def racing_command(*args, **kwargs):
        if args[:3] == ("gh", "pr", "view"):
            return json.dumps(pr)
        if args[:2] == ("git", "push"):
            assert f"--force-with-lease=refs/heads/main:{base}" in args
            command("git", "push", "origin", f"{other}:refs/heads/main")
        return command(*args, **kwargs)

    monkeypatch.setattr(release_module, "command", racing_command)
    monkeypatch.setattr(release_module, "merge_policy", lambda: True)
    with pytest.raises(release_module.MainAdvanced, match="Main changed"):
        controller.fast_forward_version(controller.stage, pr)
    assert command("git", "ls-remote", "origin", "refs/heads/main").split()[0] == other


def test_futuretensor_version_pr_refreshes_unrelated_main_and_isolates_runs(
    release_module, version_repository, tmp_path, monkeypatch
):
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    command = release_module.command
    base = command("git", "rev-parse", "HEAD")
    bare = tmp_path / "origin.git"
    command("git", "clone", "--bare", str(version_repository), str(bare))
    command("git", "remote", "add", "origin", str(bare))
    package = "futuretensor"
    current = release_module.read_version(package)
    version = release_module.next_version(current, current, "")
    controller = release_module.FutureTensorRelease(
        tmp_path / "state.json", "futuretensor-version"
    )
    controller.state.update(
        versions={package: version},
        initial_versions={package: current},
        initial_dependency=str(
            release_module.requirements("python/pyproject.toml")[package].specifier
        ),
    )
    controller.phase["base"] = base
    Path("README.md").write_text("Concurrent documentation change\n")
    command("git", "add", ".")
    command("git", "commit", "-s", "-m", "Unrelated change")
    other = command("git", "rev-parse", "HEAD")
    first = controller.pr_branch(controller.stage, version)
    monkeypatch.setenv("GITHUB_RUN_ID", "122")
    prior = release_module.FutureTensorRelease(
        tmp_path / "prior.json", controller.stage
    )
    branch = prior.pr_branch(controller.stage, version)
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    assert first != branch
    title = controller.pr_title("futuretensor-version", version)
    prs = [
        {
            "number": 5401,
            "state": "OPEN",
            "headRefName": branch,
            "headRefOid": "a" * 40,
            "baseRefOid": "b" * 40,
            "title": title,
            "body": controller.pr_body,
        }
    ]
    head = None

    def fake_command(*args, **kwargs):
        nonlocal head
        if args[:3] == ("gh", "pr", "list"):
            state = args[args.index("--state") + 1]
            ref = args[args.index("--head") + 1]
            rows = [
                {"number": pr["number"]}
                for pr in prs
                if pr["headRefName"] == ref
                and (state == "all" or pr["state"].lower() == state)
            ]
            return json.dumps(rows)
        if args[:3] == ("gh", "pr", "create"):
            head = command("git", "rev-parse", "HEAD")
            body = Path(args[args.index("--body-file") + 1]).read_text()
            prs.append(
                {
                    "number": 5402,
                    "state": "OPEN",
                    "headRefName": args[args.index("--head") + 1],
                    "headRefOid": head,
                    "baseRefOid": other,
                    "title": args[args.index("--title") + 1],
                    "body": body,
                }
            )
            return "https://github.com/lightseekorg/tokenspeed/pull/5402"
        if args[:3] == ("gh", "pr", "view"):
            pr = next(pr for pr in prs if pr["number"] == int(args[3]))
            fields = args[args.index("--json") + 1].split(",")
            values = {
                "state": pr["state"],
                "headRefOid": pr["headRefOid"],
                "baseRefOid": pr["baseRefOid"],
                "mergeCommit": {"oid": pr["headRefOid"]},
                "isDraft": False,
                "reviewDecision": "",
                "mergeable": "MERGEABLE",
                "title": pr["title"],
                "body": pr["body"],
            }
            if (
                command("git", "ls-remote", "origin", "refs/heads/main").split()[0]
                == head
            ):
                values["state"] = "MERGED"
            return json.dumps({name: values[name] for name in fields})
        return command(*args, **kwargs)

    checks = []
    real_run = release_module.subprocess.run

    def fake_run(args, *pos, **kwargs):
        if list(args)[:2] == ["pre-commit", "run"]:
            checks.append(command("git", "rev-parse", "HEAD"))
            if len(checks) == 1:
                command("git", "push", "origin", f"{other}:refs/heads/main")
            return release_module.subprocess.CompletedProcess(args, 0)
        return real_run(args, *pos, **kwargs)

    monkeypatch.setattr(release_module, "command", fake_command)
    monkeypatch.setattr(release_module.subprocess, "run", fake_run)
    monkeypatch.setattr(release_module, "merge_policy", lambda: True)
    assert controller.pr("futuretensor-version") == head
    assert checks == [base, other]
    assert command("git", "rev-parse", f"{head}^") == other
    assert prs[-1]["headRefName"] != first
    assert controller.phase["attempts"] == [{"base": base}]
    assert [pr["number"] for pr in prs] == [5401, 5402]
    assert controller.state["stages"]["futuretensor-version"]["pr"] == 5402
    assert release_module.read_version(package) == version

    # GitHub may still show the PR as open after a subsequent main update.
    command("git", "commit", "--allow-empty", "-s", "-m", "Another change")
    command("git", "push", "origin", "HEAD:refs/heads/main")
    pauses = []
    monkeypatch.setattr(controller, "pause", lambda: pauses.append(True))
    controller.fast_forward_version(controller.stage, prs[-1])
    assert pauses == [True]


def test_futuretensor_rejects_source_changes_when_refreshing_base(
    release_module, version_repository, tmp_path, monkeypatch
):
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    command = release_module.command
    command("git", "remote", "add", "origin", str(version_repository))
    controller = release_module.FutureTensorRelease(
        tmp_path / "state.json", "futuretensor-version"
    )
    base = command("git", "rev-parse", "HEAD")
    controller.phase["base"] = base
    Path("tokenspeed-futuretensor/new.py").write_text("# concurrent change\n")
    command("git", "add", ".")
    command("git", "commit", "-s", "-m", "Changed component source")
    with pytest.raises(RuntimeError, match="source or release inputs changed"):
        controller.refresh_base()
    assert controller.phase == {"base": base}


@pytest.mark.parametrize("component", ["mla", "futuretensor"])
def test_component_metadata_prs_replay_exact_diffs_without_downstream_version_bump(
    release_module, version_repository, tmp_path, monkeypatch, component
):
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    command = release_module.command
    base = command("git", "rev-parse", "HEAD")
    controller_type = {
        "futuretensor": release_module.FutureTensorRelease,
        "mla": release_module.MLARelease,
    }[component]
    package = controller_type.package
    current = release_module.read_version(package)
    version = release_module.next_version(current, current, "")
    runtime = release_module.read_version("tokenspeed")
    kernel = Path("tokenspeed-kernel/python/setup.py").read_text()
    controller = controller_type(tmp_path / "state.json", f"{component}-version")
    dependency_path = controller.pr_files[f"{component}-dependency"][0]
    controller.state.update(
        versions={package: version},
        initial_versions={package: current},
        initial_dependency=str(
            release_module.requirements(dependency_path)[package].specifier
        ),
    )
    controller.phase["base"] = base
    controller.update_metadata(controller.stage)
    assert command("git", "diff", "--name-only").splitlines() == [
        release_module.PROJECTS[package]
    ]
    command("git", "add", ".")
    command("git", "commit", "-s", "-m", "component version")
    head = command("git", "rev-parse", "HEAD")
    controller.verify_version_diff(controller.stage, base, head)
    command("git", "checkout", "--detach", head)
    controller.save()
    dependency = controller_type(controller.path, f"{component}-dependency")
    dependency.phase["base"] = head
    dependency.update_metadata(dependency.stage)
    assert command("git", "diff", "--name-only").splitlines() == [dependency_path]
    operator = ">=" if component == "futuretensor" else "=="
    assert (
        str(release_module.requirements(dependency_path)[package].specifier)
        == f"{operator}{version}"
    )
    assert release_module.read_version("tokenspeed") == runtime
    assert Path("tokenspeed-kernel/python/setup.py").read_text() == kernel
    command("git", "add", ".")
    command("git", "commit", "-s", "-m", "component dependency")
    dependency.verify_version_diff(
        dependency.stage, head, command("git", "rev-parse", "HEAD")
    )
    path = Path(dependency_path)
    # Verification restores the base, whose requirement can lag the package version.
    path.write_text(
        path.read_text().replace(
            f"{package}{dependency.state['initial_dependency']}",
            f"{package}{operator}0.0.0",
        )
    )
    assert (
        str(release_module.requirements(dependency_path)[package].specifier)
        == f"{operator}0.0.0"
    )
    with pytest.raises(RuntimeError, match="dependency changed outside"):
        dependency.update_metadata(dependency.stage)


def test_futuretensor_dependency_rejects_unpublished_source_changes(
    release_module, version_repository, tmp_path, monkeypatch
):
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    command = release_module.command
    command("git", "remote", "add", "origin", str(version_repository))
    controller = release_module.FutureTensorRelease(
        tmp_path / "state.json", "futuretensor-dependency"
    )
    controller.state["versions"] = {
        "futuretensor": release_module.read_version("futuretensor")
    }
    controller.state["stages"]["futuretensor-version"] = {
        "sha": command("git", "rev-parse", "HEAD")
    }
    controller.state["stages"]["futuretensor-publish"] = {"complete": True}
    Path("tokenspeed-futuretensor/new.py").write_text("# unpublished change\n")
    command("git", "add", ".")
    command("git", "commit", "-s", "-m", "unpublished change")
    with pytest.raises(
        RuntimeError, match="Unreleased changes under tokenspeed-futuretensor"
    ):
        controller.gate()


@pytest.mark.parametrize("component", ["scheduler", "mla"])
def test_component_failed_publication_blocks_dependency_and_resumes_same_run(
    release_module, version_repository, tmp_path, monkeypatch, component
):
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    command = release_module.command
    sha = command("git", "rev-parse", "HEAD")
    controller_type = {
        "scheduler": release_module.SchedulerRelease,
        "mla": release_module.MLARelease,
    }[component]
    package = f"tokenspeed-{component}"
    version = release_module.read_version(package)
    controller = controller_type(tmp_path / "state.json", f"{component}-publish")
    controller.state.update(
        versions={package: version},
        initial_versions={package: version},
    )
    controller.state["stages"][f"{component}-version"] = {"complete": True, "sha": sha}
    controller.save()
    files = {
        f"scheduler-{python_abi}-{arch}.whl": "a" * 64
        for python_abi in ("cp311-cp311", "cp312-abi3")
        for arch in ("x86_64", "aarch64")
    }
    files["scheduler.tar.gz"] = "b" * 64
    wheel = b"MLA universal wheel"
    if component == "mla":
        files = {
            f"tokenspeed_mla-{version}-py3-none-any.whl": hashlib.sha256(
                wheel
            ).hexdigest()
        }
    ref = controller.branch(f"{component}-version", version)
    workflow = f"release-{package}.yml"
    run = {
        "head_sha": sha,
        "head_branch": ref,
        "event": "workflow_dispatch",
        "path": f".github/workflows/{workflow}",
        "status": "in_progress",
        "html_url": f"https://github.com/{release_module.REPO}/actions/runs/456",
    }
    dispatched = []
    paused = []
    indexed = False
    artifact_downloads = []
    corrupt_artifact = True

    def artifact_command(*args, **kwargs):
        if args[:3] == ("gh", "run", "download"):
            assert (
                args[3] == "456"
                and args[args.index("--repo") + 1] == release_module.REPO
            )
            dist = Path(args[args.index("--dir") + 1])
            dist.mkdir(parents=True, exist_ok=True)
            (dist / next(iter(files))).write_bytes(
                b"corrupt" if corrupt_artifact else wheel
            )
            artifact_downloads.append(args)
            return ""
        return command(*args, **kwargs)

    def api(path, *, data=None):
        if data is not None:
            dispatched.append(data)
            return {"workflow_run_id": 456}
        return run

    def pause(self):
        nonlocal indexed
        paused.append(self.stage)
        if run["status"] != "completed":
            run.update(status="completed", conclusion="failure")
        else:
            indexed = True

    def request(url, *, github, **kwargs):
        if github:
            return {
                "draft": False,
                "prerelease": False,
                "assets": [
                    {"name": name, "digest": f"sha256:{digest}"}
                    for name, digest in files.items()
                ],
            }
        assert kwargs["accept"] == "application/vnd.pypi.simple.v1+json"
        return {
            "files": (
                [
                    {"filename": name, "hashes": {"sha256": digest}, "yanked": False}
                    for name, digest in files.items()
                ]
                if indexed
                else []
            )
        }

    monkeypatch.setattr(controller_type, "guard", lambda self: None)
    monkeypatch.setattr(
        controller_type,
        "immutable_ref",
        lambda self, stage, source: ref,
    )
    monkeypatch.setattr(controller_type, "available", lambda self, value: None)
    monkeypatch.setattr(controller_type, "pause", pause)
    monkeypatch.setattr(release_module, "command", artifact_command)
    monkeypatch.setattr(release_module, "api", api)
    monkeypatch.setattr(release_module, "request", request)
    monkeypatch.setattr(
        release_module,
        "pypi",
        lambda *args: {
            "urls": [
                {"filename": name, "digests": {"sha256": digest}, "yanked": False}
                for name, digest in files.items()
            ]
        },
    )
    monkeypatch.setattr(release_module, "source_sha", lambda *args: sha)
    with pytest.raises(RuntimeError, match="Child workflow failed"):
        controller.run("")
    assert not controller.phase.get("complete")
    if component == "mla":
        dependency = controller_type(controller.path, f"{component}-dependency")
        with pytest.raises(RuntimeError, match=f"Previous {component} stage"):
            dependency.run("")
    run["conclusion"] = "success"
    resumed = controller_type(controller.path, f"{component}-publish")
    if component == "mla":
        with pytest.raises(RuntimeError, match="artifact differs"):
            resumed.run("")
        assert "publication_files" not in resumed.state
    corrupt_artifact = False
    resumed.run("")
    assert resumed.phase["complete"] and resumed.state["publication_files"] == files
    assert len(dispatched) == 1 and paused == [
        f"{component}-publish",
        f"{component}-publish",
    ]
    assert dispatched[0]["ref"] == ref and resumed.state["runs"][workflow]["id"] == 456
    if component == "mla":
        assert dispatched[0]["inputs"] == {} and len(artifact_downloads) == 2
        resumed.run("")
        assert len(dispatched) == 1 and len(artifact_downloads) == 2
    if component != "mla":
        return
    bare = tmp_path / "origin.git"
    command("git", "clone", "--bare", str(version_repository), str(bare))
    command("git", "remote", "add", "origin", str(bare))
    dependency = controller_type(controller.path, f"{component}-dependency")
    dependency.gate()
    publisher = yaml.safe_load(
        (ROOT / ".github/workflows/release-tokenspeed-mla.yml").read_text()
    )
    source_gate = next(
        step["run"]
        for step in publisher["jobs"]["build"]["steps"]
        if step.get("name") == "Require main or a pinned release"
    )
    gate_env = dict(release_module.os.environ, SOURCE_REF=f"refs/heads/{ref}")
    assert (
        release_module.subprocess.run(
            ["bash", "-e", "-c", source_gate], env=gate_env, capture_output=True
        ).returncode
        == 0
    )
    source_path = Path(release_module.PROJECTS[package])
    source_path.write_text(
        source_path.read_text() + "\n# unpublished component change\n"
    )
    command("git", "add", ".")
    command("git", "commit", "-s", "-m", "component source update")
    with pytest.raises(RuntimeError, match="Unreleased changes"):
        dependency.gate()
    assert (
        release_module.subprocess.run(
            ["bash", "-e", "-c", source_gate], env=gate_env, capture_output=True
        ).returncode
        != 0
    )


@pytest.mark.parametrize("component", ["scheduler", "mla", "futuretensor"])
def test_component_version_rerun_keeps_reservation(
    release_module, version_repository, tmp_path, monkeypatch, component
):
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    command = release_module.command
    bare = tmp_path / "origin.git"
    command("git", "clone", "--bare", str(version_repository), str(bare))
    command("git", "remote", "add", "origin", str(bare))
    controller_type = {
        "scheduler": release_module.SchedulerRelease,
        "mla": release_module.MLARelease,
        "futuretensor": release_module.FutureTensorRelease,
    }[component]
    package = (
        "futuretensor" if component == "futuretensor" else f"tokenspeed-{component}"
    )
    current = release_module.read_version(package)
    expected = release_module.next_version(current, current, "")
    reserved = []
    monkeypatch.setattr(controller_type, "guard", lambda self: None)
    monkeypatch.setattr(
        controller_type,
        "available",
        lambda self, value: reserved.append(value),
    )
    monkeypatch.setattr(
        controller_type,
        "pr",
        lambda self, stage: self.state["versions"][package],
    )
    monkeypatch.setattr(release_module, "latest_version", lambda package: current)
    controller = controller_type(tmp_path / "state.json", f"{component}-version")
    controller.run("")
    resumed = controller_type(controller.path, f"{component}-version")
    resumed.run("")
    assert reserved == [expected] and resumed.state["versions"] == {package: expected}


def test_stable_engine_requires_exact_pin_and_published_source(
    release_module, version_repository, monkeypatch
):
    git = lambda *args: release_module.command("git", *args)
    version = release_module.read_version("tokenspeed-engine")
    metadata = Path(release_module.PROJECTS["tokenspeed"])
    release_module.replace(
        str(metadata), r'"tokenspeed-engine[^"]+"', f'"tokenspeed-engine=={version}"'
    )
    git("add", ".")
    git("commit", "--allow-empty", "-s", "-m", "Pin stable engine")
    sha = git("rev-parse", "HEAD")
    git("remote", "add", "origin", str(version_repository))
    monkeypatch.setattr(release_module, "pypi", lambda *args: None)
    with pytest.raises(RuntimeError, match="missing or has yanked"):
        release_module.verify_stable_engine()
    monkeypatch.setattr(release_module, "source_sha", lambda *args: sha)
    assert release_module.verify_stable_engine() == version
    pinned = metadata.read_text()
    metadata.write_text(pinned.replace("tokenspeed-engine==", "tokenspeed-engine>="))
    with pytest.raises(RuntimeError, match="must pin"):
        release_module.verify_stable_engine()
    metadata.write_text(pinned)
    Path("tokenspeed-engine/unreleased.rs").write_text("// unpublished engine change\n")
    git("add", ".")
    git("commit", "-s", "-m", "Unreleased engine change")
    with pytest.raises(RuntimeError, match="Unreleased changes"):
        release_module.verify_stable_engine()


def test_stable_reservation_ignores_engine_post_releases(release_module, monkeypatch):
    monkeypatch.setattr(
        release_module,
        "pypi",
        lambda package: {
            "releases": {
                "0.1.1": [{"yanked": False}],
                "0.1.1.post20261122": [{"yanked": False}],
            }
        },
    )
    published = release_module.latest_version("tokenspeed-engine")
    assert release_module.next_version("0.1.1", published, "") == "0.1.2"
