<a id="biweekly-releases"></a>
# Publish and recover releases

Use this guide to publish nightly, biweekly, scheduler, MLA, and FutureTensor
releases and to recover interrupted publication runs.

## Prerequisites

For biweekly, scheduler, MLA, and FutureTensor releases, configure `LIGHTSEEK_BOT_TOKEN` for
the `lightseek-bot` account with repository and workflow access. For biweekly
releases, also configure the existing `DOCKERHUB_USERNAME` variable and
`DOCKERHUB_TOKEN` secret. Component workflows continue to use the `pypi`
environment and their existing PyPI trusted publishers. Environment approvals
still apply.

<a id="release-sequence"></a>
## Publish a biweekly release

The **Biweekly release** workflow starts every two weeks on Sunday at 20:00 in
`America/Los_Angeles`, including daylight saving changes. The weekly cron checks
the calendar-date distance from Sunday, January 2, 2000. Alternate weeks finish
successfully without publishing.

To start the workflow manually:

1. In GitHub Actions, open **Biweekly release**, and then select **Run workflow**.
2. Select `main`.
3. Optional: In **version**, enter a stable TokenSpeed version greater than both
   the version on `main` and the published version. Leave it blank to increment
   the greater version by one patch.
4. Select **Run workflow**. The workflow summary reports each stage's result as
   the run proceeds. After the run finishes, confirm that every stage succeeds.

The required version change ensures that the final version PR changes
`version.py` and triggers its PyPI workflow.

### Biweekly release sequence

The workflow completes these stages in order:

1. Lock the latest `main` commit and require its CI to pass before reserving
   versions. Wait for running jobs and retry failed jobs once. A failed second
   attempt stops the release, including retries already requested by another
   workflow. For path-filtered CI, require the push run for the latest first-parent
   commit affecting that workflow's declared inputs. Reuse an older success
   only when those inputs are unchanged. A documentation-only head cannot hide
   an earlier failed GPU test. Exclude disabled workflows and package
   publishers. Missing source runs, including commits inside a multi-commit
   push, require manual intervention. A change to `main` stops this release.
   Check that the latest stable MLA release contains all current changes in
   its component directory, using PyPI's published source provenance and Git
   history. Its version on `main` and the MLA pin in the kernel must match
   that release.
   The two TokenSpeed version declarations must agree.
2. Create a version PR for `tokenspeed-kernel-amd`, verify its exact metadata diff, merge it,
   and publish its immutable `release/<version>` source to PyPI and the wheelhouse.
3. Update the kernel's AMD dependency and version in one PR, then publish CUDA
   12.9/13.0 variant wheels and ROCm 7.2 wheels. CUDA 13.0 supplies PyPI. All
   variants go to the wheelhouse.
4. Bump `tokenspeed-engine` through a version PR, then publish its immutable
   `release/engine-<version>` source as a stable release to PyPI and the
   wheelhouse. Verify all four wheels and their published source provenance.
5. Update TokenSpeed's kernel requirement, exact engine pin, and both version
   declarations in one PR. Keep the kernel's `.dev0` floor so CI retains matching in-tree builds.
   Wait for that exact merge's existing PyPI workflow, then publish its
   identical distributions to the wheelhouse. Stable TokenSpeed reuses the
   published engine; it does not create an engine post release. This also applies
   to standalone TokenSpeed publication: publish the stable engine first, pin it
   with `tokenspeed-engine==<version>`, and keep its source tree unchanged.
6. Update the stable CUDA and ROCm pip indexes, preserving previous releases.
7. Publish the existing NVIDIA Docker image for `linux/amd64` and `linux/arm64`.
   The image installs and checks the exact released kernel and MLA
   versions. Confirm both platforms are in the published manifest.
8. Create `v<version>` at the TokenSpeed release commit with generated release
   notes, a component version table, and links to PyPI, wheelhouse releases,
   stable pip indexes, Docker, and the publication runs. Notes use the previous
   stable release tag and stay below the page size limit. The notes always
   retain the full changelog link.
9. Verify the published sources and release page, then delete this run's four
   release branches with their expected commit leases. Tags, published assets,
   and unrelated branches remain available. Cleanup is safe to retry. A moved
   branch stops cleanup for inspection.

Generated version PRs run full non-C++ pre-commit before committing,
but do not wait for their repeated lint or GPU CI. The controller replays the
expected version and dependency-pin updates and compares the complete diff,
rejecting other changes even inside a metadata file. Each PR must contain one
commit whose parent is the validated `main` or the preceding release commit.
Every effective ruleset must explicitly allow the bot to bypass its requirements.
The controller fast-forwards that exact PR commit to `main` with an expected-SHA
lease, so a concurrent source commit prevents the merge without rewriting history.
It then waits for GitHub to report the PR merged at that same commit. Requested
changes, merge conflicts, and missing bypass permission require manual intervention.
The workflow never changes repository rules. Publication builds and verification
remain mandatory for every released package and Docker image.

Source provenance checks read the repository and source claims that PyPI serves,
including the artifact digest. They do not perform independent signature
verification. Missing or conflicting provenance stops publication.

Stable pip indexes use ordinary pushes and reapply their changes on the latest
branch after a rejected push, preserving concurrent nightly updates. Three
rejected attempts stop the stage for manual recovery. Docker currently follows
the existing NVIDIA release workflow. The release publishes AMD kernel wheels
in the ROCm index.

<a id="recovery"></a>
## Recover an interrupted biweekly release

Any failed main CI retry, publication, or wait stops downstream stages and fails the
weekly run. The summary and `weekly-state-<stage>` artifacts retain the reserved
versions, PRs, source commits, and child run IDs. Each stage allows up to 340
minutes for checks, approvals, queueing, and publication before requiring manual
intervention. The workflow creates no release page for an incomplete run. Engine versions,
source commits, and publisher runs are included in the saved state and release
notes; an engine failure blocks TokenSpeed and all later stages.

### Rerun failed jobs

To recover a failed run:

1. In the failed run's summary, identify the first failed stage and inspect its
   `weekly-state-<stage>` artifact.
2. Fix the failure. If a child workflow failed, inspect and repair it, and then
   rerun the appropriate child jobs.
3. In the weekly workflow, select **Re-run failed jobs**.

The controller reuses the same versions, immutable refs, and child runs. It
never automatically retries a failed publisher or overwrites a published PyPI
version. Do not start a new weekly run to resume an interrupted release. An
ambiguous dispatch, conflicting source, edited version PR, or expired recovery
artifact requires inspection rather than guessing a new version.

### Resume after a controller fix

If all publications succeeded and you need a controller fix, resume the original
run with the corrected controller:

1. Merge the controller fix.
2. In GitHub Actions, open **Biweekly release**, and then select **Run workflow**.
3. Select `main`.
4. In **resume_run_id**, enter the original run ID. Leave **version** empty.
5. Select **Run workflow**. The resumed run creates only the release page and
   cleans up branches.

The resumed run skips version planning, version PRs, package uploads, index
publication, and Docker builds. The source run must be complete, belong to this
workflow on `main`, and have successful stages through Docker. Its saved state
must match the original run ID, and all recorded publishers must still match
their exact source and successful result. Recovery and normal releases use the
same concurrency group.

**Re-run failed jobs** uses the controller from the original run's commit. Use
that for repaired child publications. Use **resume_run_id** when the controller
itself changed. Recovery state artifacts remain available for 90 days.

## Nightly releases

The **Publish nightly** workflow is the single nightly entry point. It runs
daily at 01:00 UTC, or manually from `main`. Nightlies publish to the wheel
indexes, not PyPI. Stable release workflows remain separate. Scheduled and
manual nightly runs share one concurrency group.

### Publish or resume a nightly

The workflow accepts the following inputs:

| Input | Meaning |
| --- | --- |
| `version_date` | `YYYYMMDD`, or blank for the run's creation date in UTC. |
| `replace_nightly` | Defaults to `false`; enable to replace existing assets for every package. |
| `release_candidate` | Optional `N` or `rcN` for a CUDA-only candidate; leave blank for both backends. |

To publish or resume a nightly:

1. In GitHub Actions, open **Publish nightly**, and then select **Run workflow**.
2. Select `main`.
3. Optional: Configure the inputs as needed.
4. Select **Run workflow**, wait for publication to finish, and then confirm
   that every publication stage succeeds. A regular nightly publishes, in order,
   `tokenspeed-kernel-amd`, the CUDA and ROCm `tokenspeed-kernel` wheels,
   `tokenspeed-engine`, and `tokenspeed`.

Every stage uses the run's source commit and date, and TokenSpeed pins the exact
kernel and engine versions. A regular nightly's engine uses the same date;
rerunning it does not silently allocate tomorrow's engine version.

By default, an existing version from the same commit is resumed: published files
keep their bytes and hashes, missing assets are uploaded, and indexes are
repaired. An existing version from another commit, or without source provenance,
fails the preflight before publication.

### Replace a nightly

With `replace_nightly=true`, all four packages are rebuilt and existing assets
are overwritten. Both CUDA and ROCm indexes receive the new hashes and
cache-busting download URLs.

Replacement is not atomic across assets or packages. If a stage fails after
uploading, installs may fail hash verification until its index is repaired. Use
**Re-run all jobs** on the same run to retain the original source, date, and
replacement setting and complete the entire downstream chain. A new run on
`main` uses its new source commit.

### Publish a nightly release candidate

A release candidate publishes only the CUDA kernel, engine, and TokenSpeed
candidates, all using `rcN.postYYYYMMDD` versions. For example, candidate `1`
gives `tokenspeed==0.1.1rc1.post20261108` and
`tokenspeed-kernel==0.1.4rc1.post20261108`. It sorts below the normal nightly of
the same base version.

AMD and ROCm are skipped for candidates. The replacement option replaces all
three candidate packages without consuming a future nightly date.

<a id="scheduler-releases"></a>
## Publish a scheduler release

Each Linux architecture (x86_64 and aarch64, glibc 2.28+) gets two scheduler
wheels: `cp311-cp311` for CPython 3.11 and `cp312-abi3` for standard,
GIL-enabled CPython 3.12 and later. Python 3.10 is no longer supported.
The publisher audits the stable ABI and runs the scheduler Python tests with
the same abi3 wheel on Python 3.12–3.15. Its `dry_run` input builds and tests
the distributions without publishing them.

To start a scheduler release:

1. In GitHub Actions, open **Scheduler release pipeline**, and then select
   **Run workflow**.
2. Select `main`.
3. Optional: In **version**, enter a stable version greater than both the
   scheduler source and PyPI versions. Leave it blank to increment the greater
   version's patch.
4. Select **Run workflow**, wait for the run to finish, and then confirm that
   both stages succeed.

The workflow completes these stages in order:

1. Bump `tokenspeed-scheduler/pyproject.toml` through a signed metadata PR.
2. Run the existing scheduler publisher at that exact commit on a pinned branch.
   Wait for wheel builds, GitHub release, and PyPI publication. Check PyPI source
   provenance, matching distribution hashes, and availability in the pip index.

TokenSpeed uses the scheduler built into `tokenspeed-engine`, so no TokenSpeed
dependency PR follows.

The metadata PR merges immediately using the same bot exemption and exact-diff
lease as biweekly releases, without waiting for main or PR CI. Publication checks
remain mandatory. The two pipelines share a concurrency group and the existing
token and publisher.

### Recover a scheduler release

If publication fails, recover the recorded run instead of starting a new release:

1. Inspect the recorded child run and repair the failure.
2. In **Scheduler release pipeline**, select **Re-run failed jobs**.

The `weekly-state-scheduler-*` artifacts retain the reserved version, PRs, pinned
source, and publisher run. A rerun never dispatches the publisher again. Start a
new pipeline only for a new release, not to recover a partial one. Pinned
scheduler release branches remain available for recovery. If `main` moves after
the pipeline records a metadata PR's base, or someone edits the PR, manual
resolution is required. A rerun does not rebase or overwrite the recorded PR.

<a id="mla-releases"></a>
## Publish an MLA release

To start an MLA release:

1. In GitHub Actions, open **MLA release pipeline**, and then select
   **Run workflow**.
2. Select `main`.
3. Optional: In **version**, enter a stable version greater than both the source
   and PyPI versions. Leave it blank to increment the greater version's patch.
4. Select **Run workflow**, wait for the run to finish, and then confirm that
   all three stages succeed.

The workflow completes these stages in order:

1. Bump `tokenspeed-mla/pyproject.toml` through a signed metadata PR.
2. Run the existing MLA publisher at that exact merged commit on a pinned branch.
   Wait for publication, verify PyPI provenance and the universal wheel's hash
   against the build artifact, and wait for the wheel to appear in the pip index.
3. Update only `tokenspeed-mla==<version>` in
   `tokenspeed-kernel/python/requirements/cuda-thirdparty.txt` through a second
   signed metadata PR. Kernel and runtime versions remain unchanged.

Both metadata PRs merge without waiting for main or PR CI, using the same bot
exemption and exact-diff lease as the scheduler. The pipelines share the release
lock, token, and recovery mechanism. Source changes or a changed dependency pin
stop the MLA pipeline.

### Recover an MLA release

To recover a failed publication:

1. Inspect the recorded child run and `weekly-state-mla-*` artifacts, and then
   repair the failure.
2. In **MLA release pipeline**, select **Re-run failed jobs**.

Do not start a new release to retry publication. An interrupted MLA release can
block biweekly preflight until the dependency stage completes. Pinned release
branches remain for recovery.

<a id="futuretensor-releases"></a>
## Publish a FutureTensor release

To start a FutureTensor release:

1. In GitHub Actions, open **FutureTensor release pipeline**, and then select
   **Run workflow**.
2. Select `main`.
3. Optional: In **version**, enter a stable version greater than both the source
   and published versions. Leave it blank to increment the greater version's
   patch.
4. Select **Run workflow**, wait for the run to finish, and then confirm that
   all three stages succeed.

The workflow completes these stages in order:

1. Bump `tokenspeed-futuretensor/pyproject.toml` through a signed metadata PR.
2. Run the existing FutureTensor publisher at that exact merged commit on a
   pinned branch. It builds the `futuretensor` distribution and its
   `tokenspeed-futuretensor` compatibility distribution, publishes both to PyPI
   and the `futuretensor-v<version>` wheelhouse release, and waits for the
   source provenance, artifact hashes, and both pip indexes to match.
3. Raise only the `futuretensor>=<version>` minimum in `python/pyproject.toml`
   through a second signed metadata PR. The TokenSpeed version stays unchanged.

Both metadata PRs merge without waiting for main or PR CI, using the same bot
exemption and exact-diff lease as the scheduler and MLA pipelines. Publication
checks remain mandatory. The three pipelines share a concurrency group and the
existing token and publisher.

### Recover a FutureTensor release

If publication or the dependency update fails, recover the recorded run:

1. Inspect the failed stage and repair the failure.
2. In **FutureTensor release pipeline**, select **Re-run failed jobs**.

The `weekly-state-futuretensor-*` artifacts retain the reserved version, PRs,
pinned source, and publisher run. A rerun never dispatches the publisher again.
Start a new pipeline only for a new release, not to recover a partial one. Pinned
FutureTensor release branches remain available for recovery. If `main` moves
after the pipeline records a metadata PR's base, or someone edits the PR, manual
resolution is required. A rerun does not rebase or overwrite the recorded PR.
