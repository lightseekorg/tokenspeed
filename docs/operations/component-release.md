# Publish and recover releases

Use this guide to publish nightly, scheduler, MLA, and FutureTensor releases
and to recover interrupted publication runs.

## Prerequisites

For scheduler, MLA, and FutureTensor releases, configure `LIGHTSEEK_BOT_TOKEN`
for the `lightseek-bot` account with repository and workflow access. Component
workflows use the `pypi` environment and their existing PyPI trusted publishers.
Environment approvals still apply.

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

The metadata PR merges using the bot exemption and an exact-diff check
without waiting for main or PR CI. Publication checks remain mandatory.
The scheduler, MLA, and FutureTensor pipelines share a concurrency group.

### Recover a scheduler release

If publication fails, recover the recorded run instead of starting a new release:

1. Inspect the recorded child run and repair the failure.
2. In **Scheduler release pipeline**, select **Re-run failed jobs**.

The `component-release-state-scheduler-*` artifacts retain the reserved version, PRs, pinned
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

1. Inspect the recorded child run and `component-release-state-mla-*` artifacts, and then
   repair the failure.
2. In **MLA release pipeline**, select **Re-run failed jobs**.

Do not start a new release to retry publication. Pinned release branches
remain available for recovery.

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
   `tokenspeed-futuretensor` compatibility distribution. After validation it
   publishes both to PyPI only. The pipeline verifies source provenance,
   compares the PyPI hashes with the build artifacts, and waits for both
   pip indexes to match.
3. Raise only the `futuretensor>=<version>` minimum in `python/pyproject.toml`
   through a second signed metadata PR. The TokenSpeed version stays unchanged.

Both metadata PRs merge without waiting for main or PR CI, using the same bot
exemption and exact-diff lease as the scheduler and MLA pipelines. Publication
checks remain mandatory. The three pipelines share a concurrency group and the
existing token and publisher.

### Recover a FutureTensor release

If publication succeeds but the dependency stage fails, check whether
`tokenspeed-futuretensor/` changed on `main` after the version commit or the
`futuretensor` requirement in `python/pyproject.toml` changed outside this run.
Either change can stop the dependency update. Rerunning the job cannot resolve
the mismatch.

- To use the verified release, raise the minimum in `python/pyproject.toml`
  through a normal PR, preserving any stricter requirement.
- To include newer source changes, start a new FutureTensor release from
  current `main`. Its dependency stage will use the new version.

For a transient failure, repair the failed stage or its recorded publisher run,
then select **Re-run failed jobs** in **FutureTensor release pipeline**.
The `component-release-state-futuretensor-*` artifacts retain the reserved
version, PRs, pinned source, and publisher run. A rerun never dispatches the
publisher again. Pinned release branches remain available for recovery.

If unrelated changes land on `main` during either metadata update, the
pipeline retries up to twice on the new base. Each attempt uses a new branch
and repeats the checks. Changes to FutureTensor source, release inputs or
the dependency constraint stop the retry. Resolve edits to a recorded PR
manually. A new run leaves earlier runs' PRs and branches untouched.
