# TokenSpeed project ethos and external contributions

TokenSpeed is intentionally built as a lean, engineering-focused infrastructure project.

In spirit, TokenSpeed's development style is closer to projects such as OpenAI Triton:
a lean and small core team, move fast, high technical ownership, and an extremely high quality bar.

As a result, the project is intentionally selective about external contributions — not out of disregard for community involvement, but because maintaining long-term simplicity, performance, and reliability matters deeply for infrastructure software.

TokenSpeed is built by contributors from different companies and open-source communities under the LightSeek Foundation ecosystem. The mission is simple:

The future of AI should be transparent, collaborative, and inclusive. LightSeek exists to accelerate the development of open, efficient, and trustworthy AI systems—so that progress in AI benefits everyone, not just a few.

Use this guide to choose a contribution, prepare your environment, verify your
change, and submit it for review.

## Prerequisites

Complete the following preparations before you start:

- Read and follow the [TokenSpeed Code of Conduct](CODE_OF_CONDUCT.md).
- Read the [repository contributor instructions](AGENTS.md) and the design
  documents for the areas you plan to change.
- Use GitHub-verified email addresses for commits so every commit author and
  co-author email resolves to a GitHub account. For details, see
  [Commit attribution](#commit-attribution) in this document.
- Install [Git](https://git-scm.com/downloads) and
  [`pre-commit`](https://pre-commit.com/#install).
- For VitePress documentation changes, install the Bun version declared in
  [`docs/package.json`](docs/package.json).
- For changes that require a local runtime, set up your environment with the
  [source-installation instructions](docs/guides/getting-started.md#from-source)
  and the README for each affected component. Use the hardware required by the
  tests you plan to run.

## External contributions

The project especially welcomes these contributions:

- Obvious bug fixes.
- Small, verifiable features needed in production.
- Performance optimizations that fit the existing codebase style and do not
  introduce unnecessary complexity.
- Documentation, tooling, and benchmarking improvements.

For larger features or architectural changes, consider starting with an RFC or a
[design discussion in GitHub Issues](https://github.com/lightseekorg/tokenspeed/issues)
before implementation. You can refer to [existing design RFCs](docs/rfcs/) for
format and scope.

## Make and verify a change

After choosing a contribution, follow these steps:

1. Create a focused branch. Keep unrelated fixes and formatting changes out of
   the branch.
2. Review the [subsystem design documents](docs/design/) that cover your change.
   These documents record deliberate invariants. If your change deliberately
   deviates from an invariant, update the relevant design document in the same
   change.
3. Implement your change using the existing codebase patterns. Add or update
   tests for changed behavior, and update the corresponding documentation.
4. Run the existing targeted tests that exercise your change, including relevant
   failure paths and boundary cases. For documentation changes, follow
   [Verify documentation changes](#verify-documentation-changes). Record the
   exact commands and observable results for your PR. If you cannot run a test,
   record the reason and the remaining validation plan instead of claiming that
   it passed.
5. Before creating a commit, run the complete `pre-commit` check from the
   repository root:

   ```bash
   pre-commit run --all-files
   ```

   Do not substitute a narrower lint command. The command must exit successfully.
   If a hook formats files, include those changes and rerun the command until it
   exits successfully.
6. If you changed kernel or forward-path code, validate the final change on a
   freshly started server before opening a PR. For iteration, follow the reload
   workflow in the
   [repository contributor instructions](AGENTS.md#development-environment).

## Verify documentation changes

For changes to the VitePress site under `docs/`, follow these steps:

1. From the repository root, install the locked dependencies and build the site:

   ```bash
   cd docs
   bun install --frozen-lockfile
   bun run docs:build
   ```

   A successful build exits without errors, writes `docs/.vitepress/dist`, and
   reports no dead internal page links.

2. From `docs/`, start the local preview:

   ```bash
   bun run docs:preview
   ```

   Open the local URL printed by the command and inspect each changed page.
   VitePress checks internal page links during the build, but it does not fetch
   external links or validate URL fragments. Follow the external links and
   fragment links that you changed, and confirm that each destination and anchor
   matches the intended content.

3. Check the changed content for a continuous heading hierarchy, complete code
   blocks, meaningful image alt text, table headers, descriptive link text, and
   text cues in addition to color. For theme or interactive changes, also verify
   keyboard navigation, visible focus, and color contrast.

## Open a pull request

1. Sign off your commits on behalf of the author, and do not list AI agents as
   co-authors. Check that every author and `Co-authored-by` email meets the
   requirements in the [Commit attribution](#commit-attribution) section of this
   document.
2. Push your branch. If you have write access to this repository, push the branch
   to this repository rather than to a fork. Only same-repository branches
   receive repository secrets such as `HF_TOKEN`, get the automated Claude code
   review, and run CI jobs that skip fork PRs.
3. Open a PR and complete the **Summary** and **Test Plan** sections in the
   [pull request template](.github/pull_request_template.md). Explain what
   changed and why. List the checks performed or planned, or explain why testing
   was not run or is not applicable. Include exact commands and observable
   outcomes.
4. Keep PR titles, descriptions, commit messages, diffs, comments, logs, and
   artifacts limited to public information. Never include private repository
   names or links, private dates, or other private or internal information.
5. Confirm that the required checks, including `Commit trailers` and the DCO
   check, pass. If a check fails, use its log to identify the failed commit or
   validation, correct the issue, and rerun the affected verification. For
   attribution failures, follow the repair procedure in the
   [Commit attribution](#commit-attribution) section of this document.
6. Respond to review feedback and update tests and documentation when your
   revisions change behavior. After pushing updates, confirm that the required
   checks pass again.

## Commit attribution

The `Commit trailers` CI check requires every PR commit author and
`Co-authored-by` email to resolve to a GitHub account. It reports the commit
and email when attribution is missing; matching a display name is not enough.

GitHub bot accounts, whose resolved logins end in `[bot]`, cannot be commit
authors or co-authors. A bot-authored commit can become a bot co-author when
the PR is squash merged. Amend the author to the responsible contributor and
remove bot `Co-authored-by` trailers. Regular user accounts with `bot` in
their names are allowed.

To fix an unlinked email, follow these steps:

1. In [GitHub email settings](https://github.com/settings/emails), add and verify
   the address. Alternatively, identify the exact noreply address shown in those
   settings.
2. If you change an address, amend or rebase the affected commits and update any
   `Co-authored-by` trailers.
3. Push the updated branch and rerun the `Commit trailers` check. The check
   passes when every PR commit author and co-author email resolves to an eligible
   GitHub account.

`Signed-off-by` is a DCO attestation and remains subject to the DCO check.
GitHub's attribution API resolves authors and co-authors, not sign-off-only
addresses; this check does not require contributors to publish their profile email.

To enforce this policy before merging, configure `Commit trailers` as a
required status check in the repository's branch rules.

## Engineering principles

TokenSpeed values:

- Reproducible performance.
- Correctness and stability.
- Production-oriented engineering.
- Maintainable implementations.

Open-source infrastructure advances through open collaboration, healthy technical discussion, and shared engineering progress.

Thanks to everyone contributing code, ideas, reviews, benchmarks, and feedback.

— TokenSpeed Team
