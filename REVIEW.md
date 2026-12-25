# Code review guidelines

Read [AGENTS.md](AGENTS.md) and any local overrides first. Map changed files to
the relevant TokenSpeed design documents below before reviewing.

## Severity

Prefix **every inline comment you post directly** with one of these markers:

| Marker | Severity | Meaning |
| ------ | -------- | ------- |
| 🔴 | **Important** | A bug that should be fixed before merging |
| 🟡 | **Nit** | A minor issue, worth fixing but not blocking |
| 🟣 | **Pre-existing** | A bug in the codebase not introduced by this PR |

For example:

> 🔴 **Important**: The buffer is sized to the capture ladder rather than the
> maximum decode batch. A larger eager batch writes past its capacity.

Explain the triggering condition, observable impact, and a concrete correction.
Verify findings against the surrounding code and callers; avoid speculative
bugs or performance claims without evidence. Check existing review threads and
do not repeat an unresolved finding. After posting inline comments, write a
brief summary with counts for each severity, including zero counts. Distinguish
pre-existing issues from regressions introduced by the PR.

## Focus on

- Production correctness, security vulnerabilities, resource lifetime errors,
  races, deadlocks, and silent failures or swallowed exceptions.
- Explicit execution modes and backend choices, preserved wrapper arguments,
  and validation that rejects unsupported configurations.
- Scheduler state transitions, admission/retraction/recovery, KV ownership,
  cancellation, and ordering of asynchronous forward and transfer work.
- Consistent behavior across eager/CUDA-graph execution, speculation,
  prefill/decode disaggregation, and supported hardware configurations.
- Kernel indexing, shapes, dtypes, strides, padding, numerical accuracy, and
  capability-based selection; vendor libraries must remain behind the kernel
  package boundary described in AGENTS.md.
- Second execution paths: a model-, platform-, or shape-specific branch that
  bypasses a shared entry or re-derives its decisions (selected kernel, query
  projection or quantization, launch arguments).
- Tests that exercise the changed behavior, especially failure paths and
  boundary cases. Identify the missing regression case rather than demanding
  broad coverage without a concrete reason.
- Broken code/documentation references and configuration documentation that
  disagrees with the implementation.

## Review documentation changes

All new and updated documentation must follow the framework below. Apply the
project's design documents and technical contracts first, then these guides.
Make any intentional exception consistently and explain it when it affects
readers.

### Structure content around reader goals

Use [Diátaxis](https://diataxis.fr/) and the
[Mintlify documentation structure course](https://learn.mintlify.com/courses/structure-docs/overview)
to classify each page as a tutorial, how-to guide, technical reference, or
explanation. Keep one primary goal per page and do not force a page into a
different type merely to follow a template.

- Put tutorials and task guides in the reader's workflow, with prerequisites
  before instructions, numbered steps for ordered actions, and observable
  verification after examples.
- Keep reference content easy to scan and avoid duplicating parameter tables or
  design explanations across pages.
- Keep design notes and historical RFCs separate from current operating
  instructions. Preserve public paths, existing anchors, and incoming links
  when moving or renaming content.
- Organize navigation around user goals rather than repository structure.

### Apply the technical writing style

Follow the
[Google developer documentation style guide](https://developers.google.com/style).
Use second person and active voice where appropriate, sentence-case headings,
conditions before instructions, descriptive link text, serial commas, and code
font for code-related text. Introduce examples with their purpose and values to
replace, and state the expected result when it is not obvious.

Check technical claims, commands, parameters, and examples against the source,
configuration, or existing tests. Do not invent supported models, hardware,
flags, endpoints, performance results, or validation outcomes.

### Meet accessibility requirements

Follow [WCAG 2.2](https://www.w3.org/WAI/standards-guidelines/wcag/) and the
[Google accessibility guidance](https://developers.google.com/style/accessibility).
Check for a continuous heading hierarchy, meaningful image alt text, table
headers, descriptive links, and cues that do not depend on color alone. For
theme or interactive changes, also verify keyboard navigation, visible focus,
color contrast, reduced motion, and reflow without page-level horizontal
scrolling. Let wide tables scroll within their own containers.

### Preserve the visual system

Use [Primer product UI](https://primer.style/product/) as the visual reference.
Keep the documentation restrained and GitHub-like: simple navigation, readable
typography, subtle borders, neutral surfaces, and limited blue emphasis. Do not
add marketing heroes, decorative gradients, heavy shadows, or page-specific
visual treatments that diverge from the shared theme.

### Validate documentation as code

Follow the
[Write the Docs Docs-as-Code guidance](https://www.writethedocs.org/guide/docs-as-code.html)
and the [documentation verification guide](CONTRIBUTING.md#verify-documentation-changes).
Use version control, plain-text review, and automated checks for documentation
changes.

1. Run the complete `pre-commit run --all-files` from the repository root.
2. Build the VitePress site with the locked dependencies and confirm that it
   reports no dead internal page links:

   ```bash
   cd docs
   bun install --frozen-lockfile
   bun run docs:build
   ```

3. Start `bun run docs:preview` and inspect every changed page at desktop and
   mobile widths. Check external links and URL fragments that changed; the
   build does not fetch external destinations or validate every fragment.
4. Confirm that the PR describes the reader-facing change and records exact
   commands and observable results. If a relevant check was not run, require
   the reason and remaining validation plan rather than assuming that it
   passed.

## Domain references

Treat the design documents as the source of truth. Justify and document
deliberate deviations in the same change.

| Changed area | Read |
| ------------ | ---- |
| Event loop and execution coordination | [Event loop](docs/design/event-loop.md): control/data plane separation, centralized feedback, in-flight depth, hooks |
| C++ scheduler | [Scheduler](docs/design/scheduler.md): chunk admission, retraction, engine roles, recovery invariants |
| Cache allocation, prefix reuse, transfer | [Cache concepts](docs/design/cache-concepts.md): logical/physical units, ownership, geometry, layering |
| Attention metadata and decode execution | [Unified decode path](docs/design/unified_path.md): refresh-in-place metadata, padding, buffer capacity, graph mechanics |
| QK norm, RoPE, KV quantization and KV writes | [Attention prologue](docs/design/attention-prologue.md): one entry, numerics contract, who writes the cache |
| KDA prefill graphs | [KDA prefill subgraphs](docs/design/kda-prefill-subgraphs.md) |
| Kernel registration and backends | [Kernel design](tokenspeed-kernel/README.md) and the affected operation's README |
| CI task declarations and validation | [CI task specs](test/ci/README.md) |
| Public serving configuration | [Server parameters](docs/configuration/server.md) and [parallelism](docs/serving/parallelism.md) |

## Skip

- Formatting-only changes and style comments already enforced by tooling.
- Dependency version bumps with no code changes.

## Claude workflow setup and operation

[The workflow](.github/workflows/claude-code-review.yml) runs both automatic
reviews and `@claude` replies on the self-managed runner scale set
`org-k8s-runner-cpu`. Grant this repository access to that runner set and install
the [Claude GitHub App](https://github.com/apps/claude) for this repository.
The workflow uses the app's short-lived token for replies.

As in the SMG workflow, provide `ANTHROPIC_API_KEY` through the runner pod's
environment, typically from a Kubernetes Secret. The workflow passes it to the
Claude action. Do not commit the key or print it in logs. The runner needs Git,
`jq`, `curl`, `tar`, and network access to GitHub and the Anthropic API, plus the
prerequisites for `anthropics/claude-code-action@v1`. The workflow installs the
Linux AMD64 GitHub CLI (`gh`) if it is missing.

Automatic reviews run for same-repository pull requests on `opened`,
`synchronize` (new commits), and `reopened`, including drafts. The workflow
skips fork PRs and runs triggered by `dependabot[bot]`. It also skips PR
events when all changed paths match `*.md`, `docs/**`, or `*.lock`. Automatic
reviews are read-only: they write a structured review result to
`.claude-review-result.json`, validate it, and record it on a `Claude review
draft` check run without posting comments or reviews. The structured result
uses `findings` entries with plain `issue` and `fix` text, optional `path` and
`line` anchors, and an optional one-line `replacement`; omit severity prefixes
and Markdown fences from that file.

Mention `@claude` in a new issue/PR conversation comment or inline PR review
comment to request a direct reply. Direct replies keep the inline-comment and
severity-marker format below. Both jobs load the official `pr-review-toolkit`
plugin. This CPU runner reviews source and CI evidence. GPU tests remain in
the repository's existing CI workflows.
