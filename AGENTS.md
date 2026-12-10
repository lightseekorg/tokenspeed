# Agent guidelines

If `AGENTS.local.md` exists alongside this file, read and respect it; it holds
developer-specific overrides.

`pre-commit run --all-files` (also run in CI) enforces formatting, import
boundaries between packages, absolute imports, f-strings, and license headers.
CI also enforces DCO sign-off, commit attribution, and the PR source policy.
This file holds only what those checks cannot catch.

## Workflow

* Activate the local Python venv if one exists, and install pip packages only
  into it.
* Run `pre-commit run --all-files` before committing and sign off commits
  (`git commit -s`).
* For kernel or forward-path iteration, serve with `--allow-reload-forward` and
  run `ts reload-forward` after each edit; validate the final change on a
  freshly started server.
* Keep PR text, commits, comments, and logs limited to public information.
* Before changing a subsystem, read its document under `docs/design/`. Those
  invariants are deliberate: a deviation is a bug unless the document changes
  in the same PR.
