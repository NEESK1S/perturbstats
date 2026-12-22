# perturbstats

A Python library that tells a model builder whether model A really beats model B on cell-eval scores, with 95% ranges, multiple-testing-adjusted verdicts and a comparison to the noise in the real data. Full spec: SPEC.md.

## The v0.1.0 build

v0.1.0 was built against a 31-item checklist, with a progress log of what each item changed and what was verified. Both were taken out of the tree at the release; they are still in the git history if a later sitting wants them:

```bash
git log --diff-filter=D --name-only -- claude-progress.txt dev/feature_list.json
git show <commit>^:claude-progress.txt
```

## Start of every sitting
1. Run `bash init.sh` (sets up the environment and runs the tests).
2. Read SPEC.md and agree with Jimmy what the sitting is for before changing anything.

## Roles
- You (the lead) plan, review and verify. You do not write large amounts of code yourself.
- Hand code-writing to the `coder` subagent with a precise brief: the files to touch and the verify steps.
- After the coder returns, you read the diff and run the verify steps yourself.

## Committing
- Run the full suite before every commit: `uv run ruff check . && uv run mypy src && uv run pytest -q`.
- Jimmy chose to commit straight to `main` (no pull requests). Push after each commit.
- Never force-push, never rewrite history, never skip, weaken or delete a test to get green.

## When you need Jimmy
Only for: running a Colab notebook, a missing credential or permission, or a decision the spec does not settle. Say in one line exactly what he must do, then stop. For anything you can decide within SPEC.md, decide it, say so in your reply, and keep going.

## Colab notebooks
Every notebook gets a smoke-test mode that runs on CPU on tiny data. Run it in this session and test the reader script on its output before asking Jimmy to run the real thing, so his GPU run works the first time.

## Never
- Publish to PyPI, make the repo public, or change repo settings.
- Commit data files (*.h5ad, raw downloads) or any secret.
- Train GEARS or CPA in this session; that happens in the Colab notebooks.
