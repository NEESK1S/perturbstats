# perturbstats

A Python library that tells a model builder whether model A really beats model B on cell-eval scores, with 95% ranges, multiple-testing-adjusted verdicts and a comparison to the noise in the real data. Full spec: SPEC.md.

## Start of every sitting
1. Run `bash init.sh` (sets up the environment and runs the tests).
2. Read the last 30 lines of claude-progress.txt and `python scripts/checklist_status.py`.
3. Pick the first item in feature_list.json with `"passes": false`. Work on that one item only.

## Roles
- You (the lead, Fable) plan, review and verify. You do not write large amounts of code yourself.
- Hand code-writing to the `coder` subagent (Opus) with a precise brief: the checklist item id, the files to touch, and the verify steps.
- After the coder returns, you read the diff, run the verify steps yourself, and only then mark the item passing.

## Rules for feature_list.json
- Never edit an item's id, description or verify steps. Only change `passes`, and only to `true` after every verify step was run and passed in this sitting.
- Never delete items. If an item is impossible, leave it false and write why in claude-progress.txt.

## Committing
- Run the full suite before every commit: `uv run ruff check . && uv run mypy src && uv run pytest -q`.
- Commit straight to `main` with a message that starts with the item id, e.g. `STAT-01: paired bootstrap`. Push after each commit.
- Never force-push, never rewrite history, never skip, weaken or delete a test to get green.

## Progress log
After each item, append to claude-progress.txt: date, item id, what changed, what was verified, what is next. Keep entries to a few lines.

## When you need Jimmy
Only for: running a Colab notebook, a missing credential or permission, or a decision the spec does not settle. Append one line starting `WAITING_FOR_JIMMY:` that says exactly what he must do, then stop. Do not use it to escape hard work.

## Never
- Publish to PyPI, make the repo public, or change repo settings.
- Commit data files (*.h5ad, raw downloads) or any secret.
- Train GEARS or CPA in this session; that happens in the Colab notebooks.
- Write Rust; Python only for v0.1.
