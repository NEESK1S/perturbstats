# Starting the perturbstats run

The repo is already set up (private, files on main). Everything below happens once per sitting.

## On the start card
- **Repo:** NEESK1S/perturbstats
- **Model:** Fable 5.2 (may draw on usage credits, depending on your plan)
- **Permission mode: Auto.** This is what lets it run unattended. Accept edits would still stop to ask before most commands. Auto cannot be set from the repo's settings file, so it has to be picked here.

## The one message to send (first sitting)
Paste this as your first message. Setting a goal starts the work by itself.

```
/goal Read CLAUDE.md, SPEC.md and claude-progress.txt, run `bash init.sh`, then work through dev/feature_list.json in order exactly as CLAUDE.md says, with the coder subagent writing the code. The goal is met when the output of `python scripts/checklist_status.py` shown in this conversation says "All items pass", or when the last claude-progress.txt line you printed starts with WAITING_FOR_JIMMY, or after 150 turns.
```

## Where it will stop for you
1. **Turn limit (every 150 turns):** it prints `WAITING_FOR_JIMMY: turn limit reached`. Resume the same session and send the /goal message again.
2. **Norman notebook (once):** run `notebooks/norman_gears.ipynb` in Colab on a GPU runtime, put the zip in `showcase/norman/` (upload it to the repo, or attach it in the session), then send the /goal message again.
3. **Cytokine notebook (once):** same with `notebooks/parse_cpa.ipynb` and `showcase/cytokine/`.
4. **The end:** v0.1.0 built. Publishing to PyPI and making the repo public are yours.

It may also stop if it hits a usage limit (it resumes when the limit resets if the session is set to wait), if the auto-mode safety checker blocks it repeatedly, or if it meets a question SPEC.md does not settle. In each case the last progress line says what it needs.

## Between sittings
Glance at claude-progress.txt. Commits go straight to main after the full test suite passes; nothing else checks them.
