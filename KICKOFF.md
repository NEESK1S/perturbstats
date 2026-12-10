# Starting the perturbstats run

## Before the first sitting (Jimmy)
1. Create a private GitHub repo named `perturbstats` and copy every file in this folder into it, including the hidden `.claude/` folder. Commit to main.
2. Start a Claude Code session on that repo with Fable 5.2 as the model (in the terminal: `claude --model fable`; in the cloud, pick Fable in the model menu). Fable may draw on usage credits depending on your plan.

## First message to paste
Read CLAUDE.md, SPEC.md and claude-progress.txt, then run `bash init.sh`. You are the lead: plan, review and verify, and hand code-writing to the `coder` subagent. Work through feature_list.json in order, one item at a time, following CLAUDE.md.

Then set the goal (this is the turn cap for each sitting):

/goal Every item in feature_list.json shows "passes": true, or the last line of claude-progress.txt starts with WAITING_FOR_JIMMY, or stop after 150 turns

## The two Colab pauses
The session stops with a WAITING_FOR_JIMMY line when a notebook is ready (NORM-02, then CYTO-01). Open the notebook in Colab, run it on a GPU runtime, download the zip it makes, and put it in `showcase/norman/` or `showcase/cytokine/`. Then resume the session, tell it the zip is in place, and set the same /goal again.

## What stays yours
Merging is automatic (commits go to main), so glance at the progress log after each sitting. Publishing to PyPI and making the repo public are yours and the session is told never to do them.
