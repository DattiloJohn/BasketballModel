---
name: ship
description: Push the current branch's work to main on origin, then delete the branch locally and on origin. Use when the user says "ship it", "push to main and delete the branch", or "merge this branch".
disable-model-invocation: true
---

Ship the current branch to `main`, then delete the branch.

`ops` below is the command line of the `project-ops` skill: load that skill first for the full
command. If it is not installed, tell the user and stop.

1. `git status --short`. If there are uncommitted changes, list them and ask whether to commit them
   (never stage `.idea/` or `.claude/` unless told). On `main` there is no branch to ship: run
   `ops check NBA`, push `main` if it passes, and stop.
2. `ops ship NBA` lists the commits that would go to `main` and changes nothing. Show the list and
   ask the user to approve it.
3. Run the `--approve COMMIT` command it prints. It merges onto the current `origin/main` in a
   temporary worktree with a merge commit, runs the CLAUDE.md checks on the result, pushes exactly
   that commit and deletes the branch locally and on origin.
4. "Refused" means nothing was pushed: report the reason. Never force-push, use `git branch -D` or
   resolve a conflict silently.
5. Report the merge commit and any `NOT DONE` line, which names tidying that was skipped to protect
   work.
