---
name: ship
description: Push the current branch's work to main on origin, then delete the branch locally and on origin. Use when the user says "ship it", "push to main and delete the branch", or "merge this branch".
disable-model-invocation: true
---

Ship the current branch to `main`, then delete the branch.

1. `git status --short` and `git branch --show-current`. If there are uncommitted changes, list them and
   ask whether to commit them (never stage `.idea/` or `.claude/` unless told). If the branch is
   `main`, there is no branch to delete: just push `main` and stop.
2. Run the checks from CLAUDE.md and stop on any failure: `$PY -m ruff check src tests dashboards`,
   `$PY -m ruff format --check src tests dashboards`, `$PY -m mypy`, `$PY -m pytest -q`
   (`PY=/Library/Frameworks/Python.framework/Versions/3.12/bin/python3`).
3. `git fetch origin`, then `git checkout main && git pull --ff-only origin main`.
4. `git merge --no-ff <branch>` (use `--ff-only` if the user asked for a linear history). On conflicts,
   stop and show them; do not resolve silently.
5. `git push origin main`. Never force-push.
6. Only after the push succeeds, delete the branch with the safe forms: `git branch -d <branch>`
   (refuses if unmerged) and `git push origin --delete <branch>` if it exists on origin
   (`git ls-remote --heads origin <branch>`). Never use `-D`.
7. Report the merge commit, that `main` is pushed, and which branches were deleted.

If the branch lives in a worktree, remove the worktree first (`git worktree remove <path>`).
