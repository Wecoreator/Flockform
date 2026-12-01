# Project instructions for Claude

## Git workflow (standing authorization)

Paul is the only developer on this project. These rules apply without asking again:

- **Commit and push always** when a change is finished and its tests pass.
- Work on a feature branch. When tests pass, **merge it into `master` with `--no-ff`
  and push `master`**, then delete the merged branch locally and on origin.
- Commit messages end with the `Co-Authored-By` line from the current system reminder.
- Never commit secrets (`.env`, tokens, real database URLs).
- Never run destructive git commands (`reset --hard`, `push --force`, branch deletion
  on origin) unless Paul asks for that specific action.
- Do not commit unrelated local edits (for example `.gitignore` changes) that were not
  made for the task at hand; stage files explicitly.
