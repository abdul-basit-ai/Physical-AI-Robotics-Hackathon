# Worklog

## Goal

Physical AI & Robotics Hackathon workspace, organized into subfolders (Data, Model, etc.) under `Physical AI hackathon/`.

## Current instructions

- All agents follow `AGENTS.md` in this folder.
- No comments in any file.
- Keep S3 in sync with every change.
- Push to GitHub only when the user asks.

## Owners

- Manager: Claude (main session)

## Unfinished work

- [ ] Add subfolders (Data, Model, ...) when the user requests them

## Decisions

- Main folder is `Physical AI hackathon/`; `AGENTS.md`, `README.md` and `worklog.md` live at its root. Reason: the user wants one organized main directory that all agents follow.
- S3 is the working store, GitHub is updated only on request. Consequence: GitHub may lag behind S3.
- Initial commit was attributed to the unrelated GitHub user `noreply` because of a wrong author email. Rewrote it with `178167554+abdul-basit-ai@users.noreply.github.com` and force-pushed to `main` on user request. Local repo git config now uses this email for all future commits.
- Stale `noreply` and `claude` entries persisted in the old repo's contributor list. User deleted the old repo and recreated it under the same name. Consequence: old commits `1fc28bf` and `7079ec3` no longer exist on GitHub.
- No Co-Authored-By trailers or other identities in commits; author is always `abdul-basit-ai <178167554+abdul-basit-ai@users.noreply.github.com>`. Reason: user does not want any contributor other than themselves.
- Work is committed on top of the user's own `Initial commit` (`c340727`) in the new repo, without force-push. Reason: keep the user's commit and avoid rewriting history.

## State

- README.md, AGENTS.md, worklog.md created and synced to S3.
- Working local clone: `~/repos/newcheck/r`. Old local clone `~/repos/hack` is obsolete.
- New GitHub repo `main`: `c340727` Initial commit by the user, followed by one commit adding the whole `Physical AI hackathon/` folder including worklog.md, pushed on user request.
- GitHub collaborators on the new repo: abdul-basit-ai (admin) only. Mubeen220 is no longer a collaborator because the repo was recreated.
