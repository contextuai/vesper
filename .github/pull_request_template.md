<!--
PR title: use a Conventional Commit, e.g. "feat(rag): improve folder sync" or "fix: ...".
PRs are squash-merged, so the title becomes the commit message on main.
Release bumps are titled exactly "chore: release vX.Y.Z" (see CLAUDE.md / GEMINI.md).
-->

## Summary

<!-- What does this change and why? Link the issue: "Closes #123". -->

## Test plan

- [ ] `cd frontend && npx tsc --noEmit && npm run build`
- [ ] `cd backend && CONTEXTUAI_MODE=desktop pytest tests/ -v`
- [ ] `cd frontend && npx playwright test` (if UI/routing changed)
- [ ] New or changed behavior has unit/E2E test coverage

<!-- Anything you checked by hand (Tauri desktop app, local GGUF inference, MCP connector, /v1 server)? Say what and how. -->

## Checklist

- [ ] The PR title is a Conventional Commit
- [ ] No secrets, API keys, or local credentials in code, config, logs, or screenshots
- [ ] Outbound network calls respect Airplane Lock (`net_guard`) and Local DLP
- [ ] `CHANGELOG.md` updated under `[Unreleased]` for user-visible changes
