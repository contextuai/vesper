# Vesper Production Release Playbook

Canonical end-to-end playbook for planning, cutting, verifying, and showcasing every **Vesper** (`contextuai/vesper`) production release — from pre-release readiness through automated multi-platform GitHub Releases, OTA catalog verification, and the narrated release walkthrough video.

---

## Non-Negotiable Guardrails

1. **`main` is branch-protected** (`Build & Type Check` and `Playwright E2E` required via PR; `enforce_admins: true`). **Never** commit or push directly to `main`.
2. **Explicit user confirmation is mandatory** before squash-merging any release PR or running irreversible remote release actions.
3. **Never manually `git tag`, `git push` tags, or manually dispatch `.github/workflows/release.yml`**.
   - Merging `feat:`, `fix:`, or `docs:` PRs intentionally skips `release.yml` (`should_release=false`).
   - `release.yml` **only** triggers when a commit pushed to `main` strictly matches:
     ```regex
     ^chore: release (v[0-9]+\.[0-9]+\.[0-9]+(-[0-9]+)?)( \(#[0-9]+\))?$
     ```
4. **Strict MSI-safe semver only**: target version `X.Y.Z` (or `X.Y.Z-N`) must match `^\d+\.\d+\.\d+(-\d+)?$`. Never use alphanumeric prereleases such as `-beta.3` (they break the Windows MSI bundler).
5. **Never edit lockfiles during a version bump**: leave `frontend/package-lock.json` and `frontend/src-tauri/Cargo.lock` untouched.

---

## Phase 1 — Pre-Release Readiness & Catalog Alignment

1. **Audit commits since the last tag**:
   ```bash
   git fetch origin --tags
   git log --oneline <prev-tag>..origin/main
   ```
2. **Land any pending release-scoped PRs first** (features, fixes, or catalog sync upgrades) via normal topic branches (`feat/*`, `fix/*`) and PR checks before cutting the release.
3. **Verify Living Model Catalog sync** if `backend/scripts/sync_catalog_json.py`, `catalog/models.json`, or `.github/workflows/sync-model-catalog.yml` changed:
   ```bash
   gh run list --workflow sync-model-catalog.yml --limit 3
   curl -sf https://contextuai.github.io/vesper/models.json | head -n 30
   ```
4. **Update `CHANGELOG.md`** (optional or when bundling release notes in-repo) on a `docs/*` branch or prior to the release PR.

---

## Phase 2 — Prepare the Release PR (`chore/release-vX.Y.Z`)

1. **Validate version format**: confirm `X.Y.Z` matches `^\d+\.\d+\.\d+(-\d+)?$`.
2. **Branch from updated `origin/main`** (if `chore/release-vX.Y.Z` already exists and `main` advanced, rebase onto `origin/main` and `git push --force-with-lease`):
   ```bash
   git checkout -b chore/release-vX.Y.Z origin/main
   ```
3. **Bump all 3 active version files in sync** (and **do not** touch lockfiles):
   - `frontend/package.json` → `"version": "X.Y.Z"`
   - `frontend/src-tauri/tauri.conf.json` → `"version": "X.Y.Z"` *(validated by `release.yml`)*
   - `frontend/src-tauri/Cargo.toml` → `version = "X.Y.Z"` under `[package]` *(validated by `release.yml`)*
4. **Verify clean diff** (`git diff --name-only origin/main..HEAD` shows only those 3 files):
   ```bash
   git diff --name-only origin/main..HEAD
   ```
5. **Commit, push, and open the PR with the exact title `chore: release vX.Y.Z`**:
   - The exact PR title ensures GitHub squash-merge creates `chore: release vX.Y.Z (#NNN)`, which triggers `release.yml`.
   ```bash
   git commit -am "chore: release vX.Y.Z"
   git push -u origin chore/release-vX.Y.Z
   gh pr create --base main --head chore/release-vX.Y.Z \
     --title "chore: release vX.Y.Z" \
     --body "Release Vesper vX.Y.Z."
   ```

---

## Phase 3 — CI & macOS DMG Gate

1. **Wait for all checks on the release PR**:
   ```bash
   gh pr checks <pr#> --watch --interval 15
   ```
   - Required `PR Checks`:
     - `Build & Type Check`
     - `Backend Unit Tests (pytest)`
     - `Playwright E2E`
   - Smoke test workflow:
     - `macOS Test DMG / Build & Smoke-Test macOS DMG` (if cancelled/timed out in runner queue, re-run and verify before merging).
2. **STOP and request explicit user confirmation** before merging PR `#<pr#>`.

---

## Phase 4 — Cut Release (Auto-Triggered on Squash-Merge)

1. **Squash-merge the approved release PR and update local `main`**:
   ```bash
   git checkout main
   gh pr merge <pr#> --squash --delete-branch
   git fetch origin && git merge --ff-only origin/main
   ```
2. **Confirm `.github/workflows/release.yml` auto-triggered** on the `chore: release vX.Y.Z (#NNN)` push to `main`:
   ```bash
   gh run list --workflow release.yml --limit 3
   gh run watch <run-id> --interval 15 --exit-status
   ```
   Expected jobs completing with `success`:
   - `Determine release` (`should_release=true`)
   - `Create Tag` (creates `vX.Y.Z` via GitHub REST API)
   - `Build (Windows)`
   - `Build (macOS)`
   - `Build (Linux)`
   - `Publish Release`

---

## Phase 5 — Post-Release Verification

1. **Verify published GitHub Release `vX.Y.Z` and all platform assets**:
   ```bash
   gh release view vX.Y.Z --json tagName,name,url,assets \
     --jq '{tagName, name, url, assets: [.assets[] | {name, size}]}'
   ```
   Expected assets:
   - Windows: `Vesper_X.Y.Z_x64-setup.exe` (+ `.sig`), `Vesper_X.Y.Z_x64_en-US.msi` (+ `.sig`)
   - macOS: `Vesper_X.Y.Z_aarch64.dmg`, `Vesper.app.tar.gz` (+ `.sig`)
   - Linux: `Vesper_X.Y.Z_amd64.deb`, `Vesper-X.Y.Z-1.x86_64.rpm`
   - Updater manifest: `latest.json`
2. **Verify live updater manifest `latest.json`**:
   ```bash
   curl -sfL https://github.com/contextuai/vesper/releases/latest/download/latest.json | python3 -m json.tool
   ```
   Confirm `"version": "X.Y.Z"`, recent `"pub_date"`, and valid signed URLs (`windows-x86_64`, `darwin-aarch64`) matching uploaded assets.
3. **Verify live OTA Living Model Catalog** (if updated for the release):
   ```bash
   curl -sf https://contextuai.github.io/vesper/models.json | head -n 40
   ```

---

## Phase 6 — Narrated Release Walkthrough Video (Audio + Live UI Navigation)

Every production release includes a narrated `1440×900` H.264/AAC walkthrough video highlighting what shipped in `vX.Y.Z` alongside live sidebar/route navigation across Vesper.

- **Deliverable path**: `docs/video-guides/vesper-vX.Y.Z-release-tour.mp4`
  *(Gitignored under `docs/video-guides/` so binary video files never bloat git history.)*
- **Scratch workspace**: keep all helper scripts, scratch Python venv, audio clips, raw WebM recording, and QA keyframes outside the repo (e.g., `/tmp/vesper-release-video` or conversation `scratch/release-video/`).

### 6.1 Storyboard (5–6 Chapters, ~90–135s)
1. **Intro Splash (`01 / 06`)**: Branded Vesper Emerald card (`Release vX.Y.Z · Apache-2.0`) summarizing 4 release highlights.
2. **New Release Features (`02 / 06` – `04 / 06`)**: Live interactive UI demonstrations of the exact features added in `vX.Y.Z` (e.g., Model Hub Provider Filter, catalog badges/filters, Custom HF URL paste & quant picker, etc.).
3. **Core Workstation Tour (`05 / 06`)**: Sidebar navigation across **Chat** (Chat Projects, `#tags`, `tok/s`), **Local Docs** (Hybrid RAG), and **Tools & MCP** (Allow/Block tool governance).
4. **Privacy, Memory & Outro (`06 / 06`)**: **Memory**, **Settings → Developer** (`/v1` local server) + **Privacy Shield** (`0 External`), ending with a branded Download Outro card (`github.com/contextuai/vesper/releases/tag/vX.Y.Z`).

### 6.2 Synthesize Voiceover Clips (`edge-tts` + `imageio-ffmpeg`)
1. Create an isolated scratch Python venv and install `edge-tts` and `imageio-ffmpeg` (which bundles a static `ffmpeg` binary).
2. Generate per-scene MP3 narration using neural voice `en-US-AndrewMultilingualNeural` (`rate="+3%"`), with retry/backoff and skip-existing resume so transient WebSocket drops recover cleanly.
3. Measure exact duration in milliseconds for each MP3 via `ffmpeg -i <clip>` stderr parsing and write `audio_manifest.json`.

### 6.3 Record Live UI Navigation with Playwright
1. Start the Vite dev server on `127.0.0.1:1420`:
   ```bash
   cd frontend && npm run dev -- --port 1420 --host 127.0.0.1
   ```
2. Launch headless Chromium (`playwright-core`, `1440×900`, `colorScheme: "dark"`, `recordVideo` enabled).
   - *Linux tip*: if `playwright install ffmpeg` is unsupported on the host distro, set `PLAYWRIGHT_BROWSERS_PATH` to a scratch folder and symlink `ffmpeg-1011/ffmpeg-linux` to `imageio_ffmpeg.get_ffmpeg_exe()`.
3. Seed `localStorage` via `context.addInitScript`:
   - `contextuai-solo-wizard = JSON.stringify({ completed: true })`
   - `theme = "dark"` (plus `document.documentElement.classList.add("dark")`)
   - `sidebar-collapsed = "false"`
4. Intercept `http://127.0.0.1:18741/**` via `context.route(...)` (handling `OPTIONS` preflight with `204` and returning `Access-Control-Allow-Origin: *` headers) with rich, deterministic JSON fixtures matching the frontend's TypeScript types so every route renders immediately with zero spinners or network errors.
5. Inject a Director overlay (`window.__vesperDirector`) providing:
   - Smooth emerald cursor transitions + expanding click ripples on interactions.
   - Floating bottom-center chapter pill (`01 / 06 ...`).
   - Fullscreen dark frosted-emerald Intro & Outro cards.
6. Record exact `start_ms` offsets relative to recording start into `timeline.json`, holding each scene for `audio_duration_ms + 500ms`.
7. Close context/browser and **stop the temporary Vite dev server** immediately after recording.

### 6.4 Mux Synced Audio + Video into MP4
Using `imageio-ffmpeg`'s `ffmpeg` binary and `timeline.json`:
- Delay each scene MP3 with `adelay=<start_ms>|<start_ms>,aresample=48000`.
- Mix tracks with `amix=inputs=<N>:duration=longest:dropout_transition=0:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=11`.
- Encode video at `30 fps`, `libx264` (`-preset medium -crf 20 -pix_fmt yuv420p -movflags +faststart`) and audio `aac -b:a 192k -ar 48000` into `docs/video-guides/vesper-vX.Y.Z-release-tour.mp4`.

### 6.5 Visual & Media QA
1. Inspect stream metadata (`ffmpeg -i docs/video-guides/vesper-vX.Y.Z-release-tour.mp4`) to confirm `1440x900`, `30 fps`, H.264 + AAC 48 kHz, and expected duration.
2. Extract 1 keyframe per scene (`ffmpeg -ss <sec> -i ... -vframes 1`) and visually inspect every frame to confirm dark-mode styling, clean layout, accurate release data, and zero stuck loaders or error states.
3. Confirm `git status --short` is completely clean.

---

## End-to-End Release Checklist

- [ ] Audit `git log --oneline <prev-tag>..origin/main` and land all release-scoped PRs
- [ ] Confirm `sync-model-catalog.yml` succeeded and live `models.json` is healthy (if catalog changed)
- [ ] Branch `chore/release-vX.Y.Z` from updated `origin/main` (strict `^\d+\.\d+\.\d+(-\d+)?$`)
- [ ] Bump all 3 version files (`frontend/package.json`, `frontend/src-tauri/tauri.conf.json`, `frontend/src-tauri/Cargo.toml`) — no lockfile edits
- [ ] Open PR titled **exact** `chore: release vX.Y.Z`
- [ ] Pass `PR Checks` (`Build & Type Check`, `Backend Unit Tests`, `Playwright E2E`) + `macOS Test DMG`
- [ ] Obtain explicit user confirmation, then squash-merge (`gh pr merge <pr#> --squash --delete-branch`)
- [ ] Watch auto-triggered `release.yml` run to `success` (do not manually tag/dispatch)
- [ ] Verify GitHub Release `vX.Y.Z` assets + live `latest.json`
- [ ] Produce and QA-verify `docs/video-guides/vesper-vX.Y.Z-release-tour.mp4`
