# Changelog

All notable changes to **Vesper** (`contextuai/vesper`) are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Pre-releases are tagged
`vX.Y.Z-N`.

## [Unreleased]

## [1.3.0] - 2026-12-01

### Added

- **Chat Projects (Workspaces) & `#tags`:** Organize chats into color-coded projects (`backend/routers/chat_projects.py`, `backend/repositories/project_repository.py`) with an inline header **Add to Project / Create & Assign** popover, `#tag` management, and sidebar filtering/reassignment across sessions.
- **Live & Persisted Chat `tok/s` Metrics:** Display live estimated speed (`~tok/s`) while streaming and exact engine-reported `tokens_per_second`, output token count, and TTFT (`llama-server` timings and Ollama eval timings, or measured wall-clock fallback) persisted per assistant message across Local GGUF, Ollama, Cloud Dispatcher, and Bedrock paths.
- **Enhanced Tools & MCP Connector Governance:** Expanded authentication modes (`connector_auth.py` — API Key, Bearer, Basic, OAuth2, Key-Pair JWT, PAT, mTLS, custom headers), post-test live discovery of MCP tools and HTTP methods (`GET`/`HEAD`/`OPTIONS`/`POST`/`PUT`/`PATCH`/`DELETE`), runtime-enforced **Allowed / Blocked** policies, and new **A2A Agent**, **OpenAPI Spec**, and **GraphQL Endpoint** connector types.

### Changed

- **Streamlined Connector Modal:** Removed legacy `Category` selector and retired `file_operations` connector type in favor of type-specific auth fields and MCP Quick-Start templates.
- **Pure Apache-2.0 Open-Source Core (`v1.3.0` Wave 2):** Relicense Vesper under the verbatim
  [Apache License, Version 2.0](LICENSE) (removing the Commons Clause and Enterprise Use
  Restriction) and add a root [`NOTICE`](NOTICE) file.
- **Focused Vesper Core UI:** Streamlined the frontend and navigation to Vesper Core (**Chat**,
  **Local Docs**, **Models**, **Tools & MCP**, **Memory**, **Settings**, plus `/server` and
  `/wizard`), removing the dual-edition switcher, Advanced Mode toggle, and Pro Pack surfaces
  (Agents, Crews, Blueprints, Workspace, Automations, Approvals, and Coder mode).
- **Community Hygiene:** Added GitHub issue templates, pull request template, Dependabot config,
  [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), [`SECURITY.md`](SECURITY.md), and this changelog.

## [1.2.0] - 2026-11-23

### Added

- **Hybrid BM25 + Vector RAG & Folder Sync (`Local Docs`):** Map local folders with scheduled
  auto-sync (`manual` / `1h` / `6h` / `24h`), large-folder guardrails, and Smart Context Bypass
  for dropped chat files that fit in `n_ctx`.
- **On-Device Local DLP (`backend/services/dlp_service.py`):** Pre-flight regex and entity
  redaction for secrets, emails, SSNs, and custom organization patterns before prompts leave the
  machine.
- **SQLite Audit Log & 1-Click ABOM Export:** Tamper-evident local audit trail with JSON/CSV
  compliance exports and AI Bill of Materials (ABOM) snapshots including GGUF SHA-256 digests.
- **Enterprise Policy & Catalog Override:** Admin policy file (`policy.json`), environment
  overrides, Exclusive Catalog Mode, and enforced GGUF SHA-256 verification.
- **Local OpenAI-Compatible `/v1` Server & Inspector:** `/v1/models`, `/v1/chat/completions`,
  and `/v1/completions` for Cursor, Continue.dev, Cline, Aider, Zed, and Hey Spark.
- **Living Model Catalog OTA Discovery:** Daily GitHub Pages catalog feed with hardware-aware fit
  scoring.

### Changed

- Simplified default navigation to the core Vesper workstation tabs.
- Retired legacy `/connections` (**Distributions**), social publishing pollers, and legacy SQL
  warehouse connectors.

## [1.1.1] - 2026-11-18

### Fixed

- Branded Tauri `productName` and release artifacts consistently as **Vesper** across Windows,
  macOS, and Linux installers.

## [1.1.0] - 2026-11-17

### Added

- **Vesper Rebrand & Sovereign Local AI Workstation:** Introduced the Vesper identity, Emerald
  brand theme, Privacy Shield egress ledger with Airplane Lock, and hardware-aware local GGUF
  model management.

[Unreleased]: https://github.com/contextuai/vesper/compare/v1.3.0...HEAD
[1.3.0]: https://github.com/contextuai/vesper/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/contextuai/vesper/releases/tag/v1.2.0
[1.1.1]: https://github.com/contextuai/vesper/releases/tag/v1.1.1
[1.1.0]: https://github.com/contextuai/vesper/releases/tag/v1.1.0
