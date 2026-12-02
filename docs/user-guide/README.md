# Vesper — User Guide

Welcome to **Vesper** (by ContextuAI), your private, local-first, Apache-2.0 open-source desktop AI workstation.

## Core Modules (`Vesper Core`)

| # | Module | What it does |
|---|--------|-------------|
| 1 | [Chat](01-chat.md) | Stream conversations with **Chat Projects & `#tags`**, **live & persisted `tok/s` metrics**, file attachments with Smart Context Bypass, and a built-in **Memory & Recall** drawer |
| 2 | Local Docs (`/knowledge`) | Upload files or map local folders for hybrid BM25 + vector RAG with clickable `[1]`, `[2]` citations |
| 3 | [Models](02-model-hub.md) | Hardware-aware GGUF model downloads, GPU acceleration, and BYOK cloud AI providers |
| 4 | [Tools & MCP](03-personas.md) | Connect MCP servers, REST APIs, A2A agents, OpenAPI/GraphQL specs, SQL databases, and web search with multi-auth and Allow/Block governance |
| 5 | Memory (`/memory`) | Inspect, search, pin, and manage durable facts stored locally in SQLite |
| 6 | [Settings](09-settings.md) | AI providers, Brand Voice, Appearance, Data & Export, **Security & Audit** (Local DLP, SQLite Audit Log, ABOM Export, Enterprise Policy), **Developer** (`/v1` server), and **About** |
| 7 | [IDE & OpenAI `/v1` Server](10-openai-endpoint.md) | Use Vesper as the local model backend for Cursor, Continue.dev, Cline, Aider, or Zed |

## Quick Start

1. **Open Vesper** — No account or login required.
2. **Download a local model or add an API key** — Open **Models** to download a GGUF model matched to your RAM/VRAM, or visit **Settings → AI Providers** for cloud BYOK.
3. **Start chatting** — Head to **Chat**, pick a model, attach files or connect **Local Docs**, and send your first message.
4. **Connect tools** — Open **Tools & MCP** to attach local filesystem, Git, or custom MCP servers.

## Where is my data stored?

All user data stays on your machine:

- **Database:** `~/.contextuai-solo/data/contextuai.db` (SQLite)
- **Local models:** `~/.contextuai-solo/models/` (GGUF files)
- **Exports:** Downloaded to your default Downloads folder (including JSON backups, JSON/CSV audit logs, and ABOM snapshots)

## Screenshots

Screenshots referenced in these guides are located in [`docs/screenshots/`](../screenshots/).

| Screenshot | Module |
|-----------|--------|
| ![Chat](../screenshots/001-dashboard-chat.png) | Chat (`tok/s` & Tags) |
| ![Chat Projects](../screenshots/006-ChatProjects.png) | Chat Projects Popover |
| ![Local Docs](../screenshots/007-LocalDocs.png) | Local Docs & RAG |
| ![Model Hub](../screenshots/002-ModelHub-Selection.png) | Model Hub |
| ![Models Installed](../screenshots/003-ModelsInstalled.png) | Model Hub (Installed) |
| ![Tools & MCP](../screenshots/004-Personas.png) | Tools & MCP |
| ![Add Connector Governance](../screenshots/005-CreatePersona.png) | Connector Governance |
| ![Memory](../screenshots/008-Memory.png) | Memory |
| ![Settings](../screenshots/014-Settings.png) | Settings (Security & Audit) |
