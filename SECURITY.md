# Security Policy

## Reporting a vulnerability

**Please don't open a public issue for a security problem.**

Report it privately through GitHub's private vulnerability reporting: go to the repository's
**Security** tab and choose **Report a vulnerability**
(<https://github.com/contextuai/vesper/security/advisories/new>). If that isn't possible, use
the contact address on the [ContextuAI website](https://contextuai.com).

Please include:

- what the problem is and what an attacker could do with it;
- steps to reproduce, or a proof of concept;
- the Vesper version (**Settings → About** or the installer filename) and OS/platform;
- relevant logs or error output, **with API keys and secrets removed**.

We aim to acknowledge a report within a few days, keep you updated while we work on a fix, and
credit you in the advisory unless you'd rather stay anonymous. Please give us a reasonable time
to release a fix before disclosing the issue publicly.

## Supported versions

Only the **latest release** gets security fixes. Pre-releases (`vX.Y.Z-N`) are superseded by the
next release.

| Version | Supported |
|---|---|
| Latest release | Yes |
| Anything older | No |

## Scope

Vesper runs local GGUF models, indexes local folders, executes MCP tools, and exposes a local
OpenAI-compatible `/v1` endpoint, so we especially want to hear about problems in these areas:

- **Airplane Lock & Egress Guard (`backend/services/net_guard.py`).** Any bypass allowing
  non-loopback outbound network requests while Airplane Lock is enabled.
- **On-Device Local DLP (`backend/services/dlp_service.py`).** Bypasses or leaks where configured
  DLP rules fail to redact sensitive PII or secrets before outbound provider calls.
- **Sidecar IPC & `/v1` Local Server (`backend/app.py`, `backend/routers/openai_compat.py`).**
  Unauthorized access to sidecar APIs or unsafe handling of local authentication tokens.
- **GGUF Integrity & Enterprise Policy (`backend/services/enterprise_policy.py`).** Bypasses of
  SHA-256 verification, Exclusive Catalog Mode, or admin-locked policy overrides.
- **Desktop Packaging & Installers (`frontend/src-tauri/`).** Unsafe file permissions in
  `~/.contextuai-solo/`, path traversal in folder RAG / document ingestion, or installer issues.

Out of scope: vulnerabilities in third-party MCP servers or upstream cloud LLM APIs (report those
upstream), attacks requiring an attacker who already has local code execution as your OS user,
and missing OS code-signing warnings on self-signed/unsigned community builds.
