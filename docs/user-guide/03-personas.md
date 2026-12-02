# Tools & MCP (Connectors)

**Tools & MCP** (`/personas`) lets you connect and govern Model Context Protocol (MCP) servers, REST APIs, Agent-to-Agent (A2A) endpoints, OpenAPI specs, GraphQL APIs, SQL warehouses/databases, web search, and custom instruction assistants — with fine-grained **Allow / Block** tool and HTTP method governance enforced at runtime.

![Tools & MCP](../screenshots/004-Personas.png)

![Connectors Multi-Auth & Allow/Block Governance Demo](../gif-connectors-governance.gif)

---

## Getting Started

1. Navigate to **Tools & MCP** from the sidebar.
2. Pick a 1-click quick-start preset (**Local Filesystem MCP**, **Git / Repo MCP**, **Web Search & Grounding**, **REST API Endpoint**) or click **+ Add MCP / Connector**.
3. Configure authentication, click **Test Connection** to discover available tools or HTTP methods, toggle **Allowed / Blocked** policies, and save.
4. Select your connector from the **Connector** dropdown in **Chat**.

## Supported Connector Types

| Type | What it does |
|------|-------------|
| **MCP Server** | Connects to `stdio`, `sse`, or `streamable-http` Model Context Protocol servers with full post-test tool discovery & Allow/Block controls |
| **API Endpoint** | Connects to REST APIs and webhooks with expanded auth modes and per-method (`GET`, `HEAD`, `OPTIONS`, `POST`, `PUT`, `PATCH`, `DELETE`) governance |
| **A2A Agent** | Connects to external Agent-to-Agent (A2A) endpoints via Agent Card discovery (`/.well-known/agent.json`) |
| **OpenAPI Spec** | Imports Swagger/OpenAPI JSON/YAML specs and exposes discovered endpoints as governed operations |
| **GraphQL Endpoint** | Introspects GraphQL schemas and queries/mutates with policy controls |
| **Snowflake** | Connects to Snowflake SQL REST API v2 with OAuth2, Key-Pair JWT, PAT, or basic auth |
| **PostgreSQL / MySQL / MSSQL** | Connects directly to SQL databases with SSL/TLS and IAM/password options |
| **Web Search** | Searches the web and grounds responses via DuckDuckGo, SearXNG, Tavily, Brave, Serper, or Perplexity |
| **Custom Assistant** | Custom instructions, expertise, and behavior prompts |

## Creating a Connector

The creation modal has 2 steps:

![Create Connector & Allow/Block Governance](../screenshots/005-CreatePersona.png)

### Step 1: Choose a Type

- Browse the connector type grid or search by name.
- Click any connector type card to configure its credentials and governance rules.

### Step 2: Configure Auth, Test Connection & Govern Capabilities

- **Name** (required) & **Description** — Give your connector a clear label and summary.
- **Authentication & Configuration** — Select the appropriate auth method for your target:
  - **API Endpoint / OpenAPI / GraphQL / A2A**: `none`, `api_key`, `bearer`, `basic`, `oauth2`, `custom_headers`, `mtls`
  - **MCP Server**: `stdio`, `sse`, or `streamable-http` with optional Bearer, API Key, OAuth2, custom headers, or env vars JSON
  - **Snowflake SQL REST v2**: Key-Pair JWT, OAuth2 Client Credentials, Programmatic Access Token (PAT), or Basic
  - **PostgreSQL / MySQL / MSSQL**: Standard credentials with SSL/TLS modes
  - **Web Search**: Provider selection + API key when required
- **Test Connection & Live Discovery**:
  - Click **Test Connection** to verify reachability/auth and automatically discover MCP tools, A2A skills, OpenAPI operations, GraphQL types, or supported HTTP methods (`GET`, `POST`, `PUT`, `PATCH`, `DELETE`).
- **Allow / Block Governance for Model Usage**:
  - Toggle individual discovered tools/operations or HTTP methods between **Allowed** and **Blocked**, or apply quick presets (**Read-Only**, **Allow All**, **Block All**).
  - Blocked tools are hidden from the model and rejected at execution time; blocked HTTP methods are rejected by runtime URL/API guards.
- **System Prompt** — Optional instructions shaping how the AI uses this connector.

Click **Create** (or **Save Changes**) to save.

## Managing Connectors

- **Filter by Type:** Use the pill bar (**`All`**, **`MCP`**, **`API & Specs`**, **`Agents`**, **`Data`**, **`Web`**) and search box to find connectors quickly.
- **Edit / Delete:** Hover over a connector card to edit configuration and governance policies or delete it.

## Tips

- **Start with Read-Only / Read-first governance:** Test your connection first, inspect all discovered tools, and keep destructive (`DELETE` / `delete_*` / write) capabilities **Blocked** unless a workflow explicitly needs them.
- **Verify auth before chatting:** Running **Test Connection** catches bad tokens, scopes, or URLs before you attach the connector in Chat.
