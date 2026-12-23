"""
ContextuAI Solo — Standalone Desktop Application

Lightweight FastAPI backend for the ContextuAI Solo desktop app.
Uses SQLite for storage and APScheduler for background tasks.
"""

import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import hmac
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from services.ssl_bootstrap import configure_ssl_certificates

configure_ssl_certificates()

import database
from database_factory import get_database_adapter, close_database_adapter
from scheduler_factory import get_scheduler_adapter, stop_scheduler_adapter
from adapters.motor_compat import DatabaseProxy

# ---------------------------------------------------------------------------
# Router imports (Vesper core subset)
# ---------------------------------------------------------------------------
from routers.personas import router as personas_router
from routers.persona_types import router as persona_types_router
from routers.chat_sessions import router as chat_sessions_router
from routers.chat_projects import router as chat_projects_router
from routers.chat_messages import router as chat_messages_router
from routers.ai_chat import router as ai_chat_router
from routers.tools import router as tools_router
from routers.files import router as files_router
from routers.analytics import router as analytics_router
from routers.models import router as models_router
from routers.local_models import router as local_models_router
from routers.openai_compat import router as openai_compat_router
from routers.knowledge_base import router as knowledge_base_router
from routers.personal_docs import router as personal_docs_router
from routers.memory import router as memory_router
from routers.cloud_providers import router as cloud_providers_router
from routers.privacy import router as privacy_router
from routers.dlp import router as dlp_router
from routers.audit import router as audit_router
from routers.enterprise import router as enterprise_router
from routers.tool_approvals import router as tool_approvals_router
from routers.automations import router as automations_router
from routers.coding import router as coding_router
import settings as app_settings

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
APP_START_TIME = time.time()

app = FastAPI(title="ContextuAI Solo")

ALLOWED_CORS_ORIGINS = [
    "http://tauri.localhost",
    "https://tauri.localhost",
    "tauri://localhost",
    "http://localhost:1420",
    "http://127.0.0.1:1420",
    "http://localhost:3000",
]

# CORS — locked down to Tauri webview + local Vite dev server origins (SPEC-01)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_PUBLIC_PATHS = {
    "/",
    "/health",
    "/api/v1/health",
    "/docs",
    "/openapi.json",
}


@app.middleware("http")
async def sidecar_token_middleware(request: Request, call_next):
    """Enforce optional /v1/* Bearer auth and /api/v1/* sidecar token."""
    if request.method == "OPTIONS":
        return await call_next(request)

    path = request.url.path
    if path in _PUBLIC_PATHS:
        return await call_next(request)

    if path.startswith("/v1/"):
        from routers.local_models import get_v1_auth_config
        from services.internal_v1_auth import is_valid_internal_v1_token

        auth_header = (request.headers.get("Authorization") or "").strip()
        provided = (
            auth_header[7:].strip()
            if auth_header.lower().startswith("bearer ")
            else ""
        )
        if provided and is_valid_internal_v1_token(provided):
            request.state.vesper_internal_client = True
            return await call_next(request)

        v1_auth = get_v1_auth_config()
        if v1_auth.get("require_auth") and v1_auth.get("api_key"):
            if not provided or not hmac.compare_digest(provided, str(v1_auth["api_key"])):
                return JSONResponse(
                    status_code=401,
                    content={
                        "error": {
                            "message": "Invalid or missing Bearer token",
                            "type": "authentication_error",
                        }
                    },
                )
        return await call_next(request)

    expected_token = (os.getenv("CONTEXTUAI_SIDECAR_TOKEN") or "").strip()
    if not expected_token:
        return await call_next(request)

    if path.startswith("/api/v1/"):
        provided = (request.headers.get("X-ContextuAI-Token") or "").strip()
        if not provided:
            auth_header = (request.headers.get("Authorization") or "").strip()
            if auth_header.lower().startswith("bearer "):
                provided = auth_header[7:].strip()

        if not provided or not hmac.compare_digest(provided, expected_token):
            return JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized: invalid or missing sidecar token"},
            )

    return await call_next(request)

# No rate-limiting middleware — single user
# No CORS debug middleware — not needed

# ---------------------------------------------------------------------------
# Register routers
# ---------------------------------------------------------------------------
app.include_router(personas_router)
app.include_router(persona_types_router)
app.include_router(chat_sessions_router)
app.include_router(chat_projects_router)
app.include_router(chat_messages_router)
app.include_router(ai_chat_router)
app.include_router(tools_router)
app.include_router(files_router)
app.include_router(analytics_router)
app.include_router(models_router)
app.include_router(local_models_router)
app.include_router(openai_compat_router)
app.include_router(knowledge_base_router)
app.include_router(personal_docs_router)
app.include_router(memory_router)
app.include_router(cloud_providers_router)
app.include_router(privacy_router)
app.include_router(dlp_router)
app.include_router(audit_router)
app.include_router(enterprise_router)
app.include_router(tool_approvals_router)
app.include_router(automations_router)
app.include_router(coding_router)


# ---------------------------------------------------------------------------
# Default persona types for desktop mode
# ---------------------------------------------------------------------------
_DEFAULT_PERSONA_TYPES = [
    {
        "id": "generic", "name": "Nexus Agent", "description": "Craft a custom AI persona with unique expertise, personality, and capabilities",
        "category": "general", "icon": "🤖", "enabled": True, "status": "active",
        "credentialFields": [
            {"name": "system_instructions", "label": "System Instructions", "placeholder": "You are an expert auditor specializing in financial compliance...", "type": "textarea", "required": True},
            {"name": "expertise_area", "label": "Expertise Area", "placeholder": "e.g., Financial auditing, UX design, Legal compliance", "type": "text", "required": False},
            {"name": "tone", "label": "Response Tone", "type": "select", "required": False, "options": ["Professional", "Casual", "Friendly", "Formal", "Technical"]},
            {"name": "response_style", "label": "Response Style", "type": "select", "required": False, "options": ["Concise", "Detailed", "Balanced"]},
            {"name": "language", "label": "Response Language", "placeholder": "e.g., English, Spanish, French (default: English)", "type": "text", "required": False},
        ],
    },
    {
        "id": "web_search", "name": "Web Search", "description": "Search the live web using Tavily, Brave, Exa, SearXNG, or DuckDuckGo",
        "category": "utilities", "icon": "🔍", "enabled": True, "status": "active",
        "credentialFields": [
            {"name": "provider", "label": "Search Provider", "type": "select", "required": True, "options": ["tavily", "brave", "exa", "searxng", "duckduckgo"]},
            {"name": "api_key", "label": "Provider API Key", "placeholder": "API key (not needed for DuckDuckGo or public SearXNG)", "type": "password", "required": False},
            {"name": "searxng_url", "label": "SearXNG Instance URL", "placeholder": "https://search.example.com", "type": "url", "required": False},
            {"name": "maxResults", "label": "Max Search Results", "placeholder": "10", "type": "number", "required": False},
        ],
    },
    {
        "id": "postgresql", "name": "PostgreSQL", "description": "PostgreSQL relational database",
        "category": "data_analytics", "icon": "🐘", "enabled": True, "status": "active",
        "credentialFields": [
            {"name": "auth_type", "label": "Authentication Method", "type": "select", "required": True, "options": ["password", "connection_uri", "ssl_cert", "aws_rds_iam"]},
            {"name": "connection_uri", "label": "Connection URI", "placeholder": "postgresql://user:pass@host:5432/mydb?sslmode=require", "type": "password", "required": False},
            {"name": "host", "label": "Host", "placeholder": "localhost", "type": "text", "required": False},
            {"name": "port", "label": "Port", "placeholder": "5432", "type": "number", "required": False},
            {"name": "database", "label": "Database", "placeholder": "mydb", "type": "text", "required": False},
            {"name": "username", "label": "Username", "type": "text", "required": False},
            {"name": "password", "label": "Password", "type": "password", "required": False},
            {"name": "ssl_mode", "label": "SSL Mode", "type": "select", "required": False, "options": ["disable", "require", "verify-ca", "verify-full"]},
            {"name": "ssl_ca_cert", "label": "SSL CA Certificate (PEM)", "placeholder": "-----BEGIN CERTIFICATE-----", "type": "textarea", "required": False},
            {"name": "ssl_client_cert", "label": "Client Certificate (PEM)", "placeholder": "-----BEGIN CERTIFICATE-----", "type": "textarea", "required": False},
            {"name": "ssl_client_key", "label": "Client Private Key (PEM)", "placeholder": "-----BEGIN PRIVATE KEY-----", "type": "textarea", "required": False},
            {"name": "aws_region", "label": "AWS Region", "placeholder": "us-east-1", "type": "text", "required": False},
            {"name": "aws_access_key_id", "label": "AWS Access Key ID", "type": "text", "required": False},
            {"name": "aws_secret_access_key", "label": "AWS Secret Access Key", "type": "password", "required": False},
        ],
    },
    {
        "id": "mysql", "name": "MySQL", "description": "MySQL relational database",
        "category": "data_analytics", "icon": "🐬", "enabled": True, "status": "active",
        "credentialFields": [
            {"name": "auth_type", "label": "Authentication Method", "type": "select", "required": True, "options": ["password", "connection_uri", "ssl_cert", "aws_rds_iam"]},
            {"name": "connection_uri", "label": "Connection URI", "placeholder": "mysql://user:pass@host:3306/mydb", "type": "password", "required": False},
            {"name": "host", "label": "Host", "placeholder": "localhost", "type": "text", "required": False},
            {"name": "port", "label": "Port", "placeholder": "3306", "type": "number", "required": False},
            {"name": "database", "label": "Database", "placeholder": "mydb", "type": "text", "required": False},
            {"name": "username", "label": "Username", "type": "text", "required": False},
            {"name": "password", "label": "Password", "type": "password", "required": False},
            {"name": "ssl_mode", "label": "SSL Mode", "type": "select", "required": False, "options": ["disable", "require", "verify-ca", "verify-full"]},
            {"name": "ssl_ca_cert", "label": "SSL CA Certificate (PEM)", "placeholder": "-----BEGIN CERTIFICATE-----", "type": "textarea", "required": False},
            {"name": "ssl_client_cert", "label": "Client Certificate (PEM)", "placeholder": "-----BEGIN CERTIFICATE-----", "type": "textarea", "required": False},
            {"name": "ssl_client_key", "label": "Client Private Key (PEM)", "placeholder": "-----BEGIN PRIVATE KEY-----", "type": "textarea", "required": False},
            {"name": "aws_region", "label": "AWS Region", "placeholder": "us-east-1", "type": "text", "required": False},
            {"name": "aws_access_key_id", "label": "AWS Access Key ID", "type": "text", "required": False},
            {"name": "aws_secret_access_key", "label": "AWS Secret Access Key", "type": "password", "required": False},
        ],
    },
    {
        "id": "mssql", "name": "Microsoft SQL Server", "description": "Microsoft SQL Server database",
        "category": "data_analytics", "icon": "🗄️", "enabled": True, "status": "active",
        "credentialFields": [
            {"name": "auth_type", "label": "Authentication Method", "type": "select", "required": True, "options": ["password", "connection_uri", "azure_entra_id"]},
            {"name": "connection_uri", "label": "Connection String / URI", "placeholder": "mssql://user:pass@server:1433/mydb", "type": "password", "required": False},
            {"name": "server", "label": "Server", "placeholder": "localhost", "type": "text", "required": False},
            {"name": "port", "label": "Port", "placeholder": "1433", "type": "number", "required": False},
            {"name": "database", "label": "Database", "type": "text", "required": False},
            {"name": "username", "label": "Username", "type": "text", "required": False},
            {"name": "password", "label": "Password", "type": "password", "required": False},
            {"name": "tenant_id", "label": "Azure Tenant ID", "placeholder": "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx", "type": "text", "required": False},
            {"name": "client_id", "label": "Azure Client ID", "type": "text", "required": False},
            {"name": "client_secret", "label": "Azure Client Secret", "type": "password", "required": False},
            {"name": "encrypt", "label": "Encrypt Connection", "type": "boolean", "required": False},
        ],
    },
    {
        "id": "snowflake", "name": "Snowflake", "description": "Snowflake cloud data warehouse via SQL REST API v2",
        "category": "data_analytics", "icon": "❄️", "enabled": True, "status": "active",
        "credentialFields": [
            {"name": "account", "label": "Account", "placeholder": "xy12345.us-east-1", "type": "text", "required": True},
            {"name": "auth_type", "label": "Authentication Method", "type": "select", "required": True, "options": ["pat", "key_pair", "oauth2", "password_mfa"]},
            {"name": "pat_token", "label": "Programmatic Access Token (PAT)", "placeholder": "Snowflake PAT secret", "type": "password", "required": False},
            {"name": "username", "label": "Username", "type": "text", "required": False},
            {"name": "private_key_pem", "label": "RSA Private Key (PEM)", "placeholder": "-----BEGIN PRIVATE KEY-----", "type": "textarea", "required": False},
            {"name": "private_key_passphrase", "label": "Private Key Passphrase", "placeholder": "Optional passphrase", "type": "password", "required": False},
            {"name": "oauth_token_url", "label": "OAuth Token URL", "placeholder": "https://login.microsoftonline.com/.../oauth2/v2.0/token", "type": "url", "required": False},
            {"name": "oauth_client_id", "label": "OAuth Client ID", "type": "text", "required": False},
            {"name": "oauth_client_secret", "label": "OAuth Client Secret", "type": "password", "required": False},
            {"name": "oauth_access_token", "label": "OAuth Access Token (Optional Direct)", "placeholder": "Direct OAuth bearer token", "type": "password", "required": False},
            {"name": "oauth_scope", "label": "OAuth Scope", "placeholder": "session:role:ANALYST", "type": "text", "required": False},
            {"name": "password", "label": "Password", "type": "password", "required": False},
            {"name": "mfa_passcode", "label": "MFA Passcode", "placeholder": "6-digit TOTP code", "type": "text", "required": False},
            {"name": "warehouse", "label": "Warehouse", "placeholder": "COMPUTE_WH", "type": "text", "required": False},
            {"name": "database", "label": "Database", "type": "text", "required": False},
            {"name": "schema", "label": "Schema", "placeholder": "PUBLIC", "type": "text", "required": False},
            {"name": "role", "label": "Role", "placeholder": "ACCOUNTADMIN", "type": "text", "required": False},
        ],
    },
    {
        "id": "mcp", "name": "MCP Server", "description": "Connect to Model Context Protocol servers (stdio, SSE, Streamable HTTP) for tools and resources",
        "category": "integration", "icon": "🔗", "enabled": True, "status": "active",
        "credentialFields": [
            {"name": "transport", "label": "Transport", "type": "select", "required": False, "options": ["stdio", "sse", "streamable-http"]},
            {"name": "command", "label": "Command (stdio)", "placeholder": "npx", "type": "text", "required": False},
            {"name": "args", "label": "Arguments (stdio)", "placeholder": "-y @modelcontextprotocol/server-filesystem ./", "type": "text", "required": False},
            {"name": "server_url", "label": "Command Line / Server URL", "placeholder": "npx -y @modelcontextprotocol/server-filesystem ./", "type": "text", "required": False},
            {"name": "env", "label": "Environment Variables (JSON)", "placeholder": '{"API_KEY": "..."}', "type": "textarea", "required": False},
            {"name": "endpoint_url", "label": "Endpoint URL (SSE / Streamable HTTP)", "placeholder": "http://127.0.0.1:3000/sse", "type": "url", "required": False},
            {"name": "auth_type", "label": "Authentication Method", "type": "select", "required": False, "options": ["none", "bearer", "api_key", "basic", "oauth2", "custom_headers"]},
            {"name": "bearer_token", "label": "Bearer Token", "placeholder": "sk-...", "type": "password", "required": False},
            {"name": "api_key_location", "label": "API Key Location", "type": "select", "required": False, "options": ["header", "query"]},
            {"name": "api_key_header", "label": "API Key Header / Param Name", "placeholder": "X-API-Key", "type": "text", "required": False},
            {"name": "api_key", "label": "API Key", "type": "password", "required": False},
            {"name": "username", "label": "Username", "type": "text", "required": False},
            {"name": "password", "label": "Password", "type": "password", "required": False},
            {"name": "oauth_token_url", "label": "OAuth 2.0 Token URL", "placeholder": "https://auth.example.com/oauth/token", "type": "url", "required": False},
            {"name": "oauth_client_id", "label": "OAuth Client ID", "type": "text", "required": False},
            {"name": "oauth_client_secret", "label": "OAuth Client Secret", "type": "password", "required": False},
            {"name": "oauth_scope", "label": "OAuth Scope", "placeholder": "mcp:tools", "type": "text", "required": False},
            {"name": "headers", "label": "Headers (JSON)", "placeholder": '{"Authorization": "Bearer ..."}', "type": "textarea", "required": False},
        ],
    },
    {
        "id": "api_integration", "name": "API Endpoint", "description": "Connect to REST APIs and webhooks with full auth & HTTP method governance",
        "category": "integration", "icon": "🔌", "enabled": True, "status": "active",
        "credentialFields": [
            {"name": "baseUrl", "label": "API Base URL", "placeholder": "https://api.example.com", "type": "url", "required": True},
            {"name": "healthCheckPath", "label": "Health Check Path (Optional)", "placeholder": "/health or /v1/models", "type": "text", "required": False},
            {"name": "auth_type", "label": "Authentication Method", "type": "select", "required": False, "options": ["none", "api_key", "bearer", "basic", "oauth2", "custom_headers"]},
            {"name": "api_key_location", "label": "API Key Location", "type": "select", "required": False, "options": ["header", "query"]},
            {"name": "api_key_name", "label": "API Key Header / Param Name", "placeholder": "X-API-Key", "type": "text", "required": False},
            {"name": "apiKey", "label": "API Key", "placeholder": "Optional API key", "type": "password", "required": False},
            {"name": "bearer_token", "label": "Bearer Token", "placeholder": "Bearer token", "type": "password", "required": False},
            {"name": "username", "label": "Username", "type": "text", "required": False},
            {"name": "password", "label": "Password", "type": "password", "required": False},
            {"name": "oauth_token_url", "label": "OAuth 2.0 Token URL", "placeholder": "https://auth.example.com/oauth/token", "type": "url", "required": False},
            {"name": "oauth_client_id", "label": "OAuth Client ID", "type": "text", "required": False},
            {"name": "oauth_client_secret", "label": "OAuth Client Secret", "type": "password", "required": False},
            {"name": "oauth_scope", "label": "OAuth Scope", "placeholder": "read write", "type": "text", "required": False},
            {"name": "headers", "label": "Headers (JSON)", "placeholder": '{"X-Custom-Header": "value"}', "type": "textarea", "required": False},
        ],
    },
    {
        "id": "a2a_agent", "name": "A2A Agent", "description": "Connect to an Agent-to-Agent (A2A v1.0) peer via its Agent Card & skills",
        "category": "integration", "icon": "🤝", "enabled": True, "status": "active",
        "credentialFields": [
            {"name": "agent_url", "label": "Agent Base URL", "placeholder": "https://agent.example.com", "type": "url", "required": True},
            {"name": "agent_card_path", "label": "Agent Card Path", "placeholder": "/.well-known/agent.json", "type": "text", "required": False},
            {"name": "auth_type", "label": "Authentication Method", "type": "select", "required": False, "options": ["none", "bearer", "api_key", "basic", "oauth2", "custom_headers"]},
            {"name": "bearer_token", "label": "Bearer Token", "type": "password", "required": False},
            {"name": "api_key_location", "label": "API Key Location", "type": "select", "required": False, "options": ["header", "query"]},
            {"name": "api_key_name", "label": "API Key Header / Param Name", "placeholder": "X-API-Key", "type": "text", "required": False},
            {"name": "api_key", "label": "API Key", "type": "password", "required": False},
            {"name": "username", "label": "Username", "type": "text", "required": False},
            {"name": "password", "label": "Password", "type": "password", "required": False},
            {"name": "oauth_token_url", "label": "OAuth 2.0 Token URL", "type": "url", "required": False},
            {"name": "oauth_client_id", "label": "OAuth Client ID", "type": "text", "required": False},
            {"name": "oauth_client_secret", "label": "OAuth Client Secret", "type": "password", "required": False},
            {"name": "oauth_scope", "label": "OAuth Scope", "type": "text", "required": False},
            {"name": "headers", "label": "Headers (JSON)", "placeholder": '{"X-Agent-Key": "..."}', "type": "textarea", "required": False},
        ],
    },
    {
        "id": "openapi_spec", "name": "OpenAPI / Swagger", "description": "Import an OpenAPI 3.x / Swagger spec to discover and govern operations",
        "category": "integration", "icon": "📜", "enabled": True, "status": "active",
        "credentialFields": [
            {"name": "spec_url", "label": "OpenAPI / Swagger Spec URL", "placeholder": "https://api.example.com/openapi.json", "type": "url", "required": False},
            {"name": "baseUrl", "label": "Override Base URL (Optional)", "placeholder": "https://api.example.com", "type": "url", "required": False},
            {"name": "spec_json", "label": "Inline Spec JSON / YAML (Optional)", "placeholder": '{"openapi": "3.0.0", "paths": {...}}', "type": "textarea", "required": False},
            {"name": "auth_type", "label": "Authentication Method", "type": "select", "required": False, "options": ["none", "bearer", "api_key", "basic", "oauth2", "custom_headers"]},
            {"name": "bearer_token", "label": "Bearer Token", "type": "password", "required": False},
            {"name": "api_key_location", "label": "API Key Location", "type": "select", "required": False, "options": ["header", "query"]},
            {"name": "api_key_name", "label": "API Key Header / Param Name", "placeholder": "X-API-Key", "type": "text", "required": False},
            {"name": "api_key", "label": "API Key", "type": "password", "required": False},
            {"name": "username", "label": "Username", "type": "text", "required": False},
            {"name": "password", "label": "Password", "type": "password", "required": False},
            {"name": "oauth_token_url", "label": "OAuth 2.0 Token URL", "type": "url", "required": False},
            {"name": "oauth_client_id", "label": "OAuth Client ID", "type": "text", "required": False},
            {"name": "oauth_client_secret", "label": "OAuth Client Secret", "type": "password", "required": False},
            {"name": "oauth_scope", "label": "OAuth Scope", "type": "text", "required": False},
            {"name": "headers", "label": "Headers (JSON)", "placeholder": '{"Authorization": "Bearer ..."}', "type": "textarea", "required": False},
        ],
    },
    {
        "id": "graphql_endpoint", "name": "GraphQL Endpoint", "description": "Connect to GraphQL APIs with schema introspection and Query/Mutation controls",
        "category": "integration", "icon": "◈", "enabled": True, "status": "active",
        "credentialFields": [
            {"name": "endpoint_url", "label": "GraphQL Endpoint URL", "placeholder": "https://api.example.com/graphql", "type": "url", "required": True},
            {"name": "auth_type", "label": "Authentication Method", "type": "select", "required": False, "options": ["none", "bearer", "api_key", "basic", "oauth2", "custom_headers"]},
            {"name": "bearer_token", "label": "Bearer Token", "type": "password", "required": False},
            {"name": "api_key_location", "label": "API Key Location", "type": "select", "required": False, "options": ["header", "query"]},
            {"name": "api_key_name", "label": "API Key Header / Param Name", "placeholder": "X-API-Key", "type": "text", "required": False},
            {"name": "api_key", "label": "API Key", "type": "password", "required": False},
            {"name": "username", "label": "Username", "type": "text", "required": False},
            {"name": "password", "label": "Password", "type": "password", "required": False},
            {"name": "oauth_token_url", "label": "OAuth 2.0 Token URL", "type": "url", "required": False},
            {"name": "oauth_client_id", "label": "OAuth Client ID", "type": "text", "required": False},
            {"name": "oauth_client_secret", "label": "OAuth Client Secret", "type": "password", "required": False},
            {"name": "oauth_scope", "label": "OAuth Scope", "type": "text", "required": False},
            {"name": "headers", "label": "Headers (JSON)", "placeholder": '{"Authorization": "Bearer ..."}', "type": "textarea", "required": False},
        ],
    },
    # NOTE: Slack, Twitter/X, and File Operations were removed — social channels
    # and local file RAG are handled via dedicated views & MCP servers.
]


async def _seed_persona_types(db):
    """Seed default persona types — insert missing, update existing, remove stale."""
    try:
        collection = db["persona_types"]
        valid_ids = {pt["id"] for pt in _DEFAULT_PERSONA_TYPES}
        seeded = 0
        updated = 0

        for pt in _DEFAULT_PERSONA_TYPES:
            existing = await collection.find_one({"_id": pt["id"]})
            if existing is None:
                doc = {**pt, "_id": pt["id"]}
                await collection.insert_one(doc)
                seeded += 1
            else:
                # Update existing types to add credentialFields and other changes
                await collection.update_one({"_id": pt["id"]}, {"$set": pt})
                updated += 1

        # Remove stale types (e.g. github, gitlab) that are no longer in the default set
        all_docs = await collection.find({}).to_list(length=100)
        removed = 0
        for doc in all_docs:
            if doc.get("_id") not in valid_ids and doc.get("id") not in valid_ids:
                await collection.delete_one({"_id": doc["_id"]})
                removed += 1

        logger.info(
            "Persona types: %d seeded, %d updated, %d removed (total: %d)",
            seeded, updated, removed, len(_DEFAULT_PERSONA_TYPES),
        )
    except Exception:
        logger.exception("Failed to seed persona types")


# ---------------------------------------------------------------------------
# Local & Cloud model seeding
# ---------------------------------------------------------------------------
async def _seed_local_models(db):
    """Check for downloaded GGUF models and ensure they have DB entries."""
    try:
        from services.local_model_seeder import sync_local_models_to_db
        synced = await sync_local_models_to_db(db)
        if synced:
            logger.info("Seeded %d local model config(s)", synced)
    except Exception:
        logger.exception("Failed to seed local model configs")


async def _seed_cloud_models(db):
    """Register cloud-provider model entries for any connected providers."""
    try:
        from services.cloud_model_seeder import sync_cloud_models_to_db
        synced = await sync_cloud_models_to_db(db)
        if synced:
            logger.info("Seeded %d cloud model entry/entries", synced)
    except Exception:
        logger.exception("Failed to seed cloud model entries")


# ---------------------------------------------------------------------------
# Lifecycle events
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def startup_event():
    """Initialise database and scheduler adapters."""
    try:
        # Database adapter (SQLite)
        adapter = await get_database_adapter()
        app.state.db_adapter = adapter

        # DatabaseProxy wraps the adapter to look like AsyncIOMotorDatabase
        proxy = DatabaseProxy(adapter)
        app.state.db = proxy

        # Monkey-patch database module so ALL code that calls
        # get_database() / get_db() receives our proxy instead of
        # attempting a real MongoDB connection.
        async def _desktop_get_database():
            return app.state.db

        database.get_database = _desktop_get_database
        database.get_db = _desktop_get_database
        database._async_db = proxy  # module-level cache

        # Scheduler adapter (APScheduler)
        scheduler = await get_scheduler_adapter()
        app.state.scheduler = scheduler

        # Seed default persona types if empty
        await _seed_persona_types(proxy)

        # Seed model configs for any already-downloaded local GGUF models
        await _seed_local_models(proxy)

        # Background OTA catalog refresh (on startup + every 24h; skips if Airplane Lock is on)
        async def _daily_ota_catalog_loop():
            import asyncio as _asyncio
            from services.hf_hub_discovery import refresh_ota_catalog
            while True:
                try:
                    res = await refresh_ota_catalog()
                    logger.info(
                        "OTA catalog sync (%s): merged %s model(s), total=%s",
                        res.get("source"),
                        res.get("merged_count"),
                        res.get("total_catalog_models"),
                    )
                except Exception as exc:
                    logger.debug("OTA catalog background sync skipped: %s", exc)
                await _asyncio.sleep(86400)

        import asyncio as _asyncio
        app.state.ota_sync_task = _asyncio.create_task(_daily_ota_catalog_loop())

        # Seed cloud model entries for any connected cloud providers
        await _seed_cloud_models(proxy)

        # Attach Local DLP log redaction filter (checks redact_logs dynamically)
        try:
            from services.dlp_service import DlpLogFilter
            root_logger = logging.getLogger()
            if not any(isinstance(f, DlpLogFilter) for f in root_logger.filters):
                root_logger.addFilter(DlpLogFilter())
        except Exception:
            logger.debug("Failed to attach DlpLogFilter", exc_info=True)

        # Personal Docs scheduler — sweeps folder mappings on a fixed tick
        try:
            from repositories.index_job_repository import IndexJobRepository
            from services.personal_docs_scheduler import PersonalDocsScheduler

            await IndexJobRepository(proxy).reset_orphans()
            try:
                _now_iso = datetime.now(timezone.utc).isoformat()
                _auto_res = await proxy["automation_runs"].update_many(
                    {"status": "running"},
                    {
                        "$set": {
                            "status": "failed",
                            "error_message": "Interrupted by backend restart",
                            "completed_at": _now_iso,
                        }
                    },
                )
                _code_res = await proxy["code_tasks"].update_many(
                    {"status": {"$in": ["running", "planning"]}},
                    {
                        "$set": {
                            "status": "failed",
                            "error_message": "Interrupted by backend restart",
                        }
                    },
                )
                if _auto_res.modified_count or _code_res.modified_count:
                    logger.info(
                        "Reconciled orphaned startup rows: automation_runs=%d, code_tasks=%d",
                        _auto_res.modified_count,
                        _code_res.modified_count,
                    )
            except Exception:
                logger.exception(
                    "Orphan reconciliation failed — continuing startup"
                )
            app.state.personal_docs_scheduler = PersonalDocsScheduler(proxy)
            await app.state.personal_docs_scheduler.start()
        except Exception:
            logger.exception(
                "PersonalDocsScheduler failed to start — continuing startup"
            )

        # Governed Background Automations scheduler
        try:
            from services.automation_service import AutomationScheduler

            app.state.automation_scheduler = AutomationScheduler(proxy)
            await app.state.automation_scheduler.start()
        except Exception:
            logger.exception(
                "AutomationScheduler failed to start — continuing startup"
            )

        logger.info("Vesper backend ready")

    except Exception:
        logger.exception("Failed to start ContextuAI Solo backend")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Gracefully release database, scheduler, background tasks, and llama-server resources."""
    import asyncio as _asyncio
    import inspect as _inspect

    # 1. Stop background OTA sync task
    try:
        ota_task = getattr(app.state, "ota_sync_task", None)
        if ota_task and not ota_task.done():
            ota_task.cancel()
            try:
                await ota_task
            except _asyncio.CancelledError:
                pass
    except Exception:
        logger.exception("Error cancelling ota_sync_task")

    # 2. Stop schedulers before closing the database adapter
    try:
        auto_sched = getattr(app.state, "automation_scheduler", None)
        if auto_sched:
            await auto_sched.stop()
    except Exception:
        logger.exception("Error stopping AutomationScheduler")

    try:
        sched = getattr(app.state, "personal_docs_scheduler", None)
        if sched:
            await sched.stop()
    except Exception:
        logger.exception("Error stopping PersonalDocsScheduler")

    try:
        await stop_scheduler_adapter()
        logger.info("Scheduler adapter closed")
    except Exception:
        logger.exception("Error closing scheduler adapter")

    # 3. Cancel active coding tasks and stop OpenCode servers before DB close
    try:
        from services.code_orchestrator_service import shutdown_active_tasks

        await shutdown_active_tasks(timeout=5.0)
    except Exception:
        logger.exception("Error stopping active code tasks")

    try:
        from services.opencode_runtime_manager import opencode_runtime_manager

        await opencode_runtime_manager.stop_all()
    except Exception:
        logger.exception("Error stopping OpenCode background servers")

    # 4. Unload local model / stop inference runtime
    try:
        from services.local_model_service import local_model_service

        res = local_model_service.unload_model()
        if _inspect.isawaitable(res):
            await res
    except Exception:
        logger.exception("Error unloading local model / stopping llama-server")

    # 5. Close database adapter LAST after all background producers have stopped
    try:
        await close_database_adapter()
        logger.info("Database adapter closed")
    except Exception:
        logger.exception("Error closing database adapter")


# ---------------------------------------------------------------------------
# Dependency override
# ---------------------------------------------------------------------------
from database import get_db  # noqa: E402
from services.auth_service import get_current_user, get_current_user_optional  # noqa: E402


async def _get_desktop_db():
    return app.state.db


# Desktop user — always authenticated as admin, no JWT required
_DESKTOP_USER = {
    "user_id": "desktop-user",
    "email": "user@contextuai-solo.local",
    "role": "admin",
    "organization": "solo",
    "department": None,
    "auth_type": "desktop",
    "scopes": ["*"],
}


async def _desktop_get_current_user():
    return _DESKTOP_USER


app.dependency_overrides[get_db] = _get_desktop_db
app.dependency_overrides[get_current_user] = _desktop_get_current_user
app.dependency_overrides[get_current_user_optional] = _desktop_get_current_user


# ---------------------------------------------------------------------------
# Health & root endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def read_root():
    uptime_seconds = int(time.time() - APP_START_TIME)
    return {
        "service": "contextuai-solo",
        "status": "healthy",
        "mode": "desktop",
        "version": "solo-1.0.0",
        "uptime_seconds": uptime_seconds,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }


@app.get("/health")
@app.get("/api/v1/health")
def health_check():
    uptime_seconds = int(time.time() - APP_START_TIME)
    return {
        "status": "healthy",
        "mode": "desktop",
        "version": "solo-1.0.0",
        "service": "contextuai-solo",
        "uptime_seconds": uptime_seconds,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }


@app.post("/api/v1/desktop/reseed")
async def reseed_data():
    """
    Re-seed persona types and local/cloud model entries.
    """
    try:
        db = app.state.db

        # Clear and re-seed persona types
        pt_collection = db["persona_types"]
        await pt_collection.delete_many({})
        for pt in _DEFAULT_PERSONA_TYPES:
            doc = {**pt, "_id": pt["id"]}
            await pt_collection.insert_one(doc)

        # Re-seed local GGUF and cloud provider model entries
        await _seed_local_models(db)
        await _seed_cloud_models(db)

        pt_count = await pt_collection.count_documents({})

        return {
            "status": "success",
            "persona_types_seeded": pt_count,
        }
    except Exception as e:
        logger.exception("Reseed failed")
        return {"status": "error", "detail": str(e)}


@app.get("/api/v1/desktop/edition")
async def get_desktop_edition():
    """Return current desktop edition ('vesper' — Apache-2.0 open-core)."""
    return {
        "edition": "vesper",
        "license": "Apache-2.0",
        "is_lite": True,
        "brand_name": "Vesper",
        "tagline": "Quiet, sovereign intelligence on your metal.",
        "features": {
            "local_models_enabled": True,
            "folder_rag_enabled": True,
            "connectors_mcp_enabled": True,
            "local_server_enabled": True,
            "privacy_shield_enabled": True,
        },
    }
