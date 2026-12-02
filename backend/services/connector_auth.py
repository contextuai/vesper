"""
Connector Authentication, Validation, Discovery & Policy Helpers.

Provides unified auth header/query-param building (None, Bearer, API Key,
Basic, OAuth 2.0 client_credentials, Custom Headers, Snowflake PAT / Key-Pair
JWT / OAuth 2.0), live test-connection & capability discovery for API Endpoints,
Snowflake SQL REST API v2, A2A Agents, OpenAPI/Swagger Specs, GraphQL
Endpoints, and Web Search, plus runtime allow/block tool & HTTP-method policy
checks.
"""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import logging
import os
import re
import socket
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode, urljoin, urlparse, urlunparse, parse_qsl

import httpx
import jwt
from cryptography.hazmat.primitives import serialization

from services.net_guard import assert_egress_allowed

logger = logging.getLogger(__name__)

_METADATA_HOSTNAMES = {
    "metadata.google.internal",
    "metadata",
    "instance-data",
}

_METADATA_IPS = {
    ipaddress.ip_address("100.100.100.200"),  # Alibaba Cloud IMDS
    ipaddress.ip_address("fd00:ec2::254"),    # AWS IPv6 IMDS
}

_SNOWFLAKE_ACCOUNT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

STANDARD_HTTP_METHODS: List[Dict[str, Any]] = [
    {"method": "GET", "description": "Read resources", "risk": "read", "default_policy": "allow"},
    {"method": "HEAD", "description": "Fetch headers / check existence", "risk": "read", "default_policy": "allow"},
    {"method": "OPTIONS", "description": "Query supported capabilities", "risk": "read", "default_policy": "allow"},
    {"method": "POST", "description": "Create resources or trigger actions", "risk": "write", "default_policy": "allow"},
    {"method": "PUT", "description": "Replace resources", "risk": "write", "default_policy": "allow"},
    {"method": "PATCH", "description": "Partially update resources", "risk": "write", "default_policy": "allow"},
    {"method": "DELETE", "description": "Delete resources", "risk": "destructive", "default_policy": "block"},
]

SNOWFLAKE_OPERATIONS: List[Dict[str, Any]] = [
    {"name": "SELECT", "description": "Read-only queries", "risk": "read", "default_policy": "allow"},
    {"name": "INSERT", "description": "Insert rows", "risk": "write", "default_policy": "block"},
    {"name": "UPDATE", "description": "Modify rows", "risk": "write", "default_policy": "block"},
    {"name": "DELETE", "description": "Delete rows", "risk": "destructive", "default_policy": "block"},
    {"name": "DDL", "description": "CREATE / ALTER / DROP objects", "risk": "destructive", "default_policy": "block"},
]

WEB_SEARCH_TOOLS: List[Dict[str, str]] = [
    {"name": "web_search", "description": "Search the web"},
    {"name": "fetch_url", "description": "Fetch and extract webpage text"},
    {"name": "extract_links", "description": "Extract links from a webpage"},
    {"name": "check_url_status", "description": "Check HTTP status of URLs"},
]


def _parse_json_dict(raw: Any) -> Dict[str, str]:
    if not raw:
        return {}
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items() if str(k).strip()}
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return {}
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return {str(k): str(v) for k, v in parsed.items() if str(k).strip()}
        except Exception:
            return {}
    return {}


def append_query_params(url: str, params: Dict[str, str]) -> str:
    """Append query parameters cleanly to a URL without clobbering existing ones."""
    if not params:
        return url
    parsed = urlparse(url)
    existing = dict(parse_qsl(parsed.query, keep_blank_values=True))
    existing.update(params)
    new_query = urlencode(existing)
    return urlunparse(parsed._replace(query=new_query))


def redact_url_secrets(url: str, secret_keys: Optional[List[str]] = None) -> str:
    """Return URL with sensitive query parameters replaced by '***' for safe logging/responses."""
    if not url or not secret_keys:
        return url
    secret_set = {str(k).lower() for k in secret_keys if k}
    if not secret_set:
        return url
    parsed = urlparse(url)
    if not parsed.query:
        return url
    pairs = parse_qsl(parsed.query, keep_blank_values=True)
    redacted = [
        (k, "***" if k.lower() in secret_set else v)
        for k, v in pairs
    ]
    return urlunparse(parsed._replace(query=urlencode(redacted)))


def _check_connector_ip(ip_str: str) -> None:
    """Check a single IP address for link-local, metadata, unspecified, or multicast rules.

    Note: Loopback (127.0.0.1 / ::1) is intentionally permitted by connector tests
    so users can connect to local MCP/API servers (sidecar port is blocked separately).
    """
    clean = ip_str.split("%", 1)[0]
    addr = ipaddress.ip_address(clean)
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
        elif addr.packed[:12] == b"\x00" * 12 and addr != ipaddress.IPv6Address("::1") and addr != ipaddress.IPv6Address("::"):
            # IPv4-compatible IPv6 (e.g. ::169.254.169.254)
            addr = ipaddress.IPv4Address(addr.packed[12:])
        elif addr.packed[:12] == bytes.fromhex("0064ff9b0000000000000000"):
            # NAT64 (64:ff9b::/96)
            addr = ipaddress.IPv4Address(addr.packed[12:])

    if addr in _METADATA_IPS or addr.is_link_local or addr.is_unspecified or addr.is_multicast:
        raise ValueError(f"Access to restricted IP '{ip_str}' is forbidden")


def validate_connector_url(url: str, purpose: str = "connector_request") -> None:
    """Validate URL scheme/host/port, block sidecar & metadata endpoints, and enforce Airplane Lock."""
    if not url or not isinstance(url, str):
        raise ValueError("URL is required")

    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme '{scheme or 'none'}'. Only http and https are allowed.")

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise ValueError("URL is missing a hostname")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in URL: {exc}") from exc

    sidecar_port = int(os.getenv("PORT", "18741"))
    if port == sidecar_port:
        raise ValueError(f"Access to Vesper sidecar port ({sidecar_port}) is forbidden")

    if hostname in _METADATA_HOSTNAMES:
        raise ValueError(f"Access to cloud metadata host '{hostname}' is forbidden")

    # Strip IPv6 zone ID if present before parsing
    host_no_zone = hostname.split("%", 1)[0]
    try:
        ipaddress.ip_address(host_no_zone)
        _check_connector_ip(hostname)
    except ValueError as exc:
        if "forbidden" in str(exc):
            raise
        # Catch non-standard IPv4 notations (decimal integer, hex 0x7f000001, octal 0251...)
        try:
            packed = socket.inet_aton(host_no_zone)
            canonical_v4 = socket.inet_ntoa(packed)
            _check_connector_ip(canonical_v4)
        except OSError:
            pass

        # Best-effort DNS resolution check when hostname resolves
        try:
            addr_infos = socket.getaddrinfo(
                hostname,
                port or (443 if scheme == "https" else 80),
                proto=socket.IPPROTO_TCP,
            )
            for info in addr_infos:
                sockaddr = info[4]
                if sockaddr and len(sockaddr) >= 1:
                    _check_connector_ip(str(sockaddr[0]))
        except socket.gaierror:
            pass

    assert_egress_allowed(url.strip(), purpose)


async def _safe_httpx_request(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    purpose: str,
    headers: Optional[Dict[str, str]] = None,
    json_body: Optional[Any] = None,
    data: Optional[Any] = None,
    max_redirects: int = 5,
) -> httpx.Response:
    """Execute an httpx request without automatic redirects, validating every redirect hop."""
    current_url = url
    for _ in range(max_redirects + 1):
        validate_connector_url(current_url, purpose)
        kwargs: Dict[str, Any] = {}
        if headers:
            kwargs["headers"] = headers
        if json_body is not None:
            kwargs["json"] = json_body
        if data is not None:
            kwargs["data"] = data

        req_fn = getattr(client, method.lower())
        resp = await req_fn(current_url, **kwargs)
        if resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("Location") or resp.headers.get("location")
            if not location:
                return resp
            current_url = urljoin(current_url, location)
            if resp.status_code in (301, 302, 303) and method.upper() not in ("GET", "HEAD"):
                method = "GET"
                json_body = None
                data = None
            continue
        return resp
    raise ValueError(f"Exceeded maximum redirects ({max_redirects})")


async def build_auth_headers_and_params(
    credentials: Dict[str, Any],
    timeout: float = 10.0,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Build HTTP headers and query parameters from normalized connector credentials."""
    creds = credentials or {}
    headers: Dict[str, str] = {}
    params: Dict[str, str] = {}

    auth_type = str(creds.get("auth_type") or "").strip().lower()
    if not auth_type and (creds.get("apiKey") or creds.get("api_key")):
        auth_type = "api_key"
    if not auth_type:
        auth_type = "none"

    if auth_type == "bearer":
        token = str(creds.get("bearer_token") or creds.get("token") or "").strip()
        if not token:
            raise ValueError("Bearer token is required for Bearer authentication")
        headers["Authorization"] = f"Bearer {token}"

    elif auth_type == "api_key":
        key_val = str(creds.get("api_key") or creds.get("apiKey") or "").strip()
        if not key_val:
            raise ValueError("API Key is required for API Key authentication")
        key_name = str(
            creds.get("api_key_name")
            or creds.get("api_key_header")
            or "X-API-Key"
        ).strip() or "X-API-Key"
        location = str(creds.get("api_key_location") or "header").strip().lower()
        if location == "query":
            params[key_name] = key_val
        else:
            headers[key_name] = key_val

    elif auth_type == "basic":
        username = str(creds.get("username") or "").strip()
        password = str(creds.get("password") or "")
        if not username:
            raise ValueError("Username is required for Basic authentication")
        encoded = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
        headers["Authorization"] = f"Basic {encoded}"

    elif auth_type == "oauth2":
        access_token = str(creds.get("oauth_access_token") or "").strip()
        if not access_token:
            token_url = str(creds.get("oauth_token_url") or "").strip()
            client_id = str(creds.get("oauth_client_id") or "").strip()
            client_secret = str(creds.get("oauth_client_secret") or "").strip()
            scope = str(creds.get("oauth_scope") or "").strip()
            if not token_url or not client_id or not client_secret:
                raise ValueError(
                    "OAuth 2.0 requires either an Access Token or Token URL + Client ID + Client Secret"
                )
            validate_connector_url(token_url, "oauth2_token")
            form_data: Dict[str, str] = {
                "grant_type": "client_credentials",
                "client_id": client_id,
                "client_secret": client_secret,
            }
            if scope:
                form_data["scope"] = scope
            async with httpx.AsyncClient(timeout=timeout) as client:
                token_resp = await client.post(token_url, data=form_data)
            if token_resp.status_code >= 400:
                raise ValueError(
                    f"OAuth 2.0 token request failed (HTTP {token_resp.status_code}): {token_resp.text[:200]}"
                )
            token_json = token_resp.json()
            access_token = str(token_json.get("access_token") or "").strip()
            if not access_token:
                raise ValueError("OAuth 2.0 token endpoint response did not include 'access_token'")
        headers["Authorization"] = f"Bearer {access_token}"

    elif auth_type == "custom_headers":
        custom = _parse_json_dict(creds.get("headers"))
        if not custom:
            raise ValueError("Custom Headers JSON is required for Custom Headers authentication")
        headers.update(custom)

    elif auth_type != "none":
        raise ValueError(f"Unsupported authentication type '{auth_type}'")

    # Merge any extra JSON headers without overwriting explicit auth headers
    extra_headers = _parse_json_dict(creds.get("headers"))
    for k, v in extra_headers.items():
        if auth_type == "custom_headers" or k not in headers:
            headers[k] = v

    return headers, params


def generate_snowflake_jwt(
    account: str,
    username: str,
    private_key_pem: str,
    passphrase: Optional[str] = None,
) -> str:
    """Generate an RS256 JWT for Snowflake Key-Pair authentication."""
    if not account or not username or not private_key_pem:
        raise ValueError("Snowflake account, username, and RSA private key PEM are required")

    # Snowflake JWT spec: uppercase account, strip region/cloud suffix after '.' if present
    acct_norm = account.strip().upper().split(".")[0]
    user_norm = username.strip().upper()
    qualified_user = f"{acct_norm}.{user_norm}"

    pwd_bytes = passphrase.encode("utf-8") if passphrase else None
    private_key = serialization.load_pem_private_key(
        private_key_pem.strip().encode("utf-8"),
        password=pwd_bytes,
    )
    public_key_der = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.DER,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    sha256_fp = base64.b64encode(hashlib.sha256(public_key_der).digest()).decode("ascii")

    now = int(time.time())
    payload = {
        "iss": f"{qualified_user}.SHA256:{sha256_fp}",
        "sub": qualified_user,
        "iat": now,
        "exp": now + 3540,  # 59 minutes (Snowflake max 60m)
    }
    return jwt.encode(payload, private_key, algorithm="RS256")


async def test_snowflake_sql_api(
    credentials: Dict[str, Any],
    timeout: float = 12.0,
) -> Dict[str, Any]:
    """Test a Snowflake connection over the pure-HTTP SQL REST API v2."""
    creds = credentials or {}
    account = str(creds.get("account") or "").strip()
    if not account:
        return {"success": False, "error": "Snowflake Account identifier is required"}

    auth_type = str(creds.get("auth_type") or "").strip().lower()
    if not auth_type:
        if creds.get("pat_token"):
            auth_type = "pat"
        elif creds.get("private_key_pem"):
            auth_type = "key_pair"
        elif creds.get("oauth_access_token") or creds.get("oauth_token_url"):
            auth_type = "oauth2"
        elif creds.get("password"):
            auth_type = "password_mfa"
        else:
            auth_type = "pat"

    if auth_type == "password_mfa":
        return {
            "success": False,
            "error": (
                "Snowflake SQL REST API v2 requires Programmatic Access Token (PAT), "
                "Key-Pair JWT, or OAuth 2.0. Single-factor password auth is deprecated by Snowflake."
            ),
        }

    # Validate Snowflake account identifier strictly (prevent URL/path/query injection)
    if not _SNOWFLAKE_ACCOUNT_RE.match(account):
        return {
            "success": False,
            "error": "Invalid Snowflake Account identifier (expected e.g. 'xy12345.us-east-1')",
        }

    # Build endpoint URL
    lower_acct = account.lower()
    if lower_acct.endswith(".snowflakecomputing.com"):
        acct_host = account
    elif ".snowflakecomputing.com" in lower_acct:
        return {
            "success": False,
            "error": "Invalid Snowflake Account hostname",
        }
    else:
        acct_host = f"{account}.snowflakecomputing.com"
    endpoint_url = f"https://{acct_host}/api/v2/statements"

    try:
        validate_connector_url(endpoint_url, "snowflake_sql_api")
    except Exception as exc:
        return {"success": False, "error": str(exc)}

    headers: Dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "Vesper/1.2",
    }

    try:
        if auth_type == "pat":
            pat = str(creds.get("pat_token") or creds.get("token") or "").strip()
            if not pat:
                return {"success": False, "error": "Programmatic Access Token (PAT) is required"}
            headers["Authorization"] = f"Bearer {pat}"
            headers["X-Snowflake-Authorization-Token-Type"] = "PROGRAMMATIC_ACCESS_TOKEN"

        elif auth_type == "key_pair":
            username = str(creds.get("username") or "").strip()
            pem = str(creds.get("private_key_pem") or "").strip()
            passphrase = creds.get("private_key_passphrase") or None
            if not username or not pem:
                return {
                    "success": False,
                    "error": "Username and RSA Private Key (PEM) are required for Key-Pair JWT auth",
                }
            token = generate_snowflake_jwt(account, username, pem, passphrase)
            headers["Authorization"] = f"Bearer {token}"
            headers["X-Snowflake-Authorization-Token-Type"] = "KEYPAIR_JWT"

        elif auth_type == "oauth2":
            oauth_headers, _ = await build_auth_headers_and_params(
                {**creds, "auth_type": "oauth2"},
                timeout=timeout,
            )
            headers.update(oauth_headers)
            headers["X-Snowflake-Authorization-Token-Type"] = "OAUTH"

        else:
            return {"success": False, "error": f"Unsupported Snowflake auth type '{auth_type}'"}
    except Exception as exc:
        return {"success": False, "error": str(exc)}

    body: Dict[str, Any] = {
        "statement": "SELECT CURRENT_VERSION(), CURRENT_USER(), CURRENT_ROLE()",
        "timeout": 10,
    }
    for key in ("warehouse", "database", "schema", "role"):
        val = str(creds.get(key) or "").strip()
        if val:
            body[key] = val

    start = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(endpoint_url, headers=headers, json=body)
        elapsed_ms = round((time.monotonic() - start) * 1000)

        if resp.status_code == 200:
            data = resp.json()
            rows = data.get("data") or []
            first_row = rows[0] if rows and isinstance(rows[0], list) else []
            version = str(first_row[0]) if len(first_row) > 0 else ""
            user = str(first_row[1]) if len(first_row) > 1 else str(creds.get("username") or "")
            role = str(first_row[2]) if len(first_row) > 2 else str(creds.get("role") or "")
            return {
                "success": True,
                "message": f"Connected to Snowflake ({version or 'SQL API v2'})",
                "response_time_ms": elapsed_ms,
                "details": {
                    "version": version,
                    "user": user,
                    "role": role,
                    "auth_type": auth_type,
                    "operations": SNOWFLAKE_OPERATIONS,
                },
            }
        if resp.status_code in (401, 403):
            return {
                "success": False,
                "error": f"Snowflake authentication failed (HTTP {resp.status_code}): {resp.text[:200]}",
            }
        return {
            "success": False,
            "error": f"Snowflake SQL API returned HTTP {resp.status_code}: {resp.text[:200]}",
        }
    except httpx.TimeoutException:
        return {"success": False, "error": f"Snowflake connection timed out ({int(timeout)}s)"}
    except httpx.ConnectError as exc:
        return {"success": False, "error": f"Could not connect to Snowflake: {exc}"}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


async def test_api_endpoint(
    credentials: Dict[str, Any],
    timeout: float = 10.0,
) -> Dict[str, Any]:
    """Test an API Endpoint connector and return HTTP method capabilities."""
    creds = credentials or {}
    base_url = str(creds.get("baseUrl") or creds.get("base_url") or "").strip().rstrip("/")
    if not base_url:
        return {"success": False, "error": "API Base URL is required"}

    health_path = str(creds.get("healthCheckPath") or creds.get("health_check_path") or "").strip()
    if health_path:
        target_url = f"{base_url}/{health_path.lstrip('/')}"
    else:
        target_url = base_url

    try:
        validate_connector_url(target_url, "api_endpoint_test")
        headers, params = await build_auth_headers_and_params(creds, timeout=timeout)
    except Exception as exc:
        return {"success": False, "error": str(exc)}

    request_url = append_query_params(target_url, params)
    start = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            resp = await _safe_httpx_request(
                client,
                "HEAD",
                request_url,
                purpose="api_endpoint_test",
                headers=headers,
            )
            if resp.status_code == 405:
                resp = await _safe_httpx_request(
                    client,
                    "GET",
                    request_url,
                    purpose="api_endpoint_test",
                    headers=headers,
                )

            detected_methods: List[str] = []
            allow_header = resp.headers.get("Allow") or resp.headers.get("Access-Control-Allow-Methods") or ""
            if not allow_header:
                try:
                    opt_resp = await _safe_httpx_request(
                        client,
                        "OPTIONS",
                        request_url,
                        purpose="api_endpoint_test",
                        headers=headers,
                    )
                    allow_header = (
                        opt_resp.headers.get("Allow")
                        or opt_resp.headers.get("Access-Control-Allow-Methods")
                        or ""
                    )
                except Exception:
                    allow_header = ""

            if allow_header:
                detected_methods = [
                    m.strip().upper()
                    for m in allow_header.split(",")
                    if m.strip()
                ]

        elapsed_ms = round((time.monotonic() - start) * 1000)

        if 200 <= resp.status_code < 400:
            methods = [
                {
                    **m,
                    "detected": m["method"] in detected_methods,
                }
                for m in STANDARD_HTTP_METHODS
            ]
            return {
                "success": True,
                "message": f"Connected (HTTP {resp.status_code})",
                "response_time_ms": elapsed_ms,
                "details": {
                    "status_code": resp.status_code,
                    "detected_methods": detected_methods,
                    "methods": methods,
                },
            }
        if resp.status_code in (401, 403):
            return {
                "success": False,
                "error": f"Authentication failed (HTTP {resp.status_code})",
            }
        return {
            "success": False,
            "error": f"API returned HTTP {resp.status_code}: {resp.text[:200]}",
        }
    except httpx.TimeoutException:
        return {"success": False, "error": f"Connection timed out ({int(timeout)}s)"}
    except httpx.ConnectError as exc:
        return {"success": False, "error": f"Could not connect: {exc}"}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


async def test_a2a_agent(
    credentials: Dict[str, Any],
    timeout: float = 10.0,
) -> Dict[str, Any]:
    """Test an A2A Agent connector by fetching its Agent Card and extracting skills."""
    creds = credentials or {}
    agent_url = str(creds.get("agent_url") or creds.get("baseUrl") or "").strip().rstrip("/")
    if not agent_url:
        return {"success": False, "error": "Agent Base URL is required"}

    card_path = str(creds.get("agent_card_path") or "").strip()
    candidate_paths = [card_path] if card_path else ["/.well-known/agent.json", "/.well-known/agent-card.json"]

    try:
        headers, params = await build_auth_headers_and_params(creds, timeout=timeout)
    except Exception as exc:
        return {"success": False, "error": str(exc)}

    start = time.monotonic()
    last_error = "Failed to fetch Agent Card"
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            for path in candidate_paths:
                norm_path = path if path.startswith("/") else f"/{path}"
                card_url = f"{agent_url}{norm_path}"
                req_url = append_query_params(card_url, params)
                resp = await _safe_httpx_request(
                    client,
                    "GET",
                    req_url,
                    purpose="a2a_agent_card",
                    headers=headers,
                )
                if resp.status_code == 200:
                    card = resp.json()
                    if not isinstance(card, dict):
                        return {"success": False, "error": "Invalid Agent Card JSON response"}
                    agent_name = str(card.get("name") or "A2A Agent")
                    version = str(card.get("version") or "")
                    description = str(card.get("description") or "")
                    raw_skills = card.get("skills") or []
                    tools: List[Dict[str, Any]] = []
                    for sk in raw_skills:
                        if not isinstance(sk, dict):
                            continue
                        sk_id = str(sk.get("id") or sk.get("name") or "").strip()
                        if not sk_id:
                            continue
                        tools.append({
                            "name": sk_id,
                            "display_name": str(sk.get("name") or sk_id),
                            "description": str(sk.get("description") or ""),
                            "tags": sk.get("tags") or [],
                        })
                    elapsed_ms = round((time.monotonic() - start) * 1000)
                    return {
                        "success": True,
                        "message": f"Connected to A2A agent '{agent_name}' — {len(tools)} skill(s)",
                        "response_time_ms": elapsed_ms,
                        "details": {
                            "agent_name": agent_name,
                            "version": version,
                            "description": description,
                            "tool_count": len(tools),
                            "tools": tools,
                        },
                    }
                elif resp.status_code in (401, 403):
                    return {"success": False, "error": f"Authentication failed (HTTP {resp.status_code})"}
                else:
                    last_error = f"Agent Card returned HTTP {resp.status_code}"
        return {"success": False, "error": last_error}
    except httpx.TimeoutException:
        return {"success": False, "error": f"Connection timed out ({int(timeout)}s)"}
    except httpx.ConnectError as exc:
        return {"success": False, "error": f"Could not connect: {exc}"}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


async def test_openapi_spec(
    credentials: Dict[str, Any],
    timeout: float = 12.0,
) -> Dict[str, Any]:
    """Load an OpenAPI/Swagger spec from URL or inline JSON/YAML and extract operations."""
    creds = credentials or {}
    spec_json_raw = str(creds.get("spec_json") or "").strip()
    spec_url = str(creds.get("spec_url") or "").strip()

    if not spec_json_raw and not spec_url:
        return {"success": False, "error": "Provide either an OpenAPI Spec URL or inline Spec JSON"}

    start = time.monotonic()
    spec_data: Any = None

    if spec_json_raw:
        try:
            spec_data = json.loads(spec_json_raw)
        except json.JSONDecodeError:
            try:
                import yaml  # type: ignore
                spec_data = yaml.safe_load(spec_json_raw)
            except Exception as exc:
                return {"success": False, "error": f"Could not parse inline OpenAPI spec: {exc}"}
    else:
        try:
            validate_connector_url(spec_url, "openapi_spec_fetch")
            headers, params = await build_auth_headers_and_params(creds, timeout=timeout)
            req_url = append_query_params(spec_url, params)
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
                resp = await _safe_httpx_request(
                    client,
                    "GET",
                    req_url,
                    purpose="openapi_spec_fetch",
                    headers=headers,
                )
            if resp.status_code >= 400:
                return {"success": False, "error": f"Failed to fetch spec (HTTP {resp.status_code})"}
            try:
                spec_data = resp.json()
            except Exception:
                import yaml  # type: ignore
                spec_data = yaml.safe_load(resp.text)
        except httpx.TimeoutException:
            return {"success": False, "error": f"Spec fetch timed out ({int(timeout)}s)"}
        except httpx.ConnectError as exc:
            return {"success": False, "error": f"Could not fetch spec: {exc}"}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    if not isinstance(spec_data, dict) or "paths" not in spec_data:
        return {"success": False, "error": "Invalid OpenAPI/Swagger specification: missing 'paths'"}

    info = spec_data.get("info") if isinstance(spec_data.get("info"), dict) else {}
    title = str(info.get("title") or "OpenAPI Spec")
    version = str(info.get("version") or "")

    base_url = str(creds.get("baseUrl") or creds.get("base_url") or "").strip()
    if not base_url:
        servers = spec_data.get("servers")
        if isinstance(servers, list) and servers and isinstance(servers[0], dict):
            base_url = str(servers[0].get("url") or "")
        elif spec_data.get("host"):
            schemes = spec_data.get("schemes") or ["https"]
            base_path = spec_data.get("basePath") or ""
            base_url = f"{schemes[0]}://{spec_data['host']}{base_path}"

    valid_verbs = ("get", "post", "put", "patch", "delete", "head", "options")
    tools: List[Dict[str, Any]] = []
    seen_methods: List[str] = []

    paths = spec_data.get("paths") or {}
    if isinstance(paths, dict):
        for path, path_item in paths.items():
            if not isinstance(path_item, dict):
                continue
            for verb in valid_verbs:
                op = path_item.get(verb)
                if not isinstance(op, dict):
                    continue
                upper_verb = verb.upper()
                if upper_verb not in seen_methods:
                    seen_methods.append(upper_verb)
                desc = str(op.get("summary") or op.get("description") or "").strip()
                tools.append({
                    "name": f"{upper_verb} {path}",
                    "operation_id": str(op.get("operationId") or ""),
                    "method": upper_verb,
                    "path": str(path),
                    "description": desc,
                })

    methods = [
        {**m, "detected": m["method"] in seen_methods}
        for m in STANDARD_HTTP_METHODS
    ]
    elapsed_ms = round((time.monotonic() - start) * 1000)

    return {
        "success": True,
        "message": f"Loaded OpenAPI spec '{title}' — {len(tools)} operation(s)",
        "response_time_ms": elapsed_ms,
        "details": {
            "title": title,
            "version": version,
            "base_url": base_url,
            "tool_count": len(tools),
            "tools": tools,
            "methods": methods,
        },
    }


_GRAPHQL_INTROSPECTION_QUERY = """
query VesperIntrospection {
  __schema {
    queryType {
      fields { name description }
    }
    mutationType {
      fields { name description }
    }
  }
}
"""


async def test_graphql_endpoint(
    credentials: Dict[str, Any],
    timeout: float = 10.0,
) -> Dict[str, Any]:
    """Test a GraphQL endpoint via introspection (with __typename fallback)."""
    creds = credentials or {}
    endpoint_url = str(creds.get("endpoint_url") or creds.get("baseUrl") or "").strip()
    if not endpoint_url:
        return {"success": False, "error": "GraphQL Endpoint URL is required"}

    try:
        validate_connector_url(endpoint_url, "graphql_test")
        headers, params = await build_auth_headers_and_params(creds, timeout=timeout)
    except Exception as exc:
        return {"success": False, "error": str(exc)}

    headers.setdefault("Content-Type", "application/json")
    headers.setdefault("Accept", "application/json")
    req_url = append_query_params(endpoint_url, params)

    start = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            resp = await _safe_httpx_request(
                client,
                "POST",
                req_url,
                purpose="graphql_test",
                headers=headers,
                json_body={"query": _GRAPHQL_INTROSPECTION_QUERY},
            )
            if resp.status_code in (401, 403):
                return {"success": False, "error": f"Authentication failed (HTTP {resp.status_code})"}
            if resp.status_code >= 400:
                return {"success": False, "error": f"GraphQL endpoint returned HTTP {resp.status_code}: {resp.text[:200]}"}

            payload = resp.json()
            tools: List[Dict[str, Any]] = []
            query_count = 0
            mutation_count = 0
            introspection_enabled = False

            schema = (payload.get("data") or {}).get("__schema") if isinstance(payload, dict) else None
            if isinstance(schema, dict) and not payload.get("errors"):
                introspection_enabled = True
                q_fields = ((schema.get("queryType") or {}).get("fields")) or []
                m_fields = ((schema.get("mutationType") or {}).get("fields")) or []
                for f in q_fields:
                    if isinstance(f, dict) and f.get("name"):
                        query_count += 1
                        tools.append({
                            "name": f"query.{f['name']}",
                            "operation_type": "query",
                            "description": str(f.get("description") or "GraphQL Query"),
                        })
                for f in m_fields:
                    if isinstance(f, dict) and f.get("name"):
                        mutation_count += 1
                        tools.append({
                            "name": f"mutation.{f['name']}",
                            "operation_type": "mutation",
                            "description": str(f.get("description") or "GraphQL Mutation"),
                        })
            else:
                # Fallback ping when introspection is disabled
                ping_resp = await _safe_httpx_request(
                    client,
                    "POST",
                    req_url,
                    purpose="graphql_test",
                    headers=headers,
                    json_body={"query": "{ __typename }"},
                )
                if ping_resp.status_code >= 400:
                    return {
                        "success": False,
                        "error": f"GraphQL ping failed (HTTP {ping_resp.status_code})",
                    }
                tools = [
                    {"name": "Query", "operation_type": "query", "description": "Allow read-only GraphQL queries"},
                    {"name": "Mutation", "operation_type": "mutation", "description": "Allow state-changing GraphQL mutations"},
                ]

        elapsed_ms = round((time.monotonic() - start) * 1000)
        msg = (
            f"Connected to GraphQL ({query_count} queries, {mutation_count} mutations)"
            if introspection_enabled
            else "Connected to GraphQL (introspection disabled — Query/Mutation policy available)"
        )
        return {
            "success": True,
            "message": msg,
            "response_time_ms": elapsed_ms,
            "details": {
                "introspection_enabled": introspection_enabled,
                "query_count": query_count,
                "mutation_count": mutation_count,
                "operation_types": ["Query", "Mutation"],
                "tool_count": len(tools),
                "tools": tools,
            },
        }
    except httpx.TimeoutException:
        return {"success": False, "error": f"Connection timed out ({int(timeout)}s)"}
    except httpx.ConnectError as exc:
        return {"success": False, "error": f"Could not connect: {exc}"}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


async def test_web_search(
    credentials: Dict[str, Any],
    timeout: float = 10.0,
) -> Dict[str, Any]:
    """Test a Web Search connector against its configured provider."""
    creds = credentials or {}
    provider = str(creds.get("provider") or "duckduckgo").strip().lower()
    api_key = str(creds.get("api_key") or "").strip()

    if provider == "tavily":
        api_key = api_key or os.getenv("TAVILY_API_KEY", "").strip()
        if not api_key:
            return {"success": False, "error": "Tavily API Key is required"}
        target_url = "https://api.tavily.com/search"
    elif provider == "brave":
        api_key = api_key or os.getenv("BRAVE_API_KEY", "").strip()
        if not api_key:
            return {"success": False, "error": "Brave Search API Key is required"}
        target_url = "https://api.search.brave.com/res/v1/web/search?q=vesper&count=1"
    elif provider == "exa":
        api_key = api_key or os.getenv("EXA_API_KEY", "").strip()
        if not api_key:
            return {"success": False, "error": "Exa API Key is required"}
        target_url = "https://api.exa.ai/search"
    elif provider == "searxng":
        base = str(creds.get("searxng_url") or "").strip().rstrip("/")
        if not base:
            return {"success": False, "error": "SearXNG Instance URL is required"}
        target_url = f"{base}/search?q=vesper&format=json"
    elif provider == "duckduckgo":
        target_url = "https://api.duckduckgo.com/?q=vesper&format=json"
    else:
        return {"success": False, "error": f"Unsupported search provider '{provider}'"}

    try:
        validate_connector_url(target_url, f"web_search_{provider}")
    except Exception as exc:
        return {"success": False, "error": str(exc)}

    start = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
            if provider == "tavily":
                resp = await _safe_httpx_request(
                    client,
                    "POST",
                    target_url,
                    purpose=f"web_search_{provider}",
                    json_body={"api_key": api_key, "query": "vesper", "max_results": 1},
                )
            elif provider == "brave":
                resp = await _safe_httpx_request(
                    client,
                    "GET",
                    target_url,
                    purpose=f"web_search_{provider}",
                    headers={"X-Subscription-Token": api_key, "Accept": "application/json"},
                )
            elif provider == "exa":
                resp = await _safe_httpx_request(
                    client,
                    "POST",
                    target_url,
                    purpose=f"web_search_{provider}",
                    headers={"x-api-key": api_key, "Content-Type": "application/json"},
                    json_body={"query": "vesper", "numResults": 1},
                )
            else:
                resp = await _safe_httpx_request(
                    client,
                    "GET",
                    target_url,
                    purpose=f"web_search_{provider}",
                    headers={"Accept": "application/json"},
                )

        elapsed_ms = round((time.monotonic() - start) * 1000)

        if 200 <= resp.status_code < 400:
            return {
                "success": True,
                "message": f"Connected to {provider} search",
                "response_time_ms": elapsed_ms,
                "details": {
                    "provider": provider,
                    "tool_count": len(WEB_SEARCH_TOOLS),
                    "tools": WEB_SEARCH_TOOLS,
                },
            }
        if resp.status_code in (401, 403):
            return {"success": False, "error": f"{provider} API key is invalid or unauthorized (HTTP {resp.status_code})"}
        return {"success": False, "error": f"{provider} returned HTTP {resp.status_code}: {resp.text[:200]}"}
    except httpx.TimeoutException:
        return {"success": False, "error": f"{provider} search timed out ({int(timeout)}s)"}
    except httpx.ConnectError as exc:
        return {"success": False, "error": f"Could not connect to {provider}: {exc}"}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def is_tool_allowed(
    tool_name: str,
    tool_policy: Optional[Dict[str, Any]],
    server_name: str = "",
) -> bool:
    """Return True if ``tool_name`` is permitted under ``tool_policy``."""
    if not tool_policy or not isinstance(tool_policy, dict):
        return True
    name = str(tool_name or "").strip()
    if not name:
        return False

    candidates = {name}
    if server_name:
        clean_srv = str(server_name).strip().replace(" ", "_")
        if clean_srv:
            candidates.add(f"{clean_srv}__{name}")

    blocked = tool_policy.get("blocked_tools")
    if isinstance(blocked, list):
        blocked_set = {str(t).strip() for t in blocked if str(t).strip()}
        if candidates & blocked_set:
            return False

    allowed = tool_policy.get("allowed_tools")
    if isinstance(allowed, list) and len(allowed) > 0:
        allowed_set = {str(t).strip() for t in allowed if str(t).strip()}
        if allowed_set:
            return bool(candidates & allowed_set)

    return True


def is_http_method_allowed(method: str, tool_policy: Optional[Dict[str, Any]]) -> bool:
    """Return True if HTTP ``method`` is permitted under ``tool_policy``."""
    if not tool_policy or not isinstance(tool_policy, dict):
        return True
    verb = str(method or "").strip().upper()
    if not verb:
        return False

    blocked = tool_policy.get("blocked_methods")
    if isinstance(blocked, list) and verb in {str(m).upper() for m in blocked}:
        return False

    allowed = tool_policy.get("allowed_methods")
    if isinstance(allowed, list) and len(allowed) > 0:
        return verb in {str(m).upper() for m in allowed}

    return True
