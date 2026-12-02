"""
API/HTTP request tools for Strands Agent.
Provides HTTP request capabilities with various authentication methods.
"""

import os
import logging
import json
from typing import Dict, Any, Optional, List
from urllib.parse import urlparse, urlencode
from strands.tools import tool
import asyncio
import aiohttp
import base64
from datetime import datetime

logger = logging.getLogger(__name__)


class APITools:
    """API/HTTP request tools for personas with API integration capabilities."""

    def __init__(
        self,
        persona_id: Optional[str] = None,
        credentials: Optional[Dict[str, Any]] = None,
        tool_policy: Optional[Dict[str, Any]] = None,
    ):
        """Initialize API tools with security configurations and optional credentials/policy."""
        self.persona_id = persona_id
        self.credentials = credentials or {}
        self.tool_policy = tool_policy or {}
        self.environment = os.getenv("ENVIRONMENT", "dev")

        # Request limits
        self.timeout = 30  # seconds
        self.max_response_size = 10 * 1024 * 1024  # 10 MB
        self.max_redirects = 5

        # User agent
        self.user_agent = "ContextuAI-API-Agent/1.0"

        # Default headers
        self.default_headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json, text/plain, */*",
            "Accept-Encoding": "gzip, deflate"
        }

        # Blocked hosts for security (in production)
        self.blocked_hosts = []
        if self.environment == "prod":
            self.blocked_hosts = [
                "localhost",
                "127.0.0.1",
                "0.0.0.0",
                "169.254.169.254"  # AWS metadata endpoint
            ]

        logger.info(f"APITools initialized for environment: {self.environment}")

    def get_tools(self):
        """Return all allowed API operation tools."""
        all_tools = [
            self.http_request,
            self.graphql_request,
            self.rest_api_call,
            self.webhook_send,
            self.api_health_check,
        ]
        blocked = set(str(x).strip() for x in (self.tool_policy.get("blocked_tools") or []))
        if not blocked:
            return all_tools
        return [t for t in all_tools if getattr(t, "__name__", "") not in blocked]

    def _is_safe_url(self, url: str) -> bool:
        """Check if URL is safe to access using SSRF guard (SPEC-05) and Airplane Lock."""
        from services.tools.url_guard import is_url_allowed
        from services.net_guard import assert_egress_allowed

        if not is_url_allowed(url):
            return False
        try:
            assert_egress_allowed(url, "api_call")
        except Exception:
            return False
        return True

    def _is_credential_origin_allowed(self, url: str) -> bool:
        """Return True only if ``url`` matches the configured connector origin (prevents secret exfiltration)."""
        configured = (
            self.credentials.get("baseUrl")
            or self.credentials.get("base_url")
            or self.credentials.get("endpoint_url")
            or self.credentials.get("agent_url")
            or ""
        )
        configured = str(configured).strip()
        if not configured:
            return True
        target_p = urlparse(url)
        cfg_p = urlparse(configured)
        return (
            target_p.scheme.lower() == cfg_p.scheme.lower()
            and target_p.netloc.lower() == cfg_p.netloc.lower()
        )

    @tool
    async def http_request(
        self,
        url: str,
        method: str = "GET",
        headers: Optional[Dict[str, str]] = None,
        params: Optional[Dict[str, Any]] = None,
        data: Optional[Any] = None,
        json_data: Optional[Dict[str, Any]] = None,
        auth_type: Optional[str] = None,
        auth_credentials: Optional[Dict[str, str]] = None,
        follow_redirects: bool = True
    ) -> Dict[str, Any]:
        """
        Make an HTTP request with various options.

        Args:
            url: Target URL
            method: HTTP method (GET, POST, PUT, DELETE, PATCH, HEAD, OPTIONS)
            headers: Additional headers to send
            params: URL parameters
            data: Form data to send
            json_data: JSON data to send
            auth_type: Authentication type (basic, bearer, api_key)
            auth_credentials: Authentication credentials
            follow_redirects: Whether to follow redirects

        Returns:
            Dictionary with response data
        """
        try:
            # Validate method and connector policy first (before DNS/network checks)
            method = method.upper()
            if method not in ["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"]:
                return {
                    "success": False,
                    "error": f"Invalid HTTP method: {method}"
                }

            from services.connector_auth import (
                append_query_params,
                build_auth_headers_and_params,
                is_http_method_allowed,
                is_tool_allowed,
                redact_url_secrets,
            )

            if not is_http_method_allowed(method, self.tool_policy):
                return {
                    "success": False,
                    "error": f"HTTP method '{method}' is blocked by connector policy.",
                    "url": url,
                    "method": method,
                }

            # If OpenAPI-style operation policies ("METHOD /path") are present, enforce them
            parsed_op = urlparse(url)
            op_key = f"{method} {parsed_op.path or '/'}"
            policy_tools = list(self.tool_policy.get("blocked_tools") or []) + list(
                self.tool_policy.get("allowed_tools") or []
            )
            if any(" /" in str(item) for item in policy_tools) and not is_tool_allowed(
                op_key, self.tool_policy
            ):
                return {
                    "success": False,
                    "error": f"Operation '{op_key}' is blocked by connector policy.",
                    "url": url,
                    "method": method,
                }

            # Validate URL (SSRF + Airplane Lock)
            if not self._is_safe_url(url):
                return {
                    "success": False,
                    "error": "URL is not allowed",
                    "url": url
                }

            # Prepare headers
            request_headers = self.default_headers.copy()
            if headers:
                request_headers.update(headers)

            secret_query_keys: List[str] = []

            # Handle authentication (explicit call args take precedence over connector credentials)
            if auth_type and auth_credentials:
                auth_header = self._build_auth_header(auth_type, auth_credentials)
                if auth_header:
                    request_headers.update(auth_header)
                else:
                    return {
                        "success": False,
                        "error": f"Invalid authentication type or credentials"
                    }
            elif self.credentials and any(
                self.credentials.get(k)
                for k in ("auth_type", "apiKey", "api_key", "bearer_token", "headers", "oauth_token_url", "oauth_access_token", "username")
            ):
                if not self._is_credential_origin_allowed(url):
                    return {
                        "success": False,
                        "error": "Refusing to attach connector credentials to an unconfigured origin.",
                        "url": url,
                        "method": method,
                    }
                conn_headers, conn_params = await build_auth_headers_and_params(
                    self.credentials, timeout=self.timeout
                )
                for hk, hv in conn_headers.items():
                    request_headers.setdefault(hk, hv)
                if conn_params:
                    secret_query_keys.extend(conn_params.keys())
                    url = append_query_params(url, conn_params)

            # Build URL with params safely (preserves existing query params)
            if params:
                url = append_query_params(url, {str(k): str(v) for k, v in params.items()})

            safe_url_for_log = redact_url_secrets(url, secret_query_keys)

            # Prepare request data (disable automatic redirects; validate each redirect hop)
            request_kwargs: Dict[str, Any] = {
                "headers": request_headers,
                "timeout": self.timeout,
                "allow_redirects": False,
            }

            if json_data:
                request_kwargs["json"] = json_data
            elif data:
                request_kwargs["data"] = data

            # Make request with manual redirect validation
            from urllib.parse import urljoin
            current_url = url
            current_method = method
            hops = 0
            async with aiohttp.ClientSession() as session:
                while True:
                    async with session.request(current_method, current_url, **request_kwargs) as response:
                        if follow_redirects and response.status in (301, 302, 303, 307, 308):
                            loc = response.headers.get("Location") or response.headers.get("location")
                            if loc and hops < self.max_redirects:
                                next_url = urljoin(current_url, loc)
                                if not self._is_safe_url(next_url):
                                    return {
                                        "success": False,
                                        "error": "Redirect target URL is not allowed",
                                        "url": safe_url_for_log,
                                    }
                                if not self._is_credential_origin_allowed(next_url):
                                    request_kwargs["headers"] = self.default_headers.copy()
                                current_url = next_url
                                if response.status in (301, 302, 303) and current_method not in ("GET", "HEAD"):
                                    current_method = "GET"
                                    request_kwargs.pop("json", None)
                                    request_kwargs.pop("data", None)
                                hops += 1
                                continue

                        # Check response size
                        content_length = response.headers.get("Content-Length")
                        if content_length and int(content_length) > self.max_response_size:
                            return {
                                "success": False,
                                "error": f"Response too large: {content_length} bytes",
                                "url": safe_url_for_log
                            }

                        # Get response content
                        content_type = response.headers.get("Content-Type", "")

                        if "application/json" in content_type:
                            try:
                                response_data = await response.json()
                            except json.JSONDecodeError:
                                response_data = await response.text()
                        else:
                            response_data = await response.text()
                            # Limit text response size
                            if len(response_data) > self.max_response_size:
                                response_data = response_data[:self.max_response_size]
                                truncated = True
                            else:
                                truncated = False

                        result = {
                            "success": response.status < 400,
                            "url": redact_url_secrets(str(response.url), secret_query_keys),
                            "method": current_method,
                            "status_code": response.status,
                            "status_text": response.reason,
                            "headers": dict(response.headers),
                            "content_type": content_type,
                            "data": response_data
                        }

                        if "truncated" in locals():
                            result["truncated"] = truncated

                        logger.info(f"HTTP {current_method} request to {safe_url_for_log}: status {response.status}")
                        return result

        except asyncio.TimeoutError:
            logger.error(f"Timeout on {method} request to {redact_url_secrets(url, locals().get('secret_query_keys'))}")
            return {
                "success": False,
                "error": f"Request timeout after {self.timeout} seconds",
                "url": redact_url_secrets(url, locals().get("secret_query_keys")),
                "method": method
            }
        except Exception as e:
            logger.error(f"Error in HTTP request to {redact_url_secrets(url, locals().get('secret_query_keys'))}: {e}")
            return {
                "success": False,
                "error": f"Request failed: {str(e)}",
                "url": redact_url_secrets(url, locals().get("secret_query_keys")),
                "method": method
            }

    def _build_auth_header(self, auth_type: str, credentials: Dict[str, str]) -> Optional[Dict[str, str]]:
        """Build authentication header based on type."""
        try:
            auth_type = auth_type.lower()

            if auth_type == "basic":
                username = credentials.get("username", "")
                password = credentials.get("password", "")
                if username:
                    auth_string = base64.b64encode(f"{username}:{password}".encode()).decode()
                    return {"Authorization": f"Basic {auth_string}"}

            elif auth_type == "bearer":
                token = credentials.get("token", "")
                if token:
                    return {"Authorization": f"Bearer {token}"}

            elif auth_type == "api_key":
                key_name = credentials.get("key_name", "X-API-Key")
                key_value = credentials.get("key_value", "")
                if key_value:
                    return {key_name: key_value}

            return None

        except Exception as e:
            logger.error(f"Error building auth header: {e}")
            return None

    @tool
    async def graphql_request(
        self,
        url: str,
        query: str,
        variables: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        auth_type: Optional[str] = None,
        auth_credentials: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """
        Make a GraphQL request.

        Args:
            url: GraphQL endpoint URL
            query: GraphQL query string
            variables: Query variables
            headers: Additional headers
            auth_type: Authentication type
            auth_credentials: Authentication credentials

        Returns:
            Dictionary with GraphQL response
        """
        try:
            from services.connector_auth import is_tool_allowed

            q_stripped = (query or "").lstrip()
            is_mutation = q_stripped.lower().startswith("mutation")
            op_kind = "Mutation" if is_mutation else "Query"
            gql_policy_items = list(self.tool_policy.get("blocked_tools") or []) + list(
                self.tool_policy.get("allowed_tools") or []
            )
            if any(item in ("Query", "Mutation") or str(item).startswith(("query.", "mutation.")) for item in gql_policy_items):
                if op_kind in set(self.tool_policy.get("blocked_tools") or []):
                    return {
                        "success": False,
                        "error": f"GraphQL '{op_kind}' operations are blocked by connector policy.",
                        "url": url,
                    }
                if (
                    self.tool_policy.get("allowed_tools")
                    and not any(
                        t == op_kind or str(t).startswith(f"{op_kind.lower()}.")
                        for t in self.tool_policy["allowed_tools"]
                    )
                ):
                    return {
                        "success": False,
                        "error": f"GraphQL '{op_kind}' operations are not permitted by connector policy.",
                        "url": url,
                    }

            # Prepare GraphQL payload
            payload = {"query": query}
            if variables:
                payload["variables"] = variables

            # Make POST request to GraphQL endpoint
            result = await self.http_request(
                url=url,
                method="POST",
                json_data=payload,
                headers=headers,
                auth_type=auth_type,
                auth_credentials=auth_credentials
            )

            if result["success"] and isinstance(result.get("data"), dict):
                # Extract GraphQL response
                graphql_response = result["data"]

                if "errors" in graphql_response:
                    return {
                        "success": False,
                        "errors": graphql_response["errors"],
                        "data": graphql_response.get("data"),
                        "url": url
                    }
                else:
                    return {
                        "success": True,
                        "data": graphql_response.get("data"),
                        "url": url
                    }
            else:
                return result

        except Exception as e:
            logger.error(f"GraphQL request failed: {e}")
            return {
                "success": False,
                "error": f"GraphQL request failed: {str(e)}",
                "url": url
            }

    @tool
    async def rest_api_call(
        self,
        base_url: str,
        endpoint: str,
        method: str = "GET",
        path_params: Optional[Dict[str, str]] = None,
        query_params: Optional[Dict[str, Any]] = None,
        body: Optional[Any] = None,
        headers: Optional[Dict[str, str]] = None,
        api_key: Optional[str] = None,
        api_key_header: str = "X-API-Key"
    ) -> Dict[str, Any]:
        """
        Make a RESTful API call with convenient parameter handling.

        Args:
            base_url: Base URL of the API
            endpoint: API endpoint path
            method: HTTP method
            path_params: Path parameters to substitute in endpoint
            query_params: Query parameters
            body: Request body
            headers: Additional headers
            api_key: API key for authentication
            api_key_header: Header name for API key

        Returns:
            Dictionary with API response
        """
        try:
            # Build full URL
            full_endpoint = endpoint
            if path_params:
                for key, value in path_params.items():
                    full_endpoint = full_endpoint.replace(f"{{{key}}}", str(value))

            url = f"{base_url.rstrip('/')}/{full_endpoint.lstrip('/')}"

            # Prepare auth if API key provided
            auth_type = None
            auth_credentials = None
            if api_key:
                auth_type = "api_key"
                auth_credentials = {
                    "key_name": api_key_header,
                    "key_value": api_key
                }

            # Make request
            result = await self.http_request(
                url=url,
                method=method,
                params=query_params,
                json_data=body if isinstance(body, dict) else None,
                data=body if not isinstance(body, dict) else None,
                headers=headers,
                auth_type=auth_type,
                auth_credentials=auth_credentials
            )

            # Add endpoint info to result
            result["endpoint"] = endpoint
            result["base_url"] = base_url

            logger.info(f"REST API call to {endpoint}: status {result.get('status_code')}")
            return result

        except Exception as e:
            logger.error(f"REST API call failed: {e}")
            return {
                "success": False,
                "error": f"REST API call failed: {str(e)}",
                "base_url": base_url,
                "endpoint": endpoint
            }

    @tool
    async def webhook_send(
        self,
        webhook_url: str,
        payload: Dict[str, Any],
        event_type: Optional[str] = None,
        secret: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Send data to a webhook endpoint.

        Args:
            webhook_url: Webhook URL
            payload: Data to send
            event_type: Optional event type header
            secret: Optional webhook secret for signing

        Returns:
            Dictionary with webhook response
        """
        try:
            # Prepare headers
            headers = {
                "Content-Type": "application/json"
            }

            if event_type:
                headers["X-Event-Type"] = event_type

            # Add timestamp
            timestamp = datetime.utcnow().isoformat() + "Z"
            headers["X-Timestamp"] = timestamp

            # Sign payload if secret provided
            if secret:
                import hmac
                import hashlib

                # Create signature
                message = f"{timestamp}.{json.dumps(payload, sort_keys=True)}"
                signature = hmac.new(
                    secret.encode(),
                    message.encode(),
                    hashlib.sha256
                ).hexdigest()
                headers["X-Signature"] = signature

            # Send webhook
            result = await self.http_request(
                url=webhook_url,
                method="POST",
                json_data=payload,
                headers=headers,
                follow_redirects=False  # Don't follow redirects for webhooks
            )

            # Add webhook-specific info
            result["event_type"] = event_type
            result["timestamp"] = timestamp

            logger.info(f"Webhook sent to {webhook_url}: status {result.get('status_code')}")
            return result

        except Exception as e:
            logger.error(f"Webhook send failed: {e}")
            return {
                "success": False,
                "error": f"Webhook send failed: {str(e)}",
                "webhook_url": webhook_url
            }

    @tool
    async def api_health_check(self, endpoints: List[str], timeout: int = 10) -> Dict[str, Any]:
        """
        Check health status of multiple API endpoints.

        Args:
            endpoints: List of endpoint URLs to check
            timeout: Timeout for each check in seconds

        Returns:
            Dictionary with health check results
        """
        try:
            from services.connector_auth import is_http_method_allowed

            if not is_http_method_allowed("HEAD", self.tool_policy):
                return {
                    "success": False,
                    "error": "HTTP method 'HEAD' is blocked by connector policy.",
                }

            results = []
            healthy_count = 0
            unhealthy_count = 0

            for endpoint in endpoints[:20]:  # Limit to 20 endpoints
                if not self._is_safe_url(endpoint):
                    results.append({
                        "endpoint": endpoint,
                        "status_code": None,
                        "status_text": "Blocked",
                        "healthy": False,
                        "error": "URL is not allowed by security policy",
                    })
                    unhealthy_count += 1
                    continue
                try:
                    head_res = await self.http_request(
                        url=endpoint,
                        method="HEAD",
                        follow_redirects=True,
                    )
                    is_healthy = bool(head_res.get("success"))
                    results.append({
                        "endpoint": endpoint,
                        "status_code": head_res.get("status_code"),
                        "status_text": head_res.get("status_text") or ("OK" if is_healthy else "Error"),
                        "healthy": is_healthy,
                        "error": None if is_healthy else head_res.get("error"),
                        "response_time_ms": None,
                    })
                    if is_healthy:
                        healthy_count += 1
                    else:
                        unhealthy_count += 1
                except Exception as e:
                    results.append({
                        "endpoint": endpoint,
                        "status_code": None,
                        "status_text": "Error",
                        "healthy": False,
                        "error": str(e)
                    })
                    unhealthy_count += 1

            logger.info(f"Health check completed: {healthy_count} healthy, {unhealthy_count} unhealthy")

            return {
                "success": True,
                "results": results,
                "summary": {
                    "total": len(results),
                    "healthy": healthy_count,
                    "unhealthy": unhealthy_count,
                    "health_percentage": (healthy_count / len(results) * 100) if results else 0
                }
            }

        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {
                "success": False,
                "error": f"Health check failed: {str(e)}"
            }