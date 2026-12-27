"""
Process-local ephemeral authentication token for internal ``/v1`` clients.

Allows Vesper-managed subprocesses (such as the OpenCode coding runtime) to
access the loopback ``/v1`` gateway even when the user-facing local server
toggle is disabled in Settings -> Developer.
"""

from __future__ import annotations

import hmac
import secrets
from typing import Optional

_INTERNAL_V1_TOKEN: str = f"vsp_int_{secrets.token_hex(24)}"


def get_internal_v1_token() -> str:
    """Return the process-local ephemeral internal ``/v1`` bearer token."""
    return _INTERNAL_V1_TOKEN


def is_valid_internal_v1_token(token: Optional[str]) -> bool:
    """Verify ``token`` against the process-local internal token in constant time."""
    if not isinstance(token, str) or not token:
        return False
    return hmac.compare_digest(
        token.encode("utf-8"),
        _INTERNAL_V1_TOKEN.encode("utf-8"),
    )
