"""
TLS / SSL CA bundle bootstrap for packaged desktop environments.

PyInstaller-frozen macOS binaries do not inherit the Homebrew / system
OpenSSL CA trust path reliably, and Python's bundled OpenSSL on macOS
may look at a non-existent ``/etc/ssl/cert.pem`` or miss the System
Keychain.  Resolving a valid CA bundle (preferring user overrides, then
``certifi``, then PyInstaller's bundled ``certifi/cacert.pem``, then
``/etc/ssl/cert.pem``) and exporting ``SSL_CERT_FILE`` /
``REQUESTS_CA_BUNDLE`` before HTTP clients initialize fixes TLS
verification for ``urllib``, ``httpx``, ``huggingface_hub``, and
``requests``.
"""

import logging
import os
import ssl
import sys
from typing import Optional

logger = logging.getLogger(__name__)

_CA_ENV_VARS = ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE")
_MANAGED_CA_ENV_VARS = ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE")
_SYSTEM_CA_FALLBACK = "/etc/ssl/cert.pem"


def get_ca_bundle_path() -> Optional[str]:
    """Return the path to a readable PEM CA bundle, or ``None``.

    Resolution order:
    1. ``SSL_CERT_FILE``, ``REQUESTS_CA_BUNDLE``, ``CURL_CA_BUNDLE`` if set
       to an existing file (non-existent overrides log a warning and fall
       through).
    2. ``certifi.where()`` if ``certifi`` is installed and the file exists.
    3. ``<sys._MEIPASS>/certifi/cacert.pem`` when running inside a
       PyInstaller bundle.
    4. ``/etc/ssl/cert.pem`` if present on the host.
    """
    for env_var in _CA_ENV_VARS:
        val = (os.environ.get(env_var) or "").strip()
        if not val:
            continue
        if os.path.isfile(val):
            return val
        logger.warning(
            "Ignoring %s=%r because it does not point to an existing file",
            env_var,
            val,
        )

    try:
        import certifi

        path = certifi.where()
        if path and os.path.isfile(path):
            return path
    except Exception:
        pass

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled_ca = os.path.join(meipass, "certifi", "cacert.pem")
        if os.path.isfile(bundled_ca):
            return bundled_ca

    if os.path.isfile(_SYSTEM_CA_FALLBACK):
        return _SYSTEM_CA_FALLBACK

    return None


def configure_ssl_certificates() -> Optional[str]:
    """Ensure ``SSL_CERT_FILE`` and ``REQUESTS_CA_BUNDLE`` point to a valid CA bundle.

    Existing environment variables are preserved when they already reference an
    existing file. Returns the resolved CA bundle path, or ``None`` if none was
    found.
    """
    ca_path = get_ca_bundle_path()
    if ca_path:
        for env_var in _MANAGED_CA_ENV_VARS:
            existing = (os.environ.get(env_var) or "").strip()
            if not existing or not os.path.isfile(existing):
                os.environ[env_var] = ca_path
        logger.debug("Configured TLS CA bundle: %s", ca_path)
    return ca_path


def create_ssl_context() -> ssl.SSLContext:
    """Create a default ``ssl.SSLContext`` backed by the resolved CA bundle."""
    ca_path = get_ca_bundle_path()
    return (
        ssl.create_default_context(cafile=ca_path)
        if ca_path
        else ssl.create_default_context()
    )
