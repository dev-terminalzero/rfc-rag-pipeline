"""
Input validation and sanitization security module.

Enforces reject-by-default allowlist constraints, path traversal defense,
and SSRF protection with DNS resolution checks.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


def sanitize_for_log(text: str) -> str:
    """Sanitize user-derived input to prevent log forging/injection."""
    return text.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")


@dataclass(frozen=True)
class ValidatedQuery:
    """A query verified against allowlist schema rules."""

    original: str
    sanitized: str
    token_count_estimate: int


class InputValidator:
    """
    Centralized input validation gateway.

    SECURITY INVARIANTS:
    - Reject-by-default: only allowlisted characters permitted.
    - Strict length boundaries.
    - File paths constrained to base directories.
    - URLs checked against DNS rebinding and cloud metadata IP ranges.
    """

    MAX_QUERY_LENGTH = 2000

    # Reject-by-default allowlist: Alphanumerics, whitespace, standard punctuation
    _SAFE_QUERY_RE = re.compile(
        r"^[\w\s\.\,\;\:\!\?\-\x27\"\/\(\)\[\]\{\}\@\#\$\%\&\*\+\=\~\`\<\>\|]+$"
    )

    @classmethod
    def validate_query(cls, raw_query: str) -> ValidatedQuery:
        """Validate user query against allowlist schema."""
        if not raw_query or not raw_query.strip():
            raise ValueError("Query cannot be empty")

        query = raw_query.strip()

        if len(query) > cls.MAX_QUERY_LENGTH:
            raise ValueError(f"Query exceeds maximum length of {cls.MAX_QUERY_LENGTH} characters")

        if not cls._SAFE_QUERY_RE.match(query):
            logger.warning(
                "Query rejected by allowlist: %s",
                sanitize_for_log(query[:100]),
            )
            raise ValueError(
                "Query contains disallowed characters. Only alphanumeric characters, "
                "spaces, and standard technical punctuation are permitted."
            )

        return ValidatedQuery(
            original=raw_query,
            sanitized=query,
            token_count_estimate=max(1, len(query.split())),
        )

    @classmethod
    def validate_file_path(cls, requested_path: str | Path, base_directory: str | Path) -> Path:
        """Verify that a path remains within an allowed base directory (anti-traversal)."""
        base = Path(base_directory).resolve()
        target = (base / requested_path).resolve()

        try:
            target.relative_to(base)
        except ValueError:
            raise ValueError(
                f"Path traversal detected: {sanitize_for_log(str(requested_path))} "
                "resolves outside the allowed base directory"
            )

        if not target.exists():
            raise FileNotFoundError("Target path does not exist within base directory")

        return target

    @classmethod
    def validate_url(cls, url: str, allowed_domains: set[str]) -> str:
        """Validate URL to prevent SSRF and DNS rebinding."""
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Blocked URL scheme: {parsed.scheme}")

        hostname = parsed.hostname
        if not hostname:
            raise ValueError("URL is missing a hostname")

        if hostname not in allowed_domains:
            raise ValueError(f"Blocked domain: {hostname}. Allowed: {allowed_domains}")

        try:
            addr_infos = socket.getaddrinfo(
                hostname,
                parsed.port or (443 if parsed.scheme == "https" else 80),
                socket.AF_UNSPEC,
                socket.SOCK_STREAM,
            )
        except socket.gaierror as exc:
            raise ValueError(f"DNS resolution failed for {hostname}: {exc}")

        cloud_metadata_nets = [
            ipaddress.ip_network("169.254.0.0/16"),
            ipaddress.ip_network("100.100.100.0/24"),
        ]

        for _, _, _, _, sockaddr in addr_infos:
            ip_str = sockaddr[0]
            ip = ipaddress.ip_address(ip_str)

            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_reserved
                or ip.is_multicast
            ):
                raise ValueError(f"SSRF blocked: {hostname} resolves to restricted IP {ip_str}")

            for net in cloud_metadata_nets:
                if ip in net:
                    raise ValueError(
                        f"SSRF blocked: {hostname} resolves to cloud metadata IP {ip_str}"
                    )

        return url
