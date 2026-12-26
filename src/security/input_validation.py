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
    return (
        text.replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
        .replace("\x0b", "\\v")
        .replace("\x0c", "\\f")
        .replace("\x1b", "?")
    )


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

        # Reject C0 control characters other than tab/newline/CR (normalized
        # below). NUL and friends have no legitimate place in a query and are
        # a classic log/terminal injection vector.
        if any(ord(c) < 0x20 and c not in "\t\n\r" for c in query):
            raise ValueError(
                "Query contains disallowed characters. Only alphanumeric characters, "
                "spaces, and standard technical punctuation are permitted."
            )

        if not cls._SAFE_QUERY_RE.match(query):
            logger.warning(
                "Query rejected by allowlist: %s",
                sanitize_for_log(query[:100]),
            )
            raise ValueError(
                "Query contains disallowed characters. Only alphanumeric characters, "
                "spaces, and standard technical punctuation are permitted."
            )

        # Collapse every whitespace run (including newlines) to a single
        # space so a query can never forge log lines or break out of the
        # single-line prompt framing downstream.
        sanitized = re.sub(r"\s+", " ", query).strip()

        return ValidatedQuery(
            original=raw_query,
            sanitized=sanitized,
            token_count_estimate=max(1, len(sanitized.split())),
        )

    @classmethod
    def validate_file_path(cls, requested_path: str | Path, base_directory: str | Path) -> Path:
        """Verify that a path remains within an allowed base directory (anti-traversal).

        ``resolve()`` follows symlinks before the containment check, so a
        symlink planted inside the base directory that points outside it is
        rejected. Note the inherent TOCTOU residual: a path swapped between
        validation and use is not detected here; callers handling hostile
        directories should re-check or open with O_NOFOLLOW.
        """
        if not str(requested_path).strip():
            raise ValueError("Path cannot be empty")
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
        """Validate URL to prevent SSRF and DNS rebinding.

        RESIDUAL RISK (TOCTOU): this validates a DNS resolution at check
        time only. A caller that afterwards re-resolves the hostname can be
        rebound to a different (e.g. private) address. Fetchers should pin
        the connection to a validated IP (with correct SNI/Host) or
        re-validate at connect time. This helper is therefore a first
        filter, not a complete SSRF defence on its own.
        """
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Blocked URL scheme: {parsed.scheme}")

        # Embedded credentials (https://good:pass@host/) only serve to
        # disguise the real destination in logs and must never be allowed.
        if parsed.username or parsed.password:
            raise ValueError("URLs with embedded credentials are blocked")

        hostname = parsed.hostname
        if not hostname:
            raise ValueError("URL is missing a hostname")

        # Normalize: lowercase, strip a single trailing root dot, IDNA-encode
        # so Unicode look-alike hostnames cannot slip past the allowlist.
        try:
            hostname = hostname.lower().rstrip(".").encode("idna").decode("ascii")
        except (UnicodeError, ValueError) as exc:
            raise ValueError(f"Invalid hostname: {hostname}") from exc

        allowed = {d.lower().rstrip(".").encode("idna").decode("ascii") for d in allowed_domains}
        if hostname not in allowed:
            raise ValueError(f"Blocked domain: {hostname}. Allowed: {allowed_domains}")

        try:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
        except ValueError as exc:
            raise ValueError(f"Invalid port in URL: {exc}") from exc

        try:
            addr_infos = socket.getaddrinfo(
                hostname,
                port,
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

            # is_global is the fail-closed test: it is False for private,
            # loopback, link-local, reserved, multicast, unspecified,
            # documentation ranges AND the CGNAT shared space 100.64.0.0/10
            # (which Python reports as is_private=False). The explicit
            # property checks are kept as belt-and-braces.
            if (
                not ip.is_global
                or ip.is_private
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
