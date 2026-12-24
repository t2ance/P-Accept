"""Loopback HTTP, session/CSRF, CSP, and canonical path security policy."""

from __future__ import annotations

import hmac
from http.cookies import CookieError, SimpleCookie
from pathlib import Path
import secrets
import threading
from urllib.parse import urlparse

from p_accept.gui.contracts import GuiError

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost"})
SESSION_COOKIE_NAME = "p_accept_gui_session"
CSP_HEADER = (
    "default-src 'self'; "
    "img-src 'self' data: blob:; "
    "frame-src 'self'; "
    "object-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "script-src 'self'"
)


def validate_loopback_host(host: str) -> str:
    """Allow binding only to loopback interfaces."""
    norm = host.strip().lower()
    if norm not in LOOPBACK_HOSTS:
        raise GuiError(
            400,
            "NON_LOOPBACK_HOST",
            f"GUI server may only bind to loopback hosts {sorted(LOOPBACK_HOSTS)}, got {host!r}",
            field="host",
        )
    return norm


def _parse_host_port(host_header: str) -> tuple[str, int | None]:
    raw = host_header.strip()
    if not raw or any(ch.isspace() for ch in raw):
        return "", None
    parsed = urlparse(f"http://{raw}")
    if parsed.path or parsed.query or parsed.fragment or parsed.username or parsed.password:
        return "", None
    hostname = (parsed.hostname or "").lower()
    try:
        port = parsed.port
    except ValueError:
        return "", None
    return hostname, port


class SecurityPolicy:
    """Enforces loopback Host/Origin checks, token/session/CSRF auth, and path jails."""

    def __init__(
        self,
        *,
        allowed_roots: list[Path],
        allowed_files: list[Path] | None = None,
        token: str | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._allowed_roots: list[Path] = [Path(p).resolve(strict=False) for p in allowed_roots]
        self._allowed_files: set[Path] = {
            Path(p).resolve(strict=False) for p in (allowed_files or [])
        }
        self._bootstrap_token = token if token else secrets.token_urlsafe(24)
        self._csrf_token = secrets.token_urlsafe(24)
        self._sessions: set[str] = set()

    @property
    def bootstrap_token(self) -> str:
        return self._bootstrap_token

    @property
    def csrf_token(self) -> str:
        return self._csrf_token

    @property
    def session_cookie_name(self) -> str:
        return SESSION_COOKIE_NAME

    def validate_host(self, host_header: str | None, bound_port: int) -> None:
        """Reject non-loopback or mismatched-port Host headers (anti-DNS-rebinding)."""
        if not host_header:
            raise GuiError(403, "INVALID_HOST", "Missing Host header")
        hostname, port = _parse_host_port(host_header)
        if hostname not in LOOPBACK_HOSTS or (port is not None and port != bound_port):
            raise GuiError(403, "INVALID_HOST", f"Disallowed Host header: {host_header!r}")
        if port is None and bound_port not in (80,):
            raise GuiError(403, "INVALID_HOST", f"Host header missing expected port {bound_port}")

    def validate_origin(self, origin_header: str | None, bound_port: int) -> None:
        """Require exact loopback Origin matching the bound port on mutating requests."""
        if not origin_header:
            raise GuiError(403, "INVALID_ORIGIN", "Missing Origin header on POST request")
        parsed = urlparse(origin_header.strip())
        if parsed.scheme != "http" or parsed.path not in ("", "/"):
            raise GuiError(403, "INVALID_ORIGIN", f"Disallowed Origin header: {origin_header!r}")
        hostname = (parsed.hostname or "").lower()
        try:
            port = parsed.port
        except ValueError:
            raise GuiError(403, "INVALID_ORIGIN", f"Invalid Origin port: {origin_header!r}") from None
        if hostname not in LOOPBACK_HOSTS or port != bound_port:
            raise GuiError(403, "INVALID_ORIGIN", f"Origin does not match loopback port {bound_port}")

    def exchange_bootstrap_token(self, token: str) -> tuple[str, str]:
        """Verify bootstrap token and mint a session cookie value + CSRF token."""
        if not isinstance(token, str) or not hmac.compare_digest(token.strip(), self._bootstrap_token):
            raise GuiError(401, "INVALID_TOKEN", "Invalid bootstrap session token")
        cookie_value = secrets.token_urlsafe(32)
        with self._lock:
            self._sessions.add(cookie_value)
        return cookie_value, self._csrf_token

    def verify_session(self, cookie_header: str | None, token_header: str | None = None) -> bool:
        """Verify session cookie or explicit bootstrap token header."""
        if token_header and hmac.compare_digest(token_header.strip(), self._bootstrap_token):
            return True
        if not cookie_header:
            return False
        cookie = SimpleCookie()
        try:
            cookie.load(cookie_header)
        except (CookieError, ValueError):
            return False
        morsel = cookie.get(SESSION_COOKIE_NAME)
        if morsel is None:
            return False
        candidate = morsel.value
        with self._lock:
            return any(hmac.compare_digest(candidate, valid) for valid in self._sessions)

    def verify_csrf(self, csrf_header: str | None) -> bool:
        """Constant-time check for the X-CSRF-Token header."""
        if not csrf_header:
            return False
        return hmac.compare_digest(csrf_header.strip(), self._csrf_token)

    def authorize_file(self, path: Path) -> Path:
        """Resolve and explicitly authorize a single file path."""
        resolved = Path(path).resolve(strict=False)
        with self._lock:
            self._allowed_files.add(resolved)
        return resolved

    def authorize_root(self, path: Path) -> Path:
        """Resolve and authorize a directory root."""
        resolved = Path(path).resolve(strict=False)
        with self._lock:
            if resolved not in self._allowed_roots:
                self._allowed_roots.append(resolved)
        return resolved

    def _is_authorized(self, resolved: Path) -> bool:
        with self._lock:
            if resolved in self._allowed_files:
                return True
            return any(resolved.is_relative_to(root) for root in self._allowed_roots)

    def resolve_authorized_path(
        self,
        raw_path: str | Path,
        *,
        expect_dir: bool = False,
    ) -> Path:
        """Resolve path canonically and reject symlink escapes outside authorized roots."""
        text = str(raw_path).strip()
        if not text or "\x00" in text:
            raise GuiError(400, "INVALID_PATH", "Path must be a non-empty valid path string")
        candidate = Path(text).expanduser()
        resolved = candidate.resolve(strict=False)
        if not self._is_authorized(resolved):
            raise GuiError(
                403,
                "PATH_FORBIDDEN",
                "Path resolves outside authorized local directories",
            )
        if not resolved.exists():
            raise GuiError(404, "PATH_NOT_FOUND", f"Path does not exist: {candidate.name}")
        if expect_dir and not resolved.is_dir():
            raise GuiError(400, "INVALID_PATH_TYPE", f"Expected a directory: {candidate.name}")
        if not expect_dir and not resolved.is_file():
            raise GuiError(400, "INVALID_PATH_TYPE", f"Expected a regular file: {candidate.name}")
        return resolved


__all__ = [
    "CSP_HEADER",
    "LOOPBACK_HOSTS",
    "SESSION_COOKIE_NAME",
    "SecurityPolicy",
    "validate_loopback_host",
]
