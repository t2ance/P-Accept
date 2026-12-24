"""Pure-stdlib loopback HTTP + SSE server for the P-Accept local GUI workbench."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
import threading
import traceback
from typing import Any
from urllib.parse import parse_qs, urlparse

from p_accept.gui.api import dispatch_api
from p_accept.gui.contracts import GuiError, LaunchConfig
from p_accept.gui.events import EventBroker
from p_accept.gui.security import CSP_HEADER, SecurityPolicy, validate_loopback_host

STATIC_DIR = Path(__file__).resolve().parent / "static"
_CHUNK_BYTES = 64 * 1024
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")

_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".pdf": "application/pdf",
    ".md": "text/markdown; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".ico": "image/x-icon",
}


@dataclass
class AppContext:
    """Shared runtime container injected into every HTTP handler."""

    config: LaunchConfig
    workspace: Path
    security: SecurityPolicy
    broker: EventBroker
    files: Any
    pdf: Any
    catalog: Any
    preflight: Any
    reports: Any
    jobs: Any
    prefill: dict[str, Any] = field(default_factory=dict)
    shutdown_event: threading.Event = field(default_factory=threading.Event)
    bound_port: int = 0
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r'[\r\n"\\]', "_", name).strip()
    return cleaned or "file"


def _mime_for(path: Path) -> str:
    return _MIME_TYPES.get(path.suffix.lower(), "application/octet-stream")


def _parse_range(header: str, size: int) -> tuple[int, int] | None:
    if size <= 0:
        return None
    m = _RANGE_RE.match(header.strip())
    if not m:
        return None
    start_s, end_s = m.group(1), m.group(2)
    if not start_s and not end_s:
        return None
    if not start_s:
        suffix = int(end_s)
        if suffix <= 0:
            return None
        return max(0, size - suffix), size - 1
    start = int(start_s)
    end = int(end_s) if end_s else size - 1
    if start >= size or end < start:
        return None
    return start, min(end, size - 1)


def _init_prefill(
    config: LaunchConfig,
    files: Any,
    reports: Any,
    security: SecurityPolicy,
) -> dict[str, Any]:
    prefill: dict[str, Any] = {
        "candidate_id": None,
        "refs_id": None,
        "venue": config.venue,
        "year": config.year,
        "report_id": None,
    }
    if config.candidate is not None:
        cand_path = config.candidate.expanduser().resolve()
        security.authorize_file(cand_path)
        prefill["candidate_id"] = files.register_path(cand_path, role="candidate")["id"]
    if config.refs_dir is not None:
        refs_path = config.refs_dir.expanduser().resolve()
        security.authorize_root(refs_path)
        prefill["refs_id"] = files.register_path(refs_path, role="refs_dir")["id"]
    if config.report is not None:
        rep_path = config.report.expanduser().resolve()
        security.authorize_file(rep_path)
        security.authorize_root(rep_path.parent)
        rec = files.register_path(rep_path, role="report_json")
        loaded = reports.load_report(rec["id"])
        prefill["report_id"] = loaded["report_id"]
    return prefill


def _examples_root() -> Path | None:
    repo_root = Path(__file__).resolve().parents[3]
    cand = repo_root / "examples"
    return cand if cand.is_dir() else None


def build_app_context(config: LaunchConfig, *, token: str | None = None) -> AppContext:
    """Wire SecurityPolicy, EventBroker, and all backend-domain services."""
    from p_accept.gui.catalog import CatalogService
    from p_accept.gui.files import FileRegistry
    from p_accept.gui.jobs import JobManager
    from p_accept.gui.pdf import PdfService
    from p_accept.gui.preflight import PreflightService
    from p_accept.gui.reports import ReportService

    cwd = config.cwd.expanduser().resolve()
    workspace = config.workspace.expanduser()
    if not workspace.is_absolute():
        workspace = cwd / workspace
    workspace = workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)

    allowed_roots = [cwd, workspace]
    ex_root = _examples_root()
    if ex_root is not None and ex_root not in allowed_roots:
        allowed_roots.append(ex_root)
    security = SecurityPolicy(allowed_roots=allowed_roots, token=token)
    broker = EventBroker(max_history=512)
    files = FileRegistry(workspace, security, cwd=cwd)
    pdf = PdfService()
    reports = ReportService(files, workspace)
    catalog = CatalogService(files, reports=reports)
    preflight = PreflightService(files, pdf)
    jobs = JobManager(workspace, files, preflight, reports, broker)
    prefill = _init_prefill(config, files, reports, security)

    return AppContext(
        config=config,
        workspace=workspace,
        security=security,
        broker=broker,
        files=files,
        pdf=pdf,
        catalog=catalog,
        preflight=preflight,
        reports=reports,
        jobs=jobs,
        prefill=prefill,
    )


class PAcceptHTTPServer(ThreadingHTTPServer):
    """Multi-threaded loopback HTTP server holding the shared AppContext."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], ctx: AppContext) -> None:
        self.ctx = ctx
        super().__init__(server_address, PAcceptRequestHandler)
        ctx.bound_port = int(self.server_address[1])


class PAcceptRequestHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 handler for static assets, JSON APIs, Range PDFs, and SSE."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    @property
    def ctx(self) -> AppContext:
        return self.server.ctx  # type: ignore[attr-defined]

    def _apply_common_headers(self, *, cache_control: str = "no-store") -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", CSP_HEADER)
        self.send_header("Cache-Control", cache_control)

    def send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        cache_ctrl = (extra_headers or {}).pop("Cache-Control", "no-store") if extra_headers else "no-store"
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self._apply_common_headers(cache_control=cache_ctrl)
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if data:
            self.wfile.write(data)

    def send_json(
        self,
        status: int,
        payload: Any,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_bytes(status, raw, "application/json; charset=utf-8", extra_headers=extra_headers)

    def _send_error(self, exc: GuiError) -> None:
        extra: dict[str, str] | None = None
        if self.command == "POST" and not getattr(self, "_body_consumed", False):
            self.close_connection = True
            extra = {"Connection": "close"}
        self.send_json(exc.status, exc.to_payload(), extra_headers=extra)

    def _handle_request(self, method: str) -> None:
        self._body_consumed = method != "POST"
        try:
            self.ctx.security.validate_host(self.headers.get("Host"), self.ctx.bound_port)
            path = urlparse(self.path).path
            if path.startswith("/api/"):
                dispatch_api(self, self.ctx, method)
                return
            if method != "GET":
                raise GuiError(405, "METHOD_NOT_ALLOWED", f"Unsupported method {method}")
            self._serve_static(path)
        except GuiError as exc:
            self._send_error(exc)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception:
            traceback.print_exc(file=sys.stderr)
            try:
                self._send_error(GuiError(500, "INTERNAL_ERROR", "Internal server error"))
            except OSError:
                self.close_connection = True

    def do_GET(self) -> None:  # noqa: N802
        self._handle_request("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle_request("POST")

    def _serve_static(self, req_path: str) -> None:
        static_root = STATIC_DIR.resolve()
        rel = "index.html" if req_path in ("", "/") else req_path.lstrip("/")
        if "\x00" in rel or any(part.startswith(".") for part in Path(rel).parts):
            raise GuiError(403, "PATH_FORBIDDEN", "Forbidden static path")
        target = (static_root / rel).resolve(strict=False)
        if not target.is_relative_to(static_root):
            raise GuiError(403, "PATH_FORBIDDEN", "Static path escapes bundle root")
        if not target.is_file():
            raise GuiError(404, "NOT_FOUND", f"Static asset not found: {req_path}")
        cache_ctrl = "no-store" if target.name == "index.html" else "no-cache"
        self.send_bytes(
            200,
            target.read_bytes(),
            _mime_for(target),
            extra_headers={"Cache-Control": cache_ctrl},
        )

    def serve_file_content(self, file_path: Path) -> None:
        """Stream a registered file with HTTP Range support for PDF seeking."""
        resolved = file_path.resolve(strict=False)
        if not resolved.exists():
            raise GuiError(404, "FILE_NOT_FOUND", "File no longer exists")
        if resolved.is_dir():
            raise GuiError(400, "IS_DIRECTORY", "Cannot stream a directory")
        size = resolved.stat().st_size
        content_type = _mime_for(resolved)
        range_hdr = self.headers.get("Range")
        disposition = f'inline; filename="{_safe_filename(resolved.name)}"'

        if range_hdr:
            parsed = _parse_range(range_hdr, size)
            if parsed is None:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self._apply_common_headers()
                self.end_headers()
                return
            start, end = parsed
            length = end - start + 1
            self.send_response(206)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(length))
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Disposition", disposition)
            self._apply_common_headers(cache_control="private, max-age=0")
            self.end_headers()
            self._stream_slice(resolved, start, length)
            return

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(size))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Disposition", disposition)
        self._apply_common_headers(cache_control="private, max-age=0")
        self.end_headers()
        self._stream_slice(resolved, 0, size)

    def _stream_slice(self, path: Path, start: int, length: int) -> None:
        remaining = length
        with path.open("rb") as fh:
            if start:
                fh.seek(start)
            while remaining > 0:
                chunk = fh.read(min(_CHUNK_BYTES, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _write_sse(self, event_name: str, data: dict[str, Any], *, event_id: int | None = None) -> None:
        lines: list[str] = []
        if event_id is not None:
            lines.append(f"id: {event_id}")
        lines.append(f"event: {event_name}")
        lines.append(f"data: {json.dumps(data, ensure_ascii=False)}")
        payload = ("\n".join(lines) + "\n\n").encode("utf-8")
        self.wfile.write(payload)
        self.wfile.flush()

    def serve_sse(self, job_id: str, qs: dict[str, list[str]]) -> None:
        """Stream job events via Server-Sent Events with Last-Event-ID replay."""
        snapshot = self.ctx.jobs.get_job(job_id)
        last_hdr = self.headers.get("Last-Event-ID")
        raw_since = last_hdr if last_hdr is not None else (qs.get("since", ["0"])[0])
        try:
            since_seq = max(0, int(str(raw_since).strip() or "0"))
        except ValueError:
            since_seq = 0

        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self._apply_common_headers(cache_control="no-cache")
        self.end_headers()

        sub = self.ctx.broker.subscribe(job_id, since_seq=since_seq)
        try:
            init_payload = dict(snapshot)
            if sub.truncated:
                init_payload["truncated"] = True
            self._write_sse("snapshot", init_payload)
            while not self.ctx.shutdown_event.is_set():
                ev = sub.get(timeout=15.0)
                if ev is None:
                    if sub.closed or self.ctx.shutdown_event.is_set():
                        break
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                ev_name = str(ev.get("kind") or "stage")
                ev_id = ev.get("seq") if isinstance(ev.get("seq"), int) else None
                self._write_sse(ev_name, ev, event_id=ev_id)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return
        finally:
            sub.close()


def create_server(config: LaunchConfig, *, token: str | None = None) -> tuple[PAcceptHTTPServer, AppContext]:
    """Validate loopback host and build a ready-to-serve GUI server pair."""
    host = validate_loopback_host(config.host)
    ctx = build_app_context(config, token=token)
    server = PAcceptHTTPServer((host, int(config.port)), ctx)
    return server, ctx


__all__ = [
    "STATIC_DIR",
    "AppContext",
    "PAcceptHTTPServer",
    "PAcceptRequestHandler",
    "build_app_context",
    "create_server",
]
