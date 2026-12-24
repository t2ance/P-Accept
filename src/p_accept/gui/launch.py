"""CLI launcher for the P-Accept local GUI workbench (foreground & detached)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import webbrowser

from p_accept.gui.contracts import GuiError, LaunchConfig
from p_accept.gui.security import validate_loopback_host
from p_accept.gui.server import create_server

_READY_TIMEOUT_S = 8.0
_READY_POLL_S = 0.05


def add_gui_parser(subparsers: Any) -> argparse.ArgumentParser:
    """Register the ``p-accept gui`` subcommand on the main CLI parser."""
    p = subparsers.add_parser("gui", help="Launch the local-first HTML GUI workbench")
    p.add_argument("--host", default="127.0.0.1", help="Loopback bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=0, help="Port to bind (default: 0 for OS-assigned idle port)")
    p.add_argument(
        "--open",
        dest="open_browser",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Open the GUI URL in the default browser (default: --open)",
    )
    p.add_argument("--candidate", default=None, help="Optional candidate PDF or Markdown path to prefill")
    p.add_argument("--refs-dir", default=None, help="Optional local reference PDFs folder to prefill")
    p.add_argument("--venue", default=None, help="Optional target conference acronym to prefill")
    p.add_argument("--year", type=int, default=None, help="Optional target submission year to prefill")
    p.add_argument("--report", default=None, help="Optional existing evaluation JSON report to load")
    p.add_argument("--workspace", default=".p_accept_gui", help="GUI workspace directory (default: .p_accept_gui)")
    p.add_argument("--background", action="store_true", help="Run detached in background and exit once ready")
    p.add_argument("--ready-file", default=None, help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_gui)
    return p


def _build_launch_config(args: argparse.Namespace) -> LaunchConfig:
    host = validate_loopback_host(str(getattr(args, "host", "127.0.0.1")))
    port = int(getattr(args, "port", 0))
    if not (0 <= port <= 65535):
        raise GuiError(400, "INVALID_PORT", f"Port must be in [0, 65535], got {port}", field="port")
    return LaunchConfig(
        host=host,
        port=port,
        workspace=Path(str(getattr(args, "workspace", ".p_accept_gui"))),
        open_browser=bool(getattr(args, "open_browser", True)),
        background=bool(getattr(args, "background", False)),
        candidate=Path(args.candidate) if getattr(args, "candidate", None) else None,
        refs_dir=Path(args.refs_dir) if getattr(args, "refs_dir", None) else None,
        venue=str(args.venue).strip() if getattr(args, "venue", None) else None,
        year=int(args.year) if getattr(args, "year", None) is not None else None,
        report=Path(args.report) if getattr(args, "report", None) else None,
        cwd=Path.cwd(),
    )


def _write_ready_file(ready_path: Path, payload: dict[str, Any]) -> None:
    ready_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ready_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp_path, ready_path)


def _tail_text(path: Path, max_bytes: int = 2048) -> str:
    if not path.is_file():
        return ""
    data = path.read_bytes()
    return data[-max_bytes:].decode("utf-8", errors="replace").strip()


def _child_cmd(cfg: LaunchConfig, ready_path: Path) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "p_accept.cli",
        "gui",
        "--host",
        cfg.host,
        "--port",
        str(cfg.port),
        "--no-open",
        "--workspace",
        str(cfg.workspace),
        "--ready-file",
        str(ready_path),
    ]
    if cfg.candidate is not None:
        cmd.extend(["--candidate", str(cfg.candidate)])
    if cfg.refs_dir is not None:
        cmd.extend(["--refs-dir", str(cfg.refs_dir)])
    if cfg.venue:
        cmd.extend(["--venue", cfg.venue])
    if cfg.year is not None:
        cmd.extend(["--year", str(cfg.year)])
    if cfg.report is not None:
        cmd.extend(["--report", str(cfg.report)])
    return cmd


def _wait_for_ready(proc: subprocess.Popen[Any], ready_path: Path, log_path: Path) -> dict[str, Any]:
    deadline = time.monotonic() + _READY_TIMEOUT_S
    while time.monotonic() < deadline:
        if ready_path.is_file():
            try:
                data = json.loads(ready_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("url") and data.get("port"):
                    return data
            except (OSError, json.JSONDecodeError):
                pass
        if proc.poll() is not None:
            tail = _tail_text(log_path)
            raise RuntimeError(f"GUI child exited early (code {proc.returncode}). {tail}")
        time.sleep(_READY_POLL_S)
    proc.terminate()
    tail = _tail_text(log_path)
    raise RuntimeError(f"Timed out waiting {_READY_TIMEOUT_S:.0f}s for GUI readiness. {tail}")


def _launch_background(cfg: LaunchConfig) -> int:
    workspace = cfg.workspace.expanduser()
    if not workspace.is_absolute():
        workspace = cfg.cwd / workspace
    workspace = workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    log_path = workspace / "gui_server.log"

    with tempfile.NamedTemporaryFile(prefix="p_accept_gui_ready_", suffix=".json", delete=False) as tf:
        ready_path = Path(tf.name)
    ready_path.unlink(missing_ok=True)

    try:
        with log_path.open("ab") as log_fh:
            proc = subprocess.Popen(
                _child_cmd(cfg, ready_path),
                cwd=str(cfg.cwd),
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=log_fh,
                start_new_session=True,
                close_fds=True,
            )
        info = _wait_for_ready(proc, ready_path, log_path)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        ready_path.unlink(missing_ok=True)

    url = str(info["url"])
    pid = int(info.get("pid", proc.pid))
    if cfg.open_browser:
        webbrowser.open(url)
    print(f"P-Accept GUI ready: {url} (pid {pid})", flush=True)
    return 0


def _serve_foreground(cfg: LaunchConfig, ready_file: str | None) -> int:
    server, ctx = create_server(cfg)
    url = f"http://{cfg.host}:{ctx.bound_port}/#token={ctx.security.bootstrap_token}"
    pid = os.getpid()

    if ready_file:
        _write_ready_file(
            Path(ready_file),
            {
                "url": url,
                "port": ctx.bound_port,
                "pid": pid,
                "workspace": str(ctx.workspace),
                "started_at": datetime.now(timezone.utc).isoformat(),
            },
        )

    def _request_shutdown(_signum: int, _frame: Any) -> None:
        if not ctx.shutdown_event.is_set():
            ctx.shutdown_event.set()
            threading.Thread(target=server.shutdown, daemon=True).start()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _request_shutdown)

    print(f"P-Accept GUI ready: {url} (pid {pid})", flush=True)
    if cfg.open_browser and not ready_file:
        webbrowser.open(url)

    try:
        server.serve_forever(poll_interval=0.25)
    finally:
        ctx.shutdown_event.set()
        ctx.broker.close_all()
        ctx.jobs.shutdown()
        server.server_close()
    return 0


def cmd_gui(args: argparse.Namespace) -> int:
    """Entry point for ``p-accept gui``."""
    try:
        cfg = _build_launch_config(args)
    except GuiError as exc:
        print(f"ERROR: {exc.message}", file=sys.stderr)
        return 2
    if cfg.background:
        return _launch_background(cfg)
    ready_file = getattr(args, "ready_file", None)
    return _serve_foreground(cfg, ready_file)


__all__ = ["add_gui_parser", "cmd_gui"]
