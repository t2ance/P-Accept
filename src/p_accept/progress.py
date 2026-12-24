"""Optional JSONL progress sidecar emitter for the P-Accept GUI workbench.

All emit helpers are strict no-ops when ``P_ACCEPT_PROGRESS_FILE`` is unset
and no explicit ``progress_file`` is supplied. When enabled, each event is
appended as a single flushed JSON line protected by an in-process thread lock
and best-effort POSIX file lock.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

PROGRESS_ENV_VAR = "P_ACCEPT_PROGRESS_FILE"
STAGE_IDS: tuple[str, ...] = (
    "preflight",
    "peers",
    "blinding",
    "stage_a",
    "stage_b",
    "sanity",
    "stage_c1",
    "stage_c2",
    "stage_c3",
    "stage_d",
    "stage_2",
    "pdf_render",
)
STAGE_STATES: tuple[str, ...] = (
    "pending",
    "running",
    "completed",
    "skipped",
    "failed",
    "cancelled",
)

_LOCK = threading.Lock()


@dataclass(frozen=True)
class ProgressEvent:
    """Structured progress record written to the sidecar JSONL stream."""

    stage: str
    state: str
    message: str = ""
    completed: int | None = None
    total: int | None = None
    unit: str | None = None
    source: str = "sidecar"
    kind: str = "stage"  # "stage" | "log" | "state" | "artifact"
    meta: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        """Serialize this event with schema version and UTC timestamp."""
        return {
            "v": 1,
            "ts": datetime.now(timezone.utc).isoformat(),
            "stage": self.stage,
            "state": self.state,
            "message": self.message,
            "completed": self.completed,
            "total": self.total,
            "unit": self.unit,
            "source": self.source,
            "kind": self.kind,
            "meta": dict(self.meta),
        }


def _resolve_target(progress_file: Path | str | None) -> Path | None:
    raw = progress_file if progress_file is not None else os.environ.get(PROGRESS_ENV_VAR)
    if raw is None:
        return None
    text = str(raw).strip()
    return Path(text) if text else None


def _append_jsonl_line(target: Path, line: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with target.open("a", encoding="utf-8") as fh:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                fh.write(line)
                fh.flush()
            finally:
                if fcntl is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def emit(event: ProgressEvent, *, progress_file: Path | str | None = None) -> None:
    """Append a progress event to the configured JSONL sidecar if enabled."""
    target = _resolve_target(progress_file)
    if target is None:
        return
    try:
        line = json.dumps(event.to_record(), ensure_ascii=False) + "\n"
        _append_jsonl_line(target, line)
    except (OSError, TypeError, ValueError) as exc:
        print(f"WARNING: Failed to emit progress event: {exc}", file=sys.stderr)


def emit_stage(stage: str, state: str, message: str = "", **kwargs: Any) -> None:
    """Convenience helper to emit a stage event when progress tracking is active."""
    progress_file = kwargs.pop("progress_file", None)
    if _resolve_target(progress_file) is None:
        return
    meta = dict(kwargs.pop("meta", {}) or {})
    event = ProgressEvent(stage=stage, state=state, message=message, meta=meta, **kwargs)
    emit(event, progress_file=progress_file)


__all__ = [
    "PROGRESS_ENV_VAR",
    "STAGE_IDS",
    "STAGE_STATES",
    "ProgressEvent",
    "emit",
    "emit_stage",
]
