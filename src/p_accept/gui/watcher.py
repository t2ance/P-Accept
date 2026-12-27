"""Background watcher tailing progress.jsonl, subagent staging dirs, cache, and report artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any, Callable

STAGE_NAME_MAP: dict[str, str] = {
    "stage_a": "stage_a",
    "stage_a_v41": "stage_a",
    "stage_a_ruler": "stage_a",
    "stage_a_rubric": "stage_a",
    "stage_b": "stage_b",
    "stage_c_prosecutor": "stage_c1",
    "stage_c_defender": "stage_c2",
    "stage_c_isolated_pd": "stage_c1",
    "stage_c": "stage_c3",
}

ACTIVE_POLL_S = 0.5
IDLE_POLL_S = 2.0
IDLE_THRESHOLD_TICKS = 10


class JobWatcher:
    """Daemon thread reconciling sidecar JSONL events with disk-staged subagent artifacts."""

    def __init__(
        self,
        job_paths: dict[str, Path],
        *,
        on_event: Callable[[dict[str, Any]], None],
        on_cache_count: Callable[[int], None],
        on_report_ready: Callable[[Path], None],
        can_finalize_report: Callable[[], bool] | None = None,
        report_settle_s: float = 1.5,
    ) -> None:
        self._paths = job_paths
        self._on_event = on_event
        self._on_cache_count = on_cache_count
        self._on_report_ready = on_report_ready
        self._can_finalize_report = can_finalize_report
        self._report_settle_s = max(0.0, float(report_settle_s))
        self._stop = threading.Event()
        self._progress_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._progress_offset = 0
        self._progress_partial = ""
        self._last_task_sig: tuple[str, int, int] | None = None
        self._last_cache_count = -1
        self._report_notified = False
        self._pdf_render_running = False
        self._artifact_ready = False
        self._report_first_seen_mono: float | None = None
        self._idle_ticks = 0

    def start(self) -> None:
        """Start the watcher thread idempotently."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Signal the watcher loop to exit cleanly."""
        self._stop.set()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def flush_progress(self) -> bool:
        """Drain any unread progress.jsonl lines safely under the progress lock."""
        return self._tail_progress_jsonl()

    def poll_once(self) -> bool:
        """Run one reconciliation pass; returns True if new activity was observed."""
        active = False
        if self._tail_progress_jsonl():
            active = True
        if self._check_subagent_staging():
            active = True
        if self._check_cache_hits():
            active = True
        if self._check_report_ready():
            active = True
        return active

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                had_activity = self.poll_once()
            except OSError:
                had_activity = False
            if had_activity:
                self._idle_ticks = 0
                wait_s = ACTIVE_POLL_S
            else:
                self._idle_ticks += 1
                wait_s = IDLE_POLL_S if self._idle_ticks >= IDLE_THRESHOLD_TICKS else ACTIVE_POLL_S
            self._stop.wait(wait_s)

    def _tail_progress_jsonl(self) -> bool:
        path = self._paths["progress_file"]
        events: list[dict[str, Any]] = []
        with self._progress_lock:
            if not path.is_file():
                return False
            size = path.stat().st_size
            if size < self._progress_offset:
                self._progress_offset = 0
                self._progress_partial = ""
            if size == self._progress_offset:
                return False
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                fh.seek(self._progress_offset)
                chunk = fh.read()
                self._progress_offset = fh.tell()
            if not chunk:
                return False
            combined = self._progress_partial + chunk
            lines = combined.splitlines(keepends=True)
            if lines and not lines[-1].endswith("\n"):
                self._progress_partial = lines.pop()
            else:
                self._progress_partial = ""
            for line in lines:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    ev = json.loads(raw)
                except ValueError:
                    continue
                if isinstance(ev, dict):
                    self._record_progress_state(ev)
                    events.append(ev)
        for ev in events:
            self._on_event(ev)
        return bool(events)

    def _record_progress_state(self, ev: dict[str, Any]) -> None:
        kind = str(ev.get("kind") or "")
        stage = str(ev.get("stage") or "")
        state = str(ev.get("state") or "")
        if kind == "artifact":
            self._artifact_ready = True
            self._pdf_render_running = False
        elif stage == "pdf_render":
            if state == "running":
                self._pdf_render_running = True
            elif state in {"completed", "skipped"}:
                self._pdf_render_running = False
                self._artifact_ready = True

    def _check_subagent_staging(self) -> bool:
        sub_dir = self._paths["subagent_dir"]
        tasks_path = sub_dir / "tasks.json"
        if not tasks_path.is_file():
            return False
        try:
            bundle = json.loads(tasks_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        raw_stage = str(bundle.get("stage") or "").strip()
        stage_id = STAGE_NAME_MAP.get(raw_stage)
        tasks = bundle.get("tasks")
        if not stage_id or not isinstance(tasks, list):
            return False
        total = len(tasks)
        out_dir = sub_dir / "staged_outputs" / raw_stage
        done = sum(1 for p in out_dir.glob("*.json") if p.is_file()) if out_dir.is_dir() else 0
        sig = (stage_id, done, total)
        if sig == self._last_task_sig:
            return False
        self._last_task_sig = sig
        state = "completed" if total > 0 and done >= total else "running"
        self._on_event({
            "kind": "stage",
            "stage": stage_id,
            "state": state,
            "completed": done,
            "total": total,
            "unit": "tasks",
            "source": "watcher",
            "message": f"Subagent {raw_stage}: {done}/{total} task(s) staged",
        })
        return True

    def _check_cache_hits(self) -> bool:
        cache_path = self._paths["cache_file"]
        if not cache_path.is_file():
            return False
        try:
            with cache_path.open("rb") as fh:
                count = sum(1 for line in fh if line.strip())
        except OSError:
            return False
        if count == self._last_cache_count:
            return False
        self._last_cache_count = count
        self._on_cache_count(count)
        return True

    def _check_report_ready(self) -> bool:
        if self._report_notified:
            return False
        if self._can_finalize_report is not None and not self._can_finalize_report():
            return False
        report_json = self._paths["report_json"]
        if not report_json.is_file() or report_json.stat().st_size == 0:
            self._report_first_seen_mono = None
            return False
        try:
            data = json.loads(report_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._report_first_seen_mono = None
            return False
        if not isinstance(data, dict) or not ("calibration" in data or "protocol_audit" in data):
            self._report_first_seen_mono = None
            return False
        with self._progress_lock:
            pdf_render_running = self._pdf_render_running
            artifact_ready = self._artifact_ready
        if pdf_render_running and not artifact_ready:
            return False
        if not artifact_ready:
            report_pdf = self._paths.get("report_pdf")
            has_pdf = report_pdf is not None and report_pdf.is_file() and report_pdf.stat().st_size > 0
            if not has_pdf:
                now = time.monotonic()
                if self._report_first_seen_mono is None:
                    self._report_first_seen_mono = now
                    return False
                if now - self._report_first_seen_mono < self._report_settle_s:
                    return False
        self._report_notified = True
        self._on_report_ready(report_json)
        return True
