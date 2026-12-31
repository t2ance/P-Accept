"""In-memory per-job event broker with monotonic replay and bounded queues."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import queue
import threading
from typing import Any

_CLOSE_SENTINEL = object()


class Subscription:
    """Non-blocking bounded subscriber handle for a single job's event stream."""

    def __init__(
        self,
        job_id: str,
        *,
        maxsize: int = 256,
        truncated: bool = False,
        on_close: Any = None,
    ) -> None:
        self.job_id = job_id
        self.truncated = truncated
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=maxsize)
        self._closed = threading.Event()
        self._on_close = on_close
        self.dropped = 0

    def push(self, event: dict[str, Any]) -> None:
        """Enqueue without blocking producers; drop oldest item if queue is full."""
        if self._closed.is_set():
            return
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(event)
            except queue.Full:
                self.dropped += 1

    def get(self, timeout: float = 15.0) -> dict[str, Any] | None:
        """Return next queued event, or ``None`` on timeout or close."""
        if self._closed.is_set() and self._queue.empty():
            return None
        try:
            event = self._queue.get(timeout=timeout)
        except queue.Empty:
            return None
        if event is _CLOSE_SENTINEL:
            return None
        return event

    def close(self) -> None:
        """Mark closed, wake blocked consumers, and detach from the owning broker."""
        if self._closed.is_set():
            return
        self._closed.set()
        try:
            self._queue.put_nowait(_CLOSE_SENTINEL)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(_CLOSE_SENTINEL)
            except queue.Full:
                pass
        if callable(self._on_close):
            self._on_close(self)

    @property
    def closed(self) -> bool:
        return self._closed.is_set()


class EventBroker:
    """Pub/sub broker stamping monotonic sequence numbers for SSE replay."""

    def __init__(self, *, max_history: int = 512) -> None:
        self._max_history = max(1, int(max_history))
        self._lock = threading.Lock()
        self._history: dict[str, deque[dict[str, Any]]] = {}
        self._next_seq: dict[str, int] = {}
        self._subs: dict[str, list[Subscription]] = {}

    def publish(self, job_id: str, event: dict[str, Any]) -> dict[str, Any]:
        """Stamp seq/ts/v/job_id, store in bounded history, and fan out."""
        with self._lock:
            seq = self._next_seq.get(job_id, 1)
            self._next_seq[job_id] = seq + 1
            stamped = dict(event)
            stamped.update(
                {
                    "v": 1,
                    "job_id": job_id,
                    "seq": seq,
                    "ts": stamped.get("ts") or datetime.now(timezone.utc).isoformat(),
                }
            )
            buf = self._history.setdefault(job_id, deque(maxlen=self._max_history))
            buf.append(stamped)
            subs = list(self._subs.get(job_id, ()))
        for sub in subs:
            sub.push(stamped)
        return stamped

    def _history_unlocked(self, job_id: str, since_seq: int) -> tuple[list[dict[str, Any]], bool]:
        buf = self._history.get(job_id)
        if not buf:
            next_seq = self._next_seq.get(job_id, 1)
            return [], since_seq > 0 and since_seq < next_seq - 1
        first_seq = int(buf[0]["seq"])
        truncated = (since_seq > 0 and first_seq > since_seq + 1) or (
            since_seq == 0 and first_seq > 1
        )
        events = [ev for ev in buf if int(ev["seq"]) > since_seq]
        return events, truncated

    def history(self, job_id: str, *, since_seq: int = 0) -> tuple[list[dict[str, Any]], bool]:
        """Return buffered events strictly after ``since_seq`` and a truncation flag."""
        with self._lock:
            return self._history_unlocked(job_id, max(0, int(since_seq)))

    def subscribe(self, job_id: str, *, since_seq: int = 0) -> Subscription:
        """Subscribe atomically with replay of buffered events after ``since_seq``."""
        target_seq = max(0, int(since_seq))

        def _detach(sub: Subscription) -> None:
            with self._lock:
                listeners = self._subs.get(job_id)
                if listeners and sub in listeners:
                    listeners.remove(sub)

        with self._lock:
            missed, truncated = self._history_unlocked(job_id, target_seq)
            sub = Subscription(
                job_id,
                maxsize=max(256, self._max_history),
                truncated=truncated,
                on_close=_detach,
            )
            for ev in missed:
                sub.push(ev)
            self._subs.setdefault(job_id, []).append(sub)
        return sub

    def close_all(self) -> None:
        """Close every active subscription during graceful server shutdown."""
        with self._lock:
            all_subs = [sub for listeners in self._subs.values() for sub in list(listeners)]
            self._subs.clear()
        for sub in all_subs:
            sub.close()


__all__ = ["EventBroker", "Subscription"]
