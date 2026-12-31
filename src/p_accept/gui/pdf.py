"""Lock-serialized PyMuPDF inspection, bounded PNG LRU rendering, and page-limit checks."""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
import threading
from typing import Any

import pymupdf

from p_accept.blind import blind_pdf_file
from p_accept.cli import resolve_evaluation_page_limit
from p_accept.gui.contracts import GuiError

MIN_WIDTH = 240
MAX_WIDTH = 1600
MAX_PIXELS = 4_200_000


def main_body_page_count(path: Path) -> int:
    """Reuse the CLI's geometry-aware count across registration, previews and launch."""
    stat = path.stat()
    return _cached_body_count(path, (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


@lru_cache(maxsize=32)
def _cached_body_count(path: Path, version: tuple[int, ...]) -> int:
    # Cache only the count, never the manuscript text or the pool's mutable page limit.
    return int(blind_pdf_file(path).metadata["main_body_pages"])


class PdfService:
    """Thread-safe PDF inspector and bounded LRU page renderer."""

    def __init__(self, max_pages: int = 12, max_bytes: int = 32 * 1024 * 1024) -> None:
        self._max_pages = max(1, int(max_pages))
        self._max_bytes = max(1024 * 1024, int(max_bytes))
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, int, int, int, int], bytes] = OrderedDict()
        self._cache_bytes = 0

    def inspect(self, path: Path) -> dict[str, Any]:
        """Inspect a PDF file and return page counts, title, and page-1 geometry."""
        pdf_path = _validate_pdf_path(path)
        with self._lock:
            try:
                with pymupdf.open(str(pdf_path)) as doc:
                    page_count = len(doc)
                    meta = doc.metadata or {}
                    title = str(meta.get("title") or "").strip()
                    width_pt, height_pt = 0.0, 0.0
                    if page_count > 0:
                        rect = doc[0].rect
                        width_pt, height_pt = round(float(rect.width), 2), round(float(rect.height), 2)
                main_body = main_body_page_count(pdf_path)
            except (RuntimeError, ValueError, OSError) as exc:
                raise GuiError(422, "PDF_INVALID", f"Unable to extract manuscript text from {pdf_path.name}.") from exc
        return {
            "pages": page_count,
            "main_body_pages": int(main_body),
            "title": title,
            "width_pt": width_pt,
            "height_pt": height_pt,
        }

    def render_page_png(self, path: Path, page_num: int, *, width: int = 960) -> bytes:
        """Render a 1-based PDF page as PNG bytes using a bounded LRU cache."""
        pdf_path = _validate_pdf_path(path)
        try:
            page_idx = int(page_num) - 1
        except (TypeError, ValueError) as exc:
            raise GuiError(400, "INVALID_PAGE", f"Invalid page number: {page_num!r}", field="page") from exc
        clamped_w = max(MIN_WIDTH, min(MAX_WIDTH, int(width)))
        stat = pdf_path.stat()
        key = (str(pdf_path.resolve()), stat.st_mtime_ns, stat.st_size, page_idx, clamped_w)

        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached
            png = self._render_unlocked(pdf_path, page_idx, clamped_w)
            self._store_unlocked(key, png)
            return png

    def page_check(
        self,
        path: Path,
        *,
        venue: str,
        year: int | None = None,
        main_page_limit: int | None = None,
        refs_dir: Path | None = None,
        ref_venue: str | None = None,
    ) -> dict[str, Any]:
        """Compare PDF main-body page count against the venue page-limit gate (`limit - 2`)."""
        limit = resolve_evaluation_page_limit(
            venue, year, main_page_limit=main_page_limit, refs_dir=refs_dir, ref_venue=ref_venue,
        )
        if path.suffix.lower() != ".pdf":
            return {
                "total_pages": None,
                "main_body_pages": None,
                "limit": int(limit) if limit is not None else None,
                "will_reject": False,
                "status": "not_applicable",
                "message": "Page-limit gate applies to PDF manuscripts only.",
            }
        info = self.inspect(path)
        total = int(info["pages"])
        main_body = int(info["main_body_pages"])
        if limit is None:
            return {
                "total_pages": total,
                "main_body_pages": main_body,
                "limit": None,
                "will_reject": False,
                "status": "no_limit",
                "message": f"{total} total pages (~{main_body} main-body). No page limit applies to this evaluation.",
            }
        lim = int(limit)
        gate = lim - 2
        will_reject = main_body < gate
        if will_reject:
            status = "reject"
            msg = (
                f"Main body (~{main_body} pp, {total} total) is below the {venue} reject gate "
                f"({gate} pp = limit {lim} − 2); evaluation will exit at 0 LLM tokens."
            )
        elif main_body > lim:
            status = "warn"
            msg = (
                f"Main body (~{main_body} pp, {total} total) exceeds the {lim}-page {venue} main-body limit "
                f"(clears minimum-length gate {gate} pp; check if references or appendices were counted)."
            )
        else:
            status = "ok"
            msg = (
                f"Main body (~{main_body} pp, {total} total) fits the {lim}-page {venue} limit "
                f"(minimum-length gate: {gate} pp)."
            )
        return {
            "total_pages": total,
            "main_body_pages": main_body,
            "limit": lim,
            "will_reject": will_reject,
            "status": status,
            "message": msg,
        }

    def _render_unlocked(self, pdf_path: Path, page_idx: int, width: int) -> bytes:
        try:
            with pymupdf.open(str(pdf_path)) as doc:
                if page_idx < 0 or page_idx >= len(doc):
                    raise GuiError(
                        404,
                        "PAGE_OUT_OF_RANGE",
                        f"Page {page_idx + 1} is out of range (1..{len(doc)}).",
                        field="page",
                    )
                page = doc[page_idx]
                rect = page.rect
                scale = width / max(float(rect.width), 1.0)
                est_pixels = (rect.width * scale) * (rect.height * scale)
                if est_pixels > MAX_PIXELS:
                    scale *= (MAX_PIXELS / est_pixels) ** 0.5
                pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                return pix.tobytes("png")
        except GuiError:
            raise
        except (RuntimeError, ValueError, OSError) as exc:
            raise GuiError(422, "PDF_RENDER_FAILED", f"Failed to render page {page_idx + 1}: {exc}") from exc

    def _store_unlocked(self, key: tuple[str, int, int, int, int], data: bytes) -> None:
        if len(data) > self._max_bytes:
            return
        self._cache[key] = data
        self._cache_bytes += len(data)
        self._cache.move_to_end(key)
        while len(self._cache) > self._max_pages or self._cache_bytes > self._max_bytes:
            _, evicted = self._cache.popitem(last=False)
            self._cache_bytes -= len(evicted)


def _validate_pdf_path(path: Path) -> Path:
    if not path.exists() or not path.is_file():
        raise GuiError(404, "FILE_NOT_FOUND", f"PDF not found: {path.name}")
    if path.suffix.lower() != ".pdf":
        raise GuiError(415, "NOT_A_PDF", f"Expected a PDF file, got {path.suffix or 'unknown'}.")
    return path
