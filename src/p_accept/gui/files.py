"""Opaque file registry, streaming uploads, workspace discovery, and 0-token blind previews."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import secrets
import tempfile
import threading
from typing import Any, BinaryIO

import pymupdf

from p_accept.blind import (
    RawPaper,
    blind_paper,
    blind_pdf_file,
    render_blind_page_montages,
)
from p_accept.gui.contracts import GuiError
from p_accept.gui.pdf import main_body_page_count
from p_accept.gui.security import SecurityPolicy

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
ALLOWED_UPLOAD_EXTS: frozenset[str] = frozenset({".pdf", ".md", ".txt", ".json"})
ALLOWED_ROLES: frozenset[str] = frozenset({
    "candidate",
    "ref",
    "refs_dir",
    "oral_refs_dir",
    "report_json",
    "report_pdf",
    "report_md",
    "montage",
})
_SKIP_DIRS: frozenset[str] = frozenset({
    ".git", ".venv", "venv", ".p_accept_gui", ".p_accept_subagent",
    "__pycache__", "node_modules", ".pytest_cache", ".mypy_cache",
})
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_CHUNK_SIZE = 64 * 1024


def _quick_pdf_stats(path: Path) -> tuple[int | None, int | None]:
    if path.suffix.lower() != ".pdf" or not path.is_file():
        return None, None
    pages = None
    try:
        with pymupdf.open(str(path)) as doc:
            pages = len(doc)
        return pages, main_body_page_count(path)
    except (RuntimeError, ValueError, OSError):
        return pages, None


class FileRegistry:
    """Thread-safe registry mapping opaque `f_<hex>` IDs to authorized local paths."""

    def __init__(self, workspace: Path, security: SecurityPolicy, *, cwd: Path | None = None) -> None:
        self._workspace = Path(workspace).resolve()
        self._workspace.mkdir(parents=True, exist_ok=True)
        self._uploads_dir = self._workspace / "uploads"
        self._pools_dir = self._uploads_dir / "pools"
        self._previews_dir = self._workspace / "previews"
        self._uploads_dir.mkdir(parents=True, exist_ok=True)
        self._pools_dir.mkdir(parents=True, exist_ok=True)
        self._previews_dir.mkdir(parents=True, exist_ok=True)
        self.security = security
        self.security.authorize_root(self._workspace)
        self._cwd = Path(cwd or Path.cwd()).resolve()
        self._lock = threading.Lock()
        self._records: dict[str, dict[str, Any]] = {}
        self._by_path_role: dict[tuple[Path, str], str] = {}
        self._pools: dict[str, str] = {}  # pool_id -> refs_id

    def register_path(self, raw_path: str | Path, *, role: str) -> dict[str, Any]:
        """Authorize and register an existing file or directory under an opaque ID."""
        if role not in ALLOWED_ROLES:
            raise GuiError(400, "INVALID_ROLE", f"Unsupported file role: {role!r}", field="role")
        expect_dir = role in {"refs_dir", "oral_refs_dir"}
        resolved = self.security.resolve_authorized_path(raw_path, expect_dir=expect_dir)
        return self._store_path(resolved, role=role, inspect_pdf=(role == "candidate"))

    def save_upload(
        self,
        filename: str,
        stream: BinaryIO,
        content_length: int,
        *,
        role: str = "candidate",
        pool_id: str | None = None,
    ) -> dict[str, Any]:
        """Stream an uploaded file atomically into workspace storage (max 100 MiB)."""
        if role not in {"candidate", "ref", "report_json"}:
            raise GuiError(400, "INVALID_ROLE", f"Upload role {role!r} is not supported.", field="role")
        name = Path(filename.replace("\\", "/"))
        ext = name.suffix.lower()
        if ext not in ALLOWED_UPLOAD_EXTS:
            raise GuiError(
                415,
                "UNSUPPORTED_EXT",
                f"File extension {ext or '(none)'} is not allowed. Accepted: {', '.join(sorted(ALLOWED_UPLOAD_EXTS))}.",
                field="filename",
            )
        if role == "ref" and ext != ".pdf":
            raise GuiError(415, "UNSUPPORTED_EXT", "Reference pool uploads must be PDF files.", field="filename")
        if role == "report_json" and ext != ".json":
            raise GuiError(415, "UNSUPPORTED_EXT", "Report uploads must be JSON files.", field="filename")
        if content_length < 0:
            raise GuiError(400, "INVALID_LENGTH", "Negative Content-Length header.")
        if content_length > MAX_UPLOAD_BYTES:
            raise GuiError(413, "UPLOAD_TOO_LARGE", f"Upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB limit.")

        # Validate the original suffix before sanitizing and shortening only the stem.
        stem = re.sub(r"[^\w.-]+", "_", name.stem).strip("._") or "upload"
        safe_name = stem[: 140 - len(ext)] + ext
        if role == "ref":
            return self._save_ref_upload(safe_name, stream, content_length, pool_id=pool_id)

        dest = self._write_stream_atomic(stream, content_length, self._uploads_dir / role, safe_name)
        record = self._store_path(dest, role=role, inspect_pdf=(ext == ".pdf"), display_name=safe_name)
        return record

    def get_record(self, file_id: str) -> dict[str, Any]:
        """Return the internal record (including `path: Path`) or raise 404."""
        if not isinstance(file_id, str) or not file_id.startswith("f_"):
            raise GuiError(404, "FILE_NOT_FOUND", f"Unknown file ID: {file_id!r}")
        with self._lock:
            rec = self._records.get(file_id)
            if rec is None:
                raise GuiError(404, "FILE_NOT_FOUND", f"File not found: {file_id}")
            return dict(rec)

    def public_record(self, file_id: str) -> dict[str, Any]:
        """Return JSON-safe metadata with absolute OS path stripped."""
        rec = self.get_record(file_id)
        return _strip_internal_fields(rec)

    def list_workspace_files(self) -> list[dict[str, Any]]:
        """Scan top-level and 1-level subdirectories of `cwd` for local PDF/MD drafts."""
        found: list[dict[str, Any]] = []
        if not self._cwd.is_dir():
            return found
        candidates: list[Path] = []
        try:
            entries = sorted(self._cwd.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return found
        for entry in entries:
            if entry.name.startswith(".") or entry.name in _SKIP_DIRS:
                continue
            if entry.is_file() and entry.suffix.lower() in {".pdf", ".md"}:
                candidates.append(entry)
            elif entry.is_dir() and not entry.is_symlink():
                try:
                    for child in sorted(entry.iterdir(), key=lambda p: p.name.lower()):
                        if not child.name.startswith(".") and child.is_file() and child.suffix.lower() in {".pdf", ".md"}:
                            candidates.append(child)
                except OSError:
                    continue
            if len(candidates) >= 80:
                break

        for path in candidates[:80]:
            try:
                resolved = path.resolve()
                resolved.relative_to(self._cwd)
                stat = resolved.stat()
            except (OSError, ValueError):
                continue
            if self._is_under_workspace(resolved):
                continue
            rel_label = str(resolved.relative_to(self._cwd))
            found.append({
                "name": resolved.name,
                "label": rel_label,
                "path": rel_label,
                "ext": resolved.suffix.lower(),
                "size_bytes": stat.st_size,
            })
        return found

    def generate_blind_preview(self, file_id: str, *, max_montages: int = 2) -> dict[str, Any]:
        """Run 0-token local blinding, leakage audit, and masked 2x2 montage rendering."""
        rec = self.get_record(file_id)
        path: Path = rec["path"]
        if not path.is_file():
            raise GuiError(400, "NOT_A_FILE", "Blind preview requires a manuscript file.")

        clamped_m = max(1, min(4, int(max_montages)))
        if path.suffix.lower() == ".pdf":
            raw = blind_pdf_file(path, paper_id=file_id, label="candidate")
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
            raw = RawPaper(paper_id=file_id, title=path.stem, raw_text=text, source_path=str(path), label="candidate")

        blinded = blind_paper(
            raw,
            "Paper_01",
            max_body_chars=70000,
            include_title=False,
            strict=True,
            preserve_technical_appendix=True,
        )
        montage_ids: list[str] = []
        if path.suffix.lower() == ".pdf":
            preview_dir = self._previews_dir / file_id
            preview_dir.mkdir(parents=True, exist_ok=True)
            for old in preview_dir.glob("*.jpg"):
                old.unlink(missing_ok=True)
            for old in preview_dir.glob("*.png"):
                old.unlink(missing_ok=True)
            montage_paths = render_blind_page_montages(path, preview_dir, max_montages=clamped_m)
            for mp in montage_paths:
                m_rec = self._store_path(mp.resolve(), role="montage", inspect_pdf=False)
                montage_ids.append(m_rec["id"])

        raw_chars = len(raw.raw_text or "")
        blind_chars = len(blinded.blind_text or "")
        return {
            "leakage_passed": bool(blinded.audit_passed),
            "redacted_chars": max(0, raw_chars - blind_chars),
            "raw_chars": raw_chars,
            "main_body_pages": raw.metadata.get("main_body_pages"),
            "montage_ids": montage_ids,
            "preview_excerpt": (blinded.blind_text or "")[:1800],
            "audit_findings": list(blinded.audit_findings),
        }

    def _save_ref_upload(
        self,
        safe_name: str,
        stream: BinaryIO,
        content_length: int,
        *,
        pool_id: str | None,
    ) -> dict[str, Any]:
        eff_pool = _sanitize_pool_id(pool_id) if pool_id else f"pool_{secrets.token_hex(4)}"
        pool_dir = (self._pools_dir / eff_pool).resolve()
        try:
            pool_dir.relative_to(self._pools_dir)
        except ValueError as exc:
            raise GuiError(400, "INVALID_POOL_ID", "Invalid reference pool ID.", field="pool_id") from exc
        dest = self._write_stream_atomic(stream, content_length, pool_dir, safe_name, is_ref=True)
        file_rec = self._store_path(dest, role="ref", inspect_pdf=True, display_name=safe_name)
        pool_rec = self._store_path(pool_dir, role="refs_dir", inspect_pdf=False)
        with self._lock:
            self._pools[eff_pool] = pool_rec["id"]
        return {
            "file": file_rec,
            "pool_id": eff_pool,
            "refs_id": pool_rec["id"],
            "pdf_count": pool_rec["pdf_count"],
        }

    def _write_stream_atomic(
        self, stream: BinaryIO, content_length: int, directory: Path, name: str, *, is_ref: bool = False,
    ) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        # Distinguish same-named papers while keeping retries of the same reference idempotent.
        digest = hashlib.sha256(name.encode() + b"\0") if is_ref else None
        remaining = content_length if content_length > 0 else MAX_UPLOAD_BYTES + 1
        total = 0
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as tmp:
                tmp_path = Path(tmp.name)
                while remaining > 0:
                    chunk = stream.read(min(_CHUNK_SIZE, remaining))
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_UPLOAD_BYTES:
                        raise GuiError(
                            413,
                            "UPLOAD_TOO_LARGE",
                            f"Upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MiB limit.",
                        )
                    tmp.write(chunk)
                    if digest is not None:
                        digest.update(chunk)
                    remaining -= len(chunk)
            if total == 0:
                raise GuiError(400, "EMPTY_UPLOAD", "Uploaded file is empty.")
            # Keep the on-disk name safe for the HTTP Content-Disposition header.
            prefix = digest.hexdigest()[:16] if digest is not None else secrets.token_hex(4)
            dest = directory / f"{prefix}_{_SAFE_NAME_RE.sub('_', name)}"
            os.replace(tmp_path, dest)
            tmp_path = None
            return dest
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def _store_path(
        self,
        resolved: Path,
        *,
        role: str,
        inspect_pdf: bool,
        display_name: str | None = None,
    ) -> dict[str, Any]:
        is_dir = resolved.is_dir()
        pages: int | None = None
        main_body_pages: int | None = None
        pdf_count = 0
        size_bytes = 0
        if is_dir:
            pdf_count = sum(1 for p in resolved.glob("*.pdf") if p.is_file())
        else:
            size_bytes = resolved.stat().st_size
            if inspect_pdf and resolved.suffix.lower() == ".pdf":
                pages, main_body_pages = _quick_pdf_stats(resolved)

        with self._lock:
            existing_id = self._by_path_role.get((resolved, role))
            if existing_id and existing_id in self._records:
                rec = self._records[existing_id]
                rec["size_bytes"] = size_bytes
                rec["pdf_count"] = pdf_count
                if pages is not None:
                    rec["pages"] = pages
                    rec["main_body_pages"] = main_body_pages
                return _strip_internal_fields(rec)

            file_id = f"f_{secrets.token_hex(8)}"
            rec = {
                "id": file_id,
                "role": role,
                "name": display_name or resolved.name,
                "size_bytes": size_bytes,
                "is_dir": is_dir,
                "ext": "" if is_dir else resolved.suffix.lower(),
                "pages": pages,
                "main_body_pages": main_body_pages,
                "pdf_count": pdf_count,
                "path": resolved,
            }
            self._records[file_id] = rec
            self._by_path_role[(resolved, role)] = file_id
            return _strip_internal_fields(rec)

    def _is_under_workspace(self, resolved: Path) -> bool:
        try:
            resolved.relative_to(self._workspace)
            return True
        except ValueError:
            return False


def _sanitize_pool_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "", str(raw or ""))
    if not cleaned:
        raise GuiError(400, "INVALID_POOL_ID", "Invalid pool ID.", field="pool_id")
    return cleaned[:48]


def _strip_internal_fields(rec: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rec.items() if k != "path"}
