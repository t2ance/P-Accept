"""Report loading, artifact sibling discovery, and serialized bilingual PDF rendering."""

from __future__ import annotations

import json
from pathlib import Path
import secrets
import threading
from typing import Any

from p_accept.gui.contracts import GuiError
from p_accept.gui.files import FileRegistry
from p_accept.pdf_report import render_report_pdf

_REQUIRED_MARKERS = ("calibration", "dossier", "protocol_audit", "ranking")


class ReportService:
    """Manages loaded evaluation JSON payloads and on-demand PDF rendering."""

    def __init__(self, files: FileRegistry, workspace: Path) -> None:
        self._files = files
        self._workspace = Path(workspace).resolve()
        self._rendered_dir = self._workspace / "rendered"
        self._rendered_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._render_lock = threading.Lock()
        self._reports: dict[str, dict[str, Any]] = {}
        self._by_json_path: dict[Path, str] = {}

    def load_report(self, file_id: str) -> dict[str, Any]:
        """Load and validate a report JSON file, auto-registering authorized sibling artifacts."""
        rec = self._files.get_record(file_id)
        json_path: Path = rec["path"]
        if not json_path.is_file() or json_path.suffix.lower() != ".json":
            raise GuiError(400, "INVALID_REPORT", "Report file must be an existing .json file.")
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise GuiError(422, "REPORT_PARSE_ERROR", f"Invalid report JSON: {exc}") from exc
        if not isinstance(payload, dict) or not any(k in payload for k in _REQUIRED_MARKERS):
            raise GuiError(422, "INVALID_REPORT_SCHEMA", "JSON does not look like a P-Accept evaluation report.")

        artifacts = self._discover_siblings(json_path, file_id=file_id, payload=payload)
        resolved = json_path.resolve()
        with self._lock:
            existing_id = self._by_json_path.get(resolved)
            if existing_id and existing_id in self._reports:
                entry = self._reports[existing_id]
                entry["payload"] = payload
                entry["artifacts"].update({k: v for k, v in artifacts.items() if v is not None})
                return _public_report(entry)
            report_id = f"r_{secrets.token_hex(6)}"
            entry = {
                "report_id": report_id,
                "json_path": resolved,
                "payload": payload,
                "artifacts": artifacts,
            }
            self._reports[report_id] = entry
            self._by_json_path[resolved] = report_id
            return _public_report(entry)

    def get_report(self, report_id: str) -> dict[str, Any]:
        """Return `{report_id, payload, artifacts}` for a loaded report."""
        with self._lock:
            entry = self._reports.get(report_id)
            if entry is None:
                raise GuiError(404, "REPORT_NOT_FOUND", f"Report not found: {report_id}")
            return _public_report(entry)

    def list_reports(self) -> list[dict[str, Any]]:
        """Return compact summaries for all loaded reports."""
        with self._lock:
            entries = list(self._reports.values())
        summaries: list[dict[str, Any]] = []
        for entry in entries:
            payload = entry["payload"]
            cal = payload.get("calibration") if isinstance(payload.get("calibration"), dict) else {}
            pos = cal.get("positioning") if isinstance(cal.get("positioning"), dict) else {}
            summaries.append({
                "report_id": entry["report_id"],
                "title": str(payload.get("candidate_title") or entry["json_path"].stem),
                "venue": payload.get("venue"),
                "year": payload.get("year"),
                "p_accept": cal.get("p_accept"),
                "tier_key": pos.get("tier_key"),
                "tier_label": pos.get("label_en") or pos.get("tier_label") or pos.get("tier_key"),
                "artifacts": dict(entry["artifacts"]),
            })
        return summaries

    def render_pdf(self, report_id: str, *, lang: str = "en", title: str | None = None) -> dict[str, Any]:
        """Render or re-render a report JSON to PDF in `en` or `zh`."""
        eff_lang = str(lang or "en").strip().lower()
        if eff_lang not in {"en", "zh"}:
            raise GuiError(400, "INVALID_LANG", "PDF language must be 'en' or 'zh'.", field="lang")
        with self._lock:
            entry = self._reports.get(report_id)
            if entry is None:
                raise GuiError(404, "REPORT_NOT_FOUND", f"Report not found: {report_id}")
            payload = dict(entry["payload"])
        if title and title.strip():
            payload["candidate_title"] = title.strip()

        out_dir = self._rendered_dir / report_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_pdf = out_dir / f"report_{eff_lang}.pdf"

        with self._render_lock:
            try:
                engine = render_report_pdf(payload, out_pdf, lang=eff_lang)
            except (RuntimeError, ValueError, OSError) as exc:
                raise GuiError(500, "PDF_RENDER_FAILED", f"Failed to render PDF report: {exc}") from exc

        pdf_rec = self._files.register_path(out_pdf.resolve(), role="report_pdf")
        key = "pdf_zh_id" if eff_lang == "zh" else "pdf_id"
        with self._lock:
            if report_id in self._reports:
                self._reports[report_id]["artifacts"][key] = pdf_rec["id"]
        return {
            "report_id": report_id,
            "lang": eff_lang,
            "pdf_id": pdf_rec["id"],
            "engine": engine,
            "size_bytes": out_pdf.stat().st_size if out_pdf.is_file() else 0,
        }

    def _discover_siblings(
        self,
        json_path: Path,
        *,
        file_id: str,
        payload: dict[str, Any],
    ) -> dict[str, str | None]:
        stem = json_path.stem
        parent = json_path.parent
        artifacts: dict[str, str | None] = {
            "json_id": file_id,
            "pdf_id": self._try_register(parent / f"{stem}.pdf", role="report_pdf"),
            "pdf_zh_id": self._try_register(parent / f"{stem}_zh.pdf", role="report_pdf"),
            "md_id": self._try_register(parent / f"{stem}.md", role="report_md"),
            "candidate_id": None,
        }
        cand_raw = payload.get("candidate")
        if isinstance(cand_raw, str) and cand_raw.strip():
            artifacts["candidate_id"] = self._try_register(Path(cand_raw), role="candidate")
        return artifacts

    def _try_register(self, path: Path, *, role: str) -> str | None:
        if not path.is_file():
            return None
        try:
            rec = self._files.register_path(path, role=role)
            return str(rec["id"])
        except GuiError:
            return None


def _public_report(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "report_id": entry["report_id"],
        "payload": entry["payload"],
        "artifacts": dict(entry["artifacts"]),
    }
