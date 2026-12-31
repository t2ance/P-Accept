"""A truncated peer download in the OpenAlex fallback skips that peer instead of aborting the fetch."""

from __future__ import annotations

import http.client
import io
import json

from p_accept.fetchers import datasets as ds


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _truncated(url: str, timeout: int) -> bytes:
    raise http.client.IncompleteRead(b"%PDF-1.5 partial", 4_000_000)


def test_save_sourced_pdf_skips_truncated_download(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ds, "_read_url", _truncated)
    source = {"source_url": "https://example.org/peer.pdf", "venue": "MyVenue", "title": "A Peer Paper"}
    assert ds._save_sourced_pdf(tmp_path / "peer.pdf", source, {}) is False


def test_openalex_fallback_survives_truncated_download(tmp_path, monkeypatch) -> None:
    works = {"results": [{
        "id": "https://openalex.org/W1", "title": "A Peer Paper", "doi": None,
        "best_oa_location": {"pdf_url": "https://example.org/peer.pdf"},
    }]}
    monkeypatch.setattr(ds, "_read_url", _truncated)
    monkeypatch.setattr(ds, "_resolve_primary_openalex_source", lambda venue, **k: ("Some Venue", "S123"))
    monkeypatch.setattr(ds.urllib.request, "urlopen", lambda req, timeout=0: _Resp(json.dumps(works).encode()))
    assert ds.fetch_openalex_references("MyVenue", 2025, tmp_path / "oa", count=1) == []


def test_openalex_respects_max_attempts_and_default_cap(tmp_path, monkeypatch) -> None:
    works = {"results": [
        {
            "id": f"https://openalex.org/W{i}",
            "title": f"Peer Paper {i}",
            "doi": None,
            "best_oa_location": {"pdf_url": f"https://example.org/peer_{i}.pdf"},
        }
        for i in range(50)
    ]}
    attempted: list[str] = []

    def fail_download(url: str, timeout: int) -> bytes:
        attempted.append(url)
        raise OSError("network error")

    monkeypatch.setattr(ds, "_read_url", fail_download)
    monkeypatch.setattr(ds, "_resolve_primary_openalex_source", lambda venue, **k: ("Some Venue", "S123"))
    monkeypatch.setattr(ds.urllib.request, "urlopen", lambda req, timeout=0: _Resp(json.dumps(works).encode()))

    assert ds.fetch_openalex_references("MyVenue", 2025, tmp_path / "default1", count=1) == []
    assert len(attempted) == 40

    attempted.clear()
    assert ds.fetch_openalex_references("MyVenue", 2025, tmp_path / "default22", count=22) == []
    assert len(attempted) == 44

    attempted.clear()
    assert ds.fetch_openalex_references("MyVenue", 2025, tmp_path / "capped", count=5, max_attempts=3) == []
    assert len(attempted) == 3

    attempted.clear()
    assert ds.fetch_openalex_references("MyVenue", 2025, tmp_path / "zero", count=5, max_attempts=0) == []
    assert attempted == []


def test_open_access_peers_catches_http_exception_from_arxiv(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ds, "search_preset_peers", lambda *a, **k: (None, []))
    monkeypatch.setattr(ds, "fetch_openalex_references", lambda *a, **k: [])

    def raise_incomplete_read(*a, **k):
        raise http.client.IncompleteRead(b"partial", 100)

    monkeypatch.setattr(ds, "fetch_arxiv_references", raise_incomplete_read)
    assert ds.fetch_open_access_peers("MyVenue", 2025, tmp_path / "oa", k=2) == []
