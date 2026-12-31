import gzip
import io
import json
import urllib.error
import urllib.request
from pathlib import Path
from xml.sax.saxutils import escape

import pymupdf
import pytest

from p_accept import presets
from p_accept.cli import main
from p_accept.fetchers import fetch_open_access_peers, suggest_same_field_papers


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    root = tmp_path / "catalog"
    root.mkdir()
    monkeypatch.setenv("P_ACCEPT_PRESETS_DIR", str(root))
    entries = [
        {
            "venue": "NeurIPS", "slug": "neurips", "year": year,
            "domain": "Machine Learning", "count": 0, "direct_pdf_count": 0,
            "filename": f"neurips_{year}.json.gz",
        }
        for year in (2023, 2025, 2026)
    ]

    def write(papers, year=2025):
        entry = next(item for item in entries if item["year"] == year)
        entry["count"] = len(papers)
        entry["direct_pdf_count"] = sum(bool(p.get("pdf_url")) for p in papers)
        with gzip.open(root / entry["filename"], "wt", encoding="utf-8") as stream:
            json.dump(papers, stream)
        (root / "manifest.json").write_text(json.dumps({"presets": entries}), encoding="utf-8")
        return entry

    for entry in entries:
        write([], year=entry["year"])
    return entries, write


def make_pdf(pages):
    with pymupdf.open() as doc:
        for _ in range(pages):
            doc.new_page()
        return doc.tobytes()


def atom(*entries):
    xml = ['<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">']
    for identifier, title, *metadata in entries:
        published, updated, comment, journal = metadata or ("2025", "2025", "", "")
        xml.append(
            f"<entry><id>https://arxiv.org/abs/{identifier}</id><title>{escape(title)}</title>"
            f"<published>{published}-01-01T00:00:00Z</published><updated>{updated}-02-01T00:00:00Z</updated>"
            f"<arxiv:comment>{escape(comment)}</arxiv:comment><arxiv:journal_ref>{escape(journal)}</arxiv:journal_ref>"
            "</entry>"
        )
    return ("".join(xml) + "</feed>").encode()


def test_bundled_manifest(monkeypatch, tmp_path):
    monkeypatch.delenv("P_ACCEPT_PRESETS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    entries = presets.list_presets()
    assert entries
    preset = presets.resolve_preset("iclr", ref_year=2025)
    assert preset in entries
    assert len(presets.load_preset_papers(preset)) == preset["count"]


def test_manifest_override_and_year_resolution(catalog):
    entries, _ = catalog
    assert presets.list_presets() == entries
    assert presets.resolve_preset("  NIPS  ")["year"] == 2026
    assert presets.resolve_preset("neurips", target_year=2026)["year"] == 2025
    assert presets.resolve_preset("NeurIPS", target_year=2025)["year"] == 2023
    assert presets.resolve_preset("nips", target_year=2023)["year"] == 2023
    assert presets.resolve_preset("nips", target_year=2027, ref_year=2024)["year"] == 2023
    assert presets.resolve_preset("nips", ref_year=1900)["year"] == 2023
    assert presets.resolve_preset("nips", ref_year=2099)["year"] == 2026
    assert presets.resolve_preset("unknown") is None
    for name in ("ICLR", "ICML", "CVPR", "ICCV", "ECCV", "ACL", "EMNLP", "AAAI", "COLM", "KDD",
                 "ISCA", "ASPLOS", "MICRO", "HPCA", "DAC", "OSDI", "SOSP", "SIGMOD", "CHI", "CCS", "MICCAI"):
        assert presets.normalize_venue_name(name.lower()) == name


def test_search_ranking_and_self_match(catalog):
    _, write = catalog
    entry = write([
        {"title": "Optical Spectroscopy of Galaxies", "tier": "poster"},
        {"title": "Sparse Graph Neural Networks for Molecules", "tier": "poster"},
        {"title": "Node Classification", "area": "graph neural networks", "keywords": ["sparse", "molecules"]},
    ])
    preset, matches = presets.search_preset_peers(
        "graph neural networks with sparse molecular graphs", "nips",
        target_year=2026, candidate_title="Sparse Graph Neural Networks for Molecules!",
    )
    assert preset == entry
    assert [p["title"] for p in matches] == ["Node Classification", "Optical Spectroscopy of Galaxies"]
    assert 0 < matches[0]["similarity"] <= 1
    assert matches[1]["similarity"] == 0
    assert all("similarity" not in p for p in presets.load_preset_papers(entry))


@pytest.mark.parametrize("top", [10, 15])
def test_search_balances_featured_tiers(catalog, top):
    _, write = catalog
    write([
        {"title": f"Graph neural networks {i}", "tier": "oral" if i % 2 else "spotlight"}
        for i in range(8)
    ] + [
        {"title": f"Optical spectroscopy experiment {i}", "tier": "poster"}
        for i in range(15)
    ])
    def search(balanced):
        return presets.search_preset_peers(
            "graph neural networks", "nips", ref_year=2025, top_k=top, balanced_tiers=balanced
        )[1]

    assert len(search(True)) == top
    assert sum(p["tier"] != "poster" for p in search(True)) == max(3, round(0.30 * top))
    assert sum(p["tier"] != "poster" for p in search(False)) == 8


def test_arxiv_title_lookup_rejects_weak_matches(monkeypatch):
    def request(req, timeout):
        assert "max_results=5" in req.full_url
        return io.BytesIO(atom(("2501.00001", "Unrelated optical astronomy")))
    monkeypatch.setattr(urllib.request, "urlopen", request)
    assert presets.resolve_arxiv_pdf_by_title("Sparse Graph Neural Networks") is None


def test_download_verification_fallbacks_and_cache(tmp_path, catalog, monkeypatch):
    _, write = catalog
    direct = "https://example.org/valid.pdf"
    short = "https://example.org/short.pdf"
    corrupt = "https://example.org/corrupt.pdf"
    review = "https://openreview.net/pdf?id=abc"
    api2 = "https://api2.openreview.net/pdf?id=abc"
    arxiv = "https://arxiv.org/pdf/2501.12345.pdf"
    oa = "https://publisher.example/paper.pdf"
    entry = write([])
    matches = [
        {"id": "good", "title": "Direct source", "pdf_url": direct, "similarity": .70},
        {"id": "short", "title": "Short source", "pdf_url": short, "similarity": .99},
        {"id": "corrupt", "title": "Corrupt source", "pdf_url": corrupt, "similarity": .95},
        {"id": "blocked", "title": "Graph Diffusion with Sparse Attention", "pdf_url": review, "similarity": .90},
        {"id": "doi", "title": "A DOI lookup", "doi": "https://doi.org/10.1000/some-paper", "similarity": .65},
    ]
    seen = []

    def request(req, timeout):
        url = req.full_url
        seen.append(url)
        if url in {review, api2}:
            assert req.get_header("Accept") == "application/pdf,*/*"
            assert req.get_header("Referer") == "https://openreview.net/"
            assert req.get_header("User-agent").startswith("Mozilla/5.0")
        if url == api2:
            return io.BytesIO(b"<html>Forbidden</html>")
        if url == review:
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
        if url.startswith("https://export.arxiv.org/"):
            entries = [("2501.00000", "Unrelated title")]
            if "Sparse" in url:
                entries.append(("2501.12345v2", "Graph Diffusion with Sparse Attention", "2025", "2025", "Accepted at NeurIPS", ""))
            return io.BytesIO(atom(*entries))
        if url == short:
            return io.BytesIO(make_pdf(3))
        if url == corrupt:
            return io.BytesIO(b"%PDF- broken")
        if url.startswith("https://api.openalex.org/works/https://doi.org/10.1000/"):
            return io.BytesIO(json.dumps({"best_oa_location": {"pdf_url": oa}}).encode())
        assert url in {direct, arxiv, oa}
        return io.BytesIO(make_pdf(8))

    monkeypatch.setattr(urllib.request, "urlopen", request)
    cache = tmp_path / "pdfs"
    result = presets.download_preset_peers(entry, matches, k=3, cache_dir=cache)
    assert result["preset"] == entry
    assert [p.name for p in result["pdf_paths"]] == ["blocked.pdf", "good.pdf", "doi.pdf"]
    assert [p["id"] for p in result["fetched_records"]] == ["blocked", "good", "doi"]
    assert result["suggestions"] == matches
    review_index = seen.index(review)
    assert seen[review_index:review_index + 2] == [review, api2]
    assert seen[review_index + 2].startswith("https://export.arxiv.org/")
    assert arxiv in seen
    sidecar = cache / "peer_provenance.json"
    assert sorted(cache.iterdir()) == sorted([*result["pdf_paths"], sidecar])
    assert json.loads(sidecar.read_text())["blocked.pdf"] == {
        "paper_id": "blocked", "title": "Graph Diffusion with Sparse Attention",
        "venue": "NeurIPS", "year": 2025, "tier": None, "similarity": .90,
        "provenance": "arxiv_venue_verified", "source_url": arxiv,
        "arxiv_version": "v2", "pages": 8,
    }

    def offline(*args, **kwargs):
        pytest.fail("cached matches should not make network requests")
    monkeypatch.setattr(urllib.request, "urlopen", offline)
    cached_matches = [p for p in matches if p["id"] not in {"short", "corrupt"}]
    reused = presets.download_preset_peers(entry, cached_matches, k=3, cache_dir=cache)
    assert reused["pdf_paths"] == result["pdf_paths"]
    assert [(r["provenance"], r["source_url"]) for r in reused["fetched_records"]] == [
        (r["provenance"], r["source_url"]) for r in result["fetched_records"]
    ]


def test_preset_suggestions_and_complete_download_are_local_first(tmp_path, catalog, monkeypatch):
    _, write = catalog
    url = "https://example.org/graph.pdf"
    write([{"id": "graph", "title": "Graph clustering", "tier": "main", "pdf_url": url}])

    def request(req, timeout):
        assert req.full_url == url
        return io.BytesIO(make_pdf(8))
    monkeypatch.setattr(urllib.request, "urlopen", request)
    suggestions = suggest_same_field_papers("nips", 2025, candidate_text="graph clustering")
    assert suggestions == [{
        "title": "Graph clustering", "year": 2025, "pdf_url": url, "url": url,
        "doi": "", "tier": "main", "similarity": pytest.approx(0.9608),
    }]
    assert fetch_open_access_peers("nips", 2025, tmp_path, k=1) == [tmp_path / "graph.pdf"]


@pytest.mark.parametrize("venue, year, has_suggestion", [
    ("CustomVenue", 2026, False),
    ("NeurIPS", 2023, False),  # the earliest bundled catalog is newer than the requested pool
    ("NeurIPS", 2026, True),
])
def test_local_pool_shortfall_only_suggests_bundled_peers(
    tmp_path, catalog, monkeypatch, capsys, venue, year, has_suggestion,
):
    _, write = catalog
    write([{"title": "Graph clustering", "doi": "10.1234/graph"}])
    refs = tmp_path / "refs"
    refs.mkdir()
    draft = tmp_path / "draft.md"
    draft.write_text("# Sparse Graph Partitioning\n\nGraph clustering.", encoding="utf-8")

    def offline(*args, **kwargs):
        pytest.fail("Local reference checks must not query OpenAlex for suggestions")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    assert main([
        "evaluate", "--candidate", str(draft), "--refs-dir", str(refs),
        "--venue", venue, "--year", str(year),
    ]) == 2
    assert "Only 0/10" in capsys.readouterr().err
    suggestions = refs / "SUGGESTED_PAPERS_TO_DOWNLOAD.md"
    assert suggestions.exists() == has_suggestion
    if has_suggestion:
        assert "10.1234/graph" in suggestions.read_text(encoding="utf-8")


def test_auto_fetch_shortfall_keeps_openalex_suggestions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("p_accept.cli.fetch_venue_references", lambda **kwargs: [])

    def request(req, timeout):
        if "/sources?" in req.full_url:
            return io.BytesIO(b'{"results":[{"id":"S1"}]}')
        return io.BytesIO(b'{"results":[{"title":"Graph clustering","doi":"10.1234/graph"}]}')

    monkeypatch.setattr(urllib.request, "urlopen", request)
    (tmp_path / "draft.md").write_text("# Sparse Graph Partitioning", encoding="utf-8")
    assert main(["evaluate", "--candidate", "draft.md", "--venue", "CustomVenue", "--year", "2026"]) == 2
    suggestions = tmp_path / "refs_CustomVenue_2025" / "SUGGESTED_PAPERS_TO_DOWNLOAD.md"
    assert "10.1234/graph" in suggestions.read_text(encoding="utf-8")


def test_preset_download_tops_up_from_fallbacks_without_duplicates(tmp_path, catalog, monkeypatch):
    _, write = catalog
    write([{"id": "graph", "title": "Graph clustering", "arxiv_id": "2501.00001"}])

    def request(req, timeout):
        url = req.full_url
        if "/sources?" in url:
            return io.BytesIO(b'{"results":[{"id":"https://openalex.org/S1"}]}')
        if "/works?" in url:
            works = [
                {"id": "W1", "best_oa_location": {"pdf_url": "https://arxiv.org/pdf/2501.00001v2"}},
                {"id": "W2", "title": "Tree clustering", "best_oa_location": {"pdf_url": "https://example.org/tree.pdf"}},
            ]
            return io.BytesIO(json.dumps({"results": works}).encode())
        if "export.arxiv.org" in url:
            if "max_results=5" in url:
                return io.BytesIO(atom(("2501.00001", "Graph clustering")))
            return io.BytesIO(atom(("2501.00002", "Tree clustering"), ("2501.00003", "Forest clustering")))
        assert url in {
            "https://arxiv.org/pdf/2501.00001.pdf", "https://example.org/tree.pdf",
            "https://arxiv.org/pdf/2501.00003.pdf",
        }
        return io.BytesIO(make_pdf(8))
    monkeypatch.setattr(urllib.request, "urlopen", request)
    paths = fetch_open_access_peers("nips", 2025, tmp_path, k=3)
    assert [p.name for p in paths] == ["graph.pdf", "NeurIPS_2025_W2.pdf", "NeurIPS_2025_2501.00003.pdf"]


def test_cli_presets_and_search_json(tmp_path, catalog, capsys, monkeypatch):
    entries, write = catalog
    url = "https://example.org/graph.pdf"
    write([
        {"id": "self", "title": "Graph Neural Networks", "tier": "poster"},
        {"id": "peer", "title": "Sparse Graph Neural Networks", "tier": "poster", "pdf_url": url},
    ])
    assert main(["presets", "--venue", "nips", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == entries

    def request(req, timeout):
        assert req.full_url == url
        return io.BytesIO(make_pdf(8))
    monkeypatch.setattr(urllib.request, "urlopen", request)
    candidate = tmp_path / "draft.md"
    candidate.write_text("# Graph Neural Networks\n\nSparse graphs for classification.", encoding="utf-8")
    download = tmp_path / "download"
    assert main([
        "search-peers", "--candidate", str(candidate), "--venue", "nips", "--year", "2026",
        "--top", "1", "--download-dir", str(download), "--k", "1", "--json",
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["preset"]["year"] == 2025
    assert [paper["id"] for paper in output["matches"]] == ["peer"]
    assert [Path(path) for path in output["pdf_paths"]] == [download / "peer.pdf"]


def test_cli_search_extracts_pdf_title_and_abstract(tmp_path, catalog, capsys):
    _, write = catalog
    write([
        {"id": "self", "title": "Sparse Models", "tier": "poster"},
        {"id": "related", "title": "Bayesian Regression", "tier": "poster"},
        {"id": "unrelated", "title": "Stellar Spectroscopy", "tier": "poster"},
    ])
    candidate = tmp_path / "draft.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        document.set_metadata({"title": "Sparse Models"})
        for y, text in [
            (80, "Sparse Models"), (150, "Abstract"), (175, "We use Bayesian regression."),
            (210, "1 Introduction"), (240, "Stellar spectroscopy provides a motivating analogy."),
        ]:
            page.insert_text((72, y), text)
        document.save(candidate)
    assert main([
        "search-peers", "--candidate", str(candidate), "--venue", "nips", "--ref-year", "2025", "--json",
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    assert [paper["id"] for paper in output["matches"]] == ["related", "unrelated"]
    assert output["matches"][0]["similarity"] > output["matches"][1]["similarity"]


@pytest.mark.parametrize(("prefix", "published", "updated", "comment", "journal"), [
    ("Conservation", "2026", "2026", "Accepted at ISCA", ""),
    ("ConServe", "2019", "2020", "Accepted at ISCA", ""),
    ("ConServe", "2026", "2026", "Accepted at the ISCA workshop, 4 pages", ""),
    ("ConServe", "2026", "2026", "Camera-ready", "Extended abstract, 4 pages"),
    ("ConServe", "2026", "2026", "4 pages", ""),
])
def test_arxiv_rejects_collision_stale_entry_and_stubs(monkeypatch, prefix, published, updated, comment, journal):
    suffix = "Scheduling Computation Across Multiple Distributed Servers With Predictable Memory Latency Using Adaptive Allocation And Dynamic Workload Batching At Scale"
    target = f"ConServe: {suffix}"
    candidate = f"{prefix}: {suffix}"
    assert presets.title_jaccard(presets.title_tokens(target), presets.title_tokens(candidate)) >= .90
    monkeypatch.setattr(presets, "_read_url", lambda *_: atom(
        ("2601.00001v2", candidate, published, updated, comment, journal)
    ))
    assert presets.resolve_arxiv_pdf_by_title(target, venue="ISCA", ref_year=2026) is None


def test_arxiv_prefers_venue_then_title_then_recency_and_uses_latest_pdf(monkeypatch):
    title = "ConServe: Scheduling Computation Across Multiple Distributed Servers With Predictable Memory Latency"
    monkeypatch.setattr(presets, "_read_url", lambda *_: atom(
        ("2601.00001v1", title, "2026", "2027", "Accepted at ASPLOS", ""),
        ("2601.00002v3", title + " Efficiently", "2026", "2027", "Accepted at ISCA", ""),
        ("2601.00003v4", title, "2026", "2026", "Accepted at ISCA", ""),
        ("2601.00004v2", title, "2019", "2027", "Previously a workshop paper; accepted at ISCA", ""),
    ))
    assert presets.resolve_arxiv_pdf_by_title(title, venue="isca", ref_year=2026) == {
        "arxiv_id": "2601.00004", "pdf_url": "https://arxiv.org/pdf/2601.00004.pdf",
        "provenance": "arxiv_venue_verified", "venue_confirmed": True, "arxiv_version": "v2",
        "comment": "Previously a workshop paper; accepted at ISCA", "published_year": 2019,
    }


@pytest.mark.parametrize(("venue", "expected"), [("ISCA", ["full.pdf"]), ("ICLR", ["full.pdf"]),
                                                  ("MICCAI", ["full.pdf"]), ("DAC", ["short.pdf", "full.pdf"])])
def test_preset_page_minimum(tmp_path, monkeypatch, venue, expected):
    monkeypatch.setattr(presets, "_read_url", lambda url, _: make_pdf(5 if "short" in url else 8))
    peers = [
        {"id": "short", "title": "Short source", "pdf_url": "https://publisher.example/short.pdf"},
        {"id": "full", "title": "Full source", "pdf_url": "https://publisher.example/full.pdf"},
    ]
    result = presets.download_preset_peers({"venue": venue, "year": 2026}, peers, k=2, cache_dir=tmp_path)
    assert [path.name for path in result["pdf_paths"]] == expected


def test_openreview_id_tries_official_endpoints_even_with_arxiv_id(tmp_path, monkeypatch):
    seen = []

    def request(req, timeout):
        seen.append(req.full_url)
        return io.BytesIO(make_pdf(8) if "api2.openreview.net" in req.full_url else b"<html>blocked</html>")

    monkeypatch.setattr(urllib.request, "urlopen", request)
    result = presets.download_preset_peers({"venue": "ICLR", "year": 2026}, [
        {"id": "peer", "title": "A paper", "openreview_id": "peer", "arxiv_id": "2601.00001v1"},
    ], k=1, cache_dir=tmp_path)
    assert seen == ["https://openreview.net/pdf?id=peer", "https://api2.openreview.net/pdf?id=peer"]
    assert result["fetched_records"][0]["provenance"] == "official_proceedings"


def test_verified_arxiv_outranks_preprint(tmp_path, monkeypatch):
    def request(url, timeout):
        if url.startswith("https://export.arxiv.org/"):
            if "Higher" in url:
                return atom(("2601.00001v1", "Higher Match", "2026", "2026", "", ""))
            return atom(("2601.00002v2", "Lower Match", "2026", "2026", "", "ISCA 2026 Proceedings"))
        return make_pdf(8)

    monkeypatch.setattr(presets, "_read_url", request)
    matches = [
        {"id": "lower", "title": "Lower Match", "similarity": .80},
        {"id": "higher", "title": "Higher Match", "similarity": .95},
    ]
    preset = {"venue": "ISCA", "year": 2026}
    result = presets.download_preset_peers(preset, matches, k=1, cache_dir=tmp_path)
    assert [path.name for path in result["pdf_paths"]] == ["lower.pdf"]
    assert not (tmp_path / "higher.pdf").exists()
    result = presets.download_preset_peers(preset, matches, k=2, cache_dir=tmp_path)
    assert [path.name for path in result["pdf_paths"]] == ["lower.pdf", "higher.pdf"]
    assert [r["provenance"] for r in result["fetched_records"]] == ["arxiv_venue_verified", "arxiv_preprint"]


def test_recovers_multiline_pdf_title_without_metadata(tmp_path):
    from p_accept.blind import blind_pdf_file

    path = tmp_path / "draft.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 80), "Text-Conditioned Coordinates", fontsize=18)
        page.insert_text((72, 102), "for Visual Grounding", fontsize=18)
        page.insert_text((72, 140), "Anonymous Author", fontsize=11)
        page.insert_text((72, 180), "Abstract", fontsize=12)
        doc.save(path)

    assert blind_pdf_file(path).title == (
        "Text-Conditioned Coordinates for Visual Grounding"
    )


def test_bundled_miccai_presets_and_venue_config(monkeypatch, tmp_path):
    from p_accept.cli import lookup_venue_params

    monkeypatch.delenv("P_ACCEPT_PRESETS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    assert presets.normalize_venue_name("miccai") == "MICCAI"
    assert presets.min_pages_for_venue("MICCAI") == 7

    assert presets.resolve_preset("MICCAI", target_year=2027)["key"] == "miccai_2026"
    assert presets.resolve_preset("miccai", ref_year=2026)["key"] == "miccai_2026"
    assert presets.resolve_preset("MICCAI", ref_year=2025)["key"] == "miccai_2025"
    assert presets.resolve_preset("MICCAI", ref_year=2024)["key"] == "miccai_2024"

    for year in (2024, 2025, 2026):
        preset, matches = presets.search_preset_peers(
            "test-time adaptation medical image segmentation",
            "MICCAI",
            ref_year=year,
            top_k=5,
        )
        assert preset is not None and preset["key"] == f"miccai_{year}"
        assert len(matches) == 5
        assert matches[0]["similarity"] > 0
        assert all(str(m.get("pdf_url", "")).startswith("https://papers.miccai.org/") for m in matches)

    pi24, v24, m24 = lookup_venue_params("MICCAI", year=2024)
    pi25, v25, m25 = lookup_venue_params("MICCAI", year=2025)
    pi26, v26, m26 = lookup_venue_params("MICCAI", year=2026)
    assert pi24 == pytest.approx(0.308)
    assert pi25 == pytest.approx(0.298)
    assert pi26 == pytest.approx(0.265)
    assert v26 == pytest.approx(2.60) and m26 == pytest.approx(3.0)


def test_download_skips_redundant_preprints_once_full(tmp_path, monkeypatch):
    candidates_by_id = {
        "pre1": {"source_url": "https://arxiv.org/pdf/2601.00001.pdf", "provenance": "arxiv_preprint"},
        "pre2": {"source_url": "https://arxiv.org/pdf/2601.00002.pdf", "provenance": "arxiv_preprint"},
        "pre3": {"source_url": "https://arxiv.org/pdf/2601.00003.pdf", "provenance": "arxiv_preprint"},
        "off1": {"source_url": "https://publisher.example/off1.pdf", "provenance": "official_proceedings"},
        "ver1": {"source_url": "https://arxiv.org/pdf/2601.00004.pdf", "provenance": "arxiv_venue_verified"},
        "off2": {"source_url": "https://publisher.example/off2.pdf", "provenance": "official_proceedings"},
    }
    monkeypatch.setattr(presets, "_pdf_candidates", lambda paper, *_: [candidates_by_id[paper["id"]]])
    fetched = []

    def fake_read_url(url, timeout):
        fetched.append(url)
        return make_pdf(8)

    monkeypatch.setattr(presets, "_read_url", fake_read_url)
    peers = [
        {"id": pid, "title": f"Paper {pid}", "similarity": sim}
        for pid, sim in [
            ("pre1", 0.99), ("pre2", 0.95), ("pre3", 0.90),
            ("off1", 0.85), ("ver1", 0.80), ("off2", 0.75),
        ]
    ]
    result = presets.download_preset_peers({"venue": "ICLR", "year": 2026}, peers, k=2, cache_dir=tmp_path)
    assert fetched == [
        "https://arxiv.org/pdf/2601.00001.pdf",
        "https://arxiv.org/pdf/2601.00002.pdf",
        "https://publisher.example/off1.pdf",
        "https://arxiv.org/pdf/2601.00004.pdf",
    ]
    assert [r["id"] for r in result["fetched_records"]] == ["off1", "ver1"]


class _FakeHttpResponse:
    def __init__(self, body: bytes, headers: dict[str, str] | None = None):
        self._stream = io.BytesIO(body)
        self.headers = headers or {}
        self.read_calls = 0

    def read(self, size: int = -1) -> bytes:
        self.read_calls += 1
        return self._stream.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_read_url_enforces_max_bytes_and_allows_non_pdf(monkeypatch):
    header_too_large = _FakeHttpResponse(b"abc", {"Content-Length": "11"})
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0: header_too_large)
    with pytest.raises(ValueError, match="max_bytes"):
        presets._read_url("https://example.org/big.pdf", 5, max_bytes=10)
    assert header_too_large.read_calls == 0

    oversized_body = b"x" * (presets._READ_CHUNK_BYTES + 1)
    stream_too_large = _FakeHttpResponse(oversized_body, {"Content-Length": "4"})
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0: stream_too_large)
    with pytest.raises(ValueError, match="max_bytes"):
        presets._read_url("https://example.org/stream.pdf", 5, max_bytes=presets._READ_CHUNK_BYTES)
    assert stream_too_large.read_calls == 2

    exact_xml = b"<feed/>"
    monkeypatch.setattr(
        urllib.request, "urlopen",
        lambda req, timeout=0: _FakeHttpResponse(exact_xml, {"Content-Length": "not-an-int"}),
    )
    assert presets._read_url("https://example.org/feed.xml", 5, max_bytes=len(exact_xml)) == exact_xml
