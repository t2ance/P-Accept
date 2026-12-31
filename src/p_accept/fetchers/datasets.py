"""Loaders for OpenReview HuggingFace JSONL, local proceedings PDFs, and public arXiv fetchers."""

from __future__ import annotations

import ast
import hashlib
import http.client
import json
import logging
import random
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from sklearn.feature_extraction.text import TfidfVectorizer

from p_accept.blind import RawPaper, blind_pdf_file
from p_accept.resources import bundled_path
from p_accept.presets import (
    _arxiv_entry_source,
    _cache_pdf,
    _is_arxiv_url,
    _official_pdf_urls,
    _pdf_page_count,
    _read_url,
    download_preset_peers,
    min_pages_for_venue,
    normalize_venue_name,
    paper_identity_keys,
    peer_source_priority,
    read_peer_provenance,
    resolve_arxiv_pdf_by_title,
    search_preset_peers,
    title_jaccard,
    title_tokens,
    write_peer_provenance,
)

_LOG = logging.getLogger(__name__)
# PyMuPDF can raise RuntimeError on any page and ValueError for a locked document.
_PDF_READ_ERRORS = (OSError, RuntimeError, ValueError)


def normalize_iclr_decision(decision_str: str) -> tuple[int | None, str]:
    """Normalize diverse OpenReview ICLR decision strings into (y_accept, tier).

    Returns:
        (1, 'oral'|'spotlight'|'poster'|'accept'), (0, 'reject'), or (None, 'other')
    """
    s = (decision_str or "").strip().lower()
    if not s:
        return None, "unknown"
    if "withdraw" in s or "desk reject" in s:
        return None, "withdrawn"
    if "accept" in s:
        if "oral" in s or "top 5%" in s or "notable-top-5%" in s:
            return 1, "oral"
        if "spotlight" in s or "top 25%" in s or "notable-top-25%" in s:
            return 1, "spotlight"
        if "poster" in s:
            return 1, "poster"
        return 1, "accept"
    if "reject" in s:
        return 0, "reject"
    return None, "other"


def _extract_decision_and_ratings_from_related_notes(raw_notes: Any) -> tuple[str, list[float]]:
    """Safely parse `related_notes` from ICLR_merged_cleaned_huggingface.jsonl using ast.literal_eval."""
    decision = ""
    ratings: list[float] = []
    if not raw_notes:
        return decision, ratings

    obj = raw_notes
    if isinstance(raw_notes, str):
        try:
            obj = ast.literal_eval(raw_notes)
        except Exception:
            # Regex fallback if truncated/malformed literal
            m = re.search(r"'decision'\s*:\s*(?:\{'value'\s*:\s*)?'([^']+)'", raw_notes)
            if m:
                decision = m.group(1)
            for rm in re.finditer(r"'rating'\s*:\s*(?:\{'value'\s*:\s*)?['\"]?(\d+(?:\.\d+)?)", raw_notes):
                ratings.append(float(rm.group(1)))
            return decision, ratings

    def _unwrap(val: Any) -> Any:
        if isinstance(val, dict) and "value" in val:
            return val["value"]
        return val

    def _walk(node: Any) -> None:
        nonlocal decision
        if isinstance(node, dict):
            if "decision" in node and not decision:
                v = _unwrap(node["decision"])
                if isinstance(v, str) and v.strip():
                    decision = v.strip()
            if "rating" in node:
                v = _unwrap(node["rating"])
                if isinstance(v, (int, float)):
                    ratings.append(float(v))
                elif isinstance(v, str):
                    m = re.match(r"\s*(\d+(?:\.\d+)?)", v)
                    if m:
                        ratings.append(float(m.group(1)))
            for child in node.values():
                if isinstance(child, (dict, list, tuple)):
                    _walk(child)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)

    _walk(obj)
    return decision, ratings


def load_iclr_2026_records(
    jsonl_path: str | Path,
    *,
    min_text_chars: int = 3000,
    max_records: int | None = None,
) -> list[dict[str, Any]]:
    """Load parsed records from HuggingFace WENJINLIU/Paper-Review-Dataset `ICLR_2026.jsonl`."""
    records: list[dict[str, Any]] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = row.get("context") or row.get("content") or ""
            if len(text) < min_text_chars:
                continue
            y, tier = normalize_iclr_decision(str(row.get("decision", "")))
            if y is None:
                continue

            avg_rating = None
            if row.get("avg_rating") not in (None, "", "None"):
                try:
                    avg_rating = float(row["avg_rating"])
                except (TypeError, ValueError):
                    avg_rating = None

            authors_raw = row.get("authors") or []
            if isinstance(authors_raw, str):
                authors = [a.strip() for a in authors_raw.split(",") if a.strip()]
            elif isinstance(authors_raw, list):
                authors = [str(a).strip() for a in authors_raw if str(a).strip()]
            else:
                authors = []

            records.append(
                {
                    "paper_id": f"ICLR2026_{row.get('id', len(records))}",
                    "openreview_id": str(row.get("id", "")),
                    "title": str(row.get("title", "")),
                    "authors": authors,
                    "abstract": str(row.get("abstract", "")),
                    "raw_text": text,
                    "venue": "ICLR",
                    "year": 2026,
                    "y_accept": y,
                    "tier": tier,
                    "decision": str(row.get("decision", "")),
                    "avg_rating": avg_rating,
                    "review_ratings": str(row.get("review_ratings", "")),
                }
            )
            if max_records is not None and len(records) >= max_records:
                break
    return records


def load_iclr_merged_records(
    jsonl_path: str | Path,
    *,
    years: set[int] | None = None,
    min_text_chars: int = 3000,
    max_records: int | None = None,
) -> list[dict[str, Any]]:
    """Load parsed records from `ICLR_merged_cleaned_huggingface.jsonl` (ICLR 2023-2025)."""
    records: list[dict[str, Any]] = []
    with Path(jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            try:
                yr = int(str(row.get("year", "")).strip())
            except ValueError:
                continue
            if years is not None and yr not in years:
                continue
            text = row.get("content") or row.get("context") or ""
            if len(text) < min_text_chars:
                continue

            decision_str = str(row.get("decision") or "")
            ratings: list[float] = []
            if not decision_str or row.get("avg_rating") is None:
                d_parsed, r_parsed = _extract_decision_and_ratings_from_related_notes(
                    row.get("related_notes")
                )
                if not decision_str:
                    decision_str = d_parsed
                ratings = r_parsed

            y, tier = normalize_iclr_decision(decision_str)
            if y is None:
                continue

            avg_rating = float(np.mean(ratings)) if ratings else None
            authors_raw = row.get("authors") or []
            if isinstance(authors_raw, str):
                authors = [a.strip() for a in authors_raw.split(",") if a.strip()]
            elif isinstance(authors_raw, list):
                authors = [str(a).strip() for a in authors_raw if str(a).strip()]
            else:
                authors = []

            records.append(
                {
                    "paper_id": f"ICLR{yr}_{row.get('id', len(records))}",
                    "openreview_id": str(row.get("id", "")),
                    "title": str(row.get("title", "")),
                    "authors": authors,
                    "abstract": str(row.get("abstract", "")),
                    "raw_text": text,
                    "venue": "ICLR",
                    "year": yr,
                    "y_accept": y,
                    "tier": tier,
                    "decision": decision_str,
                    "avg_rating": avg_rating,
                }
            )
            if max_records is not None and len(records) >= max_records:
                break
    return records


def record_to_raw_paper(rec: dict[str, Any]) -> RawPaper:
    return RawPaper(
        paper_id=rec["paper_id"],
        title=rec.get("title", ""),
        raw_text=rec["raw_text"],
        authors=rec.get("authors", []),
        abstract=rec.get("abstract", ""),
        venue=rec.get("venue", ""),
        year=rec.get("year"),
        label=rec.get("tier", ""),
        metadata={
            k: v
            for k, v in rec.items()
            if k not in ("raw_text", "abstract", "authors")
        },
    )


def load_arch_venue_papers(
    venue_key: str,
    manifest_path: str | Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load (award_papers, regular_papers) metadata for an architecture venue-year (e.g., 'ISCA_2025')."""
    import os

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    env_root = os.environ.get(manifest.get("library_root_env", "P_ACCEPT_ARCH_LIB"), "")
    raw_root = env_root or manifest.get("library_root", "")
    if not raw_root:
        raise FileNotFoundError(
            "Set environment variable P_ACCEPT_ARCH_LIB to your local architecture proceedings PDF root."
        )
    lib_root = Path(raw_root)
    v_info = manifest["venues"][venue_key]
    idx_path = (
        lib_root / v_info["index_rel_path"]
        if "index_rel_path" in v_info
        else Path(v_info["index_file"])
    )
    index_data = json.loads(idx_path.read_text(encoding="utf-8"))

    award_ids = {p["id"]: p for p in v_info["award_papers"]}
    awards: list[dict[str, Any]] = []
    regulars: list[dict[str, Any]] = []

    for entry in index_data.get("papers", []):
        pid = entry["id"]
        rel_path = entry["path"]
        abs_path = lib_root / rel_path
        if not abs_path.exists():
            continue
        item = {
            "paper_id": pid,
            "title": entry.get("title", ""),
            "abs_path": str(abs_path),
            "venue": v_info["conference"],
            "year": int(v_info["year"]),
            "is_award": pid in award_ids,
            "award_type": award_ids[pid]["award"] if pid in award_ids else "regular",
        }
        if pid in award_ids:
            awards.append(item)
        else:
            regulars.append(item)
    return awards, regulars


_GENERIC_ACADEMIC_STOPWORDS: set[str] = {
    "abstract", "introduction", "paper", "study", "work", "approach", "method", "methods",
    "framework", "system", "systems", "model", "models", "based", "using", "via", "novel",
    "new", "propose", "proposed", "present", "presented", "show", "shows", "demonstrate",
    "evaluate", "evaluation", "results", "result", "performance", "achieve", "achieves",
    "improve", "improves", "improved", "efficient", "effective", "high", "large", "scale",
    "towards", "toward", "design", "architecture", "architectures", "analysis", "problem",
    "challenge", "challenges", "existing", "prior", "state", "art", "sota", "outperforms",
    "significantly", "substantially", "however", "moreover", "furthermore", "therefore",
    "experiment", "experiments", "experimental", "benchmark", "benchmarks", "dataset",
    "datasets", "task", "tasks", "data", "time", "cost", "overhead", "speedup", "accuracy",
    "training", "learning", "network", "networks", "deep", "machine", "algorithm", "algorithms",
}


def extract_candidate_topic_query(candidate: RawPaper, *, max_terms: int = 5) -> str:
    """Extract concise subfield/domain keywords from a candidate paper's title & abstract."""
    title_txt = (candidate.title or "").strip()
    abs_txt = (candidate.abstract or candidate.raw_text[:2500] or "").strip()
    # Weight title tokens 3x so core subfield terminology dominates
    combined = f"{title_txt} {title_txt} {title_txt} {abs_txt}"
    tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9\-]{2,24}\b", combined)
    counts: dict[str, float] = {}
    display_form: dict[str, str] = {}
    for tok in tokens:
        low = tok.lower().strip("-")
        if len(low) < 3 or low in _GENERIC_ACADEMIC_STOPWORDS or low.isdigit():
            continue
        # Mild boost for domain acronyms (e.g., LLM, PIM, SRAM, GNN, KV, CXL, FPGA) and hyphenated compounds
        weight = 1.6 if (tok.isupper() and 2 <= len(tok) <= 6) or "-" in low else 1.0
        counts[low] = counts.get(low, 0.0) + weight
        if low not in display_form or (tok.isupper() and not display_form[low].isupper()):
            display_form[low] = tok
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    chosen = [display_form[k] for k, _ in ranked[:max_terms]]
    return " ".join(chosen)


def _reconstruct_openalex_abstract(inv_idx: dict[str, list[int]] | None) -> str:
    """Reconstruct plain abstract text from an OpenAlex abstract_inverted_index dict."""
    if not isinstance(inv_idx, dict) or not inv_idx:
        return ""
    pos_word: list[tuple[int, str]] = []
    for word, positions in inv_idx.items():
        if isinstance(positions, list):
            for p in positions:
                if isinstance(p, int):
                    pos_word.append((p, str(word)))
    pos_word.sort(key=lambda t: t[0])
    return " ".join(w for _, w in pos_word[:300])


def _resolve_primary_openalex_source(
    venue: str,
    *,
    headers: dict[str, str],
    venues_yaml: Path | None = None,
) -> tuple[str, str | None]:
    """Return (full_name, primary_source_id_or_None) excluding workshops/companion sub-venues."""
    full_name = _lookup_venue_full_name(venue, venues_yaml=venues_yaml)
    allow_workshop = "workshop" in venue.lower() or "workshop" in full_name.lower()
    exclude_subtrack = (
        "workshop",
        "companion",
        "latinx",
        "tiny paper",
        "poster",
        "demo",
        "extended abstract",
        "doctoral",
        "student research",
    )
    for query_name in dict.fromkeys([full_name, venue.strip()]):
        s_url = f"https://api.openalex.org/sources?search={urllib.parse.quote(query_name)}&per-page=8"
        try:
            with urllib.request.urlopen(urllib.request.Request(s_url, headers=headers), timeout=15) as r:
                srcs = json.loads(r.read()).get("results", [])
            eligible: list[tuple[int, str]] = []
            for src in srcs:
                dname = str(src.get("display_name", "")).lower()
                if not allow_workshop and any(tok in dname for tok in exclude_subtrack):
                    continue
                sid = str(src.get("id", "")).rsplit("/", 1)[-1]
                if sid:
                    eligible.append((int(src.get("works_count") or 0), sid))
            if eligible:
                eligible.sort(key=lambda t: t[0], reverse=True)
                return full_name, eligible[0][1]
        except Exception:
            continue
    return full_name, None


def suggest_same_field_papers(
    venue: str,
    year: int,
    *,
    topic: str = "",
    candidate_text: str = "",
    limit: int = 10,
    candidate_title: str = "",
    venues_yaml: Path | None = None,
    allow_openalex: bool = True,
) -> list[dict[str, Any]]:
    """Suggest same-field papers from a preset, optionally falling back to OpenAlex."""
    preset, matches = search_preset_peers(
        candidate_text or topic, venue, ref_year=year, top_k=limit, candidate_title=candidate_title
    )
    if preset is not None and int(preset["year"]) <= int(year):
        return [
            {
                "title": paper["title"],
                "year": preset["year"],
                "doi": paper.get("doi") or "",
                "url": paper.get("url") or paper.get("pdf_url") or paper.get("doi") or "",
                "pdf_url": paper.get("pdf_url") or "",
                "tier": paper.get("tier") or "",
                "similarity": paper["similarity"],
            }
            for paper in matches
        ]
    # A local pool shortfall must not send draft-derived keywords to OpenAlex.
    if not allow_openalex:
        return []
    headers = {"User-Agent": "P-Accept/0.2.5 (mailto:p-accept-research@users.noreply.github.com)"}
    full_name, src_id = _resolve_primary_openalex_source(venue, headers=headers, venues_yaml=venues_yaml)
    q = topic.strip()
    works: list[dict[str, Any]] = []
    if src_id:
        filt = f"primary_location.source.id:{src_id},publication_year:{year}"
        w_url = f"https://api.openalex.org/works?filter={urllib.parse.quote(filt)}&per-page=60"
        if q:
            w_url += f"&search={urllib.parse.quote(q)}"
        try:
            with urllib.request.urlopen(urllib.request.Request(w_url, headers=headers), timeout=20) as r:
                works = json.loads(r.read()).get("results", [])
        except Exception:
            works = []

    if not works:
        return []

    query_doc = (candidate_text or q).strip()
    if query_doc and len(works) > 1:
        work_docs = [
            f"{w.get('title') or ''} {_reconstruct_openalex_abstract(w.get('abstract_inverted_index'))}"
            for w in works
        ]
        try:
            vec = TfidfVectorizer(max_features=4000, stop_words="english")
            mat = vec.fit_transform([query_doc] + work_docs)
            sims = (mat[0] @ mat[1:].T).toarray().ravel()
            order = np.argsort(-sims)
            works = [works[int(i)] for i in order]
        except Exception:
            pass

    suggestions: list[dict[str, str]] = []
    for w in works[:limit]:
        title = str(w.get("title") or "").strip()
        if not title:
            continue
        doi = str(w.get("doi") or "").strip()
        landing = str(((w.get("primary_location") or {}).get("landing_page_url")) or doi or w.get("id") or "").strip()
        suggestions.append({"title": title, "url": landing, "doi": doi})
    return suggestions


def load_local_pdf_dir(
    pdf_dir: str | Path,
    *,
    venue: str = "",
    year: int | None = None,
    limit: int = 20,
    candidate_text: str = "",
    strategy: str = "topic_matched",  # "topic_matched" or "random"
    seed: int = 42,
    prefer_verified: bool = False,
) -> list[RawPaper]:
    """Load up to `limit` PDFs from a local directory, selecting same-field peers when > limit PDFs exist."""
    papers = iter_local_pdfs(
        Path(pdf_dir), venue=venue, year=year, initial_limit=limit, candidate_text=candidate_text,
        strategy=strategy, seed=seed, prefer_verified=prefer_verified,
        provenance=read_peer_provenance(Path(pdf_dir)),
    )
    return list(islice(papers, limit))


def iter_local_pdfs(
    directory: Path,
    *,
    venue: str,
    year: int | None = None,
    initial_limit: int,
    candidate_text: str,
    strategy: str,
    seed: int,
    prefer_verified: bool,
    provenance: dict[str, dict],
) -> Iterator[RawPaper]:
    """Order a directory once and extract full text only as more peers are needed."""
    all_pdfs = sorted(directory.glob("*.pdf"))
    preferences = {
        path: (peer_source_priority(str(provenance.get(path.name, {}).get("provenance"))) if prefer_verified else 0)
        for path in all_pdfs
    }
    if len(all_pdfs) <= initial_limit:
        chosen_pdfs = all_pdfs
    elif strategy == "topic_matched" and candidate_text.strip():
        # Fast Page-0 + abstract scan to select the closest same-field papers without blinding all 400 PDFs
        readable: list[Path] = []
        snippets: list[str] = []
        for p in all_pdfs:
            try:
                with pymupdf.open(str(p)) as doc:
                    snip = doc[0].get_text("text")[:2500] if len(doc) else ""
            except _PDF_READ_ERRORS as exc:
                _LOG.warning("Skipping unreadable reference PDF %s: %s", p.name, exc)
                continue
            readable.append(p)
            title = provenance.get(p.name, {}).get("title") or ""
            snippets.append(f"{title} {snip}".strip())
        if not readable:
            return
        try:
            vec = TfidfVectorizer(max_features=5000, stop_words="english")
            mat = vec.fit_transform([candidate_text[:4000]] + snippets)
            sims = (mat[0] @ mat[1:].T).toarray().ravel()
        except ValueError:  # Empty TF-IDF vocabulary
            sims = np.zeros(len(readable))

        # Keep the shortlist independent of filenames, even for identical cover pages.
        counts = Counter(snippets)

        def topic_key(i: int) -> tuple[int, float, str, bytes]:
            path, text = readable[i], snippets[i]
            digest = hashlib.sha256(path.read_bytes()).digest() if counts[text] > 1 else b""
            return preferences[path], -sims[i], text, digest

        chosen_pdfs = [readable[i] for i in sorted(range(len(readable)), key=topic_key)]
    else:
        rng = random.Random(seed)
        # Keep the original seeded sample, then provide unused files as replacements.
        chosen_pdfs = rng.sample(all_pdfs, len(all_pdfs) if provenance else initial_limit)
        if len(chosen_pdfs) < len(all_pdfs):
            chosen = set(chosen_pdfs)
            remaining = [p for p in all_pdfs if p not in chosen]
            rng.shuffle(remaining)
            chosen_pdfs.extend(remaining)

    if provenance and any(
        isinstance(provenance.get(p.name, {}).get("rerank_score"), (int, float))
        for p in all_pdfs
    ):
        chosen_pdfs.sort(
            key=lambda p: (
                0 if provenance.get(p.name, {}).get("rerank_score") is not None else 1,
                -float(provenance.get(p.name, {}).get("relevance_4d_score") or provenance.get(p.name, {}).get("rerank_score") or 0),
                -float(provenance.get(p.name, {}).get("similarity") or 0),
                preferences[p],
            )
        )
    else:
        chosen_pdfs.sort(key=preferences.__getitem__)
    for p in chosen_pdfs:
        try:
            rp = blind_pdf_file(p, paper_id=p.stem, venue=venue, year=year, label="reference")
        except _PDF_READ_ERRORS as exc:
            _LOG.warning("Skipping unreadable reference PDF %s: %s", p.name, exc)
            continue
        prov_entry = provenance.get(p.name, {})
        if isinstance(prov_entry, dict):
            if prov_entry.get("tier"):
                rp.metadata["tier"] = str(prov_entry["tier"]).strip().lower()
            if prov_entry.get("award_name"):
                rp.metadata["award_name"] = str(prov_entry["award_name"]).strip()
            if prov_entry.get("title") and not rp.title:
                rp.title = str(prov_entry["title"]).strip()
        yield rp


def _save_sourced_pdf(dest: Path, source: dict, provenance: dict, *, timeout: int = 30) -> bool:
    """Reuse a matching sourced PDF, or fetch and record the verified copy."""
    cached = provenance.get(dest.name, {})
    min_pages = min_pages_for_venue(source["venue"])
    if all(cached.get(field) == source[field] for field in source):
        try:
            if _pdf_page_count(dest.read_bytes()) >= min_pages:
                return True
        except OSError:
            pass
    try:
        data = _read_url(source["source_url"], timeout)
    except (OSError, ValueError, http.client.HTTPException):
        return False
    pages = _pdf_page_count(data)
    if pages < min_pages:
        return False
    _cache_pdf(dest, data)
    provenance[dest.name] = {**source, "pages": pages}
    return True


def _lookup_venue_full_name(venue: str, venues_yaml: Path | None = None) -> str:
    """Resolve full canonical venue name from configs/venues.yaml for exact OpenAlex source matching."""
    import yaml

    yp = venues_yaml or bundled_path("configs", "venues.yaml")
    if yp.exists():
        cfg = yaml.safe_load(yp.read_text(encoding="utf-8")) or {}
        venues = cfg.get("venues") or {}
        for k, v in venues.items():
            if k.lower() == venue.strip().lower() and isinstance(v, dict) and v.get("full_name"):
                return str(v["full_name"])
    return venue.strip()


def _matches_candidate(title: str, candidate_title: str) -> bool:
    return title_jaccard(title_tokens(title), title_tokens(candidate_title)) >= 0.80


def fetch_openalex_references(
    venue: str,
    year: int,
    out_dir: str | Path,
    *,
    count: int = 10,
    topic: str = "",
    candidate_text: str = "",
    min_similarity: float = 0.06,
    seed: int = 42,
    venues_yaml: Path | None = None,
    max_attempts: int | None = None,
    _seen: set[tuple[str, str]] | None = None,
    _candidate_title: str = "",
) -> list[Path]:
    """Automatically fetch up to `count` open-access same-field accepted PDFs for ANY venue via OpenAlex."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "P-Accept/0.2.5 (mailto:p-accept-research@users.noreply.github.com)"}

    # Step 1: Resolve primary main-track OpenAlex source ID (avoiding workshops/companion/sub-venues)
    _, src_id = _resolve_primary_openalex_source(venue, headers=headers, venues_yaml=venues_yaml)

    # Step 2: Query OpenAlex works for that primary source + year (same-field search when topic is provided)
    works: list[dict[str, Any]] = []
    if src_id:
        filt = f"primary_location.source.id:{src_id},publication_year:{year},open_access.is_oa:true"
        w_url = f"https://api.openalex.org/works?filter={urllib.parse.quote(filt)}&per-page={min(100, max(50, count * 5))}"
        if topic.strip():
            w_url += f"&search={urllib.parse.quote(topic.strip())}"
        try:
            with urllib.request.urlopen(urllib.request.Request(w_url, headers=headers), timeout=20) as r:
                works = json.loads(r.read()).get("results", [])
        except Exception:
            works = []

    # Step 3: Rank by same-field TF-IDF similarity when candidate_text is given (rejecting apples-to-pears off-topic papers!)
    query_doc = (candidate_text or "").strip()
    if query_doc and works:
        work_docs = [
            f"{w.get('title') or ''} {_reconstruct_openalex_abstract(w.get('abstract_inverted_index'))}".strip()
            for w in works
        ]
        if any(work_docs):
            try:
                vec = TfidfVectorizer(max_features=4000, stop_words="english")
                mat = vec.fit_transform([query_doc[:4000]] + work_docs)
                sims = (mat[0] @ mat[1:].T).toarray().ravel()
                scored = sorted(zip(sims, works), key=lambda t: float(t[0]), reverse=True)
                works = [w for s, w in scored if float(s) >= float(min_similarity)]
            except Exception:
                pass
    elif not topic.strip():
        # Unbiased shuffle only when user explicitly requested venue-wide random sampling (no candidate/topic)
        rng = random.Random(seed)
        rng.shuffle(works)

    provenance = read_peer_provenance(out)
    saved: list[Path] = []
    safe_venue = re.sub(r"[^A-Za-z0-9_-]+", "_", venue.strip()) or "venue"
    attempt_cap = max(40, count * 2) if max_attempts is None else max(0, max_attempts)
    for w in works[:attempt_cap]:
        if len(saved) >= count:
            break
        wid = str(w.get("id", "")).rsplit("/", 1)[-1] or f"work_{len(saved)}"
        dest = out / f"{safe_venue}_{year}_{wid}.pdf"
        title = w.get("title") or ""
        if _matches_candidate(title, _candidate_title):
            continue

        # Collect candidate direct PDF URLs (preferring pdf_url & arXiv PDFs)
        cand_urls: list[str] = []
        best_oa = w.get("best_oa_location") or {}
        if best_oa.get("pdf_url"):
            cand_urls.append(str(best_oa["pdf_url"]))
        for loc in w.get("locations") or []:
            if isinstance(loc, dict) and loc.get("pdf_url"):
                u = str(loc["pdf_url"])
                if u not in cand_urls:
                    cand_urls.append(u)
        oa_url = (w.get("open_access") or {}).get("oa_url")
        if oa_url:
            u = str(oa_url)
            if "arxiv.org/abs/" in u:
                u = u.replace("/abs/", "/pdf/") + ".pdf"
            if u not in cand_urls:
                cand_urls.append(u)

        keys = paper_identity_keys({"title": title, "doi": w.get("doi")})
        for url in cand_urls:
            keys.update(paper_identity_keys({"pdf_url": url}))
        if _seen is not None and keys & _seen:
            continue
        official = dict.fromkeys(url for candidate in cand_urls[:3] for url in _official_pdf_urls(candidate))
        sources = [
            {"source_url": u, "provenance": "official_proceedings", "arxiv_version": None}
            for u in official
        ]
        for source in sources:
            if _save_sourced_pdf(dest, {
                **source, "paper_id": wid, "title": title, "venue": venue, "year": year,
                "tier": None, "similarity": None,
            }, provenance):
                break
        else:
            if not any(_is_arxiv_url(u) for u in cand_urls):
                continue
            resolved = resolve_arxiv_pdf_by_title(title, venue=venue, ref_year=year)
            if not resolved or (_seen is not None and paper_identity_keys(resolved) & _seen):
                continue
            if not _save_sourced_pdf(dest, {
                "source_url": resolved["pdf_url"], "provenance": resolved["provenance"],
                "arxiv_version": resolved["arxiv_version"], "paper_id": wid, "title": title,
                "venue": venue, "year": year, "tier": None, "similarity": None,
            }, provenance):
                continue
            keys.update(paper_identity_keys(resolved))
        if dest not in saved:
            saved.append(dest)
            if _seen is not None:
                _seen.update(keys)
    if saved:
        write_peer_provenance(out, provenance)
    return saved[:count]


def fetch_arxiv_references(
    venue: str,
    year: int,
    out_dir: str | Path,
    *,
    count: int = 10,
    topic: str = "",
    _seen: set[tuple[str, str]] | None = None,
    _candidate_title: str = "",
) -> list[Path]:
    """Download up to `count` arXiv PDFs matching a venue+year query (preferring comment-verified accepts)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    query_parts = [f'all:"{venue} {year}"']
    if topic:
        query_parts.append(f'all:"{topic}"')
    q = urllib.parse.quote(" AND ".join(query_parts))
    url = f"https://export.arxiv.org/api/query?search_query={q}&start=0&max_results={max(25, count * 3)}&sortBy=relevance"
    req = urllib.request.Request(url, headers={"User-Agent": "P-Accept/0.2.5 (research tool)"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        xml_data = resp.read()

    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    root = ET.fromstring(xml_data)
    entries = root.findall("atom:entry", ns)

    venue = normalize_venue_name(venue)
    candidates = []
    for entry in entries:
        source = _arxiv_entry_source(entry, venue, year)
        title = entry.findtext("atom:title", default="", namespaces=ns)
        if source and not _matches_candidate(title, _candidate_title):
            candidates.append((entry, title, source))
    candidates.sort(key=lambda item: item[2]["venue_confirmed"], reverse=True)

    provenance = read_peer_provenance(out)
    saved: list[Path] = []
    safe_venue = re.sub(r"[^A-Za-z0-9_-]+", "_", venue.strip()) or "venue"
    for entry, title, source in candidates:
        if len(saved) >= count:
            break
        arxiv_id = source["arxiv_id"]
        dest = out / f"{safe_venue}_{year}_{arxiv_id.replace('/', '_')}.pdf"
        keys = paper_identity_keys({
            "title": title, "arxiv_id": arxiv_id,
            "doi": entry.findtext("arxiv:doi", default="", namespaces=ns),
        })
        if dest in saved or (_seen is not None and keys & _seen):
            continue
        if _save_sourced_pdf(dest, {
            "source_url": source["pdf_url"], "provenance": source["provenance"],
            "arxiv_version": source["arxiv_version"], "paper_id": arxiv_id, "title": title,
            "venue": venue, "year": year, "tier": None, "similarity": None,
        }, provenance, timeout=35):
            saved.append(dest)
            if _seen is not None:
                _seen.update(keys)
    if saved:
        write_peer_provenance(out, provenance)
    return saved[:count]


def fetch_open_access_peers(
    venue: str,
    year: int,
    out_dir: str | Path,
    *,
    k: int = 10,
    topic: str = "",
    candidate_text: str = "",
    candidate_title: str = "",
    min_similarity: float = 0.06,
    seed: int = 42,
    venues_yaml: Path | None = None,
    rerank_model: str | None = None,
) -> list[Path]:
    """Fetch preset peers first and fill remaining slots with OpenAlex and arXiv."""
    if k <= 0:
        return []
    venue = normalize_venue_name(venue)
    seen: set[tuple[str, str]] = set()
    saved: list[Path] = []
    preset, matches = search_preset_peers(
        candidate_text or topic, venue, ref_year=year, top_k=max(40, k),
        candidate_title=candidate_title, rerank_model=rerank_model,
    )
    if preset is not None and int(preset["year"]) <= int(year):
        result = download_preset_peers(
            preset, matches, k=k, cache_dir=Path(out_dir), max_attempts=max(40, k),
            preserve_rank_order=True if rerank_model else None,
        )
        saved.extend(result["pdf_paths"])
        for paper in result["fetched_records"]:
            seen.update(paper_identity_keys(paper))
    if len(saved) < k:
        fallback_text = f"{candidate_title} {candidate_text}".strip() if candidate_text else ""
        saved.extend(fetch_openalex_references(
            venue, year, out_dir, count=k - len(saved), topic=topic,
            candidate_text=fallback_text, min_similarity=min_similarity, seed=seed,
            venues_yaml=venues_yaml, _seen=seen, _candidate_title=candidate_title,
        ))
    if len(saved) < k:
        try:
            saved.extend(fetch_arxiv_references(
                venue, year, out_dir, count=k - len(saved), topic=topic,
                _seen=seen, _candidate_title=candidate_title,
            ))
        except (OSError, ValueError, ET.ParseError, http.client.HTTPException):
            pass
    return saved


def fetch_venue_references(
    venue: str,
    year: int,
    out_dir: str | Path,
    *,
    count: int = 10,
    topic: str = "",
    candidate_text: str = "",
    candidate_title: str = "",
    min_similarity: float = 0.06,
    seed: int = 42,
    venues_yaml: Path | None = None,
    rerank_model: str | None = None,
) -> list[Path]:
    """Fetch accepted reference PDFs through the preset-first retrieval pipeline."""
    return fetch_open_access_peers(
        venue, year, out_dir, k=count, topic=topic, candidate_text=candidate_text,
        candidate_title=candidate_title, min_similarity=min_similarity, seed=seed,
        venues_yaml=venues_yaml, rerank_model=rerank_model,
    )


def select_reference_pool(
    candidate_text: str,
    pool_records: list[dict[str, Any]],
    *,
    k: int = 10,
    strategy: str = "random",  # "random" or "topic_matched"
    seed: int = 42,
    exclude_id: str | None = None,
) -> list[dict[str, Any]]:
    """Select K reference papers from a pool of accepted papers (random or TF-IDF topic-matched)."""
    eligible = [r for r in pool_records if r.get("paper_id") != exclude_id]
    if len(eligible) <= k:
        return list(eligible)

    if strategy == "random":
        rng = random.Random(seed)
        return rng.sample(eligible, k)

    if strategy == "topic_matched":
        docs = [candidate_text] + [
            (r.get("abstract") or r.get("abstract_snippet") or r.get("raw_text") or r.get("blind_text", ""))[:2500]
            for r in eligible
        ]
        vec = TfidfVectorizer(max_features=5000, stop_words="english")
        mat = vec.fit_transform(docs)
        sims = (mat[0] @ mat[1:].T).toarray().ravel()
        top_idx = np.argsort(-sims)[:k]
        return [eligible[int(i)] for i in top_idx]

    raise ValueError(f"Unknown selection strategy: {strategy!r}")
