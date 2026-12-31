"""Local accepted-paper catalogs and open-access PDF retrieval."""

from __future__ import annotations

import gzip
import hashlib
import http.client
import json
import os
import re
import sys
import tempfile
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pymupdf
from sklearn.feature_extraction.text import TfidfVectorizer

from p_accept.resources import bundled_path

_VENUES = {
    name.casefold(): name
    for name in (
        "NeurIPS", "ICLR", "ICML", "CVPR", "ICCV", "ECCV", "ACL", "EMNLP",
        "AAAI", "COLM", "KDD", "ISCA", "ASPLOS", "MICRO", "HPCA", "DAC",
        "OSDI", "SOSP", "SIGMOD", "CHI", "CCS", "MICCAI",
    )
}
_FULL_LENGTH_VENUES = set(_VENUES.values()) - {"DAC"}
_VENUES.update({"nips": "NeurIPS", "asp-dac": "ASP-DAC", "date": "DATE", "iccad": "ICCAD"})
_VENUE_NAMES = {
    "ISCA": "symposium on computer architecture",
    "ASPLOS": "architectural support for programming languages and operating systems",
    "MICRO": "symposium on microarchitecture",
    "HPCA": "high performance computer architecture",
    "ICLR": "international conference on learning representations",
    "NeurIPS": "neural information processing systems",
    "ICML": "international conference on machine learning",
    "DAC": "design automation conference",
    "ASP-DAC": "asia and south pacific design automation conference",
    "DATE": "design automation and test in europe",
    "ICCAD": "international conference on computer aided design",
    "CVPR": "computer vision and pattern recognition",
    "ACL": "annual meeting of the association for computational linguistics",
    "EMNLP": "empirical methods in natural language processing",
    "ICCV": "international conference on computer vision",
    "ECCV": "european conference on computer vision",
    "COLM": "conference on language modeling",
    "AAAI": "aaai conference on artificial intelligence",
    "KDD": "sigkdd conference on knowledge discovery and data mining",
    "OSDI": "operating systems design and implementation",
    "SOSP": "symposium on operating systems principles",
    "SIGMOD": "international conference on management of data",
    "CHI": "human factors in computing systems",
    "CCS": "computer and communications security",
    "MICCAI": "medical image computing and computer assisted intervention",
}
_STUB = re.compile(
    r"\b(?:workshops?|findings|extended abstract|short paper|demo paper|poster abstract|tiny paper|[234] pages?)\b"
)
_ACCEPTANCE = re.compile(r"\b(?:camera ready|accepted (?:at|to|for|in)|to appear in|main track)\b")
_NAMED_ACCEPTANCE = re.compile(r"\b(?:accepted (?:at|to|for|in)|to appear in|camera ready (?:for|at)) [a-z]")
_PEER_SOURCE_PRIORITY = {"official_proceedings": 0, "arxiv_venue_verified": 0, "arxiv_preprint": 1}
_PEER_SIDECAR = "peer_provenance.json"
_ATOM = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_OPENREVIEW_HOSTS = ("openreview.net", "api2.openreview.net")
_OPENREVIEW_HEADERS = {
    "Accept": "application/pdf,*/*",
    "Referer": "https://openreview.net/",
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
}
_FEATURED_TIERS = {"award", "oral", "spotlight"}
PROVISIONAL_TOP = "provisional_top"
_HTTP_ERRORS = (OSError, ValueError, http.client.HTTPException)
_HEADERS = {"User-Agent": "P-Accept (academic research tool)"}
_RETRIEVAL_CACHE_VERSION = "v2_4dim"
_DIRECT_RERANK_MAX_POOL = 260
CONTRIBUTION_TYPES = (
    "empirical_study",
    "benchmark_dataset",
    "algorithm_method",
    "theory",
    "system_infra",
    "survey_position",
)
_RELEVANCE_4D_WEIGHTS = {
    "topic": 0.30,
    "problem": 0.30,
    "method": 0.20,
    "contribution": 0.20,
}
_COMPATIBLE_CONTRIB_PAIRS = frozenset({
    frozenset({"empirical_study", "benchmark_dataset"}),
    frozenset({"algorithm_method", "system_infra"}),
})
_MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024
_READ_CHUNK_BYTES = 65536


def _presets_dir() -> Path:
    override = os.environ.get("P_ACCEPT_PRESETS_DIR")
    if override:
        return Path(override).expanduser()
    return bundled_path("data", "presets")


def list_presets() -> list[dict]:
    """Read the available venue-year entries from the local catalog."""
    try:
        with (_presets_dir() / "manifest.json").open(encoding="utf-8") as manifest:
            return json.load(manifest)["presets"]
    except FileNotFoundError:
        return []


def normalize_venue_name(venue: str) -> str:
    """Return the canonical spelling for known venue acronyms."""
    venue = venue.strip()
    return _VENUES.get(venue.casefold(), venue)


def min_pages_for_venue(venue: str) -> int:
    """Return the minimum page count for a full-length peer."""
    return 7 if normalize_venue_name(venue) in _FULL_LENGTH_VENUES else 5


def reference_pool_choice(
    venue: str, year: int | None, ref_venue: str | None, ref_year: int | None,
) -> tuple[str, int | None]:
    """Resolve the peer reference venue & year without changing the target venue or its prior."""
    if not ref_venue or not str(ref_venue).strip():
        return venue, ref_year
    ref = normalize_venue_name(ref_venue)
    target = normalize_venue_name(venue)
    # Convenient default year mapping for ICML 2027 when --ref-year is omitted.
    if target == "ICML" and year == 2027 and ref_year is None:
        if ref == "ICLR":
            return ref, 2027
        if ref == "ICML":
            return ref, 2026
    if ref != target:
        preset = resolve_preset(ref, target_year=year, ref_year=ref_year)
        if not preset or (ref_year is not None and int(preset["year"]) != int(ref_year)):
            if ref_year is not None:
                raise ValueError(f"No bundled preset catalog found for {ref} {ref_year}.")
            raise ValueError(f"No bundled preset catalog found for reference venue '{ref}'.")
        return preset["venue"], int(preset["year"])
    if ref_year is not None:
        preset = resolve_preset(ref, ref_year=ref_year)
        if preset is not None and int(preset["year"]) != int(ref_year):
            raise ValueError(f"No bundled preset catalog found for {ref} {ref_year}.")
    return ref, ref_year


def resolve_preset(
    venue: str, target_year: int | None = None, ref_year: int | None = None
) -> dict | None:
    """Resolve the requested reference year against available catalogs."""
    name = normalize_venue_name(venue).casefold()
    entries = sorted(
        (entry for entry in list_presets() if normalize_venue_name(entry["venue"]).casefold() == name),
        key=lambda entry: int(entry["year"]),
    )
    if not entries:
        return None
    if ref_year is not None:
        return next((entry for entry in reversed(entries) if int(entry["year"]) <= ref_year), entries[0])
    if target_year is not None:
        return next((entry for entry in reversed(entries) if int(entry["year"]) < target_year), entries[0])
    return entries[-1]


def resolve_multi_year_presets(
    venue: str,
    target_year: int | None = None,
    ref_year: int | None = None,
    *,
    n_years: int = 1,
) -> list[dict]:
    """Return up to n_years newest eligible reference presets (ordered newest first: T-1, T-2, T-3)."""
    n_req = max(1, int(n_years))
    name = normalize_venue_name(venue).casefold()
    entries = sorted(
        (entry for entry in list_presets() if normalize_venue_name(entry["venue"]).casefold() == name),
        key=lambda entry: int(entry["year"]),
    )
    if not entries:
        return []
    if ref_year is not None:
        eligible = [e for e in entries if int(e["year"]) <= int(ref_year)]
    elif target_year is not None:
        eligible = [e for e in entries if int(e["year"]) < int(target_year)]
    else:
        eligible = list(entries)
    if not eligible:
        eligible = [entries[0]]
    return list(reversed(eligible))[:n_req]


def load_preset_papers(preset_entry: dict) -> list[dict]:
    """Decompress a catalog's paper records."""
    with gzip.open(_presets_dir() / preset_entry["filename"], "rt", encoding="utf-8") as papers:
        return json.load(papers)


def provisional_preset(venue: str, year: int | None = None) -> dict | None:
    """Use a temporary cohort only while its exact catalog declares one."""
    preset = resolve_preset(venue, ref_year=year)
    if not preset or (year is not None and int(preset["year"]) != year):
        return None
    if preset.get(PROVISIONAL_TOP, {}).get("official") is False and preset["tiers"].get(PROVISIONAL_TOP):
        return preset
    return None


def title_tokens(title: str) -> set[str]:
    normalized = unicodedata.normalize("NFKC", title).casefold()
    return set(re.findall(r"[^\W_]+", normalized))


def title_jaccard(first: set[str], second: set[str]) -> float:
    union = first | second
    return len(first & second) / len(union) if union else 0.0


def _light_stem(text: str) -> str:
    """Normalize simple English inflections so 'judges' matches 'judge' and 'attributes' matches 'attribute'."""
    tokens = re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", text).casefold())
    stemmed: list[str] = []
    for word in tokens:
        if len(word) > 5 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 4 and word.endswith("ing"):
            word = word[:-3]
        elif len(word) > 4 and word.endswith("ed"):
            word = word[:-2]
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        stemmed.append(word)
    return " ".join(stemmed)


def _hybrid_lexical_scores(
    papers: list[dict],
    candidate_text: str,
    candidate_title: str = "",
    *,
    expanded_terms: list[str] | None = None,
    target_areas: set[str] | None = None,
) -> np.ndarray:
    """Score catalog papers via stemmed word + char n-gram TF-IDF with optional area/query expansion."""
    if len(papers) <= 5 and not expanded_terms and not target_areas:
        documents = []
        for paper in papers:
            title = paper.get("title") or ""
            keywords = paper.get("keywords") or ""
            if isinstance(keywords, list):
                keywords = " ".join(keywords)
            documents.append(f"{title} {title} {paper.get('area') or ''} {keywords}")
        query = f"{candidate_title} {candidate_title} {candidate_text[:3000]}"
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=25000)
        try:
            matrix = vectorizer.fit_transform(documents)
        except ValueError as exc:
            if "empty vocabulary" not in str(exc):
                raise
            return np.zeros(len(papers))
        return (vectorizer.transform([query]) @ matrix.T).toarray().ravel()

    stem_docs: list[str] = []
    raw_docs: list[str] = []
    for paper in papers:
        title = paper.get("title") or ""
        keywords = paper.get("keywords") or ""
        if isinstance(keywords, list):
            keywords = " ".join(keywords)
        area = paper.get("area") or ""
        stem_docs.append(_light_stem(f"{title} {title} {keywords} {keywords} {area}"))
        raw_docs.append(f"{title} {keywords} {area}")

    base_query = f"{candidate_title} {candidate_title} {candidate_text[:3000]}"
    stem_query = _light_stem(base_query)
    try:
        v_word = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True, max_features=35000)
        m_word = v_word.fit_transform(stem_docs)
        s_word = (v_word.transform([stem_query]) @ m_word.T).toarray().ravel()
    except ValueError as exc:
        if "empty vocabulary" not in str(exc):
            raise
        return np.zeros(len(papers))

    if expanded_terms:
        exp_query = _light_stem(" ".join(expanded_terms))
        s_exp = (v_word.transform([exp_query]) @ m_word.T).toarray().ravel()
        scores = 0.45 * s_word + 0.55 * s_exp
    else:
        try:
            v_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5), sublinear_tf=True, max_features=40000)
            m_char = v_char.fit_transform(raw_docs)
            s_char = (v_char.transform([base_query]) @ m_char.T).toarray().ravel()
            scores = 0.65 * s_word + 0.35 * s_char
        except ValueError:
            scores = s_word

    if target_areas:
        norm_targets = {a.casefold() for a in target_areas if a}
        boost = np.array(
            [0.04 if str(paper.get("area") or "").casefold() in norm_targets else 0.0 for paper in papers]
        )
        scores = scores + boost
    return scores


def _retrieval_cache_path() -> Path:
    return Path.home() / ".cache" / "p-accept" / "retrieval_cache.json"


def _read_retrieval_cache(cache_key: str) -> dict | None:
    path = _retrieval_cache_path()
    try:
        store = json.loads(path.read_text(encoding="utf-8"))
        val = store.get(cache_key)
        return val if isinstance(val, dict) else None
    except (OSError, ValueError):
        return None


def _write_retrieval_cache(cache_key: str, value: dict) -> None:
    path = _retrieval_cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        store = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(store, dict):
            store = {}
    except (OSError, ValueError):
        store = {}
    store[cache_key] = value
    _cache_pdf(path, (json.dumps(store, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def _normalize_contribution_type(raw: object) -> str:
    val = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    if val in CONTRIBUTION_TYPES:
        return val
    aliases = {
        "empirical": "empirical_study",
        "analysis": "empirical_study",
        "evaluation": "empirical_study",
        "benchmark": "benchmark_dataset",
        "dataset": "benchmark_dataset",
        "method": "algorithm_method",
        "algorithm": "algorithm_method",
        "theoretical": "theory",
        "system": "system_infra",
        "infrastructure": "system_infra",
        "survey": "survey_position",
        "position": "survey_position",
    }
    for k, v in aliases.items():
        if k in val:
            return v
    return "algorithm_method"


def compute_4d_relevance_score(
    scores_4d: dict[str, float],
    *,
    cand_contrib_type: str | None = None,
    peer_contrib_type: str | None = None,
) -> float:
    """Compute weighted 4D relevance in [1.0, 5.0] with a soft cross-contribution-type penalty."""
    total = 0.0
    for dim, w in _RELEVANCE_4D_WEIGHTS.items():
        v = float(scores_4d.get(dim, 3.0))
        v = max(1.0, min(5.0, v))
        total += w * v
    if cand_contrib_type and peer_contrib_type:
        c_t = _normalize_contribution_type(cand_contrib_type)
        p_t = _normalize_contribution_type(peer_contrib_type)
        if c_t != p_t:
            if frozenset({c_t, p_t}) in _COMPATIBLE_CONTRIB_PAIRS:
                total -= 0.12
            else:
                total -= 0.40
    return round(max(1.0, min(5.0, total)), 4)


def _assert_supervised_retrieval_model(rerank_model: str) -> None:
    supervised_shim_url = (os.environ.get("LLM_SHIM_URL") or "").strip()
    if supervised_shim_url:
        rm_low = rerank_model.strip().lower()
        if not rm_low.startswith(("shim:", "mock:")):
            raise ValueError(
                f"Refusing retrieval model '{rerank_model}' inside a supervised `llm-shim run` environment; "
                "use 'shim:<model>' (or '--retrieval-model auto') so retrieval stays fenced and cache-scoped."
            )


def _semantic_rerank_papers(
    papers: list[dict],
    candidate_text: str,
    candidate_title: str,
    *,
    venue: str,
    ref_year: int,
    top_k: int,
    rerank_model: str,
    allowed_tiers: frozenset[str] | None,
) -> list[dict] | None:
    """Two-stage 4D semantic peer retrieval: LLM query+profile expansion + 4-dimension LLM reranking."""
    from p_accept.evaluators import create_evaluator

    _assert_supervised_retrieval_model(rerank_model)

    tier_sig = ",".join(sorted(allowed_tiers)) if allowed_tiers else "all"
    want_size = max(int(top_k), 25)
    catalog_hasher = hashlib.sha256()
    for p in papers:
        kw = p.get("keywords") or ""
        if isinstance(kw, list):
            kw = ", ".join(str(x) for x in kw)
        catalog_hasher.update(
            f"{p.get('id') or ''}|{p.get('tier') or ''}|{p.get('area') or ''}|{p.get('title') or ''}|{kw}\n".encode(
                "utf-8", errors="replace"
            )
        )
    key_obj: dict[str, Any] = {
        "v": _RETRIEVAL_CACHE_VERSION,
        "model": rerank_model,
        "venue": venue,
        "year": ref_year,
        "tiers": tier_sig,
        "want_size": want_size,
        "n_papers": len(papers),
        "catalog_sha": catalog_hasher.hexdigest()[:16],
        "title": candidate_title.strip(),
        "text": candidate_text.strip()[:3000],
    }
    if rerank_model.strip().lower().startswith("shim:"):
        from p_accept.evaluators.openai_compat import resolve_shim_cache_identity

        shim_id = resolve_shim_cache_identity(
            "shim",
            fallback_endpoint=os.environ.get("OPENAI_BASE_URL") or "",
        )
        if shim_id:
            key_obj["cache_identity"] = shim_id
    key_payload = json.dumps(key_obj, sort_keys=True)
    cache_key = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:24]
    cached = _read_retrieval_cache(cache_key)

    candidate_tokens = title_tokens(candidate_title)
    eligible = [
        p for p in papers
        if not (candidate_tokens and title_jaccard(candidate_tokens, title_tokens(p.get("title") or "")) >= 0.80)
    ]
    if not eligible:
        return []

    by_id: dict[str, dict] = {}
    for idx, p in enumerate(eligible):
        pid = str(p.get("id") or f"idx_{idx}")
        by_id[pid] = p

    selected_items: list[dict] | None = None
    cand_contrib_type: str | None = None
    if cached and isinstance(cached.get("selected"), list):
        selected_items = cached["selected"]
        cand_contrib_type = cached.get("candidate_contribution_type")
    else:
        evaluator = create_evaluator(rerank_model, reasoning_effort="low")
        expanded_terms: list[str] = []
        target_areas: set[str] = set()
        if len(eligible) <= _DIRECT_RERANK_MAX_POOL:
            recall_pool = eligible
        else:
            areas = sorted({str(p.get("area") or "") for p in eligible if p.get("area")})
            area_block = f"\nAllowed venue areas:\n{json.dumps(areas, indent=2)}\n" if areas else ""
            exp_prompt = (
                f"You are an academic retrieval query planner for {venue} {ref_year} peer matching.\n"
                "Given the candidate paper below, output ONLY a JSON object with:\n"
                '- "contribution_type": one of ["empirical_study", "benchmark_dataset", "algorithm_method", '
                '"theory", "system_infra", "survey_position"]\n'
                '- "query_terms": list of 20 concise subfield, research-problem, method, and benchmark phrases '
                "(including close synonyms that peers in the exact same research area use in titles or keywords)\n"
                '- "target_areas": list of 2-4 most relevant areas from the allowed list (or [] if none provided).\n'
                f"{area_block}\n"
                f"Candidate title: {candidate_title}\n"
                f"Candidate excerpt:\n{candidate_text[:2500]}\n"
            )
            exp_resp = evaluator.complete_json(
                "Output only a valid JSON object for academic literature query expansion.",
                exp_prompt,
                temperature=0.0,
                max_tokens=850,
                retries=2,
            )
            if isinstance(exp_resp.parsed, dict):
                expanded_terms = [str(t) for t in (exp_resp.parsed.get("query_terms") or []) if str(t).strip()]
                target_areas = {str(a) for a in (exp_resp.parsed.get("target_areas") or []) if str(a).strip()}
                if exp_resp.parsed.get("contribution_type"):
                    cand_contrib_type = _normalize_contribution_type(exp_resp.parsed.get("contribution_type"))

            scores_total = _hybrid_lexical_scores(
                eligible, candidate_text, candidate_title,
                expanded_terms=expanded_terms, target_areas=target_areas,
            )
            scores_exp = (
                _hybrid_lexical_scores(eligible, candidate_text, candidate_title, expanded_terms=expanded_terms)
                if expanded_terms
                else scores_total
            )
            seen_idx: set[int] = set()
            recall_pool = []
            for idx in list(np.argsort(-scores_total, kind="stable")[:80]) + list(np.argsort(-scores_exp, kind="stable")[:40]):
                idx_i = int(idx)
                if idx_i not in seen_idx:
                    seen_idx.add(idx_i)
                    recall_pool.append(eligible[idx_i])
                if len(recall_pool) >= 100:
                    break

        want_n = min(len(recall_pool), max(top_k, 25))
        lines: list[str] = []
        for rank_i, p in enumerate(recall_pool, start=1):
            pid = str(p.get("id") or f"idx_{rank_i}")
            area = str(p.get("area") or "")[:35]
            kw = p.get("keywords") or ""
            if isinstance(kw, list):
                kw = ", ".join(kw)
            kw_s = str(kw)[:90]
            tier_s = str(p.get("tier") or "")
            lines.append(f"{rank_i}. [{pid}] ({tier_s} | {area}) {p.get('title') or ''} | kw: {kw_s}")

        rerank_prompt = (
            f"You are a Senior Area Chair selecting the {want_n} MOST RELEVANT same-subfield {venue} {ref_year} "
            "peer papers to serve as blind evaluation benchmarks for a candidate manuscript.\n\n"
            f"Candidate Title: {candidate_title}\n"
            f"Candidate Abstract / Excerpt:\n{candidate_text[:2500]}\n\n"
            "Score each selected paper on FOUR 1-5 dimensions:\n"
            "  - topic (1-5): subfield and domain alignment\n"
            "  - problem (1-5): exact research question / task / failure mode alignment\n"
            "  - method (1-5): methodology / experimental design / analytical paradigm alignment\n"
            "  - contribution (1-5): contribution-type match (empirical study vs empirical study, method vs method, theory vs theory)\n"
            "Also classify each paper's primary contribution_type from:\n"
            '  ["empirical_study", "benchmark_dataset", "algorithm_method", "theory", "system_infra", "survey_position"].\n\n'
            "Strict Selection Criteria:\n"
            "- Prioritize papers matching BOTH the exact research problem AND contribution structure.\n"
            "- STRICTLY REJECT cross-domain lexical false positives (e.g., unrelated vision/video/robotics/medical papers "
            "matching a generic word like 'attributes', 'steering', 'understanding', or 'judge').\n"
            '- Return ONLY a JSON object:\n'
            '  {"candidate_contribution_type": "<type>", "selected": [{"id": "<exact id>", "topic": 5, "problem": 5, '
            '"method": 4, "contribution": 5, "contribution_type": "<type>", "reason": "8-12 word reason"}]}\n'
            f"listing up to {want_n} distinct IDs ordered from most to least relevant.\n\n"
            f"Candidate Pool ({len(recall_pool)} {venue} {ref_year} accepted papers):\n"
            + "\n".join(lines)
        )
        rr_resp = evaluator.complete_json(
            "Output only a valid JSON object ranking the most relevant same-subfield peer papers on 4 dimensions.",
            rerank_prompt,
            temperature=0.0,
            max_tokens=3200,
            retries=2,
        )
        if isinstance(rr_resp.parsed, dict) and isinstance(rr_resp.parsed.get("selected"), list):
            selected_items = rr_resp.parsed["selected"]
            if rr_resp.parsed.get("candidate_contribution_type"):
                cand_contrib_type = _normalize_contribution_type(rr_resp.parsed.get("candidate_contribution_type"))
            _write_retrieval_cache(
                cache_key,
                {
                    "candidate_contribution_type": cand_contrib_type,
                    "selected": selected_items,
                    "expanded_terms": expanded_terms,
                    "target_areas": sorted(target_areas),
                },
            )

    if not selected_items:
        return None

    def _dim_val(item: dict, key: str, fallback: float) -> float:
        raw = item.get(key)
        if raw is None:
            return fallback
        try:
            return max(1.0, min(5.0, float(raw)))
        except (TypeError, ValueError):
            return fallback

    scored_rows: list[tuple[float, int, dict]] = []
    used_ids: set[str] = set()
    for pos, item in enumerate(selected_items):
        if not isinstance(item, dict):
            continue
        pid = str(item.get("id") or "").strip()
        if not pid or pid in used_ids or pid not in by_id:
            continue
        used_ids.add(pid)
        fallback = _dim_val(item, "score", 4.0)
        rel_4d = {
            "topic": round(_dim_val(item, "topic", fallback), 2),
            "problem": round(_dim_val(item, "problem", fallback), 2),
            "method": round(_dim_val(item, "method", fallback), 2),
            "contribution": round(_dim_val(item, "contribution", fallback), 2),
        }
        peer_ctype = (
            _normalize_contribution_type(item.get("contribution_type"))
            if item.get("contribution_type")
            else None
        )
        composite = compute_4d_relevance_score(
            rel_4d,
            cand_contrib_type=cand_contrib_type,
            peer_contrib_type=peer_ctype,
        )
        scored_rows.append(
            (
                composite,
                pos,
                {
                    **by_id[pid],
                    "rerank_score": int(round(composite)),
                    "relevance_4d": rel_4d,
                    "relevance_4d_score": composite,
                    **({"contribution_type": peer_ctype} if peer_ctype else {}),
                    **({"candidate_contribution_type": cand_contrib_type} if cand_contrib_type else {}),
                    "rerank_reason": str(item.get("reason") or "").strip(),
                },
            )
        )

    scored_rows.sort(key=lambda row: (-row[0], row[1]))
    ranked: list[dict] = []
    for pos, (composite, _, row) in enumerate(scored_rows):
        sim_val = round(max(0.50, min(0.96, 0.50 + 0.092 * composite - 0.004 * pos)), 4)
        ranked.append({**row, "similarity": sim_val})
    return ranked if ranked else None


def search_preset_peers(
    candidate_text: str,
    venue: str,
    *,
    target_year: int | None = None,
    ref_year: int | None = None,
    top_k: int = 25,
    candidate_title: str = "",
    balanced_tiers: bool = True,
    allowed_tiers: frozenset[str] | None = None,
    rerank_model: str | None = None,
) -> tuple[dict | None, list[dict]]:
    """Rank the accepted catalog by 4D semantic LLM reranking (when enabled) or hybrid lexical similarity."""
    preset = resolve_preset(venue, target_year=target_year, ref_year=ref_year)
    if preset is None or top_k <= 0:
        return preset, []
    papers = load_preset_papers(preset)
    if allowed_tiers is not None:
        # Filter before retrieval so a mostly-poster catalog cannot crowd out
        # top-tier oral/award/spotlight peers before top_k truncation.
        papers = [paper for paper in papers if str(paper.get("tier") or "").lower() in allowed_tiers]
    if not papers:
        return preset, []

    tiers = {str(paper.get("tier") or "").lower() for paper in papers}
    mixed_tiers = balanced_tiers and "poster" in tiers and bool(tiers & _FEATURED_TIERS)
    cap = max(3, int(round(0.30 * top_k))) if mixed_tiers else top_k
    min_feat = min(cap, max(1, int(round(0.20 * top_k)))) if (mixed_tiers and top_k >= 5) else 0
    candidate_tokens = title_tokens(candidate_title)

    ranked_pool: list[tuple[dict, float]] = []
    seen_ids: set[str] = set()
    if rerank_model:
        _assert_supervised_retrieval_model(rerank_model)
        try:
            semantic_ranked = _semantic_rerank_papers(
                papers,
                candidate_text,
                candidate_title,
                venue=preset["venue"],
                ref_year=int(preset["year"]),
                top_k=max(top_k, 25),
                rerank_model=rerank_model,
                allowed_tiers=allowed_tiers,
            )
        except Exception as exc:
            print(
                f"[p-accept] 4D semantic retrieval failed ({type(exc).__name__}: {exc}); falling back to lexical retrieval.",
                file=sys.stderr,
            )
            semantic_ranked = None
        if semantic_ranked:
            for paper in semantic_ranked:
                pid = str(paper.get("id") or paper.get("title") or "")
                if pid in seen_ids:
                    continue
                seen_ids.add(pid)
                ranked_pool.append((paper, float(paper.get("similarity", 0.0))))

    scores = _hybrid_lexical_scores(papers, candidate_text, candidate_title)
    for i in np.argsort(-scores, kind="stable"):
        paper = papers[i]
        pid = str(paper.get("id") or paper.get("title") or "")
        if pid in seen_ids:
            continue
        if candidate_tokens and title_jaccard(candidate_tokens, title_tokens(paper.get("title") or "")) >= 0.80:
            continue
        seen_ids.add(pid)
        ranked_pool.append((paper, float(scores[i])))

    selected_idx: set[int] = set()
    featured = 0
    if min_feat > 0:
        for idx, (paper, sim) in enumerate(ranked_pool):
            if sim <= 0.0:
                continue
            if str(paper.get("tier") or "").lower() in _FEATURED_TIERS:
                selected_idx.add(idx)
                featured += 1
                if featured >= min_feat:
                    break

    for idx, (paper, _sim) in enumerate(ranked_pool):
        if len(selected_idx) >= top_k:
            break
        if idx in selected_idx:
            continue
        if str(paper.get("tier") or "").lower() in _FEATURED_TIERS:
            if featured >= cap:
                continue
            featured += 1
        selected_idx.add(idx)

    matches = [
        {**ranked_pool[idx][0], "similarity": round(ranked_pool[idx][1], 4)}
        for idx in sorted(selected_idx)
    ]
    return preset, matches


def _read_url(url: str, timeout: int, *, max_bytes: int = _MAX_DOWNLOAD_BYTES) -> bytes:
    headers = _OPENREVIEW_HEADERS if urllib.parse.urlsplit(url).hostname in _OPENREVIEW_HOSTS else _HEADERS
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response_headers = getattr(response, "headers", None)
        raw_length = response_headers.get("Content-Length") if response_headers is not None else None
        try:
            content_length = int(raw_length) if raw_length is not None else None
        except (TypeError, ValueError):
            content_length = None
        if content_length is not None and content_length > max_bytes:
            raise ValueError(f"response exceeds max_bytes ({content_length} > {max_bytes})")
        chunks: list[bytes] = []
        total = 0
        while chunk := response.read(_READ_CHUNK_BYTES):
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"response exceeds max_bytes ({total} > {max_bytes})")
            chunks.append(chunk)
        return b"".join(chunks)


def _normalized_words(value: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", value).casefold()))


def _short_title_prefix(title: str) -> str:
    prefix, colon, _ = unicodedata.normalize("NFKC", title).partition(":")
    prefix = prefix.strip()
    if colon and len(prefix) <= 28 and len(prefix.split()) <= 3:
        return _normalized_words(prefix)
    return ""


def _entry_year(date: str) -> int | None:
    return int(date[:4]) if re.match(r"^\d{4}-\d{2}-\d{2}", date) else None


def _mentions_venue(text: str, venue: str) -> bool:
    names = [venue, _VENUE_NAMES.get(venue, "")]
    if venue == "NeurIPS":
        names.append("NIPS")
    names = [_normalized_words(name) for name in names if name]
    # A known venue whose acronym or full name ends in this one (ASP-DAC for DAC) is not a mention of it.
    text = f" {text} "
    for other in [*_VENUES.values(), *_VENUE_NAMES.values()]:
        longer = _normalized_words(other)
        if any(longer.endswith(f" {name}") for name in names):
            text = text.replace(f" {longer} ", " ")
    return any(f" {name} " in text for name in names)


def _arxiv_venue_confirmation(comment: str, journal_ref: str, venue: str) -> bool | None:
    """Return venue evidence, or None when the metadata identifies a stub."""
    # Check clauses independently so a workshop version can coexist with explicit
    # main-track acceptance of a later version. Keep commas within a clause.
    clauses = [
        _normalized_words(clause)
        for clause in re.split(r"[;.!\n]+|,\s*(?=accepted |to appear )", f"{comment};{journal_ref}", flags=re.I)
    ]
    stub = any(_STUB.search(clause) for clause in clauses)
    conflicting_venue = any(
        _mentions_venue(clause, other)
        for clause in clauses for other in _VENUES.values()
        if other != venue and not _mentions_venue(clause, venue)
    )
    confirmed = False
    for clause in clauses:
        if _STUB.search(clause):
            continue
        target = _mentions_venue(clause, venue)
        acceptance = _ACCEPTANCE.search(clause)
        if target and (not stub or acceptance):
            return True
        if acceptance and not conflicting_venue and (not venue or not _NAMED_ACCEPTANCE.search(clause)):
            confirmed = True
    return None if stub else confirmed


def resolve_arxiv_pdf_by_title(
    title: str, *, venue: str = "", ref_year: int | None = None, timeout: int = 12
) -> dict | None:
    """Resolve an accepted catalog title to a guarded latest-version arXiv PDF."""
    tokens = title_tokens(title)
    if not tokens:
        return None
    prefix = _short_title_prefix(title)
    venue = normalize_venue_name(venue)
    phrase = " ".join(re.findall(r"[^\W_]+", title))
    query = urllib.parse.urlencode({"search_query": f'ti:"{phrase}"', "max_results": 5})
    try:
        root = ET.fromstring(_read_url(f"https://export.arxiv.org/api/query?{query}", timeout))
    except _HTTP_ERRORS + (ET.ParseError,):
        return None

    candidates = []
    for entry in root.findall("atom:entry", _ATOM):
        candidate = entry.findtext("atom:title", "", _ATOM)
        score = title_jaccard(tokens, title_tokens(candidate))
        if score < 0.90 or (prefix and _short_title_prefix(candidate) != prefix):
            continue
        source = _arxiv_entry_source(entry, venue, ref_year)
        if source:
            updated = entry.findtext("atom:updated", "", _ATOM).strip()
            candidates.append(((source["venue_confirmed"], score, updated), source))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def _arxiv_entry_source(entry: ET.Element, venue: str, ref_year: int | None) -> dict | None:
    published = _entry_year(entry.findtext("atom:published", "", _ATOM).strip())
    updated = _entry_year(entry.findtext("atom:updated", "", _ATOM).strip())
    if ref_year is not None and not any(
        year is not None and ref_year - 2 <= year <= ref_year + 1 for year in (published, updated)
    ):
        return None
    comment = entry.findtext("arxiv:comment", "", _ATOM).strip()
    journal_ref = entry.findtext("arxiv:journal_ref", "", _ATOM).strip()
    confirmed = _arxiv_venue_confirmation(comment, journal_ref, venue)
    if confirmed is None:
        return None
    identifier = entry.findtext("atom:id", "", _ATOM).strip().partition("/abs/")[2]
    match = re.fullmatch(r"(\d{4}\.\d{4,5}|[a-zA-Z.-]+/\d{7})(v\d+)?", identifier)
    if not match:
        return None
    base_id, version = match.groups()
    return {
        "arxiv_id": base_id,
        "pdf_url": f"https://arxiv.org/pdf/{base_id}.pdf",
        "provenance": "arxiv_venue_verified" if confirmed else "arxiv_preprint",
        "venue_confirmed": confirmed,
        "arxiv_version": version,
        "comment": comment,
        "published_year": published,
    }


def _normalize_doi(doi: str) -> str:
    doi = doi.strip().casefold().removeprefix("doi:")
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi).strip()


def _openalex_pdf_by_doi(doi: str, timeout: int) -> str | None:
    url = f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(_normalize_doi(doi))}"
    try:
        work = json.loads(_read_url(url, timeout))
    except _HTTP_ERRORS:
        return None
    for location in [work.get("best_oa_location"), *(work.get("locations") or [])]:
        if location and location.get("pdf_url") and location.get("is_oa", True):
            return location["pdf_url"]
    return None


def paper_identity_keys(paper: dict) -> set[tuple[str, str]]:
    """Build cross-provider keys from paper metadata and known PDF URLs."""
    keys = set()
    tokens = title_tokens(paper.get("title") or "")
    if tokens:
        keys.add(("title", " ".join(sorted(tokens))))
    doi = _normalize_doi(paper.get("doi") or "")
    if doi:
        keys.add(("doi", doi))
    if paper.get("arxiv_id"):
        keys.add(("arxiv", re.sub(r"v\d+$", "", paper["arxiv_id"])))
    for field in ("pdf_url", "download_url", "url"):
        if not paper.get(field):
            continue
        url = urllib.parse.urlsplit(paper[field])
        host = (url.hostname or "").removeprefix("www.")
        if host in {"arxiv.org", "export.arxiv.org"} and url.path.startswith(("/abs/", "/pdf/")):
            arxiv_id = url.path.split("/", 2)[2].removesuffix(".pdf")
            keys.add(("arxiv", re.sub(r"v\d+$", "", arxiv_id)))
        if host:
            keys.add(("url", urllib.parse.urlunsplit(("", host, url.path, url.query, ""))))
    return keys


def _pdf_page_count(data: bytes) -> int:
    if not data.startswith(b"%PDF-"):
        return 0
    try:
        with pymupdf.open(stream=data, filetype="pdf") as document:
            return len(document) if not document.is_repaired else 0
    except (RuntimeError, ValueError):
        return 0


def is_valid_pdf(data: bytes, min_pages: int = 4) -> bool:
    """Check the PDF signature, integrity and page count."""
    return _pdf_page_count(data) >= min_pages


def peer_source_priority(source: str) -> int:
    """Prefer verified copies to preprints, then local PDFs of unknown provenance."""
    return _PEER_SOURCE_PRIORITY.get(source, 2)


def read_peer_provenance(directory: Path) -> dict[str, dict]:
    """Read source metadata keyed by PDF filename."""
    try:
        data = json.loads((directory / _PEER_SIDECAR).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {name: info for name, info in data.items() if isinstance(info, dict)} if isinstance(data, dict) else {}


def write_peer_provenance(directory: Path, provenance: dict[str, dict]) -> None:
    """Atomically replace the provenance sidecar."""
    _cache_pdf(
        directory / _PEER_SIDECAR,
        (json.dumps(provenance, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )


def _official_pdf_urls(direct: str, oid: str | None = None) -> list[str]:
    parsed = urllib.parse.urlsplit(direct)
    openreview = (parsed.hostname or "").removeprefix("www.") in _OPENREVIEW_HOSTS
    if openreview and not oid:
        oid = (urllib.parse.parse_qs(parsed.query).get("id") or [None])[0]
    urls = []
    if oid:
        query = urllib.parse.urlencode({"id": oid})
        urls.extend(f"https://{host}/pdf?{query}" for host in _OPENREVIEW_HOSTS)
    if direct and not (openreview and oid) and not _is_arxiv_url(direct):
        urls.append(direct)
    return urls


def _pdf_candidates(paper: dict, venue: str, year: int, timeout: int):
    for url in _official_pdf_urls(paper.get("pdf_url") or "", paper.get("openreview_id")):
        yield {"source_url": url, "provenance": "official_proceedings"}
    if paper.get("doi"):
        url = _openalex_pdf_by_doi(paper["doi"], timeout)
        if url and not _is_arxiv_url(url):
            yield {"source_url": url, "provenance": "official_proceedings"}

    resolved = resolve_arxiv_pdf_by_title(paper.get("title") or "", venue=venue, ref_year=year, timeout=min(timeout, 12))
    if resolved:
        yield {**resolved, "source_url": resolved["pdf_url"]}


def _is_arxiv_url(url: str) -> bool:
    host = urllib.parse.urlsplit(url).hostname or ""
    return host == "arxiv.org" or host.endswith(".arxiv.org")


def _cache_path(paper: dict, cache_dir: Path) -> Path:
    identifier = str(paper.get("id") or paper.get("arxiv_id") or paper.get("doi") or paper.get("title") or "")
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", identifier).strip("_")
    if not safe or safe != identifier or len(safe) > 160:
        digest = hashlib.sha256(identifier.encode()).hexdigest()[:12]
        safe = f"{safe[:150] or 'paper'}_{digest}"
    return cache_dir / f"{safe}.pdf"


def _cache_pdf(path: Path, data: bytes) -> None:
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temporary:
            temp_path = Path(temporary.name)
            temporary.write(data)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def download_preset_peers(
    preset_entry: dict,
    matches: list[dict],
    *,
    k: int = 10,
    cache_dir: Path | None = None,
    max_attempts: int = 40,
    timeout: int = 25,
    preserve_rank_order: bool | None = None,
) -> dict:
    """Collect up to k unique full-length peers, preferring confirmed sources (or preserving semantic rank order)."""
    if cache_dir is None:
        cache_dir = Path.home() / ".cache" / "p-accept" / "peers" / f"{preset_entry['slug']}_{preset_entry['year']}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    provenance = read_peer_provenance(cache_dir)
    venue, year = preset_entry["venue"], int(preset_entry["year"])
    min_pages = min_pages_for_venue(venue)
    confirmed = []
    preprints = []
    seen_confirmed = set()
    confirmed_paths = set()
    seen_preprints = set()
    preprint_paths = set()
    if preserve_rank_order is None:
        preserve_rank_order = any(paper.get("rerank_score") is not None for paper in matches)
    ranked = list(matches) if preserve_rank_order else sorted(matches, key=lambda paper: paper.get("similarity", 0), reverse=True)
    has_non_featured = any(str(p.get("tier") or "").lower() not in _FEATURED_TIERS for p in ranked)
    if has_non_featured and k >= 5:
        min_feat = max(1, min(2, int(round(0.20 * k))))
        feat_head = [
            p for p in ranked
            if str(p.get("tier") or "").lower() in _FEATURED_TIERS and float(p.get("similarity", 0.0)) > 0.0
        ][:min_feat]
        head_ids = {id(p) for p in feat_head}
        attempt_list = feat_head + [p for p in ranked if id(p) not in head_ids]
    else:
        attempt_list = ranked
    for paper in attempt_list[:max(0, max_attempts)]:
        if len(confirmed) >= k:
            break
        dest = _cache_path(paper, cache_dir)
        if dest in confirmed_paths or paper_identity_keys(paper) & seen_confirmed:
            continue
        metadata = {
            "paper_id": paper.get("id"), "title": paper.get("title"),
            "venue": venue, "year": year, "tier": paper.get("tier"),
            "similarity": paper.get("similarity", 0),
        }
        if paper.get("award_name"):
            metadata["award_name"] = paper.get("award_name")
        if paper.get("rerank_score") is not None:
            metadata["rerank_score"] = paper.get("rerank_score")
        if paper.get("rerank_reason"):
            metadata["rerank_reason"] = paper.get("rerank_reason")
        if paper.get("relevance_4d"):
            metadata["relevance_4d"] = paper.get("relevance_4d")
        if paper.get("relevance_4d_score") is not None:
            metadata["relevance_4d_score"] = paper.get("relevance_4d_score")
        if paper.get("contribution_type"):
            metadata["contribution_type"] = paper.get("contribution_type")
        if paper.get("candidate_contribution_type"):
            metadata["candidate_contribution_type"] = paper.get("candidate_contribution_type")
        if paper.get("tier") == PROVISIONAL_TOP:
            metadata.update(proxy_basis=paper["proxy_basis"], review_count=paper["review_count"])
        cached = provenance.get(dest.name, {})
        data = None
        pages = 0
        identity = ("paper_id", "title", "venue", "year")
        if (
            str(cached.get("provenance")) in _PEER_SOURCE_PRIORITY and isinstance(cached.get("source_url"), str)
            and cached["source_url"]
            and all(cached.get(key) == metadata[key] for key in identity)
        ):
            try:
                pages = _pdf_page_count(dest.read_bytes())
            except OSError:
                pass
        if pages >= min_pages:
            source = cached
        else:
            tried = set()
            for source in _pdf_candidates(paper, venue, year, timeout):
                url = source["source_url"]
                if url in tried or paper_identity_keys({"download_url": url}) & seen_confirmed:
                    continue
                tried.add(url)
                if source.get("provenance") == "arxiv_preprint" and len(preprints) >= k:
                    continue
                try:
                    data = _read_url(url, timeout)
                except _HTTP_ERRORS:
                    continue
                pages = _pdf_page_count(data)
                if pages >= min_pages:
                    break
            else:
                continue

        metadata.update(
            provenance=source["provenance"], source_url=source["source_url"],
            arxiv_version=source.get("arxiv_version"), pages=pages,
        )
        record = {**paper, **metadata, "download_url": metadata["source_url"]}
        if source.get("arxiv_id"):
            record["arxiv_id"] = source["arxiv_id"]
        keys = paper_identity_keys(record)
        if keys & seen_confirmed:
            continue
        if metadata["provenance"] == "arxiv_preprint":
            if len(preprints) < k and dest not in preprint_paths and not keys & seen_preprints:
                preprints.append((dest, data, metadata, record))
                seen_preprints.update(keys)
                preprint_paths.add(dest)
        else:
            confirmed.append((dest, data, metadata, record))
            seen_confirmed.update(keys)
            confirmed_paths.add(dest)

    backfill = [
        peer for peer in preprints
        if peer[0] not in confirmed_paths and not paper_identity_keys(peer[3]) & seen_confirmed
    ]
    paths, records = [], []
    for dest, data, metadata, record in (confirmed + backfill)[:k]:
        if data is not None:
            _cache_pdf(dest, data)
        provenance[dest.name] = metadata
        paths.append(dest)
        records.append(record)
    write_peer_provenance(cache_dir, provenance)
    return {"preset": preset_entry, "pdf_paths": paths, "fetched_records": records, "suggestions": matches[:15]}
