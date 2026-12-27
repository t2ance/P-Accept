#!/usr/bin/env python3
"""Build deterministic data/presets/neurips_2026.json.gz from the official NeurIPS 2026 virtual JSON."""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import parse_qs, urlparse

SOURCE_URL = "https://neurips.cc/static/virtual/data/neurips-2026-orals-posters.json"
REPO_ROOT = Path(__file__).resolve().parents[1]
PRESETS_DIR = REPO_ROOT / "data" / "presets"
OUT_PATH = PRESETS_DIR / "neurips_2026.json.gz"
MANIFEST_PATH = PRESETS_DIR / "manifest.json"


def normalize_tier(decision: str) -> str:
    d = decision.strip().lower()
    if "oral" in d:
        return "oral"
    if "spotlight" in d:
        return "spotlight"
    return "poster"


def extract_openreview_id(url: str) -> str | None:
    if not url or "openreview.net" not in url:
        return None
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    ids = qs.get("id") or []
    return ids[0].strip() if ids and ids[0].strip() else None


def normalize_area(topic: object) -> str:
    if not isinstance(topic, str):
        return ""
    return topic.strip().lower().replace("->", "_").replace("&", "and").replace(",", "").replace(" ", "_")


def normalize_keywords(kw: object) -> str:
    if isinstance(kw, list):
        return ", ".join(str(x).strip() for x in kw if str(x).strip())
    if isinstance(kw, str):
        return kw.strip()
    return ""


def build(raw_json_path: Path) -> None:
    raw = json.loads(raw_json_path.read_text(encoding="utf-8"))["results"]
    by_oid: dict[str, dict] = {}
    excluded_no_decision = 0
    excluded_no_openreview = 0
    dedup_skipped = 0
    tier_rank = {"poster": 0, "spotlight": 1, "oral": 2}

    for r in raw:
        dec = r.get("decision")
        if dec is None or not str(dec).strip():
            excluded_no_decision += 1
            continue
        oid = extract_openreview_id(str(r.get("paper_url") or ""))
        if not oid:
            excluded_no_openreview += 1
            continue
        tier = normalize_tier(str(dec))
        title = " ".join(str(r.get("name") or "").split())
        if not title:
            excluded_no_openreview += 1
            continue
        area = normalize_area(r.get("topic"))
        keywords = normalize_keywords(r.get("keywords"))
        rec = {
            "id": f"NEURIPS2026_{oid}",
            "title": title,
            "tier": tier,
            "area": area,
            "keywords": keywords,
            "pdf_url": f"https://openreview.net/pdf?id={oid}",
            "openreview_id": oid,
        }
        if oid in by_oid:
            dedup_skipped += 1
            prev = by_oid[oid]
            if tier_rank[tier] > tier_rank[prev["tier"]]:
                by_oid[oid] = rec
            elif not prev["area"] and rec["area"]:
                prev["area"] = rec["area"]
            elif not prev["keywords"] and rec["keywords"]:
                prev["keywords"] = rec["keywords"]
        else:
            by_oid[oid] = rec

    papers = [by_oid[k] for k in sorted(by_oid)]
    payload = json.dumps(papers, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    gz_bytes = gzip.compress(payload, compresslevel=9, mtime=0)
    OUT_PATH.write_bytes(gz_bytes)
    sha256 = hashlib.sha256(gz_bytes).hexdigest()
    tiers = dict(sorted(Counter(p["tier"] for p in papers).items()))

    man = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    new_entry = {
        "key": "neurips_2026",
        "venue": "NeurIPS",
        "slug": "neurips",
        "year": 2026,
        "domain": "Machine Learning",
        "count": len(papers),
        "direct_pdf_count": sum(1 for p in papers if p.get("pdf_url")),
        "tiers": tiers,
        "source": SOURCE_URL,
        "filename": "neurips_2026.json.gz",
        "size_bytes": len(gz_bytes),
        "sha256": sha256,
    }
    presets = [e for e in man["presets"] if e.get("key") != "neurips_2026"]
    presets.append(new_entry)
    presets.sort(key=lambda e: str(e["key"]))
    man["presets"] = presets
    man["total_conferences"] = len(presets)
    man["total_papers"] = sum(int(e["count"]) for e in presets)
    MANIFEST_PATH.write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps({
        "raw_total": len(raw),
        "excluded_no_decision": excluded_no_decision,
        "excluded_no_openreview": excluded_no_openreview,
        "dedup_skipped": dedup_skipped,
        "written_count": len(papers),
        "direct_pdf_count": new_entry["direct_pdf_count"],
        "tiers": tiers,
        "size_bytes": len(gz_bytes),
        "sha256": sha256,
        "manifest_total_conferences": man["total_conferences"],
        "manifest_total_papers": man["total_papers"],
    }, indent=2))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
