"""`evaluate` without --refs-dir reuses ./refs_<VENUE>_<YEAR> across candidates.

A second candidate on another topic must still get its own topic-matched peers, and a
re-run for the same candidate must reuse the cached PDFs without network access.
"""

from __future__ import annotations

import gzip
import io
import json
import urllib.error
import urllib.request
from pathlib import Path

import pymupdf
import pytest

from p_accept import cli

WORDS = ["adaptive", "sparse", "robust", "scalable", "hierarchical", "efficient",
         "bayesian", "contrastive", "implicit", "latent", "modular", "stable"]
TOPICS = {
    "diff": ("Diffusion image generation with {} sampling", "diffusion models score-based image generation sampling steps"),
    "rl": ("Offline reinforcement learning with {} critics", "offline reinforcement learning policy optimization Q-learning"),
}
CANDIDATES = {
    "diff": "# Consistency Distillation for Few-Step Diffusion Sampling\n\nAbstract. Diffusion models and "
            "score-based generative models produce high-quality images but need many sampling steps. We "
            "distill diffusion sampling to two steps for text-to-image generation.\n",
    "rl": "# Conservative Offline Reinforcement Learning with Ensemble Critics\n\nAbstract. Offline "
          "reinforcement learning learns policies from fixed datasets. We propose a conservative "
          "Q-learning method with ensemble critics for offline policy optimization.\n",
}


class _Stop(Exception):
    pass


def _pdf(text: str) -> bytes:
    with pymupdf.open() as doc:
        for page_idx in range(8):
            # Include page-unique text so the >=3-page repeated-header filter keeps body lines.
            page_text = "\n".join(f"Section {page_idx + 1}.{row}: {text}" for row in range(1, 5))
            doc.new_page().insert_textbox(pymupdf.Rect(72, 72, 540, 760), page_text, fontsize=10)
        return doc.tobytes()


def test_default_refs_dir_fetches_peers_for_each_candidate(tmp_path, monkeypatch):
    catalog_dir = tmp_path / "catalog"
    catalog_dir.mkdir()
    papers, pdf_by_url = [], {}
    for prefix, (title_fmt, area) in TOPICS.items():
        for i, word in enumerate(WORDS):
            title = title_fmt.format(word)
            url = f"https://example.org/{prefix}{i}.pdf"
            papers.append({"id": f"{prefix}{i}", "title": title, "area": area, "tier": "poster", "pdf_url": url})
            pdf_by_url[url] = _pdf(f"{title}. {area}.")
    with gzip.open(catalog_dir / "neurips_2025.json.gz", "wt", encoding="utf-8") as stream:
        json.dump(papers, stream)
    (catalog_dir / "manifest.json").write_text(json.dumps({"presets": [{
        "venue": "NeurIPS", "slug": "neurips", "year": 2025, "domain": "Machine Learning",
        "count": len(papers), "direct_pdf_count": len(papers), "filename": "neurips_2025.json.gz",
    }]}), encoding="utf-8")
    monkeypatch.setenv("P_ACCEPT_PRESETS_DIR", str(catalog_dir))

    requests: list[str] = []

    def urlopen(req, timeout=None):
        url = getattr(req, "full_url", req)
        requests.append(url)
        if url in pdf_by_url:
            return io.BytesIO(pdf_by_url[url])
        raise urllib.error.URLError("offline test")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    selected: list[set[str]] = []
    real_load_stage1_pool = cli._load_stage1_pool

    def capture_stage1_pool(*args, **kwargs):
        pool = real_load_stage1_pool(*args, **kwargs)
        selected.append({Path(r.source_path).stem for r in pool.valid_refs})
        raise _Stop

    monkeypatch.setattr(cli, "_load_stage1_pool", capture_stage1_pool)
    monkeypatch.chdir(tmp_path)

    def evaluate(topic: str) -> list[str]:
        cand = tmp_path / f"{topic}.md"
        cand.write_text(CANDIDATES[topic], encoding="utf-8")
        requests.clear()
        with pytest.raises(_Stop):
            cli.main(["evaluate", "--candidate", str(cand), "--venue", "NeurIPS", "--year", "2026", "--no-pdf"])
        return list(requests)

    assert len(evaluate("diff")) == 10
    first_diff = selected[-1]
    assert len(first_diff) == 10 and all(p.startswith("diff") for p in first_diff)

    assert evaluate("diff") == []
    assert selected[-1] == first_diff

    assert len(evaluate("rl")) == 10
    assert len(selected[-1]) == 10 and all(p.startswith("rl") for p in selected[-1])
