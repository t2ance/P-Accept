"""Unit tests for peijia-v4.1 ported features: iclr_2024/neurips_2023 presets & 4D semantic peer retrieval."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from p_accept import cli, presets, protocol, ranking, report


class _StubResp:
    def __init__(self, parsed: dict[str, Any]) -> None:
        self.parsed = parsed
        self.raw_text = json.dumps(parsed)
        self.latency_s = 0.01
        self.model = "stub:retrieval"
        self.provider = "stub"
        self.offline_verified = True


class _StubEvaluator:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def complete_json(self, _sys: str, _usr: str, **_kwargs: Any) -> _StubResp:
        return _StubResp(self.payload)


def test_ported_presets_iclr_2024_and_neurips_2023_present() -> None:
    catalog = {p["key"]: p for p in presets.list_presets()}
    assert "iclr_2024" in catalog
    assert "neurips_2023" in catalog
    assert catalog["iclr_2024"]["count"] == 2260
    assert catalog["neurips_2023"]["count"] == 3218
    # Upstream v4.1 MICCAI presets remain intact
    assert "miccai_2024" in catalog
    assert "miccai_2026" in catalog
    iclr24 = presets.resolve_preset("ICLR", ref_year=2024)
    nips23 = presets.resolve_preset("NeurIPS", ref_year=2023)
    assert iclr24 is not None and iclr24["year"] == 2024
    assert nips23 is not None and nips23["year"] == 2023


def test_4d_relevance_scoring_and_cross_type_penalty() -> None:
    same = presets.compute_4d_relevance_score(
        {"topic": 5, "problem": 5, "method": 4, "contribution": 5},
        cand_contrib_type="empirical_study",
        peer_contrib_type="empirical_study",
    )
    compat = presets.compute_4d_relevance_score(
        {"topic": 5, "problem": 5, "method": 4, "contribution": 5},
        cand_contrib_type="empirical_study",
        peer_contrib_type="benchmark_dataset",
    )
    mismatch = presets.compute_4d_relevance_score(
        {"topic": 5, "problem": 5, "method": 4, "contribution": 5},
        cand_contrib_type="empirical_study",
        peer_contrib_type="theory",
    )
    assert same == 4.8
    assert round(same - compat, 4) == 0.12
    assert round(same - mismatch, 4) == 0.40


def test_4d_semantic_rerank_search_and_markdown_table(tmp_path: Path, monkeypatch: Any) -> None:
    papers = [
        {"id": "p_theory", "title": "Theoretical Bounds on Reasoning", "area": "theory", "tier": "poster", "keywords": ["theory"]},
        {"id": "p_match", "title": "Sequential Belief Calibration for Verifiers", "area": "llm", "tier": "oral", "keywords": ["verifier", "calibration"]},
        {"id": "p_compat", "title": "Benchmarking Multi-Step Verification Suites", "area": "llm", "tier": "poster", "keywords": ["benchmark", "verifier"]},
    ]
    gz = tmp_path / "iclr_2025.json.gz"
    with gzip.open(gz, "wt", encoding="utf-8") as fh:
        json.dump(papers, fh)
    manifest = {
        "presets": [{
            "key": "iclr_2025",
            "venue": "ICLR",
            "slug": "iclr",
            "year": 2025,
            "count": len(papers),
            "filename": gz.name,
        }]
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setenv("P_ACCEPT_PRESETS_DIR", str(tmp_path))
    monkeypatch.setattr(presets, "_retrieval_cache_path", lambda: tmp_path / "retrieval_cache.json")

    stub_payload = {
        "candidate_contribution_type": "empirical_study",
        "selected": [
            {"id": "p_theory", "topic": 5, "problem": 5, "method": 4, "contribution": 4, "contribution_type": "theory", "reason": "Theory paper"},
            {"id": "p_match", "topic": 5, "problem": 5, "method": 4, "contribution": 5, "contribution_type": "empirical_study", "reason": "Direct empirical match"},
            {"id": "p_compat", "topic": 5, "problem": 5, "method": 4, "contribution": 4, "contribution_type": "benchmark_dataset", "reason": "Related benchmark"},
        ],
    }
    monkeypatch.setattr("p_accept.evaluators.create_evaluator", lambda _m, **_kw: _StubEvaluator(stub_payload))

    preset, matches = presets.search_preset_peers(
        "Empirical evaluation of sequential verifier belief calibration.",
        "ICLR",
        ref_year=2025,
        top_k=3,
        candidate_title="Chain of Belief Verification",
        rerank_model="stub:fast",
    )
    assert preset is not None
    assert [m["id"] for m in matches][:2] == ["p_match", "p_compat"]
    assert matches[0]["contribution_type"] == "empirical_study"
    assert matches[0]["relevance_4d_score"] == 4.8
    assert matches[2]["id"] == "p_theory"
    assert matches[2]["relevance_4d_score"] == 4.2  # 4.6 - 0.40 cross-type penalty

    # Protocol audit carries 4D metadata through into Markdown report
    ref_audit = protocol.ReferencePeerAudit(
        paper_id="p_match",
        title="Sequential Belief Calibration for Verifiers",
        pages=10,
        topic_similarity=0.51,
        sha256_short="abc123",
        provenance="official_proceedings",
        tier="oral",
        contribution_type="empirical_study",
        relevance_4d={"topic": 5.0, "problem": 5.0, "method": 4.0, "contribution": 5.0},
        relevance_4d_score=4.8,
        rerank_reason="Direct empirical match",
    )
    rank_res = ranking.ComparativeRankResult(
        candidate_key="cand",
        model="stub",
        k_refs=10,
        n_permutations=1,
        dim_percentiles={"overall": 0.8, "novelty": 0.85, "methodology": 0.75, "experiments": 0.8, "clarity": 0.8, "veto_resistance": 0.75},
        dim_mean_ranks={"overall": 3.0, "novelty": 2.5, "methodology": 3.5, "experiments": 3.0, "clarity": 3.0, "veto_resistance": 3.5},
        pl_margin=0.5,
        has_rel_scores=False,
        ref_mean_ranks_overall={"p_match": 4.0},
        ref_ordered_keys=["p_match"],
    )
    md = report.format_report_markdown(
        candidate_name="Chain of Belief Verification",
        venue="ICLR 2027",
        rank_res=rank_res,
        cal_pred={
            "venue_accept_rate": 0.28,
            "p_accept": 0.61,
            "ci_low": 0.45,
            "ci_high": 0.75,
            "p_single_shot": 0.55,
            "single_shot_ci_low": 0.40,
            "single_shot_ci_high": 0.70,
            "calibrator_type": "v4_1",
        },
        cand_dossier={},
        protocol_audit={"references": [ref_audit.to_dict()]},
    )
    assert "| # | Prior-Year Accepted Peer | Tier | Type | 4D Rel (T/P/M/C) | Blind Rank | Pages | Source |" in md
    assert "empirical study" in md
    assert "`4.80` (5/5/4/5)" in md


def test_resolve_retrieval_model_modes() -> None:
    assert cli._resolve_retrieval_model(SimpleNamespace(retrieval_model="none", model="codex:gpt-6.3-astra")) is None
    assert cli._resolve_retrieval_model(SimpleNamespace(retrieval_model="off", model="codex:gpt-6.3-astra")) is None
    assert cli._resolve_retrieval_model(SimpleNamespace(retrieval_model="openai:gpt-5-mini", model="codex:gpt-6.3-astra")) == "openai:gpt-5-mini"
    assert cli._resolve_retrieval_model(SimpleNamespace(retrieval_model="auto", model="codex:gpt-6.3-astra")) == "codex:gpt-6.2-sol"
    assert cli._resolve_retrieval_model(SimpleNamespace(retrieval_model="auto", model="mock:deterministic")) is None
    assert cli._resolve_retrieval_model(SimpleNamespace(retrieval_model="auto", model="host:auto")) is None
