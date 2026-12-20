"""Unit tests for peijia-v4.1 ported features: iclr_2024/neurips_2023 presets & 4D semantic peer retrieval."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from p_accept import calibration, cli, pdf_report, presets, protocol, ranking, report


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


def test_multi_year_preset_resolution_and_recency_drift() -> None:
    iclr_3 = presets.resolve_multi_year_presets("ICLR", target_year=2027, n_years=3)
    assert [int(p["year"]) for p in iclr_3] == [2026, 2025, 2024]
    nips_3 = presets.resolve_multi_year_presets("NeurIPS", target_year=2026, n_years=3)
    assert [int(p["year"]) for p in nips_3] == [2025, 2024, 2023]
    acl_2 = presets.resolve_multi_year_presets("ACL", target_year=2027, ref_year=2026, n_years=2)
    assert [p["key"] for p in acl_2] == ["acl_2026", "acl_2025"]
    assert acl_2[0]["count"] == 2296
    assert acl_2[0]["tiers"] == {"award": 12, "main": 2284}
    acl_3 = presets.resolve_multi_year_presets("ACL", target_year=2027, ref_year=2026, n_years=3)
    assert [int(p["year"]) for p in acl_3] == [2026, 2025, 2024]
    assert calibration.recency_drift_offset(0) == 0.0
    assert calibration.recency_drift_offset(1) == -0.45
    assert calibration.recency_drift_offset(2) < -0.45
    assert calibration.recency_drift_offset(3) < calibration.recency_drift_offset(2)


def test_multi_year_pooling_and_markdown_pdf_rendering() -> None:
    entries = [
        {
            "ref_year": 2026,
            "k_refs": 10,
            "mean_relevance": 0.90,
            "p_accept": 0.62,
            "ci_low": 0.48,
            "ci_high": 0.74,
            "p_single_shot": 0.50,
            "single_shot_ci_low": 0.40,
            "single_shot_ci_high": 0.60,
            "recency_logit_offset": -0.45,
            "overall_mean_rank": 3.0,
            "overall_percentile": 0.80,
            "pw_win_rate": 0.67,
        },
        {
            "ref_year": 2025,
            "k_refs": 10,
            "mean_relevance": 0.85,
            "p_accept": 0.54,
            "ci_low": 0.40,
            "ci_high": 0.68,
            "p_single_shot": 0.44,
            "single_shot_ci_low": 0.34,
            "single_shot_ci_high": 0.54,
            "recency_logit_offset": -0.72,
            "overall_mean_rank": 4.2,
            "overall_percentile": 0.68,
            "pw_win_rate": 0.50,
        },
    ]
    pooled = calibration.pool_multi_year_predictions(
        entries,
        target_year=2027,
        venue_accept_rate=0.28,
        venue_noise_ratio=3.15,
        venue_n_reviewers=3.7,
    )
    assert pooled["status"] == "pooled"
    assert pooled["n_years"] == 2
    assert pooled["years"][0]["ref_year"] == 2026
    assert pooled["years"][0]["weight"] > pooled["years"][1]["weight"]
    assert pooled["year_sensitivity_std"] > 0.0
    assert "beta=0.68" in pooled["heuristic_prior_note"]

    rank_res = ranking.ComparativeRankResult(
        candidate_key="cand",
        model="stub",
        k_refs=10,
        n_permutations=1,
        dim_percentiles={"overall": 0.8, "novelty": 0.85, "methodology": 0.75, "experiments": 0.8, "clarity": 0.8, "veto_resistance": 0.75},
        dim_mean_ranks={"overall": 3.0, "novelty": 2.5, "methodology": 3.5, "experiments": 3.0, "clarity": 3.0, "veto_resistance": 3.5},
        pl_margin=0.5,
        has_rel_scores=False,
    )
    cal_pred = {
        "venue_accept_rate": 0.28,
        "p_accept": 0.62,
        "ci_low": 0.48,
        "ci_high": 0.74,
        "p_single_shot": 0.50,
        "single_shot_ci_low": 0.40,
        "single_shot_ci_high": 0.60,
        "calibrator_type": "v4_1",
    }
    md = report.format_report_markdown(
        candidate_name="Chain of Belief Verification",
        venue="ICLR 2027",
        rank_res=rank_res,
        cal_pred=cal_pred,
        cand_dossier={},
        multi_year_comparison=pooled,
    )
    assert "## Multi-Year Stratified Comparison (2 Prior Years)" in md
    assert "Heuristic Prior Note" in md
    assert "`67%`" in md
    assert "2026 (K=10)" in md and "2025 (K=10)" in md

    payload = {
        "candidate_title": "Chain of Belief Verification",
        "venue": "ICLR",
        "year": 2027,
        "calibration": cal_pred,
        "ranking": rank_res.to_dict(),
        "dossier": {},
        "multi_year_comparison": pooled,
    }
    html_en = pdf_report.build_report_html(payload, lang="en")
    html_zh = pdf_report.build_report_html(payload, lang="zh")
    assert "Multi-Year Pool" in html_en and "heuristic priors" in html_en
    assert "跨年分层对照" in html_zh and "经验先验" in html_zh


def test_cli_multi_year_args_defaults() -> None:
    parser = cli.build_parser()
    parsed = parser.parse_args(["evaluate", "--candidate", "draft.pdf", "--venue", "ICLR"])
    assert parsed.ref_years == 1
    assert parsed.multi_year_k is None
    parsed2 = parser.parse_args(["evaluate", "--candidate", "draft.pdf", "--venue", "ICLR", "--ref-years", "3", "--multi-year-k", "8"])
    assert parsed2.ref_years == 3
    assert parsed2.multi_year_k == 8
