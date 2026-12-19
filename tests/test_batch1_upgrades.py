"""Unit tests for Batch 1 upgrades: 4D retrieval, full 6D pairwise, consistency audit, and multi-year pooling."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from p_accept.calibration import oracle_merit_probability, pool_multi_year_predictions, recency_drift_offset
from p_accept.cli import _parse_pairwise_anchors, _select_pairwise_anchors
from p_accept.pdf_report import build_report_html
from p_accept.presets import (
    compute_4d_relevance_score,
    resolve_multi_year_presets,
)
from p_accept.ranking import (
    ComparativeRankResult,
    compute_consistency_audit,
    run_direct_pairwise_verification,
)
from p_accept.report import format_report_markdown


@dataclass
class _StubResp:
    parsed: dict[str, Any]
    latency_s: float = 0.05
    prompt_tokens: int = 100
    completion_tokens: int = 80


class _StubEvaluator:
    provider = "stub"
    model = "stub-model"

    def __init__(self, handler):
        self._handler = handler
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system_prompt: str, user_prompt: str, **_kwargs):
        self.calls.append((system_prompt, user_prompt))
        return _StubResp(parsed=self._handler(system_prompt, user_prompt, len(self.calls)))


def test_4d_relevance_scoring_and_cross_type_penalty():
    same_type = compute_4d_relevance_score(
        {"topic": 5, "problem": 5, "method": 4, "contribution": 5},
        cand_contrib_type="empirical_study",
        peer_contrib_type="empirical_study",
    )
    compat_type = compute_4d_relevance_score(
        {"topic": 5, "problem": 5, "method": 4, "contribution": 5},
        cand_contrib_type="empirical_study",
        peer_contrib_type="benchmark_dataset",
    )
    cross_type = compute_4d_relevance_score(
        {"topic": 5, "problem": 5, "method": 4, "contribution": 5},
        cand_contrib_type="empirical_study",
        peer_contrib_type="theory",
    )
    assert same_type == pytest.approx(4.8, abs=1e-4)
    assert compat_type == pytest.approx(4.68, abs=1e-4)
    assert cross_type == pytest.approx(4.4, abs=1e-4)
    assert same_type > compat_type > cross_type


def test_multi_year_iclr_presets_include_2024_2025_2026():
    presets_3y = resolve_multi_year_presets("ICLR", target_year=2027, n_years=3)
    assert [int(p["year"]) for p in presets_3y] == [2026, 2025, 2024]
    presets_2y = resolve_multi_year_presets("ICLR", target_year=2027, n_years=2)
    assert [int(p["year"]) for p in presets_2y] == [2026, 2025]


def test_parse_and_select_all_pairwise_anchors():
    assert _parse_pairwise_anchors("all") is None
    assert _parse_pairwise_anchors("3") == 3
    ref_map = {f"R{i}": f"text {i}" for i in range(1, 11)}
    ordered = [f"R{i}" for i in range(1, 11)]
    all_selected = _select_pairwise_anchors(ordered, ref_map, n_anchors=None)
    assert len(all_selected) == 10
    assert [k for k, _ in all_selected] == ordered
    three_selected = _select_pairwise_anchors(ordered, ref_map, n_anchors=3)
    assert len(three_selected) == 3


def test_full_pairwise_6d_margins_and_consistency_audit():
    # Candidate is Paper_A on odd calls, Paper_B on even calls
    # Peer R1: Cand loses (-2 both orders); Peer R2: Cand wins (+2, +1); Peer R3: Order-flip TIE (+1, -1)
    def _handler(sys_p: str, user_p: str, idx: int) -> dict[str, Any]:
        if "auditing disagreements" in sys_p:
            return {
                "adjudications": [
                    {
                        "ref_key": "R1",
                        "recommended_signal": "pairwise",
                        "explanation": "Full-paper inspection revealed stronger novelty in R1 than dossier summary.",
                    },
                    {
                        "ref_key": "R3",
                        "recommended_signal": "borderline_tie",
                        "explanation": "Close empirical matchup sensitive to presentation order.",
                    },
                ]
            }
        # Identify which peer is in prompt
        if "TEXT_R1" in user_p:
            cand_is_a = user_p.index("TEXT_CAND") < user_p.index("TEXT_R1")
            w = "B" if cand_is_a else "A"
            sgn = -1 if cand_is_a else 1
            return {
                "winner": w,
                "margin_A_minus_B": 2 * sgn,
                "dim_margins": {
                    "novelty": 2 * sgn,
                    "methodology": 1 * sgn,
                    "experiments": -1 * sgn,
                    "significance": 2 * sgn,
                    "clarity": 0,
                    "overall": 2 * sgn,
                },
                "tradeoff_explanation": "R1 leads on novelty and significance despite cand's stronger experiments.",
                "verdict_reason": "R1 wins on breakthrough novelty.",
            }
        if "TEXT_R2" in user_p:
            cand_is_a = user_p.index("TEXT_CAND") < user_p.index("TEXT_R2")
            w = "A" if cand_is_a else "B"
            mag = 2 if cand_is_a else 1
            sgn = 1 if cand_is_a else -1
            return {
                "winner": w,
                "margin_A_minus_B": mag * sgn,
                "dim_margins": {
                    "novelty": 1 * sgn,
                    "methodology": 2 * sgn,
                    "experiments": 2 * sgn,
                    "significance": 1 * sgn,
                    "clarity": 1 * sgn,
                    "overall": mag * sgn,
                },
                "tradeoff_explanation": "Candidate leads across every dimension.",
                "verdict_reason": "Candidate clearly stronger than R2.",
            }
        # TEXT_R3: order-flip (always favors A)
        return {
            "winner": "A",
            "margin_A_minus_B": 1,
            "dim_margins": {
                "novelty": 0,
                "methodology": 1,
                "experiments": 1,
                "significance": 0,
                "clarity": 0,
                "overall": 1,
            },
            "tradeoff_explanation": "Near tie sensitive to order.",
            "verdict_reason": "Paper A slightly preferred.",
        }

    ev = _StubEvaluator(_handler)
    anchors = [("R1", "TEXT_R1"), ("R2", "TEXT_R2"), ("R3", "TEXT_R3")]
    pw = run_direct_pairwise_verification(
        "CAND",
        "TEXT_CAND",
        anchors,
        ev,
        bidirectional=True,
        workers=1,
        era_normalized=True,
    )
    assert pw.era_normalized is True
    assert any("ERA-NORMALIZED ADJUDICATION" in sp for sp, _ in ev.calls)
    assert pw.n_anchors == 3
    assert pw.pw_win_rate == pytest.approx(0.5, abs=1e-4)  # 0 + 1 + 0.5 / 3
    assert pw.swap_consistency_rate == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert pw.dim_margin_means["experiments"] > 0
    assert pw.mean_swap_margin_diff == pytest.approx(1.0, abs=1e-4)  # (0 + 1 + 2)/3

    # Build a Listwise ranking where Cand is #1.0 (beats R1 #2.0, R3 #3.0, R2 #4.0)
    # -> R1 is a listwise_pairwise_mismatch (Listwise says Cand > R1, Pairwise says LOSS)
    # -> R2 agrees (Listwise Cand > R2, Pairwise WIN)
    # -> R3 is an order_flip_tie
    rk = ComparativeRankResult(
        candidate_key="CAND",
        model="stub:stub-model",
        k_refs=3,
        n_permutations=3,
        dim_percentiles={"overall": 1.0, "novelty": 0.8, "methodology": 0.9, "experiments": 1.0, "clarity": 0.9, "veto_resistance": 0.8},
        dim_mean_ranks={"overall": 1.0, "novelty": 1.6, "methodology": 1.3, "experiments": 1.0, "clarity": 1.3, "veto_resistance": 1.6},
        pl_theta_candidate=1.2,
        pl_margin=1.2,
        rel_score_candidate=8.5,
        rel_score_ref_mean=7.0,
        rel_score_ref_std=0.5,
        rel_score_z=1.5,
        perm_std_overall=0.0,
        ref_ordered_keys=["R1", "R3", "R2"],
        ref_mean_ranks_overall={"R1": 2.0, "R3": 3.0, "R2": 4.0},
    )
    audit = compute_consistency_audit(rk, pw, evaluator=ev, ref_titles={"R1": "Paper One", "R2": "Paper Two", "R3": "Paper Three"})
    assert audit["status"] == "audited"
    assert audit["n_decisive"] == 2
    assert audit["n_agree"] == 1
    assert audit["n_disagree"] == 1
    assert audit["ranking_agreement"] == pytest.approx(0.5)
    assert audit["spearman_rank_vs_margin"] == pytest.approx(1.0)
    ctypes = {c["ref_key"]: c["conflict_type"] for c in audit["conflicts"]}
    assert ctypes["R1"] == "listwise_pairwise_mismatch"
    assert ctypes["R3"] == "order_flip_tie"
    assert any(c["adjudication_explanation"] for c in audit["conflicts"])


def test_multi_year_pooling_and_report_rendering():
    assert recency_drift_offset(0) == 0.0
    assert recency_drift_offset(1) == pytest.approx(-0.45, abs=1e-4)
    assert recency_drift_offset(2) < recency_drift_offset(1)
    assert recency_drift_offset(3) < recency_drift_offset(2)

    p_o_26 = oracle_merit_probability(0.57, 0.28, venue_noise_ratio=2.4, venue_n_reviewers=3.5)
    p_o_25 = oracle_merit_probability(0.51, 0.28, venue_noise_ratio=2.4, venue_n_reviewers=3.5)
    pooled = pool_multi_year_predictions(
        [
            {
                "ref_year": 2026,
                "k_refs": 10,
                "mean_relevance": 0.90,
                "p_accept": p_o_26,
                "ci_low": 0.65,
                "ci_high": 0.92,
                "p_single_shot": 0.57,
                "single_shot_ci_low": 0.45,
                "single_shot_ci_high": 0.68,
                "recency_logit_offset": -0.45,
                "overall_mean_rank": 1.5,
                "pw_win_rate": 0.9,
                "pw_margin_mean": 1.3,
            },
            {
                "ref_year": 2025,
                "k_refs": 10,
                "mean_relevance": 0.85,
                "p_accept": p_o_25,
                "ci_low": 0.55,
                "ci_high": 0.86,
                "p_single_shot": 0.51,
                "single_shot_ci_low": 0.38,
                "single_shot_ci_high": 0.64,
                "recency_logit_offset": -0.72,
                "overall_mean_rank": 2.3,
                "pw_win_rate": 0.8,
                "pw_margin_mean": 1.0,
            },
        ],
        target_year=2027,
        venue_accept_rate=0.28,
        venue_noise_ratio=2.4,
        venue_n_reviewers=3.5,
    )
    assert pooled["status"] == "pooled"
    assert pooled["n_years"] == 2
    w_2026 = pooled["years"][0]["weight"]
    w_2025 = pooled["years"][1]["weight"]
    assert w_2026 > w_2025
    assert w_2026 + w_2025 == pytest.approx(1.0, abs=1e-3)
    assert p_o_25 < pooled["pooled_p_accept"] < p_o_26
    assert pooled["year_sensitivity_std"] == pytest.approx(abs(p_o_26 - p_o_25) / 2.0, abs=1e-3)

    # Smoke-test both Markdown and Chrome HTML (en + zh) rendering
    payload = {
        "candidate_title": "Test Manuscript",
        "venue": "ICLR",
        "year": 2027,
        "calibration": {
            "p_accept": 0.80,
            "ci_low": 0.65,
            "ci_high": 0.92,
            "p_single_shot": 0.57,
            "single_shot_ci_low": 0.45,
            "single_shot_ci_high": 0.68,
            "venue_accept_rate": 0.28,
            "recency_logit_offset": -0.45,
            "positioning": {
                "tier_index": 3,
                "label": "Accept",
                "lift_vs_prior": 2.8,
                "summary": "Solid accept.",
            },
        },
        "ranking": {
            "k_refs": 5,
            "n_permutations": 3,
            "model": "codex:gpt-6.3-astra",
            "dim_percentiles": {"overall": 0.9, "novelty": 0.8, "methodology": 0.9, "experiments": 0.9, "clarity": 0.9, "veto_resistance": 0.8},
            "dim_mean_ranks": {"overall": 1.5, "novelty": 2.0, "methodology": 1.5, "experiments": 1.5, "clarity": 1.5, "veto_resistance": 2.0},
        },
        "pairwise": {
            "n_anchors": 5,
            "pw_win_rate": 0.8,
            "pw_margin_mean": 1.1,
            "dim_margin_means": {"novelty": 0.4, "methodology": 1.0, "experiments": 1.6, "significance": 1.2, "clarity": 1.0, "overall": 1.1},
            "anchor_details": [
                {
                    "ref_key": f"P{i}",
                    "outcome": "WIN" if i < 5 else "LOSS",
                    "cand_margin": 1.5 if i < 5 else -0.5,
                    "dim_margins": {"novelty": 1, "methodology": 1, "experiments": 2, "significance": 1, "clarity": 1, "overall": 1.5},
                    "tradeoff_explanation": "Experiments outweigh minor novelty gap.",
                    "verdict_reason": "Clear empirical win.",
                }
                for i in range(1, 6)
            ],
        },
        "consistency_audit": {
            "status": "audited",
            "n_compared": 5,
            "n_decisive": 5,
            "n_agree": 4,
            "n_disagree": 1,
            "ranking_agreement": 0.8,
            "spearman_rank_vs_margin": 0.75,
            "swap_consistency_rate": 1.0,
            "mean_swap_margin_diff": 0.4,
            "conflicts": [
                {
                    "ref_key": "P5",
                    "ref_title": "Peer Five",
                    "conflict_type": "listwise_pairwise_mismatch",
                    "adjudication_explanation": "P5 has stronger theoretical depth visible in full text.",
                }
            ],
        },
        "multi_year_comparison": pooled,
        "protocol_audit": {
            "compliant": True,
            "k_refs": 5,
            "permutations": 3,
            "references": [
                {
                    "paper_id": f"P{i}",
                    "title": f"Peer Paper {i}",
                    "pages": 10,
                    "topic_similarity": 0.25,
                    "contribution_type": "empirical_study",
                    "relevance_4d": {"topic": 5, "problem": 4, "method": 4, "contribution": 5},
                    "relevance_4d_score": 4.5,
                    "provenance": "arxiv_venue_verified",
                }
                for i in range(1, 6)
            ],
        },
        "dossier": {"key_strengths": ["Strong study"], "key_weaknesses_and_gaps": ["Minor gap"]},
    }
    html_zh = build_report_html(payload, lang="zh")
    html_en = build_report_html(payload, lang="en")
    assert "跨年分层对照" in html_zh
    assert "排序一致率" in html_zh
    assert "实证" in html_zh
    assert "Multi-Year Pool" in html_en
    assert "Ranking Agreement" in html_en
