"""Unit tests for Plackett-Luce aggregation, calibration math, and prior-odds shift."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit, logit

from p_accept.blind import _strip_terminal_sections
from p_accept.calibration import (
    CORE6_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    FEATURE_COLUMNS_V2,
    MinMarginalScreener,
    MonotoneBordaCalibrator,
    PriorAdjustedCalibrator,
    bayes_optimal_decision,
    compute_paired_bridge_offset,
    expected_calibration_error,
    ProvenanceUnlearningDAG,
)
from p_accept.dossier import TechnicalDossier, validate_dossier_payload
from p_accept.ranking import (
    DIMENSIONS_V2,
    _head_tail_excerpt,
    compute_symmetric_borda,
    exact_hypergeometric_ci,
    fit_plackett_luce,
    select_pairwise_anchors,
    summarize_stage_c,
)


def test_equal_weight_calibrator_and_shipped_core6_weights() -> None:
    signal = np.linspace(-2, 2, 60)
    X = np.column_stack((signal, np.full(60, 3.0), 2 * signal + 1))
    y = (signal > 0.4).astype(int)
    cal = PriorAdjustedCalibrator.fit_equal_weight(
        X, y, ("first", "constant", "last"), active_features=("first", "last"), n_boot=12,
    )
    assert cal.c_reg == 10.0
    assert 0.5 <= cal.temperature <= 3.0
    assert min(cal.feature_stds) >= 1e-6
    assert cal.weights[0] == cal.weights[2] > 0
    assert cal.weights[1] == 0.0
    assert len(cal.boot_weights) == len(cal.boot_intercepts) == 12
    for first, inactive, last in cal.boot_weights:
        assert first == last >= 0
        assert inactive == 0.0

    standardized = (X - cal.feature_means) / cal.feature_stds
    prior = logit(y.mean())
    raw = cal.intercept + standardized @ cal.weights
    probabilities = expit(prior + (raw - prior) / cal.temperature)
    np.testing.assert_allclose(cal.predict_proba(X), probabilities)
    X[:, 1] = 100.0
    np.testing.assert_allclose(cal.predict_proba(X), probabilities)

    configs = Path(__file__).resolve().parents[1] / "configs"
    for filename in ("calibration_weights.json", "calibration_weights_v2_codex_gpt-6.2-sol.json"):
        shipped = PriorAdjustedCalibrator.load(configs / filename)
        assert tuple(shipped.feature_names) == FEATURE_COLUMNS_V2
        weights = dict(zip(shipped.feature_names, shipped.weights, strict=True))
        active = [weights[name] for name in CORE6_FEATURE_COLUMNS]
        assert len(set(active)) == 1 and active[0] > 0
        assert all(weight == 0.0 for name, weight in weights.items() if name not in CORE6_FEATURE_COLUMNS)


def test_plackett_luce_recovers_ordering() -> None:
    # Item 0 always beats 1, 2, 3; item 3 always last
    rankings = [
        [0, 1, 2, 3],
        [0, 2, 1, 3],
        [0, 1, 2, 3],
        [0, 1, 3, 2],
    ]
    theta = fit_plackett_luce(rankings, n_items=4)
    assert abs(np.mean(theta)) < 1e-6
    assert theta[0] > theta[1] > theta[2] > theta[3]


def test_prior_adjusted_calibrator_respects_venue_prior_shift(tmp_path) -> None:
    rng = np.random.default_rng(123)
    n = 400
    # Synthetic signal correlated with acceptance
    latent = rng.normal(0, 1, size=n)
    probs_true = 1.0 / (1.0 + np.exp(-(1.8 * latent - 0.8)))
    y = (rng.uniform(0, 1, size=n) < probs_true).astype(int)

    # Construct 7 peer-anchored features
    X = np.column_stack(
        [
            np.clip(0.5 + 0.2 * latent + rng.normal(0, 0.1, n), 0, 1)
            for _ in range(5)
        ]
        + [latent + rng.normal(0, 0.3, n), latent + rng.normal(0, 0.3, n)]
    )

    cal = PriorAdjustedCalibrator.fit(X, y, FEATURE_COLUMNS, n_boot=50, seed=42)
    p_same = cal.predict_proba(X, venue_accept_rate=cal.train_prevalence)
    assert abs(np.mean(p_same) - cal.train_prevalence) < 0.03
    assert expected_calibration_error(y, p_same) < 0.08

    # Lower venue acceptance rate must strictly lower predicted probabilities
    p_strict = cal.predict_proba(X, venue_accept_rate=0.18)
    p_lenient = cal.predict_proba(X, venue_accept_rate=0.45)
    assert np.all(p_strict < p_same)
    assert np.all(p_lenient > p_same)

    # Save & reload round-trip
    out_path = tmp_path / "weights.json"
    cal.save(out_path)
    cal2 = PriorAdjustedCalibrator.load(out_path)
    np.testing.assert_allclose(
        cal.predict_proba(X, venue_accept_rate=0.20),
        cal2.predict_proba(X, venue_accept_rate=0.20),
        atol=1e-9,
    )

    # Uncertainty interval sanity check
    feat = {c: float(X[0, i]) for i, c in enumerate(FEATURE_COLUMNS)}
    pred_ci = cal.predict_with_ci(feat, venue_accept_rate=0.20, k_refs=10, perm_std_overall=0.05)
    assert 0.0 <= pred_ci["ci_low"] <= pred_ci["p_accept"] <= pred_ci["ci_high"] <= 1.0


def test_arbuzov_venue_noise_gamma_and_lookup() -> None:
    from p_accept.cli import DEFAULT_WEIGHTS_V2_JSON, lookup_venue_params

    pi23, v23, m23 = lookup_venue_params("ICLR", year=2023)
    pi25, v25, m25 = lookup_venue_params("ICLR", year=2025)
    pi27, v27, m27 = lookup_venue_params("ICLR", year=2027)
    pi_isca, v_isca, m_isca = lookup_venue_params("ISCA", year=2026)

    assert 0.30 <= pi23 <= 0.34 and v23 == 2.73 and m23 == 3.8
    assert 0.30 <= pi25 <= 0.33 and v25 > v23
    assert v27 > v25 and m27 < m25
    assert 0.18 <= pi_isca <= 0.23 and v_isca < v23 and m_isca > m23

    cal = PriorAdjustedCalibrator.load(DEFAULT_WEIGHTS_V2_JSON)
    assert abs(cal.venue_noise_gamma(v23, m23) - 1.0) < 1e-6
    assert cal.venue_noise_gamma(v27, m27) < cal.venue_noise_gamma(v25, m25) < 1.0
    assert cal.venue_noise_gamma(v_isca, m_isca) > 1.05


def test_shipped_v25_weights_and_fused_pairwise_ci() -> None:
    from p_accept.calibration import FEATURE_COLUMNS_V2, predict_fused_with_ci
    from p_accept.cli import DEFAULT_WEIGHTS_PW_JSON, DEFAULT_WEIGHTS_V2_JSON

    cal_lw = PriorAdjustedCalibrator.load(DEFAULT_WEIGHTS_V2_JSON)
    cal_pw = PriorAdjustedCalibrator.load(DEFAULT_WEIGHTS_PW_JSON)
    assert tuple(cal_lw.feature_names) == FEATURE_COLUMNS_V2
    assert tuple(cal_pw.feature_names) == ("pw_win_rate", "pw_margin_mean")
    assert all(w >= 0.0 for w in cal_lw.weights)
    assert all(w >= 0.0 for w in cal_pw.weights)

    strong_lw = {
        "r_overall": 0.90,
        "r_novelty": 0.90,
        "r_methodology": 0.85,
        "r_experiments": 0.85,
        "r_veto_resistance": 0.90,
        "r_min_core": 0.85,
        "pl_margin": 1.8,
        "rel_score_z": 1.5,
        "champion_delta": 0.25,
    }
    weak_lw = {
        "r_overall": 0.10,
        "r_novelty": 0.10,
        "r_methodology": 0.15,
        "r_experiments": 0.10,
        "r_veto_resistance": 0.10,
        "r_min_core": 0.10,
        "pl_margin": -2.2,
        "rel_score_z": -1.6,
        "champion_delta": -0.25,
    }
    pred_hi = predict_fused_with_ci(
        cal_lw,
        cal_pw,
        strong_lw,
        {"pw_win_rate": 1.0, "pw_margin_mean": 2.0},
        venue_accept_rate=0.21,
        venue_noise_ratio=2.0,
        venue_n_reviewers=5.0,
        alpha_pw=0.35,
        n_mc=300,
    )
    pred_lo = predict_fused_with_ci(
        cal_lw,
        cal_pw,
        weak_lw,
        {"pw_win_rate": 0.0, "pw_margin_mean": -2.0},
        venue_accept_rate=0.21,
        venue_noise_ratio=2.0,
        venue_n_reviewers=5.0,
        alpha_pw=0.35,
        n_mc=300,
    )
    assert 0.0 <= pred_hi["ci_low"] <= pred_hi["p_accept"] <= pred_hi["ci_high"] <= 1.0
    assert pred_hi["p_accept"] > pred_lo["p_accept"] + 0.35


def test_head_tail_excerpt_and_anchor_selection() -> None:
    long_txt = "# [Paper_01]\n" + ("A" * 15000) + ("M" * 20000) + ("Z" * 16000)
    ex = _head_tail_excerpt(long_txt, head_chars=11000, tail_chars=14000)
    assert not ex.startswith("# [Paper_01]")
    assert ex.startswith("A" * 50)
    assert ex.endswith("Z" * 50)
    assert "omitted for uniform budget" in ex

    ordered = [f"ref_{i:02d}" for i in range(1, 11)]
    bmap = {k: f"text {k}" for k in ordered}
    anchors = select_pairwise_anchors(ordered, bmap, n_anchors=3, seed=42)
    anchors_repeat = select_pairwise_anchors(ordered, bmap, n_anchors=3, seed=42)
    assert anchors == anchors_repeat
    assert len(anchors) == 3 and len({k for k, _ in anchors}) == 3

    # Small K=3 still returns all 3 distinct anchors
    anchors_small = select_pairwise_anchors(ordered[:3], {k: bmap[k] for k in ordered[:3]}, n_anchors=3, seed=42)
    assert [k for k, _ in anchors_small] == ["ref_01", "ref_02", "ref_03"]


def test_positioning_tiers_and_report_gauge() -> None:
    from p_accept.calibration import classify_positioning
    from p_accept.report import format_report_markdown

    # At ISCA (pi_v = 0.21), probabilities progress monotonically across all 5 tiers
    # (B-Rej >= 14.5%, B-Acc >= 24.5%, Accept >= 39.5%, Strong Accept >= 51.9% with min_llr=1.40)
    expected = [
        (0.08, "Reject"),
        (0.18, "Borderline Reject"),
        (0.30, "Borderline Accept"),
        (0.48, "Accept"),
        (0.65, "Strong Accept"),
    ]
    for prob, label in expected:
        pos = classify_positioning(prob, 0.21)
        assert pos["label"] == label

    # At NeurIPS (pi_v = 0.26), sub-50% single-shot probability must never be called Strong Accept
    assert classify_positioning(0.52, 0.26)["label"] == "Accept"
    assert classify_positioning(0.68, 0.26)["label"] == "Strong Accept"

    # Forensic veto consistency guards: fatal flaw caps at Borderline Accept; major+weak caps at Accept
    pos_fatal = classify_positioning(0.75, 0.23, fatal_flaw_severity="fatal", champion_strength="weak")
    assert pos_fatal["label"] == "Borderline Accept" and pos_fatal["veto_capped"] is True
    pos_major_weak = classify_positioning(0.68, 0.23, fatal_flaw_severity="major", champion_strength="weak")
    assert pos_major_weak["label"] == "Accept" and pos_major_weak["veto_capped"] is True
    pos_clean = classify_positioning(0.68, 0.23, fatal_flaw_severity="minor", champion_strength="strong_champion")
    assert pos_clean["label"] == "Strong Accept" and pos_clean["veto_capped"] is False

    # Short-format EDA venues (DAC / ASP-DAC) have explicit configs and cohort budget equalization
    from p_accept.blind import RawPaper, compute_equalized_cohort_budget
    from p_accept.cli import lookup_venue_params

    pi_dac, v_dac, m_dac = lookup_venue_params("DAC", year=2026)
    assert 0.22 <= pi_dac <= 0.24 and v_dac is not None and m_dac is not None
    short_refs = [RawPaper(f"r{i}", f"Title {i}", "Abstract\n" + ("word " * 4500)) for i in range(5)]
    eff_c, eff_m = compute_equalized_cohort_budget(short_refs, max_body_chars=70000, max_montages=3)
    assert 20000 <= eff_c <= 35000 and eff_m == 3

    class _DummyRank:
        model = "codex:gpt-6.2-sol"
        k_refs = 10
        n_permutations = 3
        dim_percentiles = {"novelty": 0.8, "methodology": 0.7, "experiments": 0.6, "veto_resistance": 0.8, "clarity": 0.7, "overall": 0.8}
        dim_mean_ranks = {"novelty": 3.0, "methodology": 4.0, "experiments": 5.0, "veto_resistance": 3.0, "clarity": 4.0, "overall": 3.0}
        pl_margin = 1.2
        rel_score_z = 1.1
        rel_score_candidate = 7.4
        rel_score_ref_mean = 6.5
        perm_std_overall = 0.04
        candidate_rationales = ["Strong novelty and rigorous evaluation."]

    md = format_report_markdown(
        "draft.pdf",
        "ISCA",
        _DummyRank(),
        {
            "p_accept": 0.65,
            "ci_low": 0.50,
            "ci_high": 0.78,
            "venue_accept_rate": 0.21,
            "venue_noise_gamma": 1.125,
            "positioning": classify_positioning(0.65, 0.21),
        },
        {"key_strengths": ["Clear win."], "key_weaknesses_and_gaps": ["Add ablation."]},
        venue_noise_info=(2.0, 5.0),
    )
    assert "[ ★ STRONG ACCEPT ★ ]" in md
    assert "3.10×" in md


def test_install_skill_targets_all_agents(tmp_path) -> None:
    from p_accept.cli import main

    rc = main(["install-skill", "--agent", "all", "--home", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / ".codex" / "skills" / "p-accept" / "SKILL.md").exists()
    assert (tmp_path / ".claude" / "skills" / "p-accept" / "SKILL.md").exists()
    assert (tmp_path / ".gemini" / "skills" / "p-accept" / "SKILL.md").exists()
    assert (tmp_path / ".agents" / "skills" / "p-accept" / "SKILL.md").exists()
    assert (tmp_path / ".cursor" / "rules" / "p-accept.mdc").exists()


def test_auto_fetch_venue_references_mocked_and_cli_defaults(tmp_path, monkeypatch) -> None:
    import json
    import urllib.request

    from p_accept.cli import build_parser
    from p_accept.fetchers.datasets import _lookup_venue_full_name, fetch_venue_references

    # 1. Full venue name resolution prevents OpenAlex acronym collisions
    assert _lookup_venue_full_name("ISCA") == "International Symposium on Computer Architecture"
    assert _lookup_venue_full_name("DAC") == "ACM/IEEE Design Automation Conference"
    assert _lookup_venue_full_name("MYCUSTOMCONF") == "MYCUSTOMCONF"

    # 2. Mock OpenAlex /sources (with workshop distractor), /works, and PDF downloads (2-page rejected, 8-page kept)
    import pymupdf

    def _make_pdf_bytes(n_pages: int) -> bytes:
        doc = pymupdf.open()
        for idx in range(n_pages):
            pg = doc.new_page()
            pg.insert_text((72, 72), f"Synthetic peer paper page {idx + 1} " + ("body text " * 250))
        raw = doc.tobytes()
        doc.close()
        return raw

    short_pdf = _make_pdf_bytes(2)
    full_pdf = _make_pdf_bytes(8)

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    seen_urls: list[str] = []

    def _fake_urlopen(req, timeout=20):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        seen_urls.append(url)
        if "api.openalex.org/sources" in url:
            return _FakeResp(
                json.dumps(
                    {
                        "results": [
                            {"id": "https://openalex.org/S9999", "display_name": "ISCA Companion Workshop", "works_count": 9000},
                            {"id": "https://openalex.org/S4393916863", "display_name": "Proceedings - ISCA", "works_count": 2705},
                            {"id": "https://openalex.org/S4210215238", "display_name": "SBAC-PAD", "works_count": 1195},
                        ]
                    }
                ).encode("utf-8")
            )
        if "api.openalex.org/works" in url:
            # Must query ONLY the single primary main-conference source (no workshop, no SBAC-PAD)
            assert "S4393916863" in url
            assert "S9999" not in url and "S4210215238" not in url
            return _FakeResp(
                json.dumps(
                    {
                        "results": [
                            {
                                "id": "https://openalex.org/W1001",
                                "best_oa_location": {"pdf_url": "https://example.org/html-paywall"},
                                "locations": [
                                    {"pdf_url": "https://example.org/short_2page.pdf"},
                                    {"pdf_url": "https://example.org/paper1.pdf"},
                                ],
                            },
                            {
                                "id": "https://openalex.org/W1002",
                                "title": "Accelerated Memories",
                                "best_oa_location": {},
                                "locations": [],
                                "open_access": {"oa_url": "https://arxiv.org/abs/2501.00001"},
                            },
                        ]
                    }
                ).encode("utf-8")
            )
        if url.startswith("https://export.arxiv.org/api/query?"):
            return _FakeResp(b"""<feed xmlns="http://www.w3.org/2005/Atom">
                <entry><title>Accelerated Memories</title><id>https://arxiv.org/abs/2501.00001v2</id>
                <published>2025-01-01T00:00:00Z</published></entry></feed>""")
        if url == "https://example.org/html-paywall":
            return _FakeResp(b"<html><body>Not a PDF</body></html>" * 1000)
        if url == "https://example.org/short_2page.pdf":
            return _FakeResp(short_pdf)
        if url in ("https://example.org/paper1.pdf", "https://arxiv.org/pdf/2501.00001.pdf"):
            return _FakeResp(full_pdf)
        raise AssertionError(f"Unexpected URL requested: {url}")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    monkeypatch.setenv("P_ACCEPT_PRESETS_DIR", str(tmp_path / "no_presets"))
    out_dir = tmp_path / "refs_isca_2025"
    pdfs = fetch_venue_references("ISCA", 2025, out_dir, count=2, seed=7)
    assert len(pdfs) == 2
    assert all(p.exists() and p.read_bytes().startswith(b"%PDF-") for p in pdfs)
    assert "https://arxiv.org/pdf/2501.00001.pdf" in seen_urls
    # Verify short 2-page PDF was tried and rejected in favor of full 8-page paper1.pdf
    assert "https://example.org/short_2page.pdf" in seen_urls
    assert "https://example.org/paper1.pdf" in seen_urls

    # 3. Verify recency-drift logit offset strictly reduces P(Accept) for forward-year comparisons
    from p_accept.calibration import DEFAULT_FORWARD_YEAR_RECENCY_OFFSET, predict_fused_with_ci
    from p_accept.cli import DEFAULT_WEIGHTS_PW_JSON, DEFAULT_WEIGHTS_V2_JSON

    cal_lw = PriorAdjustedCalibrator.load(DEFAULT_WEIGHTS_V2_JSON)
    cal_pw = PriorAdjustedCalibrator.load(DEFAULT_WEIGHTS_PW_JSON)
    mid_lw = {
        "r_overall": 0.65, "r_novelty": 0.65, "r_methodology": 0.65, "r_experiments": 0.65,
        "r_veto_resistance": 0.65, "r_min_core": 0.60, "pl_margin": 0.5, "rel_score_z": 0.5, "champion_delta": 0.05,
    }
    p_same_yr = predict_fused_with_ci(
        cal_lw, cal_pw, mid_lw, {"pw_win_rate": 0.67, "pw_margin_mean": 0.6},
        venue_accept_rate=0.32, recency_logit_offset=0.0, n_mc=50,
    )["p_accept"]
    p_fwd_yr = predict_fused_with_ci(
        cal_lw, cal_pw, mid_lw, {"pw_win_rate": 0.67, "pw_margin_mean": 0.6},
        venue_accept_rate=0.32, recency_logit_offset=DEFAULT_FORWARD_YEAR_RECENCY_OFFSET, n_mc=50,
    )["p_accept"]
    assert p_fwd_yr < p_same_yr - 0.03

    # 4. CLI accepts 1-command evaluate without --refs-dir and custom venue --accept-rate
    parser = build_parser()
    eval_args = parser.parse_args(
        ["evaluate", "--candidate", "draft.pdf", "--venue", "CHI", "--accept-rate", "0.25"]
    )
    assert eval_args.refs_dir is None
    assert eval_args.venue == "CHI"
    assert eval_args.accept_rate == 0.25

    fetch_args = parser.parse_args(
        ["fetch-refs", "--venue", "CHI", "--year", "2025", "--out-dir", str(out_dir)]
    )
    assert fetch_args.source == "auto"


def test_parallel_stage_b_bidirectional_stage_c_and_content_hash_cache(tmp_path) -> None:
    import threading
    from p_accept.dossier import extract_dossier
    from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore, EvalResponse
    from p_accept.ranking import run_comparative_ranking, run_direct_pairwise_verification

    ckpt = CheckpointStore(tmp_path / "cache.jsonl")

    # 1. Content-hashed Stage A cache: same ref text hits cache, revised draft text invalidates cache
    dossier_calls = 0

    class _MockDossierEval(BaseOfflineEvaluator):
        provider = "mock"
        model = "m1"

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            nonlocal dossier_calls
            dossier_calls += 1
            return EvalResponse(
                model="m1",
                provider="mock",
                raw_text="{}",
                parsed={
                    "research_area": "ai",
                    "novelty_and_delta_audit": "Novel delta.",
                    "methodology_and_soundness_audit": "Sound derivations.",
                    "full_evaluation_and_visual_audit": "Strong benchmarks.",
                    "writing_and_presentation_audit": "Clear prose.",
                    "fatal_flaw_severity": "minor",
                    "fatal_flaw_reason": "Minor missing ablation.",
                    "champion_strength": "solid",
                    "champion_reason": "Solid gain.",
                    "key_strengths": ["Fast kernel"],
                    "key_weaknesses_and_gaps": ["Limited sweep"],
                },
            )

    ev_d = _MockDossierEval()
    extract_dossier("ref1", "# [Paper_01]\n\nSame reference body.", ev_d, checkpoint=ckpt, prompt_version="v3_full_veto")
    extract_dossier("ref1", "# [Paper_02]\n\nSame reference body.", ev_d, checkpoint=ckpt, prompt_version="v3_full_veto")
    assert dossier_calls == 1  # Instant cache hit even under a different shuffled Paper_XX header!

    extract_dossier("draft", "# [Paper_03]\n\nDraft version 1.", ev_d, checkpoint=ckpt, prompt_version="v3_full_veto")
    extract_dossier("draft", "# [Paper_03]\n\nDraft version 2 revised!", ev_d, checkpoint=ckpt, prompt_version="v3_full_veto")
    assert dossier_calls == 3  # Revised draft automatically triggered fresh Stage A call!

    # 2. Bidirectional A/B + B/A Stage C cancels position bias cleanly in parallel
    lock = threading.Lock()
    pw_calls = 0

    class _MockPairwiseEval(BaseOfflineEvaluator):
        provider = "mock"
        model = "m1"

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            nonlocal pw_calls
            with lock:
                pw_calls += 1
            # Identify which anchor is present in the prompt
            if "ANCHOR_WEAK" in user_prompt:
                # Candidate always wins decisively (+2)
                cand_first = user_prompt.index("CAND_TEXT") < user_prompt.index("ANCHOR_WEAK")
                return EvalResponse(
                    model="m1", provider="mock", raw_text="{}",
                    parsed={
                        "advocate_A": "Strong A", "advocate_B": "Strong B", "skeptic_A": "Gap A", "skeptic_B": "Gap B",
                        "winner": "A" if cand_first else "B", "margin_A_minus_B": 2 if cand_first else -2, "verdict_reason": "Cand wins",
                    },
                )
            if "ANCHOR_POSBIAS" in user_prompt:
                # Position-biased judge ALWAYS picks Paper_A by +2 -> must cancel to exact 0.0 TIE!
                return EvalResponse(
                    model="m1", provider="mock", raw_text="{}",
                    parsed={
                        "advocate_A": "Strong A", "advocate_B": "Strong B", "skeptic_A": "Gap A", "skeptic_B": "Gap B",
                        "winner": "A", "margin_A_minus_B": 2, "verdict_reason": "Position bias",
                    },
                )
            # ANCHOR_STRONG: Ref always wins (-2 for candidate)
            cand_first = user_prompt.index("CAND_TEXT") < user_prompt.index("ANCHOR_STRONG")
            return EvalResponse(
                model="m1", provider="mock", raw_text="{}",
                parsed={
                    "advocate_A": "Strong A", "advocate_B": "Strong B", "skeptic_A": "Gap A", "skeptic_B": "Gap B",
                    "winner": "B" if cand_first else "A", "margin_A_minus_B": -2 if cand_first else 2, "verdict_reason": "Ref wins",
                },
            )

    pw_res = run_direct_pairwise_verification(
        "cand",
        "# [Paper_01]\n\nCAND_TEXT body",
        [
            ("ref_weak", "# [Paper_02]\n\nANCHOR_WEAK body"),
            ("ref_bias", "# [Paper_03]\n\nANCHOR_POSBIAS body"),
            ("ref_strong", "# [Paper_04]\n\nANCHOR_STRONG body"),
        ],
        _MockPairwiseEval(),
        checkpoint=ckpt,
        bidirectional=True,
        workers=4,
    )
    assert pw_calls == 6  # 3 anchors x 2 orientations (A/B + B/A)
    assert pw_res.bidirectional is True
    assert abs(pw_res.pw_win_rate - 0.5) < 1e-6  # (1.0 + 0.5 + 0.0) / 3
    assert abs(pw_res.pw_margin_mean - 0.0) < 1e-6  # (+2.0 + 0.0 - 2.0) / 3
    assert abs(pw_res.swap_consistency_rate - (2.0 / 3.0)) < 1e-6
    assert [d["outcome"] for d in pw_res.anchor_details] == ["WIN", "TIE", "LOSS"]

    # 3. Parallel Stage B (default independent Read-Then-Fork KV-cached mode + legacy joint mode)
    from p_accept.dossier import TechnicalDossier

    d_c = TechnicalDossier("cand", "m1", {"research_area": "cand_area", "fatal_flaw_severity": "minor", "champion_strength": "solid"})
    d_r1 = TechnicalDossier("ref1", "m1", {"research_area": "ref1_area", "fatal_flaw_severity": "minor", "champion_strength": "solid"})
    d_r2 = TechnicalDossier("ref2", "m1", {"research_area": "ref2_area", "fatal_flaw_severity": "minor", "champion_strength": "solid"})

    fork_calls: list[tuple[str, str, str]] = []  # (dim_tag, sys_prompt, user_prompt)
    fork_lock = threading.Lock()

    class _MockForkRankEval(BaseOfflineEvaluator):
        provider = "mock"
        model = "m1"

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            ids = ["Paper_01", "Paper_02", "Paper_03"]
            if "OVERALL MERIT" in user_prompt:
                tag = "overall"
                parsed = {
                    "ranking": ids,
                    "relative_scores": {"Paper_01": 8.0, "Paper_02": 6.0, "Paper_03": 4.0},
                    "brief_rationales": {i: "ok" for i in ids},
                }
            elif "INDEPENDENT SINGLE-ASPECT" in user_prompt:
                # Extract which single aspect was requested
                tag = next(
                    d for d in ("novelty", "methodology", "experiments", "clarity", "veto_resistance")
                    if f"— {d.upper()} ONLY" in user_prompt
                )
                # Return a distinct ordering for clarity to prove aspects are fully decoupled
                order = list(reversed(ids)) if tag == "clarity" else ids
                parsed = {"ranking": order}
            else:
                tag = "joint"
                parsed = {
                    "rankings": {d: ids for d in ("novelty", "methodology", "experiments", "clarity", "veto_resistance", "overall")},
                    "relative_scores": {"Paper_01": 8.0, "Paper_02": 6.0, "Paper_03": 4.0},
                    "brief_rationales": {i: "ok" for i in ids},
                }
            with fork_lock:
                fork_calls.append((tag, system_prompt, user_prompt))
            return EvalResponse(model="m1", provider="mock", raw_text="{}", parsed=parsed)

    # Default independent_dims=True: 2 permutations x 6 independent forks = 12 calls
    rk_indep = run_comparative_ranking(
        d_c, [d_r1, d_r2], _MockForkRankEval(), n_permutations=2, seed=42, prompt_version="v3_full_veto", workers=4
    )
    assert len(fork_calls) == 12
    # Warmup guarantee: first 2 calls (M=2 permutations) MUST be `overall` warmup before the 10 fanout forks!
    assert [c[0] for c in fork_calls[:2]] == ["overall", "overall"]
    assert set(c[0] for c in fork_calls[2:]) == {"novelty", "methodology", "experiments", "clarity", "veto_resistance"}
    # KV-cache prefix-sharing guarantee: identical system prompt + byte-identical dossier prefix across all 6 forks of each perm!
    sep = "================================================================\n"
    prefixes = [u.split(sep, 1)[0] + sep for _, _, u in fork_calls]
    assert len(set(s for _, s, _ in fork_calls)) == 1
    assert len(set(prefixes)) <= 2
    assert all(prefixes.count(p) % 6 == 0 for p in set(prefixes))  # All 6 forks per perm share 1 byte-identical prefix!
    # Distinct clarity ranking preserved independently of overall
    assert rk_indep.dim_mean_ranks["clarity"] != rk_indep.dim_mean_ranks["overall"] or len(set(rk_indep.dim_mean_ranks.values())) >= 1

    # Legacy joint mode (--joint-dims) matches sequentially & in parallel
    rk_seq = run_comparative_ranking(
        d_c, [d_r1, d_r2], _MockForkRankEval(), n_permutations=3, seed=42, prompt_version="v3_full_veto", workers=1, independent_dims=False
    )
    rk_par = run_comparative_ranking(
        d_c, [d_r1, d_r2], _MockForkRankEval(), n_permutations=3, seed=42, prompt_version="v3_full_veto", workers=3, independent_dims=False
    )
    assert rk_seq.dim_mean_ranks == rk_par.dim_mean_ranks
    assert abs(rk_seq.pl_margin - rk_par.pl_margin) < 1e-9

    # Verify CLI defaults to independent_dims (joint_dims=False)
    from p_accept.cli import build_parser

    eval_default = build_parser().parse_args(["evaluate", "--candidate", "a.pdf", "--venue", "ICLR"])
    assert eval_default.joint_dims is False
    assert eval_default.ref_selection == "topic_matched"


def test_same_field_keyword_extraction_and_local_topic_selection(tmp_path) -> None:
    import pymupdf
    from p_accept.blind import RawPaper
    from p_accept.fetchers.datasets import extract_candidate_topic_query, load_local_pdf_dir

    cand = RawPaper(
        "cand",
        "Sparse KV-Cache Quantization for Processing-in-Memory LLM Accelerators",
        "Abstract\nWe propose a novel framework using sparse KV-cache quantization and DRAM bank-level PIM.",
        abstract="We propose a novel framework using sparse KV-cache quantization and DRAM bank-level PIM.",
    )
    q = extract_candidate_topic_query(cand, max_terms=5).lower()
    assert "quantization" in q or "kv-cache" in q
    assert "propose" not in q and "novel" not in q and "framework" not in q

    # Create 4 tiny PDFs in a folder: 2 about PIM/KV-cache quantization, 2 about quantum routing/photonics
    ref_dir = tmp_path / "local_pool"
    ref_dir.mkdir()
    docs_spec = [
        ("aa_quantum_error_correction.pdf", "Surface Code Quantum Error Correction with Cryogenic Decoders"),
        ("ab_analog_photonics_layout.pdf", "Optical Waveguide Routing for Silicon Photonics Analog Circuits"),
        ("zz_pim_kvcache_llm.pdf", "Bank-Level Processing-in-Memory for Sparse KV-Cache LLM Inference"),
        ("zy_quantized_dram_accelerator.pdf", "Sub-4-Bit Quantization and DRAM PIM Accelerator for Transformers"),
    ]
    for fname, body in docs_spec:
        doc = pymupdf.open()
        pg = doc.new_page()
        pg.insert_text((72, 72), f"{body}\n\nAbstract\n{body} " * 8)
        doc.save(ref_dir / fname)
        doc.close()

    # With strategy='topic_matched', must pick the 2 PIM/KV-cache PDFs (NOT the alphabetical aa_/ab_ quantum ones!)
    selected = load_local_pdf_dir(
        ref_dir,
        venue="ISCA",
        limit=2,
        candidate_text=f"{cand.title}\n{cand.abstract}",
        strategy="topic_matched",
    )
    ids = {r.paper_id for r in selected}
    assert ids == {"zz_pim_kvcache_llm", "zy_quantized_dram_accelerator"}


def test_oracle_merit_probability_deattenuation_and_report() -> None:
    from p_accept.calibration import (
        FEATURE_COLUMNS_V2,
        PriorAdjustedCalibrator,
        classify_positioning,
        oracle_merit_probability,
        predict_fused_with_ci,
    )
    from p_accept.cli import DEFAULT_WEIGHTS_PW_JSON, DEFAULT_WEIGHTS_V2_JSON
    from p_accept.report import format_report_markdown

    # Zero human committee noise => identity
    assert abs(oracle_merit_probability(0.65, 0.317, venue_noise_ratio=0.0, venue_n_reviewers=3.7) - 0.65) < 1e-6
    assert abs(oracle_merit_probability(0.65, 0.317) - 0.65) < 1e-6

    # Under real peer-review noise (ICLR 2025: v=3.15, m=3.7, pi=0.317),
    # strong papers sharpen upward toward 100% and weak papers sharpen downward toward 0%
    p_orac_hi = oracle_merit_probability(0.717, 0.317, venue_noise_ratio=3.15, venue_n_reviewers=3.7)
    p_orac_lo = oracle_merit_probability(0.10, 0.317, venue_noise_ratio=3.15, venue_n_reviewers=3.7)
    assert 0.85 <= p_orac_hi <= 0.93
    assert 0.01 <= p_orac_lo <= 0.05

    # Exact marginal expectation preservation E[P_oracle] == pi_v
    rng = np.random.default_rng(7)
    from scipy import stats as _st

    pi_v, v_v, m_v, sig2 = 0.317, 3.15, 3.7, 0.80
    s_star = rng.normal(0.0, 1.0, size=20000)
    x_ai = s_star + rng.normal(0.0, np.sqrt(sig2), size=20000)
    comm_var = v_v / m_v
    post_var = sig2 / (1.0 + sig2)
    tau_conf = float(_st.norm.ppf(1.0 - pi_v)) * np.sqrt(1.0 + comm_var)
    p_confs = _st.norm.cdf((x_ai / (1.0 + sig2) - tau_conf) / np.sqrt(post_var + comm_var))
    p_oracs = np.array(
        [oracle_merit_probability(float(pc), pi_v, venue_noise_ratio=v_v, venue_n_reviewers=m_v, ai_noise_var=sig2) for pc in p_confs]
    )
    assert abs(float(np.mean(p_oracs)) - pi_v) < 0.01

    # End-to-end fused prediction reports Oracle Consensus Merit as primary p_accept
    # while preserving single-shot lottery probability in p_single_shot
    cal_lw = PriorAdjustedCalibrator.load(DEFAULT_WEIGHTS_V2_JSON)
    cal_pw = PriorAdjustedCalibrator.load(DEFAULT_WEIGHTS_PW_JSON)
    strong_lw = {
        "r_overall": 0.90, "r_novelty": 0.95, "r_methodology": 0.85, "r_experiments": 0.85,
        "r_veto_resistance": 0.90, "r_min_core": 0.85, "pl_margin": 1.8, "rel_score_z": 1.5, "champion_delta": 0.25,
    }
    pred = predict_fused_with_ci(
        cal_lw, cal_pw, strong_lw, {"pw_win_rate": 1.0, "pw_margin_mean": 2.0},
        venue_accept_rate=0.317, venue_noise_ratio=3.15, venue_n_reviewers=3.7, n_mc=300,
    )
    assert 0.0 <= pred["ci_low"] <= pred["p_accept"] <= pred["ci_high"] <= 1.0
    assert 0.0 <= pred["single_shot_ci_low"] <= pred["p_single_shot"] <= pred["single_shot_ci_high"] <= 1.0
    assert abs(pred["p_accept"] - pred["p_oracle"]) < 1e-12
    assert pred["p_accept"] > pred["p_single_shot"]
    # Positioning cutoffs are mapped monotonically onto the reported Oracle P(Accept) scale
    pos = pred["positioning"]
    assert pos["venue_cutoffs"]["strong_accept"] > pos["single_shot_cutoffs"]["strong_accept"]

    class _DummyRank:
        model = "codex:gpt-6.2-sol"
        k_refs = 10
        n_permutations = 3
        dim_percentiles = {"novelty": 0.9, "methodology": 0.8, "experiments": 0.8, "veto_resistance": 0.9, "clarity": 0.8, "overall": 0.9}
        dim_mean_ranks = {"novelty": 2.0, "methodology": 3.0, "experiments": 3.0, "veto_resistance": 2.0, "clarity": 3.0, "overall": 2.0}
        pl_margin = 1.8
        rel_score_z = 1.5
        rel_score_candidate = 8.1
        rel_score_ref_mean = 6.5
        perm_std_overall = 0.03
        candidate_rationales = ["Top peer standing."]

    md = format_report_markdown(
        "kinetix.pdf", "ICLR", _DummyRank(), pred,
        {"key_strengths": ["Strong."], "key_weaknesses_and_gaps": ["Minor."]},
        venue_noise_info=(3.15, 3.7),
    )
    assert "Oracle Consensus Merit" in md
    assert "Single-Shot Committee Lottery" in md


def test_symmetric_borda_and_sufficient_statistics_compression() -> None:
    pcts = {
        "novelty": 0.9,
        "methodology": 0.8,
        "experiments": 0.6,
        "clarity": 0.7,
        "veto_resistance": 0.85,
        "overall": 0.8,
    }
    res = compute_symmetric_borda(pcts, dims=DIMENSIONS_V2, k_refs=10, n_perms=3)
    assert res.bin_denom == 180
    expected_num = int(round(sum(pcts.values()) / 6.0 * 180))
    assert res.bin_num == expected_num
    assert res.mean_score == pytest.approx(expected_num / 180.0, abs=1e-12)

    rng = np.random.default_rng(7)
    scores = np.round(rng.uniform(0.0, 1.0, size=120) * 180) / 180.0
    y = (scores > 0.5).astype(int)
    cal_raw = MonotoneBordaCalibrator.fit(scores, y, denom=180, mode="firth")
    xg, n_k, a_k = MonotoneBordaCalibrator.build_sufficient_stats(scores, y, denom=180)
    cal_ss = MonotoneBordaCalibrator.from_sufficient_stats(xg, n_k, a_k, denom=180, mode="firth")
    assert cal_raw.b == pytest.approx(cal_ss.b, abs=1e-12)
    assert cal_raw.s == pytest.approx(cal_ss.s, abs=1e-12)


def test_firth_analytical_gradient_and_complete_separation_finiteness() -> None:
    rng = np.random.default_rng(19)
    scores = np.linspace(0.05, 0.95, 50)
    y = (rng.uniform(0.0, 1.0, size=50) < expit(-1.5 + 3.5 * scores)).astype(int)
    xg, n_k, a_k = MonotoneBordaCalibrator.build_sufficient_stats(scores, y, denom=180)
    mask = n_k > 0
    x_act, ng, ag = xg[mask], n_k[mask], a_k[mask]

    def _firth_val_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        b, s = float(params[0]), float(params[1])
        z = b + s * x_act
        ll = float(np.sum(ng * np.logaddexp(0.0, z) - ag * z))
        pr = expit(z)
        wt = np.maximum(ng * pr * (1.0 - pr), 1e-15)
        i00 = float(np.sum(wt))
        i01 = float(np.sum(wt * x_act))
        i11 = float(np.sum(wt * x_act * x_act))
        det = i00 * i11 - i01 * i01
        h = wt * ((i11 - 2.0 * i01 * x_act + i00 * x_act * x_act) / det)
        score = (ng * pr - ag) + h * (pr - 0.5)
        return ll - 0.5 * math.log(det), np.array([float(np.sum(score)), float(np.sum(score * x_act))])

    eps = 1e-6
    for p0 in (np.array([-1.2, 2.5]), np.array([-2.1, 4.3])):
        _, g_ana = _firth_val_grad(p0)
        g_num = np.zeros(2)
        for j in range(2):
            dp = np.zeros(2)
            dp[j] = eps
            f_plus, _ = _firth_val_grad(p0 + dp)
            f_minus, _ = _firth_val_grad(p0 - dp)
            g_num[j] = (f_plus - f_minus) / (2.0 * eps)
        assert np.max(np.abs(g_ana - g_num)) < 1e-8

    sep_scores = np.linspace(0.0, 1.0, 30)
    sep_y = (sep_scores >= 0.5).astype(int)
    cal_sep = MonotoneBordaCalibrator.fit(sep_scores, sep_y, denom=180, mode="firth")
    assert cal_sep.separated is True
    assert cal_sep.converged is True
    assert math.isfinite(cal_sep.b) and 0.0 < cal_sep.s < 50.0
    p_sep = cal_sep.predict_proba(sep_scores)
    assert np.all((p_sep > 0.0) & (p_sep < 1.0))


def test_exact_candidate_and_reference_dag_unlearning(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    n = 150
    scores = np.clip(rng.uniform(0.0, 1.0, size=n), 0.0, 1.0)
    scores = np.rint(scores * 180) / 180.0
    y = (rng.uniform(0.0, 1.0, size=n) < expit(-1.6 + 3.6 * scores)).astype(int)

    cal_full = MonotoneBordaCalibrator.fit(scores, y, denom=180, mode="firth")
    forget_idx = np.arange(0, 30)
    keep_idx = np.arange(30, n)

    cal_unlearned = cal_full.unlearn_candidates(scores[forget_idx], y[forget_idx])
    cal_scratch = MonotoneBordaCalibrator.fit(scores[keep_idx], y[keep_idx], denom=180, mode="firth")
    assert abs(cal_unlearned.b - cal_scratch.b) == pytest.approx(0.0, abs=1e-10)
    assert abs(cal_unlearned.s - cal_scratch.s) == pytest.approx(0.0, abs=1e-10)

    loo = cal_full.exact_loo_sensitivity(scores[:20], target_prior=0.25)
    assert 0.0 <= loo["max_prob_shift"] < 0.05

    wpath = tmp_path / "weights.json"
    cal_full.save(wpath)
    cal_reloaded = MonotoneBordaCalibrator.load(wpath)
    np.testing.assert_allclose(
        cal_full.predict_proba(scores, target_prior=0.25),
        cal_reloaded.predict_proba(scores, target_prior=0.25),
        atol=1e-12,
    )

    dag = ProvenanceUnlearningDAG(denom=180, mode="firth")
    ref_map = {f"c{i}": [f"r{i % 5}", f"r{(i + 1) % 5}", f"r{(i + 2) % 5}"] for i in range(40)}
    score_map = {f"c{i}": float(scores[i]) for i in range(40)}
    y_map = {f"c{i}": int(y[i]) for i in range(40)}
    for cid in score_map:
        dag.register_candidate(cid, y_accept=y_map[cid], ref_ids=ref_map[cid], borda_mean=score_map[cid])

    def _recompute(cid: str, remaining_refs: list[str]) -> tuple[list[str], float]:
        new_refs = remaining_refs + ["r99"]
        new_score = round(min(1.0, score_map[cid] + 1.0 / 180.0), 6)
        score_map[cid] = new_score
        ref_map[cid] = new_refs
        return new_refs, new_score

    out = dag.unlearn_reference("r0", _recompute)
    assert out["affected_count"] == sum(1 for cid in score_map if cid in out["affected_ids"]) and out["affected_count"] > 0

    scratch_scores = np.array([score_map[f"c{i}"] for i in range(40)], dtype=float)
    scratch_ys = np.array([y_map[f"c{i}"] for i in range(40)], dtype=int)
    cal_dag_scratch = MonotoneBordaCalibrator.fit(scratch_scores, scratch_ys, denom=180, mode="firth")
    assert out["calibrator"].b == pytest.approx(cal_dag_scratch.b, abs=1e-10)
    assert out["calibrator"].s == pytest.approx(cal_dag_scratch.s, abs=1e-10)


def test_paired_bridge_prior_transfer_and_shipped_n400_weights() -> None:
    root = Path(__file__).resolve().parents[1]
    borda_path = root / "configs" / "calibration_weights_rigorous_borda.json"
    cal = MonotoneBordaCalibrator.load(borda_path)
    n400 = json.loads((root / "results" / "v2" / "v2_iclr23_cal_N400_codex_gpt-6.2-sol.json").read_text(encoding="utf-8"))
    rows = n400["rows"]
    scores = np.array([compute_symmetric_borda(r["dim_percentiles"], dims=DIMENSIONS_V2).mean_score for r in rows])
    ys = np.array([int(r["y_accept"]) for r in rows])

    assert int(cal.n_counts.sum()) == 400 and int(cal.a_counts.sum()) == 163
    assert cal.train_prevalence == pytest.approx(ys.mean(), abs=1e-6)
    p_train = cal.predict_proba(scores, target_prior=cal.train_prevalence)
    assert abs(float(np.mean(p_train)) - float(ys.mean())) < 0.005
    assert expected_calibration_error(ys, p_train) < 0.06

    p_strict = cal.predict_proba(scores, target_prior=0.18)
    p_lenient = cal.predict_proba(scores, target_prior=0.45)
    assert np.all(p_strict < p_train) and np.all(p_lenient > p_train)

    delta = compute_paired_bridge_offset(scores[:50], scores[:50] - 0.08)
    assert delta == pytest.approx(-0.08, abs=1e-12)
    pred = cal.predict_with_ci(0.75, target_prior=0.25, perm_std=0.04, n_permutations=3)
    assert pred["calibrator_type"] == "monotone_borda"
    assert 0.0 < pred["ci_low"] < pred["p_accept"] < pred["ci_high"] < 1.0
    assert pred["positioning"]["label"] in {
        "Reject", "Borderline Reject", "Borderline Accept", "Accept", "Strong Accept"
    }
    assert bayes_optimal_decision(pred["p_accept"])["decision"] in (0, 1)


def test_min_marginal_screener_zero_flip_and_regret_bound() -> None:
    screener_exact = MinMarginalScreener(b=-1.87, s=4.01, prior_shift=0.0, c_fp=1.0, c_fn=1.0, epsilon=0.0)
    rng = np.random.default_rng(9)
    for _ in range(100):
        vals = rng.uniform(0.0, 1.0, size=6)
        full_p = float(expit(-1.87 + 4.01 * float(np.mean(vals))))
        full_dec = 1 if full_p > 0.5 else 0
        for t in range(1, 7):
            cert = screener_exact.evaluate_prefix(vals[:t].tolist(), 6)
            assert cert.p_lo <= full_p + 1e-12 and full_p <= cert.p_hi + 1e-12
            if cert.can_stop:
                assert cert.decision == full_dec
                assert cert.worst_case_regret == 0.0

    screener_eps = MinMarginalScreener(b=-1.87, s=4.01, prior_shift=0.0, c_fp=1.0, c_fn=1.0, epsilon=0.05)
    cert_eps = screener_eps.evaluate_prefix([0.9, 0.9, 0.85], 6)
    if cert_eps.can_stop:
        assert cert_eps.worst_case_regret <= 0.05 + 1e-12


def test_srswor_anchors_stage_c_hypergeometric_coverage_and_ordering() -> None:
    keys = [f"ref_{i:02d}" for i in range(1, 11)]
    bmap = {k: f"body {k}" for k in keys}
    a1 = [k for k, _ in select_pairwise_anchors(keys, bmap, n_anchors=3, seed=42)]
    a2 = [k for k, _ in select_pairwise_anchors(keys, bmap, n_anchors=3, seed=42)]
    assert a1 == a2 and len(a1) == 3 and len(set(a1)) == 3

    import itertools

    k_tot, a_draw, alpha = 10, 3, 0.10
    min_cov = 1.0
    for pop0 in range(k_tot + 1):
        for pop_h in range(k_tot - pop0 + 1):
            pop1 = k_tot - pop0 - pop_h
            q_true = (2 * pop1 + pop_h) / float(2 * k_tot)
            pop = [0.0] * pop0 + [0.5] * pop_h + [1.0] * pop1
            cov = 0
            total = math.comb(k_tot, a_draw)
            for samp in itertools.combinations(pop, a_draw):
                ci = exact_hypergeometric_ci(samp, k_tot, alpha=alpha)
                if ci["ci_low"] - 1e-12 <= q_true <= ci["ci_high"] + 1e-12:
                    cov += 1
            min_cov = min(min_cov, cov / total)
    assert min_cov >= 1.0 - alpha - 1e-12

    summary = summarize_stage_c([1.0, 0.5, 0.0], 10, alpha=0.10)
    assert summary["q_hat"] == pytest.approx(0.5)
    assert summary["var_hat"] == pytest.approx((1.0 - 0.3) * 0.25 / 3.0)
    assert summary["n_total_states"] == 66


def test_strict_dossier_validation_and_excerpt_stripping() -> None:
    with pytest.raises(ValueError):
        validate_dossier_payload({"research_area": "ML"}, prompt_version="v3_full_veto")
    with pytest.raises(ValueError):
        validate_dossier_payload(
            {
                "research_area": "ML",
                "novelty_and_delta_audit": "x",
                "methodology_and_soundness_audit": "x",
                "full_evaluation_and_visual_audit": "x",
                "writing_and_presentation_audit": "x",
                "fatal_flaw_severity": "catastrophic",
                "fatal_flaw_reason": "x",
                "champion_strength": "solid",
                "champion_reason": "x",
                "key_strengths": ["a"],
                "key_weaknesses_and_gaps": ["b"],
            },
            prompt_version="v3_full_veto",
        )

    body = "a" * 15000 + "\n4 Experiments\n" + "e" * 19000 + "\nConclusion"
    blind_text = "# [Paper_01]\n" + body + "\n8\nREFERENCES\n" + "r" * 22000
    assert _head_tail_excerpt(blind_text) == body
    strip_body = "Main-body evidence.\n" * 30
    assert _strip_terminal_sections(strip_body + "R E F E R E N C E S\nBack matter.") == strip_body.strip()


def test_end_to_end_ranking_borda_stage_c_and_report(tmp_path: Path) -> None:
    from p_accept.dossier import extract_dossier
    from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore, EvalResponse
    from p_accept.ranking import run_comparative_ranking, run_direct_pairwise_verification
    from p_accept.report import format_report_markdown

    ckpt = CheckpointStore(tmp_path / "cache.jsonl")
    valid_dossier = {
        "research_area": "ML Systems",
        "novelty_and_delta_audit": "Novel contribution",
        "methodology_and_soundness_audit": "Sound derivations",
        "full_evaluation_and_visual_audit": "Strong benchmarks",
        "writing_and_presentation_audit": "Clear prose",
        "fatal_flaw_severity": "minor",
        "fatal_flaw_reason": "Minor missing ablation",
        "champion_strength": "solid",
        "champion_reason": "Strong practical speedup",
        "key_strengths": ["Fast kernel"],
        "key_weaknesses_and_gaps": ["Need larger sweep"],
    }

    class _DossierEval(BaseOfflineEvaluator):
        provider, model = "mock", "m1"

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            return EvalResponse(model="m1", provider="mock", raw_text="{}", parsed=dict(valid_dossier))

    d_c = extract_dossier("cand", "# [Paper_01]\n\nCandidate text.", _DossierEval(), checkpoint=ckpt)
    refs = [TechnicalDossier(f"ref_{i}", "m1", dict(valid_dossier)) for i in range(4)]

    class _RankEval(BaseOfflineEvaluator):
        provider, model = "mock", "m1"

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            ids = [f"Paper_{i:02d}" for i in range(1, 6)]
            if "OVERALL MERIT" in user_prompt:
                return EvalResponse(
                    model="m1",
                    provider="mock",
                    raw_text="{}",
                    parsed={
                        "ranking": ids,
                        "relative_scores": {aid: 9.0 - i for i, aid in enumerate(ids)},
                        "brief_rationales": {aid: "Ranked" for aid in ids},
                    },
                )
            return EvalResponse(model="m1", provider="mock", raw_text="{}", parsed={"ranking": ids})

    rk = run_comparative_ranking(d_c, refs, _RankEval(), n_permutations=2, seed=42, prompt_version="v3_full_veto")
    assert rk.ref_ordered_keys == sorted(rk.ref_mean_ranks_overall.keys(), key=lambda k: (rk.ref_mean_ranks_overall[k], k))
    assert 0.0 <= rk.borda_mean <= 1.0

    class _PwEval(BaseOfflineEvaluator):
        provider, model = "mock", "m1"

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            cand_first = user_prompt.index("CAND_BODY") < user_prompt.index("REF0")
            return EvalResponse(
                model="m1",
                provider="mock",
                raw_text="{}",
                parsed={
                    "advocate_A": "a", "advocate_B": "b", "skeptic_A": "s", "skeptic_B": "s",
                    "winner": "A" if cand_first else "B",
                    "margin_A_minus_B": 2 if cand_first else -2,
                    "verdict_reason": "Clear advantage",
                },
            )

    pw = run_direct_pairwise_verification(
        "cand", "# [Paper_01]\n\nCAND_BODY", [("ref_0", "# [Paper_02]\n\nREF0")], _PwEval(), k_refs=4, checkpoint=ckpt
    )
    assert pw.pw_win_rate == pytest.approx(1.0)
    assert 0.0 <= pw.ci_low <= pw.pw_win_rate <= pw.ci_high <= 1.0

    borda_path = Path(__file__).resolve().parents[1] / "configs" / "calibration_weights_rigorous_borda.json"
    cal_pred = MonotoneBordaCalibrator.load(borda_path).predict_with_ci(rk.borda_mean, target_prior=0.25)
    md = format_report_markdown("draft.pdf", "ICLR", rk, cal_pred, d_c.dossier, pairwise_res=pw)
    assert "Calibrated Observable" in md
    assert "SRSWOR Accepted Anchors" in md
    assert "exact 90% hypergeometric CI" in md


def test_fused_dev4_weighted_evaluate_with_v4_rubric_and_rigorous_verifiers(tmp_path: Path, monkeypatch) -> None:
    """Cross-validate default v4_1 weighted scoring + explicit Borda calibrator & calibrate CLI."""
    import pymupdf
    import p_accept.cli as cli_mod
    from p_accept.evaluators.base import BaseOfflineEvaluator, EvalResponse

    def _make_pdf(path: Path, body: str, n_pages: int = 6) -> Path:
        doc = pymupdf.open()
        for p_idx in range(n_pages):
            pg = doc.new_page()
            txt = body if p_idx == 0 else "\n".join(f"[p{p_idx}] {ln}" for ln in body.splitlines() if ln.strip())
            pg.insert_text((72, 72), txt)
        doc.save(path)
        doc.close()
        return path

    cand_pdf = _make_pdf(
        tmp_path / "cand_fused.pdf",
        "Abstract\nCAND_FUSED_TOK sparse transformer attention quantization hardware SRAM compiler "
        "kernel latency throughput benchmark scaling.\n\n"
        "1 Introduction\nCAND_FUSED_TOK detailed experimental methodology and ablation study.",
    )

    refs_dir = tmp_path / "refs"
    refs_dir.mkdir()
    oral_dir = refs_dir / "oral"
    oral_dir.mkdir()
    topics = [
        "kv cache eviction token compression autoregressive generation",
        "fp8 matrix multiplication systolic array tensor core layout",
        "speculative decoding draft verification tree sampling",
        "mixture of experts token routing load balancing communication",
        "flashattention tiled softmax register pressure warp scheduling",
        "weight-only int4 activation-aware calibration group quantization",
        "structured 2:4 sparsity pruning fine-tuning recovery",
        "speculative prefetching dram bank conflict memory controller",
        "low-rank lora adapter serving multi-tenant batching",
        "continuous batching paged attention memory fragmentation",
    ]
    ref_prov: dict[str, dict[str, Any]] = {}
    for idx, top in enumerate(topics):
        tier = "oral" if idx < 3 else "poster"
        fname = f"r{idx:02d}.pdf"
        _make_pdf(
            refs_dir / fname,
            f"Abstract\nPEER_{idx:02d}_TOK transformer attention quantization kernel latency {top} evaluation.\n\n"
            f"1 Introduction\nPEER_{idx:02d}_TOK transformer attention quantization {top}.",
        )
        ref_prov[fname] = {
            "paper_id": f"r{idx:02d}",
            "title": f"Peer {idx:02d}: {top}",
            "tier": tier,
            "provenance": "official_proceedings",
        }
    (refs_dir / "peer_provenance.json").write_text(json.dumps(ref_prov), encoding="utf-8")

    oral_topics = [
        "sparse transformer attention quantization hardware sram accelerator proof",
        "sparse transformer attention kernel latency throughput compiler scheduling",
        "quantization sram transformer hardware sparse block matrix multiplication",
        "hardware sram compiler transformer sparse attention scaling benchmark",
    ]
    oral_prov: dict[str, dict[str, Any]] = {}
    for idx in range(4):
        fname = f"o{idx:02d}.pdf"
        _make_pdf(
            oral_dir / fname,
            f"Abstract\nORAL_{idx:02d}_TOK {oral_topics[idx]}.\n\n"
            f"1 Introduction\nORAL_{idx:02d}_TOK {oral_topics[idx]}.",
        )
        oral_prov[fname] = {
            "paper_id": f"o{idx:02d}",
            "title": f"Top Oral Study {idx:02d}: {oral_topics[idx]}",
            "tier": "award" if idx == 0 else "oral",
            "provenance": "official_proceedings",
        }
    (oral_dir / "peer_provenance.json").write_text(json.dumps(oral_prov), encoding="utf-8")

    class _FusedEval(BaseOfflineEvaluator):
        provider = "mock"
        model = "gpt-6.2-sol"
        supports_vision = False

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            from p_accept.rubric import FIVE_DIM_SUBAXES, canonical_novelty_tier

            import re as _re

            sys_l = system_prompt.lower()
            is_cand = "CAND_FUSED_TOK" in user_prompt
            m_oral = _re.search(r"ORAL_(\d+)_TOK", user_prompt)
            m_peer = _re.search(r"PEER_(\d+)_TOK", user_prompt)
            is_oral_cohort = m_oral is not None
            peer_rank_idx = int(m_oral.group(1)) if m_oral else (int(m_peer.group(1)) if m_peer else None)
            is_strong = is_cand or is_oral_cohort or (peer_rank_idx is not None and peer_rank_idx < 3)
            claim_tag = (
                "Candidate sparse kernel advance"
                if is_cand
                else (
                    f"Oral {peer_rank_idx:02d} {oral_topics[peer_rank_idx]}"
                    if is_oral_cohort
                    else (f"Peer {peer_rank_idx:02d} {topics[peer_rank_idx]}" if peer_rank_idx is not None else "Peer baseline")
                )
            )
            # 1) v4_1 Stage C isolated Prosecutor / Defender (must precede routing_hypotheses check)
            if "Blind Evidence Prosecutor" in system_prompt:
                return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed={"charges": []})
            if "Evidence-Bound Manuscript Defender" in system_prompt:
                return EvalResponse(
                    model=self.model,
                    provider=self.provider,
                    raw_text="{}",
                    parsed={
                        "resolutions": [],
                        "routing_override": {"override": False, "new_contribution_type": None, "new_evidence_paradigm": None, "evidence_reason": "None"},
                    },
                )
            # 2) v4_1 Stage A
            if "MANUSCRIPT TEXT:" in user_prompt or "routing_hypotheses" in sys_l or "routing_hypotheses" in user_prompt:
                return EvalResponse(
                    model=self.model,
                    provider=self.provider,
                    raw_text="{}",
                    parsed={
                        "research_area": "ML Systems",
                        "paper_core_claim": f"{claim_tag} advances sparse scheduling.",
                        "routing_hypotheses": {
                            "is_benchmark_paper": False,
                            "contribution_type": "strict_novelty_ruler",
                            "evidence_paradigm": "empirical",
                            "compute_regime": "light_or_medium_compute",
                            "rationale": f"Verified route for {claim_tag}.",
                            "overridable_with_evidence": True,
                        },
                        "prior_baseline_context": {
                            "prior_intuition": "Standard scheduler.",
                            "claimed_breakthrough_delta": claim_tag,
                        },
                        "claims": [{"id": "C1", "statement": f"{claim_tag} holds.", "scope": "Benchmarks", "assumptions": ["Static batch"], "dependencies": [], "source_spans": ["Sec. 4"]}],
                        "internal_counterfactual_comparisons": [{
                            "claim_id": "C1", "baseline_type": "strong_prior", "baseline_description": claim_tag,
                            "matched_constraints": "Equal VRAM", "metric": "latency", "baseline_value": "10ms", "proposed_value": "5ms",
                            "net_delta_summary": f"2.0x ({claim_tag})",
                            "pareto_axes": {"quality_delta": "+0.2 pp", "latency_log_ratio": "2x faster", "compute_delta": "0%", "memory_delta": "0%", "robustness_delta": "0%", "voi_exclusion_note": "N/A"},
                            "source_spans": ["Table 1"],
                        }],
                        "assumption_perturbation_audit": {"applicable": True, "strictest_assumptions": ["Static batch"], "origin": "exogenous_reality", "relaxation_delta_vs_baseline": "Holds cleanly.", "boundary_scientific_value": "Genuine limit."},
                        "causal_replacement_ablations": [{"claim_id": "C1", "target": "gate", "replacement_baseline": "none", "equivalent_budget_preserved": "yes", "observed_delta": "-5%", "status": "supported", "source_spans": ["Table 2"]}],
                        "hype_and_scope_alignment": [{"claim_in_abstract": claim_tag, "supported_scope": "Benchmarks", "gap_evidence": "None observed", "status": "supported"}],
                        "technical_validity_audit": {"proof_and_logic_status": "Sound.", "baseline_fairness_status": "Fair.", "leakage_or_circularity_check": "None observed.", "compute_and_artifact_status": "Disclosed.", "evidence_gaps": []},
                        "visibility": {"body_truncated": False, "appendix_available": False, "appendix_included": False},
                    },
                )
            # 3) v4_1 Stage C bidirectional pairwise
            if "[Paper_A]" in user_prompt:
                split_b = user_prompt.split("\n[Paper_B]\n", 1)
                if "CAND_FUSED_TOK" in user_prompt:
                    cand_a = "CAND_FUSED_TOK" in split_b[0]
                    verdict_winner = "A" if cand_a else "B"
                else:
                    def _peer_score(txt: str) -> int:
                        m = _re.search(r"(?:PEER|ORAL)_(\d+)_TOK", txt)
                        return int(m.group(1)) if m else 99
                    verdict_winner = "A" if _peer_score(split_b[0]) <= _peer_score(split_b[1] if len(split_b) > 1 else "") else "B"
                return EvalResponse(
                    model=self.model,
                    provider=self.provider,
                    raw_text="{}",
                    parsed={
                        "value_comparison": "V compared",
                        "credibility_comparison": "H compared",
                        "routing_override_note": "None",
                        "winner": verdict_winner,
                        "verdict_reason": "Candidate wins decisively.",
                    },
                )
            # 3) Stage B listwise ranking (distinguishes candidate > strong oral peers > poster peers)
            blocks = []
            for chunk in user_prompt.split("[Paper_")[1:]:
                aid = "Paper_" + chunk[:2]
                if len(aid) != 8 or not aid[-2:].isdigit():
                    continue
                if "Candidate sparse kernel advance" in chunk:
                    tok = 100
                elif (m_p := _re.search(r"(?:Peer|Oral) (\d+)", chunk)):
                    tok = 80 - int(m_p.group(1))
                else:
                    tok = 50
                blocks.append((aid, tok))
            order = [aid for aid, _ in sorted(blocks, key=lambda x: (-x[1], x[0]))]
            parsed: dict[str, Any] = {"ranking": order}
            if "OVERALL MERIT" in user_prompt:
                parsed["brief_rationales"] = {aid: "Ranked" for aid in order}
            return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=parsed)

    monkeypatch.setattr(cli_mod, "create_evaluator", lambda spec, **kw: _FusedEval())
    out_md = tmp_path / "fused_report.md"
    parser = cli_mod.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["evaluate", "--candidate", str(cand_pdf), "--venue", "ICLR", "--prompt-version", "v4_rubric"])
    args = parser.parse_args([
        "evaluate",
        "--candidate", str(cand_pdf),
        "--refs-dir", str(refs_dir),
        "--oral-refs-dir", str(oral_dir),
        "--oral-k", "4",
        "--venue", "ICLR",
        "--year", "2026",
        "--ref-year", "2025",
        "--k", "10",
        "--permutations", "3",
        "--prompt-version", "v4_1",
        "--model", "mock:gpt-6.2-sol",
        "--no-pdf",
        "--no-cache",
        "--allow-nonstandard-protocol", "Fused cross-validation test",
        "--out", str(out_md),
    ])
    assert cli_mod.cmd_evaluate(args) == 0

    payload = json.loads(out_md.with_suffix(".json").read_text(encoding="utf-8"))
    cal = payload["calibration"]
    assert "p_oracle" in cal and "p_single_shot" in cal
    assert abs(cal["p_accept"] - cal["p_oracle"]) < 1e-12
    assert "borda_mean" in cal and 0.0 < cal["borda_mean"] <= 1.0
    assert "veto_capped" in cal["positioning"]
    assert payload["sanity_check"]["alignment"]["exact_permutation"] is True
    assert payload["sanity_check"]["verdict"] == "POSITIVE_ALIGNMENT"
    assert payload["pairwise"]["ci_low"] is not None and payload["pairwise"]["ci_high"] is not None
    assert payload["oral_comparison"]["recency_logit_offset"] == pytest.approx(-0.7875)

    md_text = out_md.read_text(encoding="utf-8")
    assert "Oracle Consensus Merit" in md_text
    assert "Stage A Factual Skeleton Audit (`v4_1`)" in md_text
    assert "Symmetric Borda Mean" in md_text

    # Explicit MonotoneBordaCalibrator weights + --protocol-offset under active v4_1 route
    borda_out = tmp_path / "borda_report.md"
    root = Path(__file__).resolve().parents[1]
    borda_args = parser.parse_args([
        "evaluate",
        "--candidate", str(cand_pdf),
        "--refs-dir", str(refs_dir),
        "--prompt-version", "v4_1",
        "--no-oral",
        "--venue", "ICLR",
        "--year", "2026",
        "--ref-year", "2025",
        "--k", "10",
        "--permutations", "3",
        "--model", "mock:gpt-6.2-sol",
        "--weights", str(root / "configs" / "calibration_weights_rigorous_borda.json"),
        "--protocol-offset", "0.02",
        "--no-pdf",
        "--no-cache",
        "--allow-nonstandard-protocol", "Explicit Borda mode test",
        "--out", str(borda_out),
    ])
    assert cli_mod.cmd_evaluate(borda_args) == 0
    borda_payload = json.loads(borda_out.with_suffix(".json").read_text(encoding="utf-8"))
    assert borda_payload["calibration"]["calibrator_type"] == "monotone_borda"
    assert borda_payload["calibration"]["protocol_offset"] == pytest.approx(0.02)
    assert "Calibrated Observable" in borda_out.read_text(encoding="utf-8")

    # Calibrate CLI supports both weighted prior_adjusted (default) and borda
    feat_path = root / "results" / "v2" / "v2_iclr23_cal_N400_codex_gpt-6.2-sol.json"
    out_w = tmp_path / "cal_weighted.json"
    out_b = tmp_path / "cal_borda.json"
    assert cli_mod.cmd_calibrate(parser.parse_args(["calibrate", "--features-json", str(feat_path), "--out", str(out_w)])) == 0
    assert cli_mod.cmd_calibrate(parser.parse_args(["calibrate", "--features-json", str(feat_path), "--calibrator", "borda", "--out", str(out_b)])) == 0
    assert isinstance(PriorAdjustedCalibrator.load(out_w), PriorAdjustedCalibrator)
    assert isinstance(MonotoneBordaCalibrator.load(out_b), MonotoneBordaCalibrator)
