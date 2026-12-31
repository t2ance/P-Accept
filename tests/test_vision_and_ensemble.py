"""Tests for multimodal evaluator vision support, honest vision reporting, and full ensemble propagation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pymupdf
import pytest
from openai import BadRequestError

from p_accept.cli import main
from p_accept.dossier import TechnicalDossier, aggregate_stage_a_veto_and_champion, extract_dossier
from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore, EvalResponse
from p_accept.evaluators.cli_adapters import ClaudeCLIOfflineEvaluator, CodexCLIOfflineEvaluator
from p_accept.evaluators.openai_compat import OpenAICompatOfflineEvaluator
from p_accept.ranking import (
    ComparativeRankResult,
    DirectPairwiseResult,
    aggregate_pairwise_results,
    aggregate_rank_results,
)


def _make_pdf(path: Path, text: str, n_pages: int = 5) -> Path:
    doc = pymupdf.open()
    for i in range(n_pages):
        pg = doc.new_page()
        pg.insert_text((72, 72), f"Page {i + 1} section {i + 1}\n{text} detail_{i}")
    doc.save(str(path))
    doc.close()
    return path


def _make_dummy_image(path: Path, payload: bytes = b"\xff\xd8\xff\xe0dummyjpeg") -> Path:
    path.write_bytes(payload)
    return path


def test_openai_compat_encodes_images_and_falls_back_when_unsupported(tmp_path: Path) -> None:
    img_jpg = _make_dummy_image(tmp_path / "m1.jpg")
    img_png = _make_dummy_image(tmp_path / "m2.png", b"\x89PNG\r\n\x1a\ndummypng")

    ev = OpenAICompatOfflineEvaluator(model="gpt-4.1-mini", provider="openai", api_key="test-key")
    assert ev.supports_vision is True

    captured_kwargs: list[dict] = []

    def _ok_create(**kwargs):
        captured_kwargs.append(kwargs)
        msg = SimpleNamespace(content='{"ok": true}')
        choice = SimpleNamespace(message=msg)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
        return SimpleNamespace(choices=[choice], usage=usage)

    ev._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_ok_create)))
    resp = ev.complete_json("sys", "usr", image_paths=[img_jpg, img_png])
    assert resp.parsed == {"ok": True}
    assert resp.metadata["vision_used"] is True
    user_msg = captured_kwargs[0]["messages"][1]["content"]
    assert isinstance(user_msg, list)
    assert user_msg[0] == {"type": "text", "text": "usr"}
    assert user_msg[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert user_msg[2]["image_url"]["url"].startswith("data:image/png;base64,")

    # Now simulate a text-only OpenAI-compatible backend rejecting image_url
    ev2 = OpenAICompatOfflineEvaluator(model="deepseek-chat", provider="deepseek", api_key="test-key")
    calls: list[dict] = []

    def _fallback_create(**kwargs):
        calls.append(kwargs)
        if isinstance(kwargs["messages"][1]["content"], list):
            message = "image_url content type is not supported by this model"
            response = httpx.Response(400, request=httpx.Request("POST", "https://example.invalid"))
            raise BadRequestError(message, response=response, body={"message": message})
        msg = SimpleNamespace(content='{"ok": "text_only"}')
        choice = SimpleNamespace(message=msg)
        usage = SimpleNamespace(prompt_tokens=8, completion_tokens=4)
        return SimpleNamespace(choices=[choice], usage=usage)

    ev2._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=_fallback_create)))
    resp2 = ev2.complete_json("sys", "usr", image_paths=[img_jpg], retries=2)
    assert resp2.parsed == {"ok": "text_only"}
    assert resp2.metadata["vision_used"] is False
    assert ev2.supports_vision is False
    assert len(calls) == 2
    assert isinstance(calls[1]["messages"][1]["content"], str)


def test_cli_adapter_vision_capabilities() -> None:
    assert CodexCLIOfflineEvaluator(model="gpt-6.2-sol").supports_vision is True
    assert ClaudeCLIOfflineEvaluator(model="default").supports_vision is False


def test_extract_dossier_respects_supports_vision_and_runtime_fallback(tmp_path: Path) -> None:
    img = _make_dummy_image(tmp_path / "page_m1.jpg")
    ckpt = CheckpointStore(tmp_path / "ckpt.jsonl")

    class _TextOnlyEval(BaseOfflineEvaluator):
        provider = "claude-cli"
        model = "default"
        supports_vision = False

        def __init__(self) -> None:
            self.seen_images: list = []
            self.seen_prompts: list[str] = []

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            self.seen_images.append(kwargs.get("image_paths"))
            self.seen_prompts.append(user_prompt)
            return EvalResponse(
                model=self.model,
                provider=self.provider,
                raw_text="{}",
                parsed={
                    "research_area": "ML",
                    "novelty_and_delta_audit": "Novel",
                    "methodology_and_soundness_audit": "Sound",
                    "full_evaluation_and_visual_audit": "Solid",
                    "writing_and_presentation_audit": "Clear",
                    "fatal_flaw_severity": "none",
                    "fatal_flaw_reason": "None",
                    "champion_strength": "solid",
                    "champion_reason": "Good",
                    "key_strengths": ["A"],
                    "key_weaknesses_and_gaps": ["B"],
                },
            )

    ev = _TextOnlyEval()
    td = extract_dossier(
        "p1",
        "# [Paper_01]\n\n## Abstract\nSome abstract.\n\n## Main Body\nSome body.",
        ev,
        checkpoint=ckpt,
        prompt_version="v3_full_veto",
        image_paths=[img],
    )
    assert ev.seen_images == [None]
    assert "attached blind-masked interior page images" not in ev.seen_prompts[0]
    assert td.vision_used is False

    # Runtime fallback evaluator (starts supports_vision=True, returns vision_used=False)
    class _FallbackEval(_TextOnlyEval):
        provider = "deepseek"
        model = "deepseek-chat"
        supports_vision = True

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            resp = super().complete_json(system_prompt, user_prompt, **kwargs)
            self.supports_vision = False
            resp.metadata["vision_used"] = False
            return resp

    ev_fb = _FallbackEval()
    td_fb = extract_dossier(
        "p2",
        "# [Paper_02]\n\n## Abstract\nAnother abstract.\n\n## Main Body\nAnother body.",
        ev_fb,
        checkpoint=ckpt,
        prompt_version="v3_full_veto",
        image_paths=[img],
    )
    assert td_fb.vision_used is False


def test_ensemble_aggregation_helpers() -> None:
    d1 = TechnicalDossier("cand", "m1", {"fatal_flaw_severity": "major", "champion_strength": "weak"})
    d2 = TechnicalDossier("cand", "m2", {"fatal_flaw_severity": "none", "champion_strength": "best_paper_caliber"})
    sev, champ = aggregate_stage_a_veto_and_champion([d1, d2])
    assert sev == "minor"
    assert champ == "solid"

    r1 = ComparativeRankResult(
        candidate_key="cand",
        model="p1:m1",
        k_refs=2,
        n_permutations=3,
        dim_percentiles={"overall": 0.9, "novelty": 0.8},
        dim_mean_ranks={"overall": 1.2, "novelty": 1.4},
        pl_theta_candidate=1.0,
        pl_margin=0.6,
        rel_score_candidate=8.0,
        rel_score_ref_mean=6.0,
        rel_score_ref_std=1.0,
        rel_score_z=2.0,
        perm_std_overall=0.05,
        per_perm_overall_pct=[0.9, 0.9, 0.9],
        ref_ordered_keys=["ref_a", "ref_b"],
        ref_mean_ranks_overall={"ref_a": 1.5, "ref_b": 2.5},
        champion_delta=0.4,
        veto_delta=0.2,
        total_prompt_tokens=100,
        total_completion_tokens=20,
        total_latency_s=1.0,
    )
    r2 = ComparativeRankResult(
        candidate_key="cand",
        model="p2:m2",
        k_refs=2,
        n_permutations=3,
        dim_percentiles={"overall": 0.5, "novelty": 0.6},
        dim_mean_ranks={"overall": 2.0, "novelty": 1.8},
        pl_theta_candidate=0.2,
        pl_margin=0.2,
        rel_score_candidate=7.0,
        rel_score_ref_mean=6.0,
        rel_score_ref_std=1.0,
        rel_score_z=1.0,
        perm_std_overall=0.15,
        per_perm_overall_pct=[0.5, 0.5, 0.5],
        ref_ordered_keys=["ref_b", "ref_a"],
        ref_mean_ranks_overall={"ref_a": 2.8, "ref_b": 1.2},
        champion_delta=0.0,
        veto_delta=0.0,
        total_prompt_tokens=150,
        total_completion_tokens=30,
        total_latency_s=2.0,
    )
    agg_r = aggregate_rank_results([r1, r2])
    assert agg_r.model == "p1:m1 + p2:m2"
    assert agg_r.dim_percentiles["overall"] == pytest.approx(0.7)
    assert agg_r.dim_mean_ranks["overall"] == pytest.approx(1.6)
    assert agg_r.ref_ordered_keys == ["ref_b", "ref_a"]
    assert agg_r.total_prompt_tokens == 250

    pw1 = DirectPairwiseResult(
        candidate_key="cand",
        model="p1:m1",
        n_anchors=2,
        pw_win_rate=1.0,
        pw_margin_mean=2.0,
        anchor_keys=["ref_a", "ref_b"],
        anchor_details=[
            {
                "ref_key": "ref_a",
                "bidirectional": True,
                "cand_won": True,
                "outcome": "WIN",
                "position_consistent": True,
                "cand_margin": 2.0,
                "margin_cand_first": 2.0,
                "margin_ref_first": 2.0,
            },
            {
                "ref_key": "ref_b",
                "bidirectional": True,
                "cand_won": True,
                "outcome": "WIN",
                "position_consistent": True,
                "cand_margin": 2.0,
                "margin_cand_first": 2.0,
                "margin_ref_first": 2.0,
            },
        ],
    )
    pw2 = DirectPairwiseResult(
        candidate_key="cand",
        model="p2:m2",
        n_anchors=2,
        pw_win_rate=0.5,
        pw_margin_mean=0.0,
        anchor_keys=["ref_a", "ref_b"],
        anchor_details=[
            {
                "ref_key": "ref_a",
                "bidirectional": True,
                "cand_won": True,
                "outcome": "WIN",
                "position_consistent": True,
                "cand_margin": 1.0,
                "margin_cand_first": 1.0,
                "margin_ref_first": 1.0,
            },
            {
                "ref_key": "ref_b",
                "bidirectional": True,
                "cand_won": False,
                "outcome": "LOSS",
                "position_consistent": True,
                "cand_margin": -1.0,
                "margin_cand_first": -1.0,
                "margin_ref_first": -1.0,
            },
        ],
    )
    agg_pw = aggregate_pairwise_results([pw1, pw2])
    assert agg_pw.model == "p1:m1 + p2:m2"
    assert agg_pw.pw_win_rate == pytest.approx(0.75)
    assert agg_pw.pw_margin_mean == pytest.approx(1.0)
    assert agg_pw.anchor_details[0]["outcome"] == "WIN"
    assert agg_pw.anchor_details[1]["outcome"] == "TIE"
    assert agg_pw.anchor_details[1]["cand_margin"] == pytest.approx(0.5)


class _ScriptedEnsembleEval(BaseOfflineEvaluator):
    """Deterministic fake offline evaluator recording vision & call stages."""

    def __init__(
        self,
        provider: str,
        model: str,
        *,
        supports_vision: bool,
        cand_wins: bool,
        cand_rank: int | None = None,
        flaw_severity: str = "none",
        champion_strength: str = "best_paper_caliber",
    ) -> None:
        self.provider = provider
        self.model = model
        self.supports_vision = supports_vision
        self.cand_wins = cand_wins
        self.cand_rank = cand_rank
        self.flaw_severity = flaw_severity
        self.champion_strength = champion_strength
        self.stage_a_images: list[list | None] = []
        self.pairwise_calls: int = 0

    def complete_json(self, system_prompt, user_prompt, **kwargs):
        # Legacy Stage A dossier extraction (must precede MANUSCRIPT TEXT check)
        if "Forensic Technical Audit" in system_prompt or "Forensic Technical Audit" in user_prompt:
            self.stage_a_images.append(kwargs.get("image_paths"))
            is_cand = "UNIQUE_CANDIDATE_MARKER" in user_prompt
            return EvalResponse(
                model=self.model,
                provider=self.provider,
                raw_text="{}",
                parsed={
                    "research_area": "ML Systems",
                    "novelty_and_delta_audit": "Strong breakthrough" if is_cand else "Incremental",
                    "methodology_and_soundness_audit": "Formal guarantees" if is_cand else "Standard",
                    "full_evaluation_and_visual_audit": "Strong empirical tables",
                    "writing_and_presentation_audit": "Clear exposition",
                    "fatal_flaw_severity": self.flaw_severity if is_cand else "none",
                    "fatal_flaw_reason": "Major flaw" if (is_cand and self.flaw_severity != "none") else "None",
                    "champion_strength": self.champion_strength if is_cand else "solid",
                    "champion_reason": "Clear verdict",
                    "key_strengths": ["S1"],
                    "key_weaknesses_and_gaps": ["W1"],
                },
                metadata={"vision_used": bool(kwargs.get("image_paths"))},
            )

        # Stage C isolated Prosecutor / Defender (must precede routing_hypotheses check)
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

        # Stage A dossier extraction (v4_1)
        if "MANUSCRIPT TEXT:" in user_prompt or "routing_hypotheses" in user_prompt:
            import re

            self.stage_a_images.append(kwargs.get("image_paths"))
            is_cand = "UNIQUE_CANDIDATE_MARKER" in user_prompt
            m_peer = re.search(r"(?:PeerStudy|OralStudy)(\d+)", user_prompt)
            peer_idx = int(m_peer.group(1)) if m_peer else 9
            tag = "Strong breakthrough" if is_cand else f"Incremental {peer_idx:02d}"
            gaps = (
                [{"claim_id": "C1", "status": "contradicted", "causal_path": "Secondary math slip.", "detail": "Secondary slip.", "source_spans": ["App. A"]}]
                if (is_cand and self.flaw_severity == "major")
                else []
            )
            return EvalResponse(
                model=self.model,
                provider=self.provider,
                raw_text="{}",
                parsed={
                    "research_area": "ML Systems",
                    "paper_core_claim": f"{tag} scheduling.",
                    "routing_hypotheses": {
                        "is_benchmark_paper": False,
                        "contribution_type": "strict_novelty_ruler",
                        "evidence_paradigm": "empirical",
                        "compute_regime": "light_or_medium_compute",
                        "rationale": "Factual route.",
                        "overridable_with_evidence": True,
                    },
                    "prior_baseline_context": {
                        "prior_intuition": "Standard scheduler.",
                        "claimed_breakthrough_delta": tag,
                    },
                    "claims": [{"id": "C1", "statement": f"{tag} result.", "scope": "Benchmarks", "assumptions": ["Static batch"], "dependencies": [], "source_spans": ["Sec. 4"]}],
                    "internal_counterfactual_comparisons": [{
                        "claim_id": "C1", "baseline_type": "strong_prior", "baseline_description": tag,
                        "matched_constraints": "Equal VRAM", "metric": "latency", "baseline_value": "10ms", "proposed_value": "5ms",
                        "net_delta_summary": tag,
                        "pareto_axes": {"quality_delta": "+0.2 pp", "latency_log_ratio": "2x faster", "compute_delta": "0%", "memory_delta": "0%", "robustness_delta": "0%", "voi_exclusion_note": "N/A"},
                        "source_spans": ["Table 1"],
                    }],
                    "assumption_perturbation_audit": {"applicable": True, "strictest_assumptions": ["Static batch"], "origin": "exogenous_reality", "relaxation_delta_vs_baseline": "Holds cleanly.", "boundary_scientific_value": "Genuine limit."},
                    "causal_replacement_ablations": [{"claim_id": "C1", "target": "gate", "replacement_baseline": "none", "equivalent_budget_preserved": "yes", "observed_delta": "-5%", "status": "supported", "source_spans": ["Table 2"]}],
                    "hype_and_scope_alignment": [{"claim_in_abstract": tag, "supported_scope": "Benchmarks", "gap_evidence": "None observed", "status": "supported"}],
                    "technical_validity_audit": {"proof_and_logic_status": "Sound.", "baseline_fairness_status": "Fair.", "leakage_or_circularity_check": "None observed.", "compute_and_artifact_status": "Disclosed.", "evidence_gaps": gaps},
                    "visibility": {"body_truncated": False, "appendix_available": False, "appendix_included": False},
                },
                metadata={"vision_used": bool(kwargs.get("image_paths"))},
            )

        # Stage C pairwise verification (v4_1 binary Judge)
        if "[Paper_A]" in user_prompt:
            self.pairwise_calls += 1
            split_b = user_prompt.split("\n[Paper_B]\n", 1)
            if "UNIQUE_CANDIDATE_MARKER" in user_prompt:
                cand_in_a = "UNIQUE_CANDIDATE_MARKER" in split_b[0]
                winner = ("A" if cand_in_a else "B") if self.cand_wins else ("B" if cand_in_a else "A")
            else:
                import re

                m_a = re.search(r"Incremental (\d+)", split_b[0])
                m_b = re.search(r"Incremental (\d+)", split_b[1] if len(split_b) > 1 else "")
                winner = "A" if (int(m_a.group(1)) if m_a else 99) <= (int(m_b.group(1)) if m_b else 99) else "B"
            return EvalResponse(
                model=self.model,
                provider=self.provider,
                raw_text="{}",
                parsed={
                    "value_comparison": "V compared",
                    "credibility_comparison": "H compared",
                    "routing_override_note": "None",
                    "winner": winner,
                    "verdict_reason": "Clear comparison",
                },
            )

        # Stage B ranking (overall or aspect fork)
        import re

        blocks = re.findall(r"### \[(Paper_\d+)\](.*?)(?=### \[Paper_|\Z)", user_prompt, flags=re.S)
        peers: list[tuple[int, str]] = []
        cand_id = None
        for aid, body in blocks:
            if "Strong breakthrough" in body:
                cand_id = aid
            else:
                m_idx = re.search(r"Incremental (\d+)", body)
                peers.append((int(m_idx.group(1)) if m_idx else 99, aid))
        ordered_ids = [aid for _, aid in sorted(peers)]
        if cand_id:
            if self.cand_rank is not None:
                pos = max(0, min(len(ordered_ids), int(self.cand_rank)))
                ranked = [*ordered_ids[:pos], cand_id, *ordered_ids[pos:]]
            else:
                ranked = [cand_id, *ordered_ids] if self.cand_wins else [*ordered_ids, cand_id]
        else:
            ranked = ordered_ids
        if not ranked:
            ranked = list(dict.fromkeys(re.findall(r"Paper_\d+", user_prompt)))

        parsed: dict[str, Any] = {"ranking": ranked}
        if "OVERALL MERIT" in user_prompt and cand_id:
            parsed["brief_rationales"] = {cand_id: "Top paper"}
        return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=parsed)


def test_vision_cache_tracks_ordered_image_contents_across_blind_slots(tmp_path: Path) -> None:
    ev = _ScriptedEnsembleEval("test", "vision", supports_vision=True, cand_wins=True)
    cache = tmp_path / "cache.jsonl"
    first = _make_dummy_image(tmp_path / "page_m1.jpg", b"chart-A")
    second = _make_dummy_image(tmp_path / "page_m2.jpg", b"chart-B")

    def review(slot: str, images: list[Path]) -> None:
        result = extract_dossier(
            "draft",
            f"# [{slot}]\n\nSame text.",
            ev,
            checkpoint=CheckpointStore(cache),
            prompt_version="v3_full_veto",
            image_paths=images,
        )
        assert result.vision_used

    review("Paper_01", [first, second])
    moved = _make_dummy_image(tmp_path / "another.jpg", first.read_bytes())
    review("Paper_09", [moved, second])
    assert len(ev.stage_a_images) == 1  # Same evidence in a different anonymous slot.

    second.write_bytes(b"chart-C")
    review("Paper_09", [moved, second])
    assert len(ev.stage_a_images) == 2  # Only the figure changed, even its byte length is unchanged.
    review("Paper_09", [second, moved])
    assert len(ev.stage_a_images) == 3  # The order seen by the evaluator matters.


def test_vision_cache_ignores_legacy_image_counts_but_reuses_text(tmp_path: Path) -> None:
    import hashlib

    ev = _ScriptedEnsembleEval("test", "vision", supports_vision=True, cand_wins=True)
    cache = CheckpointStore(tmp_path / "cache.jsonl")
    text = "# [Manuscript]\n\nSame text."
    version = "v3_full_veto"
    text_sha = hashlib.sha256(text.encode()).hexdigest()[:16]
    for mode in ("vis1", "txt"):
        key = CheckpointStore.make_key("dossier_v2", version, mode, ev.provider, ev.model, text_sha)
        dossier = {
            "research_area": mode,
            "novelty_and_delta_audit": "Novel delta.",
            "methodology_and_soundness_audit": "Sound.",
            "full_evaluation_and_visual_audit": "Strong.",
            "writing_and_presentation_audit": "Clear.",
            "fatal_flaw_severity": "none",
            "fatal_flaw_reason": "None.",
            "champion_strength": "solid",
            "champion_reason": "Good.",
            "key_strengths": ["Fast"],
            "key_weaknesses_and_gaps": ["Minor"],
        }
        cache.put(key, {"dossier": dossier, "vision_used": mode != "txt"})

    img = _make_dummy_image(tmp_path / "page_m1.jpg")
    visual = extract_dossier("draft", text, ev, checkpoint=cache, prompt_version=version, image_paths=[img])
    assert visual.dossier["research_area"] == "ML Systems"
    text_only = extract_dossier("draft", text, ev, checkpoint=cache, prompt_version=version)
    assert text_only.dossier["research_area"] == "txt"
    assert ev.stage_a_images == [[img]]


def test_pipeline_and_stage2_propagate_ensemble_and_vision(tmp_path: Path, monkeypatch) -> None:
    import p_accept.cli as cli_mod
    import p_accept.oral as oral_mod

    cand_pdf = _make_pdf(
        tmp_path / "cand.pdf",
        "Abstract\nUNIQUE_CANDIDATE_MARKER sparse transformer attention quantization hardware SRAM compiler "
        "kernel latency throughput benchmark scaling.\n\n"
        "1 Introduction\nUNIQUE_CANDIDATE_MARKER detailed experimental methodology and ablation study.",
        n_pages=6,
    )
    distinct_topics = [
        "kv-cache eviction token compression autoregressive generation",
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
    refs_dir = tmp_path / "refs"
    refs_dir.mkdir()
    oral_dir = tmp_path / "oral"
    oral_dir.mkdir()
    for i in range(10):
        extra = distinct_topics[i]
        _make_pdf(
            refs_dir / f"ref_{i}.pdf",
            f"Abstract\nPeerStudy{i} transformer attention quantization {extra} evaluation results.\n\n"
            f"1 Introduction\nPeerStudy{i} experiments on {extra}.",
            n_pages=6,
        )
        _make_pdf(
            oral_dir / f"oral_{i}.pdf",
            f"Abstract\nOralStudy{i} transformer attention quantization {extra} breakthrough analysis.\n\n"
            f"1 Introduction\nOralStudy{i} experiments on {extra}.",
            n_pages=6,
        )

    # Write provenance for Stage 2 local directory so 3 are tagged award + 7 oral
    oral_prov = {
        f"oral_{i}.pdf": {
            "paper_id": f"oral_{i}",
            "title": f"Oral Paper {i}",
            "tier": "award" if i < 3 else "oral",
            "venue": "ICLR",
            "year": 2025,
        }
        for i in range(10)
    }
    (oral_dir / "peer_provenance.json").write_text(json.dumps(oral_prov), encoding="utf-8")

    eval_a = _ScriptedEnsembleEval(
        "codex-cli", "model-a", supports_vision=True, cand_wins=True, cand_rank=0, flaw_severity="major", champion_strength="weak"
    )
    eval_b = _ScriptedEnsembleEval(
        "claude-cli", "model-b", supports_vision=False, cand_wins=False, cand_rank=4, flaw_severity="none", champion_strength="best_paper_caliber"
    )
    registry = {
        "codex:model-a": eval_a,
        "claude:model-b": eval_b,
    }
    created = []

    def scripted_evaluator(spec, *, reasoning_effort=None):
        created.append((spec, reasoning_effort))
        return registry[spec]

    monkeypatch.setattr(cli_mod, "create_evaluator", scripted_evaluator)
    # Ensure Stage 2 runs offline with our local oral_dir
    monkeypatch.setattr(oral_mod, "MIN_PEER_PAGES", 4, raising=False)

    out_pdf = tmp_path / "report.pdf"
    rc = main(
        [
            "evaluate",
            "--candidate",
            str(cand_pdf),
            "--refs-dir",
            str(refs_dir),
            "--oral-refs-dir",
            str(oral_dir),
            "--venue",
            "ICLR",
            "--year",
            "2026",
            "--k",
            "10",
            "--permutations",
            "3",
            "--token-mode",
            "standard",
            "--model",
            "codex:model-a",
            "--ensemble-model",
            "claude:model-b",
            "--codex-reasoning-effort",
            "high",
            "--no-cache",
            "--no-pdf",
            "--workers",
            "1",
            "--out",
            str(out_pdf),
        ]
    )
    assert rc == 0
    assert created == [("codex:model-a", "high"), ("claude:model-b", None)]

    # 1. Vision sent ONLY to eval_a (supports_vision=True) and NOT to eval_b (supports_vision=False)
    assert all(imgs for imgs in eval_a.stage_a_images)
    assert all(imgs is None for imgs in eval_b.stage_a_images)

    # 2. Both models ran Stage C pairwise + triangle duels in BOTH Stage 1 and Stage 2 ((6 + 2) each per stage = 16 total)
    assert eval_a.pairwise_calls == 16
    assert eval_b.pairwise_calls == 16

    payload = json.loads(out_pdf.with_suffix(".json").read_text(encoding="utf-8"))
    # Protocol receipt records vision=True since primary model actually used vision
    assert payload["protocol_audit"]["vision"] is True
    # Stage A veto/champion aggregated across both models ('major'+'weak' + 'none'+'best_paper_caliber' -> 'minor'+'solid')
    assert payload["calibration"]["positioning"]["veto_capped"] is False
    # Stage C pairwise merged across BOTH models: 1.0 win rate + 0.0 win rate -> 0.5
    assert payload["pairwise"]["model"] == "codex-cli:model-a + claude-cli:model-b"
    assert payload["pairwise"]["pw_win_rate"] == pytest.approx(0.5)
    assert payload["ranking"]["model"] == "codex-cli:model-a + claude-cli:model-b"
    assert payload["ranking"]["dim_percentiles"]["overall"] == pytest.approx(0.8)

    # Stage 2 also ran with BOTH ensemble models (not dropped to models_to_run[:1])
    oral_res = payload["oral_comparison"]
    assert oral_res["status"] == "scored"
    assert len(oral_res["ensemble_rankings"]) == 2
    assert oral_res["ranking"]["model"] == "codex-cli:model-a + claude-cli:model-b"
    assert oral_res["pairwise"]["model"] == "codex-cli:model-a + claude-cli:model-b"
    assert oral_res["overall_percentile"] == pytest.approx(0.8)

    # 3. Verify vision=False in protocol receipt when NO active model supports vision
    eval_c = _ScriptedEnsembleEval("claude-cli", "model-c", supports_vision=False, cand_wins=True)
    registry["claude:model-c"] = eval_c
    out_novis = tmp_path / "report_novis.pdf"
    rc2 = main(
        [
            "evaluate",
            "--candidate",
            str(cand_pdf),
            "--refs-dir",
            str(refs_dir),
            "--no-oral",
            "--venue",
            "ICLR",
            "--year",
            "2026",
            "--k",
            "10",
            "--permutations",
            "3",
            "--token-mode",
            "standard",
            "--model",
            "claude:model-c",
            "--no-cache",
            "--no-pdf",
            "--workers",
            "1",
            "--out",
            str(out_novis),
        ]
    )
    assert rc2 == 0
    payload2 = json.loads(out_novis.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload2["protocol_audit"]["vision"] is False


def _v41_sample_payload(tag: str = "Strong") -> dict:
    return {
        "research_area": "ML Systems",
        "paper_core_claim": f"{tag} scheduling.",
        "routing_hypotheses": {
            "is_benchmark_paper": False,
            "contribution_type": "strict_novelty_ruler",
            "evidence_paradigm": "empirical",
            "compute_regime": "light_or_medium_compute",
            "rationale": "Factual route.",
            "overridable_with_evidence": True,
        },
        "prior_baseline_context": {"prior_intuition": "Standard.", "claimed_breakthrough_delta": tag},
        "claims": [{"id": "C1", "statement": tag, "scope": "Bench", "assumptions": [], "dependencies": [], "source_spans": ["S1"]}],
        "internal_counterfactual_comparisons": [{
            "claim_id": "C1", "baseline_type": "strong_prior", "baseline_description": "Prior",
            "matched_constraints": "Equal VRAM", "metric": "latency", "baseline_value": "10ms", "proposed_value": "5ms",
            "net_delta_summary": "2x faster", "pareto_axes": {}, "source_spans": ["T1"],
        }],
        "assumption_perturbation_audit": {
            "applicable": True, "strictest_assumptions": [], "origin": "exogenous_reality",
            "relaxation_delta_vs_baseline": "Holds.", "boundary_scientific_value": "Clear.",
        },
        "causal_replacement_ablations": [],
        "hype_and_scope_alignment": [],
        "technical_validity_audit": {
            "proof_and_logic_status": "Sound.", "baseline_fairness_status": "Fair.",
            "leakage_or_circularity_check": "None.", "compute_and_artifact_status": "Disclosed.",
            "evidence_gaps": [],
        },
        "visibility": {"body_truncated": False, "appendix_available": False, "appendix_included": False},
    }


def _ruler_sample_payload(tag: str = "Strong") -> dict:
    return {
        "research_area": "ML Systems",
        "paper_core_claim": f"{tag} scheduling.",
        "routing": {
            "is_benchmark_paper": False,
            "contribution_type": "strict_novelty_ruler",
            "evidence_paradigm": "empirical",
            "compute_regime": "light_or_medium_compute",
            "routing_rationale": "Factual route.",
        },
        "epistemic_audit": {
            "q1_exogenous_vs_artificial": "Exogenous.",
            "q2_causal_vs_accounting": "Causal.",
            "q3_coupling_vs_stacking": "Coupled.",
            "q4_stress_vs_sandbox": "Stressed.",
        },
        "novelty_audit": "Novel.",
        "methodology_audit": "Sound.",
        "experiments_audit": "Matched.",
        "clarity_and_reproducibility": {"exposition_and_specs": "Clear.", "artifact_availability": "public_repo"},
        "key_strengths": ["Fast."],
        "key_weaknesses_and_gaps": ["Single GPU."],
        "veto_audit": {
            "active_traps": ["none"],
            "fatal_flaw_severity": "none",
            "fatal_flaw_reason": "None.",
            "champion_strength": "solid",
            "champion_reason": "Good.",
        },
    }


def _rubric_sample_payload() -> dict:
    from p_accept.rubric import FIVE_DIM_SUBAXES

    five_dims: dict = {
        "routing_and_regime": {
            "evidence_paradigm": "empirical",
            "compute_regime": "light_or_medium_compute",
            "compute_regime_justification": "Single GPU.",
        },
        "forensic_trap_scan": {
            "formula_intimidation_or_fragile_assumptions": "None.",
            "table_stuffing_or_unfair_baselines": "None.",
            "auto_slop_polish_illusion": "None.",
        },
    }
    for dim, subkeys in FIVE_DIM_SUBAXES.items():
        block: dict = {
            "sub_scores": {sk: {"score": 1, "evidence": f"{sk} ok."} for sk in subkeys},
            "total_score": len(subkeys),
        }
        if dim == "veto_resistance":
            block["primary_veto_risks"] = ["None"]
            block["summary"] = "No veto risks."
        elif dim == "overall":
            block["positioning_verdict"] = "Borderline_Accept"
            block["human_pc_chair_summary"] = "Solid draft."
        else:
            block["summary"] = f"{dim} ok."
        five_dims[dim] = block
    return {
        "novelty": {
            "is_benchmark_paper": False,
            "paper_core_claim": "Core claim.",
            "human_reviewer_verdict": "Solid delta.",
            "slop_and_polish_trap_check": {
                "surface_rigor_vs_real_delta": "Real delta.",
                "is_mechanical_ab_or_patchwork": False,
                "hype_claims_debunked": "None",
            },
            "core_axes_preliminary": {
                "new_problem": {"score": 2, "evidence": "New."},
                "new_paradigm": {"score": 1, "evidence": "Mod."},
                "insight": {"score": 2, "why_counter_intuitive_or_clever": "Clever."},
            },
            "analytical_channel_gate_check": {
                "gate_a_three_axis_sum": 5,
                "gate_a_passed": True,
                "gate_b_is_major_research_problem": False,
                "channel_unlocked": False,
            },
            "routing_mode": "strict_novelty_ruler",
            "route_specific_axes": {
                "new_scenario": {"score": 1, "evidence": "Scen."},
                "new_algorithm": {"score": 1, "evidence": "Alg."},
                "field_impact": {"score": None, "evidence": None},
            },
            "total_novelty_score": 7,
            "novelty_tier": "T3_Strong_Breakthrough (7-8)",
        },
        "five_dimensions": five_dims,
    }


def _jsonl_lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.parametrize(
    ("prompt_version", "payload_fn", "expected_record_field"),
    [
        ("v4_1", _v41_sample_payload, "v41"),
        ("v4_ruler", _ruler_sample_payload, "ruler"),
        ("v4_rubric", _rubric_sample_payload, "rubric"),
        ("v3_full_veto", None, "dossier"),
    ],
)
def test_resume_after_runtime_vision_fallback_hits_text_cache(
    tmp_path: Path, prompt_version: str, payload_fn, expected_record_field: str
) -> None:
    img = _make_dummy_image(tmp_path / "page_m1.jpg", b"fig-bytes")
    ckpt_path = tmp_path / "resume_ckpt.jsonl"
    text = "# [Paper_01]\n\n## Abstract\nFallback test text."

    def _make_v3() -> dict:
        return {
            "research_area": "ML",
            "novelty_and_delta_audit": "Novel",
            "methodology_and_soundness_audit": "Sound",
            "full_evaluation_and_visual_audit": "Solid",
            "writing_and_presentation_audit": "Clear",
            "fatal_flaw_severity": "none",
            "fatal_flaw_reason": "None",
            "champion_strength": "solid",
            "champion_reason": "Good",
            "key_strengths": ["A"],
            "key_weaknesses_and_gaps": ["B"],
        }

    class _RuntimeFallbackEval(BaseOfflineEvaluator):
        provider = "openai"
        model = "text-only-pretender"
        supports_vision = True

        def __init__(self) -> None:
            self.calls = 0
            self.image_400s = 0

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            self.calls += 1
            if kwargs.get("image_paths"):
                self.image_400s += 1
                self.supports_vision = False
            parsed = payload_fn() if payload_fn is not None else _make_v3()
            return EvalResponse(
                model=self.model,
                provider=self.provider,
                raw_text="{}",
                parsed=parsed,
                metadata={"vision_used": False},
            )

    ckpt1 = CheckpointStore(ckpt_path)
    ev1 = _RuntimeFallbackEval()
    td1 = extract_dossier("p1", text, ev1, checkpoint=ckpt1, prompt_version=prompt_version, image_paths=[img])
    assert td1.vision_used is False
    assert ev1.calls == 1
    assert ev1.image_400s == 1
    assert ckpt1.is_vision_unsupported(ev1) is True

    records = _jsonl_lines(ckpt_path)
    assert any(expected_record_field in r for r in records)
    marker_recs = [r for r in records if r.get("vision_unsupported") is True]
    assert len(marker_recs) == 1
    assert len(records) == 2

    # Second call with a fresh evaluator that starts with supports_vision=True hits text cache directly.
    ckpt2 = CheckpointStore(ckpt_path)
    ev2 = _RuntimeFallbackEval()
    assert ev2.supports_vision is True
    td2 = extract_dossier("p1", text, ev2, checkpoint=ckpt2, prompt_version=prompt_version, image_paths=[img])
    assert td2.vision_used is False
    assert ev2.calls == 0
    assert ev2.image_400s == 0
    assert ev2.supports_vision is False
    # Marker writes are idempotent across repeated fallback checks.
    ckpt2.mark_vision_unsupported(ev2)
    assert len([r for r in _jsonl_lines(ckpt_path) if r.get("vision_unsupported") is True]) == 1


def test_no_vision_run_does_not_disable_subsequent_vision_run(tmp_path: Path) -> None:
    img = _make_dummy_image(tmp_path / "page_m1.jpg", b"real-figure")
    ckpt = CheckpointStore(tmp_path / "novis_then_vis.jsonl")
    text = "# [Paper_01]\n\n## Abstract\nVision capable draft."

    class _VisionCapableEval(BaseOfflineEvaluator):
        provider = "openai"
        model = "gpt-vision"
        supports_vision = True

        def __init__(self) -> None:
            self.seen_images: list = []

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            imgs = kwargs.get("image_paths")
            self.seen_images.append(imgs)
            return EvalResponse(
                model=self.model,
                provider=self.provider,
                raw_text="{}",
                parsed=_v41_sample_payload("Vision" if imgs else "Text"),
                metadata={"vision_used": bool(imgs)},
            )

    ev1 = _VisionCapableEval()
    td_novis = extract_dossier("p1", text, ev1, checkpoint=ckpt, prompt_version="v4_1", image_paths=None)
    assert td_novis.vision_used is False
    assert ev1.seen_images == [None]
    assert ckpt.is_vision_unsupported(ev1) is False

    ev2 = _VisionCapableEval()
    td_vis = extract_dossier("p1", text, ev2, checkpoint=ckpt, prompt_version="v4_1", image_paths=[img])
    assert td_vis.vision_used is True
    assert ev2.seen_images == [[img]]
    assert td_vis.dossier["prior_baseline_context"]["claimed_breakthrough_delta"] == "Vision"


def test_stage2_reuses_stage1_evaluator_and_preserves_vision_fallback(tmp_path: Path, monkeypatch) -> None:
    import p_accept.cli as cli_mod
    import p_accept.oral as oral_mod

    cand_pdf = _make_pdf(
        tmp_path / "cand.pdf",
        "Abstract\nUNIQUE_CANDIDATE_MARKER sparse transformer attention quantization hardware SRAM compiler "
        "kernel latency throughput benchmark scaling.\n\n"
        "1 Introduction\nUNIQUE_CANDIDATE_MARKER detailed experimental methodology and ablation study.",
        n_pages=6,
    )
    distinct_topics = [
        "kv-cache eviction token compression autoregressive generation",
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
    refs_dir = tmp_path / "refs"
    refs_dir.mkdir()
    oral_dir = tmp_path / "oral"
    oral_dir.mkdir()
    for i in range(10):
        extra = distinct_topics[i]
        _make_pdf(refs_dir / f"ref_{i}.pdf", f"Abstract\nPeerStudy{i} {extra}.", n_pages=6)
        _make_pdf(oral_dir / f"oral_{i}.pdf", f"Abstract\nOralStudy{i} {extra}.", n_pages=6)
    (oral_dir / "peer_provenance.json").write_text(
        json.dumps(
            {
                f"oral_{i}.pdf": {
                    "paper_id": f"oral_{i}",
                    "title": f"Oral Paper {i}",
                    "tier": "award" if i < 3 else "oral",
                    "venue": "ICLR",
                    "year": 2025,
                }
                for i in range(10)
            }
        ),
        encoding="utf-8",
    )

    class _Stage1FallbackEval(_ScriptedEnsembleEval):
        def __init__(self) -> None:
            super().__init__("openai", "pretend-vision", supports_vision=True, cand_wins=True, cand_rank=0)
            self.image_400s = 0

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            resp = super().complete_json(system_prompt, user_prompt, **kwargs)
            if kwargs.get("image_paths"):
                self.image_400s += 1
                self.supports_vision = False
                resp.metadata["vision_used"] = False
            return resp

    ev = _Stage1FallbackEval()
    created: list[str] = []

    def _make_eval(spec, *, reasoning_effort=None):
        created.append(spec)
        return ev

    monkeypatch.setattr(cli_mod, "create_evaluator", _make_eval)
    monkeypatch.setattr(oral_mod, "MIN_PEER_PAGES", 4, raising=False)

    out_pdf = tmp_path / "report_stage2_fb.pdf"
    rc = main(
        [
            "evaluate",
            "--candidate",
            str(cand_pdf),
            "--refs-dir",
            str(refs_dir),
            "--oral-refs-dir",
            str(oral_dir),
            "--venue",
            "ICLR",
            "--year",
            "2026",
            "--k",
            "10",
            "--permutations",
            "3",
            "--token-mode",
            "standard",
            "--model",
            "openai:pretend-vision",
            "--no-cache",
            "--no-pdf",
            "--workers",
            "1",
            "--out",
            str(out_pdf),
        ]
    )
    assert rc == 0
    assert created == ["openai:pretend-vision"]
    assert ev.image_400s == 1
    assert ev.supports_vision is False
    payload = json.loads(out_pdf.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload["oral_comparison"]["status"] == "scored"
    assert payload["protocol_audit"]["vision"] is False


@pytest.mark.parametrize(
    ("prompt_version", "payload_fn", "expected_record_field"),
    [
        ("v4_1", _v41_sample_payload, "v41"),
        ("v4_ruler", _ruler_sample_payload, "ruler"),
        ("v4_rubric", _rubric_sample_payload, "rubric"),
    ],
)
def test_extract_dossier_writes_single_record_and_hashes_images_once(
    tmp_path: Path, monkeypatch, prompt_version: str, payload_fn, expected_record_field: str
) -> None:
    img1 = _make_dummy_image(tmp_path / "page_m1.jpg", b"img-one")
    img2 = _make_dummy_image(tmp_path / "page_m2.jpg", b"img-two")
    ckpt_path = tmp_path / f"single_{prompt_version}.jsonl"
    ckpt = CheckpointStore(ckpt_path)

    orig_read_bytes = Path.read_bytes
    hashed_paths: list[Path] = []

    def _counting_read_bytes(self: Path) -> bytes:
        if self in (img1, img2):
            hashed_paths.append(self)
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _counting_read_bytes)

    class _SingleEval(BaseOfflineEvaluator):
        provider = "openai"
        model = "gpt-vision"
        supports_vision = True

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            return EvalResponse(
                model=self.model,
                provider=self.provider,
                raw_text="{}",
                parsed=payload_fn(),
                metadata={"vision_used": True},
            )

    td = extract_dossier(
        "p1",
        "# [Paper_01]\n\n## Abstract\nSingle write check.",
        _SingleEval(),
        checkpoint=ckpt,
        prompt_version=prompt_version,
        image_paths=[img1, img2],
        visibility_override={"body_truncated": True},
    )
    assert td.vision_used is True
    assert td.dossier["visibility"]["body_truncated"] is True
    # Each masked image is read/hashed exactly once (no double hashing in extract_dossier).
    assert hashed_paths == [img1, img2]
    records = _jsonl_lines(ckpt_path)
    assert len(records) == 1
    assert expected_record_field in records[0]
    assert "dossier" not in records[0]
