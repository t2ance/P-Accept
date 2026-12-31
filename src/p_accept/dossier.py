"""Stage A: Independent blind Forensic Technical Audit Dossier extraction (v2).

Each anonymized paper is audited independently (zero cross-paper contamination,
zero order bias, equal prompt budget) into an unvarnished Forensic Technical Audit
preserving concrete merits, experimental scale, missing baselines, and soundness flaws
without assigning an accept/reject grade—preventing the quality-smoothing loss of
descriptive summaries while keeping Stage B head-to-head ranking maximally sharp.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Any

from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore, effective_vision_support
from p_accept.rubric import (
    RUBRIC_PROMPT_VERSION,
    RULER_PROMPT_VERSION,
    V41_PROMPT_VERSION,
    evaluate_paper_rubric,
    evaluate_paper_ruler,
    evaluate_paper_v41,
    validate_ruler_dossier_payload,
    validate_ruler_stage_a_payload,
    validate_v41_dossier_payload,
    validate_v41_stage_a_payload,
)

VETO_SEVERITY_MAP: dict[str, float] = {
    "none": 1.0,
    "minor": 0.67,
    "major": 0.33,
    "fatal": 0.0,
}

CHAMPION_STRENGTH_MAP: dict[str, float] = {
    "none": 0.0,
    "weak": 0.25,
    "solid": 0.50,
    "strong_champion": 0.75,
    "best_paper_caliber": 1.0,
}

VALID_FLAW_SEVERITIES: frozenset[str] = frozenset(VETO_SEVERITY_MAP.keys())
VALID_CHAMPION_STRENGTHS: frozenset[str] = frozenset(CHAMPION_STRENGTH_MAP.keys())

_V3_REQUIRED_STR_FIELDS: tuple[str, ...] = (
    "research_area",
    "novelty_and_delta_audit",
    "methodology_and_soundness_audit",
    "full_evaluation_and_visual_audit",
    "writing_and_presentation_audit",
    "fatal_flaw_severity",
    "fatal_flaw_reason",
    "champion_strength",
    "champion_reason",
)

_FORENSIC_REQUIRED_STR_FIELDS: tuple[str, ...] = (
    "research_area",
    "core_contribution_and_novelty_verdict",
    "methodology_and_soundness_audit",
    "empirical_strength_and_baseline_audit",
    "writing_and_presentation_audit",
    "overall_technical_severity",
)


def validate_dossier_payload(parsed: Any, *, prompt_version: str = "v3_full_veto") -> dict[str, Any]:
    """Strictly validate a Stage A Forensic Technical Audit JSON response."""
    if not isinstance(parsed, dict) or not parsed:
        raise ValueError("Stage A dossier response must be a non-empty JSON object.")

    if prompt_version == RULER_PROMPT_VERSION:
        if parsed.get("prompt_version") == RULER_PROMPT_VERSION and "veto_audit" not in parsed:
            return validate_ruler_dossier_payload(parsed)
        return validate_ruler_stage_a_payload(parsed)

    if prompt_version == V41_PROMPT_VERSION:
        if parsed.get("prompt_version") == V41_PROMPT_VERSION and "routing_hypotheses" in parsed:
            return validate_v41_dossier_payload(parsed)
        return validate_v41_stage_a_payload(parsed)

    is_v3_like = prompt_version in ("v3_full_veto", RUBRIC_PROMPT_VERSION)
    req_fields = _V3_REQUIRED_STR_FIELDS if is_v3_like else _FORENSIC_REQUIRED_STR_FIELDS
    validated: dict[str, Any] = dict(parsed)

    for key in req_fields:
        val = parsed.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Stage A dossier missing or empty required string field {key!r}.")
        validated[key] = val.strip()

    if is_v3_like:
        sev = " ".join(validated["fatal_flaw_severity"].lower().split())
        if sev not in VALID_FLAW_SEVERITIES:
            raise ValueError(
                f"Stage A dossier invalid fatal_flaw_severity {sev!r}; expected one of {sorted(VALID_FLAW_SEVERITIES)}."
            )
        champ = "_".join(validated["champion_strength"].lower().split())
        if champ not in VALID_CHAMPION_STRENGTHS:
            raise ValueError(
                f"Stage A dossier invalid champion_strength {champ!r}; expected one of {sorted(VALID_CHAMPION_STRENGTHS)}."
            )
        validated["fatal_flaw_severity"] = sev
        validated["champion_strength"] = champ

    for list_key in ("key_strengths", "key_weaknesses_and_gaps"):
        items = parsed.get(list_key)
        if not isinstance(items, list) or not all(isinstance(x, str) and x.strip() for x in items):
            raise ValueError(f"Stage A dossier field {list_key!r} must be a list of non-empty strings.")
        validated[list_key] = [x.strip() for x in items]

    return validated

DOSSIER_V3_SYSTEM_PROMPT = """You are a rigorous, uncompromising Senior Area Chair writing a deep Forensic Technical Audit of a COMPLETE anonymized manuscript (and any attached blind-masked interior page images showing figures/tables) so it can be ranked head-to-head against peer submissions.

CRITICAL RULES:
- Base your audit STRICTLY on the provided anonymized text and attached masked page images. Do NOT guess authors, institutions, or venues.
- DO NOT confuse neat presentation or a clean motivation plot with true research impact. Incremental, derivative papers are easy to write clearly—explicitly call out incremental repackaging of well-known ideas and mark it as a major/fatal novelty flaw.
- Conversely, DO NOT over-penalize dense, ambitious, genuinely novel work just because it introduces unfamiliar abstractions; audit whether its validation (empirical tables/figures/ablations for empirical/systems papers, OR proof rigor, tightness/matching lower bounds, and constructions for pure-theory/mathematical papers) proves its core claims. Never penalize a pure-theory paper for lacking empirical benchmarks.
- PROPORTIONAL FLAW RULE: Reserve `fatal` strictly for irrefutable invalidation of the paper's central thesis with no salvageable contribution. Do NOT treat a single localized/fixable flaw, minor notation slip, secondary missing ablation, or an omitted middle/appendix section (`[... middle section omitted ...]`) as a fatal flaw or let one isolated flaw eclipse strong core breakthroughs.
- If blind-masked page images are attached, inspect the figures, architecture diagrams, plots, and tables directly—cite exact numbers, missing baselines, misleading axes, or decisive visual results you observe.
- Be blunt and discriminating: clearly separate clear-reject / incremental / flawed manuscripts from solid accepts and genuine Best-Paper-caliber breakthroughs.
- Output ONLY a single valid JSON object matching the requested schema."""

DOSSIER_V3_USER_TEMPLATE = """Perform a Full-Paper Forensic Technical Audit of the complete anonymized manuscript below{vision_note}.

Return ONLY a valid JSON object with these exact keys:
{{
  "research_area": "short 3-6 word subfield tag",
  "novelty_and_delta_audit": "3-4 blunt sentences: what is genuinely new vs. incremental/known prior art? Explicitly state whether the conceptual/architectural delta is breakthrough, substantial, moderate, or incremental/derivative.",
  "methodology_and_soundness_audit": "3-4 blunt sentences assessing technical depth, mathematical/architectural correctness, hidden overheads, feasibility, and any algorithmic or modeling flaws.",
  "full_evaluation_and_visual_audit": "4-5 blunt sentences assessing validation strength appropriate to the paper's paradigm: for empirical/systems papers cite exact scale, SOTA baselines, ablations, and table/figure numbers; for pure-theory/mathematical papers audit proof rigor, matching lower bounds, constructions, and claim support (do NOT penalize pure-theory papers for lacking empirical plots or for budget-omitted middle/appendix proofs). State clearly whether headline claims are convincingly proven or under-validated.",
  "writing_and_presentation_audit": "1-2 sentences on clarity, precision, and reproducibility.",
  "fatal_flaw_severity": "EXACTLY one of: none, minor, major, fatal",
  "fatal_flaw_reason": "1-2 blunt sentences naming the single biggest potential PC veto reason (e.g., incremental novelty, missing key SOTA baseline, broken assumption, unverified accuracy/overhead/thermal claim), or 'No major technical or novelty veto flaws observed.' if none/minor.",
  "champion_strength": "EXACTLY one of: none, weak, solid, strong_champion, best_paper_caliber",
  "champion_reason": "1-2 blunt sentences: would a senior PC member actively champion this paper for Accept or Best Paper? Remember: tidy exposition on an incremental idea is NOT a champion case.",
  "key_strengths": ["3-4 concrete, evidence-backed merits citing actual results/figures (or ['Limited standout merits beyond incremental engineering'] if weak)"],
  "key_weaknesses_and_gaps": ["3-5 sharp, specific flaws ranked from MOST FATAL to minor"]
}}

COMPLETE ANONYMIZED MANUSCRIPT TEXT:
{blind_text}
"""

DOSSIER_SYSTEM_PROMPT = """You are a sharp, skeptical Area Chair writing an unvarnished Forensic Technical Audit of an anonymized manuscript so it can be compared head-to-head against peer submissions.

CRITICAL RULES:
- Base your audit STRICTLY on the provided anonymized text. Do NOT attempt to guess authors, institutions, or publication venues.
- DO NOT flatter or smooth over weaknesses. Weak or incremental manuscripts must read clearly weak; genuinely strong, rigorous manuscripts must read clearly strong.
- Audit concretely: cite exact experimental scale (dataset/benchmark sizes, model sizes, synthetic vs. real workloads), missing strong SOTA baselines, missing ablations, unproven claims, narrow scope, incremental novelty, or formal/algorithmic flaws directly observed in the text.
- Likewise, explicitly note genuine conceptual breakthroughs, rigorous proofs/analyses, or unusually comprehensive empirical validation when truly present.
- Do NOT assign an accept/reject decision or numeric score; extract sharp comparative technical evidence.
- Output ONLY a single valid JSON object matching the requested schema."""

DOSSIER_USER_TEMPLATE = """Perform a Forensic Technical Audit of the anonymized manuscript below.

Return ONLY a valid JSON object with these exact keys:
{{
  "research_area": "short 3-6 word subfield tag (e.g., 'LLM inference systems', 'reinforcement learning theory')",
  "core_contribution_and_novelty_verdict": "2-3 blunt sentences: what is actually new, and is the novelty genuinely substantial, moderate, or incremental/derivative?",
  "methodology_and_soundness_audit": "2-3 blunt sentences assessing technical depth, mathematical/system rigor, key assumptions, and any formal or algorithmic weaknesses.",
  "empirical_strength_and_baseline_audit": "3 blunt sentences detailing exact datasets/scale/baselines/ablations and whether headline claims are convincingly proven or under-validated.",
  "writing_and_presentation_audit": "1-2 blunt sentences on clarity, organization, and precision (flag vagueness, missing implementation details, or polish).",
  "key_strengths": ["2-3 concrete, evidence-backed merits (or ['Incremental / limited standout merits'] if weak)"],
  "key_weaknesses_and_gaps": ["3-5 sharp, specific flaws, missing baselines/ablations, scope limits, or soundness concerns ranked from most fatal to minor"],
  "overall_technical_severity": "1 blunt sentence summarizing whether flaws are fatal/major (reject-level), fixable/moderate (borderline), or minor (solid/strong)."
}}

MANUSCRIPT TEXT:
{blind_text}
"""


@dataclass
class TechnicalDossier:
    """Forensic technical audit extracted independently for one anonymized paper."""

    paper_key: str
    model: str
    dossier: dict[str, Any]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    vision_used: bool = False

    def veto_score(self) -> float:
        """Numeric veto resistance in [0, 1] (1.0=none/clean, 0.0=fatal flaw)."""
        raw = str(self.dossier.get("fatal_flaw_severity", "minor")).strip().lower()
        for k, v in VETO_SEVERITY_MAP.items():
            if k in raw:
                return v
        return 0.5

    def champion_score(self) -> float:
        """Numeric PC champion strength in [0, 1] (0.0=none, 1.0=best_paper_caliber)."""
        raw = str(self.dossier.get("champion_strength", "solid")).strip().lower().replace(" ", "_")
        if raw in CHAMPION_STRENGTH_MAP:
            return CHAMPION_STRENGTH_MAP[raw]
        for k in ("best_paper", "strong_champion", "solid", "weak", "none"):
            if k in raw:
                return CHAMPION_STRENGTH_MAP["best_paper_caliber" if k == "best_paper" else k]
        return 0.5

    def locked_routing_header(self) -> str:
        """Return compact Stage-A routing tags (Soft overridable under v4_1)."""
        d = self.dossier
        if d.get("prompt_version") == V41_PROMPT_VERSION and isinstance(d.get("routing_hypotheses"), dict):
            rt = d["routing_hypotheses"]
            return (
                f"SoftRoute={rt.get('contribution_type', 'N/A')}, "
                f"Paradigm={rt.get('evidence_paradigm', 'N/A')}, "
                f"Compute={rt.get('compute_regime', 'N/A')} (overridable_with_evidence=true)"
            )
        if d.get("prompt_version") == RULER_PROMPT_VERSION and isinstance(d.get("routing"), dict):
            rt = d["routing"]
            return (
                f"Route={rt.get('contribution_type', 'N/A')}, "
                f"Paradigm={rt.get('evidence_paradigm', 'N/A')}, "
                f"Compute={rt.get('compute_regime', 'N/A')}"
            )
        rub = d.get("rubric_assessment")
        if isinstance(rub, dict) and isinstance(rub.get("routing"), dict):
            rt = rub["routing"]
            return (
                f"Route={rt.get('novelty_routing_mode', 'N/A')}, "
                f"Paradigm={rt.get('evidence_paradigm', 'N/A')}, "
                f"Compute={rt.get('compute_regime', 'N/A')}"
            )
        return "N/A"

    @staticmethod
    def _select_v41_comparisons(comparisons: list[dict[str, Any]], limit: int = 12) -> list[dict[str, Any]]:
        """Select a balanced per-claim subset of P1 comparisons so strong priors are never truncated."""
        _btype_order = ("strong_prior", "same_budget", "analytical_bound", "naive_one_line", "stripped_core")
        by_type: dict[str, list[dict[str, Any]]] = {k: [] for k in (*_btype_order, "other")}
        for cp in comparisons:
            bt = str(cp.get("baseline_type", "")).lower()
            by_type[bt if bt in by_type else "other"].append(cp)

        selected: list[dict[str, Any]] = []
        buckets = [*_btype_order, "other"]
        while len(selected) < limit:
            progressed = False
            for bk in buckets:
                if by_type[bk] and len(selected) < limit:
                    selected.append(by_type[bk].pop(0))
                    progressed = True
            if not progressed:
                break
        return selected

    @staticmethod
    def _select_v41_balanced_ablations(ablations: list[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
        """Preserve both verified positive and negative/missing P3 ablations up to limit."""
        neg_prio = {"contradicted": 0, "unsupported": 1, "scope_limited": 2, "unobservable": 3}
        neg = sorted(
            [ab for ab in ablations if str(ab.get("status", "")).lower() in neg_prio],
            key=lambda ab: neg_prio[str(ab.get("status", "")).lower()],
        )
        pos = [ab for ab in ablations if str(ab.get("status", "")).lower() == "supported"]
        other = [
            ab
            for ab in ablations
            if str(ab.get("status", "")).lower() not in neg_prio and str(ab.get("status", "")).lower() != "supported"
        ]
        n_pos = min(len(pos), max(limit // 2, limit - len(neg) - len(other)))
        n_neg = min(len(neg), limit - n_pos)
        selected = neg[:n_neg] + pos[:n_pos]
        if len(selected) < limit:
            rem = neg[n_neg:] + pos[n_pos:] + other
            selected.extend(rem[: limit - len(selected)])
        return selected

    def _v41_sorted_gaps(self) -> list[dict[str, Any]]:
        tva = self.dossier.get("technical_validity_audit") or {}
        return sorted(
            (tva.get("evidence_gaps") or []),
            key=lambda g: (
                {"contradicted": 0, "unsupported": 1, "scope_limited": 2, "unobservable": 3}.get(
                    str(g.get("status", "")).lower(), 4
                ),
                {"thesis_fatal": 0, "undetermined": 1, "localized_caveat": 2, "none": 3}.get(
                    str(g.get("impact", "undetermined")).lower(), 4
                ),
            ),
        )

    def _render_v41_value_block(self) -> list[str]:
        """Extract strictly Conditional Scientific Value (V | H=1) facts—zero execution weaknesses."""
        d = self.dossier
        pbc = d.get("prior_baseline_context") or {}
        apa = d.get("assumption_perturbation_audit") or {}
        nl = d.get("novelty_lenses") or {}
        lines = [
            f"- **Prior Baseline Consensus:** {pbc.get('prior_intuition', 'N/A')}",
            f"- **Claimed Knowledge/Pareto Shift:** {pbc.get('claimed_breakthrough_delta', 'N/A')}",
        ]
        if nl:
            lines.append("- **Human Multi-Angle Novelty Lenses (Assuming H=1):**")
            if nl.get("problem_necessity_and_consequence"):
                lines.append(f"  - Problem Necessity & Consequence: {nl['problem_necessity_and_consequence']}")
            if nl.get("paradigm_and_structural_coupling"):
                lines.append(f"  - Paradigm, Coupling & Amortization vs Concept: {nl['paradigm_and_structural_coupling']}")
            if nl.get("pre_paper_insight_and_cross_synthesis"):
                lines.append(f"  - Pre-Paper Surprise & Cross-Subfield Synthesis: {nl['pre_paper_insight_and_cross_synthesis']}")
            if nl.get("stress_frontier_vs_sandbox"):
                lines.append(f"  - Frontier Stress-Test vs Sandbox: {nl['stress_frontier_vs_sandbox']}")
        lines.append("- **Scoped Claims (Assuming H=1):**")
        for c in (d.get("claims") or [])[:8]:
            lines.append(f"  - `{c.get('id', 'C?')}` [{c.get('scope', '')}]: {c.get('statement', '')}")

        comps = self._select_v41_comparisons(d.get("internal_counterfactual_comparisons") or [], limit=12)
        lines.append("- **Internal Counterfactual Deltas vs B* (Quality / Speedup / Cost / VOI):**")
        for cp in comps:
            pa = cp.get("pareto_axes") or {}
            pareto_note = ", ".join(
                f"{k}={v}" for k, v in pa.items() if v and str(v).upper() != "N/A"
            )
            mc = str(cp.get("matched_constraints") or "").strip()
            mc_note = f" | Regime={mc}" if mc and mc.upper() != "N/A" else ""
            spans = ", ".join(cp.get("source_spans") or [])
            lines.append(
                f"  - `{cp.get('claim_id', 'C?')}` vs `{cp.get('baseline_type', 'prior')}` ({cp.get('baseline_description', '')}{mc_note}): "
                f"{cp.get('metric', '')}: {cp.get('baseline_value', '?')} -> {cp.get('proposed_value', '?')} "
                f"({cp.get('net_delta_summary', '')})"
                + (f" [{pareto_note}]" if pareto_note else "")
                + (f" ({spans})" if spans else "")
            )

        scopes: list[str] = []
        for h in d.get("hype_and_scope_alignment") or []:
            sc = str(h.get("supported_scope") or "").strip()
            if sc and sc.upper() != "N/A" and sc not in scopes:
                scopes.append(sc)
        if scopes:
            lines.append(f"- **Empirical/Theoretical Evaluation Scope:** {'; '.join(scopes[:4])}")

        if apa.get("applicable", True):
            if apa.get("relaxation_delta_vs_baseline"):
                lines.append(
                    f"- **Natural-Regime Relaxation Behavior (P2b):** {apa.get('relaxation_delta_vs_baseline', '')}"
                )
            if apa.get("boundary_scientific_value"):
                lines.append(
                    f"- **Boundary / Rate Insight (P2a={apa.get('origin', 'N/A')}):** {apa.get('boundary_scientific_value', '')}"
                )
        lines.append(
            "- **V-Channel Rule:** Weigh field consequence, conceptual/coupling depth, and net leverage over B*; simplicity removes unfair penalties only."
        )
        return lines

    def _render_v41_methodology_block(self) -> list[str]:
        """Isolated Methodology aspect view: design-time rigor, assumptions, parsimony, zero Pareto gain hype."""
        d = self.dossier
        tva = d.get("technical_validity_audit") or {}
        apa = d.get("assumption_perturbation_audit") or {}
        vis = d.get("visibility") or {}
        lines = [
            f"- **Manuscript Visibility:** body_truncated={vis.get('body_truncated', False)}, "
            f"appendix_available={vis.get('appendix_available', False)}, appendix_included={vis.get('appendix_included', False)}",
            "- **Operational Claims, Preconditions & Dependencies:**",
        ]
        for c in (d.get("claims") or [])[:8]:
            assm = ", ".join(c.get("assumptions") or []) or "None stated"
            deps = ", ".join(c.get("dependencies") or []) or "None"
            lines.append(f"  - `{c.get('id', 'C?')}` (assumptions: {assm}; deps: {deps}): {c.get('statement', '')}")
        lines.extend(
            [
                f"- **Formal Proof & Logic Closure:** {tva.get('proof_and_logic_status', 'N/A')}",
                f"- **Assumption Origin & Tightest Hypotheses (P2a):** origin={apa.get('origin', 'N/A')}; hypotheses={'; '.join(apa.get('strictest_assumptions') or []) or 'None stated'}",
                f"- **Boundary / Relaxation Sensitivity (P2b):** {apa.get('relaxation_delta_vs_baseline', 'N/A')}",
                f"- **Cost Locus & Scenario Proportionality:** {tva.get('compute_and_artifact_status', 'N/A')}",
                f"- **Leakage / Circularity Integrity:** {tva.get('leakage_or_circularity_check', 'None observed')}",
            ]
        )
        abls = self._select_v41_balanced_ablations(d.get("causal_replacement_ablations") or [], limit=8)
        if abls:
            lines.append("- **Causal Interface & Parsimony Checks (P3):**")
            for ab in abls:
                lines.append(
                    f"  - [{ab.get('status', 'unsupported').upper()}] `{ab.get('claim_id', 'C?')}` "
                    f"module `{ab.get('target', '')}` vs interface replacement `{ab.get('replacement_baseline', '')}` "
                    f"(eq_budget={ab.get('equivalent_budget_preserved', 'unknown')})"
                )
        gaps = self._v41_sorted_gaps()
        lines.append("- **Tracked Evidence Gaps (Methodology & Assumptions; unobservable != contradicted):**")
        if gaps:
            for g in gaps[:8]:
                imp = str(g.get("impact") or "").strip()
                imp_tag = f" | {imp}" if imp and imp != "undetermined" else ""
                lines.append(
                    f"  - [{g.get('status', 'unsupported').upper()}{imp_tag} | `{g.get('claim_id', 'C?')}`] "
                    f"{g.get('detail', '')} (Causal path: {g.get('causal_path', '')})"
                )
        else:
            lines.append("  - None observed in visible manuscript.")
        return lines

    def _render_v41_experiments_block(self) -> list[str]:
        """Isolated Experiments aspect view: neutral match conditions, balanced P3 ablations, no value delta spin."""
        d = self.dossier
        tva = d.get("technical_validity_audit") or {}
        vis = d.get("visibility") or {}
        lines = [
            f"- **Manuscript Visibility:** body_truncated={vis.get('body_truncated', False)}, "
            f"appendix_available={vis.get('appendix_available', False)}, appendix_included={vis.get('appendix_included', False)}",
            f"- **Compute Footprint & Reproducibility:** {tva.get('compute_and_artifact_status', 'N/A')}",
            f"- **Baseline, Seed & Budget Parity:** {tva.get('baseline_fairness_status', 'N/A')}",
            "- **Evaluated Claim Scopes (Neutral):**",
        ]
        for c in (d.get("claims") or [])[:8]:
            lines.append(f"  - `{c.get('id', 'C?')}` scope: {c.get('scope', 'N/A')}")
        comps = self._select_v41_comparisons(d.get("internal_counterfactual_comparisons") or [], limit=12)
        if comps:
            lines.append("- **Evaluated Comparison Regimes & Match Constraints (P1 Parity Only):**")
            for cp in comps:
                mc = str(cp.get("matched_constraints") or "unspecified").strip()
                spans = ", ".join(cp.get("source_spans") or [])
                lines.append(
                    f"  - `{cp.get('claim_id', 'C?')}` vs `{cp.get('baseline_type', 'prior')}` ({cp.get('baseline_description', '')}): "
                    f"metric={cp.get('metric', 'N/A')}; matched_constraints={mc}"
                    + (f" ({spans})" if spans else "")
                )
        abls = self._select_v41_balanced_ablations(d.get("causal_replacement_ablations") or [], limit=8)
        if abls:
            lines.append("- **Causal Replacement Ablations (P3 — Balanced Positive & Missing/Failed):**")
            for ab in abls:
                lines.append(
                    f"  - [{ab.get('status', 'unsupported').upper()}] `{ab.get('claim_id', 'C?')}` "
                    f"{ab.get('target', '')} vs `{ab.get('replacement_baseline', '')}` "
                    f"(eq_budget={ab.get('equivalent_budget_preserved', 'unknown')}): {ab.get('observed_delta', '')}"
                )
        gaps = self._v41_sorted_gaps()
        lines.append("- **Tracked Evidence Gaps (Verification, Coverage & Scale; unobservable != contradicted):**")
        if gaps:
            for g in gaps[:8]:
                imp = str(g.get("impact") or "").strip()
                imp_tag = f" | {imp}" if imp and imp != "undetermined" else ""
                lines.append(
                    f"  - [{g.get('status', 'unsupported').upper()}{imp_tag} | `{g.get('claim_id', 'C?')}`] "
                    f"{g.get('detail', '')} (Causal path: {g.get('causal_path', '')})"
                )
        else:
            lines.append("  - None observed in visible manuscript.")
        hypes = list(d.get("hype_and_scope_alignment") or [])
        if hypes:
            lines.append("- **Verified Experimental Scope vs Claims:**")
            for h in hypes[:4]:
                lines.append(f"  - [{h.get('status', '')}] supported_scope={h.get('supported_scope', 'N/A')} | note={h.get('gap_evidence', '')}")
        return lines

    def _render_v41_clarity_block(self) -> list[str]:
        """Isolated Clarity aspect view: exposition, notation precision, specs & artifact reproducibility only."""
        d = self.dossier
        tva = d.get("technical_validity_audit") or {}
        vis = d.get("visibility") or {}
        lines = [
            f"- **Manuscript Visibility:** body_truncated={vis.get('body_truncated', False)}, "
            f"appendix_available={vis.get('appendix_available', False)}, appendix_included={vis.get('appendix_included', False)}",
            f"- **Exposition, Notation & Specification Completeness:** {tva.get('clarity_and_spec_status') or tva.get('proof_and_logic_status', 'N/A')}",
            f"- **Compute & Artifact Availability:** {tva.get('compute_and_artifact_status', 'N/A')}",
            "- **Claim & Assumption Precision:**",
        ]
        for c in (d.get("claims") or [])[:6]:
            assm = ", ".join(c.get("assumptions") or []) or "None stated"
            lines.append(f"  - `{c.get('id', 'C?')}` (assumptions: {assm}): {c.get('statement', '')}")
        spec_terms = ("spec", "hyperparam", "notation", "pseudocode", "ambig", "unclear", "reproduc", "detail", "omit", "defin")
        spec_notes = [
            g
            for g in self._v41_sorted_gaps()
            if any(tok in f"{g.get('detail', '')} {g.get('causal_path', '')}".lower() for tok in spec_terms)
            or str(g.get("status", "")).lower() == "unobservable"
        ]
        lines.append("- **Specification & Reporting Notes (unobservable != unclear):**")
        if spec_notes:
            for g in spec_notes[:5]:
                lines.append(f"  - [{g.get('status', '').upper()} | `{g.get('claim_id', 'C?')}`] {g.get('detail', '')}")
        else:
            lines.append("  - Definitions, experimental specs, and reproduction protocol clearly stated.")
        return lines

    def _render_v41_veto_block(self) -> list[str]:
        """Isolated Veto-Resistance aspect view: premise validity, leakage, hard disqualifiers, hype vs scope."""
        d = self.dossier
        tva = d.get("technical_validity_audit") or {}
        apa = d.get("assumption_perturbation_audit") or {}
        vis = d.get("visibility") or {}
        lines = [
            f"- **Manuscript Visibility:** body_truncated={vis.get('body_truncated', False)}, "
            f"appendix_available={vis.get('appendix_available', False)}, appendix_included={vis.get('appendix_included', False)}",
            f"- **Premise Origin & Artificiality Check (P2a/P2c):** origin={apa.get('origin', 'N/A')} | {apa.get('boundary_scientific_value', 'N/A')}",
            f"- **Relaxation Collapse Audit (P2b):** {apa.get('relaxation_delta_vs_baseline', 'N/A')}",
            f"- **Leakage / Circularity Audit:** {tva.get('leakage_or_circularity_check', 'None observed')}",
            f"- **Proof & Baseline Fairness Integrity:** {tva.get('proof_and_logic_status', 'N/A')} | {tva.get('baseline_fairness_status', 'N/A')}",
        ]
        abls = [
            ab
            for ab in self._select_v41_balanced_ablations(d.get("causal_replacement_ablations") or [], limit=8)
            if str(ab.get("status", "")).lower() != "supported"
        ]
        if abls:
            lines.append("- **Unverified / Contradicted Dependencies (P3):**")
            for ab in abls[:6]:
                lines.append(
                    f"  - [{ab.get('status', 'unsupported').upper()}] `{ab.get('claim_id', 'C?')}` "
                    f"{ab.get('target', '')} vs `{ab.get('replacement_baseline', '')}`: {ab.get('observed_delta', '')}"
                )
        gaps = self._v41_sorted_gaps()
        lines.append("- **Tracked Evidence Gaps (Hard-Disqualifier vs Localized Caveat; unobservable != contradicted):**")
        if gaps:
            for g in gaps[:8]:
                imp = str(g.get("impact") or "").strip()
                imp_tag = f" | {imp}" if imp and imp != "undetermined" else ""
                lines.append(
                    f"  - [{g.get('status', 'unsupported').upper()}{imp_tag} | `{g.get('claim_id', 'C?')}`] "
                    f"{g.get('detail', '')} (Causal path: {g.get('causal_path', '')})"
                )
        else:
            lines.append("  - None observed in visible manuscript.")
        hypes = [h for h in (d.get("hype_and_scope_alignment") or []) if h.get("status") != "supported"]
        if hypes:
            lines.append("- **Scope / Hype Overreach Audit:**")
            for h in hypes[:4]:
                lines.append(f"  - [{h.get('status', '')}] {h.get('claim_in_abstract', '')} (supported={h.get('supported_scope', 'N/A')}) -> {h.get('gap_evidence', '')}")
        return lines

    def _render_v41_credibility_block(self) -> list[str]:
        """Combined Claim-Level Credibility & Visibility (H) digest for Stage C brief & Overall."""
        d = self.dossier
        tva = d.get("technical_validity_audit") or {}
        apa = d.get("assumption_perturbation_audit") or {}
        vis = d.get("visibility") or {}
        lines = [
            f"- **Manuscript Visibility:** body_truncated={vis.get('body_truncated', False)}, "
            f"appendix_available={vis.get('appendix_available', False)}, appendix_included={vis.get('appendix_included', False)}",
            f"- **Formal Proof & Logic:** {tva.get('proof_and_logic_status', 'N/A')}",
            f"- **Baseline & Budget Fairness:** {tva.get('baseline_fairness_status', 'N/A')}",
            f"- **Leakage / Circularity:** {tva.get('leakage_or_circularity_check', 'None observed')}",
            f"- **Compute & Artifacts:** {tva.get('compute_and_artifact_status', 'N/A')}",
            f"- **Assumption Relaxation Check (P2b):** {apa.get('relaxation_delta_vs_baseline', 'N/A')}",
        ]
        abls = self._select_v41_balanced_ablations(d.get("causal_replacement_ablations") or [], limit=8)
        if abls:
            lines.append("- **Causal Replacement Ablations (P3):**")
            for ab in abls:
                lines.append(
                    f"  - [{ab.get('status', 'unsupported').upper()}] `{ab.get('claim_id', 'C?')}` "
                    f"{ab.get('target', '')} vs `{ab.get('replacement_baseline', '')}` "
                    f"(eq_budget={ab.get('equivalent_budget_preserved', 'unknown')}): {ab.get('observed_delta', '')}"
                )
        gaps = self._v41_sorted_gaps()
        lines.append("- **Tracked Evidence Gaps (6-State + Impact; unobservable != contradicted):**")
        if gaps:
            for g in gaps[:8]:
                imp = str(g.get("impact") or "").strip()
                imp_tag = f" | {imp}" if imp and imp != "undetermined" else ""
                lines.append(
                    f"  - [{g.get('status', 'unsupported').upper()}{imp_tag} | `{g.get('claim_id', 'C?')}`] "
                    f"{g.get('detail', '')} (Causal path: {g.get('causal_path', '')})"
                )
        else:
            lines.append("  - None observed in visible manuscript.")
        hypes = [h for h in (d.get("hype_and_scope_alignment") or []) if h.get("status") != "supported"]
        if hypes:
            lines.append("- **Scope / Framing Misalignments:**")
            for h in hypes[:4]:
                lines.append(f"  - [{h.get('status', '')}] {h.get('claim_in_abstract', '')} -> {h.get('gap_evidence', '')}")
        return lines

    def render_v41_stage_c_brief(self, *, stage_c_truncated: bool | None = None) -> str:
        """Render decoupled Value + Credibility factual digest for Stage C pairs (never truncating P1/gaps)."""
        d = self.dossier
        if d.get("prompt_version") != V41_PROMPT_VERSION:
            return ""
        v_lines = self._render_v41_value_block()
        h_lines = self._render_v41_credibility_block()
        if stage_c_truncated is not None:
            h_lines.append(
                f"- **Stage C Excerpt Visibility:** stage_c_truncated={bool(stage_c_truncated)} "
                "(do not penalize omitted tables/sections beyond Stage C excerpt)"
            )
        return "\n".join(
            [
                f"Soft Routing: {self.locked_routing_header()}",
                "[Conditional Value Facts (V | H=1)]",
                *v_lines,
                "[Claim Verification Facts (H)]",
                *h_lines,
            ]
        )

    def render_v41_claims_context(self, *, stage_c_truncated: bool | None = None) -> str:
        """Render neutral claims, preconditions, dependencies, and visibility for Stage C2 Defender."""
        d = self.dossier
        if d.get("prompt_version") != V41_PROMPT_VERSION:
            return ""
        vis = d.get("visibility") or {}
        lines = [
            f"Soft Routing: {self.locked_routing_header()}",
            f"- Manuscript Visibility: body_truncated={vis.get('body_truncated', False)}, "
            f"appendix_available={vis.get('appendix_available', False)}, "
            f"appendix_included={vis.get('appendix_included', False)}"
            + (f", stage_c_truncated={bool(stage_c_truncated)}" if stage_c_truncated is not None else ""),
            "- Operational Claims & Preconditions:",
        ]
        for c in (d.get("claims") or [])[:8]:
            assm = ", ".join(c.get("assumptions") or []) or "None stated"
            deps = ", ".join(c.get("dependencies") or []) or "None"
            lines.append(
                f"  - `{c.get('id', 'C?')}` [{c.get('scope', 'N/A')}] (assumptions: {assm}; deps: {deps}): {c.get('statement', '')}"
            )
        return "\n".join(lines)

    def render_for_comparison(self, anon_id: str, *, aspect: str | None = None) -> str:
        """Render the forensic audit cleanly under a fresh anonymous ID for Stage B ranking."""
        d = self.dossier
        if d.get("prompt_version") == V41_PROMPT_VERSION:
            rt = d.get("routing_hypotheses") or {}
            header = [
                f"### [{anon_id}]",
                f"- **Area:** {d.get('research_area', 'N/A')}",
                f"- **Soft Routing Hypotheses (overridable_with_evidence={rt.get('overridable_with_evidence', True)}):** "
                f"Route={rt.get('contribution_type', 'N/A')}, Paradigm={rt.get('evidence_paradigm', 'N/A')}, Compute={rt.get('compute_regime', 'N/A')}",
                f"- **Core Claim:** {d.get('paper_core_claim', '')}",
            ]
            if aspect == "novelty":
                return "\n".join(header + self._render_v41_value_block())
            if aspect == "methodology":
                return "\n".join(header + self._render_v41_methodology_block())
            if aspect == "experiments":
                return "\n".join(header + self._render_v41_experiments_block())
            if aspect == "clarity":
                return "\n".join(header + self._render_v41_clarity_block())
            if aspect == "veto_resistance":
                return "\n".join(header + self._render_v41_veto_block())
            return "\n".join(header + ["#### [Conditional Scientific Value (V | H=1)]"] + self._render_v41_value_block() + ["#### [Claim-Level Verification (H)]"] + self._render_v41_credibility_block())
        strengths = "\n".join(f"  - {s}" for s in (d.get("key_strengths") or [])[:4])
        weaknesses = "\n".join(f"  - {w}" for w in (d.get("key_weaknesses_and_gaps") or [])[:5])
        if d.get("prompt_version") == RULER_PROMPT_VERSION:
            # Strict allowlist: withhold fatal_flaw_severity, champion_strength, active_traps, and any scores.
            rt = d.get("routing") or {}
            ep = d.get("epistemic_audit") or {}
            clar = d.get("clarity_and_reproducibility") or {}
            return (
                f"### [{anon_id}]\n"
                f"- **Area:** {d.get('research_area', 'N/A')}\n"
                f"- **Locked Tags:** Route={rt.get('contribution_type', 'N/A')}, "
                f"Paradigm={rt.get('evidence_paradigm', 'N/A')}, Compute={rt.get('compute_regime', 'N/A')}\n"
                f"- **Core Claim:** {d.get('paper_core_claim', '')}\n"
                f"- **Epistemic Audit (Q1–Q4):**\n"
                f"  - Q1 Exogenous vs. Endogenous: {ep.get('q1_exogenous_vs_artificial', '')}\n"
                f"  - Q2 Causal vs. Accounting: {ep.get('q2_causal_vs_accounting', '')}\n"
                f"  - Q3 Coupling vs. Stacking: {ep.get('q3_coupling_vs_stacking', '')}\n"
                f"  - Q4 Stress vs. Sandbox: {ep.get('q4_stress_vs_sandbox', '')}\n"
                f"- **Novelty Audit:** {d.get('novelty_audit', '')}\n"
                f"- **Methodology & Soundness Audit:** {d.get('methodology_audit', '')}\n"
                f"- **Evaluation & Evidence Audit:** {d.get('experiments_audit', '')}\n"
                f"- **Clarity & Artifacts ({clar.get('artifact_availability', 'N/A')}):** "
                f"{clar.get('exposition_and_specs', '')}\n"
                f"- **Key Strengths:**\n{strengths}\n"
                f"- **Concrete Weaknesses & Gaps (Worst First):**\n{weaknesses}"
            )
        if "novelty_and_delta_audit" in d or "fatal_flaw_severity" in d:
            rubric_line = ""
            rub = d.get("rubric_assessment")
            if isinstance(rub, dict) and isinstance(rub.get("scores"), dict):
                sc = rub["scores"]
                rt = rub.get("routing") or {}
                vd = rub.get("verdicts") or {}
                rubric_line = (
                    f"- **Calibrated Rubric Scorecard (0-10):** "
                    f"Novelty {sc.get('novelty', 'N/A')}/10 ({vd.get('novelty_tier', 'N/A')}) · "
                    f"Methodology {sc.get('methodology', 'N/A')}/10 · "
                    f"Experiments {sc.get('experiments', 'N/A')}/10 · "
                    f"Clarity {sc.get('clarity', 'N/A')}/10 · "
                    f"Veto Resistance {sc.get('veto_resistance', 'N/A')}/10 · "
                    f"Overall {sc.get('overall', 'N/A')}/10 "
                    f"(Paradigm={rt.get('evidence_paradigm', 'N/A')}, "
                    f"Compute={rt.get('compute_regime', 'N/A')}, "
                    f"Verdict={vd.get('positioning_verdict', 'N/A')})\n"
                )
            return (
                f"### [{anon_id}]\n"
                f"- **Area:** {d.get('research_area', 'N/A')}\n"
                f"{rubric_line}"
                f"- **PC Champion Case ({d.get('champion_strength', 'N/A')}):** {d.get('champion_reason', '')}\n"
                f"- **Fatal Flaw / Veto Risk ({d.get('fatal_flaw_severity', 'N/A')}):** {d.get('fatal_flaw_reason', '')}\n"
                f"- **Novelty & Delta Audit:** {d.get('novelty_and_delta_audit', '')}\n"
                f"- **Methodology & Soundness Audit:** {d.get('methodology_and_soundness_audit', '')}\n"
                f"- **Full Evaluation & Visual Audit:** {d.get('full_evaluation_and_visual_audit', '')}\n"
                f"- **Writing & Clarity:** {d.get('writing_and_presentation_audit', '')}\n"
                f"- **Key Strengths:**\n{strengths}\n"
                f"- **Concrete Weaknesses & Gaps (Most Fatal First):**\n{weaknesses}"
            )
        novelty = d.get("core_contribution_and_novelty_verdict") or d.get("core_idea_and_novelty", "")
        method = d.get("methodology_and_soundness_audit") or d.get("methodology_and_rigor", "")
        exp = d.get("empirical_strength_and_baseline_audit") or d.get("experimental_evidence", "")
        clarity = d.get("writing_and_presentation_audit") or d.get("clarity_and_presentation", "")
        severity = d.get("overall_technical_severity") or d.get("problem_and_motivation", "")
        return (
            f"### [{anon_id}]\n"
            f"- **Area:** {d.get('research_area', 'N/A')}\n"
            f"- **Technical Severity Assessment:** {severity}\n"
            f"- **Novelty & Contribution Audit:** {novelty}\n"
            f"- **Methodology & Soundness Audit:** {method}\n"
            f"- **Empirical Strength & Baselines Audit:** {exp}\n"
            f"- **Clarity & Presentation Audit:** {clarity}\n"
            f"- **Key Strengths:**\n{strengths}\n"
            f"- **Concrete Weaknesses & Gaps (Most Fatal First):**\n{weaknesses}"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def aggregate_stage_a_veto_and_champion(
    dossiers: list[TechnicalDossier],
) -> tuple[str | None, str | None]:
    """Aggregate Stage A fatal_flaw_severity and champion_strength across ensemble dossiers."""
    if not dossiers:
        return None, None
    if len(dossiers) == 1:
        return (
            dossiers[0].dossier.get("fatal_flaw_severity"),
            dossiers[0].dossier.get("champion_strength"),
        )
    avg_veto = sum(d.veto_score() for d in dossiers) / len(dossiers)
    avg_champ = sum(d.champion_score() for d in dossiers) / len(dossiers)
    # Closest canonical label; break ties conservatively toward stricter veto / weaker champion
    veto_order = ("fatal", "major", "minor", "none")
    champ_order = ("none", "weak", "solid", "strong_champion", "best_paper_caliber")
    best_veto = min(veto_order, key=lambda k: (abs(VETO_SEVERITY_MAP[k] - avg_veto), veto_order.index(k)))
    best_champ = min(champ_order, key=lambda k: (abs(CHAMPION_STRENGTH_MAP[k] - avg_champ), champ_order.index(k)))
    return best_veto, best_champ


def _validate_stage_a_labels(parsed: Any) -> None:
    """Require valid v3 severity/champion labels and store them in canonical lower_snake form."""
    if not isinstance(parsed, dict):
        raise ValueError("Stage A response must be a JSON object.")
    for key, allowed in (("fatal_flaw_severity", VETO_SEVERITY_MAP), ("champion_strength", CHAMPION_STRENGTH_MAP)):
        raw = parsed.get(key)
        label = "_".join(raw.lower().split()) if isinstance(raw, str) else None
        if label not in allowed:
            raise ValueError(f"Stage A dossier '{key}' must be one of {', '.join(allowed)}; got {raw!r}.")
        parsed[key] = label


def extract_dossier(
    paper_key: str,
    blind_text: str,
    evaluator: BaseOfflineEvaluator,
    *,
    checkpoint: CheckpointStore | None = None,
    prompt_version: str = "v3_full_veto",
    image_paths: list[str | Path] | None = None,
    strict: bool = True,
    visibility_override: dict[str, Any] | None = None,
) -> TechnicalDossier:
    """Extract (or load from checkpoint) a Stage A Forensic Technical Dossier for one blind paper."""
    neutral_text = blind_text
    if neutral_text.startswith("# ["):
        first_nl = neutral_text.find("\n")
        if first_nl != -1:
            neutral_text = "# [Manuscript]" + neutral_text[first_nl:]
    if neutral_text.startswith("# [Candidate") or neutral_text.startswith("# [Ref_"):
        raise ValueError("Blinding violation: role-revealing header reached Stage A dossier extraction.")
    if image_paths:
        for ip in image_paths:
            parts_l = [pt.lower() for pt in Path(ip).parts[-2:]]
            if any("cand" in pt or "ref_" in pt for pt in parts_l):
                raise ValueError(f"Blinding violation: role-revealing image path reached Stage A: {ip}")

    # Dispatch v4_1/v4_ruler/v4_rubric before hashing images or touching dossier_v2
    # so image bytes are hashed once and only one checkpoint record is written.
    if prompt_version in (V41_PROMPT_VERSION, RULER_PROMPT_VERSION, RUBRIC_PROMPT_VERSION):
        if prompt_version == V41_PROMPT_VERSION:
            res = evaluate_paper_v41(
                paper_key,
                neutral_text,
                evaluator,
                checkpoint=checkpoint,
                image_paths=image_paths,
                visibility_override=visibility_override,
            )
        elif prompt_version == RULER_PROMPT_VERSION:
            res = evaluate_paper_ruler(
                paper_key,
                neutral_text,
                evaluator,
                checkpoint=checkpoint,
                image_paths=image_paths,
            )
        else:
            res = evaluate_paper_rubric(
                paper_key,
                neutral_text,
                evaluator,
                checkpoint=checkpoint,
                image_paths=image_paths,
            )
        model_label = f"{evaluator.provider}:{evaluator.model}"
        if res is None:
            pending_vis = bool(
                image_paths
                and effective_vision_support(evaluator, checkpoint)
                and any(Path(p).exists() for p in image_paths)
            )
            return TechnicalDossier(paper_key=paper_key, model=model_label, dossier={}, vision_used=pending_vis)
        dossier_data = dict(res["dossier"])
        if visibility_override and dossier_data and prompt_version != V41_PROMPT_VERSION:
            merged_vis = dict(dossier_data.get("visibility") or {})
            merged_vis.update(visibility_override)
            dossier_data["visibility"] = merged_vis
        usage = res.get("usage") or {}
        return TechnicalDossier(
            paper_key=paper_key,
            model=str(res.get("model") or model_label),
            dossier=dossier_data,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_s=float(usage.get("latency_s", 0.0)),
            vision_used=bool(usage.get("vision_used", False)),
        )

    eval_supports_vision = effective_vision_support(evaluator, checkpoint)
    eff_images: list[str | Path] | None = (
        [p for p in image_paths if Path(p).exists()]
        if (image_paths and eval_supports_vision)
        else None
    )
    use_vision = bool(eff_images)
    # Blind slots and temporary paths change between runs. Hash the ordered masked
    # images themselves so figure-only revisions cannot hit legacy "visN" entries.
    image_hashes = [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (eff_images or [])]
    text_sha = hashlib.sha256(neutral_text.encode("utf-8")).hexdigest()[:16]
    prompt_tag = prompt_version
    cache_key = CheckpointStore.make_key(
        "dossier_v2",
        prompt_tag,
        image_hashes or "txt",
        *CheckpointStore.evaluator_key_parts(evaluator),
        text_sha,
    )
    if checkpoint is not None:
        cached = checkpoint.get(cache_key)
        if cached is not None and isinstance(cached.get("dossier"), dict):
            cached_dossier = copy.deepcopy(cached["dossier"])
            if visibility_override:
                merged_vis = dict(cached_dossier.get("visibility") or {})
                merged_vis.update(visibility_override)
                cached_dossier["visibility"] = merged_vis
            cache_valid = True
            if strict:
                try:
                    if prompt_version == "v3_full_veto":
                        cached_dossier = validate_dossier_payload(cached_dossier, prompt_version=prompt_version)
                    else:
                        area = cached_dossier.get("research_area")
                        cache_valid = isinstance(area, str) and bool(area.strip())
                except ValueError:
                    cache_valid = False
            if cache_valid:
                return TechnicalDossier(
                    paper_key=paper_key,
                    model=cached.get("model", evaluator.model),
                    dossier=cached_dossier,
                    prompt_tokens=int(cached.get("prompt_tokens", 0)),
                    completion_tokens=int(cached.get("completion_tokens", 0)),
                    latency_s=float(cached.get("latency_s", 0.0)),
                    vision_used=bool(cached.get("vision_used", use_vision)),
                )

    if prompt_version == "v3_full_veto":
        vision_note = (
            " AND the attached blind-masked interior page images (figures, plots, architecture diagrams, and tables)"
            if use_vision
            else ""
        )
        sys_p = DOSSIER_V3_SYSTEM_PROMPT
        usr_p = DOSSIER_V3_USER_TEMPLATE.format(vision_note=vision_note, blind_text=neutral_text)
        max_tok = 2200
    else:
        sys_p = DOSSIER_SYSTEM_PROMPT
        usr_p = DOSSIER_USER_TEMPLATE.format(blind_text=neutral_text)
        max_tok = 1600

    if getattr(evaluator, "is_host_subagent", False):
        evaluator.queue_task(
            cache_key=cache_key,
            stage="stage_a",
            result_field="dossier",
            system_prompt=sys_p,
            user_prompt=usr_p,
            image_paths=eff_images,
            max_tokens=max_tok,
            record_template={
                "model": f"{evaluator.provider}:{evaluator.model}",
                "vision_used": use_vision,
                "prompt_version": prompt_version,
            },
        )
        return TechnicalDossier(
            paper_key=paper_key,
            model=f"{evaluator.provider}:{evaluator.model}",
            dossier={},
            vision_used=use_vision,
        )

    last_err: ValueError | None = None
    for _attempt in range(2):
        resp = evaluator.complete_json(
            sys_p,
            usr_p,
            temperature=0.0,
            max_tokens=max_tok,
            image_paths=eff_images,
        )
        parsed = resp.parsed or {}
        if prompt_version != "v3_full_veto":
            break
        try:
            if strict:
                parsed = validate_dossier_payload(parsed, prompt_version=prompt_version)
            else:
                _validate_stage_a_labels(parsed)
            last_err = None
            break
        except ValueError as exc:
            last_err = exc
    if last_err is not None:
        raise ValueError(f"Stage A dossier for {paper_key} failed schema validation: {last_err}") from last_err
    actual_vision = bool(use_vision and resp.metadata.get("vision_used", True))
    fallback_to_text = use_vision and not actual_vision
    if fallback_to_text:
        cache_key = CheckpointStore.make_key(
            "dossier_v2",
            prompt_tag,
            "txt",
            *CheckpointStore.evaluator_key_parts(evaluator),
            text_sha,
        )
    if strict and prompt_version != "v3_full_veto":
        parsed = validate_dossier_payload(parsed, prompt_version=prompt_version)
    elif not strict:
        parsed = dict(parsed)
        req_fields = _V3_REQUIRED_STR_FIELDS if prompt_version == "v3_full_veto" else _FORENSIC_REQUIRED_STR_FIELDS
        for k in req_fields:
            parsed.setdefault(k, "")
        for k in ("key_strengths", "key_weaknesses_and_gaps"):
            if not isinstance(parsed.get(k), list):
                parsed[k] = []

    td = TechnicalDossier(
        paper_key=paper_key,
        model=f"{evaluator.provider}:{evaluator.model}",
        dossier=parsed,
        prompt_tokens=resp.prompt_tokens,
        completion_tokens=resp.completion_tokens,
        latency_s=resp.latency_s,
        vision_used=actual_vision,
    )
    if checkpoint is not None:
        checkpoint.put(cache_key, td.to_dict())
        if fallback_to_text:
            checkpoint.mark_vision_unsupported(evaluator)
    return td
