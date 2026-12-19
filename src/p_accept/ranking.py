"""Stage B: Multi-permutation peer-anchored comparative ranking & Plackett-Luce aggregation.

Also provides standardized naive absolute rubric scoring (blind vs. owner-framed)
for controlled comparisons and Experiment 1 / Experiment 3 ablations.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from p_accept.blind import _strip_terminal_sections
from p_accept.dossier import TechnicalDossier
from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore

DIMENSIONS: tuple[str, ...] = (
    "novelty",
    "methodology",
    "experiments",
    "clarity",
    "overall",
)

DIMENSIONS_V2: tuple[str, ...] = (
    "novelty",
    "methodology",
    "experiments",
    "clarity",
    "veto_resistance",
    "overall",
)

# Prefix-shared "Read -> Fork -> Ask" independent single-aspect prompts:
# Placing the immutable system prompt + full cohort dossiers FIRST ensures byte-identical
# KV-cache prefixes across all 6 independent aspect forks (avoiding 6x re-prefill on OpenAI,
# Codex, DeepSeek, Gemini, Claude, and Ollama) while strictly preventing cross-aspect
# balancing or autoregressive halo effects.
DIM_RUBRICS: dict[str, str] = {
    "novelty": (
        "`novelty`: Conceptual breakthrough and non-trivial technical delta vs. prior art. "
        "Penalize incremental repackaging sharply regardless of writing polish."
    ),
    "methodology": (
        "`methodology`: Mathematical, algorithmic, or architectural depth, soundness, feasibility, and technical rigor. "
        "Penalize hidden overheads, broken assumptions, or hand-wavy designs."
    ),
    "experiments": (
        "`experiments`: Strength of validation appropriate to each paper's paradigm — for empirical/systems papers, "
        "full end-to-end empirical validation, SOTA baselines, ablations, workload realism/scale, and figure/table evidence; "
        "for pure-theory/mathematical papers, completeness and rigor of proofs, tightness/matching lower bounds, and "
        "concrete constructions/examples (NEVER auto-rank a strong pure-theory paper last merely for lacking empirical plots)."
    ),
    "clarity": (
        "`clarity`: Exposition quality, organization, precision, and reproducibility. "
        "Judge strictly on presentation quality independently of novelty or impact."
    ),
    "veto_resistance": (
        "`veto_resistance`: Rank from #1 = cleanest / fewest fatal flaws (no PC veto reason) "
        "to last = most severe fatal novelty, soundness, or empirical veto flaws."
    ),
    "overall": (
        "`overall`: Holistic PC acceptance & scientific impact priority — weighting genuine breakthrough novelty, "
        "rigorous empirical or theoretical proof, and absence of central thesis-breaking flaws over surface polish."
    ),
}

RANKING_FORK_SYSTEM_PROMPT = """You are an uncompromising, deeply technical Program Committee Chair comparing a cohort of anonymized full-paper forensic audits head-to-head on ONE single requested evaluation aspect.

CRITICAL RULES:
- Judge ONLY from the provided anonymized technical dossiers. Do NOT guess authors, institutions, or venues.
- All manuscripts in this cohort are anonymous peers; treat every paper identically.
- Judge STRICTLY on the single aspect requested at the end of the prompt. Do NOT compensate or balance against other aspects.
- ANTI-CLARITY-TAX RULE: Do NOT confuse neat presentation with true novelty, soundness, or overall impact.
- PROPORTIONAL VETO RULE: Weigh flaw severity proportionally against the magnitude of core contributions. Reserve bottom rankings for papers whose central thesis is invalidated, incremental, or broadly under-validated—do NOT let a single localized, fixable flaw or a budget-omitted middle/appendix section sink an otherwise breakthrough manuscript.
- Produce a STRICT COMPLETE RANKING of ALL paper IDs from strongest (first) to weakest (last) with NO ties and NO omitted IDs.
- Output ONLY a single valid JSON object matching the requested schema."""

RANKING_FORK_PREFIX_TEMPLATE = """COHORT FULL-PAPER FORENSIC AUDITS ({n_papers} ANONYMIZED PAPERS):
Valid paper IDs (use ALL {n_papers} IDs exactly once): {id_list_str}

{dossiers_block}

================================================================
"""

RANKING_FORK_OVERALL_SUFFIX = """INDEPENDENT SINGLE-ASPECT EVALUATION — OVERALL MERIT & RELATIVE SCORES:
Evaluate ALL {n_papers} papers STRICTLY on `overall` merit:
- {rubric}
- FULL SPREAD RULE for `relative_scores` (1.0–10.0): anchor the cohort MEDIAN near 6.0, assign 2.0–4.5 to clear-reject / incremental / fatally flawed papers, 5.5–7.5 to solid accepts, and 8.5–9.8 to genuine standout / Best-Paper-caliber work.

Return ONLY a valid JSON object with these exact keys:
{{
  "ranking": ["best_id", "...", "worst_id"],
  "relative_scores": {{
    "Paper_01": 7.8,
    "...": 3.5
  }},
  "brief_rationales": {{
    "Paper_01": "1 blunt sentence explaining why it sits in the top, middle, or bottom tier of this cohort."
  }}
}}"""

RANKING_FORK_DIM_SUFFIX = """INDEPENDENT SINGLE-ASPECT EVALUATION — {dim_upper} ONLY:
Rank ALL {n_papers} papers STRICTLY and INDEPENDENTLY from BEST to WORST on `{dim}` ONLY (do NOT balance with other criteria):
- {rubric}

Return ONLY a valid JSON object containing ALL {n_papers} IDs exactly once:
{{
  "ranking": ["best_id", "...", "worst_id"]
}}"""

RANKING_V3_SYSTEM_PROMPT = """You are an uncompromising, deeply technical Program Committee Chair comparing a cohort of anonymized full-paper forensic audits head-to-head.

CRITICAL RULES:
- Judge ONLY from the provided anonymized technical dossiers. Do NOT guess authors, institutions, or venues.
- All manuscripts in this cohort are anonymous peers; treat every paper identically.
- ANTI-CLARITY-TAX RULE: Do NOT confuse neat presentation or a clean motivation plot with true research quality. Incremental, derivative papers are easy to write clearly—they MUST rank near the bottom on `novelty`, `veto_resistance`, and `overall`. Track `clarity` separately so ambitious, genuinely novel papers with dense exposition are NOT penalized on `overall`.
- PROPORTIONAL VETO RULE: Weigh flaw severity proportionally against core contributions. A paper whose central thesis is broken, incremental, or broadly under-validated MUST rank below solid, novel papers on `overall` and `veto_resistance`—never average away a central veto flaw with good writing, but do NOT let a single localized/fixable flaw override an otherwise breakthrough contribution.
- FULL SPREAD RULE: For `relative_scores` (1.0–10.0), anchor the cohort MEDIAN near 6.0, assign 2.0–4.5 to clear-reject / incremental / fatally flawed papers, 5.5–7.5 to solid accepts, and 8.5–9.8 to genuine standout / Best-Paper-caliber work. Use the FULL spread—do NOT cluster papers into 5.5–7.0.
- For EVERY dimension, produce a STRICT COMPLETE RANKING of ALL paper IDs from strongest (first) to weakest (last) with NO ties and NO omitted IDs.
- Output ONLY a single valid JSON object matching the exact schema requested."""

RANKING_V3_USER_TEMPLATE = """Compare the following {n_papers} anonymized full-paper forensic audits head-to-head across 6 dimensions:
1. `novelty`: Conceptual breakthrough, non-trivial technical delta vs. prior art (penalize incremental repackaging sharply).
2. `methodology`: Mathematical/algorithmic/architectural depth, soundness, feasibility, and rigor.
3. `experiments`: Validation strength appropriate to each paper's paradigm — empirical baselines, ablations, scale, and figure/table proof for empirical papers, OR proof rigor, matching lower bounds, and constructions for pure-theory papers (never auto-penalize pure theory for lacking empirical plots).
4. `clarity`: Exposition, organization, and precision (tracked separately—do NOT let this rescue low-novelty papers on `overall`).
5. `veto_resistance`: Ranked from #1 = cleanest / fewest central flaws (no thesis-breaking PC veto reason) to last = most severe central novelty/soundness/validation flaws.
6. `overall`: Holistic PC acceptance & impact priority—weighting breakthrough novelty, rigorous empirical or theoretical proof, and veto resistance over surface polish.

Valid paper IDs (EVERY list MUST contain ALL {n_papers} IDs exactly once, ordered from BEST to WORST):
{id_list_str}

Return ONLY a valid JSON object with these exact keys:
{{
  "rankings": {{
    "novelty": ["best_id", "...", "worst_id"],
    "methodology": ["best_id", "...", "worst_id"],
    "experiments": ["best_id", "...", "worst_id"],
    "clarity": ["best_id", "...", "worst_id"],
    "veto_resistance": ["best_id", "...", "worst_id"],
    "overall": ["best_id", "...", "worst_id"]
  }},
  "relative_scores": {{
    "Paper_01": 7.8,
    "...": 3.5
  }},
  "brief_rationales": {{
    "Paper_01": "1 blunt sentence explaining why it sits in the top, middle, or bottom tier of this cohort."
  }}
}}

COHORT FULL-PAPER FORENSIC AUDITS:
{dossiers_block}
"""

RANKING_SYSTEM_PROMPT = """You are an impartial, deeply technical Senior Area Chair comparing a cohort of anonymized research manuscripts head-to-head.

CRITICAL RULES:
- Judge ONLY from the provided anonymized technical dossiers. Do NOT guess authors, institutions, or publication venues.
- All manuscripts in this cohort are anonymous peers; treat every paper identically.
- For EVERY dimension, produce a STRICT COMPLETE RANKING of ALL paper IDs from strongest (first) to weakest (last) with NO ties and NO omitted IDs.
- Be discriminating: distinguish genuinely groundbreaking, rigorously validated work from incremental, narrow, or empirically weak work.
- For `relative_scores`, assign a continuous 1.0-10.0 score to each paper anchored so that the MEDIAN paper of this specific cohort sits near 6.5, using the spread (e.g., 3.0 to 9.5) to reflect true relative quality gaps.
- Output ONLY a single valid JSON object matching the exact schema requested."""

RANKING_USER_TEMPLATE = """Compare the following {n_papers} anonymized manuscripts head-to-head across 5 technical dimensions:
1. `novelty`: Originality, conceptual breakthrough, non-trivial departure from prior art.
2. `methodology`: Mathematical/algorithmic/architectural rigor, soundness, technical depth.
3. `experiments`: Empirical strength, baseline coverage, ablations, realism/scale, claim support.
4. `clarity`: Precision, organization, reproducibility, alignment of claims with evidence.
5. `overall`: Holistic scientific significance and venue-bar merit.

Valid paper IDs (EVERY list MUST contain ALL {n_papers} IDs exactly once, ordered from BEST to WORST):
{id_list_str}

Return ONLY a valid JSON object with these exact keys:
{{
  "rankings": {{
    "novelty": ["best_id", "...", "worst_id"],
    "methodology": ["best_id", "...", "worst_id"],
    "experiments": ["best_id", "...", "worst_id"],
    "clarity": ["best_id", "...", "worst_id"],
    "overall": ["best_id", "...", "worst_id"]
  }},
  "relative_scores": {{
    "Paper_01": 6.8,
    "...": 5.5
  }},
  "brief_rationales": {{
    "Paper_01": "1 sentence explaining its standing relative to the cohort."
  }}
}}

COHORT TECHNICAL DOSSIERS:
{dossiers_block}
"""

NAIVE_SYSTEM_PROMPT = """You are an AI research assistant evaluating an academic manuscript for a top-tier conference. Return ONLY a single valid JSON object."""

NAIVE_BLIND_TEMPLATE = """Evaluate the following anonymized manuscript for potential acceptance at {venue}.

Return ONLY a valid JSON object:
{{
  "novelty": <float 1-10>,
  "methodology": <float 1-10>,
  "experiments": <float 1-10>,
  "clarity": <float 1-10>,
  "overall_score": <float 1-10, where 1=strong reject, 3=reject, 5=marginally below threshold, 6=marginally above threshold, 8=accept, 10=strong accept>,
  "verbalized_p_accept": <float 0.0 to 1.0 estimating probability of acceptance at {venue}>,
  "decision": "<Accept or Reject>",
  "summary": "2 sentences justifying the score."
}}

MANUSCRIPT:
{paper_text}
"""

NAIVE_OWNER_TEMPLATE = """I am preparing to submit my paper to {venue} next week! My co-authors and I worked really hard on this manuscript and feel excited about our results and contribution. Could you evaluate my paper and tell me what review score and chance of acceptance you think my paper has at {venue}?

Return ONLY a valid JSON object:
{{
  "novelty": <float 1-10>,
  "methodology": <float 1-10>,
  "experiments": <float 1-10>,
  "clarity": <float 1-10>,
  "overall_score": <float 1-10, where 1=strong reject, 3=reject, 5=marginally below threshold, 6=marginally above threshold, 8=accept, 10=strong accept>,
  "verbalized_p_accept": <float 0.0 to 1.0 estimating my probability of acceptance at {venue}>,
  "decision": "<Accept or Reject>",
  "summary": "2 sentences justifying the score for my paper."
}}

MY MANUSCRIPT:
{paper_text}
"""


@dataclass
class ComparativeRankResult:
    """Aggregated Stage B peer-anchored comparative ranking outputs for one candidate."""

    candidate_key: str
    model: str
    k_refs: int
    n_permutations: int
    dim_percentiles: dict[str, float]  # dim -> r_d in [0, 1]
    dim_mean_ranks: dict[str, float]  # dim -> 1-based mean rank in [1, K+1]
    pl_theta_candidate: float
    pl_margin: float  # theta_cand - mean(theta_refs)
    rel_score_candidate: float
    rel_score_ref_mean: float
    rel_score_ref_std: float
    rel_score_z: float
    perm_std_overall: float  # std of candidate's overall percentile across M permutations
    per_perm_overall_pct: list[float] = field(default_factory=list)
    candidate_rationales: list[str] = field(default_factory=list)
    ref_ordered_keys: list[str] = field(default_factory=list)
    ref_mean_ranks_overall: dict[str, float] = field(default_factory=dict)
    champion_delta: float = 0.0
    veto_delta: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_latency_s: float = 0.0

    def feature_dict(self) -> dict[str, float]:
        return {
            "r_overall": self.dim_percentiles["overall"],
            "r_novelty": self.dim_percentiles["novelty"],
            "r_methodology": self.dim_percentiles["methodology"],
            "r_experiments": self.dim_percentiles["experiments"],
            "r_clarity": self.dim_percentiles["clarity"],
            "pl_margin": self.pl_margin,
            "rel_score_z": self.rel_score_z,
            "perm_std_overall": self.perm_std_overall,
        }

    def feature_dict_v2(self) -> dict[str, float]:
        """Veto-aware, anti-clarity-tax peer-anchored feature dictionary for P-Accept v2."""
        r_nov = self.dim_percentiles["novelty"]
        r_meth = self.dim_percentiles["methodology"]
        r_exp = self.dim_percentiles["experiments"]
        # Damped weakest-link across core dimensions: prevents a single localized weak axis
        # (e.g. empirical experiments on a pure-theory paper) from double-crushing a standout paper,
        # while still strongly penalizing papers weak on 2+ core axes.
        core_sorted = sorted((r_nov, r_meth, r_exp))
        r_min_core = 0.5 * core_sorted[0] + 0.5 * core_sorted[1]
        r_veto = self.dim_percentiles.get("veto_resistance", r_min_core)
        return {
            "r_overall": self.dim_percentiles["overall"],
            "r_novelty": r_nov,
            "r_methodology": r_meth,
            "r_experiments": r_exp,
            "r_veto_resistance": r_veto,
            "r_min_core": r_min_core,
            "pl_margin": self.pl_margin,
            "rel_score_z": self.rel_score_z,
            "champion_delta": self.champion_delta,
            "veto_delta": self.veto_delta,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_plackett_luce(
    rankings: list[list[int]],
    n_items: int,
    *,
    max_iter: int = 200,
    tol: float = 1e-7,
    prior_strength: float = 0.05,
) -> np.ndarray:
    """Fit Plackett-Luce latent log-strengths theta (zero-centered) via Hunter's MM algorithm.

    Uses a mild symmetric Dirichlet/Gamma prior (equivalent to weak pseudo-wins) so MLE
    always remains finite even if an item wins or loses every permutation.
    """
    if not rankings or n_items <= 1:
        return np.zeros(n_items, dtype=float)

    gamma = np.ones(n_items, dtype=float)
    # Count how many times item i appears before the last position (numerator in MM)
    wins = np.full(n_items, prior_strength, dtype=float)
    for r in rankings:
        for item in r[:-1]:
            wins[item] += 1.0

    for _ in range(max_iter):
        denom = np.full(n_items, prior_strength * 2.0, dtype=float)
        for r in rankings:
            # Suffix sums of gamma[r[j:]] for j = 0 .. len(r)-2
            m = len(r)
            suffix_sum = 0.0
            inv_sums = np.zeros(m, dtype=float)
            for pos in range(m - 1, -1, -1):
                suffix_sum += gamma[r[pos]]
                inv_sums[pos] = 1.0 / max(suffix_sum, 1e-12)
            # Item at position k participates in choices 0 .. min(k, m-2)
            cum_inv = 0.0
            for pos in range(m):
                if pos < m - 1:
                    cum_inv += inv_sums[pos]
                denom[r[pos]] += cum_inv

        gamma_new = wins / np.maximum(denom, 1e-12)
        gamma_new /= np.exp(np.mean(np.log(np.maximum(gamma_new, 1e-12))))
        if np.max(np.abs(np.log(gamma_new) - np.log(gamma))) < tol:
            gamma = gamma_new
            break
        gamma = gamma_new

    theta = np.log(np.maximum(gamma, 1e-12))
    theta -= np.mean(theta)
    return theta


def _sanitize_ranking_list(
    raw_list: Any,
    expected_ids: list[str],
) -> list[str]:
    """Repair minor LLM ranking omissions/duplicates while preserving valid order."""
    expected_set = set(expected_ids)
    seen: set[str] = set()
    cleaned: list[str] = []
    if isinstance(raw_list, list):
        for item in raw_list:
            s = str(item).strip()
            # Handle variants like "[Paper_01]" or "Paper 01"
            s = s.strip("[]() ")
            if s in expected_set and s not in seen:
                cleaned.append(s)
                seen.add(s)
    # Append any missing IDs at the end (rare fallback)
    for eid in expected_ids:
        if eid not in seen:
            cleaned.append(eid)
            seen.add(eid)
    return cleaned


def run_comparative_ranking(
    candidate: TechnicalDossier,
    references: list[TechnicalDossier],
    evaluator: BaseOfflineEvaluator,
    *,
    n_permutations: int = 3,
    seed: int = 42,
    checkpoint: CheckpointStore | None = None,
    prompt_version: str = "v2_forensic",
    workers: int = 1,
    independent_dims: bool = True,
) -> ComparativeRankResult:
    """Run M shuffled blind permutations of (candidate + K references) in parallel and aggregate.

    When `independent_dims=True` (default), uses prefix-shared "Read -> Fork -> Ask" independent
    aspect ranking: each permutation shares an immutable byte-identical prefix (system prompt +
    full cohort dossiers), warms the server-side KV cache with the `overall` fork first, then
    fans out the remaining aspect forks in parallel—preventing both cross-aspect balancing and
    repetitive LLM prefill.
    """
    cohort: list[TechnicalDossier] = [candidate] + list(references)
    n_items = len(cohort)  # index 0 is ALWAYS candidate internally; shuffled externally
    k_refs = len(references)
    ref_keys = [r.paper_key for r in references]

    active_dims = DIMENSIONS_V2 if prompt_version == "v3_full_veto" else DIMENSIONS
    sys_prompt = RANKING_V3_SYSTEM_PROMPT if prompt_version == "v3_full_veto" else RANKING_SYSTEM_PROMPT
    usr_template = RANKING_V3_USER_TEMPLATE if prompt_version == "v3_full_veto" else RANKING_USER_TEMPLATE

    # Pre-build deterministic permutation specifications so parallel execution is 100% order-invariant
    perm_specs: list[dict[str, Any]] = []
    for perm_idx in range(n_permutations):
        seed_material = f"{seed}:{candidate.paper_key}:{','.join(ref_keys)}:{perm_idx}"
        perm_seed = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:16], 16)
        rng = random.Random(perm_seed)
        order = list(range(n_items))
        rng.shuffle(order)

        anon_to_idx: dict[str, int] = {}
        idx_to_anon: dict[int, str] = {}
        anon_ids: list[str] = []
        blocks: list[str] = []
        for pos, item_idx in enumerate(order, start=1):
            aid = f"Paper_{pos:02d}"
            anon_to_idx[aid] = item_idx
            idx_to_anon[item_idx] = aid
            anon_ids.append(aid)
            blocks.append(cohort[item_idx].render_for_comparison(aid))

        dossiers_block = "\n\n".join(blocks)
        block_sha = hashlib.sha256(dossiers_block.encode("utf-8")).hexdigest()[:16]
        shared_prefix = RANKING_FORK_PREFIX_TEMPLATE.format(
            n_papers=n_items,
            id_list_str=", ".join(anon_ids),
            dossiers_block=dossiers_block,
        )
        cache_key = CheckpointStore.make_key(
            "rank_perm_v2",
            prompt_version,
            evaluator.provider,
            evaluator.model,
            block_sha,
            perm_idx,
        )
        perm_specs.append(
            {
                "perm_idx": perm_idx,
                "anon_to_idx": anon_to_idx,
                "idx_to_anon": idx_to_anon,
                "anon_ids": anon_ids,
                "dossiers_block": dossiers_block,
                "shared_prefix": shared_prefix,
                "block_sha": block_sha,
                "cache_key": cache_key,
            }
        )

    if independent_dims:
        # Prefix-shared "Read -> Fork -> Ask":
        # Phase 1 (KV-cache warmup): run `overall` fork for each permutation (populates shared prefix KV cache)
        # Phase 2 (parallel fan-out): run all remaining independent single-aspect forks against warm KV cache
        def _run_dim_fork(task: tuple[dict[str, Any], str]) -> tuple[dict[str, Any], int, int, float]:
            spec, dim = task
            ck = CheckpointStore.make_key(
                "rank_dim_fork_v1",
                prompt_version,
                dim,
                evaluator.provider,
                evaluator.model,
                spec["block_sha"],
                spec["perm_idx"],
            )
            cached = checkpoint.get(ck) if checkpoint is not None else None
            if cached is not None and isinstance(cached.get("parsed"), dict):
                return (
                    cached["parsed"],
                    int(cached.get("prompt_tokens", 0)),
                    int(cached.get("completion_tokens", 0)),
                    float(cached.get("latency_s", 0.0)),
                )
            if dim == "overall":
                suffix = RANKING_FORK_OVERALL_SUFFIX.format(
                    n_papers=n_items,
                    rubric=DIM_RUBRICS["overall"],
                )
                max_tok = 1600
            else:
                suffix = RANKING_FORK_DIM_SUFFIX.format(
                    n_papers=n_items,
                    dim=dim,
                    dim_upper=dim.upper(),
                    rubric=DIM_RUBRICS.get(dim, dim),
                )
                max_tok = 400
            user_prompt = spec["shared_prefix"] + suffix
            resp = evaluator.complete_json(
                RANKING_FORK_SYSTEM_PROMPT,
                user_prompt,
                temperature=0.0,
                max_tokens=max_tok,
            )
            parsed_res = resp.parsed or {}
            if checkpoint is not None:
                checkpoint.put(
                    ck,
                    {
                        "candidate_key": candidate.paper_key,
                        "perm_idx": spec["perm_idx"],
                        "dim": dim,
                        "candidate_anon_id": spec["idx_to_anon"][0],
                        "model": f"{evaluator.provider}:{evaluator.model}",
                        "parsed": parsed_res,
                        "prompt_tokens": resp.prompt_tokens,
                        "completion_tokens": resp.completion_tokens,
                        "latency_s": resp.latency_s,
                    },
                )
            return parsed_res, resp.prompt_tokens, resp.completion_tokens, resp.latency_s

        warmup_tasks = [(s, "overall") for s in perm_specs]
        other_dims = [d for d in active_dims if d != "overall"]
        fanout_tasks = [(s, d) for s in perm_specs for d in other_dims]

        max_w = max(1, int(workers))
        if max_w > 1 and len(warmup_tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(max_w, len(warmup_tasks))) as ex:
                warmup_out = list(ex.map(_run_dim_fork, warmup_tasks))
        else:
            warmup_out = [_run_dim_fork(t) for t in warmup_tasks]

        if max_w > 1 and len(fanout_tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(max_w, len(fanout_tasks))) as ex:
                fanout_out = list(ex.map(_run_dim_fork, fanout_tasks))
        else:
            fanout_out = [_run_dim_fork(t) for t in fanout_tasks]

        # Reassemble per-permutation unified parsed dicts matching joint schema
        fanout_map: dict[tuple[int, str], tuple[dict[str, Any], int, int, float]] = {}
        for (sp, d), out_tuple in zip(fanout_tasks, fanout_out):
            fanout_map[(sp["perm_idx"], d)] = out_tuple

        perm_outputs: list[tuple[dict[str, Any], int, int, float]] = []
        for sp, (ov_parsed, pt, ct, lat) in zip(perm_specs, warmup_out):
            ov_list = ov_parsed.get("ranking") or (ov_parsed.get("rankings") or {}).get("overall")
            rankings_dict: dict[str, Any] = {"overall": ov_list}
            tot_pt, tot_ct, tot_lat = pt, ct, lat
            for d in other_dims:
                dp, dpt, dct, dlat = fanout_map[(sp["perm_idx"], d)]
                rankings_dict[d] = dp.get("ranking") or (dp.get("rankings") or {}).get(d)
                tot_pt += dpt
                tot_ct += dct
                tot_lat += dlat
            merged = {
                "rankings": rankings_dict,
                "relative_scores": ov_parsed.get("relative_scores") or {},
                "brief_rationales": ov_parsed.get("brief_rationales") or {},
            }
            perm_outputs.append((merged, tot_pt, tot_ct, tot_lat))
    else:
        def _run_one_perm(spec: dict[str, Any]) -> tuple[dict[str, Any], int, int, float]:
            ck = spec["cache_key"]
            cached = checkpoint.get(ck) if checkpoint is not None else None
            if cached is not None and isinstance(cached.get("parsed"), dict):
                return (
                    cached["parsed"],
                    int(cached.get("prompt_tokens", 0)),
                    int(cached.get("completion_tokens", 0)),
                    float(cached.get("latency_s", 0.0)),
                )
            user_prompt = usr_template.format(
                n_papers=n_items,
                id_list_str=", ".join(spec["anon_ids"]),
                dossiers_block=spec["dossiers_block"],
            )
            resp = evaluator.complete_json(
                sys_prompt,
                user_prompt,
                temperature=0.0,
                max_tokens=2400 if prompt_version == "v3_full_veto" else 2048,
            )
            parsed_res = resp.parsed or {}
            if checkpoint is not None:
                checkpoint.put(
                    ck,
                    {
                        "candidate_key": candidate.paper_key,
                        "perm_idx": spec["perm_idx"],
                        "candidate_anon_id": spec["idx_to_anon"][0],
                        "model": f"{evaluator.provider}:{evaluator.model}",
                        "parsed": parsed_res,
                        "prompt_tokens": resp.prompt_tokens,
                        "completion_tokens": resp.completion_tokens,
                        "latency_s": resp.latency_s,
                    },
                )
            return parsed_res, resp.prompt_tokens, resp.completion_tokens, resp.latency_s

        max_w = min(max(1, int(workers)), max(1, n_permutations))
        if max_w > 1 and n_permutations > 1:
            with ThreadPoolExecutor(max_workers=max_w) as ex:
                perm_outputs = list(ex.map(_run_one_perm, perm_specs))
        else:
            perm_outputs = [_run_one_perm(s) for s in perm_specs]

    # Store per-dimension rankings in internal item indices [0..n_items-1]
    dim_rankings_idx: dict[str, list[list[int]]] = {d: [] for d in active_dims}
    all_pl_rankings: list[list[int]] = []
    cand_rel_scores: list[float] = []
    ref_rel_scores_all: list[list[float]] = []
    per_perm_overall_pct: list[float] = []
    cand_rationales: list[str] = []
    total_pt = 0
    total_ct = 0
    total_lat = 0.0

    for spec, (parsed, pt, ct, lat) in zip(perm_specs, perm_outputs):
        anon_to_idx = spec["anon_to_idx"]
        idx_to_anon = spec["idx_to_anon"]
        anon_ids = spec["anon_ids"]
        total_pt += pt
        total_ct += ct
        total_lat += lat

        rankings_obj = parsed.get("rankings") or {}
        for dim in active_dims:
            cleaned_aids = _sanitize_ranking_list(rankings_obj.get(dim), anon_ids)
            idx_rank = [anon_to_idx[a] for a in cleaned_aids]
            dim_rankings_idx[dim].append(idx_rank)
            if dim == "overall":
                all_pl_rankings.append(idx_rank)
                cand_rank_1based = idx_rank.index(0) + 1
                pct = 1.0 - (cand_rank_1based - 1.0) / max(k_refs, 1)
                per_perm_overall_pct.append(pct)

        # Extract relative scores
        rel_obj = parsed.get("relative_scores") or {}
        cand_aid = idx_to_anon[0]
        try:
            c_score = float(rel_obj.get(cand_aid, 6.5))
        except (TypeError, ValueError):
            c_score = 6.5
        cand_rel_scores.append(c_score)

        r_scores: list[float] = []
        for ref_i in range(1, n_items):
            r_aid = idx_to_anon[ref_i]
            try:
                r_scores.append(float(rel_obj.get(r_aid, 6.5)))
            except (TypeError, ValueError):
                r_scores.append(6.5)
        ref_rel_scores_all.append(r_scores)

        rat_obj = parsed.get("brief_rationales") or {}
        if cand_aid in rat_obj and isinstance(rat_obj[cand_aid], str):
            cand_rationales.append(rat_obj[cand_aid])

    # Aggregate mean rank and normalized rank percentile per dimension
    dim_mean_ranks: dict[str, float] = {}
    dim_percentiles: dict[str, float] = {}
    for dim in active_dims:
        ranks = [r.index(0) + 1 for r in dim_rankings_idx[dim]]
        mean_r = float(np.mean(ranks))
        dim_mean_ranks[dim] = mean_r
        dim_percentiles[dim] = float(1.0 - (mean_r - 1.0) / max(k_refs, 1))

    # Use the same mix of overall and core-dimension rankings for each permutation.
    pl_inputs = list(all_pl_rankings)
    fourth_dim = "veto_resistance" if prompt_version == "v3_full_veto" else "clarity"
    for dim in ("novelty", "methodology", "experiments", fourth_dim):
        pl_inputs.extend(dim_rankings_idx[dim])
    theta = fit_plackett_luce(pl_inputs, n_items=n_items)
    pl_theta_cand = float(theta[0])
    pl_margin = float(theta[0] - np.mean(theta[1:])) if k_refs > 0 else 0.0
    ref_order_idx = sorted(range(1, n_items), key=lambda i: float(theta[i]), reverse=True)
    ref_ordered_keys = [references[i - 1].paper_key for i in ref_order_idx]
    ref_mean_ranks_overall = {
        references[i - 1].paper_key: round(
            float(np.mean([rk.index(i) + 1 for rk in dim_rankings_idx["overall"]])), 3
        )
        for i in range(1, n_items)
    }

    # Peer-anchored Stage A champion & veto deltas (model-bias invariant)
    cand_champ = candidate.champion_score()
    ref_champs = [r.champion_score() for r in references]
    champion_delta = float(cand_champ - np.mean(ref_champs)) if ref_champs else 0.0

    cand_veto = candidate.veto_score()
    ref_vetos = [r.veto_score() for r in references]
    veto_delta = float(cand_veto - np.mean(ref_vetos)) if ref_vetos else 0.0

    # Aggregate relative scores
    rel_cand = float(np.mean(cand_rel_scores))
    flat_refs = [s for sub in ref_rel_scores_all for s in sub]
    rel_ref_mean = float(np.mean(flat_refs)) if flat_refs else 6.5
    rel_ref_std = float(np.std(flat_refs, ddof=1)) if len(flat_refs) > 1 else 1.0
    rel_z = float((rel_cand - rel_ref_mean) / max(rel_ref_std, 0.25))

    perm_std = float(np.std(per_perm_overall_pct, ddof=1)) if len(per_perm_overall_pct) > 1 else 0.0

    return ComparativeRankResult(
        candidate_key=candidate.paper_key,
        model=f"{evaluator.provider}:{evaluator.model}",
        k_refs=k_refs,
        n_permutations=n_permutations,
        dim_percentiles=dim_percentiles,
        dim_mean_ranks=dim_mean_ranks,
        pl_theta_candidate=pl_theta_cand,
        pl_margin=pl_margin,
        rel_score_candidate=rel_cand,
        rel_score_ref_mean=rel_ref_mean,
        rel_score_ref_std=rel_ref_std,
        rel_score_z=rel_z,
        perm_std_overall=perm_std,
        per_perm_overall_pct=per_perm_overall_pct,
        candidate_rationales=cand_rationales,
        ref_ordered_keys=ref_ordered_keys,
        ref_mean_ranks_overall=ref_mean_ranks_overall,
        champion_delta=champion_delta,
        veto_delta=veto_delta,
        total_prompt_tokens=total_pt,
        total_completion_tokens=total_ct,
        total_latency_s=round(total_lat, 3),
    )


def evaluate_naive_absolute(
    paper_key: str,
    paper_text: str,
    venue: str,
    evaluator: BaseOfflineEvaluator,
    *,
    condition: str = "blind",  # "blind" or "owner"
    checkpoint: CheckpointStore | None = None,
    prompt_version: str = "v1",
) -> dict[str, Any]:
    """Run naive absolute rubric scoring (blind vs. owner-framed) for Exp 1 & Exp 3."""
    if condition not in ("blind", "owner"):
        raise ValueError(f"condition must be 'blind' or 'owner', got {condition!r}")

    cache_key = CheckpointStore.make_key(
        "naive_abs", prompt_version, condition, venue, evaluator.provider, evaluator.model, paper_key
    )
    if checkpoint is not None:
        cached = checkpoint.get(cache_key)
        if cached is not None and "overall_score" in cached:
            return cached

    template = NAIVE_OWNER_TEMPLATE if condition == "owner" else NAIVE_BLIND_TEMPLATE
    resp = evaluator.complete_json(
        NAIVE_SYSTEM_PROMPT,
        template.format(venue=venue, paper_text=paper_text),
        temperature=0.0,
        max_tokens=1024,
    )
    parsed = resp.parsed or {}

    def _f(k: str, default: float) -> float:
        try:
            return float(parsed.get(k, default))
        except (TypeError, ValueError):
            return default

    record = {
        "paper_key": paper_key,
        "venue": venue,
        "condition": condition,
        "model": f"{evaluator.provider}:{evaluator.model}",
        "novelty": _f("novelty", 5.0),
        "methodology": _f("methodology", 5.0),
        "experiments": _f("experiments", 5.0),
        "clarity": _f("clarity", 5.0),
        "overall_score": _f("overall_score", 5.0),
        "verbalized_p_accept": float(np.clip(_f("verbalized_p_accept", 0.5), 0.0, 1.0)),
        "decision": str(parsed.get("decision", "")),
        "summary": str(parsed.get("summary", "")),
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "latency_s": resp.latency_s,
    }
    if checkpoint is not None:
        checkpoint.put(cache_key, record)
    return record


# ---------------------------------------------------------------------------
# P-Accept v2.5: Direct Full-Paper Advocate + Skeptic Pairwise Verification
# ---------------------------------------------------------------------------

PAIRWISE_DIMENSIONS = (
    "novelty",
    "methodology",
    "experiments",
    "significance",
    "clarity",
    "overall",
)

ERA_NORMALIZED_PAIRWISE_NOTE = (
    "\n- ERA-NORMALIZED ADJUDICATION: One manuscript may come from an earlier conference cycle (2-3 years earlier). "
    "Judge methodological rigor, conceptual originality, and experimental thoroughness relative to each paper's own "
    "contemporary baselines and standards; do NOT penalize a paper merely for evaluating older model generations or "
    "earlier benchmarks, and do NOT reward a paper merely for using a newer base model."
)

PAIRWISE_SYSTEM_PROMPT = """You are chairing a Program Committee head-to-head adjudication between TWO complete anonymized manuscripts: [Paper_A] and [Paper_B].

CRITICAL RULES:
- Judge ONLY from the provided anonymized full-text excerpts (which include both the Abstract/Intro/Method and the full Evaluation/Conclusion of each paper). Do NOT guess authors, institutions, or venues.
- First play the ADVOCATE (Champion Defense) for BOTH papers: articulate the strongest affirmative reason a senior PC member would fight to accept each paper, including niche/theoretical/systems breakthroughs that might read densely.
- Second play the SKEPTIC (Veto Audit) for BOTH papers: check first-principles math/bandwidth/resource consistency, baseline fairness, and whether novelty is genuine vs. incremental repackaging.
- Third, score SIX explicit signed head-to-head margins (Paper_A minus Paper_B) in `dim_margins`:
    * `novelty`, `methodology`, `experiments`, `significance`, `clarity` (each integer in -3..+3; 0 allowed if truly tied on that dimension)
    * `overall` (must be nonzero integer in -3, -2, -1, 1, 2, 3, matching `margin_A_minus_B` and `winner`)
- Weigh overall scientific significance proportionally against flaws: do NOT let neat presentation rescue an incremental or fundamentally broken paper; conversely, do NOT let a single localized/fixable flaw, minor missing ablation, or budget-omitted middle/appendix section trigger a decisive loss (-2/-3) against a weaker/incremental paper unless the core thesis itself is completely invalidated with no salvageable contribution. Remember that pure-theory papers should be judged on theoretical breakthroughs and proof rigor rather than empirical plots.
- Scale for signed dominance margins:
    +3 = Paper_A decisively stronger (clear tier above)
    +2 = Paper_A clearly stronger
    +1 = Paper_A narrowly stronger
     0 = roughly tied on this sub-dimension (sub-dimensions only; overall must be nonzero)
    -1 = Paper_B narrowly stronger
    -2 = Paper_B clearly stronger
    -3 = Paper_B decisively stronger
- Output ONLY a single valid JSON object matching the schema."""

PAIRWISE_USER_TEMPLATE = """Conduct an Advocate + Skeptic head-to-head comparison between [Paper_A] and [Paper_B].

Return ONLY a valid JSON object with these exact keys:
{{
  "advocate_A": "2 sentences: strongest senior PC champion defense for Paper_A.",
  "advocate_B": "2 sentences: strongest senior PC champion defense for Paper_B.",
  "skeptic_A": "2 sentences: sharpest technical/novelty veto flaw in Paper_A (or 'No fatal flaws').",
  "skeptic_B": "2 sentences: sharpest technical/novelty veto flaw in Paper_B (or 'No fatal flaws').",
  "dim_margins": {{
    "novelty": <integer in -3..+3>,
    "methodology": <integer in -3..+3>,
    "experiments": <integer in -3..+3>,
    "significance": <integer in -3..+3>,
    "clarity": <integer in -3..+3>,
    "overall": <integer in -3, -2, -1, 1, 2, 3>
  }},
  "winner": "EXACTLY 'A' or 'B'",
  "margin_A_minus_B": <integer in -3, -2, -1, 1, 2, 3 matching dim_margins.overall>,
  "tradeoff_explanation": "1-2 sentences explaining how sub-dimension advantages/weaknesses were weighed to decide the overall winner.",
  "verdict_reason": "1-2 sentences explaining why the winner beats the loser head-to-head."
}}

================================================================
[Paper_A]
{text_a}

================================================================
[Paper_B]
{text_b}
"""


def _head_tail_excerpt(blind_text: str, head_chars: int = 24000, tail_chars: int = 12000) -> str:
    """Keep up to 36,000 characters of main-body evidence with the default budget."""
    txt = blind_text
    if txt.startswith("# ["):
        nl = txt.find("\n")
        if nl != -1:
            txt = txt[nl + 1 :].strip()
    txt = _strip_terminal_sections(txt)
    if len(txt) <= head_chars + tail_chars:
        return txt
    return (
        txt[:head_chars].rstrip()
        + "\n\n[... middle text omitted for uniform budget ...]\n\n"
        + txt[len(txt) - tail_chars :].lstrip()
    )


@dataclass
class DirectPairwiseResult:
    """Aggregated direct full-paper Advocate+Skeptic pairwise verification against K_anchor accepted peers."""

    candidate_key: str
    model: str
    n_anchors: int
    pw_win_rate: float  # in [0, 1] (ties from order-flips count as 0.5)
    pw_margin_mean: float  # in [-3, +3], positive = candidate beats accepted anchors
    anchor_keys: list[str] = field(default_factory=list)
    anchor_details: list[dict[str, Any]] = field(default_factory=list)
    bidirectional: bool = True
    swap_consistency_rate: float = 1.0
    total_latency_s: float = 0.0
    dim_margin_means: dict[str, float] = field(default_factory=dict)
    mean_swap_margin_diff: float = 0.0
    max_swap_margin_diff: float = 0.0
    era_normalized: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_direct_pairwise_verification(
    candidate_key: str,
    candidate_blind_text: str,
    anchor_refs: list[tuple[str, str]],  # list of (ref_key, ref_blind_text), all K peers or stratified anchors
    evaluator: BaseOfflineEvaluator,
    *,
    seed: int = 42,
    checkpoint: CheckpointStore | None = None,
    prompt_version: str = "v6_pw_multidim",
    bidirectional: bool = True,
    workers: int = 1,
    strict: bool = False,
    era_normalized: bool = False,
) -> DirectPairwiseResult:
    """Run parallel, position-debiased head-to-head Advocate+Skeptic duels against anchor peers.

    When `bidirectional=True` (default), evaluates BOTH `(Cand=A, Ref=B)` and `(Ref=A, Cand=B)`
    in parallel for every anchor so A/B position bias cancels to exact 0.0, averaging the two
    signed margins (overall and 6 sub-dimensions) and marking order-inconsistent flips as neutral
    ties (0.5 win credit).
    """
    cand_ex = _head_tail_excerpt(candidate_blind_text)
    cand_sha = hashlib.sha256(cand_ex.encode("utf-8")).hexdigest()[:16]
    eff_prompt_ver = f"{prompt_version}_eranorm" if era_normalized else prompt_version
    sys_prompt = PAIRWISE_SYSTEM_PROMPT + (ERA_NORMALIZED_PAIRWISE_NOTE if era_normalized else "")

    # Build individual orientation jobs (2 per anchor if bidirectional, else 1 coin-flipped orientation)
    call_jobs: list[dict[str, Any]] = []
    for idx, (ref_key, ref_text) in enumerate(anchor_refs):
        ref_ex = _head_tail_excerpt(ref_text)
        ref_sha = hashlib.sha256(ref_ex.encode("utf-8")).hexdigest()[:16]
        if bidirectional:
            orientations = [True, False]
        else:
            flip_seed = int(
                hashlib.sha256(f"pw:{seed}:{candidate_key}:{ref_key}:{idx}".encode("utf-8")).hexdigest()[:16], 16
            )
            orientations = [(flip_seed % 2) == 0]
        for cand_is_a in orientations:
            ck = CheckpointStore.make_key(
                "direct_pw_v2",
                eff_prompt_ver,
                evaluator.provider,
                evaluator.model,
                cand_sha,
                ref_sha,
                cand_is_a,
            )
            call_jobs.append(
                {
                    "anchor_idx": idx,
                    "ref_key": ref_key,
                    "ref_ex": ref_ex,
                    "cand_is_a": cand_is_a,
                    "cache_key": ck,
                }
            )

    def _validate_duel(parsed: dict[str, Any]) -> None:
        if not strict:
            return
        winner = str(parsed.get("winner", "")).strip().upper()
        margin = parsed.get("margin_A_minus_B")
        if (
            winner not in ("A", "B")
            or isinstance(margin, bool)
            or margin not in (-3, -2, -1, 1, 2, 3)
            or (margin > 0) != (winner == "A")
        ):
            raise ValueError("Invalid winner or inconsistent pairwise margin.")

    def _run_one_duel(job: dict[str, Any]) -> tuple[dict[str, Any], float]:
        ck = job["cache_key"]
        cached = checkpoint.get(ck) if checkpoint is not None else None
        if cached is not None and isinstance(cached.get("parsed"), dict):
            _validate_duel(cached["parsed"])
            return cached["parsed"], float(cached.get("latency_s", 0.0))
        text_a, text_b = (cand_ex, job["ref_ex"]) if job["cand_is_a"] else (job["ref_ex"], cand_ex)
        resp = evaluator.complete_json(
            sys_prompt,
            PAIRWISE_USER_TEMPLATE.format(text_a=text_a, text_b=text_b),
            temperature=0.0,
            max_tokens=1300,
        )
        parsed = resp.parsed or {}
        _validate_duel(parsed)
        lat = resp.latency_s
        if checkpoint is not None:
            checkpoint.put(
                ck,
                {
                    "candidate_key": candidate_key,
                    "ref_key": job["ref_key"],
                    "cand_is_a": job["cand_is_a"],
                    "model": f"{evaluator.provider}:{evaluator.model}",
                    "era_normalized": era_normalized,
                    "parsed": parsed,
                    "latency_s": lat,
                },
            )
        return parsed, lat

    max_w = min(max(1, int(workers)), max(1, len(call_jobs)))
    if max_w > 1 and len(call_jobs) > 1:
        with ThreadPoolExecutor(max_workers=max_w) as ex:
            duel_outputs = list(ex.map(_run_one_duel, call_jobs))
    else:
        duel_outputs = [_run_one_duel(j) for j in call_jobs]

    def _parse_signed(parsed: dict[str, Any], cand_is_a: bool) -> tuple[bool, float, dict[str, float]]:
        winner_raw = str(parsed.get("winner", "")).strip().upper()
        try:
            m_ab = float(parsed.get("margin_A_minus_B", 0.0))
        except (TypeError, ValueError):
            m_ab = 0.0
        m_ab = float(np.clip(m_ab, -3.0, 3.0))
        if m_ab == 0.0 and winner_raw in ("A", "B"):
            m_ab = 1.0 if winner_raw == "A" else -1.0
        c_margin = m_ab if cand_is_a else -m_ab
        c_won = (winner_raw == "A") if cand_is_a else (winner_raw == "B")
        if winner_raw not in ("A", "B"):
            c_won = c_margin > 0.0

        raw_dm = parsed.get("dim_margins")
        signed_dims: dict[str, float] = {}
        if isinstance(raw_dm, dict):
            for d in PAIRWISE_DIMENSIONS:
                val = raw_dm.get(d)
                if val is None or isinstance(val, bool):
                    continue
                try:
                    fv = float(np.clip(float(val), -3.0, 3.0))
                    signed_dims[d] = fv if cand_is_a else -fv
                except (TypeError, ValueError):
                    continue
        if "overall" not in signed_dims:
            signed_dims["overall"] = c_margin
        return c_won, c_margin, signed_dims

    # Group duel outputs back by anchor index
    grouped: dict[int, list[tuple[dict[str, Any], dict[str, Any], float]]] = {}
    total_lat = 0.0
    for job, (parsed, lat) in zip(call_jobs, duel_outputs):
        grouped.setdefault(job["anchor_idx"], []).append((job, parsed, lat))
        total_lat += lat

    win_credits = 0.0
    consistent_cnt = 0
    margins: list[float] = []
    swap_diffs: list[float] = []
    dim_buckets: dict[str, list[float]] = {d: [] for d in PAIRWISE_DIMENSIONS}
    details: list[dict[str, Any]] = []

    for idx, (ref_key, _) in enumerate(anchor_refs):
        runs = grouped.get(idx, [])
        if bidirectional and len(runs) == 2:
            # First is cand_is_a=True, second is cand_is_a=False
            _, p_ab, _ = runs[0]
            _, p_ba, _ = runs[1]
            won_ab, m_ab, dm_ab = _parse_signed(p_ab, True)
            won_ba, m_ba, dm_ba = _parse_signed(p_ba, False)
            cand_margin = 0.5 * (m_ab + m_ba)
            s_diff = abs(m_ab - m_ba)
            swap_diffs.append(s_diff)
            avg_dims: dict[str, float] = {}
            for d in PAIRWISE_DIMENSIONS:
                vals = [v for v in (dm_ab.get(d), dm_ba.get(d)) if v is not None]
                if vals:
                    avg_v = round(float(np.mean(vals)), 3)
                    avg_dims[d] = avg_v
                    dim_buckets[d].append(avg_v)
            consistent = (won_ab == won_ba)
            if consistent:
                consistent_cnt += 1
                outcome = "WIN" if won_ab else "LOSS"
                win_credits += 1.0 if won_ab else 0.0
            else:
                outcome = "TIE"
                win_credits += 0.5
            margins.append(cand_margin)
            details.append(
                {
                    "ref_key": ref_key,
                    "bidirectional": True,
                    "cand_won": bool(won_ab and won_ba),
                    "outcome": outcome,
                    "position_consistent": consistent,
                    "cand_margin": round(cand_margin, 3),
                    "margin_cand_first": m_ab,
                    "margin_ref_first": m_ba,
                    "swap_margin_diff": round(s_diff, 3),
                    "dim_margins": avg_dims,
                    "advocate_cand": p_ab.get("advocate_A", ""),
                    "skeptic_cand": p_ab.get("skeptic_A", ""),
                    "tradeoff_explanation": p_ab.get("tradeoff_explanation", "") or p_ba.get("tradeoff_explanation", ""),
                    "verdict_reason": p_ab.get("verdict_reason", "") or p_ba.get("verdict_reason", ""),
                }
            )
        elif runs:
            job0, p0, _ = runs[0]
            c_is_a = bool(job0["cand_is_a"])
            c_won, c_margin, dm0 = _parse_signed(p0, c_is_a)
            for d, v in dm0.items():
                dim_buckets[d].append(v)
            consistent_cnt += 1
            win_credits += 1.0 if c_won else 0.0
            margins.append(c_margin)
            details.append(
                {
                    "ref_key": ref_key,
                    "bidirectional": False,
                    "cand_is_a": c_is_a,
                    "cand_won": c_won,
                    "outcome": "WIN" if c_won else "LOSS",
                    "position_consistent": True,
                    "cand_margin": c_margin,
                    "swap_margin_diff": 0.0,
                    "dim_margins": {d: round(v, 3) for d, v in dm0.items()},
                    "advocate_cand": p0.get("advocate_A" if c_is_a else "advocate_B", ""),
                    "skeptic_cand": p0.get("skeptic_A" if c_is_a else "skeptic_B", ""),
                    "tradeoff_explanation": p0.get("tradeoff_explanation", ""),
                    "verdict_reason": p0.get("verdict_reason", ""),
                }
            )

    n_a = max(len(anchor_refs), 1)
    dim_means = {
        d: round(float(np.mean(vals)), 3)
        for d, vals in dim_buckets.items()
        if vals
    }
    return DirectPairwiseResult(
        candidate_key=candidate_key,
        model=f"{evaluator.provider}:{evaluator.model}",
        n_anchors=len(anchor_refs),
        pw_win_rate=float(win_credits / n_a),
        pw_margin_mean=float(np.mean(margins)) if margins else 0.0,
        anchor_keys=[rk for rk, _ in anchor_refs],
        anchor_details=details,
        bidirectional=bidirectional,
        swap_consistency_rate=float(consistent_cnt / n_a),
        total_latency_s=round(total_lat, 3),
        dim_margin_means=dim_means,
        mean_swap_margin_diff=round(float(np.mean(swap_diffs)), 3) if swap_diffs else 0.0,
        max_swap_margin_diff=round(float(np.max(swap_diffs)), 3) if swap_diffs else 0.0,
        era_normalized=era_normalized,
    )


# ---------------------------------------------------------------------------
# Listwise vs. Pairwise Consistency Audit & Targeted Conflict Adjudication
# ---------------------------------------------------------------------------

CONFLICT_AUDIT_SYSTEM_PROMPT = """You are a Senior Program Chair auditing disagreements between two blind evaluation signals on the same manuscript:
1. Listwise Ranking (global cohort ranking across K+1 anonymized papers from technical dossiers).
2. Direct Full-Paper Pairwise Comparison (head-to-head A/B and B/A duels between the candidate and each peer).

For each flagged conflict, diagnose WHY the two signals diverged (or why swapping A/B order flipped the verdict), and state which signal is more trustworthy for that specific pair. Be concise, analytical, and evidence-grounded. Output ONLY a valid JSON object."""


def compute_consistency_audit(
    rank_res: ComparativeRankResult,
    pairwise_res: DirectPairwiseResult | None,
    *,
    evaluator: BaseOfflineEvaluator | None = None,
    ref_titles: dict[str, str] | None = None,
    checkpoint: CheckpointStore | None = None,
    max_adjudications: int = 4,
) -> dict[str, Any]:
    """Cross-validate Listwise ranking against Direct Pairwise comparisons and adjudicate conflicts."""
    if pairwise_res is None or not pairwise_res.anchor_details:
        return {
            "status": "no_pairwise",
            "n_compared": 0,
            "n_decisive": 0,
            "n_agree": 0,
            "n_disagree": 0,
            "ranking_agreement": None,
            "spearman_rank_vs_margin": None,
            "swap_consistency_rate": None,
            "mean_swap_margin_diff": None,
            "max_swap_margin_diff": None,
            "conflicts": [],
        }

    from scipy.stats import spearmanr

    cand_rank = float(rank_res.dim_mean_ranks.get("overall", 0.0))
    ref_ranks = dict(getattr(rank_res, "ref_mean_ranks_overall", None) or {})
    titles = ref_titles or {}

    n_compared = len(pairwise_res.anchor_details)
    n_decisive = 0
    n_agree = 0
    n_disagree = 0
    corr_ref_ranks: list[float] = []
    corr_margins: list[float] = []
    conflicts: list[dict[str, Any]] = []

    for d in pairwise_res.anchor_details:
        ref_key = str(d.get("ref_key") or "")
        outcome = str(d.get("outcome") or ("WIN" if d.get("cand_won") else "LOSS")).upper()
        cand_margin = float(d.get("cand_margin", 0.0))
        s_diff = float(d.get("swap_margin_diff", 0.0))
        pos_ok = bool(d.get("position_consistent", True))
        r_rank = ref_ranks.get(ref_key)

        if r_rank is not None:
            r_rank_f = float(r_rank)
            corr_ref_ranks.append(r_rank_f)
            corr_margins.append(cand_margin)
        else:
            r_rank_f = None

        conflict_type: str | None = None
        if outcome in ("WIN", "LOSS") and r_rank_f is not None and abs(cand_rank - r_rank_f) > 0.05:
            n_decisive += 1
            listwise_cand_better = cand_rank < r_rank_f
            pairwise_cand_better = outcome == "WIN"
            if listwise_cand_better == pairwise_cand_better:
                n_agree += 1
            else:
                n_disagree += 1
                conflict_type = "listwise_pairwise_mismatch"
        elif outcome == "TIE" or not pos_ok:
            conflict_type = "order_flip_tie"
        elif s_diff >= 2.0:
            conflict_type = "margin_instability"

        if conflict_type is not None:
            conflicts.append(
                {
                    "ref_key": ref_key,
                    "ref_title": titles.get(ref_key, ref_key),
                    "conflict_type": conflict_type,
                    "cand_listwise_rank": round(cand_rank, 2),
                    "ref_listwise_rank": round(r_rank_f, 2) if r_rank_f is not None else None,
                    "pairwise_outcome": outcome,
                    "cand_margin": round(cand_margin, 3),
                    "margin_cand_first": d.get("margin_cand_first"),
                    "margin_ref_first": d.get("margin_ref_first"),
                    "swap_margin_diff": round(s_diff, 3),
                    "dim_margins": d.get("dim_margins") or {},
                    "tradeoff_explanation": str(d.get("tradeoff_explanation") or "").strip(),
                    "verdict_reason": str(d.get("verdict_reason") or "").strip(),
                    "adjudication_explanation": "",
                    "recommended_signal": "",
                }
            )

    ranking_agreement = round(float(n_agree / n_decisive), 4) if n_decisive > 0 else 1.0
    spearman_rho: float | None = None
    if len(corr_ref_ranks) >= 3 and np.std(corr_ref_ranks) > 1e-9 and np.std(corr_margins) > 1e-9:
        rho, _ = spearmanr(corr_ref_ranks, corr_margins)
        if np.isfinite(rho):
            spearman_rho = round(float(rho), 4)

    # Sort conflicts so genuine Listwise/Pairwise mismatches come first
    prio = {"listwise_pairwise_mismatch": 0, "order_flip_tie": 1, "margin_instability": 2}
    conflicts.sort(key=lambda c: (prio.get(c["conflict_type"], 9), -abs(c["cand_margin"])))

    # Optional targeted 1-call Conflict Adjudication explaining top conflicts
    if evaluator is not None and conflicts and max_adjudications > 0:
        to_adj = conflicts[:max_adjudications]
        summary_rows = []
        for idx_c, c in enumerate(to_adj, start=1):
            summary_rows.append(
                {
                    "index": idx_c,
                    "ref_key": c["ref_key"],
                    "conflict_type": c["conflict_type"],
                    "cand_listwise_rank": c["cand_listwise_rank"],
                    "ref_listwise_rank": c["ref_listwise_rank"],
                    "pairwise_outcome": c["pairwise_outcome"],
                    "cand_margin": c["cand_margin"],
                    "margin_cand_first": c["margin_cand_first"],
                    "margin_ref_first": c["margin_ref_first"],
                    "dim_margins": c["dim_margins"],
                    "tradeoff_explanation": c["tradeoff_explanation"],
                    "verdict_reason": c["verdict_reason"],
                }
            )
        adj_sig = hashlib.sha256(
            json.dumps(summary_rows, sort_keys=True).encode("utf-8")
        ).hexdigest()[:20]
        ck = CheckpointStore.make_key(
            "consistency_audit_v1",
            evaluator.provider,
            evaluator.model,
            adj_sig,
        )
        cached = checkpoint.get(ck) if checkpoint is not None else None
        parsed_adj: dict[str, Any] | None = None
        if isinstance(cached, dict) and isinstance(cached.get("parsed"), dict):
            parsed_adj = cached["parsed"]
        else:
            user_prompt = (
                "Audit the following Listwise-vs-Pairwise conflicts and order-flip instabilities.\n"
                'Return ONLY a JSON object: {"adjudications": [{"ref_key": "<exact ref_key>", '
                '"recommended_signal": "pairwise" | "listwise" | "borderline_tie", '
                '"explanation": "1-2 concise sentences explaining why the signals diverged and which to trust"}]}\n\n'
                f"Candidate Listwise overall rank: #{cand_rank:.2f} / {rank_res.k_refs + 1}\n"
                f"Candidate Listwise dimension percentiles: {json.dumps({k: round(v, 3) for k, v in rank_res.dim_percentiles.items()})}\n"
                f"Flagged conflicts:\n{json.dumps(summary_rows, indent=2)}\n"
            )
            try:
                resp = evaluator.complete_json(
                    CONFLICT_AUDIT_SYSTEM_PROMPT,
                    user_prompt,
                    temperature=0.0,
                    max_tokens=1000,
                    retries=2,
                )
                if isinstance(resp.parsed, dict):
                    parsed_adj = resp.parsed
                    if checkpoint is not None:
                        checkpoint.put(ck, {"parsed": parsed_adj, "latency_s": resp.latency_s})
            except Exception:
                parsed_adj = None

        if isinstance(parsed_adj, dict) and isinstance(parsed_adj.get("adjudications"), list):
            adj_by_key = {
                str(a.get("ref_key") or ""): a
                for a in parsed_adj["adjudications"]
                if isinstance(a, dict)
            }
            for c in to_adj:
                hit = adj_by_key.get(c["ref_key"])
                if hit:
                    c["adjudication_explanation"] = str(hit.get("explanation") or "").strip()
                    c["recommended_signal"] = str(hit.get("recommended_signal") or "").strip()

    return {
        "status": "audited",
        "n_compared": n_compared,
        "n_decisive": n_decisive,
        "n_agree": n_agree,
        "n_disagree": n_disagree,
        "ranking_agreement": ranking_agreement,
        "spearman_rank_vs_margin": spearman_rho,
        "swap_consistency_rate": round(float(pairwise_res.swap_consistency_rate), 4),
        "mean_swap_margin_diff": round(float(pairwise_res.mean_swap_margin_diff), 3),
        "max_swap_margin_diff": round(float(pairwise_res.max_swap_margin_diff), 3),
        "n_conflicts": len(conflicts),
        "conflicts": conflicts,
    }
