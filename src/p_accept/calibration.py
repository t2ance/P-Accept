"""Bayesian prior-odds statistical calibration and evaluation metrics for P-Accept.

Maps peer-anchored comparative ranking features (rank percentiles across 5 dimensions,
Plackett-Luce margin, relative score z-score) to a calibrated acceptance probability
P(Accept | x; pi_v) that transfers zero-shot across venues via prior-odds adjustment.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy import optimize, stats
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

FEATURE_COLUMNS: tuple[str, ...] = (
    "r_overall",
    "r_novelty",
    "r_methodology",
    "r_experiments",
    "r_clarity",
    "pl_margin",
    "rel_score_z",
)

FEATURE_COLUMNS_V2: tuple[str, ...] = (
    "r_overall",
    "r_novelty",
    "r_methodology",
    "r_experiments",
    "r_veto_resistance",
    "r_min_core",
    "pl_margin",
    "rel_score_z",
    "champion_delta",
)

CORE6_FEATURE_COLUMNS: tuple[str, ...] = (
    "r_overall", "r_novelty", "r_experiments", "r_min_core", "pl_margin", "rel_score_z",
)

RANK5_FEATURE_COLUMNS: tuple[str, ...] = (
    "r_overall", "r_novelty", "r_experiments", "r_min_core", "pl_margin",
)

V41_FEATURE_COLUMNS: tuple[str, ...] = (
    "r_overall",
    "r_V",
    "u_vh_harm",
    "r_experiments",
    "pl_margin",
)

PW_WINRATE_COLUMNS: tuple[str, ...] = ("pw_win_rate",)

FEATURE_COLUMNS_V25: tuple[str, ...] = (
    "r_overall",
    "r_novelty",
    "r_methodology",
    "r_experiments",
    "r_veto_resistance",
    "r_min_core",
    "pl_margin",
    "rel_score_z",
    "champion_delta",
    "pw_win_rate",
    "pw_margin_mean",
)

DEFAULT_BORDA_DENOM: int = 180


POSITIONING_TIERS: tuple[dict[str, Any], ...] = (
    {
        "key": "reject",
        "label": "Reject",
        "short": "Reject",
        "zh": "拒稿风险高",
        "min_llr": float("-inf"),
        "color": "#c0392b",
        "summary": "Substantially below prior-year accepted peers; major technical or empirical rework is recommended before submission.",
    },
    {
        "key": "borderline_reject",
        "label": "Borderline Reject",
        "short": "Borderline Rej.",
        "zh": "边缘拒稿",
        "min_llr": -0.45,
        "color": "#d97706",
        "summary": "Below the typical accepted-peer bar; targeted experiments or stronger technical justification are needed to cross the cutoff.",
    },
    {
        "key": "borderline_accept",
        "label": "Borderline Accept",
        "short": "Borderline Acc.",
        "zh": "边缘录用",
        "min_llr": 0.20,
        "color": "#2563eb",
        "summary": "Right around the venue cutoff; outcome will depend heavily on reviewer assignment and rebuttal execution.",
    },
    {
        "key": "accept",
        "label": "Accept",
        "short": "Accept",
        "zh": "建议录用",
        "min_llr": 0.90,
        "color": "#0d9488",
        "summary": "Comfortably above the venue's typical acceptance bar and competitive against prior-year accepted papers.",
    },
    {
        "key": "strong_accept",
        "label": "Strong Accept",
        "short": "Strong Accept",
        "zh": "强烈推荐录用",
        "min_llr": 1.40,
        "color": "#15803d",
        "summary": "Top-tier standing well above accepted peers (competitive for Oral / Spotlight / Best Paper recognition).",
    },
)

# Forward-year recency-drift penalty when comparing Year T drafts against Year T-1 peers
# (newer drafts cite newer baselines/models and face annual venue-bar inflation, inflating raw
# peer percentile by ~+8 to +12 pts; set to 0.0 automatically for same-year peer pools).
DEFAULT_FORWARD_YEAR_RECENCY_OFFSET: float = -0.45


def classify_positioning(
    p_accept: float,
    venue_accept_rate: float,
    *,
    fatal_flaw_severity: str | None = None,
    champion_strength: str | None = None,
    p_single_shot: float | None = None,
    venue_noise_ratio: float | None = None,
    venue_n_reviewers: float | None = None,
    ai_noise_var: float = 0.80,
) -> dict[str, Any]:
    """Map (P(Accept), venue_accept_rate) to a 5-tier positioning band via Bayesian log-odds lift.

    When `p_single_shot` and/or venue committee-noise parameters are supplied, tier assignment
    remains anchored to the invariant single-shot log-odds thresholds while `venue_cutoffs`,
    `lift_vs_prior`, and `llr_vs_prior` are expressed on the reported Oracle Consensus P(Accept)
    scale (which is strictly monotonic in `p_single_shot` and preserves E[P(Accept)] = pi_v).

    When forensic Stage A metadata is provided, enforces consistency guards so a paper with a
    fatal technical flaw is never labeled Accept/Strong Accept, and a paper with a major flaw
    plus weak/no champion case is capped at Accept rather than Strong Accept.
    """
    p = float(np.clip(p_accept, 1e-4, 1.0 - 1e-4))
    pi_v = float(np.clip(venue_accept_rate, 1e-4, 1.0 - 1e-4))
    llr = float(logit(p) - logit(pi_v))
    lift = float(p / pi_v)
    odds_ratio = float((p / (1.0 - p)) / (pi_v / (1.0 - pi_v)))

    p_tier = float(np.clip(p_single_shot, 1e-4, 1.0 - 1e-4)) if p_single_shot is not None else p
    tier_llr = float(logit(p_tier) - logit(pi_v))

    tier = POSITIONING_TIERS[0]
    tier_idx = 0
    for idx, t in enumerate(POSITIONING_TIERS):
        if tier_llr >= t["min_llr"]:
            tier = t
            tier_idx = idx

    veto_capped = False
    sev = (fatal_flaw_severity or "").strip().lower()
    champ = (champion_strength or "").strip().lower().replace(" ", "_")
    if sev == "fatal" and tier_idx > 2:
        tier_idx = 2  # Cap at Borderline Accept when a fatal flaw is identified
        tier = POSITIONING_TIERS[tier_idx]
        veto_capped = True
    elif sev == "major" and champ in ("none", "weak") and tier_idx > 3:
        tier_idx = 3  # Cap at Accept (never Strong Accept / Best-Paper caliber) when major flaw + weak champion
        tier = POSITIONING_TIERS[tier_idx]
        veto_capped = True

    # Venue-specific probability cutoffs for transparent reporting (mapped to Oracle scale when noise is given)
    ss_cutoffs = {
        t["key"]: float(expit(logit(pi_v) + t["min_llr"])) if np.isfinite(t["min_llr"]) else 0.0
        for t in POSITIONING_TIERS
    }
    if venue_noise_ratio is not None and venue_n_reviewers is not None:
        cutoffs = {
            k: (
                oracle_merit_probability(
                    c,
                    pi_v,
                    venue_noise_ratio=venue_noise_ratio,
                    venue_n_reviewers=venue_n_reviewers,
                    ai_noise_var=ai_noise_var,
                )
                if c > 0.0
                else 0.0
            )
            for k, c in ss_cutoffs.items()
        }
    else:
        cutoffs = ss_cutoffs

    return {
        "tier_key": tier["key"],
        "tier_index": tier_idx,  # 0 (Reject) .. 4 (Strong Accept)
        "label": tier["label"],
        "short_label": tier["short"],
        "label_zh": tier["zh"],
        "color": tier["color"],
        "summary": tier["summary"],
        "llr_vs_prior": round(llr, 4),
        "single_shot_llr_vs_prior": round(tier_llr, 4),
        "lift_vs_prior": round(lift, 3),
        "odds_ratio_vs_prior": round(odds_ratio, 3),
        "venue_cutoffs": cutoffs,
        "single_shot_cutoffs": ss_cutoffs,
        "veto_capped": veto_capped,
        "stage2_capped": False,
    }


STRONG_ACCEPT_STAGE2_MIN_SCORE = 0.50  # Strong Accept also requires Stage 2 Accepted Score > 50%


def apply_stage2_strong_accept_gate(
    positioning: dict[str, Any],
    oral_comparison: dict[str, Any] | None,
    *,
    min_stage2_score: float = STRONG_ACCEPT_STAGE2_MIN_SCORE,
) -> dict[str, Any]:
    """Require Stage 2 Accepted Score > 50% to retain the Strong Accept positioning tier.

    Preserves the reported Stage 1 Oracle P(Accept) untouched (no recalibration). When Stage 1
    clears the Strong Accept probability cutoff (tier_index == 4) and Stage 2 ran, the tier is
    capped at Accept (tier_index = 3) unless Stage 2 Accepted Score strictly exceeds 50%.
    """
    out = dict(positioning)
    out.setdefault("stage2_capped", False)
    if not isinstance(oral_comparison, dict) or oral_comparison.get("status") != "scored":
        return out

    raw_s2 = oral_comparison.get("accepted_score")
    if raw_s2 is None:
        raw_s2 = oral_comparison.get("overall_percentile")
    if raw_s2 is None:
        return out

    s2_score = float(raw_s2)
    if int(out.get("tier_index", 0)) >= 4 and s2_score <= float(min_stage2_score):
        accept_tier = POSITIONING_TIERS[3]
        out.update(
            {
                "tier_key": accept_tier["key"],
                "tier_index": 3,
                "label": accept_tier["label"],
                "short_label": accept_tier["short"],
                "label_zh": accept_tier["zh"],
                "color": accept_tier["color"],
                "summary": accept_tier["summary"],
                "stage2_capped": True,
                "stage2_gate_note": (
                    f"Cleared the Stage 1 Strong Accept probability bar, capped at Accept because "
                    f"Stage 2 Accepted Score ({s2_score * 100.0:.0f}%) did not exceed 50%."
                ),
                "stage2_gate_note_zh": (
                    f"第一阶段达到强烈推荐概率线，但因第二阶段录用论文内得分（{s2_score * 100.0:.0f}%）未超过 50%，"
                    f"综合定位定档为建议录用。"
                ),
            }
        )
    return out


def clip_prob(p: np.ndarray | float, eps: float = 1e-5) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)


def oracle_merit_probability(
    p_conf: float,
    venue_accept_rate: float,
    *,
    venue_noise_ratio: float | None = None,
    venue_n_reviewers: float | None = None,
    ai_noise_var: float = 0.80,
) -> float:
    """De-attenuate single-shot conference P(Accept) into Deterministic-Oracle merit probability.

    Under the latent-oracle model:
      - Oracle consensus quality s* ~ N(0, 1), deterministic acceptance Y* = 1[s* > tau*],
        where tau* = Phi^{-1}(1 - pi_v).
      - Noisy m-reviewer committee average x_bar = s* + e_bar, Var(e_bar) = v_v / m_v,
        with conference decision Y_conf = 1[x_bar > tau_conf], tau_conf = tau* * sqrt(1 + v_v / m_v).
      - AI verifier score s_hat = s* + eps_ai, Var(eps_ai) = ai_noise_var, giving posterior
        variance post_var = ai_noise_var / (1 + ai_noise_var).

    Inverting P_conf = P(Y_conf = 1 | s_hat) recovers the posterior mean mu_post and maps it
    directly to P_oracle = P(Y* = 1 | s_hat), removing human committee lottery variance v_v / m_v
    while preserving the exact marginal venue base rate E[P_oracle] = pi_v.
    """
    p_c = float(np.clip(p_conf, 1e-6, 1.0 - 1e-6))
    pi_v = float(np.clip(venue_accept_rate, 1e-4, 1.0 - 1e-4))
    if venue_noise_ratio is None or venue_n_reviewers is None:
        return p_c
    comm_var = max(0.0, float(venue_noise_ratio)) / max(float(venue_n_reviewers), 1.0)
    if comm_var <= 1e-9:
        return p_c
    sig2 = max(1e-4, float(ai_noise_var))
    post_var = sig2 / (1.0 + sig2)
    tau_star = float(stats.norm.ppf(1.0 - pi_v))
    tau_conf = tau_star * float(np.sqrt(1.0 + comm_var))
    z_conf = float(stats.norm.ppf(p_c))
    mu_post = tau_conf + z_conf * float(np.sqrt(post_var + comm_var))
    z_orac = (mu_post - tau_star) / float(np.sqrt(post_var))
    return float(np.clip(stats.norm.cdf(z_orac), 1e-5, 1.0 - 1e-5))


def bayes_optimal_decision(
    p_accept: float,
    *,
    c_fp: float = 1.0,
    c_fn: float = 1.0,
) -> dict[str, float | int]:
    """Return the minimum-expected-risk binary accept/reject decision for cost ratio (c_fp, c_fn)."""
    if c_fp <= 0.0 or c_fn <= 0.0:
        raise ValueError(f"Bayes costs c_fp and c_fn must be > 0, got ({c_fp}, {c_fn}).")
    p = float(clip_prob(p_accept, eps=1e-6))
    tau = float(c_fp / (c_fp + c_fn))
    dec = 1 if p > tau else 0
    return {
        "decision": dec,
        "threshold": round(tau, 6),
        "expected_risk_accept": round(c_fp * (1.0 - p), 6),
        "expected_risk_reject": round(c_fn * p, 6),
    }


def _solve_mle_from_stats(
    xg: np.ndarray,
    ng: np.ndarray,
    ag: np.ndarray,
    prev: float,
) -> tuple[float, float, bool]:
    init = np.array([float(logit(prev)), 1.0], dtype=float)

    def _obj_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        b, s = float(params[0]), float(params[1])
        z = b + s * xg
        ll = float(np.sum(ng * np.logaddexp(0.0, z) - ag * z))
        diff = ng * expit(z) - ag
        return ll, np.array([float(np.sum(diff)), float(np.sum(diff * xg))], dtype=float)

    res = optimize.minimize(
        _obj_grad,
        init,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None), (0.0, None)],
        options={"maxiter": 1000, "ftol": 1e-14, "gtol": 1e-11},
    )
    return float(res.x[0]), float(res.x[1]), bool(res.success)


def _solve_firth_from_stats(
    xg: np.ndarray,
    ng: np.ndarray,
    ag: np.ndarray,
    prev: float,
) -> tuple[float, float, bool]:
    if len(xg) < 2:
        return _solve_mle_from_stats(xg, ng, ag, prev)

    def _obj_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        b, s = float(params[0]), float(params[1])
        z = b + s * xg
        ll = float(np.sum(ng * np.logaddexp(0.0, z) - ag * z))
        pr = expit(z)
        wt = np.maximum(ng * pr * (1.0 - pr), 1e-15)
        i00 = float(np.sum(wt))
        i01 = float(np.sum(wt * xg))
        i11 = float(np.sum(wt * xg * xg))
        det = i00 * i11 - i01 * i01
        if det <= 1e-24:
            return 1e15, np.array([0.0, 0.0], dtype=float)
        h = wt * ((i11 - 2.0 * i01 * xg + i00 * xg * xg) / det)
        score = (ng * pr - ag) + h * (pr - 0.5)
        obj = ll - 0.5 * math.log(det)
        return float(obj), np.array([float(np.sum(score)), float(np.sum(score * xg))], dtype=float)

    best_res = None
    prior_logit = float(logit(prev))
    for s0 in (1.0, 3.0):
        init = np.array([prior_logit - 0.5 * s0, s0], dtype=float)
        res = optimize.minimize(
            _obj_grad,
            init,
            jac=True,
            method="L-BFGS-B",
            bounds=[(None, None), (0.0, None)],
            options={"maxiter": 1000, "ftol": 1e-14, "gtol": 1e-11},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    assert best_res is not None
    return float(best_res.x[0]), float(best_res.x[1]), bool(best_res.success)


def _fisher_info_inv(xg: np.ndarray, ng: np.ndarray, b: float, s: float) -> list[list[float]]:
    pr = expit(b + s * xg)
    wt = ng * pr * (1.0 - pr)
    i00 = float(np.sum(wt))
    i01 = float(np.sum(wt * xg))
    i11 = float(np.sum(wt * xg * xg))
    info = np.array([[i00, i01], [i01, i11]], dtype=float)
    det = i00 * i11 - i01 * i01
    if det > 1e-18:
        inv = np.array([[i11 / det, -i01 / det], [-i01 / det, i00 / det]], dtype=float)
    else:
        inv = np.linalg.pinv(info + 1e-6 * np.eye(2))
    return inv.tolist()


@dataclass
class MonotoneBordaCalibrator:
    """Two-parameter monotone logistic calibrator on discrete symmetric Borda sufficient statistics.

    Model:
        logit P(Accept | m; pi_v) = b + s * (m - delta_protocol) + logit(pi_v) - logit(pi_train),  s >= 0.
    """

    b: float
    s: float
    train_prevalence: float
    denom: int
    mode: str
    protocol_offset: float
    x_grid: np.ndarray
    n_counts: np.ndarray
    a_counts: np.ndarray
    fisher_inv: list[list[float]] = field(default_factory=lambda: [[0.0, 0.0], [0.0, 0.0]])
    converged: bool = True
    separated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def build_sufficient_stats(
        scores: Sequence[float] | np.ndarray,
        y: Sequence[int | float] | np.ndarray,
        *,
        sample_weight: Sequence[float] | np.ndarray | None = None,
        denom: int = DEFAULT_BORDA_DENOM,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compress observations (m_i, y_i, w_i) into exact discrete bin sufficient statistics."""
        s = np.asarray(scores, dtype=float).ravel()
        yt = np.asarray(y, dtype=float).ravel()
        w = np.ones_like(s) if sample_weight is None else np.asarray(sample_weight, dtype=float).ravel()
        if s.shape != yt.shape or s.shape != w.shape:
            raise ValueError("scores, y, and sample_weight must have identical length.")
        k_idx = np.clip(np.rint(s * denom).astype(int), 0, denom)
        n_counts = np.zeros(denom + 1, dtype=float)
        a_counts = np.zeros(denom + 1, dtype=float)
        np.add.at(n_counts, k_idx, w)
        np.add.at(a_counts, k_idx, w * yt)
        x_grid = np.arange(denom + 1, dtype=float) / float(denom)
        return x_grid, n_counts, a_counts

    @classmethod
    def fit(
        cls,
        scores: Sequence[float] | np.ndarray,
        y: Sequence[int | float] | np.ndarray,
        *,
        sample_weight: Sequence[float] | np.ndarray | None = None,
        denom: int = DEFAULT_BORDA_DENOM,
        mode: str = "firth",
        protocol_offset: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> "MonotoneBordaCalibrator":
        """Fit 2D monotone logistic calibration from raw Borda mean scores and binary labels."""
        x_grid, n_counts, a_counts = cls.build_sufficient_stats(
            scores, y, sample_weight=sample_weight, denom=denom
        )
        return cls.from_sufficient_stats(
            x_grid,
            n_counts,
            a_counts,
            denom=denom,
            mode=mode,
            protocol_offset=protocol_offset,
            metadata=metadata,
        )

    @classmethod
    def from_sufficient_stats(
        cls,
        x_grid: np.ndarray,
        n_counts: np.ndarray,
        a_counts: np.ndarray,
        *,
        denom: int = DEFAULT_BORDA_DENOM,
        mode: str = "firth",
        protocol_offset: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> "MonotoneBordaCalibrator":
        """Fit directly from sufficient statistic arrays (x_k, N_k, A_k)."""
        n_arr = np.array(n_counts, dtype=float, copy=True)
        a_arr = np.array(a_counts, dtype=float, copy=True)
        mask = n_arr > 0.0
        xg, ng, ag = x_grid[mask], n_arr[mask], a_arr[mask]
        tot_n = float(np.sum(ng))
        tot_a = float(np.sum(ag))
        if tot_n <= 0.0 or len(xg) == 0:
            raise ValueError("Cannot fit calibrator with zero total weight.")

        prev = float(clip_prob(tot_a / tot_n, eps=1e-6))
        pos_bins = xg[ag > 0.0]
        neg_bins = xg[(ng - ag) > 0.0]
        separated = (
            len(pos_bins) == 0
            or len(neg_bins) == 0
            or float(np.min(pos_bins)) >= float(np.max(neg_bins))
        )

        if mode == "firth":
            b, s, conv = _solve_firth_from_stats(xg, ng, ag, prev)
        elif mode == "mle":
            b, s, conv = _solve_mle_from_stats(xg, ng, ag, prev)
        else:
            raise ValueError(f"Unsupported calibration mode {mode!r}; expected 'firth' or 'mle'.")

        f_inv = _fisher_info_inv(xg, ng, b, s)
        return cls(
            b=b,
            s=s,
            train_prevalence=prev,
            denom=int(denom),
            mode=mode,
            protocol_offset=float(protocol_offset),
            x_grid=np.array(x_grid, dtype=float, copy=True),
            n_counts=n_arr,
            a_counts=a_arr,
            fisher_inv=f_inv,
            converged=conv,
            separated=bool(separated),
            metadata=dict(metadata or {}),
        )

    def predict_proba(
        self,
        scores: np.ndarray | float,
        *,
        target_prior: float | None = None,
        protocol_offset: float | None = None,
    ) -> np.ndarray:
        """Predict prior-shifted calibrated acceptance probabilities."""
        eff_off = self.protocol_offset if protocol_offset is None else float(protocol_offset)
        x = np.asarray(scores, dtype=float) - eff_off
        shift = 0.0
        if target_prior is not None:
            pi_t = float(clip_prob(target_prior, eps=1e-6))
            shift = float(logit(pi_t) - logit(self.train_prevalence))
        return expit(self.b + self.s * x + shift)

    def predict_with_ci(
        self,
        borda_mean: float,
        *,
        target_prior: float,
        alpha: float = 0.10,
        perm_std: float = 0.0,
        n_permutations: int = 3,
        protocol_offset: float | None = None,
    ) -> dict[str, Any]:
        """Predict calibrated P(Accept) and closed-form Fisher/delta-method (1-alpha) CI."""
        pi_v = float(clip_prob(target_prior, eps=1e-4))
        eff_off = self.protocol_offset if protocol_offset is None else float(protocol_offset)
        x_val = float(borda_mean) - eff_off
        prior_shift = float(logit(pi_v) - logit(self.train_prevalence))
        eta = self.b + self.s * x_val + prior_shift
        p_accept = float(expit(eta))

        grad = np.array([1.0, x_val], dtype=float)
        f_inv = np.asarray(self.fisher_inv, dtype=float)
        var_fit = max(0.0, float(grad @ f_inv @ grad))
        var_perm = (self.s ** 2) * (float(perm_std) ** 2) / max(1, int(n_permutations))
        logit_se = float(math.sqrt(var_fit + var_perm))
        z_alpha = float(stats.norm.ppf(1.0 - 0.5 * float(alpha)))
        ci_low = float(expit(eta - z_alpha * logit_se))
        ci_high = float(expit(eta + z_alpha * logit_se))

        return {
            "calibrator_type": "monotone_borda",
            "p_accept": p_accept,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "ci_level": round(1.0 - float(alpha), 4),
            "ci_alpha": float(alpha),
            "borda_mean": float(borda_mean),
            "venue_accept_rate": pi_v,
            "protocol_offset": eff_off,
            "logit": eta,
            "logit_se": logit_se,
            "prior_shift": prior_shift,
            "positioning": classify_positioning(p_accept, pi_v),
            "bayes_decision": bayes_optimal_decision(p_accept),
        }

    def unlearn_candidates(
        self,
        forget_scores: Sequence[float] | np.ndarray,
        forget_y: Sequence[int | float] | np.ndarray,
        *,
        forget_weight: Sequence[float] | np.ndarray | None = None,
    ) -> "MonotoneBordaCalibrator":
        """Exact (epsilon=0, delta=0) retraining-equivalent deletion via sufficient statistics."""
        _, dn, da = self.build_sufficient_stats(
            forget_scores, forget_y, sample_weight=forget_weight, denom=self.denom
        )
        tol = 1e-9
        if (
            np.any(dn > self.n_counts + tol)
            or np.any(da > self.a_counts + tol)
            or np.any((dn - da) > (self.n_counts - self.a_counts) + tol)
        ):
            raise ValueError(
                "Forget sufficient statistics exceed stored calibrator counts; exact deletion is invalid."
            )
        n_new = np.maximum(0.0, self.n_counts - dn)
        a_new = np.clip(self.a_counts - da, 0.0, n_new)
        return self.from_sufficient_stats(
            self.x_grid,
            n_new,
            a_new,
            denom=self.denom,
            mode=self.mode,
            protocol_offset=self.protocol_offset,
            metadata=self.metadata,
        )

    def exact_loo_sensitivity(
        self,
        query_scores: Sequence[float] | np.ndarray,
        *,
        target_prior: float | None = None,
    ) -> dict[str, Any]:
        """Exact leave-one-candidate-out max probability and parameter sensitivity across all active bins."""
        q = np.asarray(query_scores, dtype=float)
        p_full = self.predict_proba(q, target_prior=target_prior)
        max_dp = 0.0
        max_db = 0.0
        max_ds = 0.0
        worst: dict[str, Any] = {}
        for k_idx in range(len(self.n_counts)):
            nv, av = float(self.n_counts[k_idx]), float(self.a_counts[k_idx])
            for y_val, present in ((1.0, av >= 1.0 - 1e-12), (0.0, (nv - av) >= 1.0 - 1e-12)):
                if not present:
                    continue
                n_new = self.n_counts.copy()
                a_new = self.a_counts.copy()
                n_new[k_idx] = max(0.0, n_new[k_idx] - 1.0)
                a_new[k_idx] = max(0.0, min(n_new[k_idx], a_new[k_idx] - y_val))
                cal_loo = self.from_sufficient_stats(
                    self.x_grid,
                    n_new,
                    a_new,
                    denom=self.denom,
                    mode=self.mode,
                    protocol_offset=self.protocol_offset,
                )
                dp = float(np.max(np.abs(p_full - cal_loo.predict_proba(q, target_prior=target_prior))))
                if dp > max_dp:
                    max_dp = dp
                    max_db = abs(self.b - cal_loo.b)
                    max_ds = abs(self.s - cal_loo.s)
                    worst = {
                        "deleted_bin": k_idx,
                        "deleted_score": float(self.x_grid[k_idx]),
                        "deleted_y": int(y_val),
                    }
        return {
            "max_prob_shift": max_dp,
            "max_b_shift": max_db,
            "max_s_shift": max_ds,
            "worst_case": worst,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibrator and sparse sufficient statistics for reproducible persistence."""
        sparse_bins = [
            [int(k), float(self.n_counts[k]), float(self.a_counts[k])]
            for k in range(len(self.n_counts))
            if self.n_counts[k] > 0.0
        ]
        return {
            "schema_version": 1,
            "mode": self.mode,
            "denom": self.denom,
            "b": self.b,
            "s": self.s,
            "train_prevalence": self.train_prevalence,
            "protocol_offset": self.protocol_offset,
            "fisher_inv": self.fisher_inv,
            "converged": self.converged,
            "separated": self.separated,
            "sufficient_stats_bins": sparse_bins,
            "metadata": self.metadata,
        }

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "MonotoneBordaCalibrator":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "b" not in data or "s" not in data or "denom" not in data:
            raise ValueError(f"Unsupported calibration weights format in {path}.")
        denom = int(data["denom"])
        x_grid = np.arange(denom + 1, dtype=float) / float(denom)
        n_counts = np.zeros(denom + 1, dtype=float)
        a_counts = np.zeros(denom + 1, dtype=float)
        for k_idx, nk, ak in data.get("sufficient_stats_bins", []):
            n_counts[int(k_idx)] = float(nk)
            a_counts[int(k_idx)] = float(ak)
        return cls(
            b=float(data["b"]),
            s=float(data["s"]),
            train_prevalence=float(data["train_prevalence"]),
            denom=denom,
            mode=str(data.get("mode", "firth")),
            protocol_offset=float(data.get("protocol_offset", 0.0)),
            x_grid=x_grid,
            n_counts=n_counts,
            a_counts=a_counts,
            fisher_inv=data.get("fisher_inv") or _fisher_info_inv(
                x_grid[n_counts > 0], n_counts[n_counts > 0], float(data["b"]), float(data["s"])
            ),
            converged=bool(data.get("converged", True)),
            separated=bool(data.get("separated", False)),
            metadata=dict(data.get("metadata") or {}),
        )


def compute_paired_bridge_offset(
    scores_source_protocol: Sequence[float] | np.ndarray,
    scores_target_protocol: Sequence[float] | np.ndarray,
) -> float:
    """Closed-form OLS additive protocol shift delta_{s->t} = mean(m^(t) - m^(s)) using unlabeled pairs."""
    src = np.asarray(scores_source_protocol, dtype=float)
    tgt = np.asarray(scores_target_protocol, dtype=float)
    if src.shape != tgt.shape or len(src) == 0:
        raise ValueError("Source and target paired score arrays must be non-empty and identically shaped.")
    return float(np.mean(tgt - src))


class ProvenanceUnlearningDAG:
    """Exact dependency-frontier unlearning DAG for shared reference cohorts.

    Deleting a reference paper r_j changes cohort orderings non-composably; this DAG tracks the exact
    candidate frontier depending on r_j, invalidates and recomputes only those frontier candidates,
    and refits the exact sufficient-statistic calibrator matching full from-scratch retraining.
    """

    def __init__(self, *, denom: int = DEFAULT_BORDA_DENOM, mode: str = "firth") -> None:
        self.denom = int(denom)
        self.mode = mode
        self.candidates: dict[str, dict[str, Any]] = {}
        self.ref_to_cands: dict[str, set[str]] = {}

    def register_candidate(
        self,
        cand_id: str,
        *,
        y_accept: int,
        ref_ids: Sequence[str],
        borda_mean: float,
    ) -> None:
        """Record a candidate evaluation and its reference cohort dependencies."""
        old_entry = self.candidates.get(cand_id)
        if old_entry is not None:
            for old_rid in old_entry.get("ref_ids", ()):
                if old_rid in self.ref_to_cands:
                    self.ref_to_cands[old_rid].discard(cand_id)
                    if not self.ref_to_cands[old_rid]:
                        del self.ref_to_cands[old_rid]
        self.candidates[cand_id] = {
            "y": int(y_accept),
            "ref_ids": list(ref_ids),
            "borda_mean": float(borda_mean),
        }
        for rid in set(ref_ids):
            self.ref_to_cands.setdefault(rid, set()).add(cand_id)

    def fit_calibrator(self) -> MonotoneBordaCalibrator:
        """Fit a MonotoneBordaCalibrator over all currently registered candidates."""
        scores = np.array([entry["borda_mean"] for entry in self.candidates.values()], dtype=float)
        ys = np.array([entry["y"] for entry in self.candidates.values()], dtype=int)
        return MonotoneBordaCalibrator.fit(scores, ys, denom=self.denom, mode=self.mode)

    def unlearn_reference(
        self,
        ref_id: str,
        recompute_fn: Callable[[str, list[str]], tuple[list[str], float]],
    ) -> dict[str, Any]:
        """Invalidate only candidates whose reference cohort contained `ref_id` and recompute them."""
        affected = sorted(self.ref_to_cands.pop(ref_id, set()))
        for cid in affected:
            entry = self.candidates[cid]
            for old_rid in entry["ref_ids"]:
                if old_rid in self.ref_to_cands:
                    self.ref_to_cands[old_rid].discard(cid)
                    if not self.ref_to_cands[old_rid]:
                        del self.ref_to_cands[old_rid]
            new_refs, new_borda = recompute_fn(cid, [r for r in entry["ref_ids"] if r != ref_id])
            if ref_id in new_refs:
                raise ValueError(f"Recomputed cohort for {cid} still contains deleted reference {ref_id}.")
            self.register_candidate(
                cid,
                y_accept=entry["y"],
                ref_ids=new_refs,
                borda_mean=new_borda,
            )
        return {
            "deleted_ref": ref_id,
            "affected_count": len(affected),
            "total_candidates": len(self.candidates),
            "affected_ids": affected,
            "calibrator": self.fit_calibrator(),
        }


@dataclass(frozen=True)
class ScreeningCertificate:
    """Certified B-TreeWM min-marginal early-stopping certificate."""

    can_stop: bool
    decision: int | None
    p_lo: float
    p_hi: float
    rho_1: float
    rho_0: float
    worst_case_regret: float
    units_evaluated: int
    units_total: int


class MinMarginalScreener:
    """B-TreeWM min-marginal completion bounds and hard Bayes-regret wall screener.

    At epsilon = 0.0, guarantees zero decision flips relative to completing all units.
    At epsilon > 0.0, bounds pointwise expected Bayes regret strictly by <= epsilon.
    """

    def __init__(
        self,
        b: float,
        s: float,
        *,
        prior_shift: float = 0.0,
        protocol_offset: float = 0.0,
        c_fp: float = 1.0,
        c_fn: float = 1.0,
        epsilon: float = 0.0,
    ) -> None:
        if s < 0.0:
            raise ValueError("Monotone slope s must be >= 0.")
        if c_fp <= 0.0 or c_fn <= 0.0:
            raise ValueError("Bayes costs c_fp and c_fn must be > 0.")
        if epsilon < 0.0:
            raise ValueError("Hard regret wall epsilon must be >= 0.")
        self.b = float(b)
        self.s = float(s)
        self.prior_shift = float(prior_shift)
        self.protocol_offset = float(protocol_offset)
        self.c_fp = float(c_fp)
        self.c_fn = float(c_fn)
        self.epsilon = float(epsilon)
        self.tau = float(c_fp / (c_fp + c_fn))

    def evaluate_prefix(self, observed_values: Sequence[float], total_units: int) -> ScreeningCertificate:
        """Compute exact [p_lo, p_hi] completion bounds and regret certificate after t of T units."""
        t = len(observed_values)
        total = int(total_units)
        if t > total or total <= 0:
            raise ValueError(f"Invalid prefix length t={t} for total_units={total}.")
        sum_obs = float(sum(observed_values))
        m_lo = sum_obs / float(total)
        m_hi = (sum_obs + float(total - t)) / float(total)
        eff_shift = self.prior_shift + self.protocol_offset
        p_lo = float(expit(self.b + self.s * m_lo + eff_shift))
        p_hi = float(expit(self.b + self.s * m_hi + eff_shift))

        denom_c = self.c_fp + self.c_fn
        rho_1 = max(0.0, self.c_fp - denom_c * p_lo)
        rho_0 = max(0.0, denom_c * p_hi - self.c_fp)
        wc_regret = min(rho_0, rho_1)

        if self.epsilon == 0.0:
            if p_lo > self.tau:
                return ScreeningCertificate(True, 1, p_lo, p_hi, rho_1, rho_0, 0.0, t, total)
            if p_hi <= self.tau:
                return ScreeningCertificate(True, 0, p_lo, p_hi, rho_1, rho_0, 0.0, t, total)
            return ScreeningCertificate(False, None, p_lo, p_hi, rho_1, rho_0, wc_regret, t, total)

        if wc_regret <= self.epsilon:
            dec = 1 if rho_1 <= rho_0 else 0
            return ScreeningCertificate(True, dec, p_lo, p_hi, rho_1, rho_0, wc_regret, t, total)
        return ScreeningCertificate(False, None, p_lo, p_hi, rho_1, rho_0, wc_regret, t, total)


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute 10-bin Expected Calibration Error (ECE)."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def reliability_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> dict[str, list[float]]:
    """Return reliability diagram bin statistics."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if strategy == "quantile":
        edges = np.unique(np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1)))
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)

    bin_confs, bin_accs, bin_counts = [], [], []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == len(edges) - 2 else y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            bin_confs.append(float(np.mean(y_prob[mask])))
            bin_accs.append(float(np.mean(y_true[mask])))
            bin_counts.append(cnt)
    return {"mean_pred": bin_confs, "empirical_rate": bin_accs, "counts": bin_counts}


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Any,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute point estimate and bootstrap (1-alpha) confidence interval."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    point = float(metric_fn(y_true, y_score))
    vals: list[float] = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        try:
            vals.append(float(metric_fn(yt, y_score[idx])))
        except Exception:
            continue
    if not vals:
        return point, point, point
    lo = float(np.quantile(vals, alpha / 2.0))
    hi = float(np.quantile(vals, 1.0 - alpha / 2.0))
    return point, lo, hi


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    ratings: np.ndarray | None = None,
    true_venue_rate: float | None = None,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Compute comprehensive discrimination & calibration metrics with bootstrap CIs."""
    yt = np.asarray(y_true, dtype=int)
    yp = clip_prob(y_prob)

    auc_pt, auc_lo, auc_hi = bootstrap_ci(yt, yp, roc_auc_score, n_boot=n_boot)
    prauc_pt, prauc_lo, prauc_hi = bootstrap_ci(yt, yp, average_precision_score, n_boot=n_boot)
    brier_pt, brier_lo, brier_hi = bootstrap_ci(yt, yp, brier_score_loss, n_boot=n_boot)
    ece_pt, ece_lo, ece_hi = bootstrap_ci(yt, yp, expected_calibration_error, n_boot=n_boot)
    ll = float(log_loss(yt, yp))

    # Distribution alignment metrics
    emp_rate = float(np.mean(yt))
    pred_rate = float(np.mean(yp))
    ref_rate = float(true_venue_rate) if true_venue_rate is not None else emp_rate

    # Compare predicted probability distribution vs empirical binary/reference distribution
    ks_stat, ks_p = stats.ks_2samp(yp[yt == 1], yp[yt == 0]) if (np.any(yt == 1) and np.any(yt == 0)) else (0.0, 1.0)
    w1_accept_vs_reject = (
        float(stats.wasserstein_distance(yp[yt == 1], yp[yt == 0]))
        if (np.any(yt == 1) and np.any(yt == 0))
        else 0.0
    )

    out: dict[str, Any] = {
        "n": int(len(yt)),
        "empirical_accept_rate": emp_rate,
        "mean_pred_prob": pred_rate,
        "rate_abs_error": abs(pred_rate - ref_rate),
        "roc_auc": auc_pt,
        "roc_auc_ci95": [auc_lo, auc_hi],
        "pr_auc": prauc_pt,
        "pr_auc_ci95": [prauc_lo, prauc_hi],
        "brier": brier_pt,
        "brier_ci95": [brier_lo, brier_hi],
        "ece": ece_pt,
        "ece_ci95": [ece_lo, ece_hi],
        "log_loss": ll,
        "ks_accept_vs_reject": float(ks_stat),
        "ks_pvalue": float(ks_p),
        "wasserstein_accept_vs_reject": w1_accept_vs_reject,
        "reliability": reliability_curve(yt, yp, n_bins=10),
    }

    if ratings is not None:
        r_arr = np.asarray(ratings, dtype=float)
        valid = ~np.isnan(r_arr)
        if np.sum(valid) >= 5:
            rho, p_rho = stats.spearmanr(yp[valid], r_arr[valid])
            out["spearman_rating"] = float(rho)
            out["spearman_pvalue"] = float(p_rho)

    return out


@dataclass
class PriorAdjustedCalibrator:
    """OpenReview-calibrated Bayesian prior-odds acceptance probability model.

    Model:
        logit P(Y=1 | x; pi_v) = logit(pi_v) - logit(pi_train) + intercept + w^T ((x - mu) / sd)

    Because the log-likelihood ratio is decoupled from the training prevalence pi_train,
    transferring to ANY target venue with acceptance rate pi_v requires zero retraining.
    """

    feature_names: list[str]
    feature_means: list[float]
    feature_stds: list[float]
    weights: list[float]
    intercept: float
    train_prevalence: float
    c_reg: float = 1.0
    temperature: float = 1.0
    train_noise_ratio: float = 2.73
    train_n_reviewers: float = 3.8
    ai_noise_var: float = 0.80
    boot_weights: list[list[float]] = field(default_factory=list)
    boot_intercepts: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    prior_centered_temperature: bool = False

    @staticmethod
    def _fit_monotone_logistic(
        Xs: np.ndarray,
        y: np.ndarray,
        c_reg: float,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        """Fit L2-regularized logistic regression with non-negative monotonic weights w >= 0."""
        n, d = Xs.shape
        l2 = 1.0 / max(c_reg, 1e-6)
        sw = np.ones(n, dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        sw = sw * (n / max(float(np.sum(sw)), 1e-12))

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:d]
            b = params[d]
            z = Xs @ w + b
            # Numerically stable weighted logistic loss
            ll = float(np.sum(sw * (np.logaddexp(0.0, z) - y * z)))
            reg = 0.5 * l2 * float(np.sum(w * w))
            p = expit(z)
            diff = sw * (p - y)
            grad_w = Xs.T @ diff + l2 * w
            grad_b = float(np.sum(diff))
            return float(ll + reg), np.append(grad_w, grad_b)

        init = np.zeros(d + 1, dtype=float)
        w_prev = float(np.sum(sw * y) / max(float(np.sum(sw)), 1e-12))
        init[d] = float(logit(np.clip(w_prev, 1e-4, 1.0 - 1e-4)))
        bounds = [(0.0, None)] * d + [(None, None)]
        res = optimize.minimize(
            loss_and_grad,
            init,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 500},
        )
        return res.x[:d], float(res.x[d])

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str] | tuple[str, ...] = FEATURE_COLUMNS,
        *,
        sample_weight: np.ndarray | None = None,
        c_grid: tuple[float, ...] = (0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0),
        n_boot: int = 200,
        seed: int = 42,
        train_noise_ratio: float = 2.73,
        train_n_reviewers: float = 3.8,
        metadata: dict[str, Any] | None = None,
    ) -> "PriorAdjustedCalibrator":
        """Fit monotonic (w >= 0) L2-regularized logistic calibration with CV-tuned regularization."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        n = len(y)
        sw = np.ones(n, dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        sw_norm = sw / max(float(np.sum(sw)), 1e-12)
        means = np.sum(X * sw_norm[:, None], axis=0)
        stds = np.sqrt(np.sum(((X - means) ** 2) * sw_norm[:, None], axis=0))
        stds = np.where(stds < 1e-6, 1.0, stds)
        Xs = (X - means) / stds

        train_prev = float(np.clip(np.sum(y * sw_norm), 1e-4, 1.0 - 1e-4))

        # Select C by stratified 5-fold CV minimizing weighted log-loss
        n_splits = min(5, int(np.sum(y == 1)), int(np.sum(y == 0)))
        best_c = 0.5
        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            best_ll = float("inf")
            for c_val in c_grid:
                oof = np.zeros(n, dtype=float)
                for tr, va in skf.split(Xs, y):
                    w_cv, b_cv = cls._fit_monotone_logistic(Xs[tr], y[tr], c_val, sample_weight=sw[tr])
                    oof[va] = expit(Xs[va] @ w_cv + b_cv)
                ll = float(log_loss(y, clip_prob(oof), sample_weight=sw))
                if ll < best_ll:
                    best_ll = ll
                    best_c = c_val

        w_arr, b = cls._fit_monotone_logistic(Xs, y, best_c, sample_weight=sw)
        w = w_arr.tolist()

        # Bootstrap ensemble for epistemic CI propagation
        rng = np.random.default_rng(seed)
        boot_w: list[list[float]] = []
        boot_b: list[float] = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yb = y[idx]
            if len(np.unique(yb)) < 2:
                continue
            wb, bb = cls._fit_monotone_logistic(Xs[idx], yb, best_c, sample_weight=sw[idx])
            boot_w.append(wb.tolist())
            boot_b.append(float(bb))

        return cls(
            feature_names=list(feature_names),
            feature_means=means.tolist(),
            feature_stds=stds.tolist(),
            weights=w,
            intercept=b,
            train_prevalence=train_prev,
            c_reg=best_c,
            temperature=1.0,
            train_noise_ratio=train_noise_ratio,
            train_n_reviewers=train_n_reviewers,
            boot_weights=boot_w,
            boot_intercepts=boot_b,
            metadata=metadata or {},
        )

    @classmethod
    def fit_equal_weight(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str] | tuple[str, ...],
        *,
        active_features: list[str] | tuple[str, ...] | None = None,
        n_boot: int = 200,
        seed: int = 42,
        train_noise_ratio: float = 2.73,
        train_n_reviewers: float = 3.8,
        ai_noise_var: float = 0.80,
        metadata: dict[str, Any] | None = None,
    ) -> "PriorAdjustedCalibrator":
        """Fit a monotone logistic model on the mean of selected standardized features."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        names = list(feature_names)
        active = names if active_features is None else list(active_features)
        if len(set(names)) != len(names) or not active or len(set(active)) != len(active) or not set(active) <= set(names):
            raise ValueError("Active features must be a nonempty, unique subset of unique feature names")
        if y.ndim != 1 or X.shape != (len(y), len(names)) or not np.isfinite(X).all():
            raise ValueError("X must be finite with one row per label and one column per feature")
        if not np.isin(y, [0, 1]).all() or min(np.sum(y == 0), np.sum(y == 1)) < 5:
            raise ValueError("Five-fold stratification requires at least five labels per binary class")
        if n_boot < 0:
            raise ValueError("n_boot must be nonnegative")
        active_idx = [names.index(name) for name in active]
        c_reg = 10.0
        prevalence = float(y.mean())
        prior = float(logit(prevalence))

        def standardize_composite(training: np.ndarray, values: np.ndarray) -> np.ndarray:
            means = training.mean(axis=0)
            stds = np.maximum(training.std(axis=0), 1e-6)
            return ((values - means) / stds)[:, active_idx].mean(axis=1, keepdims=True)

        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.empty(len(y), dtype=float)
        for tr, va in folds.split(X, y):
            slope, intercept = cls._fit_monotone_logistic(standardize_composite(X[tr], X[tr]), y[tr], c_reg)
            oof[va] = standardize_composite(X[tr], X[va]) @ slope + intercept
        temperature = optimize.minimize_scalar(
            lambda t: log_loss(y, expit(prior + (oof - prior) / t)),
            bounds=(0.5, 3.0),
            method="bounded",
        ).x

        z = standardize_composite(X, X)

        def fit_parameters(indices: np.ndarray) -> tuple[list[float], float]:
            slope, intercept = cls._fit_monotone_logistic(z[indices], y[indices], c_reg)
            weights = np.zeros(len(names))
            weights[active_idx] = slope[0] / len(active_idx)
            return weights.tolist(), intercept

        weights, intercept = fit_parameters(np.arange(len(y)))
        # Bootstrap the scalar fit in the same feature coordinates used at prediction time.
        rng = np.random.default_rng(seed)
        boot_weights, boot_intercepts = [], []
        while len(boot_weights) < n_boot:
            indices = rng.integers(0, len(y), size=len(y))
            if np.all(y[indices] == y[indices[0]]):
                continue
            w, b = fit_parameters(indices)
            boot_weights.append(w)
            boot_intercepts.append(b)
        return cls(
            feature_names=names, feature_means=X.mean(axis=0).tolist(),
            feature_stds=np.maximum(X.std(axis=0), 1e-6).tolist(),
            weights=weights, intercept=intercept, train_prevalence=prevalence,
            c_reg=c_reg, temperature=float(temperature), train_noise_ratio=train_noise_ratio,
            train_n_reviewers=train_n_reviewers, ai_noise_var=ai_noise_var,
            boot_weights=boot_weights, boot_intercepts=boot_intercepts,
            metadata=metadata or {}, prior_centered_temperature=True,
        )

    def _temperature_adjusted_llr(self, raw_logit: np.ndarray | float) -> np.ndarray | float:
        prior = float(logit(self.train_prevalence))
        temperature = max(self.temperature, 1e-4)
        if self.prior_centered_temperature:
            return (raw_logit - prior) / temperature
        return raw_logit / temperature - prior

    def venue_noise_gamma(
        self,
        venue_noise_ratio: float | None = None,
        venue_n_reviewers: float | None = None,
    ) -> float:
        """Arbuzov et al. (2026) committee-noise slope multiplier relative to training venue."""
        if venue_noise_ratio is None or venue_n_reviewers is None:
            return 1.0
        comm_tr = self.train_noise_ratio / max(self.train_n_reviewers, 1.0)
        comm_va = float(venue_noise_ratio) / max(float(venue_n_reviewers), 1.0)
        return float(np.sqrt((self.ai_noise_var + comm_tr) / (self.ai_noise_var + comm_va)))

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        means = np.asarray(self.feature_means, dtype=float)
        stds = np.asarray(self.feature_stds, dtype=float)
        return (np.asarray(X, dtype=float) - means) / stds

    def predict_log_likelihood_ratio(
        self,
        X: np.ndarray,
        *,
        venue_noise_ratio: float | None = None,
        venue_n_reviewers: float | None = None,
    ) -> np.ndarray:
        """Compute estimated log-likelihood ratio log(p(x|Y=1)/p(x|Y=0)), optionally noise-adjusted."""
        Xs = self._standardize(X)
        w = np.asarray(self.weights, dtype=float)
        llr = self._temperature_adjusted_llr(self.intercept + Xs @ w)
        gamma = self.venue_noise_gamma(venue_noise_ratio, venue_n_reviewers)
        return llr * gamma

    def predict_proba(
        self,
        X: np.ndarray,
        venue_accept_rate: float | None = None,
        *,
        venue_noise_ratio: float | None = None,
        venue_n_reviewers: float | None = None,
        recency_logit_offset: float = 0.0,
    ) -> np.ndarray:
        """Predict calibrated P(Accept | x; pi_v, v_v, m_v) with prior-odds, noise, & recency adjustment."""
        pi_v = self.train_prevalence if venue_accept_rate is None else float(venue_accept_rate)
        pi_v = float(np.clip(pi_v, 1e-4, 1.0 - 1e-4))
        llr = self.predict_log_likelihood_ratio(
            X, venue_noise_ratio=venue_noise_ratio, venue_n_reviewers=venue_n_reviewers
        )
        return expit(float(logit(pi_v)) + llr + float(recency_logit_offset))

    def predict_with_ci(
        self,
        feature_dict: dict[str, float],
        *,
        venue_accept_rate: float,
        venue_noise_ratio: float | None = None,
        venue_n_reviewers: float | None = None,
        recency_logit_offset: float = 0.0,
        k_refs: int = 10,
        perm_std_overall: float = 0.0,
        alpha: float = 0.10,
        n_mc: int = 1000,
        seed: int = 42,
    ) -> dict[str, float]:
        """Predict calibrated P(Accept) and (1-alpha) CI propagating epistemic + finite-K + perm uncertainty."""
        x = np.array([[float(feature_dict[f]) for f in self.feature_names]], dtype=float)
        point = float(
            self.predict_proba(
                x,
                venue_accept_rate=venue_accept_rate,
                venue_noise_ratio=venue_noise_ratio,
                venue_n_reviewers=venue_n_reviewers,
                recency_logit_offset=recency_logit_offset,
            )[0]
        )

        rng = np.random.default_rng(seed)
        pi_v = float(np.clip(venue_accept_rate, 1e-4, 1.0 - 1e-4))
        gamma = self.venue_noise_gamma(venue_noise_ratio, venue_n_reviewers)
        logit_pi_v = float(logit(pi_v))

        # Finite-K sampling std for rank percentile r: sqrt(r*(1-r)/K)
        r_ov = float(np.clip(feature_dict.get("r_overall", 0.5), 0.05, 0.95))
        sigma_k = float(np.sqrt(r_ov * (1.0 - r_ov) / max(k_refs, 1)))
        sigma_total_r = float(np.sqrt(sigma_k**2 + perm_std_overall**2))

        samples: list[float] = []
        n_boot = len(self.boot_weights)
        means = np.asarray(self.feature_means, dtype=float)
        stds = np.asarray(self.feature_stds, dtype=float)

        for _ in range(n_mc):
            x_mc = x[0].copy()
            eps_r = rng.normal(0.0, sigma_total_r)
            for idx, fname in enumerate(self.feature_names):
                if fname.startswith("r_"):
                    x_mc[idx] = float(np.clip(x_mc[idx] + eps_r, 0.0, 1.0))
                elif fname in ("pl_margin", "rel_score_z"):
                    x_mc[idx] += rng.normal(0.0, max(0.15, sigma_total_r))
                elif fname in ("champion_delta", "veto_delta"):
                    x_mc[idx] += rng.normal(0.0, 0.08)
                elif fname == "pw_win_rate":
                    x_mc[idx] = float(np.clip(x_mc[idx] + rng.normal(0.0, 0.12), 0.0, 1.0))
                elif fname == "pw_margin_mean":
                    x_mc[idx] += rng.normal(0.0, 0.35)

            xs_mc = (x_mc - means) / stds
            if n_boot > 0:
                b_idx = int(rng.integers(0, n_boot))
                w_b = np.asarray(self.boot_weights[b_idx], dtype=float)
                int_b = float(self.boot_intercepts[b_idx])
            else:
                w_b = np.asarray(self.weights, dtype=float)
                int_b = float(self.intercept)

            llr_mc = self._temperature_adjusted_llr(int_b + float(xs_mc @ w_b)) * gamma
            p_mc = float(expit(logit_pi_v + llr_mc + float(recency_logit_offset)))
            samples.append(p_mc)

        lo = float(np.quantile(samples, alpha / 2.0))
        hi = float(np.quantile(samples, 1.0 - alpha / 2.0))
        eff_v = self.train_noise_ratio if venue_noise_ratio is None else float(venue_noise_ratio)
        eff_m = self.train_n_reviewers if venue_n_reviewers is None else float(venue_n_reviewers)
        p_orac = oracle_merit_probability(
            point, pi_v, venue_noise_ratio=eff_v, venue_n_reviewers=eff_m, ai_noise_var=self.ai_noise_var
        )
        orac_lo = oracle_merit_probability(
            lo, pi_v, venue_noise_ratio=eff_v, venue_n_reviewers=eff_m, ai_noise_var=self.ai_noise_var
        )
        orac_hi = oracle_merit_probability(
            hi, pi_v, venue_noise_ratio=eff_v, venue_n_reviewers=eff_m, ai_noise_var=self.ai_noise_var
        )
        return {
            "p_accept": p_orac,
            "ci_low": orac_lo,
            "ci_high": orac_hi,
            "p_oracle": p_orac,
            "oracle_ci_low": orac_lo,
            "oracle_ci_high": orac_hi,
            "p_single_shot": point,
            "single_shot_ci_low": lo,
            "single_shot_ci_high": hi,
            "ci_level": 1.0 - alpha,
            "venue_accept_rate": pi_v,
            "venue_noise_gamma": gamma,
            "recency_logit_offset": float(recency_logit_offset),
            "positioning": classify_positioning(
                p_orac,
                pi_v,
                p_single_shot=point,
                venue_noise_ratio=eff_v,
                venue_n_reviewers=eff_m,
                ai_noise_var=self.ai_noise_var,
            ),
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PriorAdjustedCalibrator":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


def predict_fused_with_ci(
    listwise_cal: PriorAdjustedCalibrator,
    pairwise_cal: PriorAdjustedCalibrator,
    listwise_features: dict[str, float],
    pairwise_features: dict[str, float],
    *,
    venue_accept_rate: float,
    alpha_pw: float = 0.35,
    venue_noise_ratio: float | None = None,
    venue_n_reviewers: float | None = None,
    recency_logit_offset: float = 0.0,
    k_refs: int = 10,
    perm_std_overall: float = 0.0,
    alpha: float = 0.10,
    n_mc: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Fuse listwise and direct-pairwise log-likelihood ratios with Arbuzov noise scaling and MC CI."""
    alpha_pw = float(np.clip(alpha_pw, 0.0, 1.0))
    pi_v = float(np.clip(venue_accept_rate, 1e-4, 1.0 - 1e-4))
    logit_pi_v = float(logit(pi_v))

    x_lw = np.array([[float(listwise_features[f]) for f in listwise_cal.feature_names]], dtype=float)
    x_pw = np.array([[float(pairwise_features[f]) for f in pairwise_cal.feature_names]], dtype=float)

    llr_lw = float(
        listwise_cal.predict_log_likelihood_ratio(
            x_lw, venue_noise_ratio=venue_noise_ratio, venue_n_reviewers=venue_n_reviewers
        )[0]
    )
    llr_pw = float(
        pairwise_cal.predict_log_likelihood_ratio(
            x_pw, venue_noise_ratio=venue_noise_ratio, venue_n_reviewers=venue_n_reviewers
        )[0]
    )
    rec_off = float(recency_logit_offset)
    llr_fused = (1.0 - alpha_pw) * llr_lw + alpha_pw * llr_pw + rec_off
    point = float(expit(logit_pi_v + llr_fused))
    p_lw = float(expit(logit_pi_v + llr_lw + rec_off))
    p_pw = float(expit(logit_pi_v + llr_pw + rec_off))

    gamma_lw = listwise_cal.venue_noise_gamma(venue_noise_ratio, venue_n_reviewers)
    gamma_pw = pairwise_cal.venue_noise_gamma(venue_noise_ratio, venue_n_reviewers)

    r_ov = float(np.clip(listwise_features.get("r_overall", 0.5), 0.05, 0.95))
    sigma_k = float(np.sqrt(r_ov * (1.0 - r_ov) / max(k_refs, 1)))
    sigma_total_r = float(np.sqrt(sigma_k**2 + perm_std_overall**2))

    rng = np.random.default_rng(seed)
    means_lw = np.asarray(listwise_cal.feature_means, dtype=float)
    stds_lw = np.asarray(listwise_cal.feature_stds, dtype=float)
    means_pw = np.asarray(pairwise_cal.feature_means, dtype=float)
    stds_pw = np.asarray(pairwise_cal.feature_stds, dtype=float)
    nb_lw = len(listwise_cal.boot_weights)
    nb_pw = len(pairwise_cal.boot_weights)

    samples: list[float] = []
    for _ in range(n_mc):
        xl = x_lw[0].copy()
        eps_r = rng.normal(0.0, sigma_total_r)
        for idx, fname in enumerate(listwise_cal.feature_names):
            if fname.startswith("r_"):
                xl[idx] = float(np.clip(xl[idx] + eps_r, 0.0, 1.0))
            elif fname in ("pl_margin", "rel_score_z"):
                xl[idx] += rng.normal(0.0, max(0.15, sigma_total_r))
            elif fname in ("champion_delta", "veto_delta"):
                xl[idx] += rng.normal(0.0, 0.08)

        xp = x_pw[0].copy()
        for idx, fname in enumerate(pairwise_cal.feature_names):
            if fname == "pw_win_rate":
                xp[idx] = float(np.clip(xp[idx] + rng.normal(0.0, 0.12), 0.0, 1.0))
            elif fname == "pw_margin_mean":
                xp[idx] += rng.normal(0.0, 0.35)

        xsl = (xl - means_lw) / stds_lw
        xsp = (xp - means_pw) / stds_pw

        if nb_lw > 0:
            bi = int(rng.integers(0, nb_lw))
            wl = np.asarray(listwise_cal.boot_weights[bi], dtype=float)
            bl = float(listwise_cal.boot_intercepts[bi])
        else:
            wl = np.asarray(listwise_cal.weights, dtype=float)
            bl = float(listwise_cal.intercept)

        if nb_pw > 0:
            bi = int(rng.integers(0, nb_pw))
            wp = np.asarray(pairwise_cal.boot_weights[bi], dtype=float)
            bp = float(pairwise_cal.boot_intercepts[bi])
        else:
            wp = np.asarray(pairwise_cal.weights, dtype=float)
            bp = float(pairwise_cal.intercept)

        ll_mc = listwise_cal._temperature_adjusted_llr(bl + float(xsl @ wl)) * gamma_lw
        lp_mc = pairwise_cal._temperature_adjusted_llr(bp + float(xsp @ wp)) * gamma_pw
        samples.append(float(expit(logit_pi_v + (1.0 - alpha_pw) * ll_mc + alpha_pw * lp_mc + rec_off)))

    lo = float(np.quantile(samples, alpha / 2.0))
    hi = float(np.quantile(samples, 1.0 - alpha / 2.0))
    eff_v = listwise_cal.train_noise_ratio if venue_noise_ratio is None else float(venue_noise_ratio)
    eff_m = listwise_cal.train_n_reviewers if venue_n_reviewers is None else float(venue_n_reviewers)
    p_orac = oracle_merit_probability(
        point, pi_v, venue_noise_ratio=eff_v, venue_n_reviewers=eff_m, ai_noise_var=listwise_cal.ai_noise_var
    )
    orac_lo = oracle_merit_probability(
        lo, pi_v, venue_noise_ratio=eff_v, venue_n_reviewers=eff_m, ai_noise_var=listwise_cal.ai_noise_var
    )
    orac_hi = oracle_merit_probability(
        hi, pi_v, venue_noise_ratio=eff_v, venue_n_reviewers=eff_m, ai_noise_var=listwise_cal.ai_noise_var
    )
    p_lw_orac = oracle_merit_probability(
        p_lw, pi_v, venue_noise_ratio=eff_v, venue_n_reviewers=eff_m, ai_noise_var=listwise_cal.ai_noise_var
    )
    p_pw_orac = oracle_merit_probability(
        p_pw, pi_v, venue_noise_ratio=eff_v, venue_n_reviewers=eff_m, ai_noise_var=listwise_cal.ai_noise_var
    )
    return {
        "p_accept": p_orac,
        "ci_low": orac_lo,
        "ci_high": orac_hi,
        "p_oracle": p_orac,
        "oracle_ci_low": orac_lo,
        "oracle_ci_high": orac_hi,
        "p_single_shot": point,
        "single_shot_ci_low": lo,
        "single_shot_ci_high": hi,
        "ci_level": 1.0 - alpha,
        "venue_accept_rate": pi_v,
        "venue_noise_gamma": gamma_lw,
        "recency_logit_offset": rec_off,
        "p_listwise": p_lw_orac,
        "p_pairwise": p_pw_orac,
        "p_listwise_single_shot": p_lw,
        "p_pairwise_single_shot": p_pw,
        "alpha_pw": alpha_pw,
        "positioning": classify_positioning(
            p_orac,
            pi_v,
            p_single_shot=point,
            venue_noise_ratio=eff_v,
            venue_n_reviewers=eff_m,
            ai_noise_var=listwise_cal.ai_noise_var,
        ),
    }


def compute_vh_contribution_features(features: dict[str, float]) -> dict[str, float]:
    """Derive strictly monotone Value x Credibility (V, H, U_harm, U_geom) features from ranking metrics."""
    r_v = float(np.clip(features.get("r_V", features.get("r_novelty", 0.5)), 0.01, 0.99))
    r_m = float(np.clip(features.get("r_methodology", features.get("r_H", 0.5)), 0.01, 0.99))
    r_e = float(np.clip(features.get("r_experiments", features.get("r_H", 0.5)), 0.01, 0.99))
    r_h = float(np.clip(features.get("r_H", 0.5 * (r_m + r_e)), 0.01, 0.99))
    r_vt = float(np.clip(features.get("r_veto_resistance", r_h), 0.01, 0.99))
    low, mid, _ = sorted((r_v, r_m, r_e))
    r_min_core = 0.5 * low + 0.5 * mid
    u_harm = float(2.0 * r_v * r_h / max(r_v + r_h, 1e-6))
    u_geom = float(np.sqrt(r_v * r_h))
    return {
        **features,
        "r_overall": float(features.get("r_overall", 0.5)),
        "r_V": r_v,
        "r_H": r_h,
        "r_methodology": r_m,
        "r_experiments": r_e,
        "r_veto_resistance": r_vt,
        "r_min_core": float(features.get("r_min_core", r_min_core)),
        "u_vh_harm": u_harm,
        "u_vh_geom": u_geom,
        "u_vh_prod": float(r_v * r_h),
        "value_credibility_gap": abs(r_v - r_h),
        "pl_margin": float(features.get("pl_margin", 0.0)),
    }


def compute_feature_support(
    X: np.ndarray,
    feature_names: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Summarize min/max and quantile support bounds from training feature matrix X."""
    arr = np.asarray(X, dtype=float)
    out: dict[str, dict[str, float]] = {}
    for idx, fname in enumerate(feature_names):
        col = arr[:, idx]
        out[str(fname)] = {
            "min": float(np.min(col)),
            "max": float(np.max(col)),
            "q05": float(np.quantile(col, 0.05)),
            "q95": float(np.quantile(col, 0.95)),
        }
    return out


DEFAULT_V41_FEATURE_SUPPORT: dict[str, dict[str, float]] = {
    "r_overall": {"min": 0.0, "max": 1.0, "q05": 0.0, "q95": 1.0},
    "r_V": {"min": 0.01, "max": 0.99, "q05": 0.01, "q95": 0.99},
    "u_vh_harm": {"min": 0.01, "max": 0.99, "q05": 0.05, "q95": 0.90},
    "r_experiments": {"min": 0.0, "max": 1.0, "q05": 0.0, "q95": 1.0},
    "pl_margin": {"min": -6.849, "max": 3.286, "q05": -3.15, "q95": 2.10},
}


_BOUNDED_01_FEATURES: frozenset[str] = frozenset(
    {
        "r_overall",
        "r_novelty",
        "r_methodology",
        "r_experiments",
        "r_clarity",
        "r_veto_resistance",
        "r_min_core",
        "r_V",
        "r_H",
        "u_vh_harm",
        "u_vh_geom",
        "u_vh_prod",
        "pw_win_rate",
    }
)


def check_calibration_support(
    features: dict[str, float],
    support_bounds: dict[str, dict[str, float]] | None = None,
) -> list[str]:
    """Return human-readable warnings when input features extrapolate outside training support."""
    bounds = support_bounds or DEFAULT_V41_FEATURE_SUPPORT
    warnings: list[str] = []
    for fname, lims in bounds.items():
        if fname not in features:
            continue
        val = float(features[fname])
        if fname in _BOUNDED_01_FEATURES:
            lo, hi = 0.0, 1.0
        else:
            lo = float(lims.get("min", -float("inf")))
            hi = float(lims.get("max", float("inf")))
        if val < lo - 1e-6:
            warnings.append(f"{fname}={val:.3f} < train min {lo:.3f} (extrapolation)")
        elif val > hi + 1e-6:
            warnings.append(f"{fname}={val:.3f} > train max {hi:.3f} (extrapolation)")
    return warnings


V41_TOY_GUARD_LAMBDA: float = 4.0
V41_TOY_GUARD_FUSED_CAP: float = 0.65


def compute_v41_toy_guard(
    r_V: float,
    r_H: float,
    *,
    lam: float = V41_TOY_GUARD_LAMBDA,
) -> float:
    """C^1-smooth Hermite scissor-gap damping factor for Safe-Toy inflation in v4_1.

    Identically ``1.0`` whenever ``r_V >= 0.55`` or ``r_H - r_V <= 0.25``. As ``r_V`` drops below
    ``0.55`` with high cleanliness-minus-value excess ``r_H - r_V > 0.25``, smoothly decays using
    a cubic Hermite ramp ``t^2 * (3 - 2*t)`` on ``t = clip((0.55 - r_V) / 0.15, 0, 1)``.
    """
    rv = float(np.clip(r_V, 0.0, 1.0))
    rh = float(np.clip(r_H, 0.0, 1.0))
    t = float(np.clip((0.55 - rv) / 0.15, 0.0, 1.0))
    smooth_ramp = t * t * (3.0 - 2.0 * t)
    scissor_excess = max(0.0, rh - rv - 0.25)
    return float(np.exp(-float(lam) * smooth_ramp * (1.0 - rv) * scissor_excess))


def fuse_v41_llrs(
    llr_lw: float,
    llr_pw: float,
    *,
    r_V: float,
    r_H: float,
    alpha_pw_eff: float,
    recency_logit_offset: float = 0.0,
    lam: float = V41_TOY_GUARD_LAMBDA,
    c_max: float = V41_TOY_GUARD_FUSED_CAP,
) -> tuple[float, float, float]:
    """Fuse listwise and pairwise v4_1 log-likelihood ratios with smooth Safe-Toy protection.

    Returns ``(llr_fused, llr_pw_eff, toy_guard_factor)``.
    """
    toy_guard = compute_v41_toy_guard(r_V, r_H, lam=lam)
    lp = float(llr_pw)
    llr_pw_eff = lp * toy_guard if lp > 0.0 else lp
    a_pw = float(np.clip(alpha_pw_eff, 0.0, 1.0))
    raw_fused = (1.0 - a_pw) * float(llr_lw) + a_pw * llr_pw_eff
    if raw_fused > 0.0 and c_max > 0.0 and toy_guard < 1.0:
        eff_fused = raw_fused * (1.0 - float(c_max) * (1.0 - toy_guard))
    else:
        eff_fused = raw_fused
    return float(eff_fused + float(recency_logit_offset)), float(llr_pw_eff), float(toy_guard)


def predict_v41_fused_with_ci(
    listwise_cal: PriorAdjustedCalibrator,
    pairwise_cal: PriorAdjustedCalibrator,
    listwise_features: dict[str, float],
    pairwise_features: dict[str, float],
    *,
    venue_accept_rate: float,
    alpha_pw: float = 0.35,
    venue_noise_ratio: float | None = None,
    venue_n_reviewers: float | None = None,
    recency_logit_offset: float = 0.0,
    k_refs: int = 10,
    perm_std_overall: float = 0.0,
    swap_consistency_rate: float = 1.0,
    cycle_diagnostics: dict[str, Any] | None = None,
    escalated: bool = False,
    escalation_reasons: Sequence[str] | None = None,
    alpha: float = 0.10,
    n_mc: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """V x H interaction & conflict-aware Bayesian fusion for v4_1 with CI inflation and support guards."""
    vh = compute_vh_contribution_features(listwise_features)
    support_meta = (listwise_cal.metadata or {}).get("feature_support") or DEFAULT_V41_FEATURE_SUPPORT
    support_warnings = check_calibration_support(vh, support_meta)

    pi_v = float(np.clip(venue_accept_rate, 1e-4, 1.0 - 1e-4))
    logit_pi_v = float(logit(pi_v))

    x_lw = np.array([[float(vh[f]) for f in listwise_cal.feature_names]], dtype=float)
    x_pw = np.array([[float(pairwise_features[f]) for f in pairwise_cal.feature_names]], dtype=float)

    llr_lw = float(
        listwise_cal.predict_log_likelihood_ratio(
            x_lw, venue_noise_ratio=venue_noise_ratio, venue_n_reviewers=venue_n_reviewers
        )[0]
    )
    llr_pw = float(
        pairwise_cal.predict_log_likelihood_ratio(
            x_pw, venue_noise_ratio=venue_noise_ratio, venue_n_reviewers=venue_n_reviewers
        )[0]
    )

    swap_cons = float(np.clip(swap_consistency_rate, 0.0, 1.0))
    alpha_pw_base = float(np.clip(alpha_pw, 0.0, 1.0))
    alpha_pw_eff = alpha_pw_base * (0.5 + 0.5 * swap_cons)

    rec_off = float(recency_logit_offset)
    llr_fused, llr_pw_eff, toy_guard_factor = fuse_v41_llrs(
        llr_lw,
        llr_pw,
        r_V=vh["r_V"],
        r_H=vh["r_H"],
        alpha_pw_eff=alpha_pw_eff,
        recency_logit_offset=rec_off,
    )
    point = float(expit(logit_pi_v + llr_fused))
    p_lw = float(expit(logit_pi_v + llr_lw + rec_off))
    p_pw = float(expit(logit_pi_v + llr_pw_eff + rec_off))

    gamma_lw = listwise_cal.venue_noise_gamma(venue_noise_ratio, venue_n_reviewers)
    gamma_pw = pairwise_cal.venue_noise_gamma(venue_noise_ratio, venue_n_reviewers)

    ov_cycles = int(((cycle_diagnostics or {}).get("overall") or {}).get("condorcet_3cycles", 0))
    val_cycles = int(((cycle_diagnostics or {}).get("novelty") or {}).get("condorcet_3cycles", 0))
    llr_gap = abs(llr_lw - llr_pw)
    ci_inflation = 1.0 + 0.35 * (1.0 - swap_cons) + (0.15 if llr_gap > 1.2 else 0.0) + (0.12 if (ov_cycles + val_cycles) > 0 else 0.0)

    r_ov = float(np.clip(vh.get("r_overall", 0.5), 0.05, 0.95))
    sigma_k = float(np.sqrt(r_ov * (1.0 - r_ov) / max(k_refs, 1)))
    sigma_total_r = float(np.sqrt(sigma_k**2 + perm_std_overall**2)) * ci_inflation

    rng = np.random.default_rng(seed)
    means_lw = np.asarray(listwise_cal.feature_means, dtype=float)
    stds_lw = np.asarray(listwise_cal.feature_stds, dtype=float)
    means_pw = np.asarray(pairwise_cal.feature_means, dtype=float)
    stds_pw = np.asarray(pairwise_cal.feature_stds, dtype=float)
    nb_lw = len(listwise_cal.boot_weights)
    nb_pw = len(pairwise_cal.boot_weights)

    samples: list[float] = []
    pw_std_win = 0.12 * (1.0 + 0.75 * (1.0 - swap_cons))
    pw_std_margin = 0.35 * (1.0 + 0.75 * (1.0 - swap_cons))
    for _ in range(n_mc):
        eps_common = rng.normal(0.0, 0.85 * sigma_total_r)
        vh_mc = dict(vh)
        vh_mc.pop("r_min_core", None)
        eps_map = {
            "r_overall": eps_common + rng.normal(0.0, 0.35 * sigma_total_r),
            "r_V": eps_common + rng.normal(0.0, 0.35 * sigma_total_r),
            "r_methodology": eps_common + rng.normal(0.0, 0.35 * sigma_total_r),
            "r_experiments": eps_common + rng.normal(0.0, 0.35 * sigma_total_r),
        }
        for rk, eps_k in eps_map.items():
            if rk in vh_mc:
                vh_mc[rk] = float(np.clip(vh_mc[rk] + eps_k, 0.01, 0.99))
        vh_mc["r_novelty"] = vh_mc["r_V"]
        vh_mc["r_H"] = 0.5 * (vh_mc["r_methodology"] + vh_mc["r_experiments"])
        vh_mc = compute_vh_contribution_features(vh_mc)
        vh_mc["pl_margin"] = vh["pl_margin"] + rng.normal(0.0, max(0.15, sigma_total_r))
        xl = np.array([float(vh_mc[f]) for f in listwise_cal.feature_names], dtype=float)

        xp = x_pw[0].copy()
        for idx, fname in enumerate(pairwise_cal.feature_names):
            if fname == "pw_win_rate":
                xp[idx] = float(np.clip(xp[idx] + rng.normal(0.0, pw_std_win), 0.0, 1.0))
            elif fname == "pw_margin_mean":
                xp[idx] += rng.normal(0.0, pw_std_margin)

        xsl = (xl - means_lw) / stds_lw
        xsp = (xp - means_pw) / stds_pw

        if nb_lw > 0:
            bi = int(rng.integers(0, nb_lw))
            wl = np.asarray(listwise_cal.boot_weights[bi], dtype=float)
            bl = float(listwise_cal.boot_intercepts[bi])
        else:
            wl = np.asarray(listwise_cal.weights, dtype=float)
            bl = float(listwise_cal.intercept)

        if nb_pw > 0:
            bi = int(rng.integers(0, nb_pw))
            wp = np.asarray(pairwise_cal.boot_weights[bi], dtype=float)
            bp = float(pairwise_cal.boot_intercepts[bi])
        else:
            wp = np.asarray(pairwise_cal.weights, dtype=float)
            bp = float(pairwise_cal.intercept)

        ll_mc = listwise_cal._temperature_adjusted_llr(bl + float(xsl @ wl)) * gamma_lw
        lp_mc = pairwise_cal._temperature_adjusted_llr(bp + float(xsp @ wp)) * gamma_pw
        fused_mc, _, _ = fuse_v41_llrs(
            ll_mc,
            lp_mc,
            r_V=vh_mc["r_V"],
            r_H=vh_mc["r_H"],
            alpha_pw_eff=alpha_pw_eff,
            recency_logit_offset=rec_off,
        )
        samples.append(float(expit(logit_pi_v + fused_mc)))

    lo = float(np.quantile(samples, alpha / 2.0))
    hi = float(np.quantile(samples, 1.0 - alpha / 2.0))
    eff_v = listwise_cal.train_noise_ratio if venue_noise_ratio is None else float(venue_noise_ratio)
    eff_m = listwise_cal.train_n_reviewers if venue_n_reviewers is None else float(venue_n_reviewers)
    p_orac = oracle_merit_probability(
        point, pi_v, venue_noise_ratio=eff_v, venue_n_reviewers=eff_m, ai_noise_var=listwise_cal.ai_noise_var
    )
    orac_lo = oracle_merit_probability(
        lo, pi_v, venue_noise_ratio=eff_v, venue_n_reviewers=eff_m, ai_noise_var=listwise_cal.ai_noise_var
    )
    orac_hi = oracle_merit_probability(
        hi, pi_v, venue_noise_ratio=eff_v, venue_n_reviewers=eff_m, ai_noise_var=listwise_cal.ai_noise_var
    )
    p_lw_orac = oracle_merit_probability(
        p_lw, pi_v, venue_noise_ratio=eff_v, venue_n_reviewers=eff_m, ai_noise_var=listwise_cal.ai_noise_var
    )
    p_pw_orac = oracle_merit_probability(
        p_pw, pi_v, venue_noise_ratio=eff_v, venue_n_reviewers=eff_m, ai_noise_var=listwise_cal.ai_noise_var
    )
    return {
        "p_accept": p_orac,
        "ci_low": orac_lo,
        "ci_high": orac_hi,
        "p_oracle": p_orac,
        "oracle_ci_low": orac_lo,
        "oracle_ci_high": orac_hi,
        "p_single_shot": point,
        "single_shot_ci_low": lo,
        "single_shot_ci_high": hi,
        "ci_level": 1.0 - alpha,
        "venue_accept_rate": pi_v,
        "venue_noise_gamma": gamma_lw,
        "recency_logit_offset": rec_off,
        "p_listwise": p_lw_orac,
        "p_pairwise": p_pw_orac,
        "p_listwise_single_shot": p_lw,
        "p_pairwise_single_shot": p_pw,
        "alpha_pw": round(alpha_pw_eff, 4),
        "alpha_pw_requested": alpha_pw_base,
        "expected_scientific_contribution": round(vh["u_vh_harm"], 4),
        "value_percentile": round(vh["r_V"], 4),
        "credibility_percentile": round(vh["r_H"], 4),
        "value_credibility_gap": round(vh["value_credibility_gap"], 4),
        "toy_guard_factor": round(toy_guard_factor, 4),
        "support_warnings": support_warnings,
        "conflict_diagnostics": {
            "llr_listwise": round(llr_lw, 4),
            "llr_pairwise_raw": round(llr_pw, 4),
            "llr_pairwise_effective": round(llr_pw_eff, 4),
            "llr_gap": round(llr_gap, 4),
            "swap_consistency_rate": round(swap_cons, 4),
            "stage_b_condorcet_3cycles": ov_cycles + val_cycles,
            "escalated_to_isolated_c": bool(escalated),
            "escalation_reasons": list(escalation_reasons or []),
            "ci_inflation_factor": round(ci_inflation, 4),
        },
        "positioning": classify_positioning(
            p_orac,
            pi_v,
            p_single_shot=point,
            venue_noise_ratio=eff_v,
            venue_n_reviewers=eff_m,
            ai_noise_var=listwise_cal.ai_noise_var,
        ),
    }


class BetaCalibrator:
    """Beta calibration on 1D rank percentile r in (0, 1): logit p = a*log(r) - b*log(1-r) + c."""

    def __init__(self) -> None:
        self._clf = LogisticRegression(C=10.0, max_iter=1000)
        self.train_prevalence = 0.5

    @staticmethod
    def _transform(r: np.ndarray) -> np.ndarray:
        rc = clip_prob(r, eps=1e-3)
        return np.column_stack([np.log(rc), -np.log(1.0 - rc)])

    def fit(self, r: np.ndarray, y: np.ndarray) -> "BetaCalibrator":
        self.train_prevalence = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        self._clf.fit(self._transform(r), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, r: np.ndarray, venue_accept_rate: float | None = None) -> np.ndarray:
        pi_v = self.train_prevalence if venue_accept_rate is None else float(venue_accept_rate)
        raw_logit = self._clf.decision_function(self._transform(r))
        return expit(float(logit(pi_v) - logit(self.train_prevalence)) + raw_logit)


class IsotonicPriorCalibrator:
    """Monotone isotonic calibration on 1D rank percentile with optional prior-odds shift."""

    def __init__(self) -> None:
        self._iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
        self.train_prevalence = 0.5

    def fit(self, r: np.ndarray, y: np.ndarray) -> "IsotonicPriorCalibrator":
        self.train_prevalence = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        self._iso.fit(np.asarray(r, dtype=float), np.asarray(y, dtype=float))
        return self

    def predict_proba(self, r: np.ndarray, venue_accept_rate: float | None = None) -> np.ndarray:
        p = clip_prob(self._iso.predict(np.asarray(r, dtype=float)), eps=1e-3)
        if venue_accept_rate is None:
            return p
        pi_v = float(np.clip(venue_accept_rate, 1e-4, 1.0 - 1e-4))
        return expit(float(logit(pi_v) - logit(self.train_prevalence)) + logit(p))


def load_calibrator(path: str | Path) -> PriorAdjustedCalibrator | MonotoneBordaCalibrator:
    """Load either a PriorAdjustedCalibrator (weighted schema) or MonotoneBordaCalibrator from JSON."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "b" in raw and "s" in raw and "denom" in raw:
        return MonotoneBordaCalibrator.load(path)
    return PriorAdjustedCalibrator.load(path)


DEFAULT_MULTI_YEAR_DRIFT_BETA = 0.68
DEFAULT_MULTI_YEAR_DECAY_LAMBDA = 0.60
DEFAULT_MULTI_YEAR_DRIFT_VAR_C = 0.15


def recency_drift_offset(
    year_lag: int,
    *,
    base_lag1_offset: float = DEFAULT_FORWARD_YEAR_RECENCY_OFFSET,
    drift_beta: float = DEFAULT_MULTI_YEAR_DRIFT_BETA,
) -> float:
    """Sub-linear recency-drift logit offset delta(lag) = delta_1 * lag^beta for multi-year cohorts."""
    lag = int(year_lag)
    if lag <= 0:
        return 0.0
    return round(float(base_lag1_offset) * (float(lag) ** float(drift_beta)), 4)


def pool_multi_year_predictions(
    year_entries: list[dict[str, Any]],
    *,
    target_year: int | None,
    venue_accept_rate: float,
    venue_noise_ratio: float | None = None,
    venue_n_reviewers: float | None = None,
    ai_noise_var: float = 0.80,
    decay_lambda: float = DEFAULT_MULTI_YEAR_DECAY_LAMBDA,
    drift_var_c: float = DEFAULT_MULTI_YEAR_DRIFT_VAR_C,
    drift_beta: float = DEFAULT_MULTI_YEAR_DRIFT_BETA,
) -> dict[str, Any]:
    """Pool year-stratified v4.1 P(Accept) estimates using heuristic decay x precision x relevance weights.

    Each entry in `year_entries` contains:
      - ref_year: int
      - k_refs: int
      - mean_relevance: float (normalized in [0.2, 1.0]; e.g., mean 4D score / 5.0)
      - p_accept: float (Oracle Consensus Merit probability for that year's cohort)
      - p_single_shot: float (Single-shot probability for that year's cohort)
      - single_shot_ci_low, single_shot_ci_high: float
      - recency_logit_offset: float
      - overall_mean_rank, overall_percentile, pw_win_rate (optional diagnostics)
    """
    if not year_entries:
        return {"status": "empty", "years": []}

    pi_v = float(np.clip(venue_accept_rate, 1e-4, 1.0 - 1e-4))
    max_yr = max(int(e["ref_year"]) for e in year_entries)
    eff_target = int(target_year) if target_year is not None else (max_yr + 1)

    unnorm_weights: list[float] = []
    logits_ss: list[float] = []
    vars_ss: list[float] = []
    p_oracles: list[float] = []
    rows: list[dict[str, Any]] = []

    for entry in sorted(year_entries, key=lambda e: -int(e["ref_year"])):
        yr = int(entry["ref_year"])
        lag = max(1, eff_target - yr)
        k_n = max(1, int(entry.get("k_refs") or 1))
        rel = float(np.clip(float(entry.get("mean_relevance", 0.75)), 0.20, 1.0))

        u_w = float(np.exp(-decay_lambda * (lag - 1))) * (k_n / (1.0 + drift_var_c * ((lag - 1) ** 2))) * rel
        p_ss = float(np.clip(float(entry["p_single_shot"]), 1e-5, 1.0 - 1e-5))
        l_ss = float(logit(p_ss))
        lo_ss = float(np.clip(float(entry.get("single_shot_ci_low", p_ss)), 1e-5, 1.0 - 1e-5))
        hi_ss = float(np.clip(float(entry.get("single_shot_ci_high", p_ss)), 1e-5, 1.0 - 1e-5))
        # 90% CI half-width in logit space -> std = width / (2 * 1.64485)
        std_l = max(0.08, abs(float(logit(hi_ss)) - float(logit(lo_ss))) / (2.0 * 1.64485))

        unnorm_weights.append(u_w)
        logits_ss.append(l_ss)
        vars_ss.append(std_l ** 2)
        p_oracles.append(float(entry["p_accept"]))
        rows.append(
            {
                **entry,
                "ref_year": yr,
                "year_lag": lag,
                "mean_relevance": round(rel, 4),
                "unnormalized_weight": round(u_w, 4),
            }
        )

    w_arr = np.asarray(unnorm_weights, dtype=float)
    w_arr = w_arr / max(float(np.sum(w_arr)), 1e-12)
    l_arr = np.asarray(logits_ss, dtype=float)
    v_arr = np.asarray(vars_ss, dtype=float)

    pooled_logit = float(np.sum(w_arr * l_arr))
    within_var = float(np.sum((w_arr ** 2) * v_arr))
    between_var = float(np.sum(w_arr * ((l_arr - pooled_logit) ** 2))) if len(rows) > 1 else 0.0
    pooled_std = float(np.sqrt(max(1e-6, within_var + between_var)))

    pooled_ss = float(expit(pooled_logit))
    pooled_ss_lo = float(expit(pooled_logit - 1.64485 * pooled_std))
    pooled_ss_hi = float(expit(pooled_logit + 1.64485 * pooled_std))

    pooled_orac = oracle_merit_probability(
        pooled_ss, pi_v, venue_noise_ratio=venue_noise_ratio, venue_n_reviewers=venue_n_reviewers, ai_noise_var=ai_noise_var
    )
    pooled_orac_lo = oracle_merit_probability(
        pooled_ss_lo, pi_v, venue_noise_ratio=venue_noise_ratio, venue_n_reviewers=venue_n_reviewers, ai_noise_var=ai_noise_var
    )
    pooled_orac_hi = oracle_merit_probability(
        pooled_ss_hi, pi_v, venue_noise_ratio=venue_noise_ratio, venue_n_reviewers=venue_n_reviewers, ai_noise_var=ai_noise_var
    )

    for row, w_val in zip(rows, w_arr):
        row["weight"] = round(float(w_val), 4)

    p_orac_arr = np.asarray(p_oracles, dtype=float)
    return {
        "status": "pooled",
        "target_year": eff_target,
        "n_years": len(rows),
        "drift_beta": drift_beta,
        "decay_lambda": decay_lambda,
        "drift_var_c": drift_var_c,
        "heuristic_prior_note": (
            f"Multi-year pooling weights and drift extrapolation use heuristic priors "
            f"(beta={drift_beta}, lambda={decay_lambda}, c={drift_var_c}); treat as a cross-year stability check alongside the primary single-year v4.1 estimate."
        ),
        "pooled_p_accept": round(pooled_orac, 4),
        "pooled_ci_low": round(pooled_orac_lo, 4),
        "pooled_ci_high": round(pooled_orac_hi, 4),
        "pooled_p_single_shot": round(pooled_ss, 4),
        "pooled_single_shot_ci_low": round(pooled_ss_lo, 4),
        "pooled_single_shot_ci_high": round(pooled_ss_hi, 4),
        "year_sensitivity_std": round(float(np.std(p_orac_arr)), 4) if len(p_orac_arr) > 1 else 0.0,
        "year_sensitivity_range": round(float(np.max(p_orac_arr) - np.min(p_orac_arr)), 4) if len(p_orac_arr) > 1 else 0.0,
        "years": rows,
    }
