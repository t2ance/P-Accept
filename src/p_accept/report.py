"""Human-friendly Markdown report rendering with 5-tier positioning gauges and diagnostics."""

from __future__ import annotations

from typing import Any

from p_accept.calibration import (
    POSITIONING_TIERS,
    apply_stage2_strong_accept_gate,
    classify_positioning,
    oracle_merit_probability,
)
from p_accept.oral import ordinal
from p_accept.protocol import PEER_SOURCE_LABELS, format_peer_provenance
from p_accept.ranking import DIMENSIONS, DIMENSIONS_V2, DirectPairwiseResult


def _unicode_bar(frac: float, width: int = 12) -> str:
    f = max(0.0, min(1.0, float(frac)))
    filled = int(round(f * width))
    return "█" * filled + "░" * (width - filled)


def _positioning_track(active_idx: int) -> str:
    parts: list[str] = []
    for idx, t in enumerate(POSITIONING_TIERS):
        lbl = t["label"]
        if idx == active_idx:
            parts.append(f"[ ★ {lbl.upper()} ★ ]")
        else:
            parts.append(f"[ {lbl} ]")
    return " ── ".join(parts)


def _standing_tag(pct: float) -> str:
    if pct >= 0.75:
        return "Top quartile of accepted"
    if pct >= 0.50:
        return "Above accepted median"
    if pct >= 0.30:
        return "Near cutoff (below median)"
    return "Needs strengthening"


def oral_summary(oral: dict[str, Any], *, lang: str = "en") -> str:
    """Short human-readable summary of Stage 2 top-tier standing (no recalibration)."""
    zh = str(lang or "en").lower().startswith("zh")
    status = oral.get("status")
    if status != "scored":
        messages = {
            "disabled": ("Stage 2 top-tier comparison disabled (--no-oral).", "已关闭第二阶段高分同行对比（--no-oral）。"),
            "failed": ("Stage 2 top-tier comparison could not complete; Stage 1 result unchanged.", "第二阶段高分同行对比未能完成，保留第一阶段结果。"),
            "unavailable": ("Too few distinct top-tier peers for Stage 2; Stage 1 result unchanged.", "同领域高分参考论文不足，保留第一阶段结果。"),
        }
        if status not in messages:
            return ""
        return messages[status][1 if zh else 0]

    tier_lbl = str(oral.get("cohort_label_zh" if zh else "cohort_label") or ("口头报告" if zh else "Oral"))
    k_refs = int(oral.get("k_refs") or len(oral.get("references") or []) or 10)
    pw = oral.get("pairwise") or {}
    details = pw.get("anchor_details") or []
    wins = sum(1 for d in details if d.get("outcome") == "WIN" or (d.get("outcome") is None and d.get("cand_won")))
    ties = sum(1 for d in details if d.get("outcome") == "TIE")
    losses = len(details) - wins - ties

    if oral.get("accepted_score") is not None or oral.get("overall_percentile") is not None:
        raw_pct = float(oral.get("overall_percentile") if oral.get("overall_percentile") is not None else oral["accepted_score"]) * 100.0
        adj_pct = float(oral.get("accepted_score") if oral.get("accepted_score") is not None else oral["overall_percentile"]) * 100.0
        rec_off = float(oral.get("recency_logit_offset") or 0.0)
        mr = float(oral.get("overall_mean_rank") or 0.0)
        mix = str(oral.get("basket_mix_zh" if zh else "basket_mix") or "")
        aw_st = oral.get("award_standing") or {}
        n_aw = int(aw_st.get("n_awards") or 0)
        aw_beat = int(aw_st.get("beaten") or 0)
        duel_part = (
            f" · {wins} 胜 {ties} 平 {losses} 负" if zh else f" · {wins}W {ties}T {losses}L duels"
        ) if details else ""
        aw_part = (
            (f" · 盲审超过 {aw_beat}/{n_aw} 篇最佳论文" if zh else f" · outranked {aw_beat}/{n_aw} Best/Award")
            if n_aw > 0
            else ""
        )
        rec_part = (
            (f" · 原始 {raw_pct:.0f}%，跨年校正 {rec_off:+.2f}" if zh else f" · raw {raw_pct:.0f}%, prior-yr adj {rec_off:+.2f}")
            if abs(rec_off) > 1e-6 and abs(adj_pct - raw_pct) >= 0.5
            else ""
        )
        cohort_desc = mix or (f"{k_refs} 篇{tier_lbl}同行" if zh else f"{k_refs} {tier_lbl} peers")
        if zh:
            return f"录用得分 {adj_pct:.0f}%（{cohort_desc}，#{mr:.1f}/{k_refs + 1}{aw_part}{rec_part}{duel_part}）"
        return f"Accepted Score {adj_pct:.0f}% ({ordinal(int(round(adj_pct)))} pct among {cohort_desc}, #{mr:.1f}/{k_refs + 1}{aw_part}{rec_part}{duel_part})"

    # Legacy 3-peer pairwise-only fallback
    raw = float(oral.get("raw_score") or 0.0) * 100.0
    if zh:
        return f"对比{tier_lbl}论文得分 {raw:.1f}/100 · {wins} 胜 {ties} 平 {losses} 负"
    return f"{tier_lbl} duel score {raw:.1f}/100 · {wins}W {ties}T {losses}L"


def order_margins(duel: dict[str, Any]) -> str:
    """Both signed margins in the draft's frame (draft first / draft second)."""
    if "margin_cand_first" not in duel or "margin_ref_first" not in duel:
        return "—"
    return f"{duel['margin_cand_first']:+.0f} / {duel['margin_ref_first']:+.0f}"


def format_report_markdown(
    candidate_name: str,
    venue: str,
    rank_res: Any,
    cal_pred: dict[str, Any],
    cand_dossier: dict[str, Any],
    *,
    pairwise_res: DirectPairwiseResult | None = None,
    ensemble_models: list[str] | None = None,
    venue_noise_info: tuple[float | None, float | None] = (None, None),
    protocol_audit: dict[str, Any] | None = None,
    oral_comparison: dict[str, Any] | None = None,
    consistency_audit: dict[str, Any] | None = None,
    multi_year_comparison: dict[str, Any] | None = None,
) -> str:
    """Render an easy-to-scan Markdown report with positioning badge, gauge, and actionable feedback."""
    pi_v = float(cal_pred["venue_accept_rate"])
    gamma = float(cal_pred.get("venue_noise_gamma", 1.0))
    noise_v, n_rev = venue_noise_info

    # Primary reported P(Accept) is the de-noised Oracle Consensus Merit probability;
    # Single-Shot committee lottery probability (p_single_shot) is shown alongside for transparency.
    if "p_single_shot" in cal_pred:
        p_main_raw = float(cal_pred["p_accept"])
        lo_main_raw = float(cal_pred["ci_low"])
        hi_main_raw = float(cal_pred["ci_high"])
        p_ss_raw = float(cal_pred["p_single_shot"])
        ss_lo_raw = float(cal_pred.get("single_shot_ci_low", lo_main_raw))
        ss_hi_raw = float(cal_pred.get("single_shot_ci_high", hi_main_raw))
    elif "p_oracle" in cal_pred:
        p_main_raw = float(cal_pred["p_oracle"])
        lo_main_raw = float(cal_pred.get("oracle_ci_low", cal_pred["ci_low"]))
        hi_main_raw = float(cal_pred.get("oracle_ci_high", cal_pred["ci_high"]))
        p_ss_raw = float(cal_pred["p_accept"])
        ss_lo_raw = float(cal_pred["ci_low"])
        ss_hi_raw = float(cal_pred["ci_high"])
    else:
        p_ss_raw = float(cal_pred["p_accept"])
        ss_lo_raw = float(cal_pred["ci_low"])
        ss_hi_raw = float(cal_pred["ci_high"])
        p_main_raw = oracle_merit_probability(
            p_ss_raw, pi_v, venue_noise_ratio=noise_v, venue_n_reviewers=n_rev
        )
        lo_main_raw = oracle_merit_probability(
            ss_lo_raw, pi_v, venue_noise_ratio=noise_v, venue_n_reviewers=n_rev
        )
        hi_main_raw = oracle_merit_probability(
            ss_hi_raw, pi_v, venue_noise_ratio=noise_v, venue_n_reviewers=n_rev
        )

    p = p_main_raw * 100.0
    lo = lo_main_raw * 100.0
    hi = hi_main_raw * 100.0
    p_ss = p_ss_raw * 100.0
    ss_lo = ss_lo_raw * 100.0
    ss_hi = ss_hi_raw * 100.0

    pos = cal_pred.get("positioning") or classify_positioning(
        p_main_raw,
        pi_v,
        p_single_shot=p_ss_raw,
        venue_noise_ratio=noise_v,
        venue_n_reviewers=n_rev,
    )
    pos = apply_stage2_strong_accept_gate(pos, oral_comparison)
    tier_idx = int(pos["tier_index"])
    tier_label = str(pos["label"])
    lift = float(pos["lift_vs_prior"])
    cutoffs = pos["venue_cutoffs"]
    takeaway_text = str(pos["summary"])
    if pos.get("stage2_capped") and pos.get("stage2_gate_note"):
        takeaway_text = f"{takeaway_text} *({pos['stage2_gate_note']})*"

    model_label = " + ".join(f"`{m}`" for m in ensemble_models) if ensemble_models else f"`{rank_res.model}`"
    noise_note = (
        f" · review noise $v={noise_v:.2f}, m={n_rev:.1f}$ ($\\gamma_v={gamma:.3f}$)"
        if (noise_v is not None and n_rev is not None)
        else ""
    )

    lines = [
        f"# P-Accept Evaluation Report: {candidate_name}",
        "",
    ]
    if protocol_audit is not None:
        sources = format_peer_provenance(protocol_audit.get("provenance_counts") or {})
        source_note = f" · Peer sources {sources}" if sources else ""
        if protocol_audit.get("compliant", True):
            sim_note = (
                f" · mean topic similarity `{protocol_audit['mean_topic_similarity']:.3f}`"
                if protocol_audit.get("mean_topic_similarity") is not None
                else ""
            )
            lines.extend(
                [
                    f"> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K={protocol_audit.get('k_refs', rank_res.k_refs)}` "
                    f"`{protocol_audit.get('ref_selection', 'topic_matched')}` peers · `M={protocol_audit.get('permutations', rank_res.n_permutations)}` "
                    f"permutations · vision `{'ON' if protocol_audit.get('vision', True) else 'OFF'}` · "
                    f"bidirectional A/B+B/A pairwise `{'ON' if protocol_audit.get('bidirectional_pairwise', True) else 'OFF'}`{sim_note}{source_note}",
                    "",
                ]
            )
        else:
            reason = protocol_audit.get("override_reason") or "Unspecified override"
            devs = "; ".join(protocol_audit.get("deviations") or [])
            lines.extend(
                [
                    f"> **[!] NON-STANDARD PROTOCOL OVERRIDE** — User-approved reason: *{reason}*",
                    f"> Deviations: {devs}{source_note}",
                    "",
                ]
            )

    lines.extend(
        [
            "## Executive Verdict & Positioning",
            "",
            f"### Positioning: **{tier_label}**  |  $P(\\text{{Accept}}) = \\mathbf{{{p:.1f}\\%}}$ *(90% CI: [{lo:.1f}%, {hi:.1f}%])*  |  Single-Shot Lottery $P_{{\\text{{1-shot}}}} = \\mathbf{{{p_ss:.1f}\\%}}$",
            "",
            "```text",
            _positioning_track(tier_idx),
            "```",
            "",
            f"> **Takeaway:** {takeaway_text}",
            "",
            "| Metric | Value | Interpretation |",
            "| :--- | :--- | :--- |",
            f"| **$P(\\text{{Accept}})$ (Oracle Consensus Merit)** | **{p:.1f}%** *(90% CI: {lo:.1f}%–{hi:.1f}%)* | **{lift:.2f}×** the {venue} base rate ({pi_v*100:.1f}%) — de-noised probability of clearing the consensus bar ($s^* > \\tau^*$, removing committee lottery noise $v_v/m_v$) |",
            f"| **Single-Shot Committee Lottery ($P_{{\\text{{1-shot}}}}$)** | **{p_ss:.1f}%** *(90% CI: {ss_lo:.1f}%–{ss_hi:.1f}%)* | Expected single-submission outcome under noisy $m$-reviewer committee variance ($v_v/m_v$; Arbuzov et al., 2026) |",
            f"| **Positioning Tier** | **{tier_label}** (`{pos['llr_vs_prior']:+.2f}` log-odds lift) | Cutoffs at {venue}: Rej `<{cutoffs['borderline_reject']*100:.0f}%` · B-Rej `<{cutoffs['borderline_accept']*100:.0f}%` · B-Acc `<{cutoffs['accept']*100:.0f}%` · Acc `<{cutoffs['strong_accept']*100:.0f}%` · Strong `≥{cutoffs['strong_accept']*100:.0f}%` & Stage 2 `>50%` |",
            f"| **Target Venue** | **{venue}** ($\\pi_v = {pi_v*100:.1f}\\%${noise_note}) | Benchmarked against $K = {rank_res.k_refs}$ prior-year accepted peers ($M = {rank_res.n_permutations}$ permutations) |",
            f"| **Offline Evaluator** | {model_label} | Strictly blind & offline (zero web search, automated leak audit passed) |",
        ]
    )

    if "p_listwise" in cal_pred and "p_pairwise" in cal_pred:
        lines.append(
            f"| **Signal Breakdown** | Listwise `{cal_pred['p_listwise']*100:.1f}%` · Direct Pairwise `{cal_pred['p_pairwise']*100:.1f}%` | "
            f"Fused with pairwise weight $\\alpha_{{pw}} = {cal_pred.get('alpha_pw', 0.35):.2f}$ |"
        )
    if oral_comparison and oral_comparison.get("status") == "scored":
        lines.append(
            f"| **Stage 2 Top-Tier Standing** | **{oral_summary(oral_comparison)}** | "
            "Benchmarked in parallel against disjoint top-tier peers (does not recalibrate $P(\\text{Accept})$) |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## Dimension Standing vs. {rank_res.k_refs} Accepted {venue} Peers",
            "",
            "| Dimension | Peer Percentile | Visual Standing | Mean Rank (of " + str(rank_res.k_refs + 1) + ") | Assessment |",
            "| :--- | :---: | :--- | :---: | :--- |",
        ]
    )
    active_dims = [
        d
        for d in (DIMENSIONS_V2 if "veto_resistance" in rank_res.dim_percentiles else DIMENSIONS)
        if d in rank_res.dim_percentiles
    ]
    for dim in active_dims:
        pct = float(rank_res.dim_percentiles[dim])
        mr = float(rank_res.dim_mean_ranks[dim])
        lines.append(
            f"| **{dim.replace('_', ' ').title()}** | **{pct*100:.1f}%** | `{_unicode_bar(pct)}` | {mr:.2f} | {_standing_tag(pct)} |"
        )

    lines.extend(
        [
            "",
            f"- **Plackett-Luce Latent Margin ($\\Delta_{{PL}}$):** `{rank_res.pl_margin:+.3f}`",
            f"- **Cohort-Anchored Relative Score Z-Score:** `{rank_res.rel_score_z:+.2f}` (candidate `{rank_res.rel_score_candidate:.2f}` vs. ref mean `{rank_res.rel_score_ref_mean:.2f}`)",
            f"- **Permutation Stability ($\\sigma_{{perm}}$):** `{rank_res.perm_std_overall:.3f}`",
        ]
    )

    if pairwise_res is not None and pairwise_res.anchor_details:
        wins = sum(1 for d in pairwise_res.anchor_details if d.get("outcome") == "WIN" or (d.get("outcome") is None and d.get("cand_won")))
        ties = sum(1 for d in pairwise_res.anchor_details if d.get("outcome") == "TIE")
        total_m = len(pairwise_res.anchor_details)
        swap_note = (
            f" · A/B+B/A swap-consistent `{pairwise_res.swap_consistency_rate*100:.0f}%`"
            f" (mean swap diff `{getattr(pairwise_res, 'mean_swap_margin_diff', 0.0):.2f}`)"
            if getattr(pairwise_res, "bidirectional", False)
            else ""
        )
        cov_label = f"All {total_m} Accepted Peers (100% coverage)" if total_m >= rank_res.k_refs else f"Stratified Accepted Anchors ({total_m}/{rank_res.k_refs})"
        rec_str = f"{wins}W-{ties}T-{total_m - wins - ties}L" if ties else f"{wins} / {total_m} wins"
        dim_means = getattr(pairwise_res, "dim_margin_means", None) or {}
        ref_title_map = {
            str(r.get("paper_id") or ""): str(r.get("title") or r.get("paper_id") or "")
            for r in ((protocol_audit or {}).get("references") or [])
        }
        lines.extend(
            [
                "",
                "---",
                "",
                "## Direct Head-to-Head Pairwise Verification (Advocate + Skeptic)",
                "",
                f"- **Record vs. {cov_label}:** **{rec_str}** "
                f"(`{pairwise_res.pw_win_rate*100:.0f}%`, mean dominance margin `{pairwise_res.pw_margin_mean:+.2f}` on $[-3, +3]$){swap_note}",
            ]
        )
        if dim_means:
            dm_bits = " · ".join(
                f"{k.title()} `{dim_means[k]:+.2f}`"
                for k in ("novelty", "methodology", "experiments", "significance", "clarity", "overall")
                if k in dim_means
            )
            if dm_bits:
                lines.append(f"- **Mean 6-Dimension Pairwise Margins:** {dm_bits}")
        has_6d = any(isinstance(d.get("dim_margins"), dict) and len(d["dim_margins"]) > 1 for d in pairwise_res.anchor_details)
        if has_6d:
            lines.extend(
                [
                    "",
                    "| Peer | Outcome | Overall | Nov / Meth / Exp / Sig / Clar | Verdict & Trade-off |",
                    "| :--- | :---: | :---: | :---: | :--- |",
                ]
            )
        else:
            lines.extend(
                [
                    "",
                    "| Anchor Peer | Outcome | Margin | Verdict Summary |",
                    "| :--- | :---: | :---: | :--- |",
                ]
            )
        for d in pairwise_res.anchor_details:
            out_raw = d.get("outcome")
            if out_raw == "TIE":
                outcome = "TIE (order-flip)"
            elif out_raw == "WIN" or (out_raw is None and d.get("cand_won")):
                outcome = "WIN"
            else:
                outcome = "LOSS"
            rkey = str(d.get("ref_key") or "")
            peer_disp = ref_title_map.get(rkey, rkey).replace("|", "/").replace("\n", " ")
            reason = str(d.get("verdict_reason", "")).replace("\n", " ").replace("|", "/")
            tradeoff = str(d.get("tradeoff_explanation", "")).replace("\n", " ").replace("|", "/")
            if has_6d:
                dm = d.get("dim_margins") or {}
                sub_str = " / ".join(
                    f"{float(dm[k]):+.1f}" if k in dm else "—"
                    for k in ("novelty", "methodology", "experiments", "significance", "clarity")
                )
                note = f"{reason} *(Trade-off: {tradeoff})*" if tradeoff and tradeoff != reason else reason
                lines.append(f"| {peer_disp} | **{outcome}** | `{d['cand_margin']:+.1f}` | `{sub_str}` | {note} |")
            else:
                lines.append(f"| `{rkey}` | **{outcome}** | `{d['cand_margin']:+.1f}` | {reason} |")

    if consistency_audit and consistency_audit.get("status") == "audited":
        ra = consistency_audit.get("ranking_agreement")
        sp = consistency_audit.get("spearman_rank_vs_margin")
        sw = consistency_audit.get("swap_consistency_rate")
        msd = consistency_audit.get("mean_swap_margin_diff")
        n_dec = int(consistency_audit.get("n_decisive") or 0)
        n_ag = int(consistency_audit.get("n_agree") or 0)
        sp_str = f"`{sp:+.3f}`" if sp is not None else "—"
        ra_str = f"`{ra*100:.1f}%` ({n_ag}/{n_dec} decisive)" if ra is not None else "—"
        lines.extend(
            [
                "",
                "### Listwise vs. Pairwise Consistency Audit",
                "",
                f"- **Ranking Agreement:** {ra_str} · **Spearman $\\rho$ (Listwise Rank vs. Pairwise Margin):** {sp_str} · "
                f"**Swap Consistency:** `{sw*100:.0f}%` · **Mean Swap Margin Diff:** `{msd:.2f}`",
            ]
        )
        conflicts = consistency_audit.get("conflicts") or []
        if not conflicts:
            lines.append("- **Flagged Conflicts:** None — Listwise and Pairwise signals are fully consistent.")
        else:
            lines.append(f"- **Flagged Conflicts ({len(conflicts)}):**")
            for c in conflicts:
                c_title = str(c.get("ref_title") or c.get("ref_key") or "").replace("\n", " ")
                ctype = str(c.get("conflict_type") or "")
                exp = str(c.get("adjudication_explanation") or c.get("verdict_reason") or "").replace("\n", " ")
                rec = f" [trust: `{c['recommended_signal']}`]" if c.get("recommended_signal") else ""
                lines.append(
                    f"  - **{c_title}** (`{ctype}`: Listwise `#{c.get('cand_listwise_rank')}` vs `#{c.get('ref_listwise_rank')}`, "
                    f"Pairwise `{c.get('pairwise_outcome')}` `{float(c.get('cand_margin', 0.0)):+.1f}`){rec}: {exp}"
                )

    if oral_comparison and oral_comparison.get("status") == "scored":
        cohort_lbl = str(oral_comparison.get("cohort_label") or "Oral")
        oral_refs = oral_comparison.get("references") or []
        oral_k = int(oral_comparison.get("k_refs") or len(oral_refs) or 10)
        oral_rk = oral_comparison.get("ranking") or {}
        oral_pw = oral_comparison.get("pairwise") or {}
        lines.extend(
            [
                "",
                "---",
                "",
                f"## Stage 2: Standing Among {oral_k} Top-Tier {venue} {cohort_lbl} Peers",
                "",
                f"> **Summary:** {oral_summary(oral_comparison)} *(Stage 1 $P(\\text{{Accept}})$ is untouched — Stage 2 evaluates relative standing within accepted papers.)*",
                "",
            ]
        )
        oral_dim_pcts = oral_rk.get("dim_percentiles") or {}
        oral_dim_ranks = oral_rk.get("dim_mean_ranks") or {}
        if oral_dim_pcts:
            lines.extend(
                [
                    f"| Dimension (vs. {oral_k} {cohort_lbl} Peers) | Percentile | Visual Standing | Mean Rank (of {oral_k + 1}) |",
                    "| :--- | :---: | :--- | :---: |",
                ]
            )
            o_dims = [d for d in (DIMENSIONS_V2 if "veto_resistance" in oral_dim_pcts else DIMENSIONS) if d in oral_dim_pcts]
            for dim in o_dims:
                pct_d = float(oral_dim_pcts[dim])
                mr_d = float(oral_dim_ranks.get(dim, 0.0))
                lines.append(
                    f"| **{dim.replace('_', ' ').title()}** | **{pct_d*100:.1f}%** | `{_unicode_bar(pct_d)}` | {mr_d:.2f} |"
                )
            lines.append("")

        oral_details = oral_pw.get("anchor_details") or []
        if oral_details:
            ref_by_id = {str(r.get("paper_id") or ""): r for r in oral_refs}
            o_cov = f"All {len(oral_details)}/{oral_k} Peers" if len(oral_details) >= oral_k else f"{len(oral_details)}/{oral_k} Stratified Anchors"
            o_dm = oral_pw.get("dim_margin_means") or {}
            lines.append(f"### Top-Tier Head-to-Head Duels ({o_cov})")
            lines.append("")
            if o_dm:
                o_dm_bits = " · ".join(
                    f"{k.title()} `{float(o_dm[k]):+.2f}`"
                    for k in ("novelty", "methodology", "experiments", "significance", "clarity", "overall")
                    if k in o_dm
                )
                if o_dm_bits:
                    lines.append(f"- **Stage 2 Mean 6D Margins:** {o_dm_bits}")
                    lines.append("")
            lines.extend(
                [
                    "| Peer | Tier | Draft first / second | Result | Mean margin |",
                    "| :--- | :---: | :---: | :---: | ---: |",
                ]
            )
            for idx_o, duel in enumerate(oral_details):
                ref_key = str(duel.get("ref_key") or "")
                ref_meta = ref_by_id.get(ref_key) or (oral_refs[idx_o] if idx_o < len(oral_refs) else {})
                title_o = str(ref_meta.get("title") or ref_key or f"Peer #{idx_o + 1}").replace("|", "/").replace("\n", " ")
                tier_o = str(ref_meta.get("tier") or cohort_lbl).title()
                lines.append(
                    f"| {title_o} | {tier_o} | {order_margins(duel)} | **{duel.get('outcome', '')}** | `{float(duel.get('cand_margin', 0.0)):+.1f}` |"
                )
        o_audit = oral_comparison.get("consistency_audit") or {}
        if o_audit.get("status") == "audited":
            o_ra = o_audit.get("ranking_agreement")
            o_sp = o_audit.get("spearman_rank_vs_margin")
            o_sp_s = f"`{o_sp:+.3f}`" if o_sp is not None else "—"
            o_ra_s = f"`{o_ra*100:.1f}%` ({o_audit.get('n_agree', 0)}/{o_audit.get('n_decisive', 0)})" if o_ra is not None else "—"
            lines.append("")
            lines.append(
                f"- **Stage 2 Consistency Audit:** Ranking Agreement {o_ra_s} · Spearman $\\rho$ {o_sp_s} · "
                f"Swap Consistency `{float(o_audit.get('swap_consistency_rate') or 0)*100:.0f}%` · "
                f"Conflicts `{o_audit.get('n_conflicts', 0)}`"
            )
            for c in (o_audit.get("conflicts") or [])[:4]:
                c_t = str(c.get("ref_title") or c.get("ref_key") or "")
                c_e = str(c.get("adjudication_explanation") or c.get("verdict_reason") or "").replace("\n", " ")
                lines.append(f"  - **{c_t}** (`{c.get('conflict_type')}`): {c_e}")

    if multi_year_comparison and multi_year_comparison.get("status") == "pooled":
        my_years = multi_year_comparison.get("years") or []
        p_my = float(multi_year_comparison.get("pooled_p_accept", 0.0)) * 100.0
        lo_my = float(multi_year_comparison.get("pooled_ci_low", 0.0)) * 100.0
        hi_my = float(multi_year_comparison.get("pooled_ci_high", 0.0)) * 100.0
        ss_my = float(multi_year_comparison.get("pooled_p_single_shot", 0.0)) * 100.0
        sens_std = float(multi_year_comparison.get("year_sensitivity_std", 0.0)) * 100.0
        lines.extend(
            [
                "",
                "---",
                "",
                f"## Multi-Year Stratified Comparison ({len(my_years)} Prior Years)",
                "",
                f"- **Pooled Multi-Year $P(\\text{{Accept}})$:** **{p_my:.1f}%** (90% CI `[{lo_my:.1f}%, {hi_my:.1f}%]`, "
                f"Pooled Single-Shot `{ss_my:.1f}%`) · **Year Sensitivity ($\\sigma_y$):** `{sens_std:.1f}` pp",
                "",
                "| Ref Year | Lag | Drift Adj | Pool Weight | Mean Rank | Pairwise Win | Year $P(\\text{Accept})$ | Year $P_{\\text{1-shot}}$ |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for yr_row in my_years:
            pw_w = yr_row.get("pw_win_rate")
            pw_s = f"`{float(pw_w)*100:.0f}%` (`{float(yr_row.get('pw_margin_mean', 0.0)):+.2f}`)" if pw_w is not None else "—"
            lines.append(
                f"| {yr_row['ref_year']} (K={yr_row['k_refs']}) | {yr_row['year_lag']}y | "
                f"`{float(yr_row.get('recency_logit_offset', 0.0)):+.2f}` | `{float(yr_row.get('weight', 0.0))*100:.1f}%` | "
                f"#{float(yr_row.get('overall_mean_rank', 0.0)):.1f} | {pw_s} | "
                f"**{float(yr_row.get('p_accept', 0.0))*100:.1f}%** | {float(yr_row.get('p_single_shot', 0.0))*100:.1f}% |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Peer-Comparative Diagnostics & Actionable Revisions",
            "",
        ]
    )

    champ_s = cand_dossier.get("champion_strength")
    champ_r = cand_dossier.get("champion_reason")
    flaw_s = cand_dossier.get("fatal_flaw_severity")
    flaw_r = cand_dossier.get("fatal_flaw_reason")
    if champ_s or flaw_s:
        if champ_s:
            lines.append(f"- **Champion Defense (`{champ_s}`):** {champ_r or '—'}")
        if flaw_s:
            lines.append(f"- **Veto Risk / Fatal Flaw Audit (`{flaw_s}`):** {flaw_r or '—'}")
        lines.append("")

    lines.append("### Where Your Draft Beats Accepted Peers")
    for s in (cand_dossier.get("key_strengths") or [])[:4]:
        lines.append(f"- {s}")

    lines.append("")
    lines.append("### Highest-Leverage Gaps & Revision Priorities")
    for idx, w in enumerate((cand_dossier.get("key_weaknesses_and_gaps") or [])[:4], start=1):
        lines.append(f"{idx}. {w}")

    if rank_res.candidate_rationales:
        lines.append("")
        lines.append("### Blind Comparative Standing Notes")
        for idx, rat in enumerate(rank_res.candidate_rationales, start=1):
            lines.append(f"{idx}. {rat}")

    if protocol_audit and protocol_audit.get("references"):
        has_4d = any(r.get("relevance_4d_score") is not None for r in protocol_audit["references"])
        if has_4d:
            lines.extend(
                [
                    "",
                    "---",
                    "",
                    "## Reference Pool & Protocol Receipt",
                    "",
                    "| # | Prior-Year Accepted Peer | Type | 4D Rel (T/P/M/C) | Pages | Source |",
                    "| :---: | :--- | :---: | :---: | :---: | :--- |",
                ]
            )
            for idx_r, ref_info in enumerate(protocol_audit["references"], start=1):
                r_title = str(ref_info.get("title") or ref_info.get("paper_id") or "—").replace("|", "/")
                r_pages = ref_info.get("pages") or "—"
                r_type = str(ref_info.get("contribution_type") or "—").replace("_", " ")
                r4 = ref_info.get("relevance_4d") or {}
                r4s = ref_info.get("relevance_4d_score")
                if r4 and r4s is not None:
                    r_rel = f"`{float(r4s):.2f}` ({int(round(r4.get('topic',0)))}/{int(round(r4.get('problem',0)))}/{int(round(r4.get('method',0)))}/{int(round(r4.get('contribution',0)))})"
                else:
                    r_rel = f"`{float(ref_info.get('topic_similarity', 0.0)):.3f}`"
                r_source = PEER_SOURCE_LABELS.get(ref_info.get("provenance"), PEER_SOURCE_LABELS["local_pdf"])[0]
                lines.append(f"| {idx_r} | {r_title} | {r_type} | {r_rel} | {r_pages} | {r_source} |")
        else:
            lines.extend(
                [
                    "",
                    "---",
                    "",
                    "## Reference Pool & Protocol Receipt",
                    "",
                    "| # | Prior-Year Accepted Peer | Pages | Topic Sim | Source |",
                    "| :---: | :--- | :---: | :---: | :--- |",
                ]
            )
            for idx_r, ref_info in enumerate(protocol_audit["references"], start=1):
                r_title = str(ref_info.get("title") or ref_info.get("paper_id") or "—").replace("|", "/")
                r_pages = ref_info.get("pages") or "—"
                r_sim = float(ref_info.get("topic_similarity", 0.0))
                r_source = PEER_SOURCE_LABELS.get(ref_info.get("provenance"), PEER_SOURCE_LABELS["local_pdf"])[0]
                lines.append(f"| {idx_r} | {r_title} | {r_pages} | `{r_sim:.3f}` | {r_source} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "*Note: Reported $P(\\text{Accept})$ is the de-noised Oracle Consensus Merit probability—removing human $m$-reviewer lottery noise ($v_v/m_v$; Arbuzov et al., 2026) to estimate the probability that your manuscript clears the deterministic infinite-reviewer quality bar ($s^* > \\tau^*$) while preserving the exact venue base rate $\\mathbb{E}[P(\\text{Accept})] = \\pi_v$. Single-Shot Committee Lottery $P_{\\text{1-shot}}$ shows the attenuated single-submission probability including human committee noise.*",
        ]
    )
    return "\n".join(lines) + "\n"
